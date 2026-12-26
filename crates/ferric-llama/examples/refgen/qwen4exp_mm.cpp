// qwen4exp_mm: run the reference (llama.cpp, the snapshot that knows qwen4exp, with its mtmd picture
// code) on pictures, each with a prompt, and write every stage to files, to be compared by
// examples/qwen4exp_mm.rs.
//
//   qwen4exp_mm <model.gguf> <mmproj.gguf> [--gen N] [--tower-only] <picture.ppm (P6)> <prompt file> <out prefix> [...]
//
// Any number of picture / prompt / prefix triples: the model is loaded once, the tower runs on all
// of them, then each prompt starts from an empty memory. A prompt file holds the text with the
// marker <__media__> where the picture goes (the marker becomes <|vision_start|>, the picture,
// <|vision_end|>, as in the reference's server). Files written per triple:
//   <prefix>.grid   "<merged columns> <merged rows>"
//   <prefix>.px     the preprocessed picture as the tower reads it: f32 [3][H][W]
//   <prefix>.rows   the tower's output, f32 [picture tokens][n_embd]
//   <prefix>.ids    the prompt's ids, the picture as a run of <|image_pad|>
//   <prefix>.pos    one line "t y x" per id: the rotary position the reference gave it
//   <prefix>.bin    logits, f32 [n_vocab] per id, then per greedy step
//   <prefix>.gen    the greedy ids
//   <prefix>.routes with QWEN4_ROUTES=1: the experts every block chose for every cell, in the format
//                   of ferric's FERRIC_Q4_ROUTES
//   <prefix>.rt     with it: every decision's router logits, in the layout of ferric's FERRIC_Q4_ROUTER, for
//                   scripts/qwen4exp_router.py
//
// With "-" for the projector the triples become prefixes alone: ids, positions and rows are read from
// <prefix>.ids, .pos and .rows, whoever wrote them, and only the language side runs. So the two halves
// can be on different machines, and two runtimes can be given the same rows.
//
// Text is fed one token per micro-batch and a picture as one, because the n-gram hash of a picture
// that is split over micro-batches takes the TEXT before the picture as the predecessors of each
// later micro-batch's first two tokens (llama_kv_cache::get_prev_tokens subtracts from a position
// the whole picture shares; the authors' code hashes the ids in sequence order). QWEN4_UBATCH=N
// splits it anyway, as the reference's server does with a picture of more than N (512) tokens.
//
// Environment: QWEN4_NGL (default 99), QWEN4_MM_CPU=1 (the tower on the CPU), QWEN4_MM_NOFLASH=1
// (the tower's attention without the fused op, whose keys and values are half floats),
// QWEN4_MM_TRACE=1 (sums of the tower's named tensors). Single precision everywhere on Vulkan:
//   GGML_VK_DISABLE_F16=1 GGML_VK_DISABLE_COOPMAT=1 GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1 GGML_VK_DISABLE_MMVQ=1
//
// On Metal QWEN4_FLOAT=1 does the same: it tells the backend, at run time, that the GPU has no simdgroup
// matrix multiply, and every matmul then goes through the matrix-vector kernels, whose activations are float
// (the batched ones are half). What the backend then no longer takes, the fused attention, runs on the CPU.
//
// build and use: scripts/qwen4exp_mm_vs_reference.sh
#include "llama.h"
#include "llama-cpp.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#ifdef __APPLE__
#include "ggml-backend-impl.h"
#include "ggml-metal-device.h"
#endif
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static std::string g_prefix;
static FILE * g_routes = nullptr;
static FILE * g_router = nullptr;
static std::vector<float> g_logits;
static int g_logits_il = -1;
static int g_base = 0, g_t = 0, g_last_il = 1 << 30;
static bool g_px_done = false;

static void put(const std::string & path, const void * p, size_t nb) {
    FILE * f = fopen(path.c_str(), "wb");
    if (!f || fwrite(p, 1, nb, f) != nb) { fprintf(stderr, "cannot write %s\n", path.c_str()); exit(7); }
    fclose(f);
}

static bool on_route(struct ggml_tensor * t, bool ask, void *) {
    if (strncmp(t->name, "ffn_moe_logits-", 15) == 0 && t->type == GGML_TYPE_F32) {
        if (ask) return true;
        g_logits.resize(ggml_nelements(t));
        ggml_backend_tensor_get(t, g_logits.data(), 0, ggml_nbytes(t));
        g_logits_il = atoi(t->name + 15);
        return true;
    }
    if (strncmp(t->name, "ffn_moe_topk-", 13) != 0 || t->type != GGML_TYPE_I32) return false;
    if (ask) return true;
    const int il = atoi(t->name + 13);
    if (il <= g_last_il) g_base += g_t;
    g_last_il = il;
    const int k = (int) t->ne[0], T = (int) t->ne[1];
    g_t = T;
    std::vector<int32_t> row(k);
    const int ne = T > 0 ? (int) (g_logits.size() / T) : 0;
    if (g_logits_il != il || (size_t) ne * T != g_logits.size() || ne < k) { fprintf(stderr, "no router logits for %s\n", t->name); exit(6); }
    for (int c = 0; c < T; c++) {
        ggml_backend_tensor_get(t, row.data(), (size_t) c * t->nb[1], (size_t) k * sizeof(int32_t));
        const uint32_t head[2] = { (uint32_t) il, (uint32_t) (g_base + c) };
        fwrite(head, sizeof(uint32_t), 2, g_router);
        fwrite(row.data(), sizeof(int32_t), k, g_router);
        fwrite(g_logits.data() + (size_t) c * ne, sizeof(float), ne, g_router);
        std::sort(row.begin(), row.end());
        fprintf(g_routes, "%d %d |", il, g_base + c);
        for (int32_t e : row) fprintf(g_routes, " %d", e);
        fprintf(g_routes, " | 0\n");
    }
    return true;
}

// The picture as the tower reads it is the graph input "inp_raw", which no callback names: take it
// from the first node that reads it.
static bool on_tower(struct ggml_tensor * t, bool ask, void *) {
    static const bool tr = getenv("QWEN4_MM_TRACE") != nullptr;
    struct ggml_tensor * raw = nullptr;
    for (int i = 0; i < GGML_MAX_SRC && t->src[i]; i++) if (strstr(t->src[i]->name, "inp_raw")) raw = t->src[i];
    const bool want_px = raw && !g_px_done && raw->type == GGML_TYPE_F32 && ggml_is_contiguous(raw);
    const bool want_tr = tr && t->name[0] && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t);
    if (ask) return want_px || want_tr;
    std::vector<float> v;
    if (want_px) {
        v.resize(ggml_nelements(raw));
        ggml_backend_tensor_get(raw, v.data(), 0, ggml_nbytes(raw));
        put(g_prefix + ".px", v.data(), ggml_nbytes(raw));
        g_px_done = true;
    }
    if (want_tr) {
        v.resize(ggml_nelements(t));
        ggml_backend_tensor_get(t, v.data(), 0, ggml_nbytes(t));
        double s = 0, ss = 0;
        for (float x : v) { s += x; ss += (double) x * x; }
        fprintf(stderr, "REF %-24s [%lld,%lld,%lld] sum=%.6f ssq=%.6f\n", t->name, (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], s, ss);
    }
    return true;
}

static std::vector<unsigned char> slurp(const char * path) {
    FILE * f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot read %s\n", path); exit(2); }
    std::vector<unsigned char> b; unsigned char buf[65536]; size_t n;
    while ((n = fread(buf, 1, sizeof buf, f)) > 0) b.insert(b.end(), buf, buf + n);
    fclose(f);
    return b;
}

struct Case {
    std::string prefix;
    std::vector<llama_token> ids;
    std::vector<int> pos; // t y x per id
    std::vector<float> rows;
    int n_past = 0, img_at = -1, n_img = 0;
};

static Case encode(mtmd_context * vis, llama_token pad, int n_embd, const char * picture, const char * prompt, const char * prefix) {
    Case k;
    k.prefix = g_prefix = prefix;
    g_px_done = false;
    const std::vector<unsigned char> ppm = slurp(picture), text = slurp(prompt);
    int w = 0, h = 0, maxv = 0, off = 0;
    if (sscanf((const char *) ppm.data(), "P6 %d %d %d%n", &w, &h, &maxv, &off) != 3 || maxv != 255 || ppm.size() < (size_t) off + 1 + (size_t) w * h * 3) { fprintf(stderr, "%s is not a P6 picture\n", picture); exit(2); }
    mtmd_bitmap * bmp = mtmd_bitmap_init(w, h, ppm.data() + off + 1);
    mtmd_input_chunks * chunks = mtmd_input_chunks_init();
    mtmd_input_text it = { (const char *) text.data(), text.size(), false, true };
    const mtmd_bitmap * bmps[1] = { bmp };
    if (mtmd_tokenize(vis, chunks, &it, bmps, 1)) { fprintf(stderr, "tokenize failed\n"); exit(3); }
    for (size_t c = 0; c < mtmd_input_chunks_size(chunks); c++) {
        const mtmd_input_chunk * ch = mtmd_input_chunks_get(chunks, c);
        if (mtmd_input_chunk_get_type(ch) == MTMD_INPUT_CHUNK_TYPE_TEXT) {
            size_t n; const llama_token * t = mtmd_input_chunk_get_tokens_text(ch, &n);
            for (size_t i = 0; i < n; i++) { k.ids.push_back(t[i]); for (int a = 0; a < 3; a++) k.pos.push_back(k.n_past); k.n_past++; }
            continue;
        }
        const mtmd_image_tokens * im = mtmd_input_chunk_get_tokens_image(ch);
        k.n_img = (int) mtmd_input_chunk_get_n_tokens(ch);
        k.img_at = (int) k.ids.size();
        int cols = 0, lines = 0;
        for (int i = 0; i < k.n_img; i++) {
            const mtmd_decoder_pos p = mtmd_image_tokens_get_decoder_pos(im, k.n_past, i);
            k.ids.push_back(pad); k.pos.push_back(p.t); k.pos.push_back(p.y); k.pos.push_back(p.x);
            cols = std::max(cols, (int) p.x - k.n_past + 1); lines = std::max(lines, (int) p.y - k.n_past + 1);
        }
        k.n_past += mtmd_input_chunk_get_n_pos(ch);
        FILE * f = fopen((g_prefix + ".grid").c_str(), "w"); fprintf(f, "%d %d\n", cols, lines); fclose(f);
        if (mtmd_encode_chunk(vis, ch)) { fprintf(stderr, "encode failed\n"); exit(3); }
        const float * e = mtmd_get_output_embd(vis);
        k.rows.assign(e, e + (size_t) k.n_img * n_embd);
        put(g_prefix + ".rows", k.rows.data(), k.rows.size() * sizeof(float));
    }
    { FILE * f = fopen((g_prefix + ".ids").c_str(), "w"); for (size_t i = 0; i < k.ids.size(); i++) fprintf(f, "%s%d", i ? "," : "", k.ids[i]); fclose(f); }
    { FILE * f = fopen((g_prefix + ".pos").c_str(), "w"); for (size_t i = 0; i < k.ids.size(); i++) fprintf(f, "%d %d %d\n", k.pos[3*i], k.pos[3*i+1], k.pos[3*i+2]); fclose(f); }
    fprintf(stderr, "%s: %zu ids, picture of %d tokens at %d, next position %d\n", prefix, k.ids.size(), k.n_img, k.img_at, k.n_past);
    mtmd_input_chunks_free(chunks);
    mtmd_bitmap_free(bmp);
    return k;
}

static Case from_files(llama_token pad, int n_embd, const char * prefix) {
    Case k;
    k.prefix = prefix;
    const auto text = [&](const char * ext) { std::vector<unsigned char> b = slurp((k.prefix + ext).c_str()); return std::string(b.begin(), b.end()); };
    const std::string ids = text(".ids"), pos = text(".pos");
    for (size_t p = 0; p < ids.size(); ) { k.ids.push_back(atoi(ids.c_str() + p)); p = ids.find(',', p); if (p == std::string::npos) break; p++; }
    for (const char * p = pos.c_str(); *p; ) { char * e; const long v = strtol(p, &e, 10); if (e == p) break; k.pos.push_back((int) v); p = e; }
    for (int i = 0; i < (int) k.ids.size(); i++) if (k.ids[i] == pad) { if (k.img_at < 0) k.img_at = i; k.n_img++; }
    const std::vector<unsigned char> b = slurp((k.prefix + ".rows").c_str());
    k.rows.resize(b.size() / sizeof(float));
    memcpy(k.rows.data(), b.data(), k.rows.size() * sizeof(float));
    if (k.pos.size() != 3 * k.ids.size() || k.img_at < 0 || k.rows.size() != (size_t) k.n_img * n_embd) { fprintf(stderr, "%s: %zu ids, %zu positions, %d picture tokens and %zu values do not fit together\n", prefix, k.ids.size(), k.pos.size() / 3, k.n_img, k.rows.size()); exit(2); }
    k.n_past = k.pos[k.pos.size() - 3] + 1; // the last id is text
    return k;
}

int main(int argc, char ** argv) {
    int gen = 0; bool tower_only = false;
    std::vector<const char *> a;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--gen") && i + 1 < argc) gen = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--tower-only")) tower_only = true;
        else a.push_back(argv[i]);
    }
    const bool files = a.size() > 1 && !strcmp(a[1], "-");
    if (files ? a.size() < 3 : a.size() < 5 || (a.size() - 2) % 3) { fprintf(stderr, "usage: %s model mmproj [--gen N] [--tower-only] picture.ppm prompt.txt prefix [...]\n", argv[0]); return 1; }
    const auto env = [](const char * k, int d) { const char * v = getenv(k); return v ? atoi(v) : d; };

    llama_backend_init();
#ifdef __APPLE__
    if (getenv("QWEN4_FLOAT")) {
        ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
        if (!dev) { fprintf(stderr, "QWEN4_FLOAT: no GPU device\n"); return 2; }
        const_cast<ggml_metal_device_props *>(ggml_metal_device_get_props((ggml_metal_device_t) dev->context))->has_simdgroup_mm = false;
        fprintf(stderr, "QWEN4_FLOAT: %s without its simdgroup matrix multiply\n", ggml_backend_dev_name(dev));
    }
#endif
    auto mp = llama_model_default_params();
    // The tower needs the model only for its vocabulary and width.
    mp.n_gpu_layers = tower_only ? 0 : env("QWEN4_NGL", 99);
    llama_model * model = llama_model_load_from_file(a[0], mp);
    if (!model) { fprintf(stderr, "load failed\n"); return 2; }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    llama_token pad = LLAMA_TOKEN_NULL;
    { llama_token t[4]; if (llama_tokenize(vocab, "<|image_pad|>", 13, t, 4, false, true) == 1) pad = t[0]; }

    const int n_embd = llama_model_n_embd_inp(model);
    std::vector<Case> cases;
    int n_ids = 0, n_img = 0;
    if (files) {
        for (size_t i = 2; i < a.size(); i++) cases.push_back(from_files(pad, n_embd, a[i]));
    } else {
        auto vp = mtmd_context_params_default();
        vp.use_gpu = !getenv("QWEN4_MM_CPU");
        vp.warmup = false;
        vp.print_timings = false;
        vp.n_threads = 12;
        if (getenv("QWEN4_MM_NOFLASH")) vp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
        vp.cb_eval = on_tower;
        mtmd_context * vis = mtmd_init_from_file(a[1], model, vp);
        if (!vis) { fprintf(stderr, "mmproj load failed\n"); return 2; }
        for (size_t i = 2; i < a.size(); i += 3) cases.push_back(encode(vis, pad, n_embd, a[i], a[i + 1], a[i + 2]));
        mtmd_free(vis);
        if (tower_only) return 0;
    }
    for (const Case & k : cases) { n_ids = std::max(n_ids, (int) k.ids.size()); n_img = std::max(n_img, k.n_img); }

    auto cp = llama_context_default_params();
    cp.n_ctx = std::max(4096, n_ids + gen + 8);
    cp.n_batch = std::max(512, n_img);
    cp.n_ubatch = env("QWEN4_UBATCH", cp.n_batch);
    cp.n_seq_max = 1;
    cp.type_k = GGML_TYPE_F32; cp.type_v = GGML_TYPE_F32;
    const bool routes = getenv("QWEN4_ROUTES") != nullptr;
    if (routes) cp.cb_eval = on_route;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "ctx failed\n"); return 3; }
    const int nv = llama_vocab_n_tokens(vocab);
    printf("n_vocab=%d\n", nv);
    llama_batch_ext_ptr b(llama_batch_ext_init(ctx));
    for (const Case & k : cases) {
        llama_memory_clear(llama_get_memory(ctx), true);
        g_base = 0; g_t = 0; g_last_il = 1 << 30;
        if (routes) { g_routes = fopen((k.prefix + ".routes").c_str(), "w"); g_router = fopen((k.prefix + ".rt").c_str(), "wb"); }
        FILE * out = fopen((k.prefix + ".bin").c_str(), "wb");
        auto text_step = [&](llama_token t, llama_pos p) {
            llama_batch_ext_clear(b.get());
            const int i = llama_batch_ext_add_token(b.get(), 0, t);
            llama_batch_ext_set_pos(b.get(), i, &p);
            llama_batch_ext_set_output_logits(b.get(), i, true);
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b.get())) { fprintf(stderr, "decode failed\n"); exit(4); }
            fwrite(llama_get_logits_ith(ctx, 0), sizeof(float), nv, out);
        };
        for (int i = 0; i < (int) k.ids.size(); ) {
            if (i != k.img_at) { text_step(k.ids[i], k.pos[3*i]); i++; continue; }
            llama_batch_ext_clear(b.get());
            for (int j = 0; j < k.n_img; j++) {
                const llama_embd e = { k.rows.data() + (size_t) j * n_embd, 1, (size_t) n_embd };
                const int x = llama_batch_ext_add_embd(b.get(), 0, e);
                const llama_pos p[4] = { k.pos[3*(i+j)], k.pos[3*(i+j)+1], k.pos[3*(i+j)+2], 0 };
                llama_batch_ext_set_pos(b.get(), x, p);
                llama_batch_ext_set_output_logits(b.get(), x, true);
            }
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b.get())) { fprintf(stderr, "picture decode failed\n"); return 4; }
            for (int j = 0; j < k.n_img; j++) fwrite(llama_get_logits_ith(ctx, j), sizeof(float), nv, out);
            i += k.n_img;
        }
        std::vector<llama_token> got;
        int at = k.n_past;
        for (int g = 0; g < gen; g++) {
            const float * lg = llama_get_logits_ith(ctx, 0);
            int best = 0; for (int j = 1; j < nv; j++) if (lg[j] > lg[best]) best = j;
            got.push_back(best);
            if (g + 1 == gen) break;
            text_step(best, at++);
        }
        fclose(out);
        { FILE * f = fopen((k.prefix + ".gen").c_str(), "w"); for (size_t i = 0; i < got.size(); i++) fprintf(f, "%s%d", i ? "," : "", got[i]); fclose(f); }
        if (g_routes) { fclose(g_routes); fclose(g_router); g_routes = g_router = nullptr; }
        printf("%s: ", k.prefix.c_str());
        for (llama_token t : got) { char s[256]; const int n = llama_token_to_piece(vocab, t, s, sizeof s, 0, true); fwrite(s, 1, n > 0 ? n : 0, stdout); }
        printf("\n");
        fflush(stdout);
    }
    b.reset();
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
