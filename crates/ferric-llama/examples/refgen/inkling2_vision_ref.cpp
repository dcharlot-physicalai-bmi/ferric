// inkling2_vision_ref: the reference side of the Inkling 2 picture check
// (scripts/inkling2_vision_vs_reference.sh).
//
// Runs pictures through llama.cpp's own preprocessing, vision graph and text model, and writes every
// stage as raw float32. It links against an UNMODIFIED llama.cpp build (written against snapshot
// 4530d1c836d8) and changes no numbers: the stages are read through the scheduler's eval callback.
//
//   inkling2_vision_ref <model.gguf> <mmproj.gguf> <outdir> [options] <name>=<picture.ppm>=<prompt.txt> ...
//
//   --tower-only   stop after the vision rows (reads only the vocabulary of the text model)
//   --dev X        where the TOWER runs: blas (default), cpu or gpu. BLAS multiplies the dequantized
//                  weights by float32 activations; the cpu kernels first round activations to 8 bits
//                  and the gpu kernels round weights and activations to half precision
//   --flash        the flash attention kernel in the tower (keys and values in half precision)
//   --gen N        N greedy steps after the prompt
//   --router       also record every routing decision of the text model in <name>.rt, in the layout of
//                  inkling2_trace --router. Reading the scores splits the graph, so the logits move a
//                  little; <name>.logits.f32 are then the logits that go with this routing
//   --ngl N, --ubatch N   the text model's offload and micro-batch (default 99 and 16: the path that
//                  keeps activations in float32, see scripts/inkling2_vs_reference.sh)
//
// A prompt file holds the rendered prompt with "<__media__>" where the picture goes; the reference
// puts its own <|content_image|> in front of the picture's rows. Written per job:
//   <name>.ids           the prompt's token ids, -1 at every position a picture row fills
//   <name>.<stage>.f32   inp_raw (channels first), patch_embd, embeddings, pre_ln, layer_out-<i>,
//                        pixel_shuffle, projected
//   <name>.rows.f32      what the text model is given
//   <name>.logits.f32    n_vocab per row: one row per prompt position, then one per greedy step
//   <name>.gen           the greedy ids
//
// Build (macOS, next to a llama.cpp build tree B of source tree S):
//   c++ -O2 -std=c++17 -I$S/include -I$S/ggml/include -I$S/tools/mtmd inkling2_vision_ref.cpp $(find $B -name '*.a') $(find $B -name '*.a')
//       -framework Accelerate -framework Metal -framework MetalKit -framework Foundation -lpthread -o inkling2_vision_ref
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "mtmd.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

static std::string g_base; // <outdir>/<name> of the running job, empty = dump nothing

static void write_f32(const std::string & path, const float * d, size_t n) {
    FILE * f = fopen(path.c_str(), "wb");
    if (!f || fwrite(d, 4, n, f) != n) { fprintf(stderr, "cannot write %s\n", path.c_str()); exit(9); }
    fclose(f);
}

static void dump(const ggml_tensor * t, const char * stage) {
    if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) { fprintf(stderr, "%s is not a contiguous f32 tensor\n", stage); exit(9); }
    std::vector<float> d(ggml_nelements(t));
    ggml_backend_tensor_get(t, d.data(), 0, d.size() * 4);
    write_f32(g_base + "." + stage + ".f32", d.data(), d.size());
}

static bool on_node(ggml_tensor * t, bool ask, void *) {
    if (g_base.empty()) return !ask;
    static const char * const exact[] = { "patch_embd", "embeddings", "pre_ln", "pixel_shuffle", "projected" };
    bool hit = t->op == GGML_OP_IM2COL || !strncmp(t->name, "layer_out-", 10);
    for (const char * e : exact) hit = hit || !strcmp(t->name, e);
    if (ask) return hit;
    if (t->op == GGML_OP_IM2COL) dump(t->src[1], "inp_raw"); // the pixels, as the convolution sees them
    else if (hit) dump(t, t->name);
    return true;
}

// --router, as in inkling2_trace.cpp: the visit is counted (slot 0 opens an evaluation of consecutive
// positions), because the cache slots of a looped model do not run in order.
static FILE * g_router = nullptr;
static int g_visit = -1, g_first = 0, g_t = 0;
static std::vector<float> g_scores;
static std::string g_scores_of;
static bool on_router(ggml_tensor * t, bool ask, void *) {
    if (!strncmp(t->name, "ffn_moe_probs_biased-", 21) && t->type == GGML_TYPE_F32) {
        if (ask) return true;
        g_scores.resize(ggml_nelements(t));
        ggml_backend_tensor_get(t, g_scores.data(), 0, ggml_nbytes(t));
        g_scores_of = t->name + 21;
        return true;
    }
    if (strncmp(t->name, "ffn_moe_topk-", 13) || t->type != GGML_TYPE_I32) return !ask;
    if (ask) return true;
    const int slot = atoi(t->name + 13), k = (int) t->ne[0], T = (int) t->ne[1];
    if (slot == 0) { g_first += g_t; g_visit = -1; }
    g_visit++;
    g_t = T;
    const int ne = T > 0 ? (int) (g_scores.size() / T) : 0;
    if (g_scores_of != t->name + 13 || (size_t) ne * T != g_scores.size() || ne < k) { fprintf(stderr, "--router: no selection scores for %s\n", t->name); exit(6); }
    std::vector<int32_t> ids(k);
    for (int c = 0; c < T; c++) {
        ggml_backend_tensor_get(t, ids.data(), (size_t) c * t->nb[1], (size_t) k * sizeof(int32_t));
        const uint32_t head[2] = { (uint32_t) g_visit, (uint32_t) (g_first + c) };
        fwrite(head, sizeof(uint32_t), 2, g_router);
        fwrite(ids.data(), sizeof(int32_t), k, g_router);
        fwrite(g_scores.data() + (size_t) c * ne, sizeof(float), ne, g_router);
    }
    return true;
}

static std::string slurp(const std::string & p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) { fprintf(stderr, "cannot read %s\n", p.c_str()); exit(9); }
    return std::string(std::istreambuf_iterator<char>(f), {});
}

struct Ppm { int w = 0, h = 0; std::string px; };
static Ppm read_ppm(const std::string & path) {
    const std::string s = slurp(path);
    Ppm p; int max = 0, used = 0;
    if (sscanf(s.c_str(), "P6 %d %d %d%n", &p.w, &p.h, &max, &used) != 3 || max != 255) { fprintf(stderr, "%s: not a plain P6 picture\n", path.c_str()); exit(9); }
    p.px = s.substr(used + 1, size_t(p.w) * p.h * 3);
    if (p.px.size() != size_t(p.w) * p.h * 3) { fprintf(stderr, "%s: truncated\n", path.c_str()); exit(9); }
    return p;
}

int main(int argc, char ** argv) {
    std::vector<std::string> pos;
    int gen = 0, ngl = 99, ub = 16; bool tower_only = false, flash = false, router = false; std::string dev = "blas";
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto val = [&]() { if (i + 1 >= argc) { fprintf(stderr, "%s needs a value\n", a.c_str()); exit(1); } return std::string(argv[++i]); };
        if (a == "--gen") gen = atoi(val().c_str());
        else if (a == "--ngl") ngl = atoi(val().c_str());
        else if (a == "--ubatch") ub = atoi(val().c_str());
        else if (a == "--dev") dev = val();
        else if (a == "--tower-only") tower_only = true;
        else if (a == "--flash") flash = true;
        else if (a == "--router") router = true;
        else pos.push_back(a);
    }
    if (pos.size() < 4) { fprintf(stderr, "usage: %s model mmproj outdir [options] name=picture.ppm=prompt.txt ...\n", argv[0]); return 1; }

    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = ngl;
    mp.vocab_only = tower_only;
    llama_model * model = llama_model_load_from_file(pos[0].c_str(), mp);
    if (!model) { fprintf(stderr, "model load failed\n"); return 2; }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int nv = llama_vocab_n_tokens(vocab);

    auto vp = mtmd_context_params_default();
    vp.use_gpu = dev != "cpu";
    if (dev == "blas") {
        vp.device = ggml_backend_dev_by_name("BLAS");
        if (!vp.device) { fprintf(stderr, "this build has no BLAS device\n"); return 2; }
    }
    vp.warmup = false;
    vp.n_threads = 16;
    vp.flash_attn_type = flash ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    vp.cb_eval = on_node;
    mtmd_context * mt = mtmd_init_from_file(pos[1].c_str(), model, vp);
    if (!mt) { fprintf(stderr, "projector load failed\n"); return 2; }

    llama_context * ctx = nullptr;
    if (!tower_only) {
        auto cp = llama_context_default_params();
        cp.n_ctx = 4096;
        cp.n_batch = 4096;
        cp.n_ubatch = ub;
        cp.n_seq_max = 1;
        cp.type_k = GGML_TYPE_F32; cp.type_v = GGML_TYPE_F32;
        if (router) cp.cb_eval = on_router;
        ctx = llama_init_from_model(model, cp);
        if (!ctx) { fprintf(stderr, "context failed\n"); return 3; }
    }

    for (size_t j = 3; j < pos.size(); j++) {
        const size_t e1 = pos[j].find('='), e2 = pos[j].find('=', e1 + 1);
        if (e1 == std::string::npos || e2 == std::string::npos) { fprintf(stderr, "bad job %s\n", pos[j].c_str()); return 1; }
        const std::string name = pos[j].substr(0, e1), base = pos[2] + "/" + name;
        const Ppm pic = read_ppm(pos[j].substr(e1 + 1, e2 - e1 - 1));
        const std::string prompt = slurp(pos[j].substr(e2 + 1));

        mtmd_bitmap * bm = mtmd_bitmap_init(pic.w, pic.h, (const unsigned char *) pic.px.data());
        mtmd_input_chunks * chunks = mtmd_input_chunks_init();
        mtmd_input_text txt { prompt.c_str(), prompt.size(), false, true };
        const mtmd_bitmap * bms[] = { bm };
        if (mtmd_tokenize(mt, chunks, &txt, bms, 1)) { fprintf(stderr, "%s: tokenize failed\n", name.c_str()); return 4; }

        std::vector<llama_token> ids;
        std::vector<float> rows; size_t at = 0, n_img = 0;
        for (size_t c = 0; c < mtmd_input_chunks_size(chunks); c++) {
            const mtmd_input_chunk * ch = mtmd_input_chunks_get(chunks, c);
            if (mtmd_input_chunk_get_type(ch) == MTMD_INPUT_CHUNK_TYPE_TEXT) {
                size_t n = 0; const llama_token * t = mtmd_input_chunk_get_tokens_text(ch, &n);
                ids.insert(ids.end(), t, t + n);
                continue;
            }
            if (n_img) { fprintf(stderr, "%s: more than one picture chunk\n", name.c_str()); return 4; }
            at = ids.size(); n_img = mtmd_input_chunk_get_n_tokens(ch);
            if ((size_t) mtmd_input_chunk_get_n_pos(ch) != n_img) { fprintf(stderr, "a picture row is not one position\n"); return 4; }
            g_base = base;
            const int64_t t0 = ggml_time_ms();
            if (mtmd_encode_chunk(mt, ch)) { fprintf(stderr, "%s: encode failed\n", name.c_str()); return 5; }
            fprintf(stderr, "%s: tower %lld ms (with the stage dumps)\n", name.c_str(), (long long) (ggml_time_ms() - t0));
            g_base.clear();
            std::vector<float> all; // width from the last stage: projected is [width, rows]
            { const std::string s = slurp(base + ".projected.f32"); all.resize(s.size() / 4); memcpy(all.data(), s.data(), s.size()); }
            rows.assign(mtmd_get_output_embd(mt), mtmd_get_output_embd(mt) + all.size());
            write_f32(base + ".rows.f32", rows.data(), rows.size());
            ids.insert(ids.end(), n_img, -1);
        }
        const int n = (int) ids.size(), width = n_img ? (int) (rows.size() / n_img) : 0;
        { FILE * f = fopen((base + ".ids").c_str(), "w"); for (int i = 0; i < n; i++) fprintf(f, "%s%d", i ? "," : "", ids[i]); fprintf(f, "\n"); fclose(f); }
        printf("%s: picture %dx%d, %zu rows of %d at %zu, prompt %d\n", name.c_str(), pic.w, pic.h, n_img, width, at, n);

        if (ctx) {
            llama_memory_clear(llama_get_memory(ctx), true);
            if (router) { g_router = fopen((base + ".rt").c_str(), "wb"); g_first = 0; g_t = 0; }
            FILE * f = fopen((base + ".logits.f32").c_str(), "wb");
            // Three decodes: the ids before the picture, its rows, the ids after it.
            const int cut[4] = { 0, (int) at, (int) (at + n_img), n };
            int last_n = 0;
            for (int p = 0; p < 3; p++) {
                const int m = cut[p + 1] - cut[p];
                if (m == 0) continue;
                llama_batch b = llama_batch_init(m, p == 1 ? width : 0, 1);
                if (p == 1) memcpy(b.embd, rows.data(), rows.size() * 4);
                for (int i = 0; i < m; i++) {
                    if (p != 1) b.token[i] = ids[cut[p] + i];
                    b.pos[i] = cut[p] + i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = 1;
                }
                b.n_tokens = m;
                if (llama_decode(ctx, b)) { fprintf(stderr, "decode failed\n"); return 6; }
                for (int i = 0; i < m; i++) fwrite(llama_get_logits_ith(ctx, i), 4, nv, f);
                last_n = m;
                llama_batch_free(b);
            }
            FILE * g = fopen((base + ".gen").c_str(), "w");
            for (int s = 0, i = last_n - 1; s < gen; s++, i = 0) {
                const float * lg = llama_get_logits_ith(ctx, i);
                int best = 0; for (int k = 1; k < nv; k++) if (lg[k] > lg[best]) best = k;
                fprintf(g, "%s%d", s ? "," : "", best);
                if (s + 1 == gen) break;
                llama_batch one = llama_batch_init(1, 0, 1);
                one.token[0] = best; one.pos[0] = n + s; one.n_seq_id[0] = 1; one.seq_id[0][0] = 0; one.logits[0] = 1; one.n_tokens = 1;
                if (llama_decode(ctx, one)) { fprintf(stderr, "decode failed\n"); return 6; }
                fwrite(llama_get_logits_ith(ctx, 0), 4, nv, f);
                llama_batch_free(one);
            }
            fprintf(g, "\n"); fclose(g); fclose(f);
            if (router) fclose(g_router);
        }
        mtmd_input_chunks_free(chunks);
        mtmd_bitmap_free(bm);
    }
    if (ctx) llama_free(ctx);
    mtmd_free(mt);
    llama_model_free(model);
    return 0;
}
