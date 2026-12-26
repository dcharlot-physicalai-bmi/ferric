// qwen4exp_layers: run the reference (llama.cpp, the snapshot that knows qwen4exp) on EXACT token
// ids on the CPU and print, for every named graph tensor, its shape, sum and sum of squares, in
// execution order. The ferric side prints the same numbers with FERRIC_Q4_TRACE=1
// (examples/qwen4exp_logits), so the first tensor that differs names the block and the step.
//
// build (from the llama.cpp snapshot, after tools/kiln-ref/build.sh built its libraries in $B):
//   c++ -O2 -std=c++17 -Iinclude -Iggml/include qwen4exp_layers.cpp $(find $B -name '*.a') $(find $B -name '*.a') \
//     -framework Accelerate -framework Metal -framework MetalKit -framework Foundation -lpthread -o qwen4exp_layers
// usage: qwen4exp_layers <model.gguf> <id,id,...> [name-substring ...]
//   QWEN4_NGL=99 [QWEN4_UBATCH=1] [QWEN4_ROUTES=routes.txt] [QWEN4_ROUTER=router.bin] qwen4exp_layers <model.gguf> <id,id,...> [--out logits.bin --gen N]
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <string>
#include <vector>

static std::vector<std::string> g_filters;
static std::vector<char> g_buf;

// QWEN4_ROUTES=<file>: instead of the sums, write the experts each block's router chose, one line
// per block and position in the format of ferric's FERRIC_Q4_ROUTES (`block position | ids,
// ascending | 0`), to be diffed with scripts/qwen4exp_routes.py.
// QWEN4_ROUTER=<file>: the same decisions as binary records in the layout of ferric's
// FERRIC_Q4_ROUTER (block, position, the chosen experts best first, the router's logits for every
// expert), for scripts/qwen4exp_router.py. Either may be given without the other.
// Positions are counted from the evaluations: every evaluation holds consecutive positions of one
// sequence, and the blocks run in order, so a block index that does not grow starts the next one.
static FILE * g_routes = nullptr;
static FILE * g_router = nullptr;
static int g_base = 0, g_t = 0, g_last_il = 1 << 30;
static std::vector<float> g_logits;
static int g_logits_il = -1;

static bool on_route(struct ggml_tensor * t, bool ask) {
    if (g_router && strncmp(t->name, "ffn_moe_logits-", 15) == 0 && t->type == GGML_TYPE_F32) {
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
    // the top-k is a view of the full argsort: k ids at the head of each column of n_expert
    std::vector<int32_t> ids((size_t) k * T);
    for (int c = 0; c < T; c++) ggml_backend_tensor_get(t, ids.data() + (size_t) c * k, (size_t) c * t->nb[1], (size_t) k * sizeof(int32_t));
    if (g_router) {
        const int ne = T > 0 ? (int) (g_logits.size() / T) : 0;
        if (g_logits_il != il || (size_t) ne * T != g_logits.size() || ne < k) { fprintf(stderr, "QWEN4_ROUTER: no router logits for %s\n", t->name); exit(6); }
        for (int c = 0; c < T; c++) {
            const uint32_t head[2] = { (uint32_t) il, (uint32_t) (g_base + c) };
            fwrite(head, sizeof(uint32_t), 2, g_router);
            fwrite(ids.data() + (size_t) c * k, sizeof(int32_t), k, g_router);
            fwrite(g_logits.data() + (size_t) c * ne, sizeof(float), ne, g_router);
        }
    }
    if (g_routes) {
        for (int c = 0; c < T; c++) {
            std::vector<int32_t> row(ids.begin() + (size_t) c * k, ids.begin() + (size_t) (c + 1) * k);
            std::sort(row.begin(), row.end());
            fprintf(g_routes, "%d %d |", il, g_base + c);
            for (int32_t e : row) fprintf(g_routes, " %d", e);
            fprintf(g_routes, " | 0\n");
        }
    }
    return true;
}

static bool on_eval(struct ggml_tensor * t, bool ask, void *) {
    if (t->name[0] == 0) return false;
    if (g_routes || g_router) return on_route(t, ask);
    if (!g_filters.empty()) {
        bool hit = false;
        for (const auto & f : g_filters) if (strstr(t->name, f.c_str())) { hit = true; break; }
        if (!hit) return false;
    }
    if (t->type != GGML_TYPE_F32) return false;
    // a strided view has no flat byte range to read back
    if (!ggml_is_contiguous(t)) return false;
    if (ask) return true;
    const size_t nb = ggml_nbytes(t);
    g_buf.resize(nb);
    ggml_backend_tensor_get(t, g_buf.data(), 0, nb);
    const float * v = (const float *) g_buf.data();
    const size_t n = nb / sizeof(float);
    double s = 0, ss = 0;
    for (size_t i = 0; i < n; i++) { s += v[i]; ss += (double) v[i] * v[i]; }
    printf("REF %-28s [%lld,%lld,%lld,%lld] sum=%.6f ssq=%.6f first=%.6f last=%.6f\n", t->name,
           (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3], s, ss, v[0], v[n - 1]);
    fflush(stdout);
    return true;
}

int main(int argc, char ** argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s model ids [name-substring ...]\n", argv[0]); return 1; }
    std::vector<llama_token> ids;
    { std::string s = argv[2]; size_t p = 0; while (p < s.size()) { size_t q = s.find(',', p); if (q == std::string::npos) q = s.size(); ids.push_back(atoi(s.substr(p, q - p).c_str())); p = q + 1; } }
    const char * out = nullptr; int gen = 0;
    for (int i = 3; i < argc; i++) {
        if (!strcmp(argv[i], "--out") && i + 1 < argc) out = argv[++i];
        else if (!strcmp(argv[i], "--gen") && i + 1 < argc) gen = atoi(argv[++i]);
        else g_filters.push_back(argv[i]);
    }
    llama_backend_init();
    auto mp = llama_model_default_params();
    // QWEN4_NGL=99 puts the layers on the GPU backend, whose matmuls keep float activations; the
    // CPU backend quantises every activation to 8 bits before a quantised-weight matmul.
    mp.n_gpu_layers = getenv("QWEN4_NGL") ? atoi(getenv("QWEN4_NGL")) : 0;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) { fprintf(stderr, "load failed\n"); return 2; }
    auto cp = llama_context_default_params();
    const int n = (int) ids.size();
    cp.n_ctx = 4096;
    cp.n_batch = cp.n_ubatch = n < 512 ? 512 : n;
    if (getenv("QWEN4_UBATCH")) cp.n_ubatch = atoi(getenv("QWEN4_UBATCH"));
    if (getenv("QWEN4_ROUTES")) g_routes = fopen(getenv("QWEN4_ROUTES"), "w");
    if (getenv("QWEN4_ROUTER")) g_router = fopen(getenv("QWEN4_ROUTER"), "wb");
    cp.n_seq_max = 1;
    cp.type_k = GGML_TYPE_F32; cp.type_v = GGML_TYPE_F32;
    cp.cb_eval = on_eval;
    cp.cb_eval_user_data = nullptr;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "ctx failed\n"); return 3; }
    llama_batch b = llama_batch_init(n, 0, 1);
    for (int i = 0; i < n; i++) { b.token[i] = ids[i]; b.pos[i] = i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = 1; }
    b.n_tokens = n;
    if (llama_decode(ctx, b)) { fprintf(stderr, "decode failed\n"); return 4; }
    // --out/--gen: the logits of every prompt position, then a greedy continuation, in the format
    // of the reference's dumplogits tool, from the SAME run the routing above was recorded in.
    if (out) {
        const llama_vocab * vocab = llama_model_get_vocab(model);
        const int nv = llama_vocab_n_tokens(vocab);
        FILE * f = fopen(out, "wb");
        for (int i = 0; i < n; i++) fwrite(llama_get_logits_ith(ctx, i), sizeof(float), nv, f);
        int pos = n;
        std::vector<llama_token> outids;
        for (int g = 0; g < gen; g++) {
            const float * lg = llama_get_logits_ith(ctx, g == 0 ? n - 1 : 0);
            int best = 0; for (int j = 1; j < nv; j++) if (lg[j] > lg[best]) best = j;
            outids.push_back(best);
            if (g + 1 == gen) break;
            llama_batch one = llama_batch_init(1, 0, 1);
            one.token[0] = best; one.pos[0] = pos++; one.n_seq_id[0] = 1; one.seq_id[0][0] = 0; one.logits[0] = 1; one.n_tokens = 1;
            if (llama_decode(ctx, one)) { fprintf(stderr, "decode gen failed\n"); return 5; }
            fwrite(llama_get_logits_ith(ctx, 0), sizeof(float), nv, f);
            llama_batch_free(one);
        }
        fclose(f);
        printf("n_vocab=%d n=%d\n", nv, n);
        if (gen) { printf("gen="); for (size_t i = 0; i < outids.size(); i++) printf("%s%d", i ? "," : "", outids[i]); printf("\n"); }
    }
    if (g_routes) fclose(g_routes);
    if (g_router) fclose(g_router);
    llama_batch_free(b);
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
