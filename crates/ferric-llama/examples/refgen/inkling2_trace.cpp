// inkling2_trace: the reference side of the Inkling 2 block-by-block check
// (scripts/inkling2_vs_reference.sh, phase "blocks").
//
// The same loop as the reference logit tool (exact token ids in, float32 logits out, optional greedy
// continuation), plus a per-node callback that can print or dump named graph tensors. It links
// against an UNMODIFIED llama.cpp build (written against snapshot 4530d1c836d8); it changes no numbers.
//
//   inkling2_trace model ids out.bin [--gen N] [--ngl N] [--nooffload] [--noflash] [--threads N]
//                  [--trace prefix,prefix,...] [--dump] [--whole] [--traceall N] [--pos P]
//                  [--ubatch N] [--router FILE]
//
//   --nooffload   no device at all: every op runs in ggml's host kernels (nothing is created on a GPU)
//   --noflash     the mul_mat + soft_max attention path instead of the flash kernel (whose K.Q dot
//                 products run in half precision on ARM)
//   --trace       print sum / abs-sum of every node whose name starts with one of the prefixes
//   --dump        also write each traced tensor as raw f32 to refd/<name>.f32 (mkdir refd first)
//   --whole       sums over the whole tensor instead of its last row
//   --traceall N  print the first N nodes with their op and sources (to read the graph)
//   --pos P       feed the ids at positions P.. instead of 0.. (an empty cache; reaches the
//                 log-scaled positions past attention.log_scale_floor without a long prompt)
//   --ubatch N    the micro-batch (default: the whole prompt); 16 keeps the GPU kernels on f32
//                 activations, see scripts/inkling2_vs_reference.sh
//   --router FILE record every routing decision instead of tracing: one binary record per layer
//                 visit and position, all little-endian: visit (u32, in the order the visits run,
//                 not the cache slot), position (u32), the experts taken (u32 each) and the
//                 selection score of every expert (f32 each: sigmoid(logit) + bias, what the top-k
//                 ranks). The layout of ferric's FERRIC_INKLING2_ROUTER; scripts/qwen4exp_router.py
//                 compares two such files and FERRIC_INKLING2_ROUTES_FROM imposes one
//
// Build (macOS, next to a llama.cpp build tree B of source tree S):
//   c++ -O2 -std=c++17 -I$S/include -I$S/ggml/include inkling2_trace.cpp $(find $B -name '*.a') $(find $B -name '*.a') \
//       -framework Accelerate -framework Metal -framework MetalKit -framework Foundation -lpthread -o inkling2_trace
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <cmath>

static std::vector<std::string> g_pref;
static int g_all = 0, g_seen = 0; static bool g_whole = false, g_dump = false;
// --router: the visit a decision belongs to is counted, because the cache slots do not run in order
// (the core's later passes own the slots past the physical layers, the coda runs last). Slot 0 opens
// an evaluation, and an evaluation holds consecutive positions of one sequence.
static FILE * g_router = nullptr;
static int g_visit = -1, g_base = 0, g_t = 0;
static std::vector<float> g_scores;
static std::string g_scores_of;
static bool on_router(struct ggml_tensor * t, bool ask) {
    if (!strncmp(t->name, "ffn_moe_probs_biased-", 21) && t->type == GGML_TYPE_F32) {
        if (ask) return true;
        g_scores.resize(ggml_nelements(t));
        ggml_backend_tensor_get(t, g_scores.data(), 0, ggml_nbytes(t));
        g_scores_of = t->name + 21;
        return true;
    }
    if (strncmp(t->name, "ffn_moe_topk-", 13) || t->type != GGML_TYPE_I32) return false;
    if (ask) return true;
    const int slot = atoi(t->name + 13), k = (int) t->ne[0], T = (int) t->ne[1];
    if (slot == 0) { g_base += g_t; g_visit = -1; }
    g_visit++;
    g_t = T;
    const int ne = T > 0 ? (int) (g_scores.size() / T) : 0;
    if (g_scores_of != t->name + 13 || (size_t) ne * T != g_scores.size() || ne < k) { fprintf(stderr, "--router: no selection scores for %s\n", t->name); exit(6); }
    std::vector<int32_t> ids(k);
    for (int c = 0; c < T; c++) {
        // the top-k is a view of the full argsort: k ids at the head of each column of n_expert
        ggml_backend_tensor_get(t, ids.data(), (size_t) c * t->nb[1], (size_t) k * sizeof(int32_t));
        const uint32_t head[2] = { (uint32_t) g_visit, (uint32_t) (g_base + c) };
        fwrite(head, sizeof(uint32_t), 2, g_router);
        fwrite(ids.data(), sizeof(int32_t), k, g_router);
        fwrite(g_scores.data() + (size_t) c * ne, sizeof(float), ne, g_router);
    }
    return true;
}
static bool cb(struct ggml_tensor * t, bool ask, void *) {
    if (g_router) return on_router(t, ask);
    bool hit = false;
    for (auto & p : g_pref) if (!strncmp(t->name, p.c_str(), p.size())) { hit = true; break; }
    if (g_all > 0) { if (ask) { hit = g_seen < g_all; g_seen++; return hit; } hit = true; }
    if (ask) return hit;
    if (!hit) return true;
    size_t n = ggml_nelements(t);
    if (n == 0) { fprintf(stderr, "REF %s empty\n", t->name); return true; }
    if (g_all > 0) fprintf(stderr, "OP %s <-", ggml_op_name(t->op));
    if (g_all > 0) { for (int i = 0; i < 4 && t->src[i]; i++) fprintf(stderr, " %s(%s)", t->src[i]->name, ggml_type_name(t->src[i]->type)); fprintf(stderr, "\n"); }
    if (t->type == GGML_TYPE_F32) {
        std::vector<float> d(n);
        ggml_backend_tensor_get(t, d.data(), 0, n * sizeof(float));
        int last_dim = 0; for (int i = 1; i < 4; i++) if (t->ne[i] > 1) last_dim = i;
        size_t row = (last_dim == 0 || g_whole) ? n : n / t->ne[last_dim];
        double s = 0, a = 0; for (size_t i = n - row; i < n; i++) { s += d[i]; a += fabs(d[i]); }
        if (g_dump) { std::string fn = std::string("refd/") + t->name + ".f32"; for (auto & ch : fn) if (ch == ' ' || ch == '(' || ch == ')') ch = '_'; FILE * df = fopen(fn.c_str(), "wb"); if (df) { fwrite(d.data(), 4, n, df); fclose(df); } }
        fprintf(stderr, "REF %s [%lld,%lld,%lld,%lld] sum %.6f abs %.6f first %.6f %.6f %.6f\n", t->name,
                (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3], s, a,
                d[n - row], row > 1 ? d[n - row + 1] : 0.f, row > 2 ? d[n - row + 2] : 0.f);
    } else if (t->type == GGML_TYPE_I32) {
        std::vector<int32_t> d(n);
        ggml_backend_tensor_get(t, d.data(), 0, n * sizeof(int32_t));
        fprintf(stderr, "REF %s i32 [%lld,%lld]:", t->name, (long long) t->ne[0], (long long) t->ne[1]);
        size_t row = t->ne[0]; for (size_t i = n - row; i < n; i++) fprintf(stderr, " %d", d[i]);
        fprintf(stderr, "\n");
    }
    return true;
}

int main(int argc, char ** argv) {
    if (argc < 4) { fprintf(stderr, "usage\n"); return 1; }
    std::vector<llama_token> ids;
    { std::string s = argv[2]; size_t p = 0; while (p < s.size()) { size_t q = s.find(',', p); if (q == std::string::npos) q = s.size(); ids.push_back(atoi(s.substr(p, q - p).c_str())); p = q + 1; } }
    const char * out = argv[3];
    int gen = 0, ngl = 0, threads = 0, pos0 = 0, ub = 0; bool offload = true, noflash = false;
    for (int i = 4; i < argc; i++) {
        if (!strcmp(argv[i], "--gen")) gen = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--ngl")) ngl = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--threads")) threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--pos")) pos0 = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--ubatch")) ub = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--router")) { g_router = fopen(argv[++i], "wb"); if (!g_router) return 7; }
        else if (!strcmp(argv[i], "--nooffload")) offload = false;
        else if (!strcmp(argv[i], "--whole")) g_whole = true;
        else if (!strcmp(argv[i], "--dump")) g_dump = true;
        else if (!strcmp(argv[i], "--traceall")) g_all = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--noflash")) noflash = true;
        else if (!strcmp(argv[i], "--trace")) { std::string s = argv[++i]; size_t p = 0; while (p < s.size()) { size_t q = s.find(',', p); if (q == std::string::npos) q = s.size(); g_pref.push_back(s.substr(p, q - p)); p = q + 1; } }
    }
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = ngl;
    // --nooffload: no device at all, so nothing is created on the GPU (host kernels only)
    static ggml_backend_dev_t no_devices[] = { nullptr };
    if (!offload && ngl == 0) mp.devices = no_devices;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 2;
    const int nv = llama_vocab_n_tokens(llama_model_get_vocab(model));
    auto cp = llama_context_default_params();
    const int n = (int) ids.size();
    cp.n_ctx = 4096;
    cp.n_batch = cp.n_ubatch = n < 512 ? 512 : n;
    if (ub > 0) cp.n_ubatch = ub;
    cp.n_seq_max = 1;
    cp.type_k = GGML_TYPE_F32; cp.type_v = GGML_TYPE_F32;
    cp.op_offload = offload;
    if (noflash) cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    if (threads > 0) { cp.n_threads = threads; cp.n_threads_batch = threads; }
    g_base = pos0;
    if (!g_pref.empty() || g_all > 0 || g_router) { cp.cb_eval = cb; cp.cb_eval_user_data = nullptr; }
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) return 3;
    llama_batch b = llama_batch_init(n, 0, 1);
    for (int i = 0; i < n; i++) { b.token[i] = ids[i]; b.pos[i] = pos0 + i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = 1; }
    b.n_tokens = n;
    if (llama_decode(ctx, b)) return 4;
    FILE * f = fopen(out, "wb");
    for (int i = 0; i < n; i++) fwrite(llama_get_logits_ith(ctx, i), sizeof(float), nv, f);
    int last = n - 1, pos = pos0 + n;
    std::vector<llama_token> outids;
    for (int g = 0; g < gen; g++) {
        const float * lg = llama_get_logits_ith(ctx, g == 0 ? last : 0);
        int best = 0; for (int j = 1; j < nv; j++) if (lg[j] > lg[best]) best = j;
        outids.push_back(best);
        if (g + 1 == gen) break;
        llama_batch one = llama_batch_init(1, 0, 1);
        one.token[0] = best; one.pos[0] = pos++; one.n_seq_id[0] = 1; one.seq_id[0][0] = 0; one.logits[0] = 1; one.n_tokens = 1;
        if (llama_decode(ctx, one)) return 5;
        fwrite(llama_get_logits_ith(ctx, 0), sizeof(float), nv, f);
        llama_batch_free(one);
    }
    fclose(f);
    if (g_router) fclose(g_router);
    printf("n_vocab=%d n=%d\n", nv, n);
    if (gen) { printf("gen="); for (size_t i = 0; i < outids.size(); i++) printf("%s%d", i ? "," : "", outids[i]); printf("\n"); }
    // the Metal device refuses to be torn down at exit while a context still holds buffers on it
    llama_batch_free(b);
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
