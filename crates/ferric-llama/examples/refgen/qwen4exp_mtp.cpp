// qwen4exp_mtp: run the reference's next-N draft block (the "MTP" context of llama.cpp, the
// snapshot that knows qwen4exp) on EXACT token ids, the way its speculative driver feeds it
// (common/speculative.cpp, common_speculative_impl_draft_mtp), and dump what it computes.
//
// The draft block is fed pairs: the token at position p with the trunk's wide residual of
// position p - 1 (zeros for the first token). The trunk's logits at p - 1 chose token p; the
// block's logits at p guess token p + 1 without running the trunk on token p. A draft then
// chains: the block's own wide residual stands in for the trunk's at the next step.
//
// Written to out.bin, float32, n_vocab per row:
//   rows 0..n-1      the draft block's logits at every prompt position (catch-up pairs)
//   rows n..n+K-1    a draft chain of K steps from the trunk's greedy token after the prompt
// --h <file>  writes the trunk's wide residual of every prompt position (float32, n_embd_out per
//             row), so the other side can run the block on the same inputs.
// --hd <file> writes the block's own wide residual of every row above, in the same order.
// Both contexts run on the GPU backend fed one token per micro-batch (float activations).
//
// build: as qwen4exp_layers.cpp (the line at the top of that file), with this file's name.
// usage: qwen4exp_mtp <model.gguf> <id,id,...> <out.bin> [--draft K] [--h trunk_h.bin] [--hd draft_h.bin]
#include "llama.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static int argmax(const float * v, int n) { int b = 0; for (int j = 1; j < n; j++) if (v[j] > v[b]) b = j; return b; }

int main(int argc, char ** argv) {
    if (argc < 4) { fprintf(stderr, "usage: %s model ids out.bin [--draft K] [--h trunk_h.bin] [--hd draft_h.bin]\n", argv[0]); return 1; }
    std::vector<llama_token> ids;
    { std::string s = argv[2]; size_t p = 0; while (p < s.size()) { size_t q = s.find(',', p); if (q == std::string::npos) q = s.size(); ids.push_back(atoi(s.substr(p, q - p).c_str())); p = q + 1; } }
    int n_draft = 4; const char * h_out = nullptr; const char * hd_out = nullptr;
    for (int i = 4; i < argc; i++) {
        if (!strcmp(argv[i], "--draft") && i + 1 < argc) n_draft = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--h") && i + 1 < argc) h_out = argv[++i];
        else if (!strcmp(argv[i], "--hd") && i + 1 < argc) hd_out = argv[++i];
    }
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    mp.load_mtp = true;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) { fprintf(stderr, "load failed\n"); return 2; }
    const int nv = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const int n = (int) ids.size();
    const size_t nh = (size_t) llama_model_n_embd_out(model);

    auto cp = llama_context_default_params();
    cp.n_ctx = 4096;
    cp.n_batch = n < 512 ? 512 : n;
    cp.n_ubatch = 1;
    cp.n_seq_max = 1;
    cp.type_k = GGML_TYPE_F32; cp.type_v = GGML_TYPE_F32;
    llama_context * tgt = llama_init_from_model(model, cp);
    if (!tgt) { fprintf(stderr, "target context failed\n"); return 3; }
    llama_set_embeddings_nextn(tgt, true, false);
    auto cd = cp;
    cd.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
    cd.n_rs_seq = 0;
    cd.ctx_other = tgt;
    llama_context * dft = llama_init_from_model(model, cd);
    if (!dft) { fprintf(stderr, "draft (MTP) context failed\n"); return 3; }
    llama_set_embeddings_nextn(dft, true, false);

    // the trunk on the prompt: logits of the last position, wide residual of every position
    llama_batch_ext * bt = llama_batch_ext_init(tgt);
    for (int i = 0; i < n; i++) {
        const int32_t idx = llama_batch_ext_add_token(bt, 0, ids[i]);
        const llama_pos pos = i;
        if (idx < 0 || !llama_batch_ext_set_pos(bt, idx, &pos) || !llama_batch_ext_set_output_logits(bt, idx, true)) { fprintf(stderr, "target batch failed at %d\n", i); return 4; }
    }
    if (llama_process(tgt, LLAMA_PROCESS_TYPE_DECODE, bt)) { fprintf(stderr, "target decode failed\n"); return 4; }
    std::vector<float> H((size_t) n * nh);
    for (int i = 0; i < n; i++) {
        const float * h = llama_get_embeddings_nextn_ith(tgt, i);
        if (!h) { fprintf(stderr, "no trunk residual for position %d\n", i); return 4; }
        memcpy(H.data() + (size_t) i * nh, h, nh * sizeof(float));
    }
    const int id_last = argmax(llama_get_logits_ith(tgt, n - 1), nv);
    if (h_out) { FILE * f = fopen(h_out, "wb"); fwrite(H.data(), sizeof(float), H.size(), f); fclose(f); }

    FILE * f = fopen(argv[3], "wb");
    FILE * fd = hd_out ? fopen(hd_out, "wb") : nullptr;
    // catch-up: token p with the trunk's residual of p - 1
    std::vector<float> zeros(nh, 0.0f);
    llama_batch_ext * bd = llama_batch_ext_init(dft);
    for (int k = 0; k < n; k++) {
        const int32_t idx = llama_batch_ext_add_token(bd, 0, ids[k]);
        const llama_pos pos = k;
        const llama_embd st = { k == 0 ? zeros.data() : H.data() + (size_t) (k - 1) * nh, 1, nh };
        if (idx < 0 || !llama_batch_ext_set_pos(bd, idx, &pos) || !llama_batch_ext_set_embd_state(bd, idx, st) || !llama_batch_ext_set_output_logits(bd, idx, true)) { fprintf(stderr, "draft batch failed at %d\n", k); return 5; }
    }
    if (llama_process(dft, LLAMA_PROCESS_TYPE_DECODE, bd)) { fprintf(stderr, "draft catch-up decode failed\n"); return 5; }
    for (int k = 0; k < n; k++) {
        fwrite(llama_get_logits_ith(dft, k), sizeof(float), nv, f);
        if (fd) fwrite(llama_get_embeddings_nextn_ith(dft, k), sizeof(float), nh, fd);
    }
    // the draft chain
    std::vector<float> h_cur(H.end() - nh, H.end());
    std::vector<int> drafts;
    int tok = id_last;
    for (int j = 0; j < n_draft; j++) {
        llama_batch_ext_clear(bd);
        const int32_t idx = llama_batch_ext_add_token(bd, 0, tok);
        const llama_pos pos = n + j;
        const llama_embd st = { h_cur.data(), 1, nh };
        if (idx < 0 || !llama_batch_ext_set_pos(bd, idx, &pos) || !llama_batch_ext_set_embd_state(bd, idx, st) || !llama_batch_ext_set_output_logits(bd, idx, true)) { fprintf(stderr, "draft step %d batch failed\n", j); return 6; }
        if (llama_process(dft, LLAMA_PROCESS_TYPE_DECODE, bd)) { fprintf(stderr, "draft step %d failed\n", j); return 6; }
        const float * lg = llama_get_logits_ith(dft, idx);
        fwrite(lg, sizeof(float), nv, f);
        tok = argmax(lg, nv);
        drafts.push_back(tok);
        const float * h = llama_get_embeddings_nextn_ith(dft, idx);
        if (!h) { fprintf(stderr, "no draft residual at step %d\n", j); return 6; }
        if (fd) fwrite(h, sizeof(float), nh, fd);
        h_cur.assign(h, h + nh);
    }
    fclose(f);
    if (fd) fclose(fd);
    printf("n_vocab=%d n=%d n_h=%zu\n", nv, n, nh);
    printf("id_last=%d\n", id_last);
    printf("draft="); for (size_t i = 0; i < drafts.size(); i++) printf("%s%d", i ? "," : "", drafts[i]); printf("\n");
    llama_batch_ext_free(bt);
    llama_batch_ext_free(bd);
    llama_free(dft);
    llama_free(tgt);
    llama_model_free(model);
    return 0;
}
