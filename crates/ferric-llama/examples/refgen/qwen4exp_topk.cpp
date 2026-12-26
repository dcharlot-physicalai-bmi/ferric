// qwen4exp_topk: what std::partial_sort keeps, ties included, on this machine's C++ library.
// The reference picks its selector blocks with `std::partial_sort(tmp, tmp + k, tmp + n, by score
// descending)` (ggml-cpu/ops.cpp, ggml_compute_forward_top_k_f32) and block scores tie often, so
// ferric's `qwen4exp::top_k_kept` has to walk the same heap. This prints cases for its test:
//   n k | score score ... | kept kept ...        (kept sorted ascending)
// build: c++ -O2 -std=c++17 qwen4exp_topk.cpp -o qwen4exp_topk ; run: ./qwen4exp_topk [cases] > fixture.txt
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

struct cmp_top_k {
    const float * data;
    bool operator()(int32_t a, int32_t b) const { return data[a] > data[b]; }
};

int main(int argc, char ** argv) {
    const int cases = argc > 1 ? atoi(argv[1]) : 2000;
    uint64_t s = 0x243f6a8885a308d3ull;
    auto next = [&]() { s = s * 6364136223846793005ull + 1442695040888963407ull; return (uint32_t) (s >> 33); };
    for (int c = 0; c < cases; c++) {
        const int n = 1 + next() % (c % 10 == 0 ? 1400 : 90);
        const int k = 1 + next() % n;
        const int levels = 1 + next() % 6; // few distinct values: many ties
        std::vector<float> score(n);
        for (auto & x : score) x = (float) (next() % levels);
        std::vector<int32_t> tmp(n);
        for (int j = 0; j < n; j++) tmp[j] = j;
        std::partial_sort(tmp.begin(), tmp.begin() + k, tmp.end(), cmp_top_k{score.data()});
        std::sort(tmp.begin(), tmp.begin() + k);
        printf("%d %d |", n, k);
        for (float x : score) printf(" %d", (int) x);
        printf(" |");
        for (int j = 0; j < k; j++) printf(" %d", tmp[j]);
        printf("\n");
    }
    return 0;
}
