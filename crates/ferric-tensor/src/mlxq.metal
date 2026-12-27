// Tensor-unit products over matrices as an MLX safetensors file stores them, read from the file's own
// bytes, and the dense batched product attention needs. Dispatched through wgpu as passthrough compute
// pipelines (`mlxq.rs`), so they bind the same buffers and record into the same pass as every WGSL kernel.
//
// Same plan as `qgemm.metal`: a 64 x 64 output tile per threadgroup, K walked in slices of 32; each slice is
// staged in threadgroup memory as fp16 (weights formed in f32 first and rounded once) and handed to
// `mpp::tensor_ops::matmul2d`, which accumulates in fp32 over the whole walk.
//
// A safetensors tensor starts wherever the header ends, so the bytes are NOT on the word grid: the file this
// was written for has every tensor three bytes past it. `words4` puts the words together from two halves.
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

#define MT 64
#define NT 64
#define KT 32
#define NTHR 128
#define NONE 0xffffffffu

struct Mat { uint at; uint row0; uint bias; uint pad; };
struct Dims { uint M; uint N; uint K; uint pad; Mat a; Mat b; float scale; uint p1; uint p2; uint p3; };

// Sixteen bytes from byte `p`.
static inline uint4 words4(device const uint* c, uint p) {
    device const uint* q = c + (p >> 2);
    uint sh = 8 * (p & 3);
    uint4 lo = uint4(q[0], q[1], q[2], q[3]);
    if (sh == 0) { return lo; }
    return (lo >> sh) | (uint4(q[1], q[2], q[3], q[4]) << (32 - sh));
}

// Sixteen weights of row `n` from column `k` (a multiple of 16).
// 8-bit affine, groups of 64: `side` holds one word a group, the BF16 scale below the BF16 bias.
static inline void dq16_affine8(device const uint* c, device const uint* side, uint at, uint n, uint k, uint K,
                                threadgroup half* dst) {
    uint e = side[n * (K / 64) + k / 64];
    float s = as_type<float>(e << 16), b = as_type<float>(e & 0xffff0000u);
    uint4 w = words4(c, at + n * K + k);
    for (uint i = 0; i < 4; ++i) { *((threadgroup half4*)dst + i) = half4(float4(as_type<uchar4>(w[i])) * s + b); }
}
static inline void dq16_bf16(device const uint* c, device const uint* side, uint at, uint n, uint k, uint K,
                             threadgroup half* dst) {
    uint p = at + 2 * (n * K + k);
    for (uint i = 0; i < 2; ++i) {
        uint4 w = words4(c, p + 16 * i);
        float4 lo = as_type<float4>(w << 16), hi = as_type<float4>(w & 0xffff0000u);
        *((threadgroup half4*)dst + 2 * i) = half4(float4(lo.x, hi.x, lo.y, hi.y));
        *((threadgroup half4*)dst + 2 * i + 1) = half4(float4(lo.z, hi.z, lo.w, hi.w));
    }
}

// MODE 0  y = x·Aᵀ + a
//      1  y = silu(x·Aᵀ + a) * (x·Bᵀ + b)
//      2  y = (x·Aᵀ + a) * sigmoid(x·Bᵀ + b)
//      3  y = res + scale * (x·Aᵀ + a)
// In 1 and 2 a tile's 64 weight rows are 32 of A and the same 32 of B, so both halves are in hand at the end.
#define FILE_MM(NAME, DQ, MODE)                                                                        \
kernel void NAME(device const float* x    [[buffer(0)]],                                               \
                 device const uint*  ca   [[buffer(1)]],                                               \
                 device const uint*  sa   [[buffer(2)]],                                               \
                 device const uint*  cb   [[buffer(3)]],                                               \
                 device const uint*  sb   [[buffer(4)]],                                               \
                 device const float* res  [[buffer(5)]],                                               \
                 device float*       out  [[buffer(6)]],                                               \
                 constant Dims&      d    [[buffer(7)]],                                               \
                 uint2  tg [[threadgroup_position_in_grid]],                                           \
                 ushort t  [[thread_index_in_threadgroup]])                                            \
{                                                                                                      \
    threadgroup half sx[MT * KT];                                                                      \
    threadgroup half sw[NT * KT];                                                                      \
    threadgroup float sc[MT * NT];                                                                     \
    const bool two = MODE == 1 || MODE == 2;                                                           \
    const uint cols = two ? NT / 2 : NT;                                                               \
    const uint m0 = tg.y * MT, n0 = tg.x * cols;                                                       \
    auto tX = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sx, dextents<int32_t, 2>(KT, MT)); \
    auto tW = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sw, dextents<int32_t, 2>(KT, NT)); \
    constexpr auto desc = matmul2d_descriptor(MT, NT, KT, false, true, false,                          \
                                              matmul2d_descriptor::mode::multiply_accumulate);         \
    matmul2d<desc, execution_simdgroups<4>> mm;                                                        \
    auto cT = mm.get_destination_cooperative_tensor<decltype(tX), decltype(tW), float>();              \
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) { if (cT.is_valid_element(i)) cT[i] = 0; }        \
    for (uint k0 = 0; k0 < d.K; k0 += KT) {                                                            \
        for (uint e = t; e < MT * KT / 4; e += NTHR) {                                                 \
            uint r = e / (KT / 4), c4 = e % (KT / 4), m = m0 + r;                                      \
            float4 v = m < d.M ? *((device const float4*)(x + m * d.K + k0) + c4) : float4(0);         \
            *((threadgroup half4*)(sx + r * KT) + c4) = half4(v);                                      \
        }                                                                                              \
        for (uint e = t; e < NT * 2; e += NTHR) {                                                      \
            uint r = e >> 1, h = e & 1;                                                                \
            bool second = two && r >= NT / 2;                                                          \
            uint o = min(n0 + (second ? r - NT / 2 : r), d.N - 1);                                     \
            threadgroup half* dst = sw + r * KT + 16 * h;                                              \
            if (second) { DQ(cb, sb, d.b.at, d.b.row0 + o, k0 + 16 * h, d.K, dst); }                   \
            else        { DQ(ca, sa, d.a.at, d.a.row0 + o, k0 + 16 * h, d.K, dst); }                   \
        }                                                                                              \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                               \
        mm.run(tX, tW, cT);                                                                            \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                               \
    }                                                                                                  \
    auto tC = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sc, dextents<int32_t, 2>(NT, MT)); \
    cT.store(tC);                                                                                      \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                                   \
    for (uint e = t; e < MT * cols; e += NTHR) {                                                       \
        uint r = e / cols, c = e % cols, m = m0 + r, n = n0 + c;                                       \
        if (m >= d.M || n >= d.N) { continue; }                                                        \
        float a = sc[r * NT + c];                                                                      \
        if (d.a.bias != NONE) { a += as_type<float>(sa[d.a.bias + d.a.row0 + n]); }                    \
        if (two) {                                                                                     \
            float b = sc[r * NT + NT / 2 + c];                                                         \
            if (d.b.bias != NONE) { b += as_type<float>(sb[d.b.bias + d.b.row0 + n]); }                \
            a = MODE == 1 ? (a / (1.0f + exp(-a))) * b : a / (1.0f + exp(-b));                         \
        }                                                                                              \
        if (MODE == 3) { a = res[m * d.N + n] + d.scale * a; }                                         \
        out[m * d.N + n] = a;                                                                          \
    }                                                                                                  \
}

FILE_MM(mlx_affine8_plain,  dq16_affine8, 0)
FILE_MM(mlx_affine8_swiglu, dq16_affine8, 1)
FILE_MM(mlx_affine8_glu,    dq16_affine8, 2)
FILE_MM(mlx_affine8_add,    dq16_affine8, 3)
FILE_MM(mlx_bf16_plain,     dq16_bf16, 0)
FILE_MM(mlx_bf16_swiglu,    dq16_bf16, 1)
FILE_MM(mlx_bf16_glu,       dq16_bf16, 2)
FILE_MM(mlx_bf16_add,       dq16_bf16, 3)

// y[h, m, n] = scale * sum_k a[h, m, k] * w[h, n, k], every operand strided, H of them side by side: with the
// strides of [T, heads * width] rows this is both halves of attention with nothing rearranged first.
struct Bmm { uint M; uint N; uint K; uint H; uint am; uint ak; uint ah; uint wn; uint wk; uint wh; uint om; uint oh;
             float scale; uint p1; uint p2; uint p3; };
kernel void mm_strided(device const float* a   [[buffer(0)]],
                       device const float* w   [[buffer(1)]],
                       device float*       out [[buffer(2)]],
                       constant Bmm&       d   [[buffer(3)]],
                       uint3  tg [[threadgroup_position_in_grid]],
                       ushort t  [[thread_index_in_threadgroup]])
{
    threadgroup half sx[MT * KT];
    threadgroup half sw[NT * KT];
    threadgroup float sc[MT * NT];
    const uint m0 = tg.y * MT, n0 = tg.x * NT, h = tg.z;
    auto tX = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sx, dextents<int32_t, 2>(KT, MT));
    auto tW = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sw, dextents<int32_t, 2>(KT, NT));
    constexpr auto desc = matmul2d_descriptor(MT, NT, KT, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> mm;
    auto cT = mm.get_destination_cooperative_tensor<decltype(tX), decltype(tW), float>();
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) { if (cT.is_valid_element(i)) cT[i] = 0; }
    for (uint k0 = 0; k0 < d.K; k0 += KT) {
        for (uint e = t; e < MT * KT; e += NTHR) {
            uint r = e / KT, k = k0 + e % KT, m = m0 + r;
            sx[e] = m < d.M && k < d.K ? half(a[h * d.ah + m * d.am + k * d.ak]) : half(0);
        }
        for (uint e = t; e < NT * KT; e += NTHR) {
            uint r = e / KT, k = k0 + e % KT, n = n0 + r;
            sw[e] = n < d.N && k < d.K ? half(w[h * d.wh + n * d.wn + k * d.wk]) : half(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mm.run(tX, tW, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    auto tC = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sc, dextents<int32_t, 2>(NT, MT));
    cT.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = t; e < MT * NT; e += NTHR) {
        uint r = e / NT, c = e % NT, m = m0 + r, n = n0 + c;
        if (m < d.M && n < d.N) { out[h * d.oh + m * d.om + n] = d.scale * sc[e]; }
    }
}
