// The products of `mlxq.metal` for a FEW rows of x (a flow's 22, a patch's 5) times BF16 matrices. There a slice of
// both operands is staged in threadgroup memory, 64 rows at a time, and the next slice waits for it; run one after
// another, as the layers of a transformer must be, such kernels spend their time waiting. Here nothing is staged: the
// tensor units read x and the weights where they lie, and the four simdgroups of a threadgroup each take a quarter of
// the depth of the same 32 columns. On an M5 Max, 88 rows times [1024, 4096] take 35 us so, and 180 to 250 staged.
//
// The operands enter as they are (f32 and BF16) and the units round them to about eleven bits, towards zero as it
// seems: a product is within 4e-4 of f64's, where BF16 arithmetic is within 2e-3. The sums are fp32.
//
// A cooperative tensor per simdgroup over sliced device tensors is how MLX's `steel_gemm_thin_nax` does it (MIT,
// Copyright 2025 Apple Inc.).
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

#define TN 32
#define TK 64
#define SG 4
#define NONE 0xffffffffu

struct Mat { uint at; uint row0; uint bias; uint pad; };
struct Dims { uint M; uint N; uint K; uint pad; Mat a; Mat b; float scale; uint p1; uint p2; uint p3; };

// MODE 0  y = x·Aᵀ + a        1  y = silu(x·Aᵀ + a) * (x·Bᵀ + b)        3  y = res + scale * (x·Aᵀ + a)
// The matrix must start on an even byte, its rows be a multiple of 32 and its columns of 256; and the buffer of x
// must go on to the end of a tile of TM rows, whatever stands there.
#define THIN_MM(NAME, TM, MODE)                                                                        \
kernel void NAME(device const float* x    [[buffer(0)]],                                               \
                 device const uchar* ca   [[buffer(1)]],                                               \
                 device const uint*  sa   [[buffer(2)]],                                               \
                 device const uchar* cb   [[buffer(3)]],                                               \
                 device const uint*  sb   [[buffer(4)]],                                               \
                 device const float* res  [[buffer(5)]],                                               \
                 device float*       out  [[buffer(6)]],                                               \
                 constant Dims&      d    [[buffer(7)]],                                               \
                 uint2 tg [[threadgroup_position_in_grid]],                                            \
                 uint  sg [[simdgroup_index_in_threadgroup]],                                          \
                 uint  li [[thread_index_in_simdgroup]])                                               \
{                                                                                                      \
    threadgroup float sc[SG * TM * TN];                                                                \
    const uint m0 = tg.x * TM, n0 = tg.y * TN, deep = d.K / SG, k0 = sg * deep;                        \
    typedef dextents<int32_t, 2> E;                                                                    \
    const array<int32_t, 2> strides = {1, int32_t(d.K)};                                               \
    tensor<device float, E, tensor_inline> tx((device float*)x + m0 * d.K + k0, E(deep, TM), strides); \
    tensor<device bfloat, E, tensor_inline> wa((device bfloat*)(ca + d.a.at) + n0 * d.K + k0, E(deep, TN), strides); \
    tensor<device bfloat, E, tensor_inline> wb((device bfloat*)(cb + d.b.at) + n0 * d.K + k0, E(deep, TN), strides); \
    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, true,                           \
                                              matmul2d_descriptor::mode::multiply_accumulate);         \
    matmul2d<desc, execution_simdgroup> mm;                                                            \
    auto x0 = tx.template slice<TK, TM>(0, 0);                                                         \
    auto w0 = wa.template slice<TK, TN>(0, 0);                                                         \
    auto ya = mm.template get_destination_cooperative_tensor<decltype(x0), decltype(w0), float>();     \
    auto yb = mm.template get_destination_cooperative_tensor<decltype(x0), decltype(w0), float>();     \
    for (uint16_t i = 0; i < ya.get_capacity(); ++i) { ya[i] = 0; }                                    \
    if (MODE == 1) { for (uint16_t i = 0; i < yb.get_capacity(); ++i) { yb[i] = 0; } }                 \
    for (uint k = 0; k < deep; k += TK) {                                                              \
        auto xk = tx.template slice<TK, TM>(k, 0);                                                     \
        auto a = wa.template slice<TK, TN>(k, 0);                                                      \
        mm.run(xk, a, ya);                                                                             \
        if (MODE == 1) { auto b = wb.template slice<TK, TN>(k, 0); mm.run(xk, b, yb); }                \
    }                                                                                                  \
    tensor<threadgroup float, extents<int32_t, TN, TM>, tensor_inline> ty(sc + sg * TM * TN, extents<int32_t, TN, TM>()); \
    /* The quarters are added up by all four, a fourth of the rows each. */                            \
    float gate[TM / SG];                                                                               \
    ya.store(ty);                                                                                      \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                                   \
    if (MODE == 1) {                                                                                   \
        for (uint r = 0; r < TM / SG; ++r) {                                                           \
            float y = 0; for (uint s = 0; s < SG; ++s) { y += sc[(s * TM + r * SG + sg) * TN + li]; }  \
            gate[r] = y;                                                                               \
        }                                                                                              \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                               \
        yb.store(ty);                                                                                  \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                               \
    }                                                                                                  \
    const uint n = n0 + li;                                                                            \
    const float ba = d.a.bias == NONE ? 0.0f : as_type<float>(sa[d.a.bias + n]);                       \
    const float bb = MODE != 1 || d.b.bias == NONE ? 0.0f : as_type<float>(sb[d.b.bias + n]);          \
    for (uint r = 0; r < TM / SG; ++r) {                                                               \
        const uint m = m0 + r * SG + sg, at = m * d.N + n;                                             \
        if (m >= d.M) { return; }                                                                      \
        float y = 0; for (uint s = 0; s < SG; ++s) { y += sc[(s * TM + r * SG + sg) * TN + li]; }      \
        if (MODE == 1) { float g = gate[r] + ba; y = g / (1.0f + exp(-g)) * (y + bb); }                \
        else { y += ba; if (MODE == 3) { y = res[at] + d.scale * y; } }                                \
        out[at] = y;                                                                                   \
    }                                                                                                  \
}

THIN_MM(thin8_plain,   8,  0)
THIN_MM(thin8_swiglu,  8,  1)
THIN_MM(thin8_add,     8,  3)
THIN_MM(thin32_plain,  32, 0)
THIN_MM(thin32_swiglu, 32, 1)
THIN_MM(thin32_add,    32, 3)
