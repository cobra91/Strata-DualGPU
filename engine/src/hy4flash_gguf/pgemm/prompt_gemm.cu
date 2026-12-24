// Strata's own prompt GEMM for the Hy4-Flash GGUF engine (clean-room: written from FORMAT-SPEC.md, act_format.hpp
// (rule E) and the call contracts of prompt_gemm.hpp; no third-party kernel source was read).
//
// Shape of the computation. For each weight matrix z (w_rows x w_cols, in GGUF Q4_K / Q6_K / Q8_0 blocks, read in
// place and never past its end) and each activation row r in [bounds[z], bounds[z+1]):
//     dst[ids[r] * ld_dst + j] = sum over the 32-value activation blocks b of
//         Q8_0 : d_w * d_a * isum_b
//         Q4_K : (d * sc_j) * d_a * isum_b  -  (dmin * m_j) * s_a           (j = the 32-value sub-block)
//         Q6_K : d_a * ( (d * sc_lo) * isum_lo + (d * sc_hi) * isum_hi )     (two 16-value halves)
// with isum the EXACT int32 sum of weight-quant x activation-quant over the block (int8 tensor-core mma on sm_80+,
// dp4a on sm_61..sm_79), and the float scales applied in fp32 in one fixed order (block 0, 1, 2, ...): every output
// element runs the same instruction sequence whatever tile, configuration, path or batch it lands in, so a row's bits
// do not depend on its batch-mates.
//
// Tile: BM weight rows x BN activation rows; each CTA walks K in stages of 256 values (8 activation blocks), staging
//  - the weight rows' raw GGUF bytes into shared memory (Q4_K / Q6_K as they are, Q8_0 re-packed so that each block's
//    quants are 4-byte aligned), plus per-(row, block) float factors decoded from the block headers,
//  - the activation rows' blocks (d, s, 32 quants) into shared memory.
// The mma fragments are then built from the shared copies (nibble / 6-bit expansion happens in registers).
#include "prompt_gemm.hpp"
#define GGML_COMMON_IMPL_CUDA
#include "strata/quant/strata-quant-common.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <type_traits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "own/act_format.hpp"

namespace strata::hy4_flash::pgemm {

namespace {

using own::ActBlock;

constexpr int kStageBlocks = 8;   // activation blocks (32 values) per stage
constexpr int kActWords = 10;     // words per activation block: d, s, 8 quant words
constexpr int kAsw = 84;          // activation row stride in shared words (8 blocks x 10 + 4: conflict-free fragments)

constexpr __host__ __device__ int kBlockBytes(int type) {
    switch (type) {
        case kTypeQ8_0:    return 34;
        case kTypeQ2_K:    return 84;
        case kTypeQ3_K:    return 110;
        case kTypeQ4_K:    return 144;
        case kTypeQ5_K:    return 176;
        case kTypeQ6_K:    return 210;
        case kTypeIQ2_XXS: return 66;
        case kTypeIQ2_XS:  return 74;
        case kTypeIQ3_XXS: return 98;
        case kTypeIQ3_S:   return 110;
        case kTypeIQ2_S:   return 82;
        case kTypeIQ4_XS:  return 136;
        case kTypeMXFP4:   return 17;
        case kTypeNVFP4:   return 36;
        default:           return 0;
    }
}

constexpr __host__ __device__ int kBlockElems(int type) {
    return (type == kTypeQ8_0 || type == kTypeMXFP4) ? 32 : (type == kTypeNVFP4 ? 64 : 256);
}

// bytes of one full 256-value stage of one weight row
constexpr __host__ __device__ int kStageBytes(int type) {
    return (256 / kBlockElems(type)) * kBlockBytes(type);
}

// shared row stride in uint32 words (gcd(WSW, 32) <= 4 so rows 0..7 hit 8 distinct banks)
constexpr __host__ __device__ int kWsw(int type) {
    switch (type) {
        case kTypeQ8_0:    return 68;
        case kTypeQ2_K:    return 22;
        case kTypeQ3_K:    return 28;
        case kTypeQ4_K:    return 36;
        case kTypeQ5_K:    return 44;
        case kTypeQ6_K:    return 60;
        case kTypeIQ2_XXS: return 20;
        case kTypeIQ2_XS:  return 20;
        case kTypeIQ3_XXS: return 28;
        case kTypeIQ3_S:   return 28;
        case kTypeIQ2_S:   return 22;
        case kTypeIQ4_XS:  return 36;
        case kTypeMXFP4:   return 36;
        case kTypeNVFP4:   return 36;
        default:           return 60;
    }
}

// codebook table size in uint32 words stored in shared memory per CTA
constexpr __host__ __device__ int kTabWords(int type) {
    switch (type) {
        case kTypeIQ2_XXS: return 512;
        case kTypeIQ2_XS:  return 1024;
        case kTypeIQ2_S:   return 2048;
        case kTypeIQ3_XXS: return 256;
        case kTypeIQ3_S:   return 512;
        default:           return 0;
    }
}

constexpr __host__ __device__ bool kPer16(int type) {
    return type == kTypeQ6_K || type == kTypeQ3_K || type == kTypeIQ2_XS || type == kTypeIQ2_S || type == kTypeNVFP4;
}

struct Params {
    const std::uint8_t* w;
    std::int64_t w_rows;
    std::int64_t row_bytes;
    std::size_t expert_bytes;
    int kb_total;               // K / 32
    const std::uint8_t* xq;
    std::int64_t act_row_bytes;
    const std::int32_t* bounds;
    const std::int32_t* ids;
    float* dst;
    std::int64_t ld_dst;
};

__device__ __forceinline__ std::uint32_t ld16(const std::uint8_t* p) {
    return static_cast<std::uint32_t>(*reinterpret_cast<const std::uint16_t*>(p));
}

__device__ __forceinline__ std::uint8_t sbyte(const std::uint32_t* wr, int off) {
    return static_cast<std::uint8_t>((wr[off >> 2] >> (8 * (off & 3))) & 0xffu);
}

__device__ __forceinline__ std::uint16_t su16(const std::uint32_t* wr, int off) {
    return static_cast<std::uint16_t>((wr[off >> 2] >> (8 * (off & 2))) & 0xffffu);
}

__device__ __forceinline__ std::uint32_t su32_2(const std::uint32_t* wr, int off) {
    const int wi = off >> 2;
    return (off & 2) ? __funnelshift_r(wr[wi], wr[wi + 1], 16) : wr[wi];
}

__device__ __forceinline__ std::uint32_t su32_1(const std::uint32_t* wr, int off) {
    const int wi = off >> 2;
    const int rem = off & 3;
    return rem ? __funnelshift_r(wr[wi], wr[wi + 1], rem << 3) : wr[wi];
}

__device__ __forceinline__ float h2f_u16(std::uint16_t bits) {
    return __half2float(__ushort_as_half(static_cast<unsigned short>(bits)));
}

__device__ __forceinline__ float e8m0_half(std::uint8_t raw) {
    const std::uint32_t e = raw;
    return __uint_as_float(e < 2u ? (0x00200000u << e) : ((e - 1u) << 23));
}

__device__ __forceinline__ float ue4m3_half(std::uint8_t raw) {
    const std::uint32_t e = (raw >> 3) & 0x0fu;
    const std::uint32_t m = raw & 7u;
    if (e == 0u) return __fmul_rn(static_cast<float>(m), 1.0f / 1024.0f);
    if (e == 15u && m == 7u) return 0.0f;
    return __uint_as_float(((e + 119u) << 23) | (m << 20));
}

__device__ __forceinline__ std::uint32_t ksigns8(std::uint32_t v) {
    v &= 127u;
    return v | ((static_cast<std::uint32_t>(__popc(v)) & 1u) << 7);
}

// All IQ2/IQ3 codebook bytes are strictly in [1, 62], so (g ^ 0xff) + 1 = -g never carries across bytes.
__device__ __forceinline__ std::uint32_t sgn4(std::uint32_t g, std::uint32_t b) {
    const std::uint32_t lo = (((b & 15u) * 0x10204080u) & 0x80808080u) >> 7;
    return (g ^ (lo * 255u)) + lo;
}

__device__ __forceinline__ std::uint32_t lut16_4(std::uint32_t nibs, const std::uint32_t (&kv)[4]) {
    const std::uint32_t sel4 = (nibs & 0x000fu) | ((nibs >> 4) & 0x00f0u) |
                               ((nibs >> 8) & 0x0f00u) | ((nibs >> 12) & 0xf000u);
    const std::uint32_t lo = __byte_perm(kv[0], kv[1], sel4);
    const std::uint32_t hi = __byte_perm(kv[2], kv[3], sel4);
    return __byte_perm(lo, hi, 0x3210u | ((sel4 & 0x8888u) >> 1));
}

__device__ __forceinline__ int dp4a_(std::uint32_t a, std::uint32_t b, int c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    return __dp4a(static_cast<int>(a), static_cast<int>(b), c);
#else
    for (int i = 0; i < 4; ++i)
        c += static_cast<int>(static_cast<std::int8_t>(a >> (8 * i))) * static_cast<int>(static_cast<std::int8_t>(b >> (8 * i)));
    return c;
#endif
}

/// The 4 weight quants (as int8x4) of block `kb`, values 4*widx..4*widx+3, from the shared row `wr`.
template <int TYPE>
__device__ __forceinline__ std::uint32_t wword(const std::uint32_t* wr, int kb, int widx,
                                               const std::uint32_t* sTab, const std::uint32_t (&kv)[4]) {
    if constexpr (TYPE == kTypeQ8_0) {
        const int off = kb * 34 + 2 + 4 * widx;   // byte offset in the raw row-stage; even blocks start 2 bytes into a word
        return __funnelshift_r(wr[off >> 2], wr[(off >> 2) + 1], (off & 2) << 3);
    } else if constexpr (TYPE == kTypeQ4_K) {
        const std::uint32_t raw = wr[4 + 8 * (kb >> 1) + widx];
        return (raw >> (4 * (kb & 1))) & 0x0f0f0f0fu;
    } else if constexpr (TYPE == kTypeQ5_K) {
        const std::uint32_t raw = wr[12 + 8 * (kb >> 1) + widx];
        const std::uint32_t qh = wr[4 + widx];
        return ((raw >> (4 * (kb & 1))) & 0x0f0f0f0fu) | (((qh >> kb) & 0x01010101u) << 4);
    } else if constexpr (TYPE == kTypeQ6_K) {
        const int n = kb >> 2, p = kb & 3, h = widx >> 2, t = widx & 3;
        const std::uint32_t ql = wr[16 * n + 8 * (p & 1) + 4 * h + t];
        const std::uint32_t qh = wr[32 + 8 * n + 4 * h + t];
        const std::uint32_t v = ((ql >> (4 * (p >> 1))) & 0x0f0f0f0fu) | (((qh >> (2 * p)) & 0x03030303u) << 4);
        return __vsub4(v, 0x20202020u);
    } else if constexpr (TYPE == kTypeQ2_K) {
        const int n128 = kb >> 2, sub = kb & 3;
        const std::uint32_t q2 = (wr[4 + 8 * n128 + widx] >> (2 * sub)) & 0x03030303u;
        const std::uint32_t sc = static_cast<std::uint32_t>(sbyte(wr, 2 * kb + (widx >> 2)) & 15u);
        return q2 * sc;   // each byte <= 3 * 15 = 45 < 128, exact int8 with zero cross-byte carry
    } else if constexpr (TYPE == kTypeQ3_K) {
        const int n128 = kb >> 2, sub = kb & 3;
        const std::uint32_t ql = (wr[8 + 8 * n128 + widx] >> (2 * sub)) & 0x03030303u;
        const std::uint32_t neg = ((~wr[widx]) >> kb) & 0x01010101u;
        return ql | (neg * 0xfcu);
    } else if constexpr (TYPE == kTypeIQ2_XXS) {
        const int l = widx >> 1, hi = widx & 1;
        const int idx = static_cast<int>(sbyte(wr, 2 + 8 * kb + l));
        const std::uint32_t g32 = sTab[2 * idx + hi];
        const std::uint32_t aux1 = su32_2(wr, 6 + 8 * kb);
        const std::uint32_t sn = ksigns8(aux1 >> (7 * l));
        return sgn4(g32, hi ? (sn >> 4) : (sn & 15u));
    } else if constexpr (TYPE == kTypeIQ2_XS) {
        const int l = widx >> 1, hi = widx & 1;
        const std::uint16_t q16 = su16(wr, 2 + 8 * kb + 2 * l);
        const std::uint32_t g32 = sTab[2 * static_cast<int>(q16 & 511u) + hi];
        const std::uint32_t sn = ksigns8(q16 >> 9);
        return sgn4(g32, hi ? (sn >> 4) : (sn & 15u));
    } else if constexpr (TYPE == kTypeIQ2_S) {
        const int l = widx >> 1, hi = widx & 1;
        const int idx = static_cast<int>(sbyte(wr, 2 + 4 * kb + l)) |
                        ((static_cast<int>(sbyte(wr, 66 + kb)) << (8 - 2 * l)) & 0x300);
        const std::uint32_t g32 = sTab[2 * idx + hi];
        const std::uint32_t sn = sbyte(wr, 34 + 4 * kb + l);
        return sgn4(g32, hi ? (sn >> 4) : (sn & 15u));
    } else if constexpr (TYPE == kTypeIQ3_XXS) {
        const int l = widx >> 1, hi = widx & 1;
        const std::uint32_t g32 = sTab[sbyte(wr, 2 + 8 * kb + widx)];
        const std::uint32_t aux32 = su32_2(wr, 66 + 4 * kb);
        const std::uint32_t sn = ksigns8(aux32 >> (7 * l));
        return sgn4(g32, hi ? (sn >> 4) : (sn & 15u));
    } else if constexpr (TYPE == kTypeIQ3_S) {
        const int l = widx >> 1, hi = widx & 1;
        const int idx = static_cast<int>(sbyte(wr, 2 + 8 * kb + widx)) |
                        (((static_cast<int>(sbyte(wr, 66 + kb)) >> widx) & 1) << 8);
        const std::uint32_t g32 = sTab[idx];
        const std::uint32_t sn = sbyte(wr, 74 + 4 * kb + l);
        return sgn4(g32, hi ? (sn >> 4) : (sn & 15u));
    } else if constexpr (TYPE == kTypeIQ4_XS) {
        const std::uint32_t raw = wr[2 + 4 * kb + (widx & 3)];
        const std::uint32_t nibs = (widx >= 4) ? ((raw >> 4) & 0x0f0f0f0fu) : (raw & 0x0f0f0f0fu);
        return lut16_4(nibs, kv);
    } else if constexpr (TYPE == kTypeMXFP4) {
        const std::uint32_t raw = su32_1(wr, 17 * kb + 1 + 4 * (widx & 3));
        const std::uint32_t nibs = (widx >= 4) ? ((raw >> 4) & 0x0f0f0f0fu) : (raw & 0x0f0f0f0fu);
        return lut16_4(nibs, kv);
    } else {
        static_assert(TYPE == kTypeNVFP4, "unexpected prompt_gemm weight type");
        const std::uint32_t raw = wr[9 * (kb >> 1) + 1 + 4 * (kb & 1) + (((widx & 4) >> 1) | (widx & 1))];
        const std::uint32_t nibs = (widx & 2) ? ((raw >> 4) & 0x0f0f0f0fu) : (raw & 0x0f0f0f0fu);
        return lut16_4(nibs, kv);
    }
}

/// One block's contribution to one output element. The only place the float scales are applied.
template <int TYPE>
__device__ __forceinline__ void elem(float& F, int isum, float f1, float f2, float da, float sa) {
    const float p = __fmul_rn(f1, da);
    F = __fmaf_rn(__int2float_rn(isum), p, F);
    if constexpr (TYPE == kTypeQ4_K || TYPE == kTypeQ5_K) {
        F = __fmaf_rn(-f2, sa, F);
    } else if constexpr (TYPE == kTypeQ2_K) {
        const std::uint32_t u = __float_as_uint(f2);
        const float dmin = h2f_u16(static_cast<std::uint16_t>(u & 0xffffu));
        const int m0 = static_cast<int>((u >> 16) & 0xfu);
        const int m1 = static_cast<int>((u >> 20) & 0xfu);
        const std::uint32_t qa = __float_as_uint(sa);
        const int q0 = static_cast<int>(qa & 0xfffu) - 2048;
        const int q1 = static_cast<int>((qa >> 12) & 0xfffu) - 2048;
        F = __fmaf_rn(-__int2float_rn(q0 * m0 + q1 * m1), __fmul_rn(dmin, da), F);
    }
}
/// Per-16-element scale formats (Q6_K, Q3_K, IQ2_XS, IQ2_S, NVFP4): one 16-value half.
__device__ __forceinline__ void elem6(float& F, int isum, float f1, float da) {
    F = __fmaf_rn(__int2float_rn(isum), __fmul_rn(f1, da), F);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void mma_k32(int (&c)[4], const std::uint32_t (&a)[4], std::uint32_t b0, std::uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(0), "r"(0), "r"(0), "r"(0));
}
__device__ __forceinline__ void mma_k16(int (&c)[4], std::uint32_t a0, std::uint32_t a1, std::uint32_t b0) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%8,%9,%10};\n"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
        : "r"(a0), "r"(a1), "r"(b0), "r"(0), "r"(0), "r"(0), "r"(0));
}
#endif

template <int TYPE, int BM, int BN>
struct Smem {
    static constexpr int words_w = BM * kWsw(TYPE);
    static constexpr int words_a = BN * kAsw;
    static constexpr int words_tab = kTabWords(TYPE);
    static constexpr std::size_t bytes = 4u * (words_w + words_a + words_tab) + 8u * kStageBlocks * BM;
};

template <int TYPE, int BM, int BN, int WM, int WN, bool MMA>
__global__ void __launch_bounds__((BM / WM) * (BN / WN) * 32)
pg_kernel(const Params p) {
    constexpr int NT = (BM / WM) * (BN / WN) * 32;
    constexpr int WSW = kWsw(TYPE);
    constexpr int SB = kStageBytes(TYPE);
    extern __shared__ __align__(16) unsigned char smem_raw[];
    std::uint32_t* sW = reinterpret_cast<std::uint32_t*>(smem_raw);   // raw GGUF words of BM row-stages
    std::uint32_t* sA = sW + BM * WSW;                                 // raw activation words of BN row-stages (kActWords per block)
    float2* sWf = reinterpret_cast<float2*>(sA + BN * kAsw);           // [kb][BM] weight factors
    std::uint32_t* sTab = reinterpret_cast<std::uint32_t*>(sWf + kStageBlocks * BM);

    const int z = blockIdx.z;
    const int row0 = p.bounds[z];
    const int rows = p.bounds[z + 1] - row0;
    const int tok0 = blockIdx.y * BN;
    if (tok0 >= rows) return;
    const std::int64_t j0 = static_cast<std::int64_t>(blockIdx.x) * BM;

    const int tid = threadIdx.x;
    const int lane = tid & 31, wid = tid >> 5;
    const int wm = wid / (BN / WN), wn = wid % (BN / WN);
    const std::uint8_t* wbase = p.w + static_cast<std::size_t>(z) * p.expert_bytes;
    const std::uint8_t* xbase = p.xq + static_cast<std::int64_t>(row0 + tok0) * p.act_row_bytes;

    // Load IQ codebook into shared memory once per CTA (synced by the first stage barrier before compute).
    if constexpr (kTabWords(TYPE) > 0) {
        const std::uint32_t* tab_src =
            TYPE == kTypeIQ2_XXS ? reinterpret_cast<const std::uint32_t*>(iq2xxs_grid) :
            TYPE == kTypeIQ2_XS  ? reinterpret_cast<const std::uint32_t*>(iq2xs_grid) :
            TYPE == kTypeIQ2_S   ? reinterpret_cast<const std::uint32_t*>(iq2s_grid) :
            TYPE == kTypeIQ3_XXS ? reinterpret_cast<const std::uint32_t*>(iq3xxs_grid) :
                                   reinterpret_cast<const std::uint32_t*>(iq3s_grid);
        for (int i = tid; i < kTabWords(TYPE); i += NT) sTab[i] = __ldg(tab_src + i);
    }
    std::uint32_t kv[4] = {};
    if constexpr (TYPE == kTypeIQ4_XS || TYPE == kTypeMXFP4 || TYPE == kTypeNVFP4) {
        const std::uint8_t* src = reinterpret_cast<const std::uint8_t*>(
            TYPE == kTypeIQ4_XS ? kvalues_iq4nl : kvalues_fp4);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            kv[i] = static_cast<std::uint32_t>(__ldg(src + 4 * i)) |
                    (static_cast<std::uint32_t>(__ldg(src + 4 * i + 1)) << 8) |
                    (static_cast<std::uint32_t>(__ldg(src + 4 * i + 2)) << 16) |
                    (static_cast<std::uint32_t>(__ldg(src + 4 * i + 3)) << 24);
        }
    }

    constexpr int NACC = WM * WN / 32;
    float F[NACC];
#pragma unroll
    for (int i = 0; i < NACC; ++i) F[i] = 0.f;

    const int nstage = (p.kb_total + kStageBlocks - 1) / kStageBlocks;

    // The global -> shared staging runs one stage ahead: `fetch(kt)` loads the stage's raw words into registers (issued
    // before the integer products of the previous stage, so their latency hides behind them), `commit(kt)` stores them
    // unchanged. Full stages (8 activation blocks = 256 values) use compile-time row lengths.
    constexpr int NUW = (SB + 3) / 4;
    constexpr int ITW = (BM * NUW + NT - 1) / NT;
    constexpr int ITA = (BN * kStageBlocks * kActWords + NT - 1) / NT;
    std::uint32_t pw[ITW], pa[ITA];
    const auto fetch = [&](auto full, int kt_, int nb_) {
        constexpr bool FULL = decltype(full)::value;
        const int nbytes = FULL ? SB : (TYPE == kTypeQ8_0 ? nb_ * 34 : (TYPE == kTypeMXFP4 ? nb_ * 17 : nb_ * 18));
        const int nu = FULL ? NUW : ((nbytes + 3) >> 2);
        const int nhr = nbytes >> 1;
#pragma unroll
        for (int i = 0; i < ITW; ++i) {
            const int u = tid + i * NT;
            std::uint32_t v = 0;
            if (u < BM * nu) {
                const int row = u / nu, w = u - row * nu;
                const std::int64_t jr = j0 + row;
                if (jr < p.w_rows) {
                    const std::uint8_t* ptr = wbase + jr * p.row_bytes + static_cast<std::int64_t>(kt_) * SB + 4 * w;
                    if constexpr (TYPE == kTypeMXFP4) {
                        const int rem = nbytes - 4 * w;
                        if (rem >= 4 && (reinterpret_cast<std::uintptr_t>(ptr) & 3) == 0) {
                            v = *reinterpret_cast<const std::uint32_t*>(ptr);
                        } else {
                            v = static_cast<std::uint32_t>(ptr[0]);
                            if (rem >= 2) v |= static_cast<std::uint32_t>(ptr[1]) << 8;
                            if (rem >= 3) v |= static_cast<std::uint32_t>(ptr[2]) << 16;
                            if (rem >= 4) v |= static_cast<std::uint32_t>(ptr[3]) << 24;
                        }
                    } else {
                        if (2 * w + 1 < nhr) {
                            if (reinterpret_cast<std::uintptr_t>(ptr) & 3) v = ld16(ptr) | (ld16(ptr + 2) << 16);
                            else v = *reinterpret_cast<const std::uint32_t*>(ptr);
                        } else {
                            v = ld16(ptr);
                        }
                    }
                }
            }
            pw[i] = v;
        }
        const int nw = FULL ? kStageBlocks * kActWords : nb_ * kActWords;
#pragma unroll
        for (int i = 0; i < ITA; ++i) {
            const int u = tid + i * NT;
            std::uint32_t v = 0;
            if (u < BN * nw) {
                const int tk = u / nw, wi = u - tk * nw;
                if (tok0 + tk < rows)
                    v = *reinterpret_cast<const std::uint32_t*>(xbase + static_cast<std::int64_t>(tk) * p.act_row_bytes +
                                                                 static_cast<std::int64_t>(kt_) * (kStageBlocks * 40) + 4 * wi);
            }
            pa[i] = v;
        }
    };
    const auto commit = [&](auto full, int nb_) {
        constexpr bool FULL = decltype(full)::value;
        const int nbytes = FULL ? SB : (TYPE == kTypeQ8_0 ? nb_ * 34 : (TYPE == kTypeMXFP4 ? nb_ * 17 : nb_ * 18));
        const int nu = FULL ? NUW : ((nbytes + 3) >> 2);
#pragma unroll
        for (int i = 0; i < ITW; ++i) {
            const int u = tid + i * NT;
            if (u < BM * nu) {
                const int row = u / nu, w = u - row * nu;
                sW[row * WSW + w] = pw[i];
            }
        }
        const int nw = FULL ? kStageBlocks * kActWords : nb_ * kActWords;
#pragma unroll
        for (int i = 0; i < ITA; ++i) {
            const int u = tid + i * NT;
            if (u < BN * nw) {
                const int tk = u / nw, wi = u - tk * nw;
                sA[tk * kAsw + wi] = pa[i];
            }
        }
    };

    {
        const int nb0 = min(kStageBlocks, p.kb_total);
        if (nb0 == kStageBlocks) fetch(std::true_type{}, 0, nb0);
        else fetch(std::false_type{}, 0, nb0);
    }
    for (int kt = 0; kt < nstage; ++kt) {
        const int nb = min(kStageBlocks, p.kb_total - kt * kStageBlocks);
        __syncthreads();
        if (nb == kStageBlocks) commit(std::true_type{}, nb);
        else commit(std::false_type{}, nb);
        __syncthreads();
        // ---- Q2_K per-16 activation quant sums packed into the unused `s` slot (never a NaN bit pattern)
        if constexpr (TYPE == kTypeQ2_K) {
            for (int u = tid; u < BN * nb; u += NT) {
                const int kb = u / BN, tk = u - kb * BN;
                std::uint32_t* blk = sA + tk * kAsw + kb * kActWords;
                int q0 = 0, q1 = 0;
#pragma unroll
                for (int w = 0; w < 4; ++w) q0 = dp4a_(0x01010101u, blk[2 + w], q0);
#pragma unroll
                for (int w = 4; w < 8; ++w) q1 = dp4a_(0x01010101u, blk[2 + w], q1);
                blk[1] = static_cast<std::uint32_t>(q0 + 2048) | (static_cast<std::uint32_t>(q1 + 2048) << 12);
            }
        }
        // ---- the per-(row, block) factors, from the raw headers
        for (int u = tid; u < BM * nb; u += NT) {
            const int kb = u / BM, row = u - kb * BM;
            const std::uint32_t* wr = sW + row * WSW;
            float2 f;
            if constexpr (TYPE == kTypeQ8_0) {
                const int hw = 17 * kb;
                f = make_float2(h2f_u16(static_cast<std::uint16_t>((wr[hw >> 1] >> ((hw & 1) * 16)) & 0xffffu)), 0.f);
            } else if constexpr (TYPE == kTypeQ4_K || TYPE == kTypeQ5_K) {
                const std::uint32_t w0 = wr[0];
                const float d = h2f_u16(static_cast<std::uint16_t>(w0 & 0xffffu));
                const float dmin = h2f_u16(static_cast<std::uint16_t>(w0 >> 16));
                auto sb = [&](int i) { return (wr[1 + (i >> 2)] >> (8 * (i & 3))) & 0xffu; };
                int sc, m;
                if (kb < 4) {
                    sc = static_cast<int>(sb(kb) & 63u);
                    m = static_cast<int>(sb(kb + 4) & 63u);
                } else {
                    sc = static_cast<int>((sb(kb + 4) & 0x0fu) | ((sb(kb - 4) >> 6) << 4));
                    m = static_cast<int>((sb(kb + 4) >> 4) | ((sb(kb) >> 6) << 4));
                }
                f = make_float2(__fmul_rn(d, static_cast<float>(sc)), __fmul_rn(dmin, static_cast<float>(m)));
            } else if constexpr (TYPE == kTypeQ6_K) {
                const float d = h2f_u16(static_cast<std::uint16_t>(wr[52] & 0xffffu));
                const int s0 = static_cast<std::int8_t>((wr[48 + ((2 * kb) >> 2)] >> (8 * ((2 * kb) & 3))) & 0xffu);
                const int s1 = static_cast<std::int8_t>((wr[48 + ((2 * kb + 1) >> 2)] >> (8 * ((2 * kb + 1) & 3))) & 0xffu);
                f = make_float2(__fmul_rn(d, static_cast<float>(s0)), __fmul_rn(d, static_cast<float>(s1)));
            } else if constexpr (TYPE == kTypeQ2_K) {
                const float d = h2f_u16(su16(wr, 80));
                const std::uint32_t dmin_u16 = su16(wr, 82);
                const std::uint32_t m0 = static_cast<std::uint32_t>(sbyte(wr, 2 * kb) >> 4);
                const std::uint32_t m1 = static_cast<std::uint32_t>(sbyte(wr, 2 * kb + 1) >> 4);
                f = make_float2(d, __uint_as_float(dmin_u16 | (m0 << 16) | (m1 << 20)));
            } else if constexpr (TYPE == kTypeQ3_K) {
                const float d = h2f_u16(su16(wr, 108));
                auto q3s = [&](int is) {
                    const int lo = is < 8 ? (sbyte(wr, 96 + is) & 15) : (sbyte(wr, 96 + is - 8) >> 4);
                    const int hi = (sbyte(wr, 96 + 8 + (is & 3)) >> (2 * (is >> 2))) & 3;
                    return (lo | (hi << 4)) - 32;
                };
                f = make_float2(__fmul_rn(d, static_cast<float>(q3s(2 * kb))),
                                __fmul_rn(d, static_cast<float>(q3s(2 * kb + 1))));
            } else if constexpr (TYPE == kTypeIQ2_XXS) {
                const float d = h2f_u16(su16(wr, 0));
                const int sc = static_cast<int>(su32_2(wr, 6 + 8 * kb) >> 28);
                f = make_float2(__fmul_rn(d, __fmul_rn(0.125f, static_cast<float>(2 * sc + 1))), 0.f);
            } else if constexpr (TYPE == kTypeIQ2_XS) {
                const float d = h2f_u16(su16(wr, 0));
                const std::uint8_t scb = sbyte(wr, 66 + kb);
                f = make_float2(__fmul_rn(d, __fmul_rn(0.125f, static_cast<float>(2 * static_cast<int>(scb & 15u) + 1))),
                                __fmul_rn(d, __fmul_rn(0.125f, static_cast<float>(2 * static_cast<int>(scb >> 4) + 1))));
            } else if constexpr (TYPE == kTypeIQ2_S) {
                const float d = h2f_u16(su16(wr, 0));
                const std::uint8_t scb = sbyte(wr, 74 + kb);
                f = make_float2(__fmul_rn(d, __fmul_rn(0.125f, static_cast<float>(2 * static_cast<int>(scb & 15u) + 1))),
                                __fmul_rn(d, __fmul_rn(0.125f, static_cast<float>(2 * static_cast<int>(scb >> 4) + 1))));
            } else if constexpr (TYPE == kTypeIQ3_XXS) {
                const float d = h2f_u16(su16(wr, 0));
                const int sc = static_cast<int>(su32_2(wr, 66 + 4 * kb) >> 28);
                f = make_float2(__fmul_rn(d, __fmul_rn(0.25f, static_cast<float>(2 * sc + 1))), 0.f);
            } else if constexpr (TYPE == kTypeIQ3_S) {
                const float d = h2f_u16(su16(wr, 0));
                const std::uint8_t scb = sbyte(wr, 106 + (kb >> 1));
                const int sc = (kb & 1) ? static_cast<int>(scb >> 4) : static_cast<int>(scb & 15u);
                f = make_float2(__fmul_rn(d, static_cast<float>(1 + 2 * sc)), 0.f);
            } else if constexpr (TYPE == kTypeIQ4_XS) {
                const float d = h2f_u16(su16(wr, 0));
                const std::uint16_t sh = su16(wr, 2);
                const std::uint8_t sl = sbyte(wr, 4 + (kb >> 1));
                const int ls = ((sl >> (4 * (kb & 1))) & 15) | (((sh >> (2 * kb)) & 3) << 4);
                f = make_float2(__fmul_rn(d, static_cast<float>(ls - 32)), 0.f);
            } else if constexpr (TYPE == kTypeMXFP4) {
                f = make_float2(e8m0_half(sbyte(wr, 17 * kb)), 0.f);
            } else {
                static_assert(TYPE == kTypeNVFP4, "unexpected prompt_gemm weight type");
                const int off = 36 * (kb >> 1) + 2 * (kb & 1);
                f = make_float2(ue4m3_half(sbyte(wr, off)), ue4m3_half(sbyte(wr, off + 1)));
            }
            sWf[kb * BM + row] = f;
        }
        __syncthreads();

        if (kt + 1 < nstage) {
            const int nbn = min(kStageBlocks, p.kb_total - (kt + 1) * kStageBlocks);
            if (nbn == kStageBlocks) fetch(std::true_type{}, kt + 1, nbn);
            else fetch(std::false_type{}, kt + 1, nbn);
        }

        // ---- the integer products and the float scales
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        if constexpr (MMA) {
            constexpr int MI = WM / 16, NI = WN / 8;
            const int g = lane >> 2, t = lane & 3;
            for (int kb = 0; kb < nb; ++kb) {
                std::uint32_t a[MI][4];
                float2 wf[MI][2];
#pragma unroll
                for (int im = 0; im < MI; ++im) {
                    const int r = wm * WM + im * 16 + g;
                    const std::uint32_t* wr0 = sW + r * WSW;
                    const std::uint32_t* wr1 = sW + (r + 8) * WSW;
                    a[im][0] = wword<TYPE>(wr0, kb, t, sTab, kv);
                    a[im][1] = wword<TYPE>(wr1, kb, t, sTab, kv);
                    a[im][2] = wword<TYPE>(wr0, kb, 4 + t, sTab, kv);
                    a[im][3] = wword<TYPE>(wr1, kb, 4 + t, sTab, kv);
                    wf[im][0] = sWf[kb * BM + r];
                    wf[im][1] = sWf[kb * BM + r + 8];
                }
#pragma unroll
                for (int in = 0; in < NI; ++in) {
                    const int tk = wn * WN + in * 8 + g;
                    const std::uint32_t b0 = sA[tk * kAsw + kb * kActWords + 2 + t];
                    const std::uint32_t b1 = sA[tk * kAsw + kb * kActWords + 6 + t];
                    const int tc = wn * WN + in * 8 + 2 * t;
                    const float2 da0 = *reinterpret_cast<const float2*>(&sA[tc * kAsw + kb * kActWords]);
                    const float2 da1 = *reinterpret_cast<const float2*>(&sA[(tc + 1) * kAsw + kb * kActWords]);
                    const float4 af = make_float4(da0.x, da0.y, da1.x, da1.y);  // d0 s0 d1 s1
#pragma unroll
                    for (int im = 0; im < MI; ++im) {
                        float* f = &F[(im * NI + in) * 4];
                        if constexpr (kPer16(TYPE)) {
                            int c[4];
                            mma_k16(c, a[im][0], a[im][1], b0);
                            elem6(f[0], c[0], wf[im][0].x, af.x);
                            elem6(f[1], c[1], wf[im][0].x, af.z);
                            elem6(f[2], c[2], wf[im][1].x, af.x);
                            elem6(f[3], c[3], wf[im][1].x, af.z);
                            mma_k16(c, a[im][2], a[im][3], b1);
                            elem6(f[0], c[0], wf[im][0].y, af.x);
                            elem6(f[1], c[1], wf[im][0].y, af.z);
                            elem6(f[2], c[2], wf[im][1].y, af.x);
                            elem6(f[3], c[3], wf[im][1].y, af.z);
                        } else {
                            int c[4];
                            mma_k32(c, a[im], b0, b1);
                            elem<TYPE>(f[0], c[0], wf[im][0].x, wf[im][0].y, af.x, af.y);
                            elem<TYPE>(f[1], c[1], wf[im][0].x, wf[im][0].y, af.z, af.w);
                            elem<TYPE>(f[2], c[2], wf[im][1].x, wf[im][1].y, af.x, af.y);
                            elem<TYPE>(f[3], c[3], wf[im][1].x, wf[im][1].y, af.z, af.w);
                        }
                    }
                }
            }
        } else
#endif
        {
            constexpr int RI = WM / 4, TJ = WN / 8;
            const int rg = lane >> 3, tg = lane & 7;
            for (int kb = 0; kb < nb; ++kb) {
                std::uint32_t ta[TJ][8];
                float2 af[TJ];
#pragma unroll
                for (int jj = 0; jj < TJ; ++jj) {
                    const int tk = wn * WN + tg + 8 * jj;
#pragma unroll
                    for (int w8 = 0; w8 < 8; ++w8) ta[jj][w8] = sA[tk * kAsw + kb * kActWords + 2 + w8];
                    af[jj] = *reinterpret_cast<const float2*>(&sA[tk * kAsw + kb * kActWords]);
                }
#pragma unroll
                for (int i = 0; i < RI; ++i) {
                    const int r = wm * WM + rg + 4 * i;
                    const std::uint32_t* wr = sW + r * WSW;
                    std::uint32_t wv[8];
#pragma unroll
                    for (int w8 = 0; w8 < 8; ++w8) wv[w8] = wword<TYPE>(wr, kb, w8, sTab, kv);
                    const float2 wf = sWf[kb * BM + r];
#pragma unroll
                    for (int jj = 0; jj < TJ; ++jj) {
                        float& f = F[i * TJ + jj];
                        if constexpr (kPer16(TYPE)) {
                            int s0 = 0, s1 = 0;
#pragma unroll
                            for (int w8 = 0; w8 < 4; ++w8) s0 = dp4a_(wv[w8], ta[jj][w8], s0);
#pragma unroll
                            for (int w8 = 4; w8 < 8; ++w8) s1 = dp4a_(wv[w8], ta[jj][w8], s1);
                            elem6(f, s0, wf.x, af[jj].x);
                            elem6(f, s1, wf.y, af[jj].x);
                        } else {
                            int s = 0;
#pragma unroll
                            for (int w8 = 0; w8 < 8; ++w8) s = dp4a_(wv[w8], ta[jj][w8], s);
                            elem<TYPE>(f, s, wf.x, wf.y, af[jj].x, af[jj].y);
                        }
                    }
                }
            }
        }
    }

    // ---- store (overwrite)
    auto put = [&](std::int64_t j, int tk, float v) {
        if (j < p.w_rows && tok0 + tk < rows) {
            const int r = row0 + tok0 + tk;
            const std::int64_t o = p.ids != nullptr ? p.ids[r] : r;
            p.dst[o * p.ld_dst + j] = v;
        }
    };
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (MMA) {
        constexpr int MI = WM / 16, NI = WN / 8;
        const int g = lane >> 2, t = lane & 3;
#pragma unroll
        for (int im = 0; im < MI; ++im)
#pragma unroll
            for (int in = 0; in < NI; ++in) {
                const std::int64_t j = j0 + wm * WM + im * 16 + g;
                const int tc = wn * WN + in * 8 + 2 * t;
                const float* f = &F[(im * NI + in) * 4];
                put(j, tc, f[0]);
                put(j, tc + 1, f[1]);
                put(j + 8, tc, f[2]);
                put(j + 8, tc + 1, f[3]);
            }
    } else
#endif
    {
        constexpr int RI = WM / 4, TJ = WN / 8;
        const int rg = lane >> 3, tg = lane & 7;
#pragma unroll
        for (int i = 0; i < RI; ++i)
#pragma unroll
            for (int jj = 0; jj < TJ; ++jj)
                put(j0 + wm * WM + rg + 4 * i, wn * WN + tg + 8 * jj, F[i * TJ + jj]);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// The activation quantiser (rule E: s = d * the exact integer sum of the rounded quants). One warp per 32-value block; same bytes as
// own::quantize_act_block, so the bytes equal the host reference's.

__device__ __forceinline__ float round_half_away_dev(float v) {
    return v >= 0.f ? floorf(__fadd_rn(v, 0.5f)) : -floorf(__fadd_rn(-v, 0.5f));
}

struct QBlock {
    float d, s;
    std::uint32_t qword;   // meaningful in lanes 0..7
};

__device__ __forceinline__ QBlock quant_block(float v, int lane) {
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const bool live = amax >= own::kActFlush;   // below it the block is flushed to zero (act_format.hpp)
    const float id = live ? __fdiv_rn(127.f, amax) : 0.f;
    float r = round_half_away_dev(__fmul_rn(v, id));
    r = fminf(127.f, fmaxf(-127.f, r));
    const int q = static_cast<int>(r);
    int sq = q;   // the sum of the rounded integers: exact in any order
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
    std::uint32_t w = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int qq = __shfl_sync(0xffffffffu, q, 4 * (lane & 7) + k);
        w |= (static_cast<std::uint32_t>(qq) & 0xffu) << (8 * k);
    }
    QBlock out;
    out.d = live ? __fdiv_rn(amax, 127.f) : 0.f;
    out.s = __fmul_rn(out.d, __int2float_rn(sq));
    out.qword = w;
    return out;
}

__device__ __forceinline__ void put_block(std::uint8_t* dst, const QBlock& b, int lane) {
    if (lane == 0) {
        reinterpret_cast<float*>(dst)[0] = b.d;
        reinterpret_cast<float*>(dst)[1] = b.s;
    }
    if (lane < 8) reinterpret_cast<std::uint32_t*>(dst + 8)[lane] = b.qword;
}

__global__ void quant_k(const float* __restrict__ x, const std::int32_t* __restrict__ ids, std::uint8_t* __restrict__ out,
                        std::int64_t cols, std::int64_t ld, std::int64_t rows, int nblk) {
    const std::int64_t gw = static_cast<std::int64_t>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (gw >= rows * nblk) return;
    const int lane = threadIdx.x & 31;
    const std::int64_t row = gw / nblk;
    const int b = static_cast<int>(gw - row * nblk);
    const std::int64_t srow = ids != nullptr ? ids[row] : row;
    const std::int64_t col = static_cast<std::int64_t>(b) * 32 + lane;
    const float v = col < cols ? x[srow * ld + col] : 0.f;
    const QBlock qb = quant_block(v, lane);
    put_block(out + gw * 40, qb, lane);
}

__global__ void quant_scatter_k(const float* __restrict__ x, const std::int32_t* __restrict__ slot, std::uint8_t* __restrict__ out,
                                std::int64_t cols, std::int64_t ld, std::int64_t tokens, int k_used, int nblk) {
    const std::int64_t gw = static_cast<std::int64_t>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (gw >= tokens * nblk) return;
    const int lane = threadIdx.x & 31;
    const std::int64_t t = gw / nblk;
    const int b = static_cast<int>(gw - t * nblk);
    const std::int64_t col = static_cast<std::int64_t>(b) * 32 + lane;
    const float v = col < cols ? x[t * ld + col] : 0.f;
    const QBlock qb = quant_block(v, lane);
    for (int j = 0; j < k_used; ++j) {
        const std::int32_t r = slot[t * k_used + j];
        if (r < 0) continue;
        put_block(out + (static_cast<std::int64_t>(r) * nblk + b) * 40, qb, lane);
    }
}

__global__ void iota_k(std::int32_t* dst, std::int64_t n) {
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<std::int64_t>(gridDim.x) * blockDim.x)
        dst[i] = static_cast<std::int32_t>(i);
}

// ---------------------------------------------------------------------------------------------------------------
// Host side.

std::atomic<int> g_force_path{0};   // 0 auto, 1 dp4a
std::atomic<int> g_force_cfg{-1};   // -1 auto, else the tile configuration
std::atomic<int> g_force_iq{-1};    // -1 env, 0 off, 1 on

bool iq_enabled() {
    const int forced = g_force_iq.load(std::memory_order_relaxed);
    if (forced >= 0) return forced != 0;
    static const bool env_on = [] {
        const char* v = std::getenv("STRATA_HY4_FLASH_PGEMM_IQ");
        return v != nullptr && *v != '\0' && *v != '0';
    }();
    return env_on;
}

constexpr bool is_iq_type(int t) {
    return t == kTypeQ2_K || t == kTypeQ3_K || t == kTypeQ5_K ||
           t == kTypeIQ2_XXS || t == kTypeIQ2_XS || t == kTypeIQ3_XXS ||
           t == kTypeIQ3_S || t == kTypeIQ2_S || t == kTypeIQ4_XS ||
           t == kTypeMXFP4 || t == kTypeNVFP4;
}

constexpr int kMaxDev = 32;

int device_cc(int dev) {
    static std::atomic<int> cache[kMaxDev];   // 0 = unknown
    if (dev < 0 || dev >= kMaxDev) return 0;
    int v = cache[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        int maj = 0, min = 0;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess)
            return 0;
        v = maj * 10 + min;
        cache[dev].store(v, std::memory_order_relaxed);
    }
    return v;
}

/// The compute capability of the CURRENT device (0 when it cannot be read). Per device, not the minimum over the visible ones: a device that
/// is not the engine's must not switch the prompt GEMM off for the one that is.
int cur_cc() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    return device_cc(dev);
}

bool type_ok(int t) {
    if (t == kTypeQ8_0 || t == kTypeQ4_K || t == kTypeQ6_K) return true;
    return is_iq_type(t) && iq_enabled();
}

template <int TYPE, int BM, int BN, int WM, int WN, bool MMA>
bool launch_cfg(const Params& p, int n, std::int64_t w_rows, std::int64_t max_rows, cudaStream_t st) {
    constexpr std::size_t bytes = Smem<TYPE, BM, BN>::bytes;
    constexpr int NT = (BM / WM) * (BN / WN) * 32;
    if (bytes > 48 * 1024) {
        static std::atomic<unsigned> done{0};
        int dev = 0;
        cudaGetDevice(&dev);
        const unsigned bit = 1u << (dev & 31);
        if (!(done.load() & bit)) {
            if (cudaFuncSetAttribute(pg_kernel<TYPE, BM, BN, WM, WN, MMA>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     static_cast<int>(bytes)) != cudaSuccess) {
                cudaGetLastError();
                return false;
            }
            done.fetch_or(bit);
        }
    }
    const std::int64_t gy = (max_rows + BN - 1) / BN;
    const std::int64_t gx = (w_rows + BM - 1) / BM;
    if (gy > 65535 || n > 65535 || gx > 2147483647) return false;
    dim3 grid(static_cast<unsigned>(gx), static_cast<unsigned>(gy), static_cast<unsigned>(n));
    pg_kernel<TYPE, BM, BN, WM, WN, MMA><<<grid, NT, bytes, st>>>(p);
    return true;
}

template <int TYPE, bool MMA>
bool launch_type(const Params& p, int cfg, int n, std::int64_t w_rows, std::int64_t max_rows, cudaStream_t st) {
    switch (cfg) {
        case 0: return launch_cfg<TYPE, 64, 32, 16, 32, MMA>(p, n, w_rows, max_rows, st);
        case 1: return launch_cfg<TYPE, 64, 64, 32, 32, MMA>(p, n, w_rows, max_rows, st);
        default: return launch_cfg<TYPE, 128, 128, 64, 32, MMA>(p, n, w_rows, max_rows, st);
    }
}

template <bool MMA>
bool launch_dispatch(int type, const Params& p, int cfg, int n, std::int64_t w_rows, std::int64_t max_rows, cudaStream_t st) {
    switch (type) {
        case kTypeQ8_0:    return launch_type<kTypeQ8_0, MMA>(p, cfg, n, w_rows, max_rows, st);
        case kTypeQ2_K:    return launch_type<kTypeQ2_K, MMA>(p, cfg, n, w_rows, max_rows, st);
        case kTypeQ3_K:    return launch_type<kTypeQ3_K, MMA>(p, cfg, n, w_rows, max_rows, st);
        case kTypeQ4_K:    return launch_type<kTypeQ4_K, MMA>(p, cfg, n, w_rows, max_rows, st);
        case kTypeQ5_K:    return launch_type<kTypeQ5_K, MMA>(p, cfg, n, w_rows, max_rows, st);
        case kTypeQ6_K:    return launch_type<kTypeQ6_K, MMA>(p, cfg, n, w_rows, max_rows, st);
        case kTypeIQ2_XXS: return launch_type<kTypeIQ2_XXS, MMA>(p, cfg, n, w_rows, max_rows, st);
        case kTypeIQ2_XS:  return launch_type<kTypeIQ2_XS, MMA>(p, cfg, n, w_rows, max_rows, st);
        case kTypeIQ3_XXS: return launch_type<kTypeIQ3_XXS, MMA>(p, cfg, n, w_rows, max_rows, st);
        case kTypeIQ3_S:   return launch_type<kTypeIQ3_S, MMA>(p, cfg, n, w_rows, max_rows, st);
        case kTypeIQ2_S:   return launch_type<kTypeIQ2_S, MMA>(p, cfg, n, w_rows, max_rows, st);
        case kTypeIQ4_XS:  return launch_type<kTypeIQ4_XS, MMA>(p, cfg, n, w_rows, max_rows, st);
        case kTypeMXFP4:   return launch_type<kTypeMXFP4, MMA>(p, cfg, n, w_rows, max_rows, st);
        case kTypeNVFP4:   return launch_type<kTypeNVFP4, MMA>(p, cfg, n, w_rows, max_rows, st);
        default:           return false;
    }
}

int pick_cfg(std::int64_t w_rows, std::int64_t rows_typ) {
    const int forced = g_force_cfg.load();
    if (forced >= 0) return forced > 2 ? 2 : forced;
    if (rows_typ <= 32) return 0;
    if (rows_typ <= 192 || w_rows < 128) return 1;
    return 2;
}

}  // namespace

bool built() { return cur_cc() >= 61; }

bool supported(int t) { return type_ok(t); }

bool fits(int t, std::int64_t w_rows) { return type_ok(t) && w_rows > 0 && w_rows <= (1ll << 24) && cur_cc() >= 61; }

static bool dense_force_int8() {
    static const bool v = [] {
        const char* e = std::getenv("STRATA_PGEMM_DENSE_INT8");
        return e != nullptr && *e != 0 && *e != 0x30;
    }();
    return v;
}

bool dense_int8_possible() { return dense_force_int8(); }

bool dense_fits(int t, std::int64_t w_rows, std::int64_t w_cols) {
    if (!fits(t, w_rows) || w_cols <= 0) return false;
    return dense_force_int8();
}

std::size_t q8_bytes(std::int64_t rows, std::int64_t cols) {
    if (rows <= 0 || cols <= 0) return 0;
    return static_cast<std::size_t>(rows) * static_cast<std::size_t>((cols + 31) / 32) * own::kActBlockBytes;
}

std::size_t matrix_bytes(int type, std::int64_t rows, std::int64_t cols) {
    if (!type_ok(type) || rows <= 0 || cols <= 0) return 0;
    const int be = kBlockElems(type);
    if (be <= 0 || cols % be != 0) return 0;
    return static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols / be) * static_cast<std::size_t>(kBlockBytes(type));
}

void quantize(const float* x, const std::int32_t* ids, void* xq, int, std::int64_t cols, std::int64_t ld,
              std::int64_t rows, void* stream) {
    if (rows <= 0 || cols <= 0) return;
    const int nblk = static_cast<int>((cols + 31) / 32);
    const std::int64_t warps = rows * nblk;
    const std::int64_t blocks = (warps + 3) / 4;
    quant_k<<<static_cast<unsigned>(blocks), 128, 0, static_cast<cudaStream_t>(stream)>>>(
        x, ids, static_cast<std::uint8_t*>(xq), cols, ld, rows, nblk);
}

void quantize_scatter(const float* x, const std::int32_t* slot, const std::int32_t*, void* xq, int, std::int64_t cols,
                      std::int64_t ld, std::int64_t tokens, int k_used, void* stream) {
    if (tokens <= 0 || cols <= 0 || k_used <= 0) return;
    const int nblk = static_cast<int>((cols + 31) / 32);
    const std::int64_t warps = tokens * nblk;
    const std::int64_t blocks = (warps + 3) / 4;
    quant_scatter_k<<<static_cast<unsigned>(blocks), 128, 0, static_cast<cudaStream_t>(stream)>>>(
        x, slot, static_cast<std::uint8_t*>(xq), cols, ld, tokens, k_used, nblk);
}

void iota(std::int32_t* dst, std::int64_t n, void* stream) {
    if (n <= 0) return;
    const std::int64_t g = (n + 255) / 256;
    iota_k<<<static_cast<unsigned>(g > 65535 ? 65535 : g), 256, 0, static_cast<cudaStream_t>(stream)>>>(dst, n);
}

std::size_t overread_bytes(int, std::int64_t) { return 0; }

void test_force(int path, int cfg) {
    g_force_path.store(path);
    g_force_cfg.store(cfg);
}

void test_force_iq(int mode) { g_force_iq.store(mode, std::memory_order_relaxed); }

bool Context::can_run(const Product& p) const {
    if (!type_ok(p.type) || p.w == nullptr || p.xq == nullptr || p.bounds == nullptr || p.dst == nullptr) return false;
    if (p.n <= 0 || p.w_rows <= 0 || p.w_cols <= 0 || p.max_rows <= 0 || p.ld_dst <= 0) return false;
    if (p.w_cols % kBlockElems(p.type) != 0) return false;
    if (p.type != kTypeMXFP4) {
        if (reinterpret_cast<std::uintptr_t>(p.w) & 1) return false;
        if (p.expert_bytes & 1) return false;
    }
    if (reinterpret_cast<std::uintptr_t>(p.xq) & 3) return false;
    return cur_cc() >= 61;
}

Context::Context() = default;
Context::~Context() = default;

void Context::run(const Product& p, void* stream) {
    if (!can_run(p)) {
        static std::atomic<int> said{0};
        if (said.fetch_add(1) == 0)
            std::fprintf(stderr, "hy4_flash pgemm: a product was refused (type %d, K %lld, rows %lld, n %d); nothing was launched\n",
                         p.type, static_cast<long long>(p.w_cols), static_cast<long long>(p.w_rows), p.n);
        return;
    }
    Params q;
    q.w = static_cast<const std::uint8_t*>(p.w);
    q.w_rows = p.w_rows;
    q.row_bytes = static_cast<std::int64_t>(matrix_bytes(p.type, 1, p.w_cols));
    q.expert_bytes = p.expert_bytes;
    q.kb_total = static_cast<int>(p.w_cols / 32);
    q.xq = static_cast<const std::uint8_t*>(p.xq);
    q.act_row_bytes = static_cast<std::int64_t>(own::act_row_bytes(p.w_cols));
    q.bounds = p.bounds;
    q.ids = p.ids;
    q.dst = p.dst;
    q.ld_dst = p.ld_dst;
    int dev = 0;
    cudaGetDevice(&dev);
    const bool mma = device_cc(dev) >= 80 && g_force_path.load() == 0;
    const std::int64_t typ = p.opt_rows > 0 ? p.opt_rows : p.max_rows;
    const int cfg = pick_cfg(p.w_rows, typ);
    const auto st = static_cast<cudaStream_t>(stream);
    bool ok = mma ? launch_dispatch<true>(p.type, q, cfg, p.n, p.w_rows, p.max_rows, st)
                  : launch_dispatch<false>(p.type, q, cfg, p.n, p.w_rows, p.max_rows, st);
    if (!ok && cfg == 2 && g_force_cfg.load() < 0) {
        // Fallback to <= 48 KB tile if the device lacks extended dynamic shared memory (bit-identical output).
        ok = mma ? launch_dispatch<true>(p.type, q, 1, p.n, p.w_rows, p.max_rows, st)
                 : launch_dispatch<false>(p.type, q, 1, p.n, p.w_rows, p.max_rows, st);
    }
    if (!ok) {
        static std::atomic<int> said{0};
        if (said.fetch_add(1) == 0) std::fprintf(stderr, "hy4_flash pgemm: the launch was refused (grid or shared memory)\n");
    }
}

}  // namespace strata::hy4_flash::pgemm
