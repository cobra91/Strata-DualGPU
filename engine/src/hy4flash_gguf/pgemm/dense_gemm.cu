// Own dequantisation kernels and the dense fp16 GEMM (see dense_gemm.hpp). Clean-room, from FORMAT-SPEC.md
// and Strata's generated GGUF codebook header (strata/quant/strata-quant-common.h).
#include "dense_gemm.hpp"
#define GGML_COMMON_IMPL_CUDA
#include "strata/quant/strata-quant-common.h"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>

namespace strata::hy4_flash::pgemm {

namespace {

constexpr int kF32 = 0, kF16 = 1, kQ8_0 = 8, kQ2_K = 10, kQ3_K = 11, kQ4_K = 12, kQ5_K = 13, kQ6_K = 14,
              kIQ2_XXS = 16, kIQ2_XS = 17, kIQ3_XXS = 18, kIQ3_S = 21, kIQ2_S = 22, kIQ4_XS = 23,
              kBF16 = 30, kMXFP4 = 39, kNVFP4 = 40;

std::atomic<int> g_force_dense_iq{-1};

bool dense_iq_enabled() {
    const int forced = g_force_dense_iq.load(std::memory_order_relaxed);
    if (forced >= 0) return forced != 0;
    static const bool env_on = [] {
        const char* v = std::getenv("STRATA_HY4_FLASH_PGEMM_DENSE_IQ");
        return v != nullptr && *v != '\0' && *v != '0';
    }();
    return env_on;
}

constexpr bool is_iq_dense_type(int t) {
    return t == kQ2_K || t == kQ3_K || t == kQ5_K || t == kIQ2_XXS || t == kIQ2_XS || t == kIQ3_XXS ||
           t == kIQ3_S || t == kIQ2_S || t == kIQ4_XS || t == kMXFP4 || t == kNVFP4;
}

constexpr __host__ __device__ int block_elems(int t) {
    return (t == kQ8_0 || t == kMXFP4) ? 32 : (t == kNVFP4 ? 64 : 256);
}

constexpr __host__ __device__ int block_bytes(int t) {
    switch (t) {
        case kQ8_0:    return 34;
        case kQ2_K:    return 84;
        case kQ3_K:    return 110;
        case kQ4_K:    return 144;
        case kQ5_K:    return 176;
        case kQ6_K:    return 210;
        case kIQ2_XXS: return 66;
        case kIQ2_XS:  return 74;
        case kIQ3_XXS: return 98;
        case kIQ3_S:   return 110;
        case kIQ2_S:   return 82;
        case kIQ4_XS:  return 136;
        case kMXFP4:   return 17;
        case kNVFP4:   return 36;
        default:       return 0;
    }
}

__device__ __forceinline__ std::uint16_t rd16(const std::uint8_t* p) {
    return static_cast<std::uint16_t>(p[0] | (static_cast<unsigned>(p[1]) << 8));
}

__device__ __forceinline__ std::uint32_t rd32(const std::uint8_t* p) {
    return static_cast<std::uint32_t>(p[0]) | (static_cast<std::uint32_t>(p[1]) << 8) |
           (static_cast<std::uint32_t>(p[2]) << 16) | (static_cast<std::uint32_t>(p[3]) << 24);
}

__device__ __forceinline__ float h2f(const std::uint8_t* p) {
    return __half2float(__ushort_as_half(static_cast<unsigned short>(rd16(p))));
}

__device__ __forceinline__ std::uint32_t ksigns8(std::uint32_t v) {
    v &= 127u;
    return v | ((static_cast<std::uint32_t>(__popc(v)) & 1u) << 7);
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

__device__ __forceinline__ void unpack_iq_bytes8(std::uint64_t g64, std::uint32_t sn, float db, float* dst) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int mag = static_cast<int>((g64 >> (8 * j)) & 0xffu);
        const int sgn = (sn & (1u << j)) ? -mag : mag;
        dst[j] = __fmul_rn(db, static_cast<float>(sgn));
    }
}

__device__ __forceinline__ void unpack_iq_bytes4(std::uint32_t g32, std::uint32_t sn4, float db, float* dst) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int mag = static_cast<int>((g32 >> (8 * j)) & 0xffu);
        const int sgn = (sn4 & (1u << j)) ? -mag : mag;
        dst[j] = __fmul_rn(db, static_cast<float>(sgn));
    }
}

template <int TYPE>
constexpr __host__ __device__ int unit_elems() {
    if constexpr (TYPE == kQ8_0 || TYPE == kQ4_K || TYPE == kQ5_K || TYPE == kIQ4_XS || TYPE == kMXFP4) return 32;
    return 16;
}

/// The elements of one unit of a row (16 or 32 values) as float32, bit-exact with float32(exact float64).
template <int TYPE>
__device__ __forceinline__ void decode_unit(const std::uint8_t* rowp, long u, float* v) {
    if constexpr (TYPE == kQ8_0) {
        const std::uint8_t* b = rowp + u * 34;
        const float d = h2f(b);
#pragma unroll
        for (int i = 0; i < 32; ++i) v[i] = __fmul_rn(d, static_cast<float>(static_cast<std::int8_t>(b[2 + i])));
    } else if constexpr (TYPE == kQ4_K || TYPE == kQ5_K) {
        const std::uint8_t* b = rowp + (u >> 3) * block_bytes(TYPE);
        const int j = static_cast<int>(u & 7), g = j >> 1, h = j & 1;
        const float d = h2f(b), dmin = h2f(b + 2);
        const std::uint8_t* sc = b + 4;
        int s, m;
        if (j < 4) {
            s = sc[j] & 63;
            m = sc[j + 4] & 63;
        } else {
            s = (sc[j + 4] & 15) + 16 * (sc[j - 4] >> 6);
            m = (sc[j + 4] >> 4) + 16 * (sc[j] >> 6);
        }
        const float ds = __fmul_rn(d, static_cast<float>(s)), mm = __fmul_rn(dmin, static_cast<float>(m));
        const std::uint8_t* qs = b + (TYPE == kQ5_K ? 48 : 16) + 32 * g;
        const std::uint8_t* qh = b + 16;
        const std::uint8_t hm = static_cast<std::uint8_t>(1u << j);
#pragma unroll
        for (int l = 0; l < 32; ++l) {
            int q = h == 0 ? (qs[l] & 15) : (qs[l] >> 4);
            if constexpr (TYPE == kQ5_K) q += (qh[l] & hm) ? 16 : 0;
            v[l] = __fsub_rn(__fmul_rn(ds, static_cast<float>(q)), mm);
        }
    } else if constexpr (TYPE == kQ6_K) {
        const std::uint8_t* b = rowp + (u >> 4) * 210;
        const int s16 = static_cast<int>(u & 15), n = s16 >> 3, p = (s16 & 7) >> 1, hh = s16 & 1;
        const float d = h2f(b + 208);
        const float ds = __fmul_rn(d, static_cast<float>(static_cast<std::int8_t>(b[192 + s16])));
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int l = 16 * hh + i;
            const int lo = p < 2 ? (b[64 * n + 32 * (p & 1) + l] & 15) : (b[64 * n + 32 * (p & 1) + l] >> 4);
            const int hi = (b[128 + 32 * n + l] >> (2 * p)) & 3;
            v[i] = __fmul_rn(ds, static_cast<float>(lo + 16 * hi - 32));
        }
    } else if constexpr (TYPE == kQ2_K) {
        const std::uint8_t* b = rowp + (u >> 4) * 84;
        const int s16 = static_cast<int>(u & 15), ib = s16 >> 1, hh = s16 & 1;
        const int n128 = ib >> 2, sub = ib & 3;
        const float d = h2f(b + 80), dmin = h2f(b + 82);
        const std::uint8_t scb = b[s16];
        const float ds = __fmul_rn(d, static_cast<float>(scb & 15u));
        const float mm = __fmul_rn(dmin, static_cast<float>(scb >> 4));
        const std::uint8_t* q = b + 16 + 32 * n128 + 16 * hh;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int qv = (q[i] >> (2 * sub)) & 3;
            v[i] = __fsub_rn(__fmul_rn(ds, static_cast<float>(qv)), mm);
        }
    } else if constexpr (TYPE == kQ3_K) {
        const std::uint8_t* b = rowp + (u >> 4) * 110;
        const int s16 = static_cast<int>(u & 15), ib = s16 >> 1, hh = s16 & 1;
        const int n128 = ib >> 2, sub = ib & 3;
        const std::uint8_t* sc = b + 96;
        const int lo = s16 < 8 ? (sc[s16] & 15) : (sc[s16 - 8] >> 4);
        const int hi = (sc[8 + (s16 & 3)] >> (2 * (s16 >> 2))) & 3;
        const float ds = __fmul_rn(h2f(b + 108), static_cast<float>((lo | (hi << 4)) - 32));
        const std::uint8_t* hm = b + 16 * hh;
        const std::uint8_t* q = b + 32 + 32 * n128 + 16 * hh;
        const std::uint8_t mask = static_cast<std::uint8_t>(1u << ib);
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int w = ((q[i] >> (2 * sub)) & 3) - ((hm[i] & mask) ? 0 : 4);
            v[i] = __fmul_rn(ds, static_cast<float>(w));
        }
    } else if constexpr (TYPE == kIQ2_XXS) {
        const std::uint8_t* b = rowp + (u >> 4) * 66;
        const int s16 = static_cast<int>(u & 15), ib = s16 >> 1, hh = s16 & 1;
        const std::uint32_t aux0 = rd32(b + 2 + 8 * ib);
        const std::uint32_t aux1 = rd32(b + 6 + 8 * ib);
        const float db = __fmul_rn(h2f(b), __fmul_rn(0.125f, static_cast<float>(2 * static_cast<int>(aux1 >> 28) + 1)));
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int l = 2 * hh + k;
            const std::uint64_t g64 = __ldg(&iq2xxs_grid[(aux0 >> (8 * l)) & 0xffu]);
            const std::uint32_t sn = ksigns8(aux1 >> (7 * l));
            unpack_iq_bytes8(g64, sn, db, v + 8 * k);
        }
    } else if constexpr (TYPE == kIQ2_XS) {
        const std::uint8_t* b = rowp + (u >> 4) * 74;
        const int s16 = static_cast<int>(u & 15), ib = s16 >> 1, hh = s16 & 1;
        const std::uint8_t scb = b[66 + ib];
        const int sc = hh ? (scb >> 4) : (scb & 15);
        const float db = __fmul_rn(h2f(b), __fmul_rn(0.125f, static_cast<float>(2 * sc + 1)));
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int l = 2 * hh + k;
            const std::uint16_t q16 = rd16(b + 2 + 8 * ib + 2 * l);
            const std::uint64_t g64 = __ldg(&iq2xs_grid[q16 & 511u]);
            const std::uint32_t sn = ksigns8(q16 >> 9);
            unpack_iq_bytes8(g64, sn, db, v + 8 * k);
        }
    } else if constexpr (TYPE == kIQ2_S) {
        const std::uint8_t* b = rowp + (u >> 4) * 82;
        const int s16 = static_cast<int>(u & 15), ib = s16 >> 1, hh = s16 & 1;
        const std::uint8_t scb = b[74 + ib];
        const int sc = hh ? (scb >> 4) : (scb & 15);
        const float db = __fmul_rn(h2f(b), __fmul_rn(0.125f, static_cast<float>(2 * sc + 1)));
        const std::uint32_t qhb = b[66 + ib];
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int l = 2 * hh + k;
            const int idx = static_cast<int>(b[2 + 4 * ib + l]) | static_cast<int>((qhb << (8 - 2 * l)) & 0x300u);
            const std::uint64_t g64 = __ldg(&iq2s_grid[idx]);
            const std::uint32_t sn = b[34 + 4 * ib + l];
            unpack_iq_bytes8(g64, sn, db, v + 8 * k);
        }
    } else if constexpr (TYPE == kIQ3_XXS) {
        const std::uint8_t* b = rowp + (u >> 4) * 98;
        const int s16 = static_cast<int>(u & 15), ib = s16 >> 1, hh = s16 & 1;
        const std::uint32_t aux32 = rd32(b + 66 + 4 * ib);
        const float db = __fmul_rn(h2f(b), __fmul_rn(0.25f, static_cast<float>(2 * static_cast<int>(aux32 >> 28) + 1)));
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int l = 2 * hh + k;
            const std::uint32_t g0 = __ldg(&iq3xxs_grid[b[2 + 8 * ib + 2 * l]]);
            const std::uint32_t g1 = __ldg(&iq3xxs_grid[b[2 + 8 * ib + 2 * l + 1]]);
            const std::uint32_t sn = ksigns8(aux32 >> (7 * l));
            unpack_iq_bytes4(g0, sn & 15u, db, v + 8 * k);
            unpack_iq_bytes4(g1, sn >> 4, db, v + 8 * k + 4);
        }
    } else if constexpr (TYPE == kIQ3_S) {
        const std::uint8_t* b = rowp + (u >> 4) * 110;
        const int s16 = static_cast<int>(u & 15), ib = s16 >> 1, hh = s16 & 1;
        const std::uint8_t scb = b[106 + (ib >> 1)];
        const int sc = (ib & 1) ? (scb >> 4) : (scb & 15);
        const float db = __fmul_rn(h2f(b), static_cast<float>(1 + 2 * sc));
        const std::uint32_t qhb = b[66 + ib];
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int l = 2 * hh + k;
            const int i0 = static_cast<int>(b[2 + 8 * ib + 2 * l]) | static_cast<int>((qhb << (8 - 2 * l)) & 0x100u);
            const int i1 = static_cast<int>(b[2 + 8 * ib + 2 * l + 1]) | static_cast<int>((qhb << (7 - 2 * l)) & 0x100u);
            const std::uint32_t g0 = __ldg(&iq3s_grid[i0]);
            const std::uint32_t g1 = __ldg(&iq3s_grid[i1]);
            const std::uint32_t sn = b[74 + 4 * ib + l];
            unpack_iq_bytes4(g0, sn & 15u, db, v + 8 * k);
            unpack_iq_bytes4(g1, sn >> 4, db, v + 8 * k + 4);
        }
    } else if constexpr (TYPE == kIQ4_XS) {
        const std::uint8_t* b = rowp + (u >> 3) * 136;
        const int ib = static_cast<int>(u & 7);
        const std::uint16_t sh = rd16(b + 2);
        const int ls = ((b[4 + (ib >> 1)] >> (4 * (ib & 1))) & 15) | (((sh >> (2 * ib)) & 3) << 4);
        const float dl = __fmul_rn(h2f(b), static_cast<float>(ls - 32));
        const std::uint8_t* q = b + 8 + 16 * ib;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const std::uint8_t qb = q[j];
            v[j] = __fmul_rn(dl, static_cast<float>(__ldg(&kvalues_iq4nl[qb & 15u])));
            v[j + 16] = __fmul_rn(dl, static_cast<float>(__ldg(&kvalues_iq4nl[qb >> 4])));
        }
    } else if constexpr (TYPE == kMXFP4) {
        const std::uint8_t* b = rowp + u * 17;
        const float d = e8m0_half(b[0]);
        const std::uint8_t* q = b + 1;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const std::uint8_t qb = q[j];
            v[j] = __fmul_rn(d, static_cast<float>(__ldg(&kvalues_fp4[qb & 15u])));
            v[j + 16] = __fmul_rn(d, static_cast<float>(__ldg(&kvalues_fp4[qb >> 4])));
        }
    } else {
        static_assert(TYPE == kNVFP4, "unexpected dense dequant type");
        const std::uint8_t* b = rowp + (u >> 2) * 36;
        const int sub = static_cast<int>(u & 3);
        const float d = ue4m3_half(b[sub]);
        const std::uint8_t* q = b + 4 + 8 * sub;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const std::uint8_t qb = q[j];
            v[j] = __fmul_rn(d, static_cast<float>(__ldg(&kvalues_fp4[qb & 15u])));
            v[j + 8] = __fmul_rn(d, static_cast<float>(__ldg(&kvalues_fp4[qb >> 4])));
        }
    }
}

template <int TYPE, bool HALF>
__global__ void dq_k(const std::uint8_t* __restrict__ w, long row0, long rows, long cols, void* dst, bool vec) {
    constexpr int N = unit_elems<TYPE>();
    const long upr = cols / N;
    const long i = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= rows * upr) return;
    const long r = i / upr, u = i - r * upr;
    const std::uint8_t* rowp = w + (row0 + r) * (cols / block_elems(TYPE)) * block_bytes(TYPE);
    float v[N];
    decode_unit<TYPE>(rowp, u, v);
    if constexpr (HALF) {
        unsigned short* o = static_cast<unsigned short*>(dst) + r * cols + u * N;
        unsigned int pk[N / 2];
#pragma unroll
        for (int k = 0; k < N / 2; ++k)
            pk[k] = static_cast<unsigned int>(__half_as_ushort(__float2half_rn(v[2 * k]))) |
                    (static_cast<unsigned int>(__half_as_ushort(__float2half_rn(v[2 * k + 1]))) << 16);
        if (vec) {
#pragma unroll
            for (int k = 0; k < N / 8; ++k)
                reinterpret_cast<uint4*>(o)[k] = make_uint4(pk[4 * k], pk[4 * k + 1], pk[4 * k + 2], pk[4 * k + 3]);
        } else {
#pragma unroll
            for (int k = 0; k < N / 2; ++k) {
                o[2 * k] = static_cast<unsigned short>(pk[k] & 0xffffu);
                o[2 * k + 1] = static_cast<unsigned short>(pk[k] >> 16);
            }
        }
    } else {
        float* o = static_cast<float*>(dst) + r * cols + u * N;
#pragma unroll
        for (int k = 0; k < N; ++k) o[k] = v[k];
    }
}

template <int TYPE, bool HALF>
__global__ void dq_simple_k(const void* __restrict__ w, long row0, long rows, long cols, void* dst) {
    const long i = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= rows * cols) return;
    const long src = row0 * cols + i;
    float v;
    if constexpr (TYPE == kF32) v = static_cast<const float*>(w)[src];
    else if constexpr (TYPE == kF16) v = __half2float(static_cast<const __half*>(w)[src]);
    else v = __uint_as_float(static_cast<unsigned int>(static_cast<const unsigned short*>(w)[src]) << 16);
    if constexpr (HALF) static_cast<__half*>(dst)[i] = __float2half_rn(v);
    else static_cast<float*>(dst)[i] = v;
}

template <int TYPE, bool HALF>
bool launch_q(const void* w, long row0, long rows, long cols, void* dst, cudaStream_t st) {
    constexpr int N = unit_elems<TYPE>();
    if (cols % block_elems(TYPE) != 0) return false;
    const long units = rows * (cols / N);
    const bool vec = HALF && (reinterpret_cast<std::uintptr_t>(dst) & 15) == 0;   // cols % 32 == 0: every unit stays 16-byte aligned
    dq_k<TYPE, HALF><<<static_cast<unsigned>((units + 127) / 128), 128, 0, st>>>(static_cast<const std::uint8_t*>(w), row0, rows, cols, dst, vec);
    return true;
}

template <int TYPE, bool HALF>
bool launch_simple(const void* w, long row0, long rows, long cols, void* dst, cudaStream_t st) {
    const long n = rows * cols;
    dq_simple_k<TYPE, HALF><<<static_cast<unsigned>((n + 255) / 256), 256, 0, st>>>(w, row0, rows, cols, dst);
    return true;
}

template <bool HALF>
bool dequant_dispatch(int type, const void* w, long row0, long rows, long cols, void* dst, cudaStream_t st) {
    if (rows <= 0 || cols <= 0 || w == nullptr || dst == nullptr) return false;
    if (is_iq_dense_type(type) && !dense_iq_enabled()) return false;
    switch (type) {
        case kQ8_0:    return launch_q<kQ8_0, HALF>(w, row0, rows, cols, dst, st);
        case kQ2_K:    return launch_q<kQ2_K, HALF>(w, row0, rows, cols, dst, st);
        case kQ3_K:    return launch_q<kQ3_K, HALF>(w, row0, rows, cols, dst, st);
        case kQ4_K:    return launch_q<kQ4_K, HALF>(w, row0, rows, cols, dst, st);
        case kQ5_K:    return launch_q<kQ5_K, HALF>(w, row0, rows, cols, dst, st);
        case kQ6_K:    return launch_q<kQ6_K, HALF>(w, row0, rows, cols, dst, st);
        case kIQ2_XXS: return launch_q<kIQ2_XXS, HALF>(w, row0, rows, cols, dst, st);
        case kIQ2_XS:  return launch_q<kIQ2_XS, HALF>(w, row0, rows, cols, dst, st);
        case kIQ3_XXS: return launch_q<kIQ3_XXS, HALF>(w, row0, rows, cols, dst, st);
        case kIQ3_S:   return launch_q<kIQ3_S, HALF>(w, row0, rows, cols, dst, st);
        case kIQ2_S:   return launch_q<kIQ2_S, HALF>(w, row0, rows, cols, dst, st);
        case kIQ4_XS:  return launch_q<kIQ4_XS, HALF>(w, row0, rows, cols, dst, st);
        case kMXFP4:   return launch_q<kMXFP4, HALF>(w, row0, rows, cols, dst, st);
        case kNVFP4:   return launch_q<kNVFP4, HALF>(w, row0, rows, cols, dst, st);
        case kF32:     return launch_simple<kF32, HALF>(w, row0, rows, cols, dst, st);
        case kF16:     return launch_simple<kF16, HALF>(w, row0, rows, cols, dst, st);
        case kBF16:    return launch_simple<kBF16, HALF>(w, row0, rows, cols, dst, st);
        default:       return false;
    }
}

}  // namespace

void test_force_dense_iq(int mode) { g_force_dense_iq.store(mode, std::memory_order_relaxed); }

bool dequant_supported(int type) {
    if (type == kQ8_0 || type == kQ4_K || type == kQ6_K || type == kF32 || type == kF16 || type == kBF16) return true;
    return is_iq_dense_type(type) && dense_iq_enabled();
}

bool dequant_f32(int type, const void* w, std::int64_t row0, std::int64_t rows, std::int64_t cols, float* dst, void* stream) {
    return dequant_dispatch<false>(type, w, row0, rows, cols, dst, static_cast<cudaStream_t>(stream));
}

bool dequant_f16(int type, const void* w, std::int64_t row0, std::int64_t rows, std::int64_t cols, std::uint16_t* dst, void* stream) {
    return dequant_dispatch<true>(type, w, row0, rows, cols, dst, static_cast<cudaStream_t>(stream));
}

struct DenseGemm::Impl {
    cublasHandle_t h = nullptr;
    cudaStream_t stream = nullptr;
    std::uint16_t* scratch = nullptr;
    std::int64_t scratch_elems = 0;
    ~Impl() {
        if (h != nullptr) cublasDestroy(h);
    }
};

DenseGemm::DenseGemm() : p_(new Impl()) {}
DenseGemm::~DenseGemm() = default;

bool DenseGemm::init_external(void* stream, void* wscratch, std::int64_t wscratch_elems, void* workspace, std::size_t ws_bytes,
                              std::string& err) {
    Impl& s = *p_;
    if (s.h != nullptr) {
        cublasDestroy(s.h);
        s.h = nullptr;
    }
    if (wscratch == nullptr || wscratch_elems <= 0) {
        err = "DenseGemm: no weight scratch";
        return false;
    }
    cublasStatus_t rc = cublasCreate(&s.h);
    if (rc != CUBLAS_STATUS_SUCCESS) {
        err = "DenseGemm: cublasCreate failed, status " + std::to_string(static_cast<int>(rc));
        s.h = nullptr;
        return false;
    }
    s.stream = static_cast<cudaStream_t>(stream);
    cublasSetStream(s.h, s.stream);
    if (workspace != nullptr && ws_bytes > 0) cublasSetWorkspace(s.h, workspace, ws_bytes);
    s.scratch = static_cast<std::uint16_t*>(wscratch);
    s.scratch_elems = wscratch_elems;
    return true;
}

bool DenseGemm::native(const std::uint16_t* x16, int type, const void* w, float* y, int T, std::int64_t n_out, std::int64_t n_in) {
    Impl& s = *p_;
    if (s.h == nullptr || x16 == nullptr || w == nullptr || y == nullptr || T <= 0 || n_out <= 0 || n_in <= 0) return false;
    if (!dequant_supported(type) || n_in > 2147483647ll || n_out > 2147483647ll) return false;
    const std::int64_t rows_per = s.scratch_elems / n_in;
    if (rows_per <= 0) return false;
    const float one = 1.f, zero = 0.f;
    for (std::int64_t r0 = 0; r0 < n_out; r0 += rows_per) {
        const std::int64_t nr = n_out - r0 < rows_per ? n_out - r0 : rows_per;
        if (!dequant_f16(type, w, r0, nr, n_in, s.scratch, s.stream)) return false;
        const cublasStatus_t rc = cublasGemmEx(s.h, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(nr), T, static_cast<int>(n_in), &one, s.scratch,
                                               CUDA_R_16F, static_cast<int>(n_in), x16, CUDA_R_16F, static_cast<int>(n_in), &zero, y + r0,
                                               CUDA_R_32F, static_cast<int>(n_out), CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (rc != CUBLAS_STATUS_SUCCESS) return false;
    }
    return true;
}

}  // namespace strata::hy4_flash::pgemm
