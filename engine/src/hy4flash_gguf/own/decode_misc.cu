// Strata's own small decode-side kernels for the Hy4-Flash GGUF engine: the rule E activation quantisers (plain and
// fused with SwiGLU), the weighted expert combine, the weight dequantiser to F32 and the BF16 matvec. Clean-room.
#include "strata/hy4flash_gguf/own.hpp"
#include "strata/hy4flash_gguf/own_decode.hpp"
#define GGML_COMMON_IMPL_CUDA
#include "strata/quant/strata-quant-common.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "own/act_quant.cuh"
#include "own/swiglu_math.hpp"

namespace strata::hy4_flash::own {
namespace {

constexpr int kThreads = 128;

unsigned grid_for(long long n, int threads = kThreads) { return (unsigned) std::max<long long>(1, (n + threads - 1) / threads); }

void need_stream(const char* who, const void* stream) {
    if (stream == nullptr) throw std::invalid_argument(std::string(who) + ": a non-null stream is required");
}

// ------------------------------------------------------------------ activation quantisers

template <bool VEC>
__global__ void quant_k(const float* x, char* out, long long n_blocks, int nb, int K, size_t row, size_t dsz) {
    own_pdl_trigger();
    own_pdl_wait();
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_blocks) return;
    float v[32];
    load32<VEC>(x + i * 32, v);
    store_dec_block(out, i, nb, K, row, dsz, v);
}

// own_silu: the exponential shared with the CPU expert rows (own/swiglu_math.hpp), so that both quantise the same h
__device__ __forceinline__ float silu_dev(float g) { return own_silu(g); }

/// CLAMP: gate bounded above by `limit` only, up at both ends. MASKED: columns with mask[col] < 0 are skipped.
template <bool VEC, bool CLAMP, bool MASKED>
__global__ void swiglu_quant_k(const float* gate, const float* up, char* out, long long n_blocks, int blocks_per_col, int K, size_t row, size_t dsz,
                               float limit, const int32_t* mask) {
    own_pdl_trigger();
    own_pdl_wait();
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_blocks) return;
    if (MASKED && mask[i / blocks_per_col] < 0) return;
    float g[32], u[32], h[32];
    load32<VEC>(gate + i * 32, g);
    load32<VEC>(up + i * 32, u);
#pragma unroll
    for (int e = 0; e < 32; ++e) {
        float ge = g[e], ue = u[e];
        if (CLAMP) {
            ge = fminf(ge, limit);
            ue = fminf(fmaxf(ue, -limit), limit);
        }
        h[e] = __fmul_rn(silu_dev(ge), ue);
    }
    store_dec_block(out, i, blocks_per_col, K, row, dsz, h);
}

bool aligned16(const void* a, const void* b = nullptr) {
    return ((reinterpret_cast<std::uintptr_t>(a) | (b ? reinterpret_cast<std::uintptr_t>(b) : 0)) & 15u) == 0;
}

template <bool CLAMP, bool MASKED>
void swiglu_launch(const char* who, const float* gate, const float* up, void* out, int n_in, int ncols, float limit,
                   const int32_t* mask, void* stream) {
    need_stream(who, stream);
    if (n_in <= 0 || n_in % 32 != 0 || ncols < 1) throw std::invalid_argument(std::string(who) + ": bad shape");
    const long long nb = (long long) ncols * (n_in / 32);
    const auto s = static_cast<cudaStream_t>(stream);
    auto* o = static_cast<char*>(out);
    const size_t row = act_row_size(n_in), dsz = row_dsz(n_in);
    if (aligned16(gate, up))
        own_launch_pdl(swiglu_quant_k<true, CLAMP, MASKED>, dim3(grid_for(nb)), dim3(kThreads), 0, s,
                       gate, up, o, nb, n_in / 32, n_in, row, dsz, limit, mask);
    else
        own_launch_pdl(swiglu_quant_k<false, CLAMP, MASKED>, dim3(grid_for(nb)), dim3(kThreads), 0, s,
                       gate, up, o, nb, n_in / 32, n_in, row, dsz, limit, mask);
}

// ------------------------------------------------------------------ expert combine

__global__ void combine_k(const float* parts, const float* weights, const float* shared, float* out, long long n_embd,
                          int k, long long total) {
    own_pdl_trigger();
    own_pdl_wait();
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const long long t = i / n_embd, e = i - t * n_embd;
    const float* pr = parts + t * k * n_embd + e;
    const float* wr = weights + t * k;
    float acc = __fmul_rn(pr[0], wr[0]);
    for (int j = 1; j < k; ++j) acc = __fmaf_rn(pr[(long long) j * n_embd], wr[j], acc);
    if (shared != nullptr) acc = __fadd_rn(acc, shared[i]);
    out[i] = acc;
}

// ------------------------------------------------------------------ dequantisation to F32

__device__ __forceinline__ float half_bits(unsigned bits) { return __half2float(__ushort_as_half((unsigned short) bits)); }

__device__ __forceinline__ float e8m0_half_dev(unsigned e) {
    return __uint_as_float(e < 2u ? (0x00200000u << e) : ((e - 1u) << 23));
}

__device__ __forceinline__ float ue4m3_half_dev(unsigned raw) {
    const unsigned e = (raw >> 3) & 0x0Fu, m = raw & 7u;
    if (e == 0u) return __fmul_rn(static_cast<float>(m), 9.765625e-4f);
    if (e == 15u && m == 7u) return 0.0f;
    return __uint_as_float(((e + 119u) << 23) | (m << 20));
}

__device__ __forceinline__ float dequant_elem(int type, const unsigned char* blocks, long long r, int c, long long cols) {
    float v;
    switch (type) {
        case kTypeQ8_0: {
            const unsigned char* b = blocks + (r * (cols / 32) + c / 32) * 34;
            const float d = half_bits(b[0] | (b[1] << 8));
            v = __fmul_rn(d, (float) (int) (signed char) b[2 + (c & 31)]);
            break;
        }
        case kTypeQ2_K: {
            const unsigned char* b = blocks + (r * (cols / 256) + c / 256) * 84;
            const int i = c & 255, n128 = i >> 7, sub = (i >> 5) & 3, l32 = i & 31, is = i >> 4;
            const int sc = b[is] & 15, m = b[is] >> 4;
            const int q = (b[16 + 32 * n128 + l32] >> (2 * sub)) & 3;
            const float d = half_bits(b[80] | (b[81] << 8)), dmin = half_bits(b[82] | (b[83] << 8));
            v = __fsub_rn(__fmul_rn(__fmul_rn(d, (float) sc), (float) q), __fmul_rn(dmin, (float) m));
            break;
        }
        case kTypeQ3_K: {
            const unsigned char* b = blocks + (r * (cols / 256) + c / 256) * 110;
            const int i = c & 255, n128 = i >> 7, ib = i >> 5, sub = ib & 3, is = i >> 4, l32 = i & 31;
            const unsigned char hm_bit = (unsigned char) (1u << ib);
            const int q = ((b[32 + 32 * n128 + l32] >> (2 * sub)) & 3) - ((b[l32] & hm_bit) ? 0 : 4);
            const unsigned char* sc_p = b + 96;
            const unsigned lo4 = (is < 8) ? (sc_p[is] & 15u) : (sc_p[is - 8] >> 4);
            const unsigned hi2 = (sc_p[8 + (is & 3)] >> (2 * (is >> 2))) & 3u;
            const int sc = (int) (lo4 | (hi2 << 4)) - 32;
            const float d = half_bits(b[108] | (b[109] << 8));
            v = __fmul_rn(__fmul_rn(d, (float) sc), (float) q);
            break;
        }
        case kTypeQ4_K: {
            const unsigned char* b = blocks + (r * (cols / 256) + c / 256) * 144;
            const int i = c & 255, g = i >> 6, hh = (i >> 5) & 1, l = i & 31, j = 2 * g + hh;
            const float d = half_bits(b[0] | (b[1] << 8)), dmin = half_bits(b[2] | (b[3] << 8));
            const unsigned char* sc = b + 4;
            int s, m;
            if (j < 4) {
                s = sc[j] & 63;
                m = sc[j + 4] & 63;
            } else {
                s = (sc[j + 4] & 15) | ((sc[j - 4] >> 6) << 4);
                m = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4);
            }
            const unsigned char qb = b[16 + 32 * g + l];
            const int q = hh ? (qb >> 4) : (qb & 15);
            v = __fsub_rn(__fmul_rn(__fmul_rn(d, (float) s), (float) q), __fmul_rn(dmin, (float) m));
            break;
        }
        case kTypeQ5_K: {
            const unsigned char* b = blocks + (r * (cols / 256) + c / 256) * 176;
            const int i = c & 255, g = i >> 6, hh = (i >> 5) & 1, l = i & 31, j = i >> 5;
            const float d = half_bits(b[0] | (b[1] << 8)), dmin = half_bits(b[2] | (b[3] << 8));
            const unsigned char* sc = b + 4;
            int s, m;
            if (j < 4) {
                s = sc[j] & 63;
                m = sc[j + 4] & 63;
            } else {
                s = (sc[j + 4] & 15) | ((sc[j - 4] >> 6) << 4);
                m = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4);
            }
            const unsigned char qb = b[48 + 32 * g + l];
            const int q = (hh ? (qb >> 4) : (qb & 15)) + ((b[16 + l] & (1u << j)) ? 16 : 0);
            v = __fsub_rn(__fmul_rn(__fmul_rn(d, (float) s), (float) q), __fmul_rn(dmin, (float) m));
            break;
        }
        case kTypeQ6_K: {
            const unsigned char* b = blocks + (r * (cols / 256) + c / 256) * 210;
            const int i = c & 255, n = i >> 7, p = (i >> 5) & 3, l = i & 31;
            const unsigned char qlb = b[64 * n + (p & 1) * 32 + l];
            const int low4 = (p >> 1) ? (qlb >> 4) : (qlb & 15);
            const int high2 = (b[128 + 32 * n + l] >> (2 * p)) & 3;
            const int q = low4 + 16 * high2 - 32;
            const int sc = (int) (signed char) b[192 + 8 * n + 2 * p + (l >> 4)];
            const float d = half_bits(b[208] | (b[209] << 8));
            v = __fmul_rn(__fmul_rn(d, (float) sc), (float) q);
            break;
        }
        case kTypeIQ2_XXS: {
            const unsigned char* b = blocks + (r * (cols / 256) + c / 256) * 66;
            const int i = c & 255, ib32 = i >> 5, l = (i >> 3) & 3, k = i & 7;
            const float d = half_bits(b[0] | (b[1] << 8));
            const unsigned char* p0 = b + 2 + 8 * ib32;
            const unsigned aux1 = (unsigned) p0[4] | ((unsigned) p0[5] << 8) | ((unsigned) p0[6] << 16) | ((unsigned) p0[7] << 24);
            const float db = __fmul_rn(__fmul_rn(d, __fadd_rn(0.5f, (float) (aux1 >> 28))), 0.25f);
            const unsigned gv = (unsigned) ((iq2xxs_grid[p0[l]] >> (8 * k)) & 0xFFu);
            const unsigned sn = ksigns_iq2xs[(aux1 >> (7 * l)) & 127u];
            const int sgv = (sn & (1u << k)) ? -(int) gv : (int) gv;
            v = __fmul_rn(db, (float) sgv);
            break;
        }
        case kTypeIQ2_XS: {
            const unsigned char* b = blocks + (r * (cols / 256) + c / 256) * 74;
            const int i = c & 255, ib32 = i >> 5, l = (i >> 3) & 3, k = i & 7;
            const float d = half_bits(b[0] | (b[1] << 8));
            const unsigned sc_byte = b[66 + ib32];
            const unsigned sc_nib = (l < 2) ? (sc_byte & 15u) : (sc_byte >> 4);
            const float db = __fmul_rn(__fmul_rn(d, __fadd_rn(0.5f, (float) sc_nib)), 0.25f);
            const unsigned q16 = (unsigned) b[2 + 8 * ib32 + 2 * l] | ((unsigned) b[2 + 8 * ib32 + 2 * l + 1] << 8);
            const unsigned gv = (unsigned) ((iq2xs_grid[q16 & 511u] >> (8 * k)) & 0xFFu);
            const unsigned sn = ksigns_iq2xs[q16 >> 9];
            const int sgv = (sn & (1u << k)) ? -(int) gv : (int) gv;
            v = __fmul_rn(db, (float) sgv);
            break;
        }
        case kTypeIQ3_XXS: {
            const unsigned char* b = blocks + (r * (cols / 256) + c / 256) * 98;
            const int i = c & 255, ib32 = i >> 5, l = (i >> 3) & 3, h4 = (i >> 2) & 1, k = i & 3;
            const float d = half_bits(b[0] | (b[1] << 8));
            const unsigned char* sp = b + 66 + 4 * ib32;
            const unsigned aux32 = (unsigned) sp[0] | ((unsigned) sp[1] << 8) | ((unsigned) sp[2] << 16) | ((unsigned) sp[3] << 24);
            const float db = __fmul_rn(__fmul_rn(d, __fadd_rn(0.5f, (float) (aux32 >> 28))), 0.5f);
            const unsigned gv = (iq3xxs_grid[b[2 + 8 * ib32 + 2 * l + h4]] >> (8 * k)) & 0xFFu;
            const unsigned sn = ksigns_iq2xs[(aux32 >> (7 * l)) & 127u];
            const int sgv = (sn & (1u << (4 * h4 + k))) ? -(int) gv : (int) gv;
            v = __fmul_rn(db, (float) sgv);
            break;
        }
        case kTypeIQ4_NL: {
            const unsigned char* b = blocks + (r * (cols / 32) + c / 32) * 18;
            const int i = c & 31, hh = i >> 4, l = i & 15;
            const float d = half_bits(b[0] | (b[1] << 8));
            const unsigned qb = b[2 + l];
            const int q = kvalues_iq4nl[hh ? (qb >> 4) : (qb & 15u)];
            v = __fmul_rn(d, (float) q);
            break;
        }
        case kTypeIQ3_S: {
            const unsigned char* b = blocks + (r * (cols / 256) + c / 256) * 110;
            const int i = c & 255, ib32 = i >> 5, l = (i >> 3) & 3, h4 = (i >> 2) & 1, k = i & 3;
            const float d = half_bits(b[0] | (b[1] << 8));
            const unsigned sc_byte = b[106 + (ib32 >> 1)];
            const unsigned sc_nib = (ib32 & 1) ? (sc_byte >> 4) : (sc_byte & 15u);
            const float db = __fmul_rn(d, __fadd_rn(1.0f, __fmul_rn(2.0f, (float) sc_nib)));
            const unsigned qh_b = b[66 + ib32];
            const unsigned idx = (unsigned) b[2 + 8 * ib32 + 2 * l + h4] | ((qh_b << (8 - 2 * l - h4)) & 0x100u);
            const unsigned gv = (iq3s_grid[idx] >> (8 * k)) & 0xFFu;
            const unsigned sn = b[74 + 4 * ib32 + l];
            const int sgv = (sn & (1u << (4 * h4 + k))) ? -(int) gv : (int) gv;
            v = __fmul_rn(db, (float) sgv);
            break;
        }
        case kTypeIQ2_S: {
            const unsigned char* b = blocks + (r * (cols / 256) + c / 256) * 82;
            const int i = c & 255, ib32 = i >> 5, l = (i >> 3) & 3, k = i & 7;
            const float d = half_bits(b[0] | (b[1] << 8));
            const unsigned sc_byte = b[74 + ib32];
            const unsigned sc_nib = (l < 2) ? (sc_byte & 15u) : (sc_byte >> 4);
            const float db = __fmul_rn(__fmul_rn(d, __fadd_rn(0.5f, (float) sc_nib)), 0.25f);
            const unsigned idx = (unsigned) b[2 + 4 * ib32 + l] | (((unsigned) b[66 + ib32] << (8 - 2 * l)) & 0x300u);
            const unsigned gv = (unsigned) ((iq2s_grid[idx] >> (8 * k)) & 0xFFu);
            const unsigned sn = b[34 + 4 * ib32 + l];
            const int sgv = (sn & (1u << k)) ? -(int) gv : (int) gv;
            v = __fmul_rn(db, (float) sgv);
            break;
        }
        case kTypeIQ4_XS: {
            const unsigned char* b = blocks + (r * (cols / 256) + c / 256) * 136;
            const int i = c & 255, ib = i >> 5, hh = (i >> 4) & 1, j = i & 15;
            const float d = half_bits(b[0] | (b[1] << 8));
            const unsigned scales_h = (unsigned) b[2] | ((unsigned) b[3] << 8);
            const int ls = (int) (((b[4 + (ib >> 1)] >> (4 * (ib & 1))) & 15u) | (((scales_h >> (2 * ib)) & 3u) << 4));
            const float dl = __fmul_rn(d, (float) (ls - 32));
            const unsigned qb = b[8 + 16 * ib + j];
            const int q = kvalues_iq4nl[hh ? (qb >> 4) : (qb & 15u)];
            v = __fmul_rn(dl, (float) q);
            break;
        }
        case kTypeMXFP4: {
            const unsigned char* b = blocks + (r * (cols / 32) + c / 32) * 17;
            const int i = c & 31, hh = i >> 4, j = i & 15;
            const float d = e8m0_half_dev(b[0]);
            const unsigned qb = b[1 + j];
            const int q = kvalues_fp4[hh ? (qb >> 4) : (qb & 15u)];
            v = __fmul_rn(d, (float) q);
            break;
        }
        case kTypeNVFP4: {
            const unsigned char* b = blocks + (r * (cols / 64) + c / 64) * 36;
            const int i = c & 63, sub16 = i >> 4, hh = (i >> 3) & 1, j = i & 7;
            const float d = ue4m3_half_dev(b[sub16]);
            const unsigned qb = b[4 + 8 * sub16 + j];
            const int q = kvalues_fp4[hh ? (qb >> 4) : (qb & 15u)];
            v = __fmul_rn(d, (float) q);
            break;
        }
        case kTypeBF16: {
            const unsigned short* h = reinterpret_cast<const unsigned short*>(blocks) + r * cols + c;
            v = __uint_as_float(((unsigned) *h) << 16);
            break;
        }
        case kTypeF16: {
            const unsigned short* h = reinterpret_cast<const unsigned short*>(blocks) + r * cols + c;
            v = half_bits(*h);
            break;
        }
        default: {
            v = reinterpret_cast<const float*>(blocks)[r * cols + c];
            break;
        }
    }
    return v;
}

__global__ void dequant_k(int type, const unsigned char* blocks, long long row0, long long rows, long long cols, float* out) {
    const long long e = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= rows * cols) return;
    const long long r = row0 + e / cols;
    const int c = (int) (e % cols);
    out[e] = dequant_elem(type, blocks, r, c, cols);
}

__global__ void dequant_gather_broadcast_k(int type, const unsigned char* blocks, const int32_t* row_ids,
                                           long long single_row, int n_tok, long long cols, int hc, float* out) {
    own_pdl_trigger();
    own_pdl_wait();
    const long long total = (long long) n_tok * cols;
    for (long long e = (long long) blockIdx.x * blockDim.x + threadIdx.x; e < total;
         e += (long long) gridDim.x * blockDim.x) {
        const long long t = e / cols;
        const int c = (int) (e - t * cols);
        const long long r = row_ids != nullptr ? static_cast<long long>(row_ids[t]) : single_row;
        const float v = dequant_elem(type, blocks, r, c, cols);
        const long long base = t * (long long) hc * cols + c;
        for (int h = 0; h < hc; ++h) out[base + (long long) h * cols] = v;
    }
}

int dequant_block_elems(int type) {
    switch (type) {
        case kTypeF32:
        case kTypeF16:
        case kTypeBF16:   return 1;
        case kTypeQ8_0:
        case kTypeIQ4_NL:
        case kTypeMXFP4:  return 32;
        case kTypeNVFP4:  return 64;
        case kTypeQ2_K:
        case kTypeQ3_K:
        case kTypeQ4_K:
        case kTypeQ5_K:
        case kTypeQ6_K:
        case kTypeIQ2_XXS:
        case kTypeIQ2_XS:
        case kTypeIQ3_XXS:
        case kTypeIQ3_S:
        case kTypeIQ2_S:
        case kTypeIQ4_XS: return 256;
        default:          return 0;
    }
}

// ------------------------------------------------------------------ BF16 matvec

/// Element i of a row belongs to lane (i >> 3) & 31; a lane adds its elements in increasing i with one fma chain a
/// column; the 32 partials are added by the xor butterfly 16, 8, 4, 2, 1.
template <int NC, bool VEC, bool XV>
__global__ void __launch_bounds__(128) bf16_k(const float* x, const unsigned short* w, float* y, long long n_in, long long n_out) {
    own_pdl_trigger();
    own_pdl_wait();
    const int lane = threadIdx.x & 31;
    const long long row = (long long) blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= n_out) return;
    const unsigned short* wr = w + row * n_in;
    float acc[NC];
#pragma unroll
    for (int j = 0; j < NC; ++j) acc[j] = 0.0f;
    for (long long c = lane; c * 8 < n_in; c += 32) {
        unsigned short wv[8];
        if (VEC) {
            const uint4 t = __ldg(reinterpret_cast<const uint4*>(wr) + c);
            wv[0] = (unsigned short) t.x; wv[1] = (unsigned short) (t.x >> 16);
            wv[2] = (unsigned short) t.y; wv[3] = (unsigned short) (t.y >> 16);
            wv[4] = (unsigned short) t.z; wv[5] = (unsigned short) (t.z >> 16);
            wv[6] = (unsigned short) t.w; wv[7] = (unsigned short) (t.w >> 16);
        } else {
#pragma unroll
            for (int t = 0; t < 8; ++t) wv[t] = (c * 8 + t < n_in) ? __ldg(wr + c * 8 + t) : (unsigned short) 0;
        }
        float xr[NC][8];
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (XV) {   // 16-byte aligned activations: two vector loads a column
                const float4* xp = reinterpret_cast<const float4*>(x + (long long) j * n_in + c * 8);
                const float4 a = __ldg(xp), b = __ldg(xp + 1);
                xr[j][0] = a.x; xr[j][1] = a.y; xr[j][2] = a.z; xr[j][3] = a.w;
                xr[j][4] = b.x; xr[j][5] = b.y; xr[j][6] = b.z; xr[j][7] = b.w;
            } else {
#pragma unroll
                for (int t = 0; t < 8; ++t) xr[j][t] = (VEC || c * 8 + t < n_in) ? __ldg(x + (long long) j * n_in + c * 8 + t) : 0.0f;
            }
        }
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const float wf = __uint_as_float(((unsigned) wv[t]) << 16);
            if (VEC || c * 8 + t < n_in) {
#pragma unroll
                for (int j = 0; j < NC; ++j) acc[j] = __fmaf_rn(xr[j][t], wf, acc[j]);
            }
        }
    }
#pragma unroll
    for (int j = 0; j < NC; ++j) {
        float v = acc[j];
        v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 16));
        v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 8));
        v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 4));
        v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 2));
        v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 1));
        if (lane == 0) y[(long long) j * n_out + row] = v;
    }
}

template <int NC>
void bf16_launch(const float* x, const unsigned short* w, float* y, long long n_in, long long n_out, cudaStream_t s) {
    const unsigned grid = (unsigned) ((n_out + 3) / 4);
    if (n_in % 8 == 0 && aligned16(w)) {
        if (aligned16(x))   // the column stride n_in * 4 is then a multiple of 32 bytes too
            own_launch_pdl(bf16_k<NC, true, true>, dim3(grid), dim3(128), 0, s, x, w, y, n_in, n_out);
        else
            own_launch_pdl(bf16_k<NC, true, false>, dim3(grid), dim3(128), 0, s, x, w, y, n_in, n_out);
    } else {
        own_launch_pdl(bf16_k<NC, false, false>, dim3(grid), dim3(128), 0, s, x, w, y, n_in, n_out);
    }
}

}  // namespace

void quantize_act(const float* x, void* out, int n_in, int ncols, void* stream) {
    need_stream("quantize_act", stream);
    if (n_in <= 0 || n_in % 32 != 0 || ncols < 1) throw std::invalid_argument("quantize_act: n_in must be a positive multiple of 32");
    const long long nb = (long long) ncols * (n_in / 32);
    const auto s = static_cast<cudaStream_t>(stream);
    if (aligned16(x))
        own_launch_pdl(quant_k<true>, dim3(grid_for(nb)), dim3(kThreads), 0, s,
                       x, static_cast<char*>(out), nb, n_in / 32, n_in, act_row_size(n_in), row_dsz(n_in));
    else
        own_launch_pdl(quant_k<false>, dim3(grid_for(nb)), dim3(kThreads), 0, s,
                       x, static_cast<char*>(out), nb, n_in / 32, n_in, act_row_size(n_in), row_dsz(n_in));
}

void swiglu_quantize_act(const float* gate, const float* up, void* out, int n_in, int ncols, void* stream) {
    swiglu_launch<false, false>("swiglu_quantize_act", gate, up, out, n_in, ncols, 0.0f, nullptr, stream);
}

void swiglu_clamp_quantize_act(const float* gate, const float* up, void* out, int n_in, int ncols, float limit,
                               void* stream) {
    swiglu_launch<true, false>("swiglu_clamp_quantize_act", gate, up, out, n_in, ncols, limit, nullptr, stream);
}

void swiglu_clamp_quantize_act_masked(const float* gate, const float* up, void* out, int n_in, int ncols, float limit,
                                      const int32_t* mask, void* stream) {
    if (mask == nullptr) throw std::invalid_argument("swiglu_clamp_quantize_act_masked: the mask is required");
    swiglu_launch<true, true>("swiglu_clamp_quantize_act_masked", gate, up, out, n_in, ncols, limit, mask, stream);
}

void moe_combine_multi(const float* parts, const float* weights, const float* shared, float* output, std::int64_t n_embd,
                       std::int64_t k, int n_tok, void* stream) {
    need_stream("moe_combine_multi", stream);
    if (n_embd < 1 || k < 1 || n_tok < 1) throw std::invalid_argument("moe_combine_multi: bad shape");
    const long long total = (long long) n_tok * n_embd;
    own_launch_pdl(combine_k, dim3(grid_for(total, 256)), dim3(256), 0, static_cast<cudaStream_t>(stream),
                   parts, weights, shared, output, (long long) n_embd, (int) k, total);
}

bool dequant_f32(int type, const void* blocks, std::int64_t row0, std::int64_t rows, std::int64_t cols, float* out,
                 void* stream) {
    const int be = dequant_block_elems(type);
    if (be == 0 || stream == nullptr || rows < 1 || cols < 1 || cols % be != 0) return false;
    const long long n = rows * cols;
    dequant_k<<<grid_for(n, 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        type, static_cast<const unsigned char*>(blocks), row0, rows, cols, out);
    return true;
}

bool dequant_f32_gather_broadcast(int type, const void* blocks, const std::int32_t* d_row_ids,
                                  std::int64_t single_row, int n_tok, std::int64_t cols, int hc,
                                  float* out, void* stream) {
    const int be = dequant_block_elems(type);
    if (be == 0 || blocks == nullptr || out == nullptr || stream == nullptr || n_tok < 1 || hc < 1 ||
        cols < 1 || cols % be != 0 || (n_tok > 1 && d_row_ids == nullptr))
        return false;
    const long long total = (long long) n_tok * cols;
    const unsigned grid = (unsigned) std::min<long long>(65535, std::max<long long>(1, (total + 255) / 256));
    own_launch_pdl(dequant_gather_broadcast_k, dim3(grid), dim3(256), 0, static_cast<cudaStream_t>(stream),
                   type, static_cast<const unsigned char*>(blocks), d_row_ids, (long long) single_row,
                   n_tok, (long long) cols, hc, out);
    return true;
}

void bf16_gemv(const float* x, const std::uint16_t* w, float* y, std::int64_t n_in, std::int64_t n_out, void* stream) {
    bf16_gemv_cols(x, w, y, n_in, n_out, 1, stream);
}

void bf16_gemv_cols(const float* x, const std::uint16_t* w, float* y, std::int64_t n_in, std::int64_t n_out, int ncols,
                    void* stream) {
    need_stream("bf16_gemv", stream);
    if (n_in < 2 || n_in % 2 != 0 || n_out < 1 || ncols < 1) throw std::invalid_argument("bf16_gemv: bad shape");
    const auto s = static_cast<cudaStream_t>(stream);
    const auto* wv = reinterpret_cast<const unsigned short*>(w);
    for (int c0 = 0; c0 < ncols;) {
        const int left = ncols - c0;
        const float* xc = x + (std::int64_t) c0 * n_in;
        float* yc = y + (std::int64_t) c0 * n_out;
        if (left >= 8) { bf16_launch<8>(xc, wv, yc, n_in, n_out, s); c0 += 8; }
        else if (left >= 4) { bf16_launch<4>(xc, wv, yc, n_in, n_out, s); c0 += 4; }
        else if (left >= 2) { bf16_launch<2>(xc, wv, yc, n_in, n_out, s); c0 += 2; }
        else { bf16_launch<1>(xc, wv, yc, n_in, n_out, s); c0 += 1; }
    }
}

}  // namespace strata::hy4_flash::own
