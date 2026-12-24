// The x86 vector tiers of Strata's own CPU row kernels.  Included by own_rows_avx2.cpp (OWN_VNNI 0: AVX2 + F16C + FMA) and
// own_rows_vnni.cpp (OWN_VNNI 1: the same with AVX-512 VNNI byte dot products on 256-bit registers).  Clean-room, see
// own_rows.hpp for the arithmetic they must reproduce bit for bit: exact int32 sums, then the fixed fp32 sequence of
// 32 lane partials fed by fused multiply-adds and added by the xor-butterfly of the GPU decode kernels.  The including
// files compile with -ffp-contract=off / #pragma fp_contract(off): every fma below is an explicit intrinsic.
#include "strata/hy4flash_gguf/cpu/own_rows.hpp"

#include "own/act_format.hpp"

#include <immintrin.h>

#include <cstddef>
#include <cstdint>
#include <cstring>

#ifndef OWN_VNNI
#error "define OWN_VNNI to 0 or 1 before including own_rows_x86.inc"
#endif

namespace strata::hy4_flash::cpu::own_rows {
using own::ActBlock;
namespace {

#if defined(_MSC_VER)
#define OWN_INLINE __forceinline
#else
#define OWN_INLINE __attribute__((always_inline)) inline
#endif

static_assert(sizeof(ActBlock) == 40, "the gathers below assume a 10-float stride");

inline int imin(int a, int b) { return a < b ? a : b; }   // (not std::min: no weak symbol from a TU with wider ISA flags)
inline const ActBlock* ab(const void* p) { return static_cast<const ActBlock*>(p); }
inline std::uint16_t rd16(const std::uint8_t* p) { return static_cast<std::uint16_t>(p[0] | (p[1] << 8)); }
inline float h2f(std::uint16_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h))); }
inline __m256i load256(const void* p) { return _mm256_loadu_si256(static_cast<const __m256i*>(p)); }

/// 8 int32 lanes: lane j is the exact dot product of bytes 4j..4j+3 of 32 unsigned (u) by 32 signed (s) bytes.
inline __m256i dot_u8s8(__m256i u, __m256i s) {
#if OWN_VNNI
    return _mm256_dpbusd_epi32(_mm256_setzero_si256(), u, s);
#else
    return _mm256_madd_epi16(_mm256_maddubs_epi16(u, s), _mm256_set1_epi16(1));
#endif
}

/// For four dot vectors a, b, c, d (as dot_u8s8 returns them): [sum of the low 4 lanes of a, b, c, d | sum of the high 4 lanes of a, b, c, d],
/// i.e. the exact dot products of the first and of the last 16 bytes of each.
inline __m256i half_sums4(__m256i a, __m256i b, __m256i c, __m256i d) {
    return _mm256_hadd_epi32(_mm256_hadd_epi32(a, b), _mm256_hadd_epi32(c, d));
}

/// The GPU kernels' xor-butterfly 16, 8, 4, 2, 1 over 32 lane partials held as four vectors (a0 = lanes 0..7, ..., a3 = lanes 24..31).
/// Each step adds lane i and lane i^s; both operands of every add are the same pair as in the scalar loop (addition is commutative),
/// and every lane ends with the same bits, so the symmetric half is dropped.
inline float butterfly_x4(__m256 a0, __m256 a1, __m256 a2, __m256 a3) {
    const __m256 s0 = _mm256_add_ps(a0, a2), s1 = _mm256_add_ps(a1, a3);   // xor 16: lanes 0..15
    const __m256 u = _mm256_add_ps(s0, s1);                                  // xor 8:  lanes 0..7
    const __m128 lo = _mm256_castps256_ps128(u), hi = _mm256_extractf128_ps(u, 1);
    const __m128 w = _mm_add_ps(lo, hi);                                     // xor 4:  lanes 0..3
    const __m128 x = _mm_add_ps(w, _mm_shuffle_ps(w, w, 0x4E));              // xor 2:  [w0+w2, w1+w3, w2+w0, w3+w1]
    const __m128 y = _mm_add_ps(x, _mm_shuffle_ps(x, x, 0xB1));              // xor 1:  lane 0 = (w0+w2) + (w1+w3)
    return _mm_cvtss_f32(y);
}

// ---- the activation quantiser (rule E), equal to the scalar tier bit for bit ----------------------------------------
inline int hsum_epi32(__m256i v) {
    const __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    const __m128i t = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
    return _mm_cvtsi128_si32(_mm_add_epi32(t, _mm_shuffle_epi32(t, 0xB1)));
}

void quant_x86(const float* x, std::int64_t k, void* out) {
    ActBlock* o = static_cast<ActBlock*>(out);
    const __m256 absmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m256 signmask = _mm256_castsi256_ps(_mm256_set1_epi32(static_cast<int>(0x80000000u)));
    const __m256 half = _mm256_set1_ps(0.5f), lim = _mm256_set1_ps(127.0f), nlim = _mm256_set1_ps(-127.0f);
    const __m256i order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    for (std::int64_t b = 0; b < k / 32; ++b) {
        const float* xb = x + 32 * b;
        __m256 v[4];
        for (int i = 0; i < 4; ++i) v[i] = _mm256_loadu_ps(xb + 8 * i);
        __m256 m = _mm256_max_ps(_mm256_max_ps(_mm256_and_ps(v[0], absmask), _mm256_and_ps(v[1], absmask)),
                                 _mm256_max_ps(_mm256_and_ps(v[2], absmask), _mm256_and_ps(v[3], absmask)));
        m = _mm256_max_ps(m, _mm256_permute2f128_ps(m, m, 1));
        m = _mm256_max_ps(m, _mm256_shuffle_ps(m, m, 0x4E));
        m = _mm256_max_ps(m, _mm256_shuffle_ps(m, m, 0xB1));
        const float amax = _mm_cvtss_f32(_mm256_castps256_ps128(m));
        if (amax >= 1e-30f) {
            const __m256 idv = _mm256_set1_ps(127.0f / amax);
            __m256i q[4];
            for (int i = 0; i < 4; ++i) {
                const __m256 t = _mm256_mul_ps(v[i], idv);
                __m256 r = _mm256_floor_ps(_mm256_add_ps(_mm256_and_ps(t, absmask), half));
                r = _mm256_or_ps(r, _mm256_and_ps(t, signmask));
                r = _mm256_min_ps(_mm256_max_ps(r, nlim), lim);
                q[i] = _mm256_cvttps_epi32(r);
            }
            const __m256i p = _mm256_packs_epi16(_mm256_packs_epi32(q[0], q[1]), _mm256_packs_epi32(q[2], q[3]));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(o[b].q), _mm256_permutevar8x32_epi32(p, order));
            o[b].d = amax / 127.0f;
            // THE ONE PLACE the vector tier forms s (same as the scalar tier): s = d * float(sum of the rounded integers)
            o[b].s = o[b].d * static_cast<float>(hsum_epi32(_mm256_add_epi32(_mm256_add_epi32(q[0], q[1]), _mm256_add_epi32(q[2], q[3]))));
        } else {  // an all-zero block (or one below 1e-30, flushed): no integers, scale 0
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(o[b].q), _mm256_setzero_si256());
            o[b].d = 0.0f;
            o[b].s = 0.0f;
        }
    }
}

// ---- Q4_K ------------------------------------------------------------------------------------------------------------
// Lane = 8 * (superblock mod 4) + 4 * half + g; vector k = superblock mod 4 holds the lanes (half, g) as [g0..g3 of half 0 | g0..g3 of half 1].
void q4k_rows(const std::uint8_t* w, std::size_t rb, std::int64_t k, const void* const* act, int nt, int r0, int r1,
              float* const* out) {
    const int nsb = static_cast<int>(k / 256);
    const __m256i m4 = _mm256_set1_epi8(15);
    // activation block 2g (resp. 2g+1) of lane (half, g): float offsets 20 g (+10), repeated for the two halves
    const __m256i idx_even = _mm256_setr_epi32(0, 20, 40, 60, 0, 20, 40, 60);
    const __m256i idx_odd = _mm256_setr_epi32(10, 30, 50, 70, 10, 30, 50, 70);
    for (int t0 = 0; t0 < nt; t0 += kMaxTokens) {
        const int nn = imin(kMaxTokens, nt - t0);
        for (int r = r0; r < r1; ++r) {
            __m256 acc[kMaxTokens][4];
            for (int t = 0; t < nn; ++t)
                for (int i = 0; i < 4; ++i) acc[t][i] = _mm256_setzero_ps();
            const std::uint8_t* row = w + static_cast<std::size_t>(r) * rb;
            for (int sb = 0; sb < nsb; ++sb) {
                const std::uint8_t* blk = row + static_cast<std::size_t>(sb) * 144;
                const float d = h2f(rd16(blk)), dmin = h2f(rd16(blk + 2));
                const std::uint8_t* s = blk + 4;
                int sc[8], mn[8];
                for (int j = 0; j < 4; ++j) {
                    sc[j] = s[j] & 63;
                    mn[j] = s[j + 4] & 63;
                }
                for (int j = 4; j < 8; ++j) {
                    sc[j] = (s[j + 4] & 15) | ((s[j - 4] >> 6) << 4);
                    mn[j] = (s[j + 4] >> 4) | ((s[j] >> 6) << 4);
                }
                float f_dsc0[8], f_dsc1[8], f_mm0[8], f_mm1[8];
                for (int hf = 0; hf < 2; ++hf)
                    for (int g = 0; g < 4; ++g) {
                        f_dsc0[4 * hf + g] = d * static_cast<float>(sc[2 * g]);
                        f_dsc1[4 * hf + g] = d * static_cast<float>(sc[2 * g + 1]);
                        f_mm0[4 * hf + g] = hf == 0 ? dmin * static_cast<float>(mn[2 * g]) : 0.0f;
                        f_mm1[4 * hf + g] = hf == 0 ? dmin * static_cast<float>(mn[2 * g + 1]) : 0.0f;
                    }
                const __m256 dsc0 = _mm256_loadu_ps(f_dsc0), dsc1 = _mm256_loadu_ps(f_dsc1);
                const __m256 mm0 = _mm256_loadu_ps(f_mm0), mm1 = _mm256_loadu_ps(f_mm1);
                __m256i wv[8];
                for (int g = 0; g < 4; ++g) {
                    const __m256i raw = load256(blk + 16 + 32 * g);
                    wv[2 * g] = _mm256_and_si256(raw, m4);
                    wv[2 * g + 1] = _mm256_and_si256(_mm256_srli_epi16(raw, 4), m4);
                }
                const int k_sbl = sb & 3;
                for (int t = 0; t < nn; ++t) {
                    const ActBlock* a = ab(act[t0 + t]) + 8 * sb;
                    __m256i v[8];
                    for (int j = 0; j < 8; ++j) v[j] = dot_u8s8(wv[j], load256(a[j].q));
                    const __m256 i0 = _mm256_cvtepi32_ps(half_sums4(v[0], v[2], v[4], v[6]));
                    const __m256 i1 = _mm256_cvtepi32_ps(half_sums4(v[1], v[3], v[5], v[7]));
                    const float* af = reinterpret_cast<const float*>(a);
                    const __m256 dax = _mm256_i32gather_ps(af, idx_even, 4), say0 = _mm256_i32gather_ps(af + 1, idx_even, 4);
                    const __m256 day = _mm256_i32gather_ps(af, idx_odd, 4), say1 = _mm256_i32gather_ps(af + 1, idx_odd, 4);
                    __m256 v_acc = acc[t][k_sbl];
                    v_acc = _mm256_fmadd_ps(i0, _mm256_mul_ps(dsc0, dax), v_acc);
                    v_acc = _mm256_fnmadd_ps(mm0, say0, v_acc);
                    v_acc = _mm256_fmadd_ps(i1, _mm256_mul_ps(dsc1, day), v_acc);
                    v_acc = _mm256_fnmadd_ps(mm1, say1, v_acc);
                    acc[t][k_sbl] = v_acc;
                }
            }
            for (int t = 0; t < nn; ++t) out[t0 + t][r] = butterfly_x4(acc[t][0], acc[t][1], acc[t][2], acc[t][3]);
        }
    }
}

// ---- Q6_K ------------------------------------------------------------------------------------------------------------
// Lane = 16 * (superblock mod 2) + 8 * n + u; vector k = 2 * (superblock mod 2) + n holds u = 0..7.  The dot vector of a 32-run has the
// exact 4-quant dot of lane u in its int32 lane u, which is what the lane needs.
void q6k_rows(const std::uint8_t* w, std::size_t rb, std::int64_t k, const void* const* act, int nt, int r0, int r1,
              float* const* out) {
    const int nsb = static_cast<int>(k / 256);
    const __m256i m4 = _mm256_set1_epi8(15), m3 = _mm256_set1_epi8(3), bias = _mm256_set1_epi8(32);
    for (int t0 = 0; t0 < nt; t0 += kMaxTokens) {
        const int nn = imin(kMaxTokens, nt - t0);
        for (int r = r0; r < r1; ++r) {
            __m256 acc[kMaxTokens][4];
            for (int t = 0; t < nn; ++t)
                for (int i = 0; i < 4; ++i) acc[t][i] = _mm256_setzero_ps();
            const std::uint8_t* row = w + static_cast<std::size_t>(r) * rb;
            for (int sb = 0; sb < nsb; ++sb) {
                const std::uint8_t* blk = row + static_cast<std::size_t>(sb) * 210;
                const float d = h2f(rd16(blk + 208));
                __m256i qv[8], aq[8], scv[8];
                for (int n = 0; n < 2; ++n) {
                    const __m256i ql0 = load256(blk + 64 * n), ql1 = load256(blk + 64 * n + 32), qh = load256(blk + 128 + 32 * n);
                    const __m256i w0 = _mm256_or_si256(_mm256_and_si256(ql0, m4), _mm256_slli_epi16(_mm256_and_si256(qh, m3), 4));
                    const __m256i w1 = _mm256_or_si256(
                        _mm256_and_si256(ql1, m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 2), m3), 4));
                    const __m256i w2 = _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16(ql0, 4), m4),
                        _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 4), m3), 4));
                    const __m256i w3 = _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16(ql1, 4), m4),
                        _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 6), m3), 4));
                    qv[4 * n] = _mm256_sub_epi8(w0, bias);
                    qv[4 * n + 1] = _mm256_sub_epi8(w1, bias);
                    qv[4 * n + 2] = _mm256_sub_epi8(w2, bias);
                    qv[4 * n + 3] = _mm256_sub_epi8(w3, bias);
                }
                for (int b = 0; b < 8; ++b) {
                    aq[b] = _mm256_abs_epi8(qv[b]);
                    // the scale of run b for lane u: byte 192 + 2b + (u >> 2): the same value for u 0..3, the next one for u 4..7
                    const int s_lo = static_cast<std::int8_t>(blk[192 + 2 * b]), s_hi = static_cast<std::int8_t>(blk[192 + 2 * b + 1]);
                    scv[b] = _mm256_setr_epi32(s_lo, s_lo, s_lo, s_lo, s_hi, s_hi, s_hi, s_hi);
                }
                const int h = sb & 1;
                for (int t = 0; t < nn; ++t) {
                    const ActBlock* a = ab(act[t0 + t]) + 8 * sb;
                    for (int n = 0; n < 2; ++n) {
                        __m256 v_acc = acc[t][2 * h + n];
                        for (int p = 0; p < 4; ++p) {
                            const int b = 4 * n + p;
                            const __m256i sg = _mm256_sign_epi8(load256(a[b].q), qv[b]);
                            const __m256i scaled = _mm256_mullo_epi32(dot_u8s8(aq[b], sg), scv[b]);
                            volatile float dd = d * a[b].d;   // plain multiply
                            v_acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(scaled), _mm256_set1_ps(dd), v_acc);
                        }
                        acc[t][2 * h + n] = v_acc;
                    }
                }
            }
            for (int t = 0; t < nn; ++t) out[t0 + t][r] = butterfly_x4(acc[t][0], acc[t][1], acc[t][2], acc[t][3]);
        }
    }
}

// ---- Q8_0 ------------------------------------------------------------------------------------------------------------
// Lane = 2 * (block mod 16) + part.  Eight blocks at a time (8 g .. 8 g + 7): the lanes of block bl (0..7 of the group) are 2 bl, 2 bl + 1 of
// the vectors k = 2 * (g mod 2) and 2 * (g mod 2) + 1 (four blocks, two parts each, per vector).
void q8_0_rows(const std::uint8_t* w, std::size_t rb, std::int64_t k, const void* const* act, int nt, int r0, int r1,
               float* const* out) {
    const int nb = static_cast<int>(k / 32), ngrp = nb / 8;
    const __m256i idx34 = _mm256_setr_epi32(0, 34, 68, 102, 136, 170, 204, 238);
    for (int t0 = 0; t0 < nt; t0 += kMaxTokens) {
        const int nn = imin(kMaxTokens, nt - t0);
        for (int r = r0; r < r1; ++r) {
            __m256 acc[kMaxTokens][4];
            for (int t = 0; t < nn; ++t)
                for (int i = 0; i < 4; ++i) acc[t][i] = _mm256_setzero_ps();
            const std::uint8_t* row = w + static_cast<std::size_t>(r) * rb;
            for (int g = 0; g < ngrp; ++g) {
                const std::uint8_t* blk0 = row + static_cast<std::size_t>(g) * 8 * 34;
                __m256i wv[8], aw[8];
                for (int j = 0; j < 8; ++j) {
                    wv[j] = load256(blk0 + 34 * j + 2);
                    aw[j] = _mm256_abs_epi8(wv[j]);
                }
                const __m256i halves = _mm256_and_si256(_mm256_i32gather_epi32(reinterpret_cast<const int*>(blk0), idx34, 1),
                                                        _mm256_set1_epi32(0xFFFF));
                const __m256i packed = _mm256_permute4x64_epi64(_mm256_packus_epi32(halves, halves), 0x08);
                const __m256 dw = _mm256_cvtph_ps(_mm256_castsi256_si128(packed));
                const int kk = 2 * (g & 1);
                for (int t = 0; t < nn; ++t) {
                    const ActBlock* a = ab(act[t0 + t]) + 8 * g;
                    __m256i v[8];
                    for (int j = 0; j < 8; ++j) v[j] = dot_u8s8(aw[j], _mm256_sign_epi8(load256(a[j].q), wv[j]));
                    // per block j: part 0 = sum of the low 4 int32 lanes, part 1 = the high 4
                    const __m256i hh0 = half_sums4(v[0], v[1], v[2], v[3]), hh1 = half_sums4(v[4], v[5], v[6], v[7]);
                    const __m256i p0 = _mm256_permute2x128_si256(hh0, hh1, 0x20);   // part 0 of blocks 0..7
                    const __m256i p1 = _mm256_permute2x128_si256(hh0, hh1, 0x31);   // part 1 of blocks 0..7
                    const __m256i lo = _mm256_unpacklo_epi32(p0, p1), hi = _mm256_unpackhi_epi32(p0, p1);
                    const __m256 s_k0 = _mm256_cvtepi32_ps(_mm256_permute2x128_si256(lo, hi, 0x20));   // blocks 0..3, parts interleaved
                    const __m256 s_k1 = _mm256_cvtepi32_ps(_mm256_permute2x128_si256(lo, hi, 0x31));   // blocks 4..7
                    const __m256 prod = _mm256_mul_ps(dw, _mm256_i32gather_ps(reinterpret_cast<const float*>(a),
                                                                              _mm256_setr_epi32(0, 10, 20, 30, 40, 50, 60, 70), 4));
                    const __m256 plo = _mm256_unpacklo_ps(prod, prod), phi = _mm256_unpackhi_ps(prod, prod);
                    const __m256 d_k0 = _mm256_permute2f128_ps(plo, phi, 0x20), d_k1 = _mm256_permute2f128_ps(plo, phi, 0x31);
                    acc[t][kk] = _mm256_fmadd_ps(s_k0, d_k0, acc[t][kk]);
                    acc[t][kk + 1] = _mm256_fmadd_ps(s_k1, d_k1, acc[t][kk + 1]);
                }
            }
            for (int t = 0; t < nn; ++t) {
                float lane[32];
                for (int i = 0; i < 4; ++i) _mm256_storeu_ps(lane + 8 * i, acc[t][i]);
                for (int b = ngrp * 8; b < nb; ++b) {   // fewer than 8 blocks left: the same terms, one at a time
                    const std::uint8_t* blk = row + static_cast<std::size_t>(b) * 34;
                    const __m256i wq = load256(blk + 2);
                    const ActBlock& a = ab(act[t0 + t])[b];
                    const __m256i dv = dot_u8s8(_mm256_abs_epi8(wq), _mm256_sign_epi8(load256(a.q), wq));
                    const __m128i lo4 = _mm256_castsi256_si128(dv), hi4 = _mm256_extracti128_si256(dv, 1);
                    const int sums[2] = {_mm_cvtsi128_si32(_mm_hadd_epi32(_mm_hadd_epi32(lo4, lo4), lo4)),
                                         _mm_cvtsi128_si32(_mm_hadd_epi32(_mm_hadd_epi32(hi4, hi4), hi4))};
                    volatile float dd = h2f(rd16(blk)) * a.d;
                    for (int part = 0; part < 2; ++part) {
                        float& l = lane[2 * (b & 15) + part];
                        l = _mm_cvtss_f32(_mm_fmadd_ss(_mm_set_ss(static_cast<float>(sums[part])), _mm_set_ss(dd), _mm_set_ss(l)));
                    }
                }
                out[t0 + t][r] = butterfly_x4(_mm256_loadu_ps(lane), _mm256_loadu_ps(lane + 8), _mm256_loadu_ps(lane + 16),
                                              _mm256_loadu_ps(lane + 24));
            }
        }
    }
}

// ---- shared helpers for PR #11407 cleanroom AVX2 / AVX-512 VNNI kernels ---------------------------------------------
inline std::uint32_t rd32(const std::uint8_t* p) { std::uint32_t v; std::memcpy(&v, p, 4); return v; }
inline std::uint64_t rd64(const std::uint8_t* p) { std::uint64_t v; std::memcpy(&v, p, 8); return v; }

inline float e8m0_half(std::uint8_t e) {
    const std::uint32_t bits = e < 2u ? (0x00200000u << e) : (static_cast<std::uint32_t>(e - 1u) << 23);
    float out;
    std::memcpy(&out, &bits, 4);
    return out;
}

struct Ue4m3HalfTable {
    float v[128];
    constexpr Ue4m3HalfTable() : v{} {
        for (int raw = 0; raw < 128; ++raw) {
            const int e = (raw >> 3) & 15, m = raw & 7;
            if (e == 0) {
                v[raw] = static_cast<float>(m) * (1.0f / 1024.0f);
            } else if (e == 15 && m == 7) {
                v[raw] = 0.0f;
            } else {
                float p = 1.0f;
                int exp = e - 8;
                while (exp > 0) { p *= 2.0f; --exp; }
                while (exp < 0) { p *= 0.5f; ++exp; }
                v[raw] = (1.0f + static_cast<float>(m) * 0.125f) * p;
            }
        }
    }
};
alignas(64) constexpr Ue4m3HalfTable kUe4m3Half{};

// Compile-time even-parity 7-bit -> 8-bit sign masks + 64-bit {0x00, 0xFF} negation byte masks (zero static init).
struct EvenSignTable {
    std::uint8_t mask[128];
    std::uint64_t neg64[128];
    constexpr EvenSignTable() : mask{}, neg64{} {
        for (int i = 0; i < 128; ++i) {
            int par = 0;
            for (int k = 0; k < 7; ++k) par ^= (i >> k) & 1;
            const std::uint8_t s = static_cast<std::uint8_t>(i | (par << 7));
            mask[i] = s;
            std::uint64_t m64 = 0;
            for (int k = 0; k < 8; ++k) {
                if ((s >> k) & 1u) m64 |= (0xFFULL << (8 * k));
            }
            neg64[i] = m64;
        }
    }
};
alignas(64) constexpr EvenSignTable kEvenSigns{};

alignas(16) constexpr std::uint8_t kAbsIq4nl16[16] = {
    127, 104, 83, 65, 49, 35, 22, 10, 1, 13, 25, 38, 53, 69, 89, 113
};
alignas(16) constexpr std::int8_t kSignedIq4nl16[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};
alignas(16) constexpr std::uint8_t kFp4Plus12_16[16] = {
    12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0
};

/// Exact 4x4 in-lane int32 horizontal sum of four 256-bit dot vectors using 1-uop unpacks + adds (no microcoded vphaddd).
/// Returns [sum(a.lo), sum(b.lo), sum(c.lo), sum(d.lo) | sum(a.hi), sum(b.hi), sum(c.hi), sum(d.hi)].
inline __m256i sum4x4_256(__m256i a, __m256i b, __m256i c, __m256i d) {
    const __m256i t0 = _mm256_unpacklo_epi32(a, b);
    const __m256i t1 = _mm256_unpackhi_epi32(a, b);
    const __m256i t2 = _mm256_unpacklo_epi32(c, d);
    const __m256i t3 = _mm256_unpackhi_epi32(c, d);
    const __m256i s01 = _mm256_add_epi32(t0, t1);
    const __m256i s23 = _mm256_add_epi32(t2, t3);
    return _mm256_add_epi32(_mm256_unpacklo_epi64(s01, s23), _mm256_unpackhi_epi64(s01, s23));
}

inline void sum8_256_split2(const __m256i d[8], __m256i& isum0, __m256i& isum1) {
    const __m256i h0 = sum4x4_256(d[0], d[1], d[2], d[3]);
    const __m256i h1 = sum4x4_256(d[4], d[5], d[6], d[7]);
    isum0 = _mm256_permute2x128_si256(h0, h1, 0x20);
    isum1 = _mm256_permute2x128_si256(h0, h1, 0x31);
}

inline __m256i sum8_256_merge8(const __m256i d[8]) {
    const __m256i h0 = sum4x4_256(d[0], d[1], d[2], d[3]);
    const __m256i h1 = sum4x4_256(d[4], d[5], d[6], d[7]);
    const __m128i s0 = _mm_add_epi32(_mm256_castsi256_si128(h0), _mm256_extracti128_si256(h0, 1));
    const __m128i s1 = _mm_add_epi32(_mm256_castsi256_si128(h1), _mm256_extracti128_si256(h1, 1));
    return _mm256_inserti128_si256(_mm256_castsi128_si256(s0), s1, 1);
}

inline int hsum4_128(__m128i v) {
    const __m128i t = _mm_add_epi32(v, _mm_shuffle_epi32(v, 0x4E));
    return _mm_cvtsi128_si32(_mm_add_epi32(t, _mm_shuffle_epi32(t, 0xB1)));
}

inline __m256i sign_mask32_avx2(std::uint32_t sn32) {
    const __m256i shuf = _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
        2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
    const __m256i bits = _mm256_set1_epi64x(static_cast<long long>(0x8040201008040201ULL));
    const __m256i b = _mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int>(sn32)), shuf);
    return _mm256_cmpeq_epi8(_mm256_and_si256(b, bits), bits);
}

#if OWN_VNNI
/// 512-bit 4x4 in-lane int32 horizontal sum across four ZMM dot vectors (all 16 128-bit chunks in 9 single-uop ops).
inline __m512i sum4x4_512(__m512i a, __m512i b, __m512i c, __m512i d) {
    const __m512i t0 = _mm512_unpacklo_epi32(a, b);
    const __m512i t1 = _mm512_unpackhi_epi32(a, b);
    const __m512i t2 = _mm512_unpacklo_epi32(c, d);
    const __m512i t3 = _mm512_unpackhi_epi32(c, d);
    const __m512i s01 = _mm512_add_epi32(t0, t1);
    const __m512i s23 = _mm512_add_epi32(t2, t3);
    return _mm512_add_epi32(_mm512_unpacklo_epi64(s01, s23), _mm512_unpackhi_epi64(s01, s23));
}

inline void sum4_512_split2(__m512i d0, __m512i d1, __m512i d2, __m512i d3, __m256i& isum0, __m256i& isum1) {
    const __m512i r = sum4x4_512(d0, d1, d2, d3);
    const __m256i lo = _mm512_castsi512_si256(r);
    const __m256i hi = _mm512_extracti64x4_epi64(r, 1);
    const __m256i u0 = _mm256_unpacklo_epi32(lo, hi);
    const __m256i u1 = _mm256_unpackhi_epi32(lo, hi);
    isum0 = _mm256_permute2x128_si256(u0, u1, 0x20);
    isum1 = _mm256_permute2x128_si256(u0, u1, 0x31);
}

inline __m256i sum4_512_merge8(__m512i d0, __m512i d1, __m512i d2, __m512i d3) {
    const __m512i r = sum4x4_512(d0, d1, d2, d3);
    const __m256i lo = _mm512_castsi512_si256(r);
    const __m256i hi = _mm512_extracti64x4_epi64(r, 1);
    const __m128i se = _mm_add_epi32(_mm256_castsi256_si128(lo), _mm256_extracti128_si256(lo, 1));
    const __m128i so = _mm_add_epi32(_mm256_castsi256_si128(hi), _mm256_extracti128_si256(hi, 1));
    return _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_unpacklo_epi32(se, so)), _mm_unpackhi_epi32(se, so), 1);
}
#endif

// Contiguous stack cache for ActBlock q[32] and d (plus optional s) across all rows in a token chunk.
// Covers K <= 4096 (128 ActBlocks, 32 KB q + 4 KB d on stack); larger K falls back cleanly to direct ActBlock loads.
constexpr int kActCacheBlocks = 128;

struct ActPack {
    alignas(64) std::int8_t q[kMaxTokens][kActCacheBlocks * 32];
    alignas(32) float d[kMaxTokens][kActCacheBlocks];
    bool cached = false;

    void fill(const void* const* act, int t0, int nn, int n32) {
        cached = (n32 <= kActCacheBlocks);
        if (!cached) return;
        for (int t = 0; t < nn; ++t) {
            const ActBlock* a = ab(act[t0 + t]);
            for (int b = 0; b < n32; ++b) {
                d[t][b] = a[b].d;
                _mm256_store_si256(reinterpret_cast<__m256i*>(q[t] + 32 * b), load256(a[b].q));
            }
        }
    }

    inline __m256 load_d8(const void* const* act, int t0, int t, int b0) const {
        if (cached) return _mm256_load_ps(&d[t][b0]);
        const ActBlock* a = ab(act[t0 + t]) + b0;
        return _mm256_setr_ps(a[0].d, a[1].d, a[2].d, a[3].d, a[4].d, a[5].d, a[6].d, a[7].d);
    }

    inline __m256i load_q32(const void* const* act, int t0, int t, int b) const {
        if (cached) return _mm256_load_si256(reinterpret_cast<const __m256i*>(q[t] + 32 * b));
        return load256(ab(act[t0 + t])[b].q);
    }

#if OWN_VNNI
    inline __m512i load_q64(const void* const* act, int t0, int t, int b0) const {
        if (cached) return _mm512_load_si512(reinterpret_cast<const void*>(q[t] + 32 * b0));
        const ActBlock* a = ab(act[t0 + t]) + b0;
        return _mm512_inserti64x4(_mm512_castsi256_si512(load256(a[0].q)), load256(a[1].q), 1);
    }
#endif
};

#if OWN_VNNI
OWN_INLINE __m512i iq2s_step64_vnni(const std::uint64_t* grid, const std::uint8_t* qs, const std::uint8_t* signs,
                                    const std::uint8_t* qh, int p, __m512i xv, __m512i zero512) {
    const std::uint8_t* qp = qs + 8 * p;
    const std::uint32_t h0 = qh[2 * p], h1 = qh[2 * p + 1];
    const __m512i gv = _mm512_set_epi64(
        static_cast<long long>(grid[qp[7] | ((h1 << 2) & 0x300u)]),
        static_cast<long long>(grid[qp[6] | ((h1 << 4) & 0x300u)]),
        static_cast<long long>(grid[qp[5] | ((h1 << 6) & 0x300u)]),
        static_cast<long long>(grid[qp[4] | ((h1 << 8) & 0x300u)]),
        static_cast<long long>(grid[qp[3] | ((h0 << 2) & 0x300u)]),
        static_cast<long long>(grid[qp[2] | ((h0 << 4) & 0x300u)]),
        static_cast<long long>(grid[qp[1] | ((h0 << 6) & 0x300u)]),
        static_cast<long long>(grid[qp[0] | ((h0 << 8) & 0x300u)]));
    const __mmask64 sm = _cvtu64_mask64(rd64(signs + 8 * p));
    return _mm512_dpbusd_epi32(zero512, gv, _mm512_mask_sub_epi8(xv, sm, zero512, xv));
}
#endif

// ---- IQ2_S (type 22): 256 vals, 82 B; lane = 8*(sb&3) + ib -----------------------------------------------------------
void iq2_s_rows(const std::uint8_t* w, std::size_t rb, std::int64_t k, const void* const* act, int nt, int r0, int r1,
                float* const* out) {
    const int nsb = static_cast<int>(k / 256);
    const int n32 = nsb * 8;
    const std::uint64_t* const grid = tables::iq2s_grid();
    const __m128i m4_128 = _mm_set1_epi8(0x0F);
    const __m256 half = _mm256_set1_ps(0.5f), quarter = _mm256_set1_ps(0.25f);
#if OWN_VNNI
    const __m512i zero512 = _mm512_setzero_si512();
#endif
    ActPack ap;
    for (int t0 = 0; t0 < nt; t0 += kMaxTokens) {
        const int nn = imin(kMaxTokens, nt - t0);
        ap.fill(act, t0, nn, n32);
        int r = r0;
#if OWN_VNNI
        if (nn == 1) {
            for (; r + 4 <= r1; r += 4) {
                const std::uint8_t* rp[4] = {
                    w + static_cast<std::size_t>(r + 0) * rb, w + static_cast<std::size_t>(r + 1) * rb,
                    w + static_cast<std::size_t>(r + 2) * rb, w + static_cast<std::size_t>(r + 3) * rb,
                };
                __m256 acc[4][4];
                for (int q = 0; q < 4; ++q)
                    for (int i = 0; i < 4; ++i) acc[q][i] = _mm256_setzero_ps();
                for (int sb = 0; sb < nsb; ++sb) {
                    const __m512i xv0 = ap.load_q64(act, t0, 0, 8 * sb + 0);
                    const __m512i xv1 = ap.load_q64(act, t0, 0, 8 * sb + 2);
                    const __m512i xv2 = ap.load_q64(act, t0, 0, 8 * sb + 4);
                    const __m512i xv3 = ap.load_q64(act, t0, 0, 8 * sb + 6);
                    const __m256 ad = ap.load_d8(act, t0, 0, 8 * sb);
                    const int sbl = sb & 3;
                    for (int q = 0; q < 4; ++q) {
                        const std::uint8_t* blk = rp[q] + static_cast<std::size_t>(sb) * 82;
                        if (r + 4 + q < r1) {
                            _mm_prefetch(reinterpret_cast<const char*>(w + static_cast<std::size_t>(r + 4 + q) * rb +
                                                                       static_cast<std::size_t>(sb) * 82),
                                         _MM_HINT_T0);
                        }
                        const float d = h2f(rd16(blk));
                        const __m128i sb8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(blk + 74));
                        const __m256 dv = _mm256_set1_ps(d);
                        const __m256 sc0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_and_si128(sb8, m4_128)));
                        const __m256 sc1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(sb8, 4), m4_128)));
                        const __m256 db0 = _mm256_mul_ps(_mm256_mul_ps(dv, _mm256_add_ps(half, sc0)), quarter);
                        const __m256 db1 = _mm256_mul_ps(_mm256_mul_ps(dv, _mm256_add_ps(half, sc1)), quarter);
                        const std::uint8_t *qs = blk + 2, *signs = blk + 34, *qh = blk + 66;
                        const __m512i d0 = iq2s_step64_vnni(grid, qs, signs, qh, 0, xv0, zero512);
                        const __m512i d1 = iq2s_step64_vnni(grid, qs, signs, qh, 1, xv1, zero512);
                        const __m512i d2 = iq2s_step64_vnni(grid, qs, signs, qh, 2, xv2, zero512);
                        const __m512i d3 = iq2s_step64_vnni(grid, qs, signs, qh, 3, xv3, zero512);
                        __m256i isum0, isum1;
                        sum4_512_split2(d0, d1, d2, d3, isum0, isum1);
                        __m256 v = acc[q][sbl];
                        v = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum0), _mm256_mul_ps(db0, ad), v);
                        v = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum1), _mm256_mul_ps(db1, ad), v);
                        acc[q][sbl] = v;
                    }
                }
                for (int q = 0; q < 4; ++q) out[t0][r + q] = butterfly_x4(acc[q][0], acc[q][1], acc[q][2], acc[q][3]);
            }
        }
#endif
        for (; r < r1; ++r) {
            __m256 acc[kMaxTokens][4];
            for (int t = 0; t < nn; ++t)
                for (int i = 0; i < 4; ++i) acc[t][i] = _mm256_setzero_ps();
            const std::uint8_t* row = w + static_cast<std::size_t>(r) * rb;
            for (int sb = 0; sb < nsb; ++sb) {
                const std::uint8_t* blk = row + static_cast<std::size_t>(sb) * 82;
                if (sb + 2 < nsb) _mm_prefetch(reinterpret_cast<const char*>(blk + 2 * 82), _MM_HINT_T0);
                const float d = h2f(rd16(blk));
                const __m128i sb8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(blk + 74));
                const __m256 dv = _mm256_set1_ps(d);
                const __m256 sc0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_and_si128(sb8, m4_128)));
                const __m256 sc1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(sb8, 4), m4_128)));
                const __m256 db0 = _mm256_mul_ps(_mm256_mul_ps(dv, _mm256_add_ps(half, sc0)), quarter);
                const __m256 db1 = _mm256_mul_ps(_mm256_mul_ps(dv, _mm256_add_ps(half, sc1)), quarter);
                const std::uint8_t* qs = blk + 2;
                const std::uint8_t* signs = blk + 34;
                const std::uint8_t* qh = blk + 66;
                const int sbl = sb & 3;
#if OWN_VNNI
                __m512i gv[4];
                __mmask64 sm[4];
                for (int p = 0; p < 4; ++p) {
                    const std::uint8_t* qp = qs + 8 * p;
                    const std::uint32_t h0 = qh[2 * p], h1 = qh[2 * p + 1];
                    gv[p] = _mm512_set_epi64(
                        static_cast<long long>(grid[qp[7] | ((h1 << 2) & 0x300u)]),
                        static_cast<long long>(grid[qp[6] | ((h1 << 4) & 0x300u)]),
                        static_cast<long long>(grid[qp[5] | ((h1 << 6) & 0x300u)]),
                        static_cast<long long>(grid[qp[4] | ((h1 << 8) & 0x300u)]),
                        static_cast<long long>(grid[qp[3] | ((h0 << 2) & 0x300u)]),
                        static_cast<long long>(grid[qp[2] | ((h0 << 4) & 0x300u)]),
                        static_cast<long long>(grid[qp[1] | ((h0 << 6) & 0x300u)]),
                        static_cast<long long>(grid[qp[0] | ((h0 << 8) & 0x300u)]));
                    sm[p] = _cvtu64_mask64(rd64(signs + 8 * p));
                }
                for (int t = 0; t < nn; ++t) {
                    __m512i dp[4];
                    for (int p = 0; p < 4; ++p) {
                        const __m512i xv = ap.load_q64(act, t0, t, 8 * sb + 2 * p);
                        dp[p] = _mm512_dpbusd_epi32(zero512, gv[p], _mm512_mask_sub_epi8(xv, sm[p], zero512, xv));
                    }
                    __m256i isum0, isum1;
                    sum4_512_split2(dp[0], dp[1], dp[2], dp[3], isum0, isum1);
                    const __m256 ad = ap.load_d8(act, t0, t, 8 * sb);
                    __m256 v = acc[t][sbl];
                    v = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum0), _mm256_mul_ps(db0, ad), v);
                    v = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum1), _mm256_mul_ps(db1, ad), v);
                    acc[t][sbl] = v;
                }
#else
                __m256i gv[8], neg[8];
                for (int ib = 0; ib < 8; ++ib) {
                    const std::uint8_t* qp = qs + 4 * ib;
                    const std::uint32_t h = qh[ib];
                    gv[ib] = _mm256_set_epi64x(
                        static_cast<long long>(grid[qp[3] | ((h << 2) & 0x300u)]),
                        static_cast<long long>(grid[qp[2] | ((h << 4) & 0x300u)]),
                        static_cast<long long>(grid[qp[1] | ((h << 6) & 0x300u)]),
                        static_cast<long long>(grid[qp[0] | ((h << 8) & 0x300u)]));
                    neg[ib] = sign_mask32_avx2(rd32(signs + 4 * ib));
                }
                for (int t = 0; t < nn; ++t) {
                    __m256i dp[8];
                    for (int ib = 0; ib < 8; ++ib) {
                        const __m256i xv = ap.load_q32(act, t0, t, 8 * sb + ib);
                        const __m256i xs = _mm256_sub_epi8(_mm256_xor_si256(xv, neg[ib]), neg[ib]);
                        dp[ib] = dot_u8s8(gv[ib], xs);
                    }
                    __m256i isum0, isum1;
                    sum8_256_split2(dp, isum0, isum1);
                    const __m256 ad = ap.load_d8(act, t0, t, 8 * sb);
                    __m256 v = acc[t][sbl];
                    v = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum0), _mm256_mul_ps(db0, ad), v);
                    v = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum1), _mm256_mul_ps(db1, ad), v);
                    acc[t][sbl] = v;
                }
#endif
            }
            for (int t = 0; t < nn; ++t) out[t0 + t][r] = butterfly_x4(acc[t][0], acc[t][1], acc[t][2], acc[t][3]);
        }
    }
}

// ---- IQ3_S (type 21): 256 vals, 110 B; lane = 8*(sb&3) + ib ----------------------------------------------------------
OWN_INLINE long long iq3s_pair64(const std::uint32_t* grid, const std::uint8_t* q, std::uint32_t h, int k) {
    const std::uint64_t lo = grid[q[k] | ((h << (8 - k)) & 0x100u)];
    const std::uint64_t hi = grid[q[k + 1] | ((h << (7 - k)) & 0x100u)];
    return static_cast<long long>(lo | (hi << 32));
}

#if OWN_VNNI
OWN_INLINE __m512i iq3s_step64_vnni(const std::uint32_t* grid, const std::uint8_t* qs, const std::uint8_t* qh,
                                    const std::uint8_t* signs, int p, __m512i xv, __m512i zero512) {
    const std::uint8_t* qp = qs + 16 * p;
    const std::uint32_t h0 = qh[2 * p], h1 = qh[2 * p + 1];
    const __m512i gv = _mm512_set_epi64(
        iq3s_pair64(grid, qp + 8, h1, 6), iq3s_pair64(grid, qp + 8, h1, 4),
        iq3s_pair64(grid, qp + 8, h1, 2), iq3s_pair64(grid, qp + 8, h1, 0),
        iq3s_pair64(grid, qp,     h0, 6), iq3s_pair64(grid, qp,     h0, 4),
        iq3s_pair64(grid, qp,     h0, 2), iq3s_pair64(grid, qp,     h0, 0));
    const __mmask64 sm = _cvtu64_mask64(rd64(signs + 8 * p));
    return _mm512_dpbusd_epi32(zero512, gv, _mm512_mask_sub_epi8(xv, sm, zero512, xv));
}
#endif

void iq3_s_rows(const std::uint8_t* w, std::size_t rb, std::int64_t k, const void* const* act, int nt, int r0, int r1,
                float* const* out) {
    const int nsb = static_cast<int>(k / 256);
    const int n32 = nsb * 8;
    const std::uint32_t* const grid = tables::iq3s_grid();
    const __m128i m4_128 = _mm_set1_epi8(0x0F);
    const __m256i one32 = _mm256_set1_epi32(1);
#if OWN_VNNI
    const __m512i zero512 = _mm512_setzero_si512();
#endif
    ActPack ap;
    for (int t0 = 0; t0 < nt; t0 += kMaxTokens) {
        const int nn = imin(kMaxTokens, nt - t0);
        ap.fill(act, t0, nn, n32);
        int r = r0;
#if OWN_VNNI
        if (nn == 1) {
            for (; r + 4 <= r1; r += 4) {
                const std::uint8_t* rp[4] = {
                    w + static_cast<std::size_t>(r + 0) * rb, w + static_cast<std::size_t>(r + 1) * rb,
                    w + static_cast<std::size_t>(r + 2) * rb, w + static_cast<std::size_t>(r + 3) * rb,
                };
                __m256 acc[4][4];
                for (int q = 0; q < 4; ++q)
                    for (int i = 0; i < 4; ++i) acc[q][i] = _mm256_setzero_ps();
                for (int sb = 0; sb < nsb; ++sb) {
                    const __m512i xv0 = ap.load_q64(act, t0, 0, 8 * sb + 0);
                    const __m512i xv1 = ap.load_q64(act, t0, 0, 8 * sb + 2);
                    const __m512i xv2 = ap.load_q64(act, t0, 0, 8 * sb + 4);
                    const __m512i xv3 = ap.load_q64(act, t0, 0, 8 * sb + 6);
                    const __m256 ad = ap.load_d8(act, t0, 0, 8 * sb);
                    const int sbl = sb & 3;
                    for (int q = 0; q < 4; ++q) {
                        const std::uint8_t* blk = rp[q] + static_cast<std::size_t>(sb) * 110;
                        if (r + 4 + q < r1) {
                            _mm_prefetch(reinterpret_cast<const char*>(w + static_cast<std::size_t>(r + 4 + q) * rb +
                                                                       static_cast<std::size_t>(sb) * 110),
                                         _MM_HINT_T0);
                        }
                        const float d = h2f(rd16(blk));
                        const __m128i s4 = _mm_cvtsi32_si128(static_cast<int>(rd32(blk + 106)));
                        const __m128i s8 = _mm_and_si128(_mm_unpacklo_epi8(s4, _mm_srli_epi16(s4, 4)), m4_128);
                        const __m256i sc_odd = _mm256_or_si256(_mm256_slli_epi32(_mm256_cvtepu8_epi32(s8), 1), one32);
                        const __m256 db = _mm256_mul_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sc_odd));
                        const std::uint8_t *qs = blk + 2, *qh = blk + 66, *signs = blk + 74;
                        const __m256i isum = sum4_512_merge8(
                            iq3s_step64_vnni(grid, qs, qh, signs, 0, xv0, zero512),
                            iq3s_step64_vnni(grid, qs, qh, signs, 1, xv1, zero512),
                            iq3s_step64_vnni(grid, qs, qh, signs, 2, xv2, zero512),
                            iq3s_step64_vnni(grid, qs, qh, signs, 3, xv3, zero512));
                        acc[q][sbl] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum), _mm256_mul_ps(db, ad), acc[q][sbl]);
                    }
                }
                for (int q = 0; q < 4; ++q) out[t0][r + q] = butterfly_x4(acc[q][0], acc[q][1], acc[q][2], acc[q][3]);
            }
        }
#endif
        for (; r < r1; ++r) {
            __m256 acc[kMaxTokens][4];
            for (int t = 0; t < nn; ++t)
                for (int i = 0; i < 4; ++i) acc[t][i] = _mm256_setzero_ps();
            const std::uint8_t* row = w + static_cast<std::size_t>(r) * rb;
            for (int sb = 0; sb < nsb; ++sb) {
                const std::uint8_t* blk = row + static_cast<std::size_t>(sb) * 110;
                if (sb + 2 < nsb) _mm_prefetch(reinterpret_cast<const char*>(blk + 2 * 110), _MM_HINT_T0);
                const float d = h2f(rd16(blk));
                const __m128i s4 = _mm_cvtsi32_si128(static_cast<int>(rd32(blk + 106)));
                const __m128i s8 = _mm_and_si128(_mm_unpacklo_epi8(s4, _mm_srli_epi16(s4, 4)), m4_128);
                const __m256i sc_odd = _mm256_or_si256(_mm256_slli_epi32(_mm256_cvtepu8_epi32(s8), 1), one32);
                const __m256 db = _mm256_mul_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sc_odd));
                const std::uint8_t* qs = blk + 2;
                const std::uint8_t* qh = blk + 66;
                const std::uint8_t* signs = blk + 74;
                const int sbl = sb & 3;
#if OWN_VNNI
                __m512i gv[4];
                __mmask64 sm[4];
                for (int p = 0; p < 4; ++p) {
                    const std::uint8_t* qp = qs + 16 * p;
                    const std::uint32_t h0 = qh[2 * p], h1 = qh[2 * p + 1];
                    gv[p] = _mm512_set_epi64(
                        iq3s_pair64(grid, qp + 8, h1, 6), iq3s_pair64(grid, qp + 8, h1, 4),
                        iq3s_pair64(grid, qp + 8, h1, 2), iq3s_pair64(grid, qp + 8, h1, 0),
                        iq3s_pair64(grid, qp,     h0, 6), iq3s_pair64(grid, qp,     h0, 4),
                        iq3s_pair64(grid, qp,     h0, 2), iq3s_pair64(grid, qp,     h0, 0));
                    sm[p] = _cvtu64_mask64(rd64(signs + 8 * p));
                }
                for (int t = 0; t < nn; ++t) {
                    __m512i dp[4];
                    for (int p = 0; p < 4; ++p) {
                        const __m512i xv = ap.load_q64(act, t0, t, 8 * sb + 2 * p);
                        dp[p] = _mm512_dpbusd_epi32(zero512, gv[p], _mm512_mask_sub_epi8(xv, sm[p], zero512, xv));
                    }
                    const __m256i isum = sum4_512_merge8(dp[0], dp[1], dp[2], dp[3]);
                    acc[t][sbl] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum), _mm256_mul_ps(db, ap.load_d8(act, t0, t, 8 * sb)), acc[t][sbl]);
                }
#else
                __m256i gv[8], neg[8];
                for (int ib = 0; ib < 8; ++ib) {
                    const std::uint8_t* qp = qs + 8 * ib;
                    const std::uint32_t h = qh[ib];
                    gv[ib] = _mm256_set_epi64x(
                        iq3s_pair64(grid, qp, h, 6), iq3s_pair64(grid, qp, h, 4),
                        iq3s_pair64(grid, qp, h, 2), iq3s_pair64(grid, qp, h, 0));
                    neg[ib] = sign_mask32_avx2(rd32(signs + 4 * ib));
                }
                for (int t = 0; t < nn; ++t) {
                    __m256i dp[8];
                    for (int ib = 0; ib < 8; ++ib) {
                        const __m256i xv = ap.load_q32(act, t0, t, 8 * sb + ib);
                        const __m256i xs = _mm256_sub_epi8(_mm256_xor_si256(xv, neg[ib]), neg[ib]);
                        dp[ib] = dot_u8s8(gv[ib], xs);
                    }
                    const __m256i isum = sum8_256_merge8(dp);
                    acc[t][sbl] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum), _mm256_mul_ps(db, ap.load_d8(act, t0, t, 8 * sb)), acc[t][sbl]);
                }
#endif
            }
            for (int t = 0; t < nn; ++t) out[t0 + t][r] = butterfly_x4(acc[t][0], acc[t][1], acc[t][2], acc[t][3]);
        }
    }
}

// ---- IQ4_XS (type 23): 256 vals, 136 B; lane = 8*(sb&3) + ib ---------------------------------------------------------
void iq4_xs_rows(const std::uint8_t* w, std::size_t rb, std::int64_t k, const void* const* act, int nt, int r0, int r1,
                 float* const* out) {
    const int nsb = static_cast<int>(k / 256);
    const int n32 = nsb * 8;
    const __m256i sh_l = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
    const __m256i sh_h = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
    const __m256i m15_32 = _mm256_set1_epi32(15), m3_32 = _mm256_set1_epi32(3), c32_32 = _mm256_set1_epi32(32);
#if OWN_VNNI
    const __m512i zero512 = _mm512_setzero_si512();
    const __m512i m4_512 = _mm512_set1_epi8(0x0F);
    const __m512i bit3_512 = _mm512_set1_epi8(0x08);
    const __m512i abs_lut = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kAbsIq4nl16)));
#else
    const __m256i m4_256 = _mm256_set1_epi8(0x0F);
    const __m256i signed_lut = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kSignedIq4nl16)));
#endif
    ActPack ap;
    for (int t0 = 0; t0 < nt; t0 += kMaxTokens) {
        const int nn = imin(kMaxTokens, nt - t0);
        ap.fill(act, t0, nn, n32);
        int r = r0;
#if OWN_VNNI
        if (nn == 1) {
            for (; r + 4 <= r1; r += 4) {
                const std::uint8_t* rp[4] = {
                    w + static_cast<std::size_t>(r + 0) * rb, w + static_cast<std::size_t>(r + 1) * rb,
                    w + static_cast<std::size_t>(r + 2) * rb, w + static_cast<std::size_t>(r + 3) * rb,
                };
                __m256 acc[4][4];
                for (int q = 0; q < 4; ++q)
                    for (int i = 0; i < 4; ++i) acc[q][i] = _mm256_setzero_ps();
                for (int sb = 0; sb < nsb; ++sb) {
                    const __m512i xv0 = ap.load_q64(act, t0, 0, 8 * sb + 0);
                    const __m512i xv1 = ap.load_q64(act, t0, 0, 8 * sb + 2);
                    const __m512i xv2 = ap.load_q64(act, t0, 0, 8 * sb + 4);
                    const __m512i xv3 = ap.load_q64(act, t0, 0, 8 * sb + 6);
                    const __m256 ad = ap.load_d8(act, t0, 0, 8 * sb);
                    const int sbl = sb & 3;
                    for (int q = 0; q < 4; ++q) {
                        const std::uint8_t* blk = rp[q] + static_cast<std::size_t>(sb) * 136;
                        if (r + 4 + q < r1) {
                            _mm_prefetch(reinterpret_cast<const char*>(w + static_cast<std::size_t>(r + 4 + q) * rb +
                                                                       static_cast<std::size_t>(sb) * 136),
                                         _MM_HINT_T0);
                        }
                        const float d = h2f(rd16(blk));
                        const __m256i sl = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(rd32(blk + 4))), sh_l), m15_32);
                        const __m256i sh = _mm256_slli_epi32(_mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(rd16(blk + 2))), sh_h), m3_32), 4);
                        const __m256 dl = _mm256_mul_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_or_si256(sl, sh), c32_32)));
                        auto step64 = [&](int p, __m512i xv) -> __m512i {
                            const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 8 + 32 * p));
                            const __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 24 + 32 * p));
                            const __m256i n0 = _mm256_inserti128_si256(_mm256_castsi128_si256(b0), _mm_srli_epi16(b0, 4), 1);
                            const __m256i n1 = _mm256_inserti128_si256(_mm256_castsi128_si256(b1), _mm_srli_epi16(b1, 4), 1);
                            const __m512i nib = _mm512_and_si512(_mm512_inserti64x4(_mm512_castsi256_si512(n0), n1, 1), m4_512);
                            const __m512i ax = _mm512_shuffle_epi8(abs_lut, nib);
                            const __mmask64 neg = _mm512_testn_epi8_mask(nib, bit3_512);
                            return _mm512_dpbusd_epi32(zero512, ax, _mm512_mask_sub_epi8(xv, neg, zero512, xv));
                        };
                        const __m256i isum = sum4_512_merge8(step64(0, xv0), step64(1, xv1), step64(2, xv2), step64(3, xv3));
                        acc[q][sbl] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum), _mm256_mul_ps(dl, ad), acc[q][sbl]);
                    }
                }
                for (int q = 0; q < 4; ++q) out[t0][r + q] = butterfly_x4(acc[q][0], acc[q][1], acc[q][2], acc[q][3]);
            }
        }
#endif
        for (; r < r1; ++r) {
            __m256 acc[kMaxTokens][4];
            for (int t = 0; t < nn; ++t)
                for (int i = 0; i < 4; ++i) acc[t][i] = _mm256_setzero_ps();
            const std::uint8_t* row = w + static_cast<std::size_t>(r) * rb;
            for (int sb = 0; sb < nsb; ++sb) {
                const std::uint8_t* blk = row + static_cast<std::size_t>(sb) * 136;
                if (sb + 2 < nsb) _mm_prefetch(reinterpret_cast<const char*>(blk + 2 * 136), _MM_HINT_T0);
                const float d = h2f(rd16(blk));
                const __m256i sl = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(rd32(blk + 4))), sh_l), m15_32);
                const __m256i sh = _mm256_slli_epi32(_mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(rd16(blk + 2))), sh_h), m3_32), 4);
                const __m256 dl = _mm256_mul_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_or_si256(sl, sh), c32_32)));
                const int sbl = sb & 3;
#if OWN_VNNI
                __m512i ax[4];
                __mmask64 neg[4];
                for (int p = 0; p < 4; ++p) {
                    const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 8 + 32 * p));
                    const __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 24 + 32 * p));
                    const __m256i n0 = _mm256_inserti128_si256(_mm256_castsi128_si256(b0), _mm_srli_epi16(b0, 4), 1);
                    const __m256i n1 = _mm256_inserti128_si256(_mm256_castsi128_si256(b1), _mm_srli_epi16(b1, 4), 1);
                    const __m512i nib = _mm512_and_si512(_mm512_inserti64x4(_mm512_castsi256_si512(n0), n1, 1), m4_512);
                    ax[p] = _mm512_shuffle_epi8(abs_lut, nib);
                    neg[p] = _mm512_testn_epi8_mask(nib, bit3_512);
                }
                for (int t = 0; t < nn; ++t) {
                    __m512i dp[4];
                    for (int p = 0; p < 4; ++p) {
                        const __m512i xv = ap.load_q64(act, t0, t, 8 * sb + 2 * p);
                        dp[p] = _mm512_dpbusd_epi32(zero512, ax[p], _mm512_mask_sub_epi8(xv, neg[p], zero512, xv));
                    }
                    const __m256i isum = sum4_512_merge8(dp[0], dp[1], dp[2], dp[3]);
                    acc[t][sbl] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum), _mm256_mul_ps(dl, ap.load_d8(act, t0, t, 8 * sb)), acc[t][sbl]);
                }
#else
                __m256i kv[8], av[8];
                for (int p = 0; p < 4; ++p) {
                    const __m256i raw = load256(blk + 8 + 32 * p);
                    const __m256i lo = _mm256_shuffle_epi8(signed_lut, _mm256_and_si256(raw, m4_256));
                    const __m256i hi = _mm256_shuffle_epi8(signed_lut, _mm256_and_si256(_mm256_srli_epi16(raw, 4), m4_256));
                    kv[2 * p] = _mm256_permute2x128_si256(lo, hi, 0x20);
                    kv[2 * p + 1] = _mm256_permute2x128_si256(lo, hi, 0x31);
                    av[2 * p] = _mm256_abs_epi8(kv[2 * p]);
                    av[2 * p + 1] = _mm256_abs_epi8(kv[2 * p + 1]);
                }
                for (int t = 0; t < nn; ++t) {
                    __m256i dp[8];
                    for (int ib = 0; ib < 8; ++ib) {
                        const __m256i xv = ap.load_q32(act, t0, t, 8 * sb + ib);
                        dp[ib] = dot_u8s8(av[ib], _mm256_sign_epi8(xv, kv[ib]));
                    }
                    const __m256i isum = sum8_256_merge8(dp);
                    acc[t][sbl] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum), _mm256_mul_ps(dl, ap.load_d8(act, t0, t, 8 * sb)), acc[t][sbl]);
                }
#endif
            }
            for (int t = 0; t < nn; ++t) out[t0 + t][r] = butterfly_x4(acc[t][0], acc[t][1], acc[t][2], acc[t][3]);
        }
    }
}

// ---- Q5_K (type 13): 256 vals, 176 B; lane = 8*(sb&3) + j, ActBlock::s min term -------------------------------------
inline void unpack_q5k_scales_vec(const std::uint8_t* blk, __m256& dsc, __m256& mm) {
    const float d = h2f(rd16(blk)), dmin = h2f(rd16(blk + 2));
    const std::uint32_t u0 = rd32(blk + 4), u1 = rd32(blk + 8), u2 = rd32(blk + 12);
    const std::uint32_t sc_lo = u0 & 0x3f3f3f3fu, mn_lo = u1 & 0x3f3f3f3fu;
    const std::uint32_t sc_hi = (u2 & 0x0f0f0f0fu) | (((u0 >> 6) & 0x03030303u) << 4);
    const std::uint32_t mn_hi = ((u2 >> 4) & 0x0f0f0f0fu) | (((u1 >> 6) & 0x03030303u) << 4);
    const __m256i sci = _mm256_cvtepu8_epi32(_mm_set_epi32(0, 0, static_cast<int>(sc_hi), static_cast<int>(sc_lo)));
    const __m256i mni = _mm256_cvtepu8_epi32(_mm_set_epi32(0, 0, static_cast<int>(mn_hi), static_cast<int>(mn_lo)));
    dsc = _mm256_mul_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sci));
    mm = _mm256_mul_ps(_mm256_set1_ps(dmin), _mm256_cvtepi32_ps(mni));
}

void q5k_rows(const std::uint8_t* w, std::size_t rb, std::int64_t k, const void* const* act, int nt, int r0, int r1,
              float* const* out) {
    const int nsb = static_cast<int>(k / 256);
    const int n32 = nsb * 8;
#if OWN_VNNI
    const __m512i zero512 = _mm512_setzero_si512();
    const __m512i m4_512 = _mm512_set1_epi8(0x0F);
    const __m512i m16_512 = _mm512_set1_epi8(16);
    const __m512i hm512[4] = {
        _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi8(0x01)), _mm256_set1_epi8(0x02), 1),
        _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi8(0x04)), _mm256_set1_epi8(0x08), 1),
        _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi8(0x10)), _mm256_set1_epi8(0x20), 1),
        _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi8(0x40)), _mm256_set1_epi8(static_cast<char>(0x80)), 1),
    };
#else
    const __m256i m4_256 = _mm256_set1_epi8(0x0F);
    const __m256i m16_256 = _mm256_set1_epi8(16);
#endif
    ActPack ap;
    alignas(32) float act_s[kMaxTokens][kActCacheBlocks];
    for (int t0 = 0; t0 < nt; t0 += kMaxTokens) {
        const int nn = imin(kMaxTokens, nt - t0);
        ap.fill(act, t0, nn, n32);
        if (ap.cached) {
            for (int t = 0; t < nn; ++t) {
                const ActBlock* a = ab(act[t0 + t]);
                for (int b = 0; b < n32; ++b) act_s[t][b] = a[b].s;
            }
        }
        auto load_s8 = [&](int t, int b0) -> __m256 {
            if (ap.cached) return _mm256_load_ps(&act_s[t][b0]);
            const ActBlock* a = ab(act[t0 + t]) + b0;
            return _mm256_setr_ps(a[0].s, a[1].s, a[2].s, a[3].s, a[4].s, a[5].s, a[6].s, a[7].s);
        };
        int r = r0;
#if OWN_VNNI
        if (nn == 1) {
            for (; r + 4 <= r1; r += 4) {
                const std::uint8_t* rp[4] = {
                    w + static_cast<std::size_t>(r + 0) * rb, w + static_cast<std::size_t>(r + 1) * rb,
                    w + static_cast<std::size_t>(r + 2) * rb, w + static_cast<std::size_t>(r + 3) * rb,
                };
                __m256 acc[4][4];
                for (int q = 0; q < 4; ++q)
                    for (int i = 0; i < 4; ++i) acc[q][i] = _mm256_setzero_ps();
                for (int sb = 0; sb < nsb; ++sb) {
                    const __m512i xv0 = ap.load_q64(act, t0, 0, 8 * sb + 0);
                    const __m512i xv1 = ap.load_q64(act, t0, 0, 8 * sb + 2);
                    const __m512i xv2 = ap.load_q64(act, t0, 0, 8 * sb + 4);
                    const __m512i xv3 = ap.load_q64(act, t0, 0, 8 * sb + 6);
                    const __m256 ad = ap.load_d8(act, t0, 0, 8 * sb);
                    const __m256 as = load_s8(0, 8 * sb);
                    const int sbl = sb & 3;
                    for (int q = 0; q < 4; ++q) {
                        const std::uint8_t* blk = rp[q] + static_cast<std::size_t>(sb) * 176;
                        if (r + 4 + q < r1) {
                            _mm_prefetch(reinterpret_cast<const char*>(w + static_cast<std::size_t>(r + 4 + q) * rb +
                                                                       static_cast<std::size_t>(sb) * 176),
                                         _MM_HINT_T0);
                        }
                        __m256 dsc, mm;
                        unpack_q5k_scales_vec(blk, dsc, mm);
                        const __m512i qh512 = _mm512_broadcast_i64x4(load256(blk + 16));
                        auto step64 = [&](int g, __m512i xv) -> __m512i {
                            const __m256i raw = load256(blk + 48 + 32 * g);
                            const __m512i q_lo = _mm512_and_si512(
                                _mm512_inserti64x4(_mm512_castsi256_si512(raw), _mm256_srli_epi16(raw, 4), 1), m4_512);
                            const __mmask64 hb = _mm512_test_epi8_mask(qh512, hm512[g]);
                            const __m512i q5 = _mm512_mask_add_epi8(q_lo, hb, q_lo, m16_512);
                            return _mm512_dpbusd_epi32(zero512, q5, xv);
                        };
                        const __m256i isum = sum4_512_merge8(step64(0, xv0), step64(1, xv1), step64(2, xv2), step64(3, xv3));
                        __m256 v = acc[q][sbl];
                        v = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum), _mm256_mul_ps(dsc, ad), v);
                        v = _mm256_fnmadd_ps(mm, as, v);
                        acc[q][sbl] = v;
                    }
                }
                for (int q = 0; q < 4; ++q) out[t0][r + q] = butterfly_x4(acc[q][0], acc[q][1], acc[q][2], acc[q][3]);
            }
        }
#endif
        for (; r < r1; ++r) {
            __m256 acc[kMaxTokens][4];
            for (int t = 0; t < nn; ++t)
                for (int i = 0; i < 4; ++i) acc[t][i] = _mm256_setzero_ps();
            const std::uint8_t* row = w + static_cast<std::size_t>(r) * rb;
            for (int sb = 0; sb < nsb; ++sb) {
                const std::uint8_t* blk = row + static_cast<std::size_t>(sb) * 176;
                if (sb + 2 < nsb) _mm_prefetch(reinterpret_cast<const char*>(blk + 2 * 176), _MM_HINT_T0);
                __m256 dsc, mm;
                unpack_q5k_scales_vec(blk, dsc, mm);
                const int sbl = sb & 3;
#if OWN_VNNI
                const __m512i qh512 = _mm512_broadcast_i64x4(load256(blk + 16));
                __m512i q5v[4];
                for (int g = 0; g < 4; ++g) {
                    const __m256i raw = load256(blk + 48 + 32 * g);
                    const __m512i q_lo = _mm512_and_si512(
                        _mm512_inserti64x4(_mm512_castsi256_si512(raw), _mm256_srli_epi16(raw, 4), 1), m4_512);
                    const __mmask64 hb = _mm512_test_epi8_mask(qh512, hm512[g]);
                    q5v[g] = _mm512_mask_add_epi8(q_lo, hb, q_lo, m16_512);
                }
                for (int t = 0; t < nn; ++t) {
                    __m512i dp[4];
                    for (int g = 0; g < 4; ++g)
                        dp[g] = _mm512_dpbusd_epi32(zero512, q5v[g], ap.load_q64(act, t0, t, 8 * sb + 2 * g));
                    const __m256i isum = sum4_512_merge8(dp[0], dp[1], dp[2], dp[3]);
                    __m256 v = acc[t][sbl];
                    v = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum), _mm256_mul_ps(dsc, ap.load_d8(act, t0, t, 8 * sb)), v);
                    v = _mm256_fnmadd_ps(mm, load_s8(t, 8 * sb), v);
                    acc[t][sbl] = v;
                }
#else
                const __m256i qh = load256(blk + 16);
                __m256i q5v[8];
                for (int g = 0; g < 4; ++g) {
                    const __m256i raw = load256(blk + 48 + 32 * g);
                    const __m256i mv0 = _mm256_set1_epi8(static_cast<char>(1u << (2 * g)));
                    const __m256i mv1 = _mm256_set1_epi8(static_cast<char>(1u << (2 * g + 1)));
                    const __m256i hb0 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, mv0), mv0), m16_256);
                    const __m256i hb1 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, mv1), mv1), m16_256);
                    q5v[2 * g] = _mm256_or_si256(_mm256_and_si256(raw, m4_256), hb0);
                    q5v[2 * g + 1] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(raw, 4), m4_256), hb1);
                }
                for (int t = 0; t < nn; ++t) {
                    __m256i dp[8];
                    for (int j = 0; j < 8; ++j) dp[j] = dot_u8s8(q5v[j], ap.load_q32(act, t0, t, 8 * sb + j));
                    const __m256i isum = sum8_256_merge8(dp);
                    __m256 v = acc[t][sbl];
                    v = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum), _mm256_mul_ps(dsc, ap.load_d8(act, t0, t, 8 * sb)), v);
                    v = _mm256_fnmadd_ps(mm, load_s8(t, 8 * sb), v);
                    acc[t][sbl] = v;
                }
#endif
            }
            for (int t = 0; t < nn; ++t) out[t0 + t][r] = butterfly_x4(acc[t][0], acc[t][1], acc[t][2], acc[t][3]);
        }
    }
}

// ---- IQ3_XXS (type 18): 256 vals, 98 B; lane = 8*(sb&3) + ib ---------------------------------------------------------
inline long long iq3xxs_pair64(const std::uint32_t* grid, const std::uint8_t* q, int k) {
    const std::uint64_t lo = grid[q[k]];
    const std::uint64_t hi = grid[q[k + 1]];
    return static_cast<long long>(lo | (hi << 32));
}

inline std::uint64_t even_sign_mask64(std::uint32_t a, std::uint32_t b) {
    return static_cast<std::uint64_t>(kEvenSigns.mask[a & 127u]) |
           (static_cast<std::uint64_t>(kEvenSigns.mask[(a >> 7) & 127u]) << 8) |
           (static_cast<std::uint64_t>(kEvenSigns.mask[(a >> 14) & 127u]) << 16) |
           (static_cast<std::uint64_t>(kEvenSigns.mask[(a >> 21) & 127u]) << 24) |
           (static_cast<std::uint64_t>(kEvenSigns.mask[b & 127u]) << 32) |
           (static_cast<std::uint64_t>(kEvenSigns.mask[(b >> 7) & 127u]) << 40) |
           (static_cast<std::uint64_t>(kEvenSigns.mask[(b >> 14) & 127u]) << 48) |
           (static_cast<std::uint64_t>(kEvenSigns.mask[(b >> 21) & 127u]) << 56);
}

void iq3_xxs_rows(const std::uint8_t* w, std::size_t rb, std::int64_t k, const void* const* act, int nt, int r0, int r1,
                  float* const* out) {
    const int nsb = static_cast<int>(k / 256);
    const int n32 = nsb * 8;
    const std::uint32_t* const grid = tables::iq3xxs_grid();
    const __m256 half = _mm256_set1_ps(0.5f);
#if OWN_VNNI
    const __m512i zero512 = _mm512_setzero_si512();
#endif
    ActPack ap;
    for (int t0 = 0; t0 < nt; t0 += kMaxTokens) {
        const int nn = imin(kMaxTokens, nt - t0);
        ap.fill(act, t0, nn, n32);
        int r = r0;
#if OWN_VNNI
        if (nn == 1) {
            for (; r + 4 <= r1; r += 4) {
                const std::uint8_t* rp[4] = {
                    w + static_cast<std::size_t>(r + 0) * rb, w + static_cast<std::size_t>(r + 1) * rb,
                    w + static_cast<std::size_t>(r + 2) * rb, w + static_cast<std::size_t>(r + 3) * rb,
                };
                __m256 acc[4][4];
                for (int q = 0; q < 4; ++q)
                    for (int i = 0; i < 4; ++i) acc[q][i] = _mm256_setzero_ps();
                for (int sb = 0; sb < nsb; ++sb) {
                    const __m512i xv0 = ap.load_q64(act, t0, 0, 8 * sb + 0);
                    const __m512i xv1 = ap.load_q64(act, t0, 0, 8 * sb + 2);
                    const __m512i xv2 = ap.load_q64(act, t0, 0, 8 * sb + 4);
                    const __m512i xv3 = ap.load_q64(act, t0, 0, 8 * sb + 6);
                    const __m256 ad = ap.load_d8(act, t0, 0, 8 * sb);
                    const int sbl = sb & 3;
                    for (int q = 0; q < 4; ++q) {
                        const std::uint8_t* blk = rp[q] + static_cast<std::size_t>(sb) * 98;
                        if (r + 4 + q < r1) {
                            _mm_prefetch(reinterpret_cast<const char*>(w + static_cast<std::size_t>(r + 4 + q) * rb +
                                                                       static_cast<std::size_t>(sb) * 98),
                                         _MM_HINT_T0);
                        }
                        const float d = h2f(rd16(blk));
                        const __m256 sc = _mm256_cvtepi32_ps(_mm256_srli_epi32(load256(blk + 66), 28));
                        const __m256 db = _mm256_mul_ps(_mm256_mul_ps(_mm256_set1_ps(d), _mm256_add_ps(half, sc)), half);
                        const std::uint8_t* qs = blk + 2;
                        const std::uint8_t* sas = blk + 66;
                        auto step64 = [&](int p, __m512i xv) -> __m512i {
                            const std::uint8_t* qp = qs + 16 * p;
                            const __m512i gv = _mm512_set_epi64(
                                iq3xxs_pair64(grid, qp + 8, 6), iq3xxs_pair64(grid, qp + 8, 4),
                                iq3xxs_pair64(grid, qp + 8, 2), iq3xxs_pair64(grid, qp + 8, 0),
                                iq3xxs_pair64(grid, qp,     6), iq3xxs_pair64(grid, qp,     4),
                                iq3xxs_pair64(grid, qp,     2), iq3xxs_pair64(grid, qp,     0));
                            const __mmask64 sm = _cvtu64_mask64(even_sign_mask64(rd32(sas + 8 * p), rd32(sas + 8 * p + 4)));
                            return _mm512_dpbusd_epi32(zero512, gv, _mm512_mask_sub_epi8(xv, sm, zero512, xv));
                        };
                        const __m256i isum = sum4_512_merge8(step64(0, xv0), step64(1, xv1), step64(2, xv2), step64(3, xv3));
                        acc[q][sbl] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum), _mm256_mul_ps(db, ad), acc[q][sbl]);
                    }
                }
                for (int q = 0; q < 4; ++q) out[t0][r + q] = butterfly_x4(acc[q][0], acc[q][1], acc[q][2], acc[q][3]);
            }
        }
#endif
        for (; r < r1; ++r) {
            __m256 acc[kMaxTokens][4];
            for (int t = 0; t < nn; ++t)
                for (int i = 0; i < 4; ++i) acc[t][i] = _mm256_setzero_ps();
            const std::uint8_t* row = w + static_cast<std::size_t>(r) * rb;
            for (int sb = 0; sb < nsb; ++sb) {
                const std::uint8_t* blk = row + static_cast<std::size_t>(sb) * 98;
                if (sb + 2 < nsb) _mm_prefetch(reinterpret_cast<const char*>(blk + 2 * 98), _MM_HINT_T0);
                const float d = h2f(rd16(blk));
                const __m256 sc = _mm256_cvtepi32_ps(_mm256_srli_epi32(load256(blk + 66), 28));
                const __m256 db = _mm256_mul_ps(_mm256_mul_ps(_mm256_set1_ps(d), _mm256_add_ps(half, sc)), half);
                const std::uint8_t* qs = blk + 2;
                const std::uint8_t* sas = blk + 66;
                const int sbl = sb & 3;
#if OWN_VNNI
                __m512i gv[4];
                __mmask64 sm[4];
                for (int p = 0; p < 4; ++p) {
                    const std::uint8_t* qp = qs + 16 * p;
                    gv[p] = _mm512_set_epi64(
                        iq3xxs_pair64(grid, qp + 8, 6), iq3xxs_pair64(grid, qp + 8, 4),
                        iq3xxs_pair64(grid, qp + 8, 2), iq3xxs_pair64(grid, qp + 8, 0),
                        iq3xxs_pair64(grid, qp,     6), iq3xxs_pair64(grid, qp,     4),
                        iq3xxs_pair64(grid, qp,     2), iq3xxs_pair64(grid, qp,     0));
                    sm[p] = _cvtu64_mask64(even_sign_mask64(rd32(sas + 8 * p), rd32(sas + 8 * p + 4)));
                }
                for (int t = 0; t < nn; ++t) {
                    __m512i dp[4];
                    for (int p = 0; p < 4; ++p) {
                        const __m512i xv = ap.load_q64(act, t0, t, 8 * sb + 2 * p);
                        dp[p] = _mm512_dpbusd_epi32(zero512, gv[p], _mm512_mask_sub_epi8(xv, sm[p], zero512, xv));
                    }
                    const __m256i isum = sum4_512_merge8(dp[0], dp[1], dp[2], dp[3]);
                    acc[t][sbl] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum), _mm256_mul_ps(db, ap.load_d8(act, t0, t, 8 * sb)), acc[t][sbl]);
                }
#else
                __m256i gv[8], neg[8];
                for (int ib = 0; ib < 8; ++ib) {
                    const std::uint8_t* qp = qs + 8 * ib;
                    const std::uint32_t aux32 = rd32(sas + 4 * ib);
                    gv[ib] = _mm256_set_epi64x(
                        iq3xxs_pair64(grid, qp, 6), iq3xxs_pair64(grid, qp, 4),
                        iq3xxs_pair64(grid, qp, 2), iq3xxs_pair64(grid, qp, 0));
                    neg[ib] = _mm256_set_epi64x(
                        static_cast<long long>(kEvenSigns.neg64[(aux32 >> 21) & 127u]),
                        static_cast<long long>(kEvenSigns.neg64[(aux32 >> 14) & 127u]),
                        static_cast<long long>(kEvenSigns.neg64[(aux32 >> 7) & 127u]),
                        static_cast<long long>(kEvenSigns.neg64[aux32 & 127u]));
                }
                for (int t = 0; t < nn; ++t) {
                    __m256i dp[8];
                    for (int ib = 0; ib < 8; ++ib) {
                        const __m256i xv = ap.load_q32(act, t0, t, 8 * sb + ib);
                        const __m256i xs = _mm256_sub_epi8(_mm256_xor_si256(xv, neg[ib]), neg[ib]);
                        dp[ib] = dot_u8s8(gv[ib], xs);
                    }
                    const __m256i isum = sum8_256_merge8(dp);
                    acc[t][sbl] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum), _mm256_mul_ps(db, ap.load_d8(act, t0, t, 8 * sb)), acc[t][sbl]);
                }
#endif
            }
            for (int t = 0; t < nn; ++t) out[t0 + t][r] = butterfly_x4(acc[t][0], acc[t][1], acc[t][2], acc[t][3]);
        }
    }
}

// ---- IQ2_XXS (type 16): 256 vals, 66 B; lane = 8*(sb&3) + ib ---------------------------------------------------------
void iq2_xxs_rows(const std::uint8_t* w, std::size_t rb, std::int64_t k, const void* const* act, int nt, int r0, int r1,
                  float* const* out) {
    const int nsb = static_cast<int>(k / 256);
    const int n32 = nsb * 8;
    const std::uint64_t* const grid = tables::iq2xxs_grid();
    const __m256 half = _mm256_set1_ps(0.5f), quarter = _mm256_set1_ps(0.25f);
#if OWN_VNNI
    const __m512i zero512 = _mm512_setzero_si512();
#endif
    ActPack ap;
    for (int t0 = 0; t0 < nt; t0 += kMaxTokens) {
        const int nn = imin(kMaxTokens, nt - t0);
        ap.fill(act, t0, nn, n32);
        int r = r0;
#if OWN_VNNI
        if (nn == 1) {
            for (; r + 4 <= r1; r += 4) {
                const std::uint8_t* rp[4] = {
                    w + static_cast<std::size_t>(r + 0) * rb, w + static_cast<std::size_t>(r + 1) * rb,
                    w + static_cast<std::size_t>(r + 2) * rb, w + static_cast<std::size_t>(r + 3) * rb,
                };
                __m256 acc[4][4];
                for (int q = 0; q < 4; ++q)
                    for (int i = 0; i < 4; ++i) acc[q][i] = _mm256_setzero_ps();
                for (int sb = 0; sb < nsb; ++sb) {
                    const __m512i xv0 = ap.load_q64(act, t0, 0, 8 * sb + 0);
                    const __m512i xv1 = ap.load_q64(act, t0, 0, 8 * sb + 2);
                    const __m512i xv2 = ap.load_q64(act, t0, 0, 8 * sb + 4);
                    const __m512i xv3 = ap.load_q64(act, t0, 0, 8 * sb + 6);
                    const __m256 ad = ap.load_d8(act, t0, 0, 8 * sb);
                    const int sbl = sb & 3;
                    for (int q = 0; q < 4; ++q) {
                        const std::uint8_t* blk = rp[q] + static_cast<std::size_t>(sb) * 66;
                        if (r + 4 + q < r1) {
                            _mm_prefetch(reinterpret_cast<const char*>(w + static_cast<std::size_t>(r + 4 + q) * rb +
                                                                       static_cast<std::size_t>(sb) * 66),
                                         _MM_HINT_T0);
                        }
                        const float d = h2f(rd16(blk));
                        const __m256 q0f = _mm256_castsi256_ps(load256(blk + 2));
                        const __m256 q1f = _mm256_castsi256_ps(load256(blk + 34));
                        const __m256i aux1_v = _mm256_permute4x64_epi64(_mm256_castps_si256(_mm256_shuffle_ps(q0f, q1f, 0xDD)), 0xD8);
                        const __m256 sc = _mm256_cvtepi32_ps(_mm256_srli_epi32(aux1_v, 28));
                        const __m256 db = _mm256_mul_ps(_mm256_mul_ps(_mm256_set1_ps(d), _mm256_add_ps(half, sc)), quarter);
                        const std::uint8_t* qs = blk + 2;
                        auto step64 = [&](int p, __m512i xv) -> __m512i {
                            const std::uint8_t* qp = qs + 16 * p;
                            const std::uint32_t a0 = rd32(qp), a1 = rd32(qp + 4), b0 = rd32(qp + 8), b1 = rd32(qp + 12);
                            const __m512i gv = _mm512_set_epi64(
                                static_cast<long long>(grid[b0 >> 24]), static_cast<long long>(grid[(b0 >> 16) & 255u]),
                                static_cast<long long>(grid[(b0 >> 8) & 255u]), static_cast<long long>(grid[b0 & 255u]),
                                static_cast<long long>(grid[a0 >> 24]), static_cast<long long>(grid[(a0 >> 16) & 255u]),
                                static_cast<long long>(grid[(a0 >> 8) & 255u]), static_cast<long long>(grid[a0 & 255u]));
                            const __mmask64 sm = _cvtu64_mask64(even_sign_mask64(a1, b1));
                            return _mm512_dpbusd_epi32(zero512, gv, _mm512_mask_sub_epi8(xv, sm, zero512, xv));
                        };
                        const __m256i isum = sum4_512_merge8(step64(0, xv0), step64(1, xv1), step64(2, xv2), step64(3, xv3));
                        acc[q][sbl] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum), _mm256_mul_ps(db, ad), acc[q][sbl]);
                    }
                }
                for (int q = 0; q < 4; ++q) out[t0][r + q] = butterfly_x4(acc[q][0], acc[q][1], acc[q][2], acc[q][3]);
            }
        }
#endif
        for (; r < r1; ++r) {
            __m256 acc[kMaxTokens][4];
            for (int t = 0; t < nn; ++t)
                for (int i = 0; i < 4; ++i) acc[t][i] = _mm256_setzero_ps();
            const std::uint8_t* row = w + static_cast<std::size_t>(r) * rb;
            for (int sb = 0; sb < nsb; ++sb) {
                const std::uint8_t* blk = row + static_cast<std::size_t>(sb) * 66;
                if (sb + 2 < nsb) _mm_prefetch(reinterpret_cast<const char*>(blk + 2 * 66), _MM_HINT_T0);
                const float d = h2f(rd16(blk));
                const __m256 q0f = _mm256_castsi256_ps(load256(blk + 2));
                const __m256 q1f = _mm256_castsi256_ps(load256(blk + 34));
                const __m256i aux1_v = _mm256_permute4x64_epi64(_mm256_castps_si256(_mm256_shuffle_ps(q0f, q1f, 0xDD)), 0xD8);
                const __m256 sc = _mm256_cvtepi32_ps(_mm256_srli_epi32(aux1_v, 28));
                const __m256 db = _mm256_mul_ps(_mm256_mul_ps(_mm256_set1_ps(d), _mm256_add_ps(half, sc)), quarter);
                const std::uint8_t* qs = blk + 2;
                const int sbl = sb & 3;
#if OWN_VNNI
                __m512i gv[4];
                __mmask64 sm[4];
                for (int p = 0; p < 4; ++p) {
                    const std::uint8_t* qp = qs + 16 * p;
                    const std::uint32_t a0 = rd32(qp), a1 = rd32(qp + 4), b0 = rd32(qp + 8), b1 = rd32(qp + 12);
                    gv[p] = _mm512_set_epi64(
                        static_cast<long long>(grid[b0 >> 24]), static_cast<long long>(grid[(b0 >> 16) & 255u]),
                        static_cast<long long>(grid[(b0 >> 8) & 255u]), static_cast<long long>(grid[b0 & 255u]),
                        static_cast<long long>(grid[a0 >> 24]), static_cast<long long>(grid[(a0 >> 16) & 255u]),
                        static_cast<long long>(grid[(a0 >> 8) & 255u]), static_cast<long long>(grid[a0 & 255u]));
                    sm[p] = _cvtu64_mask64(even_sign_mask64(a1, b1));
                }
                for (int t = 0; t < nn; ++t) {
                    __m512i dp[4];
                    for (int p = 0; p < 4; ++p) {
                        const __m512i xv = ap.load_q64(act, t0, t, 8 * sb + 2 * p);
                        dp[p] = _mm512_dpbusd_epi32(zero512, gv[p], _mm512_mask_sub_epi8(xv, sm[p], zero512, xv));
                    }
                    const __m256i isum = sum4_512_merge8(dp[0], dp[1], dp[2], dp[3]);
                    acc[t][sbl] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum), _mm256_mul_ps(db, ap.load_d8(act, t0, t, 8 * sb)), acc[t][sbl]);
                }
#else
                __m256i gv[8], neg[8];
                for (int ib = 0; ib < 8; ++ib) {
                    const std::uint32_t a0 = rd32(qs + 8 * ib), a1 = rd32(qs + 8 * ib + 4);
                    gv[ib] = _mm256_set_epi64x(
                        static_cast<long long>(grid[a0 >> 24]), static_cast<long long>(grid[(a0 >> 16) & 255u]),
                        static_cast<long long>(grid[(a0 >> 8) & 255u]), static_cast<long long>(grid[a0 & 255u]));
                    neg[ib] = _mm256_set_epi64x(
                        static_cast<long long>(kEvenSigns.neg64[(a1 >> 21) & 127u]),
                        static_cast<long long>(kEvenSigns.neg64[(a1 >> 14) & 127u]),
                        static_cast<long long>(kEvenSigns.neg64[(a1 >> 7) & 127u]),
                        static_cast<long long>(kEvenSigns.neg64[a1 & 127u]));
                }
                for (int t = 0; t < nn; ++t) {
                    __m256i dp[8];
                    for (int ib = 0; ib < 8; ++ib) {
                        const __m256i xv = ap.load_q32(act, t0, t, 8 * sb + ib);
                        const __m256i xs = _mm256_sub_epi8(_mm256_xor_si256(xv, neg[ib]), neg[ib]);
                        dp[ib] = dot_u8s8(gv[ib], xs);
                    }
                    const __m256i isum = sum8_256_merge8(dp);
                    acc[t][sbl] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum), _mm256_mul_ps(db, ap.load_d8(act, t0, t, 8 * sb)), acc[t][sbl]);
                }
#endif
            }
            for (int t = 0; t < nn; ++t) out[t0 + t][r] = butterfly_x4(acc[t][0], acc[t][1], acc[t][2], acc[t][3]);
        }
    }
}

// ---- IQ2_XS (type 17): 256 vals, 74 B; lane = 8*(sb&3) + ib ----------------------------------------------------------
void iq2_xs_rows(const std::uint8_t* w, std::size_t rb, std::int64_t k, const void* const* act, int nt, int r0, int r1,
                 float* const* out) {
    const int nsb = static_cast<int>(k / 256);
    const int n32 = nsb * 8;
    const std::uint64_t* const grid = tables::iq2xs_grid();
    const __m128i m4_128 = _mm_set1_epi8(0x0F);
    const __m256 half = _mm256_set1_ps(0.5f), quarter = _mm256_set1_ps(0.25f);
#if OWN_VNNI
    const __m512i zero512 = _mm512_setzero_si512();
#endif
    ActPack ap;
    for (int t0 = 0; t0 < nt; t0 += kMaxTokens) {
        const int nn = imin(kMaxTokens, nt - t0);
        ap.fill(act, t0, nn, n32);
        int r = r0;
#if OWN_VNNI
        if (nn == 1) {
            for (; r + 4 <= r1; r += 4) {
                const std::uint8_t* rp[4] = {
                    w + static_cast<std::size_t>(r + 0) * rb, w + static_cast<std::size_t>(r + 1) * rb,
                    w + static_cast<std::size_t>(r + 2) * rb, w + static_cast<std::size_t>(r + 3) * rb,
                };
                __m256 acc[4][4];
                for (int q = 0; q < 4; ++q)
                    for (int i = 0; i < 4; ++i) acc[q][i] = _mm256_setzero_ps();
                for (int sb = 0; sb < nsb; ++sb) {
                    const __m512i xv0 = ap.load_q64(act, t0, 0, 8 * sb + 0);
                    const __m512i xv1 = ap.load_q64(act, t0, 0, 8 * sb + 2);
                    const __m512i xv2 = ap.load_q64(act, t0, 0, 8 * sb + 4);
                    const __m512i xv3 = ap.load_q64(act, t0, 0, 8 * sb + 6);
                    const __m256 ad = ap.load_d8(act, t0, 0, 8 * sb);
                    const int sbl = sb & 3;
                    for (int q = 0; q < 4; ++q) {
                        const std::uint8_t* blk = rp[q] + static_cast<std::size_t>(sb) * 74;
                        if (r + 4 + q < r1) {
                            _mm_prefetch(reinterpret_cast<const char*>(w + static_cast<std::size_t>(r + 4 + q) * rb +
                                                                       static_cast<std::size_t>(sb) * 74),
                                         _MM_HINT_T0);
                        }
                        const float d = h2f(rd16(blk));
                        const __m128i sb8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(blk + 66));
                        const __m256 dv = _mm256_set1_ps(d);
                        const __m256 sc0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_and_si128(sb8, m4_128)));
                        const __m256 sc1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(sb8, 4), m4_128)));
                        const __m256 db0 = _mm256_mul_ps(_mm256_mul_ps(dv, _mm256_add_ps(half, sc0)), quarter);
                        const __m256 db1 = _mm256_mul_ps(_mm256_mul_ps(dv, _mm256_add_ps(half, sc1)), quarter);
                        const std::uint8_t* qs = blk + 2;
                        auto step64 = [&](int p, __m512i xv) -> __m512i {
                            std::uint16_t v[8];
                            std::memcpy(v, qs + 16 * p, 16);
                            const __m512i gv = _mm512_set_epi64(
                                static_cast<long long>(grid[v[7] & 511u]), static_cast<long long>(grid[v[6] & 511u]),
                                static_cast<long long>(grid[v[5] & 511u]), static_cast<long long>(grid[v[4] & 511u]),
                                static_cast<long long>(grid[v[3] & 511u]), static_cast<long long>(grid[v[2] & 511u]),
                                static_cast<long long>(grid[v[1] & 511u]), static_cast<long long>(grid[v[0] & 511u]));
                            std::uint64_t sm = 0;
                            for (int l = 0; l < 8; ++l) sm |= static_cast<std::uint64_t>(kEvenSigns.mask[v[l] >> 9]) << (8 * l);
                            return _mm512_dpbusd_epi32(zero512, gv, _mm512_mask_sub_epi8(xv, _cvtu64_mask64(sm), zero512, xv));
                        };
                        __m256i isum0, isum1;
                        sum4_512_split2(step64(0, xv0), step64(1, xv1), step64(2, xv2), step64(3, xv3), isum0, isum1);
                        __m256 vv = acc[q][sbl];
                        vv = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum0), _mm256_mul_ps(db0, ad), vv);
                        vv = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum1), _mm256_mul_ps(db1, ad), vv);
                        acc[q][sbl] = vv;
                    }
                }
                for (int q = 0; q < 4; ++q) out[t0][r + q] = butterfly_x4(acc[q][0], acc[q][1], acc[q][2], acc[q][3]);
            }
        }
#endif
        for (; r < r1; ++r) {
            __m256 acc[kMaxTokens][4];
            for (int t = 0; t < nn; ++t)
                for (int i = 0; i < 4; ++i) acc[t][i] = _mm256_setzero_ps();
            const std::uint8_t* row = w + static_cast<std::size_t>(r) * rb;
            for (int sb = 0; sb < nsb; ++sb) {
                const std::uint8_t* blk = row + static_cast<std::size_t>(sb) * 74;
                if (sb + 2 < nsb) _mm_prefetch(reinterpret_cast<const char*>(blk + 2 * 74), _MM_HINT_T0);
                const float d = h2f(rd16(blk));
                const __m128i sb8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(blk + 66));
                const __m256 dv = _mm256_set1_ps(d);
                const __m256 sc0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_and_si128(sb8, m4_128)));
                const __m256 sc1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(sb8, 4), m4_128)));
                const __m256 db0 = _mm256_mul_ps(_mm256_mul_ps(dv, _mm256_add_ps(half, sc0)), quarter);
                const __m256 db1 = _mm256_mul_ps(_mm256_mul_ps(dv, _mm256_add_ps(half, sc1)), quarter);
                const std::uint8_t* qs = blk + 2;
                const int sbl = sb & 3;
#if OWN_VNNI
                __m512i gv[4];
                __mmask64 sm[4];
                for (int p = 0; p < 4; ++p) {
                    std::uint16_t v[8];
                    std::memcpy(v, qs + 16 * p, 16);
                    gv[p] = _mm512_set_epi64(
                        static_cast<long long>(grid[v[7] & 511u]), static_cast<long long>(grid[v[6] & 511u]),
                        static_cast<long long>(grid[v[5] & 511u]), static_cast<long long>(grid[v[4] & 511u]),
                        static_cast<long long>(grid[v[3] & 511u]), static_cast<long long>(grid[v[2] & 511u]),
                        static_cast<long long>(grid[v[1] & 511u]), static_cast<long long>(grid[v[0] & 511u]));
                    std::uint64_t m64 = 0;
                    for (int l = 0; l < 8; ++l) m64 |= static_cast<std::uint64_t>(kEvenSigns.mask[v[l] >> 9]) << (8 * l);
                    sm[p] = _cvtu64_mask64(m64);
                }
                for (int t = 0; t < nn; ++t) {
                    __m512i dp[4];
                    for (int p = 0; p < 4; ++p) {
                        const __m512i xv = ap.load_q64(act, t0, t, 8 * sb + 2 * p);
                        dp[p] = _mm512_dpbusd_epi32(zero512, gv[p], _mm512_mask_sub_epi8(xv, sm[p], zero512, xv));
                    }
                    __m256i isum0, isum1;
                    sum4_512_split2(dp[0], dp[1], dp[2], dp[3], isum0, isum1);
                    const __m256 ad = ap.load_d8(act, t0, t, 8 * sb);
                    __m256 vv = acc[t][sbl];
                    vv = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum0), _mm256_mul_ps(db0, ad), vv);
                    vv = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum1), _mm256_mul_ps(db1, ad), vv);
                    acc[t][sbl] = vv;
                }
#else
                __m256i gv[8], neg[8];
                for (int ib = 0; ib < 8; ++ib) {
                    std::uint16_t v[4];
                    std::memcpy(v, qs + 8 * ib, 8);
                    gv[ib] = _mm256_set_epi64x(
                        static_cast<long long>(grid[v[3] & 511u]), static_cast<long long>(grid[v[2] & 511u]),
                        static_cast<long long>(grid[v[1] & 511u]), static_cast<long long>(grid[v[0] & 511u]));
                    neg[ib] = _mm256_set_epi64x(
                        static_cast<long long>(kEvenSigns.neg64[v[3] >> 9]),
                        static_cast<long long>(kEvenSigns.neg64[v[2] >> 9]),
                        static_cast<long long>(kEvenSigns.neg64[v[1] >> 9]),
                        static_cast<long long>(kEvenSigns.neg64[v[0] >> 9]));
                }
                for (int t = 0; t < nn; ++t) {
                    __m256i dp[8];
                    for (int ib = 0; ib < 8; ++ib) {
                        const __m256i xv = ap.load_q32(act, t0, t, 8 * sb + ib);
                        const __m256i xs = _mm256_sub_epi8(_mm256_xor_si256(xv, neg[ib]), neg[ib]);
                        dp[ib] = dot_u8s8(gv[ib], xs);
                    }
                    __m256i isum0, isum1;
                    sum8_256_split2(dp, isum0, isum1);
                    const __m256 ad = ap.load_d8(act, t0, t, 8 * sb);
                    __m256 vv = acc[t][sbl];
                    vv = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum0), _mm256_mul_ps(db0, ad), vv);
                    vv = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum1), _mm256_mul_ps(db1, ad), vv);
                    acc[t][sbl] = vv;
                }
#endif
            }
            for (int t = 0; t < nn; ++t) out[t0 + t][r] = butterfly_x4(acc[t][0], acc[t][1], acc[t][2], acc[t][3]);
        }
    }
}

// Precompute half-block sums qsum0[b] = sum(q[0..15]), qsum1[b] = sum(q[16..31]) for Q2_K / Q3_K / NVFP4.
inline void fill_qsums(int nn, int n32, const ActPack& ap,
                       std::int32_t qsum0[kMaxTokens][kActCacheBlocks], std::int32_t qsum1[kMaxTokens][kActCacheBlocks]) {
    if (!ap.cached) return;
    const __m256i ones8 = _mm256_set1_epi8(1);
    for (int t = 0; t < nn; ++t) {
        for (int b = 0; b < n32; ++b) {
            const __m256i dv = dot_u8s8(ones8, _mm256_load_si256(reinterpret_cast<const __m256i*>(ap.q[t] + 32 * b)));
            qsum0[t][b] = hsum4_128(_mm256_castsi256_si128(dv));
            qsum1[t][b] = hsum4_128(_mm256_extracti128_si256(dv, 1));
        }
    }
}

inline void load_qsums8(const void* const* act, int t0, int t, int b0, const ActPack& ap,
                        const std::int32_t qsum0[kMaxTokens][kActCacheBlocks],
                        const std::int32_t qsum1[kMaxTokens][kActCacheBlocks], __m256i& qs0, __m256i& qs1) {
    if (ap.cached) {
        qs0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&qsum0[t][b0]));
        qs1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&qsum1[t][b0]));
        return;
    }
    const __m256i ones8 = _mm256_set1_epi8(1);
    const ActBlock* a = ab(act[t0 + t]) + b0;
    __m256i dv[8];
    for (int i = 0; i < 8; ++i) dv[i] = dot_u8s8(ones8, load256(a[i].q));
    sum8_256_split2(dv, qs0, qs1);
}

// ---- Q2_K (type 10): 256 vals, 84 B; lane = 8*(sb&3) + ib ------------------------------------------------------------
void q2k_rows(const std::uint8_t* w, std::size_t rb, std::int64_t k, const void* const* act, int nt, int r0, int r1,
              float* const* out) {
    const int nsb = static_cast<int>(k / 256);
    const int n32 = nsb * 8;
    const __m128i m4_128 = _mm_set1_epi8(0x0F);
    const __m128i ev_idx = _mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m128i od_idx = _mm_setr_epi8(1, 3, 5, 7, 9, 11, 13, 15, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m256i m3_256 = _mm256_set1_epi8(3);
#if OWN_VNNI
    const __m512i zero512 = _mm512_setzero_si512();
#endif
    ActPack ap;
    alignas(32) std::int32_t qsum0[kMaxTokens][kActCacheBlocks], qsum1[kMaxTokens][kActCacheBlocks];
    for (int t0 = 0; t0 < nt; t0 += kMaxTokens) {
        const int nn = imin(kMaxTokens, nt - t0);
        ap.fill(act, t0, nn, n32);
        fill_qsums(nn, n32, ap, qsum0, qsum1);
        for (int r = r0; r < r1; ++r) {
            __m256 acc[kMaxTokens][4];
            for (int t = 0; t < nn; ++t)
                for (int i = 0; i < 4; ++i) acc[t][i] = _mm256_setzero_ps();
            const std::uint8_t* row = w + static_cast<std::size_t>(r) * rb;
            for (int sb = 0; sb < nsb; ++sb) {
                const std::uint8_t* blk = row + static_cast<std::size_t>(sb) * 84;
                if (sb + 2 < nsb) _mm_prefetch(reinterpret_cast<const char*>(blk + 2 * 84), _MM_HINT_T0);
                const __m128i sc16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk));
                const __m128i sc_n = _mm_and_si128(sc16, m4_128);
                const __m128i mn_n = _mm_and_si128(_mm_srli_epi16(sc16, 4), m4_128);
                const __m256i sc0_v = _mm256_cvtepu8_epi32(_mm_shuffle_epi8(sc_n, ev_idx));
                const __m256i sc1_v = _mm256_cvtepu8_epi32(_mm_shuffle_epi8(sc_n, od_idx));
                const __m256i m0_v = _mm256_cvtepu8_epi32(_mm_shuffle_epi8(mn_n, ev_idx));
                const __m256i m1_v = _mm256_cvtepu8_epi32(_mm_shuffle_epi8(mn_n, od_idx));
                const __m256 dv = _mm256_set1_ps(h2f(rd16(blk + 80)));
                const __m256 dminv = _mm256_set1_ps(h2f(rd16(blk + 82)));
                const __m256i ql0 = load256(blk + 16), ql1 = load256(blk + 48);
                const __m256i wv[8] = {
                    _mm256_and_si256(ql0, m3_256),
                    _mm256_and_si256(_mm256_srli_epi16(ql0, 2), m3_256),
                    _mm256_and_si256(_mm256_srli_epi16(ql0, 4), m3_256),
                    _mm256_and_si256(_mm256_srli_epi16(ql0, 6), m3_256),
                    _mm256_and_si256(ql1, m3_256),
                    _mm256_and_si256(_mm256_srli_epi16(ql1, 2), m3_256),
                    _mm256_and_si256(_mm256_srli_epi16(ql1, 4), m3_256),
                    _mm256_and_si256(_mm256_srli_epi16(ql1, 6), m3_256),
                };
                const int sbl = sb & 3;
                for (int t = 0; t < nn; ++t) {
                    __m256i s0, s1;
#if OWN_VNNI
                    __m512i dp[4];
                    for (int p = 0; p < 4; ++p) {
                        const __m512i wp = _mm512_inserti64x4(_mm512_castsi256_si512(wv[2 * p]), wv[2 * p + 1], 1);
                        dp[p] = _mm512_dpbusd_epi32(zero512, wp, ap.load_q64(act, t0, t, 8 * sb + 2 * p));
                    }
                    sum4_512_split2(dp[0], dp[1], dp[2], dp[3], s0, s1);
#else
                    __m256i dp[8];
                    for (int ib = 0; ib < 8; ++ib) dp[ib] = dot_u8s8(wv[ib], ap.load_q32(act, t0, t, 8 * sb + ib));
                    sum8_256_split2(dp, s0, s1);
#endif
                    __m256i qs0, qs1;
                    load_qsums8(act, t0, t, 8 * sb, ap, qsum0, qsum1, qs0, qs1);
                    const __m256i pos = _mm256_add_epi32(_mm256_mullo_epi32(s0, sc0_v), _mm256_mullo_epi32(s1, sc1_v));
                    const __m256i neg = _mm256_add_epi32(_mm256_mullo_epi32(qs0, m0_v), _mm256_mullo_epi32(qs1, m1_v));
                    const __m256 ad = ap.load_d8(act, t0, t, 8 * sb);
                    __m256 v = acc[t][sbl];
                    v = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pos), _mm256_mul_ps(dv, ad), v);
                    v = _mm256_fnmadd_ps(_mm256_cvtepi32_ps(neg), _mm256_mul_ps(dminv, ad), v);
                    acc[t][sbl] = v;
                }
            }
            for (int t = 0; t < nn; ++t) out[t0 + t][r] = butterfly_x4(acc[t][0], acc[t][1], acc[t][2], acc[t][3]);
        }
    }
}

// ---- Q3_K (type 11): 256 vals, 110 B; lane = 8*(sb&3) + ib -----------------------------------------------------------
void q3k_rows(const std::uint8_t* w, std::size_t rb, std::int64_t k, const void* const* act, int nt, int r0, int r1,
              float* const* out) {
    const int nsb = static_cast<int>(k / 256);
    const int n32 = nsb * 8;
    const __m128i ev_idx = _mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m128i od_idx = _mm_setr_epi8(1, 3, 5, 7, 9, 11, 13, 15, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m256i m3_256 = _mm256_set1_epi8(3), c32_32 = _mm256_set1_epi32(32);
#if OWN_VNNI
    const __m512i zero512 = _mm512_setzero_si512(), m4_512 = _mm512_set1_epi8(4);
    const __m512i hm512[4] = {
        _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi8(0x01)), _mm256_set1_epi8(0x02), 1),
        _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi8(0x04)), _mm256_set1_epi8(0x08), 1),
        _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi8(0x10)), _mm256_set1_epi8(0x20), 1),
        _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi8(0x40)), _mm256_set1_epi8(static_cast<char>(0x80)), 1),
    };
#else
    const __m256i m4_256 = _mm256_set1_epi8(4);
#endif
    ActPack ap;
    alignas(32) std::int32_t qsum0[kMaxTokens][kActCacheBlocks], qsum1[kMaxTokens][kActCacheBlocks];
    for (int t0 = 0; t0 < nt; t0 += kMaxTokens) {
        const int nn = imin(kMaxTokens, nt - t0);
        ap.fill(act, t0, nn, n32);
        fill_qsums(nn, n32, ap, qsum0, qsum1);
        for (int r = r0; r < r1; ++r) {
            __m256 acc[kMaxTokens][4];
            for (int t = 0; t < nn; ++t)
                for (int i = 0; i < 4; ++i) acc[t][i] = _mm256_setzero_ps();
            const std::uint8_t* row = w + static_cast<std::size_t>(r) * rb;
            for (int sb = 0; sb < nsb; ++sb) {
                const std::uint8_t* blk = row + static_cast<std::size_t>(sb) * 110;
                if (sb + 2 < nsb) _mm_prefetch(reinterpret_cast<const char*>(blk + 2 * 110), _MM_HINT_T0);
                std::uint32_t aux[4];
                aux[0] = rd32(blk + 96);
                aux[1] = rd32(blk + 100);
                aux[2] = rd32(blk + 104);
                const std::uint32_t tmp = aux[2];
                aux[2] = ((aux[0] >> 4) & 0x0f0f0f0fu) | (((tmp >> 4) & 0x03030303u) << 4);
                aux[3] = ((aux[1] >> 4) & 0x0f0f0f0fu) | (((tmp >> 6) & 0x03030303u) << 4);
                aux[0] = (aux[0] & 0x0f0f0f0fu) | (((tmp >> 0) & 0x03030303u) << 4);
                aux[1] = (aux[1] & 0x0f0f0f0fu) | (((tmp >> 2) & 0x03030303u) << 4);
                const __m128i sc16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(aux));
                const __m256i sc0_v = _mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_shuffle_epi8(sc16, ev_idx)), c32_32);
                const __m256i sc1_v = _mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_shuffle_epi8(sc16, od_idx)), c32_32);
                const __m256 dv = _mm256_set1_ps(h2f(rd16(blk + 108)));
                const __m256i ql0 = load256(blk + 32), ql1 = load256(blk + 64);
                const __m256i lo2[8] = {
                    _mm256_and_si256(ql0, m3_256),
                    _mm256_and_si256(_mm256_srli_epi16(ql0, 2), m3_256),
                    _mm256_and_si256(_mm256_srli_epi16(ql0, 4), m3_256),
                    _mm256_and_si256(_mm256_srli_epi16(ql0, 6), m3_256),
                    _mm256_and_si256(ql1, m3_256),
                    _mm256_and_si256(_mm256_srli_epi16(ql1, 2), m3_256),
                    _mm256_and_si256(_mm256_srli_epi16(ql1, 4), m3_256),
                    _mm256_and_si256(_mm256_srli_epi16(ql1, 6), m3_256),
                };
                const int sbl = sb & 3;
#if OWN_VNNI
                const __m512i hm = _mm512_broadcast_i64x4(load256(blk));
                __m512i uv[4];
                for (int p = 0; p < 4; ++p) {
                    const __m512i l2 = _mm512_inserti64x4(_mm512_castsi256_si512(lo2[2 * p]), lo2[2 * p + 1], 1);
                    const __mmask64 hb = _mm512_test_epi8_mask(hm, hm512[p]);
                    uv[p] = _mm512_mask_add_epi8(l2, hb, l2, m4_512);
                }
                for (int t = 0; t < nn; ++t) {
                    __m512i dp[4];
                    for (int p = 0; p < 4; ++p)
                        dp[p] = _mm512_dpbusd_epi32(zero512, uv[p], ap.load_q64(act, t0, t, 8 * sb + 2 * p));
                    __m256i d0, d1, qs0, qs1;
                    sum4_512_split2(dp[0], dp[1], dp[2], dp[3], d0, d1);
                    load_qsums8(act, t0, t, 8 * sb, ap, qsum0, qsum1, qs0, qs1);
                    const __m256i s0 = _mm256_sub_epi32(d0, _mm256_slli_epi32(qs0, 2));
                    const __m256i s1 = _mm256_sub_epi32(d1, _mm256_slli_epi32(qs1, 2));
                    const __m256i pos = _mm256_add_epi32(_mm256_mullo_epi32(s0, sc0_v), _mm256_mullo_epi32(s1, sc1_v));
                    acc[t][sbl] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pos), _mm256_mul_ps(dv, ap.load_d8(act, t0, t, 8 * sb)), acc[t][sbl]);
                }
#else
                const __m256i hm = load256(blk);
                __m256i uv[8];
                for (int ib = 0; ib < 8; ++ib) {
                    const __m256i mv = _mm256_set1_epi8(static_cast<char>(1u << ib));
                    const __m256i hb = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(hm, mv), mv), m4_256);
                    uv[ib] = _mm256_or_si256(lo2[ib], hb);
                }
                for (int t = 0; t < nn; ++t) {
                    __m256i dp[8];
                    for (int ib = 0; ib < 8; ++ib) dp[ib] = dot_u8s8(uv[ib], ap.load_q32(act, t0, t, 8 * sb + ib));
                    __m256i d0, d1, qs0, qs1;
                    sum8_256_split2(dp, d0, d1);
                    load_qsums8(act, t0, t, 8 * sb, ap, qsum0, qsum1, qs0, qs1);
                    const __m256i s0 = _mm256_sub_epi32(d0, _mm256_slli_epi32(qs0, 2));
                    const __m256i s1 = _mm256_sub_epi32(d1, _mm256_slli_epi32(qs1, 2));
                    const __m256i pos = _mm256_add_epi32(_mm256_mullo_epi32(s0, sc0_v), _mm256_mullo_epi32(s1, sc1_v));
                    acc[t][sbl] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pos), _mm256_mul_ps(dv, ap.load_d8(act, t0, t, 8 * sb)), acc[t][sbl]);
                }
#endif
            }
            for (int t = 0; t < nn; ++t) out[t0 + t][r] = butterfly_x4(acc[t][0], acc[t][1], acc[t][2], acc[t][3]);
        }
    }
}

// ---- MXFP4 (type 39): 32 vals, 17 B; lane = b & 31 -------------------------------------------------------------------
void mxfp4_rows(const std::uint8_t* w, std::size_t rb, std::int64_t k, const void* const* act, int nt, int r0, int r1,
                float* const* out) {
    const int nb = static_cast<int>(k / 32), ngrp = nb / 8;
    const __m256i c12_32 = _mm256_set1_epi32(12);
    const std::int8_t* const kfp4 = tables::kvalues_fp4();
#if OWN_VNNI
    const __m512i zero512 = _mm512_setzero_si512();
    const __m512i m4_512 = _mm512_set1_epi8(0x0F);
    const __m512i lut512 = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kFp4Plus12_16)));
#else
    const __m256i m4_256 = _mm256_set1_epi8(0x0F);
    const __m256i lut256 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kFp4Plus12_16)));
#endif
    ActPack ap;
    alignas(32) std::int32_t qsum0[kMaxTokens][kActCacheBlocks], qsum1[kMaxTokens][kActCacheBlocks];
    for (int t0 = 0; t0 < nt; t0 += kMaxTokens) {
        const int nn = imin(kMaxTokens, nt - t0);
        ap.fill(act, t0, nn, nb);
        fill_qsums(nn, nb, ap, qsum0, qsum1);
        for (int r = r0; r < r1; ++r) {
            __m256 acc[kMaxTokens][4];
            for (int t = 0; t < nn; ++t)
                for (int i = 0; i < 4; ++i) acc[t][i] = _mm256_setzero_ps();
            const std::uint8_t* row = w + static_cast<std::size_t>(r) * rb;
            for (int g = 0; g < ngrp; ++g) {
                const std::uint8_t* blk0 = row + static_cast<std::size_t>(g) * 8 * 17;
                if (g + 2 < ngrp) _mm_prefetch(reinterpret_cast<const char*>(blk0 + 2 * 8 * 17), _MM_HINT_T0);
                const __m256 dv = _mm256_setr_ps(
                    e8m0_half(blk0[0 * 17]), e8m0_half(blk0[1 * 17]), e8m0_half(blk0[2 * 17]), e8m0_half(blk0[3 * 17]),
                    e8m0_half(blk0[4 * 17]), e8m0_half(blk0[5 * 17]), e8m0_half(blk0[6 * 17]), e8m0_half(blk0[7 * 17]));
                const int sbl = g & 3;
#if OWN_VNNI
                __m512i uv[4];
                for (int p = 0; p < 4; ++p) {
                    const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk0 + (2 * p) * 17 + 1));
                    const __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk0 + (2 * p + 1) * 17 + 1));
                    const __m256i n0 = _mm256_inserti128_si256(_mm256_castsi128_si256(b0), _mm_srli_epi16(b0, 4), 1);
                    const __m256i n1 = _mm256_inserti128_si256(_mm256_castsi128_si256(b1), _mm_srli_epi16(b1, 4), 1);
                    const __m512i nib = _mm512_and_si512(_mm512_inserti64x4(_mm512_castsi256_si512(n0), n1, 1), m4_512);
                    uv[p] = _mm512_shuffle_epi8(lut512, nib);
                }
                for (int t = 0; t < nn; ++t) {
                    __m512i dp[4];
                    for (int p = 0; p < 4; ++p)
                        dp[p] = _mm512_dpbusd_epi32(zero512, uv[p], ap.load_q64(act, t0, t, 8 * g + 2 * p));
                    __m256i qs0, qs1;
                    load_qsums8(act, t0, t, 8 * g, ap, qsum0, qsum1, qs0, qs1);
                    const __m256i bias = _mm256_mullo_epi32(_mm256_add_epi32(qs0, qs1), c12_32);
                    const __m256i isum = _mm256_sub_epi32(sum4_512_merge8(dp[0], dp[1], dp[2], dp[3]), bias);
                    acc[t][sbl] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum), _mm256_mul_ps(dv, ap.load_d8(act, t0, t, 8 * g)), acc[t][sbl]);
                }
#else
                __m256i uv[8];
                for (int j = 0; j < 8; ++j) {
                    const __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk0 + j * 17 + 1));
                    const __m256i nib = _mm256_and_si256(_mm256_inserti128_si256(_mm256_castsi128_si256(b), _mm_srli_epi16(b, 4), 1), m4_256);
                    uv[j] = _mm256_shuffle_epi8(lut256, nib);
                }
                for (int t = 0; t < nn; ++t) {
                    __m256i dp[8];
                    for (int j = 0; j < 8; ++j) dp[j] = dot_u8s8(uv[j], ap.load_q32(act, t0, t, 8 * g + j));
                    __m256i qs0, qs1;
                    load_qsums8(act, t0, t, 8 * g, ap, qsum0, qsum1, qs0, qs1);
                    const __m256i bias = _mm256_mullo_epi32(_mm256_add_epi32(qs0, qs1), c12_32);
                    const __m256i isum = _mm256_sub_epi32(sum8_256_merge8(dp), bias);
                    acc[t][sbl] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum), _mm256_mul_ps(dv, ap.load_d8(act, t0, t, 8 * g)), acc[t][sbl]);
                }
#endif
            }
            if (ngrp * 8 == nb) {
                for (int t = 0; t < nn; ++t) out[t0 + t][r] = butterfly_x4(acc[t][0], acc[t][1], acc[t][2], acc[t][3]);
            } else {
                for (int t = 0; t < nn; ++t) {
                    float lane[32];
                    for (int i = 0; i < 4; ++i) _mm256_storeu_ps(lane + 8 * i, acc[t][i]);
                    for (int b = ngrp * 8; b < nb; ++b) {
                        const std::uint8_t* blk = row + static_cast<std::size_t>(b) * 17;
                        const float d = e8m0_half(blk[0]);
                        const ActBlock& a = ab(act[t0 + t])[b];
                        int isum = 0;
                        for (int j = 0; j < 16; ++j) {
                            isum += static_cast<int>(kfp4[blk[1 + j] & 0x0Fu]) * static_cast<int>(a.q[j]);
                            isum += static_cast<int>(kfp4[blk[1 + j] >> 4]) * static_cast<int>(a.q[j + 16]);
                        }
                        float& l = lane[b & 31];
                        volatile float dd = d * a.d;
                        l = _mm_cvtss_f32(_mm_fmadd_ss(_mm_set_ss(static_cast<float>(isum)), _mm_set_ss(dd), _mm_set_ss(l)));
                    }
                    out[t0 + t][r] = butterfly_x4(_mm256_loadu_ps(lane), _mm256_loadu_ps(lane + 8),
                                                  _mm256_loadu_ps(lane + 16), _mm256_loadu_ps(lane + 24));
                }
            }
        }
    }
}

// ---- NVFP4 (type 40): 64 vals, 36 B; lane = b & 31 (h = 0 then h = 1) -----------------------------------------------
inline __m256i nvfp4_unpack32(const std::uint8_t* q16, __m128i m4_128, __m256i lut256) {
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q16));
    const __m128i lo = _mm_and_si128(raw, m4_128);
    const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), m4_128);
    const __m256i nib = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_unpacklo_epi64(lo, hi)),
                                                _mm_unpackhi_epi64(lo, hi), 1);
    return _mm256_shuffle_epi8(lut256, nib);
}

void nvfp4_rows(const std::uint8_t* w, std::size_t rb, std::int64_t k, const void* const* act, int nt, int r0, int r1,
                float* const* out) {
    const int nb = static_cast<int>(k / 64), ngrp = nb / 8, n32 = nb * 2;
    const __m128i m4_128 = _mm_set1_epi8(0x0F);
    const __m256i c12_32 = _mm256_set1_epi32(12);
    const __m256i lut256 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kFp4Plus12_16)));
    const std::int8_t* const kfp4 = tables::kvalues_fp4();
    ActPack ap;
    alignas(32) std::int32_t qsum0[kMaxTokens][kActCacheBlocks], qsum1[kMaxTokens][kActCacheBlocks];
    for (int t0 = 0; t0 < nt; t0 += kMaxTokens) {
        const int nn = imin(kMaxTokens, nt - t0);
        ap.fill(act, t0, nn, n32);
        fill_qsums(nn, n32, ap, qsum0, qsum1);
        for (int r = r0; r < r1; ++r) {
            __m256 acc[kMaxTokens][4];
            for (int t = 0; t < nn; ++t)
                for (int i = 0; i < 4; ++i) acc[t][i] = _mm256_setzero_ps();
            const std::uint8_t* row = w + static_cast<std::size_t>(r) * rb;
            for (int g = 0; g < ngrp; ++g) {
                const std::uint8_t* blk0 = row + static_cast<std::size_t>(g) * 8 * 36;
                if (g + 2 < ngrp) _mm_prefetch(reinterpret_cast<const char*>(blk0 + 2 * 8 * 36), _MM_HINT_T0);
                __m256i u_h0[8], u_h1[8];
                float fd0[8], fd1[8], fd2[8], fd3[8];
                for (int j = 0; j < 8; ++j) {
                    const std::uint8_t* blk = blk0 + j * 36;
                    fd0[j] = kUe4m3Half.v[blk[0] & 0x7Fu];
                    fd1[j] = kUe4m3Half.v[blk[1] & 0x7Fu];
                    fd2[j] = kUe4m3Half.v[blk[2] & 0x7Fu];
                    fd3[j] = kUe4m3Half.v[blk[3] & 0x7Fu];
                    u_h0[j] = nvfp4_unpack32(blk + 4, m4_128, lut256);
                    u_h1[j] = nvfp4_unpack32(blk + 20, m4_128, lut256);
                }
                const __m256 d0v = _mm256_loadu_ps(fd0), d1v = _mm256_loadu_ps(fd1);
                const __m256 d2v = _mm256_loadu_ps(fd2), d3v = _mm256_loadu_ps(fd3);
                const int sbl = g & 3;
                for (int t = 0; t < nn; ++t) {
                    const int b_base = 16 * g;
                    __m256i dp0[8], dp1[8];
                    for (int j = 0; j < 8; ++j) {
                        dp0[j] = dot_u8s8(u_h0[j], ap.load_q32(act, t0, t, b_base + 2 * j));
                        dp1[j] = dot_u8s8(u_h1[j], ap.load_q32(act, t0, t, b_base + 2 * j + 1));
                    }
                    __m256i s0, s1, s2, s3;
                    sum8_256_split2(dp0, s0, s1);
                    sum8_256_split2(dp1, s2, s3);
                    // Deinterleave even/odd ActBlock d and qsum for the 16 ActBlocks of 8 NVFP4 blocks.
                    const __m256 ad_lo = ap.load_d8(act, t0, t, b_base);
                    const __m256 ad_hi = ap.load_d8(act, t0, t, b_base + 8);
                    const __m256 ad_ev = _mm256_castsi256_ps(_mm256_permute4x64_epi64(_mm256_castps_si256(_mm256_shuffle_ps(ad_lo, ad_hi, 0x88)), 0xD8));
                    const __m256 ad_od = _mm256_castsi256_ps(_mm256_permute4x64_epi64(_mm256_castps_si256(_mm256_shuffle_ps(ad_lo, ad_hi, 0xDD)), 0xD8));
                    __m256i q0_lo, q1_lo, q0_hi, q1_hi;
                    load_qsums8(act, t0, t, b_base, ap, qsum0, qsum1, q0_lo, q1_lo);
                    load_qsums8(act, t0, t, b_base + 8, ap, qsum0, qsum1, q0_hi, q1_hi);
                    auto deinterleave_even = [](__m256i a, __m256i b) -> __m256i {
                        return _mm256_permute4x64_epi64(_mm256_castps_si256(_mm256_shuffle_ps(_mm256_castsi256_ps(a), _mm256_castsi256_ps(b), 0x88)), 0xD8);
                    };
                    auto deinterleave_odd = [](__m256i a, __m256i b) -> __m256i {
                        return _mm256_permute4x64_epi64(_mm256_castps_si256(_mm256_shuffle_ps(_mm256_castsi256_ps(a), _mm256_castsi256_ps(b), 0xDD)), 0xD8);
                    };
                    s0 = _mm256_sub_epi32(s0, _mm256_mullo_epi32(deinterleave_even(q0_lo, q0_hi), c12_32));
                    s1 = _mm256_sub_epi32(s1, _mm256_mullo_epi32(deinterleave_even(q1_lo, q1_hi), c12_32));
                    s2 = _mm256_sub_epi32(s2, _mm256_mullo_epi32(deinterleave_odd(q0_lo, q0_hi), c12_32));
                    s3 = _mm256_sub_epi32(s3, _mm256_mullo_epi32(deinterleave_odd(q1_lo, q1_hi), c12_32));
                    __m256 v = acc[t][sbl];
                    v = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s0), _mm256_mul_ps(d0v, ad_ev), v);
                    v = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s1), _mm256_mul_ps(d1v, ad_ev), v);
                    v = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s2), _mm256_mul_ps(d2v, ad_od), v);
                    v = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s3), _mm256_mul_ps(d3v, ad_od), v);
                    acc[t][sbl] = v;
                }
            }
            if (ngrp * 8 == nb) {
                for (int t = 0; t < nn; ++t) out[t0 + t][r] = butterfly_x4(acc[t][0], acc[t][1], acc[t][2], acc[t][3]);
            } else {
                for (int t = 0; t < nn; ++t) {
                    float lane[32];
                    for (int i = 0; i < 4; ++i) _mm256_storeu_ps(lane + 8 * i, acc[t][i]);
                    for (int b = ngrp * 8; b < nb; ++b) {
                        const std::uint8_t* blk = row + static_cast<std::size_t>(b) * 36;
                        for (int h = 0; h < 2; ++h) {
                            const float d0 = kUe4m3Half.v[blk[2 * h] & 0x7Fu];
                            const float d1 = kUe4m3Half.v[blk[2 * h + 1] & 0x7Fu];
                            const std::uint8_t* q = blk + 4 + 16 * h;
                            const ActBlock& a = ab(act[t0 + t])[2 * b + h];
                            int s0 = 0, s1 = 0;
                            for (int j = 0; j < 8; ++j) {
                                s0 += static_cast<int>(kfp4[q[j] & 0x0Fu]) * static_cast<int>(a.q[j]);
                                s0 += static_cast<int>(kfp4[q[j] >> 4]) * static_cast<int>(a.q[j + 8]);
                                s1 += static_cast<int>(kfp4[q[j + 8] & 0x0Fu]) * static_cast<int>(a.q[j + 16]);
                                s1 += static_cast<int>(kfp4[q[j + 8] >> 4]) * static_cast<int>(a.q[j + 24]);
                            }
                            float& l = lane[b & 31];
                            volatile float dd0 = d0 * a.d, dd1 = d1 * a.d;
                            l = _mm_cvtss_f32(_mm_fmadd_ss(_mm_set_ss(static_cast<float>(s0)), _mm_set_ss(dd0), _mm_set_ss(l)));
                            l = _mm_cvtss_f32(_mm_fmadd_ss(_mm_set_ss(static_cast<float>(s1)), _mm_set_ss(dd1), _mm_set_ss(l)));
                        }
                    }
                    out[t0 + t][r] = butterfly_x4(_mm256_loadu_ps(lane), _mm256_loadu_ps(lane + 8),
                                                  _mm256_loadu_ps(lane + 16), _mm256_loadu_ps(lane + 24));
                }
            }
        }
    }
}

}  // namespace
}  // namespace strata::hy4_flash::cpu::own_rows
