#pragma once

// Pure-host kernel dispatch planner and activation-buffer coherence state machine
// for Glimmer. Resolves projection, attention, FFN fusion, and PDL eligibility
// deterministically without any CUDA/HIP headers or live device queries.

#include "glimmer_plan.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>

namespace strata::glimmer {

enum class ActBufFormat : std::uint8_t { Invalid, Fp16, Bf16, Fp8 };

enum class ActBufAction : std::uint8_t {
    InvalidateAll,
    WriteFp16,
    WriteBf16,
    WriteFp8,
    QuantizeQ8_1,
    QuantizePfQ8,
    QuantizeNcImg,
    QuantizeNcImgSliced,
    FusedQkvgQ8_1,
    FusedS2GateQ8_1,
    FusedSwigluQ8_1,
    ConsumeQ8_1,
    ConsumeFp16,
    ConsumeBf16,
    ConsumeFp8,
    ConsumePfQ8,
    ConsumeNcImg,
};

struct ActBufState;

struct [[nodiscard]] TransitionResult {
    bool ok = true;
    const char* reason = "";
    bool q8_1_valid = false;
    bool nc_img_valid = false;
    bool pf_q8_valid = false;
    ActBufFormat x_f16_fmt = ActBufFormat::Invalid;

    constexpr explicit operator bool() const noexcept { return ok; }
    constexpr ActBufState state() const noexcept;
};

struct ActBufState {
    bool q8_1_valid = false;
    bool nc_img_valid = false;
    bool pf_q8_valid = false;
    ActBufFormat x_f16_fmt = ActBufFormat::Invalid;

    constexpr bool operator==(const ActBufState& o) const noexcept {
        return q8_1_valid == o.q8_1_valid &&
               nc_img_valid == o.nc_img_valid &&
               pf_q8_valid == o.pf_q8_valid &&
               x_f16_fmt == o.x_f16_fmt;
    }

    constexpr bool is_coherent() const noexcept {
        // q8_1 and typed float activation buffers are mutually exclusive.
        if (q8_1_valid && x_f16_fmt != ActBufFormat::Invalid) return false;
        // nc_act_img is quantized strictly from the BF16 activation view.
        if (nc_img_valid && x_f16_fmt != ActBufFormat::Bf16) return false;
        // dense_i8 prefill Q8 scratch is quantized strictly from the FP16 activation view.
        if (pf_q8_valid && x_f16_fmt != ActBufFormat::Fp16) return false;
        return true;
    }

    static constexpr TransitionResult make_ok(const ActBufState& s) noexcept {
        return {true, "", s.q8_1_valid, s.nc_img_valid, s.pf_q8_valid, s.x_f16_fmt};
    }

    static constexpr TransitionResult make_err(const ActBufState& s, const char* msg) noexcept {
        return {false, msg, s.q8_1_valid, s.nc_img_valid, s.pf_q8_valid, s.x_f16_fmt};
    }

    constexpr TransitionResult apply(ActBufAction action, int token_count = 1) const noexcept {
        if (!is_coherent()) {
            return make_err(*this, "ActBufState entered incoherent state before transition");
        }
        ActBufState next = *this;
        switch (action) {
            case ActBufAction::InvalidateAll:
                next = ActBufState{};
                return make_ok(next);

            case ActBufAction::WriteFp16:
                next.x_f16_fmt = ActBufFormat::Fp16;
                next.q8_1_valid = false;
                next.nc_img_valid = false;
                next.pf_q8_valid = false;
                return make_ok(next);

            case ActBufAction::WriteBf16:
                next.x_f16_fmt = ActBufFormat::Bf16;
                next.q8_1_valid = false;
                next.nc_img_valid = false;
                next.pf_q8_valid = false;
                return make_ok(next);

            case ActBufAction::WriteFp8:
                next.x_f16_fmt = ActBufFormat::Fp8;
                next.q8_1_valid = false;
                next.nc_img_valid = false;
                next.pf_q8_valid = false;
                return make_ok(next);

            case ActBufAction::QuantizeQ8_1:
                if (token_count <= 0) {
                    return make_err(*this, "QuantizeQ8_1 requires token_count > 0");
                }
                next.q8_1_valid = true;
                next.x_f16_fmt = ActBufFormat::Invalid;
                next.nc_img_valid = false;
                next.pf_q8_valid = false;
                return make_ok(next);

            case ActBufAction::QuantizePfQ8:
                if (token_count <= 16) {
                    return make_err(*this, "QuantizePfQ8 is only valid for prefill (T > 16)");
                }
                if (x_f16_fmt != ActBufFormat::Fp16) {
                    return make_err(*this, "QuantizePfQ8 requires x_f16_fmt == Fp16");
                }
                next.pf_q8_valid = true;
                next.q8_1_valid = false;
                next.nc_img_valid = false;
                return make_ok(next);

            case ActBufAction::QuantizeNcImg:
                if (token_count <= 0 || token_count > 6) {
                    return make_err(*this, "QuantizeNcImg requires 1 <= T <= 6 (use QuantizeNcImgSliced for T > 6)");
                }
                if (x_f16_fmt != ActBufFormat::Bf16) {
                    return make_err(*this, "QuantizeNcImg requires x_f16_fmt == Bf16");
                }
                next.nc_img_valid = true;
                next.q8_1_valid = false;
                next.pf_q8_valid = false;
                return make_ok(next);

            case ActBufAction::QuantizeNcImgSliced:
                if (token_count <= 6) {
                    return make_err(*this, "QuantizeNcImgSliced is intended for T > 6");
                }
                if (x_f16_fmt != ActBufFormat::Bf16) {
                    return make_err(*this, "QuantizeNcImgSliced requires x_f16_fmt == Bf16");
                }
                next.nc_img_valid = false;
                next.q8_1_valid = false;
                next.pf_q8_valid = false;
                return make_ok(next);

            case ActBufAction::FusedQkvgQ8_1:
            case ActBufAction::FusedS2GateQ8_1:
            case ActBufAction::FusedSwigluQ8_1:
                if (token_count <= 0 || token_count > 16) {
                    return make_err(*this, "Fused Q8_1 epilogue requires 1 <= T <= 16");
                }
                next.q8_1_valid = true;
                next.nc_img_valid = false;
                next.pf_q8_valid = false;
                next.x_f16_fmt = ActBufFormat::Invalid;
                return make_ok(next);

            case ActBufAction::ConsumeQ8_1:
                return q8_1_valid ? make_ok(*this)
                                  : make_err(*this, "ConsumeQ8_1 requires q8_1_valid");

            case ActBufAction::ConsumeFp16:
                return (x_f16_fmt == ActBufFormat::Fp16)
                    ? make_ok(*this)
                    : make_err(*this, "ConsumeFp16 requires x_f16_fmt == Fp16");

            case ActBufAction::ConsumeBf16:
                return (x_f16_fmt == ActBufFormat::Bf16)
                    ? make_ok(*this)
                    : make_err(*this, "ConsumeBf16 requires x_f16_fmt == Bf16");

            case ActBufAction::ConsumeFp8:
                return (x_f16_fmt == ActBufFormat::Fp8)
                    ? make_ok(*this)
                    : make_err(*this, "ConsumeFp8 requires x_f16_fmt == Fp8");

            case ActBufAction::ConsumePfQ8:
                return pf_q8_valid ? make_ok(*this)
                                   : make_err(*this, "ConsumePfQ8 requires pf_q8_valid");

            case ActBufAction::ConsumeNcImg:
                return nc_img_valid ? make_ok(*this)
                                    : make_err(*this, "ConsumeNcImg requires nc_img_valid");
        }
        return make_err(*this, "unknown ActBufAction");
    }
};

constexpr ActBufState TransitionResult::state() const noexcept {
    return {q8_1_valid, nc_img_valid, pf_q8_valid, x_f16_fmt};
}

// Single source of truth for GGUF quant IDs and capabilities in Glimmer.
// Covers all 24 GGUF IDs accepted by nc_qtype_from_gguf (21 quantized + 3 float).
struct GgufQuantProps {
    int id;
    std::string_view name;
    bool is_float;
    bool is_iq;
    bool is_native_mmvq;
    bool is_dense_i8_tc_cuda;
    bool is_dense_i8_tc_hip;
    bool is_tc16;
    bool is_fp8_deq_ok;
    bool is_nc_dequant_ok;
};

inline constexpr std::array<GgufQuantProps, 24> kGlimmerQuantTable{{
    // id, name,     float, iq,    mmvq,  i8cu,  i8hip, tc16,  fp8,   nc_deq
    {  0, "F32",     true,  false, false, false, false, false, false, false},
    {  1, "F16",     true,  false, false, false, false, false, false, false},
    {  2, "Q4_0",    false, false, true,  false, false, false, false, false},
    {  3, "Q4_1",    false, false, false, false, false, false, false, false},
    {  6, "Q5_0",    false, false, true,  false, false, false, false, false},
    {  7, "Q5_1",    false, false, false, false, false, false, false, false},
    {  8, "Q8_0",    false, false, true,  true,  true,  true,  true,  true },
    { 10, "Q2_K",    false, false, false, true,  false, true,  true,  true },
    { 11, "Q3_K",    false, false, true,  true,  false, true,  true,  true },
    { 12, "Q4_K",    false, false, true,  true,  true,  true,  true,  true },
    { 13, "Q5_K",    false, false, true,  true,  true,  true,  true,  true },
    { 14, "Q6_K",    false, false, true,  true,  true,  true,  true,  true },
    { 16, "IQ2_XXS", false, true,  true,  false, false, true,  true,  true },
    { 17, "IQ2_XS",  false, true,  true,  false, false, true,  true,  true },
    { 18, "IQ3_XXS", false, true,  true,  true,  false, true,  true,  true },
    { 19, "IQ1_S",   false, true,  true,  false, false, true,  true,  true },
    { 20, "IQ4_NL",  false, false, false, true,  false, true,  false, false},
    { 21, "IQ3_S",   false, true,  true,  true,  false, true,  true,  true },
    { 22, "IQ2_S",   false, true,  true,  false, false, true,  true,  true },
    { 23, "IQ4_XS",  false, true,  true,  true,  true,  true,  true,  true },
    { 29, "IQ1_M",   false, false, false, false, false, true,  true,  true },
    { 30, "BF16",    true,  false, false, false, false, false, false, false},
    { 39, "MXFP4",   false, false, false, false, false, false, false, false},
    { 42, "Q2_0",    false, false, true,  false, false, true,  true,  true },
}};

inline constexpr const GgufQuantProps* find_quant_props(int ggml_type) noexcept {
    for (const auto& q : kGlimmerQuantTable) {
        if (q.id == ggml_type) return &q;
    }
    return nullptr;
}

inline constexpr std::string_view gguf_quant_name(int ggml_type) noexcept {
    const auto* p = find_quant_props(ggml_type);
    return p ? p->name : std::string_view{"UNKNOWN"};
}

inline constexpr bool is_dense_i8_tc_type(int ggml_type, Backend backend = Backend::cuda) noexcept {
    const auto* p = find_quant_props(ggml_type);
    if (!p) return false;
    return (backend == Backend::hip) ? p->is_dense_i8_tc_hip : p->is_dense_i8_tc_cuda;
}

inline constexpr bool is_known_nc_type(int ggml_type) noexcept {
    return find_quant_props(ggml_type) != nullptr;
}

inline constexpr bool is_fp8_deq_ok(int ggml_type) noexcept {
    const auto* p = find_quant_props(ggml_type);
    return p ? p->is_fp8_deq_ok : false;
}

inline constexpr bool is_nc_dequant_ok(int ggml_type) noexcept {
    const auto* p = find_quant_props(ggml_type);
    return p ? p->is_nc_dequant_ok : false;
}

inline constexpr bool is_tc16_quant(int ggml_type) noexcept {
    const auto* p = find_quant_props(ggml_type);
    return p ? p->is_tc16 : false;
}

inline constexpr bool is_native_mmvq_quant(int ggml_type) noexcept {
    const auto* p = find_quant_props(ggml_type);
    return p ? p->is_native_mmvq : false;
}

inline constexpr bool is_iq_quant(int ggml_type) noexcept {
    const auto* p = find_quant_props(ggml_type);
    return p ? p->is_iq : false;
}

inline constexpr bool is_float_quant(int ggml_type) noexcept {
    const auto* p = find_quant_props(ggml_type);
    return p ? p->is_float : false;
}

enum class ProjectionKernel : std::uint8_t {
    Unsupported,
    CublasF32,
    CublasF16,
    CublasBf16,
    Tc16Q4KSplitK,
    Tc16Wide,
    Tc16PerType,
    Tc16Ext,
    DenseI8TcMmvq,
    Sm61Dp4aT16,
    Sm61Dp4aPrefill,
    Int8TcPrefill,
    Fp8LtPrefill,
    NcDequantBf16Prefill,
    NcDequantFp32Prefill,
    NativeMmvq,
    IqMmvq,
    NcDp4aCached,
    NcDp4aSliced,
    NativeMmvqSliced,
};

struct ProjectionRequest {
    int ggml_type = 12;
    int K = 4096;
    int N = 4096;
    int T = 1;
    bool input_is_bf16 = false;     // true for bf16_taps path, false for f32 path
    bool aligned_16 = true;
    bool aligned_4 = true;
    bool has_kv_part_o = true;
    bool has_pf_scratch = true;
    bool nc_tiled_ok = true;        // true when scratch holds >= N or >= 16*K for fp8_deq_ok types
    bool fp8_tile_ok = true;        // true when fp8 scratch holds at least a 16-row N tile
};

struct ProjectionRecipe {
    ProjectionKernel kernel = ProjectionKernel::Unsupported;
    ActBufFormat required_act = ActBufFormat::Invalid;
    bool consumes_q8_1 = false;
    bool uses_nc_img = false;
    bool uses_pf_q8 = false;
    bool uses_pdl = false;
    int slice_tokens = 0;           // 0 = unsliced, 6 = NcDp4aSliced, 8 = NativeMmvqSliced
};

enum class AttnKernel : std::uint8_t {
    Unsupported,
    FlashTcPrefillQ8TileAsync,
    FlashTcPrefill,
    FlashPrefillFp32,
    SplitTcS1,
    SplitS1,
    DirectWindow,
    BatchSplitS1,
    BatchDirectWindow,
};

struct AttentionRequest {
    KvMode kv_mode = KvMode::Fp16;
    int T = 1;
    bool is_batch = false;
    bool tree_active = false;
    bool has_kv_part_o = true;
    bool can_fuse_wo = true;
    int sw_win = 2048;
    int max_pos = 0;
    int n_head = 32;
    int n_kv = 2;
    int head_dim = 128;
};

struct AttentionRecipe {
    AttnKernel kernel = AttnKernel::Unsupported;
    KvMode kv_mode = KvMode::Fp16;
    bool is_batch = false;
    bool is_q5_0 = false;           // distinguishes Q5_0 vs Q4_0 template arg on identical kvq kernels
    bool uses_q8t_async = false;
    bool uses_tc_split = false;
    bool uses_fast_exp2 = false;
    bool fuse_s2_gate = false;      // unified across solo and batch decode
    bool uses_pdl = false;
    int splits = 1;
};

struct FusedLinearRequest {
    int T = 1;
    bool is_batch = false;
    int K = 4096;
    int N = 4096;
    int gate_type = 12;
    int up_type = 12;
    int q_type = 12;
    int k_type = 12;
    int v_type = 12;
    bool can_fuse_dn = true;
};

struct FusedLinearRecipe {
    bool fuse_ffn_gu = false;       // unified across solo and batch decode
    bool fuse_qkvg_q4k = false;     // unified across solo and batch decode
    bool uses_pdl = false;
};

class DispatchPlanner {
public:
    static constexpr int kDecodeTileMaxRows = 16;
    static constexpr int kMaxKvSplits = GlimmerRuntimeFlags::kMaxKvSplits;

    static constexpr bool allow_tc16(const DeviceProfile& dev,
                                     const GlimmerRuntimeFlags& flags) noexcept {
        return dev.backend == Backend::cuda && dev.sm_major >= 8 && !flags.no_tc16;
    }

    static constexpr bool allow_fp8_tc(const DeviceProfile& dev) noexcept {
        return dev.has_fp8_tc();
    }

    static constexpr bool allow_sm61_dp4a(const DeviceProfile& dev,
                                          const GlimmerRuntimeFlags& flags) noexcept {
        return flags.sm61_dp4a && dev.has_dp4a();
    }

    // PDL is hardware-eligible on Hopper/Blackwell CUDA (sm_90+) for decode/verify paths (T <= 16).
    static constexpr bool pdl_eligible(const DeviceProfile& dev, int T) noexcept {
        return dev.backend == Backend::cuda && dev.sm_major >= 9 && T >= 1 && T <= kDecodeTileMaxRows;
    }

    static constexpr bool head_geometry_ok(const AttentionRequest& req) noexcept {
        return req.n_head == 32 && req.n_kv == 2 && req.head_dim == 128;
    }

    static constexpr bool will_consume_q8_1(const DeviceProfile& dev,
                                            const GlimmerRuntimeFlags& flags,
                                            int ggml_type, int K, int T,
                                            bool aligned_4 = true) noexcept {
        if (T <= 0 || T > kDecodeTileMaxRows) return false;
        if (is_float_quant(ggml_type)) return false;
        if (is_native_mmvq_quant(ggml_type)) return true;
        if (allow_tc16(dev, flags) && T >= 4 && (ggml_type == 10 || ggml_type == 29) &&
            (K & 255) == 0 && aligned_4) {
            return true;
        }
        if (is_known_nc_type(ggml_type)) return false;
        return true;
    }

    static constexpr ProjectionRecipe select_projection(const DeviceProfile& dev,
                                                        const GlimmerRuntimeFlags& flags,
                                                        const ProjectionRequest& req) noexcept {
        ProjectionRecipe r{};
        if (req.T <= 0 || req.K <= 0 || req.N <= 0) return r;

        const int gt = req.ggml_type;
        if (!req.input_is_bf16 && is_float_quant(gt)) {
            if (gt == 0) { r.kernel = ProjectionKernel::CublasF32; return r; }
            if (gt == 1) { r.kernel = ProjectionKernel::CublasF16; r.required_act = ActBufFormat::Fp16; return r; }
            r.kernel = ProjectionKernel::CublasBf16;
            r.required_act = ActBufFormat::Bf16;
            return r;
        }

        if (!req.input_is_bf16 && allow_tc16(dev, flags) &&
            req.T >= 4 && req.T <= kDecodeTileMaxRows && is_tc16_quant(gt)) {
            r.consumes_q8_1 = true;
            r.uses_pdl = pdl_eligible(dev, req.T);
            if (gt == 12 && req.has_kv_part_o && flags.tc16_bm_mode == 0) {
                r.kernel = ProjectionKernel::Tc16Q4KSplitK;
                return r;
            }
            if (flags.tc16_bm_mode != 16 && (gt == 12 || gt == 13 || gt == 14 || gt == 8)) {
                r.kernel = ProjectionKernel::Tc16Wide;
                return r;
            }
            if (gt == 12 || gt == 13 || gt == 18 || gt == 21 || gt == 22 ||
                (gt == 8 && req.N <= 1024 && req.has_kv_part_o)) {
                r.kernel = ProjectionKernel::Tc16PerType;
                return r;
            }
            if (gt == 10 || gt == 29 || gt == 42 || gt == 16 || gt == 17 || gt == 19 || gt == 23) {
                r.kernel = ProjectionKernel::Tc16Ext;
                return r;
            }
            if (is_dense_i8_tc_type(gt, dev.backend)) {
                r.kernel = ProjectionKernel::DenseI8TcMmvq;
                return r;
            }
            r.kernel = ProjectionKernel::Tc16Ext;
            return r;
        }

        if (!req.input_is_bf16 && allow_sm61_dp4a(dev, flags) && gt == 12 &&
            (req.K & 255) == 0 && req.aligned_16 && req.T >= 2) {
            r.consumes_q8_1 = true;
            r.kernel = (req.T <= kDecodeTileMaxRows) ? ProjectionKernel::Sm61Dp4aT16
                                            : ProjectionKernel::Sm61Dp4aPrefill;
            return r;
        }

        if (!req.input_is_bf16 && flags.int8_prefill && req.has_pf_scratch &&
            dev.sm_major >= 8 && req.T > kDecodeTileMaxRows && is_dense_i8_tc_type(gt, dev.backend)) {
            r.kernel = ProjectionKernel::Int8TcPrefill;
            r.required_act = ActBufFormat::Fp16;
            r.uses_pf_q8 = true;
            return r;
        }

        // Single canonical prefill ladder shared by both f32 and bf16_taps paths.
        if (req.T > kDecodeTileMaxRows && is_known_nc_type(gt)) {
            if (!flags.bf16_prefill && allow_fp8_tc(dev) && is_fp8_deq_ok(gt) &&
                (req.K & 15) == 0 && (req.N & 15) == 0 && req.fp8_tile_ok) {
                r.kernel = ProjectionKernel::Fp8LtPrefill;
                r.required_act = ActBufFormat::Fp8;
                return r;
            }
            if (is_nc_dequant_ok(gt) && req.nc_tiled_ok) {
                r.kernel = dev.has_bf16_tc() ? ProjectionKernel::NcDequantBf16Prefill
                                             : ProjectionKernel::NcDequantFp32Prefill;
                r.required_act = ActBufFormat::Bf16;
                return r;
            }
        }

        if (!req.input_is_bf16 && is_native_mmvq_quant(gt) && req.T <= kDecodeTileMaxRows) {
            r.consumes_q8_1 = true;
            r.uses_pdl = pdl_eligible(dev, req.T);
            if (req.T <= 8) {
                r.kernel = is_iq_quant(gt) ? ProjectionKernel::IqMmvq : ProjectionKernel::NativeMmvq;
            } else {
                r.kernel = is_iq_quant(gt) ? ProjectionKernel::IqMmvq : ProjectionKernel::NativeMmvqSliced;
                r.slice_tokens = 8;
            }
            return r;
        }

        if (is_known_nc_type(gt)) {
            r.required_act = ActBufFormat::Bf16;
            if (req.T <= 6) {
                r.kernel = ProjectionKernel::NcDp4aCached;
                r.uses_nc_img = true;
            } else {
                r.kernel = ProjectionKernel::NcDp4aSliced;
                r.slice_tokens = 6;
            }
            return r;
        }

        r.kernel = ProjectionKernel::NativeMmvqSliced;
        r.consumes_q8_1 = true;
        r.slice_tokens = 8;
        return r;
    }

    // Single canonical attention recipe:
    // 1. Resolves Q5_0 vs Q4_0 prefill drift (both gate async Q8-tile prefill on
    //    flags.kvq_tc_split && flags.pf_kvq_q8tile).
    // 2. Unifies fuse_s2_gate across solo and batch decode.
    static constexpr AttentionRecipe select_attention(const DeviceProfile& dev,
                                                      const GlimmerRuntimeFlags& flags,
                                                      const AttentionRequest& req) noexcept {
        AttentionRecipe r{};
        r.kv_mode = req.kv_mode;
        r.is_batch = req.is_batch;
        r.is_q5_0 = (req.kv_mode == KvMode::Q5_0);
        r.uses_fast_exp2 = flags.fast_exp2;

        if (req.T <= 0) return r;

        if (req.is_batch) {
            if (req.kv_mode == KvMode::Q5_0 || req.kv_mode == KvMode::Q4_0) {
                // Batch policy rejects Q5_0/Q4_0 multi-slot caches.
                r.kernel = AttnKernel::Unsupported;
                return r;
            }
            const int eff_len = (req.sw_win > 0)
                ? std::min(req.max_pos + 1, req.sw_win)
                : (req.max_pos + 1);
            const int swa_sp = (flags.kv_splits_t16 > 0) ? std::min(flags.kv_splits_t16, 16) : 16;
            const int max_sp = (req.sw_win > 0 && req.sw_win <= 2048)
                ? swa_sp
                : std::min(flags.kv_splits_t1, kMaxKvSplits);
            const int splits = std::max(1, std::min(max_sp, (eff_len + 127) / 128));
            const bool do_split = flags.kv_split && req.has_kv_part_o &&
                                  eff_len >= 128 && splits > 1 &&
                                  req.T >= 1 && req.T <= kDecodeTileMaxRows &&
                                  head_geometry_ok(req);
            if (do_split) {
                r.kernel = AttnKernel::BatchSplitS1;
                r.splits = splits;
                // Unified with solo decode: fuse S2+gate when enabled and wo consumes Q8_1.
                r.fuse_s2_gate = flags.fuse_s2_gate && req.can_fuse_wo;
                r.uses_pdl = pdl_eligible(dev, req.T);
            } else {
                r.kernel = AttnKernel::BatchDirectWindow;
                r.splits = 1;
                r.uses_pdl = pdl_eligible(dev, req.T);
            }
            return r;
        }

        const bool geom = head_geometry_ok(req);
        const bool is_kvq = (req.kv_mode == KvMode::Q5_0 || req.kv_mode == KvMode::Q4_0);

        if (req.T > kDecodeTileMaxRows && geom) {
            if (dev.sm_major >= 8) {
                // Canonical rule shared across Q5_0 and Q4_0 (resolves L2054 vs L2121 drift).
                bool use_q8t = false;
                if (req.kv_mode == KvMode::Q8_0) {
                    use_q8t = flags.pf_q8_q8tile;
                } else if (is_kvq) {
                    use_q8t = flags.kvq_tc_split && flags.pf_kvq_q8tile;
                } else {
                    use_q8t = flags.pf_q8tile;
                }
                r.uses_q8t_async = use_q8t;
                r.kernel = use_q8t ? AttnKernel::FlashTcPrefillQ8TileAsync
                                   : AttnKernel::FlashTcPrefill;
                return r;
            }
            if (req.kv_mode == KvMode::Fp16 || flags.kv_flash_fp32) {
                r.kernel = AttnKernel::FlashPrefillFp32;
                return r;
            }
        }

        if (flags.kv_split && req.has_kv_part_o && req.T >= 1 && req.T <= kDecodeTileMaxRows && geom) {
            const bool allow_tree_tc = (req.kv_mode != KvMode::Fp16) || !req.tree_active;
            const bool use_tc = flags.kv_tc_split && allow_tree_tc &&
                                (!is_kvq || flags.kvq_tc_split) &&
                                dev.sm_major >= 8 && req.T >= 4;
            const int denom = std::max(1, req.n_kv * ((req.T + 7) / 8));
            const int base_s16 = (flags.kv_splits_t16 > 0)
                ? flags.kv_splits_t16
                : (use_tc && dev.sm_count > 0
                       ? std::max(1, std::min(kMaxKvSplits, dev.sm_count / denom))
                       : 32);
            const int splits = (req.T == 1)
                ? flags.kv_splits_t1
                : ((req.sw_win > 0 && req.sw_win <= 2048) ? std::min(base_s16, 16) : base_s16);

            r.uses_tc_split = use_tc;
            r.splits = splits;
            r.kernel = use_tc ? AttnKernel::SplitTcS1 : AttnKernel::SplitS1;
            r.fuse_s2_gate = flags.fuse_s2_gate && req.can_fuse_wo &&
                             (!is_kvq || flags.kvq_fuse_s2_gate);
            r.uses_pdl = pdl_eligible(dev, req.T);
            return r;
        }

        r.kernel = AttnKernel::DirectWindow;
        r.splits = 1;
        r.uses_pdl = pdl_eligible(dev, req.T);
        return r;
    }

    // Unified Q4_K multi-GEMM and fused FFN gate/up eligibility for both solo and batch decode.
    static constexpr FusedLinearRecipe select_fused_linear(const DeviceProfile& dev,
                                                           const GlimmerRuntimeFlags& flags,
                                                           const FusedLinearRequest& req) noexcept {
        FusedLinearRecipe r{};
        if (!allow_tc16(dev, flags) || req.T < 4 || req.T > kDecodeTileMaxRows) {
            return r;
        }
        r.fuse_qkvg_q4k = (req.q_type == 12 && req.k_type == 12 &&
                           req.v_type == 12 && req.gate_type == 12);
        r.fuse_ffn_gu = flags.fuse_ffn_gu && req.can_fuse_dn &&
                        req.gate_type == 12 && req.up_type == 12 &&
                        (req.K & 255) == 0 && (req.N & 31) == 0;
        r.uses_pdl = (r.fuse_qkvg_q4k || r.fuse_ffn_gu) && pdl_eligible(dev, req.T);
        return r;
    }
};

} // namespace strata::glimmer
