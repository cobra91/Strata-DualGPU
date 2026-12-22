#undef NDEBUG
// Exhaustive pure-host tests for Glimmer DispatchPlanner and ActBufState coherence.

#include "glimmer_dispatch.hpp"

#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <string_view>

using strata::glimmer::ActBufAction;
using strata::glimmer::ActBufFormat;
using strata::glimmer::ActBufState;
using strata::glimmer::AttentionRecipe;
using strata::glimmer::AttentionRequest;
using strata::glimmer::AttnKernel;
using strata::glimmer::Backend;
using strata::glimmer::DeviceProfile;
using strata::glimmer::DispatchPlanner;
using strata::glimmer::FusedLinearRecipe;
using strata::glimmer::FusedLinearRequest;
using strata::glimmer::GlimmerRuntimeFlags;
using strata::glimmer::KvMode;
using strata::glimmer::ProjectionKernel;
using strata::glimmer::ProjectionRecipe;
using strata::glimmer::ProjectionRequest;
using strata::glimmer::TransitionResult;
using strata::glimmer::find_quant_props;
using strata::glimmer::gguf_quant_name;
using strata::glimmer::is_dense_i8_tc_type;
using strata::glimmer::is_float_quant;
using strata::glimmer::is_fp8_deq_ok;
using strata::glimmer::is_iq_quant;
using strata::glimmer::is_known_nc_type;
using strata::glimmer::is_native_mmvq_quant;
using strata::glimmer::is_nc_dequant_ok;
using strata::glimmer::is_tc16_quant;
using strata::glimmer::kGlimmerQuantTable;

static_assert(kGlimmerQuantTable.size() == 24, "expected all 24 nc_qtype_from_gguf entries");
static_assert(gguf_quant_name(12) == "Q4_K", "GGUF 12 must be Q4_K");
static_assert(gguf_quant_name(999) == "UNKNOWN", "unknown GGUF ID must report UNKNOWN");
static_assert(find_quant_props(999) == nullptr, "unknown GGUF ID must return nullptr");
static_assert(ActBufState{}.is_coherent(), "default ActBufState must be coherent");
static_assert(!ActBufState{true, false, false, ActBufFormat::Fp16}.is_coherent(),
              "q8_1_valid and x_f16_fmt cannot both be active");
static_assert(!ActBufState{false, true, false, ActBufFormat::Invalid}.is_coherent(),
              "nc_img_valid requires Bf16");
static_assert(!ActBufState{false, false, true, ActBufFormat::Bf16}.is_coherent(),
              "pf_q8_valid requires Fp16");

static DeviceProfile make_sm(int major, int minor, int sms) {
    DeviceProfile d;
    d.backend = Backend::cuda;
    d.sm_major = major;
    d.sm_minor = minor;
    d.sm_count = sms;
    d.memory_bus_width_bits = 256;
    d.warp_size = 32;
    d.total_vram_bytes = 24ull * DeviceProfile::kGiB;
    d.free_vram_bytes = 22ull * DeviceProfile::kGiB;
    d.can_map_host_memory = true;
    return d;
}

static void check_quant_table() {
    int fp8_count = 0;
    int nc_deq_count = 0;
    int float_count = 0;
    int non_float_count = 0;
    for (std::size_t i = 0; i < kGlimmerQuantTable.size(); ++i) {
        const auto& q = kGlimmerQuantTable[i];
        assert(!q.name.empty());
        assert(find_quant_props(q.id) == &q);
        assert(gguf_quant_name(q.id) == q.name);
        assert(is_known_nc_type(q.id));
        assert(is_fp8_deq_ok(q.id) == is_nc_dequant_ok(q.id));
        if (q.is_fp8_deq_ok) ++fp8_count;
        if (q.is_nc_dequant_ok) ++nc_deq_count;
        if (q.is_float) {
            ++float_count;
            assert(!q.is_iq && !q.is_native_mmvq && !q.is_tc16 && !q.is_fp8_deq_ok);
        } else {
            ++non_float_count;
        }
        if (q.is_iq) {
            assert(q.is_native_mmvq);
            assert(q.is_tc16);
        }
        // Unique IDs and names.
        for (std::size_t j = i + 1; j < kGlimmerQuantTable.size(); ++j) {
            assert(q.id != kGlimmerQuantTable[j].id);
            assert(q.name != kGlimmerQuantTable[j].name);
        }
    }
    assert(float_count == 3);
    assert(non_float_count == 21);
    assert(fp8_count == 15);
    assert(nc_deq_count == 15);

    // Spot-check key quant predicates matching glimmer_engine.cu and dense_i8_tc.cu.
    assert(is_float_quant(0) && is_float_quant(1) && is_float_quant(30));
    assert(!is_nc_dequant_ok(2) && !is_nc_dequant_ok(6)); // Q4_0 and Q5_0 fall back to DP4A in prefill
    assert(is_native_mmvq_quant(2) && is_native_mmvq_quant(6));
    assert(!is_dense_i8_tc_type(2, Backend::cuda));
    assert(is_dense_i8_tc_type(12, Backend::cuda) && is_dense_i8_tc_type(12, Backend::hip));
    assert(is_dense_i8_tc_type(10, Backend::cuda) && !is_dense_i8_tc_type(10, Backend::hip));
    assert(is_iq_quant(16) && is_iq_quant(23) && !is_iq_quant(29));
    assert(is_tc16_quant(29) && is_tc16_quant(42) && !is_tc16_quant(39));
}

static void check_4x5x24_matrix() {
    const std::array<KvMode, 4> kv_modes = {KvMode::Fp16, KvMode::Q8_0, KvMode::Q5_0, KvMode::Q4_0};
    const std::array<DeviceProfile, 5> sms = {
        make_sm(6, 1, 28),   // sm_61 Pascal
        make_sm(7, 5, 68),   // sm_75 Turing
        make_sm(8, 0, 108),  // sm_80 Ampere A100
        make_sm(8, 6, 82),   // sm_86 Ampere consumer
        make_sm(12, 0, 170), // sm_120 Blackwell
    };
    const std::array<int, 7> token_counts = {1, 4, 6, 8, 12, 16, 32};

    GlimmerRuntimeFlags flags;
    std::size_t cells = 0;

    for (KvMode kv : kv_modes) {
        for (const DeviceProfile& dev : sms) {
            for (const auto& q : kGlimmerQuantTable) {
                ++cells;
                for (int T : token_counts) {
                    ProjectionRequest preq;
                    preq.ggml_type = q.id;
                    preq.K = 4096;
                    preq.N = 4096;
                    preq.T = T;
                    const ProjectionRecipe pr = DispatchPlanner::select_projection(dev, flags, preq);
                    assert(pr.kernel != ProjectionKernel::Unsupported);

                    // PDL only on sm_90+ CUDA decode/verify paths (T <= 16).
                    const bool expect_pdl_cap = (dev.sm_major >= 9 && T <= 16);
                    if (!expect_pdl_cap) {
                        assert(!pr.uses_pdl);
                    }

                    // FP8 prefill only on sm_120 (among these 5 SMs) when fp8_deq_ok.
                    if (pr.kernel == ProjectionKernel::Fp8LtPrefill) {
                        assert(dev.sm_version() == 120);
                        assert(T > 16);
                        assert(q.is_fp8_deq_ok);
                        assert(pr.required_act == ActBufFormat::Fp8);
                    }

                    // BF16 vs FP32 NC dequant prefill matches sm_80+ boundary.
                    if (pr.kernel == ProjectionKernel::NcDequantBf16Prefill) {
                        assert(dev.sm_major >= 8);
                        assert(q.is_nc_dequant_ok);
                    }
                    if (pr.kernel == ProjectionKernel::NcDequantFp32Prefill) {
                        assert(dev.sm_major < 8);
                        assert(q.is_nc_dequant_ok);
                    }

                    // TC16 only on sm_80+.
                    if (pr.kernel == ProjectionKernel::Tc16Q4KSplitK ||
                        pr.kernel == ProjectionKernel::Tc16Wide ||
                        pr.kernel == ProjectionKernel::Tc16PerType ||
                        pr.kernel == ProjectionKernel::Tc16Ext ||
                        pr.kernel == ProjectionKernel::DenseI8TcMmvq) {
                        assert(dev.sm_major >= 8 && T >= 4 && T <= 16);
                        assert(pr.consumes_q8_1);
                        assert(pr.uses_pdl == expect_pdl_cap);
                    }

                    // Cached nc_act_img never used for T > 6.
                    if (pr.uses_nc_img) {
                        assert(T <= 6);
                        assert(pr.required_act == ActBufFormat::Bf16);
                    }

                    // Verify bf16_taps prefill parity with f32 prefill on the FP8/NC ladder.
                    if (T > 16 && !q.is_float && !(dev.sm_major >= 8 && flags.int8_prefill)) {
                        ProjectionRequest tap_req = preq;
                        tap_req.input_is_bf16 = true;
                        const ProjectionRecipe tap_pr = DispatchPlanner::select_projection(dev, flags, tap_req);
                        assert(tap_pr.kernel == pr.kernel);
                        assert(tap_pr.required_act == pr.required_act);
                    }

                    // Attention recipe checks for every (kv, dev, T).
                    AttentionRequest areq;
                    areq.kv_mode = kv;
                    areq.T = T;
                    areq.is_batch = false;
                    areq.max_pos = 1024;
                    const AttentionRecipe ar = DispatchPlanner::select_attention(dev, flags, areq);
                    assert(ar.kernel != AttnKernel::Unsupported);
                    assert(ar.kv_mode == kv);
                    assert(ar.is_q5_0 == (kv == KvMode::Q5_0));
                    if (T > 16) {
                        assert(!ar.uses_pdl);
                        if (dev.sm_major >= 8) {
                            assert(ar.kernel == AttnKernel::FlashTcPrefillQ8TileAsync ||
                                   ar.kernel == AttnKernel::FlashTcPrefill);
                        } else if (kv == KvMode::Fp16) {
                            assert(ar.kernel == AttnKernel::FlashPrefillFp32);
                        }
                    } else {
                        assert(ar.uses_pdl == (dev.sm_major >= 9));
                        assert(ar.splits >= 1 && ar.splits <= DispatchPlanner::kMaxKvSplits);
                    }
                }
            }
        }
    }
    assert(cells == 4u * 5u * 24u);

    // Check HIP disables CUDA TC16/FP8/PDL.
    DeviceProfile hip;
    hip.backend = Backend::hip;
    hip.sm_major = 11;
    hip.sm_minor = 0;
    hip.warp_size = 32;
    assert(!DispatchPlanner::allow_tc16(hip, flags));
    assert(!DispatchPlanner::allow_fp8_tc(hip));
    assert(!DispatchPlanner::pdl_eligible(hip, 1));

    // Check no_tc16 and sm61_dp4a and bf16_prefill and int8_prefill toggles.
    {
        const DeviceProfile sm61 = make_sm(6, 1, 28);
        const DeviceProfile sm120 = make_sm(12, 0, 170);

        GlimmerRuntimeFlags f_dp4a;
        f_dp4a.sm61_dp4a = true;
        ProjectionRequest q4k{12, 4096, 4096, 8};
        assert(DispatchPlanner::select_projection(sm61, f_dp4a, q4k).kernel == ProjectionKernel::Sm61Dp4aT16);
        q4k.T = 32;
        assert(DispatchPlanner::select_projection(sm61, f_dp4a, q4k).kernel == ProjectionKernel::Sm61Dp4aPrefill);

        GlimmerRuntimeFlags f_bf16;
        f_bf16.bf16_prefill = true;
        assert(DispatchPlanner::select_projection(sm120, f_bf16, q4k).kernel ==
               ProjectionKernel::NcDequantBf16Prefill);

        GlimmerRuntimeFlags f_i8;
        f_i8.int8_prefill = true;
        assert(DispatchPlanner::select_projection(sm120, f_i8, q4k).kernel ==
               ProjectionKernel::Int8TcPrefill);

        GlimmerRuntimeFlags f_notc;
        f_notc.no_tc16 = true;
        q4k.T = 8;
        assert(DispatchPlanner::select_projection(sm120, f_notc, q4k).kernel ==
               ProjectionKernel::NativeMmvq);
    }

    // Q4_K will_consume_q8_1 sanity checks.
    const DeviceProfile sm120 = make_sm(12, 0, 170);
    assert(!DispatchPlanner::will_consume_q8_1(sm120, flags, 0, 4096, 1));
    assert(!DispatchPlanner::will_consume_q8_1(sm120, flags, 12, 4096, 32));
    assert(DispatchPlanner::will_consume_q8_1(sm120, flags, 12, 4096, 8));
    assert(DispatchPlanner::will_consume_q8_1(sm120, flags, 10, 4096, 4, true));
    assert(!DispatchPlanner::will_consume_q8_1(sm120, flags, 10, 4096, 4, false));
    assert(!DispatchPlanner::will_consume_q8_1(sm120, flags, 10, 4096, 1, true));
}

static void check_q5_q4_drift_resolution() {
    const std::array<DeviceProfile, 5> sms = {
        make_sm(6, 1, 28),
        make_sm(7, 5, 68),
        make_sm(8, 0, 108),
        make_sm(8, 6, 82),
        make_sm(12, 0, 170),
    };
    const std::array<int, 5> ts = {1, 4, 8, 16, 64};

    for (const DeviceProfile& dev : sms) {
        for (int T : ts) {
            for (bool kvq_tc : {false, true}) {
                for (bool pf_q8t : {false, true}) {
                    for (bool kvq_s2 : {false, true}) {
                        for (bool s2 : {false, true}) {
                            for (bool can_wo : {false, true}) {
                                for (bool fexp : {false, true}) {
                                    GlimmerRuntimeFlags f;
                                    f.kvq_tc_split = kvq_tc;
                                    f.pf_kvq_q8tile = pf_q8t;
                                    f.kvq_fuse_s2_gate = kvq_s2;
                                    f.fuse_s2_gate = s2;
                                    f.fast_exp2 = fexp;

                                    AttentionRequest rq5;
                                    rq5.kv_mode = KvMode::Q5_0;
                                    rq5.T = T;
                                    rq5.can_fuse_wo = can_wo;

                                    AttentionRequest rq4 = rq5;
                                    rq4.kv_mode = KvMode::Q4_0;

                                    const AttentionRecipe r5 = DispatchPlanner::select_attention(dev, f, rq5);
                                    const AttentionRecipe r4 = DispatchPlanner::select_attention(dev, f, rq4);

                                    // Canonical invariant: Q5_0 and Q4_0 MUST dispatch identically except is_q5_0.
                                    assert(r5.kernel == r4.kernel);
                                    assert(r5.uses_q8t_async == r4.uses_q8t_async);
                                    assert(r5.uses_tc_split == r4.uses_tc_split);
                                    assert(r5.uses_fast_exp2 == r4.uses_fast_exp2);
                                    assert(r5.fuse_s2_gate == r4.fuse_s2_gate);
                                    assert(r5.uses_pdl == r4.uses_pdl);
                                    assert(r5.splits == r4.splits);
                                    assert(r5.is_q5_0 == true && r4.is_q5_0 == false);

                                    // Specifically verify the resolved prefill drift case:
                                    // kvq_tc_split=false + pf_kvq_q8tile=true must NOT enable q8t_async on either Q5_0 or Q4_0.
                                    if (T > 16 && dev.sm_major >= 8 && !kvq_tc && pf_q8t) {
                                        assert(!r5.uses_q8t_async && r5.kernel == AttnKernel::FlashTcPrefill);
                                        assert(!r4.uses_q8t_async && r4.kernel == AttnKernel::FlashTcPrefill);
                                    }
                                    if (T > 16 && dev.sm_major >= 8 && kvq_tc && pf_q8t) {
                                        assert(r5.uses_q8t_async && r5.kernel == AttnKernel::FlashTcPrefillQ8TileAsync);
                                        assert(r4.uses_q8t_async && r4.kernel == AttnKernel::FlashTcPrefillQ8TileAsync);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

static void check_batch_fusion_unification() {
    const DeviceProfile sm120 = make_sm(12, 0, 170);
    const DeviceProfile sm86 = make_sm(8, 6, 82);

    // Batch rejects Q5_0/Q4_0.
    for (KvMode kv : {KvMode::Q5_0, KvMode::Q4_0}) {
        AttentionRequest req;
        req.kv_mode = kv;
        req.T = 4;
        req.is_batch = true;
        req.max_pos = 1024;
        assert(DispatchPlanner::select_attention(sm120, GlimmerRuntimeFlags{}, req).kernel ==
               AttnKernel::Unsupported);
    }

    // Solo and batch agree on fuse_s2_gate for Fp16 and Q8_0 when split is active.
    for (const DeviceProfile& dev : {sm86, sm120}) {
        for (KvMode kv : {KvMode::Fp16, KvMode::Q8_0}) {
            for (bool s2_flag : {false, true}) {
                for (bool can_wo : {false, true}) {
                    GlimmerRuntimeFlags f;
                    f.fuse_s2_gate = s2_flag;

                    AttentionRequest solo;
                    solo.kv_mode = kv;
                    solo.T = 4;
                    solo.is_batch = false;
                    solo.max_pos = 1024;
                    solo.can_fuse_wo = can_wo;

                    AttentionRequest batch = solo;
                    batch.is_batch = true;

                    const AttentionRecipe rs = DispatchPlanner::select_attention(dev, f, solo);
                    const AttentionRecipe rb = DispatchPlanner::select_attention(dev, f, batch);
                    assert(rs.kernel == AttnKernel::SplitTcS1);
                    assert(rb.kernel == AttnKernel::BatchSplitS1);
                    assert(rs.fuse_s2_gate == rb.fuse_s2_gate);
                    assert(rb.fuse_s2_gate == (s2_flag && can_wo));
                    assert(rb.uses_pdl == (dev.sm_major >= 9));
                }
            }
        }
    }

    // Tree attention disables FP16 TC split-KV, keeps non-TC split-KV.
    {
        AttentionRequest tree_req;
        tree_req.kv_mode = KvMode::Fp16;
        tree_req.T = 8;
        tree_req.tree_active = true;
        const AttentionRecipe r = DispatchPlanner::select_attention(sm120, GlimmerRuntimeFlags{}, tree_req);
        assert(r.kernel == AttnKernel::SplitS1 && !r.uses_tc_split);
    }

    // Solo and batch agree on fuse_ffn_gu and fuse_qkvg_q4k.
    for (const DeviceProfile& dev : {sm86, sm120}) {
        for (int T : {1, 4, 8, 16, 32}) {
            for (bool ffn_flag : {false, true}) {
                for (bool can_dn : {false, true}) {
                    GlimmerRuntimeFlags f;
                    f.fuse_ffn_gu = ffn_flag;

                    FusedLinearRequest solo;
                    solo.T = T;
                    solo.is_batch = false;
                    solo.can_fuse_dn = can_dn;
                    FusedLinearRequest batch = solo;
                    batch.is_batch = true;

                    const FusedLinearRecipe rs = DispatchPlanner::select_fused_linear(dev, f, solo);
                    const FusedLinearRecipe rb = DispatchPlanner::select_fused_linear(dev, f, batch);
                    assert(rs.fuse_ffn_gu == rb.fuse_ffn_gu);
                    assert(rs.fuse_qkvg_q4k == rb.fuse_qkvg_q4k);
                    assert(rs.uses_pdl == rb.uses_pdl);
                    const bool expect_gu = (T >= 4 && T <= 16 && ffn_flag && can_dn);
                    assert(rb.fuse_ffn_gu == expect_gu);
                    assert(rb.fuse_qkvg_q4k == (T >= 4 && T <= 16));
                }
            }
        }
    }
}

static void check_act_buf_state_machine() {
    ActBufState s{};
    assert(s.is_coherent());

    // Valid Q8_1 flow.
    TransitionResult tr = s.apply(ActBufAction::QuantizeQ8_1, 4);
    assert(tr && tr.state().q8_1_valid && tr.state().x_f16_fmt == ActBufFormat::Invalid);
    assert(tr.state().apply(ActBufAction::ConsumeQ8_1, 4).ok);
    assert(!tr.state().apply(ActBufAction::ConsumeFp16, 4).ok);
    assert(!tr.state().apply(ActBufAction::ConsumeBf16, 4).ok);
    assert(!tr.state().apply(ActBufAction::ConsumeFp8, 4).ok);

    // Valid FP16 -> pf_q8 prefill flow.
    tr = s.apply(ActBufAction::WriteFp16, 32);
    assert(tr && tr.state().apply(ActBufAction::ConsumeFp16, 32).ok);
    assert(!tr.state().apply(ActBufAction::QuantizePfQ8, 8).ok); // T <= 16 rejected
    tr = tr.state().apply(ActBufAction::QuantizePfQ8, 32);
    assert(tr && tr.state().pf_q8_valid && tr.state().x_f16_fmt == ActBufFormat::Fp16);
    assert(tr.state().apply(ActBufAction::ConsumePfQ8, 32).ok);
    assert(tr.state().is_coherent());

    // Valid BF16 -> nc_img cached (T <= 6) and sliced (T > 6) flows.
    tr = s.apply(ActBufAction::WriteBf16, 6);
    assert(tr && tr.state().apply(ActBufAction::ConsumeBf16, 6).ok);
    assert(!tr.state().apply(ActBufAction::QuantizePfQ8, 32).ok); // needs Fp16
    assert(!tr.state().apply(ActBufAction::QuantizeNcImg, 8).ok); // T > 6 rejected
    assert(!tr.state().apply(ActBufAction::QuantizeNcImgSliced, 6).ok); // T <= 6 rejected
    tr = tr.state().apply(ActBufAction::QuantizeNcImg, 6);
    assert(tr && tr.state().nc_img_valid && tr.state().apply(ActBufAction::ConsumeNcImg, 6).ok);
    tr = tr.state().apply(ActBufAction::QuantizeNcImgSliced, 12);
    assert(tr && !tr.state().nc_img_valid && !tr.state().apply(ActBufAction::ConsumeNcImg, 12).ok);

    // Valid FP8 flow.
    tr = s.apply(ActBufAction::WriteFp8, 32);
    assert(tr && tr.state().apply(ActBufAction::ConsumeFp8, 32).ok);
    assert(!tr.state().apply(ActBufAction::ConsumeQ8_1, 32).ok);
    assert(!tr.state().apply(ActBufAction::QuantizeNcImg, 4).ok);

    // Fused epilogues establish q8_1_valid and clear all other views.
    for (ActBufAction act : {
             ActBufAction::FusedQkvgQ8_1,
             ActBufAction::FusedS2GateQ8_1,
             ActBufAction::FusedSwigluQ8_1
         }) {
        assert(!s.apply(act, 0).ok);
        assert(!s.apply(act, 17).ok);
        const TransitionResult fr = tr.state().apply(act, 8);
        assert(fr && fr.state().q8_1_valid && !fr.state().nc_img_valid &&
               !fr.state().pf_q8_valid && fr.state().x_f16_fmt == ActBufFormat::Invalid);
    }

    // Invalid direct mutations detected.
    const ActBufState bad_states[] = {
        {true, false, false, ActBufFormat::Fp16},
        {true, false, false, ActBufFormat::Bf16},
        {true, false, false, ActBufFormat::Fp8},
        {false, true, false, ActBufFormat::Invalid},
        {false, true, false, ActBufFormat::Fp16},
        {false, false, true, ActBufFormat::Invalid},
        {false, false, true, ActBufFormat::Bf16},
    };
    for (const ActBufState& bs : bad_states) {
        assert(!bs.is_coherent());
        const TransitionResult br = bs.apply(ActBufAction::InvalidateAll, 1);
        assert(!br && br.reason != nullptr && br.reason[0] != '\0');
    }

    // QuantizeQ8_1 rejects non-positive T; InvalidateAll resets cleanly from any coherent state.
    assert(!s.apply(ActBufAction::QuantizeQ8_1, 0).ok);
    const TransitionResult cleared = tr.state().apply(ActBufAction::InvalidateAll, 1);
    assert(cleared && cleared.state() == ActBufState{});
}

int main() {
    check_quant_table();
    check_4x5x24_matrix();
    check_q5_q4_drift_resolution();
    check_batch_fusion_unification();
    check_act_buf_state_machine();
    std::puts("glimmer_dispatch_test passed");
    return 0;
}
