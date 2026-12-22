#undef NDEBUG

#include "../src/glimmer/glimmer_workspace_layout.hpp"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>

namespace {

using namespace strata::glimmer;
using namespace strata::glimmer::layout;

WorkspaceLayoutConfig make_cfg(size_t verify_tokens, bool overlapped_draft = false) {
    WorkspaceLayoutConfig cfg;
    cfg.n_embd = 6656;
    cfg.n_ff = 19968;
    cfg.n_head = 32;
    cfg.n_kv = 2;
    cfg.head_dim = 128;
    cfg.vocab_size = 202048;
    cfg.max_chunk = 256;
    cfg.max_draft = 16;
    cfg.verify_tokens = verify_tokens;
    cfg.max_kv_splits = 128;
    cfg.max_batch = 1;
    cfg.target_layers_on_dev = 52;
    cfg.draft_layers = 5;
    cfg.slot_global_cap = 4096;
    cfg.slot_swa_cap = 2048;
    cfg.draft_kv_cap = 2048;
    cfg.kv_row_bytes = 512;
    cfg.max_k = 19968;
    cfg.nc_deq_bytes = 64ull * 1024ull * 1024ull;
    cfg.taps_bytes = 32ull * 1024ull * 1024ull;
    cfg.alignment = 256;
    cfg.is_tail = true;
    cfg.is_draft = true;
    cfg.need_kv_split = true;
    cfg.allow_logits_alias_res = true;
    cfg.allow_kv_part_o_alias_nc_deq = true;
    cfg.allow_df_ctx_alias_branch = true;
    cfg.overlapped_draft_stream = overlapped_draft;
    return cfg;
}

void test_overflow_and_alignment() {
    size_t out = 0;
    const size_t kMax = (std::numeric_limits<size_t>::max)();
    assert(!checked_add(kMax, 1u, out));
    assert(!checked_mul(kMax / 2u + 1u, 3u, out));
    assert(!checked_align_up(kMax, 256u, out));
    assert(!checked_align_up(128u, 3u, out)); // non-power-of-two rejected
    assert(checked_align_up(0u, 256u, out) && out == 0u);
    assert(checked_align_up(1u, 256u, out) && out == 256u);
    assert(checked_align_up(256u, 256u, out) && out == 256u);

    WorkspaceLayoutConfig bad = make_cfg(1);
    bad.vocab_size = kMax;
    WorkspaceLayoutPlan plan;
    std::string err;
    assert(!build_workspace_layout_plan(bad, plan, err));
}

void test_valid_layouts_m1_m16_m32() {
    for (size_t m : {size_t{1}, size_t{16}, size_t{32}}) {
        for (bool overlap : {false, true}) {
            WorkspaceLayoutPlan plan;
            std::string err;
            assert(build_workspace_layout_plan(make_cfg(m, overlap), plan, err));
            assert(plan.category_sum() == plan.total_bytes);
            assert(plan.category_bytes[static_cast<size_t>(WorkspaceCategory::TargetKv)] > 0u);
            assert(plan.category_bytes[static_cast<size_t>(WorkspaceCategory::ArenaA)] > 0u);
            assert(plan.category_bytes[static_cast<size_t>(WorkspaceCategory::ArenaB)] > 0u);
            assert(plan.verify_non_overlap(err, true));

            const auto* df_ctx = plan.find("df_ctx");
            const auto* branch = plan.find("branch");
            assert(df_ctx != nullptr && branch != nullptr);
            if (overlap) {
                assert(!df_ctx->aliased);
                assert(df_ctx->stream_id != branch->stream_id);
            } else {
                assert(df_ctx->aliased && df_ctx->alias_of == "branch");
            }
        }
    }

    // Verify M=32 with small res does NOT alias logits onto res.
    WorkspaceLayoutConfig small_res = make_cfg(32, false);
    small_res.max_chunk = 32; // res = 32*6656*4 = ~832 KiB < 32*202048*4 logits
    WorkspaceLayoutPlan p_small;
    std::string err;
    assert(build_workspace_layout_plan(small_res, p_small, err));
    const auto* logits = p_small.find("logits");
    assert(logits != nullptr && !logits->aliased);
    assert(p_small.category_bytes[static_cast<size_t>(WorkspaceCategory::Logits)] > 0u);
}

void test_intentional_alias_conflicts_caught() {
    // 1) logits -> res conflict under M=32 (size overflow AND live-range conflict).
    {
        WorkspaceLayoutPlan plan;
        std::string err;
        size_t off = 0;
        assert(plan.allocate("res", WorkspaceCategory::Res, 4096u,
                             0, phase::kAttentionProj, phase::kLmHead + 1, 1, 32, off, err));
        // Too large alias rejected immediately.
        assert(!plan.add_alias("logits_big", WorkspaceCategory::Logits, "res", 0u, 8192u,
                               0, phase::kLmHead, phase::kDFlashDraft, 1, 32, err));
        // Same-size alias while res is still live in kLmHead caught by verify_non_overlap.
        assert(plan.add_alias("logits", WorkspaceCategory::Logits, "res", 0u, 4096u,
                              0, phase::kLmHead, phase::kDFlashDraft, 1, 32, err));
        assert(!plan.verify_non_overlap(err, true));
        assert(err.find("logits") != std::string::npos && err.find("res") != std::string::npos);
    }

    // 2) kv_part_o -> nc_deq_scratch conflict under M=32 (overlapping token regime T=32).
    {
        WorkspaceLayoutPlan plan;
        std::string err;
        size_t off = 0;
        assert(plan.allocate("nc_deq_scratch", WorkspaceCategory::NcDeqScratch, 64u * 1024u * 1024u,
                             0, phase::kAttentionProj, phase::kPrefillTiledDeq + 1, 17, 1024, off, err));
        assert(plan.add_alias("kv_part_o", WorkspaceCategory::KvPartO, "nc_deq_scratch", 0u, 32u * 1024u * 1024u,
                              0, phase::kAttentionKv, phase::kAttentionOut, 1, 32, err));
        assert(!plan.verify_non_overlap(err, true));
        assert(err.find("kv_part_o") != std::string::npos &&
               err.find("nc_deq_scratch") != std::string::npos);
    }

    // 3) df_ctx -> branch conflict under overlapped side-stream DFlash (stream 1 vs stream 0).
    {
        WorkspaceLayoutPlan plan;
        std::string err;
        size_t off = 0;
        assert(plan.allocate("branch", WorkspaceCategory::ArenaB, 16u * 1024u * 1024u,
                             0, phase::kAttentionProj, phase::kFfnDown, 1, 1024, off, err));
        assert(plan.add_alias("df_ctx", WorkspaceCategory::DraftScratch, "branch", 0u, 4u * 1024u * 1024u,
                              1, phase::kTapIngest, phase::kDFlashDraft, 1, 1024, err));
        // Without a sync edge, cross-stream verifier MUST flag the alias conflict!
        assert(!plan.verify_non_overlap(err, true));
        assert(err.find("df_ctx") != std::string::npos && err.find("branch") != std::string::npos);
        // Adding explicit happens-before sync edge resolves the conflict cleanly.
        plan.sync_edges.push_back(StreamSyncEdge{0, phase::kFfnDown, 1, phase::kTapIngest});
        assert(plan.verify_non_overlap(err, true));
    }
}

void test_graph_cache_state_machine() {
    GraphCacheState cache(3, 4);
    GraphCacheKey k1{1, KvMode::Fp16, 2048, 1, cache.pointer_epoch, false, true, 0};

    // Initial lookup requests capture.
    assert(cache.begin_lookup(k1) == GraphLookupAction::Capture);
    // Single failure enters cooldown (NOT permanent latch!).
    cache.record_capture_failure(k1);
    assert(cache.find_entry(k1)->status == GraphEntryStatus::Cooldown);
    assert(cache.begin_lookup(k1) == GraphLookupAction::SkipCooldown);

    // Advance past cooldown (4 steps) -> retries capture and succeeds!
    cache.advance_step(4);
    assert(cache.begin_lookup(k1) == GraphLookupAction::Capture);
    const uint64_t gen1 = cache.record_capture_success(k1);
    assert(gen1 > 0u);
    assert(cache.begin_lookup(k1) == GraphLookupAction::UseCached);

    // Different bucket width, kv mode, ring cap, or batch size miss independently.
    GraphCacheKey k16 = k1;
    k16.bucket_width = 16;
    assert(cache.begin_lookup(k16) == GraphLookupAction::Capture);
    cache.record_capture_success(k16);
    assert(cache.ready_count() == 2u);

    GraphCacheKey kq8 = k1;
    kq8.kv_mode = KvMode::Q8_0;
    assert(cache.begin_lookup(kq8) == GraphLookupAction::Capture);

    // Launch failure invalidates handle and retries after cooldown.
    cache.record_launch_failure(k1);
    assert(cache.find_entry(k1)->status == GraphEntryStatus::Cooldown);
    assert(cache.ready_count() == 1u);

    // Pointer epoch bump invalidates all existing entries and rejects stale keys.
    cache.bump_pointer_epoch();
    assert(cache.ready_count() == 0u);
    assert(cache.begin_lookup(k16) == GraphLookupAction::SkipDisabled);

    GraphCacheKey k_new = k1;
    k_new.pointer_epoch = cache.pointer_epoch;
    assert(cache.begin_lookup(k_new) == GraphLookupAction::Capture);

    // Exhausting max_retries transitions to Disabled.
    for (int i = 0; i < 3; ++i) {
        cache.record_capture_failure(k_new);
        cache.advance_step(64);
    }
    assert(cache.find_entry(k_new)->status == GraphEntryStatus::Disabled);
    assert(cache.begin_lookup(k_new) == GraphLookupAction::SkipDisabled);
}

} // namespace

int main() {
    test_overflow_and_alignment();
    test_valid_layouts_m1_m16_m32();
    test_intentional_alias_conflicts_caught();
    test_graph_cache_state_machine();
    std::puts("glimmer_workspace_layout_test passed");
    return 0;
}
