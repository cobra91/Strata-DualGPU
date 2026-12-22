#undef NDEBUG
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

#include "glimmer_kv_ledger.hpp"

namespace {

using namespace strata::glimmer::kv;

std::vector<int32_t> make_seq(int n, int32_t base = 10) {
    std::vector<int32_t> v(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) v[static_cast<size_t>(i)] = base + i;
    return v;
}

void test_swa_wrap_boundaries() {
    // Exact boundary cases around ring_cap=2048, win=2048: 2047/2048/2049/2559/2560/4096.
    KvLedgerConfig cfg;
    cfg.max_context = 8192;
    cfg.max_batch = 1;
    cfg.slot_global_cap = 8192;
    cfg.target_swa_ring_cap = 2048;
    cfg.target_sw_win = 2048;
    KvPrefixLedger ledger(cfg);

    const std::vector<int32_t> p4096 = make_seq(4096, 1);

    auto check_pos = [&](int64_t len, int64_t expected_oldest) {
        WriteTicket tk = ledger.begin_write(0, 0, len, true);
        std::vector<int32_t> sub(p4096.begin(), p4096.begin() + static_cast<std::ptrdiff_t>(len));
        ledger.commit_write(tk, sub, len, true);
        assert(ledger.target_swa_oldest() == expected_oldest);
        assert(ledger.kv_valid_end() == len);
        assert(!ledger.kv_corrupted());
        assert(ledger.check_invariants().ok);
    };

    check_pos(2047, 0);
    check_pos(2048, 0);
    check_pos(2049, 1);
    check_pos(2559, 511);
    check_pos(2560, 512);
    check_pos(4096, 2048);

    // Resume check at oldest boundary: pos0=4095 needs earliest=2048 >= 2048 (OK);
    // pos0=4094 needs earliest=2047 < 2048 (REJECTED).
    const std::vector<int32_t> tail = {900, 901};
    const ResumePlan ok = ledger.plan_resume(0, tail, 4, true, 4095, false, true);
    assert(!ok.rejected && ok.start_pos == 4095);
    const ResumePlan bad = ledger.plan_resume(0, tail, 4, true, 4094, false, true);
    assert(bad.rejected);

    // Prefix reuse when cached prefix is evicted from SWA ring drops cached to 0.
    const std::vector<int32_t> short_same(p4096.begin(), p4096.begin() + 500);
    const ResumePlan evicted = ledger.plan_resume(0, short_same, 4, true, -1, false, true);
    assert(!evicted.rejected && evicted.cached_tokens == 0 && evicted.needs_full_rebuild);

    // Prefix reuse near head (pos 4090) keeps full match because earliest=2043? Wait:
    // For pos=4090, earliest = 4090 + 1 - 2048 = 2043 < 2048 -> evicted!
    // Whereas for len=4096, pos=4095 has earliest = 4095 + 1 - 2048 = 2048 >= 2048 -> valid!
    std::vector<int32_t> p4097 = p4096;
    p4097.push_back(7777);
    const ResumePlan still_live = ledger.plan_resume(0, p4097, 4, true, -1, false, true);
    assert(!still_live.rejected && still_live.cached_tokens == 4096 && still_live.reused_prefix);

    // Check explicit swa_pos_available helper on all key boundaries.
    assert(swa_pos_available(2047, 0, 2048));
    assert(swa_pos_available(2048, 0, 2048));
    assert(swa_pos_available(2048, 1, 2048));
    assert(!swa_pos_available(2047, 1, 2048));
    assert(swa_pos_available(2559, 512, 2048));
    assert(!swa_pos_available(2558, 512, 2048));
}

void test_draft_kv_ring_and_rewind() {
    KvLedgerConfig cfg;
    cfg.max_context = 4096;
    cfg.max_batch = 1;
    cfg.slot_global_cap = 4096;
    cfg.target_swa_ring_cap = 2048;
    cfg.target_sw_win = 2048;
    cfg.draft_kv_ring_cap = 1024;
    cfg.draft_sw_win = 512;
    cfg.draft_block_size = 16;
    cfg.draft_enabled = true;

    KvPrefixLedger ledger(cfg);
    auto prompt = make_seq(600, 1);
    WriteTicket tk = ledger.begin_write(0, 0, 600, true, true, 16);
    ledger.note_draft_skipped_taps(200);
    ledger.note_draft_write(200, 400);
    ledger.commit_write(tk, prompt, 600, true);
    assert(ledger.draft_ring().valid_from == 200);
    assert(ledger.draft_ring().written == 600);
    assert(ledger.draft_ring().oldest == 0);
    assert(ledger.check_invariants().ok);

    // Query whose draft window starts at 600 + 16 - 512 = 104 < valid_from (200) -> cannot reuse!
    auto p2 = prompt;
    p2.push_back(999);
    const ResumePlan rp_miss = ledger.plan_resume(0, p2, 8, true, -1, true, true);
    assert(!rp_miss.rejected && rp_miss.cached_tokens == 0);

    // Speculative write past ring_cap=1024 evicts old rows even when rejected.
    ledger.note_draft_write(1024, 16);
    assert(ledger.draft_ring().oldest == 16);
    assert(ledger.draft_ring().required_oldest(0, 100, 512, 1024) == 16);
    assert(ledger.check_invariants().ok);

    // Dirty draft ring forces rebuild when use_draft=true, still allows target-only reuse.
    ledger.mark_draft_dirty();
    auto p_long = make_seq(1200, 1);
    const ResumePlan rp_dirty = ledger.plan_resume(0, p_long, 8, true, -1, true, true);
    assert(rp_dirty.cached_tokens == 0 && rp_dirty.cleared_draft_ring);

    // Rewind check matching DraftSpan::rewind.
    DraftRingState ds;
    ds.end = 500;
    ds.record_write(1200, 1024);  // oldest = 176
    assert(ds.rewind_prefix(400, 800, 512, 1024) == 400);
    assert(ds.rewind_prefix(400, 500, 512, 1024) == 0);  // earliest=0 < 176 -> reset
    assert(ds.written == 0 && ds.end == 0);
}

void test_checkpoints_and_multimodal_prefix() {
    // Multimodal common_prefix_multimodal checks -1 image spans strictly (including NaN rejection).
    const std::vector<int32_t> cached_ids = {1, -1, -1, 2, 3};
    const std::vector<int32_t> same_ids = {1, -1, -1, 2, 3};
    const std::vector<float> rows_a = {1.0f, 2.0f, 3.0f, 4.0f};
    std::vector<float> rows_b = {1.0f, 2.0f, 3.0f, 4.0f};
    assert(common_prefix_multimodal(cached_ids, same_ids, rows_a, rows_b, 2) == 5);
    assert(skipped_embeddings(same_ids, 4, 2) == 4);

    rows_b[3] = std::numeric_limits<float>::quiet_NaN();
    assert(common_prefix_multimodal(cached_ids, same_ids, rows_a, rows_b, 2) == 1);

    // Checkpoint capture before wrap and restore for a short prefix.
    KvLedgerConfig cfg;
    cfg.max_context = 4096;
    cfg.max_batch = 1;
    cfg.slot_global_cap = 4096;
    cfg.target_swa_ring_cap = 2048;
    cfg.target_sw_win = 2048;
    KvPrefixLedger ledger(cfg);

    std::vector<uint8_t> saved_prewrap;
    std::vector<uint8_t> live_ring = {10, 20, 30, 40};
    auto transfer = [&](uint8_t* buf, bool save) {
        if (save) std::copy(live_ring.begin(), live_ring.end(), buf);
        else std::copy(buf, buf + live_ring.size(), live_ring.begin());
    };

    // Write up to 2000 (pre-wrap with chunk=128 -> 2000 + 128 > 2048).
    auto p2000 = make_seq(2000, 1);
    WriteTicket tk1 = ledger.begin_write(0, 0, 2000, true);
    ledger.commit_write(tk1, p2000, 2000, true);
    assert(ledger.save_checkpoint(0, false, live_ring.size(), 128, transfer));
    assert(ledger.slot_state(0).checkpoints.first_end() == 2000);

    // Mutate ring and wrap past 2048 -> oldest becomes 512.
    live_ring = {99, 98, 97, 96};
    auto p2560 = make_seq(2560, 1);
    WriteTicket tk2 = ledger.begin_write(0, 2000, 560, true);
    ledger.commit_write(tk2, p2560, 2560, true);
    assert(ledger.target_swa_oldest() == 512);

    // Restore short match=500 -> uses pre-wrap snapshot and restores oldest=0 & bytes!
    const size_t restored = ledger.restore_checkpoint(0, 500, transfer);
    assert(restored == 500);
    assert(ledger.target_swa_oldest() == 0);
    assert(live_ring[0] == 10 && live_ring[3] == 40);

    // Truncating checkpoints prevents resurrecting a divergent branch snapshot.
    saved_prewrap.clear();
    auto p2600 = make_seq(2600, 1);
    WriteTicket tk3 = ledger.begin_write(0, 0, 2600, true);
    ledger.commit_write(tk3, p2600, 2600, true);
    assert(ledger.slot_state(0).checkpoints.first_end() == 0);
    assert(ledger.check_invariants().ok);
}

void test_cancel_rollback_and_recovery() {
    KvLedgerConfig cfg;
    cfg.max_context = 4096;
    cfg.max_batch = 2;
    cfg.slot_global_cap = 2048;
    cfg.target_swa_ring_cap = 2048;
    cfg.target_sw_win = 2048;
    KvPrefixLedger ledger(cfg);

    auto p100 = make_seq(100, 5);
    WriteTicket tk = ledger.begin_write(0, 0, 100, true);
    assert(ledger.kv_corrupted());  // latched while write is in flight
    ledger.rollback_write(tk);
    assert(ledger.kv_corrupted());
    assert(ledger.kv_valid_end() == 0);
    assert(ledger.solo_cached_prompt().empty());

    // Any pos0 > 0 write or resume is strictly rejected while corrupted.
    bool threw = false;
    try {
        (void)ledger.begin_write(0, 10, 5, true);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    assert(threw);
    const ResumePlan rej = ledger.plan_resume(0, p100, 8, true, 10, false, true);
    assert(rej.rejected);

    // Safe recovery at pos0 = 0 clears kv_corrupted latch.
    WriteTicket rec = ledger.begin_write(0, 0, 100, true);
    ledger.commit_write(rec, p100, 100, true);
    assert(!ledger.kv_corrupted());
    assert(ledger.kv_valid_end() == 100);
    assert(ledger.check_invariants().ok);
}

void test_solo_batch_collision_and_cow_fork() {
    KvLedgerConfig cfg;
    cfg.max_context = 4096;
    cfg.max_batch = 4;
    cfg.slot_global_cap = 1024;
    cfg.target_swa_ring_cap = 1024;
    cfg.target_sw_win = 1024;
    KvPrefixLedger ledger(cfg);

    // Populate batch slots 1 and 2.
    auto p1 = make_seq(64, 100);
    auto p2 = make_seq(64, 200);
    WriteTicket t1 = ledger.begin_write(1, 0, 64, false);
    ledger.commit_write(t1, p1, 64, true);
    WriteTicket t2 = ledger.begin_write(2, 0, 64, false);
    ledger.commit_write(t2, p2, 64, true);

    // Solo write up to 1500 overlaps slot 1 [1024, 2048), does NOT overlap slot 2 [2048, 3072).
    auto ps = make_seq(1500, 1);
    WriteTicket ts = ledger.begin_write(0, 0, 1500, true);
    ledger.commit_write(ts, ps, 1500, true);
    assert(ledger.slot_state(1).kv_corrupted);
    assert(!ledger.slot_state(2).kv_corrupted);
    assert(ledger.slot_state(2).pos == 64);
    assert(ledger.check_invariants().ok);

    // Batch decode on slot 2 detects solo overlap (1500 > 2*1024? No, 1500 <= 2048).
    // Extend solo to 2200 -> overlaps slot 2 on batch step -> invalidates solo!
    auto ps2 = make_seq(2200, 1);
    WriteTicket ts2 = ledger.begin_write(0, 0, 2200, true);
    ledger.commit_write(ts2, ps2, 2200, true);
    assert(ledger.slot_state(2).kv_corrupted);

    // Repopulate slot 0 and test cow_fork + mutation isolation across slots 0, 1, 2.
    auto base_prompt = make_seq(128, 50);
    WriteTicket tb = ledger.begin_write(0, 0, 128, false);
    ledger.commit_write(tb, base_prompt, 128, true);

    const uint64_t bid1 = ledger.cow_fork(0, 1, 128);
    assert(bid1 != 0);
    assert(ledger.shared_prefix_refcount(bid1) == 2);
    const uint64_t bid2 = ledger.cow_fork(0, 2, 128);
    assert(bid2 == bid1);  // reuses exact same immutable block
    assert(ledger.shared_prefix_refcount(bid1) == 3);
    assert(ledger.check_invariants().ok);

    // Append strictly at pos >= 128 on slot 1: MUST preserve sharing for all 3 slots!
    ledger.commit_batch_step({1}, {999}, {128});
    assert(ledger.shared_prefix_refcount(bid1) == 3);
    assert(ledger.slot_state(1).pos == 129);
    assert(ledger.slot_state(0).pos == 128);
    assert(ledger.slot_state(2).pos == 128);
    assert(ledger.check_invariants().ok);

    // Mutating slot 1 inside shared prefix (pos0=32 < 128) detaches ONLY slot 1!
    auto mod_p = base_prompt;
    mod_p[32] = 7777;
    WriteTicket tm = ledger.begin_write(1, 32, 96, false);
    ledger.commit_write(tm, mod_p, 128, true);
    assert(ledger.slot_shared_prefix(1) == 0);
    assert(ledger.shared_prefix_refcount(bid1) == 2);
    assert(ledger.slot_shared_prefix(0) == bid1);
    assert(ledger.slot_shared_prefix(2) == bid1);
    assert(ledger.slot_state(0).cached_prompt[32] == base_prompt[32]);
    assert(ledger.slot_state(2).cached_prompt[32] == base_prompt[32]);
    assert(ledger.check_invariants().ok);

    // Invalidating slot 0 and slot 2 drops refcount to 0 and frees the block cleanly.
    ledger.invalidate_slot(0);
    assert(ledger.shared_prefix_refcount(bid1) == 1);
    ledger.invalidate_slot(2);
    assert(ledger.shared_prefix_refcount(bid1) == 0);
    assert(ledger.active_shared_blocks() == 0);
    assert(ledger.check_invariants().ok);

    // Duplicate slot rejection in validate_batch_step.
    assert(!ledger.validate_batch_step({1, 1}, {128, 128}).ok);
}

void test_randomized_fuzz_oracle() {
    KvLedgerConfig cfg;
    cfg.max_context = 2048;
    cfg.max_batch = 4;
    cfg.slot_global_cap = 512;
    cfg.target_swa_ring_cap = 256;
    cfg.target_sw_win = 256;
    cfg.draft_kv_ring_cap = 128;
    cfg.draft_sw_win = 96;
    cfg.draft_block_size = 16;
    cfg.draft_enabled = true;

    KvPrefixLedger ledger(cfg);
    std::mt19937 rng(0x51A7A123u);
    std::uniform_int_distribution<int> op_dist(0, 8);
    std::uniform_int_distribution<int> slot_dist(0, cfg.max_batch - 1);
    std::uniform_int_distribution<int> len_dist(1, 200);
    std::uniform_int_distribution<int> tok_dist(0, 31);

    for (int step = 0; step < 3000; ++step) {
        const int op = op_dist(rng);
        if (op == 0) {
            // Solo write (commit or cancel).
            const int len = len_dist(rng) * 3;
            const int64_t clamped = std::min<int64_t>(len, cfg.max_context);
            std::vector<int32_t> prompt(static_cast<size_t>(clamped));
            for (auto& x : prompt) x = tok_dist(rng);
            const ResumePlan rp = ledger.plan_resume(0, prompt, 0, true, -1, (step & 1) != 0, true);
            if (!rp.rejected) {
                WriteTicket tk = ledger.begin_write(0, rp.start_pos, rp.fresh_tokens, true, true, 16);
                if (step % 5 == 0) {
                    ledger.rollback_write(tk);
                } else {
                    ledger.note_draft_write(rp.start_pos, rp.fresh_tokens);
                    ledger.commit_write(tk, prompt, static_cast<int64_t>(prompt.size()), true);
                }
            }
        } else if (op == 1 || op == 2) {
            // Batch slot prefill (commit or cancel).
            const int s = slot_dist(rng);
            const int len = len_dist(rng);
            std::vector<int32_t> prompt(static_cast<size_t>(len));
            for (auto& x : prompt) x = tok_dist(rng);
            const ResumePlan rp = ledger.plan_resume(s, prompt, 0, true, -1, false, false);
            if (!rp.rejected) {
                WriteTicket tk = ledger.begin_write(s, rp.start_pos, rp.fresh_tokens, false);
                if (step % 7 == 0) {
                    ledger.rollback_write(tk);
                } else {
                    ledger.commit_write(tk, prompt, static_cast<int64_t>(prompt.size()), true);
                }
            }
        } else if (op == 3) {
            // Batch decode step on valid slots with room.
            std::vector<int> active;
            std::vector<int32_t> toks;
            std::vector<int64_t> poss;
            for (int s = 0; s < cfg.max_batch; ++s) {
                const auto& st = ledger.slot_state(s);
                if (!st.kv_corrupted && st.pos >= 0 && st.pos < cfg.slot_global_cap && (rng() & 1)) {
                    active.push_back(s);
                    toks.push_back(tok_dist(rng));
                    poss.push_back(st.pos);
                }
            }
            if (!active.empty()) {
                assert(ledger.validate_batch_step(active, poss).ok);
                ledger.commit_batch_step(active, toks, poss);
            }
        } else if (op == 4) {
            // CoW fork between two distinct slots when source is valid and non-empty.
            const int src = slot_dist(rng);
            int dst = slot_dist(rng);
            if (dst == src) dst = (dst + 1) % cfg.max_batch;
            const auto& st = ledger.slot_state(src);
            if (!st.kv_corrupted && !st.cached_prompt.empty()) {
                const size_t fl = 1 + (rng() % st.cached_prompt.size());
                const uint64_t bid = ledger.cow_fork(src, dst, fl);
                assert(ledger.shared_prefix_refcount(bid) >= 2);
            }
        } else if (op == 5) {
            // Invalidate random slot or solo.
            if (rng() & 1) ledger.invalidate_slot(slot_dist(rng));
            else ledger.invalidate_solo();
        } else if (op == 6) {
            // Save checkpoint on random valid slot.
            const int s = slot_dist(rng);
            uint8_t dummy[8] = {1, 2, 3, 4, 5, 6, 7, 8};
            (void)ledger.save_checkpoint(s, (rng() & 1) != 0, sizeof(dummy), 16,
                                         [&](uint8_t* dst, bool save) {
                                             if (save) std::copy(dummy, dummy + 8, dst);
                                             else std::copy(dst, dst + 8, dummy);
                                         });
        } else if (op == 7) {
            // Explicit pos0 resume check against corrupted latch & SWA ring.
            const int s = slot_dist(rng);
            const auto& st = ledger.slot_state(s);
            const int64_t pos0 = rng() % (cfg.slot_global_cap + 1);
            const ResumePlan rp = ledger.plan_resume(s, {1, 2, 3}, 0, true, pos0, false, false);
            if (pos0 > 0 && (st.kv_corrupted || pos0 > st.pos)) {
                assert(rp.rejected);
            }
        } else {
            // Draft speculative write + dirty toggle.
            ledger.note_draft_write(rng() % cfg.max_context, 16);
            if (step % 3 == 0) ledger.mark_draft_dirty();
        }

        const PlanCheck inv = ledger.check_invariants();
        assert(inv.ok);
    }
}

}  // namespace

int main() {
    test_swa_wrap_boundaries();
    test_draft_kv_ring_and_rewind();
    test_checkpoints_and_multimodal_prefix();
    test_cancel_rollback_and_recovery();
    test_solo_batch_collision_and_cow_fork();
    test_randomized_fuzz_oracle();
    std::puts("glimmer_kv_ledger_test: all checks passed");
    return 0;
}
