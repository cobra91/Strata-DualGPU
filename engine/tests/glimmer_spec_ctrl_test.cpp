#undef NDEBUG
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <vector>

#include "glimmer_spec_ctrl.hpp"

namespace {

using namespace strata::glimmer::spec;

// Deterministic target token at position p (independent of history for easy oracle checks).
int32_t target_tok_at(int abs_pos, int vocab) {
    return static_cast<int32_t>((abs_pos * 17 + 5) % vocab);
}

void write_peaked_row(float* out, int vocab, int32_t peak_tok, float peak_val = 12.0f) {
    for (int i = 0; i < vocab; ++i) out[i] = -2.0f;
    out[peak_tok] = peak_val;
}

void test_greedy_ties_signed_zero_and_nonfinite() {
    // Ties across arbitrary vocab sizes strictly pick lowest token index.
    for (int vocab : {2, 31, 32, 255, 256, 257, 1025}) {
        std::vector<float> row(static_cast<size_t>(vocab), -10.0f);
        row[0] = 3.5f;
        row[static_cast<size_t>(vocab - 1)] = 3.5f;
        const GreedyRow g0 = reduce_greedy_row(row.data(), vocab);
        assert(!g0.nonfinite && g0.id == 0 && g0.score == 3.5f);

        std::fill(row.begin(), row.end(), -10.0f);
        const int first_tie = vocab / 3;
        row[static_cast<size_t>(first_tie)] = 7.25f;
        row[static_cast<size_t>(vocab - 1)] = 7.25f;
        const GreedyRow g1 = reduce_greedy_row(row.data(), vocab);
        assert(!g1.nonfinite && g1.id == first_tie && g1.score == 7.25f);
    }

    // Signed zero: -0.0f == +0.0f in IEEE 754, lowest index always wins.
    const float neg0 = -0.0f;
    const float pos0 = +0.0f;
    for (int vocab : {2, 300, 900}) {
        std::vector<float> row(static_cast<size_t>(vocab), -1.0f);
        const int i_lo = vocab > 100 ? 17 : 0;
        const int i_hi = vocab - 1;
        row[static_cast<size_t>(i_lo)] = neg0;
        row[static_cast<size_t>(i_hi)] = pos0;
        const GreedyRow a = reduce_greedy_row(row.data(), vocab);
        assert(!a.nonfinite && a.id == i_lo);

        row[static_cast<size_t>(i_lo)] = pos0;
        row[static_cast<size_t>(i_hi)] = neg0;
        const GreedyRow b = reduce_greedy_row(row.data(), vocab);
        assert(!b.nonfinite && b.id == i_lo);
    }

    // All -FLT_MAX row.
    std::vector<float> flt_min(513, -std::numeric_limits<float>::max());
    const GreedyRow m = reduce_greedy_row(flt_min.data(), 513);
    assert(!m.nonfinite && m.id == 0);

    // Nonfinite poisoning for NaN, +Inf, -Inf at any index.
    constexpr int vocab = 128;
    for (float bad : {std::numeric_limits<float>::quiet_NaN(),
                      std::numeric_limits<float>::infinity(),
                      -std::numeric_limits<float>::infinity()}) {
        for (int idx : {0, 1, 63, 127}) {
            std::vector<float> row(static_cast<size_t>(vocab), 0.5f);
            row[12] = 100.0f;
            row[static_cast<size_t>(idx)] = bad;
            const GreedyRow g = reduce_greedy_row(row.data(), vocab);
            assert(g.nonfinite == 1 && g.id == -1);
            bool nf = false;
            std::mt19937_64 rng(7);
            SamplingConfig greedy;
            assert(sample_row_deterministic(row.data(), vocab, greedy, rng, &nf) == -1 && nf);
        }
    }

    // verify_prefix_simple stops at nonfinite without consuming RNG past miss/stop.
    std::vector<float> scores(3 * vocab, 0.0f);
    scores[0 * vocab + 5] = 4.0f;
    scores[1 * vocab + 7] = 4.0f;
    scores[1 * vocab + 99] = std::numeric_limits<float>::quiet_NaN();
    scores[2 * vocab + 9] = 4.0f;
    std::mt19937_64 rng(123);
    const std::mt19937_64 rng_before = rng;
    SamplingConfig sc;
    const VerifiedPrefix vp = verify_prefix_simple({1, 5, 7, 9}, scores.data(), vocab, sc, {0, 1}, rng);
    assert(vp.keep == 2 && vp.pending == -1 && vp.saw_nonfinite);
    assert(rng == rng_before);
}

void test_variable_m_suffix_verify_parity() {
    constexpr int vocab = 64;
    constexpr int max_ctx = 160;
    constexpr int max_tokens = 45;
    std::vector<int32_t> expected(static_cast<size_t>(max_tokens));
    expected[0] = 3;
    for (int i = 1; i < max_tokens; ++i) {
        expected[static_cast<size_t>(i)] = target_tok_at(i - 1, vocab);
    }

    // Compare M = 1, 4, 8, 16, 32 with both perfect and partially wrong drafters.
    for (int m : {1, 4, 8, 16, 32}) {
        for (int draft_mode = 0; draft_mode < 3; ++draft_mode) {
            auto logit_fn = [&](int abs_p, int32_t /*prev*/, float* row, int v) {
                write_peaked_row(row, v, target_tok_at(abs_p, v));
            };
            auto draft_fn = [&](int32_t anchor, int pos, int max_nodes,
                                std::vector<int32_t>& ids,
                                std::vector<std::vector<DraftCand>>& alts) {
                ids.resize(static_cast<size_t>(max_nodes));
                alts.clear();
                ids[0] = anchor;
                for (int i = 1; i < max_nodes; ++i) {
                    const int32_t gold = target_tok_at(pos + i - 1, vocab);
                    if (draft_mode == 0) {
                        // Perfect drafter: full accept + bonus every round.
                        ids[static_cast<size_t>(i)] = gold;
                    } else if (draft_mode == 1) {
                        // Reject at halfway point.
                        ids[static_cast<size_t>(i)] = (i == std::max(1, max_nodes / 2)) ? ((gold + 1) % vocab) : gold;
                    } else {
                        // Always reject at position 1.
                        ids[static_cast<size_t>(i)] = (i == 1) ? ((gold + 3) % vocab) : gold;
                    }
                }
            };
            CpuFakeAdapter adapter(vocab, m, max_ctx, -1, -1, logit_fn, draft_fn);
            ControllerConfig cc;
            cc.max_verify_rows = m;
            cc.verify_mode = VerifyMode::Greedy;
            SpeculativeController ctrl(adapter, cc);
            std::vector<int32_t> out;
            ControllerStats stats;
            const int end_pos = ctrl.run_generation({1, 2}, 0, expected[0], max_tokens, out, stats);
            assert(out == expected);
            assert(end_pos == max_tokens - 1);
            assert(stats.generated_tokens == max_tokens);
            if (m == 1) {
                assert(stats.plain_rounds == max_tokens - 1);
                assert(adapter.verify_calls == 0);
            } else {
                assert(adapter.verify_calls > 0);
                if (draft_mode == 0) {
                    assert(stats.drafts_accepted == stats.drafts_offered);
                    // With M=32 and 44 tokens to generate, at most 2 verify rounds suffice.
                    if (m == 32) assert(stats.rounds <= 3);
                } else if (draft_mode == 2) {
                    assert(stats.drafts_accepted == 0);
                }
            }
        }
    }
}

void test_markov_tree16_and_tree32_compaction() {
    constexpr int vocab = 64;
    constexpr int max_ctx = 128;

    for (int m : {16, 32}) {
        // Primary chain misses at depth 1; alternate child at node 2 matches target!
        std::vector<int32_t> main_draft(static_cast<size_t>(m), 0);
        for (int i = 0; i < m; ++i) main_draft[static_cast<size_t>(i)] = i + 1;
        std::vector<std::vector<DraftCand>> alts(2);
        alts[0] = {{41, 0.9f, 0.4f}, {42, 0.8f, 0.3f}};
        alts[1] = {{51, 0.9f, 0.4f}, {52, 0.8f, 0.3f}};
        const DraftTree tree = DraftTree::make_branching_tree(main_draft, alts, vocab, 2, m);
        assert(tree.n_nodes == m);
        assert(tree.is_valid());
        assert(!tree.is_chain);
        // node 0=root, node 1=main[1] (parent 0), node 2=alt 41 (parent 0),
        // node 3=main[2] (parent 1), node 4=alt 51 (parent 1).
        assert(tree.parent[1] == 0 && tree.token_ids[1] == 2);
        assert(tree.parent[2] == 0 && tree.token_ids[2] == 41);
        assert(tree.parent[3] == 1 && tree.token_ids[3] == 3);
        assert(tree.parent[4] == 1 && tree.token_ids[4] == 51);

        // Case A: root predicts 41 (alt branch node 2), node 2 predicts bonus 19.
        std::vector<int32_t> ver_alt(static_cast<size_t>(m), 0);
        ver_alt[0] = 41;
        ver_alt[2] = 19;
        const TreeWalkResult w_alt = walk_tree(tree, ver_alt.data());
        assert(w_alt.accepted == 1 && w_alt.path_len == 2);
        assert(w_alt.path[0] == 0 && w_alt.path[1] == 2);
        assert(w_alt.bonus_token == 19);
        assert(w_alt.committed_tokens.size() == 2);
        assert(w_alt.committed_tokens[0] == 41 && w_alt.committed_tokens[1] == 19);

        // Case B: root predicts 2 (node 1), node 1 predicts alt 51 (node 4), node 4 predicts bonus 27.
        std::vector<int32_t> ver_d2(static_cast<size_t>(m), 0);
        ver_d2[0] = 2;
        ver_d2[1] = 51;
        ver_d2[4] = 27;
        const TreeWalkResult w_d2 = walk_tree(tree, ver_d2.data());
        assert(w_d2.accepted == 2 && w_d2.path_len == 3);
        assert(w_d2.path[0] == 0 && w_d2.path[1] == 1 && w_d2.path[2] == 4);
        assert(w_d2.bonus_token == 27);
        for (size_t i = 0; i < w_d2.path.size(); ++i) {
            assert(w_d2.path[i] >= static_cast<int32_t>(i));
        }
        // In-place compaction preserves exact selected rows.
        std::vector<int32_t> rows(static_cast<size_t>(m) * 2);
        for (int i = 0; i < m; ++i) {
            rows[static_cast<size_t>(i) * 2] = i * 10;
            rows[static_cast<size_t>(i) * 2 + 1] = i * 10 + 1;
        }
        compact_rows_inplace(rows.data(), 2, w_d2.path);
        assert(rows[0] == 0 && rows[1] == 1);
        assert(rows[2] == 10 && rows[3] == 11);
        assert(rows[4] == 40 && rows[5] == 41);

        // Full multi-round controller run with Markov tree drafting picking the alt branch!
        auto logit_fn = [&](int abs_p, int32_t /*prev*/, float* row, int v) {
            write_peaked_row(row, v, target_tok_at(abs_p, v));
        };
        auto draft_fn = [&](int32_t anchor, int pos, int max_nodes,
                            std::vector<int32_t>& ids,
                            std::vector<std::vector<DraftCand>>& out_alts) {
            ids.resize(static_cast<size_t>(max_nodes));
            out_alts.assign(2, {});
            ids[0] = anchor;
            for (int i = 1; i < max_nodes; ++i) {
                const int32_t gold = target_tok_at(pos + i - 1, vocab);
                ids[static_cast<size_t>(i)] = (i == 1) ? ((gold + 7) % vocab) : gold;
            }
            out_alts[0] = {{target_tok_at(pos, vocab), 1.0f, 0.5f}};
            out_alts[1] = {{target_tok_at(pos + 1, vocab), 1.0f, 0.5f}};
        };
        CpuFakeAdapter adapter(vocab, m, max_ctx, -1, -1, logit_fn, draft_fn);
        ControllerConfig cc;
        cc.max_verify_rows = m;
        cc.enable_tree = true;
        cc.tree_branch_levels = 2;
        cc.verify_mode = VerifyMode::Greedy;
        SpeculativeController ctrl(adapter, cc);
        std::vector<int32_t> out;
        ControllerStats stats;
        ctrl.run_generation({5}, 0, 9, 25, out, stats);
        assert(stats.tree_rounds > 0);
        assert(adapter.compact_calls > 0);
        assert(out[0] == 9);
        for (int i = 1; i < 25; ++i) {
            assert(out[static_cast<size_t>(i)] == target_tok_at(i - 1, vocab));
        }
        // Alt branch at node 2 matched on every round, so KV slot at pos 1 was compacted to node 2.
        assert(stats.drafts_accepted >= stats.tree_rounds);
    }
}

void test_exact_ze_and_leviathan_parity() {
    constexpr int vocab = 12;
    constexpr int max_ctx = 64;
    constexpr int max_tokens = 20;

    // Exact-ZE: M=1 plain decode and M=16 speculative decode MUST produce bit-exact token sequence!
    auto stochastic_logits = [&](int abs_p, int32_t /*prev*/, float* row, int v) {
        for (int i = 0; i < v; ++i) {
            row[i] = 0.7f * std::sin(static_cast<float>(abs_p * 3 + i * 2));
        }
    };
    auto noisy_draft = [&](int32_t anchor, int pos, int max_nodes,
                           std::vector<int32_t>& ids,
                           std::vector<std::vector<DraftCand>>& alts) {
        ids.resize(static_cast<size_t>(max_nodes));
        alts.clear();
        ids[0] = anchor;
        for (int i = 1; i < max_nodes; ++i) {
            ids[static_cast<size_t>(i)] = (pos + i) % vocab;
        }
    };

    SamplingConfig sc;
    sc.temperature = 0.85f;
    sc.top_k = 6;
    sc.top_p = 0.9f;
    sc.min_p = 0.05f;
    sc.seed = 0xCAFE1234ULL;

    std::vector<int32_t> out_m1, out_m16, out_m32;
    ControllerStats st1, st16, st32;
    {
        CpuFakeAdapter a(vocab, 1, max_ctx, -1, -1, stochastic_logits, noisy_draft);
        ControllerConfig cc{1, false, 0, VerifyMode::ExactZe, true, sc};
        SpeculativeController c(a, cc);
        c.run_generation({1}, 0, 2, max_tokens, out_m1, st1);
    }
    {
        CpuFakeAdapter a(vocab, 16, max_ctx, -1, -1, stochastic_logits, noisy_draft);
        ControllerConfig cc{16, true, 2, VerifyMode::ExactZe, true, sc};
        SpeculativeController c(a, cc);
        c.run_generation({1}, 0, 2, max_tokens, out_m16, st16);
    }
    {
        CpuFakeAdapter a(vocab, 32, max_ctx, -1, -1, stochastic_logits, noisy_draft);
        ControllerConfig cc{32, true, 2, VerifyMode::ExactZe, true, sc};
        SpeculativeController c(a, cc);
        c.run_generation({1}, 0, 2, max_tokens, out_m32, st32);
    }
    assert(out_m1 == out_m16);
    assert(out_m1 == out_m32);

    // Leviathan exactness check: when q == p, accept rate is 100%; when q != p, empirical
    // marginal distribution matches target p closely across 4000 trials.
    std::vector<float> logits = {1.5f, 0.8f, 0.1f, -0.5f};
    SamplingConfig lsc;
    lsc.temperature = 1.0f;
    lsc.top_k = 4;
    lsc.top_p = 1.0f;
    lsc.min_p = 0.0f;

    // Exact target probabilities via softmax.
    double sum = 0.0;
    std::vector<double> target_p(4, 0.0);
    for (int i = 0; i < 4; ++i) sum += (target_p[i] = std::exp(logits[i] - logits[0]));
    for (int i = 0; i < 4; ++i) target_p[i] /= sum;

    // Exact q == p -> must accept 100% of proposals.
    std::vector<DraftCand> exact_q;
    for (int i = 0; i < 4; ++i) {
        exact_q.push_back({i, logits[i], static_cast<float>(target_p[i])});
    }
    std::mt19937_64 rng_exact(999);
    for (int t = 0; t < 200; ++t) {
        bool acc = false, nf = false;
        const int32_t d = t % 4;
        const int32_t got = verify_row_leviathan(logits.data(), 4, lsc, d, &exact_q, rng_exact, &acc, &nf);
        assert(!nf && acc && got == d);
    }

    // Skewed q != p -> empirical distribution must converge to target_p.
    std::vector<DraftCand> skewed_q = {
        {0, 0.0f, 0.1f},
        {1, 0.0f, 0.1f},
        {2, 0.0f, 0.3f},
        {3, 0.0f, 0.5f},
    };
    std::discrete_distribution<int> q_dist({0.1, 0.1, 0.3, 0.5});
    std::mt19937_64 rng_lev(2026);
    std::vector<int> counts(4, 0);
    constexpr int kTrials = 8000;
    for (int t = 0; t < kTrials; ++t) {
        const int32_t d = q_dist(rng_lev);
        bool acc = false, nf = false;
        const int32_t got = verify_row_leviathan(logits.data(), 4, lsc, d, &skewed_q, rng_lev, &acc, &nf);
        assert(!nf && got >= 0 && got < 4);
        ++counts[static_cast<size_t>(got)];
    }
    for (int i = 0; i < 4; ++i) {
        const double emp = static_cast<double>(counts[static_cast<size_t>(i)]) / kTrials;
        assert(std::abs(emp - target_p[static_cast<size_t>(i)]) < 0.03);
    }
}

void test_sliding_penalty_window_and_prompt_flag() {
    constexpr int vocab = 16;
    SamplingConfig cfg;
    cfg.penalty_repeat = 2.0f;
    cfg.penalty_freq = 0.5f;
    cfg.penalty_present = 1.0f;
    cfg.penalty_last_n = 3;
    cfg.penalty_counts_prompt = false;

    SlidingPenaltyWindow win;
    win.init_from_prompt({2, 3, 4}, cfg, vocab);
    assert(win.active());
    // penalty_counts_prompt = false -> only last prompt token (4) counted.
    assert(win.count_of(2) == 0 && win.count_of(3) == 0 && win.count_of(4) == 1);

    win.push_token(4);
    win.push_token(5);
    assert(win.count_of(4) == 2 && win.count_of(5) == 1);
    win.push_token(6);  // evicts oldest 4
    assert(win.count_of(4) == 1 && win.count_of(5) == 1 && win.count_of(6) == 1);

    // Verify exact logit arithmetic on positive and negative logits.
    std::vector<float> logits(vocab, 0.0f);
    logits[4] = 4.0f;   // positive: 4.0 / 2.0 - (1*0.5 + 1.0) = 0.5
    logits[5] = -2.0f;  // negative: -2.0 * 2.0 - (1*0.5 + 1.0) = -5.5
    win.apply_to_row(logits.data(), vocab);
    assert(std::abs(logits[4] - 0.5f) < 1e-6f);
    assert(std::abs(logits[5] - (-5.5f)) < 1e-6f);

    // Speculative row penalty matches committed push without mutating window.
    std::vector<int32_t> draft = {99, 5, 5};
    std::vector<float> spec_logits(vocab, 1.0f);
    win.apply_speculative_row(1, draft.data(), static_cast<int>(draft.size()), spec_logits.data(), vocab);
    // After pushing draft[1]=5 and evicting 4: counts are {5:2, 6:1}.
    // token 5: 1.0 / 2.0 - (2*0.5 + 1.0) = -1.5; token 4: untouched = 1.0.
    assert(std::abs(spec_logits[5] - (-1.5f)) < 1e-6f);
    assert(std::abs(spec_logits[4] - 1.0f) < 1e-6f);
    assert(win.count_of(4) == 1 && win.count_of(5) == 1);

    // penalty_counts_prompt = true counts the entire prompt.
    cfg.penalty_counts_prompt = true;
    cfg.penalty_last_n = -1;
    win.init_from_prompt({2, 2, 3}, cfg, vocab);
    assert(win.count_of(2) == 2 && win.count_of(3) == 1);

    // Sparse entry builder produces exact (row, token_id, count) tuples.
    std::vector<SparsePenaltyEntry> entries;
    win.build_sparse_entries(10, 2, draft.data(), entries);
    assert(!entries.empty());
    bool saw_r11_tok5_cnt1 = false;
    for (const auto& e : entries) {
        if (e.row == 11 && e.token_id == 5 && e.count == 1) saw_r11_tok5_cnt1 = true;
    }
    assert(saw_r11_tok5_cnt1);
}

void test_eos_eot_and_ignore_eos() {
    constexpr int vocab = 16;
    constexpr int max_ctx = 64;

    // EOS at position 3 (token 0 is valid EOT id!).
    auto logit_fn = [&](int abs_p, int32_t /*prev*/, float* row, int v) {
        write_peaked_row(row, v, abs_p == 3 ? 0 : (abs_p + 2) % v);
    };
    auto perfect_draft = [&](int32_t anchor, int pos, int max_nodes,
                             std::vector<int32_t>& ids,
                             std::vector<std::vector<DraftCand>>& alts) {
        ids.resize(static_cast<size_t>(max_nodes));
        alts.clear();
        ids[0] = anchor;
        for (int i = 1; i < max_nodes; ++i) {
            const int p = pos + i - 1;
            ids[static_cast<size_t>(i)] = p == 3 ? 0 : (p + 2) % vocab;
        }
    };

    // With eot_id = 0, generation stops immediately after emitting token 0.
    {
        CpuFakeAdapter a(vocab, 8, max_ctx, -1, 0, logit_fn, perfect_draft);
        ControllerConfig cc;
        cc.max_verify_rows = 8;
        SpeculativeController ctrl(a, cc);
        std::vector<int32_t> out;
        ControllerStats st;
        ctrl.run_generation({1}, 0, 7, 15, out, st);
        assert(st.hit_stop_token);
        assert(out.back() == 0);
        assert(out.size() == 5);  // initial + abs_p 0,1,2,3
    }

    // With ignore_eos = true, token 0 does NOT stop generation.
    {
        CpuFakeAdapter a(vocab, 8, max_ctx, -1, 0, logit_fn, perfect_draft);
        ControllerConfig cc;
        cc.max_verify_rows = 8;
        cc.sampling.ignore_eos = true;
        SpeculativeController ctrl(a, cc);
        std::vector<int32_t> out;
        ControllerStats st;
        ctrl.run_generation({1}, 0, 7, 15, out, st);
        assert(!st.hit_stop_token);
        assert(out.size() == 15);
    }
}

void test_draft_budget_and_nonfinite_stop() {
    assert(draft_tokens_budget(15, 10, 100) == 9);
    assert(draft_tokens_budget(15, 100, 4) == 3);
    assert(draft_tokens_budget(15, 1, 100) == 0);
    assert(draft_tokens_budget(0, 10, 100) == 0);

    // Nonfinite logit at verify row 2 stops cleanly after committing accepted rows 1.
    constexpr int vocab = 16;
    auto nf_logits = [&](int abs_p, int32_t /*prev*/, float* row, int v) {
        write_peaked_row(row, v, (abs_p + 1) % v);
        if (abs_p == 2) row[5] = std::numeric_limits<float>::quiet_NaN();
    };
    auto perfect_draft = [&](int32_t anchor, int pos, int max_nodes,
                             std::vector<int32_t>& ids,
                             std::vector<std::vector<DraftCand>>& alts) {
        ids.resize(static_cast<size_t>(max_nodes));
        alts.clear();
        ids[0] = anchor;
        for (int i = 1; i < max_nodes; ++i) ids[static_cast<size_t>(i)] = (pos + i) % vocab;
    };
    CpuFakeAdapter a(vocab, 8, 64, -1, -1, nf_logits, perfect_draft);
    ControllerConfig cc;
    cc.max_verify_rows = 8;
    SpeculativeController ctrl(a, cc);
    std::vector<int32_t> out;
    ControllerStats st;
    ctrl.run_generation({1}, 0, 0, 10, out, st);
    assert(st.nonfinite_stops == 1);
    assert(out.size() == 3);  // anchor 0 + abs_p 0 (->1), abs_p 1 (->2); stops at abs_p 2 NaN
    assert(out[0] == 0 && out[1] == 1 && out[2] == 2);
}

}  // namespace

int main() {
    test_greedy_ties_signed_zero_and_nonfinite();
    test_variable_m_suffix_verify_parity();
    test_markov_tree16_and_tree32_compaction();
    test_exact_ze_and_leviathan_parity();
    test_sliding_penalty_window_and_prompt_flag();
    test_eos_eot_and_ignore_eos();
    test_draft_budget_and_nonfinite_stop();
    std::puts("glimmer_spec_ctrl_test: all checks passed");
    return 0;
}
