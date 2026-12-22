#pragma once
// engine/src/glimmer/glimmer_engine.hpp - Inference engine interface for Muse-Glimmer 1.5 GGUF

#include "glimmer_config.hpp"
#include "glimmer_plan.hpp"
#include <cstdint>
#include <functional>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace strata::glimmer {

struct SampleOptions {
    float temperature = 0.0f;
    int top_k = 0;
    float top_p = 1.0f;
    float min_p = 0.0f;
    uint64_t seed = 0; // 0 is a sentinel selecting the engine's deterministic default seed (42).
    float penalty_repeat = 1.0f;
    float penalty_freq = 0.0f;
    float penalty_present = 0.0f;
    int penalty_last_n = 0; // 0 disables penalties; < 0 applies over the entire history window.
    int pen_from = -1;
    bool ignore_eos = false;
    bool penalties_active() const {
        return penalty_last_n != 0 &&
               (penalty_repeat != 1.0f || penalty_freq != 0.0f || penalty_present != 0.0f);
    }
};

struct RunStats {
    int prompt_tokens = 0;
    int cached_tokens = 0;
    int generated_tokens = 0;
    int rounds = 0;
    int drafts_accepted = 0;
    int drafts_offered = 0;
    double setup_s = 0.0;
    double pp_s = 0.0;
    double decode_s = 0.0;
    double wall_s = 0.0;
    double tok_s = 0.0;
};

struct BatchReq {
    int slot = 0;
    std::vector<int32_t> prompt_ids;
    int max_tokens = 128;
    SampleOptions opts;
    bool reuse_prefix = true;
};

struct BatchResult {
    int slot = 0;
    std::vector<int32_t> ids;
    RunStats stats;
};

#ifndef STRATA_USE_HIP
struct GlimmerEngineDiagnostics {
    int max_chunk = 0;
    int max_k = 0;
    int target_sw_win = 0;
    int target_swa_ring_cap = 0;
    int64_t target_swa_oldest = 0;
    int64_t kv_valid_end = 0;
    bool kv_corrupted = false;
    bool disable_tc16 = false;
    bool allow_tc16 = false;
    bool allow_sm61_dp4a = false;
    bool use_dflash_tree = false;
    bool use_kv_split = false;
    bool taps_bf16 = false;
    bool has_taps_bf16 = false;
    bool has_taps_f32 = false;
    bool has_kv_part_o = false;
    bool has_pf_scratch = false;
    bool sel_on_host = false;
    bool logits_aliased = false;
    bool kv_part_o_aliased = false;
    size_t model_vram_bytes = 0;
    size_t ws_alloc_bytes = 0;
    size_t itemized_sum_bytes = 0;
    size_t bytes_pf_scratch = 0;
    size_t bytes_taps = 0;
    size_t sel_bytes = 0;
    size_t host_mapped_bytes = 0;
    size_t nc_deq_elems = 0;
    int32_t tree_parent_2 = 0;
    int32_t tree_pos_2 = 0;
    uint16_t tree_mask_2 = 0;
};
#endif

class GlimmerEngine {
public:
    explicit GlimmerEngine(const GlimmerExecutionPlan& plan);
    explicit GlimmerEngine(const GlimmerLaunchConfig& cfg);
    static std::unique_ptr<GlimmerEngine> create(const GlimmerExecutionPlan& plan);
    ~GlimmerEngine();

    const GlimmerExecutionPlan& plan() const;
    const GlimmerConfig& config() const;
    const DFlashConfig& draft_config() const;
    int max_batch() const;
    int slot_capacity() const;
    size_t device_bytes(int dev) const;
    bool has_mmproj() const;
    const std::string& mmproj_path() const;
    int vision_image_size() const;
    int vision_patch_size() const;
    int vision_merge_size() const;

    // Prefill token IDs into the target KV cache starting at pos0 (no generation).
    // If on_chunk is provided, called after each chunk with (done, total); returning false invalidates cache and stops.
    void prefill_tokens(const int32_t* token_ids, int T, int pos0,
                        const std::function<bool(int done, int total)>& on_chunk = nullptr);

    // Inject projected [T, n_embd] float32 embeddings (e.g. from an external mtmd CPU vision reader)
    // directly into the target KV cache starting at pos0.
    // Returns false if cancelled by on_chunk (after invalidating cache), true otherwise.
    bool ingest_embeddings(const float* emb_f32, int T, int pos0,
                           const std::function<bool(int done, int total)>& on_chunk = nullptr);

    // Encode a PNG/JPEG/BMP image file on CPU/RAM using --mmproj and inject it into the KV cache.
    bool encode_and_ingest_image(const std::string& image_path, int pos0, int& out_tokens, std::string& err,
                                 const std::function<bool(int done, int total)>& on_chunk = nullptr);

    // Invalidate cached prompt prefix and mark explicit-position continuation invalid until a fresh pos0=0 write.
    void invalidate_cache();

    // Generate tokens from prompt_ids. If on_delta is provided, called with newly committed token IDs;
    // returning false from on_delta stops generation early. If on_prefill is provided, called after each
    // prefill chunk with (done, total, elapsed_ms); returning false cancels prefill cleanly.
    std::vector<int32_t> generate(const std::vector<int32_t>& prompt_ids, int max_tokens,
                                  const SampleOptions& opts, bool reuse_prefix,
                                  RunStats& stats,
                                  const std::function<bool(const std::vector<int32_t>&)>& on_delta = nullptr,
                                  int pos0_override = -1,
                                  const std::function<bool(int done, int total, double elapsed_ms)>& on_prefill = nullptr,
                                  const std::vector<int32_t>* penalty_prompt_override = nullptr);

    // Multi-request batch entry point (opt-in --batch N).
    std::vector<BatchResult> generate_batch(const std::vector<BatchReq>& reqs);

    struct BatchStepSlot {
        int slot = 0;
        int pos = 0;
        int32_t tok = 0;
        const SampleOptions* opts = nullptr;
        std::mt19937_64* rng = nullptr;
        const std::vector<int32_t>* pen_hist = nullptr;
    };

    // Prefill prompt_ids into an isolated batch slot (0..max_batch()-1) with per-slot prefix reuse.
    // Returns false if cancelled by on_chunk (slot is marked kv_corrupted until next full prefill).
    bool prefill_slot(int slot, const std::vector<int32_t>& prompt_ids, int max_tokens,
                      const SampleOptions& opts, bool reuse_prefix,
                      std::mt19937_64& rng, std::vector<int32_t>& pen_hist,
                      int32_t& out_first_tok, int& out_cached, int& out_fresh,
                      double& out_pp_ms,
                      const std::function<bool(int done, int total, double elapsed_ms)>& on_chunk = nullptr,
                      const std::vector<int32_t>* penalty_prompt_override = nullptr);

    // Run one lockstep decode step across active batch slots (sub-batched to the active decode tile width).
    void batch_decode_step(const std::vector<BatchStepSlot>& slots, std::vector<int32_t>& out_next);

#ifndef STRATA_USE_HIP
    // Typed public diagnostics and test hooks (keeps unit tests free of private-member probes).
    GlimmerEngineDiagnostics diagnostics(int dev = 0) const;
    std::vector<int32_t> slot_cached_prompt(int slot) const;
    bool slot_kv_corrupted(int slot) const;
    bool is_graph_ready(int bucket_width, int dev = 0) const;
    void forward_target_for_test(const int32_t* token_ids, int T, int pos0,
                                 bool compute_logits, bool capture_taps, bool allow_graph,
                                 int active_slot = 0);
    size_t kv_row_bytes_for_test() const;
    void zero_kv_slots_for_test();
    std::vector<uint8_t> read_kv_slot_bytes_for_test(int layer, int slot, bool is_v) const;
    std::vector<float> read_logits_for_test(int vocab_size) const;
    std::vector<int32_t> draft_propose_for_test(int32_t anchor_id, int df_pos);
    void set_eos_id_for_test(int32_t eos_id);
    bool will_consume_q8_1_for_test(int ggml_type, int K, int N, const void* ptr, int T) const;
    void project_for_test(int ggml_type, const void* d_ptr, int K, int N, size_t bytes,
                          const float* x_f32, float* y_f32, int T, bool reuse_q8_1,
                          bool* out_q8_1_valid = nullptr, bool* out_nc_img_valid = nullptr,
                          int* out_x_f16_fmt = nullptr);
    void verify_shared_act_disjoint_for_test() const;
    void set_nc_deq_elems_for_test(size_t elems);
    void* q8_1_buf_for_test() const;
    void* stream_for_test() const;
    void mark_q8_1_valid_for_test(int T);
    void verify_taps_bf16_compact_for_test() const;
    static void compute_swa_ring_caps_for_test(int max_ctx, int sw_win, int max_write_t,
                                               int& out_alloc_cap, int& out_ring_cap, bool tight);
#endif

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace strata::glimmer
