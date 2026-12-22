#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <string>
#include <string_view>

namespace strata::glimmer {

enum class KvMode { Fp16, Q8_0, Q5_0, Q4_0 };

enum class VisionGpuMode { Off, Stream2Slot, Resident };

enum class Backend : std::uint8_t { cuda, hip, metal, sycl, cpu };

inline constexpr const char* backend_name(Backend b) noexcept {
    switch (b) {
        case Backend::cuda: return "cuda";
        case Backend::hip: return "hip";
        case Backend::metal: return "metal";
        case Backend::sycl: return "sycl";
        case Backend::cpu: return "cpu";
    }
    return "unknown";
}

// Vocabulary aligned with strata::execution contracts, kept local to Glimmer.
enum class Acceptance : std::uint8_t { greedy };

enum class Quality : std::uint8_t { unchecked, bitwise, bounded_drift };

enum class Exactness : std::uint8_t { bit_exact, exact_lossless, unchecked };

enum class EvidenceKind : std::uint8_t { none, bitwise_parity, bounded_drift_gate };

enum class Placement : std::uint8_t { unspecified, all_gpu, hybrid };

enum class SelectorPlacement : std::uint8_t { Auto, Gpu, HostPinned };

enum class DraftDevicePref : std::uint8_t { Auto, Tail, Dev0 };

enum class SpecMode : std::uint8_t { Default, Ze };

struct ReferenceProfile {
    Backend backend = Backend::cuda;
    Placement placement = Placement::unspecified;
    std::uint64_t placement_id = 0;

    constexpr bool operator==(ReferenceProfile other) const noexcept {
        return backend == other.backend &&
               placement == other.placement &&
               placement_id == other.placement_id;
    }
};

struct NumericalContract {
    Quality quality = Quality::unchecked;
    Exactness exactness = Exactness::exact_lossless;
    std::uint64_t reference = 0;
    ReferenceProfile profile{};

    constexpr bool operator==(NumericalContract r) const noexcept {
        return quality == r.quality &&
               exactness == r.exactness &&
               reference == r.reference &&
               profile == r.profile;
    }

    // Glimmer accepts only 0-ULP bit-exact or exact lossless contracts.
    constexpr bool accepts(Backend backend, bool all_resident) const noexcept {
        if (quality == Quality::bounded_drift) {
            return false;
        }
        const Placement expected = all_resident ? Placement::all_gpu : Placement::hybrid;
        if (!reference && profile.placement == Placement::unspecified) {
            return !profile.placement_id && profile.backend == backend;
        }
        return profile.backend == backend &&
               profile.placement == expected &&
               (!reference || profile.placement_id != 0);
    }

    static constexpr NumericalContract stock(Backend backend, bool all_resident) noexcept {
        return {
            Quality::bitwise,
            Exactness::bit_exact,
            0,
            {backend, all_resident ? Placement::all_gpu : Placement::hybrid, 0},
        };
    }
};

struct HipOptions {
    int hot_layers = -1;
    int slots = 4;
    int chunk = 128;
    int draft_tokens = 4;
};

struct GlimmerLaunchConfig {
    std::string target_gguf;
    std::string draft_gguf;
    int gpus = 1;
    int max_context = 4096;
    KvMode kv_mode = KvMode::Fp16;
    bool elastic = false;
    int kv_init_tokens = 4096;
    std::string mmproj_path;
    bool mmproj_keep_ram = true;
    int image_cache_mib = 512;
    std::string image_cache_dir;
    int image_cache_disk_mib = 2048;
    int image_cache_disk_days = 30;
    int split_layer = 0;
    int max_batch = 1;
    HipOptions hip{};
    bool vision_gpu = false;
};

struct GlimmerTensorContract {
    std::string_view layer_prefix{"blk."};
    std::string_view dense_qkv_role{"attn_q.weight"};
    std::string_view ffn_gate_role{"ffn_gate.weight"};
    std::string_view ffn_up_role{"ffn_up.weight"};
    std::string_view ffn_down_role{"ffn_down.weight"};
    std::string_view tokenizer_kind{"gguf-bpe"};
    std::string_view container_format{"gguf"};

    constexpr bool valid() const noexcept {
        return !layer_prefix.empty() &&
               !dense_qkv_role.empty() &&
               !ffn_gate_role.empty() &&
               !ffn_up_role.empty() &&
               !ffn_down_role.empty() &&
               !tokenizer_kind.empty() &&
               !container_format.empty();
    }
};

struct GlimmerFamilyDescriptor {
    std::string_view arch_key{"muse-glimmer"};
    std::string_view arch_alias{"muse_glimmer"};
    std::string_view display_name{"Muse-Glimmer-1.5-30B"};
    int num_layers = 52;
    int swa_window = 2048;
    int default_max_context = 32768;
    int default_vocab_size = 202048;
    int kPatchTokenId = 200092;
    int kImageStartTokenId = 200080;
    int kImageEndTokenId = 200081;
    int default_image_size = 896;
    int default_patch_size = 14;
    int default_merge_size = 2;
    std::string_view default_drafter{"dflash2"};
    GlimmerTensorContract tensors{};

    constexpr bool valid() const noexcept {
        return !arch_key.empty() &&
               !arch_alias.empty() &&
               !display_name.empty() &&
               num_layers > 0 &&
               swa_window >= 0 &&
               default_max_context > 0 &&
               default_vocab_size > 0 &&
               kPatchTokenId >= 0 && kPatchTokenId < default_vocab_size &&
               kImageStartTokenId >= 0 && kImageStartTokenId < default_vocab_size &&
               kImageEndTokenId >= 0 && kImageEndTokenId < default_vocab_size &&
               kPatchTokenId != kImageStartTokenId &&
               kPatchTokenId != kImageEndTokenId &&
               kImageStartTokenId != kImageEndTokenId &&
               default_image_size > 0 &&
               default_patch_size > 0 &&
               default_merge_size > 0 &&
               !default_drafter.empty() &&
               tensors.valid();
    }
};

inline constexpr GlimmerFamilyDescriptor kMuseGlimmerDescriptor{};

struct DeviceProfile {
    Backend backend = Backend::cuda;
    int sm_major = 0;
    int sm_minor = 0;
    int sm_count = 0;
    int memory_bus_width_bits = 0;
    int warp_size = 32;
    int clock_khz = 0;
    std::uint64_t total_vram_bytes = 0;
    std::uint64_t free_vram_bytes = 0;
    bool can_map_host_memory = false;
    bool unified_memory = false;

    static constexpr std::uint64_t kGiB = 1024ull * 1024ull * 1024ull;
    static constexpr std::uint64_t kLowVramThreshold = 17ull * kGiB;
    static constexpr std::uint64_t kTightTotalThreshold = 17ull * kGiB;
    static constexpr std::uint64_t kTightFreeThreshold = 4ull * kGiB;
    static constexpr std::uint64_t kChunk256Threshold = 13ull * kGiB;

    constexpr int sm_version() const noexcept { return sm_major * 10 + sm_minor; }

    constexpr bool has_dp4a() const noexcept {
        return backend == Backend::cuda && ((sm_major == 6 && sm_minor >= 1) || sm_major >= 7);
    }

    constexpr bool has_bf16_tc() const noexcept {
        return backend == Backend::cuda && sm_major >= 8;
    }

    constexpr bool has_fp8_tc() const noexcept {
        return backend == Backend::cuda && (sm_major > 8 || (sm_major == 8 && sm_minor >= 9));
    }

    constexpr bool is_low_vram_default() const noexcept {
        return total_vram_bytes > 0 && total_vram_bytes <= kLowVramThreshold;
    }

    constexpr bool selector_host_auto() const noexcept {
        return (total_vram_bytes > 0 && total_vram_bytes <= kTightTotalThreshold) ||
               (free_vram_bytes > 0 && free_vram_bytes <= kTightFreeThreshold);
    }

    constexpr double bandwidth_score() const noexcept {
        const double raw = static_cast<double>(sm_count) * static_cast<double>(memory_bus_width_bits);
        return (raw > 1.0) ? raw : 1.0;
    }

    constexpr double compute_score() const noexcept {
        return static_cast<double>(sm_count) * static_cast<double>(clock_khz);
    }
};

struct DrafterCapabilities {
    std::string_view arch_key{};
    int block_size = 0;
    int num_tap_layers = 0;
    int vocab_size = 0;
    std::uint64_t weight_bytes = 0;
    std::uint64_t lm_head_bytes = 0;
    int device_index = 0;
    bool enabled = false;

    constexpr bool valid() const noexcept {
        if (!enabled) {
            return block_size == 0 && num_tap_layers == 0 && weight_bytes == 0;
        }
        return !arch_key.empty() &&
               block_size >= 1 && block_size <= 64 &&
               num_tap_layers >= 0 &&
               vocab_size > 0 &&
               weight_bytes > 0 &&
               device_index >= 0;
    }
};

struct [[nodiscard]] PlanCheck {
    bool ok = true;
    const char* reason = "";
    constexpr explicit operator bool() const noexcept { return ok; }
};

inline constexpr PlanCheck validate_swa_resume(int target_swa_ring_cap, int target_sw_win,
                                               std::int64_t target_swa_oldest, int pos0,
                                               int kv_valid_end, bool kv_corrupted) noexcept {
    if (target_swa_ring_cap < 0) {
        return {false, "target_swa_ring_cap must be >= 0"};
    }
    if (target_sw_win < 0) {
        return {false, "target_sw_win must be >= 0"};
    }
    if (target_swa_oldest < 0) {
        return {false, "target_swa_oldest must be >= 0"};
    }
    if (kv_valid_end < 0) {
        return {false, "kv_valid_end must be >= 0"};
    }
    if (pos0 <= 0) {
        return {true, ""};
    }
    if (kv_corrupted) {
        return {false, "KV cache invalidated by previous cancellation; start from pos0=0"};
    }
    if (pos0 > kv_valid_end) {
        return {false, "Explicit pos0 exceeds initialized KV extent"};
    }
    if (target_swa_ring_cap > 0 && target_swa_oldest > 0) {
        const std::int64_t earliest = (static_cast<std::int64_t>(pos0) + 1 - target_sw_win > 0)
            ? (static_cast<std::int64_t>(pos0) + 1 - target_sw_win)
            : 0;
        if (earliest < target_swa_oldest) {
            return {false, "Explicit pos0 needs SWA keys older than the live ring"};
        }
    }
    return {true, ""};
}

inline constexpr PlanCheck validate_batch_policy(int max_batch, KvMode kv_mode,
                                                 bool elastic) noexcept {
    if (max_batch < 1) {
        return {false, "max_batch must be >= 1"};
    }
    if (max_batch > 1 && elastic) {
        return {false, "--batch > 1 is not supported with --elastic 1"};
    }
    if (max_batch > 1 && (kv_mode == KvMode::Q5_0 || kv_mode == KvMode::Q4_0)) {
        return {false, "--batch > 1 requires --kv fp16 or --kv q8_0"};
    }
    return {true, ""};
}

inline constexpr PlanCheck validate_hip_options(const HipOptions& hip, int max_context,
                                                int slots_max = 16) noexcept {
    if (max_context < 256) {
        return {false, "HIP max_context must be >= 256"};
    }
    if (hip.chunk < 16 || hip.chunk > 65535) {
        return {false, "HIP --chunk must be in 16..65535"};
    }
    if (hip.draft_tokens < 1 || hip.draft_tokens > 15) {
        return {false, "HIP --draft-tokens must be in 1..15"};
    }
    if (hip.slots < 2 || hip.slots > slots_max) {
        return {false, "HIP --tier-slots out of supported range"};
    }
    return {true, ""};
}

inline PlanCheck validate_launch_config(const GlimmerLaunchConfig& cfg) noexcept {
    if (cfg.target_gguf.empty()) {
        return {false, "target_gguf path must not be empty"};
    }
    if (cfg.gpus < 1) {
        return {false, "--gpus must be >= 1"};
    }
    if (cfg.max_context < 1) {
        return {false, "--capacity / --max-context must be >= 1"};
    }
    if (cfg.kv_init_tokens < 1) {
        return {false, "--kv-init must be >= 1"};
    }
    if (cfg.split_layer < 0) {
        return {false, "--split-layer must be >= 0"};
    }
    if (cfg.image_cache_mib < 0) {
        return {false, "--image-cache-mib must be >= 0"};
    }
    if (cfg.image_cache_disk_mib < 0) {
        return {false, "--image-cache-disk-mib must be >= 0"};
    }
    if (cfg.image_cache_disk_days < 0) {
        return {false, "--image-cache-disk-days must be >= 0"};
    }
    if (cfg.max_batch < 1 || cfg.max_batch > 64) {
        return {false, "--batch must be in 1..64"};
    }
    if (cfg.kv_mode != KvMode::Fp16 && cfg.kv_mode != KvMode::Q8_0 &&
        cfg.kv_mode != KvMode::Q5_0 && cfg.kv_mode != KvMode::Q4_0) {
        return {false, "invalid KvMode"};
    }
    return validate_batch_policy(cfg.max_batch, cfg.kv_mode, cfg.elastic);
}

inline constexpr PlanCheck validate_hip_device(int warp_size) noexcept {
    if (warp_size == 32) {
        return {true, ""};
    }
    return {false, "HIP muse-glimmer kernels require wave32 (RDNA2/3/4); wave64 devices are not yet supported"};
}

inline bool parse_env_bool(const char* val, bool fallback) noexcept {
    if (val == nullptr || val[0] == '\0') {
        return fallback;
    }
    const std::string_view sv(val);
    if (sv == "0" || sv == "false" || sv == "FALSE" ||
        sv == "off" || sv == "OFF" || sv == "no" || sv == "NO") {
        return false;
    }
    if (sv == "1" || sv == "true" || sv == "TRUE" ||
        sv == "on" || sv == "ON" || sv == "yes" || sv == "YES") {
        return true;
    }
    return fallback;
}

// Returns 0 for false, 1 for true, or -1 when unset/empty/unrecognized (auto mode).
inline int parse_env_tristate(const char* val) noexcept {
    if (val == nullptr || val[0] == '\0') {
        return -1;
    }
    const std::string_view sv(val);
    if (sv == "0" || sv == "false" || sv == "FALSE" ||
        sv == "off" || sv == "OFF" || sv == "no" || sv == "NO") {
        return 0;
    }
    if (sv == "1" || sv == "true" || sv == "TRUE" ||
        sv == "on" || sv == "ON" || sv == "yes" || sv == "YES") {
        return 1;
    }
    return -1;
}

// Strict base-10 integer parser: rejects empty, bool words ("true"/"on"/"off"),
// whitespace, trailing garbage, overflow, and out-of-range values.
inline bool parse_env_int_strict(const char* val, int min_val, int max_val, int& out) noexcept {
    if (val == nullptr || val[0] == '\0' || min_val > max_val) {
        return false;
    }
    const std::string_view sv(val);
    std::size_t idx = 0;
    bool negative = false;
    if (sv[idx] == '-') {
        negative = true;
        ++idx;
    }
    if (idx == sv.size()) {
        return false;
    }
    const std::uint64_t limit = negative
        ? (static_cast<std::uint64_t>(std::numeric_limits<int>::max()) + 1ull)
        : static_cast<std::uint64_t>(std::numeric_limits<int>::max());
    std::uint64_t acc = 0;
    for (; idx < sv.size(); ++idx) {
        const char ch = sv[idx];
        if (ch < '0' || ch > '9') {
            return false;
        }
        const std::uint64_t digit = static_cast<std::uint64_t>(ch - '0');
        if (acc > (limit - digit) / 10ull) {
            return false;
        }
        acc = acc * 10ull + digit;
    }
    const std::int64_t signed_val = negative
        ? -static_cast<std::int64_t>(acc)
        : static_cast<std::int64_t>(acc);
    if (signed_val < static_cast<std::int64_t>(min_val) ||
        signed_val > static_cast<std::int64_t>(max_val)) {
        return false;
    }
    out = static_cast<int>(signed_val);
    return true;
}

inline int parse_env_int(const char* val, int min_val, int max_val, int fallback) noexcept {
    int parsed = fallback;
    return parse_env_int_strict(val, min_val, max_val, parsed) ? parsed : fallback;
}

// Strict integer parser that clamps in-range valid integers to [clamp_min, clamp_max],
// while rejecting non-numeric strings (such as "true"/"on"/"off") to fallback.
inline int parse_env_int_clamped(const char* val, int clamp_min, int clamp_max, int fallback) noexcept {
    int parsed = 0;
    if (!parse_env_int_strict(val, std::numeric_limits<int>::min(),
                              std::numeric_limits<int>::max(), parsed)) {
        return fallback;
    }
    return std::max(clamp_min, std::min(clamp_max, parsed));
}

inline std::string parse_env_string(const char* val) {
    return (val != nullptr) ? std::string(val) : std::string{};
}

inline int parse_tc16_bm(const char* val) noexcept {
    if (val == nullptr || val[0] == '\0') {
        return 0;
    }
    const std::string_view sv(val);
    if (sv == "16") return 16;
    if (sv == "32") return 32;
    if (sv == "64") return 64;
    return 0;
}

inline SpecMode parse_spec_mode(const char* val) noexcept {
    if (val == nullptr || val[0] == '\0') {
        return SpecMode::Default;
    }
    const std::string_view sv(val);
    if (sv == "ze" || sv == "ZE") {
        return SpecMode::Ze;
    }
    return SpecMode::Default;
}

inline DraftDevicePref parse_draft_device_pref(const char* val) noexcept {
    if (val == nullptr || val[0] == '\0') {
        return DraftDevicePref::Auto;
    }
    const std::string_view sv(val);
    if (sv == "tail" || sv == "TAIL") {
        return DraftDevicePref::Tail;
    }
    if (sv == "0") {
        return DraftDevicePref::Dev0;
    }
    return DraftDevicePref::Auto;
}

inline bool penalty_counts_prompt(const char* env_val) noexcept {
    // Matches glimmer_engine.cu and hip/glimmer_hip.cu: default is false unless explicitly enabled.
    return parse_env_bool(env_val, false);
}

struct GlimmerRuntimeFlags {
    static constexpr int kMaxKvSplits = 64;

    // Original GlimmerRuntimeFlags members (preserved for compatibility).
    bool penalty_prompt = false;
    bool bf16_prefill = false;
    bool fuse_q8_epi = true;
    bool int8_prefill = false;
    bool profile = false;
    int low_vram_override = -1; // -1 = auto, 0 = off, 1 = on
    int tc16_bm_mode = 0;       // 0 = auto, or 16/32/64
    bool pf_q8_q8tile = true;
    bool pf_kvq_q8tile = true;
    bool pf_q8tile = true;
    bool vision_gpu = false;          // opt-in CUDA BF16 ViT path (default off: 2-slot transient streaming)
    bool vision_gpu_resident = false; // opt-in persistent VRAM residency (only when vision_gpu is true)
    bool swa_ring_tight = false;      // opt-in right-sized SWA KV ring (default off)
    bool tc16_q4k_gm = false;         // opt-in exact group-major Q4_K TC16 metadata (default off)
    bool kvq_fuse_s2_gate = false;    // opt-in exact fused Q4_0/Q5_0 S2+gate (default off)
    bool kvq_tc_split = false;        // opt-in Tensor Core mma.sync.m16n8k16 Split-KV S1 for Q4_0/Q5_0 (default off)
    bool batch_sync_consolidate = false; // opt-in sampled-batch host-sync consolidation (default off)

    // Absorbed from engine/src/glimmer/glimmer_engine.cu.
    int prefill_chunk = 0;            // 0 = auto; valid clamped 256..8192
    int taps_bf16_override = -1;      // -1 = auto (follows low_vram), 0 = off, 1 = on
    bool vram_report = false;
    int kv_splits_t1 = kMaxKvSplits;  // valid 1..64
    int kv_splits_t16 = 0;            // 0 = auto, else 1..64
    bool fuse_s2_gate = true;
    bool fuse_ffn_gu = true;
    bool kv_tc_split = true;
    bool kv_split = true;
    bool fast_exp2 = false;
    bool no_tc16 = false;
    bool tap_pinned = false;
    bool kv_flash_fp32 = false;
    bool sm61_dp4a = false;
    bool suffix = false;
    SpecMode spec_mode = SpecMode::Default;
    bool dflash_tree = false;
    bool profile_ops = false;
    bool peer_direct_signal = false;
    int nc_deq_mib = -1;              // -1 = auto (64 MiB or 48 MiB low_vram), 0 = full, >0 = MiB

    // Absorbed from engine/src/glimmer/glimmer_main.cpp.
    int read_windows = 1;             // valid 0..64
    std::string cuda_visible_devices{};
    std::string hip_visible_devices{};

    // Absorbed from engine/src/glimmer/glimmer_model.hpp.
    int selector_host_override = -1;  // -1 = auto, 0 = gpu, 1 = host_pinned
    int split_layer_override = 0;     // 0 = auto, else explicit layer index
    int split_target_free_mib = 0;    // 0 = disabled, else MiB reserve on GPU 0
    DraftDevicePref draft_device = DraftDevicePref::Auto;

    // Absorbed from engine/src/glimmer/glimmer_vision.cpp.
    int ncxv_threads = 0;             // 0 = auto, else positive integer
    bool ncxv_threads_invalid = false;

    // Absorbed from engine/src/glimmer/hip/*.
    int muse_prefill_duty = 0;        // 0 = default, else 1..100
    bool muse_prefill_duty_invalid = false;
    bool muse_cpu_ffn_q8 = false;
    bool muse_interleave = false;
    bool muse_host_embed = false;
    bool muse_btime = false;          // strictly parsed (fixes MUSE_BTIME=0 turning timing ON)
    bool muse_hip_graph = false;
    bool muse_cpu_ffn = false;
    bool muse_hip_q4 = false;

    constexpr VisionGpuMode vision_gpu_mode() const noexcept {
        if (!vision_gpu) return VisionGpuMode::Off;
        return vision_gpu_resident ? VisionGpuMode::Resident : VisionGpuMode::Stream2Slot;
    }

    constexpr SelectorPlacement selector_placement() const noexcept {
        if (selector_host_override == 0) return SelectorPlacement::Gpu;
        if (selector_host_override == 1) return SelectorPlacement::HostPinned;
        return SelectorPlacement::Auto;
    }

    constexpr bool ze_spec() const noexcept {
        return spec_mode == SpecMode::Ze;
    }

    template <typename Lookup>
    static GlimmerRuntimeFlags from_lookup(Lookup&& lookup) {
        GlimmerRuntimeFlags flags;
        flags.penalty_prompt = penalty_counts_prompt(lookup("STRATA_PENALTY_PROMPT"));
        flags.bf16_prefill = parse_env_bool(lookup("GLIMMER_BF16_PREFILL"), false);
        flags.fuse_q8_epi = parse_env_bool(lookup("GLIMMER_FUSE_Q8_EPI"), true);
        flags.int8_prefill = parse_env_bool(lookup("GLIMMER_INT8_PREFILL"), false);
        flags.profile = parse_env_bool(lookup("GLIMMER_PROFILE"), false);
        flags.low_vram_override = parse_env_tristate(lookup("GLIMMER_LOW_VRAM"));
        flags.tc16_bm_mode = parse_tc16_bm(lookup("GLIMMER_TC16_BM"));
        flags.pf_q8_q8tile = parse_env_bool(lookup("GLIMMER_PF_Q8_Q8TILE"), true);
        flags.pf_kvq_q8tile = parse_env_bool(lookup("GLIMMER_PF_KVQ_Q8TILE"), true);
        flags.pf_q8tile = parse_env_bool(lookup("GLIMMER_PF_Q8TILE"), true);
        flags.vision_gpu = parse_env_bool(lookup("GLIMMER_VISION_GPU"), false);
        flags.vision_gpu_resident = parse_env_bool(lookup("GLIMMER_VISION_GPU_RESIDENT"), false);
        flags.swa_ring_tight = parse_env_bool(lookup("GLIMMER_SWA_RING_TIGHT"), false);
        flags.tc16_q4k_gm = parse_env_bool(lookup("GLIMMER_TC16_Q4K_GM"), false);
        flags.kvq_fuse_s2_gate = parse_env_bool(lookup("GLIMMER_KVQ_FUSE_S2_GATE"), false);
        flags.kvq_tc_split = parse_env_bool(lookup("GLIMMER_KVQ_TC_SPLIT"), false);
        flags.batch_sync_consolidate = parse_env_bool(lookup("GLIMMER_BATCH_SYNC_CONSOLIDATE"), false);

        // glimmer_engine.cu
        flags.prefill_chunk = parse_env_int_clamped(lookup("GLIMMER_PREFILL_CHUNK"), 256, 8192, 0);
        flags.taps_bf16_override = parse_env_tristate(lookup("GLIMMER_TAPS_BF16"));
        flags.vram_report = parse_env_bool(lookup("GLIMMER_VRAM_REPORT"), false);
        flags.kv_splits_t1 = parse_env_int_clamped(lookup("GLIMMER_KV_SPLITS_T1"), 1, kMaxKvSplits, kMaxKvSplits);
        flags.kv_splits_t16 = parse_env_int_clamped(lookup("GLIMMER_KV_SPLITS_T16"), 1, kMaxKvSplits, 0);
        flags.fuse_s2_gate = parse_env_bool(lookup("GLIMMER_FUSE_S2_GATE"), true);
        flags.fuse_ffn_gu = parse_env_bool(lookup("GLIMMER_FUSE_FFN_GU"), true);
        flags.kv_tc_split = parse_env_bool(lookup("GLIMMER_KV_TC_SPLIT"), true);
        flags.kv_split = parse_env_bool(lookup("GLIMMER_KV_SPLIT"), true);
        flags.fast_exp2 = parse_env_bool(lookup("GLIMMER_FAST_EXP2"), false);
        flags.no_tc16 = parse_env_bool(lookup("GLIMMER_NO_TC16"), false);
        flags.tap_pinned = parse_env_bool(lookup("GLIMMER_TAP_PINNED"), false);
        flags.kv_flash_fp32 = parse_env_bool(lookup("GLIMMER_KV_FLASH_FP32"), false);
        flags.sm61_dp4a = parse_env_bool(lookup("GLIMMER_SM61_DP4A"), false);
        flags.suffix = parse_env_bool(lookup("GLIMMER_SUFFIX"), false);
        flags.spec_mode = parse_spec_mode(lookup("GLIMMER_SPEC_MODE"));
        flags.dflash_tree = parse_env_bool(lookup("GLIMMER_DFLASH_TREE"), false);
        flags.profile_ops = parse_env_bool(lookup("GLIMMER_PROFILE_OPS"), false);
        flags.peer_direct_signal = parse_env_bool(lookup("STRATA_PEER_DIRECT_SIGNAL"), false);
        flags.nc_deq_mib = parse_env_int(lookup("GLIMMER_NC_DEQ_MIB"), 0, 16384, -1);

        // glimmer_main.cpp
        flags.read_windows = parse_env_int_clamped(lookup("GLIMMER_READ_WINDOWS"), 0, 64, 1);
        flags.cuda_visible_devices = parse_env_string(lookup("CUDA_VISIBLE_DEVICES"));
        flags.hip_visible_devices = parse_env_string(lookup("HIP_VISIBLE_DEVICES"));

        // glimmer_model.hpp
        flags.selector_host_override = parse_env_tristate(lookup("GLIMMER_SELECTOR_HOST"));
        flags.split_layer_override = parse_env_int(lookup("GLIMMER_SPLIT_LAYER"), 1, 1024, 0);
        flags.split_target_free_mib = parse_env_int(lookup("GLIMMER_SPLIT_TARGET_FREE_MIB"), 0, 1048576, 0);
        flags.draft_device = parse_draft_device_pref(lookup("GLIMMER_DRAFT_DEVICE"));

        // glimmer_vision.cpp
        if (const char* lim = lookup("NCXV_THREADS")) {
            int parsed = 0;
            if (!parse_env_int_strict(lim, 1, std::numeric_limits<int>::max(), parsed)) {
                flags.ncxv_threads_invalid = true;
            } else {
                flags.ncxv_threads = parsed;
            }
        }

        // hip/*
        if (const char* duty = lookup("MUSE_PREFILL_DUTY")) {
            int parsed = 0;
            if (!parse_env_int_strict(duty, 1, 100, parsed)) {
                flags.muse_prefill_duty_invalid = true;
            } else {
                flags.muse_prefill_duty = parsed;
            }
        }
        flags.muse_cpu_ffn_q8 = parse_env_bool(lookup("MUSE_CPU_FFN_Q8"), false);
        flags.muse_interleave = parse_env_bool(lookup("MUSE_INTERLEAVE"), false);
        flags.muse_host_embed = parse_env_bool(lookup("MUSE_HOST_EMBED"), false);
        flags.muse_btime = parse_env_bool(lookup("MUSE_BTIME"), false);
        flags.muse_hip_graph = parse_env_bool(lookup("MUSE_HIP_GRAPH"), false);
        flags.muse_cpu_ffn = parse_env_bool(lookup("MUSE_CPU_FFN"), false);
        flags.muse_hip_q4 = parse_env_bool(lookup("MUSE_HIP_Q4"), false);
        return flags;
    }

    static GlimmerRuntimeFlags from_process_env() {
        return from_lookup([](const char* key) -> const char* {
            return std::getenv(key);
        });
    }
};

enum class BuildError : std::uint8_t {
    ok = 0,
    invalid_config,
    invalid_contract,
    backend_mismatch,
    evidence_missing,
    invalid_device,
    invalid_drafter,
    invalid_split,
    invalid_hip_options,
    invalid_env,
};

struct GlimmerExecutionPlan {
    GlimmerLaunchConfig launch{};
    GlimmerRuntimeFlags flags{};
    GlimmerFamilyDescriptor family = kMuseGlimmerDescriptor;
    NumericalContract contract{};
    EvidenceKind evidence = EvidenceKind::none;
    Backend backend = Backend::cuda;
    DeviceProfile primary_device{};
    DeviceProfile secondary_device{};
    bool has_secondary_device = false;
    bool all_resident = true;
    bool low_vram = false;
    bool taps_bf16 = false;
    int prefill_chunk = 1024;
    int split_layer = 0;
    int tail_device = 0;
    int draft_device = 0;
    SelectorPlacement selector_placement = SelectorPlacement::Gpu;
    VisionGpuMode vision_gpu_mode = VisionGpuMode::Off;
    DrafterCapabilities drafter{};
    int effective_nc_deq_mib = 64;
    int effective_kv_splits_t1 = GlimmerRuntimeFlags::kMaxKvSplits;
    int effective_kv_splits_t16 = 0;
    int read_windows = 1;

    constexpr bool is_dual_gpu() const noexcept { return launch.gpus == 2; }
};

struct GlimmerBuildResult {
    BuildError error = BuildError::ok;
    const char* reason = "";
    GlimmerExecutionPlan plan{};

    constexpr bool ok() const noexcept { return error == BuildError::ok; }
    constexpr explicit operator bool() const noexcept { return ok(); }
};

class GlimmerExecutionBuilder {
public:
    GlimmerExecutionBuilder& with_launch(GlimmerLaunchConfig cfg) {
        launch_ = std::move(cfg);
        has_launch_ = true;
        return *this;
    }

    GlimmerExecutionBuilder& with_flags(GlimmerRuntimeFlags flags) {
        flags_ = std::move(flags);
        return *this;
    }

    GlimmerExecutionBuilder& with_family(GlimmerFamilyDescriptor family) noexcept {
        family_ = family;
        return *this;
    }

    GlimmerExecutionBuilder& with_contract(NumericalContract contract) noexcept {
        contract_ = contract;
        has_contract_ = true;
        return *this;
    }

    GlimmerExecutionBuilder& with_evidence(EvidenceKind evidence) noexcept {
        evidence_ = evidence;
        return *this;
    }

    GlimmerExecutionBuilder& with_primary_device(DeviceProfile dev) noexcept {
        primary_ = dev;
        has_primary_ = true;
        return *this;
    }

    GlimmerExecutionBuilder& with_secondary_device(DeviceProfile dev) noexcept {
        secondary_ = dev;
        has_secondary_ = true;
        return *this;
    }

    GlimmerExecutionBuilder& with_drafter(DrafterCapabilities drafter) noexcept {
        drafter_ = drafter;
        has_drafter_ = true;
        return *this;
    }

    GlimmerExecutionBuilder& with_all_resident(bool all_resident) noexcept {
        all_resident_ = all_resident;
        return *this;
    }

    GlimmerBuildResult build() const {
        if (!family_.valid()) {
            return {BuildError::invalid_config, "GlimmerFamilyDescriptor is invalid", {}};
        }
        if (!has_launch_) {
            return {BuildError::invalid_config, "GlimmerLaunchConfig is required", {}};
        }
        const PlanCheck lc = validate_launch_config(launch_);
        if (!lc) {
            return {BuildError::invalid_config, lc.reason, {}};
        }
        if (flags_.ncxv_threads_invalid) {
            return {BuildError::invalid_env, "NCXV_THREADS must be a positive integer", {}};
        }
        if (flags_.muse_prefill_duty_invalid) {
            return {BuildError::invalid_env, "MUSE_PREFILL_DUTY must be 1..100", {}};
        }

        const Backend backend = has_primary_ ? primary_.backend : Backend::cuda;
        const NumericalContract contract = has_contract_
            ? contract_
            : NumericalContract::stock(backend, all_resident_);

        if (contract.quality == Quality::bounded_drift ||
            evidence_ == EvidenceKind::bounded_drift_gate) {
            return {BuildError::invalid_contract,
                    "lossy bounded_drift contract rejected; Glimmer requires 0-ULP bit-exact or exact lossless",
                    {}};
        }
        if (contract.profile.backend != backend) {
            return {BuildError::backend_mismatch,
                    "numerical contract backend does not match primary device backend",
                    {}};
        }
        if (!contract.accepts(backend, all_resident_)) {
            return {BuildError::invalid_contract,
                    "numerical contract rejected for backend/placement",
                    {}};
        }
        if (contract.quality == Quality::bitwise && evidence_ != EvidenceKind::bitwise_parity && has_contract_) {
            return {BuildError::evidence_missing,
                    "bitwise contract requires EvidenceKind::bitwise_parity",
                    {}};
        }

        if (backend == Backend::hip) {
            if (has_primary_) {
                const PlanCheck dc = validate_hip_device(primary_.warp_size);
                if (!dc) {
                    return {BuildError::invalid_device, dc.reason, {}};
                }
            }
            const PlanCheck hc = validate_hip_options(launch_.hip, launch_.max_context);
            if (!hc) {
                return {BuildError::invalid_hip_options, hc.reason, {}};
            }
        }

        if (launch_.gpus > 2) {
            return {BuildError::invalid_split, "Glimmer supports 1 or 2 GPUs", {}};
        }
        if (launch_.gpus == 2) {
            if (!has_secondary_) {
                return {BuildError::invalid_device, "dual-GPU launch requires secondary DeviceProfile", {}};
            }
            if (secondary_.backend != backend) {
                return {BuildError::backend_mismatch, "secondary GPU backend must match primary GPU backend", {}};
            }
            if (family_.num_layers < 2) {
                return {BuildError::invalid_split, "dual-GPU split requires num_layers >= 2", {}};
            }
        }

        if (has_drafter_ && !drafter_.valid()) {
            return {BuildError::invalid_drafter, "invalid DrafterCapabilities", {}};
        }

        int split_layer = family_.num_layers;
        int tail_device = 0;
        if (launch_.gpus == 2) {
            tail_device = 1;
            if (launch_.split_layer > 0) {
                if (launch_.split_layer >= family_.num_layers) {
                    return {BuildError::invalid_split, "launch split_layer out of range 1..num_layers-1", {}};
                }
                split_layer = launch_.split_layer;
            } else if (flags_.split_layer_override > 0) {
                if (flags_.split_layer_override >= family_.num_layers) {
                    return {BuildError::invalid_split, "GLIMMER_SPLIT_LAYER out of range 1..num_layers-1", {}};
                }
                split_layer = flags_.split_layer_override;
            } else {
                const double bw0 = primary_.bandwidth_score();
                const double bw1 = secondary_.bandwidth_score();
                const int auto_s = static_cast<int>(
                    std::llround(family_.num_layers * (bw0 / (bw0 + bw1))));
                int target_s = std::max(1, std::min(family_.num_layers - 1, auto_s));
                if (flags_.split_target_free_mib > 0 && primary_.free_vram_bytes > 0) {
                    const std::uint64_t reserve =
                        static_cast<std::uint64_t>(flags_.split_target_free_mib) * 1024ull * 1024ull;
                    constexpr std::uint64_t kLayerBytesEst = 365ull * 1024ull * 1024ull;
                    constexpr std::uint64_t kDraftAndLmEst = 2048ull * 1024ull * 1024ull;
                    const std::uint64_t budget =
                        (primary_.free_vram_bytes > reserve + kDraftAndLmEst)
                            ? (primary_.free_vram_bytes - reserve - kDraftAndLmEst)
                            : 0ull;
                    const int fit_s = static_cast<int>(budget / kLayerBytesEst);
                    if (fit_s > target_s) {
                        target_s = std::min(family_.num_layers - 1, fit_s);
                    }
                }
                split_layer = target_s;
            }
        }

        const bool low_vram = (flags_.low_vram_override >= 0)
            ? (flags_.low_vram_override != 0)
            : primary_.is_low_vram_default();

        const bool taps_bf16 = (flags_.taps_bf16_override >= 0)
            ? (flags_.taps_bf16_override != 0)
            : low_vram;

        int prefill_chunk = 1024;
        if (flags_.prefill_chunk > 0) {
            prefill_chunk = std::max(256, std::min(8192, flags_.prefill_chunk));
        } else if (flags_.low_vram_override >= 0) {
            prefill_chunk = (flags_.low_vram_override != 0) ? 256 : 1024;
        } else if (primary_.total_vram_bytes > 0) {
            if (primary_.total_vram_bytes <= DeviceProfile::kChunk256Threshold) {
                prefill_chunk = 256;
            } else if (primary_.total_vram_bytes <= DeviceProfile::kLowVramThreshold) {
                prefill_chunk = 512;
            } else {
                prefill_chunk = 1024;
            }
        }

        SelectorPlacement sel = SelectorPlacement::Gpu;
        if (primary_.can_map_host_memory) {
            const SelectorPlacement pref = flags_.selector_placement();
            if (pref == SelectorPlacement::HostPinned) {
                sel = SelectorPlacement::HostPinned;
            } else if (pref == SelectorPlacement::Gpu) {
                sel = SelectorPlacement::Gpu;
            } else {
                sel = primary_.selector_host_auto()
                    ? SelectorPlacement::HostPinned
                    : SelectorPlacement::Gpu;
            }
        }

        int draft_device = tail_device;
        if (launch_.gpus == 2 && tail_device != 0) {
            if (flags_.draft_device == DraftDevicePref::Tail) {
                draft_device = tail_device;
            } else if (flags_.draft_device == DraftDevicePref::Dev0) {
                draft_device = 0;
            } else if (drafter_.enabled && primary_.compute_score() > secondary_.compute_score()) {
                constexpr std::uint64_t kWsBytes = 128ull * 1024ull * 1024ull;
                constexpr std::uint64_t kSafety = 512ull * 1024ull * 1024ull;
                const std::uint64_t need = drafter_.weight_bytes + drafter_.lm_head_bytes + kWsBytes + kSafety;
                if (primary_.free_vram_bytes >= need) {
                    draft_device = 0;
                }
            }
        }

        const VisionGpuMode vis_mode = launch_.vision_gpu
            ? (flags_.vision_gpu_resident ? VisionGpuMode::Resident : VisionGpuMode::Stream2Slot)
            : flags_.vision_gpu_mode();

        const int eff_nc_deq_mib = (flags_.nc_deq_mib >= 0)
            ? flags_.nc_deq_mib
            : (low_vram ? 48 : 64);

        GlimmerExecutionPlan plan{};
        plan.launch = launch_;
        plan.flags = flags_;
        plan.family = family_;
        plan.contract = contract;
        plan.evidence = has_contract_ ? evidence_ : EvidenceKind::bitwise_parity;
        plan.backend = backend;
        plan.primary_device = primary_;
        plan.secondary_device = secondary_;
        plan.has_secondary_device = has_secondary_;
        plan.all_resident = all_resident_;
        plan.low_vram = low_vram;
        plan.taps_bf16 = taps_bf16;
        plan.prefill_chunk = prefill_chunk;
        plan.split_layer = split_layer;
        plan.tail_device = tail_device;
        plan.draft_device = draft_device;
        plan.selector_placement = sel;
        plan.vision_gpu_mode = vis_mode;
        plan.drafter = drafter_;
        plan.effective_nc_deq_mib = eff_nc_deq_mib;
        plan.effective_kv_splits_t1 = flags_.kv_splits_t1;
        plan.effective_kv_splits_t16 = flags_.kv_splits_t16;
        plan.read_windows = flags_.read_windows;
        return {BuildError::ok, "", std::move(plan)};
    }

private:
    GlimmerLaunchConfig launch_{};
    GlimmerRuntimeFlags flags_{};
    GlimmerFamilyDescriptor family_ = kMuseGlimmerDescriptor;
    NumericalContract contract_{};
    EvidenceKind evidence_ = EvidenceKind::none;
    DeviceProfile primary_{};
    DeviceProfile secondary_{};
    DrafterCapabilities drafter_{};
    bool has_launch_ = false;
    bool has_contract_ = false;
    bool has_primary_ = false;
    bool has_secondary_ = false;
    bool has_drafter_ = false;
    bool all_resident_ = true;
};

} // namespace strata::glimmer
