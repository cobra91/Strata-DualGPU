#undef NDEBUG
// Pure-host contract tests for Glimmer plan validation, execution builder,
// absorbed environment flag parsing, SWA resume rules, batch policy checks,
// and image placeholder protocol validation.

#include "glimmer_plan.hpp"
#include "glimmer_protocol.hpp"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string_view>

using strata::glimmer::Backend;
using strata::glimmer::BuildError;
using strata::glimmer::DeviceProfile;
using strata::glimmer::DraftDevicePref;
using strata::glimmer::DrafterCapabilities;
using strata::glimmer::EvidenceKind;
using strata::glimmer::Exactness;
using strata::glimmer::GlimmerBuildResult;
using strata::glimmer::GlimmerExecutionBuilder;
using strata::glimmer::GlimmerFamilyDescriptor;
using strata::glimmer::GlimmerLaunchConfig;
using strata::glimmer::GlimmerRuntimeFlags;
using strata::glimmer::GlimmerTensorContract;
using strata::glimmer::HipOptions;
using strata::glimmer::KvMode;
using strata::glimmer::NumericalContract;
using strata::glimmer::Placement;
using strata::glimmer::PlanCheck;
using strata::glimmer::Quality;
using strata::glimmer::SelectorPlacement;
using strata::glimmer::SpecMode;
using strata::glimmer::VisionGpuMode;
using strata::glimmer::backend_name;
using strata::glimmer::image_placeholder_error;
using strata::glimmer::kMuseGlimmerDescriptor;
using strata::glimmer::parse_draft_device_pref;
using strata::glimmer::parse_env_bool;
using strata::glimmer::parse_env_int;
using strata::glimmer::parse_env_int_clamped;
using strata::glimmer::parse_env_int_strict;
using strata::glimmer::parse_env_tristate;
using strata::glimmer::parse_spec_mode;
using strata::glimmer::parse_tc16_bm;
using strata::glimmer::penalty_counts_prompt;
using strata::glimmer::validate_batch_policy;
using strata::glimmer::validate_hip_device;
using strata::glimmer::validate_hip_options;
using strata::glimmer::validate_launch_config;
using strata::glimmer::validate_swa_resume;

static_assert(kMuseGlimmerDescriptor.valid(), "kMuseGlimmerDescriptor must be valid");
static_assert(kMuseGlimmerDescriptor.tensors.valid(), "kMuseGlimmerDescriptor.tensors must be valid");
static_assert(validate_swa_resume(4096, 2048, 0, 1, 4096, false).ok, "pre-eviction pos0=1 must pass");
static_assert(validate_swa_resume(4096, 2048, 0, 2046, 4096, false).ok, "pre-eviction pos0=2046 must pass");
static_assert(!validate_swa_resume(4096, 2048, 10, 2056, 4096, false).ok, "earliest=9 < oldest=10 must fail");
static_assert(validate_swa_resume(4096, 2048, 10, 2057, 4096, false).ok, "earliest=10 >= oldest=10 must pass");
static_assert(!validate_swa_resume(-1, 2048, 0, 0, 4096, false).ok, "negative ring_cap must fail");
static_assert(!validate_swa_resume(4096, -1, 0, 0, 4096, false).ok, "negative sw_win must fail");
static_assert(!validate_swa_resume(4096, 2048, -1, 0, 4096, false).ok, "negative oldest must fail");
static_assert(!validate_swa_resume(4096, 2048, 0, 0, -1, false).ok, "negative kv_valid_end must fail");
static_assert(validate_batch_policy(1, KvMode::Q4_0, true).ok, "max_batch=1 must allow q4+elastic");
static_assert(!validate_batch_policy(2, KvMode::Fp16, true).ok, "max_batch>1 + elastic must fail");
static_assert(validate_hip_options(HipOptions{}, 4096).ok, "default HipOptions must pass");
static_assert(!validate_hip_options(HipOptions{}, 255).ok, "HIP max_context<256 must fail");
static_assert(validate_hip_device(32).ok, "HIP wave32 must pass");
static_assert(!validate_hip_device(64).ok, "HIP wave64 must fail");
static_assert(!validate_hip_device(0).ok, "HIP warpSize=0 must fail");
static_assert(!validate_hip_device(-1).ok, "HIP warpSize=-1 must fail");
static_assert(image_placeholder_error(1, 0) != nullptr, "(1, 0) must be rejected");
static_assert(image_placeholder_error(0, 1) == nullptr, "(0, 1) must be accepted");

static_assert(NumericalContract::stock(Backend::cuda, true).accepts(Backend::cuda, true),
              "stock cuda resident contract must accept");
static_assert(!NumericalContract::stock(Backend::cuda, true).accepts(Backend::hip, true),
              "stock cuda contract must reject hip");
static_assert(!NumericalContract{Quality::bounded_drift, Exactness::unchecked, 0, {Backend::cuda, Placement::all_gpu, 0}}
                   .accepts(Backend::cuda, true),
              "bounded_drift must be rejected");

struct EnvEntry {
    const char* key;
    const char* val;
};

template <std::size_t N>
static auto make_lookup(const EnvEntry (&entries)[N]) {
    return [&entries](const char* key) -> const char* {
        for (std::size_t i = 0; i < N; ++i) {
            if (std::strcmp(entries[i].key, key) == 0) return entries[i].val;
        }
        return nullptr;
    };
}

static GlimmerLaunchConfig base_launch() {
    GlimmerLaunchConfig cfg;
    cfg.target_gguf = "Muse-Glimmer-1.5-30B.gguf";
    return cfg;
}

static DeviceProfile make_gpu(Backend backend, int sm_major, int sm_minor, int sms,
                              int bus_bits, int clk_khz, std::uint64_t total_gib,
                              std::uint64_t free_gib, bool can_map_host = true,
                              int warp_size = 32) {
    DeviceProfile d;
    d.backend = backend;
    d.sm_major = sm_major;
    d.sm_minor = sm_minor;
    d.sm_count = sms;
    d.memory_bus_width_bits = bus_bits;
    d.clock_khz = clk_khz;
    d.warp_size = warp_size;
    d.total_vram_bytes = total_gib * DeviceProfile::kGiB;
    d.free_vram_bytes = free_gib * DeviceProfile::kGiB;
    d.can_map_host_memory = can_map_host;
    return d;
}

static void check_descriptors() {
    assert(kMuseGlimmerDescriptor.valid());
    assert(kMuseGlimmerDescriptor.tensors.valid());
    assert(kMuseGlimmerDescriptor.arch_key == "muse-glimmer");
    assert(kMuseGlimmerDescriptor.arch_alias == "muse_glimmer");
    assert(kMuseGlimmerDescriptor.display_name == "Muse-Glimmer-1.5-30B");
    assert(kMuseGlimmerDescriptor.num_layers == 52);
    assert(kMuseGlimmerDescriptor.swa_window == 2048);
    assert(kMuseGlimmerDescriptor.default_max_context == 32768);
    assert(kMuseGlimmerDescriptor.default_vocab_size == 202048);
    assert(kMuseGlimmerDescriptor.default_drafter == "dflash2");
    assert(kMuseGlimmerDescriptor.tensors.layer_prefix == "blk.");
    assert(kMuseGlimmerDescriptor.tensors.dense_qkv_role == "attn_q.weight");
    assert(kMuseGlimmerDescriptor.tensors.ffn_gate_role == "ffn_gate.weight");
    assert(kMuseGlimmerDescriptor.tensors.ffn_up_role == "ffn_up.weight");
    assert(kMuseGlimmerDescriptor.tensors.ffn_down_role == "ffn_down.weight");
    assert(kMuseGlimmerDescriptor.tensors.tokenizer_kind == "gguf-bpe");
    assert(kMuseGlimmerDescriptor.tensors.container_format == "gguf");

    assert(std::string_view(backend_name(Backend::cuda)) == "cuda");
    assert(std::string_view(backend_name(Backend::hip)) == "hip");
    assert(std::string_view(backend_name(Backend::metal)) == "metal");
    assert(std::string_view(backend_name(Backend::sycl)) == "sycl");
    assert(std::string_view(backend_name(Backend::cpu)) == "cpu");

    GlimmerTensorContract bad_tensors{};
    bad_tensors.layer_prefix = "";
    assert(!bad_tensors.valid());

    GlimmerFamilyDescriptor bad_desc = kMuseGlimmerDescriptor;
    bad_desc.num_layers = 0;
    assert(!bad_desc.valid());

    bad_desc = kMuseGlimmerDescriptor;
    bad_desc.tensors.tokenizer_kind = "";
    assert(!bad_desc.valid());

    bad_desc = kMuseGlimmerDescriptor;
    bad_desc.swa_window = 0;
    assert(bad_desc.valid());

    bad_desc = kMuseGlimmerDescriptor;
    bad_desc.kPatchTokenId = bad_desc.kImageStartTokenId;
    assert(!bad_desc.valid());

    bad_desc = kMuseGlimmerDescriptor;
    bad_desc.kPatchTokenId = bad_desc.kImageEndTokenId;
    assert(!bad_desc.valid());

    bad_desc = kMuseGlimmerDescriptor;
    bad_desc.kImageStartTokenId = bad_desc.kImageEndTokenId;
    assert(!bad_desc.valid());
}

static void check_swa_resume() {
    constexpr int sw_win = 2048;
    constexpr int ring_cap = 4096;
    constexpr int kv_valid_end = 4096;

    for (int pos0 = 0; pos0 <= 4096; ++pos0) {
        const PlanCheck r = validate_swa_resume(ring_cap, sw_win, 0, pos0, kv_valid_end, false);
        assert(static_cast<bool>(r) && r.ok);
    }

    for (int64_t oldest : {int64_t(1), int64_t(512), int64_t(2048)}) {
        assert(validate_swa_resume(ring_cap, sw_win, oldest, 0, kv_valid_end, false).ok);
        for (int pos0 = 1; pos0 <= 4096; ++pos0) {
            const int64_t raw = static_cast<int64_t>(pos0) + 1 - sw_win;
            const int64_t earliest = (raw > 0) ? raw : 0;
            const bool expect_ok = (earliest >= oldest);
            const PlanCheck r = validate_swa_resume(ring_cap, sw_win, oldest, pos0, kv_valid_end, false);
            assert(r.ok == expect_ok);
            if (!r.ok) {
                assert(r.reason != nullptr && r.reason[0] != '\0');
            }
        }
    }

    assert(validate_swa_resume(ring_cap, sw_win, 0, 0, kv_valid_end, true).ok);
    for (int pos0 : {1, 16, 2046, 4096}) {
        const PlanCheck r = validate_swa_resume(ring_cap, sw_win, 0, pos0, kv_valid_end, true);
        assert(!r.ok && r.reason != nullptr && r.reason[0] != '\0');
    }

    {
        const PlanCheck r = validate_swa_resume(ring_cap, sw_win, 0, 101, 100, false);
        assert(!r.ok && r.reason != nullptr && r.reason[0] != '\0');
    }

    for (int pos0 = 0; pos0 <= 4096; ++pos0) {
        assert(validate_swa_resume(0, sw_win, 1024, pos0, kv_valid_end, false).ok);
    }

    struct SwaCase {
        int ring_cap;
        int win;
        int64_t oldest;
        int pos0;
        int kv_valid_end;
        bool corrupted;
        bool expected_ok;
    };
    const SwaCase golden[] = {
        {4096, 2048,    0,    0, 4096, false, true},
        {4096, 2048,    0,    1, 4096, false, true},
        {4096, 2048,    0, 2046, 4096, false, true},
        {4096, 2048,    1, 2047, 4096, false, false},
        {4096, 2048,    1, 2048, 4096, false, true},
        {4096, 2048,   41, 2087, 4096, false, false},
        {4096, 2048,   41, 2088, 4096, false, true},
        { 512,   64,   88,  150,  600, false, false},
        { 512,   64,   88,  151,  600, false, true},
        { 512,   64,   88,  151,  150, false, false},
        { 512,   64,   88,  151,  600, true,  false},
        { 512,   64,   88,    0,  600, true,  true},
        {   0,   64,   88,   10,  600, false, true},
    };
    for (const auto& c : golden) {
        const PlanCheck r = validate_swa_resume(c.ring_cap, c.win, c.oldest, c.pos0, c.kv_valid_end, c.corrupted);
        assert(r.ok == c.expected_ok);
    }

    const PlanCheck neg_cases[] = {
        validate_swa_resume(-1, 2048, 0, 0, 4096, false),
        validate_swa_resume(4096, -1, 0, 0, 4096, false),
        validate_swa_resume(4096, 2048, -1, 0, 4096, false),
        validate_swa_resume(4096, 2048, 0, 0, -1, false),
    };
    for (const auto& r : neg_cases) {
        assert(!r.ok && r.reason != nullptr && r.reason[0] != '\0');
    }
}

static void check_batch_policy() {
    const KvMode all_modes[] = {KvMode::Fp16, KvMode::Q8_0, KvMode::Q5_0, KvMode::Q4_0};

    for (int mb : {-2, 0}) {
        for (KvMode kv : all_modes) {
            for (bool elastic : {false, true}) {
                const PlanCheck r = validate_batch_policy(mb, kv, elastic);
                assert(!r.ok && r.reason != nullptr && r.reason[0] != '\0');
            }
        }
    }

    for (KvMode kv : all_modes) {
        assert(validate_batch_policy(1, kv, false).ok);
        assert(validate_batch_policy(1, kv, true).ok);
    }

    for (int mb : {2, 4, 16}) {
        for (KvMode kv : all_modes) {
            const PlanCheck re = validate_batch_policy(mb, kv, true);
            assert(!re.ok && re.reason != nullptr && re.reason[0] != '\0');
        }
        assert(validate_batch_policy(mb, KvMode::Fp16, false).ok);
        assert(validate_batch_policy(mb, KvMode::Q8_0, false).ok);
        const PlanCheck r_q5 = validate_batch_policy(mb, KvMode::Q5_0, false);
        const PlanCheck r_q4 = validate_batch_policy(mb, KvMode::Q4_0, false);
        assert(!r_q5.ok && r_q5.reason != nullptr && r_q5.reason[0] != '\0');
        assert(!r_q4.ok && r_q4.reason != nullptr && r_q4.reason[0] != '\0');
    }
}

static void check_launch_and_hip_options() {
    GlimmerLaunchConfig cfg = base_launch();
    assert(cfg.vision_gpu == false);
    assert(static_cast<bool>(validate_launch_config(cfg)));

#if __cplusplus >= 202002L
    const GlimmerLaunchConfig desig{
        .target_gguf = "Muse-Glimmer-1.5-30B.gguf",
        .gpus = 1,
        .max_context = 8192,
        .kv_mode = KvMode::Q8_0,
        .elastic = false,
        .max_batch = 4,
        .hip = {.hot_layers = 40, .slots = 4, .chunk = 256, .draft_tokens = 8},
    };
    assert(validate_launch_config(desig).ok);
    assert(validate_hip_options(desig.hip, desig.max_context).ok);
#endif

    auto bad = cfg;
    bad.target_gguf.clear();
    assert(!validate_launch_config(bad).ok);

    bad = cfg; bad.gpus = 0; assert(!validate_launch_config(bad).ok);
    bad = cfg; bad.max_context = 0; assert(!validate_launch_config(bad).ok);
    bad = cfg; bad.kv_init_tokens = 0; assert(!validate_launch_config(bad).ok);
    bad = cfg; bad.split_layer = -1; assert(!validate_launch_config(bad).ok);
    bad = cfg; bad.image_cache_mib = -1; assert(!validate_launch_config(bad).ok);
    bad = cfg; bad.image_cache_disk_mib = -1; assert(!validate_launch_config(bad).ok);
    bad = cfg; bad.image_cache_disk_days = -1; assert(!validate_launch_config(bad).ok);
    bad = cfg; bad.max_batch = 0; assert(!validate_launch_config(bad).ok);
    bad = cfg; bad.max_batch = 65; assert(!validate_launch_config(bad).ok);
    bad = cfg; bad.max_batch = 2; bad.elastic = true; assert(!validate_launch_config(bad).ok);
    bad = cfg; bad.max_batch = 2; bad.kv_mode = KvMode::Q4_0; assert(!validate_launch_config(bad).ok);
    bad = cfg; bad.max_batch = 2; bad.kv_mode = KvMode::Q5_0; assert(!validate_launch_config(bad).ok);
    bad = cfg; bad.max_batch = 64; bad.kv_mode = KvMode::Fp16; assert(validate_launch_config(bad).ok);

    HipOptions h{};
    assert(validate_hip_options(h, 256).ok);
    assert(!validate_hip_options(h, 255).ok);
    h = HipOptions{}; h.chunk = 15; assert(!validate_hip_options(h, 4096).ok);
    h = HipOptions{}; h.chunk = 16; assert(validate_hip_options(h, 4096).ok);
    h = HipOptions{}; h.chunk = 65535; assert(validate_hip_options(h, 4096).ok);
    h = HipOptions{}; h.chunk = 65536; assert(!validate_hip_options(h, 4096).ok);
    h = HipOptions{}; h.draft_tokens = 0; assert(!validate_hip_options(h, 4096).ok);
    h = HipOptions{}; h.draft_tokens = 1; assert(validate_hip_options(h, 4096).ok);
    h = HipOptions{}; h.draft_tokens = 15; assert(validate_hip_options(h, 4096).ok);
    h = HipOptions{}; h.draft_tokens = 16; assert(!validate_hip_options(h, 4096).ok);
    h = HipOptions{}; h.slots = 1; assert(!validate_hip_options(h, 4096, 8).ok);
    h = HipOptions{}; h.slots = 2; assert(validate_hip_options(h, 4096, 8).ok);
    h = HipOptions{}; h.slots = 8; assert(validate_hip_options(h, 4096, 8).ok);
    h = HipOptions{}; h.slots = 9; assert(!validate_hip_options(h, 4096, 8).ok);
}

static void check_image_placeholders() {
    assert(image_placeholder_error(0, 0) == nullptr);
    assert(image_placeholder_error(0, 1) == nullptr);
    assert(image_placeholder_error(1, 1) == nullptr);
    assert(image_placeholder_error(2, 2) == nullptr);

    for (const auto& pair : (const std::size_t[][2]){{0, 2}, {1, 2}, {2, 1}, {1, 0}}) {
        const char* err = image_placeholder_error(pair[0], pair[1]);
        assert(err != nullptr && err[0] != '\0');
    }
}

static void check_hip_device() {
    const PlanCheck ok = validate_hip_device(32);
    assert(static_cast<bool>(ok) && ok.ok);

    for (int ws : {64, 0, -1}) {
        const PlanCheck r = validate_hip_device(ws);
        assert(!r.ok && r.reason != nullptr && r.reason[0] != '\0');
        const std::string_view msg(r.reason);
        assert(msg.find("wave32") != std::string_view::npos ||
               msg.find("wave64") != std::string_view::npos);
    }
}

static void check_int_and_enum_parsers() {
    int out = -999;
    assert(parse_env_int_strict("0", 0, 10, out) && out == 0);
    assert(parse_env_int_strict("10", 0, 10, out) && out == 10);
    assert(parse_env_int_strict("-5", -10, 10, out) && out == -5);
    assert(parse_env_int_strict("-2147483648", std::numeric_limits<int>::min(), 0, out) &&
           out == std::numeric_limits<int>::min());
    assert(parse_env_int_strict("2147483647", 0, std::numeric_limits<int>::max(), out) &&
           out == std::numeric_limits<int>::max());

    // Strict rejection of bool words, whitespace, trailing garbage, empty, overflow, out-of-range.
    for (const char* bad : {
             static_cast<const char*>(nullptr), "", "-", "true", "false", "TRUE", "FALSE",
             "on", "off", "ON", "OFF", "yes", "no", " 1", "1 ", "1.5", "16x",
             "2147483648", "-2147483649", "99999999999999999999", "+5"
         }) {
        out = 777;
        assert(!parse_env_int_strict(bad, -100, 100, out));
        assert(out == 777);
        assert(parse_env_int(bad, -100, 100, 42) == 42);
        assert(parse_env_int_clamped(bad, 1, 64, 17) == 17);
    }
    assert(!parse_env_int_strict("11", 0, 10, out));
    assert(!parse_env_int_strict("-1", 0, 10, out));
    assert(!parse_env_int_strict("5", 10, 0, out));

    // Clamped parser accepts valid integers and clamps to [min, max].
    assert(parse_env_int_clamped("1", 256, 8192, 0) == 256);
    assert(parse_env_int_clamped("99999", 256, 8192, 0) == 8192);
    assert(parse_env_int_clamped("512", 256, 8192, 0) == 512);
    assert(parse_env_int_clamped("true", 256, 8192, 0) == 0);
    assert(parse_env_int_clamped("on", 256, 8192, 0) == 0);
    assert(parse_env_int_clamped("off", 1, 64, 64) == 64);

    assert(parse_spec_mode(nullptr) == SpecMode::Default);
    assert(parse_spec_mode("") == SpecMode::Default);
    assert(parse_spec_mode("other") == SpecMode::Default);
    assert(parse_spec_mode("ze") == SpecMode::Ze);
    assert(parse_spec_mode("ZE") == SpecMode::Ze);

    assert(parse_draft_device_pref(nullptr) == DraftDevicePref::Auto);
    assert(parse_draft_device_pref("") == DraftDevicePref::Auto);
    assert(parse_draft_device_pref("auto") == DraftDevicePref::Auto);
    assert(parse_draft_device_pref("tail") == DraftDevicePref::Tail);
    assert(parse_draft_device_pref("TAIL") == DraftDevicePref::Tail);
    assert(parse_draft_device_pref("0") == DraftDevicePref::Dev0);
    assert(parse_draft_device_pref("1") == DraftDevicePref::Auto);
}

static void check_env_flags() {
    assert(parse_env_bool(nullptr, false) == false);
    assert(parse_env_bool(nullptr, true) == true);
    assert(parse_env_bool("", false) == false);
    assert(parse_env_bool("", true) == true);
    assert(parse_env_bool("unknown", false) == false);
    assert(parse_env_bool("unknown", true) == true);
    assert(parse_env_bool("2", false) == false);
    assert(parse_env_bool("2", true) == true);

    for (const char* v : {"0", "false", "FALSE", "off", "OFF", "no", "NO"}) {
        assert(parse_env_bool(v, true) == false);
        assert(parse_env_bool(v, false) == false);
        assert(penalty_counts_prompt(v) == false);
        assert(parse_env_tristate(v) == 0);
    }
    for (const char* v : {"1", "true", "TRUE", "on", "ON", "yes", "YES"}) {
        assert(parse_env_bool(v, false) == true);
        assert(parse_env_bool(v, true) == true);
        assert(penalty_counts_prompt(v) == true);
        assert(parse_env_tristate(v) == 1);
    }

    assert(penalty_counts_prompt(nullptr) == false);
    assert(penalty_counts_prompt("") == false);
    assert(penalty_counts_prompt("maybe") == false);
    assert(parse_env_tristate(nullptr) == -1);
    assert(parse_env_tristate("") == -1);
    assert(parse_env_tristate("auto") == -1);

    assert(parse_tc16_bm(nullptr) == 0);
    assert(parse_tc16_bm("") == 0);
    assert(parse_tc16_bm("16") == 16);
    assert(parse_tc16_bm("32") == 32);
    assert(parse_tc16_bm("64") == 64);
    assert(parse_tc16_bm("128") == 0);
    assert(parse_tc16_bm("32x") == 0);

    // Explicit regression check: MUSE_BTIME=0/false/off/no must be OFF (not ON).
    for (const char* v : {"0", "false", "FALSE", "off", "OFF", "no", "NO", "bogus", ""}) {
        const EnvEntry e[] = {{"MUSE_BTIME", v}};
        const GlimmerRuntimeFlags f = GlimmerRuntimeFlags::from_lookup(make_lookup(e));
        assert(f.muse_btime == false);
    }
    for (const char* v : {"1", "true", "TRUE", "on", "ON", "yes", "YES"}) {
        const EnvEntry e[] = {{"MUSE_BTIME", v}};
        const GlimmerRuntimeFlags f = GlimmerRuntimeFlags::from_lookup(make_lookup(e));
        assert(f.muse_btime == true);
    }

    // Check defaults for every single absorbed flag.
    {
        const GlimmerRuntimeFlags d =
            GlimmerRuntimeFlags::from_lookup([](const char*) -> const char* { return nullptr; });
        assert(d.penalty_prompt == false);
        assert(d.bf16_prefill == false);
        assert(d.fuse_q8_epi == true);
        assert(d.int8_prefill == false);
        assert(d.profile == false);
        assert(d.low_vram_override == -1);
        assert(d.tc16_bm_mode == 0);
        assert(d.pf_q8_q8tile == true);
        assert(d.pf_kvq_q8tile == true);
        assert(d.pf_q8tile == true);
        assert(d.vision_gpu == false);
        assert(d.vision_gpu_resident == false);
        assert(d.vision_gpu_mode() == VisionGpuMode::Off);
        assert(d.swa_ring_tight == false);
        assert(d.tc16_q4k_gm == false);
        assert(d.kvq_fuse_s2_gate == false);
        assert(d.kvq_tc_split == false);
        assert(d.batch_sync_consolidate == false);

        assert(d.prefill_chunk == 0);
        assert(d.taps_bf16_override == -1);
        assert(d.vram_report == false);
        assert(d.kv_splits_t1 == 64);
        assert(d.kv_splits_t16 == 0);
        assert(d.fuse_s2_gate == true);
        assert(d.fuse_ffn_gu == true);
        assert(d.kv_tc_split == true);
        assert(d.kv_split == true);
        assert(d.fast_exp2 == false);
        assert(d.no_tc16 == false);
        assert(d.tap_pinned == false);
        assert(d.kv_flash_fp32 == false);
        assert(d.sm61_dp4a == false);
        assert(d.suffix == false);
        assert(d.spec_mode == SpecMode::Default);
        assert(d.ze_spec() == false);
        assert(d.dflash_tree == false);
        assert(d.profile_ops == false);
        assert(d.peer_direct_signal == false);
        assert(d.nc_deq_mib == -1);

        assert(d.read_windows == 1);
        assert(d.cuda_visible_devices.empty());
        assert(d.hip_visible_devices.empty());

        assert(d.selector_host_override == -1);
        assert(d.selector_placement() == SelectorPlacement::Auto);
        assert(d.split_layer_override == 0);
        assert(d.split_target_free_mib == 0);
        assert(d.draft_device == DraftDevicePref::Auto);

        assert(d.ncxv_threads == 0);
        assert(d.ncxv_threads_invalid == false);

        assert(d.muse_prefill_duty == 0);
        assert(d.muse_prefill_duty_invalid == false);
        assert(d.muse_cpu_ffn_q8 == false);
        assert(d.muse_interleave == false);
        assert(d.muse_host_embed == false);
        assert(d.muse_btime == false);
        assert(d.muse_hip_graph == false);
        assert(d.muse_cpu_ffn == false);
        assert(d.muse_hip_q4 == false);
    }

    // Override ALL absorbed env vars together.
    {
        const EnvEntry all[] = {
            {"STRATA_PENALTY_PROMPT", "1"},
            {"GLIMMER_BF16_PREFILL", "true"},
            {"GLIMMER_FUSE_Q8_EPI", "0"},
            {"GLIMMER_INT8_PREFILL", "1"},
            {"GLIMMER_PROFILE", "on"},
            {"GLIMMER_LOW_VRAM", "1"},
            {"GLIMMER_TC16_BM", "32"},
            {"GLIMMER_PF_Q8_Q8TILE", "0"},
            {"GLIMMER_PF_KVQ_Q8TILE", "false"},
            {"GLIMMER_PF_Q8TILE", "off"},
            {"GLIMMER_VISION_GPU", "1"},
            {"GLIMMER_VISION_GPU_RESIDENT", "true"},
            {"GLIMMER_SWA_RING_TIGHT", "1"},
            {"GLIMMER_TC16_Q4K_GM", "true"},
            {"GLIMMER_KVQ_FUSE_S2_GATE", "on"},
            {"GLIMMER_KVQ_TC_SPLIT", "1"},
            {"GLIMMER_BATCH_SYNC_CONSOLIDATE", "1"},
            {"GLIMMER_PREFILL_CHUNK", "2048"},
            {"GLIMMER_TAPS_BF16", "1"},
            {"GLIMMER_VRAM_REPORT", "true"},
            {"GLIMMER_KV_SPLITS_T1", "32"},
            {"GLIMMER_KV_SPLITS_T16", "16"},
            {"GLIMMER_FUSE_S2_GATE", "0"},
            {"GLIMMER_FUSE_FFN_GU", "false"},
            {"GLIMMER_KV_TC_SPLIT", "off"},
            {"GLIMMER_KV_SPLIT", "no"},
            {"GLIMMER_FAST_EXP2", "1"},
            {"GLIMMER_NO_TC16", "yes"},
            {"GLIMMER_TAP_PINNED", "true"},
            {"GLIMMER_KV_FLASH_FP32", "on"},
            {"GLIMMER_SM61_DP4A", "1"},
            {"GLIMMER_SUFFIX", "1"},
            {"GLIMMER_SPEC_MODE", "ze"},
            {"GLIMMER_DFLASH_TREE", "true"},
            {"GLIMMER_PROFILE_OPS", "1"},
            {"STRATA_PEER_DIRECT_SIGNAL", "on"},
            {"GLIMMER_NC_DEQ_MIB", "96"},
            {"GLIMMER_READ_WINDOWS", "8"},
            {"CUDA_VISIBLE_DEVICES", "0,1"},
            {"HIP_VISIBLE_DEVICES", "1"},
            {"GLIMMER_SELECTOR_HOST", "1"},
            {"GLIMMER_SPLIT_LAYER", "30"},
            {"GLIMMER_SPLIT_TARGET_FREE_MIB", "2560"},
            {"GLIMMER_DRAFT_DEVICE", "tail"},
            {"NCXV_THREADS", "4"},
            {"MUSE_PREFILL_DUTY", "50"},
            {"MUSE_CPU_FFN_Q8", "1"},
            {"MUSE_INTERLEAVE", "true"},
            {"MUSE_HOST_EMBED", "on"},
            {"MUSE_BTIME", "0"},
            {"MUSE_HIP_GRAPH", "1"},
            {"MUSE_CPU_FFN", "yes"},
            {"MUSE_HIP_Q4", "1"},
        };
        const GlimmerRuntimeFlags f = GlimmerRuntimeFlags::from_lookup(make_lookup(all));
        assert(f.penalty_prompt == true);
        assert(f.bf16_prefill == true);
        assert(f.fuse_q8_epi == false);
        assert(f.int8_prefill == true);
        assert(f.profile == true);
        assert(f.low_vram_override == 1);
        assert(f.tc16_bm_mode == 32);
        assert(f.pf_q8_q8tile == false);
        assert(f.pf_kvq_q8tile == false);
        assert(f.pf_q8tile == false);
        assert(f.vision_gpu == true);
        assert(f.vision_gpu_resident == true);
        assert(f.vision_gpu_mode() == VisionGpuMode::Resident);
        assert(f.swa_ring_tight == true);
        assert(f.tc16_q4k_gm == true);
        assert(f.kvq_fuse_s2_gate == true);
        assert(f.kvq_tc_split == true);
        assert(f.batch_sync_consolidate == true);
        assert(f.prefill_chunk == 2048);
        assert(f.taps_bf16_override == 1);
        assert(f.vram_report == true);
        assert(f.kv_splits_t1 == 32);
        assert(f.kv_splits_t16 == 16);
        assert(f.fuse_s2_gate == false);
        assert(f.fuse_ffn_gu == false);
        assert(f.kv_tc_split == false);
        assert(f.kv_split == false);
        assert(f.fast_exp2 == true);
        assert(f.no_tc16 == true);
        assert(f.tap_pinned == true);
        assert(f.kv_flash_fp32 == true);
        assert(f.sm61_dp4a == true);
        assert(f.suffix == true);
        assert(f.spec_mode == SpecMode::Ze);
        assert(f.ze_spec() == true);
        assert(f.dflash_tree == true);
        assert(f.profile_ops == true);
        assert(f.peer_direct_signal == true);
        assert(f.nc_deq_mib == 96);
        assert(f.read_windows == 8);
        assert(f.cuda_visible_devices == "0,1");
        assert(f.hip_visible_devices == "1");
        assert(f.selector_host_override == 1);
        assert(f.selector_placement() == SelectorPlacement::HostPinned);
        assert(f.split_layer_override == 30);
        assert(f.split_target_free_mib == 2560);
        assert(f.draft_device == DraftDevicePref::Tail);
        assert(f.ncxv_threads == 4 && !f.ncxv_threads_invalid);
        assert(f.muse_prefill_duty == 50 && !f.muse_prefill_duty_invalid);
        assert(f.muse_cpu_ffn_q8 == true);
        assert(f.muse_interleave == true);
        assert(f.muse_host_embed == true);
        assert(f.muse_btime == false);
        assert(f.muse_hip_graph == true);
        assert(f.muse_cpu_ffn == true);
        assert(f.muse_hip_q4 == true);
    }

    // Strict rejection of bool words on integer env vars.
    {
        const EnvEntry bad_ints[] = {
            {"GLIMMER_PREFILL_CHUNK", "true"},
            {"GLIMMER_KV_SPLITS_T1", "on"},
            {"GLIMMER_KV_SPLITS_T16", "off"},
            {"GLIMMER_NC_DEQ_MIB", "true"},
            {"GLIMMER_READ_WINDOWS", "false"},
            {"GLIMMER_SPLIT_LAYER", "on"},
            {"GLIMMER_SPLIT_TARGET_FREE_MIB", "yes"},
            {"NCXV_THREADS", "0"},
            {"MUSE_PREFILL_DUTY", "101"},
        };
        const GlimmerRuntimeFlags f = GlimmerRuntimeFlags::from_lookup(make_lookup(bad_ints));
        assert(f.prefill_chunk == 0);
        assert(f.kv_splits_t1 == 64);
        assert(f.kv_splits_t16 == 0);
        assert(f.nc_deq_mib == -1);
        assert(f.read_windows == 1);
        assert(f.split_layer_override == 0);
        assert(f.split_target_free_mib == 0);
        assert(f.ncxv_threads == 0 && f.ncxv_threads_invalid == true);
        assert(f.muse_prefill_duty == 0 && f.muse_prefill_duty_invalid == true);
    }

    // NCXV_THREADS and MUSE_PREFILL_DUTY reject bool words too.
    for (const char* v : {"true", "on", "off", "-1", "0", ""}) {
        const EnvEntry e1[] = {{"NCXV_THREADS", v}};
        const EnvEntry e2[] = {{"MUSE_PREFILL_DUTY", v}};
        assert(GlimmerRuntimeFlags::from_lookup(make_lookup(e1)).ncxv_threads_invalid);
        assert(GlimmerRuntimeFlags::from_lookup(make_lookup(e2)).muse_prefill_duty_invalid);
    }

    // VisionGpuMode matrix (vision_gpu=false stays Off even if resident=true).
    {
        GlimmerRuntimeFlags f;
        assert(f.vision_gpu_mode() == VisionGpuMode::Off);
        f.vision_gpu_resident = true;
        assert(f.vision_gpu_mode() == VisionGpuMode::Off);
        f.vision_gpu = true;
        f.vision_gpu_resident = false;
        assert(f.vision_gpu_mode() == VisionGpuMode::Stream2Slot);
        f.vision_gpu_resident = true;
        assert(f.vision_gpu_mode() == VisionGpuMode::Resident);
    }
}

static void check_execution_builder() {
    // Missing launch config rejected.
    {
        const GlimmerBuildResult r = GlimmerExecutionBuilder{}.build();
        assert(!r && r.error == BuildError::invalid_config);
    }

    // Basic RTX 5090 single-GPU build.
    const DeviceProfile rtx5090 = make_gpu(Backend::cuda, 12, 0, 170, 512, 2400000, 32, 30, true);
    const DeviceProfile rtx4060ti = make_gpu(Backend::cuda, 8, 9, 34, 128, 2535000, 16, 15, true);
    const DeviceProfile rtx3060 = make_gpu(Backend::cuda, 8, 6, 28, 192, 1777000, 12, 11, true);

    {
        const GlimmerBuildResult r = GlimmerExecutionBuilder{}
            .with_launch(base_launch())
            .with_primary_device(rtx5090)
            .build();
        assert(static_cast<bool>(r) && r.error == BuildError::ok);
        assert(r.plan.backend == Backend::cuda);
        assert(!r.plan.is_dual_gpu());
        assert(r.plan.split_layer == 52);
        assert(r.plan.tail_device == 0);
        assert(r.plan.draft_device == 0);
        assert(r.plan.low_vram == false);
        assert(r.plan.taps_bf16 == false);
        assert(r.plan.prefill_chunk == 1024);
        assert(r.plan.effective_nc_deq_mib == 64);
        assert(r.plan.selector_placement == SelectorPlacement::Gpu);
        assert(r.plan.vision_gpu_mode == VisionGpuMode::Off);
    }

    // 12 GiB card -> low_vram=true, taps_bf16=true, prefill_chunk=256, nc_deq=48, selector=HostPinned.
    {
        const GlimmerBuildResult r = GlimmerExecutionBuilder{}
            .with_launch(base_launch())
            .with_primary_device(rtx3060)
            .build();
        assert(r.ok());
        assert(r.plan.low_vram == true);
        assert(r.plan.taps_bf16 == true);
        assert(r.plan.prefill_chunk == 256);
        assert(r.plan.effective_nc_deq_mib == 48);
        assert(r.plan.selector_placement == SelectorPlacement::HostPinned);
    }

    // 16 GiB card -> low_vram=true, prefill_chunk=512.
    {
        const GlimmerBuildResult r = GlimmerExecutionBuilder{}
            .with_launch(base_launch())
            .with_primary_device(rtx4060ti)
            .build();
        assert(r.ok());
        assert(r.plan.low_vram == true);
        assert(r.plan.prefill_chunk == 512);
        assert(r.plan.selector_placement == SelectorPlacement::HostPinned);
    }

    // SelectorPlacement overrides and !can_map_host_memory fallback.
    {
        GlimmerRuntimeFlags f;
        f.selector_host_override = 0; // force GPU
        const auto r1 = GlimmerExecutionBuilder{}
            .with_launch(base_launch())
            .with_flags(f)
            .with_primary_device(rtx3060)
            .build();
        assert(r1.ok() && r1.plan.selector_placement == SelectorPlacement::Gpu);

        f.selector_host_override = 1; // force host pinned
        const auto r2 = GlimmerExecutionBuilder{}
            .with_launch(base_launch())
            .with_flags(f)
            .with_primary_device(rtx5090)
            .build();
        assert(r2.ok() && r2.plan.selector_placement == SelectorPlacement::HostPinned);

        DeviceProfile no_map = rtx5090;
        no_map.can_map_host_memory = false;
        const auto r3 = GlimmerExecutionBuilder{}
            .with_launch(base_launch())
            .with_flags(f)
            .with_primary_device(no_map)
            .build();
        assert(r3.ok() && r3.plan.selector_placement == SelectorPlacement::Gpu);

        // Tight free VRAM on 32 GiB card triggers HostPinned under Auto.
        DeviceProfile tight_free = make_gpu(Backend::cuda, 12, 0, 170, 512, 2400000, 32, 3, true);
        f.selector_host_override = -1;
        const auto r4 = GlimmerExecutionBuilder{}
            .with_launch(base_launch())
            .with_flags(f)
            .with_primary_device(tight_free)
            .build();
        assert(r4.ok() && r4.plan.selector_placement == SelectorPlacement::HostPinned);
    }

    // NumericalContract & EvidenceKind rejections.
    {
        NumericalContract lossy{
            Quality::bounded_drift, Exactness::unchecked, 0, {Backend::cuda, Placement::all_gpu, 0}
        };
        const auto r1 = GlimmerExecutionBuilder{}
            .with_launch(base_launch())
            .with_primary_device(rtx5090)
            .with_contract(lossy)
            .build();
        assert(!r1 && r1.error == BuildError::invalid_contract);

        const auto r2 = GlimmerExecutionBuilder{}
            .with_launch(base_launch())
            .with_primary_device(rtx5090)
            .with_evidence(EvidenceKind::bounded_drift_gate)
            .build();
        assert(!r2 && r2.error == BuildError::invalid_contract);

        const auto r3 = GlimmerExecutionBuilder{}
            .with_launch(base_launch())
            .with_primary_device(rtx5090)
            .with_contract(NumericalContract::stock(Backend::hip, true))
            .with_evidence(EvidenceKind::bitwise_parity)
            .build();
        assert(!r3 && r3.error == BuildError::backend_mismatch);

        const auto r4 = GlimmerExecutionBuilder{}
            .with_launch(base_launch())
            .with_primary_device(rtx5090)
            .with_contract(NumericalContract::stock(Backend::cuda, true))
            .with_evidence(EvidenceKind::none)
            .build();
        assert(!r4 && r4.error == BuildError::evidence_missing);

        const auto r5 = GlimmerExecutionBuilder{}
            .with_launch(base_launch())
            .with_primary_device(rtx5090)
            .with_contract(NumericalContract::stock(Backend::cuda, false))
            .with_all_resident(true)
            .with_evidence(EvidenceKind::bitwise_parity)
            .build();
        assert(!r5 && r5.error == BuildError::invalid_contract);

        NumericalContract bad_ref{
            Quality::bitwise, Exactness::bit_exact, 12345, {Backend::cuda, Placement::all_gpu, 0}
        };
        const auto r6 = GlimmerExecutionBuilder{}
            .with_launch(base_launch())
            .with_primary_device(rtx5090)
            .with_contract(bad_ref)
            .with_evidence(EvidenceKind::bitwise_parity)
            .build();
        assert(!r6 && r6.error == BuildError::invalid_contract);

        const auto r7 = GlimmerExecutionBuilder{}
            .with_launch(base_launch())
            .with_primary_device(rtx5090)
            .with_contract(NumericalContract::stock(Backend::cuda, true))
            .with_evidence(EvidenceKind::bitwise_parity)
            .build();
        assert(r7.ok());
    }

    // Invalid env flags propagate BuildError::invalid_env.
    {
        GlimmerRuntimeFlags f;
        f.ncxv_threads_invalid = true;
        const auto r1 = GlimmerExecutionBuilder{}
            .with_launch(base_launch())
            .with_flags(f)
            .build();
        assert(!r1 && r1.error == BuildError::invalid_env);

        f = GlimmerRuntimeFlags{};
        f.muse_prefill_duty_invalid = true;
        const auto r2 = GlimmerExecutionBuilder{}
            .with_launch(base_launch())
            .with_flags(f)
            .build();
        assert(!r2 && r2.error == BuildError::invalid_env);
    }

    // Dual-GPU split & DrafterCapabilities placement.
    {
        GlimmerLaunchConfig dual = base_launch();
        dual.gpus = 2;

        // Missing secondary device.
        assert(GlimmerExecutionBuilder{}.with_launch(dual).with_primary_device(rtx5090).build().error ==
               BuildError::invalid_device);

        // Backend mismatch.
        const DeviceProfile rdna3 = make_gpu(Backend::hip, 11, 0, 96, 384, 2400000, 24, 22, true, 32);
        assert(GlimmerExecutionBuilder{}
                   .with_launch(dual)
                   .with_primary_device(rtx5090)
                   .with_secondary_device(rdna3)
                   .build()
                   .error == BuildError::backend_mismatch);

        // Auto asymmetric split puts more layers on RTX 5090 than RTX 4060 Ti.
        DrafterCapabilities df{};
        df.enabled = true;
        df.arch_key = "dflash";
        df.block_size = 16;
        df.num_tap_layers = 5;
        df.vocab_size = 202048;
        df.weight_bytes = 2ull * DeviceProfile::kGiB;
        df.lm_head_bytes = 1ull * DeviceProfile::kGiB;
        df.device_index = 0;
        assert(df.valid());

        const auto r = GlimmerExecutionBuilder{}
            .with_launch(dual)
            .with_primary_device(rtx5090)
            .with_secondary_device(rtx4060ti)
            .with_drafter(df)
            .build();
        assert(r.ok() && r.plan.is_dual_gpu());
        assert(r.plan.split_layer > 40 && r.plan.split_layer < 52);
        assert(r.plan.tail_device == 1);
        assert(r.plan.draft_device == 0); // faster GPU 0 with plenty of VRAM

        // Draft forced to tail.
        GlimmerRuntimeFlags ft;
        ft.draft_device = DraftDevicePref::Tail;
        const auto rt = GlimmerExecutionBuilder{}
            .with_launch(dual)
            .with_flags(ft)
            .with_primary_device(rtx5090)
            .with_secondary_device(rtx4060ti)
            .with_drafter(df)
            .build();
        assert(rt.ok() && rt.plan.draft_device == 1);

        // Auto with insufficient free VRAM on GPU 0 falls back to tail GPU 1.
        DeviceProfile low_free_5090 = rtx5090;
        low_free_5090.free_vram_bytes = 1ull * DeviceProfile::kGiB;
        const auto rf = GlimmerExecutionBuilder{}
            .with_launch(dual)
            .with_primary_device(low_free_5090)
            .with_secondary_device(rtx4060ti)
            .with_drafter(df)
            .build();
        assert(rf.ok() && rf.plan.draft_device == 1);

        // Explicit launch split override.
        dual.split_layer = 26;
        const auto rx = GlimmerExecutionBuilder{}
            .with_launch(dual)
            .with_primary_device(rtx5090)
            .with_secondary_device(rtx4060ti)
            .build();
        assert(rx.ok() && rx.plan.split_layer == 26);

        // Out-of-range split layer rejected.
        dual.split_layer = 52;
        assert(GlimmerExecutionBuilder{}
                   .with_launch(dual)
                   .with_primary_device(rtx5090)
                   .with_secondary_device(rtx4060ti)
                   .build()
                   .error == BuildError::invalid_split);

        // GLIMMER_SPLIT_TARGET_FREE_MIB bump works on equal-BW GPUs when GPU 0 has large free VRAM.
        GlimmerLaunchConfig dual_eq = base_launch();
        dual_eq.gpus = 2;
        GlimmerRuntimeFlags f_bump;
        f_bump.split_target_free_mib = 2048;
        const auto rb = GlimmerExecutionBuilder{}
            .with_launch(dual_eq)
            .with_flags(f_bump)
            .with_primary_device(rtx5090)
            .with_secondary_device(rtx5090)
            .build();
        assert(rb.ok() && rb.plan.split_layer > 26 && rb.plan.split_layer < 52);

        // gpus > 2 rejected.
        GlimmerLaunchConfig tri = base_launch();
        tri.gpus = 3;
        assert(GlimmerExecutionBuilder{}.with_launch(tri).with_primary_device(rtx5090).build().error ==
               BuildError::invalid_split);

        // Invalid DrafterCapabilities rejected.
        DrafterCapabilities bad_df = df;
        bad_df.block_size = 0;
        assert(!bad_df.valid());
        assert(GlimmerExecutionBuilder{}
                   .with_launch(base_launch())
                   .with_primary_device(rtx5090)
                   .with_drafter(bad_df)
                   .build()
                   .error == BuildError::invalid_drafter);

        DrafterCapabilities disabled_bad{};
        disabled_bad.enabled = false;
        disabled_bad.weight_bytes = 10;
        assert(!disabled_bad.valid());
    }

    // HIP validation via builder.
    {
        const DeviceProfile wave32 = make_gpu(Backend::hip, 11, 0, 96, 384, 2400000, 24, 22, true, 32);
        const DeviceProfile wave64 = make_gpu(Backend::hip, 9, 0, 60, 4096, 1725000, 16, 15, true, 64);
        assert(GlimmerExecutionBuilder{}.with_launch(base_launch()).with_primary_device(wave32).build().ok());
        assert(GlimmerExecutionBuilder{}.with_launch(base_launch()).with_primary_device(wave64).build().error ==
               BuildError::invalid_device);
        GlimmerLaunchConfig bad_hip = base_launch();
        bad_hip.max_context = 128;
        assert(GlimmerExecutionBuilder{}.with_launch(bad_hip).with_primary_device(wave32).build().error ==
               BuildError::invalid_hip_options);
    }

    // Vision GPU mode resolution through launch flag and runtime flags.
    {
        GlimmerLaunchConfig vis = base_launch();
        vis.vision_gpu = true;
        GlimmerRuntimeFlags f;
        f.vision_gpu_resident = false;
        assert(GlimmerExecutionBuilder{}.with_launch(vis).with_flags(f).build().plan.vision_gpu_mode ==
               VisionGpuMode::Stream2Slot);
        f.vision_gpu_resident = true;
        assert(GlimmerExecutionBuilder{}.with_launch(vis).with_flags(f).build().plan.vision_gpu_mode ==
               VisionGpuMode::Resident);
    }

    // nc_deq_mib = 0 means full (not overridden to 48/64).
    {
        GlimmerRuntimeFlags f;
        f.nc_deq_mib = 0;
        const auto r = GlimmerExecutionBuilder{}
            .with_launch(base_launch())
            .with_flags(f)
            .with_primary_device(rtx3060)
            .build();
        assert(r.ok() && r.plan.effective_nc_deq_mib == 0);
    }
}

int main() {
    check_descriptors();
    check_swa_resume();
    check_batch_policy();
    check_launch_and_hip_options();
    check_hip_device();
    check_int_and_enum_parsers();
    check_env_flags();
    check_execution_builder();
    check_image_placeholders();
    std::puts("glimmer_plan_test passed");
    return 0;
}
