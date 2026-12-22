#undef NDEBUG

#include "../src/glimmer/glimmer_artifact.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

using namespace strata::glimmer::artifact;

class GgufBuilder {
public:
    void set_version(uint32_t v) { version_ = v; }
    void set_magic(uint32_t m) { magic_ = m; }

    void kv_string(const std::string& k, const std::string& v) {
        Kv kv;
        kv.key = k;
        kv.type = GgufMetaType::String;
        push_str(kv.bytes, v);
        kvs_.push_back(std::move(kv));
    }

    void kv_u32(const std::string& k, uint32_t v) {
        Kv kv;
        kv.key = k;
        kv.type = GgufMetaType::U32;
        push_le32(kv.bytes, v);
        kvs_.push_back(std::move(kv));
    }

    void kv_i32(const std::string& k, int32_t v) {
        Kv kv;
        kv.key = k;
        kv.type = GgufMetaType::I32;
        push_le32(kv.bytes, static_cast<uint32_t>(v));
        kvs_.push_back(std::move(kv));
    }

    void kv_f32(const std::string& k, float v) {
        Kv kv;
        kv.key = k;
        kv.type = GgufMetaType::F32;
        uint32_t bits = 0;
        std::memcpy(&bits, &v, sizeof(bits));
        push_le32(kv.bytes, bits);
        kvs_.push_back(std::move(kv));
    }

    void kv_bool(const std::string& k, bool v) {
        Kv kv;
        kv.key = k;
        kv.type = GgufMetaType::Bool;
        kv.bytes.push_back(v ? 1u : 0u);
        kvs_.push_back(std::move(kv));
    }

    void kv_string_array(const std::string& k, const std::vector<std::string>& vals) {
        Kv kv;
        kv.key = k;
        kv.type = GgufMetaType::Array;
        push_le32(kv.bytes, static_cast<uint32_t>(GgufMetaType::String));
        push_le64(kv.bytes, static_cast<uint64_t>(vals.size()));
        for (const auto& s : vals) push_str(kv.bytes, s);
        kvs_.push_back(std::move(kv));
    }

    void kv_i32_array(const std::string& k, const std::vector<int32_t>& vals) {
        Kv kv;
        kv.key = k;
        kv.type = GgufMetaType::Array;
        push_le32(kv.bytes, static_cast<uint32_t>(GgufMetaType::I32));
        push_le64(kv.bytes, static_cast<uint64_t>(vals.size()));
        for (int32_t x : vals) push_le32(kv.bytes, static_cast<uint32_t>(x));
        kvs_.push_back(std::move(kv));
    }

    void kv_bool_array(const std::string& k, const std::vector<bool>& vals) {
        Kv kv;
        kv.key = k;
        kv.type = GgufMetaType::Array;
        push_le32(kv.bytes, static_cast<uint32_t>(GgufMetaType::Bool));
        push_le64(kv.bytes, static_cast<uint64_t>(vals.size()));
        for (bool x : vals) kv.bytes.push_back(x ? 1u : 0u);
        kvs_.push_back(std::move(kv));
    }

    void add_tensor(const std::string& name, const std::vector<uint64_t>& shape,
                    uint32_t type = 0u /* F32 */, bool append_payload = true) {
        Tensor t;
        t.name = name;
        t.shape = shape;
        t.type = type;
        t.offset = data_.size();
        tensors_.push_back(std::move(t));

        if (append_payload) {
            GgufTensorEntry te;
            te.name = name;
            te.shape = shape;
            te.type = type;
            te.offset = 0;
            uint64_t sz = 0;
            assert(tensor_payload_bytes(te, sz));
            data_.resize(data_.size() + static_cast<size_t>(sz), 0u);
            while ((data_.size() % 32u) != 0u) data_.push_back(0u);
        }
    }

    std::vector<uint8_t> build(bool include_data = true) const {
        std::vector<uint8_t> out;
        push_le32(out, magic_);
        push_le32(out, version_);
        push_le64(out, static_cast<uint64_t>(tensors_.size()));
        push_le64(out, static_cast<uint64_t>(kvs_.size()));
        for (const auto& kv : kvs_) {
            push_str(out, kv.key);
            push_le32(out, static_cast<uint32_t>(kv.type));
            out.insert(out.end(), kv.bytes.begin(), kv.bytes.end());
        }
        for (const auto& t : tensors_) {
            push_str(out, t.name);
            push_le32(out, static_cast<uint32_t>(t.shape.size()));
            for (uint64_t d : t.shape) push_le64(out, d);
            push_le32(out, t.type);
            push_le64(out, t.offset);
        }
        if (include_data) {
            while ((out.size() % 32u) != 0u) out.push_back(0u);
            out.insert(out.end(), data_.begin(), data_.end());
        }
        return out;
    }

private:
    struct Kv {
        std::string key;
        GgufMetaType type = GgufMetaType::U32;
        std::vector<uint8_t> bytes;
    };
    struct Tensor {
        std::string name;
        std::vector<uint64_t> shape;
        uint32_t type = 0;
        uint64_t offset = 0;
    };

    static void push_le32(std::vector<uint8_t>& buf, uint32_t v) {
        buf.push_back(static_cast<uint8_t>(v & 0xFFu));
        buf.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
        buf.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
        buf.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
    }

    static void push_le64(std::vector<uint8_t>& buf, uint64_t v) {
        push_le32(buf, static_cast<uint32_t>(v & 0xFFFFFFFFull));
        push_le32(buf, static_cast<uint32_t>((v >> 32) & 0xFFFFFFFFull));
    }

    static void push_str(std::vector<uint8_t>& buf, const std::string& s) {
        push_le64(buf, static_cast<uint64_t>(s.size()));
        buf.insert(buf.end(), s.begin(), s.end());
    }

    uint32_t magic_ = kGgufMagic;
    uint32_t version_ = kGgufVersion3;
    std::vector<Kv> kvs_;
    std::vector<Tensor> tensors_;
    std::vector<uint8_t> data_;
};

struct TempFileGuard {
    std::string path;
    explicit TempFileGuard(const std::string& tag, const std::vector<uint8_t>& bytes) {
        const auto dir = std::filesystem::temp_directory_path();
        path = (dir / ("strata_glimmer_art_test_" + tag + "_" + std::to_string(::getpid()) + ".gguf")).string();
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        assert(f.good());
        f.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        assert(f.good());
    }
    ~TempFileGuard() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
};

uint32_t f32_bits(float x) {
    uint32_t b = 0;
    std::memcpy(&b, &x, sizeof(b));
    return b;
}

float bits_f32(uint32_t b) {
    float x = 0.0f;
    std::memcpy(&x, &b, sizeof(x));
    return x;
}

void test_float_conversions() {
    // +0.0 and -0.0
    assert(f32_to_fp16_rne(0.0f) == 0x0000u);
    assert(f32_to_fp16_rne(-0.0f) == 0x8000u);
    assert(f32_bits(fp16_to_f32(0x0000u)) == 0x00000000u);
    assert(f32_bits(fp16_to_f32(0x8000u)) == 0x80000000u);

    // +Inf and -Inf
    assert(f32_to_fp16_rne(bits_f32(0x7F800000u)) == 0x7C00u);
    assert(f32_to_fp16_rne(bits_f32(0xFF800000u)) == 0xFC00u);
    assert(f32_bits(fp16_to_f32(0x7C00u)) == 0x7F800000u);
    assert(f32_bits(fp16_to_f32(0xFC00u)) == 0xFF800000u);

    // NaN stays NaN and is quieted.
    const uint16_t h_nan = f32_to_fp16_rne(bits_f32(0x7F800001u));
    assert((h_nan & 0x7C00u) == 0x7C00u && (h_nan & 0x0200u) != 0u);
    assert(std::isnan(fp16_to_f32(h_nan)));

    // Subnormal round-trip: smallest positive binary16 subnormal = 2^-24.
    const float min_sub = fp16_to_f32(0x0001u);
    assert(min_sub == std::ldexp(1.0f, -24));
    assert(f32_to_fp16_rne(min_sub) == 0x0001u);
    assert(f32_to_fp16_rne(-min_sub) == 0x8001u);
    assert(fp16_to_f32(0x03FFu) == std::ldexp(1023.0f, -24));
    assert(f32_to_fp16_rne(fp16_to_f32(0x03FFu)) == 0x03FFu);

    // Subnormal round-to-nearest-even ties.
    assert(f32_to_fp16_rne(std::ldexp(1.0f, -25)) == 0x0000u); // tie to even (0)
    assert(f32_to_fp16_rne(std::ldexp(3.0f, -25)) == 0x0002u); // tie to even (2)

    // Normal values and overflow.
    assert(f32_to_fp16_rne(1.0f) == 0x3C00u);
    assert(f32_to_fp16_rne(-2.0f) == 0xC000u);
    assert(fp16_to_f32(0x3C00u) == 1.0f);
    assert(fp16_to_f32(0xC000u) == -2.0f);
    assert(f32_to_fp16_rne(100000.0f) == 0x7C00u);
    assert(f32_to_fp16_rne(-100000.0f) == 0xFC00u);

    // Exhaustive bit-exact round-trip for every finite binary16 value.
    for (uint32_t h = 0; h < 65536u; ++h) {
        const uint16_t hv = static_cast<uint16_t>(h);
        if ((hv & 0x7C00u) == 0x7C00u && (hv & 0x03FFu) != 0u) continue;
        const float fv = fp16_to_f32(hv);
        assert(f32_to_fp16_rne(fv) == hv);
    }

    // BF16 edge cases: +0, -0, +Inf, -Inf, NaN, RNE tie-breaking.
    assert(f32_to_bf16_rne(0.0f) == 0x0000u);
    assert(f32_to_bf16_rne(-0.0f) == 0x8000u);
    assert(f32_bits(bf16_to_f32(0x8000u)) == 0x80000000u);
    assert(f32_to_bf16_rne(bits_f32(0x7F800000u)) == 0x7F80u);
    assert(f32_to_bf16_rne(bits_f32(0xFF800000u)) == 0xFF80u);
    const uint16_t b_nan = f32_to_bf16_rne(bits_f32(0x7F800001u));
    assert((b_nan & 0x7F80u) == 0x7F80u && (b_nan & 0x0040u) != 0u);
    // Tie at 0x3F808000 -> even (0x3F80); tie at 0x3F818000 -> even (0x3F82).
    assert(f32_to_bf16_rne(bits_f32(0x3F808000u)) == 0x3F80u);
    assert(f32_to_bf16_rne(bits_f32(0x3F818000u)) == 0x3F82u);
}

GgufBuilder make_target_builder(const std::string& arch = "muse-glimmer", bool omit_q = false,
                                bool use_q8_1 = false) {
    constexpr int n_layers = 2;
    constexpr int n_embd = 32;
    constexpr int n_ff = 64;
    constexpr int n_head = 4;
    constexpr int n_kv = 2;
    constexpr int head_dim = 8;
    constexpr int vocab = 16;
    const std::string kp = arch + ".";

    GgufBuilder b;
    b.kv_string("general.architecture", arch);
    b.kv_i32(kp + "block_count", n_layers);
    b.kv_i32(kp + "embedding_length", n_embd);
    b.kv_i32(kp + "feed_forward_length", n_ff);
    b.kv_i32(kp + "attention.head_count", n_head);
    b.kv_i32(kp + "attention.head_count_kv", n_kv);
    b.kv_i32(kp + "attention.key_length", head_dim);
    b.kv_i32(kp + "attention.value_length", head_dim);
    b.kv_i32(kp + "attention.sliding_window", 64);
    b.kv_f32(kp + "attention.layer_norm_rms_epsilon", 1e-5f);
    b.kv_f32(kp + "rope.freq_base", 500000.0f);
    b.kv_f32(kp + "final_logit_softcapping", 20.0f);
    b.kv_f32(kp + "logit_scale", 1.0f);
    b.kv_bool_array(kp + "attention.sliding_window_pattern", {true, false});

    // Tokenizer metadata.
    b.kv_string("tokenizer.ggml.pre", "muse");
    b.kv_string("tokenizer.chat_template", "{{ prompt }}");
    b.kv_string_array("tokenizer.ggml.tokens", {"<bos>", "<eos>", "hello", " world"});
    b.kv_string_array("tokenizer.ggml.merges", {"h e", "l l"});
    b.kv_i32_array("tokenizer.ggml.token_type", {3, 3, 1, 1});
    b.kv_i32("tokenizer.ggml.bos_token_id", 0);
    b.kv_i32("tokenizer.ggml.eos_token_id", 1);
    b.kv_i32("tokenizer.ggml.eot_token_id", 2);
    b.kv_bool("tokenizer.ggml.add_bos_token", false);

    b.add_tensor("token_embd.weight", {n_embd, vocab}, 30u /* BF16 */);
    b.add_tensor("output_norm.weight", {n_embd}, 0u /* F32 */);
    b.add_tensor("output.weight", {n_embd, vocab}, 1u /* F16 */);

    const uint64_t q_dim = n_head * head_dim;
    const uint64_t kv_dim = n_kv * head_dim;
    for (int l = 0; l < n_layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        b.add_tensor(p + "attn_norm.weight", {n_embd}, 0u);
        b.add_tensor(p + "post_attention_norm.weight", {n_embd}, 0u);
        b.add_tensor(p + "ffn_norm.weight", {n_embd}, 0u);
        b.add_tensor(p + "post_ffw_norm.weight", {n_embd}, 0u);
        b.add_tensor(p + "attn_q_norm.weight", {head_dim}, 0u);
        b.add_tensor(p + "attn_k_norm.weight", {head_dim}, 0u);
        if (!omit_q) {
            b.add_tensor(p + "attn_q.weight", {n_embd, q_dim}, use_q8_1 ? 9u : 8u /* Q8_0 */);
        }
        b.add_tensor(p + "attn_k.weight", {n_embd, kv_dim}, 0u);
        b.add_tensor(p + "attn_v.weight", {n_embd, kv_dim}, 0u);
        b.add_tensor(p + "attn_gate.weight", {n_embd, q_dim}, 0u);
        b.add_tensor(p + "attn_output.weight", {q_dim, n_embd}, 0u);
        b.add_tensor(p + "ffn_gate.weight", {n_embd, n_ff}, 0u);
        b.add_tensor(p + "ffn_up.weight", {n_embd, n_ff}, 0u);
        b.add_tensor(p + "ffn_down.weight", {n_ff, n_embd}, 0u);
    }
    return b;
}

GgufBuilder make_dflash_builder(bool bad_target_layer = false) {
    constexpr int n_layers = 1;
    constexpr int n_embd = 32;
    constexpr int n_ff = 64;
    constexpr int n_head = 4;
    constexpr int n_kv = 2;
    constexpr int head_dim = 8;
    constexpr int rank = 8;
    constexpr int vocab = 16;
    constexpr int conv_proj_out = 16;

    GgufBuilder b;
    b.kv_string("general.architecture", "dflash");
    b.kv_i32("dflash.block_count", n_layers);
    b.kv_i32("dflash.embedding_length", n_embd);
    b.kv_i32("dflash.feed_forward_length", n_ff);
    b.kv_i32("dflash.attention.head_count", n_head);
    b.kv_i32("dflash.attention.head_count_kv", n_kv);
    b.kv_i32("dflash.attention.key_length", head_dim);
    b.kv_i32("dflash.attention.sliding_window", 64);
    b.kv_i32("dflash.block_size", 8);
    b.kv_i32("dflash.conv_kernel_size", 2);
    b.kv_i32("dflash.conv_group_size", 4);
    b.kv_i32("dflash.selector_rank", rank);
    b.kv_i32("dflash.selector_top_k", 4);
    b.kv_i32("tokenizer.ggml.mask_token_id", 15);
    b.kv_i32_array("dflash.target_layers", bad_target_layer ? std::vector<int32_t>{1, 9}
                                                              : std::vector<int32_t>{1, 2});

    b.add_tensor("fc.weight", {static_cast<uint64_t>(2 * n_embd), n_embd}, 0u);
    b.add_tensor("enc.output_norm.weight", {n_embd}, 0u);
    b.add_tensor("output_norm.weight", {n_embd}, 0u);
    b.add_tensor("selector_hidden.weight", {n_embd, rank}, 0u);
    b.add_tensor("selector_predecessor.weight", {rank, vocab}, 30u);
    b.add_tensor("selector_successor.weight", {rank, vocab}, 30u);

    const uint64_t q_dim = n_head * head_dim;
    const uint64_t kv_dim = n_kv * head_dim;
    const std::string p = "blk.0.";
    b.add_tensor(p + "attn_norm.weight", {n_embd}, 0u);
    b.add_tensor(p + "ffn_norm.weight", {n_embd}, 0u);
    b.add_tensor(p + "attn_q_norm.weight", {head_dim}, 0u);
    b.add_tensor(p + "attn_k_norm.weight", {head_dim}, 0u);
    b.add_tensor(p + "attn_q.weight", {n_embd, q_dim}, 0u);
    b.add_tensor(p + "attn_k.weight", {n_embd, kv_dim}, 0u);
    b.add_tensor(p + "attn_v.weight", {n_embd, kv_dim}, 0u);
    b.add_tensor(p + "attn_output.weight", {q_dim, n_embd}, 0u);
    b.add_tensor(p + "ffn_gate.weight", {n_embd, n_ff}, 0u);
    b.add_tensor(p + "ffn_up.weight", {n_embd, n_ff}, 0u);
    b.add_tensor(p + "ffn_down.weight", {n_ff, n_embd}, 0u);
    b.add_tensor(p + "attn_conv_base", {4 * n_embd}, 0u);
    b.add_tensor(p + "attn_conv_proj.weight", {n_embd, conv_proj_out}, 0u);
    b.add_tensor(p + "ffn_conv_base", {4 * n_embd}, 0u);
    b.add_tensor(p + "ffn_conv_proj.weight", {n_embd, conv_proj_out}, 0u);
    return b;
}

void test_positive_target_and_tokenizer() {
    for (const std::string& arch : {std::string("muse-glimmer"), std::string("muse_glimmer")}) {
        const auto bytes = make_target_builder(arch).build();
        TempFileGuard tmp("target_" + arch, bytes);

        GgufArtifact art;
        std::string err;
        assert(parse_gguf_v3_file(tmp.path, art, err));
        assert(art.version == 3u);

        TargetArtifactSpec spec;
        assert(validate_target_artifact(art, spec, err, true));
        assert(spec.arch_key == arch);
        assert(spec.n_layers == 2);
        assert(spec.n_embd == 32);
        assert(spec.vocab_size == 16);
        assert(spec.has_explicit_output_weight);
        assert(spec.sw_pattern.size() == 2u && spec.sw_pattern[0] == 1u && spec.sw_pattern[1] == 0u);

        TokenizerMetadata tok;
        assert(extract_tokenizer_metadata(art, tok, err));
        assert(tok.pre == "muse");
        assert(tok.chat_template == "{{ prompt }}");
        assert(tok.tokens.size() == 4u && tok.tokens[2] == "hello");
        assert(tok.merges.size() == 2u && tok.merges[1] == "l l");
        assert(tok.token_types.size() == 4u && tok.token_types[0] == 3);
        assert(tok.has_bos && tok.bos_token_id == 0);
        assert(tok.has_eos && tok.eos_token_id == 1);
        assert(tok.has_eot && tok.eot_token_id == 2);
        assert(!tok.add_bos_token);

        TokenizerMetadata tok_from_file;
        assert(read_tokenizer_metadata_file(tmp.path, tok_from_file, err));
        assert(tok_from_file.tokens == tok.tokens);
    }
}

void test_positive_dflash() {
    const auto bytes = make_dflash_builder(false).build();
    TempFileGuard tmp("dflash_ok", bytes);

    GgufArtifact art;
    std::string err;
    assert(parse_gguf_v3_file(tmp.path, art, err));

    DraftArtifactSpec ds;
    assert(validate_dflash_artifact(art, 2, 32, 16, ds, err, 16, 16));
    assert(ds.arch_key == "dflash");
    assert(ds.n_layers == 1);
    assert(ds.block_size == 8);
    assert(ds.target_layers.size() == 2u && ds.target_layers[0] == 1 && ds.target_layers[1] == 2);
}

void test_negative_cases() {
    GgufArtifact art;
    std::string err;

    // Bad magic.
    {
        GgufBuilder b;
        b.set_magic(0xDEADBEEFu);
        const auto bytes = b.build();
        assert(!parse_gguf_v3_buffer(bytes.data(), bytes.size(), art, err));
    }
    // Wrong version.
    {
        GgufBuilder b;
        b.set_version(2u);
        const auto bytes = b.build();
        assert(!parse_gguf_v3_buffer(bytes.data(), bytes.size(), art, err));
    }
    // Truncated header.
    {
        const uint8_t tiny[4] = {'G', 'G', 'U', 'F'};
        assert(!parse_gguf_v3_buffer(tiny, sizeof(tiny), art, err));
    }
    // Truncated data section with tensors.
    {
        const auto bytes = make_target_builder().build(false);
        assert(!parse_gguf_v3_buffer(bytes.data(), bytes.size(), art, err));
    }
    // Missing required tensor.
    {
        const auto bytes = make_target_builder("muse-glimmer", true, false).build();
        TempFileGuard tmp("missing_q", bytes);
        assert(parse_gguf_v3_file(tmp.path, art, err));
        TargetArtifactSpec spec;
        assert(!validate_target_artifact(art, spec, err));
    }
    // Disallowed Q8_1 weight type.
    {
        const auto bytes = make_target_builder("muse-glimmer", false, true).build();
        assert(parse_gguf_v3_buffer(bytes.data(), bytes.size(), art, err));
        TargetArtifactSpec spec;
        assert(!validate_target_artifact(art, spec, err));
    }
    // Out-of-range DFlash target_layers.
    {
        const auto bytes = make_dflash_builder(true).build();
        assert(parse_gguf_v3_buffer(bytes.data(), bytes.size(), art, err));
        DraftArtifactSpec ds;
        assert(!validate_dflash_artifact(art, 2, 32, 16, ds, err, 16, 16));
    }
    // Overflowing array size in metadata KV.
    {
        std::vector<uint8_t> raw;
        auto p32 = [&](uint32_t v) {
            raw.push_back(static_cast<uint8_t>(v));
            raw.push_back(static_cast<uint8_t>(v >> 8));
            raw.push_back(static_cast<uint8_t>(v >> 16));
            raw.push_back(static_cast<uint8_t>(v >> 24));
        };
        auto p64 = [&](uint64_t v) {
            p32(static_cast<uint32_t>(v));
            p32(static_cast<uint32_t>(v >> 32));
        };
        p32(kGgufMagic);
        p32(kGgufVersion3);
        p64(0u); // n_tensors
        p64(1u); // n_kv
        p64(1u);
        raw.push_back('x');
        p32(static_cast<uint32_t>(GgufMetaType::Array));
        p32(static_cast<uint32_t>(GgufMetaType::U64));
        p64(0xFFFFFFFFFFFFFFFFull);
        assert(!parse_gguf_v3_buffer(raw.data(), raw.size(), art, err));
    }
    // Duplicate tensor name rejected.
    {
        GgufBuilder b;
        b.add_tensor("dup.weight", {32, 32}, 0u);
        b.add_tensor("dup.weight", {32, 32}, 0u);
        const auto bytes = b.build();
        assert(!parse_gguf_v3_buffer(bytes.data(), bytes.size(), art, err));
    }
}

} // namespace

int main() {
    test_float_conversions();
    test_positive_target_and_tokenizer();
    test_positive_dflash();
    test_negative_cases();
    std::puts("glimmer_artifact_test passed");
    return 0;
}
