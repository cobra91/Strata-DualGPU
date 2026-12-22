#pragma once
// engine/src/glimmer/glimmer_artifact.hpp - Pure host GGUF v3 parser, tensor-contract validator,
// canonical FP16/BF16 <-> FP32 conversions, and tokenizer metadata extractor for Muse-Glimmer.
//
// Host-only C++17/C++20 header: zero GPU runtime dependencies, 0-ULP bit-exact IEEE-754 helpers.

#include "glimmer_plan.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace strata::glimmer::artifact {

// ---- Endian-safe little-endian decoding helpers ----

inline constexpr uint16_t read_le_u16(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(p[0]) |
           (static_cast<uint16_t>(p[1]) << 8);
}

inline constexpr uint32_t read_le_u32(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

inline constexpr uint64_t read_le_u64(const uint8_t* p) noexcept {
    return static_cast<uint64_t>(read_le_u32(p)) |
           (static_cast<uint64_t>(read_le_u32(p + 4)) << 32);
}

inline constexpr int8_t read_le_i8(const uint8_t* p) noexcept {
    return static_cast<int8_t>(p[0]);
}

inline constexpr int16_t read_le_i16(const uint8_t* p) noexcept {
    return static_cast<int16_t>(read_le_u16(p));
}

inline constexpr int32_t read_le_i32(const uint8_t* p) noexcept {
    return static_cast<int32_t>(read_le_u32(p));
}

inline constexpr int64_t read_le_i64(const uint8_t* p) noexcept {
    return static_cast<int64_t>(read_le_u64(p));
}

inline float read_le_f32(const uint8_t* p) noexcept {
    const uint32_t bits = read_le_u32(p);
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline double read_le_f64(const uint8_t* p) noexcept {
    const uint64_t bits = read_le_u64(p);
    double out = 0.0;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

// ---- Canonical FP16/BF16 <-> FP32 conversions (0-ULP bit-exact, round-to-nearest-even) ----

inline float fp16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    uint32_t mant = static_cast<uint32_t>(h) & 0x03FFu;
    uint32_t bits = 0;

    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            // Normalize binary16 subnormal: value = (-1)^s * mant * 2^-24.
            exp = 113u; // 127 - 14
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        if (mant == 0u) {
            bits = sign | 0x7F800000u;
        } else {
            // Preserve sign and payload bits, canonicalize to quiet NaN.
            bits = sign | 0x7FC00000u | (mant << 13);
        }
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }

    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline uint16_t f32_to_fp16_rne(float x) noexcept {
    uint32_t bits = 0;
    std::memcpy(&bits, &x, sizeof(bits));

    const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
    const uint32_t exp = (bits >> 23) & 0xFFu;
    const uint32_t mant = bits & 0x007FFFFFu;

    if (exp == 0xFFu) {
        if (mant == 0u) {
            return static_cast<uint16_t>(sign | 0x7C00u); // +-Inf
        }
        // NaN: preserve sign and upper payload bits, always quiet.
        const uint16_t payload = static_cast<uint16_t>((mant >> 13) & 0x03FFu);
        return static_cast<uint16_t>(sign | 0x7E00u | payload);
    }

    const int32_t unbiased = static_cast<int32_t>(exp) - 127;
    if (unbiased > 15) {
        return static_cast<uint16_t>(sign | 0x7C00u); // overflow to +-Inf
    }

    if (unbiased < -14) {
        // Subnormal or underflow to signed zero.
        if (unbiased < -25) {
            return sign;
        }
        const uint32_t full_mant = mant | 0x00800000u;
        const uint32_t shift = static_cast<uint32_t>(-1 - unbiased); // 14..24
        if (shift > 24u) {
            // Half-way case for exp == -25: rounds to smallest subnormal iff mant > 0.
            return (mant != 0u) ? static_cast<uint16_t>(sign | 0x0001u) : sign;
        }
        const uint32_t sub = full_mant >> shift;
        const uint32_t rem_mask = (1u << shift) - 1u;
        const uint32_t rem = full_mant & rem_mask;
        const uint32_t half = 1u << (shift - 1u);
        const bool round_up = (rem > half) || (rem == half && (sub & 1u) != 0u);
        return static_cast<uint16_t>(sign | (sub + (round_up ? 1u : 0u)));
    }

    const uint32_t half_exp = static_cast<uint32_t>(unbiased + 15);
    const uint32_t rounded_mant = mant + 0x0FFFu + ((mant >> 13) & 1u);
    if (rounded_mant & 0x00800000u) {
        const uint32_t carry_exp = half_exp + 1u;
        if (carry_exp >= 31u) {
            return static_cast<uint16_t>(sign | 0x7C00u);
        }
        return static_cast<uint16_t>(sign | (carry_exp << 10));
    }
    return static_cast<uint16_t>(sign | (half_exp << 10) | (rounded_mant >> 13));
}

inline float bf16_to_f32(uint16_t b) noexcept {
    const uint32_t bits = static_cast<uint32_t>(b) << 16;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline uint16_t f32_to_bf16_rne(float x) noexcept {
    uint32_t bits = 0;
    std::memcpy(&bits, &x, sizeof(bits));
    if ((bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0u) {
        return static_cast<uint16_t>((bits >> 16) | 0x0040u);
    }
    const uint32_t round_bias = 0x7FFFu + ((bits >> 16) & 1u);
    return static_cast<uint16_t>((bits + round_bias) >> 16);
}

// ---- GGUF v3 block geometry (supported weight types for Glimmer) ----

inline constexpr bool tensor_block_geometry(uint32_t type_id, int& elems_per_block, int& bytes_per_block) noexcept {
    switch (type_id) {
    case 0:  elems_per_block = 1;   bytes_per_block = 4;   return true; // F32
    case 1:  elems_per_block = 1;   bytes_per_block = 2;   return true; // F16
    case 2:  elems_per_block = 32;  bytes_per_block = 18;  return true; // Q4_0
    case 3:  elems_per_block = 32;  bytes_per_block = 20;  return true; // Q4_1
    case 6:  elems_per_block = 32;  bytes_per_block = 22;  return true; // Q5_0
    case 7:  elems_per_block = 32;  bytes_per_block = 24;  return true; // Q5_1
    case 8:  elems_per_block = 32;  bytes_per_block = 34;  return true; // Q8_0
    case 9:  elems_per_block = 32;  bytes_per_block = 36;  return true; // Q8_1 (activation only)
    case 10: elems_per_block = 256; bytes_per_block = 84;  return true; // Q2_K
    case 11: elems_per_block = 256; bytes_per_block = 110; return true; // Q3_K
    case 12: elems_per_block = 256; bytes_per_block = 144; return true; // Q4_K
    case 13: elems_per_block = 256; bytes_per_block = 176; return true; // Q5_K
    case 14: elems_per_block = 256; bytes_per_block = 210; return true; // Q6_K
    case 16: elems_per_block = 256; bytes_per_block = 66;  return true; // IQ2_XXS
    case 17: elems_per_block = 256; bytes_per_block = 74;  return true; // IQ2_XS
    case 18: elems_per_block = 256; bytes_per_block = 98;  return true; // IQ3_XXS
    case 19: elems_per_block = 256; bytes_per_block = 50;  return true; // IQ1_S
    case 20: elems_per_block = 32;  bytes_per_block = 18;  return true; // IQ4_NL
    case 21: elems_per_block = 256; bytes_per_block = 110; return true; // IQ3_S
    case 22: elems_per_block = 256; bytes_per_block = 82;  return true; // IQ2_S
    case 23: elems_per_block = 256; bytes_per_block = 136; return true; // IQ4_XS
    case 29: elems_per_block = 256; bytes_per_block = 56;  return true; // IQ1_M
    case 30: elems_per_block = 1;   bytes_per_block = 2;   return true; // BF16
    case 39: elems_per_block = 32;  bytes_per_block = 17;  return true; // MXFP4
    case 42: elems_per_block = 64;  bytes_per_block = 18;  return true; // Q2_0
    default: return false;
    }
}

inline constexpr bool is_supported_weight_type(uint32_t type_id) noexcept {
    if (type_id == 9u) return false; // Q8_1 is activation layout only.
    int elems = 0;
    int bytes = 0;
    return tensor_block_geometry(type_id, elems, bytes);
}

// ---- GGUF v3 pure host types and parser ----

inline constexpr uint32_t kGgufMagic = 0x46554747u; // "GGUF" little-endian
inline constexpr uint32_t kGgufVersion3 = 3u;
inline constexpr uint64_t kDefaultAlignment = 32u;

enum class GgufMetaType : uint32_t {
    U8 = 0,
    I8 = 1,
    U16 = 2,
    I16 = 3,
    U32 = 4,
    I32 = 5,
    F32 = 6,
    Bool = 7,
    String = 8,
    Array = 9,
    U64 = 10,
    I64 = 11,
    F64 = 12
};

inline constexpr bool is_int_meta_type(GgufMetaType t) noexcept {
    return t == GgufMetaType::U8 || t == GgufMetaType::I8 ||
           t == GgufMetaType::U16 || t == GgufMetaType::I16 ||
           t == GgufMetaType::U32 || t == GgufMetaType::I32 ||
           t == GgufMetaType::U64 || t == GgufMetaType::I64;
}

inline constexpr bool is_float_meta_type(GgufMetaType t) noexcept {
    return t == GgufMetaType::F32 || t == GgufMetaType::F64;
}

inline constexpr uint64_t scalar_meta_size(GgufMetaType t) noexcept {
    switch (t) {
    case GgufMetaType::U8:
    case GgufMetaType::I8:
    case GgufMetaType::Bool:
        return 1u;
    case GgufMetaType::U16:
    case GgufMetaType::I16:
        return 2u;
    case GgufMetaType::U32:
    case GgufMetaType::I32:
    case GgufMetaType::F32:
        return 4u;
    case GgufMetaType::U64:
    case GgufMetaType::I64:
    case GgufMetaType::F64:
        return 8u;
    default:
        return 0u;
    }
}

struct GgufKvValue {
    GgufMetaType type = GgufMetaType::U32;
    uint64_t u = 0;
    int64_t i = 0;
    double f = 0.0;
    bool b = false;
    std::string s;
    GgufMetaType elem_type = GgufMetaType::U32;
    uint64_t array_count = 0;
    std::vector<GgufKvValue> items;

    bool is_signed_int() const noexcept {
        return type == GgufMetaType::I8 || type == GgufMetaType::I16 ||
               type == GgufMetaType::I32 || type == GgufMetaType::I64;
    }

    bool as_i64(int64_t& out) const noexcept {
        if (!is_int_meta_type(type)) return false;
        if (is_signed_int()) {
            out = i;
            return true;
        }
        if (u > static_cast<uint64_t>((std::numeric_limits<int64_t>::max)())) {
            return false;
        }
        out = static_cast<int64_t>(u);
        return true;
    }

    bool as_double(double& out) const noexcept {
        if (is_float_meta_type(type)) {
            out = f;
            return true;
        }
        if (is_int_meta_type(type)) {
            out = is_signed_int() ? static_cast<double>(i) : static_cast<double>(u);
            return true;
        }
        return false;
    }
};

struct GgufTensorEntry {
    std::string name;
    std::vector<uint64_t> shape;
    uint32_t type = 0;
    uint64_t offset = 0;
};

inline bool tensor_payload_bytes(const GgufTensorEntry& t, uint64_t& out_bytes) noexcept {
    int elems_per_block = 0;
    int bytes_per_block = 0;
    if (t.shape.empty() || !tensor_block_geometry(t.type, elems_per_block, bytes_per_block)) {
        return false;
    }
    if (elems_per_block <= 0 || bytes_per_block <= 0) return false;
    if ((t.shape[0] % static_cast<uint64_t>(elems_per_block)) != 0u) return false;

    uint64_t total_elems = 1u;
    for (uint64_t d : t.shape) {
        if (d == 0u || total_elems > (std::numeric_limits<uint64_t>::max)() / d) {
            return false;
        }
        total_elems *= d;
    }
    const uint64_t blocks = total_elems / static_cast<uint64_t>(elems_per_block);
    if (blocks > (std::numeric_limits<uint64_t>::max)() / static_cast<uint64_t>(bytes_per_block)) {
        return false;
    }
    out_bytes = blocks * static_cast<uint64_t>(bytes_per_block);
    return true;
}

struct GgufParseOptions {
    uint64_t max_string_bytes = 64ull * 1024ull * 1024ull;
    uint64_t max_kv_count = 1ull << 20;
    uint64_t max_tensor_count = 1ull << 20;
    uint64_t max_array_count = 1ull << 24;
    uint64_t max_array_keep = 1ull << 22;
    int max_nesting_depth = 2;
    bool allow_truncated_data_section = false;
};

struct GgufArtifact {
    uint32_t version = 0;
    uint64_t alignment = kDefaultAlignment;
    uint64_t header_bytes = 0;
    uint64_t data_start = 0;
    uint64_t file_size = 0;
    std::map<std::string, GgufKvValue> metadata;
    std::vector<GgufTensorEntry> tensors;
    std::map<std::string, size_t> tensor_index;

    const GgufKvValue* find_meta(const std::string& key) const noexcept {
        const auto it = metadata.find(key);
        return (it == metadata.end()) ? nullptr : &it->second;
    }

    const GgufTensorEntry* find_tensor(const std::string& name) const noexcept {
        const auto it = tensor_index.find(name);
        return (it == tensor_index.end()) ? nullptr : &tensors[it->second];
    }

    bool tensor_in_bounds(const GgufTensorEntry& t, uint64_t* out_bytes = nullptr) const noexcept {
        uint64_t bytes = 0;
        if (!tensor_payload_bytes(t, bytes)) return false;
        if (file_size < data_start) return false;
        const uint64_t payload_size = file_size - data_start;
        if (t.offset > payload_size || bytes > payload_size - t.offset) return false;
        if (out_bytes) *out_bytes = bytes;
        return true;
    }
};

namespace detail {

class ByteCursor {
public:
    ByteCursor(const uint8_t* data, size_t size) noexcept : data_(data), size_(size) {}

    bool read_bytes(uint64_t n, const uint8_t*& out) noexcept {
        if (n > static_cast<uint64_t>(size_ - pos_)) return false;
        out = data_ + pos_;
        pos_ += static_cast<size_t>(n);
        return true;
    }

    bool read_u8(uint8_t& out) noexcept {
        const uint8_t* p = nullptr;
        if (!read_bytes(1u, p)) return false;
        out = p[0];
        return true;
    }

    bool read_u32(uint32_t& out) noexcept {
        const uint8_t* p = nullptr;
        if (!read_bytes(4u, p)) return false;
        out = read_le_u32(p);
        return true;
    }

    bool read_u64(uint64_t& out) noexcept {
        const uint8_t* p = nullptr;
        if (!read_bytes(8u, p)) return false;
        out = read_le_u64(p);
        return true;
    }

    bool read_string(std::string& out, uint64_t max_bytes, std::string& err) {
        uint64_t len = 0;
        if (!read_u64(len)) {
            err = "GGUF: truncated string length";
            return false;
        }
        if (len > max_bytes) {
            err = "GGUF: string length exceeds limit";
            return false;
        }
        const uint8_t* p = nullptr;
        if (!read_bytes(len, p)) {
            err = "GGUF: truncated string payload";
            return false;
        }
        out.assign(reinterpret_cast<const char*>(p), static_cast<size_t>(len));
        return true;
    }

    bool read_kv_value(GgufMetaType type, const GgufParseOptions& opts, int depth,
                       GgufKvValue& out, std::string& err) {
        if (depth > opts.max_nesting_depth) {
            err = "GGUF: metadata array nesting too deep";
            return false;
        }
        out = GgufKvValue{};
        out.type = type;

        const uint8_t* p = nullptr;
        switch (type) {
        case GgufMetaType::U8:
            if (!read_bytes(1u, p)) { err = "GGUF: truncated U8 value"; return false; }
            out.u = p[0];
            return true;
        case GgufMetaType::I8:
            if (!read_bytes(1u, p)) { err = "GGUF: truncated I8 value"; return false; }
            out.i = read_le_i8(p);
            out.u = static_cast<uint64_t>(out.i);
            return true;
        case GgufMetaType::U16:
            if (!read_bytes(2u, p)) { err = "GGUF: truncated U16 value"; return false; }
            out.u = read_le_u16(p);
            return true;
        case GgufMetaType::I16:
            if (!read_bytes(2u, p)) { err = "GGUF: truncated I16 value"; return false; }
            out.i = read_le_i16(p);
            out.u = static_cast<uint64_t>(out.i);
            return true;
        case GgufMetaType::U32:
            if (!read_bytes(4u, p)) { err = "GGUF: truncated U32 value"; return false; }
            out.u = read_le_u32(p);
            return true;
        case GgufMetaType::I32:
            if (!read_bytes(4u, p)) { err = "GGUF: truncated I32 value"; return false; }
            out.i = read_le_i32(p);
            out.u = static_cast<uint64_t>(out.i);
            return true;
        case GgufMetaType::F32:
            if (!read_bytes(4u, p)) { err = "GGUF: truncated F32 value"; return false; }
            out.f = static_cast<double>(read_le_f32(p));
            return true;
        case GgufMetaType::Bool:
            if (!read_bytes(1u, p)) { err = "GGUF: truncated BOOL value"; return false; }
            out.b = (p[0] != 0u);
            out.u = out.b ? 1u : 0u;
            return true;
        case GgufMetaType::String:
            return read_string(out.s, opts.max_string_bytes, err);
        case GgufMetaType::U64:
            if (!read_bytes(8u, p)) { err = "GGUF: truncated U64 value"; return false; }
            out.u = read_le_u64(p);
            return true;
        case GgufMetaType::I64:
            if (!read_bytes(8u, p)) { err = "GGUF: truncated I64 value"; return false; }
            out.i = read_le_i64(p);
            out.u = static_cast<uint64_t>(out.i);
            return true;
        case GgufMetaType::F64:
            if (!read_bytes(8u, p)) { err = "GGUF: truncated F64 value"; return false; }
            out.f = read_le_f64(p);
            return true;
        case GgufMetaType::Array: {
            uint32_t raw_elem = 0;
            uint64_t count = 0;
            if (!read_u32(raw_elem) || !read_u64(count)) {
                err = "GGUF: truncated metadata array header";
                return false;
            }
            if (raw_elem > static_cast<uint32_t>(GgufMetaType::F64)) {
                err = "GGUF: unknown metadata array element type";
                return false;
            }
            if (count > opts.max_array_count) {
                err = "GGUF: metadata array count exceeds limit";
                return false;
            }
            const auto elem = static_cast<GgufMetaType>(raw_elem);
            const uint64_t elem_sz = scalar_meta_size(elem);
            if (elem_sz > 0u) {
                if (count > (std::numeric_limits<uint64_t>::max)() / elem_sz) {
                    err = "GGUF: metadata array byte size overflow";
                    return false;
                }
                const uint64_t need_bytes = count * elem_sz;
                if (need_bytes > static_cast<uint64_t>(size_ - pos_)) {
                    err = "GGUF: truncated metadata array payload";
                    return false;
                }
            }
            out.elem_type = elem;
            out.array_count = count;
            const uint64_t keep = std::min<uint64_t>(count, opts.max_array_keep);
            if (keep > 0u) {
                out.items.reserve(static_cast<size_t>(std::min<uint64_t>(keep, 1024u)));
            }
            for (uint64_t idx = 0; idx < count; ++idx) {
                GgufKvValue item;
                if (!read_kv_value(elem, opts, depth + 1, item, err)) {
                    return false;
                }
                if (idx < keep) {
                    out.items.push_back(std::move(item));
                }
            }
            return true;
        }
        default:
            err = "GGUF: unknown metadata value type";
            return false;
        }
    }

    size_t pos() const noexcept { return pos_; }

private:
    const uint8_t* data_;
    size_t size_;
    size_t pos_ = 0;
};

class StreamReader {
public:
    StreamReader(FILE* f, uint64_t total_size) noexcept : f_(f), total_(total_size) {}

    bool remaining_at_least(uint64_t n) const noexcept {
        return pos_ <= total_ && n <= total_ - pos_;
    }

    bool read_exact(void* dst, uint64_t n) noexcept {
        if (!remaining_at_least(n)) return false;
        if (n == 0u) return true;
        if (n > static_cast<uint64_t>((std::numeric_limits<size_t>::max)())) return false;
        if (std::fread(dst, 1, static_cast<size_t>(n), f_) != static_cast<size_t>(n)) return false;
        pos_ += n;
        return true;
    }

    bool skip(uint64_t n) noexcept {
        if (!remaining_at_least(n)) return false;
        if (n == 0u) return true;
        if (n > static_cast<uint64_t>((std::numeric_limits<int64_t>::max)())) return false;
#ifdef _WIN32
        if (_fseeki64(f_, static_cast<long long>(n), SEEK_CUR) != 0) return false;
#else
        if (::fseeko(f_, static_cast<off_t>(n), SEEK_CUR) != 0) return false;
#endif
        pos_ += n;
        return true;
    }

    bool read_u32(uint32_t& out) noexcept {
        uint8_t buf[4]{};
        if (!read_exact(buf, 4u)) return false;
        out = read_le_u32(buf);
        return true;
    }

    bool read_u64(uint64_t& out) noexcept {
        uint8_t buf[8]{};
        if (!read_exact(buf, 8u)) return false;
        out = read_le_u64(buf);
        return true;
    }

    bool read_string(std::string& out, uint64_t max_bytes, std::string& err) {
        uint64_t len = 0;
        if (!read_u64(len)) {
            err = "GGUF: truncated string length";
            return false;
        }
        if (len > max_bytes) {
            err = "GGUF: string length exceeds limit";
            return false;
        }
        if (!remaining_at_least(len)) {
            err = "GGUF: truncated string payload";
            return false;
        }
        out.resize(static_cast<size_t>(len));
        if (len > 0u && !read_exact(&out[0], len)) {
            err = "GGUF: short read on string payload";
            return false;
        }
        return true;
    }

    bool read_kv_value(GgufMetaType type, const GgufParseOptions& opts, int depth,
                       GgufKvValue& out, std::string& err) {
        if (depth > opts.max_nesting_depth) {
            err = "GGUF: metadata array nesting too deep";
            return false;
        }
        out = GgufKvValue{};
        out.type = type;

        uint8_t buf[8]{};
        switch (type) {
        case GgufMetaType::U8:
            if (!read_exact(buf, 1u)) { err = "GGUF: truncated U8 value"; return false; }
            out.u = buf[0];
            return true;
        case GgufMetaType::I8:
            if (!read_exact(buf, 1u)) { err = "GGUF: truncated I8 value"; return false; }
            out.i = read_le_i8(buf);
            out.u = static_cast<uint64_t>(out.i);
            return true;
        case GgufMetaType::U16:
            if (!read_exact(buf, 2u)) { err = "GGUF: truncated U16 value"; return false; }
            out.u = read_le_u16(buf);
            return true;
        case GgufMetaType::I16:
            if (!read_exact(buf, 2u)) { err = "GGUF: truncated I16 value"; return false; }
            out.i = read_le_i16(buf);
            out.u = static_cast<uint64_t>(out.i);
            return true;
        case GgufMetaType::U32:
            if (!read_exact(buf, 4u)) { err = "GGUF: truncated U32 value"; return false; }
            out.u = read_le_u32(buf);
            return true;
        case GgufMetaType::I32:
            if (!read_exact(buf, 4u)) { err = "GGUF: truncated I32 value"; return false; }
            out.i = read_le_i32(buf);
            out.u = static_cast<uint64_t>(out.i);
            return true;
        case GgufMetaType::F32:
            if (!read_exact(buf, 4u)) { err = "GGUF: truncated F32 value"; return false; }
            out.f = static_cast<double>(read_le_f32(buf));
            return true;
        case GgufMetaType::Bool:
            if (!read_exact(buf, 1u)) { err = "GGUF: truncated BOOL value"; return false; }
            out.b = (buf[0] != 0u);
            out.u = out.b ? 1u : 0u;
            return true;
        case GgufMetaType::String:
            return read_string(out.s, opts.max_string_bytes, err);
        case GgufMetaType::U64:
            if (!read_exact(buf, 8u)) { err = "GGUF: truncated U64 value"; return false; }
            out.u = read_le_u64(buf);
            return true;
        case GgufMetaType::I64:
            if (!read_exact(buf, 8u)) { err = "GGUF: truncated I64 value"; return false; }
            out.i = read_le_i64(buf);
            out.u = static_cast<uint64_t>(out.i);
            return true;
        case GgufMetaType::F64:
            if (!read_exact(buf, 8u)) { err = "GGUF: truncated F64 value"; return false; }
            out.f = read_le_f64(buf);
            return true;
        case GgufMetaType::Array: {
            uint32_t raw_elem = 0;
            uint64_t count = 0;
            if (!read_u32(raw_elem) || !read_u64(count)) {
                err = "GGUF: truncated metadata array header";
                return false;
            }
            if (raw_elem > static_cast<uint32_t>(GgufMetaType::F64)) {
                err = "GGUF: unknown metadata array element type";
                return false;
            }
            if (count > opts.max_array_count) {
                err = "GGUF: metadata array count exceeds limit";
                return false;
            }
            const auto elem = static_cast<GgufMetaType>(raw_elem);
            const uint64_t elem_sz = scalar_meta_size(elem);
            if (elem_sz > 0u) {
                if (count > (std::numeric_limits<uint64_t>::max)() / elem_sz) {
                    err = "GGUF: metadata array byte size overflow";
                    return false;
                }
                if (!remaining_at_least(count * elem_sz)) {
                    err = "GGUF: truncated metadata array payload";
                    return false;
                }
            }
            out.elem_type = elem;
            out.array_count = count;
            const uint64_t keep = std::min<uint64_t>(count, opts.max_array_keep);
            if (keep > 0u) {
                out.items.reserve(static_cast<size_t>(std::min<uint64_t>(keep, 1024u)));
            }
            for (uint64_t idx = 0; idx < count; ++idx) {
                GgufKvValue item;
                if (!read_kv_value(elem, opts, depth + 1, item, err)) {
                    return false;
                }
                if (idx < keep) {
                    out.items.push_back(std::move(item));
                }
            }
            return true;
        }
        default:
            err = "GGUF: unknown metadata value type";
            return false;
        }
    }

    uint64_t pos() const noexcept { return pos_; }

private:
    FILE* f_;
    uint64_t total_;
    uint64_t pos_ = 0;
};

inline bool finalize_data_start(GgufArtifact& art, uint64_t n_tensors,
                                const GgufParseOptions& opts, std::string& err) {
    uint64_t align = kDefaultAlignment;
    if (const GgufKvValue* kv = art.find_meta("general.alignment")) {
        int64_t aval = 0;
        if (!kv->as_i64(aval) || aval <= 0) {
            err = "GGUF: general.alignment must be a positive integer";
            return false;
        }
        align = static_cast<uint64_t>(aval);
    }
    if ((align & (align - 1u)) != 0u) {
        err = "GGUF: general.alignment must be a power of two";
        return false;
    }
    const uint64_t rem = art.header_bytes % align;
    const uint64_t pad = (rem == 0u) ? 0u : (align - rem);
    if (pad > (std::numeric_limits<uint64_t>::max)() - art.header_bytes) {
        err = "GGUF: data section offset overflow";
        return false;
    }
    art.alignment = align;
    art.data_start = art.header_bytes + pad;
    if (art.data_start > art.file_size) {
        if (n_tensors == 0u || opts.allow_truncated_data_section) {
            art.data_start = art.file_size;
            return true;
        }
        err = "GGUF: data section starts past end of file";
        return false;
    }
    return true;
}

template <typename Reader>
bool parse_gguf_v3_impl(Reader& r, uint64_t file_size, const GgufParseOptions& opts,
                        GgufArtifact& out, std::string& err) {
    out = GgufArtifact{};
    out.file_size = file_size;

    uint32_t magic = 0;
    uint32_t version = 0;
    uint64_t n_tensors = 0;
    uint64_t n_kv = 0;
    if (!r.read_u32(magic) || !r.read_u32(version) ||
        !r.read_u64(n_tensors) || !r.read_u64(n_kv)) {
        err = "GGUF: truncated file header";
        return false;
    }
    if (magic != kGgufMagic) {
        err = "GGUF: invalid magic header";
        return false;
    }
    if (version != kGgufVersion3) {
        err = "GGUF: unsupported version " + std::to_string(version) + " (expected 3)";
        return false;
    }
    if (n_kv > opts.max_kv_count) {
        err = "GGUF: metadata KV count exceeds limit";
        return false;
    }
    if (n_tensors > opts.max_tensor_count) {
        err = "GGUF: tensor count exceeds limit";
        return false;
    }

    out.version = version;

    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        if (!r.read_string(key, opts.max_string_bytes, err)) {
            return false;
        }
        uint32_t raw_ty = 0;
        if (!r.read_u32(raw_ty)) {
            err = "GGUF: truncated metadata type for key '" + key + "'";
            return false;
        }
        if (raw_ty > static_cast<uint32_t>(GgufMetaType::F64)) {
            err = "GGUF: unknown metadata type for key '" + key + "'";
            return false;
        }
        GgufKvValue val;
        if (!r.read_kv_value(static_cast<GgufMetaType>(raw_ty), opts, 0, val, err)) {
            return false;
        }
        if (!out.metadata.emplace(std::move(key), std::move(val)).second) {
            err = "GGUF: duplicate metadata key";
            return false;
        }
    }

    out.tensors.reserve(static_cast<size_t>(std::min<uint64_t>(n_tensors, 1024u)));
    for (uint64_t i = 0; i < n_tensors; ++i) {
        GgufTensorEntry te;
        if (!r.read_string(te.name, opts.max_string_bytes, err)) {
            return false;
        }
        if (out.tensor_index.find(te.name) != out.tensor_index.end()) {
            err = "GGUF: duplicate tensor name '" + te.name + "'";
            return false;
        }
        uint32_t n_dims = 0;
        if (!r.read_u32(n_dims)) {
            err = "GGUF: truncated n_dims for tensor '" + te.name + "'";
            return false;
        }
        if (n_dims == 0u || n_dims > 4u) {
            err = "GGUF: invalid n_dims (" + std::to_string(n_dims) + ") for tensor '" + te.name + "'";
            return false;
        }
        te.shape.resize(n_dims);
        for (uint32_t d = 0; d < n_dims; ++d) {
            if (!r.read_u64(te.shape[d])) {
                err = "GGUF: truncated shape for tensor '" + te.name + "'";
                return false;
            }
            if (te.shape[d] == 0u) {
                err = "GGUF: zero dimension in tensor '" + te.name + "'";
                return false;
            }
        }
        if (!r.read_u32(te.type) || !r.read_u64(te.offset)) {
            err = "GGUF: truncated type/offset for tensor '" + te.name + "'";
            return false;
        }
        const size_t idx = out.tensors.size();
        out.tensor_index.emplace(te.name, idx);
        out.tensors.push_back(std::move(te));
    }

    out.header_bytes = static_cast<uint64_t>(r.pos());
    return finalize_data_start(out, n_tensors, opts, err);
}

inline bool read_meta_int_clamped(const GgufKvValue& mv, const std::string& key,
                                  int64_t lo, int64_t hi, int64_t& out, std::string& err) {
    int64_t v = 0;
    if (!mv.as_i64(v)) {
        err = "GGUF metadata key '" + key + "' must be an integer within int64";
        return false;
    }
    if (v < lo || v > hi) {
        err = "GGUF metadata key '" + key + "' out of range: " + std::to_string(v);
        return false;
    }
    out = v;
    return true;
}

inline bool get_meta_int(const GgufArtifact& art, const std::string& key, int def,
                         int64_t lo, int64_t hi, int& out, std::string& err) {
    const GgufKvValue* v = art.find_meta(key);
    if (!v) {
        out = def;
        return true;
    }
    const GgufKvValue* scalar = v;
    if (v->type == GgufMetaType::Array) {
        if (v->items.empty()) {
            err = "GGUF metadata array key '" + key + "' is empty";
            return false;
        }
        scalar = &v->items[0];
    }
    int64_t val = 0;
    if (!read_meta_int_clamped(*scalar, key, lo, hi, val, err)) {
        return false;
    }
    out = static_cast<int>(val);
    return true;
}

inline bool get_meta_float(const GgufArtifact& art, const std::string& key, float def,
                           float& out, std::string& err) {
    const GgufKvValue* v = art.find_meta(key);
    if (!v) {
        out = def;
        return true;
    }
    const GgufKvValue* scalar = v;
    if (v->type == GgufMetaType::Array) {
        if (v->items.empty()) {
            err = "GGUF metadata array key '" + key + "' is empty";
            return false;
        }
        scalar = &v->items[0];
    }
    double dv = 0.0;
    if (!scalar->as_double(dv)) {
        err = "GGUF metadata key '" + key + "' must be numeric";
        return false;
    }
    const float fv = static_cast<float>(dv);
    if (!std::isfinite(dv) || !std::isfinite(fv)) {
        err = "GGUF metadata key '" + key + "' must be finite float32";
        return false;
    }
    out = fv;
    return true;
}

inline bool check_tensor_vec(const GgufArtifact& art, const std::string& name,
                             int64_t expected_elems, std::string& err) {
    if (expected_elems <= 0) {
        err = "Invalid expected element count for tensor '" + name + "'";
        return false;
    }
    const GgufTensorEntry* ti = art.find_tensor(name);
    if (!ti) {
        err = "Missing GGUF tensor: " + name;
        return false;
    }
    if (!is_supported_weight_type(ti->type)) {
        err = "Unsupported weight type " + std::to_string(ti->type) + " for tensor '" + name + "'";
        return false;
    }
    uint64_t elems = 1u;
    for (uint64_t d : ti->shape) {
        if (d == 0u || elems > static_cast<uint64_t>((std::numeric_limits<int64_t>::max)()) / d) {
            err = "Overflowing vector shape for tensor '" + name + "'";
            return false;
        }
        elems *= d;
    }
    if (static_cast<int64_t>(elems) != expected_elems) {
        err = "Unexpected vector length for tensor '" + name + "': got " +
              std::to_string(elems) + ", expected " + std::to_string(expected_elems);
        return false;
    }
    if (!art.tensor_in_bounds(*ti)) {
        err = "Out-of-bounds tensor payload: " + name;
        return false;
    }
    return true;
}

inline bool check_tensor_mat(const GgufArtifact& art, const std::string& name,
                             int64_t expected_in, int64_t expected_out, std::string& err) {
    if (expected_in <= 0 || expected_out <= 0) {
        err = "Invalid expected matrix shape for tensor '" + name + "'";
        return false;
    }
    const GgufTensorEntry* ti = art.find_tensor(name);
    if (!ti) {
        err = "Missing GGUF tensor: " + name;
        return false;
    }
    if (ti->type == 9u) {
        err = "Unsupported weight type 9 (Q8_1) for tensor '" + name + "'";
        return false;
    }
    if (!is_supported_weight_type(ti->type)) {
        err = "Unsupported weight type " + std::to_string(ti->type) + " for tensor '" + name + "'";
        return false;
    }
    if (ti->shape.size() < 2u) {
        err = "Expected 2D matrix tensor: " + name;
        return false;
    }
    for (size_t d = 2u; d < ti->shape.size(); ++d) {
        if (ti->shape[d] != 1u) {
            err = "Expected 2D matrix tensor (trailing dim != 1): " + name;
            return false;
        }
    }
    if (ti->shape[0] != static_cast<uint64_t>(expected_in) ||
        ti->shape[1] != static_cast<uint64_t>(expected_out)) {
        err = "Unexpected shape for tensor '" + name + "': [" +
              std::to_string(ti->shape[0]) + ", " + std::to_string(ti->shape[1]) +
              "], expected [" + std::to_string(expected_in) + ", " +
              std::to_string(expected_out) + "]";
        return false;
    }
    if (!art.tensor_in_bounds(*ti)) {
        err = "Out-of-bounds tensor payload: " + name;
        return false;
    }
    return true;
}

} // namespace detail

inline bool parse_gguf_v3_buffer(const uint8_t* data, size_t size, GgufArtifact& out,
                                 std::string& err, const GgufParseOptions& opts = {}) {
    if (!data && size > 0u) {
        err = "GGUF: null input buffer";
        return false;
    }
    detail::ByteCursor cur(data, size);
    return detail::parse_gguf_v3_impl(cur, static_cast<uint64_t>(size), opts, out, err);
}

inline bool parse_gguf_v3_file(const std::string& path, GgufArtifact& out,
                               std::string& err, const GgufParseOptions& opts = {}) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        err = "GGUF: cannot open file '" + path + "'";
        return false;
    }
    struct FileCloser {
        void operator()(FILE* p) const noexcept {
            if (p) std::fclose(p);
        }
    };
    std::unique_ptr<FILE, FileCloser> owner(f);

#ifdef _WIN32
    if (_fseeki64(owner.get(), 0, SEEK_END) != 0) {
        err = "GGUF: failed to seek file '" + path + "'";
        return false;
    }
    const long long end_pos = _ftelli64(owner.get());
    if (end_pos < 0 || _fseeki64(owner.get(), 0, SEEK_SET) != 0) {
        err = "GGUF: failed to determine file size '" + path + "'";
        return false;
    }
#else
    if (::fseeko(owner.get(), 0, SEEK_END) != 0) {
        err = "GGUF: failed to seek file '" + path + "'";
        return false;
    }
    const off_t end_pos = ::ftello(owner.get());
    if (end_pos < 0 || ::fseeko(owner.get(), 0, SEEK_SET) != 0) {
        err = "GGUF: failed to determine file size '" + path + "'";
        return false;
    }
#endif

    detail::StreamReader sr(owner.get(), static_cast<uint64_t>(end_pos));
    return detail::parse_gguf_v3_impl(sr, static_cast<uint64_t>(end_pos), opts, out, err);
}

// ---- Target (muse-glimmer / muse_glimmer) and DFlash-2 (dflash) tensor-contract validators ----

struct TargetArtifactSpec {
    std::string arch_key;
    int n_layers = 0;
    int n_embd = 0;
    int n_ff = 0;
    int n_head = 0;
    int n_kv = 0;
    int head_dim = 0;
    int vocab_size = 0;
    int sliding_window = 0;
    float rms_eps = 1e-5f;
    float rope_base = 500000.0f;
    float logit_softcap = 20.0f;
    float logit_scale = 1.0f;
    int bos_id = 200000;
    int eos_id = 200001;
    int eot_id = 200008;
    bool has_explicit_output_weight = false;
    std::vector<uint8_t> sw_pattern;
};

struct DraftArtifactSpec {
    std::string arch_key;
    int n_layers = 0;
    int n_embd = 0;
    int n_ff = 0;
    int n_head = 0;
    int n_kv = 0;
    int head_dim = 0;
    int sliding_window = 0;
    int block_size = 0;
    int conv_kernel = 0;
    int conv_groups = 0;
    int selector_rank = 0;
    int selector_topk = 0;
    int mask_id = 0;
    float rms_eps = 1e-5f;
    float rope_base = 500000.0f;
    float logit_scale = 1.0f;
    float logit_softcap = 0.0f;
    std::vector<int> target_layers;
};

inline bool validate_target_artifact(const GgufArtifact& art, TargetArtifactSpec& out,
                                     std::string& err, bool require_explicit_output_weight = false) {
    out = TargetArtifactSpec{};
    const GgufKvValue* arch = art.find_meta("general.architecture");
    if (!arch || arch->type != GgufMetaType::String ||
        (arch->s != kMuseGlimmerDescriptor.arch_key &&
         arch->s != kMuseGlimmerDescriptor.arch_alias)) {
        err = "Expected GGUF general.architecture='muse-glimmer' or 'muse_glimmer'";
        return false;
    }
    out.arch_key = arch->s;
    const std::string kp = out.arch_key + ".";

    constexpr int64_t kI32Max = (std::numeric_limits<int32_t>::max)();
    constexpr int64_t kI32Min = (std::numeric_limits<int32_t>::min)();

    if (!detail::get_meta_int(art, kp + "block_count", 52, 1, 1024, out.n_layers, err) ||
        !detail::get_meta_int(art, kp + "embedding_length", 6656, 32, 1 << 20, out.n_embd, err) ||
        !detail::get_meta_int(art, kp + "feed_forward_length", 19968, 32, 1 << 22, out.n_ff, err) ||
        !detail::get_meta_int(art, kp + "attention.head_count", 32, 1, 1024, out.n_head, err) ||
        !detail::get_meta_int(art, kp + "attention.head_count_kv", 2, 1, 1024, out.n_kv, err) ||
        !detail::get_meta_int(art, kp + "attention.key_length", 128, 1, 1024, out.head_dim, err) ||
        !detail::get_meta_int(art, kp + "attention.sliding_window", 2048, kI32Min, kI32Max, out.sliding_window, err)) {
        return false;
    }
    if (out.sliding_window < 0) {
        err = "Target sliding_window must be non-negative (got " + std::to_string(out.sliding_window) + ")";
        return false;
    }
    if (art.find_meta(kp + "attention.value_length")) {
        int vlen = 0;
        if (!detail::get_meta_int(art, kp + "attention.value_length", out.head_dim, 1, 1024, vlen, err)) {
            return false;
        }
        if (vlen != out.head_dim) {
            err = "GGUF " + kp + "attention.value_length (" + std::to_string(vlen) +
                  ") must equal key_length (" + std::to_string(out.head_dim) + ")";
            return false;
        }
    }
    if (!detail::get_meta_float(art, kp + "attention.layer_norm_rms_epsilon", 1e-5f, out.rms_eps, err) ||
        !detail::get_meta_float(art, kp + "rope.freq_base", 500000.0f, out.rope_base, err) ||
        !detail::get_meta_float(art, kp + "final_logit_softcapping", 20.0f, out.logit_softcap, err) ||
        !detail::get_meta_float(art, kp + "logit_scale", 1.0f, out.logit_scale, err)) {
        return false;
    }
    if (out.rms_eps <= 0.0f) {
        err = "GGUF " + kp + "attention.layer_norm_rms_epsilon must be > 0";
        return false;
    }
    if (!detail::get_meta_int(art, "tokenizer.ggml.bos_token_id", 200000, 0, kI32Max, out.bos_id, err) ||
        !detail::get_meta_int(art, "tokenizer.ggml.eos_token_id", 200001, 0, kI32Max, out.eos_id, err) ||
        !detail::get_meta_int(art, "tokenizer.ggml.eot_token_id", 200008, 0, kI32Max, out.eot_id, err)) {
        return false;
    }

    const int64_t q_dim64 = static_cast<int64_t>(out.n_head) * out.head_dim;
    const int64_t kv_dim64 = static_cast<int64_t>(out.n_kv) * out.head_dim;
    if (q_dim64 <= 0 || q_dim64 > kI32Max || kv_dim64 <= 0 || kv_dim64 > kI32Max) {
        err = "Target attention dimensions overflow int32";
        return false;
    }

    out.sw_pattern.assign(static_cast<size_t>(out.n_layers), 1u);
    if (const GgufKvValue* pat = art.find_meta(kp + "attention.sliding_window_pattern")) {
        const bool elem_ok = (pat->elem_type == GgufMetaType::Bool || is_int_meta_type(pat->elem_type));
        if (pat->type != GgufMetaType::Array || !elem_ok ||
            pat->array_count != static_cast<uint64_t>(out.n_layers) ||
            pat->items.size() != static_cast<size_t>(out.n_layers)) {
            err = "Malformed " + kp + "attention.sliding_window_pattern";
            return false;
        }
        for (int i = 0; i < out.n_layers; ++i) {
            const uint64_t raw_v = pat->items[static_cast<size_t>(i)].u;
            if (raw_v != 0u && raw_v != 1u) {
                err = kp + "attention.sliding_window_pattern entry " + std::to_string(i) + " must be 0 or 1";
                return false;
            }
            out.sw_pattern[static_cast<size_t>(i)] = static_cast<uint8_t>(raw_v);
        }
    } else {
        for (int i = 0; i < out.n_layers; ++i) {
            out.sw_pattern[static_cast<size_t>(i)] = ((i % 4) != 3) ? 1u : 0u;
        }
    }

    const GgufTensorEntry* emb = art.find_tensor("token_embd.weight");
    if (!emb) {
        err = "Missing GGUF tensor: token_embd.weight";
        return false;
    }
    if (emb->shape.size() < 2u || emb->shape[1] == 0u ||
        emb->shape[1] > static_cast<uint64_t>(kI32Max)) {
        err = "Invalid token_embd.weight shape";
        return false;
    }
    out.vocab_size = static_cast<int>(emb->shape[1]);
    if (!detail::check_tensor_mat(art, "token_embd.weight", out.n_embd, out.vocab_size, err)) {
        return false;
    }
    if (!detail::check_tensor_vec(art, "output_norm.weight", out.n_embd, err)) {
        return false;
    }

    out.has_explicit_output_weight = (art.find_tensor("output.weight") != nullptr);
    if (require_explicit_output_weight && !out.has_explicit_output_weight) {
        err = "Missing GGUF tensor: output.weight";
        return false;
    }
    if (out.has_explicit_output_weight) {
        if (!detail::check_tensor_mat(art, "output.weight", out.n_embd, out.vocab_size, err)) {
            return false;
        }
    }

    for (int l = 0; l < out.n_layers; ++l) {
        const std::string p = std::string(kMuseGlimmerDescriptor.tensors.layer_prefix) +
                              std::to_string(l) + ".";
        if (!detail::check_tensor_vec(art, p + "attn_norm.weight", out.n_embd, err) ||
            !detail::check_tensor_vec(art, p + "post_attention_norm.weight", out.n_embd, err) ||
            !detail::check_tensor_vec(art, p + "ffn_norm.weight", out.n_embd, err) ||
            !detail::check_tensor_vec(art, p + "post_ffw_norm.weight", out.n_embd, err) ||
            !detail::check_tensor_vec(art, p + "attn_q_norm.weight", out.head_dim, err) ||
            !detail::check_tensor_vec(art, p + "attn_k_norm.weight", out.head_dim, err) ||
            !detail::check_tensor_mat(art, p + "attn_q.weight", out.n_embd, q_dim64, err) ||
            !detail::check_tensor_mat(art, p + "attn_k.weight", out.n_embd, kv_dim64, err) ||
            !detail::check_tensor_mat(art, p + "attn_v.weight", out.n_embd, kv_dim64, err) ||
            !detail::check_tensor_mat(art, p + "attn_gate.weight", out.n_embd, q_dim64, err) ||
            !detail::check_tensor_mat(art, p + "attn_output.weight", q_dim64, out.n_embd, err) ||
            !detail::check_tensor_mat(art, p + "ffn_gate.weight", out.n_embd, out.n_ff, err) ||
            !detail::check_tensor_mat(art, p + "ffn_up.weight", out.n_embd, out.n_ff, err) ||
            !detail::check_tensor_mat(art, p + "ffn_down.weight", out.n_ff, out.n_embd, err)) {
            return false;
        }
    }
    return true;
}

inline bool validate_dflash_artifact(const GgufArtifact& art, int target_n_layers,
                                     int target_n_embd, int target_vocab_size,
                                     DraftArtifactSpec& out, std::string& err,
                                     int max_block_size = 0,
                                     int expected_conv_proj_out = 1664) {
    out = DraftArtifactSpec{};
    if (target_n_layers <= 0 || target_n_embd <= 0 || target_vocab_size <= 0) {
        err = "Invalid target dimensions passed to validate_dflash_artifact";
        return false;
    }
    const GgufKvValue* arch = art.find_meta("general.architecture");
    if (!arch || arch->type != GgufMetaType::String || arch->s != "dflash") {
        err = "Expected draft GGUF general.architecture='dflash'";
        return false;
    }
    out.arch_key = arch->s;

    constexpr int64_t kI32Max = (std::numeric_limits<int32_t>::max)();
    const int64_t bs_hi = (max_block_size > 0) ? static_cast<int64_t>(max_block_size) : 1024;

    if (!detail::get_meta_int(art, "dflash.block_count", 5, 1, 256, out.n_layers, err) ||
        !detail::get_meta_int(art, "dflash.embedding_length", target_n_embd, 32, 1 << 20, out.n_embd, err) ||
        !detail::get_meta_int(art, "dflash.feed_forward_length", 19968, 32, 1 << 22, out.n_ff, err) ||
        !detail::get_meta_int(art, "dflash.attention.head_count", 32, 1, 1024, out.n_head, err) ||
        !detail::get_meta_int(art, "dflash.attention.head_count_kv", 8, 1, 1024, out.n_kv, err) ||
        !detail::get_meta_int(art, "dflash.attention.key_length", 128, 1, 1024, out.head_dim, err) ||
        !detail::get_meta_int(art, "dflash.attention.sliding_window", 2048, 0, kI32Max, out.sliding_window, err) ||
        !detail::get_meta_int(art, "dflash.block_size", 2, 2, bs_hi, out.block_size, err) ||
        !detail::get_meta_int(art, "dflash.conv_kernel_size", 2, 1, 32, out.conv_kernel, err) ||
        !detail::get_meta_int(art, "dflash.conv_group_size", 16, 1, 1024, out.conv_groups, err) ||
        !detail::get_meta_int(art, "dflash.selector_rank", 256, 1, 16384, out.selector_rank, err) ||
        !detail::get_meta_int(art, "dflash.selector_top_k", 1, 1, 64, out.selector_topk, err) ||
        !detail::get_meta_int(art, "tokenizer.ggml.mask_token_id", 201818, 0, kI32Max, out.mask_id, err) ||
        !detail::get_meta_float(art, "dflash.attention.layer_norm_rms_epsilon", 1e-5f, out.rms_eps, err) ||
        !detail::get_meta_float(art, "dflash.rope.freq_base", 500000.0f, out.rope_base, err) ||
        !detail::get_meta_float(art, "dflash.logit_scale", 1.0f, out.logit_scale, err) ||
        !detail::get_meta_float(art, "dflash.final_logit_softcapping", 0.0f, out.logit_softcap, err)) {
        return false;
    }
    if (out.rms_eps <= 0.0f) {
        err = "Draft dflash.attention.layer_norm_rms_epsilon must be > 0";
        return false;
    }
    if (expected_conv_proj_out <= 0) {
        err = "Invalid expected_conv_proj_out passed to validate_dflash_artifact";
        return false;
    }

    const int64_t dq_dim64 = static_cast<int64_t>(out.n_head) * out.head_dim;
    const int64_t dkv_dim64 = static_cast<int64_t>(out.n_kv) * out.head_dim;
    if (dq_dim64 <= 0 || dq_dim64 > kI32Max || dkv_dim64 <= 0 || dkv_dim64 > kI32Max) {
        err = "Draft GGUF attention dimensions overflow int32";
        return false;
    }

    if (const GgufKvValue* tl = art.find_meta("dflash.target_layers")) {
        if (tl->type != GgufMetaType::Array || !is_int_meta_type(tl->elem_type) ||
            tl->items.empty() || tl->items.size() != tl->array_count) {
            err = "Malformed dflash.target_layers array";
            return false;
        }
        out.target_layers.reserve(tl->items.size());
        for (const GgufKvValue& item : tl->items) {
            int64_t lv = 0;
            if (!detail::read_meta_int_clamped(item, "dflash.target_layers", 1, target_n_layers, lv, err)) {
                return false;
            }
            out.target_layers.push_back(static_cast<int>(lv));
        }
    } else {
        out.target_layers = {2, 14, 26, 38, 50};
        for (int lv : out.target_layers) {
            if (lv > target_n_layers) {
                err = "Missing dflash.target_layers and default taps exceed target n_layers";
                return false;
            }
        }
    }

    const int64_t fc_in64 = static_cast<int64_t>(out.target_layers.size()) * out.n_embd;
    if (fc_in64 <= 0 || fc_in64 > kI32Max) {
        err = "Draft GGUF fc.weight input dimension overflow";
        return false;
    }

    if (!detail::check_tensor_mat(art, "fc.weight", fc_in64, out.n_embd, err) ||
        !detail::check_tensor_vec(art, "enc.output_norm.weight", out.n_embd, err) ||
        !detail::check_tensor_vec(art, "output_norm.weight", out.n_embd, err) ||
        !detail::check_tensor_mat(art, "selector_hidden.weight", out.n_embd, out.selector_rank, err) ||
        !detail::check_tensor_mat(art, "selector_predecessor.weight", out.selector_rank, target_vocab_size, err) ||
        !detail::check_tensor_mat(art, "selector_successor.weight", out.selector_rank, target_vocab_size, err)) {
        return false;
    }

    const int64_t conv_base_len = static_cast<int64_t>(4) * out.n_embd;
    for (int l = 0; l < out.n_layers; ++l) {
        const std::string p = std::string(kMuseGlimmerDescriptor.tensors.layer_prefix) +
                              std::to_string(l) + ".";
        if (!detail::check_tensor_vec(art, p + "attn_norm.weight", out.n_embd, err) ||
            !detail::check_tensor_vec(art, p + "ffn_norm.weight", out.n_embd, err) ||
            !detail::check_tensor_vec(art, p + "attn_q_norm.weight", out.head_dim, err) ||
            !detail::check_tensor_vec(art, p + "attn_k_norm.weight", out.head_dim, err) ||
            !detail::check_tensor_mat(art, p + "attn_q.weight", out.n_embd, dq_dim64, err) ||
            !detail::check_tensor_mat(art, p + "attn_k.weight", out.n_embd, dkv_dim64, err) ||
            !detail::check_tensor_mat(art, p + "attn_v.weight", out.n_embd, dkv_dim64, err) ||
            !detail::check_tensor_mat(art, p + "attn_output.weight", dq_dim64, out.n_embd, err) ||
            !detail::check_tensor_mat(art, p + "ffn_gate.weight", out.n_embd, out.n_ff, err) ||
            !detail::check_tensor_mat(art, p + "ffn_up.weight", out.n_embd, out.n_ff, err) ||
            !detail::check_tensor_mat(art, p + "ffn_down.weight", out.n_ff, out.n_embd, err) ||
            !detail::check_tensor_vec(art, p + "attn_conv_base", conv_base_len, err) ||
            !detail::check_tensor_mat(art, p + "attn_conv_proj.weight", out.n_embd, expected_conv_proj_out, err) ||
            !detail::check_tensor_vec(art, p + "ffn_conv_base", conv_base_len, err) ||
            !detail::check_tensor_mat(art, p + "ffn_conv_proj.weight", out.n_embd, expected_conv_proj_out, err)) {
            return false;
        }
    }
    return true;
}

// ---- Tokenizer metadata extractor ----

struct TokenizerMetadata {
    std::string pre;
    std::string chat_template;
    std::vector<std::string> tokens;
    std::vector<std::string> merges;
    std::vector<int64_t> token_types;
    int64_t bos_token_id = -1;
    int64_t eos_token_id = -1;
    int64_t eot_token_id = -1;
    int64_t pad_token_id = -1;
    int64_t mask_token_id = -1;
    bool has_bos = false;
    bool has_eos = false;
    bool has_eot = false;
    bool has_pad = false;
    bool has_mask = false;
    bool add_bos_token = false;
    bool add_eos_token = false;
};

inline bool extract_tokenizer_metadata(const GgufArtifact& art, TokenizerMetadata& out,
                                       std::string& err) {
    out = TokenizerMetadata{};

    if (const GgufKvValue* pre = art.find_meta("tokenizer.ggml.pre")) {
        if (pre->type != GgufMetaType::String) {
            err = "tokenizer.ggml.pre must be a STRING";
            return false;
        }
        out.pre = pre->s;
    }
    if (const GgufKvValue* tmpl = art.find_meta("tokenizer.chat_template")) {
        if (tmpl->type != GgufMetaType::String) {
            err = "tokenizer.chat_template must be a STRING";
            return false;
        }
        out.chat_template = tmpl->s;
    }
    if (const GgufKvValue* toks = art.find_meta("tokenizer.ggml.tokens")) {
        if (toks->type != GgufMetaType::Array || toks->elem_type != GgufMetaType::String) {
            err = "tokenizer.ggml.tokens must be a STRING array";
            return false;
        }
        if (toks->items.size() != toks->array_count) {
            err = "tokenizer.ggml.tokens was truncated by parse options";
            return false;
        }
        out.tokens.reserve(toks->items.size());
        for (const GgufKvValue& item : toks->items) {
            out.tokens.push_back(item.s);
        }
    }
    if (const GgufKvValue* merges = art.find_meta("tokenizer.ggml.merges")) {
        if (merges->type != GgufMetaType::Array || merges->elem_type != GgufMetaType::String) {
            err = "tokenizer.ggml.merges must be a STRING array";
            return false;
        }
        if (merges->items.size() != merges->array_count) {
            err = "tokenizer.ggml.merges was truncated by parse options";
            return false;
        }
        out.merges.reserve(merges->items.size());
        for (const GgufKvValue& item : merges->items) {
            out.merges.push_back(item.s);
        }
    }
    if (const GgufKvValue* types = art.find_meta("tokenizer.ggml.token_type")) {
        if (types->type != GgufMetaType::Array ||
            (types->elem_type != GgufMetaType::U32 && types->elem_type != GgufMetaType::I32)) {
            err = "tokenizer.ggml.token_type must be a U32/I32 array";
            return false;
        }
        if (types->items.size() != types->array_count) {
            err = "tokenizer.ggml.token_type was truncated by parse options";
            return false;
        }
        out.token_types.reserve(types->items.size());
        for (const GgufKvValue& item : types->items) {
            int64_t v = 0;
            if (!item.as_i64(v)) {
                err = "tokenizer.ggml.token_type element out of int64 range";
                return false;
            }
            out.token_types.push_back(v);
        }
    }

    auto read_opt_id = [&](const char* key, int64_t& dst, bool& present) -> bool {
        const GgufKvValue* kv = art.find_meta(key);
        if (!kv) return true;
        if (!kv->as_i64(dst)) {
            err = std::string(key) + " must be an integer within int64";
            return false;
        }
        present = true;
        return true;
    };
    if (!read_opt_id("tokenizer.ggml.bos_token_id", out.bos_token_id, out.has_bos) ||
        !read_opt_id("tokenizer.ggml.eos_token_id", out.eos_token_id, out.has_eos) ||
        !read_opt_id("tokenizer.ggml.eot_token_id", out.eot_token_id, out.has_eot) ||
        !read_opt_id("tokenizer.ggml.padding_token_id", out.pad_token_id, out.has_pad) ||
        !read_opt_id("tokenizer.ggml.mask_token_id", out.mask_token_id, out.has_mask)) {
        return false;
    }

    if (const GgufKvValue* ab = art.find_meta("tokenizer.ggml.add_bos_token")) {
        if (ab->type != GgufMetaType::Bool) {
            err = "tokenizer.ggml.add_bos_token must be BOOL";
            return false;
        }
        out.add_bos_token = ab->b;
    }
    if (const GgufKvValue* ae = art.find_meta("tokenizer.ggml.add_eos_token")) {
        if (ae->type != GgufMetaType::Bool) {
            err = "tokenizer.ggml.add_eos_token must be BOOL";
            return false;
        }
        out.add_eos_token = ae->b;
    }
    return true;
}

inline bool read_tokenizer_metadata_file(const std::string& path, TokenizerMetadata& out,
                                         std::string& err, const GgufParseOptions& opts = {}) {
    GgufArtifact art;
    if (!parse_gguf_v3_file(path, art, err, opts)) {
        return false;
    }
    return extract_tokenizer_metadata(art, out, err);
}

} // namespace strata::glimmer::artifact
