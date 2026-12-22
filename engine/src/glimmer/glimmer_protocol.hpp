#pragma once
// engine/src/glimmer/glimmer_protocol.hpp - Pure host wire protocol helpers for Muse-Glimmer:
// DONE16 formatting, image placeholder checks, strict scalar/command parsers, single-pass
// percent-decoding, <|patch|> segment planning, CLI option arity, and BatchSlotScheduler.
//
// Host-only C++17/C++20 header: zero GPU runtime dependencies, no hardcoded draft-width literals.

#include "glimmer_plan.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace strata::glimmer {

// Validate image placeholder (<|patch|>) count against supplied image paths.
inline constexpr const char* image_placeholder_error(std::size_t placeholders,
                                                     std::size_t images) noexcept {
    if (placeholders == 0 && images > 1) return "multiple images need matching placeholders";
    if (placeholders > 0 && placeholders != images) return "image placeholder count does not match images";
    return nullptr;
}

// Emit the full 16-field DONE record consumed by serve.server.StrataEngine._parse_done.
inline void emit_done16(long long produced, size_t prompt_n, double pp_ms, double dec_ms,
                        const char* finish, int drafts_acc, int drafts_off, int cached_n,
                        int fresh_n) {
    std::printf("DONE %lld %zu %.1f %.1f %s %d %d %d 0 0 0 0 0.0 %d 0\n",
                produced, prompt_n, pp_ms, dec_ms, finish,
                drafts_acc, drafts_off, cached_n, fresh_n);
}

// ---- Strict scalar parsers ----

inline bool parse_strict_int(const std::string& s, int& out) noexcept {
    if (s.empty() || std::isspace(static_cast<unsigned char>(s[0]))) return false;
    errno = 0;
    char* end = nullptr;
    const long long v = std::strtoll(s.c_str(), &end, 10);
    if (errno != 0 || end != s.c_str() + s.size()) return false;
    if (v < static_cast<long long>(INT_MIN) || v > static_cast<long long>(INT_MAX)) return false;
    out = static_cast<int>(v);
    return true;
}

inline bool parse_strict_u64(const std::string& s, uint64_t& out) noexcept {
    if (s.empty() || !std::isdigit(static_cast<unsigned char>(s[0]))) return false;
    errno = 0;
    char* end = nullptr;
    const unsigned long long v = std::strtoull(s.c_str(), &end, 10);
    if (errno != 0 || end != s.c_str() + s.size()) return false;
    out = static_cast<uint64_t>(v);
    return true;
}

inline bool parse_strict_float(const std::string& s, float& out) noexcept {
    if (s.empty() || std::isspace(static_cast<unsigned char>(s[0]))) return false;
    const size_t idx = (s[0] == '+' || s[0] == '-') ? 1u : 0u;
    if (idx + 1u < s.size() && s[idx] == '0' && (s[idx + 1u] == 'x' || s[idx + 1u] == 'X')) {
        return false;
    }
    errno = 0;
    char* end = nullptr;
    const double d = std::strtod(s.c_str(), &end);
    if (errno != 0 || end != s.c_str() + s.size() || !std::isfinite(d)) return false;
    if (std::fabs(d) > static_cast<double>((std::numeric_limits<float>::max)())) return false;
    const float f = static_cast<float>(d);
    if (!std::isfinite(f)) return false;
    out = f;
    return true;
}

inline bool parse_strict_bool(const std::string& s, bool& out) noexcept {
    if (s == "1" || s == "on" || s == "true") { out = true; return true; }
    if (s == "0" || s == "off" || s == "false") { out = false; return true; }
    return false;
}

inline bool parse_strict_csv_ids(const std::string& csv, std::vector<int32_t>& out, std::string& err) {
    out.clear();
    if (csv.empty()) {
        err = "empty token id list";
        return false;
    }
    for (std::size_t i = 0;;) {
        const std::size_t c = csv.find(',', i);
        const std::string tok = csv.substr(i, c == std::string::npos ? std::string::npos : c - i);
        int iv = 0;
        if (tok.empty() || !parse_strict_int(tok, iv) || iv < 0) {
            err = "invalid token id in CSV list";
            out.clear();
            return false;
        }
        out.push_back(static_cast<int32_t>(iv));
        if (c == std::string::npos) break;
        i = c + 1u;
    }
    if (out.empty()) {
        err = "had no ids";
        return false;
    }
    return true;
}

// ---- Single-pass percent decoding ----

inline constexpr int hex_nibble(char c) noexcept {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

// Strictly single-pass decode: %2520 decodes to "%20" (never double-decoded).
// Rejects truncated sequences ("%2", trailing "%"), non-hex digits ("%ZZ"), and "%00".
inline bool decode_wire_path(const std::string& raw, std::string& out, std::string& err) {
    out.clear();
    out.reserve(raw.size());
    for (std::size_t i = 0; i < raw.size(); ++i) {
        if (raw[i] == '%') {
            if (i + 2u >= raw.size()) {
                err = "truncated percent-escape in wire path";
                out.clear();
                return false;
            }
            const int hi = hex_nibble(raw[i + 1u]);
            const int lo = hex_nibble(raw[i + 2u]);
            if (hi < 0 || lo < 0) {
                err = "invalid hex digit in percent-escape";
                out.clear();
                return false;
            }
            const unsigned char byte = static_cast<unsigned char>((hi << 4) | lo);
            if (byte == 0u) {
                err = "NUL byte percent-escape not permitted in wire path";
                out.clear();
                return false;
            }
            out.push_back(static_cast<char>(byte));
            i += 2u;
        } else {
            out.push_back(raw[i]);
        }
    }
    return true;
}

// ---- Wire command structures and parsers ----

struct WireSampleOptions {
    float temperature = 0.0f;
    int top_k = 0;
    float top_p = 1.0f;
    float min_p = 0.0f;
    uint64_t seed = 0;
    float penalty_repeat = 1.0f;
    float penalty_freq = 0.0f;
    float penalty_present = 0.0f;
    int penalty_last_n = 0;
    int pen_from = -1;
    bool ignore_eos = false;

    constexpr bool penalties_active() const noexcept {
        return penalty_last_n != 0 &&
               (penalty_repeat != 1.0f || penalty_freq != 0.0f || penalty_present != 0.0f);
    }
};

struct GenCommand {
    int max_new = 1;
    int pos0_override = -1;
    WireSampleOptions smp;
    bool ignore_eos = false;
    bool cache_prompt = true;
    std::vector<std::string> images;
    std::vector<int32_t> ids;
};

struct BgenCommand {
    int slot = -1;
    GenCommand req;
};

struct PrefillCommand {
    int pos0 = 0;
    std::vector<int32_t> ids;
};

struct ImgCommand {
    int pos0 = 0;
    int n_tokens = 0;
    std::string path;
};

inline bool parse_gen_command(const std::string& line, GenCommand& r, std::string& err) {
    r = GenCommand{};
    std::vector<std::string> f;
    for (std::size_t i = 0; i < line.size();) {
        while (i < line.size() && line[i] == ' ') ++i;
        const std::size_t s = i;
        while (i < line.size() && line[i] != ' ') ++i;
        if (i > s) f.emplace_back(line.substr(s, i - s));
    }
    if (f.size() < 3u || f[0] != "GEN") {
        err = "GEN needs a token count and ids";
        return false;
    }
    if (!parse_strict_int(f[1], r.max_new) || r.max_new < 1) {
        err = "GEN max_new must be an integer >= 1";
        return false;
    }
    for (std::size_t i = 2u; i + 1u < f.size(); ++i) {
        const std::size_t eq = f[i].find('=');
        if (eq == std::string::npos) {
            err = "GEN option missing '='";
            return false;
        }
        const std::string k = f[i].substr(0, eq);
        const std::string v = f[i].substr(eq + 1u);
        if (k == "temperature") {
            if (!parse_strict_float(v, r.smp.temperature)) { err = "invalid temperature"; return false; }
        } else if (k == "top_p") {
            if (!parse_strict_float(v, r.smp.top_p)) { err = "invalid top_p"; return false; }
        } else if (k == "top_k") {
            if (!parse_strict_int(v, r.smp.top_k)) { err = "invalid top_k"; return false; }
        } else if (k == "min_p") {
            if (!parse_strict_float(v, r.smp.min_p)) { err = "invalid min_p"; return false; }
        } else if (k == "penalty_repeat") {
            float fv = 0.0f;
            if (!parse_strict_float(v, fv) || fv <= 0.0f) {
                err = "invalid penalty_repeat (must be finite and > 0)";
                return false;
            }
            r.smp.penalty_repeat = fv;
        } else if (k == "penalty_freq") {
            float fv = 0.0f;
            if (!parse_strict_float(v, fv)) {
                err = "invalid penalty_freq (must be finite)";
                return false;
            }
            r.smp.penalty_freq = fv;
        } else if (k == "penalty_present") {
            float fv = 0.0f;
            if (!parse_strict_float(v, fv)) {
                err = "invalid penalty_present (must be finite)";
                return false;
            }
            r.smp.penalty_present = fv;
        } else if (k == "penalty_last_n") {
            int iv = 0;
            if (!parse_strict_int(v, iv)) {
                err = "invalid penalty_last_n (must be an int32 integer)";
                return false;
            }
            r.smp.penalty_last_n = iv;
        } else if (k == "pen_from") {
            int iv = 0;
            if (!parse_strict_int(v, iv) || iv < 0) {
                err = "invalid pen_from (must be an int32 >= 0)";
                return false;
            }
            r.smp.pen_from = iv;
        } else if (k == "ignore_eos") {
            r.ignore_eos = (v == "1");
        } else if (k == "cache_prompt") {
            r.cache_prompt = (v != "0");
        } else if (k == "pos0") {
            if (!parse_strict_int(v, r.pos0_override) || r.pos0_override < 0) {
                err = "invalid pos0";
                return false;
            }
        } else if (k == "image" && !v.empty()) {
            if (v.find('\r') != std::string::npos || v.find('\n') != std::string::npos) {
                err = "image path must not contain raw CR/LF";
                return false;
            }
            std::string decoded;
            if (!decode_wire_path(v, decoded, err)) {
                return false;
            }
            r.images.push_back(std::move(decoded));
        } else if (k == "seed") {
            if (!parse_strict_u64(v, r.smp.seed)) { err = "invalid seed"; return false; }
        }
    }
    if (!parse_strict_csv_ids(f.back(), r.ids, err)) {
        err = "GEN: " + err;
        return false;
    }
    if (r.smp.pen_from >= 0 && static_cast<size_t>(r.smp.pen_from) > r.ids.size()) {
        err = "invalid pen_from (exceeds prompt length)";
        return false;
    }
    r.smp.ignore_eos = r.ignore_eos;
    if (r.smp.top_p <= 0.0f) r.smp.top_p = 1.0f;
    return true;
}

inline bool parse_bgen_command(const std::string& line, BgenCommand& out, std::string& err) {
    out = BgenCommand{};
    if (line.rfind("BGEN ", 0) != 0) {
        err = "BGEN: missing command prefix";
        return false;
    }
    std::size_t i = 5u;
    while (i < line.size() && line[i] == ' ') ++i;
    const std::size_t s_start = i;
    while (i < line.size() && line[i] != ' ') ++i;
    if (i == s_start || !parse_strict_int(line.substr(s_start, i - s_start), out.slot) || out.slot < 0) {
        err = "BGEN: invalid slot";
        return false;
    }
    if (i >= line.size()) {
        err = "BGEN: missing max_new and ids";
        return false;
    }
    return parse_gen_command("GEN" + line.substr(i), out.req, err);
}

inline bool parse_prefill_command(const std::string& line, PrefillCommand& out, std::string& err) {
    out = PrefillCommand{};
    if (line.rfind("PREFILL ", 0) != 0) {
        err = "PREFILL: missing command prefix";
        return false;
    }
    std::vector<std::string> toks;
    for (std::size_t i = 8u; i < line.size();) {
        while (i < line.size() && (line[i] == ' ' || line[i] == '\t')) ++i;
        const std::size_t s = i;
        while (i < line.size() && line[i] != ' ' && line[i] != '\t') ++i;
        if (i > s) toks.emplace_back(line.substr(s, i - s));
    }
    if (toks.size() != 2u || !parse_strict_int(toks[0], out.pos0) || out.pos0 < 0) {
        err = "PREFILL requires <pos0> <id,id,...>";
        return false;
    }
    if (!parse_strict_csv_ids(toks[1], out.ids, err)) {
        err = "PREFILL: " + err;
        return false;
    }
    return true;
}

inline bool parse_img_command(const std::string& line, ImgCommand& out, std::string& err) {
    out = ImgCommand{};
    if (line.rfind("IMG ", 0) != 0) {
        err = "IMG: missing command prefix";
        return false;
    }
    std::vector<std::string> toks;
    for (std::size_t i = 4u; i < line.size();) {
        while (i < line.size() && (line[i] == ' ' || line[i] == '\t')) ++i;
        const std::size_t s = i;
        while (i < line.size() && line[i] != ' ' && line[i] != '\t') ++i;
        if (i > s) toks.emplace_back(line.substr(s, i - s));
    }
    if (toks.size() != 3u ||
        !parse_strict_int(toks[0], out.pos0) || out.pos0 < 0 ||
        !parse_strict_int(toks[1], out.n_tokens) || out.n_tokens <= 0 ||
        toks[2].empty()) {
        err = "IMG requires <pos0> <n_tokens> <f32_path>";
        return false;
    }
    if (toks[2].find('\r') != std::string::npos || toks[2].find('\n') != std::string::npos) {
        err = "IMG path must not contain raw CR/LF";
        return false;
    }
    return decode_wire_path(toks[2], out.path, err);
}

// ---- <|patch|> segment planner ----

enum class PatchSegmentKind : uint8_t {
    TextTokens = 0,
    Image
};

struct PatchSegment {
    PatchSegmentKind kind = PatchSegmentKind::TextTokens;
    std::vector<int32_t> tokens;
    size_t image_index = 0;
};

struct PatchPlan {
    std::vector<PatchSegment> segments;
    std::vector<int32_t> text_history;
    size_t placeholder_count = 0;
    bool used_prepend_fallback = false;
};

inline bool plan_patch_segments(const std::vector<int32_t>& ids,
                                const std::vector<std::string>& images,
                                PatchPlan& out, std::string& err,
                                int32_t patch_id = kMuseGlimmerDescriptor.kPatchTokenId,
                                int32_t img_start_id = kMuseGlimmerDescriptor.kImageStartTokenId,
                                int32_t img_end_id = kMuseGlimmerDescriptor.kImageEndTokenId) {
    out = PatchPlan{};
    for (int32_t id : ids) {
        if (id == patch_id) ++out.placeholder_count;
    }
    if (const char* ph_err = image_placeholder_error(out.placeholder_count, images.size())) {
        err = ph_err;
        return false;
    }
    out.text_history.reserve(ids.size());
    for (int32_t id : ids) {
        if (id != patch_id) out.text_history.push_back(id);
    }

    if (images.empty()) {
        if (!ids.empty()) {
            out.segments.push_back(PatchSegment{PatchSegmentKind::TextTokens, ids, 0u});
        }
        return true;
    }

    if (out.placeholder_count == 0u) {
        // Single-image fallback when caller omits <|patch|>.
        out.used_prepend_fallback = true;
        out.segments.push_back(PatchSegment{PatchSegmentKind::TextTokens, {img_start_id}, 0u});
        out.segments.push_back(PatchSegment{PatchSegmentKind::Image, {}, 0u});
        std::vector<int32_t> tail;
        tail.reserve(ids.size() + 1u);
        tail.push_back(img_end_id);
        tail.insert(tail.end(), ids.begin(), ids.end());
        out.segments.push_back(PatchSegment{PatchSegmentKind::TextTokens, std::move(tail), 0u});
        return true;
    }

    std::vector<int32_t> cur_text;
    size_t img_idx = 0;
    for (int32_t id : ids) {
        if (id == patch_id) {
            cur_text.push_back(img_start_id);
            out.segments.push_back(PatchSegment{PatchSegmentKind::TextTokens, std::move(cur_text), 0u});
            cur_text.clear();
            out.segments.push_back(PatchSegment{PatchSegmentKind::Image, {}, img_idx++});
            cur_text.push_back(img_end_id);
        } else {
            cur_text.push_back(id);
        }
    }
    if (!cur_text.empty()) {
        out.segments.push_back(PatchSegment{PatchSegmentKind::TextTokens, std::move(cur_text), 0u});
    }
    return true;
}

// ---- CLI option arity (shared with glimmer_main.cpp) ----

inline int cli_option_arity(const std::string& a) noexcept {
    if (a == "--export-tokenizer") return 2;
    if (a == "--model" || a == "--native" || a == "--draft" ||
        a == "--tier-hot" || a == "--tier-slots" || a == "--chunk" || a == "--draft-tokens" ||
        a == "--gpus" || a == "--gpu" || a == "--capacity" || a == "--max-context" ||
        a == "--max-tokens" || a == "--kv" || a == "--elastic" || a == "--kv-init" ||
        a == "--mmproj" || a == "--mmproj-ram" || a == "--image-cache-mib" ||
        a == "--image-cache-dir" || a == "--image-cache-disk-mib" ||
        a == "--image-cache-disk-days" || a == "--split-layer" || a == "--batch" ||
        a == "--temp" || a == "--ids") {
        return 1;
    }
    return 0;
}

// ---- BatchSlotScheduler admission, stop, step, and eviction state machine ----

struct BatchSlotState {
    bool active = false;
    bool stop = false;
    bool ignore_eos = false;
    uint64_t adm_seq = 0;
    int32_t next_token = 0;
    int pos = 0;
    long long produced = 0;
    long long max_new = 0;
};

class BatchSlotScheduler {
public:
    BatchSlotScheduler(int num_slots, int slot_capacity)
        : num_slots_(std::max(1, num_slots)),
          slot_capacity_(std::max(1, slot_capacity)),
          slots_(static_cast<size_t>(std::max(1, num_slots))),
          pending_bstop_seq_(static_cast<size_t>(std::max(1, num_slots)), 0u) {}

    int num_slots() const noexcept { return num_slots_; }
    int slot_capacity() const noexcept { return slot_capacity_; }
    int active_count() const noexcept { return active_count_; }

    const BatchSlotState& slot_state(int slot) const {
        return slots_.at(static_cast<size_t>(slot));
    }

    bool valid_slot(int slot) const noexcept {
        return slot >= 0 && slot < num_slots_;
    }

    bool has_pending_stop_after(int slot, uint64_t seq) const noexcept {
        if (!valid_slot(slot)) return false;
        return pending_bstop_seq_[static_cast<size_t>(slot)] > seq;
    }

    bool request_stop(int slot, uint64_t stop_seq) noexcept {
        if (!valid_slot(slot)) return false;
        const size_t idx = static_cast<size_t>(slot);
        if (slots_[idx].active && stop_seq > slots_[idx].adm_seq) {
            slots_[idx].stop = true;
            return true;
        }
        if (stop_seq > pending_bstop_seq_[idx]) {
            pending_bstop_seq_[idx] = stop_seq;
        }
        return false;
    }

    // Returns true if the slot was admitted as active, false if rejected or cancelled on arrival.
    // On rejection due to invalid slot/busy/capacity, `err` is non-empty.
    // On pre-admission cancellation (`pending_bstop_seq > adm_seq`), returns false with empty `err`.
    bool admit(int slot, uint64_t adm_seq, int prompt_len, int32_t first_token,
               long long max_new, bool ignore_eos, std::string& err) {
        err.clear();
        if (!valid_slot(slot)) {
            err = "invalid batch slot";
            return false;
        }
        if (prompt_len < 0 || max_new < 1 ||
            static_cast<int64_t>(prompt_len) + max_new > slot_capacity_) {
            err = "prompt + max_new exceeds slot capacity";
            return false;
        }
        const size_t idx = static_cast<size_t>(slot);
        if (slots_[idx].active) {
            err = "batch slot is already active";
            return false;
        }
        if (pending_bstop_seq_[idx] > adm_seq) {
            pending_bstop_seq_[idx] = 0u;
            return false;
        }
        pending_bstop_seq_[idx] = 0u;
        BatchSlotState& st = slots_[idx];
        st.active = true;
        st.stop = false;
        st.ignore_eos = ignore_eos;
        st.adm_seq = adm_seq;
        st.next_token = first_token;
        st.pos = prompt_len;
        st.produced = 1;
        st.max_new = max_new;
        ++active_count_;
        return true;
    }

    void drain_stopped(std::vector<int>& out_evicted) {
        out_evicted.clear();
        for (int s = 0; s < num_slots_; ++s) {
            BatchSlotState& st = slots_[static_cast<size_t>(s)];
            if (st.active && st.stop) {
                st.active = false;
                st.stop = false;
                --active_count_;
                out_evicted.push_back(s);
            }
        }
    }

    void active_slots(std::vector<int>& out_slots) const {
        out_slots.clear();
        for (int s = 0; s < num_slots_; ++s) {
            if (slots_[static_cast<size_t>(s)].active) {
                out_slots.push_back(s);
            }
        }
    }

    // Commits a decoded token for an active slot. Sets out_finish to "stop", "cancel", "length",
    // or nullptr if the slot continues. Evicts the slot when out_finish != nullptr.
    bool commit_token(int slot, int32_t token, int32_t eos_id, int32_t eot_id,
                      const char*& out_finish) noexcept {
        out_finish = nullptr;
        if (!valid_slot(slot)) return false;
        BatchSlotState& st = slots_[static_cast<size_t>(slot)];
        if (!st.active) return false;
        ++st.produced;
        ++st.pos;
        const bool hit_eos = !st.ignore_eos && (token == eos_id || token == eot_id);
        if (hit_eos) {
            out_finish = "stop";
        } else if (st.stop) {
            out_finish = "cancel";
        } else if (st.produced >= st.max_new || st.pos >= slot_capacity_) {
            out_finish = "length";
        }
        if (out_finish) {
            st.active = false;
            st.stop = false;
            --active_count_;
        } else {
            st.next_token = token;
        }
        return true;
    }

private:
    int num_slots_ = 1;
    int slot_capacity_ = 1;
    int active_count_ = 0;
    std::vector<BatchSlotState> slots_;
    std::vector<uint64_t> pending_bstop_seq_;
};

} // namespace strata::glimmer
