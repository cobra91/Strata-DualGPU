// engine/src/glimmer/glimmer_main.cpp - Thin CLI and stdio shell over glimmer_protocol,
// glimmer_artifact, and glimmer_plan for Muse-Glimmer 1.5 GGUF.

#include "glimmer_artifact.hpp"
#include "glimmer_engine.hpp"
#include "glimmer_plan.hpp"
#include "glimmer_protocol.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <climits>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace strata::glimmer;

// ---- Stdin reader thread for #10414 line protocol ----

class Lines {
public:
    static std::shared_ptr<Lines> start() {
        auto lines = std::make_shared<Lines>();
        std::thread([lines] { lines->read(); }).detach();
        return lines;
    }

    bool next(std::string& out, bool block = true, uint64_t* out_seq = nullptr) {
        std::unique_lock<std::mutex> lk(m_);
        if (block) {
            cv_.wait(lk, [this] { return !q_.empty() || eof_ || quit_seen_; });
        }
        if (q_.empty()) return false;
        out = std::move(q_.front().text);
        if (out_seq) *out_seq = q_.front().seq;
        q_.pop_front();
        return true;
    }

    bool eof() {
        std::lock_guard<std::mutex> lk(m_);
        return eof_;
    }

    bool quit_seen() {
        std::lock_guard<std::mutex> lk(m_);
        return quit_seen_;
    }

    bool stop_requested_since(uint64_t req_seq) {
        std::lock_guard<std::mutex> lk(m_);
        return stop_ && stop_seq_ > req_seq;
    }

    bool take_stop_since(uint64_t req_seq) {
        std::lock_guard<std::mutex> lk(m_);
        if (stop_ && stop_seq_ > req_seq) {
            stop_ = false;
            return true;
        }
        return false;
    }

    void clear_stop_before(uint64_t req_seq) {
        std::lock_guard<std::mutex> lk(m_);
        if (stop_seq_ <= req_seq) stop_ = false;
    }

    bool poll_stop_since(uint64_t req_seq, std::string& out) {
        std::lock_guard<std::mutex> lk(m_);
        if (stop_ && stop_seq_ > req_seq) {
            stop_ = false;
            out = "STOP";
            return true;
        }
        return false;
    }

    void drain_bstop(std::vector<std::pair<int, uint64_t>>& out_stops) {
        std::lock_guard<std::mutex> lk(m_);
        while (!bstop_q_.empty()) {
            out_stops.push_back(bstop_q_.front());
            bstop_q_.pop_front();
        }
    }

private:
    struct Item {
        std::string text;
        uint64_t seq = 0;
    };

    void read() {
        std::string line;
        while (std::getline(std::cin, line)) {
            while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
            if (line == "STOP") {
                std::lock_guard<std::mutex> lk(m_);
                stop_seq_ = ++seq_;
                stop_ = true;
                cv_.notify_all();
                continue;
            }
            if (line.rfind("BSTOP ", 0) == 0) {
                std::string arg = line.substr(6);
                std::size_t pos = 0;
                while (pos < arg.size() && arg[pos] == ' ') ++pos;
                if (pos > 0) arg.erase(0, pos);
                int slot = 0;
                if (parse_strict_int(arg, slot) && slot >= 0) {
                    std::lock_guard<std::mutex> lk(m_);
                    bstop_q_.push_back({slot, ++seq_});
                }
                cv_.notify_all();
                continue;
            }
            if (line.rfind("BYIELD", 0) == 0) {
                continue;
            }
            const bool is_quit = (line == "QUIT");
            {
                std::lock_guard<std::mutex> lk(m_);
                q_.push_back({std::move(line), ++seq_});
                if (is_quit) quit_seen_ = true;
            }
            cv_.notify_all();
            if (is_quit) return;
        }
        {
            std::lock_guard<std::mutex> lk(m_);
            eof_ = true;
        }
        cv_.notify_all();
    }

    std::mutex m_;
    std::condition_variable cv_;
    std::deque<Item> q_;
    std::deque<std::pair<int, uint64_t>> bstop_q_;
    uint64_t seq_ = 0;
    uint64_t stop_seq_ = 0;
    bool stop_ = false;
    bool eof_ = false;
    bool quit_seen_ = false;
};

// ---- Small formatting / I/O helpers ----

std::string json_str(const std::string& s) {
    std::string o = "\"";
    for (const unsigned char c : s) {
        switch (c) {
        case '"': o += "\\\""; break;
        case '\\': o += "\\\\"; break;
        case '\n': o += "\\n"; break;
        case '\r': o += "\\r"; break;
        case '\t': o += "\\t"; break;
        default:
            if (c < 0x20) {
                char b[8];
                std::snprintf(b, sizeof b, "\\u%04x", c);
                o += b;
            } else {
                o += static_cast<char>(c);
            }
        }
    }
    return o + "\"";
}

bool write_text_file(const std::string& path, const std::string& body, std::string& err) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) {
        err = "cannot write " + path;
        return false;
    }
    const bool ok = std::fwrite(body.data(), 1, body.size(), f) == body.size();
    std::fclose(f);
    if (!ok) err = "short write to " + path;
    return ok;
}

SampleOptions to_sample_options(const WireSampleOptions& w) noexcept {
    SampleOptions s;
    s.temperature = w.temperature;
    s.top_k = w.top_k;
    s.top_p = w.top_p;
    s.min_p = w.min_p;
    s.seed = w.seed;
    s.penalty_repeat = w.penalty_repeat;
    s.penalty_freq = w.penalty_freq;
    s.penalty_present = w.penalty_present;
    s.penalty_last_n = w.penalty_last_n;
    s.pen_from = w.pen_from;
    s.ignore_eos = w.ignore_eos;
    return s;
}

// ---- Tokenizer export backed by glimmer_artifact.hpp ----

int export_tokenizer(const std::string& path, const std::string& dir) {
    std::string err;
    artifact::TokenizerMetadata t;
    if (!artifact::read_tokenizer_metadata_file(path, t, err) || t.tokens.empty()) {
        std::fprintf(stderr, "strata-glimmer: %s\n",
                     (err.empty() ? "no tokenizer.ggml.tokens" : err).c_str());
        return 1;
    }
    std::error_code ec;
    if (std::filesystem::exists(dir + "/vocab.json", ec)) {
        std::printf("%s already has a tokenizer; nothing written\n", dir.c_str());
        return 0;
    }
    std::string vocab = "{", types = "[";
    for (size_t i = 0; i < t.tokens.size(); ++i) {
        if (i) vocab += ',';
        vocab += json_str(t.tokens[i]) + ":" + std::to_string(i);
    }
    vocab += "}";
    for (size_t i = 0; i < t.token_types.size(); ++i) {
        types += (i ? "," : "") + std::to_string(t.token_types[i]);
    }
    types += "]";
    std::string merges;
    for (const std::string& m : t.merges) merges += m + "\n";
    const std::string cfg =
        "{\n \"model\": \"gpt2\",\n \"pre\": " + json_str(t.pre.empty() ? "gpt2" : t.pre) +
        ",\n \"vocab_size\": " + std::to_string(t.tokens.size()) +
        ",\n \"n_merges\": " + std::to_string(t.merges.size()) +
        ",\n \"special_ids\": {" +
        (t.bos_token_id >= 0 ? "\"bos\":" + std::to_string(t.bos_token_id) : "") +
        (t.bos_token_id >= 0 && t.eos_token_id >= 0 ? "," : "") +
        (t.eos_token_id >= 0 ? "\"eos\":" + std::to_string(t.eos_token_id) : "") +
        "},\n \"add_bos_token\": false,\n \"source\": " +
        json_str("Muse Glimmer GGUF metadata") + "\n}\n";
    std::filesystem::create_directories(dir, ec);
    if (!write_text_file(dir + "/vocab.json", vocab, err) ||
        !write_text_file(dir + "/merges.txt", merges, err) ||
        !write_text_file(dir + "/token_type.json", types, err) ||
        !write_text_file(dir + "/tokenizer.json", cfg, err) ||
        (!t.chat_template.empty() &&
         !write_text_file(dir + "/chat_template.jinja", t.chat_template, err))) {
        std::fprintf(stderr, "strata-glimmer: %s\n", err.c_str());
        return 1;
    }
    std::printf("wrote %s: vocab %zu, merges %zu, token types %zu, template %zu bytes\n",
                dir.c_str(), t.tokens.size(), t.merges.size(),
                t.token_types.size(), t.chat_template.size());
    return 0;
}

// ---- CLI helpers ----

bool parse_gpu_list(const std::string& list, int& out_count, std::string& out_normalized) {
    if (list.empty()) return false;
    std::vector<int> seen;
    std::string norm;
    std::size_t i = 0;
    for (;;) {
        const std::size_t comma = list.find(',', i);
        const std::string part =
            list.substr(i, comma == std::string::npos ? std::string::npos : comma - i);
        int dev = -1;
        if (part.empty() || !parse_strict_int(part, dev) || dev < 0) return false;
        if (std::find(seen.begin(), seen.end(), dev) != seen.end()) return false;
        seen.push_back(dev);
        if (!norm.empty()) norm.push_back(',');
        norm += std::to_string(dev);
        if (comma == std::string::npos) break;
        i = comma + 1;
    }
    if (seen.empty()) return false;
    out_count = static_cast<int>(seen.size());
    out_normalized = std::move(norm);
    return true;
}

bool prescan_serve_flag(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--") break;
        if (a == "--serve") return true;
        i += cli_option_arity(a);
    }
    return false;
}

void print_usage() {
    std::cerr << "Usage:\n"
              << "  strata-glimmer --model MODEL.gguf [--draft DRAFT.gguf] [--gpus 1|2] [--gpu LIST] [--capacity N]\n"
              << "                 [--kv fp16|q8_0|q5_0|q4_0] [--elastic 0|1] [--kv-init N] [--batch N]\n"
              << "                 [--split-layer N] [--mmproj PATH] [--mmproj-ram 0|1]\n"
#ifdef STRATA_USE_HIP
              << "                 [--tier-hot N] [--tier-slots N] [--chunk N] [--draft-tokens N]\n"
#endif
              << "                 [--ids 200000,1,...] [--max-tokens N] [--temp T] [--serve] [--serve-stdio]\n"
              << "  strata-glimmer --export-tokenizer MODEL.gguf DIR\n";
}

// ---- #10414 line protocol server shell over glimmer_protocol.hpp ----

int run_serve_line_proto(GlimmerEngine& engine, int capacity, int read_windows) {
    const auto& cfg = engine.config();
    const int n_slots = engine.max_batch();
    const int slot_cap = (n_slots > 1) ? engine.slot_capacity() : capacity;
    if (n_slots > 1) {
        std::printf("INFO batch_slots=%d slot_cache=1\n", n_slots);
    }
    if (engine.has_mmproj()) {
        std::printf("INFO images=1 vision_reader=cpu vision_image_size=%d vision_patch_size=%d vision_merge_size=%d\n",
                    engine.vision_image_size(), engine.vision_patch_size(), engine.vision_merge_size());
    }
    std::printf("READY %d stop\n", slot_cap);
    std::fflush(stdout);
    auto in = Lines::start();

    struct BatchSlotPayload {
        SampleOptions smp;
        std::mt19937_64 rng;
        std::vector<int32_t> pen_hist;
        std::chrono::steady_clock::time_point t0;
    };
    BatchSlotScheduler scheduler(n_slots, slot_cap);
    std::vector<BatchSlotPayload> payloads(static_cast<size_t>(std::max(1, n_slots)));

    auto apply_bstop = [&]() {
        std::vector<std::pair<int, uint64_t>> stops;
        in->drain_bstop(stops);
        for (const auto& [s, sseq] : stops) {
            scheduler.request_stop(s, sseq);
        }
    };
    auto ms_since = [](std::chrono::steady_clock::time_point t0) -> double {
        return std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
    };
    auto window = [&]() {
        apply_bstop();
        if (scheduler.active_count() == 0) return;

        std::vector<int> evicted;
        scheduler.drain_stopped(evicted);
        for (int b : evicted) {
            const auto& st = scheduler.slot_state(b);
            std::printf("BDONE %d %lld cancel %.1f\n",
                        b, st.produced, ms_since(payloads[b].t0));
        }
        if (scheduler.active_count() == 0) {
            if (!evicted.empty()) std::fflush(stdout);
            return;
        }

        std::vector<int> act;
        scheduler.active_slots(act);
        std::vector<GlimmerEngine::BatchStepSlot> step_slots;
        step_slots.reserve(act.size());
        for (int b : act) {
            const auto& st = scheduler.slot_state(b);
            auto& pl = payloads[b];
            step_slots.push_back({b, st.pos, st.next_token, &pl.smp, &pl.rng, &pl.pen_hist});
        }

        std::vector<int32_t> next_toks;
        engine.batch_decode_step(step_slots, next_toks);
        apply_bstop();

        for (size_t k = 0; k < act.size(); ++k) {
            const int b = act[k];
            const int32_t y = next_toks[k];
            auto& pl = payloads[b];
            std::printf("BT %d %d\n", b, static_cast<int>(y));
            if (pl.smp.penalties_active()) pl.pen_hist.push_back(y);
            const char* fin = nullptr;
            scheduler.commit_token(b, y, cfg.eos_id, cfg.eot_id, fin);
            if (fin) {
                std::printf("BDONE %d %lld %s %.1f\n",
                            b, scheduler.slot_state(b).produced, fin, ms_since(pl.t0));
            }
        }
        std::fflush(stdout);
    };

    std::string line;
    uint64_t line_seq = 0;
    for (;;) {
        apply_bstop();
        if (!in->next(line, scheduler.active_count() == 0, &line_seq)) {
            if (scheduler.active_count() == 0) {
                if (in->eof() || in->quit_seen()) return 0;
                continue;
            }
            window();
            continue;
        }
        if (line.empty()) {
            if (scheduler.active_count() > 0) window();
            continue;
        }
        if (line == "QUIT") {
            while (scheduler.active_count() > 0) window();
            return 0;
        }
        if (line == "STOP") continue;

        if (line.rfind("BGEN ", 0) == 0) {
            BgenCommand bcmd;
            std::string err;
            if (!parse_bgen_command(line, bcmd, err)) {
                std::printf("ERR %s\n", err.c_str());
                std::fflush(stdout);
                if (scheduler.active_count() > 0) window();
                continue;
            }
            const int slot = bcmd.slot;
            const GenCommand& r = bcmd.req;
            if (n_slots < 2 || !scheduler.valid_slot(slot)) {
                std::printf("ERR invalid batch slot %d (--batch %d)\n", slot, n_slots);
                std::fflush(stdout);
                if (scheduler.active_count() > 0) window();
                continue;
            }
            if (scheduler.slot_state(slot).active) {
                std::printf("ERR BGEN: no such free slot (--batch %d)\n", n_slots);
                std::fflush(stdout);
                if (scheduler.active_count() > 0) window();
                continue;
            }
            constexpr int32_t kPatchId = kMuseGlimmerDescriptor.kPatchTokenId;
            std::size_t b_placeholders = 0;
            for (int32_t id : r.ids) {
                if (id == kPatchId) ++b_placeholders;
            }
            if (const char* ph_err = image_placeholder_error(b_placeholders, r.images.size())) {
                std::printf("ERR %s\n", ph_err);
                std::fflush(stdout);
                if (scheduler.active_count() > 0) window();
                continue;
            }
            if (!r.images.empty()) {
                std::printf("ERR images not supported in batch slots\n");
                std::fflush(stdout);
                if (scheduler.active_count() > 0) window();
                continue;
            }
            if (r.pos0_override > 0) {
                std::printf("ERR pos0 override not supported in batch slots\n");
                std::fflush(stdout);
                if (scheduler.active_count() > 0) window();
                continue;
            }
            bool bad = false;
            for (int32_t id : r.ids) bad = bad || id < 0 || id >= cfg.vocab_size;
            if (bad) {
                std::printf("ERR token outside vocabulary\n");
                std::fflush(stdout);
                if (scheduler.active_count() > 0) window();
                continue;
            }
            if (static_cast<int64_t>(r.ids.size()) + r.max_new > slot_cap) {
                std::printf("ERR prompt (%zu tokens) + max_new (%d) exceeds slot capacity (%d)\n",
                            r.ids.size(), r.max_new, slot_cap);
                std::fflush(stdout);
                if (scheduler.active_count() > 0) window();
                continue;
            }
            in->clear_stop_before(line_seq);
            auto bgen_stopped = [&]() -> bool {
                return in->stop_requested_since(line_seq) ||
                       scheduler.has_pending_stop_after(slot, line_seq);
            };
            if (bgen_stopped()) {
                (void) in->take_stop_since(line_seq);
                emit_done16(0, r.ids.size(), 0.0, 0.0, "cancel", 0, 0, 0, 0);
                std::printf("BADM %d 0\n", slot);
                std::fflush(stdout);
                if (scheduler.active_count() > 0) window();
                continue;
            }
            const SampleOptions smp = to_sample_options(r.smp);
            std::mt19937_64 rng(smp.seed ? smp.seed : 42ULL);
            std::vector<int32_t> pen_hist;
            int32_t first_tok = 0;
            int reused = 0, fresh = 0, last_done = 0;
            double pp_ms = 0.0;
            bool emitted_bresume = false;
            try {
                const bool ok = engine.prefill_slot(
                    slot, r.ids, r.max_new, smp, r.cache_prompt,
                    rng, pen_hist, first_tok, reused, fresh, pp_ms,
                    [&](int done, int total, double elapsed_ms) -> bool {
                        last_done = done;
                        if (!emitted_bresume && reused > 0) {
                            std::printf("RESUME %d\n", reused);
                            emitted_bresume = true;
                        }
                        const int worked = std::max(0, done - reused);
                        const double tok_s = (elapsed_ms > 0.0) ? (worked * 1000.0 / elapsed_ms) : 0.0;
                        std::printf("PP %d %d %.1f %.1f\n", done, total, elapsed_ms, tok_s);
                        std::fflush(stdout);
                        apply_bstop();
                        if (scheduler.active_count() > 0 && done < total) {
                            for (int w = 0; w < read_windows && scheduler.active_count() > 0; ++w) {
                                window();
                            }
                        }
                        if (bgen_stopped() && done < total) return false;
                        return true;
                    });
                if (!ok) {
                    (void) in->take_stop_since(line_seq);
                    const int got = std::max(0, last_done - reused);
                    emit_done16(0, r.ids.size(), pp_ms, 0.0, "cancel", 0, 0, reused, got);
                    std::printf("BADM %d 0\n", slot);
                    std::fflush(stdout);
                    if (scheduler.active_count() > 0) window();
                    continue;
                }
                if (!emitted_bresume && reused > 0) {
                    std::printf("RESUME %d\n", reused);
                    emitted_bresume = true;
                }
                std::printf("T %d\n", static_cast<int>(first_tok));
                const bool hit_eos = !r.ignore_eos && (first_tok == cfg.eos_id || first_tok == cfg.eot_id);
                const bool bstop_pending = scheduler.has_pending_stop_after(slot, line_seq);
                const bool cancelled_now = in->take_stop_since(line_seq) || bstop_pending;
                const char* fin = hit_eos ? "stop" : (cancelled_now ? "cancel" : "length");
                const bool want_cont = !hit_eos && !cancelled_now && (r.max_new > 1) &&
                                       (static_cast<int>(r.ids.size()) < slot_cap);
                bool admitted = false;
                if (want_cont) {
                    std::string adm_err;
                    admitted = scheduler.admit(slot, line_seq, static_cast<int>(r.ids.size()),
                                               first_tok, r.max_new, r.ignore_eos, adm_err);
                    if (admitted) {
                        auto& pl = payloads[slot];
                        pl.smp = smp;
                        pl.rng = rng;
                        pl.pen_hist = std::move(pen_hist);
                        pl.t0 = std::chrono::steady_clock::now();
                    } else if (!adm_err.empty()) {
                        std::printf("ERR %s\n", adm_err.c_str());
                        std::fflush(stdout);
                        if (scheduler.active_count() > 0) window();
                        continue;
                    }
                }
                emit_done16(1, r.ids.size(), pp_ms, 0.0, admitted ? "length" : fin,
                            0, 0, reused, fresh);
                std::printf("BADM %d %d\n", slot, admitted ? 1 : 0);
                std::fflush(stdout);
            } catch (const CudaError&) {
                throw;
            } catch (const std::exception& e) {
                std::printf("ERR %s\n", e.what());
                std::fflush(stdout);
            }
            if (scheduler.active_count() > 0) window();
            continue;
        }

        if (scheduler.active_count() > 0) {
            std::printf("ERR batch slots are active; use BGEN/BSTOP\n");
            std::fflush(stdout);
            window();
            continue;
        }

        if (line.rfind("PREFILL ", 0) == 0) {
            PrefillCommand pcmd;
            std::string err;
            if (!parse_prefill_command(line, pcmd, err)) {
                std::printf("ERR %s\n", err.c_str());
                std::fflush(stdout);
                continue;
            }
            bool bad_tok = false;
            for (int32_t id : pcmd.ids) bad_tok = bad_tok || id < 0 || id >= cfg.vocab_size;
            if (bad_tok) {
                std::printf("ERR token outside vocabulary\n");
                std::fflush(stdout);
                continue;
            }
            try {
                engine.prefill_tokens(pcmd.ids.data(), static_cast<int>(pcmd.ids.size()), pcmd.pos0);
                std::printf("PREFILL_OK %d\n", pcmd.pos0 + static_cast<int>(pcmd.ids.size()));
            } catch (const CudaError&) {
                throw;
            } catch (const std::exception& e) {
                std::printf("ERR %s\n", e.what());
            }
            std::fflush(stdout);
            continue;
        }

        if (line.rfind("ENC_IMG ", 0) == 0) {
            std::size_t i = 8u;
            while (i < line.size() && (line[i] == ' ' || line[i] == '\t')) ++i;
            const std::size_t p_start = i;
            while (i < line.size() && line[i] != ' ' && line[i] != '\t') ++i;
            const std::string pos0_s = line.substr(p_start, i - p_start);
            while (i < line.size() && (line[i] == ' ' || line[i] == '\t')) ++i;
            const std::size_t f_start = i;
            while (i < line.size() && line[i] != ' ' && line[i] != '\t') ++i;
            const std::string ipath = line.substr(f_start, i - f_start);
            int pos0 = 0;
            if (!parse_strict_int(pos0_s, pos0) || pos0 < 0 || ipath.empty()) {
                std::printf("ERR ENC_IMG requires <pos0> <image_path>\n");
                std::fflush(stdout);
                continue;
            }
            try {
                int n_tok = 0;
                std::string verr;
                if (!engine.encode_and_ingest_image(ipath, pos0, n_tok, verr)) {
                    std::printf("ERR %s\n", verr.c_str());
                } else {
                    std::printf("IMG_OK %d\n", n_tok);
                }
            } catch (const CudaError&) {
                throw;
            } catch (const std::exception& e) {
                std::printf("ERR %s\n", e.what());
            }
            std::fflush(stdout);
            continue;
        }

        if (line.rfind("IMG ", 0) == 0) {
            if (!engine.has_mmproj()) {
                std::printf("ERR no_mmproj\n");
                std::fflush(stdout);
                continue;
            }
            ImgCommand icmd;
            std::string err;
            if (!parse_img_command(line, icmd, err)) {
                std::printf("ERR %s\n", err.c_str());
                std::fflush(stdout);
                continue;
            }
            if (icmd.pos0 > capacity || icmd.n_tokens > capacity - icmd.pos0) {
                std::printf("ERR IMG range exceeds context capacity\n");
                std::fflush(stdout);
                continue;
            }
            if (cfg.n_embd <= 0 ||
                static_cast<size_t>(icmd.n_tokens) >
                    std::numeric_limits<size_t>::max() / static_cast<size_t>(cfg.n_embd) ||
                static_cast<size_t>(icmd.n_tokens) * static_cast<size_t>(cfg.n_embd) >
                    std::numeric_limits<size_t>::max() / sizeof(float)) {
                std::printf("ERR IMG size overflow\n");
                std::fflush(stdout);
                continue;
            }
            try {
                const size_t n_floats =
                    static_cast<size_t>(icmd.n_tokens) * static_cast<size_t>(cfg.n_embd);
                FILE* raw_f = std::fopen(icmd.path.c_str(), "rb");
                if (!raw_f) {
                    std::printf("ERR cannot open image embedding file\n");
                    std::fflush(stdout);
                    continue;
                }
                struct FileCloser {
                    void operator()(FILE* p) const noexcept { if (p) std::fclose(p); }
                };
                std::unique_ptr<FILE, FileCloser> f_owner(raw_f);
                std::vector<float> buf(n_floats);
                const size_t got = std::fread(buf.data(), sizeof(float), n_floats, f_owner.get());
                f_owner.reset();
                if (got != n_floats) {
                    std::printf("ERR short read on image embedding file\n");
                    std::fflush(stdout);
                    continue;
                }
                engine.ingest_embeddings(buf.data(), icmd.n_tokens, icmd.pos0);
                std::printf("IMG_OK %d\n", icmd.n_tokens);
            } catch (const CudaError&) {
                throw;
            } catch (const std::exception& e) {
                std::printf("ERR %s\n", e.what());
            }
            std::fflush(stdout);
            continue;
        }

        if (line.rfind("GEN ", 0) != 0) {
            std::printf("ERR this engine serves GEN, STOP and QUIT only (got: %.64s)\n", line.c_str());
            std::fflush(stdout);
            continue;
        }

        GenCommand r;
        std::string err;
        if (!parse_gen_command(line, r, err)) {
            std::printf("ERR %s\n", err.c_str());
            std::fflush(stdout);
            continue;
        }
        bool bad = false;
        for (int32_t id : r.ids) bad = bad || id < 0 || id >= cfg.vocab_size;
        if (bad) {
            std::printf("ERR token outside vocabulary\n");
            std::fflush(stdout);
            continue;
        }
        const int req_pos0 = (r.pos0_override >= 0) ? r.pos0_override : 0;
        if (static_cast<int64_t>(req_pos0) + static_cast<int64_t>(r.ids.size()) + r.max_new > capacity) {
            std::printf("ERR the prompt and its %d new tokens need %lld of %d context positions\n",
                        r.max_new,
                        static_cast<long long>(req_pos0) + static_cast<long long>(r.ids.size()) + r.max_new,
                        capacity);
            std::fflush(stdout);
            continue;
        }

        // Validate placeholders and plan <|patch|> replacement segments before any KV write.
        PatchPlan patch_plan;
        if (!plan_patch_segments(r.ids, r.images, patch_plan, err)) {
            std::printf("ERR %s\n", err.c_str());
            std::fflush(stdout);
            continue;
        }
        if (!r.images.empty()) {
            if (!engine.has_mmproj()) {
                std::printf("ERR no_mmproj\n");
                std::fflush(stdout);
                continue;
            }
            constexpr int32_t kImgStartId = kMuseGlimmerDescriptor.kImageStartTokenId;
            constexpr int32_t kImgEndId = kMuseGlimmerDescriptor.kImageEndTokenId;
            if (kImgStartId < 0 || kImgStartId >= cfg.vocab_size ||
                kImgEndId < 0 || kImgEndId >= cfg.vocab_size) {
                std::printf("ERR image framing token outside vocabulary\n");
                std::fflush(stdout);
                continue;
            }
        }

        in->clear_stop_before(line_seq);
        bool cancelled = false;
        long long produced = 0;
        bool hit_eos = false;
        int last_pp_done = 0;
        auto control = [&]() -> bool {
            if (cancelled) return true;
            std::string ctl;
            bool stop = false;
            while (in->poll_stop_since(line_seq, ctl)) {
                stop = true;
            }
            if (stop) cancelled = true;
            return cancelled;
        };

        const auto t_req_start = std::chrono::steady_clock::now();
        auto req_elapsed_ms = [&]() -> double {
            return std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_req_start).count();
        };
        auto emit_pp = [&](int done, int total, int cached_n) {
            last_pp_done = done;
            const double elapsed_ms = req_elapsed_ms();
            const int worked = std::max(0, done - cached_n);
            const double tok_s = (elapsed_ms > 0.0) ? (worked * 1000.0 / elapsed_ms) : 0.0;
            std::printf("PP %d %d %.1f %.1f\n", done, total, elapsed_ms, tok_s);
            std::fflush(stdout);
        };
        auto finish_img_cancel = [&]() {
            engine.invalidate_cache();
            emit_done16(0, r.ids.size(), req_elapsed_ms(), 0.0, "cancel", 0, 0, 0, last_pp_done);
            std::fflush(stdout);
        };

        const SampleOptions smp = to_sample_options(r.smp);
        RunStats stats;
        std::vector<int32_t> gen_ids;
        const std::vector<int32_t>* pen_prompt_ptr = nullptr;
        int gen_pos0 = r.pos0_override;
        int prior_pp_done = 0;
        double prep_ms = 0.0;
        struct ReqInvalidateGuard {
            GlimmerEngine& eng;
            bool active = false;
            ~ReqInvalidateGuard() { if (active) eng.invalidate_cache(); }
            void arm() { active = true; }
            void disarm() { active = false; }
        } img_inv_guard{engine};

        try {
            if (!r.images.empty()) {
                pen_prompt_ptr = &patch_plan.text_history;
                int cur_pos = (r.pos0_override >= 0) ? r.pos0_override : 0;
                bool img_err = false;
                bool img_cancelled = false;

                // Precompute trailing text token counts after each segment for PP totals.
                const size_t n_seg = patch_plan.segments.size();
                std::vector<int> tail_text_toks(n_seg, 0);
                for (size_t s = n_seg; s-- > 1;) {
                    const int here = (patch_plan.segments[s].kind == PatchSegmentKind::TextTokens)
                                         ? static_cast<int>(patch_plan.segments[s].tokens.size())
                                         : 0;
                    tail_text_toks[s - 1] = tail_text_toks[s] + here;
                }

                for (size_t s = 0; s + 1 < n_seg; ++s) {
                    const PatchSegment& seg = patch_plan.segments[s];
                    const int rem_after = std::max(1, tail_text_toks[s]);
                    if (control()) {
                        img_cancelled = true;
                        break;
                    }
                    if (seg.kind == PatchSegmentKind::TextTokens) {
                        const int seg_n = static_cast<int>(seg.tokens.size());
                        img_inv_guard.arm();
                        if (patch_plan.used_prepend_fallback && s == 0) {
                            engine.prefill_tokens(seg.tokens.data(), seg_n, cur_pos);
                            cur_pos += seg_n;
                            prior_pp_done += seg_n;
                            if (control()) {
                                img_cancelled = true;
                                break;
                            }
                            emit_pp(prior_pp_done, prior_pp_done + rem_after, 0);
                        } else {
                            engine.prefill_tokens(seg.tokens.data(), seg_n, cur_pos,
                                [&](int cdone, int /*ctotal*/) -> bool {
                                    if (control()) return false;
                                    emit_pp(prior_pp_done + cdone,
                                            prior_pp_done + seg_n + rem_after, 0);
                                    return !control();
                                });
                            if (cancelled) {
                                img_cancelled = true;
                                break;
                            }
                            cur_pos += seg_n;
                            prior_pp_done += seg_n;
                        }
                    } else {
                        int n_img = 0;
                        std::string verr;
                        if (!engine.encode_and_ingest_image(
                                r.images[seg.image_index], cur_pos, n_img, verr,
                                [&](int cdone, int ctotal) -> bool {
                                    if (control()) return false;
                                    emit_pp(prior_pp_done + cdone,
                                            prior_pp_done + ctotal + rem_after, 0);
                                    return !control();
                                })) {
                            if (cancelled) {
                                img_cancelled = true;
                                break;
                            }
                            std::printf("ERR %s\n", verr.c_str());
                            std::fflush(stdout);
                            img_err = true;
                            break;
                        }
                        if (cancelled) {
                            img_cancelled = true;
                            break;
                        }
                        cur_pos += n_img;
                        prior_pp_done += n_img;
                    }
                }
                if (img_cancelled) {
                    finish_img_cancel();
                    img_inv_guard.disarm();
                    continue;
                }
                if (img_err) continue;

                gen_ids = std::move(patch_plan.segments.back().tokens);
                gen_pos0 = cur_pos;
                if (static_cast<int64_t>(gen_pos0) + static_cast<int64_t>(gen_ids.size()) + r.max_new > capacity) {
                    std::printf("ERR the prompt with image tokens and its %d new tokens need %lld of %d context positions\n",
                                r.max_new,
                                static_cast<long long>(gen_pos0) + static_cast<long long>(gen_ids.size()) + r.max_new,
                                capacity);
                    std::fflush(stdout);
                    continue;
                }
                prep_ms = req_elapsed_ms();
            } else {
                gen_ids = std::move(patch_plan.segments.back().tokens);
            }

            bool emitted_resume = false;
            engine.generate(gen_ids, r.max_new, smp, r.images.empty() && r.cache_prompt, stats,
                [&](const std::vector<int32_t>& delta) -> bool {
                    if (control()) return false;
                    if (!emitted_resume && stats.cached_tokens > 0) {
                        std::printf("RESUME %d\n", stats.cached_tokens);
                        emitted_resume = true;
                    }
                    for (int32_t id : delta) {
                        std::printf("T %d\n", static_cast<int>(id));
                        ++produced;
                        if (!r.ignore_eos && (id == cfg.eos_id || id == cfg.eot_id)) {
                            hit_eos = true;
                        }
                    }
                    std::fflush(stdout);
                    return !control();
                }, gen_pos0,
                [&](int done, int total, double /*elapsed_ms*/) -> bool {
                    if (control()) return false;
                    if (!emitted_resume && stats.cached_tokens > 0) {
                        std::printf("RESUME %d\n", stats.cached_tokens);
                        emitted_resume = true;
                    }
                    emit_pp(prior_pp_done + done, prior_pp_done + total, stats.cached_tokens);
                    return !control();
                }, pen_prompt_ptr);

            if (!cancelled) img_inv_guard.disarm();

            if (!emitted_resume && stats.cached_tokens > 0) {
                std::printf("RESUME %d\n", stats.cached_tokens);
                emitted_resume = true;
            }
            const char* finish = cancelled ? "cancel" : (hit_eos ? "stop" : "length");
            const double prompt_ms = !r.images.empty()
                                         ? (prep_ms + stats.pp_s * 1000.0)
                                         : (stats.pp_s * 1000.0);
            const double decode_ms = stats.decode_s * 1000.0;
            const size_t report_prompt = !r.images.empty()
                                             ? static_cast<size_t>(gen_pos0) + gen_ids.size()
                                             : r.ids.size();
            const int fresh_n = std::max(
                0, (cancelled ? last_pp_done : static_cast<int>(report_prompt)) - stats.cached_tokens);
            emit_done16(produced, report_prompt, prompt_ms, decode_ms, finish,
                        stats.drafts_accepted, stats.drafts_offered, stats.cached_tokens, fresh_n);
        } catch (const CudaError&) {
            throw;
        } catch (const std::exception& e) {
            std::printf("ERR %s\n", e.what());
        }
        std::fflush(stdout);
    }
}

// ============================================================================
// Legacy --serve-stdio JSON protocol (isolated, behavior unchanged)
// ============================================================================

bool is_strict_json_number(const std::string& s) {
    if (s.empty()) return false;
    size_t i = 0;
    if (s[i] == '-') {
        ++i;
        if (i >= s.size()) return false;
    }
    if (s[i] == '0') {
        ++i;
    } else if (s[i] >= '1' && s[i] <= '9') {
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
    } else {
        return false;
    }
    if (i < s.size() && s[i] == '.') {
        ++i;
        if (i >= s.size() || s[i] < '0' || s[i] > '9') return false;
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
    }
    if (i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
        ++i;
        if (i < s.size() && (s[i] == '+' || s[i] == '-')) ++i;
        if (i >= s.size() || s[i] < '0' || s[i] > '9') return false;
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
    }
    return i == s.size();
}

bool parse_int_array(const std::string& json, const std::string& key, std::vector<int32_t>& out) {
    out.clear();
    const size_t kpos = json.find("\"" + key + "\"");
    if (kpos == std::string::npos) return false;
    const size_t lb = json.find('[', kpos);
    const size_t rb = json.find(']', lb);
    if (lb == std::string::npos || rb == std::string::npos) return false;
    const char* p = json.c_str() + lb + 1;
    const char* end = json.c_str() + rb;
    while (p < end) {
        while (p < end && (std::isspace(static_cast<unsigned char>(*p)) || *p == ',')) ++p;
        if (p >= end) break;
        const char* tok_start = p;
        while (p < end && *p != ',' && !std::isspace(static_cast<unsigned char>(*p))) ++p;
        const std::string tok(tok_start, static_cast<size_t>(p - tok_start));
        int iv = 0;
        if (!is_strict_json_number(tok) || !parse_strict_int(tok, iv) || iv < 0) return false;
        out.push_back(static_cast<int32_t>(iv));
    }
    return !out.empty();
}

bool json_skip_ws(const std::string& s, size_t& i) {
    while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
    return i < s.size();
}

bool json_parse_hex4(const std::string& s, size_t& i, uint32_t& out) {
    if (i + 4 > s.size()) return false;
    uint32_t v = 0;
    for (int k = 0; k < 4; ++k) {
        const char ch = s[i++];
        v <<= 4;
        if (ch >= '0' && ch <= '9') v |= static_cast<uint32_t>(ch - '0');
        else if (ch >= 'a' && ch <= 'f') v |= static_cast<uint32_t>(ch - 'a' + 10);
        else if (ch >= 'A' && ch <= 'F') v |= static_cast<uint32_t>(ch - 'A' + 10);
        else return false;
    }
    out = v;
    return true;
}

void json_append_utf8(std::string& out, uint32_t cp) {
    if (cp <= 0x7Fu) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

bool json_parse_string(const std::string& s, size_t& i, std::string& out) {
    if (i >= s.size() || s[i] != '"') return false;
    ++i;
    out.clear();
    while (i < s.size()) {
        const char c = s[i++];
        if (c == '\\') {
            if (i >= s.size()) return false;
            const char e = s[i++];
            switch (e) {
            case '"':  out.push_back('"'); break;
            case '\\': out.push_back('\\'); break;
            case '/':  out.push_back('/'); break;
            case 'b':  out.push_back('\b'); break;
            case 'f':  out.push_back('\f'); break;
            case 'n':  out.push_back('\n'); break;
            case 'r':  out.push_back('\r'); break;
            case 't':  out.push_back('\t'); break;
            case 'u': {
                uint32_t cp = 0;
                if (!json_parse_hex4(s, i, cp)) return false;
                if (cp >= 0xD800u && cp <= 0xDBFFu) {
                    if (i + 2 > s.size() || s[i] != '\\' || s[i + 1] != 'u') return false;
                    i += 2;
                    uint32_t low = 0;
                    if (!json_parse_hex4(s, i, low) || low < 0xDC00u || low > 0xDFFFu) return false;
                    cp = 0x10000u + (((cp - 0xD800u) << 10) | (low - 0xDC00u));
                } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                    return false;
                }
                json_append_utf8(out, cp);
                break;
            }
            default:
                return false;
            }
        } else if (c == '"') {
            return true;
        } else if (static_cast<unsigned char>(c) < 0x20u) {
            return false;
        } else {
            out.push_back(c);
        }
    }
    return false;
}

bool json_skip_value(const std::string& s, size_t& i) {
    if (!json_skip_ws(s, i)) return false;
    if (s[i] == '"') {
        std::string tmp;
        return json_parse_string(s, i, tmp);
    }
    if (s[i] == '{' || s[i] == '[') {
        std::vector<char> stack;
        stack.push_back((s[i] == '{') ? '}' : ']');
        ++i;
        while (i < s.size() && !stack.empty()) {
            if (s[i] == '"') {
                std::string tmp;
                if (!json_parse_string(s, i, tmp)) return false;
            } else if (s[i] == '{' || s[i] == '[') {
                stack.push_back((s[i] == '{') ? '}' : ']');
                ++i;
            } else if (s[i] == '}' || s[i] == ']') {
                if (stack.back() != s[i]) return false;
                stack.pop_back();
                ++i;
            } else {
                ++i;
            }
        }
        return stack.empty();
    }
    const size_t start = i;
    while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']' &&
           !std::isspace(static_cast<unsigned char>(s[i]))) {
        ++i;
    }
    if (i == start) return false;
    const std::string tok = s.substr(start, i - start);
    return tok == "true" || tok == "false" || tok == "null" || is_strict_json_number(tok);
}

bool get_json_num_token(const std::string& json, const std::string& key,
                        std::string& out, bool& bad_syntax) {
    bad_syntax = false;
    size_t i = 0;
    if (!json_skip_ws(json, i) || json[i] != '{') return false;
    ++i;
    while (json_skip_ws(json, i)) {
        if (json[i] == '}') return false;
        std::string k;
        if (!json_parse_string(json, i, k)) { bad_syntax = true; return false; }
        if (!json_skip_ws(json, i) || json[i] != ':') { bad_syntax = true; return false; }
        ++i;
        if (!json_skip_ws(json, i)) { bad_syntax = true; return false; }
        const size_t val_start = i;
        if (!json_skip_value(json, i)) { bad_syntax = true; return false; }
        const size_t val_end = i;
        if (!json_skip_ws(json, i) || (json[i] != ',' && json[i] != '}')) {
            bad_syntax = true;
            return false;
        }
        if (k == key) {
            out = json.substr(val_start, val_end - val_start);
            if (!is_strict_json_number(out)) { bad_syntax = true; return false; }
            return true;
        }
        if (json[i] == '}') return false;
        ++i;
    }
    return false;
}

bool get_json_bool(const std::string& json, const std::string& key, bool def) {
    const size_t kpos = json.find("\"" + key + "\"");
    if (kpos == std::string::npos) return def;
    const size_t col = json.find(':', kpos + key.size() + 2);
    if (col == std::string::npos) return def;
    const char* p = json.c_str() + col + 1;
    while (*p && std::isspace(static_cast<unsigned char>(*p))) ++p;
    if (std::strncmp(p, "true", 4) == 0) return true;
    if (std::strncmp(p, "false", 5) == 0) return false;
    return def;
}

int run_serve_stdio(GlimmerEngine& engine, int capacity, int max_batch, int max_tokens) {
    std::cout << "{\"ready\":true,\"capacity\":" << capacity
              << ",\"batch\":" << max_batch << "}" << std::endl;
    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        bool has_batch_key = false;
        size_t batch_arr_pos = 0;
        {
            size_t i = 0;
            if (json_skip_ws(line, i) && line[i] == '{') {
                ++i;
                bool first_k = true;
                while (json_skip_ws(line, i) && line[i] != '}') {
                    if (!first_k) {
                        if (line[i] != ',') { has_batch_key = false; break; }
                        ++i;
                        if (!json_skip_ws(line, i) || line[i] == '}') { has_batch_key = false; break; }
                    }
                    first_k = false;
                    std::string k;
                    if (!json_parse_string(line, i, k) || !json_skip_ws(line, i) || line[i] != ':') {
                        has_batch_key = false;
                        break;
                    }
                    ++i;
                    if (!json_skip_ws(line, i)) { has_batch_key = false; break; }
                    if (k == "batch") {
                        has_batch_key = true;
                        batch_arr_pos = i;
                        break;
                    }
                    if (!json_skip_value(line, i)) { has_batch_key = false; break; }
                }
            }
        }
        if (has_batch_key) {
            size_t i = batch_arr_pos;
            bool ok_b = (i < line.size() && line[i] == '[');
            if (ok_b) ++i;
            std::vector<BatchReq> reqs;
            int slot_idx = 0;
            bool first_item = true;
            while (ok_b && json_skip_ws(line, i) && line[i] != ']') {
                if (!first_item) {
                    if (line[i] != ',') { ok_b = false; break; }
                    ++i;
                    if (!json_skip_ws(line, i) || line[i] == ']') { ok_b = false; break; }
                }
                first_item = false;
                if (line[i] != '{') { ok_b = false; break; }
                ++i;
                BatchReq br;
                br.slot = slot_idx++;
                br.max_tokens = max_tokens;
                br.reuse_prefix = false;
                bool first_f = true;
                while (ok_b && json_skip_ws(line, i) && line[i] != '}') {
                    if (!first_f) {
                        if (line[i] != ',') { ok_b = false; break; }
                        ++i;
                        if (!json_skip_ws(line, i) || line[i] == '}') { ok_b = false; break; }
                    }
                    first_f = false;
                    std::string k;
                    if (!json_parse_string(line, i, k) || !json_skip_ws(line, i) || line[i] != ':') {
                        ok_b = false;
                        break;
                    }
                    ++i;
                    if (!json_skip_ws(line, i)) { ok_b = false; break; }
                    if (k == "ids") {
                        if (line[i] != '[') { ok_b = false; break; }
                        ++i;
                        br.prompt_ids.clear();
                        bool first_id = true;
                        while (ok_b && json_skip_ws(line, i) && line[i] != ']') {
                            if (!first_id) {
                                if (line[i] != ',') { ok_b = false; break; }
                                ++i;
                                if (!json_skip_ws(line, i) || line[i] == ']') { ok_b = false; break; }
                            }
                            first_id = false;
                            const size_t vs = i;
                            if (!json_skip_value(line, i)) { ok_b = false; break; }
                            int idv = 0;
                            const std::string id_tok = line.substr(vs, i - vs);
                            if (!is_strict_json_number(id_tok) ||
                                !parse_strict_int(id_tok, idv) || idv < 0) {
                                ok_b = false;
                                break;
                            }
                            br.prompt_ids.push_back(idv);
                        }
                        if (!ok_b || i >= line.size() || line[i] != ']') { ok_b = false; break; }
                        ++i;
                    } else if (k == "reuse_prefix") {
                        const size_t vs = i;
                        if (!json_skip_value(line, i)) { ok_b = false; break; }
                        const std::string tv = line.substr(vs, i - vs);
                        if (tv == "true") br.reuse_prefix = true;
                        else if (tv == "false") br.reuse_prefix = false;
                        else { ok_b = false; break; }
                    } else if (k == "max_tokens" || k == "temperature" || k == "top_k" ||
                               k == "top_p" || k == "min_p" || k == "penalty_repeat" ||
                               k == "penalty_freq" || k == "penalty_present" ||
                               k == "penalty_last_n" || k == "seed") {
                        const size_t vs = i;
                        if (!json_skip_value(line, i)) { ok_b = false; break; }
                        const std::string tv = line.substr(vs, i - vs);
                        if (!is_strict_json_number(tv)) { ok_b = false; break; }
                        if (k == "seed") {
                            if (!parse_strict_u64(tv, br.opts.seed)) { ok_b = false; break; }
                        } else if (k == "max_tokens") {
                            if (!parse_strict_int(tv, br.max_tokens) || br.max_tokens < 1) {
                                ok_b = false;
                                break;
                            }
                        } else if (k == "top_k") {
                            if (!parse_strict_int(tv, br.opts.top_k)) { ok_b = false; break; }
                        } else if (k == "penalty_last_n") {
                            if (!parse_strict_int(tv, br.opts.penalty_last_n)) { ok_b = false; break; }
                        } else if (k == "temperature") {
                            if (!parse_strict_float(tv, br.opts.temperature)) { ok_b = false; break; }
                        } else if (k == "top_p") {
                            if (!parse_strict_float(tv, br.opts.top_p)) { ok_b = false; break; }
                        } else if (k == "min_p") {
                            if (!parse_strict_float(tv, br.opts.min_p)) { ok_b = false; break; }
                        } else if (k == "penalty_repeat") {
                            if (!parse_strict_float(tv, br.opts.penalty_repeat) ||
                                br.opts.penalty_repeat <= 0.0f) {
                                ok_b = false;
                                break;
                            }
                        } else if (k == "penalty_freq") {
                            if (!parse_strict_float(tv, br.opts.penalty_freq)) { ok_b = false; break; }
                        } else if (k == "penalty_present") {
                            if (!parse_strict_float(tv, br.opts.penalty_present)) { ok_b = false; break; }
                        }
                    } else {
                        if (!json_skip_value(line, i)) { ok_b = false; break; }
                    }
                }
                if (!ok_b || i >= line.size() || line[i] != '}' || br.prompt_ids.empty()) {
                    ok_b = false;
                    break;
                }
                ++i;
                reqs.push_back(std::move(br));
            }
            if (!ok_b || reqs.empty() || !json_skip_ws(line, i) || line[i] != ']') {
                std::cout << "{\"error\":\"invalid batch items\"}" << std::endl;
                continue;
            }
            ++i;
            while (ok_b && json_skip_ws(line, i) && line[i] != '}') {
                if (line[i] != ',') { ok_b = false; break; }
                ++i;
                std::string k;
                if (!json_skip_ws(line, i) || line[i] == '}' ||
                    !json_parse_string(line, i, k) || !json_skip_ws(line, i) || line[i] != ':') {
                    ok_b = false;
                    break;
                }
                ++i;
                if (!json_skip_value(line, i)) { ok_b = false; break; }
            }
            if (!ok_b || i >= line.size() || line[i] != '}') {
                std::cout << "{\"error\":\"invalid batch\"}" << std::endl;
                continue;
            }
            ++i;
            if (json_skip_ws(line, i)) {
                std::cout << "{\"error\":\"invalid batch\"}" << std::endl;
                continue;
            }
            try {
                const auto tb0 = std::chrono::steady_clock::now();
                auto bres = engine.generate_batch(reqs);
                const double outer_wall_s = std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - tb0).count();
                const bool is_seq = (engine.max_batch() <= 1 || reqs.size() < 2);
                long long total_gen = 0;
                double wall_s = 0.0, dec_s = 0.0, pp_s = 0.0;
                for (const auto& br : bres) {
                    total_gen += br.stats.generated_tokens;
                    wall_s = std::max(wall_s, br.stats.wall_s);
                    if (is_seq) {
                        dec_s += br.stats.decode_s;
                        pp_s += br.stats.pp_s;
                    } else {
                        dec_s = std::max(dec_s, br.stats.decode_s);
                        pp_s = std::max(pp_s, br.stats.pp_s);
                    }
                }
                if (is_seq) wall_s = outer_wall_s;
                const double agg_tok_s = (dec_s > 0.0) ? (total_gen / dec_s) : 0.0;
                std::cout << "{\"batch_results\":[";
                for (size_t idx = 0; idx < bres.size(); ++idx) {
                    if (idx) std::cout << ",";
                    std::cout << "{\"slot\":" << bres[idx].slot << ",\"ids\":[";
                    for (size_t j = 0; j < bres[idx].ids.size(); ++j) {
                        if (j) std::cout << ",";
                        std::cout << bres[idx].ids[j];
                    }
                    std::cout << "],\"tok_s\":" << bres[idx].stats.tok_s
                              << ",\"rounds\":" << bres[idx].stats.rounds << "}";
                }
                std::cout << "],\"total_gen\":" << total_gen
                          << ",\"pp_s\":" << pp_s
                          << ",\"decode_s\":" << dec_s
                          << ",\"wall_s\":" << wall_s
                          << ",\"agg_tok_s\":" << agg_tok_s << "}" << std::endl;
            } catch (const CudaError&) {
                throw;
            } catch (const std::exception& e) {
                std::cout << "{\"error\":" << json_str(e.what()) << "}" << std::endl;
            }
            continue;
        }

        std::vector<int32_t> ids;
        if (!parse_int_array(line, "ids", ids)) {
            std::cout << "{\"error\":\"invalid ids\"}" << std::endl;
            continue;
        }
        int lim = max_tokens;
        SampleOptions opts;
        std::string raw_tok;
        bool bad_json = false;
        auto read_opt_int = [&](const char* k, int& dst, bool require_pos) -> bool {
            const bool has = get_json_num_token(line, k, raw_tok, bad_json);
            if (bad_json) return false;
            if (!has) return true;
            int iv = 0;
            if (!parse_strict_int(raw_tok, iv) || (require_pos && iv < 1)) return false;
            dst = iv;
            return true;
        };
        auto read_opt_float = [&](const char* k, float& dst, bool require_pos) -> bool {
            const bool has = get_json_num_token(line, k, raw_tok, bad_json);
            if (bad_json) return false;
            if (!has) return true;
            float fv = 0.0f;
            if (!parse_strict_float(raw_tok, fv) || (require_pos && fv <= 0.0f)) return false;
            dst = fv;
            return true;
        };
        if (!read_opt_int("max_tokens", lim, true)) {
            std::cout << "{\"error\":\"invalid max_tokens\"}" << std::endl;
            continue;
        }
        if (!read_opt_float("temperature", opts.temperature, false)) {
            std::cout << "{\"error\":\"invalid temperature\"}" << std::endl;
            continue;
        }
        if (!read_opt_int("top_k", opts.top_k, false)) {
            std::cout << "{\"error\":\"invalid top_k\"}" << std::endl;
            continue;
        }
        if (!read_opt_float("top_p", opts.top_p, false)) {
            std::cout << "{\"error\":\"invalid top_p\"}" << std::endl;
            continue;
        }
        if (!read_opt_float("min_p", opts.min_p, false)) {
            std::cout << "{\"error\":\"invalid min_p\"}" << std::endl;
            continue;
        }
        if (!read_opt_float("penalty_repeat", opts.penalty_repeat, true)) {
            std::cout << "{\"error\":\"invalid penalty_repeat\"}" << std::endl;
            continue;
        }
        if (!read_opt_float("penalty_freq", opts.penalty_freq, false)) {
            std::cout << "{\"error\":\"invalid penalty_freq\"}" << std::endl;
            continue;
        }
        if (!read_opt_float("penalty_present", opts.penalty_present, false)) {
            std::cout << "{\"error\":\"invalid penalty_present\"}" << std::endl;
            continue;
        }
        if (!read_opt_int("penalty_last_n", opts.penalty_last_n, false)) {
            std::cout << "{\"error\":\"invalid penalty_last_n\"}" << std::endl;
            continue;
        }
        {
            const bool has_seed = get_json_num_token(line, "seed", raw_tok, bad_json);
            if (bad_json || (has_seed && !parse_strict_u64(raw_tok, opts.seed))) {
                std::cout << "{\"error\":\"invalid seed\"}" << std::endl;
                continue;
            }
        }
        const bool stream = get_json_bool(line, "stream", false);
        const bool feedback = get_json_bool(line, "feedback", false);
        const bool reuse = get_json_bool(line, "reuse", true);

        try {
            RunStats stats;
            bool json_cancelled = false;
            auto gen = engine.generate(ids, lim, opts, reuse, stats,
                [&](const std::vector<int32_t>& delta) -> bool {
                    if (json_cancelled) return false;
                    if (!stream) return true;
                    std::cout << "{\"delta\":[";
                    for (size_t idx = 0; idx < delta.size(); ++idx) {
                        if (idx) std::cout << ",";
                        std::cout << delta[idx];
                    }
                    std::cout << "]}" << std::endl;
                    if (feedback) {
                        std::string fb;
                        if (!std::getline(std::cin, fb) || fb == "stop") {
                            json_cancelled = true;
                            return false;
                        }
                    }
                    return true;
                });

            std::cout << "{\"ids\":[";
            for (size_t idx = 0; idx < gen.size(); ++idx) {
                if (idx) std::cout << ",";
                std::cout << gen[idx];
            }
            std::cout << "],\"n\":" << stats.prompt_tokens
                      << ",\"cached_tokens\":" << stats.cached_tokens
                      << ",\"setup_s\":" << stats.setup_s
                      << ",\"pp_s\":" << stats.pp_s
                      << ",\"seconds\":" << stats.decode_s
                      << ",\"rounds\":" << stats.rounds
                      << ",\"ms\":" << (stats.rounds > 0 ? stats.decode_s * 1000.0 / stats.rounds : 0.0)
                      << ",\"tok_s\":" << stats.tok_s
                      << ",\"wall_s\":" << stats.wall_s << "}" << std::endl;
        } catch (const CudaError&) {
            throw;
        } catch (const std::exception& e) {
            std::cout << "{\"error\":" << json_str(e.what()) << "}" << std::endl;
        }
    }
    return 0;
}

} // namespace

namespace strata::glimmer {

int run_cli(int argc, char** argv) {
    try {
        // Read process environment once through GlimmerRuntimeFlags.
        const GlimmerRuntimeFlags runtime_flags = GlimmerRuntimeFlags::from_process_env();

        std::string model_path;
        std::string draft_path;
        std::string gpu_list_arg;
        int gpus = 1;
        int capacity = 4096;
        int max_tokens = 128;
        bool serve_line_proto = prescan_serve_flag(argc, argv);
        bool serve_stdio = false;
        std::vector<std::string> unknown_args;
        std::string kv_arg = "fp16";
        bool elastic = false;
        int kv_init_tokens = 4096;
        std::string mmproj_path;
        bool mmproj_keep_ram = true;
        int image_cache_mib = 512;
        std::string image_cache_dir;
        int image_cache_disk_mib = 2048;
        int image_cache_disk_days = 30;
        HipOptions hip;
        int split_layer = 0;
        int max_batch = 1;
        std::vector<int32_t> cli_ids;
        SampleOptions cli_opts;

        auto require_arg = [&](int& idx, const std::string& flag, std::string& out) -> bool {
            if (idx + 1 >= argc) {
                std::cerr << "Missing value for " << flag << "\n";
                return false;
            }
            out = argv[++idx];
            return true;
        };
        auto require_int = [&](int& idx, const std::string& flag, int min_val, int& dst) -> bool {
            std::string val;
            if (!require_arg(idx, flag, val)) return false;
            int iv = 0;
            if (!parse_strict_int(val, iv) || iv < min_val) {
                std::cerr << "Invalid " << flag << " value: " << val << "\n";
                return false;
            }
            dst = iv;
            return true;
        };
        auto require_bool = [&](int& idx, const std::string& flag, bool& dst) -> bool {
            std::string val;
            if (!require_arg(idx, flag, val)) return false;
            if (!parse_strict_bool(val, dst)) {
                std::cerr << "Invalid " << flag << " value: " << val
                          << " (expected 1|on|true or 0|off|false)\n";
                return false;
            }
            return true;
        };

        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--") {
                break;
            } else if (a == "--export-tokenizer") {
                if (i + 2 >= argc) {
                    std::cerr << "Missing arguments for --export-tokenizer MODEL.gguf DIR\n";
                    return 2;
                }
                return export_tokenizer(argv[i + 1], argv[i + 2]);
            } else if (a == "--glimmer") {
            } else if (a == "--model" || a == "--native") {
                if (!require_arg(i, a, model_path)) return 2;
            } else if (a.rfind("--model=", 0) == 0) {
                model_path = a.substr(8);
            } else if (a.rfind("--native=", 0) == 0) {
                model_path = a.substr(9);
            } else if (a == "--draft") {
                if (!require_arg(i, a, draft_path)) return 2;
            }
#ifdef STRATA_USE_HIP
            else if (a == "--tier-hot") {
                if (!require_int(i, a, -1, hip.hot_layers)) return 2;
            } else if (a == "--tier-slots") {
                if (!require_int(i, a, 1, hip.slots)) return 2;
            } else if (a == "--chunk") {
                if (!require_int(i, a, 1, hip.chunk)) return 2;
            } else if (a == "--draft-tokens") {
                if (!require_int(i, a, 1, hip.draft_tokens)) return 2;
            }
#endif
            else if (a == "--gpus") {
                if (!require_int(i, a, 1, gpus)) return 2;
            } else if (a == "--gpu") {
                std::string gl;
                if (!require_arg(i, a, gl)) return 2;
                if (!parse_gpu_list(gl, gpus, gpu_list_arg)) {
                    std::cerr << "Invalid --gpu list: " << gl
                              << " (expected unique comma-separated device indices)\n";
                    return 2;
                }
            } else if (a.rfind("--gpu=", 0) == 0) {
                const std::string gl = a.substr(6);
                if (!parse_gpu_list(gl, gpus, gpu_list_arg)) {
                    std::cerr << "Invalid --gpu list: " << gl
                              << " (expected unique comma-separated device indices)\n";
                    return 2;
                }
            } else if (a == "--capacity" || a == "--max-context") {
                if (!require_int(i, a, 1, capacity)) return 2;
            } else if (a == "--max-tokens") {
                if (!require_int(i, a, 0, max_tokens)) return 2;
            } else if (a == "--kv") {
                if (!require_arg(i, a, kv_arg)) return 2;
            } else if (a.rfind("--kv=", 0) == 0) {
                kv_arg = a.substr(5);
            } else if (a == "--elastic") {
                if (!require_bool(i, a, elastic)) return 2;
            } else if (a == "--kv-init") {
                if (!require_int(i, a, 1, kv_init_tokens)) return 2;
            } else if (a == "--mmproj") {
                if (!require_arg(i, a, mmproj_path)) return 2;
            } else if (a == "--mmproj-ram") {
                if (!require_bool(i, a, mmproj_keep_ram)) return 2;
            } else if (a == "--image-cache-mib") {
                if (!require_int(i, a, 0, image_cache_mib)) return 2;
            } else if (a == "--image-cache-dir") {
                if (!require_arg(i, a, image_cache_dir)) return 2;
            } else if (a == "--image-cache-disk-mib") {
                if (!require_int(i, a, 0, image_cache_disk_mib)) return 2;
            } else if (a == "--image-cache-disk-days") {
                if (!require_int(i, a, 0, image_cache_disk_days)) return 2;
            } else if (a == "--split-layer") {
                if (!require_int(i, a, 0, split_layer)) return 2;
            } else if (a == "--batch") {
                std::string val;
                if (!require_arg(i, a, val)) return 2;
                if (!parse_strict_int(val, max_batch)) {
                    std::cerr << "Invalid --batch value: " << val << "\n";
                    return 2;
                }
            } else if (a == "--temp") {
                std::string val;
                if (!require_arg(i, a, val)) return 2;
                if (!parse_strict_float(val, cli_opts.temperature)) {
                    std::cerr << "Invalid --temp value: " << val << "\n";
                    return 2;
                }
            } else if (a == "--serve") {
                serve_line_proto = true;
            } else if (a == "--serve-stdio") {
                serve_stdio = true;
            } else if (a == "--ids") {
                std::string csv;
                if (!require_arg(i, a, csv)) return 2;
                std::string csv_err;
                if (!parse_strict_csv_ids(csv, cli_ids, csv_err)) {
                    std::cerr << "Invalid --ids value: " << csv_err << "\n";
                    return 2;
                }
            } else if (a == "--help" || a == "-h") {
                print_usage();
                return 0;
            } else {
                if (serve_line_proto) {
                    unknown_args.push_back(a);
                } else {
                    std::cerr << "Unknown argument: " << a << "\n";
                    print_usage();
                    return 2;
                }
            }
        }
        for (const auto& ua : unknown_args) {
            std::fprintf(stderr, "[glimmer] ignoring unknown argument in --serve mode: %s\n",
                         ua.c_str());
        }

        if (model_path.empty()) {
            print_usage();
            return 2;
        }

        KvMode kv_mode = KvMode::Fp16;
        if (kv_arg == "q8_0" || kv_arg == "q8" || kv_arg == "Q8_0" || kv_arg == "Q8") {
            kv_mode = KvMode::Q8_0;
        } else if (kv_arg == "q5_0" || kv_arg == "q5" || kv_arg == "Q5_0" || kv_arg == "Q5") {
            kv_mode = KvMode::Q5_0;
        } else if (kv_arg == "q4_0" || kv_arg == "q4" || kv_arg == "Q4_0" || kv_arg == "Q4") {
            kv_mode = KvMode::Q4_0;
        } else if (kv_arg != "fp16" && kv_arg != "f16" && kv_arg != "FP16" && kv_arg != "F16") {
            std::cerr << "Unknown --kv value: " << kv_arg
                      << " (expected fp16, f16, q8_0, q8, q5_0, q5, q4_0, or q4)\n";
            return 2;
        }

        GlimmerLaunchConfig launch_cfg;
        launch_cfg.target_gguf = model_path;
        launch_cfg.draft_gguf = draft_path;
        launch_cfg.gpus = gpus;
        launch_cfg.max_context = capacity;
        launch_cfg.kv_mode = kv_mode;
        launch_cfg.elastic = elastic;
        launch_cfg.kv_init_tokens = kv_init_tokens;
        launch_cfg.mmproj_path = mmproj_path;
        launch_cfg.mmproj_keep_ram = mmproj_keep_ram;
        launch_cfg.image_cache_mib = image_cache_mib;
        launch_cfg.image_cache_dir = image_cache_dir;
        launch_cfg.image_cache_disk_mib = image_cache_disk_mib;
        launch_cfg.image_cache_disk_days = image_cache_disk_days;
        launch_cfg.split_layer = split_layer;
        launch_cfg.max_batch = max_batch;
        launch_cfg.hip = hip;

        const PlanCheck launch_chk = validate_launch_config(launch_cfg);
        if (!launch_chk) {
            std::cerr << launch_chk.reason << " (got --batch " << max_batch
                      << ", --kv " << kv_arg << ", --elastic " << (elastic ? 1 : 0) << ")\n";
            return 2;
        }
#ifdef STRATA_USE_HIP
        const PlanCheck hip_chk = validate_hip_options(launch_cfg.hip, launch_cfg.max_context);
        if (!hip_chk) {
            std::cerr << hip_chk.reason << "\n";
            return 2;
        }
#endif
        if (runtime_flags.ncxv_threads_invalid) {
            std::cerr << "NCXV_THREADS must be a positive integer\n";
            return 2;
        }
        if (runtime_flags.muse_prefill_duty_invalid) {
            std::cerr << "MUSE_PREFILL_DUTY must be 1..100\n";
            return 2;
        }

        if (!gpu_list_arg.empty()) {
#if defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906)
            constexpr const char* kVisVar = "HIP_VISIBLE_DEVICES";
            const std::string& prev_vis = runtime_flags.hip_visible_devices;
#else
            constexpr const char* kVisVar = "CUDA_VISIBLE_DEVICES";
            const std::string& prev_vis = runtime_flags.cuda_visible_devices;
#endif
            if (!prev_vis.empty() && gpu_list_arg != prev_vis) {
                std::fprintf(stderr, "[glimmer] %s already set to '%s'; applying --gpu=%s\n",
                             kVisVar, prev_vis.c_str(), gpu_list_arg.c_str());
            }
#ifdef _WIN32
            _putenv_s("CUDA_DEVICE_ORDER", "PCI_BUS_ID");
            _putenv_s(kVisVar, gpu_list_arg.c_str());
#else
            setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID", 1);
            setenv(kVisVar, gpu_list_arg.c_str(), 1);
#endif
        }

        // Construct via GlimmerLaunchConfig so the backend probes real DeviceProfiles
        // and calls GlimmerExecutionBuilder::build() with full hardware geometry.
        GlimmerEngine engine(launch_cfg);
        for (int d = 0; d < gpus; ++d) {
            std::fprintf(stderr, "rank %d device bytes %zu (%.2f GiB)\n",
                         d, engine.device_bytes(d),
                         engine.device_bytes(d) / (1024.0 * 1024.0 * 1024.0));
        }

        if (serve_line_proto) {
            return run_serve_line_proto(engine, capacity, runtime_flags.read_windows);
        }
        if (serve_stdio) {
            return run_serve_stdio(engine, capacity, max_batch, max_tokens);
        }

        if (cli_ids.empty()) cli_ids = {engine.config().bos_id};
        RunStats stats;
        auto gen = engine.generate(cli_ids, max_tokens, cli_opts, false, stats);
        std::printf("prompt=%d generated=%d pp_s=%.4f decode_s=%.4f tok_s=%.2f wall_s=%.4f\nids:",
                    stats.prompt_tokens, stats.generated_tokens, stats.pp_s, stats.decode_s,
                    stats.tok_s, stats.wall_s);
        for (int32_t id : gen) std::printf(" %d", id);
        std::printf("\n");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL " << e.what() << "\n";
        return 1;
    }
}

} // namespace strata::glimmer
