// Host-only prefix matching and bounded rewind for the Muse serve loop.
// Delegates to the shared pure-host glimmer_kv_ledger.hpp primitives.
#pragma once

#include "../glimmer_kv_ledger.hpp"

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace strata::museglimmer::prefix {

inline size_t common(const std::vector<int32_t>& cached, const std::vector<int32_t>& ids,
                     const std::vector<float>& previous, const std::vector<float>& rows, size_t width) {
    return strata::glimmer::kv::common_prefix_multimodal(cached, ids, previous, rows, width);
}

inline size_t skipped(const std::vector<int32_t>& ids, size_t reuse, size_t width) {
    return strata::glimmer::kv::skipped_embeddings(ids, reuse, width);
}

inline bool available(size_t pos, int oldest, int64_t window) {
    return strata::glimmer::kv::swa_pos_available(static_cast<int64_t>(pos), oldest, window);
}

// Thin compatibility facade over strata::glimmer::kv::PrefixCheckpoints.
class Checkpoints {
    strata::glimmer::kv::PrefixCheckpoints inner_;

public:
    // transfer(bytes, save) copies the same fixed layout in either direction.
    template<class Transfer>
    void capture(size_t pos, int oldest, int ring, int chunk, bool prompt_end,
                 size_t bytes, Transfer transfer) {
        (void) inner_.capture(pos, oldest, ring, chunk, prompt_end, bytes, 0, 0, std::move(transfer));
    }

    template<class Transfer>
    size_t rewind(size_t match, int& oldest, int64_t window, Transfer transfer) {
        int64_t oldest64 = oldest;
        const size_t resume = inner_.restore(match, oldest64, window, nullptr, nullptr, std::move(transfer));
        oldest = static_cast<int>(oldest64);
        return resume;
    }

    // Never resurrect a snapshot from a different branch of the conversation.
    void truncate(size_t reuse) {
        inner_.truncate(reuse);
    }
};

}  // namespace strata::museglimmer::prefix
