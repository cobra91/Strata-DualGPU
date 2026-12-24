// Standalone smoke test for Hy4.1-flash support in Strata (own_rows 14 quant formats + Engram FP8/IQ4_NL).
#include "strata/hy4flash_gguf/cpu/own_rows.hpp"
#include "strata/hy4flash_gguf/fp8.hpp"
#include "cpu_split_fit.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

int main() {
    namespace rows = strata::hy4_flash::cpu::own_rows;
    int fails = 0;
    auto check = [&](bool ok, const char* msg) {
        if (!ok) {
            std::fprintf(stderr, "FAIL: %s\n", msg);
            ++fails;
        }
    };

    struct Case { int type; int elems; std::size_t bytes; const char* name; };
    const Case cases[] = {
        {rows::kTypeQ8_0,    32,  34,  "Q8_0"},
        {rows::kTypeQ2_K,    256, 84,  "Q2_K"},
        {rows::kTypeQ3_K,    256, 110, "Q3_K"},
        {rows::kTypeQ4_K,    256, 144, "Q4_K"},
        {rows::kTypeQ5_K,    256, 176, "Q5_K"},
        {rows::kTypeQ6_K,    256, 210, "Q6_K"},
        {rows::kTypeIQ2_XXS, 256, 66,  "IQ2_XXS"},
        {rows::kTypeIQ2_XS,  256, 74,  "IQ2_XS"},
        {rows::kTypeIQ2_S,   256, 82,  "IQ2_S"},
        {rows::kTypeIQ3_XXS, 256, 98,  "IQ3_XXS"},
        {rows::kTypeIQ3_S,   256, 110, "IQ3_S"},
        {rows::kTypeIQ4_XS,  256, 136, "IQ4_XS"},
        {rows::kTypeMXFP4,   32,  17,  "MXFP4"},
        {rows::kTypeNVFP4,   64,  36,  "NVFP4"},
    };
    for (const auto& c : cases) {
        check(rows::type_supported(c.type), c.name);
        check(rows::block_elems(c.type) == c.elems, c.name);
        check(rows::block_bytes(c.type) == c.bytes, c.name);
        check(rows::row_bytes(c.type, 1536) == (std::size_t(1536) / c.elems) * c.bytes, c.name);
        check(rows::best().for_type(c.type) != nullptr, c.name);
    }

    // Engram IQ4_NL (type 20): 32 values / 18 bytes, not a row-dot expert type (must not silently fall back to Q8_0).
    check(!rows::type_supported(rows::kTypeIQ4_NL), "IQ4_NL not row-supported");
    check(rows::best().for_type(rows::kTypeIQ4_NL) == nullptr, "IQ4_NL for_type returns nullptr");
    check(rows::best().for_type(1) == nullptr, "F16 for_type returns nullptr");
    check(rows::block_elems(rows::kTypeIQ4_NL) == 32, "IQ4_NL elems");
    check(rows::block_bytes(rows::kTypeIQ4_NL) == 18, "IQ4_NL bytes");

    // Verify dequant_iq4_nl_row: scale = 1.0 (fp16 0x3C00), nibble 0 -> -127, nibble 15 -> +113.
    {
        std::uint8_t blk[18] = {};
        blk[0] = 0x00;
        blk[1] = 0x3C;
        blk[2] = 0xF0;  // lo=0 (-127), hi=15 (+113)
        float out[32] = {};
        strata::hy4_flash::dequant_iq4_nl_row(blk, 32, out);
        check(out[0] == -127.0f, "IQ4_NL lo=0 -> -127");
        check(out[16] == 113.0f, "IQ4_NL hi=15 -> +113");
    }

    // Verify dequant_f8_e4m3_row (AngelSlim Engram FP8 without scale): 0x38 -> 1.0, 0xB8 -> -1.0.
    {
        const std::uint8_t src[4] = {0x00, 0x38, 0xB8, 0x7F};
        float out[4] = {};
        strata::hy4_flash::dequant_f8_e4m3_row(src, 4, out);
        check(out[0] == 0.0f, "FP8 0x00 -> 0.0");
        check(out[1] == 1.0f, "FP8 0x38 -> 1.0");
        check(out[2] == -1.0f, "FP8 0xB8 -> -1.0");
        check(std::isnan(out[3]), "FP8 0x7F -> NaN");
    }

    // Verify CpuSplitFit link_beats_cpu self-calibration guard (STRATA_HY4_FLASH_CPU_PCIE_GUARD).
    {
        auto seed_model = [](double a, double c, double g0, double g) {
            strata::hy4_flash::PcieModel m;
            m.on = true;
            for (int i = 0; i < 32; ++i) {
                const int n_c = 1 + (i % 4);
                const int n_p = 1 + ((i / 2) % 4);
                m.sample(n_c, n_p, a + c * n_c, g0 + g * n_p);
            }
            return m;
        };
        // 1. Default OFF: slow scalar CPU (c=0.1828) vs fast PCIe 5.0 x8 (g=0.1179) does not trip guard.
        {
            auto m = seed_model(0.02, 0.1828, 0.01, 0.1179);
            strata::hy4_flash::CpuSplitFit fit;
            fit.configure_auto("bounded");
            fit.pcie_guard = false;
            fit.solve(m);
            check(!fit.link_beats_cpu && fit.pcie_guard_trips == 0, "pcie_guard OFF leaves link_beats_cpu false");
        }
        // 2. Guard ON: slow scalar CPU (c=0.1828) vs fast PCIe 5.0 x8 (g=0.1179, ratio 1.55) -> shifts narrow misses to DMA,
        //    while wide batch (nmiss=16) still uses hybrid CPU+PCIe and probe suppresses 2/4-expert probes.
        {
            auto m = seed_model(0.02, 0.1828, 0.01, 0.1179);
            strata::hy4_flash::CpuSplitFit fit;
            fit.configure_auto("bounded");
            fit.pcie_guard = true;
            fit.solve(m);
            check(fit.link_beats_cpu && fit.pcie_guard_trips == 1, "pcie_guard ON triggers on slow scalar IQ2_M vs PCIe 5.0");
            check(m.pick(4, 2) == 4, "pcie_guard ON routes narrow nmiss=4 to 100% PCIe DMA");
            check(m.pick(8, 4) == 8, "pcie_guard ON routes narrow nmiss=8 to 100% PCIe DMA");
            check(m.pick(16, 8) < 16, "pcie_guard ON keeps CPU active on wide batch nmiss=16");
            strata::hy4_flash::CpuSplitProbe probe;
            probe.enabled = true;
            probe.pcie_guard = true;
            bool probed = false;
            for (int i = 0; i < 64; ++i) probed |= (probe.choose(0, 4, m) != 0);
            check(!probed, "pcie_guard ON suppresses CpuSplitProbe while link_beats_cpu");
        }
        // 3. Guard ON: fast AVX-512 VNNI CPU (c=0.04) vs fast PCIe 5.0 x8 (g=0.1179, ratio 0.34) -> stays full hybrid!
        {
            auto m = seed_model(0.01, 0.040, 0.01, 0.1179);
            strata::hy4_flash::CpuSplitFit fit;
            fit.configure_auto("bounded");
            fit.pcie_guard = true;
            fit.solve(m);
            check(!fit.link_beats_cpu && fit.pcie_guard_trips == 0, "pcie_guard ON keeps fast VNNI CPU hybrid");
            check(m.pick(4, 2) < 4, "fast VNNI CPU receives work alongside PCIe DMA");
        }
        // 4. Guard ON: mid-PCIe 12.7 GB/s (g=0.25) + competitive CPU 10.3 GB/s (c=0.308, ratio 1.23 < 1.50) -> stays hybrid (#11104).
        {
            auto m = seed_model(0.02, 0.308, 0.02, 0.250);
            strata::hy4_flash::CpuSplitFit fit;
            fit.configure_auto("bounded");
            fit.pcie_guard = true;
            fit.solve(m);
            check(!fit.link_beats_cpu, "mid-PCIe competitive CPU (ratio 1.23 < 1.50) stays hybrid");
        }
        // 5. Guard ON: mid-PCIe (g=0.25) + genuinely slow CPU (c=0.60, ratio 2.40 >= 1.50) -> shifts narrow misses to DMA (#10761).
        {
            auto m = seed_model(0.02, 0.600, 0.02, 0.250);
            strata::hy4_flash::CpuSplitFit fit;
            fit.configure_auto("bounded");
            fit.pcie_guard = true;
            fit.solve(m);
            check(fit.link_beats_cpu && m.pick(4, 2) == 4, "mid-PCIe slow CPU (ratio 2.40 >= 1.50) shifts to DMA");
        }
        // 6. Guard ON: slow PCIe (< 10 GB/s, g=0.60) never disables CPU.
        {
            auto m = seed_model(0.02, 1.000, 0.02, 0.600);
            strata::hy4_flash::CpuSplitFit fit;
            fit.configure_auto("bounded");
            fit.pcie_guard = true;
            fit.solve(m);
            check(!fit.link_beats_cpu, "slow PCIe (g=0.60 > 0.50) never disables CPU");
        }
    }

    if (fails == 0) {
        std::printf("hy41_unit_test: PASS (14 quant formats + IQ4_NL + F8_E4M3 + pcie_guard)\n");
        return 0;
    }
    std::printf("hy41_unit_test: FAIL (%d error(s))\n", fails);
    return 1;
}
