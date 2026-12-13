# Lab branch: #9141 + #8859 + #8806 — Qwen4-35B-A3B on a 16 GB card

A test branch for people who want to reproduce the numbers on `origin/main` (`7db50583b`). It is three pieces of work stacked cleanly on `main`, nothing else:

| commit / PR | what | author |
|---|---|---|
| [#9141](https://github.com/Niko1221/Strata/pull/9141) | Consolidated CUDA Tier-1 (`0-ULP`) / Tier-2 stack (`#8860` + `#9040` + `#9092` + `#9069` + `#9160` + `#9073` + fixes) | zacharyblasczyk (+ contributors) |
| [#8859](https://github.com/Niko1221/Strata/pull/8859) | `STRATA_PCIE_FAST_LINK=1` (PCIe share fixed at 1.0 on a fast x16 link) | cobra91 |
| [#8806](https://github.com/Niko1221/Strata/pull/8806) | `--draft-tap block-input` selected by itself for Qwen4 DFlash 2 packs | cobra91 |

Nothing here is merged. Every switch in #8860 is opt-in: with nothing set, the engine runs as `main` does.

## Build

```
cmake -S engine -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON ^
      -DCMAKE_CUDA_ARCHITECTURES="89-real;120a-real" -DSTRATA_GEOMETRY=q4_lite -DSTRATA_BUILD_TESTS=ON
cmake --build build -j --target strata
```

`120a-real` is what the Tier 2 prefill kernels need on Blackwell; use your own architecture otherwise (`86-real`, `89-real`, ...). On Windows, build from a "x64 Native Tools" prompt.

## Run

```
strata.exe --serve --pack <model>/pack-trunk40 --native <model>/trunk40.gguf --ple-gguf <ngram table> --ple-io ram
  --kv q4_0 --kv-grow --max-context 16720 --expert-profile <profile> --expert-cache auto
  --draft dflash2 --draft-model <qwen4-dflash2-q4_0.pack> --mtp-draft-vocab <draft_vocab_en.bin>
  --spec 8 --draft-cap 8 --draft-conf 0.35 --prefill auto --prompt-cache 0 --vram-reserve-mib 256 --deterministic
```

No `--draft-tap` and no `--pcie-frac` on this line: #8806 and #8859 supply them.

Environment, on top of a clean one (no other `STRATA_*` variable set):

- **settings for a 16 GB card that drives no display:** `STRATA_NV8211=1 STRATA_PCIE_FAST_LINK=1 STRATA_DF_PDL=1 STRATA_WDDM_VRAM_FLOOR=0 STRATA_NATIVE_DENSE_ARENA=1 STRATA_CUDA_STACK_BYTES=256` (`STRATA_ADAPT_FETCH` left at its default on `sm_120`)
- **Tier 1 (0-ULP):** add
  `STRATA_SM120_PERF=1 STRATA_QSA_ROWS=1 STRATA_GR_DOWN_NOSPILL=1 STRATA_GDN_W64_PIPE=12 STRATA_GDN_PIPE_T8=1 STRATA_HC_Q8_UP_FAST=1 STRATA_HC_SOA128=1 STRATA_IQ3_SH9=1 STRATA_ROUTER_FUSED=1 STRATA_DF2_OVERLAP_CTX=1 STRATA_DF2_KV_FUSE=1 STRATA_DF2_SM120_GEMM=1 STRATA_DF2_ATTN_SPLIT=1 STRATA_PLE_COMPACT=1 STRATA_PLE_COPY_STREAM=1 STRATA_KV_STREAM_FAST=1 STRATA_MTP_2TIER_VOCAB=1 STRATA_MTP_DUAL_STREAM=1 STRATA_SUFFIX_V3=1`
- **Tier 2 (fast prefill, not 0-ULP):** Tier 1 plus
  `STRATA_PF_R16=1 STRATA_PF_DM16=1 STRATA_PF_FUSE_INJECT=1 STRATA_PF_MXFP8=1 STRATA_PF_MXFP8_MIN_N=512 STRATA_PF_MXFP8_HCDOWN=1 STRATA_PF_SG_DOT=1 STRATA_PF_MXFP8_MOE=1 STRATA_PF_MXFP8_IQD=1 STRATA_PF_OWN_CHUNK=1 STRATA_PROMPT_ATTN_P2=3 STRATA_GDN_TC_NP=1 STRATA_SELECT_F16=1 STRATA_QSA_CLUSTER=0 STRATA_DENSE_I8_TC_MIN_T=5 STRATA_DENSE_I8_TC_Q8_ONLY=1 STRATA_KV_HOST_LAZY=1`
  (`STRATA_HC_Q8_Q4` left out: the GSQ-RCO packs keep their hyper-connections in BF16)
- **RTX 4060 Ti (Ada):** replace `STRATA_SM120_PERF=1` by `STRATA_SM89_PERF=1 STRATA_GDN_TC_ANY_SMS=1 STRATA_ADAPT_FETCH=0`, drop `STRATA_DF2_SM120_GEMM=1` and `STRATA_NV8211=1`, and run Tier 1 only (`#9073` is active automatically on `sm_89`). `STRATA_PCIE_FAST_LINK` does nothing on a slow link.

On a card with a display, keep the default VRAM reserve (drop `--vram-reserve-mib 256` and `STRATA_WDDM_VRAM_FLOOR=0`).

## Exact commands of the RTX 5080 table

The engine is started once per run with this line (no `STRATA_*` variable except those of the arm, `CUDA_VISIBLE_DEVICES=0`):

```
strata.exe --serve --pack <IQ3_S>/pack-trunk40 --native <IQ3_S>/trunk40.gguf --ple-gguf <Qwen4-35B-A3B-ngram-Q8_0.gguf> --ple-io ram
  --kv q4_0 --kv-grow --max-context 16720 --expert-profile <expert-profile-40x256.bin> --expert-cache auto
  --draft dflash2 --draft-model <qwen4-dflash2-q4_0.pack> --mtp-draft-vocab <draft_vocab_en.bin>
  --spec 8 --draft-cap 8 --draft-conf 0.35 --prefill auto --prompt-cache 0 --deterministic --vram-reserve-mib 256
```

Requests go through the `--serve` stdin protocol: `GEN <max_new> <sampling keys> <prompt token ids>`, one token per `T` line, `DONE` at the end, `--prompt-cache 0` so nothing is reused. The prompts are the token ids of Basalt's own fixtures (`conv.ids`, `struct.ids`, `prose.ids`, `prefill.ids` from `basalt-v0.7.1-windows-x64/data/bench`), three passes per fixture, median. Arm "Tier 1" = base settings + Tier 1; arm "Tier 2" = base settings + Tier 1 + Tier 2.

Basalt side, same fixtures, same machine:

```
basalt-bench.exe --model <Qwen4-35B-A3B-NVFP4.basalt> -p 4096,16384 -t conv,struct,prose -r 3 --seed 42 -o json
  -- --max-running 1 --max-context 16720 --kv nvfp4 --ple-io ram --drafter dflash2
```

run twice (six passes). `.basalt` is Basalt's own format: this pack was converted from the official BF16 weights and is calibrated NVFP4; Strata cannot read it.

## RTX 4060 Ti and RTX 5080, `strata_bench.py` (the Dec 7 protocol)

The second table of the infographic does not use the Basalt fixtures. It reruns the Dec 7 test (`terminal/tools/strata_bench.py`: 3 chats of 100 tokens, a 6-turn tool session, one 4K and one 16K prompt) with the Dec 7 draft settings, on this branch, in IQ3_S. Model config for the RTX 4060 Ti arm (`strata-ti.json`; for the RTX 5080 take `--gpu 0` and replace the three `STRATA_SM89_*`-style entries as written below the JSON):

```json
{
  "exe": "<build>/strata.exe",
  "arch": "qwen4exp",
  "args": ["--pack", "<IQ3_S>/pack-trunk40", "--native", "<IQ3_S>/trunk40.gguf", "--ple-gguf", "<Qwen4-35B-A3B-PLE-Q8_0.gguf>",
           "--ple-io", "ram", "--kv", "q4_0", "--kv-grow", "--max-context", "262144", "--vram-reserve-mib", "256",
           "--expert-profile", "<expert-profile-40x256.bin>", "--mtp-draft-vocab", "<draft_vocab_fr.bin>",
           "--prefill", "auto", "--spec", "8", "--draft-cap", "8", "--draft-conf", "0.60", "--draft-fallback", "none"],
  "tokenizer": "<IQ3_S>/pack-trunk40/tokenizer",
  "model_name": "Qwen4-35B-A3B",
  "user_args": ["--draft-conf", "0.60", "--spec", "8"],
  "env": {"STRATA_DF_PDL": "1", "STRATA_PCIE_FAST_LINK": "1", "STRATA_SM89_PERF": "1", "STRATA_GDN_TC_ANY_SMS": "1",
          "STRATA_QSA_ROWS": "1", "STRATA_GR_DOWN_NOSPILL": "1", "STRATA_GDN_W64_PIPE": "12", "STRATA_HC_Q8_UP_FAST": "1",
          "STRATA_IQ3_SH9": "1", "STRATA_ROUTER_FUSED": "1", "STRATA_DF2_OVERLAP_CTX": "1", "STRATA_DF2_KV_FUSE": "1",
          "STRATA_DF2_ATTN_SPLIT": "1", "STRATA_PLE_COMPACT": "1", "STRATA_PLE_COPY_STREAM": "1", "STRATA_KV_STREAM_FAST": "1",
          "STRATA_MTP_2TIER_VOCAB": "1", "STRATA_MTP_DUAL_STREAM": "1", "STRATA_SUFFIX_V3": "1"},
  "drafting": "dflash2",
  "dflash2": {"pack": "<qwen4-dflash2-q4_0.pack>", "tap": "block-input"},
  "open_browser": false
}
```

```
py terminal/tools/strata_bench.py --config strata-ti.json --gpu 1 --port 8391 --runs 6 --out <folder>
```

On the RTX 5080: `--gpu 0 --runs 3`, and in `env` replace `STRATA_SM89_PERF=1 STRATA_GDN_TC_ANY_SMS=1` by `STRATA_NV8211=1 STRATA_SM120_PERF=1 STRATA_DF2_SM120_GEMM=1` and add `STRATA_WDDM_VRAM_FLOOR=0` (the card drives no display). No `--deterministic`, no `--prompt-cache 0`: Dec 7 had neither. `user_args` is required: without it the server picks `--draft-conf` by itself.

Dec 7 also set `STRATA_PLE_CUBLAS_BF16 STRATA_ROUTER_CUBLAS_BF16 STRATA_QSA_ATTN_BATCH64 STRATA_GGUF_512_OPT STRATA_GR_Q8_RPW`: the first, second, fourth and fifth are no longer read by the engine, the third only matters with several requests at once. They were set in the measurement and are left out above.

Results (tok/s, medians; the range is over the 6 runs on the RTX 4060 Ti and 3 on the RTX 5080):

| | chat | agent | 4K prefill | 16K prefill |
|---|---:|---:|---:|---:|
| RTX 4060 Ti, Dec 7 settings only | 110.8 (85-238) | 210.0 (101-260) | 1,882 | 2,505 |
| RTX 4060 Ti, + lab settings | 118.8 (92-206) | 151.1 (94-250) | 1,967 | 2,553 |
| RTX 5080, Dec 7 settings only | 217.5 (161-389) | 395.8 (167-530) | 6,217 | 7,354 |
| RTX 5080, + lab settings | 284.5 (249-567) | 321.3 (253-686) | 6,394 | 7,533 |

Prefill rows are stable (ranges within 1-2 %). Chat and agent are not: the range of one configuration is wider than the gap between rows, so no decode change is claimed from this protocol.

The Dec 7 row of that table is the Dec 7 post (PR #8211 `6ce175a49`, IQ2_S, `--vram-reserve-mib 128 --expert-cache 10240 --expert-cache-per-layer`, `--runs 2`); it was not rerun. Its model is no longer on the machine, which is why the post offers a like-for-like IQ2_S run on request.

## Files used

- Model: `GSQ-RCO-IQ3_S` native pack (`pack-trunk40` + `trunk40.gguf`).
- N-gram table: `Qwen4-35B-A3B-ngram-Q8_0.gguf` from `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`.
- Drafter: `RadixArk/Qwen4-35B-A3B-Dflash2`, packed with `python tools/dflash2_pack.py model.safetensors config.json qwen4-dflash2-q4_0.pack --q4_0 --q4_0-selector` (222.7 MB, sha-256 `5998c272...`).
- Draft vocabulary: `terminal/data/draft_vocab_en.bin`.
- Expert profile: `python tools/make_profile.py --no-base --n-expert 256 --n-layer 40 --out expert-profile-40x256.bin`.

## What was measured (2026-12-10, #9141 stack vs Basalt v0.7.2)

One RTX 5080 16 GB (`sm_120`), alone, Windows 11, MSVC 19.51, CUDA 13.4.92, driver 621.24. Same five fixtures as Basalt's `basalt-bench` (`conv`, `struct`, `prose`, a 4,191-token and a 16,676-token prefill), three passes per run, medians. Basalt v0.7.2 (`c696074aa1`): `Qwen4-35B-A3B-NVFP4.basalt`, `--max-running 1 --kv nvfp4 --ple-io ram --drafter dflash2 --max-context 16720`, six passes (2x3).

| | `conv` (T=0.6) | `struct` (T=0.0) | `prose` (T=0.6) | prefill 4K | prefill 16K |
|---|---:|---:|---:|---:|---:|
| Basalt v0.7.1, NVFP4 (Dec 9) | 308.3 | 727.8 | 266.7 | 9,357 | 10,270 |
| Basalt v0.7.2, NVFP4 (Dec 10) | **325.9** | **720.3** | **267.9** | **13,200** | **18,907** |
| this branch (`#9141`), RTX 5080 Tier 1 (0-ULP) | 336.8 | 633.2 | **276.2** | 6,502 | 7,093 |
| this branch (`#9141`), RTX 5080 Tier 2 | **359.0** | **779.3** | **268.1** | 9,223 | 10,045 |
| this branch (`#9141`), RTX 4060 Ti Tier 1 (`sm_89`) | **152.9** | **261.2** | **117.0** | **2,022** | **2,359** |

tok/s (`n=3` medians). Read before quoting:

- **Tier 1 is bit-exact** with the same build and nothing set (256/256 greedy tokens). **Tier 2 is not:** its prefill switches change the first generated token, so it writes a different continuation. Decode differences between the two tiers are continuation effects.
- **`conv` and `prose` are sampled.** Each engine writes its own text; Basalt alone moves 11 % (`conv`) and 16 % (`prose`) between passes.
- **`struct` is greedy.** Tier 1 always takes the continuation with ~82 % draft acceptance. Tier 2 took the ~95 % one in 8 of 12 passes (758-798 tok/s) and the other in 4 (665-692); 769.0 is the median of the 12.
- **Expert residency differs:** with `#9040` (`STRATA_NATIVE_DENSE_ARENA=1`) + `#9092` (`STRATA_CUDA_STACK_BYTES=256`), this run keeps **9,537** of the 10,240 experts on RTX 5080 (`11.38 GiB`, 93.1%) and **9,741** on RTX 4060 Ti (`11.62 GiB`, 95.1%), the rest in RAM; Basalt v0.7.2 keeps **6,823** (`11,515 MiB`, 66.6%) on RTX 5080 and cannot start on RTX 4060 Ti.
- **Prefill is the like-for-like comparison:** identical prompts on both sides.

## What was measured on Linux (2026-12-13, Ubuntu 26.10 — zero-WDDM 100% VRAM)

Same machine (AMD Ryzen 7 9800X3D, RTX 5080 16 GB `sm_120` + RTX 4060 Ti 16 GB `sm_89`), **Ubuntu 26.10**, GCC 15.3.0, CUDA 13.5.79, driver 620.73.04. Same five Basalt fixtures, three passes per run, medians.

Without Windows WDDM (~1–1.5 GiB VRAM overhead), both 16 GB cards fit **10,240 / 10,240 experts (100% VRAM residency, 12.22 GiB)** with `--expert-cache 10240 --vram-reserve-mib 0` (leaving `139 MiB` free on RTX 5080 and `378 MiB` free on RTX 4060 Ti after capturing all 8 CUDA graphs) — eliminating all PCIe expert swaps.

### Linux Build & Run

```bash
cmake -S engine -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON \
      -DCMAKE_CUDA_ARCHITECTURES="89-real;120a-real" -DSTRATA_GEOMETRY=q4_lite -DSTRATA_BUILD_TESTS=OFF
cmake --build build -j --target strata
```

16K bench command (100% VRAM residency on 16 GB):
```bash
CUDA_VISIBLE_DEVICES=0 ./build/strata --serve \
  --pack <IQ3_S>/pack-trunk40 --native <IQ3_S>/trunk40.gguf \
  --ple-gguf <Qwen4-35B-A3B-ngram-Q8_0.gguf> --ple-io ram \
  --kv q4_0 --kv-grow --max-context 16720 --expert-profile <expert-profile-40x256.bin> \
  --expert-cache 10240 --vram-reserve-mib 0 \
  --draft dflash2 --draft-model <qwen4-dflash2-q4_0.pack> --mtp-draft-vocab <draft_vocab_en.bin> \
  --spec 8 --draft-cap 8 --draft-conf 0.35 --prefill auto --prompt-cache 0 --deterministic
```

For **256K production context** (`--max-context 262144 --kv q4_0 --kv-grow`), use `--expert-cache auto --vram-reserve-mib 0` (or `64`): starts at `9,863 / 10,240` experts (96.3% VRAM) and scales cleanly via elastic K/V up to 240K tokens with zero OOM.

### Windows 11 vs Linux (Ubuntu 26.10) — Same Hardware, Same Branch

| Card & Config | Experts VRAM | `conv` | `struct` | `prose` | 4K prefill | 16K prefill | 32K prefill |
|---|---:|---:|---:|---:|---:|---:|---:|
| RTX 5080 Tier 2 — Windows 11 | 9,537 (93.1%) | 359.0 *(T=0.6)* | 779.3 *(T=0.0)* | 268.1 *(T=0.6)* | 9,223 | 10,045 | — |
| **RTX 5080 Tier 2 — Linux (100% VRAM)** | **10,240 (100%)** | **404.6** *(+12.7%)* | **861.9** *(+10.6%)* | **338.4** *(+26.2%)* | **9,556** *(+3.6%)* | **11,303** *(+12.5%)* | **11,610** |
| RTX 4060 Ti Tier 1 — Windows 11 | 9,741 (95.1%) | 152.9 *(T=0.0)* | 261.2 *(T=0.0)* | 117.0 *(T=0.0)* | 2,022 | 2,359 | — |
| **RTX 4060 Ti Tier 1 — Linux (100% VRAM)** | **10,240 (100%)** | **188.4** *(+23.2%)* | **323.2** *(+23.7%)* | **144.8** *(+23.8%)* | **2,046** *(+1.2%)* | **2,615** *(+10.8%)* | **2,516** |

### RTX 5080 Linux — Long Context Scaling (`--max-context 262144 --kv q4_0 --kv-grow --expert-cache auto --vram-reserve-mib 64`)

| Prompt Length | Prefill (tok/s) | Prefill Time | Decode (tok/s) | Status |
|---|---:|---:|---:|---|
| 16K (`16,384`) | 10,714.7 | 1.53 s | — | OK |
| 64K (`65,536`) | 11,501.8 | 5.70 s | 508.9 | OK |
| 128K (`131,072`) | 11,294.3 | 11.61 s | 331.4 | OK |
| **240K (`245,760`)** | **10,747.7** | **22.87 s** | **380.7** | **0 OOM** |

## Unit tests on this branch (RTX 5080 and RTX 4060 Ti)

`dflash2_q4_parity` 96/96, `dflash2_ring_test` ok, `dflash2_q4lite_test` 12 cases.
