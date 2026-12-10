# Lab branch: #8860 + #8859 + #8806 + #9040 — Qwen4-35B-A3B on a 16 GB card

A test branch for people who want to reproduce the numbers posted on 2026-12-09. It is four pieces of work stacked on `main` (`3c18849d1`, v0.2.29), nothing else:

| commit | what | author |
|---|---|---|
| `28fc7978f` | [#8860](https://github.com/Niko1221/Strata/pull/8860): consolidated 8-PR opt-in stack (Tier 1 / Tier 2 switches) | zacharyblasczyk |
| `76a861d20` | [#8859](https://github.com/Niko1221/Strata/pull/8859): `STRATA_PCIE_FAST_LINK=1` (PCIe share fixed at 1.0 on a fast x16 link) | cobra91 |
| `1de695ab3` | [#8806](https://github.com/Niko1221/Strata/pull/8806): `--draft-tap block-input` selected by itself for Qwen4 DFlash 2 packs | cobra91 |
| `17d224346` | [#9040](https://github.com/Niko1221/Strata/pull/9040): `STRATA_NATIVE_DENSE_ARENA=1` (contiguous slab for NativeDense matrices, 0-ULP) | zacharyblasczyk |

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

- **settings for a 16 GB card that drives no display:** `STRATA_NV8211=1 STRATA_PCIE_FAST_LINK=1 STRATA_DF_PDL=1 STRATA_WDDM_VRAM_FLOOR=0 STRATA_NATIVE_DENSE_ARENA=1` (`STRATA_ADAPT_FETCH=0` was used in the latest #9040 run below; leaving it at default previously gave 398 on `conv`)
- **Tier 1 (0-ULP):** add
  `STRATA_SM120_PERF=1 STRATA_QSA_ROWS=1 STRATA_GR_DOWN_NOSPILL=1 STRATA_GDN_W64_PIPE=12 STRATA_HC_Q8_UP_FAST=1 STRATA_IQ3_SH9=1 STRATA_ROUTER_FUSED=1 STRATA_DF2_OVERLAP_CTX=1 STRATA_DF2_KV_FUSE=1 STRATA_DF2_SM120_GEMM=1 STRATA_DF2_ATTN_SPLIT=1 STRATA_PLE_COMPACT=1 STRATA_PLE_COPY_STREAM=1 STRATA_KV_STREAM_FAST=1 STRATA_MTP_2TIER_VOCAB=1 STRATA_MTP_DUAL_STREAM=1 STRATA_SUFFIX_V3=1`
- **Tier 2 (fast prefill, not 0-ULP):** Tier 1 plus
  `STRATA_PF_R16=1 STRATA_PF_DM16=1 STRATA_PF_FUSE_INJECT=1 STRATA_PF_MXFP8=1 STRATA_PF_MXFP8_MIN_N=512 STRATA_PF_MXFP8_HCDOWN=1 STRATA_PF_SG_DOT=1 STRATA_PF_MXFP8_MOE=1 STRATA_PF_MXFP8_IQD=1 STRATA_PF_OWN_CHUNK=1 STRATA_PROMPT_ATTN_P2=3 STRATA_GDN_TC_NP=1 STRATA_SELECT_F16=1 STRATA_QSA_CLUSTER=0 STRATA_DENSE_I8_TC_MIN_T=5 STRATA_DENSE_I8_TC_Q8_ONLY=1 STRATA_KV_HOST_LAZY=1`
  (`STRATA_HC_Q8_Q4` left out: the GSQ-RCO packs keep their hyper-connections in BF16)
- **RTX 4060 Ti (Ada):** replace `STRATA_SM120_PERF=1` by `STRATA_SM89_PERF=1 STRATA_GDN_TC_ANY_SMS=1`, drop `STRATA_DF2_SM120_GEMM=1`, and run Tier 1 only. `STRATA_PCIE_FAST_LINK` does nothing on a slow link.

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

## What was measured (2026-12-09)

One RTX 5080 16 GB (`sm_120`), alone, Windows 11, MSVC 19.51, CUDA 13.4.92, driver 621.24. Same five fixtures as Basalt's `basalt-bench` (`conv`, `struct`, `prose`, a 4,191-token and a 16,676-token prefill), three passes per run, medians. Basalt v0.7.1: `Qwen4-35B-A3B-NVFP4.basalt`, `--max-running 1 --kv nvfp4 --ple-io ram --drafter dflash2 --max-context 16720`, six passes.

| | `conv` (T=0.6) | `struct` (T=0.0) | `prose` (T=0.6) | prefill 4K | prefill 16K |
|---|---:|---:|---:|---:|---:|
| Basalt v0.7.1, NVFP4 | 308.3 | 727.8 | 266.7 | 9,357 | 10,270 |
| this branch (pre-#9040), Tier 1 | 398.0 | 659.6 | 292.5 | 6,772 | 7,187 |
| this branch (pre-#9040), Tier 2 | 372.8 | 769.0 | 276.1 | 9,229 | 9,700 |
| this branch (+#9040), Tier 1 | 398.9 | 658.2 | 291.4 | 6,760 | 7,228 |
| this branch (+#9040), Tier 2 | 381.5 | 802.3 | 280.1 | 9,376 | 10,092 |

tok/s. The pre-#9040 table comes from a build that also carried three unrelated opt-in PRs (#8960, #7798, #8680, none of their switches set). The `+#9040` rows (`STRATA_NATIVE_DENSE_ARENA=1 STRATA_ADAPT_FETCH=0`, n=3 medians on this branch) raise resident expert cache from 9,015–9,016 to **9,460 / 10,240 slots** (`11.29 GiB` VRAM, 92.4%). Read before quoting:

- **Tier 1 is bit-exact** with the same build and nothing set (256/256 greedy tokens). **Tier 2 is not:** its prefill switches change the first generated token, so it writes a different continuation. Decode differences between the two tiers are continuation effects.
- **`conv` and `prose` are sampled.** Each engine writes its own text; Basalt alone moves 11 % (`conv`) and 16 % (`prose`) between passes.
- **`struct` is greedy.** Tier 1 always takes the continuation with ~82 % draft acceptance. Tier 2 took the ~95 % one in 8 of 12 passes (758-798 tok/s) and the other in 4 (665-692); 769.0 is the median of the 12.
- **Expert residency differs:** with `#9040` (`STRATA_NATIVE_DENSE_ARENA=1`), this run keeps **9,460** of the 10,240 experts on the card (92.4%, the rest in RAM; pre-#9040 was 9,015), Basalt's keeps 6,713.
- **Prefill is the like-for-like comparison:** identical prompts on both sides.

## Unit tests on this branch (RTX 5080 and RTX 4060 Ti)

`dflash2_q4_parity` 96/96, `dflash2_ring_test` ok, `dflash2_q4lite_test` 12 cases.
