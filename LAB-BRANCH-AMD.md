# Lab branch: `lab/best-qwen4-amd-hip` — Qwen4-35B-A3B on AMD RDNA2 12 GB (HIP / ROCm)

Built on `lab/best-qwen4-8860` (`#9141` + `#8859` + `#8806`) + [`#9510`](https://github.com/Niko1221/Strata/pull/9510) (Wave32 IQ2/IQ3 expert decode) + [`#9686`](https://github.com/Niko1221/Strata/pull/9686) (`STRATA_HIP_MMVQ_IL=1`, Wave32 interleaved decode MMVQ).

## Hardware & Software
- **GPU**: AMD Radeon RX 6700 XT 12 GB (`gfx1031`, Navi 22, 384 GB/s GDDR6)
- **CPU / OS**: AMD Ryzen 7 9800X3D · Ubuntu 26.10 · ROCm / HIP 7.15.0 (Clang 22.1.8)
- **Model**: `Qwen4-35B-A3B` (`GSQ-RCO-IQ3_S`, `pack-trunk40` + `trunk40.gguf`, `--ple-io ram`, `--kv q4_0 --kv-grow`, `--expert-cache auto`) + **DFlash 2** (`qwen4-dflash2-q4_0.pack`, `--spec 8 --draft-cap 8 --draft-conf 0.35`)

## Build
```bash
cmake -G Ninja -S engine -B build -DCMAKE_BUILD_TYPE=Release -DSTRATA_GEOMETRY=q4_lite \
  -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_BUILD_TESTS=OFF \
  -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_PORTABLE=ON \
  -DCMAKE_HIP_ARCHITECTURES="gfx1030;gfx1031" -DSTRATA_HIP_WAVE32_KERNELS=ON
cmake --build build --target strata -j
```

## Recommended RDNA2 12 GB Run Command
```bash
HIP_VISIBLE_DEVICES=0 HSA_OVERRIDE_GFX_VERSION=10.3.0 \
STRATA_NATIVE_DENSE_ARENA=1 STRATA_HIP_EXP8=1 STRATA_GR_RDNA=1 STRATA_ADAPT_OVERLAP=1 \
STRATA_SH_STREAM=1 STRATA_SIDE_MIXER=2 STRATA_ROUTE_WIN=1 STRATA_B6_MMVQ_ROWS=1 \
STRATA_Q80_ROWS1=1 STRATA_FUSE_WAIT=1 STRATA_FUSE_HITS=1 STRATA_HIP_MMVQ_IL=1 \
./build/strata --serve \
  --pack <IQ3_S>/pack-trunk40 --native <IQ3_S>/trunk40.gguf \
  --ple-gguf <Qwen4-35B-A3B-ngram-Q8_0.gguf> --ple-io ram \
  --kv q4_0 --kv-grow --max-context 16720 --expert-profile <expert-profile-40x256.bin> \
  --expert-cache auto --draft dflash2 --draft-model <qwen4-dflash2-q4_0.pack> \
  --mtp-draft-vocab <draft_vocab_en.bin> --spec 8 --draft-cap 8 --draft-conf 0.35 \
  --prefill auto --prompt-cache 0 --vram-reserve-mib 0 --adapt-async 1
```
*(Add `STRATA_MMVQ_IL_WIDE=1` for +6% on prose / 5–8 column windows.)*

## Measured Results (RX 6700 XT 12 GB, `T=0.0`, `n=3` medians)

| Configuration | Experts VRAM | `conv` | `struct` | `prose` | 4K prefill | 16K prefill |
|---|---:|---:|---:|---:|---:|---:|
| `origin/main` (`68d642db5`) | 6,913 (67.5%) | 49.5 | 66.2 | 50.9 | 761.4 | 957.1 |
| `lab/best-qwen4-amd-hip` (`MMVQ_IL=0`) | 7,323 (71.5%) | **93.5** | 170.9 | 84.3 | **772.7** | **968.7** |
| **`lab/best-qwen4-amd-hip` (`+ MMVQ_IL=1`)** | **7,323 (71.5%)** | **93.5** *(peak 97.9)* | **182.5** *(peak 185.6)* | 83.9 | — | — |
| **`lab/best-qwen4-amd-hip` (`+ MMVQ_IL=1 + WIDE=1`)** | **7,323 (71.5%)** | 92.9 | 178.1 | **89.4** *(peak 90.4)* | — | — |

- **Total gain vs `origin/main`**: `conv` **+88.9%**, `struct` **+175.7% (2.76x)**, `prose` **+75.6%**.
