# Lab branch: `lab/best-qwen4-amd-hip` — Qwen4-35B-A3B on AMD RDNA2 12 GB (HIP / ROCm)

Built on `lab/best-qwen4-8860` (`#9141` + `#8859` + `#8806`) + [`#9510`](https://github.com/Niko1221/Strata/pull/9510) (Wave32 IQ2/IQ3 expert decode) + [`#9686`](https://github.com/Niko1221/Strata/pull/9686) (`STRATA_HIP_MMVQ_IL=1`, Wave32 interleaved decode MMVQ) + [`#9688`](https://github.com/Niko1221/Strata/pull/9688) (`STRATA_RDNA2_PERF=1` opt-in preset).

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

## Run (Single-Switch Preset)
```bash
HIP_VISIBLE_DEVICES=0 HSA_OVERRIDE_GFX_VERSION=10.3.0 STRATA_RDNA2_PERF=1 \
./build/strata --serve \
  --pack <IQ3_S>/pack-trunk40 --native <IQ3_S>/trunk40.gguf \
  --ple-gguf <Qwen4-35B-A3B-ngram-Q8_0.gguf> --ple-io ram \
  --kv q4_0 --kv-grow --max-context 16720 --expert-profile <expert-profile-40x256.bin> \
  --expert-cache auto --draft dflash2 --draft-model <qwen4-dflash2-q4_0.pack> \
  --mtp-draft-vocab <draft_vocab_en.bin> --spec 8 --draft-cap 8 --draft-conf 0.35 \
  --prefill auto --prompt-cache 0 --vram-reserve-mib 0 --adapt-async 1
```

## Final Measured Results (RX 6700 XT 12 GB, `T=0.0`, `n=3` medians)

| Configuration | Experts VRAM | `conv` | `struct` | `prose` | 4K prefill | 16K prefill |
|---|---:|---:|---:|---:|---:|---:|
| `origin/main` (`68d642db5`, `--deterministic`) | 6,913 (67.5%) | 49.5 | 66.2 | 50.9 | 761.4 | 957.1 |
| `origin/main` (`unset`, `res=0 --adapt-async 1`) | 7,123 (69.5%) | 67.4 | 123.5 | 64.5 | **769.1** | 950.0 |
| **`lab/best-qwen4-amd-hip` (`STRATA_RDNA2_PERF=1`)** | **7,323 (71.5%)** | **94.9** *(peak 98.7)* | **184.2** *(peak 191.5)* | **87.0** *(peak 87.3)* | 761.2 | 917.4 |
| **`lab/best-qwen4-amd-hip` (`+ STRATA_MMVQ_IL_WIDE=1`)** | **7,323 (71.5%)** | 94.8 *(peak 97.8)* | **184.3** *(peak 186.8)* | 85.8 *(peak 86.5)* | 758.3 | **968.4** |

- **Total gain vs `origin/main` (`--deterministic` baseline)**: `conv` **+91.7%**, `struct` **+178.2% (2.78x)**, `prose` **+70.9%**.
- **Total gain vs `origin/main` (`unset` same runtime args)**: `conv` **+40.8%**, `struct` **+49.2%**, `prose` **+34.9%**.
