# Basalt Turing (`sm_75`)

Turing (`sm_75`, e.g. RTX 2060 / 2070 / 2080 / T4 / Titan RTX) port of upstream Basalt `v0.11.0`, scoped to `qwen4exp`.

## Build

```sh
cmake -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DBASALT_TARGET_ARCH=75 \
  -DBASALT_MODELS=qwen4exp \
  -DBASALT_CUDA_JOBS=4
ninja -C build basalt basalt-bench basalt-device basalt-vision
```

`BASALT_TARGET_ARCH=75` defines `BASALT_TURING=1` and builds `75-real` binaries with:
- Native Turing Tensor Cores: IMMA `mma.m8n8k16` (`s8`/`u8`), HMMA `mma.m16n8k8` (`f16`), `ldmatrix`, `movmatrix` (`include/turing/turing_compat.cuh`, `include/turing/turing_hmma.cuh`, `include/turing/turing_nvfp4.cuh`)
- `<= 64 KiB` dynamic shared-memory budgets across all decode/prefill kernels (`dense_tc`, `dense_sk`, `q8_mma`, `window_gemm_nvfp4`, `q5k_head`, `moe_fp4_turing`)
- Turing IMMA `dense_tc` (`split1`/`split2` ring kernels) for dense projections and DFlash2 multi-row `Q6_K` head logits
- Fused non-cluster `dec_gdn_rec` (`dec_gdn_rec_split` + `dec_gdn_rec_norm`)
- Native Turing `turing_bf16_mmvq_kernel` and BF16 dense projection support for mixed-quant packs (e.g. GSQ-RCO `BF16` QSA `attn_{k,v}.weight`)

## Standalone Q8_0 Engram (`--ple-gguf`)

To override a `.basalt` pack's bundled `IQ4_NL` n-gram table with a standalone `Q8_0` GGUF engram file without re-packing:

- CLI flag: `--ple-gguf /path/to/engram.gguf`
- Environment variable: `BASALT_PLE_GGUF=/path/to/engram.gguf`

Combine with `--ple-io direct` to stream rows directly from NVMe with `O_DIRECT`.

## Running

DFlash2 speculative decoding runs in `--serve` / `basalt-bench` mode (one-shot CLI `--tokens` only drives MTP, not DFlash2):

```sh
# Benchmark (conv / struct / prose)
./bin/basalt-bench \
  --model /mnt/Data/Basalt/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.basalt \
  -t conv,struct,prose --seed 42 -- \
  --ple-gguf /home/icefog/GGUF/Qwen4-35B-A3B-GSQ-RCO-Q3_K_XL-00002-of-00002.gguf \
  --ple-io direct --kv nvfp4 --max-context 16384

# OpenAI-compatible HTTP server
./bin/basalt serve /mnt/Data/Basalt/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.basalt \
  --ple-gguf /home/icefog/GGUF/Qwen4-35B-A3B-GSQ-RCO-Q3_K_XL-00002-of-00002.gguf \
  --ple-io direct --kv nvfp4 --max-context 16384
```

## Verified RTX 2060 6 GiB Results

Hardware: RTX 2060 6 GiB (`sm_75`, PCIe 3.0 x16 @ 13.1 GB/s, ~15–19% experts in VRAM) + Ryzen 7 2700X (AVX2, 11 workers) + `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.basalt` + standalone `Q8_0` `--ple-gguf` (`--ple-io direct --kv nvfp4 --max-context 16384 --seed 42`):

| Fixture   | Decode (tok/s) | DFlash2 Accept | Avg Draft Len | Tokens |
| --------- | -------------: | -------------: | ------------: | -----: |
| tg conv   |           43.7 |          60.1% |          2.82 |   1138 |
| tg struct |           68.3 |          90.0% |          6.88 |   7230 |
| tg prose  |           42.3 |          55.1% |          2.14 |   1200 |

