# Basalt Turing (`sm_75`)

Turing (`sm_75`, e.g. RTX 2060 / 2070 / 2080 / T4 / Titan RTX) + Zen 1/Zen+ AVX2 port of upstream Basalt `v0.11.0`, verified for `qwen4exp`, `qwen35`, and `basalt-vision`.

## Build

```sh
cmake -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=75 \
  -DBASALT_MODELS="qwen4exp;qwen35" \
  -DBASALT_CPU_TUNE=znver1
ninja -C build basalt basalt-bench basalt-device basalt-vision
```

`CMAKE_CUDA_ARCHITECTURES=75` (default on this fork) defines `BASALT_TURING=1` and builds `75-real` binaries with:
- Native Turing Tensor Cores: IMMA `mma.m8n8k16` (`s8`/`u8`), HMMA `mma.m16n8k8` (`f16`), `ldmatrix`, `movmatrix` (`include/turing/turing_compat.cuh`, `include/turing/turing_hmma.cuh`, `include/turing/turing_nvfp4.cuh`)
- `<= 64 KiB` dynamic shared-memory budgets across all decode/prefill kernels (`dense_tc`, `dense_tc_pair`, `dense_sk`, `q8_mma`, `window_gemm_nvfp4`, `q5k_head`, `moe_fp4_turing`)
- Full quantization format coverage on `sm_75`:
  - **`head_i8` / `i8p` bit-plane LM head & raw `i8_gemm`**: zero-smem warp-per-row 6-bit screen (`T <= 6`), zero-sync register-pipelined Turing IMMA 6-bit screen (`T=7..8`, `1.28x` faster at `T=8`), exact warp decode (`T <= 6`), and 128B-swizzled `BK=128` `ldmatrix.x4` Turing IMMA GEMM (`T >= 7`, `1.56–2.15x` faster across `T=9..144`, unblocking official NVFP4 and community STQ Qwen4 packs on Turing)
  - **`STQ` / `EXL3` dense prompt**: defaults to native FP16 HMMA (`StqPromptMode::Fp16`) on `sm_75` instead of Blackwell-only `Mxfp8All`
  - **`MXFP8` (`type 46`) & `MXFP4` decode + prefill**: Turing HMMA `native_mmvq_mx`, Turing IMMA `mx_vhead` (`3.07x` faster than `native_mxfp8_mmvq` at `T=1`), Turing HMMA `moe_mxfp8` (`kNS=1`, `2` blocks/SM for W4), bit-exact `turing_mx8_dense_kernel` (`1.4–2.67x` faster than `moe_mxfp8`), and 5-instruction SWAR E4M3 decode across `iq_kernels` (`Split<46>`, `vec_dot_mxfp8_q8_1`, `dq_mxfp8`)
  - **`Q8_0`, `Q6_K`, `Q5_K`, `Q4_K` INT8 Tensor Core wide MMVQ** + `q80_vhead` `kWideFrom=4` (`1.43–1.71x` faster at `T=4..5`), plus `BK=128` 128B-swizzled `ldmatrix.x4` `q8_gemm_kernel` (`19–26.1 TOP/s`, up to `1.62x` faster than MMQ)
  - **`BF16` & `E4M3` FP8 decode/prefill**: native Turing HMMA Tensor Core `native_bf16_mmvq` (`5.6–8.8x` faster at `T=6..8`, `255–310 GB/s`), `BK=64` `ldmatrix.x4` `e4m3_gemm_kernel` (`1.08–1.20x` faster), and `BK=64` `uint4` `ldmatrix.x4` `bf16_gemm_kernel` (`1.36x` faster Qwen4 vision encode: `1105 -> 814 ms` for 1240 tokens)
  - **NVFP4 dense + MoE prefill, decode & `--kv nvfp4` QSA attention**: `BK=64` `ldmatrix.x4` HMMA `nvfp4_gemm_64x64_kernel` / `turing_moe_nvfp4_kernel` with `__byte_perm` split dequant (`1.47–1.61x` faster on `T=2048..4096` gate+up/down, fixing padded scale rows in `turing_swiglu_quant_static_kernel`), direct `f16x2` decode in `window_gemm`, and SWAR `nv4_scale_pair`/`e2m1x2` + fence-free warp-private `verify_attn_nvfp4` (**`2.04–3.28x` faster `--kv nvfp4` QSA attention**, faster than INT8 KV on every multi-token/sparse shape; `1.48–1.59x` faster chunked `G=12` NVFP4 attention)
  - **Hyper-connection `hc8_gr` & `hc_fp8_mix`**: 256-thread (`DOWN_THREADS_SINGLE=64`) non-cluster `hc8_down_single_kernel` eliminating 1024-thread register spills (`1.94x` faster at `T=8`), and native HMMA `16x64x64` `turing_down_partials` for `hc_fp8_mix_read` (**`1.30–3.30x` faster** across `T=3..256`, `1329.6 -> 431.6 us` at `T=256`, 0 token mismatches)
  - **Vision (`basalt-vision` / `--vision` for Qwen4)**: direct Turing HMMA `bf16_gemm_kernel` replacing unsupported `cublasGemmEx(CUDA_R_16BF)` (`cls_encoder_parity`, `hy4_encoder_parity`, and `pool_encoder_parity` all verified on RTX 2060)
- Turing IMMA `dense_tc` + `dense_tc_pair` (256-thread single-buffer `uint4` cooperative loads, eliminating GDN `qkv+z` `native_mmvq` fallbacks) and `native_gu2_kernel<TG, TG, 64>` 2-row shared-grid MoE gate/up for `n_embd=2048` (+19.6% on `sm_75`)
- Single-GPU device-planned `dec_moe` tail (`pcie=0.0%`, unlocking `--route-tail-skip`)
- Fused non-cluster `dec_gdn_rec`, `dec_gdn_rec_seg`, and multi-slot batched GDN (`--slots > 1`) across all model widths (`2048/2560/3072/5120`, verified bitwise by `gdn_seg_split_parity`)
- Zen 1 / Zen+ (`family 0x17, model < 0x30`) CPU optimizations: physical-core auto pool cap (`pool=7` + 1 host thread on 8c/16t), 2-row activation-sharing AVX2 kernels (`row_dot2` + `row_dot2_iq2xs` for `IQ2_*`/`IQ3_*`/`IQ4_XS`), and optional `-DBASALT_CPU_TUNE=<arch>` tuning

## Standalone Q8_0 Engram (`--ple-gguf`)

To override a `.basalt` pack's bundled `IQ4_NL` n-gram table with a standalone `Q8_0` GGUF engram file without re-packing:

- CLI flag: `--ple-gguf /path/to/engram.gguf`
- Environment variable: `BASALT_PLE_GGUF=/path/to/engram.gguf`

Combine with `--ple-io direct` to stream rows directly from NVMe with `O_DIRECT`.

## MTP Speculative Decoding & 24k Draft Vocabulary

When `--drafter mtp` is active without an explicit `--draft-vocab`, `basalt` automatically loads `data/draft-vocab/qwen4-mtp.txt` (24,000 tokens out of 248,320, cutting draft head compute by ~10x and making `--spec 3` faster than `--spec 2` on structured/grammar workloads). Pass `--draft-vocab none` to disable auto-loading and use the full vocabulary. Text `.txt` draft-vocab lists (`n_vocab=N` header + decimal token IDs) are supported alongside binary `.bin` lists.

For OpenAI clients sending a custom GBNF `grammar` (e.g. SillyTavern), start the server with `--gbnf-grammar on --more-samplers on`. If the GBNF grammar's `root` emits `<think>` itself, pass `enable_thinking: false` in the request so Qwen4 does not emit a separate unconstrained reasoning block first.

## Running

```sh
# OpenAI-compatible HTTP server (MTP + 24k draft vocab + GBNF + Q8_0 engram)
python serve/server.py \
  --engine-bin ./bin/basalt \
  --model /mnt/Data/Basalt/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.basalt \
  --port 18094 --request-lines \
  --gbnf-grammar on --more-samplers on \
  --ple-gguf /home/icefog/GGUF/Qwen4-35B-A3B-GSQ-RCO-Q3_K_XL-00002-of-00002.gguf \
  --ple-io direct --kv nvfp4 --max-context 96000 \
  --vram-reserve-mib 128 --drafter mtp --spec 3 --route-tail-skip 4
```

## Verified RTX 2060 6 GiB Results

Hardware: RTX 2060 6 GiB (`sm_75`, PCIe 3.0 x16 @ 13.1 GB/s, ~19% / ~2,040 expert slots in VRAM) + Ryzen 7 2700X (Zen+, AVX2, `pool=7`) + `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.basalt` (MTP attached) + standalone `Q8_0` `--ple-gguf` (`--ple-io direct --kv nvfp4 --max-context 96000 --vram-reserve-mib 128`, `temperature=0.0`, SSE streaming). PolyStrata reference: [IceFog72/PolyStrata-gbnf_rtx20xx](https://github.com/IceFog72/PolyStrata-gbnf_rtx20xx) (`feature/gbnf-turing` @ `c7131e8f5`, `GSQ-RCO-Q3_K_XL` GGUF, MTP `--window 2`, `--defer-rank 4`, `--kv q8_0`, `--ple-direct`, `--vram-reserve-mib 256`, `STRATA_SM75_PERF=0`):

| Workload | PolyStrata (MTP, `--defer-rank 4`) | basalt-turing (`fedfb3b35`, MTP `--spec 3`, `--route-tail-skip 4`) | basalt-turing (`80e4bb341`, MTP `--spec 3`, lossless) |
|---|---:|---:|---:|
| Short chat (256 tok) — decode / TTFT | 59.7 tok/s / 1.29 s | **64.2 tok/s** / **0.57 s** (`dl=2.0`, `hit=79.1%`) | 54.0 tok/s / 0.81 s (`dl=2.1`, `hit=67.2%`) |
| Short JSON (512 tok) — decode / TTFT | 64.7 tok/s / 0.93 s | **80.3 tok/s** / **0.58 s** (`dl=2.4`, `hit=88.4%`) | 67.7 tok/s / 0.91 s (`dl=2.3`, `hit=78.7%`) |
| 11.4k ctx chat + 17 KB GBNF Turn 1 — prefill / decode | 457.5 / 59.1 tok/s (10.5k ctx) | **1,017.0** / **81.8 tok/s** (`dl=2.5`, `hit=88.1%`) | **1,056.7** / 62.8 tok/s (`dl=2.3`, `hit=77.1%`, 10.5k ctx) |
| 11.9k ctx chat + 17 KB GBNF Turn 2 (11.4k KV hit) — TTFT / decode | 1.60 s / 61.4 tok/s (11.0k ctx) | **0.77 s** / **80.6 tok/s** (`dl=2.5`, `hit=88.3%`) | 0.84 s / 64.1 tok/s (`dl=2.5`, `hit=76.3%`, 11.0k ctx) |
| 11.4k ctx chat **without GBNF** Turn 1 — prefill / decode | — | **1,031.1** / **73.7 tok/s** (`dl=2.2`, `hit=88.3%`) | — |
| 11.9k ctx chat **without GBNF** Turn 2 — TTFT / decode | — | **0.85 s** / **73.0 tok/s** (`dl=2.2`, `hit=90.3%`) | — |
| `basalt-bench` conv / struct / prose (DFlash2 `--spec 8`, 16k ctx) | — | 43.7 / 68.3 / 42.3 tok/s | — |
