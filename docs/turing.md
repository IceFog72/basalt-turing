# Basalt Turing (`sm_75`)

Turing (`sm_75`, e.g. RTX 2060 / 2070 / 2080 / T4 / Titan RTX) + Zen 1/Zen+ AVX2 port of upstream Basalt `v0.11.0`, scoped to `qwen4exp`.

## Build

```sh
cmake -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DBASALT_TARGET_ARCH=75 \
  -DBASALT_MODELS=qwen4exp \
  -DBASALT_CPU_TUNE=znver1 \
  -DBASALT_CUDA_JOBS=4
ninja -C build basalt basalt-bench basalt-device basalt-vision
```

`BASALT_TARGET_ARCH=75` defines `BASALT_TURING=1` and builds `75-real` binaries with:
- Native Turing Tensor Cores: IMMA `mma.m8n8k16` (`s8`/`u8`), HMMA `mma.m16n8k8` (`f16`), `ldmatrix`, `movmatrix` (`include/turing/turing_compat.cuh`, `include/turing/turing_hmma.cuh`, `include/turing/turing_nvfp4.cuh`)
- `<= 64 KiB` dynamic shared-memory budgets across all decode/prefill kernels (`dense_tc`, `dense_tc_pair`, `dense_sk`, `q8_mma`, `window_gemm_nvfp4`, `q5k_head`, `moe_fp4_turing`)
- Turing IMMA `dense_tc` + `dense_tc_pair` (256-thread single-buffer `uint4` cooperative loads, eliminating GDN `qkv+z` `native_mmvq` fallbacks) and `native_gu2_kernel<TG, TG, 64>` 2-row shared-grid MoE gate/up for `n_embd=2048` (+19.6% on `sm_75`)
- Single-GPU device-planned `dec_moe` tail (`pcie=0.0%`, unlocking `--route-tail-skip`)
- Fused non-cluster `dec_gdn_rec` (`dec_gdn_rec_split` + `dec_gdn_rec_norm`)
- Native Turing `turing_bf16_mmvq_kernel` and BF16 dense projection support for mixed-quant packs (e.g. GSQ-RCO `BF16` QSA `attn_{k,v}.weight`)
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

Hardware: RTX 2060 6 GiB (`sm_75`, PCIe 3.0 x16 @ 13.1 GB/s, ~19% / ~2,040 expert slots in VRAM) + Ryzen 7 2700X (Zen+, AVX2, `pool=7`) + `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.basalt` (MTP attached) + standalone `Q8_0` `--ple-gguf` (`--ple-io direct --kv nvfp4 --max-context 96000 --vram-reserve-mib 128`):

| Workload | Drafter & Flags | Context | Prefill (tok/s) | Decode (tok/s) | Accept / DL | VRAM Hit |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Chat (256 tok, greedy) | MTP `--spec 3 --route-tail-skip 4` | ~50 | 95 | **68.3** | 65% / 2.0 | 80.0% |
| JSON (512 tok, greedy) | MTP `--spec 3 --route-tail-skip 4` | ~50 | 90 | **80.7** | 74% / 2.3 | 89.8% |
| RP + 17 KB GBNF Turn 1 | MTP `--spec 3 --route-tail-skip 4` | 10,561 | **978.8** | **74.3** | 72% / 2.3 | 88.5% |
| RP + 17 KB GBNF Turn 2 (KV hit) | MTP `--spec 3 --route-tail-skip 4` | 11,043 (10,556c) | 583.2 (0.9s TTFT) | **78.6** | 75% / 2.5 | 88.1% |
| Chat / JSON (lossless) | MTP `--spec 2` (no tail-skip) | ~50 | ~90 | 51.1 / 58.2 | ~73% / 1.8 | ~82% |
| `basalt-bench` conv / struct / prose | DFlash2 `--spec 8` (pre-MTP) | 16,384 | — | 43.7 / 68.3 / 42.3 | 55–90% | ~19% |
