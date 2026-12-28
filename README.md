# basalt-turing: Basalt on NVIDIA Turing (`sm_75`)

> **Unofficial community fork.** This repository is not affiliated with, endorsed by, or supported by the Basalt project
> or its author. Please do not file Turing (`sm_75`) or Zen+ issues upstream; open them in this repository instead.

`basalt-turing` is a fork of [Basalt](https://github.com/jesdga95/basalt) that runs Basalt's **Qwen4-35B-A3B** (`qwen4exp`)
path on **NVIDIA Turing GPUs (`sm_75`)** — including low-VRAM 6 GiB cards like the **RTX 2060** with CPU-offloaded MoE
experts — plus AVX2 optimizations for **AMD Zen 1 / Zen+** CPUs. Upstream Basalt only targets Blackwell (`sm_120`/`sm_121`);
this fork adds native Turing Tensor Core (IMMA `m8n8k16`, HMMA `m16n8k8`, `ldmatrix`) and `<= 64 KiB` shared-memory variants
of the kernels on the `qwen4exp` path.

Basalt is written by Jesús Gulfo ([jesdga95](https://github.com/jesdga95)) and released under the MIT license; see
[LICENSE](LICENSE). This fork preserves that license and copyright, and the upstream credits in
[THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).

Branch `turing`, synced with upstream `38abae3a1` (post-`v0.11.0`). The upstream README follows below the line, unchanged; its Blackwell
hardware requirements do not apply to this fork's `sm_75` build.

**This fork builds for `sm_75` (`qwen4exp`) only.** On Blackwell GPUs (`sm_120`/`sm_121`), use upstream Basalt. On Volta
(`sm_70`), see [basalt-volta](https://github.com/sbalbale/basalt-volta).

## Status

Tested on:

| Part | Detail |
|---|---|
| GPU | NVIDIA GeForce RTX 2060 6 GiB on PCIe 3.0 x16 (30 SMs, `sm_75`, 64 KiB max opt-in smem, IMMA `s8`/`u8` + HMMA `f16` + `ldmatrix`, no BF16/TF32/FP4 MMA or `cp.async`) |
| CPU | AMD Ryzen 7 2700X (Zen+, 8c/16t, 2×8 MiB L3, AVX2/FMA/F16C, no AVX-512) |
| RAM | 40 GB DDR4 (11.4 GiB page-locked expert complement in RAM, ~2,040 hot experts in VRAM) |
| Toolchain | Linux x86-64, GCC 16, CMake 4.5, Ninja, CUDA 13.4, NVIDIA driver 615.71 |

Not tested:

- Other Turing cards (RTX 2060 Super / 2070 / 2080 / 2080 Ti, Titan RTX, Tesla T4, Quadro RTX) — expected to work; more VRAM increases GPU expert cache hit rate.
- GTX 16xx (`sm_75` without Tensor Cores) — will not work with the IMMA/HMMA paths.
- Multi-GPU / peer-GPU setups, Windows builds, and non-`qwen4exp` models.

## Build

```sh
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DBASALT_TARGET_ARCH=75 \
  -DBASALT_MODELS=qwen4exp \
  -DBASALT_CPU_TUNE=znver1 \
  -DBASALT_CUDA_JOBS=4
cmake --build build --target basalt basalt-bench basalt-device basalt-vision -j$(nproc)
```

- `BASALT_TARGET_ARCH=75` defines `BASALT_TURING=1` and compiles `75-real` kernels within Turing's 64 KiB shared-memory cap.
- `BASALT_CPU_TUNE=znver1` (optional) tunes the AVX2 CPU expert kernels for Zen 1 / Zen+; omit or set to another `-mtune=` value on other CPUs.
- Binaries land in `bin/`.

## How to get the models

The `.basalt` model packs are the same files upstream uses (e.g. `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.basalt` or `Qwen4-35B-A3B-NVFP4.basalt`).

- **MTP drafter:** Attach MTP (`mtp/dense`, `mtp/dense.index`, `mtp/experts`) to a pack using `tools/model_file.py` if not already present. Packs without prebuilt `hc8` MTP matrices are quantized on the fly via `hc8_adopt`.
- **Standalone Q8_0 Engram (`--ple-gguf` / `BASALT_PLE_GGUF`):** Optionally override a pack's bundled `IQ4_NL` n-gram table with a higher-precision `Q8_0` GGUF engram file without repacking, paired with `--ple-io direct` to stream directly from NVMe with `O_DIRECT`.

## Serve

```sh
ulimit -c 0
python serve/server.py \
  --engine-bin ./bin/basalt \
  --model /path/to/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.basalt \
  --port 18094 --request-lines \
  --gbnf-grammar on --more-samplers on \
  --ple-gguf /path/to/engram-Q8_0.gguf --ple-io direct \
  --kv nvfp4 --max-context 96000 --vram-reserve-mib 128 \
  --drafter mtp --spec 3 --route-tail-skip 4
```

- **Auto 24k draft vocab:** When `--drafter mtp` runs without `--draft-vocab`, `basalt` automatically loads `data/draft-vocab/qwen4-mtp.txt` (24,000 tokens out of 248,320), cutting draft-head compute ~10× and making `--spec 3` faster than `--spec 2`. Pass `--draft-vocab none` to opt out and draft over the full vocabulary.
- **Lossless mode:** Remove `--route-tail-skip 4` to evaluate every missed expert (slower on 6 GiB VRAM, exact routing).
- **Custom GBNF grammars (`--gbnf-grammar on`):** If your client's GBNF grammar `root` emits `<think>` itself, pass `enable_thinking: false` in the request so Qwen4 does not emit a separate unconstrained reasoning block before the grammar takes over.

## What changed for Turing and Zen+

- **Turing Tensor Core & compat layer (`include/turing/`):** `turing_compat.cuh`, `turing_hmma.cuh`, `turing_nvfp4.cuh` provide `sm_75` IMMA (`mma.m8n8k16` `s8`/`u8`), HMMA (`mma.m16n8k8` `f16`), `ldmatrix`, warp-reduction fallbacks, and software FP4/FP8/BF16/TF32 helpers, plus `<= 64 KiB` smem budgets across decode/prefill kernels (`dense_tc`, `dense_sk`, `q8_mma`, `window_gemm_nvfp4`, `q5k_head`, `moe_fp4_turing`).
- **Decode dense & MoE kernels:**
  - Ported `dense_tc_pair` to `sm_75` with single-buffer 256-thread cooperative `uint4` loads (`<= 64 KiB` smem), eliminating GDN `qkv+z` `native_mmvq` fallbacks.
  - Enabled `native_gu2_kernel<TG, TG, 64>` 2-row shared-grid MoE gate/up for `n_embd=2048` (`IQ2_*`/`IQ3_*`/`Q2_0`/`IQ4_XS`): **+19.6% faster** VRAM gate/up on RTX 2060 (`141.75 → 118.49 µs` in `native_grouped_parity --bench-ab gu2`).
  - Enabled single-GPU device-planned `dec_moe` tail (`pcie=0.0%`), unlocking `--route-tail-skip`.
  - Fused non-cluster `dec_gdn_rec` (Volta/Turing single-barrier split + norm) and `turing_bf16_mmvq_kernel` for mixed-quant packs with BF16 QSA projections.
- **MTP & Engram:** On-the-fly `hc8_adopt` fallback for attached MTP sections; `.txt` draft-vocab loader and automatic `data/draft-vocab/qwen4-mtp.txt` loading; `--ple-gguf` / `BASALT_PLE_GGUF` override.
- **Zen 1 / Zen+ CPU offload:** Physical-core auto pool cap (`pool=7` + 1 host thread on 8c/16t instead of SMT-contended `pool=11`); 2-row activation-sharing AVX2 `row_dot2` + `row_dot2_iq2xs` (1406/1406 bit-exact frozen hash pass; `IQ2_XS` `down nt=2` +13%); `BASALT_CPU_TUNE`.

Detailed technical notes and tables: [docs/turing.md](docs/turing.md).

## Benchmarks on RTX 2060 6 GiB (same machine)

Apples-to-apples greedy (`temperature=0.0`, SSE streaming) benchmark on RTX 2060 6 GiB + Ryzen 7 2700X with
`Qwen4-35B-A3B` (`Q8_0` engram `O_DIRECT`, 96k ctx, **both engines using MTP**):

- **PolyStrata (`strata-poly`):** [IceFog72/PolyStrata-gbnf_rtx20xx](https://github.com/IceFog72/PolyStrata-gbnf_rtx20xx) (fork of `VecSzn/PolyStrata`, branch `feature/gbnf-turing` @ `c7131e8f5`), `GSQ-RCO-Q3_K_XL` GGUF, MTP `--window 2`, `--defer-rank 4` (lossy tail-skip), `--kv q8_0`, `--ple-direct`, `--vram-reserve-mib 256`, `STRATA_SM75_PERF=0`
- **basalt-turing (`80e4bb341`, `--route-tail-skip 4`):** `GSQ-RCO-IQ3_XXS.basalt` + `Q8_0` `--ple-gguf`, `--kv nvfp4`, MTP `--spec 3`, auto 24k draft vocab, `pool=7`, `--vram-reserve-mib 128`
- **basalt-turing (`80e4bb341`, lossless):** identical to above without `--route-tail-skip` (all 8/8 routed experts evaluated)

| Workload | PolyStrata (MTP, `--defer-rank 4`) | basalt-turing (MTP `--spec 3`, `--route-tail-skip 4`) | basalt-turing (MTP `--spec 3`, lossless) |
|---|---:|---:|---:|
| Short chat (256 tok) — decode | 59.7 tok/s (`hit=52.5%`) | **69.5 tok/s** (`dl=2.0`, `hit=80.0%`) | 54.0 tok/s (`dl=2.1`, `hit=67.2%`) |
| Short chat — TTFT | 1.29 s | **0.53 s** | 0.81 s |
| Short JSON (512 tok) — decode | 64.7 tok/s (`hit=64.3%`) | **78.9 tok/s** (`dl=2.3`, `hit=89.8%`) | 67.7 tok/s (`dl=2.3`, `hit=78.7%`) |
| Short JSON — TTFT | 0.93 s | **0.58 s** | 0.91 s |
| 10.5k ctx chat + 17 KB GBNF Turn 1 — prefill | 457.5 tok/s (23.06 s) | **1,020.7 tok/s** (10.40 s) | **1,056.7 tok/s** (10.07 s) |
| 10.5k ctx chat + 17 KB GBNF Turn 1 — decode | 59.1 tok/s (`hit=59.8%`) | **76.3 tok/s** (`dl=2.3`, `hit=87.7%`) | 62.8 tok/s (`dl=2.3`, `hit=77.1%`) |
| 11.0k ctx chat + 17 KB GBNF Turn 2 (10.5k KV hit) — TTFT | 1.60 s | **0.83 s** | 0.84 s |
| 11.0k ctx chat + 17 KB GBNF Turn 2 — decode | 61.4 tok/s (`hit=62.3%`) | **81.3 tok/s** (`dl=2.5`, `hit=88.3%`) | 64.1 tok/s (`dl=2.5`, `hit=76.3%`) |

With matched lossy tail-skip (`--route-tail-skip 4` vs `--defer-rank 4`), `basalt-turing` is **+16–32% faster on decode**, **2.2× faster on 10.5k prefill**, and **1.9× faster on cached TTFT**. Even in **lossless** mode (evaluating all 8/8 experts), `basalt-turing` beats PolyStrata (`--defer-rank 4`) on JSON (+5%), 10.5k chat Turn 1 (+6% decode, 2.3× prefill), and 11.0k chat Turn 2 (+4% decode, 1.9× TTFT).

## Tried and dropped

| Idea | Result |
|---|---|
| DFlash 2 drafter (`--spec 8`) | 37.8–43.7 tok/s on chat/prose; 401.5 MiB drafter + workspace shrinks the 6 GiB expert cache and 9-token verify windows blow up distinct CPU MoE misses |
| `mid_chain` fused decode | Requires Hopper `sm_90` TMA + 101 KiB smem (`sm_75` hardware cap is 64 KiB) |
| `dec_moe_glue_ok` fused router+HC | Only applies to `NE == 512 && K == 10` (Qwen4-35B-A3B is `256 / 8`) |
| `ik_llama.cpp` `_R4` weight repacking | Requires a second 11.4 GB RAM copy; GPU cache requires standard GGML block layout |
| `--vram-reserve-mib 32` vs `128` | Same ~2,040 GPU expert slots due to internal graph/pipe headroom floor; kept `128` for desktop safety |
| SMT worker threads (`pool=11` on 8c/16t Zen+) | Contended on L1/L2 and FMA units; capping to physical cores (`pool=7`) won clearly |

## Related projects

- Upstream [Basalt](https://github.com/jesdga95/basalt) (Blackwell `sm_120`/`sm_121`)
- [basalt-volta](https://github.com/sbalbale/basalt-volta) (Volta `sm_70`, source of the single-barrier GDN split and `--ple-gguf` ideas)
- [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) (inspiration for 2-row AVX2 activation sharing)

---

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/basalt-lockup-dark.png"><img src="assets/basalt-lockup-light.png" alt="Basalt" width="480"></picture></p>

Basalt is a local inference engine for large language models: **Qwen3.8-Flash-Next**, **DeepSeek-V4.1-Flash**, **Qwen3.8-27B**, **Qwen4-35B-A3B**, **Qwen3.6-35B-A3B** (opt-in), **Hy4.1-flash**, **Hy4-flash**, **Inkling 2 Mini**, **ERNIE-5.5-Flash**, **Gemma 4**, **GLM-5.3-Flash**, **Mistral 5 Nano** and **Muse Glimmer 1.5**. It runs
on an NVIDIA Blackwell GPU (sm_120) on Linux and Windows x64, and on the integrated Blackwell of the DGX Spark and the RTX Spark
(Arm64, sm_121), with what does not fit in VRAM
(the experts of a mixture-of-experts model) in system RAM, and optionally on more GPUs. The server speaks the OpenAI and Anthropic APIs. Website: [basaltllm.com](https://basaltllm.com).

<p align="center"><img src="docs/img/frontend.webp" alt="The Basalt web UI while a reply streams" width="720"></p>

**Help wanted:** spare Blackwell compute for testing? See [Contributing](CONTRIBUTING.md#other-ways-to-help).

Questions, help or just hanging out: join the [Discord](https://discord.gg/HMakYWw9G6).

<p align="center">
  <a href="https://github.com/sponsors/jesdga95"><img src="assets/donate/github.svg" height="44" alt="Sponsor on GitHub"></a>
  <a href="https://ko-fi.com/jesdga"><img src="assets/donate/kofi.svg" height="44" alt="Support on Ko-fi"></a>
  <a href="https://paypal.me/jesdga"><img src="assets/donate/paypal.svg" height="44" alt="Donate on PayPal"></a>
</p>

Installing a release for the first time? Follow the [step-by-step installation guide](docs/install.md).

## Requirements

- Linux x86-64 with AVX2, or Windows 10 1903+ x64, with an NVIDIA Blackwell GPU (compute capability 12.0) ([platforms](docs/platforms.md)).
- Or a DGX Spark or another GB10 machine: Linux Arm64 with its integrated Blackwell GPU (12.1) ([Arm64](docs/arm64.md)).
- Or an RTX Spark laptop: Windows on Arm with the N1X's integrated Blackwell GPU (12.1) and CUDA 13.4+ ([Arm64](docs/arm64.md#windows-on-arm)).
- Use an R580 or newer NVIDIA driver on x64 and Linux Arm64. Windows Arm64 needs R616 or newer. See [driver and library requirements](docs/platforms.md#release-archives).
- Native installs need CUDA 13 cuBLAS at runtime. Source builds need the CUDA 13 toolkit, CMake 3.30+ for presets or 3.24+ for [manual configuration](docs/building.md), and GCC 13+ on Linux or MSVC 19.44+ on Windows. The presets use Ninja on Linux and Visual Studio 2022+ with the C++ workload on Windows.
- Check [memory sizing](docs/metrics.md) and [GPU placement](docs/configuration/gpus.md) before downloading a pack. With `-DPEER_ADA=ON` or `-DPEER_AMPERE=ON`, [supported older cards](docs/configuration/gpus.md#an-older-peer-card) can handle experts for selected models. The main GPU must be Blackwell.
- The prebuilt Linux archives need glibc 2.38 and a libstdc++ with `GLIBCXX_3.4.32` (GCC 13's), so they do not run on Ubuntu 22.04 (glibc 2.35). Build from source or use the container image there ([platforms](docs/platforms.md#release-archives)).
- For the v0.9.0 Windows archives, install the
  [Visual C++ v14 Redistributable](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist)
  matching the archive (x64 or Arm64). Without it, even `basalt.exe doctor` can exit silently with `0xC0000135`.
  Current source builds link the MSVC runtime statically by default.

## Quick start

Choose a [release](#prebuilt-release), [Docker](#docker) or a [source build](#build-from-source), then [load Qwen4](#load-qwen4).
This README follows `main`. For example, Hy4.1-flash support arrived after [v0.11.0](https://github.com/jesdga95/basalt/releases/tag/v0.11.0).
Check the README at your release tag for the features in that archive.

### Prebuilt release

Download the [latest archive](https://github.com/jesdga95/basalt/releases/latest) for your OS and CPU (Linux or Windows, x64 or Arm64).
Extract it and install [uv](https://docs.astral.sh/uv/getting-started/installation/). Substitute your extracted folder name below.
Run `uv sync` in the folder containing `pyproject.toml`, `uv.lock` and `serve/`.

```sh
cd basalt-vX.Y.Z-linux-x64
uv sync                                 # .venv with the packages uv.lock pins, and a Python 3.12-3.14 if the machine has none
```

Continue with [the native installation check](#check-a-native-installation).

### Docker

Install Docker and the NVIDIA container runtime on the host. From a clean checkout, build the image before adding local
configuration or secrets. It includes the Python environment, cuBLAS and FFmpeg runtime libraries.

```sh
git clone https://github.com/jesdga95/basalt
cd basalt
docker build -t basalt .
mkdir -p appdata/basalt models
```

To build just the Qwen4 and Flash-Next adapter, add `--build-arg BASALT_MODELS=qwen4exp` before the final dot.
See [architecture IDs](docs/building.md#building-only-some-models) for other choices. Skip ahead to [load Qwen4](#load-qwen4).

### Build from source

The release preset creates `.venv` and fetches uv if needed.

```sh
git clone https://github.com/jesdga95/basalt
cd basalt
cmake --workflow --preset release       # default models: bin/basalt, bin/basalt-bench, bin/basalt-vision, and .venv
```

See [building](docs/building.md#building-only-some-models) to select architectures or opt into the deprecated Qwen3.6-35B-A3B with `-DBASALT_MODELS=qwen35moe`.

### Check a native installation

Run `bin/basalt doctor` (PowerShell `.\bin\basalt.exe doctor`) after installing a release or building from source.
It checks the driver, GPU, cuBLAS and Python packages and warns if FFmpeg is missing. See the
[installation guide](docs/install.md) and [cuBLAS setup](docs/platforms.md#release-archives) for missing libraries.

### Load Qwen4

This example uses one Blackwell card. From the Basalt folder on the host, use [uv](https://docs.astral.sh/uv/getting-started/installation/) to download the [Qwen4 NVFP4 pack](docs/models/qwen4-35b-a3b.md):

```sh
uv tool run --from huggingface-hub hf download jesdga/Qwen4-35B-A3B-Basalt Qwen4-35B-A3B-NVFP4.basalt --local-dir models
```

`uv tool run` runs the Hugging Face CLI in a separate Python environment. If CMake fetched `uv` during a source build,
replace `uv` in the command with the executable path printed after `made by` in the configure output. Quote the path if it
contains spaces. In PowerShell, use `& "<path-to-uv.exe>" tool run ...`.

For a native install, save this as `basalt_config.json` in the Basalt folder. Relative paths start at the config file's directory.
For Docker, save it as `appdata/basalt/basalt_config.json` and change `model` to `/models/Qwen4-35B-A3B-NVFP4.basalt`.

```json
{
  "version": 2,
  "models": [{ "model": "models/Qwen4-35B-A3B-NVFP4.basalt", "alias": "qwen4", "gpu": 0, "kv": "int8", "max-context": 8192 }],
  "server": { "port": 8080 }
}
```

### Start the server

For **native installs**, [check the configuration](docs/configuration/config-check.md) before starting. In PowerShell use `.\bin\basalt.exe` in both commands.

```sh
bin/basalt config check basalt_config.json
bin/basalt serve --config basalt_config.json
```

For **Docker**, make sure UID 1000 can write to `appdata/basalt` (mounted at `/data`) and read the pack under `models/`.
Run these commands from the checkout. See [container permissions](docs/platforms.md#container-image) and [hardened deployment](docs/platforms.md#hardened-deployment).

```sh
docker run --rm -v "$PWD/appdata/basalt:/data" -v "$PWD/models:/models:ro" \
  --entrypoint basalt basalt config check /data/basalt_config.json

docker run --rm --runtime=nvidia \
  -e NVIDIA_VISIBLE_DEVICES=all \
  -v "$PWD/appdata/basalt:/data" \
  -v "$PWD/models:/models:ro" \
  -p 127.0.0.1:8080:8080 \
  basalt
```

### Try a chat

The server can answer requests at <http://127.0.0.1:8080/health> while weights are loading. Wait for `"loaded": true`,
then open the [web console](docs/console.md) at <http://127.0.0.1:8080> or use a second terminal.

Send the first message with the OpenAI-compatible API:

```sh
curl -sS http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"Reply with the word ready."}],"max_tokens":32,"reasoning_effort":"none"}'
```

In PowerShell:

```powershell
$body = '{"model":"qwen4","messages":[{"role":"user","content":"Reply with the word ready."}],"max_tokens":32,"reasoning_effort":"none"}'
(Invoke-RestMethod -Uri 'http://127.0.0.1:8080/v1/chat/completions' -Method Post -ContentType 'application/json' -Body $body).choices[0].message.content
```

See [configuration](docs/configuration/index.md) and [example configurations](docs/configuration/examples.md) for other context sizes and multi-GPU setups.
The server's own API reference is at `/openapi.json`, rendered as Swagger UI at `/docs` and ReDoc at `/redoc` ([api](docs/api.md)).

## Models

| Model | Context | Drafter | Images | Pack | Precision |
|---|---|---|---|---|---|
| [Qwen3.8-Flash-Next](docs/models/qwen38-flash-next.md) | 262K, longer with YaRN | MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt) | [precision](docs/precision/qwen38-flash-next.md) |
| [DeepSeek-V4.1-Flash](docs/models/deepseek41.md) | 1M | DSpark | yes | [1214](https://huggingface.co/jesdga/DeepSeek-V4.1-Flash-1214-Basalt), [1017](https://huggingface.co/jesdga/DeepSeek-V4.1-Flash-1017-Basalt) ([STQ](docs/models/deepseek41.md#community-stq-packs)) | [precision](docs/precision/deepseek41.md) |
| [Qwen3.8-27B](docs/models/qwen38-27b.md) | 262K | DFlash 2 | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-27B-Basalt) | [precision](docs/precision/qwen38-27b.md) |
| [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md) | 1M | DFlash 2, MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) ([STQ](docs/models/qwen4-35b-a3b.md#community-stq-packs)) | [precision](docs/precision/qwen4-35b-a3b.md) |
| [Qwen3.6-35B-A3B (deprecated, opt-in)](docs/models/qwen36-35b-a3b.md) | 262K | MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.6-35B-A3B-Basalt) | [precision](docs/precision/qwen36-35b-a3b.md) |
| [Hy4.1-flash](docs/models/hy41-flash.md) | 1M | DFly2.1 | yes | [NVFP4](https://huggingface.co/jesdga/Hy4.1-flash-Basalt), [standard Q6_K/Q5_K conversion](docs/models/hy41-flash.md#convert-from-bf16), or [community STQ](docs/models/hy41-flash.md#community-stq-packs) | [precision](docs/precision/hy41-flash.md) |
| [Hy4-flash](docs/models/hy4-flash.md) | 1M | DFly2 | yes | [Hugging Face](https://huggingface.co/jesdga/Hy4-flash-Basalt) ([hybrids](docs/models/hy4-flash.md#community-hybrid-packs), [STQ](docs/models/hy4-flash.md#community-stq-packs)) | [precision](docs/precision/hy4-flash.md) |
| [Inkling 2 Mini](docs/models/inkling2.md) | 1M | DSpark | yes | [Hugging Face](https://huggingface.co/jesdga/Inkling-2-Mini-Basalt) | [precision](docs/precision/inkling2.md) |
| [ERNIE-5.5-Flash](docs/models/ernie55.md) | 1M | DSpark | no | [Hugging Face](https://huggingface.co/florian862-art/ERNIE-5.5-Flash-Preview-Basalt) ([STQ](docs/models/ernie55.md#community-stq-packs)) | [precision](docs/precision/ernie55.md) |
| [Gemma 4](docs/models/gemma4.md) | 262K | assistant drafter | 26B A4B and 31B | [Hugging Face](https://huggingface.co/jesdga/Gemma-4-Basalt) | [precision](docs/precision/gemma4.md) |
| [Mistral 5 Nano](docs/models/mistral5.md) | 1M | MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Mistral-5-Nano-Basalt) | [precision](docs/precision/mistral5.md) |
| [Muse Glimmer 1.5](docs/models/museglimmer.md) | 1M | DFlash 2 | yes | [Hugging Face](https://huggingface.co/jesdga/Muse-Glimmer-1.5-Basalt) ([STQ](docs/models/museglimmer.md#stq-packs)) | [precision](docs/precision/museglimmer.md) |
| [GLM-5.3-Flash](docs/models/glm-5-3-flash.md) | the pack's own | next-n, off by default | no | [convert from Unsloth's GGUFs](docs/models/glm-5-3-flash.md#pack) | [precision](docs/models/glm-5-3-flash.md#against-the-bf16-reference) |

Every model reads documents (PDF, text), and its drafter is on by default unless the table says otherwise.

STQ-Trellis packs reduce memory use by storing weights at lower bit rates. Compare [pack sizes and quality against BF16](docs/precision/index.md),
including [DeepSeek 1214 and 1017](docs/precision/deepseek41.md#1214-stq-packs) and [ERNIE 5.5](docs/precision/ernie55.md).
Check the [model guide](docs/models/index.md) for supported GPU layouts and context limits.

## Video

Qwen4-35B-A3B, Qwen3.8-Flash-Next, Qwen3.8-27B, Muse Glimmer 1.5 and the opt-in Qwen3.6-35B-A3B support video.
Enable `--vision` (`--vision dynamic` for Muse Glimmer) and install the FFmpeg runtime libraries for native installs.
See [video requests and limits](docs/running.md#video).

## Documentation

- **About:** [what Basalt is and who makes it](docs/about.md).
- **Setup:** [web console](docs/console.md), [GPU configuration](docs/configuration/gpus.md), [configuration validation](docs/configuration/config-check.md).
- **Run:** [running](docs/running.md), [metrics for sizing](docs/metrics.md), [configuration](docs/configuration/index.md), [models and the router](docs/configuration/models.md),
  [sampling](docs/configuration/sampling.md), [image sources](docs/configuration/image-sources.md),
  [documents](docs/configuration/documents.md),
  [diagnostics](docs/configuration/diagnostics.md), [platforms](docs/platforms.md).
- **Models:** [models](docs/models/index.md), [Flash-Next](docs/models/qwen38-flash-next.md), [DeepSeek](docs/models/deepseek41.md),
  [Qwen3.8-27B](docs/models/qwen38-27b.md), [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md), [Qwen3.6-35B-A3B](docs/models/qwen36-35b-a3b.md), [Hy4.1-flash](docs/models/hy41-flash.md), [Hy4-flash](docs/models/hy4-flash.md), [Inkling 2 Mini](docs/models/inkling2.md),
  [ERNIE-5.5-Flash](docs/models/ernie55.md), [Gemma 4](docs/models/gemma4.md), [Mistral 5 Nano](docs/models/mistral5.md), [Muse Glimmer 1.5](docs/models/museglimmer.md),
  [GLM-5.3-Flash](docs/models/glm-5-3-flash.md), [the `.basalt` file](docs/model-file.md), [file format changes](docs/basalt-file-changelog.md).
- **Quality:** [precision](docs/precision/index.md), [method](docs/precision/quality-suite.md).
- **Build and develop:** [building](docs/building.md), [adding a model](docs/architecture/adding-a-model.md), [community runs](docs/community.md),
  [changelog](docs/changelog/index.md), [contributing](CONTRIBUTING.md).
- **Coding agents:** In a Basalt checkout, ask your agent to read [AGENTS.md](AGENTS.md) and follow [CONTRIBUTING.md](CONTRIBUTING.md) before changing or benchmarking Basalt.

## Credits

- **Code:** [Strata](https://github.com/Niko1221/Strata) (MIT), where Basalt started; [Infernix](https://github.com/Wallawalla47/Infernix)
  (Ian Ranson and contributors, Apache-2.0), whose kernels are adapted; [ggml and llama.cpp](https://github.com/ggml-org/llama.cpp)
  (MIT); and [NInfer](https://github.com/Neroued/ninfer) (Neroued and contributors, Apache-2.0), whose FP8, int8 and expert
  kernels are adapted. Licences: [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).
- **Models:** [Qwen](https://huggingface.co/Qwen), [DeepSeek](https://huggingface.co/deepseek-ai), [Tencent](https://huggingface.co/tencent) (Hy4.1-flash and Hy4-flash), Thinking Machines Lab (Inkling 2 Mini), [Baidu](https://huggingface.co/baidu) (ERNIE-5.5-Flash), [Google](https://huggingface.co/google) (Gemma 4), [Mistral AI](https://huggingface.co/mistralai) (Mistral 5 Nano) and [Meta](https://huggingface.co/meta-models) (Muse Glimmer 1.5), under the licences on their cards;
  [Unsloth](https://huggingface.co/unsloth)'s GGUFs; [NVIDIA](https://huggingface.co/nvidia)'s NVFP4 checkpoints;
  [QUASAR-QAT](https://huggingface.co/QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4)'s NVFP4 27B (Apache-2.0); [z-lab](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2)'s DFlash 2 drafter.
- **Salty:** the animated Salty in the chat is [Cobble](https://github.com/DumiFlex/pixel-mascots), drawn by [DumiFlex](https://github.com/DumiFlex) (MIT).

Thank you to everyone who has [contributed](https://github.com/jesdga95/basalt/graphs/contributors) or
left a [tip](https://github.com/sponsors/jesdga95).

## License

MIT, see [LICENSE](LICENSE).
