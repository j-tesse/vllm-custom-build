# vLLM Custom Docker Build

This directory builds the base vLLM Docker image. It does **not** run models directly — model containers are launched via `vllm.sh` in this directory (aliased as `vllm` in `~/.bash_aliases`), which uses this image as its base.

The image targets an RTX 5090 (Blackwell, compute 12.0) with cutting-edge CUDA drivers.

## Documentation

General information goes to CLAUDE.md; information related to `vllm.sh` goes right into the script file (as comments).

Documentation must be kept in sync and useful. Use terse language, avoid fluffy or chatty sections. Focus on the "why" if the "how" is obvious from looking at the code. Target audience is a coding agent such as yourself.

## Why a custom build?

We build vLLM **from current upstream source** on top of NVIDIA's `nvcr.io/nvidia/vllm` container so we can track bleeding-edge vLLM (features/fixes ahead of any NVIDIA release) while keeping NVIDIA's Blackwell-tuned CUDA/PyTorch runtime. The official `vllm/vllm-openai:latest` image lags and its CUDA/torch combo isn't matched to the RTX 5090 + our driver, so a custom build is needed to reconcile NVIDIA's base torch with the newer vLLM source and its CUDA-extension deps.

> **HISTORY:** The original rationale (below, kept for context) was about **driver 580.x**, which capped at CUDA 13.0 and forced an `nvcc 13.0` override + the `26.03` base pin. On **2026-07-17** (driver 610, CUDA 13.3) the base was bumped to **`26.06-py3`** and the driver-580 workarounds were deleted. On **2026-11-26** (driver 620.70.10, CUDA 13.5) it was bumped again to **`26.11-py3`** because upstream moved to torch 2.14. The base's CUDA version must not exceed the driver's UMD version (`nvidia-smi` header), because GeForce cards get no forward-compat. The paragraphs that follow describe the retired 580.x constraints.
>
> _(Retired 580.x rationale)_ The official image used CUDA 12.9, incompatible with driver 580.x; standard PyTorch cu130 triggered forward-compat error 803. Driver 580.x needed the CUDA 13.1 runtime (only in NVIDIA's internal PyTorch), vLLM's CUDA extensions needed full dev headers absent from the NVIDIA container, and nvcc 13.1 generated PTX driver 580.x couldn't run — so we substituted the CUDA 13.0 compiler.

## Hardware

| Component | Details |
|-----------|---------|
| GPU | RTX 5090 (Blackwell, sm_120) |
| Driver | 620.70.10 (CUDA UMD 13.5) |
| CPU | Ryzen 9 9900X (12-core / 24 threads) |
| RAM | ~91 GB |

## Files

| File | Purpose |
|------|---------|
| `update.sh` | Updates `vllm/` to latest upstream (fast-forward only) and kicks off an async build. Automates the mechanical part of `/latest`; does **not** watch or fix the build |
| `build-async.sh` | **Preferred build script** — detaches from terminal, survives SSH disconnects |
| `build.sh` | Synchronous build script (called internally by `build-async.sh`) |
| `Dockerfile` | 2-stage Dockerfile, base `26.11-py3` (see below) |
| `Dockerfile.26.06` | Archived 26.06 build (b14–b27). Rollback: `cp` it back + reset `vllm/` to `77154ca6116` |
| `Dockerfile.26.03` | Archived 3-stage build (driver-580.x era); kept for reference |
| `PLAN-base-26.06.md` | Base-bump plan + measured dependency audit |
| `k2_horizon_mova_int4.patch`, `k2_horizon_mova_int4_compile.patch` | Fork patch + our torch.compile fix, applied to site-packages in the runtime stage; serve K2-Horizon INT4 MoVA value experts (config `2` until 2026-11-26; rollback only now). See below |
| `vllm/` | vLLM source, tracked as a **git submodule** → `github.com/vllm-project/vllm` (pins the built commit) |
| `vllm.sh` | Interactive Docker model menu (aliased as `vllm`); launches model containers from `vllm-custom:latest` |
| `build.number` | Persisted monotonic build counter; `build.sh` increments it (on success only) and tags the image `vllm-custom:b<N>` |
| `build.history` | Append-only log of successful builds: build number, date/time, and vLLM version. Distinct from `build.log` (full build output) |
| `bench-inference.ts` | Inference benchmark against a **running** server (TTFT, decode tok/s, MTP acceptance). Node-native TS, no deps. Appends each run to `bench-results/bench.jsonl`; `--report` prints the saved history as a table |
| `bench.sh` | Full benchmark pass, no arguments needed: selftest, `bench-inference.ts` (step `decode`), then every suite registered in `run.ts` (`--list-suites`) with its per-suite options (`--judge`), then `--report` for the served model. Ends with a ran/skipped/FAILED line per step; a suite that measured nothing because of a setup problem counts as FAILED. Options: `--tag`, `--quick`, `--only`, `-- <run.ts args>`. The `/bench` command (`.claude/commands/bench.md`) runs it in the background and summarizes the results |
| `bench/` | Benchmark framework (`bench/run.ts`): conversation (records the next reply in scripted chats, unscored), throughput (prefill/decode per prompt×output size), smartness (diff → why + commit message), review (find planted bugs in a diff, F1), agent (time per task via `pi`). Writes `bench-results/suite.jsonl`. See "Benchmarks" below |
| `bench-results/` | Gitignored benchmark history: `bench.jsonl` (bench-inference.ts) and `suite.jsonl` (bench/). One record per run |

## Dockerfile strategy (2 stages, base `26.11-py3`)

1. **`builder`** — starts from `nvcr.io/nvidia/vllm:26.11-py3` (torch 2.15.0a0, CUDA 13.5) and builds vLLM from current source into a wheel using the base's native nvcc.
2. **Runtime** — fresh `26.11-py3` base, installs the wheel (`--no-deps` to preserve NVIDIA's custom torch), then pins the few runtime deps where source differs from the base's vLLM 0.33.0.

> **26.06 → 26.11 bump (2026-11-26, b28):** upstream main requires torch 2.14 (since `30e79c3a766`, #52183). Against 26.06's torch 2.13, DeepGEMM failed to compile (`TORCH_VERSION_2_14_0`, `torch::stable::permute`/`index_select`/`bitwise_*` missing). 26.11 ships torch **2.15.0a0**; source pins `torch==2.14.0`, but the stable ABI is additive, so it builds. Only the ignorable pip resolver warning remains. Driver 620.70.10 (UMD 13.5) made the CUDA 13.5 base usable; 26.07–26.10 would also have needed a driver newer than 610.
> **Not a bug:** CUDA builds no longer produce `vllm/_C.abi3.so`. The ops live in `_C_stable_libtorch` + `_moe_C_stable_libtorch`. The `Failed to import from vllm._C` line in build.log comes from the CPU-platform probe, because no GPU is visible during `docker build`.
> **Image size:** ~54 GB, up from ~15 GB, because the 26.11 base alone is 40 GB.
> **26.03 → 26.06 (2026-07-17, b14):** deleted the cuda-devel stage, nvcc override, hoist sed and `cuda_view.cu` patch. See `PLAN-base-26.06.md` and the section at the end.

### Pins the runtime stage still needs (b31, base 26.11)
**The Dockerfile is the source of truth.** As of b31: `humming-kernels[cu13]==0.1.21.post1`, `tilelang==0.1.16`, `compressed-tensors==0.20.1`, `meteorjson==3.13.0`, `huggingface_hub==2.8.0`, `nvidia-cudnn-frontend==1.35.1`, `xgrammar==0.2.9`, `flashinfer-python/-cubin==0.7.7` (+`--extra-index-url https://flashinfer.ai/whl/`, + the load-bearing `nvidia-cutlass-dsl[cu13]==4.8.0` repeat). The base already satisfies transformers (5.20.2), cutlass-dsl 4.8.0 + quack 0.6.5, tokenspeed-mla 2.0.3, tvm-ffi 0.1.11 and every common.txt floor. Those pins were dropped, but their **guards stay**, so a base that regresses one fails at build time.

**flashinfer-jit-cache trap (26.11):** the base ships 9 `flashinfer-jit-cache[-smXX]` wheels (NVIDIA 0.7.2 builds). They all have to be uninstalled, *and* the leftover `dist-packages/flashinfer_jit_cache/` dir has to be `rm -rf`ed. pip leaves an empty `providers/` subdir behind, which still imports as a namespace package; `flashinfer/jit/env.py` then dies at `import flashinfer` on `flashinfer_jit_cache.__version__`. The first b28 attempt failed exactly this way.

**`ENV TORCH_DIST_USE_NCCL2=0` (b29) is load-bearing.** Without it, torch 2.15's eager NCCL communicators eat ~3 GiB before vLLM's startup check. See "Startup free-memory check on b28+".

**b12x dropped at b28:** source's `setup.py` `"b12x"` extra is now `[]`, and no config uses it.

**`vllm/` is no longer pinned behind main.** Since b28, `./update.sh` fast-forwards normally again (b27's `77154ca6116` pin existed only because of the torch 2.14 skew).

**Audit every pin on every `vllm/` update, not just flashinfer.** b25 (2026-10-12) built clean but every config crash-looped at config load (`humming.dtypes has no attribute float4e0m3`) because a large upstream jump moved ~20 requirements past our pins. The fix is runtime-stage only (builder stays cached, ~4 min rebuild). Audit: inside the built image, check each line of `vllm/requirements/{common,cuda}.txt` with `packaging.Requirement(...).specifier.contains(importlib.metadata.version(name))`; expected leftover skew is only torch/torchvision/torchaudio/torchcodec/PyNvVideoCodec (NVIDIA torch, deliberately kept) and numba patch versions.

**The audit must also flag packages that are missing entirely.** b30 (2026-12-26) built clean but crash-looped every config on `import meteorjson`: vLLM #73410 swapped `orjson` for it, and `--no-deps` never installs new deps. The Dockerfile now imports the vLLM CLI as its last guard, so a missing CLI-path dep fails the build.

**The flashinfer pin tracks `vllm/requirements/cuda.txt` — diff it on every update.** It is the one pin upstream moves *for* us, and a stale one is not caught by the build: b19 (2026-09-04) built clean against 0.6.14 while source had moved to 0.6.18, then crash-looped every config at cudagraph capture with `TypeError: xqa_batch_decode_with_kv_cache() got an unexpected keyword argument 'q_cu_seq_lens'`. The XQA decode path is gated on `is_device_capability_family(120)`, so it is **sm_120 / this box only** — upstream CI does not cover it, and the failure surfaces at *runtime on the first model start*, not at build time. The `RUN` block now guards `q_cu_seq_lens` alongside `kv_cache_sf`; add a guard for whatever kwarg the next skew lands on rather than trusting the version number.

### K2-Horizon MoVA INT4 patch (added 2026-09-28; **no `vllm.sh` consumer since 2026-11-26**)
> On 2026-11-26 config `2` was switched to Inkling 2 Mini, which is native and needs no patch. These patches now serve only a rollback (restore the old `2)` block from git). If you'd rather delete them than rebase them when they next reject, also delete the Dockerfile block and this section.
Upstream `k2_horizon.py` supports only bf16 MoVA value experts (`self_attn.v_experts.*`). Every INT4 checkpoint dies in `profile_run` with `'ColumnParallelLinear' object has no attribute 'weight'`. `k2_horizon_mova_int4.patch` is cyankiwi fork commit `46485cf572` minus its test file. It folds compressed-tensors packed experts into the existing `use_int4_w4a16` fused-MoE layout, and fixes `_ensure_block_size_k_divisible` for group_size 32. Upstream's #56637 is Intel-only.
- `k2_horizon_mova_int4_compile.patch` is ours and applies on top of the fork patch. The fork picks its int4 tile config per call (`try_get_optimal_moe_config`: JSON reads + NVML), which Dynamo can't trace under vLLM's fullgraph compile, so EngineCore died in profile_run (`_FuncPtr.__call__`). The fix moves that path into the opaque custom op `torch.ops.vllm.k2_horizon_mova_int4`. Validated on b24 (2026-09-28).
- Applied with `patch --forward` against **site-packages in the runtime stage**, not in the builder. Both files are pure Python, and this placement lets a patch-only change reuse the cached builder layers (the CUDA compile).
- **On a `vllm/` update the patch may reject, and the build then fails loudly (intended).** Check whether upstream has merged an equivalent first. If it has, delete the block and the patch file. If it hasn't, rebase both patches onto the new source.
- Last rebased on 2026-11-26 onto `46e324e5827` (b28): offsets only, regenerated so both patches apply at `-F0`. Upstream still has no CUDA equivalent.

## Transformers pin (load-bearing) & Gemma 4 MTP

The runtime stage installs the vLLM wheel with `--no-deps` (to preserve NVIDIA's torch), so **transformers is never pulled as a wheel dependency**: the base image's version is what you get unless the Dockerfile pins one.

**As of b28 (base 26.11) there is no pin.** The base ships **5.20.2**, which is inside source's `>=5.18.0,<5.28` and has `gemma4_assistant`. The Dockerfile keeps the `CONFIG_MAPPING` guard. If a future base or source range breaks this, re-add `pip install transformers==<X>`. History: pinned 5.12.1 (2026-07-02) → 5.19.0 (b26–b27), because 26.03/26.06 shipped 4.57.5/5.6.0, which lack Gemma 4 / `gemma4_assistant`.

Gemma 4 MTP needs it:

- Gemma 4 MTP (Multi-Token Prediction) speculative decoding uses Google's drafter `google/gemma-4-31B-it-assistant` (~0.5B), enabled by `vllm.sh` configs **`4m`** (105k ctx) and **`4`** (the same stack at 90k ctx + a 24 GiB host-RAM KV tier; see below), with a KV budget sized so the drafter weights fit at gpu-mem-util 0.982. **`vllm.sh`'s `4m` block is the source of truth for these numbers — it carries the full dated tuning log. Do not trust figures quoted here over that block.** Current: `CONTEXT_SIZE=105000` with `--num-gpu-blocks-override 1625` (b29, not yet re-validated).
  - **Block units changed at b28/b29:** upstream #63231 moved the default `--block-size` from 16 to 64, so one block is now 4× the tokens and bytes (~5.0 MiB). Every pre-b28 block count (7000/6780/6400) is in 16-token blocks; divide by 4. Left unconverted, config 4's 6400 tried to allocate 31.25 GiB of KV at startup.
  - **The tuning lever changed on 2026-08-03.** Before that, the KV pool was whatever vLLM's profiler handed out and the only lever was trimming `CONTEXT_SIZE` under it. Since then the pool is **pinned** by `--num-gpu-blocks-override`, deliberately claiming more than the profiler offers (the profiler under-estimates because the torch.compile working set is still resident when the peak is measured) and making warm and cold boots identical. So **re-tuning now means adjusting the block override, not just lowering context.**
  - **Both directions are load-bearing, and they fail differently.** Too few blocks → the old failure: KV cache too small at startup, engine won't boot. Too many → the pool eats the activation headroom and the engine **boots fine, serves for hours, then dies mid-request** with a CUDA OOM on a prefill buffer, which `--restart unless-stopped` silently masks as a restart. Check `RestartCount`, not just health.
  - History: ran **128k** until the 2026-07-17 vLLM update (Qwen 3.6 + new default kernels/cudagraphs) dropped the pool to ~6.86 GiB (~85k tokens) and 128k OOMed at startup → retuned to `83968`. Raised to **105000** on 2026-08-03 once the 7000-block override pinned the pool at 119,182 tokens. Override cut to **6780** on 2026-09-09 (115,437 tokens, 1.10x) after b21's larger non-KV footprint left only 154.88 MiB free and a 168 MiB prefill buffer began crashing the engine hours into serving.
  - **Re-derive after every image bump — this is routinely forgotten** (it was skipped across b18→b21, which is what caused the 2026-09-09 crashes). Boot cold, read `GPU KV cache size: <N> tokens`, and confirm real headroom via `nvidia-smi` — note the `gpu_worker.py:871` "kv cache memory in use" line reports the *profiled* figure, not the pinned pool, so it does not reflect the override. All of this is a `vllm.sh`-only fix; no image rebuild.
  - **Config `4` has its own override (1530 since b29, was 6400 in 16-token blocks); never sync it to `4m`'s.** Its RAM KV tier forces it to run without expandable_segments, which costs ~500 MiB of headroom. Re-derive it separately after an image bump, using a long-prompt stress test rather than idle headroom. Details are in the `vllm.sh` `4` block.
- The drafter's `config.json` has `model_type: gemma4_assistant`. vLLM does **not** register this in its config registry (true even on upstream main) — it relies on **transformers** to recognize it, and that model_type only landed in **transformers 5.12.x**. `5.7.0` does NOT have it (despite the drafter stamping `5.7.0.dev0`); with anything <5.12 the engine crashes at config load: "Transformers does not recognize `gemma4_assistant`".
- Validated 2026-07-02: 5.12.1 boots cleanly against our wheel, preserves NVIDIA's torch, and drives the drafter at ~80–91% draft acceptance (mean accept length ~1.8 → near ~1.8× decode). MTP is text-only (drafter has no vision tower); image prompts still run on the target.


## DiffusionGemma (`vllm.sh` `3` / `3n`) — the one config with a constrained *request* shape

Added 2026-09-22, replacing the DeepSeek-R1-Distill-32B-AWQ config. Both validated on b22: `3` = `RedHatAI/diffusiongemma-26B-A4B-it-FP8-dynamic` (20k ctx, 385 tok/s mean, 8.0 steps/canvas) and `3n` = `nvidia/diffusiongemma-26B-A4B-it-NVFP4` (**131k ctx, 444 tok/s mean, 9.8 steps/canvas** — faster *and* 6× the context, so prefer `3n` unless you specifically want the checkpoint upstream evaluates). **The `3|3n` block in `vllm.sh` is the source of truth** for flags and sizing; only the facts that outlive a retune are repeated here. No image work was needed — b22 already builds `diffusion_gemma.py`.

Every other config here is autoregressive; this one denoises a 256-token canvas per step. Two consequences worth knowing before touching anything:

- **Requests are validated differently.** vLLM 400s `temperature != 1.0`, `seed`, `min_p`, `min_tokens`, `logit_bias`, `bad_words`, `allowed_token_ids` (`sampling_params.py` `_validate_diffusion`) and all structured outputs / `response_format` — which also rules out `tool_choice: "required"` or a named function. `--enable-auto-tool-choice` is fine (text parsing). `vllm test` and `bench-inference.ts` were fixed in the same change to stop sending an explicit temperature; **any other client that sends one will fail against these two configs only.** That includes whatever `sync_agent_models` points pi/OpenClaw at.
- **Never add `--speculative-config`.** `canvas_length` *is* `num_speculative_tokens` for this model (`config/vllm.py`), and a spec config silently overrides it.

Two traps for a future image bump:

- **Attention backend.** The model passes a per-request causal *tensor*; only TRITON_ATTN and FA4 handle it, and FlashInfer is hard-rejected. On sm_120 FA falls back to FA2 (FA4 is auto-selected only for capability major 10), so the configs pass `--attention-backend TRITON_ATTN` explicitly rather than trusting the Gemma 4 auto-fallback. Upstream validates the mixed-causal kernels on SM90/SM100 only — this box is not covered by their CI.
- **Memory is tight on the FP8 variant, and the lever is not the obvious one.** Measured on b22: weights 25.86 GiB, KV 68–95 KiB/token (it is *not* cheap — the 25 sliding layers draw from the same pool as the 5 full-attention ones, so the 1024-token window does not bound it). NVFP4 is ~17.5 GiB instead, because modelopt quantized **only the MoE experts** (attention, dense MLPs, router, vision tower and lm_head stay bf16) — don't expect a 4× shrink there either.
  - The KV pool always expands to fill `util × TOTAL`, so **lowering `CONTEXT_SIZE` alone frees nothing**; utilization (or `--num-gpu-blocks-override`) is the lever, exactly as for configs 4/4m.
  - What warmup needs lives in the gap *outside* that budget, and on this model it is large: the diffusion sampler materializes `[seqs, canvas, vocab]` fp32 buffers, i.e. **268 MiB per sequence per buffer**. `--max-num-seqs 1` is load-bearing, not a default — with 2, this config OOMed in inductor autotune at 0.95 *and* 0.93 utilization.
  - This box also has a permanent ~500 MiB GPU resident (the `laya` container), which caps utilization at ~0.967 before vLLM's startup free-memory check refuses to boot at all (b27 scale; ~0.961 on b28+, see below). **Configs `4`/`4m` are pinned at 0.974 (b31+) and would hit that same check on a cold boot while laya holds its allocation** — they work today only because laya allocates lazily.

## Startup free-memory check on b28+ (0.982 → 0.976 → 0.974)

vLLM refuses to start when free memory at its init snapshot is below `util × total`. On b28 every 0.98x config crash-looped on this check (free 27.83 of 31.38 GiB). There were two causes, both landing between b27 and b28:
- **torch 2.15 eager NCCL (~3 GiB, fixed in the image).** The default `nccl` backend is now `ProcessGroupNCCL2` (torchcomms), which creates the communicator at `new_group()`. vLLM builds ~7 groups even at world_size=1, and NCCL 2.32 spends ~384 MiB on each (64 channels × 3 tiny allocs × 2 MiB granule). The Dockerfile sets `ENV TORCH_DIST_USE_NCCL2=0`, which restores the legacy lazy backend at 0 bytes. NCCL_* knobs only trim the cost. The Dockerfile greps that torch still honors the variable.
- **vLLM #61044 (~0.19 GiB, absorbed in vllm.sh).** cuBLAS handles are now created *before* the snapshot, which moves them out of the budget into the baseline. Every 0.982 config became 0.976 (4f: 0.983 → 0.977), the same physical footprint. With all vLLM containers stopped, b29 reaches the check with 30.67 GiB free, so ~0.977 was the bootable maximum (b31: ~0.975, next bullet). Diagnose any future regression of this kind by wrapping `gpu_worker.init_device`'s callees with a `sitecustomize` that logs `torch.cuda.mem_get_info()`.
- **vLLM #72893 (68 MiB, b31, absorbed in vllm.sh).** The dedicated CUDA stream is now created at the top of `init_device`, before the snapshot. Free at the check: 31,404 → 31,336 MiB. All ceiling configs went 0.976 → 0.974 (0.975 leaves 2 MiB). Same physical footprint.

## Benchmarks (`bench/`)

`bench-inference.ts` stays as the quick decode check. It is frozen so its `bench.jsonl` history stays comparable. `bench/run.ts` is the extensible framework; run it with `--help` for usage and `--report` for history. It runs against whatever `vllm.sh` config is up. Each suite's `suites/*.ts` header doc explains the method.
- **Reasoning effort:** each suite has a `defaultEffort` (conversation and smartness, incl. its judge: `medium`; review: `low`), sent as `reasoning_effort`. Why not the model's default: it ranges from off (Gemma 4) to `xhigh` (Qwen 3.8), so scores weren't comparable. `--thinking L` overrides it for every suite, `--thinking default` sends none. agent has no default (pi's own setting applies); throughput never sends one (decode length is pinned, and its history stays comparable). Saved per suite in `effort` and shown in `--report`. Records without `effort` predate this (2026-12-26): smartness and conversation then ran at the model's default.
- **Which levels a model has:** no vLLM endpoint says (its schema enum is generic). `bench/lib/effort.ts` renders one prompt per level (`/tokenize`; llama.cpp: `/apply-template`), groups levels that render identically, prints them at startup and saves them as `reasoningLevels`. A suite default the template rejects is dropped with a log line. `medium` is not one amount of thinking: for Gemma 4 every level except `none` just means "on".
- **Extending:** a new smartness case is a dir under `bench/cases/smartness/` and needs no code. Diff cases are `diff.patch` + `case.json`. Free-task cases add a `prompt.md` (replaces the diff→commit prompt) and list their input files in `case.json` `"input"`. Omit `"commit"` and the score is concepts only. Schema: `SmartCase` in `suites/smartness.ts`.
- **Conversation suite (`conversation`)** replays a scripted chat and records the model's next reply, to compare tone and conversational judgement across models. Unscored on purpose: tone doesn't reduce to a regex, and the only available judge is the model under test. Add one by dropping a `bench/cases/conversation/<id>.md` file (format: `suites/conversation.ts` header); no code. `probes:` tells the reader what to look for and is never sent to the model. Read the replies with `bench/run.ts --report --suite conversation` (latest reply per model under each conversation). Runs first, so it also absorbs first-request overhead; its own timings are therefore not a speed measurement. Requests are greedy like the other suites, so a reply shows the model's most likely wording, not its range.
- **Diagnosis cases (`diag-*`)** are built from this repo's own incidents (crash log + `context.md` bundle). That history is private, so it can't be in any model's training data. Rules: the answer must not appear verbatim in the input; plant the red herrings the real incident had; give each red herring an `antiConcept`; and set `selftest_wrong` to the diagnosis those red herrings invite. Every antiConcept regex starts with a negation lookbehind, so ruling a wrong idea out ("not a cudagraph issue") isn't penalized. The prompt deliberately does not ask for "wrong workarounds", because that makes correct answers mention them. A new agent task is `bench/cases/agent/<id>/task.ts` (`setup` / `validate` / `solve`). A new suite is a file in `bench/suites/` plus registration in `run.ts` (`bench.sh` then runs it automatically; also add it to `ORDER` in `bench-dash/read.sh`). Run `bench/run.ts --selftest` after any change to cases: every task must fail untouched and pass on its own `solve()`; every smartness reference must score ≥ 0.9 and its `selftest_wrong` (or a generic wrong answer) < 0.3.
- **Review suite (`review`)** measures code review with a mechanical score and no judge. A case is a dir under `bench/cases/review/` holding `diff.patch` (1–3 planted bugs) + `case.json`. In `case.json`, each `bugs[]` entry is `file` / `line` (new-file side) / `match` (substring of that line) / optional `issue` regex / `explanation`. `decoys[]` are correct changes that look risky; they only label FPs. The model returns JSON `[{file, line, issue}]`. A finding hits if the file matches, it is within ±3 lines, and `issue` matches. Matching is one-to-one, so duplicates are FPs; otherwise flag-everything would collect near-bug lines as hits. Score = F1. Output that is unparseable or truncated scores 0. **Author a case as real before/after files in a scratch git repo, compile-check them, then `git diff > diff.patch`.** Never hand-edit hunks: selftest re-derives every `line` from the diff. Keep cases original (not from public datasets) and make sure the after-state has *no unplanted* defects. The model found an unplanted partial-failure bug in `ss_trim`, which would have been scored as an FP. Selftest: a perfect answer (also ±1/−3 lines) scores 1, `[]` scores 0, and flagging every added line has precision < 0.25. Runs at `low` effort by default.
- **Review results, Inkling 2 Mini, 2026-12-14:** at default effort py 1.00, ts 1.00 or truncated (it varies), c 0 every time. On the ~460-line C case it finds all 3 bugs in its reasoning, then re-verifies or loops past even 64k tokens without answering. At `--thinking low`: c 0.80–1.00 in ~6k tokens, ts 0.67 (misses the missing `await`). Medium effort put a correctly explained bug 3 lines low, which is why the tolerance is ±3. Same pattern as the diag cases: **default-effort review failures are mostly overthinking, not missed bugs.** Compare runs at a fixed `--thinking`.
- **Self-judge (`--judge`):** only one ~30B model fits, so the model under test grades itself against `case.json`'s explicit reference + `judgeChecklist`. A "met" verdict counts only if its quoted evidence is actually in the answer. It is stored next to the regex rubric score, never replacing it.
- **Agent suite** needs the model in `~/.pi/agent/models.json` (`sync_agent_models` does this) and is skipped for diffusion configs, because pi sends a temperature. `ok` = outcome checks; `processOk` = tool-use checks. These are separate because a model can get the right result the wrong way (Inkling 2 Mini edits with `sed -i` even though pi offers `edit`).
- **Hidden-test tasks (`hidden-*`)** measure whether the model fixes the root cause or patches the symptom. Each is a small multi-file project (Node, or Python stdlib run as `python3 -I`). Its one visible test fails in a caller, but the bug lives in a shared helper. After pi exits, `validate` writes **hidden tests** into a separate tmp dir. The model never sees them; they reach the helper through *other* callers and edge cases. Outcome checks are: visible passes, all hidden pass, test files unchanged (hash), and no visible-test expected values in source (anti-special-casing). `hiddenPassed`/`hiddenTotal` are recorded as metrics (`--report` column `hidden`), so partial understanding shows. Each task also defines **`symptomPatch`**: the tempting caller-side fix. It can optionally define `incompletePatch` as well (e.g. helper fixed, but a caller's old compensation left in). `--selftest` requires each wrong patch to pass the visible test and fail at least one hidden test. That check is what proves the hidden tests discriminate; without it a hidden suite can silently pass symptom fixes (a degenerate float PRNG once made one pass on the *unfixed* code). Add one as `cases/agent/hidden-<x>/task.ts` calling `hiddenTask()` from `cases/agent/hidden.ts`, with fixture files, `hidden` (use `__PROJECT__` for the fixture path), `fix`/`symptom`/`incomplete` as exact-text patches, and `literals`. Make hidden tests tolerant of any correct fix (check invariants, not one implementation's output).
  - **Difficulty comes from the proper fix spanning callers, not from hiding the bug.** Inkling 2 Mini `cat src/*.js`es a small project and spots any one-line helper bug. A first hard task (a rounding `allocate`, with a drift workaround in another caller as bait) went 5/5 in ~6 s. `hidden-days-between` keeps the bait (`stays.js` compensates for the bug with `- 1`) and *also* requires removing that compensation. Inkling 2 Mini still did this 5/5 on 2026-12-14 by grepping the callers. A harder task needs a project too big to read whole.
  - `--keep` leaves fixture dirs in tmp and writes `<dir>.trace.json` beside each one. Result details hold the changed files. The "read the helper first" check counts globs (`cat src/*.js`) as reads and scripted rewrites (`python3 - <<EOF … open(p,'w')`) as edits. Both showed up in real traces.
- **Noise:** individual prefill reps occasionally run ~5× slow server-side while no other traffic is present (b29). Keep `--reps` ≥ 3 for throughput (the default) and trust the medians. Other clients on :8000 (OpenClaw, omi) contaminate a request's server-side delta; those reps record `srvClean=0` and the server-side metrics go null.
- `utc-token-expiry` is an artificial placeholder and too easy (Inkling 2 Mini: 1.00). The `diag-*` cases (b19 flashinfer kwarg, b25 humming pin, b28 eager NCCL) are the real signal. Inkling 2 Mini, 2026-12-14: humming 1.00 both runs; xqa 0.75 / 0.00; startup-free-mem 0.00 in all 4 runs. On startup-free-mem it finds `TORCH_DIST_USE_NCCL2=0` in its reasoning, then loops between that and the cuBLAS red herring until it hits max_tokens (45 identical repeats at 32k, so a bigger budget doesn't help). **Greedy is not deterministic here:** xqa answered in 1.5k tokens once and looped to truncation the next time. Read diag scores over `--reps` ≥ 3, and treat a truncation (`ok=false`) as a loop, not as a wrong diagnosis.

## Building

> **Routine update + build:** run `./update.sh` — it fast-forwards `vllm/` to upstream `main` (aborts on a non-fast-forward or a dirty tree; never forces), reports the version delta, and starts a detached build. Pass `--no-build` to update only. It does **not** block on the build and does **not** diagnose failures — a large upstream jump can break a grep-guarded Dockerfile patch or pin, which needs a human/agent (the `/latest` skill covers watch-and-fix).

> **Always use `build-async.sh`**, not `build.sh` directly. It survives SSH disconnects, captures the exit code, and supports agent-friendly polling.

```bash
./build-async.sh start       # start detached build
./build-async.sh status      # human-readable status + last 20 log lines
./build-async.sh status --json  # machine-readable JSON (for agents)
./build-async.sh wait        # block until done, exits with build's exit code
./build-async.sh log         # tail -f the live log
./build-async.sh stop        # kill the running build
```

Blocking agent workflow:
```bash
./build-async.sh start && ./build-async.sh wait
```

Key output files (in this directory):

| File | Contents |
|------|----------|
| `build.log` | Full stdout+stderr of the build |
| `build.pid` | PID of running build (deleted on completion) |
| `build.exit` | Exit code on completion (`0` = success) |

Grep-able log markers: `BUILD_STARTED`, `BUILD_SUCCESS`, `BUILD_FAILED`

Build args (editable in `build.sh`):

| Arg | Default | Notes |
|-----|---------|-------|
| `TORCH_CUDA_ARCH_LIST` | `12.0` | Blackwell only — keeps build fast |
| `MAX_JOBS` | `16` | Leaves 8 threads for the system |
| `NVCC_THREADS` | `4` | Parallelism inside nvcc |

Expected build time: 60 minutes. Final image: ~15 GB.

## Output image tags

Every build applies three tags:

- `vllm-custom:b<N>` — monotonically increasing build number (from `build.number`, bumped on success only)
- `vllm-custom:<git-describe>` — vLLM's own version, e.g. `vllm-custom:v0.22.1rc0-19-g50c80d79230`
- `vllm-custom:latest` — always points at the most recent build

## After building

1. Verify: `docker images | grep vllm-custom`
2. No tag edit needed — `vllm.sh` is pinned to `vllm-custom:latest`, which always tracks the newest build. (Pin to a specific `b<N>` tag only if you need to roll back.)
3. Test: `./vllm.sh rec 4` (removes and re-creates the vLLM docker container for Gemma4:31b)

## Base image bump to `26.06-py3` (DONE 2026-07-17, b14)

The base was moved from `26.03.post1` to `nvcr.io/nvidia/vllm:26.06-py3` (torch 2.13, CUDA 13.3, NVIDIA vLLM 0.22.1) on driver 610. Outcome:

- Deleted the `cuda-devel` stage, nvcc-13.0 override, `register_opaque_type` hoist sed, and `cuda_view.cu` patch — all verified unnecessary on torch 2.13 (register_opaque_type has `hoist` natively; `cuda_view.cu` compiles unpatched against 2.13's stable ABI).
- Dropped the `openai==2.45.0` and `fastsafetensors` pins (26.06 satisfies them).
- Kept `transformers==5.12.1` and the CUDA/kernel pins listed under "Dockerfile strategy".
- Fixed the cutlass/quack `ThrMma` crash via the matched `nvidia-cutlass-dsl==4.6.0` + `quack-kernels==0.6.1` pair.

Validated: b14 serves `vllm.sh 2` (Qwen NVFP4 MoE + MTP) end-to-end. `Dockerfile.26.03` archives the previous build; `PLAN-base-26.06.md` has the full audit/rationale.

> **Reminder for the next base bump:** we track bleeding-edge vLLM source, so *any* fixed NVIDIA base will lag some deps — expect to keep a set of CUDA/kernel pins in the runtime stage no matter what. Trial in a separate `Dockerfile.<ver>`, diff shipped versions against `vllm/requirements/{common,cuda}.txt` (see `PLAN-base-26.06.md` step 0 for the audit snippet), and validate `vllm.sh 2` (the cute-DSL warmup path) before promoting.
