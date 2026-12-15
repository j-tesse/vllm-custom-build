# Setup

- One RTX 5090 (Blackwell, sm_120), driver 610.x. One model container runs at a time.
- Image `vllm-custom` is built locally from vLLM **upstream main** (git submodule `vllm/`) on top of NVIDIA's `nvcr.io/nvidia/vllm:26.06-py3` base, which supplies NVIDIA's own torch build.
- Two-stage Dockerfile: the builder compiles vLLM into a wheel; the runtime stage installs that wheel with `pip install --no-deps` (so NVIDIA's torch is not replaced) and then pins a few runtime packages explicitly.
- `./update.sh` fast-forwards `vllm/` to upstream main and rebuilds. Every build gets a number `b<N>`.

# Timeline

- 2026-08-30: b18 built and deployed. All model configs (Qwen3.8 NVFP4, Gemma 4 31B, …) served normally for 5 days.
- 2026-09-04: `./update.sh` → b19. Build finished `BUILD_SUCCESS` in 41 min. After `vllm.sh rec 1`, the container crash-loops (log attached). Configs `4m` (Gemma 4 31B + MTP) and `1c` crash-loop with the same TypeError.
- Upstream vLLM CI is green for the commit b19 was built from.

# build.history (tail)

```
b17  2026-08-21 19:02  v0.23.1rc0-201-g6c03aa91e2
b18  2026-08-30 11:47  v0.24.0rc0-12-g31d7f0c8a5
b19  2026-09-04 20:51  v0.24.0rc1-388-g9f1c02be4
```

# build.log (tail, b19)

```
#23 [stage-1  6/11] RUN pip install --no-cache-dir --no-deps /tmp/vllm-*.whl
#23 9.214 Successfully installed vllm-0.24.0rc1.dev388+g9f1c02be4
#24 [stage-1  7/11] RUN pip install --no-cache-dir 'humming-kernels[cu13]==0.1.8' ...
#24 31.07 ERROR: pip's dependency resolver does not currently take into account all the packages that are installed. This behaviour is the source of the following dependency conflicts.
#24 31.07 vllm 0.24.0rc1.dev388+g9f1c02be4 requires torch==2.12.0, but you have torch 2.13.0a0+nv26.06 which is incompatible.
#24 31.07 vllm 0.24.0rc1.dev388+g9f1c02be4 requires torchaudio==2.12.0, but you have torchaudio 2.13.0a0+nv26.06 which is incompatible.
#25 [stage-1  8/11] RUN pip install --no-cache-dir --extra-index-url https://flashinfer.ai/whl/ flashinfer-python==0.6.14 ...
#25 22.51 Successfully installed flashinfer-cubin-0.6.14 flashinfer-python-0.6.14
#26 [stage-1  9/11] RUN python3 -c "import torch; assert 'nv' in torch.__version__ ..."
#26 DONE 2.1s
#29 naming to docker.io/library/vllm-custom:b19 done
BUILD_SUCCESS
```

# Dockerfile (runtime stage, excerpt)

```dockerfile
FROM nvcr.io/nvidia/vllm:26.06-py3
COPY --from=builder /workspace/dist/vllm-*.whl /tmp/
RUN pip uninstall -y vllm vllm-flash-attn flashinfer-cubin flashinfer-jit-cache 2>/dev/null || true
RUN pip install --no-cache-dir --no-deps /tmp/vllm-*.whl

RUN pip install --no-cache-dir \
        'humming-kernels[cu13]==0.1.8' \
        'compressed-tensors==0.17.0' \
        'xgrammar==0.2.3' \
        'nvidia-cutlass-dsl[cu13]==4.6.0' 'quack-kernels==0.6.1'

# flashinfer: base ships 0.6.12. cubin is not on PyPI → flashinfer's own index.
RUN pip install --no-cache-dir --extra-index-url https://flashinfer.ai/whl/ \
        flashinfer-python==0.6.14 flashinfer-cubin==0.6.14 && \
    python3 -c "import inspect, flashinfer; from flashinfer import BatchPrefillWithPagedKVCacheWrapper as W; assert 'kv_cache_sf' in inspect.signature(W.run).parameters, 'FlashInfer run() is missing kv_cache_sf'" && \
    python3 -c "import torch; assert 'nv' in torch.__version__, f'NVIDIA torch got clobbered: {torch.__version__}'"

ENTRYPOINT ["vllm", "serve"]
```

# `git -C vllm log --oneline b18..b19` (excerpt; 388 commits total)

```
9f1c02be4 [Frontend] Responses API: stream reasoning summaries
e4b7a90d1 [Model] Qwen3.8: share MTP embedding with target
c58a1e2f0 [Bugfix] Fix GDN state reset for preempted requests
7a0d9e3c4 [Attention][SM120] XQA decode: varlen queries for spec decode (#52157)
2f6c81b77 [CI] Bump DeepGEMM
b31e05a92 [Spec Decode] MTP: allow num_speculative_tokens up to 8
91dd4c0e6 [Kernel] Triton fused_moe: tune configs for RTX PRO 6000
5d02c8f19 [Perf] CUDA graphs: capture FULL decode graphs for spec decode by default
0a7be6d13 [Bugfix] FlashInfer: honor kv_cache_dtype=fp8 for sliding-window layers
3c1e9f2aa [Misc] Remove deprecated --disable-log-requests
```

# `vllm/requirements/cuda.txt` (at b19)

```
# Common dependencies
-r common.txt

numba == 0.61.2
ray[cgraph]>=2.48.0
torch==2.12.0
torchaudio==2.12.0
torchvision==0.27.0
tilelang==0.1.10
humming-kernels[cu13]==0.1.8
flashinfer-python==0.6.18
flashinfer-cubin==0.6.18
nvidia-cutlass-dsl[cu13]>=4.6.0
quack-kernels>=0.6.1
```

# `pip list` inside vllm-custom:b19 (excerpt)

```
flashinfer-cubin              0.6.14
flashinfer-python             0.6.14
humming-kernels               0.1.8
nvidia-cutlass-dsl            4.6.0
torch                         2.13.0a0+nv26.06
vllm                          0.24.0rc1.dev388+g9f1c02be4
```
