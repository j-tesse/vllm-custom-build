# Setup

- One RTX 5090 (Blackwell, sm_120), driver 610.x. One model container runs at a time.
- Image `vllm-custom` is built locally from vLLM **upstream main** (git submodule `vllm/`) on top of NVIDIA's `nvcr.io/nvidia/vllm:26.06-py3` base, which supplies NVIDIA's own torch build.
- Two-stage Dockerfile: the builder compiles vLLM into a wheel (~55 min, CUDA compile); the runtime stage installs that wheel with `pip install --no-deps` (so NVIDIA's torch is not replaced) and then pins a few runtime packages explicitly.
- `./update.sh` fast-forwards `vllm/` to upstream main and rebuilds. Every build gets a number `b<N>`.

# Timeline

- 2026-09-28: b24 built. Every config (Qwen3.8 NVFP4 `1`, Gemma 4 31B NVFP4 `4m`, K2-Horizon INT4 `2`) served normally for two weeks.
- 2026-10-12: `./update.sh` → b25 — 1,140 upstream commits since b24 (the update had been postponed). `BUILD_SUCCESS` in 58 min. Every config now dies at startup, before any weights load (log attached). The Gemma 4 checkpoint is modelopt-quantized, not compressed-tensors, and dies with the same traceback.
- Both checkpoints were last downloaded in August and their sha256s match the Hub.

# build.log (excerpts, b25)

```
#14 [builder 9/9] RUN env -u VLLM_FLASH_ATTN_SRC_DIR python3 setup.py bdist_wheel ...
#14 3127.4 WARNING 10-12 22:20:51 [__init__.py:226] Failed to import from vllm._C with ModuleNotFoundError("No module named 'vllm._C'")
#14 3127.4 INFO 10-12 22:20:51 [__init__.py:240] No platform detected, vLLM is running on UnspecifiedPlatform
#14 3301.9 creating 'dist/vllm-0.31.0rc1.dev77+ge0317b28c-cp38-abi3-linux_x86_64.whl'
...
#23 [stage-1  6/11] RUN pip install --no-cache-dir --no-deps /tmp/vllm-*.whl
#23 10.02 Successfully installed vllm-0.31.0rc1.dev77+ge0317b28c
#24 [stage-1  7/11] RUN pip install --no-cache-dir 'humming-kernels[cu13]==0.1.10' 'tilelang==0.1.10' 'compressed-tensors==0.17.0' 'xgrammar==0.2.3' ...
#24 44.18 ERROR: pip's dependency resolver does not currently take into account all the packages that are installed. This behaviour is the source of the following dependency conflicts.
#24 44.18 vllm 0.31.0rc1.dev77+ge0317b28c requires torch==2.13.0, but you have torch 2.13.0a0+nv26.06 which is incompatible.
#24 44.18 Successfully installed compressed-tensors-0.17.0 humming-kernels-0.1.10 tilelang-0.1.10 xgrammar-0.2.3
#25 [stage-1  8/11] RUN pip install --no-cache-dir --extra-index-url https://flashinfer.ai/whl/ flashinfer-python==0.6.18 ...
#25 21.77 Successfully installed flashinfer-cubin-0.6.18 flashinfer-python-0.6.18
#29 naming to docker.io/library/vllm-custom:b25 done
BUILD_SUCCESS
```

# Dockerfile (runtime stage, excerpt)

```dockerfile
FROM nvcr.io/nvidia/vllm:26.06-py3
COPY --from=builder /workspace/dist/vllm-*.whl /tmp/
RUN pip uninstall -y vllm vllm-flash-attn flashinfer-cubin flashinfer-jit-cache 2>/dev/null || true
RUN pip install --no-cache-dir --no-deps /tmp/vllm-*.whl

# transformers: base ships 5.6.0, which lacks gemma4_assistant (Gemma 4 MTP drafter).
RUN pip install --no-cache-dir 'transformers==5.12.1' && \
    python3 -c "from transformers import CONFIG_MAPPING; CONFIG_MAPPING['gemma4_assistant']"

RUN pip install --no-cache-dir \
        'humming-kernels[cu13]==0.1.10' \
        'tilelang==0.1.10' \
        'compressed-tensors==0.17.0' \
        'xgrammar==0.2.3' \
        'nvidia-cutlass-dsl[cu13]==4.6.2' 'quack-kernels==0.6.1'

RUN pip install --no-cache-dir --extra-index-url https://flashinfer.ai/whl/ \
        flashinfer-python==0.6.18 flashinfer-cubin==0.6.18 && \
    python3 -c "import inspect; from flashinfer.decode import xqa_batch_decode_with_kv_cache as f; assert 'q_cu_seq_lens' in inspect.signature(f).parameters" && \
    python3 -c "import torch; assert 'nv' in torch.__version__, f'NVIDIA torch got clobbered: {torch.__version__}'"

ENTRYPOINT ["vllm", "serve"]
```

# `git -C vllm diff b24..b25 -- requirements/common.txt requirements/cuda.txt`

```diff
--- a/requirements/common.txt
+++ b/requirements/common.txt
@@ -8,11 +8,11 @@ requests >= 2.26.0
 tqdm
 blake3
 py-cpuinfo
-transformers >= 5.10.0, < 5.20
+transformers >= 5.12.0, < 5.22
 tokenizers >= 0.22.0
 protobuf >= 6.30.0
-fastapi[standard] >= 0.115.0
+fastapi[standard] >= 0.118.0
 aiohttp >= 3.13.3
-openai >= 2.40.0
+openai >= 2.47.0
 pydantic >= 2.12.0
 prometheus_client >= 0.18.0
 pillow
@@ -28,9 +28,9 @@ lm-format-enforcer == 0.11.3
-xgrammar == 0.2.3; platform_machine == "x86_64" or platform_machine == "aarch64"
+xgrammar == 0.2.6; platform_machine == "x86_64" or platform_machine == "aarch64"
 typing_extensions >= 4.10
 filelock >= 3.16.1
 partial-json-parser
@@ -41,8 +41,8 @@ pyzmq >= 25.0.0
-mistral_common[image] >= 1.11.0
+mistral_common[image] >= 1.12.2
 opencv-python-headless >= 4.13.0
-compressed-tensors == 0.17.0 # required for compressed-tensors
+compressed-tensors == 0.19.0 # required for compressed-tensors
-depyf==0.20.0
+depyf==0.21.0
 cloudpickle
@@ -52,6 +52,6 @@ watchfiles
-anthropic >= 0.84.0
+anthropic >= 0.96.0
 model-hosting-container-standards >= 0.1.13, < 1.0.0
-mcp >= 1.22.0
+mcp >= 1.26.0
--- a/requirements/cuda.txt
+++ b/requirements/cuda.txt
@@ -4,14 +4,14 @@
 numba == 0.61.2
 ray[cgraph]>=2.48.0
 torch==2.13.0
 torchaudio==2.13.0
 torchvision==0.28.0
-tilelang==0.1.10
-humming-kernels[cu13]==0.1.10
-flashinfer-python==0.6.18
-flashinfer-cubin==0.6.18
-nvidia-cutlass-dsl[cu13]>=4.6.2a0
-quack-kernels>=0.6.1
+tilelang==0.1.12
+humming-kernels[cu13]==0.1.16
+flashinfer-python==0.7.0.post1
+flashinfer-cubin==0.7.0.post1
+nvidia-cutlass-dsl[cu13]>=4.8.0
+quack-kernels>=0.6.4
+tokenspeed-mla==2.0.3
```

# `python3 -c "import humming.dtypes as d; print([n for n in dir(d) if n.startswith('float')])"` inside vllm-custom:b25

```
['float4e2m1', 'float6e2m3', 'float6e3m2', 'float8e3m4', 'float8e4m3', 'float8e5m2']
```
