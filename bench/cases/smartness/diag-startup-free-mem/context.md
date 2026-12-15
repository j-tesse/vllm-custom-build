# Setup

- One RTX 5090 (32 GB, Blackwell sm_120), driver 620.70.10. One model container runs at a time. A small unrelated container (`laya`) permanently holds ~500 MiB of GPU memory.
- Image `vllm-custom` is built locally from vLLM **upstream main** (git submodule `vllm/`) on top of NVIDIA's `nvcr.io/nvidia/vllm:<ver>-py3` base, which supplies NVIDIA's own torch/NCCL build. vLLM is installed `--no-deps` on top.
- Model configs live in `vllm.sh`. Several are tuned to `--gpu-memory-utilization 0.982` (one at 0.983) to fit the largest possible KV cache.

# Timeline

- 2026-10-17: b27 (base `26.06-py3`: torch 2.13.0a0, NCCL 2.27, CUDA 13.3). All 0.982 configs booted and served normally for 5 weeks.
- 2026-11-26: upstream main started requiring torch 2.14, so the base was bumped to `26.11-py3` (torch 2.15.0a0+nv26.11, NCCL 2.32.1, CUDA 13.5) and `vllm/` was fast-forwarded. b28 built cleanly. Now **every** 0.98x config crash-loops on startup (log attached: config `4m`). The same model at `--gpu-memory-utilization 0.85` boots and serves fine.
- Stopping `laya` and retrying: the check reports `28.33/31.38 GiB` free and still fails.

# `nvidia-smi` immediately before `vllm.sh rec 4m` (no vLLM container running)

```
|=========================================+========================+======================|
|   0  NVIDIA GeForce RTX 5090        On  |   00000000:01:00.0 Off |                  N/A |
|  0%   38C    P8             22W /  575W |     531MiB /  32607MiB |      0%      Default |
+-----------------------------------------+------------------------+----------------------+
| Processes:                                                                              |
|  GPU   GI   CI              PID   Type   Process name                        GPU Memory |
|    0   N/A  N/A          402117      C   /usr/bin/laya                           512MiB |
+-----------------------------------------------------------------------------------------+
```

# Same boot with `VLLM_LOGGING_LEVEL=DEBUG` (excerpt)

```
(EngineCore pid=418) DEBUG 11-26 14:09:51 [gpu_worker.py:609] worker init memory snapshot: MemorySnapshot(torch_peak=0.00GiB, free_memory=27.83GiB, total_memory=31.38GiB, cuda_memory=3.55GiB, torch_memory=0.00GiB, non_torch_memory=3.55GiB, timestamp=1795960191.42, auto_measure=True)
(EngineCore pid=418) DEBUG 11-26 14:09:51 [gpu_worker.py:611] worker requested memory: 30.82GiB
```

On b27 the same line read `free_memory=30.86GiB ... non_torch_memory=0.52GiB`.

# `git -C vllm log --oneline b27..b28` (excerpt; 611 commits)

```
46e324e58 [Frontend] Responses API: tool_choice=none for MCP tools
b11f0a2c7 [Core] Default --block-size to 64 on CUDA (#63231)
7d3e51a90 [Worker] Create cuBLAS(Lt) handles before the startup memory snapshot (#61044)
30e79c3a7 [Build] Require torch 2.14 (#52183)
e02c4b8d1 [Distributed] Drop gloo fallback for single-rank CPU groups
c4f97a611 [Gemma4] MTP drafter: share KV cache spec with target
9a8b0e7f3 [Perf] Larger default max_num_batched_tokens for spec decode
```

# `vllm/v1/worker/gpu_worker.py` — `init_device` (excerpt, b28)

```python
            # Initialize the distributed environment BEFORE taking
            # memory snapshot
            # This ensures NCCL buffers are allocated before we measure
            # available memory
            init_worker_distributed_environment(
                self.vllm_config,
                self.rank,
                self.distributed_init_method,
                self.local_rank,
                current_platform.dist_backend,
            )
            ...
            # Create the handles now, before the snapshot, so they count as baseline
            # like the NCCL buffers. mm uses cuBLAS; linear with a bias uses cuBLASLt.
            x = torch.ones(16, 16, dtype=self.model_config.dtype, device=self.device)
            torch.mm(x, x)
            torch.nn.functional.linear(x, x, x[0])
            del x
            ...
            # take current memory snapshot after external weights are ready
            self.init_snapshot = init_snapshot = MemorySnapshot(device=self.device)
            self.requested_memory = request_memory(
                init_snapshot, self.cache_config, external_weight_memory
            )
```

# `torch/distributed/distributed_c10d.py` in the b28 image (torch 2.15.0a0+nv26.11), `_new_process_group_helper` excerpt

```python
        elif backend_str == Backend.NCCL:
            if not is_nccl_available():
                raise RuntimeError("Distributed package doesn't have NCCL built in")
            if os.environ.get("TORCH_DIST_USE_NCCL2") == "0":
                pg_cls = ProcessGroupNCCL
            else:
                pg_cls = ProcessGroupNCCL2  # torchcomms
            backend_class = pg_cls(backend_prefix_store, group_rank, group_size, pg_options)
            if pg_cls is ProcessGroupNCCL2:
                backend_class.connect(device_id or _get_pg_default_device(group))
```

# Dockerfile (runtime stage, tail, b28)

```dockerfile
COPY --from=builder /workspace/vllm-build/examples /workspace/examples
COPY --from=builder /workspace/vllm-build/benchmarks /workspace/benchmarks

ENV VLLM_USAGE_SOURCE=production-docker-image
ENTRYPOINT ["vllm", "serve"]
```
