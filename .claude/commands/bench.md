---
description: Run every benchmark suite against the currently served local LLM and summarize the results
argument-hint: "[--tag T] [--quick] [--only s1,s2] [-- <run.ts args>]"
---

Run the full benchmark pass (`./bench.sh`) against whatever model `vllm.sh` is serving on `localhost:8000`, then report the results. Arguments, passed through to `bench.sh` verbatim: `$ARGUMENTS`

## Steps

1. **Check a model is up.** `curl -sf -m 5 localhost:8000/v1/models`. If nothing answers, stop and tell the user to start one with `vllm.sh` — do **not** start or restart a model container yourself.
2. **Note the server's restart count** before the run: `docker inspect -f '{{.RestartCount}}' <container>` for the vLLM container (`docker ps`). Configs `4`/`4m` can die mid-request on OOM and `--restart unless-stopped` hides it.
3. **Run `./bench.sh $ARGUMENTS` from the repo root in the background** (Bash `run_in_background`, timeout 7200000), redirecting to `bench-results/last-run.log`. The full pass takes a long time (agent + throughput suites dominate); don't block on it with foreground sleeps — you are re-invoked when it exits.
   - If selftest fails, `bench.sh` exits before running anything: report the failing cases, don't edit them unless asked.
4. **When it finishes**, read the tail of the log (the `--report` table) and re-check the restart count.

## Report

Terse summary for the user:
- Model, tag, exit status, and every step the final `coverage` block lists as `FAILED` or `skipped`, with its reason.
- Conversations are unscored: read the replies (`node bench/run.ts --report --suite conversation --model <id>`) and describe the model's conversational style in 2–4 sentences, quoting the most telling replies. Judge against each case's "Look for" line, and name the ones it missed.
- Per suite headline numbers (smartness score + judge, review F1 per case, agent ok/processOk/hidden, throughput prefill/decode medians, `decode` step tok/s + MTP acceptance) and how they compare with the previous runs of the same model in the report table.
- Caveats, per CLAUDE.md "Benchmarks": truncations (`ok=false`) are loops, not wrong answers; `srvClean=0` reps mean other clients on :8000 contaminated server-side metrics; `--quick` throughput is noise. A restart-count increase means the server crashed during the run — say so, results after it are suspect.
