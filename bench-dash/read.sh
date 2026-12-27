#!/usr/bin/env bash
# Prints the dashboard's data (one JSON document) to stdout. Runs with cwd = this folder.
# Sources: ../bench-results/suite.jsonl (bench/run.ts, via bench.sh) and
#          ../bench-results/bench.jsonl (bench-inference.ts, quick decode history).
# The unit of comparison is a benchmark (one pass), not a model. "benches" lists them newest first:
#   full  = one bench.sh pass; it writes one suite.jsonl record per suite, regrouped here
#   quick = one bench-inference.ts run
# All per-suite data is keyed by bench id. "running" = model served on :8000 (null if unreachable);
# output is cached by config.json "watch", so it is as of the last bench write.
set -euo pipefail
exec python3 -I - ../bench-results/suite.jsonl ../bench-results/bench.jsonl <<'PY'
import json, sys, urllib.request, statistics as st
from collections import defaultdict

suite_path, quick_path = sys.argv[1], sys.argv[2]

def load(p):
    out = []
    try:
        with open(p) as f:
            for i, line in enumerate(f):
                line = line.strip()
                if not line: continue
                try: out.append(json.loads(line))
                except Exception as e: print(f"{p}:{i+1}: skipped ({e})", file=sys.stderr)
    except FileNotFoundError:
        pass
    return out

def mean(xs):
    xs = [x for x in xs if isinstance(x, (int, float))]
    return st.fmean(xs) if xs else None

def med(xs):
    xs = [x for x in xs if isinstance(x, (int, float))]
    return st.median(xs) if xs else None

recs = load(suite_path)
quick = load(quick_path)
if not recs and not quick:
    sys.exit("no benchmark records found in ../bench-results/")

recs.sort(key=lambda r: r.get("ts", ""))
# same id the benchmarks record: bench/ and bench.sh also use /v1/models data[0].id
running = None
try:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open("http://localhost:8000/v1/models", timeout=2) as f:
        running = json.load(f)["data"][0]["id"]
except Exception as e:
    print(f"running model unknown: {e}", file=sys.stderr)

# Regroup records into passes. There is no pass id in the data, so a new pass starts when the model,
# tag or server version changes, the suite order (ORDER) doesn't advance, or 2 h go by.
from datetime import datetime
# Keep in sync with SUITES in bench/run.ts: a suite missing here ranks as 0 and splits its pass in two.
ORDER = ["conversation", "smartness", "review", "agent", "throughput"]
when = lambda r: datetime.fromisoformat(r["ts"].replace("Z", "+00:00"))
rank = lambda r: [ORDER.index(x) for x in r.get("suites", []) if x in ORDER] or [0]
passes = []
for r in recs:
    prev = passes[-1][-1] if passes else None
    if (prev and all(prev.get(k) == r.get(k) for k in ("model", "tag", "serverVersion"))
            and min(rank(r)) > max(rank(prev)) and (when(r) - when(prev)).total_seconds() < 7200):
        passes[-1].append(r)
    else:
        passes.append([r])

latest = {}           # (bench id, suite) -> record
benches = []
for rs in passes:
    bid = f'full|{rs[0]["model"]}|{rs[0]["ts"]}'
    for r in rs:
        for x in r.get("suites", []): latest[(bid, x)] = r
    benches.append({"id": bid, "kind": "full", "model": rs[0]["model"], "ts": rs[-1]["ts"], "tag": rs[0].get("tag"),
                    "serverVersion": rs[0].get("serverVersion"),
                    # levels that render the same prompt are grouped (bench/lib/effort.ts); None = not recorded or not probeable
                    "levels": next((r["reasoningLevels"] for r in reversed(rs) if r.get("reasoningLevels")), None),
                    "suites": [x for r in rs for x in r.get("suites", [])]})
for q in quick:
    q["_id"] = f'quick|{q.get("model")}|{q.get("ts")}'
    benches.append({"id": q["_id"], "kind": "quick", "model": q.get("model"), "ts": q.get("ts") or "", "tag": q.get("tag"), "maxTokens": q.get("maxTokens"),
                    "serverVersion": q.get("serverVersion"), "suites": ["quick decode"]})
benches.sort(key=lambda b: b["ts"], reverse=True)
ids = [b["id"] for b in benches if b["kind"] == "full"]

# reasoning effort sent; "" = the model's own default. Mirrors effortOf() in bench/lib/record.ts
def effort_of(r, suite):
    if r.get("effort") is not None: return r["effort"].get(suite) or ""
    return (r.get("args") or {}).get("thinking") or "" if suite in ("conversation", "review", "agent") else ""

def scen_rows(r, suite):
    g = defaultdict(list)
    for x in r.get("results", []):
        if x.get("suite") == suite: g[x["scenario"]].append(x)
    return g

suites = {}
for s in ["smartness", "review", "agent"]:
    by_bench = {}
    scen_names = []
    for m in ids:
        r = latest.get((m, s))
        if not r: continue
        g = scen_rows(r, s)
        scen = {}
        for name, xs in g.items():
            if name not in scen_names: scen_names.append(name)
            M = lambda k: mean([x.get("metrics", {}).get(k) for x in xs])
            row = {"n": len(xs),
                   "score": mean([x.get("score") for x in xs]),
                   "okRate": mean([1 if x.get("ok") else 0 for x in xs]),
                   "truncated": sum(1 for x in xs if (x.get("details") or {}).get("finishReason") == "length"),
                   "wallSec": M("wallSec")}
            if s == "smartness":
                row.update(judge=M("judgeScore"), tokens=M("completionTokens"))
            elif s == "review":
                row.update(recall=M("recall"), precision=M("precision"), fp=M("falsePositives"), tokens=M("completionTokens"))
            else:
                row.update(processOk=M("processOk"), toolCalls=M("toolCalls"), toolErrors=M("toolErrors"),
                           outputTokens=M("outputTokens"),
                           hiddenPassed=M("hiddenPassed"), hiddenTotal=M("hiddenTotal"))
            scen[name] = row
        by_bench[m] = {"ts": r["ts"], "tag": r.get("tag"),
                       "thinking": effort_of(r, s),
                       "summary": (r.get("summary") or {}).get(s), "scen": scen}
    suites[s] = {"scenarios": sorted(scen_names), "byBench": by_bench}

# conversations: unscored, so the page gets the replies themselves. Prompts are deduplicated across runs;
# a reply points at the wording it answered ("prompt"), so edited cases stay distinguishable.
# Reasoning text is left out (large); its token count is kept.
conv = {"scenarios": [], "prompts": [], "byBench": {}}
prompt_idx = {}
for m in reversed(ids):  # oldest first: a higher prompt index is a newer wording
    r = latest.get((m, "conversation"))
    if not r: continue
    scen = {}
    for name, xs in scen_rows(r, "conversation").items():
        if name not in conv["scenarios"]: conv["scenarios"].append(name)
        rows = []
        for x in xs:
            d, M = x.get("details") or {}, x.get("metrics") or {}
            p = None
            if d.get("messages"):
                key = json.dumps([name, d["messages"]])
                if key not in prompt_idx:
                    prompt_idx[key] = len(conv["prompts"])
                    conv["prompts"].append({"scenario": name, "messages": d["messages"]})
                p = prompt_idx[key]
                conv["prompts"][p].update(title=d.get("title"), probes=d.get("probes"))
            rt, ct, resp = M.get("reasoningTokens"), M.get("completionTokens"), M.get("responseTokens")
            if resp is None and rt is not None and ct is not None: resp = max(0, ct - rt)  # runs saved before it was stored
            rows.append({"prompt": p, "answer": d.get("answer") or "", "error": x.get("error"), "ok": bool(x.get("ok")),
                         "truncated": d.get("finishReason") == "length", "words": M.get("words"),
                         "reasoningTokens": rt, "responseTokens": resp, "wallSec": M.get("wallSec")})
        scen[name] = rows
    conv["byBench"][m] = {"ts": r["ts"], "tag": r.get("tag"),
                          "thinking": effort_of(r, "conversation"), "scen": scen}
conv["scenarios"].sort()

# throughput: medians per scenario
tp = {"scenarios": [], "byBench": {}}
order = lambda n: (int(n.split("-")[0][1:].replace("k", "000")), int(n.split("-o")[1]))
for m in ids:
    r = latest.get((m, "throughput"))
    if not r: continue
    g = scen_rows(r, "throughput")
    scen = {}
    for name, xs in g.items():
        if name not in tp["scenarios"]: tp["scenarios"].append(name)
        M = lambda k: med([x.get("metrics", {}).get(k) for x in xs])
        scen[name] = {"n": len(xs), "decodeTps": M("decodeTps"), "prefillTps": M("prefillTps"),
                      "srvPrefillTps": M("srvPrefillTps"), "srvDecodeTps": M("srvDecodeTps"),
                      "ttft": M("ttft"), "itlP50Ms": M("itlP50Ms"), "itlP99Ms": M("itlP99Ms"),
                      "acceptLen": M("acceptLen"), "promptTokens": M("promptTokens"),
                      "srvClean": mean([x.get("metrics", {}).get("srvClean") for x in xs])}
        nominal = order(name)[0]
        pt = scen[name]["promptTokens"]
        # the server saw far fewer prompt tokens than the scenario sends -> prefill figures are meaningless
        scen[name]["promptValid"] = not (pt is not None and nominal >= 1000 and pt < 0.5 * nominal)
    # one truncated size means the server isn't seeing our prompts at all -> distrust every size
    if any(not c["promptValid"] for c in scen.values()):
        for c in scen.values(): c["promptValid"] = False
    tp["byBench"][m] = {"ts": r["ts"], "tag": r.get("tag"), "scen": scen}
try: tp["scenarios"].sort(key=order)
except Exception: tp["scenarios"].sort()

# Quick runs join the decode data as their own scenarios, one per prompt, so they compare with other quick
# runs but never with bench.sh sizes. maxTokens varies (256/1024); the page notes a mismatch. Diffusion models have no per-token decode: total tok/s, separate name.
quick_scen = []
for q in quick:
    scen = {}
    for x in q.get("results") or []:
        dec = x.get("decodeTps")
        name = str(x.get("label")) + ("" if dec is not None else " (total)")
        if name not in quick_scen: quick_scen.append(name)
        scen[name] = {"n": 1, "quick": True, "decodeTps": dec if dec is not None else x.get("totalTps"),
                      "ttft": x.get("ttft"), "promptValid": True,
                      "acceptLen": (q.get("spec") or {}).get("acceptLen")}
    tp["byBench"][q["_id"]] = {"ts": q.get("ts"), "tag": q.get("tag"), "scen": scen}
tp["scenarios"] += quick_scen

# quick decode history per model (bench-inference.ts)
qm = defaultdict(list)
for q in quick:
    a = q.get("aggregate") or {}
    qm[q.get("model")].append({"ts": q.get("ts"), "tag": q.get("tag"),
                               "decode": a.get("decodeTpsMedian") if a.get("decodeTpsMedian") is not None else a.get("totalTpsMedian"),
                               "decodeIsTotal": a.get("decodeTpsMedian") is None and a.get("totalTpsMedian") is not None, "ttft": a.get("ttftMedian"),
                               "acceptLen": (q.get("spec") or {}).get("acceptLen")})
quick_out = []
for m, pts in qm.items():
    pts.sort(key=lambda p: p["ts"] or "")
    dec = [p["decode"] for p in pts if p["decode"] is not None]
    quick_out.append({"model": m, "runs": len(pts), "lastTs": pts[-1]["ts"],
                      "latestDecode": pts[-1]["decode"], "bestDecode": max(dec) if dec else None,
                      "medianDecode": med(dec), "latestTtft": pts[-1]["ttft"],
                      "decodeIsTotal": any(p.get("decodeIsTotal") for p in pts),
                      "acceptLen": med([p["acceptLen"] for p in pts]), "points": pts})
quick_out.sort(key=lambda q: -(q["medianDecode"] or 0))

json.dump({"running": running, "benches": benches, "suites": suites, "conversation": conv, "throughput": tp, "quick": quick_out},
          sys.stdout, separators=(",", ":"))
PY
