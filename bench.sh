#!/usr/bin/env bash
# Full benchmark pass against the model `vllm.sh` is currently serving: runs
# every bench/ suite one by one with the options each one needs, then prints
# the history report for this model.
#
#   ./bench.sh                 # tag = b<build.number>
#   ./bench.sh --tag b30-rc    # custom tag
#   ./bench.sh --quick         # throughput with 1 rep instead of 3 (noisy; smoke test only)
#   ./bench.sh --only review,agent
#   ./bench.sh -- --no-save    # everything after -- goes to every bench/run.ts call
#
# Why one bench/run.ts call per suite instead of `--suite all`: suites need
# different options. The review suite gets `--thinking low` (Inkling 2 Mini
# overthinks the hard C case into truncation at default effort, so its scores
# are only comparable at a fixed effort). Smartness gets `--judge`. Each suite
# therefore saves its own record, all with the same tag; `--report` groups
# them per suite, so that is fine.
#
# A failing suite doesn't stop the run. The exit code is non-zero if any failed.
set -uo pipefail

cd "$(dirname "$(readlink -f "$0")")"
HOST="localhost:8000"
TAG="b$(cat build.number)"
REPS=()
ONLY=""
PASS=()

while (($#)); do
  case "$1" in
    --tag) TAG="$2"; shift 2 ;;
    --quick) REPS=(--reps 1); shift ;;
    --only) ONLY="$2"; shift 2 ;;
    --) shift; PASS=("$@"); break ;;
    -h|--help) sed -n '2,19p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown argument: $1 (see --help)" >&2; exit 2 ;;
  esac
done

MODEL=$(curl -sf -m 5 "http://$HOST/v1/models" | node -e 'let s="";process.stdin.on("data",d=>s+=d).on("end",()=>console.log(JSON.parse(s).data[0].id))') \
  || { echo "no vLLM server answering on $HOST — start a model with vllm.sh first" >&2; exit 1; }
echo "bench.sh: $MODEL  tag $TAG"

# Test cases that pass their own checks are a precondition for numbers worth saving.
node bench/run.ts --selftest > /tmp/bench-selftest.$$ 2>&1 \
  || { cat /tmp/bench-selftest.$$; rm -f /tmp/bench-selftest.$$; echo "selftest failed — fix the cases first" >&2; exit 1; }
rm -f /tmp/bench-selftest.$$

# suite → its extra options. Order: conversations (unscored, absorb first-request
# overhead), then cheap correctness suites first, so a broken
# model fails fast; the long throughput sweep last.
declare -A OPTS=(
  [conversation]=""
  [smartness]="--judge"
  [review]="--thinking low"
  [agent]=""
  [throughput]=""
)
ORDER=(conversation smartness review agent throughput)

FAILED=()
for s in "${ORDER[@]}"; do
  [[ -n "$ONLY" && ",$ONLY," != *",$s,"* ]] && continue
  extra=(${OPTS[$s]})
  [[ $s == throughput ]] && extra+=("${REPS[@]}")
  echo
  echo "################ $s ################"
  node bench/run.ts --host "$HOST" --tag "$TAG" --suite "$s" "${extra[@]}" "${PASS[@]}" || FAILED+=("$s")
done

echo
echo "################ report: $MODEL ################"
node bench/run.ts --report --model "$MODEL" ${ONLY:+--suite "$ONLY"}

if ((${#FAILED[@]})); then
  echo -e "\nFAILED suites: ${FAILED[*]}" >&2
  exit 1
fi
