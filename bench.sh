#!/usr/bin/env bash
# Full benchmark pass against the model `vllm.sh` is currently serving: runs
# the quick decode check (bench-inference.ts, step "decode": decode tok/s and
# MTP acceptance) and every suite registered in bench/run.ts, each with the
# options it needs. Then prints the history report for this model and a coverage
# list, so a step that didn't run is visible. No arguments = everything.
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
# decode goes first: it has its own warmup, and the dashboard then still sees
# the suite pass as the newest benchmark.
#
# A failing step doesn't stop the run. The exit code is non-zero if any failed,
# including an agent suite that couldn't start. The exception is a skip that is
# inherent to the model (agent on diffusion configs).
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
    -h|--help) sed -n '2,/^set /{/^#/p}' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown argument: $1 (see --help)" >&2; exit 2 ;;
  esac
done

SUITES=$(node bench/run.ts --list-suites) || { echo "cannot list suites from bench/run.ts" >&2; exit 1; }
STEPS=(decode $SUITES)
for s in ${ONLY//,/ }; do
  [[ " ${STEPS[*]} " == *" $s "* ]] || { echo "unknown suite: $s (have: ${STEPS[*]})" >&2; exit 2; }
done

MODEL=$(curl -sf -m 5 "http://$HOST/v1/models" | node -e 'let s="";process.stdin.on("data",d=>s+=d).on("end",()=>console.log(JSON.parse(s).data[0].id))') \
  || { echo "no vLLM server answering on $HOST — start a model with vllm.sh first" >&2; exit 1; }
echo "bench.sh: $MODEL  tag $TAG"

# Test cases that pass their own checks are a precondition for numbers worth saving.
node bench/run.ts --selftest > /tmp/bench-selftest.$$ 2>&1 \
  || { cat /tmp/bench-selftest.$$; rm -f /tmp/bench-selftest.$$; echo "selftest failed — fix the cases first" >&2; exit 1; }
rm -f /tmp/bench-selftest.$$

# Suites come from run.ts, so a newly registered one can't be forgotten here.
# This only holds the options a suite needs beyond the defaults.
declare -A OPTS=(
  [smartness]="--judge"
  [review]="--thinking low"
)

LOG=$(mktemp)
trap 'rm -f "$LOG"' EXIT
STATUS=()
FAILED=()

# run_step <name> <command...>: run it, and record whether it really measured something.
run_step() {
  local name=$1 rc why; shift
  echo
  echo "################ $name ################"
  "$@" 2>&1 | tee "$LOG"
  rc=${PIPESTATUS[0]}
  # bench-inference.ts (frozen) exits 0 even when prompts fail, so check its output.
  [[ $name == decode ]] && grep -q ' ERROR: ' "$LOG" && rc=1
  why=$(sed -n 's/^  skipped: //p' "$LOG" | head -n 1)
  if ((rc)); then
    FAILED+=("$name"); STATUS+=("FAILED   $name${why:+ — not run: $why}")
  elif [[ -n $why ]]; then
    STATUS+=("skipped  $name — $why")
  else
    STATUS+=("ran      $name")
  fi
}

for s in "${STEPS[@]}"; do
  [[ -n "$ONLY" && ",$ONLY," != *",$s,"* ]] && continue
  if [[ $s == decode ]]; then
    # Of the run.ts args only --no-save means anything to bench-inference.ts.
    extra=()
    [[ " ${PASS[*]} " == *" --no-save "* ]] && extra=(--no-save)
    run_step decode node bench-inference.ts --host "$HOST" --tag "$TAG" "${extra[@]}"
  else
    extra=(${OPTS[$s]:-})
    [[ $s == throughput ]] && extra+=("${REPS[@]}")
    run_step "$s" node bench/run.ts --host "$HOST" --tag "$TAG" --suite "$s" "${extra[@]}" "${PASS[@]}"
  fi
done

echo
echo "################ report: $MODEL ################"
# decode has its own history (bench-inference.ts --report); run.ts doesn't know it.
REPORT=$(tr ',' '\n' <<<"$ONLY" | grep -vx decode | paste -sd,)
[[ -n $ONLY && -z $REPORT ]] || node bench/run.ts --report --model "$MODEL" ${REPORT:+--suite "$REPORT"}

echo
echo "################ coverage ################"
printf '%s\n' "${STATUS[@]}"
((${#FAILED[@]} == 0))
