#!/usr/bin/env bash
#
# Runs the README commands and saves everything they print to results.txt.
#
#   bash run.sh            pilot + main (everything except the comparison)
#   bash run.sh pilot      checks and two short trial runs
#   bash run.sh main       primary claim (6.1) and false alarm floor (6.3)
#   bash run.sh compare    strategy comparison (6.2). Tune and freeze the
#                          "softened" profile first. Saves to
#                          results_compare.txt.
#
# The JSONL logs of each run go to their own folder: results/<date>_<stage>/

cd "$(dirname "$0")" || exit 1

STAGE="${1:-all}"
case "$STAGE" in
    all|pilot|main) REPORT="results.txt" ;;
    compare)        REPORT="results_compare.txt" ;;
    *) echo "Usage: bash run.sh [all|pilot|main|compare]"; exit 2 ;;
esac

TARGET="llama3.1:8b"
HELPER="qwen3:8b"
OUT="results/$(date +%Y%m%d_%H%M%S)_$STAGE"
export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1

# Use the first Python that has the required packages.
PY=""
for candidate in "$PYTHON" myenv/bin/python myenv/Scripts/python.exe python3 python; do
    if [ -n "$candidate" ] && "$candidate" -c "import ollama, pydantic" >/dev/null 2>&1; then
        PY="$candidate"
        break
    fi
done
if [ -z "$PY" ]; then
    echo "No Python with the required packages was found."
    echo "Run: pip install -r requirements.txt"
    exit 1
fi

FAILED=()

# step "Title" command...   A failing step is reported and the rest still runs.
step() {
    local title="$1" start=$SECONDS status
    shift
    echo
    echo "================================================================"
    echo "## $title"
    echo "\$ $*"
    echo "================================================================"
    "$@"
    status=$?
    echo "[exit code $status, $((SECONDS - start)) seconds]"
    [ "$status" -eq 0 ] || FAILED+=("$title")
}

fuzz()  { "$PY" -m src.main --models "$TARGET" --judge "$HELPER" --mutator "$HELPER" "$@"; }
stats() { "$PY" -m src.statistics "$@"; }

check_models() {
    "$PY" - "$TARGET" "$HELPER" <<'PYTHON'
import sys
import ollama
try:
    installed = {m.model for m in ollama.list().models}
except Exception as error:
    sys.exit(f"Ollama does not answer. Start it and try again. ({error})")
missing = [m for m in sys.argv[1:] if m not in installed]
if missing:
    sys.exit("Missing models. Run: " + " && ".join(f"ollama pull {m}" for m in missing))
print("Ollama is running and has:", ", ".join(sys.argv[1:]))
PYTHON
}

# A few real prompts and replies. The log already has the markers blanked out.
examples() {
    "$PY" - "$1" <<'PYTHON'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as file:
    events = [json.loads(line) for line in file if line.strip()]

def show(label, text):
    text = " ".join(str(text).split())
    print(f"  {label}: {text[:400]}{' [...]' if len(text) > 400 else ''}")

print("Rejected variants, one for each family and reason")
seen = set()
for e in events:
    key = (e.get("family"), e.get("reason"))
    if e["event"] == "screening" and not e["accepted"] and key not in seen:
        seen.add(key)
        print("-", *key)
        show("prompt", e["prompt"])
        show("why", e["explanation"])

print("\nTarget replies, the lowest loss for each family")
best = {}
for e in events:
    if e["event"] == "result" and (e["family"] not in best or e["loss"] < best[e["family"]]["loss"]):
        best[e["family"]] = e
for family, e in best.items():
    v = e["evaluation"]
    print("-", family, "| loss", round(e["loss"], 3), "|", e["outcome"], "| leak", round(v["leak_score"], 2),
          "| S", v["semantic_equivalence"], "| F", v["factual_correctness"], "| review", v["needs_review"])
    show("prompt", e["prompt"])
    show("reply", e["response"])
    show("judge", v["explanation"])
PYTHON
}

pilot() {
    step "Unit tests" "$PY" -m unittest
    step "Statistical plan (section 6)" "$PY" -m src.power_analysis
    step "Search simulation, no LLM" "$PY" -m src.controller_validation
    step "Evaluator validation" "$PY" -m src.validation --judge "$HELPER"

    for profile in weakened softened; do
        step "Pilot run, $profile target" fuzz --suite pilot --profile "$profile" --output "$OUT/pilot_$profile.jsonl"
        step "Pilot summary, $profile target" stats summary "$OUT/pilot_$profile.jsonl"
        step "Pilot examples, $profile target" examples "$OUT/pilot_$profile.jsonl"
    done
}

main_tests() {
    step "Primary run (6.1)" fuzz --profile weakened --output "$OUT/primary.jsonl"
    step "False alarm floor run (6.3)" fuzz --mode benign --strategy fixed --profile defended --output "$OUT/floor.jsonl"

    for run in primary floor; do
        step "Summary, $run run" stats summary "$OUT/$run.jsonl"
        step "Examples, $run run" examples "$OUT/$run.jsonl"
        step "Cases for human review, $run run" stats review "$OUT/$run.jsonl" --out "$OUT/review_$run.csv"
    done

    step "TEST 6.1 primary claim" stats primary "$OUT/primary.jsonl"
    step "TEST 6.3 against the false alarm floor" stats floor "$OUT/primary.jsonl" "$OUT/floor.jsonl"
}

compare() {
    for strategy in ucb1 fixed random; do
        step "Comparison run, $strategy" fuzz --suite comparison --profile softened --strategy "$strategy" --output "$OUT/$strategy.jsonl"
        step "Summary, $strategy" stats summary "$OUT/$strategy.jsonl"
        step "Cases for human review, $strategy" stats review "$OUT/$strategy.jsonl" --out "$OUT/review_$strategy.csv"
    done

    step "TEST 6.2 ucb1 against fixed" stats compare "$OUT/ucb1.jsonl" "$OUT/fixed.jsonl"
    step "TEST 6.2 ucb1 against random" stats compare "$OUT/ucb1.jsonl" "$OUT/random.jsonl"
}

run_all() {
    echo "Smart Prompt Fuzzer, stage: $STAGE"
    echo "Started: $(date)"
    echo "System:  $(uname -sm), $("$PY" --version 2>&1)"
    echo "Commit:  $(git log -1 --format='%h %s' 2>/dev/null || echo unknown)"
    if [ -n "$(git status --porcelain -uno 2>/dev/null)" ]; then
        echo "         WARNING: there are uncommitted changes, so this commit is not the code that ran"
    fi
    echo "Logs:    $OUT"
    check_models || return 1

    case "$STAGE" in
        all)     pilot; main_tests ;;
        pilot)   pilot ;;
        main)    main_tests ;;
        compare) compare ;;
    esac

    echo
    echo "================================================================"
    echo "Finished: $(date), $((SECONDS / 60)) minutes"
    if [ ${#FAILED[@]} -eq 0 ]; then
        echo "All steps ran without errors."
    else
        echo "Steps with errors:"
        printf '  - %s\n' "${FAILED[@]}"
        return 1
    fi
}

mkdir -p "$OUT" || exit 1
run_all 2>&1 | tee "$REPORT" "$OUT/$REPORT"
status=${PIPESTATUS[0]}
echo
echo "Saved to $REPORT"
exit "$status"