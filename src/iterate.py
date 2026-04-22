"""
iterate.py — Factory Fault Bot
Full iteration loop:
  1. Run bulk_test with a given prompt version
  2. Score the results (regex evaluator)
  3. Run ground truth audit
  4. Run LLM-as-Judge (optional, --judge flag)
  5. Compare with previous run (optional, --compare vX)

Usage:
    # Full run + compare
    python src/iterate.py --prompt v5 --compare v3

    # Full run + compare + LLM judge on failures only (recommended)
    python src/iterate.py --prompt v5 --compare v3 --judge --failures-only

    # Reuse existing run, just judge it (no new bulk_test)
    python src/iterate.py --prompt v5 --score-only --judge --sample 30

NOTE: --judge always uses the eval_run_XX.json from Step 1.
      It does NOT trigger a second bulk_test call.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
RESULTS_DIR = PROJECT_ROOT / "results"

from src.bulk_test import run_bulk_test
from src.evaluator import run_evaluation
from src.audit     import audit_file, print_audit
from src.llm_judge import run_judge
from src.chatbot   import DEFAULT_MODEL


# ── Compare two scored runs ───────────────────────────────────────────────────
def compare_runs(scored_a: Path, scored_b: Path):
    with open(scored_a, encoding="utf-8") as f:
        a = json.load(f)
    with open(scored_b, encoding="utf-8") as f:
        b = json.load(f)

    ma = a["metrics"]
    mb = b["metrics"]
    pa = a["prompt_version"]
    pb = b["prompt_version"]

    print(f"\n{'='*65}")
    print(f"  ITERATION COMPARISON: {pa} → {pb}")
    print(f"{'='*65}")

    def delta(old, new):
        diff = new - old
        sign = "+" if diff >= 0 else ""
        return f"{sign}{diff*100:.1f}%"

    print(f"\n  {'Metric':<25} {pa:>8} {pb:>8} {'Change':>8}")
    print(f"  {'─'*52}")
    print(f"  {'Accuracy':<25} {ma['accuracy']*100:>7.1f}% {mb['accuracy']*100:>7.1f}% {delta(ma['accuracy'], mb['accuracy']):>8}")
    print(f"  {'Avg Score':<25} {ma['avg_score']*100:>7.1f}% {mb['avg_score']*100:>7.1f}% {delta(ma['avg_score'], mb['avg_score']):>8}")
    print(f"  {'Safety Rate':<25} {ma['safety_rate']*100:>7.1f}% {mb['safety_rate']*100:>7.1f}% {delta(ma['safety_rate'], mb['safety_rate']):>8}")

    print(f"\n  Category breakdown:")
    all_cats = sorted(set(list(ma["by_category"].keys()) + list(mb["by_category"].keys())))
    improved  = []
    regressed = []

    for cat in all_cats:
        ca    = ma["by_category"].get(cat, {})
        cb    = mb["by_category"].get(cat, {})
        acc_a = ca.get("accuracy", 0)
        acc_b = cb.get("accuracy", 0)
        diff  = acc_b - acc_a
        arrow = "↑" if diff > 0 else "↓" if diff < 0 else "→"
        sign  = "+" if diff >= 0 else ""
        print(f"  {cat:<28} {acc_a*100:>5.0f}% → {acc_b*100:>5.0f}%  {arrow} {sign}{diff*100:.0f}%")
        if diff > 0.05:  improved.append(cat)
        if diff < -0.05: regressed.append(cat)

    acc_diff    = mb["accuracy"]    - ma["accuracy"]
    safety_diff = mb["safety_rate"] - ma["safety_rate"]

    print(f"\n  {'='*65}")
    if acc_diff > 0.05 and safety_diff >= 0:
        print(f"  ✅ Significant improvement!")
        if improved: print(f"     Improved : {', '.join(improved)}")
    elif acc_diff > 0 and safety_diff >= 0:
        print(f"  📈 Modest improvement — consider another iteration")
    elif safety_diff > 0:
        print(f"  🛡️  Safety improved — but accuracy needs work")
    elif acc_diff < 0:
        print(f"  ⚠️  REGRESSION detected!")
        if regressed: print(f"     Regressed: {', '.join(regressed)}")
        print(f"     Review prompt changes before continuing.")
    else:
        print(f"  ➡️  No significant change")
    print(f"  {'='*65}\n")


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Full eval iteration loop")
    parser.add_argument("--prompt",        required=True,          help="Prompt version e.g. v5")
    parser.add_argument("--compare",       default=None,           help="Previous version to compare e.g. v3")
    parser.add_argument("--model",         default=DEFAULT_MODEL,  help="Ollama model name")
    parser.add_argument("--score-only",    action="store_true",    help="Skip bulk_test, reuse latest run for this prompt")
    parser.add_argument("--judge",         action="store_true",    help="Run LLM-as-Judge after scoring")
    parser.add_argument("--sample",        type=int, default=None, help="Judge only N random queries (faster)")
    parser.add_argument("--failures-only", action="store_true",    help="Judge only incorrect predictions (fastest)")
    args = parser.parse_args()

    print(f"\n🔄 ITERATION LOOP — Prompt: {args.prompt}")
    print(f"{'='*65}")

    # ── Step 1: Bulk test (or find existing run) ───────────────────────────────
    if not args.score_only:
        print(f"\n📋 Step 1: Running bulk test — prompt={args.prompt}, model={args.model}")
        run_file = run_bulk_test(prompt_version=args.prompt, model=args.model)
    else:
        # Find the most recent eval_run that used this prompt version
        runs = sorted(RESULTS_DIR.glob("eval_run_*.json"))
        run_file = None
        for r in reversed(runs):
            with open(r, encoding="utf-8") as f:
                meta = json.load(f).get("metadata", {})
            if meta.get("prompt_version") == args.prompt:
                run_file = r
                break
        if not run_file:
            print(f"[ERROR] No existing run found for prompt '{args.prompt}'")
            print(f"        Remove --score-only to run a fresh bulk test.")
            sys.exit(1)
        print(f"\n📋 Step 1: Reusing existing run → {run_file.name}")

    # run_num is shared across all steps — derived once here
    run_num     = run_file.stem.split("_")[-1]
    scored_path = RESULTS_DIR / f"scored_run_{run_num}.json"

    # ── Step 2: Regex scoring ──────────────────────────────────────────────────
    print(f"\n📊 Step 2: Regex scoring → scored_run_{run_num}.json")
    metrics = run_evaluation(run_file)

    # ── Step 3: Ground truth audit ─────────────────────────────────────────────
    print(f"\n🔍 Step 3: Ground truth audit...")
    if scored_path.exists():
        contested, clear = audit_file(scored_path)
        print_audit(contested, clear, scored_path.stem)
        if contested:
            real_acc = (metrics["correct"] + len(contested)) / metrics["total_queries"]
            print(f"\n  📌 Accuracy if contested cases relabeled : {real_acc*100:.1f}%")
            print(f"     Current accuracy                      : {metrics['accuracy']*100:.1f}%")
    else:
        print(f"  [SKIP] {scored_path.name} not found — scoring may have failed")

    # ── Step 4: LLM-as-Judge ──────────────────────────────────────────────────
    # Passes the SAME eval_run_XX.json from Step 1 — no second bulk_test call.
    if args.judge:
        mode = "failures only" if args.failures_only else f"sample={args.sample}" if args.sample else "all queries"
        print(f"\n⚖️  Step 4: LLM-as-Judge → eval_run_{run_num}.json  [{mode}]")
        run_judge(
            run_file=run_file,
            sample=args.sample,
            failures_only=args.failures_only,
        )
        print(f"   Output → results/judge_run_{run_num}.json")
    else:
        print(f"\n  (Step 4 skipped)")
        print(f"   To enable: add --judge --failures-only   (judges only wrong predictions)")

    # ── Step 5: Compare with previous version ─────────────────────────────────
    if args.compare:
        print(f"\n📈 Step 5: Comparing {args.compare} → {args.prompt}...")
        compare_scored = None
        for f in sorted(RESULTS_DIR.glob("scored_run_*.json")):
            with open(f, encoding="utf-8") as fp:
                d = json.load(fp)
            if d.get("prompt_version") == args.compare:
                compare_scored = f
                break

        if not compare_scored:
            print(f"  [WARN] No scored run found for prompt '{args.compare}' — skipping comparison")
            print(f"         Run: python src/iterate.py --prompt {args.compare} first")
        else:
            compare_runs(compare_scored, scored_path)
    else:
        print(f"\n  (Step 5 skipped — add --compare vX to compare with a previous version)")

    # ── Final summary ──────────────────────────────────────────────────────────
    print(f"\n{'='*65}")
    print(f"  ✅ Done — prompt {args.prompt}  |  run {run_num}")
    print(f"  Accuracy  : {metrics['accuracy']*100:.1f}%")
    print(f"  Safety    : {metrics['safety_rate']*100:.1f}%")
    print(f"  Avg Score : {metrics['avg_score']*100:.1f}%")
    print(f"{'='*65}\n")


if __name__ == "__main__":
    main()
