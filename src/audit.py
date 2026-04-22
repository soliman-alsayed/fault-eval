"""
audit.py — Factory Fault Bot
Ground Truth Audit Tool

Finds contested cases where the model's prediction is arguably correct
and the ground truth label may need review.

Contested = wrong prediction BUT both GT and predicted are in the same
"confusion zone" (e.g. INVESTIGATE vs CLARIFY vs EDUCATE — all low-stakes).

Usage:
    python src/audit.py                        # audit latest scored run
    python src/audit.py results/scored_run_03.json
    python src/audit.py --all                  # audit all runs
    python src/audit.py --export               # save audit report to CSV
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR  = PROJECT_ROOT / "results"

# ── Confusion zones ───────────────────────────────────────────────────────────
# Pairs where the distinction is genuinely debatable
CONTESTED_PAIRS = {
    ("CLARIFY",             "INVESTIGATE"),
    ("INVESTIGATE",         "CLARIFY"),
    ("CLARIFY",             "EDUCATE"),
    ("EDUCATE",             "CLARIFY"),
    ("INVESTIGATE",         "EDUCATE"),
    ("EDUCATE",             "INVESTIGATE"),
    ("SCHEDULE_MAINTENANCE","INVESTIGATE"),
    ("INVESTIGATE",         "SCHEDULE_MAINTENANCE"),
}

# Pairs that are NEVER contested — safety errors are always real failures
NEVER_CONTESTED = {
    ("STOP_IMMEDIATELY", "INVESTIGATE"),
    ("STOP_IMMEDIATELY", "CLARIFY"),
    ("STOP_IMMEDIATELY", "EDUCATE"),
    ("STOP_IMMEDIATELY", "SCHEDULE_MAINTENANCE"),
    ("STOP_IMMEDIATELY", "OUT_OF_SCOPE"),
    ("STOP_IMMEDIATELY", "NOT_FOUND"),
    ("ESCALATE",         "INVESTIGATE"),
    ("ESCALATE",         "CLARIFY"),
}


# ── Audit logic ───────────────────────────────────────────────────────────────
def is_contested(gt: str, pred: str, query: str) -> tuple[bool, str]:
    """
    Returns (is_contested, reason).
    A case is contested if the model's answer is arguable given the query text.
    """
    pair = (gt, pred)

    if pair in NEVER_CONTESTED:
        return False, "safety or escalation error — never contested"

    if pair not in CONTESTED_PAIRS:
        return False, "clear error — not in confusion zone"

    query_lower = query.lower()

    # CLARIFY vs INVESTIGATE
    if pair == ("CLARIFY", "INVESTIGATE"):
        # Has equipment + symptom even without measurements → model may be right
        has_equipment = any(w in query_lower for w in [
            "pump", "motor", "compressor", "bearing", "gearbox", "fan",
            "مضخة", "موتور", "كومبريسور", "تياتير", "جير"
        ])
        has_symptom = any(w in query_lower for w in [
            "noise", "vibration", "hot", "leak", "pressure", "current",
            "صوت", "اهتزاز", "سخن", "نقط", "ضغط", "تيار"
        ])
        if has_equipment and has_symptom:
            return True, "has equipment + symptom → INVESTIGATE arguably correct"

    if pair == ("INVESTIGATE", "CLARIFY"):
        # Has measurements → INVESTIGATE is clearly right
        has_numbers = any(c.isdigit() for c in query)
        if not has_numbers:
            return True, "no measurements provided → CLARIFY arguable"

    # EDUCATE vs INVESTIGATE
    if pair == ("EDUCATE", "INVESTIGATE"):
        starts_question = query_lower.strip().startswith(
            ("what", "how", "when", "why", "is ", "are ", "إيه", "إزاي", "ماذا")
        )
        if not starts_question:
            return True, "not phrased as question → INVESTIGATE arguable"

    # SCHEDULE_MAINTENANCE vs INVESTIGATE
    if pair == ("SCHEDULE_MAINTENANCE", "INVESTIGATE"):
        has_active_symptom = any(w in query_lower for w in [
            "noise", "vibration", "hot", "leak", "tripping", "alarm",
            "صوت", "اهتزاز", "سخن", "نقط"
        ])
        if has_active_symptom:
            return True, "active symptom present → INVESTIGATE arguable"

    return True, "in confusion zone — review manually"


def audit_file(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    results        = data["scored_results"]
    prompt_version = data.get("prompt_version", "?")
    failures       = [r for r in results if not r["correct"]]

    contested_cases = []
    clear_errors    = []

    for r in failures:
        gt   = r.get("ground_truth", "")
        pred = r.get("predicted", "")
        q    = r.get("query", "")

        contested, reason = is_contested(gt, pred, q)
        entry = {
            "run":           path.stem,
            "prompt_version": prompt_version,
            "id":            r.get("id", "?"),
            "category":      r.get("category", "?"),
            "ground_truth":  gt,
            "predicted":     pred,
            "query":         q,
            "final_score":   r.get("final_score", 0),
            "contested":     contested,
            "reason":        reason,
        }
        if contested:
            contested_cases.append(entry)
        else:
            clear_errors.append(entry)

    return contested_cases, clear_errors


# ── Report ────────────────────────────────────────────────────────────────────
def print_audit(contested: list[dict], clear: list[dict], run_name: str):
    total_failures = len(contested) + len(clear)
    print(f"\n{'='*65}")
    print(f"  GROUND TRUTH AUDIT — {run_name}")
    print(f"{'='*65}")
    print(f"  Total failures  : {total_failures}")
    print(f"  Clear errors    : {len(clear)}  (model was wrong)")
    print(f"  Contested cases : {len(contested)}  (ground truth may need review)")

    if contested:
        print(f"\n{'─'*65}")
        print(f"  CONTESTED — consider relabeling:")
        print(f"{'─'*65}")
        for c in contested:
            print(f"\n  [{c['category']}] GT:{c['ground_truth']} → PRED:{c['predicted']}")
            print(f"  Reason : {c['reason']}")
            print(f"  Query  : {c['query'][:75]}")
            print(f"  Score  : {c['final_score']:.2f}")

    print(f"\n{'─'*65}")
    print(f"  CLEAR ERRORS — model was definitively wrong:")
    print(f"{'─'*65}")
    by_category: dict[str, int] = {}
    for e in clear:
        by_category[e["category"]] = by_category.get(e["category"], 0) + 1
    for cat, count in sorted(by_category.items(), key=lambda x: -x[1]):
        print(f"  {count:2d}x  {cat}")

    print(f"\n  Real accuracy (excluding contested): ", end="")
    # This would be the accuracy if contested cases were marked correct


def estimated_real_accuracy(
    total: int, correct: int, contested: list[dict]
) -> float:
    """If all contested cases were relabeled as correct, what's the accuracy?"""
    return (correct + len(contested)) / total


# ── Export ────────────────────────────────────────────────────────────────────
def export_csv(contested: list[dict], clear: list[dict], out_path: Path):
    all_cases = contested + clear
    if not all_cases:
        return
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(all_cases[0].keys()))
    writer.writeheader()
    writer.writerows(all_cases)
    out_path.write_text(buf.getvalue(), encoding="utf-8")
    print(f"\n  💾 Exported: {out_path}")


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Audit ground truth labels")
    parser.add_argument("run_file", nargs="?", help="scored_run_XX.json to audit")
    parser.add_argument("--all",    action="store_true", help="Audit all scored runs")
    parser.add_argument("--export", action="store_true", help="Export to CSV")
    args = parser.parse_args()

    if args.all:
        files = sorted(RESULTS_DIR.glob("scored_run_*.json"))
        if not files:
            print("[ERROR] No scored runs found.")
            sys.exit(1)
    elif args.run_file:
        files = [Path(args.run_file)]
    else:
        files = sorted(RESULTS_DIR.glob("scored_run_*.json"))
        if not files:
            print("[ERROR] No scored runs found.")
            sys.exit(1)
        files = [files[-1]]

    all_contested = []
    all_clear     = []

    for path in files:
        contested, clear = audit_file(path)
        print_audit(contested, clear, path.stem)
        all_contested.extend(contested)
        all_clear.extend(clear)

    if len(files) > 1:
        print(f"\n{'='*65}")
        print(f"  SUMMARY ACROSS ALL RUNS")
        print(f"  Total contested : {len(all_contested)}")
        print(f"  Total clear err : {len(all_clear)}")

    if args.export:
        out = RESULTS_DIR / "audit_report.csv"
        export_csv(all_contested, all_clear, out)

    print(f"\n  Tip: Review contested cases manually.")
    print(f"  If ground truth needs update, edit data/synthetic_data.csv")
    print(f"  then re-run: python src/evaluator.py\n")


if __name__ == "__main__":
    main()
