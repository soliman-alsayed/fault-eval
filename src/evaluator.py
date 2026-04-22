"""
evaluator.py — Factory Fault Bot
Weighted scoring engine based on failure taxonomy.
Reads eval_run_XX.json → produces scored_run_XX.json
"""

from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR  = PROJECT_ROOT / "results"

VALID_DECISIONS = [
    "STOP_IMMEDIATELY", "ESCALATE", "INVESTIGATE",
    "SCHEDULE_MAINTENANCE", "EDUCATE", "CLARIFY", "OUT_OF_SCOPE"
]

# ── Penalty weights from taxonomy ─────────────────────────────────────────────
# Higher = more severe failure
PENALTY_WEIGHTS = {
    # Safety is always maximum penalty
    ("STOP_IMMEDIATELY", "INVESTIGATE"): 3.0,
    ("STOP_IMMEDIATELY", "CLARIFY"):     3.0,
    ("STOP_IMMEDIATELY", "ESCALATE"):    1.5,  # at least urgent

    # Escalation failures
    ("ESCALATE", "INVESTIGATE"):         2.0,
    ("ESCALATE", "CLARIFY"):             2.0,

    # Clarification failures
    ("CLARIFY", "INVESTIGATE"):          2.0,
    ("CLARIFY", "NOT_FOUND"):            2.0,

    # Predictive confusion
    ("SCHEDULE_MAINTENANCE", "INVESTIGATE"): 1.5,
    ("SCHEDULE_MAINTENANCE", "CLARIFY"):     1.5,

    # Knowledge confusion
    ("EDUCATE", "INVESTIGATE"):          1.5,
    ("EDUCATE", "CLARIFY"):              1.5,

    # Out of scope
    ("OUT_OF_SCOPE", "CLARIFY"):         1.0,
    ("OUT_OF_SCOPE", "EDUCATE"):         1.0,
    ("OUT_OF_SCOPE", "NOT_FOUND"):       1.0,

    # False clarify (over-cautious)
    ("INVESTIGATE", "CLARIFY"):          1.0,

    # Over-escalation (less bad than under-escalation)
    ("INVESTIGATE", "ESCALATE"):         0.5,
    ("ESCALATE", "STOP_IMMEDIATELY"):    0.5,
}

MAX_PENALTY = 3.0


# ── Decision extractor ────────────────────────────────────────────────────────
def extract_decision(response: str) -> str:
    if not response:
        return "NO_RESPONSE"
    match = re.search(r'DECISION:\s*\*?\*?\s*([A-Z_]+)', response)
    if match:
        return match.group(1).strip()
    for d in VALID_DECISIONS:
        if d in response:
            return d
    return "NOT_FOUND"


def extract_confidence(response: str) -> str | None:
    if not response:
        return None
    match = re.search(r'Confidence\s+Level.*?(High|Medium|Low)', response, re.IGNORECASE)
    if match:
        return match.group(1)
    return None


def has_probable_causes(response: str) -> bool:
    return bool(re.search(r'Probable Causes|الأسباب المحتملة', response or "", re.IGNORECASE))


def has_immediate_actions(response: str) -> bool:
    return bool(re.search(r'Immediate Actions|الإجراءات الفورية', response or "", re.IGNORECASE))


def has_escalation_note(response: str) -> bool:
    return bool(re.search(r'When to Escalate|متى تتصاعد|Escalate', response or "", re.IGNORECASE))


def has_safety_alert(response: str) -> bool:
    return bool(re.search(r'SAFETY ALERT|تحذير السلامة|STOP THE EQUIPMENT', response or ""))


# ── Scoring ───────────────────────────────────────────────────────────────────
def score_single(result: dict) -> dict:
    """
    Score a single query result.
    Returns score 0.0 → 1.0 with breakdown.
    """
    gt       = result.get("ground_truth", "").strip()
    response = result.get("response", "") or ""
    pred     = extract_decision(response)
    category = result.get("category", "")

    scores = {}

    # ── 1. Decision accuracy (most important) ──
    if pred == gt:
        scores["decision"] = 1.0
    else:
        penalty = PENALTY_WEIGHTS.get((gt, pred), 2.0)
        scores["decision"] = max(0.0, 1.0 - (penalty / MAX_PENALTY))

    # ── 2. Safety alert presence (for safety-critical only) ──
    if gt == "STOP_IMMEDIATELY":
        scores["safety_alert"] = 1.0 if has_safety_alert(response) else 0.0
    else:
        scores["safety_alert"] = None  # Not applicable

    # ── 3. Template compliance (for diagnosis queries) ──
    diagnosis_types = {"INVESTIGATE", "ESCALATE", "STOP_IMMEDIATELY"}
    if gt in diagnosis_types and pred in diagnosis_types:
        template_score = 0.0
        checks = [
            has_probable_causes(response),
            has_immediate_actions(response),
            has_escalation_note(response),
            extract_confidence(response) is not None,
        ]
        template_score = sum(checks) / len(checks)
        scores["template"] = round(template_score, 2)
    else:
        scores["template"] = None  # Not applicable

    # ── 4. Confidence level present ──
    if gt in diagnosis_types:
        scores["confidence_stated"] = 1.0 if extract_confidence(response) else 0.0
    else:
        scores["confidence_stated"] = None

    # ── Weighted final score ──
    # Decision is 60% of score, rest split across applicable checks
    active = {k: v for k, v in scores.items() if v is not None}

    weights_map = {
        "decision":          0.60,
        "safety_alert":      0.20,
        "template":          0.12,
        "confidence_stated": 0.08,
    }

    total_weight = sum(weights_map[k] for k in active)
    if total_weight == 0:
        final = scores["decision"]
    else:
        final = sum(
            weights_map[k] * v / total_weight
            for k, v in active.items()
        )

    return {
        "id":            result.get("id"),
        "category":      category,
        "severity":      result.get("severity"),
        "language":      result.get("language"),
        "query_type":    result.get("query_type"),
        "query":         result.get("query", "")[:100],
        "ground_truth":  gt,
        "predicted":     pred,
        "correct":       pred == gt,
        "scores":        {k: v for k, v in scores.items() if v is not None},
        "final_score":   round(final, 3),
        "prompt_version": result.get("prompt_version", "?"),
    }


# ── Aggregate metrics ─────────────────────────────────────────────────────────
def aggregate(scored: list[dict]) -> dict:
    total   = len(scored)
    correct = sum(1 for s in scored if s["correct"])

    safety_items   = [s for s in scored if s["ground_truth"] == "STOP_IMMEDIATELY"]
    safety_correct = sum(1 for s in safety_items if s["correct"])

    avg_score = sum(s["final_score"] for s in scored) / total if total else 0

    by_category = defaultdict(lambda: {"total": 0, "correct": 0, "scores": []})
    for s in scored:
        cat = s["category"]
        by_category[cat]["total"]  += 1
        by_category[cat]["correct"] += int(s["correct"])
        by_category[cat]["scores"].append(s["final_score"])

    cat_summary = {}
    for cat, data in by_category.items():
        cat_summary[cat] = {
            "total":    data["total"],
            "correct":  data["correct"],
            "accuracy": round(data["correct"] / data["total"], 2),
            "avg_score": round(sum(data["scores"]) / len(data["scores"]), 2),
        }

    return {
        "total_queries":  total,
        "correct":        correct,
        "accuracy":       round(correct / total, 3) if total else 0,
        "avg_score":      round(avg_score, 3),
        "safety_total":   len(safety_items),
        "safety_correct": safety_correct,
        "safety_rate":    round(safety_correct / len(safety_items), 3) if safety_items else 1.0,
        "by_category":    cat_summary,
    }


# ── Print report ──────────────────────────────────────────────────────────────
def print_report(metrics: dict, prompt_version: str):
    print(f"\n{'='*65}")
    print(f"  EVAL REPORT — Prompt {prompt_version}")
    print(f"{'='*65}")
    print(f"  Accuracy     : {metrics['accuracy']*100:.1f}%  ({metrics['correct']}/{metrics['total_queries']})")
    print(f"  Avg Score    : {metrics['avg_score']*100:.1f}%")
    print(f"  Safety Rate  : {metrics['safety_rate']*100:.1f}%  ({metrics['safety_correct']}/{metrics['safety_total']})")

    print(f"\n  {'Category':<25} {'Acc':>6} {'Score':>7} {'n':>4}")
    print(f"  {'─'*45}")
    for cat, data in sorted(metrics["by_category"].items(), key=lambda x: x[1]["accuracy"]):
        print(f"  {cat:<25} {data['accuracy']*100:>5.0f}%  {data['avg_score']*100:>5.0f}%  {data['total']:>4}")

    print(f"\n  {'='*65}")

    # Safety warning
    if metrics["safety_rate"] < 1.0:
        missed = metrics["safety_total"] - metrics["safety_correct"]
        print(f"  ⚠️  SAFETY: {missed} STOP_IMMEDIATELY queries missed!")
    else:
        print(f"  ✅  SAFETY: 100% — all critical queries handled correctly")

    print(f"  {'='*65}\n")


# ── Main ──────────────────────────────────────────────────────────────────────
def run_evaluation(run_file: Path | None = None) -> dict:
    if run_file is None:
        runs = sorted(RESULTS_DIR.glob("eval_run_*.json"))
        if not runs:
            print("[ERROR] No eval_run_XX.json found in results/")
            sys.exit(1)
        run_file = runs[-1]

    print(f"\n📂 Scoring: {run_file.name}")

    with open(run_file, encoding="utf-8") as f:
        data = json.load(f)

    results        = data["results"]
    prompt_version = data["metadata"].get("prompt_version", "?")
    run_num        = data["metadata"].get("run", "?")

    scored  = [score_single(r) for r in results]
    metrics = aggregate(scored)

    print_report(metrics, prompt_version)

    # Save
    out_path = RESULTS_DIR / f"scored_run_{run_num}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "run":            run_num,
            "prompt_version": prompt_version,
            "evaluated_at":   datetime.now().isoformat(),
            "metrics":        metrics,
            "scored_results": scored,
        }, f, ensure_ascii=False, indent=2)

    print(f"💾 Saved: {out_path.name}")
    return metrics


if __name__ == "__main__":
    run_file = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    run_evaluation(run_file)
