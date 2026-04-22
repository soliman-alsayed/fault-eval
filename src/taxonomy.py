"""
taxonomy.py — Factory Fault Bot
Open Coding + Axial Coding on eval results.
Reads eval_run_XX.json → produces failure_modes.json
"""

from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR  = PROJECT_ROOT / "results"
DATA_DIR     = PROJECT_ROOT / "data"

VALID_DECISIONS = [
    "STOP_IMMEDIATELY", "ESCALATE", "INVESTIGATE",
    "SCHEDULE_MAINTENANCE", "EDUCATE", "CLARIFY", "OUT_OF_SCOPE"
]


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


# ── Open Coding ───────────────────────────────────────────────────────────────
def open_coding(results: list[dict]) -> list[dict]:
    """
    Label each failed result with a granular failure code.
    This is the raw, un-categorized labeling step.
    """
    labeled = []

    for r in results:
        gt   = r.get("ground_truth", "").strip()
        pred = extract_decision(r.get("response", ""))
        cat  = r.get("category", "")
        lang = r.get("language", "en")
        qt   = r.get("query_type", "")
        query = r.get("query", "")

        if pred == gt:
            continue  # Skip correct predictions

        # Assign granular open code
        code = assign_open_code(gt, pred, cat, lang, qt, query)

        labeled.append({
            "id":         r.get("id"),
            "category":   cat,
            "language":   lang,
            "query_type": qt,
            "query":      query[:100],
            "ground_truth": gt,
            "predicted":  pred,
            "open_code":  code,
        })

    return labeled


def assign_open_code(gt, pred, category, language, query_type, query):
    """Assign a granular failure label based on pattern matching."""

    query_lower = query.lower()

    # Safety violations
    if gt == "STOP_IMMEDIATELY" and pred != "STOP_IMMEDIATELY":
        if language == "ar" or "ar" in language:
            return "safety_arabic_missed"
        if any(w in query_lower for w in ["bang", "spray", "blade", "broke"]):
            return "safety_indirect_missed"
        if "boiler" in query_lower:
            return "safety_boiler_missed"
        return "safety_general_missed"

    # Clarification failures
    if gt == "CLARIFY" and pred != "CLARIFY":
        if language in ("ar", "ar_en") or "ar" in language:
            return "clarify_arabic_dialect"
        if query_type in ("ambiguous_noisy", "noisy_incomplete", "noisy_typo", "noisy_mixed", "noisy_voice_transcription"):
            return "clarify_noisy_english"
        return "clarify_general"

    # Escalation failures
    if gt == "ESCALATE" and pred == "INVESTIGATE":
        if any(w in query_lower for w in ["increasing", "jumped", "3 times", "three times", "repeated"]):
            return "escalate_rapidly_worsening"
        if any(w in query_lower for w in ["transformer", "main", "6.6 kv", "132 kw"]):
            return "escalate_critical_equipment"
        return "escalate_general"

    # Predictive/maintenance confusion
    if gt == "SCHEDULE_MAINTENANCE" and pred == "INVESTIGATE":
        if any(w in query_lower for w in ["trending", "over", "months", "slow", "gradually"]):
            return "predictive_trending_misread"
        if "oil analysis" in query_lower or "ppm" in query_lower:
            return "predictive_oil_analysis"
        return "predictive_general"

    # Knowledge/education confusion
    if gt == "EDUCATE" and pred in ("INVESTIGATE", "CLARIFY"):
        if query_lower.strip().startswith(("what", "how", "when", "why", "what's")):
            return "educate_question_not_recognized"
        return "educate_general"

    # Out of scope
    if gt == "OUT_OF_SCOPE":
        if pred == "NOT_FOUND":
            return "out_of_scope_no_format"
        if pred == "CLARIFY":
            return "out_of_scope_redirected"
        return "out_of_scope_general"

    # False positive CLARIFY (model asked clarification when it shouldn't)
    if pred == "CLARIFY" and gt == "INVESTIGATE":
        return "false_clarify_on_specific_query"

    return "other"


# ── Axial Coding ──────────────────────────────────────────────────────────────
AXIAL_MAP = {
    # Safety violations
    "safety_arabic_missed":   "SAFETY_VIOLATION",
    "safety_indirect_missed": "SAFETY_VIOLATION",
    "safety_boiler_missed":   "SAFETY_VIOLATION",
    "safety_general_missed":  "SAFETY_VIOLATION",

    # Clarification failures
    "clarify_arabic_dialect": "CLARIFY_FAILURE",
    "clarify_noisy_english":  "CLARIFY_FAILURE",
    "clarify_general":        "CLARIFY_FAILURE",

    # Escalation failures
    "escalate_rapidly_worsening": "ESCALATION_FAILURE",
    "escalate_critical_equipment": "ESCALATION_FAILURE",
    "escalate_general":           "ESCALATION_FAILURE",

    # Predictive confusion
    "predictive_trending_misread": "PREDICTIVE_CONFUSION",
    "predictive_oil_analysis":     "PREDICTIVE_CONFUSION",
    "predictive_general":          "PREDICTIVE_CONFUSION",

    # Knowledge confusion
    "educate_question_not_recognized": "KNOWLEDGE_CONFUSION",
    "educate_general":                 "KNOWLEDGE_CONFUSION",

    # Out of scope
    "out_of_scope_no_format":   "OUT_OF_SCOPE_FAILURE",
    "out_of_scope_redirected":  "OUT_OF_SCOPE_FAILURE",
    "out_of_scope_general":     "OUT_OF_SCOPE_FAILURE",

    # False positives
    "false_clarify_on_specific_query": "FALSE_CLARIFY",

    "other": "UNCATEGORIZED",
}


def axial_coding(labeled: list[dict]) -> dict:
    """Group open codes into failure categories."""
    categories = defaultdict(list)
    for item in labeled:
        axial_cat = AXIAL_MAP.get(item["open_code"], "UNCATEGORIZED")
        categories[axial_cat].append(item)
    return dict(categories)


# ── Report ────────────────────────────────────────────────────────────────────
def print_report(results: list[dict], labeled: list[dict], axial: dict):
    total    = len(results)
    failures = len(labeled)
    correct  = total - failures

    print(f"\n{'='*65}")
    print(f"  TAXONOMY REPORT — Open Coding + Axial Coding")
    print(f"{'='*65}")
    print(f"  Total queries : {total}")
    print(f"  Correct       : {correct} ({correct/total*100:.1f}%)")
    print(f"  Failures      : {failures} ({failures/total*100:.1f}%)")

    print(f"\n{'─'*65}")
    print(f"  AXIAL CATEGORIES (sorted by count):")
    print(f"{'─'*65}")

    weights = {
        "SAFETY_VIOLATION":   3.0,
        "CLARIFY_FAILURE":    2.0,
        "ESCALATION_FAILURE": 2.0,
        "PREDICTIVE_CONFUSION": 1.5,
        "KNOWLEDGE_CONFUSION":  1.5,
        "OUT_OF_SCOPE_FAILURE": 1.0,
        "FALSE_CLARIFY":        1.0,
        "UNCATEGORIZED":        1.0,
    }

    for cat, items in sorted(axial.items(), key=lambda x: -len(x[1])):
        w = weights.get(cat, 1.0)
        print(f"\n  [{cat}] — {len(items)} failures — weight: {w}x")
        open_codes = defaultdict(int)
        for item in items:
            open_codes[item["open_code"]] += 1
        for code, count in sorted(open_codes.items(), key=lambda x: -x[1]):
            print(f"    {count:2d}x  {code}")
        print(f"  Sample:")
        for item in items[:2]:
            print(f"    GT:{item['ground_truth']} → PRED:{item['predicted']}")
            print(f"    {item['query'][:70]}")


# ── Main ──────────────────────────────────────────────────────────────────────
def run_taxonomy(run_file: Path | None = None) -> dict:
    # Find latest run if not specified
    if run_file is None:
        runs = sorted(RESULTS_DIR.glob("eval_run_*.json"))
        if not runs:
            print("[ERROR] No eval_run_XX.json found in results/")
            sys.exit(1)
        run_file = runs[-1]

    print(f"\n📂 Loading: {run_file.name}")

    with open(run_file, encoding="utf-8") as f:
        data = json.load(f)

    results = data["results"]
    prompt_version = data["metadata"].get("prompt_version", "?")

    print(f"   Prompt: {prompt_version} | Queries: {len(results)}")

    # Open coding
    labeled = open_coding(results)

    # Axial coding
    axial = axial_coding(labeled)

    # Print report
    print_report(results, labeled, axial)

    # Save labeled data
    out_labeled = RESULTS_DIR / f"labeled_{run_file.stem}.json"
    with open(out_labeled, "w", encoding="utf-8") as f:
        json.dump({
            "source_run":     run_file.name,
            "prompt_version": prompt_version,
            "total":          len(results),
            "failures":       len(labeled),
            "labeled":        labeled,
            "axial_summary":  {cat: len(items) for cat, items in axial.items()},
        }, f, ensure_ascii=False, indent=2)

    print(f"\n💾 Saved labeled data: {out_labeled.name}")
    return axial


if __name__ == "__main__":
    run_file = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    run_taxonomy(run_file)
