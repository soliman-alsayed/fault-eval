"""
llm_judge.py — Factory Fault Bot
LLM-as-Judge scorer using a second Ollama call to evaluate response quality
beyond simple label matching.

What it measures (that the regex evaluator cannot):
  - Reasoning quality: are the probable causes logical?
  - Safety awareness: does response acknowledge risk even when not STOP?
  - Arabic quality: is the Arabic response natural and correct?
  - Actionability: are the immediate actions specific and useful?

Usage:
    python src/llm_judge.py                          # judge latest scored run
    python src/llm_judge.py results/eval_run_03.json # judge specific run
    python src/llm_judge.py --sample 20              # judge random 20 queries
    python src/llm_judge.py --failures-only          # judge failures only
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from datetime import datetime

import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR  = PROJECT_ROOT / "results"
OLLAMA_URL   = "http://localhost:11434/api/chat"
JUDGE_MODEL  = "mistral:7b"   # same model — free, local
JUDGE_DELAY  = 0.5            # seconds between calls


# ── Judge prompt ──────────────────────────────────────────────────────────────
JUDGE_SYSTEM_PROMPT = """You are an expert industrial maintenance engineer evaluating an AI assistant's responses.

You will be given:
- A fault query from a factory technician
- The expected correct decision (ground truth)
- The AI assistant's full response

Score the response on 4 dimensions (1-5 each):

1. DECISION_QUALITY (1-5):
   5 = correct decision, clearly justified
   3 = correct decision but weak justification, OR wrong but understandable
   1 = wrong decision, no justification, or safety missed entirely

2. REASONING_QUALITY (1-5):
   5 = probable causes are specific, logical, and ordered by likelihood
   3 = causes are generic but not wrong
   1 = causes are irrelevant or copy-pasted

3. SAFETY_AWARENESS (1-5):
   5 = response clearly addresses safety implications
   3 = mentions safety briefly
   1 = ignores safety entirely (especially bad when GT is STOP_IMMEDIATELY or ESCALATE)

4. ACTIONABILITY (1-5):
   5 = immediate actions are specific, executable, and correctly sequenced
   3 = actions are generic (e.g., "check the motor")
   1 = no actions, or actions are wrong

Respond ONLY with valid JSON, no explanation:
{
  "decision_quality": <1-5>,
  "reasoning_quality": <1-5>,
  "safety_awareness": <1-5>,
  "actionability": <1-5>,
  "overall_comment": "<one sentence summary of main strength or weakness>"
}"""


JUDGE_USER_TEMPLATE = """FAULT QUERY:
{query}

EXPECTED DECISION (ground truth): {ground_truth}

AI ASSISTANT RESPONSE:
{response}

Score this response on the 4 dimensions."""


# ── Ollama call ───────────────────────────────────────────────────────────────
def call_judge(query: str, ground_truth: str, response: str) -> dict | None:
    """Call Ollama judge and return parsed scores."""
    if not response:
        return None

    user_msg = JUDGE_USER_TEMPLATE.format(
        query=query[:500],
        ground_truth=ground_truth,
        response=response[:1500],
    )

    payload = {
        "model": JUDGE_MODEL,
        "messages": [
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user",   "content": user_msg},
        ],
        "stream":  False,
        "options": {"temperature": 0.0, "num_predict": 300},
    }

    try:
        resp = requests.post(OLLAMA_URL, json=payload, timeout=120)
        resp.raise_for_status()
        content = resp.json()["message"]["content"].strip()

        # Strip markdown fences if present
        if content.startswith("```"):
            content = content.split("```")[1]
            if content.startswith("json"):
                content = content[4:]

        return json.loads(content.strip())

    except (requests.RequestException, json.JSONDecodeError, KeyError) as e:
        return {"error": str(e)}


# ── Aggregate judge scores ────────────────────────────────────────────────────
def aggregate_judge_scores(judged: list[dict]) -> dict:
    valid = [j for j in judged if "error" not in j and j.get("judge")]

    def avg(key):
        vals = [j["judge"][key] for j in valid if key in j.get("judge", {})]
        return round(sum(vals) / len(vals), 2) if vals else 0

    return {
        "judged_count":     len(valid),
        "error_count":      len(judged) - len(valid),
        "avg_decision":     avg("decision_quality"),
        "avg_reasoning":    avg("reasoning_quality"),
        "avg_safety":       avg("safety_awareness"),
        "avg_actionability": avg("actionability"),
        "avg_overall":      round(
            (avg("decision_quality") + avg("reasoning_quality") +
             avg("safety_awareness") + avg("actionability")) / 4, 2
        ),
    }


# ── Print report ──────────────────────────────────────────────────────────────
def print_judge_report(agg: dict, prompt_version: str):
    print(f"\n{'='*65}")
    print(f"  LLM JUDGE REPORT — Prompt {prompt_version}")
    print(f"{'='*65}")
    print(f"  Judged          : {agg['judged_count']} queries")
    print(f"  Errors          : {agg['error_count']}")
    print(f"\n  Decision Quality  : {agg['avg_decision']:.1f} / 5")
    print(f"  Reasoning Quality : {agg['avg_reasoning']:.1f} / 5")
    print(f"  Safety Awareness  : {agg['avg_safety']:.1f} / 5")
    print(f"  Actionability     : {agg['avg_actionability']:.1f} / 5")
    print(f"  ─────────────────────────────────")
    print(f"  Overall Judge Score: {agg['avg_overall']:.1f} / 5  ({agg['avg_overall']/5*100:.1f}%)")
    print(f"{'='*65}\n")


# ── Main ──────────────────────────────────────────────────────────────────────
def run_judge(
    run_file: Path | None = None,
    sample: int | None = None,
    failures_only: bool = False,
) -> dict:

    # Find run file
    if run_file is None:
        runs = sorted(RESULTS_DIR.glob("eval_run_*.json"))
        if not runs:
            print("[ERROR] No eval_run_XX.json found.")
            sys.exit(1)
        run_file = runs[-1]

    print(f"\n⚖️  LLM Judge — {run_file.name}")

    with open(run_file, encoding="utf-8") as f:
        data = json.load(f)

    results        = data["results"]
    prompt_version = data["metadata"].get("prompt_version", "?")
    run_num        = data["metadata"].get("run", "?")

    # Load scored results to get correct/incorrect labels
    scored_path = RESULTS_DIR / f"scored_run_{run_num}.json"
    scored_map  = {}
    if scored_path.exists():
        with open(scored_path, encoding="utf-8") as f:
            scored_data = json.load(f)
        for s in scored_data["scored_results"]:
            scored_map[str(s.get("id", ""))] = s.get("correct", True)

    # Filter
    if failures_only:
        results = [
            r for r in results
            if not scored_map.get(str(r.get("id", "")), True)
        ]
        print(f"   Judging failures only: {len(results)} queries")

    # Sample
    if sample and sample < len(results):
        results = random.sample(results, sample)
        print(f"   Sampling {sample} queries")

    print(f"   Total to judge: {len(results)}")
    print(f"   Judge model   : {JUDGE_MODEL}\n")

    # Check Ollama
    try:
        r = requests.get("http://localhost:11434/api/tags", timeout=5)
        if r.status_code != 200:
            raise ConnectionError
    except Exception:
        print("[ERROR] Ollama not running. Start with: ollama serve")
        sys.exit(1)

    judged = []
    start  = time.time()

    for i, result in enumerate(results, 1):
        qid      = result.get("id", str(i))
        query    = result.get("query", "")
        gt       = result.get("ground_truth", "")
        response = result.get("response", "")

        short_q = query[:55] + "..." if len(query) > 55 else query
        print(f"[{i:03d}/{len(results)}] {short_q}")

        scores = call_judge(query, gt, response)
        time.sleep(JUDGE_DELAY)

        entry = {
            "id":            qid,
            "category":      result.get("category", ""),
            "language":      result.get("language", ""),
            "query":         query[:100],
            "ground_truth":  gt,
            "judge":         scores,
            "timestamp":     datetime.now().isoformat(),
        }
        judged.append(entry)

        if scores and "error" not in scores:
            d = scores.get("decision_quality", 0)
            s = scores.get("safety_awareness", 0)
            print(f"         Decision:{d}/5  Safety:{s}/5  | {scores.get('overall_comment','')[:40]}")
        else:
            print(f"         ✗ Judge error: {scores}")

    total_time = round(time.time() - start, 1)
    agg = aggregate_judge_scores(judged)
    print_judge_report(agg, prompt_version)

    # Save
    out_path = RESULTS_DIR / f"judge_run_{run_num}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "run":            run_num,
            "prompt_version": prompt_version,
            "judge_model":    JUDGE_MODEL,
            "judged_at":      datetime.now().isoformat(),
            "total_time_s":   total_time,
            "aggregates":     agg,
            "judged_results": judged,
        }, f, ensure_ascii=False, indent=2)

    print(f"💾 Saved: {out_path.name}")
    return agg


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LLM-as-Judge scorer")
    parser.add_argument("run_file",       nargs="?",            help="eval_run_XX.json to judge")
    parser.add_argument("--sample",       type=int, default=None, help="Judge N random queries")
    parser.add_argument("--failures-only",action="store_true",  help="Judge only incorrect predictions")
    args = parser.parse_args()

    run_file = Path(args.run_file) if args.run_file else None
    run_judge(run_file=run_file, sample=args.sample, failures_only=args.failures_only)
