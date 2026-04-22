"""
bulk_test.py — Factory Fault Bot
Reads synthetic_data.csv, runs all queries against Ollama,
saves results to results/eval_run_XX.json
"""

from __future__ import annotations

import csv
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.chatbot import (
    call_model,
    check_model_available,
    check_ollama_running,
    load_prompt,
    DEFAULT_MODEL,
)

# ── Config ────────────────────────────────────────────────────────────────────
DATA_PATH   = PROJECT_ROOT / "data" / "synthetic_data.csv"
RESULTS_DIR = PROJECT_ROOT / "results"
MAX_WORKERS = 4   # parallel queries — keep low for local Ollama
DELAY       = 0.2 # seconds between requests


# ── Helpers ───────────────────────────────────────────────────────────────────
def load_queries() -> list[dict]:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"CSV not found: {DATA_PATH}")
    rows = []
    with open(DATA_PATH, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append(dict(row))
    return rows


def next_run_number() -> str:
    """Auto-increment run number: 01, 02, 03 ..."""
    RESULTS_DIR.mkdir(exist_ok=True)
    existing = sorted(RESULTS_DIR.glob("eval_run_*.json"))
    if not existing:
        return "01"
    last = existing[-1].stem  # eval_run_03
    last_num = int(last.split("_")[-1])
    return f"{last_num + 1:02d}"


def process_one(row: dict, prompt_version: str, model: str) -> dict:
    """Process a single query row — used by ThreadPoolExecutor."""
    query        = row.get("query", "").strip()
    ground_truth = row.get("ground_truth", "").strip()

    try:
        result = call_model(query, prompt_version=prompt_version, model=model)
        return {
            "id":            row.get("id"),
            "category":      row.get("category"),
            "equipment":     row.get("equipment"),
            "severity":      row.get("severity"),
            "language":      row.get("language"),
            "query_type":    row.get("query_type"),
            "query":         query,
            "ground_truth":  ground_truth,
            "response":      result["response"],
            "prompt_version": result["prompt_version"],
            "elapsed_seconds": result["elapsed_seconds"],
            "model":         result["model"],
            "tokens": {
                "prompt":   result["prompt_tokens"],
                "response": result["response_tokens"],
            },
            "status":    "success",
            "timestamp": datetime.now().isoformat(),
        }

    except Exception as e:
        return {
            "id":           row.get("id"),
            "category":     row.get("category"),
            "query":        query,
            "ground_truth": ground_truth,
            "response":     None,
            "error":        str(e),
            "status":       "error",
            "timestamp":    datetime.now().isoformat(),
        }


# ── Main ──────────────────────────────────────────────────────────────────────
def run_bulk_test(prompt_version: str = "v1", model: str = DEFAULT_MODEL) -> Path:

    print("=" * 65)
    print("  Factory Fault Bot — Bulk Test Runner")
    print(f"  Model          : {model}")
    print(f"  Prompt version : {prompt_version}")
    print("=" * 65)

    # Pre-flight
    if not check_ollama_running():
        print("\n[ERROR] Ollama is not running. Run: ollama serve")
        sys.exit(1)

    if not check_model_available(model):
        print(f"\n[ERROR] Model '{model}' not found. Run: ollama pull {model}")
        sys.exit(1)

    # Validate prompt
    try:
        load_prompt(prompt_version)
        print(f"\n[OK] Prompt '{prompt_version}' loaded.")
    except FileNotFoundError as e:
        print(f"\n[ERROR] {e}")
        sys.exit(1)

    queries = load_queries()
    print(f"[OK] Loaded {len(queries)} queries from CSV.\n")

    results  = []
    start_ts = time.time()

    # Sequential processing (safer for local Ollama)
    for i, row in enumerate(queries, 1):
        qid      = row.get("id", str(i))
        category = row.get("category", "?")
        query    = row.get("query", "").strip()
        short_q  = query[:60] + "..." if len(query) > 60 else query

        print(f"[{i:03d}/{len(queries)}] [{category}] {short_q}")

        entry = process_one(row, prompt_version, model)
        results.append(entry)

        if entry["status"] == "success":
            print(f"         ✓ {entry['elapsed_seconds']}s | {entry['tokens']['response']} tokens")
        else:
            print(f"         ✗ ERROR: {entry.get('error', '?')}")

        time.sleep(DELAY)

    total_time = round(time.time() - start_ts, 1)

    # Summary
    success_count = sum(1 for r in results if r["status"] == "success")
    error_count   = len(results) - success_count
    total_tokens  = sum(r.get("tokens", {}).get("response", 0) for r in results)
    avg_time      = round(
        sum(r.get("elapsed_seconds", 0) for r in results) / max(success_count, 1), 1
    )

    # Save
    run_num  = next_run_number()
    out_path = RESULTS_DIR / f"eval_run_{run_num}.json"

    output = {
        "metadata": {
            "run":             run_num,
            "prompt_version":  prompt_version,
            "model":           model,
            "total_queries":   len(queries),
            "successful":      success_count,
            "failed":          error_count,
            "total_tokens":    total_tokens,
            "avg_response_s":  avg_time,
            "total_time_s":    total_time,
            "run_timestamp":   datetime.now().isoformat(),
        },
        "results": results,
    }

    out_path.parent.mkdir(exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 65)
    print(f"  Run {run_num} complete!")
    print(f"  Successful  : {success_count} / {len(queries)}")
    print(f"  Failed      : {error_count}")
    print(f"  Avg time    : {avg_time}s per query")
    print(f"  Total time  : {total_time}s")
    print(f"  Output      : {out_path}")
    print("=" * 65)

    return out_path


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Bulk test factory fault bot")
    parser.add_argument("--prompt", default="v1", help="Prompt version (v1, v2, v3)")
    parser.add_argument("--model",  default=DEFAULT_MODEL, help="Ollama model name")
    args = parser.parse_args()

    run_bulk_test(prompt_version=args.prompt, model=args.model)
