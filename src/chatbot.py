"""
chatbot.py — Factory Fault Bot
Ollama client with prompt versioning support.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Optional

import requests

# ── Config ────────────────────────────────────────────────────────────────────
OLLAMA_URL    = "http://localhost:11434/api/chat"
DEFAULT_MODEL = "mistral:7b"
PROMPTS_DIR   = Path(__file__).resolve().parent.parent / "prompts"

MODEL_OPTIONS = {
    "temperature": 0.2,
    "num_predict": 1000,
    "top_p": 0.9,
}


# ── Prompt loader ─────────────────────────────────────────────────────────────
def load_prompt(version: str = "v1") -> str:
    """Load system prompt by version (v1, v2, v3 ...)."""
    path = PROMPTS_DIR / f"system_prompt_{version}.txt"
    if not path.exists():
        raise FileNotFoundError(f"Prompt not found: {path}")
    return path.read_text(encoding="utf-8").strip()


def list_prompt_versions() -> list[str]:
    """List all available prompt versions."""
    return sorted([
        p.stem.replace("system_prompt_", "")
        for p in PROMPTS_DIR.glob("system_prompt_*.txt")
    ])


# ── Ollama checks ─────────────────────────────────────────────────────────────
def check_ollama_running() -> bool:
    try:
        r = requests.get("http://localhost:11434/api/tags", timeout=5)
        return r.status_code == 200
    except requests.exceptions.ConnectionError:
        return False


def check_model_available(model: str) -> bool:
    try:
        r = requests.get("http://localhost:11434/api/tags", timeout=5)
        models = [m["name"] for m in r.json().get("models", [])]
        return any(model in m for m in models)
    except Exception:
        return False


# ── Core call ─────────────────────────────────────────────────────────────────
def call_model(
    query: str,
    prompt_version: str = "v1",
    model: str = DEFAULT_MODEL,
    system_prompt: Optional[str] = None,
) -> dict:
    """
    Send one query to Ollama and return the full result.

    Returns dict with:
        response, elapsed_seconds, prompt_tokens, response_tokens, model, prompt_version
    """
    if system_prompt is None:
        system_prompt = load_prompt(prompt_version)

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": query},
        ],
        "stream":  False,
        "options": MODEL_OPTIONS,
    }

    start = time.time()
    resp  = requests.post(OLLAMA_URL, json=payload, timeout=180)
    resp.raise_for_status()
    elapsed = round(time.time() - start, 2)

    data = resp.json()

    return {
        "response":         data["message"]["content"],
        "elapsed_seconds":  elapsed,
        "model":            data.get("model", model),
        "prompt_version":   prompt_version,
        "prompt_tokens":    data.get("prompt_eval_count", 0),
        "response_tokens":  data.get("eval_count", 0),
        "total_duration_s": round(data.get("total_duration", 0) / 1e9, 2),
    }


def call_model_stream(
    query: str,
    prompt_version: str = "v1",
    model: str = DEFAULT_MODEL,
) -> str:
    """Stream the response token by token (for interactive testing)."""
    system_prompt = load_prompt(prompt_version)

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": query},
        ],
        "stream":  True,
        "options": {"temperature": 0.2, "num_predict": 1000},
    }

    full_response = []
    start = time.time()

    with requests.post(OLLAMA_URL, json=payload, stream=True, timeout=180) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if line:
                chunk = json.loads(line)
                token = chunk.get("message", {}).get("content", "")
                print(token, end="", flush=True)
                full_response.append(token)
                if chunk.get("done"):
                    elapsed = round(time.time() - start, 1)
                    tokens  = chunk.get("eval_count", "?")
                    print(f"\n\n{'─'*60}")
                    print(f"Time: {elapsed}s  |  Tokens: {tokens}  |  Prompt: {prompt_version}")
                    break

    return "".join(full_response)


# ── Quick test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys

    if not check_ollama_running():
        print("[ERROR] Ollama is not running. Start with: ollama serve")
        sys.exit(1)

    if not check_model_available(DEFAULT_MODEL):
        print(f"[ERROR] Model '{DEFAULT_MODEL}' not found. Run: ollama pull {DEFAULT_MODEL}")
        sys.exit(1)

    versions = list_prompt_versions()
    print(f"Available prompt versions: {versions}")

    query = (
        sys.argv[1] if len(sys.argv) > 1
        else "My centrifugal pump is making a high-pitched noise and pressure dropped 20%."
    )

    version = sys.argv[2] if len(sys.argv) > 2 else "v1"

    print(f"\nQuery: {query}")
    print(f"Prompt version: {version}")
    print("─" * 60)
    call_model_stream(query, prompt_version=version)
