# mech-bot 🏭

**An industrial fault diagnosis assistant with a full evaluation pipeline — built to measure, iterate, and improve.**

> Built with Mistral 7B (local/free) · Python · Streamlit · 5 prompt iterations · LLM-as-Judge

---

## The Problem

Factory technicians face a high-stakes decision every time a machine behaves abnormally:

> *"Do I stop production now, or is this something I can investigate tomorrow?"*

The wrong answer in either direction is costly. Stop too early — production loss. Stop too late — equipment damage, or worse, injury to personnel.

An AI assistant could help — but **a chatbot alone is not enough.**

Most AI systems in this space are built once and shipped. Nobody measures whether the model actually makes the right call when:
- A boiler water glass shows empty
- An Arabic-speaking technician describes smoke near a motor
- Vibration has been *slowly* trending up for 3 months vs *rapidly* spiking in 2 hours
- Three symptoms appear simultaneously on the same equipment

These are not the same situation. They require different decisions. And getting them wrong has real consequences.

**The challenge is not building the chatbot. It is building the system to know if it is working.**

---

## The Solution

`mech-bot` is a complete **prompt engineering + evaluation pipeline** for an industrial fault diagnosis assistant.

The assistant classifies every technician query into one of 7 decisions:

| Decision | Meaning |
|---|---|
| `STOP_IMMEDIATELY` | Immediate risk to personnel — evacuate now |
| `ESCALATE` | Rapidly worsening — call senior engineer |
| `INVESTIGATE` | Stable fault — on-site checks needed |
| `SCHEDULE_MAINTENANCE` | No active fault — plan for next window |
| `EDUCATE` | Knowledge question — explain the concept |
| `CLARIFY` | Too vague to diagnose — ask 3 questions |
| `OUT_OF_SCOPE` | Not a maintenance question — reject |

The system was built with one principle: **every change to the prompt must be measured, not guessed.**

---

## Architecture

```
mech-bot/
│
├── data/
│   ├── synthetic_data.csv        # 125 labeled queries (EN + AR)
│   └── failure_modes.json        # Taxonomy of failure types from v1
│
├── prompts/
│   ├── system_prompt_v1.txt      # Baseline
│   ├── system_prompt_v2.txt      # Fixed 5 failure categories
│   ├── system_prompt_v3.txt      # Boiler safety + stricter CLARIFY
│   ├── system_prompt_v4.txt      # Oil analysis rules + startup patterns
│   └── system_prompt_v5.txt      # Few-shot examples + CLARIFY gate fix
│
├── src/
│   ├── chatbot.py                # Ollama client + prompt versioning
│   ├── bulk_test.py              # Run all 125 queries → eval_run_XX.json
│   ├── taxonomy.py               # Open coding + axial coding on failures
│   ├── evaluator.py              # Weighted scoring → scored_run_XX.json
│   ├── audit.py                  # Ground truth auditor (contested cases)
│   ├── llm_judge.py              # LLM-as-Judge quality scorer
│   └── iterate.py                # Full loop: test → score → audit → judge → compare
│
├── results/                      # All run outputs (eval, scored, judge, labeled)
├── app.py                        # 6-panel Streamlit dashboard
└── requirements.txt
```

### The Evaluation Loop

```
Prompt vN
    │
    ▼
bulk_test.py ──────► eval_run_XX.json   (125 raw responses)
    │
    ▼
taxonomy.py ───────► failure_modes.json (open + axial coding)
    │
    ▼
evaluator.py ──────► scored_run_XX.json (weighted scores)
    │
    ▼
audit.py ──────────► contested cases    (GT label review)
    │
    ▼
llm_judge.py ──────► judge_run_XX.json  (quality scores 1–5)
    │
    ▼
iterate.py ─────── compare vN-1 → vN   (regression detection)
    │
    ▼
Prompt vN+1
```

**One command runs the full loop:**
```bash
python src/iterate.py --prompt v5 --compare v4 --judge --failures-only
```

---

## Results — v1 to v5 Progression

| Version | Accuracy | Safety Rate | Avg Score | Key Change |
|---|---|---|---|---|
| v1 | 61.6% | 46.2% | 79.0% | Baseline |
| v2 | 69.6% | 69.2% | 81.6% | Added Arabic safety keywords + 5 failure fixes |
| v3 | **73.6%** | 61.5% | **85.2%** | Boiler rules + stricter CLARIFY + ESCALATE patterns |
| v4 | 64.8% ⬇️ | 38.5% ⬇️ | 78.9% ⬇️ | **Regression** — see below |
| v5 | 72.0% | **76.9%** | 84.0% | Few-shot examples + CLARIFY gate revert |

**Safety rate** = % of `STOP_IMMEDIATELY` queries correctly identified. A missed safety query means the model told a technician to investigate when they should have evacuated.

---

## The v4 Regression — What Went Wrong and Why It Matters

In v4, the `CLARIFY` decision gate was tightened from `ANY trigger` to `ALL THREE triggers must be true simultaneously`. The intent was to reduce over-clarification on queries that had enough information to diagnose.

**The result:**

| Category | v3 | v4 | Δ |
|---|---|---|---|
| ambiguous | 80% | 20% | **-60%** |
| pressure | 100% | 62% | **-38%** |
| out_of_scope | 100% | 60% | **-40%** |
| safety_critical | 56% | 44% | -12% |

The stricter gate had an unintended side effect: queries that were genuinely ambiguous stopped triggering `CLARIFY` and fell through to `INVESTIGATE` or produced 9 `NOT_FOUND` format failures.

**This regression was detected immediately because the evaluation pipeline existed.**

Without the pipeline, v4 would have been shipped as an improvement. With it, the regression was caught, root-caused, and reversed in v5 in a single iteration.

This is the core value of the project: not the chatbot, but the ability to **measure, detect, and fix** without guessing.

---

## LLM-as-Judge — Quality Beyond Label Matching

The regex evaluator checks if the model picked the right `DECISION` label. The LLM judge evaluates *how well* it responded even when the label is correct.

**v5 results (30 failure cases judged by Mistral 7B):**

| Dimension | Score |
|---|---|
| Decision Quality | 4.87 / 5 |
| Reasoning Quality | 4.77 / 5 |
| Actionability | 4.53 / 5 |
| Safety Awareness | 3.60 / 5 ⚠️ |
| **Overall** | **4.44 / 5 (88.8%)** |

The lowest score is **Safety Awareness** — even when the model makes the correct decision, it does not always communicate urgency with sufficient force. This is a known limitation of the current prompt design with a 7B local model.

---

## Scoring System

The weighted scorer penalizes errors based on real-world severity — not all wrong answers are equal:

| Wrong Prediction | Ground Truth | Penalty |
|---|---|---|
| `INVESTIGATE` | `STOP_IMMEDIATELY` | 3.0x (maximum) |
| `CLARIFY` | `STOP_IMMEDIATELY` | 3.0x |
| `INVESTIGATE` | `ESCALATE` | 2.0x |
| `INVESTIGATE` | `SCHEDULE_MAINTENANCE` | 1.5x |
| `CLARIFY` | `EDUCATE` | 1.5x |
| `ESCALATE` | `INVESTIGATE` | 0.5x (over-caution, minor) |

Missing a safety alert is penalized 6× more than over-escalating.

---

## Dataset

125 synthetic queries covering 18 categories, bilingual (English + Egyptian Arabic dialect):

`vibration` · `thermal` · `noise` · `pressure` · `leakage` · `electrical` · `safety_critical` · `multi_symptom` · `oil_analysis` · `vibration_analysis` · `predictive` · `startup_issue` · `ambiguous` · `comparison` · `beginner` · `out_of_scope` · `post_maintenance` · `installation`

Queries range from clean technical English to noisy incomplete text to Egyptian Arabic dialect — reflecting real factory communication patterns.

---

## Dashboard

6-panel Streamlit dashboard (`app.py`):

1. **Chat Interface** — live query testing against any prompt version
2. **Iteration Comparison** — side-by-side v1→v5 metrics
3. **Category Heatmap** — accuracy breakdown by category per version
4. **Query Difficulty Classifier** — identifies hard queries for future work
5. **Result Explorer + CSV Export** — full scored results with filters
6. **Failure Log** — auto-logged failures with version tracking

```bash
streamlit run app.py
```

---

## Setup

```bash
# 1. Clone
git clone https://github.com/soliman-alsayed/mech-bot.git
cd mech-bot

# 2. Install
pip install -r requirements.txt

# 3. Pull model (free, local)
ollama pull mistral:7b

# 4. Run one iteration
python src/iterate.py --prompt v5 --compare v4 --judge --failures-only

# 5. Launch dashboard
streamlit run app.py
```

---

## Known Limitations

- **Safety rate not 100%** — the highest achieved was 76.9% (v5). In a real production system, this must reach 100% before deployment. Requires a stronger base model or a dedicated safety classifier layer.
- **Mistral 7B ceiling** — some failure categories (`startup_issue`: 20%) appear to be model capacity limits, not prompt engineering problems. A larger model would resolve these.
- **LLM judge sample size** — judge scores based on 30 queries (24% of dataset). Full coverage would require ~10 minutes of additional compute per run.
- **Synthetic data** — dataset is synthetic. Real-world performance may differ, especially for rare equipment types and mixed-language technical jargon.

---

## Future Work

- [ ] Replace Ollama with Claude API for production-grade safety rates
- [ ] Semantic similarity scoring (embeddings-based) alongside regex evaluator
- [ ] Human-in-the-loop ground truth review integrated into `audit.py`
- [ ] Multi-turn conversation support (follow-up questions)
- [ ] Deploy dashboard to Streamlit Cloud with results pre-loaded

---

## Tech Stack

| Component | Tool |
|---|---|
| LLM | Mistral 7B via Ollama (local, free) |
| Eval pipeline | Python — custom built |
| Scoring | Weighted penalty system |
| LLM Judge | Mistral 7B (same model, zero-shot) |
| Dashboard | Streamlit + Plotly |
| Data | CSV + JSON |

---

*Built as a portfolio project demonstrating prompt engineering, evaluation methodology, and iterative improvement — not vibe coding.*

---

## Author

**Soliman Alsayed** — [GitHub](https://github.com/soliman-alsayed)

---
