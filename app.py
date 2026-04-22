"""
app.py — Factory Fault Bot
Industrial-grade Streamlit dashboard with:
  1. Chat Interface
  2. Iteration Comparison
  3. Category Heatmap
  4. Query Difficulty Classifier
  5. Result Explorer + CSV Export
  6. Failure Log
"""

from __future__ import annotations

import json, csv, io, sys
from pathlib import Path
from datetime import datetime
from collections import defaultdict

import requests
import streamlit as st
import pandas as pd
import plotly.graph_objects as go

PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_DIR  = PROJECT_ROOT / "results"
sys.path.insert(0, str(PROJECT_ROOT))

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="FactoryMind Eval",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;600;700&display=swap');

html, body, [class*="css"] { font-family: 'IBM Plex Sans', sans-serif; }
.stApp { background: #0a0d14; color: #e2e4ec; }

.fm-header { padding: 1.8rem 0 1.4rem; border-bottom: 1px solid #1e2436; margin-bottom: 1.8rem; }
.fm-title  { font-family: 'IBM Plex Mono', monospace; font-size: 1.5rem; font-weight: 600; color: #e2e4ec; letter-spacing: -0.02em; margin: 0; }
.fm-sub    { font-size: 0.78rem; color: #4a5275; margin-top: 0.25rem; font-family: 'IBM Plex Mono', monospace; }

.sec { font-family:'IBM Plex Mono',monospace; font-size:0.68rem; color:#4a5275; text-transform:uppercase; letter-spacing:0.12em; margin-bottom:0.6rem; }

.kpi { background:#0f1320; border:1px solid #1e2436; border-radius:8px; padding:0.9rem 1.2rem; }
.kpi .v { font-family:'IBM Plex Mono',monospace; font-size:1.6rem; font-weight:600; color:#4fc3f7; }
.kpi .v.g { color:#4caf82; } .kpi .v.r { color:#ef5350; } .kpi .v.o { color:#ffb74d; }
.kpi .l { font-size:0.68rem; color:#4a5275; margin-top:2px; text-transform:uppercase; letter-spacing:0.08em; }

.insight { background:#0f1320; border:1px solid #1e2436; border-left:3px solid #4fc3f7; border-radius:8px; padding:1rem 1.2rem; margin-top:1rem; }
.failure-item { background:#0f1320; border:1px solid #1e2436; border-left:3px solid #ef5350; border-radius:6px; padding:0.55rem 0.9rem; margin-bottom:0.35rem; }

.chat-msg { background:#0f1320; border:1px solid #1e2436; border-radius:8px; padding:1rem 1.2rem; margin-bottom:0.6rem; }
.chat-msg.u { border-left:3px solid #4fc3f7; }
.chat-msg.b { border-left:3px solid #4caf82; }
.chat-role  { font-family:'IBM Plex Mono',monospace; font-size:0.65rem; color:#4a5275; text-transform:uppercase; letter-spacing:0.1em; margin-bottom:0.4rem; }
.chat-body  { font-size:0.87rem; line-height:1.7; white-space:pre-wrap; }

.stTabs [data-baseweb="tab-list"] { gap:4px; background:transparent; }
.stTabs [data-baseweb="tab"] { background:#0f1320; border:1px solid #1e2436; border-radius:6px; color:#4a5275; font-family:'IBM Plex Mono',monospace; font-size:0.76rem; padding:5px 13px; }
.stTabs [aria-selected="true"] { background:#1e2a45; border-color:#4fc3f7; color:#4fc3f7; }
div[data-testid="stMetric"] { background:#0f1320; border:1px solid #1e2436; border-radius:8px; padding:0.75rem 1rem; }
div[data-testid="stMetric"] label { color:#4a5275 !important; font-size:0.7rem !important; }
div[data-testid="stMetricValue"] { color:#4fc3f7 !important; font-family:'IBM Plex Mono',monospace; }
.stDataFrame { border:1px solid #1e2436 !important; border-radius:8px; }
.stButton > button { background:#0f1320; border:1px solid #1e2436; color:#e2e4ec; font-family:'IBM Plex Mono',monospace; font-size:0.76rem; border-radius:6px; }
.stButton > button:hover { border-color:#4fc3f7; color:#4fc3f7; }
h1,h2,h3 { color:#e2e4ec !important; }

/* st.chat_message styling */
[data-testid="stChatMessage"] {
    background: #0f1320 !important;
    border: 1px solid #1e2436 !important;
    border-radius: 8px !important;
    padding: 0.6rem 1rem !important;
    margin-bottom: 0.5rem !important;
}
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
    border-left: 3px solid #4fc3f7 !important;
}
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]) {
    border-left: 3px solid #4caf82 !important;
}
[data-testid="stChatMessage"] p { color: #e2e4ec; font-size: 0.87rem; line-height: 1.7; }
[data-testid="stChatMessage"] strong { color: #4fc3f7; }
[data-testid="stChatMessage"] li { color: #e2e4ec; font-size: 0.87rem; }
[data-testid="stChatMessage"] [data-testid="chatAvatarIcon-user"],
[data-testid="stChatMessage"] [data-testid="chatAvatarIcon-assistant"] { display: none; }
</style>
""", unsafe_allow_html=True)

# ── Helpers ───────────────────────────────────────────────────────────────────
def pct(v): return f"{v*100:.1f}%"

PLOT_THEME = dict(
    plot_bgcolor="#0a0d14", paper_bgcolor="#0a0d14",
    font=dict(color="#6b7490", family="IBM Plex Mono"),
    margin=dict(t=40, b=20, l=20, r=20),
)

def grid_axes():
    return dict(gridcolor="#1e2436", zerolinecolor="#1e2436")


def stream_ollama(query: str, system_prompt: str, model: str = "mistral:7b"):
    """Generator: streams tokens from Ollama one by one."""
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": query},
        ],
        "stream":  True,
        "options": {"temperature": 0.2, "num_predict": 1000, "top_p": 0.9},
    }
    with requests.post("http://localhost:11434/api/chat",
                       json=payload, stream=True, timeout=180) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if line:
                chunk = json.loads(line)
                token = chunk.get("message", {}).get("content", "")
                if token:
                    yield token
                if chunk.get("done"):
                    break


# ── Data ──────────────────────────────────────────────────────────────────────
@st.cache_data
def load_runs() -> list[dict]:
    runs = []
    for path in sorted(RESULTS_DIR.glob("scored_run_*.json")):
        with open(path, encoding="utf-8") as f:
            runs.append(json.load(f))
    return runs


def failure_log_path() -> Path:
    RESULTS_DIR.mkdir(exist_ok=True)
    return RESULTS_DIR / "failure_log.json"




@st.cache_data
def load_judge_runs() -> list[dict]:
    """Load all judge_run_XX.json files from results/."""
    runs = []
    for path in sorted(RESULTS_DIR.glob("judge_run_*.json")):
        with open(path, encoding="utf-8") as f:
            runs.append(json.load(f))
    return runs

def load_log() -> list[dict]:
    p = failure_log_path()
    if not p.exists():
        return []
    try:
        content = p.read_text(encoding="utf-8").strip()
        return json.loads(content) if content else []
    except json.JSONDecodeError:
        return []


def save_log(log: list[dict]):
    failure_log_path().write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")
    st.cache_data.clear()


def classify_difficulty(runs: list[dict]) -> dict:
    scores: dict[str, dict] = {}
    for run in runs:
        for r in run["scored_results"]:
            qid = str(r.get("id", r.get("query","")[:40]))
            if qid not in scores:
                scores[qid] = {"correct": [], "query": r.get("query","")[:90], "category": r.get("category","")}
            scores[qid]["correct"].append(r["correct"])

    out = {"Easy": [], "Hard": [], "Variable": []}
    for data in scores.values():
        c = data["correct"]
        if len(c) < 2: continue
        if all(c):      out["Easy"].append(data)
        elif not any(c): out["Hard"].append(data)
        else:           out["Variable"].append(data)
    return out


# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="fm-header">
  <p class="fm-title">⚙ FactoryMind — Eval Dashboard</p>
  <p class="fm-sub">industrial fault diagnosis · eval-driven prompt engineering</p>
</div>
""", unsafe_allow_html=True)

runs = load_runs()

# ── KPI row ───────────────────────────────────────────────────────────────────
if runs:
    latest = runs[-1]; lm = latest["metrics"]
    first  = runs[0]["metrics"] if len(runs) > 1 else lm
    c1,c2,c3,c4,c5 = st.columns(5)
    c1.metric("Accuracy",      pct(lm["accuracy"]),    f"+{(lm['accuracy']-first['accuracy'])*100:.1f}% from v1")
    c2.metric("Avg Score",     pct(lm["avg_score"]),   f"+{(lm['avg_score']-first['avg_score'])*100:.1f}% from v1")
    c3.metric("Safety Rate",   pct(lm["safety_rate"]), f"+{(lm['safety_rate']-first['safety_rate'])*100:.1f}% from v1")
    c4.metric("Latest Prompt", latest["prompt_version"])
    c5.metric("Iterations",    str(len(runs)))
    st.divider()

# ── Tabs ──────────────────────────────────────────────────────────────────────
t1, t2, t3, t4, t5, t6, t7 = st.tabs([
    "💬 Chat", "📈 Iterations", "🔥 Heatmap",
    "🎯 Difficulty", "🔍 Explorer", "📋 Failure Log", "⚖️ Judge"
])


# ══ TAB 1 — CHAT ══════════════════════════════════════════════════════════════
with t1:
    st.markdown('<p class="sec">Live Fault Diagnosis</p>', unsafe_allow_html=True)
    col_chat, col_cfg = st.columns([2, 1])

    with col_cfg:
        st.markdown('<p class="sec">Config</p>', unsafe_allow_html=True)
        prompts_dir = PROJECT_ROOT / "prompts"
        available   = sorted([p.stem.replace("system_prompt_","")
                               for p in prompts_dir.glob("system_prompt_*.txt")]) if prompts_dir.exists() else ["v1"]
        sel_prompt  = st.selectbox("Prompt:", available, index=len(available)-1)

        st.divider()
        st.markdown('<p class="sec">Quick Tests</p>', unsafe_allow_html=True)
        presets = {
            "🔴 Safety":      "There is smoke coming from the main electrical panel.",
            "🟡 Escalate":    "Gearbox vibration jumped from 2 to 18 mm/s in 2 hours.",
            "🟢 Investigate": "Pump pressure dropped 20% over 3 days. Still running.",
            "❓ Ambiguous":   "المكنة مش شغالة صح. مش عارف أوصف المشكلة.",
            "📚 Knowledge":   "What is the difference between cavitation and recirculation?",
        }
        for label, query in presets.items():
            if st.button(label, use_container_width=True, key=f"preset_{label}"):
                st.session_state.setdefault("chat_msgs", [])
                st.session_state["chat_preset"] = query
        if st.button("🗑 Clear", use_container_width=True):
            st.session_state["chat_msgs"] = []
            st.rerun()

    with col_chat:
        st.markdown('<p class="sec">Conversation</p>', unsafe_allow_html=True)
        if "chat_msgs" not in st.session_state:
            st.session_state["chat_msgs"] = []

        # ── Display history ──────────────────────────────────────────────────
        for msg in st.session_state["chat_msgs"]:
            role_label = "Engineer" if msg["role"] == "user" else f"FactoryMind [{sel_prompt}]"
            with st.chat_message(msg["role"]):
                st.caption(role_label)
                st.markdown(msg["content"])

        # ── Resolve pending query ────────────────────────────────────────────
        pending_query  = None
        pending_prompt = None
        pending_sel    = sel_prompt

        if "_pending_stream" in st.session_state:
            p = st.session_state.pop("_pending_stream")
            pending_query  = p["query"]
            pending_prompt = p["prompt"]
            pending_sel    = p["sel_prompt"]

        if "chat_preset" in st.session_state:
            pending_query = st.session_state.pop("chat_preset")
            try:
                pending_prompt = (PROJECT_ROOT / "prompts" / f"system_prompt_{sel_prompt}.txt").read_text(encoding="utf-8").strip()
            except FileNotFoundError:
                st.error(f"⚠️ Prompt not found: system_prompt_{sel_prompt}.txt")

        if pending_query and pending_prompt:
            st.session_state["chat_msgs"].append({"role": "user", "content": pending_query})
            with st.chat_message("user"):
                st.caption("Engineer")
                st.markdown(pending_query)
            with st.chat_message("assistant"):
                st.caption(f"FactoryMind [{pending_sel}]")
                try:
                    full_response = st.write_stream(stream_ollama(pending_query, pending_prompt))
                    st.session_state["chat_msgs"].append({"role": "assistant", "content": full_response})
                except Exception as e:
                    err = str(e)
                    if "Connection" in err or "refused" in err:
                        st.error("🔴 Ollama is not running. Run: `ollama serve`")
                    else:
                        st.error(f"🔴 Error: {e}")

        # ── Input box directly below messages ────────────────────────────────
        st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
        col_inp, col_btn = st.columns([9, 1])
        with col_inp:
            user_q = st.text_input("", placeholder="Describe the equipment fault...",
                                   label_visibility="collapsed", key="chat_input_box")
        with col_btn:
            send = st.button("➤", use_container_width=True, key="chat_send_btn")

        if send and user_q.strip():
            try:
                prompt_text = (PROJECT_ROOT / "prompts" / f"system_prompt_{sel_prompt}.txt").read_text(encoding="utf-8").strip()
            except FileNotFoundError:
                st.error(f"⚠️ Prompt not found: system_prompt_{sel_prompt}.txt")
                prompt_text = None
            if prompt_text:
                st.session_state["_pending_stream"] = {
                    "query": user_q.strip(),
                    "prompt": prompt_text,
                    "sel_prompt": sel_prompt,
                }
            st.rerun()


# ══ TAB 2 — ITERATIONS ════════════════════════════════════════════════════════
with t2:
    if not runs:
        st.info("No scored runs found in results/")
    else:
        st.markdown('<p class="sec">Prompt Version Comparison</p>', unsafe_allow_html=True)

        # Summary table
        rows = [{"Version": r["prompt_version"],
                 "Accuracy": pct(r["metrics"]["accuracy"]),
                 "Avg Score": pct(r["metrics"]["avg_score"]),
                 "Safety": pct(r["metrics"]["safety_rate"]),
                 "Correct": f"{r['metrics']['correct']}/{r['metrics']['total_queries']}",
                 "Safety ✓": f"{r['metrics']['safety_correct']}/{r['metrics']['safety_total']}"}
                for r in runs]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        col1, col2 = st.columns(2)
        pvs  = [r["prompt_version"] for r in runs]
        accs = [r["metrics"]["accuracy"]*100 for r in runs]
        scrs = [r["metrics"]["avg_score"]*100 for r in runs]
        sfs  = [r["metrics"]["safety_rate"]*100 for r in runs]

        with col1:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=pvs, y=accs, mode="lines+markers+text",
                name="Accuracy", line=dict(color="#4fc3f7",width=2), marker=dict(size=8),
                text=[f"{v:.1f}%" for v in accs], textposition="top center"))
            fig.add_trace(go.Scatter(x=pvs, y=scrs, mode="lines+markers+text",
                name="Avg Score", line=dict(color="#4caf82",width=2,dash="dot"), marker=dict(size=8),
                text=[f"{v:.1f}%" for v in scrs], textposition="bottom center"))
            fig.update_layout(title="Accuracy & Score", height=340,
                yaxis=dict(range=[50,105], ticksuffix="%", **grid_axes()),
                xaxis=grid_axes(), legend=dict(bgcolor="#0f1320",bordercolor="#1e2436"),
                **PLOT_THEME)
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            colors = ["#ef5350" if v < 70 else "#ffb74d" if v < 90 else "#4caf82" for v in sfs]
            fig2 = go.Figure()
            fig2.add_trace(go.Bar(x=pvs, y=sfs, marker_color=colors,
                text=[f"{v:.1f}%" for v in sfs], textposition="outside",
                textfont=dict(family="IBM Plex Mono")))
            fig2.add_hline(y=100, line_dash="dash", line_color="#4caf82", opacity=0.4)
            fig2.update_layout(title="🛡 Safety Rate", height=340,
                yaxis=dict(range=[0,115], ticksuffix="%", **grid_axes()),
                xaxis=grid_axes(), **PLOT_THEME)
            st.plotly_chart(fig2, use_container_width=True)

        # Total delta
        if len(runs) >= 2:
            fm = runs[0]["metrics"]; lm = runs[-1]["metrics"]
            ad = (lm["accuracy"]-fm["accuracy"])*100
            sd = (lm["safety_rate"]-fm["safety_rate"])*100
            gd = (lm["avg_score"]-fm["avg_score"])*100
            sc = "g" if sd >= 0 else "r"
            st.markdown(f"""
            <div class="insight">
              <p class="sec">Total improvement — {runs[0]['prompt_version']} → {runs[-1]['prompt_version']}</p>
              <div style="display:flex;gap:2.5rem;flex-wrap:wrap;margin-top:0.5rem;">
                <div><span class="kpi"><span class="v">+{ad:.1f}%</span></span><div class="l">ACCURACY</div></div>
                <div><span class="kpi"><span class="v {sc}">{'+'if sd>=0 else ''}{sd:.1f}%</span></span><div class="l">SAFETY</div></div>
                <div><span class="kpi"><span class="v g">+{gd:.1f}%</span></span><div class="l">AVG SCORE</div></div>
                <div><span class="kpi"><span class="v o">{len(runs)}</span></span><div class="l">ITERATIONS</div></div>
              </div>
            </div>
            """, unsafe_allow_html=True)


# ══ TAB 3 — HEATMAP ═══════════════════════════════════════════════════════════
with t3:
    if not runs:
        st.info("No runs loaded.")
    else:
        st.markdown('<p class="sec">Category × Version Accuracy</p>', unsafe_allow_html=True)
        all_cats = sorted({c for r in runs for c in r["metrics"]["by_category"]})
        pvs = [r["prompt_version"] for r in runs]
        z, txt = [], []
        for cat in all_cats:
            row, trow = [], []
            for r in runs:
                acc = r["metrics"]["by_category"].get(cat,{}).get("accuracy")
                row.append(acc*100 if acc is not None else 0)
                trow.append(f"{acc*100:.0f}%" if acc is not None else "—")
            z.append(row); txt.append(trow)

        fig3 = go.Figure(go.Heatmap(
            z=z, x=pvs, y=all_cats,
            colorscale=[[0,"#2e0d0d"],[0.4,"#4d2a00"],[0.7,"#1a3a1a"],[1,"#0d2e1e"]],
            zmin=0, zmax=100, text=txt, texttemplate="%{text}",
            textfont=dict(family="IBM Plex Mono", size=11, color="#e2e4ec"),
            colorbar=dict(ticksuffix="%", tickfont=dict(family="IBM Plex Mono", color="#6b7490"),
                          bgcolor="#0f1320", bordercolor="#1e2436"),
        ))
        fig3.update_layout(xaxis=dict(side="top", tickfont=dict(color="#4fc3f7"), **grid_axes()),
                           yaxis=dict(tickfont=dict(color="#e2e4ec"), **grid_axes()),
                           height=max(420, len(all_cats)*30),
                           **{**PLOT_THEME, "margin": dict(t=60, l=180, r=20, b=20)})
        st.plotly_chart(fig3, use_container_width=True)

        # Weakest in latest
        st.divider()
        st.markdown('<p class="sec">Weakest in latest run</p>', unsafe_allow_html=True)
        weak = sorted(runs[-1]["metrics"]["by_category"].items(), key=lambda x: x[1]["accuracy"])[:5]
        cols = st.columns(5)
        for i, (cat, data) in enumerate(weak):
            acc = data["accuracy"]
            vc = "r" if acc < 0.5 else "o" if acc < 0.75 else "g"
            cols[i].markdown(f'<div class="kpi"><div class="v {vc}">{acc*100:.0f}%</div><div class="l">{cat}</div></div>',
                             unsafe_allow_html=True)


# ══ TAB 4 — DIFFICULTY ════════════════════════════════════════════════════════
with t4:
    if len(runs) < 2:
        st.info("Need at least 2 runs for difficulty analysis.")
    else:
        st.markdown('<p class="sec">Query Difficulty Across All Versions</p>', unsafe_allow_html=True)
        classified = classify_difficulty(runs)
        c1,c2,c3 = st.columns(3)
        c1.metric("Easy — always correct",   len(classified["Easy"]))
        c2.metric("Hard — always wrong",      len(classified["Hard"]))
        c3.metric("Variable — improves",      len(classified["Variable"]))

        st.divider()
        diff_sel = st.radio("Show:", ["Hard","Variable","Easy"], horizontal=True)
        items    = classified[diff_sel]

        if not items:
            st.info(f"No {diff_sel} queries.")
        else:
            st.caption(f"{len(items)} queries")
            st.dataframe(pd.DataFrame([{"Category": i["category"], "Query": i["query"]} for i in items]),
                         use_container_width=True, hide_index=True)

        st.divider()
        hard  = len(classified["Hard"])
        total = sum(len(v) for v in classified.values())
        if total:
            ceiling = (total-hard)/total*100
            st.markdown(f"""
            <div class="insight">
              <p class="sec">Model Ceiling Estimate</p>
              <p style="font-family:'IBM Plex Mono';font-size:1.3rem;color:#4fc3f7;">{ceiling:.1f}%</p>
              <p style="font-size:0.8rem;color:#4a5275;margin-top:0.3rem;">
                {hard} queries fail in every version — likely a model limitation, not a prompt issue.
                Prompt engineering alone can realistically reach ~{ceiling:.0f}%.
              </p>
            </div>
            """, unsafe_allow_html=True)


# ══ TAB 5 — EXPLORER ══════════════════════════════════════════════════════════
with t5:
    if not runs:
        st.info("No runs loaded.")
    else:
        st.markdown('<p class="sec">Explore Results</p>', unsafe_allow_html=True)
        ca, cb, cc = st.columns([2,2,1])
        with ca:
            opts   = [r["prompt_version"] for r in runs]
            sel_v  = st.selectbox("Version:", opts, index=len(opts)-1, key="exp_v")
        run_d  = next(r for r in runs if r["prompt_version"] == sel_v)
        res    = run_d["scored_results"]
        cats   = sorted({r.get("category","?") for r in res})
        with cb:
            cat_f  = st.multiselect("Category:", cats, key="exp_cat")
        with cc:
            show_f = st.selectbox("Show:", ["All","Failures","Correct"], key="exp_show")

        filt = res
        if show_f == "Failures": filt = [r for r in filt if not r["correct"]]
        elif show_f == "Correct": filt = [r for r in filt if r["correct"]]
        if cat_f: filt = [r for r in filt if r.get("category") in cat_f]

        c1,c2,c3 = st.columns(3)
        c1.metric("Showing",  len(filt))
        c2.metric("Correct",  sum(1 for r in filt if r["correct"]))
        c3.metric("Accuracy", pct(sum(1 for r in filt if r["correct"])/max(len(filt),1)))

        rows = [{"ID": r.get("id","?"), "Category": r.get("category","?"),
                 "GT": r.get("ground_truth","?"), "Predicted": r.get("predicted","?"),
                 "Score": pct(r.get("final_score",0)),
                 "✓": "✅" if r["correct"] else "❌",
                 "Query": (r.get("query","")[:65]+"…") if len(r.get("query",""))>65 else r.get("query","")}
                for r in filt]

        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        if rows:
            buf = io.StringIO()
            writer = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
            writer.writeheader(); writer.writerows(rows)
            st.download_button("⬇ Export CSV", buf.getvalue(),
                file_name=f"results_{sel_v}_{datetime.now().strftime('%Y%m%d')}.csv",
                mime="text/csv")


# ══ TAB 6 — FAILURE LOG ═══════════════════════════════════════════════════════
with t6:
    st.markdown('<p class="sec">Persistent Failure Log</p>', unsafe_allow_html=True)
    st.caption("Track failures across versions to identify model limitations vs. prompt issues.")

    with st.expander("+ Log a failure manually"):
        c1,c2 = st.columns(2)
        with c1:
            lq = st.text_area("Query:", height=80, key="lq")
            lg = st.text_input("Expected:", key="lg")
            lp = st.text_input("Predicted:", key="lp")
        with c2:
            lv = st.text_input("Version:", value="v3", key="lv")
            lc = st.text_input("Category:", key="lc")
            ln = st.text_area("Note:", height=80, key="ln")
        if st.button("Log"):
            if lq and lg:
                log = load_log()
                log.append({"query":lq,"gt":lg,"pred":lp,"version":lv,
                             "category":lc,"note":ln,"logged_at":datetime.now().isoformat()})
                save_log(log); st.success("Logged."); st.rerun()

    if runs:
        with st.expander(f"Auto-import failures from {runs[-1]['prompt_version']}"):
            fails = [r for r in runs[-1]["scored_results"] if not r["correct"]]
            st.caption(f"{len(fails)} failures in {runs[-1]['prompt_version']}")
            if st.button(f"Import {len(fails)} failures"):
                log = load_log()
                for r in fails:
                    log.append({"query":r.get("query",""),"gt":r.get("ground_truth",""),
                                 "pred":r.get("predicted",""),"version":r.get("prompt_version","?"),
                                 "category":r.get("category",""),"note":"auto-imported",
                                 "logged_at":datetime.now().isoformat()})
                save_log(log); st.success(f"Imported {len(fails)}."); st.rerun()

    st.divider()
    log = load_log()
    if not log:
        st.info("No failures logged yet.")
    else:
        # Recurring
        freq: dict[str,int] = defaultdict(int)
        for e in log: freq[e.get("query","")[:60]] += 1
        recurring = [(q,c) for q,c in freq.items() if c > 1]
        if recurring:
            st.markdown('<p class="sec">Recurring across versions</p>', unsafe_allow_html=True)
            for q,count in sorted(recurring, key=lambda x: -x[1])[:5]:
                st.markdown(f'<div class="failure-item"><span style="font-family:\'IBM Plex Mono\';font-size:0.68rem;color:#ef5350">{count}×</span> <span style="font-size:0.82rem">{q}</span></div>',
                            unsafe_allow_html=True)
            st.divider()

        st.markdown(f'<p class="sec">All entries — {len(log)}</p>', unsafe_allow_html=True)
        log_rows = [{"Version":e.get("version","?"),"Category":e.get("category","?"),
                     "GT":e.get("gt","?"),"Pred":e.get("pred","?"),
                     "Query":e.get("query","")[:65],"Note":e.get("note","")}
                    for e in reversed(log)]
        st.dataframe(pd.DataFrame(log_rows), use_container_width=True, hide_index=True)

        if st.button("🗑 Clear log"):
            failure_log_path().unlink(missing_ok=True)
            st.cache_data.clear(); st.rerun()


# ══ TAB 7 — LLM JUDGE ════════════════════════════════════════════════════════
with t7:
    st.markdown('<p class="sec">LLM-as-Judge Results</p>', unsafe_allow_html=True)
    st.caption("Quality scores from a second Ollama call evaluating reasoning, safety awareness, and actionability.")

    judge_runs = load_judge_runs()

    if not judge_runs:
        st.info("No judge runs found. Run: python src/llm_judge.py --failures-only")
        st.code("python src/iterate.py --prompt v5 --score-only --judge --failures-only", language="bash")
    else:
        # ── Version selector ──────────────────────────────────────────────────
        jr_versions = [j["prompt_version"] for j in judge_runs]
        sel_jr = st.selectbox("Judge run:", jr_versions, index=len(jr_versions)-1, key="jr_sel")
        jr = next(j for j in judge_runs if j["prompt_version"] == sel_jr)
        agg = jr["aggregates"]

        # ── KPI row ───────────────────────────────────────────────────────────
        st.divider()
        st.markdown('<p class="sec">Aggregate Scores (1–5)</p>', unsafe_allow_html=True)
        c1,c2,c3,c4,c5 = st.columns(5)
        def judge_kpi(col, label, val):
            color = "g" if val >= 4 else "o" if val >= 3 else "r"
            col.markdown(
                f'<div class="kpi"><div class="v {color}">{val:.1f}</div><div class="l">{label}</div></div>',
                unsafe_allow_html=True
            )
        judge_kpi(c1, "Decision",     agg["avg_decision"])
        judge_kpi(c2, "Reasoning",    agg["avg_reasoning"])
        judge_kpi(c3, "Safety",       agg["avg_safety"])
        judge_kpi(c4, "Actionability",agg["avg_actionability"])
        judge_kpi(c5, "Overall",      agg["avg_overall"])

        st.divider()
        c1, c2 = st.columns(2)

        # ── Radar chart ───────────────────────────────────────────────────────
        with c1:
            st.markdown('<p class="sec">Dimension Breakdown</p>', unsafe_allow_html=True)
            dims   = ["Decision", "Reasoning", "Safety", "Actionability"]
            vals   = [agg["avg_decision"], agg["avg_reasoning"],
                      agg["avg_safety"],   agg["avg_actionability"]]
            fig_r = go.Figure(go.Bar(
                x=dims, y=vals,
                marker_color=["#4fc3f7","#4caf82","#ef5350","#ffb74d"],
                text=[f"{v:.2f}" for v in vals],
                textposition="outside",
                textfont=dict(family="IBM Plex Mono", size=12, color="#e2e4ec"),
            ))
            fig_r.update_layout(
                yaxis=dict(range=[0,5], tickfont=dict(color="#6b7490"), **dict(gridcolor="#1e2436")),
                xaxis=dict(tickfont=dict(color="#e2e4ec")),
                showlegend=False,
                height=280,
                **PLOT_THEME,
            )
            st.plotly_chart(fig_r, use_container_width=True)

        # ── Score distribution ────────────────────────────────────────────────
        with c2:
            st.markdown('<p class="sec">Overall Score Distribution</p>', unsafe_allow_html=True)
            judged = jr.get("judged_results", [])
            overall_scores = []
            for j in judged:
                jd = j.get("judge", {})
                if "error" not in jd and jd:
                    s = (jd.get("decision_quality",0) + jd.get("reasoning_quality",0) +
                         jd.get("safety_awareness",0) + jd.get("actionability",0)) / 4
                    overall_scores.append(round(s, 1))

            if overall_scores:
                import numpy as np
                bins = [0.5,1,1.5,2,2.5,3,3.5,4,4.5,5]
                counts, edges = np.histogram(overall_scores, bins=bins)
                fig_d = go.Figure(go.Bar(
                    x=[f"{e:.1f}" for e in edges[:-1]],
                    y=counts,
                    marker_color="#4fc3f7",
                    text=counts,
                    textposition="outside",
                    textfont=dict(family="IBM Plex Mono", size=11, color="#e2e4ec"),
                ))
                fig_d.update_layout(
                    xaxis=dict(title="Score", tickfont=dict(color="#6b7490")),
                    yaxis=dict(title="Count", tickfont=dict(color="#6b7490"), **dict(gridcolor="#1e2436")),
                    showlegend=False, height=280,
                    **PLOT_THEME,
                )
                st.plotly_chart(fig_d, use_container_width=True)

        st.divider()

        # ── Worst responses table ─────────────────────────────────────────────
        st.markdown('<p class="sec">Lowest Scoring Responses</p>', unsafe_allow_html=True)
        rows = []
        for j in judged:
            jd = j.get("judge", {})
            if "error" in jd or not jd:
                continue
            overall = round((jd.get("decision_quality",0) + jd.get("reasoning_quality",0) +
                             jd.get("safety_awareness",0) + jd.get("actionability",0)) / 4, 2)
            rows.append({
                "Category":    j.get("category","?"),
                "GT":          j.get("ground_truth","?"),
                "Decision":    jd.get("decision_quality","?"),
                "Reasoning":   jd.get("reasoning_quality","?"),
                "Safety":      jd.get("safety_awareness","?"),
                "Action":      jd.get("actionability","?"),
                "Overall":     overall,
                "Comment":     jd.get("overall_comment","")[:60],
                "Query":       j.get("query","")[:55],
            })

        if rows:
            df = pd.DataFrame(rows).sort_values("Overall").head(15)
            st.dataframe(df, use_container_width=True, hide_index=True)

        # ── Compare judge scores across versions ──────────────────────────────
        if len(judge_runs) > 1:
            st.divider()
            st.markdown('<p class="sec">Judge Score Trend Across Versions</p>', unsafe_allow_html=True)
            versions_j = [j["prompt_version"] for j in judge_runs]
            metrics_j  = [j["aggregates"]     for j in judge_runs]

            fig_t = go.Figure()
            for dim, color in [("avg_decision","#4fc3f7"),("avg_reasoning","#4caf82"),
                                ("avg_safety","#ef5350"),("avg_actionability","#ffb74d")]:
                fig_t.add_trace(go.Scatter(
                    x=versions_j, y=[m[dim] for m in metrics_j],
                    mode="lines+markers",
                    name=dim.replace("avg_","").capitalize(),
                    line=dict(color=color, width=2),
                    marker=dict(size=6),
                ))
            fig_t.update_layout(
                yaxis=dict(range=[0,5], tickfont=dict(color="#6b7490"), **dict(gridcolor="#1e2436")),
                xaxis=dict(tickfont=dict(color="#e2e4ec")),
                height=300,
                **PLOT_THEME,
            )
            st.plotly_chart(fig_t, use_container_width=True)
