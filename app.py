"""Industrial Process Advisor: operator console, outlook, transfer, evidence, audit and onboarding in one app.

    streamlit run app.py

All data is synthetic. The replay streams a held-out period of a simulated plant, in that
plant's native units, through the same adapters a real historian feed would use.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yaml

from padvisor import registry
from padvisor.adapters import to_canonical_frame
from padvisor.advisor import Advisor
from padvisor.audit import AuditLog, shift_summary
from padvisor.config import ROOT, SIGNALS, available_plants, load_plant, production_view, validate_config
from padvisor.forecast48 import MIN_HISTORY, Forecast48
from padvisor.impact import power_table, shifts_needed
from padvisor.knowledge import KnowledgeBase, polished_summary

RESULTS, DATA = ROOT / "results", ROOT / "data"
GREEN, AMBER, RED, BLUE, GREY = "#1D9E75", "#BA7517", "#D85A30", "#378ADD", "#888780"
HISTORY = MIN_HISTORY
REASONS = ["", "Already tried", "Not feasible right now", "Disagree with the diagnosis", "Equipment issue",
           "Waiting for the technologist", "Other"]
CLASS_LABELS = {"ok": "Normal", "overheat": "Overheat / burn", "undercooked": "Undercooked",
                "moisture": "Moisture out of spec", "mechanical": "Drive / steam fault"}

st.set_page_config(page_title="Industrial Process Advisor", page_icon="🏭", layout="wide")


def rj(name: str):
    f = RESULTS / name
    return json.loads(f.read_text()) if f.exists() else None


# ------------------------------------------------------------------ cached resources
@st.cache_resource
def get_kb() -> KnowledgeBase:
    return KnowledgeBase()


@st.cache_resource
def get_forecast() -> Forecast48 | None:
    d = registry.ARTIFACTS / "_shared" / "forecast48"
    return Forecast48.load(d) if (d / "forecast48.json").exists() else None


@st.cache_resource
def get_advisor(plant: str, version: str) -> Advisor:
    return Advisor(plant, version, forecast=get_forecast(), kb=get_kb())


@st.cache_data
def get_replay(plant: str) -> tuple[pd.DataFrame, np.ndarray]:
    cfg = load_plant(plant)
    raw = pd.read_csv(DATA / f"replay_{plant}.csv")
    return to_canonical_frame(raw, cfg).reset_index(drop=True), raw["fault_truth"].to_numpy()


def moments(df: pd.DataFrame, fault: np.ndarray) -> list[tuple[str, int]]:
    """Interesting moments: onset of each deviation and of each sensor problem."""
    out = []
    lab = df["label"].to_numpy()
    n = len(df)
    i = HISTORY
    while i < n - 12:
        if lab[i] != "ok" and lab[i - 1] == "ok":
            j = i
            while j < n and lab[j] != "ok":
                j += 1
            if j - i >= 4:
                out.append((f"{df['timestamp'].iloc[i]:%d %b %H:%M} · {CLASS_LABELS[lab[i]]}", min(i + 2, n - 1)))
            i = j
        i += 1
    i = HISTORY
    while i < n - 12:
        if fault[i] and not fault[i - 1]:
            j = i
            while j < n and fault[j]:
                j += 1
            if j - i >= 10:
                out.append((f"{df['timestamp'].iloc[i]:%d %b %H:%M} · sensor problem", min(i + 10, n - 1)))
            i = j
        i += 1
    return sorted(out, key=lambda m: m[1])


# ------------------------------------------------------------------ sidebar
plants = [p for p in available_plants() if registry.get_latest(p)]
if not plants:
    st.error("No trained models found. Run `python scripts/build_all.py` first, or unzip the prebuilt release asset into this folder.")
    st.stop()
if not all((DATA / f"replay_{p}.csv").exists() for p in plants):
    st.error("Replay data is missing (`data/replay_<plant>.csv`). Run `python scripts/build_all.py --stages data` or unzip the prebuilt release asset.")
    st.stop()

with st.sidebar:
    st.title("🏭 Industrial Process Advisor")
    plant = st.selectbox("Plant", plants, format_func=lambda p: load_plant(p)["name"])
    cfg = load_plant(plant)
    version = registry.get_latest(plant)
    advisor = get_advisor(plant, version)
    mode = st.selectbox("Operating mode", list(cfg["modes"]), index=list(cfg["modes"]).index(cfg["policy"]["default_mode"]),
                        help="Changes how quality, throughput, energy and effort are weighted when ranking actions.")
    st.caption(f"Model {version} · {advisor.art.status.replace('_', ' ')} · config {advisor.cfg_hash}")

    df, fault = get_replay(plant)
    mom = moments(df, fault)
    st.subheader("Replay")
    labels = [m[0] for m in mom]
    st.session_state.setdefault("pos", mom[0][1] if mom else HISTORY + 12)
    pick = st.selectbox("Jump to a moment", ["(choose)"] + labels)
    if pick != "(choose)" and st.session_state.get("_last_pick") != (plant, pick):
        st.session_state["pos"] = dict(mom)[pick]
        st.session_state["_last_pick"] = (plant, pick)
    pos = st.slider("Time", HISTORY, len(df) - 1, key="pos", help="One step = 5 minutes of plant time.")
    st.caption(f"{df['timestamp'].iloc[pos]:%a %d %b %Y %H:%M} · recipe {df['recipe'].iloc[pos]}")

    window = df.iloc[pos - 11:pos + 1].copy()
    history = df.iloc[pos - HISTORY + 1:pos + 1]
    with st.expander("Edit current readings (what-if)"):
        override = st.checkbox("Override the latest reading")
        if override:
            for s in SIGNALS:
                v = float(window[s].iloc[-1])
                span = max(abs(v) * 0.35, 1.0)
                window.iloc[-1, window.columns.get_loc(s)] = st.slider(
                    f"{cfg['signals'][s]['label']} ({cfg['signals'][s]['unit']})", v - span, v + span, v, key=f"ov_{plant}_{s}")

advice = advisor.advise(window, mode=mode, history=history)
audit = AuditLog()
truth = df["label"].iloc[pos]

tab_op, tab_out, tab_tr, tab_ev, tab_au, tab_on = st.tabs(
    ["Operator", "Outlook", "Transfer", "Evidence", "Audit & knowledge", "Onboard a plant"])

# ================================================================== Operator
with tab_op:
    st.header(cfg["name"])
    st.caption("SYNTHETIC DATA · replay of a held-out period · advice is computed live from the last 60 minutes of readings")
    status, msg = advice["status"], advice["message"]
    if status == "ok":
        st.success(f"Process normal. Risk of a deviation: {advice['risk']:.0%}.")
    elif status == "warn":
        st.warning(f"Watch: risk {advice['risk']:.0%}, likely {CLASS_LABELS[advice['top_class']]}. {msg}")
    elif status == "alert":
        st.error(f"Alert: risk {advice['risk']:.0%}, likely {CLASS_LABELS[advice['top_class']]}. {msg}")
    elif status == "sensor_fault":
        st.warning(f"Sensor problem. {msg}")
    else:
        st.warning(f"Unfamiliar situation. {msg}")

    if "probs" in advice:
        h = advice["horizon_risk"]
        c = st.columns(5)
        c[0].metric("Risk now", f"{advice['risk']:.0%}")
        for col, (m, r) in zip(c[1:4], sorted(h.items())):
            col.metric(f"In {m} min", f"{r:.0%}")
        cs = advice["conformal_set"]
        c[4].metric("Confidence", "clear" if len(cs) == 1 else "unsure", help="Classes the model cannot rule out: " + ", ".join(cs))
        st.caption(f"Simulator truth (not available in production): **{CLASS_LABELS[truth]}** · calculated in {advice['latency_ms']:.0f} ms (target: under 15 s)")

    left, right = st.columns([3, 2], gap="large")
    with left:
        st.subheader("What to do")
        if status == "ok":
            st.info("No action needed. Keep monitoring.")
        for i, rec in enumerate(advice["recs"], 1):
            with st.container(border=True):
                a, b = st.columns([3, 1])
                with a:
                    st.markdown(f"**{i}. {rec['name']}**" + ("  ·  🔸 Pareto-optimal" if rec["pareto"] else ""))
                    for ch in rec["changes"]:
                        st.caption(f"{ch['label']}: {ch['now']:.2f} → about {ch['expected']:.2f} {ch['unit']} in 30 min "
                                   f"(response source: {ch['gain_source']})")
                    dt_txt = f" · stops the line {rec['downtime_min']} min" if rec["downtime_min"] else ""
                    st.caption(f"Effect in about {rec['eta_min']} min{dt_txt} · modelled net benefit {rec['benefit']:,.0f} {cfg['economics']['currency']} per hour")
                with b:
                    st.metric("Risk after", f"{rec['risk_after']:.0%}", delta=f"{-rec['gain'] * 100:+.0f} pp", delta_color="inverse")
                reason = st.selectbox("Reason if declined", REASONS, key=f"why_{advice['advice_id']}_{rec['id']}", label_visibility="collapsed")
                b1, b2, _ = st.columns([1, 1, 2])
                for btn, decision in ((b1, "applied"), (b2, "rejected")):
                    if btn.button("✅ Applied" if decision == "applied" else "⛔ Declined", key=f"{decision}_{advice['advice_id']}_{rec['id']}", width="stretch"):
                        audit.log_advice(advice, window)
                        audit.log_decision(advice["advice_id"], plant, decision, rec["id"], reason=reason if decision == "rejected" else "",
                                           note=f"{advice.get('top_class')} deviation, risk {advice['risk']:.0%}", ts=str(advice["time"]))
                        st.toast("Decision written to the audit log")
        if status in ("warn", "alert", "novel") and not advice["recs"] and not msg:
            st.warning("No standard action is recommended. Call the technologist.")
        if advice["flags"]["interlocks"]:
            st.error("Safety interlock active: " + " ".join(advice["flags"]["interlocks"]))
        blocked = [o for o in advice["options"] if o["blocked"]]
        if blocked:
            with st.expander(f"Blocked by guardrails ({len(blocked)})"):
                for o in blocked:
                    st.markdown(f"**{o['name']}**: " + " ".join(o["blocked"]))
        if status == "sensor_fault":
            rows = [{"Signal": cfg["signals"][s]["label"], "Status": v} for s, v in advice.get("quality", {}).get("status", {}).items()]
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        if advice["knowledge"]:
            with st.expander("Matching instructions"):
                for k in advice["knowledge"]:
                    st.markdown(f"**{k['title']}** · {k['source']}")
                    st.caption(k["text"][:500])
    with right:
        if "probs" in advice:
            st.subheader("Outcome probabilities")
            P = advice["probs"]
            order = sorted(P, key=P.get)
            fig = go.Figure(go.Bar(x=[P[c] for c in order], y=[CLASS_LABELS[c] for c in order], orientation="h",
                                   marker_color=[GREEN if c == "ok" else RED for c in order],
                                   text=[f"{P[c]:.0%}" for c in order], textposition="outside"))
            fig.update_layout(height=250, margin=dict(l=0, r=30, t=5, b=0), xaxis=dict(range=[0, 1.18], tickformat=".0%", showgrid=False),
                              plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, width="stretch")
        if advice["shap"]:
            with st.expander("Why the model thinks so"):
                rows = list(reversed(advice["shap"]))
                fig = go.Figure(go.Bar(x=[r["shap"] for r in rows], y=[f"{r['label']} = {r['value']:.2f}" for r in rows], orientation="h",
                                       marker_color=[RED if r["shap"] > 0 else GREEN for r in rows]))
                fig.update_layout(height=280, margin=dict(l=0, r=10, t=5, b=0), plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(fig, width="stretch")
                st.caption("Contribution to the likely deviation type. Red raises the risk, green lowers it. Features are relative to the recipe, in tolerances.")
    with st.expander("All options and their trade-offs"):
        opt = pd.DataFrame([{"Action": o["name"], "Risk after": o["risk_after"], "Quality cost": o["cost"]["quality"],
                             "Throughput cost": o["cost"]["throughput"], "Energy cost": o["cost"]["energy"],
                             "Net benefit": o["benefit"], "Pareto": o["pareto"], "Blocked": bool(o["blocked"])} for o in advice["options"]])
        st.dataframe(opt.style.format({"Risk after": "{:.0%}", "Quality cost": "{:.0f}", "Throughput cost": "{:.0f}", "Energy cost": "{:.0f}", "Net benefit": "{:.0f}"}),
                     hide_index=True, width="stretch")
        st.caption(f"Money per hour in {cfg['economics']['currency']}. Net benefit = cost of doing nothing minus cost of the option, weighted by the mode.")

# ================================================================== Outlook
with tab_out:
    st.header("Outlook")
    out = advice.get("outlook") or {}
    ind = out.get("indicators", {})
    c1, c2 = st.columns(2)
    w = ind.get("wear")
    with c1:
        st.subheader("Drive wear trajectory")
        if w:
            msgs = {"stable": "Stable", "rising": "Rising", "alarm_within_48h": "Alarm level expected within 48 hours", "above_alarm": "Above the alarm level"}
            st.metric("Vibration vs alarm level", f"{w['level_vs_alarm']:.0%}", delta=f"{w['slope_per_day'] * 100:+.0f} pp per day", delta_color="inverse")
            st.write(msgs[w["state"]] + (f" (about {w['days_to_alarm']:.1f} days)" if w["days_to_alarm"] else ""))
        st.caption("Robust trend of 72 hours of vibration extrapolated to the alarm level. Needs no training, so it works on day one.")
    with c2:
        st.subheader("Humidity")
        hu = ind.get("humidity")
        if hu:
            st.metric("24 h mean hall humidity", f"{hu['mean_24h']:.0f} %")
            st.write({"humid_spell": "Humid spell: moisture risk is elevated", "dry_spell": "Dry spell: dough may dry out", "typical": "Typical"}[hu["state"]])
    hist_plot = history.iloc[-864:]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist_plot["timestamp"], y=hist_plot["vibration"] / cfg["vibration"]["alarm"], name="Vibration / alarm", line=dict(color=RED)))
    fig.add_trace(go.Scatter(x=hist_plot["timestamp"], y=hist_plot["humidity"] / 100, name="Humidity (share)", line=dict(color=BLUE)))
    fig.add_hline(y=1.0, line_dash="dot", line_color=GREY)
    fig.update_layout(height=280, margin=dict(l=0, r=0, t=10, b=0), plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", legend=dict(orientation="h"))
    st.plotly_chart(fig, width="stretch")
    st.subheader("48-hour defect outlook (XGBoost)")
    m = out.get("model")
    fc = (rj("forecast.json") or {}).get("evaluation", {}).get(plant)
    if m and out.get("model_validated"):
        st.metric("Expected share of off-spec product, next 48 h", f"{m['share']:.0%}", help=f"80% interval {m['lo']:.0%} to {m['hi']:.0%}")
    else:
        st.warning("This forecast has not passed its validation gate for this plant, so its number is hidden. "
                   "Only the physical indicators above are shown." + (f" Measured skill versus a constant baseline: {fc['skill_vs_constant']:+.0%}." if fc else ""))
    if fc:
        st.caption("Honest note: on this synthetic data most deviations come from random disturbances that nothing can predict two days ahead. "
                   "The module is wired in and gated, so on real data it appears only where it demonstrably beats a constant baseline.")
        fa = rj("forecast.json")["evaluation"]
        st.dataframe(pd.DataFrame([{"Plant": p, "MAE model": v["mae_model"], "MAE constant": v["mae_constant"], "Skill": v["skill_vs_constant"],
                                    "AUC (high-risk days)": v["auc_high"], "Validated": v["validated"]} for p, v in fa.items()]),
                     hide_index=True, width="stretch")

# ================================================================== Transfer
with tab_tr:
    st.header("Moving between plants")
    tr = rj("transfer.json")
    if not tr:
        st.info("Run `python scripts/build_all.py --stages transfer` to produce the transfer study.")
    else:
        sm = tr["summary"]
        c = st.columns(4)
        c[0].metric("In-plant AUC (upper bound)", f"{sm['mean']['auc_in_plant']:.3f}")
        c[1].metric("Zero-shot, relative features", f"{sm['mean']['auc_zero_shot']:.3f}", delta=f"{-sm['mean']['transfer_loss_relative']:+.3f}")
        c[2].metric("Zero-shot, absolute features", f"{sm['mean']['auc_zero_shot_absolute']:.3f}", delta=f"{-sm['mean']['transfer_loss_absolute_features']:+.3f}")
        c[3].metric("Plants tested", len(sm["per_target"]))
        target = st.selectbox("Target plant (model trained on the other three)", list(sm["per_target"]), index=list(sm["per_target"]).index("pastry_d") if "pastry_d" in sm["per_target"] else 0)
        dfr = pd.DataFrame(tr["rows"])
        g = dfr[dfr.target == target]
        up = float(g[g.strategy == "in_plant"]["auc"].iloc[0])
        fig = go.Figure()
        colors = {"finetune": GREEN, "scratch": GREY, "calib_only": BLUE}
        for strat, col in colors.items():
            s = g[g.strategy == strat].sort_values("weeks")
            fig.add_trace(go.Scatter(x=s["weeks"], y=s["auc"], mode="lines+markers", name=strat.replace("_", " "), line=dict(color=col)))
        zs = g[g.strategy == "zero_shot"]["auc"].iloc[0]
        fig.add_hline(y=up, line_dash="dot", line_color=GREY, annotation_text="in-plant (6 weeks)")
        fig.add_trace(go.Scatter(x=[0], y=[zs], mode="markers", name="zero-shot", marker=dict(size=11, color=RED)))
        fig.update_layout(height=340, xaxis_title="Weeks of the new plant's own data", yaxis_title="AUC, deviation vs normal",
                          margin=dict(l=0, r=0, t=10, b=0), plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", legend=dict(orientation="h"))
        st.plotly_chart(fig, width="stretch")
        st.dataframe(g.assign(strategy=g.strategy.str.replace("_", " "))[["strategy", "weeks", "auc", "ece", "logloss", "coverage", "set_size"]]
                     .rename(columns={"auc": "AUC", "ece": "ECE", "coverage": "Conformal coverage", "set_size": "Set size"}),
                     hide_index=True, width="stretch")
        pt = sm["per_target"][target]
        st.caption(f"Weeks of local data needed to get within 0.005 AUC of the in-plant model by fine-tuning: **{pt['weeks_to_within_0.005_auc']}**. "
                   "ECE is calibration error: lower is better. Plants in this study differ mainly in size of effects, lags and units, "
                   "so real plants may transfer worse; the leave-one-plant-out protocol is the part to reuse.")

# ================================================================== Evidence
with tab_ev:
    st.header("Evidence")
    st.subheader("Shadow-mode gates for this plant")
    meta = advisor.art.metadata
    gates = meta.get("gates", {})
    if gates:
        gt = pd.DataFrame([{"Gate": k, "Value": v["value"], "Rule": f"{'≥' if v['rule'] == 'min' else '≤'} {v['threshold']}", "Passed": v["passed"] if v.get("measured", True) else "not measured"}
                           for k, v in gates.items() if k != "_all_passed"])
        st.dataframe(gt, hide_index=True, width="stretch")
        rec = meta["shadow"]["recommendation"]
        if rec is None:
            st.info("Whether the advice fixes deviations cannot be measured offline on a real plant. It needs the randomised pilot below, then a manual approval.")
    if gates and meta["shadow"]["recommendation"]:
        st.caption(f"Top-1 advice resolved the deviation in {rec['advisor']:.0%} of {rec['n_cases']} cases, versus {rec['none']:.0%} with no action and {rec['random']:.0%} for a random action "
                   f"(simulator physics). False-alert rate on normal rows: {rec['false_alert_rate']:.0%}; no standard action found in {rec['escalated_share']:.0%} of cases.")
    pilot = rj("pilot.json")
    st.subheader("Simulated pilot, advisor ON vs OFF, randomised by shift")
    if pilot and plant in pilot["plants"]:
        p = pilot["plants"][plant]
        d, cst = p["defect_share"], p["cost"]
        c = st.columns(4)
        c[0].metric("Off-spec share, advisor OFF", f"{d['off_mean']:.1%}")
        c[1].metric("Off-spec share, advisor ON", f"{d['on_mean']:.1%}", delta=f"{-d['relative_reduction']:.0%}", delta_color="inverse" if d["relative_reduction"] > 0 else "normal")
        c[2].metric("95% interval of the difference", f"{d['ci95'][0] * 100:.1f} to {d['ci95'][1] * 100:.1f} pp")
        c[3].metric("Permutation p-value", f"{d['p_value']:.3f}")
        sh = pd.DataFrame(p["shifts"])
        fig = go.Figure()
        for arm, col in (("off", GREY), ("on", GREEN)):
            s = sh[sh.arm == arm]
            fig.add_trace(go.Box(y=s["defect_share"], name=f"advisor {arm.upper()}", marker_color=col, boxpoints="all", jitter=0.4))
        fig.update_layout(height=300, yaxis=dict(title="Off-spec share per shift", tickformat=".0%"), margin=dict(l=0, r=0, t=10, b=0),
                          plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", showlegend=False)
        st.plotly_chart(fig, width="stretch")
        sv = p["saving_per_month"]
        st.caption(f"{p['n_on']} ON and {p['n_off']} OFF shifts over {p['days']} days, operators followed {p['followed']} of {p['advisories_with_rec']} recommendations. "
                   f"Modelled saving about {sv['estimate']:,.0f} {p['currency']} per month (95% interval {sv['ci95'][0]:,.0f} to {sv['ci95'][1]:,.0f}). "
                   "This is a simulated protocol run: it shows how the analysis works, not what a real plant would gain.")
        st.subheader("Planning a real pilot")
        pl = pilot["planning"]
        c1, c2, c3 = st.columns(3)
        base = c1.number_input("Baseline off-spec share", 0.01, 0.9, round(pl["baseline_share"], 3), 0.005)
        sd = c2.number_input("Shift-to-shift SD", 0.005, 0.5, round(pl["sd_per_shift"], 3), 0.005)
        red = c3.slider("Reduction to detect", 0.05, 0.7, 0.25, 0.05)
        n = shifts_needed(base, sd, red)
        st.write(f"To detect a **{red:.0%}** reduction with 80% power you need about **{n} shifts per arm**, roughly **{int(np.ceil(2 * n / 3))} calendar days** of alternating shifts.")
        st.dataframe(pd.DataFrame(power_table(base, sd)).rename(columns={"relative_reduction": "Reduction", "shifts_per_arm": "Shifts per arm", "calendar_days": "Days"}),
                     hide_index=True, width="stretch")
    else:
        st.info("Run `python scripts/build_all.py --stages pilot` for the pilot.")
    rs = rj("response_study.json")
    st.subheader("How well do we learn what an action does?")
    if rs:
        names = {"flat_prior": "Flat prior (0.75)", "naive": "Naive before/after", "adjusted": "Adjusted for state", "rct_raw": "Randomised step tests", "final": "Final (shrunk)"}
        st.dataframe(pd.DataFrame([{"Estimator": names[k], "Bias": v["bias"], "MAE": v["mae"], "RMSE": v["rmse"], "n": v["n"]} for k, v in rs["overall"].items()]),
                     hide_index=True, width="stretch")
        st.caption(f"{rs['runs']}. Gain = share of a commanded change realised after 30 minutes. "
                   "Operator logs are confounded (operators act when things are bad, and bad things drift back by themselves), "
                   "so the naive estimate is biased upward and the state-adjusted one downward. Randomised step tests are unbiased but noisy where events are few. "
                   "The final estimate combines them with a prior and has the lowest error.")
    pol = rj("policy.json")
    if pol and plant in pol:
        st.subheader("Alerting policy: catch more or bother less")
        pp = pol[plant]
        front = pd.DataFrame(pp["front"])
        fig = go.Figure(go.Scatter(x=front["false_alert_rate"], y=front["fixed_share"], mode="lines+markers", marker_color=BLUE, name="Pareto front"))
        ch = pp["tuned"]["validation"]
        dv = pp["default"]["validation"]
        fig.add_trace(go.Scatter(x=[dv["false_alert_rate"]], y=[dv["fixed_share"]], mode="markers", marker=dict(size=12, color=GREY), name="default (validation)"))
        fig.add_trace(go.Scatter(x=[ch["false_alert_rate"]], y=[ch["fixed_share"]], mode="markers", marker=dict(size=12, color=GREEN), name="tuned (validation)"))
        fig.update_layout(height=300, xaxis=dict(title="False-alert rate on normal rows", tickformat=".0%"), yaxis=dict(title="Deviations fixed by the advice", tickformat=".0%"),
                          margin=dict(l=0, r=0, t=10, b=0), plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", legend=dict(orientation="h"))
        st.plotly_chart(fig, width="stretch")
        verdict = ("Adopted: it fixes clearly more deviations on the held-out split." if pp.get("adopted") else
                   "Not adopted: the gain over the default is below 1.5 pp on the held-out split, so the default stays.")
        st.caption(f"Multi-objective Optuna (NSGA-II), false alerts capped at {pp['max_false_alert']:.0%} on the tuning data. "
                   f"Best point: alert from {pp['tuned']['warn_risk']:.0%} risk, minimum gain {pp['tuned']['min_gain']:.0%}. {verdict} "
                   "The held-out split was also used for this decision, so these two points are not an independent test.")
    ood = rj("ood.json")
    if ood and plant in ood:
        o = ood[plant]
        st.subheader("Does it know what it has not seen?")
        st.write(f"Novel-regime detector on a never-seen regime ({o['novel_regime']}): AUC **{o['auc_normal_vs_novel']:.2f}**, "
                 f"flags **{o['flag_rate_novel']:.0%}** of novel rows versus **{o['flag_rate_normal']:.1%}** of normal rows.")

# ================================================================== Audit & knowledge
with tab_au:
    st.header("Audit and knowledge")
    ver = audit.verify()
    (st.success if ver["ok"] else st.error)(f"Audit chain {'intact' if ver['ok'] else 'BROKEN at record ' + str(ver['first_bad'])} · {ver['n']} records")
    recs = audit.read()
    if recs:
        flat = []
        for r in reversed(recs[-200:]):
            p = r["payload"]
            flat.append({"Time": r["ts"][:16], "Kind": r["kind"], "Plant": p.get("plant_id"), "Status/decision": p.get("status") or p.get("decision"),
                         "Action": p.get("action_id") or (p.get("recs") or [{}])[0].get("id") if p.get("recs") is not None else p.get("action_id"),
                         "Reason": p.get("reason"), "Model": p.get("model_version")})
        st.dataframe(pd.DataFrame(flat), hide_index=True, width="stretch")
        s = shift_summary(recs, plant)
        st.subheader("Shift summary")
        st.write(polished_summary(s["text"]))
    else:
        st.info("The log is empty. Press Applied or Declined under a recommendation on the Operator tab.")
    kb = get_kb()
    kb.add_incidents([r for r in recs if r["kind"] == "decision"])
    st.subheader("Search instructions and past incidents")
    q = st.text_input("Ask in plain words", placeholder="e.g. what to do when the crust is too dark")
    if q:
        for k in kb.search(q, k=4):
            with st.container(border=True):
                st.markdown(f"**{k['title']}** · {k['source']} · match {k['score']:.2f}")
                st.caption(k["text"][:600])
    st.subheader("Model versions")
    vers = registry.list_versions(plant)
    st.dataframe(pd.DataFrame([{"Version": v["version"], "Live": v["is_latest"], "Status": v["status"], "Created": v["created"][:16], "Days of data": v["trained_on"]["days"],
                                "Base model": v["base_model"], "Data snapshot": v["trained_on"]["snapshot"], "Notes": v["notes"]} for v in vers]),
                 hide_index=True, width="stretch")
    if len(vers) > 1 and st.button("Roll back to the previous version"):
        try:
            prev = registry.rollback(plant)
            audit.log_event(plant, "rollback", {"to": prev})
            st.success(f"Rolled back to {prev}. Reload the page to use it.")
        except ValueError as e:
            st.warning(str(e))

# ================================================================== Onboard a plant
with tab_on:
    st.header("Onboard a new plant")
    st.markdown("""
1. **Describe the plant** in one YAML file: columns and units, recipes, tolerances, limits, vibration levels, economics. Validate it below.
2. **Export about two weeks of history** from the historian as CSV in the plant's native format, plus inspection or lab outcomes per timestamp and, if available, the operators' action log.
3. **Run the pipeline**: `python scripts/onboard_plant.py --config configs/new.yaml --data new.csv`. It fine-tunes the pooled base model, calibrates on the plant's own data, fits the unfamiliar-situation detector, estimates action response, and measures shadow-mode metrics.
4. **Shadow period**: the version is `shadow_only` until it passes the gates in the config. Advice appears to operators only when it is `approved`.
5. **Pilot** with shift randomisation (Evidence tab) to prove the effect before relying on it.
""")
    default_yaml = yaml.safe_dump(production_view({k: v for k, v in load_plant("pastry_d").items() if k in
                                  ("plant_id", "name", "columns", "recipes", "tolerances", "limits", "vibration", "safety", "economics")}), sort_keys=False)
    txt = st.text_area("Plant config (YAML, only the values that differ from the family base)", default_yaml, height=300)
    if st.button("Validate config"):
        try:
            parsed = yaml.safe_load(txt)
            errs, warns = validate_config(load_plant(parsed))
            if errs:
                for e in errs:
                    st.error(e)
            else:
                st.success("Config is valid.")
            for w_ in warns:
                st.warning(w_)
        except Exception as e:  # noqa: BLE001
            st.error(f"Could not parse: {e}")
    st.download_button("Download this plant's config as a template", default_yaml, file_name="plant_template.yaml")
    ob = rj("onboarding.json")
    if ob and "pastry_d" in ob:
        st.subheader("Example: the new plant onboarded with two and then four weeks of data")
        rows = []
        for v, r in ob["pastry_d"].items():
            c = r["metrics"]["classification"]
            rows.append({"Version": v, "Status": r["status"], "AUC": c["auc_deviation"], "ECE": c["ece"], "Conformal coverage": c["conformal_coverage"],
                         "Advice resolves deviations": r["metrics"]["recommendation"]["advisor"]})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
