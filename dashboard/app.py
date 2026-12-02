"""CarePulse 30-Day Readmission Dashboard.
Run:  streamlit run app.py
Loads precomputed results from ./precomputed, so no training is needed and it opens instantly."""
import os, re, base64
import numpy as np, pandas as pd
import streamlit as st
import altair as alt
from sklearn.metrics import (f1_score, precision_score, recall_score, confusion_matrix,
                             roc_auc_score, roc_curve)
import carepulse_core as core

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(DATA_DIR, "assets")
_icon = os.path.join(ASSETS, "favicon.png")
st.set_page_config(page_title="CarePulse | Readmission Intelligence", page_icon=_icon if os.path.exists(_icon) else None,
                   layout="wide")
_V = tuple(int(x) for x in re.findall(r"\d+", st.__version__)[:2])
FULL = {"width": "stretch"} if _V >= (1, 50) else {"use_container_width": True}

# ───────── palette ─────────
NAVY, BLUE, TEAL, SKY, PALE, SLATE = "#1E3A8A", "#2563EB", "#14B8A6", "#93C5FD", "#EFF6FF", "#64748B"
ORANGE, ROSE, GREEN, AMBER, VIOLET, PINK, CYAN, LIME = ("#F97316", "#E11D48", "#10B981", "#F59E0B",
                                                         "#8B5CF6", "#EC4899", "#06B6D4", "#84CC16")
PAL = [BLUE, ORANGE, GREEN, ROSE, VIOLET, AMBER, CYAN, PINK, LIME, SLATE, TEAL, "#A855F7"]
TIERS = ["Low", "Moderate", "High", "Very high"]
TIER_COL = [GREEN, AMBER, ORANGE, ROSE]
THEME_COL = {"Transition of care": ORANGE, "Physiological instability": ROSE, "Disease burden": VIOLET,
             "Utilisation history": CYAN, "Case complexity": AMBER, "Demographics & admission": BLUE,
             "Data completeness": SLATE}


def _logo_b64():
    p = os.path.join(ASSETS, "logo.svg")
    if os.path.exists(p):
        with open(p, "rb") as f:
            return "data:image/svg+xml;base64," + base64.b64encode(f.read()).decode()
    return ""


LOGO = _logo_b64()

st.markdown(f"""
<style>
  .block-container {{padding-top: 1.2rem; padding-bottom: 2rem;}}
  h1, h2, h3 {{color: {NAVY}; font-weight: 650; letter-spacing: -0.01em;}}
  [data-testid="stSidebar"] {{background: linear-gradient(180deg, #EFF6FF 0%, #FFFFFF 100%);
                              border-right: 1px solid #DBEAFE;}}
  [data-testid="stMetric"] {{background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 12px;
                             padding: 12px 16px; box-shadow: 0 1px 3px rgba(15,23,42,0.06);}}
  [data-testid="stMetricLabel"] p {{color: {SLATE}; font-size: 0.82rem; text-transform: uppercase; letter-spacing: .04em;}}
  [data-testid="stMetricValue"] {{color: {NAVY}; font-weight: 700;}}
  .hero {{background: linear-gradient(120deg, {NAVY} 0%, {BLUE} 55%, {TEAL} 100%); border-radius: 16px;
          padding: 22px 28px; color: white; display: flex; align-items: center; gap: 20px; margin-bottom: 18px;
          box-shadow: 0 6px 18px rgba(37,99,235,0.25);}}
  .hero img {{width: 64px; height: 64px; filter: drop-shadow(0 2px 6px rgba(0,0,0,.25));}}
  .hero h1 {{color: white; margin: 0; font-size: 1.9rem;}}
  .hero p {{margin: 4px 0 0 0; opacity: .9; font-size: 1rem;}}
  .card {{border-radius: 12px; padding: 14px 16px; background: #FFFFFF; border: 1px solid #E2E8F0;
          border-top: 4px solid var(--c); box-shadow: 0 1px 3px rgba(15,23,42,0.06); height: 100%;}}
  .card .t {{font-size: .78rem; text-transform: uppercase; letter-spacing: .05em; color: var(--c); font-weight: 700;}}
  .card .b {{color: #0F172A; margin-top: 6px; font-size: .95rem;}}
  .pill {{display: inline-block; padding: 3px 12px; border-radius: 999px; color: white; font-weight: 600;
          font-size: .85rem;}}
  .flag {{border-left: 4px solid var(--c); background: #F8FAFC; padding: 8px 12px; border-radius: 6px;
          margin-bottom: 6px; color: #0F172A;}}
  .brand {{display:flex; align-items:center; gap:10px; margin-bottom: 4px;}}
  .brand img {{width: 44px; height: 44px;}}
  .brand .n {{font-size: 1.35rem; font-weight: 750; color: {NAVY}; line-height: 1;}}
  .brand .s {{font-size: .78rem; color: {SLATE};}}
</style>""", unsafe_allow_html=True)

_THEME = lambda: {"config": {
    "background": "white", "view": {"stroke": "transparent"},
    "axis": {"labelColor": "#334155", "titleColor": NAVY, "gridColor": "#EEF2F7", "domainColor": "#CBD5E1",
             "labelFontSize": 12, "titleFontSize": 12},
    "title": {"color": NAVY, "fontSize": 15, "anchor": "start", "fontWeight": 650},
    "legend": {"labelColor": "#334155", "titleColor": NAVY, "orient": "top"},
    "range": {"category": PAL}}}
try:
    alt.theme.register("carepulse", enable=True)(_THEME)
except Exception:
    alt.themes.register("carepulse", _THEME); alt.themes.enable("carepulse")


# ───────── data & precomputed results ─────────
@st.cache_data(show_spinner=False)
def get_data():
    return core.load_data(DATA_DIR)


@st.cache_resource(show_spinner=False)
def get_results():
    light = os.path.join(DATA_DIR, "precomputed")
    if os.path.exists(os.path.join(light, "meta.json")):
        return core.load_light(light)
    with st.spinner("Precomputed results not found. Training the pipeline once (2–4 min)…"):
        art = core.train_all(DATA_DIR)
        core.save_light(art, light)
    return art


try:
    train, test, sample = get_data()
except FileNotFoundError as e:
    st.error(f"{e}. Place train.csv, test.csv and sample_submission.csv next to app.py.")
    st.stop()

art = get_results()
y, oof, THR = np.asarray(art["y"]), np.asarray(art["oof"]), float(art["thr"])
test_prob = np.asarray(art["test_prob"])
HAS_MODELS = art.get("hgb_models") is not None


def tier(p):
    return pd.cut(np.asarray(p, dtype=float), [-1, THR * 0.5, THR, 0.6, 2], labels=TIERS)


def tier_color(t):
    return TIER_COL[TIERS.index(t)]


def hero(title, subtitle):
    st.markdown(f'<div class="hero"><img src="{LOGO}"/><div><h1>{title}</h1><p>{subtitle}</p></div></div>',
                unsafe_allow_html=True)


def cards(items):
    for col, (title, body, color) in zip(st.columns(len(items)), items):
        col.markdown(f'<div class="card" style="--c:{color}"><div class="t">{title}</div><div class="b">{body}</div></div>',
                     unsafe_allow_html=True)


def flag(text, color=ROSE):
    st.markdown(f'<div class="flag" style="--c:{color}">{text}</div>', unsafe_allow_html=True)


def kpis(items):
    for c, (label, value, help_) in zip(st.columns(len(items)), items):
        c.metric(label, value, help=help_)


def nice(s):
    return s.replace("_", " ")


def colored_hbar(df, x, yv, fmt=".3f", title="", sort="-x", domain=None, color_field=None, colors=None, height=None):
    xenc = alt.X(f"{x}:Q", title=nice(x), scale=alt.Scale(domain=domain) if domain else alt.Undefined,
                 axis=alt.Axis(format=fmt.replace(".1%", "%").replace(".0%", "%")) if "%" in fmt else alt.Undefined)
    cf = color_field or yv
    color = alt.Color(f"{cf}:N", legend=None,
                      scale=alt.Scale(range=colors) if colors else alt.Scale(range=PAL))
    base = alt.Chart(df).encode(y=alt.Y(f"{yv}:N", sort=sort, title=None), x=xenc,
                                tooltip=[yv, alt.Tooltip(x, format=fmt)])
    return (base.mark_bar(cornerRadiusEnd=4, clip=True).encode(color=color)
            + base.mark_text(align="left", dx=4, color="#334155").encode(text=alt.Text(x, format=fmt))
            ).properties(title=title, height=height or max(170, 32 * len(df)))


def donut(df, cat, val, colors, title="", center=None):
    base = alt.Chart(df).encode(theta=alt.Theta(f"{val}:Q", stack=True),
                                color=alt.Color(f"{cat}:N", scale=alt.Scale(domain=list(df[cat]), range=colors),
                                                legend=alt.Legend(title=None)),
                                tooltip=[cat, val])
    ch = base.mark_arc(innerRadius=70, outerRadius=115, cornerRadius=4, padAngle=0.01)
    if center:
        ch = ch + alt.Chart(pd.DataFrame({"t": [center]})).mark_text(fontSize=22, fontWeight="bold", color=NAVY).encode(text="t:N")
    return ch.properties(title=title, height=290)


def gauge(p, color):
    d = pd.DataFrame({"part": ["risk", "rest"], "v": [p, max(1 - p, 1e-6)]})
    arc = alt.Chart(d).mark_arc(innerRadius=78, outerRadius=105, cornerRadius=6).encode(
        theta="v:Q", color=alt.Color("part:N", scale=alt.Scale(domain=["risk", "rest"], range=[color, "#E2E8F0"]), legend=None),
        order=alt.Order("part:N", sort="descending"))
    txt = alt.Chart(pd.DataFrame({"t": [f"{p:.0%}"]})).mark_text(fontSize=34, fontWeight="bold", color=color).encode(text="t:N")
    return (arc + txt).properties(height=240)


# ───────── sidebar ─────────
with st.sidebar:
    st.markdown(f'<div class="brand"><img src="{LOGO}"/><div><div class="n">CarePulse</div>'
                f'<div class="s">Readmission Intelligence</div></div></div>', unsafe_allow_html=True)
    st.write("")
    page = st.radio("Navigation", ["Overview", "Patient Population", "Risk Factors", "Model Performance",
                                   "Patient Risk Lookup", "Discharge Cohort"], label_visibility="collapsed")
    st.divider()
    st.metric("Validation Macro F1", f"{art['f1']:.4f}")
    st.metric("Decision threshold", f"{THR:.3f}")
    st.caption("Stratified 5-fold out-of-fold estimates · Capital Youth Expo 2026")


# ═════════ Overview ═════════
if page == "Overview":
    hero("30-Day Readmission Risk", "Identify discharged patients most likely to return within 30 days, so care "
         "teams can act before they do.")
    exp_readmits = test_prob.sum()
    kpis([("Training discharges", f"{len(train):,}", "Q1–Q3 admissions"),
          ("Q4 discharges scored", f"{len(test):,}", "Winter-surge cohort"),
          ("Expected Q4 readmissions", f"{exp_readmits:,.0f}", "Sum of predicted probabilities"),
          ("Flagged for follow-up", f"{(test_prob >= THR).sum():,}", f"Risk ≥ {THR:.1%}"),
          ("Validation Macro F1", f"{art['f1']:.3f}", f"All-zeros baseline {art['naive']:.3f}")])
    st.write("")
    fu = train.followup_scheduled_days.isna()
    ama = train.discharge_disposition == "Against_Medical_Advice"
    cards([("Transition of care", f"No follow-up booked: <b>{train.loc[fu, core.TARGET].mean():.0%}</b> readmitted vs "
            f"{train.loc[~fu, core.TARGET].mean():.0%} with one.", ORANGE),
           ("Discharge against advice", f"<b>{train.loc[ama, core.TARGET].mean():.0%}</b> readmission rate, "
            f"twice the {y.mean():.0%} average.", ROSE),
           ("Winter surge", "Q4 has more emergency, respiratory and sepsis admissions, so more patients are flagged.", VIOLET),
           ("Decision threshold", f"Tuned to <b>{THR:.3f}</b> instead of 0.5. That alone lifts Macro F1 from "
            f"{f1_score(y, (oof >= .5).astype(int), average='macro'):.3f} to {art['f1']:.3f}.", TEAL)])
    st.write("")
    a, b = st.columns([2, 3])
    t = pd.Series(tier(test_prob)).value_counts().reindex(TIERS).fillna(0).astype(int).reset_index()
    t.columns = ["Tier", "Patients"]
    a.altair_chart(donut(t, "Tier", "Patients", TIER_COL, "Q4 cohort by risk tier",
                         center=f"{(test_prob >= THR).mean():.0%} flagged"), **FULL)
    hm = train.groupby(["primary_diagnosis_group", "admission_type"])[core.TARGET].agg(["mean", "size"]).reset_index()
    hm.columns = ["Diagnosis", "Admission", "Rate", "Patients"]
    hm["Diagnosis"] = hm.Diagnosis.map(nice); hm["Admission"] = hm.Admission.map(nice)
    base = alt.Chart(hm).encode(x=alt.X("Admission:N", title=None), y=alt.Y("Diagnosis:N", title=None))
    b.altair_chart((base.mark_rect(cornerRadius=3).encode(
        color=alt.Color("Rate:Q", scale=alt.Scale(scheme="turbo", domain=[0.05, 0.35]), legend=alt.Legend(format="%", title="Rate")),
        tooltip=["Diagnosis", "Admission", alt.Tooltip("Rate", format=".1%"), "Patients"])
        + base.mark_text(fontSize=11, color="white", fontWeight="bold").encode(text=alt.Text("Rate:Q", format=".0%")))
        .properties(title="Readmission rate: diagnosis × admission type", height=290), **FULL)
    st.subheader("How the model was built")
    cards([("1. Clinical features", f"Vital-sign deviations, shock index, premature-discharge and utilisation signals, "
            f"missing-data flags: {len(art['feats'])} features.", BLUE),
           ("2. Validation", "Stratified 5-fold cross-validation. Every reported score comes from patients the model "
            "never trained on.", GREEN),
           ("3. Model", "Gradient-boosted trees (3 seeds) blended 60/40 with a spline logistic regression.", VIOLET),
           ("4. Decision", "Threshold chosen to balance precision and recall for both classes.", ORANGE)])

# ═════════ Patient Population ═════════
elif page == "Patient Population":
    hero("Patient Population", "Who is being readmitted, and how the Q4 cohort differs from earlier quarters.")
    t1, t2, t3, t4 = st.tabs(["Readmission by group", "Clinical measures", "Risk heatmap", "Q1–Q3 vs Q4 case mix"])
    with t1:
        opts = core.CAT[:-1] + ["prior_inpatient_visits_12m", "comorbidity_count", "medication_changes_count"]
        c = st.selectbox("Group patients by", opts, format_func=lambda s: nice(s).capitalize())
        g = train.groupby(c)[core.TARGET].agg(["mean", "size"]).reset_index()
        g.columns = [c, "Readmission rate", "Patients"]
        g[c] = g[c].astype(str).map(nice)
        a, b = st.columns([3, 2])
        a.altair_chart(colored_hbar(g, "Readmission rate", c, fmt=".1%", title="Readmission rate by group")
                       + alt.Chart(pd.DataFrame({"r": [y.mean()]})).mark_rule(color=NAVY, strokeDash=[5, 4]).encode(x="r:Q"),
                       **FULL)
        b.altair_chart(alt.Chart(g).mark_arc(innerRadius=55, cornerRadius=3).encode(
            theta="Patients:Q", color=alt.Color(f"{c}:N", legend=alt.Legend(title=None, orient="bottom", columns=2)),
            tooltip=[c, "Patients"]).properties(title="Share of patients", height=330), **FULL)
        st.caption("Dashed line: overall readmission rate.")
    with t2:
        nums = ["systolic_bp_mmhg", "heart_rate_bpm", "body_temp_celsius", "oxygen_saturation_pct",
                "blood_glucose_mg_dl", "serum_creatinine_mg_dl", "crp_inflammation_mg_l", "hba1c_pct",
                "length_of_stay_days", "num_medications", "followup_scheduled_days", "days_since_last_discharge", "age_years"]
        n = st.selectbox("Measure", nums, format_func=nice)
        d = train[[n, core.TARGET]].dropna().copy()
        d["bin"] = pd.qcut(d[n], 12, duplicates="drop")
        g = d.groupby("bin", observed=True).agg(value=(n, "median"), rate=(core.TARGET, "mean"),
                                                patients=(n, "size")).reset_index(drop=True)
        line = alt.Chart(g).encode(x=alt.X("value:Q", title=nice(n), scale=alt.Scale(zero=False)),
                                   y=alt.Y("rate:Q", title="Readmission rate", axis=alt.Axis(format="%"), scale=alt.Scale(zero=False)))
        st.altair_chart((line.mark_area(opacity=0.25, color=alt.Gradient(gradient="linear", stops=[
                             alt.GradientStop(color="white", offset=0), alt.GradientStop(color=VIOLET, offset=1)], x1=1, x2=1, y1=1, y2=0))
                         + line.mark_line(color=VIOLET, strokeWidth=3)
                         + line.mark_circle(size=90).encode(color=alt.Color("rate:Q", scale=alt.Scale(scheme="plasma"), legend=None),
                           tooltip=[alt.Tooltip("value", format=".1f"), alt.Tooltip("rate", format=".1%"), "patients"])
                         + alt.Chart(pd.DataFrame({"r": [y.mean()]})).mark_rule(color=SLATE, strokeDash=[5, 4]).encode(y="r:Q"))
                        .properties(height=340, title=f"Readmission rate across {nice(n)}"), **FULL)
        miss = train[n].isna()
        if miss.any():
            flag(f"<b>{miss.mean():.1%}</b> of patients have no recorded {nice(n)}. Their readmission rate is "
                 f"<b>{train.loc[miss, core.TARGET].mean():.1%}</b> (overall {y.mean():.1%}).", ORANGE)
        a, b = st.columns(2)
        dd = train[[n, core.TARGET]].dropna().assign(Outcome=lambda x: np.where(x[core.TARGET] == 1, "Readmitted", "Not readmitted"))
        a.altair_chart(alt.Chart(dd).transform_density(n, groupby=["Outcome"], as_=[n, "density"]).mark_area(opacity=0.55)
                       .encode(x=alt.X(f"{n}:Q", title=nice(n)), y=alt.Y("density:Q", title=None),
                               color=alt.Color("Outcome:N", scale=alt.Scale(range=[BLUE, ROSE])))
                       .properties(height=260, title="Distribution by outcome"), **FULL)
        b.altair_chart(alt.Chart(dd).mark_boxplot(size=60, median={"color": "white"}).encode(
            x=alt.X("Outcome:N", title=None), y=alt.Y(f"{n}:Q", title=nice(n)),
            color=alt.Color("Outcome:N", scale=alt.Scale(range=[BLUE, ROSE]), legend=None))
            .properties(height=260, title="Spread by outcome"), **FULL)
    with t3:
        cats = ["primary_diagnosis_group", "admission_type", "discharge_disposition", "insurance_tier", "hospital_unit_code"]
        c1, c2 = st.columns(2)
        r_ = c1.selectbox("Rows", cats, index=0, format_func=lambda s: nice(s).capitalize())
        c_ = c2.selectbox("Columns", [x for x in cats if x != r_], index=1, format_func=lambda s: nice(s).capitalize())
        hm = train.groupby([r_, c_])[core.TARGET].agg(["mean", "size"]).reset_index()
        hm.columns = ["R", "C", "Rate", "Patients"]
        hm = hm[hm.Patients >= 15]
        base = alt.Chart(hm).encode(x=alt.X("C:N", title=nice(c_)), y=alt.Y("R:N", title=nice(r_)))
        st.altair_chart((base.mark_rect(cornerRadius=3).encode(
            color=alt.Color("Rate:Q", scale=alt.Scale(scheme="turbo"), legend=alt.Legend(format="%", title="Rate")),
            tooltip=["R", "C", alt.Tooltip("Rate", format=".1%"), "Patients"])
            + base.mark_text(fontSize=11, color="white", fontWeight="bold").encode(text=alt.Text("Rate:Q", format=".0%")))
            .properties(height=420, title="Readmission rate heatmap (cells with 15+ patients)"), **FULL)
    with t4:
        c = st.selectbox("Characteristic", ["primary_diagnosis_group", "admission_type", "discharge_disposition", "insurance_tier"],
                         format_func=lambda s: nice(s).capitalize())
        sh = pd.concat([train[c].value_counts(normalize=True).rename("Q1–Q3 (training)"),
                        test[c].value_counts(normalize=True).rename("Q4 (to score)")], axis=1).reset_index()
        sh.columns = [c, "Q1–Q3 (training)", "Q4 (to score)"]
        sh["Change"] = sh["Q4 (to score)"] - sh["Q1–Q3 (training)"]
        sh[c] = sh[c].map(nice)
        long = sh.melt(id_vars=[c, "Change"], var_name="Period", value_name="Share")
        a, b = st.columns([3, 2])
        a.altair_chart(alt.Chart(long).mark_bar(cornerRadiusEnd=3).encode(
            y=alt.Y(f"{c}:N", title=None), yOffset="Period:N", x=alt.X("Share:Q", axis=alt.Axis(format="%")),
            color=alt.Color("Period:N", scale=alt.Scale(range=[SKY, BLUE])),
            tooltip=[c, "Period", alt.Tooltip("Share", format=".1%")]).properties(height=380, title="Case mix"), **FULL)
        b.altair_chart(alt.Chart(sh).mark_bar(cornerRadius=3).encode(
            y=alt.Y(f"{c}:N", title=None, sort="-x"), x=alt.X("Change:Q", axis=alt.Axis(format="+%"), title="Q4 minus Q1–Q3"),
            color=alt.condition("datum.Change > 0", alt.value(ROSE), alt.value(GREEN)),
            tooltip=[c, alt.Tooltip("Change", format="+.1%")]).properties(height=380, title="Shift in Q4"), **FULL)

# ═════════ Risk Factors ═════════
elif page == "Risk Factors":
    hero("Risk Factors", "What the model relies on, grouped into clinical themes.")

    def theme_of(f):
        f = f.lower()
        if any(k in f for k in ["followup", "disposition", "ama"]): return "Transition of care"
        if any(k in f for k in ["sbp", "systolic", "hr_", "heart", "temp", "spo2", "oxygen", "shock", "abnormal", "unstable"]):
            return "Physiological instability"
        if any(k in f for k in ["comorbid", "glu", "glucose", "creatin", "hba1c", "crp", "diagnosis"]): return "Disease burden"
        if any(k in f for k in ["prior", "utiliz", "since_last", "recent"]): return "Utilisation history"
        if any(k in f for k in ["stay", "medic", "charges", "short", "premature"]): return "Case complexity"
        if f.startswith("miss") or "missing" in f: return "Data completeness"
        return "Demographics & admission"

    imp = art["imp"].copy()
    imp["Factor"] = imp.feature.map(nice)
    imp["Theme"] = imp.feature.map(theme_of)
    k = st.slider("Number of factors shown", 5, 30, 15)
    top = imp.head(k)
    a, b = st.columns([3, 2])
    a.altair_chart(alt.Chart(top).mark_bar(cornerRadiusEnd=4).encode(
        y=alt.Y("Factor:N", sort="-x", title=None), x=alt.X("importance:Q", title="Drop in AUC when the factor is shuffled"),
        color=alt.Color("Theme:N", scale=alt.Scale(domain=list(THEME_COL), range=list(THEME_COL.values()))),
        tooltip=["Factor", "Theme", alt.Tooltip("importance", format=".4f")]).properties(
        height=28 * k, title="Most influential factors"), **FULL)
    th = imp[imp.importance > 0].groupby("Theme").importance.sum().reset_index()
    b.altair_chart(donut(th, "Theme", "importance", [THEME_COL[t] for t in th.Theme], "Influence by clinical theme"), **FULL)
    st.subheader("Clinical interpretation")
    cards([("Transition of care", "Missing or late follow-up, discharge against medical advice.", ORANGE),
           ("Physiological instability", "Abnormal BP, heart rate, temperature or SpO₂ at discharge; high shock index.", ROSE),
           ("Disease burden", "Comorbidities, uncontrolled glucose, raised creatinine.", VIOLET),
           ("Utilisation history", "Recent discharge, prior inpatient and emergency visits.", CYAN),
           ("Case complexity", "Length of stay and number of medications.", AMBER)])
    st.subheader("How the model responds to a factor")
    Xtr, _, _ = core.prepare(train, test)
    nums = [c for c in art["feats"] if c not in core.CAT and Xtr[c].nunique() > 2]
    f = st.selectbox("Factor", nums, index=nums.index("abnormal_vitals") if "abnormal_vitals" in nums else 0, format_func=nice)
    d = pd.DataFrame({"v": Xtr[f], "p": oof, "y": y})
    miss = d[d.v.isna()]
    d = d.dropna()
    d["bin"] = pd.qcut(d.v, 12, duplicates="drop") if d.v.nunique() > 12 else d.v
    g = d.groupby("bin", observed=True).agg(value=("v", "median"), Predicted=("p", "mean"),
                                            Observed=("y", "mean"), patients=("y", "size")).reset_index(drop=True)
    long = g.melt(id_vars=["value", "patients"], value_vars=["Predicted", "Observed"], var_name="Series", value_name="rate")
    ch = alt.Chart(long).mark_line(point=alt.OverlayMarkDef(size=70), strokeWidth=3).encode(
        x=alt.X("value:Q", title=nice(f), scale=alt.Scale(zero=False)),
        y=alt.Y("rate:Q", title="Readmission rate", axis=alt.Axis(format="%"), scale=alt.Scale(zero=False)),
        color=alt.Color("Series:N", scale=alt.Scale(domain=["Predicted", "Observed"], range=[BLUE, ORANGE])),
        tooltip=["Series", alt.Tooltip("value", format=".2f"), alt.Tooltip("rate", format=".1%"), "patients"])
    st.altair_chart(ch.properties(height=330), **FULL)
    if len(miss):
        flag(f"Patients with <b>{nice(f)}</b> not recorded ({len(miss):,}): predicted {miss.p.mean():.1%}, "
             f"observed {miss.y.mean():.1%}. This group is not shown on the chart.", ORANGE)
    st.caption("Predicted risk (blue) tracking observed readmissions (orange) shows the model is well calibrated across the factor.")

# ═════════ Model Performance ═════════
elif page == "Model Performance":
    hero("Model Performance", "Validated on held-out patients with stratified 5-fold cross-validation.")
    t = st.slider("Decision threshold", 0.10, 0.70, float(round(THR, 3)), 0.005,
                  help="Patients with predicted risk at or above the threshold are flagged.")
    pred = (oof >= t).astype(int)
    cm = confusion_matrix(y, pred)
    kpis([("Macro F1", f"{f1_score(y, pred, average='macro'):.4f}", f"Best {art['f1']:.4f} at {THR:.3f}"),
          ("Readmissions caught", f"{recall_score(y, pred):.1%}", "Recall, readmission class"),
          ("Correct flags", f"{precision_score(y, pred, zero_division=0):.1%}", "Precision, readmission class"),
          ("Patients flagged", f"{pred.mean():.1%}", None),
          ("ROC-AUC", f"{roc_auc_score(y, oof):.3f}", "Threshold-independent")])
    a, b = st.columns([3, 2])
    ts = np.arange(0.05, 0.80, 0.01)
    mets = pd.DataFrame([{"threshold": x, "Macro F1": f1_score(y, (oof >= x).astype(int), average="macro"),
                          "Precision": precision_score(y, (oof >= x).astype(int), zero_division=0),
                          "Recall": recall_score(y, (oof >= x).astype(int))} for x in ts]).melt("threshold", var_name="Metric")
    a.altair_chart((alt.Chart(mets).mark_line(strokeWidth=3).encode(
        x=alt.X("threshold:Q", title="Threshold"), y=alt.Y("value:Q", title=None, axis=alt.Axis(format="%")),
        color=alt.Color("Metric:N", scale=alt.Scale(domain=["Macro F1", "Precision", "Recall"], range=[VIOLET, GREEN, ORANGE])),
        tooltip=["Metric", alt.Tooltip("threshold", format=".2f"), alt.Tooltip("value", format=".1%")])
        + alt.Chart(pd.DataFrame({"t": [t]})).mark_rule(color=NAVY, strokeWidth=2, strokeDash=[6, 3]).encode(x="t:Q"))
        .properties(height=320, title="Precision, recall and Macro F1 across thresholds"), **FULL)
    cmd = pd.DataFrame([(ai, pj, int(cm[i, j]), lab) for i, ai in enumerate(["No readmission", "Readmitted"])
                        for j, (pj, lab) in enumerate(zip(["Not flagged", "Flagged"],
                        [["Correctly cleared", "False alarm"], ["Missed", "Caught"]][i]))],
                       columns=["Actual", "Predicted", "Patients", "Outcome"])
    hm = alt.Chart(cmd).encode(x=alt.X("Predicted:N", title=None), y=alt.Y("Actual:N", title=None))
    b.altair_chart((hm.mark_rect(cornerRadius=6).encode(color=alt.Color("Outcome:N", legend=None, scale=alt.Scale(
        domain=["Correctly cleared", "False alarm", "Missed", "Caught"], range=[BLUE, AMBER, ROSE, GREEN])))
        + hm.mark_text(fontSize=22, color="white", fontWeight="bold", dy=-8).encode(text="Patients:Q")
        + hm.mark_text(fontSize=12, color="white", dy=14).encode(text="Outcome:N"))
        .properties(height=320, title="Outcomes on held-out patients"), **FULL)
    c, d = st.columns(2)
    fpr, tpr, _ = roc_curve(y, oof)
    roc = pd.DataFrame({"False positive rate": fpr, "True positive rate": tpr}).iloc[::max(1, len(fpr) // 600)]
    c.altair_chart((alt.Chart(roc).mark_area(opacity=0.18, color=BLUE).encode(x="False positive rate:Q", y="True positive rate:Q")
                    + alt.Chart(roc).mark_line(color=BLUE, strokeWidth=3).encode(x="False positive rate:Q", y="True positive rate:Q")
                    + alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(color=SLATE, strokeDash=[4, 4]).encode(x="x", y="y"))
                   .properties(height=300, title=f"ROC curve (AUC {roc_auc_score(y, oof):.3f})"), **FULL)
    order = np.argsort(-oof)
    gains = pd.DataFrame({"Patients flagged": np.arange(1, len(y) + 1) / len(y),
                          "Readmissions captured": np.cumsum(y[order]) / y.sum()}).iloc[::40]
    d.altair_chart((alt.Chart(gains).mark_area(opacity=0.2, color=GREEN).encode(
        x=alt.X("Patients flagged:Q", axis=alt.Axis(format="%")), y=alt.Y("Readmissions captured:Q", axis=alt.Axis(format="%")))
        + alt.Chart(gains).mark_line(color=GREEN, strokeWidth=3).encode(x="Patients flagged:Q", y="Readmissions captured:Q",
          tooltip=[alt.Tooltip("Patients flagged", format=".0%"), alt.Tooltip("Readmissions captured", format=".0%")])
        + alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(color=SLATE, strokeDash=[4, 4]).encode(x="x", y="y"))
        .properties(height=300, title="Gains: readmissions captured by calling the top-risk patients"), **FULL)
    e, f = st.columns(2)
    cal = pd.DataFrame({"p": oof, "y": y})
    cal["bin"] = pd.qcut(cal.p, 10, duplicates="drop")
    cg = cal.groupby("bin", observed=True).agg(Predicted=("p", "mean"), Observed=("y", "mean"), n=("y", "size")).reset_index(drop=True)
    e.altair_chart((alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(color=SLATE, strokeDash=[4, 4]).encode(x="x", y="y")
                    + alt.Chart(cg).mark_line(color=VIOLET, strokeWidth=3, point=alt.OverlayMarkDef(size=80, color=PINK)).encode(
                        x=alt.X("Predicted:Q", axis=alt.Axis(format="%"), title="Predicted risk"),
                        y=alt.Y("Observed:Q", axis=alt.Axis(format="%"), title="Observed readmission rate"),
                        tooltip=[alt.Tooltip("Predicted", format=".1%"), alt.Tooltip("Observed", format=".1%"), "n"]))
                   .properties(height=300, title="Calibration (10 risk deciles)"), **FULL)
    fold = pd.DataFrame({"Fold": [f"Fold {k+1}" for k in range(5)],
                         "Macro F1": [f1_score(y[art["folds"] == k], pred[art["folds"] == k], average="macro") for k in range(5)]})
    f.altair_chart(colored_hbar(fold, "Macro F1", "Fold", fmt=".3f", sort=None, domain=[0.70, 0.85],
                                title=f"Consistency across folds (spread {fold['Macro F1'].max()-fold['Macro F1'].min():.3f})"), **FULL)
    res = art["results"]
    st.altair_chart(colored_hbar(res, "OOF Macro F1", "Model", fmt=".4f", sort=None, domain=[0.75, 0.80],
                                 title="Model development: each step's out-of-fold Macro F1"), **FULL)
    st.dataframe(res, hide_index=True, **FULL)

# ═════════ Patient Risk Lookup ═════════
elif page == "Patient Risk Lookup":
    hero("Patient Risk Lookup", "Individual risk, what drives it, and what could change it.")
    tp = pd.DataFrame({core.ID: test[core.ID], "risk": test_prob}).sort_values("risk", ascending=False)
    a, b = st.columns([1, 3])
    order = a.radio("List patients", ["Highest risk first", "By ID"])
    ids = tp[core.ID].tolist() if order == "Highest risk first" else sorted(test[core.ID])
    pid = a.selectbox("Patient ID", ids)
    row = test[test[core.ID] == pid].reset_index(drop=True)
    r = row.iloc[0]
    base_p = float(tp.loc[tp[core.ID] == pid, "risk"].iloc[0])
    tr_ = str(tier([base_p])[0]); col = tier_color(tr_)
    rank = int((test_prob > base_p).sum()) + 1
    with b:
        g1, g2 = st.columns([2, 3])
        g1.altair_chart(gauge(base_p, col), **FULL)
        g2.markdown(f'<span class="pill" style="background:{col}">{tr_} risk</span>', unsafe_allow_html=True)
        g2.markdown(f"### {'Flag for follow-up' if base_p >= THR else 'Standard discharge'}")
        g2.markdown(f"Rank **{rank:,}** of {len(test):,} in the Q4 cohort (top {rank/len(test):.0%})  \n"
                    f"Decision threshold {THR:.1%} · cohort average {test_prob.mean():.1%}")
    st.subheader("Patient summary")
    fmt = lambda v, u="": "Not recorded" if pd.isna(v) else f"{v:g}{u}"
    cards([("Demographics & admission", f"Age {r.age_years}<br>{nice(r.admission_type)} admission<br>"
            f"{nice(r.primary_diagnosis_group)}<br>Unit {r.hospital_unit_code}<br>{nice(r.insurance_tier)}", BLUE),
           ("Vitals at discharge", f"Systolic BP {fmt(r.systolic_bp_mmhg, ' mmHg')}<br>Heart rate {fmt(r.heart_rate_bpm, ' bpm')}<br>"
            f"Temperature {fmt(r.body_temp_celsius, ' °C')}<br>SpO₂ {fmt(r.oxygen_saturation_pct, '%')}", ROSE),
           ("Laboratory", f"Glucose {fmt(r.blood_glucose_mg_dl, ' mg/dL')}<br>Creatinine {fmt(r.serum_creatinine_mg_dl, ' mg/dL')}<br>"
            f"HbA1c {fmt(r.hba1c_pct, '%')}<br>CRP {fmt(r.crp_inflammation_mg_l, ' mg/L')}", VIOLET),
           ("History & discharge", f"Comorbidities {r.comorbidity_count}<br>Prior inpatient (12m) {r.prior_inpatient_visits_12m}<br>"
            f"Length of stay {fmt(r.length_of_stay_days, ' d')}<br>Medications {r.num_medications}<br>"
            f"{nice(r.discharge_disposition)}<br>Follow-up {fmt(r.followup_scheduled_days, ' d')}", ORANGE)])
    st.write("")
    left, right = st.columns(2)
    with left:
        st.subheader("Clinical risk flags")
        flags = []
        if pd.isna(r.followup_scheduled_days): flags.append(("No follow-up appointment scheduled", ORANGE))
        elif r.followup_scheduled_days > 14: flags.append((f"Follow-up booked late ({r.followup_scheduled_days:g} days)", ORANGE))
        if r.discharge_disposition == "Against_Medical_Advice": flags.append(("Discharged against medical advice", ORANGE))
        if pd.notna(r.systolic_bp_mmhg) and (r.systolic_bp_mmhg < 90 or r.systolic_bp_mmhg > 160): flags.append(("Abnormal systolic blood pressure", ROSE))
        if r.heart_rate_bpm < 55 or r.heart_rate_bpm > 100: flags.append(("Abnormal heart rate", ROSE))
        if r.body_temp_celsius < 36 or r.body_temp_celsius > 38: flags.append(("Abnormal temperature", ROSE))
        if pd.notna(r.oxygen_saturation_pct) and r.oxygen_saturation_pct < 93: flags.append(("Low oxygen saturation", ROSE))
        if r.length_of_stay_days < 2 and r.admission_type == "Emergency": flags.append(("Short stay after emergency admission", AMBER))
        if r.comorbidity_count >= 5: flags.append((f"High comorbidity burden ({r.comorbidity_count})", VIOLET))
        if pd.notna(r.days_since_last_discharge) and r.days_since_last_discharge <= 30: flags.append(("Discharged within the previous 30 days", CYAN))
        for txt, c in flags or [("No rule-based risk flags for this patient", GREEN)]:
            flag(txt, c)
    with right:
        st.subheader("Similar past patients")
        num = ["age_years", "comorbidity_count", "prior_inpatient_visits_12m", "length_of_stay_days", "num_medications",
               "systolic_bp_mmhg", "heart_rate_bpm", "blood_glucose_mg_dl", "serum_creatinine_mg_dl"]
        med, sd = train[num].median(), train[num].std()
        Z = ((train[num].fillna(med) - med) / sd).values
        z = ((row[num].fillna(med) - med) / sd).values
        same = (train.primary_diagnosis_group == r.primary_diagnosis_group).values
        dist = np.sqrt(((Z - z) ** 2).sum(1)) + np.where(same, 0, 2.0)
        nn = np.argsort(dist)[:50]
        rate = train[core.TARGET].values[nn].mean()
        st.metric("Readmission rate among the 50 most similar training patients", f"{rate:.0%}",
                  f"{(rate - y.mean()) * 100:+.0f} pts vs average", delta_color="inverse")
        st.caption("Similarity uses age, comorbidities, prior admissions, stay, medications, vitals and labs, "
                   "favouring the same diagnosis group.")

    if HAS_MODELS:
        st.subheader("What drives this patient's risk")
        FACT = ["followup_scheduled_days", "discharge_disposition", "length_of_stay_days", "systolic_bp_mmhg", "heart_rate_bpm",
                "body_temp_celsius", "oxygen_saturation_pct", "blood_glucose_mg_dl", "serum_creatinine_mg_dl",
                "comorbidity_count", "prior_inpatient_visits_12m", "days_since_last_discharge", "num_medications"]

        @st.cache_data(show_spinner=False)
        def drivers(pid_):
            rr = test[test[core.ID] == pid_].reset_index(drop=True)
            variants = []
            for fct in FACT:
                v = rr.copy()
                v[fct] = train[fct].mode().iloc[0] if fct in core.CAT else train[fct].median()
                variants.append(v)
            ps = core.predict_rows(art, pd.concat(variants, ignore_index=True), train)
            return pd.DataFrame({"Factor": [nice(x) for x in FACT], "Effect": float(test_prob[(test[core.ID] == pid_).values][0]) - ps})

        dr = drivers(pid)
        dr = dr[dr.Effect.abs() >= 0.002].sort_values("Effect", ascending=False)
        if len(dr):
            st.altair_chart(alt.Chart(dr).mark_bar(cornerRadius=4).encode(
                y=alt.Y("Factor:N", sort="-x", title=None), x=alt.X("Effect:Q", title="Change in risk vs a typical patient (pts)",
                                                                  axis=alt.Axis(format="+%")),
                color=alt.condition("datum.Effect > 0", alt.value(ROSE), alt.value(GREEN)),
                tooltip=["Factor", alt.Tooltip("Effect", format="+.1%")]).properties(
                height=max(180, 30 * len(dr)), title="Red raises this patient's risk, green lowers it"), **FULL)
            st.caption("Each bar: how much the predicted risk changes if that one factor were set to the typical value "
                       "(median, or most common category), keeping everything else the same.")

        st.subheader("Scenario analysis")
        edit = row.copy()
        s1, s2, s3 = st.columns(3)
        fu = r.followup_scheduled_days
        no_fu = s1.checkbox("No follow-up scheduled", value=pd.isna(fu))
        edit["followup_scheduled_days"] = np.nan if no_fu else s1.number_input(
            "Follow-up in (days)", 0.0, 60.0, float(7 if pd.isna(fu) else fu), 1.0)
        edit["length_of_stay_days"] = s2.number_input("Length of stay (days)", 0.1, 30.0, float(r.length_of_stay_days), 0.5)
        opts = art["categories"]["discharge_disposition"]
        edit["discharge_disposition"] = s3.selectbox("Discharge disposition", opts, index=opts.index(r.discharge_disposition),
                                                     format_func=nice)
        new_p = float(core.predict_rows(art, edit, train)[0])
        kpis([("Current risk", f"{base_p:.1%}", None), ("Scenario risk", f"{new_p:.1%}", None),
              ("Change", f"{(new_p - base_p) * 100:+.1f} pts", None),
              ("Scenario decision", "Flag" if new_p >= THR else "Standard discharge", None)])
    else:
        st.caption("Risk drivers and scenario analysis need precomputed/models.joblib, which could not be loaded with "
                   "this scikit-learn version. All other results are unaffected.")

# ═════════ Discharge Cohort ═════════
elif page == "Discharge Cohort":
    hero("Q4 Discharge Cohort", "Prioritised follow-up worklist and care-capacity planning.")
    df = test.copy()
    df["Risk"] = test_prob
    df["Tier"] = tier(test_prob).astype(str)
    df["Flagged"] = test_prob >= THR
    counts = df.Tier.value_counts().reindex(TIERS).fillna(0).astype(int).reset_index()
    counts.columns = ["Tier", "Patients"]
    kpis([("Patients", f"{len(df):,}", None), ("Flagged for follow-up", f"{df.Flagged.sum():,}", None),
          ("Very high risk", f"{counts.Patients.iloc[3]:,}", "Risk above 60%"),
          ("Expected readmissions", f"{test_prob.sum():,.0f}", "Sum of predicted probabilities"),
          ("Expected among flagged", f"{test_prob[df.Flagged].sum():,.0f}", None)])
    a, b = st.columns([2, 3])
    a.altair_chart(donut(counts, "Tier", "Patients", TIER_COL, "Patients by risk tier",
                         center=f"{len(df):,}"), **FULL)
    g = df.groupby("primary_diagnosis_group").agg(rate=("Flagged", "mean")).reset_index()
    g.columns = ["Diagnosis", "Flag rate"]
    g["Diagnosis"] = g.Diagnosis.map(nice)
    b.altair_chart(colored_hbar(g, "Flag rate", "Diagnosis", fmt=".1%", title="Share flagged by diagnosis group"), **FULL)

    st.subheader("Care-capacity planner")
    cap = st.slider("Follow-up calls your team can make", 50, len(df), int(df.Flagged.sum()), 25)
    srt = np.sort(test_prob)[::-1]
    caught = srt[:cap].sum()
    kpis([("Patients contacted", f"{cap:,}", f"{cap/len(df):.0%} of the cohort"),
          ("Expected readmissions reached", f"{caught:,.0f}", f"of {srt.sum():,.0f} expected in total"),
          ("Share of readmissions reached", f"{caught/srt.sum():.0%}", None),
          ("Lowest risk contacted", f"{srt[cap-1]:.1%}", None)])
    curve = pd.DataFrame({"Calls": np.arange(1, len(srt) + 1), "Reached": np.cumsum(srt) / srt.sum()}).iloc[::20]
    st.altair_chart((alt.Chart(curve).mark_area(opacity=0.25, color=TEAL).encode(x="Calls:Q", y=alt.Y("Reached:Q", axis=alt.Axis(format="%"),
                     title="Expected readmissions reached"))
                     + alt.Chart(curve).mark_line(color=TEAL, strokeWidth=3).encode(x="Calls:Q", y="Reached:Q")
                     + alt.Chart(pd.DataFrame({"c": [cap]})).mark_rule(color=ROSE, strokeWidth=2).encode(x="c:Q"))
                    .properties(height=260, title="Calling patients in order of risk"), **FULL)

    st.subheader("Follow-up worklist")
    f1c, f2c, f3c = st.columns(3)
    tiers_sel = f1c.multiselect("Risk tier", TIERS, default=["High", "Very high"])
    dx = f2c.multiselect("Diagnosis group", sorted(df.primary_diagnosis_group.unique()), format_func=nice)
    disp = f3c.multiselect("Discharge disposition", sorted(df.discharge_disposition.unique()), format_func=nice)
    v = df[df.Tier.isin(tiers_sel)] if tiers_sel else df
    if dx: v = v[v.primary_diagnosis_group.isin(dx)]
    if disp: v = v[v.discharge_disposition.isin(disp)]
    cols = [core.ID, "Risk", "Tier", "age_years", "admission_type", "primary_diagnosis_group", "comorbidity_count",
            "length_of_stay_days", "discharge_disposition", "followup_scheduled_days"]
    show = v[cols].sort_values("Risk", ascending=False).copy()
    show["Risk"] = (show.Risk * 100).round(1)
    st.caption(f"{len(show):,} patients")
    try:
        cfg = {"Risk": st.column_config.ProgressColumn("Risk (%)", min_value=0, max_value=100, format="%.1f"),
               core.ID: st.column_config.TextColumn("Patient")}
        st.dataframe(show, hide_index=True, height=420, column_config=cfg, **FULL)
    except Exception:
        st.dataframe(show, hide_index=True, height=420, **FULL)
    c1, c2 = st.columns(2)
    c1.download_button("Download worklist (CSV)", show.to_csv(index=False).encode(), "worklist.csv")
    sub = art["submission"].copy()
    sub[core.TARGET] = sub[core.TARGET].astype(int)
    c2.download_button("Download competition submission (CSV)", sub.to_csv(index=False).encode(), "submission.csv",
                       type="primary")
