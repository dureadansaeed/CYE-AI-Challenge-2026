"""CarePulse core pipeline: identical to solution.ipynb (same features, models, seeds, threshold logic).
Training runs once and is cached to artifacts.joblib so the dashboard reloads instantly."""
import os, time
import numpy as np, pandas as pd, joblib
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, roc_auc_score, confusion_matrix
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, OneHotEncoder, SplineTransformer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance

SEED, SEEDS, W = 42, (42, 7, 2026), 0.6
TARGET, ID = "readmitted_30d", "id"
CAT = ["admission_type", "primary_diagnosis_group", "insurance_tier", "hospital_unit_code",
       "discharge_disposition", "admission_weekday"]
NOISE = ["portal_registration_mins", "admission_weekday"]
ARTIFACTS = "artifacts.joblib"


def find(data_dir, name):
    for d in [data_dir, os.path.join(data_dir, os.pardir)]:  # dashboard folder, then project root
        for f in [name, name.replace(".csv", "_1.csv")]:
            p = os.path.join(d, f)
            if os.path.exists(p):
                return p
    raise FileNotFoundError(f"{name} not found in {os.path.abspath(data_dir)}")


def load_data(data_dir="."):
    return (pd.read_csv(find(data_dir, "train.csv")), pd.read_csv(find(data_dir, "test.csv")),
            pd.read_csv(find(data_dir, "sample_submission.csv")))


def fe(df, miss_cols):
    d = df.copy()
    for c in miss_cols:
        d[f"miss_{c}"] = d[c].isna().astype(int)
    d["n_missing"] = d[[f"miss_{c}" for c in miss_cols]].sum(1)
    d["sbp_dev"] = (d.systolic_bp_mmhg - 120).abs()
    d["hr_dev"] = (d.heart_rate_bpm - 75).abs()
    d["temp_dev"] = (d.body_temp_celsius - 37.0).abs()
    d["glu_dev"] = (d.blood_glucose_mg_dl - 100).abs()
    d["spo2_deficit"] = (97 - d.oxygen_saturation_pct).clip(lower=0)
    d["shock_index"] = d.heart_rate_bpm / d.systolic_bp_mmhg
    d["abnormal_vitals"] = (((d.systolic_bp_mmhg < 90) | (d.systolic_bp_mmhg > 160)).astype(int)
                            + ((d.heart_rate_bpm < 55) | (d.heart_rate_bpm > 100)).astype(int)
                            + ((d.body_temp_celsius < 36) | (d.body_temp_celsius > 38)).astype(int)
                            + (d.oxygen_saturation_pct < 93).astype(int))
    d["utilization"] = d.prior_inpatient_visits_12m + d.prior_er_visits_6m
    d["recent_discharge_30d"] = (d.days_since_last_discharge <= 30).astype(int)
    d["med_change_ratio"] = d.medication_changes_count / (d.num_medications + 1)
    d["charges_per_day"] = d.total_billed_charges_usd / (d.length_of_stay_days + 0.5)
    d["log_charges"] = np.log1p(d.total_billed_charges_usd)
    d["log_crp"] = np.log1p(d.crp_inflammation_mg_l)
    d["short_stay"] = (d.length_of_stay_days < 2).astype(int)
    d["premature_unstable"] = d.short_stay * d.abnormal_vitals
    d["premature_emergency"] = d.short_stay * (d.admission_type == "Emergency").astype(int)
    d["late_or_no_followup"] = (d.followup_scheduled_days.isna() | (d.followup_scheduled_days > 14)).astype(int)
    d["ama"] = (d.discharge_disposition == "Against_Medical_Advice").astype(int)
    return d


def prepare(train, test, categories=None):
    miss_cols = [c for c in train.columns if train[c].isna().any()]
    X_all = fe(pd.concat([train.drop(columns=TARGET), test], ignore_index=True), miss_cols)
    for c in CAT:
        X_all[c] = X_all[c].astype("category") if categories is None else \
            pd.Categorical(X_all[c], categories=categories[c])
    Xtr = X_all.iloc[:len(train)].reset_index(drop=True)
    Xte = X_all.iloc[len(train):].reset_index(drop=True)
    return Xtr, Xte, miss_cols


def best_threshold(y, p):
    ts = np.arange(0.05, 0.80, 0.005)
    s = np.array([f1_score(y, (p >= t).astype(int), average="macro") for t in ts])
    return ts[s.argmax()], s.max(), ts, s


def make_hgb(seed):
    return HistGradientBoostingClassifier(learning_rate=0.03, max_iter=600, max_leaf_nodes=15,
        min_samples_leaf=40, l2_regularization=1.0, max_features=0.7,
        categorical_features="from_dtype", early_stopping=False, random_state=seed)


def make_lr(feats):
    cats = [c for c in feats if c in CAT]; nums = [c for c in feats if c not in CAT]
    pre = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                              SplineTransformer(n_knots=5, degree=3)), nums),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cats)])
    return make_pipeline(pre, LogisticRegression(C=0.1, max_iter=3000))


def as_lr(X, feats):
    return X[feats].astype({c: str for c in feats if c in CAT})


def run_cv(kind, Xtr, Xte, y, feats, seeds=(SEED,), keep_models=False):
    oof = np.zeros(len(Xtr)); tp = np.zeros(len(Xte)); models = []; t0 = time.time()
    Xa, Xb = (Xtr[feats], Xte[feats]) if kind == "hgb" else (as_lr(Xtr, feats), as_lr(Xte, feats))
    for s in seeds:
        for tr_i, va_i in StratifiedKFold(5, shuffle=True, random_state=s).split(Xa, y):
            m = make_hgb(s) if kind == "hgb" else make_lr(feats)
            m.fit(Xa.iloc[tr_i], y[tr_i])
            oof[va_i] += m.predict_proba(Xa.iloc[va_i])[:, 1] / len(seeds)
            tp += m.predict_proba(Xb)[:, 1] / (5 * len(seeds))
            if keep_models: models.append(m)
    return oof, tp, time.time() - t0, models


def train_all(data_dir=".", progress=None):
    """Runs the full notebook pipeline. progress(frac, text) is an optional callback."""
    step = (lambda f, t: progress(f, t)) if progress else (lambda f, t: None)
    train, test, sample = load_data(data_dir)
    y = train[TARGET].values
    Xtr, Xte, miss_cols = prepare(train, test)
    ALL = [c for c in Xtr.columns if c != ID]
    RAW = [c for c in train.columns if c not in (ID, TARGET)]
    FEATS = [c for c in ALL if c not in NOISE]
    results = []

    def log(name, feats, oof, secs):
        t, f, *_ = best_threshold(y, oof)
        results.append({"Model": name, "Features": len(feats), "OOF AUC": round(roc_auc_score(y, oof), 4),
                        "OOF Macro F1": round(f, 4), "Threshold": round(t, 3), "Time (s)": round(secs, 1)})

    step(0.05, "Baseline: HGB on raw features")
    o, _, s, _ = run_cv("hgb", Xtr, Xte, y, RAW); log("HGB raw features", RAW, o, s)
    step(0.15, "HGB + clinical feature engineering")
    o, _, s, _ = run_cv("hgb", Xtr, Xte, y, ALL); log("HGB + clinical FE", ALL, o, s)
    step(0.25, "Permutation importance")
    tr_i, va_i = next(StratifiedKFold(5, shuffle=True, random_state=SEED).split(Xtr, y))
    m = make_hgb(SEED).fit(Xtr[ALL].iloc[tr_i], y[tr_i])
    pi = permutation_importance(m, Xtr[ALL].iloc[va_i], y[va_i], scoring="roc_auc", n_repeats=5, random_state=SEED)
    imp = pd.DataFrame({"feature": ALL, "importance": pi.importances_mean, "std": pi.importances_std}) \
        .sort_values("importance", ascending=False).reset_index(drop=True)
    step(0.35, "HGB without noise features")
    o, _, s, _ = run_cv("hgb", Xtr, Xte, y, FEATS); log("HGB + FE − noise", FEATS, o, s)
    step(0.45, "HGB, 3 seeds × 5 folds")
    oof_h, tp_h, s, hgb_models = run_cv("hgb", Xtr, Xte, y, FEATS, SEEDS, keep_models=True); log("HGB 3-seed", FEATS, oof_h, s)
    step(0.85, "Spline logistic regression, 3 seeds × 5 folds")
    oof_l, tp_l, s, lr_models = run_cv("lr", Xtr, Xte, y, FEATS, SEEDS, keep_models=True); log("Spline-LR 3-seed", FEATS, oof_l, s)
    step(0.95, "Blend + threshold")
    blend_curve = pd.DataFrame([{"HGB weight": round(w, 1),
                                 "OOF Macro F1": best_threshold(y, w * oof_h + (1 - w) * oof_l)[1]}
                                for w in np.arange(0.0, 1.01, 0.1)])
    oof = W * oof_h + (1 - W) * oof_l; tp = W * tp_h + (1 - W) * tp_l
    THR, F1, ts, scores = best_threshold(y, oof)
    log(f"Blend {W} HGB + {1-W:.1f} LR", FEATS, oof, 0)
    pred = (oof >= THR).astype(int)
    folds = np.zeros(len(y), int)
    for k, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED).split(Xtr, y)):
        folds[va] = k
    sub = sample[[ID]].merge(pd.DataFrame({ID: test[ID].values, TARGET: (tp >= THR).astype(int)}), on=ID, how="left")
    art = dict(results=pd.DataFrame(results), imp=imp, blend_curve=blend_curve,
               oof=oof, oof_hgb=oof_h, oof_lr=oof_l, test_prob=tp, y=y, thr=float(THR), f1=float(F1),
               ts=ts, scores=scores, pred_oof=pred, folds=folds, submission=sub,
               feats=FEATS, all_feats=ALL, raw_feats=RAW, miss_cols=miss_cols,
               categories={c: list(Xtr[c].cat.categories) for c in CAT},
               hgb_models=hgb_models, lr_models=lr_models,
               naive=float(f1_score(y, np.zeros_like(y), average="macro")),
               cm=confusion_matrix(y, pred), built=time.strftime("%Y-%m-%d %H:%M"))
    joblib.dump(art, os.path.join(data_dir, ARTIFACTS), compress=3)
    step(1.0, "Done")
    return art


def predict_rows(art, raw_rows, train):
    """Score raw patient rows (same columns as test.csv) with all 30 stored models."""
    Xtr, Xr, _ = prepare(train, raw_rows, categories=art["categories"])
    F = art["feats"]
    ph = np.mean([m.predict_proba(Xr[F])[:, 1] for m in art["hgb_models"]], axis=0)
    pl = np.mean([m.predict_proba(as_lr(Xr, F))[:, 1] for m in art["lr_models"]], axis=0)
    return W * ph + (1 - W) * pl


# ── Version-safe precomputed results (no pickle) so the dashboard opens instantly ──
ARR = ["oof", "oof_hgb", "oof_lr", "test_prob", "y", "ts", "scores", "pred_oof", "folds"]


def save_light(art, out_dir="precomputed"):
    import json
    os.makedirs(out_dir, exist_ok=True)
    np.savez(os.path.join(out_dir, "arrays.npz"), **{k: np.asarray(art[k]) for k in ARR})
    for k in ["results", "imp", "blend_curve", "submission"]:
        art[k].to_csv(os.path.join(out_dir, f"{k}.csv"), index=False)
    meta = {k: art[k] for k in ["thr", "f1", "naive", "built", "feats", "all_feats", "raw_feats", "miss_cols", "categories"]}
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    joblib.dump({"hgb_models": art["hgb_models"], "lr_models": art["lr_models"]},
                os.path.join(out_dir, "models.joblib"), compress=3)


def load_light(in_dir="precomputed"):
    import json
    with open(os.path.join(in_dir, "meta.json"), encoding="utf-8") as f:
        art = json.load(f)
    with np.load(os.path.join(in_dir, "arrays.npz"), allow_pickle=False) as z:
        art.update({k: z[k] for k in ARR})
    for k in ["results", "imp", "blend_curve", "submission"]:
        art[k] = pd.read_csv(os.path.join(in_dir, f"{k}.csv"))
    art["cm"] = confusion_matrix(art["y"], art["pred_oof"])
    art["hgb_models"] = art["lr_models"] = None
    try:  # optional: only needed for the what-if tool; skipped if sklearn versions differ
        m = joblib.load(os.path.join(in_dir, "models.joblib"))
        art["hgb_models"], art["lr_models"] = m["hgb_models"], m["lr_models"]
    except Exception:
        pass
    return art
