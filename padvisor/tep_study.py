"""Evaluation of the process family on the Tennessee Eastman benchmark.

Protocol, fixed before looking at any test result:
  * everything is learned from the training files only (normal d00 + one training run per fault);
  * hyper-parameters are the framework defaults (no tuning), thresholds come from out-of-fold training predictions;
  * the testing files (normal d00_te + one run per fault with the fault introduced at sample 160) are used once, for reporting;
  * "normal" test rows = d00_te plus the first 160 rows of every faulty test run; "faulty" rows start at sample 160;
  * steady rows = faulty rows at least `guard_rows` after onset (diagnosis, calibration and conformal metrics);
    detection rates and delays use all rows after onset, as is usual for this benchmark.
Only one run per fault exists, so differences of a few points between methods are within run-to-run noise.
"""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

from .config import signals_of
from .diagnosis import ClassConditionalOOD, Pack, Run, confirmed, first_alarm_delay, make_table, proba_in_order
from .models import fit_state
from .process_features import build_features, ood_columns
from .quality import flag_frame
from .spc import PCAMonitor
from .tep import trip_row
from .uncertainty import OODDetector, ece_score

HARD_FAULTS = (3, 9, 15)       # known from the literature to be (nearly) unobservable from these measurements


def _f(x) -> float | None:
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else float(x)


def fault_number(run: Run) -> int | None:
    return None if run.fault == "ok" else int(run.fault.split("_")[1])


def _masks(run: Run, valid: np.ndarray, guard: int) -> dict:
    pos = np.arange(len(run.df))
    onset = run.onset
    if onset is None:
        return {"normal": valid, "post": np.zeros_like(valid), "steady": np.zeros_like(valid)}
    return {"normal": valid & (pos < onset), "post": valid & (pos >= onset), "steady": valid & (pos >= onset + guard)}


# --------------------------------------------------------------------------------------------- detection
def detection_study(pack: Pack, pca: PCAMonitor, test_runs: list[Run], scores: list[dict], guard: int,
                    pca_thr: float | None = None, far_target: float = 0.01) -> dict:
    cons = pack.consecutive
    sig = pack.ref.signals
    rows = []
    normal = {"risk": [], "pca": []}
    per_run = []
    for run, sc in zip(test_runs, scores):
        X = run.df[sig].to_numpy(float)
        t2, q = pca.scores(X)
        comb = np.maximum(t2 / pca.t2_limit, q / pca.q_limit)
        m = _masks(run, sc["valid"], guard)
        per_run.append({"run": run, "sc": sc, "t2": t2, "q": q, "comb": comb, "m": m})
        normal["risk"].append(sc["risk_raw"][m["normal"]])
        normal["pca"].append(comb[m["normal"]])
    nr, npca = np.concatenate(normal["risk"]), np.concatenate(normal["pca"])

    def far(flag_fn):
        s = [flag_fn(d)[d["m"]["normal"]] for d in per_run]
        c = [confirmed(flag_fn(d), cons)[d["m"]["normal"]] for d in per_run]
        return float(np.concatenate(s).mean()), float(np.concatenate(c).mean())

    detectors = {
        "framework": lambda d: d["sc"]["risk_raw"] > pack.tau_raw,
        "pca_either": lambda d: d["comb"] > 1.0,
        "pca_t2": lambda d: d["t2"] > pca.t2_limit,
        "pca_q": lambda d: d["q"] > pca.q_limit,
    }
    if pca_thr is not None:    # same protocol as the framework: threshold from held-out normal training data
        detectors["pca_oof"] = lambda d: d["comb"] > pca_thr
    # best case for the baseline: threshold set ON the test normal rows to exactly the target false-alarm rate (an oracle,
    # reported as an upper bound for PCA; the framework gets no such favour)
    oracle_thr = float(np.quantile(npca, 1 - far_target))
    detectors["pca_oracle_far"] = lambda d: d["comb"] > oracle_thr
    far_res = {k: dict(zip(("sample", "confirmed"), far(fn))) for k, fn in detectors.items()}
    for d in per_run:
        k = fault_number(d["run"])
        if k is None:
            continue
        onset, post = d["run"].onset, d["m"]["post"]
        row = {"fault": k, "label": d["run"].fault}
        for name, fn in detectors.items():
            fl = fn(d)
            row[f"fdr_{name}"] = float(fl[post].mean())
            delay = first_alarm_delay(np.where(d["sc"]["valid"], fl, False), onset, cons)
            row[f"delay_{name}"] = delay
        row["auc_framework"] = float(roc_auc_score(np.r_[np.zeros(len(nr)), np.ones(post.sum())], np.r_[nr, d["sc"]["risk_raw"][post]]))
        row["auc_pca"] = float(roc_auc_score(np.r_[np.zeros(len(npca)), np.ones(post.sum())], np.r_[npca, d["comb"][post]]))
        rows.append(row)
    df = pd.DataFrame(rows)

    def summary(sub: pd.DataFrame) -> dict:
        out = {"n_faults": int(len(sub))}
        for name in detectors:
            out[f"mean_fdr_{name}"] = float(sub[f"fdr_{name}"].mean())
            dl = sub[f"delay_{name}"].dropna()
            out[f"median_delay_samples_{name}"] = float(dl.median()) if len(dl) else None
            out[f"faults_detected_{name}"] = int(sub[f"delay_{name}"].notna().sum())
        out["mean_auc_framework"], out["mean_auc_pca"] = float(sub["auc_framework"].mean()), float(sub["auc_pca"].mean())
        return out

    easy = df[~df["fault"].isin(HARD_FAULTS)]
    return {"far": far_res, "per_fault": rows, "summary_all": summary(df), "summary_without_hard": summary(easy),
            "hard_faults_excluded": list(HARD_FAULTS), "alarm_rule": f"{cons} consecutive samples above the threshold",
            "n_normal_test_rows": int(len(nr)), "pca_components": int(pca.a), "pca_t2_limit": float(pca.t2_limit),
            "pca_q_limit": float(pca.q_limit), "pca_oof_threshold": _f(pca_thr), "pca_oracle_threshold": oracle_thr, "tau_raw": float(pack.tau_raw)}


# --------------------------------------------------------------------------------------------- diagnosis, calibration, uncertainty
def diagnosis_study(pack: Pack, test_runs: list[Run], scores: list[dict], guard: int) -> dict:
    cl, ok = pack.classes, pack.ok_idx
    y, risk_raw, risk, ood_f, P = [], [], [], [], []
    for run, sc in zip(test_runs, scores):
        m = _masks(run, sc["valid"], guard)
        keep = m["normal"] | m["steady"]
        lab = run.df["label"].to_numpy()[keep]
        y.append(np.array([cl.index(c) for c in lab]))
        P.append(sc["P"][keep])
        risk_raw.append(sc["risk_raw"][keep])
        risk.append(sc["risk"][keep])
        ood_f.append(sc["ood"][keep])
    y, P = np.concatenate(y), np.vstack(P)
    risk_raw, risk, ood_f = np.concatenate(risk_raw), np.concatenate(risk), np.concatenate(ood_f)
    pred = P.argmax(1)
    fault_rows = y != ok
    per_fault = {}
    for k in range(1, 22):
        i = cl.index(f"idv_{k:02d}")
        sel = y == i
        per_fault[k] = {"recall": float((pred[sel] == i).mean()), "n": int(sel.sum()),
                        "most_common_wrong": cl[int(np.bincount(pred[sel & (pred != i)], minlength=len(cl)).argmax())] if (pred[sel] != i).any() else None}
    conf = np.zeros((len(cl), len(cl)), int)
    np.add.at(conf, (y, pred), 1)
    pairs = [(cl[i], cl[j], int(conf[i, j])) for i in range(len(cl)) for j in range(len(cl)) if i != j and conf[i, j] > 0]
    pairs.sort(key=lambda t: -t[2])
    top3 = np.argsort(-P, axis=1)[:, :3]
    fault_f1 = f1_score(y, pred, labels=[i for i in range(len(cl)) if i != ok], average="macro", zero_division=0)
    # calibration of the risk of "any fault"
    y_dev = fault_rows.astype(int)
    conf_sets = pack.conformal.sets(P)
    covered = conf_sets[np.arange(len(y)), y]
    return {
        "n_rows": int(len(y)), "accuracy_all_classes": float((pred == y).mean()),
        "accuracy_fault_rows": float((pred[fault_rows] == y[fault_rows]).mean()),
        "top3_accuracy_fault_rows": float(np.mean([y[i] in top3[i] for i in np.flatnonzero(fault_rows)])),
        "normal_rows_called_normal": float((pred[~fault_rows] == ok).mean()),
        "macro_f1_all_classes": float(f1_score(y, pred, average="macro", zero_division=0)),
        "macro_f1_faults_only": float(fault_f1), "per_fault": per_fault,
        "classes": cl, "confusion": conf.tolist(),
        "top_confusions": [{"true": a, "predicted": b, "n": n} for a, b, n in pairs[:12]],
        "calibration": {"auc_any_fault": float(roc_auc_score(y_dev, risk_raw)), "ece_raw": ece_score(risk_raw, y_dev),
                        "ece_calibrated": ece_score(risk, y_dev), "method": pack.oof["calibration"]},
        "conformal": {"target": 1 - pack.conformal.alpha, "coverage": float(covered.mean()),
                      "coverage_normal_rows": float(covered[~fault_rows].mean()), "coverage_fault_rows": float(covered[fault_rows].mean()),
                      "avg_set_size": float(conf_sets.sum(1).mean()), "singleton_share": float((conf_sets.sum(1) == 1).mean()),
                      "fault_sets_containing_normal": float(conf_sets[fault_rows, ok].mean())},
        "ood": {"flag_rate_normal_rows": float(ood_f[~fault_rows].mean()), "flag_rate_fault_rows": float(ood_f[fault_rows].mean())},
    }


# --------------------------------------------------------------------------------------------- quality gate
def quality_study(cfg: dict, calibrated_quality: dict, normal_train: pd.DataFrame, test_runs: list[Run]) -> dict:
    sigs = signals_of(cfg)
    sd = normal_train[sigs].std(ddof=1)
    variants = {
        "uncalibrated_defaults": {"stuck_window": cfg["quality"]["stuck_window"], "max_step": {s: float(5 * sd[s]) for s in sigs}, "critical": []},
        "calibrated_on_normal": {"stuck_window": cfg["quality"]["stuck_window"], **calibrated_quality, "critical": []},
    }
    out = {}
    for name, q in variants.items():
        c = copy.deepcopy(cfg)
        c["quality"] = q
        normal_any, normal_n, offenders = 0, 0, {}
        during = {}
        for run in test_runs:
            fl = flag_frame(run.df, c)
            flagged = fl != ""
            pos = np.arange(len(run.df))
            nm = (pos < (run.onset if run.onset is not None else len(pos)))
            normal_any += int(flagged[nm].any(axis=1).sum())
            normal_n += int(nm.sum())
            for s in sigs:
                n = int(flagged[s][nm].sum())
                if n:
                    offenders[s] = offenders.get(s, 0) + n
            if run.onset is not None:
                post = ~nm
                share = flagged[post].mean()
                top = share[share > 0.5].sort_values(ascending=False)
                during[fault_number(run)] = {"rows_with_any_flag": float(flagged[post].any(axis=1).mean()),
                                             "signals_flagged_over_half_of_the_time": {s: {"share": float(v), "status": fl[s][post][flagged[s][post]].mode().iloc[0]} for s, v in top.items()}}
        out[name] = {"false_flag_row_rate_on_normal_rows": normal_any / normal_n, "n_normal_rows": normal_n,
                     "worst_signals": dict(sorted(offenders.items(), key=lambda kv: -kv[1])[:6]),
                     "faults_with_persistent_flags": {k: v for k, v in during.items() if v["signals_flagged_over_half_of_the_time"]}}
    out["stuck_window_overrides"] = calibrated_quality["stuck_window_by_signal"]
    return out


# --------------------------------------------------------------------------------------------- feature ablation
def ablation_study(pack: Pack, last_only_model, test_runs: list[Run], scores: list[dict], guard: int) -> dict:
    """Same data, same learner, features = level only (52) versus the framework recipe with trends (208)."""
    cl, ok = pack.classes, pack.ok_idx
    last_names = [n for n in pack.names if n.startswith("d_")]
    res = {}
    for name, getp in (("full_recipe_208_features", None), ("level_only_52_features", last_only_model)):
        y, pred = [], []
        pooled_normal = []
        per = []
        for run, sc in zip(test_runs, scores):
            m = _masks(run, sc["valid"], guard)
            if getp is None:
                P = sc["P_raw"]
            else:
                P = np.full_like(sc["P_raw"], np.nan)
                F = build_features(run.df, pack.ref)
                v = sc["valid"]
                P[v] = proba_in_order(getp, F[v][last_names], cl)
            risk = 1 - P[:, ok]
            keep = m["normal"] | m["steady"]
            y.append(np.array([cl.index(c) for c in run.df["label"].to_numpy()[keep]]))
            pred.append(P[keep].argmax(1))
            pooled_normal.append(risk[m["normal"]])
            per.append((run, risk, m))
        y, pred = np.concatenate(y), np.concatenate(pred)
        nr = np.concatenate(pooled_normal)
        aucs = []
        for run, risk, m in per:
            if run.onset is not None:
                aucs.append(roc_auc_score(np.r_[np.zeros(len(nr)), np.ones(m["post"].sum())], np.r_[nr, risk[m["post"]]]))
        res[name] = {"accuracy_fault_rows": float((pred[y != ok] == y[y != ok]).mean()),
                     "macro_f1_all_classes": float(f1_score(y, pred, average="macro", zero_division=0)),
                     "mean_detection_auc": float(np.mean(aucs))}
    return res


# --------------------------------------------------------------------------------------------- unknown faults
def _auc(neg: np.ndarray, pos: np.ndarray) -> float:
    return float(roc_auc_score(np.r_[np.zeros(len(neg)), np.ones(len(pos))], np.r_[neg, pos]))


def novelty_study(train_runs: list[Run], test_runs: list[Run], cfg: dict, ref, params: dict, guard: int, log=print,
                  folds: int = 3, cache=None) -> dict:
    """Leave-fault-groups-out: can the system tell that a fault is one it was never trained on?

    Fold j holds out faults k with k mod 3 == j (fixed rule, chosen in advance). Three novelty scores are compared:
    1 - max class probability, the framework's Mahalanobis detector, and a class-conditional Mahalanobis variant.
    """
    cols = ood_columns(signals_of(cfg))
    q = cfg["uncertainty"]["ood_quantile"]
    per_fold, rows = [], []
    for j in range(folds):
        held = {f"idv_{k:02d}" for k in range(1, 22) if k % 3 == j}
        seen_runs = [r for r in train_runs if r.fault not in held]
        classes = sorted({r.fault for r in seen_runs}, key=lambda c: (c != "ok", c))
        key = f"novelty_fold{j}"
        art = cache.get(key) if cache else None
        t = make_table(seen_runs, ref, guard)
        X, mask = t.frame(), t.valid & t.steady
        if art is None:
            log(f"  novelty fold {j + 1}/{folds}: holding out {sorted(held)}")
            model = fit_state(X[mask], t.y[mask], params, features=t.names, classes=classes)
            ood = OODDetector(q, cols=cols).fit(X[mask])
            cc = ClassConditionalOOD(cols).fit(X[mask], t.y[mask])
            art = (model, ood, cc, float(np.quantile(cc.score(X[mask]), q)))
            if cache:
                cache.put(key, art)
        model, ood, cc, cc_thr = art
        ok = classes.index("ok")
        groups: dict[str, list[dict]] = {"normal": [], "seen": [], "unseen": []}
        for run in test_runs:
            F = build_features(run.df, ref)
            m = _masks(run, ~F.isna().any(axis=1).to_numpy(), guard)
            for gname, sel in (("normal", m["normal"]), ("unseen" if run.fault in held else "seen", m["steady"])):
                if sel.any():
                    Fv = F[sel]
                    P = proba_in_order(model, Fv, classes)
                    groups[gname].append({"fault": run.fault, "P": P, "risk": 1 - P[:, ok], "ood": ood.score(Fv), "cc": cc.score(Fv)})

        def cat(g: str, k: str, groups=groups) -> np.ndarray:
            return np.concatenate([d[k] for d in groups[g]])

        def one_minus_max(g: str, groups=groups) -> np.ndarray:
            return 1 - np.vstack([d["P"] for d in groups[g]]).max(1)

        nm_risk, un_risk = cat("normal", "risk"), cat("unseen", "risk")
        res = {"held_out": sorted(held), "auc_unseen_fault_vs_normal": _auc(nm_risk, un_risk)}
        for sname, fn in (("one_minus_max_prob", one_minus_max), ("mahalanobis_framework", lambda g: cat(g, "ood")),
                          ("mahalanobis_class_conditional", lambda g: cat(g, "cc"))):
            res[f"auc_unseen_vs_seen_{sname}"] = _auc(fn("seen"), fn("unseen"))
        P_un = np.vstack([d["P"] for d in groups["unseen"]])
        top = P_un.argmax(1)
        res["unseen_rows_called_normal"] = float((top == ok).mean())
        res["unseen_rows_confidently_called_a_known_fault"] = float(((top != ok) & (P_un.max(1) > 0.9)).mean())
        res["flag_rate_framework_ood"] = {g: float((cat(g, "ood") > ood.threshold).mean()) for g in ("normal", "seen", "unseen")}
        res["flag_rate_class_conditional"] = {g: float((cat(g, "cc") > cc_thr).mean()) for g in ("normal", "seen", "unseen")}
        per_fold.append(res)
        for d in groups["unseen"]:
            top_d = d["P"].argmax(1)
            rows.append({"fault": int(d["fault"].split("_")[1]), "fold": j, "auc_vs_normal": _auc(nm_risk, d["risk"]),
                         "called_normal": float((top_d == ok).mean()),
                         "confident_known_label": float(((top_d != ok) & (d["P"].max(1) > 0.9)).mean())})
    keys = [k for k in per_fold[0] if k.startswith("auc_") or k == "unseen_rows_called_normal" or k.startswith("unseen_rows_conf")]
    return {"rule": "fold j holds out faults with number mod 3 == j", "folds": per_fold,
            "mean": {k: float(np.mean([f[k] for f in per_fold])) for k in keys},
            "per_held_out_fault": sorted(rows, key=lambda r: r["fault"])}


# --------------------------------------------------------------------------------------------- plant trips
def pre_trip_study(pack: Pack, pca: PCAMonitor, cfg: dict, test_runs: list[Run], scores: list[dict], guard: int,
                   pca_thr: float | None, far_target: float) -> dict:
    """The same detection and diagnosis metrics with the rows after a plant shutdown removed.

    Added after the main run, when the quality gate showed that faults 6 and 18 end in a frozen tail (the simulated plant
    trips). It re-uses the trained model, nothing is refitted or retuned, and the as-run numbers stay the primary ones.
    """
    trips, masked = {}, []
    for run, sc in zip(test_runs, scores):
        t = trip_row(run.df, cfg)
        if t is not None and run.onset is not None:
            post = len(run.df) - run.onset
            trips[run.fault] = {"trip_row": t, "samples_from_onset_to_trip": t - run.onset,
                                "frozen_share_of_faulty_rows": float((len(run.df) - t) / post)}
        keep = np.arange(len(run.df)) < (t if t is not None else len(run.df))
        masked.append({**sc, "valid": sc["valid"] & keep})
    det = detection_study(pack, pca, test_runs, masked, guard, pca_thr, far_target)
    dia = diagnosis_study(pack, test_runs, masked, guard)
    scalar = {k: v for k, v in dia.items() if isinstance(v, (int, float))}
    return {"trips": trips, "detection": {"far": det["far"], "summary_all": det["summary_all"],
                                          "summary_without_hard": det["summary_without_hard"],
                                          "per_fault": [r for r in det["per_fault"] if f"idv_{r['fault']:02d}" in trips]},
            "diagnosis": {**scalar, "conformal": dia["conformal"], "calibration": dia["calibration"],
                          "per_fault": {k: v for k, v in dia["per_fault"].items() if f"idv_{int(k):02d}" in trips}
                          if isinstance(dia["per_fault"], dict) else None}}
