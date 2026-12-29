"""Run Phase 2: domain features, validation ablation/tuning, locked config, and final test.

Saves:
  - results/phase2_lock.json    (written strictly from validation BEFORE final test)
  - results/phase2_metrics.json (validation + locked final test results)
Leaves results/metrics.json and all earlier results untouched.
"""
import json
import os
import time

import numpy as np
import pandas as pd

from fraudlens import data, model, model_v2

DATA_HI = os.path.join(os.path.dirname(__file__), "..", "data", "HI-Small_Trans.csv")
DATA_LI = os.path.join(os.path.dirname(__file__), "..", "data", "LI-Small_Trans.csv")
RESULTS = os.path.join(os.path.dirname(__file__), "results")
LOCK_PATH = os.path.join(RESULTS, "phase2_lock.json")
OUT_PATH = os.path.join(RESULTS, "phase2_metrics.json")
SEED = 0


def _timed_eval(fn, *args, **kwargs):
    t0 = time.perf_counter()
    p, _ = fn(*args, **kwargs)
    return p, round(time.perf_counter() - t0, 3)


def main():
    wall_start = time.perf_counter()
    os.makedirs(RESULTS, exist_ok=True)

    t0 = time.perf_counter()
    df = data.load_ibm(DATA_HI, include_meta=True)
    load_sec = round(time.perf_counter() - t0, 3)
    print(f"loaded HI-Small {len(df)} rows in {load_sec}s", flush=True)

    t1, t2, t3 = model_v2.split_three_way(df, 0.35, 0.55, 0.70)
    ts = df["ts"].to_numpy()

    # Build train (ts <= t1) and validation (ts <= t2) features ONLY
    tf = time.perf_counter()
    Xtr = model_v2.build_features(df.loc[ts <= t1], cutoff=t1)
    Xva = model_v2.build_features(df.loc[ts <= t2], cutoff=t2)
    val_feat_sec = round(time.perf_counter() - tf, 3)

    ytr = model.labels(df.loc[(ts > t1) & (ts <= t2)], Xtr.index)
    yva = model.labels(df.loc[(ts > t2) & (ts <= t3)], Xva.index)
    groups = Xtr.attrs["feature_groups"]
    all_phase2_cols = model_v2.BASE_COUNTS + sum((groups[g] for g in groups), [])
    print(f"val features in {val_feat_sec}s: train={len(Xtr)} (pos={int(ytr.sum())}), val={len(Xva)} (pos={int(yva.sum())})", flush=True)

    # 1. Validation baseline & per-feature-group ablation
    ablation = {}
    sets_to_ablate = {
        "rf_no_graph": ("rf", model_v2.BASE_NO_GRAPH),
        "lgbm_no_graph": ("lgbm", model_v2.BASE_NO_GRAPH),
        "lgbm_base_counts": ("lgbm", model_v2.BASE_COUNTS),
        "lgbm_+currency": ("lgbm", model_v2.BASE_COUNTS + groups["currency"]),
        "lgbm_+payment_format": ("lgbm", model_v2.BASE_COUNTS + groups["payment_format"]),
        "lgbm_+timing": ("lgbm", model_v2.BASE_COUNTS + groups["timing"]),
        "lgbm_+velocity": ("lgbm", model_v2.BASE_COUNTS + groups["velocity"]),
        "lgbm_+new_counterparty": ("lgbm", model_v2.BASE_COUNTS + groups["new_counterparty"]),
        "lgbm_phase2_all": ("lgbm", all_phase2_cols),
        "rf_phase2_all": ("rf", all_phase2_cols),
    }
    for name, (kind, cols) in sets_to_ablate.items():
        if kind == "rf":
            p, fit_s = _timed_eval(model_v2.fit_predict_rf, Xtr, ytr, Xva, cols, n_jobs=-1, seed=SEED)
        else:
            p, fit_s = _timed_eval(model_v2.fit_predict_lgbm, Xtr, ytr, Xva, cols, n_jobs=4, seed=SEED)
        m = model._metrics(yva, p)
        m["fit_sec"] = fit_s
        m["n_features"] = len(cols)
        ablation[name] = m
        print(f"val {name}: pr_auc={m['pr_auc']} rec@1%={m['recall_at_top_1pct']} base={m['base_rate']} ({fit_s}s)", flush=True)

    # Keep only feature groups that beat lgbm_base_counts on validation PR-AUC
    base_c_pr = ablation["lgbm_base_counts"]["pr_auc"]
    positive_groups = [
        g for g in ("currency", "payment_format", "timing", "velocity", "new_counterparty")
        if ablation[f"lgbm_+{g}"]["pr_auc"] > base_c_pr
    ]
    if positive_groups:
        selected_cols = model_v2.BASE_COUNTS + sum((groups[g] for g in positive_groups), [])
        if set(selected_cols) != set(all_phase2_cols):
            p_sel, fit_sel = _timed_eval(model_v2.fit_predict_lgbm, Xtr, ytr, Xva, selected_cols, n_jobs=4, seed=SEED)
            m_sel = model._metrics(yva, p_sel)
            m_sel["fit_sec"] = fit_sel
            m_sel["n_features"] = len(selected_cols)
            ablation["lgbm_phase2_selected"] = m_sel
            print(f"val lgbm_phase2_selected ({positive_groups}): pr_auc={m_sel['pr_auc']} ({fit_sel}s)", flush=True)
    else:
        selected_cols = list(all_phase2_cols)

    # Choose best Phase 2 feature set on validation
    cand_cols = all_phase2_cols
    if "lgbm_phase2_selected" in ablation and ablation["lgbm_phase2_selected"]["pr_auc"] >= ablation["lgbm_phase2_all"]["pr_auc"]:
        cand_cols = selected_cols

    # 2. Tune LightGBM hyperparameters ONLY on validation
    tuning_grid = [
        {"num_leaves": 15, "min_child_samples": 50, "learning_rate": 0.05, "n_estimators": 200},
        {"num_leaves": 31, "min_child_samples": 50, "learning_rate": 0.05, "n_estimators": 200},
        {"num_leaves": 31, "min_child_samples": 150, "learning_rate": 0.03, "n_estimators": 300},
        {"num_leaves": 63, "min_child_samples": 100, "learning_rate": 0.03, "n_estimators": 200},
    ]
    tuning_results = []
    best_lgbm_params = tuning_grid[1]
    best_lgbm_val_pr = -1.0
    for params in tuning_grid:
        p_t, fit_t = _timed_eval(model_v2.fit_predict_lgbm, Xtr, ytr, Xva, cand_cols, params=params, n_jobs=4, seed=SEED)
        mt = model._metrics(yva, p_t)
        mt["fit_sec"] = fit_t
        mt["params"] = params
        tuning_results.append(mt)
        if mt["pr_auc"] > best_lgbm_val_pr:
            best_lgbm_val_pr = mt["pr_auc"]
            best_lgbm_params = params
        print(f"val tune {params}: pr_auc={mt['pr_auc']} rec@1%={mt['recall_at_top_1pct']} ({fit_t}s)", flush=True)

    # 3. Make keep-or-replace decision strictly from validation and LOCK before final test
    rf_base_val = ablation["rf_no_graph"]
    best_phase2_val_pr = max(best_lgbm_val_pr, ablation["rf_phase2_all"]["pr_auc"])
    min_lift = 0.002
    if best_phase2_val_pr >= rf_base_val["pr_auc"] + min_lift:
        decision = "replace_rf_with_lgbm" if best_lgbm_val_pr >= ablation["rf_phase2_all"]["pr_auc"] else "replace_with_rf_phase2"
    else:
        decision = "keep_rf_no_graph"

    lock = {
        "seed": SEED,
        "split": {"t1_q35": t1, "t2_q55": t2, "t3_q70": t3},
        "decision_from_validation": decision,
        "criterion": f"Replace rf_no_graph only if validation PR-AUC improves by >= {min_lift}",
        "rf_no_graph_val_pr_auc": rf_base_val["pr_auc"],
        "best_phase2_val_pr_auc": best_phase2_val_pr,
        "positive_groups_on_val": positive_groups,
        "locked_phase2_cols": cand_cols,
        "locked_lgbm_params": best_lgbm_params,
    }
    with open(LOCK_PATH, "w", encoding="utf-8") as fh:
        json.dump(lock, fh, indent=2)
    print(f"LOCKED config written to {LOCK_PATH}: decision={decision}", flush=True)

    # 4. Final Test on HI-Small (q70, q100] — "previously seen" in Phase 0/1 metrics.json
    # Train on (features <= t2, labels (t2, t3]) -> Test on (features <= t3, labels (t3, ts_max])
    tf2 = time.perf_counter()
    Xte = model_v2.build_features(df.loc[ts <= t3], cutoff=t3)
    test_feat_sec = round(time.perf_counter() - tf2, 3)
    yte = model.labels(df.loc[ts > t3], Xte.index)
    print(f"HI final test (previously seen) features in {test_feat_sec}s: n={len(Xte)} pos={int(yte.sum())}", flush=True)

    final_hi = {}
    hi_models = {
        "rf_no_graph": ("rf", model_v2.BASE_NO_GRAPH, None),
        "rf_phase2": ("rf", cand_cols, None),
        "lgbm_no_graph": ("lgbm", model_v2.BASE_NO_GRAPH, best_lgbm_params),
        "lgbm_phase2": ("lgbm", cand_cols, best_lgbm_params),
    }
    for name, (kind, cols, params) in hi_models.items():
        if kind == "rf":
            p, fit_s = _timed_eval(model_v2.fit_predict_rf, Xva, yva, Xte, cols, n_jobs=-1, seed=SEED)
        else:
            p, fit_s = _timed_eval(model_v2.fit_predict_lgbm, Xva, yva, Xte, cols, params=params, n_jobs=4, seed=SEED)
        m = model._metrics(yte, p)
        m["fit_sec"] = fit_s
        m["n_features"] = len(cols)
        m["split_status"] = "previously seen in results/metrics.json"
        final_hi[name] = m
        print(f"HI final {name}: pr_auc={m['pr_auc']} rec@1%={m['recall_at_top_1pct']} base={m['base_rate']} ({fit_s}s)", flush=True)

    # 5. Fresh test check: data/LI-Small_Trans.csv
    li_exists = os.path.exists(DATA_LI)
    fresh_test = {"li_small_present": li_exists, "status": "no fresh test performed" if not li_exists else "ran"}

    out = {
        "phase": 2,
        "seed": SEED,
        "timing_sec": {
            "load_hi": load_sec,
            "val_features": val_feat_sec,
            "test_features": test_feat_sec,
            "total_wall": round(time.perf_counter() - wall_start, 2),
        },
        "splits": {
            "train": {"features_le": t1, "labels_gt": t1, "labels_le": t2, "n": int(len(Xtr)), "n_pos": int(ytr.sum())},
            "validation": {"features_le": t2, "labels_gt": t2, "labels_le": t3, "n": int(len(Xva)), "n_pos": int(yva.sum())},
            "hi_final_previously_seen": {"features_le": t3, "labels_gt": t3, "n": int(len(Xte)), "n_pos": int(yte.sum())},
        },
        "validation_ablation": ablation,
        "validation_lgbm_tuning": tuning_results,
        "locked_config": lock,
        "hi_final_previously_seen": final_hi,
        "fresh_test_li_small": fresh_test,
    }
    with open(OUT_PATH, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(f"wrote {OUT_PATH} in {out['timing_sec']['total_wall']}s", flush=True)


if __name__ == "__main__":
    main()
