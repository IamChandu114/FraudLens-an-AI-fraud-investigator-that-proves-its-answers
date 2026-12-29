"""Phase 2: leakage-safe domain features and LightGBM vs Random Forest comparison.

All features are computed strictly from transactions with ``ts <= cutoff``.
Amounts from different currencies are NEVER added together: new Phase 2
features use per-currency sums or transaction/counterparty counts and ratios.
"""
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier

from fraudlens import model

SEED = 0
TOP_CURRENCIES = ("US Dollar", "Euro", "Swiss Franc", "Yuan", "Bitcoin")
PAYMENT_FORMATS = ("Cheque", "Credit Card", "ACH", "Cash", "Reinvestment", "Wire", "Bitcoin")

BASE_NO_GRAPH = list(model.BASE)  # ["out_n", "out_sum", "in_n", "in_sum"] for baseline parity
BASE_COUNTS = ["out_n", "in_n"]   # currency-agnostic counts for Phase 2 feature sets


def _distinct_count(n, keys, vals):
    if len(keys) == 0:
        return np.zeros(n, dtype=np.float64)
    order = np.lexsort((vals, keys))
    ks, vs = keys[order], vals[order]
    keep = np.empty(len(ks), dtype=bool)
    keep[0] = True
    keep[1:] = (ks[1:] != ks[:-1]) | (vs[1:] != vs[:-1])
    return np.bincount(ks[keep], minlength=n).astype(np.float64)


def _new_counterparties(n, keys, vals, ts, cutoff):
    """Count distinct counterparties whose FIRST interaction with key is in recent window."""
    if len(keys) == 0:
        z = np.zeros(n, dtype=np.float64)
        return z, z.copy(), z.copy()
    order = np.lexsort((ts, vals, keys))
    ks, vs, tss = keys[order], vals[order], ts[order]
    keep = np.empty(len(ks), dtype=bool)
    keep[0] = True
    keep[1:] = (ks[1:] != ks[:-1]) | (vs[1:] != vs[:-1])
    k_u, t_first = ks[keep], tss[keep]
    total_dist = np.bincount(k_u, minlength=n).astype(np.float64)
    m24 = t_first > (cutoff - 86400.0)
    m72 = t_first > (cutoff - 259200.0)
    new24 = np.bincount(k_u[m24], minlength=n).astype(np.float64) if m24.any() else np.zeros(n, dtype=np.float64)
    new72 = np.bincount(k_u[m72], minlength=n).astype(np.float64) if m72.any() else np.zeros(n, dtype=np.float64)
    return total_dist, new24, new72


def _timing_stats(n, src, dst, ts, cutoff):
    if len(ts) == 0:
        z = np.zeros(n, dtype=np.float64)
        return z, z.copy(), z.copy(), z.copy(), z.copy(), z.copy()
    non_self = src != dst
    all_acc = np.concatenate([src, dst[non_self]])
    all_ts = np.concatenate([ts, ts[non_self]])
    order = np.lexsort((all_ts, all_acc))
    acc_s, ts_s = all_acc[order], all_ts[order]

    first_mask = np.empty(len(acc_s), dtype=bool)
    first_mask[0] = True
    first_mask[1:] = acc_s[1:] != acc_s[:-1]
    last_mask = np.empty(len(acc_s), dtype=bool)
    last_mask[-1] = True
    last_mask[:-1] = acc_s[:-1] != acc_s[1:]

    first_ts = np.full(n, cutoff, dtype=np.float64)
    last_ts = np.full(n, cutoff, dtype=np.float64)
    first_ts[acc_s[first_mask]] = ts_s[first_mask]
    last_ts[acc_s[last_mask]] = ts_s[last_mask]

    recency = cutoff - last_ts
    span = last_ts - first_ts

    # Inter-arrival times between consecutive transactions of the same account
    same = acc_s[1:] == acc_s[:-1]
    iat_mean = np.zeros(n, dtype=np.float64)
    iat_min = np.zeros(n, dtype=np.float64)
    iat_std = np.zeros(n, dtype=np.float64)
    if same.any():
        pair_acc = acc_s[1:][same]
        diffs = ts_s[1:][same] - ts_s[:-1][same]
        cnt = np.bincount(pair_acc, minlength=n).astype(np.float64)
        has = cnt > 0
        s1 = np.bincount(pair_acc, weights=diffs, minlength=n)
        s2 = np.bincount(pair_acc, weights=diffs * diffs, minlength=n)
        iat_mean[has] = s1[has] / cnt[has]
        var = np.maximum(0.0, (s2[has] / cnt[has]) - iat_mean[has] ** 2)
        iat_std[has] = np.sqrt(var)
        mins = np.full(n, np.inf, dtype=np.float64)
        np.minimum.at(mins, pair_acc, diffs)
        iat_min[has] = mins[has]

    # Night fraction (UTC hours < 6 or >= 22)
    hours = (all_ts % 86400.0) / 3600.0
    is_night = ((hours < 6.0) | (hours >= 22.0)).astype(np.float64)
    tot_tx = np.bincount(all_acc, minlength=n).astype(np.float64)
    night_tx = np.bincount(all_acc, weights=is_night, minlength=n)
    night_frac = np.divide(night_tx, np.maximum(tot_tx, 1.0))
    return recency, span, iat_mean, iat_min, iat_std, night_frac


def build_features(df, cutoff=None):
    """Build baseline + Phase 2 feature matrix strictly from rows in ``df``.

    Caller must pass only rows with ``ts <= cutoff``. ``cutoff`` defaults to
    ``df["ts"].max()`` if omitted.
    """
    if cutoff is None:
        cutoff = float(df["ts"].max()) if len(df) else 0.0
    both = pd.concat([df["src"], df["dst"]], ignore_index=True)
    codes, uniques = pd.factorize(both, sort=False)
    n = len(uniques)
    half = len(df)
    src = np.asarray(codes[:half], dtype=np.int32)
    dst = np.asarray(codes[half:], dtype=np.int32)
    ts = df["ts"].to_numpy(dtype=np.float64)
    amt = df["amount"].to_numpy(dtype=np.float64)

    out_n = np.bincount(src, minlength=n).astype(np.float64)
    in_n = np.bincount(dst, minlength=n).astype(np.float64)
    out_sum = np.bincount(src, weights=amt, minlength=n)
    in_sum = np.bincount(dst, weights=amt, minlength=n)

    cols = {
        "out_n": out_n,
        "out_sum": out_sum,
        "in_n": in_n,
        "in_sum": in_sum,
    }
    groups = {"currency": [], "payment_format": [], "timing": [], "velocity": [], "new_counterparty": []}

    # 1. Currency features (per-currency sums and counts; never mixed across currencies)
    pay_cur = df["pay_cur"].astype(str).to_numpy() if "pay_cur" in df.columns else np.full(half, "Unknown")
    rec_cur = df["rec_cur"].astype(str).to_numpy() if "rec_cur" in df.columns else np.full(half, "Unknown")
    pay_codes, _ = pd.factorize(pay_cur, sort=False)
    rec_codes, _ = pd.factorize(rec_cur, sort=False)
    cols["out_n_pay_cur"] = _distinct_count(n, src, np.asarray(pay_codes, dtype=np.int32))
    cols["in_n_rec_cur"] = _distinct_count(n, dst, np.asarray(rec_codes, dtype=np.int32))
    fx_mis = (pay_cur != rec_cur).astype(np.float64)
    cols["out_fx_mismatch_n"] = np.bincount(src, weights=fx_mis, minlength=n)
    cols["out_fx_mismatch_frac"] = np.divide(cols["out_fx_mismatch_n"], np.maximum(out_n, 1.0))
    if "amount_received" in df.columns:
        amt_rec = df["amount_received"].to_numpy(dtype=np.float64)
        amt_mis = (amt != amt_rec).astype(np.float64)
    else:
        amt_mis = np.zeros(half, dtype=np.float64)
    cols["out_amt_mismatch_n"] = np.bincount(src, weights=amt_mis, minlength=n)
    cols["out_amt_mismatch_frac"] = np.divide(cols["out_amt_mismatch_n"], np.maximum(out_n, 1.0))
    groups["currency"].extend([
        "out_n_pay_cur", "in_n_rec_cur", "out_fx_mismatch_n", "out_fx_mismatch_frac",
        "out_amt_mismatch_n", "out_amt_mismatch_frac",
    ])
    for cur in TOP_CURRENCIES:
        slug = cur.lower().replace(" ", "_")
        m_out = (pay_cur == cur)
        m_in = (rec_cur == cur)
        c_out = np.bincount(src[m_out], minlength=n).astype(np.float64) if m_out.any() else np.zeros(n)
        s_out = np.bincount(src[m_out], weights=amt[m_out], minlength=n) if m_out.any() else np.zeros(n)
        c_in = np.bincount(dst[m_in], minlength=n).astype(np.float64) if m_in.any() else np.zeros(n)
        cols[f"cur_out_n_{slug}"] = c_out
        cols[f"cur_out_sum_{slug}"] = s_out
        cols[f"cur_in_n_{slug}"] = c_in
        groups["currency"].extend([f"cur_out_n_{slug}", f"cur_out_sum_{slug}", f"cur_in_n_{slug}"])

    # 2. Payment format features
    pay_fmt = df["pay_fmt"].astype(str).to_numpy() if "pay_fmt" in df.columns else np.full(half, "Unknown")
    for fmt in PAYMENT_FORMATS:
        slug = fmt.lower().replace(" ", "_")
        m_f = (pay_fmt == fmt)
        cnt_f = np.bincount(src[m_f], minlength=n).astype(np.float64) if m_f.any() else np.zeros(n)
        frac_f = np.divide(cnt_f, np.maximum(out_n, 1.0))
        cols[f"fmt_out_n_{slug}"] = cnt_f
        cols[f"fmt_out_frac_{slug}"] = frac_f
        groups["payment_format"].extend([f"fmt_out_n_{slug}", f"fmt_out_frac_{slug}"])
    self_m = (src == dst).astype(np.float64)
    cols["self_tx_n"] = np.bincount(src, weights=self_m, minlength=n)
    cols["self_tx_frac"] = np.divide(cols["self_tx_n"], np.maximum(out_n, 1.0))
    groups["payment_format"].extend(["self_tx_n", "self_tx_frac"])

    # 3. Timing features
    recency, span, iat_mean, iat_min, iat_std, night_frac = _timing_stats(n, src, dst, ts, cutoff)
    cols["recency_sec"] = recency
    cols["active_span_sec"] = span
    cols["iat_mean_sec"] = iat_mean
    cols["iat_min_sec"] = iat_min
    cols["iat_std_sec"] = iat_std
    cols["night_frac"] = night_frac
    groups["timing"].extend(["recency_sec", "active_span_sec", "iat_mean_sec", "iat_min_sec", "iat_std_sec", "night_frac"])

    # 4. Velocity features (counts & ratios only; no cross-currency sums)
    w24 = ts > (cutoff - 86400.0)
    w72 = ts > (cutoff - 259200.0)
    cols["out_n_24h"] = np.bincount(src[w24], minlength=n).astype(np.float64) if w24.any() else np.zeros(n)
    cols["in_n_24h"] = np.bincount(dst[w24], minlength=n).astype(np.float64) if w24.any() else np.zeros(n)
    cols["out_n_72h"] = np.bincount(src[w72], minlength=n).astype(np.float64) if w72.any() else np.zeros(n)
    cols["in_n_72h"] = np.bincount(dst[w72], minlength=n).astype(np.float64) if w72.any() else np.zeros(n)
    cols["out_burst_24h"] = np.divide(cols["out_n_24h"], np.maximum(out_n, 1.0))
    cols["in_burst_24h"] = np.divide(cols["in_n_24h"], np.maximum(in_n, 1.0))
    groups["velocity"].extend(["out_n_24h", "in_n_24h", "out_n_72h", "in_n_72h", "out_burst_24h", "in_burst_24h"])

    # 5. New-counterparty features (excluding self-transfers)
    non_self = src != dst
    out_dist, out_new24, out_new72 = _new_counterparties(n, src[non_self], dst[non_self], ts[non_self], cutoff)
    in_dist, in_new24, in_new72 = _new_counterparties(n, dst[non_self], src[non_self], ts[non_self], cutoff)
    cols["out_distinct"] = out_dist
    cols["in_distinct"] = in_dist
    cols["out_new_24h"] = out_new24
    cols["in_new_24h"] = in_new24
    cols["out_new_72h"] = out_new72
    cols["in_new_72h"] = in_new72
    cols["out_repeat_ratio"] = np.divide(out_n, np.maximum(out_dist, 1.0))
    cols["in_repeat_ratio"] = np.divide(in_n, np.maximum(in_dist, 1.0))
    groups["new_counterparty"].extend([
        "out_distinct", "in_distinct", "out_new_24h", "in_new_24h",
        "out_new_72h", "in_new_72h", "out_repeat_ratio", "in_repeat_ratio",
    ])

    X = pd.DataFrame(cols, index=pd.Index([str(u) for u in uniques]))
    X.attrs["feature_groups"] = groups
    return X


def split_three_way(df, q1=0.35, q2=0.55, q3=0.70):
    t1, t2, t3 = (float(v) for v in df["ts"].quantile([q1, q2, q3]))
    if not (t1 < t2 < t3):
        raise ValueError(f"time split collapsed: t1={t1} t2={t2} t3={t3}")
    return t1, t2, t3


def fit_predict_rf(Xtr, ytr, Xte, cols, n_jobs=-1, seed=SEED):
    clf = RandomForestClassifier(
        n_estimators=200, min_samples_leaf=5, class_weight="balanced",
        random_state=seed, n_jobs=n_jobs,
    )
    clf.fit(Xtr[cols].to_numpy(), np.asarray(ytr, dtype=np.int32))
    if len(clf.classes_) == 1:
        p = np.full(len(Xte), 1.0 if clf.classes_[0] == 1 else 0.0)
    else:
        p = clf.predict_proba(Xte[cols].to_numpy())[:, 1]
    return p, clf


def fit_predict_lgbm(Xtr, ytr, Xte, cols, params=None, n_jobs=4, seed=SEED):
    y = np.asarray(ytr, dtype=np.int32)
    pos = int((y == 1).sum())
    neg = int((y == 0).sum())
    scale_pos = float(neg / pos) if pos > 0 else 1.0
    cfg = {
        "n_estimators": 200,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_child_samples": 50,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "scale_pos_weight": scale_pos,
        "force_col_wise": True,
        "random_state": seed,
        "n_jobs": n_jobs,
        "verbose": -1,
    }
    if params:
        cfg.update(params)
    clf = LGBMClassifier(**cfg)
    clf.fit(Xtr[cols].to_numpy(dtype=np.float32), y)
    if len(clf.classes_) == 1:
        p = np.full(len(Xte), 1.0 if clf.classes_[0] == 1 else 0.0)
    else:
        p = clf.predict_proba(Xte[cols].to_numpy(dtype=np.float32))[:, 1]
    return p, clf
