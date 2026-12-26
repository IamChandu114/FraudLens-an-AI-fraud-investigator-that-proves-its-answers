"""Leakage-safe account model: features from the past, labels from a later window.

Graph degrees, PageRank and component size match a NetworkX DiGraph built on
unique directed pairs: repeated transfers between the same accounts are one
edge, and edges are unweighted. That keeps the original feature definitions
without building a Python graph of several million edges.

``cycle_size`` is the strongly connected component size. It is the same number
for every account in a component, and it counts cycles that are not ordered in
time. ``reciprocal`` is the improvement: how many other accounts share a strict
time-ordered two-cycle with this account inside the same feature window. Either
account may send first. A same-timestamp swap does not count.
"""
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, precision_score, recall_score

BASE = ["out_n", "out_sum", "in_n", "in_sum"]
GRAPH = ["out_deg", "in_deg", "pagerank", "cycle_size"]
RECIPROCAL = ["reciprocal"]
IMPROVED = GRAPH + RECIPROCAL

RF_KW = dict(n_estimators=200, min_samples_leaf=5, class_weight="balanced", random_state=0)


def split_times(df, q1=0.4, q2=0.7):
    t1, t2 = (float(v) for v in df["ts"].quantile([q1, q2]))
    if not t1 < t2:
        raise ValueError(f"time split collapsed: t1={t1} t2={t2}")
    return t1, t2


def _unique_edges(src, dst):
    if len(src) == 0:
        return src, dst
    order = np.lexsort((dst, src))
    s, d = src[order], dst[order]
    keep = np.empty(len(s), dtype=bool)
    keep[0] = True
    keep[1:] = (s[1:] != s[:-1]) | (d[1:] != d[:-1])
    return s[keep], d[keep]


def _pagerank(n, src, dst, alpha=0.85, tol=1e-6, max_iter=100):
    """Power iteration matching networkx.pagerank on a simple DiGraph."""
    if n == 0:
        return np.array([], dtype=np.float64)
    out = np.bincount(src, minlength=n).astype(np.float64)
    dangling = out == 0
    inv = np.zeros(n, dtype=np.float64)
    inv[~dangling] = 1.0 / out[~dangling]
    x = np.full(n, 1.0 / n)
    for _ in range(max_iter):
        prev = x
        flowed = np.zeros(n, dtype=np.float64)
        if len(src):
            np.add.at(flowed, dst, prev[src] * inv[src])
        x = alpha * (flowed + prev[dangling].sum() / n) + (1.0 - alpha) / n
        if np.abs(x - prev).sum() < n * tol:
            return x
    raise RuntimeError(f"pagerank did not converge in {max_iter} iterations")


def _scc_sizes(n, src, dst):
    """Strongly connected component size. Size 1 means no multi-account component.

    SciPy's sparse routine matches NetworkX on a simple directed graph and stays
    practical on the multi-million-edge IBM graph.
    """
    if n == 0:
        return np.ones(0, dtype=np.int32)
    if len(src) == 0:
        return np.ones(n, dtype=np.int32)
    graph = csr_matrix((np.ones(len(src), dtype=np.uint8), (src, dst)), shape=(n, n))
    n_comp, labels = connected_components(graph, directed=True, connection="strong", return_labels=True)
    counts = np.bincount(labels, minlength=n_comp)
    return counts[labels].astype(np.int32)


def _reciprocal(n, src, dst, ts):
    """Distinct counterparties in a later-return pair. Self-transfers are excluded."""
    out = np.zeros(n, dtype=np.int32)
    if len(src) == 0:
        return out
    mask = src != dst
    src, dst, ts = src[mask], dst[mask], ts[mask]
    if len(src) == 0:
        return out
    order = np.lexsort((ts, dst, src))
    src, dst, ts = src[order], dst[order], ts[order]
    boundary = np.empty(len(src), dtype=bool)
    boundary[0] = True
    boundary[1:] = (src[1:] != src[:-1]) | (dst[1:] != dst[:-1])
    idx = np.flatnonzero(boundary)
    ends = np.empty(len(idx), dtype=np.int64)
    ends[:-1] = idx[1:] - 1
    ends[-1] = len(src) - 1
    su, du = src[idx], dst[idx]
    tmin, tmax = ts[idx], ts[ends]
    key = su.astype(np.int64) * n + du
    rev = du.astype(np.int64) * n + su
    orderk = np.argsort(key, kind="mergesort")
    key_s = key[orderk]
    pos = np.searchsorted(key_s, rev)
    valid = pos < len(key_s)
    pos_c = np.clip(pos, 0, max(len(key_s) - 1, 0))
    match = valid & (key_s[pos_c] == rev)
    ok = np.zeros(len(su), dtype=bool)
    ok[match] = tmin[match] < tmax[orderk[pos_c[match]]]
    if not ok.any():
        return out
    # Both endpoints participate. Keep one row when each direction qualifies.
    lo = np.minimum(su, du).astype(np.int64)
    hi = np.maximum(su, du).astype(np.int64)
    und = lo * np.int64(n) + hi
    ok_idx = np.flatnonzero(ok)
    und_ok = und[ok_idx]
    order_u = np.argsort(und_ok, kind="mergesort")
    sorted_u = und_ok[order_u]
    dup = np.empty(len(sorted_u), dtype=bool)
    dup[0] = False
    dup[1:] = sorted_u[1:] == sorted_u[:-1]
    ok[ok_idx[order_u[dup]]] = False
    out += np.bincount(su[ok], minlength=n).astype(np.int32)
    out += np.bincount(du[ok], minlength=n).astype(np.int32)
    return out


def features(df, with_graph=True):
    src_s = df["src"]
    dst_s = df["dst"]
    both = pd.concat([src_s, dst_s], ignore_index=True)
    codes, uniques = pd.factorize(both, sort=False)
    n = len(uniques)
    half = len(df)
    src = np.asarray(codes[:half], dtype=np.int32)
    dst = np.asarray(codes[half:], dtype=np.int32)
    amount = df["amount"].to_numpy(dtype=np.float64)
    data = {
        "out_n": np.bincount(src, minlength=n).astype(np.float64),
        "out_sum": np.bincount(src, weights=amount, minlength=n),
        "in_n": np.bincount(dst, minlength=n).astype(np.float64),
        "in_sum": np.bincount(dst, weights=amount, minlength=n),
    }
    if with_graph:
        su, du = _unique_edges(src, dst)
        data["out_deg"] = np.bincount(su, minlength=n).astype(np.float64) if len(su) else np.zeros(n)
        data["in_deg"] = np.bincount(du, minlength=n).astype(np.float64) if len(du) else np.zeros(n)
        data["pagerank"] = _pagerank(n, su, du)
        data["cycle_size"] = _scc_sizes(n, su, du).astype(np.float64)
        data["reciprocal"] = _reciprocal(n, src, dst, df["ts"].to_numpy(dtype=np.float64)).astype(np.float64)
    index = pd.Index([str(u) for u in uniques])
    return pd.DataFrame(data, index=index)


def labels(window, index):
    """1 if the account is either side of a laundering transaction in ``window``."""
    lab = window["label"].to_numpy()
    bad = lab == 1
    idx = pd.Index(index).astype(str)
    if not bad.any():
        return np.zeros(len(idx), dtype=np.int8)
    flagged = pd.unique(np.concatenate([
        window["src"].to_numpy()[bad].astype(str),
        window["dst"].to_numpy()[bad].astype(str),
    ]))
    return np.asarray(idx.isin(flagged), dtype=np.int8)


def _metrics(y, p):
    y = np.asarray(y)
    p = np.asarray(p, dtype=np.float64)
    pred = p > 0.5
    k = max(1, int(round(0.01 * len(y))))
    top = np.zeros(len(y), dtype=bool)
    if len(y):
        top[np.argpartition(-p, k - 1)[:k]] = True
    pr = None if len(y) == 0 or y.min() == y.max() else float(average_precision_score(y, p))
    return {
        "pr_auc": None if pr is None else round(pr, 6),
        "precision_at_0_5": round(float(precision_score(y, pred, zero_division=0)), 6),
        "recall_at_0_5": round(float(recall_score(y, pred, zero_division=0)), 6),
        "precision_at_top_1pct": round(float(precision_score(y, top, zero_division=0)), 6),
        "recall_at_top_1pct": round(float(recall_score(y, top, zero_division=0)), 6),
        "base_rate": round(float(y.mean()) if len(y) else 0.0, 6),
        "n": int(len(y)),
        "n_positive": int(y.sum()) if len(y) else 0,
    }


def _fit(Xtr, ytr, Xte, cols, n_jobs):
    clf = RandomForestClassifier(n_jobs=n_jobs, **RF_KW)
    y = np.asarray(ytr, dtype=np.int32)
    clf.fit(Xtr[cols].to_numpy(), y)
    if len(clf.classes_) == 1:
        p = np.full(len(Xte), 1.0 if clf.classes_[0] == 1 else 0.0)
    else:
        p = clf.predict_proba(Xte[cols].to_numpy())[:, 1]
    importance = {c: round(float(v), 6) for c, v in zip(cols, clf.feature_importances_)}
    return p, importance


def evaluate(df, n_jobs=1, verbose=False):
    """Fit the aggregate model, the original graph model, and the reciprocal model.

    All three use one pair of windows, one pair of feature matrices and the same
    forest hyperparameters. Only the column list changes.
    """
    import time
    t1, t2 = split_times(df)
    ts = df["ts"].to_numpy()
    train_rows = df.loc[ts <= t1]
    test_rows = df.loc[ts <= t2]
    t_feat = time.perf_counter()
    Xtr = features(train_rows, with_graph=True)
    Xte = features(test_rows, with_graph=True)
    feature_sec = time.perf_counter() - t_feat
    if verbose:
        print(f"features in {feature_sec:.1f}s train={len(Xtr)} test={len(Xte)}", flush=True)
    del train_rows, test_rows
    ytr = labels(df.loc[(ts > t1) & (ts <= t2)], Xtr.index)
    yte = labels(df.loc[ts > t2], Xte.index)
    sets = {
        "no_graph": BASE,
        "graph_scc": BASE + GRAPH,
        "graph_temporal": BASE + IMPROVED,
    }
    models, scores = {}, {}
    for name, cols in sets.items():
        t0 = time.perf_counter()
        p, importance = _fit(Xtr, ytr, Xte, cols, n_jobs)
        models[name] = {
            **_metrics(yte, p),
            "n_train": int(len(Xtr)),
            "n_train_positive": int(np.asarray(ytr).sum()),
            "fit_sec": round(time.perf_counter() - t0, 3),
            "features": cols,
            "importance": importance,
        }
        if verbose:
            print(f"{name} pr_auc={models[name]['pr_auc']} fit_sec={models[name]['fit_sec']}", flush=True)
        scores[name] = pd.Series(p, index=Xte.index)
    unseen = int((~Xte.index.isin(Xtr.index)).sum())
    diagnostics = {
        "t1": t1,
        "t2": t2,
        "feature_sec": round(feature_sec, 3),
        "n_train_accounts": int(len(Xtr)),
        "n_test_accounts": int(len(Xte)),
        "test_accounts_unseen_in_train": unseen,
        "cycle_size_nunique_test": int(Xte["cycle_size"].nunique()),
        "cycle_size_max_test": float(Xte["cycle_size"].max()) if len(Xte) else 0.0,
        "reciprocal_positive_frac_test": round(float((Xte["reciprocal"] > 0).mean()) if len(Xte) else 0.0, 6),
        "reciprocal_max_test": float(Xte["reciprocal"].max()) if len(Xte) else 0.0,
    }
    return {"models": models, "scores": scores, **diagnostics}


def train_eval(df, cols, n_jobs=-1):
    """Original return shape: model, test frame, scores, rounded metrics.

    Retained so a single column set can still be scored. Prefer ``evaluate``
    when comparing models; it builds the windows once.
    """
    t1, t2 = split_times(df)
    ts = df["ts"].to_numpy()
    need_graph = any(c not in BASE for c in cols)
    Xtr = features(df.loc[ts <= t1], with_graph=need_graph)
    Xte = features(df.loc[ts <= t2], with_graph=need_graph)
    ytr = labels(df.loc[(ts > t1) & (ts <= t2)], Xtr.index)
    yte = labels(df.loc[ts > t2], Xte.index)
    clf = RandomForestClassifier(n_jobs=n_jobs, **RF_KW)
    y = np.asarray(ytr, dtype=np.int32)
    clf.fit(Xtr[cols].to_numpy(), y)
    if len(clf.classes_) == 1:
        p = np.full(len(Xte), 1.0 if clf.classes_[0] == 1 else 0.0)
    else:
        p = clf.predict_proba(Xte[cols].to_numpy())[:, 1]
    metrics = _metrics(yte, p)
    rounded = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in metrics.items()}
    return clf, Xte, pd.Series(p, index=Xte.index), rounded
