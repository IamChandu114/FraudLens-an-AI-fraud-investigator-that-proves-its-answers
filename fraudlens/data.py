"""Load IBM AML CSV (e.g. HI-Small_Trans.csv) into SQLite, or make synthetic data."""
import csv
import sqlite3
import numpy as np
import pandas as pd

IBM_COLUMNS = [
    "Timestamp", "From Bank", "Account", "To Bank", "Account.1",
    "Amount Received", "Receiving Currency", "Amount Paid",
    "Payment Currency", "Payment Format", "Is Laundering",
]


def synthetic(n_acc=1500, n_tx=20000, rings=60, seed=7):
    r = np.random.default_rng(seed)
    rows = [(r.uniform(0, 100), f"A{a}", f"A{b}", r.lognormal(6, 1), 0)
            for a, b in r.integers(0, n_acc, (n_tx, 2)) if a != b]
    for _ in range(rings):  # laundering cycles
        ring = r.choice(n_acc, 5, replace=False)
        for start in r.uniform(0, 95, 4):  # rings recur over time
            for i in range(5):
                rows.append((start + i, f"A{ring[i]}", f"A{ring[(i + 1) % 5]}",
                             r.lognormal(7, .7), 1))
    return pd.DataFrame(rows, columns=["ts", "src", "dst", "amount", "label"])


def _jsonish(value):
    if isinstance(value, dict):
        return {str(k): _jsonish(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonish(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (pd.Timestamp,)):
        return str(value)
    return value


def _canon_header(header):
    """Rename a repeated Account column to Account.1. Pandas does not always do this."""
    canon = []
    seen_account = 0
    for col in header:
        if col == "Account":
            seen_account += 1
            canon.append("Account" if seen_account == 1 else "Account.1")
        else:
            canon.append(col)
    return canon


def load_ibm(path, include_meta=False):
    """Read an IBM AML transaction file into the internal schema.

    Account ids are ``{bank}_{account}`` because account numbers are only unique
    inside a bank. The Kaggle file names both account columns ``Account``; either
    that raw header or pandas' ``Account.1`` rename is accepted. Amounts are not
    converted across currencies. When ``include_meta=True``, also includes
    ``pay_cur``, ``rec_cur``, ``pay_fmt``, and ``amount_received``.
    """
    with open(path, newline="", encoding="utf-8") as handle:
        header = [c.strip() for c in next(csv.reader(handle))]
    canon = _canon_header(header)
    required = ["Timestamp", "From Bank", "Account", "To Bank", "Account.1",
                "Amount Paid", "Is Laundering"]
    missing = [c for c in required if c not in canon]
    if missing:
        raise ValueError(f"IBM AML file is missing columns: {missing}")
    raw = pd.read_csv(path, header=0, names=canon, low_memory=False)
    raw.columns = [c.strip() for c in raw.columns]
    n_raw = int(len(raw))
    null_rows = int(raw[required].isna().any(axis=1).sum())
    raw = raw.dropna(subset=required).copy()
    ts = pd.to_datetime(raw["Timestamp"], format="%Y/%m/%d %H:%M", errors="coerce")
    bad_ts = int(ts.isna().sum())
    if bad_ts == len(ts) and len(ts):
        ts = pd.to_datetime(raw["Timestamp"], errors="coerce")
        bad_ts = int(ts.isna().sum())
    paid = pd.to_numeric(raw["Amount Paid"], errors="coerce")
    bad_amt = int(paid.isna().sum())
    labels = pd.to_numeric(raw["Is Laundering"], errors="coerce")
    bad_label = int(labels.isna().sum())
    keep = ts.notna() & paid.notna() & labels.notna()
    raw, ts, paid, labels = raw.loc[keep], ts.loc[keep], paid.loc[keep], labels.loc[keep]

    src = raw["From Bank"].astype("int64").astype(str) + "_" + raw["Account"].astype(str)
    dst = raw["To Bank"].astype("int64").astype(str) + "_" + raw["Account.1"].astype(str)
    both = pd.Categorical(pd.concat([src, dst], ignore_index=True))
    n = len(raw)
    src_c = pd.Series(both[:n]).reset_index(drop=True)
    dst_c = pd.Series(both[n:]).reset_index(drop=True)
    # datetime64[ns] -> unix seconds without depending on Series.view
    ts_s = ts.to_numpy(dtype="datetime64[ns]").astype("int64") / 1e9
    frame_data = {
        "ts": ts_s,
        "src": src_c,
        "dst": dst_c,
        "amount": paid.to_numpy(dtype=np.float64),
        "label": labels.to_numpy(dtype=np.int8),
    }
    if include_meta:
        frame_data["pay_cur"] = pd.Categorical(raw["Payment Currency"].astype(str)) if "Payment Currency" in raw.columns else pd.Categorical(["Unknown"] * n)
        frame_data["rec_cur"] = pd.Categorical(raw["Receiving Currency"].astype(str)) if "Receiving Currency" in raw.columns else pd.Categorical(["Unknown"] * n)
        frame_data["pay_fmt"] = pd.Categorical(raw["Payment Format"].astype(str)) if "Payment Format" in raw.columns else pd.Categorical(["Unknown"] * n)
        if "Amount Received" in raw.columns:
            rec_amt = pd.to_numeric(raw["Amount Received"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        else:
            rec_amt = paid.to_numpy(dtype=np.float64)
        frame_data["amount_received"] = rec_amt
    df = pd.DataFrame(frame_data)
    self_n = int((src_c.cat.codes.to_numpy() == dst_c.cat.codes.to_numpy()).sum())
    pay_cur = (raw["Payment Currency"].astype(str).value_counts().to_dict()
               if "Payment Currency" in raw.columns else {})
    rec_cur = (raw["Receiving Currency"].astype(str).value_counts().to_dict()
               if "Receiving Currency" in raw.columns else {})
    formats = (raw["Payment Format"].astype(str).value_counts().to_dict()
               if "Payment Format" in raw.columns else {})
    mismatch = None
    if "Amount Received" in raw.columns:
        received = pd.to_numeric(raw["Amount Received"], errors="coerce")
        mismatch = int((received.notna() & (received.to_numpy() != df["amount"].to_numpy())).sum())
    identity = ["Timestamp", "From Bank", "Account", "To Bank", "Account.1", "Amount Paid"]
    duplicate_rows = int(raw.duplicated(subset=identity).sum())
    label_values = {int(k): int(v) for k, v in pd.Series(df["label"]).value_counts().items()}
    quality = {
        "format": "IBM AML transaction CSV",
        "rows_raw": n_raw,
        "rows": int(len(df)),
        "rows_dropped": int(n_raw - len(df)),
        "null_required_rows": null_rows,
        "unparsed_timestamps": bad_ts,
        "unparsed_amounts": bad_amt,
        "unparsed_labels": bad_label,
        "duplicate_identity_rows": duplicate_rows,
        "accounts": int(len(both.categories)),
        "self_transfers": self_n,
        "self_transfer_rate": round(self_n / len(df), 6) if len(df) else None,
        "laundering_transactions": int((df["label"] == 1).sum()),
        "laundering_transaction_rate": round(float((df["label"] == 1).mean()), 6) if len(df) else None,
        "label_values": label_values,
        "ts_min": float(df["ts"].min()) if len(df) else None,
        "ts_max": float(df["ts"].max()) if len(df) else None,
        "timestamp_min": str(pd.to_datetime(df["ts"].min(), unit="s")) if len(df) else None,
        "timestamp_max": str(pd.to_datetime(df["ts"].max(), unit="s")) if len(df) else None,
        "timestamps_sorted": bool(df["ts"].is_monotonic_increasing),
        "amount_min": float(df["amount"].min()) if len(df) else None,
        "amount_max": float(df["amount"].max()) if len(df) else None,
        "negative_amounts": int((df["amount"] < 0).sum()),
        "payment_currencies": _jsonish(pay_cur),
        "receiving_currencies": _jsonish(rec_cur),
        "payment_formats": _jsonish(formats),
        "amount_paid_ne_received": mismatch,
        "amounts_not_fx_converted": len(pay_cur) > 1 or len(rec_cur) > 1,
        "columns": header,
        "columns_canonical": canon,
    }
    df.attrs["quality"] = quality
    return df


def to_db(df, path=":memory:"):
    """Stream rows into SQLite. Chunks avoid holding a second full string copy."""
    con = sqlite3.connect(path)
    con.execute("PRAGMA journal_mode=OFF")
    con.execute("PRAGMA synchronous=OFF")
    con.execute("DROP TABLE IF EXISTS tx")
    con.execute("CREATE TABLE tx (ts REAL, src TEXT, dst TEXT, amount REAL, label INTEGER)")
    step = 100_000
    for start in range(0, len(df), step):
        part = df.iloc[start:start + step]
        rows = zip(
            part["ts"].to_numpy(dtype=np.float64).tolist(),
            part["src"].astype(str).tolist(),
            part["dst"].astype(str).tolist(),
            part["amount"].to_numpy(dtype=np.float64).tolist(),
            part["label"].to_numpy(dtype=np.int64).tolist(),
        )
        con.executemany("INSERT INTO tx VALUES (?,?,?,?,?)", rows)
    con.execute("CREATE INDEX i_src ON tx(src)")
    con.execute("CREATE INDEX i_dst ON tx(dst)")
    con.commit()
    return con
