import numpy as np
import pandas as pd

from fraudlens import model, model_v2


def _rich_frame(rows):
    return pd.DataFrame(
        rows,
        columns=["ts", "src", "dst", "amount", "label", "pay_cur", "rec_cur", "pay_fmt", "amount_received"],
    )


def test_phase2_features_ignore_future_rows_and_labels():
    rows = [
        # Past window (ts <= 100)
        (10.0, "a", "b", 100.0, 0, "US Dollar", "US Dollar", "Wire", 100.0),
        (50.0, "a", "c", 200.0, 0, "Euro", "US Dollar", "ACH", 210.0),
        (90.0, "a", "a", 50.0, 0, "Bitcoin", "Bitcoin", "Bitcoin", 50.0),
        (95.0, "d", "a", 80.0, 0, "Yuan", "Yuan", "Cash", 80.0),
        # Future window (ts > 100): new counterparty, new currency, new format, huge amounts
        (101.0, "a", "future_acct", 999999.0, 1, "Swiss Franc", "Swiss Franc", "Cheque", 999999.0),
        (120.0, "future_only", "a", 5000.0, 1, "Rupee", "Rupee", "Credit Card", 5000.0),
    ]
    df = _rich_frame(rows)
    cutoff = 100.0
    past = df.loc[df["ts"] <= cutoff].copy()
    X = model_v2.build_features(past, cutoff=cutoff)

    # Future-only account must not appear
    assert "future_only" not in X.index
    assert "future_acct" not in X.index

    # Currency group: no Swiss Franc, no cross-currency mixing in per-currency sums
    assert X.loc["a", "cur_out_sum_us_dollar"] == 100.0
    assert X.loc["a", "cur_out_sum_euro"] == 200.0
    assert X.loc["a", "cur_out_sum_swiss_franc"] == 0.0
    assert X.loc["a", "out_fx_mismatch_n"] == 1.0
    assert X.loc["a", "out_amt_mismatch_n"] == 1.0

    # Payment format group
    assert X.loc["a", "fmt_out_n_wire"] == 1.0
    assert X.loc["a", "fmt_out_n_ach"] == 1.0
    assert X.loc["a", "fmt_out_n_cheque"] == 0.0
    assert X.loc["a", "self_tx_n"] == 1.0

    # Timing group (all tx for 'a' in <=100: 10, 50, 90, 95 -> last=95, first=10)
    assert X.loc["a", "recency_sec"] == 5.0
    assert X.loc["a", "active_span_sec"] == 85.0
    assert X.loc["a", "iat_min_sec"] == 5.0

    # Velocity group (cutoff=100, 24h = 86400s -> all 4 <=100 are in 24h, future at 101 excluded)
    assert X.loc["a", "out_n_24h"] == 3.0
    assert X.loc["a", "in_n_24h"] == 2.0  # self-loop at 90 + d->a at 95

    # New-counterparty group: b (t=10) and c (t=50) non-self out; d (t=95) non-self in
    assert X.loc["a", "out_distinct"] == 2.0
    assert X.loc["a", "in_distinct"] == 1.0

    # Flipping labels in past rows must not change any feature
    flipped = past.copy()
    flipped["label"] = 1 - flipped["label"]
    Y = model_v2.build_features(flipped, cutoff=cutoff)
    pd.testing.assert_frame_equal(X.sort_index(), Y.sort_index())


def test_new_counterparty_24h_excludes_prior_counterparties():
    cutoff = 200_000.0
    rows = [
        # Old counterparty b first seen well before 24h window, repeated inside 24h
        (10_000.0, "a", "b", 10.0, 0, "US Dollar", "US Dollar", "ACH", 10.0),
        (cutoff - 100.0, "a", "b", 10.0, 0, "US Dollar", "US Dollar", "ACH", 10.0),
        # Brand new counterparty c first seen inside 24h window
        (cutoff - 50.0, "a", "c", 10.0, 0, "US Dollar", "US Dollar", "ACH", 10.0),
    ]
    X = model_v2.build_features(_rich_frame(rows), cutoff=cutoff)
    assert X.loc["a", "out_distinct"] == 2.0
    assert X.loc["a", "out_new_24h"] == 1.0  # only c is new in last 24h


def test_phase2_models_compare_identically_and_load_ibm_meta(tmp_path):
    path = tmp_path / "mini.csv"
    path.write_text(
        "Timestamp,From Bank,Account,To Bank,Account,Amount Received,Receiving Currency,"
        "Amount Paid,Payment Currency,Payment Format,Is Laundering\n"
        "2022/09/01 00:00,10,A1,11,A2,10.0,US Dollar,10.0,US Dollar,Wire,0\n"
        "2022/09/01 01:00,10,A1,12,A3,20.0,Euro,22.0,US Dollar,ACH,1\n"
        "2022/09/02 00:00,11,A2,10,A1,5.0,US Dollar,5.0,US Dollar,Cash,0\n"
        "2022/09/03 00:00,12,A3,13,A4,7.0,US Dollar,7.0,US Dollar,Cheque,0\n"
        "2022/09/04 00:00,13,A4,10,A1,9.0,US Dollar,9.0,US Dollar,Wire,1\n",
        encoding="utf-8",
    )
    df = model_v2_load = __import__("fraudlens.data", fromlist=["load_ibm"]).load_ibm(path, include_meta=True)
    assert {"pay_cur", "rec_cur", "pay_fmt", "amount_received"}.issubset(df.columns)
    t1, t2, t3 = model_v2.split_three_way(df)
    assert t1 < t2 < t3
    Xtr = model_v2.build_features(df.loc[df["ts"] <= t1], cutoff=t1)
    Xva = model_v2.build_features(df.loc[df["ts"] <= t2], cutoff=t2)
    ytr = model.labels(df.loc[(df["ts"] > t1) & (df["ts"] <= t2)], Xtr.index)
    cols = model_v2.BASE_COUNTS + Xtr.attrs["feature_groups"]["currency"]
    p_rf, _ = model_v2.fit_predict_rf(Xtr, ytr, Xva, cols, n_jobs=1, seed=0)
    p_lgb, _ = model_v2.fit_predict_lgbm(Xtr, ytr, Xva, cols, n_jobs=1, seed=0)
    assert len(p_rf) == len(Xva) and len(p_lgb) == len(Xva)
