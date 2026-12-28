"""Score a human-filled claim_labels.csv sheet for supported and relevant columns.

Does not fill blank labels. Optionally pass --eval <llm_eval_full.json> to measure
agreement between human `supported` labels and the code / code+LLM critic decisions
without storing critic decisions inside the blind CSV.
"""
import argparse
import json

import pandas as pd

SUPPORTED_MAP = {
    "1": 1, "0": 0, "true": 1, "false": 0, "yes": 1, "no": 0,
    "supported": 1, "unsupported": 0,
}
RELEVANT_MAP = {
    "1": 1, "0": 0, "true": 1, "false": 0, "yes": 1, "no": 0,
    "relevant": 1, "irrelevant": 0, "not relevant": 0,
}


def _score_column(frame, col, mapping):
    raw = frame[col].str.strip().str.lower()
    mapped = raw.map(mapping)
    labeled = mapped.notna()
    n_labeled = int(labeled.sum())
    n_blank = int((raw == "").sum())
    n_invalid = int((raw != "").sum() - n_labeled)
    n_yes = int((mapped[labeled] == 1).sum()) if n_labeled else 0
    n_no = int((mapped[labeled] == 0).sum()) if n_labeled else 0
    return {
        "n_rows": int(len(frame)),
        "n_labeled": n_labeled,
        "n_blank": n_blank,
        "n_invalid": n_invalid,
        "n_yes": n_yes,
        "n_no": n_no,
        "rate": round(n_yes / n_labeled, 6) if n_labeled else None,
    }, mapped


def _eval_agreement(frame, human_sup, eval_path):
    with open(eval_path, encoding="utf-8") as fh:
        payload = json.load(fh)
    lookup = {}
    for case in payload.get("cases", []):
        key_base = (str(case.get("account", "")), str(case.get("origin", "")))
        code_set = set(case.get("claims", {}).get("code", []))
        both_set = set(case.get("claims", {}).get("code_llm", []))
        for line in case.get("claims", {}).get("none", []):
            lookup[(key_base[0], key_base[1], line)] = {
                "code": int(line in code_set),
                "code_llm": int(line in both_set),
            }
    out = {}
    for arm in ("code", "code_llm"):
        matched = []
        for idx, row in frame.iterrows():
            h = human_sup.loc[idx]
            if pd.isna(h):
                continue
            key = (str(row.get("account", "")), str(row.get("origin", "")), str(row.get("claim", "")))
            if key in lookup:
                matched.append((int(h), lookup[key][arm]))
        if not matched:
            out[arm] = {"n_matched": 0, "n_agree": 0, "accuracy": None}
            continue
        agree = sum(1 for h, s in matched if h == s)
        out[arm] = {
            "n_matched": len(matched),
            "n_agree": agree,
            "accuracy": round(agree / len(matched), 6),
        }
    return out


def score_sheet(path, eval_path=None):
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    present = [c for c in ("supported", "relevant") if c in frame.columns]
    if not present:
        raise ValueError("CSV needs 'supported' and 'relevant' columns")
    sup_stats = rev_stats = None
    sup_mapped = rev_mapped = None
    if "supported" in frame.columns:
        sup_stats, sup_mapped = _score_column(frame, "supported", SUPPORTED_MAP)
    if "relevant" in frame.columns:
        rev_stats, rev_mapped = _score_column(frame, "relevant", RELEVANT_MAP)

    any_labeled = ((sup_stats and sup_stats["n_labeled"] > 0)
                   or (rev_stats and rev_stats["n_labeled"] > 0))
    if not any_labeled:
        raise ValueError("supported and relevant are empty; fill them in before scoring")

    result = {"n_rows": int(len(frame))}
    if sup_stats is not None:
        result["supported"] = sup_stats
    if rev_stats is not None:
        result["relevant"] = rev_stats
    if sup_mapped is not None and rev_mapped is not None:
        both = sup_mapped.notna() & rev_mapped.notna()
        n_both = int(both.sum())
        n_both_yes = int(((sup_mapped[both] == 1) & (rev_mapped[both] == 1)).sum()) if n_both else 0
        result["joint"] = {
            "n_both_labeled": n_both,
            "n_both_yes": n_both_yes,
            "rate_both_yes": round(n_both_yes / n_both, 6) if n_both else None,
        }
    if "system_supported" in frame.columns and sup_mapped is not None:
        sys_mapped = frame["system_supported"].str.strip().str.lower().map(SUPPORTED_MAP)
        paired = sup_mapped.notna() & sys_mapped.notna()
        if paired.any():
            agree = (sup_mapped[paired] == sys_mapped[paired]).to_numpy()
            result["legacy_system_agreement"] = {
                "n_labeled": int(paired.sum()),
                "n_agree": int(agree.sum()),
                "accuracy": round(float(agree.mean()), 6),
            }
    if eval_path and sup_mapped is not None:
        result["critic_agreement"] = _eval_agreement(frame, sup_mapped, eval_path)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description="Score human-filled claim_labels.csv")
    parser.add_argument("path", nargs="?", default="results/claim_labels.csv")
    parser.add_argument("--eval", dest="eval_path", default=None,
                        help="Optional path to llm_eval_full.json to compute critic agreement")
    args = parser.parse_args(argv)
    try:
        result = score_sheet(args.path, eval_path=args.eval_path)
    except ValueError as exc:
        raise SystemExit(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
