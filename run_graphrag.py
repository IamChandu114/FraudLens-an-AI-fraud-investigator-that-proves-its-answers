"""Stage 4 runner: compare with and without GraphRAG on 20 new held-out cases."""
import json
import os
import time

import numpy as np
import pandas as pd

from fraudlens import agent, data, graphrag, llm_eval, model
from run_critic_stress import SeqClient

DATA = os.path.join(os.path.dirname(__file__), "..", "data", "HI-Small_Trans.csv")
RESULTS = os.path.join(os.path.dirname(__file__), "results")
SCORES = os.path.join(RESULTS, "account_scores.csv")
OUT_PATH = os.path.join(RESULTS, "phase4_graphrag.json")
FOLLOWUP_LOCK_PATH = os.path.join(RESULTS, "phase4_followup_lock.json")
FOLLOWUP_OUT_PATH = os.path.join(RESULTS, "phase4_graphrag_followup.json")
QUALITY_LOCK_PATH = os.path.join(RESULTS, "phase4_graphrag_quality_lock.json")
QUALITY_OUT_PATH = os.path.join(RESULTS, "phase4_graphrag_quality.json")
SEED = 17
N_CASES = 20
COST_CAP_USD = 0.45
QUALITY_COST_CAP_USD = 0.08


def run_case_with_diagnostics(case, ev, client):
    """Run one account and retain API, parsing, code, and model-output diagnostics."""
    failures_before = len(client.failures)
    try:
        result = llm_eval.run_case(case, ev, client)
    except Exception as exc:
        result = {
            "account": case["account"],
            "writer_failed": False,
            "critic_failed": False,
            "claims": {"code": [], "code_llm": []},
            "ablation": {"code": {"claims_rejected": 0}, "code_llm": {"claims_rejected": 0}},
            "llm_judgments": {"rejected_count": None},
            "code_exception": {"type": type(exc).__name__, "message": str(exc)},
        }
    call_failures = client.failures[failures_before:]
    result["diagnostics"] = {
        "api_errors": [x for x in call_failures if x.get("purpose") in ("writer", "critic")],
        "parse_errors": [x for x in call_failures if x.get("purpose") == "critic_parse"],
        "code_errors": [result["code_exception"]] if result.get("code_exception") else [],
        "model_errors": {
            "code_rejected_claims": result.get("ablation", {}).get("code", {}).get("claims_rejected", 0),
            "llm_judged_rejected_claims": (result.get("llm_judgments") or {}).get("rejected_count"),
        },
    }
    return result


def create_followup_lock():
    """Freeze 20 cases outside the baseline and original GraphRAG samples."""
    frame = pd.read_csv(SCORES)
    scores = frame.set_index("account")["score"]
    labels = frame.set_index("account")["label"]
    baseline, _ = llm_eval.sample_cases(scores, labels, n=100, seed=7)
    old = json.load(open(OUT_PATH, encoding="utf-8"))
    used = {c["account"] for c in baseline}
    used.update(c["account"] for c in old["cases"]["with_graphrag"])
    avail = scores.index[~scores.index.isin(used)]
    cases, meta = llm_eval.sample_cases(scores.loc[avail], labels.loc[avail], n=N_CASES, seed=31)
    lock = {
        "stage": 4,
        "name": "graphrag_followup_lock",
        "seed": 31,
        "excluded_baseline_n": len(baseline),
        "excluded_original_graphrag_n": len(old["cases"]["with_graphrag"]),
        "sampling": meta,
        "cases": [{k: c[k] for k in ("account", "score", "stratum", "origin")} for c in cases],
        "success_measure": old["success_measure"],
        "max_additional_spend_usd": COST_CAP_USD,
    }
    with open(FOLLOWUP_LOCK_PATH, "x", encoding="utf-8") as fh:
        json.dump(lock, fh, indent=2)
    return lock


def run_followup():
    if not os.path.exists(FOLLOWUP_LOCK_PATH):
        raise FileNotFoundError("Create the follow-up case lock before making model calls")
    lock = json.load(open(FOLLOWUP_LOCK_PATH, encoding="utf-8"))
    if os.path.exists(FOLLOWUP_OUT_PATH):
        raise FileExistsError("Follow-up result already exists; refusing a second paid run")
    cases = lock["cases"]
    df = data.load_ibm(DATA)
    _t1, cutoff = model.split_times(df)
    df_cut = df.loc[df["ts"].to_numpy() <= cutoff]
    graph = agent.EdgeIndex.from_frame(df, cutoff)
    wanted = {c["account"] for c in cases}
    h1_df = df_cut.loc[df_cut["src"].isin(wanted) | df_cut["dst"].isin(wanted)]
    h1_nodes = set(h1_df["src"].astype(str)) | set(h1_df["dst"].astype(str)) | wanted
    df_sub = df_cut.loc[df_cut["src"].isin(h1_nodes) | df_cut["dst"].isin(h1_nodes)].copy()

    client = SeqClient(cost_cap_usd=COST_CAP_USD)
    results = {"without_graphrag": [], "with_graphrag": []}
    for arm_name, flag in (("without_graphrag", False), ("with_graphrag", True)):
        for case in cases:
            ev = graphrag.build_evidence(df_sub, graph, case["account"], case["score"], cutoff, with_graphrag=flag)
            results[arm_name].append(run_case_with_diagnostics(case, ev, client))
    summary = {
        arm: {
            "n_cases": len(rows),
            "code_kept_claims": sum(x["ablation"]["code"]["n_claims"] for x in rows),
            "writer_failures": sum(bool(x["writer_failed"]) for x in rows),
            "critic_failures": sum(bool(x["critic_failed"]) for x in rows),
            "api_errors": sum(len(x["diagnostics"]["api_errors"]) for x in rows),
            "parse_errors": sum(len(x["diagnostics"]["parse_errors"]) for x in rows),
            "code_errors": sum(len(x["diagnostics"]["code_errors"]) for x in rows),
            "model_code_rejections": sum(x["diagnostics"]["model_errors"]["code_rejected_claims"] for x in rows),
            "llm_judged_rejections": sum((x["diagnostics"]["model_errors"]["llm_judged_rejected_claims"] or 0) for x in rows),
        }
        for arm, rows in results.items()
    }
    out = {
        "stage": 4,
        "name": "graphrag_followup",
        "lock": os.path.basename(FOLLOWUP_LOCK_PATH),
        "cost_usd": client.spent(),
        "usage": {"api_attempt_errors": len(client.failures), "failures": client.failures},
        "summary": summary,
        "cases": results,
    }
    with open(FOLLOWUP_OUT_PATH, "x", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    return out


QUALITY_MEASURE = {
    "primary": "macro-average per-account LLM support rate = supported / (supported + rejected)",
    "secondary": "macro-average per-account code-critic acceptance = code-kept / drafted",
    "coverage": "macro-average per-account LLM judgment coverage = (supported + rejected) / drafted",
    "pass_rule": "GraphRAG must be >= baseline on all three rates; any undefined arm metric means inconclusive",
    "quantity_rule": "No claim-count or evidence-item-count bonus; rates are normalized per account.",
}


def create_quality_lock():
    frame = pd.read_csv(SCORES)
    scores = frame.set_index("account")["score"]
    labels = frame.set_index("account")["label"]
    baseline, _ = llm_eval.sample_cases(scores, labels, n=100, seed=7)
    old_accounts = set()
    for path in (OUT_PATH, FOLLOWUP_OUT_PATH):
        result = json.load(open(path, encoding="utf-8"))
        old_accounts.update(c["account"] for c in result["cases"]["with_graphrag"])
    used = {c["account"] for c in baseline} | old_accounts
    available = scores.index[~scores.index.isin(used)]
    cases, sampling = llm_eval.sample_cases(scores.loc[available], labels.loc[available], n=N_CASES, seed=47)
    lock = {
        "stage": 4,
        "name": "graphrag_quality_followup_lock",
        "seed": 47,
        "excluded_baseline_n": len(baseline),
        "excluded_prior_graphrag_accounts_n": len(old_accounts),
        "sampling": sampling,
        "cases": [{k: c[k] for k in ("account", "score", "stratum", "origin")} for c in cases],
        "quality_measure": QUALITY_MEASURE,
        "max_additional_spend_usd": QUALITY_COST_CAP_USD,
    }
    with open(QUALITY_LOCK_PATH, "x", encoding="utf-8") as fh:
        json.dump(lock, fh, indent=2)
    return lock


def quality_metrics(records):
    support_rates, code_rates, coverage_rates = [], [], []
    judged_supported = judged_rejected = judged_missing = draft_claims = code_kept = code_rejected = 0
    for row in records:
        draft = row["ablation"]["none"]["n_claims"]
        kept = row["ablation"]["code"]["n_claims"]
        rejected = row["ablation"]["code"]["claims_rejected"]
        judgments = row.get("llm_judgments") or {}
        supported = judgments.get("supported_count") or 0
        judged_no = judgments.get("rejected_count") or 0
        missing = judgments.get("missing_count") or 0
        judged = supported + judged_no
        if judged:
            support_rates.append(supported / judged)
        if draft:
            code_rates.append(kept / draft)
            coverage_rates.append(judged / draft)
        judged_supported += supported
        judged_rejected += judged_no
        judged_missing += missing
        draft_claims += draft
        code_kept += kept
        code_rejected += rejected

    mean = lambda values: round(sum(values) / len(values), 6) if values else None
    return {
        "n_cases": len(records),
        "llm_supported": judged_supported,
        "llm_rejected": judged_rejected,
        "llm_missing": judged_missing,
        "llm_judged_cases": len(support_rates),
        "drafted_claims": draft_claims,
        "code_kept_claims": code_kept,
        "code_rejected_claims": code_rejected,
        "macro_llm_support_rate": mean(support_rates),
        "macro_code_acceptance_rate": mean(code_rates),
        "macro_llm_judgment_coverage": mean(coverage_rates),
    }


def quality_decision(summary):
    base, rag = summary["without_graphrag"], summary["with_graphrag"]
    keys = ("macro_llm_support_rate", "macro_code_acceptance_rate", "macro_llm_judgment_coverage")
    if any(base[k] is None or rag[k] is None for k in keys):
        return "inconclusive"
    return "meets_quality_measure" if all(rag[k] >= base[k] for k in keys) else "does_not_meet_quality_measure"


def run_quality_followup():
    if not os.path.exists(QUALITY_LOCK_PATH):
        raise FileNotFoundError("Create the quality lock before making model calls")
    if os.path.exists(QUALITY_OUT_PATH):
        raise FileExistsError("Quality result already exists; refusing a second paid run")
    lock = json.load(open(QUALITY_LOCK_PATH, encoding="utf-8"))
    cases = lock["cases"]
    df = data.load_ibm(DATA)
    _t1, cutoff = model.split_times(df)
    df_cut = df.loc[df["ts"].to_numpy() <= cutoff]
    graph = agent.EdgeIndex.from_frame(df, cutoff)
    wanted = {c["account"] for c in cases}
    h1_df = df_cut.loc[df_cut["src"].isin(wanted) | df_cut["dst"].isin(wanted)]
    h1_nodes = set(h1_df["src"].astype(str)) | set(h1_df["dst"].astype(str)) | wanted
    df_sub = df_cut.loc[df_cut["src"].isin(h1_nodes) | df_cut["dst"].isin(h1_nodes)].copy()
    client = SeqClient(cost_cap_usd=QUALITY_COST_CAP_USD)
    outputs = {"without_graphrag": [], "with_graphrag": []}
    for arm, enabled in (("without_graphrag", False), ("with_graphrag", True)):
        for case in cases:
            ev = graphrag.build_evidence(df_sub, graph, case["account"], case["score"], cutoff, with_graphrag=enabled)
            outputs[arm].append(run_case_with_diagnostics(case, ev, client))
    summary = {arm: quality_metrics(rows) for arm, rows in outputs.items()}
    out = {
        "stage": 4,
        "name": "graphrag_quality_followup",
        "lock": os.path.basename(QUALITY_LOCK_PATH),
        "quality_measure": QUALITY_MEASURE,
        "decision": quality_decision(summary),
        "cost_usd": client.spent(),
        "summary": summary,
        "usage": {"api_attempt_errors": len(client.failures), "failures": client.failures},
        "cases": outputs,
    }
    with open(QUALITY_OUT_PATH, "x", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    return out


def main():
    t0 = time.perf_counter()
    frame = pd.read_csv(SCORES)
    scores = frame.set_index("account")["score"]
    labels = frame.set_index("account")["label"]

    # Exclude the 100 baseline cases (seed=7) so these 20 cases are new
    base_100, _ = llm_eval.sample_cases(scores, labels, n=100, seed=7)
    used = {c["account"] for c in base_100}
    avail = scores.index[~scores.index.isin(used)]
    new_cases, _ = llm_eval.sample_cases(scores.loc[avail], labels.loc[avail], n=N_CASES, seed=SEED)

    df = data.load_ibm(DATA)
    _t1, cutoff = model.split_times(df)
    df_cut = df.loc[df["ts"].to_numpy() <= cutoff]
    graph = agent.EdgeIndex.from_frame(df, cutoff)

    # Pre-filter to 2-hop neighborhood of our 20 accounts for fast lookup
    wanted = {c["account"] for c in new_cases}
    h1_df = df_cut.loc[df_cut["src"].isin(wanted) | df_cut["dst"].isin(wanted)]
    h1_nodes = set(h1_df["src"].astype(str)) | set(h1_df["dst"].astype(str)) | wanted
    df_sub = df_cut.loc[df_cut["src"].isin(h1_nodes) | df_cut["dst"].isin(h1_nodes)].copy()

    client = SeqClient(cost_cap_usd=0.40)
    results = {"without_graphrag": [], "with_graphrag": []}
    for arm_name, flag in (("without_graphrag", False), ("with_graphrag", True)):
        for c in new_cases:
            ev = graphrag.build_evidence(df_sub, graph, c["account"], c["score"], cutoff, with_graphrag=flag)
            out = run_case_with_diagnostics(c, ev, client)
            results[arm_name].append(out)

    def _agg(recs):
        n = len(recs)
        kept = sum(r["ablation"]["code"]["n_claims"] for r in recs)
        rej_code = sum(r["ablation"]["code"]["claims_rejected"] for r in recs)
        llm_sup = sum(r["llm_judgments"]["supported_count"] or 0 for r in recs)
        llm_rej = sum(r["llm_judgments"]["rejected_count"] or 0 for r in recs)
        llm_miss = sum(r["llm_judgments"]["missing_count"] or 0 for r in recs)
        return {
            "n_cases": n,
            "code_kept_claims": kept,
            "avg_claims_per_case": round(kept / n, 3) if n else 0.0,
            "code_rejected": rej_code,
            "llm_judged_supported": llm_sup,
            "llm_judged_rejected": llm_rej,
            "llm_judged_missing": llm_miss,
        }

    summary = {arm: _agg(recs) for arm, recs in results.items()}
    out = {
        "stage": 4,
        "name": "graphrag_comparison",
        "seed": SEED,
        "n_cases": N_CASES,
        "success_measure": ">= 10% more grounded claims/case without higher code rejection or >5% LLM-judged unsupported rate",
        "wall_sec": round(time.perf_counter() - t0, 2),
        "cost_usd": client.spent(),
        "summary": summary,
        "cases": results,
    }
    with open(OUT_PATH, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print("GRAPHRAG_SUMMARY:", json.dumps({"cost_usd": out["cost_usd"], "summary": summary}, indent=2), flush=True)


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["--lock-followup"]:
        print(json.dumps(create_followup_lock(), indent=2))
    elif sys.argv[1:] == ["--followup"]:
        print(json.dumps(run_followup()["summary"], indent=2))
    elif sys.argv[1:] == ["--lock-quality"]:
        print(json.dumps(create_quality_lock(), indent=2))
    elif sys.argv[1:] == ["--quality"]:
        print(json.dumps(run_quality_followup()["summary"], indent=2))
    else:
        main()
