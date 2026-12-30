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
SEED = 17
N_CASES = 20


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
            out = llm_eval.run_case(c, ev, client)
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
    main()
