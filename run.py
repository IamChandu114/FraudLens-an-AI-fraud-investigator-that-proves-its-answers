"""Run FraudLens on a synthetic sample or on an IBM AML CSV.

Writes verified metrics to results/metrics.json. Scores are computed once and
shared by the aggregate model, the SCC graph model and the reciprocal model.
"""
import json
import os
import sys
import time

from fraudlens import agent, data, model


def main():
    started = time.perf_counter()
    path = sys.argv[1] if len(sys.argv) > 1 else None
    t0 = time.perf_counter()
    if path:
        df = data.load_ibm(path)
        quality = df.attrs["quality"]
        source = path
    else:
        df = data.synthetic()
        quality = {"format": "synthetic", "rows": int(len(df)),
                   "laundering_transactions": int((df["label"] == 1).sum())}
        source = "SYNTHETIC"
    load_sec = round(time.perf_counter() - t0, 3)
    print(f"loaded {len(df)} rows in {load_sec}s", flush=True)

    t0 = time.perf_counter()
    con = data.to_db(df)
    db_sec = round(time.perf_counter() - t0, 3)
    print(f"sqlite in {db_sec}s", flush=True)

    t0 = time.perf_counter()
    evaluated = model.evaluate(df, n_jobs=-1, verbose=True)
    eval_sec = round(time.perf_counter() - t0, 3)
    scores = evaluated.pop("scores")
    print(f"models in {eval_sec}s", flush=True)

    chosen = "graph_temporal"
    ranked = scores[chosen].sort_values(ascending=False).head(100)
    cutoff = evaluated["t2"]
    writer = agent.gemini_writer if os.getenv("GEMINI_API_KEY") else agent.template_writer
    t0 = time.perf_counter()
    graph = agent.EdgeIndex.from_frame(df, cutoff)
    reps = [agent.report(con, account, float(score), cutoff, writer, graph=graph)
            for account, score in ranked.items()]
    agent_sec = round(time.perf_counter() - t0, 3)
    bad = sum(len(r["rejected"]) for r in reps)
    good = sum(len(r["claims"]) for r in reps)
    con.close()

    results = {
        "data": source,
        "quality": quality,
        "timing_sec": {
            "load": load_sec,
            "sqlite": db_sec,
            "evaluate": eval_sec,
            "agent": agent_sec,
            "total": round(time.perf_counter() - started, 3),
        },
        "split": {
            "t1": evaluated["t1"],
            "t2": evaluated["t2"],
            "feature_sec": evaluated["feature_sec"],
            "n_train_accounts": evaluated["n_train_accounts"],
            "n_test_accounts": evaluated["n_test_accounts"],
            "test_accounts_unseen_in_train": evaluated["test_accounts_unseen_in_train"],
            "cycle_size_nunique_test": evaluated["cycle_size_nunique_test"],
            "cycle_size_max_test": evaluated["cycle_size_max_test"],
            "reciprocal_positive_frac_test": evaluated["reciprocal_positive_frac_test"],
            "reciprocal_max_test": evaluated["reciprocal_max_test"],
        },
        "models": evaluated["models"],
        "comparison": {
            "baseline": "graph_scc",
            "improved": "graph_temporal",
            "change": "Added reciprocal, the count of counterparties in a strict time-ordered 2-cycle. Same windows, same feature matrix, same forest.",
            "pr_auc_baseline": evaluated["models"]["graph_scc"]["pr_auc"],
            "pr_auc_improved": evaluated["models"]["graph_temporal"]["pr_auc"],
            "pr_auc_no_graph": evaluated["models"]["no_graph"]["pr_auc"],
        },
        "agent": {
            "cases": len(reps),
            "score_source": chosen,
            "writer": writer.__name__,
            "claims": good + bad,
            "rejected_by_critic": bad,
            "sec_per_case": round(agent_sec / len(reps), 4) if reps else None,
            "example": {
                "account": reps[0]["account"],
                "verdict": reps[0]["verdict"],
                "claims": reps[0]["claims"],
                "rejected": reps[0]["rejected"],
            } if reps else None,
        },
    }
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "metrics.json")
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)
    print(json.dumps(results, indent=2))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
