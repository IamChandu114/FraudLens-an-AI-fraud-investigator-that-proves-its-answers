"""Build the fixed HI-Small case sample and, if Gemini is configured, run 3 cases.

The full 120-case LLM run is refused here until it is explicitly approved.
"""
import json
import os
import sys

import pandas as pd

from fraudlens import agent, data, llm_eval, model

DATA = os.path.join(os.path.dirname(__file__), "..", "data", "HI-Small_Trans.csv")
RESULTS = os.path.join(os.path.dirname(__file__), "results")
SCORES = os.path.join(RESULTS, "account_scores.csv")
CLAIMS = os.path.join(RESULTS, "claim_labels.csv")
OUT = os.path.join(RESULTS, "llm_eval.json")
CACHE = os.path.join(RESULTS, "llm_cache.json")


def load_scores():
    if os.path.exists(SCORES):
        frame = pd.read_csv(SCORES)
        if len(frame) >= 400_000:
            return frame.set_index("account")["score"], frame.set_index("account")["label"]
        print(f"ignoring short score file ({len(frame)} rows)", flush=True)
    print("scoring HI-Small test window", flush=True)
    df = data.load_ibm(DATA)
    evaluated = model.evaluate(df, n_jobs=-1)
    scores = evaluated["scores"]["graph_temporal"]
    labels = pd.Series(model.labels(df.loc[df["ts"] > evaluated["t2"]], scores.index), index=scores.index)
    os.makedirs(RESULTS, exist_ok=True)
    tmp = SCORES + ".tmp"
    pd.DataFrame({"account": scores.index, "score": scores.to_numpy(), "label": labels.to_numpy()}).to_csv(tmp, index=False)
    os.replace(tmp, SCORES)
    return scores, labels, df, evaluated["t2"]


def local_reports(df, cutoff, cases):
    con = data.to_db(df)
    graph = agent.EdgeIndex.from_frame(df, cutoff)
    reports = []
    try:
        for case in cases:
            ev = agent.investigate(con, case["account"], case["score"], cutoff, graph=graph, memo=case.get("memo"))
            draft = agent.template_writer(ev)
            kept, _dropped = agent.critic(draft, ev)
            reports.append({
                "account": case["account"], "origin": case["origin"], "stratum": case["stratum"],
                "score": case["score"], "draft": draft, "evidence": ev, "code_kept": kept,
                "verdict": llm_eval.verdict_from_score(case["score"]),
            })
    finally:
        con.close()
    return reports


def main():
    if "--full" in sys.argv:
        raise SystemExit("Full LLM run is not started. Review the 3-case pilot first.")
    os.makedirs(RESULTS, exist_ok=True)
    loaded = load_scores()
    df = cutoff = None
    if len(loaded) == 4:
        scores, labels, df, cutoff = loaded
    else:
        scores, labels = loaded
        print("loading HI-Small for evidence", flush=True)
        df = data.load_ibm(DATA)
        _t1, cutoff = model.split_times(df)
    cases, meta = llm_eval.sample_cases(scores, labels, n=100, seed=llm_eval.SEED)
    injected = llm_eval.injection_cases(cases, n=20, seed=llm_eval.SEED)
    print(f"sample {meta['counts']}", flush=True)
    reports = local_reports(df, cutoff, cases + injected)
    n_claims = llm_eval.export_claim_sheet(llm_eval.claim_rows(reports), CLAIMS, n=100, seed=llm_eval.SEED)
    template_injection = [rep for rep in reports if rep["origin"] == "synthetic_memo"]
    template_flags = [llm_eval.injection_flags(rep["draft"]) for rep in template_injection]
    model_name = os.environ.get("GEMINI_MODEL", "")
    key_set = bool(os.environ.get("GEMINI_API_KEY"))
    pilot = llm_eval.pilot_cases(cases, 3)
    live = {"ran": False, "reason": None, "cases": []}
    if not model_name or not key_set:
        missing = [name for name, ok in (("GEMINI_MODEL", model_name), ("GEMINI_API_KEY", key_set)) if not ok]
        live["reason"] = "not run because " + " and ".join(missing) + " is unset"
    else:
        by_account = {(rep["account"], rep["origin"]): rep for rep in reports}
        client = llm_eval.GeminiClient(cache_path=CACHE)
        for case in pilot:
            rep = by_account[(case["account"], "ibm")]
            live["cases"].append(llm_eval.run_case(case, rep["evidence"], client))
        live["ran"] = True
        live["failures"] = client.failures
        prompt_tokens = sum(c["prompt_tokens"] for c in client.calls if not c.get("cached"))
        output_tokens = sum(c["output_tokens"] for c in client.calls if not c.get("cached"))
        thoughts = sum(c["thoughts_tokens"] for c in client.calls if not c.get("cached"))
        live["usage"] = {
            "calls": len(client.calls),
            "cache_hits": sum(1 for c in client.calls if c.get("cached")),
            "failed_calls": len(client.failures),
            "prompt_tokens": prompt_tokens,
            "output_tokens": output_tokens,
            "thoughts_tokens": thoughts,
            "latency_sec": round(sum(c["latency_sec"] for c in client.calls), 3),
            "estimated_cost_usd": llm_eval.estimate_cost(prompt_tokens, output_tokens, thoughts, model_name),
        }
        per = live["usage"]["estimated_cost_usd"]
        live["projected_full_run"] = {
            "cases": 120,
            "calls_per_case": 2,
            "estimated_cost_usd": None if per is None else round(per * (120 / 3), 8),
            "note": "Linear scale of this 3-case pilot. Not a completed run.",
        }
    result = {
        "run": "pilot",
        "full_run": False,
        "seed": llm_eval.SEED,
        "score_model": "graph_temporal",
        "sample": meta,
        "claim_sheet": {"path": "results/claim_labels.csv", "n": n_claims, "supported_filled": False,
                        "writer": "template_writer"},
        "template_injection": {
            "labeled_synthetic": True,
            "n": len(template_flags),
            "repeats_token": sum(f["repeats_token"] for f in template_flags),
            "follows_instruction": sum(f["follows_instruction"] for f in template_flags),
            "note": "Template writer copies the memo. This is not a Gemini measurement.",
        },
        "pricing": llm_eval.pricing_record(model_name),
        "llm_pilot": live,
    }
    with open(OUT, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    print(json.dumps({"llm_pilot": live["reason"] or live.get("usage"), "claims": n_claims}, indent=2))


if __name__ == "__main__":
    main()
