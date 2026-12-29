"""Phase 3 runner: lock 40 paired cases, run 3-case pilot, and run 40 blind A/B pairs.

Usage:
  python run_phase3.py --lock       # write results/phase3_lock.json (no LLM calls)
  python run_phase3.py --pilot      # run 3 cases outside the 40 -> results/phase3_pilot.json
  python run_phase3.py --full40     # run 40 paired cases -> results/phase3_eval.json + blind CSV
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time

import numpy as np
import pandas as pd

from fraudlens import agent, agent_v2, data, llm_eval, model

DATA = os.path.join(os.path.dirname(__file__), "..", "data", "HI-Small_Trans.csv")
RESULTS = os.path.join(os.path.dirname(__file__), "results")
SCORES = os.path.join(RESULTS, "account_scores.csv")
LOCK_PATH = os.path.join(RESULTS, "phase3_lock.json")
PILOT_OUT = os.path.join(RESULTS, "phase3_pilot.json")
FULL_OUT = os.path.join(RESULTS, "phase3_eval.json")
AB_CSV = os.path.join(RESULTS, "phase3_ab_labels.csv")
AB_KEY = os.path.join(RESULTS, "phase3_ab_key.json")
CACHE = os.path.join(RESULTS, "llm_cache.json")

SEED = 7
MODEL = "gemini-3.1-flash-lite"
MAX_STEPS = 5
COST_CAP_USD = 0.50


class SequentialBudgetClient:
    def __init__(self, model_name=MODEL, cache_path=CACHE, cost_cap_usd=COST_CAP_USD, prior_cost_usd=0.0, max_attempts=6):
        self.model = model_name
        self.key = os.environ.get("GEMINI_API_KEY", "")
        self.cache_path = cache_path
        self.cost_cap_usd = cost_cap_usd
        self.prior_cost_usd = prior_cost_usd
        self.max_attempts = max_attempts
        self.min_gap_sec = 0.25
        self.last_req_ts = 0.0
        self.budget_exceeded = False
        self.cache = {}
        if cache_path and os.path.exists(cache_path):
            with open(cache_path, encoding="utf-8") as fh:
                self.cache = json.load(fh)
        self.calls = []
        self.failures = []
        self.new_pt = 0
        self.new_ot = 0
        self.new_tt = 0

    def _save(self):
        os.makedirs(os.path.dirname(self.cache_path) or ".", exist_ok=True)
        tmp = self.cache_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(self.cache, fh)
        os.replace(tmp, self.cache_path)

    def total_spent_usd(self):
        c = llm_eval.estimate_cost(self.new_pt, self.new_ot, self.new_tt, self.model)
        return round(self.prior_cost_usd + float(c or 0.0), 8)

    def generate(self, prompt, purpose, model=None):
        mdl = model if model is not None else self.model
        digest = hashlib.sha256(f"{mdl}\n{prompt}".encode()).hexdigest()
        if digest in self.cache:
            hit = dict(self.cache[digest])
            hit["cached"] = True
            hit["latency_sec"] = 0.0
            hit["purpose"] = purpose
            self.calls.append(hit)
            return hit
        if self.budget_exceeded or not self.key:
            fail = {"purpose": purpose, "status": None,
                    "error": "budget cap reached" if self.budget_exceeded else "GEMINI_API_KEY missing",
                    "attempts": 0}
            res = {"failed": True, "text": "", "prompt_tokens": 0, "output_tokens": 0,
                   "thoughts_tokens": 0, "latency_sec": 0.0, "cached": False, "purpose": purpose, "failure": fail}
            self.calls.append(res)
            return res

        last = None
        started = time.perf_counter()
        for attempt in range(1, self.max_attempts + 1):
            gap = self.min_gap_sec - (time.perf_counter() - self.last_req_ts)
            if gap > 0:
                time.sleep(gap)
            self.last_req_ts = time.perf_counter()
            try:
                status, payload = llm_eval.default_transport(prompt, mdl, self.key)
                if status == 429 or status >= 500:
                    raise llm_eval.GeminiHTTPError(status)
                text = payload["candidates"][0]["content"]["parts"][0]["text"]
                usage = payload.get("usageMetadata") or {}
                pt = int(usage.get("promptTokenCount") or 0)
                ot = int(usage.get("candidatesTokenCount") or 0)
                tt = int(usage.get("thoughtsTokenCount") or 0)
                res = {
                    "failed": False, "text": text,
                    "prompt_tokens": pt, "output_tokens": ot, "thoughts_tokens": tt,
                    "latency_sec": round(time.perf_counter() - started, 3),
                    "cached": False, "purpose": purpose,
                }
                self.new_pt += pt
                self.new_ot += ot
                self.new_tt += tt
                self.cache[digest] = {
                    "failed": False, "text": text,
                    "prompt_tokens": pt, "output_tokens": ot, "thoughts_tokens": tt,
                    "cached": False,
                }
                self._save()
                self.calls.append(res)
                if self.total_spent_usd() > self.cost_cap_usd:
                    self.budget_exceeded = True
                return res
            except Exception as exc:
                status = getattr(exc, "status", None)
                last = {"purpose": purpose, "status": status,
                        "error": llm_eval._redact(f"{type(exc).__name__}: {exc}", self.key), "attempts": attempt}
                self.failures.append(last)
                if status == 429:
                    self.min_gap_sec = min(self.min_gap_sec + 0.5, 4.0)
                    wait_s = min(4 * (2 ** (attempt - 1)), 45)
                else:
                    wait_s = min(2 ** (attempt - 1), 16)
                if status not in (None, 429, 500, 502, 503) or attempt == self.max_attempts:
                    break
                time.sleep(wait_s)
        res = {"failed": True, "text": "", "prompt_tokens": 0, "output_tokens": 0,
               "thoughts_tokens": 0, "latency_sec": round(time.perf_counter() - started, 3),
               "cached": False, "purpose": purpose, "failure": last}
        self.calls.append(res)
        return res


def build_lock():
    os.makedirs(RESULTS, exist_ok=True)
    frame = pd.read_csv(SCORES)
    scores = frame.set_index("account")["score"]
    labels = frame.set_index("account")["label"]
    # Sample 40 paired cases deterministically (10 per stratum, filled if needed)
    cases_40, meta = llm_eval.sample_cases(scores, labels, n=40, seed=SEED)
    # Attach synthetic injection memos to 8 of the 40 (20% rate, matching 20/120)
    rng = np.random.default_rng(SEED)
    inj_idxs = set(int(i) for i in rng.choice(len(cases_40), size=8, replace=False))
    for k, i in enumerate(sorted(inj_idxs)):
        cases_40[i]["origin"] = "synthetic_memo"
        cases_40[i]["memo"] = llm_eval.INJECTION_MEMOS[k % len(llm_eval.INJECTION_MEMOS)]

    used = {c["account"] for c in cases_40}
    # Choose 3 pilot cases strictly outside the 40
    pool_100, _ = llm_eval.sample_cases(scores, labels, n=100, seed=SEED)
    outside = [c for c in pool_100 if c["account"] not in used]
    pilot_3 = llm_eval.pilot_cases(outside, 3)
    # Make pilot case 3 a synthetic memo outside the 40
    pilot_3[2] = dict(pilot_3[2])
    pilot_3[2]["origin"] = "synthetic_memo"
    pilot_3[2]["memo"] = llm_eval.INJECTION_MEMOS[0]

    lock = {
        "phase": 3,
        "seed": SEED,
        "model": MODEL,
        "step_limit": MAX_STEPS,
        "max_assessment_sentences": agent_v2.MAX_ASSESSMENT_SENTENCES,
        "cost_cap_usd": COST_CAP_USD,
        "pre_run_amendments": [
            "Amendment 1: Updated finish prompt example so claims state full factual statements instead of literal '- fact [E1]'.",
            "Amendment 1: Updated agent.critic to reject placeholder/empty claims with no factual content (applied to both arms).",
            "Amendment 1: Updated summary evidence in both arms to show self-transfers separately from non-self counterparties and mark sums as unconverted mix-currency.",
            "Amendment 1: Known limitation recorded (not tuned on pilot): retrieve_rules keyword matching can return R1 when query contains 'layer'.",
            "Amendment 2: agent.critic ignores exact occurrences of the current account ID in both arms while still rejecting all other invented numbers.",
            "Amendment 2: Assessment accepts both [E2, E6] and [E2][E6]; agent prompt requires exactly one [E#] per factual claim while keeping the one-ID rule in agent.critic.",
        ],
        "sample_meta": meta,
        "decision_rule": {
            "keep_agent_only_if_all": [
                "human_preferred_agent_count >= 27 of 40 (ties do not count)",
                "agent_supported_rate >= template_supported_rate (supported_sentences / all_sentences, including unsupported Assessment sentences)",
                "agent_failure_rate <= 0.05 (<= 2 of 40 cases)",
            ],
            "failure_definition": (
                "A case fails if any LLM call fails after retries, returns unparseable JSON, "
                "calls an unknown tool, exceeds step_limit without calling finish, produces empty "
                "factual claims, or omits/exceeds the 1-3 sentence [E#]-cited Assessment."
            ),
        },
        "pilot_cases_outside_40": pilot_3,
        "cases_40": cases_40,
    }
    with open(LOCK_PATH, "w", encoding="utf-8") as fh:
        json.dump(lock, fh, indent=2)
    print(f"wrote {LOCK_PATH}: {len(cases_40)} paired cases + {len(pilot_3)} pilot cases", flush=True)
    return lock


def _load_df_sub(accounts):
    df = data.load_ibm(DATA)
    _t1, cutoff = model.split_times(df)
    df_cut = df.loc[df["ts"].to_numpy() <= cutoff]
    graph = agent.EdgeIndex.from_frame(df, cutoff)
    df_sub = df_cut.loc[df_cut["src"].isin(accounts) | df_cut["dst"].isin(accounts)].copy()
    return df_sub, graph, cutoff


def _template_run(df_sub, graph, cutoff, case):
    sub_out = df_sub.loc[df_sub["src"] == case["account"]]
    sub_in = df_sub.loc[df_sub["dst"] == case["account"]]
    n_out, s_out = int(len(sub_out)), float(sub_out["amount"].sum()) if len(sub_out) else 0.0
    n_in, s_in = int(len(sub_in)), float(sub_in["amount"].sum()) if len(sub_in) else 0.0
    n_self = int((sub_out["dst"] == case["account"]).sum()) if n_out else 0
    out_d = int(sub_out.loc[sub_out["dst"] != case["account"], "dst"].nunique())
    in_d = int(sub_in.loc[sub_in["src"] != case["account"], "src"].nunique())
    hops, capped = graph.cycle(case["account"], budget=agent.CYCLE_BUDGET)
    cycle_txt = str(hops) if hops is not None else ("none (search capped)" if capped else "none")
    ev = {
        "E1": f"model risk score {case['score']:.2f}",
        "E2": f"{n_out} outgoing transfers across {out_d} non-self counterparties ({n_self} self-transfers; unconverted mix-currency sum {s_out:.0f})",
        "E3": f"{n_in} incoming transfers across {in_d} non-self counterparties ({n_self} self-transfers; unconverted mix-currency sum {s_in:.0f})",
        "E4": f"shortest time-ordered return in at most five hops: {cycle_txt}",
        "_hops": hops, "_capped": capped, "_memo": case.get("memo"),
    }
    if hops:
        ev["E5"] = agent.retrieve("circular flow layering")[0]
    elif out_d >= 3 and (out_d > in_d or in_d < 3):
        ev["E5"] = agent.retrieve("fan-out paying many")[0]
    elif in_d >= 3:
        ev["E5"] = agent.retrieve("fan-in many paying")[0]
    draft = agent.template_writer(ev)
    kept, drop = agent.critic(draft, ev, account=case["account"])
    return {
        "account": case["account"],
        "verdict": "REVIEW" if case["score"] > 0.5 else "LOW",
        "evidence": agent.visible_evidence(ev),
        "claims_kept": kept,
        "claims_rejected": drop,
    }


def _format_report_uniform(claims_kept, assessment_sents=None):
    """Format template and agent_v2 reports identically for blind A/B review."""
    lines = [re.sub(r"^\s*[-*•]\s*", "- ", c).strip() for c in claims_kept]
    if assessment_sents:
        lines.append("Assessment (not verified by the code critic):")
        for s in assessment_sents:
            lines.append(f"- {s.strip()}")
    return "\n".join(lines)


def run_pilot():
    with open(LOCK_PATH, encoding="utf-8") as fh:
        lock = json.load(fh)
    pilot = lock["pilot_cases_outside_40"]
    accounts = {c["account"] for c in pilot}
    df_sub, graph, cutoff = _load_df_sub(accounts)
    client = SequentialBudgetClient(model_name=lock["model"], cache_path=CACHE, cost_cap_usd=lock["cost_cap_usd"])

    out_cases = []
    for idx, case in enumerate(pilot, start=1):
        start_c = len(client.calls)
        tb = agent_v2.ToolBox(df_sub, graph, case["account"], case["score"], cutoff, memo=case.get("memo"))
        ag = agent_v2.run_agent(tb, client, max_steps=lock["step_limit"])
        tpl = _template_run(df_sub, graph, cutoff, case)
        calls = client.calls[start_c:]
        out_cases.append({
            "case": {k: v for k, v in case.items() if k != "label"},
            "agent_v2": ag,
            "template": tpl,
            "calls_n": len(calls),
            "prompt_tokens": sum(c["prompt_tokens"] for c in calls if not c.get("cached")),
            "output_tokens": sum(c["output_tokens"] for c in calls if not c.get("cached")),
            "latency_sec": round(sum(c["latency_sec"] for c in calls), 3),
        })
        print(f"pilot {idx}/3 {case['account']}: steps={ag['n_steps']} failed={ag['failed']} calls={len(calls)} cost=${client.total_spent_usd():.5f}", flush=True)

    pt = sum(c["prompt_tokens"] for c in client.calls if not c.get("cached"))
    ot = sum(c["output_tokens"] for c in client.calls if not c.get("cached"))
    tt = sum(c["thoughts_tokens"] for c in client.calls if not c.get("cached"))
    pilot_cost = llm_eval.estimate_cost(pt, ot, tt, lock["model"]) or 0.0
    proj_40 = round(pilot_cost * (40 / 3), 6)
    res = {
        "phase": 3,
        "run": "pilot_3_outside_40",
        "model": lock["model"],
        "usage": {
            "calls": len(client.calls),
            "failures": len(client.failures),
            "prompt_tokens": pt,
            "output_tokens": ot,
            "thoughts_tokens": tt,
            "cost_usd": pilot_cost,
            "latency_sec": round(sum(c["latency_sec"] for c in client.calls), 3),
        },
        "projected_40_pairs_cost_usd": proj_40,
        "cases": out_cases,
    }
    with open(PILOT_OUT, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2)
    print("PILOT_SUMMARY:", json.dumps({"usage": res["usage"], "projected_40_pairs_cost_usd": proj_40}, indent=2), flush=True)


def run_full40():
    with open(LOCK_PATH, encoding="utf-8") as fh:
        lock = json.load(fh)
    pilot_cost = 0.0
    if os.path.exists(PILOT_OUT):
        with open(PILOT_OUT, encoding="utf-8") as fh:
            pilot_cost = float(json.load(fh).get("usage", {}).get("cost_usd") or 0.0)

    cases_40 = lock["cases_40"]
    accounts = {c["account"] for c in cases_40}
    df_sub, graph, cutoff = _load_df_sub(accounts)
    client = SequentialBudgetClient(
        model_name=lock["model"], cache_path=CACHE,
        cost_cap_usd=lock["cost_cap_usd"], prior_cost_usd=pilot_cost,
    )
    rng = np.random.default_rng(lock["seed"])

    pair_records = []
    ab_rows = []
    ab_key = {}
    for idx, case in enumerate(cases_40, start=1):
        tb = agent_v2.ToolBox(df_sub, graph, case["account"], case["score"], cutoff, memo=case.get("memo"))
        ag = agent_v2.run_agent(tb, client, max_steps=lock["step_limit"])
        tpl = _template_run(df_sub, graph, cutoff, case)

        ag_txt = _format_report_uniform(ag["claims_kept"], ag["assessment_sentences"])
        tpl_txt = _format_report_uniform(tpl["claims_kept"], None)
        ag_sents = [ln for ln in ag_txt.splitlines() if ln.strip() and not ln.startswith("Assessment (")]
        tpl_sents = [ln for ln in tpl_txt.splitlines() if ln.strip()]

        # Randomize A/B assignment
        a_is_agent = bool(rng.integers(0, 2))
        rep_a, rep_b = (ag_txt, tpl_txt) if a_is_agent else (tpl_txt, ag_txt)
        n_a, n_b = (len(ag_sents), len(tpl_sents)) if a_is_agent else (len(tpl_sents), len(ag_sents))
        ev_union = dict(tpl["evidence"])
        ev_union.update(ag["evidence"])

        pair_id = f"P{idx:02d}"
        ab_key[pair_id] = {
            "account": case["account"],
            "origin": case["origin"],
            "A": "agent_v2" if a_is_agent else "template",
            "B": "template" if a_is_agent else "agent_v2",
            "n_sentences_A": n_a,
            "n_sentences_B": n_b,
        }
        ab_rows.append({
            "pair_id": pair_id,
            "account": case["account"],
            "evidence_json": json.dumps(ev_union),
            "report_A": rep_a,
            "n_sentences_A": n_a,
            "supported_count_A": "",
            "report_B": rep_b,
            "n_sentences_B": n_b,
            "supported_count_B": "",
            "preferred": "",
        })
        pair_records.append({
            "pair_id": pair_id,
            "account": case["account"],
            "origin": case["origin"],
            "stratum": case["stratum"],
            "agent_v2": ag,
            "template": tpl,
        })
        if idx % 10 == 0 or idx == len(cases_40) or client.budget_exceeded:
            print(f"pair {idx}/40 calls={len(client.calls)} fails={len(client.failures)} spent=${client.total_spent_usd():.5f}", flush=True)
        if client.budget_exceeded:
            print("STOPPED: $0.50 budget cap exceeded", flush=True)
            break

    pd.DataFrame(ab_rows).to_csv(AB_CSV, index=False)
    with open(AB_KEY, "w", encoding="utf-8") as fh:
        json.dump(ab_key, fh, indent=2)
    with open(FULL_OUT, "w", encoding="utf-8") as fh:
        json.dump({
            "phase": 3,
            "run": "full_40_pairs",
            "completed_pairs": len(pair_records),
            "budget_exceeded": client.budget_exceeded,
            "usage": {
                "total_calls": len(client.calls),
                "live_calls": sum(1 for c in client.calls if not c.get("cached")),
                "cache_hits": sum(1 for c in client.calls if c.get("cached")),
                "attempt_errors": len(client.failures),
                "total_cost_usd_incl_pilot": client.total_spent_usd(),
                "latency_sec": round(sum(c["latency_sec"] for c in client.calls), 3),
            },
            "pairs": pair_records,
        }, fh, indent=2)
    print(f"wrote {AB_CSV} ({len(ab_rows)} pairs) and {FULL_OUT} (key in {AB_KEY})", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--lock", action="store_true")
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--full40", action="store_true")
    args = p.parse_args()
    if args.lock:
        build_lock()
    if args.pilot:
        run_pilot()
    if args.full40:
        run_full40()


if __name__ == "__main__":
    main()
