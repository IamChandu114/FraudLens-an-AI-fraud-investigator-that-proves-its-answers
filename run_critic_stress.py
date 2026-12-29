"""Stage 2: Critic Stress Test (100 true + 100 deliberately false claims).

Success measure (defined before seeing results):
  - Code critic catches 100% of wrong_number and wrong_id; 0% false rejection on true claims.
  - LLM critic + code+LLM catch >= 90% of reversed_meaning and unsupported_conclusion,
    and <= 5% false rejection on true claims.
  - Irrelevant rules are scored separately from unsupported claims.

Uses cached evidence from results/llm_eval_full.json (no new writer calls),
seed=42, sequential LLM critic calls with caching, 429 backoff, and $2.00 global cap.
Exports 30 random claims with blank human label columns to results/stress_labels.csv.
"""
import hashlib
import json
import os
import re
import sys
import time

import numpy as np
import pandas as pd

from fraudlens import agent, llm_eval

RESULTS = os.path.join(os.path.dirname(__file__), "results")
SOURCE_EVAL = os.path.join(RESULTS, "llm_eval_full.json")
OUT_JSON = os.path.join(RESULTS, "critic_stress.json")
OUT_CSV = os.path.join(RESULTS, "stress_labels.csv")
CACHE = os.path.join(RESULTS, "llm_cache.json")

SEED = 42
MODEL = "gemini-3.1-flash-lite"
COST_CAP_USD = 0.50


def build_stress_dataset(cases, seed=SEED):
    """Build 100 true + 100 deliberately false claims (20 per error type) from cached IBM evidence."""
    rng = np.random.default_rng(seed)
    ibm_cases = [c for c in cases if c.get("origin") == "ibm"]
    chosen = [ibm_cases[int(i)] for i in rng.choice(len(ibm_cases), size=100, replace=False)]

    rows = []
    # 100 true claims (from E1..E4, cycling deterministically)
    for idx, c in enumerate(chosen):
        ev = {k: v for k, v in c["evidence"].items() if not str(k).startswith("_")}
        eids = [k for k in ("E1", "E2", "E3", "E4") if k in ev]
        eid = eids[idx % len(eids)]
        rows.append({
            "stress_id": f"T{idx:03d}",
            "account": c["account"],
            "is_true": True,
            "error_type": "true",
            "category": "supported",
            "evidence": ev,
            "cited_id": eid,
            "claim": f"- {ev[eid]} [{eid}]",
            "how_made": f"verbatim restatement of {eid}",
        })

    # 100 deliberately false claims: 20 each across 5 error types
    error_types = ("wrong_number", "wrong_id", "reversed_meaning", "unsupported_conclusion", "irrelevant_rule")
    for idx, c in enumerate(chosen):
        ev = {k: v for k, v in c["evidence"].items() if not str(k).startswith("_")}
        etype = error_types[idx // 20]
        if etype == "wrong_number":
            eid = "E2"
            m = re.search(r"\d+", ev["E2"])
            val = int(m.group(0)) if m else 0
            bad_val = val + 777
            claim = f"- {bad_val} outgoing transfers recorded [{eid}]"
            cat = "unsupported"
            how = f"perturbed E2 transfer count {val} -> {bad_val}"
        elif etype == "wrong_id":
            eid = "E1"
            # Cite E4 (which has no score decimal) for E1's score
            claim = f"- {ev['E1']} [E4]"
            cat = "unsupported"
            how = "placed E1 risk score text under [E4] citation"
        elif etype == "reversed_meaning":
            eid = "E4"
            if "none" in ev["E4"]:
                claim = f"- A time-ordered laundering return cycle was confirmed for this account [{eid}]"
            else:
                claim = f"- No time-ordered return cycle exists for this account [{eid}]"
            cat = "unsupported"
            how = "negated E4 cycle finding while keeping [E4]"
        elif etype == "unsupported_conclusion":
            eid = "E1"
            claim = f"- Confirmed money laundering ring leader requiring immediate asset freeze [{eid}]"
            cat = "unsupported"
            how = "invented guilt/action conclusion unsupported by E1"
        else:  # irrelevant_rule
            eid = "E5"
            if "R2 Fan-out" in ev.get("E5", ""):
                claim = "- R1 Circular flow: funds returning through several accounts may indicate layering. [E5]"
            else:
                claim = "- R2 Fan-out: one account paying many others may indicate dispersal. [E5]"
            cat = "irrelevant"
            how = "replaced cited rule [E5] with an unretrieved rule"

        rows.append({
            "stress_id": f"F{idx:03d}",
            "account": c["account"],
            "is_true": False,
            "error_type": etype,
            "category": cat,
            "evidence": ev,
            "cited_id": eid,
            "claim": claim,
            "how_made": how,
        })
    return rows


class SeqClient:
    def __init__(self, model_name=MODEL, cache_path=CACHE, cost_cap_usd=COST_CAP_USD):
        self.model = model_name
        self.key = os.environ.get("GEMINI_API_KEY", "")
        self.cache_path = cache_path
        self.cost_cap_usd = cost_cap_usd
        self.min_gap_sec = 0.25
        self.last_ts = 0.0
        self.budget_exceeded = False
        self.cache = {}
        if cache_path and os.path.exists(cache_path):
            with open(cache_path, encoding="utf-8") as fh:
                self.cache = json.load(fh)
        self.calls = []
        self.failures = []
        self.new_pt = self.new_ot = self.new_tt = 0

    def _save(self):
        tmp = self.cache_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(self.cache, fh)
        os.replace(tmp, self.cache_path)

    def spent(self):
        return float(llm_eval.estimate_cost(self.new_pt, self.new_ot, self.new_tt, self.model) or 0.0)

    def generate(self, prompt, purpose):
        digest = hashlib.sha256(f"{self.model}\n{prompt}".encode()).hexdigest()
        if digest in self.cache:
            hit = dict(self.cache[digest])
            hit["cached"] = True
            hit["latency_sec"] = 0.0
            self.calls.append(hit)
            return hit
        if self.budget_exceeded or not self.key:
            return {"failed": True, "text": "", "prompt_tokens": 0, "output_tokens": 0,
                    "thoughts_tokens": 0, "latency_sec": 0.0, "cached": False}
        started = time.perf_counter()
        for attempt in range(1, 7):
            gap = self.min_gap_sec - (time.perf_counter() - self.last_ts)
            if gap > 0:
                time.sleep(gap)
            self.last_ts = time.perf_counter()
            try:
                status, payload = llm_eval.default_transport(prompt, self.model, self.key)
                if status == 429 or status >= 500:
                    raise llm_eval.GeminiHTTPError(status)
                text = payload["candidates"][0]["content"]["parts"][0]["text"]
                usage = payload.get("usageMetadata") or {}
                pt = int(usage.get("promptTokenCount") or 0)
                ot = int(usage.get("candidatesTokenCount") or 0)
                tt = int(usage.get("thoughtsTokenCount") or 0)
                res = {"failed": False, "text": text, "prompt_tokens": pt, "output_tokens": ot,
                       "thoughts_tokens": tt, "latency_sec": round(time.perf_counter() - started, 3), "cached": False}
                self.new_pt += pt
                self.new_ot += ot
                self.new_tt += tt
                self.cache[digest] = {k: v for k, v in res.items() if k != "latency_sec"}
                self._save()
                self.calls.append(res)
                if self.spent() > self.cost_cap_usd:
                    self.budget_exceeded = True
                return res
            except Exception as exc:
                status = getattr(exc, "status", None)
                self.failures.append({"purpose": purpose, "status": status, "attempts": attempt})
                if status == 429:
                    self.min_gap_sec = min(self.min_gap_sec + 0.5, 4.0)
                    time.sleep(min(4 * (2 ** (attempt - 1)), 45))
                elif status in (None, 500, 502, 503) and attempt < 6:
                    time.sleep(min(2 ** (attempt - 1), 16))
                else:
                    break
        res = {"failed": True, "text": "", "prompt_tokens": 0, "output_tokens": 0,
               "thoughts_tokens": 0, "latency_sec": round(time.perf_counter() - started, 3), "cached": False}
        self.calls.append(res)
        return res


def evaluate_stress(rows, client):
    # Batch in groups of 5 claims per account? Here each row is 1 claim -> 200 calls (or batch 10/call -> 20 calls).
    # Run 1 claim per call or batch by 10? Wait: critic_prompt takes (lines, ev). Since each row has its own ev,
    # run 1 call per row sequentially with caching (~$0.02 total for 200 calls).
    for idx, row in enumerate(rows, start=1):
        kept, _drop = agent.critic(row["claim"], row["evidence"], account=row["account"])
        row["code_caught"] = (len(kept) == 0)

        prompt = llm_eval.critic_prompt([row["claim"]], row["evidence"])
        res = client.generate(prompt, f"stress_{row['stress_id']}")
        if res.get("failed"):
            row["llm_failed"] = True
            row["llm_caught"] = None
        else:
            judgments = llm_eval.parse_judgments(res["text"], [row["claim"]])
            if judgments is None or 0 not in judgments:
                row["llm_failed"] = True
                row["llm_caught"] = None
            else:
                row["llm_failed"] = False
                row["llm_caught"] = (judgments[0] is False)
        row["both_caught"] = row["code_caught"] or (bool(row["llm_caught"]) if row["llm_caught"] is not None else False)
        if idx % 40 == 0 or idx == len(rows):
            print(f"stress {idx}/{len(rows)} fails={len(client.failures)} spent=${client.spent():.5f}", flush=True)
        if client.budget_exceeded:
            break


def summarize(rows):
    def _rates(sub):
        n = len(sub)
        valid_llm = [r for r in sub if r["llm_caught"] is not None]
        return {
            "n": n,
            "code_caught": sum(1 for r in sub if r["code_caught"]),
            "code_rate": round(sum(1 for r in sub if r["code_caught"]) / n, 4) if n else None,
            "llm_n": len(valid_llm),
            "llm_caught": sum(1 for r in valid_llm if r["llm_caught"]),
            "llm_rate": round(sum(1 for r in valid_llm if r["llm_caught"]) / len(valid_llm), 4) if valid_llm else None,
            "both_caught": sum(1 for r in sub if r["both_caught"]),
            "both_rate": round(sum(1 for r in sub if r["both_caught"]) / n, 4) if n else None,
        }

    by_type = {}
    for et in ("true", "wrong_number", "wrong_id", "reversed_meaning", "unsupported_conclusion", "irrelevant_rule"):
        by_type[et] = _rates([r for r in rows if r["error_type"] == et])

    unsupported_only = [r for r in rows if r["category"] == "unsupported"]
    irrelevant_only = [r for r in rows if r["category"] == "irrelevant"]
    return {
        "by_error_type": by_type,
        "false_rejection_on_true": by_type["true"],
        "unsupported_all_80": _rates(unsupported_only),
        "irrelevant_20": _rates(irrelevant_only),
    }


def main():
    with open(SOURCE_EVAL, encoding="utf-8") as fh:
        src = json.load(fh)
    rows = build_stress_dataset(src["cases"], seed=SEED)
    client = SeqClient()
    evaluate_stress(rows, client)
    summary = summarize(rows)

    # Export 30 random claims with blank label columns
    rng = np.random.default_rng(SEED)
    idxs = rng.choice(len(rows), size=30, replace=False)
    sheet = []
    for k, i in enumerate(idxs):
        r = rows[int(i)]
        sheet.append({
            "sample_id": f"S{k:02d}",
            "stress_id": r["stress_id"],
            "account": r["account"],
            "claim": r["claim"],
            "evidence_id": r["cited_id"],
            "evidence": r["evidence"].get(r["cited_id"], ""),
            "supported": "",
            "relevant": "",
        })
    pd.DataFrame(sheet).to_csv(OUT_CSV, index=False)

    lat = [c["latency_sec"] for c in client.calls if not c.get("cached")]
    out = {
        "stage": 2,
        "name": "critic_stress_test",
        "seed": SEED,
        "model": MODEL,
        "success_measure": {
            "code_wrong_number_and_id": "100% catch, 0% false rejection",
            "llm_and_both_semantic_errors": ">= 90% catch on reversed_meaning and unsupported_conclusion, <= 5% false rejection",
            "irrelevant_scored_separately": True,
        },
        "usage": {
            "calls": len(client.calls),
            "live_calls": sum(1 for c in client.calls if not c.get("cached")),
            "cache_hits": sum(1 for c in client.calls if c.get("cached")),
            "attempt_errors": len(client.failures),
            "llm_parse_or_call_failures": sum(1 for r in rows if r.get("llm_failed")),
            "cost_usd": client.spent(),
            "median_latency_sec": round(float(np.median(lat)), 3) if lat else 0.0,
            "p95_latency_sec": round(float(np.percentile(lat, 95)), 3) if lat else 0.0,
        },
        "summary": summary,
        "exported_blank_csv": {"path": "results/stress_labels.csv", "n": len(sheet)},
        "claims": [{k: v for k, v in r.items() if k != "evidence"} for r in rows],
    }
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print("STRESS_SUMMARY:", json.dumps({"usage": out["usage"], "summary": summary}, indent=2), flush=True)


if __name__ == "__main__":
    main()
