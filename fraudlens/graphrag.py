"""Stage 4: GraphRAG — connected-account subgraph retrieval + expanded 10-rule AML book.

Success measure (defined before seeing results):
  - GraphRAG retrieves strictly past-only (ts <= cutoff) 1-hop and 2-hop connected-account
    context plus top-k rules from an expanded 10-rule AML catalog (R1..R10), with zero
    future-row, label, or memo leakage.
  - Compared with and without GraphRAG on 20 new held-out cases (outside the 100 baseline
    cases) using gemini-3.1-flash-lite + code critic + indexed LLM critic (LLM-judged):
    GraphRAG succeeds if it produces >= 10% more grounded claims per case without
    increasing code-critic rejections or LLM-judged unsupported rate (> 5%).
"""
import json
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from fraudlens import agent

RULES_10 = [
    "R1 Circular flow: funds returning through several accounts may indicate layering.",
    "R2 Fan-out: one account paying many others may indicate dispersal.",
    "R3 Fan-in: many accounts paying one may indicate collection.",
    "R4 Pass-through: rapid in-and-out volume with similar totals may indicate mule activity.",
    "R5 Structuring: repeated transfers below reporting thresholds may indicate smurfing.",
    "R6 Self-transfer: repeated transfers to the same account may indicate internal book entries.",
    "R7 Dormancy burst: sudden high activity after inactivity may indicate account takeover.",
    "R8 Cross-currency: frequent conversion between currencies may indicate FX layering.",
    "R9 Shared counterparty: multiple flagged neighbors sharing a hub may indicate a ring.",
    "R10 High-value wire: large single-counterparty wires may indicate settlement or extraction.",
]


def retrieve_rules_k(query, k=2):
    v = TfidfVectorizer().fit(RULES_10)
    s = (v.transform(RULES_10) @ v.transform([query]).T).toarray().ravel()
    return [RULES_10[i] for i in s.argsort()[::-1][:k]]


def connected_context(df_cut, account, cutoff, top_k=3):
    """Retrieve positive-count 1-hop and 2-hop evidence using rows through cutoff only."""
    acc = str(account)
    past = df_cut.loc[df_cut["ts"] <= cutoff]
    sub_out = past.loc[(past["src"] == acc) & (past["dst"] != acc)]
    sub_in = past.loc[(past["dst"] == acc) & (past["src"] != acc)]
    all_direct = set(sub_out["dst"].astype(str)) | set(sub_in["src"].astype(str))
    out_counts = sub_out["dst"].value_counts()
    in_counts = sub_in["src"].value_counts()
    out_peers = out_counts.loc[out_counts > 0].head(top_k)
    in_peers = in_counts.loc[in_counts > 0].head(top_k)
    hop1 = set(out_peers.index.astype(str)) | set(in_peers.index.astype(str))

    hop2_counts = pd.Series(dtype="int64")
    if hop1:
        src_hop1 = past["src"].astype(str).isin(hop1)
        dst_hop1 = past["dst"].astype(str).isin(hop1)
        src_ids = past["src"].astype(str)
        dst_ids = past["dst"].astype(str)
        out_mask = src_hop1 & ~dst_hop1 & ~dst_ids.isin(all_direct) & (dst_ids != acc)
        in_mask = dst_hop1 & ~src_hop1 & ~src_ids.isin(all_direct) & (src_ids != acc)
        candidates = pd.concat([past.loc[out_mask, "dst"], past.loc[in_mask, "src"]]).astype(str)
        hop2_counts = candidates.value_counts()
        hop2_counts = hop2_counts.loc[hop2_counts > 0].head(top_k)

    parts = []
    if len(out_peers):
        parts.append("top 1-hop out: " + ", ".join(f"{k} ({int(v)} tx)" for k, v in out_peers.items()))
    if len(in_peers):
        parts.append("top 1-hop in: " + ", ".join(f"{k} ({int(v)} tx)" for k, v in in_peers.items()))
    if len(hop2_counts):
        parts.append("sample 2-hop neighbors: " + ", ".join(
            f"{k} ({int(v)} tx via 1-hop)" for k, v in hop2_counts.items()
        ))
    if not parts:
        return "connected accounts: none in past window"
    return "connected accounts: " + "; ".join(parts)


def build_evidence(df_cut, graph, account, score, cutoff, with_graphrag=True, memo=None):
    acc = str(account)
    sub_out = df_cut.loc[df_cut["src"] == acc]
    sub_in = df_cut.loc[df_cut["dst"] == acc]
    n_out = int(len(sub_out))
    s_out = float(sub_out["amount"].sum()) if n_out else 0.0
    n_in = int(len(sub_in))
    s_in = float(sub_in["amount"].sum()) if n_in else 0.0
    out_d = int(sub_out.loc[sub_out["dst"] != acc, "dst"].nunique())
    in_d = int(sub_in.loc[sub_in["src"] != acc, "src"].nunique())
    hops, capped = graph.cycle(acc, budget=agent.CYCLE_BUDGET)
    cycle_txt = str(hops) if hops is not None else ("none (search capped)" if capped else "none")
    ev = {
        "E1": f"model risk score {score:.2f}",
        "E2": f"{n_out} outgoing transfers across {out_d} non-self counterparties (unconverted mix-currency sum {s_out:.0f})",
        "E3": f"{n_in} incoming transfers across {in_d} non-self counterparties (unconverted mix-currency sum {s_in:.0f})",
        "E4": f"shortest time-ordered return in at most five hops: {cycle_txt}",
        "_memo": memo,
    }
    if with_graphrag:
        ev["E5"] = connected_context(df_cut, acc, cutoff, top_k=3)
        q_parts = []
        if hops:
            q_parts.append("circular flow layering")
        if out_d >= 3:
            q_parts.append("fan-out dispersal")
        if in_d >= 3:
            q_parts.append("fan-in collection")
        if n_out > 0 and n_in > 0:
            q_parts.append("pass-through mule")
        if not q_parts:
            q_parts.append("self-transfer dormancy wire")
        rules = retrieve_rules_k(" ".join(q_parts), k=2)
        ev["E6"] = rules[0]
        ev["E7"] = rules[1]
    else:
        if hops:
            ev["E5"] = agent.retrieve("circular flow layering")[0]
        elif out_d >= 3 and (out_d > in_d or in_d < 3):
            ev["E5"] = agent.retrieve("fan-out paying many")[0]
        elif in_d >= 3:
            ev["E5"] = agent.retrieve("fan-in many paying")[0]
    return ev
