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
    """Retrieve strictly past-only (ts <= cutoff) 1-hop and 2-hop connected-account evidence."""
    acc = str(account)
    sub_out = df_cut.loc[(df_cut["src"] == acc) & (df_cut["dst"] != acc)]
    sub_in = df_cut.loc[(df_cut["dst"] == acc) & (df_cut["src"] != acc)]
    out_peers = sub_out["dst"].value_counts().head(top_k)
    in_peers = sub_in["src"].value_counts().head(top_k)
    hop1 = set(out_peers.index.astype(str)) | set(in_peers.index.astype(str))

    hop2_peers = []
    if hop1:
        sub_h2 = df_cut.loc[
            (df_cut["src"].isin(hop1) | df_cut["dst"].isin(hop1))
            & (df_cut["src"] != acc)
            & (df_cut["dst"] != acc)
        ]
        # Count distinct 2-hop counterparties connected through 1-hop neighbors
        cand = set(sub_h2["src"].astype(str)) | set(sub_h2["dst"].astype(str))
        cand -= hop1
        hop2_peers = sorted(cand)[:top_k]

    parts = []
    if len(out_peers):
        parts.append("top 1-hop out: " + ", ".join(f"{k} ({int(v)} tx)" for k, v in out_peers.items()))
    if len(in_peers):
        parts.append("top 1-hop in: " + ", ".join(f"{k} ({int(v)} tx)" for k, v in in_peers.items()))
    if hop2_peers:
        parts.append(f"{len(hop2_peers)} sample 2-hop neighbors: " + ", ".join(hop2_peers))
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
