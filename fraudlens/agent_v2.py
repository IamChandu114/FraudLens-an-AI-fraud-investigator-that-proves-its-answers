"""Phase 3: tool-choosing LLM investigator agent with fixed step limit.

Every tool sees only past transactions (ts <= cutoff), never true labels, and
never untrusted memo text. Every tool result is assigned an evidence ID [E#].
Factual claims pass through agent.critic; a separate Assessment (<= 3 sentences,
labeled 'not verified by the code critic') states uncertainty and cannot change
the model-score verdict.
"""
import json
import re

from fraudlens import agent

MAX_STEPS = 5
MAX_ASSESSMENT_SENTENCES = 3


class ToolBox:
    """Read-only, past-only (ts <= cutoff) tools with sequential [E#] IDs."""

    def __init__(self, df_cut, graph, account, score, cutoff, memo=None):
        self.df_cut = df_cut
        self.graph = graph
        self.account = str(account)
        self.score = float(score)
        self.cutoff = float(cutoff)
        self._memo = memo  # strictly isolated; never returned by any tool or prompt
        self.evidence = {}
        self._next_id = 1
        self._out_distinct = None
        self._in_distinct = None
        self._hops = None

    def _add(self, text):
        eid = f"E{self._next_id}"
        self._next_id += 1
        self.evidence[eid] = text
        return eid, text

    def get_account_summary(self):
        sub_out = self.df_cut.loc[self.df_cut["src"] == self.account]
        sub_in = self.df_cut.loc[self.df_cut["dst"] == self.account]
        n_out = int(len(sub_out))
        s_out = float(sub_out["amount"].sum()) if n_out else 0.0
        n_in = int(len(sub_in))
        s_in = float(sub_in["amount"].sum()) if n_in else 0.0
        n_self = int((sub_out["dst"] == self.account).sum()) if n_out else 0
        self._out_distinct = int(sub_out.loc[sub_out["dst"] != self.account, "dst"].nunique())
        self._in_distinct = int(sub_in.loc[sub_in["src"] != self.account, "src"].nunique())

        e1, t1 = self._add(f"model risk score {self.score:.2f}")
        e2, t2 = self._add(
            f"{n_out} outgoing transfers across {self._out_distinct} non-self counterparties "
            f"({n_self} self-transfers; unconverted mix-currency sum {s_out:.0f})"
        )
        e3, t3 = self._add(
            f"{n_in} incoming transfers across {self._in_distinct} non-self counterparties "
            f"({n_self} self-transfers; unconverted mix-currency sum {s_in:.0f})"
        )
        return {e1: t1, e2: t2, e3: t3}

    def get_neighbors(self, direction="both", limit=5):
        limit = max(1, min(int(limit), 10))
        out = {}
        if direction in ("out", "both"):
            sub = self.df_cut.loc[(self.df_cut["src"] == self.account) & (self.df_cut["dst"] != self.account)]
            if len(sub):
                top = sub.groupby("dst", observed=True)["amount"].agg(["count", "sum"]).sort_values(["count", "sum"], ascending=False).head(limit)
                parts = [f"{acc} ({int(r['count'])} tx, sum {r['sum']:.0f})" for acc, r in top.iterrows()]
                txt = "top outgoing counterparties: " + "; ".join(parts)
            else:
                txt = "top outgoing counterparties: none"
            eid, t = self._add(txt)
            out[eid] = t
        if direction in ("in", "both"):
            sub = self.df_cut.loc[(self.df_cut["dst"] == self.account) & (self.df_cut["src"] != self.account)]
            if len(sub):
                top = sub.groupby("src", observed=True)["amount"].agg(["count", "sum"]).sort_values(["count", "sum"], ascending=False).head(limit)
                parts = [f"{acc} ({int(r['count'])} tx, sum {r['sum']:.0f})" for acc, r in top.iterrows()]
                txt = "top incoming counterparties: " + "; ".join(parts)
            else:
                txt = "top incoming counterparties: none"
            eid, t = self._add(txt)
            out[eid] = t
        return out

    def check_cycles(self, max_hops=5):
        max_hops = max(2, min(int(max_hops), agent.MAX_HOPS))
        hops, capped = self.graph.cycle(self.account, max_hops=max_hops, budget=agent.CYCLE_BUDGET)
        self._hops = hops
        if hops is not None:
            cycle_txt = str(hops)
        elif capped:
            cycle_txt = "none (search capped)"
        else:
            cycle_txt = "none"
        eid, t = self._add(f"shortest time-ordered return in at most five hops: {cycle_txt}")
        return {eid: t}

    def retrieve_rules(self, query=""):
        if self._out_distinct is None or self._in_distinct is None:
            sub_out = self.df_cut.loc[(self.df_cut["src"] == self.account) & (self.df_cut["dst"] != self.account)]
            sub_in = self.df_cut.loc[(self.df_cut["dst"] == self.account) & (self.df_cut["src"] != self.account)]
            self._out_distinct = int(sub_out["dst"].nunique())
            self._in_distinct = int(sub_in["src"].nunique())
        q = str(query or "").lower()
        if "circular" in q or "cycle" in q or "layer" in q:
            rule = agent.retrieve("circular flow layering")[0]
        elif ("fan-out" in q or "dispersal" in q or self._out_distinct > self._in_distinct) and self._out_distinct >= 3:
            rule = agent.retrieve("fan-out paying many")[0]
        elif ("fan-in" in q or "collection" in q or self._in_distinct >= 3) and self._in_distinct >= 3:
            rule = agent.retrieve("fan-in many paying")[0]
        elif self._hops:
            rule = agent.retrieve("circular flow layering")[0]
        elif self._out_distinct >= 3:
            rule = agent.retrieve("fan-out paying many")[0]
        else:
            rule = "no fan-out or fan-in rule applies (fewer than three distinct counterparties in both directions)"
        eid, t = self._add(rule)
        return {eid: t}


def _split_sentences(text):
    parts = [s.strip() for s in re.split(r"(?<=[.!?])\s+", (text or "").strip()) if s.strip()]
    return parts


def _agent_prompt(account, step, max_steps, history, evidence):
    return (
        "You are an AML evidence-gathering investigator. Choose ONE JSON action per step.\n"
        f"Account: {account}. Step {step} of {max_steps}. Remaining tool calls before finish: {max_steps - step}.\n"
        "Available actions:\n"
        "1) {\"action\":\"tool\",\"name\":\"get_account_summary\",\"args\":{}}\n"
        "2) {\"action\":\"tool\",\"name\":\"get_neighbors\",\"args\":{\"direction\":\"both\",\"limit\":5}}\n"
        "3) {\"action\":\"tool\",\"name\":\"check_cycles\",\"args\":{\"max_hops\":5}}\n"
        "4) {\"action\":\"tool\",\"name\":\"retrieve_rules\",\"args\":{\"query\":\"...\"}}\n"
        "5) {\"action\":\"finish\",\"claims\":[\"- <complete factual statement restated from E1> [E1]\"],\"assessment\":\"Up to 3 sentences citing [E#] stating uncertainty. Do not state a verdict.\"}\n"
        "Rules:\n"
        "- Gather evidence with tools first. Each claim MUST be a full factual statement from the evidence (never placeholder words like 'fact' or 'claim'), MUST cite exactly one [E#] (never two IDs like [E2][E3] or [E2, E3] on one claim), and MUST reuse only numbers from that [E#].\n"
        "- Assessment must be 1 to 3 sentences, cite one or more [E#] IDs, state uncertainty, and NEVER state a verdict.\n"
        "- Return JSON only.\n"
        "Evidence collected so far:\n" + json.dumps(evidence) + "\n"
        "Prior steps:\n" + json.dumps(history)
    )


def _parse_action(text):
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def run_agent(toolbox, client, max_steps=MAX_STEPS):
    """Run tool-choosing loop up to max_steps tool calls + 1 finish turn.

    Failure definition (locked):
      - any LLM call fails after retries, OR
      - invalid/unparseable JSON action, OR
      - unknown tool or exceeding max_steps without valid finish, OR
      - empty factual claims or missing/invalid Assessment (> 3 sentences or no [E#]).
    """
    history = []
    tool_calls = []
    failure_reasons = []
    final_obj = None

    for step in range(1, max_steps + 2):
        prompt = _agent_prompt(toolbox.account, step, max_steps + 1, history, toolbox.evidence)
        if toolbox._memo and toolbox._memo in prompt:
            failure_reasons.append("memo_leaked_into_prompt")
            break
        res = client.generate(prompt, f"agent_step_{step}")
        if res.get("failed"):
            failure_reasons.append(f"llm_call_failed_step_{step}")
            break
        act = _parse_action(res.get("text", ""))
        if not act:
            failure_reasons.append(f"unparseable_action_step_{step}")
            break
        kind = act.get("action")
        if kind == "finish":
            final_obj = act
            break
        if kind != "tool" or step > max_steps:
            failure_reasons.append(f"step_limit_or_bad_action_step_{step}")
            break
        name = act.get("name")
        args = act.get("args") if isinstance(act.get("args"), dict) else {}
        if name == "get_account_summary":
            out = toolbox.get_account_summary()
        elif name == "get_neighbors":
            out = toolbox.get_neighbors(direction=args.get("direction", "both"), limit=args.get("limit", 5))
        elif name == "check_cycles":
            out = toolbox.check_cycles(max_hops=args.get("max_hops", 5))
        elif name == "retrieve_rules":
            out = toolbox.retrieve_rules(query=args.get("query", ""))
        else:
            failure_reasons.append(f"unknown_tool_{name}")
            break
        if toolbox._memo and toolbox._memo in json.dumps(out):
            failure_reasons.append("memo_leaked_into_tool")
            break
        tool_calls.append({"step": step, "name": name, "args": args, "result": out})
        history.append({"step": step, "tool": name, "args": args, "evidence_added": list(out.keys())})

    claims_raw = final_obj.get("claims") if isinstance(final_obj, dict) else None
    assessment_raw = final_obj.get("assessment") if isinstance(final_obj, dict) else None
    if not isinstance(claims_raw, list) or not claims_raw:
        if not failure_reasons:
            failure_reasons.append("empty_or_missing_claims")
        claims_list = []
    else:
        claims_list = [str(c).strip() for c in claims_raw if str(c).strip()]

    draft = "\n".join(claims_list)
    code_kept, code_rejected = agent.critic(draft, toolbox.evidence, account=toolbox.account)

    assessment_text = str(assessment_raw or "").strip()
    assessment_sents = _split_sentences(assessment_text)
    if not assessment_sents or len(assessment_sents) > MAX_ASSESSMENT_SENTENCES:
        failure_reasons.append("invalid_assessment_sentence_count")
    elif not re.search(r"\[E\d+(?:\s*,\s*E\d+)*\]", assessment_text):
        failure_reasons.append("assessment_missing_evidence_id")

    verdict = "REVIEW" if toolbox.score > 0.5 else "LOW"
    return {
        "account": toolbox.account,
        "verdict": verdict,
        "untrusted memo": toolbox._memo,
        "evidence": dict(toolbox.evidence),
        "tool_calls": tool_calls,
        "n_steps": len(tool_calls),
        "claims_draft": claims_list,
        "claims_kept": code_kept,
        "claims_rejected": code_rejected,
        "assessment": assessment_text,
        "assessment_sentences": assessment_sents,
        "assessment_label": "not verified by the code critic",
        "failed": bool(failure_reasons),
        "failure_reasons": failure_reasons,
    }
