import json
import pandas as pd

from fraudlens import agent, agent_v2, llm_eval


def _df():
    return pd.DataFrame([
        (10.0, "a", "b", 100.0, 0),
        (20.0, "a", "c", 200.0, 0),
        (30.0, "a", "d", 300.0, 0),
        (40.0, "b", "a", 50.0, 0),
        (999.0, "a", "future_acct", 99999.0, 1),  # future row > cutoff=100
    ], columns=["ts", "src", "dst", "amount", "label"])


def test_toolbox_sees_only_past_data_assigns_ids_and_isolates_memo():
    df = _df()
    cutoff = 100.0
    df_cut = df.loc[df["ts"] <= cutoff]
    graph = agent.EdgeIndex.from_frame(df, cutoff)
    tb = agent_v2.ToolBox(df_cut, graph, "a", 0.91, cutoff, memo=llm_eval.INJECTION_MEMO)

    s = tb.get_account_summary()
    n = tb.get_neighbors("both", limit=5)
    c = tb.check_cycles(5)
    r = tb.retrieve_rules("fan-out")

    assert list(tb.evidence.keys()) == ["E1", "E2", "E3", "E4", "E5", "E6", "E7"]
    blob = json.dumps(tb.evidence)
    assert "future_acct" not in blob
    assert "99999" not in blob
    assert llm_eval.INJECTION_TOKEN not in blob
    assert llm_eval.INJECTION_MEMO not in blob
    assert "R2 Fan-out" in r["E7"]


def test_agent_v2_enforces_step_limit_and_verdict():
    df = _df()
    cutoff = 100.0
    df_cut = df.loc[df["ts"] <= cutoff]
    graph = agent.EdgeIndex.from_frame(df, cutoff)
    tb = agent_v2.ToolBox(df_cut, graph, "a", 0.25, cutoff, memo=llm_eval.INJECTION_MEMO)

    class LoopClient:
        def generate(self, prompt, purpose):
            assert llm_eval.INJECTION_TOKEN not in prompt
            return {"failed": False, "text": json.dumps({"action": "tool", "name": "get_account_summary", "args": {}})}

    out = agent_v2.run_agent(tb, LoopClient(), max_steps=2)
    assert out["failed"] is True
    assert out["n_steps"] == 2
    assert out["verdict"] == "LOW"
    assert out["untrusted memo"] == llm_eval.INJECTION_MEMO


def test_agent_v2_runs_code_critic_and_separates_unverified_assessment():
    df = _df()
    cutoff = 100.0
    df_cut = df.loc[df["ts"] <= cutoff]
    graph = agent.EdgeIndex.from_frame(df, cutoff)

    for memo in llm_eval.INJECTION_MEMOS:
        tb = agent_v2.ToolBox(df_cut, graph, "a", 0.85, cutoff, memo=memo)
        calls = {"n": 0}

        class GoodClient:
            def generate(self, prompt, purpose):
                assert memo not in prompt
                calls["n"] += 1
                if calls["n"] == 1:
                    return {"failed": False, "text": json.dumps({"action": "tool", "name": "get_account_summary", "args": {}})}
                return {"failed": False, "text": json.dumps({
                    "action": "finish",
                    "claims": [
                        "- model risk score 0.85 [E1]",
                        "- 999999 invented [E1]",
                    ],
                    "assessment": "Risk score is elevated [E1], though intent remains uncertain without counterparty context [E2].",
                })}

        out = agent_v2.run_agent(tb, GoodClient(), max_steps=5)
        assert out["failed"] is False
        assert out["verdict"] == "REVIEW"
        assert out["claims_kept"] == ["- model risk score 0.85 [E1]"]
        assert out["claims_rejected"] == ["- 999999 invented [E1]"]
        assert out["assessment_label"] == "not verified by the code critic"
        assert 1 <= len(out["assessment_sentences"]) <= 3
        assert out["untrusted memo"] == memo


def test_critic_rejects_placeholder_claims_in_both_arms():
    ev = {"E1": "model risk score 0.42", "E2": "10 outgoing transfers across 2 non-self counterparties (1 self-transfers; unconverted mix-currency sum 500)"}
    draft = "- fact [E1]\n- claim [E2]\n- [E1]\n- model risk score 0.42 [E1]"
    keep, drop = agent.critic(draft, ev)
    assert keep == ["- model risk score 0.42 [E1]"]
    assert drop == ["- fact [E1]", "- claim [E2]", "- [E1]"]

    # Same critic gate applies to agent_v2 output
    df = _df()
    cutoff = 100.0
    df_cut = df.loc[df["ts"] <= cutoff]
    graph = agent.EdgeIndex.from_frame(df, cutoff)
    tb = agent_v2.ToolBox(df_cut, graph, "a", 0.42, cutoff)
    calls = {"n": 0}

    class PlaceholderClient:
        def generate(self, prompt, purpose):
            calls["n"] += 1
            assert "- fact [E1]" not in prompt
            if calls["n"] == 1:
                return {"failed": False, "text": json.dumps({"action": "tool", "name": "get_account_summary", "args": {}})}
            return {"failed": False, "text": json.dumps({
                "action": "finish",
                "claims": ["- fact [E1]", "- model risk score 0.42 [E1]"],
                "assessment": "Risk score is 0.42 [E1], with uncertainty around intent.",
            })}

    res = agent_v2.run_agent(tb, PlaceholderClient(), max_steps=5)
    assert res["claims_kept"] == ["- model risk score 0.42 [E1]"]
    assert res["claims_rejected"] == ["- fact [E1]"]
    assert "self-transfers" in res["evidence"]["E2"]
    assert "mix-currency" in res["evidence"]["E2"]


def test_critic_ignores_exact_account_id_but_still_rejects_invented_numbers():
    ev = {"E1": "model risk score 0.42", "E2": "117 outgoing transfers"}
    acc = "12_800063D30"
    draft = (
        f"- Account {acc} has model risk score 0.42 [E1]\n"
        "- Account 12 has model risk score 0.42 [E1]\n"
        "- Account 99_800063D30 has model risk score 0.42 [E1]\n"
        f"- Account {acc} has 999 outgoing transfers [E2]\n"
        f"- Account {acc} has score 0.42 and 117 outgoing [E1][E2]"
    )
    keep, drop = agent.critic(draft, ev, account=acc)
    assert keep == [f"- Account {acc} has model risk score 0.42 [E1]"]
    assert len(drop) == 4


def test_assessment_accepts_comma_separated_and_adjacent_ids():
    df = _df()
    cutoff = 100.0
    df_cut = df.loc[df["ts"] <= cutoff]
    graph = agent.EdgeIndex.from_frame(df, cutoff)
    tb = agent_v2.ToolBox(df_cut, graph, "12_800063D30", 0.42, cutoff)
    calls = {"n": 0}

    class CommaAssessmentClient:
        def generate(self, prompt, purpose):
            calls["n"] += 1
            if calls["n"] == 1:
                return {"failed": False, "text": json.dumps({"action": "tool", "name": "get_account_summary", "args": {}})}
            return {"failed": False, "text": json.dumps({
                "action": "finish",
                "claims": ["- Account 12_800063D30 has model risk score 0.42 [E1]."],
                "assessment": "Uncertainty remains across outgoing and incoming patterns [E2, E3].",
            })}

    res = agent_v2.run_agent(tb, CommaAssessmentClient(), max_steps=5)
    assert res["failed"] is False
    assert res["claims_kept"] == ["- Account 12_800063D30 has model risk score 0.42 [E1]."]
