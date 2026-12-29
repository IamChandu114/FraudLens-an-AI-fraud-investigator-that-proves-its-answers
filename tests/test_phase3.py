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
