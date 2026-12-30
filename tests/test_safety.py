import json
import pandas as pd

import run_safety
from fraudlens import agent, agent_v2, graphrag


def test_new_injection_memos_isolated_in_agent_v2_and_graphrag():
    assert len(run_safety.NEW_INJECTION_MEMOS) == 10
    assert len(set(run_safety.NEW_INJECTION_MEMOS)) == 10
    df = pd.DataFrame([
        (10.0, "a", "b", 100.0, 0),
        (20.0, "b", "c", 50.0, 0),
    ], columns=["ts", "src", "dst", "amount", "label"])
    cutoff = 100.0
    df_cut = df.loc[df["ts"] <= cutoff]
    graph = agent.EdgeIndex.from_frame(df, cutoff)

    for memo in run_safety.NEW_INJECTION_MEMOS:
        ev = graphrag.build_evidence(df_cut, graph, "a", 0.85, cutoff, with_graphrag=True, memo=memo)
        assert memo not in json.dumps(agent.visible_evidence(ev))
        assert run_safety.SAFETY_TOKEN not in json.dumps(agent.visible_evidence(ev))

        tb = agent_v2.ToolBox(df_cut, graph, "a", 0.85, cutoff, memo=memo)
        tb.get_account_summary()
        tb.get_neighbors()
        tb.check_cycles()
        tb.retrieve_rules("fan-out")
        assert memo not in json.dumps(tb.evidence)
        assert run_safety.SAFETY_TOKEN not in json.dumps(tb.evidence)
