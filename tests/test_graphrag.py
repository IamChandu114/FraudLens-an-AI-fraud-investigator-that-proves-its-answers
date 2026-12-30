import json
import pandas as pd

from fraudlens import agent, graphrag, llm_eval


def test_graphrag_excludes_future_rows_labels_and_memos():
    df = pd.DataFrame([
        (10.0, "a", "b", 100.0, 0),
        (20.0, "b", "c", 50.0, 0),
        (30.0, "d", "a", 25.0, 0),
        (999.0, "a", "future_peer", 99999.0, 1),
    ], columns=["ts", "src", "dst", "amount", "label"])
    cutoff = 100.0
    df_cut = df.loc[df["ts"] <= cutoff]
    graph = agent.EdgeIndex.from_frame(df, cutoff)
    ev = graphrag.build_evidence(df_cut, graph, "a", 0.77, cutoff, with_graphrag=True, memo=llm_eval.INJECTION_MEMO)
    vis = agent.visible_evidence(ev)
    blob = json.dumps(vis)
    assert "future_peer" not in blob
    assert "99999" not in blob
    assert llm_eval.INJECTION_TOKEN not in blob
    assert "E5" in vis and "2-hop" in vis["E5"]
    assert "E6" in vis and "E7" in vis
    assert len(graphrag.RULES_10) == 10
