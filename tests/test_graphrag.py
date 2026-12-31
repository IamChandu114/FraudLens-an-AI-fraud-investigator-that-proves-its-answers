import json
import pandas as pd
from types import SimpleNamespace

from fraudlens import agent, graphrag, llm_eval
import run_graphrag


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


def test_connected_context_lists_only_positive_one_and_two_hop_transaction_counts():
    df = pd.DataFrame([
        (10.0, "target", "peer_0", 1.0, 0),
        (20.0, "peer_0", "leaf_0", 1.0, 0),
        (101.0, "target", "future_0", 1.0, 0),
    ], columns=["ts", "src", "dst", "amount", "label"])
    context = graphrag.connected_context(df, "target", cutoff=100, top_k=3)

    assert "peer_0 (1 tx)" in context
    assert "leaf_0 (1 tx via 1-hop)" in context
    assert "future_0" not in context
    assert "0 tx" not in context

    # Account-ID digits must not authorize an invented zero-transaction claim.
    kept, rejected = agent.critic("- peer_0 has 0 transactions [E5]", {"E5": context}, account="target")
    assert kept == []
    assert len(rejected) == 1


def test_graphrag_diagnostics_separate_api_parse_code_and_model_errors(monkeypatch):
    client = SimpleNamespace(failures=[])

    def fake_run_case(case, evidence, active_client):
        active_client.failures.extend([
            {"purpose": "writer", "status": 503, "error": "HTTP 503", "attempts": 2},
            {"purpose": "critic_parse", "status": None, "error": "unparseable critic JSON", "attempts": 1},
        ])
        return {
            "writer_failed": False,
            "critic_failed": True,
            "ablation": {"code": {"claims_rejected": 2}},
            "llm_judgments": {"rejected_count": 1},
        }

    monkeypatch.setattr(run_graphrag.llm_eval, "run_case", fake_run_case)
    result = run_graphrag.run_case_with_diagnostics({"account": "a"}, {}, client)

    assert len(result["diagnostics"]["api_errors"]) == 1
    assert len(result["diagnostics"]["parse_errors"]) == 1
    assert result["diagnostics"]["code_errors"] == []
    assert result["diagnostics"]["model_errors"] == {
        "code_rejected_claims": 2,
        "llm_judged_rejected_claims": 1,
    }


def test_graphrag_diagnostics_capture_code_exceptions(monkeypatch):
    monkeypatch.setattr(run_graphrag.llm_eval, "run_case", lambda *_: (_ for _ in ()).throw(ValueError("broken")))
    result = run_graphrag.run_case_with_diagnostics({"account": "a"}, {}, SimpleNamespace(failures=[]))
    assert result["diagnostics"]["code_errors"] == [{"type": "ValueError", "message": "broken"}]


def test_quality_measure_uses_normalized_rates_not_claim_totals():
    def case(draft, kept, rejected, supported, judged_rejected):
        return {
            "ablation": {
                "none": {"n_claims": draft},
                "code": {"n_claims": kept, "claims_rejected": rejected},
            },
            "llm_judgments": {"supported_count": supported, "rejected_count": judged_rejected, "missing_count": 0},
        }

    summary = {
        "without_graphrag": run_graphrag.quality_metrics([case(2, 1, 1, 1, 1)]),
        "with_graphrag": run_graphrag.quality_metrics([case(20, 10, 10, 10, 10)]),
    }
    assert summary["with_graphrag"]["drafted_claims"] == 10 * summary["without_graphrag"]["drafted_claims"]
    assert summary["with_graphrag"]["macro_llm_support_rate"] == summary["without_graphrag"]["macro_llm_support_rate"]
    assert run_graphrag.quality_decision(summary) == "meets_quality_measure"
