import pandas as pd
import pytest

import score_labels


def test_score_sheet_rejects_empty_supported_and_relevant(tmp_path):
    path = tmp_path / "blank.csv"
    pd.DataFrame([
        {"claim_id": "C000", "account": "a", "origin": "ibm", "stratum": "high_normal",
         "claim": "* fact [E1]", "evidence_id": "E1", "evidence": "fact",
         "supported": "", "relevant": ""},
    ]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="empty"):
        score_labels.score_sheet(str(path))


def test_score_sheet_scores_supported_relevant_joint_and_invalid(tmp_path):
    path = tmp_path / "filled.csv"
    pd.DataFrame([
        {"claim_id": "C000", "account": "a", "origin": "ibm", "stratum": "high_normal",
         "claim": "* c0 [E1]", "evidence_id": "E1", "evidence": "c0",
         "supported": "yes", "relevant": "1"},
        {"claim_id": "C001", "account": "a", "origin": "ibm", "stratum": "high_normal",
         "claim": "* c1 [E2]", "evidence_id": "E2", "evidence": "c1",
         "supported": "no", "relevant": "relevant"},
        {"claim_id": "C002", "account": "b", "origin": "ibm", "stratum": "low_normal",
         "claim": "* c2 [E3]", "evidence_id": "E3", "evidence": "c2",
         "supported": "1", "relevant": "0"},
        {"claim_id": "C003", "account": "b", "origin": "ibm", "stratum": "low_normal",
         "claim": "* c3 [E4]", "evidence_id": "E4", "evidence": "c3",
         "supported": "maybe", "relevant": ""},
    ]).to_csv(path, index=False)
    res = score_labels.score_sheet(str(path))
    assert res["n_rows"] == 4
    assert res["supported"]["n_labeled"] == 3
    assert res["supported"]["n_invalid"] == 1
    assert res["supported"]["n_yes"] == 2
    assert res["supported"]["n_no"] == 1
    assert res["relevant"]["n_labeled"] == 3
    assert res["relevant"]["n_blank"] == 1
    assert res["relevant"]["n_yes"] == 2
    assert res["relevant"]["n_no"] == 1
    assert res["joint"]["n_both_labeled"] == 3
    assert res["joint"]["n_both_yes"] == 1


def test_score_sheet_computes_critic_agreement_from_eval_json(tmp_path):
    import json

    csv_path = tmp_path / "claims.csv"
    pd.DataFrame([
        {"claim_id": "C000", "account": "a", "origin": "ibm", "stratum": "high_normal",
         "claim": "* keep [E1]", "evidence_id": "E1", "evidence": "keep",
         "supported": "1", "relevant": "1"},
        {"claim_id": "C001", "account": "a", "origin": "ibm", "stratum": "high_normal",
         "claim": "* drop [E2]", "evidence_id": "E2", "evidence": "drop",
         "supported": "0", "relevant": "0"},
    ]).to_csv(csv_path, index=False)
    eval_path = tmp_path / "eval.json"
    eval_path.write_text(json.dumps({
        "cases": [{
            "account": "a",
            "origin": "ibm",
            "claims": {
                "none": ["* keep [E1]", "* drop [E2]"],
                "code": ["* keep [E1]", "* drop [E2]"],
                "code_llm": ["* keep [E1]"],
            },
        }],
    }), encoding="utf-8")
    res = score_labels.score_sheet(str(csv_path), eval_path=str(eval_path))
    assert res["critic_agreement"]["code"] == {"n_matched": 2, "n_agree": 1, "accuracy": 0.5}
    assert res["critic_agreement"]["code_llm"] == {"n_matched": 2, "n_agree": 2, "accuracy": 1.0}
