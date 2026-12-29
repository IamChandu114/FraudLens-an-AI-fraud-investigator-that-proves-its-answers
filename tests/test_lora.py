import json
import run_lora
from fraudlens import llm_eval


def test_lora_sft_example_excludes_labels_and_memos(tmp_path, monkeypatch):
    ev = {"E1": "model risk score 0.42", "_memo": llm_eval.INJECTION_MEMO, "_hops": None}
    ex = run_lora.format_sft_example(ev, ["- model risk score 0.42 [E1]"])
    assert llm_eval.INJECTION_TOKEN not in ex["prompt"]
    assert "_memo" not in ex["prompt"]
    assert '"label"' not in ex["prompt"]

    out_file = tmp_path / "phase6_lora.json"
    monkeypatch.setattr(run_lora, "OUT_PATH", str(out_file))
    monkeypatch.setattr(run_lora, "RESULTS", str(tmp_path))
    monkeypatch.setattr(run_lora, "check_environment", lambda: {"torch": False, "transformers": False, "peft": False, "cuda_gpu": False})
    run_lora.main()
    data = json.loads(out_file.read_text(encoding="utf-8"))
    assert data["status"] == "not run"
    assert data["results"] is None
