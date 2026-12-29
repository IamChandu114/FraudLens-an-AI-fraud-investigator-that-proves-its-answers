import json
import run_gnn


def test_gnn_spec_and_not_run_when_deps_missing(tmp_path, monkeypatch):
    spec = run_gnn.build_sage_spec()
    assert "strictly past edges" in spec["edge_index"]
    assert spec["baselines"]["rf_no_graph_pr_auc"] == 0.013530
    out_file = tmp_path / "phase5_gnn.json"
    monkeypatch.setattr(run_gnn, "OUT_PATH", str(out_file))
    monkeypatch.setattr(run_gnn, "RESULTS", str(tmp_path))
    monkeypatch.setattr(run_gnn, "check_environment", lambda: {"torch": False, "torch_geometric": False, "cuda_gpu": False})
    run_gnn.main()
    data = json.loads(out_file.read_text(encoding="utf-8"))
    assert data["status"] == "not run"
    assert data["results"] is None
