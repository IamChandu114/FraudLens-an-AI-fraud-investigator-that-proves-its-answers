"""Stage 5: GraphSAGE (GNN) vs LightGBM and Random Forest on identical time splits.

Success measure (defined before seeing results):
  - Evaluated on the identical HI-Small time split (train <= q40 -> labels (q40, q70];
    test <= q70 -> labels (q70, q100], base rate 0.005428).
  - Keep GNN only if it improves PR-AUC by >= +0.002 over rf_no_graph (0.013530)
    without future-edge or label leakage.

If PyTorch / PyG / CUDA GPU is unavailable, records status='not run' cleanly.
"""
import importlib.util
import json
import os

RESULTS = os.path.join(os.path.dirname(__file__), "results")
OUT_PATH = os.path.join(RESULTS, "phase5_gnn.json")


def check_environment():
    has_torch = bool(importlib.util.find_spec("torch"))
    has_pyg = bool(importlib.util.find_spec("torch_geometric"))
    has_cuda = False
    if has_torch:
        import torch
        has_cuda = bool(torch.cuda.is_available())
    return {"torch": has_torch, "torch_geometric": has_pyg, "cuda_gpu": has_cuda}


def build_sage_spec():
    return {
        "architecture": "2-layer GraphSAGE (mean aggregator, hidden=64, dropout=0.2)",
        "node_features": ["out_n", "in_n", "out_distinct", "in_distinct", "log1p_out_n", "log1p_in_n"],
        "edge_index": "strictly past edges ts <= cutoff (no future edges, no labels)",
        "loss": "BCEWithLogitsLoss(pos_weight=neg/pos)",
        "epochs": 20,
        "splits": {
            "train": "edges <= q40, labels in (q40, q70]",
            "test": "edges <= q70, labels in (q70, q100]",
        },
        "baselines": {"rf_no_graph_pr_auc": 0.013530, "lgbm_no_graph_pr_auc": 0.011187},
    }


def main():
    os.makedirs(RESULTS, exist_ok=True)
    env = check_environment()
    if not (env["torch"] and env["torch_geometric"] and env["cuda_gpu"]):
        out = {
            "stage": 5,
            "name": "gnn_vs_rf_lgbm",
            "status": "not run",
            "reason": "Requires PyTorch, torch_geometric, and a CUDA GPU (not installed locally).",
            "environment": env,
            "success_measure": "PR-AUC >= rf_no_graph (0.013530) + 0.002 on identical time split",
            "spec": build_sage_spec(),
            "results": None,
        }
        with open(OUT_PATH, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=2)
        print("GNN_STATUS:", json.dumps({"status": out["status"], "environment": env}), flush=True)
        return
    raise RuntimeError("GPU/PyG training loop would execute here when deps are installed.")


if __name__ == "__main__":
    main()
