import json
import pandas as pd

import run_critic_stress
from fraudlens import agent


def test_build_stress_dataset_counts_and_code_critic_baseline():
    cases = []
    for i in range(100):
        cases.append({
            "account": f"10_ACC{i}",
            "origin": "ibm",
            "evidence": {
                "E1": "model risk score 0.42",
                "E2": f"{i + 1} outgoing transfers across 1 non-self counterparties",
                "E3": "0 incoming transfers across 0 non-self counterparties",
                "E4": "shortest time-ordered return in at most five hops: none",
                "E5": "R2 Fan-out: one account paying many others may indicate dispersal.",
            },
        })
    rows = run_critic_stress.build_stress_dataset(cases, seed=42)
    assert len(rows) == 200
    assert sum(1 for r in rows if r["is_true"]) == 100
    assert sum(1 for r in rows if not r["is_true"]) == 100
    for et in ("wrong_number", "wrong_id", "reversed_meaning", "unsupported_conclusion", "irrelevant_rule"):
        assert sum(1 for r in rows if r["error_type"] == et) == 20

    # Code critic catches 100% of wrong_number and wrong_id, 0% false rejection on true
    for r in rows:
        kept, _ = agent.critic(r["claim"], r["evidence"], account=r["account"])
        if r["is_true"]:
            assert len(kept) == 1
        elif r["error_type"] in ("wrong_number", "wrong_id"):
            assert len(kept) == 0
