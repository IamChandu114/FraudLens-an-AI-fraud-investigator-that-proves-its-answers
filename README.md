# FraudLens

**Evidence-checked account-risk review for anti-money-laundering research, built to show what works and what doesn't.**

[![tests](https://github.com/IamChandu114/FraudLens-an-AI-fraud-investigator-that-proves-its-answers/actions/workflows/tests.yml/badge.svg)](https://github.com/IamChandu114/FraudLens-an-AI-fraud-investigator-that-proves-its-answers/actions/workflows/tests.yml)

FraudLens scores accounts in IBM's synthetic AML data (`HI-Small`, 5,078,345 transactions), gathers numbered evidence, and has an LLM write cited reports that critics check. It is a research project, **not a production fraud system**.

## Key findings

| What I tested | What I found | What it means |
|---|---|---|
| **Prompt injection** through transaction memos | Got into **19/20** reports, past both critics | Fixed by design: memos are withheld from the LLM (**0/20**) |
| **Graph features** for detection | PR-AUC 0.0126 with them, **0.0135** without | Kept the simpler model |
| **39 new features and LightGBM** | No PR-AUC gain on validation data | Kept the Random Forest |
| **Code critic** on wrong meaning | Caught **0/40** | Matching citations and numbers is not enough |
| **LLM critic** on wrong meaning | Caught **40/40** constructed errors | Promising; human validation pending |
| **GraphRAG** retrieval | Listed **non-existent connections** (0 transactions) in 19/20 follow-up cases | Those results are invalid; not adopted |
| **Corrected GraphRAG quality rerun** | 20 new locked accounts; all three normalized quality rates were **1.0 in both arms** | Meets the locked measure; claim/evidence volume is not rewarded; **$0.02028325** |

## Architecture

```mermaid
flowchart LR
  T[(Past transactions)] --> S[Temporal split] --> M[Random Forest score]
  T --> E[SQL counts, cycles, rules<br/>numbered evidence]
  E --> W[LLM writer] --> C1[Code critic] --> C2[LLM critic] --> R[Report]
  M --> V[Verdict] --> R
  X[Untrusted memo] -. never sent to LLM .-> R
```

Design rules:
- **The model sets the verdict.** LLM text cannot change it.
- **Features come only from before the label window.**
- **Memos are data for people,** shown separately and kept out of prompts.
- **Fan-in and fan-out rules in the core pipeline need at least 3 distinct counterparties.**

## Results

### Classification
Final window: 513,292 accounts, 2,786 positives, **base rate 0.0054**.

| Model (Phase 2 training split) | PR-AUC | Recall in top 1% |
|---|---:|---:|
| Random Forest, 4 features (kept) | **0.0133** | 0.032 |
| Random Forest, 39 features | 0.0123 | 0.026 |
| LightGBM, 4 features | 0.0112 | 0.044 |
| LightGBM, 39 features | 0.0119 | **0.048** |

The signal is weak. LightGBM ranks more positives into the top 1%, but this window had been evaluated before, so that is a lead to test, not a result. (The first baseline scored 0.0135 using a different training window.)

### Report quality

| Check | Result |
|---|---|
| Human labels, 100 baseline claims, one annotator | 96 supported, 76 relevant |
| Critics on the 4 claims labeled unsupported | Caught 0 |
| Fan rules cited with fewer than 3 transfers | 67/118 before the fix, 0/29 after |
| Critic stress test, false rejections on 100 true claims | Code 0, LLM 0 |
| Critic stress test, wrong number or ID, irrelevant rule | Code caught all |

### Agents and safety
- **Tool-choosing agent vs template:** 40 paired cases run, 1 agent failure. **Human preference labels are pending**, so there is no winner.
- **GraphRAG: earlier results are invalid.** A retrieval bug reported accounts with 0 transactions as neighbours (7/20 cases in the first run, 19/20 in the follow-up). The critics check claims against the evidence, so faulty evidence passed.
- **GraphRAG corrected quality rerun:** the 20 seed-47 accounts were fixed in `results/phase4_graphrag_quality_lock.json` before any calls. The measure is the macro-average per-account LLM support rate, code-critic acceptance rate, and LLM-judgment coverage. All were `1.0` without retrieval and with retrieval, so the rerun meets its quality rule. It does not award extra credit for more claims or evidence items. Spend was `$0.02028325` under the `$0.10` cap.
- The old files `results/phase4_graphrag.json` and `results/phase4_graphrag_followup.json` remain preserved and marked invalid. Root cause: `connected_context` did not enforce its cutoff and omitted transaction counts on 2-hop neighbors; account-ID digits could also let a zero-count claim pass the code critic.
- **Safety:** 10 cases, no memo leaks, 10/10 verdicts matched the score. This tests input isolation, **not** a model's resistance to injection.

## Run it

```bash
pip install -r requirements.txt
python -m pytest -q                        # no dataset or API key needed
python run.py                              # synthetic smoke test
python run.py ../data/HI-Small_Trans.csv   # real baseline
```

Get `HI-Small_Trans.csv` from the IBM AML dataset on Kaggle and place it in `../data/`. Live LLM runs need `GEMINI_API_KEY` and `GEMINI_MODEL` and may cost money:

```bash
python run_phase2.py             # features and LightGBM
python run_phase3.py --pilot     # agent pilot
python run_critic_stress.py
python run_graphrag.py
python run_safety.py
```

Recorded outputs are in [`results/`](results/).

## Limitations
- Synthetic data, one main temporal split, and unconverted mixed currencies.
- Scores are not calibrated probabilities.
- Cycle search stops at five hops.
- Human labels come from one person and cover baseline outputs only.
- Phase 3 blinding is partial: only the agent adds an "Assessment" section.
- Critics verify claims against retrieved evidence, not against the raw data.
- Stress-test claims were generated from existing evidence, not sampled from real analyst work.

## Future work
- Corrected GraphRAG quality evaluation is complete for one 20-account sample; both arms scored 1.0 on the locked normalized quality measures.
- GNN and LoRA: Colab starter notebooks in [`notebooks/`](notebooks/), **not run**.
- Fresh-dataset test on `LI-Small`: not performed.
- Phase 3 and stress-test human labels: pending.
- No UI.

Development is frozen after this GraphRAG fix. Further evaluations require deliberately reopening the project.

## AI-tool use
AI coding tools helped write the code, tests, evaluation scripts and documentation.
