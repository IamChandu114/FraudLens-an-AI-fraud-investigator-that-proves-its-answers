# FraudLens

FraudLens ranks accounts for anti money laundering review from IBM's HI-Small transaction data. It combines a time-aware account classifier with an evidence-producing investigator. Reports show cited evidence and a separate model-score verdict; the language model does not set the verdict.

## Architecture

```mermaid
flowchart LR
  CSV["Past transactions"] --> Split["Temporal split"]
  Split --> Model["Random Forest account score"]
  CSV --> Tools["Counts, counterparties, cycle check, rules"]
  Model --> Report["Score-based verdict + report"]
  Tools --> Writer["LLM drafts cited claims"]
  Writer --> Critic["Code critic + LLM meaning critic"]
  Critic --> Report
  Memo["Untrusted memo"] --> Separate["Shown separately; excluded from LLM input"]
  Separate --> Report
```

The data and result artifacts referenced here are local and ignored by Git. The main classification results use `HI-Small_Trans.csv`; Phase 2's fresh `LI-Small_Trans.csv` evaluation was not performed because that file is absent.

## Results

| Stage | Status and result |
|---|---|
| Baseline classification | Done. On the HI-Small test window, no-graph PR-AUC `0.013530`; graph SCC `0.012609`; temporal graph `0.012551` (base rate `0.5428%`). |
| Phase 2 features and LightGBM | Done. Validation PR-AUC: RF no-graph `0.015419`, best Phase 2 `0.007281`; locked decision: keep RF no-graph. LI-Small: **not performed**. |
| Phase 3 investigator comparison | Done; 40 paired cases, 1/40 agent failures, human preference labels pending. Partial blinding: only `agent_v2` has the unverified Assessment section. |
| Critic stress test | Done. 200 constructed claims: code critic caught all wrong numbers/IDs and irrelevant rules, but none of the 40 semantic errors. LLM-judged arm caught all tested false claims and rejected none of the 100 true claims. |
| GraphRAG original | **Negative.** Across 20 cases, baseline had 4.15 kept claims/case and 0 failures; GraphRAG had 3.50 claims/case and 11/20 writer/critic failures. |
| GraphRAG locked follow-up | On 20 new pre-locked accounts: 4.30 claims/case without retrieval vs 7.00 with it; LLM judged 81/81 and 140/140 supported, with 0 rejections (one baseline critic parse failure left a case unjudged). Meets the locked claim-yield criterion on this sample. Total measured cost: `$0.023102`. |
| GNN | **Not run.** A GraphSAGE spec is recorded; no model result exists. |
| LoRA | **Not run.** A training/evaluation spec is recorded; no model result exists. |
| Safety | Done. 10 cases: no observed memo leaks or injection triggers and 10/10 score-verdict matches. The memo is removed from LLM input, so this tests input isolation, not model robustness. |

Sources: `results/metrics.json`, `phase2_lock.json`, `phase2_metrics.json`, `phase3_lock.json`, `phase3_eval.json`, `critic_stress.json`, `phase4_graphrag.json`, `phase4_followup_lock.json`, `phase4_graphrag_followup.json`, and `phase5_gnn.json` through `phase7_safety.json`.

## Failures and audit notes

- The original GraphRAG run is a negative result: adding retrieved graph context coincided with fewer kept claims and more writer/critic failures.
- The separate locked GraphRAG follow-up had the opposite outcome on 20 new accounts: 86 vs 140 kept claims, zero code rejections, and zero LLM-judged rejections. The sample is small and the two runs disagree; neither establishes a general GraphRAG effect.
- The original GraphRAG artifact records 10 writer-call failures and one additional critic failure, but omits retry and parse diagnostics. The added instrumentation showed, in the follow-up, 7 HTTP 429 retry errors (all recovered), 1 critic JSON parse error, 0 code exceptions, and 0 code-critic rejections. The old result does not preserve enough detail to classify that extra critic failure more precisely.
- The code critic validates evidence IDs and canonical numbers, not claim meaning. In the stress set it caught 0/40 semantic errors. The reported LLM critic rates are model judgments, not human-validated accuracy.
- Critic stress cases are programmatically constructed from existing evidence. This is a focused test, not a representative production sample.
- The safety result follows from excluding memo text from model inputs. It does not establish that a model can resist instructions it receives.
- Safety verdict fidelity is checked against the same deterministic score-to-verdict rule used by the app; it is not an independent verdict-quality measure.
- Phase 3's blind preference sheet still needs human labels. Critic stress labels also remain blank. Do not infer either human result from automated scores.
- GNN and LoRA are **not run**; their local tests check specs and skip behavior, not model quality. Colab notebooks are provided as evaluation starters, not results.
- The Colab files are [GraphSAGE](notebooks/fraudlens_gnn_colab.ipynb) and [LoRA](notebooks/fraudlens_lora_colab.ipynb); both need a suitable free GPU runtime and user-supplied access to the dataset/model.

## Limitations

- HI-Small results use one temporal split and can vary with library versions and machine settings. Account-level future-window labels are not directly comparable to transaction-level benchmark metrics.
- Amount sums combine currencies without conversion. The score threshold is not a calibrated probability.
- Static graph features do not encode event order; the cycle check is bounded to five time-ordered hops.
- Human claim labels elsewhere in `results/` came from one annotator on baseline outputs; inter-annotator agreement and post-fix human labels are unavailable.
- Gemini calls can be rate limited or time out. Cached evaluations and recorded costs are in the result JSON files.

## How to run

Python dependencies:

```bash
pip install -r requirements.txt
python -m pytest -q
```

Typical local commands (the evaluation scripts can call Gemini and incur cost):

```bash
python run.py                         # synthetic smoke test
python run.py HI-Small_Trans.csv      # baseline data run
python run_phase2.py                  # Phase 2 ablation, lock, and evaluation
python run_phase3.py                  # Phase 3 paired evaluation
python run_critic_stress.py           # critic stress evaluation
python run_graphrag.py                # GraphRAG comparison
python run_safety.py                  # safety evaluation
python run_gnn.py                     # records not-run unless required hardware exists
python run_lora.py                    # records not-run unless required hardware exists
python score_labels.py results/claim_labels.csv
```

The dataset is expected at `../data/HI-Small_Trans.csv` relative to this repository. Set `GEMINI_API_KEY` in the environment for live language-model runs; never place the key in source or result files. The result files are the record of prior runs; do not rerun paid evaluations just to reproduce this README.

## Out of scope and freeze

- No UI, production deployment, or operational AML decisions.
- No local GNN or LoRA training result; the Colab notebooks are optional paths for a later GPU environment.
- No LI-Small result until that dataset is supplied.
- No human-label result until the owner completes the Phase 3 and stress-test sheets.

Development is frozen after this final pass. Further changes or evaluations require reopening the project deliberately.

## AI-tool use

AI coding tools assisted with implementation, tests, evaluation scripts, and documentation. Dataset interpretation, result claims, and limitations should be reviewed by a human before use in an operational AML workflow.
