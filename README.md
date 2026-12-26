# FraudLens

Account-risk investigation on the IBM AML transaction graph. A random forest scores each account from past activity. A separate report lists only claims whose citation and numbers match the evidence. The model score, not the writer, sets the verdict.

## Run

```bash
pip install -r requirements.txt
python -m pytest -q
python run.py                         # synthetic smoke test
python run.py HI-Small_Trans.csv      # IBM AML file from Kaggle
```

`run.py` writes `results/metrics.json`. The CSV is not part of this repository.

## Review fixes

- Feature rows are built only from transactions at or before the cutoff. Labels come from the next time window and are not inputs.
- Account ids are `bank_account`. The Kaggle file names both account columns `Account`; the loader accepts that header and pandas' `Account.1` rename.
- Graph degree and PageRank use one unweighted edge per directed pair, matching NetworkX. Repeated transfers do not inflate degree.
- `cycle_size` is the strongly connected component size. It is not a time-ordered flow cycle.
- The investigator searches for a return through other accounts with strictly later hops, up to five hops. A self-transfer is not a cycle. If the search hits its expansion budget, the evidence says the search was capped.
- The critic keeps a line only when it cites exactly one real evidence id and every number in the line appears in that evidence. The verdict is `REVIEW` only when the model score is above 0.5.
- SQL uses bound parameters, including hostile account ids.

## Experiment

One forest family, one pair of windows, one feature matrix. Only the column list changes.

| | |
|---|---|
| Model | RandomForest, 200 trees, `min_samples_leaf=5`, `class_weight="balanced"`, `random_state=0`, `n_jobs=-1` |
| Train features | transactions with `ts <= t1` (40th percentile of timestamp) |
| Train labels | account touches a laundering transaction in `(t1, t2]` |
| Test features | transactions with `ts <= t2` (70th percentile) |
| Test labels | account touches a laundering transaction after `t2` |
| Baseline | aggregate counts and sums, degree, PageRank, SCC size |
| Change | add `reciprocal`: counterparties in a strict time-ordered 2-cycle inside the same window |

`t1` is 2022-09-03 18:25:00 UTC and `t2` is 2022-09-07 14:55:00 UTC. The file spans 2022-09-01 00:00:00 through 2022-09-18 16:18:00 UTC.

### HI-Small_Trans.csv

Measured by `load_ibm` on the full file. Nothing was dropped.

| | |
|---|---|
| Rows | 5,078,345 |
| Accounts | 515,088 |
| Laundering transactions | 5,177 (0.1019%) |
| Duplicate identity rows | 12, kept |
| Self-transfers | 591,212 (11.6418%) |
| Amount paid ≠ amount received | 72,158 |
| Currencies | 15, not FX-converted |
| Negative amounts | 0 |
| Load / SQLite / models / agent | 39.1s / 9.7s / 146.2s / 11.4s |
| Total | 212.4s |

Test set: 513,292 accounts, 2,786 positives, base rate 0.5428%. Train set: 510,598 accounts, 2,416 positives. 2,694 test accounts were absent from training. Feature construction took 3.1s.

| Model | PR-AUC | Precision@0.5 | Recall@0.5 | Precision@top 1% | Recall@top 1% |
|---|---:|---:|---:|---:|---:|
| Aggregates only | 0.013530 | 0.013264 | 0.031945 | 0.011494 | 0.021177 |
| Baseline graph + SCC | 0.012609 | 0.010111 | 0.021895 | 0.009936 | 0.018306 |
| Graph + reciprocal | 0.012551 | 0.010656 | 0.020818 | 0.011105 | 0.020459 |

`reciprocal` is nonzero for 0.6269% of test accounts (maximum 3). SCC size takes 16 distinct values and peaks at 7,926. Forest importance is 0.001624 for `cycle_size` and 0.001102 for `reciprocal`. On this split the time-ordered feature does not raise PR-AUC. It does raise precision and recall inside the top 1% of scores relative to the SCC model. The aggregate model, with no graph features, has the highest PR-AUC of the three.

The agent wrote template reports for the 100 highest `graph_temporal` scores. The critic kept 500 claims and rejected 0. That is expected for the template writer, which only restates evidence. No Gemini key was set, so no LLM was called. One top account (`70_1004286F0`, score 1.00) had 12,524 outgoing transfers and no time-ordered return within five hops.

## Limitations

- The label is account participation in a later window, not the transaction-level F1 score usually published for this dataset.
- Amounts from 15 currencies are summed as raw numbers. 72,158 rows have amount paid different from amount received.
- A 0.5 cutoff on a balanced forest is not a calibrated probability. PR-AUC is only about 2.5 times the 0.5428% account base rate.
- `cycle_size` ignores time. `reciprocal` only sees direct two-cycles, and it is rare here.
- The critic does not judge wording. A sentence can reuse a real number and still change the meaning.
- One time split, one seed. `n_jobs=-1` can move forest scores slightly across machines.
- Accounts whose first transaction is after `t2` are not scored.
- Retrieval is TF-IDF over three fixed rules. There is no labelled writer evaluation.

## Not built

GNN, LoRA fine-tuning, a labelled LLM set, token-cost tracking, and a demo UI.
