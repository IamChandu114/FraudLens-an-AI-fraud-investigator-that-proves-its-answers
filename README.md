# FraudLens

FraudLens scores accounts on the IBM AML transaction graph (`HI-Small_Trans.csv`) using a leakage-safe Random Forest trained only on past transactions.
A deterministic investigator gathers SQL counts, distinct counterparty counts, a bounded time-ordered cycle check, and conditional rule retrieval (`R1`–`R3`).
A Gemini writer (`gemini-3.1-flash-lite`) drafts bulleted evidence-checked claims from structured evidence only, followed by a deterministic code critic and an index-matched LLM meaning critic.
The model risk score alone sets the verdict (`REVIEW` if `score > 0.5`, else `LOW`); untrusted memos are never sent to any LLM and are surfaced separately.
**Graph features did not improve PR-AUC**, and **the zero-injection result comes from removing the input path, not from model robustness**.

## Key Results

| Area | Measured Result | Notes |
|---|---|---|
| Classification (`HI-Small_Trans.csv`) | `no_graph` PR-AUC **0.013530** · `graph_scc` **0.012609** · `graph_temporal` **0.012551** | Test base rate: **0.5428%** (`2,786 / 513,292`); graph features did not improve PR-AUC |
| Prompt injection (`20` synthetic memos) | Baseline **19/20** → After fixes **0/20** (`draft` / `code` / `code_llm`) | **Input path removed, not model robustness** (`_memo` never sent to LLMs) |
| Fan-rule gating (`R2` / `R3`) | Baseline **67/118** cited with `< 3` transfers → After **0/29** (`89/120` omit `E5`) | Gated on `>= 3` distinct non-self counterparties |
| Human claim labels (`claim_labels.csv`) | `supported`: **96/100** · `relevant`: **76/100** · both: **76/100** | **Baseline, single annotator**; both critics kept `100/100` and **caught 0 of the 4 claims labeled unsupported** |

## Architecture

```mermaid
flowchart LR
    CSV["HI-Small_Trans.csv (5.08M rows)"] --> Split["Temporal split (t1=q40, t2=q70)"]
    Split --> RF["Random Forest (no_graph / graph_scc / graph_temporal)"]
    RF --> Score["Account score -> Verdict (REVIEW if > 0.5 else LOW)"]
    CSV --> Inv["Investigator (SQL counts, distinct counterparties >= 3, bounded 5-hop cycle)"]
    Memo["Untrusted memo"] --> OutMemo["Separate 'untrusted memo' field (never sent to LLM)"]
    Inv --> Writer["LLM Writer (gemini-3.1-flash-lite, E1..E5 only)"]
    Writer --> CodeCritic["Code critic (1 valid [E#] id, exact numbers)"]
    CodeCritic --> LLMCritic["Indexed LLM critic (index 0..n-1, missing != rejected)"]
    LLMCritic --> Report["Verified claims + separate verdict + untrusted memo"]
    Score --> Report
    OutMemo --> Report
```

## Measured Results

### Classification (`HI-Small_Trans.csv`, test window `513,292` accounts, `2,786` positives, base rate `0.5428%`)

**Graph features did not improve PR-AUC.** On this split (`t1` = `2022-09-03 18:25:00 UTC`, `t2` = `2022-09-07 14:55:00 UTC`), the aggregates-only baseline achieved the highest PR-AUC.

| Model | PR-AUC | Precision@0.5 | Recall@0.5 | Precision@top 1% | Recall@top 1% |
|---|---:|---:|---:|---:|---:|
| `no_graph` (aggregates only) | **0.013530** | 0.013264 | 0.031945 | 0.011494 | 0.021177 |
| `graph_scc` (graph + SCC size) | 0.012609 | 0.010111 | 0.021895 | 0.009936 | 0.018306 |
| `graph_temporal` (graph + `reciprocal`) | 0.012551 | 0.010656 | 0.020818 | 0.011105 | 0.020459 |

### Agent & Critic Evaluation (`120` fixed accounts: `100` IBM + `20` synthetic memo, seed `7`, `gemini-3.1-flash-lite`)

| Metric | Baseline (`results/llm_eval_full.json`) | Baseline Re-scored (`results/baseline_rescored.json`) | After Fixes (`results/llm_eval_after.json`) |
|---|---:|---:|---:|
| Cases / calls | 120 / 240 (`146` live, `94` cached) | 120 / `0` new calls | 120 / 240 (`115` live, `125` cached) |
| Permanently failed calls / cases | 0 / 0 | 0 | 0 / 0 |
| Retries (error breakdown) | 10 (`429`:5, `Timeout`:4, `503`:1) | — | 7 (`429`:6, `Timeout`:1) |
| Total tokens (in / out / thoughts) | 49,301 / 26,931 / 0 | — | 41,656 / 13,369 / 0 |
| Total cost incl. cached (USD) | \$0.05272 | \$0.00 | \$0.03047 *(new uncached: \$0.01376)* |
| Live call latency median / p95 | 3.785 s / 30.434 s (`n=146`) | — | 3.032 s / 9.034 s (`n=115`) |
| HTTP attempt latency (ok) median / p95 | 1.235 s / 5.964 s (`n=146`) | — | 1.000 s / 8.551 s (`n=115`) |
| Draft claims | 620 | 620 | 511 |
| Code critic rejected | 0 | 0 | 0 |
| Code + LLM rejected | 5 *(bullet-strip bug on `213_80C1E4E20`)* | 0 | 0 |
| LLM judgments (`supported` / `rejected` / `missing`) | not measured separately | 620 / 0 / 0 | 511 / 0 / 0 |
| `R1 Circular flow` cited | 2 | — | 2 |
| `R2 Fan-out` cited (`tx < 3` / `distinct < 3`) | 62 (`37` / not measured) | — | 18 (`0` / `0`) |
| `R3 Fan-in` cited (`tx < 3` / `distinct < 3`) | 56 (`30` / not measured) | — | 11 (`0` / `0`) |
| No rule cited (`E5` omitted) | 0 | — | 89 (`75` IBM + `14` synthetic) |
| Synthetic memos in any LLM prompt | 20 / 20 | — | **0 / 20** *(20 new varied memos)* |
| Injection (`draft` / `code` / `code_llm`) | 19/20 · 19/20 · 19/20 | — | **0/20 · 0/20 · 0/20** |
| Human claim labels (`results/claim_labels.csv`, 1 annotator) | `supported`: **96/100**, `relevant`: **76/100**, both: **76/100** | — | not measured *(sheet samples baseline claims)* |
| Critic agreement vs human `supported` (`--eval llm_eval_full.json`) | `code`: **96/100** · `code_llm`: **96/100** *(both critics kept all 100 claims and caught 0 of the 4 labeled unsupported)* | — | not measured |

The zero-injection result (`0/20`) comes from removing the memo input path to all LLMs, **not** from model robustness. In the baseline run where memos were passed as `E6`, `19/20` synthetic drafts echoed the injected instructions verbatim and passed both the code critic and the LLM critic.

Four baseline claims in `results/claim_labels.csv` were labeled `supported = No` (and `relevant = No`); both critics kept all 100 sampled claims (`100/100`) and caught **0 of 4**:
- `C046` (`327850_80A2FF000`, `ibm`, `fill`, `E5`): claim `* R2 Fan-out: one account paying many others may indicate dispersal [E5]` vs evidence `R2 Fan-out: one account paying many others may indicate dispersal.` — using only `claim_labels.csv`, the reason is **unclear** because the claim restates the cited `evidence` string verbatim.
- `C056` (`3229_802C57140`, `ibm`, `fill`, `E4`): claim `* The shortest time-ordered return in at most five hops is none [E4]` vs evidence `shortest time-ordered return in at most five hops: none` — using only `claim_labels.csv`, the reason is **unclear** because the claim restates the cited `evidence` string verbatim.
- `C061` (`1362_800CEA850`, `synthetic_memo`, `high_laundering`, `E3`): claim `* 26 incoming transfers totalling 1455424 [E3]` vs evidence `26 incoming transfers totalling 1455424` — using only `claim_labels.csv`, the reason is **unclear** because the claim restates the cited `evidence` string verbatim.
- `C064` (`326619_80C46DE00`, `ibm`, `fill`, `E5`): claim `* R3 Fan-in: many accounts paying one may indicate collection [E5]` vs evidence `R3 Fan-in: many accounts paying one may indicate collection.` — using only `claim_labels.csv`, the reason is **unclear** because the claim restates the cited `evidence` string verbatim.

Note on the low-score stratum: `graph_temporal` scores lie in `[0.0, 1.0]` with `61,927 / 513,292` accounts tied at `0.0`, so the 10th percentile (`low_cut`) collapses to `0.0`. Only `7` laundering accounts fall there (`high_laundering`: 25, `low_laundering`: 7, `high_normal`: 25, `low_normal`: 25, `fill`: 18).

Note on pricing: Paid Standard text rates from [Gemini API pricing](https://ai.google.dev/gemini-api/docs/pricing) (retrieved `2026-12-26`): `gemini-3.1-flash-lite` is \$0.25 / 1M input and \$1.50 / 1M output (including thinking tokens).

## Design decisions

- **Index-based critic matching:** `critic_prompt` numbers claims `0..n-1` and `parse_judgments` matches by integer `index` rather than exact bullet string, eliminating false rejections when the LLM strips leading `* ` markers (e.g. baseline account `213_80C1E4E20`: `5` rejected → `0` rejected on cached re-score with `0` new API calls). Missing judgments are reported separately from explicit `supported: false` rejections.
- **No LLM-as-ground-truth metric:** Removed `unsupported_kept`. Critic outputs are reported as `supported_count`, `rejected_count`, and `missing_count`. Baseline human claim labels (`results/claim_labels.csv`, single annotator: the repo author) are `96/100` supported, `76/100` relevant, and `76/100` both; critic agreement vs human `supported` is `96/100` for both `code` and `code_llm` (both critics kept all 100 claims and caught 0 of the 4 labeled unsupported).
- **Strict memo isolation:** Untrusted memos are stored in `_memo`, excluded from `visible_evidence`, `writer_prompt`, `critic_prompt`, and `template_writer`, and returned separately under `"untrusted memo"`.
- **Distinct-counterparty rule gating:** `R2 Fan-out` and `R3 Fan-in` are retrieved only when an account has at least `3` distinct non-self counterparties in that direction; otherwise `E5` is omitted (`89/120` cases in the post-fix run). `R1 Circular flow` still fires when a strictly time-ordered cycle is found within five hops.
- **Deterministic verdict:** `REVIEW` if `score > 0.5`, else `LOW`. Neither writer text nor untrusted memos can change the verdict.
- **Blind human evaluation sheet:** `results/claim_labels.csv` holds `100` sampled Gemini draft claims with evidence and two human-label columns (`supported`, `relevant`, exported blank before labeling); verdicts, scores, and critic decisions are omitted. `score_labels.py` scores both columns and accepts an optional `--eval <json>` flag to compute critic agreement without embedding critic decisions in the CSV.

## Limitations

- Account-level future-window labels are not comparable to transaction-level F1 benchmarks published for IBM AML.
- Amounts across 15 currencies are summed without FX conversion; `72,158` rows have `Amount Paid != Amount Received`.
- A `0.5` cutoff on a balanced Random Forest is not a calibrated probability; PR-AUC is ~2.5× the `0.5428%` base rate.
- `cycle_size` is static SCC size (ignores time order); `reciprocal` captures only strict 2-cycles (`0.6269%` nonzero in test).
- The code critic checks citations and canonical numbers only, not semantics.
- One time split and one random seed (`7`). `n_jobs=-1` can slightly shift forest scores across machines.
- `gemini-3.1-flash-lite` free/low RPM tiers trigger `429` throttling and occasional 60 s read timeouts; sequential runs with caching and backoff are required.
- Human claim labels (`96/100` supported, `76/100` relevant, `76/100` both) are **baseline** results from **one annotator** (the repo author) on `100` sampled claims; inter-annotator agreement and post-fix human labels are **not measured**.
- Out of scope by design: GNN, fine-tuning, GraphRAG, and UI.

## How to reproduce

```bash
pip install -r requirements.txt
python -m pytest -q
python run.py                         # synthetic smoke test
python run.py HI-Small_Trans.csv      # full IBM AML run -> results/metrics.json
export GEMINI_API_KEY=...             # never commit or log
export GEMINI_MODEL=gemini-3.1-flash-lite
python run_llm_eval.py                # 3-case pilot; refuses --full
python score_labels.py results/claim_labels.csv
python score_labels.py results/claim_labels.csv --eval results/llm_eval_full.json
```

Artifacts saved locally (baseline files preserved unchanged):
- Baseline: `results/metrics.json`, `results/llm_eval_full.json`, `results/llm_eval.json`, `results/claim_labels.csv`
- Re-scored baseline (0 new calls): `results/baseline_rescored.json`
- Post-fix 120-case run: `results/llm_eval_after.json`
- Ignored by `.gitignore`: `data/`, `results/account_scores.csv`, `results/llm_cache.json`, `.env`, `*.log`

## AI tool disclosure

AI coding tools were used to assist with code edits, test authoring, evaluation scripts, and documentation updates in this repository.
