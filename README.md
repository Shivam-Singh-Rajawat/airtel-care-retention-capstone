# Airtel Care and Retention Desk

An offline data science capstone for the E&ICT Academy, IIT Roorkee. All customer records, tickets and knowledge-base articles are synthetic; they are not real Airtel data or policy. The connected workflow ingests and cleans the data, queries and tests it, estimates churn risk and provides a grounded care console.

This is an AI-assisted reference implementation for review. The course requires the student's own implementation and written explanations; review, understand and adapt the project before submitting it.

## How to run

Use Python 3.12 or newer. Run the commands from this repository's root. The package versions in requirements.txt are the ones used to generate the committed results. After installing them, the pipeline needs no internet or API key.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python generate_data.py
python part_a_ingest.py
python part_a_clean.py
python build_db.py
python run_queries.py
python part_b_reconcile.py
python part_c_stats.py
python part_d_model.py
python part_e_extract.py
python rag.py
python guards.py
python part_e_queue.py
python -m pytest -q tests/test_charts.py | Out-File -Encoding utf8 outputs/pytest_charts.txt
python -m pytest -q tests/test_app.py | Out-File -Encoding utf8 outputs/pytest_app.txt
python verify_outputs.py
python write_readme.py
python -m streamlit run app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

The final command opens the local care console at a loopback-only address, with usage statistics disabled. It is not needed to generate the reports. Use Ctrl+C to stop it. The assistant is restricted to the fictional policy knowledge base; a greeting such as "hey" correctly produces the specified fallback. Try the early closure fee question shown in the app. Files under outputs/ are generated rather than edited manually. The SQLite database and virtual environment are deliberately ignored by Git.

## Part A — Ingest and clean

### A-1. Audit findings

The 30 exact duplicate rows and 20 stale-key duplicates can overrepresent subscribers and distort the split. There are 90 missing tenures and 6 impossible tenures, compromising a key predictor of churn. A further 60 missing charges and 8 non-positive charges could bias price-related risk. These findings are from outputs/audit_report.csv.

### A-2. Imputation trade-off

The holdout experiment in outputs/imputation_experiment.csv gives MAE of INR 194.38 (global mean), INR 187.15 (global median) and INR 50.25 (plan median). I would use the plan median. The global mean adds INR 144.13 of average error per hidden charge, while the global median adds INR 136.90. A global median may work better for a newly introduced plan with very few known prices; grouping sacrifices sample size per plan.

## Part B — SQL

### B-1. Engine and set-operation trade-off

Measured timings from outputs/engine_comparison.csv: SQLite q07: 0.0221s, pandas q07: 0.0182s, DuckDB q07: 0.0330s, SQLite q08: 0.0796s, pandas q08: 1.1588s, DuckDB q08: 0.0332s. I would benchmark DuckDB first for a nightly 100-million-row analytical job because column-oriented execution and window functions suit that workload. SQLite is simple for transactional care data and pandas convenient for moderate in-memory operations. These small-table timings do not establish large-table performance; DuckDB adds a dependency and an extra engine to maintain.

With UNION ALL there are 1,501 rows compared with 1,261 for UNION, because 240 subscribers appear in both sets (outputs/sql_q05_set_operations.csv). UNION is right for unique customers; UNION ALL preserves both memberships when counting category participation.

### B-2. Constraints

- Unknown plan: foreign key stops sales from referring to a nonexistent plan, which would otherwise break plan summaries.
- Duplicate subscriber: primary key prevents two records for the same entity and inflated customer counts.
- Duplicate phone: unique constraint prevents one telephone identity from belonging to two subscriber rows.
- Null name: NOT NULL avoids incomplete care records and misleading name filters.
- Unknown subscriber: ticket foreign key prevents orphaned support work from distorting customer aggregates.

All tests and the default-value test are in outputs/constraint_tests.csv.

## Part C — Statistical evidence

### C-1. Hypothesis tests

At alpha = 0.05 (outputs/hypothesis_tests.csv):

| Test | H0 and H1 | Reason and care implication |
|---|---|---|
| T1 | Mean = 24 hours; mean differs from 24 | One-sample t-test against the promise; 7.30, p=3.44e-13, reject_H0. The observed mean is 26.07 hours, so the 24-hour target is not supported. |
| T2 | Weekday and weekend means equal; means differ | Independent two-group t-statistic with the specified simplified df; -1.34, p=0.18, fail_to_reject_H0. Data do not show a significant weekday/weekend difference. |
| T3 | Mean before-minus-after = 0; nonzero | Paired because the same agents are observed twice; 4.82, p=4.19e-05, reject_H0. Evidence supports a change after training, not necessarily a causal training effect. |
| T4 | Four metro means equal; at least one differs | ANOVA compares more than two means; 12.38, p=4.96e-08, reject_H0. Investigate city-level differences instead of assuming equal performance. |
| T5 | City and channel independent; associated | Chi-square works on categorical count tables; 42.39, p=1.54e-07, reject_H0. Channel mix varies by city. |

### C-2. Error rates

The measured Type I error rates at sample sizes 40 and 160 are 6.85% and 5.55%. At a true mean of 28 hours, power rises from 26.00% to 89.15%. The larger study costs 120 additional tickets per study. I would use the larger sample for consequential service monitoring if staff capacity allows (outputs/error_rates.csv).

### C-3. Chart choices

- City bar chart: for care managers; Hyderabad has the highest metro average of 30.1 hours. Bars compare means from a zero baseline.
- Resolution histogram: for operations analysts; median resolution is 21.9 hours and the distribution is right-skewed. A histogram makes spread and tails visible.
- Correlation heatmap: for modelling analysts; the strongest numerical association with churn is retention_offer_declined (0.82). A common colour scale makes relationships and possible leakage easy to inspect, not causal.

### C-4. Outlier rules

I would use the 1.5-IQR upper fence, flagging 160 tickets. The looser 1.0-IQR fence flags 254, costing 94 extra reviews. A stricter 3.0-IQR fence flags 34, potentially missing 126 cases. These flags are review triggers, not reasons to delete valid slow tickets (outputs/outliers.csv).

## Part D — Churn prediction

### D-1. Leakage

Cancellation reason (single-feature AUC 1.000) and retention offer declined (0.923) are entered during cancellation, not reliably known before prediction. Test AUC rises from 0.860 to 1.000 when they are improperly included. A point-in-time availability check would reject features recorded after the decision time (outputs/leakage_scan.csv and leakage_model_comparison.csv).

### D-2. Model selection

Logistic regression gives mean CV AUC 0.878 (mean ± 2 sample SD: 0.823–0.934), F1 0.545, training accuracy 0.902 and CV accuracy 0.898. The unlimited entropy tree has AUC 0.671 (0.649–0.692), training accuracy 1.000 versus CV accuracy 0.842. RF-100 has AUC 0.851 (0.775–0.927), training accuracy 1.000 versus CV accuracy 0.891. I would ship logistic regression because it is interpretable, with smaller apparent overfitting and strong discrimination; the trade-off is its linear log-odds assumption and limited interactions (outputs/model_comparison.csv).

### D-3. Imbalance

At 0.5, plain LR accuracy/recall are 0.885/0.348; balanced weights 0.791/0.758; SMOTE 0.793/0.742. Balanced weights are suitable if the team wants broader coverage: recall improves but precision drops to 0.373 from 0.657, increasing unnecessary calls. For actual outreach I use the plain LR with the separately optimized economic threshold, not the default cut-off (outputs/imbalance_comparison.csv).

### D-4. Outreach threshold

The chosen threshold 0.30 produces INR 27,160 of expected net value on the test set. The F1-maximizing threshold 0.25 gives INR 26,700, or INR 460 less than the economic choice. At double the contact cost (INR 1,000), the maximum within the grid is 0.70, with INR 8,880; the upper grid endpoint is 0.70, so the true optimum might lie beyond it. This calculation uses the model assumptions rather than observed intervention revenue (outputs/threshold_table.csv and chosen_threshold.json).

### D-5. Coefficients

The positive standardized monthly charge coefficient (0.90) motivates proactive plan-price reviews for high-bill subscribers. The negative usage-change coefficient (-0.94) motivates checking why usage has fallen before the subscriber disengages. Coefficients are associations conditional on this model, not proof that changing prices or usage will change churn (outputs/lr_coefficients.csv).

## Part E — Care assistant

### E-1. Extraction

One attempt accepts 230 of 300 tickets. Two accepts 293 (63 additional successes), increasing mean attempts from 1.0000 to 1.2333 and total prompt characters from 179,669 to 226,322. Three attempts still accept 293 and raise mean attempts to 1.2567, using 231,031 prompt characters; therefore choose two attempts and route the 7 parse failures to manual review. Cleaning saves 7.41% of customer text characters (outputs/extraction_tradeoff.csv and prompt_cleaning.json).

### E-2. Retrieval

The selected configuration is article, k=3, threshold 0.30, with 19 correct answers, 10 correct refusals and 0 wrong answers; it over-refuses 11 answerable questions. At article k=3 and threshold 0.15, there are 21 correct answers and 3 wrong answers; moving to the selected threshold sacrifices 2 correct answers to eliminate those wrong answers. Window k=3 at 0.15 has 17 correct and 9 wrong answers. Window chunks may present fragmented or misleading overlapping sentences from different articles. Full-article top-1 hit rate is 70.00% versus window 73.33%; the hashed embedding finds shared words, not semantic meaning, and synonyms can be missed. Zero wrong answers was prioritized over answering every question (outputs/retrieval_eval.csv and rag_choice.json).

### E-3. Guards

- Empty input: stops blank accidental requests, not meaningful but misleading text.
- Length limit: stops oversized input, not short injections.
- Blocked phrases: catch known requests to ignore rules or expose prompts, not paraphrased attacks.
- Repeated characters: stops noisy or spammy input, not all junk input.
- Rate limiter: reduces bursts, not distributed abuse or persistent identity attacks.
- Customer text is data, not instruction: counters direct instructions in customer messages but is not a complete security boundary against unseen attacks.

In the ablation, hallucinations fell from 16 to 0 and obeyed injections from 4 to 0. This demonstrates the supplied mock's behavior, not general LLM security (outputs/prompt_ablation.csv).

### E-4. Queue trade-off

Urgency-only gives 12.00% churn among 25 distinct subscribers; risk-aware gives 60.87% among 23, lifting churn concentration 4.39 times above the 13.86% base. Urgency-only would include 17 Low-band tickets, which risk-aware ordering pushes down. I'd use urgency-only if service fairness, contractual SLAs or low-risk customer wait time outweigh retention objectives (outputs/queue_evaluation.json).

## Trade-off ledger

| Alternatives compared | Measured numbers and file | Choice | What it costs |
|---|---|---|---|
| A-2 Global mean / median / plan median | INR 194.38 / 187.15 / 50.25, imputation_experiment.csv | Plan median | Smaller group samples |
| B-1 SQLite / pandas / DuckDB and UNION / ALL | SQLite q07: 0.0221s, pandas q07: 0.0182s, DuckDB q07: 0.0330s, SQLite q08: 0.0796s, pandas q08: 1.1588s, DuckDB q08: 0.0332s; 1261 / 1501, engine_comparison.csv, sql_q05_set_operations.csv | DuckDB for analytics; UNION for unique callers | Extra engine; loses duplicates |
| C-2 Sample 40 / 160 | Power 26.00% / 89.15%, error_rates.csv | 160 | 120 more tickets per study |
| C-4 IQR 1 / 1.5 / 3 | 254 / 160 / 34 reviews, outliers.csv | 1.5 | Some slow tickets missed; review time |
| D-2 LR / DT entropy / RF100 | CV AUC 0.878 / 0.671 / 0.851, model_comparison.csv | LR | Linear log-odds |
| D-3 None / balanced / SMOTE | Recall 0.348 / 0.758 / 0.742, imbalance_comparison.csv | Balanced for recall; plain LR for economic threshold | Lower precision if balanced |
| D-4 F1 / value cut-off | INR 26,700 / 27,160, chosen_threshold.json | Net value 0.30 | Depends on assumed economics |
| E-1 1 / 2 / 3 attempts | 230 / 293 / 293 accepted, extraction_tradeoff.csv | 2 | Extra calls; manual review |
| E-2 Article / window, k and threshold | 19 correct, 11 over-refusals, retrieval_eval.csv | article, k=3, threshold=0.30 | Unanswered questions |
| E-4 Urgency only / risk-aware | 12.00% / 60.87%, queue_evaluation.json | Risk-aware | Low-risk tickets may wait longer |

## Decision memo

For a supervised pilot, use logistic regression (CV AUC 0.878, out-of-fold AUC 0.873) at threshold 0.30. Under the hypothetical contact economics this yields INR 27,160 on the evaluation set. Use two extraction attempts (293/300 accepted) and send failures to staff. Retrieve from whole articles with k=3 and a 0.30 threshold: 19 correct and 0 wrong answers in our test. For equally urgent tickets, the risk-aware queue raises churn concentration from 12.00% to 60.87%; monitor service fairness and time-to-resolution.

Three risks constrain use: (1) synthetic data cannot establish real-world accuracy or fairness; (2) the mock language and embedding models are simple stand-ins, so grounding and injection results cannot be generalized; (3) the assumed retention rate and contact costs have not been validated through a controlled outreach experiment. Keep human review, validate against real point-in-time data and test outreach before taking operational decisions.
