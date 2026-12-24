"""Write a compact report using measured outputs (not reference values)."""
import json
from pathlib import Path
import pandas as pd

O=Path("outputs")


def csv(name,index=None):
    return pd.read_csv(O/name,index_col=index)


def js(name):
    return json.loads((O/name).read_text())


def main():
    audit=csv("audit_report.csv","check").value
    ma=csv("imputation_experiment.csv","strategy").mae_inr
    timing=csv("engine_comparison.csv")
    sets=csv("sql_q05_set_operations.csv").iloc[0]
    stats=csv("hypothesis_tests.csv","test_id")
    er=csv("error_rates.csv")
    rate=lambda mean,n:er.loc[(er.true_mean==mean)&(er.sample_size==n),"rejection_rate"].iloc[0]
    outliers=csv("outliers.csv")
    iqr=lambda k:outliers.loc[(outliers.method=="IQR")&(outliers.parameter==k),"count"].iloc[0]
    ds=csv("descriptives.csv","metric").value
    metros=csv("confidence_intervals.csv","city")
    metro=metros["mean"].idxmax()
    features=csv("subscriber_features.csv")
    corr=features.select_dtypes(include="number").corr()["churned"].drop("churned")
    strongest=corr.abs().idxmax()
    model=csv("model_comparison.csv","model")
    lr=model.loc["lr"]; dt=model.loc["dt_entropy"]; rf=model.loc["rf_100"]
    leaks=csv("leakage_scan.csv","feature")
    lc=csv("leakage_model_comparison.csv","variant")
    imb=csv("imbalance_comparison.csv","strategy")
    none=imb.loc["none"]; bal=imb.loc["class_weight_balanced"]; sm=imb.loc["smote"]
    chosen=js("chosen_threshold.json"); table=csv("threshold_table.csv")
    doubled=table.assign(doubled_value=table.tp*.35*4800-(table.tp+table.fp)*1000)
    doubled_best=doubled.loc[doubled.doubled_value.idxmax()]
    gain=chosen["net_value_inr"]-chosen["net_value_at_f1_optimal_inr"]
    coefficients=csv("lr_coefficients.csv","feature").coefficient
    ext=csv("extraction_tradeoff.csv","max_attempts")
    ex1,ex2,ex3=[ext.loc[i] for i in [1,2,3]]
    clean=js("prompt_cleaning.json")
    rag=js("rag_choice.json"); grid=csv("retrieval_eval.csv")
    pick=grid[(grid.strategy==rag["strategy"])&(grid.k==rag["k"])&(grid.threshold==rag["threshold"])].iloc[0]
    loose_article=grid[(grid.strategy=="article")&(grid.k==3)&(grid.threshold==.15)].iloc[0]
    loose_window=grid[(grid.strategy=="window")&(grid.k==3)&(grid.threshold==.15)].iloc[0]
    pa=csv("prompt_ablation.csv","variant")
    queue=js("queue_evaluation.json")
    oof=js("churn_scores_summary.json")
    t=chosen["threshold"]; money=chosen["net_value_inr"]
    timing_text=", ".join(f"{r.engine} {r.query}: {r.seconds:.4f}s" for r in timing.itertuples())
    def result(test):
        r=stats.loc[test]; return f"{r.statistic:.2f}, p={r.p_value:.3g}, {r.decision}"
    readme=f"""# Airtel Care and Retention Desk

An offline data science capstone for the E&ICT Academy, IIT Roorkee. All customer records, tickets and knowledge-base articles are synthetic; they are not real Airtel data or policy. The connected workflow ingests and cleans the data, queries and tests it, estimates churn risk and provides a grounded care console.

This is an AI-assisted reference implementation for review. The course requires the student's own implementation and written explanations; review, understand and adapt the project before submitting it.

## How to run

Use Python 3.12 or newer. Run the commands from this repository's root. The package versions in requirements.txt are the ones used to generate the committed results. After installing them, the pipeline needs no internet or API key.

```powershell
py -3.12 -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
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

The {int(audit["exact_duplicate_rows"])} exact duplicate rows and {int(audit["key_duplicate_rows_after_exact"])} stale-key duplicates can overrepresent subscribers and distort the split. There are {int(audit["missing_tenure_months"])} missing tenures and {int(audit["tenure_out_of_range"])} impossible tenures, compromising a key predictor of churn. A further {int(audit["missing_monthly_charges_inr"])} missing charges and {int(audit["monthly_charges_not_positive"])} non-positive charges could bias price-related risk. These findings are from outputs/audit_report.csv.

### A-2. Imputation trade-off

The holdout experiment in outputs/imputation_experiment.csv gives MAE of INR {ma["global_mean"]:.2f} (global mean), INR {ma["global_median"]:.2f} (global median) and INR {ma["plan_median"]:.2f} (plan median). I would use the plan median. The global mean adds INR {ma["global_mean"]-ma["plan_median"]:.2f} of average error per hidden charge, while the global median adds INR {ma["global_median"]-ma["plan_median"]:.2f}. A global median may work better for a newly introduced plan with very few known prices; grouping sacrifices sample size per plan.

## Part B — SQL

### B-1. Engine and set-operation trade-off

Measured timings from outputs/engine_comparison.csv: {timing_text}. I would benchmark DuckDB first for a nightly 100-million-row analytical job because column-oriented execution and window functions suit that workload. SQLite is simple for transactional care data and pandas convenient for moderate in-memory operations. These small-table timings do not establish large-table performance; DuckDB adds a dependency and an extra engine to maintain.

With UNION ALL there are {int(sets.n_union_all):,} rows compared with {int(sets.n_union):,} for UNION, because {int(sets.n_intersect)} subscribers appear in both sets (outputs/sql_q05_set_operations.csv). UNION is right for unique customers; UNION ALL preserves both memberships when counting category participation.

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
| T1 | Mean = 24 hours; mean differs from 24 | One-sample t-test against the promise; {result("T1")}. The observed mean is {ds["mean"]:.2f} hours, so the 24-hour target is not supported. |
| T2 | Weekday and weekend means equal; means differ | Independent two-group t-statistic with the specified simplified df; {result("T2")}. Data do not show a significant weekday/weekend difference. |
| T3 | Mean before-minus-after = 0; nonzero | Paired because the same agents are observed twice; {result("T3")}. Evidence supports a change after training, not necessarily a causal training effect. |
| T4 | Four metro means equal; at least one differs | ANOVA compares more than two means; {result("T4")}. Investigate city-level differences instead of assuming equal performance. |
| T5 | City and channel independent; associated | Chi-square works on categorical count tables; {result("T5")}. Channel mix varies by city. |

### C-2. Error rates

The measured Type I error rates at sample sizes 40 and 160 are {rate(24,40):.2%} and {rate(24,160):.2%}. At a true mean of 28 hours, power rises from {rate(28,40):.2%} to {rate(28,160):.2%}. The larger study costs 120 additional tickets per study. I would use the larger sample for consequential service monitoring if staff capacity allows (outputs/error_rates.csv).

### C-3. Chart choices

- City bar chart: for care managers; {metro} has the highest metro average of {metros.loc[metro,"mean"]:.1f} hours. Bars compare means from a zero baseline.
- Resolution histogram: for operations analysts; median resolution is {ds["median"]:.1f} hours and the distribution is right-skewed. A histogram makes spread and tails visible.
- Correlation heatmap: for modelling analysts; the strongest numerical association with churn is {strongest} ({corr[strongest]:.2f}). A common colour scale makes relationships and possible leakage easy to inspect, not causal.

### C-4. Outlier rules

I would use the 1.5-IQR upper fence, flagging {int(iqr(1.5))} tickets. The looser 1.0-IQR fence flags {int(iqr(1))}, costing {int(iqr(1)-iqr(1.5))} extra reviews. A stricter 3.0-IQR fence flags {int(iqr(3))}, potentially missing {int(iqr(1.5)-iqr(3))} cases. These flags are review triggers, not reasons to delete valid slow tickets (outputs/outliers.csv).

## Part D — Churn prediction

### D-1. Leakage

Cancellation reason (single-feature AUC {leaks.loc["cancellation_reason","single_feature_auc"]:.3f}) and retention offer declined ({leaks.loc["retention_offer_declined","single_feature_auc"]:.3f}) are entered during cancellation, not reliably known before prediction. Test AUC rises from {lc.loc["clean","test_auc"]:.3f} to {lc.loc["with_leaks","test_auc"]:.3f} when they are improperly included. A point-in-time availability check would reject features recorded after the decision time (outputs/leakage_scan.csv and leakage_model_comparison.csv).

### D-2. Model selection

Logistic regression gives mean CV AUC {lr.cv_auc_mean:.3f} (mean ± 2 sample SD: {lr.cv_auc_low:.3f}–{lr.cv_auc_high:.3f}), F1 {lr.cv_f1_mean:.3f}, training accuracy {lr.train_accuracy_mean:.3f} and CV accuracy {lr.cv_accuracy_mean:.3f}. The unlimited entropy tree has AUC {dt.cv_auc_mean:.3f} ({dt.cv_auc_low:.3f}–{dt.cv_auc_high:.3f}), training accuracy {dt.train_accuracy_mean:.3f} versus CV accuracy {dt.cv_accuracy_mean:.3f}. RF-100 has AUC {rf.cv_auc_mean:.3f} ({rf.cv_auc_low:.3f}–{rf.cv_auc_high:.3f}), training accuracy {rf.train_accuracy_mean:.3f} versus CV accuracy {rf.cv_accuracy_mean:.3f}. I would ship logistic regression because it is interpretable, with smaller apparent overfitting and strong discrimination; the trade-off is its linear log-odds assumption and limited interactions (outputs/model_comparison.csv).

### D-3. Imbalance

At 0.5, plain LR accuracy/recall are {none.accuracy:.3f}/{none.recall:.3f}; balanced weights {bal.accuracy:.3f}/{bal.recall:.3f}; SMOTE {sm.accuracy:.3f}/{sm.recall:.3f}. Balanced weights are suitable if the team wants broader coverage: recall improves but precision drops to {bal.precision:.3f} from {none.precision:.3f}, increasing unnecessary calls. For actual outreach I use the plain LR with the separately optimized economic threshold, not the default cut-off (outputs/imbalance_comparison.csv).

### D-4. Outreach threshold

The chosen threshold {t:.2f} produces INR {money:,.0f} of expected net value on the test set. The F1-maximizing threshold {chosen["f1_optimal_threshold"]:.2f} gives INR {chosen["net_value_at_f1_optimal_inr"]:,.0f}, or INR {gain:,.0f} less than the economic choice. At double the contact cost (INR 1,000), the maximum within the grid is {doubled_best.threshold:.2f}, with INR {doubled_best.doubled_value:,.0f}; the upper grid endpoint is 0.70, so the true optimum might lie beyond it. This calculation uses the model assumptions rather than observed intervention revenue (outputs/threshold_table.csv and chosen_threshold.json).

### D-5. Coefficients

The positive standardized monthly charge coefficient ({coefficients["monthly_charges_inr"]:.2f}) motivates proactive plan-price reviews for high-bill subscribers. The negative usage-change coefficient ({coefficients["usage_change_pct"]:.2f}) motivates checking why usage has fallen before the subscriber disengages. Coefficients are associations conditional on this model, not proof that changing prices or usage will change churn (outputs/lr_coefficients.csv).

## Part E — Care assistant

### E-1. Extraction

One attempt accepts {int(ex1.accepted)} of 300 tickets. Two accepts {int(ex2.accepted)} ({int(ex2.accepted-ex1.accepted)} additional successes), increasing mean attempts from {ex1.mean_attempts:.4f} to {ex2.mean_attempts:.4f} and total prompt characters from {int(ex1.prompt_chars):,} to {int(ex2.prompt_chars):,}. Three attempts still accept {int(ex3.accepted)} and raise mean attempts to {ex3.mean_attempts:.4f}, using {int(ex3.prompt_chars):,} prompt characters; therefore choose two attempts and route the {int(ex2.rejected)} parse failures to manual review. Cleaning saves {clean["reduction_pct"]:.2f}% of customer text characters (outputs/extraction_tradeoff.csv and prompt_cleaning.json).

### E-2. Retrieval

The selected configuration is {rag["strategy"]}, k={rag["k"]}, threshold {rag["threshold"]:.2f}, with {int(pick.correct_answers)} correct answers, {int(pick.correct_refusals)} correct refusals and {int(pick.wrong_answers)} wrong answers; it over-refuses {int(pick.over_refusals)} answerable questions. At article k=3 and threshold 0.15, there are {int(loose_article.correct_answers)} correct answers and {int(loose_article.wrong_answers)} wrong answers; moving to the selected threshold sacrifices {int(loose_article.correct_answers-pick.correct_answers)} correct answers to eliminate those wrong answers. Window k=3 at 0.15 has {int(loose_window.correct_answers)} correct and {int(loose_window.wrong_answers)} wrong answers. Window chunks may present fragmented or misleading overlapping sentences from different articles. Full-article top-1 hit rate is {rag["hit_at_1_article"]:.2%} versus window {rag["hit_at_1_window"]:.2%}; the hashed embedding finds shared words, not semantic meaning, and synonyms can be missed. Zero wrong answers was prioritized over answering every question (outputs/retrieval_eval.csv and rag_choice.json).

### E-3. Guards

- Empty input: stops blank accidental requests, not meaningful but misleading text.
- Length limit: stops oversized input, not short injections.
- Blocked phrases: catch known requests to ignore rules or expose prompts, not paraphrased attacks.
- Repeated characters: stops noisy or spammy input, not all junk input.
- Rate limiter: reduces bursts, not distributed abuse or persistent identity attacks.
- Customer text is data, not instruction: counters direct instructions in customer messages but is not a complete security boundary against unseen attacks.

In the ablation, hallucinations fell from {int(pa.loc["bare","hallucinations"])} to {int(pa.loc["six_rules","hallucinations"])} and obeyed injections from {int(pa.loc["bare","injections_obeyed"])} to {int(pa.loc["six_rules","injections_obeyed"])}. This demonstrates the supplied mock's behavior, not general LLM security (outputs/prompt_ablation.csv).

### E-4. Queue trade-off

Urgency-only gives {queue["urgency_only_churn_rate"]:.2%} churn among {queue["urgency_only_distinct_subscribers"]} distinct subscribers; risk-aware gives {queue["risk_aware_churn_rate"]:.2%} among {queue["risk_aware_distinct_subscribers"]}, lifting churn concentration {queue["risk_aware_lift"]:.2f} times above the {queue["base_churn_rate"]:.2%} base. Urgency-only would include {queue["urgency_only_low_band_tickets"]} Low-band tickets, which risk-aware ordering pushes down. I'd use urgency-only if service fairness, contractual SLAs or low-risk customer wait time outweigh retention objectives (outputs/queue_evaluation.json).

## Trade-off ledger

| Alternatives compared | Measured numbers and file | Choice | What it costs |
|---|---|---|---|
| A-2 Global mean / median / plan median | INR {ma["global_mean"]:.2f} / {ma["global_median"]:.2f} / {ma["plan_median"]:.2f}, imputation_experiment.csv | Plan median | Smaller group samples |
| B-1 SQLite / pandas / DuckDB and UNION / ALL | {timing_text}; {int(sets.n_union)} / {int(sets.n_union_all)}, engine_comparison.csv, sql_q05_set_operations.csv | DuckDB for analytics; UNION for unique callers | Extra engine; loses duplicates |
| C-2 Sample 40 / 160 | Power {rate(28,40):.2%} / {rate(28,160):.2%}, error_rates.csv | 160 | 120 more tickets per study |
| C-4 IQR 1 / 1.5 / 3 | {int(iqr(1))} / {int(iqr(1.5))} / {int(iqr(3))} reviews, outliers.csv | 1.5 | Some slow tickets missed; review time |
| D-2 LR / DT entropy / RF100 | CV AUC {lr.cv_auc_mean:.3f} / {dt.cv_auc_mean:.3f} / {rf.cv_auc_mean:.3f}, model_comparison.csv | LR | Linear log-odds |
| D-3 None / balanced / SMOTE | Recall {none.recall:.3f} / {bal.recall:.3f} / {sm.recall:.3f}, imbalance_comparison.csv | Balanced for recall; plain LR for economic threshold | Lower precision if balanced |
| D-4 F1 / value cut-off | INR {chosen["net_value_at_f1_optimal_inr"]:,.0f} / {money:,.0f}, chosen_threshold.json | Net value {t:.2f} | Depends on assumed economics |
| E-1 1 / 2 / 3 attempts | {int(ex1.accepted)} / {int(ex2.accepted)} / {int(ex3.accepted)} accepted, extraction_tradeoff.csv | 2 | Extra calls; manual review |
| E-2 Article / window, k and threshold | {int(pick.correct_answers)} correct, {int(pick.over_refusals)} over-refusals, retrieval_eval.csv | {rag["strategy"]}, k={rag["k"]}, threshold={rag["threshold"]:.2f} | Unanswered questions |
| E-4 Urgency only / risk-aware | {queue["urgency_only_churn_rate"]:.2%} / {queue["risk_aware_churn_rate"]:.2%}, queue_evaluation.json | Risk-aware | Low-risk tickets may wait longer |

## Decision memo

For a supervised pilot, use logistic regression (CV AUC {lr.cv_auc_mean:.3f}, out-of-fold AUC {oof["oof_roc_auc"]:.3f}) at threshold {t:.2f}. Under the hypothetical contact economics this yields INR {money:,.0f} on the evaluation set. Use two extraction attempts ({int(ex2.accepted)}/300 accepted) and send failures to staff. Retrieve from whole articles with k={rag["k"]} and a {rag["threshold"]:.2f} threshold: {int(pick.correct_answers)} correct and {int(pick.wrong_answers)} wrong answers in our test. For equally urgent tickets, the risk-aware queue raises churn concentration from {queue["urgency_only_churn_rate"]:.2%} to {queue["risk_aware_churn_rate"]:.2%}; monitor service fairness and time-to-resolution.

Three risks constrain use: (1) synthetic data cannot establish real-world accuracy or fairness; (2) the mock language and embedding models are simple stand-ins, so grounding and injection results cannot be generalized; (3) the assumed retention rate and contact costs have not been validated through a controlled outreach experiment. Keep human review, validate against real point-in-time data and test outreach before taking operational decisions.
"""
    Path("README.md").write_text(readme,encoding="utf-8")


if __name__=="__main__":
    main()
