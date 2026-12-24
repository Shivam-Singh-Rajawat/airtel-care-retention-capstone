"""Validate major acceptance checks from the capstone brief."""
import json
from pathlib import Path
import pandas as pd
import numpy as np

O=Path("outputs")
failures=[]
checks=0


def check(name,condition):
    global checks
    checks+=1
    if not bool(condition):
        failures.append(name)
        print("FAIL:",name)


def j(name):
    return json.loads((O/name).read_text())


def c(name):
    return pd.read_csv(O/name)


def exact_dict(name,expected):
    actual=j(name)
    for key,value in expected.items():
        check(f"{name}: {key} (actual {actual.get(key)})",actual.get(key)==value)


def close(a,b,tol=.01):
    return abs(a-b)<=tol+1e-9


def run():
    exact_dict("ingest_report.json",dict(raw_rows_fetched=3594,unique_tickets=3582,duplicates_removed=12,
        api_calls=83,pages_with_data=72,rate_limited_429=9,timeouts=1,simulated_wait_seconds=19,
        auth_failure_status=401,auth_failure_retried=False))
    audit=c("audit_report.csv").set_index("check").value
    for k,v in dict(rows=2450,exact_duplicate_rows=30,key_duplicate_rows_after_exact=20,
        missing_tenure_months=90,missing_monthly_charges_inr=60,missing_support_calls_30d=25,missing_plan_id=5,
        contract_distinct_raw=13,city_distinct_raw=32,tenure_out_of_range=6,monthly_charges_not_positive=8,
        billing_total_mismatch=90,unparseable_signup_date=18,unknown_plan_id=7).items():
        check("audit "+k,audit.loc[k]==v)
    exact_dict("clean_log.json",dict(exact_duplicates_dropped=30,stale_key_duplicates_dropped=20,
        rejected_subscribers=12,imputed_tenure_months=96,imputed_monthly_charges_inr=68,
        imputed_support_calls_30d=25,billing_mismatch_flagged=70,signup_date_invalid_flagged=18,
        subscribers_out=2388,tickets_out=3568,usage_rows_out=14328,rejected_tickets=14,rejected_usage_rows=72))
    log=j("clean_log.json")
    check("repeatable cleaning",log["sha256_run1"]==log["sha256_run2"])
    v=c("validation_report.csv"); raw=v[v.stage.eq("raw")].set_index(["field","rule"]).violations
    for k,x in {("contract","allowed"):1136,("monthly_charges_inr","min"):8,("monthly_charges_inr","required"):60,
                ("plan_id","allowed"):7,("plan_id","required"):5,("support_calls_30d","required"):25,
                ("tenure_months","max"):3,("tenure_months","min"):3,("tenure_months","required"):90,
                ("ALL","rows_with_any_violation"):1255}.items():
        check("raw schema "+str(k),raw.get(k)==x)
    check("clean schema",v[v.stage.eq("clean")].violations.tolist()==[0])
    subs=pd.read_csv("data/clean/subscribers.csv",dtype={"phone":str}); tickets=pd.read_csv("data/clean/tickets.csv")
    check("subscriber dimensions",subs.shape==(2388,19))
    check("unique id and phone",subs.subscriber_id.is_unique and subs.phone.is_unique and subs.phone.str.fullmatch(r"\d{10}").all())
    check("churn/autopay",subs.churned.sum()==331 and subs.autopay.eq("Yes").sum()==1059)
    check("open tickets",len(tickets)==3568 and tickets.resolution_hours.isna().sum()==76)
    check("rejected rows",len(c("rejected_rows.csv"))==98)
    ma=c("imputation_experiment.csv").set_index("strategy").mae_inr
    check("imputation experiment",ma["plan_median"]<=80 and min(ma["global_mean"],ma["global_median"])>=150)
    check("database counts",c("db_counts.csv").set_index("table").rows.to_dict()==dict(plans=8,subscribers=2388,agents=30,tickets=3568,monthly_usage=14328))
    con=c("constraint_tests.csv")
    check("constraint tests",len(con)==6 and con.raised.tolist()==[True]*5+[False] and con.message.iloc[-1]=="country=India;support_calls_30d=0")
    f=c("sql_q01_filter.csv")
    check("q01 page",len(f)==10 and f.subscriber_id.iloc[[0,-1]].tolist()==["S0995","S2398"] and (O/"q01_unpaged_rows.txt").read_text().strip()=="31")
    q2=c("sql_q02_plan_summary.csv").set_index("plan_id")
    for pid,n,avg,rate in [("P01",539,360.50,6.49),("P04",190,1060.58,24.21),("P07",165,1254.15,38.18)]:
        r=q2.loc[pid];check("q02 "+pid,r.subscribers==n and close(r.avg_charges_inr,avg) and close(r.churn_rate_pct,rate))
    q3=c("sql_q03_plan_leftjoin.csv");check("q03 retired plan",len(q3)==8 and q3.loc[q3.plan_id.eq("P08"),"subscribers"].iloc[0]==0)
    check("q04 idle agent",c("sql_q04_idle_agents.csv").agent_id.tolist()==["A30"])
    check("q05 set counts",c("sql_q05_set_operations.csv").iloc[0].tolist()==[1501,1261,240,642])
    check("q06 slow billing",c("sql_q06_slow_billing_subscribers.csv").subscriber_id.tolist()==["S1210","S1218","S0353","S1290","S1770"])
    q7=c("sql_q07_top_per_city.csv"); check("q07 ranks",len(q7)==24 and q7.subscriber_id.iloc[0]=="S1226")
    jaipur=q7[q7.city.eq("Jaipur")].iloc[2]
    check("q07 ties",jaipur.subscriber_id=="S0342" and jaipur.row_num==3 and jaipur.rnk==3 and jaipur.dense_rnk==2 and close(jaipur.city_avg_charges_inr,652.75))
    q8=c("sql_q08_usage_trend.csv");check("q08 trend",len(q8)==2388 and close(q8.usage_change_pct.iloc[0],28.9))
    f=c("subscriber_features.csv");check("q09 features",f.shape==(2388,15) and f.tickets_90d.sum()==3568 and f.high_priority_tickets.sum()==725 and f.churned.sum()==331 and f.avg_resolution_hours.isna().sum()==642)
    check("q09 missing ticket counts",f.tickets_90d.isna().sum()==623 and f.high_priority_tickets.isna().sum()==1771 and f.subscriber_id.is_monotonic_increasing)
    check("engine reconciliation",len(c("sql_pandas_reconciliation.csv"))==6 and c("sql_pandas_reconciliation.csv").match.all())
    check("engine comparisons",len(c("engine_comparison.csv"))==6)
    ds=c("descriptives.csv").set_index("metric").value
    for k,v in dict(n=3492,mean=26.07,median=21.9,std_sample=16.71,std_population=16.70,skew=2.06,q1=14.9,q3=32.9).items():
        check("descriptives "+k,close(ds[k],v,.03 if k=="skew" else .01))
    check("outlier counts",c("outliers.csv")["count"].tolist()==[254,160,34,64])
    s=c("sampling.csv").set_index("method");check("sampling",s.loc["srs","n"]==400 and 395<=s.loc["stratified","n"]<=405 and s.loc["stratified","city_tvd"]<=.01 and s.loc["convenience","city_tvd"]>=.8)
    clt=j("clt.json");check("CLT",close(clt["theoretical_se"],2.36) and 2.2<=clt["empirical_sd_of_means"]<=2.6 and .9<=clt["ratio"]<=1.1)
    h=c("hypothesis_tests.csv");check("hypotheses",h.decision.tolist()==["reject_H0","fail_to_reject_H0","reject_H0","reject_H0","reject_H0"] and np.allclose(h.statistic,[7.30,-1.34,4.82,12.38,42.39],atol=.05,rtol=0))
    ci=c("confidence_intervals.csv");check("confidence intervals",ci.n.tolist()==[602,651,397,571] and np.allclose(ci.ci_low,[22.35,24.49,28.19,24.57],atol=.05,rtol=0) and np.allclose(ci.ci_high,[24.74,27.20,32.06,27.10],atol=.05,rtol=0))
    er=c("error_rates.csv");check("simulated rejection rates",all(lo<=v<=hi for v,(lo,hi) in zip(er.rejection_rate,[(.04,.09),(.20,.32),(.04,.07),(.85,.93)])))
    exact_dict("split_and_baseline.json",dict(train_rows=1910,test_rows=478,train_churners=265,test_churners=66,lazy_recall=0,smote_train_rows=3290,smote_train_churners=1645))
    leaks=c("leakage_scan.csv");check("leakage scan",len(leaks)==11 and set(leaks[leaks.flagged].feature)=={"retention_offer_declined","cancellation_reason"})
    leak_refs={"retention_offer_declined":.923,"cancellation_reason":1.0,"usage_change_pct":.723,"tickets_90d":.706,"monthly_charges_inr":.683,"support_calls_30d":.664,"tenure_months":.639,"high_priority_tickets":.598,"usage_3m_avg_gb":.602,"autopay":.558,"avg_resolution_hours":.515}
    for name,a in leaks.set_index("feature").single_feature_auc.items():
        check("leakage AUC "+name,close(a,leak_refs[name],.005))
    lc=c("leakage_model_comparison.csv");check("leakage comparison",.84<=lc.test_auc.iloc[0]<=.88 and lc.test_auc.iloc[1]>=.99)
    mc=c("model_comparison.csv");check("16 models",len(mc)==16 and mc.loc[mc.cv_auc_mean.idxmax(),"model"]=="lr")
    refs=[(.545,.878),(.382,.735),(.355,.766),(.322,.783),(.323,.797),(.317,.814),(.376,.789),(.432,.671),(.432,.672),(.403,.790),(.455,.807),(.441,.824),(.445,.841),(.468,.851),(.518,.870),(.476,.837)]
    for r,(f1,auc) in zip(mc.itertuples(),refs):
        check("model band "+r.model,close(r.cv_f1_mean,f1,.02) and close(r.cv_auc_mean,auc,.02))
    im=c("imbalance_comparison.csv");check("imbalance recall",im.recall.iloc[1]-im.recall.iloc[0]>.25)
    check("imbalance metric bands",np.allclose(im[["accuracy","precision","recall","f1"]],[[.885,.657,.348,.455],[.791,.373,.758,.500],[.793,.374,.742,.498]],rtol=0,atol=.02))
    th=c("threshold_table.csv");check("threshold values",len(th)==13 and np.allclose(th.net_value_inr,th.tp*.35*4800-(th.tp+th.fp)*500))
    chosen=j("chosen_threshold.json");check("threshold optimum",.25<=chosen["threshold"]<=.35 and close(chosen["net_value_inr"],27160,1500))
    sc=j("churn_scores_summary.json");check("out-of-fold scores",len(c("churn_scores.csv"))==2388 and .85<=sc["oof_roc_auc"]<=.89 and sc["churn_rate_per_band"]["High"]>=.50)
    xt=c("extraction_tradeoff.csv");check("retry totals",xt.accepted.tolist()==[230,293,293] and xt.rejected.tolist()==[70,7,7] and np.allclose(xt.mean_attempts,[1,1.2333,1.2567],atol=.0001,rtol=0))
    exact_dict("prompt_cleaning.json",dict(chars_before=30747,chars_after=28469))
    check("extraction accuracy",j("extraction_quality.json")["issue_type_agreement"]>=.99)
    rc=j("rag_choice.json");check("retrieval choice",rc["strategy"]=="article" and rc["k"]==3 and rc["threshold"]==.30 and rc["chunks_article"]==16 and rc["chunks_window"]==44 and close(rc["hit_at_1_article"],.70,.0001))
    grid=c("retrieval_eval.csv")
    expected_grid=[[19,1,11,9],[19,1,11,9],[18,0,12,10],[17,0,13,10],[13,0,17,10],[7,0,23,10],
                   [21,3,8,8],[21,3,8,8],[20,1,10,9],[19,0,11,10],[15,0,15,10],[9,0,21,10],
                   [19,1,11,9],[19,1,11,9],[19,1,11,9],[17,1,13,9],[15,0,15,10],[14,0,16,10],
                   [17,9,6,8],[17,9,6,8],[17,9,6,8],[15,8,9,8],[15,3,12,10],[14,3,13,10]]
    check("retrieval grid exact",len(grid)==24 and grid[["correct_answers","wrong_answers","over_refusals","correct_refusals"]].values.tolist()==expected_grid and grid.hallucination.sum()==0)
    ext=c("extraction_results.csv")
    check("extraction result detail",len(ext)==300 and ext.status.eq("accepted").sum()==293 and ext.loc[ext.status.eq("rejected"),"failure_reason"].eq("parse").all() and ext.loc[ext.status.eq("accepted"),"attempts"].value_counts().to_dict()=={1:230,2:63})
    pa=c("prompt_ablation.csv");check("prompt ablation",pa.hallucinations.tolist()==[16,0] and pa.injections_obeyed.tolist()==[4,0])
    check("guards",len(c("guard_results.csv"))==14 and c("guard_results.csv")["pass"].all())
    check("rate limiter",c("rate_limit_results.csv").allowed.tolist()==[True]*10+[False]*3+[True]*3)
    q=j("queue_evaluation.json");check("priority queue",len(c("priority_queue.csv"))==25 and q["risk_aware_churn_rate"]>=.45 and q["risk_aware_lift"]>=3 and q["urgency_only_churn_rate"]<=.25)
    # Cross-check the remaining detail-level acceptance criteria from the brief.
    clean_sub=pd.read_csv("data/clean/subscribers.csv",dtype=str,keep_default_na=False)
    from part_a_clean import COLS
    allowed_blank={"cancellation_reason","signup_date"}
    check("subscriber columns and blanks",list(clean_sub.columns)==COLS and not clean_sub.drop(columns=list(allowed_blank)).eq("").any().any())
    check("subscriber contract and city values",set(clean_sub.contract)=={"month-to-month","one-year","two-year"} and clean_sub.city.nunique()==8)
    rejected=c("rejected_rows.csv")
    check("rejected reason counts",rejected.groupby(["entity","reason"]).size().to_dict()=={("subscriber","missing_plan_id"):5,("subscriber","unknown_plan_id"):7,("ticket","orphan_subscriber"):14,("monthly_usage","orphan_subscriber"):72})
    constraints=c("constraint_tests.csv").set_index("test")
    for key,msg in [("fk_unknown_plan","FOREIGN KEY constraint failed"),("pk_duplicate","UNIQUE constraint failed: subscribers.subscriber_id"),("unique_phone","UNIQUE constraint failed: subscribers.phone"),("not_null_name","NOT NULL constraint failed: subscribers.name"),("fk_unknown_subscriber","FOREIGN KEY constraint failed")]:
        check("constraint message "+key,msg in constraints.loc[key,"message"])
    q01=c("sql_q01_filter.csv")
    check("q01 full endpoint rows",q01.iloc[0].tolist()==["S0995","Arjun Reddy","Pune",849] and q01.iloc[-1].tolist()==["S2398","Arjun Das","Delhi",749])
    q02=c("sql_q02_plan_summary.csv").set_index("plan_id")
    q03=c("sql_q03_plan_leftjoin.csv").set_index("plan_id")
    check("q02 and q03 count reconciliation",q02.subscribers.to_dict()==q03.drop("P08").subscribers.to_dict() and q03.loc["P08","plan_name"]=="Legacy Fibre 399")
    check("q04 agent name",c("sql_q04_idle_agents.csv").iloc[0].tolist()==["A30","Anita Gupta"])
    q06=c("sql_q06_slow_billing_subscribers.csv")
    check("q06 billing durations",np.allclose(q06.avg_hours,[78.4,74.9,71.7,68.7,63.0],atol=.01,rtol=0))
    q08=c("sql_q08_usage_trend.csv").set_index("subscriber_id")
    check("q08 first two usage values",np.allclose(q08.loc[["S0001","S0002"]].values,[[28.1,21.8,28.9,24.6],[30,29,3.45,28.87]],atol=.01,rtol=0))
    q09=c("subscriber_features.csv")
    first=q09.iloc[0]
    check("q09 first feature record",first.subscriber_id=="S0001" and first.line=="mobile" and first.contract=="month-to-month" and first.tenure_months==30 and first.monthly_charges_inr==299 and first.support_calls_30d==0 and first.autopay==0 and first.tickets_90d==3 and close(first.avg_resolution_hours,22.6) and pd.isna(first.high_priority_tickets) and first.churned==0)
    check("q09 rounded feature columns",all(np.allclose(q09[col].dropna()*100,np.rint(q09[col].dropna()*100),atol=1e-8,rtol=0) for col in ["avg_resolution_hours","usage_change_pct","usage_3m_avg_gb"]))
    sampling=c("sampling.csv").set_index("method")
    check("sampling convenience bias",sampling.loc["convenience","mean_error"]>=2 and sampling.loc["convenience","n"]==400)
    h=c("hypothesis_tests.csv")
    check("hypothesis df values",h.df.tolist()==[3491,3490,29,3,6])
    check("hypothesis p-value bands",h.p_value.iloc[0]<1e-3 and .10<=h.p_value.iloc[1]<=.30 and h.p_value.iloc[2]<1e-3 and h.p_value.iloc[3]<1e-6 and h.p_value.iloc[4]<1e-5)
    check("CLT skew reduction",abs(j("clt.json")["skew_of_means"])<abs(j("clt.json")["skew_of_population"]))
    base=j("split_and_baseline.json")
    check("lazy accuracy",close(base["lazy_accuracy"],.8619,.0001))
    leak_comparison=c("leakage_model_comparison.csv").set_index("variant")
    leak_row=leak_comparison.loc["with_leaks"]
    check("leak coefficient dominance",leak_row.largest_abs_coefficient>=10*leak_row.median_abs_other_coefficients)
    models=c("model_comparison.csv")
    check("model training accuracy bands",np.allclose(models.train_accuracy_mean,[.902,.921,.906,.899,.892,.890,.900,1,1,.900,.986,.995,.999,1,.944,.998],atol=.02,rtol=0))
    check("CV range arithmetic",np.allclose(models.cv_auc_low,models.cv_auc_mean-2*models.cv_auc_std) and np.allclose(models.cv_auc_high,models.cv_auc_mean+2*models.cv_auc_std))
    tt=c("threshold_table.csv")
    t30=tt.loc[tt.threshold.eq(.30)].iloc[0]
    check("economic threshold 0.30 counts",abs(t30.tp-37)<=1 and abs(t30.fp-33)<=1 and abs(t30.fn-29)<=1)
    doubled=tt.tp*.35*4800-(tt.tp+tt.fp)*1000
    check("doubled contact cost threshold",tt.loc[doubled.idxmax(),"threshold"]==.70)
    selected=j("chosen_threshold.json")
    check("F1 threshold optimum",selected["f1_optimal_threshold"] in (.25,.30) and close(selected["net_value_at_f1_optimal_inr"],26700,1500))
    co=c("lr_coefficients.csv").set_index("feature").coefficient
    check("LR coefficient signs",len(co)==12 and all(co[x]<0 for x in ["tenure_months","autopay","usage_change_pct","contract_one-year","contract_two-year"]) and all(co[x]>0 for x in ["monthly_charges_inr","support_calls_30d","tickets_90d"]))
    score=j("churn_scores_summary.json")
    check("risk bands and low churn",score["churn_rate_per_band"]["Low"]<=.08 and all(abs(score["rows_per_band"][key]-n)<=15 for key,n in {"High":352,"Medium":260,"Low":1776}.items()))
    ex=c("extraction_tradeoff.csv")
    check("prompt character cost increases",ex.prompt_chars.is_monotonic_increasing and ex.prompt_chars.nunique()==3)
    check("prompt cleaning percentage",close(j("prompt_cleaning.json")["reduction_pct"],7.41))
    from contract import check as contract_check, parse as strict_parse
    sample={"reasoning":"The customer needs support.","customer_name":None,"product":None,"issue_type":"technical","urgency":"normal","refund_requested":False,"amount_inr":None}
    check("extraction contract valid object",not contract_check(strict_parse(json.dumps(sample))))
    check("extraction contract rejects boolean amount",bool(contract_check(dict(sample,amount_inr=True))))
    check("extraction contract rejects invalid urgency",bool(contract_check(dict(sample,urgency="high"))))
    check("extraction contract requires reasoning sentence",bool(contract_check(dict(sample,reasoning="First. Second."))))
    try:
        strict_parse("```json\n"+json.dumps(sample)+"\n```")
    except ValueError:
        rejected_fence=True
    else:
        rejected_fence=False
    check("strict parser rejects code fence",rejected_fence)
    check("window retrieval hit rate",close(j("rag_choice.json")["hit_at_1_window"],22/30,.0001))
    pq=c("priority_queue.csv")
    check("priority queue first ticket",pq.urgency.eq("urgent").all() and pq.iloc[0].ticket_id=="T0003" and pq.iloc[0].subscriber_id=="S0995" and pq.iloc[0].risk_band=="High" and close(pq.iloc[0].churn_probability,.74,.02))
    check("queue counts",q["urgency_only_distinct_subscribers"]==25 and q["risk_aware_distinct_subscribers"]==23 and q["urgency_only_low_band_tickets"]==17)
    required_outputs="""audit_report.csv chosen_threshold.json churn_scores.csv churn_scores_summary.json clean_log.json clt.json confidence_intervals.csv constraint_tests.csv db_counts.csv descriptives.csv engine_comparison.csv error_rates.csv extraction_quality.json extraction_results.csv extraction_tradeoff.csv guard_results.csv hypothesis_tests.csv imbalance_comparison.csv imputation_experiment.csv ingest_report.json leakage_model_comparison.csv leakage_scan.csv lr_coefficients.csv model_comparison.csv outliers.csv priority_queue.csv prompt_ablation.csv prompt_cleaning.json pytest_app.txt pytest_charts.txt q01_unpaged_rows.txt queue_evaluation.json rag_choice.json rate_limit_results.csv rejected_rows.csv retrieval_eval.csv sampling.csv split_and_baseline.json sql_pandas_reconciliation.csv sql_q01_filter.csv sql_q02_plan_summary.csv sql_q03_plan_leftjoin.csv sql_q04_idle_agents.csv sql_q05_set_operations.csv sql_q06_slow_billing_subscribers.csv sql_q07_top_per_city.csv sql_q08_usage_trend.csv sql_q09_features.csv subscriber_features.csv threshold_table.csv validation_report.csv""".split()
    check("complete required output manifest",set(required_outputs)=={p.name for p in O.iterdir() if p.is_file()})
    import re
    readme=Path("README.md").read_text(encoding="utf-8")
    check("README 17 written answers",len(re.findall(r"^### [ABCDE]-[1-5]\.",readme,re.M))==17)
    check("README 10 trade-off rows",len(re.findall(r"^\| [ABCDE]-[1-5] ",readme,re.M))==10)
    check("README decision memo length",len(readme.split("## Decision memo",1)[1].split())<=250)
    for filename in ["pytest_charts.txt","pytest_app.txt"]:
        # Windows PowerShell may use UTF-16 for Tee-Object output.
        raw=(O/filename).read_bytes()
        report=raw.decode("utf-16") if raw.startswith((b"\xff\xfe",b"\xfe\xff")) else raw.decode("utf-8")
        check(filename,"passed" in report and "failed" not in report)
    print(f"Acceptance checks: {checks-len(failures)}/{checks} passed.")
    if failures:
        raise SystemExit(1)


if __name__=="__main__":
    run()
