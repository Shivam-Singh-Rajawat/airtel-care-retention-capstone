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
