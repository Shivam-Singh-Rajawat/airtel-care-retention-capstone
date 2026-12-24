"""Compute descriptive statistics, inferential tests and sampling simulations."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

OUT=Path("outputs")
METROS=["Bengaluru","Delhi","Hyderabad","Mumbai"]


def csv(name,rows,cols):
    pd.DataFrame(rows,columns=cols).to_csv(OUT/name,index=False)


def run():
    tickets=pd.read_csv("data/clean/tickets.csv").dropna(subset=["resolution_hours"])
    v=tickets.resolution_hours.to_numpy()
    n=len(v); mean=v.mean(); pop=v.std(ddof=0); sample=v.std(ddof=1)
    q1,q3=np.quantile(v,[.25,.75])
    csv("descriptives.csv",dict(n=n,mean=mean,median=np.median(v),std_sample=sample,
        std_population=pop,skew=pd.Series(v).skew(),q1=q1,q3=q3).items(),["metric","value"])
    out=[("IQR",k,int((v>q3+k*(q3-q1)).sum())) for k in [1.,1.5,3.]]
    out.append(("z-score",3,int((np.abs((v-mean)/pop)>3).sum())))
    csv("outliers.csv",out,["method","parameter","count"])
    base=tickets.city.value_counts(normalize=True)
    samples=[("srs",tickets.sample(400,random_state=7)),
             ("stratified",tickets.groupby("city",group_keys=False).sample(frac=400/n,random_state=7)),
             ("convenience",tickets.sort_values(["city","ticket_id"]).head(400))]
    csv("sampling.csv",[(name,len(s),abs(s.resolution_hours.mean()-mean),
        .5*(s.city.value_counts(normalize=True).reindex(base.index,fill_value=0)-base).abs().sum())
        for name,s in samples],["method","n","mean_error","city_tvd"])
    rng=np.random.default_rng(42)
    means=np.array([rng.choice(v,size=50,replace=True).mean() for _ in range(500)])
    se=pop/np.sqrt(50); empirical=means.std(ddof=1)
    (OUT/"clt.json").write_text(json.dumps(dict(empirical_sd_of_means=empirical,theoretical_se=se,
        ratio=empirical/se,skew_of_means=float(pd.Series(means).skew()),skew_of_population=float(pd.Series(v).skew())),indent=2)+"\n")
    weekday=pd.to_datetime(tickets.created_at).dt.day_of_week<5
    a=tickets.loc[weekday,"resolution_hours"].to_numpy(); b=tickets.loc[~weekday,"resolution_hours"].to_numpy()
    agents=pd.read_csv("data/agents.csv")
    diff=(agents.hours_before-agents.hours_after).to_numpy()
    city_groups=[tickets.loc[tickets.city.eq(c),"resolution_hours"].to_numpy() for c in METROS]
    t1=(mean-24)/(sample/np.sqrt(n))
    t2=(a.mean()-b.mean())/np.sqrt(a.var(ddof=1)/len(a)+b.var(ddof=1)/len(b))
    t3=diff.mean()/(diff.std(ddof=1)/np.sqrt(len(diff)))
    f,p4=stats.f_oneway(*city_groups)
    chi,p5,df5,_=stats.chi2_contingency(pd.crosstab(tickets.loc[tickets.city.isin(METROS),"city"],
                                                            tickets.loc[tickets.city.isin(METROS),"channel"]))
    tests=[("T1","Mean versus 24 hours",t1,n-1,2*stats.t.sf(abs(t1),n-1)),
           ("T2","Weekday versus weekend",t2,len(a)+len(b)-2,2*stats.t.sf(abs(t2),len(a)+len(b)-2)),
           ("T3","Paired before versus after training",t3,len(diff)-1,2*stats.t.sf(abs(t3),len(diff)-1)),
           ("T4","Metro mean differences",f,3,p4),("T5","City and channel independence",chi,df5,p5)]
    csv("hypothesis_tests.csv",[(*t,"reject_H0" if t[-1]<.05 else "fail_to_reject_H0") for t in tests],
        ["test_id","description","statistic","df","p_value","decision"])
    ci=[]
    for city,group in zip(METROS,city_groups):
        m=group.mean(); margin=stats.t.ppf(.975,len(group)-1)*group.std(ddof=1)/np.sqrt(len(group))
        ci.append((city,len(group),m,m-margin,m+margin))
    csv("confidence_intervals.csv",ci,["city","n","mean","ci_low","ci_high"])
    simulations=[]
    for truth,size in [(24,40),(28,40),(24,160),(28,160)]:
        rng=np.random.default_rng(11)
        shifted=v-mean+truth
        draws=rng.choice(shifted,size=(2000,size),replace=True)
        ts=(draws.mean(axis=1)-24)/(draws.std(axis=1,ddof=1)/np.sqrt(size))
        simulations.append((truth,size,(np.abs(ts)>stats.t.ppf(.975,size-1)).mean()))
    csv("error_rates.csv",simulations,["true_mean","sample_size","rejection_rate"])


if __name__=="__main__":
    run()
