"""Compare SQLite, pandas and DuckDB independently.
SQLite rounds half away from zero, pandas half to even. A difference of exactly
0.01 can be marginally larger in binary floating point, hence atol=0.01+1e-9.
"""
import re
import shutil
import sqlite3
from pathlib import Path
from time import perf_counter

import duckdb
import numpy as np
import pandas as pd


def match(a,b):
    if list(a.columns)!=list(b.columns) or len(a)!=len(b):
        return False
    for col in a:
        if pd.api.types.is_numeric_dtype(a[col]) and pd.api.types.is_numeric_dtype(b[col]):
            if not np.isclose(a[col],b[col],atol=.01+1e-9,rtol=0,equal_nan=True).all():
                return False
        elif not a[col].fillna("").astype(str).equals(b[col].fillna("").astype(str)):
            return False
    return True


def top_per_city(s):
    ranked = s[["city","subscriber_id","monthly_charges_inr"]].sort_values(
        ["city","monthly_charges_inr","subscriber_id"], ascending=[True,False,True]).copy()
    g = ranked.groupby("city").monthly_charges_inr
    ranked["row_num"] = ranked.groupby("city").cumcount()+1
    ranked["rnk"] = g.rank(method="min",ascending=False).astype(int)
    ranked["dense_rnk"] = g.rank(method="dense",ascending=False).astype(int)
    ranked["city_avg_charges_inr"] = g.transform("mean")
    return ranked[ranked.row_num<=3].reset_index(drop=True)


def usage_trend(u):
    x = u.sort_values(["subscriber_id","month"]).copy()
    x["usage_oct_gb"] = x.data_gb
    x["usage_sep_gb"] = x.groupby("subscriber_id").data_gb.shift()
    x["usage_change_pct"] = ((x.data_gb-x.usage_sep_gb)*100/x.usage_sep_gb).round(2)
    x["usage_3m_avg_gb"] = x.groupby("subscriber_id").data_gb.transform(lambda a:a.rolling(3,min_periods=1).mean()).round(2)
    return x.loc[x.month.eq("2026-10"),["subscriber_id","usage_oct_gb","usage_sep_gb","usage_change_pct","usage_3m_avg_gb"]].reset_index(drop=True)


def run():
    outputs = Path("outputs")
    text = Path("queries.sql").read_text()
    parts = re.split(r"^-- name: (\w+)\s*$",text,flags=re.M)
    queries = dict(zip(parts[1::2],parts[2::2]))
    s = pd.read_csv("data/clean/subscribers.csv")
    p = pd.read_csv("data/plans.csv")
    t = pd.read_csv("data/clean/tickets.csv")
    u = pd.read_csv("data/clean/monthly_usage.csv")
    g = s.groupby("plan_id")
    q2 = g.agg(subscribers=("subscriber_id","size"),avg_charges_inr=("monthly_charges_inr","mean"),
               churn_rate_pct=("churned",lambda x:100*x.mean())).reset_index()
    q3 = p[["plan_id","plan_name"]].merge(g.size().rename("subscribers"),on="plan_id",how="left")
    q3["subscribers"] = q3.subscribers.fillna(0).astype(int)
    b=set(t.loc[t.category.eq("billing"),"subscriber_id"]); r=set(t.loc[t.category.eq("router"),"subscriber_id"])
    q5=pd.DataFrame([(len(b)+len(r),len(b|r),len(b&r),len(b-r))],columns=["n_union_all","n_union","n_intersect","n_billing_only"])
    results=[]; times=[]
    def record(q,engine,df):
        expected = pd.read_csv(outputs/f"sql_{q}.csv")
        results.append((q.split("_")[0],engine,len(expected),len(df),match(expected,df)))
    for q,df in [("q02_plan_summary",q2),("q03_plan_leftjoin",q3),("q05_set_operations",q5)]:
        record(q,"pandas",df)
    # DuckDB uses the same SQL window definitions but reads the source DataFrames.
    subscribers, monthly_usage = s,u
    duckdb.register("subscribers", subscribers)
    duckdb.register("monthly_usage", monthly_usage)
    with sqlite3.connect("data/care.db") as con:
        con.execute("PRAGMA foreign_keys=ON")
        unpaged = queries["q01_filter"].split("LIMIT")[0]
        count = len(pd.read_sql_query(unpaged,con))
        (outputs/"q01_unpaged_rows.txt").write_text(str(count)+"\n")
        for q,func in [("q07_top_per_city",lambda:top_per_city(s)),("q08_usage_trend",lambda:usage_trend(u))]:
            for engine,operation in [("SQLite",lambda:pd.read_sql_query(queries[q],con)),
                                     ("pandas",func),("DuckDB",lambda:duckdb.sql(queries[q]).df())]:
                start=perf_counter(); df=operation(); seconds=perf_counter()-start
                times.append((engine,q.split("_")[0],seconds))
                if engine=="pandas" or (engine=="DuckDB" and q.startswith("q07")):
                    record(q,engine.lower(),df)
    pd.DataFrame(results,columns=["query","engine","rows_sql","rows_other","match"]).to_csv(outputs/"sql_pandas_reconciliation.csv",index=False)
    pd.DataFrame(times,columns=["engine","query","seconds"]).to_csv(outputs/"engine_comparison.csv",index=False)
    shutil.copyfile(outputs/"sql_q09_features.csv",outputs/"subscriber_features.csv")


if __name__ == "__main__":
    run()
