"""Compare urgency-only and risk-aware care queues."""
import json
from pathlib import Path
import pandas as pd

OUT=Path("outputs")


def run():
    extracted=pd.read_csv(OUT/"extraction_results.csv").query("status=='accepted'")
    tickets=pd.read_csv("data/clean/tickets.csv")[["ticket_id","subscriber_id","created_at"]]
    scores=pd.read_csv(OUT/"churn_scores.csv")
    features=pd.read_csv(OUT/"subscriber_features.csv")
    data=extracted.merge(tickets,on="ticket_id",validate="one_to_one").merge(scores,on="subscriber_id",validate="many_to_one")
    data["urgency_rank"]=data.urgency.map({"urgent":0,"normal":1,"low":2})
    data["risk_rank"]=data.risk_band.map({"High":0,"Medium":1,"Low":2})
    urgency=data.sort_values(["urgency_rank","created_at","ticket_id"]).head(25)
    risk=data.sort_values(["urgency_rank","risk_rank","created_at","ticket_id"]).head(25)
    risk[["ticket_id","subscriber_id","urgency","issue_type","risk_band","churn_probability"]].to_csv(OUT/"priority_queue.csv",index=False)
    labels=features.set_index("subscriber_id").churned
    base=float(labels.mean())
    urgency_rate=float(labels.loc[urgency.subscriber_id.unique()].mean())
    risk_rate=float(labels.loc[risk.subscriber_id.unique()].mean())
    report=dict(base_churn_rate=base,urgency_only_distinct_subscribers=urgency.subscriber_id.nunique(),
                urgency_only_churn_rate=urgency_rate,risk_aware_distinct_subscribers=risk.subscriber_id.nunique(),
                risk_aware_churn_rate=risk_rate,risk_aware_lift=risk_rate/base,urgency_only_low_band_tickets=int(urgency.risk_band.eq("Low").sum()))
    (OUT/"queue_evaluation.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    run()
