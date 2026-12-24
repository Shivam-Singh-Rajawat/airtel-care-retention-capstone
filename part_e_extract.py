"""Validate and retry mock ticket extraction, then measure the cost of retries."""
import json
from pathlib import Path
import pandas as pd
from contract import clean_for_prompt,build_prompt,parse,check
from mock_llm import mock_extract

OUT=Path("outputs")


def extract(ticket_id,text,max_attempts):
    feedback=""; chars=0; reason=""
    for attempt in range(1,max_attempts+1):
        prompt=build_prompt(text,feedback); chars+=len(prompt)
        raw=mock_extract(prompt,ticket_id,attempt)
        try:
            result=parse(raw)
        except ValueError as exc:
            reason="parse"; problem=str(exc)
        else:
            problems=check(result)
            if not problems:
                return dict(ticket_id=ticket_id,status="accepted",attempts=attempt,failure_reason="",
                            issue_type=result["issue_type"],urgency=result["urgency"]),chars
            reason="validation"; problem="; ".join(problems)
        feedback="Your previous response was invalid: "+problem
    return dict(ticket_id=ticket_id,status="rejected",attempts=max_attempts,failure_reason=reason,issue_type="",urgency=""),chars


def run():
    sample=pd.read_csv("data/clean/tickets.csv").sort_values("ticket_id").head(300)
    cleaned=sample.text.map(clean_for_prompt)
    before=int(sample.text.str.len().sum()); after=int(cleaned.str.len().sum())
    (OUT/"prompt_cleaning.json").write_text(json.dumps(dict(chars_before=before,chars_after=after,reduction_pct=100*(before-after)/before),indent=2)+"\n")
    trade=[]
    for attempts in [1,2,3]:
        result=[extract(tid,text,attempts) for tid,text in zip(sample.ticket_id,cleaned)]
        df=pd.DataFrame([r for r,_ in result])
        accepted=int(df.status.eq("accepted").sum())
        trade.append((attempts,accepted,len(df)-accepted,df.attempts.mean(),sum(c for _,c in result)))
        if attempts==2:
            df.to_csv(OUT/"extraction_results.csv",index=False)
            expected=sample.category.replace({"router":"technical","roaming":"technical","sim":"technical"}).to_numpy()
            mask=df.status.eq("accepted")
            agreement=float(df.loc[mask,"issue_type"].eq(expected[mask]).mean())
            (OUT/"extraction_quality.json").write_text(json.dumps(dict(accepted=accepted,issue_type_agreement=agreement),indent=2)+"\n")
    pd.DataFrame(trade,columns=["max_attempts","accepted","rejected","mean_attempts","prompt_chars"]).to_csv(OUT/"extraction_tradeoff.csv",index=False)


if __name__=="__main__":
    run()
