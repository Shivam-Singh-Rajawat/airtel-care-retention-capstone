"""Audit, clean and validate the three source tables."""
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import pandas as pd
from part_a_ingest import run as ingest
from schema_check import missing, SCHEMA, validate_record

OUT = Path("outputs")
CLEAN = Path("data/clean")
COLS = """subscriber_id name phone city plan_id contract tenure_months monthly_charges_inr
support_calls_30d autopay signup_date cancellation_reason retention_offer_declined churned
tenure_months_imputed monthly_charges_inr_imputed support_calls_30d_imputed billing_mismatch signup_date_invalid""".split()
NUM = ["tenure_months", "monthly_charges_inr", "support_calls_30d", "total_billed_inr",
       "retention_offer_declined", "churned"]


def audit(raw, plans):
    t = pd.to_numeric(raw.tenure_months, errors="coerce")
    c = pd.to_numeric(raw.monthly_charges_inr, errors="coerce")
    b = pd.to_numeric(raw.total_billed_inr, errors="coerce")
    no_exact = raw.drop_duplicates()
    counts = {
        "rows": len(raw), "exact_duplicate_rows": int(raw.duplicated().sum()),
        "key_duplicate_rows_after_exact": int(no_exact.subscriber_id.duplicated().sum()),
        **{f"missing_{col}": int(raw[col].map(missing).sum()) for col in
           ["tenure_months", "monthly_charges_inr", "support_calls_30d", "plan_id"]},
        "contract_distinct_raw": raw.contract.nunique(), "city_distinct_raw": raw.city.nunique(),
        "tenure_out_of_range": int((t.notna() & ~t.between(1, 72)).sum()),
        "monthly_charges_not_positive": int(c.le(0).sum()),
        "billing_total_mismatch": int((t.between(1, 72) & c.gt(0) & b.ne(t*c)).sum()),
        "unparseable_signup_date": int(pd.to_datetime(raw.signup_date, errors="coerce", format="mixed").isna().sum()),
        "unknown_plan_id": int((~raw.plan_id.map(missing) & ~raw.plan_id.isin(plans)).sum())
    }
    pd.DataFrame(counts.items(), columns=["check", "value"]).to_csv(OUT/"audit_report.csv", index=False)


def validation(frame, stage):
    counts = Counter()
    bad = 0
    for record in frame.to_dict("records"):
        errors = validate_record(record, SCHEMA)
        counts.update(errors)
        bad += bool(errors)
    return [(stage, *key, count) for key, count in sorted(counts.items())] + [(stage, "ALL", "rows_with_any_violation", bad)]


def clean_subscribers(raw, plans):
    df = raw.copy()
    for col in df:
        df[col] = df[col].str.strip().str.replace(r"\s+", " ", regex=True)
        if col != "cancellation_reason":
            df[col] = df[col].replace(["", "NA", "null", "None"], pd.NA)
    df["name"] = df.name.str.title()
    df["phone"] = df.phone.str.replace(r"\D", "", regex=True).str[-10:]
    df["contract"] = df.contract.str.lower().str.replace(" ", "-").replace("mnth-to-month", "month-to-month")
    df["city"] = df.city.str.title()
    before = len(df)
    df = df.drop_duplicates(keep="first")
    exact = before-len(df)
    before = len(df)
    df = df.sort_values("last_updated", kind="stable").drop_duplicates("subscriber_id", keep="last").copy()
    stale = before-len(df)
    rejected = df[~df.plan_id.isin(plans)].copy()
    rejects = [("subscriber", r.subscriber_id, "missing_plan_id" if pd.isna(r.plan_id) else "unknown_plan_id")
               for r in rejected.itertuples()]
    df = df[df.plan_id.isin(plans)].copy()
    for col in NUM:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["tenure_months"] = df.tenure_months.where(df.tenure_months.between(1, 72))
    df["monthly_charges_inr"] = df.monthly_charges_inr.where(df.monthly_charges_inr.gt(0))
    log = dict(exact_duplicates_dropped=exact, stale_key_duplicates_dropped=stale, rejected_subscribers=len(rejected))
    for col in NUM[:3]:
        df[col+"_imputed"] = df[col].isna()
        log["imputed_"+col] = int(df[col+"_imputed"].sum())
        replacement = df.groupby("plan_id")[col].transform("median") if col == "monthly_charges_inr" else df[col].median()
        df[col] = df[col].fillna(replacement)
    parsed = pd.to_datetime(df.signup_date, errors="coerce", format="mixed")
    df["signup_date_invalid"] = parsed.isna()
    df["signup_date"] = parsed.dt.strftime("%Y-%m-%d").fillna("")
    df["billing_mismatch"] = (~df.tenure_months_imputed & ~df.monthly_charges_inr_imputed &
                              df.total_billed_inr.ne(df.tenure_months*df.monthly_charges_inr))
    for col in ["tenure_months", "support_calls_30d", "retention_offer_declined", "churned"]:
        df[col] = df[col].astype(int)
    log.update(billing_mismatch_flagged=int(df.billing_mismatch.sum()),
               signup_date_invalid_flagged=int(df.signup_date_invalid.sum()), subscribers_out=len(df))
    return df.sort_values("subscriber_id")[COLS].reset_index(drop=True), rejects, log


def experiment(df):
    known = df[~df.monthly_charges_inr_imputed].reset_index(drop=True)
    idx = random.Random(7).sample(range(len(known)), 200)
    holdout = known.loc[idx]
    rest = known.drop(idx)
    predictions = [rest.monthly_charges_inr.mean(), rest.monthly_charges_inr.median(),
                   holdout.plan_id.map(rest.groupby("plan_id").monthly_charges_inr.median())]
    rows = [(name, (holdout.monthly_charges_inr-pred).abs().mean())
            for name, pred in zip(["global_mean", "global_median", "plan_median"], predictions)]
    pd.DataFrame(rows, columns=["strategy", "mae_inr"]).to_csv(OUT/"imputation_experiment.csv", index=False)


def clean_once(raw, plans):
    """Run the full cleaning pipeline, including tickets and monthly usage."""
    df, rejects, log = clean_subscribers(raw, plans)
    df.to_csv(CLEAN/"subscribers.csv", index=False)
    tickets = pd.DataFrame(ingest())
    # Keep the original ISO timestamp representation while validating it.
    tickets["created_at"] = pd.to_datetime(tickets.created_at, errors="raise").dt.strftime("%Y-%m-%dT%H:%M:%S")
    usage = pd.read_csv("data/monthly_usage.csv")
    bad_t = tickets[~tickets.subscriber_id.isin(df.subscriber_id)]
    bad_u = usage[~usage.subscriber_id.isin(df.subscriber_id)]
    rejects += [("ticket", r.ticket_id, "orphan_subscriber") for r in bad_t.itertuples()]
    rejects += [("monthly_usage", r.subscriber_id+"|"+r.month, "orphan_subscriber") for r in bad_u.itertuples()]
    tickets = tickets.drop(bad_t.index).sort_values("ticket_id")
    usage = usage.drop(bad_u.index).sort_values(["subscriber_id","month"])
    tickets.to_csv(CLEAN/"tickets.csv", index=False)
    usage.to_csv(CLEAN/"monthly_usage.csv", index=False)
    pd.DataFrame(rejects, columns=["entity","record_id","reason"]).to_csv(OUT/"rejected_rows.csv",index=False)
    log.update(tickets_out=len(tickets), usage_rows_out=len(usage), rejected_tickets=len(bad_t),
               rejected_usage_rows=len(bad_u))
    return df, log


def run():
    OUT.mkdir(exist_ok=True)
    CLEAN.mkdir(exist_ok=True)
    raw = pd.read_csv("data/raw_subscribers.csv", dtype=str, keep_default_na=False)
    plans = pd.read_csv("data/plans.csv").plan_id
    audit(raw, plans)
    hashes = []
    for _ in range(2):
        df, log = clean_once(raw, plans)
        # Hash each of the three independently regenerated clean tables.
        hashes.append([hashlib.sha256((CLEAN/f"{name}.csv").read_bytes()).hexdigest()
                       for name in ("subscribers", "tickets", "monthly_usage")])
    if hashes[0] != hashes[1]:
        raise RuntimeError("Full clean pipeline produced different files on repeated runs")
    log.update(sha256_run1=hashes[0][0], sha256_run2=hashes[1][0])
    clean_text = pd.read_csv(CLEAN/"subscribers.csv", dtype=str, keep_default_na=False)
    pd.DataFrame(validation(raw,"raw")+validation(clean_text,"clean"),
                 columns=["stage","field","rule","violations"]).to_csv(OUT/"validation_report.csv", index=False)
    (OUT/"clean_log.json").write_text(json.dumps(log,indent=2)+"\n")
    experiment(df)


if __name__ == "__main__":
    run()
