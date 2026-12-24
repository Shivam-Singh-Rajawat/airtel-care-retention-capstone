"""Fetch all pages from the offline ticket service with bounded retries."""
import json
import os
import time
from pathlib import Path

import requests
from mock_api import MockTicketAPI


def fetch_all(api, per_page=50, sleep=time.sleep):
    stats = dict(raw_rows_fetched=0, unique_tickets=0, duplicates_removed=0,
                 api_calls=0, pages_with_data=0, rate_limited_429=0,
                 timeouts=0, simulated_wait_seconds=0)
    headers = {"Authorization": "Bearer " + os.environ.get("CARE_API_TOKEN", "demo-key")}
    page, failures, rows = 1, 0, []
    while True:
        stats["api_calls"] += 1
        try:
            response = api.get(page=page, per_page=per_page, headers=headers)
        except requests.exceptions.Timeout:
            stats["timeouts"] += 1
            wait = 2 ** failures
        else:
            if response.ok:
                payload = response.json()
                if not payload:
                    break
                rows.extend(payload)
                stats["pages_with_data"] += 1
                page += 1
                failures = 0
                continue
            if response.status_code != 429:
                raise RuntimeError(f"HTTP {response.status_code}")
            stats["rate_limited_429"] += 1
            wait = int(response.headers.get("Retry-After", 2 ** failures))
        failures += 1
        if failures >= 5:
            raise RuntimeError(f"Page {page}: five failures")
        sleep(wait)
        stats["simulated_wait_seconds"] += wait
    unique = {}
    for row in rows:
        unique.setdefault(row["ticket_id"], row)
    stats.update(raw_rows_fetched=len(rows), unique_tickets=len(unique),
                 duplicates_removed=len(rows) - len(unique))
    return list(unique.values()), stats


def run():
    rows, stats = fetch_all(MockTicketAPI(), sleep=lambda s: None)
    # Remove the header in a fresh mock instance to exercise the same error path.
    class NoAuthAPI(MockTicketAPI):
        def get(self, page=1, per_page=50, headers=None):
            return super().get(page=page, per_page=per_page, headers={})

    api = NoAuthAPI()
    try:
        fetch_all(api, sleep=lambda s: None)
    except RuntimeError as exc:
        stats["auth_failure_status"] = int(str(exc).split()[-1])
        stats["auth_failure_retried"] = api.calls > 1
    Path("outputs").mkdir(exist_ok=True)
    Path("outputs/ingest_report.json").write_text(json.dumps(stats, indent=2) + "\n")
    return rows


if __name__ == "__main__":
    run()
