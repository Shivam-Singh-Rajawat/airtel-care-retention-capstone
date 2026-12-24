"""Create a constrained relational database and exercise its constraints."""
import sqlite3
from pathlib import Path
import pandas as pd

DB = Path("data/care.db")


def build():
    DB.unlink(missing_ok=True)
    with sqlite3.connect(DB) as con:
        con.execute("PRAGMA foreign_keys = ON")
        con.executescript(Path("schema.sql").read_text())
        tables = {}
        for name in ["plans", "subscribers", "agents", "tickets", "monthly_usage"]:
            folder = "data" if name in ("plans","agents") else "data/clean"
            df = pd.read_csv(f"{folder}/{name}.csv", dtype={"phone":str})
            if name == "subscribers":
                df = df.loc[:, ~df.columns.str.endswith(("_imputed", "_mismatch", "_invalid"))].copy()
                df["autopay"] = df.autopay.map({"Yes":1,"No":0})
            df.to_sql(name, con, if_exists="append", index=False)
            tables[name] = int(con.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0])
        pd.DataFrame(tables.items(), columns=["table","rows"]).to_csv("outputs/db_counts.csv",index=False)
        actual = con.execute("SELECT * FROM subscribers WHERE subscriber_id='S0001'").fetchone()
        columns = [r[1] for r in con.execute("PRAGMA table_info(subscribers)")]
        source = dict(zip(columns, actual))
        base = dict(source, subscriber_id="S9998", phone="9999999998")
        def insert_sub(values):
            names = ",".join(values)
            placeholders = ",".join("?" for _ in values)
            con.execute(f"INSERT INTO subscribers ({names}) VALUES ({placeholders})",tuple(values.values()))
        tests = [
            ("fk_unknown_plan", lambda: insert_sub(dict(base,plan_id="P99"))),
            ("pk_duplicate", lambda: insert_sub(dict(base,subscriber_id="S0001"))),
            ("unique_phone", lambda: insert_sub(dict(base,phone=source["phone"]))),
            ("not_null_name", lambda: insert_sub(dict(base,name=None))),
            ("fk_unknown_subscriber", lambda: con.execute(
                "INSERT INTO tickets SELECT 'T9999','S9999',created_at,category,channel,priority,city,agent_id,resolution_hours,text FROM tickets LIMIT 1"))]
        results = []
        for name, attempt in tests:
            con.execute("SAVEPOINT test")
            try:
                attempt()
                results.append((name,False,"No exception"))
            except sqlite3.IntegrityError as exc:
                results.append((name,True,str(exc)))
            finally:
                con.execute("ROLLBACK TO test")
                con.execute("RELEASE test")
        con.execute("SAVEPOINT test")
        defaults = {k:v for k,v in base.items() if k not in ("country","support_calls_30d")}
        insert_sub(defaults)
        country,calls = con.execute("SELECT country,support_calls_30d FROM subscribers WHERE subscriber_id='S9998'").fetchone()
        results.append(("defaults",False,f"country={country};support_calls_30d={calls}"))
        con.execute("ROLLBACK TO test")
        con.execute("RELEASE test")
        pd.DataFrame(results,columns=["test","raised","message"]).to_csv("outputs/constraint_tests.csv",index=False)


if __name__ == "__main__":
    build()
