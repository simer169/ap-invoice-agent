"""Resume every thread that has a RUN_REQUESTED row but no parked_invoices row (stalled)."""

import psycopg

from ap_agent.config import get_database_url
from ap_agent.graph.run import main as run_main

SQL = """
select a.ref
from agent.audit_log a
where a.action = 'RUN_REQUESTED'
  and not exists (select 1 from agent.parked_invoices p where p.thread_id = a.ref)
"""

with psycopg.connect(get_database_url()) as conn:
    thread_ids = [row[0] for row in conn.execute(SQL)]

print(f"stalled threads: {len(thread_ids)}")
failed = []
for tid in thread_ids:
    print(f"\n=== resuming {tid}")
    try:
        run_main(["--resume", tid])
    except Exception as exc:  # noqa: BLE001 - keep going; report at the end
        print(f"FAILED {tid}: {exc}")
        failed.append(tid)

print(f"\ndone: {len(thread_ids) - len(failed)} resumed, {len(failed)} failed")
for tid in failed:
    print("  failed:", tid)
