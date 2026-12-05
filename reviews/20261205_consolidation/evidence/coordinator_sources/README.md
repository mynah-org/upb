# Preserved coordinator worker sources

These are byte-identical copies of the queue-worker source loaded on DGX1 and
DGX2 immediately before installing the source-identity admission check.

| file | host | SHA256 |
|---|---|---|
| `queue_worker_before_source_identity_dgx1.py` | DGX1 | `0cc26748e80064f534ea69761f482b642c4663c401e194c99756cd1c59d6e73c` |
| `queue_worker_before_source_identity_dgx2.py` | DGX2 | `0cc26748e80064f534ea69761f482b642c4663c401e194c99756cd1c59d6e73c` |

The reconciled worker is versioned in `research/upb/scripts/queue_worker.py` and
is installed at the existing coordinator path on both hosts. Replacing the
file did not interrupt a training process; the workers were restarted only
after confirming that their queues contained no running entry.
