"""Synchronized low-communication training cluster for WuBu.

Coordinates real ``wubu_fast`` training across free/preemptible nodes
(Kaggle, Colab, a local CPU host) using DiLoCo-style outer synchronization
over actual ``.wubu`` checkpoints, a pluggable transport
(local directory or Hugging Face repo), leases/heartbeats, staleness limits,
delta validation and a held-out BPC rollback gate.
"""

SCHEMA_CLUSTER = "wubu.sync_cluster.cluster"
SCHEMA_NODE = "wubu.sync_cluster.node"
SCHEMA_HEARTBEAT = "wubu.sync_cluster.heartbeat"
SCHEMA_LEASE = "wubu.sync_cluster.lease"
SCHEMA_ROUND = "wubu.sync_cluster.round"
SCHEMA_DELTA = "wubu.sync_cluster.delta"
SCHEMA_OUTER = "wubu.sync_cluster.outer_report"
SCHEMA_GATE = "wubu.sync_cluster.gate"
SCHEMA_RESULT = "wubu.sync_cluster.result"
SCHEMA_REPORT = "wubu.sync_cluster.final_report"
SCHEMA_TRANSPORT = "wubu.sync_cluster.transport"

# Also hosts the G2 free-GPU provider registry and selection helpers.
