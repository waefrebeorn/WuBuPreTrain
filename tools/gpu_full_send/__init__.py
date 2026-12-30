"""WuBu GPU Full Send: free-GPU orchestration for AetherHub compute pools.

Modules:
  provider_registry  - the five free AetherHub GPU pools and their policies
  bundle             - deterministic source packager + SHA-256 manifest
  checkpoint_bridge  - atomic .wubu + sitrep.json sync, verify, and handoff
  remote_executor    - notebook-gateway executor (ModelScope / Radeon)
  us_gpu_executor    - Kaggle Dual T4 + Colab T4 executors
  orchestrator       - the ``wubu_gpu_full_send`` scheduler / CLI
"""

__all__ = [
    "provider_registry",
    "bundle",
    "checkpoint_bridge",
    "remote_executor",
    "us_gpu_executor",
    "orchestrator",
]
