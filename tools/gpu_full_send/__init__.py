"""WuBu GPU Full Send: free-GPU orchestration for AetherHub compute pools.

Modules:
  provider_registry  - the five free AetherHub GPU pools and their policies
  bundle             - deterministic source packager + SHA-256 manifest
  checkpoint_bridge  - atomic .wubu + sitrep.json sync, verify, and handoff
  orchestrator       - the ``wubu_gpu_full_send`` scheduler / CLI
"""

__all__ = [
    "provider_registry",
    "bundle",
    "checkpoint_bridge",
    "orchestrator",
]
