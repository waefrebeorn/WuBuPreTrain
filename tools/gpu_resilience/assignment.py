"""Reassignment of a dead node's shards and data offsets.

When a node dies, its shards move to the remaining live nodes deterministically
(sorted by current shard load, then name). Each reassigned shard restarts at
the last committed token offset for that shard, so no committed token is
skipped and no uncommitted tail is double-counted. A validated plan always
covers every shard exactly once.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence


ASSIGNMENT_SCHEMA = "wubu.gpu_resilience.assignment"


class AssignmentError(RuntimeError):
    """Raised when a shard plan is inconsistent."""


@dataclass(frozen=True)
class ShardAssignment:
    node: str
    shards: tuple[int, ...]
    shard_offsets: Mapping[int, int]
    step: int = 0
    token_offset: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "node": self.node,
            "shards": list(self.shards),
            "shard_offsets": {str(k): int(v) for k, v in sorted(self.shard_offsets.items())},
            "step": int(self.step),
            "token_offset": int(self.token_offset),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ShardAssignment":
        return cls(
            node=str(payload["node"]),
            shards=tuple(int(s) for s in payload.get("shards", [])),
            shard_offsets={int(k): int(v) for k, v in dict(payload.get("shard_offsets", {})).items()},
            step=int(payload.get("step", 0)),
            token_offset=int(payload.get("token_offset", 0)),
        )


@dataclass(frozen=True)
class AssignmentPlan:
    epoch: int
    assignments: tuple[ShardAssignment, ...]
    reassigned_from: str | None = None

    def node_for_shard(self, shard: int) -> str:
        for assignment in self.assignments:
            if shard in assignment.shards:
                return assignment.node
        raise AssignmentError(f"shard {shard} is unassigned")

    def offset_for_shard(self, shard: int) -> int:
        for assignment in self.assignments:
            if shard in assignment.shards:
                return int(assignment.shard_offsets.get(shard, 0))
        raise AssignmentError(f"shard {shard} is unassigned")

    def offset_map(self) -> dict[int, int]:
        offsets: dict[int, int] = {}
        for assignment in self.assignments:
            for shard in assignment.shards:
                offsets[shard] = int(assignment.shard_offsets.get(shard, 0))
        return offsets

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema": ASSIGNMENT_SCHEMA,
            "epoch": int(self.epoch),
            "reassigned_from": self.reassigned_from,
            "assignments": [a.as_dict() for a in self.assignments],
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "AssignmentPlan":
        return cls(
            epoch=int(payload.get("epoch", 0)),
            assignments=tuple(
                ShardAssignment.from_dict(item) for item in payload.get("assignments", [])
            ),
            reassigned_from=payload.get("reassigned_from"),
        )


class ShardAssigner:
    """Deterministic shard allocator and dead-node reassignment."""

    def __init__(self, shard_count: int) -> None:
        if shard_count < 1:
            raise ValueError("shard_count must be >= 1")
        self.shard_count = int(shard_count)

    def _distribute(self, nodes: Sequence[str], shards: Iterable[int]) -> dict[str, list[int]]:
        ordered = sorted(dict.fromkeys(nodes))
        if not ordered:
            raise AssignmentError("cannot assign shards without live nodes")
        buckets: dict[str, list[int]] = {node: [] for node in ordered}
        cursor = 0
        for shard in sorted(shards):
            node = ordered[cursor % len(ordered)]
            buckets[node].append(shard)
            cursor += 1
        return buckets

    def initial(self, nodes: Sequence[str], *, epoch: int = 0) -> AssignmentPlan:
        buckets = self._distribute(nodes, range(self.shard_count))
        assignments = tuple(
            ShardAssignment(
                node=node,
                shards=tuple(shards),
                shard_offsets={shard: 0 for shard in shards},
            )
            for node, shards in sorted(buckets.items())
            if shards
        )
        plan = AssignmentPlan(epoch=epoch, assignments=assignments)
        self.validate(plan)
        return plan

    def reassign(
        self,
        plan: AssignmentPlan,
        dead_node: str,
        live_nodes: Sequence[str],
        *,
        committed_offsets: Mapping[int, int] | None = None,
        epoch: int | None = None,
    ) -> AssignmentPlan:
        committed = {
            int(k): int(v) for k, v in (committed_offsets or {}).items()
        }
        alive = sorted(set(live_nodes))
        if dead_node in alive:
            raise AssignmentError(f"dead node {dead_node} cannot be in live_nodes")
        if not alive:
            raise AssignmentError("no live nodes remain for reassignment")

        surviving: dict[str, ShardAssignment] = {}
        dead_shards: list[int] = []
        dead_offsets: dict[int, int] = {}
        for assignment in plan.assignments:
            if assignment.node == dead_node:
                dead_shards.extend(assignment.shards)
                for shard in assignment.shards:
                    dead_offsets[shard] = int(
                        committed.get(shard, assignment.shard_offsets.get(shard, 0))
                    )
            elif assignment.node in alive:
                offsets = {
                    shard: int(
                        committed.get(shard, assignment.shard_offsets.get(shard, 0))
                    )
                    for shard in assignment.shards
                }
                surviving[assignment.node] = ShardAssignment(
                    node=assignment.node,
                    shards=assignment.shards,
                    shard_offsets=offsets,
                    step=assignment.step,
                    token_offset=assignment.token_offset,
                )
            else:
                dead_shards.extend(assignment.shards)
                for shard in assignment.shards:
                    dead_offsets[shard] = int(
                        committed.get(shard, assignment.shard_offsets.get(shard, 0))
                    )

        existing_shards = {
            shard for assignment in surviving.values() for shard in assignment.shards
        }
        # Give reassigned shards to the least-loaded live node deterministically.
        load = {node: len(surviving.get(node, ShardAssignment(node, (), {})).shards) for node in alive}
        for shard in sorted(dead_shards):
            if shard in existing_shards:
                raise AssignmentError(f"shard {shard} assigned twice")
            target = min(alive, key=lambda name: (load[name], name))
            load[target] += 1
            existing = surviving.get(target)
            shards = tuple(sorted(set((existing.shards if existing else ())) | {shard}))
            offsets = dict(existing.shard_offsets) if existing else {}
            offsets[shard] = dead_offsets.get(shard, committed.get(shard, 0))
            surviving[target] = ShardAssignment(
                node=target,
                shards=shards,
                shard_offsets=offsets,
                step=existing.step if existing else 0,
                token_offset=existing.token_offset if existing else 0,
            )

        new_epoch = plan.epoch + 1 if epoch is None else int(epoch)
        new_plan = AssignmentPlan(
            epoch=new_epoch,
            assignments=tuple(surviving[node] for node in sorted(surviving)),
            reassigned_from=dead_node,
        )
        self.validate(new_plan)
        return new_plan

    def validate(self, plan: AssignmentPlan) -> None:
        seen: dict[int, str] = {}
        for assignment in plan.assignments:
            for shard in assignment.shards:
                if shard < 0 or shard >= self.shard_count:
                    raise AssignmentError(f"shard {shard} out of range")
                if shard in seen:
                    raise AssignmentError(
                        f"shard {shard} assigned to both {seen[shard]} and {assignment.node}"
                    )
                seen[shard] = assignment.node
                if shard not in assignment.shard_offsets:
                    raise AssignmentError(
                        f"shard {shard} on {assignment.node} missing data offset"
                    )
                if assignment.shard_offsets[shard] < 0:
                    raise AssignmentError(f"negative data offset for shard {shard}")
        missing = set(range(self.shard_count)) - set(seen)
        if missing:
            raise AssignmentError(f"unassigned shards: {sorted(missing)}")
