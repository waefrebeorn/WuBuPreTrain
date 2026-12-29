# WuBu micros

Every micro-arch link WaefreBeorn sends lands here. A micro is one tiny,
self-contained AI module WuBu can kernel-graft: phonemizer + duration/pitch net +
spectrum net + DSP source in ~26 KiB, weights included, zero imports.

## Card states

- `FILED` — link read, reference vendored, graft not started.
- `PLANNED` — C11 graft plan written against existing owners.
- `GRAFTED` — C11 module lands behind its own gate.
- `GATED` — all-modality canvas/codec acceptance passes before any pretrain claim.

## Rules

- Vendor reference only: `third_party/<name>/` carries `UPSTREAM_SHA`, upstream
  LICENSE intact, and a doc saying it is documentation, not an execution path.
- The upstream Python never runs the loop. Absorb the ideas into C11; port the
  parts that decide behaviour behind `make test_<name>`.
- Search the tree before writing anything that smells like a copy; reuse the
  packed-table/seed-expansion owner instead of a second implementation.
- Audio out routes through the all-modality canvas/codec contract before
  pretrain claims.
- Online research every step; cite what the source says in the card.
