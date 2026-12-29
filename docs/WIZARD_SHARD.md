# Fail-Closed Wizard Teacher-Shard Validation

The wizard distillation loop absorbs teacher tensors from safetensors shards
before it can validate the student. `wubu_wizard_shard` now treats the teacher
shard as untrusted input and fails closed at the shard boundary instead of
handing an ambiguous, truncated, or non-finite tensor to Poincaré absorption.

This is **parser and value validation of untrusted teacher input**, not a
provenance or semantic-safety guarantee. `__metadata__` remains untrusted text
even when it is well-formed. A structurally valid shard can still contain
arbitrary values by design (the safetensors spec explicitly does not check
tensor values); that is why the finite scan is a separate caller opt-in.

## Format invariants checked

The reader enforces the safetensors manifest invariants that matter for
bounded, unambiguous teacher reads:

- **Bounded header** — the 8-byte little-endian header length is checked
  against `WuBuShardValidationCfg.max_header_bytes` (default `64 MiB` in
  `wubu_shard_validation_default_cfg()`, caller-overridable; `0` disables the
  cap) before any header allocation.
- **Duplicate tensor names rejected** — two entries with the same key are
  counted in `duplicate_names` and rejected by default.
- **Disjoint tensor spans** — `data_offsets` spans are interpreted as
  half-open `[begin, end)` intervals; overlapping spans are counted in
  `overlapping_spans` and rejected by default.
- **Out-of-bounds / truncated spans rejected** — every span is checked
  against the real file size (`data_base + data_offsets[1] <= file_size` and
  overflow-safe `data_begin + data_len <= file_size`). Truncated payloads
  increment `out_of_bounds_spans` and are rejected.
- **Shape / dtype / offset arithmetic** — shape-product overflow,
  `numel * dtype_size` overflow, zero dtype size, descending offsets and
  byte-span mismatches are rejected before any read.
- **Metadata shape** — `__metadata__` must be a JSON object and may appear at
  most once. Its contents are deliberately not trusted or interpreted.
- **Finite tensor values (opt-in)** — the streaming finite scan decodes the
  selected tensor (or all tensors) through `wubu_shard_read_tensor_slice()` in
  `WUBU_SHARD_SLICE_BUF_BYTES`-bounded chunks and counts `NaN`, `+Inf`, and
  `-Inf`. With `require_finite = true`, any non-finite value fails closed.

`wubu_shard_read_tensor_slice()` also uses `shard->file_size` whenever a
non-NULL shard is supplied, so a mismatched span is rejected before any file
read. Passing `shard == NULL` retains the legacy raw-read semantics that
callers must opt into explicitly.

## Config and report

`WuBuShardValidationCfg` (defaults only in
`wubu_shard_validation_default_cfg()`):

| Field | Default | Meaning |
| --- | --- | --- |
| `max_header_bytes` | `64 MiB` | Header JSON byte cap; `0` means no cap. |
| `max_values_scan` | `0` | Per-tensor element cap for the finite scan; `0` means scan all. A tensor over the cap fails closed. |
| `require_finite` | `true` | Finite scan rejects any NaN / ±Inf. |
| `reject_duplicate_names` | `true` | Duplicate keys fail the manifest. |
| `reject_overlapping_spans` | `true` | Overlapping `[begin,end)` spans fail the manifest. |
| `reject_out_of_bounds` | `true` | Spans past `file_size` fail the manifest. |

`WuBuShardValidationReport` counts:

`tensors_checked`, `duplicate_names`, `overlapping_spans`,
`out_of_bounds_spans`, `values_scanned`, `nan_values`, `inf_values`,
`header_bytes`, and `ok`. Initialize it with
`wubu_shard_validation_report_init()`; repeated validation calls accumulate
into the same report.

## API

- `wubu_shard_validate_manifest(shard, file_size, cfg, report)` — validates a
  parsed manifest against a known file size.
- `wubu_shard_load_header_cfg(path, cfg, out, report)` — resolves the real
  file size first, enforces `max_header_bytes`, parses the manifest, and
  validates all spans against EOF.
- `wubu_shard_validate_values(path, shard, tensor, cfg, report)` — streams one
  tensor (`tensor != NULL`) or every tensor (`tensor == NULL`) through the
  bounded slice reader and counts/ rejects non-finite values.
- `wubu_shard_load_header(path, out)` — hardened default path used by wizard
  training. It applies the structural checks by default, so existing teacher
  loads fail closed without changes to `wubu_wizard_train.*`. The finite scan
  remains an explicit opt-in call.

## Measured before and after

The reproduction used a header-only two-tensor JSON with duplicate key `"a"`,
overlapping `[0,8]` spans, and a separate 62-byte file (8-byte length + 54-byte
single-tensor header, zero payload) for the truncation check.

Before the fix (commit `aee0891`):

```text
parse_header_buf rc=0 count=2 name0=a name1=a
load_header rc=0 file_size=62 data_base=62 out_of_bounds=1
```

After the fix:

```text
parse_header_buf rc=-1 count=0
load_header rc=-1 file_size=0 data_base=0 out_of_bounds=0
```

The focused gate reports the per-case validation counters on the new branch:

```text
./scripts/wubu_wizard_shard_gate.py --self-test
clean_control        accepted=true  dup=0 ovl=0 oob=0 val=4 nan=0 inf=0 hdr=55
duplicate_names      accepted=false dup=1 ovl=0 oob=0 val=0 nan=0 inf=0 hdr=110
overlapping_spans    accepted=false dup=0 ovl=1 oob=0 val=0 nan=0 inf=0 hdr=109
truncated_payload    accepted=false dup=0 ovl=0 oob=1 val=0 nan=0 inf=0 hdr=55
oversized_header     accepted=false dup=0 ovl=0 oob=0 val=0 nan=0 inf=0 hdr=55
nan_value            accepted=false dup=0 ovl=0 oob=0 val=4 nan=1 inf=0 hdr=55
posinf_value         accepted=false dup=0 ovl=0 oob=0 val=4 nan=0 inf=1 hdr=55
neginf_value         accepted=false dup=0 ovl=0 oob=0 val=4 nan=0 inf=1 hdr=55
bad_dtype_size       accepted=false dup=0 ovl=0 oob=0 val=0 nan=0 inf=0 hdr=55
shape_offset_overflow accepted=false dup=0 ovl=0 oob=0 val=0 nan=0 inf=0 hdr=72
```

A clean control validates end to end:

```text
./test_wizard_shard --validate clean.safetensors --require-finite
WUBU_WIZARD_SHARD_VALIDATE_JSON {"accepted":true,"tensors_checked":1,
  "duplicate_names":0,"overlapping_spans":0,"out_of_bounds_spans":0,
  "values_scanned":2,"nan_values":0,"inf_values":0,"header_bytes":54,"ok":true}
```

## Verification and status

```sh
make -j4 test_wizard_shard
./test_wizard_shard
./scripts/check_all_headers.sh
./scripts/wubu_wizard_shard_gate.py --self-test
```

No model-quality improvement is claimed. D10/D11/D12 and long-context NIAH
(`2/4 = 50%`, one-sided `p = 0.2617`) remain **`CONFIRMED_WEAKNESS`** unless a
real checkpoint beats chance at `p < 0.05`.