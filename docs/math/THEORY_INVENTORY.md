# WuBu Nesting theory inventory (equations, definitions, theorems, claims)

Status: source-level inventory of `/workspace/wubu-sources/WuBuMath/docs/theory` (every
file, including `WuBu_Nesting.pdf` via `pdftotext`, `WuBuHypCD.tex`, `power_tower_*`,
`papers/`, `math_viz/`) and `/workspace/wubu-sources/WuBuMath/lean/WubuProofs`,
cross-checked against the live WuBuPreTrain tree at `ea7cc84`. This is an audit, not
a measured quality claim. Audit date: 2026-12-30.

**Citation convention:** every `src/...:line` citation in this file is
base-commit-relative to `ea7cc84`; merged source changes shift line numbers, so the
named symbol (`fast_exp_map_zero_sc`, `wubu_hclip_tangent`, `conf_reg_loss`, ...) is
authoritative and the line number is the historical anchor.

Status vocabulary (same as `docs/MATH_GAP_MAP.md`):

- **WIRED**: reached by the normal byte-LM trainer/inference path or an explicit live
  CLI flag with forward/backward wiring.
- **PARTIAL**: a live subset exists, or the construct is reachable only in a side
  path/flag-off option rather than the main hidden-state transition.
- **PRESENT-UNWIRED**: the owner's source implementation exists, but there is no caller
  in the live trainer or inference path.
- **MISSING**: no equivalent implementation or live operation exists in this tree.

`WuBu_Nesting.pdf` was extracted with `pdftotext -layout`; its text matches
`WuBu_Nesting.md` (549 lines, same 10-page structure and equation 1), so line
citations use the Markdown except where the PDF is the only source. `WuBuHypCD.tex`
carries the same paper with LaTeX equation numbers (`eq:exp_map_repeat`, relative
vector equation) and is cited separately for those equations.

## 1. Foundations: Poincaré ball, Möbius gyrogroup, curvature scaling

| # | Definition / equation / theorem | Source | WuBuPreTrain wiring | Status | Expected effect |
|---|---|---|---|---|---|
| 1 | Poincaré ball `H^n = {x: \|\|x\|\| < 1}` with conformal metric `g_x = 4⟨v,w⟩/(1-\|\|x\|\|²)²` | `WuBuMath/lean/WubuProofs/PoincareBall.lean:4-10,17-18,30-55`; `docs/theory/math_viz/01_nested_hyperbolic_spaces.py:16-24` | `src/wubu_model.c:1793` (`fast_exp_map_zero_sc`), ball-norm limit `include/wubu_model.h:66` | **WIRED** | baseline geometry; any change must preserve it |
| 2 | Geodesic distance from origin `d(0,x) = 2·arctanh(\|\|x\|\|) = log((1+r)/(1-r))` | `PoincareBall.lean:20-28`; `01_nested_hyperbolic_spaces.py:22-24` | geodesic vocabulary readout `src/wubu_model.c:3268-3325` (`wubu_geo_*`), confidence term `conf_reg_loss` `src/wubu_model.c:6146-6214` | **WIRED** | BPC via confidence regularizer; readout geometry |
| 3 | Curvature scaling `d_c(0,x) = d(0,x)/√c` (corrected 2026-07-10 after a false lemma) | `PoincareBall.lean:65-92` | `sqrt_c` scaling in `src/wubu_model.c:5988,6078` and curvature transport `src/wubu_space.c:514-560` | **WIRED** | BPC when per-layer/per-head curvature changes |
| 4 | Curvature-c Euclidean radius `r_e = tanh(√c·R/2)` | `PoincareBall.lean:94-130` | `fast_exp_map_zero_sc` `src/wubu_model.c:1793-1798` | **WIRED** | numerically stable boundary handling |
| 5 | 1-D Möbius addition with curvature `c` and exact ball preservation `(x⊕_c y)² < 1/c` | `WuBuMath/lean/WubuProofs/MobiusAdd.lean:13-36` | fused Möbius add `src/wubu_model.c:1800-1812`, backward `:1836-1865`, layer use `:6160-6185` | **WIRED** | core hidden-state transition |
| 6 | Gyroassociativity, inverse, zero identity and 1-D gyration identity | `WuBuMath/lean/WubuProofs/HyperbolicGyration.lean:19-76` | same live Möbius ops, plus `wubu_gyro_norm_clip` `src/wubu_space.c:303-330` | **WIRED** | correctness of chained Möbius transitions |
| 7 | Gyrovector space axioms (Ungar) underpinning all Poincaré operations | `docs/theory/03-wubu-nesting-paper.md:50` (ref [50]) | not named as a test in live tree | **PARTIAL** | numerical safety; no direct BPC lever |

## 2. Nested hyperbolic levels and adaptive geometry

| # | Definition / equation / theorem | Source | WuBuPreTrain wiring | Status | Expected effect |
|---|---|---|---|---|---|
| 8 | Nested Russian-doll chain `H^{n_1}_{c_1,s_1} ⊃ H^{n_2}_{c_2,s_2} ⊃ ...` | `docs/theory/WuBu_Nesting.md:230-248`; `03-wubu-nesting-paper.md:233-242`; `WuBuHypCD.tex:319-325`; `WuBu_Nesting.pdf` p.4 | per-layer curvature floors `src/wubu_model.c:1891-1907`, `--c-min-base/--c-min-ratio`; no actual nested-metric embedding | **PARTIAL** | capacity scaling: currently only curvature monotonicity, not nesting |
| 9 | Nesting condition as a chain: `dim_{i+1} ≤ dim_i` and `c_i·s_i² = c_{i+1}·s_{i+1}²` | `WuBuMath/lean/WubuProofs/NestedHyperbolicSpaces.lean:29-42`; golden chain `wubu-nesting-gift/lean/WuBuNestingGift.lean:47-96` | none | **MISSING** | stability and transferable shells (G2); enables isometric nesting |
| 10 | Nesting balls are nested sets when radii increase (`nested_balls`) | `NestedHyperbolicSpaces.lean:51-59`; `WuBuNestingGift.lean:32-39` | none at model level | **MISSING** | interpretability; prerequisite for shell routing |
| 11 | Learnable level curvature `c_i > 0` with constrained parameterization (`softplus+min`) | `WuBu_Nesting.md:244-245`; `03-wubu-nesting-paper.md:237`; `WuBuHypCD.tex:323` | `softplus` parameterization `src/wubu_model.c:1908-1911`, bounded `:1898-1907`; CLI `src/wubu_main.c:6632` region | **WIRED** | BPC via geometry fitting |
| 12 | Learnable level scale `s_i > 0` modulating tangent-space zoom | `WuBu_Nesting.md:246-248`; `03-wubu-nesting-paper.md:238-242`; `WuBuHypCD.tex:324-329` | none: live exp map uses fixed curvature only | **MISSING** | BPC / better shell radii; cheap scalar per level |
| 13 | Scale-aware exponential map `exp_{o,s}^{c}(v) = tanh(s·√c\|\|v\|\|/2)·v/(√c\|\|v\|\|)` (Eq. 1) and its inverse log map | `WuBu_Nesting.md:250-258`; `WuBuHypCD.tex:326-329`; `WuBu_Nesting.pdf` p.4 | `fast_exp_map_zero_sc` has no `s_i`; only `atanh`-based inverse exists indirectly via `wubu_curvature_transport_fwd` `src/wubu_space.c:514` | **PARTIAL** | learnable per-level density; moderate BPC |
| 14 | `φ`-progression curvature schedule `c_i = φ^{i-k}` | `NestedHyperbolicSpaces.lean:61-81`; `wubu-nesting-gift/lean/WuBuNestingGift.lean:42-96`; `power_tower_geometry.md:21` | `c_min_ratio` default φ `include/wubu_model.h:66`; `src/wubu_model.c:1891-1907` | **WIRED** as floor/init only, not learned schedule | initialization prior; safe, no cost |
| 15 | Projective dimensionality cascade `n_1 > n_2 > ...` (WuBu-S) | `WuBu Spatio-Temporal Nesting.md:119-140`; `docs/theory/04-spatio-temporal-findings.md:11` | fixed `d_model` per layer; no dimension cascade | **MISSING** | capacity/memory tradeoff; G6 vision/video |
| 16 | Complexity scaling `systole ~ 2·log(g)` analogy for geometric parameters | `04-spatio-temporal-findings.md:31-44` | none | **MISSING** | research analogy; unclear BPC effect |
| 17 | Golden-ratio decomposition / GAAD spiral sectoring | `math_viz/02_golden_ratio_decomposition.py:1-30`; `docs/theory/papers/GAAD-WuBu-ST1.md` | φ only as curvature floor/init; not a front-end | **MISSING** | modality front-end (G6), not G1 text BPC |
| 18 | Nested isometric transition `nest_transition_rescaled_isometry`: `√c₂·d_{c₂}(R(Tx),R(Ty)) = √c₁·d_{c₁}(x,y)` | `wubu-nesting-gift/lean/WuBuNestingGift.lean:227-250,287+` | none in live hidden path; merge has its own row projection `src/wubu_nest_merge.c:524-540` | **PRESENT-UNWIRED** | stability and checkpoint merging (G2) |

## 3. Tangent-space transition: log map, rotation, mapping, relative vectors

| # | Definition / equation / theorem | Source | WuBuPreTrain wiring | Status | Expected effect |
|---|---|---|---|---|---|
| 19 | Log map `Log^{c_i}_{o,s_i}` from ball to `T_o(H^{n_i})` and exp inverse | `WuBu_Nesting.md:269-275,488-495`; `03-wubu-nesting-paper.md:250-253`; `WuBuHypCD.tex:335-337` | zero-centred log/exp used by curvature transport `src/wubu_space.c:514-560` (flag off, CPU/stream/CUDA); live layer recurrence is in ball coordinates | **PARTIAL** | prerequisite for all tangent transitions |
| 20 | Learnable rotation `R_i ∈ SO(n_i)` (or unit quaternions for `n_i=4`) in `T_o(H^{n_i})` | `WuBu_Nesting.md:277-284`; `03-wubu-nesting-paper.md:255-264`; `WuBuHypCD.tex:339-341`; `math_viz/04_lie_group_nesting.py:11-14,31-65` | owner C11 reference `wubu-nesting-gift/c11/src/wubu_nest.c:9-52` only; no live caller in `src/` | **PRESENT-UNWIRED** | core of the theory; expected BPC/capacity; O(d²) or quaternion cost |
| 21 | Simultaneous rotation of primary vector, boundary vectors and descriptor (`v'=R v`, etc.) | `WuBu_Nesting.md:497-503`; `03-wubu-nesting-paper.md:264`; `WuBuHypCD.tex:341` | none live | **PRESENT-UNWIRED** | coherence of relative frames; BPC |
| 22 | Non-rotational mapping `T̃_i: T_o(H^{n_i}) → T_o(H^{n_{i+1}})` (MLP/linear, dimension change) | `WuBu_Nesting.md:286-293`; `03-wubu-nesting-paper.md:266-272`; `WuBuHypCD.tex:343-345`; `wubu-nesting-gift/c11/src/wubu_nest.c:54-75` | `w_in`/`w_out` dense maps `src/wubu_model.c:6040-6058`, but they are not an inter-level tangent transition | **PARTIAL** | BPC when paired with rotation |
| 23 | Full transition `T_{i→i+1} = T̃_i ∘ R_i` | `03-wubu-nesting-paper.md:26-29,375-382`; `WuBuHypCD.tex:158`; `wubu-nesting-gift/c11/src/wubu_nest.c:54-75` | none live | **PRESENT-UNWIRED** | core BPC / capacity lever |
| 24 | Relative vectors `d_{i+1,j,k} = v_{i+1} - v''_{b_{i,j,k}}` (Eq. 2) | `WuBu_Nesting.md:399-410`; `03-wubu-nesting-paper.md:274-281`; `WuBuHypCD.tex:347-353`; `wubu-nesting-gift/c11/src/wubu_nest.c:77-80` | none live | **PRESENT-UNWIRED** | richer next-level input; BPC |
| 25 | Hierarchical information flow into level `i+1`: main vector + aggregated relative vectors + descriptor + spread | `WuBu_Nesting.md:433-438`; `03-wubu-nesting-paper.md:305-311` | live layer consumes only residual and recurrent state; no multi-input geometry bundle | **PARTIAL** | BPC; architectural |
| 26 | Scale-aware aggregation of all level outputs (concat/pool/attention then project) | `WuBu_Nesting.md:440-447`; `03-wubu-nesting-paper.md:313-320` | residual stream + optional loop residual `src/wubu_model.c:5802-5815`; no cross-shell readout attention | **PARTIAL** | BPC; interpretability |
| 27 | Tangent-space transition algorithm (`A. Intra-level 1..4`, `B. Inter-level 1..4`) | `WuBu_Nesting.md:461-518`; `03-wubu-nesting-paper.md:322-384` | none as a block | **PRESENT-UNWIRED** | the composition that must be wired |

## 4. Boundary sub-manifolds, descriptors, spread, and intra-level flow

| # | Definition / equation / theorem | Source | WuBuPreTrain wiring | Status | Expected effect |
|---|---|---|---|---|---|
| 28 | Learnable boundary sub-manifolds `B_{i,j}` parameterized by points `{b_{i,j,k}} ⊂ H^{n_i}` (or origin tangent parameters) | `WuBu_Nesting.md:262-267`; `03-wubu-nesting-paper.md:244-248`; `WuBuHypCD.tex:331-333` | none live | **MISSING** | richer per-level context; BPC; param cost `k·n` |
| 29 | Boundary points transformed with `R_i` and `T̃_i` | `WuBu_Nesting.md:256-257,501-510`; `03-wubu-nesting-paper.md:248` | none live | **MISSING** | part of transition card |
| 30 | Learnable level descriptor `ld_i ∈ T_o(H^{n_i})` | `WuBu_Nesting.md:412-417`; `03-wubu-nesting-paper.md:283-288`; `WuBuHypCD.tex:355-357` | `src/wubu_nest_desc.c` `ldparam`; per-layer `L<n>.nest_desc`, CPU+CUDA | **WIRED (default ON)** `cfg.nest_descriptor`; GPU A/B queued (`docs/NEST_DESCRIPTOR_SPREAD.md`) | tiny param cost; BPC/context |
| 31 | Descriptor transformed to `ld_{i+1} = T̃_i(R_i(ld_i))` and passed to next level | `WuBu_Nesting.md:286-293,510-518` | `wubu_nest_desc_forward` + `nest_rot`, context add at slot boundary, CPU+CUDA | **WIRED (default ON)**; control `--nest-descriptor-control` | level identity across depth |
| 32 | Learnable spread scalar `σ_i > 0` passed as context to level `i+1` | `WuBu_Nesting.md:419-423`; `03-wubu-nesting-paper.md:290-294`; `wubu-nesting-gift/c11/src/wubu_nest.c:83-105` | `wubu_nest_desc_sigma` (softplus) in context + next tangent lift, CPU+CUDA | **WIRED (default ON)**; GPU A/B queued | uncertainty modulation; BPC |
| 33 | Intra-level tangent flow `F_i(v) = v + MLP_i(v)` or `F_i(v) = M_i v` | `WuBu_Nesting.md:425-431`; `03-wubu-nesting-paper.md:296-303` | live FFN/SwiGLU `src/wubu_model.c:6300+` is an unrelated Euclidean FFN; no per-level tangent flow field | **MISSING** | local dynamics; BPC |
| 34 | Neural-ODE variant of `F_i` | `WuBu_Nesting.md:431`; `03-wubu-nesting-paper.md:301` | `src/wubu_llb.c` integrator is a side path; no tangent flow | **MISSING** | BPC/interpretability; high cost |
| 35 | `Proc_i` intra-level processing combiner over (v_in, d_agg, ld_in, σ_prev) | `03-wubu-nesting-paper.md:322-353,376-384`; `WuBu_Nesting.md:461-485` | none | **MISSING** | core of wired transition |

## 5. Spatio-temporal dual nesting

| # | Definition / equation / theorem | Source | WuBuPreTrain wiring | Status | Expected effect |
|---|---|---|---|---|---|
| 36 | WuBu-S per-frame projective cascade to `s_t` | `WuBu Spatio-Temporal Nesting.md:115-140,182-196` | no live per-frame WuBu-S in byte LM; Omni side path uses other encoders | **MISSING** (G6) | modality encoding; G6 |
| 37 | WuBu-T temporal nested stack over `{s_t}` | `WuBu Spatio-Temporal Nesting.md:142-163,198-211` | live SSM/DeltaNet recurrence is temporal but Euclidean/un-nested (`src/wubu_model.c:6040-6185`) | **PARTIAL** (G6) | temporal/multimodal capacity |
| 38 | Coupling heads `flow_t`, diffusion denoise, action classifier | `WuBu Spatio-Temporal Nesting.md:165-173,218-254` | no live coupled implementation | **MISSING** (G6) | modality generation/recognition targets |
| 39 | Temporal tangent-space rotations `R_τ` capturing phase shifts | `WuBu Spatio-Temporal Nesting.md:158-161` | none | **MISSING** | temporal modeling; G6 |
| 40 | Temporal boundary primitives / level descriptors / flows | `WuBu Spatio-Temporal Nesting.md:151-156` | none | **MISSING** | dynamics interpretability |
| 41 | Dual-nested equations (A/B/C) | `WuBu Spatio-Temporal Nesting.md:176-215` | none | **MISSING** | implementation blueprint |

## 6. Fibre-bundle, connection, Lie-group structure

| # | Definition / equation / theorem | Source | WuBuPreTrain wiring | Status | Expected effect |
|---|---|---|---|---|---|
| 42 | `SO(n)` group, `so(n)` Lie algebra, `exp: so(n) → SO(n)` | `WuBuMath/lean/WubuProofs/FiberBundle.lean:23-33`; `math_viz/04_lie_group_nesting.py:31-65` | none live (only orthogonalization in optimizer `src/wubu_omni_reason.c:850` and Muon `src/wubu_riemann_opt.c:1860`) | **PRESENT-UNWIRED** | rotation primitive for nesting |
| 43 | Discrete connection `A_i = log(R_i^{-1} R_{i+1})` (finite-difference Maurer-Cartan) | `FiberBundle.lean:34-49` | none | **MISSING** | shell alignment; G2 merging |
| 44 | Curvature 2-form `F = dA + A∧A`; flat connection check | `FiberBundle.lean:81-98`; `math_viz/05_fiber_bundle_proof.py:1-30` | none | **MISSING** | path-independence diagnostics; stability |
| 45 | `so(3)` basis `Lx,Ly,Lz` and commutation `[Lx,Ly]=Lz` | `FiberBundle.lean:51-79` | none | **MISSING** | SO(3) rotation implementation |
| 46 | Bundle closure `R·S ∈ SO(3)` and `wubu_is_principal_bundle` | `FiberBundle.lean:112-134` | none | **MISSING** | proof-level only; no direct BPC |
| 47 | Parallel transport / holonomy around level loops | `math_viz/05_fiber_bundle_proof.py:1-30` | opt-in curvature transport `src/wubu_space.c:514-560`; not a loop holonomy | **PARTIAL** | stability; G1/G2 |

## 7. Holographic optimizer, soul/echo, symplectic structure

| # | Definition / equation / theorem | Source | WuBuPreTrain wiring | Status | Expected effect |
|---|---|---|---|---|---|
| 48 | Gradient decomposition `g = q·(2π) + r`, `q ∈ ℤ`, `r ∈ (-π,π]` | `HolographicOptimizer.lean:154-202`; `math_viz/03_poincare_clock.py:1-30`; `math_viz/06_symplectic_optimizer.py:10-55` | none | **PRESENT-UNWIRED** | exact low-precision accumulator / resume (G5/G2) |
| 49 | Cumulative `soul = Σq`, `echo = Σr`; exact total-gradient recovery | `HolographicOptimizer.lean:203-243` | none | **PRESENT-UNWIRED** | lossless resume; memory saving |
| 50 | Lazarus crash recovery: stored `(soul,echo)` recovers `Σg` | `HolographicOptimizer.lean:228-233` | generic checkpoint resume exists (`src/wubu_model.c:14475` config KV), but no soul/echo state | **MISSING** | G2/G5; no BPC effect |
| 51 | Symplectic Euler reading `H(q,p) = H₀ + H₁(p mod 2π)` and `{Σq,Σr}=1` | `math_viz/06_symplectic_optimizer.py:1-55` | none | **MISSING** | optimizer dynamics; speculative |
| 52 | Riemannian Adam / metric-aware Muon on ball parameters | `WuBuMath/include/wubu_radam.h`, `wubu_riemannian_adam.h`; `docs/RIEMANNIAN_READOUT_ADAM.md` | `wubu_radam_step` `src/wubu_space.c:2450`; full-row `wubu_riem_adamw_rows_step` `src/wubu_riemann_opt.c:1482` (flag off, CPU pilot neutral) | **PARTIAL** | BPC if retuned; pilot neutral |
| 53 | Conformal gradient clipping / curvature LR scaling | `wubu_hclip.h`; `docs/RIEMANNIAN_READOUT_ADAM.md` | `wubu_hclip_tangent` call `src/wubu_model.c:10111` | **WIRED** | stability |

## 8. Power tower and nested radial coordinates

| # | Definition / equation / theorem | Source | WuBuPreTrain wiring | Status | Expected effect |
|---|---|---|---|---|---|
| 54 | Nested radial reading `r_k = log^k N` as level-k Poincaré radius | `power_tower_geometry.md:9-35`; `power_tower_status.md:193-213` | `include/wubu_radial_tower.h`; `src/wubu_radial_tower.c`; `src/wubu_model.c` (`--radial-tower`) | **WIRED (ALL-ON default)** | allegory-derived positional feature `rho_k(p)=log1p^k(p/ctx)` wired into the nested-stack token input (CPU+CUDA backward, checkpoint KV + tensors) behind `--radial-tower 1`, learned positional-embedding control `2`, off `0`; GPU A/B queued (`docs/RADIAL_TOWER.md`) |
| 55 | Integrality equivalence `N ∈ ℤ ⇔ ∃n∈ℤ⁺, log⁴n = log⁴N` | `power_tower_geometry.md:39-58`; `PowerTower.lean:216-245` | none (not applicable to model) | **N/A** | none; non-claim |
| 56 | Proven bounds `log π>1`, `π^π>27`, `log L2>e`, `log⁴N∈(0,1)` | `PowerTower.lean:39-200`; `power_tower_status.md:122-143` | none | **N/A** | none; machine-checked analysis |
| 57 | Retired holonomy/integrality claim and its audit | `AUDIT_POWERTOWER.md:1-46`; `PowerTower.lean:247-264` | n/a | **N/A** | honesty guard only; do not cite as a proof |

## 9. Axiomatic-emergent formalism and philosophy

| # | Definition / equation / theorem | Source | WuBuPreTrain wiring | Status | Expected effect |
|---|---|---|---|---|---|
| 58 | Wubu Normal Form `Q = Σ_k q_k Π_i α_i^{E_{k,i}}`, `q_k ∈ ℚ` | `02-axiomatic-emergent-theory.md:34-38,173-177` | none | **N/A** | physics formalism; no ML lever |
| 59 | Golden Dynamic Axiom (`f''=f'+f ⇒ φ` governs) | `02-axiomatic-emergent-theory.md:44-48` | φ used as curvature floor/init `include/wubu_model.h:66` | **PARTIAL** (analogy) | init prior |
| 60 | "Geometry IS the architecture" + nested adaptive scales + SO(n) | `01-foundational-philosophy.md:9-20` | ball recurrence + curvature (above) | **PARTIAL** | north-star design |
| 61 | `HAKMEMQController` meta-control / adaptive strain engineering | `01-foundational-philosophy.md:34-40`; `04-spatio-temporal-findings.md:83-107` | live adaptive tangent beta and LR schedule are fixed rules, not Q-control | **MISSING** | training stability; G1 |
| 62 | Anisotropic transitions + resonant feature bands | `04-spatio-temporal-findings.md:45-66` | learned `w_in`/`w_out` can be anisotropic, but no resonance gating metric/regularizer | **MISSING** | BPC/interpretability |
| 63 | Opt-in curvature transport already measured on CPU (neutral) | `docs/LAYER_CURVATURE_TRANSPORT.md`; `src/wubu_space.c:514-560` | `--layer-transport`, default off | **PARTIAL** | G1; CPU A/B neutral, GPU pending |

## 10. Compression identity carried in the Lean bundle

| # | Definition / equation / theorem | Source | WuBuPreTrain wiring | Status | Expected effect |
|---|---|---|---|---|---|
| 64 | MLA factor identity `H·W_K − H·W_DKV·U_K = H·(W_K − W_DKV·U_K)` | `WuBuMath/lean/WubuProofs/MLACompression.lean:21-30`; `papers/DeepSeek-V2...md` | MLA KV budget helper `include/wubu_flex_infer.h:221-257` (helper only, not the live byte-LM path) | **PARTIAL** | memory (G3/G7) |

## Counts and verdict

Of the 64 catalogued items (excluding 4 **N/A** non-model physics/algebra results):

- **WIRED**: 9 (rows 1-6, 11, 14, 53: Poincaré foundations, Möbius, curvature
  scaling, learnable bounded curvature, curvature floors, conformal clipping; φ
  floor/init is WIRED as init only).
- **PARTIAL**: 14 (rows 7, 8, 13, 19, 22, 25, 26, 37, 47, 52, 59, 60, 63, 64: nested
  chain, tangent log-map/transport, transition mapping, hierarchical flow,
  aggregation, temporal stack, parallel transport, Riemannian optimizer, MLA helper,
  meta-control, anisotropy, etc.).
- **PRESENT-UNWIRED**: 11 (rows 18, 20, 21, 23, 24, 27, 30, 32, 42, 48, 49: nested
  isometric transition, SO(n) rotation, simultaneous rotation, full transition,
  relative vectors, transition algorithm, descriptor, spread, fibre bundle SO,
  holographic decomposition, soul/echo).
- **MISSING**: 26 (rows 9, 10, 12, 15, 16, 17, 28, 29, 31, 33, 34, 35, 36, 38, 39, 40,
  41, 43, 44, 45, 46, 50, 51, 54, 61, 62: learnable scale `s_i`, scale-aware exp
  equation 1, metric-preserving nesting condition, boundary sub-manifolds, `Proc_i`,
  intra-level tangent flow, WuBu-S/WuBu-T/heads, connection curvature, Lazarus
  recovery, resonance gating, nested radial encoding, etc.).
- **N/A**: 4 (rows 55-58: machine-checked power-tower analysis and the Wubu Normal
  Form physics formalism; non-model results).

The four per-status lists above are generated from the Status column of the tables;
the regression test `tests/test_theory_inventory.py` re-counts the tables and fails if
these totals drift.

The decisive fact for G1 is unchanged from `docs/MATH_GAP_MAP.md` but is now sharper:
**the actual WuBu Nesting transition — `T̃_i ∘ R_i` with simultaneous rotation of the
main vector, boundary points, level descriptor, relative vectors, and spread context —
is PRESENT-UNWIRED in the owner's C11 reference and absent from every live hidden-state
transition in `src/wubu_model.c`.** The live model is a gated Poincaré-ball recurrence
with per-layer curvature and optional transport; it is not yet a nested transition stack.
Wiring that transition (the `nest-*` cards) is therefore the top-ranked G1 work; the
independent pieces (descriptor/spread, boundary/relative, tangent flow, scale-aware
maps) are ranked after it, and the speculative pieces (power tower, resonance, symplectic
optimizer) are ranked last.

## Experiment cards

Concrete, self-contained implementation plans with matched-token GPU A/B, per-domain
BPC and efficiency ledgers live in [`research/math_cards_theory.json`](../../research/math_cards_theory.json).
They do not duplicate any id in `research/math_cards.json`. Win thresholds must be read
as adoption gates: no arm is a win until its own matched-token per-domain run prints
green; the ordering is an engineering prior, not evidence.

## Source coverage checklist

- `01-foundational-philosophy.md` — read, lines 1-52.
- `02-axiomatic-emergent-theory.md` — read, lines 1-215.
- `03-wubu-nesting-paper.md` — read, lines 1-515.
- `04-spatio-temporal-findings.md` — read, lines 1-168.
- `AUDIT_POWERTOWER.md` — read, lines 1-46.
- `README.md` — read, lines 1-150.
- `WuBu Spatio-Temporal Nesting.md` — read, lines 1-375.
- `WuBuHypCD.tex` — read, lines 1-471 (equations 326-329, 350-352).
- `WuBu_Nesting.md` — read, lines 1-719; `WuBu_Nesting.pdf` — `pdftotext` extracted,
  549 lines, matching.
- `power_tower_geometry.md`, `power_tower_status.md` — read.
- `math_viz/01..07` Python + `math_viz/lean/01..07` — read headers and theorem blocks.
- `papers/` — README plus DeepSeek/ViT/HNN/MoE notes; GAAD/DFT/DCT-WuBu, tailslayer notes.
- `lean/WubuProofs/*.lean` — all 8 files read (915 lines).
- `wubu-nesting-gift/c11/src/wubu_nest.c` and `lean/WuBuNestingGift.lean` — cross-checked
  for the present-unwired reference and isometry proofs.

## Non-claims

No BPC delta is claimed here. This file audits theory-to-code coverage only.
