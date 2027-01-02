# WuBu mathematical function inventory

Status: source-derived inventory of every exported function in the WuBuMath C library. Audit date: 2026-12-30.

## Scope and method

Read all **148** files in `WuBuMath/src/math` and all **4** files in `WuBuMath/src/physics` (152 files, **510 exported function definitions**, **506 unique names**; four names are defined in two files with different signatures). For every function this inventory records the defining `file:line`, a one-line summary of the computation, the nearest live `WuBuPreTrain` implementation/call site (or `none`), the wiring status, and the expected effect axis.

**Direct-call result:** a whole-tree symbol search for all 506 exported WuBuMath names in `WuBuPreTrain/src`, `include` and `Makefile` returns **0 direct callers**. WuBuPreTrain does not compile or link `WuBuMath/src/math`. Therefore every `WIRED` or `PARTIAL` row below denotes a **live reimplementation of the same mathematical construct**, not a foreign-function call. `PRESENT-UNWIRED` means the source exists in WuBuMath but no equivalent has been wired into the live model path.

Live-path references are `path:symbol` anchors (the cited line must hold a call or definition of that symbol), and `tests/test_math_inventory_refs.py` asserts anchor resolution plus the verified symbol per construct. Status legend: **WIRED** = equivalent math is on the normal trainer/inference path; **PARTIAL** = a live subset exists or it is only reachable behind an off-by-default flag/side module; **PRESENT-UNWIRED** = source exists, no live caller; **MISSING** = no implementation in WuBuMath/src/math (listed separately at the end for equation-level gaps).

## Headline counts

- Files read: 152 (148 math + 4 physics). Exported functions: 510 (506 unique names).
- WIRED: 23 | PARTIAL: 67 | PRESENT-UNWIRED: 420 | MISSING: 0 in this file list (see missing-equation table below).
- Live wiring is concentrated in the hyperbolic core, curvature scheduler, conformal clipping, Riemannian Adam rows, ball attention, spherical stacking and the curvature router. The 225 codec/signal/modality functions have no G1 trainer caller.

| Section | Functions | WIRED | PARTIAL | PRESENT-UNWIRED |
|---|---:|---:|---:|---:|
| Hyperbolic geometry, manifolds, and rotations | 141 | 21 | 26 | 94 |
| Optimizers and stability | 13 | 2 | 11 | 0 |
| Attention, layers, and positional math | 53 | 0 | 16 | 37 |
| Graph, clustering, tree, and retrieval geometry | 45 | 0 | 6 | 39 |
| Codec, signal, and modality math | 225 | 0 | 1 | 224 |
| Quantum, topological, and representation algebra | 9 | 0 | 0 | 9 |
| Physics integrators | 4 | 0 | 0 | 4 |
| Evaluation, monitoring, and utilities | 20 | 0 | 7 | 13 |

## Hyperbolic geometry, manifolds, and rotations

Core metric, Möbius, exponential/logarithm, Lorentz, nested, rotational and transport math.

| Source (file:line) | Exported function | What it computes | WuBuPreTrain live path | Status | Expected effect |
|---|---|---|---|---|---|
| `src/math/wubu_cancelfree.c:3` | `wubu_cf_poincare_dist` | Cancellation-free Poincaré distance d_c(u,v) via the stable 1+2c//u-v//²/((1-c//u//²)(1-c//v//²)) form. | `src/wubu_space.c:wubu_poincare_dist` | **PARTIAL** | BPC |
| `src/math/wubu_cancelfree.c:14` | `wubu_cf_lorentz_dist` | Cancellation-free Lorentz distance acosh(-<u,v>_L). | `src/wubu_sphere_layers.c:wubu_sphere_hyperboloid_distance` | **PARTIAL** | BPC |
| `src/math/wubu_curvature.c:3` | `wubu_curvature_step` | Bounded scalar-curvature gradient step K <- clip(K - lr*grad, Kmin, Kmax). | none | **PRESENT-UNWIRED** | BPC |
| `src/math/wubu_curvature_schedule.c:3` | `wubu_curvature_schedule` | Warmup + exponential curvature schedule K(t)=K_init*exp(-0.1t) clamped to [K_min,K_max]. | `src/wubu_model.c:wubu_shell_curvature_objective` | **WIRED** | BPC |
| `src/math/wubu_dualquat.c:20` | `wubu_dq_create` | Build a unit dual quaternion from axis-angle rotation and 3-vector translation. | none | **PRESENT-UNWIRED** | BPC/capacity |
| `src/math/wubu_dualquat.c:42` | `wubu_dq_get_translation` | Extract translation t=2*q_d*conj(q_r) from a dual quaternion. | none | **PRESENT-UNWIRED** | BPC/capacity |
| `src/math/wubu_dualquat.c:56` | `wubu_dq_transform` | Apply a dual-quaternion rigid transform (rotation + translation) to a 3D point. | none | **PRESENT-UNWIRED** | BPC/capacity |
| `src/math/wubu_dualquat.c:80` | `wubu_dq_slerp` | Normalize and linearly interpolate two dual quaternions (ScLERP approximation). | none | **PRESENT-UNWIRED** | BPC/capacity |
| `src/math/wubu_einstein_midpoint.c:5` | `wubu_einstein_midpoint` | Weighted Einstein midpoint of hyperboloid points with time-coordinate weights gamma_i=x_i0. | `src/wubu_space.c:wubu_einstein_midpoint_poincare` | **WIRED** | BPC |
| `src/math/wubu_entail2.c:22` | `wubu_ec_aperture` | Hyperbolic entailment-cone half-angle alpha(p) from Ganea et al. | none | **PRESENT-UNWIRED** | BPC/capacity |
| `src/math/wubu_entail2.c:36` | `wubu_ec_entailed` | Return 1 iff child is inside parent's entailment cone. | none | **PRESENT-UNWIRED** | BPC/capacity |
| `src/wubu_euclidparam.c:83` | `wubu_ep_to_ball` | Map unconstrained z in R^D to ball point `R tanh(sqrt(c) r / 2) z / r`, `R = 1/sqrt(c)`. | `src/wubu_model.c:wubu_ep_row_fwd` | **WIRED** | BPC/capacity |
| `src/wubu_euclidparam.c:91` | `wubu_ep_from_ball` | Inverse Euclidean parametrization (origin log map). | `tests/test_wubu_euclidparam.c:wubu_ep_from_ball` | **PARTIAL** | BPC/capacity |
| `src/wubu_euclidparam.c:174` | `wubu_ep_sgd_step` | Plain Euclidean SGD step on the unconstrained parametrization z. | `tests/test_wubu_euclidparam.c:wubu_ep_sgd_step` | **PARTIAL** | BPC/capacity |
| `src/wubu_euclidparam.c:166` | `wubu_ep_distance` | Geodesic distance monitored through the Euclidean parametrization. | `tests/test_wubu_euclidparam.c:wubu_ep_distance` | **PARTIAL** | BPC/capacity |
| `src/math/wubu_expmap.c:7` | `wubu_poincare_exp` | Base-point Poincaré exponential map exp_x(v). | `src/wubu_space.c:wubu_exp_map_x` | **PARTIAL** | BPC |
| `src/math/wubu_expmap.c:15` | `wubu_poincare_log` | Base-point Poincaré logarithmic map (near x). | `src/wubu_space.c:wubu_log_map_x` | **PARTIAL** | BPC |
| `src/math/wubu_geodesic_path.c:29` | `wubu_gp_point` | Möbius geodesic point γ(t)=x0 ⊕ (t ⊗ (⊖x0 ⊕ x1)). | none | **PRESENT-UNWIRED** | BPC |
| `src/math/wubu_geodesic_path.c:58` | `wubu_gp_path` | Sample num_steps+1 points along the Möbius geodesic from x0 to x1. | none | **PRESENT-UNWIRED** | BPC |
| `src/math/wubu_gromov_delta.c:3` | `wubu_gromov_delta` | Compute Gromov four-point hyperbolicity delta from a distance matrix. | none | **PRESENT-UNWIRED** | BPC/capacity |
| `src/math/wubu_gyro.c:8` | `wubu_gyro_add` | Möbius gyrovector addition x (+) y under curvature c. | `src/wubu_space.c:wubu_mobius_add; src/wubu_model.c:fast_mobius_add` | **WIRED** | BPC |
| `src/math/wubu_gyro.c:15` | `wubu_gyro_norm` | Gyrovector norm //x//. | `src/wubu_space.c:wubu_gyro_norm_clip` | **WIRED** | BPC |
| `src/math/wubu_gyro.c:16` | `wubu_gyro_scalar_mul` | Gyrovector scalar multiplication tanh(t*atanh(sqrt(c)//x//)) * x/(sqrt(c)//x//). | `src/wubu_space.c:wubu_exp_map_zero; src/wubu_space.c:wubu_log_map_zero` | **WIRED** | BPC |
| `src/math/wubu_hmix.c:33` | `wubu_hm_hyper_dist` | Hyperbolic factor geodesic distance on a product manifold. | none | **PRESENT-UNWIRED** | BPC/capacity |
| `src/math/wubu_hmix.c:44` | `wubu_hm_product_dist` | Product-manifold distance sqrt(d_H^2 + d_S^2). | none | **PRESENT-UNWIRED** | BPC/capacity |
| `src/math/wubu_hmix.c:52` | `wubu_hm_project` | Project hyperbolic and spherical factors back onto their manifolds. | none | **PRESENT-UNWIRED** | BPC/capacity |
| `src/math/wubu_holonomy.c:2` | `wubu_holonomy_apply` | Apply an orthogonal holonomy matrix R to vector v. | none | **PRESENT-UNWIRED** | BPC/capacity |
| `src/math/wubu_horopca.c:22` | `wubu_horopca` | Hyperbolic PCA: Fréchet mean, tangent projection at mean, principal components. | none | **PRESENT-UNWIRED** | BPC/capacity |
| `src/math/wubu_hyp_dist.c:4` | `wubu_poincare_dist` | Poincaré ball geodesic distance d_c(u,v). | `src/wubu_space.c:wubu_poincare_dist; src/wubu_model.c:wubu_geo_logits_fwd` | **WIRED** | BPC |
| `src/math/wubu_hyp_dist.c:14` | `wubu_lorentz_dist` | Lorentz hyperboloid distance acosh(-<u,v>_L). | `src/wubu_sphere_layers.c:wubu_sphere_hyperboloid_distance` | **PARTIAL** | BPC |
| `src/math/wubu_hyperbolic.c:41` | `wubu_poincare_clip` | Project x strictly inside the Poincaré ball of curvature c. | `src/wubu_space.c:wubu_ball_project` | **WIRED** | BPC |
| `src/math/wubu_hyperbolic.c:70` | `wubu_expmap` | Origin exponential map exp_0^c(v). | `src/wubu_space.c:wubu_exp_map_zero` | **WIRED** | BPC |
| `src/math/wubu_hyperbolic.c:104` | `wubu_logmap` | Origin logarithmic map log_0^c(y). | `src/wubu_space.c:wubu_log_map_zero` | **WIRED** | BPC |
| `src/math/wubu_hyperbolic.c:162` | `wubu_expmap_scaled` | Scale-aware origin exponential map exp_0^c(scale*v). | `src/wubu_space.c:wubu_exp_map_zero; src/wubu_space.c:wubu_log_map_zero` | **WIRED** | BPC |
| `src/math/wubu_hyperbolic.c:197` | `wubu_logmap_scaled` | Scale-aware origin logarithmic map log_0^c(y)/scale. | `src/wubu_space.c:wubu_exp_map_zero; src/wubu_space.c:wubu_log_map_zero` | **WIRED** | BPC |
| `src/math/wubu_hyperbolic.c:249` | `wubu_mobius_add` | Möbius addition x (+) y on the Poincaré ball. | `src/wubu_space.c:wubu_mobius_add` | **WIRED** | BPC |
| `src/math/wubu_hyperbolic.c:289` | `wubu_egrad2rgrad` | Convert Euclidean gradient to Riemannian gradient g_R=lambda_x^2*g_E. | `src/wubu_riemann_opt.c:wubu_riem_riemannian_grad` | **PARTIAL** | BPC |
| `src/math/wubu_hyperbolic.c:316` | `wubu_hyperbolic_distance` | Hyperbolic distance via Möbius norm //(-x) (+) y//. | `src/wubu_space.c:wubu_poincare_dist` | **WIRED** | BPC |
| `src/math/wubu_klein_model.c:3` | `wubu_klein_dist` | Klein-model distance acosh((1-<u,v>)/sqrt((1-/u/^2)(1-/v/^2))). | none | **PRESENT-UNWIRED** | BPC/capacity |
| `src/math/wubu_lorentz.c:11` | `lorentz_inner` | Minkowski inner product -a0*b0 + sum a_i*b_i. | none | **PRESENT-UNWIRED** | BPC/capacity |
| `src/math/wubu_lorentz.c:18` | `lorentz_norm2` | Lorentz squared norm <x,x>_L. | none | **PRESENT-UNWIRED** | BPC/capacity |
| `src/math/wubu_lorentz.c:22` | `lorentz_distance` | Lorentz distance acosh(-<x,y>_L). | none | **PRESENT-UNWIRED** | BPC/capacity |
| `src/math/wubu_lorentz.c:28` | `lorentz_exp0` | Lorentz exponential map at the origin. | none | **PRESENT-UNWIRED** | BPC/capacity |
| `src/math/wubu_lorentz.c:44` | `lorentz_log0` | Lorentz logarithmic map at the origin. | none | **PRESENT-UNWIRED** | BPC/capacity |
| `src/math/wubu_lorentz.c:59` | `lorentz_exp` | Base-point Lorentz exponential map exp_p(v). | none | **PRESENT-UNWIRED** | BPC/capacity |
| `src/math/wubu_lorentz.c:77` | `lorentz_log` | Base-point Lorentz logarithmic map log_p(x). | none | **PRESENT-UNWIRED** | BPC/capacity |
| `src/math/wubu_lorentz.c:87` | `lorentz_nested_embed` | Nested isometric embed H^m -> H^{m+1} by appending a zero spatial coordinate. | none | **PRESENT-UNWIRED** | BPC/capacity |
| `src/math/wubu_lorentz.c:94` | `lorentz_nested_project` | Nested projection H^n -> H^m by truncating coordinates. | none | **PRESENT-UNWIRED** | BPC/capacity |
| `src/math/wubu_lorentz_clip.c:22` | `wubu_lc_minkowski_ip` | Lorentz Minkowski inner product for CLIP similarity. | none | **PRESENT-UNWIRED** | BPC/capacity |
| `src/math/wubu_lorentz_clip.c:30` | `wubu_lc_distance` | Lorentz distance acosh(-<a,b>_L). | none | **PRESENT-UNWIRED** | BPC/capacity |
| `src/math/wubu_lorentz_clip.c:41` | `wubu_lc_lift` | Lift Euclidean vector to hyperboloid with L(x,x)=-1/c. | none | **PRESENT-UNWIRED** | BPC/capacity |
| `src/math/wubu_lorentz_clip.c:50` | `wubu_lc_project` | Fix time coordinate of a hyperboloid point to satisfy L(x,x)=-1/c. | none | **PRESENT-UNWIRED** | BPC/capacity |
| `src/math/wubu_lorentz_explog.c:4` | `wubu_lorentz_exp` | Lorentz exponential map exp_x(v) on the hyperboloid. | none | **PRESENT-UNWIRED** | BPC/capacity |
| `src/math/wubu_lorentz_explog.c:16` | `wubu_lorentz_log` | Lorentz logarithmic map log_x(y) on the hyperboloid. | none | **PRESENT-UNWIRED** | BPC/capacity |
| `src/math/wubu_lorentz_poincare.c:9` | `lorentz_to_poincare` | Exact hyperboloid-to-Poincaré projection y=x_i/(x_0+1). | `src/wubu_sphere_layers.c:wubu_sphere_hyperboloid_to_poincare` | **PARTIAL** | BPC |
| `src/math/wubu_lorentz_poincare.c:20` | `poincare_to_lorentz` | Exact Poincaré-to-hyperboloid lift x_0=(1+/y/²)/(1-/y/²), x_i=2y_i/(1-/y/²). | `src/wubu_sphere_layers.c:wubu_sphere_poincare_to_hyperboloid` | **PARTIAL** | BPC |
| `src/math/wubu_manifold.c:32` | `manifold_geodesic` | RK4 integration of the geodesic equation using Christoffel symbols. | none | **PRESENT-UNWIRED** | BPC/capacity |
| `src/math/wubu_manifold.c:89` | `manifold_exp` | Exponential map approximated by 200-step RK4 geodesic integration. | none | **PRESENT-UNWIRED** | BPC/capacity |
| `src/math/wubu_manifold.c:94` | `manifold_geodesic_length` | Numerical length of a geodesic trajectory. | none | **PRESENT-UNWIRED** | BPC/capacity |
| `src/math/wubu_manifold.c:148` | `sphere_christoffel` | Christoffel symbols of S^2 in spherical coordinates. | none | **PRESENT-UNWIRED** | BPC/capacity |
| `src/math/wubu_manifold.c:161` | `make_sphere` | Construct a sphere manifold descriptor for the RK4 integrator. | none | **PRESENT-UNWIRED** | BPC/capacity |
| `src/math/wubu_manifold_ad.c:27` | `manifold_fd_grad` | Central finite-difference gradient of a scalar function. | none | **PRESENT-UNWIRED** | analysis |
| `src/math/wubu_manifold_ad.c:33` | `manifold_riemannian_grad` | Conformal Riemannian gradient g/lambda^2. | `src/wubu_riemann_opt.c:wubu_riem_riemannian_grad` | **PARTIAL** | BPC |
| `src/math/wubu_manifold_ad.c:49` | `manifold_ad_check_grad` | Compare analytical conformal gradient with finite differences. | none | **PRESENT-UNWIRED** | analysis |
| `src/math/wubu_mobius_add.c:4` | `wubu_mobius_add` | Möbius addition x (+) y on the Poincaré ball. | `src/wubu_space.c:wubu_mobius_add` | **WIRED** | BPC |
| `src/math/wubu_mobius_scalar.c:4` | `wubu_mobius_scalar` | Möbius scalar multiplication r (x) x. | `src/wubu_space.c:wubu_exp_map_zero; src/wubu_space.c:wubu_log_map_zero` | **WIRED** | BPC |
| `src/math/wubu_mrp.c:4` | `wubu_quat_to_mrp` | Convert unit quaternion to modified Rodrigues parameters. | none | **PRESENT-UNWIRED** | BPC/capacity |
| `src/math/wubu_mrp.c:11` | `wubu_mrp_to_quat` | Convert modified Rodrigues parameters to unit quaternion. | none | **PRESENT-UNWIRED** | BPC/capacity |
| `src/math/wubu_nested_ball.c:5` | `wubu_nested_scale` | Rescale a point by golden-ratio shell factor phi^level via Möbius scalar multiplication. | `src/wubu_model.c:wubu_shell_curvature_init` | **WIRED** | capacity |
| `src/math/wubu_parallel_transport.c:17` | `wubu_lambda_factor` | Conformal factor lambda_x=2/(1-c//x//²). | `src/wubu_space.c:wubu_parallel_transport` | **PARTIAL** | BPC/capacity |
| `src/math/wubu_parallel_transport.c:38` | `wubu_parallel_transport_to_p` | Parallel transport a tangent vector from origin to point p. | `src/wubu_space.c:wubu_parallel_transport` | **PARTIAL** | BPC/capacity |
| `src/math/wubu_parallel_transport.c:59` | `wubu_parallel_transport_to_origin` | Parallel transport a tangent vector from point p to origin. | `src/wubu_space.c:wubu_parallel_transport` | **WIRED** | BPC |
| `src/math/wubu_parallel_transport.c:77` | `wubu_parallel_transport` | Parallel transport of v from p to q (via origin formula). | `src/wubu_space.c:wubu_parallel_transport` | **WIRED** | BPC |
| `src/math/wubu_poincare_explog.c:9` | `wubu_poincare_exp` | Base-point Poincaré exponential map exp_x(v). | `src/wubu_space.c:wubu_exp_map_x` | **PARTIAL** | BPC |
| `src/math/wubu_poincare_explog.c:30` | `wubu_poincare_log` | Base-point Poincaré logarithmic map (near x). | `src/wubu_space.c:wubu_log_map_x` | **PARTIAL** | BPC |
| `src/math/wubu_poincare_geom.c:43` | `poincare_exp` | General Poincaré exponential map exp_p^c(v). | `src/wubu_space.c:wubu_exp_map_x` | **PARTIAL** | BPC |
| `src/math/wubu_poincare_geom.c:63` | `poincare_log` | General Poincaré logarithmic map log_p^c(x). | `src/wubu_space.c:wubu_log_map_x` | **PARTIAL** | BPC |
| `src/math/wubu_poincare_geom.c:77` | `poincare_distance` | Poincaré distance with numerical guards. | `src/wubu_space.c:wubu_poincare_dist` | **PARTIAL** | BPC |
| `src/math/wubu_poincare_geom.c:86` | `manifold_lambda` | Conformal metric factor for hyperbolic/spherical/Euclidean kind. | `src/wubu_riemann_opt.c:wubu_riem_conformal` | **PARTIAL** | BPC |
| `src/math/wubu_poincare_geom.c:93` | `manifold_sectional_curvature` | Sectional curvature (-c, +c or 0) for the manifold kind. | none | **PRESENT-UNWIRED** | analysis |
| `src/math/wubu_poincare_geom.c:99` | `manifold_scalar_curvature` | Scalar curvature K*N*(N-1). | none | **PRESENT-UNWIRED** | analysis |
| `src/math/wubu_poincare_geom.c:104` | `manifold_ricci` | Ricci tensor K*(N-1)*metric. | none | **PRESENT-UNWIRED** | analysis |
| `src/math/wubu_poincare_geom.c:111` | `manifold_christoffel` | Christoffel symbol from conformal factor derivatives. | none | **PRESENT-UNWIRED** | analysis |
| `src/math/wubu_prodman.c:24` | `wubu_pm_hyper_dist` | Hyperbolic factor distance of a product-manifold point pair. | none | **PRESENT-UNWIRED** | BPC |
| `src/math/wubu_prodman.c:36` | `wubu_pm_product_dist` | Product distance sqrt(d_hyp^2 + d_euc^2). | none | **PRESENT-UNWIRED** | BPC |
| `src/math/wubu_prodman.c:51` | `wubu_pm_project` | Clamp hyperbolic factor and leave Euclidean factor unchanged. | none | **PRESENT-UNWIRED** | BPC |
| `src/math/wubu_prodman.c:62` | `wubu_pm_init_random` | Small random initialization for product-manifold embeddings. | none | **PRESENT-UNWIRED** | BPC |
| `src/math/wubu_product_space.c:3` | `wubu_product_pack` | Concatenate Euclidean, hyperbolic and spherical factors into one product tuple. | none | **PRESENT-UNWIRED** | BPC |
| `src/math/wubu_ptc.c:5` | `wubu_ptc_average` | Arithmetic mean of a stack of vectors. | none | **PRESENT-UNWIRED** | BPC/capacity |
| `src/math/wubu_pv_space.c:5` | `wubu_pv_add` | Einstein velocity addition in the proper-velocity model. | `src/wubu_sphere_layers.c:wubu_sphere_poincare_to_proper_velocity; src/wubu_sphere_layers.c:wubu_sphere_proper_velocity_to_poincare` | **PARTIAL** | capacity |
| `src/math/wubu_qspline.c:30` | `wubu_qsp_slerp` | SLERP between two unit quaternions. | none | **PRESENT-UNWIRED** | BPC/capacity |
| `src/math/wubu_qspline.c:53` | `wubu_qsp_catmull` | Catmull-Rom spline through four keyframe quaternions. | none | **PRESENT-UNWIRED** | BPC/capacity |
| `src/math/wubu_qspline.c:76` | `wubu_qsp_trajectory` | Sample a quaternion trajectory from keyframes at global parameter t. | none | **PRESENT-UNWIRED** | BPC/capacity |
| `src/math/wubu_quaternion.c:15` | `vec3_dot` | 3-vector dot product. | none | **PRESENT-UNWIRED** | BPC/capacity |
| `src/math/wubu_quaternion.c:19` | `vec3_norm` | 3-vector Euclidean norm. | none | **PRESENT-UNWIRED** | BPC/capacity |
| `src/math/wubu_quaternion.c:23` | `vec3_normalize` | Normalize a 3-vector. | none | **PRESENT-UNWIRED** | BPC/capacity |
| `src/math/wubu_quaternion.c:35` | `vec3_cross` | 3-vector cross product. | none | **PRESENT-UNWIRED** | BPC/capacity |
| `src/math/wubu_quaternion.c:45` | `quat_from_axis_angle` | Axis-angle to unit quaternion. | none | **PRESENT-UNWIRED** | BPC/capacity |
| `src/math/wubu_quaternion.c:63` | `quat_multiply` | Hamilton quaternion product. | none | **PRESENT-UNWIRED** | BPC/capacity |
| `src/math/wubu_quaternion.c:76` | `quat_conjugate` | Quaternion conjugate. | none | **PRESENT-UNWIRED** | BPC/capacity |
| `src/math/wubu_quaternion.c:89` | `quat_rotate_vector` | Rotate a 3-vector by quaternion q v q*. | none | **PRESENT-UNWIRED** | BPC/capacity |
| `src/math/wubu_quaternion.c:108` | `quat_normalize` | Normalize quaternion; identity fallback on zero norm. | none | **PRESENT-UNWIRED** | BPC/capacity |
| `src/math/wubu_quaternion.c:124` | `quat_slerp` | Shortest-path quaternion SLERP (lerp fallback for small angles). | none | **PRESENT-UNWIRED** | BPC/capacity |
| `src/math/wubu_quaternion_ops.c:32` | `wubu_hamilton_product` | Hamilton product of two quaternions. | none | **PRESENT-UNWIRED** | G2 merge |
| `src/math/wubu_quaternion_ops.c:40` | `wubu_hamilton_product_batch` | Batched Hamilton product for N quaternions. | none | **PRESENT-UNWIRED** | BPC/capacity |
| `src/math/wubu_quaternion_ops.c:47` | `wubu_quat_conjugate` | Quaternion conjugate (w,-x,-y,-z). | none | **PRESENT-UNWIRED** | BPC/capacity |
| `src/math/wubu_quaternion_ops.c:55` | `wubu_quat_norm_sq` | Squared quaternion norm. | none | **PRESENT-UNWIRED** | BPC/capacity |
| `src/math/wubu_quaternion_ops.c:60` | `wubu_quat_norm` | Quaternion norm. | none | **PRESENT-UNWIRED** | BPC/capacity |
| `src/math/wubu_quaternion_ops.c:65` | `wubu_quat_normalize` | Normalize quaternion to unit length. | none | **PRESENT-UNWIRED** | BPC/capacity |
| `src/math/wubu_quaternion_ops.c:79` | `wubu_quat_is_unit` | Check whether quaternion norm is near 1. | none | **PRESENT-UNWIRED** | BPC/capacity |
| `src/math/wubu_quaternion_ops.c:97` | `wubu_quat_rotate_vector` | Rotate a vector by a quaternion. | none | **PRESENT-UNWIRED** | BPC/capacity |
| `src/math/wubu_quaternion_ops.c:121` | `wubu_quat_rotate_dual` | Rotate a vector by p v q (dual-quaternion style). | none | **PRESENT-UNWIRED** | BPC/capacity |
| `src/math/wubu_quaternion_ops.c:139` | `wubu_quat_rotate_batch` | Batched quaternion vector rotation. | none | **PRESENT-UNWIRED** | BPC/capacity |
| `src/math/wubu_quaternion_ops.c:155` | `wubu_quat_slerp` | Quaternion SLERP with shortest-arc handling. | none | **PRESENT-UNWIRED** | BPC/capacity |
| `src/math/wubu_quaternion_ops.c:207` | `wubu_quat_exp` | Quaternion exponential exp(v). | none | **PRESENT-UNWIRED** | BPC/capacity |
| `src/math/wubu_quaternion_ops.c:223` | `wubu_quat_log` | Quaternion logarithm log(q). | none | **PRESENT-UNWIRED** | BPC/capacity |
| `src/math/wubu_quaternion_ops.c:249` | `wubu_poincare_exp_map` | Origin Poincaré exponential map exp_0^c(v). | `src/wubu_space.c:wubu_exp_map_zero` | **WIRED** | BPC |
| `src/math/wubu_quaternion_ops.c:264` | `wubu_poincare_log_map` | Origin Poincaré logarithmic map log_0^c(y). | `src/wubu_space.c:wubu_log_map_zero` | **WIRED** | BPC |
| `src/math/wubu_quaternion_ops.c:291` | `wubu_nesting_transition` | Log map, quaternion rotation in tangent space, curvature change and re-exp for nested ball transition. | none | **PRESENT-UNWIRED** | BPC/capacity |
| `src/math/wubu_quaternion_ops.c:323` | `wubu_color_to_quat` | Encode RGB color as unit quaternion. | none | **PRESENT-UNWIRED** | BPC/capacity |
| `src/math/wubu_quaternion_ops.c:334` | `wubu_quat_to_color` | Decode unit quaternion back to RGB color. | none | **PRESENT-UNWIRED** | BPC/capacity |
| `src/math/wubu_quaternion_ops.c:346` | `wubu_color_roundtrip_error` | Max channel error of quaternion color encode/decode. | none | **PRESENT-UNWIRED** | BPC/capacity |
| `src/math/wubu_retractions.c:4` | `wubu_retract_sphere` | Euclidean step then project onto the unit sphere. | `src/wubu_space.c:wubu_ball_project; src/wubu_space.c:wubu_gyro_norm_clip` | **PARTIAL** | BPC |
| `src/math/wubu_retractions.c:11` | `wubu_retract_stiefel` | Normalize a vector to the Stiefel manifold (Gram-Schmidt for one vector). | `src/wubu_space.c:wubu_ball_project; src/wubu_space.c:wubu_gyro_norm_clip` | **PARTIAL** | BPC |
| `src/math/wubu_riem_grad.c:3` | `wubu_lorentz_grad_proj` | Project Euclidean gradient onto tangent space of the hyperboloid. | `src/wubu_riemann_opt.c:wubu_riem_clip_tangent` | **PARTIAL** | BPC |
| `src/math/wubu_sclerp.c:55` | `wubu_sclerp` | Screw-linear interpolation (ScLERP) between two dual quaternions. | none | **PRESENT-UNWIRED** | BPC/capacity |
| `src/math/wubu_slerp_path.c:23` | `wubu_q_normalize` | Normalize a 4-vector quaternion. | none | **PRESENT-UNWIRED** | BPC/capacity |
| `src/math/wubu_slerp_path.c:31` | `wubu_q_slerp` | Quaternion SLERP (Shoemake) with shortest path. | none | **PRESENT-UNWIRED** | BPC/capacity |
| `src/math/wubu_slerp_path.c:53` | `wubu_q_path` | N-step quaternion path with constant angular velocity. | none | **PRESENT-UNWIRED** | BPC/capacity |
| `src/math/wubu_slerp_path.c:62` | `wubu_cell_path` | Full VHF cell path: quaternion SLERP plus linear amplitude interpolation. | none | **PRESENT-UNWIRED** | BPC/capacity |
| `src/math/wubu_so3.c:28` | `rot_identity` | Identity SO(3) rotation matrix. | none | **PRESENT-UNWIRED** | BPC/capacity |
| `src/math/wubu_so3.c:32` | `rot_compose` | Compose two rotation matrices A*B. | none | **PRESENT-UNWIRED** | BPC/capacity |
| `src/math/wubu_so3.c:44` | `rot_inverse` | Inverse SO(3) matrix (transpose). | none | **PRESENT-UNWIRED** | BPC/capacity |
| `src/math/wubu_so3.c:53` | `rot_exp` | SO(3) exponential map from omega vector to rotation matrix. | none | **PRESENT-UNWIRED** | BPC/capacity |
| `src/math/wubu_so3.c:122` | `rot_log` | SO(3) logarithm map from rotation matrix to omega vector. | none | **PRESENT-UNWIRED** | BPC/capacity |
| `src/math/wubu_so3.c:132` | `rot_to_axis_angle` | Convert rotation matrix to axis-angle via quaternion. | none | **PRESENT-UNWIRED** | BPC/capacity |
| `src/math/wubu_so3.c:138` | `rot_from_axis_angle` | Build rotation matrix from axis and angle. | none | **PRESENT-UNWIRED** | BPC/capacity |
| `src/math/wubu_so3.c:156` | `rot_geodesic_distance` | SO(3) geodesic angle between two rotations. | none | **PRESENT-UNWIRED** | BPC/capacity |
| `src/math/wubu_so4.c:12` | `wubu_so4_rotate` | Rotate x by left/right quaternions (SO(4) action). | none | **PRESENT-UNWIRED** | BPC/capacity |
| `src/math/wubu_sphere_ops.c:4` | `wubu_sphere_tangent_proj` | Project a vector onto the tangent space of the sphere. | `src/wubu_sphere_layers.c:wubu_sphere_poincare_to_hyperboloid` | **PARTIAL** | capacity |
| `src/math/wubu_sphere_ops.c:10` | `wubu_sphere_exp` | Sphere exponential map. | `src/wubu_sphere_layers.c:wubu_sphere_poincare_to_hyperboloid` | **PARTIAL** | capacity |

## Optimizers and stability

Riemannian optimizers, conformal clipping, Fisher/K-FAC and spectral control.

| Source (file:line) | Exported function | What it computes | WuBuPreTrain live path | Status | Expected effect |
|---|---|---|---|---|---|
| `src/math/wubu_fisher.c:3` | `wubu_fisher_diag` | Diagonal empirical Fisher estimate F_d = mean(g_d²). | `src/wubu_riemann_opt.c:wubu_riem_kfac_diag_scale` | **PARTIAL** | BPC |
| `src/math/wubu_fisher.c:10` | `wubu_natural_grad_step` | Natural-gradient step theta -= lr*grad/F. | `src/wubu_riemann_opt.c:wubu_riem_adam_step` | **PARTIAL** | BPC |
| `src/math/wubu_hclip.c:19` | `wubu_hc_riemannian_norm` | Riemannian norm /g/_R=lambda*/g/_E. | `src/wubu_opt.c:wubu_hclip_tangent` | **WIRED** | BPC/stability |
| `src/math/wubu_hclip.c:32` | `wubu_hc_clip` | Clip Euclidean gradient so its Riemannian norm is <= max_rnorm. | `src/wubu_opt.c:wubu_hclip_tangent` | **WIRED** | BPC/stability |
| `src/math/wubu_kfac.c:2` | `wubu_kfac_trace` | Trace-product approximation of a K-FAC curvature term. | `src/wubu_riemann_opt.c:wubu_riem_kfac_diag_scale; src/wubu_riemann_opt.c:wubu_riem_kfac_factor_apply` | **PARTIAL** | BPC |
| `src/math/wubu_radam.c:25` | `wubu_radam_init` | Initialize Riemannian Adam moment buffers. | `src/wubu_riemann_opt.c:wubu_riem_adam_init` | **PARTIAL** | BPC |
| `src/math/wubu_radam.c:35` | `wubu_radam_free` | Free Riemannian Adam moment buffers. | `src/wubu_riemann_opt.c:wubu_riem_adam_destroy` | **PARTIAL** | BPC |
| `src/math/wubu_radam.c:43` | `wubu_radam_step` | One Riemannian Adam step in the tangent space at x. | `src/wubu_riemann_opt.c:wubu_riem_adam_step` | **PARTIAL** | BPC |
| `src/math/wubu_radam.c:89` | `wubu_radam_batch` | Apply Riemannian Adam to N points. | `src/wubu_riemann_opt.c:wubu_riem_adamw_rows_step` | **PARTIAL** | BPC |
| `src/math/wubu_rsgd.c:21` | `wubu_rsgd_step` | Riemannian SGD step x <- exp_x(-lr*grad). | `src/wubu_riemann_opt.c:wubu_riem_adam_step` | **PARTIAL** | BPC |
| `src/math/wubu_rsgd.c:48` | `wubu_rsgd_batch` | Apply Riemannian SGD to N points. | `src/wubu_riemann_opt.c:wubu_riem_adamw_rows_step` | **PARTIAL** | BPC |
| `src/math/wubu_specnorm.c:22` | `wubu_sn_estimate` | Estimate spectral norm of matrix W by power iteration. | `src/wubu_opt.c:wubu_spectral_norm_power_iter` | **PARTIAL** | BPC |
| `src/math/wubu_specnorm.c:65` | `wubu_sn_normalize` | Rescale W if its spectral norm exceeds sigma_max. | `src/wubu_opt.c:wubu_spectral_norm_power_iter` | **PARTIAL** | BPC |

## Attention, layers, and positional math

Hyperbolic attention/blocks, KV cache, normalization, positional encodings and MoE routing.

| Source (file:line) | Exported function | What it computes | WuBuPreTrain live path | Status | Expected effect |
|---|---|---|---|---|---|
| `src/math/wubu_attn_rollout.c:21` | `wubu_ar_layer` | Single-layer attention rollout A_norm + I renormalized. | none | **PRESENT-UNWIRED** | BPC |
| `src/math/wubu_attn_rollout.c:35` | `wubu_ar_rollout` | Multi-layer attention rollout by multiplying layer matrices. | none | **PRESENT-UNWIRED** | BPC |
| `src/math/wubu_attn_rollout.c:60` | `wubu_ar_distance_attention` | Distance-weighted attention matrix from Poincaré embeddings. | none | **PRESENT-UNWIRED** | BPC |
| `src/math/wubu_attnentropy.c:18` | `wubu_ae_row_entropy` | Shannon entropy of one attention row. | none | **PRESENT-UNWIRED** | BPC stability |
| `src/math/wubu_attnentropy.c:27` | `wubu_ae_mean_entropy` | Mean attention entropy over all heads and queries. | none | **PRESENT-UNWIRED** | BPC stability |
| `src/math/wubu_attnentropy.c:38` | `wubu_ae_collapsed` | Flag attention collapse when mean entropy < threshold. | none | **PRESENT-UNWIRED** | BPC stability |
| `src/math/wubu_attnfrobenius.c:18` | `wubu_af_frobenius` | Frobenius norm of attention probability matrices. | none | **PRESENT-UNWIRED** | BPC stability |
| `src/math/wubu_attnfrobenius.c:28` | `wubu_af_uniformity` | Normalized attention uniformity from row squared sums. | none | **PRESENT-UNWIRED** | BPC stability |
| `src/math/wubu_causal.c:14` | `wubu_causal_apply` | Zero strictly-upper triangle and renormalize causal attention rows. | `src/wubu_ball_attn.c:wubu_ball_attn_forward` | **PARTIAL** | BPC |
| `src/math/wubu_causal.c:30` | `wubu_causal_mask` | Build lower-triangular causal mask (1=allowed). | `src/wubu_ball_attn.c:wubu_ball_attn_forward` | **PARTIAL** | BPC |
| `src/math/wubu_causal.c:37` | `wubu_causal_respected` | Check that attention has no nonzero entries strictly above the diagonal. | `src/wubu_ball_attn.c:wubu_ball_attn_forward` | **PARTIAL** | BPC |
| `src/math/wubu_hattention.c:19` | `wubu_hattn_distance` | Hyperbolic distance between attention query and key. | `src/wubu_ball_attn.c:wubu_ball_attn_forward` | **PARTIAL** | BPC |
| `src/math/wubu_hattention.c:31` | `wubu_hattn_matching` | Softmax(-d_c(q,k)/tau) hyperbolic attention weights. | `src/wubu_ball_attn.c:wubu_ball_attn_forward` | **PARTIAL** | BPC |
| `src/math/wubu_hattention.c:43` | `wubu_hattn_aggregate` | Weighted gyromidpoint aggregation of values. | `src/wubu_ball_attn.c` `wba_agg_fwd`/`wba_agg_bwd` (`--ball-attn-agg gyromid`, default ON; tangent control); CUDA `wubu_t_attn_mix_fwd_kernel`/`wubu_t_attn_row_bwd_kernel` (`docs/BALL_ATTN_AGG.md`) | **WIRED** | BPC |
| `src/math/wubu_hbeam.c:37` | `wubu_beam_search` | Hyperbolic beam search over latent ball paths scored by path length and goal proximity. | none | **PRESENT-UNWIRED** | BPC |
| `src/math/wubu_hblock.c:38` | `wubu_hblock_mobius_add` | Fused Möbius addition used by the hyperbolic block. | none | **PRESENT-UNWIRED** | BPC |
| `src/math/wubu_hblock.c:79` | `wubu_hblock_forward` | Full hyperbolic transformer block: Möbius attention, layer norm, Möbius FFN, layer norm. | none | **PRESENT-UNWIRED** | BPC |
| `src/math/wubu_hconv.c:52` | `wubu_hconv_forward` | Hyperbolic 1x1 convolution via log_0, linear map and exp_0. | none | **PRESENT-UNWIRED** | BPC |
| `src/math/wubu_hconv.c:107` | `wubu_hconv_bias_at` | Safe bias accessor (NULL bias -> 0). | none | **PRESENT-UNWIRED** | BPC |
| `src/math/wubu_hdropout.c:19` | `wubu_hd_apply` | Tangent-space dropout followed by exp_0, keeping samples on the ball. | none | **PRESENT-UNWIRED** | BPC |
| `src/math/wubu_hgat.c:51` | `wubu_hgat_forward` | Hyperbolic graph attention layer with geodesic attention scores. | none | **PRESENT-UNWIRED** | BPC |
| `src/math/wubu_hgnn.c:19` | `wubu_hgnn_lorentz_dot` | Minkowski inner product for HGCN. | none | **PRESENT-UNWIRED** | BPC |
| `src/math/wubu_hgnn.c:26` | `wubu_hgnn_distance` | Hyperboloid distance acosh(-<x,y>). | none | **PRESENT-UNWIRED** | BPC |
| `src/math/wubu_hgnn.c:33` | `wubu_hgnn_project` | Project point onto hyperboloid L(p,p)=-1/c. | none | **PRESENT-UNWIRED** | BPC |
| `src/math/wubu_hgnn.c:50` | `wubu_hgnn_exp_origin` | Lorentz exponential map at origin. | none | **PRESENT-UNWIRED** | BPC |
| `src/math/wubu_hgnn.c:69` | `wubu_hgnn_log_origin` | Lorentz logarithmic map at origin. | none | **PRESENT-UNWIRED** | BPC |
| `src/math/wubu_hgnn.c:89` | `wubu_hgnn_centroid` | Tangent-space Fréchet-mean approximation for a node neighborhood. | none | **PRESENT-UNWIRED** | BPC |
| `src/math/wubu_hgnn.c:117` | `wubu_hgnn_layer` | Full HGCN layer: aggregate, combine, tangent linear, project. | none | **PRESENT-UNWIRED** | BPC |
| `src/math/wubu_hlinear.c:27` | `wubu_hlinear_forward` | Hyperboloid linear layer: log_0, matmul, optional parallel-transported bias, exp_0. | none | **PRESENT-UNWIRED** | BPC |
| `src/math/wubu_hlinear.c:74` | `wubu_hactivation` | Hyperbolic activation: log_0 -> ReLU/tanh -> exp_0. | none | **PRESENT-UNWIRED** | BPC |
| `src/math/wubu_hmha.c:78` | `wubu_hmha_forward` | Hyperbolic multi-head attention with Q/K/V gyrolinear projections, geodesic attention and gyromidpoint values. | `src/wubu_ball_attn.c:wubu_ball_attn_forward` | **PARTIAL** | BPC |
| `src/math/wubu_hmoe.c:30` | `wubu_hmoe_route` | Top-k hyperbolic MoE routing by negative geodesic distance to expert prototypes. | `src/wubu_main.c:wubu_ball_moe_forward` | **PARTIAL** | BPC/capacity |
| `src/math/wubu_hmoe.c:63` | `wubu_hmoe_combine` | Weighted gyromidpoint of selected expert outputs. | `src/wubu_main.c:wubu_ball_moe_forward` | **PARTIAL** | BPC/capacity |
| `src/math/wubu_hmoe.c:86` | `wubu_hmoe_load_balance` | Coefficient-of-variation load-balance score for expert assignments. | `src/wubu_main.c:wubu_ball_moe_forward` | **PARTIAL** | BPC/capacity |
| `src/math/wubu_hnorm.c:22` | `wubu_hlayernorm` | Poincaré layer norm: tangent-space normalization at the gyromidpoint mean. | none | **PRESENT-UNWIRED** | BPC |
| `src/math/wubu_hope.c:28` | `wubu_hope_encode` | Hyperbolic rotary positional encoding using Lorentz boosts sinh/cosh. | none | **PRESENT-UNWIRED** | BPC |
| `src/math/wubu_hope.c:47` | `wubu_hope_encode_batch` | Batched HoPE encoding. | none | **PRESENT-UNWIRED** | BPC |
| `src/math/wubu_hstack.c:40` | `wubu_hstack_forward` | Stacked hyperbolic GCN with Möbius residual connections. | none | **PRESENT-UNWIRED** | BPC |
| `src/math/wubu_hstack.c:86` | `wubu_hstack_distinctness` | Mean pairwise geodesic distance measuring anti-oversmoothing. | none | **PRESENT-UNWIRED** | BPC |
| `src/math/wubu_knngraph.c:27` | `wubu_knng_build` | Build a k-NN graph in CSR form from on-ball embeddings using geodesic distance. | none | **PRESENT-UNWIRED** | BPC |
| `src/math/wubu_kvcache.c:13` | `wubu_kvc_init` | Allocate hyperbolic KV cache. | `src/wubu_kvfs.c:wubu_kvfs_append_token` | **PARTIAL** | memory/G7 |
| `src/math/wubu_kvcache.c:23` | `wubu_kvc_free` | Free hyperbolic KV cache. | `src/wubu_kvfs.c:wubu_kvfs_append_token` | **PARTIAL** | memory/G7 |
| `src/math/wubu_kvcache.c:27` | `wubu_kvc_reset` | Reset hyperbolic KV cache length. | `src/wubu_kvfs.c:wubu_kvfs_append_token` | **PARTIAL** | memory/G7 |
| `src/math/wubu_kvcache.c:29` | `wubu_kvc_append` | Append one on-ball key/value pair. | `src/wubu_kvfs.c:wubu_kvfs_append_token` | **PARTIAL** | memory/G7 |
| `src/math/wubu_kvcache.c:39` | `wubu_kvc_decode` | Single-token decode attending over cached keys by geodesic distance and gyromidpoint values. | `src/wubu_kvfs.c:wubu_kvfs_append_token` | **PARTIAL** | memory/G7 |
| `src/math/wubu_ldirect.c:25` | `wubu_ldirect_forward` | Tangent-space-free Lorentz linear layer (time/space split). | none | **PRESENT-UNWIRED** | BPC |
| `src/math/wubu_learned_pos.c:17` | `wubu_lp_init` | Allocate learnable positional embedding table. | none | **PRESENT-UNWIRED** | BPC |
| `src/math/wubu_learned_pos.c:30` | `wubu_lp_free` | Free learnable positional embedding table. | none | **PRESENT-UNWIRED** | BPC |
| `src/math/wubu_learned_pos.c:33` | `wubu_lp_row` | Get pointer to positional embedding row t. | none | **PRESENT-UNWIRED** | BPC |
| `src/math/wubu_learned_pos.c:40` | `wubu_lp_apply` | Add positional embedding in tangent space then exp_0. | none | **PRESENT-UNWIRED** | BPC |
| `src/math/wubu_learned_pos.c:75` | `wubu_lp_train_row` | SGD update on one positional embedding row. | none | **PRESENT-UNWIRED** | BPC |
| `src/math/wubu_multihop.c:40` | `wubu_mh_aggregate` | Multi-hop geodesic neighborhood aggregation with exp(-hop/tau) decay. | none | **PRESENT-UNWIRED** | BPC |
| `src/math/wubu_positional_encode.c:9` | `wubu_positional_encode` | Sinusoidal/frequency positional encoding (amplitude + phase bands). | `src/wubu_model.c:rope_rotate_inplace` | **PARTIAL** | BPC/G7 |

## Graph, clustering, tree, and retrieval geometry

Standalone graph/tree/clustering/retrieval geometry used by G2/G6/G7 analysis paths.

| Source (file:line) | Exported function | What it computes | WuBuPreTrain live path | Status | Expected effect |
|---|---|---|---|---|---|
| `src/math/wubu_dasgupta.c:22` | `wubu_dasgupta_cost` | Dasgupta hierarchical-clustering cost from a binary tree and similarity weights. | none | **PRESENT-UNWIRED** | analysis/memory |
| `src/math/wubu_hdpc.c:30` | `wubu_hdpc_run` | Hyperbolic density-peak clustering: local density, delta, centers, assignment. | none | **PRESENT-UNWIRED** | analysis/memory |
| `src/math/wubu_hdt.c:48` | `wubu_hdt_build` | Build a hyperbolic decision tree splitting on geodesic distance to anchor points. | none | **PRESENT-UNWIRED** | analysis/memory |
| `src/math/wubu_hdt.c:166` | `wubu_hdt_predict` | Predict label by walking geodesic splits. | none | **PRESENT-UNWIRED** | analysis/memory |
| `src/math/wubu_hdt.c:176` | `wubu_hdt_free` | Free hyperbolic decision-tree nodes. | none | **PRESENT-UNWIRED** | analysis/memory |
| `src/math/wubu_hier.c:18` | `wubu_hier_init` | Allocate hyperbolic hierarchical classifier prototypes. | none | **PRESENT-UNWIRED** | analysis/memory |
| `src/math/wubu_hier.c:34` | `wubu_hier_free` | Free hierarchical classifier. | none | **PRESENT-UNWIRED** | analysis/memory |
| `src/math/wubu_hier.c:52` | `wubu_hier_classify` | Classify by nearest leaf prototype in geodesic distance with margin-based confidence. | none | **PRESENT-UNWIRED** | analysis/memory |
| `src/math/wubu_hier.c:67` | `wubu_hier_accuracy` | Accuracy of hierarchical classifier over labeled inputs. | none | **PRESENT-UNWIRED** | analysis/memory |
| `src/math/wubu_hiermerge.c:19` | `wubu_hm_distance` | Geodesic distance used by hierarchical agglomerative clustering. | none | **PRESENT-UNWIRED** | analysis/memory |
| `src/math/wubu_hiermerge.c:70` | `wubu_hm_cluster` | Hyperbolic agglomerative clustering into a binary tree. | none | **PRESENT-UNWIRED** | analysis/memory |
| `src/math/wubu_hkmeans.c:21` | `wubu_hkmeans_distance` | Geodesic distance for hyperbolic k-means. | none | **PRESENT-UNWIRED** | analysis/memory |
| `src/math/wubu_hkmeans.c:58` | `wubu_hkmeans` | Hyperbolic k-means with Einstein-midpoint centroid updates. | none | **PRESENT-UNWIRED** | analysis/memory |
| `src/math/wubu_hkmedoids.c:42` | `wubu_hkmedoids` | Hyperbolic PAM k-medoids with BUILD/SWAP phases. | none | **PRESENT-UNWIRED** | analysis/memory |
| `src/math/wubu_hknn.c:14` | `wubu_hknn_distance` | Geodesic distance for hyperbolic k-NN retrieval. | none | **PRESENT-UNWIRED** | analysis/memory |
| `src/math/wubu_hknn.c:26` | `wubu_hknn_search` | Brute-force k-nearest-neighbor search on the ball. | none | **PRESENT-UNWIRED** | analysis/memory |
| `src/math/wubu_hknn.c:57` | `wubu_hknn_recall` | Recall@k for hyperbolic retrieval against ground-truth labels. | none | **PRESENT-UNWIRED** | analysis/memory |
| `src/math/wubu_hkrum.c:30` | `wubu_hkrum_scores` | Krum score: sum of geodesic distances to f nearest neighbors. | none | **PRESENT-UNWIRED** | analysis/memory |
| `src/math/wubu_hkrum.c:57` | `wubu_hkrum_detect` | MAD-thresholded outlier flags from hyperbolic Krum scores. | none | **PRESENT-UNWIRED** | analysis/memory |
| `src/math/wubu_hmds.c:28` | `wubu_hmds_stress` | Hyperbolic MDS stress sum w_ij(d_ij-target_ij)^2. | none | **PRESENT-UNWIRED** | analysis/memory |
| `src/math/wubu_hmds.c:40` | `wubu_hmds_embed` | Riemannian-SGD hyperbolic MDS embedding from target distances. | none | **PRESENT-UNWIRED** | analysis/memory |
| `src/math/wubu_hmlr.c:16` | `wubu_hmlr_distance` | Geodesic distance for hyperbolic multinomial logistic regression. | `src/wubu_model.c:wubu_geo_logits_fwd` | **PARTIAL** | BPC |
| `src/math/wubu_hmlr.c:28` | `wubu_hmlr_init` | Allocate K class prototypes and scales. | `src/wubu_model.c:wubu_geo_logits_fwd` | **PARTIAL** | BPC |
| `src/math/wubu_hmlr.c:49` | `wubu_hmlr_free` | Free hyperbolic MLR module. | `src/wubu_model.c:wubu_geo_logits_fwd` | **PARTIAL** | BPC |
| `src/math/wubu_hmlr.c:52` | `wubu_hmlr_logits` | Prototype logits -c*z_k*d_c(x,p_k). | `src/wubu_model.c:wubu_geo_logits_fwd` | **PARTIAL** | BPC |
| `src/math/wubu_hmlr.c:57` | `wubu_hmlr_softmax` | Softmax over hyperbolic MLR logits. | `src/wubu_model.c:wubu_geo_logits_fwd` | **PARTIAL** | BPC |
| `src/math/wubu_hmlr.c:66` | `wubu_hmlr_train_step` | Finite-difference training step for prototypes and scales. | `src/wubu_model.c:wubu_geo_logits_fwd` | **PARTIAL** | BPC |
| `src/math/wubu_hretrieval.c:43` | `wubu_hr_rank` | Hierarchy-aware hyperbolic retrieval ranking. | none | **PRESENT-UNWIRED** | analysis/memory |
| `src/math/wubu_hretrieval.c:82` | `wubu_hr_precision_k` | Precision@k for hyperbolic retrieval. | none | **PRESENT-UNWIRED** | analysis/memory |
| `src/math/wubu_htree_softmax.c:39` | `wubu_hts_init` | Allocate hyperbolic hierarchical softmax tree. | none | **PRESENT-UNWIRED** | analysis/memory |
| `src/math/wubu_htree_softmax.c:62` | `wubu_hts_free` | Free hyperbolic hierarchical softmax tree. | none | **PRESENT-UNWIRED** | analysis/memory |
| `src/math/wubu_htree_softmax.c:64` | `wubu_hts_leaf_prob` | Leaf probability as product of binary geodesic routing probabilities. | none | **PRESENT-UNWIRED** | analysis/memory |
| `src/math/wubu_htree_softmax.c:91` | `wubu_hts_predict` | Predict leaf with maximum hierarchical-softmax probability. | none | **PRESENT-UNWIRED** | analysis/memory |
| `src/math/wubu_htsne.c:21` | `wubu_htsne_p_high` | High-dimensional Gaussian affinity matrix for hyperbolic t-SNE. | none | **PRESENT-UNWIRED** | analysis/memory |
| `src/math/wubu_htsne.c:78` | `wubu_htsne_q_low` | Low-dimensional hyperbolic Student-t affinity matrix. | none | **PRESENT-UNWIRED** | analysis/memory |
| `src/math/wubu_htsne.c:100` | `wubu_htsne_kl` | KL divergence between high- and low-dimensional affinities. | none | **PRESENT-UNWIRED** | analysis/memory |
| `src/math/wubu_humap.c:32` | `wubu_um_fuzzy_weights` | Build fuzzy high-dimensional graph weights from a CSR k-NN graph. | none | **PRESENT-UNWIRED** | analysis/memory |
| `src/math/wubu_humap.c:52` | `wubu_um_cross_entropy` | UMAP fuzzy cross-entropy on the ball. | none | **PRESENT-UNWIRED** | analysis/memory |
| `src/math/wubu_hvae.c:33` | `wubu_hvae_sample` | Wrapped-normal sample: Gaussian tangent noise -> exp_0. | none | **PRESENT-UNWIRED** | analysis/memory |
| `src/math/wubu_hvae.c:59` | `wubu_hvae_log_density` | Approximate wrapped-normal log density with conformal Jacobian. | none | **PRESENT-UNWIRED** | analysis/memory |
| `src/math/wubu_kpp.c:28` | `wubu_kpp_seed` | Hyperbolic k-means++ D² seeding. | none | **PRESENT-UNWIRED** | analysis/memory |
| `src/math/wubu_silhouette.c:28` | `wubu_sil_score` | Geodesic silhouette score. | none | **PRESENT-UNWIRED** | analysis/memory |
| `src/math/wubu_tree_embed.c:26` | `wubu_tree_embed` | Sarkar combinatorial tree embedding into the Poincaré disk. | none | **PRESENT-UNWIRED** | analysis/memory |
| `src/math/wubu_tree_embed.c:107` | `wubu_tree_embed_check` | Verify all tree edges have geodesic length ~tau. | none | **PRESENT-UNWIRED** | analysis/memory |
| `src/math/wubu_tree_embed.c:130` | `tau_default` | Default tree embedding edge length tau. | none | **PRESENT-UNWIRED** | analysis/memory |

## Codec, signal, and modality math

Video/image/audio codec and transform math; not on the G1 text trainer path.

| Source (file:line) | Exported function | What it computes | WuBuPreTrain live path | Status | Expected effect |
|---|---|---|---|---|---|
| `src/math/wubu_360.c:26` | `wubu_erp_to_sphere` | G23.01: Equirectangular Projection ===== ERP maps spherical coords to a rectangle: x = W * (λ + π) / (2π) y = H * (φ + π/2) / π where λ = longitude [-π,π], φ = latitude [-π/2,π/2] Inverse: given pixel (x,y),... | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_360.c:32` | `wubu_sphere_to_erp` | sphere to erp (routine) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_360.c:51` | `wubu_cmp_face` | G23.02: Cubemap Projection ===== CMP: sphere → 6 cube faces (front/right/back/left/top/bottom) Each face is W/4 × H/3 in a 3×2 grid layout: layout = [     ] [ top ] [     ] [left] [front] [right] [back]... | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_360.c:89` | `wubu_pad_erp` | G23.05: Wrap-around padding ===== For ERP, the left edge wraps around to the right edge. Pad horizontally by 'pad' pixels using wrap-around. Also mirror vertically at poles. | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_360.c:114` | `wubu_viewport_fraction` | G23.06: Viewport fraction ===== fraction of sphere visible given FOV angles and center latitude | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_360.c:135` | `wubu_me_wraparound_adjust` | G23.04: Rotation-aware ME ===== Adjust MV for horizontal wrap-around: if the best match crosses the right edge, it should be found on the left side of the reference frame. Returns adjusted dx that accounts for... | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_angular.c:119` | `wubu_ipred` | main intra prediction entry point | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_angular.c:131` | `wubu_ipred_best_mode` | select best intra mode by minimum SAD against actual pixels | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_bframe2.c:30` | `wubu_gop_temporal_layer` | GOP Structure ===== Standard GOP-8 hierarchical B-frame structure: Display order:  0   1   2   3   4   5   6   7   8 Coding order:   0   4   2   1   3   6   5   7   8 Frame type:     I   B   B   b   b   B   b  ... | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_bframe2.c:49` | `wubu_gop_frame_type` | gop frame type (routine) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_bframe2.c:60` | `wubu_gop_coding_order` | gop coding order (routine) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_bframe2.c:70` | `wubu_bp_average` | Bidirectional Prediction ===== average two predictions from list0 (past) and list1 (future) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_bframe2.c:77` | `wubu_bp_weighted` | weighted bi-prediction: w0+weight_denom = full weight | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_bframe2.c:99` | `wubu_rps_init` | rps init (init) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_bframe2.c:103` | `wubu_rps_add` | rps add (add) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_bframe2.c:111` | `wubu_rps_get` | rps get (get) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_bframe2.c:119` | `wubu_rps_mark_unused` | mark unused references for removal | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_bicubic.c:40` | `wubu_bc_rotate` | bc rotate (rotate) | `src/wubu_omni.c:omni_rgb_sample_bicubic` | **PARTIAL** | modality |
| `src/math/wubu_cabac.c:81` | `wubu_cabac_init_encoder` | cabac init encoder (init) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_cabac.c:86` | `wubu_cabac_start` | cabac start (routine) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_cabac.c:96` | `wubu_cabac_encode_bin` | cabac encode bin (encode) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_cabac.c:114` | `wubu_cabac_encode_bypass` | cabac encode bypass (encode) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_cabac.c:124` | `wubu_cabac_finish` | cabac finish (routine) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_cabac.c:130` | `wubu_cabac_init_contexts` | cabac init contexts (init) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_cabac.c:156` | `wubu_cabac_decoder_start` | cabac decoder start (routine) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_cabac.c:176` | `wubu_cabac_decode_bin` | cabac decode bin (decode) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_cabac.c:195` | `wubu_cabac_decode_bypass` | cabac decode bypass (decode) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_cabac.c:209` | `wubu_cabac_decoder_finish` | cabac decoder finish (routine) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_cclm.c:26` | `wubu_cclm_fit` | G10.08: Cross-Component Linear Model ===== Fit a linear model: chroma ≈ α × luma + β Using least squares over available neighboring samples. Returns 0 on success, fills alpha/beta. | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_cclm.c:53` | `wubu_cclm_predict` | predict chroma block from corresponding luma block | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_cclm.c:62` | `wubu_cclm_best_mode` | auto-select best CCLM mode among several alpha candidates | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_cclm.c:102` | `wubu_jccr_check` | G10.09: Joint Chroma Residual ===== Check if Cb and Cr residuals can be jointly coded: condition: sign(resCb) == sign(resCr) AND /resCb/ ≥ T×/resCr/ (T≈2) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_cclm.c:125` | `wubu_jccr_compute` | compute joint residual: resJoint = (resCb + resCr)/2 | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_cclm.c:132` | `wubu_jccr_split` | reconstruct both chroma channels from joint residual | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_coeff.c:22` | `wubu_cc_init_state` | cc init state (init) — C4: coefficient symbol alphabet schemes (v2) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_coeff.c:89` | `wubu_cc_encode_tokctx` | Scheme B: tokctx — interleaved run/level tokens | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_coeff.c:107` | `wubu_cc_decode_tokctx` | cc decode tokctx (decode) — C4: coefficient symbol alphabet schemes (v2) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_coeff.c:133` | `wubu_cc_encode_lastpos` | Scheme C: lastpos | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_coeff.c:141` | `wubu_cc_decode_lastpos` | cc decode lastpos (decode) — C4: coefficient symbol alphabet schemes (v2) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_color.c:26` | `wubu_rgb_to_yuv_cm` | RGB→YUV using specified matrix | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_color.c:45` | `wubu_rgb_to_709` | BT.709 full conversion (with chroma) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_color.c:62` | `wubu_rgb_to_2020` | BT.2020 for HDR | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_color.c:81` | `wubu_tonemap_reinhard` | G17.06: Reinhard tone mapping ===== Simple global tone mapping: maps [0,max_luma] to [0,255] with knee curve | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_color.c:104` | `wubu_pq_eotf` | PQ (SMPTE ST 2084) EOTF approximation for testing | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_color.c:122` | `wubu_rgb_to_hsl` | rgb to hsl (routine) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_color.c:140` | `wubu_circular_l1_loss` | circular l1 loss (routine) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_color.c:148` | `wubu_hsl_to_rgb` | hsl to rgb (routine) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_color.c:163` | `wubu_rgb_to_grayscale` | rgb to grayscale (routine) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_deblock.c:76` | `wubu_db_filter` | apply deblocking to RGB image (3 channels) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_deblock.c:99` | `wubu_db_filter_plane` | apply deblocking to single-plane image (Y-only) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_deblock2.c:50` | `wubu_bs_compute` | Boundary Strength ===== bS values: 0 = no filtering 1 = filter with strength 1 (B-frame, no residual) 2 = filter with strength 2 (different reference frames) 3 = filter with strength 3 (intra block boundary or... | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_deblock2.c:69` | `wubu_deblock_decision` | returns 0=no filter, 1=weak, 2=strong | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_deblock2.c:119` | `wubu_deblock_h264` | Main deblocking function | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_dpb.c:18` | `wubu_dpb_create` | DPB Management | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_dpb.c:30` | `wubu_dpb_destroy` | dpb destroy (destroy) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_dpb.c:35` | `wubu_dpb_push` | push a new reference frame (overwrites oldest if full) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_dpb.c:51` | `wubu_dpb_get` | get reference frame by index (0=most recent) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_dpb.c:59` | `wubu_dpb_get_poc` | dpb get poc (get) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_dpb.c:66` | `wubu_dpb_count` | dpb count (routine) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_dpb.c:72` | `wubu_dpb_multi_me` | Multi-reference ME: search all reference frames for best match. Returns the ref_idx of the best matching frame. | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_dpb.c:99` | `wubu_weighted_pred` | Weighted Prediction ===== predict with weighted blend: output = (w0*ref0 + w1*ref1 + offset) >> shift | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_dpb.c:115` | `wubu_bipred_average` | Bi-prediction ===== average two predictions (simple bi-pred without weights) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_encoder.c:170` | `wubu_encode_frame` | Main encoder | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_encoder.c:470` | `wubu_rd_curve` | RD curve | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_expgolomb2.c:24` | `wubu_eg2_write_coeff` | eg2 write coeff (routine) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_expgolomb2.c:28` | `wubu_eg2_read_coeff` | eg2 read coeff (routine) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_expgolomb2.c:47` | `wubu_eg2_encode_array` | eg2 encode array (encode) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_expgolomb2.c:57` | `wubu_eg2_decode_array` | eg2 decode array (decode) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_fastmode.c:21` | `wubu_fm_early_skip` | Early SKIP decision | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_fastmode.c:37` | `wubu_fm_should_split` | CU Depth Decision ===== Decide whether to split a block into 4 sub-blocks. Split only if the parent's RD cost is much worse than the sum of children's estimated costs. Returns 1 = split (search sub-blocks), 0 =... | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_fastmode.c:48` | `wubu_fm_estimate_split_cost` | estimate children's combined cost without actually encoding them | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_fastmode.c:74` | `wubu_fm_skip_intra` | Intra mode pruning ===== Skip intra search if inter prediction is already very good | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_fastmode.c:85` | `wubu_aq_offset` | Adaptive Quantization (AQ) ===== Measure local activity and adjust QP accordingly: - High detail → lower QP (more bits to preserve) - Low detail → higher QP (bits won't be missed) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_fastmode.c:111` | `wubu_fm_decide` | Combined fast-mode pipeline | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_fgs.c:26` | `wubu_fgs_estimate_ar` | G13.01: Parameter estimation ===== Estimate AR(3) coefficients from the grain residual (source minus denoised). Uses Yule-Walker on the residual. | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_fgs.c:70` | `wubu_fgs_estimate_scaling` | estimate scaling function: grain intensity vs luma value | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_fgs.c:103` | `wubu_fgs_gen_template` | G13.02: Noise template generation ===== Generate a 64×64 noise template using the AR model. Each pixel is predicted from its already-generated neighbors plus white Gaussian noise. | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_fgs.c:146` | `wubu_fgs_apply` | Apply grain to decoded video | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_golden_scan.c:18` | `wubu_gs_order` | gs order (routine) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_golden_scan.c:29` | `wubu_gs_locality` | gs locality (routine) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_golden_scan.c:44` | `wubu_gs_raster` | raster-scan baseline for comparison | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_hdr.c:26` | `wubu_pq_eotf_full` | PQ (SMPTE ST 2084) ===== PQ EOTF: converts 10/12-bit signal to absolute luminance in nits. Full spec formula: V = normalized [0,1] L = 10000 * ((max(V^(1/m2) - c1, 0) / (c2 - c3*V^(1/m2)))^(1/m1)) where... | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_hdr.c:48` | `wubu_pq_inverse_eotf` | inverse: nits → PQ code value | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_hdr.c:76` | `wubu_hlg_oetf` | HLG (ARIB STD-B67) ===== HLG OETF (scene linear → signal): for x <= 1/12: sqrt(3*x) for x > 1/12: a*log(12x-b)+c where a=0.17883277, b=0.28466892, c=0.55991073 | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_hdr.c:87` | `wubu_hlg_inverse` | HLG inverse OETF | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_hdr.c:99` | `wubu_hdr_compute_metadata` | G24.05: HDR Metadata | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_hdr.c:123` | `wubu_hdr_to_sdr_tonemap` | G24.07: HDR→SDR tone mapping ===== simple knee-based tone mapping curve | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_hilbert.c:38` | `wubu_hil_order` | hil order (routine) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_hilbert.c:50` | `wubu_hil_locality` | hil locality (routine) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_hyper_context.c:25` | `hyper_gyromidpoint` | Compute hyperbolic gyromidpoint of two embeddings | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_hyper_context.c:46` | `hyper_context_update` | Update hyperbolic context with new block statistics | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_hyper_context.c:83` | `hyper_context_select_cabac` | Use hyperbolic context to select CABAC contexts | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_idct8x8.c:37` | `wubu_dct8x8_forward` | dct8x8 forward (routine) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_idct8x8.c:49` | `wubu_dct8x8_inverse` | dct8x8 inverse (routine) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_idct8x8.c:74` | `wubu_dct8x8_quantize` | dct8x8 quantize (routine) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_idct8x8.c:84` | `wubu_dct8x8_dequantize` | dct8x8 dequantize (routine) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_intra.c:100` | `wubu_ip_predict` | predict a single 8x8 block with the specified mode | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_intra.c:112` | `wubu_ip_best_mode` | auto-select best mode by minimizing SAD against actual block | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_jxl_anim.c:20` | `main` | main (routine) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_jxl_key.c:18` | `wubu_jxl_encode_key` | encode an RGB frame as JXL, returns compressed size or 0 on failure | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_jxl_key.c:53` | `wubu_jxl_encode_key_cli` | simpler approach: write PPM and call ffmpeg/cjxl to convert to JXL | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_lookahead.c:29` | `wubu_vbv_init` | VBV / HRD Buffer Model ===== The Video Buffering Verifier (VBV) models a hypothetical decoder buffer: - Buffer fills at average bitrate - Buffer drains as each frame is decoded - Constraint: buffer must never... | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_lookahead.c:37` | `wubu_vbv_can_decode` | check if a frame of `bits` can be decoded without underflow | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_lookahead.c:44` | `wubu_vbv_update` | update buffer state after coding a frame | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_lookahead.c:56` | `wubu_vbv_max_frame_bits` | compute max bits allowed for next frame given VBV constraints | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_lookahead.c:63` | `wubu_la_create` | Lookahead | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_lookahead.c:72` | `wubu_la_destroy` | la destroy (destroy) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_lookahead.c:81` | `wubu_la_push` | push frame into lookahead and analyze | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_lookahead.c:109` | `wubu_la_avg_complexity` | estimate total complexity of the lookahead window | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_lookahead.c:117` | `wubu_la_has_scenecut` | check if any scene change in the window | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_lookahead.c:130` | `wubu_la_adjust_qp` | QP adjustment based on lookahead ===== Adjust QP based on upcoming content: - Scene cut ahead → lower QP (more bits for new scene's I-frame) - High complexity ahead → slightly higher QP now (save bits for later) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_mc2.c:22` | `wubu_gen_quarterpel` | G2.01: Full sub-pel reference generation ===== Generate a complete quarter-pel reference frame (4x resolution per axis). Layout: dst[(y*4+dy)*W*4 + (x*4+dx)] where dx,dy ∈ [0,3] This is expensive but done once... | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_mc2.c:104` | `wubu_obmc` | G2.03: OBMC ===== Apply overlapped block motion compensation with smooth blending weights. For each pixel near a block boundary, blend predictions from neighboring blocks' motion vectors using a window function. | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_mc2.c:132` | `wubu_temporal_mv` | G2.04: Temporal MV derivation ===== Get the collocated MV from a previously coded frame's MV field | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_mc2.c:145` | `wubu_refpool_create` | G2.05-06: Long-term reference + sliding window | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_mc2.c:154` | `wubu_refpool_push` | refpool push (routine) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_mc2.c:168` | `wubu_refpool_get` | refpool get (get) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_mc2.c:175` | `wubu_refpool_evict` | sliding window eviction: remove oldest short-term refs beyond limit | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_motionest.c:21` | `wubu_me_sad` | SAD between a block in curr at (bx,by) and ref at (bx+dx,by+dy) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_motionest.c:75` | `wubu_me_block` | find best motion vector for one block using diamond + quarter-pel refinement | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_motionest.c:124` | `wubu_me_frame` | estimate motion vectors for all blocks in a frame | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_motionest.c:142` | `wubu_me_compensate` | apply motion compensation: build predicted frame from reference + MVs. MVs are in quarter-pel units (divide by 4.0 to get actual offset). | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_mvprep.c:23` | `wubu_skip_detect` | Skip Mode Detection ===== Check if a block can be coded as SKIP (zero residual with copied MV) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_mvprep.c:39` | `wubu_merge_candidates` | Merge Candidate List | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_mvprep.c:83` | `wubu_amvp_select` | Advanced Motion Vector Prediction ===== Select best MVP from candidates by minimizing /actual - candidate/ | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_mvprep.c:102` | `wubu_amvp_reconstruct` | Reconstruct the actual MV at decoder side: MV = MVP + MVD | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_nal.c:14` | `wubu_nal_type_name` | NAL Unit Types | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_nal.c:32` | `wubu_nal_find_start_code` | Annex B Parsing ===== Find the next start code in the buffer starting from offset. Returns byte offset of start code, or -1 if not found. Sets *start_code_len to 3 or 4 depending on which variant found. | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_nal.c:44` | `wubu_nal_parse_annexb` | Extract all NAL units from an Annex B stream | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_nal.c:85` | `wubu_nal_remove_ep` | Emulation Prevention ===== In RBSP (Raw Byte Sequence Payload), sequences of 0x000000-0x000003 are escaped by inserting 0x03 after the second zero byte. EPB (emulation prevention byte): 0x000000 → 0x00000300,... | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_nal.c:104` | `wubu_nal_add_ep` | Add emulation prevention bytes to raw payload | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_nal.c:126` | `wubu_annexb_to_avcc` | Annex B ↔ AVCC Conversion ===== Convert Annex B to AVCC: replace start codes with 4-byte length prefixes, extract SPS/PPS into separate output | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_nal.c:149` | `wubu_box_write_header` | Simple MP4 Box Writer | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_nal.c:160` | `wubu_mp4_ftyp` | create a minimal ftyp box | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_ncodec.c:34` | `wubu_nc_logistic_cdf` | G25.03: Learned Entropy Model ===== Scale hyperprior entropy model: Each latent has a predicted scale σ from the hyperprior network. Probability of each quantized latent value uses a logistic distribution... | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_ncodec.c:39` | `wubu_nc_prob_mass` | probability mass for quantized value x given scale σ | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_ncodec.c:48` | `wubu_nc_bits_per_symbol` | bits needed to code one latent = -log2(P(x)) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_ncodec.c:53` | `wubu_nc_rate_estimate` | total rate estimate for all latents | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_ncodec.c:69` | `wubu_nc_rd_loss` | G25.06: Rate-Distortion Loss ===== L = λ·D + R where: D = MSE between original and reconstruction R = rate from entropy model above λ controls the rate-distortion tradeoff | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_ncodec.c:98` | `wubu_nc_hyperprior_scale` | nc hyperprior scale (routine) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_ncodec.c:130` | `wubu_nc_arith_init` | G25.05: Range coder with adaptive probability ===== Simple binary arithmetic coder driven by the entropy model's estimated probabilities. This replaces CABAC's fixed state machine with learned, continuous... | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_ncodec.c:148` | `wubu_nc_arith_encode` | nc arith encode (encode) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_ncodec.c:164` | `wubu_nc_arith_finish` | nc arith finish (routine) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_parallel.c:53` | `wubu_tp_create` | tp create (create) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_parallel.c:69` | `wubu_tp_destroy` | tp destroy (destroy) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_parallel.c:79` | `wubu_tp_run` | tp run (routine) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_parallel.c:92` | `wubu_tp_num_threads` | tp num threads (routine) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_parallel.c:134` | `wubu_par_dct_quantize` | par dct quantize (routine) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_part2.c:7` | `wubu_amp_partitions` | G1.10: Asymmetric Motion Partitions | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_part2.c:20` | `wubu_mv_round_halfpel` | G1.13: MV rounding | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_part2.c:24` | `wubu_mv_round_integer` | mv round integer (routine) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_part2.c:34` | `wubu_adapt_search_range` | adapt search range (search) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_part2.c:53` | `wubu_sad_aligned` | G1.19: aligned SAD | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_part2.c:60` | `wubu_rd_cost` | G1.20: RD cost | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_part2.c:68` | `wubu_rd_best_mv` | rd best mv (routine) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_partitions.c:16` | `wubu_block_variance` | Block variance for early termination | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_partitions.c:34` | `wubu_enum_partitions` | Partition enumeration for a block | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_partitions.c:82` | `wubu_diamond_search` | Diamond search ME with early termination. Returns SAD of best match. Sets MV in quarter-pel units. | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_partitions.c:126` | `wubu_hexagon_search` | Hexagon search ME — better for larger motion ranges | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_rd_subpix.c:26` | `wubu_sp_rotate` | sp rotate (rotate) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_rdo.c:19` | `wubu_lambda_from_qp` | G14.08: Lambda from QP ===== H.264/HEVC standard: λ = α × 2^((QP-12)/6) α varies by frame type: I=0.57, P=0.68, B=0.80 | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_rdo.c:33` | `wubu_rd_sse` | G14.01: RD cost ===== SSE = sum of squared errors between original and reconstructed | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_rdo.c:43` | `wubu_rd_estimate_bits` | estimate bits needed for coding a block (rough approximation) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_rdo.c:56` | `wubu_rd_cost` | full RD cost for a candidate encoding | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_rdo.c:73` | `wubu_best_mode` | Full mode decision: evaluate SKIP, INTER, and INTRA for a block. Returns the mode with lowest RD cost. | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_rdo.c:110` | `wubu_can_early_terminate_skip` | G14.09: Skip Early Termination ===== If the SAD between original and prediction is very low AND the block has low variance, we can skip without trying other modes. This saves significant computation on... | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_rdo.c:120` | `wubu_hier_qp_offset` | Hierarchical QP offset ===== B-frame QP offset based on temporal layer depth | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_sao.c:51` | `wubu_sao_band` | apply band offset: add per-band offsets to pixels in value ranges | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_sao.c:66` | `wubu_sao_edge` | apply edge offset: add per-edge-category offsets | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_sao.c:78` | `wubu_sao_band_estimate` | find optimal band offsets by minimizing SSE against original | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_sao.c:106` | `wubu_sao_edge_estimate` | find optimal edge offsets similarly | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_scene.c:17` | `wubu_histogram` | G16.01: Scene Change Detection ===== Compute 32-bin luminance histogram | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_scene.c:24` | `wubu_hist_distance` | Normalized histogram intersection distance: 0=identical, 1=different | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_scene.c:35` | `wubu_scene_change` | Detect scene change between two frames | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_scene.c:50` | `wubu_spatial_complexity` | G16.02: Content Complexity ===== Spatial activity: average edge strength using Sobel-like gradient | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_scene.c:64` | `wubu_temporal_complexity` | Temporal activity: mean absolute pixel difference between frames | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_scene.c:80` | `wubu_adaptive_qp` | G16.03: Adaptive QP from complexity ===== Adjust QP based on content: - High spatial detail → lower QP (more bits to preserve detail) - Low complexity → higher QP (bits won't be missed) Returns QP offset from base. | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_scene.c:97` | `wubu_crf_init` | G16.07: Simple CRF rate control | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_scene.c:103` | `wubu_crf_update` | update QP based on actual vs expected bits | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_screenc.c:10` | `wubu_ibc_search` | IBC Search ===== Searches the already-reconstructed region for a matching block. BV (block vector) = displacement from current position to source. Source must be entirely within reconstructed pixels (above/left). | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_screenc.c:39` | `wubu_ibc_predict` | ibc predict (predict) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_screenc.c:53` | `wubu_palette_extract` | Palette Mode | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_screenc.c:71` | `wubu_palette_encode` | palette encode (encode) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_screenc.c:89` | `wubu_palette_decode` | palette decode (decode) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_screenc.c:95` | `wubu_palette_suitable` | palette suitable (routine) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_simd.c:31` | `wubu_simd_hamilton` | Hamilton Product | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_simd.c:61` | `wubu_simd_hamilton_batch` | batch Hamilton: process n quaternions at once (for flow fields) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_simd.c:97` | `wubu_simd_sad` | SAD (Sum of Absolute Differences) for motion estimation | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_simd.c:138` | `wubu_simd_normalize` | Normalization | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_simd_dct.c:19` | `wubu_sdct_scalar` | Scalar reference for correctness | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_simd_dct.c:34` | `wubu_sdct_avx2` | AVX2 optimized forward DCT ===== Fast 8x8 integer DCT using AAN-style butterflies. Row pass: transform each row (8 values → 8 coefficients) Column pass: transpose, repeat, transpose back. With AVX2 we load a... | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_simd_dct.c:114` | `wubu_sdct_batch` | batch process multiple blocks (for parallel encoding pipeline) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_subpel.c:28` | `wubu_sp_halfpel` | Generate half-pel interpolated frame. Layout: original pixels at even positions, interpolated at odd. Output size = W*2 × H*2 (each dimension doubled). Positions: (0,0)=orig, (1,0)=H-halfpel, (0,1)=V-halfpel,... | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_subpel.c:90` | `wubu_sp_get` | Get pixel value at fractional position (quarter-pel precision). dx,dy in quarter-pel units: 0..3 for each axis within a full pel. Uses bilinear from nearest half-pel grid points. | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_subpel.c:122` | `wubu_sp_me` | Sub-pixel motion estimation: search over integer + half + quarter pel. Returns best MV with quarter-pel precision. | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_sweeptime.c:10` | `wubu_st_x_to_t` | st x to t (routine) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_sweeptime.c:14` | `wubu_st_t_to_x` | st t to x (routine) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_sweeptime.c:22` | `wubu_st_t_to_frame` | which frame does time t fall in at fps? | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_transform.c:78` | `wubu_tr_forward` | Public API | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_transform.c:84` | `wubu_tr_inverse` | tr inverse (routine) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_transform.c:153` | `wubu_tr_skip` | transform skip: just copy | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_transform.c:158` | `wubu_tr_quantize_m` | quantize with scaling matrix (per-coefficient weights) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_transform.c:168` | `wubu_tr_dequantize_m` | tr dequantize m (routine) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_transform.c:199` | `wubu_tr_get_qmat` | tr get qmat (get) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_transform.c:206` | `wubu_tr_get_sizes` | C9: multi-size public API | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_transform.c:213` | `wubu_tr_forward_size` | tr forward size (routine) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_transform.c:223` | `wubu_tr_inverse_size` | tr inverse size (routine) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_transform.c:233` | `wubu_tr_forward_dst7_4x4` | tr forward dst7 4x4 (routine) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_transform.c:240` | `wubu_tr_inverse_dst7_4x4` | tr inverse dst7 4x4 (routine) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_transform.c:285` | `wubu_tr_get_qmat_size` | Get quantization matrix for a given transform size | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_transform.c:296` | `wubu_tr_size_to_index` | Map transform size to qmat index for trellis quantization | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_trellis.c:24` | `tr_bits_for_level` | bits needed to code a nonzero coefficient value | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_trellis.c:48` | `wubu_trellis_quantize` | Trellis-optimized quantization of one coefficient block. For each coefficient independently, picks the level in {0, floor(q), ceil(q)} that minimizes D + λ·R. Returns total RD cost. Writes optimal levels to... | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_trellis.c:102` | `wubu_trellis_vs_rounding` | Compare trellis vs standard rounding on a block. Returns total trellis RD cost. Outputs: SSE and bits for both methods. | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_utils.c:10` | `wubu_bilinear_sample` | #include <string.h> #include <stdlib.h> #include "wubumath.h" Slermed from vhf_audio.py wubu_utils.c -- Utility functions (bilinear sampling, box blur) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_utils.c:49` | `wubu_box_blur_5x5` | box blur 5x5 (routine) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_utils.c:86` | `wubu_generate_audio_strip` | generate audio strip (routine) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_utils.c:112` | `wubu_compose_canvas` | compose canvas (routine) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_yuv420.c:19` | `wubu_rgb_to_yuv420` | RGB→YUV420: Y at full res, U/V at half res | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_yuv420.c:45` | `wubu_yuv420_to_rgb` | YUV420→RGB: reconstruct full-resolution RGB from Y + subsampled U/V | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_yuv420.c:67` | `wubu_yuv420_size` | get total YUV420 data size | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_zigrle.c:19` | `wubu_zz_scan` | zz scan (routine) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_zigrle.c:23` | `wubu_zz_unscan` | zz unscan (routine) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_zigrle.c:31` | `wubu_rle_encode` | rle encode (encode) | none | **PRESENT-UNWIRED** | modality/speed/memory |
| `src/math/wubu_zigrle.c:45` | `wubu_rle_decode` | rle decode (decode) | none | **PRESENT-UNWIRED** | modality/speed/memory |

## Quantum, topological, and representation algebra

SU(2)_k anyons, Coxeter words, Wigner 3j/Clebsch-Gordan.

| Source (file:line) | Exported function | What it computes | WuBuPreTrain live path | Status | Expected effect |
|---|---|---|---|---|---|
| `src/math/wubu_anyon.c:52` | `quantum_6j` | quantum 6j (routine) | none | **PRESENT-UNWIRED** | analysis |
| `src/math/wubu_anyon.c:101` | `anyon_R` | anyon R (routine) | none | **PRESENT-UNWIRED** | analysis |
| `src/math/wubu_anyon.c:123` | `anyon_system_su2k` | anyon system su2k (routine) | none | **PRESENT-UNWIRED** | analysis |
| `src/math/wubu_anyon.c:162` | `anyon_system_ising` | anyon system ising (routine) | none | **PRESENT-UNWIRED** | analysis |
| `src/math/wubu_anyon.c:163` | `anyon_system_fibonacci` | anyon system fibonacci (routine) | none | **PRESENT-UNWIRED** | analysis |
| `src/math/wubu_anyon.c:165` | `anyon_free` | anyon free (free) | none | **PRESENT-UNWIRED** | analysis |
| `src/math/wubu_coxeter.c:8` | `wubu_coxeter_length` | adjacent transpositions (s_i) to sort it = inversion count. Given a permutation (as array of n ints), compute minimum number of Coxeter length for symmetric group S_n: | none | **PRESENT-UNWIRED** | analysis |
| `src/math/wubu_rep_theory.c:96` | `wubu_wigner_3j` | wigner 3j (routine) | none | **PRESENT-UNWIRED** | analysis |
| `src/math/wubu_rep_theory.c:100` | `wubu_cg` | cg (routine) | none | **PRESENT-UNWIRED** | analysis |

## Physics integrators

Symplectic/leapfrog and N-body integrators under WuBuMath/src/physics.

| Source (file:line) | Exported function | What it computes | WuBuPreTrain live path | Status | Expected effect |
|---|---|---|---|---|---|
| `src/physics/wubu_leapfrog.c:6` | `wubu_leapfrog` | leapfrog (routine) | none | **PRESENT-UNWIRED** | world models |
| `src/physics/wubu_nbody.c:30` | `wubu_nbody_step` | nbody step (routine) | none | **PRESENT-UNWIRED** | world models |
| `src/physics/wubu_physics_manifold.c:3` | `wubu_hamiltonian` | hamiltonian (routine) | none | **PRESENT-UNWIRED** | world models |
| `src/physics/wubu_symplectic.c:5` | `wubu_symplectic_step` | symplectic step (routine) | none | **PRESENT-UNWIRED** | world models |

## Evaluation, monitoring, and utilities

Accuracy/BPC/quality metrics, RNG and timing utilities.

| Source (file:line) | Exported function | What it computes | WuBuPreTrain live path | Status | Expected effect |
|---|---|---|---|---|---|
| `src/math/wubu_bench_quality.c:13` | `wubu_q_psnr` | Peak Signal-to-Noise Ratio in dB for RGB frames | none | **PRESENT-UNWIRED** | analysis |
| `src/math/wubu_bench_quality.c:26` | `wubu_q_ssim` | SSIM on luminance (approximate: global SSIM, not windowed) | none | **PRESENT-UNWIRED** | analysis |
| `src/math/wubu_bench_quality.c:47` | `wubu_q_mae` | mean absolute per-channel error | none | **PRESENT-UNWIRED** | analysis |
| `src/math/wubu_bench_quality.c:56` | `wubu_q_report` | full report for one frame pair | none | **PRESENT-UNWIRED** | analysis |
| `src/math/wubu_benchmark.c:3` | `wubu_bench` | bench (routine) | none | **PRESENT-UNWIRED** | analysis |
| `src/math/wubu_eval.c:3` | `wubu_accuracy` | accuracy (routine) | `src/wubu_model.c:wubu_eval_bytes_ex` | **PARTIAL** | BPC measure |
| `src/math/wubu_eval.c:8` | `wubu_perplexity` | perplexity (routine) | `src/wubu_model.c:wubu_eval_bytes_ex` | **PARTIAL** | BPC measure |
| `src/math/wubu_eval.c:13` | `wubu_f1_score` | f1 score (score) | `src/wubu_model.c:wubu_eval_bytes_ex` | **PARTIAL** | BPC measure |
| `src/math/wubu_renyi.c:3` | `wubu_renyi_entropy` | renyi entropy (routine) | none | **PRESENT-UNWIRED** | analysis |
| `src/math/wubu_rng.c:4` | `wubu_rng_seed` | rng seed (routine) | `src/wubu_model.c:wubu_splitmix64` | **PARTIAL** | analysis |
| `src/math/wubu_rng.c:5` | `wubu_rng_next` | rng next (routine) | `src/wubu_model.c:rng_next` | **PARTIAL** | analysis |
| `src/math/wubu_rng.c:11` | `wubu_rng_uniform` | rng uniform (routine) | `src/wubu_model.c:rng_uniform` | **PARTIAL** | analysis |
| `src/math/wubu_rng.c:14` | `wubu_rng_normal` | rng normal (routine) | `src/wubu_model.c:rng_normal` | **PARTIAL** | analysis |
| `src/math/wubu_speed.c:14` | `wubu_time_now` | time now (routine) | none | **PRESENT-UNWIRED** | analysis |
| `src/math/wubu_speed.c:38` | `wubu_speed_config` | speed config (routine) | none | **PRESENT-UNWIRED** | analysis |
| `src/math/wubu_speed.c:51` | `wubu_bench_me_throughput` | bench me throughput (routine) | none | **PRESENT-UNWIRED** | analysis |
| `src/math/wubu_ssim.c:16` | `wubu_psnr_channel` | PSNR per channel | none | **PRESENT-UNWIRED** | analysis |
| `src/math/wubu_ssim.c:67` | `wubu_ssim` | global SSIM: average of local window SSIMs | none | **PRESENT-UNWIRED** | analysis |
| `src/math/wubu_ssim.c:94` | `wubu_msssim` | msssim (routine) | none | **PRESENT-UNWIRED** | analysis |
| `src/math/wubu_ssim.c:138` | `wubu_bdrate` | BD-Rate ===== Calculate Bjontegaard Delta Rate between two RD curves. Uses the cubic polynomial integration method. rate_a/dist_a: codec A's curve rate_b/dist_b: codec B's curve n_points: number of points on... | none | **PRESENT-UNWIRED** | analysis |

## Missing equation-level constructs (MISSING)

These constructs are not implemented as such anywhere in `WuBuMath/src/math` and remain true gaps (some have partial live approximations noted in `docs/MATH_GAP_MAP.md`).

| Construct | Equation / operation | Live state | Expected effect |
|---|---|---|---|
| Geodesic shared input-output vocabulary decoding | logits `-d_c(h_t, e_w)^2/tau` over the shared vocabulary ball table with learned `tau` | live `--geodesic-decode` exists (`src/wubu_model.c:wubu_geo_logits_fwd`), but the shared table/atomic gradient is not the default readout | BPC (readout parameters, G1) |
| Intrinsic Poincare RMSNorm | conformal-factor-aware normalization inside the ball, not tangent-space layer norm | `wubu_hnorm.c:22` implements tangent-space Poincaré LayerNorm, not intrinsic RMSNorm | BPC / stability |
| Hyperbolic/Riemannian RoPE for the live attention layout | Lorentz-boost or ball-isometry positional rotation in each head | `wubu_hope.c:28` exists; live RoPE (`src/wubu_model.c:rope_rotate_inplace`) is Euclidean | BPC / long context (G7) |
| HELM-MiCE mixture-of-curvature experts with load balance | route tokens to experts with distinct learned curvatures and balance loss | `wubu_hmix.c`, `wubu_prodman.c`, `wubu_hmoe.c` exist; `--moe-experts` is a side prototype (`src/wubu_main.c:wubu_ball_moe_forward`) | BPC / capacity |
| Curvature-aware nonlinear optimizer for all Poincaré parameters | full-vector Riemannian Adam/Muon with parallel-transported moments | only curvature scalar + optional embedding rows (`src/wubu_model.c:wubu_shell_curvature_objective`, `src/wubu_model.c:wubu_ep_row_fwd`) | BPC / stability |
| Intrinsic hyperbolic KV-cache attention | on-ball key/value cache with geodesic scoring | live KV cache is Euclidean/F16 (`src/wubu_kvfs.c:wubu_kvfs_append_token`); `wubu_kvcache.c` is unwired | memory / G7 |

## Live-path gap summary

- **WIRED (23):** Möbius add/norm, origin exp/log maps, parallel transport, Poincaré distance, Einstein midpoint, curvature bounds, curvature transport, conformal clipping, Riemannian Adam, ball attention matching, curvature router, geodesic decode.
- **PARTIAL (67):** base-point exp/log maps, product-head split, Lorentz/Poincaré bridges (sphere stack side path), layer transport flag (off), row-wise Riemannian AdamW (off), hyperbolic MoE side module, metric/entropy monitors, learned-position alternatives.
- **PRESENT-UNWIRED (420):** full hyperbolic transformer blocks (`wubu_hblock.c`, `wubu_hconv.c`, `wubu_hnorm.c`, `wubu_hdropout.c`), intrinsic positional encodings (`wubu_hope.c`), Poincaré KV cache, hyperbolic layers/graphs/clustering, all codec/modality/quantum/physics helpers.

## Ranked wiring candidates

The highest expected-gain-per-cost items from this inventory are ranked in [`research/math_cards_math.json`](../../research/math_cards_math.json). Wiring existing owner math comes first: gyromidpoint attention aggregation, the complete hyperbolic transformer block, Lorentz hidden layers, hyperbolic dropout, Euclidean-parametrized embeddings, and spectral/entropy guards. No BPC gain is claimed here without a matched-token GPU A/B.
