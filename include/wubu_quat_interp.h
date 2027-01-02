/*
 * wubu_quat_interp.h -- SLERP / dual-quaternion SCLERP for shell interpolation.
 *
 * Reimplements the WuBuMath test_wubu_slerp_path.c / test_wubu_sclerp.c
 * invariants in C11: exact endpoints, unit norm, constant angular speed,
 * shortest arc, and screw-linear translation for dual quaternions.
 *
 * Used by the nest merge to blend rotation-bearing shell parameters
 * (the d == 4 nest rotation is two raw quaternions (qL, qR)) while every
 * non-rotation parameter keeps the existing Euclidean / Einstein midpoint.
 */
#ifndef WUBU_QUAT_INTERP_H
#define WUBU_QUAT_INTERP_H

#include <stdbool.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Unit-quaternion SLERP from a to b at t in [0, 1] (Shoemake).
 *   - inputs are normalized; a zero-norm or non-finite input returns -1
 *   - shortest arc: b is negated when a.b < 0
 *   - t = 0 returns a, t = 1 returns b (sign-flipped for the shortest arc)
 *   - output is unit norm and turns at constant angular speed
 * Returns 0 on success. */
int wubu_quat_slerp(const double a[4], const double b[4], double t, double out[4]);

/* Dual-quaternion SCLERP (screw-linear) from a to b at t in [0, 1].
 * Layout: [rw, rx, ry, rz, dw, dx, dy, dz] -- unit real quaternion plus a
 * dual part orthogonal to it (r . d = 0).  Rotation and translation blend
 * along the screw; a pure translation blends linearly.  Returns 0 on success,
 * -1 on a zero-norm or non-finite input. */
int wubu_dualquat_sclerp(const double a[8], const double b[8], double t, double out[8]);

/* True when n is a supported quaternion block size: 4 (single quaternion)
 * or 8 (the pair (qL, qR) that wubu_nest_rot stores for d == 4). */
bool wubu_quat_interp_size_supported(size_t n);

/* Equal-weight geodesic blend of n_blocks parameter blocks of length n.
 * n == 4: one quaternion per block; n == 8: two quaternions (qL, qR) per
 * block, each SLERPed independently.  Chain-SLERP folds block i into the
 * running result at weight 1/(i+1).  Returns 0 on success and -1 when a
 * block is malformed (zero norm / non-finite); out is left untouched then so
 * the caller can keep its Euclidean fallback. */
int wubu_quat_interp_blocks(const float *const *blocks, size_t n_blocks,
                            size_t n, float *out);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_QUAT_INTERP_H */
