/*
 * wubu_gpu_kernels.cu -- NVIDIA CUDA device kernels for the WuBu GPU backend.
 *
 * Compiled only with -DWUBU_USE_CUDA via nvcc. Every curvature, clamp epsilon,
 * dimension, transpose flag, tile and block size is a runtime parameter. The
 * extern "C" entry points implement the wubu_cuda_* C-ABI hooks declared in
 * wubu_gpu_backend.h and stage host side buffers to/from device memory.
 */
#include <cuda_runtime.h>

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>

#include "wubu_gpu_backend.h"
#include "wubu_gpu_kernel_math.h"
extern "C" {
#include "wubu_ball_ssm.h"
#include "wubu_ball_moe_ffn.h"
#include "wubu_loxorel.h"
#include "wubu_space.h"
#include "wubu_huginn.h"
#include "wubu_mp2s.h"
}
#include "wubu_riemann_opt.h"

/* Warp free block-wide sum reduction that works for any block size. */
static __device__ __forceinline__ float wubu_block_sum(float val, float *smem,
                                                       int tid, int nthreads)
{
    smem[tid] = val;
    __syncthreads();
    for (int offset = 1; offset < nthreads; offset <<= 1) {
        if ((tid & ((offset << 1) - 1)) == 0 && tid + offset < nthreads) {
            smem[tid] += smem[tid + offset];
        }
        __syncthreads();
    }
    float result = smem[0];
    __syncthreads();
    return result;
}

/* ------------------------------------------------------------------------- */
/* Device kernels                                                             */
/* ------------------------------------------------------------------------- */

__global__ void wubu_mobius_add_kernel(const float *u, const float *v, float *out,
                                       size_t dim, float c_in, float max_norm, int clamp)
{
    extern __shared__ float smem[];
    int tid = threadIdx.x;
    int nt = blockDim.x;
    size_t row = (size_t)blockIdx.x;
    const float *ur = u + row * dim;
    const float *vr = v + row * dim;
    float *orow = out + row * dim;

    float l_uu = 0.0f, l_vv = 0.0f, l_uv = 0.0f;
    for (size_t i = (size_t)tid; i < dim; i += (size_t)nt) {
        float x = ur[i];
        float y = vr[i];
        l_uu += x * x;
        l_vv += y * y;
        l_uv += x * y;
    }
    float uu = wubu_block_sum(l_uu, smem, tid, nt);
    float vv = wubu_block_sum(l_vv, smem, tid, nt);
    float uv = wubu_block_sum(l_uv, smem, tid, nt);

    double ca, cb;
    wubu_kmath_mobius_coeff(c_in, uu, vv, uv, &ca, &cb);

    float l_n2 = 0.0f;
    for (size_t i = (size_t)tid; i < dim; i += (size_t)nt) {
        float x = wubu_kmath_mobius_elem(ca, cb, ur[i], vr[i]);
        orow[i] = x;
        l_n2 += x * x;
    }
    if (clamp) {
        float n2 = wubu_block_sum(l_n2, smem, tid, nt);
        float scale = wubu_kmath_ball_clamp_scale(n2, max_norm);
        if (scale != 1.0f) {
            for (size_t i = (size_t)tid; i < dim; i += (size_t)nt) {
                orow[i] *= scale;
            }
        }
    }
}

__global__ void wubu_expmap0_kernel(const float *v, float *out, size_t dim,
                                    float c_in, float max_norm, int clamp)
{
    extern __shared__ float smem[];
    int tid = threadIdx.x;
    int nt = blockDim.x;
    size_t row = (size_t)blockIdx.x;
    const float *vr = v + row * dim;
    float *orow = out + row * dim;

    float l_n2 = 0.0f;
    for (size_t i = (size_t)tid; i < dim; i += (size_t)nt) {
        float x = vr[i];
        l_n2 += x * x;
    }
    float n2 = wubu_block_sum(l_n2, smem, tid, nt);
    float f = wubu_kmath_expmap0_scale(c_in, n2);

    float l_out2 = 0.0f;
    for (size_t i = (size_t)tid; i < dim; i += (size_t)nt) {
        float x = wubu_kmath_expmap_elem(f, vr[i]);
        orow[i] = x;
        l_out2 += x * x;
    }
    if (clamp) {
        float total = wubu_block_sum(l_out2, smem, tid, nt);
        float scale = wubu_kmath_ball_clamp_scale(total, max_norm);
        if (scale != 1.0f) {
            for (size_t i = (size_t)tid; i < dim; i += (size_t)nt) {
                orow[i] *= scale;
            }
        }
    }
}

__global__ void wubu_logmap0_kernel(const float *y, float *out, size_t dim,
                                    float c_in, float domain_eps)
{
    extern __shared__ float smem[];
    int tid = threadIdx.x;
    int nt = blockDim.x;
    size_t row = (size_t)blockIdx.x;
    const float *yr = y + row * dim;
    float *orow = out + row * dim;

    float l_n2 = 0.0f;
    for (size_t i = (size_t)tid; i < dim; i += (size_t)nt) {
        float x = yr[i];
        l_n2 += x * x;
    }
    float n2 = wubu_block_sum(l_n2, smem, tid, nt);
    float f = wubu_kmath_logmap0_scale(c_in, n2, domain_eps);
    for (size_t i = (size_t)tid; i < dim; i += (size_t)nt) {
        orow[i] = wubu_kmath_expmap_elem(f, yr[i]);
    }
}

__global__ void wubu_expmap0_bwd_kernel(const float *v, const float *dy, float *dv,
                                        float *dc_out, size_t dim, float c_in)
{
    extern __shared__ float smem[];
    int tid = threadIdx.x;
    int nt = blockDim.x;
    size_t row = (size_t)blockIdx.x;
    const float *vr = v + row * dim;
    const float *dyr = dy + row * dim;
    float *dvr = dv + row * dim;

    float l_n2 = 0.0f, l_dot = 0.0f;
    for (size_t i = (size_t)tid; i < dim; i += (size_t)nt) {
        float x = vr[i];
        float g = dyr[i];
        l_n2 += x * x;
        l_dot += g * x;
    }
    float n2 = wubu_block_sum(l_n2, smem, tid, nt);
    float dot = wubu_block_sum(l_dot, smem, tid, nt);

    double g, coef, dcv;
    wubu_kmath_expmap0_bwd_coeff(c_in, n2, dot, &g, &coef, &dcv);
    for (size_t i = (size_t)tid; i < dim; i += (size_t)nt) {
        dvr[i] = wubu_kmath_bwd_elem(g, coef, dyr[i], vr[i]);
    }
    if (dc_out != nullptr && tid == 0) dc_out[row] = (float)dcv;
}

__global__ void wubu_logmap0_bwd_kernel(const float *y, const float *dy, float *dy_out,
                                        float *dc_out, size_t dim, float c_in,
                                        float domain_eps)
{
    extern __shared__ float smem[];
    int tid = threadIdx.x;
    int nt = blockDim.x;
    size_t row = (size_t)blockIdx.x;
    const float *yr = y + row * dim;
    const float *dyr = dy + row * dim;
    float *outr = dy_out + row * dim;

    float l_n2 = 0.0f, l_dot = 0.0f;
    for (size_t i = (size_t)tid; i < dim; i += (size_t)nt) {
        float x = yr[i];
        float g = dyr[i];
        l_n2 += x * x;
        l_dot += g * x;
    }
    float n2 = wubu_block_sum(l_n2, smem, tid, nt);
    float dot = wubu_block_sum(l_dot, smem, tid, nt);

    double h, coef, dcv;
    wubu_kmath_logmap0_bwd_coeff(c_in, n2, dot, domain_eps, &h, &coef, &dcv);
    for (size_t i = (size_t)tid; i < dim; i += (size_t)nt) {
        outr[i] = wubu_kmath_bwd_elem(h, coef, dyr[i], yr[i]);
    }
    if (dc_out != nullptr && tid == 0) dc_out[row] = (float)dcv;
}

__global__ void wubu_poincare_dist_kernel(const float *x, const float *y, float *out,
                                          size_t dim, float c_in)
{
    extern __shared__ float smem[];
    int tid = threadIdx.x;
    int nt = blockDim.x;
    size_t row = (size_t)blockIdx.x;
    const float *xr = x + row * dim;
    const float *yr = y + row * dim;

    float l_xx = 0.0f, l_yy = 0.0f, l_d2 = 0.0f;
    for (size_t i = (size_t)tid; i < dim; i += (size_t)nt) {
        float a = xr[i];
        float b = yr[i];
        float d = a - b;
        l_xx += a * a;
        l_yy += b * b;
        l_d2 += d * d;
    }
    float xx = wubu_block_sum(l_xx, smem, tid, nt);
    float yy = wubu_block_sum(l_yy, smem, tid, nt);
    float d2 = wubu_block_sum(l_d2, smem, tid, nt);

    if (tid == 0) {
        out[row] = wubu_kmath_poincare_dist(c_in, xx, yy, d2);
    }
}

/* G6 HPQ staged geodesic residual-VQ: one thread per latent vector. */
#define WUBU_HPQ_KERNEL_MAX_D 256

__global__ void wubu_hpq_encode_kernel(const float *codebooks, int L, int K,
                                       int D, float c_in, float cap,
                                       const float *pts, int *codes, int n)
{
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;
    float resid[WUBU_HPQ_KERNEL_MAX_D];
    wubu_kmath_hpq_encode(codebooks, L, K, D, c_in, cap,
                          pts + (size_t)i * (size_t)D,
                          codes + (size_t)i * (size_t)L, resid);
}

__global__ void wubu_hpq_decode_kernel(const float *codebooks, int L, int K,
                                       int D, float cap, const int *codes,
                                       float *pts, int n)
{
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;
    wubu_kmath_hpq_decode(codebooks, L, K, D, cap,
                          codes + (size_t)i * (size_t)L,
                          pts + (size_t)i * (size_t)D);
}

__global__ void wubu_rmsnorm_kernel(const float *x, const float *weight, float *out,
                                    float *rrms_out, size_t dim, float eps)
{
    extern __shared__ float smem[];
    int tid = threadIdx.x;
    int nt = blockDim.x;
    size_t row = (size_t)blockIdx.x;
    const float *xr = x + row * dim;
    float *orow = out + row * dim;

    float l_ss = 0.0f;
    for (size_t i = (size_t)tid; i < dim; i += (size_t)nt) {
        float v = xr[i];
        l_ss += v * v;
    }
    float ss = wubu_block_sum(l_ss, smem, tid, nt);
    float r = wubu_kmath_rmsnorm_inv_rms(ss, dim, eps);
    if (rrms_out != nullptr && tid == 0) rrms_out[row] = r;
    for (size_t i = (size_t)tid; i < dim; i += (size_t)nt) {
        orow[i] = wubu_kmath_rmsnorm_elem(xr[i], r, weight[i]);
    }
}

__global__ void wubu_rmsnorm_bwd_kernel(const float *x, const float *weight,
                                        const float *rrms, const float *dy,
                                        float *dx, float *dw, size_t dim, float eps)
{
    extern __shared__ float smem[];
    int tid = threadIdx.x;
    int nt = blockDim.x;
    size_t row = (size_t)blockIdx.x;
    const float *xr = x + row * dim;
    const float *dyr = dy + row * dim;
    float *dxr = dx + row * dim;

    double r;
    if (rrms != nullptr) {
        r = (double)rrms[row];
    } else {
        double l_ss = 0.0;
        for (size_t i = (size_t)tid; i < dim; i += (size_t)nt) {
            double v = (double)xr[i];
            l_ss += v * v;
        }
        float ss = wubu_block_sum(l_ss, smem, tid, nt);
        r = wubu_kmath_rmsnorm_inv_rms_d(ss, dim, eps);
    }

    double l_dot = 0.0;
    for (size_t i = (size_t)tid; i < dim; i += (size_t)nt) {
        l_dot += (double)dyr[i] * (double)weight[i] * (double)xr[i];
    }
    float dot = wubu_block_sum(l_dot, smem, tid, nt);
    double scf = wubu_kmath_rmsnorm_bwd_scf(r, dot, dim);
    for (size_t i = (size_t)tid; i < dim; i += (size_t)nt) {
        dxr[i] = wubu_kmath_rmsnorm_bwd_dx(r, dyr[i], weight[i], xr[i], scf);
        if (dw != nullptr) {
            atomicAdd(&dw[i], wubu_kmath_rmsnorm_bwd_dw(dyr[i], xr[i], r));
        }
    }
}

__global__ void wubu_gemm_kernel(const float *A, const float *B, float *C,
                                 size_t M, size_t N, size_t K,
                                 size_t lda, size_t ldb, size_t ldc,
                                 float alpha, float beta,
                                 int transA, int transB,
                                 int TM, int TN, int TK)
{
    extern __shared__ float smem[];
    float *As = smem;
    float *Bs = smem + (size_t)TM * (size_t)TK;
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    size_t row0 = (size_t)blockIdx.y * (size_t)TM;
    size_t col0 = (size_t)blockIdx.x * (size_t)TN;
    int nt = blockDim.x * blockDim.y;
    int ltid = ty * blockDim.x + tx;

    float acc = 0.0f;
    for (size_t k0 = 0; k0 < K; k0 += (size_t)TK) {
        for (int idx = ltid; idx < TM * TK; idx += nt) {
            int tr = idx / TK;
            int tk = idx % TK;
            size_t gr = row0 + (size_t)tr;
            size_t gk = k0 + (size_t)tk;
            float val = 0.0f;
            if (gr < M && gk < K) {
                val = A[wubu_kmath_gemm_a_index(gr, gk, transA, lda)];
            }
            As[idx] = val;
        }
        for (int idx = ltid; idx < TK * TN; idx += nt) {
            int tk = idx / TN;
            int tc = idx % TN;
            size_t gk = k0 + (size_t)tk;
            size_t gc = col0 + (size_t)tc;
            float val = 0.0f;
            if (gk < K && gc < N) {
                val = B[wubu_kmath_gemm_b_index(gc, gk, transB, ldb)];
            }
            Bs[idx] = val;
        }
        __syncthreads();
        for (int k = 0; k < TK; k++) {
            acc = wubu_kmath_gemm_fma(acc, As[ty * TK + k], Bs[k * TN + tx]);
        }
        __syncthreads();
    }
    size_t gr = row0 + (size_t)ty;
    size_t gc = col0 + (size_t)tx;
    if (gr < M && gc < N) {
        C[gr * ldc + gc] = wubu_kmath_gemm_epilogue(alpha, acc, beta,
                                                    C[gr * ldc + gc]);
    }
}

/* ------------------------------------------------------------------------- */
/* Host helpers                                                               */
/* ------------------------------------------------------------------------- */

static int cuda_alloc_h2d(float **dptr, const float *src, size_t count)
{
    size_t bytes = count * sizeof(float);
    if (cudaMalloc(dptr, bytes) != cudaSuccess) return -1;
    if (cudaMemcpy(*dptr, src, bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(*dptr);
        *dptr = nullptr;
        return -1;
    }
    return 0;
}

static int cuda_copy_d2h(float *dst, const float *dsrc, size_t count)
{
    return (cudaMemcpy(dst, dsrc, count * sizeof(float), cudaMemcpyDeviceToHost)
            == cudaSuccess) ? 0 : -1;
}

/* A launch can fail synchronously (e.g. no kernel image for the device's SM).
 * cudaDeviceSynchronize alone does not always surface that sticky error, so
 * every launch is checked with cudaGetLastError before we trust the result. */
static int cuda_launch_checked(void)
{
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "[WuBu CUDA] kernel launch error: %s\n",
                cudaGetErrorString(err));
        return -1;
    }
    return 0;
}

static int cuda_sync_checked(void)
{
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        fprintf(stderr, "[WuBu CUDA] kernel execution error: %s\n",
                cudaGetErrorString(err));
        return -1;
    }
    return 0;
}

static int cuda_block_dims(unsigned int block_size, unsigned int max_threads)
{
    if (block_size == 0u || block_size > max_threads) return -1;
    return 0;
}

/* ------------------------------------------------------------------------- */
/* C-ABI dispatch entry points                                                */
/* ------------------------------------------------------------------------- */

extern "C" int wubu_cuda_device_count(int *out_count)
{
    if (!out_count) return -1;
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess) count = 0;
    *out_count = count;
    return 0;
}

extern "C" int wubu_cuda_describe_device(int index, WuBuGpuDeviceInfo *info)
{
    if (!info) return -1;
    cudaDeviceProp prop;
    memset(&prop, 0, sizeof(prop));
    if (cudaGetDeviceProperties(&prop, index) != cudaSuccess) return -1;
    snprintf(info->name, sizeof(info->name), "%.127s", prop.name);
    snprintf(info->vendor, sizeof(info->vendor), "%s", "nvidia");
    info->global_mem_bytes = (size_t)prop.totalGlobalMem;
    info->compute_major = prop.major;
    info->compute_minor = prop.minor;
    info->multiprocessor_count = prop.multiProcessorCount;
    info->kind = WUBU_GPU_CUDA;
    info->available = true;
    return 0;
}

extern "C" int wubu_cuda_buffer_alloc(void **ptr, size_t bytes)
{
    if (!ptr) return -1;
    *ptr = nullptr;
    if (cudaMalloc(ptr, bytes) != cudaSuccess) return -1;
    return 0;
}

extern "C" void wubu_cuda_buffer_free(void *ptr)
{
    if (ptr) (void)cudaFree(ptr);
}

extern "C" int wubu_cuda_memcpy_h2d(void *dst, const void *src, size_t bytes)
{
    return (cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice) == cudaSuccess) ? 0 : -1;
}

extern "C" int wubu_cuda_memcpy_d2h(void *dst, const void *src, size_t bytes)
{
    return (cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost) == cudaSuccess) ? 0 : -1;
}

extern "C" void wubu_cuda_sync(void)
{
    (void)cudaDeviceSynchronize();
}

extern "C" int wubu_cuda_mobius_add_f32(const WuBuGpuBallConfig *cfg,
                                        const float *u, const float *v, float *out,
                                        size_t batch, size_t dim)
{
    if (!cfg || !u || !v || !out || batch == 0u || dim == 0u) return -1;
    if (!(cfg->curvature > 0.0f)) return -1;
    if (cuda_block_dims(cfg->block_size, 1024u) != 0) return -1;
    int threads = (int)cfg->block_size;
    size_t n = batch * dim;
    float *d_u = nullptr, *d_v = nullptr, *d_o = nullptr;
    int rc = -1;
    if (cuda_alloc_h2d(&d_u, u, n) != 0) goto cleanup;
    if (cuda_alloc_h2d(&d_v, v, n) != 0) goto cleanup;
    if (cudaMalloc(&d_o, n * sizeof(float)) != cudaSuccess) goto cleanup;
    wubu_mobius_add_kernel<<<(unsigned int)batch, threads, (size_t)threads * sizeof(float)>>>(
        d_u, d_v, d_o, dim, cfg->curvature, cfg->max_norm,
        (cfg->max_norm > 0.0f) ? 1 : 0);
    if (cuda_launch_checked() != 0) goto cleanup;
    if (cuda_sync_checked() != 0) goto cleanup;
    if (cuda_copy_d2h(out, d_o, n) != 0) goto cleanup;
    rc = 0;
cleanup:
    if (d_u) cudaFree(d_u);
    if (d_v) cudaFree(d_v);
    if (d_o) cudaFree(d_o);
    return rc;
}

/* Poincare-ball memory index: pairwise geodesic distance from one query to
 * every stored passage on the ball (closed-form Mobius distance, float32). */
__global__ void wubu_ball_memory_dist_kernel(const float *pts, const float *query,
                                             float *dist, uint32_t n, uint32_t dim,
                                             float c)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float *a = pts + (size_t)i * dim;
    float na2 = 0.0f, nb2 = 0.0f, ab = 0.0f;
    for (uint32_t j = 0; j < dim; ++j) {
        float av = a[j], bv = query[j];
        na2 += av * av;
        nb2 += bv * bv;
        ab += av * bv;
    }
    float coef_a = 1.0f - 2.0f * c * ab + c * nb2;
    float coef_b = 1.0f - c * na2;
    float denom = 1.0f - 2.0f * c * ab + c * c * na2 * nb2;
    if (fabsf(denom) < 1e-8f) denom = 1e-8f;
    float w2 = coef_a * coef_a * na2 + coef_b * coef_b * nb2
             - 2.0f * coef_a * coef_b * ab;
    if (w2 < 0.0f) w2 = 0.0f;
    float x = sqrtf(c * w2) / fabsf(denom);
    if (x >= 1.0f) x = 1.0f - 1e-6f;
    dist[i] = (2.0f / sqrtf(c)) * atanhf(x);
}

extern "C" int wubu_cuda_ball_memory_dist(const float *pts, const float *query,
                                          uint32_t n, uint32_t dim, float c,
                                          float *out_dist)
{
    if (!pts || !query || !out_dist || n == 0u || dim == 0u || !(c > 0.0f))
        return -1;
    size_t np = (size_t)n * dim;
    float *d_pts = nullptr, *d_q = nullptr, *d_d = nullptr;
    int rc = -1;
    if (cudaMalloc(&d_pts, np * sizeof(float)) != cudaSuccess) goto cleanup;
    if (cudaMalloc(&d_q, (size_t)dim * sizeof(float)) != cudaSuccess) goto cleanup;
    if (cudaMalloc(&d_d, (size_t)n * sizeof(float)) != cudaSuccess) goto cleanup;
    if (cudaMemcpy(d_pts, pts, np * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess)
        goto cleanup;
    if (cudaMemcpy(d_q, query, (size_t)dim * sizeof(float), cudaMemcpyHostToDevice)
        != cudaSuccess)
        goto cleanup;
    wubu_ball_memory_dist_kernel<<<(unsigned int)((n + 127u) / 128u), 128u>>>(
        d_pts, d_q, d_d, n, dim, c);
    if (cuda_launch_checked() != 0) goto cleanup;
    if (cuda_sync_checked() != 0) goto cleanup;
    if (cudaMemcpy(out_dist, d_d, (size_t)n * sizeof(float), cudaMemcpyDeviceToHost)
        != cudaSuccess)
        goto cleanup;
    rc = 0;
cleanup:
    if (d_pts) cudaFree(d_pts);
    if (d_q) cudaFree(d_q);
    if (d_d) cudaFree(d_d);
    return rc;
}

extern "C" int wubu_cuda_expmap0_f32(const WuBuGpuBallConfig *cfg,
                                     const float *v, float *out,
                                     size_t batch, size_t dim)
{
    if (!cfg || !v || !out || batch == 0u || dim == 0u) return -1;
    if (!(cfg->curvature > 0.0f)) return -1;
    if (cuda_block_dims(cfg->block_size, 1024u) != 0) return -1;
    int threads = (int)cfg->block_size;
    size_t n = batch * dim;
    float *d_v = nullptr, *d_o = nullptr;
    int rc = -1;
    if (cuda_alloc_h2d(&d_v, v, n) != 0) goto cleanup;
    if (cudaMalloc(&d_o, n * sizeof(float)) != cudaSuccess) goto cleanup;
    wubu_expmap0_kernel<<<(unsigned int)batch, threads, (size_t)threads * sizeof(float)>>>(
        d_v, d_o, dim, cfg->curvature, cfg->max_norm,
        (cfg->max_norm > 0.0f) ? 1 : 0);
    if (cuda_launch_checked() != 0) goto cleanup;
    if (cuda_sync_checked() != 0) goto cleanup;
    if (cuda_copy_d2h(out, d_o, n) != 0) goto cleanup;
    rc = 0;
cleanup:
    if (d_v) cudaFree(d_v);
    if (d_o) cudaFree(d_o);
    return rc;
}

extern "C" int wubu_cuda_logmap0_f32(const WuBuGpuBallConfig *cfg,
                                     const float *y, float *out,
                                     size_t batch, size_t dim)
{
    if (!cfg || !y || !out || batch == 0u || dim == 0u) return -1;
    if (!(cfg->curvature > 0.0f)) return -1;
    if (cuda_block_dims(cfg->block_size, 1024u) != 0) return -1;
    int threads = (int)cfg->block_size;
    size_t n = batch * dim;
    float *d_y = nullptr, *d_o = nullptr;
    int rc = -1;
    if (cuda_alloc_h2d(&d_y, y, n) != 0) goto cleanup;
    if (cudaMalloc(&d_o, n * sizeof(float)) != cudaSuccess) goto cleanup;
    wubu_logmap0_kernel<<<(unsigned int)batch, threads, (size_t)threads * sizeof(float)>>>(
        d_y, d_o, dim, cfg->curvature, cfg->domain_eps);
    if (cuda_launch_checked() != 0) goto cleanup;
    if (cuda_sync_checked() != 0) goto cleanup;
    if (cuda_copy_d2h(out, d_o, n) != 0) goto cleanup;
    rc = 0;
cleanup:
    if (d_y) cudaFree(d_y);
    if (d_o) cudaFree(d_o);
    return rc;
}

extern "C" int wubu_cuda_expmap0_bwd_f32(const WuBuGpuBallConfig *cfg,
                                         const float *v, const float *dy, float *dv,
                                         float *dc_out, size_t batch, size_t dim)
{
    if (!cfg || !v || !dy || !dv || batch == 0u || dim == 0u) return -1;
    if (!(cfg->curvature > 0.0f)) return -1;
    if (cuda_block_dims(cfg->block_size, 1024u) != 0) return -1;
    int threads = (int)cfg->block_size;
    size_t n = batch * dim;
    float *d_v = nullptr, *d_dy = nullptr, *d_dv = nullptr, *d_dc = nullptr;
    int rc = -1;
    if (cuda_alloc_h2d(&d_v, v, n) != 0) goto cleanup;
    if (cuda_alloc_h2d(&d_dy, dy, n) != 0) goto cleanup;
    if (cudaMalloc(&d_dv, n * sizeof(float)) != cudaSuccess) goto cleanup;
    if (dc_out && cudaMalloc(&d_dc, batch * sizeof(float)) != cudaSuccess) goto cleanup;
    wubu_expmap0_bwd_kernel<<<(unsigned int)batch, threads, (size_t)threads * sizeof(float)>>>(
        d_v, d_dy, d_dv, d_dc, dim, cfg->curvature);
    if (cuda_launch_checked() != 0) goto cleanup;
    if (cuda_sync_checked() != 0) goto cleanup;
    if (cuda_copy_d2h(dv, d_dv, n) != 0) goto cleanup;
    if (dc_out && cuda_copy_d2h(dc_out, d_dc, batch) != 0) goto cleanup;
    rc = 0;
cleanup:
    if (d_v) cudaFree(d_v);
    if (d_dy) cudaFree(d_dy);
    if (d_dv) cudaFree(d_dv);
    if (d_dc) cudaFree(d_dc);
    return rc;
}

extern "C" int wubu_cuda_logmap0_bwd_f32(const WuBuGpuBallConfig *cfg,
                                         const float *y, const float *dy, float *dy_out,
                                         float *dc_out, size_t batch, size_t dim)
{
    if (!cfg || !y || !dy || !dy_out || batch == 0u || dim == 0u) return -1;
    if (!(cfg->curvature > 0.0f)) return -1;
    if (cuda_block_dims(cfg->block_size, 1024u) != 0) return -1;
    int threads = (int)cfg->block_size;
    size_t n = batch * dim;
    float *d_y = nullptr, *d_dy = nullptr, *d_o = nullptr, *d_dc = nullptr;
    int rc = -1;
    if (cuda_alloc_h2d(&d_y, y, n) != 0) goto cleanup;
    if (cuda_alloc_h2d(&d_dy, dy, n) != 0) goto cleanup;
    if (cudaMalloc(&d_o, n * sizeof(float)) != cudaSuccess) goto cleanup;
    if (dc_out && cudaMalloc(&d_dc, batch * sizeof(float)) != cudaSuccess) goto cleanup;
    wubu_logmap0_bwd_kernel<<<(unsigned int)batch, threads, (size_t)threads * sizeof(float)>>>(
        d_y, d_dy, d_o, d_dc, dim, cfg->curvature, cfg->domain_eps);
    if (cuda_launch_checked() != 0) goto cleanup;
    if (cuda_sync_checked() != 0) goto cleanup;
    if (cuda_copy_d2h(dy_out, d_o, n) != 0) goto cleanup;
    if (dc_out && cuda_copy_d2h(dc_out, d_dc, batch) != 0) goto cleanup;
    rc = 0;
cleanup:
    if (d_y) cudaFree(d_y);
    if (d_dy) cudaFree(d_dy);
    if (d_o) cudaFree(d_o);
    if (d_dc) cudaFree(d_dc);
    return rc;
}

extern "C" int wubu_cuda_poincare_dist_f32(const WuBuGpuBallConfig *cfg,
                                           const float *x, const float *y, float *out,
                                           size_t batch, size_t dim)
{
    if (!cfg || !x || !y || !out || batch == 0u || dim == 0u) return -1;
    if (!(cfg->curvature > 0.0f)) return -1;
    if (cuda_block_dims(cfg->block_size, 1024u) != 0) return -1;
    int threads = (int)cfg->block_size;
    size_t n = batch * dim;
    float *d_x = nullptr, *d_y = nullptr, *d_o = nullptr;
    int rc = -1;
    if (cuda_alloc_h2d(&d_x, x, n) != 0) goto cleanup;
    if (cuda_alloc_h2d(&d_y, y, n) != 0) goto cleanup;
    if (cudaMalloc(&d_o, batch * sizeof(float)) != cudaSuccess) goto cleanup;
    wubu_poincare_dist_kernel<<<(unsigned int)batch, threads, (size_t)threads * sizeof(float)>>>(
        d_x, d_y, d_o, dim, cfg->curvature);
    if (cuda_launch_checked() != 0) goto cleanup;
    if (cuda_sync_checked() != 0) goto cleanup;
    if (cuda_copy_d2h(out, d_o, batch) != 0) goto cleanup;
    rc = 0;
cleanup:
    if (d_x) cudaFree(d_x);
    if (d_y) cudaFree(d_y);
    if (d_o) cudaFree(d_o);
    return rc;
}

extern "C" int wubu_cuda_hpq_encode_f32(const WuBuGpuHpqConfig *cfg,
                                        const float *pts, int n_vecs, int *codes)
{
    if (!cfg || !cfg->codebooks || !pts || !codes || n_vecs <= 0) return -1;
    if (cfg->L <= 0 || cfg->K <= 0 || cfg->D <= 0 ||
        cfg->D > WUBU_HPQ_KERNEL_MAX_D) return -1;
    if (!(cfg->curvature > 1e-12f) || !(cfg->cap > 0.0f)) return -1;
    size_t cb_n = (size_t)cfg->L * (size_t)cfg->K * (size_t)cfg->D;
    size_t pt_n = (size_t)n_vecs * (size_t)cfg->D;
    size_t code_n = (size_t)n_vecs * (size_t)cfg->L;
    float *d_cb = nullptr, *d_pts = nullptr;
    int *d_codes = nullptr;
    int rc = -1;
    if (cuda_alloc_h2d(&d_cb, cfg->codebooks, cb_n) != 0) goto cleanup;
    if (cuda_alloc_h2d(&d_pts, pts, pt_n) != 0) goto cleanup;
    if (cudaMalloc(&d_codes, code_n * sizeof(int)) != cudaSuccess) goto cleanup;
    {
        int threads = 128;
        int blocks = (n_vecs + threads - 1) / threads;
        wubu_hpq_encode_kernel<<<blocks, threads>>>(
            d_cb, cfg->L, cfg->K, cfg->D, cfg->curvature, cfg->cap,
            d_pts, d_codes, n_vecs);
    }
    if (cuda_launch_checked() != 0) goto cleanup;
    if (cuda_sync_checked() != 0) goto cleanup;
    if (cudaMemcpy(codes, d_codes, code_n * sizeof(int),
                   cudaMemcpyDeviceToHost) != cudaSuccess) goto cleanup;
    rc = 0;
cleanup:
    if (d_cb) cudaFree(d_cb);
    if (d_pts) cudaFree(d_pts);
    if (d_codes) cudaFree(d_codes);
    return rc;
}

extern "C" int wubu_cuda_hpq_decode_f32(const WuBuGpuHpqConfig *cfg,
                                        const int *codes, int n_vecs, float *pts)
{
    if (!cfg || !cfg->codebooks || !codes || !pts || n_vecs <= 0) return -1;
    if (cfg->L <= 0 || cfg->K <= 0 || cfg->D <= 0 ||
        cfg->D > WUBU_HPQ_KERNEL_MAX_D) return -1;
    if (!(cfg->cap > 0.0f)) return -1;
    size_t cb_n = (size_t)cfg->L * (size_t)cfg->K * (size_t)cfg->D;
    size_t pt_n = (size_t)n_vecs * (size_t)cfg->D;
    size_t code_n = (size_t)n_vecs * (size_t)cfg->L;
    float *d_cb = nullptr, *d_pts = nullptr;
    int *d_codes = nullptr;
    int rc = -1;
    if (cuda_alloc_h2d(&d_cb, cfg->codebooks, cb_n) != 0) goto cleanup;
    if (cudaMalloc(&d_codes, code_n * sizeof(int)) != cudaSuccess) goto cleanup;
    if (cudaMemcpy(d_codes, codes, code_n * sizeof(int),
                   cudaMemcpyHostToDevice) != cudaSuccess) goto cleanup;
    if (cudaMalloc(&d_pts, pt_n * sizeof(float)) != cudaSuccess) goto cleanup;
    {
        int threads = 128;
        int blocks = (n_vecs + threads - 1) / threads;
        wubu_hpq_decode_kernel<<<blocks, threads>>>(
            d_cb, cfg->L, cfg->K, cfg->D, cfg->cap, d_codes, d_pts, n_vecs);
    }
    if (cuda_launch_checked() != 0) goto cleanup;
    if (cuda_sync_checked() != 0) goto cleanup;
    if (cuda_copy_d2h(pts, d_pts, pt_n) != 0) goto cleanup;
    rc = 0;
cleanup:
    if (d_cb) cudaFree(d_cb);
    if (d_pts) cudaFree(d_pts);
    if (d_codes) cudaFree(d_codes);
    return rc;
}

extern "C" int wubu_cuda_rmsnorm_f32(const WuBuGpuRmsNormConfig *cfg,
                                     const float *x, const float *weight, float *out,
                                     float *rrms_out, size_t batch, size_t dim)
{
    if (!cfg || !x || !weight || !out || batch == 0u || dim == 0u) return -1;
    if (cuda_block_dims(cfg->block_size, 1024u) != 0) return -1;
    int threads = (int)cfg->block_size;
    size_t n = batch * dim;
    float *d_x = nullptr, *d_w = nullptr, *d_o = nullptr, *d_rr = nullptr;
    int rc = -1;
    if (cuda_alloc_h2d(&d_x, x, n) != 0) goto cleanup;
    if (cuda_alloc_h2d(&d_w, weight, dim) != 0) goto cleanup;
    if (cudaMalloc(&d_o, n * sizeof(float)) != cudaSuccess) goto cleanup;
    if (rrms_out && cudaMalloc(&d_rr, batch * sizeof(float)) != cudaSuccess) goto cleanup;
    wubu_rmsnorm_kernel<<<(unsigned int)batch, threads, (size_t)threads * sizeof(float)>>>(
        d_x, d_w, d_o, d_rr, dim, cfg->eps);
    if (cuda_launch_checked() != 0) goto cleanup;
    if (cuda_sync_checked() != 0) goto cleanup;
    if (cuda_copy_d2h(out, d_o, n) != 0) goto cleanup;
    if (rrms_out && cuda_copy_d2h(rrms_out, d_rr, batch) != 0) goto cleanup;
    rc = 0;
cleanup:
    if (d_x) cudaFree(d_x);
    if (d_w) cudaFree(d_w);
    if (d_o) cudaFree(d_o);
    if (d_rr) cudaFree(d_rr);
    return rc;
}

extern "C" int wubu_cuda_rmsnorm_bwd_f32(const WuBuGpuRmsNormConfig *cfg,
                                         const float *x, const float *weight,
                                         const float *rrms, const float *dy,
                                         float *dx, float *dw,
                                         size_t batch, size_t dim)
{
    if (!cfg || !x || !weight || !dy || !dx || batch == 0u || dim == 0u) return -1;
    if (cuda_block_dims(cfg->block_size, 1024u) != 0) return -1;
    int threads = (int)cfg->block_size;
    size_t n = batch * dim;
    float *d_x = nullptr, *d_w = nullptr, *d_rr = nullptr, *d_dy = nullptr;
    float *d_dx = nullptr, *d_dw = nullptr;
    int rc = -1;
    if (cuda_alloc_h2d(&d_x, x, n) != 0) goto cleanup;
    if (cuda_alloc_h2d(&d_w, weight, dim) != 0) goto cleanup;
    if (rrms && cuda_alloc_h2d(&d_rr, rrms, batch) != 0) goto cleanup;
    if (cuda_alloc_h2d(&d_dy, dy, n) != 0) goto cleanup;
    if (cudaMalloc(&d_dx, n * sizeof(float)) != cudaSuccess) goto cleanup;
    if (dw) {
        if (cuda_alloc_h2d(&d_dw, dw, dim) != 0) goto cleanup;
    }
    wubu_rmsnorm_bwd_kernel<<<(unsigned int)batch, threads, (size_t)threads * sizeof(double)>>>(
        d_x, d_w, d_rr, d_dy, d_dx, d_dw, dim, cfg->eps);
    if (cuda_launch_checked() != 0) goto cleanup;
    if (cuda_sync_checked() != 0) goto cleanup;
    if (cuda_copy_d2h(dx, d_dx, n) != 0) goto cleanup;
    if (dw && cuda_copy_d2h(dw, d_dw, dim) != 0) goto cleanup;
    rc = 0;
cleanup:
    if (d_x) cudaFree(d_x);
    if (d_w) cudaFree(d_w);
    if (d_rr) cudaFree(d_rr);
    if (d_dy) cudaFree(d_dy);
    if (d_dx) cudaFree(d_dx);
    if (d_dw) cudaFree(d_dw);
    return rc;
}

extern "C" int wubu_cuda_gemm_f32(const WuBuGpuGemmConfig *cfg,
                                  float alpha, float beta,
                                  bool transpose_a, bool transpose_b,
                                  const float *A, const float *B, float *C,
                                  size_t M, size_t N, size_t K,
                                  size_t lda, size_t ldb, size_t ldc)
{
    if (!cfg || !A || !B || !C) return -1;
    if (cfg->tile_m == 0u || cfg->tile_n == 0u || cfg->tile_k == 0u) return -1;
    if (M == 0u || N == 0u || K == 0u) return 0;
    if ((size_t)cfg->tile_m * (size_t)cfg->tile_n > 1024u) return -1;

    size_t a_elems = transpose_a ? (size_t)K * lda : (size_t)M * lda;
    size_t b_elems = transpose_b ? (size_t)N * ldb : (size_t)K * ldb;
    size_t c_elems = (size_t)M * ldc;
    float *d_A = nullptr, *d_B = nullptr, *d_C = nullptr;
    int rc = -1;
    if (cuda_alloc_h2d(&d_A, A, a_elems) != 0) goto cleanup;
    if (cuda_alloc_h2d(&d_B, B, b_elems) != 0) goto cleanup;
    if (cuda_alloc_h2d(&d_C, C, c_elems) != 0) goto cleanup;

    {
        dim3 block((unsigned int)cfg->tile_n, (unsigned int)cfg->tile_m, 1u);
        dim3 grid((unsigned int)((N + cfg->tile_n - 1u) / cfg->tile_n),
                  (unsigned int)((M + cfg->tile_m - 1u) / cfg->tile_m), 1u);
        size_t smem = ((size_t)cfg->tile_m * cfg->tile_k
                       + (size_t)cfg->tile_k * cfg->tile_n) * sizeof(float);
        wubu_gemm_kernel<<<grid, block, smem>>>(
            d_A, d_B, d_C, M, N, K, lda, ldb, ldc, alpha, beta,
            transpose_a ? 1 : 0, transpose_b ? 1 : 0,
            (int)cfg->tile_m, (int)cfg->tile_n, (int)cfg->tile_k);
    }
    if (cuda_launch_checked() != 0) goto cleanup;
    if (cuda_sync_checked() != 0) goto cleanup;
    if (cuda_copy_d2h(C, d_C, c_elems) != 0) goto cleanup;
    rc = 0;
cleanup:
    if (d_A) cudaFree(d_A);
    if (d_B) cudaFree(d_B);
    if (d_C) cudaFree(d_C);
    return rc;
}

/* ========================================================================== */
/* Device-resident WuBu model trainer                                          */
/*                                                                            */
/* Runs the full default WuBu Ball-SSM training step (embedding, RMSNorm,      */
/* causal depthwise conv+SiLU, Poincare ball recurrence, SwiGLU FFN, LM head,  */
/* cross-entropy, backward pass and decoupled AdamW) with parameters,          */
/* gradients, optimizer moments and activations resident on the GPU. The       */
/* supported graph is the default (non-attention, single-loop) configuration;  */
/* every unsupported flag is rejected instead of silently falling back.       */
/* ========================================================================== */

#include "wubu_model.h"

#define WUBU_TRAIN_MAX_DH 64u

static __device__ __forceinline__ double wubu_t_sigmoid(double x)
{
    if (x >= 0.0) {
        double e = exp(-x);
        return 1.0 / (1.0 + e);
    }
    double e = exp(x);
    return e / (1.0 + e);
}

/* Host mirror of the CPU curvature bounded-curvature rule for the per-layer
 * scalar read back from the device alpha_c parameter (one 4-byte D2H transfer
 * per layer per step). */
static double wubu_t_curvature_host(double alpha, double c_min_base,
                                    double c_min_ratio, unsigned int layer)
{
    double floor_c = c_min_base * pow(c_min_ratio, (double)layer);
    double eps = (floor_c * 1e-6 > DBL_EPSILON * 64.0) ? floor_c * 1e-6
                                                       : DBL_EPSILON * 64.0;
    double upper = 1.0 / (1.0 + eps);
    double c;
    if (alpha > 25.0) c = alpha;
    else if (alpha < -25.0) c = exp(alpha);
    else c = log1p(exp(alpha));
    c += floor_c;
    if (!isfinite(c) || c < eps) c = eps;
    if (c > upper) c = upper;
    return c;
}

/* Exact derivative of the host/device bounded-curvature rule w.r.t. alpha:
 * sigmoid(alpha) while softplus(alpha)+floor is strictly inside [eps, upper],
 * zero while the clamp is active. */
static double wubu_t_dcurv_dalpha_host(double alpha, double c_min_base,
                                       double c_min_ratio, unsigned int layer)
{
    double floor_c = c_min_base * pow(c_min_ratio, (double)layer);
    double eps = (floor_c * 1e-6 > DBL_EPSILON * 64.0) ? floor_c * 1e-6
                                                       : DBL_EPSILON * 64.0;
    double upper = 1.0 / (1.0 + eps);
    double sp;
    if (alpha > 25.0) sp = alpha;
    else if (alpha < -25.0) sp = exp(alpha);
    else sp = log1p(exp(alpha));
    double c = sp + floor_c;
    if (!isfinite(c) || c <= eps || c >= upper) return 0.0;
    if (alpha >= 0.0) {
        double e = exp(-alpha);
        return 1.0 / (1.0 + e);
    }
    double e = exp(alpha);
    return e / (1.0 + e);
}

static __device__ double wubu_t_block_sum(double val, double *sred)
{
    for (int off = 16; off > 0; off >>= 1)
        val += __shfl_down_sync(0xffffffffu, val, off);
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    if (lane == 0) sred[wid] = val;
    __syncthreads();
    int nw = ((int)blockDim.x + 31) >> 5;
    if (threadIdx.x < 32) {
        double v = (threadIdx.x < nw) ? sred[threadIdx.x] : 0.0;
        for (int off = 16; off > 0; off >>= 1)
            v += __shfl_down_sync(0xffffffffu, v, off);
        if (threadIdx.x == 0) sred[0] = v;
    }
    __syncthreads();
    double total = sred[0];
    __syncthreads();
    return total;
}

static __device__ __forceinline__ void wubu_t_atomic_max_double(double *addr, double val)
{
    unsigned long long *uaddr = (unsigned long long *)addr;
    unsigned long long old = *uaddr, assumed;
    do {
        assumed = old;
        if (__longlong_as_double(assumed) >= val) break;
        old = atomicCAS(uaddr, assumed, __double_as_longlong(val));
    } while (assumed != old);
}

/* Warp-wide sum, broadcast to every lane. Used by the head-dimension
 * parallel recurrent kernels (ball / delta / nest), where the head slice
 * fits in one warp. */
static __device__ __forceinline__ float wubu_warp_sum_bcast(float v)
{
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_down_sync(0xffffffffu, v, off);
    return __shfl_sync(0xffffffffu, v, 0);
}

/* --- embedding lookup ----------------------------------------------------- */
__global__ void wubu_t_embed_kernel(const float *d_emb, const uint8_t *d_tok,
                                    float *d_x, size_t rows, size_t seq, size_t D,
                                    size_t tok_stride)
{
    size_t total = rows * D;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total; idx += (size_t)gridDim.x * blockDim.x) {
        size_t t = idx / D;
        size_t j = idx % D;
        size_t tok = (t / seq) * tok_stride + (t % seq);
        d_x[idx] = d_emb[(size_t)d_tok[tok] * D + j];
    }
}

/* --- power-tower radial positional encoding (adds to the token input) ---- *
 * rho_k(pos) = log(1 + rho_{k-1}(pos)), rho_0 = pos / ctx, k = 1..levels.
 * mode 1 uses rho_k; mode 2 (learned positional control) uses pos_table. */
__device__ __forceinline__ float wubu_t_rt_rho(unsigned int k, float r)
{
    float v = r;
    for (unsigned int i = 0; i < k; i++) v = log1pf(v);
    return v;
}

__global__ void wubu_t_radial_add_kernel(const float *proj, const float *pos_tab,
                                         float *d_x, size_t rows, size_t seq,
                                         size_t D, size_t levels, size_t ctx,
                                         int mode)
{
    const size_t total = rows * D;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total; idx += (size_t)gridDim.x * blockDim.x) {
        size_t t = idx / D;
        size_t j = idx % D;
        size_t pos = t % seq;
        if (ctx > 0u && pos >= ctx) pos = ctx - 1u;
        float r = (ctx > 0u) ? ((float)pos / (float)ctx) : 0.0f;
        float acc = 0.0f;
        for (size_t k = 0; k < levels; k++) {
            float s;
            if (mode == 2) {
                size_t row = (ctx > 0u && pos >= ctx) ? (ctx - 1u) : pos;
                s = pos_tab[row * levels + k];
            } else {
                s = wubu_t_rt_rho((unsigned int)(k + 1u), r);
            }
            acc += proj[j * levels + k] * s;
        }
        d_x[idx] += acc;
    }
}

__global__ void wubu_t_radial_proj_bwd_kernel(const float *proj, const float *pos_tab,
                                              const float *dx, float *d_proj,
                                              size_t rows, size_t seq, size_t D,
                                              size_t levels, size_t ctx, int mode)
{
    const size_t total = D * levels;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total; idx += (size_t)gridDim.x * blockDim.x) {
        size_t j = idx / levels;
        size_t k = idx % levels;
        double acc = 0.0;
        for (size_t t = 0; t < rows; t++) {
            size_t pos = t % seq;
            if (ctx > 0u && pos >= ctx) pos = ctx - 1u;
            float s;
            if (mode == 2) {
                size_t row = (ctx > 0u && pos >= ctx) ? (ctx - 1u) : pos;
                s = pos_tab[row * levels + k];
            } else {
                float r = (ctx > 0u) ? ((float)pos / (float)ctx) : 0.0f;
                s = wubu_t_rt_rho((unsigned int)(k + 1u), r);
            }
            acc += (double)dx[t * D + j] * (double)s;
        }
        d_proj[idx] += (float)acc;
    }
    (void)proj;
}

__global__ void wubu_t_radial_pos_bwd_kernel(const float *proj, const float *dx,
                                             float *d_pos, size_t rows, size_t seq,
                                             size_t D, size_t levels, size_t ctx)
{
    const size_t total = rows * levels;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total; idx += (size_t)gridDim.x * blockDim.x) {
        size_t t = idx / levels;
        size_t k = idx % levels;
        size_t pos = t % seq;
        size_t row = (ctx > 0u && pos >= ctx) ? (ctx - 1u) : pos;
        double acc = 0.0;
        for (size_t j = 0; j < D; j++)
            acc += (double)dx[t * D + j] * (double)proj[j * levels + k];
        atomicAdd(&d_pos[row * levels + k], (float)acc);
    }
}


/* --- EuclidParam: unconstrained row z -> ball point p --------------------- *
 * p = R * tanh(sqrt(c) |z| / 2) z / |z|, R = 1/sqrt(c).  One block per row.   */
__global__ void wubu_t_ep_map_rows_kernel(const float *z, float *out, size_t rows,
                                          size_t D, double curv)
{
    __shared__ double sred[32];
    const size_t r = blockIdx.x;
    if (r >= rows) return;
    const float *zr = z + r * D;
    float *pr = out + r * D;
    double ss = 0.0;
    for (size_t j = threadIdx.x; j < D; j += blockDim.x) {
        double v = (double)zr[j];
        ss += v * v;
    }
    double n2 = wubu_t_block_sum(ss, sred);
    double rn = sqrt(n2);
    double c = (curv > 0.0 && isfinite(curv)) ? curv : 1.0;
    double R = 1.0 / sqrt(c);
    double scale = 0.5;
    if (isfinite(rn) && rn > 1e-12) {
        double t = tanh(0.5 * sqrt(c) * rn);
        if (t > 1.0 - 1e-12) t = 1.0 - 1e-12;
        scale = (R * t) / rn;
    }
    for (size_t j = threadIdx.x; j < D; j += blockDim.x)
        pr[j] = (float)(scale * (double)zr[j]);
}

/* In-place VJP: grad (dp) <- J(z)^T grad. */
__global__ void wubu_t_ep_vjp_rows_kernel(const float *z, float *grad, size_t rows,
                                          size_t D, double curv)
{
    __shared__ double sred[32];
    const size_t r = blockIdx.x;
    if (r >= rows) return;
    const float *zr = z + r * D;
    float *gr = grad + r * D;
    double ss = 0.0, dot = 0.0;
    for (size_t j = threadIdx.x; j < D; j += blockDim.x) {
        double v = (double)zr[j];
        ss += v * v;
        dot += v * (double)gr[j];
    }
    double n2 = wubu_t_block_sum(ss, sred);
    double dsum = wubu_t_block_sum(dot, sred);
    double c = (curv > 0.0 && isfinite(curv)) ? curv : 1.0;
    double rn = sqrt(n2);
    double a = 0.5, b = 0.0;
    if (isfinite(rn) && rn > 1e-8) {
        double R = 1.0 / sqrt(c);
        double u = 0.5 * sqrt(c) * rn;
        double th = tanh(u);
        a = (R * th) / rn;
        double sech2 = 1.0 - th * th;
        b = R * 0.5 * sqrt(c) * sech2 - a;
    }
    double coef = (isfinite(rn) && rn > 1e-12) ? (b * dsum / n2) : 0.0;
    for (size_t j = threadIdx.x; j < D; j += blockDim.x)
        gr[j] = (float)(a * (double)gr[j] + coef * (double)zr[j]);
}

/* --- RMSNorm forward/backward -------------------------------------------- */
__global__ void wubu_t_rmsnorm_fwd_kernel(const float *x, const float *w, float *y,
                                          float *rrms, size_t D, float eps)
{
    __shared__ double sred[32];
    const size_t t = blockIdx.x;
    const float *xt = x + t * D;
    float *yt = y + t * D;
    double ss = 0.0;
    for (size_t j = threadIdx.x; j < D; j += blockDim.x) {
        double v = (double)xt[j];
        ss += v * v;
    }
    double total = wubu_t_block_sum(ss, sred);
    double mean = total / (double)D + (double)eps;
    if (!(mean > 0.0) || !isfinite(mean)) mean = (double)FLT_MIN;
    float r = (float)(1.0 / sqrt(mean));
    if (!isfinite(r)) r = 0.0f;
    if (threadIdx.x == 0) rrms[t] = r;
    for (size_t j = threadIdx.x; j < D; j += blockDim.x)
        yt[j] = (float)((double)xt[j] * (double)r * (double)w[j]);
}

__global__ void wubu_t_rmsnorm_bwd_kernel(const float *x, const float *w,
                                          const float *rrms, const float *dy,
                                          float *dx, float *dw, size_t D)
{
    __shared__ double sred[32];
    const size_t t = blockIdx.x;
    const float *xt = x + t * D;
    const float *dyt = dy + t * D;
    float *dxt = dx + t * D;
    double r = (double)rrms[t];
    double dot = 0.0;
    for (size_t j = threadIdx.x; j < D; j += blockDim.x)
        dot += (double)dyt[j] * (double)w[j] * (double)xt[j];
    double total = wubu_t_block_sum(dot, sred);
    double scf = (r * r * total) / (double)D;
    for (size_t j = threadIdx.x; j < D; j += blockDim.x) {
        double g = (double)dyt[j];
        double xv = (double)xt[j];
        dxt[j] += (float)(r * (g * (double)w[j] - xv * scf));
        atomicAdd(&dw[j], (float)(g * xv * r));
    }
}

/* --- causal depthwise conv1d (K=4) + SiLU -------------------------------- */
__global__ void wubu_t_conv1d_silu_kernel(const float *xn1, const float *cw,
                                          const float *cb, float *cz, float *xc,
                                          size_t rows, size_t seq, size_t D)
{
    size_t total = rows * D;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total; idx += (size_t)gridDim.x * blockDim.x) {
        size_t t = idx / D;
        size_t tl = t % seq;
        size_t rowbase = t - tl;
        size_t j = idx % D;
        double z = (double)cb[j];
        const float *wj = cw + j * 4u;
        z += (double)wj[0] * (double)xn1[idx];
        if (tl >= 1u) z += (double)wj[1] * (double)xn1[(rowbase + tl - 1u) * D + j];
        if (tl >= 2u) z += (double)wj[2] * (double)xn1[(rowbase + tl - 2u) * D + j];
        if (tl >= 3u) z += (double)wj[3] * (double)xn1[(rowbase + tl - 3u) * D + j];
        float zf = (float)z;
        cz[idx] = zf;
        xc[idx] = (float)((double)xn1[idx] + (double)zf * wubu_t_sigmoid((double)zf));
    }
}

__global__ void wubu_t_conv1d_silu_bwd_kernel(const float *xn1, const float *cw,
                                              const float *cz, const float *dxc,
                                              float *dxn1, float *dcw, float *dcb,
                                              size_t rows, size_t seq, size_t D)
{
    size_t total = rows * D;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total; idx += (size_t)gridDim.x * blockDim.x) {
        size_t t = idx / D;
        size_t tl = t % seq;
        size_t rowbase = t - tl;
        size_t j = idx % D;
        double d = (double)dxc[idx];
        atomicAdd(&dxn1[idx], (float)d);
        double z = (double)cz[idx];
        double sg = wubu_t_sigmoid(z);
        double dzv = d * (sg + z * sg * (1.0 - sg));
        atomicAdd(&dcb[j], (float)dzv);
        const float *wj = cw + j * 4u;
        float *gwj = dcw + j * 4u;
        for (size_t k = 0; k < 4u && k <= tl; k++) {
            size_t tk = rowbase + tl - k;
            atomicAdd(&gwj[k], (float)(dzv * (double)xn1[tk * D + j]));
            atomicAdd(&dxn1[tk * D + j], (float)(dzv * (double)wj[k]));
        }
    }
}

/* --- bias + sigmoid ------------------------------------------------------- */
__global__ void wubu_t_bias_sigmoid_kernel(float *a, const float *b, size_t T, size_t D)
{
    size_t total = T * D;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total; idx += (size_t)gridDim.x * blockDim.x) {
        a[idx] = (float)wubu_t_sigmoid((double)a[idx] + (double)b[idx % D]);
    }
}

/* --- inter-layer Poincare curvature transport --------------------------- */
/* Isometric change of ball y = sqrt(c_from / c_to) * x (the log/rescale/exp
 * decomposition collapses to this exact isometry), with a radial norm guard
 * c_to * ||y||^2 <= max_bn2.  d_tr_pre keeps the pre-transport state for the
 * exact backward pass. */
__global__ void wubu_t_transport_fwd_kernel(const float *x_pre, float *x_out,
                                            size_t rows, size_t D,
                                            double c_from, double c_to,
                                            double max_bn2)
{
    __shared__ double sred[32];
    const size_t r = blockIdx.x;
    if (r >= rows) return;
    const float *xp = x_pre + r * D;
    float *yp = x_out + r * D;
    double n2 = 0.0;
    for (size_t j = (size_t)threadIdx.x; j < D; j += (size_t)blockDim.x) {
        double v = (double)xp[j];
        n2 += v * v;
    }
    n2 = wubu_t_block_sum(n2, sred);
    double k = sqrt(c_from / c_to);
    double lim = (max_bn2 > 0.0) ? max_bn2 : (1.0 - 1e-6);
    double s = 1.0;
    {
        double bn2 = c_from * n2;
        if (bn2 > lim && bn2 > 0.0) s = sqrt(lim / bn2);
    }
    double sc = k * s;
    for (size_t j = (size_t)threadIdx.x; j < D; j += (size_t)blockDim.x)
        yp[j] = (float)(sc * (double)xp[j]);
}

__global__ void wubu_t_transport_bwd_kernel(const float *x_pre, float *dy,
                                            size_t rows, size_t D,
                                            double c_from, double c_to,
                                            double max_bn2,
                                            double *dc_from, double *dc_to)
{
    __shared__ double sred[32];
    const size_t r = blockIdx.x;
    if (r >= rows) return;
    const float *xp = x_pre + r * D;
    float *dp = dy + r * D;
    double n2 = 0.0;
    for (size_t j = (size_t)threadIdx.x; j < D; j += (size_t)blockDim.x) {
        double v = (double)xp[j];
        n2 += v * v;
    }
    n2 = wubu_t_block_sum(n2, sred);
    const double xn = sqrt(n2);
    const double k = sqrt(c_from / c_to);
    double dy_xhat = 0.0;
    for (size_t j = (size_t)threadIdx.x; j < D; j += (size_t)blockDim.x) {
        double xhat = (xn > 0.0) ? (double)xp[j] / xn : 0.0;
        dy_xhat += (double)dp[j] * xhat;
    }
    dy_xhat = wubu_t_block_sum(dy_xhat, sred);
    const double lim = (max_bn2 > 0.0) ? max_bn2 : (1.0 - 1e-6);
    const bool guard = (n2 > 0.0 && c_from * n2 > lim);
    if (guard) {
        double rlim = sqrt(lim / c_to);
        double coeff = (xn > 0.0) ? rlim / xn : 0.0;
        for (size_t j = (size_t)threadIdx.x; j < D; j += (size_t)blockDim.x) {
            double xhat = (xn > 0.0) ? (double)xp[j] / xn : 0.0;
            double d = (double)dp[j];
            dp[j] = (float)(coeff * (d - dy_xhat * xhat));
        }
        if (threadIdx.x == 0)
            atomicAdd(dc_to, -(dy_xhat * rlim) / (2.0 * c_to));
    } else {
        for (size_t j = (size_t)threadIdx.x; j < D; j += (size_t)blockDim.x)
            dp[j] = (float)(k * (double)dp[j]);
        if (threadIdx.x == 0) {
            double dy_y = k * dy_xhat * xn;
            atomicAdd(dc_from, dy_y / (2.0 * c_from));
            atomicAdd(dc_to, -dy_y / (2.0 * c_to));
        }
    }
}

__global__ void wubu_t_transport_alpha_grad_kernel(
        const double *dc_from, const double *dc_to,
        double dcurv_from, double dcurv_to,
        float *grad_from, float *grad_to)
{
    if (threadIdx.x == 0) {
        grad_from[0] += (float)((*dc_from) * dcurv_from);
        grad_to[0]   += (float)((*dc_to) * dcurv_to);
    }
}

/* --- Curvature-aware Poincare RMSNorm (forward/backward) ------------------ */
/* ---- Learned isometric SO(d) per-slot transition (wubu_nest_rot) ----
 * General d: product of Householder reflection pairs, y = H(v_k) S_{2k} ...
 * d == 4: two unit quaternions.  Mirrors src/wubu_nest_rot.c exactly. */
static __device__ void wubu_t_nest_reflect(double *state, const float *v,
                                           size_t D, double *sred)
{
    double n2 = 0.0, dot = 0.0;
    for (size_t i = (size_t)threadIdx.x; i < D; i += (size_t)blockDim.x) {
        double vi = (double)v[i];
        n2 += vi * vi;
        dot += vi * state[i];
    }
    n2 = wubu_t_block_sum(n2, sred);
    dot = wubu_t_block_sum(dot, sred);
    if (n2 > 1e-24) {
        const double s = 2.0 * dot / n2;
        for (size_t i = (size_t)threadIdx.x; i < D; i += (size_t)blockDim.x)
            state[i] -= s * (double)v[i];
    }
    __syncthreads();
}

static __device__ __forceinline__ void wubu_t_quat_mul(const double a[4],
                                                       const double b[4],
                                                       double r[4])
{
    r[0] = a[0]*b[0] - a[1]*b[1] - a[2]*b[2] - a[3]*b[3];
    r[1] = a[0]*b[1] + a[1]*b[0] + a[2]*b[3] - a[3]*b[2];
    r[2] = a[0]*b[2] - a[1]*b[3] + a[2]*b[0] + a[3]*b[1];
    r[3] = a[0]*b[3] + a[1]*b[2] - a[2]*b[1] + a[3]*b[0];
}

static __device__ void wubu_t_nest_quat_rot(const float *raw, const float *x,
                                            double y[4])
{
    double qL[4], qR[4], qRc[4], xv[4], t[4];
    for (int i = 0; i < 4; i++) { qL[i] = (double)raw[i]; qR[i] = (double)raw[4+i]; xv[i] = (double)x[i]; }
    double nL = sqrt(qL[0]*qL[0] + qL[1]*qL[1] + qL[2]*qL[2] + qL[3]*qL[3]);
    double nR = sqrt(qR[0]*qR[0] + qR[1]*qR[1] + qR[2]*qR[2] + qR[3]*qR[3]);
    if (nL < 1e-12) { qL[0]=1; qL[1]=qL[2]=qL[3]=0; } else { for (int i=0;i<4;i++) qL[i]/=nL; }
    if (nR < 1e-12) { qR[0]=1; qR[1]=qR[2]=qR[3]=0; } else { for (int i=0;i<4;i++) qR[i]/=nR; }
    qRc[0]=qR[0]; qRc[1]=-qR[1]; qRc[2]=-qR[2]; qRc[3]=-qR[3];
    wubu_t_quat_mul(qL, xv, t);
    wubu_t_quat_mul(t, qRc, y);
}

__global__ void wubu_t_nest_fwd_kernel(const float *x, float *y, const float *raw,
                                       size_t rows, size_t D, int identity)
{
    extern __shared__ double dsmem[];
    double *state = dsmem;
    double *sred = dsmem + 3 * (D ? D : 1);
    const size_t r = blockIdx.x;
    if (r >= rows) return;
    const float *xp = x + r * D;
    float *yp = y + r * D;
    if (identity || !raw || D == 0) {
        for (size_t i = (size_t)threadIdx.x; i < D; i += (size_t)blockDim.x)
            yp[i] = xp[i];
        return;
    }
    if (D == 4) {
        if (threadIdx.x == 0) {
            double yd[4];
            wubu_t_nest_quat_rot(raw, xp, yd);
            for (int i = 0; i < 4; i++) yp[i] = (float)yd[i];
        }
        return;
    }
    for (size_t i = (size_t)threadIdx.x; i < D; i += (size_t)blockDim.x)
        state[i] = (double)xp[i];
    __syncthreads();
    const size_t pairs = D / 2;
    for (size_t k = 0; k < pairs; k++) {
        const size_t c = 2 * k;
        if (threadIdx.x == 0) state[c] = -state[c];
        __syncthreads();
        wubu_t_nest_reflect(state, raw + k * D, D, sred);
    }
    for (size_t i = (size_t)threadIdx.x; i < D; i += (size_t)blockDim.x)
        yp[i] = (float)state[i];
}

__global__ void wubu_t_nest_bwd_kernel(const float *x, float *dy,
                                       const float *raw, float *grad_raw,
                                       size_t rows, size_t D, int identity)
{
    extern __shared__ double dsmem[];
    double *state = dsmem;
    double *grad = dsmem + D;
    double *tmp = dsmem + 2 * D;
    double *sred = dsmem + 3 * (D ? D : 1);
    const size_t r = blockIdx.x;
    if (r >= rows) return;
    const float *xp = x + r * D;
    float *dp = dy + r * D;
    if (identity || !raw || D == 0) {
        if (D > 0) {
            for (size_t i = (size_t)threadIdx.x; i < D; i += (size_t)blockDim.x)
                dp[i] = dp[i];
        }
        return;
    }
    if (D == 4) {
        if (threadIdx.x == 0) {
            double qL[4], qR[4], qLc[4], qRc[4], xv[4], dyd[4];
            for (int i = 0; i < 4; i++) { qL[i]=(double)raw[i]; qR[i]=(double)raw[4+i]; xv[i]=(double)xp[i]; dyd[i]=(double)dp[i]; }
            double nL = sqrt(qL[0]*qL[0]+qL[1]*qL[1]+qL[2]*qL[2]+qL[3]*qL[3]);
            double nR = sqrt(qR[0]*qR[0]+qR[1]*qR[1]+qR[2]*qR[2]+qR[3]*qR[3]);
            if (nL < 1e-12) { qL[0]=1; qL[1]=qL[2]=qL[3]=0; } else { for (int i=0;i<4;i++) qL[i]/=nL; }
            if (nR < 1e-12) { qR[0]=1; qR[1]=qR[2]=qR[3]=0; } else { for (int i=0;i<4;i++) qR[i]/=nR; }
            qLc[0]=qL[0]; qLc[1]=-qL[1]; qLc[2]=-qL[2]; qLc[3]=-qL[3];
            qRc[0]=qR[0]; qRc[1]=-qR[1]; qRc[2]=-qR[2]; qRc[3]=-qR[3];
            double t[4], dxd[4];
            wubu_t_quat_mul(qLc, dyd, t);
            wubu_t_quat_mul(t, qR, dxd);
            for (int i = 0; i < 4; i++) dp[i] = (float)dxd[i];
            double gL[4] = {0,0,0,0}, gR[4] = {0,0,0,0};
            for (int j = 0; j < 4; j++) {
                double e[4] = {0,0,0,0}, ec[4], term[4], tmp2[4];
                e[j] = 1.0;
                wubu_t_quat_mul(e, xv, tmp2);
                wubu_t_quat_mul(tmp2, qRc, term);
                for (int i = 0; i < 4; i++) gL[j] += dyd[i] * term[i];
                ec[0]=e[0]; ec[1]=-e[1]; ec[2]=-e[2]; ec[3]=-e[3];
                wubu_t_quat_mul(qL, xv, tmp2);
                wubu_t_quat_mul(tmp2, ec, term);
                for (int i = 0; i < 4; i++) gR[j] += dyd[i] * term[i];
            }
            double projL = 0.0, projR = 0.0;
            for (int i = 0; i < 4; i++) { projL += gL[i]*qL[i]; projR += gR[i]*qR[i]; }
            if (nL < 1e-12) nL = 1.0;
            if (nR < 1e-12) nR = 1.0;
            for (int i = 0; i < 4; i++) {
                atomicAdd(&grad_raw[i], (float)((gL[i] - projL*qL[i]) / nL));
                atomicAdd(&grad_raw[4+i], (float)((gR[i] - projR*qR[i]) / nR));
            }
        }
        return;
    }
    /* Replay forward to obtain the final state y. */
    for (size_t i = (size_t)threadIdx.x; i < D; i += (size_t)blockDim.x) {
        state[i] = (double)xp[i];
        grad[i] = (double)dp[i];
    }
    __syncthreads();
    const size_t pairs = D / 2;
    for (size_t k = 0; k < pairs; k++) {
        const size_t c = 2 * k;
        if (threadIdx.x == 0) state[c] = -state[c];
        __syncthreads();
        wubu_t_nest_reflect(state, raw + k * D, D, sred);
    }
    /* Reverse: h_k = H(v_k) x_{k+1}; accumulate grad_v, then apply H to grad. */
    for (size_t kk = pairs; kk > 0; kk--) {
        const size_t k = kk - 1;
        const float *v = raw + k * D;
        for (size_t i = (size_t)threadIdx.x; i < D; i += (size_t)blockDim.x)
            tmp[i] = state[i];
        __syncthreads();
        wubu_t_nest_reflect(tmp, v, D, sred);            /* h = H(state) */
        double n2 = 0.0, vh = 0.0, wv = 0.0;
        for (size_t i = (size_t)threadIdx.x; i < D; i += (size_t)blockDim.x) {
            double vi = (double)v[i];
            n2 += vi * vi;
            vh += vi * tmp[i];
            wv += vi * grad[i];
        }
        n2 = wubu_t_block_sum(n2, sred);
        vh = wubu_t_block_sum(vh, sred);
        wv = wubu_t_block_sum(wv, sred);
        if (n2 > 1e-24) {
            float *gv = grad_raw + k * D;
            const double base = -2.0 / n2;
            const double mix = 2.0 * vh * wv / n2;
            for (size_t i = (size_t)threadIdx.x; i < D; i += (size_t)blockDim.x) {
                double vi = (double)v[i];
                atomicAdd(&gv[i], (float)(base * (wv * tmp[i] + vh * grad[i] - mix * vi)));
            }
        }
        /* grad <- H_v grad, then sign flip S_c */
        wubu_t_nest_reflect(grad, v, D, sred);
        const size_t c = 2 * k;
        if (threadIdx.x == 0) grad[c] = -grad[c];
        /* state <- S_c h */
        for (size_t i = (size_t)threadIdx.x; i < D; i += (size_t)blockDim.x)
            state[i] = tmp[i];
        __syncthreads();
        if (threadIdx.x == 0) state[c] = -state[c];
        __syncthreads();
    }
    for (size_t i = (size_t)threadIdx.x; i < D; i += (size_t)blockDim.x)
        dp[i] = (float)grad[i];
}

/* ---- Per-level low-rank tangent flow field F(v) = v + gain * MLP(v) ----
 * Mirrors src/wubu_tangent_flow.c: z = W_down v + b_down, h = silu(z),
 * y = v + gain * (W_up h + b_up).  W_up/b_up are zero at init (identity). */
__global__ void wubu_t_tangent_flow_fwd_kernel(const float *x, float *y,
                                               const float *raw, size_t rows,
                                               size_t D, size_t R, float gain,
                                               int identity)
{
    extern __shared__ float tf_sh[];
    const size_t r = blockIdx.x;
    if (r >= rows) return;
    const float *xp = x + r * D;
    float *yp = y + r * D;
    if (identity || gain == 0.0f || !raw || R == 0u) {
        for (size_t i = (size_t)threadIdx.x; i < D; i += (size_t)blockDim.x)
            yp[i] = xp[i];
        return;
    }
    const float *w1 = raw;
    const float *b1 = w1 + R * D;
    const float *w2 = b1 + R;
    const float *b2 = w2 + D * R;
    for (size_t a = (size_t)threadIdx.x; a < R; a += (size_t)blockDim.x) {
        const float *row = w1 + a * D;
        double z = wubu_kmath_tf_z(row, xp, (double)b1[a], D);
        tf_sh[a] = (float)wubu_kmath_tf_act(z);
    }
    __syncthreads();
    for (size_t j = (size_t)threadIdx.x; j < D; j += (size_t)blockDim.x) {
        const float *row = w2 + j * R;
        yp[j] = (float)wubu_kmath_tf_y((double)xp[j], row, tf_sh,
                                       (double)b2[j], R, gain);
    }
}

__global__ void wubu_t_tangent_flow_bwd_kernel(const float *x, float *dy,
                                               const float *raw, float *grad_raw,
                                               size_t rows, size_t D, size_t R,
                                               float gain, int identity)
{
    extern __shared__ float tf_sm[];
    const size_t r = blockIdx.x;
    if (r >= rows) return;
    if (identity || gain == 0.0f || !raw || R == 0u) return;
    float *h = tf_sm;
    float *gz = tf_sm + R;
    const float *w1 = raw;
    const float *b1 = w1 + R * D;
    const float *w2 = b1 + R;
    const float *xp = x + r * D;
    float *dp = dy + r * D;
    for (size_t a = (size_t)threadIdx.x; a < R; a += (size_t)blockDim.x) {
        const float *row = w1 + a * D;
        double z = wubu_kmath_tf_z(row, xp, (double)b1[a], D);
        h[a] = (float)wubu_kmath_tf_act(z);
        double dhd = wubu_kmath_tf_dhd(w2, R, a, dp, D);
        gz[a] = (float)wubu_kmath_tf_gz((double)gain,
                                        wubu_kmath_tf_act_grad(z), dhd);
    }
    __syncthreads();
    if (grad_raw) {
        float *gw1 = grad_raw;
        float *gb1 = gw1 + R * D;
        float *gw2 = gb1 + R;
        float *gb2 = gw2 + D * R;
        for (size_t j = (size_t)threadIdx.x; j < D; j += (size_t)blockDim.x) {
            const double dyg = (double)gain * (double)dp[j];
            atomicAdd(&gb2[j], (float)dyg);
            for (size_t a = 0; a < R; a++)
                atomicAdd(&gw2[j * R + a], (float)(dyg * (double)h[a]));
        }
        for (size_t a = (size_t)threadIdx.x; a < R; a += (size_t)blockDim.x) {
            atomicAdd(&gb1[a], gz[a]);
            float *gw = gw1 + a * D;
            for (size_t k = 0; k < D; k++)
                atomicAdd(&gw[k], gz[a] * xp[k]);
        }
    }
    __syncthreads();
    for (size_t k = (size_t)threadIdx.x; k < D; k += (size_t)blockDim.x) {
        dp[k] = (float)wubu_kmath_tf_dv((double)dp[k], w1, gz, R, D, k);
    }
}

/* ---- Learnable level descriptor ld_i / spread sigma_i (WuBu_Nesting 3.2.7-3.2.8) ----
 * Mirrors src/wubu_nest_desc.c.  Parameter layout per level:
 *   [ ldparam (D) | sigma_raw (1) | map_w (D*D) | map_b (D) |
 *     proj_w (D*(D+1)) | proj_b (D) ] */
__global__ void wubu_t_nest_desc_fwd_kernel(const float *raw, const float *ld_rot,
                                            float *ld_in, float *ctx, float *sigma_out,
                                            int D, int ctl)
{
    if (D <= 0) return;
    const int j = (int)threadIdx.x;
    if (ctl) {
        for (int i = j; i < D; i += (int)blockDim.x) { ld_in[i] = 0.0f; ctx[i] = 0.0f; }
        if (j == 0 && sigma_out) *sigma_out = 1.0f;
        return;
    }
    const size_t Ds = (size_t)D;
    const float *W = raw + Ds + 1u;
    const float *b = W + Ds * Ds;
    const float *P = b + Ds;
    const float *pb = P + Ds * (Ds + 1u);
    const double sr = (double)raw[Ds];
    double sigma = (sr > 30.0) ? sr : ((sr < -30.0) ? exp(sr) : log1p(exp(sr)));
    if (sigma < 1e-6) sigma = 1e-6;
    if (j == 0 && sigma_out) *sigma_out = (float)sigma;
    for (int i = j; i < D; i += (int)blockDim.x) {
        const float *row = W + (size_t)i * Ds;
        double acc = (double)b[i];
        for (int k = 0; k < D; k++) acc += (double)row[k] * (double)ld_rot[k];
        ld_in[i] = (float)tanh(acc);
    }
    __syncthreads();
    for (int i = j; i < D; i += (int)blockDim.x) {
        const float *row = P + (size_t)i * (Ds + 1u);
        double acc = (double)pb[i];
        for (int k = 0; k < D; k++) acc += (double)row[k] * (double)ld_in[k];
        acc += (double)row[Ds] * sigma;
        ctx[i] = (float)acc;
    }
}

__global__ void wubu_t_nest_desc_add_kernel(float *x, const float *ctx,
                                            size_t rows, size_t D)
{
    const size_t n = rows * D;
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    x[i] += ctx[i % D];
}

__global__ void wubu_t_nest_desc_dctx_kernel(const float *dx, float *dctx,
                                             size_t rows, size_t D)
{
    for (int j = (int)threadIdx.x; j < D; j += (int)blockDim.x) {
        double acc = 0.0;
        for (size_t t = 0; t < rows; t++) acc += (double)dx[t * D + (size_t)j];
        dctx[j] = (float)acc;
    }
}

__global__ void wubu_t_nest_desc_bwd_kernel(const float *dctx, const float *raw,
                                            const float *ld_in, const float *ld_rot,
                                            const float *sigma_ptr, float *grad_raw,
                                            float *d_ld_rot, int D)
{
    extern __shared__ float dsh[];
    __shared__ double dsig_red[32];
    if (D <= 0) return;
    const size_t Ds = (size_t)D;
    float *d_ld_in = dsh;
    float *dz = dsh + Ds;
    const float *W = raw + Ds + 1u;
    const float *P = raw + Ds + 1u + Ds * Ds + Ds;
    float *g_sig = grad_raw + Ds;
    float *g_W = grad_raw + Ds + 1u;
    float *g_b = g_W + Ds * Ds;
    float *g_P = g_b + Ds;
    float *g_pb = g_P + Ds * (Ds + 1u);
    const double sigma = (sigma_ptr && *sigma_ptr > 0.0f) ? (double)(*sigma_ptr) : 1.0;
    for (int i = (int)threadIdx.x; i < D; i += (int)blockDim.x) d_ld_in[i] = 0.0f;
    __syncthreads();
    double d_sigma = 0.0;
    for (int jj = (int)threadIdx.x; jj < D; jj += (int)blockDim.x) {
        const double dc = (double)dctx[jj];
        const float *row = P + (size_t)jj * (Ds + 1u);
        for (size_t k = 0; k < Ds; k++) {
            g_P[(size_t)jj * (Ds + 1u) + k] += (float)(dc * (double)ld_in[k]);
            atomicAdd(&d_ld_in[k], (float)((double)row[k] * dc));
        }
        g_P[(size_t)jj * (Ds + 1u) + Ds] += (float)(dc * sigma);
        d_sigma += (double)row[Ds] * dc;
        g_pb[jj] += (float)dc;
    }
    __syncthreads();
    for (int i = (int)threadIdx.x; i < D; i += (int)blockDim.x) {
        const double lin = (double)ld_in[i];
        dz[i] = (float)((double)d_ld_in[i] * (1.0 - lin * lin));
    }
    __syncthreads();
    for (int jj = (int)threadIdx.x; jj < D; jj += (int)blockDim.x) {
        const double dzj = (double)dz[jj];
        g_b[jj] += (float)dzj;
        float *wrow = g_W + (size_t)jj * Ds;
        const float *Wrow = W + (size_t)jj * Ds;
        for (size_t k = 0; k < Ds; k++) {
            wrow[k] += (float)(dzj * (double)ld_rot[k]);
            if (d_ld_rot) atomicAdd(&d_ld_rot[k], (float)(dzj * (double)Wrow[k]));
        }
    }
    /* d_sigma is a per-thread partial over the thread's strided jj slice; reduce
     * it across the block before applying softplus' (same semantics as the CPU
     * double accumulator in wubu_nest_desc_backward). */
    const double d_sigma_all = wubu_t_block_sum(d_sigma, dsig_red);
    if (threadIdx.x == 0) {
        const double sr = (double)raw[Ds];
        const double sg = (sr >= 0.0) ? (1.0 / (1.0 + exp(-sr)))
                                      : (exp(sr) / (1.0 + exp(sr)));
        g_sig[0] += (float)(d_sigma_all * sg);
    }
}

/* Convert the per-level accumulated d_sigma into the sigma_raw parameter grad. */
__global__ void wubu_t_nest_desc_sig_grad_kernel(const float *d_sig_acc,
                                                 const float *d_params,
                                                 float *d_grad,
                                                 size_t off_layers,
                                                 size_t layer_stride,
                                                 size_t lo_nest_desc,
                                                 int D, int L, int ctl)
{
    const int i = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (i >= L || ctl) return;
    const double dacc = (double)d_sig_acc[i];
    if (dacc == 0.0) return;
    const size_t base = off_layers + (size_t)i * layer_stride + lo_nest_desc;
    const double sr = (double)d_params[base + (size_t)D];
    const double sg = (sr >= 0.0) ? (1.0 / (1.0 + exp(-sr)))
                                  : (exp(sr) / (1.0 + exp(sr)));
    atomicAdd(&d_grad[base + (size_t)D], (float)(dacc * sg));
}

/* ---- Learnable nest boundary points (Eq. 2 of WuBu_Nesting.md) ----
 * Single-thread-per-row serial helpers mirroring src/wubu_nest_boundary.c.
 * All math is double precision and matches the CPU VJP. */
static __device__ double wubu_t_nb_dot(const double *a, const double *b, int d)
{
    double s = 0.0;
    for (int i = 0; i < d; i++) s += a[i] * b[i];
    return s;
}
static __device__ double wubu_t_nb_norm(const double *a, int d)
{
    return sqrt(wubu_t_nb_dot(a, a, d));
}
static __device__ void wubu_t_nb_exp0(double c, const double *v, double *y, int d)
{
    const double sc = (c > 0.0) ? sqrt(c) : 1.0;
    const double r = wubu_t_nb_norm(v, d);
    if (r < 1e-12) { for (int i = 0; i < d; i++) y[i] = v[i]; return; }
    const double u = sc * r;
    const double f = (u < 1e-6) ? (1.0 - u * u / 3.0) : (tanh(u) / u);
    for (int i = 0; i < d; i++) y[i] = f * v[i];
}
static __device__ void wubu_t_nb_exp0_bwd(double c, const double *v,
                                          const double *dy, double *dv, int d)
{
    const double sc = (c > 0.0) ? sqrt(c) : 1.0;
    const double r = wubu_t_nb_norm(v, d);
    if (r < 1e-8) { for (int i = 0; i < d; i++) dv[i] = dy[i]; return; }
    const double u = sc * r;
    double f, fp;
    if (u < 1e-6) { f = 1.0 - u * u / 3.0; fp = -u / 3.0; }
    else {
        const double th = tanh(u);
        const double sech2 = 1.0 - th * th;
        f = th / u;
        fp = (u * sech2 - th) / (u * u);
    }
    const double proj = wubu_t_nb_dot(dy, v, d);
    const double coef = fp * sc / r * proj;
    for (int i = 0; i < d; i++) dv[i] = f * dy[i] + coef * v[i];
}
static __device__ void wubu_t_nb_log0(double c, const double *y, double *v, int d)
{
    const double sc = (c > 0.0) ? sqrt(c) : 1.0;
    const double r = wubu_t_nb_norm(y, d);
    if (r < 1e-12) { for (int i = 0; i < d; i++) v[i] = y[i]; return; }
    double q = sc * r;
    if (q > 0.999999) q = 0.999999;
    const double g = atanh(q) / q;
    const double fs = g * q / (sc * r);
    for (int i = 0; i < d; i++) v[i] = fs * y[i];
}
static __device__ void wubu_t_nb_log0_bwd(double c, const double *y,
                                          const double *dv, double *dy, int d)
{
    const double sc = (c > 0.0) ? sqrt(c) : 1.0;
    const double r = wubu_t_nb_norm(y, d);
    if (r < 1e-12) { for (int i = 0; i < d; i++) dy[i] = dv[i]; return; }
    const double raw_q = sc * r;
    const double ydot = wubu_t_nb_dot(dv, y, d);
    if (raw_q > 0.999999) {
        const double fs = atanh(0.999999) / (sc * r);
        const double rad = fs * ydot / (r * r);
        for (int i = 0; i < d; i++) dy[i] = fs * dv[i] - rad * y[i];
        return;
    }
    const double q = raw_q;
    const double g = atanh(q) / q;
    const double gp = (q / (1.0 - q * q) - atanh(q)) / (q * q);
    const double coef = gp * sc / r * ydot;
    for (int i = 0; i < d; i++) dy[i] = g * dv[i] + coef * y[i];
}
static __device__ void wubu_t_nb_rot_fwd(int d, const float *raw,
                                         const double *x, double *y, int identity)
{
    if (d == 4) {
        if (identity || !raw) { for (int i = 0; i < 4; i++) y[i] = x[i]; return; }
        double qL[4], qR[4];
        for (int i = 0; i < 4; i++) { qL[i] = (double)raw[i]; qR[i] = (double)raw[4 + i]; }
        double nL = sqrt(qL[0]*qL[0]+qL[1]*qL[1]+qL[2]*qL[2]+qL[3]*qL[3]);
        double nR = sqrt(qR[0]*qR[0]+qR[1]*qR[1]+qR[2]*qR[2]+qR[3]*qR[3]);
        if (nL < 1e-12) { qL[0]=1; qL[1]=qL[2]=qL[3]=0; } else for (int i=0;i<4;i++) qL[i]/=nL;
        if (nR < 1e-12) { qR[0]=1; qR[1]=qR[2]=qR[3]=0; } else for (int i=0;i<4;i++) qR[i]/=nR;
        double qRc[4] = {qR[0], -qR[1], -qR[2], -qR[3]};
        double t[4];
        wubu_t_quat_mul(qL, x, t);
        wubu_t_quat_mul(t, qRc, y);
        return;
    }
    for (int i = 0; i < d; i++) y[i] = x[i];
    if (identity || !raw) return;
    const int pairs = d / 2;
    for (int k = 0; k < pairs; k++) {
        y[2 * k] = -y[2 * k];
        const float *v = raw + (size_t)k * (size_t)d;
        double n2 = 0.0, dot = 0.0;
        for (int i = 0; i < d; i++) { double vi = (double)v[i]; n2 += vi * vi; dot += vi * y[i]; }
        if (n2 < 1e-24) continue;
        const double s = 2.0 * dot / n2;
        for (int i = 0; i < d; i++) y[i] -= s * (double)v[i];
    }
}
/* dx = R^T dy and grad += dL/draw. */
static __device__ void wubu_t_nb_rot_bwd(int d, const float *raw,
                                         const double *x, const double *dy,
                                         double *dx, float *grad, int identity)
{
    if (identity || !raw) { for (int i = 0; i < d; i++) dx[i] = dy[i]; return; }
    if (d == 4) {
        double qL[4], qR[4];
        for (int i = 0; i < 4; i++) { qL[i] = (double)raw[i]; qR[i] = (double)raw[4 + i]; }
        double nL = sqrt(qL[0]*qL[0]+qL[1]*qL[1]+qL[2]*qL[2]+qL[3]*qL[3]);
        double nR = sqrt(qR[0]*qR[0]+qR[1]*qR[1]+qR[2]*qR[2]+qR[3]*qR[3]);
        if (nL < 1e-12) { qL[0]=1; qL[1]=qL[2]=qL[3]=0; } else for (int i=0;i<4;i++) qL[i]/=nL;
        if (nR < 1e-12) { qR[0]=1; qR[1]=qR[2]=qR[3]=0; } else for (int i=0;i<4;i++) qR[i]/=nR;
        double qLc[4] = {qL[0], -qL[1], -qL[2], -qL[3]};
        double qRc[4] = {qR[0], -qR[1], -qR[2], -qR[3]};
        double t[4], dyd[4];
        for (int i = 0; i < 4; i++) dyd[i] = dy[i];
        wubu_t_quat_mul(qLc, dyd, t);
        wubu_t_quat_mul(t, qR, dx);
        /* grad params (atomic into the shared per-layer grad) */
        double gL[4] = {0,0,0,0}, gR[4] = {0,0,0,0};
        for (int j = 0; j < 4; j++) {
            double e[4] = {0,0,0,0}, tmp2[4], term[4], ec[4];
            e[j] = 1.0;
            wubu_t_quat_mul(e, x, tmp2);
            wubu_t_quat_mul(tmp2, qRc, term);
            for (int i = 0; i < 4; i++) gL[j] += dyd[i] * term[i];
            ec[0]=e[0]; ec[1]=-e[1]; ec[2]=-e[2]; ec[3]=-e[3];
            wubu_t_quat_mul(qL, x, tmp2);
            wubu_t_quat_mul(tmp2, ec, term);
            for (int i = 0; i < 4; i++) gR[j] += dyd[i] * term[i];
        }
        double projL = 0.0, projR = 0.0;
        for (int i = 0; i < 4; i++) { projL += gL[i]*qL[i]; projR += gR[i]*qR[i]; }
        if (nL < 1e-12) { projL = 0.0; nL = 1.0; }
        if (nR < 1e-12) { projR = 0.0; nR = 1.0; }
        for (int i = 0; i < 4; i++) {
            atomicAdd(&grad[i], (float)((gL[i] - projL*qL[i]) / nL));
            atomicAdd(&grad[4 + i], (float)((gR[i] - projR*qR[i]) / nR));
        }
        return;
    }
    const int pairs = d / 2;
    double state[512], w[512], u[512], tmp[512];
    for (int i = 0; i < d; i++) { state[i] = x[i]; w[i] = dy[i]; }
    /* Forward pass to final state. */
    for (int k = 0; k < pairs; k++) {
        state[2 * k] = -state[2 * k];
        const float *v = raw + (size_t)k * (size_t)d;
        double n2 = 0.0, dot = 0.0;
        for (int i = 0; i < d; i++) { double vi = (double)v[i]; n2 += vi * vi; dot += vi * state[i]; }
        if (n2 < 1e-24) continue;
        const double s = 2.0 * dot / n2;
        for (int i = 0; i < d; i++) state[i] -= s * (double)v[i];
    }
    /* Reverse walk without storing forward states: u = H_k state_{k+1}. */
    for (int k = pairs - 1; k >= 0; k--) {
        const float *v = raw + (size_t)k * (size_t)d;
        for (int i = 0; i < d; i++) tmp[i] = state[i];
        double n2 = 0.0, dot = 0.0;
        for (int i = 0; i < d; i++) { double vi = (double)v[i]; n2 += vi * vi; dot += vi * tmp[i]; }
        if (n2 > 1e-24) {
            const double s = 2.0 * dot / n2;
            for (int i = 0; i < d; i++) u[i] = tmp[i] - s * (double)v[i];
        } else {
            for (int i = 0; i < d; i++) u[i] = tmp[i];
        }
        /* u is the pre-reflection state h_k (= state after sign flip). */
        double vh = 0.0, wv = 0.0;
        for (int i = 0; i < d; i++) { double vi = (double)v[i]; vh += vi * u[i]; wv += vi * w[i]; }
        if (n2 > 1e-24) {
            const double base = -2.0 / n2;
            const double mix = 2.0 * vh * wv / n2;
            for (int i = 0; i < d; i++) {
                double vi = (double)v[i];
                atomicAdd(&grad[(size_t)k * (size_t)d + (size_t)i],
                          (float)(base * (wv * u[i] + vh * w[i] - mix * vi)));
            }
            /* w <- H_k w */
            double dotw = 0.0;
            for (int i = 0; i < d; i++) dotw += (double)v[i] * w[i];
            const double s2 = 2.0 * dotw / n2;
            for (int i = 0; i < d; i++) w[i] -= s2 * (double)v[i];
        }
        /* state_k = S_k u (undo the sign flip) */
        for (int i = 0; i < d; i++) state[i] = u[i];
        state[2 * k] = -state[2 * k];
    }
    for (int i = 0; i < d; i++) dx[i] = w[i];
}

__global__ void wubu_t_nest_boundary_fwd_kernel(
        const float *x_main, float *x_out,
        const float *raw, const float *rot_raw, int rot_identity,
        double c_from, double c_to, int transport_on,
        int k_use, int k_total, size_t rows, size_t D)
{
    if (threadIdx.x != 0) return;
    extern __shared__ double dsmem[];
    const size_t r = blockIdx.x;
    if (r >= rows || D == 0 || D > 512) return;
    const int d = (int)D;
    const size_t stride = (size_t)d + 1u;
    double *tm    = dsmem + 0u * stride;
    double *mean  = dsmem + 1u * stride;
    double *maxv  = dsmem + 2u * stride;
    double *agg   = dsmem + 3u * stride;
    double *cur1  = dsmem + 4u * stride;
    double *cur2  = dsmem + 5u * stride;
    double *cur3  = dsmem + 6u * stride;
    double *cur4  = dsmem + 7u * stride;
    int argmax[512];

    const float *xp = x_main + r * D;
    float *yp = x_out + r * D;
    if (k_use <= 0 || !raw) {
        for (int i = 0; i < d; i++) yp[i] = xp[i];
        return;
    }
    if (k_total < k_use) k_total = k_use;
    for (int i = 0; i < d; i++) cur1[i] = (double)xp[i];
    wubu_t_nb_log0(c_to, cur1, tm, d);
    const double tscale = (transport_on && c_to > 0.0 && c_from > 0.0)
                              ? sqrt(c_from / c_to) : 1.0;
    const double c_ball = (transport_on && c_to > 0.0) ? c_to : c_from;
    for (int i = 0; i < d; i++) { mean[i] = 0.0; maxv[i] = -1e300; argmax[i] = 0; }
    for (int b = 0; b < k_use; b++) {
        const float *vb = raw + (size_t)b * (size_t)d;
        for (int i = 0; i < d; i++) cur1[i] = (double)vb[i] * tscale;
        wubu_t_nb_exp0(c_ball, cur1, cur2, d);
        wubu_t_nb_rot_fwd(d, rot_raw, cur2, cur3, rot_identity);
        wubu_t_nb_log0(c_to, cur3, cur4, d);
        for (int i = 0; i < d; i++) {
            const double db = tm[i] - cur4[i];
            mean[i] += db;
            if (db > maxv[i]) { maxv[i] = db; argmax[i] = b; }
        }
    }
    for (int i = 0; i < d; i++) mean[i] /= (double)k_use;
    const float *gate = raw + (size_t)k_total * (size_t)d;
    const double g0 = (double)gate[0], g1 = (double)gate[1];
    const double m = (g0 > g1) ? g0 : g1;
    const double e0 = exp(g0 - m), e1 = exp(g1 - m);
    const double a0 = e0 / (e0 + e1);
    const double scale = (double)gate[2];
    for (int i = 0; i < d; i++)
        agg[i] = a0 * mean[i] + (1.0 - a0) * maxv[i];
    for (int i = 0; i < d; i++)
        yp[i] = (float)((double)xp[i] + scale * agg[i]);
}

__global__ void wubu_t_nest_boundary_bwd_kernel(
        const float *x_main, const float *dout, float *dx_out,
        const float *raw, const float *rot_raw, int rot_identity,
        float *grad_raw, float *grad_rot,
        double c_from, double c_to, int transport_on,
        int k_use, int k_total, size_t rows, size_t D)
{
    if (threadIdx.x != 0) return;
    extern __shared__ double dsmem[];
    const size_t r = blockIdx.x;
    if (r >= rows || D == 0 || D > 512) return;
    const int d = (int)D;
    const float *xp = x_main + r * D;
    const float *dop = dout + r * D;
    float *dxp = dx_out + r * D;
    if (k_use <= 0 || !raw) {
        for (int i = 0; i < d; i++) dxp[i] = dop[i];
        return;
    }
    if (k_total < k_use) k_total = k_use;
    const size_t stride = (size_t)d + 1u;
    double *tm    = dsmem + 0u * stride;
    double *mean  = dsmem + 1u * stride;
    double *maxv  = dsmem + 2u * stride;
    double *agg   = dsmem + 3u * stride;
    double *cur1  = dsmem + 4u * stride;
    double *cur2  = dsmem + 5u * stride;
    double *cur3  = dsmem + 6u * stride;
    double *cur4  = dsmem + 7u * stride;
    double *dtm   = dsmem + 8u * stride;
    double *dtb   = dsmem + 9u * stride;
    double *dmean = dsmem + 10u * stride;
    double *dmax  = dsmem + 11u * stride;
    double *dagg  = dsmem + 12u * stride;
    double *doutd = dsmem + 13u * stride;
    double *dyb   = dsmem + 14u * stride;
    double *tmpd  = dsmem + 15u * stride;
    int argmax[512];
    double argmax_d[512];

    for (int i = 0; i < d; i++) cur1[i] = (double)xp[i];
    wubu_t_nb_log0(c_to, cur1, tm, d);
    const double tscale = (transport_on && c_to > 0.0 && c_from > 0.0)
                              ? sqrt(c_from / c_to) : 1.0;
    const double c_ball = (transport_on && c_to > 0.0) ? c_to : c_from;
    for (int i = 0; i < d; i++) { mean[i] = 0.0; maxv[i] = -1e300; argmax[i] = 0; }
    for (int b = 0; b < k_use; b++) {
        const float *vb = raw + (size_t)b * (size_t)d;
        for (int i = 0; i < d; i++) cur1[i] = (double)vb[i] * tscale;
        wubu_t_nb_exp0(c_ball, cur1, cur2, d);
        wubu_t_nb_rot_fwd(d, rot_raw, cur2, cur3, rot_identity);
        wubu_t_nb_log0(c_to, cur3, cur4, d);
        for (int i = 0; i < d; i++) {
            const double db = tm[i] - cur4[i];
            mean[i] += db;
            if (db > maxv[i]) { maxv[i] = db; argmax[i] = b; }
        }
    }
    for (int i = 0; i < d; i++) mean[i] /= (double)k_use;
    const float *gate = raw + (size_t)k_total * (size_t)d;
    const size_t goff = (size_t)k_total * (size_t)d;
    const double g0 = (double)gate[0], g1 = (double)gate[1];
    const double m = (g0 > g1) ? g0 : g1;
    const double e0 = exp(g0 - m), e1 = exp(g1 - m);
    const double a0 = e0 / (e0 + e1);
    const double scale = (double)gate[2];
    for (int i = 0; i < d; i++) {
        agg[i] = a0 * mean[i] + (1.0 - a0) * maxv[i];
        doutd[i] = (double)dop[i];
    }
    /* gate scale grad */
    double g2 = 0.0;
    for (int i = 0; i < d; i++) g2 += doutd[i] * agg[i];
    atomicAdd(&grad_raw[goff + 2], (float)g2);
    for (int i = 0; i < d; i++) dagg[i] = scale * doutd[i];
    double da0 = 0.0;
    for (int i = 0; i < d; i++) da0 += dagg[i] * (mean[i] - maxv[i]);
    {
        const double a1 = 1.0 - a0;
        const double dg0 = a0 * a1 * da0;
        atomicAdd(&grad_raw[goff + 0], (float)dg0);
        atomicAdd(&grad_raw[goff + 1], (float)(-dg0));
    }
    for (int i = 0; i < d; i++) {
        dmean[i] = a0 * dagg[i];
        dmax[i] = (1.0 - a0) * dagg[i];
        dtm[i] = 0.0;
    }
    for (int b = 0; b < k_use; b++) {
        for (int i = 0; i < d; i++) {
            const double ddb = dmean[i] / (double)k_use +
                               ((argmax[i] == b) ? dmax[i] : 0.0);
            dtm[i] += ddb;
        }
    }
    wubu_t_nb_log0_bwd(c_to, cur1, dtm, tmpd, d);   /* cur1 = x_main (double) */
    for (int i = 0; i < d; i++) dxp[i] = (float)(doutd[i] + tmpd[i]);
    for (int b = 0; b < k_use; b++) {
        const float *vb = raw + (size_t)b * (size_t)d;
        /* recompute rb and bb for this boundary */
        for (int i = 0; i < d; i++) cur1[i] = (double)vb[i] * tscale;
        wubu_t_nb_exp0(c_ball, cur1, cur2, d);       /* bb */
        wubu_t_nb_rot_fwd(d, rot_raw, cur2, cur3, rot_identity); /* rb */
        for (int i = 0; i < d; i++) {
            dtb[i] = -(dmean[i] / (double)k_use +
                       ((argmax[i] == b) ? dmax[i] : 0.0));
        }
        wubu_t_nb_log0_bwd(c_to, cur3, dtb, dyb, d);  /* d(rb) */
        if (rot_raw && !rot_identity) {
            wubu_t_nb_rot_bwd(d, rot_raw, cur2, dyb, dyb, grad_rot, 0);
        }
        /* dyb now d(bb); exp0 bwd */
        if (transport_on && c_to > 0.0 && c_from > 0.0) {
            for (int i = 0; i < d; i++) tmpd[i] = (double)vb[i] * tscale;
            wubu_t_nb_exp0_bwd(c_ball, tmpd, dyb, dyb, d);
            for (int i = 0; i < d; i++)
                atomicAdd(&grad_raw[(size_t)b * (size_t)d + (size_t)i],
                          (float)(dyb[i] * tscale));
        } else {
            for (int i = 0; i < d; i++) tmpd[i] = (double)vb[i];
            wubu_t_nb_exp0_bwd(c_ball, tmpd, dyb, dyb, d);
            for (int i = 0; i < d; i++)
                atomicAdd(&grad_raw[(size_t)b * (size_t)d + (size_t)i],
                          (float)dyb[i]);
        }
    }
    (void)argmax_d;
}


__global__ void wubu_t_hyp_rmsnorm_fwd_kernel(const float *x, const float *w, float *y,
                                              float *rrms, size_t D, float eps,
                                              float c, float qmax)
{
    __shared__ double sred[32];
    const size_t t = blockIdx.x;
    const float *xt = x + t * D;
    float *yt = y + t * D;
    double ss = 0.0;
    for (size_t j = threadIdx.x; j < D; j += blockDim.x) {
        double v = (double)xt[j];
        ss += v * v;
    }
    double u2 = wubu_t_block_sum(ss, sred);
    double m2 = u2 / (double)D;
    double q = ((qmax > 0.0f) && (qmax < 1.0f)) ? (double)qmax : 0.5;
    double rq = (double)c * m2 / q;
    if (rq > 40.0) rq = 40.0;
    if (rq < 0.0) rq = 0.0;
    double g = 1.0 / (1.0 - q * tanh(rq));
    double a = g * g * m2 + (double)eps;
    if (!(a > 0.0) || !isfinite(a)) a = (double)FLT_MIN;
    double inv = 1.0 / sqrt(a);
    if (threadIdx.x == 0) rrms[t] = (float)(g * inv);
    for (size_t j = threadIdx.x; j < D; j += blockDim.x)
        yt[j] = (float)((double)xt[j] * g * inv * (double)w[j]);
}

__global__ void wubu_t_hyp_rmsnorm_bwd_kernel(const float *x, const float *w,
                                              const float *rrms, const float *dy,
                                              float *dx, float *dw, size_t D, float eps,
                                              float c, float qmax,
                                              float *grad_alpha, double dcurv_dalpha)
{
    __shared__ double sred[32];
    const size_t t = blockIdx.x;
    const float *xt = x + t * D;
    const float *dyt = dy + t * D;
    float *dxt = dx + t * D;
    (void)rrms;
    double ss = 0.0;
    for (size_t j = threadIdx.x; j < D; j += blockDim.x) {
        double v = (double)xt[j];
        ss += v * v;
    }
    double u2 = wubu_t_block_sum(ss, sred);
    double m2 = u2 / (double)D;
    double q = ((qmax > 0.0f) && (qmax < 1.0f)) ? (double)qmax : 0.5;
    double rq = (double)c * m2 / q;
    if (rq > 40.0) rq = 40.0;
    if (rq < 0.0) rq = 0.0;
    double th = tanh(rq);
    double g = 1.0 / (1.0 - q * th);
    double inv = 1.0 / sqrt(g * g * m2 + (double)eps);
    double dth = 1.0 - th * th;
    double dot = 0.0;
    for (size_t j = threadIdx.x; j < D; j += blockDim.x)
        dot += (double)dyt[j] * (double)w[j] * (double)xt[j];
    double sum_e = wubu_t_block_sum(dot, sred);
    double dg_per_x = g * g * dth * 2.0 * (double)c / (double)D;
    double inv3 = inv * inv * inv;
    double g2inv3 = g * g * inv3;
    double g3inv3_invD = g * g2inv3 / (double)D;
    if (grad_alpha && threadIdx.x == 0) {
        double dg_dc = g * g * m2 * dth;
        double dinv_dc = -g * inv3 * m2 * dg_dc;
        double dc_row = sum_e * (inv * dg_dc + g * dinv_dc);
        atomicAdd(grad_alpha, (float)(dc_row * dcurv_dalpha));
    }
    for (size_t j = threadIdx.x; j < D; j += blockDim.x) {
        double xv = (double)xt[j];
        double dgj = dg_per_x * xv;
        double term = inv * dgj - g2inv3 * m2 * dgj - g3inv3_invD * xv;
        dxt[j] += (float)(inv * g * (double)w[j] * (double)dyt[j] + sum_e * term);
        atomicAdd(&dw[j], (float)((double)dyt[j] * g * xv * inv));
    }
}

/* --- Curvature-aware Riemannian RoPE per head (forward + full VJP) -------- */
__global__ void wubu_t_hyp_rope_fwd_kernel(float *u, size_t rows, size_t H, size_t DH,
                                           float rope_base, float ctx_scale,
                                           float yarn_scale, uint32_t yarn_orig_ctx,
                                           uint32_t fallback_ctx, uint32_t max_ctx,
                                           int inverse, size_t seq, float c, float qmax)
{
    const size_t rh = blockIdx.x;
    if (rh >= rows * H) return;
    const size_t row = rh / H, h = rh % H;
    const size_t tl = row % seq;
    const size_t base = row * H * DH + h * DH;
    __shared__ double sred[32];
    double ss = 0.0;
    for (size_t j = threadIdx.x; j < DH; j += blockDim.x) {
        double v = (double)u[base + j];
        ss += v * v;
    }
    double hn2 = wubu_t_block_sum(ss, sred);
    double q = ((qmax > 0.0f) && (qmax < 1.0f)) ? (double)qmax : 0.5;
    double rq = (double)c * hn2 / (double)DH / q;
    if (rq > 40.0) rq = 40.0;
    if (rq < 0.0) rq = 0.0;
    double g = 1.0 / (1.0 - q * tanh(rq));
    const size_t half = DH / 2u;
    for (size_t j = threadIdx.x; j < half; j += blockDim.x) {
        double amp = 1.0;
        double freq = wubu_kmath_hyp_rope_eff_freq((double)rope_base, (double)ctx_scale,
                                                   (double)yarn_scale, (double)yarn_orig_ctx,
                                                   (double)fallback_ctx, (double)max_ctx,
                                                   (double)DH, (double)j, &amp);
        double theta = (double)tl * freq * g;
        double cs = cos(theta) * amp, sn = sin(theta) * amp;
        if (inverse) sn = -sn;
        const size_t p = base + 2u * j;
        double x0 = (double)u[p], x1 = (double)u[p + 1u];
        u[p]      = (float)(x0 * cs - x1 * sn);
        u[p + 1u] = (float)(x0 * sn + x1 * cs);
    }
}

__global__ void wubu_t_hyp_rope_bwd_kernel(const float *u, float *du, size_t rows,
                                           size_t H, size_t DH, float rope_base,
                                           float ctx_scale, float yarn_scale,
                                           uint32_t yarn_orig_ctx, uint32_t fallback_ctx,
                                           uint32_t max_ctx, size_t seq, float c, float qmax,
                                           float *grad_alpha, double dcurv_dalpha)
{
    const size_t rh = blockIdx.x;
    if (rh >= rows * H) return;
    const size_t row = rh / H, h = rh % H;
    const size_t tl = row % seq;
    const size_t base = row * H * DH + h * DH;
    __shared__ double sred[32];
    double ss = 0.0;
    for (size_t j = threadIdx.x; j < DH; j += blockDim.x) {
        double v = (double)u[base + j];
        ss += v * v;
    }
    double hn2 = wubu_t_block_sum(ss, sred);
    double q = ((qmax > 0.0f) && (qmax < 1.0f)) ? (double)qmax : 0.5;
    double rq = (double)c * hn2 / (double)DH / q;
    if (rq > 40.0) rq = 40.0;
    if (rq < 0.0) rq = 0.0;
    double th = tanh(rq);
    double g = 1.0 / (1.0 - q * th);
    double dth = 1.0 - th * th;
    const size_t half = DH / 2u;
    double cross = 0.0;
    for (size_t j = threadIdx.x; j < half; j += blockDim.x) {
        double amp = 1.0;
        double freq = wubu_kmath_hyp_rope_eff_freq((double)rope_base, (double)ctx_scale,
                                                   (double)yarn_scale, (double)yarn_orig_ctx,
                                                   (double)fallback_ctx, (double)max_ctx,
                                                   (double)DH, (double)j, &amp);
        double theta = (double)tl * freq * g;
        double cs = cos(theta) * amp, sn = sin(theta) * amp;
        const size_t p = base + 2u * j;
        double y0 = (double)u[p], y1 = (double)u[p + 1u];
        double dy0 = (double)du[p], dy1 = (double)du[p + 1u];
        cross += (-y1 * dy0 + y0 * dy1) * (double)tl * freq;
    }
    double cross_sum = wubu_t_block_sum(cross, sred);
    double coeff = cross_sum * (g * g * dth) * 2.0 * (double)c / (double)DH;
    for (size_t j = threadIdx.x; j < half; j += blockDim.x) {
        double amp = 1.0;
        double freq = wubu_kmath_hyp_rope_eff_freq((double)rope_base, (double)ctx_scale,
                                                   (double)yarn_scale, (double)yarn_orig_ctx,
                                                   (double)fallback_ctx, (double)max_ctx,
                                                   (double)DH, (double)j, &amp);
        double theta = (double)tl * freq * g;
        double cs = cos(theta) * amp, sn = sin(theta) * amp;
        const size_t p = base + 2u * j;
        double y0 = (double)u[p], y1 = (double)u[p + 1u];
        double dy0 = (double)du[p], dy1 = (double)du[p + 1u];
        double x0 = y0 * cs + y1 * sn;
        double x1 = -y0 * sn + y1 * cs;
        du[p]      = (float)(dy0 * cs + dy1 * sn + coeff * x0);
        du[p + 1u] = (float)(-dy0 * sn + dy1 * cs + coeff * x1);
    }
    if (grad_alpha && threadIdx.x == 0) {
        double dc_row = cross_sum * (g * g * dth) * hn2 / (double)DH;
        atomicAdd(grad_alpha, (float)(dc_row * dcurv_dalpha));
    }
}

/* --- RoPE (forward and inverse) ------------------------------------------ */
__global__ void wubu_t_rope_kernel(float *u, size_t T, size_t H, size_t DH,
                                   float rope_base, float ctx_scale, int inverse,
                                   size_t seq)
{
    size_t half = DH / 2u;
    if (half == 0u) return;
    size_t total = T * H * half;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total; idx += (size_t)gridDim.x * blockDim.x) {
        size_t j = idx % half;
        size_t h = (idx / half) % H;
        size_t t = idx / (H * half);
        size_t tl = t % seq;
        double scale = (ctx_scale > 0.0f) ? (double)ctx_scale : 1.0;
        double base_freq = pow((double)rope_base, -2.0 * (double)j / (double)DH);
        double freq = base_freq / scale;
        double theta = (double)tl * freq;
        double cs = cos(theta), sn = sin(theta);
        if (inverse) sn = -sn;
        size_t pos = t * H * DH + h * DH + 2u * j;
        double x0 = (double)u[pos];
        double x1 = (double)u[pos + 1u];
        u[pos] = (float)(x0 * cs - x1 * sn);
        u[pos + 1u] = (float)(x0 * sn + x1 * cs);
    }
}

/* --- Poincare ball recurrence forward ------------------------------------ */
__global__ void wubu_t_ball_fwd_kernel(const float *a, const float *u,
                                       float *h, float *y, double *d_loss,
                                       double *d_bn2, double *d_ch_out,
                                       size_t T, size_t H, size_t DH,
                                       float c, int euc_heads, float euc_curv, float ball_limit,
                                       float tangent_beta, double w_conf,
                                       size_t B, const float *sigma_ptr)
{
    /* One warp per (window, head), one lane per head element (DH <= 32). */
    const size_t hd = blockIdx.x;
    if (hd >= B * H) return;
    const size_t hh = hd % H;
    const size_t rowbase = (hd / H) * T * (H * DH);
    const size_t base = hh * DH + rowbase;
    const size_t D = H * DH;
    const float inv_dh = 1.0f / (float)DH;
    const bool is_euc = (euc_heads > 0 && (int)hh < euc_heads);
    const float c_h = is_euc ? euc_curv : c;
    const float sqrt_c = sqrtf(c_h);
    const float tangent_beta_eff = tangent_beta *
        ((sigma_ptr && *sigma_ptr > 0.0f) ? *sigma_ptr : 1.0f);
    if (DH > 32u) {
        if (threadIdx.x != 0) return;
        float prev[WUBU_TRAIN_MAX_DH];
        for (size_t j = 0; j < DH; j++) prev[j] = 0.0f;
        double conf = 0.0;
        double max_bn2 = 0.0;
        for (size_t t = 0; t < T; t++) {
            const float *at = a + t * D + base;
            const float *ut = u + t * D + base;
            float *ht = h + t * D + base;
            float *yt = y + t * D + base;
            float r_sum = 0.0f, u_n2 = 0.0f, pn2 = 0.0f;
            for (size_t j = 0; j < DH; j++) {
                float aj = at[j];
                float uj = ut[j];
                r_sum += aj;
                u_n2 += uj * uj;
                pn2 += prev[j] * prev[j];
            }
            const float r = r_sum * inv_dh;
            const bool uses_prev = (t > 0u && pn2 > 0.0f);
            float lam = 0.0f;
            if (uses_prev) {
                float s = sqrt_c * sqrtf(pn2);
                if (s > 1.0f - 1e-7f) s = 1.0f - 1e-7f;
                lam = (s >= 1e-6f) ? (tanhf(r * atanhf(s)) / s)
                                   : (r + (r * (1.0f - r * r) / 3.0f) * (s * s));
            }
            const float inv_us = 1.0f / sqrtf(1.0f + c_h * tangent_beta_eff * u_n2);
            const float one_m_r = 1.0f - r;
            float p_vec[WUBU_TRAIN_MAX_DH];
            float q_vec[WUBU_TRAIN_MAX_DH];
            float w_n2 = 0.0f;
            for (size_t j = 0; j < DH; j++) {
                p_vec[j] = uses_prev ? lam * prev[j] : 0.0f;
                float wj = one_m_r * (ut[j] * inv_us);
                q_vec[j] = wj;
                w_n2 += wj * wj;
            }
            if (w_n2 >= 1e-24f) {
                float sn = sqrt_c * sqrtf(w_n2);
                float factor = tanhf(sn) / sn;
                for (size_t j = 0; j < DH; j++) q_vec[j] *= factor;
            }
            float uu = 0.0f, vv = 0.0f, uv = 0.0f;
            for (size_t j = 0; j < DH; j++) {
                uu += p_vec[j] * p_vec[j];
                vv += q_vec[j] * q_vec[j];
                uv += p_vec[j] * q_vec[j];
            }
            float A = 1.0f + 2.0f * c_h * uv + c_h * vv;
            float B = 1.0f - c_h * uu;
            float Dm = 1.0f + 2.0f * c_h * uv + c_h * c_h * uu * vv;
            if (fabsf(Dm) < 1e-15f) Dm = 1e-15f;
            float invD = 1.0f / Dm;
            float Ad = A * invD;
            float Bd = B * invD;
            float h_local[WUBU_TRAIN_MAX_DH];
            float hn2 = 0.0f;
            for (size_t j = 0; j < DH; j++) {
                h_local[j] = Ad * p_vec[j] + Bd * q_vec[j];
                hn2 += h_local[j] * h_local[j];
            }
            if (c_h > 0.0f && c_h * hn2 > ball_limit) {
                float scale = sqrtf(ball_limit / (c_h * hn2));
                for (size_t j = 0; j < DH; j++) h_local[j] *= scale;
                hn2 *= scale * scale;
            }
            double bn2 = (double)c_h * (double)hn2;
            if (bn2 > max_bn2) max_bn2 = bn2;
            if (w_conf > 0.0) {
                double denom = (1.0 - bn2 > 1e-6) ? (1.0 - bn2) : 1e-6;
                conf -= w_conf * log(denom);
            }
            float f = 1.0f + c_h * hn2;
            for (size_t j = 0; j < DH; j++) {
                ht[j] = h_local[j];
                yt[j] = f * h_local[j];
                prev[j] = h_local[j];
            }
        }
        if (w_conf > 0.0 && conf != 0.0) atomicAdd(d_loss, conf);
        if (d_bn2) wubu_t_atomic_max_double(d_bn2, max_bn2);
        if (d_ch_out) d_ch_out[hd] = 0.0;
        return;
    }
    const int lane = (int)threadIdx.x & 31;
    const bool act = ((size_t)lane < DH);
    float prev = 0.0f;
    double conf = 0.0;
    double max_bn2 = 0.0;
    for (size_t t = 0; t < T; t++) {
        const float *at = a + t * D + base;
        const float *ut = u + t * D + base;
        float *ht = h + t * D + base;
        float *yt = y + t * D + base;
        float aj = act ? at[lane] : 0.0f;
        float uj = act ? ut[lane] : 0.0f;
        float r_sum = wubu_warp_sum_bcast(aj);
        float u_n2 = wubu_warp_sum_bcast(uj * uj);
        float pn2 = wubu_warp_sum_bcast(prev * prev);
        const float r = r_sum * inv_dh;
        const bool uses_prev = (t > 0u && pn2 > 0.0f);
        float lam = 0.0f;
        if (uses_prev) {
            float s = sqrt_c * sqrtf(pn2);
            if (s > 1.0f - 1e-7f) s = 1.0f - 1e-7f;
            lam = (s >= 1e-6f) ? (tanhf(r * atanhf(s)) / s)
                               : (r + (r * (1.0f - r * r) / 3.0f) * (s * s));
        }
        const float inv_us = 1.0f / sqrtf(1.0f + c_h * tangent_beta_eff * u_n2);
        const float one_m_r = 1.0f - r;
        float p_vec = uses_prev ? lam * prev : 0.0f;
        float w_vec = one_m_r * (uj * inv_us);
        float w_n2 = wubu_warp_sum_bcast(w_vec * w_vec);
        float q_vec = w_vec;
        if (w_n2 >= 1e-24f) {
            float sn = sqrt_c * sqrtf(w_n2);
            q_vec = w_vec * (tanhf(sn) / sn);
        }
        float uu = wubu_warp_sum_bcast(p_vec * p_vec);
        float vv = wubu_warp_sum_bcast(q_vec * q_vec);
        float uv = wubu_warp_sum_bcast(p_vec * q_vec);
        float A = 1.0f + 2.0f * c_h * uv + c_h * vv;
        float B = 1.0f - c_h * uu;
        float Dm = 1.0f + 2.0f * c_h * uv + c_h * c_h * uu * vv;
        if (fabsf(Dm) < 1e-15f) Dm = 1e-15f;
        float invD = 1.0f / Dm;
        float Ad = A * invD;
        float Bd = B * invD;
        float h_local = Ad * p_vec + Bd * q_vec;
        float hn2 = wubu_warp_sum_bcast(h_local * h_local);
        if (c_h > 0.0f && c_h * hn2 > ball_limit) {
            float scale = sqrtf(ball_limit / (c_h * hn2));
            h_local *= scale;
            hn2 *= scale * scale;
        }
        double bn2 = (double)c_h * (double)hn2;
        if (bn2 > max_bn2) max_bn2 = bn2;
        if (w_conf > 0.0) {
            double denom = (1.0 - bn2 > 1e-6) ? (1.0 - bn2) : 1e-6;
            conf -= w_conf * log(denom);
        }
        float f = 1.0f + c_h * hn2;
        if (act) {
            ht[lane] = h_local;
            yt[lane] = f * h_local;
            prev = h_local;
        }
    }
    if (lane == 0) {
        if (w_conf > 0.0 && conf != 0.0) atomicAdd(d_loss, conf);
        if (d_bn2) wubu_t_atomic_max_double(d_bn2, max_bn2);
        if (d_ch_out) d_ch_out[hd] = 0.0;
    }
}

/* --- readout backward: y = (1 + c*||h||^2) * h --------------------------- */
__global__ void wubu_t_readout_bwd_kernel(const float *h, const float *dy_in,
                                          float *dh_out, double *d_ch,
                                          size_t T, size_t H, size_t DH,
                                          double c, int euc_heads, double euc_curv, double w_conf)
{
    size_t total = T * H;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total; idx += (size_t)gridDim.x * blockDim.x) {
        size_t t = idx / H;
        size_t hd = idx % H;
        const bool is_euc = (euc_heads > 0 && (int)hd < euc_heads);
        const double c_h = is_euc ? euc_curv : c;
        size_t base = t * H * DH + hd * DH;
        double hn2 = 0.0, dot_hy = 0.0;
        for (size_t j = 0; j < DH; j++) {
            double hv = (double)h[base + j];
            hn2 += hv * hv;
            dot_hy += (double)dy_in[base + j] * hv;
        }
        double reg = 0.0;
        double dc = dot_hy * hn2;
        if (w_conf > 0.0) {
            double denom = (1.0 - c_h * hn2 > 1e-6) ? (1.0 - c_h * hn2) : 1e-6;
            dc += w_conf * hn2 / denom;
            reg = 2.0 * w_conf * c_h / denom;
        }
        double f = 1.0 + c_h * hn2;
        double hcoef = 2.0 * c_h * dot_hy + reg;
        for (size_t j = 0; j < DH; j++) {
            double hv = (double)h[base + j];
            dh_out[base + j] = (float)(f * (double)dy_in[base + j] + hcoef * hv);
        }
        if (d_ch && !is_euc) atomicAdd(&d_ch[hd], dc);
    }
}

/* --- Poincare ball recurrence backward ----------------------------------- */
__global__ void wubu_t_ball_bwd_kernel(const float *a, const float *u,
                                       const float *h, const float *dyt,
                                       float *dut, float *dgt,
                                       float *d_bdecay, double *d_ch,
                                       size_t T, size_t H, size_t DH,
                                       float c, int euc_heads, float euc_curv,
                                       float tangent_beta,
                                       size_t B, const float *sigma_ptr,
                                       float *d_sigma_acc)
{
    const size_t hd = blockIdx.x;
    if (hd >= B * H) return;
    const float tangent_beta_eff = tangent_beta *
        ((sigma_ptr && *sigma_ptr > 0.0f) ? *sigma_ptr : 1.0f);
    if (DH <= 32u) {
        /* One warp per (window, head), one lane per head element. */
        const size_t hh = hd % H;
        const size_t rowbase = (hd / H) * T * (H * DH);
        const size_t base = hh * DH + rowbase;
        const size_t D = H * DH;
        const float inv_dh = 1.0f / (float)DH;
        const bool is_euc = (euc_heads > 0 && (int)hh < euc_heads);
        const float c_h = is_euc ? euc_curv : c;
        const float sqrt_c = sqrtf(c_h);
        const int lane = (int)threadIdx.x & 31;
        const bool act = ((size_t)lane < DH);
        float dh_next = 0.0f;
        double d_c_h = 0.0;
        double d_tbeta = 0.0;
        for (size_t tt = T; tt-- > 0u; ) {
            const size_t t = tt;
            const float *at = a + t * D + base;
            const float *ut = u + t * D + base;
            const float *dht_in = dyt + t * D + base;
            const float *prevp = (t > 0u) ? (h + (t - 1u) * D + base) : NULL;
            float aj = act ? at[lane] : 0.0f;
            float uj = act ? ut[lane] : 0.0f;
            float pv = (act && prevp) ? prevp[lane] : 0.0f;
            float dht = (act ? dht_in[lane] : 0.0f) + dh_next;
            float r_sum = wubu_warp_sum_bcast(aj);
            float u_n2 = wubu_warp_sum_bcast(uj * uj);
            float pn2 = wubu_warp_sum_bcast(pv * pv);
            const float r = r_sum * inv_dh;
            float s = 0.0f, lam = 0.0f, rho = 0.0f, th = 0.0f;
            const bool uses_prev = (prevp != NULL && pn2 > 0.0f);
            if (uses_prev) {
                s = sqrt_c * sqrtf(pn2);
                if (s > 1.0f - 1e-7f) s = 1.0f - 1e-7f;
                if (s >= 1e-6f) {
                    rho = atanhf(s);
                    th = tanhf(r * rho);
                    lam = th / s;
                } else {
                    lam = r + (r * (1.0f - r * r) / 3.0f) * (s * s);
                }
            }
            float p_vec = uses_prev ? lam * pv : 0.0f;
            const float inv_us = 1.0f / sqrtf(1.0f + c_h * tangent_beta_eff * u_n2);
            const float one_m_r = 1.0f - r;
            float w_vec = one_m_r * (uj * inv_us);
            float w_n2 = wubu_warp_sum_bcast(w_vec * w_vec);
            float q_vec = w_vec;
            if (w_n2 >= 1e-24f) {
                float sn = sqrt_c * sqrtf(w_n2);
                q_vec = w_vec * (tanhf(sn) / sn);
            }
            float uu = wubu_warp_sum_bcast(p_vec * p_vec);
            float vv = wubu_warp_sum_bcast(q_vec * q_vec);
            float uv = wubu_warp_sum_bcast(p_vec * q_vec);
            float gu_dot = wubu_warp_sum_bcast(dht * p_vec);
            float gv_dot = wubu_warp_sum_bcast(dht * q_vec);
            float c2 = c_h * c_h;
            float A = 1.0f + 2.0f * c_h * uv + c_h * vv;
            float B = 1.0f - c_h * uu;
            float Dm = 1.0f + 2.0f * c_h * uv + c2 * uu * vv;
            if (fabsf(Dm) < 1e-15f) Dm = 1e-15f;
            float invD = 1.0f / Dm;
            float gu = gu_dot * invD;
            float gv = gv_dot * invD;
            float gy = (A * gu + B * gv) * invD;
            float dA = gu, dB = gv, dD = -gy;
            float duu = -c_h * dB + c2 * vv * dD;
            float dvv = c_h * dA + c2 * uu * dD;
            float duv = 2.0f * c_h * dA + 2.0f * c_h * dD;
            float two_duu = 2.0f * duu;
            float two_dvv = 2.0f * dvv;
            float gi = dht * invD;
            float dp_vec = A * gi + two_duu * p_vec + duv * q_vec;
            float dq_vec = B * gi + two_dvv * q_vec + duv * p_vec;
            d_c_h += (double)((2.0f * uv + vv) * dA - uu * dB
                              + (2.0f * uv + 2.0f * c_h * uu * vv) * dD);
            float dot = wubu_warp_sum_bcast(dq_vec * w_vec);
            float wr = sqrtf(w_n2);
            float dc_exp = 0.0f;
            float dw_vec = dq_vec;
            if (wr >= 1e-8f) {
                float uu_ = sqrt_c * wr;
                float th2 = tanhf(uu_);
                float inv_u = 1.0f / uu_;
                float g = th2 * inv_u;
                float sech2 = 1.0f - th2 * th2;
                float gp = (uu_ * sech2 - th2) * (inv_u * inv_u);
                float coef = (gp * sqrt_c / wr) * dot;
                dw_vec = g * dq_vec + coef * w_vec;
                dc_exp = gp * (wr / (2.0f * sqrt_c)) * dot;
            }
            d_c_h += (double)dc_exp;
            float dr = 0.0f;
            float dh_next_new = 0.0f;
            if (prevp && pn2 > 0.0f) {
                float dot_dpx = wubu_warp_sum_bcast(dp_vec * pv);
                float x_coeff = 0.0f;
                if (s >= 1e-6f) {
                    float sech2 = 1.0f - th * th;
                    float dlam_dr = sech2 * rho / s;
                    float num_ds = r * sech2 / (1.0f - s * s) - lam;
                    dr += dot_dpx * dlam_dr;
                    d_c_h += (double)(dot_dpx * num_ds / (2.0f * c_h));
                    x_coeff = dot_dpx * num_ds * (c_h / (s * s));
                } else {
                    float s2 = s * s;
                    dr += dot_dpx * (1.0f + ((1.0f - 3.0f * r * r) / 3.0f) * s2);
                    d_c_h += (double)(dot_dpx * (r * (1.0f - r * r) / 3.0f) * pn2);
                    x_coeff = dot_dpx * (2.0f * r * (1.0f - r * r) / 3.0f) * c_h;
                }
                dh_next_new = lam * dp_vec + x_coeff * pv;
            }
            float du_eff = one_m_r * dw_vec;
            float dot_du = wubu_warp_sum_bcast(dw_vec * (uj * inv_us));
            dr -= dot_du;
            float dot_ue = wubu_warp_sum_bcast(du_eff * uj);
            float inv_us3 = inv_us * inv_us * inv_us;
            d_c_h -= (double)(0.5f * tangent_beta_eff * u_n2 * inv_us3 * dot_ue);
            d_tbeta -= (double)(0.5f * c_h * u_n2 * inv_us3 * dot_ue);
            float dr_per_j = dr * inv_dh;
            if (act) {
                dut[t * D + base + lane] = inv_us * du_eff
                    - c_h * tangent_beta_eff * inv_us3 * dot_ue * uj;
                float dg = dr_per_j * aj * (1.0f - aj);
                dgt[t * D + base + lane] = dg;
                atomicAdd(&d_bdecay[hh * DH + lane], dg);
            }
            dh_next = dh_next_new;
        }
        if (d_ch && lane == 0 && !is_euc) atomicAdd(&d_ch[hh], d_c_h);
        if (d_sigma_acc && lane == 0 && d_tbeta != 0.0)
            atomicAdd(d_sigma_acc, (float)(d_tbeta * (double)tangent_beta));
        return;
    }
    if (threadIdx.x != 0) return;
    const size_t hh = hd % H;
    const size_t rowbase = (hd / H) * T * (H * DH);
    const size_t base = hh * DH + rowbase;
    const size_t D = H * DH;
    const float inv_dh = 1.0f / (float)DH;
    const bool is_euc = (euc_heads > 0 && (int)hh < euc_heads);
    const float c_h = is_euc ? euc_curv : c;
    const float sqrt_c = sqrtf(c_h);
    float dh_next[WUBU_TRAIN_MAX_DH];
    for (size_t j = 0; j < DH; j++) dh_next[j] = 0.0f;
    double d_c_h = 0.0;
    double d_tbeta = 0.0;

    for (size_t tt = T; tt-- > 0u; ) {
        const size_t t = tt;
        const float *at = a + t * D + base;
        const float *ut = u + t * D + base;
        const float *dht_in = dyt + t * D + base;
        const float *prevp = (t > 0u) ? (h + (t - 1u) * D + base) : NULL;

        float dht[WUBU_TRAIN_MAX_DH];
        float p_vec[WUBU_TRAIN_MAX_DH], w_vec[WUBU_TRAIN_MAX_DH];
        float q_vec[WUBU_TRAIN_MAX_DH], dp_vec[WUBU_TRAIN_MAX_DH];
        float dq_vec[WUBU_TRAIN_MAX_DH], dw_vec[WUBU_TRAIN_MAX_DH];
        float r_sum = 0.0f, pn2 = 0.0f, u_n2 = 0.0f;
        for (size_t j = 0; j < DH; j++) {
            float aj = at[j];
            float uj = ut[j];
            r_sum += aj;
            u_n2 += uj * uj;
            dht[j] = dht_in[j] + dh_next[j];
            if (prevp) {
                float pv = prevp[j];
                pn2 += pv * pv;
            }
        }
        const float r = r_sum * inv_dh;
        float s = 0.0f, lam = 0.0f, rho = 0.0f, th = 0.0f;
        const bool uses_prev = (prevp != NULL && pn2 > 0.0f);
        if (uses_prev) {
            s = sqrt_c * sqrtf(pn2);
            if (s > 1.0f - 1e-7f) s = 1.0f - 1e-7f;
            if (s >= 1e-6f) {
                rho = atanhf(s);
                th = tanhf(r * rho);
                lam = th / s;
            } else {
                lam = r + (r * (1.0f - r * r) / 3.0f) * (s * s);
            }
            for (size_t j = 0; j < DH; j++) p_vec[j] = lam * prevp[j];
        } else {
            for (size_t j = 0; j < DH; j++) p_vec[j] = 0.0f;
        }
        const float inv_us = 1.0f / sqrtf(1.0f + c_h * tangent_beta_eff * u_n2);
        const float one_m_r = 1.0f - r;
        float w_n2 = 0.0f;
        for (size_t j = 0; j < DH; j++) {
            float wj = one_m_r * (ut[j] * inv_us);
            w_vec[j] = wj;
            w_n2 += wj * wj;
        }
        if (w_n2 >= 1e-24f) {
            float sn = sqrt_c * sqrtf(w_n2);
            float factor = tanhf(sn) / sn;
            for (size_t j = 0; j < DH; j++) q_vec[j] = factor * w_vec[j];
        } else {
            for (size_t j = 0; j < DH; j++) q_vec[j] = w_vec[j];
        }

        float uu = 0.0f, vv = 0.0f, uv = 0.0f;
        float gu_dot = 0.0f, gv_dot = 0.0f;
        for (size_t j = 0; j < DH; j++) {
            float pj = p_vec[j], qj = q_vec[j];
            uu += pj * pj;
            vv += qj * qj;
            uv += pj * qj;
            gu_dot += dht[j] * pj;
            gv_dot += dht[j] * qj;
        }
        float c2 = c_h * c_h;
        float A = 1.0f + 2.0f * c_h * uv + c_h * vv;
        float B = 1.0f - c_h * uu;
        float Dm = 1.0f + 2.0f * c_h * uv + c2 * uu * vv;
        if (fabsf(Dm) < 1e-15f) Dm = 1e-15f;
        float invD = 1.0f / Dm;
        float gu = gu_dot * invD;
        float gv = gv_dot * invD;
        float gy = (A * gu + B * gv) * invD;
        float dA = gu, dB = gv, dD = -gy;
        float duu = -c_h * dB + c2 * vv * dD;
        float dvv = c_h * dA + c2 * uu * dD;
        float duv = 2.0f * c_h * dA + 2.0f * c_h * dD;
        float two_duu = 2.0f * duu;
        float two_dvv = 2.0f * dvv;
        for (size_t j = 0; j < DH; j++) {
            float gi = dht[j] * invD;
            dp_vec[j] = A * gi + two_duu * p_vec[j] + duv * q_vec[j];
            dq_vec[j] = B * gi + two_dvv * q_vec[j] + duv * p_vec[j];
        }
        d_c_h += (double)((2.0f * uv + vv) * dA - uu * dB
                          + (2.0f * uv + 2.0f * c_h * uu * vv) * dD);

        float dot = 0.0f;
        for (size_t j = 0; j < DH; j++) dot += dq_vec[j] * w_vec[j];
        float wr = sqrtf(w_n2);
        float dc_exp = 0.0f;
        if (wr < 1e-8f) {
            for (size_t j = 0; j < DH; j++) dw_vec[j] = dq_vec[j];
        } else {
            float uu_ = sqrt_c * wr;
            float th2 = tanhf(uu_);
            float inv_u = 1.0f / uu_;
            float g = th2 * inv_u;
            float sech2 = 1.0f - th2 * th2;
            float gp = (uu_ * sech2 - th2) * (inv_u * inv_u);
            float coef = (gp * sqrt_c / wr) * dot;
            for (size_t j = 0; j < DH; j++)
                dw_vec[j] = g * dq_vec[j] + coef * w_vec[j];
            dc_exp = gp * (wr / (2.0f * sqrt_c)) * dot;
        }
        d_c_h += (double)dc_exp;

        float dr = 0.0f;
        if (prevp && pn2 > 0.0f) {
            float dot_dpx = 0.0f;
            for (size_t j = 0; j < DH; j++) dot_dpx += dp_vec[j] * prevp[j];
            float x_coeff = 0.0f;
            if (s >= 1e-6f) {
                float sech2 = 1.0f - th * th;
                float dlam_dr = sech2 * rho / s;
                float num_ds = r * sech2 / (1.0f - s * s) - lam;
                dr += dot_dpx * dlam_dr;
                d_c_h += (double)(dot_dpx * num_ds / (2.0f * c_h));
                x_coeff = dot_dpx * num_ds * (c_h / (s * s));
            } else {
                float s2 = s * s;
                dr += dot_dpx * (1.0f + ((1.0f - 3.0f * r * r) / 3.0f) * s2);
                d_c_h += (double)(dot_dpx * (r * (1.0f - r * r) / 3.0f) * pn2);
                x_coeff = dot_dpx * (2.0f * r * (1.0f - r * r) / 3.0f) * c_h;
            }
            for (size_t j = 0; j < DH; j++)
                dh_next[j] = lam * dp_vec[j] + x_coeff * prevp[j];
        } else {
            for (size_t j = 0; j < DH; j++) dh_next[j] = 0.0f;
        }

        float du_eff[WUBU_TRAIN_MAX_DH];
        float dot_ue = 0.0f;
        for (size_t j = 0; j < DH; j++) {
            float uj = ut[j];
            float uej = uj * inv_us;
            dr -= dw_vec[j] * uej;
            du_eff[j] = one_m_r * dw_vec[j];
            dot_ue += du_eff[j] * uj;
        }
        float inv_us3 = inv_us * inv_us * inv_us;
        d_c_h -= (double)(0.5f * tangent_beta_eff * u_n2 * inv_us3 * dot_ue);
        d_tbeta -= (double)(0.5f * c_h * u_n2 * inv_us3 * dot_ue);
        float dr_per_j = dr * inv_dh;
        for (size_t j = 0; j < DH; j++) {
            float aj = at[j];
            float uj = ut[j];
            dut[t * D + base + j] = inv_us * du_eff[j]
                - c_h * tangent_beta_eff * inv_us3 * dot_ue * uj;
            float dg = dr_per_j * aj * (1.0f - aj);
            dgt[t * D + base + j] = dg;
            atomicAdd(&d_bdecay[hh * DH + j], dg);
        }
    }
    if (d_ch && !is_euc) atomicAdd(&d_ch[hh], d_c_h);
    if (d_sigma_acc && d_tbeta != 0.0)
        atomicAdd(d_sigma_acc, (float)(d_tbeta * (double)tangent_beta));
}

/* --- curvature-gradient assembly ----------------------------------------- */
__global__ void wubu_t_alpha_grad_kernel(const double *d_ch, double dcurv_dalpha,
                                         float *grad_alpha, size_t H)
{
    if (threadIdx.x == 0) {
        double dc = 0.0;
        for (size_t h = 0; h < H; h++) dc += d_ch[h];
        grad_alpha[0] += (float)(dc * dcurv_dalpha);
    }
}

/* Exact gradient of the golden-ratio nested-shell spread/floor objective with
 * respect to each scalar per-shell curvature alpha_l.  Mirrors the CPU path
 * (wubu_shell_curvature_objective + alpha_c chain rule) for every config the
 * CUDA trainer accepts: the trainer rejects curv_delta_res != 0, so the
 * effective alpha is the raw per-layer parameter and no suffix-sum applies. */
static __device__ __forceinline__ double wubu_t_shell_curv_from_alpha(
    double alpha, double c_min_base, double c_min_ratio, unsigned int layer)
{
    double sp;
    if (alpha > 25.0) sp = alpha;
    else if (alpha < -25.0) sp = exp(alpha);
    else sp = log1p(exp(alpha));
    const double fl = c_min_base * pow(c_min_ratio, (double)layer);
    const double eps = (fl * 1e-6 > DBL_EPSILON * 64.0) ? fl * 1e-6
                                                       : DBL_EPSILON * 64.0;
    const double upper = 1.0 / (1.0 + eps);
    double c = sp + fl;
    if (!isfinite(c) || c < eps) c = eps;
    if (c > upper) c = upper;
    return c;
}

__global__ void wubu_t_shell_curv_grad_kernel(
    const float *__restrict__ params, float *__restrict__ grad,
    size_t off_layers, size_t layer_stride, size_t lo_alpha_c,
    unsigned int L, double c_min_base, double c_min_ratio,
    double shell_scale, double shell_lambda,
    unsigned int step, unsigned int warmup, double decay)
{
    unsigned int l = blockIdx.x * blockDim.x + threadIdx.x;
    if (l >= L) return;
    const double s = (shell_scale > 0.0) ? shell_scale : 1.0;
    const double logs = log(s);
    const double base = 2.0 * c_min_base;
    const double fl = c_min_base * pow(c_min_ratio, (double)l);
    const double eps = (fl * 1e-6 > DBL_EPSILON * 64.0) ? fl * 1e-6
                                                       : DBL_EPSILON * 64.0;
    const double upper = 1.0 / (1.0 + eps);
    const size_t idx = off_layers + (size_t)l * layer_stride + lo_alpha_c;
    const double alpha = (double)params[idx];
    const double c = wubu_t_shell_curv_from_alpha(alpha, c_min_base, c_min_ratio, l);
    const double t_eff = ((double)step > (double)warmup)
                       ? ((double)step - (double)warmup) : 0.0;
    const double sched = (decay > 0.0) ? exp(-decay * t_eff) : 1.0;
    double target = base * pow(s, (double)l) * sched;
    if (target < fl) target = fl;
    if (target > upper) target = upper;
    if (target < 1e-30) target = 1e-30;
    const double dl = log(c) - log(target);
    double gc = (2.0 * dl) / c;
    if (l + 1u < L) {
        const size_t idx2 = off_layers + (size_t)(l + 1u) * layer_stride + lo_alpha_c;
        const double c2 = wubu_t_shell_curv_from_alpha((double)params[idx2],
                                                       c_min_base, c_min_ratio, l + 1u);
        const double dr = log(c2) - log(c) - logs;
        gc += (-2.0 * dr) / c;
    }
    if (l > 0u) {
        const size_t idx0 = off_layers + (size_t)(l - 1u) * layer_stride + lo_alpha_c;
        const double c0 = wubu_t_shell_curv_from_alpha((double)params[idx0],
                                                       c_min_base, c_min_ratio, l - 1u);
        const double dr = log(c) - log(c0) - logs;
        gc += (2.0 * dr) / c;
    }
    if (c < fl) {
        const double df = (fl - c) / fl;
        gc += (-2.0 * df) / fl;
    }
    grad[idx] += (float)(shell_lambda * gc * wubu_t_sigmoid(alpha));
}

/* --- SwiGLU forward/backward --------------------------------------------- */
__global__ void wubu_t_swiglu_kernel(const float *g, const float *up, float *m, size_t n)
{
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < n; idx += (size_t)gridDim.x * blockDim.x) {
        double gv = (double)g[idx];
        m[idx] = (float)(gv * wubu_t_sigmoid(gv) * (double)up[idx]);
    }
}

__global__ void wubu_t_swiglu_bwd_kernel(const float *g, const float *up,
                                         const float *dm, float *df1, float *df2,
                                         size_t n)
{
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < n; idx += (size_t)gridDim.x * blockDim.x) {
        double d = (double)dm[idx];
        double gv = (double)g[idx];
        double uv = (double)up[idx];
        double sg = wubu_t_sigmoid(gv);
        double sl = gv * sg;
        double dsl = sg + sl * (1.0 - sg);
        df2[idx] = (float)(d * sl);
        df1[idx] = (float)(d * uv * dsl);
    }
}

/* --- FFN activation forward/backward (SwiGLU/ReGLU/GeGLU/ReLU^2/fastSiLU) - */
__global__ void wubu_t_ffn_act_kernel(const float *g, const float *up, float *m,
                                      size_t n, int kind)
{
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < n; idx += (size_t)gridDim.x * blockDim.x) {
        m[idx] = (float)wubu_kmath_ffn_act_fwd(kind, (double)g[idx], (double)up[idx]);
    }
}

__global__ void wubu_t_ffn_act_bwd_kernel(const float *g, const float *up,
                                          const float *dm, float *df1, float *df2,
                                          size_t n, int kind)
{
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < n; idx += (size_t)gridDim.x * blockDim.x) {
        double dg = 0.0, du = 0.0;
        wubu_kmath_ffn_act_bwd(kind, (double)g[idx], (double)up[idx], (double)dm[idx],
                               &dg, &du);
        df1[idx] = (float)dg;
        df2[idx] = (float)du;
    }
}

/* --- Fibonacci F-matrix butterfly (fixed orthogonal 2x2 pair mixer) ------ */
__device__ __forceinline__ void wubu_k_fmatrix_coeffs(int power,
                                                      float *m00, float *m01,
                                                      float *m10, float *m11)
{
    if (power & 1) {
        *m00 = 0.6180339887498949f;   /* 1/phi */
        *m01 = 0.7861513777574233f;   /* 1/sqrt(phi) */
        *m10 = 0.7861513777574233f;
        *m11 = -0.6180339887498949f;
    } else {
        *m00 = 1.0f; *m01 = 0.0f;
        *m10 = 0.0f; *m11 = 1.0f;
    }
}

/* out = res + gate * F^power * in applied on adjacent channel pairs. */
__global__ void wubu_t_fmatrix_mix_fwd_kernel(const float *__restrict__ in,
                                              const float *__restrict__ res,
                                              float *__restrict__ out,
                                              float gate, size_t rows, size_t dim,
                                              int power)
{
    const size_t npairs = (dim + 1u) / 2u;
    const size_t total = rows * npairs;
    float m00 = 0.0f, m01 = 0.0f, m10 = 0.0f, m11 = 0.0f;
    wubu_k_fmatrix_coeffs(power, &m00, &m01, &m10, &m11);
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total; idx += (size_t)gridDim.x * blockDim.x) {
        const size_t r = idx / npairs;
        const size_t k = idx % npairs;
        const size_t i0 = r * dim + 2u * k;
        if (2u * k + 1u < dim) {
            const double x0 = (double)in[i0];
            const double x1 = (double)in[i0 + 1u];
            const double r0 = res ? (double)res[i0] : 0.0;
            const double r1 = res ? (double)res[i0 + 1u] : 0.0;
            out[i0]      = (float)(r0 + (double)gate * (m00 * x0 + m01 * x1));
            out[i0 + 1u] = (float)(r1 + (double)gate * (m10 * x0 + m11 * x1));
        } else {
            const double r0 = res ? (double)res[i0] : 0.0;
            out[i0] = (float)(r0 + (double)gate * (double)in[i0]);
        }
    }
}

/* din = gate * F^power * dout (overwritten); dgate += sum(dout . F^power * in). */
__global__ void wubu_t_fmatrix_mix_bwd_kernel(const float *__restrict__ in,
                                              const float *__restrict__ dout,
                                              float *__restrict__ din,
                                              float *__restrict__ dgate,
                                              float gate, size_t rows, size_t dim,
                                              int power)
{
    const size_t npairs = (dim + 1u) / 2u;
    const size_t total = rows * npairs;
    float m00 = 0.0f, m01 = 0.0f, m10 = 0.0f, m11 = 0.0f;
    wubu_k_fmatrix_coeffs(power, &m00, &m01, &m10, &m11);
    double acc = 0.0;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total; idx += (size_t)gridDim.x * blockDim.x) {
        const size_t r = idx / npairs;
        const size_t k = idx % npairs;
        const size_t i0 = r * dim + 2u * k;
        if (2u * k + 1u < dim) {
            const double d0 = (double)dout[i0];
            const double d1 = (double)dout[i0 + 1u];
            din[i0]      = (float)((double)gate * (m00 * d0 + m01 * d1));
            din[i0 + 1u] = (float)((double)gate * (m10 * d0 + m11 * d1));
            const double x0 = (double)in[i0];
            const double x1 = (double)in[i0 + 1u];
            acc += d0 * (m00 * x0 + m01 * x1) + d1 * (m10 * x0 + m11 * x1);
        } else {
            din[i0] = (float)((double)gate * (double)dout[i0]);
            acc += (double)dout[i0] * (double)in[i0];
        }
    }
    if (dgate && acc != 0.0) atomicAdd(dgate, (float)acc);
}

/* --- top-k sparse FFN magnitude mask -------------------------------------- */
__global__ void wubu_t_topk_mask_kernel(const float *m, unsigned char *mask,
                                        size_t rows, size_t cols, size_t k)
{
    for (size_t r = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         r < rows; r += (size_t)gridDim.x * blockDim.x) {
        wubu_kmath_topk_mask_row(m + r * cols, cols, k, mask + r * cols);
    }
}

__global__ void wubu_t_mask_apply_kernel(float *v, const unsigned char *mask, size_t n)
{
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < n; idx += (size_t)gridDim.x * blockDim.x) {
        if (!mask[idx]) v[idx] = 0.0f;
    }
}

/* --- cross-entropy + softmax gradient (optional logit softcap + z-loss) --- */
__global__ void wubu_t_ce_kernel(float *logits, const float *lm_b, float *d_lm_b,
                                 const uint8_t *tok, size_t T, size_t V,
                                 double inv_T, double softcap, double zl,
                                 double *d_loss, size_t seq, size_t tok_stride)
{
    for (size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         t < T; t += (size_t)gridDim.x * blockDim.x) {
        float *row = logits + t * V;
        double mx = -1e30;
        for (size_t v = 0; v < V; v++) {
            double z = (double)row[v] + (double)lm_b[v];
            if (softcap > 0.0) z = softcap * tanh(z / softcap);
            row[v] = (float)z;
            if (z > mx) mx = z;
        }
        double sum = 0.0;
        for (size_t v = 0; v < V; v++)
            sum += exp((double)row[v] - mx);
        double lse = mx + log(sum > 1e-30 ? sum : 1e-30);
        size_t tgt = (size_t)tok[(t / seq) * tok_stride + (t % seq) + 1u];
        double x_tgt = (double)row[tgt];
        double loss_term = (lse - x_tgt) + zl * lse * lse;
        atomicAdd(d_loss, loss_term * inv_T);
        for (size_t v = 0; v < V; v++) {
            double p = exp((double)row[v] - lse);
            double g = (p - ((v == tgt) ? 1.0 : 0.0) + 2.0 * zl * lse * p) * inv_T;
            if (softcap > 0.0) {
                double u = (double)row[v] / softcap;
                g *= (1.0 - u * u);
            }
            row[v] = (float)g;
            atomicAdd(&d_lm_b[v], (float)g);
        }
    }
}

/* --- GAP-D030: Poincare entailment-cone auxiliary loss over spans ------- */
#define WUBU_ENTAIL_SC_MARGIN   0
#define WUBU_ENTAIL_SC_SP       1
#define WUBU_ENTAIL_SC_SQ       2
#define WUBU_ENTAIL_SC_RP       3
#define WUBU_ENTAIL_SC_NV       4
#define WUBU_ENTAIL_SC_A        5
#define WUBU_ENTAIL_SC_B        6
#define WUBU_ENTAIL_SC_B2       7
#define WUBU_ENTAIL_SC_DLDCOS   8
#define WUBU_ENTAIL_SC_DLDA     9
#define WUBU_ENTAIL_SC_KP       10
#define WUBU_ENTAIL_SC_KQ       11
#define WUBU_ENTAIL_SC_AUTO     12
#define WUBU_ENTAIL_SC_CAP      13
#define WUBU_ENTAIL_SC_COUNT    14

__global__ void wubu_t_entail_cone_kernel(
    const float *__restrict__ xf,
    float *__restrict__ dxf_out,
    const int *__restrict__ pairs,
    const int *__restrict__ npairs,
    double *__restrict__ d_scalar,
    int D, int T, double weight, double aperture, double curv, double rmax,
    double grad_cap)
{
    extern __shared__ double dsmem_ec[];
    double *hm_p = dsmem_ec;
    double *hm_q = dsmem_ec + D;
    double *sc = dsmem_ec + 2 * D;
    const int b = (int)blockIdx.x;
    const int np = npairs[b];
    if (np <= 0) return;
    const int tid = (int)threadIdx.x;
    const int nth = (int)blockDim.x;
    for (int pi = 0; pi < np; pi++) {
        const int *pr = pairs + (b * (int)WUBU_ENTAIL_MAX_PAIRS + pi) * 4;
        const int ps = pr[0], pe = pr[1], cs = pr[2], ce = pr[3];
        if (pe <= ps || ce <= cs) continue;
        for (int j = tid; j < D; j += nth) {
            double sp = 0.0, sq = 0.0;
            for (int t = ps; t < pe; t++)
                sp += (double)xf[(size_t)(b * T + t) * D + j];
            for (int t = cs; t < ce; t++)
                sq += (double)xf[(size_t)(b * T + t) * D + j];
            hm_p[j] = sp / (double)(pe - ps);
            hm_q[j] = sq / (double)(ce - cs);
        }
        __syncthreads();
        if (tid == 0) {
            double hp2 = 0.0, hq2 = 0.0;
            for (int j = 0; j < D; j++) {
                hp2 += hm_p[j] * hm_p[j];
                hq2 += hm_q[j] * hm_q[j];
            }
            double hn_p = sqrt(hp2 + 1e-8);
            double hn_q = sqrt(hq2 + 1e-8);
            double r_p = rmax * hn_p / (1.0 + hn_p);
            double r_q = rmax * hn_q / (1.0 + hn_q);
            double s_p = r_p / hn_p;
            double s_q = r_q / hn_q;
            double pp = 0.0, qq = 0.0, pq = 0.0;
            for (int j = 0; j < D; j++) {
                double pj = s_p * hm_p[j], qj = s_q * hm_q[j];
                pp += pj * pj;
                qq += qj * qj;
                pq += pj * qj;
            }
            double rp = sqrt(pp + 1e-12);
            double vv = qq - 2.0 * pq + pp;
            double nv = sqrt(vv + 1e-12);
            double A = pp - pq;
            double B = nv * rp;
            double B2 = B * B + 1e-12;
            double cos_t = A / (B + 1e-12);
            if (cos_t < -1.0 + 1e-7) cos_t = -1.0 + 1e-7;
            if (cos_t > 1.0 - 1e-7) cos_t = 1.0 - 1e-7;
            double theta = acos(cos_t);
            int auto_ap = !(aperture > 0.0 && aperture <= 1.5707963267948966);
            double alpha = aperture, s_ap = 0.0, M = 0.0;
            if (auto_ap) {
                M = sqrt(1.0 / curv + pp) + rp;
                s_ap = 2.0 * rp / (M + 1e-12);
                if (s_ap < 1e-7) s_ap = 1e-7;
                if (s_ap > 1.0 - 1e-7) s_ap = 1.0 - 1e-7;
                alpha = 0.5 * asin(s_ap);
            }
            double margin = theta - alpha;
            double dLdcos = 0.0, dLda = 0.0, kp = 0.0, kq = 0.0;
            double cap_scale = 1.0;
            if (margin > 0.0) {
                double sin_t2 = 1.0 - cos_t * cos_t;
                if (sin_t2 < 1e-12) sin_t2 = 1e-12;
                dLdcos = -2.0 * margin / sqrt(sin_t2);
                if (auto_ap && rp > 1e-12) {
                    double root = sqrt(1.0 / curv + pp);
                    double dM_drp = rp / (root + 1e-12) + 1.0;
                    double ds_drp = (2.0 * M - 2.0 * rp * dM_drp) / (M * M + 1e-12);
                    double one_m_s2 = 1.0 - s_ap * s_ap;
                    if (one_m_s2 < 1e-12) one_m_s2 = 1e-12;
                    dLda = -2.0 * margin * (0.5 / sqrt(one_m_s2)) * ds_drp;
                }
                double dpdot = 0.0, dqdot = 0.0, g2 = 0.0;
                for (int j = 0; j < D; j++) {
                    double pj = s_p * hm_p[j], qj = s_q * hm_q[j], vj = qj - pj;
                    double dA_dp = 2.0 * pj - qj, dA_dq = -pj;
                    double dB_dp = (-vj / nv) * rp + nv * (pj / rp);
                    double dB_dq = (vj / nv) * rp;
                    double dcos_dp = (dA_dp * B - A * dB_dp) / B2;
                    double dcos_dq = (dA_dq * B - A * dB_dq) / B2;
                    double dp = dLdcos * dcos_dp;
                    if (auto_ap) dp += dLda * (pj / rp);
                    double dq = dLdcos * dcos_dq;
                    dpdot += dp * hm_p[j];
                    dqdot += dq * hm_q[j];
                    g2 += dp * dp + dq * dq;
                }
                /* Scale-independent cone loss: gradient blows up like
                 * 1/||h|| and 1/||p-q|| near coincident spans. Cap the pair
                 * gradient norm (matches the CPU trainer path). */
                cap_scale = wubu_kmath_entail_cone_cap_scale(g2, grad_cap);
                dpdot *= cap_scale;
                dqdot *= cap_scale;
                double drp = rmax / ((1.0 + hn_p) * (1.0 + hn_p));
                double drq = rmax / ((1.0 + hn_q) * (1.0 + hn_q));
                double dsp = (drp - s_p) / hn_p;
                double dsq = (drq - s_q) / hn_q;
                kp = (dsp / hn_p) * dpdot;
                kq = (dsq / hn_q) * dqdot;
                atomicAdd(d_scalar, (weight / (double)np) * margin * margin);
            }
            sc[WUBU_ENTAIL_SC_MARGIN] = margin;
            sc[WUBU_ENTAIL_SC_SP] = s_p;
            sc[WUBU_ENTAIL_SC_SQ] = s_q;
            sc[WUBU_ENTAIL_SC_RP] = rp;
            sc[WUBU_ENTAIL_SC_NV] = nv;
            sc[WUBU_ENTAIL_SC_A] = A;
            sc[WUBU_ENTAIL_SC_B] = B;
            sc[WUBU_ENTAIL_SC_B2] = B2;
            sc[WUBU_ENTAIL_SC_DLDCOS] = dLdcos;
            sc[WUBU_ENTAIL_SC_DLDA] = dLda;
            sc[WUBU_ENTAIL_SC_KP] = kp;
            sc[WUBU_ENTAIL_SC_KQ] = kq;
            sc[WUBU_ENTAIL_SC_AUTO] = (double)auto_ap;
            sc[WUBU_ENTAIL_SC_CAP] = cap_scale;
        }
        __syncthreads();
        if (sc[WUBU_ENTAIL_SC_MARGIN] > 0.0) {
            const double s_p = sc[WUBU_ENTAIL_SC_SP];
            const double s_q = sc[WUBU_ENTAIL_SC_SQ];
            const double rp = sc[WUBU_ENTAIL_SC_RP];
            const double nv = sc[WUBU_ENTAIL_SC_NV];
            const double A = sc[WUBU_ENTAIL_SC_A];
            const double B = sc[WUBU_ENTAIL_SC_B];
            const double B2 = sc[WUBU_ENTAIL_SC_B2];
            const double dLdcos = sc[WUBU_ENTAIL_SC_DLDCOS];
            const double dLda = sc[WUBU_ENTAIL_SC_DLDA];
            const double kp = sc[WUBU_ENTAIL_SC_KP];
            const double kq = sc[WUBU_ENTAIL_SC_KQ];
            const int auto_ap = (int)sc[WUBU_ENTAIL_SC_AUTO];
            const double cap_scale = sc[WUBU_ENTAIL_SC_CAP];
            const double wscale = weight / (double)np;
            for (int j = tid; j < D; j += nth) {
                double pj = s_p * hm_p[j], qj = s_q * hm_q[j], vj = qj - pj;
                double dA_dp = 2.0 * pj - qj, dA_dq = -pj;
                double dB_dp = (-vj / nv) * rp + nv * (pj / rp);
                double dB_dq = (vj / nv) * rp;
                double dcos_dp = (dA_dp * B - A * dB_dp) / B2;
                double dcos_dq = (dA_dq * B - A * dB_dq) / B2;
                double dp = dLdcos * dcos_dp;
                if (auto_ap) dp += dLda * (pj / rp);
                double dq = dLdcos * dcos_dq;
                dp *= cap_scale;
                dq *= cap_scale;
                double dhp = s_p * dp + kp * hm_p[j];
                double dhq = s_q * dq + kq * hm_q[j];
                float gp = (float)(wscale * dhp / (double)(pe - ps));
                float gq = (float)(wscale * dhq / (double)(ce - cs));
                for (int t = ps; t < pe; t++)
                    atomicAdd(&dxf_out[(size_t)(b * T + t) * D + j], gp);
                for (int t = cs; t < ce; t++)
                    atomicAdd(&dxf_out[(size_t)(b * T + t) * D + j], gq);
            }
        }
        __syncthreads();
    }
}

/* --- Shared Poincare geodesic vocabulary readout (geodesic_decode) ---- */
__device__ static double wubu_nd_geo_acosh1p(double x)
{
    if (!(x > 0.0)) return 0.0;
    if (x < 1e-3) {
        double t = sqrt(2.0 * x);
        double c1 = x / 12.0;
        double c2 = x * x * (3.0 / 160.0);
        double c3 = x * x * x * (5.0 / 896.0);
        double c4 = x * x * x * x * (35.0 / 18432.0);
        return t * (1.0 - c1 + c2 - c3 + c4);
    }
    return acosh(1.0 + x);
}

__device__ static double wubu_nd_geo_tau(const float *tau_p, double tmin, double tmax)
{
    double t = exp((double)(*tau_p));
    if (!isfinite(t) || t < tmin) t = tmin;
    if (t > tmax) t = tmax;
    return t;
}

__device__ static double wubu_nd_geo_block_sum(double val, double *sred)
{
    const unsigned mask = 0xffffffffu;
    for (int off = 16; off > 0; off >>= 1)
        val += __shfl_down_sync(mask, val, off);
    const int lane = (int)threadIdx.x & 31;
    const int warp = (int)threadIdx.x >> 5;
    const int nwarps = ((int)blockDim.x + 31) >> 5;
    if (lane == 0) sred[warp] = val;
    __syncthreads();
    double total = 0.0;
    if (warp == 0) {
        total = (lane < nwarps) ? sred[lane] : 0.0;
        for (int off = 16; off > 0; off >>= 1)
            total += __shfl_down_sync(mask, total, off);
        if (lane == 0) sred[0] = total;
    }
    __syncthreads();
    total = sred[0];
    __syncthreads();
    return total;
}

/* logits[t,v] = -d_c(exp_0^c(xf_t), exp_0^c(emb_v))^2 / tau
 * with learned positive tau and a squared-distance clamp. One block per row. */
__global__ void wubu_t_geo_logits_kernel(const float *xf, const float *emb,
                                         const float *tau_p, float *logits,
                                         size_t rows, size_t V, size_t D,
                                         double c, double max_d2,
                                         double tau_min, double tau_max)
{
    __shared__ double sred[32];
    const double sqrtc = sqrt(c);
    const double inv_sqrtc = 1.0 / sqrtc;
    const double inv_sqrtd = 1.0 / sqrt((double)D);
    for (size_t t = blockIdx.x; t < rows; t += gridDim.x) {
        const float *x = xf + t * D;
        double nx2 = 0.0;
        for (size_t j = threadIdx.x; j < D; j += blockDim.x) {
            double xv = (double)x[j] * inv_sqrtd;
            nx2 += xv * xv;
        }
        nx2 = wubu_nd_geo_block_sum(nx2, sred);
        const double snx = sqrtc * sqrt(nx2);
        const double sx = (snx > 1e-6) ? (tanh(snx) / snx) : 1.0;
        const double npx = sx * sx * nx2;
        double A = 1.0 - c * npx;
        if (A < 1e-12) A = 1e-12;
        const double tau = wubu_nd_geo_tau(tau_p, tau_min, tau_max);
        for (size_t v = 0; v < V; v++) {
            const float *y = emb + v * D;
            double ny2 = 0.0;
            for (size_t j = threadIdx.x; j < D; j += blockDim.x)
                ny2 += (double)y[j] * (double)y[j];
            ny2 = wubu_nd_geo_block_sum(ny2, sred);
            const double sny = sqrtc * sqrt(ny2);
            const double sy = (sny > 1e-6) ? (tanh(sny) / sny) : 1.0;
            const double npy = sy * sy * ny2;
            double diff2 = 0.0;
            for (size_t j = threadIdx.x; j < D; j += blockDim.x) {
                double dj = sx * ((double)x[j] * inv_sqrtd) - sy * (double)y[j];
                diff2 += dj * dj;
            }
            diff2 = wubu_nd_geo_block_sum(diff2, sred);
            if (threadIdx.x == 0) {
                double B = 1.0 - c * npy;
                if (B < 1e-12) B = 1e-12;
                double delta = 2.0 * c * diff2 / (A * B);
                if (!(delta > 0.0) || !isfinite(delta)) delta = 0.0;
                double dist = wubu_nd_geo_acosh1p(delta) * inv_sqrtc;
                double d2 = dist * dist;
                if (!isfinite(d2) || d2 > max_d2) d2 = max_d2;
                logits[t * V + v] = (float)(-d2 / tau);
            }
            __syncthreads();
        }
    }
}

/* Analytic backward through the squared geodesic distance and the
 * exponential map. One block per row; embedding rows accumulate atomically. */
__global__ void wubu_t_geo_logits_bwd_kernel(const float *dlogits, const float *xf,
                                             const float *emb, const float *tau_p,
                                             float *d_dxf, float *d_grad_emb,
                                             float *d_grad_tau,
                                             size_t rows, size_t V, size_t D,
                                             double c, double max_d2,
                                             double tau_min, double tau_max)
{
    __shared__ double sred[32];
    __shared__ double sc_cr, sc_cx, sc_cy, sc_gx, sc_coefx, sc_gy, sc_coefy, sc_skip;
    const double sqrtc = sqrt(c);
    const double inv_sqrtc = 1.0 / sqrtc;
    const double inv_sqrtd = 1.0 / sqrt((double)D);
    double dtau_block = 0.0;
    for (size_t t = blockIdx.x; t < rows; t += gridDim.x) {
        const float *x = xf + t * D;
        double nx2 = 0.0;
        for (size_t j = threadIdx.x; j < D; j += blockDim.x) {
            double xv = (double)x[j] * inv_sqrtd;
            nx2 += xv * xv;
        }
        nx2 = wubu_nd_geo_block_sum(nx2, sred);
        const double rx = sqrt(nx2);
        const double snx = sqrtc * rx;
        const double sx = (snx > 1e-6) ? (tanh(snx) / snx) : 1.0;
        const double npx = sx * sx * nx2;
        const double ux = sqrtc * rx;
        double gx = 1.0, dfacx = 0.0;
        if (rx >= 1e-8) {
            const double thx = tanh(ux);
            gx = thx / ux;
            const double sechx2 = 1.0 - thx * thx;
            dfacx = ((ux * sechx2 - thx) / (ux * ux)) * (sqrtc / rx);
        }
        double A = 1.0 - c * npx;
        if (A < 1e-12) A = 1e-12;
        const double tau = wubu_nd_geo_tau(tau_p, tau_min, tau_max);
        for (size_t v = 0; v < V; v++) {
            const float *y = emb + v * D;
            double ny2 = 0.0, dotxy = 0.0;
            for (size_t j = threadIdx.x; j < D; j += blockDim.x) {
                double yv = (double)y[j];
                ny2 += yv * yv;
                dotxy += (double)x[j] * inv_sqrtd * yv;
            }
            ny2 = wubu_nd_geo_block_sum(ny2, sred);
            dotxy = wubu_nd_geo_block_sum(dotxy, sred);
            const double ry = sqrt(ny2);
            const double sny = sqrtc * ry;
            const double sy = (sny > 1e-6) ? (tanh(sny) / sny) : 1.0;
            const double npy = sy * sy * ny2;
            double diff2 = 0.0;
            for (size_t j = threadIdx.x; j < D; j += blockDim.x) {
                double dj = sx * ((double)x[j] * inv_sqrtd) - sy * (double)y[j];
                diff2 += dj * dj;
            }
            diff2 = wubu_nd_geo_block_sum(diff2, sred);
            if (threadIdx.x == 0) {
                sc_skip = 1.0;
                double dz = (double)dlogits[t * V + v];
                double B = 1.0 - c * npy;
                if (B < 1e-12) B = 1e-12;
                double delta = 2.0 * c * diff2 / (A * B);
                if (dz != 0.0 && delta > 0.0 && isfinite(delta)) {
                    double dist = wubu_nd_geo_acosh1p(delta) * inv_sqrtc;
                    double d2 = dist * dist;
                    if (!isfinite(d2) || d2 > max_d2) {
                        /* Forward clamps the squared distance to max_d2: the
                         * logit -max_d2/tau still depends on tau exactly, so
                         * keep dtau while the positional gradient stays zero. */
                        dtau_block += dz * max_d2 / tau;
                    } else {
                        dtau_block += dz * d2 / tau;
                        /* d(dist)/d(delta) = 1/(sqrtc*sqrt(delta*(delta+2)));
                         * the acosh1p/sqrt ratio keeps the delta->0 limit exact. */
                        double ratio = (delta > 1e-12)
                                     ? wubu_nd_geo_acosh1p(delta) / sqrt(delta * (delta + 2.0))
                                     : 1.0;
                        double inv_denom = dz * (-2.0 * ratio) / (tau * c);
                        double cr = 4.0 * c * inv_denom / (A * B);
                        double cx = 2.0 * c * delta * inv_denom / A;
                        double cy = 2.0 * c * delta * inv_denom / B;
                        double dpx_s = sx * nx2;
                        double dpy_s = sy * dotxy;
                        double dot_gp_x = cr * (dpx_s - dpy_s) + cx * dpx_s;
                        double dot_ge_y = -cr * (sx * dotxy - sy * ny2) + cy * sy * ny2;
                        double gy = 1.0, dfacy = 0.0;
                        if (ry >= 1e-8) {
                            double uy = sqrtc * ry;
                            double thy = tanh(uy);
                            gy = thy / uy;
                            double sechy2 = 1.0 - thy * thy;
                            dfacy = ((uy * sechy2 - thy) / (uy * uy)) * (sqrtc / ry);
                        }
                        sc_cr = cr; sc_cx = cx; sc_cy = cy;
                        sc_gx = gx; sc_coefx = dfacx * dot_gp_x;
                        sc_gy = gy; sc_coefy = dfacy * dot_ge_y;
                        sc_skip = 0.0;
                    }
                }
            }
            __syncthreads();
            if (sc_skip == 0.0) {
                const double cr = sc_cr, cx = sc_cx, cy = sc_cy;
                for (size_t j = threadIdx.x; j < D; j += blockDim.x) {
                    double xt = (double)x[j] * inv_sqrtd;
                    double px = sx * xt;
                    double ey = sy * (double)y[j];
                    double du = px - ey;
                    double gp = cr * du + cx * px;
                    double ge = -cr * du + cy * ey;
                    double dx = (sc_gx * gp + sc_coefx * xt) * inv_sqrtd;
                    double de = sc_gy * ge + sc_coefy * (double)y[j];
                    atomicAdd(&d_dxf[t * D + j], (float)dx);
                    atomicAdd(&d_grad_emb[v * D + j], (float)de);
                }
            }
            __syncthreads();
        }
    }
    /* tau scalar gradient: t = exp(log_tau) clamped to [tau_min, tau_max];
     * the clamped regions contribute zero gradient. */
    const unsigned mask = 0xffffffffu;
    for (int off = 16; off > 0; off >>= 1)
        dtau_block += __shfl_down_sync(mask, dtau_block, off);
    const int lane = (int)threadIdx.x & 31;
    const int warp = (int)threadIdx.x >> 5;
    const int nwarps = ((int)blockDim.x + 31) >> 5;
    __shared__ double sred2[32];
    if (lane == 0) sred2[warp] = dtau_block;
    __syncthreads();
    if (warp == 0) {
        double tot = (lane < nwarps) ? sred2[lane] : 0.0;
        for (int off = 16; off > 0; off >>= 1)
            tot += __shfl_down_sync(mask, tot, off);
        if (lane == 0 && tot != 0.0) atomicAdd(d_grad_tau, (float)tot);
    }
}

/* --- Poincare-ball InfoNCE/SupCon auxiliary objective ---------------------
 * Mirrors ball_infonce_objective in src/wubu_model.c: anchors sampled every
 * `stride` rows of a window are lifted with exp_0^c(xf/sqrt(D)) and scored
 * with a temperature-scaled geodesic InfoNCE whose positive for anchor k is
 * anchor k+1.  Grid: B*K blocks (one block per window anchor); anchor K-1 has
 * no positive and is skipped.  Shared doubles: 32 reduction + 2*D + K. */
__global__ void wubu_t_ball_infonce_fwd_kernel(const float *__restrict__ xf,
                                               int T, int D, int stride, int K,
                                               double c, double tau, double scale,
                                               double *__restrict__ d_loss)
{
    extern __shared__ double sdat[];
    double *sred = sdat;
    double *sbi  = sdat + 32;
    double *sbj  = sdat + 32 + D;
    double *slog = sdat + 32 + 2 * D;
    const int tid = (int)threadIdx.x;
    const int nt = (int)blockDim.x;
    const size_t blk = (size_t)blockIdx.x;
    const size_t w = blk / (size_t)K;
    const int i = (int)(blk % (size_t)K);
    if (i + 1 >= K) return;
    const double sqrtc = sqrt(c);
    const double inv_sqrtc = 1.0 / sqrtc;
    const double inv_sqrtd = 1.0 / sqrt((double)D);
    const size_t row_i = w * (size_t)T + (size_t)i * (size_t)stride;
    double n2 = 0.0;
    for (int j = tid; j < D; j += nt) {
        double t = (double)xf[row_i * (size_t)D + (size_t)j] * inv_sqrtd;
        sbi[j] = t;
        n2 += t * t;
    }
    n2 = wubu_nd_geo_block_sum(n2, sred);
    const double sn = sqrtc * sqrt(n2);
    const double fac = (sn > 1e-6) ? (tanh(sn) / sn) : 1.0;
    for (int j = tid; j < D; j += nt) sbi[j] *= fac;
    const double xx = fac * fac * n2;
    __syncthreads();
    for (int j = 0; j < K; j++) {
        if (j == i) continue;
        const size_t row_j = w * (size_t)T + (size_t)j * (size_t)stride;
        double nj2 = 0.0;
        for (int k = tid; k < D; k += nt) {
            double t = (double)xf[row_j * (size_t)D + (size_t)k] * inv_sqrtd;
            sbj[k] = t;
            nj2 += t * t;
        }
        nj2 = wubu_nd_geo_block_sum(nj2, sred);
        const double snj = sqrtc * sqrt(nj2);
        const double facj = (snj > 1e-6) ? (tanh(snj) / snj) : 1.0;
        double diff2 = 0.0;
        for (int k = tid; k < D; k += nt) {
            double bj = sbj[k] * facj;
            sbj[k] = bj;
            double dk = sbi[k] - bj;
            diff2 += dk * dk;
        }
        diff2 = wubu_nd_geo_block_sum(diff2, sred);
        double A = 1.0 - c * xx; if (A < 1e-12) A = 1e-12;
        double B = 1.0 - c * facj * facj * nj2; if (B < 1e-12) B = 1e-12;
        double delta = 2.0 * c * diff2 / (A * B);
        if (!(delta > 0.0) || !isfinite(delta)) delta = 0.0;
        double dist = wubu_nd_geo_acosh1p(delta) * inv_sqrtc;
        if (tid == 0) slog[j] = -dist / tau;
        __syncthreads();
    }
    if (tid == 0) {
        double mx = -1e300;
        for (int j = 0; j < K; j++)
            if (j != i && slog[j] > mx) mx = slog[j];
        double zsum = 0.0;
        for (int j = 0; j < K; j++)
            if (j != i) zsum += exp(slog[j] - mx);
        double li = (mx + log(zsum)) - slog[i + 1];
        if (isfinite(li)) atomicAdd(d_loss, scale * li);
    }
}

/* Analytic backward through the InfoNCE softmax, the geodesic distance and
 * the origin exponential-map lift.  Shared doubles: 32 reduction + 5*D + K. */
__global__ void wubu_t_ball_infonce_bwd_kernel(const float *__restrict__ xf,
                                               float *__restrict__ d_dxf,
                                               int T, int D, int stride, int K,
                                               double c, double tau, double scale)
{
    extern __shared__ double sdat[];
    double *sred = sdat;
    double *sti  = sdat + 32;
    double *sbi  = sdat + 32 + D;
    double *stj  = sdat + 32 + 2 * D;
    double *sbj  = sdat + 32 + 3 * D;
    double *dbi  = sdat + 32 + 4 * D;
    double *slog = sdat + 32 + 5 * D;
    const int tid = (int)threadIdx.x;
    const int nt = (int)blockDim.x;
    const size_t blk = (size_t)blockIdx.x;
    const size_t w = blk / (size_t)K;
    const int i = (int)(blk % (size_t)K);
    if (i + 1 >= K) return;
    const double sqrtc = sqrt(c);
    const double inv_sqrtc = 1.0 / sqrtc;
    const double inv_sqrtd = 1.0 / sqrt((double)D);
    const size_t row_i = w * (size_t)T + (size_t)i * (size_t)stride;
    double n2i = 0.0;
    for (int j = tid; j < D; j += nt) {
        double t = (double)xf[row_i * (size_t)D + (size_t)j] * inv_sqrtd;
        sti[j] = t;
        sbi[j] = t;
        dbi[j] = 0.0;
        n2i += t * t;
    }
    n2i = wubu_nd_geo_block_sum(n2i, sred);
    const double sni = sqrtc * sqrt(n2i);
    const double faci = (sni > 1e-6) ? (tanh(sni) / sni) : 1.0;
    for (int j = tid; j < D; j += nt) sbi[j] *= faci;
    const double xx = faci * faci * n2i;
    __syncthreads();
    /* pass 1: logits for the softmax */
    for (int j = 0; j < K; j++) {
        if (j == i) continue;
        const size_t row_j = w * (size_t)T + (size_t)j * (size_t)stride;
        double nj2 = 0.0;
        for (int k = tid; k < D; k += nt) {
            double t = (double)xf[row_j * (size_t)D + (size_t)k] * inv_sqrtd;
            stj[k] = t;
            nj2 += t * t;
        }
        nj2 = wubu_nd_geo_block_sum(nj2, sred);
        const double snj = sqrtc * sqrt(nj2);
        const double facj = (snj > 1e-6) ? (tanh(snj) / snj) : 1.0;
        double diff2 = 0.0;
        for (int k = tid; k < D; k += nt) {
            double bj = stj[k] * facj;
            sbj[k] = bj;
            double dk = sbi[k] - bj;
            diff2 += dk * dk;
        }
        diff2 = wubu_nd_geo_block_sum(diff2, sred);
        double A = 1.0 - c * xx; if (A < 1e-12) A = 1e-12;
        double B = 1.0 - c * facj * facj * nj2; if (B < 1e-12) B = 1e-12;
        double delta = 2.0 * c * diff2 / (A * B);
        if (!(delta > 0.0) || !isfinite(delta)) delta = 0.0;
        double dist = wubu_nd_geo_acosh1p(delta) * inv_sqrtc;
        if (tid == 0) slog[j] = -dist / tau;
        __syncthreads();
    }
    if (tid == 0) {
        double mx = -1e300;
        for (int j = 0; j < K; j++)
            if (j != i && slog[j] > mx) mx = slog[j];
        double zsum = 0.0;
        for (int j = 0; j < K; j++)
            if (j != i) zsum += exp(slog[j] - mx);
        for (int j = 0; j < K; j++)
            slog[j] = (j == i || !(zsum > 0.0)) ? 0.0 : exp(slog[j] - mx) / zsum;
    }
    __syncthreads();
    /* pass 2: distance / lift gradients for every candidate */
    for (int j = 0; j < K; j++) {
        if (j == i) continue;
        const size_t row_j = w * (size_t)T + (size_t)j * (size_t)stride;
        double nj2 = 0.0;
        for (int k = tid; k < D; k += nt) {
            double t = (double)xf[row_j * (size_t)D + (size_t)k] * inv_sqrtd;
            stj[k] = t;
            nj2 += t * t;
        }
        nj2 = wubu_nd_geo_block_sum(nj2, sred);
        const double snj = sqrtc * sqrt(nj2);
        const double facj = (snj > 1e-6) ? (tanh(snj) / snj) : 1.0;
        double diff2 = 0.0;
        for (int k = tid; k < D; k += nt) {
            double bj = stj[k] * facj;
            sbj[k] = bj;
            double dk = sbi[k] - bj;
            diff2 += dk * dk;
        }
        diff2 = wubu_nd_geo_block_sum(diff2, sred);
        double A = 1.0 - c * xx; if (A < 1e-12) A = 1e-12;
        double B = 1.0 - c * facj * facj * nj2; if (B < 1e-12) B = 1e-12;
        double delta = 2.0 * c * diff2 / (A * B);
        if (!(delta > 1e-24) || !isfinite(delta)) continue;
        const double coef = -((slog[j] - (j == i + 1 ? 1.0 : 0.0)) / tau) * scale;
        const double sinh_b = sqrt(delta * (delta + 2.0));
        if (!(sinh_b > 1e-30) || !isfinite(sinh_b)) continue;
        const double inv_denom = coef / (sqrtc * sinh_b);
        const double cr = 4.0 * c * inv_denom / (A * B);
        const double cx = 2.0 * c * delta * inv_denom / A;
        const double cy = 2.0 * c * delta * inv_denom / B;
        double dot = 0.0;
        for (int k = tid; k < D; k += nt) {
            double d = sbi[k] - sbj[k];
            dbi[k] += cr * d + cx * sbi[k];
            double gbj = -cr * d + cy * sbj[k];
            sbj[k] = gbj;
            dot += gbj * stj[k];
        }
        dot = wubu_nd_geo_block_sum(dot, sred);
        double gsc, gcoef, gdcv;
        wubu_kmath_expmap0_bwd_coeff((float)c, (float)nj2, (float)dot,
                                     &gsc, &gcoef, &gdcv);
        for (int k = tid; k < D; k += nt) {
            double dv = wubu_kmath_bwd_elem(gsc, gcoef, sbj[k], stj[k]);
            if (dv != 0.0)
                atomicAdd(&d_dxf[row_j * (size_t)D + (size_t)k],
                          (float)(dv * inv_sqrtd));
        }
        __syncthreads();
    }
    double doti = 0.0;
    for (int k = tid; k < D; k += nt) doti += dbi[k] * sti[k];
    doti = wubu_nd_geo_block_sum(doti, sred);
    double gi, ci, dci;
    wubu_kmath_expmap0_bwd_coeff((float)c, (float)n2i, (float)doti, &gi, &ci, &dci);
    for (int k = tid; k < D; k += nt) {
        double dv = wubu_kmath_bwd_elem(gi, ci, dbi[k], sti[k]);
        if (dv != 0.0)
            atomicAdd(&d_dxf[row_i * (size_t)D + (size_t)k],
                      (float)(dv * inv_sqrtd));
    }
}

/* --- Muon (Nesterov momentum + Newton-Schulz quintic) -------------------- */
__global__ void wubu_t_muon_mom_kernel(const float *grad, float *muon_state,
                                       float *G, size_t n, double clip_scale,
                                       double beta, double *norm2_out)
{
    double s = 0.0;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         i < n; i += (size_t)gridDim.x * blockDim.x) {
        double g = (double)grad[i] * clip_scale;
        double buf = beta * (double)muon_state[i] + g;
        muon_state[i] = (float)buf;
        double nest = g + beta * buf;
        G[i] = (float)nest;
        s += nest * nest;
    }
    if (s != 0.0) atomicAdd(norm2_out, s);
}

__global__ void wubu_t_muon_scale_kernel(const float *G, float *X, size_t rows,
                                         size_t cols, int transposed,
                                         const double *inv_norm_dev)
{
    const double inv_norm = *inv_norm_dev;
    size_t total = rows * cols;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total; idx += (size_t)gridDim.x * blockDim.x) {
        size_t r = idx / cols;
        size_t c = idx % cols;
        double v = (double)G[r * cols + c] * inv_norm;
        if (transposed) X[c * rows + r] = (float)v;
        else            X[r * cols + c] = (float)v;
    }
}

/* Device-side norm prep for Muon: turns the momentum norm^2 into the
 * reciprocal normalisation and records a non-finite failure flag, so the host
 * never has to synchronise inside the per-matrix Newton-Schulz loop. */
__global__ void wubu_t_muon_prep_kernel(const double *norm2_in, double *inv_out,
                                        double *bad_out, double eps)
{
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    double n2 = *norm2_in;
    if (!isfinite(n2)) {
        *bad_out = 1.0;
        *inv_out = 0.0;
    } else if (n2 > 1e-30) {
        *inv_out = 1.0 / (sqrt(n2) + eps);
    } else {
        *inv_out = 0.0;
    }
}

__global__ void wubu_t_ns_resid_kernel(const float *A, size_t m, double *res2_out)
{
    double s = 0.0;
    size_t total = m * m;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total; idx += (size_t)gridDim.x * blockDim.x) {
        size_t i = idx / m;
        size_t j = idx % m;
        double d = (double)A[i * m + j] - ((i == j) ? 1.0 : 0.0);
        s += d * d;
    }
    if (s != 0.0) atomicAdd(res2_out, s);
}

__global__ void wubu_t_ns_b_kernel(const float *A, const float *A2, float *B,
                                   size_t mm, double b, double c)
{
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         i < mm; i += (size_t)gridDim.x * blockDim.x) {
        B[i] = (float)(b * (double)A[i] + c * (double)A2[i]);
    }
}

__global__ void wubu_t_ns_axpy_kernel(const float *X, float *X_new, size_t mn,
                                      double a)
{
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         i < mn; i += (size_t)gridDim.x * blockDim.x) {
        X_new[i] = (float)(a * (double)X[i] + (double)X_new[i]);
    }
}

__global__ void wubu_t_muon_apply_kernel(float *params, const float *G, size_t n,
                                         double scale, double wd_mul, int do_wd)
{
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         i < n; i += (size_t)gridDim.x * blockDim.x) {
        double p = (double)params[i];
        if (do_wd) p *= wd_mul;
        p -= scale * (double)G[i];
        params[i] = (float)p;
    }
}

__global__ void wubu_t_muon_store_kernel(const float *X, float *G, size_t rows,
                                         size_t cols, int transposed)
{
    size_t total = rows * cols;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total; idx += (size_t)gridDim.x * blockDim.x) {
        size_t r = idx / cols;
        size_t c = idx % cols;
        if (transposed) G[r * cols + c] = X[c * rows + r];
        else            G[r * cols + c] = X[r * cols + c];
    }
}

/* --- Ball attention device kernels --------------------------------------- */
#define WUBU_TRAIN_ATTN_MAX_SLOTS 80
#define WUBU_TRAIN_ATTN_MAX_DH    64

/* Two-point midpoint forward/backward in warp form: every lane holds one
 * element of the head slice (0 when lane >= DH) and reductions are warp
 * shuffles. Mirrors wubu_kmath_attn_midpoint_fwd/bwd_f32 exactly. */
static __device__ __forceinline__ float wubu_attn_midpoint_fwd2_warp(
    float c, float p0, float p1, float w0, float w1, float meps, float bound)
{
    float r2_0 = wubu_warp_sum_bcast(p0 * p0);
    float r2_1 = wubu_warp_sum_bcast(p1 * p1);
    float a0 = 1.0f - c * r2_0;
    if (a0 < meps) a0 = meps;
    float a1 = 1.0f - c * r2_1;
    if (a1 < meps) a1 = meps;
    float g0 = 2.0f / a0 - 1.0f;
    float g1 = 2.0f / a1 - 1.0f;
    float S = w0 * g0 + w1 * g1;
    if (fabsf(S) < 1e-12f) S = 1e-12f;
    float invS = 1.0f / S;
    float m = ((2.0f * w0 / a0) * p0 + (2.0f * w1 / a1) * p1) * invS;
    float k2 = wubu_warp_sum_bcast(m * m);
    float inside = 1.0f - c * k2;
    if (inside < 1e-12f) inside = 1e-12f;
    float denom = 1.0f + sqrtf(inside);
    float out = m / denom;
    float r2 = wubu_warp_sum_bcast(out * out);
    if (isfinite(r2)) {
        float qb = c * r2;
        if (qb > bound) out *= sqrtf(bound / qb);
    }
    return out;
}

static __device__ __forceinline__ float wubu_attn_midpoint_bwd2_warp(
    float c, float p0, float p1, float w0, float w1, float dm,
    float *d0j_out, float *d1j_out, float meps)
{
    float r2_0 = wubu_warp_sum_bcast(p0 * p0);
    float r2_1 = wubu_warp_sum_bcast(p1 * p1);
    float a0 = 1.0f - c * r2_0;
    if (a0 < meps) a0 = meps;
    float a1 = 1.0f - c * r2_1;
    if (a1 < meps) a1 = meps;
    float g0 = 2.0f / a0 - 1.0f;
    float g1 = 2.0f / a1 - 1.0f;
    float S = w0 * g0 + w1 * g1;
    if (fabsf(S) < 1e-12f) S = 1e-12f;
    float invS = 1.0f / S;
    float m = ((2.0f * w0 / a0) * p0 + (2.0f * w1 / a1) * p1) * invS;
    float k2 = wubu_warp_sum_bcast(m * m);
    float inside = 1.0f - c * k2;
    if (inside < 1e-12f) inside = 1e-12f;
    float rad = sqrtf(inside);
    float qm = 1.0f + rad;
    float gdotM = wubu_warp_sum_bcast(dm * m);
    float A = 1.0f / qm;
    float B = c / (qm * qm * (rad > 1e-12f ? rad : 1e-12f));
    float gj = A * dm + B * gdotM * m;
    float dc = gdotM * k2 / (2.0f * rad * qm * qm);
    float hdotM = wubu_warp_sum_bcast(gj * m);
    float hdotv0 = wubu_warp_sum_bcast(gj * p0);
    float diff0 = hdotv0 - hdotM;
    float vcoef0 = 4.0f * c * w0 / (a0 * a0);
    float acc0 = 2.0f * w0 / a0;
    *d0j_out = invS * (acc0 * gj + vcoef0 * diff0 * p0);
    dc += invS * (2.0f * w0 * r2_0 / (a0 * a0)) * diff0;
    float hdotv1 = wubu_warp_sum_bcast(gj * p1);
    float diff1 = hdotv1 - hdotM;
    float vcoef1 = 4.0f * c * w1 / (a1 * a1);
    float acc1 = 2.0f * w1 / a1;
    *d1j_out = invS * (acc1 * gj + vcoef1 * diff1 * p1);
    dc += invS * (2.0f * w1 * r2_1 / (a1 * a1)) * diff1;
    return dc;
}

__global__ void wubu_t_attn_lift_kernel(const float *U, float *out,
                                        size_t T, size_t H, size_t DH,
                                        float c, float tau, float bound,
                                        double *d_bn2)
{
    const size_t D = H * DH;
    const size_t total = T * H;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total; idx += (size_t)gridDim.x * blockDim.x) {
        size_t t = idx / H;
        size_t h = idx % H;
        size_t base = t * D + h * DH;
        float u[WUBU_TRAIN_ATTN_MAX_DH];
        if (DH > WUBU_TRAIN_ATTN_MAX_DH) return;
        for (size_t j = 0; j < DH; j++) u[j] = U[base + j];
        float p[WUBU_TRAIN_ATTN_MAX_DH];
        wubu_kmath_attn_lift_fwd_f32(c, tau, u, p, DH, bound);
        float pn2 = 0.0f;
        for (size_t j = 0; j < DH; j++) {
            out[base + j] = p[j];
            pn2 += p[j] * p[j];
        }
        if (d_bn2) wubu_t_atomic_max_double(d_bn2, (double)c * (double)pn2);
    }
}

__global__ void wubu_t_attn_nest_kernel(const float *k, const float *v,
                                        float *knest, float *vnest,
                                        size_t T, size_t W, size_t H, size_t DH,
                                        float c, float rho, float meps,
                                        float bound, double *d_bn2, size_t B)
{
    /* Two warps per (window, head): warp 0 builds the k nest, warp 1 the v
     * nest, each lane holding one head element (DH <= 32). The nest is a
     * recurrence over e, so time stays serial per head. */
    const size_t hd = blockIdx.x;
    if (hd >= B * H) return;
    const size_t h = hd % H;
    const size_t rowbase = (hd / H) * T * (H * DH);
    const size_t D = H * DH;
    if (T <= W) return;
    const size_t nnest = T - W;
    if (DH > 32u) {
        if (threadIdx.x != 0) return;
        for (size_t e = 0; e < nnest; e++) {
            size_t base = rowbase + e * D + h * DH;
            if (e == 0u) {
                for (size_t j = 0; j < DH; j++) {
                    knest[base + j] = k[rowbase + h * DH + j];
                    vnest[base + j] = v[rowbase + h * DH + j];
                }
            } else {
                const float *kpts[2] = { knest + rowbase + (e - 1u) * D + h * DH,
                                         k + rowbase + e * D + h * DH };
                const float *vpts[2] = { vnest + rowbase + (e - 1u) * D + h * DH,
                                         v + rowbase + e * D + h * DH };
                float w2[2] = { rho, 1.0f };
                wubu_kmath_attn_midpoint_fwd_f32(c, kpts, w2, 2, knest + base, DH,
                                                 meps, bound);
                wubu_kmath_attn_midpoint_fwd_f32(c, vpts, w2, 2, vnest + base, DH,
                                                 meps, bound);
            }
            if (d_bn2) {
                float kn2 = 0.0f, vn2 = 0.0f;
                for (size_t j = 0; j < DH; j++) {
                    kn2 += knest[base + j] * knest[base + j];
                    vn2 += vnest[base + j] * vnest[base + j];
                }
                wubu_t_atomic_max_double(d_bn2, (double)c * (double)kn2);
                wubu_t_atomic_max_double(d_bn2, (double)c * (double)vn2);
            }
        }
        return;
    }
    const int lane = (int)threadIdx.x & 31;
    const int wid = (int)threadIdx.x >> 5;
    if (wid > 1) return;
    const bool act = (lane < (int)DH);
    const float *src = (wid == 0) ? k : v;
    const float *prev_src = (wid == 0) ? knest : vnest;
    float *dst = (wid == 0) ? knest : vnest;
    for (size_t e = 0; e < nnest; e++) {
        size_t base = rowbase + e * D + h * DH;
        float val = 0.0f;
        if (e == 0u) {
            if (act) {
                val = src[rowbase + h * DH + lane];
                dst[base + lane] = val;
            }
        } else {
            const float *p0 = prev_src + rowbase + (e - 1u) * D + h * DH;
            const float *p1 = src + rowbase + e * D + h * DH;
            float v0 = act ? p0[lane] : 0.0f;
            float v1 = act ? p1[lane] : 0.0f;
            val = wubu_attn_midpoint_fwd2_warp(c, v0, v1, rho, 1.0f, meps, bound);
            if (act) dst[base + lane] = val;
        }
        if (d_bn2) {
            float n2 = wubu_warp_sum_bcast(val * val);
            if (lane == 0) wubu_t_atomic_max_double(d_bn2, (double)c * (double)n2);
        }
    }
}

__global__ void wubu_t_attn_mix_fwd_kernel(
    const float *q, const float *k, const float *v,
    const float *knest, const float *vnest, const float *log_beta,
    float *probs, float *y, size_t T, size_t W, size_t max_slots,
    size_t H, size_t DH, int use_nest, float c, float deps, float meps,
    float bound, float log_beta_limit, double *d_bn2, size_t seq,
    int agg_gyromid)
{
    const size_t D = H * DH;
    const size_t total = T * H;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total; idx += (size_t)gridDim.x * blockDim.x) {
        size_t t = idx / H;
        size_t h = idx % H;
        size_t tl = t % seq;
        size_t rowbase = t - tl;
        float lb = log_beta[h];
        if (lb > log_beta_limit) lb = log_beta_limit;
        if (lb < -log_beta_limit) lb = -log_beta_limit;
        float beta = expf(lb);

        const float *kp[WUBU_TRAIN_ATTN_MAX_SLOTS];
        const float *vp[WUBU_TRAIN_ATTN_MAX_SLOTS];
        int nslots = 0;
        if (tl < W) {
            for (size_t i = 0; i <= tl; i++) {
                kp[nslots] = k + (rowbase + i) * D + h * DH;
                vp[nslots] = v + (rowbase + i) * D + h * DH;
                nslots++;
            }
        } else if (use_nest) {
            kp[0] = knest + (rowbase + tl - W) * D + h * DH;
            vp[0] = vnest + (rowbase + tl - W) * D + h * DH;
            nslots = 1;
            for (size_t i = 1; i <= W; i++) {
                size_t s = rowbase + tl - W + i;
                kp[nslots] = k + s * D + h * DH;
                vp[nslots] = v + s * D + h * DH;
                nslots++;
            }
        } else {
            for (size_t i = 0; i < W; i++) {
                size_t s = rowbase + tl - W + 1u + i;
                kp[nslots] = k + s * D + h * DH;
                vp[nslots] = v + s * D + h * DH;
                nslots++;
            }
        }
        if (nslots <= 0) continue;

        const float *qt = q + t * D + h * DH;
        float scores[WUBU_TRAIN_ATTN_MAX_SLOTS];
        float mx = -1e30f;
        for (int i = 0; i < nslots; i++) {
            scores[i] = wubu_kmath_attn_geo_score_fwd_f32(c, beta, qt, kp[i], DH, deps);
            if (scores[i] > mx) mx = scores[i];
        }
        float sum = 0.0f;
        for (int i = 0; i < nslots; i++) {
            scores[i] = expf(scores[i] - mx);
            sum += scores[i];
        }
        if (!(sum > 0.0f) || !isfinite(sum)) {
            float uni = 1.0f / (float)nslots;
            for (int i = 0; i < nslots; i++) scores[i] = uni;
        } else {
            for (int i = 0; i < nslots; i++) scores[i] /= sum;
        }
        float *pstore = probs + (t * H + h) * max_slots;
        for (int i = 0; i < nslots; i++) pstore[i] = scores[i];

        float mP[WUBU_TRAIN_ATTN_MAX_DH];
        float yh[WUBU_TRAIN_ATTN_MAX_DH];
        if (agg_gyromid) {
            wubu_kmath_attn_midpoint_fwd_f32(c, vp, scores, nslots, mP, DH, meps, bound);
            wubu_kmath_logmap0_f32(c, mP, yh, DH);
        } else {
            /* Tangent control: weighted tangent-space average of log_0(v_i). */
            for (size_t j = 0; j < DH; j++) yh[j] = 0.0f;
            for (int i = 0; i < nslots; i++) {
                float u[WUBU_TRAIN_ATTN_MAX_DH];
                wubu_kmath_logmap0_f32(c, vp[i], u, DH);
                for (size_t j = 0; j < DH; j++) yh[j] += scores[i] * u[j];
            }
            wubu_kmath_expmap0_f32(c, yh, mP, DH);
        }
        float mn2 = 0.0f;
        for (size_t j = 0; j < DH; j++) mn2 += mP[j] * mP[j];
        if (d_bn2) wubu_t_atomic_max_double(d_bn2, (double)c * (double)mn2);
        for (size_t j = 0; j < DH; j++) y[t * D + h * DH + j] = yh[j];
    }
}

/* Causal ELU+1 linear attention (WuBuMath wubu_hyp_linear_attn kernel).
 * One block per (batch, head); blockDim threaded over the head width.
 * KV state [DH*DH], Z state [DH], per-token normalizer Den [rows*H].
 * phi(x) = elu(x)+1 = (x > 0) ? x+1 : exp(x). */
__global__ void wubu_t_linattn_fwd_kernel(
    const float *Q, const float *K, const float *V,
    float *Den, float *Y,
    int T, int H, int DH, float eps, int B)
{
    const int bh = (int)blockIdx.x;
    const int b = bh / H;
    const int h = bh % H;
    extern __shared__ float smem[];
    float *KV  = smem;
    float *Z   = KV + DH * DH;
    float *red = Z + DH;
    const int tid = (int)threadIdx.x;
    const int nt  = (int)blockDim.x;
    const int D = H * DH;
    for (int i = tid; i < DH * DH; i += nt) KV[i] = 0.0f;
    for (int i = tid; i < DH; i += nt) Z[i] = 0.0f;
    __syncthreads();
    for (int t = 0; t < T; t++) {
        const size_t row = (size_t)b * (size_t)T + (size_t)t;
        const size_t base = row * (size_t)D + (size_t)h * (size_t)DH;
        for (int i = tid; i < DH; i += nt) {
            const float kv = K[base + (size_t)i];
            const float kf = (kv > 0.0f) ? (kv + 1.0f) : expf(kv);
            Z[i] += kf;
            for (int j = 0; j < DH; j++)
                KV[i * DH + j] += kf * V[base + (size_t)j];
        }
        __syncthreads();
        float lden = 0.0f;
        for (int i = tid; i < DH; i += nt) {
            const float qv = Q[base + (size_t)i];
            const float qf = (qv > 0.0f) ? (qv + 1.0f) : expf(qv);
            lden += qf * Z[i];
        }
        const float dsum = wubu_block_sum(lden, red, tid, nt) + eps;
        if (tid == 0) Den[row * (size_t)H + (size_t)h] = dsum;
        for (int j = tid; j < DH; j += nt) {
            float acc = 0.0f;
            for (int i = 0; i < DH; i++) {
                const float qv = Q[base + (size_t)i];
                const float qf = (qv > 0.0f) ? (qv + 1.0f) : expf(qv);
                acc += qf * KV[i * DH + j];
            }
            Y[base + (size_t)j] = acc / dsum;
        }
        __syncthreads();
    }
}

/* Analytic backward: forward state pass for dq then reverse state pass for
 * dk/dv. Shared: KV[DH*DH], Z[DH], Bm[DH*DH], cv[DH], dn[DH], qf[DH], red[nt]. */
__global__ void wubu_t_linattn_bwd_kernel(
    const float *Q, const float *K, const float *V,
    const float *Y, const float *Den, const float *DY,
    float *DQ, float *DK, float *DV,
    int T, int H, int DH, int B)
{
    const int bh = (int)blockIdx.x;
    const int b = bh / H;
    const int h = bh % H;
    extern __shared__ float smem[];
    float *KV  = smem;
    float *Z   = KV + DH * DH;
    float *Bm  = Z + DH;
    float *cv  = Bm + DH * DH;
    float *dn  = cv + DH;
    float *qf  = dn + DH;
    float *red = qf + DH;
    const int tid = (int)threadIdx.x;
    const int nt  = (int)blockDim.x;
    const int D = H * DH;
    for (int i = tid; i < DH * DH; i += nt) KV[i] = 0.0f;
    for (int i = tid; i < DH; i += nt) Z[i] = 0.0f;
    __syncthreads();
    /* Pass 1: forward state pass accumulates dq. */
    for (int t = 0; t < T; t++) {
        const size_t row = (size_t)b * (size_t)T + (size_t)t;
        const size_t base = row * (size_t)D + (size_t)h * (size_t)DH;
        const float r = 1.0f / Den[row * (size_t)H + (size_t)h];
        float dDl = 0.0f;
        for (int j = tid; j < DH; j += nt) {
            const float dyv = DY[base + (size_t)j];
            dn[j] = dyv * r;
            dDl -= dyv * Y[base + (size_t)j] * r;
        }
        const float dD = wubu_block_sum(dDl, red, tid, nt);
        for (int i = tid; i < DH; i += nt) {
            const float kv = K[base + (size_t)i];
            const float kf = (kv > 0.0f) ? (kv + 1.0f) : expf(kv);
            Z[i] += kf;
            for (int j = 0; j < DH; j++)
                KV[i * DH + j] += kf * V[base + (size_t)j];
        }
        __syncthreads();
        for (int i = tid; i < DH; i += nt) {
            float dqf = Z[i] * dD;
            for (int j = 0; j < DH; j++) dqf += KV[i * DH + j] * dn[j];
            const float qv = Q[base + (size_t)i];
            const float dphi = (qv > 0.0f) ? 1.0f : expf(qv);
            DQ[base + (size_t)i] = dqf * dphi;
        }
        __syncthreads();
    }
    /* Pass 2: reverse recurrence B_s = sum_{t>=s} phi(q_t) outer dN_t. */
    for (int i = tid; i < DH * DH; i += nt) Bm[i] = 0.0f;
    for (int i = tid; i < DH; i += nt) cv[i] = 0.0f;
    __syncthreads();
    for (int t = T - 1; t >= 0; t--) {
        const size_t row = (size_t)b * (size_t)T + (size_t)t;
        const size_t base = row * (size_t)D + (size_t)h * (size_t)DH;
        const float r = 1.0f / Den[row * (size_t)H + (size_t)h];
        float dDl = 0.0f;
        for (int j = tid; j < DH; j += nt) {
            const float dyv = DY[base + (size_t)j];
            dn[j] = dyv * r;
            dDl -= dyv * Y[base + (size_t)j] * r;
        }
        const float dD = wubu_block_sum(dDl, red, tid, nt);
        for (int i = tid; i < DH; i += nt) {
            const float qv = Q[base + (size_t)i];
            qf[i] = (qv > 0.0f) ? (qv + 1.0f) : expf(qv);
            cv[i] += qf[i] * dD;
            for (int j = 0; j < DH; j++)
                Bm[i * DH + j] += qf[i] * dn[j];
        }
        __syncthreads();
        for (int i = tid; i < DH; i += nt) {
            float dkf = cv[i];
            for (int j = 0; j < DH; j++)
                dkf += Bm[i * DH + j] * V[base + (size_t)j];
            const float kv = K[base + (size_t)i];
            const float dphi = (kv > 0.0f) ? 1.0f : expf(kv);
            DK[base + (size_t)i] = dkf * dphi;
        }
        for (int j = tid; j < DH; j += nt) {
            float dvf = 0.0f;
            for (int i = 0; i < DH; i++) {
                const float kv = K[base + (size_t)i];
                const float kf = (kv > 0.0f) ? (kv + 1.0f) : expf(kv);
                dvf += Bm[i * DH + j] * kf;
            }
            DV[base + (size_t)j] = dvf;
        }
        __syncthreads();
    }
}

/* Attention entropy collapse guard reduction (WuBuMath attnentropy /
 * attnfrobenius invariants). Per query row: H = -sum_i p_i log p_i (uniform =
 * log N, one-hot = 0) and Frobenius uniformity sum_i (p_i - 1/N)^2 (0 at
 * uniform). One block per head; stats[h*5 + {0..4}] = {sum H, sum frob,
 * collapse rows, rows, hinge sum}. The hinge penalty weight * mean(floor - H)+
 * is atomically added to the loss scalar. */
__global__ void wubu_t_attn_entropy_reduce_kernel(
    const float *probs, size_t total_rows, size_t W, size_t max_slots,
    size_t H, size_t seq, int use_nest, float floor, float weight,
    double *stats, double *d_loss)
{
    const size_t h = (size_t)blockIdx.x;
    if (h >= H) return;
    const int tid = (int)threadIdx.x;
    const int nthreads = (int)blockDim.x;
    __shared__ double sH[128];
    __shared__ double sF[128];
    __shared__ double sC[128];
    __shared__ double sP[128];
    __shared__ double sR[128];
    double accH = 0.0, accF = 0.0, accC = 0.0, accP = 0.0, accR = 0.0;
    for (size_t t = (size_t)tid; t < total_rows; t += (size_t)nthreads) {
        size_t tl = t % seq;
        int nslots;
        if (tl < W) nslots = (int)tl + 1;
        else if (use_nest) nslots = (int)W + 1;
        else nslots = (int)W;
        if (nslots <= 1) continue;
        const float *prow = probs + (t * H + h) * max_slots;
        double Hrow = 0.0, frow = 0.0;
        double inv_n = 1.0 / (double)nslots;
        for (int i = 0; i < nslots; i++) {
            double pi = (double)prow[i];
            if (pi > 1e-30) Hrow -= pi * log(pi);
            double dev = pi - inv_n;
            frow += dev * dev;
        }
        accH += Hrow;
        accF += frow;
        accR += 1.0;
        if (Hrow < (double)floor) {
            accC += 1.0;
            accP += (double)floor - Hrow;
        }
    }
    sH[tid] = accH; sF[tid] = accF; sC[tid] = accC; sP[tid] = accP; sR[tid] = accR;
    __syncthreads();
    for (int off = nthreads / 2; off > 0; off >>= 1) {
        if (tid < off) {
            sH[tid] += sH[tid + off];
            sF[tid] += sF[tid + off];
            sC[tid] += sC[tid + off];
            sP[tid] += sP[tid + off];
            sR[tid] += sR[tid + off];
        }
        __syncthreads();
    }
    if (tid == 0) {
        double *sh = stats + h * 5u;
        atomicAdd(sh + 0, sH[0]);
        atomicAdd(sh + 1, sF[0]);
        atomicAdd(sh + 2, sC[0]);
        atomicAdd(sh + 3, sR[0]);
        atomicAdd(sh + 4, sP[0]);
        if (weight > 0.0f && total_rows > 0u && H > 0u) {
            /* mean over every (t,h) row, matching the backward gradient scale */
            double denom = (double)total_rows * (double)H;
            if (denom > 0.0) atomicAdd(d_loss, (double)weight * sP[0] / denom);
        }
    }
}

/* sigmaReparam spectral cap (WuBuMath specnorm power iteration). One thread
 * estimates sigma(W) for a square float matrix by power iteration and writes
 * scale = min(1, sigma_cap / sigma) so the caller can rescale W in place after
 * the optimizer step (Zhai et al., arXiv:2303.06296). The two work vectors
 * live in device scratch (v: cols floats, u: rows floats) rather than dynamic
 * shared memory, so this works for any D without the 48 KB per-block limit. */
__global__ void wubu_t_specnorm_kernel(const float *W, int rows, int cols,
                                       int iters, float sigma_cap,
                                       unsigned int seed, float *v, float *u,
                                       float *out_scale)
{
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    unsigned int s = seed;
    double vn2 = 0.0;
    for (int j = 0; j < cols; j++) {
        s = s * 1103515245u + 12345u;
        v[j] = (float)((double)((s >> 16) % 2000u) / 1000.0 - 1.0);
        vn2 += (double)v[j] * (double)v[j];
    }
    double vn = sqrt(vn2);
    if (vn < 1e-12) { *out_scale = 1.0f; return; }
    for (int j = 0; j < cols; j++) v[j] = (float)((double)v[j] / vn);
    double sigma = 0.0;
    for (int it = 0; it < iters; it++) {
        double un2 = 0.0;
        for (int i = 0; i < rows; i++) {
            const float *wi = W + (size_t)i * (size_t)cols;
            double acc = 0.0;
            for (int j = 0; j < cols; j++) acc += (double)wi[j] * (double)v[j];
            u[i] = (float)acc;
            un2 += acc * acc;
        }
        sigma = sqrt(un2);
        if (sigma < 1e-18) break;
        for (int i = 0; i < rows; i++) u[i] = (float)((double)u[i] / sigma);
        double n2 = 0.0;
        for (int j = 0; j < cols; j++) {
            double acc = 0.0;
            for (int i = 0; i < rows; i++)
                acc += (double)W[(size_t)i * (size_t)cols + j] * (double)u[i];
            v[j] = (float)acc;
            n2 += acc * acc;
        }
        double nv = sqrt(n2);
        if (nv < 1e-18) { sigma = 0.0; break; }
        for (int j = 0; j < cols; j++) v[j] = (float)((double)v[j] / nv);
    }
    float sc = 1.0f;
    if (sigma > (double)sigma_cap && sigma > 1e-10)
        sc = (float)((double)sigma_cap / sigma);
    *out_scale = sc;
}

/* Reads the scale from device memory written by wubu_t_specnorm_kernel, so the
 * hot path never needs a device-to-host copy per (layer, q/k) matrix. */
__global__ void wubu_t_scale_matrix_kernel(float *W, size_t n,
                                           const float *scale_p)
{
    const float scale = *scale_p;
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) W[i] *= scale;
}

/* --- Causal windowed-graph multi-hop attention ------------------------- */
__global__ void wubu_t_multihop_fwd_kernel(const float *x, float *out,
                                           size_t rows, size_t T, size_t D,
                                           uint32_t hops, uint32_t window,
                                           double tau, double geo, double limit)
{
    const size_t row = blockIdx.x;
    if (row >= rows) return;
    const size_t t = row % T;
    const size_t row0 = row - t;
    size_t reach = (size_t)hops * (size_t)window;
    if (reach > t) reach = t;
    const size_t j0 = t - reach;
    const size_t n = reach + 1u;
    extern __shared__ double sm[];
    double *p = sm;
    double *yp = p + n;
    double *sred = yp + D;
    if (threadIdx.x == 0) {
        double mx = -INFINITY;
        for (size_t k = 0; k < n; k++) {
            const size_t j = j0 + k;
            double diff2 = 0.0;
            for (size_t d = 0; d < D; d++) {
                double v = (double)x[row * D + d] - (double)x[(row0 + j) * D + d];
                diff2 += v * v;
            }
            size_t dist = (t > j) ? (t - j) : (j - t);
            double hop = (dist == 0u) ? 0.0
                : (double)((dist + (size_t)window - 1u) / (size_t)window);
            p[k] = -hop / tau - geo * diff2;
            if (p[k] > mx) mx = p[k];
        }
        double sum = 0.0;
        for (size_t k = 0; k < n; k++) {
            p[k] = exp(p[k] - mx);
            sum += p[k];
        }
        if (!(sum > 0.0) || !isfinite(sum)) {
            for (size_t k = 0; k < n; k++) p[k] = 0.0;
            p[t - j0] = 1.0;
        } else {
            for (size_t k = 0; k < n; k++) p[k] /= sum;
        }
    }
    __syncthreads();
    double n2_local = 0.0;
    for (size_t d = threadIdx.x; d < D; d += blockDim.x) {
        double y = 0.0;
        for (size_t k = 0; k < n; k++)
            y += p[k] * (double)x[(row0 + j0 + k) * D + d];
        yp[d] = y;
        n2_local += y * y;
    }
    double n2 = wubu_t_block_sum(n2_local, sred);
    double sc = 1.0;
    if (limit > 0.0 && sqrt(n2) > limit) sc = (0.999 * limit) / sqrt(n2);
    for (size_t d = threadIdx.x; d < D; d += blockDim.x)
        out[row * D + d] = (float)(yp[d] * sc);
}

__global__ void wubu_t_multihop_bwd_kernel(const float *x, const float *dout,
                                           float *dx, size_t rows, size_t T,
                                           size_t D, uint32_t hops, uint32_t window,
                                           double tau, double geo, double limit)
{
    const size_t row = blockIdx.x;
    if (row >= rows) return;
    const size_t t = row % T;
    const size_t row0 = row - t;
    size_t reach = (size_t)hops * (size_t)window;
    if (reach > t) reach = t;
    const size_t j0 = t - reach;
    const size_t n = reach + 1u;
    extern __shared__ double sm[];
    double *p = sm;
    double *yp = p + n;
    double *dot = yp + D;
    double *dy = dot + n;
    double *sred = dy + D;

    if (threadIdx.x == 0) {
        double mx = -INFINITY;
        for (size_t k = 0; k < n; k++) {
            const size_t j = j0 + k;
            double diff2 = 0.0;
            for (size_t d = 0; d < D; d++) {
                double v = (double)x[row * D + d] - (double)x[(row0 + j) * D + d];
                diff2 += v * v;
            }
            size_t dist = (t > j) ? (t - j) : (j - t);
            double hop = (dist == 0u) ? 0.0
                : (double)((dist + (size_t)window - 1u) / (size_t)window);
            p[k] = -hop / tau - geo * diff2;
            if (p[k] > mx) mx = p[k];
        }
        double sum = 0.0;
        for (size_t k = 0; k < n; k++) {
            p[k] = exp(p[k] - mx);
            sum += p[k];
        }
        if (!(sum > 0.0) || !isfinite(sum)) {
            for (size_t k = 0; k < n; k++) p[k] = 0.0;
            p[t - j0] = 1.0;
        } else {
            for (size_t k = 0; k < n; k++) p[k] /= sum;
        }
    }
    __syncthreads();
    double n2_local = 0.0;
    for (size_t d = threadIdx.x; d < D; d += blockDim.x) {
        double y = 0.0;
        for (size_t k = 0; k < n; k++)
            y += p[k] * (double)x[(row0 + j0 + k) * D + d];
        yp[d] = y;
        n2_local += y * y;
    }
    double n2 = wubu_t_block_sum(n2_local, sred);
    double r = sqrt(n2);
    double sc = wubu_kmath_ball_contract_scale(r, limit);
    double udot = 0.0;
    for (size_t d = threadIdx.x; d < D; d += blockDim.x)
        udot += (r > 0.0 ? yp[d] / r : 0.0) * (double)dout[row * D + d];
    udot = wubu_t_block_sum(udot, sred);
    for (size_t d = threadIdx.x; d < D; d += blockDim.x) {
        dy[d] = wubu_kmath_ball_contract_bwd((double)dout[row * D + d],
                                             yp[d], r, udot, sc);
    }
    for (size_t k = threadIdx.x; k < n; k += blockDim.x) dot[k] = 0.0;
    __syncthreads();
    for (size_t d = threadIdx.x; d < D; d += blockDim.x) {
        double yd = dy[d];
        for (size_t k = 0; k < n; k++)
            atomicAdd(&dot[k], yd * (double)x[(row0 + j0 + k) * D + d]);
    }
    __syncthreads();
    double expected = 0.0;
    for (size_t k = 0; k < n; k++) expected += p[k] * dot[k];
    for (size_t d = threadIdx.x; d < D; d += blockDim.x) {
        double yd = dy[d];
        for (size_t k = 0; k < n; k++) {
            const size_t j = j0 + k;
            const size_t src = (row0 + j) * D + d;
            atomicAdd(&dx[src], (float)(p[k] * yd));
            if (j == t || geo == 0.0) continue;
            double ds = p[k] * (dot[k] - expected);
            double delta = (double)x[row * D + d] - (double)x[src];
            double g = 2.0 * geo * delta * ds;
            atomicAdd(&dx[row * D + d], (float)(-g));
            atomicAdd(&dx[src], (float)g);
        }
    }
}

__global__ void wubu_t_attn_row_bwd_kernel(
    const float *q, const float *k, const float *v,
    const float *knest, const float *vnest,
    const float *probs, const float *y, const float *dy,
    const float *log_beta, float *dq, float *dk, float *dv,
    float *dkN, float *dvN,
    double *dbeta, double *dch, size_t T, size_t W, size_t max_slots,
    size_t H, size_t DH, int use_nest, float c, float deps, float meps,
    float log_beta_limit, size_t B, int use_smem, int agg_gyromid,
    float ent_floor, float ent_scale)
{
    /* One block per (window, head); one thread per time step. The sliding
     * window row backward has no time recurrence, so all T steps run in
     * parallel. Window-overlapping k/v slot sums land in per-block shared
     * memory when it fits (else global atomics); dch/dbeta are block-reduced
     * and added atomically across windows. */
    const size_t hd = blockIdx.x;
    if (hd >= B * H) return;
    if (DH > WUBU_TRAIN_ATTN_MAX_DH) return;
    const size_t h = hd % H;
    const size_t row0 = (hd / H) * T;
    const size_t D = H * DH;
    float lb = log_beta[h];
    if (lb > log_beta_limit) lb = log_beta_limit;
    if (lb < -log_beta_limit) lb = -log_beta_limit;
    const float beta = expf(lb);

    extern __shared__ float smem[];
    float *s_dk = smem;
    float *s_dv = smem + T * DH;
    __shared__ double s_red_dch[32];
    __shared__ double s_red_dbeta[32];

    if (use_smem) {
        const size_t nsm = 2u * T * DH;
        for (size_t i = threadIdx.x; i < nsm; i += blockDim.x) smem[i] = 0.0f;
        __syncthreads();
    }

    double dch_acc = 0.0, dbeta_acc = 0.0;
    for (size_t t = threadIdx.x; t < T; t += blockDim.x) {
        const float *kp[WUBU_TRAIN_ATTN_MAX_SLOTS];
        const float *vp[WUBU_TRAIN_ATTN_MAX_SLOTS];
        int sslot[WUBU_TRAIN_ATTN_MAX_SLOTS];
        int nslots = 0;
        if (t < W) {
            for (size_t i = 0; i <= t; i++) {
                size_t s = row0 + i;
                kp[nslots] = k + s * D + h * DH;
                vp[nslots] = v + s * D + h * DH;
                sslot[nslots] = (int)i;
                nslots++;
            }
        } else if (use_nest) {
            kp[0] = knest + (row0 + t - W) * D + h * DH;
            vp[0] = vnest + (row0 + t - W) * D + h * DH;
            sslot[0] = -1;
            nslots = 1;
            for (size_t i = 1; i <= W; i++) {
                size_t s = row0 + t - W + i;
                kp[nslots] = k + s * D + h * DH;
                vp[nslots] = v + s * D + h * DH;
                sslot[nslots] = (int)(t - W + i);
                nslots++;
            }
        } else {
            for (size_t i = 0; i < W; i++) {
                size_t s = row0 + t - W + 1u + i;
                kp[nslots] = k + s * D + h * DH;
                vp[nslots] = v + s * D + h * DH;
                sslot[nslots] = (int)(t - W + 1u + i);
                nslots++;
            }
        }
        if (nslots <= 0) continue;

        const size_t gt = row0 + t;
        const float *qt = q + gt * D + h * DH;
        float dyt[WUBU_TRAIN_ATTN_MAX_DH];
        for (size_t j = 0; j < DH; j++) dyt[j] = dy[gt * D + h * DH + j];
        const float *pstore = probs + (gt * H + h) * max_slots;
        float pw[WUBU_TRAIN_ATTN_MAX_SLOTS];
        for (int i = 0; i < nslots; i++) pw[i] = pstore[i];

        int ent_row_on = (ent_scale > 0.0f) ? 1 : 0;
        float ent_H = 0.0f;
        if (ent_row_on) {
            for (int i = 0; i < nslots; i++) {
                float pi = pw[i];
                if (pi > 1e-30f) ent_H -= pi * logf(pi);
            }
            if (!(ent_H < ent_floor)) ent_row_on = 0;
        }

        float dp[WUBU_TRAIN_ATTN_MAX_SLOTS];
        for (int i = 0; i < nslots; i++) dp[i] = 0.0f;
        if (agg_gyromid) {
            float ytmp[WUBU_TRAIN_ATTN_MAX_DH];
            float mP[WUBU_TRAIN_ATTN_MAX_DH];
            for (size_t j = 0; j < DH; j++)
                ytmp[j] = y[gt * D + h * DH + j];
            wubu_kmath_expmap0_f32(c, ytmp, mP, DH);

            float dmP[WUBU_TRAIN_ATTN_MAX_DH];
            float dc_log = 0.0f;
            wubu_kmath_logmap0_bwd_f32(c, mP, dyt, dmP, &dc_log, DH);
            dch_acc += (double)dc_log;

            /* Midpoint backward (same math as wubu_kmath_attn_midpoint_bwd_f32)
             * writing the per-slot dv sums into shared memory. */
            float mK[WUBU_TRAIN_ATTN_MAX_DH], gK[WUBU_TRAIN_ATTN_MAX_DH];
            for (size_t j = 0; j < DH; j++) mK[j] = 0.0f;
            float S = 0.0f;
            for (int i = 0; i < nslots; i++) {
                const float *p = vp[i];
                float r2 = wubu_kmath_norm2_f32(p, DH);
                float a = 1.0f - c * r2;
                if (a < meps) a = meps;
                float gamma = 2.0f / a - 1.0f;
                float wi = pw[i];
                S += wi * gamma;
                float scale = 2.0f * wi / a;
                for (size_t j = 0; j < DH; j++) mK[j] += scale * p[j];
            }
            if (fabsf(S) < 1e-12f) S = 1e-12f;
            float invS = 1.0f / S;
            for (size_t j = 0; j < DH; j++) mK[j] *= invS;
            float k2 = wubu_kmath_norm2_f32(mK, DH);
            float inside = 1.0f - c * k2;
            if (inside < 1e-12f) inside = 1e-12f;
            float rad = sqrtf(inside);
            float qm = 1.0f + rad;
            float gdotM = wubu_kmath_dot_f32(dmP, mK, DH);
            float A = 1.0f / qm;
            float B = c / (qm * qm * (rad > 1e-12f ? rad : 1e-12f));
            for (size_t j = 0; j < DH; j++) gK[j] = A * dmP[j] + B * gdotM * mK[j];
            dch_acc += (double)(gdotM * k2 / (2.0f * rad * qm * qm));

            float hdotM = wubu_kmath_dot_f32(gK, mK, DH);
            for (int i = 0; i < nslots; i++) {
                const float *p = vp[i];
                float r2 = wubu_kmath_norm2_f32(p, DH);
                float a = 1.0f - c * r2;
                if (a < meps) a = meps;
                float gamma = 2.0f / a - 1.0f;
                float wi = pw[i];
                float hdotv = wubu_kmath_dot_f32(gK, p, DH);
                float diff = hdotv - hdotM;
                float tcoef = 0.0f;
                for (size_t j = 0; j < DH; j++)
                    tcoef += gK[j] * ((2.0f / a) * p[j] - gamma * mK[j]);
                dp[i] = tcoef * invS;
                float vcoef = 4.0f * c * wi / (a * a);
                float acc_coef = 2.0f * wi / a;
                dch_acc += (double)(invS * (2.0f * wi * r2 / (a * a)) * diff);
                if (sslot[i] >= 0) {
                    for (size_t j = 0; j < DH; j++) {
                        float val = invS * (acc_coef * gK[j] + vcoef * diff * p[j]);
                        if (use_smem)
                            atomicAdd(&s_dv[(size_t)sslot[i] * DH + j], val);
                        else
                            atomicAdd(&dv[(row0 + (size_t)sslot[i]) * D + h * DH + j], val);
                    }
                } else {
                    for (size_t j = 0; j < DH; j++) {
                        float val = invS * (acc_coef * gK[j] + vcoef * diff * p[j]);
                        dvN[(row0 + t - W) * D + h * DH + j] += val;
                    }
                }
            }
        } else {
            /* Tangent control backward: dv_i = w_i * dlog_0(v_i)^T dy. */
            for (int i = 0; i < nslots; i++) {
                float u[WUBU_TRAIN_ATTN_MAX_DH];
                float du[WUBU_TRAIN_ATTN_MAX_DH];
                float dc_log = 0.0f;
                wubu_kmath_logmap0_f32(c, vp[i], u, DH);
                dp[i] = wubu_kmath_dot_f32(dyt, u, DH);
                wubu_kmath_logmap0_bwd_f32(c, vp[i], dyt, du, &dc_log, DH);
                dch_acc += (double)(pw[i] * dc_log);
                if (sslot[i] >= 0) {
                    for (size_t j = 0; j < DH; j++) {
                        float val = pw[i] * du[j];
                        if (use_smem)
                            atomicAdd(&s_dv[(size_t)sslot[i] * DH + j], val);
                        else
                            atomicAdd(&dv[(row0 + (size_t)sslot[i]) * D + h * DH + j], val);
                    }
                } else {
                    for (size_t j = 0; j < DH; j++)
                        dvN[(row0 + t - W) * D + h * DH + j] += pw[i] * du[j];
                }
            }
        }

        float sum_pdp = 0.0f;
        for (int i = 0; i < nslots; i++) sum_pdp += pw[i] * dp[i];
        float dqt[WUBU_TRAIN_ATTN_MAX_DH];
        for (size_t j = 0; j < DH; j++) dqt[j] = 0.0f;
        for (int i = 0; i < nslots; i++) {
            float ds = pw[i] * (dp[i] - sum_pdp);
            if (ent_row_on) {
                float pi = pw[i];
                ds += ent_scale * pi * (logf(pi > 1e-30f ? pi : 1e-30f) + ent_H);
            }
            float dbeta_h = 0.0f;
            float dc_s = 0.0f;
            float dktmp[WUBU_TRAIN_ATTN_MAX_DH];
            for (size_t j = 0; j < DH; j++) dktmp[j] = 0.0f;
            wubu_kmath_attn_geo_score_bwd_f32(c, beta, qt, kp[i], DH, ds, dqt,
                                              dktmp, &dc_s, &dbeta_h, deps);
            dch_acc += (double)dc_s;
            dbeta_acc += (double)dbeta_h;
            if (sslot[i] >= 0) {
                for (size_t j = 0; j < DH; j++) {
                    if (use_smem)
                        atomicAdd(&s_dk[(size_t)sslot[i] * DH + j], dktmp[j]);
                    else
                        atomicAdd(&dk[(row0 + (size_t)sslot[i]) * D + h * DH + j], dktmp[j]);
                }
            } else {
                for (size_t j = 0; j < DH; j++)
                    dkN[(row0 + t - W) * D + h * DH + j] += dktmp[j];
            }
        }
        for (size_t j = 0; j < DH; j++) dq[gt * D + h * DH + j] += dqt[j];
    }

    __syncthreads();
    if (use_smem) {
        const size_t nsm = 2u * T * DH;
        for (size_t i = threadIdx.x; i < nsm; i += blockDim.x) {
            size_t slot = i % (T * DH);
            size_t j = slot % DH;
            size_t row = slot / DH;
            size_t gidx = (row0 + row) * D + h * DH + j;
            if (i < T * DH) dk[gidx] = s_dk[i];
            else dv[gidx] = s_dv[i - T * DH];
        }
    }

    /* Block reduction for the per-head curvature and beta gradients. */
    unsigned int mask = 0xffffffffu;
    for (int off = 16; off > 0; off >>= 1) {
        dch_acc += __shfl_down_sync(mask, dch_acc, off);
        dbeta_acc += __shfl_down_sync(mask, dbeta_acc, off);
    }
    const int lane = (int)threadIdx.x & 31;
    const int warp = (int)threadIdx.x >> 5;
    const int nwarps = ((int)blockDim.x + 31) >> 5;
    if (lane == 0) {
        s_red_dch[warp] = dch_acc;
        s_red_dbeta[warp] = dbeta_acc;
    }
    __syncthreads();
    if (warp == 0) {
        dch_acc = (lane < nwarps) ? s_red_dch[lane] : 0.0;
        dbeta_acc = (lane < nwarps) ? s_red_dbeta[lane] : 0.0;
        for (int off = 16; off > 0; off >>= 1) {
            dch_acc += __shfl_down_sync(mask, dch_acc, off);
            dbeta_acc += __shfl_down_sync(mask, dbeta_acc, off);
        }
        if (lane == 0) {
            atomicAdd(&dch[h], dch_acc);
            atomicAdd(&dbeta[h], dbeta_acc);
        }
    }
}

__global__ void wubu_t_attn_nest_bwd_kernel(
    const float *k, const float *v, const float *knest, const float *vnest,
    float *dk, float *dv, float *dkN, float *dvN,
    size_t T, size_t W, size_t H, size_t DH, int use_nest,
    float c, float rho, float meps, double *dch, size_t B)
{
    /* Two warps per (window, head): warp 0 propagates the k nest gradient,
     * warp 1 the v nest gradient. One lane per head element (DH <= 32). */
    const size_t hd = blockIdx.x;
    if (hd >= B * H || !use_nest) return;
    const size_t h = hd % H;
    const size_t rowbase = (hd / H) * T * (H * DH);
    const size_t D = H * DH;
    if (T <= W) return;
    const size_t nnest = T - W;
    if (DH > 32u) {
        if (threadIdx.x != 0) return;
        double dch_acc = 0.0;
        for (size_t ee = nnest; ee-- > 0u; ) {
            float *dkn = dkN + rowbase + ee * D + h * DH;
            float *dvn = dvN + rowbase + ee * D + h * DH;
            if (ee == 0u) {
                for (size_t j = 0; j < DH; j++) {
                    dk[rowbase + h * DH + j] += dkn[j];
                    dv[rowbase + h * DH + j] += dvn[j];
                }
            } else {
                const float *kpts[2] = { knest + rowbase + (ee - 1u) * D + h * DH,
                                         k + rowbase + ee * D + h * DH };
                const float *vpts[2] = { vnest + rowbase + (ee - 1u) * D + h * DH,
                                         v + rowbase + ee * D + h * DH };
                float *kdst[2] = { dkN + rowbase + (ee - 1u) * D + h * DH,
                                   dk + rowbase + ee * D + h * DH };
                float *vdst[2] = { dvN + rowbase + (ee - 1u) * D + h * DH,
                                   dv + rowbase + ee * D + h * DH };
                float w2[2] = { rho, 1.0f };
                float dc_mid = 0.0f;
                wubu_kmath_attn_midpoint_bwd_f32(c, kpts, w2, 2, dkn, kdst, NULL,
                                                 &dc_mid, DH, meps);
                dch_acc += (double)dc_mid;
                dc_mid = 0.0f;
                wubu_kmath_attn_midpoint_bwd_f32(c, vpts, w2, 2, dvn, vdst, NULL,
                                                 &dc_mid, DH, meps);
                dch_acc += (double)dc_mid;
            }
        }
        if (dch_acc != 0.0) atomicAdd(&dch[h], dch_acc);
        return;
    }
    const int lane = (int)threadIdx.x & 31;
    const int wid = (int)threadIdx.x >> 5;
    if (wid > 1) return;
    const bool act = (lane < (int)DH);
    const float *src = (wid == 0) ? k : v;
    const float *prev_src = (wid == 0) ? knest : vnest;
    float *dg = (wid == 0) ? dk : dv;
    float *dgN = (wid == 0) ? dkN : dvN;
    double dch_acc = 0.0;
    for (size_t ee = nnest; ee-- > 0u; ) {
        float *dgn = dgN + rowbase + ee * D + h * DH;
        if (ee == 0u) {
            if (act) dg[rowbase + h * DH + lane] += dgn[lane];
        } else {
            const float *p0 = prev_src + rowbase + (ee - 1u) * D + h * DH;
            const float *p1 = src + rowbase + ee * D + h * DH;
            float *dst0 = dgN + rowbase + (ee - 1u) * D + h * DH;
            float *dst1 = dg + rowbase + ee * D + h * DH;
            float v0 = act ? p0[lane] : 0.0f;
            float v1 = act ? p1[lane] : 0.0f;
            float dm = act ? dgn[lane] : 0.0f;
            float d0j = 0.0f, d1j = 0.0f;
            float dc = wubu_attn_midpoint_bwd2_warp(c, v0, v1, rho, 1.0f, dm,
                                                     &d0j, &d1j, meps);
            if (act) {
                dst0[lane] += d0j;
                dst1[lane] += d1j;
            }
            if (lane == 0) dch_acc += (double)dc;
        }
    }
    if (lane == 0 && dch_acc != 0.0) atomicAdd(&dch[h], dch_acc);
}

__global__ void wubu_t_attn_lift_bwd_kernel(
    const float *Uq, const float *Uk, const float *Uv,
    const float *dq, const float *dk, const float *dv,
    float *dUq, float *dUk, float *dUv,
    size_t T, size_t H, size_t DH, float c, float tau, double *dch,
    size_t B)
{
    /* One block per (window, head), one thread per time step: lift backward
     * has no time recurrence. Each projection's lift is its own sheet, so the
     * k/v VJPs must use the matching projected tangent (Uk/Uv), not Uq. */
    const size_t hd = blockIdx.x;
    if (hd >= B * H) return;
    const size_t h = hd % H;
    const size_t row0 = (hd / H) * T;
    const size_t D = H * DH;
    double dch_acc = 0.0;
    for (size_t t = threadIdx.x; t < T; t += blockDim.x) {
        size_t base = (row0 + t) * D + h * DH;
        float u[WUBU_TRAIN_ATTN_MAX_DH], du[WUBU_TRAIN_ATTN_MAX_DH];
        float dc_l = 0.0f;
        for (size_t j = 0; j < DH; j++) u[j] = Uq[base + j];
        wubu_kmath_attn_lift_bwd_f32(c, tau, u, dq + base, du, &dc_l, DH);
        for (size_t j = 0; j < DH; j++) dUq[base + j] = du[j];
        for (size_t j = 0; j < DH; j++) u[j] = Uk[base + j];
        wubu_kmath_attn_lift_bwd_f32(c, tau, u, dk + base, du, &dc_l, DH);
        for (size_t j = 0; j < DH; j++) dUk[base + j] = du[j];
        for (size_t j = 0; j < DH; j++) u[j] = Uv[base + j];
        wubu_kmath_attn_lift_bwd_f32(c, tau, u, dv + base, du, &dc_l, DH);
        for (size_t j = 0; j < DH; j++) dUv[base + j] = du[j];
        dch_acc += (double)dc_l;
    }
    unsigned int mask = 0xffffffffu;
    for (int off = 16; off > 0; off >>= 1)
        dch_acc += __shfl_down_sync(mask, dch_acc, off);
    __shared__ double s_red[32];
    const int lane = (int)threadIdx.x & 31;
    const int warp = (int)threadIdx.x >> 5;
    const int nwarps = ((int)blockDim.x + 31) >> 5;
    if (lane == 0) s_red[warp] = dch_acc;
    __syncthreads();
    if (warp == 0) {
        dch_acc = (lane < nwarps) ? s_red[lane] : 0.0;
        for (int off = 16; off > 0; off >>= 1)
            dch_acc += __shfl_down_sync(mask, dch_acc, off);
        if (lane == 0 && dch_acc != 0.0) atomicAdd(&dch[h], dch_acc);
    }
}

__global__ void wubu_t_attn_beta_grad_kernel(const double *dbeta,
                                             const float *log_beta,
                                             float *grad_lb, size_t H,
                                             double log_beta_limit)
{
    size_t h = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (h >= H) return;
    double lb = (double)log_beta[h];
    if (lb > log_beta_limit) lb = log_beta_limit;
    if (lb < -log_beta_limit) lb = -log_beta_limit;
    grad_lb[h] += (float)(dbeta[h] * exp(lb));
}

__global__ void wubu_t_attn_alpha_grad_kernel(const double *dch, size_t H,
                                              float *grad_alpha, double c_min,
                                              double c_max, double alpha)
{
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    double dsum = 0.0;
    for (size_t h = 0; h < H; h++) dsum += dch[h];
    double s = 1.0 / (1.0 + exp(-alpha));
    grad_alpha[0] += (float)(dsum * (c_max - c_min) * s * (1.0 - s));
}

/* --- Gated DeltaNet-2 associative memory --------------------------------- */
#define WUBU_TRAIN_DELTA_MAX_R 64

__global__ void wubu_t_delta_fwd_kernel(
    const float *kraw, const float *qraw, const float *v,
    const float *za_in, const float *zb_in,
    const float *ba, const float *bb,
    float *alpha, float *beta, float *state, float *o,
    size_t T, size_t H, size_t R, size_t B)
{
    /* One warp per (window, head), one lane per rank element. The delta state
     * update is a recurrence over t, so the rank matrix/vector work is split
     * across lanes with warp-shuffle reductions. */
    const size_t hd = blockIdx.x;
    if (hd >= B * H) return;
    const size_t h = hd % H;
    const size_t row0 = (hd / H) * T;
    if (R > WUBU_TRAIN_DELTA_MAX_R) return;
    const size_t DR = H * R;
    const float eps = 1e-6f;
    const float bah = ba[h];
    const float bbh = bb[h];
    if (R > 32u) {
        if (threadIdx.x != 0) return;
        for (size_t t = 0; t < T; t++) {
            const size_t gt = row0 + t;
            float kd[WUBU_TRAIN_DELTA_MAX_R], qd[WUBU_TRAIN_DELTA_MAX_R];
            float vd[WUBU_TRAIN_DELTA_MAX_R], od[WUBU_TRAIN_DELTA_MAX_R];
            for (size_t r = 0; r < R; r++) {
                kd[r] = kraw[gt * DR + h * R + r];
                qd[r] = qraw[gt * DR + h * R + r];
                vd[r] = v[gt * DR + h * R + r];
            }
            float za = za_in[gt * H + h] + bah;
            float zb = zb_in[gt * H + h] + bbh;
            const float *sp = (t > 0u)
                ? (state + ((gt - 1u) * H + h) * R * R) : NULL;
            float *so = state + (gt * H + h) * R * R;
            float av = 0.0f, bv = 0.0f;
            wubu_kmath_delta_step_fwd_f32(kd, qd, vd, za, zb, sp, so, od,
                                          &av, &bv, R, eps);
            alpha[gt * H + h] = av;
            beta[gt * H + h] = bv;
            for (size_t r = 0; r < R; r++) o[gt * DR + h * R + r] = od[r];
        }
        return;
    }
    const int lane = (int)threadIdx.x & 31;
    const bool act = ((size_t)lane < R);
    __shared__ float sk[32], sq[32], se[32];
    for (size_t t = 0; t < T; t++) {
        const size_t gt = row0 + t;
        float kr = act ? kraw[gt * DR + h * R + lane] : 0.0f;
        float qr = act ? qraw[gt * DR + h * R + lane] : 0.0f;
        float vr = act ? v[gt * DR + h * R + lane] : 0.0f;
        float nk = eps + wubu_warp_sum_bcast(kr * kr);
        float nq = eps + wubu_warp_sum_bcast(qr * qr);
        float kv = kr / sqrtf(nk);
        float qv = qr / sqrtf(nq);
        if (act) {
            sk[lane] = kv;
            sq[lane] = qv;
        }
        __syncwarp();
        float za = za_in[gt * H + h] + bah;
        float zb = zb_in[gt * H + h] + bbh;
        float av = 1.0f / (1.0f + expf(-za));
        float bv = 1.0f / (1.0f + expf(-zb));
        const float *sp = (t > 0u)
            ? (state + ((gt - 1u) * H + h) * R * R) : NULL;
        float *so = state + (gt * H + h) * R * R;
        for (size_t i = 0; i < R; i++) {
            float part = (sp && act) ? sp[i * R + lane] * sk[lane] : 0.0f;
            float pi = wubu_warp_sum_bcast(part);
            if (act && (size_t)lane == i) se[i] = vr - av * pi;
        }
        __syncwarp();
        for (size_t i = 0; i < R; i++) {
            if (act) {
                float prev = sp ? sp[i * R + lane] : 0.0f;
                so[i * R + lane] = av * prev + bv * se[i] * sk[lane];
            }
        }
        __syncwarp();
        for (size_t i = 0; i < R; i++) {
            float part = act ? so[i * R + lane] * sq[lane] : 0.0f;
            float oi = wubu_warp_sum_bcast(part);
            if (act && (size_t)lane == i) o[gt * DR + h * R + i] = oi;
        }
        if (lane == 0) {
            alpha[gt * H + h] = av;
            beta[gt * H + h] = bv;
        }
        __syncwarp();
    }
}

__global__ void wubu_t_delta_bwd_kernel(
    const float *kraw, const float *qraw, const float *v,
    const float *alpha, const float *beta, const float *state,
    const float *dout,
    float *dkraw, float *dqraw, float *dv, float *dza_all, float *dzb_all,
    double *dba, double *dbb, size_t T, size_t H, size_t R, size_t B)
{
    /* One warp per (window, head), one lane per rank element; G stays in
     * shared memory across the reverse-time recurrence. */
    const size_t hd = blockIdx.x;
    if (hd >= B * H) return;
    const size_t h = hd % H;
    const size_t row0 = (hd / H) * T;
    if (R > WUBU_TRAIN_DELTA_MAX_R) return;
    extern __shared__ float sG[];
    const size_t DR = H * R;
    const float eps = 1e-6f;
    if (R > 32u) {
        if (threadIdx.x != 0) return;
        float *G = sG;
        for (size_t i = 0; i < R * R; i++) G[i] = 0.0f;
        double dba_h = 0.0, dbb_h = 0.0;
        for (size_t tt = T; tt-- > 0u; ) {
            size_t t = tt;
            const size_t gt = row0 + t;
            float kr[WUBU_TRAIN_DELTA_MAX_R], qr[WUBU_TRAIN_DELTA_MAX_R];
            float vv[WUBU_TRAIN_DELTA_MAX_R], do_d[WUBU_TRAIN_DELTA_MAX_R];
            float dk[WUBU_TRAIN_DELTA_MAX_R], dq[WUBU_TRAIN_DELTA_MAX_R];
            float dvv[WUBU_TRAIN_DELTA_MAX_R];
            for (size_t r = 0; r < R; r++) {
                kr[r] = kraw[gt * DR + h * R + r];
                qr[r] = qraw[gt * DR + h * R + r];
                vv[r] = v[gt * DR + h * R + r];
                do_d[r] = dout[gt * DR + h * R + r];
            }
            const float *Sp = (t > 0u)
                ? (state + ((gt - 1u) * H + h) * R * R) : NULL;
            const float *St = state + (gt * H + h) * R * R;
            float dza = 0.0f, dzb = 0.0f;
            wubu_kmath_delta_step_bwd_f32(kr, qr, vv, alpha[gt * H + h],
                                          beta[gt * H + h], Sp, St, do_d,
                                          dk, dq, dvv, &dza, &dzb, G, R, eps);
            for (size_t r = 0; r < R; r++) {
                dkraw[gt * DR + h * R + r] = dk[r];
                dqraw[gt * DR + h * R + r] = dq[r];
                dv[gt * DR + h * R + r] = dvv[r];
            }
            dza_all[gt * H + h] = dza;
            dzb_all[gt * H + h] = dzb;
            dba_h += (double)dza;
            dbb_h += (double)dzb;
        }
        if (dba_h != 0.0) atomicAdd(&dba[h], dba_h);
        if (dbb_h != 0.0) atomicAdd(&dbb[h], dbb_h);
        return;
    }
    const int lane = (int)threadIdx.x & 31;
    const bool act = ((size_t)lane < R);
    __shared__ float sk[32], se[32], sp[32], shk[32], sde[32], sdp[32];
    for (size_t i = (size_t)lane; i < R * R; i += 32u) sG[i] = 0.0f;
    __syncwarp();
    double dba_h = 0.0, dbb_h = 0.0;
    for (size_t tt = T; tt-- > 0u; ) {
        size_t t = tt;
        const size_t gt = row0 + t;
        const float *Sp = (t > 0u)
            ? (state + ((gt - 1u) * H + h) * R * R) : NULL;
        const float *St = state + (gt * H + h) * R * R;
        float kr = act ? kraw[gt * DR + h * R + lane] : 0.0f;
        float qr = act ? qraw[gt * DR + h * R + lane] : 0.0f;
        float vr = act ? v[gt * DR + h * R + lane] : 0.0f;
        float al = alpha[gt * H + h];
        float be = beta[gt * H + h];
        float nk = eps + wubu_warp_sum_bcast(kr * kr);
        float nq = eps + wubu_warp_sum_bcast(qr * qr);
        float rk_n = 1.0f / sqrtf(nk);
        float rq_n = 1.0f / sqrtf(nq);
        float kv = kr * rk_n;
        float qv = qr * rq_n;
        if (act) sk[lane] = kv;
        float dq_j = 0.0f;
        for (size_t i = 0; i < R; i++) {
            float doi = dout[gt * DR + h * R + i];
            if (act) {
                dq_j += St[i * R + lane] * doi;
                sG[i * R + lane] += doi * qv;
            }
        }
        __syncwarp();
        for (size_t i = 0; i < R; i++) {
            float part = (Sp && act) ? Sp[i * R + lane] * sk[lane] : 0.0f;
            float pi = wubu_warp_sum_bcast(part);
            if (act && (size_t)lane == i) {
                sp[i] = pi;
                se[i] = vr - al * pi;
            }
        }
        __syncwarp();
        double dalpha = 0.0, dbeta = 0.0;
        for (size_t i = 0; i < R; i++) {
            float phk = act ? sG[i * R + lane] * sk[lane] : 0.0f;
            float pda = (Sp && act) ? sG[i * R + lane] * Sp[i * R + lane] : 0.0f;
            float hki = wubu_warp_sum_bcast(phk);
            dalpha += (double)wubu_warp_sum_bcast(pda);
            if (act && (size_t)lane == i) shk[i] = hki;
            dbeta += (double)(se[i] * hki);
        }
        __syncwarp();
        for (size_t i = 0; i < R; i++) {
            float dei = be * shk[i];
            float dpi = -al * dei;
            dalpha -= (double)(dei * sp[i]);
            if (act && (size_t)lane == i) {
                sde[i] = dei;
                sdp[i] = dpi;
            }
        }
        __syncwarp();
        float dk_j = 0.0f;
        for (size_t i = 0; i < R; i++) {
            float bei = be * se[i];
            float dpi = sdp[i];
            if (act) {
                float gi = sG[i * R + lane];
                dk_j += gi * bei;
                if (Sp) dk_j += Sp[i * R + lane] * dpi;
                sG[i * R + lane] = al * gi + dpi * sk[lane];
            }
        }
        float kdotdk = wubu_warp_sum_bcast(act ? kr * dk_j : 0.0f);
        float qdotdq = wubu_warp_sum_bcast(act ? qr * dq_j : 0.0f);
        float rk3 = rk_n * rk_n * rk_n;
        float rq3 = rq_n * rq_n * rq_n;
        if (act) {
            dkraw[gt * DR + h * R + lane] = rk_n * dk_j - rk3 * kdotdk * kr;
            dqraw[gt * DR + h * R + lane] = rq_n * dq_j - rq3 * qdotdq * qr;
            dv[gt * DR + h * R + lane] = sde[lane];
        }
        float sa = al * (1.0f - al);
        float sb = be * (1.0f - be);
        float dza = (float)(dalpha * (double)sa);
        float dzb = (float)(dbeta * (double)sb);
        if (lane == 0) {
            dza_all[gt * H + h] = dza;
            dzb_all[gt * H + h] = dzb;
        }
        dba_h += (double)dza;
        dbb_h += (double)dzb;
        __syncwarp();
    }
    if (lane == 0) {
        if (dba_h != 0.0) atomicAdd(&dba[h], dba_h);
        if (dbb_h != 0.0) atomicAdd(&dbb[h], dbb_h);
    }
}

__global__ void wubu_t_delta_bias_grad_kernel(const double *dba, const double *dbb,
                                              float *grad_ba, float *grad_bb,
                                              size_t H)
{
    size_t h = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (h >= H) return;
    grad_ba[h] += (float)dba[h];
    grad_bb[h] += (float)dbb[h];
}

/* --- gradient norm and scalar reductions --------------------------------- */
__global__ void wubu_t_grad_norm_kernel(const float *grad, size_t n, double *out_sum)
{
    __shared__ double sred[32];
    double s = 0.0;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         i < n; i += (size_t)gridDim.x * blockDim.x) {
        double g = (double)grad[i];
        s += g * g;
    }
    double total = wubu_t_block_sum(s, sred);
    if (threadIdx.x == 0) atomicAdd(out_sum, total);
}

__global__ void wubu_t_grad_accum_kernel(const float *src, float *dst,
                                         size_t n, double scale)
{
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         i < n; i += (size_t)gridDim.x * blockDim.x) {
        dst[i] = (float)((double)dst[i] + scale * (double)src[i]);
    }
}

__global__ void wubu_t_nonfinite_count_kernel(const float *p, size_t n,
                                              double *out_bad)
{
    double bad = 0.0;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         i < n; i += (size_t)gridDim.x * blockDim.x) {
        if (!isfinite((double)p[i])) bad += 1.0;
    }
    if (bad > 0.0) atomicAdd(out_bad, bad);
}

/* --- decoupled AdamW segment update -------------------------------------- */
__global__ void wubu_t_adamw_kernel(float *params, float *om, float *ov,
                                    const float *grad, size_t n,
                                    double clip_scale, double beta1, double beta2,
                                    double inv_bc2, double step_lr, double eps,
                                    double wd_mul, int do_wd,
                                    double conformal_c, double conformal_exp,
                                    double max_tangent_norm,
                                    double conformal_lr_floor)
{
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         i < n; i += (size_t)gridDim.x * blockDim.x) {
        double p = (double)params[i];
        double g = (double)grad[i] * clip_scale;
        if (conformal_c > 0.0 && max_tangent_norm > 0.0) {
            g = wubu_riem_clip_tangent_coord_min(conformal_c, p, g,
                                                 max_tangent_norm,
                                                 conformal_lr_floor);
        }
        double m = beta1 * (double)om[i] + (1.0 - beta1) * g;
        double v = beta2 * (double)ov[i] + (1.0 - beta2) * g * g;
        om[i] = (float)m;
        ov[i] = (float)v;
        double lr_i = step_lr;
        if (conformal_exp != 0.0 && conformal_c > 0.0) {
            lr_i *= wubu_riem_conformal_lr_scale_min(conformal_c, p,
                                                     conformal_exp,
                                                     conformal_lr_floor);
        }
        if (do_wd) p *= wd_mul;
        p -= lr_i * (m / (sqrt(v * inv_bc2) + eps));
        params[i] = (float)p;
    }
}

/* --- full-vector Riemannian AdamW on ball rows (embeddings / readout) ---- */
#define WUBU_RIEM_ROW_MAX_D 512u

__device__ static double wubu_t_riem_redsum(double v, double *red, int tid, int nt)
{
    red[tid] = v;
    __syncthreads();
    for (int s = nt >> 1; s > 0; s >>= 1) {
        if (tid < s) red[tid] += red[tid + s];
        __syncthreads();
    }
    double r = red[0];
    __syncthreads();
    return r;
}

__device__ static double wubu_t_riem_dot(const double *a, const double *b,
                                         size_t d, int tid, int nt, double *red)
{
    double s = 0.0;
    for (size_t i = (size_t)tid; i < d; i += (size_t)nt) s += a[i] * b[i];
    return wubu_t_riem_redsum(s, red, tid, nt);
}

__device__ static double wubu_t_riem_tanh_over_u(double u)
{
    double u2 = u * u;
    if (u2 < 1e-6)
        return 1.0 - u2 / 3.0 + (2.0 / 15.0) * u2 * u2
                   - (17.0 / 315.0) * u2 * u2 * u2;
    return tanh(u) / u;
}

__device__ static double wubu_t_riem_atanh_over_u(double u)
{
    double u2 = u * u;
    if (u2 < 1e-6)
        return 1.0 + u2 / 3.0 + u2 * u2 / 5.0 + u2 * u2 * u2 / 7.0;
    return atanh(u) / u;
}

__device__ static double wubu_t_riem_conformal(double c, const double *x,
                                               size_t d, int tid, int nt,
                                               double *red)
{
    double n2 = wubu_t_riem_dot(x, x, d, tid, nt, red);
    double denom = 1.0 - c * n2;
    if (!(denom > 1e-12)) denom = 1e-12;
    double lam = 2.0 / denom;
    return isfinite(lam) ? lam : 1e12;
}

__device__ static void wubu_t_riem_project(double c, double *x, size_t d,
                                           int tid, int nt, double *red,
                                           double margin)
{
    double n2 = wubu_t_riem_dot(x, x, d, tid, nt, red);
    double nrm = sqrt(n2);
    double limit = (1.0 - margin) / sqrt(c);
    if (nrm > limit && nrm > 0.0) {
        double s = limit / nrm;
        for (size_t i = (size_t)tid; i < d; i += (size_t)nt) x[i] *= s;
    }
    __syncthreads();
}

__device__ static void wubu_t_riem_transport(double c, const double *x,
                                             const double *y, const double *w,
                                             double *out, size_t d,
                                             int tid, int nt, double *red)
{
    double uu = wubu_t_riem_dot(y, y, d, tid, nt, red);
    double vv = wubu_t_riem_dot(x, x, d, tid, nt, red);
    double xy = wubu_t_riem_dot(x, y, d, tid, nt, red);
    double yw = wubu_t_riem_dot(y, w, d, tid, nt, red);
    double xw = wubu_t_riem_dot(x, w, d, tid, nt, red);
    double uv = -xy;
    double vw = -xw;
    double c2 = c * c;
    double A = -c2 * yw * vv + c * vw + 2.0 * c2 * uv * vw;
    double B = -c2 * vw * uu - c * yw;
    double D = 1.0 + 2.0 * c * uv + c2 * uu * vv;
    if (D < 1e-12) D = 1e-12;
    double invD = 2.0 / D;
    double lam_x = wubu_t_riem_conformal(c, x, d, tid, nt, red);
    double lam_y = wubu_t_riem_conformal(c, y, d, tid, nt, red);
    double ratio = (lam_y > 0.0 && isfinite(lam_y)) ? (lam_x / lam_y) : 0.0;
    for (size_t i = (size_t)tid; i < d; i += (size_t)nt) {
        double gyr = w[i] + invD * (A * y[i] - B * x[i]);
        out[i] = ratio * gyr;
    }
    __syncthreads();
}

__global__ void wubu_t_riem_adamw_rows_kernel(
        float *rows, float *om, float *ov, const float *grad,
        size_t n_rows, size_t dim, double c, double lr,
        double inv_bc1, double inv_bc2, double clip_scale,
        double beta1, double beta2, double eps, double weight_decay,
        double margin, double max_tangent_norm, double lr_exp, double lr_floor)
{
    extern __shared__ double smem_riem[];
    const int tid = (int)threadIdx.x;
    const int nt = (int)blockDim.x;
    double *x = smem_riem;
    double *g = x + dim;
    double *m = g + dim;
    double *v = m + dim;
    double *step = v + dim;
    double *tmp = step + dim;
    double *xnew = tmp + dim;
    double *mt = xnew + dim;
    double *vt = mt + dim;
    double *red = vt + dim;
    const double om1 = 1.0 - beta1;
    const double om2 = 1.0 - beta2;

    for (size_t r = (size_t)blockIdx.x; r < n_rows; r += (size_t)gridDim.x) {
        const size_t base = r * dim;
        for (size_t i = (size_t)tid; i < dim; i += (size_t)nt) {
            double xv = (double)rows[base + i];
            double mv = (double)om[base + i];
            double vv = (double)ov[base + i];
            double gv = (double)grad[base + i] * clip_scale;
            x[i] = isfinite(xv) ? xv : 0.0;
            m[i] = isfinite(mv) ? mv : 0.0;
            v[i] = isfinite(vv) ? vv : 0.0;
            g[i] = isfinite(gv) ? gv : 0.0;
        }
        __syncthreads();
        wubu_t_riem_project(c, x, dim, tid, nt, red, margin);

        if (weight_decay > 0.0) {
            double keep = 1.0 - lr * weight_decay;
            if (!(keep > 0.0) || !isfinite(keep)) keep = 0.0;
            if (keep > 1.0) keep = 1.0;
            for (size_t i = (size_t)tid; i < dim; i += (size_t)nt) xnew[i] = x[i];
            __syncthreads();
            double sc = sqrt(c);
            double ny = sqrt(wubu_t_riem_dot(x, x, dim, tid, nt, red));
            double lfac = 0.0;
            if (ny >= 1e-15) {
                double arg = sc * ny;
                if (arg >= 1.0 - 1e-12) arg = 1.0 - 1e-12;
                lfac = wubu_t_riem_atanh_over_u(arg) * keep;
            }
            for (size_t i = (size_t)tid; i < dim; i += (size_t)nt)
                step[i] = x[i] * lfac;
            __syncthreads();
            double nv = sqrt(wubu_t_riem_dot(step, step, dim, tid, nt, red));
            if (nv < 1e-15) {
                for (size_t i = (size_t)tid; i < dim; i += (size_t)nt) x[i] = 0.0;
            } else {
                double efac = wubu_t_riem_tanh_over_u(sc * nv);
                for (size_t i = (size_t)tid; i < dim; i += (size_t)nt)
                    x[i] = step[i] * efac;
            }
            __syncthreads();
            wubu_t_riem_project(c, x, dim, tid, nt, red, margin);
            wubu_t_riem_transport(c, xnew, x, m, mt, dim, tid, nt, red);
            wubu_t_riem_transport(c, xnew, x, v, vt, dim, tid, nt, red);
            for (size_t i = (size_t)tid; i < dim; i += (size_t)nt) {
                m[i] = mt[i];
                v[i] = vt[i];
            }
            __syncthreads();
        }

        double lam = wubu_t_riem_conformal(c, x, dim, tid, nt, red);
        double inv_lam2 = 1.0 / (lam * lam);
        if (!isfinite(inv_lam2)) inv_lam2 = 1e-12;
        for (size_t i = (size_t)tid; i < dim; i += (size_t)nt) g[i] *= inv_lam2;
        __syncthreads();
        if (max_tangent_norm > 0.0) {
            double gn = sqrt(wubu_t_riem_dot(g, g, dim, tid, nt, red));
            double tn = lam * gn;
            if (isfinite(tn) && tn > max_tangent_norm && gn > 0.0) {
                double sc = max_tangent_norm / tn;
                for (size_t i = (size_t)tid; i < dim; i += (size_t)nt) g[i] *= sc;
                __syncthreads();
            }
        }
        double lr_row = lr;
        if (lr_exp > 0.0) {
            double nx = sqrt(wubu_t_riem_dot(x, x, dim, tid, nt, red));
            lr_row *= wubu_riem_conformal_lr_scale_min(c, nx, lr_exp, lr_floor);
        }

        for (size_t i = (size_t)tid; i < dim; i += (size_t)nt) {
            double gi = g[i];
            double mi = beta1 * m[i] + om1 * gi;
            double vi = beta2 * v[i] + om2 * gi * gi;
            if (!isfinite(mi)) mi = 0.0;
            if (!isfinite(vi) || vi < 0.0) vi = 0.0;
            m[i] = mi;
            v[i] = vi;
            double vh = vi * inv_bc2;
            if (!(vh > 0.0)) vh = 0.0;
            double denom = sqrt(vh) + eps;
            double u = -lr_row * (mi * inv_bc1) / denom;
            step[i] = isfinite(u) ? u : 0.0;
        }
        __syncthreads();
        if (max_tangent_norm > 0.0) {
            double sn = sqrt(wubu_t_riem_dot(step, step, dim, tid, nt, red));
            double tn = lam * sn;
            if (isfinite(tn) && tn > max_tangent_norm && sn > 0.0) {
                double sc = max_tangent_norm / tn;
                for (size_t i = (size_t)tid; i < dim; i += (size_t)nt) step[i] *= sc;
                __syncthreads();
            }
        }

        /* Exp map retraction at x: out = x (+) coeff * step. */
        double nv = sqrt(wubu_t_riem_dot(step, step, dim, tid, nt, red));
        if (nv < 1e-15) {
            for (size_t i = (size_t)tid; i < dim; i += (size_t)nt) xnew[i] = x[i];
        } else {
            double sc = sqrt(c);
            double uval = 0.5 * sc * lam * nv;
            double coeff = (uval < 1e-3)
                ? 0.5 * lam * wubu_t_riem_tanh_over_u(uval)
                : tanh(uval) / (sc * nv);
            if (!isfinite(coeff)) coeff = 0.0;
            for (size_t i = (size_t)tid; i < dim; i += (size_t)nt) tmp[i] = coeff * step[i];
            __syncthreads();
            double uu = wubu_t_riem_dot(x, x, dim, tid, nt, red);
            double vv = wubu_t_riem_dot(tmp, tmp, dim, tid, nt, red);
            double uv = wubu_t_riem_dot(x, tmp, dim, tid, nt, red);
            double A = 1.0 + 2.0 * c * uv + c * vv;
            double B = 1.0 - c * uu;
            double D = 1.0 + 2.0 * c * uv + c * c * uu * vv;
            if (D < 1e-12) D = 1e-12;
            double invD = 1.0 / D;
            for (size_t i = (size_t)tid; i < dim; i += (size_t)nt)
                xnew[i] = (A * x[i] + B * tmp[i]) * invD;
        }
        __syncthreads();
        wubu_t_riem_project(c, xnew, dim, tid, nt, red, margin);
        wubu_t_riem_transport(c, x, xnew, m, mt, dim, tid, nt, red);
        wubu_t_riem_transport(c, x, xnew, v, vt, dim, tid, nt, red);
        for (size_t i = (size_t)tid; i < dim; i += (size_t)nt) {
            double xv = isfinite(xnew[i]) ? xnew[i] : 0.0;
            double mv = isfinite(mt[i]) ? mt[i] : 0.0;
            double vv = isfinite(vt[i]) ? vt[i] : 0.0;
            rows[base + i] = (float)xv;
            om[base + i] = (float)mv;
            ov[base + i] = (float)vv;
        }
        __syncthreads();
    }
}

/* Riemannian SGD with momentum on retained ball rows (tournament: mirrors
 * wubu_riem_sgd_rows_step / WuBuMath wubu_sgd_step_hyperbolic). */
__global__ void wubu_t_rsgd_ball_rows_kernel(
        float *rows, float *om, const float *grad,
        size_t n_rows, size_t dim, double c, double lr, double clip_scale,
        double momentum, double weight_decay, double max_grad_norm,
        double margin)
{
    extern __shared__ double smem_rsgd[];
    const int tid = (int)threadIdx.x;
    const int nt = (int)blockDim.x;
    double *x = smem_rsgd;
    double *g = x + dim;
    double *m = g + dim;
    double *step = m + dim;
    double *xnew = step + dim;
    double *red = xnew + dim;

    for (size_t r = (size_t)blockIdx.x; r < n_rows; r += (size_t)gridDim.x) {
        const size_t base = r * dim;
        for (size_t i = (size_t)tid; i < dim; i += (size_t)nt) {
            double xv = (double)rows[base + i];
            double mv = (double)om[base + i];
            double gv = (double)grad[base + i] * clip_scale;
            x[i] = isfinite(xv) ? xv : 0.0;
            m[i] = isfinite(mv) ? mv : 0.0;
            g[i] = isfinite(gv) ? gv : 0.0;
        }
        __syncthreads();
        wubu_t_riem_project(c, x, dim, tid, nt, red, margin);
        if (max_grad_norm > 0.0) {
            double gn = sqrt(wubu_t_riem_dot(g, g, dim, tid, nt, red));
            if (isfinite(gn) && gn > max_grad_norm && gn > 0.0) {
                double s = max_grad_norm / gn;
                for (size_t i = (size_t)tid; i < dim; i += (size_t)nt) g[i] *= s;
            }
            __syncthreads();
        }
        if (weight_decay > 0.0) {
            for (size_t i = (size_t)tid; i < dim; i += (size_t)nt)
                g[i] += weight_decay * x[i];
            __syncthreads();
        }
        double lam = wubu_t_riem_conformal(c, x, dim, tid, nt, red);
        double inv_lam2 = 1.0 / (lam * lam);
        if (!isfinite(inv_lam2)) inv_lam2 = 1e-12;
        for (size_t i = (size_t)tid; i < dim; i += (size_t)nt) {
            double gi = g[i] * inv_lam2;
            double mi = momentum * m[i] + gi;
            if (!isfinite(mi)) mi = 0.0;
            m[i] = mi;
            double u = -lr * mi;
            step[i] = isfinite(u) ? u : 0.0;
        }
        __syncthreads();
        double uu = wubu_t_riem_dot(x, x, dim, tid, nt, red);
        double vv = wubu_t_riem_dot(step, step, dim, tid, nt, red);
        double uv = wubu_t_riem_dot(x, step, dim, tid, nt, red);
        double A = 1.0 + 2.0 * c * uv + c * vv;
        double B = 1.0 - c * uu;
        double D = 1.0 + 2.0 * c * uv + c * c * uu * vv;
        if (D < 1e-12) D = 1e-12;
        double invD = 1.0 / D;
        for (size_t i = (size_t)tid; i < dim; i += (size_t)nt)
            xnew[i] = (A * x[i] + B * step[i]) * invD;
        __syncthreads();
        wubu_t_riem_project(c, xnew, dim, tid, nt, red, margin);
        for (size_t i = (size_t)tid; i < dim; i += (size_t)nt) {
            double xv = isfinite(xnew[i]) ? xnew[i] : 0.0;
            double mv = isfinite(m[i]) ? m[i] : 0.0;
            rows[base + i] = (float)xv;
            om[base + i] = (float)mv;
        }
        __syncthreads();
    }
}

__global__ void wubu_t_clamp_alpha_kernel(float *params, size_t off_layers,
                                          size_t layer_stride, size_t lo_alpha,
                                          size_t n_layers, float lo, float hi)
{
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_layers) return;
    float *p = params + off_layers + i * layer_stride + lo_alpha;
    if (*p < lo) *p = lo;
    if (*p > hi) *p = hi;
}

/* --- forward-only loss recompute (used for loss_after) -------------------- */
__global__ void wubu_t_zero_u8_kernel(unsigned char *p, size_t n)
{
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         i < n; i += (size_t)gridDim.x * blockDim.x)
        p[i] = 0;
}

/* --- embedding gradient accumulation ------------------------------------- */
__global__ void wubu_t_embed_bwd_kernel(const uint8_t *tok, const float *dx,
                                        float *d_emb_grad, size_t T, size_t D,
                                        size_t seq, size_t tok_stride)
{
    size_t total = T * D;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total; idx += (size_t)gridDim.x * blockDim.x) {
        size_t t = idx / D;
        size_t j = idx % D;
        size_t tk = (t / seq) * tok_stride + (t % seq);
        atomicAdd(&d_emb_grad[(size_t)tok[tk] * D + j], dx[idx]);
    }
}

/* ========================================================================== */
/* Host-side device-resident trainer                                          */
/* ========================================================================== */


/* ---- Token-level hyperbolic / Euclidean / spherical curvature router ----
 * Mirrors src/wubu_curv_router.c.  Per-token router logits over three
 * constant-curvature exponential branches with learned per-branch curvature,
 * top-k softmax gating and an always-on shared Euclidean fallback scale.
 * The per-layer parameter block lives in the four trailing (masked) rows of
 * the FFN gate matrix, so the parameter count is unchanged by construction. */

__device__ __forceinline__ double wubu_cr_sigmoid_d(double z)
{
    if (z >= 0.0) { double e = exp(-z); return 1.0 / (1.0 + e); }
    { double e = exp(z); return e / (1.0 + e); }
}

__device__ __forceinline__ void wubu_cr_branch(unsigned int k, double raw,
                                               double cmax, double clo,
                                               double r2,
                                               double *g_out, double *jm_out,
                                               double *dgraw_out)
{
    if (k == 0u) {
        double s = wubu_cr_sigmoid_d(raw);
        double kappa = clo + (cmax - clo) * s;
        double dkappa = (cmax - clo) * s * (1.0 - s);
        double a = sqrt(kappa) * sqrt(r2);
        double g, q;
        if (a < 1e-6) { g = 1.0 - a * a / 3.0; q = -2.0 / 3.0; }
        else {
            double th = tanh(a);
            g = th / a;
            q = (a * (1.0 - th * th) - th) / (a * a * a);
        }
        *g_out = g; *jm_out = q * kappa; *dgraw_out = 0.5 * q * r2 * dkappa;
    } else if (k == 1u) {
        double th = tanh(raw);
        *g_out = 1.0 + cmax * th;
        *jm_out = 0.0;
        *dgraw_out = cmax * (1.0 - th * th);
    } else {
        double s = wubu_cr_sigmoid_d(raw);
        double kappa = clo + (cmax - clo) * s;
        double dkappa = (cmax - clo) * s * (1.0 - s);
        double a = sqrt(kappa) * sqrt(r2);
        int clamped = 0;
        if (a > 1.5) { a = 1.5; clamped = 1; }
        double g, q;
        if (a < 1e-6) { g = 1.0 - a * a / 6.0; q = -1.0 / 3.0; }
        else {
            double sn = sin(a), co = cos(a);
            g = sn / a;
            q = (a * co - sn) / (a * a * a);
        }
        *g_out = g;
        *jm_out = clamped ? 0.0 : (q * kappa);
        *dgraw_out = clamped ? 0.0 : (0.5 * q * r2 * dkappa);
    }
}

__device__ __forceinline__ void wubu_cr_route(const float *__restrict__ r,
                                              const float *__restrict__ params,
                                              size_t D, int topk,
                                              double *z, double *p,
                                              unsigned int *sel, double *w)
{
    for (int k = 0; k < 3; k++) {
        double acc = (double)params[3 * D + (size_t)k];
        const float *row = params + (size_t)k * D;
        for (size_t j = 0; j < D; j++) acc += (double)row[j] * (double)r[j];
        z[k] = acc;
    }
    double mx = z[0];
    if (z[1] > mx) mx = z[1];
    if (z[2] > mx) mx = z[2];
    double sm = 0.0;
    for (int k = 0; k < 3; k++) { p[k] = exp(z[k] - mx); sm += p[k]; }
    if (!(sm > 0.0) || !isfinite(sm)) {
        for (int k = 0; k < 3; k++) p[k] = 1.0 / 3.0;
        sm = 1.0;
    }
    for (int k = 0; k < 3; k++) p[k] /= sm;
    unsigned int order[3] = {0u, 1u, 2u};
    for (int i = 0; i < 3; i++) {
        for (int j = i + 1; j < 3; j++) {
            if (z[order[j]] > z[order[i]] ||
                (z[order[j]] == z[order[i]] && order[j] < order[i])) {
                unsigned int tmp = order[i]; order[i] = order[j]; order[j] = tmp;
            }
        }
    }
    if (topk < 1) topk = 1;
    if (topk > 2) topk = 2;
    for (int k = 0; k < 3; k++) w[k] = 0.0;
    double wsum = 0.0;
    for (int i = 0; i < topk; i++) wsum += exp(z[order[i]]);
    if (!(wsum > 0.0) || !isfinite(wsum)) {
        for (int i = 0; i < topk; i++) {
            sel[i] = order[i];
            w[order[i]] = 1.0 / (double)topk;
        }
        return;
    }
    for (int i = 0; i < topk; i++) {
        sel[i] = order[i];
        w[order[i]] = exp(z[order[i]]) / wsum;
    }
}

__global__ void wubu_t_curv_router_fwd_kernel(
    const float *x, const float *__restrict__ r,
    const float *__restrict__ params, float *out, /* out may alias x */
    double *__restrict__ bal, size_t rows, size_t D, size_t H, size_t DH,
    int topk, float curv_max, float curv_lo)
{
    const size_t t = blockIdx.x;
    if (t >= rows) return;
    const size_t tid = threadIdx.x;
    __shared__ double sh_p[3], sh_w[3];
    __shared__ unsigned int sh_sel[2];
    if (tid == 0) {
        double z[3], p[3], w[3];
        unsigned int sel[2] = {0u, 0u};
        wubu_cr_route(r + t * D, params, D, topk, z, p, sel, w);
        for (int k = 0; k < 3; k++) { sh_p[k] = p[k]; sh_w[k] = w[k]; }
        sh_sel[0] = sel[0]; sh_sel[1] = sel[1];
        if (bal) {
            atomicAdd(&bal[sel[0]], 1.0);
            for (int k = 0; k < 3; k++) atomicAdd(&bal[3 + k], p[k]);
        }
    }
    __syncthreads();
    const double alpha = 1.0 + tanh((double)params[3 * D + 6]);
    const double gain = tanh((double)params[3 * D + 7]);
    const double cmax = (curv_max > 0.0f) ? (double)curv_max : 1.0;
    double clo = (double)curv_lo;
    if (!(clo > 0.0) || clo >= cmax) clo = 1e-3 * cmax;
    const int tkc = (topk >= 2) ? 2 : 1;
    for (size_t h = tid; h < H; h += blockDim.x) {
        const size_t base = h * DH;
        double r2 = 0.0;
        for (size_t j = 0; j < DH; j++) {
            double v = (double)x[t * D + base + j];
            r2 += v * v;
        }
        if (r2 < 1e-12) r2 = 1e-12;
        double wdelta = 0.0;
        for (int i = 0; i < tkc; i++) {
            unsigned int k = sh_sel[i];
            double g, jm, dg;
            wubu_cr_branch(k, (double)params[3 * D + 3 + k], cmax, clo, r2,
                           &g, &jm, &dg);
            wdelta += sh_w[k] * (g - 1.0);
        }
        const double A = alpha + gain * wdelta;
        for (size_t j = 0; j < DH; j++)
            out[t * D + base + j] = (float)(A * (double)x[t * D + base + j]);
    }
}

__global__ void wubu_t_curv_router_bwd_kernel(
    const float *__restrict__ x, const float *__restrict__ r,
    const float *__restrict__ params, const float *dout,
    float *dx, float *__restrict__ dr, /* dx may alias dout */
    float *__restrict__ dparams, const double *__restrict__ bal,
    size_t rows, size_t D, size_t H, size_t DH,
    int topk, float curv_max, float curv_lo, double bal_coef)
{
    const size_t t = blockIdx.x;
    if (t >= rows) return;
    const size_t tid = threadIdx.x;
    __shared__ double sh_p[3], sh_w[3];
    __shared__ unsigned int sh_sel[2];
    __shared__ double sh_gw[3], sh_draw[3], sh_dalpha, sh_dgain;
    if (tid == 0) {
        double z[3], p[3], w[3];
        unsigned int sel[2] = {0u, 0u};
        wubu_cr_route(r + t * D, params, D, topk, z, p, sel, w);
        for (int k = 0; k < 3; k++) {
            sh_p[k] = p[k]; sh_w[k] = w[k];
            sh_gw[k] = 0.0; sh_draw[k] = 0.0;
        }
        sh_sel[0] = sel[0]; sh_sel[1] = sel[1];
        sh_dalpha = 0.0; sh_dgain = 0.0;
    }
    __syncthreads();
    const double tanh_alpha = tanh((double)params[3 * D + 6]);
    const double tanh_gain = tanh((double)params[3 * D + 7]);
    const double alpha = 1.0 + tanh_alpha;
    const double gain = tanh_gain;
    const double cmax = (curv_max > 0.0f) ? (double)curv_max : 1.0;
    double clo = (double)curv_lo;
    if (!(clo > 0.0) || clo >= cmax) clo = 1e-3 * cmax;
    const int tkc = (topk >= 2) ? 2 : 1;
    for (size_t h = tid; h < H; h += blockDim.x) {
        const size_t base = h * DH;
        double r2 = 0.0, vdot = 0.0;
        for (size_t j = 0; j < DH; j++) {
            double v = (double)x[t * D + base + j];
            r2 += v * v;
            vdot += v * (double)dout[t * D + base + j];
        }
        if (r2 < 1e-12) r2 = 1e-12;
        double gs[3], jms[3], dgs[3];
        for (int k = 0; k < 3; k++)
            wubu_cr_branch((unsigned int)k, (double)params[3 * D + 3 + k],
                           cmax, clo, r2, &gs[k], &jms[k], &dgs[k]);
        double wdelta = 0.0, coef = 0.0;
        for (int i = 0; i < tkc; i++) {
            unsigned int k = sh_sel[i];
            wdelta += sh_w[k] * (gs[k] - 1.0);
            coef += sh_w[k] * jms[k];
        }
        const double A = alpha + gain * wdelta;
        for (size_t j = 0; j < DH; j++) {
            double dU = (double)dout[t * D + base + j];
            double v = (double)x[t * D + base + j];
            dx[t * D + base + j] = (float)(A * dU + gain * coef * vdot * v);
        }
        atomicAdd(&sh_dalpha, vdot);
        atomicAdd(&sh_dgain, wdelta * vdot);
        for (int i = 0; i < tkc; i++) {
            unsigned int k = sh_sel[i];
            atomicAdd(&sh_gw[k], (gs[k] - 1.0) * vdot);
            atomicAdd(&sh_draw[k], sh_w[k] * vdot * dgs[k]);
        }
    }
    __syncthreads();
    if (tid == 0) {
        double gw[3], draw[3];
        for (int k = 0; k < 3; k++) {
            gw[k] = gain * sh_gw[k];
            draw[k] = gain * sh_draw[k];
        }
        double wsum = 0.0;
        for (int i = 0; i < tkc; i++) wsum += sh_w[sh_sel[i]] * gw[sh_sel[i]];
        double dz[3] = {0.0, 0.0, 0.0};
        for (int i = 0; i < tkc; i++) {
            unsigned int k = sh_sel[i];
            dz[k] = sh_w[k] * (gw[k] - wsum);
        }
        if (bal_coef > 0.0 && bal && rows > 0u) {
            double load[3], bsum = 0.0;
            for (int k = 0; k < 3; k++) {
                load[k] = bal[k] / (double)rows;
                bsum += load[k] * sh_p[k];
            }
            double c = bal_coef * 3.0 / (double)rows;
            for (int k = 0; k < 3; k++) dz[k] += c * sh_p[k] * (load[k] - bsum);
        }
        for (int k = 0; k < 3; k++) {
            atomicAdd(&dparams[3 * D + (size_t)k], (float)dz[k]);
            for (size_t j = 0; j < D; j++) {
                atomicAdd(&dparams[(size_t)k * D + j],
                          (float)(dz[k] * (double)r[t * D + j]));
                dr[t * D + j] = (float)((double)dr[t * D + j] +
                                        dz[k] * (double)params[(size_t)k * D + j]);
            }
        }
        atomicAdd(&dparams[3 * D + 6],
                  (float)(sh_dalpha * (1.0 - tanh_alpha * tanh_alpha)));
        atomicAdd(&dparams[3 * D + 7],
                  (float)(sh_dgain * (1.0 - tanh_gain * tanh_gain)));
        for (int k = 0; k < 3; k++)
            atomicAdd(&dparams[3 * D + 3 + (size_t)k], (float)draw[k]);
    }
}

__global__ void wubu_t_curv_router_mask_cols_kernel(float *__restrict__ m,
                                                    size_t rows, size_t F,
                                                    size_t pad)
{
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = rows * pad;
    if (i >= total) return;
    size_t t = i / pad;
    size_t k = i % pad;
    m[t * F + (F - pad + k)] = 0.0f;
}

__global__ void wubu_t_curv_router_balloss_kernel(const double *__restrict__ bal,
                                                  size_t L, size_t rows,
                                                  float coef,
                                                  double *__restrict__ scalar)
{
    if (blockIdx.x != 0u || threadIdx.x != 0u) return;
    double tot = 0.0;
    for (size_t l = 0; l < L; l++) {
        const double *b = bal + l * 6u;
        double s = 0.0;
        for (int k = 0; k < 3; k++)
            s += (b[k] / (double)rows) * (b[3 + k] / (double)rows);
        tot += 3.0 * s;
    }
    scalar[0] += (double)coef * tot;
}

__global__ void wubu_t_vec_add_kernel(float *__restrict__ dst,
                                      const float *__restrict__ src, size_t n)
{
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

/* ---- Mixture-of-curvature sparse experts (HELM-MiCE) ----------------------
 * Mirrors src/wubu_curv_moe.c.  Each expert owns a learned Poincare
 * curvature (softplus(curv_raw) + per-layer floor), router logits are the
 * (negative) squared geodesic distance from the token's compacted hidden
 * point to the expert prototype in that expert's curvature space, routing is
 * dropless top-k with a softmax gate over the selected set, and the experts
 * run in their own curvature space (log0 -> RMSNorm -> SwiGLU -> exp0).
 * cfg.curv_moe_euclid=1 is the same-shape Euclidean-MoE control. One block
 * per token row. */
#define WUBU_CURV_MOE_MAX_E 32
#define WUBU_CURV_MOE_MAX_K 4
#define WUBU_CURV_MOE_BLOCK 64

__device__ __forceinline__ double wubu_cm_sigmoid_d(double z)
{
    if (z >= 0.0) { double e = exp(-z); return 1.0 / (1.0 + e); }
    { double e = exp(z); return e / (1.0 + e); }
}

__device__ __forceinline__ double wubu_cm_softplus_d(double x)
{
    if (x > 30.0) return x;
    if (x < -30.0) return exp(x);
    return log1p(exp(x));
}

__device__ __forceinline__ double wubu_cm_silu_d(double x)
{
    return x * wubu_cm_sigmoid_d(x);
}

__device__ __forceinline__ double wubu_cm_dsilu_d(double x)
{
    double sg = wubu_cm_sigmoid_d(x);
    return sg * (1.0 + x * (1.0 - sg));
}

__device__ __forceinline__ double wubu_cm_curv_d(double raw, double floor)
{
    double c = wubu_cm_softplus_d(raw) + floor;
    double lo = (floor > 1e-12) ? (floor * 1e-3) : 1e-8;
    if (!isfinite(c) || c < lo) c = lo;
    if (c > 1.0 - 1e-6) c = 1.0 - 1e-6;
    return c;
}

__device__ double wubu_cm_dist_dc_d(double c, const double *x, const double *y,
                                    int d, double *sred)
{
    double xx = 0.0, yy = 0.0, aa = 0.0;
    for (int i = (int)threadIdx.x; i < d; i += (int)blockDim.x) {
        double a = x[i], b = y[i], diff = a - b;
        xx += a * a; yy += b * b; aa += diff * diff;
    }
    xx = wubu_t_block_sum(xx, sred);
    yy = wubu_t_block_sum(yy, sred);
    aa = wubu_t_block_sum(aa, sred);
    if (aa < 1e-24) return 0.0;
    double b = 1.0 - c * xx;
    double e = 1.0 - c * yy;
    if (b < 1e-15 || e < 1e-15) return 0.0;
    double A = 1.0 + 2.0 * c * aa / (b * e);
    if (A < 1.0) A = 1.0;
    double dA = 2.0 * aa / (b * e)
              + 2.0 * c * aa * (xx * e + b * yy) / (b * b * e * e);
    double sh = sqrt(A * A - 1.0);
    if (sh < 1e-15) return 0.0;
    double ac = acosh(A);
    return dA / (sh * sqrt(c)) - ac / (2.0 * c * sqrt(c));
}

__device__ double wubu_cm_log0_dc_dot_d(double c, const double *x,
                                        const double *du, int d, double *sred)
{
    double n2 = 0.0, dx = 0.0;
    for (int i = (int)threadIdx.x; i < d; i += (int)blockDim.x) {
        n2 += x[i] * x[i];
        dx += du[i] * x[i];
    }
    n2 = wubu_t_block_sum(n2, sred);
    dx = wubu_t_block_sum(dx, sred);
    double r = sqrt(c * n2);
    if (r >= 1.0 - 1e-12) r = 1.0 - 1e-12;
    double dkdc;
    if (r < 1e-5) {
        dkdc = r * r / (3.0 * c);
    } else {
        double dkdr = (r / (1.0 - r * r) - atanh(r)) / (r * r);
        dkdc = dkdr * r / (2.0 * c);
    }
    return dkdc * dx;
}

__device__ double wubu_cm_exp0_dc_dot_d(double c, const double *t,
                                        const double *dz, int d, double *sred)
{
    double n2 = 0.0, td = 0.0;
    for (int i = (int)threadIdx.x; i < d; i += (int)blockDim.x) {
        n2 += t[i] * t[i];
        td += dz[i] * t[i];
    }
    n2 = wubu_t_block_sum(n2, sred);
    td = wubu_t_block_sum(td, sred);
    double R = sqrt(c * n2);
    double dsdc;
    if (R < 1e-5) {
        dsdc = -R * R / (3.0 * c);
    } else {
        double th = tanh(R);
        double dsdr = (R * (1.0 - th * th) - th) / (R * R);
        dsdc = dsdr * R / (2.0 * c);
    }
    return dsdc * td;
}

__global__ void wubu_t_curv_moe_fwd_kernel(
    const float *__restrict__ x1, const float *__restrict__ x_mlp,
    const float *__restrict__ w_gate, const float *__restrict__ w_up,
    const float *__restrict__ w_down,
    const float *__restrict__ proto, const float *__restrict__ curv_raw,
    float *__restrict__ out, float *__restrict__ cache,
    int *__restrict__ sel, double *__restrict__ loads,
    int rows, int D, int E, int k, int Fe,
    double c_l, double curv_floor, double ball_limit,
    double temp, int euclid, double eps)
{
    const int r = (int)blockIdx.x;
    if (r >= rows) return;
    const int tid = (int)threadIdx.x;
    const int nt = (int)blockDim.x;

    extern __shared__ double sm[];
    double *s_hp   = sm;
    double *s_x    = s_hp + D;
    double *s_u    = s_x + D;
    double *s_un   = s_u + D;
    double *s_tang = s_un + D;
    double *s_hact = s_tang + D;
    double *s_lg   = s_hact + Fe;
    double *s_pl   = s_lg + E;
    double *s_gw   = s_pl + E;
    double *s_ce   = s_gw + k;
    double *s_red  = s_ce + k;

    float *c_hp = cache;
    float *c_xn = c_hp + (size_t)rows * D;
    float *c_hs = c_xn + (size_t)rows * D;
    float *c_lg = c_hs + rows;
    float *c_pl = c_lg + (size_t)rows * E;
    float *c_wg = c_pl + (size_t)rows * E;
    float *c_ce = c_wg + (size_t)rows * k;
    float *c_u  = c_ce + (size_t)rows * k;
    float *c_un = c_u  + (size_t)rows * k * D;
    float *c_a  = c_un + (size_t)rows * k * D;
    float *c_b  = c_a  + (size_t)rows * k * Fe;
    float *c_hact = c_b + (size_t)rows * k * Fe;
    float *c_tang = c_hact + (size_t)rows * k * Fe;
    float *c_zpre = c_tang + (size_t)rows * k * D;
    float *c_z  = c_zpre + (size_t)rows * k * D;

    const float *hf = x1 + (size_t)r * D;
    const float *xf = x_mlp + (size_t)r * D;

    double n2 = 0.0;
    for (int i = tid; i < D; i += nt) {
        double v = (double)hf[i];
        n2 += v * v;
    }
    n2 = wubu_t_block_sum(n2, s_red);
    double scale = 1.0;
    if (n2 > 0.0 && c_l * n2 > ball_limit)
        scale = sqrt(ball_limit / (c_l * n2));

    for (int i = tid; i < D; i += nt) {
        s_hp[i] = (double)hf[i] * scale;
        s_x[i] = (double)xf[i];
        c_hp[(size_t)r * D + i] = (float)s_hp[i];
        c_xn[(size_t)r * D + i] = (float)s_x[i];
    }
    if (tid == 0) c_hs[r] = (float)scale;
    __syncthreads();

    for (int e = 0; e < E; e++) {
        double lg;
        if (euclid) {
            double s = 0.0;
            for (int i = tid; i < D; i += nt)
                s += s_x[i] * (double)proto[(size_t)e * D + i];
            s = wubu_t_block_sum(s, s_red);
            lg = s / (sqrt((double)D) * temp);
        } else {
            double ce = wubu_cm_curv_d((double)curv_raw[e], curv_floor);
            double ys = sqrt(c_l / ce);
            double xx = 0.0, yy = 0.0, aa = 0.0;
            for (int i = tid; i < D; i += nt) {
                double yv = s_hp[i] * ys;
                double pv = (double)proto[(size_t)e * D + i];
                double df = yv - pv;
                xx += yv * yv; yy += pv * pv; aa += df * df;
            }
            xx = wubu_t_block_sum(xx, s_red);
            yy = wubu_t_block_sum(yy, s_red);
            aa = wubu_t_block_sum(aa, s_red);
            double b = 1.0 - ce * xx;
            double ee = 1.0 - ce * yy;
            if (b < 1e-15) b = 1e-15;
            if (ee < 1e-15) ee = 1e-15;
            double A = 1.0 + 2.0 * ce * aa / (b * ee);
            if (A < 1.0) A = 1.0;
            double dist = acosh(A) / sqrt(ce);
            if (!isfinite(dist)) dist = 0.0;
            lg = -(dist * dist) / temp;
        }
        if (!isfinite(lg)) lg = -1e30;
        s_lg[e] = lg;
        if (tid == 0) c_lg[(size_t)r * E + e] = (float)lg;
    }
    __syncthreads();

    double rowmax = -1e300;
    for (int e = 0; e < E; e++) if (s_lg[e] > rowmax) rowmax = s_lg[e];
    double psum = 0.0;
    for (int e = 0; e < E; e++) {
        s_pl[e] = exp(s_lg[e] - rowmax);
        psum += s_pl[e];
    }
    if (psum > 0.0)
        for (int e = 0; e < E; e++) s_pl[e] /= psum;
    if (tid == 0)
        for (int e = 0; e < E; e++) c_pl[(size_t)r * E + e] = (float)s_pl[e];

    if (tid == 0) {
        int chosen[WUBU_CURV_MOE_MAX_K];
        unsigned char used[WUBU_CURV_MOE_MAX_E];
        double gw[WUBU_CURV_MOE_MAX_K];
        for (int e = 0; e < E; e++) used[e] = 0u;
        for (int j = 0; j < k; j++) {
            int best = 0;
            double bestv = -1e300;
            for (int e = 0; e < E; e++) {
                if (used[e]) continue;
                if (s_lg[e] > bestv) { bestv = s_lg[e]; best = e; }
            }
            used[best] = 1u;
            chosen[j] = best;
        }
        double smax = -1e300;
        for (int j = 0; j < k; j++) if (s_lg[chosen[j]] > smax) smax = s_lg[chosen[j]];
        double wsum = 0.0;
        for (int j = 0; j < k; j++) {
            gw[j] = exp(s_lg[chosen[j]] - smax);
            wsum += gw[j];
        }
        for (int j = 0; j < k; j++) {
            s_gw[j] = gw[j] / wsum;
            sel[(size_t)r * k + j] = chosen[j];
            c_wg[(size_t)r * k + j] = (float)s_gw[j];
            s_ce[j] = euclid ? 0.0
                    : wubu_cm_curv_d((double)curv_raw[chosen[j]], curv_floor);
            c_ce[(size_t)r * k + j] = (float)s_ce[j];
            if (loads) atomicAdd(&loads[chosen[j]], 1.0);
        }
    }
    __syncthreads();

    for (int i = tid; i < D; i += nt) out[(size_t)r * D + i] = hf[i];

    for (int j = 0; j < k; j++) {
        const int e = sel[(size_t)r * k + j];
        const size_t slot = (size_t)r * k + (size_t)j;
        const double ce = s_ce[j];
        const double gj = s_gw[j];
        const float *wg_e = w_gate + (size_t)e * Fe * D;
        const float *wu_e = w_up   + (size_t)e * Fe * D;
        const float *wd_e = w_down + (size_t)e * D * Fe;

        if (euclid) {
            for (int i = tid; i < D; i += nt) {
                s_u[i] = s_x[i];
                c_u[slot * D + i] = (float)s_x[i];
            }
        } else {
            double ys = sqrt(c_l / ce);
            double y2 = 0.0;
            for (int i = tid; i < D; i += nt) {
                double y = s_hp[i] * ys;
                y2 += y * y;
            }
            y2 = wubu_t_block_sum(y2, s_red);
            double rr = sqrt(ce * y2);
            double rmaxr = 1.0 - 1e-12;
            double s_coeff, rscale = 1.0;
            if (rr >= rmaxr) {
                s_coeff = atanh(rmaxr) / rmaxr;
                rscale = (rr > 0.0) ? rmaxr / rr : 0.0;
            } else if (rr < 1e-6) {
                double r2 = rr * rr;
                s_coeff = 1.0 + r2 / 3.0 + r2 * r2 / 5.0;
            } else {
                s_coeff = atanh(rr) / rr;
            }
            for (int i = tid; i < D; i += nt) {
                double u = s_coeff * rscale * s_hp[i] * ys;
                s_u[i] = u;
                c_u[slot * D + i] = (float)u;
            }
        }
        __syncthreads();
        double su2 = 0.0;
        for (int i = tid; i < D; i += nt) su2 += s_u[i] * s_u[i];
        su2 = wubu_t_block_sum(su2, s_red);
        double inv = 1.0 / sqrt(su2 / (double)D + eps);
        for (int i = tid; i < D; i += nt) {
            s_un[i] = s_u[i] * inv;
            c_un[slot * D + i] = (float)s_un[i];
        }
        __syncthreads();

        for (int i = tid; i < Fe; i += nt) {
            double sa = 0.0, sb = 0.0;
            const float *rg = wg_e + (size_t)i * D;
            const float *ru = wu_e + (size_t)i * D;
            for (int p = 0; p < D; p++) {
                sa += (double)rg[p] * s_un[p];
                sb += (double)ru[p] * s_un[p];
            }
            double hh = wubu_cm_silu_d(sa) * sb;
            s_hact[i] = hh;
            c_a[slot * Fe + i] = (float)sa;
            c_b[slot * Fe + i] = (float)sb;
            c_hact[slot * Fe + i] = (float)hh;
        }
        __syncthreads();

        for (int i = tid; i < D; i += nt) {
            double s = 0.0;
            const float *rd = wd_e + (size_t)i * Fe;
            for (int p = 0; p < Fe; p++) s += (double)rd[p] * s_hact[p];
            s_tang[i] = s;
            c_tang[slot * D + i] = (float)s;
        }
        __syncthreads();

        if (euclid) {
            for (int i = tid; i < D; i += nt) {
                double z = s_tang[i];
                c_zpre[slot * D + i] = (float)z;
                c_z[slot * D + i] = (float)z;
                out[(size_t)r * D + i] += (float)(gj * z);
            }
        } else {
            double t2 = 0.0;
            for (int i = tid; i < D; i += nt) t2 += s_tang[i] * s_tang[i];
            t2 = wubu_t_block_sum(t2, s_red);
            double rr = sqrt(ce * t2);
            double s_coeff;
            if (rr < 1e-6) {
                double r2 = rr * rr;
                s_coeff = 1.0 - r2 / 3.0 + 2.0 * r2 * r2 / 15.0;
            } else {
                s_coeff = tanh(rr) / rr;
            }
            double sc = sqrt(ce / c_l);
            for (int i = tid; i < D; i += nt) {
                double zp = s_coeff * s_tang[i];
                double z = zp * sc;
                c_zpre[slot * D + i] = (float)zp;
                c_z[slot * D + i] = (float)z;
                out[(size_t)r * D + i] += (float)(gj * z);
            }
        }
        __syncthreads();
    }
}

__global__ void wubu_t_curv_moe_bwd_kernel(
    const float *__restrict__ x_mlp,
    const float *__restrict__ w_gate, const float *__restrict__ w_up,
    const float *__restrict__ w_down,
    const float *__restrict__ proto, const float *__restrict__ curv_raw,
    const float *__restrict__ cache, const int *__restrict__ sel,
    const double *__restrict__ loads,
    const float *__restrict__ d_out,
    float *__restrict__ d_h, float *__restrict__ d_x_mlp,
    float *__restrict__ g_w_gate, float *__restrict__ g_w_up,
    float *__restrict__ g_w_down, float *__restrict__ g_proto,
    float *__restrict__ g_curv,
    int rows, int D, int E, int k, int Fe,
    double c_l, double curv_floor, double temp, int euclid, double eps,
    double balance)
{
    const int r = (int)blockIdx.x;
    if (r >= rows) return;
    const int tid = (int)threadIdx.x;
    const int nt = (int)blockDim.x;

    extern __shared__ double sm[];
    double *s_hp    = sm;
    double *s_x     = s_hp + D;
    double *s_dhp   = s_x + D;
    double *s_dye   = s_dhp + D;
    double *s_pe    = s_dye + D;
    double *s_dgy   = s_pe + D;
    double *s_dgx   = s_dgy + D;
    double *s_dz    = s_dgx + D;
    double *s_dzpre = s_dz + D;
    double *s_dtang = s_dzpre + D;
    double *s_dun   = s_dtang + D;
    double *s_du    = s_dun + D;
    double *s_un    = s_du + D;
    double *s_u     = s_un + D;
    double *s_tang  = s_u + D;
    double *s_zpre  = s_tang + D;
    double *s_z     = s_zpre + D;
    double *s_hact  = s_z + D;
    double *s_a     = s_hact + Fe;
    double *s_b     = s_a + Fe;
    double *s_dhact = s_b + Fe;
    double *s_da    = s_dhact + Fe;
    double *s_db    = s_da + Fe;
    double *s_pl    = s_db + Fe;
    double *s_dlg   = s_pl + E;
    double *s_wg    = s_dlg + E;
    double *s_ce    = s_wg + k;
    double *s_dwp   = s_ce + k;
    double *s_red   = s_dwp + k;

    const float *c_hp = cache;
    const float *c_xn = c_hp + (size_t)rows * D;
    const float *c_hs = c_xn + (size_t)rows * D;
    const float *c_lg = c_hs + rows;
    const float *c_pl = c_lg + (size_t)rows * E;
    const float *c_wg = c_pl + (size_t)rows * E;
    const float *c_ce = c_wg + (size_t)rows * k;
    const float *c_u  = c_ce + (size_t)rows * k;
    const float *c_un = c_u  + (size_t)rows * k * D;
    const float *c_a  = c_un + (size_t)rows * k * D;
    const float *c_b  = c_a  + (size_t)rows * k * Fe;
    const float *c_hact = c_b + (size_t)rows * k * Fe;
    const float *c_tang = c_hact + (size_t)rows * k * Fe;
    const float *c_zpre = c_tang + (size_t)rows * k * D;
    const float *c_z  = c_zpre + (size_t)rows * k * D;

    for (int i = tid; i < D; i += nt) {
        s_hp[i] = (double)c_hp[(size_t)r * D + i];
        s_x[i]  = (double)c_xn[(size_t)r * D + i];
        s_dhp[i] = 0.0;
        s_un[i] = (double)c_un[(size_t)r * k * D + i]; /* slot 0; reloaded per slot */
        d_h[(size_t)r * D + i] = 0.0f;
        d_x_mlp[(size_t)r * D + i] = 0.0f;
    }
    for (int e = tid; e < E; e += nt)
        s_pl[e] = (double)c_pl[(size_t)r * E + e];
    for (int j = tid; j < k; j += nt) {
        s_wg[j] = (double)c_wg[(size_t)r * k + j];
        s_ce[j] = (double)c_ce[(size_t)r * k + j];
    }
    for (int e = tid; e < E; e += nt) s_dlg[e] = 0.0;
    __syncthreads();

    for (int j = 0; j < k; j++) {
        const size_t slot = (size_t)r * k + (size_t)j;
        for (int i = tid; i < D; i += nt) s_z[i] = (double)c_z[slot * D + i];
        double s = 0.0;
        for (int i = tid; i < D; i += nt)
            s += s_z[i] * (double)d_out[(size_t)r * D + i];
        s = wubu_t_block_sum(s, s_red);
        if (tid == 0) s_dwp[j] = s;
        __syncthreads();
    }

    double sum_wdw = 0.0;
    for (int j = 0; j < k; j++) sum_wdw += s_wg[j] * s_dwp[j];

    if (balance > 0.0) {
        double f[WUBU_CURV_MOE_MAX_E];
        double pbar = 0.0;
        const double denom = (double)rows * (double)k;
        for (int e = 0; e < E; e++) {
            f[e] = (loads ? loads[e] : 0.0) / denom;
            pbar += f[e] * s_pl[e];
        }
        const double coef = balance * (double)E / (double)rows;
        for (int e = 0; e < E; e++)
            s_dlg[e] += coef * s_pl[e] * (f[e] - pbar);
    }
    for (int j = 0; j < k; j++) {
        int e = sel[(size_t)r * k + j];
        if (tid == 0) s_dlg[e] += s_wg[j] * (s_dwp[j] - sum_wdw);
    }
    __syncthreads();

    const double rscale = 1.0 / (sqrt((double)D) * temp);
    for (int e = 0; e < E; e++) {
        const double dle = s_dlg[e];
        if (dle == 0.0) continue;
        const float *pef = proto + (size_t)e * D;
        if (euclid) {
            for (int i = tid; i < D; i += nt) {
                double xn = s_x[i];
                double pe = (double)pef[i];
                atomicAdd(&g_proto[(size_t)e * D + i], (float)(dle * rscale * xn));
                d_x_mlp[(size_t)r * D + i] += (float)(dle * rscale * pe);
            }
            continue;
        }
        const double ce = wubu_cm_curv_d((double)curv_raw[e], curv_floor);
        const double ys = sqrt(c_l / ce);
        for (int i = tid; i < D; i += nt) {
            s_dye[i] = s_hp[i] * ys;
            s_pe[i] = (double)pef[i];
        }
        __syncthreads();
        double rx2 = 0.0, ry2 = 0.0, t2 = 0.0;
        for (int i = tid; i < D; i += nt) {
            double yv = s_dye[i], pv = s_pe[i], df = yv - pv;
            rx2 += yv * yv; ry2 += pv * pv; t2 += df * df;
        }
        rx2 = wubu_t_block_sum(rx2, s_red);
        ry2 = wubu_t_block_sum(ry2, s_red);
        t2 = wubu_t_block_sum(t2, s_red);
        double dxv = 1.0 - ce * rx2;
        double dyv = 1.0 - ce * ry2;
        if (dxv <= 1e-15 || dyv <= 1e-15) continue;
        const double t2c = ce * t2;
        double A = 1.0 + 2.0 * t2c / (dxv * dyv);
        if (A < 1.0) A = 1.0;
        double dist = 0.0;
        if (t2c < 1e-24) {
            for (int i = tid; i < D; i += nt) { s_dgy[i] = 0.0; s_dgx[i] = 0.0; }
        } else {
            double sh = sqrt(A * A - 1.0);
            if (sh < 1e-15) continue;
            double cy = 4.0 * sqrt(ce) / (dxv * dyv * dyv * sh);
            double cx = 4.0 * sqrt(ce) / (dxv * dxv * dyv * sh);
            for (int i = tid; i < D; i += nt) {
                s_dgy[i] = -cy * dyv * s_dye[i] + cy * (dyv + t2c) * s_pe[i];
                s_dgx[i] = -cx * dxv * s_pe[i] + cx * (dxv + t2c) * s_dye[i];
            }
            dist = acosh(A) / sqrt(ce);
        }
        __syncthreads();
        const double dd = -2.0 * dist * dle / temp;
        for (int i = tid; i < D; i += nt) {
            atomicAdd(&g_proto[(size_t)e * D + i], (float)(dd * s_dgy[i]));
            s_dhp[i] += dd * s_dgx[i] * ys;
        }
        double gp = 0.0;
        for (int i = tid; i < D; i += nt) gp += dd * s_dgx[i] * s_hp[i];
        gp = wubu_t_block_sum(gp, s_red);
        double dce = dd * wubu_cm_dist_dc_d(ce, s_dye, s_pe, D, s_red);
        dce += gp * (-0.5 * sqrt(c_l) / (ce * sqrt(ce)));
        if (tid == 0)
            atomicAdd(&g_curv[e], (float)(dce * wubu_cm_sigmoid_d((double)curv_raw[e])));
        __syncthreads();
    }

    for (int j = 0; j < k; j++) {
        const size_t slot = (size_t)r * k + (size_t)j;
        const int e = sel[slot];
        const double ce = s_ce[j];
        const double w = s_wg[j];
        const float *wg_e = w_gate + (size_t)e * Fe * D;
        const float *wu_e = w_up   + (size_t)e * Fe * D;
        const float *wd_e = w_down + (size_t)e * D * Fe;

        for (int i = tid; i < D; i += nt) s_dz[i] = w * (double)d_out[(size_t)r * D + i];
        for (int i = tid; i < D; i += nt) {
            s_u[i] = (double)c_u[slot * D + i];
            s_un[i] = (double)c_un[slot * D + i];
            s_tang[i] = (double)c_tang[slot * D + i];
            s_zpre[i] = (double)c_zpre[slot * D + i];
        }
        for (int i = tid; i < Fe; i += nt) {
            s_a[i] = (double)c_a[slot * Fe + i];
            s_b[i] = (double)c_b[slot * Fe + i];
            s_hact[i] = (double)c_hact[slot * Fe + i];
        }
        __syncthreads();

        double dce = 0.0;
        if (!euclid) {
            const double sc = sqrt(ce / c_l);
            for (int i = tid; i < D; i += nt) s_dzpre[i] = s_dz[i] * sc;
            double gz = 0.0;
            for (int i = tid; i < D; i += nt) gz += s_dz[i] * s_zpre[i];
            gz = wubu_t_block_sum(gz, s_red);
            dce += gz / (2.0 * sqrt(ce * c_l));
            double t2 = 0.0;
            for (int i = tid; i < D; i += nt) t2 += s_tang[i] * s_tang[i];
            t2 = wubu_t_block_sum(t2, s_red);
            double rr = sqrt(ce * t2);
            double s_coeff, sp_over_r;
            if (rr < 1e-5) {
                double r2 = rr * rr;
                s_coeff = 1.0 - r2 / 3.0 + 2.0 * r2 * r2 / 15.0;
                sp_over_r = -2.0 / 3.0 + 8.0 * r2 / 15.0;
            } else {
                double th = tanh(rr);
                s_coeff = th / rr;
                double sp = (rr * (1.0 - th * th) - th) / (rr * rr);
                sp_over_r = sp / rr;
            }
            double gdot = 0.0;
            for (int i = tid; i < D; i += nt) gdot += s_dzpre[i] * s_tang[i];
            gdot = wubu_t_block_sum(gdot, s_red);
            double coeff = ce * sp_over_r * gdot;
            for (int i = tid; i < D; i += nt)
                s_dtang[i] = s_coeff * s_dzpre[i] + coeff * s_tang[i];
            dce += wubu_cm_exp0_dc_dot_d(ce, s_tang, s_dzpre, D, s_red);
        } else {
            for (int i = tid; i < D; i += nt) s_dtang[i] = s_dz[i];
        }
        __syncthreads();

        for (int p = tid; p < Fe; p += nt) {
            double dh = 0.0;
            for (int o = 0; o < D; o++) dh += s_dtang[o] * (double)wd_e[(size_t)o * Fe + p];
            s_dhact[p] = dh;
        }
        for (int p = tid; p < Fe; p += nt) {
            for (int o = 0; o < D; o++)
                atomicAdd(&g_w_down[((size_t)e * D + o) * Fe + p],
                          (float)(s_dtang[o] * s_hact[p]));
        }
        __syncthreads();
        for (int p = tid; p < Fe; p += nt) {
            double dv = wubu_cm_dsilu_d(s_a[p]);
            s_da[p] = s_dhact[p] * s_b[p] * dv;
            s_db[p] = s_dhact[p] * wubu_cm_silu_d(s_a[p]);
        }
        __syncthreads();
        for (int p = tid; p < Fe; p += nt) {
            for (int i = 0; i < D; i++) {
                atomicAdd(&g_w_gate[((size_t)e * Fe + p) * D + i],
                          (float)(s_da[p] * s_un[i]));
                atomicAdd(&g_w_up[((size_t)e * Fe + p) * D + i],
                          (float)(s_db[p] * s_un[i]));
            }
        }
        for (int i = tid; i < D; i += nt) {
            double s = 0.0;
            for (int p = 0; p < Fe; p++)
                s += s_da[p] * (double)wg_e[(size_t)p * D + i]
                   + s_db[p] * (double)wu_e[(size_t)p * D + i];
            s_dun[i] = s;
        }
        __syncthreads();
        double dot = 0.0, u2 = 0.0;
        for (int i = tid; i < D; i += nt) {
            dot += s_dun[i] * s_un[i];
            u2 += s_u[i] * s_u[i];
        }
        dot = wubu_t_block_sum(dot, s_red);
        u2 = wubu_t_block_sum(u2, s_red);
        dot /= (double)D;
        double inv = 1.0 / sqrt(u2 / (double)D + eps);
        for (int i = tid; i < D; i += nt)
            s_du[i] = inv * (s_dun[i] - s_un[i] * dot);
        __syncthreads();

        if (!euclid) {
            const double ys = sqrt(c_l / ce);
            double y2 = 0.0;
            for (int i = tid; i < D; i += nt) {
                double yv = s_hp[i] * ys;
                s_dye[i] = yv;
                y2 += yv * yv;
            }
            y2 = wubu_t_block_sum(y2, s_red);
            double rr = sqrt(ce * y2);
            double rmax = 1.0 - 1e-12;
            if (rr >= rmax) rr = rmax;
            double s_coeff, sp_over_r;
            if (rr < 1e-5) {
                double r2 = rr * rr;
                s_coeff = 1.0 + r2 / 3.0 + r2 * r2 / 5.0;
                sp_over_r = 2.0 / 3.0 + 4.0 * r2 / 5.0;
            } else {
                double at = atanh(rr);
                s_coeff = at / rr;
                double sp = (rr / (1.0 - rr * rr) - at) / (rr * rr);
                sp_over_r = sp / rr;
            }
            double udot = 0.0;
            for (int i = tid; i < D; i += nt) udot += s_du[i] * s_dye[i];
            udot = wubu_t_block_sum(udot, s_red);
            double coeff = ce * sp_over_r * udot;
            for (int i = tid; i < D; i += nt) {
                s_dgy[i] = s_coeff * s_du[i] + coeff * s_dye[i];
                s_dhp[i] += s_dgy[i] * ys;
            }
            double gp = 0.0;
            for (int i = tid; i < D; i += nt) gp += s_dgy[i] * s_hp[i];
            gp = wubu_t_block_sum(gp, s_red);
            dce += gp * (-0.5 * sqrt(c_l) / (ce * sqrt(ce)));
            dce += wubu_cm_log0_dc_dot_d(ce, s_dye, s_du, D, s_red);
            if (tid == 0)
                atomicAdd(&g_curv[e], (float)(dce * wubu_cm_sigmoid_d((double)curv_raw[e])));
        } else {
            for (int i = tid; i < D; i += nt)
                d_x_mlp[(size_t)r * D + i] += (float)s_du[i];
        }
        __syncthreads();
    }

    const double hs = (double)c_hs[r];
    if (hs != 1.0) {
        double hp2 = 0.0, dotp = 0.0;
        for (int i = tid; i < D; i += nt) {
            hp2 += s_hp[i] * s_hp[i];
            dotp += s_hp[i] * s_dhp[i];
        }
        hp2 = wubu_t_block_sum(hp2, s_red);
        dotp = wubu_t_block_sum(dotp, s_red);
        double coef = (hp2 > 1e-30) ? (dotp / hp2) : 0.0;
        for (int i = tid; i < D; i += nt)
            s_dhp[i] = hs * (s_dhp[i] - s_hp[i] * coef);
    }
    for (int i = tid; i < D; i += nt)
        d_h[(size_t)r * D + i] = (float)s_dhp[i];
}

struct WuBuGpuTrainer {
    size_t T;              /* max sequence length the context can index */
    size_t Bcap;           /* max windows processed per batched step */
    size_t S;              /* row capacity = Bcap * T */
    int recompute_after;   /* recompute the post-update loss (lossy, syncs) */
    size_t D, H, DH, F, V, L;
    size_t n_params;
    size_t off_emb, off_layers, layer_stride, off_ln_f, off_lm_w, off_lm_b;
    int geo_on;
    size_t off_geo_tau;
    double geo_curv, geo_max_d2, geo_tau_min, geo_tau_max;
    int ball_flow_on, ball_flow_steps;
    size_t off_flow_w, off_flow_b, off_flow_wt;
    double ball_flow_weight, ball_flow_noise;
    /* power-tower radial positional encoding (mirrors wubu_radial_tower.c) */
    int radial_mode;
    size_t radial_levels, radial_ctx, off_radial_proj, off_radial_pos;
    double *d_bf_mu, *d_bf_vt, *d_bf_vp, *d_bf_xr, *d_bf_path;
    int ball_vae_on;
    int ball_vae_eval_mean;
    double ball_vae_weight, ball_vae_sigma;
    double *d_vae_mu, *d_vae_vnoise, *d_vae_xr;
    size_t lo_ln1, lo_conv_w, lo_conv_b, lo_w_in, lo_w_decay, lo_b_decay,
           lo_w_out, lo_alpha_c, lo_ln2, lo_w_gate, lo_w_up, lo_w_down;
    int fmatrix_on;
    uint32_t fmatrix_block, fmatrix_power;
    size_t lo_fmatrix_gate;
    double c_min_base, c_min_ratio, tangent_beta, lambda_conf;
    double shell_scale, shell_spread_lambda, shell_schedule_decay;
    uint32_t shell_schedule_warmup;
    int product_head_split;
    float product_euc_curv;
    float rope_base, ctx_scale;
    float rope_yarn_scale;
    uint32_t rope_yarn_orig_ctx, rope_fallback_ctx, rope_max_ctx;
    int hyp_rmsnorm, hyp_rope;
    double hyp_qmax;
    int ffn_kind;
    size_t ffn_topk;
    double logit_softcap, z_loss;
    unsigned char *d_tmask;   /* T * F magnitude mask when ffn_topk is active */
    uint32_t opt_type;
    int riem_embed_adam;
    int ball_optimizer;      /* 1 = WuBuMath RSGD on retained ball rows */
    double ball_rsgd_momentum;
    double ball_rsgd_max_grad_norm;
    int riem_adam_matrices;
    double riem_c;
    /* conformal LR damping + boundary-invariant tangent clip (WuBuMath) */
    int conformal_lr_on;
    double conformal_lr_exp;
    int clip_boundary_on;
    double clip_boundary_max;
    double conformal_c;
    double conformal_lr_floor;
    int ep_embed, ep_readout;
    double ep_curv;
    float *d_ep_emb;          /* V * D mapped embedding rows (EuclidParam) */
    float *d_ep_lm;           /* V * D mapped lm_w rows (EuclidParam) */
    float *d_muon;            /* Muon momentum state (opt_type == MUON) */
    double muon_lr, muon_beta;
    int ns_steps;
    double ns_a, ns_b, ns_c;
    uint32_t mup_base_width;
    float *d_ns_scratch;
    size_t ns_max_mn, ns_max_mm;
    /* ball attention */
    int attn_on, attn_use_nest, attn_agg;
    size_t attn_W, attn_max_slots, attn_nnest;
    double attn_c_min, attn_c_max, attn_tau, attn_rho;
    int hop_on;
    uint32_t hop_hops, hop_window;
    double hop_tau, hop_geo, hop_limit;
    size_t lo_ln_attn, lo_w_q, lo_w_k, lo_w_v, lo_w_o;
    size_t lo_alpha_c_attn, lo_log_beta_attn;
    int complex_on;
    size_t lo_complex_q;
    float *d_attn_scr;       /* L * attn_layer_floats */
    double *d_attn_dbl;      /* L * attn_layer_doubles */
    double attn_entropy_floor;  /* per-head entropy floor (nats); 0 = off */
    double attn_entropy_weight; /* hinge entropy-floor penalty weight */
    double *d_attn_ent;      /* H * 5: sum H, sum frob, collapse, rows, hinge */
    double attn_specnorm;        /* sigmaReparam spectral cap on W_q/W_k; 0 = off */
    uint32_t attn_specnorm_iters;
    float *d_sn_scale;           /* 2*L device scales (q/k per layer) */
    float *d_sn_vec;             /* 2*D device work vectors for power iteration */
    /* gated DeltaNet-2 memory */
    int delta_on;
    size_t delta_R, delta_DR;
    size_t lo_delta_wk, lo_delta_wq, lo_delta_wv, lo_delta_wa;
    size_t lo_delta_ba, lo_delta_wb, lo_delta_bb, lo_delta_wo;
    float *d_delta_scr;      /* L * delta_layer_floats */
    double *d_delta_dbl;     /* L * 2 * H doubles */
    /* hybrid ball-SSM layer (nested multi-ball) */
    int ssm_on;
    uint32_t ssm_mask;
    uint32_t linear_attn_mask;   /* bit l = ELU+1 linear-attention layer */
    uint32_t ssm_nested_balls;
    double ssm_curvature;
    size_t lo_ssm_contraction_w, lo_ssm_contraction_b;
    size_t lo_ssm_decay_w, lo_ssm_decay_b;
    size_t lo_ssm_gate_w, lo_ssm_gate_b;
    size_t lo_ssm_in_w, lo_ssm_in_b;
    size_t lo_ssm_nested_curv, lo_ssm_nested_gate;
    float *d_ssm_hstate;     /* L * S * D */
    float *d_ssm_clip;       /* L * S */
    float *d_ssm_dy;         /* S * D */
    double ssm_cmin, ssm_cmax, ssm_dmin, ssm_dmax, ssm_state_clip;
    double ssm_output_gain, ssm_tangent_scale, ssm_max_norm_ratio, ssm_eps;

    float *d_params, *d_grad, *d_grad_acc, *d_m, *d_v;
    uint8_t *d_tok;
    float *d_tok_hop_in;  /* S * D */
    float *d_tok_hop_dx;  /* S * D */
    float *d_x;        /* (L+1) * T * D */
    float *d_xn1;      /* L * T * D */
    float *d_rrms1;    /* L * T */
    float *d_cz;       /* L * T * D */
    float *d_xc;       /* L * T * D */
    float *d_u;        /* L * T * D */
    float *d_a;        /* L * T * D */
    float *d_h;        /* L * T * D */
    float *d_y;        /* L * T * D */
    float *d_x1;       /* L * T * D */
    float *d_xn2;      /* L * T * D */
    float *d_rrms2;    /* L * T */
    float *d_g;        /* L * T * F */
    float *d_up;       /* L * T * F */
    float *d_mnode;    /* L * T * F */
    float *d_xf;       /* T * D */
    float *d_rrmsf;    /* T */
    float *d_logits;   /* T * V */
    float *d_dx;       /* T * D */
    float *d_dy;       /* T * D */
    float *d_dt1;      /* T * D */
    float *d_dt2;      /* T * D */
    float *d_dt3;      /* T * D */
    float *d_dxf;      /* T * D */
    float *d_dm;       /* T * F */
    float *d_df1;      /* T * F */
    float *d_df2;      /* T * F */
    float *d_dxn2;     /* T * D */
    float *d_dxc;      /* T * D */
    float *d_dxn1;     /* T * D */
    double *d_ch;      /* H */
    double *d_scalar;  /* [0]=loss, [1]=bn2, [2]=gnorm_sum */
    int entail_cone_on;
    double entail_cone_weight, entail_cone_aperture, entail_cone_grad_cap;
    float *d_entail_dxf;    /* S * D cone-loss gradient wrt xf */
    int *d_entail_pairs;    /* Bcap * MAX_PAIRS * 4 span pairs */
    int *d_entail_npairs;   /* Bcap pair counts */
    int nest_transition;
    size_t lo_nest_rot;
    float *d_nest_pre;     /* L * S * D pre-rotation hidden states */
    int tangent_flow;      /* per-level low-rank tangent flow (cfg.tangent_flow) */
    int tf_identity;       /* 1 = identity-flow matched control */
    size_t tf_rank;
    float tf_gain;
    size_t lo_tangent_flow;
    float *d_tf_pre;       /* L * S * D pre-flow level outputs */
    int nest_descriptor;
    int nest_desc_ctl;
    size_t lo_nest_desc;
    float *d_desc_rot;     /* L * D descriptor copy (pre-rotation) */
    float *d_desc_ldrot;   /* L * D rotated descriptor */
    float *d_desc_in;      /* L * D tanh map output */
    float *d_desc_ctx;     /* L * D additive next-level context */
    float *d_desc_sig;     /* L per-level spread sigma */
    float *d_desc_dsig;    /* L per-level d_sigma accumulator */
    float *d_desc_dctx;    /* D gradient of ctx */
    float *d_desc_dldr;    /* D descriptor ld_rot gradient scratch */
    int nest_boundary;
    int nest_boundary_k;
    int nest_boundary_ktot;
    size_t lo_nest_boundary;
    float *d_bn_pre;       /* L * S * D post-transition states for boundary VJP */


    unsigned long long h2d_bytes, d2h_bytes;
    size_t steps, tokens;
    size_t device_bytes;
    bool on_device;
    uint64_t adam_step;
    uint64_t base_tokens;
    double curve[WUBU_MODEL_MAX_LAYERS];
    double curve_attn[WUBU_MODEL_MAX_LAYERS];
    float alpha_host[WUBU_MODEL_MAX_LAYERS];
    int layer_transport;   /* inter-layer curvature transport (cfg.layer_transport) */
    float *d_tr_pre;       /* L * S * D pre-transport residual states */
    /* token-level curvature router */
    int curv_router_on;
    int curv_topk;
    float curv_max, curv_lo, curv_bal;
    size_t lo_curv_router;
    float *d_xr_in;    /* L * S * D  (pre-router residual) */
    float *d_xr_dr;    /* S * D      (balance-loss gradient wrt router input) */
    double *d_bal;     /* L * 6      (top-1 counts + probability sums per layer) */
    /* mixture-of-curvature sparse experts */
    int curv_moe_on;
    int moe_E, moe_k, moe_Fe;
    int moe_euclid;
    double moe_temp, moe_balance;
    size_t lo_moe_proto, lo_moe_curv;
    /* Ball-MoE sequence FFN (host adapter fallback) */
    int ball_moe_on;
    size_t lo_ball_moe;
    float *d_moe_cache;   /* L * per-layer MiCE cache */
    int *d_moe_sel;       /* L * S * k selected expert ids */
    double *d_moe_loads;  /* L * E routed token counts */
    int loxorel_on;
    float loxorel_beta, loxorel_eps;
    double *loxo_gamma, *loxo_eta, *loxo_omega;
    float *d_u_raw;       /* per-slot pre-LoxoRel u */
    size_t slot_cap;
    int einstein_on;
    float *d_ein_dy;
    WuBuModel *host_model;
    int lorentz_on;
    float *d_lor_base;
    float *d_lor_scores;
    float *d_lor_dxf;
    int huginn_on;
    uint32_t n_loops, loop_all_layers, huginn_pre_max, huginn_bptt;
    float loop_alpha, huginn_gamma_m, huginn_lambda_anc, huginn_gamma_a, huginn_bridge_angle;
    int huginn_bridge;
    size_t n_slots;
    uint32_t slot_phys[512];
    uint8_t slot_inject[512];
    uint8_t slot_detached[512];
    uint8_t slot_core[512];
    uint32_t slot_cycle[512];
    size_t prelude_slot;
    float *d_inj_z;
    float *d_inj_rr;
    float *d_anchor;
    float *d_dx_pre;
    int slot_training;
    /* Poincare-ball InfoNCE auxiliary objective */
    int ball_infonce_on;
    double ball_infonce_weight, ball_infonce_temp, ball_infonce_curv;
    uint32_t ball_infonce_stride;
};

/* Scratch layout for the ball-attention cache/backward path, one layer. */
typedef struct {
    float *xn_a, *rrms_a, *Uq, *Uk, *Uv, *y, *y_hop, *probs, *dy, *hop_dy;
    float *dUqF, *dUkF, *dUvF, *dxn, *attn_x;
    float *q, *k, *v, *knest, *vnest, *dq, *dk, *dv, *dkN, *dvN;
    double *dbeta, *dch;
} WuBuAttnLayerDev;

static size_t wubu_attn_layer_floats(size_t S, size_t D, size_t H, size_t max_slots)
{
    return 23u * S * D + S + S * H * max_slots;
}

static size_t wubu_attn_layer_doubles(size_t S, size_t D, size_t /*nnest*/, size_t H)
{
    (void)S; (void)D;
    return 2u * H;
}

static void wubu_attn_layer_ptrs(WuBuGpuTrainer *tr, size_t l, WuBuAttnLayerDev *p)
{
    const size_t S = tr->S, D = tr->D, H = tr->H;
    const size_t SD = S * D;
    const size_t max_slots = tr->attn_max_slots;
    float *f = tr->d_attn_scr + l * wubu_attn_layer_floats(S, D, H, max_slots);
    double *d = tr->d_attn_dbl + l * wubu_attn_layer_doubles(S, D, 0u, H);
    p->xn_a = f; f += SD;
    p->rrms_a = f; f += S;
    p->Uq = f; f += SD;
    p->Uk = f; f += SD;
    p->Uv = f; f += SD;
    p->y = f; f += SD;
    p->y_hop = f; f += SD;
    p->probs = f; f += S * H * max_slots;
    p->dy = f; f += SD;
    p->hop_dy = f; f += SD;
    p->dUqF = f; f += SD;
    p->dUkF = f; f += SD;
    p->dUvF = f; f += SD;
    p->dxn = f; f += SD;
    p->attn_x = f; f += SD;
    p->q = f; f += SD;
    p->k = f; f += SD;
    p->v = f; f += SD;
    p->knest = f; f += SD;
    p->vnest = f; f += SD;
    p->dq = f; f += SD;
    p->dk = f; f += SD;
    p->dv = f; f += SD;
    p->dkN = f; f += SD;
    p->dvN = f; f += SD;
    p->dbeta = d; d += H;
    p->dch = d; d += H;
}

typedef struct {
    float *kraw, *qraw, *vv, *o_all, *za, *zb, *alpha, *beta, *state;
    float *dkraw, *dqraw, *dvv, *dza, *dzb, *dout;
    double *dba, *dbb;
} WuBuDeltaLayerDev;

static size_t wubu_delta_layer_floats(size_t S, size_t DR, size_t H, size_t R)
{
    return 8u * S * DR + 6u * S * H + S * H * R * R;
}

static void wubu_delta_layer_ptrs(WuBuGpuTrainer *tr, size_t l, WuBuDeltaLayerDev *p)
{
    const size_t S = tr->S, H = tr->H, R = tr->delta_R, DR = tr->delta_DR;
    float *f = tr->d_delta_scr + l * wubu_delta_layer_floats(S, DR, H, R);
    double *d = tr->d_delta_dbl + l * 2u * H;
    p->kraw = f; f += S * DR;
    p->qraw = f; f += S * DR;
    p->vv = f; f += S * DR;
    p->o_all = f; f += S * DR;
    p->za = f; f += S * H;
    p->zb = f; f += S * H;
    p->alpha = f; f += S * H;
    p->beta = f; f += S * H;
    p->state = f; f += S * H * R * R;
    p->dkraw = f; f += S * DR;
    p->dqraw = f; f += S * DR;
    p->dvv = f; f += S * DR;
    p->dza = f; f += S * H;
    p->dzb = f; f += S * H;
    p->dout = f; f += S * DR;
    p->dba = d; d += H;
    p->dbb = d; d += H;
}

static double wubu_host_softplus_clamp_curv(double c_min, double c_max, double alpha)
{
    double cmin = c_min, cmax = c_max;
    if (cmin < 0.0) cmin = 0.0;
    if (cmin > cmax) { double tmp = cmin; cmin = cmax; cmax = tmp; }
    double floor = cmax * 1e-6;
    if (floor < 1e-12) floor = 1e-12;
    if (cmin < floor) cmin = floor;
    double s = 1.0 / (1.0 + exp(-alpha));
    double c = cmin + (cmax - cmin) * s;
    if (!isfinite(c)) return cmin;
    if (c < cmin) c = cmin;
    if (c > cmax) c = cmax;
    return c;
}

/* Register-tiled 64x64 GEMM tile (16x16 threads, 4x4 outputs per thread).
 * Same accumulate order as the scalar tile, ~4x the arithmetic intensity. */
__global__ void wubu_gemm_tiled_kernel(const float *A, const float *B, float *C,
                                       size_t M, size_t N, size_t K,
                                       size_t lda, size_t ldb, size_t ldc,
                                       float alpha, float beta,
                                       int transA, int transB)
{
    extern __shared__ float smem[];
    const int TM = 64, TN = 64, TK = 16;
    float *As = smem;
    float *Bs = smem + (size_t)TM * TK;
    const int tx = (int)threadIdx.x;
    const int ty = (int)threadIdx.y;
    const size_t row0 = (size_t)blockIdx.y * (size_t)TM;
    const size_t col0 = (size_t)blockIdx.x * (size_t)TN;
    const int ltid = ty * (int)blockDim.x + tx;
    const int nt = (int)(blockDim.x * blockDim.y);
    float acc[4][4];
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++) acc[i][j] = 0.0f;

    for (size_t k0 = 0; k0 < K; k0 += (size_t)TK) {
        for (int idx = ltid; idx < TM * TK; idx += nt) {
            int tr = idx / TK;
            int tk = idx % TK;
            size_t gr = row0 + (size_t)tr;
            size_t gk = k0 + (size_t)tk;
            float val = 0.0f;
            if (gr < M && gk < K)
                val = A[wubu_kmath_gemm_a_index(gr, gk, transA, lda)];
            As[idx] = val;
        }
        for (int idx = ltid; idx < TK * TN; idx += nt) {
            int tk = idx / TN;
            int tc = idx % TN;
            size_t gk = k0 + (size_t)tk;
            size_t gc = col0 + (size_t)tc;
            float val = 0.0f;
            if (gk < K && gc < N)
                val = B[wubu_kmath_gemm_b_index(gc, gk, transB, ldb)];
            Bs[idx] = val;
        }
        __syncthreads();
        for (int k = 0; k < TK; k++) {
            float av[4], bv[4];
            for (int i = 0; i < 4; i++) av[i] = As[(ty * 4 + i) * TK + k];
            for (int j = 0; j < 4; j++) bv[j] = Bs[k * TN + tx * 4 + j];
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < 4; j++)
                    acc[i][j] = wubu_kmath_gemm_fma(acc[i][j], av[i], bv[j]);
        }
        __syncthreads();
    }
    for (int i = 0; i < 4; i++) {
        size_t gr = row0 + (size_t)(ty * 4 + i);
        if (gr >= M) continue;
        for (int j = 0; j < 4; j++) {
            size_t gc = col0 + (size_t)(tx * 4 + j);
            if (gc >= N) continue;
            C[gr * ldc + gc] = wubu_kmath_gemm_epilogue(alpha, acc[i][j], beta,
                                                        C[gr * ldc + gc]);
        }
    }
}

static int wubu_cuda_dev_gemm(const float *dA, const float *dB, float *dC,
                              size_t M, size_t N, size_t K,
                              bool transA, bool transB,
                              size_t lda, size_t ldb, size_t ldc,
                              float alpha, float beta)
{
    if (M == 0u || N == 0u || K == 0u) return 0;
    if (M >= 32u && N >= 32u) {
        dim3 block(16u, 16u, 1u);
        dim3 grid((unsigned int)((N + 63u) / 64u),
                  (unsigned int)((M + 63u) / 64u), 1u);
        size_t smem = ((size_t)64u * 16u + (size_t)16u * 64u) * sizeof(float);
        wubu_gemm_tiled_kernel<<<grid, block, smem>>>(
            dA, dB, dC, M, N, K, lda, ldb, ldc, alpha, beta,
            transA ? 1 : 0, transB ? 1 : 0);
        return cuda_launch_checked();
    }
    const unsigned int TM = 16u, TN = 16u, TK = 16u;
    dim3 block(TN, TM, 1u);
    dim3 grid((unsigned int)((N + TN - 1u) / TN),
              (unsigned int)((M + TM - 1u) / TM), 1u);
    size_t smem = ((size_t)TM * TK + (size_t)TK * TN) * sizeof(float);
    wubu_gemm_kernel<<<grid, block, smem>>>(
        dA, dB, dC, M, N, K, lda, ldb, ldc, alpha, beta,
        transA ? 1 : 0, transB ? 1 : 0, (int)TM, (int)TN, (int)TK);
    return cuda_launch_checked();
}

#define WUBU_CUDA_GRID(n, block) \
    (unsigned int)(((size_t)(n) + (size_t)(block) - 1u) / (size_t)(block))

__global__ void wubu_complex_block_gemm_kernel(const float *X, const float *W,
                                               float *Y, size_t rows,
                                               size_t D, int accumulate)
{
    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    const size_t nb_out = D / 4u;
    if (nb_out == 0u || idx >= rows * nb_out) return;
    const size_t r = idx / nb_out;
    const size_t ob = idx % nb_out;
    const size_t nb_in = D / 4u;
    const float *xr = X + r * D;
    float y0 = 0.0f, y1 = 0.0f, y2 = 0.0f, y3 = 0.0f;
    for (size_t ib = 0; ib < nb_in; ib++) {
        const float *g = W + (ob * nb_in + ib) * 8u;
        const float *v = xr + ib * 4u;
        y0 += g[0]*v[0] - g[1]*v[1] + g[2]*v[2] - g[3]*v[3];
        y1 += g[1]*v[0] + g[0]*v[1] + g[3]*v[2] + g[2]*v[3];
        y2 += g[4]*v[0] - g[5]*v[1] + g[6]*v[2] - g[7]*v[3];
        y3 += g[5]*v[0] + g[4]*v[1] + g[7]*v[2] + g[6]*v[3];
    }
    float *yr = Y + r * D + ob * 4u;
    if (accumulate) {
        yr[0] += y0; yr[1] += y1; yr[2] += y2; yr[3] += y3;
    } else {
        yr[0] = y0; yr[1] = y1; yr[2] = y2; yr[3] = y3;
    }
}

__global__ void wubu_complex_block_bwd_dx_kernel(const float *DY, const float *W,
                                                 float *DX, size_t rows, size_t D)
{
    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    const size_t nb = D / 4u;
    if (nb == 0u || idx >= rows * nb) return;
    const size_t r = idx / nb;
    const size_t ib = idx % nb;
    const float *dr = DY + r * D;
    float *xr = DX + r * D + ib * 4u;
    float dx0 = 0.0f, dx1 = 0.0f, dx2 = 0.0f, dx3 = 0.0f;
    for (size_t ob = 0; ob < nb; ob++) {
        const float *g = W + (ob * nb + ib) * 8u;
        const float d0 = dr[ob * 4u + 0u], d1 = dr[ob * 4u + 1u];
        const float d2 = dr[ob * 4u + 2u], d3 = dr[ob * 4u + 3u];
        dx0 += g[0]*d0 + g[1]*d1 + g[4]*d2 + g[5]*d3;
        dx1 += -g[1]*d0 + g[0]*d1 - g[5]*d2 + g[4]*d3;
        dx2 += g[2]*d0 + g[3]*d1 + g[6]*d2 + g[7]*d3;
        dx3 += -g[3]*d0 + g[2]*d1 - g[7]*d2 + g[6]*d3;
    }
    const float old0 = xr[0], old1 = xr[1], old2 = xr[2], old3 = xr[3];
    xr[0] = old0 + dx0; xr[1] = old1 + dx1;
    xr[2] = old2 + dx2; xr[3] = old3 + dx3;
}

__global__ void wubu_complex_block_bwd_dw_kernel(const float *X, const float *DY,
                                                 float *DW, size_t rows, size_t D,
                                                 int accumulate)
{
    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    const size_t nb = D / 4u;
    if (nb == 0u || idx >= nb * nb) return;
    const size_t ob = idx / nb;
    const size_t ib = idx % nb;
    float dg[8] = {0,0,0,0,0,0,0,0};
    for (size_t r = 0; r < rows; r++) {
        const float *dr = DY + r * D + ob * 4u;
        const float *xr = X + r * D + ib * 4u;
        const float d0 = dr[0], d1 = dr[1], d2 = dr[2], d3 = dr[3];
        const float v0 = xr[0], v1 = xr[1], v2 = xr[2], v3 = xr[3];
        dg[0] += d0 * v0 + d1 * v1;
        dg[1] += -d0 * v1 + d1 * v0;
        dg[2] += d0 * v2 + d1 * v3;
        dg[3] += -d0 * v3 + d1 * v2;
        dg[4] += d2 * v0 + d3 * v1;
        dg[5] += -d2 * v1 + d3 * v0;
        dg[6] += d2 * v2 + d3 * v3;
        dg[7] += -d2 * v3 + d3 * v2;
    }
    float *dst = DW + idx * 8u;
    if (accumulate) {
        for (int k = 0; k < 8; k++) dst[k] += dg[k];
    } else {
        for (int k = 0; k < 8; k++) dst[k] = dg[k];
    }
}

static int wubu_cuda_complex_block_gemm(const float *dX, const float *dW,
                                        float *dY, size_t rows, size_t D,
                                        int accumulate)
{
    if (rows == 0u || D == 0u || (D % 4u) != 0u) return 0;
    const size_t nb = D / 4u;
    unsigned int block = 128u;
    unsigned int grid = WUBU_CUDA_GRID(rows * nb, block);
    wubu_complex_block_gemm_kernel<<<grid, block>>>(dX, dW, dY, rows, D, accumulate);
    return cuda_launch_checked();
}

static int wubu_cuda_complex_block_backward(const float *dX, const float *dW,
                                            const float *dY, float *dDX,
                                            float *dDW, size_t rows, size_t D,
                                            int acc_dx, int acc_dw)
{
    if (rows == 0u || D == 0u || (D % 4u) != 0u) return 0;
    const size_t nb = D / 4u;
    unsigned int block = 128u;
    if (acc_dx) {
        unsigned int grid = WUBU_CUDA_GRID(rows * nb, block);
        wubu_complex_block_bwd_dx_kernel<<<grid, block>>>(dY, dW, dDX, rows, D);
        if (cuda_launch_checked() != 0) return -1;
    }
    if (dDW) {
        unsigned int grid = WUBU_CUDA_GRID(nb * nb, block);
        wubu_complex_block_bwd_dw_kernel<<<grid, block>>>(dX, dY, dDW, rows, D, acc_dw);
    }
    return cuda_launch_checked();
}

static int wubu_cuda_adamw_seg(WuBuGpuTrainer *tr, const float *grad,
                               size_t off, size_t len,
                               double clip_scale, double beta1, double beta2,
                               double inv_bc2, double step_lr, double eps,
                               double wd_mul, int do_wd)
{
    if (len == 0u) return 0;
    unsigned int block = 256u;
    unsigned int grid = WUBU_CUDA_GRID(len, block);
    if (grid > 65535u) grid = 65535u;
    const double conformal_c = (tr->conformal_lr_on || tr->clip_boundary_on)
                                   ? tr->conformal_c : 0.0;
    const double conformal_exp = tr->conformal_lr_on ? tr->conformal_lr_exp : 0.0;
    const double max_tn = tr->clip_boundary_on ? tr->clip_boundary_max : 0.0;
    wubu_t_adamw_kernel<<<grid, block>>>(
        tr->d_params + off, tr->d_m + off, tr->d_v + off, grad + off, len,
        clip_scale, beta1, beta2, inv_bc2, step_lr, eps, wd_mul, do_wd,
        conformal_c, conformal_exp, max_tn, tr->conformal_lr_floor);
    return cuda_launch_checked();
}

/* Full-vector Riemannian AdamW for the vocabulary embedding / readout rows. */
static int wubu_cuda_riem_adamw_rows(WuBuGpuTrainer *tr, const float *grad,
                                     size_t off, size_t n_rows, size_t dim,
                                     double c, double lr, double beta1,
                                     double beta2, double inv_bc1,
                                     double inv_bc2, double eps,
                                     double weight_decay, double clip_scale,
                                     double max_tangent_norm, double lr_exp,
                                     double lr_floor)
{
    if (n_rows == 0u || dim == 0u) return 0;
    if (dim > WUBU_RIEM_ROW_MAX_D) return -1;
    unsigned int block = 64u;
    size_t smem = (9u * dim + (size_t)block) * sizeof(double);
    wubu_t_riem_adamw_rows_kernel<<<(unsigned int)n_rows, block, smem>>>(
        tr->d_params + off, tr->d_m + off, tr->d_v + off, grad + off,
        n_rows, dim, c, lr, inv_bc1, inv_bc2, clip_scale,
        beta1, beta2, eps, weight_decay, 1e-6,
        max_tangent_norm, lr_exp, lr_floor);
    return cuda_launch_checked();
}

/* Riemannian SGD with momentum on retained ball rows (CPU parity). */
static int wubu_cuda_rsgd_ball_rows(WuBuGpuTrainer *tr, const float *grad,
                                    size_t off, size_t n_rows, size_t dim,
                                    double c, double lr, double clip_scale,
                                    double momentum, double weight_decay,
                                    double max_grad_norm)
{
    if (n_rows == 0u || dim == 0u) return 0;
    if (dim > WUBU_RIEM_ROW_MAX_D) return -1;
    unsigned int block = 64u;
    size_t smem = (5u * dim + (size_t)block) * sizeof(double);
    wubu_t_rsgd_ball_rows_kernel<<<(unsigned int)n_rows, block, smem>>>(
        tr->d_params + off, tr->d_m + off, grad + off,
        n_rows, dim, c, lr, clip_scale, momentum, weight_decay,
        max_grad_norm, 1e-6);
    return cuda_launch_checked();
}

/* On-device Muon update for one hidden 2-D matrix: Nesterov momentum then
 * Newton-Schulz quintic orthogonalization, matching wubu_newton_schulz5. */
static int wubu_cuda_muon_matrix(WuBuGpuTrainer *tr, size_t off, size_t rows,
                                 size_t cols, double clip_scale, double lr,
                                 double weight_decay, double muon_beta,
                                 double step_muon_lr)
{
    const size_t n = rows * cols;
    if (n == 0u) return 0;
    float *G = tr->d_ns_scratch;
    float *X = G + tr->ns_max_mn;
    float *X_new = X + tr->ns_max_mn;
    float *A = X_new + tr->ns_max_mn;
    float *A2 = A + tr->ns_max_mm;
    float *B = A2 + tr->ns_max_mm;

    if (cudaMemset(tr->d_scalar, 0, sizeof(double)) != cudaSuccess) return -1;
    {
        unsigned int block = 256u;
        unsigned int grid = WUBU_CUDA_GRID(n, block);
        if (grid > 65535u) grid = 65535u;
        wubu_t_muon_mom_kernel<<<grid, block>>>(
            tr->d_grad + off, tr->d_muon + off, G, n, clip_scale, muon_beta,
            tr->d_scalar);
        if (cuda_launch_checked() != 0) return -1;
    }
    {
        const double ns_eps = 1e-7;
        const double ns_eps_floor = 1e-7;
        const double eps = (ns_eps > ns_eps_floor) ? ns_eps : ns_eps_floor;
        wubu_t_muon_prep_kernel<<<1u, 1u>>>(
            tr->d_scalar, tr->d_scalar + 1, tr->d_scalar + 4, eps);
        if (cuda_launch_checked() != 0) return -1;
    }

    const int transposed = (rows > cols) ? 1 : 0;
    const size_t m = transposed ? cols : rows;
    const size_t nn = transposed ? rows : cols;
    const size_t mn = m * nn;
    const size_t mm = m * m;
    {
        unsigned int block = 256u;
        unsigned int grid = WUBU_CUDA_GRID(n, block);
        if (grid > 65535u) grid = 65535u;
        wubu_t_muon_scale_kernel<<<grid, block>>>(
            G, X, rows, cols, transposed, tr->d_scalar + 1);
        if (cuda_launch_checked() != 0) return -1;
    }
    for (int it = 0; it < tr->ns_steps; it++) {
        if (wubu_cuda_dev_gemm(X, X, A, m, m, nn, false, true, nn, nn, m,
                               1.0f, 0.0f) != 0) return -1;
        if (wubu_cuda_dev_gemm(A, A, A2, m, m, m, false, false, m, m, m,
                               1.0f, 0.0f) != 0) return -1;
        {
            unsigned int block = 256u;
            unsigned int grid = WUBU_CUDA_GRID(mm, block);
            if (grid > 65535u) grid = 65535u;
            wubu_t_ns_b_kernel<<<grid, block>>>(A, A2, B, mm, tr->ns_b, tr->ns_c);
            if (cuda_launch_checked() != 0) return -1;
        }
        if (wubu_cuda_dev_gemm(B, X, X_new, m, nn, m, false, false, m, nn, nn,
                               1.0f, 0.0f) != 0) return -1;
        {
            unsigned int block = 256u;
            unsigned int grid = WUBU_CUDA_GRID(mn, block);
            if (grid > 65535u) grid = 65535u;
            wubu_t_ns_axpy_kernel<<<grid, block>>>(X, X_new, mn, tr->ns_a);
            if (cuda_launch_checked() != 0) return -1;
        }
        float *swap = X;
        X = X_new;
        X_new = swap;
    }
    {
        unsigned int block = 256u;
        unsigned int grid = WUBU_CUDA_GRID(n, block);
        if (grid > 65535u) grid = 65535u;
        wubu_t_muon_store_kernel<<<grid, block>>>(X, G, rows, cols, transposed);
        if (cuda_launch_checked() != 0) return -1;
    }

    const double shape_scale = sqrt(fmax(1.0, (double)rows / (double)cols));
    const double scale = step_muon_lr * shape_scale;
    const int do_wd = (weight_decay > 0.0) ? 1 : 0;
    const double wd_mul = do_wd ? (1.0 - lr * weight_decay) : 1.0;
    {
        unsigned int block = 256u;
        unsigned int grid = WUBU_CUDA_GRID(n, block);
        if (grid > 65535u) grid = 65535u;
        wubu_t_muon_apply_kernel<<<grid, block>>>(
            tr->d_params + off, G, n, scale, wd_mul, do_wd);
        if (cuda_launch_checked() != 0) return -1;
    }
    return 0;
}

/* Reads the per-layer curvature parameters back to the host once per step so
 * the recurrence kernels do not issue a blocking copy for every window. */
static int wubu_cuda_fetch_curvatures(WuBuGpuTrainer *tr)
{
    for (size_t l = 0; l < tr->L && l < WUBU_MODEL_MAX_LAYERS; l++) {
        const size_t base = tr->off_layers + l * tr->layer_stride;
        float alpha_f = 0.0f;
        if (cudaMemcpy(&alpha_f, tr->d_params + base + tr->lo_alpha_c,
                       sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
            return -1;
        tr->alpha_host[l] = alpha_f;
        tr->curve[l] = wubu_t_curvature_host((double)alpha_f, tr->c_min_base,
                                             tr->c_min_ratio, (unsigned int)l);
        tr->curve_attn[l] = wubu_host_softplus_clamp_curv(tr->attn_c_min,
                                                          tr->attn_c_max,
                                                          (double)alpha_f);
    }
    tr->d2h_bytes += (unsigned long long)tr->L * sizeof(float);
    return 0;
}

/* ========================================================================== */
/* Hybrid ball-SSM (nested multi-ball Poincare recurrence)                    */
/* ========================================================================== */

#define WUBU_SSM_MAX_K 8u
#define WUBU_SSM_BLOCK 256u

static __device__ __forceinline__ float wubu_ssm_block_reduce(float *smem, int tid,
                                                              int nt, float value)
{
    smem[tid] = value;
    __syncthreads();
    for (int stride = nt >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) smem[tid] += smem[tid + stride];
        __syncthreads();
    }
    float result = smem[0];
    __syncthreads();
    return result;
}

static __device__ __forceinline__ float wubu_ssm_sigmoid(float x)
{
    if (x >= 0.0f) {
        float e = expf(-x);
        return 1.0f / (1.0f + e);
    }
    float e = expf(x);
    return e / (1.0f + e);
}

__global__ void wubu_t_ssm_fwd_kernel(
    const float *xc,
    const float *wc, const float *bc, const float *wd, const float *bd,
    const float *wg, const float *bg, const float *wi, const float *bi,
    const float *log_curv, const float *gate_logits,
    float *hstate, float *clip_scale, float *out,
    int T, int D, int K,
    float base_curv, float cmin, float cmax, float dmin, float dmax,
    float state_clip, float output_gain, float tangent_scale,
    float max_norm_ratio, float eps)
{
    __shared__ float ssm_red[WUBU_SSM_BLOCK];
    const int tid = (int)threadIdx.x;
    const int nt = (int)blockDim.x;
    const int b = (int)blockIdx.x;
    const float phi = 1.6180339887498948482f;
    float weight[WUBU_SSM_MAX_K];
    float curv[WUBU_SSM_MAX_K];
    if (K <= 1) {
        weight[0] = 1.0f;
        curv[0] = base_curv;
        if (log_curv) curv[0] *= expf(log_curv[0]);
    } else {
        float best = gate_logits ? gate_logits[0] : 0.0f;
        for (int k = 1; k < K; k++) {
            if (gate_logits && gate_logits[k] > best) best = gate_logits[k];
        }
        float total = 0.0f;
        for (int k = 0; k < K; k++) {
            float v = gate_logits ? expf(gate_logits[k] - best) : 1.0f;
            weight[k] = v;
            total += v;
        }
        if (!(total > 0.0f)) total = 1.0f;
        for (int k = 0; k < K; k++) weight[k] /= total;
        float center = 0.5f * (float)(K - 1);
        for (int k = 0; k < K; k++) {
            float c = base_curv * powf(phi, (float)k - center);
            if (log_curv) c *= expf(log_curv[k]);
            curv[k] = c;
        }
    }
    float h = 0.0f;
    for (int t = 0; t < T; t++) {
        const int row = b * T + t;
        const int off = row * D + tid;
        if (tid < D) {
            float xv = xc[row * D + tid];
            float cpre = wc[tid] * xv + bc[tid];
            float dpre = wd[tid] * xv + bd[tid];
            float gpre = wg[tid] * xv + bg[tid];
            float drive = wi[tid] * xv + bi[tid];
            float cval = cmin + (cmax - cmin) * wubu_ssm_sigmoid(cpre);
            float dval = dmin + (dmax - dmin) * wubu_ssm_sigmoid(dpre);
            float gval = wubu_ssm_sigmoid(gpre);
            float a = cval * dval;
            float u = drive * gval;
            h = a * h + u;
        }
        float n2 = wubu_ssm_block_reduce(ssm_red, tid, nt,
                                         (tid < D) ? h * h : 0.0f);
        float norm = sqrtf(n2);
        float cscale = 1.0f;
        if (norm > state_clip && norm > eps) {
            cscale = state_clip / norm;
            h *= cscale;
            norm = state_clip;
        }
        if (tid < D) {
            hstate[off] = h;
            clip_scale[row] = cscale;
        }
        float y = 0.0f;
        for (int k = 0; k < K; k++) {
            float ball = 0.0f;
            float root = sqrtf(curv[k]);
            float vn = tangent_scale * norm;
            if (vn > eps) {
                float factor = tanhf(0.5f * root * vn) / (root * vn);
                ball = (tangent_scale * h) * factor;
                float ball_norm = factor * vn;
                float allowed = max_norm_ratio / root;
                if (ball_norm > allowed && ball_norm > 0.0f) {
                    ball *= allowed / ball_norm;
                }
            }
            if (tid < D) y += weight[k] * output_gain * ball;
        }
        if (tid < D) out[off] += y;
    }
}

__global__ void wubu_t_ssm_bwd_kernel(
    const float *xc,
    const float *wc, const float *bc, const float *wd, const float *bd,
    const float *wg, const float *bg, const float *wi, const float *bi,
    const float *log_curv, const float *gate_logits,
    const float *hstate, const float *clip_scale, const float *dy,
    float *dxc,
    float *g_wc, float *g_bc, float *g_wd, float *g_bd,
    float *g_wg, float *g_bg, float *g_wi, float *g_bi,
    float *g_curv, float *g_gate,
    int T, int D, int K,
    float base_curv, float cmin, float cmax, float dmin, float dmax,
    float state_clip, float output_gain, float tangent_scale,
    float max_norm_ratio, float eps)
{
    __shared__ float ssm_red[WUBU_SSM_BLOCK];
    const int tid = (int)threadIdx.x;
    const int nt = (int)blockDim.x;
    const int b = (int)blockIdx.x;
    const float phi = 1.6180339887498948482f;
    float weight[WUBU_SSM_MAX_K];
    float curv[WUBU_SSM_MAX_K];
    if (K <= 1) {
        weight[0] = 1.0f;
        curv[0] = base_curv;
        if (log_curv) curv[0] *= expf(log_curv[0]);
    } else {
        float best = gate_logits ? gate_logits[0] : 0.0f;
        for (int k = 1; k < K; k++) {
            if (gate_logits && gate_logits[k] > best) best = gate_logits[k];
        }
        float total = 0.0f;
        for (int k = 0; k < K; k++) {
            float v = gate_logits ? expf(gate_logits[k] - best) : 1.0f;
            weight[k] = v;
            total += v;
        }
        if (!(total > 0.0f)) total = 1.0f;
        for (int k = 0; k < K; k++) weight[k] /= total;
        float center = 0.5f * (float)(K - 1);
        for (int k = 0; k < K; k++) {
            float c = base_curv * powf(phi, (float)k - center);
            if (log_curv) c *= expf(log_curv[k]);
            curv[k] = c;
        }
    }
    float dcurv[WUBU_SSM_MAX_K];
    float dgw[WUBU_SSM_MAX_K];
    for (int k = 0; k < K; k++) { dcurv[k] = 0.0f; dgw[k] = 0.0f; }
    float gp[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float gh_carry = 0.0f;
    const float contraction_range = cmax - cmin;
    const float decay_range = dmax - dmin;
    for (int t = T - 1; t >= 0; t--) {
        const int row = b * T + t;
        const int off = row * D + tid;
        float ht = (tid < D) ? hstate[off] : 0.0f;
        float norm2 = wubu_ssm_block_reduce(ssm_red, tid, nt,
                                            (tid < D) ? ht * ht : 0.0f);
        float norm = sqrtf(norm2);
        float dout = (tid < D) ? dy[off] : 0.0f;
        float gtotal = gh_carry;
        float vn = tangent_scale * norm;
        for (int k = 0; k < K; k++) {
            float root = sqrtf(curv[k]);
            float factor = 0.0f;
            float ball = 0.0f;
            if (vn > eps) {
                factor = tanhf(0.5f * root * vn) / (root * vn);
                ball = (tangent_scale * ht) * factor;
            }
            float term = (tid < D) ? dout * output_gain * ball : 0.0f;
            float dwk = wubu_ssm_block_reduce(ssm_red, tid, nt, term);
            dgw[k] += dwk;
            float gball = weight[k] * dout * output_gain;
            if (vn > eps) {
                float q = root;
                float u = 0.5f * q * vn;
                float th = tanhf(u);
                float radial = th / (q * vn);
                float rder = (0.5f * q * (1.0f - th * th) * vn - th) /
                             (q * vn * vn);
                float dot = wubu_ssm_block_reduce(
                    ssm_red, tid, nt,
                    (tid < D) ? (tangent_scale * ht) * gball : 0.0f);
                float gv = radial * gball + rder * (dot / vn) * (tangent_scale * ht);
                gtotal += tangent_scale * gv;
                float sech2 = 1.0f - th * th;
                float df_dq = (0.5f * q * vn * vn * sech2 - th * vn) / (q * q * vn * vn);
                float df_dc = df_dq / (2.0f * q);
                if (tid < D) {
                    dcurv[k] += gball * (tangent_scale * ht) * df_dc;
                }
            } else if (tid < D) {
                gtotal += tangent_scale * 0.5f * gball;
            }
        }
        float cscale = clip_scale[row];
        if (cscale < 1.0f && norm > 0.0f) {
            float dot = wubu_ssm_block_reduce(
                ssm_red, tid, nt, (tid < D) ? ht * gtotal : 0.0f);
            if (tid < D) {
                gtotal = cscale * (gtotal - (dot / (norm * norm)) * ht);
            }
        }
        if (tid < D) {
            float xv = xc[row * D + tid];
            float cpre = wc[tid] * xv + bc[tid];
            float dpre = wd[tid] * xv + bd[tid];
            float gpre = wg[tid] * xv + bg[tid];
            float drive = wi[tid] * xv + bi[tid];
            float csig = wubu_ssm_sigmoid(cpre);
            float dsig = wubu_ssm_sigmoid(dpre);
            float gsig = wubu_ssm_sigmoid(gpre);
            float cval = cmin + contraction_range * csig;
            float dval = dmin + decay_range * dsig;
            float a = cval * dval;
            float prev = (t > 0) ? hstate[(row - 1) * D + tid] : 0.0f;
            float ga = gtotal * prev;
            float gcon = ga * dval;
            float gdec = ga * cval;
            float gcpre = gcon * contraction_range * csig * (1.0f - csig);
            float gdpre = gdec * decay_range * dsig * (1.0f - dsig);
            float gdrive = gtotal * gsig;
            float ggpre = gtotal * drive * gsig * (1.0f - gsig);
            dxc[row * D + tid] += gcpre * wc[tid] + gdpre * wd[tid] +
                                  ggpre * wg[tid] + gdrive * wi[tid];
            gp[0] += gcpre * xv;
            gp[1] += gcpre;
            gp[2] += gdpre * xv;
            gp[3] += gdpre;
            gp[4] += ggpre * xv;
            gp[5] += ggpre;
            gp[6] += gdrive * xv;
            gp[7] += gdrive;
            gh_carry = a * gtotal;
        }
    }
    if (tid < D) {
        if (g_wc) atomicAdd(g_wc + tid, gp[0]);
        if (g_bc) atomicAdd(g_bc + tid, gp[1]);
        if (g_wd) atomicAdd(g_wd + tid, gp[2]);
        if (g_bd) atomicAdd(g_bd + tid, gp[3]);
        if (g_wg) atomicAdd(g_wg + tid, gp[4]);
        if (g_bg) atomicAdd(g_bg + tid, gp[5]);
        if (g_wi) atomicAdd(g_wi + tid, gp[6]);
        if (g_bi) atomicAdd(g_bi + tid, gp[7]);
    }
    if (K > 1 && (g_curv || g_gate)) {
        float total = 0.0f;
        for (int k = 0; k < K; k++) total += weight[k] * dgw[k];
        for (int k = 0; k < K; k++) {
            float dck = wubu_ssm_block_reduce(ssm_red, tid, nt, dcurv[k]);
            float dgk = wubu_ssm_block_reduce(ssm_red, tid, nt,
                                              weight[k] * (dgw[k] - total));
            if (tid == 0) {
                if (g_curv) atomicAdd(g_curv + k, dck * curv[k]);
                if (g_gate) atomicAdd(g_gate + k, dgk);
            }
        }
    }
}

static int wubu_cuda_ssm_layer_forward(WuBuGpuTrainer *tr, size_t l, size_t slot,
                                       size_t T, size_t B)
{
    const size_t D = tr->D;
    const size_t rows = B * T;
    const size_t base = tr->off_layers + l * tr->layer_stride;
    double base_curv = (tr->ssm_curvature > 0.0) ? tr->ssm_curvature : tr->curve[l];
    if (!(base_curv > 0.0)) base_curv = 1.0;
    const int K = (int)((tr->ssm_nested_balls > 1u) ? tr->ssm_nested_balls : 1u);
    const float *log_curv = (K > 1) ? tr->d_params + base + tr->lo_ssm_nested_curv : NULL;
    const float *gate_logits = (K > 1) ? tr->d_params + base + tr->lo_ssm_nested_gate : NULL;
    wubu_t_ssm_fwd_kernel<<<(unsigned int)B, WUBU_SSM_BLOCK>>>(
        tr->d_xc + slot * rows * D,
        tr->d_params + base + tr->lo_ssm_contraction_w,
        tr->d_params + base + tr->lo_ssm_contraction_b,
        tr->d_params + base + tr->lo_ssm_decay_w,
        tr->d_params + base + tr->lo_ssm_decay_b,
        tr->d_params + base + tr->lo_ssm_gate_w,
        tr->d_params + base + tr->lo_ssm_gate_b,
        tr->d_params + base + tr->lo_ssm_in_w,
        tr->d_params + base + tr->lo_ssm_in_b,
        log_curv, gate_logits,
        tr->d_ssm_hstate + slot * rows * D,
        tr->d_ssm_clip + slot * rows,
        tr->d_x1 + slot * rows * D,
        (int)T, (int)D, K, (float)base_curv,
        (float)tr->ssm_cmin, (float)tr->ssm_cmax,
        (float)tr->ssm_dmin, (float)tr->ssm_dmax,
        (float)tr->ssm_state_clip, (float)tr->ssm_output_gain,
        (float)tr->ssm_tangent_scale, (float)tr->ssm_max_norm_ratio,
        (float)tr->ssm_eps);
    if (cuda_launch_checked() != 0) return -1;
    return 0;
}

static int wubu_cuda_ssm_layer_backward(WuBuGpuTrainer *tr, size_t l, size_t slot,
                                        size_t T, size_t B)
{
    const size_t D = tr->D;
    const size_t rows = B * T;
    const size_t base = tr->off_layers + l * tr->layer_stride;
    double base_curv = (tr->ssm_curvature > 0.0) ? tr->ssm_curvature : tr->curve[l];
    if (!(base_curv > 0.0)) base_curv = 1.0;
    const int K = (int)((tr->ssm_nested_balls > 1u) ? tr->ssm_nested_balls : 1u);
    const float *log_curv = (K > 1) ? tr->d_params + base + tr->lo_ssm_nested_curv : NULL;
    const float *gate_logits = (K > 1) ? tr->d_params + base + tr->lo_ssm_nested_gate : NULL;
    float *g_curv = (K > 1) ? tr->d_grad + base + tr->lo_ssm_nested_curv : NULL;
    float *g_gate = (K > 1) ? tr->d_grad + base + tr->lo_ssm_nested_gate : NULL;
    wubu_t_ssm_bwd_kernel<<<(unsigned int)B, WUBU_SSM_BLOCK>>>(
        tr->d_xc + slot * rows * D,
        tr->d_params + base + tr->lo_ssm_contraction_w,
        tr->d_params + base + tr->lo_ssm_contraction_b,
        tr->d_params + base + tr->lo_ssm_decay_w,
        tr->d_params + base + tr->lo_ssm_decay_b,
        tr->d_params + base + tr->lo_ssm_gate_w,
        tr->d_params + base + tr->lo_ssm_gate_b,
        tr->d_params + base + tr->lo_ssm_in_w,
        tr->d_params + base + tr->lo_ssm_in_b,
        log_curv, gate_logits,
        tr->d_ssm_hstate + slot * rows * D,
        tr->d_ssm_clip + slot * rows,
        tr->d_ssm_dy,
        tr->d_dxc,
        tr->d_grad + base + tr->lo_ssm_contraction_w,
        tr->d_grad + base + tr->lo_ssm_contraction_b,
        tr->d_grad + base + tr->lo_ssm_decay_w,
        tr->d_grad + base + tr->lo_ssm_decay_b,
        tr->d_grad + base + tr->lo_ssm_gate_w,
        tr->d_grad + base + tr->lo_ssm_gate_b,
        tr->d_grad + base + tr->lo_ssm_in_w,
        tr->d_grad + base + tr->lo_ssm_in_b,
        g_curv, g_gate,
        (int)T, (int)D, K, (float)base_curv,
        (float)tr->ssm_cmin, (float)tr->ssm_cmax,
        (float)tr->ssm_dmin, (float)tr->ssm_dmax,
        (float)tr->ssm_state_clip, (float)tr->ssm_output_gain,
        (float)tr->ssm_tangent_scale, (float)tr->ssm_max_norm_ratio,
        (float)tr->ssm_eps);
    if (cuda_launch_checked() != 0) return -1;
    return 0;
}


/* ------------------------------------------------------------------------- */
/* On-manifold Poincare ball flow-matching auxiliary kernels (CPU parity).    */
/* ------------------------------------------------------------------------- */
#define WUBU_BF_MAXD 256

__device__ static uint64_t wubu_bf_mix64(uint64_t z)
{
    z += 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

__device__ static double wubu_bf_uniform(uint64_t seed, uint64_t idx)
{
    uint64_t h = wubu_bf_mix64(seed ^ (idx * 0xD1B54A32D192ED03ULL));
    return (double)(h >> 11) * (1.0 / 9007199254740992.0);
}

__device__ static double wubu_bf_normal(uint64_t seed, uint64_t idx)
{
    uint64_t s = wubu_bf_mix64(seed ^ (idx * 0x9E3779B97F4A7C15ULL));
    uint64_t a = wubu_bf_mix64(s);
    uint64_t b = wubu_bf_mix64(s ^ 0xA5A5A5A5A5A5A5A5ULL);
    double u1 = ((double)(a >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    double u2 = (double)(b >> 11) * (1.0 / 9007199254740992.0);
    return sqrt(-2.0 * log(u1)) * cos(6.28318530717958647692 * u2);
}

__device__ static double wubu_bf_norm2(const double *x, size_t d)
{
    double s = 0.0;
    for (size_t i = 0; i < d; i++) s += x[i] * x[i];
    return s;
}

__device__ static double wubu_bf_conformal(double c, const double *x, size_t d)
{
    return 2.0 / (1.0 - c * wubu_bf_norm2(x, d));
}

__device__ static double wubu_bf_tanh_over_u(double u)
{
    if (fabs(u) < 1e-7) return 1.0 - u * u / 3.0;
    return tanh(u) / u;
}

__device__ static double wubu_bf_atanh_over_u(double u)
{
    if (fabs(u) < 1e-7) return 1.0 + u * u / 3.0;
    return atanh(u) / u;
}

__device__ static void wubu_bf_mobius_add(double c, const double *u, const double *v,
                                          double *out, size_t d)
{
    double uu = wubu_bf_norm2(u, d), vv = wubu_bf_norm2(v, d), uv = 0.0;
    for (size_t i = 0; i < d; i++) uv += u[i] * v[i];
    double den = 1.0 + 2.0 * c * uv + c * c * uu * vv;
    if (den < 1e-12) den = 1e-12;
    double au = 1.0 + 2.0 * c * uv + c * vv;
    double av = 1.0 - c * uu;
    for (size_t i = 0; i < d; i++) out[i] = (au * u[i] + av * v[i]) / den;
}

__device__ static double wubu_bf_smooth_scale(double c, const double *x, size_t d)
{
    if (!(c > 0.0) || !isfinite(c)) c = 1.0;
    double r = sqrt(wubu_bf_norm2(x, d));
    double L = sqrt((1.0 - 1e-6) / c);
    if (r <= 1e-12) return 1.0;
    return L * tanh(r / sqrt((double)d)) / r;
}

__device__ static void wubu_bf_smooth_project(double c, const double *x, double *u, size_t d)
{
    double h = wubu_bf_smooth_scale(c, x, d);
    for (size_t i = 0; i < d; i++) u[i] = x[i] * h;
}

__device__ static void wubu_bf_smooth_project_bwd(double c, const double *x,
                                                  const double *du, double *dx_acc,
                                                  size_t d)
{
    if (!(c > 0.0) || !isfinite(c)) c = 1.0;
    double r2 = wubu_bf_norm2(x, d);
    double r = sqrt(r2);
    double L = sqrt((1.0 - 1e-6) / c);
    double s = sqrt((double)d);
    double h = 1.0, hp = 0.0;
    if (r > 1e-12) {
        double th = tanh(r / s);
        double phi = L * th;
        h = phi / r;
        double dphi = (L / s) * (1.0 - th * th);
        hp = (dphi * r - phi) / (r * r);
    }
    double dot = 0.0;
    for (size_t i = 0; i < d; i++) dot += x[i] * du[i];
    double coef = (r > 1e-12) ? (hp * dot / r) : 0.0;
    for (size_t i = 0; i < d; i++) dx_acc[i] += h * du[i] + coef * x[i];
}

__device__ static void wubu_bf_barrier(double c, double eps, const double *x,
                                       double *out, size_t d)
{
    double t = sqrt(c * wubu_bf_norm2(x, d));
    double t0 = 1.0 - eps;
    double g = 1.0;
    if (t > t0 && t > 0.0) {
        double span = 1.0 - t0;
        if (span < 1e-12) span = 1e-12;
        double e = exp(-(t - t0) / span);
        double tp = t0 + span * (1.0 - e);
        g = tp / t;
    }
    for (size_t i = 0; i < d; i++) out[i] = g * x[i];
}

__device__ static void wubu_bf_barrier_bwd(double c, double eps, const double *x,
                                           const double *dy, double *dx_acc, size_t d)
{
    double nsq = wubu_bf_norm2(x, d);
    double t = sqrt(c * nsq);
    double t0 = 1.0 - eps;
    double g = 1.0, dg = 0.0;
    if (t > t0 && t > 0.0) {
        double span = 1.0 - t0;
        if (span < 1e-12) span = 1e-12;
        double e = exp(-(t - t0) / span);
        double tp = t0 + span * (1.0 - e);
        g = tp / t;
        dg = (tp - t * e) / (t * t);
    }
    double dot = 0.0;
    for (size_t i = 0; i < d; i++) dot += dy[i] * x[i];
    double coef = (t > 0.0) ? (dg * c / t) * dot : 0.0;
    for (size_t i = 0; i < d; i++) dx_acc[i] += g * dy[i] + coef * x[i];
}

__device__ static void wubu_bf_mobius_add_bwd(double c, const double *u, const double *v,
                                              const double *dy, double *du_out,
                                              double *dv_out, size_t d)
{
    double uu = wubu_bf_norm2(u, d), vv = wubu_bf_norm2(v, d), uv = 0.0;
    for (size_t i = 0; i < d; i++) uv += u[i] * v[i];
    double A = 1.0 + 2.0 * c * uv + c * vv;
    double B = 1.0 - c * uu;
    double D = 1.0 + 2.0 * c * uv + c * c * uu * vv;
    if (D < 1e-8) D = 1e-8;
    double invD = 1.0 / D;
    double gu = 0.0, gv = 0.0, gy = 0.0;
    for (size_t i = 0; i < d; i++) {
        double gi = dy[i] * invD;
        double yi = (A * u[i] + B * v[i]) * invD;
        gu += gi * u[i];
        gv += gi * v[i];
        gy += gi * yi;
    }
    double dA = gu, dB = gv, dD = -gy;
    double duu = -c * dB + c * c * vv * dD;
    double dvv = c * dA + c * c * uu * dD;
    double duv = 2.0 * c * dA + 2.0 * c * dD;
    for (size_t i = 0; i < d; i++) {
        double gi = dy[i] * invD;
        du_out[i] = A * gi + 2.0 * duu * u[i] + duv * v[i];
        dv_out[i] = B * gi + 2.0 * dvv * v[i] + duv * u[i];
    }
}

__device__ static void wubu_bf_exp_x(double c, const double *x, const double *v,
                                     double *out, size_t d)
{
    double nv = sqrt(wubu_bf_norm2(v, d));
    if (nv < 1e-12) { for (size_t i = 0; i < d; i++) out[i] = x[i]; return; }
    double lam = wubu_bf_conformal(c, x, d);
    double coeff = 0.5 * lam * wubu_bf_tanh_over_u(0.5 * sqrt(c) * lam * nv);
    double second[WUBU_BF_MAXD];
    for (size_t i = 0; i < d; i++) second[i] = coeff * v[i];
    wubu_bf_mobius_add(c, x, second, out, d);
}

__device__ static void wubu_bf_exp_x_bwd(double c, const double *x, const double *v,
                                         const double *dy, double *dx_out,
                                         double *dv_out, size_t d)
{
    double nv = sqrt(wubu_bf_norm2(v, d));
    if (nv < 1e-12) {
        for (size_t i = 0; i < d; i++) { dx_out[i] = dy[i]; dv_out[i] = dy[i]; }
        return;
    }
    double xx = wubu_bf_norm2(x, d);
    double denom = 1.0 - c * xx;
    if (denom < 1e-12) denom = 1e-12;
    double lam_x = 2.0 / denom;
    double u = 0.5 * sqrt(c) * lam_x * nv;
    double th = tanh(u);
    double sech2 = 1.0 - th * th;
    double coeff = th / (sqrt(c) * nv);
    double s[WUBU_BF_MAXD], ds[WUBU_BF_MAXD];
    for (size_t i = 0; i < d; i++) s[i] = coeff * v[i];
    wubu_bf_mobius_add_bwd(c, x, s, dy, dx_out, ds, d);
    double d_coeff = 0.0;
    for (size_t i = 0; i < d; i++) d_coeff += ds[i] * v[i];
    double d_th = d_coeff / (sqrt(c) * nv);
    double d_u = d_th * sech2;
    double d_lam_x = d_u * (0.5 * sqrt(c) * nv);
    double d_nv = d_u * (0.5 * sqrt(c) * lam_x) - d_coeff * coeff / nv;
    double nv_coef = d_nv / nv;
    double x_coef = d_lam_x * lam_x * lam_x * c;
    for (size_t i = 0; i < d; i++) {
        dv_out[i] = coeff * ds[i] + nv_coef * v[i];
        dx_out[i] += x_coef * x[i];
    }
}

__device__ static void wubu_bf_log_x(double c, const double *x, const double *y,
                                     double *out, size_t d)
{
    double negx[WUBU_BF_MAXD], u[WUBU_BF_MAXD];
    for (size_t i = 0; i < d; i++) negx[i] = -x[i];
    wubu_bf_mobius_add(c, negx, y, u, d);
    double nu = sqrt(wubu_bf_norm2(u, d));
    double lam = wubu_bf_conformal(c, x, d);
    double arg = sqrt(c) * nu;
    if (arg >= 1.0 - 1e-12) arg = 1.0 - 1e-12;
    double coeff = (2.0 / lam) * wubu_bf_atanh_over_u(arg);
    for (size_t i = 0; i < d; i++) out[i] = coeff * u[i];
}

__device__ static void wubu_bf_log_x_bwd(double c, const double *x, const double *y,
                                         const double *dv, double *dx_out,
                                         double *dy_out, size_t d)
{
    double negx[WUBU_BF_MAXD], u[WUBU_BF_MAXD];
    for (size_t i = 0; i < d; i++) negx[i] = -x[i];
    wubu_bf_mobius_add(c, negx, y, u, d);
    double sc = sqrt(c);
    double nu = sqrt(wubu_bf_norm2(u, d));
    double lam = wubu_bf_conformal(c, x, d);
    double arg = sc * nu;
    if (arg >= 1.0 - 1e-12) arg = 1.0 - 1e-12;
    double h = wubu_bf_atanh_over_u(arg);
    double hp = 1.0;
    if (fabs(arg) > 1e-7) {
        hp = (arg / (1.0 - arg * arg) - atanh(arg)) / (arg * arg);
    } else {
        hp = 2.0 * arg / 3.0;
    }
    double k = (2.0 / lam) * h;
    double dot = 0.0;
    for (size_t i = 0; i < d; i++) dot += dv[i] * u[i];
    double dL_dk = dot;
    double dL_dlam = -dot * k / lam;
    double dL_dnu = dL_dk * (2.0 / lam) * hp * sc;
    double nu_coef = (nu > 1e-300) ? (dL_dnu / nu) : 0.0;
    double du[WUBU_BF_MAXD];
    for (size_t i = 0; i < d; i++) du[i] = k * dv[i] + nu_coef * u[i];
    double dneg[WUBU_BF_MAXD];
    wubu_bf_mobius_add_bwd(c, negx, y, du, dneg, dy_out, d);
    double dlam_c = dL_dlam * c * lam * lam;
    for (size_t i = 0; i < d; i++) dx_out[i] = -dneg[i] + dlam_c * x[i];
}

/* Hyperbolic VAE helpers: origin exp/log maps on the Poincare ball. */
__device__ static void wubu_bf_exp_zero(double c, const double *v, double *out, size_t d)
{
    double sc = sqrt(c);
    double nv = sqrt(wubu_bf_norm2(v, d));
    if (nv < 1e-12) {
        for (size_t i = 0; i < d; i++) out[i] = v[i];
        return;
    }
    double th = tanh(sc * nv);
    double coeff = th / (sc * nv);
    for (size_t i = 0; i < d; i++) out[i] = coeff * v[i];
}

__device__ static void wubu_bf_exp_zero_bwd(double c, const double *v, const double *dy,
                                            double *dv_out, size_t d)
{
    double sc = sqrt(c);
    double nv = sqrt(wubu_bf_norm2(v, d));
    if (nv < 1e-12) {
        for (size_t i = 0; i < d; i++) dv_out[i] = dy[i];
        return;
    }
    double u = sc * nv;
    double th = tanh(u);
    double h = th / u;
    double sech2 = 1.0 - th * th;
    double hp = (u * sech2 - th) / (u * u);
    double dot = 0.0;
    for (size_t i = 0; i < d; i++) dot += dy[i] * v[i];
    double coef = (hp * sc / nv) * dot;
    for (size_t i = 0; i < d; i++) dv_out[i] = h * dy[i] + coef * v[i];
}

__device__ static void wubu_bf_log_zero(double c, const double *y, double *out, size_t d)
{
    double sc = sqrt(c);
    double ny = sqrt(wubu_bf_norm2(y, d));
    if (ny < 1e-12) {
        for (size_t i = 0; i < d; i++) out[i] = y[i];
        return;
    }
    double u = sc * ny;
    if (u >= 1.0 - 1e-12) u = 1.0 - 1e-12;
    double factor = atanh(u) / u;
    for (size_t i = 0; i < d; i++) out[i] = factor * y[i];
}

__device__ static void wubu_bf_log_zero_bwd(double c, const double *y, const double *dv,
                                            double *dy_out, size_t d)
{
    double sc = sqrt(c);
    double r = sqrt(wubu_bf_norm2(y, d));
    if (r < 1e-8) {
        for (size_t i = 0; i < d; i++) dy_out[i] = dv[i];
        return;
    }
    double u = sc * r;
    if (u >= 1.0 - 1e-10) u = 1.0 - 1e-10;
    double h = atanh(u) / u;
    double hp = (u / (1.0 - u * u) - atanh(u)) / (u * u);
    double dot = 0.0;
    for (size_t i = 0; i < d; i++) dot += dv[i] * y[i];
    double coef = (hp * sc / r) * dot;
    for (size_t i = 0; i < d; i++) dy_out[i] = h * dv[i] + coef * y[i];
}

__device__ static void wubu_bf_thomas_gyration(double c, const double *u, const double *v,
                                               const double *w, double *out, size_t d)
{
    double uu = wubu_bf_norm2(u, d), vv = wubu_bf_norm2(v, d);
    double uv = 0.0, uw = 0.0, vw = 0.0;
    for (size_t i = 0; i < d; i++) {
        uv += u[i] * v[i];
        uw += u[i] * w[i];
        vw += v[i] * w[i];
    }
    double c2 = c * c;
    double A = -c2 * uw * vv + c * vw + 2.0 * c2 * uv * vw;
    double B = -c2 * vw * uu - c * uw;
    double D = 1.0 + 2.0 * c * uv + c2 * uu * vv;
    if (D < 1e-8) D = 1e-8;
    double invD = 2.0 / D;
    for (size_t i = 0; i < d; i++) out[i] = w[i] + invD * (A * u[i] + B * v[i]);
}

__device__ static void wubu_bf_thomas_gyration_bwd(double c, const double *u,
                                                   const double *v, const double *w,
                                                   const double *dy, double *du_out,
                                                   double *dv_out, double *dw_out,
                                                   size_t d)
{
    double uu = wubu_bf_norm2(u, d), vv = wubu_bf_norm2(v, d);
    double uv = 0.0, uw = 0.0, vw = 0.0;
    for (size_t i = 0; i < d; i++) {
        uv += u[i] * v[i];
        uw += u[i] * w[i];
        vw += v[i] * w[i];
    }
    double c2 = c * c;
    double A = -c2 * uw * vv + c * vw + 2.0 * c2 * uv * vw;
    double B = -c2 * vw * uu - c * uw;
    double D = 1.0 + 2.0 * c * uv + c2 * uu * vv;
    if (D < 1e-12) D = 1e-12;
    double invD = 1.0 / D;
    double dA = 0.0, dB = 0.0, dy_dot_q = 0.0;
    for (size_t i = 0; i < d; i++) {
        double qi = A * u[i] + B * v[i];
        double dq = 2.0 * dy[i] * invD;
        dA += dq * u[i];
        dB += dq * v[i];
        dy_dot_q += dy[i] * qi;
    }
    double dD = -2.0 * dy_dot_q * invD * invD;
    double d_uw = dA * (-c2 * vv) + dB * (-c);
    double d_vw = dA * (c + 2.0 * c2 * uv) + dB * (-c2 * uu);
    double d_uv = dA * (2.0 * c2 * vw) + dD * (2.0 * c);
    double d_uu = dB * (-c2 * vw) + dD * (c2 * vv);
    double d_vv = dA * (-c2 * uw) + dD * (c2 * uu);
    for (size_t i = 0; i < d; i++) {
        double dq = 2.0 * dy[i] * invD;
        du_out[i] = dq * A + 2.0 * d_uu * u[i] + d_uv * v[i] + d_uw * w[i];
        dv_out[i] = dq * B + 2.0 * d_vv * v[i] + d_uv * u[i] + d_vw * w[i];
        dw_out[i] = dy[i] + d_uw * u[i] + d_vw * v[i];
    }
}

__device__ static void wubu_bf_parallel_transport(double c, const double *x,
                                                  const double *y, const double *v,
                                                  double *out, size_t d)
{
    double negx[WUBU_BF_MAXD], g[WUBU_BF_MAXD];
    for (size_t i = 0; i < d; i++) negx[i] = -x[i];
    wubu_bf_thomas_gyration(c, y, negx, v, g, d);
    double ratio = wubu_bf_conformal(c, x, d) / wubu_bf_conformal(c, y, d);
    for (size_t i = 0; i < d; i++) out[i] = ratio * g[i];
}

__device__ static void wubu_bf_parallel_transport_bwd(double c, const double *x,
                                                      const double *y, const double *v,
                                                      const double *dy, double *dx_out,
                                                      double *dy_out, double *dv_out,
                                                      size_t d)
{
    double negx[WUBU_BF_MAXD], g[WUBU_BF_MAXD], dg[WUBU_BF_MAXD];
    for (size_t i = 0; i < d; i++) negx[i] = -x[i];
    wubu_bf_thomas_gyration(c, y, negx, v, g, d);
    double lam_x = wubu_bf_conformal(c, x, d);
    double lam_y = wubu_bf_conformal(c, y, d);
    double ratio = lam_x / lam_y;
    double dratio = 0.0;
    for (size_t i = 0; i < d; i++) dratio += dy[i] * g[i];
    double dlam_x = dratio / lam_y;
    double dlam_y = -dratio * lam_x / (lam_y * lam_y);
    for (size_t i = 0; i < d; i++) dg[i] = ratio * dy[i];
    double dneg[WUBU_BF_MAXD];
    wubu_bf_thomas_gyration_bwd(c, y, negx, v, dg, dy_out, dneg, dv_out, d);
    double xx = wubu_bf_norm2(x, d), yy = wubu_bf_norm2(y, d);
    for (size_t i = 0; i < d; i++) {
        dx_out[i] = -dneg[i] + dlam_x * c * lam_x * lam_x * x[i];
        dy_out[i] += dlam_y * c * lam_y * lam_y * y[i];
    }
    (void)xx; (void)yy;
}

__device__ static void wubu_bf_linear_field(const float *w, const float *b,
                                            const float *wt, const double *x,
                                            double t, double *v, size_t d)
{
    for (size_t j = 0; j < d; j++) {
        double acc = (double)b[j] + (double)wt[j] * t;
        const float *row = w + j * d;
        for (size_t k = 0; k < d; k++) acc += (double)row[k] * x[k];
        v[j] = acc;
    }
}

__device__ static void wubu_bf_heun_step(const float *w, const float *b,
                                         const float *wt, double c,
                                         const double *x, double *x_next,
                                         double t, double dt, size_t d)
{
    double v1[WUBU_BF_MAXD], v2[WUBU_BF_MAXD], mid[WUBU_BF_MAXD];
    double pred[WUBU_BF_MAXD], y[WUBU_BF_MAXD], vf[WUBU_BF_MAXD];
    wubu_bf_linear_field(w, b, wt, x, t, v1, d);
    for (size_t j = 0; j < d; j++) mid[j] = dt * v1[j];
    wubu_bf_exp_x(c, x, mid, y, d);
    wubu_bf_barrier(c, 1e-6, y, pred, d);
    wubu_bf_linear_field(w, b, wt, pred, t + dt, v2, d);
    wubu_bf_parallel_transport(c, pred, x, v2, vf, d);
    for (size_t j = 0; j < d; j++) mid[j] = 0.5 * dt * (v1[j] + vf[j]);
    wubu_bf_exp_x(c, x, mid, y, d);
    wubu_bf_barrier(c, 1e-6, y, x_next, d);
}

__device__ static void wubu_bf_heun_step_bwd(
    double c, const double *x, const double *v1, const double *pred,
    const double *v2, const double *vf, double t, double dt,
    const double *g_next, const float *w, double *dx_acc,
    float *d_grad, size_t off_w, size_t off_b, size_t off_wt, size_t d)
{
    double dx[WUBU_BF_MAXD], dv1[WUBU_BF_MAXD], dv2[WUBU_BF_MAXD];
    double dvf[WUBU_BF_MAXD], dpred[WUBU_BF_MAXD], vec[WUBU_BF_MAXD];
    double tmp[WUBU_BF_MAXD], tmp2[WUBU_BF_MAXD], tmp3[WUBU_BF_MAXD];
    double y_exp[WUBU_BF_MAXD];
    for (size_t j = 0; j < d; j++) {
        dx[j] = 0.0; dv1[j] = 0.0; dv2[j] = 0.0; dvf[j] = 0.0; dpred[j] = 0.0;
        vec[j] = 0.5 * dt * (v1[j] + vf[j]);
        tmp[j] = 0.0; tmp2[j] = 0.0; tmp3[j] = 0.0;
    }
    wubu_bf_exp_x(c, x, vec, y_exp, d);
    for (size_t j = 0; j < d; j++) tmp[j] = 0.0;
    wubu_bf_barrier_bwd(c, 1e-6, y_exp, g_next, tmp, d);
    wubu_bf_exp_x_bwd(c, x, vec, tmp, dx, tmp2, d);
    for (size_t j = 0; j < d; j++) {
        dv1[j] = 0.5 * dt * tmp2[j];
        dvf[j] = 0.5 * dt * tmp2[j];
    }
    for (size_t j = 0; j < d; j++) tmp[j] = 0.0;
    for (size_t j = 0; j < d; j++) tmp2[j] = 0.0;
    wubu_bf_parallel_transport_bwd(c, pred, x, v2, dvf, tmp, dpred, tmp2, d);
    for (size_t j = 0; j < d; j++) {
        dx[j] += tmp[j];
        dv2[j] += tmp2[j];
    }
    for (size_t j = 0; j < d; j++) {
        atomicAdd(&d_grad[off_b + j], (float)dv2[j]);
        atomicAdd(&d_grad[off_wt + j], (float)(dv2[j] * (t + dt)));
        for (size_t k = 0; k < d; k++) {
            atomicAdd(&d_grad[off_w + j * d + k], (float)(dv2[j] * pred[k]));
            dpred[k] += dv2[j] * (double)w[j * d + k];
        }
    }
    for (size_t j = 0; j < d; j++) vec[j] = dt * v1[j];
    wubu_bf_exp_x(c, x, vec, y_exp, d);
    for (size_t j = 0; j < d; j++) tmp[j] = 0.0;
    wubu_bf_barrier_bwd(c, 1e-6, y_exp, dpred, tmp, d);
    wubu_bf_exp_x_bwd(c, x, vec, tmp, tmp3, tmp2, d);
    for (size_t j = 0; j < d; j++) {
        dx[j] += tmp3[j];
        dv1[j] += dt * tmp2[j];
    }
    for (size_t j = 0; j < d; j++) {
        atomicAdd(&d_grad[off_b + j], (float)dv1[j]);
        atomicAdd(&d_grad[off_wt + j], (float)(dv1[j] * t));
        for (size_t k = 0; k < d; k++) {
            atomicAdd(&d_grad[off_w + j * d + k], (float)(dv1[j] * x[k]));
            dx[k] += dv1[j] * (double)w[j * d + k];
        }
    }
    for (size_t j = 0; j < d; j++) dx_acc[j] += dx[j];
}

__global__ void wubu_t_ball_flow_fwd_kernel(
    const float *xf, const float *w, const float *b, const float *wt,
    double *bf_mu, double *bf_vt, double *bf_vp, double *bf_xr, double *bf_path,
    size_t rows, size_t D, double c, double noise, double weight,
    uint64_t seed, int steps, double *d_loss)
{
    if (D > WUBU_BF_MAXD) return;
    size_t r = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    if (steps < 1) steps = 1;
    double xr[WUBU_BF_MAXD], x1[WUBU_BF_MAXD], y0[WUBU_BF_MAXD], x0[WUBU_BF_MAXD];
    double gvec[WUBU_BF_MAXD], vec[WUBU_BF_MAXD], ymu[WUBU_BF_MAXD];
    double mu[WUBU_BF_MAXD], vt[WUBU_BF_MAXD], noise_v[WUBU_BF_MAXD];
    double scale = 1.0 / sqrt((double)D);
    for (size_t j = 0; j < D; j++) {
        xr[j] = (double)xf[r * D + j] * scale;
        bf_xr[r * D + j] = xr[j];
    }
    wubu_bf_smooth_project(c, xr, x1, D);
    uint64_t tok_seed = seed ^ ((uint64_t)r * 0x9E3779B97F4A7C15ULL);
    for (size_t j = 0; j < D; j++) noise_v[j] = noise * wubu_bf_normal(tok_seed, j);
    wubu_bf_exp_x(c, x1, noise_v, y0, D);
    wubu_bf_barrier(c, 1e-6, y0, x0, D);
    double t = 0.1 + 0.8 * wubu_bf_uniform(seed, (uint64_t)r + 1u);
    wubu_bf_log_x(c, x0, x1, gvec, D);
    for (size_t j = 0; j < D; j++) vec[j] = t * gvec[j];
    wubu_bf_exp_x(c, x0, vec, ymu, D);
    wubu_bf_barrier(c, 1e-6, ymu, mu, D);
    wubu_bf_log_x(c, mu, x1, vt, D);
    double inv1 = 1.0 / (1.0 - t);
    for (size_t j = 0; j < D; j++) vt[j] *= inv1;

    double lsum = 0.0;
    for (size_t j = 0; j < D; j++) {
        double acc = (double)b[j] + (double)wt[j] * t;
        const float *row = w + j * D;
        for (size_t k = 0; k < D; k++) acc += (double)row[k] * mu[k];
        double diff = acc - vt[j];
        lsum += 0.5 * diff * diff;
        bf_mu[r * D + j] = mu[j];
        bf_vt[r * D + j] = vt[j];
        bf_vp[r * D + j] = acc;
    }
    double dt = (1.0 - t) / (double)steps;
    double *path = bf_path + r * (size_t)(steps + 1) * D;
    for (size_t j = 0; j < D; j++) path[j] = mu[j];
    for (int s = 0; s < steps; s++) {
        double tau = t + (double)s * dt;
        wubu_bf_heun_step(w, b, wt, c, path + (size_t)s * D,
                          path + (size_t)(s + 1) * D, tau, dt, D);
    }
    const double *x_end = path + (size_t)steps * D;
    for (size_t j = 0; j < D; j++) {
        double diff = x_end[j] - x1[j];
        lsum += 0.5 * diff * diff;
    }
    double invn = 1.0 / ((double)rows * (double)D);
    atomicAdd(d_loss, weight * lsum * invn);
}

__global__ void wubu_t_ball_flow_bwd_kernel(
    const float *w, const float *b, const float *wt,
    const double *bf_mu, const double *bf_vt, const double *bf_vp,
    const double *bf_xr, const double *bf_path,
    float *d_grad, float *d_dxf,
    size_t rows, size_t D, double c, double noise, double weight,
    uint64_t seed, int steps,
    size_t off_w, size_t off_b, size_t off_wt)
{
    if (D > WUBU_BF_MAXD) return;
    size_t r = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    if (steps < 1) steps = 1;
    double xr[WUBU_BF_MAXD], x1[WUBU_BF_MAXD], y0[WUBU_BF_MAXD], x0[WUBU_BF_MAXD];
    double gvec[WUBU_BF_MAXD], vec[WUBU_BF_MAXD], ymu[WUBU_BF_MAXD];
    double mu[WUBU_BF_MAXD], noise_v[WUBU_BF_MAXD];
    double d_x1[WUBU_BF_MAXD], d_x0[WUBU_BF_MAXD], d_mu[WUBU_BF_MAXD];
    double d_g[WUBU_BF_MAXD], d_vt[WUBU_BF_MAXD];
    double d_tmp[WUBU_BF_MAXD], d_tmp2[WUBU_BF_MAXD], d_tmp3[WUBU_BF_MAXD];
    double g_cur[WUBU_BF_MAXD], g_next[WUBU_BF_MAXD];
    double h_v1[WUBU_BF_MAXD], h_pred[WUBU_BF_MAXD], h_v2[WUBU_BF_MAXD];
    double h_vf[WUBU_BF_MAXD], y_tmp[WUBU_BF_MAXD];
    double scale = 1.0 / sqrt((double)D);
    double invn = weight / ((double)rows * (double)D);
    for (size_t j = 0; j < D; j++) {
        xr[j] = bf_xr[r * D + j];
        d_x1[j] = 0.0; d_x0[j] = 0.0; d_mu[j] = 0.0; d_g[j] = 0.0; d_vt[j] = 0.0;
        d_tmp[j] = 0.0; d_tmp2[j] = 0.0; d_tmp3[j] = 0.0;
    }
    wubu_bf_smooth_project(c, xr, x1, D);
    uint64_t tok_seed = seed ^ ((uint64_t)r * 0x9E3779B97F4A7C15ULL);
    for (size_t j = 0; j < D; j++) noise_v[j] = noise * wubu_bf_normal(tok_seed, j);
    wubu_bf_exp_x(c, x1, noise_v, y0, D);
    wubu_bf_barrier(c, 1e-6, y0, x0, D);
    double t = 0.1 + 0.8 * wubu_bf_uniform(seed, (uint64_t)r + 1u);
    wubu_bf_log_x(c, x0, x1, gvec, D);
    for (size_t j = 0; j < D; j++) vec[j] = t * gvec[j];
    wubu_bf_exp_x(c, x0, vec, ymu, D);
    wubu_bf_barrier(c, 1e-6, ymu, mu, D);
    double inv1 = 1.0 / (1.0 - t);

    for (size_t j = 0; j < D; j++) {
        double dv = (bf_vp[r * D + j] - bf_vt[r * D + j]) * invn;
        for (size_t k = 0; k < D; k++)
            atomicAdd(&d_grad[off_w + j * D + k], (float)(dv * mu[k]));
        atomicAdd(&d_grad[off_b + j], (float)dv);
        atomicAdd(&d_grad[off_wt + j], (float)(dv * t));
        for (size_t k = 0; k < D; k++) d_mu[k] += dv * (double)w[j * D + k];
        d_vt[j] -= dv;
    }
    const double *path = bf_path + r * (size_t)(steps + 1) * D;
    const double *x_end = path + (size_t)steps * D;
    for (size_t j = 0; j < D; j++) {
        double dv = (x_end[j] - x1[j]) * invn;
        g_cur[j] = dv;
        d_x1[j] -= dv;
    }
    double dt = (1.0 - t) / (double)steps;
    for (int s = steps - 1; s >= 0; s--) {
        const double *x = path + (size_t)s * D;
        double tau = t + (double)s * dt;
        wubu_bf_linear_field(w, b, wt, x, tau, h_v1, D);
        for (size_t j = 0; j < D; j++) vec[j] = dt * h_v1[j];
        wubu_bf_exp_x(c, x, vec, y_tmp, D);
        wubu_bf_barrier(c, 1e-6, y_tmp, h_pred, D);
        wubu_bf_linear_field(w, b, wt, h_pred, tau + dt, h_v2, D);
        wubu_bf_parallel_transport(c, h_pred, x, h_v2, h_vf, D);
        for (size_t j = 0; j < D; j++) g_next[j] = 0.0;
        wubu_bf_heun_step_bwd(c, x, h_v1, h_pred, h_v2, h_vf, tau, dt,
                              g_cur, w, g_next, d_grad,
                              off_w, off_b, off_wt, D);
        for (size_t j = 0; j < D; j++) g_cur[j] = g_next[j];
    }
    for (size_t j = 0; j < D; j++) d_mu[j] += g_cur[j];

    for (size_t j = 0; j < D; j++) d_tmp[j] = d_vt[j] * inv1;
    wubu_bf_log_x_bwd(c, mu, x1, d_tmp, d_tmp2, d_tmp3, D);
    for (size_t j = 0; j < D; j++) {
        d_mu[j] += d_tmp2[j];
        d_x1[j] += d_tmp3[j];
    }
    for (size_t j = 0; j < D; j++) d_tmp[j] = 0.0;
    wubu_bf_barrier_bwd(c, 1e-6, ymu, d_mu, d_tmp, D);
    for (size_t j = 0; j < D; j++) vec[j] = t * gvec[j];
    wubu_bf_exp_x_bwd(c, x0, vec, d_tmp, d_tmp2, d_tmp3, D);
    for (size_t j = 0; j < D; j++) {
        d_x0[j] += d_tmp2[j];
        d_g[j] += t * d_tmp3[j];
    }
    wubu_bf_log_x_bwd(c, x0, x1, d_g, d_tmp, d_tmp2, D);
    for (size_t j = 0; j < D; j++) {
        d_x0[j] += d_tmp[j];
        d_x1[j] += d_tmp2[j];
    }
    for (size_t j = 0; j < D; j++) d_tmp[j] = 0.0;
    wubu_bf_barrier_bwd(c, 1e-6, y0, d_x0, d_tmp, D);
    wubu_bf_exp_x_bwd(c, x1, noise_v, d_tmp, d_tmp2, d_tmp3, D);
    for (size_t j = 0; j < D; j++) d_x1[j] += d_tmp2[j];
    for (size_t j = 0; j < D; j++) d_tmp[j] = 0.0;
    wubu_bf_smooth_project_bwd(c, xr, d_x1, d_tmp, D);
    if (d_dxf) {
        for (size_t j = 0; j < D; j++)
            d_dxf[r * D + j] += (float)(d_tmp[j] * scale);
    }
    (void)bf_mu;
}

/* Hyperbolic VAE variational bottleneck on the final hidden state.
 * `sample != 0`: reparameterize z = exp_0(log_0(mu) + sigma*eps) and add the
 * closed-form prior KL.  `sample == 0`: deterministic bottleneck mean z = mu
 * (eval/decode parity with the CPU grad_accum == NULL branch); no KL is added. */
__global__ void wubu_t_ball_vae_fwd_kernel(
    float *xf, double *vae_mu, double *vae_vnoise, double *vae_xr,
    size_t rows, size_t D, double c, double sigma, double weight,
    uint64_t seed, double *d_loss, int sample)
{
    if (D > WUBU_BF_MAXD) return;
    size_t r = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    double s = sigma;
    if (!(s > 0.0) || !isfinite(s)) s = 1e-3;
    if (s > 4.0) s = 4.0;
    double s2 = s * s;
    double scale = 1.0 / sqrt((double)D);
    double xr[WUBU_BF_MAXD], mu[WUBU_BF_MAXD], vn[WUBU_BF_MAXD];
    double z[WUBU_BF_MAXD], u[WUBU_BF_MAXD], v[WUBU_BF_MAXD];
    for (size_t j = 0; j < D; j++) {
        xr[j] = (double)xf[r * D + j] * scale;
        vae_xr[r * D + j] = xr[j];
    }
    wubu_bf_smooth_project(c, xr, mu, D);
    wubu_bf_log_zero(c, mu, u, D);
    uint64_t tok_seed = seed ^ ((uint64_t)r * 0x9E3779B97F4A7C15ULL);
    if (sample) {
        for (size_t j = 0; j < D; j++) {
            vn[j] = s * wubu_bf_normal(tok_seed, j);
            v[j] = u[j] + vn[j];
        }
        wubu_bf_exp_zero(c, v, z, D);
    } else {
        for (size_t j = 0; j < D; j++) {
            vn[j] = 0.0;
            z[j] = mu[j];
        }
    }
    if (sample) {
        double un2 = 0.0;
        for (size_t j = 0; j < D; j++) un2 += u[j] * u[j];
        double kl = 0.5 * ((double)D * s2 + un2 - (double)D
                           - (double)D * log(s2));
        atomicAdd(d_loss, weight * kl / (double)rows);
    }
    for (size_t j = 0; j < D; j++) {
        vae_mu[r * D + j] = mu[j];
        vae_vnoise[r * D + j] = vn[j];
        xf[r * D + j] = (float)z[j];
    }
}

__global__ void wubu_t_ball_vae_bwd_kernel(
    const double *vae_mu, const double *vae_vnoise, const double *vae_xr,
    float *d_dxf, size_t rows, size_t D, double c, double weight)
{
    if (D > WUBU_BF_MAXD) return;
    size_t r = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    double scale = 1.0 / sqrt((double)D);
    double kl_scale = weight / (double)rows;
    double dz[WUBU_BF_MAXD], dv[WUBU_BF_MAXD], dmu[WUBU_BF_MAXD];
    double u[WUBU_BF_MAXD], v[WUBU_BF_MAXD], du[WUBU_BF_MAXD];
    double dxr[WUBU_BF_MAXD];
    for (size_t j = 0; j < D; j++) dz[j] = (double)d_dxf[r * D + j];
    wubu_bf_log_zero(c, vae_mu + r * D, u, D);
    for (size_t j = 0; j < D; j++) v[j] = u[j] + vae_vnoise[r * D + j];
    wubu_bf_exp_zero_bwd(c, v, dz, dv, D);
    for (size_t j = 0; j < D; j++) du[j] = dv[j] + kl_scale * u[j];
    wubu_bf_log_zero_bwd(c, vae_mu + r * D, du, dmu, D);
    for (size_t j = 0; j < D; j++) dxr[j] = 0.0;
    wubu_bf_smooth_project_bwd(c, vae_xr + r * D, dmu, dxr, D);
    for (size_t j = 0; j < D; j++)
        d_dxf[r * D + j] = (float)(dxr[j] * scale);
}

static int wubu_cuda_pull_params(WuBuGpuTrainer *tr);

static size_t wubu_cuda_build_slots(WuBuGpuTrainer *tr, int training)
{
    const uint32_t L = (uint32_t)tr->L;
    uint32_t K = tr->n_loops ? tr->n_loops : 1u;
    if (K > 8u) K = 8u;
    size_t n = 0;
    memset(tr->slot_detached, 0, sizeof(tr->slot_detached));
    memset(tr->slot_inject, 0, sizeof(tr->slot_inject));
    memset(tr->slot_core, 0, sizeof(tr->slot_core));
    memset(tr->slot_cycle, 0, sizeof(tr->slot_cycle));
    tr->prelude_slot = 0;
    if (tr->huginn_on && L >= 3u && K >= 2u) {
        uint32_t r_pre = 0u, r_bptt = K;
        if (training) {
            uint32_t pre_max = tr->huginn_pre_max;
            if (pre_max > 5u) pre_max = 5u;
            r_pre = wubu_huginn_sample_pre(tr->adam_step + 1u, pre_max);
            r_bptt = tr->huginn_bptt ? tr->huginn_bptt : 1u;
            if (r_bptt > 8u) r_bptt = 8u;
            if (r_pre + r_bptt > 8u) r_bptt = (r_pre >= 8u) ? 1u : (8u - r_pre);
        }
        WuBuHuginnSlot hs[512];
        size_t n_slots = 0, n_active = 0, prelude_out = 0;
        if (wubu_huginn_plan(L, r_pre, r_bptt, hs, 512, &n_slots, &n_active, &prelude_out) != 0) {
            n = L;
            for (uint32_t i = 0; i < L; i++) tr->slot_phys[i] = i;
        } else {
            n = n_slots;
            tr->prelude_slot = prelude_out;
            for (size_t i = 0; i < n; i++) {
                tr->slot_phys[i] = hs[i].layer;
                tr->slot_inject[i] = hs[i].inject;
                tr->slot_detached[i] = hs[i].detached;
                tr->slot_core[i] = hs[i].is_core;
                tr->slot_cycle[i] = hs[i].cycle;
            }
        }
    } else if (K <= 1u) {
        n = L;
        for (uint32_t i = 0; i < L; i++) tr->slot_phys[i] = i;
    } else if (!tr->loop_all_layers && L >= 3u) {
        n = (size_t)K * (size_t)(L - 2u) + 2u;
        tr->slot_phys[0] = 0u;
        size_t pos = 1u;
        for (uint32_t k = 0; k < K; k++) {
            for (uint32_t l = 1u; l <= L - 2u; l++) {
                tr->slot_phys[pos] = l;
                tr->slot_inject[pos] = (k >= 1u && l == 1u) ? 1u : 0u;
                tr->slot_core[pos] = 1u;
                tr->slot_cycle[pos] = k;
                pos++;
            }
        }
        tr->slot_phys[pos] = L - 1u;
        tr->prelude_slot = 1u;
    } else {
        n = (size_t)K * (size_t)L;
        for (uint32_t k = 0; k < K; k++) {
            for (uint32_t l = 0; l < L; l++) {
                size_t pos = (size_t)k * (size_t)L + (size_t)l;
                tr->slot_phys[pos] = l;
                tr->slot_inject[pos] = (k >= 1u && l == 0u) ? 1u : 0u;
                tr->slot_core[pos] = 1u;
                tr->slot_cycle[pos] = k;
            }
        }
    }
    if (n > 512u) n = 512u;
    tr->n_slots = n;
    return n;
}

static int wubu_cuda_loxorel_forward_host(WuBuGpuTrainer *tr, float *u, size_t slot,
                                          size_t T, size_t B)
{
    if (!tr->loxorel_on || !tr->loxo_gamma || !tr->d_u_raw) return 0;
    const size_t D = tr->D;
    const size_t rows = B * T;
    const size_t RD = rows * D;
    float *raw = tr->d_u_raw + slot * tr->S * D;
    if (cudaMemcpy(raw, u, RD * sizeof(float), cudaMemcpyDeviceToDevice) != cudaSuccess)
        return -1;
    float *h_raw = (float *)malloc(RD * sizeof(float));
    float *h_out = (float *)malloc(RD * sizeof(float));
    if (!h_raw || !h_out) { free(h_raw); free(h_out); return -1; }
    if (cudaMemcpy(h_raw, raw, RD * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        free(h_raw); free(h_out); return -1;
    }
    WuBuLoxoRelCfg lcfg;
    lcfg.n_heads = (uint32_t)tr->H;
    lcfg.d_head = (uint32_t)tr->DH;
    lcfg.eps_rel = (double)tr->loxorel_eps;
    lcfg.gamma = tr->loxo_gamma;
    lcfg.eta = tr->loxo_eta;
    lcfg.omega = tr->loxo_omega;
    const double lbeta = (double)tr->loxorel_beta / sqrt((double)tr->DH);
    int rc = 0;
    for (size_t b = 0; b < B; b++) {
        float *src = h_raw + b * T * D;
        float *dst = h_out + b * T * D;
        if (wubu_loxorel_sequence_forward(&lcfg, lbeta, src, T, 0u, dst) != 0)
            memcpy(dst, src, T * D * sizeof(float));
    }
    if (cudaMemcpy(u, h_out, RD * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess)
        rc = -1;
    free(h_raw); free(h_out);
    return rc;
}

static int wubu_cuda_loxorel_backward_host(WuBuGpuTrainer *tr, float *du, size_t slot,
                                           size_t T, size_t B)
{
    if (!tr->loxorel_on || !tr->loxo_gamma || !tr->d_u_raw) return 0;
    const size_t D = tr->D;
    const size_t rows = B * T;
    const size_t RD = rows * D;
    float *raw = tr->d_u_raw + slot * tr->S * D;
    float *h_raw = (float *)malloc(RD * sizeof(float));
    float *h_du = (float *)malloc(RD * sizeof(float));
    float *h_out = (float *)malloc(RD * sizeof(float));
    if (!h_raw || !h_du || !h_out) { free(h_raw); free(h_du); free(h_out); return -1; }
    if (cudaMemcpy(h_raw, raw, RD * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(h_du, du, RD * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        free(h_raw); free(h_du); free(h_out); return -1;
    }
    WuBuLoxoRelCfg lcfg;
    lcfg.n_heads = (uint32_t)tr->H;
    lcfg.d_head = (uint32_t)tr->DH;
    lcfg.eps_rel = (double)tr->loxorel_eps;
    lcfg.gamma = tr->loxo_gamma;
    lcfg.eta = tr->loxo_eta;
    lcfg.omega = tr->loxo_omega;
    const double lbeta = (double)tr->loxorel_beta / sqrt((double)tr->DH);
    int rc = 0;
    for (size_t b = 0; b < B; b++) {
        float *xr = h_raw + b * T * D;
        float *gd = h_du + b * T * D;
        float *go = h_out + b * T * D;
        memset(go, 0, T * D * sizeof(float));
        if (wubu_loxorel_sequence_backward(&lcfg, lbeta, xr, T, 0u, gd, go) != 0)
            memcpy(go, gd, T * D * sizeof(float));
    }
    if (cudaMemcpy(du, h_out, RD * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess)
        rc = -1;
    free(h_raw); free(h_du); free(h_out);
    return rc;
}


static int wubu_cuda_einstein_forward_host(WuBuGpuTrainer *tr, const float *h,
                                           float *y, size_t rows, double c)
{
    if (!tr->einstein_on) return 0;
    const size_t D = tr->D, H = tr->H, DH = tr->DH;
    const size_t RD = rows * D;
    float *hh = (float *)malloc(RD * sizeof(float));
    float *yy = (float *)malloc(RD * sizeof(float));
    if (!hh || !yy) { free(hh); free(yy); return -1; }
    if (cudaMemcpy(hh, h, RD * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(yy, y, RD * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        free(hh); free(yy); return -1;
    }
    const double ball_limit = 1.0 - tr->c_min_base;
    double *hbuf = (double *)malloc(D * sizeof(double));
    double *emid = (double *)malloc(DH * sizeof(double));
    if (!hbuf || !emid) { free(hh); free(yy); free(hbuf); free(emid); return -1; }
    for (size_t t = 0; t < rows; t++) {
        const float *ht = hh + t * D;
        float *yt = yy + t * D;
        for (size_t hd = 0; hd < H; hd++) {
            double hn2 = 0.0;
            for (size_t j = 0; j < DH; j++) {
                double hv = (double)ht[hd * DH + j];
                hn2 += hv * hv;
            }
            double scale = 1.0;
            if (c * hn2 > ball_limit) scale = sqrt(ball_limit / (c * hn2));
            for (size_t j = 0; j < DH; j++)
                hbuf[hd * DH + j] = scale * (double)ht[hd * DH + j];
        }
        wubu_einstein_midpoint_heads(c, hbuf, NULL, H, DH, emid);
        for (size_t hd = 0; hd < H; hd++)
            for (size_t j = 0; j < DH; j++)
                yt[hd * DH + j] += (float)(0.25 * emid[j]);
    }
    int rc = 0;
    if (cudaMemcpy(y, yy, RD * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) rc = -1;
    free(hh); free(yy); free(hbuf); free(emid);
    return rc;
}

static int wubu_cuda_einstein_backward_host(WuBuGpuTrainer *tr, const float *h,
                                            const float *dy_readout, float *dy,
                                            size_t rows, double c)
{
    if (!tr->einstein_on) return 0;
    const size_t D = tr->D, H = tr->H, DH = tr->DH;
    const size_t RD = rows * D;
    float *hh = (float *)malloc(RD * sizeof(float));
    float *dl = (float *)malloc(RD * sizeof(float));
    float *yy = (float *)malloc(RD * sizeof(float));
    if (!hh || !dl || !yy) { free(hh); free(dl); free(yy); return -1; }
    if (cudaMemcpy(hh, h, RD * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(dl, dy_readout, RD * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(yy, dy, RD * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        free(hh); free(dl); free(yy); return -1;
    }
    const double ball_limit = 1.0 - tr->c_min_base;
    double *hbuf = (double *)malloc(D * sizeof(double));
    double *emid_d = (double *)malloc(DH * sizeof(double));
    double *dheads = (double *)malloc(D * sizeof(double));
    if (!hbuf || !emid_d || !dheads) {
        free(hh); free(dl); free(yy); free(hbuf); free(emid_d); free(dheads); return -1;
    }
    for (size_t t = 0; t < rows; t++) {
        const float *ht = hh + t * D;
        const float *dt = dl + t * D;
        double scales[64];
        double *sc = scales;
        double *sc_heap = NULL;
        if (H > 64u) { sc_heap = (double *)malloc(H * sizeof(double)); sc = sc_heap; }
        for (size_t hd = 0; hd < H; hd++) {
            double hn2 = 0.0;
            for (size_t j = 0; j < DH; j++) {
                double hv = (double)ht[hd * DH + j];
                hn2 += hv * hv;
            }
            double scale = 1.0;
            if (c * hn2 > ball_limit) scale = sqrt(ball_limit / (c * hn2));
            sc[hd] = scale;
            for (size_t j = 0; j < DH; j++)
                hbuf[hd * DH + j] = scale * (double)ht[hd * DH + j];
        }
        for (size_t j = 0; j < DH; j++) emid_d[j] = 0.0;
        for (size_t hd = 0; hd < H; hd++)
            for (size_t j = 0; j < DH; j++)
                emid_d[j] += 0.25 * (double)dt[hd * DH + j];
        double d_c_mid = 0.0;
        wubu_einstein_midpoint_heads_bwd(c, hbuf, NULL, emid_d, H, DH, dheads, NULL, &d_c_mid);
        for (size_t hd = 0; hd < H; hd++) {
            double scale = sc[hd];
            double hn2 = 0.0, dot_h = 0.0;
            for (size_t j = 0; j < DH; j++) {
                double hv = (double)ht[hd * DH + j];
                hn2 += hv * hv;
                dot_h += dheads[hd * DH + j] * hv;
            }
            for (size_t j = 0; j < DH; j++) {
                double g = dheads[hd * DH + j];
                if (scale != 1.0 && hn2 > 0.0)
                    g = scale * (g - (dot_h / hn2) * (double)ht[hd * DH + j]);
                yy[t * D + hd * DH + j] += (float)g;
            }
        }
        free(sc_heap);
    }
    int rc = 0;
    if (cudaMemcpy(dy, yy, RD * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) rc = -1;
    free(hh); free(dl); free(yy); free(hbuf); free(emid_d); free(dheads);
    return rc;
}



static int wubu_cuda_mp2s_observe(WuBuGpuTrainer *tr, size_t layer, int kind,
                                  const float *dev, size_t n_tokens, size_t dim,
                                  int lout)
{
    WuBuModel *m = tr->host_model;
    if (!m || !dev || dim == 0u || n_tokens == 0u) return 0;
    if (!(m->cfg.mp2s || m->cfg.opt_type == (uint32_t)WUBU_OPT_MP2S)) return 0;
    if (wubu_model_mp2s_ensure(m) != 0 || !m->mp2s_ctx) return -1;
    float *h = (float *)malloc(n_tokens * dim * sizeof(float));
    if (!h) return -1;
    int rc = 0;
    if (cudaMemcpy(h, dev, n_tokens * dim * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
        rc = -1;
    if (rc == 0) {
        if (lout)
            wubu_mp2s_observe_lout((WuBuMp2sState *)m->mp2s_ctx, layer, kind, h, n_tokens, dim);
        else
            wubu_mp2s_observe_cin((WuBuMp2sState *)m->mp2s_ctx, layer, kind, h, n_tokens, dim);
    }
    free(h);
    return rc;
}

static int wubu_cuda_slot_inject_forward(WuBuGpuTrainer *tr, size_t s, float *xl,
                                         size_t T, size_t B)
{
    if (!tr->slot_inject[s] || !tr->d_inj_z || !tr->d_inj_rr) return 0;
    const size_t D = tr->D, rows = B * T, RD = rows * D;
    float *z = tr->d_inj_z + s * RD;
    float *rr = tr->d_inj_rr + s * rows;
    const float *anchor = tr->d_x + tr->prelude_slot * RD;
    if (tr->huginn_on && tr->d_anchor) anchor = tr->d_anchor;
    float *hx = (float *)malloc(RD * sizeof(float));
    float *ha = (float *)malloc(RD * sizeof(float));
    float *hz = (float *)malloc(RD * sizeof(float));
    float *hrr = (float *)malloc(rows * sizeof(float));
    int rc = 0;
    if (!hx || !ha || !hz || !hrr) rc = -1;
    if (rc == 0 && cudaMemcpy(hx, xl, RD * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) rc = -1;
    if (rc == 0 && cudaMemcpy(ha, anchor, RD * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) rc = -1;
    if (rc == 0) {
        if (tr->huginn_on) {
            const double bangle = (tr->huginn_bridge && tr->slot_cycle[s] >= 1u)
                                      ? (double)tr->huginn_bridge_angle : 0.0;
            if (wubu_huginn_inject_fwd(tr->huginn_gamma_m, tr->huginn_lambda_anc,
                                       tr->huginn_gamma_a, bangle, hx, ha,
                                       rows, (uint32_t)tr->H, (uint32_t)tr->DH, hz) != 0)
                memset(hz, 0, RD * sizeof(float));
        } else {
            for (size_t i = 0; i < RD; i++)
                hz[i] = hx[i] + tr->loop_alpha * ha[i];
        }
        for (size_t t = 0; t < rows; t++) {
            const float *zt = hz + t * D;
            float *yt = hx + t * D;
            double ss = 0.0;
            for (size_t j = 0; j < D; j++) ss += (double)zt[j] * (double)zt[j];
            float r = 1.0f / sqrtf((float)(ss / (double)D) + 1e-5f);
            hrr[t] = r;
            for (size_t j = 0; j < D; j++) yt[j] = zt[j] * r;
        }
    }
    if (rc == 0 && cudaMemcpy(z, hz, RD * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) rc = -1;
    if (rc == 0 && cudaMemcpy(rr, hrr, rows * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) rc = -1;
    if (rc == 0 && cudaMemcpy(xl, hx, RD * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) rc = -1;
    free(hx); free(ha); free(hz); free(hrr);
    return rc;
}

static int wubu_cuda_slot_inject_backward(WuBuGpuTrainer *tr, size_t s,
                                          size_t T, size_t B)
{
    if (!tr->slot_inject[s] || !tr->d_inj_z || !tr->d_inj_rr || !tr->d_dx_pre) return 0;
    const size_t D = tr->D, rows = B * T, RD = rows * D;
    const float *z = tr->d_inj_z + s * RD;
    const float *rr = tr->d_inj_rr + s * rows;
    float *hz = (float *)malloc(RD * sizeof(float));
    float *hrr = (float *)malloc(rows * sizeof(float));
    float *hdy = (float *)malloc(RD * sizeof(float));
    float *hdz = (float *)malloc(RD * sizeof(float));
    float *hdx = (float *)malloc(RD * sizeof(float));
    float *hpre = (float *)malloc(RD * sizeof(float));
    int rc = 0;
    if (!hz || !hrr || !hdy || !hdz || !hdx || !hpre) rc = -1;
    if (rc == 0 && cudaMemcpy(hz, z, RD * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) rc = -1;
    if (rc == 0 && cudaMemcpy(hrr, rr, rows * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) rc = -1;
    if (rc == 0 && cudaMemcpy(hdy, tr->d_dx, RD * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) rc = -1;
    if (rc == 0 && cudaMemcpy(hpre, tr->d_dx_pre, RD * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) rc = -1;
    if (rc == 0) {
        for (size_t t = 0; t < rows; t++) {
            const float *zt = hz + t * D;
            const float *dyt = hdy + t * D;
            float *dzt = hdz + t * D;
            double r = (double)hrr[t];
            double dot = 0.0;
            for (size_t j = 0; j < D; j++) dot += (double)dyt[j] * (double)zt[j];
            double scale = (r * r * dot) / (double)D;
            for (size_t j = 0; j < D; j++)
                dzt[j] = (float)(r * ((double)dyt[j] - (double)zt[j] * scale));
        }
        if (tr->huginn_on) {
            const double bangle = (tr->huginn_bridge && tr->slot_cycle[s] >= 1u)
                                      ? (double)tr->huginn_bridge_angle : 0.0;
            if (wubu_huginn_inject_bwd(tr->huginn_gamma_m, tr->huginn_lambda_anc,
                                       tr->huginn_gamma_a, bangle, hdz,
                                       rows, (uint32_t)tr->H, (uint32_t)tr->DH,
                                       hdx, hpre) != 0)
                memset(hdx, 0, RD * sizeof(float));
        } else {
            for (size_t i = 0; i < RD; i++) {
                hpre[i] += tr->loop_alpha * hdz[i];
                hdx[i] = hdz[i];
            }
        }
    }
    if (rc == 0 && cudaMemcpy(tr->d_dx, hdx, RD * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) rc = -1;
    if (rc == 0 && cudaMemcpy(tr->d_dx_pre, hpre, RD * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) rc = -1;
    free(hz); free(hrr); free(hdy); free(hdz); free(hdx); free(hpre);
    return rc;
}

/* ---- Ball-MoE sequence FFN: host adapter synced to the device ---- */
static void wubu_cuda_ball_moe_cfg_view(const WuBuConfig *cfg, double curvature,
                                        WuBuBallMoEFfnCfg *out)
{
    memset(out, 0, sizeof(*out));
    if (cfg == NULL) return;
    uint32_t E = cfg->ball_moe_experts;
    uint32_t k = (cfg->ball_moe_topk > 0u) ? cfg->ball_moe_topk : 1u;
    if (k > E) k = E;
    uint32_t H = (cfg->ball_moe_hidden > 0u) ? cfg->ball_moe_hidden : cfg->d_ff;
    out->dim = cfg->d_model;
    out->n_experts = E;
    out->n_shared = cfg->ball_moe_shared;
    out->top_k = k;
    out->hidden = H;
    out->euclid = cfg->ball_moe_euclid;
    out->curvature = (curvature > 0.0) ? curvature
                    : (double)(cfg->c_min_base > 0.0f ? cfg->c_min_base : 0.05f);
    out->temperature = (cfg->ball_moe_temp > 0.0f) ? (double)cfg->ball_moe_temp : 1.0;
    out->z_loss_weight = (cfg->ball_moe_balance >= 0.0f)
                       ? (double)cfg->ball_moe_balance : 0.0;
    out->bias_rate = (cfg->ball_moe_bias_rate > 0.0f)
                   ? (double)cfg->ball_moe_bias_rate : 0.0;
    out->bias_momentum = 0.5;
    out->bias_clamp = 10.0;
    out->shared_weight = 1.0;
    out->eps = 1e-9;
    out->router_init_scale = 0.05;
    out->expert_init_scale = 0.1;
    out->prototype_init_radius = 0.25;
    out->seed = 1234u;
}

static int wubu_cuda_ball_moe_ffn_forward_host(WuBuGpuTrainer *tr, size_t l,
                                               size_t s, size_t rows)
{
    WuBuModel *m = tr->host_model;
    if (!m) return -1;
    const size_t D = tr->D;
    const size_t RD = rows * D;
    const size_t base = tr->off_layers + l * tr->layer_stride;
    WuBuBallMoEFfnCfg bmc;
    wubu_cuda_ball_moe_cfg_view(&m->cfg, tr->curve[l], &bmc);
    WuBuBallMoEFfnLayout lay;
    wubu_ball_moe_ffn_layout(&bmc, &lay);
    float *wblock = (float *)malloc(lay.total * sizeof(float));
    float *hx1 = (float *)malloc(RD * sizeof(float));
    float *hxn2 = (float *)malloc(RD * sizeof(float));
    float *hout = (float *)malloc(RD * sizeof(float));
    float *x_out = tr->d_x + (s + 1u) * RD;
    int rc = -1;
    if (wblock && hx1 && hxn2 && hout &&
        cudaMemcpy(wblock, tr->d_params + base + tr->lo_ball_moe,
                   lay.total * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
        cudaMemcpy(hx1, tr->d_x1 + s * RD, RD * sizeof(float),
                   cudaMemcpyDeviceToHost) == cudaSuccess &&
        cudaMemcpy(hxn2, tr->d_xn2 + s * RD, RD * sizeof(float),
                   cudaMemcpyDeviceToHost) == cudaSuccess &&
        wubu_ball_moe_ffn_forward(&bmc, wblock, hxn2, rows, hout, NULL) == 0) {
        for (size_t i = 0; i < RD; i++) hout[i] += hx1[i];
        if (cudaMemcpy(x_out, hout, RD * sizeof(float),
                       cudaMemcpyHostToDevice) == cudaSuccess) rc = 0;
    }
    tr->d2h_bytes += (lay.total + 2u * RD) * sizeof(float);
    tr->h2d_bytes += RD * sizeof(float);
    free(wblock); free(hx1); free(hxn2); free(hout);
    return rc;
}

static int wubu_cuda_ball_moe_ffn_backward_host(WuBuGpuTrainer *tr, size_t l,
                                                size_t s, size_t rows)
{
    WuBuModel *m = tr->host_model;
    if (!m) return -1;
    const size_t D = tr->D;
    const size_t RD = rows * D;
    const size_t base = tr->off_layers + l * tr->layer_stride;
    WuBuBallMoEFfnCfg bmc;
    wubu_cuda_ball_moe_cfg_view(&m->cfg, tr->curve[l], &bmc);
    WuBuBallMoEFfnLayout lay;
    wubu_ball_moe_ffn_layout(&bmc, &lay);
    float *wblock = (float *)malloc(lay.total * sizeof(float));
    float *hxn2 = (float *)malloc(RD * sizeof(float));
    float *hdout = (float *)malloc(RD * sizeof(float));
    float *hbdx = (float *)malloc(RD * sizeof(float));
    float *gblock = (float *)malloc(lay.total * sizeof(float));
    double *gd = (double *)calloc(lay.total, sizeof(double));
    int rc = -1;
    if (wblock && hxn2 && hdout && hbdx && gblock && gd &&
        cudaMemcpy(wblock, tr->d_params + base + tr->lo_ball_moe,
                   lay.total * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
        cudaMemcpy(hxn2, tr->d_xn2 + s * RD, RD * sizeof(float),
                   cudaMemcpyDeviceToHost) == cudaSuccess &&
        cudaMemcpy(hdout, tr->d_dx, RD * sizeof(float),
                   cudaMemcpyDeviceToHost) == cudaSuccess &&
        wubu_ball_moe_ffn_backward(&bmc, wblock, hxn2, hdout, rows, hbdx, gd) == 0) {
        if (cudaMemcpy(tr->d_dxn2, hbdx, RD * sizeof(float),
                       cudaMemcpyHostToDevice) != cudaSuccess) {
            rc = -1;
        } else if (cudaMemcpy(gblock, tr->d_grad + base + tr->lo_ball_moe,
                              lay.total * sizeof(float),
                              cudaMemcpyDeviceToHost) != cudaSuccess) {
            rc = -1;
        } else {
            for (size_t i = 0; i < lay.total; i++) {
                gblock[i] += (float)gd[i];
            }
            rc = (cudaMemcpy(tr->d_grad + base + tr->lo_ball_moe, gblock,
                             lay.total * sizeof(float),
                             cudaMemcpyHostToDevice) == cudaSuccess) ? 0 : -1;
        }
    }
    tr->d2h_bytes += (lay.total + 2u * RD) * sizeof(float);
    tr->h2d_bytes += (lay.total + RD) * sizeof(float);
    free(wblock); free(hxn2); free(hdout); free(hbdx); free(gblock); free(gd);
    return rc;
}

static int wubu_cuda_trainer_forward(WuBuGpuTrainer *tr, size_t T, size_t B,
                                     double w_conf)
{
    wubu_cuda_build_slots(tr, tr->slot_training);
    const size_t D = tr->D, H = tr->H, DH = tr->DH, F = tr->F, V = tr->V, L = tr->L;
    const size_t rows = B * T;
    const size_t RD = rows * D;
    const size_t RF = rows * F;
    const size_t tok_stride = T + 1u;
    const unsigned int BH = (unsigned int)(B * H);
    const double ball_limit = 1.0 - tr->c_min_base;

    if (tr->attn_on && tr->attn_entropy_floor > 0.0 && tr->d_attn_ent) {
        if (cudaMemsetAsync(tr->d_attn_ent, 0,
                            5u * H * sizeof(double)) != cudaSuccess) return -1;
    }

    if (tr->curv_router_on) {
        if (cudaMemsetAsync(tr->d_bal, 0, tr->L * 6u * sizeof(double)) != cudaSuccess)
            return -1;
    }
    const float *emb_view = tr->d_params + tr->off_emb;
    if (tr->ep_embed) {
        wubu_t_ep_map_rows_kernel<<<(unsigned int)V, 128u>>>(
            tr->d_params + tr->off_emb, tr->d_ep_emb, V, D, tr->ep_curv);
        if (cuda_launch_checked() != 0) return -1;
        emb_view = tr->d_ep_emb;
    }
    wubu_t_embed_kernel<<<WUBU_CUDA_GRID(RD, 256u), 256u>>>(
        emb_view, tr->d_tok, tr->d_x, rows, T, D, tok_stride);
    if (cuda_launch_checked() != 0) return -1;
    if (tr->radial_mode == 1 || tr->radial_mode == 2) {
        const float *rt_pos = (tr->radial_mode == 2 && tr->off_radial_pos != SIZE_MAX)
                                  ? (tr->d_params + tr->off_radial_pos) : NULL;
        wubu_t_radial_add_kernel<<<WUBU_CUDA_GRID(RD, 256u), 256u>>>(
            tr->d_params + tr->off_radial_proj, rt_pos, tr->d_x,
            rows, T, D, tr->radial_levels, tr->radial_ctx, tr->radial_mode);
        if (cuda_launch_checked() != 0) return -1;
    }
    if (tr->hop_on && T > 1u) {
        if (cudaMemcpyAsync(tr->d_tok_hop_in, tr->d_x, RD * sizeof(float),
                            cudaMemcpyDeviceToDevice) != cudaSuccess) return -1;
        size_t reach = (size_t)tr->hop_hops * (size_t)tr->hop_window;
        if (reach >= T) reach = T - 1u;
        size_t n = reach + 1u;
        size_t hsm = (n + D + 32u) * sizeof(double);
        wubu_t_multihop_fwd_kernel<<<(unsigned int)rows, 128u, hsm>>>(
            tr->d_tok_hop_in, tr->d_x, rows, T, D, tr->hop_hops, tr->hop_window,
            tr->hop_tau, tr->hop_geo, tr->hop_limit);
        if (cuda_launch_checked() != 0) return -1;
    }

    for (size_t s = 0; s < tr->n_slots; s++) {
        const size_t l = tr->slot_phys[s];
        const int layer_ssm = (tr->ssm_on && ((tr->ssm_mask >> l) & 1u) != 0u) ? 1 : 0;
        const size_t base = tr->off_layers + l * tr->layer_stride;
        const float *ln1 = tr->d_params + base + tr->lo_ln1;
        const float *conv_w = tr->d_params + base + tr->lo_conv_w;
        const float *conv_b = tr->d_params + base + tr->lo_conv_b;
        const float *w_in = tr->d_params + base + tr->lo_w_in;
        const float *w_decay = tr->d_params + base + tr->lo_w_decay;
        const float *b_decay = tr->d_params + base + tr->lo_b_decay;
        const float *w_out = tr->d_params + base + tr->lo_w_out;
        const float *ln2 = tr->d_params + base + tr->lo_ln2;
        const float *w_gate = tr->d_params + base + tr->lo_w_gate;
        const float *w_up = tr->d_params + base + tr->lo_w_up;
        const float *w_down = tr->d_params + base + tr->lo_w_down;

        float *x_in = tr->d_x + s * RD;
        float *x_out = tr->d_x + (s + 1u) * RD;
        float *xn1 = tr->d_xn1 + s * RD;
        float *rrms1 = tr->d_rrms1 + s * rows;
        float *cz = tr->d_cz + s * RD;
        float *xc = tr->d_xc + s * RD;
        float *u = tr->d_u + s * RD;
        float *a = tr->d_a + s * RD;
        float *h = tr->d_h + s * RD;
        float *y = tr->d_y + s * RD;
        float *x1 = tr->d_x1 + s * RD;
        float *xn2 = tr->d_xn2 + s * RD;
        float *rrms2 = tr->d_rrms2 + s * rows;
        float *g = tr->d_g + s * RF;
        float *up = tr->d_up + s * RF;
        float *mnode = tr->d_mnode + s * RF;
        float *x_in_slot = x_in;
        if (wubu_cuda_slot_inject_forward(tr, s, x_in_slot, T, B) != 0) return -1;

        if (tr->hyp_rmsnorm) {
            wubu_t_hyp_rmsnorm_fwd_kernel<<<(unsigned int)rows, 128u>>>(
                x_in, ln1, xn1, rrms1, D, 1e-5f,
                (float)tr->curve[l], (float)tr->hyp_qmax);
        } else {
            wubu_t_rmsnorm_fwd_kernel<<<(unsigned int)rows, 128u>>>(
                x_in, ln1, xn1, rrms1, D, 1e-5f);
        }
        if (cuda_launch_checked() != 0) return -1;

        wubu_t_conv1d_silu_kernel<<<WUBU_CUDA_GRID(RD, 256u), 256u>>>(
            xn1, conv_w, conv_b, cz, xc, rows, T, D);
        if (cuda_launch_checked() != 0) return -1;

        if (wubu_cuda_dev_gemm(xc, w_in, u, rows, D, D, false, true, D, D, D,
                               1.0f, 0.0f) != 0) return -1;
        if (wubu_cuda_mp2s_observe(tr, l, WUBU_MP2S_W_IN, xc, rows, D, 0) != 0) return -1;
        if (tr->loxorel_on) {
            if (wubu_cuda_loxorel_forward_host(tr, u, s, T, B) != 0) return -1;
        } else {
            if (tr->hyp_rope) {
                size_t n = rows * H;
                if (n > 0u)
                    wubu_t_hyp_rope_fwd_kernel<<<WUBU_CUDA_GRID(n, 32u), 32u>>>(
                        u, rows, H, DH, tr->rope_base, tr->ctx_scale,
                        tr->rope_yarn_scale, tr->rope_yarn_orig_ctx,
                        tr->rope_fallback_ctx, tr->rope_max_ctx, 0, T,
                        (float)tr->curve[l], (float)tr->hyp_qmax);
            } else {
                unsigned int half = (unsigned int)(DH / 2u);
                size_t n = rows * H * (size_t)half;
                if (n > 0u)
                    wubu_t_rope_kernel<<<WUBU_CUDA_GRID(n, 256u), 256u>>>(
                        u, rows, H, DH, tr->rope_base, tr->ctx_scale, 0, T);
            }
            if (cuda_launch_checked() != 0) return -1;
        }
        if (wubu_cuda_dev_gemm(xc, w_decay, a, rows, D, D, false, true, D, D, D,
                               1.0f, 0.0f) != 0) return -1;
        if (wubu_cuda_mp2s_observe(tr, l, WUBU_MP2S_W_DECAY, xc, rows, D, 0) != 0) return -1;
        wubu_t_bias_sigmoid_kernel<<<WUBU_CUDA_GRID(RD, 256u), 256u>>>(
            a, b_decay, rows, D);
        if (cuda_launch_checked() != 0) return -1;

        const float cval = (float)tr->curve[l];
        wubu_t_ball_fwd_kernel<<<BH, 32u>>>(
            a, u, h, y, tr->d_scalar, tr->d_scalar + 1, NULL,
            T, H, DH, cval, tr->product_head_split, tr->product_euc_curv,
            (float)ball_limit, (float)tr->tangent_beta, w_conf, B,
            (tr->nest_descriptor && l > 0u && tr->d_desc_sig)
                ? (tr->d_desc_sig + (l - 1u)) : NULL);
        if (cuda_launch_checked() != 0) return -1;
        if (tr->einstein_on) {
            if (wubu_cuda_einstein_forward_host(tr, h, y, rows, (double)cval) != 0) return -1;
        }

        if (tr->fmatrix_on && (uint32_t)l == tr->fmatrix_block) {
            /* Fixed Fibonacci F-matrix butterfly replaces this block's output
             * projection (identity-preserving residual init via the zero gate).
             * d_params lives on the device; stage the scalar gate on the host. */
            const size_t fm_tot = rows * ((D + 1u) / 2u);
            float fm_gate = 0.0f;
            if (cudaMemcpy(&fm_gate, tr->d_params + base + tr->lo_fmatrix_gate,
                           sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
                return -1;
            tr->d2h_bytes += sizeof(float);
            wubu_t_fmatrix_mix_fwd_kernel<<<WUBU_CUDA_GRID(fm_tot, 256u), 256u>>>(
                y, x_in, x1, fm_gate, rows, D, (int)tr->fmatrix_power);
            if (cuda_launch_checked() != 0) return -1;
        } else {
            cudaMemcpyAsync(x1, x_in, RD * sizeof(float), cudaMemcpyDeviceToDevice);
            if (wubu_cuda_dev_gemm(y, w_out, x1, rows, D, D, false, true, D, D, D,
                                   1.0f, 1.0f) != 0) return -1;
            if (wubu_cuda_mp2s_observe(tr, l, WUBU_MP2S_W_OUT, y, rows, D, 0) != 0) return -1;
        }

        if (tr->delta_on) {
            const size_t R = tr->delta_R, DR = tr->delta_DR;
            WuBuDeltaLayerDev dp;
            wubu_delta_layer_ptrs(tr, s, &dp);
            if (wubu_cuda_dev_gemm(xc, tr->d_params + base + tr->lo_delta_wk,
                                   dp.kraw, rows, DR, D, false, true, D, D, DR,
                                   1.0f, 0.0f) != 0) return -1;
            if (wubu_cuda_dev_gemm(xc, tr->d_params + base + tr->lo_delta_wq,
                                   dp.qraw, rows, DR, D, false, true, D, D, DR,
                                   1.0f, 0.0f) != 0) return -1;
            if (wubu_cuda_dev_gemm(xc, tr->d_params + base + tr->lo_delta_wv,
                                   dp.vv, rows, DR, D, false, true, D, D, DR,
                                   1.0f, 0.0f) != 0) return -1;
            if (wubu_cuda_dev_gemm(xc, tr->d_params + base + tr->lo_delta_wa,
                                   dp.za, rows, H, D, false, true, D, D, H,
                                   1.0f, 0.0f) != 0) return -1;
            if (wubu_cuda_dev_gemm(xc, tr->d_params + base + tr->lo_delta_wb,
                                   dp.zb, rows, H, D, false, true, D, D, H,
                                   1.0f, 0.0f) != 0) return -1;
            wubu_t_delta_fwd_kernel<<<BH, 32u>>>(
                dp.kraw, dp.qraw, dp.vv, dp.za, dp.zb,
                tr->d_params + base + tr->lo_delta_ba,
                tr->d_params + base + tr->lo_delta_bb,
                dp.alpha, dp.beta, dp.state, dp.o_all, T, H, R, B);
            if (cuda_launch_checked() != 0) return -1;
            if (wubu_cuda_dev_gemm(dp.o_all, tr->d_params + base + tr->lo_delta_wo,
                                   x1, rows, D, DR, false, true, DR, DR, D,
                                   1.0f, 1.0f) != 0) return -1;
        }

        if (tr->attn_on && !layer_ssm) {
            const size_t W = tr->attn_W;
            const double alpha = (double)tr->alpha_host[l];
            WuBuAttnLayerDev ap;
            wubu_attn_layer_ptrs(tr, s, &ap);
            cudaMemcpyAsync(ap.attn_x, x1, RD * sizeof(float),
                            cudaMemcpyDeviceToDevice);
            float alpha_f = 0.0f;
            cudaMemcpy(&alpha_f,
                       tr->d_params + base + tr->lo_alpha_c_attn,
                       sizeof(float), cudaMemcpyDeviceToHost);
            tr->d2h_bytes += sizeof(float);
            double ac = wubu_host_softplus_clamp_curv(tr->attn_c_min, tr->attn_c_max,
                                                      (double)alpha_f);
            const float *ln_a = tr->d_params + base + tr->lo_ln_attn;
            const float *w_q = tr->d_params + base + tr->lo_w_q;
            const float *w_k = tr->d_params + base + tr->lo_w_k;
            const float *w_v = tr->d_params + base + tr->lo_w_v;
            const float *w_o = tr->d_params + base + tr->lo_w_o;
            if (tr->hyp_rmsnorm) {
                wubu_t_hyp_rmsnorm_fwd_kernel<<<(unsigned int)rows, 128u>>>(
                    x1, ln_a, ap.xn_a, ap.rrms_a, D, 1e-5f,
                    (float)tr->curve[l], (float)tr->hyp_qmax);
            } else {
                wubu_t_rmsnorm_fwd_kernel<<<(unsigned int)rows, 128u>>>(
                    x1, ln_a, ap.xn_a, ap.rrms_a, D, 1e-5f);
            }
            if (cuda_launch_checked() != 0) return -1;
            if (wubu_cuda_dev_gemm(ap.xn_a, w_q, ap.Uq, rows, D, D, false, true,
                                   D, D, D, 1.0f, 0.0f) != 0) return -1;
            if (wubu_cuda_dev_gemm(ap.xn_a, w_k, ap.Uk, rows, D, D, false, true,
                                   D, D, D, 1.0f, 0.0f) != 0) return -1;
            if (wubu_cuda_dev_gemm(ap.xn_a, w_v, ap.Uv, rows, D, D, false, true,
                                   D, D, D, 1.0f, 0.0f) != 0) return -1;
            const int layer_lin =
                ((tr->linear_attn_mask >> l) & 1u) != 0u ? 1 : 0;
            if (layer_lin) {
                if (DH > 64u) return -1;
                const unsigned int lblock = 64u;
                const size_t lsm =
                    (size_t)(DH * DH + DH + lblock) * sizeof(float);
                wubu_t_linattn_fwd_kernel<<<BH, lblock, lsm>>>(
                    ap.Uq, ap.Uk, ap.Uv, ap.probs, ap.y,
                    (int)T, (int)H, (int)DH, 1e-6f, (int)B);
                if (cuda_launch_checked() != 0) return -1;
            } else {
            if (tr->complex_on) {
                if (wubu_cuda_complex_block_gemm(ap.xn_a,
                        tr->d_params + base + tr->lo_complex_q,
                        ap.Uq, rows, D, 1) != 0) return -1;
            }
            wubu_t_attn_lift_kernel<<<WUBU_CUDA_GRID(rows * H, 256u), 256u>>>(
                ap.Uq, ap.q, rows, H, DH, (float)ac, (float)tr->attn_tau, 0.998f,
                tr->d_scalar + 1);
            if (cuda_launch_checked() != 0) return -1;
            wubu_t_attn_lift_kernel<<<WUBU_CUDA_GRID(rows * H, 256u), 256u>>>(
                ap.Uk, ap.k, rows, H, DH, (float)ac, (float)tr->attn_tau, 0.998f,
                tr->d_scalar + 1);
            if (cuda_launch_checked() != 0) return -1;
            wubu_t_attn_lift_kernel<<<WUBU_CUDA_GRID(rows * H, 256u), 256u>>>(
                ap.Uv, ap.v, rows, H, DH, (float)ac, (float)tr->attn_tau, 0.998f,
                tr->d_scalar + 1);
            if (cuda_launch_checked() != 0) return -1;
            if (tr->attn_use_nest) {
                wubu_t_attn_nest_kernel<<<BH, 64u>>>(
                    ap.k, ap.v, ap.knest, ap.vnest, T, W, H, DH, (float)ac,
                    (float)tr->attn_rho, 1e-12f, 0.998f, tr->d_scalar + 1, B);
                if (cuda_launch_checked() != 0) return -1;
            }
            wubu_t_attn_mix_fwd_kernel<<<WUBU_CUDA_GRID(rows * H, 256u), 256u>>>(
                ap.q, ap.k, ap.v, ap.knest, ap.vnest,
                tr->d_params + base + tr->lo_log_beta_attn,
                ap.probs, ap.y, rows, W, tr->attn_max_slots, H, DH,
                tr->attn_use_nest, (float)ac, 1e-9f, 1e-12f, 0.998f, 20.0f,
                tr->d_scalar + 1, T, tr->attn_agg);
            if (cuda_launch_checked() != 0) return -1;
            if (tr->attn_entropy_floor > 0.0 && tr->d_attn_ent) {
                wubu_t_attn_entropy_reduce_kernel<<<(unsigned int)H, 128u>>>(
                    ap.probs, rows, W, tr->attn_max_slots, H, T,
                    tr->attn_use_nest, (float)tr->attn_entropy_floor,
                    (float)tr->attn_entropy_weight, tr->d_attn_ent, tr->d_scalar);
                if (cuda_launch_checked() != 0) return -1;
            }
            }
            if (wubu_cuda_dev_gemm(ap.y, w_o, x1, rows, D, D, false, true, D, D, D,
                                   1.0f, 1.0f) != 0) return -1;
            (void)alpha;
        }

        if (layer_ssm) {
            if (wubu_cuda_ssm_layer_forward(tr, l, s, T, B) != 0) return -1;
        }

        if (tr->hyp_rmsnorm) {
            wubu_t_hyp_rmsnorm_fwd_kernel<<<(unsigned int)rows, 128u>>>(
                x1, ln2, xn2, rrms2, D, 1e-5f,
                (float)tr->curve[l], (float)tr->hyp_qmax);
        } else {
            wubu_t_rmsnorm_fwd_kernel<<<(unsigned int)rows, 128u>>>(
                x1, ln2, xn2, rrms2, D, 1e-5f);
        }
        if (cuda_launch_checked() != 0) return -1;

        if (tr->ball_moe_on) {
            if (wubu_cuda_ball_moe_ffn_forward_host(tr, l, s, rows) != 0) return -1;
        } else if (tr->curv_moe_on) {
            const size_t moe_layer =
                tr->S * (2u * D + 1u + 2u * (size_t)tr->moe_E
                             + 2u * (size_t)tr->moe_k
                             + 5u * (size_t)tr->moe_k * D
                             + 3u * (size_t)tr->moe_k * (size_t)tr->moe_Fe);
            float *cache_l = tr->d_moe_cache + s * moe_layer;
            int *sel_l = tr->d_moe_sel + s * tr->S * (size_t)tr->moe_k;
            double *loads_l = tr->d_moe_loads + s * (size_t)tr->moe_E;
            if (cudaMemsetAsync(loads_l, 0,
                                (size_t)tr->moe_E * sizeof(double)) != cudaSuccess)
                return -1;
            const size_t smem = (5u * D + (size_t)tr->moe_Fe
                                 + 2u * (size_t)tr->moe_E
                                 + 2u * (size_t)tr->moe_k + 32u) * sizeof(double);
            const double floor_c = tr->c_min_base
                                 * pow(tr->c_min_ratio, (double)l);
            wubu_t_curv_moe_fwd_kernel<<<(unsigned int)rows,
                                          WUBU_CURV_MOE_BLOCK,
                                          smem>>>(
                x1, xn2,
                w_gate, w_up, w_down,
                tr->d_params + base + tr->lo_moe_proto,
                tr->d_params + base + tr->lo_moe_curv,
                x_out, cache_l, sel_l, loads_l,
                (int)rows, (int)D, tr->moe_E, tr->moe_k, tr->moe_Fe,
                tr->curve[l], floor_c, ball_limit,
                tr->moe_temp, tr->moe_euclid, 1e-6);
            if (cuda_launch_checked() != 0) return -1;
        } else {
        if (wubu_cuda_dev_gemm(xn2, w_gate, g, rows, F, D, false, true, D, D, F,
                               1.0f, 0.0f) != 0) return -1;
        if (wubu_cuda_mp2s_observe(tr, l, WUBU_MP2S_W_GATE, xn2, rows, D, 0) != 0) return -1;
        if (wubu_cuda_mp2s_observe(tr, l, WUBU_MP2S_W_UP, xn2, rows, D, 0) != 0) return -1;
        if (wubu_cuda_dev_gemm(xn2, w_up, up, rows, F, D, false, true, D, D, F,
                               1.0f, 0.0f) != 0) return -1;
        wubu_t_ffn_act_kernel<<<WUBU_CUDA_GRID(RF, 256u), 256u>>>(
            g, up, mnode, RF, tr->ffn_kind);
        if (cuda_launch_checked() != 0) return -1;
        if (tr->ffn_topk > 0u) {
            wubu_t_topk_mask_kernel<<<WUBU_CUDA_GRID(rows, 256u), 256u>>>(
                mnode, tr->d_tmask, rows, F, tr->ffn_topk);
            if (cuda_launch_checked() != 0) return -1;
            wubu_t_mask_apply_kernel<<<WUBU_CUDA_GRID(RF, 256u), 256u>>>(
                mnode, tr->d_tmask, RF);
            if (cuda_launch_checked() != 0) return -1;
        }

        cudaMemcpyAsync(x_out, x1, RD * sizeof(float), cudaMemcpyDeviceToDevice);
        if (wubu_cuda_dev_gemm(mnode, w_down, x_out, rows, D, F, false, true, F, F, D,
                               1.0f, 1.0f) != 0) return -1;
        if (wubu_cuda_mp2s_observe(tr, l, WUBU_MP2S_W_DOWN, mnode, rows, F, 0) != 0) return -1;
        }
        if (tr->curv_router_on) {
            cudaMemcpyAsync(tr->d_xr_in + s * RD, x_out, RD * sizeof(float),
                            cudaMemcpyDeviceToDevice);
            wubu_t_curv_router_fwd_kernel<<<(unsigned int)rows, 64u>>>(
                tr->d_xr_in + s * RD, xn1,
                tr->d_params + base + tr->lo_curv_router, x_out,
                tr->d_bal + l * 6u, rows, D, H, DH, tr->curv_topk,
                tr->curv_max, tr->curv_lo);
            if (cuda_launch_checked() != 0) return -1;
        }
        if (tr->tangent_flow && tr->lo_tangent_flow != SIZE_MAX && s + 1u < tr->n_slots) {
            float *pre = tr->d_tf_pre + s * RD;
            cudaMemcpyAsync(pre, x_out, RD * sizeof(float), cudaMemcpyDeviceToDevice);
            const float *tfraw = tr->d_params + base + tr->lo_tangent_flow;
            size_t shbytes = 2u * tr->tf_rank * sizeof(float);
            wubu_t_tangent_flow_fwd_kernel<<<(unsigned int)rows, 128u, shbytes>>>(
                pre, x_out, tfraw, rows, D, tr->tf_rank, tr->tf_gain,
                tr->tf_identity);
            if (cuda_launch_checked() != 0) return -1;
        }
        if (tr->layer_transport && s + 1u < tr->n_slots) {
            float *pre = tr->d_tr_pre + s * RD;
            cudaMemcpyAsync(pre, x_out, RD * sizeof(float), cudaMemcpyDeviceToDevice);
            wubu_t_transport_fwd_kernel<<<(unsigned int)rows, 128u>>>(
                pre, x_out, rows, D, tr->curve[l], tr->curve[tr->slot_phys[s + 1u]], ball_limit);
            if (cuda_launch_checked() != 0) return -1;
        }
        if (tr->nest_transition && tr->lo_nest_rot != SIZE_MAX && s + 1u < tr->n_slots) {
            float *pre = tr->d_nest_pre + s * RD;
            cudaMemcpyAsync(pre, x_out, RD * sizeof(float), cudaMemcpyDeviceToDevice);
            const float *nraw = tr->d_params + base + tr->lo_nest_rot;
            size_t shbytes = (3u * D + 128u) * sizeof(double);
            wubu_t_nest_fwd_kernel<<<(unsigned int)rows, 128u, shbytes>>>(
                pre, x_out, nraw, rows, D,
                (tr->nest_transition == 2) ? 1 : 0);
            if (cuda_launch_checked() != 0) return -1;
        }
        if (tr->huginn_on && s == 0u && tr->d_anchor) {
            if (cudaMemcpyAsync(tr->d_anchor, x_out, RD * sizeof(float),
                                cudaMemcpyDeviceToDevice) != cudaSuccess) return -1;
        }

        if (tr->nest_boundary && tr->lo_nest_boundary != SIZE_MAX && s + 1u < tr->n_slots) {
            float *pre = tr->d_bn_pre + s * RD;
            cudaMemcpyAsync(pre, x_out, RD * sizeof(float), cudaMemcpyDeviceToDevice);
            const float *braw = tr->d_params + base + tr->lo_nest_boundary;
            const float *nraw = (tr->nest_transition && tr->lo_nest_rot != SIZE_MAX)
                                    ? (tr->d_params + base + tr->lo_nest_rot) : NULL;
            size_t shbytes = (8u * (D + 1u)) * sizeof(double);
            wubu_t_nest_boundary_fwd_kernel<<<(unsigned int)rows, 1u, shbytes>>>(
                pre, x_out, braw, nraw,
                (tr->nest_transition == 2) ? 1 : 0,
                tr->curve[l], tr->curve[tr->slot_phys[s + 1u]],
                (tr->layer_transport != 0) ? 1 : 0,
                tr->nest_boundary_k, tr->nest_boundary_ktot, rows, D);
            if (cuda_launch_checked() != 0) return -1;
        }
    }

    /* final RMSNorm + LM head */
    {
        const float *ln_f = tr->d_params + tr->off_ln_f;
        const float *lm_w = (tr->geo_on || tr->off_lm_w == SIZE_MAX)
                          ? NULL : (tr->d_params + tr->off_lm_w);
        const float *lm_b = tr->d_params + tr->off_lm_b;
        if (tr->ep_readout && lm_w != NULL) {
            wubu_t_ep_map_rows_kernel<<<(unsigned int)V, 128u>>>(
                tr->d_params + tr->off_lm_w, tr->d_ep_lm, V, D, tr->ep_curv);
            if (cuda_launch_checked() != 0) return -1;
            lm_w = tr->d_ep_lm;
        }
        float *x_final = tr->d_x + tr->n_slots * RD;
        if (tr->hyp_rmsnorm) {
            wubu_t_hyp_rmsnorm_fwd_kernel<<<(unsigned int)rows, 128u>>>(
                x_final, ln_f, tr->d_xf, tr->d_rrmsf, D, 1e-5f,
                (float)tr->curve[0], (float)tr->hyp_qmax);
        } else {
            wubu_t_rmsnorm_fwd_kernel<<<(unsigned int)rows, 128u>>>(
                x_final, ln_f, tr->d_xf, tr->d_rrmsf, D, 1e-5f);
        }
        if (cuda_launch_checked() != 0) return -1;
        if (tr->ball_vae_on) {
            const uint64_t vseed = tr->adam_step * 0x9E3779B97F4A7C15ULL +
                                   0xD1B54A32D192ED03ULL;
            const double vc = (tr->curve[0] > 0.0) ? tr->curve[0] : 1.0;
            wubu_t_ball_vae_fwd_kernel<<<WUBU_CUDA_GRID(rows, 128u), 128u>>>(
                tr->d_xf, tr->d_vae_mu, tr->d_vae_vnoise, tr->d_vae_xr,
                rows, D, vc, tr->ball_vae_sigma, tr->ball_vae_weight,
                vseed, tr->d_scalar, tr->ball_vae_eval_mean ? 0 : 1);
            if (cuda_launch_checked() != 0) return -1;
        }
        if (tr->geo_on) {
            const double gcurv = (tr->geo_curv > 0.0) ? tr->geo_curv : tr->curve[0];
            wubu_t_geo_logits_kernel<<<(unsigned int)rows, 128u>>>(
                tr->d_xf, emb_view,
                tr->d_params + tr->off_geo_tau, tr->d_logits,
                rows, V, D, gcurv, tr->geo_max_d2,
                tr->geo_tau_min, tr->geo_tau_max);
            if (cuda_launch_checked() != 0) return -1;
        } else if (wubu_cuda_dev_gemm(tr->d_xf, lm_w, tr->d_logits, rows, V, D,
                                      false, true, D, D, V, 1.0f, 0.0f) != 0) {
            return -1;
        }
        if (tr->lorentz_on && tr->host_model && tr->d_lor_base && tr->d_lor_scores) {
            float *h_xf = (float *)malloc(RD * sizeof(float));
            float *h_logits = (float *)malloc(rows * V * sizeof(float));
            float *h_base = (float *)malloc(rows * V * sizeof(float));
            float *h_lor = (float *)malloc(rows * V * sizeof(float));
            if (!h_xf || !h_logits || !h_base || !h_lor) {
                free(h_xf); free(h_logits); free(h_base); free(h_lor); return -1;
            }
            if (cudaMemcpy(h_xf, tr->d_xf, RD * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
                cudaMemcpy(h_logits, tr->d_logits, rows * V * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
                free(h_xf); free(h_logits); free(h_base); free(h_lor); return -1;
            }
            if (wubu_cuda_pull_params(tr) != 0) {
                free(h_xf); free(h_logits); free(h_base); free(h_lor); return -1;
            }
            wubu_lorentz_mix_host(tr->host_model, h_xf, rows, h_logits, h_base, h_lor);
            if (cudaMemcpy(tr->d_logits, h_logits, rows * V * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
                cudaMemcpy(tr->d_lor_base, h_base, rows * V * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
                cudaMemcpy(tr->d_lor_scores, h_lor, rows * V * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
                free(h_xf); free(h_logits); free(h_base); free(h_lor); return -1;
            }
            free(h_xf); free(h_logits); free(h_base); free(h_lor);
        }
        wubu_t_ce_kernel<<<WUBU_CUDA_GRID(rows, 128u), 128u>>>(
            tr->d_logits, lm_b, tr->d_grad + tr->off_lm_b, tr->d_tok, rows, V,
            1.0 / (double)rows, tr->logit_softcap, tr->z_loss, tr->d_scalar,
            T, tok_stride);
        if (cuda_launch_checked() != 0) return -1;
    }
    if (tr->ball_flow_on) {
        const uint64_t fseed = tr->adam_step * 0x9E3779B97F4A7C15ULL +
                               0xBF58476D1CE4E5B9ULL;
        const double fc = (tr->curve[0] > 0.0) ? tr->curve[0] : 1.0;
        wubu_t_ball_flow_fwd_kernel<<<WUBU_CUDA_GRID(rows, 128u), 128u>>>(
            tr->d_xf, tr->d_params + tr->off_flow_w, tr->d_params + tr->off_flow_b,
            tr->d_params + tr->off_flow_wt,
            tr->d_bf_mu, tr->d_bf_vt, tr->d_bf_vp, tr->d_bf_xr, tr->d_bf_path,
            rows, D, fc, tr->ball_flow_noise, tr->ball_flow_weight,
            fseed, tr->ball_flow_steps, tr->d_scalar);
        if (cuda_launch_checked() != 0) return -1;
    }
    if (tr->entail_cone_on) {
        if (cudaMemsetAsync(tr->d_entail_dxf, 0, rows * D * sizeof(float)) != cudaSuccess)
            return -1;
        const double ent_c = (tr->curve[0] > 0.0) ? tr->curve[0] : 1.0;
        const double ent_rmax = 0.9 * sqrt(tr->hyp_qmax / ent_c);
        const size_t ent_smem = (2u * D + (size_t)WUBU_ENTAIL_SC_COUNT) * sizeof(double);
        wubu_t_entail_cone_kernel<<<(unsigned int)B, 128u, ent_smem>>>(
            tr->d_xf, tr->d_entail_dxf, tr->d_entail_pairs, tr->d_entail_npairs,
            tr->d_scalar, (int)D, (int)T, tr->entail_cone_weight,
            tr->entail_cone_aperture, ent_c, ent_rmax, tr->entail_cone_grad_cap);
        if (cuda_launch_checked() != 0) return -1;
    }
    if (tr->curv_router_on && tr->curv_bal != 0.0) {
        wubu_t_curv_router_balloss_kernel<<<1u, 1u>>>(
            tr->d_bal, L, rows, tr->curv_bal, tr->d_scalar);
        if (cuda_launch_checked() != 0) return -1;
    }
    if (tr->ball_infonce_on) {
        const size_t K = (T - 1u) / (size_t)tr->ball_infonce_stride;
        if (K >= 2u) {
            const double bc = (tr->ball_infonce_curv > 0.0)
                            ? tr->ball_infonce_curv : tr->curve[0];
            const double scale = tr->ball_infonce_weight
                               / (double)(B * (K - 1u));
            const size_t smem = (32u + 2u * D + K) * sizeof(double);
            wubu_t_ball_infonce_fwd_kernel<<<(unsigned int)(B * K), 128u, smem>>>(
                tr->d_xf, (int)T, (int)D, (int)tr->ball_infonce_stride, (int)K,
                bc, tr->ball_infonce_temp, scale, tr->d_scalar);
            if (cuda_launch_checked() != 0) return -1;
        }
    }
    return 0;
}


static int wubu_cuda_pull_params(WuBuGpuTrainer *tr)
{
    if (!tr->host_model || !tr->host_model->params) return -1;
    if (cudaMemcpy(tr->host_model->params, tr->d_params,
                   tr->n_params * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
        return -1;
    return 0;
}

static int wubu_cuda_lorentz_backward_host(WuBuGpuTrainer *tr, size_t rows)
{
    if (!tr->lorentz_on || !tr->host_model || !tr->d_lor_base || !tr->d_lor_scores) return 0;
    const size_t D = tr->D, V = tr->V;
    const size_t RD = rows * D;
    const size_t RV = rows * V;
    if (wubu_cuda_pull_params(tr) != 0) return -1;
    float *h_xf = (float *)malloc(RD * sizeof(float));
    float *h_dl = (float *)malloc(RV * sizeof(float));
    float *h_base = (float *)malloc(RV * sizeof(float));
    float *h_lor = (float *)malloc(RV * sizeof(float));
    float *h_dxf = (float *)calloc(RD, sizeof(float));
    float *h_grad = (float *)calloc(tr->n_params, sizeof(float));
    float *h_dxf_dev = (float *)malloc(RD * sizeof(float));
    float *h_grad_dev = (float *)malloc(tr->n_params * sizeof(float));
    if (!h_xf || !h_dl || !h_base || !h_lor || !h_dxf || !h_grad || !h_dxf_dev || !h_grad_dev) {
        free(h_xf); free(h_dl); free(h_base); free(h_lor); free(h_dxf); free(h_grad); free(h_dxf_dev); free(h_grad_dev);
        return -1;
    }
    int rc = 0;
    if (cudaMemcpy(h_xf, tr->d_xf, RD * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(h_dl, tr->d_logits, RV * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(h_base, tr->d_lor_base, RV * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(h_lor, tr->d_lor_scores, RV * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        rc = -1;
    } else {
        WuBuModel *m = tr->host_model;
        const double g = 1.0 / (1.0 + exp(-(double)m->params[m->off_lorentz_mix]));
        const double sc = (double)m->params[m->off_lorentz_scale];
        double dmix = 0.0, dscale = 0.0;
        for (size_t i = 0; i < RV; i++) {
            double dl = (double)h_dl[i];
            double lor = (double)h_lor[i];
            double base = (double)h_base[i];
            dmix += dl * (sc * lor - base) * g * (1.0 - g);
            dscale += dl * g * lor;
            h_lor[i] = (float)(dl * g * sc);
            h_dl[i] = (float)((1.0 - g) * dl);
        }
        h_grad[m->off_lorentz_mix] += (float)dmix;
        h_grad[m->off_lorentz_scale] += (float)dscale;
        wubu_lorentz_backward_host(m, h_xf, rows, h_lor, h_dxf, h_grad);
        if (cudaMemcpy(h_grad_dev, tr->d_grad, tr->n_params * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
            rc = -1;
        } else {
            for (size_t i = 0; i < tr->n_params; i++) h_grad_dev[i] += h_grad[i];
            if (cudaMemcpy(tr->d_logits, h_dl, RV * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
                cudaMemcpy(tr->d_lor_dxf, h_dxf, RD * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
                cudaMemcpy(tr->d_grad, h_grad_dev, tr->n_params * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess)
                rc = -1;
        }
    }
    free(h_xf); free(h_dl); free(h_base); free(h_lor); free(h_dxf); free(h_grad); free(h_dxf_dev); free(h_grad_dev);
    return rc;
}

static int wubu_cuda_trainer_backward(WuBuGpuTrainer *tr, size_t T, size_t B,
                                      double w_conf)
{
    const size_t D = tr->D, H = tr->H, DH = tr->DH, F = tr->F, V = tr->V, L = tr->L;
    const size_t rows = B * T;
    const size_t RD = rows * D;
    const size_t RF = rows * F;
    const size_t tok_stride = T + 1u;
    const unsigned int BH = (unsigned int)(B * H);
    const double ball_limit = 1.0 - tr->c_min_base;

    /* Refresh the EuclidParam read-time views (parameters are unchanged
     * between the forward and backward passes). */
    const float *emb_view = tr->d_params + tr->off_emb;
    const float *lm_view = (tr->off_lm_w == SIZE_MAX)
                         ? NULL : (tr->d_params + tr->off_lm_w);
    if (tr->ep_embed) {
        wubu_t_ep_map_rows_kernel<<<(unsigned int)V, 128u>>>(
            tr->d_params + tr->off_emb, tr->d_ep_emb, V, D, tr->ep_curv);
        if (cuda_launch_checked() != 0) return -1;
        emb_view = tr->d_ep_emb;
    }
    if (tr->ep_readout && lm_view != NULL) {
        wubu_t_ep_map_rows_kernel<<<(unsigned int)V, 128u>>>(
            tr->d_params + tr->off_lm_w, tr->d_ep_lm, V, D, tr->ep_curv);
        if (cuda_launch_checked() != 0) return -1;
        lm_view = tr->d_ep_lm;
    }

    if (tr->lorentz_on) {
        if (wubu_cuda_lorentz_backward_host(tr, rows) != 0) return -1;
    }

    /* LM head backward: d_grad[lm_w] = dlogits^T @ xf, dxf = dlogits @ lm_w */
    if (tr->geo_on) {
        const double gcurv = (tr->geo_curv > 0.0) ? tr->geo_curv : tr->curve[0];
        cudaMemsetAsync(tr->d_dxf, 0, RD * sizeof(float));
        wubu_t_geo_logits_bwd_kernel<<<(unsigned int)rows, 128u>>>(
            tr->d_logits, tr->d_xf, emb_view,
            tr->d_params + tr->off_geo_tau, tr->d_dxf,
            tr->d_grad + tr->off_emb, tr->d_grad + tr->off_geo_tau,
            rows, V, D, gcurv, tr->geo_max_d2,
            tr->geo_tau_min, tr->geo_tau_max);
        if (cuda_launch_checked() != 0) return -1;
    } else {
        if (wubu_cuda_dev_gemm(tr->d_logits, tr->d_xf,
                               tr->d_grad + tr->off_lm_w,
                               V, D, rows, true, false, V, D, D, 1.0f, 0.0f) != 0) return -1;
        if (wubu_cuda_dev_gemm(tr->d_logits, lm_view, tr->d_dxf,
                               rows, D, V, false, false, V, D, D, 1.0f, 0.0f) != 0) return -1;
    }

    if (tr->ball_flow_on) {
        const uint64_t fseed = tr->adam_step * 0x9E3779B97F4A7C15ULL +
                               0xBF58476D1CE4E5B9ULL;
        const double fc = (tr->curve[0] > 0.0) ? tr->curve[0] : 1.0;
        wubu_t_ball_flow_bwd_kernel<<<WUBU_CUDA_GRID(rows, 128u), 128u>>>(
            tr->d_params + tr->off_flow_w, tr->d_params + tr->off_flow_b,
            tr->d_params + tr->off_flow_wt,
            tr->d_bf_mu, tr->d_bf_vt, tr->d_bf_vp, tr->d_bf_xr, tr->d_bf_path,
            tr->d_grad, tr->d_dxf, rows, D, fc, tr->ball_flow_noise,
            tr->ball_flow_weight, fseed, tr->ball_flow_steps,
            tr->off_flow_w, tr->off_flow_b, tr->off_flow_wt);
        if (cuda_launch_checked() != 0) return -1;
    }
    if (tr->entail_cone_on) {
        const size_t nd = rows * D;
        wubu_t_vec_add_kernel<<<WUBU_CUDA_GRID(nd, 256u), 256u>>>(
            tr->d_dxf, tr->d_entail_dxf, nd);
        if (cuda_launch_checked() != 0) return -1;
    }
    /* Ball-InfoNCE also consumes the sampled latent xf (z), so its gradient
     * must be accumulated before the VAE backward pulls dL/dz through
     * exp_0/log_0. */

    if (tr->lorentz_on && tr->d_lor_dxf) {
        wubu_t_vec_add_kernel<<<WUBU_CUDA_GRID(RD, 256u), 256u>>>(
            tr->d_dxf, tr->d_lor_dxf, RD);
        if (cuda_launch_checked() != 0) return -1;
    }

    cudaMemsetAsync(tr->d_dx, 0, RD * sizeof(float));
    if (tr->ball_infonce_on) {
        const size_t K = (T - 1u) / (size_t)tr->ball_infonce_stride;
        if (K >= 2u) {
            const double bc = (tr->ball_infonce_curv > 0.0)
                            ? tr->ball_infonce_curv : tr->curve[0];
            const double scale = tr->ball_infonce_weight
                               / (double)(B * (K - 1u));
            const size_t smem = (32u + 5u * D + K) * sizeof(double);
            wubu_t_ball_infonce_bwd_kernel<<<(unsigned int)(B * K), 128u, smem>>>(
                tr->d_xf, tr->d_dxf, (int)T, (int)D,
                (int)tr->ball_infonce_stride, (int)K,
                bc, tr->ball_infonce_temp, scale);
            if (cuda_launch_checked() != 0) return -1;
        }
    }
    if (tr->ball_vae_on) {
        const double vc = (tr->curve[0] > 0.0) ? tr->curve[0] : 1.0;
        wubu_t_ball_vae_bwd_kernel<<<WUBU_CUDA_GRID(rows, 128u), 128u>>>(
            tr->d_vae_mu, tr->d_vae_vnoise, tr->d_vae_xr,
            tr->d_dxf, rows, D, vc, tr->ball_vae_weight);
        if (cuda_launch_checked() != 0) return -1;
    }

    cudaMemsetAsync(tr->d_dx, 0, RD * sizeof(float));
    if (tr->hyp_rmsnorm) {
        wubu_t_hyp_rmsnorm_bwd_kernel<<<(unsigned int)rows, 128u>>>(
            tr->d_x + tr->n_slots * RD, tr->d_params + tr->off_ln_f, tr->d_rrmsf, tr->d_dxf,
            tr->d_dx, tr->d_grad + tr->off_ln_f, D, 1e-5f,
            (float)tr->curve[0], (float)tr->hyp_qmax, NULL, 0.0f);
    } else {
        wubu_t_rmsnorm_bwd_kernel<<<(unsigned int)rows, 128u>>>(
            tr->d_x + tr->n_slots * RD, tr->d_params + tr->off_ln_f, tr->d_rrmsf, tr->d_dxf,
            tr->d_dx, tr->d_grad + tr->off_ln_f, D);
    }
    if (cuda_launch_checked() != 0) return -1;

    if (tr->d_dx_pre)
        cudaMemsetAsync(tr->d_dx_pre, 0, RD * sizeof(float));

    for (size_t ss = tr->n_slots; ss-- > 0u; ) {
        const size_t s = ss;
        const size_t l = tr->slot_phys[s];
        if (tr->slot_detached[s]) continue;
        const int layer_ssm = (tr->ssm_on && ((tr->ssm_mask >> l) & 1u) != 0u) ? 1 : 0;
        const size_t base = tr->off_layers + l * tr->layer_stride;
        const float *ln1 = tr->d_params + base + tr->lo_ln1;
        const float *conv_w = tr->d_params + base + tr->lo_conv_w;
        const float *w_in = tr->d_params + base + tr->lo_w_in;
        const float *w_decay = tr->d_params + base + tr->lo_w_decay;
        const float *w_out = tr->d_params + base + tr->lo_w_out;
        const float *ln2 = tr->d_params + base + tr->lo_ln2;
        const float *w_gate = tr->d_params + base + tr->lo_w_gate;
        const float *w_up = tr->d_params + base + tr->lo_w_up;
        const float *w_down = tr->d_params + base + tr->lo_w_down;

        float *x_in = tr->d_x + s * RD;
        float *xn1 = tr->d_xn1 + s * RD;
        float *rrms1 = tr->d_rrms1 + s * rows;
        float *cz = tr->d_cz + s * RD;
        float *xc = tr->d_xc + s * RD;
        float *u = tr->d_u + s * RD;
        float *a = tr->d_a + s * RD;
        float *h = tr->d_h + s * RD;
        float *y = tr->d_y + s * RD;
        float *x1 = tr->d_x1 + s * RD;
        float *xn2 = tr->d_xn2 + s * RD;
        float *rrms2 = tr->d_rrms2 + s * rows;
        float *g = tr->d_g + s * RF;
        float *up = tr->d_up + s * RF;
        float *mnode = tr->d_mnode + s * RF;

        if (tr->curv_router_on) {
            cudaMemsetAsync(tr->d_xr_dr, 0, RD * sizeof(float));
            wubu_t_curv_router_bwd_kernel<<<(unsigned int)rows, 64u>>>(
                tr->d_xr_in + s * RD, xn1,
                tr->d_params + base + tr->lo_curv_router,
                tr->d_dx, tr->d_dx, tr->d_xr_dr,
                tr->d_grad + base + tr->lo_curv_router,
                tr->d_bal + l * 6u, rows, D, H, DH, tr->curv_topk,
                tr->curv_max, tr->curv_lo, tr->curv_bal);
            if (cuda_launch_checked() != 0) return -1;
        }

        if (tr->ball_moe_on) {
            if (wubu_cuda_ball_moe_ffn_backward_host(tr, l, s, rows) != 0) return -1;
        } else if (tr->curv_moe_on) {
            const size_t moe_layer =
                tr->S * (2u * D + 1u + 2u * (size_t)tr->moe_E
                             + 2u * (size_t)tr->moe_k
                             + 5u * (size_t)tr->moe_k * D
                             + 3u * (size_t)tr->moe_k * (size_t)tr->moe_Fe);
            float *cache_l = tr->d_moe_cache + s * moe_layer;
            int *sel_l = tr->d_moe_sel + s * tr->S * (size_t)tr->moe_k;
            double *loads_l = tr->d_moe_loads + s * (size_t)tr->moe_E;
            const size_t smem = (17u * D + 6u * (size_t)tr->moe_Fe
                                 + 2u * (size_t)tr->moe_E
                                 + 3u * (size_t)tr->moe_k + 32u) * sizeof(double);
            const double floor_c = tr->c_min_base
                                 * pow(tr->c_min_ratio, (double)l);
            wubu_t_curv_moe_bwd_kernel<<<(unsigned int)rows,
                                          WUBU_CURV_MOE_BLOCK,
                                          smem>>>(
                xn2, w_gate, w_up, w_down,
                tr->d_params + base + tr->lo_moe_proto,
                tr->d_params + base + tr->lo_moe_curv,
                cache_l, sel_l, loads_l,
                tr->d_dx, tr->d_dt3, tr->d_dxn2,
                tr->d_grad + base + tr->lo_w_gate,
                tr->d_grad + base + tr->lo_w_up,
                tr->d_grad + base + tr->lo_w_down,
                tr->d_grad + base + tr->lo_moe_proto,
                tr->d_grad + base + tr->lo_moe_curv,
                (int)rows, (int)D, tr->moe_E, tr->moe_k, tr->moe_Fe,
                tr->curve[l], floor_c, tr->moe_temp, tr->moe_euclid,
                1e-6, tr->moe_balance);
            if (cuda_launch_checked() != 0) return -1;
            wubu_t_vec_add_kernel<<<WUBU_CUDA_GRID(RD, 256u), 256u>>>(
                tr->d_dx, tr->d_dt3, RD);
            if (cuda_launch_checked() != 0) return -1;
        } else {
        /* FFN: dw_down = dx^T @ m ; dm = dx @ w_down */
        if (wubu_cuda_dev_gemm(tr->d_dx, mnode,
                               tr->d_grad + base + tr->lo_w_down,
                               D, F, rows, true, false, D, F, F, 1.0f, 0.0f) != 0) return -1;
        if (wubu_cuda_mp2s_observe(tr, l, WUBU_MP2S_W_DOWN, tr->d_dx, rows, D, 1) != 0) return -1;
        if (wubu_cuda_dev_gemm(tr->d_dx, w_down, tr->d_dm,
                               rows, F, D, false, false, D, F, F, 1.0f, 0.0f) != 0) return -1;
        wubu_t_ffn_act_bwd_kernel<<<WUBU_CUDA_GRID(RF, 256u), 256u>>>(
            g, up, tr->d_dm, tr->d_df1, tr->d_df2, RF, tr->ffn_kind);
        if (cuda_launch_checked() != 0) return -1;
        if (tr->ffn_topk > 0u) {
            wubu_t_topk_mask_kernel<<<WUBU_CUDA_GRID(rows, 256u), 256u>>>(
                mnode, tr->d_tmask, rows, F, tr->ffn_topk);
            if (cuda_launch_checked() != 0) return -1;
            wubu_t_mask_apply_kernel<<<WUBU_CUDA_GRID(RF, 256u), 256u>>>(
                tr->d_df1, tr->d_tmask, RF);
            if (cuda_launch_checked() != 0) return -1;
            wubu_t_mask_apply_kernel<<<WUBU_CUDA_GRID(RF, 256u), 256u>>>(
                tr->d_df2, tr->d_tmask, RF);
            if (cuda_launch_checked() != 0) return -1;
        }

        if (wubu_cuda_dev_gemm(tr->d_df1, xn2, tr->d_grad + base + tr->lo_w_gate,
                               F, D, rows, true, false, F, D, D, 1.0f, 0.0f) != 0) return -1;
        if (wubu_cuda_mp2s_observe(tr, l, WUBU_MP2S_W_GATE, tr->d_df1, rows, F, 1) != 0) return -1;
        if (wubu_cuda_mp2s_observe(tr, l, WUBU_MP2S_W_UP, tr->d_df2, rows, F, 1) != 0) return -1;
        if (wubu_cuda_dev_gemm(tr->d_df2, xn2, tr->d_grad + base + tr->lo_w_up,
                               F, D, rows, true, false, F, D, D, 1.0f, 0.0f) != 0) return -1;

        /* dxn2 = df1 @ w_gate + df2 @ w_up */
        if (wubu_cuda_dev_gemm(tr->d_df1, w_gate, tr->d_dxn2,
                               rows, D, F, false, false, F, D, D, 1.0f, 0.0f) != 0) return -1;
        if (wubu_cuda_dev_gemm(tr->d_df2, w_up, tr->d_dxn2,
                               rows, D, F, false, false, F, D, D, 1.0f, 1.0f) != 0) return -1;
        }

        /* rmsnorm2 backward accumulates into dx (residual path) */
        if (tr->hyp_rmsnorm) {
            wubu_t_hyp_rmsnorm_bwd_kernel<<<(unsigned int)rows, 128u>>>(
                x1, ln2, rrms2, tr->d_dxn2, tr->d_dx,
                tr->d_grad + base + tr->lo_ln2, D, 1e-5f,
                (float)tr->curve[l], (float)tr->hyp_qmax,
                tr->d_grad + base + tr->lo_alpha_c,
                wubu_t_dcurv_dalpha_host((double)tr->alpha_host[l], tr->c_min_base,
                                         tr->c_min_ratio, (unsigned int)l));
        } else {
            wubu_t_rmsnorm_bwd_kernel<<<(unsigned int)rows, 128u>>>(
                x1, ln2, rrms2, tr->d_dxn2, tr->d_dx,
                tr->d_grad + base + tr->lo_ln2, D);
        }
        if (cuda_launch_checked() != 0) return -1;

        if (layer_ssm) {
            if (cudaMemcpyAsync(tr->d_ssm_dy, tr->d_dx, RD * sizeof(float),
                                cudaMemcpyDeviceToDevice) != cudaSuccess) return -1;
        }

        if (tr->attn_on && !layer_ssm) {
            const size_t W = tr->attn_W;
            WuBuAttnLayerDev ap;
            wubu_attn_layer_ptrs(tr, s, &ap);
            const float *ln_a = tr->d_params + base + tr->lo_ln_attn;
            const float *w_q = tr->d_params + base + tr->lo_w_q;
            const float *w_k = tr->d_params + base + tr->lo_w_k;
            const float *w_v = tr->d_params + base + tr->lo_w_v;
            const float *w_o = tr->d_params + base + tr->lo_w_o;
            const float *log_beta = tr->d_params + base + tr->lo_log_beta_attn;
            float alpha_f = 0.0f;
            cudaMemcpy(&alpha_f,
                       tr->d_params + base + tr->lo_alpha_c_attn,
                       sizeof(float), cudaMemcpyDeviceToHost);
            tr->d2h_bytes += sizeof(float);
            double ac = wubu_host_softplus_clamp_curv(tr->attn_c_min, tr->attn_c_max,
                                                      (double)alpha_f);
            if (wubu_cuda_dev_gemm(tr->d_dx, w_o, ap.dy, rows, D, D, false, false,
                                   D, D, D, 1.0f, 0.0f) != 0) return -1;
            if (wubu_cuda_dev_gemm(tr->d_dx, ap.y,
                                   tr->d_grad + base + tr->lo_w_o,
                                   D, D, rows, true, false, D, D, D,
                                   1.0f, 1.0f) != 0) return -1;
            const int layer_lin =
                ((tr->linear_attn_mask >> l) & 1u) != 0u ? 1 : 0;
            if (layer_lin) {
                if (DH > 64u) return -1;
                const unsigned int lblock = 64u;
                const size_t lsm =
                    (size_t)(2u * DH * DH + 5u * DH + lblock) * sizeof(float);
                wubu_t_linattn_bwd_kernel<<<BH, lblock, lsm>>>(
                    ap.Uq, ap.Uk, ap.Uv, ap.y, ap.probs, ap.dy,
                    ap.dq, ap.dk, ap.dv,
                    (int)T, (int)H, (int)DH, (int)B);
                if (cuda_launch_checked() != 0) return -1;
                if (cudaMemcpyAsync(ap.dUqF, ap.dq, RD * sizeof(float),
                                    cudaMemcpyDeviceToDevice) != cudaSuccess) return -1;
                if (cudaMemcpyAsync(ap.dUkF, ap.dk, RD * sizeof(float),
                                    cudaMemcpyDeviceToDevice) != cudaSuccess) return -1;
                if (cudaMemcpyAsync(ap.dUvF, ap.dv, RD * sizeof(float),
                                    cudaMemcpyDeviceToDevice) != cudaSuccess) return -1;
            } else {
            if (cudaMemset(ap.dq, 0, RD * sizeof(float)) != cudaSuccess) return -1;
            if (cudaMemset(ap.dk, 0, RD * sizeof(float)) != cudaSuccess) return -1;
            if (cudaMemset(ap.dv, 0, RD * sizeof(float)) != cudaSuccess) return -1;
            if (tr->attn_use_nest) {
                if (cudaMemset(ap.dkN, 0, RD * sizeof(float)) != cudaSuccess)
                    return -1;
                if (cudaMemset(ap.dvN, 0, RD * sizeof(float)) != cudaSuccess)
                    return -1;
            }
            if (cudaMemset(ap.dbeta, 0, H * sizeof(double)) != cudaSuccess) return -1;
            if (cudaMemset(ap.dch, 0, H * sizeof(double)) != cudaSuccess) return -1;
            unsigned int rblk = (unsigned int)((T + 31u) / 32u * 32u);
            if (rblk > 256u) rblk = 256u;
            const size_t rsm = 2u * T * DH * sizeof(float);
            const int use_smem = (rsm > 0u && rsm <= 32768u) ? 1 : 0;
            const float ent_scale_f =
                (tr->attn_entropy_floor > 0.0 && tr->attn_entropy_weight > 0.0)
                    ? (float)(tr->attn_entropy_weight /
                              ((double)rows * (double)H))
                    : 0.0f;
            wubu_t_attn_row_bwd_kernel<<<BH, rblk, use_smem ? rsm : 0u>>>(
                ap.q, ap.k, ap.v, ap.knest, ap.vnest, ap.probs, ap.y, ap.dy,
                log_beta, ap.dq, ap.dk, ap.dv, ap.dkN, ap.dvN, ap.dbeta, ap.dch,
                T, W, tr->attn_max_slots, H, DH, tr->attn_use_nest, (float)ac,
                1e-9f, 1e-12f, 20.0f, B, use_smem, tr->attn_agg,
                (float)tr->attn_entropy_floor, ent_scale_f);
            if (cuda_launch_checked() != 0) return -1;
            if (tr->attn_use_nest) {
                wubu_t_attn_nest_bwd_kernel<<<BH, 64u>>>(
                    ap.k, ap.v, ap.knest, ap.vnest, ap.dk, ap.dv,
                    ap.dkN, ap.dvN, T, W, H, DH, tr->attn_use_nest, (float)ac,
                    (float)tr->attn_rho, 1e-12f, ap.dch, B);
                if (cuda_launch_checked() != 0) return -1;
            }
            wubu_t_attn_lift_bwd_kernel<<<BH, rblk>>>(
                ap.Uq, ap.Uk, ap.Uv, ap.dq, ap.dk, ap.dv,
                ap.dUqF, ap.dUkF, ap.dUvF,
                T, H, DH, (float)ac, (float)tr->attn_tau, ap.dch, B);
            if (cuda_launch_checked() != 0) return -1;
            }
            if (wubu_cuda_dev_gemm(ap.dUqF, ap.xn_a,
                                   tr->d_grad + base + tr->lo_w_q,
                                   D, D, rows, true, false, D, D, D,
                                   1.0f, 1.0f) != 0) return -1;
            if (wubu_cuda_dev_gemm(ap.dUkF, ap.xn_a,
                                   tr->d_grad + base + tr->lo_w_k,
                                   D, D, rows, true, false, D, D, D,
                                   1.0f, 1.0f) != 0) return -1;
            if (wubu_cuda_dev_gemm(ap.dUvF, ap.xn_a,
                                   tr->d_grad + base + tr->lo_w_v,
                                   D, D, rows, true, false, D, D, D,
                                   1.0f, 1.0f) != 0) return -1;
            if (wubu_cuda_dev_gemm(ap.dUqF, w_q, ap.dxn, rows, D, D, false, false,
                                   D, D, D, 1.0f, 0.0f) != 0) return -1;
            if (tr->complex_on) {
                if (wubu_cuda_complex_block_backward(ap.xn_a,
                        tr->d_params + base + tr->lo_complex_q,
                        ap.dUqF, ap.dxn,
                        tr->d_grad + base + tr->lo_complex_q,
                        rows, D, 1, 1) != 0) return -1;
            }
            if (wubu_cuda_dev_gemm(ap.dUkF, w_k, ap.dxn, rows, D, D, false, false,
                                   D, D, D, 1.0f, 1.0f) != 0) return -1;
            if (wubu_cuda_dev_gemm(ap.dUvF, w_v, ap.dxn, rows, D, D, false, false,
                                   D, D, D, 1.0f, 1.0f) != 0) return -1;
            if (tr->hyp_rmsnorm) {
                wubu_t_hyp_rmsnorm_bwd_kernel<<<(unsigned int)rows, 128u>>>(
                    ap.attn_x, ln_a, ap.rrms_a, ap.dxn, tr->d_dx,
                    tr->d_grad + base + tr->lo_ln_attn, D, 1e-5f,
                    (float)tr->curve[l], (float)tr->hyp_qmax,
                    tr->d_grad + base + tr->lo_alpha_c,
                wubu_t_dcurv_dalpha_host((double)tr->alpha_host[l], tr->c_min_base,
                                         tr->c_min_ratio, (unsigned int)l));
            } else {
                wubu_t_rmsnorm_bwd_kernel<<<(unsigned int)rows, 128u>>>(
                    ap.attn_x, ln_a, ap.rrms_a, ap.dxn, tr->d_dx,
                    tr->d_grad + base + tr->lo_ln_attn, D);
            }
            if (cuda_launch_checked() != 0) return -1;
            if (!layer_lin) {
            wubu_t_attn_beta_grad_kernel<<<WUBU_CUDA_GRID(H, 128u), 128u>>>(
                ap.dbeta, log_beta, tr->d_grad + base + tr->lo_log_beta_attn,
                H, 20.0);
            if (cuda_launch_checked() != 0) return -1;
            wubu_t_attn_alpha_grad_kernel<<<1u, 1u>>>(
                ap.dch, H, tr->d_grad + base + tr->lo_alpha_c_attn,
                tr->attn_c_min, tr->attn_c_max, alpha_f);
            if (cuda_launch_checked() != 0) return -1;
            }
        }

        /* w_out backward: dw_out = dx^T @ y ; dyt = dx @ w_out */
        if (tr->fmatrix_on && (uint32_t)l == tr->fmatrix_block) {
            const size_t fm_tot = rows * ((D + 1u) / 2u);
            float fm_gate = 0.0f;
            if (cudaMemcpy(&fm_gate, tr->d_params + base + tr->lo_fmatrix_gate,
                           sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
                return -1;
            tr->d2h_bytes += sizeof(float);
            wubu_t_fmatrix_mix_bwd_kernel<<<WUBU_CUDA_GRID(fm_tot, 256u), 256u>>>(
                y, tr->d_dx, tr->d_dy,
                tr->d_grad + base + tr->lo_fmatrix_gate,
                fm_gate, rows, D, (int)tr->fmatrix_power);
            if (cuda_launch_checked() != 0) return -1;
        } else {
            if (wubu_cuda_dev_gemm(tr->d_dx, y, tr->d_grad + base + tr->lo_w_out,
                                   D, D, rows, true, false, D, D, D, 1.0f, 0.0f) != 0) return -1;
            if (wubu_cuda_mp2s_observe(tr, l, WUBU_MP2S_W_OUT, tr->d_dx, rows, D, 1) != 0) return -1;
            if (wubu_cuda_dev_gemm(tr->d_dx, w_out, tr->d_dy,
                                   rows, D, D, false, false, D, D, D, 1.0f, 0.0f) != 0) return -1;
        }
        if (tr->einstein_on && tr->d_ein_dy) {
            cudaMemcpyAsync(tr->d_ein_dy, tr->d_dy, RD * sizeof(float), cudaMemcpyDeviceToDevice);
        }

        cudaMemsetAsync(tr->d_ch, 0, H * sizeof(double));
        wubu_t_readout_bwd_kernel<<<WUBU_CUDA_GRID(rows * H, 128u), 128u>>>(
            h, tr->d_dy, tr->d_dy, tr->d_ch, rows, H, DH, tr->curve[l],
            tr->product_head_split, (double)tr->product_euc_curv, w_conf);
        if (cuda_launch_checked() != 0) return -1;
        if (tr->einstein_on && tr->d_ein_dy) {
            if (wubu_cuda_einstein_backward_host(tr, h, tr->d_ein_dy, tr->d_dy,
                                                 rows, tr->curve[l]) != 0) return -1;
        }

        wubu_t_ball_bwd_kernel<<<BH, 32u>>>(
            a, u, h, tr->d_dy, tr->d_dt2, tr->d_dt3,
            tr->d_grad + base + tr->lo_b_decay, tr->d_ch,
            T, H, DH, (float)tr->curve[l], tr->product_head_split,
            tr->product_euc_curv, (float)tr->tangent_beta, B,
            (tr->nest_descriptor && l > 0u && tr->d_desc_sig)
                ? (tr->d_desc_sig + (l - 1u)) : NULL,
            (tr->nest_descriptor && l > 0u && tr->d_desc_dsig)
                ? (tr->d_desc_dsig + (l - 1u)) : NULL);
        if (cuda_launch_checked() != 0) return -1;

        wubu_t_alpha_grad_kernel<<<1, 1u>>>(
            tr->d_ch,
            wubu_t_dcurv_dalpha_host((double)tr->alpha_host[l], tr->c_min_base,
                                     tr->c_min_ratio, (unsigned int)l),
            tr->d_grad + base + tr->lo_alpha_c, H);
        if (cuda_launch_checked() != 0) return -1;

        if (tr->loxorel_on) {
            if (wubu_cuda_loxorel_backward_host(tr, tr->d_dt2, s, T, B) != 0) return -1;
        } else {
            if (tr->hyp_rope) {
                size_t n = rows * H;
                if (n > 0u)
                    wubu_t_hyp_rope_bwd_kernel<<<WUBU_CUDA_GRID(n, 32u), 32u>>>(
                        tr->d_u + s * RD, tr->d_dt2, rows, H, DH, tr->rope_base,
                        tr->ctx_scale, tr->rope_yarn_scale, tr->rope_yarn_orig_ctx,
                        tr->rope_fallback_ctx, tr->rope_max_ctx, T,
                        (float)tr->curve[l], (float)tr->hyp_qmax,
                        tr->d_grad + base + tr->lo_alpha_c,
                        wubu_t_dcurv_dalpha_host((double)tr->alpha_host[l], tr->c_min_base,
                                                 tr->c_min_ratio, (unsigned int)l));
            } else {
                unsigned int half = (unsigned int)(DH / 2u);
                size_t n = rows * H * (size_t)half;
                if (n > 0u)
                    wubu_t_rope_kernel<<<WUBU_CUDA_GRID(n, 256u), 256u>>>(
                        tr->d_dt2, rows, H, DH, tr->rope_base, tr->ctx_scale, 1, T);
            }
            if (cuda_launch_checked() != 0) return -1;
        }

        if (wubu_cuda_dev_gemm(tr->d_dt2, xc, tr->d_grad + base + tr->lo_w_in,
                               D, D, rows, true, false, D, D, D, 1.0f, 0.0f) != 0) return -1;
        if (wubu_cuda_mp2s_observe(tr, l, WUBU_MP2S_W_IN, tr->d_dt2, rows, D, 1) != 0) return -1;
        if (wubu_cuda_mp2s_observe(tr, l, WUBU_MP2S_W_DECAY, tr->d_dt3, rows, D, 1) != 0) return -1;
        if (wubu_cuda_dev_gemm(tr->d_dt3, xc, tr->d_grad + base + tr->lo_w_decay,
                               D, D, rows, true, false, D, D, D, 1.0f, 0.0f) != 0) return -1;

        if (wubu_cuda_dev_gemm(tr->d_dt2, w_in, tr->d_dxc,
                               rows, D, D, false, false, D, D, D, 1.0f, 0.0f) != 0) return -1;
        if (wubu_cuda_dev_gemm(tr->d_dt3, w_decay, tr->d_dxc,
                               rows, D, D, false, false, D, D, D, 1.0f, 1.0f) != 0) return -1;

        if (tr->delta_on) {
            const size_t R = tr->delta_R, DR = tr->delta_DR;
            WuBuDeltaLayerDev dp;
            wubu_delta_layer_ptrs(tr, s, &dp);
            if (wubu_cuda_dev_gemm(tr->d_dx,
                                   tr->d_params + base + tr->lo_delta_wo,
                                   dp.dout, rows, DR, D, false, false, D, DR, DR,
                                   1.0f, 0.0f) != 0) return -1;
            if (cudaMemset(dp.dba, 0, H * sizeof(double)) != cudaSuccess) return -1;
            if (cudaMemset(dp.dbb, 0, H * sizeof(double)) != cudaSuccess) return -1;
            wubu_t_delta_bwd_kernel<<<BH, 32u, R * R * sizeof(float)>>>(
                dp.kraw, dp.qraw, dp.vv, dp.alpha, dp.beta, dp.state, dp.dout,
                dp.dkraw, dp.dqraw, dp.dvv, dp.dza, dp.dzb, dp.dba, dp.dbb,
                T, H, R, B);
            if (cuda_launch_checked() != 0) return -1;
            wubu_t_delta_bias_grad_kernel<<<WUBU_CUDA_GRID(H, 128u), 128u>>>(
                dp.dba, dp.dbb,
                tr->d_grad + base + tr->lo_delta_ba,
                tr->d_grad + base + tr->lo_delta_bb, H);
            if (cuda_launch_checked() != 0) return -1;
            if (wubu_cuda_dev_gemm(tr->d_dx, dp.o_all,
                                   tr->d_grad + base + tr->lo_delta_wo,
                                   D, DR, rows, true, false, D, DR, DR,
                                   1.0f, 1.0f) != 0) return -1;
            if (wubu_cuda_dev_gemm(dp.dkraw, xc,
                                   tr->d_grad + base + tr->lo_delta_wk,
                                   DR, D, rows, true, false, DR, D, D,
                                   1.0f, 1.0f) != 0) return -1;
            if (wubu_cuda_dev_gemm(dp.dqraw, xc,
                                   tr->d_grad + base + tr->lo_delta_wq,
                                   DR, D, rows, true, false, DR, D, D,
                                   1.0f, 1.0f) != 0) return -1;
            if (wubu_cuda_dev_gemm(dp.dvv, xc,
                                   tr->d_grad + base + tr->lo_delta_wv,
                                   DR, D, rows, true, false, DR, D, D,
                                   1.0f, 1.0f) != 0) return -1;
            if (wubu_cuda_dev_gemm(dp.dza, xc,
                                   tr->d_grad + base + tr->lo_delta_wa,
                                   H, D, rows, true, false, H, D, D,
                                   1.0f, 1.0f) != 0) return -1;
            if (wubu_cuda_dev_gemm(dp.dzb, xc,
                                   tr->d_grad + base + tr->lo_delta_wb,
                                   H, D, rows, true, false, H, D, D,
                                   1.0f, 1.0f) != 0) return -1;
            if (wubu_cuda_dev_gemm(dp.dkraw,
                                   tr->d_params + base + tr->lo_delta_wk,
                                   tr->d_dxc, rows, D, DR, false, false, DR, D, D,
                                   1.0f, 1.0f) != 0) return -1;
            if (wubu_cuda_dev_gemm(dp.dqraw,
                                   tr->d_params + base + tr->lo_delta_wq,
                                   tr->d_dxc, rows, D, DR, false, false, DR, D, D,
                                   1.0f, 1.0f) != 0) return -1;
            if (wubu_cuda_dev_gemm(dp.dvv,
                                   tr->d_params + base + tr->lo_delta_wv,
                                   tr->d_dxc, rows, D, DR, false, false, DR, D, D,
                                   1.0f, 1.0f) != 0) return -1;
            if (wubu_cuda_dev_gemm(dp.dza,
                                   tr->d_params + base + tr->lo_delta_wa,
                                   tr->d_dxc, rows, D, H, false, false, H, D, D,
                                   1.0f, 1.0f) != 0) return -1;
            if (wubu_cuda_dev_gemm(dp.dzb,
                                   tr->d_params + base + tr->lo_delta_wb,
                                   tr->d_dxc, rows, D, H, false, false, H, D, D,
                                   1.0f, 1.0f) != 0) return -1;
        }

        if (layer_ssm) {
            if (wubu_cuda_ssm_layer_backward(tr, l, s, T, B) != 0) return -1;
        }

        cudaMemsetAsync(tr->d_dxn1, 0, RD * sizeof(float));
        wubu_t_conv1d_silu_bwd_kernel<<<WUBU_CUDA_GRID(RD, 256u), 256u>>>(
            xn1, conv_w, cz, tr->d_dxc, tr->d_dxn1,
            tr->d_grad + base + tr->lo_conv_w, tr->d_grad + base + tr->lo_conv_b,
            rows, T, D);
        if (cuda_launch_checked() != 0) return -1;
        if (tr->curv_router_on) {
            wubu_t_vec_add_kernel<<<WUBU_CUDA_GRID(RD, 256u), 256u>>>(
                tr->d_dxn1, tr->d_xr_dr, RD);
            if (cuda_launch_checked() != 0) return -1;
        }

        if (tr->hyp_rmsnorm) {
            wubu_t_hyp_rmsnorm_bwd_kernel<<<(unsigned int)rows, 128u>>>(
                x_in, ln1, rrms1, tr->d_dxn1, tr->d_dx,
                tr->d_grad + base + tr->lo_ln1, D, 1e-5f,
                (float)tr->curve[l], (float)tr->hyp_qmax,
                tr->d_grad + base + tr->lo_alpha_c,
                wubu_t_dcurv_dalpha_host((double)tr->alpha_host[l], tr->c_min_base,
                                         tr->c_min_ratio, (unsigned int)l));
        } else {
            wubu_t_rmsnorm_bwd_kernel<<<(unsigned int)rows, 128u>>>(
                x_in, ln1, rrms1, tr->d_dxn1, tr->d_dx,
                tr->d_grad + base + tr->lo_ln1, D);
        }
        if (cuda_launch_checked() != 0) return -1;

        if (!tr->huginn_on && s == tr->prelude_slot && tr->d_dx_pre) {
            wubu_t_vec_add_kernel<<<WUBU_CUDA_GRID(RD, 256u), 256u>>>(
                tr->d_dx, tr->d_dx_pre, RD);
            if (cuda_launch_checked() != 0) return -1;
        }
        if (wubu_cuda_slot_inject_backward(tr, s, T, B) != 0) return -1;
        if (tr->huginn_on && s > 0u && tr->slot_detached[s - 1u] && tr->d_dx_pre) {
            if (cudaMemcpyAsync(tr->d_dx, tr->d_dx_pre, RD * sizeof(float),
                                cudaMemcpyDeviceToDevice) != cudaSuccess) return -1;
        } else if (tr->huginn_on && s == 0u && tr->d_dx_pre) {
            int any_det = 0;
            for (size_t q = 0; q < tr->n_slots; q++) if (tr->slot_detached[q]) any_det = 1;
            if (!any_det) {
                wubu_t_vec_add_kernel<<<WUBU_CUDA_GRID(RD, 256u), 256u>>>(
                    tr->d_dx, tr->d_dx_pre, RD);
                if (cuda_launch_checked() != 0) return -1;
            }
        }


        if (tr->nest_boundary && tr->lo_nest_boundary != SIZE_MAX && s > 0u) {
            const float *pre = tr->d_bn_pre + (s - 1u) * RD;
            const size_t prev_base = tr->off_layers +
                (size_t)tr->slot_phys[s - 1u] * tr->layer_stride;
            const float *braw = tr->d_params + prev_base + tr->lo_nest_boundary;
            const float *nraw = (tr->nest_transition && tr->lo_nest_rot != SIZE_MAX)
                                    ? (tr->d_params + prev_base + tr->lo_nest_rot) : NULL;
            float *grot = (nraw != NULL)
                              ? (tr->d_grad + prev_base + tr->lo_nest_rot) : NULL;
            size_t shbytes = (16u * (D + 1u)) * sizeof(double);
            if (shbytes > 48u * 1024u) {
                cudaFuncSetAttribute(wubu_t_nest_boundary_bwd_kernel,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     (int)(shbytes + 1024u));
            }
            wubu_t_nest_boundary_bwd_kernel<<<(unsigned int)rows, 1u, shbytes>>>(
                pre, tr->d_dx, tr->d_dx, braw, nraw,
                (tr->nest_transition == 2) ? 1 : 0,
                tr->d_grad + prev_base + tr->lo_nest_boundary, grot,
                tr->curve[tr->slot_phys[s - 1u]], tr->curve[l],
                (tr->layer_transport != 0) ? 1 : 0,
                tr->nest_boundary_k, tr->nest_boundary_ktot, rows, D);
            if (cuda_launch_checked() != 0) return -1;
        }

        if (tr->nest_transition && tr->lo_nest_rot != SIZE_MAX && s > 0u) {
            const float *pre = tr->d_nest_pre + (s - 1u) * RD;
            const size_t prev_base = tr->off_layers + (size_t)tr->slot_phys[s - 1u] * tr->layer_stride;
            size_t shbytes = (3u * D + 128u) * sizeof(double);
            wubu_t_nest_bwd_kernel<<<(unsigned int)rows, 128u, shbytes>>>(
                pre, tr->d_dx, tr->d_params + prev_base + tr->lo_nest_rot,
                tr->d_grad + prev_base + tr->lo_nest_rot, rows, D,
                (tr->nest_transition == 2) ? 1 : 0);
            if (cuda_launch_checked() != 0) return -1;
        }
        if (tr->layer_transport && s > 0u) {
            const float *pre = tr->d_tr_pre + (s - 1u) * RD;
            if (cudaMemsetAsync(tr->d_scalar + 5, 0, 2u * sizeof(double)) != cudaSuccess)
                return -1;
            wubu_t_transport_bwd_kernel<<<(unsigned int)rows, 128u>>>(
                pre, tr->d_dx, rows, D, tr->curve[tr->slot_phys[s - 1u]], tr->curve[l],
                ball_limit, tr->d_scalar + 5, tr->d_scalar + 6);
            if (cuda_launch_checked() != 0) return -1;
            const size_t prev_base = tr->off_layers + (size_t)tr->slot_phys[s - 1u] * tr->layer_stride;
            wubu_t_transport_alpha_grad_kernel<<<1u, 1u>>>(
                tr->d_scalar + 5, tr->d_scalar + 6,
                wubu_t_dcurv_dalpha_host((double)tr->alpha_host[l - 1u], tr->c_min_base,
                                         tr->c_min_ratio, (unsigned int)(l - 1u)),
                wubu_t_dcurv_dalpha_host((double)tr->alpha_host[l], tr->c_min_base,
                                         tr->c_min_ratio, (unsigned int)l),
                tr->d_grad + prev_base + tr->lo_alpha_c,
                tr->d_grad + base + tr->lo_alpha_c);
            if (cuda_launch_checked() != 0) return -1;
        }
        if (tr->tangent_flow && tr->lo_tangent_flow != SIZE_MAX && s > 0u) {
            const float *pre = tr->d_tf_pre + (s - 1u) * RD;
            const size_t prev_base = tr->off_layers + (size_t)tr->slot_phys[s - 1u] * tr->layer_stride;
            size_t shbytes = 2u * tr->tf_rank * sizeof(float);
            wubu_t_tangent_flow_bwd_kernel<<<(unsigned int)rows, 128u, shbytes>>>(
                pre, tr->d_dx, tr->d_params + prev_base + tr->lo_tangent_flow,
                tr->d_grad + prev_base + tr->lo_tangent_flow, rows, D,
                tr->tf_rank, tr->tf_gain, tr->tf_identity);
            if (cuda_launch_checked() != 0) return -1;
        }
    }

    if (tr->nest_descriptor && tr->lo_nest_desc != SIZE_MAX && tr->d_desc_dsig) {
        wubu_t_nest_desc_sig_grad_kernel<<<1u, 128u>>>(
            tr->d_desc_dsig, tr->d_params, tr->d_grad,
            tr->off_layers, tr->layer_stride, tr->lo_nest_desc,
            (int)D, (int)L, tr->nest_desc_ctl);
        if (cuda_launch_checked() != 0) return -1;
    }

    /* embedding gradient: grad_emb[tok[t]] += dx[t] */
    {
        const float *embed_dx = tr->d_dx;
        if (tr->hop_on && T > 1u) {
            size_t reach = (size_t)tr->hop_hops * (size_t)tr->hop_window;
            if (reach >= T) reach = T - 1u;
            size_t n = reach + 1u;
            size_t hsm = (2u * n + 2u * D + 32u) * sizeof(double);
            if (cudaMemset(tr->d_tok_hop_dx, 0, RD * sizeof(float)) != cudaSuccess)
                return -1;
            wubu_t_multihop_bwd_kernel<<<(unsigned int)rows, 128u, hsm>>>(
                tr->d_tok_hop_in, tr->d_dx, tr->d_tok_hop_dx, rows, T, D,
                tr->hop_hops, tr->hop_window, tr->hop_tau, tr->hop_geo,
                tr->hop_limit);
            if (cuda_launch_checked() != 0) return -1;
            embed_dx = tr->d_tok_hop_dx;
        }
        wubu_t_embed_bwd_kernel<<<WUBU_CUDA_GRID(RD, 256u), 256u>>>(
            tr->d_tok, embed_dx, tr->d_grad + tr->off_emb, rows, D, T,
            tok_stride);
        if (cuda_launch_checked() != 0) return -1;
        if (tr->radial_mode == 1 || tr->radial_mode == 2) {
            const float *rt_pos = (tr->radial_mode == 2 && tr->off_radial_pos != SIZE_MAX)
                                      ? (tr->d_params + tr->off_radial_pos) : NULL;
            size_t rtot = D * tr->radial_levels;
            wubu_t_radial_proj_bwd_kernel<<<WUBU_CUDA_GRID(rtot, 256u), 256u>>>(
                tr->d_params + tr->off_radial_proj, rt_pos, embed_dx,
                tr->d_grad + tr->off_radial_proj, rows, T, D,
                tr->radial_levels, tr->radial_ctx, tr->radial_mode);
            if (cuda_launch_checked() != 0) return -1;
            if (tr->radial_mode == 2 && tr->off_radial_pos != SIZE_MAX) {
                size_t ptot = rows * tr->radial_levels;
                wubu_t_radial_pos_bwd_kernel<<<WUBU_CUDA_GRID(ptot, 256u), 256u>>>(
                    tr->d_params + tr->off_radial_proj, embed_dx,
                    tr->d_grad + tr->off_radial_pos, rows, T, D,
                    tr->radial_levels, tr->radial_ctx);
                if (cuda_launch_checked() != 0) return -1;
            }
        }
    }

    /* EuclidParam: chain dp -> dz through J(z)^T for the mapped rows. */
    if (tr->ep_embed) {
        wubu_t_ep_vjp_rows_kernel<<<(unsigned int)V, 128u>>>(
            tr->d_params + tr->off_emb, tr->d_grad + tr->off_emb, V, D, tr->ep_curv);
        if (cuda_launch_checked() != 0) return -1;
    }
    if (tr->ep_readout && tr->off_lm_w != SIZE_MAX &&
        !(tr->off_lm_w == tr->off_emb && tr->ep_embed)) {
        wubu_t_ep_vjp_rows_kernel<<<(unsigned int)V, 128u>>>(
            tr->d_params + tr->off_lm_w, tr->d_grad + tr->off_lm_w, V, D, tr->ep_curv);
        if (cuda_launch_checked() != 0) return -1;
    }
    return 0;
}

/* ========================================================================== */
/* Public C-ABI trainer entry points                                          */
/* ========================================================================== */

extern "C" int wubu_cuda_trainer_config_supported(const WuBuConfig *cfg,
                                                  const char **reason)
{
    const char *why = NULL;
    if (!cfg) {
        why = "null config";
    } else if (cfg->euclidean_mode != 0u) {
        why = "euclidean_mode unsupported by CUDA trainer";
    } else if (cfg->attn_window != 0u &&
               (cfg->attn_qk_norm != 0u || cfg->attn_diff != 0u ||
                cfg->attn_mix_gate != 0u || cfg->attn_kv_groups != 0u ||
                cfg->mla_rank != 0u || cfg->attn_score_softcap != 0.0f ||
                cfg->attn_hyp_evict != 0u || cfg->attn_window > 64u)) {
        why = "unsupported ball-attention option for CUDA trainer";
    } else if (cfg->delta_mem != 0u &&
               (cfg->delta_decoupled_gates != 0u || cfg->delta_state_clip > 0.0f ||
                cfg->delta_surprise_gate > 0.0f || cfg->delta_slow_mix > 0.0f ||
                cfg->delta_integral_mix > 0.0f || cfg->delta_decay_write_scale != 0u ||
                cfg->delta_rank > 64u)) {
        why = "unsupported delta-memory option for CUDA trainer";
    } else if (cfg->ssm_mask != 0u &&
               (cfg->d_model > 256u ||
                cfg->nested_balls > 8u)) {
        why = "hybrid ball-SSM mask unsupported for this geometry by CUDA trainer";
    } else if (cfg->patch_size > 1u || cfg->patch_mode != 0u) {
        why = "byte-patch path unsupported by CUDA trainer";
    } else if (cfg->mtp_steps > 1u) {
        why = "MTP heads unsupported by CUDA trainer";
    } else if (cfg->per_head_curv != 0u || cfg->adaptive_tangent_beta != 0u) {
        why = "per-head / adaptive curvature unsupported by CUDA trainer";
    } else if (cfg->gyro_norm_clip > 0.0f && cfg->gyro_norm_clip < 0.999f) {
        why = "gyro_norm_clip unsupported by CUDA trainer";
    } else if (cfg->emb_unit_norm != 0u || cfg->emb_rms_scale != 0u ||
               cfg->emb_dropout != 0.0f) {
        why = "embedding normalisation/dropout unsupported by CUDA trainer";
    } else if (cfg->bigram_emb != 0u || cfg->ngram_buckets != 0u) {
        why = "bigram/ngram embeddings unsupported by CUDA trainer";
    } else if (cfg->conf_readout_exp != 0.0f || cfg->curv_delta_res != 0u) {
        why = "readout exponent / delta curvature unsupported by CUDA trainer";
    } else if (cfg->tie_embeddings != 0u || cfg->lm_rank != 0u) {
        why = "tied or factorised LM head unsupported by CUDA trainer";
    } else if (cfg->riem_embed_adam != 0u && cfg->d_model > WUBU_RIEM_ROW_MAX_D) {
        why = "riem_embed_adam row width exceeds CUDA trainer limit";
    } else if (cfg->ball_optimizer == (uint32_t)WUBU_BALL_OPT_RSGD &&
               cfg->d_model > WUBU_RIEM_ROW_MAX_D) {
        why = "ball_optimizer rsgd row width exceeds CUDA trainer limit";
    } else if (cfg->riem_adam_matrices != 0u &&
               (cfg->d_model > WUBU_RIEM_ROW_MAX_D ||
                cfg->d_ff > WUBU_RIEM_ROW_MAX_D)) {
        why = "riem_adam_matrices row width exceeds CUDA trainer limit";
    } else if (cfg->head_gate != 0u || cfg->value_res != 0u ||
               cfg->res_scale != 0u) {
        why = "head gate / value residual / layer scale unsupported by CUDA trainer";
    } else if (cfg->ffn_act > 3u) {
        why = "unknown FFN activation kind for CUDA trainer";
    } else if (cfg->share_every2 != 0u || cfg->loop_attn_res != 0u ||
               cfg->loop_emb_inject != 0.0f || cfg->loop_exp_inject != 0u) {
        why = "loop sharing/injection unsupported by CUDA trainer";
    } else if (cfg->doc_reset_byte != 0u) {
        why = "document reset unsupported by CUDA trainer";
    } else if (cfg->curv_moe_experts != 0u) {
        if (cfg->curv_moe_experts < 2u ||
            cfg->curv_moe_experts > (uint32_t)WUBU_CURV_MOE_MAX_E ||
            cfg->curv_moe_topk > (uint32_t)WUBU_CURV_MOE_MAX_K ||
            (cfg->curv_moe_topk != 0u &&
             cfg->curv_moe_topk > cfg->curv_moe_experts) ||
            (cfg->d_ff % cfg->curv_moe_experts) != 0u) {
            why = "invalid curv-moe configuration for CUDA trainer";
        }
    } else if (cfg->shell_topk != 0u || cfg->ternary_proj != 0u) {
        why = "shell top-k / ternary projection unsupported by CUDA trainer";
    } else if (cfg->curv_router > 2u) {
        why = "curvature router top-k must be 1 or 2 for CUDA trainer";
    } else if (cfg->attn_diff != 0u || cfg->attn_mix_gate != 0u ||
               cfg->attn_kv_groups != 0u || cfg->mla_rank != 0u) {
        why = "attention-family options unsupported by CUDA trainer";
    } else if (cfg->opt_type != (uint32_t)WUBU_OPT_ADAMW &&
               cfg->opt_type != (uint32_t)WUBU_OPT_MUON &&
               cfg->opt_type != (uint32_t)WUBU_OPT_MP2S) {
        why = "unsupported optimizer for CUDA trainer (AdamW/Muon only)";
    } else if (!(cfg->rope_base > 0.0f)) {
        why = "RoPE base must be > 0";
    } else if ((cfg->rope_yarn_scale > 1.0f || cfg->rope_yarn_orig_ctx != 0u ||
                cfg->max_ctx != 0u) && cfg->hyp_rope == 0u) {
        /* The Euclidean CUDA rope kernel has no YaRN path; the curvature-aware
         * hyp-rope kernels share the CPU effective-frequency helper. */
        why = "YaRN / extended context RoPE unsupported by CUDA trainer";
    } else if (cfg->n_layers == 0u || cfg->n_layers > WUBU_MODEL_MAX_LAYERS) {
        why = "layer count out of CUDA trainer range";
    } else if (cfg->d_model == 0u || cfg->n_heads == 0u ||
               cfg->d_model % cfg->n_heads != 0u) {
        why = "invalid head geometry";
    } else if ((cfg->d_model / cfg->n_heads) > WUBU_TRAIN_MAX_DH) {
        why = "head dimension exceeds CUDA trainer limit";
    } else if (cfg->vocab_size == 0u || cfg->vocab_size > WUBU_MODEL_MAX_VOCAB) {
        why = "vocab size out of CUDA trainer range";
    } else if (cfg->d_ff == 0u || cfg->ctx_len < 2u) {
        why = "invalid FFN/context size";
    } else if (cfg->ball_infonce_weight > 0.0f &&
               !wubu_ball_infonce_cuda_smem_fits(cfg->d_model,
                                                 cfg->ball_infonce_stride,
                                                 cfg->ctx_len)) {
        why = "ball-infonce shared-memory footprint exceeds CUDA trainer bounds";
    }
    if (reason) *reason = why;
    return why == NULL ? 1 : 0;
}

/* Host allocation ledger. All-on trainers record more than the old 40 slots;
 * writing past the ledger smashed the host stack after a failed launch. */
#define WUBU_CUDA_TRACK_ALLOC(allocs, n_alloc, ptr) \
    do { \
        if ((n_alloc) >= (int)(sizeof(allocs) / sizeof((allocs)[0]))) { \
            fprintf(stderr, "[WuBu CUDA] allocation ledger overflow (%d)\n", (n_alloc)); \
            goto fail; \
        } \
        (allocs)[(n_alloc)++] = (ptr); \
    } while (0)

extern "C" WuBuGpuTrainer *wubu_cuda_trainer_create(WuBuModel *m, int *out_rc)
{
    if (out_rc) *out_rc = -1;
    if (!m || !m->params) {
        if (out_rc) *out_rc = -1;
        return NULL;
    }
    if (!wubu_cuda_trainer_config_supported(&m->cfg, NULL)) {
        if (out_rc) *out_rc = -3;
        return NULL;
    }
    if (m->lo_w_in == SIZE_MAX || m->lo_w_out == SIZE_MAX ||
        m->lo_w_gate == SIZE_MAX || m->lo_w_down == SIZE_MAX ||
        m->lo_alpha_c == SIZE_MAX || m->off_ln_f == SIZE_MAX ||
        (m->off_lm_w == SIZE_MAX && m->cfg.geodesic_decode == 0u) ||
        (m->cfg.geodesic_decode != 0u && m->off_geo_tau == SIZE_MAX)) {
        if (out_rc) *out_rc = -3;
        return NULL;
    }

    WuBuGpuTrainer *tr = (WuBuGpuTrainer *)calloc(1u, sizeof(*tr));
    if (!tr) { if (out_rc) *out_rc = -1; return NULL; }

    tr->T = (size_t)m->cfg.ctx_len;
    tr->D = (size_t)m->cfg.d_model;
    tr->H = (size_t)m->cfg.n_heads;
    tr->DH = tr->D / tr->H;
    tr->F = (size_t)m->cfg.d_ff;
    tr->V = (size_t)m->cfg.vocab_size;
    tr->L = (size_t)m->cfg.n_layers;
    tr->n_params = m->n_params;
    tr->off_emb = m->off_emb;
    tr->off_layers = m->off_layers;
    tr->layer_stride = m->layer_stride;
    tr->off_ln_f = m->off_ln_f;
    tr->off_lm_w = m->off_lm_w;
    tr->off_lm_b = m->off_lm_b;
    tr->radial_mode = (m->off_radial_proj == SIZE_MAX) ? 0 : (int)m->cfg.radial_tower;
    tr->radial_levels = (m->cfg.radial_tower_levels > 0u) ? (size_t)m->cfg.radial_tower_levels : 4u;
    tr->radial_ctx = (size_t)(m->cfg.ctx_len > 0u ? m->cfg.ctx_len : 1u);
    tr->off_radial_proj = m->off_radial_proj;
    tr->off_radial_pos = m->off_radial_pos;
    tr->geo_on = (m->cfg.geodesic_decode != 0u) ? 1 : 0;
    tr->off_geo_tau = m->off_geo_tau;
    tr->geo_curv = (m->cfg.geodesic_curv > 0.0f) ? (double)m->cfg.geodesic_curv : 0.0;
    tr->geo_max_d2 = (m->cfg.geodesic_max_dist2 > 0.0f) ? (double)m->cfg.geodesic_max_dist2 : 1e30;
    tr->geo_tau_min = (m->cfg.geodesic_tau_min > 0.0f) ? (double)m->cfg.geodesic_tau_min : 1e-4;
    tr->geo_tau_max = (m->cfg.geodesic_tau_max > m->cfg.geodesic_tau_min)
                    ? (double)m->cfg.geodesic_tau_max : tr->geo_tau_min * 1e4;
    tr->ball_flow_on = (m->cfg.ball_flow_weight > 0.0f && m->off_flow_w != SIZE_MAX &&
                        tr->D <= (size_t)WUBU_BF_MAXD) ? 1 : 0;
    tr->ball_flow_steps = (int)m->cfg.ball_flow_steps;
    if (tr->ball_flow_steps < 1) tr->ball_flow_steps = 1;
    if (tr->ball_flow_steps > 32) tr->ball_flow_steps = 32;
    tr->off_flow_w = m->off_flow_w;
    tr->off_flow_b = m->off_flow_b;
    tr->off_flow_wt = m->off_flow_wt;
    tr->ball_flow_weight = (double)m->cfg.ball_flow_weight;
    tr->ball_flow_noise = (double)m->cfg.ball_flow_noise;
    tr->ball_vae_on = (m->cfg.ball_vae_weight > 0.0f &&
                       tr->D <= (size_t)WUBU_BF_MAXD) ? 1 : 0;
    tr->ball_vae_weight = (double)m->cfg.ball_vae_weight;
    tr->ball_vae_sigma = (double)m->cfg.ball_vae_sigma;
    tr->lo_ln1 = m->lo_ln1;
    tr->lo_conv_w = m->lo_conv_w;
    tr->lo_conv_b = m->lo_conv_b;
    tr->lo_w_in = m->lo_w_in;
    tr->lo_w_decay = m->lo_w_decay;
    tr->lo_b_decay = m->lo_b_decay;
    tr->lo_w_out = m->lo_w_out;
    tr->lo_alpha_c = m->lo_alpha_c;
    tr->lo_ln2 = m->lo_ln2;
    tr->lo_w_gate = m->lo_w_gate;
    tr->lo_w_up = m->lo_w_up;
    tr->lo_w_down = m->lo_w_down;
    tr->fmatrix_on = (m->cfg.fmatrix_mix != 0u && m->lo_fmatrix_gate != SIZE_MAX) ? 1 : 0;
    tr->fmatrix_block = m->cfg.fmatrix_mix_block;
    tr->fmatrix_power = m->cfg.fmatrix_mix_power;
    tr->lo_fmatrix_gate = m->lo_fmatrix_gate;
    tr->curv_router_on = 0;
    tr->curv_topk = 1;
    tr->curv_max = 0.5f;
    tr->curv_lo = 1e-3f;
    tr->curv_bal = 0.0;
    tr->lo_curv_router = SIZE_MAX;
    tr->d_xr_in = NULL;
    tr->d_xr_dr = NULL;
    tr->d_bal = NULL;
    if (m->cfg.curv_router != 0u) {
        if (tr->D < 8u || tr->F < 8u) {
            free(tr);
            if (out_rc) *out_rc = -3;
            return NULL;
        }
        tr->curv_router_on = 1;
        tr->curv_topk = (m->cfg.curv_router >= 2u) ? 2 : 1;
        tr->curv_max = (m->cfg.curv_router_curv_max > 0.0f)
                     ? m->cfg.curv_router_curv_max : 0.5f;
        tr->curv_lo = (m->cfg.curv_router_curv_lo > 0.0f)
                    ? m->cfg.curv_router_curv_lo : 1e-3f;
        tr->curv_bal = (double)m->cfg.curv_router_bal;
        tr->lo_curv_router = m->lo_curv_router;
    }
    tr->curv_moe_on = 0;
    tr->moe_E = 0;
    tr->moe_k = 0;
    tr->moe_Fe = 0;
    tr->moe_euclid = 0;
    tr->moe_temp = 1.0;
    tr->moe_balance = 0.0;
    tr->lo_moe_proto = SIZE_MAX;
    tr->lo_moe_curv = SIZE_MAX;
    tr->d_moe_cache = NULL;
    tr->d_moe_sel = NULL;
    tr->d_moe_loads = NULL;
    if (m->cfg.curv_moe_experts != 0u) {
        tr->curv_moe_on = 1;
        tr->moe_E = (int)m->cfg.curv_moe_experts;
        tr->moe_k = (int)(m->cfg.curv_moe_topk ? m->cfg.curv_moe_topk : 1u);
        tr->moe_Fe = (int)(tr->F / (size_t)tr->moe_E);
        tr->moe_euclid = (m->cfg.curv_moe_euclid != 0u) ? 1 : 0;
        tr->moe_temp = (m->cfg.curv_moe_temp > 0.0f) ? (double)m->cfg.curv_moe_temp : 1.0;
        tr->moe_balance = (m->cfg.curv_moe_balance > 0.0f)
                        ? (double)m->cfg.curv_moe_balance : 0.0;
        tr->lo_moe_proto = m->lo_moe_proto;
        tr->lo_moe_curv = m->lo_moe_curv;
        if (tr->lo_moe_proto == SIZE_MAX || tr->lo_moe_curv == SIZE_MAX) {
            free(tr);
            if (out_rc) *out_rc = -3;
            return NULL;
        }
    }
    tr->ball_moe_on = 0;
    tr->lo_ball_moe = SIZE_MAX;
    if (m->cfg.ball_moe_experts != 0u && m->lo_ball_moe != SIZE_MAX) {
        tr->ball_moe_on = 1;
        tr->lo_ball_moe = m->lo_ball_moe;
    }
    tr->c_min_base = (m->cfg.c_min_base > 0.0f) ? (double)m->cfg.c_min_base : 0.05;
    tr->c_min_ratio = (m->cfg.c_min_ratio > 0.0f) ? (double)m->cfg.c_min_ratio : 1.6180339887498949;
    tr->ball_infonce_on = 0;
    tr->ball_infonce_weight = 0.0;
    tr->ball_infonce_temp = 0.2;
    tr->ball_infonce_stride = 8u;
    tr->ball_infonce_curv = 0.0;
    if (m->cfg.ball_infonce_weight > 0.0f && m->cfg.ball_infonce_temp > 0.0f &&
        m->cfg.ball_infonce_stride > 0u &&
        tr->T > (size_t)m->cfg.ball_infonce_stride) {
        tr->ball_infonce_on = 1;
        tr->ball_infonce_weight = (double)m->cfg.ball_infonce_weight;
        tr->ball_infonce_temp = (double)m->cfg.ball_infonce_temp;
        tr->ball_infonce_stride = m->cfg.ball_infonce_stride;
        tr->ball_infonce_curv = (m->cfg.geodesic_curv > 0.0f)
                              ? (double)m->cfg.geodesic_curv : 0.0;
    }
    tr->shell_scale = (m->cfg.shell_scale > 0.0f) ? (double)m->cfg.shell_scale : 1.0;
    tr->shell_spread_lambda = (m->cfg.shell_spread_lambda > 0.0f)
                            ? (double)m->cfg.shell_spread_lambda : 0.0;
    tr->shell_schedule_warmup = (uint32_t)m->cfg.shell_schedule_warmup;
    tr->shell_schedule_decay = (m->cfg.shell_schedule_decay > 0.0f)
                             ? (double)m->cfg.shell_schedule_decay : 0.0;
    tr->tangent_beta = (double)m->cfg.tangent_beta;
    tr->product_head_split = (int)m->cfg.product_head_split;
    tr->product_euc_curv = m->cfg.product_euc_curv;
    tr->lambda_conf = (m->cfg.lambda_conf > 0.0f) ? (double)m->cfg.lambda_conf : 0.0;
    tr->rope_base = m->cfg.rope_base;
    tr->ctx_scale = m->cfg.ctx_scale;
    tr->rope_yarn_scale = m->cfg.rope_yarn_scale;
    tr->rope_yarn_orig_ctx = m->cfg.rope_yarn_orig_ctx;
    tr->rope_fallback_ctx = m->cfg.ctx_len;
    tr->rope_max_ctx = m->cfg.max_ctx;
    tr->hyp_rmsnorm = (m->cfg.hyp_rmsnorm != 0u) ? 1 : 0;
    tr->hyp_rope = (m->cfg.hyp_rope != 0u) ? 1 : 0;
    tr->hyp_qmax = 1.0 - tr->c_min_base;
    tr->ffn_kind = 0;
    if (m->cfg.ffn_act == 1u) tr->ffn_kind = 1;
    else if (m->cfg.ffn_act == 2u) tr->ffn_kind = 2;
    else if (m->cfg.ffn_act == 3u) tr->ffn_kind = 3;
    else if (m->cfg.fast_silu != 0u) tr->ffn_kind = 4;
    tr->ffn_topk = (m->cfg.ffn_topk > 0u && (size_t)m->cfg.ffn_topk < (size_t)m->cfg.d_ff)
                   ? (size_t)m->cfg.ffn_topk : 0u;
    tr->logit_softcap = (m->cfg.logit_softcap > 0.0f) ? (double)m->cfg.logit_softcap : 0.0;
    tr->z_loss = (m->cfg.z_loss > 0.0f) ? (double)m->cfg.z_loss : 0.0;
    tr->entail_cone_on = (m->cfg.entail_cone_weight > 0.0f) ? 1 : 0;
    tr->entail_cone_weight = (m->cfg.entail_cone_weight > 0.0f)
                           ? (double)m->cfg.entail_cone_weight : 0.0;
    tr->entail_cone_aperture = (m->cfg.entail_cone_aperture > 0.0f &&
                                m->cfg.entail_cone_aperture <= 1.5707964f)
                             ? (double)m->cfg.entail_cone_aperture : 0.0;
    tr->entail_cone_grad_cap = (m->cfg.entail_cone_grad_cap > 0.0f)
                             ? (double)m->cfg.entail_cone_grad_cap : 0.0;
    tr->d_entail_dxf = NULL;
    tr->d_entail_pairs = NULL;
    tr->d_entail_npairs = NULL;
    tr->d_tmask = NULL;
    tr->attn_on = (m->cfg.attn_window > 0u) ? 1 : 0;
    tr->attn_agg = (m->cfg.attn_agg != 0u) ? 1 : 0;
    tr->attn_W = (size_t)m->cfg.attn_window;
    tr->attn_c_min = (double)m->cfg.attn_c_min;
    tr->attn_c_max = (double)m->cfg.attn_c_max;
    tr->attn_tau = (double)m->cfg.attn_tangent_beta;
    tr->attn_rho = (double)m->cfg.attn_nest_decay;
    tr->hop_on = (m->cfg.ball_hops > 0u) ? 1 : 0;
    tr->hop_hops = m->cfg.ball_hops;
    tr->hop_window = (m->cfg.ball_hop_window > 0u) ? m->cfg.ball_hop_window : 1u;
    tr->hop_tau = (m->cfg.ball_hop_tau > 0.0f) ? (double)m->cfg.ball_hop_tau : 1.0;
    tr->hop_geo = (m->cfg.ball_hop_geo >= 0.0f) ? (double)m->cfg.ball_hop_geo : 0.0;
    tr->hop_limit = 1.0 - tr->c_min_base;
    tr->attn_use_nest = 0;
    tr->attn_max_slots = 0u;
    tr->attn_nnest = 0u;
    tr->d_attn_scr = NULL;
    tr->d_attn_dbl = NULL;
    tr->attn_entropy_floor  = wubu_attn_entropy_floor_eff(&m->cfg);
    tr->attn_entropy_weight = (m->cfg.attn_entropy_weight > 0.0f)
                              ? (double)m->cfg.attn_entropy_weight : 0.0;
    tr->d_attn_ent = NULL;
    tr->attn_specnorm = (m->cfg.attn_specnorm > 0.0f)
                      ? (double)m->cfg.attn_specnorm : 0.0;
    tr->attn_specnorm_iters = (m->cfg.attn_specnorm_iters > 0u)
                            ? m->cfg.attn_specnorm_iters : 8u;
    tr->d_sn_scale = NULL;
    tr->d_sn_vec = NULL;
    tr->lo_ln_attn = m->lo_ln_attn;
    tr->lo_w_q = m->lo_w_q;
    tr->lo_w_k = m->lo_w_k;
    tr->lo_w_v = m->lo_w_v;
    tr->lo_w_o = m->lo_w_o;
    tr->lo_alpha_c_attn = m->lo_alpha_c_attn;
    tr->lo_log_beta_attn = m->lo_log_beta_attn;
    tr->complex_on = (m->cfg.complex_block != 0u && m->lo_complex_q != SIZE_MAX) ? 1 : 0;
    tr->lo_complex_q = m->lo_complex_q;
    if (tr->attn_on) {
        size_t win_eff = (tr->T < tr->attn_W) ? tr->T : tr->attn_W;
        tr->attn_use_nest = (tr->attn_rho > 0.0 && tr->T > tr->attn_W) ? 1 : 0;
        tr->attn_max_slots = win_eff + (tr->attn_use_nest ? 1u : 0u);
        tr->attn_nnest = tr->attn_use_nest ? (tr->T - tr->attn_W) : 0u;
    }
    tr->delta_on = (m->cfg.delta_mem != 0u) ? 1 : 0;
    tr->delta_R = 0u;
    tr->delta_DR = 0u;
    tr->lo_delta_wk = m->lo_delta_wk;
    tr->lo_delta_wq = m->lo_delta_wq;
    tr->lo_delta_wv = m->lo_delta_wv;
    tr->lo_delta_wa = m->lo_delta_wa;
    tr->lo_delta_ba = m->lo_delta_ba;
    tr->lo_delta_wb = m->lo_delta_wb;
    tr->lo_delta_bb = m->lo_delta_bb;
    tr->lo_delta_wo = m->lo_delta_wo;
    tr->d_delta_scr = NULL;
    tr->d_delta_dbl = NULL;
    tr->ssm_on = (m->cfg.ssm_mask != 0u) ? 1 : 0;
    tr->ssm_mask = m->cfg.ssm_mask;
    tr->linear_attn_mask = m->cfg.linear_attn_mask;
    tr->ssm_nested_balls = (m->cfg.nested_balls > 1u) ? m->cfg.nested_balls : 1u;
    if (tr->ssm_nested_balls > WUBU_SSM_MAX_K) tr->ssm_nested_balls = WUBU_SSM_MAX_K;
    tr->ssm_curvature = (m->cfg.ssm_curvature > 0.0f) ? (double)m->cfg.ssm_curvature : 0.0;
    tr->lo_ssm_contraction_w = m->lo_ssm_contraction_w;
    tr->lo_ssm_contraction_b = m->lo_ssm_contraction_b;
    tr->lo_ssm_decay_w = m->lo_ssm_decay_w;
    tr->lo_ssm_decay_b = m->lo_ssm_decay_b;
    tr->lo_ssm_gate_w = m->lo_ssm_gate_w;
    tr->lo_ssm_gate_b = m->lo_ssm_gate_b;
    tr->lo_ssm_in_w = m->lo_ssm_in_w;
    tr->lo_ssm_in_b = m->lo_ssm_in_b;
    tr->lo_ssm_nested_curv = m->lo_ssm_nested_curv;
    tr->lo_ssm_nested_gate = m->lo_ssm_nested_gate;
    tr->d_ssm_hstate = NULL;
    tr->d_ssm_clip = NULL;
    tr->d_ssm_dy = NULL;
    {
        WuBuBallSsmCfg defc;
        wubu_ball_ssm_default_cfg(&defc, (uint32_t)tr->D);
        tr->ssm_cmin = defc.contraction_min;
        tr->ssm_cmax = defc.contraction_max;
        tr->ssm_dmin = defc.decay_min;
        tr->ssm_dmax = defc.decay_max;
        tr->ssm_state_clip = defc.state_clip;
        tr->ssm_output_gain = defc.output_gain;
        tr->ssm_tangent_scale = defc.tangent_scale;
        tr->ssm_max_norm_ratio = defc.max_norm_ratio;
        tr->ssm_eps = defc.eps;
    }
    if (tr->delta_on) {
        uint32_t r = (m->cfg.delta_rank > 0u) ? m->cfg.delta_rank
                                              : (m->cfg.n_heads > 0u
                                                 ? (m->cfg.d_model / m->cfg.n_heads) : 0u);
        if (r > 64u) r = 64u;
        tr->delta_R = (size_t)r;
        tr->delta_DR = tr->H * tr->delta_R;
    }
    tr->opt_type = m->cfg.opt_type;
    tr->loxorel_on = (m->cfg.loxorel != 0u && m->loxo_gamma) ? 1 : 0;
    tr->loxorel_beta = m->cfg.loxorel_beta;
    tr->loxorel_eps = m->cfg.loxorel_eps;
    tr->loxo_gamma = m->loxo_gamma;
    tr->loxo_eta = m->loxo_eta;
    tr->loxo_omega = m->loxo_omega;
    tr->d_u_raw = NULL;
    tr->slot_cap = tr->L;
    tr->einstein_on = (m->cfg.einstein_readout != 0u) ? 1 : 0;
    tr->d_ein_dy = NULL;
    tr->host_model = m;
    tr->lorentz_on = (m->cfg.lorentz_readout != 0u) ? 1 : 0;
    tr->d_lor_base = NULL;
    tr->d_lor_scores = NULL;
    tr->d_lor_dxf = NULL;
    tr->layer_transport = (m->cfg.layer_transport != 0u) ? 1 : 0;
    tr->d_tr_pre = NULL;
    tr->nest_transition = (m->cfg.nest_transition != 0u) ? (int)m->cfg.nest_transition : 0;
    tr->lo_nest_rot = m->lo_nest_rot;
    tr->d_nest_pre = NULL;
    tr->tangent_flow = (m->cfg.tangent_flow != 0u) ? 1 : 0;
    tr->tf_identity = (m->cfg.tangent_flow == 2u) ? 1 : 0;
    tr->lo_tangent_flow = m->lo_tangent_flow;
    tr->d_tf_pre = NULL;
    {
        size_t tfr = (m->cfg.tangent_flow_rank > 0u) ? (size_t)m->cfg.tangent_flow_rank : 8u;
        if (tfr > tr->D) tfr = tr->D;
        if (tfr < 1u) tfr = 1u;
        tr->tf_rank = tfr;
    }
    tr->tf_gain = m->cfg.tangent_flow_gain;
    tr->nest_descriptor = (m->cfg.nest_descriptor != 0u) ? (int)m->cfg.nest_descriptor : 0;
    tr->nest_desc_ctl = (m->cfg.nest_descriptor == 2u) ? 1 : 0;
    tr->lo_nest_desc = m->lo_nest_desc;
    tr->d_desc_rot = tr->d_desc_ldrot = tr->d_desc_in = tr->d_desc_ctx = NULL;
    tr->d_desc_sig = tr->d_desc_dsig = tr->d_desc_dctx = tr->d_desc_dldr = NULL;
    tr->nest_boundary = (m->cfg.nest_boundary != 0u && m->lo_nest_boundary != SIZE_MAX) ? 1 : 0;
    tr->nest_boundary_k = (int)m->cfg.nest_boundary_k;
    {
        int ktot = (int)m->cfg.nest_boundary_k;
        if (ktot <= 0) ktot = (tr->nest_boundary ? 3 : 0);
        tr->nest_boundary_ktot = ktot;
    }
    tr->lo_nest_boundary = m->lo_nest_boundary;
    tr->d_bn_pre = NULL;

    tr->riem_embed_adam = (m->cfg.riem_embed_adam != 0u) ? 1 : 0;
    tr->ball_optimizer = (m->cfg.ball_optimizer == (uint32_t)WUBU_BALL_OPT_RSGD) ? 1 : 0;
    tr->ball_rsgd_momentum = (double)m->cfg.ball_rsgd_momentum;
    tr->ball_rsgd_max_grad_norm = (double)m->cfg.ball_rsgd_max_grad_norm;
    tr->riem_adam_matrices = (m->cfg.riem_adam_matrices != 0u) ? 1 : 0;
    tr->riem_c = (m->cfg.c_min_base > 0.0f) ? (double)m->cfg.c_min_base : 0.05;
    {
        int ep_e = (m->cfg.euclidparam_embed != 0u) ? 1 : 0;
        int ep_r = (m->cfg.euclidparam_readout != 0u) ? 1 : 0;
        if (m->cfg.tie_embeddings != 0u) {
            if (ep_r) ep_e = 1;   /* tied table: one read-time map for both views */
            else ep_r = 0;
        }
        tr->ep_embed = ep_e;
        tr->ep_readout = ep_r;
        double rr = (double)m->cfg.euclidparam_radius;
        if (!(rr > 0.0) || !isfinite(rr)) rr = 1.0;
        tr->ep_curv = 1.0 / (rr * rr);
    }
    tr->d_ep_emb = NULL;
    tr->d_ep_lm = NULL;
    tr->d_muon = NULL;
    tr->d_ns_scratch = NULL;
    tr->ns_max_mn = 0u;
    tr->ns_max_mm = 0u;
    {
        WuBuMuonConfig mc;
        memset(&mc, 0, sizeof(mc));
        mc.muon_lr = (double)m->cfg.muon_lr;
        mc.muon_beta = (double)m->cfg.muon_beta;
        mc.ns_steps = (int)m->cfg.ns_steps;
        mc.ns_a = (double)m->cfg.ns_a;
        mc.ns_b = (double)m->cfg.ns_b;
        mc.ns_c = (double)m->cfg.ns_c;
        mc.mup_base_width = m->cfg.mup_base_width;
        tr->muon_lr = mc.muon_lr;
        tr->muon_beta = mc.muon_beta;
        tr->ns_steps = mc.ns_steps;
        tr->ns_a = mc.ns_a;
        tr->ns_b = mc.ns_b;
        tr->ns_c = mc.ns_c;
        tr->mup_base_width = mc.mup_base_width;
    }

    const size_t T = tr->T, D = tr->D, F = tr->F, V = tr->V, H = tr->H;
    size_t L = tr->L;
    {
        tr->huginn_on = (m->cfg.huginn != 0u) ? 1 : 0;
        tr->n_loops = m->cfg.n_loops ? m->cfg.n_loops : 1u;
        tr->loop_all_layers = m->cfg.loop_all_layers;
        tr->huginn_pre_max = m->cfg.huginn_pre_max;
        tr->huginn_bptt = m->cfg.huginn_bptt;
        tr->loop_alpha = m->cfg.loop_alpha;
        tr->huginn_gamma_m = m->cfg.huginn_gamma_m;
        tr->huginn_lambda_anc = m->cfg.huginn_lambda_anc;
        tr->huginn_gamma_a = m->cfg.huginn_gamma_a;
        tr->huginn_bridge = (m->cfg.huginn_bridge != 0u) ? 1 : 0;
        tr->huginn_bridge_angle = m->cfg.huginn_bridge_angle;
        tr->d_inj_z = NULL;
        tr->d_inj_rr = NULL;
        tr->d_anchor = NULL;
        size_t cap = tr->L;
        uint32_t K = tr->n_loops;
        if (K < 1u) K = 1u;
        if (K > 8u) K = 8u;
        if (tr->huginn_on && tr->L >= 3u && K >= 2u) {
            uint32_t pre = tr->huginn_pre_max > 5u ? 5u : tr->huginn_pre_max;
            uint32_t bp = tr->huginn_bptt ? tr->huginn_bptt : 1u;
            if (bp > 8u) bp = 8u;
            size_t hs = 1u + (size_t)(pre + bp) * (tr->L - 2u) + 1u;
            if (hs > cap) cap = hs;
        } else if (K > 1u) {
            size_t ls = (!tr->loop_all_layers && tr->L >= 3u)
                      ? (size_t)K * (tr->L - 2u) + 2u
                      : (size_t)K * tr->L;
            if (ls > cap) cap = ls;
        }
        if (cap > 512u) cap = 512u;
        tr->slot_cap = cap;
        L = cap;
    }

    /* Batch of windows: pick the largest B (up to 32) whose activations fit in
     * a third of the free device memory, then size every activation by the row
     * capacity S = Bcap * T. */
    size_t free_b = 0u, total_b = 0u;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) free_b = 0u;
    {
        size_t row_bytes =
            ((L + 1u) * D + 9u * L * D + 3u * L * F + 2u * L
             + D + 1u + V + 9u * D + 2u * D + 3u * F) * sizeof(float)
            + (size_t)F;
        if (tr->attn_on)
            row_bytes += L * (11u * D + 1u + H * tr->attn_max_slots) * sizeof(float)
                       + L * 10u * D * sizeof(double);
        if (tr->delta_on)
            row_bytes += L * (8u * tr->delta_DR + 6u * H
                              + H * tr->delta_R * tr->delta_R) * sizeof(float);
        size_t bcap = 16u;
        if (free_b > 0u && row_bytes > 0u) {
            size_t per_win = row_bytes * T;
            if (per_win > 0u) {
                size_t fit = (free_b / 3u) / per_win;
                if (fit < bcap) bcap = fit;
            }
        }
        if (bcap == 0u) bcap = 1u;
        if (bcap > 32u) bcap = 32u;
        tr->Bcap = bcap;
    }
    tr->S = tr->Bcap * T;
    const size_t S = tr->S;
    const size_t SD = S * D;
    const size_t SF = S * F;

    if (!m->opt_m) m->opt_m = (float *)calloc(m->n_params, sizeof(float));
    if (!m->opt_v) m->opt_v = (float *)calloc(m->n_params, sizeof(float));
    if (tr->opt_type == (uint32_t)WUBU_OPT_MUON && !m->opt_muon)
        m->opt_muon = (float *)calloc(m->n_params, sizeof(float));
    if (!m->opt_m || !m->opt_v ||
        (tr->opt_type == (uint32_t)WUBU_OPT_MUON && !m->opt_muon)) {
        free(tr);
        if (out_rc) *out_rc = -1;
        return NULL;
    }

    const size_t float_elems =
        (L + 1u) * SD                /* d_x */
        + 2u * SD                    /* token-boundary hop input and gradient */
        + 9u * L * SD                /* d_xn1 d_cz d_xc d_u d_a d_h d_y d_x1 d_xn2 */
        + 3u * L * SF                /* d_g d_up d_mnode */
        + 2u * L * S                 /* d_rrms1 d_rrms2 */
        + SD + S + S * V             /* d_xf d_rrmsf d_logits */
        + 9u * SD                    /* d_dx d_dy d_dt1 d_dt2 d_dt3 d_dxf d_dxn2 d_dxc d_dxn1 */
        + 3u * SF                    /* d_dm d_df1 d_df2 */
        + (tr->curv_router_on ? (L * SD + SD) : 0u)
        + ((tr->ep_embed || tr->ep_readout) ? 2u * V * D : 0u);

    void *allocs[64];
    int n_alloc = 0;
    float *slab = NULL;
    if (cudaMalloc((void **)&slab, float_elems * sizeof(float)) != cudaSuccess) goto fail;
    WUBU_CUDA_TRACK_ALLOC(allocs, n_alloc, slab);
    tr->device_bytes += float_elems * sizeof(float);

    if (cudaMalloc((void **)&tr->d_params, tr->n_params * sizeof(float)) != cudaSuccess) goto fail;
    WUBU_CUDA_TRACK_ALLOC(allocs, n_alloc, tr->d_params);
    if (cudaMalloc((void **)&tr->d_grad, tr->n_params * sizeof(float)) != cudaSuccess) goto fail;
    WUBU_CUDA_TRACK_ALLOC(allocs, n_alloc, tr->d_grad);
    if (cudaMalloc((void **)&tr->d_grad_acc, tr->n_params * sizeof(float)) != cudaSuccess) goto fail;
    WUBU_CUDA_TRACK_ALLOC(allocs, n_alloc, tr->d_grad_acc);
    if (cudaMalloc((void **)&tr->d_m, tr->n_params * sizeof(float)) != cudaSuccess) goto fail;
    WUBU_CUDA_TRACK_ALLOC(allocs, n_alloc, tr->d_m);
    if (cudaMalloc((void **)&tr->d_v, tr->n_params * sizeof(float)) != cudaSuccess) goto fail;
    WUBU_CUDA_TRACK_ALLOC(allocs, n_alloc, tr->d_v);
    if (cudaMalloc((void **)&tr->d_tok, S + tr->Bcap) != cudaSuccess) goto fail;
    WUBU_CUDA_TRACK_ALLOC(allocs, n_alloc, tr->d_tok);
    if (cudaMalloc((void **)&tr->d_ch, H * sizeof(double)) != cudaSuccess) goto fail;
    WUBU_CUDA_TRACK_ALLOC(allocs, n_alloc, tr->d_ch);
    if (cudaMalloc((void **)&tr->d_scalar, 7u * sizeof(double)) != cudaSuccess) goto fail;
    WUBU_CUDA_TRACK_ALLOC(allocs, n_alloc, tr->d_scalar);
    tr->device_bytes += 5u * tr->n_params * sizeof(float) + (S + tr->Bcap)
                      + H * sizeof(double) + 7u * sizeof(double);
    if (tr->entail_cone_on) {
        if (cudaMalloc((void **)&tr->d_entail_dxf, SD * sizeof(float)) != cudaSuccess)
            goto fail;
        WUBU_CUDA_TRACK_ALLOC(allocs, n_alloc, tr->d_entail_dxf);
        if (cudaMalloc((void **)&tr->d_entail_pairs,
                       tr->Bcap * (size_t)WUBU_ENTAIL_MAX_PAIRS * 4u * sizeof(int)) != cudaSuccess)
            goto fail;
        WUBU_CUDA_TRACK_ALLOC(allocs, n_alloc, tr->d_entail_pairs);
        if (cudaMalloc((void **)&tr->d_entail_npairs,
                       tr->Bcap * sizeof(int)) != cudaSuccess)
            goto fail;
        WUBU_CUDA_TRACK_ALLOC(allocs, n_alloc, tr->d_entail_npairs);
        tr->device_bytes += SD * sizeof(float)
                          + tr->Bcap * (size_t)WUBU_ENTAIL_MAX_PAIRS * 4u * sizeof(int)
                          + tr->Bcap * sizeof(int);
    }

    {
        float *p = slab;
        tr->d_x = p; p += (L + 1u) * SD;
        tr->d_tok_hop_in = p; p += SD;
        tr->d_tok_hop_dx = p; p += SD;
        tr->d_xn1 = p; p += L * SD;
        tr->d_cz = p; p += L * SD;
        tr->d_xc = p; p += L * SD;
        tr->d_u = p; p += L * SD;
        tr->d_a = p; p += L * SD;
        tr->d_h = p; p += L * SD;
        tr->d_y = p; p += L * SD;
        tr->d_x1 = p; p += L * SD;
        tr->d_xn2 = p; p += L * SD;
        tr->d_rrms1 = p; p += L * S;
        tr->d_rrms2 = p; p += L * S;
        tr->d_g = p; p += L * SF;
        tr->d_up = p; p += L * SF;
        tr->d_mnode = p; p += L * SF;
        tr->d_xf = p; p += SD;
        tr->d_rrmsf = p; p += S;
        tr->d_logits = p; p += S * V;
        tr->d_dx = p; p += SD;
        tr->d_dy = p; p += SD;
        tr->d_dt1 = p; p += SD;
        tr->d_dt2 = p; p += SD;
        tr->d_dt3 = p; p += SD;
        tr->d_dxf = p; p += SD;
        tr->d_dxn2 = p; p += SD;
        tr->d_dxc = p; p += SD;
        tr->d_dxn1 = p; p += SD;
        tr->d_dm = p; p += SF;
        tr->d_df1 = p; p += SF;
        tr->d_df2 = p; p += SF;
        if (tr->curv_router_on) {
            tr->d_xr_in = p; p += L * SD;
            tr->d_xr_dr = p; p += SD;
        }
        if (tr->ep_embed || tr->ep_readout) {
            tr->d_ep_emb = p; p += V * D;
            tr->d_ep_lm  = p; p += V * D;
        }
    }

    if (cudaMemcpy(tr->d_params, m->params, tr->n_params * sizeof(float),
                   cudaMemcpyHostToDevice) != cudaSuccess) goto fail;
    if (cudaMemcpy(tr->d_m, m->opt_m, tr->n_params * sizeof(float),
                   cudaMemcpyHostToDevice) != cudaSuccess) goto fail;
    if (cudaMemcpy(tr->d_v, m->opt_v, tr->n_params * sizeof(float),
                   cudaMemcpyHostToDevice) != cudaSuccess) goto fail;
    if (cudaMemset(tr->d_grad, 0, tr->n_params * sizeof(float)) != cudaSuccess) goto fail;
    if (tr->ffn_topk > 0u) {
        if (cudaMalloc((void **)&tr->d_tmask, SF) != cudaSuccess) goto fail;
        WUBU_CUDA_TRACK_ALLOC(allocs, n_alloc, tr->d_tmask);
        tr->device_bytes += SF;
    }
    if (tr->curv_router_on) {
        if (cudaMalloc((void **)&tr->d_bal, L * 6u * sizeof(double)) != cudaSuccess)
            goto fail;
        WUBU_CUDA_TRACK_ALLOC(allocs, n_alloc, tr->d_bal);
        tr->device_bytes += L * 6u * sizeof(double);
    }
    if (tr->ball_flow_on) {
        const size_t bf_elems = 4u * SD * sizeof(double);
        if (cudaMalloc((void **)&tr->d_bf_mu, SD * sizeof(double)) != cudaSuccess) goto fail;
        WUBU_CUDA_TRACK_ALLOC(allocs, n_alloc, tr->d_bf_mu);
        if (cudaMalloc((void **)&tr->d_bf_vt, SD * sizeof(double)) != cudaSuccess) goto fail;
        WUBU_CUDA_TRACK_ALLOC(allocs, n_alloc, tr->d_bf_vt);
        if (cudaMalloc((void **)&tr->d_bf_vp, SD * sizeof(double)) != cudaSuccess) goto fail;
        WUBU_CUDA_TRACK_ALLOC(allocs, n_alloc, tr->d_bf_vp);
        if (cudaMalloc((void **)&tr->d_bf_xr, SD * sizeof(double)) != cudaSuccess) goto fail;
        WUBU_CUDA_TRACK_ALLOC(allocs, n_alloc, tr->d_bf_xr);
        size_t path_elems = SD * (size_t)(tr->ball_flow_steps + 1);
        if (cudaMalloc((void **)&tr->d_bf_path, path_elems * sizeof(double)) != cudaSuccess) goto fail;
        WUBU_CUDA_TRACK_ALLOC(allocs, n_alloc, tr->d_bf_path);
        tr->device_bytes += bf_elems + path_elems * sizeof(double);
    }
    if (tr->ball_vae_on) {
        if (cudaMalloc((void **)&tr->d_vae_mu, SD * sizeof(double)) != cudaSuccess) goto fail;
        WUBU_CUDA_TRACK_ALLOC(allocs, n_alloc, tr->d_vae_mu);
        if (cudaMalloc((void **)&tr->d_vae_vnoise, SD * sizeof(double)) != cudaSuccess) goto fail;
        WUBU_CUDA_TRACK_ALLOC(allocs, n_alloc, tr->d_vae_vnoise);
        if (cudaMalloc((void **)&tr->d_vae_xr, SD * sizeof(double)) != cudaSuccess) goto fail;
        WUBU_CUDA_TRACK_ALLOC(allocs, n_alloc, tr->d_vae_xr);
        tr->device_bytes += 3u * SD * sizeof(double);
    }
    if (tr->curv_moe_on) {
        size_t moe_layer = (size_t)S * (2u * D + 1u + 2u * (size_t)tr->moe_E
                            + 2u * (size_t)tr->moe_k
                            + 5u * (size_t)tr->moe_k * D
                            + 3u * (size_t)tr->moe_k * (size_t)tr->moe_Fe);
        size_t moe_floats = tr->slot_cap * moe_layer;
        if (cudaMalloc((void **)&tr->d_moe_cache,
                       moe_floats * sizeof(float)) != cudaSuccess) goto fail;
        WUBU_CUDA_TRACK_ALLOC(allocs, n_alloc, tr->d_moe_cache);
        if (cudaMalloc((void **)&tr->d_moe_sel,
                       tr->slot_cap * S * (size_t)tr->moe_k * sizeof(int)) != cudaSuccess)
            goto fail;
        WUBU_CUDA_TRACK_ALLOC(allocs, n_alloc, tr->d_moe_sel);
        if (cudaMalloc((void **)&tr->d_moe_loads,
                       tr->slot_cap * (size_t)tr->moe_E * sizeof(double)) != cudaSuccess)
            goto fail;
        WUBU_CUDA_TRACK_ALLOC(allocs, n_alloc, tr->d_moe_loads);
        tr->device_bytes += moe_floats * sizeof(float)
                          + tr->slot_cap * S * (size_t)tr->moe_k * sizeof(int)
                          + tr->slot_cap * (size_t)tr->moe_E * sizeof(double);
    }
    if (tr->opt_type == (uint32_t)WUBU_OPT_MUON) {
        if (cudaMalloc((void **)&tr->d_muon,
                       tr->n_params * sizeof(float)) != cudaSuccess) goto fail;
        WUBU_CUDA_TRACK_ALLOC(allocs, n_alloc, tr->d_muon);
        if (cudaMemcpy(tr->d_muon, m->opt_muon, tr->n_params * sizeof(float),
                       cudaMemcpyHostToDevice) != cudaSuccess) goto fail;
        tr->device_bytes += tr->n_params * sizeof(float);
        tr->ns_max_mn = (F * D > D * D) ? (F * D) : (D * D);
        tr->ns_max_mm = D * D;
        size_t ns_floats = 3u * tr->ns_max_mn + 3u * tr->ns_max_mm + 8u;
        if (cudaMalloc((void **)&tr->d_ns_scratch,
                       ns_floats * sizeof(float)) != cudaSuccess) goto fail;
        WUBU_CUDA_TRACK_ALLOC(allocs, n_alloc, tr->d_ns_scratch);
        tr->device_bytes += ns_floats * sizeof(float);
    }
    if (tr->attn_on) {
        size_t n_f = tr->slot_cap * wubu_attn_layer_floats(S, D, H, tr->attn_max_slots);
        size_t n_d = tr->slot_cap * wubu_attn_layer_doubles(S, D,
                        tr->attn_nnest ? tr->attn_nnest : 1u, H);
        if (cudaMalloc((void **)&tr->d_attn_scr, n_f * sizeof(float)) != cudaSuccess)
            goto fail;
        WUBU_CUDA_TRACK_ALLOC(allocs, n_alloc, tr->d_attn_scr);
        if (cudaMalloc((void **)&tr->d_attn_dbl, n_d * sizeof(double)) != cudaSuccess)
            goto fail;
        WUBU_CUDA_TRACK_ALLOC(allocs, n_alloc, tr->d_attn_dbl);
        tr->device_bytes += n_f * sizeof(float) + n_d * sizeof(double);
        if (tr->attn_entropy_floor > 0.0) {
            if (cudaMalloc((void **)&tr->d_attn_ent,
                           5u * H * sizeof(double)) != cudaSuccess) goto fail;
            WUBU_CUDA_TRACK_ALLOC(allocs, n_alloc, tr->d_attn_ent);
            tr->device_bytes += 5u * H * sizeof(double);
        }
        if (tr->attn_specnorm > 0.0) {
            if (cudaMalloc((void **)&tr->d_sn_scale,
                           2u * tr->L * sizeof(float)) != cudaSuccess) goto fail;
            allocs[n_alloc++] = tr->d_sn_scale;
            if (cudaMalloc((void **)&tr->d_sn_vec,
                           2u * D * sizeof(float)) != cudaSuccess) goto fail;
            allocs[n_alloc++] = tr->d_sn_vec;
            tr->device_bytes += 2u * tr->L * sizeof(float)
                              + 2u * D * sizeof(float);
        }
    }
    if (tr->delta_on) {
        size_t n_f = tr->slot_cap * wubu_delta_layer_floats(S, tr->delta_DR, H, tr->delta_R);
        size_t n_d = tr->slot_cap * 2u * H;
        if (cudaMalloc((void **)&tr->d_delta_scr, n_f * sizeof(float)) != cudaSuccess)
            goto fail;
        WUBU_CUDA_TRACK_ALLOC(allocs, n_alloc, tr->d_delta_scr);
        if (cudaMalloc((void **)&tr->d_delta_dbl, n_d * sizeof(double)) != cudaSuccess)
            goto fail;
        WUBU_CUDA_TRACK_ALLOC(allocs, n_alloc, tr->d_delta_dbl);
        tr->device_bytes += n_f * sizeof(float) + n_d * sizeof(double);
    }
    if (tr->layer_transport) {
        if (cudaMalloc((void **)&tr->d_tr_pre, tr->slot_cap * SD * sizeof(float)) != cudaSuccess)
            goto fail;
        WUBU_CUDA_TRACK_ALLOC(allocs, n_alloc, tr->d_tr_pre);
        tr->device_bytes += tr->slot_cap * SD * sizeof(float);
    }
    if (tr->ssm_on) {
        if (cudaMalloc((void **)&tr->d_ssm_hstate, tr->slot_cap * SD * sizeof(float)) != cudaSuccess)
            goto fail;
        WUBU_CUDA_TRACK_ALLOC(allocs, n_alloc, tr->d_ssm_hstate);
        if (cudaMalloc((void **)&tr->d_ssm_clip, tr->slot_cap * S * sizeof(float)) != cudaSuccess)
            goto fail;
        WUBU_CUDA_TRACK_ALLOC(allocs, n_alloc, tr->d_ssm_clip);
        if (cudaMalloc((void **)&tr->d_ssm_dy, SD * sizeof(float)) != cudaSuccess)
            goto fail;
        WUBU_CUDA_TRACK_ALLOC(allocs, n_alloc, tr->d_ssm_dy);
        tr->device_bytes += (tr->slot_cap * SD + tr->slot_cap * S + SD) * sizeof(float);
    }
    if (tr->nest_transition && tr->lo_nest_rot != SIZE_MAX) {
        if (cudaMalloc((void **)&tr->d_nest_pre, tr->slot_cap * SD * sizeof(float)) != cudaSuccess)
            goto fail;
        WUBU_CUDA_TRACK_ALLOC(allocs, n_alloc, tr->d_nest_pre);
        tr->device_bytes += tr->slot_cap * SD * sizeof(float);
    }
    if (tr->loxorel_on) {
        if (cudaMalloc((void **)&tr->d_u_raw, tr->slot_cap * SD * sizeof(float)) != cudaSuccess)
            goto fail;
        WUBU_CUDA_TRACK_ALLOC(allocs, n_alloc, tr->d_u_raw);
        tr->device_bytes += tr->slot_cap * SD * sizeof(float);
    }
    {
        if (cudaMalloc((void **)&tr->d_inj_z, tr->slot_cap * SD * sizeof(float)) != cudaSuccess)
            goto fail;
        WUBU_CUDA_TRACK_ALLOC(allocs, n_alloc, tr->d_inj_z);
        if (cudaMalloc((void **)&tr->d_inj_rr, tr->slot_cap * S * sizeof(float)) != cudaSuccess)
            goto fail;
        WUBU_CUDA_TRACK_ALLOC(allocs, n_alloc, tr->d_inj_rr);
        if (cudaMalloc((void **)&tr->d_anchor, SD * sizeof(float)) != cudaSuccess)
            goto fail;
        WUBU_CUDA_TRACK_ALLOC(allocs, n_alloc, tr->d_anchor);
        if (cudaMalloc((void **)&tr->d_dx_pre, SD * sizeof(float)) != cudaSuccess)
            goto fail;
        WUBU_CUDA_TRACK_ALLOC(allocs, n_alloc, tr->d_dx_pre);
        tr->device_bytes += (2u * tr->slot_cap * SD + tr->slot_cap * S + 2u * SD) * sizeof(float);
    }
    if (tr->einstein_on) {
        if (cudaMalloc((void **)&tr->d_ein_dy, SD * sizeof(float)) != cudaSuccess)
            goto fail;
        WUBU_CUDA_TRACK_ALLOC(allocs, n_alloc, tr->d_ein_dy);
        tr->device_bytes += SD * sizeof(float);
    }
    if (tr->lorentz_on) {
        size_t lv = tr->S * tr->V;
        if (cudaMalloc((void **)&tr->d_lor_base, lv * sizeof(float)) != cudaSuccess) goto fail;
        WUBU_CUDA_TRACK_ALLOC(allocs, n_alloc, tr->d_lor_base);
        if (cudaMalloc((void **)&tr->d_lor_scores, lv * sizeof(float)) != cudaSuccess) goto fail;
        WUBU_CUDA_TRACK_ALLOC(allocs, n_alloc, tr->d_lor_scores);
        if (cudaMalloc((void **)&tr->d_lor_dxf, SD * sizeof(float)) != cudaSuccess) goto fail;
        WUBU_CUDA_TRACK_ALLOC(allocs, n_alloc, tr->d_lor_dxf);
        tr->device_bytes += 2u * lv * sizeof(float);
    }
    if (tr->tangent_flow && tr->lo_tangent_flow != SIZE_MAX) {
        if (cudaMalloc((void **)&tr->d_tf_pre, tr->slot_cap * SD * sizeof(float)) != cudaSuccess)
            goto fail;
        WUBU_CUDA_TRACK_ALLOC(allocs, n_alloc, tr->d_tf_pre);
        tr->device_bytes += tr->slot_cap * SD * sizeof(float);
    }
    if (tr->nest_descriptor && tr->lo_nest_desc != SIZE_MAX) {
        const size_t nfl = 4u * tr->L * D + 2u * tr->L + 2u * D;
        float *blk = NULL;
        if (cudaMalloc((void **)&blk, nfl * sizeof(float)) != cudaSuccess) goto fail;
        WUBU_CUDA_TRACK_ALLOC(allocs, n_alloc, blk);
        float *q = blk;
        tr->d_desc_rot   = q; q += tr->L * D;
        tr->d_desc_ldrot = q; q += tr->L * D;
        tr->d_desc_in    = q; q += tr->L * D;
        tr->d_desc_ctx   = q; q += tr->L * D;
        tr->d_desc_sig   = q; q += tr->L;
        tr->d_desc_dsig  = q; q += tr->L;
        tr->d_desc_dctx  = q; q += D;
        tr->d_desc_dldr  = q;
        tr->device_bytes += nfl * sizeof(float);
    }
    if (tr->nest_boundary && tr->lo_nest_boundary != SIZE_MAX) {
        if (cudaMalloc((void **)&tr->d_bn_pre, tr->slot_cap * SD * sizeof(float)) != cudaSuccess)
            goto fail;
        allocs[n_alloc++] = tr->d_bn_pre;
        tr->device_bytes += tr->slot_cap * SD * sizeof(float);
    }
    tr->recompute_after = 0;
    tr->h2d_bytes = 3ull * (unsigned long long)tr->n_params * sizeof(float);
    tr->adam_step = m->step;
    tr->base_tokens = m->tokens_seen;
    tr->on_device = false;

    if (out_rc) *out_rc = 0;
    return tr;
fail:
    for (int i = 0; i < n_alloc; i++) cudaFree(allocs[i]);
    free(tr);
    if (out_rc) *out_rc = -1;
    return NULL;
}

static int wubu_cuda_entail_upload_pairs(WuBuGpuTrainer *tr,
                                         const uint8_t *tokens,
                                         size_t w0, size_t T, size_t B,
                                         size_t window)
{
    if (!tr || !tr->entail_cone_on) return 0;
    int h_pairs[32 * (int)WUBU_ENTAIL_MAX_PAIRS * 4];
    int h_np[32];
    size_t bb = (B < 32u) ? B : 32u;
    for (size_t b = 0u; b < bb; b++) {
        uint32_t ps[WUBU_ENTAIL_MAX_PAIRS], pe[WUBU_ENTAIL_MAX_PAIRS];
        uint32_t cs[WUBU_ENTAIL_MAX_PAIRS], ce[WUBU_ENTAIL_MAX_PAIRS];
        size_t np = wubu_hierarchy_span_pairs(tokens + (w0 + b) * window, T,
                                              ps, pe, cs, ce, WUBU_ENTAIL_MAX_PAIRS);
        h_np[b] = (int)np;
        for (size_t p = 0u; p < np; p++) {
            int *dst = h_pairs + ((b * (size_t)WUBU_ENTAIL_MAX_PAIRS + p) * 4u);
            dst[0] = (int)ps[p];
            dst[1] = (int)pe[p];
            dst[2] = (int)cs[p];
            dst[3] = (int)ce[p];
        }
    }
    if (cudaMemcpy(tr->d_entail_pairs, h_pairs,
                   B * (size_t)WUBU_ENTAIL_MAX_PAIRS * 4u * sizeof(int),
                   cudaMemcpyHostToDevice) != cudaSuccess) return -1;
    if (cudaMemcpy(tr->d_entail_npairs, h_np, B * sizeof(int),
                   cudaMemcpyHostToDevice) != cudaSuccess) return -1;
    tr->h2d_bytes += (unsigned long long)(B * ((size_t)WUBU_ENTAIL_MAX_PAIRS * 4u + 1u) * sizeof(int));
    return 0;
}

static int wubu_cuda_trainer_step_impl(WuBuGpuTrainer *tr,
                                       const uint8_t *tokens, size_t n_windows,
                                       size_t seq_len, double lr, double grad_clip,
                                       const WuBuAdamWConfig *adamw_cfg,
                                       WuBuGpuModelStepResult *out)
{
    if (!tr || !tokens || !out || n_windows == 0u) return -1;
    memset(out, 0, sizeof(*out));
    if (!isfinite(lr) || !(lr > 0.0)) return -1;
    if (seq_len < 2u || seq_len > tr->T) return -1;
    const size_t T = seq_len;
    const size_t window = T + 1u;
    if (n_windows > SIZE_MAX / window) return -1;

    WuBuAdamWConfig ac = adamw_cfg ? *adamw_cfg : wubu_adamw_config_default();
    const double w_conf = (tr->lambda_conf > 0.0)
        ? (tr->lambda_conf / (double)(tr->L * T * tr->H)) : 0.0;
    const double inv_windows = 1.0 / (double)n_windows;
    const int chunked = (n_windows > tr->Bcap);
    const size_t Bmax = (tr->Bcap > 0u) ? tr->Bcap : 1u;
    if (wubu_cuda_fetch_curvatures(tr) != 0) return -1;
    if (chunked &&
        cudaMemset(tr->d_grad_acc, 0, tr->n_params * sizeof(float)) != cudaSuccess)
        return -1;

    double loss_before = 0.0, bn2_before = 0.0;
    for (size_t w0 = 0; w0 < n_windows; ) {
        size_t B = n_windows - w0;
        if (B > Bmax) B = Bmax;
        if (cudaMemcpy(tr->d_tok, tokens + w0 * window, B * window,
                       cudaMemcpyHostToDevice) != cudaSuccess) return -1;
        tr->h2d_bytes += (unsigned long long)(B * window);
        if (wubu_cuda_entail_upload_pairs(tr, tokens, w0, T, B, window) != 0)
            return -1;
        if (cudaMemset(tr->d_grad, 0, tr->n_params * sizeof(float)) != cudaSuccess)
            return -1;
        if (cudaMemset(tr->d_scalar, 0, 4u * sizeof(double)) != cudaSuccess)
            return -1;

        tr->slot_training = 1;
        if (wubu_cuda_trainer_forward(tr, T, B, w_conf) != 0) return -1;
        double loss_w = 0.0, bn2_w = 0.0;
        if (cudaMemcpy(&loss_w, tr->d_scalar, sizeof(double),
                       cudaMemcpyDeviceToHost) != cudaSuccess) return -1;
        if (cudaMemcpy(&bn2_w, tr->d_scalar + 1, sizeof(double),
                       cudaMemcpyDeviceToHost) != cudaSuccess) return -1;
        tr->d2h_bytes += 2u * sizeof(double);
        if (!isfinite(loss_w) || !isfinite(bn2_w)) return -2;
        loss_before += loss_w * ((double)B * inv_windows);
        if (bn2_w > bn2_before) bn2_before = bn2_w;

        if (wubu_cuda_trainer_backward(tr, T, B, w_conf) != 0) return -1;
        if (chunked) {
            unsigned int block = 256u;
            unsigned int grid = WUBU_CUDA_GRID(tr->n_params, block);
            if (grid > 65535u) grid = 65535u;
            wubu_t_grad_accum_kernel<<<grid, block>>>(
                tr->d_grad, tr->d_grad_acc, tr->n_params,
                (double)B * inv_windows);
            if (cuda_launch_checked() != 0) return -1;
        }
        w0 += B;
    }

    float *active_grad = chunked ? tr->d_grad_acc : tr->d_grad;
    if (tr->shell_spread_lambda > 0.0 && tr->L > 0u) {
        unsigned int sblock = 32u;
        unsigned int sgrid = (unsigned int)((tr->L + sblock - 1u) / sblock);
        wubu_t_shell_curv_grad_kernel<<<sgrid, sblock>>>(
            tr->d_params, active_grad, tr->off_layers, tr->layer_stride,
            tr->lo_alpha_c, (unsigned int)tr->L, tr->c_min_base, tr->c_min_ratio,
            tr->shell_scale, tr->shell_spread_lambda, (unsigned int)tr->adam_step,
            tr->shell_schedule_warmup, tr->shell_schedule_decay);
        if (cuda_launch_checked() != 0) return -1;
    }
    if (cudaMemset(tr->d_scalar + 2, 0, sizeof(double)) != cudaSuccess) return -1;
    {
        unsigned int block = 256u;
        unsigned int grid = WUBU_CUDA_GRID(tr->n_params, block);
        if (grid > 65535u) grid = 65535u;
        wubu_t_grad_norm_kernel<<<grid, block>>>(active_grad, tr->n_params,
                                                 tr->d_scalar + 2);
        if (cuda_launch_checked() != 0) return -1;
    }
    double gn2 = 0.0;
    if (cudaMemcpy(&gn2, tr->d_scalar + 2, sizeof(double),
                   cudaMemcpyDeviceToHost) != cudaSuccess) return -1;
    tr->d2h_bytes += sizeof(double);
    double gnorm = sqrt(gn2);
    if (!isfinite(gnorm)) return -2;
    double clip_scale = 1.0;
    if (grad_clip > 0.0 && gnorm > grad_clip) clip_scale = grad_clip / gnorm;

    tr->adam_step += 1u;
    const bool use_muon = (tr->opt_type == (uint32_t)WUBU_OPT_MUON);
    const bool use_mp2s = tr->host_model &&
        ((tr->opt_type == (uint32_t)WUBU_OPT_MP2S) ||
         (!use_muon && tr->host_model->cfg.mp2s != 0u));
    if (use_mp2s) {
        WuBuModel *hm = tr->host_model;
        if (wubu_cuda_pull_params(tr) != 0) return -1;
        float *hg = (float *)malloc(tr->n_params * sizeof(float));
        double *dg = (double *)malloc(tr->n_params * sizeof(double));
        if (!hg || !dg) { free(hg); free(dg); return -1; }
        if (cudaMemcpy(hg, active_grad, tr->n_params * sizeof(float),
                       cudaMemcpyDeviceToHost) != cudaSuccess) {
            free(hg); free(dg); return -1;
        }
        for (size_t i = 0; i < tr->n_params; i++) dg[i] = (double)hg[i];
        hm->step = tr->adam_step;
        WuBuMuonConfig muon_cfg = wubu_muon_config_from_train(&hm->cfg, NULL);
        wubu_model_mp2s_update(hm, dg, lr, clip_scale, ac.weight_decay, &muon_cfg);
        if (cudaMemcpy(tr->d_params, hm->params, tr->n_params * sizeof(float),
                       cudaMemcpyHostToDevice) != cudaSuccess) {
            free(hg); free(dg); return -1;
        }
        free(hg); free(dg);
    }
    const double mup_width_scale = (tr->mup_base_width > 0u && tr->D > 0u)
                                 ? ((double)tr->mup_base_width / (double)tr->D)
                                 : 1.0;
    if (use_muon) {
        const double step_muon_lr = tr->muon_lr * mup_width_scale;
        for (size_t l = 0; l < tr->L; l++) {
            size_t base = tr->off_layers + l * tr->layer_stride;
            if (wubu_cuda_muon_matrix(tr, base + tr->lo_w_in, tr->D, tr->D,
                                      clip_scale, lr, ac.weight_decay,
                                      tr->muon_beta, step_muon_lr) != 0) return -1;
            if (wubu_cuda_muon_matrix(tr, base + tr->lo_w_decay, tr->D, tr->D,
                                      clip_scale, lr, ac.weight_decay,
                                      tr->muon_beta, step_muon_lr) != 0) return -1;
            if (wubu_cuda_muon_matrix(tr, base + tr->lo_w_out, tr->D, tr->D,
                                      clip_scale, lr, ac.weight_decay,
                                      tr->muon_beta, step_muon_lr) != 0) return -1;
            if (wubu_cuda_muon_matrix(tr, base + tr->lo_w_gate, tr->F, tr->D,
                                      clip_scale, lr, ac.weight_decay,
                                      tr->muon_beta, step_muon_lr) != 0) return -1;
            if (wubu_cuda_muon_matrix(tr, base + tr->lo_w_up, tr->F, tr->D,
                                      clip_scale, lr, ac.weight_decay,
                                      tr->muon_beta, step_muon_lr) != 0) return -1;
            if (wubu_cuda_muon_matrix(tr, base + tr->lo_w_down, tr->D, tr->F,
                                      clip_scale, lr, ac.weight_decay,
                                      tr->muon_beta, step_muon_lr) != 0) return -1;
        }
        double muon_bad = 0.0;
        if (cudaMemcpy(&muon_bad, tr->d_scalar + 4, sizeof(double),
                       cudaMemcpyDeviceToHost) != cudaSuccess) return -1;
        tr->d2h_bytes += sizeof(double);
        if (muon_bad != 0.0) return -2;
    }
    const double beta1 = ac.beta1, beta2 = ac.beta2, eps = ac.eps;
    const double inv_bc1 = 1.0 / (1.0 - pow(beta1, (double)tr->adam_step));
    const double inv_bc2 = 1.0 / (1.0 - pow(beta2, (double)tr->adam_step));
    const double step_lr = lr * inv_bc1;
    const double step_lr_w = step_lr * mup_width_scale;
    const double wd_mul = (ac.weight_decay > 0.0) ? (1.0 - lr * ac.weight_decay) : 1.0;
    const int do_wd = (ac.weight_decay > 0.0) ? 1 : 0;

    if (tr->ball_optimizer) {
        if (wubu_cuda_rsgd_ball_rows(tr, active_grad, tr->off_emb,
                                     tr->V, tr->D, tr->riem_c, lr,
                                     clip_scale, tr->ball_rsgd_momentum, 0.0,
                                     tr->ball_rsgd_max_grad_norm) != 0)
            return -1;
    } else if (tr->riem_embed_adam) {
        if (wubu_cuda_riem_adamw_rows(tr, active_grad, tr->off_emb,
                                      tr->V, tr->D, tr->riem_c, lr,
                                      beta1, beta2, inv_bc1, inv_bc2, eps,
                                      0.0, clip_scale, 0.0, 0.0, 0.0) != 0)
            return -1;
    } else if (wubu_cuda_adamw_seg(tr, active_grad, tr->off_emb,
                                   tr->off_layers - tr->off_emb, clip_scale, beta1,
                                   beta2, inv_bc2, step_lr, eps, 1.0, 0) != 0)
        return -1;
    const int riem_mat = (tr->riem_adam_matrices != 0) ? 1 : 0;
    const double riem_max_tn = tr->clip_boundary_on ? tr->clip_boundary_max : 0.0;
    const double riem_lr_exp = tr->conformal_lr_on ? tr->conformal_lr_exp : 0.0;
    const double riem_lr_floor = tr->conformal_lr_floor;
    for (size_t l = 0; l < tr->L; l++) {
        size_t base = tr->off_layers + l * tr->layer_stride;
        const double c_layer = tr->curve[l];
        const double c_attn = tr->curve_attn[l];
        if (wubu_cuda_adamw_seg(tr, active_grad, base, tr->lo_w_in,
                                clip_scale, beta1, beta2, inv_bc2, step_lr,
                                eps, 1.0, 0) != 0) return -1;
        if (!use_muon && !use_mp2s) {
            if (riem_mat) {
                if (wubu_cuda_riem_adamw_rows(tr, active_grad,
                                              base + tr->lo_w_in, 2u * tr->D, tr->D,
                                              c_layer, lr * mup_width_scale,
                                              beta1, beta2, inv_bc1, inv_bc2,
                                              eps, ac.weight_decay, clip_scale,
                                              riem_max_tn, riem_lr_exp,
                                              riem_lr_floor) != 0)
                    return -1;
            } else if (wubu_cuda_adamw_seg(tr, active_grad, base + tr->lo_w_in,
                                tr->lo_b_decay - tr->lo_w_in, clip_scale,
                                beta1, beta2, inv_bc2, step_lr_w, eps,
                                wd_mul, do_wd) != 0) return -1;
        }
        if (wubu_cuda_adamw_seg(tr, active_grad, base + tr->lo_b_decay,
                                tr->lo_w_out - tr->lo_b_decay, clip_scale,
                                beta1, beta2, inv_bc2, step_lr, eps,
                                1.0, 0) != 0) return -1;
        if (!use_muon && !use_mp2s) {
            if (riem_mat) {
                if (wubu_cuda_riem_adamw_rows(tr, active_grad,
                                              base + tr->lo_w_out, tr->D, tr->D,
                                              c_layer, lr * mup_width_scale,
                                              beta1, beta2, inv_bc1, inv_bc2,
                                              eps, ac.weight_decay, clip_scale,
                                              riem_max_tn, riem_lr_exp,
                                              riem_lr_floor) != 0)
                    return -1;
            } else if (wubu_cuda_adamw_seg(tr, active_grad, base + tr->lo_w_out,
                                tr->lo_alpha_c - tr->lo_w_out, clip_scale,
                                beta1, beta2, inv_bc2, step_lr_w, eps,
                                wd_mul, do_wd) != 0) return -1;
        }
        if (wubu_cuda_adamw_seg(tr, active_grad, base + tr->lo_alpha_c, 1u,
                                clip_scale, beta1, beta2, inv_bc2, step_lr,
                                eps, 1.0, 0) != 0) return -1;
        if (wubu_cuda_adamw_seg(tr, active_grad, base + tr->lo_ln2,
                                tr->lo_w_gate - tr->lo_ln2, clip_scale,
                                beta1, beta2, inv_bc2, step_lr, eps,
                                1.0, 0) != 0) return -1;
        if (!use_muon && !use_mp2s) {
            if (riem_mat) {
                if (wubu_cuda_riem_adamw_rows(tr, active_grad,
                                              base + tr->lo_w_gate, tr->F, tr->D,
                                              c_layer, lr * mup_width_scale,
                                              beta1, beta2, inv_bc1, inv_bc2,
                                              eps, ac.weight_decay, clip_scale,
                                              riem_max_tn, riem_lr_exp,
                                              riem_lr_floor) != 0 ||
                    wubu_cuda_riem_adamw_rows(tr, active_grad,
                                              base + tr->lo_w_up, tr->F, tr->D,
                                              c_layer, lr * mup_width_scale,
                                              beta1, beta2, inv_bc1, inv_bc2,
                                              eps, ac.weight_decay, clip_scale,
                                              riem_max_tn, riem_lr_exp,
                                              riem_lr_floor) != 0 ||
                    wubu_cuda_riem_adamw_rows(tr, active_grad,
                                              base + tr->lo_w_down, tr->D, tr->F,
                                              c_layer, lr * mup_width_scale,
                                              beta1, beta2, inv_bc1, inv_bc2,
                                              eps, ac.weight_decay, clip_scale,
                                              riem_max_tn, riem_lr_exp,
                                              riem_lr_floor) != 0)
                    return -1;
            } else if (wubu_cuda_adamw_seg(tr, active_grad, base + tr->lo_w_gate,
                                tr->lo_w_down + tr->D * tr->F - tr->lo_w_gate,
                                clip_scale, beta1, beta2, inv_bc2, step_lr_w,
                                eps, wd_mul, do_wd) != 0) return -1;
        }
        /* Optional attention / DeltaNet-2 parameter tail, in exact layout
         * order (mirrors wubu_model_adamw_update). Skipping it left the
         * feature heads frozen on device. */
        const size_t ffn_end = tr->lo_w_down + tr->D * tr->F;
        if (ffn_end < tr->layer_stride) {
            size_t pos = ffn_end;
            if (tr->attn_on && pos == tr->lo_ln_attn) {
                if (wubu_cuda_adamw_seg(tr, active_grad, base + pos, tr->D,
                                        clip_scale, beta1, beta2, inv_bc2,
                                        step_lr, eps, 1.0, 0) != 0) return -1;
                pos += tr->D;
                const size_t attn_w_len = tr->lo_alpha_c_attn - pos;
                if (riem_mat) {
                    if (wubu_cuda_riem_adamw_rows(tr, active_grad, base + pos,
                                                  4u * tr->D, tr->D, c_attn,
                                                  lr * mup_width_scale, beta1,
                                                  beta2, inv_bc1, inv_bc2, eps,
                                                  ac.weight_decay, clip_scale,
                                                  riem_max_tn, riem_lr_exp,
                                                  riem_lr_floor) != 0)
                        return -1;
                } else if (wubu_cuda_adamw_seg(tr, active_grad, base + pos, attn_w_len,
                                        clip_scale, beta1, beta2, inv_bc2,
                                        step_lr_w, eps, wd_mul, do_wd) != 0)
                    return -1;
                pos = tr->lo_alpha_c_attn;
                if (wubu_cuda_adamw_seg(tr, active_grad, base + pos, 1u,
                                        clip_scale, beta1, beta2, inv_bc2,
                                        step_lr, eps, 1.0, 0) != 0) return -1;
                pos += 1u;
                if (wubu_cuda_adamw_seg(tr, active_grad, base + pos, tr->H,
                                        clip_scale, beta1, beta2, inv_bc2,
                                        step_lr, eps, 1.0, 0) != 0) return -1;
                pos += tr->H;
            }
            if (tr->delta_on && pos == tr->lo_delta_wk) {
                const size_t delta_end = tr->lo_delta_wo + tr->D * tr->delta_DR;
                if (wubu_cuda_adamw_seg(tr, active_grad, base + pos,
                                        delta_end - pos, clip_scale, beta1,
                                        beta2, inv_bc2, step_lr, eps, wd_mul,
                                        do_wd) != 0) return -1;
                pos = delta_end;
            }
            if (pos < tr->layer_stride &&
                wubu_cuda_adamw_seg(tr, active_grad, base + pos,
                                    tr->layer_stride - pos, clip_scale, beta1,
                                    beta2, inv_bc2, step_lr, eps, 1.0, 0) != 0)
                return -1;
        }
    }
    if (wubu_cuda_adamw_seg(tr, active_grad, tr->off_ln_f, tr->D,
                            clip_scale, beta1, beta2, inv_bc2, step_lr,
                            eps, 1.0, 0) != 0) return -1;
    if (!tr->geo_on && tr->ball_optimizer) {
        if (wubu_cuda_rsgd_ball_rows(tr, active_grad, tr->off_lm_w,
                                     tr->V, tr->D, tr->riem_c, lr, clip_scale,
                                     tr->ball_rsgd_momentum, ac.weight_decay,
                                     tr->ball_rsgd_max_grad_norm) != 0)
            return -1;
    } else if (!tr->geo_on && tr->riem_embed_adam) {
        if (wubu_cuda_riem_adamw_rows(tr, active_grad, tr->off_lm_w,
                                      tr->V, tr->D, tr->riem_c, lr,
                                      beta1, beta2, inv_bc1, inv_bc2, eps,
                                      ac.weight_decay, clip_scale, 0.0, 0.0,
                                      0.0) != 0)
            return -1;
    } else if (!tr->geo_on &&
               wubu_cuda_adamw_seg(tr, active_grad, tr->off_lm_w,
                                   tr->off_lm_b - tr->off_lm_w, clip_scale, beta1,
                                   beta2, inv_bc2, step_lr, eps, wd_mul, do_wd) != 0)
        return -1;
    if (wubu_cuda_adamw_seg(tr, active_grad, tr->off_lm_b,
                            tr->n_params - tr->off_lm_b, clip_scale, beta1,
                            beta2, inv_bc2, step_lr, eps, 1.0, 0) != 0)
        return -1;

    {
        unsigned int block = 64u;
        unsigned int grid = (unsigned int)((tr->L + block - 1u) / block);
        if (grid == 0u) grid = 1u;
        wubu_t_clamp_alpha_kernel<<<grid, block>>>(
            tr->d_params, tr->off_layers, tr->layer_stride, tr->lo_alpha_c,
            tr->L, -4.0f, 4.0f);
        if (cuda_launch_checked() != 0) return -1;
    }

    /* sigmaReparam spectral cap on live W_q/W_k (ALL DESIGNS ON whenever
     * attn_specnorm > 0). Projected after the optimizer step so the forward
     * and backward consume ordinary weights with exact gradients. */
    if (tr->attn_on && tr->attn_specnorm > 0.0 && tr->d_sn_scale && tr->d_sn_vec) {
        const int sn_it = (tr->attn_specnorm_iters > 0u)
                        ? (int)tr->attn_specnorm_iters : 8;
        float *sn_v = tr->d_sn_vec;
        float *sn_u = tr->d_sn_vec + tr->D;
        for (size_t l = 0; l < tr->L; l++) {
            const size_t base = tr->off_layers + l * tr->layer_stride;
            for (int kk = 0; kk < 2; kk++) {
                float *Wsn = tr->d_params + base
                           + ((kk == 0) ? tr->lo_w_q : tr->lo_w_k);
                float *scp = tr->d_sn_scale + l * 2u + (size_t)kk;
                wubu_t_specnorm_kernel<<<1u, 1u>>>(
                    Wsn, (int)tr->D, (int)tr->D, sn_it,
                    (float)tr->attn_specnorm,
                    0x9E3779B9u ^ (unsigned int)(l * 2u + (size_t)kk + 1u),
                    sn_v, sn_u, scp);
                if (cuda_launch_checked() != 0) return -1;
                const size_t n = (size_t)tr->D * (size_t)tr->D;
                const unsigned int blk = 256u;
                const unsigned int grd = (unsigned int)((n + blk - 1u) / blk);
                wubu_t_scale_matrix_kernel<<<grd, blk>>>(Wsn, n, scp);
                if (cuda_launch_checked() != 0) return -1;
            }
        }
    }

    /* Post-update loss is opt-in: it is a full extra forward over the batch.
     * The single-window API keeps it on; the batched training path requests it
     * only when the caller wants the post-update number. */
    double loss_after = 0.0, bn2_after = 0.0;
    if (tr->recompute_after) {
        for (size_t w0 = 0; w0 < n_windows; ) {
            size_t B = n_windows - w0;
            if (B > Bmax) B = Bmax;
            if (w0 + B < n_windows) {
                if (cudaMemcpy(tr->d_tok, tokens + w0 * window, B * window,
                               cudaMemcpyHostToDevice) != cudaSuccess) return -1;
                tr->h2d_bytes += (unsigned long long)(B * window);
            }
            if (wubu_cuda_entail_upload_pairs(tr, tokens, w0, T, B, window) != 0)
                return -1;
            if (cudaMemset(tr->d_scalar, 0, 4u * sizeof(double)) != cudaSuccess)
                return -1;
            if (wubu_cuda_trainer_forward(tr, T, B, w_conf) != 0) return -1;
            double loss_w = 0.0, bn2_w = 0.0;
            if (cudaMemcpy(&loss_w, tr->d_scalar, sizeof(double),
                           cudaMemcpyDeviceToHost) != cudaSuccess) return -1;
            if (cudaMemcpy(&bn2_w, tr->d_scalar + 1, sizeof(double),
                           cudaMemcpyDeviceToHost) != cudaSuccess) return -1;
            tr->d2h_bytes += 2u * sizeof(double);
            if (!isfinite(loss_w) || !isfinite(bn2_w)) return -2;
            loss_after += loss_w * ((double)B * inv_windows);
            if (bn2_w > bn2_after) bn2_after = bn2_w;
            w0 += B;
        }
    }

    if (cudaMemset(tr->d_scalar + 3, 0, sizeof(double)) != cudaSuccess) return -1;
    {
        unsigned int block = 256u;
        unsigned int grid = WUBU_CUDA_GRID(tr->n_params, block);
        if (grid > 65535u) grid = 65535u;
        wubu_t_nonfinite_count_kernel<<<grid, block>>>(
            tr->d_params, tr->n_params, tr->d_scalar + 3);
        if (cuda_launch_checked() != 0) return -1;
    }
    double bad_params = 0.0;
    if (cudaMemcpy(&bad_params, tr->d_scalar + 3, sizeof(double),
                   cudaMemcpyDeviceToHost) != cudaSuccess) return -1;
    tr->d2h_bytes += sizeof(double);

    out->seq_len = T;
    out->loss_before = loss_before;
    out->loss_after = loss_after;
    out->grad_norm = gnorm;
    out->max_bn2 = (bn2_before > bn2_after) ? bn2_before : bn2_after;
    out->finite = (bad_params == 0.0);
    out->decreased = tr->recompute_after ? (loss_after < loss_before) : false;

    tr->steps += 1u;
    tr->tokens += n_windows * T;
    tr->on_device = true;
    return 0;
}

extern "C" int wubu_cuda_trainer_step(WuBuGpuTrainer *tr, const uint8_t *tokens,
                                      size_t seq_len, double lr, double grad_clip,
                                      const WuBuAdamWConfig *adamw_cfg,
                                      WuBuGpuModelStepResult *out)
{
    /* The single-window entry point always reports the post-update loss. */
    if (!tr) return -1;
    int prev = tr->recompute_after;
    tr->recompute_after = 1;
    int rc = wubu_cuda_trainer_step_impl(tr, tokens, 1u, seq_len, lr, grad_clip,
                                         adamw_cfg, out);
    tr->recompute_after = prev;
    return rc;
}

extern "C" int wubu_cuda_trainer_set_after_loss(WuBuGpuTrainer *tr, int enabled)
{
    if (!tr) return -1;
    tr->recompute_after = (enabled != 0) ? 1 : 0;
    return 0;
}

/* Switch the VAE bottleneck between the training reparameterization (sample)
 * and the deterministic bottleneck mean z = mu used for eval/decode. */
extern "C" int wubu_cuda_trainer_set_ball_vae_eval_mean(WuBuGpuTrainer *tr,
                                                        int enabled)
{
    if (!tr) return -1;
    tr->ball_vae_eval_mean = (enabled != 0) ? 1 : 0;
    return 0;
}

extern "C" int wubu_cuda_trainer_set_conformal(WuBuGpuTrainer *tr, int conformal_lr,
                                               double conformal_lr_exp,
                                               int clip_boundary,
                                               double max_tangent_norm,
                                               double curvature,
                                               double conformal_lr_floor)
{
    if (!tr) return -1;
    if (!isfinite(conformal_lr_exp) || conformal_lr_exp < 0.0) return -1;
    if (!isfinite(max_tangent_norm) || max_tangent_norm < 0.0) return -1;
    if (!isfinite(curvature) || curvature < 0.0) return -1;
    if (!isfinite(conformal_lr_floor) || conformal_lr_floor < 0.0) return -1;
    tr->conformal_lr_on = conformal_lr ? 1 : 0;
    tr->conformal_lr_exp = conformal_lr_exp;
    tr->clip_boundary_on = clip_boundary ? 1 : 0;
    tr->clip_boundary_max = max_tangent_norm;
    tr->conformal_c = curvature;
    tr->conformal_lr_floor = conformal_lr_floor;
    return 0;
}

extern "C" int wubu_cuda_trainer_step_batch(WuBuGpuTrainer *tr,
                                            const uint8_t *tokens,
                                            size_t n_windows, size_t seq_len,
                                            double lr, double grad_clip,
                                            const WuBuAdamWConfig *adamw_cfg,
                                            WuBuGpuModelStepResult *out)
{
    return wubu_cuda_trainer_step_impl(tr, tokens, n_windows, seq_len, lr,
                                       grad_clip, adamw_cfg, out);
}

extern "C" int wubu_cuda_trainer_sync(WuBuGpuTrainer *tr, WuBuModel *m)
{
    if (!tr || !m || m->n_params != tr->n_params) return -1;
    if (cudaMemcpy(m->params, tr->d_params, tr->n_params * sizeof(float),
                   cudaMemcpyDeviceToHost) != cudaSuccess) return -1;
    if (m->opt_m && cudaMemcpy(m->opt_m, tr->d_m, tr->n_params * sizeof(float),
                               cudaMemcpyDeviceToHost) != cudaSuccess) return -1;
    if (m->opt_v && cudaMemcpy(m->opt_v, tr->d_v, tr->n_params * sizeof(float),
                               cudaMemcpyDeviceToHost) != cudaSuccess) return -1;
    if (tr->d_muon && m->opt_muon &&
        cudaMemcpy(m->opt_muon, tr->d_muon, tr->n_params * sizeof(float),
                   cudaMemcpyDeviceToHost) != cudaSuccess) return -1;
    m->step = tr->adam_step;
    m->tokens_seen = tr->base_tokens + tr->tokens;
    tr->d2h_bytes += 3ull * tr->n_params * sizeof(float);
    return 0;
}

/* Test/diagnostic hook: copy the device gradient of the last step so a probe
 * can compare per-segment gradients against the CPU reference before the
 * post-update forward overwrites the next step. */
extern "C" int wubu_cuda_trainer_copy_grad(WuBuGpuTrainer *tr, float *out, size_t n)
{
    if (!tr || !out) return -1;
    if (n > tr->n_params) n = tr->n_params;
    if (cudaMemcpy(out, tr->d_grad, n * sizeof(float),
                   cudaMemcpyDeviceToHost) != cudaSuccess) return -1;
    tr->d2h_bytes += n * sizeof(float);
    return 0;
}

extern "C" int wubu_cuda_trainer_stats(const WuBuGpuTrainer *tr, WuBuGpuTrainStats *out)
{
    if (!tr || !out) return -1;
    memset(out, 0, sizeof(*out));
    out->steps = tr->steps;
    out->tokens = tr->tokens;
    out->h2d_bytes = tr->h2d_bytes;
    out->d2h_bytes = tr->d2h_bytes;
    out->device_bytes = tr->device_bytes;
    out->on_device = tr->on_device;
    if (tr->d_attn_ent && tr->H > 0u) {
        double *host = (double *)malloc(5u * tr->H * sizeof(double));
        if (host && cudaMemcpy(host, tr->d_attn_ent,
                               5u * tr->H * sizeof(double),
                               cudaMemcpyDeviceToHost) == cudaSuccess) {
            double sum_h = 0.0, sum_f = 0.0, coll = 0.0, rowsum = 0.0;
            for (size_t h = 0; h < tr->H; h++) {
                sum_h += host[h * 5u + 0u];
                sum_f += host[h * 5u + 1u];
                coll  += host[h * 5u + 2u];
                rowsum += host[h * 5u + 3u];
            }
            out->attn_collapse_rows = (uint64_t)(coll + 0.5);
            out->attn_entropy = (rowsum > 0.0) ? (sum_h / rowsum) : 0.0;
            out->attn_frob_uniformity = (rowsum > 0.0) ? (sum_f / rowsum) : 0.0;
            if (tr->H <= WUBU_BALL_ATTN_MAX_HEADS) {
                double min_head = 0.0;
                bool min_valid = false;
                for (size_t h = 0; h < tr->H; h++) {
                    double rows_h = host[h * 5u + 3u];
                    double hm = (rows_h > 0.0) ? (host[h * 5u + 0u] / rows_h) : 0.0;
                    out->attn_entropy_per_head[h] = hm;
                    if (rows_h > 0.0 && (!min_valid || hm < min_head)) {
                        min_head = hm;
                        min_valid = true;
                    }
                }
                out->attn_entropy_heads = (uint32_t)tr->H;
                out->attn_entropy_min_head = min_valid ? min_head : 0.0;
            }
        }
        free(host);
    }
    return 0;
}

extern "C" void wubu_cuda_trainer_destroy(WuBuGpuTrainer *tr)
{
    if (!tr) return;
    if (tr->d_params) cudaFree(tr->d_params);
    if (tr->d_grad) cudaFree(tr->d_grad);
    if (tr->d_grad_acc) cudaFree(tr->d_grad_acc);
    if (tr->d_m) cudaFree(tr->d_m);
    if (tr->d_v) cudaFree(tr->d_v);
    if (tr->d_tok) cudaFree(tr->d_tok);
    if (tr->d_tmask) cudaFree(tr->d_tmask);
    if (tr->d_muon) cudaFree(tr->d_muon);
    if (tr->d_ns_scratch) cudaFree(tr->d_ns_scratch);
    if (tr->d_attn_scr) cudaFree(tr->d_attn_scr);
    if (tr->d_attn_dbl) cudaFree(tr->d_attn_dbl);
    if (tr->d_attn_ent) cudaFree(tr->d_attn_ent);
    if (tr->d_sn_scale) cudaFree(tr->d_sn_scale);
    if (tr->d_sn_vec) cudaFree(tr->d_sn_vec);
    if (tr->d_delta_scr) cudaFree(tr->d_delta_scr);
    if (tr->d_delta_dbl) cudaFree(tr->d_delta_dbl);
    if (tr->d_ssm_hstate) cudaFree(tr->d_ssm_hstate);
    if (tr->d_ssm_clip) cudaFree(tr->d_ssm_clip);
    if (tr->d_ssm_dy) cudaFree(tr->d_ssm_dy);
    if (tr->d_ch) cudaFree(tr->d_ch);
    if (tr->d_scalar) cudaFree(tr->d_scalar);
    if (tr->d_entail_dxf) cudaFree(tr->d_entail_dxf);
    if (tr->d_entail_pairs) cudaFree(tr->d_entail_pairs);
    if (tr->d_entail_npairs) cudaFree(tr->d_entail_npairs);
    if (tr->d_x) cudaFree(tr->d_x);
    if (tr->d_nest_pre) cudaFree(tr->d_nest_pre);
    if (tr->d_bn_pre) cudaFree(tr->d_bn_pre);
    free(tr);
}

/* ---- Hyperbolic KV cache single-token decode --------------------------- */
/* softmax(-d_c(q,k)/tau) over the retained on-ball slots, then the exact
 * weighted gyromidpoint (Einstein midpoint) of the cached values.  Mirrors
 * wubu_hyp_kv_attend_dense() on the host. */
#define WUBU_HYP_KV_MAX_DH 128

__global__ void wubu_hyp_kv_attend_kernel(
    const float *q, const float *k, const float *v, float *out, float *out_bn2,
    size_t n_slots, size_t H, size_t DH, float c, float tau, float eps)
{
    size_t h = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (h >= H || DH > WUBU_HYP_KV_MAX_DH || n_slots == 0u) return;
    const float cc = (c > 0.0f) ? c : 1e-6f;
    const float inv_sqrt_c = 1.0f / sqrtf(cc);
    float qd[WUBU_HYP_KV_MAX_DH];
    float qn2 = 0.0f;
    for (size_t j = 0; j < DH; j++) {
        qd[j] = q[h * DH + j];
        qn2 += qd[j] * qd[j];
    }
    float mx = -1e30f;
    for (size_t i = 0; i < n_slots; i++) {
        const float *kh = k + (i * H + h) * DH;
        float kn2 = 0.0f, d2 = 0.0f;
        for (size_t j = 0; j < DH; j++) {
            float kv = kh[j];
            float df = qd[j] - kv;
            kn2 += kv * kv;
            d2 += df * df;
        }
        float dn = (1.0f - cc * qn2) * (1.0f - cc * kn2);
        if (dn < eps) dn = eps;
        float arg = 1.0f + 2.0f * cc * d2 / dn;
        if (arg < 1.0f) arg = 1.0f;
        float dist = logf(arg + sqrtf(arg * arg - 1.0f)) * inv_sqrt_c;
        float s = -dist / tau;
        if (s > mx) mx = s;
    }
    float num[WUBU_HYP_KV_MAX_DH];
    for (size_t j = 0; j < DH; j++) num[j] = 0.0f;
    float z = 0.0f, den = 0.0f;
    for (size_t i = 0; i < n_slots; i++) {
        const float *kh = k + (i * H + h) * DH;
        const float *vh = v + (i * H + h) * DH;
        float kn2 = 0.0f, d2 = 0.0f, vn2 = 0.0f;
        for (size_t j = 0; j < DH; j++) {
            float kv = kh[j];
            float df = qd[j] - kv;
            kn2 += kv * kv;
            d2 += df * df;
            vn2 += vh[j] * vh[j];
        }
        float dn = (1.0f - cc * qn2) * (1.0f - cc * kn2);
        if (dn < eps) dn = eps;
        float arg = 1.0f + 2.0f * cc * d2 / dn;
        if (arg < 1.0f) arg = 1.0f;
        float dist = logf(arg + sqrtf(arg * arg - 1.0f)) * inv_sqrt_c;
        float w = expf(-dist / tau - mx);
        z += w;
        float inside = 1.0f - cc * vn2;
        if (inside < eps) inside = eps;
        float gamma = 2.0f / inside;
        for (size_t j = 0; j < DH; j++) num[j] += w * gamma * vh[j];
        den += w * (gamma - 1.0f);
    }
    if (!(z > 0.0f)) z = 1.0f;
    for (size_t j = 0; j < DH; j++) num[j] /= z;
    den /= z;
    if (!(fabsf(den) > 1e-15f)) den = 1e-15f;
    float m2 = 0.0f;
    for (size_t j = 0; j < DH; j++) {
        num[j] /= den;
        m2 += num[j] * num[j];
    }
    float disc = 1.0f - cc * m2;
    if (disc < eps) disc = eps;
    float sc = 1.0f / (1.0f + sqrtf(disc));
    float bn2 = 0.0f;
    for (size_t j = 0; j < DH; j++) {
        float o = num[j] * sc;
        out[h * DH + j] = o;
        bn2 += o * o;
    }
    out_bn2[h] = cc * bn2;
}

extern "C" int wubu_cuda_hyp_kv_attend_f32(const float *q, const float *k,
                                           const float *v, size_t n_slots,
                                           size_t n_heads, size_t d_head,
                                           float curvature, float tau,
                                           float *out, float *out_bn2)
{
    if (!q || !k || !v || !out || n_slots == 0u || n_heads == 0u || d_head == 0u) {
        return -1;
    }
    if (d_head > WUBU_HYP_KV_MAX_DH) return -1;
    if (!(curvature > 0.0f) || !(tau > 0.0f)) return -1;
    const size_t q_elems = n_heads * d_head;
    const size_t kv_elems = n_slots * n_heads * d_head;
    float *d_q = nullptr, *d_k = nullptr, *d_v = nullptr;
    float *d_o = nullptr, *d_b = nullptr;
    int rc = -1;
    if (cuda_alloc_h2d(&d_q, q, q_elems) != 0) goto cleanup;
    if (cuda_alloc_h2d(&d_k, k, kv_elems) != 0) goto cleanup;
    if (cuda_alloc_h2d(&d_v, v, kv_elems) != 0) goto cleanup;
    if (cudaMalloc(&d_o, q_elems * sizeof(float)) != cudaSuccess) goto cleanup;
    if (cudaMalloc(&d_b, n_heads * sizeof(float)) != cudaSuccess) goto cleanup;
    {
        int threads = 128;
        int blocks = (int)((n_heads + (size_t)threads - 1u) / (size_t)threads);
        wubu_hyp_kv_attend_kernel<<<(unsigned int)blocks, (unsigned int)threads>>>(
            d_q, d_k, d_v, d_o, d_b, n_slots, n_heads, d_head, curvature, tau, 1e-6f);
    }
    if (cuda_launch_checked() != 0) goto cleanup;
    if (cuda_sync_checked() != 0) goto cleanup;
    if (cuda_copy_d2h(out, d_o, q_elems) != 0) goto cleanup;
    if (out_bn2 && cuda_copy_d2h(out_bn2, d_b, n_heads) != 0) goto cleanup;
    rc = 0;
cleanup:
    if (d_q) cudaFree(d_q);
    if (d_k) cudaFree(d_k);
    if (d_v) cudaFree(d_v);
    if (d_o) cudaFree(d_o);
    if (d_b) cudaFree(d_b);
    return rc;
}




/* ------------------------------------------------------------------------- */
/* WuBu ST-NEST: dual-nested spatio-temporal nest level kernels              */
/* ------------------------------------------------------------------------- */
/* Level transition of the WuBu-S / WuBu-T stacks. One thread owns one row of
 * tangent vectors; the row dimension is bounded by WUBU_ST_DMAX and all math is
 * done in double before the float write-back, matching the C11 reference in
 * src/wubu_st_nest.c (CPU parity is checked by the lane parity test).
 * The scalar geometry parameters (log-curvature, log-scale, spread) receive
 * finite-difference gradients inside the kernel; the vector parameters
 * (descriptor, tangential flow, boundary sub-manifolds) are analytic. */

#define WUBU_ST_DMAX 64
#define WUBU_ST_BMAX 8

static __device__ double st_dev_softplus(double x)
{
    if (x > 30.0) return x;
    if (x < -30.0) return exp(x);
    return log1p(exp(x));
}

static __device__ double st_dev_sigm(double x)
{
    if (x >= 0.0) { double e = exp(-x); return 1.0 / (1.0 + e); }
    double e = exp(x);
    return e / (1.0 + e);
}

static __device__ void st_dev_mobius(double c, const double *u, const double *v,
                                     double *o, int n)
{
    double uu = 0.0, vv = 0.0, uv = 0.0;
    for (int i = 0; i < n; i++) {
        uu += u[i] * u[i];
        vv += v[i] * v[i];
        uv += u[i] * v[i];
    }
    double A = 1.0 + 2.0 * c * uv + c * vv;
    double B = 1.0 - c * uu;
    double D = 1.0 + 2.0 * c * uv + c * c * uu * vv;
    if (D < 1e-12) D = 1e-12;
    double inv = 1.0 / D;
    for (int i = 0; i < n; i++) o[i] = (A * u[i] + B * v[i]) * inv;
}

static __device__ void st_dev_mobius_bwd(double c, const double *u, const double *v,
                                         const double *dy, double *du, double *dv,
                                         int n)
{
    double uu = 0.0, vv = 0.0, uv = 0.0;
    for (int i = 0; i < n; i++) {
        uu += u[i] * u[i];
        vv += v[i] * v[i];
        uv += u[i] * v[i];
    }
    double A = 1.0 + 2.0 * c * uv + c * vv;
    double B = 1.0 - c * uu;
    double D = 1.0 + 2.0 * c * uv + c * c * uu * vv;
    if (D < 1e-12) D = 1e-12;
    double invD = 1.0 / D;
    double gu = 0.0, gv = 0.0, gy = 0.0;
    for (int i = 0; i < n; i++) {
        double gi = dy[i] * invD;
        double yi = (A * u[i] + B * v[i]) * invD;
        gu += gi * u[i];
        gv += gi * v[i];
        gy += gi * yi;
    }
    double dA = gu, dB = gv, dD = -gy;
    double duu = -c * dB + c * c * vv * dD;
    double dvv = c * dA + c * c * uu * dD;
    double duv = 2.0 * c * dA + 2.0 * c * dD;
    for (int i = 0; i < n; i++) {
        double gi = dy[i] * invD;
        du[i] = A * gi + 2.0 * duu * u[i] + duv * v[i];
        dv[i] = B * gi + 2.0 * dvv * v[i] + duv * u[i];
    }
}

static __device__ double st_dev_dist(double c, const double *x, const double *y,
                                     int n)
{
    double d2 = 0.0, xx = 0.0, yy = 0.0;
    for (int i = 0; i < n; i++) {
        double a = x[i], b = y[i], d = a - b;
        xx += a * a;
        yy += b * b;
        d2 += d * d;
    }
    if (!(c > 0.0)) return sqrt(d2);
    double A = 1.0 - c * xx;
    double B = 1.0 - c * yy;
    if (A < 1e-12) A = 1e-12;
    if (B < 1e-12) B = 1e-12;
    double delta = 2.0 * c * d2 / (A * B);
    if (delta < 0.0) delta = 0.0;
    return 2.0 * asinh(sqrt(0.5 * delta)) / sqrt(c);
}

static __device__ void st_dev_dist_bwd(double c, const double *x, const double *y,
                                       double dd, double *gx, double *gy, int n)
{
    for (int i = 0; i < n; i++) { gx[i] = 0.0; gy[i] = 0.0; }
    if (!(c > 0.0)) {
        double r2 = 0.0;
        for (int i = 0; i < n; i++) { double d = x[i] - y[i]; r2 += d * d; }
        double r = sqrt(r2);
        if (r < 1e-12) return;
        for (int i = 0; i < n; i++) {
            double g = dd * (x[i] - y[i]) / r;
            gx[i] = g;
            gy[i] = -g;
        }
        return;
    }
    double nx[WUBU_ST_DMAX], z[WUBU_ST_DMAX];
    double dneg[WUBU_ST_DMAX], gyb[WUBU_ST_DMAX], gz[WUBU_ST_DMAX];
    for (int i = 0; i < n; i++) nx[i] = -x[i];
    st_dev_mobius(c, nx, y, z, n);
    double r2 = 0.0;
    for (int i = 0; i < n; i++) r2 += z[i] * z[i];
    double r = sqrt(r2);
    if (r < 1e-12) return;
    double den = 1.0 - c * r2;
    if (den < 1e-12) den = 1e-12;
    for (int i = 0; i < n; i++) gz[i] = dd * 2.0 * z[i] / (r * den);
    st_dev_mobius_bwd(c, nx, y, gz, dneg, gyb, n);
    for (int i = 0; i < n; i++) { gx[i] = -dneg[i]; gy[i] = gyb[i]; }
}

typedef struct {
    double p[WUBU_ST_DMAX];
    double B[WUBU_ST_BMAX * WUBU_ST_DMAX];
    double e[WUBU_ST_BMAX * WUBU_ST_DMAX];
    double d[WUBU_ST_BMAX];
    double w[WUBU_ST_BMAX];
    double m[WUBU_ST_DMAX];
    double o[WUBU_ST_DMAX];
    double c;
    double scale;
    double sigma;
} st_dev_row;

static __device__ void st_dev_row_fwd(const float *pr, int bnd_off, int n, int K,
                                      int euclid, const double *u, st_dev_row *r)
{
    const double logc = (double)pr[0];
    const double logs = (double)pr[1];
    const double spread = (double)pr[2];
    r->c = euclid ? 0.0 : st_dev_softplus(logc) + 1e-6;
    double lc = logs < -8.0 ? -8.0 : (logs > 8.0 ? 8.0 : logs);
    r->scale = exp(lc);
    r->sigma = st_dev_softplus(spread) + 1e-6;
    double su[WUBU_ST_DMAX];
    for (int i = 0; i < n; i++) su[i] = r->scale * u[i];
    if (!euclid) wubu_kmath_expmap0_f64(r->c, su, r->p, (size_t)n);
    else for (int i = 0; i < n; i++) r->p[i] = su[i];
    for (int k = 0; k < K; k++) {
        double bk[WUBU_ST_DMAX];
        for (int i = 0; i < n; i++)
            bk[i] = (double)pr[bnd_off + k * n + i];
        double *B = r->B + (size_t)k * n;
        double *e = r->e + (size_t)k * n;
        if (!euclid) {
            wubu_kmath_expmap0_f64(r->c, bk, B, (size_t)n);
            double negb[WUBU_ST_DMAX], z[WUBU_ST_DMAX];
            for (int i = 0; i < n; i++) negb[i] = -B[i];
            st_dev_mobius(r->c, r->p, negb, z, n);
            wubu_kmath_logmap0_f64(r->c, z, e, (size_t)n);
            r->d[k] = st_dev_dist(r->c, r->p, B, n);
        } else {
            double n2 = 0.0;
            for (int i = 0; i < n; i++) {
                B[i] = bk[i];
                e[i] = r->p[i] - B[i];
                n2 += e[i] * e[i];
            }
            r->d[k] = sqrt(n2);
        }
    }
    double zmax = -1e300;
    for (int k = 0; k < K; k++) {
        double z = -r->sigma * r->d[k];
        if (z > zmax) zmax = z;
    }
    double zs = 0.0;
    for (int k = 0; k < K; k++) {
        r->w[k] = exp(-r->sigma * r->d[k] - zmax);
        zs += r->w[k];
    }
    for (int k = 0; k < K; k++) r->w[k] /= zs;
    for (int i = 0; i < n; i++) {
        double agg = 0.0;
        for (int k = 0; k < K; k++) agg += r->w[k] * r->e[(size_t)k * n + i];
        r->m[i] = u[i] + agg + (double)pr[3 + i];
    }
    const float *flow = pr + 3 + n;
    for (int i = 0; i < n; i++) {
        double f = 0.0;
        for (int j = 0; j < n; j++) f += (double)flow[(size_t)i * n + j] * r->m[j];
        r->o[i] = r->m[i] + f;
    }
}

static __device__ double st_dev_row_loss(const float *pr, int bnd_off, int n,
                                         int K, int euclid, const double *u,
                                         const double *dout)
{
    st_dev_row r;
    st_dev_row_fwd(pr, bnd_off, n, K, euclid, u, &r);
    double L = 0.0;
    for (int i = 0; i < n; i++) L += dout[i] * r.o[i];
    return L;
}

__global__ void wubu_st_nest_level_fwd_kernel(const float *pr, int bnd_off,
                                              int n, int K, int euclid,
                                              int rows, const float *u,
                                              float *out)
{
    int row = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (row >= rows) return;
    double uv[WUBU_ST_DMAX];
    for (int i = 0; i < n; i++) uv[i] = (double)u[(size_t)row * n + i];
    st_dev_row r;
    st_dev_row_fwd(pr, bnd_off, n, K, euclid, uv, &r);
    for (int i = 0; i < n; i++) out[(size_t)row * n + i] = (float)r.o[i];
}

__global__ void wubu_st_nest_level_bwd_kernel(const float *pr, int bnd_off,
                                              int n, int K, int euclid,
                                              int rows, const float *u,
                                              const float *dout, float *du,
                                              float *dparams)
{
    int row = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (row >= rows) return;
    double uv[WUBU_ST_DMAX], dv[WUBU_ST_DMAX], dagg[WUBU_ST_DMAX];
    double dp[WUBU_ST_DMAX];
    for (int i = 0; i < n; i++) {
        uv[i] = (double)u[(size_t)row * n + i];
        dv[i] = (double)dout[(size_t)row * n + i];
    }
    st_dev_row r;
    st_dev_row_fwd(pr, bnd_off, n, K, euclid, uv, &r);
    const float *flow = pr + 3 + n;
    double du_acc[WUBU_ST_DMAX];
    for (int i = 0; i < n; i++) {
        double acc = dv[i];
        for (int j = 0; j < n; j++)
            acc += (double)flow[(size_t)j * n + i] * dv[j];
        dagg[i] = acc;
        du_acc[i] = acc;
        dp[i] = 0.0;
        atomicAdd(&dparams[3 + i], (float)acc);
    }
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            atomicAdd(&dparams[3 + n + (size_t)i * n + j],
                      (float)(dv[i] * r.m[j]));

    double de[WUBU_ST_BMAX * WUBU_ST_DMAX];
    double dw[WUBU_ST_BMAX], dd[WUBU_ST_BMAX];
    double dws = 0.0;
    for (int k = 0; k < K; k++) {
        double acc = 0.0;
        for (int i = 0; i < n; i++) {
            de[(size_t)k * n + i] = r.w[k] * dagg[i];
            acc += dagg[i] * r.e[(size_t)k * n + i];
        }
        dw[k] = acc;
        dws += r.w[k] * acc;
    }
    for (int k = 0; k < K; k++) {
        double dz = r.w[k] * (dw[k] - dws);
        dd[k] = -r.sigma * dz;
    }

    for (int k = 0; k < K; k++) {
        double *B = r.B + (size_t)k * n;
        const double *e = r.e + (size_t)k * n;
        double dB[WUBU_ST_DMAX], dbnd[WUBU_ST_DMAX];
        double gp[WUBU_ST_DMAX], gB[WUBU_ST_DMAX];
        for (int i = 0; i < n; i++) { dB[i] = 0.0; dbnd[i] = 0.0; }
        if (!euclid) {
            st_dev_dist_bwd(r.c, r.p, B, dd[k], gp, gB, n);
            double z[WUBU_ST_DMAX], negb[WUBU_ST_DMAX], ddiff[WUBU_ST_DMAX];
            for (int i = 0; i < n; i++) negb[i] = -B[i];
            st_dev_mobius(r.c, r.p, negb, z, n);
            double dc_unused = 0.0;
            wubu_kmath_logmap0_bwd_f64(r.c, z, de + (size_t)k * n, ddiff,
                                       &dc_unused, (size_t)n);
            double dpu[WUBU_ST_DMAX], dneg[WUBU_ST_DMAX];
            st_dev_mobius_bwd(r.c, r.p, negb, ddiff, dpu, dneg, n);
            for (int i = 0; i < n; i++) {
                dp[i] += gp[i] + dpu[i];
                dB[i] = gB[i] - dneg[i];
            }
            double dcb = 0.0;
            double bk[WUBU_ST_DMAX];
            for (int i = 0; i < n; i++)
                bk[i] = (double)pr[bnd_off + k * n + i];
            wubu_kmath_expmap0_bwd_f64(r.c, bk, dB, dbnd, &dcb, (size_t)n);
        } else {
            double inv = (r.d[k] > 1e-12) ? 1.0 / r.d[k] : 0.0;
            for (int i = 0; i < n; i++) {
                const double g = de[(size_t)k * n + i] + dd[k] * e[i] * inv;
                dp[i] += g;
                dbnd[i] = -g;
            }
        }
        for (int i = 0; i < n; i++)
            atomicAdd(&dparams[bnd_off + (size_t)k * n + i], (float)dbnd[i]);
    }

    double dscale = 0.0;
    double dsu[WUBU_ST_DMAX];
    if (!euclid) {
        double su[WUBU_ST_DMAX];
        for (int i = 0; i < n; i++) su[i] = r.scale * uv[i];
        double dc_unused = 0.0;
        wubu_kmath_expmap0_bwd_f64(r.c, su, dp, dsu, &dc_unused, (size_t)n);
    } else {
        for (int i = 0; i < n; i++) dsu[i] = dp[i];
    }
    for (int i = 0; i < n; i++) {
        du_acc[i] += r.scale * dsu[i];
        dscale += dsu[i] * uv[i];
        du[(size_t)row * n + i] = (float)du_acc[i];
    }
    atomicAdd(&dparams[1], (float)(dscale * r.scale));

    /* Scalar geometry parameters: central finite differences on the row. */
    const double h = 1e-4;
    {
        float tmp = pr[0];
        float *prw = (float *)pr;
        prw[0] = (float)((double)tmp + h);
        double Lp = st_dev_row_loss(prw, bnd_off, n, K, euclid, uv, dv);
        prw[0] = (float)((double)tmp - h);
        double Lm = st_dev_row_loss(prw, bnd_off, n, K, euclid, uv, dv);
        prw[0] = tmp;
        if (!euclid) atomicAdd(&dparams[0], (float)((Lp - Lm) / (2.0 * h)));
    }
    {
        float tmp = pr[2];
        float *prw = (float *)pr;
        prw[2] = (float)((double)tmp + h);
        double Lp = st_dev_row_loss(prw, bnd_off, n, K, euclid, uv, dv);
        prw[2] = (float)((double)tmp - h);
        double Lm = st_dev_row_loss(prw, bnd_off, n, K, euclid, uv, dv);
        prw[2] = tmp;
        atomicAdd(&dparams[2], (float)((Lp - Lm) / (2.0 * h)));
    }
    (void)st_dev_sigm;
}

extern "C" int wubu_cuda_st_nest_level_fwd_f32(int rows, int dim, int n_bound,
                                               int euclid, int bnd_off,
                                               const float *params,
                                               size_t params_len,
                                               const float *u, float *out)
{
    if (!params || !u || !out || rows <= 0 || dim <= 0 || n_bound <= 0) return -1;
    if (dim > (int)WUBU_ST_DMAX || n_bound > (int)WUBU_ST_BMAX) return -1;
    if (bnd_off < 0 || (size_t)bnd_off + (size_t)n_bound * (size_t)dim > params_len)
        return -1;
    const size_t n_io = (size_t)rows * (size_t)dim;
    float *d_par = nullptr, *d_u = nullptr, *d_o = nullptr;
    int rc = -1;
    if (cuda_alloc_h2d(&d_par, params, params_len) != 0) goto cleanup;
    if (cuda_alloc_h2d(&d_u, u, n_io) != 0) goto cleanup;
    if (cudaMalloc((void **)&d_o, n_io * sizeof(float)) != cudaSuccess) goto cleanup;
    {
        unsigned int block = 64u;
        unsigned int grid = (unsigned int)((rows + (int)block - 1) / (int)block);
        wubu_st_nest_level_fwd_kernel<<<grid, block>>>(
            d_par, bnd_off, dim, n_bound, euclid, rows, d_u, d_o);
    }
    if (cuda_launch_checked() != 0) goto cleanup;
    if (cuda_sync_checked() != 0) goto cleanup;
    if (cuda_copy_d2h(out, d_o, n_io) != 0) goto cleanup;
    rc = 0;
cleanup:
    if (d_par) cudaFree(d_par);
    if (d_u) cudaFree(d_u);
    if (d_o) cudaFree(d_o);
    return rc;
}

extern "C" int wubu_cuda_st_nest_level_bwd_f32(int rows, int dim, int n_bound,
                                               int euclid, int bnd_off,
                                               const float *params,
                                               size_t params_len,
                                               const float *u, const float *dout,
                                               float *du, float *dparams)
{
    if (!params || !u || !dout || !du || !dparams) return -1;
    if (rows <= 0 || dim <= 0 || n_bound <= 0) return -1;
    if (dim > (int)WUBU_ST_DMAX || n_bound > (int)WUBU_ST_BMAX) return -1;
    if (bnd_off < 0 || (size_t)bnd_off + (size_t)n_bound * (size_t)dim > params_len)
        return -1;
    const size_t n_io = (size_t)rows * (size_t)dim;
    float *d_par = nullptr, *d_u = nullptr, *d_do = nullptr, *d_du = nullptr;
    float *d_gp = nullptr;
    int rc = -1;
    if (cuda_alloc_h2d(&d_par, params, params_len) != 0) goto cleanup;
    if (cuda_alloc_h2d(&d_u, u, n_io) != 0) goto cleanup;
    if (cuda_alloc_h2d(&d_do, dout, n_io) != 0) goto cleanup;
    if (cudaMalloc((void **)&d_du, n_io * sizeof(float)) != cudaSuccess) goto cleanup;
    if (cudaMalloc((void **)&d_gp, params_len * sizeof(float)) != cudaSuccess) goto cleanup;
    if (cudaMemset(d_gp, 0, params_len * sizeof(float)) != cudaSuccess) goto cleanup;
    {
        unsigned int block = 64u;
        unsigned int grid = (unsigned int)((rows + (int)block - 1) / (int)block);
        wubu_st_nest_level_bwd_kernel<<<grid, block>>>(
            d_par, bnd_off, dim, n_bound, euclid, rows, d_u, d_do, d_du, d_gp);
    }
    if (cuda_launch_checked() != 0) goto cleanup;
    if (cuda_sync_checked() != 0) goto cleanup;
    if (cuda_copy_d2h(du, d_du, n_io) != 0) goto cleanup;
    if (cuda_copy_d2h(dparams, d_gp, params_len) != 0) goto cleanup;
    rc = 0;
cleanup:
    if (d_par) cudaFree(d_par);
    if (d_u) cudaFree(d_u);
    if (d_do) cudaFree(d_do);
    if (d_du) cudaFree(d_du);
    if (d_gp) cudaFree(d_gp);
    return rc;
}
