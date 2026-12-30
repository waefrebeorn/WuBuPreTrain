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

#include "wubu_gpu_backend.h"
#include "wubu_gpu_kernel_math.h"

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

/* --- embedding lookup ----------------------------------------------------- */
__global__ void wubu_t_embed_kernel(const float *d_emb, const uint8_t *d_tok,
                                    float *d_x, size_t T, size_t D)
{
    size_t total = T * D;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total; idx += (size_t)gridDim.x * blockDim.x) {
        size_t t = idx / D;
        size_t j = idx % D;
        d_x[idx] = d_emb[(size_t)d_tok[t] * D + j];
    }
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
                                          size_t T, size_t D)
{
    size_t total = T * D;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total; idx += (size_t)gridDim.x * blockDim.x) {
        size_t t = idx / D;
        size_t j = idx % D;
        double z = (double)cb[j];
        const float *wj = cw + j * 4u;
        z += (double)wj[0] * (double)xn1[t * D + j];
        if (t >= 1u) z += (double)wj[1] * (double)xn1[(t - 1u) * D + j];
        if (t >= 2u) z += (double)wj[2] * (double)xn1[(t - 2u) * D + j];
        if (t >= 3u) z += (double)wj[3] * (double)xn1[(t - 3u) * D + j];
        float zf = (float)z;
        cz[idx] = zf;
        xc[idx] = (float)((double)xn1[idx] + (double)zf * wubu_t_sigmoid((double)zf));
    }
}

__global__ void wubu_t_conv1d_silu_bwd_kernel(const float *xn1, const float *cw,
                                              const float *cz, const float *dxc,
                                              float *dxn1, float *dcw, float *dcb,
                                              size_t T, size_t D)
{
    size_t total = T * D;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total; idx += (size_t)gridDim.x * blockDim.x) {
        size_t t = idx / D;
        size_t j = idx % D;
        double d = (double)dxc[idx];
        atomicAdd(&dxn1[idx], (float)d);
        double z = (double)cz[idx];
        double sg = wubu_t_sigmoid(z);
        double dzv = d * (sg + z * sg * (1.0 - sg));
        atomicAdd(&dcb[j], (float)dzv);
        const float *wj = cw + j * 4u;
        float *gwj = dcw + j * 4u;
        for (size_t k = 0; k < 4u && k <= t; k++) {
            size_t tk = t - k;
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

/* --- RoPE (forward and inverse) ------------------------------------------ */
__global__ void wubu_t_rope_kernel(float *u, size_t T, size_t H, size_t DH,
                                   float rope_base, float ctx_scale, int inverse)
{
    size_t half = DH / 2u;
    if (half == 0u) return;
    size_t total = T * H * half;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total; idx += (size_t)gridDim.x * blockDim.x) {
        size_t j = idx % half;
        size_t h = (idx / half) % H;
        size_t t = idx / (H * half);
        double scale = (ctx_scale > 0.0f) ? (double)ctx_scale : 1.0;
        double base_freq = pow((double)rope_base, -2.0 * (double)j / (double)DH);
        double freq = base_freq / scale;
        double theta = (double)t * freq;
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
                                       double c, double ball_limit,
                                       double tangent_beta, double w_conf)
{
    const size_t hd = blockIdx.x;
    if (hd >= H || threadIdx.x != 0) return;
    const size_t base = hd * DH;
    const size_t D = H * DH;
    const double inv_dh = 1.0 / (double)DH;
    const double sqrt_c = sqrt(c);
    double prev[WUBU_TRAIN_MAX_DH];
    for (size_t j = 0; j < DH; j++) prev[j] = 0.0;
    double conf = 0.0;
    double max_bn2 = 0.0;

    for (size_t t = 0; t < T; t++) {
        const float *at = a + t * D + base;
        const float *ut = u + t * D + base;
        float *ht = h + t * D + base;
        float *yt = y + t * D + base;

        double r_sum = 0.0, u_n2 = 0.0, pn2 = 0.0;
        for (size_t j = 0; j < DH; j++) {
            double aj = (double)at[j];
            double uj = (double)ut[j];
            r_sum += aj;
            u_n2 += uj * uj;
            pn2 += prev[j] * prev[j];
        }
        const double r = r_sum * inv_dh;
        const bool uses_prev = (t > 0u && pn2 > 0.0);
        double lam = 0.0;
        if (uses_prev) {
            double s = sqrt_c * sqrt(pn2);
            if (s > 1.0 - 1e-7) s = 1.0 - 1e-7;
            lam = (s >= 1e-6) ? (tanh(r * atanh(s)) / s)
                              : (r + (r * (1.0 - r * r) / 3.0) * (s * s));
        }
        const double inv_us = 1.0 / sqrt(1.0 + c * tangent_beta * u_n2);
        const double one_m_r = 1.0 - r;
        double p_vec[WUBU_TRAIN_MAX_DH];
        double q_vec[WUBU_TRAIN_MAX_DH];
        double w_n2 = 0.0;
        for (size_t j = 0; j < DH; j++) {
            p_vec[j] = uses_prev ? lam * prev[j] : 0.0;
            double wj = one_m_r * ((double)ut[j] * inv_us);
            q_vec[j] = wj;
            w_n2 += wj * wj;
        }
        if (w_n2 >= 1e-24) {
            double sn = sqrt_c * sqrt(w_n2);
            double factor = tanh(sn) / sn;
            for (size_t j = 0; j < DH; j++) q_vec[j] *= factor;
        }
        double uu = 0.0, vv = 0.0, uv = 0.0;
        for (size_t j = 0; j < DH; j++) {
            uu += p_vec[j] * p_vec[j];
            vv += q_vec[j] * q_vec[j];
            uv += p_vec[j] * q_vec[j];
        }
        double A = 1.0 + 2.0 * c * uv + c * vv;
        double B = 1.0 - c * uu;
        double Dm = 1.0 + 2.0 * c * uv + c * c * uu * vv;
        if (fabs(Dm) < 1e-15) Dm = 1e-15;
        double invD = 1.0 / Dm;
        double Ad = A * invD;
        double Bd = B * invD;
        double h_local[WUBU_TRAIN_MAX_DH];
        double hn2 = 0.0;
        for (size_t j = 0; j < DH; j++) {
            h_local[j] = Ad * p_vec[j] + Bd * q_vec[j];
            hn2 += h_local[j] * h_local[j];
        }
        if (c > 0.0 && c * hn2 > ball_limit) {
            double scale = sqrt(ball_limit / (c * hn2));
            for (size_t j = 0; j < DH; j++) h_local[j] *= scale;
            hn2 *= scale * scale;
        }
        double bn2 = c * hn2;
        if (bn2 > max_bn2) max_bn2 = bn2;
        if (w_conf > 0.0) {
            double denom = (1.0 - bn2 > 1e-6) ? (1.0 - bn2) : 1e-6;
            conf -= w_conf * log(denom);
        }
        double f = 1.0 + c * hn2;
        for (size_t j = 0; j < DH; j++) {
            ht[j] = (float)h_local[j];
            yt[j] = (float)(f * h_local[j]);
            prev[j] = h_local[j];
        }
    }
    if (w_conf > 0.0 && conf != 0.0) atomicAdd(d_loss, conf);
    if (d_bn2) wubu_t_atomic_max_double(d_bn2, max_bn2);
    if (d_ch_out) d_ch_out[hd] = 0.0;
}

/* --- readout backward: y = (1 + c*||h||^2) * h --------------------------- */
__global__ void wubu_t_readout_bwd_kernel(const float *h, const float *dy_in,
                                          float *dh_out, double *d_ch,
                                          size_t T, size_t H, size_t DH,
                                          double c, double w_conf)
{
    size_t total = T * H;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total; idx += (size_t)gridDim.x * blockDim.x) {
        size_t t = idx / H;
        size_t hd = idx % H;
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
            double denom = (1.0 - c * hn2 > 1e-6) ? (1.0 - c * hn2) : 1e-6;
            dc += w_conf * hn2 / denom;
            reg = 2.0 * w_conf * c / denom;
        }
        double f = 1.0 + c * hn2;
        double hcoef = 2.0 * c * dot_hy + reg;
        for (size_t j = 0; j < DH; j++) {
            double hv = (double)h[base + j];
            dh_out[base + j] = (float)(f * (double)dy_in[base + j] + hcoef * hv);
        }
        if (d_ch) atomicAdd(&d_ch[hd], dc);
    }
}

/* --- Poincare ball recurrence backward ----------------------------------- */
__global__ void wubu_t_ball_bwd_kernel(const float *a, const float *u,
                                       const float *h, const float *dyt,
                                       float *dut, float *dgt,
                                       float *d_bdecay, double *d_ch,
                                       size_t T, size_t H, size_t DH,
                                       double c, double tangent_beta)
{
    const size_t hd = blockIdx.x;
    if (hd >= H || threadIdx.x != 0) return;
    const size_t base = hd * DH;
    const size_t D = H * DH;
    const double inv_dh = 1.0 / (double)DH;
    const double sqrt_c = sqrt(c);
    double dh_next[WUBU_TRAIN_MAX_DH];
    for (size_t j = 0; j < DH; j++) dh_next[j] = 0.0;
    double d_c_h = 0.0;

    for (size_t tt = T; tt-- > 0u; ) {
        const size_t t = tt;
        const float *at = a + t * D + base;
        const float *ut = u + t * D + base;
        const float *dht_in = dyt + t * D + base;
        const float *prevp = (t > 0u) ? (h + (t - 1u) * D + base) : NULL;

        double dht[WUBU_TRAIN_MAX_DH];
        double p_vec[WUBU_TRAIN_MAX_DH], w_vec[WUBU_TRAIN_MAX_DH];
        double q_vec[WUBU_TRAIN_MAX_DH], dp_vec[WUBU_TRAIN_MAX_DH];
        double dq_vec[WUBU_TRAIN_MAX_DH], dw_vec[WUBU_TRAIN_MAX_DH];
        double r_sum = 0.0, pn2 = 0.0, u_n2 = 0.0;
        for (size_t j = 0; j < DH; j++) {
            double aj = (double)at[j];
            double uj = (double)ut[j];
            r_sum += aj;
            u_n2 += uj * uj;
            dht[j] = (double)dht_in[j] + dh_next[j];
            if (prevp) {
                double pv = (double)prevp[j];
                pn2 += pv * pv;
            }
        }
        const double r = r_sum * inv_dh;
        double s = 0.0, lam = 0.0, rho = 0.0, th = 0.0;
        const bool uses_prev = (prevp != NULL && pn2 > 0.0);
        if (uses_prev) {
            s = sqrt_c * sqrt(pn2);
            if (s > 1.0 - 1e-7) s = 1.0 - 1e-7;
            if (s >= 1e-6) {
                rho = atanh(s);
                th = tanh(r * rho);
                lam = th / s;
            } else {
                lam = r + (r * (1.0 - r * r) / 3.0) * (s * s);
            }
            for (size_t j = 0; j < DH; j++) p_vec[j] = lam * (double)prevp[j];
        } else {
            for (size_t j = 0; j < DH; j++) p_vec[j] = 0.0;
        }
        const double inv_us = 1.0 / sqrt(1.0 + c * tangent_beta * u_n2);
        const double one_m_r = 1.0 - r;
        double w_n2 = 0.0;
        for (size_t j = 0; j < DH; j++) {
            double wj = one_m_r * ((double)ut[j] * inv_us);
            w_vec[j] = wj;
            w_n2 += wj * wj;
        }
        if (w_n2 >= 1e-24) {
            double sn = sqrt_c * sqrt(w_n2);
            double factor = tanh(sn) / sn;
            for (size_t j = 0; j < DH; j++) q_vec[j] = factor * w_vec[j];
        } else {
            for (size_t j = 0; j < DH; j++) q_vec[j] = w_vec[j];
        }

        double uu = 0.0, vv = 0.0, uv = 0.0;
        double gu_dot = 0.0, gv_dot = 0.0;
        for (size_t j = 0; j < DH; j++) {
            double pj = p_vec[j], qj = q_vec[j];
            uu += pj * pj;
            vv += qj * qj;
            uv += pj * qj;
            gu_dot += dht[j] * pj;
            gv_dot += dht[j] * qj;
        }
        double c2 = c * c;
        double A = 1.0 + 2.0 * c * uv + c * vv;
        double B = 1.0 - c * uu;
        double Dm = 1.0 + 2.0 * c * uv + c2 * uu * vv;
        if (fabs(Dm) < 1e-15) Dm = 1e-15;
        double invD = 1.0 / Dm;
        double gu = gu_dot * invD;
        double gv = gv_dot * invD;
        double gy = (A * gu + B * gv) * invD;
        double dA = gu, dB = gv, dD = -gy;
        double duu = -c * dB + c2 * vv * dD;
        double dvv = c * dA + c2 * uu * dD;
        double duv = 2.0 * c * dA + 2.0 * c * dD;
        double two_duu = 2.0 * duu;
        double two_dvv = 2.0 * dvv;
        for (size_t j = 0; j < DH; j++) {
            double gi = dht[j] * invD;
            dp_vec[j] = A * gi + two_duu * p_vec[j] + duv * q_vec[j];
            dq_vec[j] = B * gi + two_dvv * q_vec[j] + duv * p_vec[j];
        }
        d_c_h += (2.0 * uv + vv) * dA - uu * dB + (2.0 * uv + 2.0 * c * uu * vv) * dD;

        double dot = 0.0;
        for (size_t j = 0; j < DH; j++) dot += dq_vec[j] * w_vec[j];
        double wr = sqrt(w_n2);
        double dc_exp = 0.0;
        if (wr < 1e-8) {
            for (size_t j = 0; j < DH; j++) dw_vec[j] = dq_vec[j];
        } else {
            double uu_ = sqrt_c * wr;
            double th2 = tanh(uu_);
            double inv_u = 1.0 / uu_;
            double g = th2 * inv_u;
            double sech2 = 1.0 - th2 * th2;
            double gp = (uu_ * sech2 - th2) * (inv_u * inv_u);
            double coef = (gp * sqrt_c / wr) * dot;
            for (size_t j = 0; j < DH; j++)
                dw_vec[j] = g * dq_vec[j] + coef * w_vec[j];
            dc_exp = gp * (wr / (2.0 * sqrt_c)) * dot;
        }
        d_c_h += dc_exp;

        double dr = 0.0;
        if (prevp && pn2 > 0.0) {
            double dot_dpx = 0.0;
            for (size_t j = 0; j < DH; j++) dot_dpx += dp_vec[j] * (double)prevp[j];
            double x_coeff = 0.0;
            if (s >= 1e-6) {
                double sech2 = 1.0 - th * th;
                double dlam_dr = sech2 * rho / s;
                double num_ds = r * sech2 / (1.0 - s * s) - lam;
                dr += dot_dpx * dlam_dr;
                d_c_h += dot_dpx * num_ds / (2.0 * c);
                x_coeff = dot_dpx * num_ds * (c / (s * s));
            } else {
                double s2 = s * s;
                dr += dot_dpx * (1.0 + ((1.0 - 3.0 * r * r) / 3.0) * s2);
                d_c_h += dot_dpx * (r * (1.0 - r * r) / 3.0) * pn2;
                x_coeff = dot_dpx * (2.0 * r * (1.0 - r * r) / 3.0) * c;
            }
            for (size_t j = 0; j < DH; j++)
                dh_next[j] = lam * dp_vec[j] + x_coeff * (double)prevp[j];
        } else {
            for (size_t j = 0; j < DH; j++) dh_next[j] = 0.0;
        }

        double du_eff[WUBU_TRAIN_MAX_DH];
        double dot_ue = 0.0;
        for (size_t j = 0; j < DH; j++) {
            double uj = (double)ut[j];
            double uej = uj * inv_us;
            dr -= dw_vec[j] * uej;
            du_eff[j] = one_m_r * dw_vec[j];
            dot_ue += du_eff[j] * uj;
        }
        double inv_us3 = inv_us * inv_us * inv_us;
        d_c_h -= 0.5 * tangent_beta * u_n2 * inv_us3 * dot_ue;
        double dr_per_j = dr * inv_dh;
        for (size_t j = 0; j < DH; j++) {
            double aj = (double)at[j];
            double uj = (double)ut[j];
            dut[t * D + base + j] = (float)(inv_us * du_eff[j]
                - c * tangent_beta * inv_us3 * dot_ue * uj);
            double dg = dr_per_j * aj * (1.0 - aj);
            dgt[t * D + base + j] = (float)dg;
            atomicAdd(&d_bdecay[base + j], (float)dg);
        }
    }
    if (d_ch) d_ch[hd] += d_c_h;
}

/* --- curvature-gradient assembly ----------------------------------------- */
__global__ void wubu_t_alpha_grad_kernel(const double *d_ch, const float *alpha_ptr,
                                         float *grad_alpha, size_t H)
{
    if (threadIdx.x == 0) {
        double dc = 0.0;
        for (size_t h = 0; h < H; h++) dc += d_ch[h];
        grad_alpha[0] += (float)(dc * wubu_t_sigmoid((double)alpha_ptr[0]));
    }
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
                                 double *d_loss)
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
        size_t tgt = (size_t)tok[t + 1u];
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
                                         size_t cols, int transposed, double inv_norm)
{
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

__global__ void wubu_t_attn_lift_kernel(const float *U, double *out,
                                        size_t T, size_t H, size_t DH,
                                        double c, double tau, double bound,
                                        double *d_bn2)
{
    const size_t D = H * DH;
    const size_t total = T * H;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total; idx += (size_t)gridDim.x * blockDim.x) {
        size_t t = idx / H;
        size_t h = idx % H;
        size_t base = t * D + h * DH;
        double u[WUBU_TRAIN_ATTN_MAX_DH];
        if (DH > WUBU_TRAIN_ATTN_MAX_DH) return;
        for (size_t j = 0; j < DH; j++) u[j] = (double)U[base + j];
        double p[WUBU_TRAIN_ATTN_MAX_DH];
        wubu_kmath_attn_lift_fwd(c, tau, u, p, DH, bound);
        double pn2 = 0.0;
        for (size_t j = 0; j < DH; j++) {
            out[base + j] = p[j];
            pn2 += p[j] * p[j];
        }
        if (d_bn2) wubu_t_atomic_max_double(d_bn2, c * pn2);
    }
}

__global__ void wubu_t_attn_nest_kernel(const double *k, const double *v,
                                        double *knest, double *vnest,
                                        size_t T, size_t W, size_t H, size_t DH,
                                        double c, double rho, double meps,
                                        double bound, double *d_bn2)
{
    const size_t h = blockIdx.x;
    if (h >= H || threadIdx.x != 0) return;
    const size_t D = H * DH;
    if (T <= W) return;
    const size_t nnest = T - W;
    for (size_t e = 0; e < nnest; e++) {
        size_t base = e * D + h * DH;
        if (e == 0u) {
            for (size_t j = 0; j < DH; j++) {
                knest[base + j] = k[h * DH + j];
                vnest[base + j] = v[h * DH + j];
            }
        } else {
            const double *kpts[2] = { knest + (e - 1u) * D + h * DH,
                                      k + e * D + h * DH };
            const double *vpts[2] = { vnest + (e - 1u) * D + h * DH,
                                      v + e * D + h * DH };
            double w2[2] = { rho, 1.0 };
            wubu_kmath_attn_midpoint_fwd(c, kpts, w2, 2, knest + base, DH,
                                         meps, bound);
            wubu_kmath_attn_midpoint_fwd(c, vpts, w2, 2, vnest + base, DH,
                                         meps, bound);
        }
        if (d_bn2) {
            double kn2 = 0.0, vn2 = 0.0;
            for (size_t j = 0; j < DH; j++) {
                kn2 += knest[base + j] * knest[base + j];
                vn2 += vnest[base + j] * vnest[base + j];
            }
            wubu_t_atomic_max_double(d_bn2, c * kn2);
            wubu_t_atomic_max_double(d_bn2, c * vn2);
        }
    }
}

__global__ void wubu_t_attn_mix_fwd_kernel(
    const double *q, const double *k, const double *v,
    const double *knest, const double *vnest, const float *log_beta,
    float *probs, float *y, size_t T, size_t W, size_t max_slots,
    size_t H, size_t DH, int use_nest, double c, double deps, double meps,
    double bound, double log_beta_limit, double *d_bn2)
{
    const size_t D = H * DH;
    const size_t total = T * H;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total; idx += (size_t)gridDim.x * blockDim.x) {
        size_t t = idx / H;
        size_t h = idx % H;
        double lb = (double)log_beta[h];
        if (lb > log_beta_limit) lb = log_beta_limit;
        if (lb < -log_beta_limit) lb = -log_beta_limit;
        double beta = exp(lb);

        const double *kp[WUBU_TRAIN_ATTN_MAX_SLOTS];
        const double *vp[WUBU_TRAIN_ATTN_MAX_SLOTS];
        int nslots = 0;
        if (t < W) {
            for (size_t i = 0; i <= t; i++) {
                kp[nslots] = k + i * D + h * DH;
                vp[nslots] = v + i * D + h * DH;
                nslots++;
            }
        } else if (use_nest) {
            kp[0] = knest + (t - W) * D + h * DH;
            vp[0] = vnest + (t - W) * D + h * DH;
            nslots = 1;
            for (size_t i = 1; i <= W; i++) {
                size_t s = t - W + i;
                kp[nslots] = k + s * D + h * DH;
                vp[nslots] = v + s * D + h * DH;
                nslots++;
            }
        } else {
            for (size_t i = 0; i < W; i++) {
                size_t s = t - W + 1u + i;
                kp[nslots] = k + s * D + h * DH;
                vp[nslots] = v + s * D + h * DH;
                nslots++;
            }
        }
        if (nslots <= 0) continue;

        const double *qt = q + t * D + h * DH;
        double scores[WUBU_TRAIN_ATTN_MAX_SLOTS];
        double mx = -1e30;
        for (int i = 0; i < nslots; i++) {
            scores[i] = wubu_kmath_attn_geo_score_fwd(c, beta, qt, kp[i], DH, deps);
            if (scores[i] > mx) mx = scores[i];
        }
        double sum = 0.0;
        for (int i = 0; i < nslots; i++) {
            scores[i] = exp(scores[i] - mx);
            sum += scores[i];
        }
        if (!(sum > 0.0) || !isfinite(sum)) {
            double uni = 1.0 / (double)nslots;
            for (int i = 0; i < nslots; i++) scores[i] = uni;
        } else {
            for (int i = 0; i < nslots; i++) scores[i] /= sum;
        }
        float *pstore = probs + (t * H + h) * max_slots;
        for (int i = 0; i < nslots; i++) pstore[i] = (float)scores[i];

        double mP[WUBU_TRAIN_ATTN_MAX_DH];
        wubu_kmath_attn_midpoint_fwd(c, vp, scores, nslots, mP, DH, meps, bound);
        double mn2 = 0.0;
        for (size_t j = 0; j < DH; j++) mn2 += mP[j] * mP[j];
        if (d_bn2) wubu_t_atomic_max_double(d_bn2, c * mn2);
        double yh[WUBU_TRAIN_ATTN_MAX_DH];
        wubu_kmath_logmap0_f64(c, mP, yh, DH);
        for (size_t j = 0; j < DH; j++) y[t * D + h * DH + j] = (float)yh[j];
    }
}

__global__ void wubu_t_attn_row_bwd_kernel(
    const double *q, const double *k, const double *v,
    const double *knest, const double *vnest,
    const float *probs, const float *y, const float *dy,
    const float *log_beta, double *dq, double *dk, double *dv,
    double *dkN, double *dvN,
    double *dbeta, double *dch, size_t T, size_t W, size_t max_slots,
    size_t H, size_t DH, int use_nest, double c, double deps, double meps,
    double log_beta_limit)
{
    const size_t h = blockIdx.x;
    if (h >= H || threadIdx.x != 0) return;
    const size_t D = H * DH;
    double lb = (double)log_beta[h];
    if (lb > log_beta_limit) lb = log_beta_limit;
    if (lb < -log_beta_limit) lb = -log_beta_limit;
    double beta = exp(lb);

    for (size_t tt = T; tt-- > 0u; ) {
        size_t t = tt;
        const double *kp[WUBU_TRAIN_ATTN_MAX_SLOTS];
        const double *vp[WUBU_TRAIN_ATTN_MAX_SLOTS];
        double *dkp[WUBU_TRAIN_ATTN_MAX_SLOTS];
        double *dvp[WUBU_TRAIN_ATTN_MAX_SLOTS];
        int nslots = 0;
        if (t < W) {
            for (size_t i = 0; i <= t; i++) {
                size_t s = i;
                kp[nslots] = k + s * D + h * DH;
                vp[nslots] = v + s * D + h * DH;
                dkp[nslots] = dk + s * D + h * DH;
                dvp[nslots] = dv + s * D + h * DH;
                nslots++;
            }
        } else if (use_nest) {
            kp[0] = knest + (t - W) * D + h * DH;
            vp[0] = vnest + (t - W) * D + h * DH;
            dkp[0] = dkN + (t - W) * D + h * DH;
            dvp[0] = dvN + (t - W) * D + h * DH;
            nslots = 1;
            for (size_t i = 1; i <= W; i++) {
                size_t s = t - W + i;
                kp[nslots] = k + s * D + h * DH;
                vp[nslots] = v + s * D + h * DH;
                dkp[nslots] = dk + s * D + h * DH;
                dvp[nslots] = dv + s * D + h * DH;
                nslots++;
            }
        } else {
            for (size_t i = 0; i < W; i++) {
                size_t s = t - W + 1u + i;
                kp[nslots] = k + s * D + h * DH;
                vp[nslots] = v + s * D + h * DH;
                dkp[nslots] = dk + s * D + h * DH;
                dvp[nslots] = dv + s * D + h * DH;
                nslots++;
            }
        }
        if (nslots <= 0) continue;

        const double *qt = q + t * D + h * DH;
        double dyt[WUBU_TRAIN_ATTN_MAX_DH];
        for (size_t j = 0; j < DH; j++) dyt[j] = (double)dy[t * D + h * DH + j];
        const float *pstore = probs + (t * H + h) * max_slots;
        double pw[WUBU_TRAIN_ATTN_MAX_SLOTS];
        for (int i = 0; i < nslots; i++) pw[i] = (double)pstore[i];

        double ytmp[WUBU_TRAIN_ATTN_MAX_DH];
        double mP[WUBU_TRAIN_ATTN_MAX_DH];
        for (size_t j = 0; j < DH; j++)
            ytmp[j] = (double)y[t * D + h * DH + j];
        wubu_kmath_expmap0_f64(c, ytmp, mP, DH);

        double dmP[WUBU_TRAIN_ATTN_MAX_DH];
        double dc_log = 0.0;
        wubu_kmath_logmap0_bwd_f64(c, mP, dyt, dmP, &dc_log, DH);
        dch[h] += dc_log;

        double dp[WUBU_TRAIN_ATTN_MAX_SLOTS];
        for (int i = 0; i < nslots; i++) dp[i] = 0.0;
        wubu_kmath_attn_midpoint_bwd(c, vp, pw, nslots, dmP, dvp, dp,
                                     &dch[h], DH, meps);

        double sum_pdp = 0.0;
        for (int i = 0; i < nslots; i++) sum_pdp += pw[i] * dp[i];
        double dqt[WUBU_TRAIN_ATTN_MAX_DH];
        for (size_t j = 0; j < DH; j++) dqt[j] = 0.0;
        for (int i = 0; i < nslots; i++) {
            double ds = pw[i] * (dp[i] - sum_pdp);
            double dbeta_h = 0.0;
            wubu_kmath_attn_geo_score_bwd(c, beta, qt, kp[i], DH, ds, dqt,
                                          dkp[i], &dch[h], &dbeta_h, deps);
            dbeta[h] += dbeta_h;
        }
        for (size_t j = 0; j < DH; j++) dq[t * D + h * DH + j] += dqt[j];
    }
}

__global__ void wubu_t_attn_nest_bwd_kernel(
    const double *k, const double *v, const double *knest, const double *vnest,
    double *dk, double *dv, double *dkN, double *dvN,
    size_t T, size_t W, size_t H, size_t DH, int use_nest,
    double c, double rho, double meps, double *dch)
{
    const size_t h = blockIdx.x;
    if (h >= H || !use_nest || threadIdx.x != 0) return;
    const size_t D = H * DH;
    if (T <= W) return;
    const size_t nnest = T - W;
    for (size_t ee = nnest; ee-- > 0u; ) {
        double *dkn = dkN + ee * D + h * DH;
        double *dvn = dvN + ee * D + h * DH;
        if (ee == 0u) {
            for (size_t j = 0; j < DH; j++) {
                dk[h * DH + j] += dkn[j];
                dv[h * DH + j] += dvn[j];
            }
        } else {
            const double *kpts[2] = { knest + (ee - 1u) * D + h * DH,
                                      k + ee * D + h * DH };
            const double *vpts[2] = { vnest + (ee - 1u) * D + h * DH,
                                      v + ee * D + h * DH };
            double *kdst[2] = { dkN + (ee - 1u) * D + h * DH,
                                dk + ee * D + h * DH };
            double *vdst[2] = { dvN + (ee - 1u) * D + h * DH,
                                dv + ee * D + h * DH };
            double w2[2] = { rho, 1.0 };
            wubu_kmath_attn_midpoint_bwd(c, kpts, w2, 2, dkn, kdst, NULL,
                                         &dch[h], DH, meps);
            wubu_kmath_attn_midpoint_bwd(c, vpts, w2, 2, dvn, vdst, NULL,
                                         &dch[h], DH, meps);
        }
    }
}

__global__ void wubu_t_attn_lift_bwd_kernel(
    const float *U, const double *dq, const double *dk, const double *dv,
    float *dUq, float *dUk, float *dUv,
    size_t T, size_t H, size_t DH, double c, double tau, double *dch)
{
    const size_t h = blockIdx.x;
    if (h >= H || threadIdx.x != 0) return;
    const size_t D = H * DH;
    double dc_acc = 0.0;
    for (size_t t = 0; t < T; t++) {
        size_t base = t * D + h * DH;
        double u[WUBU_TRAIN_ATTN_MAX_DH], du[WUBU_TRAIN_ATTN_MAX_DH];
        for (size_t j = 0; j < DH; j++) u[j] = (double)U[base + j];
        wubu_kmath_attn_lift_bwd(c, tau, u, dq + base, du, &dc_acc, DH);
        for (size_t j = 0; j < DH; j++) dUq[base + j] = (float)du[j];
        for (size_t j = 0; j < DH; j++) u[j] = (double)U[base + j];
        wubu_kmath_attn_lift_bwd(c, tau, u, dk + base, du, &dc_acc, DH);
        for (size_t j = 0; j < DH; j++) dUk[base + j] = (float)du[j];
        for (size_t j = 0; j < DH; j++) u[j] = (double)U[base + j];
        wubu_kmath_attn_lift_bwd(c, tau, u, dv + base, du, &dc_acc, DH);
        for (size_t j = 0; j < DH; j++) dUv[base + j] = (float)du[j];
    }
    dch[h] += dc_acc;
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
    size_t T, size_t H, size_t R)
{
    const size_t h = blockIdx.x;
    if (h >= H || threadIdx.x != 0) return;
    if (R > WUBU_TRAIN_DELTA_MAX_R) return;
    const size_t DR = H * R;
    const double eps = 1e-6;
    double bah = (double)ba[h];
    double bbh = (double)bb[h];
    for (size_t t = 0; t < T; t++) {
        double kd[WUBU_TRAIN_DELTA_MAX_R], qd[WUBU_TRAIN_DELTA_MAX_R];
        double vd[WUBU_TRAIN_DELTA_MAX_R], od[WUBU_TRAIN_DELTA_MAX_R];
        for (size_t r = 0; r < R; r++) {
            kd[r] = (double)kraw[t * DR + h * R + r];
            qd[r] = (double)qraw[t * DR + h * R + r];
            vd[r] = (double)v[t * DR + h * R + r];
        }
        double za = (double)za_in[t * H + h] + bah;
        double zb = (double)zb_in[t * H + h] + bbh;
        const float *sp = (t > 0u) ? (state + ((t - 1u) * H + h) * R * R) : NULL;
        float *so = state + (t * H + h) * R * R;
        double av = 0.0, bv = 0.0;
        wubu_kmath_delta_step_fwd(kd, qd, vd, za, zb, sp, so, od, &av, &bv,
                                  R, eps);
        alpha[t * H + h] = (float)av;
        beta[t * H + h] = (float)bv;
        for (size_t r = 0; r < R; r++) o[t * DR + h * R + r] = (float)od[r];
    }
}

__global__ void wubu_t_delta_bwd_kernel(
    const float *kraw, const float *qraw, const float *v,
    const float *alpha, const float *beta, const float *state,
    const float *dout,
    float *dkraw, float *dqraw, float *dv, float *dza_all, float *dzb_all,
    double *dba, double *dbb, size_t T, size_t H, size_t R)
{
    const size_t h = blockIdx.x;
    if (h >= H || threadIdx.x != 0) return;
    if (R > WUBU_TRAIN_DELTA_MAX_R) return;
    const size_t DR = H * R;
    const double eps = 1e-6;
    double G[WUBU_TRAIN_DELTA_MAX_R * WUBU_TRAIN_DELTA_MAX_R];
    for (size_t i = 0; i < R * R; i++) G[i] = 0.0;
    double dba_h = 0.0, dbb_h = 0.0;
    for (size_t tt = T; tt-- > 0u; ) {
        size_t t = tt;
        double kr[WUBU_TRAIN_DELTA_MAX_R], qr[WUBU_TRAIN_DELTA_MAX_R];
        double vv[WUBU_TRAIN_DELTA_MAX_R], do_d[WUBU_TRAIN_DELTA_MAX_R];
        double dk[WUBU_TRAIN_DELTA_MAX_R], dq[WUBU_TRAIN_DELTA_MAX_R];
        double dvv[WUBU_TRAIN_DELTA_MAX_R];
        for (size_t r = 0; r < R; r++) {
            kr[r] = (double)kraw[t * DR + h * R + r];
            qr[r] = (double)qraw[t * DR + h * R + r];
            vv[r] = (double)v[t * DR + h * R + r];
            do_d[r] = (double)dout[t * DR + h * R + r];
        }
        const float *Sp = (t > 0u) ? (state + ((t - 1u) * H + h) * R * R) : NULL;
        const float *St = state + (t * H + h) * R * R;
        double dza = 0.0, dzb = 0.0;
        wubu_kmath_delta_step_bwd(kr, qr, vv, (double)alpha[t * H + h],
                                  (double)beta[t * H + h], Sp, St, do_d,
                                  dk, dq, dvv, &dza, &dzb, G, R, eps);
        for (size_t r = 0; r < R; r++) {
            dkraw[t * DR + h * R + r] = (float)dk[r];
            dqraw[t * DR + h * R + r] = (float)dq[r];
            dv[t * DR + h * R + r] = (float)dvv[r];
        }
        dza_all[t * H + h] = (float)dza;
        dzb_all[t * H + h] = (float)dzb;
        dba_h += dza;
        dbb_h += dzb;
    }
    dba[h] += dba_h;
    dbb[h] += dbb_h;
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
                                    double wd_mul, int do_wd)
{
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         i < n; i += (size_t)gridDim.x * blockDim.x) {
        double g = (double)grad[i] * clip_scale;
        double m = beta1 * (double)om[i] + (1.0 - beta1) * g;
        double v = beta2 * (double)ov[i] + (1.0 - beta2) * g * g;
        om[i] = (float)m;
        ov[i] = (float)v;
        double p = (double)params[i];
        if (do_wd) p *= wd_mul;
        p -= step_lr * (m / (sqrt(v * inv_bc2) + eps));
        params[i] = (float)p;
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
                                        float *d_emb_grad, size_t T, size_t D)
{
    size_t total = T * D;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total; idx += (size_t)gridDim.x * blockDim.x) {
        size_t t = idx / D;
        size_t j = idx % D;
        atomicAdd(&d_emb_grad[(size_t)tok[t] * D + j], dx[idx]);
    }
}

/* ========================================================================== */
/* Host-side device-resident trainer                                          */
/* ========================================================================== */

struct WuBuGpuTrainer {
    size_t T;              /* max sequence length the context can index */
    size_t D, H, DH, F, V, L;
    size_t n_params;
    size_t off_emb, off_layers, layer_stride, off_ln_f, off_lm_w, off_lm_b;
    size_t lo_ln1, lo_conv_w, lo_conv_b, lo_w_in, lo_w_decay, lo_b_decay,
           lo_w_out, lo_alpha_c, lo_ln2, lo_w_gate, lo_w_up, lo_w_down;
    double c_min_base, c_min_ratio, tangent_beta, lambda_conf;
    float rope_base, ctx_scale;
    int ffn_kind;
    size_t ffn_topk;
    double logit_softcap, z_loss;
    unsigned char *d_tmask;   /* T * F magnitude mask when ffn_topk is active */
    uint32_t opt_type;
    float *d_muon;            /* Muon momentum state (opt_type == MUON) */
    double muon_lr, muon_beta;
    int ns_steps;
    double ns_a, ns_b, ns_c;
    uint32_t mup_base_width;
    float *d_ns_scratch;
    size_t ns_max_mn, ns_max_mm;
    /* ball attention */
    int attn_on, attn_use_nest;
    size_t attn_W, attn_max_slots, attn_nnest;
    double attn_c_min, attn_c_max, attn_tau, attn_rho;
    size_t lo_ln_attn, lo_w_q, lo_w_k, lo_w_v, lo_w_o;
    size_t lo_alpha_c_attn, lo_log_beta_attn;
    float *d_attn_scr;       /* L * attn_layer_floats */
    double *d_attn_dbl;      /* L * attn_layer_doubles */
    /* gated DeltaNet-2 memory */
    int delta_on;
    size_t delta_R, delta_DR;
    size_t lo_delta_wk, lo_delta_wq, lo_delta_wv, lo_delta_wa;
    size_t lo_delta_ba, lo_delta_wb, lo_delta_bb, lo_delta_wo;
    float *d_delta_scr;      /* L * delta_layer_floats */
    double *d_delta_dbl;     /* L * 2 * H doubles */

    float *d_params, *d_grad, *d_grad_acc, *d_m, *d_v;
    uint8_t *d_tok;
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

    unsigned long long h2d_bytes, d2h_bytes;
    size_t steps, tokens;
    size_t device_bytes;
    bool on_device;
    uint64_t adam_step;
    uint64_t base_tokens;
    double curve[WUBU_MODEL_MAX_LAYERS];
};

/* Scratch layout for the ball-attention cache/backward path, one layer. */
typedef struct {
    float *xn_a, *rrms_a, *Uq, *Uk, *Uv, *y, *probs, *dy;
    float *dUqF, *dUkF, *dUvF, *dxn, *attn_x;
    double *q, *k, *v, *knest, *vnest, *dq, *dk, *dv, *dkN, *dvN, *dbeta, *dch;
} WuBuAttnLayerDev;

static size_t wubu_attn_layer_floats(size_t T, size_t D, size_t H, size_t max_slots)
{
    return 11u * T * D + T + T * H * max_slots;
}

static size_t wubu_attn_layer_doubles(size_t T, size_t D, size_t nnest, size_t H)
{
    return 6u * T * D + 4u * (nnest ? nnest : 1u) * D + 2u * H;
}

static void wubu_attn_layer_ptrs(WuBuGpuTrainer *tr, size_t l, WuBuAttnLayerDev *p)
{
    const size_t T = tr->T, D = tr->D, H = tr->H;
    const size_t TD = T * D;
    const size_t max_slots = tr->attn_max_slots;
    const size_t nnest = tr->attn_nnest ? tr->attn_nnest : 1u;
    float *f = tr->d_attn_scr + l * wubu_attn_layer_floats(T, D, H, max_slots);
    double *d = tr->d_attn_dbl + l * wubu_attn_layer_doubles(T, D, nnest, H);
    p->xn_a = f; f += TD;
    p->rrms_a = f; f += T;
    p->Uq = f; f += TD;
    p->Uk = f; f += TD;
    p->Uv = f; f += TD;
    p->y = f; f += TD;
    p->probs = f; f += T * H * max_slots;
    p->dy = f; f += TD;
    p->dUqF = f; f += TD;
    p->dUkF = f; f += TD;
    p->dUvF = f; f += TD;
    p->dxn = f; f += TD;
    p->attn_x = f; f += TD;
    p->q = d; d += TD;
    p->k = d; d += TD;
    p->v = d; d += TD;
    p->knest = d; d += nnest * D;
    p->vnest = d; d += nnest * D;
    p->dq = d; d += TD;
    p->dk = d; d += TD;
    p->dv = d; d += TD;
    p->dkN = d; d += nnest * D;
    p->dvN = d; d += nnest * D;
    p->dbeta = d; d += H;
    p->dch = d; d += H;
}

typedef struct {
    float *kraw, *qraw, *vv, *o_all, *za, *zb, *alpha, *beta, *state;
    float *dkraw, *dqraw, *dvv, *dza, *dzb, *dout;
    double *dba, *dbb;
} WuBuDeltaLayerDev;

static size_t wubu_delta_layer_floats(size_t T, size_t DR, size_t H, size_t R)
{
    return 8u * T * DR + 6u * T * H + T * H * R * R;
}

static void wubu_delta_layer_ptrs(WuBuGpuTrainer *tr, size_t l, WuBuDeltaLayerDev *p)
{
    const size_t T = tr->T, H = tr->H, R = tr->delta_R, DR = tr->delta_DR;
    float *f = tr->d_delta_scr + l * wubu_delta_layer_floats(T, DR, H, R);
    double *d = tr->d_delta_dbl + l * 2u * H;
    p->kraw = f; f += T * DR;
    p->qraw = f; f += T * DR;
    p->vv = f; f += T * DR;
    p->o_all = f; f += T * DR;
    p->za = f; f += T * H;
    p->zb = f; f += T * H;
    p->alpha = f; f += T * H;
    p->beta = f; f += T * H;
    p->state = f; f += T * H * R * R;
    p->dkraw = f; f += T * DR;
    p->dqraw = f; f += T * DR;
    p->dvv = f; f += T * DR;
    p->dza = f; f += T * H;
    p->dzb = f; f += T * H;
    p->dout = f; f += T * DR;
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

static int wubu_cuda_dev_gemm(const float *dA, const float *dB, float *dC,
                              size_t M, size_t N, size_t K,
                              bool transA, bool transB,
                              size_t lda, size_t ldb, size_t ldc,
                              float alpha, float beta)
{
    if (M == 0u || N == 0u || K == 0u) return 0;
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
    wubu_t_adamw_kernel<<<grid, block>>>(
        tr->d_params + off, tr->d_m + off, tr->d_v + off, grad + off, len,
        clip_scale, beta1, beta2, inv_bc2, step_lr, eps, wd_mul, do_wd);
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
    double norm2 = 0.0;
    if (cudaMemcpy(&norm2, tr->d_scalar, sizeof(double),
                   cudaMemcpyDeviceToHost) != cudaSuccess) return -1;
    tr->d2h_bytes += sizeof(double);
    if (!isfinite(norm2)) return -2;

    const double ns_eps = 1e-7;
    const double ns_eps_floor = 1e-7;
    const double ns_tol = 1e-6;
    if (norm2 > 1e-30) {
        const double inv_norm = 1.0 / (sqrt(norm2)
                                       + (ns_eps > ns_eps_floor ? ns_eps : ns_eps_floor));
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
                G, X, rows, cols, transposed, inv_norm);
            if (cuda_launch_checked() != 0) return -1;
        }
        for (int it = 0; it < tr->ns_steps; it++) {
            if (wubu_cuda_dev_gemm(X, X, A, m, m, nn, false, true, nn, nn, m,
                                   1.0f, 0.0f) != 0) return -1;
            if (cudaMemset(tr->d_scalar, 0, sizeof(double)) != cudaSuccess) return -1;
            {
                unsigned int block = 256u;
                unsigned int grid = WUBU_CUDA_GRID(mm, block);
                if (grid > 65535u) grid = 65535u;
                wubu_t_ns_resid_kernel<<<grid, block>>>(A, m, tr->d_scalar);
                if (cuda_launch_checked() != 0) return -1;
            }
            double res2 = 0.0;
            if (cudaMemcpy(&res2, tr->d_scalar, sizeof(double),
                           cudaMemcpyDeviceToHost) != cudaSuccess) return -1;
            tr->d2h_bytes += sizeof(double);
            if (!isfinite(res2)) return -2;
            if (sqrt(res2 / (double)m) <= ns_tol) break;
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

static int wubu_cuda_trainer_forward(WuBuGpuTrainer *tr, size_t T, double w_conf)
{
    const size_t D = tr->D, H = tr->H, DH = tr->DH, F = tr->F, V = tr->V, L = tr->L;
    const size_t TD = T * D;
    const size_t TF = T * F;

    wubu_t_embed_kernel<<<WUBU_CUDA_GRID(TD, 256u), 256u>>>(
        tr->d_params + tr->off_emb, tr->d_tok, tr->d_x, T, D);
    if (cuda_launch_checked() != 0) return -1;

    for (size_t l = 0; l < L; l++) {
        const size_t base = tr->off_layers + l * tr->layer_stride;
        const float *ln1 = tr->d_params + base + tr->lo_ln1;
        const float *conv_w = tr->d_params + base + tr->lo_conv_w;
        const float *conv_b = tr->d_params + base + tr->lo_conv_b;
        const float *w_in = tr->d_params + base + tr->lo_w_in;
        const float *w_decay = tr->d_params + base + tr->lo_w_decay;
        const float *b_decay = tr->d_params + base + tr->lo_b_decay;
        const float *w_out = tr->d_params + base + tr->lo_w_out;
        const float *alpha_c = tr->d_params + base + tr->lo_alpha_c;
        const float *ln2 = tr->d_params + base + tr->lo_ln2;
        const float *w_gate = tr->d_params + base + tr->lo_w_gate;
        const float *w_up = tr->d_params + base + tr->lo_w_up;
        const float *w_down = tr->d_params + base + tr->lo_w_down;

        float *x_in = tr->d_x + l * TD;
        float *x_out = tr->d_x + (l + 1u) * TD;
        float *xn1 = tr->d_xn1 + l * TD;
        float *rrms1 = tr->d_rrms1 + l * T;
        float *cz = tr->d_cz + l * TD;
        float *xc = tr->d_xc + l * TD;
        float *u = tr->d_u + l * TD;
        float *a = tr->d_a + l * TD;
        float *h = tr->d_h + l * TD;
        float *y = tr->d_y + l * TD;
        float *x1 = tr->d_x1 + l * TD;
        float *xn2 = tr->d_xn2 + l * TD;
        float *rrms2 = tr->d_rrms2 + l * T;
        float *g = tr->d_g + l * TF;
        float *up = tr->d_up + l * TF;
        float *mnode = tr->d_mnode + l * TF;

        wubu_t_rmsnorm_fwd_kernel<<<(unsigned int)T, 128u>>>(
            x_in, ln1, xn1, rrms1, D, 1e-5f);
        if (cuda_launch_checked() != 0) return -1;

        wubu_t_conv1d_silu_kernel<<<WUBU_CUDA_GRID(TD, 256u), 256u>>>(
            xn1, conv_w, conv_b, cz, xc, T, D);
        if (cuda_launch_checked() != 0) return -1;

        if (wubu_cuda_dev_gemm(xc, w_in, u, T, D, D, false, true, D, D, D,
                               1.0f, 0.0f) != 0) return -1;
        {
            unsigned int half = (unsigned int)(DH / 2u);
            size_t n = T * H * (size_t)half;
            if (n > 0u)
                wubu_t_rope_kernel<<<WUBU_CUDA_GRID(n, 256u), 256u>>>(
                    u, T, H, DH, tr->rope_base, tr->ctx_scale, 0);
            if (cuda_launch_checked() != 0) return -1;
        }
        if (wubu_cuda_dev_gemm(xc, w_decay, a, T, D, D, false, true, D, D, D,
                               1.0f, 0.0f) != 0) return -1;
        wubu_t_bias_sigmoid_kernel<<<WUBU_CUDA_GRID(TD, 256u), 256u>>>(
            a, b_decay, T, D);
        if (cuda_launch_checked() != 0) return -1;

        float alpha_f = 0.0f;
        cudaMemcpy(&alpha_f, alpha_c, sizeof(float), cudaMemcpyDeviceToHost);
        double alpha = (double)alpha_f;
        double cval = wubu_t_curvature_host(alpha, tr->c_min_base, tr->c_min_ratio,
                                            (unsigned int)l);
        if (l < WUBU_MODEL_MAX_LAYERS) tr->curve[l] = cval;
        double ball_limit = 1.0 - tr->c_min_base;
        tr->d2h_bytes += sizeof(float);
        wubu_t_ball_fwd_kernel<<<(unsigned int)H, 1u>>>(
            a, u, h, y, tr->d_scalar, tr->d_scalar + 1, NULL,
            T, H, DH, cval, ball_limit, tr->tangent_beta, w_conf);
        if (cuda_launch_checked() != 0) return -1;

        cudaMemcpyAsync(x1, x_in, TD * sizeof(float), cudaMemcpyDeviceToDevice);
        if (wubu_cuda_dev_gemm(y, w_out, x1, T, D, D, false, true, D, D, D,
                               1.0f, 1.0f) != 0) return -1;

        if (tr->delta_on) {
            const size_t R = tr->delta_R, DR = tr->delta_DR;
            WuBuDeltaLayerDev dp;
            wubu_delta_layer_ptrs(tr, l, &dp);
            if (wubu_cuda_dev_gemm(xc, tr->d_params + base + tr->lo_delta_wk,
                                   dp.kraw, T, DR, D, false, true, D, D, DR,
                                   1.0f, 0.0f) != 0) return -1;
            if (wubu_cuda_dev_gemm(xc, tr->d_params + base + tr->lo_delta_wq,
                                   dp.qraw, T, DR, D, false, true, D, D, DR,
                                   1.0f, 0.0f) != 0) return -1;
            if (wubu_cuda_dev_gemm(xc, tr->d_params + base + tr->lo_delta_wv,
                                   dp.vv, T, DR, D, false, true, D, D, DR,
                                   1.0f, 0.0f) != 0) return -1;
            if (wubu_cuda_dev_gemm(xc, tr->d_params + base + tr->lo_delta_wa,
                                   dp.za, T, H, D, false, true, D, D, H,
                                   1.0f, 0.0f) != 0) return -1;
            if (wubu_cuda_dev_gemm(xc, tr->d_params + base + tr->lo_delta_wb,
                                   dp.zb, T, H, D, false, true, D, D, H,
                                   1.0f, 0.0f) != 0) return -1;
            wubu_t_delta_fwd_kernel<<<(unsigned int)H, 1u>>>(
                dp.kraw, dp.qraw, dp.vv, dp.za, dp.zb,
                tr->d_params + base + tr->lo_delta_ba,
                tr->d_params + base + tr->lo_delta_bb,
                dp.alpha, dp.beta, dp.state, dp.o_all, T, H, R);
            if (cuda_launch_checked() != 0) return -1;
            if (wubu_cuda_dev_gemm(dp.o_all, tr->d_params + base + tr->lo_delta_wo,
                                   x1, T, D, DR, false, true, DR, DR, D,
                                   1.0f, 1.0f) != 0) return -1;
        }

        if (tr->attn_on) {
            const size_t DH = tr->DH, W = tr->attn_W;
            WuBuAttnLayerDev ap;
            wubu_attn_layer_ptrs(tr, l, &ap);
            cudaMemcpyAsync(ap.attn_x, x1, TD * sizeof(float),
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
            wubu_t_rmsnorm_fwd_kernel<<<(unsigned int)T, 128u>>>(
                x1, ln_a, ap.xn_a, ap.rrms_a, D, 1e-5f);
            if (cuda_launch_checked() != 0) return -1;
            if (wubu_cuda_dev_gemm(ap.xn_a, w_q, ap.Uq, T, D, D, false, true,
                                   D, D, D, 1.0f, 0.0f) != 0) return -1;
            if (wubu_cuda_dev_gemm(ap.xn_a, w_k, ap.Uk, T, D, D, false, true,
                                   D, D, D, 1.0f, 0.0f) != 0) return -1;
            if (wubu_cuda_dev_gemm(ap.xn_a, w_v, ap.Uv, T, D, D, false, true,
                                   D, D, D, 1.0f, 0.0f) != 0) return -1;
            wubu_t_attn_lift_kernel<<<WUBU_CUDA_GRID(T * H, 256u), 256u>>>(
                ap.Uq, ap.q, T, H, DH, ac, tr->attn_tau, 0.998, tr->d_scalar + 1);
            if (cuda_launch_checked() != 0) return -1;
            wubu_t_attn_lift_kernel<<<WUBU_CUDA_GRID(T * H, 256u), 256u>>>(
                ap.Uk, ap.k, T, H, DH, ac, tr->attn_tau, 0.998, tr->d_scalar + 1);
            if (cuda_launch_checked() != 0) return -1;
            wubu_t_attn_lift_kernel<<<WUBU_CUDA_GRID(T * H, 256u), 256u>>>(
                ap.Uv, ap.v, T, H, DH, ac, tr->attn_tau, 0.998, tr->d_scalar + 1);
            if (cuda_launch_checked() != 0) return -1;
            if (tr->attn_use_nest) {
                wubu_t_attn_nest_kernel<<<(unsigned int)H, 1u>>>(
                    ap.k, ap.v, ap.knest, ap.vnest, T, W, H, DH, ac,
                    tr->attn_rho, 1e-12, 0.998, tr->d_scalar + 1);
                if (cuda_launch_checked() != 0) return -1;
            }
            wubu_t_attn_mix_fwd_kernel<<<WUBU_CUDA_GRID(T * H, 256u), 256u>>>(
                ap.q, ap.k, ap.v, ap.knest, ap.vnest,
                tr->d_params + base + tr->lo_log_beta_attn,
                ap.probs, ap.y, T, W, tr->attn_max_slots, H, DH,
                tr->attn_use_nest, ac, 1e-9, 1e-12, 0.998, 20.0,
                tr->d_scalar + 1);
            if (cuda_launch_checked() != 0) return -1;
            if (wubu_cuda_dev_gemm(ap.y, w_o, x1, T, D, D, false, true, D, D, D,
                                   1.0f, 1.0f) != 0) return -1;
        }

        wubu_t_rmsnorm_fwd_kernel<<<(unsigned int)T, 128u>>>(
            x1, ln2, xn2, rrms2, D, 1e-5f);
        if (cuda_launch_checked() != 0) return -1;

        if (wubu_cuda_dev_gemm(xn2, w_gate, g, T, F, D, false, true, D, D, F,
                               1.0f, 0.0f) != 0) return -1;
        if (wubu_cuda_dev_gemm(xn2, w_up, up, T, F, D, false, true, D, D, F,
                               1.0f, 0.0f) != 0) return -1;
        wubu_t_ffn_act_kernel<<<WUBU_CUDA_GRID(TF, 256u), 256u>>>(
            g, up, mnode, TF, tr->ffn_kind);
        if (cuda_launch_checked() != 0) return -1;
        if (tr->ffn_topk > 0u) {
            wubu_t_topk_mask_kernel<<<WUBU_CUDA_GRID(T, 256u), 256u>>>(
                mnode, tr->d_tmask, T, F, tr->ffn_topk);
            if (cuda_launch_checked() != 0) return -1;
            wubu_t_mask_apply_kernel<<<WUBU_CUDA_GRID(TF, 256u), 256u>>>(
                mnode, tr->d_tmask, TF);
            if (cuda_launch_checked() != 0) return -1;
        }

        cudaMemcpyAsync(x_out, x1, TD * sizeof(float), cudaMemcpyDeviceToDevice);
        if (wubu_cuda_dev_gemm(mnode, w_down, x_out, T, D, F, false, true, F, F, D,
                               1.0f, 1.0f) != 0) return -1;
    }

    /* final RMSNorm + LM head */
    {
        const float *ln_f = tr->d_params + tr->off_ln_f;
        const float *lm_w = tr->d_params + tr->off_lm_w;
        const float *lm_b = tr->d_params + tr->off_lm_b;
        float *x_final = tr->d_x + L * TD;
        wubu_t_rmsnorm_fwd_kernel<<<(unsigned int)T, 128u>>>(
            x_final, ln_f, tr->d_xf, tr->d_rrmsf, D, 1e-5f);
        if (cuda_launch_checked() != 0) return -1;
        if (wubu_cuda_dev_gemm(tr->d_xf, lm_w, tr->d_logits, T, V, D,
                               false, true, D, D, V, 1.0f, 0.0f) != 0) return -1;
        wubu_t_ce_kernel<<<WUBU_CUDA_GRID(T, 128u), 128u>>>(
            tr->d_logits, lm_b, tr->d_grad + tr->off_lm_b, tr->d_tok, T, V,
            1.0 / (double)T, tr->logit_softcap, tr->z_loss, tr->d_scalar);
        if (cuda_launch_checked() != 0) return -1;
    }
    return 0;
}

static int wubu_cuda_trainer_backward(WuBuGpuTrainer *tr, size_t T, double w_conf)
{
    const size_t D = tr->D, H = tr->H, DH = tr->DH, F = tr->F, V = tr->V, L = tr->L;
    const size_t TD = T * D;
    const size_t TF = T * F;

    /* LM head backward: d_grad[lm_w] = dlogits^T @ xf, dxf = dlogits @ lm_w */
    if (wubu_cuda_dev_gemm(tr->d_logits, tr->d_xf,
                           tr->d_grad + tr->off_lm_w,
                           V, D, T, true, false, V, D, D, 1.0f, 0.0f) != 0) return -1;
    if (wubu_cuda_dev_gemm(tr->d_logits,
                           tr->d_params + tr->off_lm_w, tr->d_dxf,
                           T, D, V, false, false, V, D, D, 1.0f, 0.0f) != 0) return -1;

    cudaMemsetAsync(tr->d_dx, 0, TD * sizeof(float));
    wubu_t_rmsnorm_bwd_kernel<<<(unsigned int)T, 128u>>>(
        tr->d_x + L * TD, tr->d_params + tr->off_ln_f, tr->d_rrmsf, tr->d_dxf,
        tr->d_dx, tr->d_grad + tr->off_ln_f, D);
    if (cuda_launch_checked() != 0) return -1;

    for (size_t ll = L; ll-- > 0u; ) {
        const size_t l = ll;
        const size_t base = tr->off_layers + l * tr->layer_stride;
        const float *ln1 = tr->d_params + base + tr->lo_ln1;
        const float *conv_w = tr->d_params + base + tr->lo_conv_w;
        const float *w_in = tr->d_params + base + tr->lo_w_in;
        const float *w_decay = tr->d_params + base + tr->lo_w_decay;
        const float *w_out = tr->d_params + base + tr->lo_w_out;
        const float *alpha_c = tr->d_params + base + tr->lo_alpha_c;
        const float *ln2 = tr->d_params + base + tr->lo_ln2;
        const float *w_gate = tr->d_params + base + tr->lo_w_gate;
        const float *w_up = tr->d_params + base + tr->lo_w_up;
        const float *w_down = tr->d_params + base + tr->lo_w_down;

        float *x_in = tr->d_x + l * TD;
        float *xn1 = tr->d_xn1 + l * TD;
        float *rrms1 = tr->d_rrms1 + l * T;
        float *cz = tr->d_cz + l * TD;
        float *xc = tr->d_xc + l * TD;
        float *u = tr->d_u + l * TD;
        float *a = tr->d_a + l * TD;
        float *h = tr->d_h + l * TD;
        float *y = tr->d_y + l * TD;
        float *x1 = tr->d_x1 + l * TD;
        float *xn2 = tr->d_xn2 + l * TD;
        float *rrms2 = tr->d_rrms2 + l * T;
        float *g = tr->d_g + l * TF;
        float *up = tr->d_up + l * TF;
        float *mnode = tr->d_mnode + l * TF;

        /* FFN: dw_down = dx^T @ m ; dm = dx @ w_down */
        if (wubu_cuda_dev_gemm(tr->d_dx, mnode,
                               tr->d_grad + base + tr->lo_w_down,
                               D, F, T, true, false, D, F, F, 1.0f, 0.0f) != 0) return -1;
        if (wubu_cuda_dev_gemm(tr->d_dx, w_down, tr->d_dm,
                               T, F, D, false, false, D, F, F, 1.0f, 0.0f) != 0) return -1;
        wubu_t_ffn_act_bwd_kernel<<<WUBU_CUDA_GRID(TF, 256u), 256u>>>(
            g, up, tr->d_dm, tr->d_df1, tr->d_df2, TF, tr->ffn_kind);
        if (cuda_launch_checked() != 0) return -1;
        if (tr->ffn_topk > 0u) {
            wubu_t_topk_mask_kernel<<<WUBU_CUDA_GRID(T, 256u), 256u>>>(
                mnode, tr->d_tmask, T, F, tr->ffn_topk);
            if (cuda_launch_checked() != 0) return -1;
            wubu_t_mask_apply_kernel<<<WUBU_CUDA_GRID(TF, 256u), 256u>>>(
                tr->d_df1, tr->d_tmask, TF);
            if (cuda_launch_checked() != 0) return -1;
            wubu_t_mask_apply_kernel<<<WUBU_CUDA_GRID(TF, 256u), 256u>>>(
                tr->d_df2, tr->d_tmask, TF);
            if (cuda_launch_checked() != 0) return -1;
        }

        if (wubu_cuda_dev_gemm(tr->d_df1, xn2, tr->d_grad + base + tr->lo_w_gate,
                               F, D, T, true, false, F, D, D, 1.0f, 0.0f) != 0) return -1;
        if (wubu_cuda_dev_gemm(tr->d_df2, xn2, tr->d_grad + base + tr->lo_w_up,
                               F, D, T, true, false, F, D, D, 1.0f, 0.0f) != 0) return -1;

        /* dxn2 = df1 @ w_gate + df2 @ w_up */
        if (wubu_cuda_dev_gemm(tr->d_df1, w_gate, tr->d_dxn2,
                               T, D, F, false, false, F, D, D, 1.0f, 0.0f) != 0) return -1;
        if (wubu_cuda_dev_gemm(tr->d_df2, w_up, tr->d_dxn2,
                               T, D, F, false, false, F, D, D, 1.0f, 1.0f) != 0) return -1;

        /* rmsnorm2 backward accumulates into dx (residual path) */
        wubu_t_rmsnorm_bwd_kernel<<<(unsigned int)T, 128u>>>(
            x1, ln2, rrms2, tr->d_dxn2, tr->d_dx,
            tr->d_grad + base + tr->lo_ln2, D);
        if (cuda_launch_checked() != 0) return -1;

        if (tr->attn_on) {
            const size_t DH = tr->DH, W = tr->attn_W;
            WuBuAttnLayerDev ap;
            wubu_attn_layer_ptrs(tr, l, &ap);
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
            if (wubu_cuda_dev_gemm(tr->d_dx, w_o, ap.dy, T, D, D, false, false,
                                   D, D, D, 1.0f, 0.0f) != 0) return -1;
            if (wubu_cuda_dev_gemm(tr->d_dx, ap.y,
                                   tr->d_grad + base + tr->lo_w_o,
                                   D, D, T, true, false, D, D, D,
                                   1.0f, 1.0f) != 0) return -1;
            if (cudaMemset(ap.dq, 0, TD * sizeof(double)) != cudaSuccess) return -1;
            if (cudaMemset(ap.dk, 0, TD * sizeof(double)) != cudaSuccess) return -1;
            if (cudaMemset(ap.dv, 0, TD * sizeof(double)) != cudaSuccess) return -1;
            if (tr->attn_nnest) {
                if (cudaMemset(ap.dkN, 0,
                               tr->attn_nnest * D * sizeof(double)) != cudaSuccess)
                    return -1;
                if (cudaMemset(ap.dvN, 0,
                               tr->attn_nnest * D * sizeof(double)) != cudaSuccess)
                    return -1;
            }
            if (cudaMemset(ap.dbeta, 0, H * sizeof(double)) != cudaSuccess) return -1;
            if (cudaMemset(ap.dch, 0, H * sizeof(double)) != cudaSuccess) return -1;
            wubu_t_attn_row_bwd_kernel<<<(unsigned int)H, 1u>>>(
                ap.q, ap.k, ap.v, ap.knest, ap.vnest, ap.probs, ap.y, ap.dy,
                log_beta, ap.dq, ap.dk, ap.dv, ap.dkN, ap.dvN, ap.dbeta, ap.dch,
                T, W, tr->attn_max_slots, H, DH, tr->attn_use_nest, ac,
                1e-9, 1e-12, 20.0);
            if (cuda_launch_checked() != 0) return -1;
            if (tr->attn_use_nest) {
                wubu_t_attn_nest_bwd_kernel<<<(unsigned int)H, 1u>>>(
                    ap.k, ap.v, ap.knest, ap.vnest, ap.dk, ap.dv,
                    ap.dkN, ap.dvN, T, W, H, DH, tr->attn_use_nest, ac,
                    tr->attn_rho, 1e-12, ap.dch);
                if (cuda_launch_checked() != 0) return -1;
            }
            wubu_t_attn_lift_bwd_kernel<<<(unsigned int)H, 1u>>>(
                ap.Uq, ap.dq, ap.dk, ap.dv, ap.dUqF, ap.dUkF, ap.dUvF,
                T, H, DH, ac, tr->attn_tau, ap.dch);
            if (cuda_launch_checked() != 0) return -1;
            if (wubu_cuda_dev_gemm(ap.dUqF, ap.xn_a,
                                   tr->d_grad + base + tr->lo_w_q,
                                   D, D, T, true, false, D, D, D,
                                   1.0f, 1.0f) != 0) return -1;
            if (wubu_cuda_dev_gemm(ap.dUkF, ap.xn_a,
                                   tr->d_grad + base + tr->lo_w_k,
                                   D, D, T, true, false, D, D, D,
                                   1.0f, 1.0f) != 0) return -1;
            if (wubu_cuda_dev_gemm(ap.dUvF, ap.xn_a,
                                   tr->d_grad + base + tr->lo_w_v,
                                   D, D, T, true, false, D, D, D,
                                   1.0f, 1.0f) != 0) return -1;
            if (wubu_cuda_dev_gemm(ap.dUqF, w_q, ap.dxn, T, D, D, false, false,
                                   D, D, D, 1.0f, 0.0f) != 0) return -1;
            if (wubu_cuda_dev_gemm(ap.dUkF, w_k, ap.dxn, T, D, D, false, false,
                                   D, D, D, 1.0f, 1.0f) != 0) return -1;
            if (wubu_cuda_dev_gemm(ap.dUvF, w_v, ap.dxn, T, D, D, false, false,
                                   D, D, D, 1.0f, 1.0f) != 0) return -1;
            wubu_t_rmsnorm_bwd_kernel<<<(unsigned int)T, 128u>>>(
                ap.attn_x, ln_a, ap.rrms_a, ap.dxn, tr->d_dx,
                tr->d_grad + base + tr->lo_ln_attn, D);
            if (cuda_launch_checked() != 0) return -1;
            wubu_t_attn_beta_grad_kernel<<<WUBU_CUDA_GRID(H, 128u), 128u>>>(
                ap.dbeta, log_beta, tr->d_grad + base + tr->lo_log_beta_attn,
                H, 20.0);
            if (cuda_launch_checked() != 0) return -1;
            wubu_t_attn_alpha_grad_kernel<<<1u, 1u>>>(
                ap.dch, H, tr->d_grad + base + tr->lo_alpha_c_attn,
                tr->attn_c_min, tr->attn_c_max, (double)alpha_f);
            if (cuda_launch_checked() != 0) return -1;
        }

        /* w_out backward: dw_out = dx^T @ y ; dyt = dx @ w_out */
        if (wubu_cuda_dev_gemm(tr->d_dx, y, tr->d_grad + base + tr->lo_w_out,
                               D, D, T, true, false, D, D, D, 1.0f, 0.0f) != 0) return -1;
        if (wubu_cuda_dev_gemm(tr->d_dx, w_out, tr->d_dy,
                               T, D, D, false, false, D, D, D, 1.0f, 0.0f) != 0) return -1;

        cudaMemsetAsync(tr->d_ch, 0, H * sizeof(double));
        wubu_t_readout_bwd_kernel<<<WUBU_CUDA_GRID(T * H, 128u), 128u>>>(
            h, tr->d_dy, tr->d_dy, tr->d_ch, T, H, DH, tr->curve[l], w_conf);
        if (cuda_launch_checked() != 0) return -1;

        wubu_t_ball_bwd_kernel<<<(unsigned int)H, 1u>>>(
            a, u, h, tr->d_dy, tr->d_dt2, tr->d_dt3,
            tr->d_grad + base + tr->lo_b_decay, tr->d_ch,
            T, H, DH, tr->curve[l], tr->tangent_beta);
        if (cuda_launch_checked() != 0) return -1;

        wubu_t_alpha_grad_kernel<<<1, 1u>>>(
            tr->d_ch, alpha_c, tr->d_grad + base + tr->lo_alpha_c, H);
        if (cuda_launch_checked() != 0) return -1;

        {
            unsigned int half = (unsigned int)(DH / 2u);
            size_t n = T * H * (size_t)half;
            if (n > 0u)
                wubu_t_rope_kernel<<<WUBU_CUDA_GRID(n, 256u), 256u>>>(
                    tr->d_dt2, T, H, DH, tr->rope_base, tr->ctx_scale, 1);
            if (cuda_launch_checked() != 0) return -1;
        }

        if (wubu_cuda_dev_gemm(tr->d_dt2, xc, tr->d_grad + base + tr->lo_w_in,
                               D, D, T, true, false, D, D, D, 1.0f, 0.0f) != 0) return -1;
        if (wubu_cuda_dev_gemm(tr->d_dt3, xc, tr->d_grad + base + tr->lo_w_decay,
                               D, D, T, true, false, D, D, D, 1.0f, 0.0f) != 0) return -1;

        if (wubu_cuda_dev_gemm(tr->d_dt2, w_in, tr->d_dxc,
                               T, D, D, false, false, D, D, D, 1.0f, 0.0f) != 0) return -1;
        if (wubu_cuda_dev_gemm(tr->d_dt3, w_decay, tr->d_dxc,
                               T, D, D, false, false, D, D, D, 1.0f, 1.0f) != 0) return -1;

        if (tr->delta_on) {
            const size_t R = tr->delta_R, DR = tr->delta_DR;
            WuBuDeltaLayerDev dp;
            wubu_delta_layer_ptrs(tr, l, &dp);
            if (wubu_cuda_dev_gemm(tr->d_dx,
                                   tr->d_params + base + tr->lo_delta_wo,
                                   dp.dout, T, DR, D, false, false, D, DR, DR,
                                   1.0f, 0.0f) != 0) return -1;
            if (cudaMemset(dp.dba, 0, H * sizeof(double)) != cudaSuccess) return -1;
            if (cudaMemset(dp.dbb, 0, H * sizeof(double)) != cudaSuccess) return -1;
            wubu_t_delta_bwd_kernel<<<(unsigned int)H, 1u>>>(
                dp.kraw, dp.qraw, dp.vv, dp.alpha, dp.beta, dp.state, dp.dout,
                dp.dkraw, dp.dqraw, dp.dvv, dp.dza, dp.dzb, dp.dba, dp.dbb,
                T, H, R);
            if (cuda_launch_checked() != 0) return -1;
            wubu_t_delta_bias_grad_kernel<<<WUBU_CUDA_GRID(H, 128u), 128u>>>(
                dp.dba, dp.dbb,
                tr->d_grad + base + tr->lo_delta_ba,
                tr->d_grad + base + tr->lo_delta_bb, H);
            if (cuda_launch_checked() != 0) return -1;
            if (wubu_cuda_dev_gemm(tr->d_dx, dp.o_all,
                                   tr->d_grad + base + tr->lo_delta_wo,
                                   D, DR, T, true, false, D, DR, DR,
                                   1.0f, 1.0f) != 0) return -1;
            if (wubu_cuda_dev_gemm(dp.dkraw, xc,
                                   tr->d_grad + base + tr->lo_delta_wk,
                                   DR, D, T, true, false, DR, D, D,
                                   1.0f, 1.0f) != 0) return -1;
            if (wubu_cuda_dev_gemm(dp.dqraw, xc,
                                   tr->d_grad + base + tr->lo_delta_wq,
                                   DR, D, T, true, false, DR, D, D,
                                   1.0f, 1.0f) != 0) return -1;
            if (wubu_cuda_dev_gemm(dp.dvv, xc,
                                   tr->d_grad + base + tr->lo_delta_wv,
                                   DR, D, T, true, false, DR, D, D,
                                   1.0f, 1.0f) != 0) return -1;
            if (wubu_cuda_dev_gemm(dp.dza, xc,
                                   tr->d_grad + base + tr->lo_delta_wa,
                                   H, D, T, true, false, H, D, D,
                                   1.0f, 1.0f) != 0) return -1;
            if (wubu_cuda_dev_gemm(dp.dzb, xc,
                                   tr->d_grad + base + tr->lo_delta_wb,
                                   H, D, T, true, false, H, D, D,
                                   1.0f, 1.0f) != 0) return -1;
            if (wubu_cuda_dev_gemm(dp.dkraw,
                                   tr->d_params + base + tr->lo_delta_wk,
                                   tr->d_dxc, T, D, DR, false, false, DR, D, D,
                                   1.0f, 1.0f) != 0) return -1;
            if (wubu_cuda_dev_gemm(dp.dqraw,
                                   tr->d_params + base + tr->lo_delta_wq,
                                   tr->d_dxc, T, D, DR, false, false, DR, D, D,
                                   1.0f, 1.0f) != 0) return -1;
            if (wubu_cuda_dev_gemm(dp.dvv,
                                   tr->d_params + base + tr->lo_delta_wv,
                                   tr->d_dxc, T, D, DR, false, false, DR, D, D,
                                   1.0f, 1.0f) != 0) return -1;
            if (wubu_cuda_dev_gemm(dp.dza,
                                   tr->d_params + base + tr->lo_delta_wa,
                                   tr->d_dxc, T, D, H, false, false, H, D, D,
                                   1.0f, 1.0f) != 0) return -1;
            if (wubu_cuda_dev_gemm(dp.dzb,
                                   tr->d_params + base + tr->lo_delta_wb,
                                   tr->d_dxc, T, D, H, false, false, H, D, D,
                                   1.0f, 1.0f) != 0) return -1;
        }

        cudaMemsetAsync(tr->d_dxn1, 0, TD * sizeof(float));
        wubu_t_conv1d_silu_bwd_kernel<<<WUBU_CUDA_GRID(TD, 256u), 256u>>>(
            xn1, conv_w, cz, tr->d_dxc, tr->d_dxn1,
            tr->d_grad + base + tr->lo_conv_w, tr->d_grad + base + tr->lo_conv_b,
            T, D);
        if (cuda_launch_checked() != 0) return -1;

        wubu_t_rmsnorm_bwd_kernel<<<(unsigned int)T, 128u>>>(
            x_in, ln1, rrms1, tr->d_dxn1, tr->d_dx,
            tr->d_grad + base + tr->lo_ln1, D);
        if (cuda_launch_checked() != 0) return -1;
    }

    /* embedding gradient: grad_emb[tok[t]] += dx[t] */
    {
        size_t n = TD;
        wubu_t_embed_bwd_kernel<<<WUBU_CUDA_GRID(n, 256u), 256u>>>(
            tr->d_tok, tr->d_dx, tr->d_grad + tr->off_emb, T, D);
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
    } else if (cfg->n_loops > 1u) {
        why = "looped schedule (n_loops>1) unsupported by CUDA trainer";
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
    } else if (cfg->ssm_mask != 0u) {
        why = "hybrid ball-SSM mask unsupported by CUDA trainer";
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
    } else if (cfg->loxorel != 0u || cfg->mp2s != 0u ||
               cfg->einstein_readout != 0u) {
        why = "loxorel / mp2s / einstein readout unsupported by CUDA trainer";
    } else if (cfg->product_head_split != 0u || cfg->shell_topk != 0u ||
               cfg->ternary_proj != 0u) {
        why = "shell top-k / ternary projection unsupported by CUDA trainer";
    } else if (cfg->attn_diff != 0u || cfg->attn_mix_gate != 0u ||
               cfg->attn_kv_groups != 0u || cfg->mla_rank != 0u) {
        why = "attention-family options unsupported by CUDA trainer";
    } else if (cfg->opt_type != (uint32_t)WUBU_OPT_ADAMW &&
               cfg->opt_type != (uint32_t)WUBU_OPT_MUON) {
        why = "unsupported optimizer for CUDA trainer (AdamW/Muon only)";
    } else if (!(cfg->rope_base > 0.0f)) {
        why = "RoPE base must be > 0";
    } else if (cfg->rope_yarn_scale > 1.0f || cfg->rope_yarn_orig_ctx != 0u ||
               cfg->max_ctx != 0u) {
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
    }
    if (reason) *reason = why;
    return why == NULL ? 1 : 0;
}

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
        m->off_lm_w == SIZE_MAX) {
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
    tr->c_min_base = (m->cfg.c_min_base > 0.0f) ? (double)m->cfg.c_min_base : 0.05;
    tr->c_min_ratio = (m->cfg.c_min_ratio > 0.0f) ? (double)m->cfg.c_min_ratio : 1.6180339887498949;
    tr->tangent_beta = (double)m->cfg.tangent_beta;
    tr->lambda_conf = (m->cfg.lambda_conf > 0.0f) ? (double)m->cfg.lambda_conf : 0.0;
    tr->rope_base = m->cfg.rope_base;
    tr->ctx_scale = m->cfg.ctx_scale;
    tr->ffn_kind = 0;
    if (m->cfg.ffn_act == 1u) tr->ffn_kind = 1;
    else if (m->cfg.ffn_act == 2u) tr->ffn_kind = 2;
    else if (m->cfg.ffn_act == 3u) tr->ffn_kind = 3;
    else if (m->cfg.fast_silu != 0u) tr->ffn_kind = 4;
    tr->ffn_topk = (m->cfg.ffn_topk > 0u && (size_t)m->cfg.ffn_topk < (size_t)m->cfg.d_ff)
                   ? (size_t)m->cfg.ffn_topk : 0u;
    tr->logit_softcap = (m->cfg.logit_softcap > 0.0f) ? (double)m->cfg.logit_softcap : 0.0;
    tr->z_loss = (m->cfg.z_loss > 0.0f) ? (double)m->cfg.z_loss : 0.0;
    tr->d_tmask = NULL;
    tr->attn_on = (m->cfg.attn_window > 0u) ? 1 : 0;
    tr->attn_W = (size_t)m->cfg.attn_window;
    tr->attn_c_min = (double)m->cfg.attn_c_min;
    tr->attn_c_max = (double)m->cfg.attn_c_max;
    tr->attn_tau = (double)m->cfg.attn_tangent_beta;
    tr->attn_rho = (double)m->cfg.attn_nest_decay;
    tr->attn_use_nest = 0;
    tr->attn_max_slots = 0u;
    tr->attn_nnest = 0u;
    tr->d_attn_scr = NULL;
    tr->d_attn_dbl = NULL;
    tr->lo_ln_attn = m->lo_ln_attn;
    tr->lo_w_q = m->lo_w_q;
    tr->lo_w_k = m->lo_w_k;
    tr->lo_w_v = m->lo_w_v;
    tr->lo_w_o = m->lo_w_o;
    tr->lo_alpha_c_attn = m->lo_alpha_c_attn;
    tr->lo_log_beta_attn = m->lo_log_beta_attn;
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
    if (tr->delta_on) {
        uint32_t r = (m->cfg.delta_rank > 0u) ? m->cfg.delta_rank
                                              : (m->cfg.n_heads > 0u
                                                 ? (m->cfg.d_model / m->cfg.n_heads) : 0u);
        if (r > 64u) r = 64u;
        tr->delta_R = (size_t)r;
        tr->delta_DR = tr->H * tr->delta_R;
    }
    tr->opt_type = m->cfg.opt_type;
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

    const size_t T = tr->T, D = tr->D, F = tr->F, L = tr->L, V = tr->V, H = tr->H;
    const size_t TD = T * D;
    const size_t TF = T * F;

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
        (L + 1u) * TD                /* d_x */
        + 9u * L * TD                /* d_xn1 d_cz d_xc d_u d_a d_h d_y d_x1 d_xn2 */
        + 3u * L * TF                /* d_g d_up d_mnode */
        + 2u * L * T                 /* d_rrms1 d_rrms2 */
        + TD + T + T * V             /* d_xf d_rrmsf d_logits */
        + 9u * TD                    /* d_dx d_dy d_dt1 d_dt2 d_dt3 d_dxf d_dxn2 d_dxc d_dxn1 */
        + 3u * TF;                   /* d_dm d_df1 d_df2 */

    void *allocs[20];
    int n_alloc = 0;
    float *slab = NULL;
    if (cudaMalloc((void **)&slab, float_elems * sizeof(float)) != cudaSuccess) goto fail;
    allocs[n_alloc++] = slab;
    tr->device_bytes += float_elems * sizeof(float);

    if (cudaMalloc((void **)&tr->d_params, tr->n_params * sizeof(float)) != cudaSuccess) goto fail;
    allocs[n_alloc++] = tr->d_params;
    if (cudaMalloc((void **)&tr->d_grad, tr->n_params * sizeof(float)) != cudaSuccess) goto fail;
    allocs[n_alloc++] = tr->d_grad;
    if (cudaMalloc((void **)&tr->d_grad_acc, tr->n_params * sizeof(float)) != cudaSuccess) goto fail;
    allocs[n_alloc++] = tr->d_grad_acc;
    if (cudaMalloc((void **)&tr->d_m, tr->n_params * sizeof(float)) != cudaSuccess) goto fail;
    allocs[n_alloc++] = tr->d_m;
    if (cudaMalloc((void **)&tr->d_v, tr->n_params * sizeof(float)) != cudaSuccess) goto fail;
    allocs[n_alloc++] = tr->d_v;
    if (cudaMalloc((void **)&tr->d_tok, T + 1u) != cudaSuccess) goto fail;
    allocs[n_alloc++] = tr->d_tok;
    if (cudaMalloc((void **)&tr->d_ch, H * sizeof(double)) != cudaSuccess) goto fail;
    allocs[n_alloc++] = tr->d_ch;
    if (cudaMalloc((void **)&tr->d_scalar, 4u * sizeof(double)) != cudaSuccess) goto fail;
    allocs[n_alloc++] = tr->d_scalar;
    tr->device_bytes += 5u * tr->n_params * sizeof(float) + (T + 1u)
                      + H * sizeof(double) + 4u * sizeof(double);

    {
        float *p = slab;
        tr->d_x = p; p += (L + 1u) * TD;
        tr->d_xn1 = p; p += L * TD;
        tr->d_cz = p; p += L * TD;
        tr->d_xc = p; p += L * TD;
        tr->d_u = p; p += L * TD;
        tr->d_a = p; p += L * TD;
        tr->d_h = p; p += L * TD;
        tr->d_y = p; p += L * TD;
        tr->d_x1 = p; p += L * TD;
        tr->d_xn2 = p; p += L * TD;
        tr->d_rrms1 = p; p += L * T;
        tr->d_rrms2 = p; p += L * T;
        tr->d_g = p; p += L * TF;
        tr->d_up = p; p += L * TF;
        tr->d_mnode = p; p += L * TF;
        tr->d_xf = p; p += TD;
        tr->d_rrmsf = p; p += T;
        tr->d_logits = p; p += T * V;
        tr->d_dx = p; p += TD;
        tr->d_dy = p; p += TD;
        tr->d_dt1 = p; p += TD;
        tr->d_dt2 = p; p += TD;
        tr->d_dt3 = p; p += TD;
        tr->d_dxf = p; p += TD;
        tr->d_dxn2 = p; p += TD;
        tr->d_dxc = p; p += TD;
        tr->d_dxn1 = p; p += TD;
        tr->d_dm = p; p += TF;
        tr->d_df1 = p; p += TF;
        tr->d_df2 = p; p += TF;
    }

    if (cudaMemcpy(tr->d_params, m->params, tr->n_params * sizeof(float),
                   cudaMemcpyHostToDevice) != cudaSuccess) goto fail;
    if (cudaMemcpy(tr->d_m, m->opt_m, tr->n_params * sizeof(float),
                   cudaMemcpyHostToDevice) != cudaSuccess) goto fail;
    if (cudaMemcpy(tr->d_v, m->opt_v, tr->n_params * sizeof(float),
                   cudaMemcpyHostToDevice) != cudaSuccess) goto fail;
    if (cudaMemset(tr->d_grad, 0, tr->n_params * sizeof(float)) != cudaSuccess) goto fail;
    if (tr->ffn_topk > 0u) {
        if (cudaMalloc((void **)&tr->d_tmask, TF) != cudaSuccess) goto fail;
        allocs[n_alloc++] = tr->d_tmask;
        tr->device_bytes += TF;
    }
    if (tr->opt_type == (uint32_t)WUBU_OPT_MUON) {
        if (cudaMalloc((void **)&tr->d_muon,
                       tr->n_params * sizeof(float)) != cudaSuccess) goto fail;
        allocs[n_alloc++] = tr->d_muon;
        if (cudaMemcpy(tr->d_muon, m->opt_muon, tr->n_params * sizeof(float),
                       cudaMemcpyHostToDevice) != cudaSuccess) goto fail;
        tr->device_bytes += tr->n_params * sizeof(float);
        tr->ns_max_mn = (F * D > D * D) ? (F * D) : (D * D);
        tr->ns_max_mm = D * D;
        size_t ns_floats = 3u * tr->ns_max_mn + 3u * tr->ns_max_mm + 8u;
        if (cudaMalloc((void **)&tr->d_ns_scratch,
                       ns_floats * sizeof(float)) != cudaSuccess) goto fail;
        allocs[n_alloc++] = tr->d_ns_scratch;
        tr->device_bytes += ns_floats * sizeof(float);
    }
    if (tr->attn_on) {
        size_t n_f = tr->L * wubu_attn_layer_floats(T, D, H, tr->attn_max_slots);
        size_t n_d = tr->L * wubu_attn_layer_doubles(T, D,
                        tr->attn_nnest ? tr->attn_nnest : 1u, H);
        if (cudaMalloc((void **)&tr->d_attn_scr, n_f * sizeof(float)) != cudaSuccess)
            goto fail;
        allocs[n_alloc++] = tr->d_attn_scr;
        if (cudaMalloc((void **)&tr->d_attn_dbl, n_d * sizeof(double)) != cudaSuccess)
            goto fail;
        allocs[n_alloc++] = tr->d_attn_dbl;
        tr->device_bytes += n_f * sizeof(float) + n_d * sizeof(double);
    }
    if (tr->delta_on) {
        size_t n_f = tr->L * wubu_delta_layer_floats(T, tr->delta_DR, H, tr->delta_R);
        size_t n_d = tr->L * 2u * H;
        if (cudaMalloc((void **)&tr->d_delta_scr, n_f * sizeof(float)) != cudaSuccess)
            goto fail;
        allocs[n_alloc++] = tr->d_delta_scr;
        if (cudaMalloc((void **)&tr->d_delta_dbl, n_d * sizeof(double)) != cudaSuccess)
            goto fail;
        allocs[n_alloc++] = tr->d_delta_dbl;
        tr->device_bytes += n_f * sizeof(float) + n_d * sizeof(double);
    }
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
    const int accumulate = (n_windows > 1u);
    if (accumulate &&
        cudaMemset(tr->d_grad_acc, 0, tr->n_params * sizeof(float)) != cudaSuccess)
        return -1;

    double loss_before = 0.0, bn2_before = 0.0;
    for (size_t w = 0; w < n_windows; w++) {
        if (cudaMemcpy(tr->d_tok, tokens + w * window, window,
                       cudaMemcpyHostToDevice) != cudaSuccess) return -1;
        tr->h2d_bytes += (unsigned long long)window;
        if (cudaMemset(tr->d_grad, 0, tr->n_params * sizeof(float)) != cudaSuccess)
            return -1;
        if (cudaMemset(tr->d_scalar, 0, 4u * sizeof(double)) != cudaSuccess)
            return -1;

        if (wubu_cuda_trainer_forward(tr, T, w_conf) != 0) return -1;
        double loss_w = 0.0, bn2_w = 0.0;
        if (cudaMemcpy(&loss_w, tr->d_scalar, sizeof(double),
                       cudaMemcpyDeviceToHost) != cudaSuccess) return -1;
        if (cudaMemcpy(&bn2_w, tr->d_scalar + 1, sizeof(double),
                       cudaMemcpyDeviceToHost) != cudaSuccess) return -1;
        tr->d2h_bytes += 2u * sizeof(double);
        if (!isfinite(loss_w) || !isfinite(bn2_w)) return -2;
        loss_before += loss_w;
        if (bn2_w > bn2_before) bn2_before = bn2_w;

        if (wubu_cuda_trainer_backward(tr, T, w_conf) != 0) return -1;
        if (accumulate) {
            unsigned int block = 256u;
            unsigned int grid = WUBU_CUDA_GRID(tr->n_params, block);
            if (grid > 65535u) grid = 65535u;
            wubu_t_grad_accum_kernel<<<grid, block>>>(
                tr->d_grad, tr->d_grad_acc, tr->n_params, inv_windows);
            if (cuda_launch_checked() != 0) return -1;
        }
    }
    loss_before *= inv_windows;

    float *active_grad = accumulate ? tr->d_grad_acc : tr->d_grad;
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
    }
    const double beta1 = ac.beta1, beta2 = ac.beta2, eps = ac.eps;
    const double inv_bc1 = 1.0 / (1.0 - pow(beta1, (double)tr->adam_step));
    const double inv_bc2 = 1.0 / (1.0 - pow(beta2, (double)tr->adam_step));
    const double step_lr = lr * inv_bc1;
    const double step_lr_w = step_lr * mup_width_scale;
    const double wd_mul = (ac.weight_decay > 0.0) ? (1.0 - lr * ac.weight_decay) : 1.0;
    const int do_wd = (ac.weight_decay > 0.0) ? 1 : 0;

    if (wubu_cuda_adamw_seg(tr, active_grad, tr->off_emb,
                            tr->off_layers - tr->off_emb, clip_scale, beta1,
                            beta2, inv_bc2, step_lr, eps, 1.0, 0) != 0)
        return -1;
    for (size_t l = 0; l < tr->L; l++) {
        size_t base = tr->off_layers + l * tr->layer_stride;
        if (wubu_cuda_adamw_seg(tr, active_grad, base, tr->lo_w_in,
                                clip_scale, beta1, beta2, inv_bc2, step_lr,
                                eps, 1.0, 0) != 0) return -1;
        if (!use_muon &&
            wubu_cuda_adamw_seg(tr, active_grad, base + tr->lo_w_in,
                                tr->lo_b_decay - tr->lo_w_in, clip_scale,
                                beta1, beta2, inv_bc2, step_lr_w, eps,
                                wd_mul, do_wd) != 0) return -1;
        if (wubu_cuda_adamw_seg(tr, active_grad, base + tr->lo_b_decay,
                                tr->lo_w_out - tr->lo_b_decay, clip_scale,
                                beta1, beta2, inv_bc2, step_lr, eps,
                                1.0, 0) != 0) return -1;
        if (!use_muon &&
            wubu_cuda_adamw_seg(tr, active_grad, base + tr->lo_w_out,
                                tr->lo_alpha_c - tr->lo_w_out, clip_scale,
                                beta1, beta2, inv_bc2, step_lr_w, eps,
                                wd_mul, do_wd) != 0) return -1;
        if (wubu_cuda_adamw_seg(tr, active_grad, base + tr->lo_alpha_c, 1u,
                                clip_scale, beta1, beta2, inv_bc2, step_lr,
                                eps, 1.0, 0) != 0) return -1;
        if (wubu_cuda_adamw_seg(tr, active_grad, base + tr->lo_ln2,
                                tr->lo_w_gate - tr->lo_ln2, clip_scale,
                                beta1, beta2, inv_bc2, step_lr, eps,
                                1.0, 0) != 0) return -1;
        if (!use_muon &&
            wubu_cuda_adamw_seg(tr, active_grad, base + tr->lo_w_gate,
                                tr->lo_w_down + tr->D * tr->F - tr->lo_w_gate,
                                clip_scale, beta1, beta2, inv_bc2, step_lr_w,
                                eps, wd_mul, do_wd) != 0) return -1;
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
                if (wubu_cuda_adamw_seg(tr, active_grad, base + pos, attn_w_len,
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
    if (wubu_cuda_adamw_seg(tr, active_grad, tr->off_lm_w,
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

    /* Recompute the post-update loss over the same batch of windows. */
    double loss_after = 0.0, bn2_after = 0.0;
    for (size_t w = 0; w < n_windows; w++) {
        if (w + 1u != n_windows) {
            if (cudaMemcpy(tr->d_tok, tokens + w * window, window,
                           cudaMemcpyHostToDevice) != cudaSuccess) return -1;
            tr->h2d_bytes += (unsigned long long)window;
        }
        if (cudaMemset(tr->d_scalar, 0, 4u * sizeof(double)) != cudaSuccess)
            return -1;
        if (wubu_cuda_trainer_forward(tr, T, w_conf) != 0) return -1;
        double loss_w = 0.0, bn2_w = 0.0;
        if (cudaMemcpy(&loss_w, tr->d_scalar, sizeof(double),
                       cudaMemcpyDeviceToHost) != cudaSuccess) return -1;
        if (cudaMemcpy(&bn2_w, tr->d_scalar + 1, sizeof(double),
                       cudaMemcpyDeviceToHost) != cudaSuccess) return -1;
        tr->d2h_bytes += 2u * sizeof(double);
        if (!isfinite(loss_w) || !isfinite(bn2_w)) return -2;
        loss_after += loss_w;
        if (bn2_w > bn2_after) bn2_after = bn2_w;
    }
    loss_after *= inv_windows;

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
    out->decreased = (loss_after < loss_before);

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
    return wubu_cuda_trainer_step_impl(tr, tokens, 1u, seq_len, lr, grad_clip,
                                       adamw_cfg, out);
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
    if (tr->d_delta_scr) cudaFree(tr->d_delta_scr);
    if (tr->d_delta_dbl) cudaFree(tr->d_delta_dbl);
    if (tr->d_ch) cudaFree(tr->d_ch);
    if (tr->d_scalar) cudaFree(tr->d_scalar);
    if (tr->d_x) cudaFree(tr->d_x);
    free(tr);
}


