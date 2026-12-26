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

/* ------------------------------------------------------------------------- */
/* Numerically stable double precision helpers                                */
/* ------------------------------------------------------------------------- */

static __device__ __forceinline__ double d_tanh_over_u(double u)
{
    double u2 = u * u;
    if (u2 < 1e-8) return 1.0 - u2 / 3.0;
    return tanh(u) / u;
}

static __device__ __forceinline__ double d_tanh_over_u_deriv(double u)
{
    double u2 = u * u;
    if (u2 < 1e-8) return -2.0 * u / 3.0;
    double th = tanh(u);
    return (u * (1.0 - th * th) - th) / u2;
}

static __device__ __forceinline__ double d_atanh_over_u(double u)
{
    double u2 = u * u;
    if (u2 < 1e-8) return 1.0 + u2 / 3.0;
    return atanh(u) / u;
}

static __device__ __forceinline__ double d_atanh_over_u_deriv(double u)
{
    double u2 = u * u;
    if (u2 < 1e-8) return 2.0 * u / 3.0;
    double a = atanh(u);
    return (u / (1.0 - u2) - a) / u2;
}

static __device__ __forceinline__ double d_domain_limit(float domain_eps)
{
    double eps = (domain_eps > 0.0f) ? (double)domain_eps : (double)FLT_EPSILON;
    double lim = 1.0 - eps;
    if (!(lim < 1.0)) lim = 1.0 - (double)FLT_EPSILON;
    return lim;
}

static __device__ __forceinline__ double d_delta_floor(double v)
{
    return (v > 0.0) ? v : (double)FLT_MIN;
}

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

    double dc = (double)c_in;
    double A = 1.0 + 2.0 * dc * (double)uv + dc * (double)vv;
    double B = 1.0 - dc * (double)uu;
    double D = 1.0 + 2.0 * dc * (double)uv + dc * dc * (double)uu * (double)vv;
    if (!(D > 0.0)) D = (double)FLT_MIN;
    double ca = A / D;
    double cb = B / D;

    float l_n2 = 0.0f;
    for (size_t i = (size_t)tid; i < dim; i += (size_t)nt) {
        float x = (float)(ca * (double)ur[i] + cb * (double)vr[i]);
        orow[i] = x;
        l_n2 += x * x;
    }
    if (clamp) {
        float n2 = wubu_block_sum(l_n2, smem, tid, nt);
        float lim2 = max_norm * max_norm;
        if (n2 > lim2 && n2 > 0.0f) {
            float scale = max_norm / sqrtf(n2);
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
    double r = sqrt((double)(n2 > 0.0f ? n2 : 0.0f));
    double sc = sqrt((double)c_in);
    double factor = d_tanh_over_u(sc * r);
    float f = (float)factor;

    float l_out2 = 0.0f;
    for (size_t i = (size_t)tid; i < dim; i += (size_t)nt) {
        float x = f * vr[i];
        orow[i] = x;
        l_out2 += x * x;
    }
    if (clamp) {
        float total = wubu_block_sum(l_out2, smem, tid, nt);
        float lim2 = max_norm * max_norm;
        if (total > lim2 && total > 0.0f) {
            float scale = max_norm / sqrtf(total);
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
    double sc = sqrt((double)c_in);
    double u = sc * sqrt((double)(n2 > 0.0f ? n2 : 0.0f));
    double lim = d_domain_limit(domain_eps);
    if (u > lim) u = lim;
    double factor = d_atanh_over_u(u);
    float f = (float)factor;
    for (size_t i = (size_t)tid; i < dim; i += (size_t)nt) {
        orow[i] = f * yr[i];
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

    double r = sqrt((double)(n2 > 0.0f ? n2 : 0.0f));
    double sc = sqrt((double)c_in);
    if (r <= 0.0) {
        for (size_t i = (size_t)tid; i < dim; i += (size_t)nt) dvr[i] = dyr[i];
        if (dc_out != nullptr && tid == 0) dc_out[row] = 0.0f;
        return;
    }
    double u = sc * r;
    double g = d_tanh_over_u(u);
    double gp = d_tanh_over_u_deriv(u);
    double coef = gp * (sc / r) * (double)dot;
    double dcv = gp * (r / (2.0 * sc)) * (double)dot;
    for (size_t i = (size_t)tid; i < dim; i += (size_t)nt) {
        dvr[i] = (float)(g * (double)dyr[i] + coef * (double)vr[i]);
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

    double r = sqrt((double)(n2 > 0.0f ? n2 : 0.0f));
    double sc = sqrt((double)c_in);
    if (r <= 0.0) {
        for (size_t i = (size_t)tid; i < dim; i += (size_t)nt) outr[i] = dyr[i];
        if (dc_out != nullptr && tid == 0) dc_out[row] = 0.0f;
        return;
    }
    double u = sc * r;
    double lim = d_domain_limit(domain_eps);
    if (u > lim) u = lim;
    double h = d_atanh_over_u(u);
    double hp = d_atanh_over_u_deriv(u);
    double coef = hp * (sc / r) * (double)dot;
    double dcv = hp * (r / (2.0 * sc)) * (double)dot;
    for (size_t i = (size_t)tid; i < dim; i += (size_t)nt) {
        outr[i] = (float)(h * (double)dyr[i] + coef * (double)yr[i]);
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
        double dc = (double)c_in;
        double A = d_delta_floor(1.0 - dc * (double)xx);
        double B = d_delta_floor(1.0 - dc * (double)yy);
        double delta = 2.0 * dc * (double)d2 / (A * B);
        double dist = 2.0 * asinh(sqrt(0.5 * delta)) / sqrt(dc);
        out[row] = (float)dist;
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
    double e = (eps > 0.0f) ? (double)eps : (double)FLT_EPSILON;
    double mean = (double)ss / (double)dim + e;
    if (!(mean > 0.0)) mean = (double)FLT_MIN;
    double r = 1.0 / sqrt(mean);
    if (rrms_out != nullptr && tid == 0) rrms_out[row] = (float)r;
    float rf = (float)r;
    for (size_t i = (size_t)tid; i < dim; i += (size_t)nt) {
        orow[i] = xr[i] * rf * weight[i];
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
        float l_ss = 0.0f;
        for (size_t i = (size_t)tid; i < dim; i += (size_t)nt) {
            float v = xr[i];
            l_ss += v * v;
        }
        float ss = wubu_block_sum(l_ss, smem, tid, nt);
        double e = (eps > 0.0f) ? (double)eps : (double)FLT_EPSILON;
        double mean = (double)ss / (double)dim + e;
        if (!(mean > 0.0)) mean = (double)FLT_MIN;
        r = 1.0 / sqrt(mean);
    }

    float l_dot = 0.0f;
    for (size_t i = (size_t)tid; i < dim; i += (size_t)nt) {
        l_dot += dyr[i] * weight[i] * xr[i];
    }
    float dot = wubu_block_sum(l_dot, smem, tid, nt);
    double scf = r * r * (double)dot / (double)dim;
    for (size_t i = (size_t)tid; i < dim; i += (size_t)nt) {
        double xv = (double)xr[i];
        double g = (double)dyr[i];
        dxr[i] = (float)(r * (g * (double)weight[i] - xv * scf));
        if (dw != nullptr) {
            atomicAdd(&dw[i], (float)(g * xv * r));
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
                val = transA ? A[gk * lda + gr] : A[gr * lda + gk];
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
                val = transB ? B[gc * ldb + gk] : B[gk * ldb + gc];
            }
            Bs[idx] = val;
        }
        __syncthreads();
        for (int k = 0; k < TK; k++) {
            acc += As[ty * TK + k] * Bs[k * TN + tx];
        }
        __syncthreads();
    }
    size_t gr = row0 + (size_t)ty;
    size_t gc = col0 + (size_t)tx;
    if (gr < M && gc < N) {
        float outv = alpha * acc;
        if (beta != 0.0f) outv += beta * C[gr * ldc + gc];
        C[gr * ldc + gc] = outv;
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
    snprintf(info->name, sizeof(info->name), "%s", prop.name);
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
    if (cudaDeviceSynchronize() != cudaSuccess) goto cleanup;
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
    if (cudaDeviceSynchronize() != cudaSuccess) goto cleanup;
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
    if (cudaDeviceSynchronize() != cudaSuccess) goto cleanup;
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
    if (cudaDeviceSynchronize() != cudaSuccess) goto cleanup;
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
    if (cudaDeviceSynchronize() != cudaSuccess) goto cleanup;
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
    if (cudaDeviceSynchronize() != cudaSuccess) goto cleanup;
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
    if (cudaDeviceSynchronize() != cudaSuccess) goto cleanup;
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
    wubu_rmsnorm_bwd_kernel<<<(unsigned int)batch, threads, (size_t)threads * sizeof(float)>>>(
        d_x, d_w, d_rr, d_dy, d_dx, d_dw, dim, cfg->eps);
    if (cudaDeviceSynchronize() != cudaSuccess) goto cleanup;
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
    if (cudaDeviceSynchronize() != cudaSuccess) goto cleanup;
    if (cuda_copy_d2h(C, d_C, c_elems) != 0) goto cleanup;
    rc = 0;
cleanup:
    if (d_A) cudaFree(d_A);
    if (d_B) cudaFree(d_B);
    if (d_C) cudaFree(d_C);
    return rc;
}
