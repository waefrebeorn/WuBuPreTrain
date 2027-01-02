/*
 * wubu_gpu_backend.c -- WuBu C11 GPU backend runtime + CPU reference kernels.
 *
 * Pure C11. All GPU dispatch is optional (WUBU_USE_CUDA / WUBU_USE_HIP).
 * On CPU-only hosts the reference kernels run on the host and detection
 * cleanly reports the CPU fallback.
 */
#include "wubu_gpu_backend.h"
#include "wubu_hpq.h"
#include "wubu_hyp_kv.h"

#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__unix__) || defined(__APPLE__)
#include <dlfcn.h>
#endif

/* ------------------------------------------------------------------------- */
/* Numerically stable scalar math (matches WuBu's Poincare conventions)       */
/* ------------------------------------------------------------------------- */

static double wubu_gpu_positive_floor(double v)
{
    return (v > 0.0) ? v : (double)FLT_MIN;
}

static double wubu_gpu_domain_limit(double domain_eps)
{
    double eps = (domain_eps > 0.0) ? domain_eps : (double)FLT_EPSILON;
    double lim = 1.0 - eps;
    if (!(lim < 1.0)) lim = 1.0 - (double)FLT_EPSILON;
    return lim;
}

/* tanh(u)/u with cancellation-free small-u series. */
static double hyp_tanh_over_u(double u)
{
    double u2 = u * u;
    if (u2 < 1e-6) {
        return 1.0 - u2 / 3.0 + (2.0 / 15.0) * u2 * u2
                   - (17.0 / 315.0) * u2 * u2 * u2;
    }
    return tanh(u) / u;
}

/* d/du [tanh(u)/u]. */
static double hyp_tanh_over_u_deriv(double u)
{
    double u2 = u * u;
    if (u2 < 1e-6) {
        return -2.0 * u / 3.0 + (8.0 / 15.0) * u * u2
                   - (102.0 / 315.0) * u * u2 * u2;
    }
    double th = tanh(u);
    return (u * (1.0 - th * th) - th) / u2;
}

/* atanh(u)/u with cancellation-free small-u series. */
static double hyp_atanh_over_u(double u)
{
    double u2 = u * u;
    if (u2 < 1e-6) {
        return 1.0 + u2 / 3.0 + u2 * u2 / 5.0 + u2 * u2 * u2 / 7.0;
    }
    return atanh(u) / u;
}

/* d/du [atanh(u)/u]. */
static double hyp_atanh_over_u_deriv(double u)
{
    double u2 = u * u;
    if (u2 < 1e-6) {
        return (2.0 / 3.0) * u + (4.0 / 5.0) * u * u2
                   + (6.0 / 7.0) * u * u2 * u2;
    }
    double a = atanh(u);
    return (u / (1.0 - u2) - a) / u2;
}

/* acosh(1 + x) evaluated as 2*asinh(sqrt(x/2)) for stability as x -> 0. */
static double hyp_acosh1p(double x)
{
    if (!(x > 0.0)) return 0.0;
    return 2.0 * asinh(sqrt(0.5 * x));
}

static void ball_clamp_row(float *row, size_t dim, double max_norm)
{
    if (!(max_norm > 0.0)) return;
    double n2 = 0.0;
    for (size_t i = 0; i < dim; i++) {
        double x = (double)row[i];
        n2 += x * x;
    }
    double lim2 = max_norm * max_norm;
    if (n2 > lim2 && n2 > 0.0) {
        double scale = max_norm / sqrt(n2);
        for (size_t i = 0; i < dim; i++) row[i] = (float)((double)row[i] * scale);
    }
}

/* ------------------------------------------------------------------------- */
/* CPU reference kernels                                                      */
/* ------------------------------------------------------------------------- */

static int cpu_mobius_add_f32(const WuBuGpuBallConfig *cfg,
                              const float *u, const float *v, float *out,
                              size_t batch, size_t dim)
{
    double c = (double)cfg->curvature;
    double max_norm = (double)cfg->max_norm;
    for (size_t b = 0; b < batch; b++) {
        const float *ur = u + b * dim;
        const float *vr = v + b * dim;
        float *orow = out + b * dim;
        double uu = 0.0, vv = 0.0, uv = 0.0;
        for (size_t i = 0; i < dim; i++) {
            double x = (double)ur[i];
            double y = (double)vr[i];
            uu += x * x;
            vv += y * y;
            uv += x * y;
        }
        double A = 1.0 + 2.0 * c * uv + c * vv;
        double B = 1.0 - c * uu;
        double D = 1.0 + 2.0 * c * uv + c * c * uu * vv;
        D = wubu_gpu_positive_floor(D);
        double a = A / D;
        double bb = B / D;
        for (size_t i = 0; i < dim; i++) {
            orow[i] = (float)(a * (double)ur[i] + bb * (double)vr[i]);
        }
        ball_clamp_row(orow, dim, max_norm);
    }
    return 0;
}

static int cpu_expmap0_f32(const WuBuGpuBallConfig *cfg,
                           const float *v, float *out, size_t batch, size_t dim)
{
    double c = (double)cfg->curvature;
    double sc = sqrt(c);
    double max_norm = (double)cfg->max_norm;
    for (size_t b = 0; b < batch; b++) {
        const float *vr = v + b * dim;
        float *orow = out + b * dim;
        double n2 = 0.0;
        for (size_t i = 0; i < dim; i++) {
            double x = (double)vr[i];
            n2 += x * x;
        }
        double r = sqrt(n2);
        double factor = hyp_tanh_over_u(sc * r);
        for (size_t i = 0; i < dim; i++) {
            orow[i] = (float)(factor * (double)vr[i]);
        }
        ball_clamp_row(orow, dim, max_norm);
    }
    return 0;
}

static int cpu_logmap0_f32(const WuBuGpuBallConfig *cfg,
                           const float *y, float *out, size_t batch, size_t dim)
{
    double c = (double)cfg->curvature;
    double sc = sqrt(c);
    double lim = wubu_gpu_domain_limit((double)cfg->domain_eps);
    for (size_t b = 0; b < batch; b++) {
        const float *yr = y + b * dim;
        float *orow = out + b * dim;
        double n2 = 0.0;
        for (size_t i = 0; i < dim; i++) {
            double x = (double)yr[i];
            n2 += x * x;
        }
        double u = sc * sqrt(n2);
        if (u > lim) u = lim;
        double factor = hyp_atanh_over_u(u);
        for (size_t i = 0; i < dim; i++) {
            orow[i] = (float)(factor * (double)yr[i]);
        }
    }
    return 0;
}

static int cpu_expmap0_bwd_f32(const WuBuGpuBallConfig *cfg,
                               const float *v, const float *dy, float *dv,
                               float *dc_out, size_t batch, size_t dim)
{
    double c = (double)cfg->curvature;
    double sc = sqrt(c);
    for (size_t b = 0; b < batch; b++) {
        const float *vr = v + b * dim;
        const float *dyr = dy + b * dim;
        float *dvr = dv + b * dim;
        double n2 = 0.0, dot = 0.0;
        for (size_t i = 0; i < dim; i++) {
            double x = (double)vr[i];
            double g = (double)dyr[i];
            n2 += x * x;
            dot += g * x;
        }
        double r = sqrt(n2);
        if (r <= 0.0) {
            for (size_t i = 0; i < dim; i++) dvr[i] = (float)((double)dyr[i]);
            if (dc_out) dc_out[b] = 0.0f;
            continue;
        }
        double u = sc * r;
        double g = hyp_tanh_over_u(u);
        double gp = hyp_tanh_over_u_deriv(u);
        double coef = gp * (sc / r) * dot;
        for (size_t i = 0; i < dim; i++) {
            dvr[i] = (float)(g * (double)dyr[i] + coef * (double)vr[i]);
        }
        if (dc_out) dc_out[b] = (float)(gp * (r / (2.0 * sc)) * dot);
    }
    return 0;
}

static int cpu_logmap0_bwd_f32(const WuBuGpuBallConfig *cfg,
                               const float *y, const float *dy, float *dy_out,
                               float *dc_out, size_t batch, size_t dim)
{
    double c = (double)cfg->curvature;
    double sc = sqrt(c);
    double lim = wubu_gpu_domain_limit((double)cfg->domain_eps);
    for (size_t b = 0; b < batch; b++) {
        const float *yr = y + b * dim;
        const float *dyr = dy + b * dim;
        float *outr = dy_out + b * dim;
        double n2 = 0.0, dot = 0.0;
        for (size_t i = 0; i < dim; i++) {
            double x = (double)yr[i];
            double g = (double)dyr[i];
            n2 += x * x;
            dot += g * x;
        }
        double r = sqrt(n2);
        if (r <= 0.0) {
            for (size_t i = 0; i < dim; i++) outr[i] = (float)((double)dyr[i]);
            if (dc_out) dc_out[b] = 0.0f;
            continue;
        }
        double u = sc * r;
        if (u > lim) u = lim;
        double h = hyp_atanh_over_u(u);
        double hp = hyp_atanh_over_u_deriv(u);
        double coef = hp * (sc / r) * dot;
        for (size_t i = 0; i < dim; i++) {
            outr[i] = (float)(h * (double)dyr[i] + coef * (double)yr[i]);
        }
        if (dc_out) dc_out[b] = (float)(hp * (r / (2.0 * sc)) * dot);
    }
    return 0;
}

static int cpu_poincare_dist_f32(const WuBuGpuBallConfig *cfg,
                                 const float *x, const float *y, float *out,
                                 size_t batch, size_t dim)
{
    double c = (double)cfg->curvature;
    double sc = sqrt(c);
    for (size_t b = 0; b < batch; b++) {
        const float *xr = x + b * dim;
        const float *yr = y + b * dim;
        double xx = 0.0, yy = 0.0, diff2 = 0.0;
        for (size_t i = 0; i < dim; i++) {
            double a = (double)xr[i];
            double bb = (double)yr[i];
            double d = a - bb;
            xx += a * a;
            yy += bb * bb;
            diff2 += d * d;
        }
        double A = wubu_gpu_positive_floor(1.0 - c * xx);
        double B = wubu_gpu_positive_floor(1.0 - c * yy);
        double delta = 2.0 * c * diff2 / (A * B);
        out[b] = (float)(hyp_acosh1p(delta) / sc);
    }
    return 0;
}

static int cpu_rmsnorm_f32(const WuBuGpuRmsNormConfig *cfg,
                           const float *x, const float *weight, float *out,
                           float *rrms_out, size_t batch, size_t dim)
{
    double eps = (double)cfg->eps;
    if (!(eps > 0.0)) eps = (double)FLT_MIN;
    double inv_dim = 1.0 / (double)dim;
    for (size_t b = 0; b < batch; b++) {
        const float *xr = x + b * dim;
        float *orow = out + b * dim;
        double ss = 0.0;
        for (size_t i = 0; i < dim; i++) {
            double v = (double)xr[i];
            ss += v * v;
        }
        double mean = wubu_gpu_positive_floor(ss * inv_dim + eps);
        double r = 1.0 / sqrt(mean);
        if (rrms_out) rrms_out[b] = (float)r;
        for (size_t i = 0; i < dim; i++) {
            orow[i] = (float)((double)xr[i] * r * (double)weight[i]);
        }
    }
    return 0;
}

static int cpu_rmsnorm_bwd_f32(const WuBuGpuRmsNormConfig *cfg,
                               const float *x, const float *weight,
                               const float *rrms, const float *dy,
                               float *dx, float *dw, size_t batch, size_t dim)
{
    double eps = (double)cfg->eps;
    if (!(eps > 0.0)) eps = (double)FLT_MIN;
    double inv_dim = 1.0 / (double)dim;
    for (size_t b = 0; b < batch; b++) {
        const float *xr = x + b * dim;
        const float *dyr = dy + b * dim;
        float *dxr = dx + b * dim;
        double r;
        if (rrms) {
            r = (double)rrms[b];
        } else {
            double ss = 0.0;
            for (size_t i = 0; i < dim; i++) {
                double v = (double)xr[i];
                ss += v * v;
            }
            r = 1.0 / sqrt(wubu_gpu_positive_floor(ss * inv_dim + eps));
        }
        double dot = 0.0;
        for (size_t i = 0; i < dim; i++) {
            dot += (double)dyr[i] * (double)weight[i] * (double)xr[i];
        }
        double scf = r * r * dot * inv_dim;
        for (size_t i = 0; i < dim; i++) {
            double xv = (double)xr[i];
            double g = (double)dyr[i];
            dxr[i] = (float)(r * (g * (double)weight[i] - xv * scf));
            if (dw) dw[i] = (float)((double)dw[i] + g * xv * r);
        }
    }
    return 0;
}

static int cpu_gemm_f32(const WuBuGpuGemmConfig *cfg,
                        float alpha, float beta,
                        bool transpose_a, bool transpose_b,
                        const float *A, const float *B, float *C,
                        size_t M, size_t N, size_t K,
                        size_t lda, size_t ldb, size_t ldc)
{
    (void)cfg;
    double da = (double)alpha;
    double db = (double)beta;
    for (size_t i = 0; i < M; i++) {
        for (size_t j = 0; j < N; j++) {
            double acc = 0.0;
            for (size_t k = 0; k < K; k++) {
                double av = transpose_a ? (double)A[k * lda + i] : (double)A[i * lda + k];
                double bv = transpose_b ? (double)B[j * ldb + k] : (double)B[k * ldb + j];
                acc += av * bv;
            }
            double prev = (db != 0.0) ? (double)C[i * ldc + j] : 0.0;
            C[i * ldc + j] = (float)(da * acc + db * prev);
        }
    }
    return 0;
}

/* ------------------------------------------------------------------------- */
/* Detection, backend selection, buffer lifecycle                             */
/* ------------------------------------------------------------------------- */

static WuBuGpuDeviceInfo g_device_info;
static bool g_device_probed = false;
static bool g_initialized = false;

const char *wubu_gpu_backend_name(WuBuGpuBackendKind kind)
{
    switch (kind) {
    case WUBU_GPU_CUDA: return "cuda";
    case WUBU_GPU_HIP: return "hip";
    case WUBU_GPU_NONE_CPU:
    default: return "cpu";
    }
}

static bool probe_runtime_library(const char *libname, char *out, size_t out_cap)
{
#if defined(__unix__) || defined(__APPLE__)
    void *handle = dlopen(libname, RTLD_NOW | RTLD_LOCAL);
    if (!handle) return false;
    dlclose(handle);
    if (out && out_cap > 0u) {
        snprintf(out, out_cap, "%s", libname);
    }
    return true;
#else
    (void)libname;
    (void)out;
    (void)out_cap;
    return false;
#endif
}

WuBuGpuBackendKind wubu_gpu_detect_device(WuBuGpuDeviceInfo *info)
{
    WuBuGpuDeviceInfo tmp;
    memset(&tmp, 0, sizeof(tmp));
    tmp.kind = WUBU_GPU_NONE_CPU;
    tmp.device_index = -1;
    tmp.device_count = 0;
    tmp.available = false;
    snprintf(tmp.name, sizeof(tmp.name), "%s", "cpu-fallback");
    snprintf(tmp.vendor, sizeof(tmp.vendor), "%s", "host");

#if defined(WUBU_USE_CUDA)
    {
        int count = 0;
        if (wubu_cuda_device_count(&count) == 0 && count > 0) {
            tmp.kind = WUBU_GPU_CUDA;
            tmp.device_count = count;
            tmp.device_index = 0;
            tmp.available = true;
            tmp.probed_via_runtime = true;
            (void)wubu_cuda_describe_device(0, &tmp);
            tmp.kind = WUBU_GPU_CUDA;
            tmp.device_count = count;
            tmp.device_index = 0;
            tmp.available = true;
            tmp.probed_via_runtime = true;
            if (info) *info = tmp;
            return WUBU_GPU_CUDA;
        }
    }
#elif defined(WUBU_USE_HIP)
    {
        int count = 0;
        if (wubu_hip_device_count(&count) == 0 && count > 0) {
            tmp.kind = WUBU_GPU_HIP;
            tmp.device_count = count;
            tmp.device_index = 0;
            tmp.available = true;
            tmp.probed_via_runtime = true;
            (void)wubu_hip_describe_device(0, &tmp);
            tmp.kind = WUBU_GPU_HIP;
            tmp.device_count = count;
            tmp.device_index = 0;
            tmp.available = true;
            tmp.probed_via_runtime = true;
            if (info) *info = tmp;
            return WUBU_GPU_HIP;
        }
    }
#endif

    if (probe_runtime_library("libcudart.so", tmp.probe_library, sizeof(tmp.probe_library))) {
        tmp.probed_via_dlopen = true;
        snprintf(tmp.name, sizeof(tmp.name), "%s", "cuda-runtime-detected");
        snprintf(tmp.vendor, sizeof(tmp.vendor), "%s", "nvidia");
    } else if (probe_runtime_library("libamdhip64.so", tmp.probe_library,
                                     sizeof(tmp.probe_library))) {
        tmp.probed_via_dlopen = true;
        snprintf(tmp.name, sizeof(tmp.name), "%s", "hip-runtime-detected");
        snprintf(tmp.vendor, sizeof(tmp.vendor), "%s", "amd");
    }
    tmp.kind = WUBU_GPU_NONE_CPU;
    tmp.available = false;
    if (info) *info = tmp;
    return WUBU_GPU_NONE_CPU;
}

static int gpu_select_device(WuBuGpuBackendKind kind, int device_index,
                             const WuBuGpuDeviceInfo *detected,
                             WuBuGpuDeviceInfo *out)
{
    if (!out) return -1;
    memset(out, 0, sizeof(*out));
    if (kind == WUBU_GPU_CUDA) {
#if defined(WUBU_USE_CUDA)
        int count = 0;
        if (wubu_cuda_device_count(&count) != 0 || count <= 0) return -2;
        int idx = (device_index >= 0) ? device_index : 0;
        if (idx >= count) return -3;
        out->kind = WUBU_GPU_CUDA;
        out->device_count = count;
        out->device_index = idx;
        out->available = true;
        out->probed_via_runtime = true;
        if (wubu_cuda_describe_device(idx, out) != 0) {
            snprintf(out->name, sizeof(out->name), "%s", "cuda-device");
            snprintf(out->vendor, sizeof(out->vendor), "%s", "nvidia");
        }
        out->kind = WUBU_GPU_CUDA;
        out->device_count = count;
        out->device_index = idx;
        out->available = true;
        out->probed_via_runtime = true;
        (void)detected;
        return 0;
#else
        (void)detected;
        (void)device_index;
        return -2;
#endif
    }
    if (kind == WUBU_GPU_HIP) {
#if defined(WUBU_USE_HIP)
        int count = 0;
        if (wubu_hip_device_count(&count) != 0 || count <= 0) return -2;
        int idx = (device_index >= 0) ? device_index : 0;
        if (idx >= count) return -3;
        out->kind = WUBU_GPU_HIP;
        out->device_count = count;
        out->device_index = idx;
        out->available = true;
        out->probed_via_runtime = true;
        if (wubu_hip_describe_device(idx, out) != 0) {
            snprintf(out->name, sizeof(out->name), "%s", "hip-device");
            snprintf(out->vendor, sizeof(out->vendor), "%s", "amd");
        }
        out->kind = WUBU_GPU_HIP;
        out->device_count = count;
        out->device_index = idx;
        out->available = true;
        out->probed_via_runtime = true;
        (void)detected;
        return 0;
#else
        (void)detected;
        (void)device_index;
        return -2;
#endif
    }
    if (device_index > 0) return -3;
    out->kind = WUBU_GPU_NONE_CPU;
    out->device_index = 0;
    out->device_count = 1;
    out->available = true;
    snprintf(out->name, sizeof(out->name), "%s", "cpu-fallback");
    snprintf(out->vendor, sizeof(out->vendor), "%s", "host");
    if (detected) {
        out->probed_via_dlopen = detected->probed_via_dlopen;
        snprintf(out->probe_library, sizeof(out->probe_library), "%s",
                 detected->probe_library);
    }
    return 0;
}

int wubu_gpu_select_backend(const char *request, int device_index,
                            WuBuGpuDeviceInfo *out_info)
{
    if (device_index < -1) return -1;
    bool is_auto = false;
    WuBuGpuBackendKind wanted = WUBU_GPU_NONE_CPU;
    if (!request || request[0] == '\0' || strcmp(request, "auto") == 0) {
        is_auto = true;
    } else if (strcmp(request, "cpu") == 0) {
        wanted = WUBU_GPU_NONE_CPU;
    } else if (strcmp(request, "cuda") == 0) {
        wanted = WUBU_GPU_CUDA;
    } else if (strcmp(request, "rocm") == 0 || strcmp(request, "hip") == 0) {
        wanted = WUBU_GPU_HIP;
    } else {
        return -1;
    }

    WuBuGpuDeviceInfo detected;
    WuBuGpuBackendKind detected_kind = wubu_gpu_detect_device(&detected);
    if (is_auto) wanted = detected_kind;

    WuBuGpuDeviceInfo chosen;
    int rc = gpu_select_device(wanted, device_index, &detected, &chosen);
    if (rc != 0) return rc;

    g_device_info = chosen;
    g_device_probed = true;
    if (out_info) *out_info = chosen;
    return 0;
}

WuBuGpuBackendKind wubu_gpu_active_kind(void)
{
    if (!g_device_probed) {
        (void)wubu_gpu_detect_device(&g_device_info);
        g_device_probed = true;
    }
    return g_device_info.kind;
}

int wubu_gpu_global_init(void)
{
    if (!g_device_probed) {
        (void)wubu_gpu_detect_device(&g_device_info);
        g_device_probed = true;
    }
    g_initialized = true;
    return 0;
}

void wubu_gpu_global_shutdown(void)
{
#if defined(WUBU_USE_CUDA)
    wubu_cuda_sync();
#elif defined(WUBU_USE_HIP)
    wubu_hip_sync();
#endif
    g_initialized = false;
}

int wubu_gpu_buffer_alloc(WuBuGpuBuffer *buf, size_t bytes, bool device_resident)
{
    if (!buf) return -1;
    memset(buf, 0, sizeof(*buf));
    buf->kind = wubu_gpu_active_kind();
    buf->device_resident = device_resident;
    buf->bytes = bytes;
    if (bytes == 0u) {
        buf->data = NULL;
        return 0;
    }
#if defined(WUBU_USE_CUDA)
    if (buf->kind == WUBU_GPU_CUDA && device_resident) {
        void *ptr = NULL;
        if (wubu_cuda_buffer_alloc(&ptr, bytes) != 0) return -1;
        buf->data = ptr;
        buf->host_mapped = false;
        return 0;
    }
#endif
#if defined(WUBU_USE_HIP)
    if (buf->kind == WUBU_GPU_HIP && device_resident) {
        void *ptr = NULL;
        if (wubu_hip_buffer_alloc(&ptr, bytes) != 0) return -1;
        buf->data = ptr;
        buf->host_mapped = false;
        return 0;
    }
#endif
    buf->data = malloc(bytes);
    if (!buf->data) return -1;
    buf->kind = WUBU_GPU_NONE_CPU;
    buf->device_resident = false;
    buf->host_mapped = true;
    return 0;
}

int wubu_gpu_buffer_free(WuBuGpuBuffer *buf)
{
    if (!buf) return -1;
    if (buf->data) {
#if defined(WUBU_USE_CUDA)
        if (buf->kind == WUBU_GPU_CUDA && buf->device_resident) {
            wubu_cuda_buffer_free(buf->data);
        } else
#endif
#if defined(WUBU_USE_HIP)
        if (buf->kind == WUBU_GPU_HIP && buf->device_resident) {
            wubu_hip_buffer_free(buf->data);
        } else
#endif
        {
            free(buf->data);
        }
    }
    memset(buf, 0, sizeof(*buf));
    return 0;
}

int wubu_gpu_buffer_write(WuBuGpuBuffer *buf, const void *src, size_t bytes)
{
    if (!buf || (!src && bytes > 0u) || bytes > buf->bytes) return -1;
    if (bytes == 0u) return 0;
    if (!buf->data) return -1;
#if defined(WUBU_USE_CUDA)
    if (buf->kind == WUBU_GPU_CUDA && buf->device_resident) {
        return wubu_cuda_memcpy_h2d(buf->data, src, bytes);
    }
#endif
#if defined(WUBU_USE_HIP)
    if (buf->kind == WUBU_GPU_HIP && buf->device_resident) {
        return wubu_hip_memcpy_h2d(buf->data, src, bytes);
    }
#endif
    memcpy(buf->data, src, bytes);
    return 0;
}

int wubu_gpu_buffer_read(void *dst, const WuBuGpuBuffer *buf, size_t bytes)
{
    if (!buf || (!dst && bytes > 0u) || bytes > buf->bytes) return -1;
    if (bytes == 0u) return 0;
    if (!buf->data) return -1;
#if defined(WUBU_USE_CUDA)
    if (buf->kind == WUBU_GPU_CUDA && buf->device_resident) {
        return wubu_cuda_memcpy_d2h(dst, buf->data, bytes);
    }
#endif
#if defined(WUBU_USE_HIP)
    if (buf->kind == WUBU_GPU_HIP && buf->device_resident) {
        return wubu_hip_memcpy_d2h(dst, buf->data, bytes);
    }
#endif
    memcpy(dst, buf->data, bytes);
    return 0;
}

void *wubu_gpu_buffer_host_ptr(WuBuGpuBuffer *buf)
{
    if (!buf) return NULL;
    return buf->data;
}

/* ------------------------------------------------------------------------- */
/* Kernel validation + backend dispatch                                       */
/* ------------------------------------------------------------------------- */

static int validate_ball(const WuBuGpuBallConfig *cfg, size_t batch, size_t dim,
                         const void *a, const void *b, const void *out)
{
    if (!cfg || !a || !b || !out || batch == 0u || dim == 0u) return -1;
    if (!(cfg->curvature > 0.0f)) return -1;
    if (cfg->block_size == 0u) return -1;
    if (!(cfg->max_norm >= 0.0f)) return -1;
    return 0;
}

int wubu_gpu_mobius_add_f32(const WuBuGpuBallConfig *cfg,
                            const float *u, const float *v, float *out,
                            size_t batch, size_t dim)
{
    if (validate_ball(cfg, batch, dim, u, v, out) != 0) return -1;
#if defined(WUBU_USE_CUDA)
    if (wubu_gpu_active_kind() == WUBU_GPU_CUDA) {
        return wubu_cuda_mobius_add_f32(cfg, u, v, out, batch, dim);
    }
#endif
#if defined(WUBU_USE_HIP)
    if (wubu_gpu_active_kind() == WUBU_GPU_HIP) {
        return wubu_hip_mobius_add_f32(cfg, u, v, out, batch, dim);
    }
#endif
    return cpu_mobius_add_f32(cfg, u, v, out, batch, dim);
}

int wubu_gpu_expmap0_f32(const WuBuGpuBallConfig *cfg,
                         const float *v, float *out, size_t batch, size_t dim)
{
    if (validate_ball(cfg, batch, dim, v, v, out) != 0) return -1;
#if defined(WUBU_USE_CUDA)
    if (wubu_gpu_active_kind() == WUBU_GPU_CUDA) {
        return wubu_cuda_expmap0_f32(cfg, v, out, batch, dim);
    }
#endif
#if defined(WUBU_USE_HIP)
    if (wubu_gpu_active_kind() == WUBU_GPU_HIP) {
        return wubu_hip_expmap0_f32(cfg, v, out, batch, dim);
    }
#endif
    return cpu_expmap0_f32(cfg, v, out, batch, dim);
}

int wubu_gpu_logmap0_f32(const WuBuGpuBallConfig *cfg,
                         const float *y, float *out, size_t batch, size_t dim)
{
    if (validate_ball(cfg, batch, dim, y, y, out) != 0) return -1;
#if defined(WUBU_USE_CUDA)
    if (wubu_gpu_active_kind() == WUBU_GPU_CUDA) {
        return wubu_cuda_logmap0_f32(cfg, y, out, batch, dim);
    }
#endif
#if defined(WUBU_USE_HIP)
    if (wubu_gpu_active_kind() == WUBU_GPU_HIP) {
        return wubu_hip_logmap0_f32(cfg, y, out, batch, dim);
    }
#endif
    return cpu_logmap0_f32(cfg, y, out, batch, dim);
}

int wubu_gpu_expmap0_bwd_f32(const WuBuGpuBallConfig *cfg,
                             const float *v, const float *dy, float *dv,
                             float *dc_out, size_t batch, size_t dim)
{
    if (validate_ball(cfg, batch, dim, v, dy, dv) != 0) return -1;
#if defined(WUBU_USE_CUDA)
    if (wubu_gpu_active_kind() == WUBU_GPU_CUDA) {
        return wubu_cuda_expmap0_bwd_f32(cfg, v, dy, dv, dc_out, batch, dim);
    }
#endif
#if defined(WUBU_USE_HIP)
    if (wubu_gpu_active_kind() == WUBU_GPU_HIP) {
        return wubu_hip_expmap0_bwd_f32(cfg, v, dy, dv, dc_out, batch, dim);
    }
#endif
    return cpu_expmap0_bwd_f32(cfg, v, dy, dv, dc_out, batch, dim);
}

int wubu_gpu_logmap0_bwd_f32(const WuBuGpuBallConfig *cfg,
                             const float *y, const float *dy, float *dy_out,
                             float *dc_out, size_t batch, size_t dim)
{
    if (validate_ball(cfg, batch, dim, y, dy, dy_out) != 0) return -1;
#if defined(WUBU_USE_CUDA)
    if (wubu_gpu_active_kind() == WUBU_GPU_CUDA) {
        return wubu_cuda_logmap0_bwd_f32(cfg, y, dy, dy_out, dc_out, batch, dim);
    }
#endif
#if defined(WUBU_USE_HIP)
    if (wubu_gpu_active_kind() == WUBU_GPU_HIP) {
        return wubu_hip_logmap0_bwd_f32(cfg, y, dy, dy_out, dc_out, batch, dim);
    }
#endif
    return cpu_logmap0_bwd_f32(cfg, y, dy, dy_out, dc_out, batch, dim);
}

int wubu_gpu_poincare_dist_f32(const WuBuGpuBallConfig *cfg,
                               const float *x, const float *y, float *out,
                               size_t batch, size_t dim)
{
    if (validate_ball(cfg, batch, dim, x, y, out) != 0) return -1;
#if defined(WUBU_USE_CUDA)
    if (wubu_gpu_active_kind() == WUBU_GPU_CUDA) {
        return wubu_cuda_poincare_dist_f32(cfg, x, y, out, batch, dim);
    }
#endif
#if defined(WUBU_USE_HIP)
    if (wubu_gpu_active_kind() == WUBU_GPU_HIP) {
        return wubu_hip_poincare_dist_f32(cfg, x, y, out, batch, dim);
    }
#endif
    return cpu_poincare_dist_f32(cfg, x, y, out, batch, dim);
}

int wubu_gpu_hpq_encode_f32(const WuBuGpuHpqConfig *cfg, const float *pts,
                            int n_vecs, int *codes)
{
    if (!cfg || !cfg->codebooks || !pts || !codes || n_vecs <= 0 ||
        cfg->L <= 0 || cfg->K <= 0 || cfg->D <= 0) return -1;
    if (!(cfg->curvature > 1e-12f) || !(cfg->cap > 0.0f)) return -1;
#if defined(WUBU_USE_CUDA)
    if (wubu_gpu_active_kind() == WUBU_GPU_CUDA) {
        return wubu_cuda_hpq_encode_f32(cfg, pts, n_vecs, codes);
    }
#endif
    WuBuHPQ q;
    q.L = cfg->L;
    q.K = cfg->K;
    q.D = cfg->D;
    q.c = cfg->curvature;
    q.cap = cfg->cap;
    q.codebooks = (float *)cfg->codebooks;
    for (int i = 0; i < n_vecs; i++) {
        if (wubu_hpq_encode(&q, pts + (size_t)i * (size_t)cfg->D,
                            codes + (size_t)i * (size_t)cfg->L) != 0)
            return -1;
    }
    return 0;
}

int wubu_gpu_hpq_decode_f32(const WuBuGpuHpqConfig *cfg, const int *codes,
                            int n_vecs, float *pts)
{
    if (!cfg || !cfg->codebooks || !codes || !pts || n_vecs <= 0 ||
        cfg->L <= 0 || cfg->K <= 0 || cfg->D <= 0) return -1;
    if (!(cfg->curvature > 1e-12f) || !(cfg->cap > 0.0f)) return -1;
#if defined(WUBU_USE_CUDA)
    if (wubu_gpu_active_kind() == WUBU_GPU_CUDA) {
        return wubu_cuda_hpq_decode_f32(cfg, codes, n_vecs, pts);
    }
#endif
    WuBuHPQ q;
    q.L = cfg->L;
    q.K = cfg->K;
    q.D = cfg->D;
    q.c = cfg->curvature;
    q.cap = cfg->cap;
    q.codebooks = (float *)cfg->codebooks;
    for (int i = 0; i < n_vecs; i++) {
        wubu_hpq_decode(&q, codes + (size_t)i * (size_t)cfg->L,
                        pts + (size_t)i * (size_t)cfg->D);
    }
    return 0;
}

#if defined(WUBU_USE_CUDA)
extern int wubu_cuda_hyp_kv_attend_f32(const float *q, const float *k,
                                       const float *v, size_t n_slots,
                                       size_t n_heads, size_t d_head,
                                       float curvature, float tau,
                                       float *out, float *out_bn2);
#endif

static unsigned long g_hyp_kv_attend_calls = 0u;

unsigned long wubu_gpu_hyp_kv_attend_calls(void)
{
    return g_hyp_kv_attend_calls;
}

int wubu_gpu_hyp_kv_attend_f32(const float *q, const float *k, const float *v,
                               size_t n_slots, size_t n_heads, size_t d_head,
                               float curvature, float tau,
                               float *out, float *out_bn2)
{
    if (!q || !k || !v || !out || n_slots == 0u || n_heads == 0u ||
        d_head == 0u) {
        return -1;
    }
    if (!(curvature > 0.0f) || !isfinite(curvature)) return -1;
    if (!(tau > 0.0f) || !isfinite(tau)) return -1;
    g_hyp_kv_attend_calls++;
#if defined(WUBU_USE_CUDA)
    if (wubu_gpu_active_kind() == WUBU_GPU_CUDA) {
        return wubu_cuda_hyp_kv_attend_f32(q, k, v, n_slots, n_heads, d_head,
                                           curvature, tau, out, out_bn2);
    }
#endif
    size_t n = n_heads * d_head;
    double *tmp = (double *)malloc(n * sizeof(double));
    if (!tmp) return -1;
    double worst = 0.0;
    int rc = wubu_hyp_kv_attend_dense(q, k, v, n_slots, n_heads, d_head,
                                      (double)curvature, (double)tau, tmp, &worst);
    if (rc == 0) {
        for (size_t i = 0u; i < n; i++) out[i] = (float)tmp[i];
    }
    free(tmp);
    if (out_bn2) *out_bn2 = (float)worst;
    return rc;
}

int wubu_gpu_rmsnorm_f32(const WuBuGpuRmsNormConfig *cfg,
                         const float *x, const float *weight, float *out,
                         float *rrms_out, size_t batch, size_t dim)
{
    if (!cfg || !x || !weight || !out || batch == 0u || dim == 0u) return -1;
    if (cfg->block_size == 0u) return -1;
#if defined(WUBU_USE_CUDA)
    if (wubu_gpu_active_kind() == WUBU_GPU_CUDA) {
        return wubu_cuda_rmsnorm_f32(cfg, x, weight, out, rrms_out, batch, dim);
    }
#endif
#if defined(WUBU_USE_HIP)
    if (wubu_gpu_active_kind() == WUBU_GPU_HIP) {
        return wubu_hip_rmsnorm_f32(cfg, x, weight, out, rrms_out, batch, dim);
    }
#endif
    return cpu_rmsnorm_f32(cfg, x, weight, out, rrms_out, batch, dim);
}

int wubu_gpu_rmsnorm_bwd_f32(const WuBuGpuRmsNormConfig *cfg,
                             const float *x, const float *weight,
                             const float *rrms, const float *dy,
                             float *dx, float *dw, size_t batch, size_t dim)
{
    if (!cfg || !x || !weight || !dy || !dx || batch == 0u || dim == 0u) return -1;
    if (cfg->block_size == 0u) return -1;
#if defined(WUBU_USE_CUDA)
    if (wubu_gpu_active_kind() == WUBU_GPU_CUDA) {
        return wubu_cuda_rmsnorm_bwd_f32(cfg, x, weight, rrms, dy, dx, dw, batch, dim);
    }
#endif
#if defined(WUBU_USE_HIP)
    if (wubu_gpu_active_kind() == WUBU_GPU_HIP) {
        return wubu_hip_rmsnorm_bwd_f32(cfg, x, weight, rrms, dy, dx, dw, batch, dim);
    }
#endif
    return cpu_rmsnorm_bwd_f32(cfg, x, weight, rrms, dy, dx, dw, batch, dim);
}

int wubu_gpu_gemm_f32(const WuBuGpuGemmConfig *cfg,
                      float alpha, float beta,
                      bool transpose_a, bool transpose_b,
                      const float *A, const float *B, float *C,
                      size_t M, size_t N, size_t K,
                      size_t lda, size_t ldb, size_t ldc)
{
    if (!cfg || !A || !B || !C) return -1;
    if (cfg->tile_m == 0u || cfg->tile_n == 0u || cfg->tile_k == 0u) return -1;
    if (M == 0u || N == 0u || K == 0u) return 0;
    size_t min_lda = transpose_a ? M : K;
    size_t min_ldb = transpose_b ? K : N;
    if (lda < min_lda || ldb < min_ldb || ldc < N) return -1;
#if defined(WUBU_USE_CUDA)
    if (wubu_gpu_active_kind() == WUBU_GPU_CUDA) {
        return wubu_cuda_gemm_f32(cfg, alpha, beta, transpose_a, transpose_b,
                                  A, B, C, M, N, K, lda, ldb, ldc);
    }
#endif
#if defined(WUBU_USE_HIP)
    if (wubu_gpu_active_kind() == WUBU_GPU_HIP) {
        return wubu_hip_gemm_f32(cfg, alpha, beta, transpose_a, transpose_b,
                                 A, B, C, M, N, K, lda, ldb, ldc);
    }
#endif
    return cpu_gemm_f32(cfg, alpha, beta, transpose_a, transpose_b,
                        A, B, C, M, N, K, lda, ldb, ldc);
}

/* ------------------------------------------------------------------------- */
/* Real throughput micro-benchmark                                            */
/* ------------------------------------------------------------------------- */

int wubu_gpu_self_bench(const WuBuGpuBenchConfig *cfg, WuBuGpuBenchResult *out)
{
    if (!cfg || !out) return -1;
    memset(out, 0, sizeof(*out));
    if (cfg->batch == 0u || cfg->dim == 0u || cfg->iterations == 0u) return -1;
    if (!(cfg->curvature > 0.0f) || cfg->block_size == 0u) return -1;

    WuBuGpuBackendKind kind = wubu_gpu_active_kind();
    out->kind = kind;
    snprintf(out->backend_name, sizeof(out->backend_name), "%s",
             wubu_gpu_backend_name(kind));
    out->iterations = cfg->iterations;

    size_t elems = cfg->batch * cfg->dim;
    if (elems == 0u || elems > (SIZE_MAX / sizeof(float))) return -1;
    float *buf_a = (float *)calloc(elems, sizeof(float));
    float *buf_b = (float *)calloc(elems, sizeof(float));
    float *buf_c = (float *)calloc(elems, sizeof(float));
    float *buf_d = (float *)calloc(elems, sizeof(float));
    if (!buf_a || !buf_b || !buf_c || !buf_d) {
        free(buf_a);
        free(buf_b);
        free(buf_c);
        free(buf_d);
        return -1;
    }

    double scale = 1.0 / sqrt((double)cfg->curvature);
    double fill_amp = 0.25 * scale;
    if (!(fill_amp > 0.0)) fill_amp = 0.25;
    for (size_t i = 0; i < elems; i++) {
        double t = (double)(i % 97u) / 97.0 - 0.5;
        buf_a[i] = (float)(fill_amp * 2.0 * t);
        buf_b[i] = (float)(fill_amp * 0.5 * (double)((i % 31u) - 15) / 15.0);
        buf_c[i] = 1.0f;
        buf_d[i] = 0.5f;
    }

    WuBuGpuBallConfig bcfg;
    bcfg.curvature = cfg->curvature;
    bcfg.max_norm = cfg->max_norm;
    bcfg.domain_eps = cfg->domain_eps;
    bcfg.block_size = cfg->block_size;

    WuBuGpuRmsNormConfig rcfg;
    rcfg.eps = cfg->rmsnorm_eps;
    rcfg.block_size = cfg->block_size;

    int rc = 0;
    double checksum = 0.0;
    struct timespec t0, t1;
    timespec_get(&t0, TIME_UTC);
    for (size_t it = 0; it < cfg->iterations; it++) {
        if (wubu_gpu_mobius_add_f32(&bcfg, buf_a, buf_b, buf_c, cfg->batch, cfg->dim) != 0) {
            rc = -1;
            break;
        }
        if (wubu_gpu_expmap0_f32(&bcfg, buf_c, buf_d, cfg->batch, cfg->dim) != 0) {
            rc = -1;
            break;
        }
        if (wubu_gpu_logmap0_f32(&bcfg, buf_d, buf_c, cfg->batch, cfg->dim) != 0) {
            rc = -1;
            break;
        }
        if (wubu_gpu_rmsnorm_f32(&rcfg, buf_c, buf_a, buf_d, NULL,
                                 cfg->batch, cfg->dim) != 0) {
            rc = -1;
            break;
        }
        checksum += (double)buf_d[0] + (double)buf_c[elems - 1u];
    }
    timespec_get(&t1, TIME_UTC);

    free(buf_a);
    free(buf_b);
    free(buf_c);
    free(buf_d);
    if (rc != 0) return -1;

    double elapsed = (double)(t1.tv_sec - t0.tv_sec)
                   + (double)(t1.tv_nsec - t0.tv_nsec) * 1e-9;
    if (!(elapsed > 0.0)) elapsed = 1e-9;

    /* Four kernel passes per iteration over batch*dim elements. */
    size_t element_visits = elems * cfg->iterations * 4u;
    double flops = (double)element_visits * 7.0;
    out->elapsed_ms = elapsed * 1e3;
    out->gflops = flops / (elapsed * 1e9);
    out->elements_per_sec = (double)element_visits / elapsed;
    out->elements_processed = element_visits;
    out->checksum = checksum;
    out->ok = (out->gflops > 0.0) && (out->elements_per_sec > 0.0) &&
              isfinite(out->gflops) && isfinite(out->elements_per_sec);
    (void)g_initialized;
    return out->ok ? 0 : -1;
}

/* ------------------------------------------------------------------------- */
/* Real forward/backward dispatch step                                        */
/* ------------------------------------------------------------------------- */

static uint32_t gpu_step_rand(uint64_t *state)
{
    *state = (*state) * 6364136223846793005ULL + 1442695040888963407ULL;
    return (uint32_t)((*state) >> 32);
}

static double gpu_step_signed(uint64_t *state)
{
    uint32_t raw = gpu_step_rand(state) & 0x00FFFFFFu;
    return ((double)raw / 8388608.0) - 1.0;
}

static double gpu_step_mse(const float *a, const float *target, size_t n)
{
    double sum = 0.0;
    for (size_t i = 0; i < n; i++) {
        double d = (double)a[i] - (double)target[i];
        sum += d * d;
    }
    return 0.5 * sum / (double)n;
}

int wubu_gpu_run_step(const WuBuGpuStepConfig *cfg, WuBuGpuStepResult *out)
{
    if (!cfg || !out) return -1;
    memset(out, 0, sizeof(*out));
    if (cfg->batch == 0u || cfg->dim == 0u || cfg->steps == 0u) return -1;
    if (!(cfg->curvature > 0.0f) || cfg->block_size == 0u) return -1;
    if (!(cfg->lr > 0.0f) || !(cfg->input_scale > 0.0f)) return -1;
    if (cfg->batch > SIZE_MAX / cfg->dim) return -1;
    if (cfg->dim > SIZE_MAX / cfg->dim) return -1;
    size_t elems = cfg->batch * cfg->dim;
    size_t p_elems = cfg->dim * cfg->dim;
    if (elems > SIZE_MAX / sizeof(float) || p_elems > SIZE_MAX / sizeof(float)) {
        return -1;
    }

    float *v = (float *)calloc(elems, sizeof(float));
    float *y = (float *)calloc(elems, sizeof(float));
    float *n = (float *)calloc(elems, sizeof(float));
    float *rrms = (float *)calloc(cfg->batch, sizeof(float));
    float *w = (float *)calloc(cfg->dim, sizeof(float));
    float *P = (float *)calloc(p_elems, sizeof(float));
    float *dP = (float *)calloc(p_elems, sizeof(float));
    float *a = (float *)calloc(elems, sizeof(float));
    float *target = (float *)calloc(elems, sizeof(float));
    float *da = (float *)calloc(elems, sizeof(float));
    float *dn = (float *)calloc(elems, sizeof(float));
    float *dy = (float *)calloc(elems, sizeof(float));
    float *dv = (float *)calloc(elems, sizeof(float));
    float *dw = (float *)calloc(cfg->dim, sizeof(float));
    int rc = -1;
    if (!v || !y || !n || !rrms || !w || !P || !dP || !a || !target ||
        !da || !dn || !dy || !dv || !dw) {
        goto done;
    }

    uint64_t st = cfg->seed ? cfg->seed : 1ULL;
    double inv_sc = 1.0 / sqrt((double)cfg->curvature);
    double amp = (double)cfg->input_scale * inv_sc;
    for (size_t i = 0; i < elems; i++) {
        v[i] = (float)(amp * gpu_step_signed(&st));
        target[i] = (float)(amp * gpu_step_signed(&st));
    }
    for (size_t i = 0; i < cfg->dim; i++) w[i] = 1.0f;

    WuBuGpuBallConfig bcfg;
    bcfg.curvature = cfg->curvature;
    bcfg.max_norm = cfg->max_norm;
    bcfg.domain_eps = cfg->domain_eps;
    bcfg.block_size = cfg->block_size;

    WuBuGpuRmsNormConfig rcfg;
    rcfg.eps = cfg->rmsnorm_eps;
    rcfg.block_size = cfg->block_size;

    WuBuGpuGemmConfig gcfg;
    gcfg.tile_m = cfg->block_size <= 32u ? cfg->block_size : 32u;
    gcfg.tile_n = cfg->block_size <= 32u ? cfg->block_size : 32u;
    gcfg.tile_k = cfg->block_size <= 32u ? cfg->block_size : 32u;

    double initial_loss = 0.0;
    double final_loss = 0.0;
    double max_bn2 = 0.0;
    double final_grad = 0.0;
    bool finite = true;
    bool have_loss = false;

    for (size_t step = 0; step < cfg->steps; step++) {
        if (wubu_gpu_expmap0_f32(&bcfg, v, y, cfg->batch, cfg->dim) != 0) goto done;
        if (wubu_gpu_rmsnorm_f32(&rcfg, y, w, n, rrms, cfg->batch, cfg->dim) != 0) {
            goto done;
        }
        if (wubu_gpu_gemm_f32(&gcfg, 1.0f, 0.0f, false, false, n, P, a,
                              cfg->batch, cfg->dim, cfg->dim,
                              cfg->dim, cfg->dim, cfg->dim) != 0) {
            goto done;
        }

        for (size_t b = 0; b < cfg->batch; b++) {
            double n2 = 0.0;
            for (size_t i = 0; i < cfg->dim; i++) {
                double x = (double)y[b * cfg->dim + i];
                n2 += x * x;
            }
            double bn2 = n2 * (double)cfg->curvature;
            if (!isfinite(bn2)) finite = false;
            if (bn2 > max_bn2) max_bn2 = bn2;
        }

        double loss = gpu_step_mse(a, target, elems);
        if (!isfinite(loss)) finite = false;
        if (!have_loss) {
            initial_loss = loss;
            have_loss = true;
        }
        final_loss = loss;

        double inv_n = 1.0 / (double)elems;
        for (size_t i = 0; i < elems; i++) {
            da[i] = (float)(((double)a[i] - (double)target[i]) * inv_n);
        }
        if (wubu_gpu_gemm_f32(&gcfg, 1.0f, 0.0f, true, false, n, da, dP,
                              cfg->dim, cfg->dim, cfg->batch,
                              cfg->dim, cfg->dim, cfg->dim) != 0) {
            goto done;
        }
        if (wubu_gpu_gemm_f32(&gcfg, 1.0f, 0.0f, false, true, da, P, dn,
                              cfg->batch, cfg->dim, cfg->dim,
                              cfg->dim, cfg->dim, cfg->dim) != 0) {
            goto done;
        }
        memset(dw, 0, cfg->dim * sizeof(float));
        if (wubu_gpu_rmsnorm_bwd_f32(&rcfg, y, w, rrms, dn, dy, dw,
                                     cfg->batch, cfg->dim) != 0) {
            goto done;
        }
        if (wubu_gpu_expmap0_bwd_f32(&bcfg, v, dy, dv, NULL,
                                     cfg->batch, cfg->dim) != 0) {
            goto done;
        }

        double gn2 = 0.0;
        for (size_t i = 0; i < p_elems; i++) {
            gn2 += (double)dP[i] * (double)dP[i];
        }
        for (size_t i = 0; i < cfg->dim; i++) {
            gn2 += (double)dw[i] * (double)dw[i];
        }
        double gn = sqrt(gn2);
        if (!isfinite(gn)) finite = false;
        final_grad = gn;
        if (gn > 0.0) {
            double scale = (double)cfg->lr / gn;
            for (size_t i = 0; i < p_elems; i++) {
                P[i] = (float)((double)P[i] - scale * (double)dP[i]);
            }
            for (size_t i = 0; i < cfg->dim; i++) {
                w[i] = (float)((double)w[i] - scale * (double)dw[i]);
            }
        }
    }

    if (wubu_gpu_expmap0_f32(&bcfg, v, y, cfg->batch, cfg->dim) != 0) goto done;
    if (wubu_gpu_rmsnorm_f32(&rcfg, y, w, n, rrms, cfg->batch, cfg->dim) != 0) {
        goto done;
    }
    if (wubu_gpu_gemm_f32(&gcfg, 1.0f, 0.0f, false, false, n, P, a,
                          cfg->batch, cfg->dim, cfg->dim,
                          cfg->dim, cfg->dim, cfg->dim) != 0) {
        goto done;
    }
    final_loss = gpu_step_mse(a, target, elems);
    if (!isfinite(final_loss)) finite = false;
    for (size_t b = 0; b < cfg->batch; b++) {
        double n2 = 0.0;
        for (size_t i = 0; i < cfg->dim; i++) {
            double x = (double)y[b * cfg->dim + i];
            n2 += x * x;
        }
        double bn2 = n2 * (double)cfg->curvature;
        if (!isfinite(bn2)) finite = false;
        if (bn2 > max_bn2) max_bn2 = bn2;
    }

    out->steps = cfg->steps;
    out->initial_loss = initial_loss;
    out->final_loss = final_loss;
    out->grad_norm = final_grad;
    out->max_bn2 = max_bn2;
    out->finite = finite;
    out->decreased = (final_loss < initial_loss);
    out->ok = out->finite && out->decreased;
    rc = out->ok ? 0 : -1;

done:
    free(v);
    free(y);
    free(n);
    free(rrms);
    free(w);
    free(P);
    free(dP);
    free(a);
    free(target);
    free(da);
    free(dn);
    free(dy);
    free(dv);
    free(dw);
    return rc;
}

/* ==========================================================================
 * Real WuBuModel forward/backward training step (main-loop dispatch path)
 * ========================================================================== */

#if !defined(WUBU_GPU_STANDALONE)
static double gpu_model_optimizer_step(WuBuModel *m, const double *grad,
                                       double lr, double grad_clip,
                                       const WuBuAdamWConfig *adamw_cfg)
{
    WuBuAdamWConfig cfg = adamw_cfg ? *adamw_cfg : wubu_adamw_config_default();

    double gn2 = 0.0;
    int grads_finite = 1;
    for (size_t i = 0u; i < m->n_params; i++) {
        if (!isfinite(grad[i])) { grads_finite = 0; break; }
        gn2 += grad[i] * grad[i];
    }
    if (!grads_finite) return NAN;
    double gnorm = sqrt(gn2);
    double clip_scale = 1.0;
    if (grad_clip > 0.0 && gnorm > grad_clip) clip_scale = grad_clip / gnorm;

    if (!m->opt_m) m->opt_m = (float *)calloc(m->n_params, sizeof(float));
    if (!m->opt_v) m->opt_v = (float *)calloc(m->n_params, sizeof(float));
    if (!m->opt_m || !m->opt_v) return gnorm;

    m->step += 1u;

    const WuBuOptType opt = (WuBuOptType)m->cfg.opt_type;
    const bool use_muon = (opt == WUBU_OPT_MUON);
    const bool use_riem_muon = (opt == WUBU_OPT_RIEMANN_MUON);
    const bool muon_active = use_muon || use_riem_muon;

    /* muP width-ratio factor (W2500-0529, W2500-0669). */
    const uint32_t mup_w0 = m->cfg.mup_base_width;
    const double mup_width_scale = (mup_w0 > 0u && m->cfg.d_model > 0u)
                                   ? ((double)mup_w0 / (double)m->cfg.d_model)
                                   : 1.0;

    if (muon_active) {
        WuBuMuonConfig muon_cfg = wubu_muon_config_default(&m->cfg);
        if (use_muon) {
            wubu_model_muon_update(m, grad, lr, clip_scale, cfg.weight_decay, &muon_cfg);
        }
        if (use_riem_muon) {
            wubu_model_riem_muon_update(m, grad, lr, clip_scale, &muon_cfg);
        }
    }

    /* Same bias-corrected moments and decoupled weight decay as the production
     * CPU training loop, over the same parameter segments, including the
     * configured conformal LR damping and boundary-invariant clip so the GPU
     * backend dispatch cannot silently fall back to the legacy update. The
     * Muon paths orthogonalize the hidden matrices above and skip them here. */
    int upd_rc = wubu_model_adamw_update_conformal(m, grad, lr, clip_scale, &cfg,
                                                   muon_active, use_riem_muon,
                                                   mup_width_scale, 1.0, false,
                                                   cfg.conformal_lr_exp,
                                                   cfg.max_tangent_norm);
    if (upd_rc != 0) return NAN;
    return gnorm;
}

/* Production CLI path: runs a real WuBuModel forward/backward step through the
 * model's own sequence path. Omitted from the standalone `libwubu_gpu.a` build
 * (scripts/build_wubu_gpu.sh) because that library links without wubu_model.c. */
int wubu_gpu_model_train_step(WuBuModel *m, const uint8_t *tokens,
                              size_t n_tokens, size_t seq_len,
                              double lr, double grad_clip,
                              const WuBuAdamWConfig *adamw_cfg,
                              WuBuGpuModelStepResult *out)
{
    if (!m || !tokens || !out) return -1;
    memset(out, 0, sizeof(*out));
    if (!isfinite(lr) || !(lr > 0.0)) return -1;
    size_t T = (seq_len > 0u) ? seq_len : (size_t)m->cfg.ctx_len;
    if (T < 2u) return -1;
    if (n_tokens < T + 1u) return -1;
    if (T > (size_t)m->cfg.ctx_len) T = (size_t)m->cfg.ctx_len;
    if (T < 2u) return -1;

#if defined(WUBU_USE_CUDA)
    if (wubu_gpu_active_kind() == WUBU_GPU_CUDA) {
        const char *why = NULL;
        if (!wubu_gpu_trainer_supported(m, &why)) {
            fprintf(stderr, "[WuBu GPU] CUDA trainer cannot run this config: %s\n",
                    why ? why : "unsupported configuration");
            return -3;
        }
        int create_rc = 0;
        WuBuGpuTrainer *tr = wubu_gpu_trainer_create(m, &create_rc);
        if (!tr) return (create_rc != 0) ? create_rc : -1;
        const WuBuAdamWConfig cfg_default = wubu_adamw_config_default();
        const WuBuAdamWConfig *ac = adamw_cfg ? adamw_cfg : &cfg_default;
        const double c = (m->cfg.c_min_base > 0.0f)
                             ? (double)m->cfg.c_min_base : 0.05;
        const int geometric = (m->cfg.euclidean_mode == 0u);
        (void)wubu_gpu_trainer_set_conformal(
            tr, geometric ? 1 : 0, ac->conformal_lr_exp,
            geometric ? 1 : 0, ac->max_tangent_norm, c,
            ac->conformal_lr_floor);
        int rc_dev = wubu_gpu_trainer_step(tr, tokens, T, lr, grad_clip,
                                           adamw_cfg, out);
        if (rc_dev == 0) {
            if (wubu_gpu_trainer_sync(tr, m) != 0) rc_dev = -1;
        }
        wubu_gpu_trainer_destroy(tr);
        return rc_dev;
    }
#endif

    if (wubu_gpu_active_kind() != WUBU_GPU_NONE_CPU) return -3;

    double *grad = (double *)calloc(m->n_params, sizeof(double));
    if (!grad) return -1;

    double bn2 = 0.0;
    double loss_before = wubu_seq_forward_backward(m, tokens, T, grad, &bn2);
    int rc = -1;
    if (!isfinite(loss_before) || !isfinite(bn2)) goto done;
    double max_bn2 = bn2;
    double gnorm = gpu_model_optimizer_step(m, grad, lr, grad_clip, adamw_cfg);
    if (!isfinite(gnorm)) goto done;

    int finite = 1;
    for (size_t i = 0u; i < m->n_params; i++) {
        if (!isfinite(m->params[i])) { finite = 0; break; }
    }
    if (!finite) goto done;

    memset(grad, 0, m->n_params * sizeof(double));
    double bn2_after = 0.0;
    double loss_after = wubu_seq_forward_backward(m, tokens, T, grad, &bn2_after);
    if (!isfinite(loss_after) || !isfinite(bn2_after)) goto done;
    if (bn2_after > max_bn2) max_bn2 = bn2_after;

    out->seq_len = T;
    out->loss_before = loss_before;
    out->loss_after = loss_after;
    out->grad_norm = gnorm;
    out->max_bn2 = max_bn2;
    out->finite = true;
    out->decreased = (loss_after < loss_before);
    rc = 0;

done:
    free(grad);
    return rc;
}
#endif /* !WUBU_GPU_STANDALONE */

/* ==========================================================================
 * Backend-dispatch device trainer wrappers
 * ========================================================================== */

int wubu_gpu_trainer_supported(const WuBuModel *m, const char **reason)
{
    if (reason) *reason = NULL;
#if defined(WUBU_USE_CUDA)
    if (wubu_gpu_active_kind() == WUBU_GPU_CUDA) {
        if (!m || !m->params) {
            if (reason) *reason = "model not initialised";
            return 0;
        }
        return wubu_cuda_trainer_config_supported(&m->cfg, reason);
    }
#endif
    (void)m;
    if (reason) *reason = "active backend has no device trainer";
    return 0;
}

WuBuGpuTrainer *wubu_gpu_trainer_create(WuBuModel *m, int *out_rc)
{
#if defined(WUBU_USE_CUDA)
    if (wubu_gpu_active_kind() == WUBU_GPU_CUDA &&
        wubu_gpu_trainer_supported(m, NULL)) {
        return wubu_cuda_trainer_create(m, out_rc);
    }
#endif
    (void)m;
    if (out_rc) *out_rc = -2;
    return NULL;
}

int wubu_gpu_trainer_step(WuBuGpuTrainer *tr, const uint8_t *tokens,
                          size_t seq_len, double lr, double grad_clip,
                          const WuBuAdamWConfig *adamw_cfg,
                          WuBuGpuModelStepResult *out)
{
#if defined(WUBU_USE_CUDA)
    if (wubu_gpu_active_kind() == WUBU_GPU_CUDA) {
        return wubu_cuda_trainer_step(tr, tokens, seq_len, lr, grad_clip,
                                      adamw_cfg, out);
    }
#endif
    (void)tr; (void)tokens; (void)seq_len; (void)lr; (void)grad_clip;
    (void)adamw_cfg; (void)out;
    return -2;
}

int wubu_gpu_trainer_step_batch(WuBuGpuTrainer *tr, const uint8_t *tokens,
                                size_t n_windows, size_t seq_len,
                                double lr, double grad_clip,
                                const WuBuAdamWConfig *adamw_cfg,
                                WuBuGpuModelStepResult *out)
{
#if defined(WUBU_USE_CUDA)
    if (wubu_gpu_active_kind() == WUBU_GPU_CUDA) {
        return wubu_cuda_trainer_step_batch(tr, tokens, n_windows, seq_len, lr,
                                            grad_clip, adamw_cfg, out);
    }
#endif
    (void)tr; (void)tokens; (void)n_windows; (void)seq_len; (void)lr;
    (void)grad_clip; (void)adamw_cfg; (void)out;
    return -2;
}

int wubu_gpu_trainer_set_recompute_loss(WuBuGpuTrainer *tr, int enabled)
{
#if defined(WUBU_USE_CUDA)
    if (wubu_gpu_active_kind() == WUBU_GPU_CUDA) {
        return wubu_cuda_trainer_set_after_loss(tr, enabled);
    }
#endif
    (void)tr; (void)enabled;
    return -2;
}

int wubu_gpu_trainer_set_ball_vae_eval_mean(WuBuGpuTrainer *tr, int enabled)
{
#if defined(WUBU_USE_CUDA)
    if (wubu_gpu_active_kind() == WUBU_GPU_CUDA) {
        return wubu_cuda_trainer_set_ball_vae_eval_mean(tr, enabled);
    }
#endif
    (void)tr; (void)enabled;
    return -2;
}

int wubu_gpu_trainer_set_conformal(WuBuGpuTrainer *tr, int conformal_lr,
                                   double conformal_lr_exp, int clip_boundary,
                                   double max_tangent_norm, double curvature,
                                   double conformal_lr_floor)
{
#if defined(WUBU_USE_CUDA)
    if (wubu_gpu_active_kind() == WUBU_GPU_CUDA) {
        return wubu_cuda_trainer_set_conformal(tr, conformal_lr,
                                               conformal_lr_exp, clip_boundary,
                                               max_tangent_norm, curvature,
                                               conformal_lr_floor);
    }
#endif
    (void)tr; (void)conformal_lr; (void)conformal_lr_exp;
    (void)clip_boundary; (void)max_tangent_norm; (void)curvature;
    (void)conformal_lr_floor;
    return -2;
}

int wubu_gpu_trainer_sync(WuBuGpuTrainer *tr, WuBuModel *m)
{
#if defined(WUBU_USE_CUDA)
    if (wubu_gpu_active_kind() == WUBU_GPU_CUDA) {
        return wubu_cuda_trainer_sync(tr, m);
    }
#endif
    (void)tr; (void)m;
    return -2;
}

int wubu_gpu_trainer_copy_grad(WuBuGpuTrainer *tr, float *out, size_t n)
{
#if defined(WUBU_USE_CUDA)
    if (wubu_gpu_active_kind() == WUBU_GPU_CUDA) {
        return wubu_cuda_trainer_copy_grad(tr, out, n);
    }
#endif
    (void)tr; (void)out; (void)n;
    return -2;
}

int wubu_gpu_trainer_stats(const WuBuGpuTrainer *tr, WuBuGpuTrainStats *out)
{
#if defined(WUBU_USE_CUDA)
    if (wubu_gpu_active_kind() == WUBU_GPU_CUDA) {
        return wubu_cuda_trainer_stats(tr, out);
    }
#endif
    (void)tr; (void)out;
    return -2;
}

void wubu_gpu_trainer_destroy(WuBuGpuTrainer *tr)
{
#if defined(WUBU_USE_CUDA)
    if (tr) wubu_cuda_trainer_destroy(tr);
#else
    (void)tr;
#endif
}
