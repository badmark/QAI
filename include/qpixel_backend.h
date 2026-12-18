#ifndef QPIXEL_BACKEND_H
#define QPIXEL_BACKEND_H

#include "qpixel_config.h"
#include "qpixel_tensor.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Telemetry collected by compute backends (especially NPU vs CPU split) */
typedef struct {
    uint64_t cpu_matvec_calls;
    uint64_t npu_matvec_calls;
    uint64_t cpu_flops_est;
    uint64_t npu_flops_est;
    double   cpu_time_ms;
    double   npu_time_ms;
} QPixBackendStats;

/* Pluggable hardware compute backend (CPU SIMD / Tensor G6 NPU via LiteRT) */
typedef struct QPixBackend QPixBackend;

struct QPixBackend {
    const char     *name;
    QPixBackendType type;
    bool            npu_hardware_active;
    void           *impl;
    QPixBackendStats stats;

    /* Matrix-vector multiply: y[rows] = W[rows x cols] @ x[cols] */
    void (*matvec)(QPixBackend *self, float *y, const QPixMatrixView *W, const float *x, bool prefer_npu);

    /* Accumulating matrix-vector multiply: y[rows] += scale * (W[rows x cols] @ x[cols]) */
    void (*matvec_acc)(QPixBackend *self, float *y, const QPixMatrixView *W, const float *x, float scale, bool prefer_npu);

    /* RMSNorm: out[i] = (x[i] / rms(x)) * weight[i] */
    void (*rmsnorm)(QPixBackend *self, float *out, const float *x, const float *weight, size_t n, float eps);

    /* SwiGLU elementwise: out[i] = silu(gate[i]) * up[i] */
    void (*swiglu)(QPixBackend *self, float *out, const float *gate, const float *up, size_t n);

    /* Cleanup */
    void (*destroy)(QPixBackend *self);
};

/* Factory functions */
QPixBackend *qpix_backend_create_cpu(int num_threads);
QPixBackend *qpix_backend_create_npu_litert(const QPixRuntimeConfig *rcfg, QPixBackend *cpu_fallback);
QPixBackend *qpix_backend_create(const QPixRuntimeConfig *rcfg);
void         qpix_backend_destroy(QPixBackend *backend);
void         qpix_backend_print_stats(const QPixBackend *backend);

#ifdef __cplusplus
}
#endif

#endif /* QPIXEL_BACKEND_H */
