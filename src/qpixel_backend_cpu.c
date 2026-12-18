#define _POSIX_C_SOURCE 200809L
#include "qpixel_backend.h"
#include "qpixel_quant.h"

#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

typedef struct {
    const QPixMatrixView *W;
    const float          *x_f32;
    const QPixBlockQ8_0  *x_q8;
    float                *y;
    float                 scale;
    bool                  accumulate;
} MatvecJob;

typedef struct {
    int             num_threads;
    pthread_t      *threads;
    pthread_mutex_t mu;
    pthread_cond_t  cv_work;
    pthread_cond_t  cv_done;
    bool            shutdown;
    uint64_t        job_gen;
    int             workers_done;
    MatvecJob       job;
    /* Reusable activation quantization buffer */
    QPixBlockQ8_0  *xq8_buf;
    size_t          xq8_cap_blocks;
} CpuBackendImpl;

typedef struct {
    CpuBackendImpl *pool;
    int             tid;
} WorkerArg;

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static void execute_matvec_slice(const MatvecJob *job, uint32_t r_start, uint32_t r_end) {
    const QPixMatrixView *W = job->W;
    const uint8_t *base = (const uint8_t *)W->data;
    size_t rb = W->row_bytes;
    uint32_t cols = W->cols;

    for (uint32_t r = r_start; r < r_end; ++r) {
        const uint8_t *row = base + (size_t)r * rb;
        float dot = 0.0f;

        switch (W->dtype) {
        case QPIX_DTYPE_F32:
            dot = qpix_vec_dot_f32((const float *)row, job->x_f32, cols);
            break;
        case QPIX_DTYPE_Q8_0:
            dot = qpix_vec_dot_q8_0_q8_0((const QPixBlockQ8_0 *)row, job->x_q8, cols);
            break;
        case QPIX_DTYPE_Q4_0:
            dot = qpix_vec_dot_q4_0_q8_0((const QPixBlockQ4_0 *)row, job->x_q8, cols);
            break;
        case QPIX_DTYPE_Q2_K:
            dot = qpix_vec_dot_q2_k_f32((const QPixBlockQ2_K *)row, job->x_f32, cols);
            break;
        case QPIX_DTYPE_F16: {
            const qpix_fp16_t *hrow = (const qpix_fp16_t *)row;
            for (uint32_t c = 0; c < cols; ++c) {
                dot += qpix_fp16_to_fp32(hrow[c]) * job->x_f32[c];
            }
            break;
        }
        }

        if (job->accumulate) {
            job->y[r] += job->scale * dot;
        } else {
            job->y[r] = dot;
        }
    }
}

static void *worker_main(void *arg) {
    WorkerArg *wa = (WorkerArg *)arg;
    CpuBackendImpl *pool = wa->pool;
    int tid = wa->tid;
    free(wa);

    uint64_t seen_gen = 0;
    for (;;) {
        pthread_mutex_lock(&pool->mu);
        while (!pool->shutdown && pool->job_gen == seen_gen) {
            pthread_cond_wait(&pool->cv_work, &pool->mu);
        }
        if (pool->shutdown) {
            pthread_mutex_unlock(&pool->mu);
            break;
        }
        seen_gen = pool->job_gen;
        MatvecJob job = pool->job;
        pthread_mutex_unlock(&pool->mu);

        uint32_t rows = job.W->rows;
        uint32_t chunk = (rows + (uint32_t)pool->num_threads - 1) / (uint32_t)pool->num_threads;
        uint32_t r0 = (uint32_t)tid * chunk;
        uint32_t r1 = r0 + chunk;
        if (r1 > rows) r1 = rows;
        if (r0 < r1) {
            execute_matvec_slice(&job, r0, r1);
        }

        pthread_mutex_lock(&pool->mu);
        pool->workers_done++;
        if (pool->workers_done == pool->num_threads - 1) {
            pthread_cond_signal(&pool->cv_done);
        }
        pthread_mutex_unlock(&pool->mu);
    }
    return NULL;
}

static void cpu_matvec_common(
    QPixBackend          *self,
    float                *y,
    const QPixMatrixView *W,
    const float          *x,
    float                 scale,
    bool                  accumulate) {
    CpuBackendImpl *pool = (CpuBackendImpl *)self->impl;
    double t0 = now_ms();

    /* Pre-quantize input vector to Q8_0 once for Q8_0 / Q4_0 weights */
    const QPixBlockQ8_0 *xq8 = NULL;
    if (W->dtype == QPIX_DTYPE_Q8_0 || W->dtype == QPIX_DTYPE_Q4_0) {
        size_t nb = (W->cols + QPIX_QK8_0 - 1) / QPIX_QK8_0;
        if (nb > pool->xq8_cap_blocks) {
            QPixBlockQ8_0 *nbuf = (QPixBlockQ8_0 *)realloc(pool->xq8_buf, nb * sizeof(QPixBlockQ8_0));
            if (nbuf) {
                pool->xq8_buf = nbuf;
                pool->xq8_cap_blocks = nb;
            }
        }
        qpix_quantize_row_q8_0(x, pool->xq8_buf, W->cols);
        xq8 = pool->xq8_buf;
    }

    MatvecJob job;
    job.W = W;
    job.x_f32 = x;
    job.x_q8 = xq8;
    job.y = y;
    job.scale = scale;
    job.accumulate = accumulate;

    /* Avoid thread wakeups for tiny matrices */
    if (pool->num_threads <= 1 || W->rows < 64) {
        execute_matvec_slice(&job, 0, W->rows);
    } else {
        pthread_mutex_lock(&pool->mu);
        pool->job = job;
        pool->workers_done = 0;
        pool->job_gen++;
        pthread_cond_broadcast(&pool->cv_work);
        pthread_mutex_unlock(&pool->mu);

        /* Main thread handles slice 0 */
        uint32_t chunk = (W->rows + (uint32_t)pool->num_threads - 1) / (uint32_t)pool->num_threads;
        uint32_t r1 = chunk < W->rows ? chunk : W->rows;
        execute_matvec_slice(&job, 0, r1);

        pthread_mutex_lock(&pool->mu);
        while (pool->workers_done < pool->num_threads - 1) {
            pthread_cond_wait(&pool->cv_done, &pool->mu);
        }
        pthread_mutex_unlock(&pool->mu);
    }

    self->stats.cpu_matvec_calls++;
    self->stats.cpu_flops_est += 2ULL * (uint64_t)W->rows * (uint64_t)W->cols;
    self->stats.cpu_time_ms += (now_ms() - t0);
}

static void cpu_matvec(QPixBackend *self, float *y, const QPixMatrixView *W, const float *x, bool prefer_npu) {
    (void)prefer_npu;
    cpu_matvec_common(self, y, W, x, 1.0f, false);
}

static void cpu_matvec_acc(QPixBackend *self, float *y, const QPixMatrixView *W, const float *x, float scale, bool prefer_npu) {
    (void)prefer_npu;
    cpu_matvec_common(self, y, W, x, scale, true);
}

static void cpu_rmsnorm(QPixBackend *self, float *out, const float *x, const float *weight, size_t n, float eps) {
    (void)self;
    float ss = qpix_vec_dot_f32(x, x, n);
    float inv_rms = 1.0f / sqrtf(ss / (float)n + eps);
    for (size_t i = 0; i < n; ++i) {
        out[i] = x[i] * inv_rms * weight[i];
    }
}

static void cpu_swiglu(QPixBackend *self, float *out, const float *gate, const float *up, size_t n) {
    (void)self;
    for (size_t i = 0; i < n; ++i) {
        float g = gate[i];
        float silu = g / (1.0f + expf(-g));
        out[i] = silu * up[i];
    }
}

static void cpu_destroy(QPixBackend *self) {
    if (!self) return;
    CpuBackendImpl *pool = (CpuBackendImpl *)self->impl;
    if (pool) {
        if (pool->num_threads > 1 && pool->threads) {
            pthread_mutex_lock(&pool->mu);
            pool->shutdown = true;
            pthread_cond_broadcast(&pool->cv_work);
            pthread_mutex_unlock(&pool->mu);
            for (int t = 1; t < pool->num_threads; ++t) {
                pthread_join(pool->threads[t - 1], NULL);
            }
            free(pool->threads);
        }
        pthread_mutex_destroy(&pool->mu);
        pthread_cond_destroy(&pool->cv_work);
        pthread_cond_destroy(&pool->cv_done);
        free(pool->xq8_buf);
        free(pool);
    }
    free(self);
}

QPixBackend *qpix_backend_create_cpu(int num_threads) {
    if (num_threads <= 0) {
        long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
        num_threads = (ncpu > 0) ? (int)ncpu : 4;
        if (num_threads > 8) num_threads = 8; /* Optimal sweet spot for memory-bound LLM decode */
    }

    QPixBackend *be = (QPixBackend *)calloc(1, sizeof(QPixBackend));
    CpuBackendImpl *pool = (CpuBackendImpl *)calloc(1, sizeof(CpuBackendImpl));
    if (!be || !pool) {
        free(be);
        free(pool);
        return NULL;
    }

    pool->num_threads = num_threads;
    pthread_mutex_init(&pool->mu, NULL);
    pthread_cond_init(&pool->cv_work, NULL);
    pthread_cond_init(&pool->cv_done, NULL);

    if (num_threads > 1) {
        pool->threads = (pthread_t *)calloc((size_t)(num_threads - 1), sizeof(pthread_t));
        for (int t = 1; t < num_threads; ++t) {
            WorkerArg *wa = (WorkerArg *)malloc(sizeof(WorkerArg));
            wa->pool = pool;
            wa->tid = t;
            pthread_create(&pool->threads[t - 1], NULL, worker_main, wa);
        }
    }

#if defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
    be->name = "CPU-ARMv9-NEON-DotProd";
#elif defined(__ARM_NEON)
    be->name = "CPU-ARM64-NEON";
#elif defined(__AVX2__)
    be->name = "CPU-x86_64-AVX2-FMA";
#else
    be->name = "CPU-Scalar-C11";
#endif
    be->type = QPIX_BACKEND_CPU;
    be->npu_hardware_active = false;
    be->impl = pool;
    be->matvec = cpu_matvec;
    be->matvec_acc = cpu_matvec_acc;
    be->rmsnorm = cpu_rmsnorm;
    be->swiglu = cpu_swiglu;
    be->destroy = cpu_destroy;
    return be;
}
