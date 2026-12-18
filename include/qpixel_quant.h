#ifndef QPIXEL_QUANT_H
#define QPIXEL_QUANT_H

#include "qpixel_config.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Block sizes for quantized formats */
#define QPIX_QK8_0 32
#define QPIX_QK4_0 32
#define QPIX_QK2_K 64

/* IEEE 754 binary16 stored as uint16_t */
typedef uint16_t qpix_fp16_t;

/* Q8_0: 32 weights per block, 34 bytes (8.5 bits/weight) */
typedef struct {
    qpix_fp16_t d;                  /* scale */
    int8_t      qs[QPIX_QK8_0];     /* quantized int8 values */
} QPixBlockQ8_0;

/* Q4_0: 32 weights per block, 18 bytes (4.5 bits/weight) */
typedef struct {
    qpix_fp16_t d;                  /* scale */
    uint8_t     qs[QPIX_QK4_0 / 2]; /* packed 4-bit nibbles (val - 8) */
} QPixBlockQ4_0;

/* Q2_K: 64 weights per block, 20 bytes (2.5 bits/weight) */
typedef struct {
    qpix_fp16_t d;                  /* scale */
    qpix_fp16_t m;                  /* min offset */
    uint8_t     qs[QPIX_QK2_K / 4]; /* packed 2-bit values (0..3) */
} QPixBlockQ2_K;

/* FP16 <-> FP32 conversion */
float qpix_fp16_to_fp32(qpix_fp16_t h);
qpix_fp16_t qpix_fp32_to_fp16(float f);

/* Row byte size for a given dtype and number of elements */
size_t qpix_dtype_row_bytes(QPixDType dtype, size_t n_elems);
const char *qpix_dtype_name(QPixDType dtype);

/* Quantize FP32 vector into quantized format */
void qpix_quantize_row_q8_0(const float *src, QPixBlockQ8_0 *dst, size_t n);
void qpix_quantize_row_q4_0(const float *src, QPixBlockQ4_0 *dst, size_t n);
void qpix_quantize_row_q2_k(const float *src, QPixBlockQ2_K *dst, size_t n);
void qpix_quantize_row(const float *src, void *dst, size_t n, QPixDType dtype);

/* Dequantize quantized row back to FP32 */
void qpix_dequantize_row_q8_0(const QPixBlockQ8_0 *src, float *dst, size_t n);
void qpix_dequantize_row_q4_0(const QPixBlockQ4_0 *src, float *dst, size_t n);
void qpix_dequantize_row_q2_k(const QPixBlockQ2_K *src, float *dst, size_t n);
void qpix_dequantize_row(const void *src, float *dst, size_t n, QPixDType dtype);

/* SIMD-accelerated dot products: weight_row (quantized) . act_row (F32 or Q8_0) */
float qpix_vec_dot_f32(const float *a, const float *b, size_t n);
float qpix_vec_dot_q8_0_q8_0(const QPixBlockQ8_0 *w, const QPixBlockQ8_0 *x, size_t n);
float qpix_vec_dot_q4_0_q8_0(const QPixBlockQ4_0 *w, const QPixBlockQ8_0 *x, size_t n);
float qpix_vec_dot_q2_k_f32(const QPixBlockQ2_K *w, const float *x, size_t n);

#ifdef __cplusplus
}
#endif

#endif /* QPIXEL_QUANT_H */
