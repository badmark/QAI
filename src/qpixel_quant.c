#include "qpixel_quant.h"
#include <math.h>
#include <string.h>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

/* IEEE 754 binary16 <-> binary32 software conversion (portable, exact) */
float qpix_fp16_to_fp32(qpix_fp16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits;

    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            /* Subnormal */
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }

    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

qpix_fp16_t qpix_fp32_to_fp16(float f) {
    uint32_t bits;
    memcpy(&bits, &f, sizeof(bits));

    uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t  exp  = (int32_t)((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x007FFFFFu;

    if (exp <= 0) {
        if (exp < -10) return (qpix_fp16_t)sign;
        mant = (mant | 0x00800000u) >> (1 - exp);
        return (qpix_fp16_t)(sign | ((mant + 0x00001000u) >> 13));
    } else if (exp >= 31) {
        return (qpix_fp16_t)(sign | 0x7C00u);
    }
    return (qpix_fp16_t)(sign | ((uint32_t)exp << 10) | ((mant + 0x00001000u) >> 13));
}

size_t qpix_dtype_row_bytes(QPixDType dtype, size_t n_elems) {
    switch (dtype) {
    case QPIX_DTYPE_F32:  return n_elems * sizeof(float);
    case QPIX_DTYPE_F16:  return n_elems * sizeof(qpix_fp16_t);
    case QPIX_DTYPE_Q8_0: return ((n_elems + QPIX_QK8_0 - 1) / QPIX_QK8_0) * sizeof(QPixBlockQ8_0);
    case QPIX_DTYPE_Q4_0: return ((n_elems + QPIX_QK4_0 - 1) / QPIX_QK4_0) * sizeof(QPixBlockQ4_0);
    case QPIX_DTYPE_Q2_K: return ((n_elems + QPIX_QK2_K - 1) / QPIX_QK2_K) * sizeof(QPixBlockQ2_K);
    default:              return n_elems * sizeof(float);
    }
}

const char *qpix_dtype_name(QPixDType dtype) {
    switch (dtype) {
    case QPIX_DTYPE_F32:  return "F32";
    case QPIX_DTYPE_F16:  return "F16";
    case QPIX_DTYPE_Q8_0: return "Q8_0";
    case QPIX_DTYPE_Q4_0: return "Q4_0";
    case QPIX_DTYPE_Q2_K: return "Q2_K";
    default:              return "UNKNOWN";
    }
}

void qpix_quantize_row_q8_0(const float *src, QPixBlockQ8_0 *dst, size_t n) {
    size_t nb = (n + QPIX_QK8_0 - 1) / QPIX_QK8_0;
    for (size_t b = 0; b < nb; ++b) {
        size_t base = b * QPIX_QK8_0;
        float amax = 0.0f;
        for (size_t j = 0; j < QPIX_QK8_0; ++j) {
            float v = (base + j < n) ? fabsf(src[base + j]) : 0.0f;
            if (v > amax) amax = v;
        }
        float d = amax / 127.0f;
        float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        dst[b].d = qpix_fp32_to_fp16(d);
        for (size_t j = 0; j < QPIX_QK8_0; ++j) {
            float v = (base + j < n) ? src[base + j] : 0.0f;
            int q = (int)lrintf(v * id);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            dst[b].qs[j] = (int8_t)q;
        }
    }
}

void qpix_quantize_row_q4_0(const float *src, QPixBlockQ4_0 *dst, size_t n) {
    size_t nb = (n + QPIX_QK4_0 - 1) / QPIX_QK4_0;
    for (size_t b = 0; b < nb; ++b) {
        size_t base = b * QPIX_QK4_0;
        float amax = 0.0f;
        for (size_t j = 0; j < QPIX_QK4_0; ++j) {
            float v = (base + j < n) ? fabsf(src[base + j]) : 0.0f;
            if (v > amax) amax = v;
        }
        float d = amax / 7.0f;
        float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        dst[b].d = qpix_fp32_to_fp16(d);
        for (size_t j = 0; j < QPIX_QK4_0 / 2; ++j) {
            float v0 = (base + j * 2 < n) ? src[base + j * 2] : 0.0f;
            float v1 = (base + j * 2 + 1 < n) ? src[base + j * 2 + 1] : 0.0f;
            int q0 = (int)lrintf(v0 * id) + 8;
            int q1 = (int)lrintf(v1 * id) + 8;
            if (q0 < 0) q0 = 0;
            if (q0 > 15) q0 = 15;
            if (q1 < 0) q1 = 0;
            if (q1 > 15) q1 = 15;
            dst[b].qs[j] = (uint8_t)((q0 & 0x0F) | ((q1 & 0x0F) << 4));
        }
    }
}

void qpix_quantize_row_q2_k(const float *src, QPixBlockQ2_K *dst, size_t n) {
    size_t nb = (n + QPIX_QK2_K - 1) / QPIX_QK2_K;
    for (size_t b = 0; b < nb; ++b) {
        size_t base = b * QPIX_QK2_K;
        float vmin = (base < n) ? src[base] : 0.0f;
        float vmax = vmin;
        for (size_t j = 1; j < QPIX_QK2_K; ++j) {
            float v = (base + j < n) ? src[base + j] : 0.0f;
            if (v < vmin) vmin = v;
            if (v > vmax) vmax = v;
        }
        float d = (vmax - vmin) / 3.0f;
        float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        dst[b].d = qpix_fp32_to_fp16(d);
        dst[b].m = qpix_fp32_to_fp16(vmin);
        for (size_t j = 0; j < QPIX_QK2_K / 4; ++j) {
            uint8_t packed = 0;
            for (size_t k = 0; k < 4; ++k) {
                size_t idx = base + j * 4 + k;
                float v = (idx < n) ? src[idx] : vmin;
                int q = (int)lrintf((v - vmin) * id);
                if (q < 0) q = 0;
                if (q > 3) q = 3;
                packed |= (uint8_t)((q & 0x03) << (k * 2));
            }
            dst[b].qs[j] = packed;
        }
    }
}

void qpix_quantize_row(const float *src, void *dst, size_t n, QPixDType dtype) {
    switch (dtype) {
    case QPIX_DTYPE_F32:
        memcpy(dst, src, n * sizeof(float));
        break;
    case QPIX_DTYPE_F16: {
        qpix_fp16_t *out = (qpix_fp16_t *)dst;
        for (size_t i = 0; i < n; ++i) out[i] = qpix_fp32_to_fp16(src[i]);
        break;
    }
    case QPIX_DTYPE_Q8_0:
        qpix_quantize_row_q8_0(src, (QPixBlockQ8_0 *)dst, n);
        break;
    case QPIX_DTYPE_Q4_0:
        qpix_quantize_row_q4_0(src, (QPixBlockQ4_0 *)dst, n);
        break;
    case QPIX_DTYPE_Q2_K:
        qpix_quantize_row_q2_k(src, (QPixBlockQ2_K *)dst, n);
        break;
    }
}

void qpix_dequantize_row_q8_0(const QPixBlockQ8_0 *src, float *dst, size_t n) {
    size_t nb = (n + QPIX_QK8_0 - 1) / QPIX_QK8_0;
    for (size_t b = 0; b < nb; ++b) {
        float d = qpix_fp16_to_fp32(src[b].d);
        size_t base = b * QPIX_QK8_0;
        for (size_t j = 0; j < QPIX_QK8_0 && base + j < n; ++j) {
            dst[base + j] = (float)src[b].qs[j] * d;
        }
    }
}

void qpix_dequantize_row_q4_0(const QPixBlockQ4_0 *src, float *dst, size_t n) {
    size_t nb = (n + QPIX_QK4_0 - 1) / QPIX_QK4_0;
    for (size_t b = 0; b < nb; ++b) {
        float d = qpix_fp16_to_fp32(src[b].d);
        size_t base = b * QPIX_QK4_0;
        for (size_t j = 0; j < QPIX_QK4_0 / 2; ++j) {
            uint8_t byte = src[b].qs[j];
            int q0 = (int)(byte & 0x0F) - 8;
            int q1 = (int)(byte >> 4) - 8;
            if (base + j * 2 < n)     dst[base + j * 2]     = (float)q0 * d;
            if (base + j * 2 + 1 < n) dst[base + j * 2 + 1] = (float)q1 * d;
        }
    }
}

void qpix_dequantize_row_q2_k(const QPixBlockQ2_K *src, float *dst, size_t n) {
    size_t nb = (n + QPIX_QK2_K - 1) / QPIX_QK2_K;
    for (size_t b = 0; b < nb; ++b) {
        float d = qpix_fp16_to_fp32(src[b].d);
        float m = qpix_fp16_to_fp32(src[b].m);
        size_t base = b * QPIX_QK2_K;
        for (size_t j = 0; j < QPIX_QK2_K / 4; ++j) {
            uint8_t byte = src[b].qs[j];
            for (size_t k = 0; k < 4; ++k) {
                size_t idx = base + j * 4 + k;
                if (idx < n) {
                    int q = (byte >> (k * 2)) & 0x03;
                    dst[idx] = (float)q * d + m;
                }
            }
        }
    }
}

void qpix_dequantize_row(const void *src, float *dst, size_t n, QPixDType dtype) {
    switch (dtype) {
    case QPIX_DTYPE_F32:
        memcpy(dst, src, n * sizeof(float));
        break;
    case QPIX_DTYPE_F16: {
        const qpix_fp16_t *in = (const qpix_fp16_t *)src;
        for (size_t i = 0; i < n; ++i) dst[i] = qpix_fp16_to_fp32(in[i]);
        break;
    }
    case QPIX_DTYPE_Q8_0:
        qpix_dequantize_row_q8_0((const QPixBlockQ8_0 *)src, dst, n);
        break;
    case QPIX_DTYPE_Q4_0:
        qpix_dequantize_row_q4_0((const QPixBlockQ4_0 *)src, dst, n);
        break;
    case QPIX_DTYPE_Q2_K:
        qpix_dequantize_row_q2_k((const QPixBlockQ2_K *)src, dst, n);
        break;
    }
}

/* ========================= SIMD Dot Products ========================= */

float qpix_vec_dot_f32(const float *a, const float *b, size_t n) {
#if defined(__AVX2__) && defined(__FMA__)
    __m256 acc = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc);
    }
    __m128 lo = _mm256_castps256_ps128(acc);
    __m128 hi = _mm256_extractf128_ps(acc, 1);
    __m128 sum = _mm_add_ps(lo, hi);
    sum = _mm_hadd_ps(sum, sum);
    sum = _mm_hadd_ps(sum, sum);
    float res = _mm_cvtss_f32(sum);
    for (; i < n; ++i) res += a[i] * b[i];
    return res;
#elif defined(__ARM_NEON)
    float32x4_t acc = vdupq_n_f32(0.0f);
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        acc = vfmaq_f32(acc, vld1q_f32(a + i), vld1q_f32(b + i));
    }
    float res = vaddvq_f32(acc);
    for (; i < n; ++i) res += a[i] * b[i];
    return res;
#else
    float sum = 0.0f;
    for (size_t i = 0; i < n; ++i) sum += a[i] * b[i];
    return sum;
#endif
}

float qpix_vec_dot_q8_0_q8_0(const QPixBlockQ8_0 *w, const QPixBlockQ8_0 *x, size_t n) {
    size_t nb = (n + QPIX_QK8_0 - 1) / QPIX_QK8_0;
    float total = 0.0f;

    for (size_t b = 0; b < nb; ++b) {
        float scale = qpix_fp16_to_fp32(w[b].d) * qpix_fp16_to_fp32(x[b].d);
#if defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
        int32x4_t acc = vdupq_n_s32(0);
        acc = vdotq_s32(acc, vld1q_s8(w[b].qs),      vld1q_s8(x[b].qs));
        acc = vdotq_s32(acc, vld1q_s8(w[b].qs + 16), vld1q_s8(x[b].qs + 16));
        int32_t isum = vaddvq_s32(acc);
        total += scale * (float)isum;
#elif defined(__AVX2__)
        __m256i vw = _mm256_loadu_si256((const __m256i *)w[b].qs);
        __m256i vx = _mm256_loadu_si256((const __m256i *)x[b].qs);
        /* Sign trick for AVX2 signed*signed 8-bit dot product */
        __m256i aw = _mm256_sign_epi8(vw, vw);
        __m256i sx = _mm256_sign_epi8(vx, vw);
        __m256i prod16 = _mm256_maddubs_epi16(aw, sx);
        __m256i ones = _mm256_set1_epi16(1);
        __m256i prod32 = _mm256_madd_epi16(prod16, ones);
        __m128i lo = _mm256_castsi256_si128(prod32);
        __m128i hi = _mm256_extracti128_si256(prod32, 1);
        __m128i s = _mm_add_epi32(lo, hi);
        s = _mm_hadd_epi32(s, s);
        s = _mm_hadd_epi32(s, s);
        total += scale * (float)_mm_cvtsi128_si32(s);
#else
        int32_t isum = 0;
        for (size_t j = 0; j < QPIX_QK8_0; ++j) {
            isum += (int32_t)w[b].qs[j] * (int32_t)x[b].qs[j];
        }
        total += scale * (float)isum;
#endif
    }
    return total;
}

float qpix_vec_dot_q4_0_q8_0(const QPixBlockQ4_0 *w, const QPixBlockQ8_0 *x, size_t n) {
    size_t nb = (n + QPIX_QK4_0 - 1) / QPIX_QK4_0;
    float total = 0.0f;

    for (size_t b = 0; b < nb; ++b) {
        float scale = qpix_fp16_to_fp32(w[b].d) * qpix_fp16_to_fp32(x[b].d);
        int32_t isum = 0;
        for (size_t j = 0; j < QPIX_QK4_0 / 2; ++j) {
            uint8_t byte = w[b].qs[j];
            int32_t q0 = (int32_t)(byte & 0x0F) - 8;
            int32_t q1 = (int32_t)(byte >> 4) - 8;
            isum += q0 * (int32_t)x[b].qs[j * 2] + q1 * (int32_t)x[b].qs[j * 2 + 1];
        }
        total += scale * (float)isum;
    }
    return total;
}

float qpix_vec_dot_q2_k_f32(const QPixBlockQ2_K *w, const float *x, size_t n) {
    size_t nb = (n + QPIX_QK2_K - 1) / QPIX_QK2_K;
    float total = 0.0f;

    for (size_t b = 0; b < nb; ++b) {
        float d = qpix_fp16_to_fp32(w[b].d);
        float m = qpix_fp16_to_fp32(w[b].m);
        size_t base = b * QPIX_QK2_K;
        float sum_qx = 0.0f;
        float sum_x  = 0.0f;
        for (size_t j = 0; j < QPIX_QK2_K / 4; ++j) {
            uint8_t byte = w[b].qs[j];
            size_t idx = base + j * 4;
            if (idx + 4 <= n) {
                float x0 = x[idx + 0];
                float x1 = x[idx + 1];
                float x2 = x[idx + 2];
                float x3 = x[idx + 3];
                sum_qx += (float)((byte >> 0) & 3) * x0
                        + (float)((byte >> 2) & 3) * x1
                        + (float)((byte >> 4) & 3) * x2
                        + (float)((byte >> 6) & 3) * x3;
                sum_x += x0 + x1 + x2 + x3;
            } else {
                for (size_t k = 0; k < 4 && idx + k < n; ++k) {
                    float xk = x[idx + k];
                    sum_qx += (float)((byte >> (k * 2)) & 3) * xk;
                    sum_x += xk;
                }
            }
        }
        total += d * sum_qx + m * sum_x;
    }
    return total;
}
