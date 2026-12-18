#include "qpixel_backend.h"
#include "qpixel_config.h"
#include "qpixel_expert_cache.h"
#include "qpixel_model.h"
#include "qpixel_quant.h"
#include "qpixel_sampler.h"
#include "qpixel_tokenizer.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void test_quantization_roundtrip(void) {
    printf("[TEST] Quantization roundtrip & SIMD dot products (Q8_0, Q4_0, Q2_K)... ");
    const size_t N = 256;
    float a[256], b[256], rec[256];
    for (size_t i = 0; i < N; ++i) {
        a[i] = sinf((float)i * 0.13f) * 1.5f;
        b[i] = cosf((float)i * 0.07f) * 0.9f;
    }

    float ref_dot = qpix_vec_dot_f32(a, b, N);

    /* Q8_0 */
    QPixBlockQ8_0 qa8[8], qb8[8];
    qpix_quantize_row_q8_0(a, qa8, N);
    qpix_quantize_row_q8_0(b, qb8, N);
    qpix_dequantize_row_q8_0(qa8, rec, N);
    float dot_q8 = qpix_vec_dot_q8_0_q8_0(qa8, qb8, N);
    assert(fabsf(dot_q8 - ref_dot) < 0.5f);

    /* Q4_0 */
    QPixBlockQ4_0 qa4[8];
    qpix_quantize_row_q4_0(a, qa4, N);
    qpix_dequantize_row_q4_0(qa4, rec, N);
    float dot_q4 = qpix_vec_dot_q4_0_q8_0(qa4, qb8, N);
    assert(fabsf(dot_q4 - ref_dot) < 5.0f);

    /* Q2_K */
    QPixBlockQ2_K qa2[4];
    qpix_quantize_row_q2_k(a, qa2, N);
    qpix_dequantize_row_q2_k(qa2, rec, N);
    float dot_q2 = qpix_vec_dot_q2_k_f32(qa2, b, N);
    assert(fabsf(dot_q2 - ref_dot) < 12.0f);

    printf("PASS (ref=%.2f, q8=%.2f, q4=%.2f, q2=%.2f)\n", ref_dot, dot_q8, dot_q4, dot_q2);
}

static void test_pixel11_memory_budgets(void) {
    printf("[TEST] Pixel 11 Pro 16 GB RAM budget calculations... ");
    QPixRuntimeConfig rcfg = qpix_runtime_default();

    QPixModelConfig full = qpix_config_preset(QPIX_PROFILE_QWEN4_FULL_35B);
    QPixMemoryEstimate e_full = qpix_estimate_memory(&full, &rcfg);
    assert(!e_full.fits_pixel11_16gb); /* Unmodified 56B with Engram cannot fit in 16 GB */

    QPixModelConfig stream = qpix_config_preset(QPIX_PROFILE_PIXEL11_16GB_STREAM);
    QPixMemoryEstimate e_stream = qpix_estimate_memory(&stream, &rcfg);
    assert(e_stream.fits_pixel11_16gb);

    QPixModelConfig pruned = qpix_config_preset(QPIX_PROFILE_PIXEL11_16GB_PRUNED);
    QPixMemoryEstimate e_pruned = qpix_estimate_memory(&pruned, &rcfg);
    assert(e_pruned.fits_pixel11_16gb);

    QPixModelConfig turbo = qpix_config_preset(QPIX_PROFILE_PIXEL11_16GB_TURBO);
    QPixMemoryEstimate e_turbo = qpix_estimate_memory(&turbo, &rcfg);
    assert(e_turbo.fits_pixel11_16gb);
    assert(e_turbo.resident_expert_cache_bytes == e_turbo.all_routed_experts_bytes); /* 100% RAM resident */

    printf("PASS (stream=%.2fGB, pruned=%.2fGB, turbo=%.2fGB)\n",
           (double)e_stream.total_ram_bytes / (1024.0 * 1024.0 * 1024.0),
           (double)e_pruned.total_ram_bytes / (1024.0 * 1024.0 * 1024.0),
           (double)e_turbo.total_ram_bytes / (1024.0 * 1024.0 * 1024.0));
}

static void test_e2e_model_and_lru_eviction(const char *model_path) {
    printf("[TEST] E2E Qwen4 hybrid forward pass (DeltaNet + QSA + MoE + Engram + NPU-Sim)... ");

    /* Force a tiny expert cache (~32 KB) to actively exercise LRU eviction & flash demand-paging */
    QPixRuntimeConfig rcfg = qpix_runtime_default();
    rcfg.backend = QPIX_BACKEND_NPU_SIM;
    rcfg.num_threads = 4;
    rcfg.expert_cache_mb = 0;

    QPixModel *m = qpix_model_load(model_path, &rcfg);
    assert(m != NULL);
    assert(m->num_deltanet_layers == 3);
    assert(m->num_qsa_layers == 1);
    assert(m->engram.enabled);

    QPixSamplerConfig scfg = qpix_sampler_default();
    scfg.temperature = 0.0f; /* Deterministic greedy */

    const float *logits = NULL;
    for (uint32_t pos = 0; pos < 12; ++pos) {
        logits = qpix_model_forward(m, (pos + 10) % m->config.vocab_size, pos);
        assert(logits != NULL);
        for (uint32_t v = 0; v < m->config.vocab_size; ++v) {
            assert(!isnan(logits[v]) && !isinf(logits[v]));
        }
    }

    uint32_t tok_a = qpix_sample_token(logits, m->config.vocab_size, &scfg, NULL, 0);
    assert(tok_a < m->config.vocab_size);

    /* Verify NPU offload telemetry recorded dense projections on NPU */
    assert(m->backend->stats.npu_matvec_calls > 0);
    assert(m->backend->stats.npu_flops_est > m->backend->stats.cpu_flops_est);

    /* Verify reset_state produces identical deterministic logits */
    qpix_model_reset_state(m);
    const float *logits2 = NULL;
    for (uint32_t pos = 0; pos < 12; ++pos) {
        logits2 = qpix_model_forward(m, (pos + 10) % m->config.vocab_size, pos);
    }
    uint32_t tok_b = qpix_sample_token(logits2, m->config.vocab_size, &scfg, NULL, 0);
    assert(tok_a == tok_b);

    QPixExpertCacheStats cs = qpix_expert_cache_stats(m->expert_cache);
    assert(cs.hits > 0 && cs.misses > 0);

    qpix_model_free(m);
    printf("PASS (deterministic token=%u, cache hits=%llu misses=%llu)\n",
           tok_a, (unsigned long long)cs.hits, (unsigned long long)cs.misses);
}

int main(int argc, char **argv) {
    const char *model_path = (argc > 1) ? argv[1] : "build/tiny_qwen4.qpix";
    test_quantization_roundtrip();
    test_pixel11_memory_budgets();
    test_e2e_model_and_lru_eviction(model_path);
    printf("\nAll QPixelAI tests PASSED!\n");
    return 0;
}
