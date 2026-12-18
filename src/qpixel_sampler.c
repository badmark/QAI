#include "qpixel_sampler.h"

#include <math.h>
#include <stdlib.h>

typedef struct {
    uint32_t id;
    float    prob;
} ProbIndex;

static int cmp_prob_desc(const void *a, const void *b) {
    float pa = ((const ProbIndex *)a)->prob;
    float pb = ((const ProbIndex *)b)->prob;
    if (pa > pb) return -1;
    if (pa < pb) return 1;
    return 0;
}

static float rng_f32(uint64_t *state) {
    /* xorshift64* */
    uint64_t x = *state;
    if (x == 0) x = 0x9E3779B97F4A7C15ULL;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    return (float)((x * 0x2545F4914F6CDD1DULL) >> 40) / 16777216.0f;
}

QPixSamplerConfig qpix_sampler_default(void) {
    QPixSamplerConfig cfg;
    cfg.temperature        = 0.7f;
    cfg.top_p              = 0.9f;
    cfg.top_k              = 40;
    cfg.repetition_penalty = 1.05f;
    cfg.rng_state          = 42ULL;
    return cfg;
}

uint32_t qpix_sample_token(
    const float       *logits,
    uint32_t           vocab_size,
    QPixSamplerConfig *cfg,
    const uint32_t    *recent_tokens,
    size_t             num_recent) {
    if (!logits || vocab_size == 0) return 0;

    /* Greedy argmax when temperature <= 0 */
    if (!cfg || cfg->temperature <= 1e-5f) {
        uint32_t best = 0;
        float max_v = logits[0];
        for (uint32_t i = 1; i < vocab_size; ++i) {
            if (logits[i] > max_v) {
                max_v = logits[i];
                best = i;
            }
        }
        return best;
    }

    ProbIndex *cand = (ProbIndex *)malloc(vocab_size * sizeof(ProbIndex));
    if (!cand) return 0;

    float inv_temp = 1.0f / cfg->temperature;
    float max_logit = -1e30f;

    for (uint32_t i = 0; i < vocab_size; ++i) {
        float v = logits[i];
        if (recent_tokens && num_recent > 0 && cfg->repetition_penalty > 1.0f) {
            for (size_t r = 0; r < num_recent; ++r) {
                if (recent_tokens[r] == i) {
                    v = (v > 0.0f) ? (v / cfg->repetition_penalty) : (v * cfg->repetition_penalty);
                    break;
                }
            }
        }
        v *= inv_temp;
        if (v > max_logit) max_logit = v;
        cand[i].id = i;
        cand[i].prob = v;
    }

    float sum = 0.0f;
    for (uint32_t i = 0; i < vocab_size; ++i) {
        cand[i].prob = expf(cand[i].prob - max_logit);
        sum += cand[i].prob;
    }
    float inv_sum = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    for (uint32_t i = 0; i < vocab_size; ++i) cand[i].prob *= inv_sum;

    qsort(cand, vocab_size, sizeof(ProbIndex), cmp_prob_desc);

    uint32_t limit = (cfg->top_k > 0 && cfg->top_k < vocab_size) ? cfg->top_k : vocab_size;
    float cum = 0.0f;
    uint32_t cutoff = limit;
    if (cfg->top_p > 0.0f && cfg->top_p < 1.0f) {
        for (uint32_t i = 0; i < limit; ++i) {
            cum += cand[i].prob;
            if (cum >= cfg->top_p) {
                cutoff = i + 1;
                break;
            }
        }
    } else {
        for (uint32_t i = 0; i < limit; ++i) cum += cand[i].prob;
    }

    float r = rng_f32(&cfg->rng_state) * cum;
    float cdf = 0.0f;
    uint32_t chosen = cand[0].id;
    for (uint32_t i = 0; i < cutoff; ++i) {
        cdf += cand[i].prob;
        if (r <= cdf) {
            chosen = cand[i].id;
            break;
        }
    }

    free(cand);
    return chosen;
}
