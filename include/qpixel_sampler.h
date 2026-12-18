#ifndef QPIXEL_SAMPLER_H
#define QPIXEL_SAMPLER_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    float    temperature;
    float    top_p;
    uint32_t top_k;
    float    repetition_penalty;
    uint64_t rng_state;
} QPixSamplerConfig;

QPixSamplerConfig qpix_sampler_default(void);

uint32_t qpix_sample_token(
    const float       *logits,
    uint32_t           vocab_size,
    QPixSamplerConfig *cfg,
    const uint32_t    *recent_tokens,
    size_t             num_recent);

#ifdef __cplusplus
}
#endif

#endif /* QPIXEL_SAMPLER_H */
