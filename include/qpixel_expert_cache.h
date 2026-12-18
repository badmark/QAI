#ifndef QPIXEL_EXPERT_CACHE_H
#define QPIXEL_EXPERT_CACHE_H

#include "qpixel_tensor.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Loaded expert weight views returned by the LRU cache */
typedef struct {
    QPixMatrixView gate;
    QPixMatrixView up;
    QPixMatrixView down;
    uint32_t       layer_idx;
    uint32_t       expert_idx;
    bool           from_cache_hit;
} QPixExpertWeights;

typedef struct {
    uint64_t hits;
    uint64_t misses;
    uint64_t evictions;
    uint64_t bytes_read_from_flash;
    size_t   current_ram_bytes;
    size_t   max_ram_bytes;
    size_t   resident_count;
} QPixExpertCacheStats;

typedef struct QPixExpertCache QPixExpertCache;

/* Create an LRU demand-paged expert cache backed by a .qpix file descriptor */
QPixExpertCache *qpix_expert_cache_create(
    int                          fd,
    const QPixModelConfig       *cfg,
    const QPixExpertIndexEntry  *index_entries,
    uint64_t                     num_entries,
    size_t                       max_ram_bytes);

/* Acquire a pointer to an expert's weights (loads from flash via pread on miss) */
bool qpix_expert_cache_acquire(
    QPixExpertCache   *cache,
    uint32_t           layer_idx,
    uint32_t           expert_idx,
    QPixExpertWeights *out_weights);

/* Hint the OS kernel (posix_fadvise / MADV_WILLNEED) to prefetch an expert */
void qpix_expert_cache_prefetch(
    QPixExpertCache *cache,
    uint32_t         layer_idx,
    uint32_t         expert_idx);

QPixExpertCacheStats qpix_expert_cache_stats(const QPixExpertCache *cache);
void qpix_expert_cache_destroy(QPixExpertCache *cache);

#ifdef __cplusplus
}
#endif

#endif /* QPIXEL_EXPERT_CACHE_H */
