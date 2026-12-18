#define _POSIX_C_SOURCE 200809L
#include "qpixel_expert_cache.h"
#include "qpixel_quant.h"

#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef struct CacheNode {
    uint32_t          key;          /* layer_idx * num_experts + expert_idx */
    uint8_t          *data;         /* Heap buffer holding gate + up + down */
    size_t            size_bytes;
    struct CacheNode *prev;
    struct CacheNode *next;
} CacheNode;

struct QPixExpertCache {
    int                   fd;
    QPixModelConfig       cfg;
    uint32_t              total_slots; /* num_layers * num_experts */
    QPixExpertIndexEntry *index;       /* Direct lookup by key */
    CacheNode           **slot_map;    /* Direct pointer to resident CacheNode or NULL */
    CacheNode            *lru_head;    /* Most recently used */
    CacheNode            *lru_tail;    /* Least recently used */
    QPixExpertCacheStats  stats;
};

static inline uint32_t make_key(const QPixExpertCache *c, uint32_t layer_idx, uint32_t expert_idx) {
    return layer_idx * c->cfg.num_experts + expert_idx;
}

static void lru_unlink(QPixExpertCache *c, CacheNode *node) {
    if (node->prev) node->prev->next = node->next;
    else c->lru_head = node->next;

    if (node->next) node->next->prev = node->prev;
    else c->lru_tail = node->prev;

    node->prev = NULL;
    node->next = NULL;
}

static void lru_push_front(QPixExpertCache *c, CacheNode *node) {
    node->prev = NULL;
    node->next = c->lru_head;
    if (c->lru_head) c->lru_head->prev = node;
    else c->lru_tail = node;
    c->lru_head = node;
}

static void fill_expert_views(
    const QPixExpertCache      *c,
    const QPixExpertIndexEntry *ent,
    const uint8_t              *buf,
    bool                        hit,
    QPixExpertWeights          *out) {
    QPixDType dt = (QPixDType)ent->dtype;
    size_t rb_hidden = qpix_dtype_row_bytes(dt, c->cfg.hidden_dim);
    size_t rb_inter  = qpix_dtype_row_bytes(dt, c->cfg.moe_inter_dim);

    const uint8_t *p_gate = buf;
    const uint8_t *p_up   = p_gate + ent->gate_bytes;
    const uint8_t *p_down = p_up + ent->up_bytes;

    out->gate = qpix_matrix_view(p_gate, c->cfg.moe_inter_dim, c->cfg.hidden_dim, dt, rb_hidden);
    out->up   = qpix_matrix_view(p_up,   c->cfg.moe_inter_dim, c->cfg.hidden_dim, dt, rb_hidden);
    out->down = qpix_matrix_view(p_down, c->cfg.hidden_dim, c->cfg.moe_inter_dim, dt, rb_inter);
    out->layer_idx = ent->layer_idx;
    out->expert_idx = ent->expert_idx;
    out->from_cache_hit = hit;
}

QPixExpertCache *qpix_expert_cache_create(
    int                         fd,
    const QPixModelConfig      *cfg,
    const QPixExpertIndexEntry *index_entries,
    uint64_t                    num_entries,
    size_t                      max_ram_bytes) {
    if (!cfg || !index_entries) return NULL;

    QPixExpertCache *c = (QPixExpertCache *)calloc(1, sizeof(QPixExpertCache));
    if (!c) return NULL;

    c->fd = fd;
    c->cfg = *cfg;
    c->total_slots = cfg->num_layers * cfg->num_experts;
    c->stats.max_ram_bytes = max_ram_bytes;

    c->index = (QPixExpertIndexEntry *)calloc(c->total_slots, sizeof(QPixExpertIndexEntry));
    c->slot_map = (CacheNode **)calloc(c->total_slots, sizeof(CacheNode *));
    if (!c->index || !c->slot_map) {
        qpix_expert_cache_destroy(c);
        return NULL;
    }

    for (uint64_t i = 0; i < num_entries; ++i) {
        uint32_t l = index_entries[i].layer_idx;
        uint32_t e = index_entries[i].expert_idx;
        if (l < cfg->num_layers && e < cfg->num_experts) {
            c->index[l * cfg->num_experts + e] = index_entries[i];
        }
    }

    return c;
}

bool qpix_expert_cache_acquire(
    QPixExpertCache   *c,
    uint32_t           layer_idx,
    uint32_t           expert_idx,
    QPixExpertWeights *out_weights) {
    if (!c || !out_weights || layer_idx >= c->cfg.num_layers || expert_idx >= c->cfg.num_experts) {
        return false;
    }

    uint32_t key = make_key(c, layer_idx, expert_idx);
    const QPixExpertIndexEntry *ent = &c->index[key];
    if (ent->total_bytes == 0) return false;

    /* Fast path: RAM cache hit */
    CacheNode *node = c->slot_map[key];
    if (node) {
        c->stats.hits++;
        if (node != c->lru_head) {
            lru_unlink(c, node);
            lru_push_front(c, node);
        }
        fill_expert_views(c, ent, node->data, true, out_weights);
        return true;
    }

    /* Cache miss: evict LRU experts until we fit within max_ram_bytes */
    c->stats.misses++;
    CacheNode *reuse_node = NULL;

    while (c->lru_tail && (c->stats.current_ram_bytes + ent->total_bytes > c->stats.max_ram_bytes)) {
        CacheNode *victim = c->lru_tail;
        lru_unlink(c, victim);
        c->slot_map[victim->key] = NULL;
        c->stats.current_ram_bytes -= victim->size_bytes;
        c->stats.resident_count--;
        c->stats.evictions++;

        /* Reuse victim's buffer if exact same byte size (avoids malloc/free churn!) */
        if (!reuse_node && victim->size_bytes == ent->total_bytes) {
            reuse_node = victim;
        } else {
            free(victim->data);
            free(victim);
        }
    }

    if (reuse_node) {
        node = reuse_node;
    } else {
        node = (CacheNode *)calloc(1, sizeof(CacheNode));
        if (!node) return false;
        /* 16-byte aligned buffer for SIMD weight access */
        if (posix_memalign((void **)&node->data, 16, ent->total_bytes) != 0) {
            free(node);
            return false;
        }
        node->size_bytes = ent->total_bytes;
    }

    /* Demand-page expert from UFS 4.0 flash / disk via pread */
    size_t remaining = ent->total_bytes;
    size_t off = 0;
    while (remaining > 0) {
        ssize_t n = pread(c->fd, node->data + off, remaining, (off_t)(ent->file_offset + off));
        if (n <= 0) {
            free(node->data);
            free(node);
            return false;
        }
        off += (size_t)n;
        remaining -= (size_t)n;
    }

    node->key = key;
    c->slot_map[key] = node;
    lru_push_front(c, node);

    c->stats.bytes_read_from_flash += ent->total_bytes;
    c->stats.current_ram_bytes += node->size_bytes;
    c->stats.resident_count++;

    fill_expert_views(c, ent, node->data, false, out_weights);
    return true;
}

void qpix_expert_cache_prefetch(QPixExpertCache *c, uint32_t layer_idx, uint32_t expert_idx) {
    if (!c || layer_idx >= c->cfg.num_layers || expert_idx >= c->cfg.num_experts) return;
    uint32_t key = make_key(c, layer_idx, expert_idx);
    if (c->slot_map[key]) return; /* Already resident in RAM */

#if defined(__linux__) && defined(POSIX_FADV_WILLNEED)
    const QPixExpertIndexEntry *ent = &c->index[key];
    if (ent->total_bytes > 0) {
        (void)posix_fadvise(c->fd, (off_t)ent->file_offset, (off_t)ent->total_bytes, POSIX_FADV_WILLNEED);
    }
#endif
}

QPixExpertCacheStats qpix_expert_cache_stats(const QPixExpertCache *c) {
    QPixExpertCacheStats zero;
    memset(&zero, 0, sizeof(zero));
    return c ? c->stats : zero;
}

void qpix_expert_cache_destroy(QPixExpertCache *c) {
    if (!c) return;
    CacheNode *cur = c->lru_head;
    while (cur) {
        CacheNode *next = cur->next;
        free(cur->data);
        free(cur);
        cur = next;
    }
    free(c->slot_map);
    free(c->index);
    free(c);
}
