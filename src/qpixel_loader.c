#define _POSIX_C_SOURCE 200809L
#include "qpixel_model.h"
#include "qpixel_quant.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static size_t align16(size_t off) {
    return (off + 15ULL) & ~15ULL;
}

static const uint8_t *take_bytes(const uint8_t *base, size_t *cursor, size_t limit, size_t nbytes) {
    *cursor = align16(*cursor);
    if (*cursor + nbytes > limit) {
        return NULL;
    }
    const uint8_t *ptr = base + *cursor;
    *cursor += nbytes;
    return ptr;
}

static bool take_matrix(
    const uint8_t  *base,
    size_t         *cursor,
    size_t          limit,
    uint32_t        rows,
    uint32_t        cols,
    QPixDType       dtype,
    QPixMatrixView *out) {
    size_t rb = qpix_dtype_row_bytes(dtype, cols);
    size_t total = (size_t)rows * rb;
    const uint8_t *p = take_bytes(base, cursor, limit, total);
    if (!p) return false;
    *out = qpix_matrix_view(p, rows, cols, dtype, rb);
    return true;
}

static bool take_f32_vec(const uint8_t *base, size_t *cursor, size_t limit, uint32_t n, const float **out) {
    const uint8_t *p = take_bytes(base, cursor, limit, (size_t)n * sizeof(float));
    if (!p) return false;
    *out = (const float *)p;
    return true;
}

static bool allocate_scratch_and_states(QPixModel *m) {
    const QPixModelConfig *c = &m->config;
    uint32_t max_seq = (m->runtime.max_context_override > 0 && m->runtime.max_context_override < c->max_seq_len)
                           ? m->runtime.max_context_override
                           : c->max_seq_len;
    m->max_seq_len = max_seq;

    uint32_t dn_dim = c->deltanet_heads * c->deltanet_head_dim;
    uint32_t qsa_q_dim = c->qsa_q_heads * c->head_dim;
    uint32_t max_attn_dim = (dn_dim > qsa_q_dim) ? dn_dim : qsa_q_dim;
    if (max_attn_dim < c->hidden_dim) max_attn_dim = c->hidden_dim;

    /* Scratch allocations */
    QPixScratch *s = &m->scratch;
    s->x              = (float *)calloc(c->hidden_dim, sizeof(float));
    s->xb             = (float *)calloc(c->hidden_dim, sizeof(float));
    s->xb2            = (float *)calloc(max_attn_dim, sizeof(float));
    s->q              = (float *)calloc(max_attn_dim, sizeof(float));
    s->k              = (float *)calloc(max_attn_dim, sizeof(float));
    s->v              = (float *)calloc(max_attn_dim, sizeof(float));
    s->alpha          = (float *)calloc(c->deltanet_heads, sizeof(float));
    s->beta           = (float *)calloc(c->deltanet_heads, sizeof(float));
    s->g              = (float *)calloc(max_attn_dim, sizeof(float));
    s->attn_out       = (float *)calloc(max_attn_dim, sizeof(float));
    s->att_scores     = (float *)calloc(max_seq, sizeof(float));
    s->sparse_indices = (uint32_t *)calloc(max_seq, sizeof(uint32_t));
    s->router_logits  = (float *)calloc(c->num_experts, sizeof(float));
    s->moe_out        = (float *)calloc(c->hidden_dim, sizeof(float));
    s->ffn_gate       = (float *)calloc(c->moe_inter_dim, sizeof(float));
    s->ffn_up         = (float *)calloc(c->moe_inter_dim, sizeof(float));
    s->shared_gate    = (float *)calloc(c->shared_inter_dim, sizeof(float));
    s->shared_up      = (float *)calloc(c->shared_inter_dim, sizeof(float));
    s->engram_buf     = (float *)calloc(c->engram_dim > 0 ? c->engram_dim : 1, sizeof(float));
    s->logits         = (float *)calloc(c->vocab_size, sizeof(float));

    if (!s->x || !s->xb || !s->xb2 || !s->q || !s->k || !s->v ||
        !s->alpha || !s->beta || !s->g || !s->attn_out || !s->att_scores ||
        !s->sparse_indices || !s->router_logits || !s->moe_out ||
        !s->ffn_gate || !s->ffn_up || !s->shared_gate || !s->shared_up ||
        !s->engram_buf || !s->logits) {
        return false;
    }

    /* Map layers to DeltaNet vs QSA state arrays */
    m->layer_state_map = (uint32_t *)calloc(c->num_layers, sizeof(uint32_t));
    if (!m->layer_state_map) return false;

    m->num_deltanet_layers = 0;
    m->num_qsa_layers = 0;
    for (uint32_t l = 0; l < c->num_layers; ++l) {
        if (qpix_is_qsa_layer(c, l)) {
            m->layer_state_map[l] = m->num_qsa_layers++;
        } else {
            m->layer_state_map[l] = m->num_deltanet_layers++;
        }
    }

    if (m->num_deltanet_layers > 0) {
        m->deltanet_states = (QPixDeltaNetState *)calloc(m->num_deltanet_layers, sizeof(QPixDeltaNetState));
        if (!m->deltanet_states) return false;
        size_t state_elems = (size_t)c->deltanet_heads * c->deltanet_head_dim * c->deltanet_head_dim;
        for (uint32_t i = 0; i < m->num_deltanet_layers; ++i) {
            m->deltanet_states[i].state = (float *)calloc(state_elems, sizeof(float));
            if (!m->deltanet_states[i].state) return false;
        }
    }

    if (m->num_qsa_layers > 0) {
        m->qsa_states = (QPixQSAState *)calloc(m->num_qsa_layers, sizeof(QPixQSAState));
        if (!m->qsa_states) return false;
        size_t kv_rb = qpix_dtype_row_bytes((QPixDType)c->kv_dtype, c->head_dim);
        size_t kv_bytes = (size_t)max_seq * c->qsa_kv_heads * kv_rb;
        size_t idx_elems = (size_t)max_seq * c->qsa_kv_heads;
        for (uint32_t i = 0; i < m->num_qsa_layers; ++i) {
            m->qsa_states[i].kv_row_bytes = kv_rb;
            m->qsa_states[i].k_cache = (uint8_t *)calloc(kv_bytes, 1);
            m->qsa_states[i].v_cache = (uint8_t *)calloc(kv_bytes, 1);
            m->qsa_states[i].k_index = (float *)calloc(idx_elems, sizeof(float));
            if (!m->qsa_states[i].k_cache || !m->qsa_states[i].v_cache || !m->qsa_states[i].k_index) {
                return false;
            }
        }
    }

    return true;
}

QPixModel *qpix_model_load(const char *qpix_path, const QPixRuntimeConfig *rcfg) {
    if (!qpix_path) return NULL;

    int fd = open(qpix_path, O_RDONLY);
    if (fd < 0) {
        fprintf(stderr, "[QPixelAI] Failed to open model '%s': %s\n", qpix_path, strerror(errno));
        return NULL;
    }

    struct stat st;
    if (fstat(fd, &st) != 0 || (size_t)st.st_size < sizeof(QPixFileHeader)) {
        fprintf(stderr, "[QPixelAI] Invalid .qpix file size for '%s'\n", qpix_path);
        close(fd);
        return NULL;
    }

    QPixModel *m = (QPixModel *)calloc(1, sizeof(QPixModel));
    if (!m) {
        close(fd);
        return NULL;
    }
    m->fd = fd;
    m->runtime = rcfg ? *rcfg : qpix_runtime_default();

    if (pread(fd, &m->header, sizeof(QPixFileHeader), 0) != (ssize_t)sizeof(QPixFileHeader)) {
        fprintf(stderr, "[QPixelAI] Failed to read .qpix header\n");
        qpix_model_free(m);
        return NULL;
    }

    if (memcmp(m->header.magic, QPIX_MAGIC, QPIX_MAGIC_LEN) != 0 ||
        m->header.format_version != QPIX_FORMAT_VERSION) {
        fprintf(stderr, "[QPixelAI] Invalid .qpix magic or unsupported version\n");
        qpix_model_free(m);
        return NULL;
    }

    m->config = m->header.config;
    const QPixModelConfig *c = &m->config;

    /*
     * Memory-map the file up to expert_weights_offset (dense weights + tokenizer + expert index + optional engram).
     * Routed expert weights are demand-paged via pread() through QPixExpertCache to strictly enforce the 16GB RAM budget!
     */
    size_t map_len = (size_t)st.st_size;
    void *mapped = mmap(NULL, map_len, PROT_READ, MAP_PRIVATE, fd, 0);
    if (mapped == MAP_FAILED) {
        fprintf(stderr, "[QPixelAI] mmap failed: %s\n", strerror(errno));
        qpix_model_free(m);
        return NULL;
    }
    m->mmap_base = mapped;
    m->mmap_size = map_len;
    m->owns_mmap = true;

    /* Advise kernel that dense weights will be accessed sequentially/hot */
    if (m->header.dense_weights_bytes > 0) {
        (void)posix_madvise((uint8_t *)mapped + m->header.dense_weights_offset,
                            (size_t)m->header.dense_weights_bytes, POSIX_MADV_WILLNEED);
    }

    /* Parse dense weight views */
    const uint8_t *dense_base = (const uint8_t *)mapped + m->header.dense_weights_offset;
    size_t dense_limit = (size_t)m->header.dense_weights_bytes;
    size_t cur = 0;
    QPixDType d_dt = (QPixDType)c->dense_dtype;

    if (!take_matrix(dense_base, &cur, dense_limit, c->vocab_size, c->hidden_dim, d_dt, &m->tok_embeddings)) {
        fprintf(stderr, "[QPixelAI] Truncated tok_embeddings\n");
        qpix_model_free(m);
        return NULL;
    }

    m->layers = (QPixLayerWeights *)calloc(c->num_layers, sizeof(QPixLayerWeights));
    if (!m->layers) {
        qpix_model_free(m);
        return NULL;
    }

    uint32_t dn_dim = c->deltanet_heads * c->deltanet_head_dim;
    uint32_t qsa_q_dim = c->qsa_q_heads * c->head_dim;
    uint32_t qsa_kv_dim = c->qsa_kv_heads * c->head_dim;

    for (uint32_t l = 0; l < c->num_layers; ++l) {
        QPixLayerWeights *lw = &m->layers[l];
        lw->is_qsa = qpix_is_qsa_layer(c, l);
        bool ok = true;

        if (lw->is_qsa) {
            ok &= take_f32_vec(dense_base, &cur, dense_limit, c->hidden_dim, &lw->attn.qsa.attn_norm);
            ok &= take_matrix(dense_base, &cur, dense_limit, qsa_q_dim, c->hidden_dim, d_dt, &lw->attn.qsa.wq);
            ok &= take_matrix(dense_base, &cur, dense_limit, qsa_kv_dim, c->hidden_dim, d_dt, &lw->attn.qsa.wk);
            ok &= take_matrix(dense_base, &cur, dense_limit, qsa_kv_dim, c->hidden_dim, d_dt, &lw->attn.qsa.wv);
            ok &= take_matrix(dense_base, &cur, dense_limit, c->hidden_dim, qsa_q_dim, d_dt, &lw->attn.qsa.wo);
        } else {
            ok &= take_f32_vec(dense_base, &cur, dense_limit, c->hidden_dim, &lw->attn.deltanet.attn_norm);
            ok &= take_matrix(dense_base, &cur, dense_limit, dn_dim, c->hidden_dim, d_dt, &lw->attn.deltanet.wq);
            ok &= take_matrix(dense_base, &cur, dense_limit, dn_dim, c->hidden_dim, d_dt, &lw->attn.deltanet.wk);
            ok &= take_matrix(dense_base, &cur, dense_limit, dn_dim, c->hidden_dim, d_dt, &lw->attn.deltanet.wv);
            ok &= take_matrix(dense_base, &cur, dense_limit, c->deltanet_heads, c->hidden_dim, d_dt, &lw->attn.deltanet.w_alpha);
            ok &= take_matrix(dense_base, &cur, dense_limit, c->deltanet_heads, c->hidden_dim, d_dt, &lw->attn.deltanet.w_beta);
            ok &= take_matrix(dense_base, &cur, dense_limit, dn_dim, c->hidden_dim, d_dt, &lw->attn.deltanet.w_gate);
            ok &= take_matrix(dense_base, &cur, dense_limit, c->hidden_dim, dn_dim, d_dt, &lw->attn.deltanet.wo);
            ok &= take_f32_vec(dense_base, &cur, dense_limit, c->deltanet_head_dim, &lw->attn.deltanet.out_norm);
        }

        ok &= take_f32_vec(dense_base, &cur, dense_limit, c->hidden_dim, &lw->moe.ffn_norm);
        ok &= take_matrix(dense_base, &cur, dense_limit, c->num_experts, c->hidden_dim, d_dt, &lw->moe.w_router);
        ok &= take_matrix(dense_base, &cur, dense_limit, c->shared_inter_dim, c->hidden_dim, d_dt, &lw->moe.shared_gate);
        ok &= take_matrix(dense_base, &cur, dense_limit, c->shared_inter_dim, c->hidden_dim, d_dt, &lw->moe.shared_up);
        ok &= take_matrix(dense_base, &cur, dense_limit, c->hidden_dim, c->shared_inter_dim, d_dt, &lw->moe.shared_down);
        ok &= take_matrix(dense_base, &cur, dense_limit, 1, c->hidden_dim, d_dt, &lw->moe.shared_coeff);

        if (!ok) {
            fprintf(stderr, "[QPixelAI] Truncated dense weights at layer %u\n", l);
            qpix_model_free(m);
            return NULL;
        }
    }

    if (!take_f32_vec(dense_base, &cur, dense_limit, c->hidden_dim, &m->final_norm) ||
        !take_matrix(dense_base, &cur, dense_limit, c->vocab_size, c->hidden_dim, d_dt, &m->lm_head)) {
        fprintf(stderr, "[QPixelAI] Truncated final_norm or lm_head\n");
        qpix_model_free(m);
        return NULL;
    }

    /* Optional Layer-2 Engram N-gram table */
    if (c->engram_mode != QPIX_ENGRAM_OFF && m->header.engram_bytes > 0 && c->engram_table_size > 0) {
        const uint8_t *ebase = (const uint8_t *)mapped + m->header.engram_offset;
        size_t elim = (size_t)m->header.engram_bytes;
        size_t ecur = 0;
        bool ok = true;
        ok &= take_matrix(ebase, &ecur, elim, c->engram_table_size, c->engram_dim, (QPixDType)c->expert_dtype, &m->engram.table);
        ok &= take_matrix(ebase, &ecur, elim, c->hidden_dim, c->engram_dim, d_dt, &m->engram.proj_up);
        ok &= take_f32_vec(ebase, &ecur, elim, c->hidden_dim, &m->engram.gate_weight);
        m->engram.enabled = ok;
    }

    /* Create LRU demand-paged MoE Expert Cache sized for the Pixel 11 Pro 16 GB RAM budget */
    QPixMemoryEstimate est = qpix_estimate_memory(c, &m->runtime);
    const QPixExpertIndexEntry *entries =
        (const QPixExpertIndexEntry *)((const uint8_t *)mapped + m->header.expert_index_offset);
    m->expert_cache = qpix_expert_cache_create(
        fd, c, entries, m->header.expert_index_entries, (size_t)est.resident_expert_cache_bytes);
    if (!m->expert_cache) {
        fprintf(stderr, "[QPixelAI] Failed to initialize MoE expert cache\n");
        qpix_model_free(m);
        return NULL;
    }

    /* Create compute backend (Tensor G6 NPU via LiteRT on Android or SIMD CPU) */
    m->backend = qpix_backend_create(&m->runtime);
    if (!m->backend) {
        fprintf(stderr, "[QPixelAI] Failed to initialize compute backend\n");
        qpix_model_free(m);
        return NULL;
    }

    if (!allocate_scratch_and_states(m)) {
        fprintf(stderr, "[QPixelAI] Failed to allocate scratch buffers / KV states\n");
        qpix_model_free(m);
        return NULL;
    }

    return m;
}

void qpix_model_reset_state(QPixModel *m) {
    if (!m) return;
    const QPixModelConfig *c = &m->config;
    size_t dn_elems = (size_t)c->deltanet_heads * c->deltanet_head_dim * c->deltanet_head_dim;
    for (uint32_t i = 0; i < m->num_deltanet_layers; ++i) {
        memset(m->deltanet_states[i].state, 0, dn_elems * sizeof(float));
    }
    for (uint32_t i = 0; i < m->num_qsa_layers; ++i) {
        size_t kv_bytes = (size_t)m->max_seq_len * c->qsa_kv_heads * m->qsa_states[i].kv_row_bytes;
        memset(m->qsa_states[i].k_cache, 0, kv_bytes);
        memset(m->qsa_states[i].v_cache, 0, kv_bytes);
        memset(m->qsa_states[i].k_index, 0, (size_t)m->max_seq_len * c->qsa_kv_heads * sizeof(float));
    }
    m->prev_token_1 = 0;
    m->prev_token_2 = 0;
}

void qpix_model_free(QPixModel *m) {
    if (!m) return;

    if (m->expert_cache) qpix_expert_cache_destroy(m->expert_cache);
    if (m->backend) qpix_backend_destroy(m->backend);

    if (m->deltanet_states) {
        for (uint32_t i = 0; i < m->num_deltanet_layers; ++i) free(m->deltanet_states[i].state);
        free(m->deltanet_states);
    }
    if (m->qsa_states) {
        for (uint32_t i = 0; i < m->num_qsa_layers; ++i) {
            free(m->qsa_states[i].k_cache);
            free(m->qsa_states[i].v_cache);
            free(m->qsa_states[i].k_index);
        }
        free(m->qsa_states);
    }
    free(m->layer_state_map);
    free(m->layers);

    free(m->scratch.x);
    free(m->scratch.xb);
    free(m->scratch.xb2);
    free(m->scratch.q);
    free(m->scratch.k);
    free(m->scratch.v);
    free(m->scratch.alpha);
    free(m->scratch.beta);
    free(m->scratch.g);
    free(m->scratch.attn_out);
    free(m->scratch.att_scores);
    free(m->scratch.sparse_indices);
    free(m->scratch.router_logits);
    free(m->scratch.moe_out);
    free(m->scratch.ffn_gate);
    free(m->scratch.ffn_up);
    free(m->scratch.shared_gate);
    free(m->scratch.shared_up);
    free(m->scratch.engram_buf);
    free(m->scratch.logits);

    if (m->owns_mmap && m->mmap_base) {
        munmap(m->mmap_base, m->mmap_size);
    }
    if (m->fd >= 0) {
        close(m->fd);
    }
    free(m);
}
