#ifndef QPIXEL_TENSOR_H
#define QPIXEL_TENSOR_H

#include "qpixel_config.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Binary .qpix file header (fixed layout on disk) */
typedef struct {
    char            magic[QPIX_MAGIC_LEN]; /* "QPIX0001" */
    uint32_t        format_version;
    uint32_t        flags;
    QPixModelConfig config;

    /* File section offsets (bytes from start of file) */
    uint64_t        tokenizer_offset;
    uint64_t        tokenizer_bytes;
    uint64_t        dense_weights_offset;
    uint64_t        dense_weights_bytes;
    uint64_t        expert_index_offset;
    uint64_t        expert_index_entries;
    uint64_t        expert_weights_offset;
    uint64_t        expert_weights_bytes;
    uint64_t        engram_offset;
    uint64_t        engram_bytes;
    uint64_t        reserved[4];
} QPixFileHeader;

/* Per-expert index entry for O(1) demand-paged flash streaming */
typedef struct {
    uint32_t layer_idx;
    uint32_t expert_idx;
    uint64_t file_offset;    /* Absolute byte offset in .qpix file */
    uint32_t total_bytes;    /* Total bytes for gate + up + down projections */
    uint32_t gate_bytes;     /* Bytes for W_gate [moe_inter_dim x hidden_dim] */
    uint32_t up_bytes;       /* Bytes for W_up   [moe_inter_dim x hidden_dim] */
    uint32_t down_bytes;     /* Bytes for W_down [hidden_dim x moe_inter_dim] */
    uint32_t dtype;          /* QPixDType */
    uint32_t reserved;
} QPixExpertIndexEntry;

/* Non-owning tensor view pointing into mmap'd or allocated memory */
typedef struct {
    const void *data;
    uint32_t    rows;
    uint32_t    cols;
    QPixDType   dtype;
    size_t      row_bytes;
} QPixMatrixView;

static inline QPixMatrixView qpix_matrix_view(const void *data, uint32_t rows, uint32_t cols, QPixDType dtype, size_t row_bytes) {
    QPixMatrixView v;
    v.data = data;
    v.rows = rows;
    v.cols = cols;
    v.dtype = dtype;
    v.row_bytes = row_bytes;
    return v;
}

#ifdef __cplusplus
}
#endif

#endif /* QPIXEL_TENSOR_H */
