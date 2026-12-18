#ifndef QPIXEL_CONFIG_H
#define QPIXEL_CONFIG_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define QPIX_MAGIC "QPIX0001"
#define QPIX_MAGIC_LEN 8
#define QPIX_FORMAT_VERSION 1

/* Quantization data types */
typedef enum {
    QPIX_DTYPE_F32  = 0,  /* 32-bit IEEE 754 float (4.0 B/elem) */
    QPIX_DTYPE_F16  = 1,  /* 16-bit IEEE 754 float (2.0 B/elem) */
    QPIX_DTYPE_Q8_0 = 2,  /* 8-bit symmetric block-32 (8.5 bits/elem) - Tensor G6 TPU native INT8 */
    QPIX_DTYPE_Q4_0 = 3,  /* 4-bit symmetric block-32 (4.5 bits/elem) - Dense/Shared layers */
    QPIX_DTYPE_Q2_K = 4,  /* 2-bit asymmetric block-64 (2.5 bits/elem) - MoE routed experts */
} QPixDType;

/* Deployment profiles targeting Qwen4-35B-A3B and Pixel 11 Pro (16 GB RAM) */
typedef enum {
    QPIX_PROFILE_QWEN4_FULL_35B       = 0, /* Unmodified Qwen4-35B-A3B (desktop/server) */
    QPIX_PROFILE_PIXEL11_16GB_STREAM  = 1, /* Full 256 experts in Q2_K + LRU flash streaming + Engram mmap */
    QPIX_PROFILE_PIXEL11_16GB_PRUNED  = 2, /* Pruned 96 experts in Q4_0, 100% RAM-resident (~8.4 GB) */
    QPIX_PROFILE_PIXEL11_16GB_TURBO   = 3, /* Pruned 64 experts in Q4_0, Top-4 routing (~6.2 GB, max tok/s) */
    QPIX_PROFILE_TINY_TEST            = 4, /* Miniature Qwen4 architecture for fast unit/E2E testing */
} QPixProfile;

/* Engram (Layer-2 N-gram lookup table) handling mode */
typedef enum {
    QPIX_ENGRAM_OFF        = 0, /* Disabled (saves ~20.5B params / ~10-41 GB) */
    QPIX_ENGRAM_MMAP_CACHE = 1, /* Demand-paged via mmap/pread with small RAM hash cache */
    QPIX_ENGRAM_RESIDENT   = 2, /* Fully loaded in RAM (tiny test or high-RAM server) */
} QPixEngramMode;

/* Compute backend selection */
typedef enum {
    QPIX_BACKEND_AUTO    = 0, /* Tensor G6 NPU (LiteRT) on Android if available, else SIMD CPU */
    QPIX_BACKEND_CPU     = 1, /* Multi-threaded AVX2 / ARMv9 NEON CPU */
    QPIX_BACKEND_NPU     = 2, /* Pixel 11 Pro Tensor G6 TPU/NPU via LiteRT C API */
    QPIX_BACKEND_NPU_SIM = 3, /* Hybrid NPU dispatch simulator & profiler (for Linux dev) */
} QPixBackendType;

/* Model architecture configuration (stored in .qpix header) */
typedef struct {
    uint32_t profile_id;
    uint32_t vocab_size;         /* 248320 for Qwen4-35B-A3B */
    uint32_t hidden_dim;         /* 2048 for Qwen4-35B-A3B */
    uint32_t num_layers;         /* 40 for Qwen4-35B-A3B (30 DeltaNet + 10 QSA) */
    uint32_t deltanet_ratio;     /* 3 => 3 DeltaNet layers per 1 QSA layer (3:1 hybrid) */

    /* Qwen Sparse Attention (QSA) parameters */
    uint32_t qsa_q_heads;        /* 16 */
    uint32_t qsa_kv_heads;       /* 2 (GQA 8:1) */
    uint32_t head_dim;           /* 128 (16 * 128 = 2048) */
    uint32_t qsa_local_window;   /* Local dense sliding window (e.g., 512) */
    uint32_t qsa_sparse_topk;    /* Sparse top-M past tokens selected via index keys */

    /* Gated DeltaNet (Linear Attention) parameters */
    uint32_t deltanet_heads;     /* 16 */
    uint32_t deltanet_head_dim;  /* 128 (or 64 for mobile state compression) */

    /* Mixture-of-Experts (MoE) parameters */
    uint32_t num_experts;        /* 256 full; 96 or 64 in Pixel 11 Pro pruned profiles */
    uint32_t top_k_experts;      /* 8 full; 4-6 in mobile turbo profiles */
    uint32_t moe_inter_dim;      /* Per-expert SwiGLU intermediate dim (e.g., 512) */
    uint32_t shared_inter_dim;   /* Shared expert SwiGLU intermediate dim (e.g., 1024) */

    /* Context & RoPE */
    uint32_t max_seq_len;        /* 1048576 native; 32768-65536 mobile default */
    float    rope_theta;         /* 1000000.0f */
    float    rms_norm_eps;       /* 1e-6f */

    /* Modular Engram (Layer-2 N-gram embedding table) */
    uint32_t engram_layer;       /* Layer index (2 in Qwen4-35B-A3B) */
    uint32_t engram_table_size;  /* Number of hashed bigram/trigram buckets */
    uint32_t engram_dim;         /* Embedding width per bucket */
    uint32_t engram_mode;        /* QPixEngramMode */

    /* Quantization types */
    uint32_t dense_dtype;        /* QPixDType for attention, DeltaNet, shared expert */
    uint32_t expert_dtype;       /* QPixDType for routed MoE experts */
    uint32_t kv_dtype;           /* QPixDType for QSA KV cache (Q8_0 or F32) */
} QPixModelConfig;

/* Runtime memory & hardware execution options */
typedef struct {
    QPixBackendType backend;
    int             num_threads;          /* 0 = auto-detect (big+mid cores on Pixel 11 Pro) */
    size_t          ram_budget_mb;        /* Total RAM ceiling (default 9216 MB on 16GB Pixel 11 Pro) */
    size_t          expert_cache_mb;      /* LRU MoE expert cache size in RAM (0 = auto from budget) */
    uint32_t        max_context_override; /* Override max_seq_len to bound KV cache RAM */
    uint32_t        top_k_override;       /* Dynamic sparsity override (e.g. 4 for battery saver) */
    bool            enable_npu_fp16_io;   /* Use FP16/INT8 zero-copy buffers for Tensor G6 TPU */
    bool            enable_flash_prefetch;/* Prefetch predicted next-layer experts from UFS 4.0 */
    const char     *litert_model_dir;     /* Optional path to AOT-compiled .litertlm subgraphs */
} QPixRuntimeConfig;

/* Estimated memory footprint breakdown (in bytes) */
typedef struct {
    uint64_t dense_weights_bytes;
    uint64_t shared_experts_bytes;
    uint64_t all_routed_experts_bytes;
    uint64_t resident_expert_cache_bytes;
    uint64_t deltanet_state_bytes;
    uint64_t qsa_kv_cache_bytes;
    uint64_t engram_ram_bytes;
    uint64_t activations_scratch_bytes;
    uint64_t total_ram_bytes;
    uint64_t total_disk_bytes;
    bool     fits_pixel11_16gb;
} QPixMemoryEstimate;

/* Preset builders & memory estimator */
QPixModelConfig qpix_config_preset(QPixProfile profile);
QPixRuntimeConfig qpix_runtime_default(void);
QPixMemoryEstimate qpix_estimate_memory(const QPixModelConfig *mcfg, const QPixRuntimeConfig *rcfg);
void qpix_print_memory_report(const QPixModelConfig *mcfg, const QPixRuntimeConfig *rcfg);

static inline bool qpix_is_qsa_layer(const QPixModelConfig *cfg, uint32_t layer_idx) {
    uint32_t period = cfg->deltanet_ratio + 1;
    return (layer_idx % period) == cfg->deltanet_ratio;
}

#ifdef __cplusplus
}
#endif

#endif /* QPIXEL_CONFIG_H */
