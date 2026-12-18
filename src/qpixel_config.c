#include "qpixel_config.h"
#include "qpixel_quant.h"
#include <stdio.h>
#include <string.h>

QPixModelConfig qpix_config_preset(QPixProfile profile) {
    QPixModelConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.profile_id = (uint32_t)profile;

    switch (profile) {
    case QPIX_PROFILE_QWEN4_FULL_35B:
        /* Exact Qwen4-35B-A3B decoder backbone specification */
        cfg.vocab_size        = 248320;
        cfg.hidden_dim        = 2048;
        cfg.num_layers        = 40;   /* 30 Gated DeltaNet + 10 QSA (3:1 hybrid) */
        cfg.deltanet_ratio    = 3;
        cfg.qsa_q_heads       = 16;
        cfg.qsa_kv_heads      = 2;
        cfg.head_dim          = 128;
        cfg.qsa_local_window  = 1024;
        cfg.qsa_sparse_topk   = 2048;
        cfg.deltanet_heads    = 16;
        cfg.deltanet_head_dim = 128;
        cfg.num_experts       = 256;
        cfg.top_k_experts     = 8;
        cfg.moe_inter_dim     = 512;
        cfg.shared_inter_dim  = 1024;
        cfg.max_seq_len       = 1048576;
        cfg.rope_theta        = 1000000.0f;
        cfg.rms_norm_eps      = 1e-6f;
        cfg.engram_layer      = 2;
        cfg.engram_table_size = 10000000; /* ~20.5B params at dim=2048 */
        cfg.engram_dim        = 2048;
        cfg.engram_mode       = QPIX_ENGRAM_RESIDENT;
        cfg.dense_dtype       = QPIX_DTYPE_Q8_0;
        cfg.expert_dtype      = QPIX_DTYPE_Q4_0;
        cfg.kv_dtype          = QPIX_DTYPE_Q8_0;
        break;

    case QPIX_PROFILE_PIXEL11_16GB_STREAM:
        /*
         * Pixel 11 Pro (16 GB RAM, ~9.2 GB usable app RAM):
         * Keeps ALL 256 Qwen4-35B-A3B experts in Q2_K (~10.0 GB on UFS 4.0 flash),
         * pins dense/DeltaNet/QSA/shared-expert weights in RAM (~2.1 GB),
         * and uses a 5.5 GB LRU Expert Cache in RAM + UFS 4.0 demand-paging.
         * Engram table is offloaded to mmap/cache or disabled.
         */
        cfg = qpix_config_preset(QPIX_PROFILE_QWEN4_FULL_35B);
        cfg.profile_id        = (uint32_t)profile;
        cfg.max_seq_len       = 32768; /* Bounded QSA KV cache (~168 MB in Q8_0) */
        cfg.qsa_local_window  = 512;
        cfg.qsa_sparse_topk   = 1024;
        cfg.engram_mode       = QPIX_ENGRAM_OFF;
        cfg.dense_dtype       = QPIX_DTYPE_Q4_0;
        cfg.expert_dtype      = QPIX_DTYPE_Q2_K;
        cfg.kv_dtype          = QPIX_DTYPE_Q8_0;
        break;

    case QPIX_PROFILE_PIXEL11_16GB_PRUNED:
        /*
         * Pixel 11 Pro (16 GB RAM, 100% RAM-resident, zero flash stalls):
         * Prunes 256 -> 96 most-activated experts per layer (via calibration),
         * keeps dense weights in Q4_0 and routed experts in Q2_K/Q4_0 (~8.2 GB RAM).
         * Ideal for Tensor G6 TPU/NPU full-speed decoding.
         */
        cfg = qpix_config_preset(QPIX_PROFILE_PIXEL11_16GB_STREAM);
        cfg.profile_id        = (uint32_t)profile;
        cfg.num_experts       = 96;
        cfg.top_k_experts     = 6;
        cfg.dense_dtype       = QPIX_DTYPE_Q4_0;
        cfg.expert_dtype      = QPIX_DTYPE_Q4_0;
        break;

    case QPIX_PROFILE_PIXEL11_16GB_TURBO:
        /*
         * Pixel 11 Pro (16 GB RAM, ultra-fast battery-friendly mode):
         * Prunes 256 -> 64 experts, Top-4 routing (~6.1 GB total RAM),
         * leaving generous headroom for Android OS + Camera + AICore.
         */
        cfg = qpix_config_preset(QPIX_PROFILE_PIXEL11_16GB_STREAM);
        cfg.profile_id        = (uint32_t)profile;
        cfg.num_experts       = 64;
        cfg.top_k_experts     = 4;
        cfg.max_seq_len       = 16384;
        cfg.dense_dtype       = QPIX_DTYPE_Q4_0;
        cfg.expert_dtype      = QPIX_DTYPE_Q4_0;
        break;

    case QPIX_PROFILE_TINY_TEST:
    default:
        /* Miniature Qwen4-architecture model (3 DeltaNet + 1 QSA + MoE + Engram) */
        cfg.vocab_size        = 512;
        cfg.hidden_dim        = 128;
        cfg.num_layers        = 4;  /* Layers 0,1,2 = DeltaNet; Layer 3 = QSA */
        cfg.deltanet_ratio    = 3;
        cfg.qsa_q_heads       = 4;
        cfg.qsa_kv_heads      = 2;
        cfg.head_dim          = 32;
        cfg.qsa_local_window  = 16;
        cfg.qsa_sparse_topk   = 16;
        cfg.deltanet_heads    = 4;
        cfg.deltanet_head_dim = 32;
        cfg.num_experts       = 16;
        cfg.top_k_experts     = 4;
        cfg.moe_inter_dim     = 64;
        cfg.shared_inter_dim  = 128;
        cfg.max_seq_len       = 256;
        cfg.rope_theta        = 1000000.0f;
        cfg.rms_norm_eps      = 1e-6f;
        cfg.engram_layer      = 2;
        cfg.engram_table_size = 256;
        cfg.engram_dim        = 64;
        cfg.engram_mode       = QPIX_ENGRAM_RESIDENT;
        cfg.dense_dtype       = QPIX_DTYPE_Q4_0;
        cfg.expert_dtype      = QPIX_DTYPE_Q2_K;
        cfg.kv_dtype          = QPIX_DTYPE_Q8_0;
        break;
    }

    return cfg;
}

QPixRuntimeConfig qpix_runtime_default(void) {
    QPixRuntimeConfig rcfg;
    memset(&rcfg, 0, sizeof(rcfg));
    rcfg.backend               = QPIX_BACKEND_AUTO;
    rcfg.num_threads           = 0;     /* auto */
    rcfg.ram_budget_mb         = 9728;  /* 9.5 GB usable RAM on 16 GB Pixel 11 Pro */
    rcfg.expert_cache_mb       = 0;     /* auto-size to fit within ram_budget_mb */
    rcfg.max_context_override  = 0;
    rcfg.top_k_override        = 0;
    rcfg.enable_npu_fp16_io    = true;
    rcfg.enable_flash_prefetch = true;
    rcfg.litert_model_dir      = NULL;
    return rcfg;
}

QPixMemoryEstimate qpix_estimate_memory(const QPixModelConfig *mcfg, const QPixRuntimeConfig *rcfg) {
    QPixMemoryEstimate est;
    memset(&est, 0, sizeof(est));

    QPixDType d_dt = (QPixDType)mcfg->dense_dtype;
    QPixDType e_dt = (QPixDType)mcfg->expert_dtype;
    QPixDType k_dt = (QPixDType)mcfg->kv_dtype;

    uint32_t seq_len = (rcfg && rcfg->max_context_override > 0)
                           ? rcfg->max_context_override
                           : mcfg->max_seq_len;

    /* Embeddings + LM head (untied) */
    uint64_t emb_bytes = (uint64_t)mcfg->vocab_size * qpix_dtype_row_bytes(d_dt, mcfg->hidden_dim);
    est.dense_weights_bytes += emb_bytes * 2ULL;

    /* Final norm */
    est.dense_weights_bytes += (uint64_t)mcfg->hidden_dim * sizeof(float);

    uint32_t num_dn = 0, num_qsa = 0;
    uint32_t dn_dim = mcfg->deltanet_heads * mcfg->deltanet_head_dim;
    uint32_t qsa_q_dim = mcfg->qsa_q_heads * mcfg->head_dim;
    uint32_t qsa_kv_dim = mcfg->qsa_kv_heads * mcfg->head_dim;

    for (uint32_t l = 0; l < mcfg->num_layers; ++l) {
        if (qpix_is_qsa_layer(mcfg, l)) {
            num_qsa++;
            est.dense_weights_bytes += (uint64_t)mcfg->hidden_dim * sizeof(float); /* norm */
            est.dense_weights_bytes += (uint64_t)qsa_q_dim * qpix_dtype_row_bytes(d_dt, mcfg->hidden_dim);
            est.dense_weights_bytes += (uint64_t)qsa_kv_dim * qpix_dtype_row_bytes(d_dt, mcfg->hidden_dim) * 2ULL;
            est.dense_weights_bytes += (uint64_t)mcfg->hidden_dim * qpix_dtype_row_bytes(d_dt, qsa_q_dim);
        } else {
            num_dn++;
            est.dense_weights_bytes += (uint64_t)mcfg->hidden_dim * sizeof(float); /* norm */
            est.dense_weights_bytes += (uint64_t)dn_dim * qpix_dtype_row_bytes(d_dt, mcfg->hidden_dim) * 4ULL; /* q,k,v,gate */
            est.dense_weights_bytes += (uint64_t)mcfg->deltanet_heads * qpix_dtype_row_bytes(d_dt, mcfg->hidden_dim) * 2ULL; /* alpha,beta */
            est.dense_weights_bytes += (uint64_t)mcfg->hidden_dim * qpix_dtype_row_bytes(d_dt, dn_dim); /* wo */
            est.dense_weights_bytes += (uint64_t)mcfg->deltanet_head_dim * sizeof(float); /* out_norm */
        }

        /* Router + FFN norm */
        est.dense_weights_bytes += (uint64_t)mcfg->hidden_dim * sizeof(float);
        est.dense_weights_bytes += (uint64_t)mcfg->num_experts * qpix_dtype_row_bytes(d_dt, mcfg->hidden_dim);

        /* Shared expert (always resident) */
        est.shared_experts_bytes += (uint64_t)mcfg->shared_inter_dim * qpix_dtype_row_bytes(d_dt, mcfg->hidden_dim) * 2ULL;
        est.shared_experts_bytes += (uint64_t)mcfg->hidden_dim * qpix_dtype_row_bytes(d_dt, mcfg->shared_inter_dim);
        est.shared_experts_bytes += qpix_dtype_row_bytes(d_dt, mcfg->hidden_dim); /* shared_coeff */

        /* Routed experts (gate, up, down) */
        uint64_t one_expert =
            (uint64_t)mcfg->moe_inter_dim * qpix_dtype_row_bytes(e_dt, mcfg->hidden_dim) * 2ULL +
            (uint64_t)mcfg->hidden_dim * qpix_dtype_row_bytes(e_dt, mcfg->moe_inter_dim);
        est.all_routed_experts_bytes += one_expert * mcfg->num_experts;
    }

    /* Gated DeltaNet recurrent states: O(1) w.r.t. sequence length! */
    est.deltanet_state_bytes =
        (uint64_t)num_dn * mcfg->deltanet_heads * mcfg->deltanet_head_dim * mcfg->deltanet_head_dim * sizeof(float);

    /* QSA KV Cache: only 10 out of 40 layers, GQA 2 KV heads, quantized Q8_0 */
    uint64_t kv_row = qpix_dtype_row_bytes(k_dt, mcfg->head_dim);
    est.qsa_kv_cache_bytes =
        (uint64_t)num_qsa * seq_len * mcfg->qsa_kv_heads * kv_row * 2ULL +
        (uint64_t)num_qsa * seq_len * mcfg->qsa_kv_heads * sizeof(float); /* index scores */

    /* Engram N-gram table */
    uint64_t engram_disk = 0;
    if (mcfg->engram_mode != QPIX_ENGRAM_OFF && mcfg->engram_table_size > 0) {
        engram_disk = (uint64_t)mcfg->engram_table_size * qpix_dtype_row_bytes(e_dt, mcfg->engram_dim);
        if (mcfg->engram_mode == QPIX_ENGRAM_RESIDENT) {
            est.engram_ram_bytes = engram_disk;
        } else {
            /* MMAP cache capped at 256 MB */
            est.engram_ram_bytes = 256ULL * 1024ULL * 1024ULL;
        }
    }

    /* Activations + scratch buffers (~16-32 MB) */
    est.activations_scratch_bytes =
        ((uint64_t)mcfg->vocab_size + (uint64_t)mcfg->hidden_dim * 16ULL + (uint64_t)seq_len * 2ULL) * sizeof(float);

    /* Expert cache RAM sizing */
    uint64_t fixed_ram =
        est.dense_weights_bytes +
        est.shared_experts_bytes +
        est.deltanet_state_bytes +
        est.qsa_kv_cache_bytes +
        est.engram_ram_bytes +
        est.activations_scratch_bytes;

    uint64_t budget_bytes = (rcfg && rcfg->ram_budget_mb > 0)
                                ? ((uint64_t)rcfg->ram_budget_mb * 1024ULL * 1024ULL)
                                : (9728ULL * 1024ULL * 1024ULL);

    if (rcfg && rcfg->expert_cache_mb > 0) {
        uint64_t req = (uint64_t)rcfg->expert_cache_mb * 1024ULL * 1024ULL;
        est.resident_expert_cache_bytes =
            (req < est.all_routed_experts_bytes) ? req : est.all_routed_experts_bytes;
    } else if (fixed_ram + est.all_routed_experts_bytes <= budget_bytes) {
        /* Fits 100% in RAM! */
        est.resident_expert_cache_bytes = est.all_routed_experts_bytes;
    } else if (budget_bytes > fixed_ram + (256ULL * 1024ULL * 1024ULL)) {
        /* Demand-paged LRU cache fills remaining RAM budget cleanly */
        est.resident_expert_cache_bytes = budget_bytes - fixed_ram;
    } else {
        est.resident_expert_cache_bytes = 256ULL * 1024ULL * 1024ULL;
    }

    est.total_ram_bytes = fixed_ram + est.resident_expert_cache_bytes;
    est.total_disk_bytes = est.dense_weights_bytes + est.shared_experts_bytes +
                           est.all_routed_experts_bytes + engram_disk;
    est.fits_pixel11_16gb = (est.total_ram_bytes <= (10240ULL * 1024ULL * 1024ULL)); /* <= 10 GB app RAM */
    return est;
}

static double to_mb(uint64_t b) { return (double)b / (1024.0 * 1024.0); }
static double to_gb(uint64_t b) { return (double)b / (1024.0 * 1024.0 * 1024.0); }

void qpix_print_memory_report(const QPixModelConfig *mcfg, const QPixRuntimeConfig *rcfg) {
    QPixMemoryEstimate e = qpix_estimate_memory(mcfg, rcfg);
    uint32_t seq_len = (rcfg && rcfg->max_context_override > 0) ? rcfg->max_context_override : mcfg->max_seq_len;
    double expert_hit_cap = (e.all_routed_experts_bytes > 0)
                                ? (100.0 * (double)e.resident_expert_cache_bytes / (double)e.all_routed_experts_bytes)
                                : 100.0;

    printf("================================================================\n");
    printf(" QPixelAI Memory & Pixel 11 Pro (16 GB RAM) Feasibility Report\n");
    printf("================================================================\n");
    printf(" Architecture : %u layers (3:1 Gated DeltaNet + QSA), hidden=%u\n", mcfg->num_layers, mcfg->hidden_dim);
    printf(" MoE Routing  : %u experts (top-%u active) + 1 shared expert\n", mcfg->num_experts, mcfg->top_k_experts);
    printf(" Context / KV : %u tokens (QSA KV dtype=%s, DeltaNet=O(1) state)\n",
           seq_len, qpix_dtype_name((QPixDType)mcfg->kv_dtype));
    printf(" Quantization : Dense=%s | Routed Experts=%s\n",
           qpix_dtype_name((QPixDType)mcfg->dense_dtype),
           qpix_dtype_name((QPixDType)mcfg->expert_dtype));
    printf("----------------------------------------------------------------\n");
    printf(" Dense Weights (Emb/Attn/DeltaNet/LM): %8.2f MB\n", to_mb(e.dense_weights_bytes));
    printf(" Shared Experts (always resident)    : %8.2f MB\n", to_mb(e.shared_experts_bytes));
    printf(" All Routed Experts (on UFS 4.0 disk): %8.2f MB (%.2f GB)\n",
           to_mb(e.all_routed_experts_bytes), to_gb(e.all_routed_experts_bytes));
    printf(" Resident MoE LRU Cache (in RAM)     : %8.2f MB (%.1f%% resident)\n",
           to_mb(e.resident_expert_cache_bytes), expert_hit_cap);
    printf(" Gated DeltaNet States (30 layers)   : %8.2f MB\n", to_mb(e.deltanet_state_bytes));
    printf(" QSA Quantized KV Cache (10 layers)  : %8.2f MB\n", to_mb(e.qsa_kv_cache_bytes));
    printf(" Engram N-gram Table (in RAM)        : %8.2f MB\n", to_mb(e.engram_ram_bytes));
    printf(" Activations & Scratch Buffers       : %8.2f MB\n", to_mb(e.activations_scratch_bytes));
    printf("----------------------------------------------------------------\n");
    printf(" TOTAL RAM FOOTPRINT                 : %8.2f MB (%.2f GB)\n",
           to_mb(e.total_ram_bytes), to_gb(e.total_ram_bytes));
    printf(" TOTAL DISK (.qpix) FOOTPRINT        : %8.2f MB (%.2f GB)\n",
           to_mb(e.total_disk_bytes), to_gb(e.total_disk_bytes));
    printf(" Pixel 11 Pro 16 GB RAM Status       : %s\n",
           e.fits_pixel11_16gb ? "FITS (within <=10 GB Android app ceiling)"
                               : "EXCEEDS 10 GB APP CEILING (enable streaming/pruning)");
    printf("================================================================\n");
}
