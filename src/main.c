#define _POSIX_C_SOURCE 200809L
#include "qpixel_backend.h"
#include "qpixel_config.h"
#include "qpixel_expert_cache.h"
#include "qpixel_model.h"
#include "qpixel_sampler.h"
#include "qpixel_tokenizer.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double wall_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static void print_usage(const char *prog) {
    printf("QPixelAI — Pure C11 LLM Engine for Qwen4-35B-A3B on Pixel 11 Pro (16 GB RAM + Tensor G6 TPU/NPU)\n\n");
    printf("Usage:\n");
    printf("  %s --plan [full|stream|pruned|turbo|tiny]  Show Pixel 11 Pro 16 GB RAM budget & deployment plan\n", prog);
    printf("  %s --model <path.qpix> [options]           Run inference / benchmark\n\n", prog);
    printf("Options:\n");
    printf("  --prompt <text>       Input prompt (default: \"Hello Pixel 11 Pro\")\n");
    printf("  --tokens <n>          Number of tokens to generate (default: 32)\n");
    printf("  --backend <mode>      auto | cpu | npu | npu-sim (default: auto)\n");
    printf("  --threads <n>         CPU worker threads (default: auto)\n");
    printf("  --ram-mb <mb>         Total RAM budget ceiling in MB (default: 9728 MB for 16GB Pixel 11 Pro)\n");
    printf("  --cache-mb <mb>       Override MoE LRU expert cache size in MB\n");
    printf("  --ctx <n>             Override max sequence length\n");
    printf("  --top-k <n>           Override active MoE experts per token\n");
    printf("  --temp <float>        Sampling temperature (0 = greedy, default: 0.7)\n");
    printf("  --seed <n>            RNG seed (default: 42)\n");
    printf("  --litert-dir <dir>    Directory containing AOT .litertlm subgraphs for Tensor G6 TPU\n");
}

static QPixProfile parse_profile(const char *name) {
    if (!name) return QPIX_PROFILE_PIXEL11_16GB_STREAM;
    if (strcmp(name, "full") == 0)   return QPIX_PROFILE_QWEN4_FULL_35B;
    if (strcmp(name, "stream") == 0) return QPIX_PROFILE_PIXEL11_16GB_STREAM;
    if (strcmp(name, "pruned") == 0) return QPIX_PROFILE_PIXEL11_16GB_PRUNED;
    if (strcmp(name, "turbo") == 0)  return QPIX_PROFILE_PIXEL11_16GB_TURBO;
    if (strcmp(name, "tiny") == 0)   return QPIX_PROFILE_TINY_TEST;
    return QPIX_PROFILE_PIXEL11_16GB_STREAM;
}

int main(int argc, char **argv) {
    const char *model_path = NULL;
    const char *prompt = "Hello Pixel 11 Pro";
    int max_tokens = 32;
    QPixRuntimeConfig rcfg = qpix_runtime_default();
    QPixSamplerConfig scfg = qpix_sampler_default();
    bool show_plan = false;
    const char *plan_name = "stream";

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            print_usage(argv[0]);
            return 0;
        } else if (strcmp(argv[i], "--plan") == 0) {
            show_plan = true;
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                plan_name = argv[++i];
            }
        } else if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) {
            model_path = argv[++i];
        } else if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) {
            prompt = argv[++i];
        } else if (strcmp(argv[i], "--tokens") == 0 && i + 1 < argc) {
            max_tokens = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--backend") == 0 && i + 1 < argc) {
            const char *b = argv[++i];
            if (strcmp(b, "cpu") == 0)          rcfg.backend = QPIX_BACKEND_CPU;
            else if (strcmp(b, "npu") == 0)     rcfg.backend = QPIX_BACKEND_NPU;
            else if (strcmp(b, "npu-sim") == 0) rcfg.backend = QPIX_BACKEND_NPU_SIM;
            else                                rcfg.backend = QPIX_BACKEND_AUTO;
        } else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            rcfg.num_threads = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--ram-mb") == 0 && i + 1 < argc) {
            rcfg.ram_budget_mb = (size_t)atoll(argv[++i]);
        } else if (strcmp(argv[i], "--cache-mb") == 0 && i + 1 < argc) {
            rcfg.expert_cache_mb = (size_t)atoll(argv[++i]);
        } else if (strcmp(argv[i], "--ctx") == 0 && i + 1 < argc) {
            rcfg.max_context_override = (uint32_t)atoi(argv[++i]);
        } else if (strcmp(argv[i], "--top-k") == 0 && i + 1 < argc) {
            rcfg.top_k_override = (uint32_t)atoi(argv[++i]);
        } else if (strcmp(argv[i], "--temp") == 0 && i + 1 < argc) {
            scfg.temperature = (float)atof(argv[++i]);
        } else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
            scfg.rng_state = (uint64_t)strtoull(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--litert-dir") == 0 && i + 1 < argc) {
            rcfg.litert_model_dir = argv[++i];
        }
    }

    if (show_plan) {
        if (strcmp(plan_name, "all") == 0) {
            const char *names[4] = { "full", "stream", "pruned", "turbo" };
            for (int i = 0; i < 4; ++i) {
                printf("\n>>> Profile: %s\n", names[i]);
                QPixModelConfig mcfg = qpix_config_preset(parse_profile(names[i]));
                qpix_print_memory_report(&mcfg, &rcfg);
            }
        } else {
            QPixModelConfig mcfg = qpix_config_preset(parse_profile(plan_name));
            qpix_print_memory_report(&mcfg, &rcfg);
        }
        return 0;
    }

    if (!model_path) {
        print_usage(argv[0]);
        return 1;
    }

    double t_load0 = wall_ms();
    QPixModel *model = qpix_model_load(model_path, &rcfg);
    if (!model) return 1;
    double t_load1 = wall_ms();

    printf("[QPixelAI] Loaded '%s' in %.2f ms\n", model_path, t_load1 - t_load0);
    qpix_print_memory_report(&model->config, &model->runtime);

    QPixTokenizer *tok = NULL;
    if (model->header.tokenizer_bytes > 0) {
        const uint8_t *tbuf = (const uint8_t *)model->mmap_base + model->header.tokenizer_offset;
        tok = qpix_tokenizer_load_from_buffer(tbuf, (size_t)model->header.tokenizer_bytes, model->config.vocab_size);
    } else {
        tok = qpix_tokenizer_create_byte_fallback(model->config.vocab_size);
    }

    uint32_t prompt_ids[1024];
    size_t n_prompt = qpix_tokenizer_encode(tok, prompt, prompt_ids, 1024, true);
    if (n_prompt == 0) {
        prompt_ids[0] = tok->bos_id;
        n_prompt = 1;
    }

    uint32_t history[2048];
    size_t hist_len = 0;

    /* Prefill prompt */
    double t_prefill0 = wall_ms();
    const float *logits = NULL;
    uint32_t pos = 0;
    for (size_t i = 0; i < n_prompt; ++i) {
        logits = qpix_model_forward(model, prompt_ids[i], pos++);
        if (hist_len < 2048) history[hist_len++] = prompt_ids[i];
    }
    double t_prefill1 = wall_ms();

    printf("\nPrompt (%zu tokens, prefill %.2f ms): %s\nOutput: ",
           n_prompt, t_prefill1 - t_prefill0, prompt);
    fflush(stdout);

    /* Autoregressive decode */
    double t_dec0 = wall_ms();
    int generated = 0;
    for (int step = 0; step < max_tokens; ++step) {
        uint32_t next_id = qpix_sample_token(logits, model->config.vocab_size, &scfg, history, hist_len);
        if (next_id == tok->eos_id) break;

        const char *piece = qpix_tokenizer_decode_piece(tok, next_id);
        fputs(piece, stdout);
        fflush(stdout);

        if (hist_len < 2048) history[hist_len++] = next_id;
        generated++;
        if (pos >= model->max_seq_len) break;
        logits = qpix_model_forward(model, next_id, pos++);
    }
    double t_dec1 = wall_ms();
    double dec_sec = (t_dec1 - t_dec0) / 1000.0;
    double tps = (dec_sec > 0.0) ? ((double)generated / dec_sec) : 0.0;

    printf("\n\n--- Runtime Telemetry ---\n");
    printf("Generated     : %d tokens in %.2f ms (%.2f tok/s)\n", generated, t_dec1 - t_dec0, tps);
    qpix_backend_print_stats(model->backend);

    QPixExpertCacheStats cs = qpix_expert_cache_stats(model->expert_cache);
    uint64_t total_req = cs.hits + cs.misses;
    double hit_rate = (total_req > 0) ? (100.0 * (double)cs.hits / (double)total_req) : 0.0;
    printf("[MoE LRU Expert Cache]\n");
    printf("  Hits / Misses : %llu / %llu (%.1f%% hit rate, %llu evictions)\n",
           (unsigned long long)cs.hits, (unsigned long long)cs.misses, hit_rate,
           (unsigned long long)cs.evictions);
    printf("  RAM Resident  : %.2f MB / %.2f MB budget (%zu experts)\n",
           (double)cs.current_ram_bytes / (1024.0 * 1024.0),
           (double)cs.max_ram_bytes / (1024.0 * 1024.0),
           cs.resident_count);
    printf("  Flash Read    : %.2f MB streamed\n",
           (double)cs.bytes_read_from_flash / (1024.0 * 1024.0));

    qpix_tokenizer_free(tok);
    qpix_model_free(model);
    return 0;
}
