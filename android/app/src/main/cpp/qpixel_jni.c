#define _POSIX_C_SOURCE 200809L
#include <jni.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef __ANDROID__
#include <android/log.h>
#define QPIX_LOGI(...) __android_log_print(ANDROID_LOG_INFO, "QPixelAI", __VA_ARGS__)
#define QPIX_LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "QPixelAI", __VA_ARGS__)
#else
#define QPIX_LOGI(...) fprintf(stdout, __VA_ARGS__)
#define QPIX_LOGE(...) fprintf(stderr, __VA_ARGS__)
#endif

#include "qpixel_backend.h"
#include "qpixel_config.h"
#include "qpixel_expert_cache.h"
#include "qpixel_model.h"
#include "qpixel_sampler.h"
#include "qpixel_tokenizer.h"

typedef struct {
    QPixModel        *model;
    QPixTokenizer    *tokenizer;
    QPixSamplerConfig sampler;
    volatile bool     cancel_requested;
    double            last_tps;
} QPixJniHandle;

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

JNIEXPORT jlong JNICALL
Java_com_qpixelai_app_QPixelEngine_nativeLoadModel(
    JNIEnv *env,
    jobject thiz,
    jstring jModelPath,
    jint ramBudgetMb,
    jint backendMode,
    jint numThreads) {
    (void)thiz;
    if (!jModelPath) return 0;

    const char *path = (*env)->GetStringUTFChars(env, jModelPath, NULL);
    if (!path) return 0;

    QPixRuntimeConfig rcfg = qpix_runtime_default();
    if (ramBudgetMb > 0) rcfg.ram_budget_mb = (size_t)ramBudgetMb;
    rcfg.num_threads = (int)numThreads;
    if (backendMode == 1)      rcfg.backend = QPIX_BACKEND_CPU;
    else if (backendMode == 2) rcfg.backend = QPIX_BACKEND_NPU;
    else if (backendMode == 3) rcfg.backend = QPIX_BACKEND_NPU_SIM;
    else                       rcfg.backend = QPIX_BACKEND_AUTO;

    QPixModel *model = qpix_model_load(path, &rcfg);
    (*env)->ReleaseStringUTFChars(env, jModelPath, path);

    if (!model) {
        QPIX_LOGE("Failed to load .qpix model\n");
        return 0;
    }

    QPixJniHandle *h = (QPixJniHandle *)calloc(1, sizeof(QPixJniHandle));
    if (!h) {
        qpix_model_free(model);
        return 0;
    }

    h->model = model;
    h->sampler = qpix_sampler_default();
    if (model->header.tokenizer_bytes > 0) {
        const uint8_t *tbuf = (const uint8_t *)model->mmap_base + model->header.tokenizer_offset;
        h->tokenizer = qpix_tokenizer_load_from_buffer(
            tbuf, (size_t)model->header.tokenizer_bytes, model->config.vocab_size);
    } else {
        h->tokenizer = qpix_tokenizer_create_byte_fallback(model->config.vocab_size);
    }

    QPIX_LOGI("Loaded QPixelAI model on backend: %s\n", model->backend->name);
    return (jlong)(intptr_t)h;
}

JNIEXPORT void JNICALL
Java_com_qpixelai_app_QPixelEngine_nativeUnloadModel(JNIEnv *env, jobject thiz, jlong handle) {
    (void)env;
    (void)thiz;
    QPixJniHandle *h = (QPixJniHandle *)(intptr_t)handle;
    if (!h) return;
    if (h->tokenizer) qpix_tokenizer_free(h->tokenizer);
    if (h->model) qpix_model_free(h->model);
    free(h);
}

JNIEXPORT void JNICALL
Java_com_qpixelai_app_QPixelEngine_nativeCancel(JNIEnv *env, jobject thiz, jlong handle) {
    (void)env;
    (void)thiz;
    QPixJniHandle *h = (QPixJniHandle *)(intptr_t)handle;
    if (h) h->cancel_requested = true;
}

JNIEXPORT jstring JNICALL
Java_com_qpixelai_app_QPixelEngine_nativeGenerate(
    JNIEnv *env,
    jobject thiz,
    jlong handle,
    jstring jPrompt,
    jint maxTokens,
    jfloat temperature,
    jobject callback) {
    (void)thiz;
    QPixJniHandle *h = (QPixJniHandle *)(intptr_t)handle;
    if (!h || !h->model || !jPrompt) {
        return (*env)->NewStringUTF(env, "[Error: model not loaded]");
    }

    const char *prompt = (*env)->GetStringUTFChars(env, jPrompt, NULL);
    if (!prompt) return (*env)->NewStringUTF(env, "");

    h->cancel_requested = false;
    h->sampler.temperature = (float)temperature;
    qpix_model_reset_state(h->model);

    jmethodID onTokenMethod = NULL;
    if (callback) {
        jclass cbCls = (*env)->GetObjectClass(env, callback);
        if (cbCls) {
            onTokenMethod = (*env)->GetMethodID(env, cbCls, "onToken", "(Ljava/lang/String;)V");
        }
    }

    uint32_t prompt_ids[1024];
    size_t n_prompt = qpix_tokenizer_encode(h->tokenizer, prompt, prompt_ids, 1024, true);
    (*env)->ReleaseStringUTFChars(env, jPrompt, prompt);
    if (n_prompt == 0) {
        prompt_ids[0] = h->tokenizer->bos_id;
        n_prompt = 1;
    }

    uint32_t history[2048];
    size_t hist_len = 0;
    uint32_t pos = 0;
    const float *logits = NULL;

    for (size_t i = 0; i < n_prompt; ++i) {
        logits = qpix_model_forward(h->model, prompt_ids[i], pos++);
        if (hist_len < 2048) history[hist_len++] = prompt_ids[i];
    }

    size_t out_cap = 4096;
    size_t out_len = 0;
    char *out_buf = (char *)malloc(out_cap);
    if (!out_buf) return (*env)->NewStringUTF(env, "");
    out_buf[0] = '\0';

    double t0 = now_ms();
    int generated = 0;

    for (int step = 0; step < maxTokens && !h->cancel_requested; ++step) {
        uint32_t next_id = qpix_sample_token(
            logits, h->model->config.vocab_size, &h->sampler, history, hist_len);
        if (next_id == h->tokenizer->eos_id) break;

        const char *piece = qpix_tokenizer_decode_piece(h->tokenizer, next_id);
        size_t plen = strlen(piece);

        if (out_len + plen + 1 > out_cap) {
            out_cap = (out_len + plen + 1) * 2;
            char *nb = (char *)realloc(out_buf, out_cap);
            if (!nb) break;
            out_buf = nb;
        }
        memcpy(out_buf + out_len, piece, plen);
        out_len += plen;
        out_buf[out_len] = '\0';

        if (callback && onTokenMethod) {
            jstring jPiece = (*env)->NewStringUTF(env, piece);
            if (jPiece) {
                (*env)->CallVoidMethod(env, callback, onTokenMethod, jPiece);
                (*env)->DeleteLocalRef(env, jPiece);
            }
        }

        if (hist_len < 2048) history[hist_len++] = next_id;
        generated++;
        if (pos >= h->model->max_seq_len) break;
        logits = qpix_model_forward(h->model, next_id, pos++);
    }

    double elapsed_sec = (now_ms() - t0) / 1000.0;
    h->last_tps = (elapsed_sec > 0.0) ? ((double)generated / elapsed_sec) : 0.0;

    jstring result = (*env)->NewStringUTF(env, out_buf);
    free(out_buf);
    return result;
}

JNIEXPORT jstring JNICALL
Java_com_qpixelai_app_QPixelEngine_nativeGetTelemetry(JNIEnv *env, jobject thiz, jlong handle) {
    (void)thiz;
    QPixJniHandle *h = (QPixJniHandle *)(intptr_t)handle;
    if (!h || !h->model) {
        return (*env)->NewStringUTF(env, "No model loaded.");
    }

    QPixBackend *be = h->model->backend;
    QPixExpertCacheStats cs = qpix_expert_cache_stats(h->model->expert_cache);
    uint64_t total_flops = be->stats.npu_flops_est + be->stats.cpu_flops_est;
    double npu_pct = (total_flops > 0) ? (100.0 * (double)be->stats.npu_flops_est / (double)total_flops) : 0.0;
    uint64_t total_req = cs.hits + cs.misses;
    double hit_rate = (total_req > 0) ? (100.0 * (double)cs.hits / (double)total_req) : 0.0;

    char buf[1024];
    snprintf(buf, sizeof(buf),
             "Backend: %s\n"
             "Speed: %.1f tok/s | Tensor G6 NPU Offload: %.1f%%\n"
             "MoE Cache: %.1f%% hit (%zu experts, %.1f/%.1f MB RAM, %llu evictions)",
             be->name,
             h->last_tps,
             npu_pct,
             hit_rate,
             cs.resident_count,
             (double)cs.current_ram_bytes / (1024.0 * 1024.0),
             (double)cs.max_ram_bytes / (1024.0 * 1024.0),
             (unsigned long long)cs.evictions);

    return (*env)->NewStringUTF(env, buf);
}

JNIEXPORT jstring JNICALL
Java_com_qpixelai_app_QPixelEngine_nativeGetPixel11Plan(JNIEnv *env, jobject thiz, jint profileId) {
    (void)thiz;
    QPixModelConfig mcfg = qpix_config_preset((QPixProfile)profileId);
    QPixRuntimeConfig rcfg = qpix_runtime_default();
    QPixMemoryEstimate e = qpix_estimate_memory(&mcfg, &rcfg);

    char buf[1024];
    snprintf(buf, sizeof(buf),
             "Layers: %u (3:1 DeltaNet+QSA) | Experts: %u (top-%u)\n"
             "RAM: %.2f GB | Disk: %.2f GB | Status: %s\n"
             "Dense: %.0f MB | Shared: %.0f MB | MoE RAM Cache: %.0f MB\n"
             "DeltaNet State: %.0f MB | QSA Q8 KV: %.0f MB",
             mcfg.num_layers, mcfg.num_experts, mcfg.top_k_experts,
             (double)e.total_ram_bytes / (1024.0 * 1024.0 * 1024.0),
             (double)e.total_disk_bytes / (1024.0 * 1024.0 * 1024.0),
             e.fits_pixel11_16gb ? "FITS Pixel 11 Pro 16GB" : "EXCEEDS 10GB APP RAM",
             (double)e.dense_weights_bytes / (1024.0 * 1024.0),
             (double)e.shared_experts_bytes / (1024.0 * 1024.0),
             (double)e.resident_expert_cache_bytes / (1024.0 * 1024.0),
             (double)e.deltanet_state_bytes / (1024.0 * 1024.0),
             (double)e.qsa_kv_cache_bytes / (1024.0 * 1024.0));

    return (*env)->NewStringUTF(env, buf);
}
