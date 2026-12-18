#define _POSIX_C_SOURCE 200809L
#include "qpixel_tokenizer.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t fnv1a_str(const char *s, size_t len) {
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < len; ++i) {
        h ^= (uint8_t)s[i];
        h *= 16777619u;
    }
    return h;
}

static void build_hash_table(QPixTokenizer *tok) {
    uint32_t cap = 1;
    while (cap < tok->vocab_size * 2) cap <<= 1;
    tok->hash_size = cap;
    tok->hash_table = (int32_t *)malloc(cap * sizeof(int32_t));
    if (!tok->hash_table) return;
    for (uint32_t i = 0; i < cap; ++i) tok->hash_table[i] = -1;

    uint32_t mask = cap - 1;
    for (uint32_t id = 0; id < tok->vocab_size; ++id) {
        if (!tok->vocab[id]) continue;
        size_t len = strlen(tok->vocab[id]);
        uint32_t slot = fnv1a_str(tok->vocab[id], len) & mask;
        while (tok->hash_table[slot] != -1) {
            slot = (slot + 1) & mask;
        }
        tok->hash_table[slot] = (int32_t)id;
    }
}

static int32_t lookup_piece(const QPixTokenizer *tok, const char *s, size_t len) {
    if (!tok->hash_table) return -1;
    uint32_t mask = tok->hash_size - 1;
    uint32_t slot = fnv1a_str(s, len) & mask;
    while (tok->hash_table[slot] != -1) {
        int32_t id = tok->hash_table[slot];
        const char *cand = tok->vocab[id];
        if (strlen(cand) == len && memcmp(cand, s, len) == 0) {
            return id;
        }
        slot = (slot + 1) & mask;
    }
    return -1;
}

/*
 * Embedded tokenizer binary format inside .qpix:
 *   uint32_t vocab_size, bos_id, eos_id, pad_id
 *   for each token: float score, uint32_t byte_len, uint8_t bytes[byte_len]
 */
QPixTokenizer *qpix_tokenizer_load_from_buffer(const uint8_t *buf, size_t len, uint32_t expected_vocab) {
    if (!buf || len < 16) return qpix_tokenizer_create_byte_fallback(expected_vocab);

    size_t off = 0;
    uint32_t hdr[4];
    memcpy(hdr, buf, 16);
    off += 16;

    uint32_t v = hdr[0];
    if (v == 0 || v > 1000000) return qpix_tokenizer_create_byte_fallback(expected_vocab);

    QPixTokenizer *tok = (QPixTokenizer *)calloc(1, sizeof(QPixTokenizer));
    if (!tok) return NULL;

    tok->vocab_size = v;
    tok->bos_id = hdr[1];
    tok->eos_id = hdr[2];
    tok->pad_id = hdr[3];
    tok->vocab = (char **)calloc(v, sizeof(char *));
    tok->scores = (float *)calloc(v, sizeof(float));
    if (!tok->vocab || !tok->scores) {
        qpix_tokenizer_free(tok);
        return NULL;
    }

    for (uint32_t i = 0; i < v; ++i) {
        if (off + 8 > len) {
            qpix_tokenizer_free(tok);
            return qpix_tokenizer_create_byte_fallback(expected_vocab);
        }
        float score;
        uint32_t slen;
        memcpy(&score, buf + off, 4);
        memcpy(&slen, buf + off + 4, 4);
        off += 8;
        if (off + slen > len) {
            qpix_tokenizer_free(tok);
            return qpix_tokenizer_create_byte_fallback(expected_vocab);
        }
        tok->scores[i] = score;
        tok->vocab[i] = (char *)malloc(slen + 1);
        memcpy(tok->vocab[i], buf + off, slen);
        tok->vocab[i][slen] = '\0';
        if (slen > tok->max_token_len) tok->max_token_len = slen;
        off += slen;
    }

    build_hash_table(tok);
    return tok;
}

QPixTokenizer *qpix_tokenizer_create_byte_fallback(uint32_t vocab_size) {
    if (vocab_size < 260) vocab_size = 260;
    QPixTokenizer *tok = (QPixTokenizer *)calloc(1, sizeof(QPixTokenizer));
    if (!tok) return NULL;

    tok->vocab_size = vocab_size;
    tok->bos_id = 256;
    tok->eos_id = 257;
    tok->pad_id = 258;
    tok->max_token_len = 16;
    tok->vocab = (char **)calloc(vocab_size, sizeof(char *));
    tok->scores = (float *)calloc(vocab_size, sizeof(float));

    for (uint32_t i = 0; i < 256; ++i) {
        tok->vocab[i] = (char *)malloc(2);
        tok->vocab[i][0] = (char)i;
        tok->vocab[i][1] = '\0';
        tok->scores[i] = -10.0f;
    }
    tok->vocab[256] = strdup("<|im_start|>");
    tok->vocab[257] = strdup("<|im_end|>");
    tok->vocab[258] = strdup("<|endoftext|>");
    for (uint32_t i = 259; i < vocab_size; ++i) {
        char tmp[32];
        snprintf(tmp, sizeof(tmp), "<tok_%u>", i);
        tok->vocab[i] = strdup(tmp);
        tok->scores[i] = -20.0f;
    }

    build_hash_table(tok);
    return tok;
}

void qpix_tokenizer_free(QPixTokenizer *tok) {
    if (!tok) return;
    if (tok->vocab) {
        for (uint32_t i = 0; i < tok->vocab_size; ++i) free(tok->vocab[i]);
        free(tok->vocab);
    }
    free(tok->scores);
    free(tok->hash_table);
    free(tok);
}

size_t qpix_tokenizer_encode(const QPixTokenizer *tok, const char *text, uint32_t *out_ids, size_t max_ids, bool add_bos) {
    if (!tok || !text || !out_ids || max_ids == 0) return 0;

    size_t n = 0;
    if (add_bos && n < max_ids) {
        out_ids[n++] = tok->bos_id;
    }

    /* Initial single-byte tokenization */
    for (const uint8_t *p = (const uint8_t *)text; *p && n < max_ids; ++p) {
        char ch[2] = { (char)*p, '\0' };
        int32_t id = lookup_piece(tok, ch, 1);
        out_ids[n++] = (id >= 0) ? (uint32_t)id : (uint32_t)(*p % tok->vocab_size);
    }

    /* Iterative BPE merge pass */
    size_t merge_buf_cap = (size_t)tok->max_token_len * 2 + 16;
    char *merge_buf = (char *)malloc(merge_buf_cap);
    if (!merge_buf) return n;

    for (;;) {
        float best_score = -1e30f;
        int32_t best_id = -1;
        size_t best_idx = 0;
        size_t start = add_bos ? 1 : 0;

        for (size_t i = start; i + 1 < n; ++i) {
            const char *s1 = tok->vocab[out_ids[i]];
            const char *s2 = tok->vocab[out_ids[i + 1]];
            if (!s1 || !s2) continue;
            size_t l1 = strlen(s1);
            size_t l2 = strlen(s2);
            if (l1 + l2 + 1 > merge_buf_cap) continue;
            memcpy(merge_buf, s1, l1);
            memcpy(merge_buf + l1, s2, l2);
            merge_buf[l1 + l2] = '\0';

            int32_t id = lookup_piece(tok, merge_buf, l1 + l2);
            if (id >= 0 && tok->scores[id] > best_score) {
                best_score = tok->scores[id];
                best_id = id;
                best_idx = i;
            }
        }

        if (best_id < 0) break;

        out_ids[best_idx] = (uint32_t)best_id;
        for (size_t i = best_idx + 1; i + 1 < n; ++i) {
            out_ids[i] = out_ids[i + 1];
        }
        n--;
    }

    free(merge_buf);
    return n;
}

const char *qpix_tokenizer_decode_piece(const QPixTokenizer *tok, uint32_t token_id) {
    if (!tok || token_id >= tok->vocab_size || !tok->vocab[token_id]) return "";
    return tok->vocab[token_id];
}
