#ifndef QPIXEL_TOKENIZER_H
#define QPIXEL_TOKENIZER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    char   **vocab;
    float   *scores;
    uint32_t vocab_size;
    uint32_t max_token_len;
    uint32_t bos_id;
    uint32_t eos_id;
    uint32_t pad_id;
    /* Hash table for O(1) piece lookup */
    int32_t *hash_table;
    uint32_t hash_size;
} QPixTokenizer;

/* Load tokenizer embedded inside a .qpix file (from tokenizer_offset) */
QPixTokenizer *qpix_tokenizer_load_from_buffer(const uint8_t *buf, size_t len, uint32_t expected_vocab);

/* Create a fallback byte-level tokenizer (256 bytes + special tokens) */
QPixTokenizer *qpix_tokenizer_create_byte_fallback(uint32_t vocab_size);

void qpix_tokenizer_free(QPixTokenizer *tok);

/* Encode UTF-8 text into token IDs (BPE merge); returns number of tokens written */
size_t qpix_tokenizer_encode(const QPixTokenizer *tok, const char *text, uint32_t *out_ids, size_t max_ids, bool add_bos);

/* Decode a single token ID into a printable string slice */
const char *qpix_tokenizer_decode_piece(const QPixTokenizer *tok, uint32_t token_id);

#ifdef __cplusplus
}
#endif

#endif /* QPIXEL_TOKENIZER_H */
