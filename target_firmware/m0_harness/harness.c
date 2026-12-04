/*
 * Bare-metal harness for emulating tiny-AES-c on an ARM Cortex-M0.
 *
 * The emulator writes the key / plaintext into the global buffers below, calls
 * sca_set_key() once (key expansion) and then sca_encrypt() per trace, with LR
 * pointing at sca_halt() so emulation stops when the function returns.
 * Only the AES code itself (aes.c, unmodified) is executed between those points.
 */
#include <stdint.h>
#include <stddef.h>
#include "aes.h"

struct AES_ctx g_ctx;
uint8_t g_key[AES_KEYLEN];
uint8_t g_buf[AES_BLOCKLEN];

void sca_set_key(void)
{
    AES_init_ctx(&g_ctx, g_key);
}

void sca_encrypt(void)
{
    AES_ECB_encrypt(&g_ctx, g_buf);
}

/* Emulation stop address (LR target). Never actually executed past entry. */
void sca_halt(void)
{
    for (;;) { }
}

/* Freestanding build: provide the libc helpers GCC may emit calls to. */
void *memcpy(void *dst, const void *src, size_t n)
{
    uint8_t *d = dst;
    const uint8_t *s = src;
    while (n--) { *d++ = *s++; }
    return dst;
}

void *memset(void *dst, int c, size_t n)
{
    uint8_t *d = dst;
    while (n--) { *d++ = (uint8_t)c; }
    return dst;
}
