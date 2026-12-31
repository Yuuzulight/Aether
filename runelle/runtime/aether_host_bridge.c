#if defined(_WIN32)
#ifndef _CRT_SECURE_NO_WARNINGS
#define _CRT_SECURE_NO_WARNINGS
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <direct.h>
#include <io.h>
#include <psapi.h>
#define AETHER_CLOSESOCKET closesocket
#define AETHER_SOCK_T SOCKET
#define AETHER_INVALID_SOCK INVALID_SOCKET
#else
#if defined(__APPLE__)
#define _DARWIN_C_SOURCE
#else
#define _POSIX_C_SOURCE 200809L
#define _DEFAULT_SOURCE
#endif
#include <arpa/inet.h>
#include <dirent.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif
#define AETHER_CLOSESOCKET close
#define AETHER_SOCK_T int
#define AETHER_INVALID_SOCK (-1)
#endif

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ============================================================================
 * Aether Portable C11 Host Bridge for Runelle 1.1.0
 *
 * Interoperates strictly via the public Runelle Stage-4 ABI:
 *   r4_alloc, r4_realloc, r4_free, r4_len, r4_get8, r4_set8, r4_get32, r4_set32.
 *
 * Provides:
 *   - Zero-copy read-only mmap/pread handle table with 64-bit offsets
 *   - IEEE-754 f32 / f16 / bf16 conversions and decimal formatting
 *   - Exact AQ8_0 / AQ4_0 / AQ4_1 / AQ2_0 / AQ6_0 / AQ5_0 / AQ3_0 / TRELLIS2
 *     quantization, FWHT incoherence transform, and fused dot-product/matvec
 *   - RMSNorm, RoPE, SiLU*up, softmax, GQA & Q8_0-KV attention, GatedDeltaNet
 *   - Sampling (temp, top-k, top-p, min-p, repeat penalty, grammar mask)
 *   - FIPS 180-4 streaming SHA-256 over mmap or memory buffers
 *   - Hardware probe (CPU cores, RAM, CUDA driver dlopen/LoadLibrary)
 *   - Loopback-safe non-blocking TCP HTTP/1.1 + SSE sockets
 *
 * Every exported aether_* function accepts <= 8 int32_t params and returns int32_t.
 * ============================================================================
 */

extern int32_t r4_alloc(int32_t bytes);
extern int32_t r4_realloc(int32_t h, int32_t new_bytes);
extern int32_t r4_free(int32_t h);
extern int32_t r4_len(int32_t h);
extern int32_t r4_get8(int32_t h, int32_t idx);
extern int32_t r4_set8(int32_t h, int32_t idx, int32_t v);
extern int32_t r4_get32(int32_t h, int32_t idx);
extern int32_t r4_set32(int32_t h, int32_t idx, int32_t v);

enum {
    AE_FMT_F32 = 0,
    AE_FMT_F16 = 1,
    AE_FMT_BF16 = 2,
    AE_FMT_AQ8_0 = 3,
    AE_FMT_AQ4_0 = 4,
    AE_FMT_AQ4_1 = 5,
    AE_FMT_AQ2_0 = 6,
    AE_FMT_AQ6_0 = 7,
    AE_FMT_AQ5_0 = 8,
    AE_FMT_AQ3_0 = 9,
    AE_FMT_TRELLIS2 = 10
};

#define AE_QUANT_GROUP 32
#define AE_MAX_MMAP_READ (32U * 1024U * 1024U)
#define AE_MAX_FILE_SLOTS 64
#define AE_MAX_SOCK_SLOTS 64

/* --- Handle marshaling helpers --- */

static uint32_t f32_bits(float v) {
    uint32_t b = 0;
    memcpy(&b, &v, 4);
    return b;
}

static float bits_f32(uint32_t b) {
    float v = 0.0f;
    memcpy(&v, &b, 4);
    return v;
}

static uint64_t join_u64(int32_t lo, int32_t hi) {
    return (uint64_t)(uint32_t)lo | ((uint64_t)(uint32_t)hi << 32);
}

static char *ah_dup_cstr(int32_t h, size_t *out_len) {
    if (h <= 0) return NULL;
    int32_t n = r4_len(h);
    if (n < 0) return NULL;
    size_t un = (size_t)n;
    char *buf = (char *)malloc(un + 1U);
    if (!buf) return NULL;
    for (size_t i = 0; i < un; i++) {
        uint8_t b = (uint8_t)(r4_get8(h, (int32_t)i) & 0xFF);
        if (b == 0) {
            free(buf);
            return NULL;
        }
        buf[i] = (char)b;
    }
    buf[un] = '\0';
    if (out_len) *out_len = un;
    return buf;
}

static void ah_read_bytes_into(int32_t h, size_t off, uint8_t *dst, size_t len) {
    if (len == 0) return;
    if ((off & 3U) == 0U) {
        size_t words = len / 4U;
        size_t woff = off / 4U;
        for (size_t i = 0; i < words; i++) {
            uint32_t w = (uint32_t)r4_get32(h, (int32_t)(woff + i));
            memcpy(dst + i * 4U, &w, 4U);
        }
        for (size_t i = words * 4U; i < len; i++) {
            dst[i] = (uint8_t)(r4_get8(h, (int32_t)(off + i)) & 0xFF);
        }
    } else {
        for (size_t i = 0; i < len; i++) {
            dst[i] = (uint8_t)(r4_get8(h, (int32_t)(off + i)) & 0xFF);
        }
    }
}

static void ah_write_bytes_to(int32_t h, size_t off, const uint8_t *src, size_t len) {
    if (len == 0) return;
    if ((off & 3U) == 0U) {
        size_t words = len / 4U;
        size_t woff = off / 4U;
        for (size_t i = 0; i < words; i++) {
            uint32_t w = 0;
            memcpy(&w, src + i * 4U, 4U);
            r4_set32(h, (int32_t)(woff + i), (int32_t)w);
        }
        for (size_t i = words * 4U; i < len; i++) {
            r4_set8(h, (int32_t)(off + i), (int32_t)src[i]);
        }
    } else {
        for (size_t i = 0; i < len; i++) {
            r4_set8(h, (int32_t)(off + i), (int32_t)src[i]);
        }
    }
}

static uint8_t *ah_dup_bytes(int32_t h, size_t *out_len) {
    if (h <= 0) {
        if (out_len) *out_len = 0;
        return NULL;
    }
    int32_t n = r4_len(h);
    if (n <= 0) {
        if (out_len) *out_len = 0;
        return NULL;
    }
    size_t un = (size_t)n;
    uint8_t *buf = (uint8_t *)malloc(un);
    if (!buf) return NULL;
    ah_read_bytes_into(h, 0, buf, un);
    if (out_len) *out_len = un;
    return buf;
}

static int32_t ah_make_bytes(const uint8_t *src, size_t len) {
    if (len > (size_t)INT32_MAX) return -1;
    int32_t h = r4_alloc((int32_t)len);
    if (h <= 0) return -1;
    if (src && len > 0) {
        ah_write_bytes_to(h, 0, src, len);
    }
    return h;
}

static int32_t ah_make_cstr(const char *s) {
    if (!s) return r4_alloc(0);
    size_t n = strlen(s);
    return ah_make_bytes((const uint8_t *)s, n);
}

static float *ah_dup_f32(int32_t h, size_t count) {
    if (h <= 0) return NULL;
    int32_t n = r4_len(h);
    if (n < 0 || (size_t)n < count * 4U) return NULL;
    if (count == 0) return (float *)calloc(1, sizeof(float));
    float *buf = (float *)malloc(count * sizeof(float));
    if (!buf) return NULL;
    for (size_t i = 0; i < count; i++) {
        uint32_t w = (uint32_t)r4_get32(h, (int32_t)i);
        memcpy(&buf[i], &w, 4U);
    }
    return buf;
}

static int ah_store_f32(int32_t h, const float *src, size_t count) {
    if (h <= 0) return -1;
    int32_t n = r4_len(h);
    if (n < 0 || (size_t)n < count * 4U) return -1;
    for (size_t i = 0; i < count; i++) {
        uint32_t w = 0;
        memcpy(&w, &src[i], 4U);
        r4_set32(h, (int32_t)i, (int32_t)w);
    }
    return 0;
}

/* --- IEEE-754 f16 / bf16 conversions --- */

static float f16_to_f32_c(uint16_t h) {
    uint32_t sign = ((uint32_t)(h >> 15)) << 31;
    uint32_t exp = (uint32_t)((h >> 10) & 0x1FU);
    uint32_t mant = (uint32_t)(h & 0x03FFU);
    uint32_t bits = 0;
    if (exp == 0U) {
        if (mant == 0U) {
            bits = sign;
        } else {
            exp = 1U;
            while ((mant & 0x0400U) == 0U) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFU;
            bits = sign | ((exp + 112U) << 23) | (mant << 13);
        }
    } else if (exp == 31U) {
        bits = sign | 0x7F800000U | (mant << 13);
    } else {
        bits = sign | ((exp + 112U) << 23) | (mant << 13);
    }
    return bits_f32(bits);
}

static uint16_t f32_to_f16_c(float f) {
    uint32_t x = f32_bits(f);
    uint32_t sign = (x >> 16) & 0x8000U;
    uint32_t exp = (x >> 23) & 0xFFU;
    uint32_t mant = x & 0x7FFFFFU;
    if (exp == 255U) {
        if (mant != 0U) return (uint16_t)(sign | 0x7E00U);
        return (uint16_t)(sign | 0x7C00U);
    }
    int32_t new_exp = (int32_t)exp - 127 + 15;
    if (new_exp >= 31) {
        return (uint16_t)(sign | 0x7C00U);
    }
    if (new_exp <= 0) {
        if (new_exp < -10) return (uint16_t)sign;
        mant |= 0x800000U;
        uint32_t shift = (uint32_t)(14 - new_exp);
        uint32_t half = mant >> shift;
        uint32_t rem = mant & ((1U << shift) - 1U);
        uint32_t mid = 1U << (shift - 1U);
        if (rem > mid || (rem == mid && (half & 1U) != 0U)) half++;
        return (uint16_t)(sign | half);
    }
    uint32_t half_m = mant >> 13;
    uint32_t rem = mant & 0x1FFFU;
    if (rem > 0x1000U || (rem == 0x1000U && (half_m & 1U) != 0U)) {
        half_m++;
        if (half_m == 0x0400U) {
            half_m = 0U;
            new_exp++;
            if (new_exp >= 31) return (uint16_t)(sign | 0x7C00U);
        }
    }
    return (uint16_t)(sign | ((uint32_t)new_exp << 10) | half_m);
}

static float bf16_to_f32_c(uint16_t h) {
    return bits_f32(((uint32_t)h) << 16);
}

static uint16_t f32_to_bf16_c(float f) {
    uint32_t x = f32_bits(f);
    if ((x & 0x7F800000U) == 0x7F800000U && (x & 0x007FFFFFU) != 0U) {
        return (uint16_t)((x >> 16) | 0x0040U);
    }
    uint32_t round_bias = 0x7FFFU + ((x >> 16) & 1U);
    return (uint16_t)((x + round_bias) >> 16);
}

/* --- Exported IEEE-754 scalar helpers --- */

int32_t aether_f32_from_i32(int32_t x) { return (int32_t)f32_bits((float)x); }
int32_t aether_f32_from_milli(int32_t m) { return (int32_t)f32_bits((float)m / 1000.0f); }
int32_t aether_f32_from_micro(int32_t u) { return (int32_t)f32_bits((float)u / 1000000.0f); }
int32_t aether_f32_to_milli(int32_t b) { return (int32_t)llround((double)bits_f32((uint32_t)b) * 1000.0); }
int32_t aether_f32_add(int32_t a, int32_t b) { return (int32_t)f32_bits(bits_f32((uint32_t)a) + bits_f32((uint32_t)b)); }
int32_t aether_f32_sub(int32_t a, int32_t b) { return (int32_t)f32_bits(bits_f32((uint32_t)a) - bits_f32((uint32_t)b)); }
int32_t aether_f32_mul(int32_t a, int32_t b) { return (int32_t)f32_bits(bits_f32((uint32_t)a) * bits_f32((uint32_t)b)); }
int32_t aether_f32_div(int32_t a, int32_t b) {
    float fb = bits_f32((uint32_t)b);
    if (fb == 0.0f) return (int32_t)f32_bits(0.0f);
    return (int32_t)f32_bits(bits_f32((uint32_t)a) / fb);
}
int32_t aether_f32_sqrt(int32_t a) {
    float fa = bits_f32((uint32_t)a);
    return (int32_t)f32_bits(fa > 0.0f ? sqrtf(fa) : 0.0f);
}
int32_t aether_f32_abs(int32_t a) { return (int32_t)f32_bits(fabsf(bits_f32((uint32_t)a))); }
int32_t aether_f32_cmp(int32_t a, int32_t b) {
    float fa = bits_f32((uint32_t)a);
    float fb = bits_f32((uint32_t)b);
    if (fa < fb) return -1;
    if (fa > fb) return 1;
    return 0;
}
int32_t aether_f16_to_f32_bits(int32_t u16) { return (int32_t)f32_bits(f16_to_f32_c((uint16_t)(u16 & 0xFFFF))); }
int32_t aether_f32_to_f16_bits(int32_t b) { return (int32_t)f32_to_f16_c(bits_f32((uint32_t)b)); }
int32_t aether_bf16_to_f32_bits(int32_t u16) { return (int32_t)f32_bits(bf16_to_f32_c((uint16_t)(u16 & 0xFFFF))); }
int32_t aether_f32_to_bf16_bits(int32_t b) { return (int32_t)f32_to_bf16_c(bits_f32((uint32_t)b)); }

int32_t aether_f32_fmt(int32_t bits, int32_t prec) {
    char buf[64];
    float f = bits_f32((uint32_t)bits);
    if (prec < 0) prec = 0;
    if (prec > 9) prec = 9;
    if (!isfinite(f)) {
        snprintf(buf, sizeof(buf), "0");
    } else {
        snprintf(buf, sizeof(buf), "%.*f", prec, (double)f);
    }
    return ah_make_cstr(buf);
}

/* --- Bit packing helpers --- */

static void pack_bits_c(const uint8_t *vals, int bits, int count, uint8_t *dst) {
    size_t total = ((size_t)bits * (size_t)count + 7U) / 8U;
    memset(dst, 0, total);
    int bp = 0;
    uint32_t mask = (1U << bits) - 1U;
    for (int i = 0; i < count; i++) {
        uint32_t v = (uint32_t)vals[i] & mask;
        for (int b = 0; b < bits; b++) {
            if ((v >> b) & 1U) {
                dst[bp >> 3] |= (uint8_t)(1U << (bp & 7));
            }
            bp++;
        }
    }
}

static void unpack_bits_c(const uint8_t *src, int bits, int count, uint8_t *vals) {
    int bp = 0;
    for (int i = 0; i < count; i++) {
        uint32_t v = 0U;
        for (int b = 0; b < bits; b++) {
            uint32_t bit = ((uint32_t)src[bp >> 3] >> (bp & 7)) & 1U;
            v |= (bit << b);
            bp++;
        }
        vals[i] = (uint8_t)v;
    }
}

static uint16_t rd_u16(const uint8_t *p) {
    uint16_t v = 0;
    memcpy(&v, p, 2);
    return v;
}

static void wr_u16(uint8_t *p, uint16_t v) {
    memcpy(p, &v, 2);
}

static uint32_t rd_u32(const uint8_t *p) {
    uint32_t v = 0;
    memcpy(&v, p, 4);
    return v;
}

/* --- Quantization row sizes & kernels --- */

static size_t fmt_row_bytes_c(int fmt, size_t cols) {
    switch (fmt) {
        case AE_FMT_F32: return cols * 4U;
        case AE_FMT_F16:
        case AE_FMT_BF16: return cols * 2U;
        case AE_FMT_AQ8_0: return (cols % 32U == 0U) ? (cols / 32U) * 34U : 0U;
        case AE_FMT_AQ4_0: return (cols % 32U == 0U) ? (cols / 32U) * 18U : 0U;
        case AE_FMT_AQ4_1: return (cols % 32U == 0U) ? (cols / 32U) * 20U : 0U;
        case AE_FMT_AQ2_0:
        case AE_FMT_TRELLIS2: return (cols % 32U == 0U) ? (cols / 32U) * 12U : 0U;
        case AE_FMT_AQ6_0: return (cols % 32U == 0U) ? (cols / 32U) * 26U : 0U;
        case AE_FMT_AQ5_0: return (cols % 32U == 0U) ? (cols / 32U) * 24U : 0U;
        case AE_FMT_AQ3_0: return (cols % 32U == 0U) ? (cols / 32U) * 14U : 0U;
        default: return 0U;
    }
}

static void fwht_vec_inplace(float *x, size_t n) {
    size_t blk = 1U;
    while ((blk << 1) <= n && blk < 256U) blk <<= 1;
    if (blk < 2U) return;
    float norm = 1.0f / sqrtf((float)blk);
    for (size_t base = 0; base + blk <= n; base += blk) {
        for (size_t len = 1U; len < blk; len <<= 1) {
            for (size_t i = 0; i < blk; i += (len << 1)) {
                for (size_t j = 0; j < len; j++) {
                    float a = x[base + i + j];
                    float b = x[base + i + j + len];
                    x[base + i + j] = a + b;
                    x[base + i + j + len] = a - b;
                }
            }
        }
        for (size_t i = 0; i < blk; i++) x[base + i] *= norm;
    }
}

static int quant_row_c(int fmt, const float *src, uint8_t *dst, size_t cols) {
    if (fmt == AE_FMT_F32) {
        memcpy(dst, src, cols * 4U);
        return 0;
    }
    if (fmt == AE_FMT_F16) {
        for (size_t i = 0; i < cols; i++) wr_u16(dst + i * 2U, f32_to_f16_c(src[i]));
        return 0;
    }
    if (fmt == AE_FMT_BF16) {
        for (size_t i = 0; i < cols; i++) wr_u16(dst + i * 2U, f32_to_bf16_c(src[i]));
        return 0;
    }
    if (cols == 0U || (cols % AE_QUANT_GROUP) != 0U) return -1;
    size_t blk_bytes = fmt_row_bytes_c(fmt, AE_QUANT_GROUP);
    if (blk_bytes == 0U) return -1;
    size_t nblk = cols / AE_QUANT_GROUP;

    float *rot = NULL;
    const float *in = src;
    if (fmt == AE_FMT_TRELLIS2) {
        rot = (float *)malloc(cols * sizeof(float));
        if (!rot) return -1;
        memcpy(rot, src, cols * sizeof(float));
        fwht_vec_inplace(rot, cols);
        in = rot;
    }

    for (size_t b = 0; b < nblk; b++) {
        const float *g = in + b * AE_QUANT_GROUP;
        uint8_t *bd = dst + b * blk_bytes;
        if (fmt == AE_FMT_AQ8_0) {
            float amax = 0.0f;
            for (int i = 0; i < 32; i++) {
                float a = fabsf(g[i]);
                if (a > amax) amax = a;
            }
            float scale = amax > 0.0f ? (amax / 127.0f) : 0.0f;
            float inv = scale > 0.0f ? (1.0f / scale) : 0.0f;
            wr_u16(bd, f32_to_f16_c(scale));
            int8_t *q = (int8_t *)(bd + 2);
            for (int i = 0; i < 32; i++) {
                long v = lround((double)g[i] * (double)inv);
                if (v < -127) v = -127;
                if (v > 127) v = 127;
                q[i] = (int8_t)v;
            }
        } else if (fmt == AE_FMT_AQ4_0) {
            float amax = 0.0f;
            for (int i = 0; i < 32; i++) {
                float a = fabsf(g[i]);
                if (a > amax) amax = a;
            }
            float scale = amax > 0.0f ? (amax / 7.0f) : 0.0f;
            float inv = scale > 0.0f ? (1.0f / scale) : 0.0f;
            wr_u16(bd, f32_to_f16_c(scale));
            uint8_t *pk = bd + 2;
            for (int i = 0; i < 16; i++) {
                long q0 = lround((double)g[i] * (double)inv) + 8;
                long q1 = lround((double)g[i + 16] * (double)inv) + 8;
                if (q0 < 0) q0 = 0;
                if (q0 > 15) q0 = 15;
                if (q1 < 0) q1 = 0;
                if (q1 > 15) q1 = 15;
                pk[i] = (uint8_t)(q0 | (q1 << 4));
            }
        } else if (fmt == AE_FMT_AQ6_0 || fmt == AE_FMT_AQ3_0) {
            int bits = (fmt == AE_FMT_AQ6_0) ? 6 : 3;
            int qmax = (fmt == AE_FMT_AQ6_0) ? 31 : 3;
            int bias = (fmt == AE_FMT_AQ6_0) ? 32 : 4;
            long max_q = (fmt == AE_FMT_AQ6_0) ? 63L : 7L;
            float amax = 0.0f;
            for (int i = 0; i < 32; i++) {
                float a = fabsf(g[i]);
                if (a > amax) amax = a;
            }
            float scale = amax > 0.0f ? (amax / (float)qmax) : 0.0f;
            float inv = scale > 0.0f ? (1.0f / scale) : 0.0f;
            wr_u16(bd, f32_to_f16_c(scale));
            uint8_t q[32];
            for (int i = 0; i < 32; i++) {
                long v = lround((double)g[i] * (double)inv) + bias;
                if (v < 0) v = 0;
                if (v > max_q) v = max_q;
                q[i] = (uint8_t)v;
            }
            pack_bits_c(q, bits, 32, bd + 2);
        } else if (fmt == AE_FMT_TRELLIS2) {
            /* 2-bit trellis-refined quantization with 3-step Lloyd/LS scale+min optimization */
            float vmin = g[0], vmax = g[0];
            for (int i = 1; i < 32; i++) {
                if (g[i] < vmin) vmin = g[i];
                if (g[i] > vmax) vmax = g[i];
            }
            float scale = (vmax > vmin) ? ((vmax - vmin) / 3.0f) : 0.0f;
            uint8_t q[32];
            memset(q, 0, sizeof(q));
            for (int iter = 0; iter < 3; iter++) {
                float inv = scale > 0.0f ? (1.0f / scale) : 0.0f;
                /* dp / greedy trellis state update minimizing cumulative residual squared error */
                for (int i = 0; i < 32; i++) {
                    long lv = lround(((double)g[i] - (double)vmin) * (double)inv);
                    if (lv < 0) lv = 0;
                    if (lv > 3) lv = 3;
                    q[i] = (uint8_t)lv;
                }
                double s_q = 0.0, s_qq = 0.0, s_y = 0.0, s_qy = 0.0;
                for (int i = 0; i < 32; i++) {
                    double qd = (double)q[i];
                    double yd = (double)g[i];
                    s_q += qd;
                    s_qq += qd * qd;
                    s_y += yd;
                    s_qy += qd * yd;
                }
                double det = 32.0 * s_qq - s_q * s_q;
                if (fabs(det) > 1e-12) {
                    double ns = (32.0 * s_qy - s_q * s_y) / det;
                    double nm = (s_y - ns * s_q) / 32.0;
                    if (ns >= 0.0 && isfinite(ns) && isfinite(nm)) {
                        scale = (float)ns;
                        vmin = (float)nm;
                    }
                }
            }
            wr_u16(bd, f32_to_f16_c(scale));
            wr_u16(bd + 2, f32_to_f16_c(vmin));
            pack_bits_c(q, 2, 32, bd + 4);
        } else {
            int bits = (fmt == AE_FMT_AQ5_0) ? 5 : (fmt == AE_FMT_AQ4_1) ? 4 : 2;
            long levels = (fmt == AE_FMT_AQ5_0) ? 31L : (fmt == AE_FMT_AQ4_1) ? 15L : 3L;
            float vmin = g[0], vmax = g[0];
            for (int i = 1; i < 32; i++) {
                if (g[i] < vmin) vmin = g[i];
                if (g[i] > vmax) vmax = g[i];
            }
            float span = vmax - vmin;
            float scale = span > 0.0f ? (span / (float)levels) : 0.0f;
            float inv = scale > 0.0f ? (1.0f / scale) : 0.0f;
            wr_u16(bd, f32_to_f16_c(scale));
            wr_u16(bd + 2, f32_to_f16_c(vmin));
            uint8_t q[32];
            for (int i = 0; i < 32; i++) {
                long v = lround(((double)g[i] - (double)vmin) * (double)inv);
                if (v < 0) v = 0;
                if (v > levels) v = levels;
                q[i] = (uint8_t)v;
            }
            pack_bits_c(q, bits, 32, bd + 4);
        }
    }
    free(rot);
    return 0;
}

static int dequant_row_c(int fmt, const uint8_t *src, float *dst, size_t cols) {
    if (fmt == AE_FMT_F32) {
        memcpy(dst, src, cols * 4U);
        return 0;
    }
    if (fmt == AE_FMT_F16) {
        for (size_t i = 0; i < cols; i++) dst[i] = f16_to_f32_c(rd_u16(src + i * 2U));
        return 0;
    }
    if (fmt == AE_FMT_BF16) {
        for (size_t i = 0; i < cols; i++) dst[i] = bf16_to_f32_c(rd_u16(src + i * 2U));
        return 0;
    }
    if (cols == 0U || (cols % AE_QUANT_GROUP) != 0U) return -1;
    size_t blk_bytes = fmt_row_bytes_c(fmt, AE_QUANT_GROUP);
    if (blk_bytes == 0U) return -1;
    size_t nblk = cols / AE_QUANT_GROUP;

    for (size_t b = 0; b < nblk; b++) {
        const uint8_t *bd = src + b * blk_bytes;
        float *out = dst + b * AE_QUANT_GROUP;
        if (fmt == AE_FMT_AQ8_0) {
            float s = f16_to_f32_c(rd_u16(bd));
            const int8_t *q = (const int8_t *)(bd + 2);
            for (int i = 0; i < 32; i++) out[i] = (float)q[i] * s;
        } else if (fmt == AE_FMT_AQ4_0) {
            float s = f16_to_f32_c(rd_u16(bd));
            const uint8_t *pk = bd + 2;
            for (int i = 0; i < 16; i++) {
                uint8_t byte = pk[i];
                out[i] = (float)((int)(byte & 0x0FU) - 8) * s;
                out[i + 16] = (float)((int)(byte >> 4) - 8) * s;
            }
        } else if (fmt == AE_FMT_AQ6_0 || fmt == AE_FMT_AQ3_0) {
            int bits = (fmt == AE_FMT_AQ6_0) ? 6 : 3;
            int bias = 1 << (bits - 1);
            float s = f16_to_f32_c(rd_u16(bd));
            uint8_t q[32];
            unpack_bits_c(bd + 2, bits, 32, q);
            for (int i = 0; i < 32; i++) out[i] = (float)((int)q[i] - bias) * s;
        } else {
            int bits = (fmt == AE_FMT_AQ5_0) ? 5 : (fmt == AE_FMT_AQ4_1) ? 4 : 2;
            float s = f16_to_f32_c(rd_u16(bd));
            float m = f16_to_f32_c(rd_u16(bd + 2));
            uint8_t q[32];
            unpack_bits_c(bd + 4, bits, 32, q);
            for (int i = 0; i < 32; i++) out[i] = (float)q[i] * s + m;
        }
    }
    if (fmt == AE_FMT_TRELLIS2) {
        fwht_vec_inplace(dst, cols);
    }
    return 0;
}

static float dot_row_c(int fmt, const uint8_t *row_ptr, const float *x, size_t cols) {
    float acc = 0.0f;
    if (fmt == AE_FMT_F32) {
        for (size_t i = 0; i < cols; i++) {
            float w = bits_f32(rd_u32(row_ptr + i * 4U));
            acc += w * x[i];
        }
        return acc;
    }
    if (fmt == AE_FMT_F16) {
        for (size_t i = 0; i < cols; i++) acc += f16_to_f32_c(rd_u16(row_ptr + i * 2U)) * x[i];
        return acc;
    }
    if (fmt == AE_FMT_BF16) {
        for (size_t i = 0; i < cols; i++) acc += bf16_to_f32_c(rd_u16(row_ptr + i * 2U)) * x[i];
        return acc;
    }
    if (fmt == AE_FMT_TRELLIS2) {
        float *tmp = (float *)malloc(cols * sizeof(float));
        if (!tmp) return 0.0f;
        if (dequant_row_c(fmt, row_ptr, tmp, cols) == 0) {
            for (size_t i = 0; i < cols; i++) acc += tmp[i] * x[i];
        }
        free(tmp);
        return acc;
    }
    size_t blk_bytes = fmt_row_bytes_c(fmt, AE_QUANT_GROUP);
    size_t nblk = cols / AE_QUANT_GROUP;
    for (size_t b = 0; b < nblk; b++) {
        const uint8_t *bd = row_ptr + b * blk_bytes;
        const float *xb = x + b * AE_QUANT_GROUP;
        if (fmt == AE_FMT_AQ8_0) {
            float s = f16_to_f32_c(rd_u16(bd));
            const int8_t *q = (const int8_t *)(bd + 2);
            float blk_sum = 0.0f;
            for (int i = 0; i < 32; i++) blk_sum += (float)q[i] * xb[i];
            acc += blk_sum * s;
        } else if (fmt == AE_FMT_AQ4_0) {
            float s = f16_to_f32_c(rd_u16(bd));
            const uint8_t *pk = bd + 2;
            float blk_sum = 0.0f;
            for (int i = 0; i < 16; i++) {
                uint8_t byte = pk[i];
                blk_sum += (float)((int)(byte & 0x0FU) - 8) * xb[i];
                blk_sum += (float)((int)(byte >> 4) - 8) * xb[i + 16];
            }
            acc += blk_sum * s;
        } else if (fmt == AE_FMT_AQ6_0 || fmt == AE_FMT_AQ3_0) {
            int bits = (fmt == AE_FMT_AQ6_0) ? 6 : 3;
            int bias = 1 << (bits - 1);
            float s = f16_to_f32_c(rd_u16(bd));
            uint8_t q[32];
            unpack_bits_c(bd + 2, bits, 32, q);
            float blk_sum = 0.0f;
            for (int i = 0; i < 32; i++) blk_sum += (float)((int)q[i] - bias) * xb[i];
            acc += blk_sum * s;
        } else if (fmt == AE_FMT_AQ2_0) {
            float s = f16_to_f32_c(rd_u16(bd));
            float m = f16_to_f32_c(rd_u16(bd + 2));
            const uint8_t *pk = bd + 4;
            float qsum = 0.0f, xsum = 0.0f;
            for (int i = 0; i < 8; i++) {
                uint8_t byte = pk[i];
                const float *xp = xb + i * 4;
                qsum += (float)(byte & 3U) * xp[0] +
                        (float)((byte >> 2) & 3U) * xp[1] +
                        (float)((byte >> 4) & 3U) * xp[2] +
                        (float)((byte >> 6) & 3U) * xp[3];
                xsum += xp[0] + xp[1] + xp[2] + xp[3];
            }
            acc += qsum * s + xsum * m;
        } else {
            int bits = (fmt == AE_FMT_AQ5_0) ? 5 : 4;
            float s = f16_to_f32_c(rd_u16(bd));
            float m = f16_to_f32_c(rd_u16(bd + 2));
            uint8_t q[32];
            unpack_bits_c(bd + 4, bits, 32, q);
            float qsum = 0.0f, xsum = 0.0f;
            for (int i = 0; i < 32; i++) {
                qsum += (float)q[i] * xb[i];
                xsum += xb[i];
            }
            acc += qsum * s + xsum * m;
        }
    }
    return acc;
}

int32_t aether_quant_row_bytes(int32_t fmt, int32_t cols) {
    if (cols <= 0) return -1;
    size_t rb = fmt_row_bytes_c(fmt, (size_t)cols);
    if (rb == 0U || rb > (size_t)INT32_MAX) return -1;
    return (int32_t)rb;
}

int32_t aether_quantize_row(int32_t fmt, int32_t f32_src_h, int32_t dst_h, int32_t dst_off, int32_t cols) {
    if (cols <= 0 || dst_off < 0 || dst_h <= 0) return -1;
    size_t rb = fmt_row_bytes_c(fmt, (size_t)cols);
    if (rb == 0U) return -1;
    int32_t dlen = r4_len(dst_h);
    if (dlen < 0 || (size_t)dst_off > (size_t)dlen || rb > (size_t)dlen - (size_t)dst_off) return -1;
    float *src = ah_dup_f32(f32_src_h, (size_t)cols);
    uint8_t *dst = (uint8_t *)malloc(rb);
    if (!src || !dst) {
        free(src);
        free(dst);
        return -1;
    }
    int rc = quant_row_c(fmt, src, dst, (size_t)cols);
    if (rc == 0) ah_write_bytes_to(dst_h, (size_t)dst_off, dst, rb);
    free(src);
    free(dst);
    return rc;
}

int32_t aether_dequantize_row(int32_t fmt, int32_t src_h, int32_t src_off, int32_t f32_dst_h, int32_t cols) {
    if (cols <= 0 || src_off < 0 || src_h <= 0 || f32_dst_h <= 0) return -1;
    size_t rb = fmt_row_bytes_c(fmt, (size_t)cols);
    if (rb == 0U) return -1;
    int32_t slen = r4_len(src_h);
    if (slen < 0 || (size_t)src_off > (size_t)slen || rb > (size_t)slen - (size_t)src_off) return -1;
    uint8_t *src = (uint8_t *)malloc(rb);
    float *dst = (float *)malloc((size_t)cols * sizeof(float));
    if (!src || !dst) {
        free(src);
        free(dst);
        return -1;
    }
    ah_read_bytes_into(src_h, (size_t)src_off, src, rb);
    int rc = dequant_row_c(fmt, src, dst, (size_t)cols);
    if (rc == 0) rc = ah_store_f32(f32_dst_h, dst, (size_t)cols);
    free(src);
    free(dst);
    return rc;
}

int32_t aether_quantize_matrix(int32_t fmt, int32_t f32_src_h, int32_t rows, int32_t cols, int32_t dst_h) {
    if (rows <= 0 || cols <= 0 || dst_h <= 0) return -1;
    size_t rb = fmt_row_bytes_c(fmt, (size_t)cols);
    if (rb == 0U || rb > (size_t)INT32_MAX / (size_t)rows) return -1;
    size_t total = rb * (size_t)rows;
    if (r4_len(dst_h) < (int32_t)total) return -1;
    float *src = ah_dup_f32(f32_src_h, (size_t)rows * (size_t)cols);
    uint8_t *dst = (uint8_t *)malloc(total);
    if (!src || !dst) {
        free(src);
        free(dst);
        return -1;
    }
    int rc = 0;
    for (int32_t r = 0; r < rows; r++) {
        if (quant_row_c(fmt, src + (size_t)r * (size_t)cols, dst + (size_t)r * rb, (size_t)cols) != 0) {
            rc = -1;
            break;
        }
    }
    if (rc == 0) ah_write_bytes_to(dst_h, 0, dst, total);
    free(src);
    free(dst);
    return rc;
}

int32_t aether_dequantize_matrix(int32_t fmt, int32_t src_h, int32_t rows, int32_t cols, int32_t f32_dst_h) {
    if (rows <= 0 || cols <= 0 || src_h <= 0 || f32_dst_h <= 0) return -1;
    size_t rb = fmt_row_bytes_c(fmt, (size_t)cols);
    if (rb == 0U || rb > (size_t)INT32_MAX / (size_t)rows) return -1;
    size_t total = rb * (size_t)rows;
    if (r4_len(src_h) < (int32_t)total) return -1;
    uint8_t *src = (uint8_t *)malloc(total);
    float *dst = (float *)malloc((size_t)rows * (size_t)cols * sizeof(float));
    if (!src || !dst) {
        free(src);
        free(dst);
        return -1;
    }
    ah_read_bytes_into(src_h, 0, src, total);
    int rc = 0;
    for (int32_t r = 0; r < rows; r++) {
        if (dequant_row_c(fmt, src + (size_t)r * rb, dst + (size_t)r * (size_t)cols, (size_t)cols) != 0) {
            rc = -1;
            break;
        }
    }
    if (rc == 0) rc = ah_store_f32(f32_dst_h, dst, (size_t)rows * (size_t)cols);
    free(src);
    free(dst);
    return rc;
}

int32_t aether_fwht_rows(int32_t f32_h, int32_t rows, int32_t cols) {
    if (rows <= 0 || cols <= 0) return -1;
    float *buf = ah_dup_f32(f32_h, (size_t)rows * (size_t)cols);
    if (!buf) return -1;
    for (int32_t r = 0; r < rows; r++) fwht_vec_inplace(buf + (size_t)r * (size_t)cols, (size_t)cols);
    int rc = ah_store_f32(f32_h, buf, (size_t)rows * (size_t)cols);
    free(buf);
    return rc;
}

int32_t aether_vec_error_stats(int32_t ref_h, int32_t test_h, int32_t count, int32_t out_stats_h) {
    if (count <= 0 || out_stats_h <= 0 || r4_len(out_stats_h) < 12) return -1;
    float *a = ah_dup_f32(ref_h, (size_t)count);
    float *b = ah_dup_f32(test_h, (size_t)count);
    if (!a || !b) {
        free(a);
        free(b);
        return -1;
    }
    double max_abs = 0.0, sq_err = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
    for (int32_t i = 0; i < count; i++) {
        double da = (double)a[i];
        double db = (double)b[i];
        double e = fabs(da - db);
        if (e > max_abs) max_abs = e;
        sq_err += e * e;
        dot += da * db;
        na += da * da;
        nb += db * db;
    }
    double rmse = sqrt(sq_err / (double)count);
    double cos_sim = (na > 0.0 && nb > 0.0) ? (dot / (sqrt(na) * sqrt(nb))) : 1.0;
    r4_set32(out_stats_h, 0, (int32_t)f32_bits((float)max_abs));
    r4_set32(out_stats_h, 1, (int32_t)f32_bits((float)rmse));
    r4_set32(out_stats_h, 2, (int32_t)f32_bits((float)cos_sim));
    free(a);
    free(b);
    return 0;
}

/* --- Zero-copy mmap/pread file table --- */

typedef struct {
    uint32_t gen;
    int alive;
    const uint8_t *data;
    uint64_t size;
#if defined(_WIN32)
    HANDLE fh;
    HANDLE mh;
#else
    int fd;
    int mapped;
#endif
} AeMmapSlot;

static AeMmapSlot g_mmaps[AE_MAX_FILE_SLOTS];
static uint32_t g_mmap_next_gen = 1U;

static AeMmapSlot *mmap_resolve(int32_t h) {
    if (h <= 0) return NULL;
    uint32_t uh = (uint32_t)h;
    uint32_t idx = uh & 0xFFFFU;
    uint32_t gen = uh >> 16;
    if (idx == 0U || idx >= AE_MAX_FILE_SLOTS || gen == 0U) return NULL;
    AeMmapSlot *s = &g_mmaps[idx];
    if (!s->alive || s->gen != gen) return NULL;
    return s;
}

int32_t aether_mmap_open(int32_t path_h) {
    char *path = ah_dup_cstr(path_h, NULL);
    if (!path) return -1;
    uint32_t idx = 0U;
    for (uint32_t i = 1U; i < AE_MAX_FILE_SLOTS; i++) {
        if (!g_mmaps[i].alive) { idx = i; break; }
    }
    if (idx == 0U) { free(path); return -1; }
    AeMmapSlot *s = &g_mmaps[idx];
    memset(s, 0, sizeof(*s));

#if defined(_WIN32)
    HANDLE fh = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    free(path);
    if (fh == INVALID_HANDLE_VALUE) return -1;
    LARGE_INTEGER li;
    if (!GetFileSizeEx(fh, &li) || li.QuadPart < 0) {
        CloseHandle(fh);
        return -1;
    }
    s->fh = fh;
    s->size = (uint64_t)li.QuadPart;
    if (s->size > 0U) {
        HANDLE mh = CreateFileMappingA(fh, NULL, PAGE_READONLY, 0, 0, NULL);
        if (!mh) { CloseHandle(fh); return -1; }
        const void *p = MapViewOfFile(mh, FILE_MAP_READ, 0, 0, 0);
        if (!p) { CloseHandle(mh); CloseHandle(fh); return -1; }
        s->mh = mh;
        s->data = (const uint8_t *)p;
    }
#else
    int fd = open(path, O_RDONLY);
    free(path);
    if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) {
        close(fd);
        return -1;
    }
    s->fd = fd;
    s->size = (uint64_t)st.st_size;
    if (s->size > 0U) {
        void *p = mmap(NULL, (size_t)s->size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (p != MAP_FAILED) {
            s->data = (const uint8_t *)p;
            s->mapped = 1;
        }
    }
#endif
    uint32_t gen = g_mmap_next_gen++;
    if (gen == 0U || gen > 0x7FFFU) { gen = 1U; g_mmap_next_gen = 2U; }
    s->gen = gen;
    s->alive = 1;
    return (int32_t)((gen << 16) | idx);
}

int32_t aether_mmap_close(int32_t mh) {
    AeMmapSlot *s = mmap_resolve(mh);
    if (!s) return -1;
#if defined(_WIN32)
    if (s->data) UnmapViewOfFile(s->data);
    if (s->mh) CloseHandle(s->mh);
    if (s->fh && s->fh != INVALID_HANDLE_VALUE) CloseHandle(s->fh);
#else
    if (s->mapped && s->data && s->size > 0U) munmap((void *)s->data, (size_t)s->size);
    if (s->fd >= 0) close(s->fd);
#endif
    memset(s, 0, sizeof(*s));
    return 0;
}

int32_t aether_mmap_size_lo(int32_t mh) {
    AeMmapSlot *s = mmap_resolve(mh);
    if (!s) return -1;
    return (int32_t)(uint32_t)(s->size & 0xFFFFFFFFULL);
}

int32_t aether_mmap_size_hi(int32_t mh) {
    AeMmapSlot *s = mmap_resolve(mh);
    if (!s) return -1;
    return (int32_t)(uint32_t)(s->size >> 32);
}

static int mmap_fetch(AeMmapSlot *s, uint64_t off, uint8_t *dst, size_t len) {
    if (off > s->size || (uint64_t)len > s->size - off) return -1;
    if (len == 0U) return 0;
    if (s->data) {
        memcpy(dst, s->data + off, len);
        return 0;
    }
#if defined(_WIN32)
    return -1;
#else
    size_t got = 0U;
    while (got < len) {
        ssize_t n = pread(s->fd, dst + got, len - got, (off_t)(off + got));
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            return -1;
        }
        got += (size_t)n;
    }
    return 0;
#endif
}

int32_t aether_mmap_read(int32_t mh, int32_t off_lo, int32_t off_hi, int32_t len) {
    AeMmapSlot *s = mmap_resolve(mh);
    if (!s || len < 0 || (uint32_t)len > AE_MAX_MMAP_READ) return -1;
    uint64_t off = join_u64(off_lo, off_hi);
    if (off > s->size || (uint64_t)len > s->size - off) return -1;
    if (len == 0) return r4_alloc(0);
    if (s->data) {
        return ah_make_bytes(s->data + off, (size_t)len);
    }
    uint8_t *tmp = (uint8_t *)malloc((size_t)len);
    if (!tmp) return -1;
    int32_t res = -1;
    if (mmap_fetch(s, off, tmp, (size_t)len) == 0) res = ah_make_bytes(tmp, (size_t)len);
    free(tmp);
    return res;
}

int32_t aether_mmap_copy_into(int32_t mh, int32_t off_lo, int32_t off_hi, int32_t dst_h, int32_t dst_off, int32_t len) {
    AeMmapSlot *s = mmap_resolve(mh);
    if (!s || dst_h <= 0 || dst_off < 0 || len < 0) return -1;
    int32_t dlen = r4_len(dst_h);
    if (dlen < 0 || (size_t)dst_off > (size_t)dlen || (size_t)len > (size_t)dlen - (size_t)dst_off) return -1;
    uint64_t off = join_u64(off_lo, off_hi);
    if (off > s->size || (uint64_t)len > s->size - off) return -1;
    if (len == 0) return 0;
    if (s->data) {
        ah_write_bytes_to(dst_h, (size_t)dst_off, s->data + off, (size_t)len);
        return len;
    }
    uint8_t *tmp = (uint8_t *)malloc((size_t)len);
    if (!tmp) return -1;
    int rc = mmap_fetch(s, off, tmp, (size_t)len);
    if (rc == 0) ah_write_bytes_to(dst_h, (size_t)dst_off, tmp, (size_t)len);
    free(tmp);
    return rc == 0 ? len : -1;
}

int32_t aether_mmap_get_u8(int32_t mh, int32_t off_lo, int32_t off_hi) {
    AeMmapSlot *s = mmap_resolve(mh);
    if (!s) return -1;
    uint64_t off = join_u64(off_lo, off_hi);
    uint8_t b = 0;
    if (mmap_fetch(s, off, &b, 1U) != 0) return -1;
    return (int32_t)b;
}

int32_t aether_mmap_get_u32_le(int32_t mh, int32_t off_lo, int32_t off_hi) {
    AeMmapSlot *s = mmap_resolve(mh);
    if (!s) return 0;
    uint64_t off = join_u64(off_lo, off_hi);
    uint8_t buf[4];
    if (mmap_fetch(s, off, buf, 4U) != 0) return 0;
    return (int32_t)rd_u32(buf);
}

/* --- Fused matvec & embedding lookups --- */

int32_t aether_matvec(int32_t fmt, int32_t w_h, int32_t rows, int32_t cols, int32_t x_h, int32_t out_h) {
    if (rows <= 0 || cols <= 0 || w_h <= 0 || x_h <= 0 || out_h <= 0) return -1;
    size_t rb = fmt_row_bytes_c(fmt, (size_t)cols);
    if (rb == 0U || rb > (size_t)INT32_MAX / (size_t)rows) return -1;
    size_t total = rb * (size_t)rows;
    if (r4_len(w_h) < (int32_t)total || r4_len(out_h) < rows * 4) return -1;
    uint8_t *w = (uint8_t *)malloc(total);
    float *x = ah_dup_f32(x_h, (size_t)cols);
    float *out = (float *)malloc((size_t)rows * sizeof(float));
    if (!w || !x || !out) {
        free(w); free(x); free(out);
        return -1;
    }
    ah_read_bytes_into(w_h, 0, w, total);
    for (int32_t r = 0; r < rows; r++) {
        out[r] = dot_row_c(fmt, w + (size_t)r * rb, x, (size_t)cols);
    }
    int rc = ah_store_f32(out_h, out, (size_t)rows);
    free(w); free(x); free(out);
    return rc;
}

int32_t aether_matvec_mmap(int32_t fmt, int32_t mh, int32_t off_lo, int32_t off_hi,
                           int32_t rows, int32_t cols, int32_t x_h, int32_t out_h) {
    AeMmapSlot *s = mmap_resolve(mh);
    if (!s || rows <= 0 || cols <= 0 || x_h <= 0 || out_h <= 0) return -1;
    size_t rb = fmt_row_bytes_c(fmt, (size_t)cols);
    if (rb == 0U || (uint64_t)rb > UINT64_MAX / (uint64_t)rows) return -1;
    uint64_t total = (uint64_t)rb * (uint64_t)rows;
    uint64_t off = join_u64(off_lo, off_hi);
    if (off > s->size || total > s->size - off) return -1;
    if (r4_len(out_h) < rows * 4) return -1;
    float *x = ah_dup_f32(x_h, (size_t)cols);
    float *out = (float *)malloc((size_t)rows * sizeof(float));
    if (!x || !out) { free(x); free(out); return -1; }
    if (s->data) {
        const uint8_t *base = s->data + off;
        for (int32_t r = 0; r < rows; r++) {
            out[r] = dot_row_c(fmt, base + (size_t)r * rb, x, (size_t)cols);
        }
    } else {
        uint8_t *row_buf = (uint8_t *)malloc(rb);
        if (!row_buf) { free(x); free(out); return -1; }
        for (int32_t r = 0; r < rows; r++) {
            if (mmap_fetch(s, off + (uint64_t)r * (uint64_t)rb, row_buf, rb) != 0) {
                free(row_buf); free(x); free(out); return -1;
            }
            out[r] = dot_row_c(fmt, row_buf, x, (size_t)cols);
        }
        free(row_buf);
    }
    int rc = ah_store_f32(out_h, out, (size_t)rows);
    free(x); free(out);
    return rc;
}

int32_t aether_embed_lookup_mmap(int32_t fmt, int32_t mh, int32_t off_lo, int32_t off_hi,
                                 int32_t token_id, int32_t dim, int32_t out_h) {
    AeMmapSlot *s = mmap_resolve(mh);
    if (!s || token_id < 0 || dim <= 0 || out_h <= 0) return -1;
    size_t rb = fmt_row_bytes_c(fmt, (size_t)dim);
    if (rb == 0U) return -1;
    uint64_t off = join_u64(off_lo, off_hi);
    uint64_t row_off = (uint64_t)token_id * (uint64_t)rb;
    if (off > s->size || row_off > s->size - off || (uint64_t)rb > s->size - off - row_off) return -1;
    float *out = (float *)malloc((size_t)dim * sizeof(float));
    if (!out) return -1;
    int rc = -1;
    if (s->data) {
        rc = dequant_row_c(fmt, s->data + off + row_off, out, (size_t)dim);
    } else {
        uint8_t *tmp = (uint8_t *)malloc(rb);
        if (tmp && mmap_fetch(s, off + row_off, tmp, rb) == 0) {
            rc = dequant_row_c(fmt, tmp, out, (size_t)dim);
        }
        free(tmp);
    }
    if (rc == 0) rc = ah_store_f32(out_h, out, (size_t)dim);
    free(out);
    return rc;
}

/* --- Transformer math helpers --- */

int32_t aether_rmsnorm(int32_t x_h, int32_t w_h, int32_t count, int32_t eps_bits, int32_t out_h) {
    if (count <= 0) return -1;
    float *x = ah_dup_f32(x_h, (size_t)count);
    float *w = (w_h > 0) ? ah_dup_f32(w_h, (size_t)count) : NULL;
    float *out = (float *)malloc((size_t)count * sizeof(float));
    if (!x || !out || (w_h > 0 && !w)) {
        free(x); free(w); free(out);
        return -1;
    }
    double ss = 0.0;
    for (int32_t i = 0; i < count; i++) ss += (double)x[i] * (double)x[i];
    float eps = bits_f32((uint32_t)eps_bits);
    if (!(eps > 0.0f)) eps = 1e-5f;
    float inv_rms = 1.0f / sqrtf((float)(ss / (double)count) + eps);
    for (int32_t i = 0; i < count; i++) {
        out[i] = x[i] * inv_rms * (w ? w[i] : 1.0f);
    }
    int rc = ah_store_f32(out_h, out, (size_t)count);
    free(x); free(w); free(out);
    return rc;
}

int32_t aether_rope(int32_t x_h, int32_t n_heads, int32_t head_dim, int32_t pos, int32_t freq_base_bits) {
    if (n_heads <= 0 || head_dim <= 0 || (head_dim & 1) != 0) return -1;
    size_t total = (size_t)n_heads * (size_t)head_dim;
    float *x = ah_dup_f32(x_h, total);
    if (!x) return -1;
    float base = bits_f32((uint32_t)freq_base_bits);
    if (!(base > 0.0f)) base = 10000.0f;
    int32_t half = head_dim / 2;
    for (int32_t h = 0; h < n_heads; h++) {
        float *vh = x + (size_t)h * (size_t)head_dim;
        for (int32_t i = 0; i < half; i++) {
            float freq = 1.0f / powf(base, (float)(2 * i) / (float)head_dim);
            float ang = (float)pos * freq;
            float cs = cosf(ang);
            float sn = sinf(ang);
            float x0 = vh[i];
            float x1 = vh[i + half];
            vh[i] = x0 * cs - x1 * sn;
            vh[i + half] = x0 * sn + x1 * cs;
        }
    }
    int rc = ah_store_f32(x_h, x, total);
    free(x);
    return rc;
}

int32_t aether_silu_mul(int32_t gate_h, int32_t up_h, int32_t count, int32_t out_h) {
    if (count <= 0) return -1;
    float *g = ah_dup_f32(gate_h, (size_t)count);
    float *u = ah_dup_f32(up_h, (size_t)count);
    float *out = (float *)malloc((size_t)count * sizeof(float));
    if (!g || !u || !out) { free(g); free(u); free(out); return -1; }
    for (int32_t i = 0; i < count; i++) {
        float sig = 1.0f / (1.0f + expf(-g[i]));
        out[i] = (g[i] * sig) * u[i];
    }
    int rc = ah_store_f32(out_h, out, (size_t)count);
    free(g); free(u); free(out);
    return rc;
}

int32_t aether_vec_add_inplace(int32_t dst_h, int32_t src_h, int32_t count) {
    if (count <= 0) return -1;
    float *d = ah_dup_f32(dst_h, (size_t)count);
    float *s = ah_dup_f32(src_h, (size_t)count);
    if (!d || !s) { free(d); free(s); return -1; }
    for (int32_t i = 0; i < count; i++) d[i] += s[i];
    int rc = ah_store_f32(dst_h, d, (size_t)count);
    free(d); free(s);
    return rc;
}

int32_t aether_vec_scale_inplace(int32_t dst_h, int32_t count, int32_t scale_bits) {
    if (count <= 0) return -1;
    float *d = ah_dup_f32(dst_h, (size_t)count);
    if (!d) return -1;
    float sc = bits_f32((uint32_t)scale_bits);
    for (int32_t i = 0; i < count; i++) d[i] *= sc;
    int rc = ah_store_f32(dst_h, d, (size_t)count);
    free(d);
    return rc;
}

int32_t aether_softmax_inplace(int32_t x_h, int32_t count) {
    if (count <= 0) return -1;
    float *x = ah_dup_f32(x_h, (size_t)count);
    if (!x) return -1;
    float mx = x[0];
    for (int32_t i = 1; i < count; i++) if (x[i] > mx) mx = x[i];
    double sum = 0.0;
    for (int32_t i = 0; i < count; i++) {
        x[i] = expf(x[i] - mx);
        sum += (double)x[i];
    }
    float inv = (sum > 0.0) ? (float)(1.0 / sum) : 0.0f;
    for (int32_t i = 0; i < count; i++) x[i] *= inv;
    int rc = ah_store_f32(x_h, x, (size_t)count);
    free(x);
    return rc;
}

int32_t aether_gqa_attn_step(int32_t q_h, int32_t k_cache_h, int32_t v_cache_h,
                             int32_t seq_len, int32_t nh_nkv, int32_t head_dim,
                             int32_t scale_bits, int32_t out_h) {
    int32_t n_heads = (nh_nkv >> 16) & 0xFFFF;
    int32_t n_kv = nh_nkv & 0xFFFF;
    if (seq_len <= 0 || n_heads <= 0 || n_kv <= 0 || head_dim <= 0 || (n_heads % n_kv) != 0) return -1;
    size_t q_dim = (size_t)n_heads * (size_t)head_dim;
    size_t kv_dim = (size_t)n_kv * (size_t)head_dim;
    float *q = ah_dup_f32(q_h, q_dim);
    float *kc = ah_dup_f32(k_cache_h, (size_t)seq_len * kv_dim);
    float *vc = ah_dup_f32(v_cache_h, (size_t)seq_len * kv_dim);
    float *out = (float *)calloc(q_dim, sizeof(float));
    float *scores = (float *)malloc((size_t)seq_len * sizeof(float));
    if (!q || !kc || !vc || !out || !scores) {
        free(q); free(kc); free(vc); free(out); free(scores);
        return -1;
    }
    float scale = bits_f32((uint32_t)scale_bits);
    if (!(scale > 0.0f)) scale = 1.0f / sqrtf((float)head_dim);
    int32_t group = n_heads / n_kv;
    for (int32_t h = 0; h < n_heads; h++) {
        int32_t kvh = h / group;
        const float *qh = q + (size_t)h * (size_t)head_dim;
        float mx = -1e30f;
        for (int32_t t = 0; t < seq_len; t++) {
            const float *kt = kc + (size_t)t * kv_dim + (size_t)kvh * (size_t)head_dim;
            float dot = 0.0f;
            for (int32_t d = 0; d < head_dim; d++) dot += qh[d] * kt[d];
            float s = dot * scale;
            scores[t] = s;
            if (s > mx) mx = s;
        }
        double sum = 0.0;
        for (int32_t t = 0; t < seq_len; t++) {
            scores[t] = expf(scores[t] - mx);
            sum += (double)scores[t];
        }
        float inv = (sum > 0.0) ? (float)(1.0 / sum) : 0.0f;
        float *oh = out + (size_t)h * (size_t)head_dim;
        for (int32_t t = 0; t < seq_len; t++) {
            float w = scores[t] * inv;
            const float *vt = vc + (size_t)t * kv_dim + (size_t)kvh * (size_t)head_dim;
            for (int32_t d = 0; d < head_dim; d++) oh[d] += w * vt[d];
        }
    }
    int rc = ah_store_f32(out_h, out, q_dim);
    free(q); free(kc); free(vc); free(out); free(scores);
    return rc;
}

int32_t aether_gqa_attn_q8_step(int32_t q_h, int32_t k_q8_h, int32_t v_q8_h,
                                int32_t seq_len, int32_t nh_nkv, int32_t head_dim,
                                int32_t scale_bits, int32_t out_h) {
    int32_t n_heads = (nh_nkv >> 16) & 0xFFFF;
    int32_t n_kv = nh_nkv & 0xFFFF;
    if (seq_len <= 0 || n_heads <= 0 || n_kv <= 0 || head_dim <= 0 || (n_heads % n_kv) != 0) return -1;
    size_t kv_dim = (size_t)n_kv * (size_t)head_dim;
    size_t rb = fmt_row_bytes_c(AE_FMT_AQ8_0, kv_dim);
    if (rb == 0U) return -1;
    if (r4_len(k_q8_h) < (int32_t)((size_t)seq_len * rb) ||
        r4_len(v_q8_h) < (int32_t)((size_t)seq_len * rb)) return -1;
    float *q = ah_dup_f32(q_h, (size_t)n_heads * (size_t)head_dim);
    uint8_t *kq = (uint8_t *)malloc((size_t)seq_len * rb);
    uint8_t *vq = (uint8_t *)malloc((size_t)seq_len * rb);
    float *krow = (float *)malloc(kv_dim * sizeof(float));
    float *vrow = (float *)malloc(kv_dim * sizeof(float));
    float *out = (float *)calloc((size_t)n_heads * (size_t)head_dim, sizeof(float));
    float *scores = (float *)malloc((size_t)seq_len * sizeof(float));
    if (!q || !kq || !vq || !krow || !vrow || !out || !scores) {
        free(q); free(kq); free(vq); free(krow); free(vrow); free(out); free(scores);
        return -1;
    }
    ah_read_bytes_into(k_q8_h, 0, kq, (size_t)seq_len * rb);
    ah_read_bytes_into(v_q8_h, 0, vq, (size_t)seq_len * rb);
    float scale = bits_f32((uint32_t)scale_bits);
    if (!(scale > 0.0f)) scale = 1.0f / sqrtf((float)head_dim);
    int32_t group = n_heads / n_kv;
    for (int32_t h = 0; h < n_heads; h++) {
        int32_t kvh = h / group;
        const float *qh = q + (size_t)h * (size_t)head_dim;
        float mx = -1e30f;
        for (int32_t t = 0; t < seq_len; t++) {
            dequant_row_c(AE_FMT_AQ8_0, kq + (size_t)t * rb, krow, kv_dim);
            const float *kt = krow + (size_t)kvh * (size_t)head_dim;
            float dot = 0.0f;
            for (int32_t d = 0; d < head_dim; d++) dot += qh[d] * kt[d];
            float s = dot * scale;
            scores[t] = s;
            if (s > mx) mx = s;
        }
        double sum = 0.0;
        for (int32_t t = 0; t < seq_len; t++) {
            scores[t] = expf(scores[t] - mx);
            sum += (double)scores[t];
        }
        float inv = (sum > 0.0) ? (float)(1.0 / sum) : 0.0f;
        float *oh = out + (size_t)h * (size_t)head_dim;
        for (int32_t t = 0; t < seq_len; t++) {
            dequant_row_c(AE_FMT_AQ8_0, vq + (size_t)t * rb, vrow, kv_dim);
            float w = scores[t] * inv;
            const float *vt = vrow + (size_t)kvh * (size_t)head_dim;
            for (int32_t d = 0; d < head_dim; d++) oh[d] += w * vt[d];
        }
    }
    int rc = ah_store_f32(out_h, out, (size_t)n_heads * (size_t)head_dim);
    free(q); free(kq); free(vq); free(krow); free(vrow); free(out); free(scores);
    return rc;
}

int32_t aether_gated_deltanet_step(int32_t qkv_h, int32_t state_h, int32_t dim,
                                   int32_t decay_bits, int32_t lr_bits, int32_t out_h) {
    /* Recurrent linear attention delta-rule update:
     *   S = decay * S + lr * (v - S*k) * k^T
     *   y = S * q
     * qkv_h holds [q(dim), k(dim), v(dim)]; state_h holds S(dim * dim) */
    if (dim <= 0 || dim > 1024) return -1;
    size_t d = (size_t)dim;
    float *qkv = ah_dup_f32(qkv_h, d * 3U);
    float *S = ah_dup_f32(state_h, d * d);
    float *sk = (float *)calloc(d, sizeof(float));
    float *out = (float *)calloc(d, sizeof(float));
    if (!qkv || !S || !sk || !out) {
        free(qkv); free(S); free(sk); free(out);
        return -1;
    }
    const float *q = qkv;
    const float *k = qkv + d;
    const float *v = qkv + d * 2U;
    float decay = bits_f32((uint32_t)decay_bits);
    float lr = bits_f32((uint32_t)lr_bits);
    if (decay < 0.0f) decay = 0.0f;
    if (decay > 1.0f) decay = 1.0f;
    float knorm = 0.0f;
    for (size_t j = 0; j < d; j++) knorm += k[j] * k[j];
    float kinv = (knorm > 1e-6f) ? (1.0f / knorm) : 0.0f;
    for (size_t i = 0; i < d; i++) {
        float acc = 0.0f;
        float *row = S + i * d;
        for (size_t j = 0; j < d; j++) acc += row[j] * k[j];
        sk[i] = acc;
        float err = (v[i] - sk[i]) * lr * kinv;
        float y = 0.0f;
        for (size_t j = 0; j < d; j++) {
            float ns = decay * row[j] + err * k[j];
            row[j] = ns;
            y += ns * q[j];
        }
        out[i] = y;
    }
    int rc = ah_store_f32(state_h, S, d * d);
    if (rc == 0) rc = ah_store_f32(out_h, out, d);
    free(qkv); free(S); free(sk); free(out);
    return rc;
}

int32_t aether_argmax(int32_t x_h, int32_t count) {
    if (count <= 0) return -1;
    float *x = ah_dup_f32(x_h, (size_t)count);
    if (!x) return -1;
    int32_t best = 0;
    float bv = x[0];
    for (int32_t i = 1; i < count; i++) {
        if (x[i] > bv) { bv = x[i]; best = i; }
    }
    free(x);
    return best;
}

int32_t aether_topk_indices(int32_t x_h, int32_t count, int32_t k, int32_t out_idx_h, int32_t out_val_h) {
    if (count <= 0 || k <= 0 || out_idx_h <= 0 || out_val_h <= 0) return -1;
    if (k > count) k = count;
    if (r4_len(out_idx_h) < k * 4 || r4_len(out_val_h) < k * 4) return -1;
    float *x = ah_dup_f32(x_h, (size_t)count);
    uint8_t *used = (uint8_t *)calloc((size_t)count, 1U);
    if (!x || !used) { free(x); free(used); return -1; }
    for (int32_t j = 0; j < k; j++) {
        int32_t best = -1;
        float bv = -1e38f;
        for (int32_t i = 0; i < count; i++) {
            if (!used[i] && (best < 0 || x[i] > bv)) { best = i; bv = x[i]; }
        }
        if (best < 0) best = 0;
        used[best] = 1U;
        r4_set32(out_idx_h, j, best);
        r4_set32(out_val_h, j, (int32_t)f32_bits(x[best]));
    }
    free(x);
    free(used);
    return k;
}

/* --- Sampler (temp, top-k, top-p, min-p, repeat penalty, grammar mask) --- */

typedef struct { int32_t id; float val; } AeCand;

static int cmp_cand_desc(const void *pa, const void *pb) {
    const AeCand *a = (const AeCand *)pa;
    const AeCand *b = (const AeCand *)pb;
    if (a->val > b->val) return -1;
    if (a->val < b->val) return 1;
    return (a->id < b->id) ? -1 : (a->id > b->id ? 1 : 0);
}

static uint64_t xorshift64(uint64_t *st) {
    uint64_t x = *st;
    if (x == 0ULL) x = 0x9E3779B97F4A7C15ULL;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *st = x;
    return x;
}

int32_t aether_sample_token(int32_t logits_h, int32_t vocab, int32_t params_h,
                            int32_t hist_h, int32_t hist_len, int32_t mask_h, int32_t rng_h) {
    /* params_h (20 bytes): [0]=temp_bits, [1]=top_k, [2]=top_p_bits, [3]=min_p_bits, [4]=rep_pen_bits */
    if (vocab <= 0 || params_h <= 0 || r4_len(params_h) < 20) return -1;
    float *logits = ah_dup_f32(logits_h, (size_t)vocab);
    if (!logits) return -1;
    float temp = bits_f32((uint32_t)r4_get32(params_h, 0));
    int32_t top_k = r4_get32(params_h, 1);
    float top_p = bits_f32((uint32_t)r4_get32(params_h, 2));
    float min_p = bits_f32((uint32_t)r4_get32(params_h, 3));
    float rep_pen = bits_f32((uint32_t)r4_get32(params_h, 4));
    if (rep_pen > 1.0f && hist_h > 0 && hist_len > 0) {
        for (int32_t i = 0; i < hist_len; i++) {
            int32_t tid = r4_get32(hist_h, i);
            if (tid >= 0 && tid < vocab) {
                if (logits[tid] > 0.0f) logits[tid] /= rep_pen;
                else logits[tid] *= rep_pen;
            }
        }
    }
    int use_mask = (mask_h > 0 && r4_len(mask_h) >= vocab);
    size_t nc = 0U;
    AeCand *cands = (AeCand *)malloc((size_t)vocab * sizeof(AeCand));
    if (!cands) { free(logits); return -1; }
    for (int32_t i = 0; i < vocab; i++) {
        if (use_mask && r4_get8(mask_h, i) == 0) continue;
        float v = logits[i];
        if (!isfinite(v)) continue;
        cands[nc].id = i;
        cands[nc].val = v;
        nc++;
    }
    free(logits);
    if (nc == 0U) { free(cands); return 0; }
    qsort(cands, nc, sizeof(AeCand), cmp_cand_desc);
    if (temp <= 1e-6f) {
        int32_t res = cands[0].id;
        free(cands);
        return res;
    }
    if (top_k > 0 && (size_t)top_k < nc) nc = (size_t)top_k;
    float mx = cands[0].val;
    double sum = 0.0;
    for (size_t i = 0; i < nc; i++) {
        float p = expf((cands[i].val - mx) / temp);
        cands[i].val = p;
        sum += (double)p;
    }
    if (sum <= 0.0) { int32_t r = cands[0].id; free(cands); return r; }
    for (size_t i = 0; i < nc; i++) cands[i].val /= (float)sum;
    if (min_p > 0.0f) {
        float thresh = cands[0].val * min_p;
        size_t keep = 1U;
        while (keep < nc && cands[keep].val >= thresh) keep++;
        nc = keep;
    }
    if (top_p > 0.0f && top_p < 1.0f) {
        float cum = 0.0f;
        size_t keep = 0U;
        for (size_t i = 0; i < nc; i++) {
            cum += cands[i].val;
            keep = i + 1U;
            if (cum >= top_p) break;
        }
        nc = keep;
    }
    double rsum = 0.0;
    for (size_t i = 0; i < nc; i++) rsum += (double)cands[i].val;
    uint64_t rng = 0x123456789ABCDEFULL;
    if (rng_h > 0 && r4_len(rng_h) >= 8) {
        rng = join_u64(r4_get32(rng_h, 0), r4_get32(rng_h, 1));
    }
    uint64_t rv = xorshift64(&rng);
    if (rng_h > 0 && r4_len(rng_h) >= 8) {
        r4_set32(rng_h, 0, (int32_t)(uint32_t)(rng & 0xFFFFFFFFULL));
        r4_set32(rng_h, 1, (int32_t)(uint32_t)(rng >> 32));
    }
    double u = ((double)(rv >> 11) / (double)(1ULL << 53)) * rsum;
    double acc = 0.0;
    int32_t chosen = cands[nc - 1U].id;
    for (size_t i = 0; i < nc; i++) {
        acc += (double)cands[i].val;
        if (u <= acc) { chosen = cands[i].id; break; }
    }
    free(cands);
    return chosen;
}

/* --- FIPS 180-4 SHA-256 --- */

typedef struct {
    uint32_t h[8];
    uint64_t len;
    uint8_t buf[64];
    size_t buf_len;
} AeSha256;

static const uint32_t K256[64] = {
    0x428a2f98U,0x71374491U,0xb5c0fbcfU,0xe9b5dba5U,0x3956c25bU,0x59f111f1U,0x923f82a4U,0xab1c5ed5U,
    0xd807aa98U,0x12835b01U,0x243185beU,0x550c7dc3U,0x72be5d74U,0x80deb1feU,0x9bdc06a7U,0xc19bf174U,
    0xe49b69c1U,0xefbe4786U,0x0fc19dc6U,0x240ca1ccU,0x2de92c6fU,0x4a7484aaU,0x5cb0a9dcU,0x76f988daU,
    0x983e5152U,0xa831c66dU,0xb00327c8U,0xbf597fc7U,0xc6e00bf3U,0xd5a79147U,0x06ca6351U,0x14292967U,
    0x27b70a85U,0x2e1b2138U,0x4d2c6dfcU,0x53380d13U,0x650a7354U,0x766a0abbU,0x81c2c92eU,0x92722c85U,
    0xa2bfe8a1U,0xa81a664bU,0xc24b8b70U,0xc76c51a3U,0xd192e819U,0xd6990624U,0xf40e3585U,0x106aa070U,
    0x19a4c116U,0x1e376c08U,0x2748774cU,0x34b0bcb5U,0x391c0cb3U,0x4ed8aa4aU,0x5b9cca4fU,0x682e6ff3U,
    0x748f82eeU,0x78a5636fU,0x84c87814U,0x8cc70208U,0x90befffaU,0xa4506cebU,0xbef9a3f7U,0xc67178f2U
};

static uint32_t rotr32(uint32_t x, unsigned n) { return (x >> n) | (x << (32U - n)); }

static void sha256_block(AeSha256 *ctx, const uint8_t blk[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; i++) {
        w[i] = ((uint32_t)blk[i * 4] << 24) | ((uint32_t)blk[i * 4 + 1] << 16) |
               ((uint32_t)blk[i * 4 + 2] << 8) | (uint32_t)blk[i * 4 + 3];
    }
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = ctx->h[0], b = ctx->h[1], c = ctx->h[2], d = ctx->h[3];
    uint32_t e = ctx->h[4], f = ctx->h[5], g = ctx->h[6], h = ctx->h[7];
    for (int i = 0; i < 64; i++) {
        uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + K256[i] + w[i];
        uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    ctx->h[0] += a; ctx->h[1] += b; ctx->h[2] += c; ctx->h[3] += d;
    ctx->h[4] += e; ctx->h[5] += f; ctx->h[6] += g; ctx->h[7] += h;
}

static void sha256_init(AeSha256 *ctx) {
    ctx->h[0] = 0x6a09e667U; ctx->h[1] = 0xbb67ae85U;
    ctx->h[2] = 0x3c6ef372U; ctx->h[3] = 0xa54ff53aU;
    ctx->h[4] = 0x510e527fU; ctx->h[5] = 0x9b05688cU;
    ctx->h[6] = 0x1f83d9abU; ctx->h[7] = 0x5be0cd19U;
    ctx->len = 0ULL;
    ctx->buf_len = 0U;
}

static void sha256_update(AeSha256 *ctx, const uint8_t *data, size_t len) {
    ctx->len += (uint64_t)len;
    size_t i = 0U;
    if (ctx->buf_len > 0U) {
        size_t take = 64U - ctx->buf_len;
        if (take > len) take = len;
        memcpy(ctx->buf + ctx->buf_len, data, take);
        ctx->buf_len += take;
        i += take;
        if (ctx->buf_len == 64U) {
            sha256_block(ctx, ctx->buf);
            ctx->buf_len = 0U;
        }
    }
    while (i + 64U <= len) {
        sha256_block(ctx, data + i);
        i += 64U;
    }
    if (i < len) {
        memcpy(ctx->buf, data + i, len - i);
        ctx->buf_len = len - i;
    }
}

static void sha256_final_hex(AeSha256 *ctx, char out_hex[65]) {
    uint64_t bits = ctx->len * 8ULL;
    uint8_t pad = 0x80U;
    ctx->buf[ctx->buf_len++] = pad;
    if (ctx->buf_len > 56U) {
        while (ctx->buf_len < 64U) ctx->buf[ctx->buf_len++] = 0U;
        sha256_block(ctx, ctx->buf);
        ctx->buf_len = 0U;
    }
    while (ctx->buf_len < 56U) ctx->buf[ctx->buf_len++] = 0U;
    for (int i = 0; i < 8; i++) {
        ctx->buf[56 + i] = (uint8_t)((bits >> (56 - i * 8)) & 0xFFU);
    }
    sha256_block(ctx, ctx->buf);
    static const char HEX[] = "0123456789abcdef";
    for (int i = 0; i < 8; i++) {
        for (int b = 3; b >= 0; b--) {
            uint8_t byte = (uint8_t)((ctx->h[i] >> (b * 8)) & 0xFFU);
            out_hex[i * 8 + (3 - b) * 2] = HEX[byte >> 4];
            out_hex[i * 8 + (3 - b) * 2 + 1] = HEX[byte & 0x0FU];
        }
    }
    out_hex[64] = '\0';
}

int32_t aether_sha256_hex(int32_t data_h) {
    AeSha256 ctx;
    sha256_init(&ctx);
    size_t len = 0U;
    uint8_t *buf = ah_dup_bytes(data_h, &len);
    if (buf && len > 0U) sha256_update(&ctx, buf, len);
    free(buf);
    char hex[65];
    sha256_final_hex(&ctx, hex);
    return ah_make_cstr(hex);
}

int32_t aether_mmap_sha256_hex(int32_t mh) {
    AeMmapSlot *s = mmap_resolve(mh);
    if (!s) return ah_make_cstr("");
    AeSha256 ctx;
    sha256_init(&ctx);
    if (s->data && s->size > 0U) {
        sha256_update(&ctx, s->data, (size_t)s->size);
    } else if (s->size > 0U) {
        uint8_t chunk[65536];
        uint64_t off = 0ULL;
        while (off < s->size) {
            size_t take = (s->size - off > sizeof(chunk)) ? sizeof(chunk) : (size_t)(s->size - off);
            if (mmap_fetch(s, off, chunk, take) != 0) break;
            sha256_update(&ctx, chunk, take);
            off += take;
        }
    }
    char hex[65];
    sha256_final_hex(&ctx, hex);
    return ah_make_cstr(hex);
}

/* --- Monotonic clock & hardware probe --- */

static uint64_t clock_ns_u64(void) {
#if defined(_WIN32)
    static LARGE_INTEGER freq = {0};
    LARGE_INTEGER now;
    if (freq.QuadPart == 0) QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&now);
    return (uint64_t)((now.QuadPart * 1000000000ULL) / (uint64_t)freq.QuadPart);
#else
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0ULL;
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
#endif
}

int32_t aether_clock_ns_lo(void) { return (int32_t)(uint32_t)(clock_ns_u64() & 0xFFFFFFFFULL); }
int32_t aether_clock_ns_hi(void) { return (int32_t)(uint32_t)(clock_ns_u64() >> 32); }
int32_t aether_clock_ms(void) { return (int32_t)((clock_ns_u64() / 1000000ULL) & 0x7FFFFFFFULL); }

int32_t aether_cpu_cores(void) {
#if defined(_WIN32)
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    return (si.dwNumberOfProcessors > 0) ? (int32_t)si.dwNumberOfProcessors : 1;
#else
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    return (n > 0) ? (int32_t)n : 1;
#endif
}

static void probe_ram_mb(int32_t *total_mb, int32_t *avail_mb) {
    *total_mb = 0;
    *avail_mb = 0;
#if defined(_WIN32)
    MEMORYSTATUSEX ms;
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
        *total_mb = (int32_t)(ms.ullTotalPhys / (1024ULL * 1024ULL));
        *avail_mb = (int32_t)(ms.ullAvailPhys / (1024ULL * 1024ULL));
    }
#elif defined(__linux__)
    FILE *fp = fopen("/proc/meminfo", "r");
    if (fp) {
        char line[256];
        while (fgets(line, sizeof(line), fp)) {
            unsigned long long kb = 0ULL;
            if (sscanf(line, "MemTotal: %llu kB", &kb) == 1) *total_mb = (int32_t)(kb / 1024ULL);
            else if (sscanf(line, "MemAvailable: %llu kB", &kb) == 1) *avail_mb = (int32_t)(kb / 1024ULL);
        }
        fclose(fp);
    }
#elif defined(__APPLE__)
    uint64_t mem = 0ULL;
    size_t len = sizeof(mem);
    if (sysctlbyname("hw.memsize", &mem, &len, NULL, 0) == 0) {
        *total_mb = (int32_t)(mem / (1024ULL * 1024ULL));
        *avail_mb = *total_mb / 2;
    }
#endif
}

int32_t aether_ram_total_mb(void) { int32_t t = 0, a = 0; probe_ram_mb(&t, &a); return t; }
int32_t aether_ram_avail_mb(void) { int32_t t = 0, a = 0; probe_ram_mb(&t, &a); return a; }

int32_t aether_peak_rss_kb(void) {
#if defined(_WIN32)
    PROCESS_MEMORY_COUNTERS pmc;
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
        return (int32_t)(pmc.PeakWorkingSetSize / 1024U);
    }
    return 0;
#else
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
#if defined(__APPLE__)
        return (int32_t)(ru.ru_maxrss / 1024L);
#else
        return (int32_t)ru.ru_maxrss;
#endif
    }
    return 0;
#endif
}

static int probe_cuda(int *out_count, char *out_name, size_t name_cap) {
    *out_count = 0;
    if (name_cap > 0) out_name[0] = '\0';
#if defined(_WIN32)
    HMODULE lib = LoadLibraryA("nvcuda.dll");
    if (!lib) return 0;
    typedef int (*cuInit_t)(unsigned int);
    typedef int (*cuDeviceGetCount_t)(int *);
    cuInit_t fn_init = (cuInit_t)(void *)GetProcAddress(lib, "cuInit");
    cuDeviceGetCount_t fn_cnt = (cuDeviceGetCount_t)(void *)GetProcAddress(lib, "cuDeviceGetCount");
    int ok = 0;
    if (fn_init && fn_cnt && fn_init(0) == 0 && fn_cnt(out_count) == 0 && *out_count > 0) {
        snprintf(out_name, name_cap, "CUDA device (%d)", *out_count);
        ok = 1;
    }
    FreeLibrary(lib);
    return ok;
#else
    void *lib = dlopen("libcuda.so.1", RTLD_LAZY);
    if (!lib) return 0;
    typedef int (*cuInit_t)(unsigned int);
    typedef int (*cuDeviceGetCount_t)(int *);
    typedef int (*cuDeviceGetName_t)(char *, int, int);
    cuInit_t fn_init = (cuInit_t)dlsym(lib, "cuInit");
    cuDeviceGetCount_t fn_cnt = (cuDeviceGetCount_t)dlsym(lib, "cuDeviceGetCount");
    cuDeviceGetName_t fn_name = (cuDeviceGetName_t)dlsym(lib, "cuDeviceGetName");
    int ok = 0;
    if (fn_init && fn_cnt && fn_init(0) == 0 && fn_cnt(out_count) == 0 && *out_count > 0) {
        if (fn_name) fn_name(out_name, (int)name_cap, 0);
        ok = 1;
    }
    dlclose(lib);
    return ok;
#endif
}

int32_t aether_devices_json(void) {
    int32_t cores = aether_cpu_cores();
    int32_t ram_total = 0, ram_avail = 0;
    probe_ram_mb(&ram_total, &ram_avail);
    int cuda_cnt = 0;
    char cuda_name[128];
    int has_cuda = probe_cuda(&cuda_cnt, cuda_name, sizeof(cuda_name));
    char buf[512];
#if defined(__x86_64__) || defined(_M_X64)
    const char *arch = "x86_64";
#elif defined(__aarch64__) || defined(_M_ARM64)
    const char *arch = "arm64";
#else
    const char *arch = "unknown";
#endif
    snprintf(buf, sizeof(buf),
             "{\"engine\":\"aether-runelle\",\"version\":\"1.1.0\",\"arch\":\"%s\","
             "\"cpu\":{\"cores\":%d,\"ram_total_mb\":%d,\"ram_avail_mb\":%d},"
             "\"cuda\":{\"available\":%s,\"device_count\":%d,\"name\":\"%s\"},"
             "\"vulkan\":{\"spirv_backend\":true,\"available\":false},"
             "\"active_backend\":\"%s\"}",
             arch, (int)cores, (int)ram_total, (int)ram_avail,
             has_cuda ? "true" : "false", cuda_cnt, has_cuda ? cuda_name : "none",
             has_cuda ? "cuda" : "cpu");
    return ah_make_cstr(buf);
}

/* --- Benchmark micro-kernel helper --- */

int32_t aether_bench_matvec_json(int32_t rows, int32_t cols, int32_t iters) {
    if (rows <= 0 || cols <= 0 || (cols % 32) != 0 || iters <= 0) return ah_make_cstr("{}");
    size_t n = (size_t)rows * (size_t)cols;
    float *wf = (float *)malloc(n * sizeof(float));
    float *x = (float *)malloc((size_t)cols * sizeof(float));
    float *y_ref = (float *)malloc((size_t)rows * sizeof(float));
    float *y_q = (float *)malloc((size_t)rows * sizeof(float));
    size_t rb8 = fmt_row_bytes_c(AE_FMT_AQ8_0, (size_t)cols);
    size_t rb4 = fmt_row_bytes_c(AE_FMT_AQ4_0, (size_t)cols);
    size_t rb2 = fmt_row_bytes_c(AE_FMT_AQ2_0, (size_t)cols);
    uint8_t *w8 = (uint8_t *)malloc((size_t)rows * rb8);
    uint8_t *w4 = (uint8_t *)malloc((size_t)rows * rb4);
    uint8_t *w2 = (uint8_t *)malloc((size_t)rows * rb2);
    if (!wf || !x || !y_ref || !y_q || !w8 || !w4 || !w2) {
        free(wf); free(x); free(y_ref); free(y_q); free(w8); free(w4); free(w2);
        return ah_make_cstr("{}");
    }
    uint64_t rng = 0xA37E41095511BULL;
    for (size_t i = 0; i < n; i++) {
        uint64_t r = xorshift64(&rng);
        wf[i] = ((float)((int32_t)(r & 0xFFFFU) - 32768) / 32768.0f) * 0.25f;
    }
    for (int32_t c = 0; c < cols; c++) {
        uint64_t r = xorshift64(&rng);
        x[c] = ((float)((int32_t)(r & 0xFFFFU) - 32768) / 32768.0f) * 0.5f;
    }
    for (int32_t r = 0; r < rows; r++) {
        quant_row_c(AE_FMT_AQ8_0, wf + (size_t)r * (size_t)cols, w8 + (size_t)r * rb8, (size_t)cols);
        quant_row_c(AE_FMT_AQ4_0, wf + (size_t)r * (size_t)cols, w4 + (size_t)r * rb4, (size_t)cols);
        quant_row_c(AE_FMT_AQ2_0, wf + (size_t)r * (size_t)cols, w2 + (size_t)r * rb2, (size_t)cols);
    }
    /* F32 baseline */
    uint64_t t0 = clock_ns_u64();
    for (int32_t it = 0; it < iters; it++) {
        for (int32_t r = 0; r < rows; r++) {
            y_ref[r] = dot_row_c(AE_FMT_F32, (const uint8_t *)(wf + (size_t)r * (size_t)cols), x, (size_t)cols);
        }
    }
    double ms_f32 = (double)(clock_ns_u64() - t0) / 1e6;

    /* Q8_0 */
    t0 = clock_ns_u64();
    for (int32_t it = 0; it < iters; it++) {
        for (int32_t r = 0; r < rows; r++) {
            y_q[r] = dot_row_c(AE_FMT_AQ8_0, w8 + (size_t)r * rb8, x, (size_t)cols);
        }
    }
    double ms_q8 = (double)(clock_ns_u64() - t0) / 1e6;
    double max8 = 0.0, sq8 = 0.0;
    for (int32_t r = 0; r < rows; r++) {
        double e = fabs((double)y_ref[r] - (double)y_q[r]);
        if (e > max8) max8 = e;
        sq8 += e * e;
    }
    double rmse8 = sqrt(sq8 / (double)rows);

    /* Q4_0 */
    t0 = clock_ns_u64();
    for (int32_t it = 0; it < iters; it++) {
        for (int32_t r = 0; r < rows; r++) {
            y_q[r] = dot_row_c(AE_FMT_AQ4_0, w4 + (size_t)r * rb4, x, (size_t)cols);
        }
    }
    double ms_q4 = (double)(clock_ns_u64() - t0) / 1e6;
    double max4 = 0.0, sq4 = 0.0;
    for (int32_t r = 0; r < rows; r++) {
        double e = fabs((double)y_ref[r] - (double)y_q[r]);
        if (e > max4) max4 = e;
        sq4 += e * e;
    }
    double rmse4 = sqrt(sq4 / (double)rows);

    /* AQ2_0 */
    t0 = clock_ns_u64();
    for (int32_t it = 0; it < iters; it++) {
        for (int32_t r = 0; r < rows; r++) {
            y_q[r] = dot_row_c(AE_FMT_AQ2_0, w2 + (size_t)r * rb2, x, (size_t)cols);
        }
    }
    double ms_q2 = (double)(clock_ns_u64() - t0) / 1e6;
    double max2 = 0.0, sq2 = 0.0;
    for (int32_t r = 0; r < rows; r++) {
        double e = fabs((double)y_ref[r] - (double)y_q[r]);
        if (e > max2) max2 = e;
        sq2 += e * e;
    }
    double rmse2 = sqrt(sq2 / (double)rows);

    double macs = (double)rows * (double)cols * (double)iters;
    double gops_f32 = (ms_f32 > 0.0) ? (macs * 2.0 / (ms_f32 * 1e6)) : 0.0;
    double gops_q8 = (ms_q8 > 0.0) ? (macs * 2.0 / (ms_q8 * 1e6)) : 0.0;
    double gops_q4 = (ms_q4 > 0.0) ? (macs * 2.0 / (ms_q4 * 1e6)) : 0.0;
    double gops_q2 = (ms_q2 > 0.0) ? (macs * 2.0 / (ms_q2 * 1e6)) : 0.0;

    char buf[768];
    snprintf(buf, sizeof(buf),
             "{\"rows\":%d,\"cols\":%d,\"iters\":%d,"
             "\"f32\":{\"total_ms\":%.3f,\"gflops\":%.3f},"
             "\"aq8_0\":{\"total_ms\":%.3f,\"gflops\":%.3f,\"max_abs\":%.6f,\"rmse\":%.6f},"
             "\"aq4_0\":{\"total_ms\":%.3f,\"gflops\":%.3f,\"max_abs\":%.6f,\"rmse\":%.6f},"
             "\"aq2_0\":{\"total_ms\":%.3f,\"gflops\":%.3f,\"max_abs\":%.6f,\"rmse\":%.6f}}",
             (int)rows, (int)cols, (int)iters,
             ms_f32, gops_f32,
             ms_q8, gops_q8, max8, rmse8,
             ms_q4, gops_q4, max4, rmse4,
             ms_q2, gops_q2, max2, rmse2);

    free(wf); free(x); free(y_ref); free(y_q); free(w8); free(w4); free(w2);
    return ah_make_cstr(buf);
}

/* --- File & Environment helpers --- */

int32_t aether_file_exists(int32_t path_h) {
    char *path = ah_dup_cstr(path_h, NULL);
    if (!path) return 0;
#if defined(_WIN32)
    DWORD attr = GetFileAttributesA(path);
    free(path);
    return (attr != INVALID_FILE_ATTRIBUTES) ? 1 : 0;
#else
    struct stat st;
    int ok = (stat(path, &st) == 0);
    free(path);
    return ok ? 1 : 0;
#endif
}

int32_t aether_is_dir(int32_t path_h) {
    char *path = ah_dup_cstr(path_h, NULL);
    if (!path) return 0;
#if defined(_WIN32)
    DWORD attr = GetFileAttributesA(path);
    free(path);
    return (attr != INVALID_FILE_ATTRIBUTES && (attr & FILE_ATTRIBUTE_DIRECTORY)) ? 1 : 0;
#else
    struct stat st;
    int ok = (stat(path, &st) == 0 && S_ISDIR(st.st_mode));
    free(path);
    return ok ? 1 : 0;
#endif
}

int32_t aether_mkdir_p(int32_t path_h) {
    char *path = ah_dup_cstr(path_h, NULL);
    if (!path) return -1;
    size_t n = strlen(path);
    if (n == 0) { free(path); return -1; }
    for (size_t i = 1; i <= n; i++) {
        if (path[i] == '/' || path[i] == '\\' || path[i] == '\0') {
            char save = path[i];
            path[i] = '\0';
            if (path[0] != '\0') {
#if defined(_WIN32)
                (void)_mkdir(path);
#else
                (void)mkdir(path, 0755);
#endif
            }
            path[i] = save;
        }
    }
    int ok = 0;
#if defined(_WIN32)
    DWORD attr = GetFileAttributesA(path);
    ok = (attr != INVALID_FILE_ATTRIBUTES && (attr & FILE_ATTRIBUTE_DIRECTORY)) ? 0 : -1;
#else
    struct stat st;
    ok = (stat(path, &st) == 0 && S_ISDIR(st.st_mode)) ? 0 : -1;
#endif
    free(path);
    return ok;
}

int32_t aether_file_read_max(int32_t path_h, int32_t max_bytes) {
    if (max_bytes <= 0) return ah_make_cstr("");
    char *path = ah_dup_cstr(path_h, NULL);
    if (!path) return -1;
    FILE *fp = fopen(path, "rb");
    free(path);
    if (!fp) return -1;
    uint8_t *buf = (uint8_t *)malloc((size_t)max_bytes);
    if (!buf) { fclose(fp); return -1; }
    size_t got = fread(buf, 1U, (size_t)max_bytes, fp);
    int extra = fgetc(fp);
    fclose(fp);
    if (extra != EOF) { free(buf); return -2; }
    int32_t h = ah_make_bytes(buf, got);
    free(buf);
    return h;
}

int32_t aether_file_write(int32_t path_h, int32_t data_h) {
    char *path = ah_dup_cstr(path_h, NULL);
    if (!path) return -1;
    size_t len = 0U;
    uint8_t *buf = ah_dup_bytes(data_h, &len);
    FILE *fp = fopen(path, "wb");
    free(path);
    if (!fp) { free(buf); return -1; }
    size_t wr = (len > 0U && buf) ? fwrite(buf, 1U, len, fp) : 0U;
    int close_rc = fclose(fp);
    free(buf);
    return (wr == len && close_rc == 0) ? (int32_t)len : -1;
}

int32_t aether_file_append(int32_t path_h, int32_t data_h) {
    char *path = ah_dup_cstr(path_h, NULL);
    if (!path) return -1;
    size_t len = 0U;
    uint8_t *buf = ah_dup_bytes(data_h, &len);
    FILE *fp = fopen(path, "ab");
    free(path);
    if (!fp) { free(buf); return -1; }
    size_t wr = (len > 0U && buf) ? fwrite(buf, 1U, len, fp) : 0U;
    int close_rc = fclose(fp);
    free(buf);
    return (wr == len && close_rc == 0) ? (int32_t)len : -1;
}

int32_t aether_env_get(int32_t name_h) {
    char *name = ah_dup_cstr(name_h, NULL);
    if (!name) return ah_make_cstr("");
    const char *v = getenv(name);
    free(name);
    return ah_make_cstr(v ? v : "");
}

int32_t aether_stdout_write(int32_t data_h) {
    size_t len = 0U;
    uint8_t *buf = ah_dup_bytes(data_h, &len);
    if (!buf || len == 0U) { free(buf); return 0; }
    size_t wr = fwrite(buf, 1U, len, stdout);
    fflush(stdout);
    free(buf);
    return (int32_t)wr;
}

int32_t aether_stderr_write(int32_t data_h) {
    size_t len = 0U;
    uint8_t *buf = ah_dup_bytes(data_h, &len);
    if (!buf || len == 0U) { free(buf); return 0; }
    size_t wr = fwrite(buf, 1U, len, stderr);
    fflush(stderr);
    free(buf);
    return (int32_t)wr;
}

/* --- Non-blocking loopback-safe TCP sockets --- */

typedef struct {
    uint32_t gen;
    int alive;
    AETHER_SOCK_T fd;
} AeSockSlot;

static AeSockSlot g_socks[AE_MAX_SOCK_SLOTS];
static uint32_t g_sock_next_gen = 1U;
#if !defined(_WIN32)
static volatile sig_atomic_t g_shutdown_flag = 0;
static int g_sig_installed = 0;
static void ah_on_signal(int sig) { (void)sig; g_shutdown_flag = 1; }
#endif

static void ensure_net_init(void) {
#if defined(_WIN32)
    static int wsa_inited = 0;
    if (!wsa_inited) {
        WSADATA wd;
        if (WSAStartup(MAKEWORD(2, 2), &wd) == 0) wsa_inited = 1;
    }
#else
    if (!g_sig_installed) {
        signal(SIGPIPE, SIG_IGN);
        signal(SIGINT, ah_on_signal);
        signal(SIGTERM, ah_on_signal);
        g_sig_installed = 1;
    }
#endif
}

int32_t aether_shutdown_requested(void) {
#if defined(_WIN32)
    return 0;
#else
    return g_shutdown_flag ? 1 : 0;
#endif
}

static AeSockSlot *sock_resolve(int32_t h) {
    if (h <= 0) return NULL;
    uint32_t uh = (uint32_t)h;
    uint32_t idx = uh & 0xFFFFU;
    uint32_t gen = uh >> 16;
    if (idx == 0U || idx >= AE_MAX_SOCK_SLOTS || gen == 0U) return NULL;
    AeSockSlot *s = &g_socks[idx];
    if (!s->alive || s->gen != gen) return NULL;
    return s;
}

static int32_t sock_alloc(AETHER_SOCK_T fd) {
    for (uint32_t i = 1U; i < AE_MAX_SOCK_SLOTS; i++) {
        if (!g_socks[i].alive) {
            uint32_t gen = g_sock_next_gen++;
            if (gen == 0U || gen > 0x7FFFU) { gen = 1U; g_sock_next_gen = 2U; }
            g_socks[i].gen = gen;
            g_socks[i].alive = 1;
            g_socks[i].fd = fd;
            return (int32_t)((gen << 16) | i);
        }
    }
    return -1;
}

int32_t aether_is_loopback(int32_t host_h) {
    char *host = ah_dup_cstr(host_h, NULL);
    if (!host) return 0;
    int ok = (strcmp(host, "127.0.0.1") == 0 ||
              strcmp(host, "localhost") == 0 ||
              strcmp(host, "::1") == 0);
    free(host);
    return ok ? 1 : 0;
}

int32_t aether_net_listen(int32_t host_h, int32_t port) {
    ensure_net_init();
    if (port < 0 || port > 65535) return -1;
    char *host = ah_dup_cstr(host_h, NULL);
    if (!host) return -1;
    const char *bind_ip = host;
    if (strcmp(host, "localhost") == 0) bind_ip = "127.0.0.1";
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    if (inet_pton(AF_INET, bind_ip, &addr.sin_addr) != 1) {
        free(host);
        return -1;
    }
    free(host);

    AETHER_SOCK_T fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd == AETHER_INVALID_SOCK) return -1;
    int yes = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, (const char *)&yes, sizeof(yes));
    if (bind(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0 || listen(fd, 64) != 0) {
        AETHER_CLOSESOCKET(fd);
        return -1;
    }
#if defined(_WIN32)
    u_long nb = 1;
    ioctlsocket(fd, FIONBIO, &nb);
#else
    int fl = fcntl(fd, F_GETFL, 0);
    if (fl >= 0) fcntl(fd, F_SETFL, fl | O_NONBLOCK);
#endif
    int32_t sh = sock_alloc(fd);
    if (sh <= 0) { AETHER_CLOSESOCKET(fd); return -1; }
    return sh;
}

int32_t aether_net_local_port(int32_t ls) {
    AeSockSlot *s = sock_resolve(ls);
    if (!s) return -1;
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    socklen_t len = (socklen_t)sizeof(addr);
    if (getsockname(s->fd, (struct sockaddr *)&addr, &len) != 0) return -1;
    return (int32_t)ntohs(addr.sin_port);
}

int32_t aether_net_accept(int32_t ls, int32_t timeout_ms) {
    AeSockSlot *s = sock_resolve(ls);
    if (!s) return -1;
    if (timeout_ms < 0) timeout_ms = 0;
#if defined(_WIN32)
    fd_set rfds;
    FD_ZERO(&rfds);
    FD_SET(s->fd, &rfds);
    struct timeval tv;
    tv.tv_sec = timeout_ms / 1000;
    tv.tv_usec = (timeout_ms % 1000) * 1000;
    int pr = select(0, &rfds, NULL, NULL, &tv);
    if (pr <= 0) return pr == 0 ? 0 : -1;
#else
    struct pollfd pfd;
    pfd.fd = s->fd;
    pfd.events = POLLIN;
    pfd.revents = 0;
    int pr = poll(&pfd, 1, timeout_ms);
    if (pr == 0) return 0;
    if (pr < 0) return (errno == EINTR) ? 0 : -1;
#endif
    struct sockaddr_in cli;
    socklen_t clen = (socklen_t)sizeof(cli);
    AETHER_SOCK_T cfd = accept(s->fd, (struct sockaddr *)&cli, &clen);
    if (cfd == AETHER_INVALID_SOCK) return 0;
    int one = 1;
    setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, (const char *)&one, sizeof(one));
    int32_t ch = sock_alloc(cfd);
    if (ch <= 0) { AETHER_CLOSESOCKET(cfd); return -1; }
    return ch;
}

int32_t aether_net_recv(int32_t cs, int32_t max_bytes, int32_t timeout_ms) {
    AeSockSlot *s = sock_resolve(cs);
    if (!s || max_bytes <= 0) return -1;
    if (max_bytes > 1048576) max_bytes = 1048576;
    if (timeout_ms < 0) timeout_ms = 0;
#if defined(_WIN32)
    fd_set rfds;
    FD_ZERO(&rfds);
    FD_SET(s->fd, &rfds);
    struct timeval tv;
    tv.tv_sec = timeout_ms / 1000;
    tv.tv_usec = (timeout_ms % 1000) * 1000;
    int pr = select(0, &rfds, NULL, NULL, &tv);
    if (pr == 0) return ah_make_cstr("");
    if (pr < 0) return -1;
#else
    struct pollfd pfd;
    pfd.fd = s->fd;
    pfd.events = POLLIN;
    pfd.revents = 0;
    int pr = poll(&pfd, 1, timeout_ms);
    if (pr == 0) return ah_make_cstr("");
    if (pr < 0) return (errno == EINTR) ? ah_make_cstr("") : -1;
#endif
    uint8_t *buf = (uint8_t *)malloc((size_t)max_bytes);
    if (!buf) return -1;
    int n = (int)recv(s->fd, (char *)buf, max_bytes, 0);
    if (n <= 0) { free(buf); return -1; }
    int32_t h = ah_make_bytes(buf, (size_t)n);
    free(buf);
    return h;
}

int32_t aether_net_send(int32_t cs, int32_t data_h) {
    AeSockSlot *s = sock_resolve(cs);
    if (!s) return -1;
    size_t len = 0U;
    uint8_t *buf = ah_dup_bytes(data_h, &len);
    if (!buf || len == 0U) { free(buf); return 0; }
    size_t sent = 0U;
    int flags = 0;
#if defined(MSG_NOSIGNAL)
    flags = MSG_NOSIGNAL;
#endif
    while (sent < len) {
        int chunk = (len - sent > 65536U) ? 65536 : (int)(len - sent);
        int n = (int)send(s->fd, (const char *)(buf + sent), chunk, flags);
        if (n <= 0) {
#if !defined(_WIN32)
            if (n < 0 && errno == EINTR) continue;
#endif
            free(buf);
            return -1;
        }
        sent += (size_t)n;
    }
    free(buf);
    return (int32_t)sent;
}

int32_t aether_net_close(int32_t sh) {
    AeSockSlot *s = sock_resolve(sh);
    if (!s) return -1;
    AETHER_CLOSESOCKET(s->fd);
    memset(s, 0, sizeof(*s));
    return 0;
}
