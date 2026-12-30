// Conversion and cache keys for the shared, packed Metal scene.
#pragma once
#include <arm_neon.h>
#include <dispatch/dispatch.h>
#include <math.h>
#include <string.h>

enum { WIDE_CHUNK = (2 * 1024 * 1024) / sizeof(uint64_t) };

static inline uint64_t digest(const uint64_t *w, uint64_t n) {
    uint64_t h = 0x9E3779B97F4A7C15ull ^ n;
    for (uint64_t i = 0; i < n; i++) {
        h = (h ^ w[i]) * 0xBF58476D1CE4E5B9ull;
        h ^= h >> 29;
    }
    return h;
}

// Keep the order of the chunks independent of the worker count.
static inline uint64_t wide_digest(const uint64_t *w, uint64_t n) {
    if (n <= WIDE_CHUNK) return digest(w, n);
    uint64_t keys[32], *out = keys;
    size_t count = (n + WIDE_CHUNK - 1) / WIDE_CHUNK;
    if (count > 32) count = 32;
    dispatch_apply(count, DISPATCH_APPLY_AUTO, ^(size_t i) {
        uint64_t start = n * i / count;
        out[i] = digest(w + start, n * (i + 1) / count - start);
    });
    return digest(keys, count);
}

// Packed scenes mix integer indices and binary64 values. Keep all raw words
// with an empty high half, and clamp extreme finite values just as before.
static inline uint32_t narrow(uint64_t x) {
    if (!(x >> 32)) return (uint32_t)x;
    double v;
    memcpy(&v, &x, sizeof v);
    float f = (float)v;
    if (isfinite(v)) {
        if (!isfinite(f)) f = v > 0 ? 3.4e38f : -3.4e38f;
        else if (v != 0 && fabsf(f) < 1.2e-38f) f = v > 0 ? 1.2e-38f : -1.2e-38f;
    }
    uint32_t bits;
    memcpy(&bits, &f, sizeof bits);
    return bits;
}

static inline void wide_pack(uint32_t *to, const uint64_t *w, uint64_t n) {
    uint64_t k = 0;
    for (; k + 4 <= n; k += 4) {
        uint64x2_t a = vld1q_u64(w + k), b = vld1q_u64(w + k + 2);
        uint32x4_t hi = vuzp2q_u32(vreinterpretq_u32_u64(a), vreinterpretq_u32_u64(b));
        uint32x4_t small = vceqzq_u32(hi);
        uint32x4_t magnitude = hi & vdupq_n_u32(0x7fffffff);
        // Only convert normal values comfortably within the single-precision
        // range in bulk. The scalar path handles the exact clamp boundaries.
        uint32x4_t normal = vcleq_u32(magnitude - vdupq_n_u32(0x38200000), vdupq_n_u32(0x47e00000 - 0x38200000));
        if (!vminvq_u32(normal | small)) {
            for (int j = 0; j < 4; ++j) to[k + j] = narrow(w[k + j]);
            continue;
        }
        float32x4_t values = vcombine_f32(vcvt_f32_f64(vreinterpretq_f64_u64(a)), vcvt_f32_f64(vreinterpretq_f64_u64(b)));
        uint32x4_t lo = vuzp1q_u32(vreinterpretq_u32_u64(a), vreinterpretq_u32_u64(b));
        vst1q_u32(to + k, vbslq_u32(small, lo, vreinterpretq_u32_f32(values)));
    }
    for (; k < n; ++k) to[k] = narrow(w[k]);
}

static inline void wide_copy(uint32_t *to, const uint64_t *w, uint64_t n) {
    if (n <= WIDE_CHUNK) return wide_pack(to, w, n);
    dispatch_apply((n + WIDE_CHUNK - 1) / WIDE_CHUNK, DISPATCH_APPLY_AUTO, ^(size_t i) {
        uint64_t k = i * WIDE_CHUNK;
        wide_pack(to + k, w + k, n - k < WIDE_CHUNK ? n - k : WIDE_CHUNK);
    });
}
