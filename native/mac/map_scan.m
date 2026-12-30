// Vela stores map and volume samples as IEEE binary64 words. Read their bits
// directly so the checks also cover subnormals, infinities and signaling NaNs.
#include <arm_neon.h>
#include <dispatch/dispatch.h>
#include <unistd.h>

static pid_t original;
__attribute__((constructor)) static void remember_process(void) { original = getpid(); }

static unsigned scan(const uint64_t *p, uint64_t n, int volume) {
    const uint64_t exponent = 0x7ff0000000000000ull;
    uint64x2_t nonfinite = vdupq_n_u64(0), negative = vdupq_n_u64(0);
    for (; n >= 2; n -= 2, p += 2) {
        uint64x2_t x = vld1q_u64(p);
        nonfinite |= vceqq_u64(x & vdupq_n_u64(exponent), vdupq_n_u64(exponent));
        if (volume) negative |= vcgtq_u64(x, vdupq_n_u64(1ull << 63));
    }
    if (vmaxvq_u32(vreinterpretq_u32_u64(nonfinite)) || (n && (*p & exponent) == exponent)) return 1;
    if (volume && (vmaxvq_u32(vreinterpretq_u32_u64(negative)) || (n && *p > (1ull << 63)))) return 2;
    return 0;
}

uint64_t vx_ext_hostMapScan(const uint64_t *words, uint64_t len, uint64_t start, uint64_t n, uint64_t volume) {
    if (start > len || n > len - start) return 1;
    const uint64_t *p = words + start;
    const uint64_t chunk = (2 * 1024 * 1024) / sizeof(*p);
    if (n <= chunk || getpid() != original) return scan(p, n, volume != 0);
    // A forked worker must never enter libdispatch. Limit the parent to 32
    // independent ranges and give non-finite data precedence over negatives.
    size_t count = (n + chunk - 1) / chunk;
    if (count > 32) count = 32;
    unsigned flags[32], *out = flags;
    dispatch_apply(count, DISPATCH_APPLY_AUTO, ^(size_t i) {
        uint64_t from = i * n / count;
        out[i] = scan(p + from, (i + 1) * n / count - from, volume != 0);
    });
    unsigned bad = 0;
    for (size_t i = 0; i < count; ++i) bad |= flags[i];
    return bad & 1 ? 1 : bad;
}
