// The path queue uses a depth-first split. Each dimension starts at most
// 512, so halving the longer edge down to 16 takes at most ten levels.
#pragma once
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

enum { WIDE_TILE = 512, WIDE_RETRIES = 64 };
struct WideTile { uint64_t x, y, w, h; };
struct WideQueue {
    struct WideTile tiles[16];
    unsigned count, retries;
    uint64_t cap, lastArea;
    double lastSeconds;
    bool saturated;
};

static inline uint64_t wide_segments(bool recent, uint64_t cuts) {
    if (recent) return (cuts >= 1024 ? 1ull : cuts >= 256 ? 4ull : cuts >= 64 ? 16ull : 512ull) << 20;
    return (cuts >= 1024 ? 64ull : cuts >= 256 ? 128ull : cuts >= 64 ? 256ull : cuts ? 512ull : 2048ull) << 10;
}

static inline bool wide_split(struct WideQueue *q, struct WideTile t, bool retry) {
    if (q->count > 14 || (t.w <= 16 && t.h <= 16) || (retry && q->retries >= WIDE_RETRIES)) return false;
    struct WideTile other = t;
    if (t.w >= t.h) {
        t.w /= 2;
        other.x += t.w;
        other.w -= t.w;
    } else {
        t.h /= 2;
        other.y += t.h;
        other.h -= t.h;
    }
    q->tiles[q->count++] = other;
    q->tiles[q->count++] = t;
    if (retry) {
        ++q->retries;
        uint64_t cap = other.w * other.h;
        if (cap < q->cap) q->cap = cap;
    }
    return true;
}

// A timed-out path batch can have written any subset of the tile. Clear
// that rectangle alone. Each child starts at sample zero and ignores Kept.
static inline bool wide_retry(struct WideQueue *q, struct WideTile t, uint32_t *out, uint64_t width, uint64_t words) {
    if (!wide_split(q, t, true)) return false;
    for (uint64_t row = t.y; row < t.y + t.h; ++row)
        memset(out + (row * width + t.x) * words, 0, t.w * words * sizeof(*out));
    return true;
}

static inline void wide_observe(struct WideQueue *q, bool recent, uint64_t cuts, uint64_t area, double seconds) {
    const uint64_t floor = recent ? 16384 : 4096;
    const double limit = recent ? (cuts >= 64 ? 0.25 : 0.5) : 0.2;
    if (q->saturated || seconds <= limit || q->cap <= floor) return;
    if (area * 5 <= q->lastArea * 3 && seconds >= 0.8 * q->lastSeconds) {
        q->saturated = true;
        return;
    }
    q->lastArea = area;
    q->lastSeconds = seconds;
    uint64_t cap = (uint64_t)(area * (recent ? 0.25 : 0.15) / seconds);
    if (cap < floor) cap = floor;
    if (cap < q->cap) q->cap = cap;
}
