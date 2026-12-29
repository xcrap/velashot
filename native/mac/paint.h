// Index runs of premultiplied ink for the paintSpans kernel. Each group of
// 32 pixels sees only the runs that touch it, in the order they were drawn.
#ifndef VELASHOT_PAINT_H
#define VELASHOT_PAINT_H
#include <stdint.h>
#include <string.h>

enum { PAINT_TILE = 32, PAINT_RUNS = 32768, PAINT_LINKS = 262144 };
typedef struct {
    uint32_t first, stop;
    float r, g, b, a, keep;
} PaintRun;

typedef struct {
    uint32_t count, links, firstTile, lastTile;
    PaintRun runs[PAINT_RUNS];
} PaintList;

// A run can cross a row boundary. The caller has checked its two ends.
static inline int paint_add(PaintList *list, PaintRun run) {
    uint32_t lo = run.first / PAINT_TILE, hi = (run.stop - 1) / PAINT_TILE;
    uint32_t n = hi - lo + 1;
    if (list->count == PAINT_RUNS || n > PAINT_LINKS - list->links) return 0;
    if (!list->count || lo < list->firstTile) list->firstTile = lo;
    if (!list->count || hi > list->lastTile) list->lastTile = hi;
    list->links += n;
    list->runs[list->count++] = run;
    return 1;
}

static inline uint32_t paint_tiles(const PaintList *list) {
    return list->lastTile - list->firstTile + 1;
}

static inline size_t paint_bytes(const PaintList *list) {
    return sizeof(PaintRun) * list->count + sizeof(uint32_t) * (paint_tiles(list) + 1 + list->links);
}

// Offsets into the list of run numbers, then the numbers, then the runs.
// Fill backwards so the prefix sums become the start of each tile's slice.
static inline void paint_pack(const PaintList *list, uint32_t *out) {
    uint32_t n = paint_tiles(list);
    memset(out, 0, (n + 1) * sizeof *out);
    for (uint32_t i = 0; i < list->count; i++) {
        const PaintRun *r = list->runs + i;
        for (uint32_t t = r->first / PAINT_TILE; t <= (r->stop - 1) / PAINT_TILE; t++)
            out[t - list->firstTile]++;
    }
    out[0] += n + 1;
    for (uint32_t t = 1; t <= n; t++) out[t] += out[t - 1];
    for (uint32_t i = list->count; i > 0; i--) {
        const PaintRun *r = list->runs + i - 1;
        for (uint32_t t = r->first / PAINT_TILE; t <= (r->stop - 1) / PAINT_TILE; t++)
            out[--out[t - list->firstTile]] = i - 1;
    }
    memcpy(out + out[n], list->runs, list->count * sizeof(PaintRun));
}
#endif
