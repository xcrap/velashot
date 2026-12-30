// Shared by gpu_wide.m and shaders/wide.metal. Only 4-byte scalars, so C and
// Metal agree on every offset without padding rules.
#ifndef VELASHOT_WIDE_ABI_H
#define VELASHOT_WIDE_ABI_H
#ifdef __METAL_VERSION__
typedef uint wide_uint;
#else
#include <stdint.h>
typedef uint32_t wide_uint;
#endif

#define WIDE_NONE 0xFFFFFFFFu
// Independent motion flags shared by the instance builder and Metal traversal.
#define WIDE_TRANSFORMS 1
#define WIDE_PRIMITIVES 2
// Words that a pixel keeps between batches of samples: the sums of
// tracewide.pixel, then what else its loop carries.
#define WIDE_SUMS 80
#define WIDE_STATE 112

struct WideParams {
    wide_uint width, height, words, plate;
    wide_uint x, y, first, count;    // The tile, and the samples to add to it
    wide_uint tile, last, turn;            // Its width; 1 writes the film
};

// What an instance of Metal's structure stands for. `order` is the place in the
// list of triangles for placed meshes, which are grouped by who sees them.
struct WidePlaced {
    wide_uint object, first, order, spare;
};
#endif
