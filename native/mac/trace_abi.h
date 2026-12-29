// Shared by gpu_trace.m and shaders/trace.metal. Only 4-byte scalars, so C and
// Metal agree on every offset without padding rules.
#ifndef VELASHOT_TRACE_ABI_H
#define VELASHOT_TRACE_ABI_H
#ifdef __METAL_VERSION__
typedef uint abi_uint;
#else
#include <stdint.h>
typedef uint32_t abi_uint;
#endif

#define TRACE_AXES 96
#define TRACE_NET 1024
#define TRACE_MISSED 0xFFFFFFFFu
#define TRACE_MIXED 0xFFFFFFFEu

struct TraceCamera {
    float eye[3], right[3], up[3], forward[3];
    float focus, slope, lens, pad;
};

struct TraceParams {
    abi_uint width, height, samples, bounces;
    abi_uint seedLow, seedHigh, lights, passes, means;
    float exposure, env[3];
    float firefly, normalSpread, depthSpread, coverage;
    struct TraceCamera open, close;
};

// One tile of the picture and the samples to add to it, or one filter pass.
struct TraceTile {
    abi_uint x, y, width, height;
    abi_uint first, count, pass, last;
};

struct TraceMaterial {
    float albedo[3], metallic, roughness, ior, coat, coatRoughness, coatIor, emission[3];
};

struct TraceLight {
    float center[3], u[3], v[3], normal[3], radiance[3], area;
    float chance, running;
};

// Everything a pixel keeps between batches of samples. The two brightest
// samples stay out of the sums until the end, which loses no precision to them.
struct TraceState {
    float sum[8], top[12], third;
    float guide[9];
    abi_uint seen, far, id;
};

// The first hit of a pixel, averaged over its samples.
struct TraceGuide {
    float normal[3], depth, tint[3], rough, second;
    abi_uint id;
};
#endif
