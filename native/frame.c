// Turns a linear-light canvas into the pixels an encoder or a window takes.
// The transfer, matrix, chroma position and noise follow bloodshot
// src/mac/shaders/canvas_film.metal.inc. Plain C, so forked workers can call it.
#include "vela.h"
#include <math.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

// Matches encode.Layout in packages/encode.
enum { RGB16, YUV420, YUV420_10, AYUV16, BGRA8, RGBA16 };
enum { STEPS = 4096 };

// The sRGB curve is almost straight over the square root of the light, so a
// line between 4096 points stays within a ten-thousandth of an 8-bit step.
static float curve[STEPS + 2];

static void fill_curve(void) {
    if (curve[STEPS] != 0) return;
    for (int i = 0; i <= STEPS + 1; i++) {
        double u = (double)i / STEPS, x = u * u;
        curve[i] = (float)(x <= 0.0031308 ? x * 12.92 : 1.055 * pow(x, 1.0 / 2.4) - 0.055);
    }
    curve[STEPS] = curve[STEPS + 1] = 1;
}

static inline float coded(float x) {
    if (!(x > 0)) return 0;
    if (x >= 1) return 1;
    if (x <= 0.0031308f) return x * 12.92f;
    float u = sqrtf(x) * STEPS;
    int i = (int)u;
    return curve[i] + (curve[i + 1] - curve[i]) * (u - (float)i);
}

static inline float light(uint64_t bits) {
    double x;
    memcpy(&x, &bits, sizeof x);
    return (float)x;
}

static inline uint32_t pcg(uint32_t v) {
    uint32_t s = v * 747796405u + 2891336453u;
    uint32_t w = ((s >> ((s >> 28) + 4)) ^ s) * 277803737u;
    return (w >> 22) ^ w;
}

// Without noise every value goes to the nearest code.
static bool plain;
void vx_ext_hostPlain(uint64_t on) { plain = on != 0; }

// The same samples and rounding mode for the GPU's movie kernels.
const float *velashot_frame_curve(size_t *bytes, bool *undithered) {
    fill_curve();
    *bytes = sizeof curve;
    *undithered = plain;
    return curve;
}

// Fixed to the screen and uniform in [0, 1).
static inline float noise(uint32_t x, uint32_t y, uint32_t channel) {
    if (plain) return 0.5f;
    return (float)(pcg(pcg(pcg(x) + y) + channel) >> 8) * (1.0f / 16777216.0f);
}

// A channel that sits on a code keeps it, so flat colours stay clean.
static inline float settle(float v, float n) {
    float near = roundf(v);
    return fabsf(v - near) < 0.0625f ? near : floorf(v + n);
}

typedef struct { float y, b, r; } Ycc;

static inline Ycc ycc(const float *c) {
    float y = 0.2126f * c[0] + 0.7152f * c[1] + 0.0722f * c[2];
    return (Ycc){y, (c[2] - y) * (1.0f / 1.8556f), (c[0] - y) * (1.0f / 1.5748f)};
}

static inline float limit(float x, float low, float high) { return x < low ? low : x > high ? high : x; }

// Chroma sits on the left column between two rows, where players expect it.
static void subsampled(const float *rgb, uint8_t *out, uint32_t w, uint32_t h, int depth) {
    const float scale = (float)(1 << (depth - 8));
    const size_t word = depth == 8 ? 1 : 2, shift = 16 - (size_t)depth;
    uint8_t *chroma = out + (size_t)w * h * word;
    for (uint32_t y = 0; y < h; y += 2)
        for (uint32_t x = 0; x < w; x += 2) {
            float cb = 0, cr = 0;
            for (uint32_t j = 0; j < 2; j++) {
                const float *row = rgb + (size_t)(y + j) * w * 3;
                Ycc side = ycc(row + (x ? x - 1 : 0) * 3);
                cb += 0.125f * side.b;
                cr += 0.125f * side.r;
                for (uint32_t i = 0; i < 2; i++) {
                    Ycc v = ycc(row + (x + i) * 3);
                    float k = i ? 0.125f : 0.25f;
                    cb += k * v.b;
                    cr += k * v.r;
                    float code = fminf(floorf((16 + 219 * v.y) * scale + noise(x + i, y + j, 0)), 235 * scale);
                    size_t at = (size_t)(y + j) * w + x + i;
                    if (depth == 8) out[at] = (uint8_t)code;
                    else ((uint16_t *)out)[at] = (uint16_t)((unsigned)code << shift);
                }
            }
            float b = limit(floorf((128 + 224 * cb) * scale + noise(x, y, 1)), 16 * scale, 240 * scale);
            float r = limit(floorf((128 + 224 * cr) * scale + noise(x, y, 2)), 16 * scale, 240 * scale);
            size_t at = (size_t)(y / 2) * w + x;
            if (depth == 8) {
                chroma[at] = (uint8_t)b;
                chroma[at + 1] = (uint8_t)r;
            } else {
                ((uint16_t *)chroma)[at] = (uint16_t)((unsigned)b << shift);
                ((uint16_t *)chroma)[at + 1] = (uint16_t)((unsigned)r << shift);
            }
        }
}

// Bytes in a frame, or zero for a size the layout cannot hold.
uint64_t vx_ext_hostFrameSize(uint64_t width, uint64_t height, uint64_t layout) {
    if (!width || !height || width > 16384 || height > 16384) return 0;
    uint64_t n = width * height;
    bool odd = (width | height) & 1;
    switch (layout) {
        case RGB16: return n * 6;
        case YUV420: return odd ? 0 : n * 3 / 2;
        case YUV420_10: return odd ? 0 : n * 3;
        case AYUV16: case RGBA16: return n * 8;
        case BGRA8: return n * 4;
        default: return 0;
    }
}

// Convert a canvas, or a plate with alpha. An empty buffer means a layout that
// does not fit the picture.
vx_buffer vx_ext_hostFrame(const uint64_t *canvas, uint64_t len, uint64_t layout) {
    const uint64_t w = len >= 8 ? canvas[0] : 0, h = len >= 8 ? canvas[1] : 0;
    const uint64_t size = vx_ext_hostFrameSize(w, h, layout);
    const uint64_t channels = len >= 8 && canvas[4] == 4 ? 4 : 3;
    vx_buffer none = {calloc(1, 1), 0};
    if (!size || len < 8 + w * h * channels) return none;
    uint8_t *out = malloc(size);
    float *rgb = malloc(w * h * 3 * sizeof(float));
    if (!out || !rgb) abort();
    fill_curve();
    const uint64_t *from = canvas + 8;
    for (uint64_t i = 0; i < w * h; i++) {
        float alpha = channels == 4 ? limit(light(from[i * 4 + 3]), 0, 1) : 1;
        // The layouts with alpha take unassociated colour.
        float k = (layout != AYUV16 && layout != RGBA16) || alpha == 1 ? 1 : alpha * 65535 >= 0.5f ? 1 / alpha : 0;
        for (int c = 0; c < 3; c++) rgb[i * 3 + c] = coded(light(from[i * channels + c]) * k);
        if (layout == AYUV16) ((uint16_t *)out)[i * 4] = (uint16_t)(alpha * 65535 + 0.5f);
        if (layout == RGBA16) {
            uint16_t *to = (uint16_t *)out + i * 4;
            for (int c = 0; c < 3; c++) to[c] = (uint16_t)(rgb[i * 3 + c] * 65535 + 0.5f);
            to[3] = (uint16_t)(alpha * 65535 + 0.5f);
        }
    }
    if (layout == YUV420 || layout == YUV420_10) subsampled(rgb, out, (uint32_t)w, (uint32_t)h, layout == YUV420 ? 8 : 10);
    if (layout == RGB16)
        for (uint64_t i = 0; i < w * h * 3; i++) ((uint16_t *)out)[i] = (uint16_t)(rgb[i] * 65535 + 0.5f);
    if (layout == AYUV16)
        for (uint64_t i = 0; i < w * h; i++) {
            Ycc v = ycc(rgb + i * 3);
            uint16_t *to = (uint16_t *)out + i * 4;
            to[1] = (uint16_t)((16 + 219 * v.y) * 256 + 0.5f);
            to[2] = (uint16_t)((128 + 224 * v.b) * 256 + 0.5f);
            to[3] = (uint16_t)((128 + 224 * v.r) * 256 + 0.5f);
        }
    if (layout == BGRA8)
        for (uint32_t y = 0; y < h; y++)
            for (uint32_t x = 0; x < w; x++) {
                const float *c = rgb + ((size_t)y * w + x) * 3;
                uint8_t *to = out + ((size_t)y * w + x) * 4;
                float n = noise(x, y, 0);
                for (int k = 0; k < 3; k++) to[2 - k] = (uint8_t)settle(c[k] * 255, n);
                to[3] = 255;
            }
    free(rgb);
    free(none.data);
    return (vx_buffer){out, size};
}
