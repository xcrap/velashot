// Drawing: the canvas, the shutter, shapes, text and the bytes of a frame. For packages/gpupaint.
// Canvases come with their header, so pixels begin at word 8, which is the third float4.

static bool4 paint_wild(uint4 bits) { return (bits & 0x7F800000u) == 0x7F800000u; }

// ---- The shutter, for canvas.gather and film.polish ----

// Four channels of sum += c * weight. One that is infinite or not a number adds nothing and
// counts in the register `place`.
// @kernel gather: sum=buffer c=buffer words=whole weight=real place=whole
static void paint_gather(device uint *sum, device uint *c, device uint *held_, uint words, float weight, uint place, uint index_) {
    uint at = 8 + index_ * 4;
    uint4 bits = ((device uint4 *)c)[2 + index_];
    bool4 real = uint4(at, at + 1, at + 2, at + 3) < words, drop = paint_wild(bits);
    device float4 &to = ((device float4 *)sum)[2 + index_];
    to += select(as_type<float4>(bits), float4(0.f), drop || !real) * weight;
    if (any(drop && real)) atomic_fetch_add_explicit((device atomic_uint *)(held_ + place), popcount(uint(dot(float4(drop && real), float4(1.f, 2.f, 4.f, 8.f)))), memory_order_relaxed);
}

// The register becomes 1 when two canvases differ in four channels, as numbers with their bits.
// @kernel differ: a=buffer b=buffer words=whole place=whole
static void paint_differ(device uint *a, device uint *b, device uint *held_, uint words, uint place, uint index_) {
    uint at = 8 + index_ * 4;
    bool4 real = uint4(at, at + 1, at + 2, at + 3) < words;
    if (any((((device uint4 *)a)[2 + index_] != ((device uint4 *)b)[2 + index_]) && real)) atomic_store_explicit((device atomic_uint *)(held_ + place), 1u, memory_order_relaxed);
}

// The colors of a plate for the finish of a film, and back.
// @kernel undress: plate=buffer c=buffer
static void paint_undress(device uint *plate, device uint *c, uint index_) { ((device packed_uint3 *)(c + 8))[index_] = ((device uint4 *)plate)[2 + index_].xyz; }
// @kernel dress: plate=buffer c=buffer
static void paint_dress(device uint *plate, device uint *c, uint index_) { *(device packed_uint3 *)((device uint4 *)plate + 2 + index_) = ((device packed_uint3 *)(c + 8))[index_]; }

// ---- Movie bytes. native/frame.c and Bloodshot's src/mac/shaders/canvas_film.metal.inc ----
// table is the CPU's sRGB curve sampled at squared distances. The layout numbers
// follow encode.Layout. Write the final bytes directly, including a partial last word.
static float paint_coded(device float *table, float x) {
    if (!(x > 0.f)) return 0.f;
    if (x >= 1.f) return 1.f;
    if (x <= 0.0031308f) return x * 12.92f;
    float u = sqrt(x) * 4096.f;
    uint i = uint(u);
    return table[i] + (table[i + 1] - table[i]) * (u - float(i));
}

static uint paint_pcg(uint v) {
    uint s = v * 747796405u + 2891336453u;
    uint w = ((s >> ((s >> 28) + 4)) ^ s) * 277803737u;
    return (w >> 22) ^ w;
}

static float paint_noise(uint x, uint y, uint channel, uint plain) {
    if (plain) return 0.5f;
    return float(paint_pcg(paint_pcg(paint_pcg(x) + y) + channel) >> 8) * (1.f / 16777216.f);
}

struct PaintYcc { float y, b, r; };

static PaintYcc paint_ycc(float r, float g, float b) {
    float y = 0.2126f * r + 0.7152f * g + 0.0722f * b;
    return PaintYcc{y, (b - y) * (1.f / 1.8556f), (r - y) * (1.f / 1.5748f)};
}

// RGB16, AYUV16, BGRA8 and RGBA16. Only the two alpha layouts want straight color.
// @kernel filmPixels: c=floats table=floats out=buffer width=whole channels=whole kind=whole plain=whole
static void paint_pixels(device float *c, device float *table, device uint *out, uint width, uint channels, uint kind, uint plain, uint index_) {
    device float *p = c + 8 + index_ * channels;
    float alpha = channels == 4 ? clamp(p[3], 0.f, 1.f) : 1.f;
    float k = (kind != 3 && kind != 5) || alpha == 1.f ? 1.f : alpha * 65535.f >= 0.5f ? 1.f / alpha : 0.f;
    float rgb[3];
    for (uint j = 0; j < 3; j++) rgb[j] = paint_coded(table, p[j] * k);
    if (kind == 4) {
        float n = paint_noise(index_ % width, index_ / width, 0, plain);
        uint pixel = 0xff000000u;
        for (uint j = 0; j < 3; j++) {
            float v = rgb[j] * 255.f, nearest = round(v);
            uint code = uint(abs(v - nearest) < 0.0625f ? nearest : floor(v + n));
            pixel |= code << (16 - 8 * j);
        }
        out[index_] = pixel;
    } else {
        device ushort *to = (device ushort *)out + index_ * (kind == 0 ? 3 : 4);
        if (kind == 3) {
            PaintYcc v = paint_ycc(rgb[0], rgb[1], rgb[2]);
            to[0] = ushort(alpha * 65535.f + 0.5f);
            to[1] = ushort((16.f + 219.f * v.y) * 256.f + 0.5f);
            to[2] = ushort((128.f + 224.f * v.b) * 256.f + 0.5f);
            to[3] = ushort((128.f + 224.f * v.r) * 256.f + 0.5f);
        } else {
            for (uint j = 0; j < 3; j++) to[j] = ushort(rgb[j] * 65535.f + 0.5f);
            if (kind == 5) to[3] = ushort(alpha * 65535.f + 0.5f);
        }
    }
}

static PaintYcc paint_sample(device float *p, device float *table) {
    return paint_ycc(paint_coded(table, p[0]), paint_coded(table, p[1]), paint_coded(table, p[2]));
}

static void paint_store(device uint *out, uint at, float value, bool deep) {
    if (deep) ((device ushort *)out)[at] = ushort(uint(value) << 6);
    else ((device uchar *)out)[at] = uchar(value);
}

// One thread owns a 2 by 2 block, with chroma centered on the left column.
// @kernel film420: c=floats table=floats out=buffer width=whole height=whole channels=whole kind=whole plain=whole
static void paint_420(device float *c, device float *table, device uint *out, uint width, uint height, uint channels, uint kind, uint plain, uint index_) {
    uint x = (index_ * 2) % width, y = (index_ * 2 / width) * 2;
    bool deep = kind == 2;
    float scale = deep ? 4.f : 1.f;
    float cb = 0.f, cr = 0.f;
    for (uint j = 0; j < 2; j++) {
        uint at = (y + j) * width + x;
        PaintYcc side = paint_sample(c + 8 + (x ? at - 1 : at) * channels, table);
        cb += 0.125f * side.b;
        cr += 0.125f * side.r;
        for (uint i = 0; i < 2; i++) {
            PaintYcc v = paint_sample(c + 8 + (at + i) * channels, table);
            float k = i ? 0.125f : 0.25f;
            cb += k * v.b;
            cr += k * v.r;
            float code = floor((16.f + 219.f * v.y) * scale + paint_noise(x + i, y + j, 0, plain));
            paint_store(out, at + i, min(code, 235.f * scale), deep);
        }
    }
    uint at = width * height + index_ * 2;
    float b = floor((128.f + 224.f * cb) * scale + paint_noise(x, y, 1, plain));
    float r = floor((128.f + 224.f * cr) * scale + paint_noise(x, y, 2, plain));
    paint_store(out, at, clamp(b, 16.f * scale, 240.f * scale), deep);
    paint_store(out, at + 1, clamp(r, 16.f * scale, 240.f * scale), deep);
}

// ---- Ordered fills, shapes, glyphs and stage ink. See native/mac/paint.h. ----
// No two threads write the same pixel. Only one thread needs its original
// value, even if a dozen glyphs or translucent panels overlap there.
struct PaintRun {
    uint first, stop;
    float r, g, b, a, keep;
};

static void paint_pixel(device float *c, device const uint *list, uint base, uint pixels, uint channels, uint tiles, uint index_) {
    uint i = base + index_;
    if (i >= pixels) return;
    uint tile = index_ / 32;
    uint from = list[tile], to = list[tile + 1];
    if (from == to) return;
    device const PaintRun *runs = (device const PaintRun *)(list + list[tiles]);
    device float *p = c + 8 + i * channels;
    // A solid first fill can be the first write to an uncleared canvas.
    // The run might cover only a few of the pixels assigned to this tile.
    PaintRun first = runs[list[from]];
    float r, g, b, a;
    if (first.keep == 0.f && i >= first.first && i < first.stop) {
        r = first.r;
        g = first.g;
        b = first.b;
        a = first.a;
        from++;
    } else {
        r = p[0];
        g = p[1];
        b = p[2];
        a = channels == 4 ? p[3] : 0.f;
    }
    for (uint j = from; j < to; j++) {
        PaintRun ink = runs[list[j]];
        if (i < ink.first || i >= ink.stop) continue;
        if (ink.keep == 0.f) {
            r = ink.r;
            g = ink.g;
            b = ink.b;
            a = ink.a;
        } else {
            r = r * ink.keep + ink.r;
            g = g * ink.keep + ink.g;
            b = b * ink.keep + ink.b;
            a = a * ink.keep + ink.a;
        }
    }
    p[0] = r;
    p[1] = g;
    p[2] = b;
    if (channels == 4) p[3] = a;
}

kernel void paintSpans(device float *c [[buffer(0)]], device const uint *list [[buffer(1)]],
                       constant uint *args [[buffer(2)]], uint index_ [[thread_position_in_grid]]) {
    paint_pixel(c, list, args[0], args[1], args[2], args[3], index_);
}

// A PNG scanline starts with a filter byte. Pack in linear order while
// the canvas is still resident. The second word in a bucket is the first
// representable float that rounds to the next sRGB code.
// @kernel stillRgb: c=floats table=buffer out=buffer width=whole
static void paint_still(device float *c, device uint *table, device uint *out, uint width, uint index_) {
    uint y = index_ / width;
    device uchar *row = (device uchar *)out + y + index_ * 3;
    if (index_ == y * width) row[0] = 0;
    for (uint j = 0; j < 3; j++) {
        float x = clamp(c[8 + 3 * index_ + j], 0.f, 1.f);
        uint bucket = uint(x * 4096.f) * 2;
        row[j + 1] = uchar(table[bucket] + uint(x >= as_type<float>(table[bucket + 1])));
    }
}
