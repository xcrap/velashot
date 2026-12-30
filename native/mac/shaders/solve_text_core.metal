// The font table accessors in packages/font take bytes. Keep them packed,
// including padding at the end of the last word. A short table invalidates
// the run without reading past the font's final byte.
struct FontBytes {
    const device uint *data;
    uint len;
    thread bool *bad;
    uint operator[](uint i) const {
        if (i >= len) { *bad = true; return 0; }
        return data[i >> 2] >> ((i & 3) * 8) & 255;
    }
};

struct FontPairs {
    const device uint *pairs;
    uint len;
    uint operator[](uint i) const { return pairs[i]; }
};

static float font_adjusted(FontBytes d, uint parent, uint record, uint format, thread uint *variation);

// @translated

// Device offsets are evaluated in double precision back on the CPU.
static float font_adjusted(FontBytes d, uint parent, uint record, uint format, thread uint *variation) {
    if (variation && (format & 64)) {
        uint off = font_b16(d, record + 2 * font_bitCount(format & 63));
        if (off) *variation = parent + off;
    }
    return (format & 4) ? font_s16(d, record + 2 * font_bitCount(format & 3)) : 0.f;
}

// @kernel glyphs: data=buffer codes=buffer glyphs=buffer bytes=whole cmap=whole
static void text_glyphs(device uint *data, device uint *codes, device uint *glyphs, uint bytes, uint cmap, uint index_) {
    bool bad = false;
    FontBytes d{data, bytes, &bad};
    // Bound format 12's binary search before its indices become 32-bit words.
    if (font_b16(d, cmap) == 12 && (cmap + 16 > bytes || font_b32(d, cmap + 12) > (bytes - cmap - 16) / 12)) {
        glyphs[index_] = 0xffffffffu;
        return;
    }
    uint g = font_glyphOf(d, cmap, codes[index_]);
    glyphs[index_] = (bad || g > 65535) ? 0xffffffffu : g;
}

// @kernel metrics: data=buffer glyphs=buffer pairs=buffer result=buffer bytes=whole hmtx=whole count=whole many=whole
static void text_metrics(device uint *data, device uint *glyphs, device uint *pairs, device uint *result, uint bytes, uint hmtx, uint count, uint many, uint index_) {
    bool bad = false;
    FontBytes d{data, bytes, &bad};
    uint g = glyphs[index_];
    uint width = font_b16(d, hmtx + 4 * min(g, count - 1));
    float kern = index_ ? font_kerning(d, FontPairs{pairs, many}, glyphs[index_ - 1], g, (thread uint *)nullptr) : 0.f;
    result[2 * index_] = bad || g > 65535 ? 0xffffffffu : (width << 16 | g);
    result[2 * index_ + 1] = uint(int(kern));
}

// @kernel kern: data=buffer glyphs=buffer pairs=buffer result=buffer bytes=whole many=whole
static void text_kern(device uint *data, device uint *glyphs, device uint *pairs, device uint *result, uint bytes, uint many, uint index_) {
    bool bad = false;
    FontBytes d{data, bytes, &bad};
    uint variation = 0;
    float delta = font_kerning(d, FontPairs{pairs, many}, glyphs[index_], glyphs[index_ + 1], &variation);
    result[2 * index_] = uint(int(delta));
    result[2 * index_ + 1] = bad ? 0xffffffffu : variation;
}
