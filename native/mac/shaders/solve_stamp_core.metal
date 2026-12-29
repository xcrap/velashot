// Stamps, clouds and waves. For packages/gpustamp.

// ---- For packages/stamp and its relatives ----

// Interleaved gradient noise of whole numbers, which decides where a print has a dot. A
// float would lose the digits that matter, so this counts in parts of 2^64.
static uint stamp_dot(uint x, uint y, ulong times) {
    ulong a = 1237971324963329280ul * x + 107676412169853712ul * y;
    return uint((a >> 32) * times >> 26);
}

static float stamp_ign(float x, float y) {
    // Whole parts exactly, and what is left as a float.
    float i = floor(x), j = floor(y), rest = fract(0.06711056f * (x - i) + 0.00583715f * (y - j));
    ulong a = 1237971324963329280ul * uint(i) + 107676412169853712ul * uint(j) + (ulong(rest * 0x1p24f) << 40);
    return float(uint((a >> 32) * 3555623499ul >> 26)) * 0x1p-32f;
}

static float stampcloud_jitter(uint x, uint y) { return float(stamp_dot(x, y, 3555561832ul)) * 0x1p-32f; }

// Single precision already gives the rounding of stamp.narrow. The product
// involving q stays unrounded until the sum, as it does in stamp.hash.
static float stamp_hash(float x, float y) {
    float p = fract(x * 123.34f), q = fract(y * 456.21f);
    float v = fma(q, q + 45.32f, p * (p + 45.32f));
    return fract((p + v) * (q + v));
}

// Each thread visits a cell only once. The CPU memo is never read here.
template <typename M>
static float stamp_noise(float x, float y, M memo, uint octave) {
    float i = floor(x), j = floor(y);
    float u = x - i, v = y - j;
    u = u * u * (3.f - 2.f * u);
    v = v * v * (3.f - 2.f * v);
    float a = stamp_hash(i, j), b = stamp_hash(i, j + 1.f);
    a += (stamp_hash(i + 1.f, j) - a) * u;
    b += (stamp_hash(i + 1.f, j + 1.f) - b) * u;
    return a + (b - a) * v;
}

// The CPU adds 1025 whole tiles before taking an unsigned column and row.
// A float at that scale loses the fine motion of ink. Wrap the signed texel
// indices instead, keeping the fraction of the original coordinates.
static float stampink_tap(device uint *cloth, float u, float v, uint channel) {
    float x = u * 128.f - 0.5f, y = v * 128.f - 0.5f;
    uint i = uint(int(floor(x))), j = uint(int(floor(y)));
    uint left = (i & 127u) * 4, right = ((i + 1u) & 127u) * 4;
    uint top = (j & 127u) * 512 + channel, low = ((j + 1u) & 127u) * 512 + channel;
    float a = real_of(cloth[top + left]), b = real_of(cloth[low + left]);
    a += (real_of(cloth[top + right]) - a) * fract(x);
    b += (real_of(cloth[low + right]) - b) * fract(x);
    return a + (b - a) * fract(y);
}

static float stampink_fbm(device uint *cloth, float u, float v) {
    return 0.5f * stampink_tap(cloth, u, v, 0)
         + 0.3f * stampink_tap(cloth, u * 2.07f + 0.31f, v * 2.07f + 0.67f, 1)
         + 0.2f * stampink_tap(cloth, u * 4.13f + 0.83f, v * 4.13f + 0.19f, 2);
}

static bool color_finite(float x) { return fluid_finite(x); }

// Near a spark boundary the float angle can round to the next lane. Test the
// side of the exact ray with the three fixed-point coefficients of gpustamp.shock.
static ulong stamp_pair(device uint *args, uint at) {
    return ulong(args[at]) | (ulong(args[at + 1]) << 32);
}

static float stamp_lane(float px, float py, uint x, uint y, device uint *args) {
    float lane = (num_atan2(py, px) * 0.159154943f + 0.5f) * 192.f;
    float edge = floor(lane + 0.5f);
    if (abs(lane - edge) > 0.002f) return lane;
    uint i = uint(edge) % 192u;
    uint at = 22u + 6u * i;
    ulong side = stamp_pair(args, at) * x + stamp_pair(args, at + 2) * y + stamp_pair(args, at + 4);
    bool below = (side >> 63) != 0;
    // At the cut of atan2, zero itself belongs to the positive half.
    if (!i) {
        if (below) return edge == 0.f ? max(0.f, lane) : 0.f;
        edge = 192.f;
        if (lane < 1.f) lane = edge;
        below = true;
    }
    return below ? min(lane, real_of(word_of(edge) - 1u)) : max(lane, edge);
}

// gradegrain.encodeRow for the three channels sampled through frosted glass.
// 256 table entries per octave, starting at 2^-9. A float has 23 fraction bits.
static float stamp_code(float x, device uint *curve) {
    float value = 0.f;
    if (x > 0.0031308f) {
        uint n = word_of(min(x, 1.f)), k = (n >> 15) - (118u << 8);
        float a = real_of(curve[k]);
        value = a + (real_of(curve[k + 1]) - a) * (float(n & 32767u) * 0x1p-15f);
    } else if (x > 0.f) value = x * 12.92f;
    return value;
}

static uint stampstorm_shine(uint word, float level, device uint *curve) {
    float x = real_of(word);
    if (x >= 1.f) return word;
    float v = (1.f - (1.f - stamp_code(x, curve)) * (1.f - min(level, 1.f))) * 4096.f;
    uint i = uint(v);
    float a = real_of(curve[2306 + i]);
    return word_of(max(x, a + (real_of(curve[2307 + i]) - a) * (v - float(i))));
}

// @kernel coded: c=buffer dst=buffer curve=buffer w=whole base=whole step=whole line=whole
static void stamp_coded(device uint *c, device uint *dst, device uint *curve, uint w, uint base, uint step, uint line, uint index_) {
    uint at = base + (index_ / w) * line + (index_ % w) * step;
    for (uint j = 0; j < 3; j++) {
        dst[index_ * 3 + j] = word_of(stamp_code(real_of(c[at + j]), curve));
    }
}

// @kernel snapshot: c=buffer dst=buffer curve=buffer step=whole
static void stamp_snapshot(device uint *c, device uint *dst, device uint *curve, uint step, uint index_) {
    uint at = index_ * step;
    for (uint j = 0; j < 3; j++) {
        dst[at + j] = word_of(stamp_code(real_of(c[8 + at + j]), curve));
    }
    if (step == 4) dst[at + 3] = c[8 + at + 3];
}

// The snapshot is already coded, with no canvas header.
static float stampglitch_codedAt(device uint *src, device uint *curve, uint index) {
    return real_of(src[index]);
}

static float stampglitch_alphaAt(device uint *src, uint index) {
    return real_of(src[index]);
}

static void stampglitch_dispute(device uint *list, uint pixel) {
    uint i = atomic_fetch_add_explicit((device atomic_uint *)list, 1u, memory_order_relaxed);
    list[i + 1u] = pixel;
}

// @translated
