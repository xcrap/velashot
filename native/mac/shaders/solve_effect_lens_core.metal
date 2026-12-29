// Display cards, from layer.fromTexture through layer.photograph.
// The floats of a pyramid begin after its 16-word header. Each offset in
// the header counts words, even when a kernel reads pixels four at a time.

// color.decode checks the exponent of a double. Check the float exponent
// here and keep the negative and extended ranges of the transfer curve.
static float cardDecode(float x) {
    if (!fluid_finite(x)) return 0.f;
    if (abs(x) <= 12.92f * color_knee()) return x / 12.92f;
    return copysign(pow((abs(x) + 0.055f) / 1.055f, 2.4f), x);
}

// @kernel cardTexture: p=buffer t=buffer
static void lens_texture(device uint *p, device uint *t, uint index_) {
    uint n = t[2], from = 8 + n * index_;
    float a = n == 2 || n == 4 ? saturate(real_of(t[from + n - 1])) : 1.f;
    float3 rgb = real_of(t[from]);
    if (n > 2) {
        rgb.y = real_of(t[from + 1]);
        rgb.z = real_of(t[from + 2]);
    }
    if (t[3] == 1) rgb = float3(cardDecode(rgb.x), cardDecode(rgb.y), cardDecode(rgb.z));
    platePut(p, index_, float4(rgb * a, a));
}

// @kernel cardLight: lights=buffer p=buffer radiance=real
static void lens_light(device uint *lights, device uint *p, float radiance, uint index_) {
    float4 v = plateAt(p, index_);
    float a = v.w;
    if (!(a > 0.f)) return;
    float low = 0.85f * (0.052f + 0.948f * a);
    float3 x = v.xyz / a;
    float3 light = 0.0046f + x * (low + 2.25f * x * x * a * a * a);
    float4 over = float4(light * radiance * a, a);
    platePut(lights, index_, plateAt(lights, index_) * (1.f - a) + over);
}

// layer.edgeDistance. At a corner use (distance^2 - radius^2) /
// (distance + radius). gpulens.edge split the numerator for us.
static float cardDistance(const device float *x, const device float *y, float radius) {
    if (min(x[0], y[0]) <= -radius) return max(x[0], y[0]);
    float dx = x[0] + radius, dy = y[0] + radius;
    float d = sqrt(dx * dx + dy * dy);
    if (radius <= 0.f) return d - radius;
    return ((x[1] + y[1]) + (x[2] + y[2])) / (d + radius);
}

// @kernel cardDevelop: p=buffer lights=buffer sides=buffer t=buffer gutter=whole lit=flag matted=flag radius=real bevel=real shadow=real alpha=real feather=real
static void lens_develop(device uint *p, device uint *lights, device uint *sides, device uint *t, uint gutter, bool lit, bool matted, float radius, float bevel, float shadow, float alpha, float feather, uint index_) {
    uint w = p[0], h = p[1], x = index_ % w, y = index_ / w;
    float4 v = plateAt(p, index_);
    float m = v.w * alpha, key = 0.f, rim = 0.f, behind = 0.f;
    if (matted) {
        const device float *dx = (const device float *)sides + 7 * x;
        const device float *dy = (const device float *)sides + 7 * (w + y);
        float away = cardDistance(dx, dy, radius);
        m *= saturate(0.5f - away);
        key = saturate(0.5f - (dx[6] + dy[6]));
        rim = exp2(abs(away + 0.57f) * -1.72f) * bevel * (0.15f + 0.85f * key);
        float d = max(0.f, cardDistance(dx + 3, dy + 3, radius));
        behind = shadow * exp(-d * (0.018f + 0.000094f * d));
    }
    float3 rgb = 0.f;
    if (v.w > 0.f) {
        float3 c = v.xyz / v.w;
        float3 display = float3(layer_screenLight(c.x), layer_screenLight(c.y), layer_screenLight(c.z));
        rgb = (display + rim * float3(0.85f - 0.05f * key, 0.83f + 0.17f * key, 1.f - 0.04f * key)) * m;
    }
    float4 out = float4(rgb, m + behind * (1.f - m));
    if (lit) {
        float4 extra = plateAt(lights, index_);
        if (extra.w != 0.f) {
            float k = 1.f;
            if (feather > 0.f) {
                uint edge = min(min(x, w - 1 - x), min(y, h - 1 - y));
                k = saturate((float(edge) + 0.5f) / feather);
                k *= k * (3.f - 2.f * k);
            }
            out = out * (1.f - extra.w * k) + extra * k;
        }
    }
    ((device float4 *)t)[t[8] / 4 + (y + gutter) * t[0] + x + gutter] = out;
}

// layer.reduce. Four inner and eight outer texels, transparent beyond
// the level. Each step reads the previous level and writes a disjoint one.
// @kernel cardReduce: t=buffer level=whole
static void lens_reduce(device uint *t, uint level, uint index_) {
    uint w = t[0] >> level, h = t[1] >> level, x = index_ % w, y = index_ / w;
    uint stride = w * 2;
    const device float4 *p = (const device float4 *)t + t[7 + level] / 4 + 2 * (y * stride + x);
    float4 sum = ((p[0] + p[stride]) + (p[1] + p[stride + 1])) * 0.199f;
    if (y > 0) sum += ((p - stride)[0] + (p - stride)[1]) * 0.0255f;
    if (y + 1 < h) sum += (p[stride * 2] + p[stride * 2 + 1]) * 0.0255f;
    if (x > 0) sum += (p[-1] + p[stride - 1]) * 0.0255f;
    if (x + 1 < w) sum += (p[2] + p[stride + 2]) * 0.0255f;
    ((device float4 *)t)[t[8 + level] / 4 + index_] = sum;
}

// layer.sampleLevel. Scale the integer and fractional parts separately.
// Even near the far edge of a large card this keeps the bilinear weights
// accurate. The texels immediately outside each level are transparent.
static float4 cardTexel(const device float4 *pixels, uint w, uint h, int x, int y) {
    if (uint(x) >= w || uint(y) >= h) return 0.f;
    return pixels[uint(y) * w + uint(x)];
}

static float4 cardLevel(const device uint *t, uint level, uint2 base, float2 shift) {
    uint w = t[0] >> level, h = t[1] >> level, scale = 1u << level;
    float2 local = (float2(base & (scale - 1u)) + shift) / float(scale) + 0.5f;
    if (!(abs(local.x) < float(w) + 2.f && abs(local.y) < float(h) + 2.f)) return 0.f;
    float2 cell = floor(local);
    int x = int(base.x >> level) + int(cell.x) - 1;
    int y = int(base.y >> level) + int(cell.y) - 1;
    float fx = local.x - cell.x, fy = local.y - cell.y;
    const device float4 *p = (const device float4 *)t + t[8 + level] / 4;
    float4 a = cardTexel(p, w, h, x, y) * (1.f - fx) + cardTexel(p, w, h, x + 1, y) * fx;
    float4 b = cardTexel(p, w, h, x, y + 1) * (1.f - fx) + cardTexel(p, w, h, x + 1, y + 1) * fx;
    return a * (1.f - fy) + b * fy;
}

static float4 cardBetween(const device uint *t, float lod, uint2 base, float2 shift) {
    float depth = clamp(lod, 0.f, float(t[2] - 1));
    uint level = uint(depth);
    float f = depth - float(level);
    float4 a = cardLevel(t, level, base, shift);
    if (f > 0.f) return a * (1.f - f) + cardLevel(t, level + 1, base, shift) * f;
    return a;
}

// layer.sampleArea, then the pupil and its two chromatic fringes.
// A zero count means just the pupil. One centred sample with no axis
// means a pixel that sees at most a texel of the sharp picture.
static float4 cardSamples(const device uint *photo, const device uint *soft, uint2 base, float2 uv,
                          float radius, float2 axis, uint taps, bool fringe, float red, float blue) {
    float4 value = 0.f;
    if (taps == 1 && all(axis == 0.f)) {
        value = cardLevel(photo, 0, base, uv);
    } else if (taps > 0) {
        float lod = log2(length(axis) / float(taps));
        for (uint i = 0; i < taps; i++) {
            float u = float(i + 1) / float(taps + 1) - 0.5f;
            value += cardBetween(photo, lod, base, uv + axis * u) / float(taps);
        }
    }
    if (radius > 1.f) {
        float k = saturate((radius - 1.f) / 3.f);
        float lod = log2(0.25f * max(4.f, radius));
        float4 blurred = cardBetween(soft, lod, base, uv);
        if (fringe) {
            blurred.x = cardBetween(soft, lod + red, base, uv).x;
            blurred.z = cardBetween(soft, lod + blue, base, uv).z;
        }
        value = value * (1.f - k) + blurred * k;
    }
    return value;
}

// @kernel cardProject: c=buffer photo=buffer soft=buffer table=buffer x0=whole y0=whole across=whole gutter=whole flatCard=flag radius=real dx=real dy=real taps=whole reach=real fringe=flag red=real blue=real opacity=real exposure=real
static void lens_project(device uint *c, device uint *photo, device uint *soft, device uint *table, uint x0, uint y0, uint across, uint gutter, bool flatCard, float radius, float dx, float dy, uint taps, float reach, bool fringe, float red, float blue, float opacity, float exposure, uint index_) {
    uint x = index_ % across, y = index_ / across;
    uint2 base;
    float2 uv;
    if (flatCard) {
        const device long *axes = (const device long *)table;
        long u = axes[2 * x] + axes[2 * (across + y)];
        long v = axes[2 * x + 1] + axes[2 * (across + y) + 1];
        if (u <= 0 || v <= 0) return;
        base = uint2(uint(u >> 32), uint(v >> 32));
        if (base.x >= photo[0] || base.y >= photo[1]) return;
        uv = float2(float(uint(u)), float(uint(v))) * 0x1p-32f;
        float2 distance = float2(base) + uv - float(gutter);
        if (distance.x <= -reach || distance.y <= -reach ||
            distance.x >= float(photo[3]) + reach || distance.y >= float(photo[4]) + reach) return;
    } else {
        const device uint *spot = table + 7 * index_;
        if (spot[0] == 0) return;
        uint cell = spot[0] - 1;
        base = uint2(cell % photo[0], cell / photo[0]);
        uv = float2(real_of(spot[1]), real_of(spot[2]));
        radius = real_of(spot[3]);
        taps = spot[4];
        dx = real_of(spot[5]);
        dy = real_of(spot[6]);
    }
    float4 value = cardSamples(photo, soft, base, uv, radius, float2(dx, dy), taps, fringe, red, blue);
    float a = value.w * opacity;
    if (!(a > 0.f)) return;
    uint at = (y0 + y) * c[0] + x0 + x;
    inkPut(c, at, inkAt(c, at) * (1.f - a) + float4(value.xyz * opacity * exposure, a));
}
