// Layers, blends, masks and effects. For packages/gpueffect.
//
// A picture is a buffer with the words of its canvas: a header of eight, then three floats
// for a pixel of a canvas or four for one of a plate. What is not a loop of the packages
// follows them line by line, and the comments name the functions.

static float4 plateAt(const device uint *p, uint i) { return ((const device float4 *)p)[i + 2]; }
static void platePut(device uint *p, uint i, float4 v) { ((device float4 *)p)[i + 2] = v; }

// Pixel i of a canvas or plate. A canvas is opaque.
static float4 inkAt(const device uint *c, uint i) {
    if (c[4] == 4) return plateAt(c, i);
    return float4(as_type<float3>(uint3(c[i * 3 + 8], c[i * 3 + 9], c[i * 3 + 10])), 1.f);
}
static void inkPut(device uint *c, uint i, float4 v) {
    if (c[4] == 4) {
        platePut(c, i, v);
        return;
    }
    uint3 w = as_type<uint3>(v.xyz);
    c[i * 3 + 8] = w.x;
    c[i * 3 + 9] = w.y;
    c[i * 3 + 10] = w.z;
}

// @translated

// ---- Layers: layer.layRows ----

// A plate at a place in its pixels: layer.edgeRow.
static float4 plateTap(const device uint *p, float u, float v, bool soft, float edge) {
    uint w = p[0], h = p[1];
    float cover = min(layer_edgeCover(u, w, edge), layer_edgeCover(v, h, edge));
    if (!(cover > 0.f)) return 0.f;
    if (soft) {
        u = clamp(u, 0.f, float(w - 1));
        v = clamp(v, 0.f, float(h - 1));
    }
    float i = floor(u), j = floor(v);
    float4 out = 0.f;
    if (soft) {
        uint x0 = uint(i), y0 = uint(j), x1 = min(x0 + 1, w - 1), y1 = min(y0 + 1, h - 1);
        float s = u - i, t = v - j;
        out = (plateAt(p, y0 * w + x0) * (1.f - s) + plateAt(p, y0 * w + x1) * s) * (1.f - t)
            + (plateAt(p, y1 * w + x0) * (1.f - s) + plateAt(p, y1 * w + x1) * s) * t;
        return out * cover;
    }
    float kx[4], ky[4];
    uint xs[4], ys[4];
    for (uint k = 0; k < 4; k++) {
        kx[k] = layer_tap(k, u - i, false);
        ky[k] = layer_tap(k, v - j, false);
        xs[k] = layer_texel(i - 1.f + float(k), w);
        ys[k] = layer_texel(j - 1.f + float(k), h) * w;
    }
    for (uint b = 0; b < 4; b++) {
        if (ky[b] == 0.f) continue;
        float4 row = 0.f;
        for (uint a = 0; a < 4; a++) row += plateAt(p, ys[b] + xs[a]) * kx[a];
        out += row * ky[b];
    }
    return out * cover;
}

// layer.blendRow: overRow, productRow, curveRow, sumRow and pickRow. The numbers are those
// of layer.Blend. Only the overlap of s and d is blended.
static float4 blended(float4 s, float4 d, uint mode) {
    if (mode == 0) return s + d * (1.f - s.w);
    if (!(s.w > 0.f)) return d;
    float a = s.w + d.w * (1.f - s.w);
    if (mode == 4) return float4(d.xyz + s.xyz, a);
    float3 rest = s.xyz * (1.f - d.w) + d.xyz * (1.f - s.w), v;
    if (mode == 1) return float4(rest + s.xyz * d.xyz, a);
    if (mode == 5 || mode == 7 || mode == 8) {
        float3 p = s.xyz * d.w, q = d.xyz * s.w;
        v = mode == 5 ? abs(q - p) : mode == 7 ? select(p, q, q < p) : select(p, q, q > p);
        return float4(rest + v, a);
    }
    if (!(d.w > 0.f)) return float4(s.xyz, a);
    float3 i = min(s.xyz / s.w, 1.f), b = saturate(d.xyz / d.w);
    if (mode == 2) v = b + i - b * i;
    else if (mode == 3) v = select(1.f - 2.f * (1.f - b) * (1.f - i), 2.f * b * i, b <= 0.5f);
    else {
        float3 curve = select(sqrt(b), ((16.f * b - 12.f) * b + 4.f) * b, b <= 0.25f);
        v = select(b + (2.f * i - 1.f) * (curve - b), b - (1.f - 2.f * i) * b * (1.f - b), i <= 0.5f);
    }
    return float4(rest + s.w * d.w * v, a);
}

// A plate over a box of a canvas or plate. `route` 0 copies texels, and the box then starts
// at texel (sx, sy). Otherwise the middle of pixel (x, y) of the box shows the place
// (ga x + gc y + ge, gb x + gd y + gf). `matted` is 0 without a matte, or 1 for its alpha, 2
// for its light, and 4 more for what lies outside.
// @kernel layer: c=buffer p=buffer mask=buffer x0=whole y0=whole across=whole route=whole sx=whole sy=whole ga=real gb=real gc=real gd=real ge=real gf=real soft=flag edge=real fade=real mode=whole matted=whole
static void effect_layer(device uint *c, device uint *p, device uint *mask, uint x0, uint y0, uint across, uint route, uint sx, uint sy, float ga, float gb, float gc, float gd, float ge, float gf, bool soft, float edge, float fade, uint mode, uint matted, uint index_) {
    uint x = index_ % across, y = index_ / across, to = (y0 + y) * c[0] + x0 + x;
    float4 s;
    if (route == 0) s = plateAt(p, (y + sy) * p[0] + x + sx);
    else {
        float px = float(x) + 0.5f, py = float(y) + 0.5f;
        s = plateTap(p, ga * px + gc * py + ge, gb * px + gd * py + gf, soft, edge);
    }
    // layer.inkRow and maskRow. A blend mode keeps light above 1.
    s = max(s, 0.f);
    s.w = min(s.w, 1.f);
    if (mode == 0) s.xyz = min(s.xyz, 1.f);
    s *= fade;
    if (matted) {
        float k = real_of(mask[to * 2 + ((matted & 3) == 2 ? 9 : 8)]);
        s *= matted & 4 ? 1.f - k : k;
    }
    if (all(s == 0.f)) return;
    inkPut(c, to, blended(s, inkAt(c, to), mode));
}

// projecthostplayer.mixOn, including inverted mattes and an opaque proof background.
// @kernel adjust: c=buffer p=buffer mask=buffer matted=flag route=whole strength=real red=real green=real blue=real
static void effect_adjust(device uint *c, device uint *p, device uint *mask, bool matted, uint route,
                          float strength, float red, float green, float blue, uint index_) {
    if (matted) {
        float cover = real_of(mask[8 + 2 * index_ + (route & 1u)]);
        strength *= route & 2u ? 1.f - cover : cover;
        if (!(strength > 0.f)) return;
    }
    float4 a = inkAt(c, index_), b = plateAt(p, index_);
    float4 result = a + strength * (b - a);
    if (c[4] != 4) result.rgb += (1.f - b.a) * strength * float3(red, green, blue);
    inkPut(c, index_, saturate(result));
}

// The coverage of a plate: layer.coverage. `o` is empty before.
// @kernel matte: o=buffer p=buffer x0=whole y0=whole across=whole ga=real gb=real gc=real gd=real ge=real gf=real soft=flag edge=real fade=real
static void effect_matte(device uint *o, device uint *p, uint x0, uint y0, uint across, float ga, float gb, float gc, float gd, float ge, float gf, bool soft, float edge, float fade, uint index_) {
    uint x = index_ % across, y = index_ / across, to = (y0 + y) * o[0] + x0 + x;
    float px = float(x) + 0.5f, py = float(y) + 0.5f;
    float4 s = saturate(plateTap(p, ga * px + gc * py + ge, gb * px + gd * py + gf, soft, edge));
    float a = s.w * fade;
    o[to * 2 + 8] = word_of(a);
    o[to * 2 + 9] = word_of(min(a, dot(s.xyz, float3(0.2126f, 0.7152f, 0.0722f)) * fade));
}

// A canvas as an opaque plate: layer.opaque.
// @kernel opaque: c=buffer p=buffer
static void effect_opaque(device uint *c, device uint *p, uint index_) {
    float4 v = inkAt(c, index_);
    platePut(p, index_, float4(v.xyz, 1.f));
}

// layer.filterRow and the vertical pass of layer.cutFrame. Both use the same
// table format from layer.lanczos. A crop holds the edges. Outside an inset
// the samples are transparent, without renormalizing the filter.
static float4 lanczosAt(const device float4 *from, uint stride, uint first, uint size,
                        const device uint *table, uint pixel, bool matted) {
    uint taps = table[0], at = 1 + pixel * (taps + 1);
    int start = as_type<int>(table[at]);
    float4 value = 0.f;
    for (uint i = 0; i < taps; i++) {
        int j = start + int(i);
        if (matted && (j < 0 || j >= int(size))) continue;
        uint held = uint(clamp(j, 0, int(size) - 1));
        value += from[(held - first) * stride] * real_of(table[at + 1 + i]);
    }
    return value;
}

// @kernel lanczosRow: p=buffer rows=buffer table=buffer first=whole w=whole matted=flag
static void effect_lanczosRow(device uint *p, device uint *rows, device uint *table, uint first, uint w, bool matted, uint index_) {
    uint row = first + index_ / w;
    const device float4 *source = (const device float4 *)p + 2 + row * p[0];
    ((device float4 *)rows)[index_] = lanczosAt(source, 1, 0, p[0], table, index_ % w, matted);
}

// @kernel lanczosColumn: c=buffer rows=buffer table=buffer first=whole h=whole at=whole matted=flag matte=real opacity=real
static void effect_lanczosColumn(device uint *c, device uint *rows, device uint *table, uint first, uint h, uint at, bool matted, float matte, float opacity, uint index_) {
    uint w = c[0];
    const device float4 *source = (const device float4 *)rows + index_ % w;
    float4 v = lanczosAt(source, w, first, h, table + at, index_ / w, matted);
    float under = matte * (1.f - v.w * opacity);
    inkPut(c, index_, float4(saturate(v.xyz * opacity + under), 1.f));
}

// layer.openUp. The first disc uses shifted weights at the same resolution.
// The others each filter the sharp level twice as wide, in row-major order.
// @kernel pupil: photo=buffer to=buffer weights=buffer level=whole low=whole wide=whole
static void effect_pupil(device uint *photo, device uint *to, device uint *weights, uint level, uint low, uint wide, uint index_) {
    uint x = low + index_ % wide, y = low + index_ / wide;
    uint src = level ? level - 1 : 0, w = photo[0] >> src, h = photo[1] >> src;
    int step = level ? 2 : 1, r = level ? 8 : 4, side = 2 * r + 3;
    int left = int(x) * step + step - 1 - r, top = int(y) * step + step - 1 - r;
    const device float4 *from = (const device float4 *)(photo + photo[8 + src]);
    const device float *k = (const device float *)weights + (level ? 121 : 0);
    float4 sum = 0.f;
    for (int j = 0; j < side; j++) {
        int row = top + j;
        if (row < 0 || row >= int(h)) continue;
        for (int i = 0; i < side; i++) {
            int col = left + i;
            float weight = k[j * side + i];
            if (weight != 0.f && col >= 0 && col < int(w)) sum += from[uint(row) * w + uint(col)] * weight;
        }
    }
    ((device float4 *)(to + photo[8 + level]))[y * (photo[0] >> level) + x] = sum;
}

// ---- Blur: layer.blur ----

// One pass of a symmetric filter over rows or columns, for four numbers a pixel or one.
// Pixel q of the result has its middle at q * step + shift. `held` repeats the first and last
// pixel, and otherwise there is nothing outside. Places count whole pixels.
template <typename T>
static T filtered(const device T *from, uint at, uint stride, int n, int middle, uint r, bool held, thread const float *k) {
    T sum = middle >= 0 && middle < n ? from[at + uint(middle) * stride] * k[0] : held ? from[at + uint(clamp(middle, 0, n - 1)) * stride] * k[0] : T(0.f);
    if (middle >= int(r) && middle + int(r) < n) {
        uint m = at + uint(middle) * stride;
        for (uint j = 1; j <= r; j++) sum += (from[m - j * stride] + from[m + j * stride]) * k[j];
        return sum;
    }
    for (uint j = 1; j <= r; j++) {
        int a = middle - int(j), b = middle + int(j);
        T pair = 0.f;
        if (held || (a >= 0 && a < n)) pair += from[at + uint(clamp(a, 0, n - 1)) * stride];
        if (held || (b >= 0 && b < n)) pair += from[at + uint(clamp(b, 0, n - 1)) * stride];
        sum += pair * k[j];
    }
    return sum;
}

template <typename T>
static void filterRow(device uint *from, device uint *to, uint fromAt, uint toAt, uint w, uint across, uint step, uint shift, uint r, bool held, thread const float *k, uint index_) {
    uint x = index_ % across, y = index_ / across;
    ((device T *)to)[toAt + index_] = filtered((const device T *)from, fromAt + y * w, 1, int(w), int(x * step + shift), r, held, k);
}

template <typename T>
static void filterColumn(device uint *from, device uint *to, uint fromAt, uint toAt, uint w, uint h, uint step, uint shift, uint r, bool held, thread const float *k, uint index_) {
    uint x = index_ % w, y = index_ / w;
    ((device T *)to)[toAt + index_] = filtered((const device T *)from, fromAt + x, w, int(h), int(y * step + shift), r, held, k);
}

// @kernel blurRow: from=buffer to=buffer fromAt=whole toAt=whole w=whole across=whole step=whole shift=whole r=whole held=flag k0=real k1=real k2=real k3=real k4=real k5=real k6=real k7=real k8=real
static void effect_blurRow(device uint *from, device uint *to, uint fromAt, uint toAt, uint w, uint across, uint step, uint shift, uint r, bool held, float k0, float k1, float k2, float k3, float k4, float k5, float k6, float k7, float k8, uint index_) {
    float k[9] = {k0, k1, k2, k3, k4, k5, k6, k7, k8};
    filterRow<float4>(from, to, fromAt, toAt, w, across, step, shift, r, held, k, index_);
}

// @kernel blurColumn: from=buffer to=buffer fromAt=whole toAt=whole w=whole h=whole step=whole shift=whole r=whole held=flag k0=real k1=real k2=real k3=real k4=real k5=real k6=real k7=real k8=real
static void effect_blurColumn(device uint *from, device uint *to, uint fromAt, uint toAt, uint w, uint h, uint step, uint shift, uint r, bool held, float k0, float k1, float k2, float k3, float k4, float k5, float k6, float k7, float k8, uint index_) {
    float k[9] = {k0, k1, k2, k3, k4, k5, k6, k7, k8};
    filterColumn<float4>(from, to, fromAt, toAt, w, h, step, shift, r, held, k, index_);
}

// The same for a plate of which only the alpha counts: one number a pixel.
// @kernel thinRow: from=buffer to=buffer fromAt=whole toAt=whole w=whole across=whole step=whole shift=whole r=whole held=flag k0=real k1=real k2=real k3=real k4=real k5=real k6=real k7=real k8=real
static void effect_thinRow(device uint *from, device uint *to, uint fromAt, uint toAt, uint w, uint across, uint step, uint shift, uint r, bool held, float k0, float k1, float k2, float k3, float k4, float k5, float k6, float k7, float k8, uint index_) {
    float k[9] = {k0, k1, k2, k3, k4, k5, k6, k7, k8};
    filterRow<float>(from, to, fromAt, toAt, w, across, step, shift, r, held, k, index_);
}

// @kernel thinColumn: from=buffer to=buffer fromAt=whole toAt=whole w=whole h=whole step=whole shift=whole r=whole held=flag k0=real k1=real k2=real k3=real k4=real k5=real k6=real k7=real k8=real
static void effect_thinColumn(device uint *from, device uint *to, uint fromAt, uint toAt, uint w, uint h, uint step, uint shift, uint r, bool held, float k0, float k1, float k2, float k3, float k4, float k5, float k6, float k7, float k8, uint index_) {
    float k[9] = {k0, k1, k2, k3, k4, k5, k6, k7, k8};
    filterColumn<float>(from, to, fromAt, toAt, w, h, step, shift, r, held, k, index_);
}

// layer.widen: cubic B-splines from cells of n pixels back to pixels. Pixel 0 is `shift`
// pixels behind the first cell but one.
static float4 splineAt(uint phase, uint n) {
    float t = float(phase) / float(n), s = 1.f - t;
    return float4(s * s * s, t * t * (3.f * t - 6.f) + 4.f, t * (3.f + t * (3.f - 3.f * t)) + 1.f, t * t * t) / 6.f;
}
template <typename T> static T spread4(const device T *from, uint at, uint stride, float4 k) {
    return from[at] * k.x + from[at + stride] * k.y + from[at + 2 * stride] * k.z + from[at + 3 * stride] * k.w;
}

// @kernel widenRow: from=buffer to=buffer fromAt=whole toAt=whole w=whole across=whole n=whole thin=flag
static void effect_widenRow(device uint *from, device uint *to, uint fromAt, uint toAt, uint w, uint across, uint n, bool thin, uint index_) {
    uint x = index_ % across, at = fromAt + index_ / across * w + x / n;
    float4 k = splineAt(x % n, n);
    if (thin) ((device float *)to)[toAt + index_] = spread4((const device float *)from, at, 1, k);
    else ((device float4 *)to)[toAt + index_] = spread4((const device float4 *)from, at, 1, k);
}

// @kernel widenColumn: from=buffer to=buffer fromAt=whole toAt=whole w=whole n=whole thin=flag
static void effect_widenColumn(device uint *from, device uint *to, uint fromAt, uint toAt, uint w, uint n, bool thin, uint index_) {
    uint y = index_ / w, at = fromAt + y / n * w + index_ % w;
    float4 k = splineAt(y % n, n);
    if (thin) ((device float *)to)[toAt + index_] = spread4((const device float *)from, at, w, k);
    else ((device float4 *)to)[toAt + index_] = spread4((const device float4 *)from, at, w, k);
}

// ---- Colour: effect.graded and effect.lookedUp ----

// effect.straighten and effect.associate.
static float3 straightOf(float4 p) { return clamp(p.xyz * (p.w > 0.f ? 1.f / p.w : 0.f), -effect_TOP, effect_TOP); }
static float4 associated(float4 p, float3 v, float mix_) {
    if (!(p.w > 0.f)) return p * (1.f - mix_);
    return float4(p.xyz * (1.f - mix_) + clamp(v, -effect_TOP, effect_TOP) * (p.w * mix_), p.w);
}

// effect.raise: a power that keeps the sign.
static float raised(float x, float e) { return x == 0.f ? 0.f : copysign(pow(abs(x), e), x); }

// The list holds a matrix by rows, lift, the exponents of the three channels, contrast, what
// it adds, and saturation.
// @kernel grade: p=buffer k=buffer mix_=real
static void effect_grade(device uint *p, device uint *k, float mix_, uint index_) {
    float4 c = plateAt(p, index_);
    float3 v = straightOf(c);
    v = float3(dot(vec_load(k, 0), v), dot(vec_load(k, 3), v), dot(vec_load(k, 6), v)) + vec_load(k, 9);
    for (uint i = 0; i < 3; i++) {
        float e = real_of(k[12 + i]);
        if (e != 1.f) v[i] = raised(v[i], e);
    }
    float contrast = real_of(k[15]), saturation = real_of(k[17]);
    if (contrast != 1.f) v = v * contrast + real_of(k[16]);
    if (saturation != 1.f) {
        // effect.conesRow and saturationRow.
        v = float3(dot(v, float3(0.4122214708f, 0.5363325363f, 0.0514459929f)), dot(v, float3(0.2119034982f, 0.6806995451f, 0.1073969566f)),
            dot(v, float3(0.0883024619f, 0.2817188376f, 0.6299787005f)));
        for (uint i = 0; i < 3; i++) v[i] = raised(v[i], 1.f / 3.f);
        float grey = dot(v, float3(0.2104542553f, 0.7936177850f, -0.0040720468f));
        v = grey + (v - grey) * saturation;
        v = v * v * v;
        v = float3(dot(v, float3(4.0767416621f, -3.3077115913f, 0.2309699292f)), dot(v, float3(-1.2684380046f, 2.6097574011f, -0.3413193965f)),
            dot(v, float3(-0.0041960863f, -0.7034186147f, 1.7076147010f)));
    }
    platePut(p, index_, associated(c, v, mix_));
}

// effect.encodeRow and decodeRow.
static float codedOf(float v) { return abs(v) <= 0.0031306684425f ? 12.92f * v : copysign(1.055f * pow(abs(v), 1.f / 2.4f) - 0.055f, v); }
static float lightOf(float v) { return abs(v) <= 0.0404482362771082f ? v / 12.92f : copysign(pow((abs(v) + 0.055f) / 1.055f, 2.4f), v); }

// @kernel cube: p=buffer lut=buffer strength=real coded=flag
static void effect_cube(device uint *p, device uint *lut, float strength, bool coded, uint index_) {
    float4 c = plateAt(p, index_);
    float3 v = straightOf(c);
    if (coded) v = float3(codedOf(v.x), codedOf(v.y), codedOf(v.z));
    auto q = color_sampleCube(lut, color_Rgb{v.x, v.y, v.z}, 1u);
    v = v * (1.f - strength) + float3(q.r, q.g, q.b) * strength;
    if (coded) v = float3(lightOf(v.x), lightOf(v.y), lightOf(v.z));
    platePut(p, index_, associated(c, v, 1.f));
}

// ---- Noise: effect.noiseRow for one pixel ----

static float noiseAt(device uint *r, uint seed, uint x, uint y) {
    uint count = uint(real_of(r[6]));
    float total = 0.f, amp = 1.f;
    for (uint k = 0; k < count; k++) {
        total += amp;
        amp *= 0.5f;
    }
    amp = 1.f / total;
    float px = (float(x) + 0.5f) / real_of(r[1]), py = (float(y) + 0.5f) / real_of(r[2]), pz = real_of(r[3]), sum = 0.f;
    for (uint k = 0; k < count; k++) {
        float cx = floor(px), cy = floor(py), cz = floor(pz), ty = effect_fade(py - cy), tz = effect_fade(pz - cz);
        uint base = uint(int(cx)) * effect_HX + uint(int(cy)) * effect_HY + uint(int(cz)) * effect_HZ;
        float a = effect_columnAt(seed, base, ty, tz), b = effect_columnAt(seed, base + effect_HX, ty, tz);
        sum += (a + (b - a) * effect_fade(px - cx)) * amp;
        px *= 2.f;
        py *= 2.f;
        pz *= 2.f;
        amp *= 0.5f;
    }
    return sum;
}

// effect.noised. The noise belongs to a frame, of which the plate shows a window from
// (left, top) on.
// @kernel noise: p=buffer r=buffer seed=whole left=whole top=whole
static void effect_noise(device uint *p, device uint *r, uint seed, uint left, uint top, uint index_) {
    float4 c = plateAt(p, index_);
    if (!(c.w > 0.f)) return;
    float amount = real_of(r[7]);
    float v = saturate(0.5f + 0.5f * noiseAt(r, seed, left + index_ % p[0], top + index_ / p[0])) * amount * c.w;
    platePut(p, index_, float4(c.xyz * (1.f - amount) + v, c.w));
}

// effect.addSample: four texels around a place, where whole numbers are the middles of
// pixels, and nothing outside.
static float4 clearTap(const device uint *p, float x, float y) {
    int w = int(p[0]), h = int(p[1]);
    if (!(x > -1.f && y > -1.f && x < float(w) && y < float(h))) return 0.f;
    int i = int(floor(x)), j = int(floor(y));
    float a = x - float(i), b = y - float(j);
    bool l = i >= 0, r = i + 1 < w, t = j >= 0, u = j + 1 < h;
    uint n = uint(j * w + i);
    float4 out = 0.f;
    if (l && t) out += inkAt(p, n) * ((1.f - a) * (1.f - b));
    if (r && t) out += inkAt(p, n + 1) * (a * (1.f - b));
    if (l && u) out += inkAt(p, n + uint(w)) * ((1.f - a) * b);
    if (r && u) out += inkAt(p, n + uint(w) + 1) * (a * b);
    return out;
}

// effect.displaced, from a copy.
// @kernel displace: p=buffer from=buffer r=buffer seed=whole left=whole top=whole
static void effect_displace(device uint *p, device uint *from, device uint *r, uint seed, uint left, uint top, uint index_) {
    uint x = index_ % p[0], y = index_ / p[0];
    float dx = real_of(r[7]), dy = real_of(r[8]);
    if (r[10] != 0u) {
        float centre = float(real_of(r[10]) == 2.f ? left + x : top + y) + 0.5f;
        float start = real_of(r[11]), span = real_of(r[12]) - start;
        float t = span == 0.f ? float(centre > start) : saturate((centre - start) / span);
        if (r[15] != 0u) t = t * t * (3.f - 2.f * t);
        float strength = mix(real_of(r[13]), real_of(r[14]), t);
        dx *= strength;
        dy *= strength;
    }
    if (dx != 0.f) dx *= noiseAt(r, seed, left + x, top + y);
    if (dy != 0.f) dy *= noiseAt(r, seed ^ effect_SECOND_FIELD, left + x, top + y);
    float u = float(x) + dx, v = float(y) + dy;
    if (r[9] == 0) {
        u = clamp(u, 0.f, float(p[0] - 1));
        v = clamp(v, 0.f, float(p[1] - 1));
    }
    platePut(p, index_, clearTap(from, u, v));
}

// ---- Film grain: effect.grained ----

// effect.grainAt, with a number for each channel in place of 21 bits.
static int3 grainOf(uint seed, uint h) {
    uint a = effect_pcg(seed ^ h), b = effect_pcg(seed ^ 0x6c8e9cf5u ^ h);
    return int3(a & 1023, a >> 10 & 1023, a >> 20 & 1023) - int3(b & 1023, b >> 10 & 1023, b >> 20 & 1023);
}

// effect.emulsion and grainRow for one pixel.
static float3 grainNoise(uint seed, const device long *axes, uint x, uint y, float gain) {
    long px = axes[4 * x] - axes[4 * y + 1], py = axes[4 * y] + axes[4 * x + 1];
    uint h = uint(px >> 40) * effect_HX + uint(py >> 40) * effect_HY;
    // Keep the low 40 bits for the fractions, even at negative positions.
    ulong fx = ulong(px) & 0xfffffffffful, fy = ulong(py) & 0xfffffffffful;
    int a = int((fx + (1ul << 29)) >> 30), b = int((fy + (1ul << 29)) >> 30), ab = (a * b + 512) >> 10;
    float u = float(uint(fx >> 8)) * 0x1p-32f, v = float(uint(fy >> 8)) * 0x1p-32f;
    int3 s = grainOf(seed, h) * (1024 - a - b + ab) + grainOf(seed, h + effect_HX) * (a - ab) + grainOf(seed, h + effect_HY) * (b - ab)
        + grainOf(seed, h + effect_HX + effect_HY) * ab;
    return float3(s) * (gain / sqrt((1.f - 2.f * u * (1.f - u)) * (1.f - 2.f * v * (1.f - v))));
}

// @kernel grain: p=buffer r=buffer seed=whole axes=buffer
static void effect_grain(device uint *p, device uint *r, uint seed, device uint *axes, uint index_) {
    float4 c = plateAt(p, index_);
    if (!(c.w > 0.f)) {
        platePut(p, index_, 0.f);
        return;
    }
    float3 v = c.w != 1.f ? c.xyz / c.w : c.xyz;
    float most = max(max(v.x, v.y), v.z);
    if (!(all(v >= 0.f) && most <= 1.f && most > 0.f)) return;
    uint x = index_ % p[0], y = p[0] + index_ / p[0];
    const device long *turn = (const device long *)axes;
    float part = real_of(r[5]), scale = 0.00239208097f / 1024.f;
    float3 noise = 0.f;
    if (part < 1.f) noise += grainNoise(seed, turn, x, y, sqrt(1.f - part) * scale);
    if (part > 0.f) noise += grainNoise(seed ^ 0xb5297a4du, turn + 2, x, y, sqrt(part) * scale);
    // The response table of effect.developRow follows the 16-word record.
    float q = sqrt(most) * 1024.f;
    uint i = uint(q);
    float w = mix(real_of(r[16 + i]), real_of(r[17 + i]), q - float(i));
    float grey = noise.x * real_of(r[2]) * w, red = noise.y * real_of(r[3]) * w, blue = noise.z * real_of(r[3]) * w;
    float3 d = grey + float3(red, -(0.2126f * red + 0.0722f * blue) / 0.7152f, blue), room = min(v, 1.f - v);
    platePut(p, index_, float4(c.xyz + c.w * clamp(d, -room, room), c.w));
}

// ---- Masks and frames: effect.maskRow and frameRow ----

// @kernel cut: p=buffer r=buffer cos_=real sin_=real
static void effect_cut(device uint *p, device uint *r, float cos_, float sin_, uint index_) {
    float w = real_of(r[4]), h = real_of(r[5]), grow = real_of(r[8]), inner = max(real_of(r[9]), 0.5f), outer = max(real_of(r[10]), 0.5f), cover = 0.f;
    if (w > 0.f && h > 0.f) {
        float dx = float(index_ % p[0]) + 0.5f - real_of(r[2]), dy = float(index_ / p[0]) + 0.5f - real_of(r[3]);
        float s = dx * cos_ + dy * sin_, t = dy * cos_ - dx * sin_, d;
        if (r[1] != 0) d = effect_boxDistance(s, t, w, h, real_of(r[7])) - grow;
        else d = effect_ellipseDistance(s, t, w, h, abs(grow) + max(inner, outer)) - grow;
        if (d <= -inner) cover = 1.f;
        else if (d < outer) {
            float width = d < 0.f ? inner : outer;
            cover = effect_smooth(width - d, 2.f * width);
        }
    }
    if (r[11] != 0) cover = 1.f - cover;
    cover *= real_of(r[12]);
    if (cover != 1.f) platePut(p, index_, cover > 0.f ? plateAt(p, index_) * cover : float4(0.f));
}

// @kernel rim: p=buffer r=buffer
static void effect_rim(device uint *p, device uint *r, uint index_) {
    float w = real_of(r[3]) * 0.5f, h = real_of(r[4]) * 0.5f, radius = real_of(r[5]), border = real_of(r[6]), opacity = border == 0.f ? 0.f : real_of(r[10]);
    float shade = real_of(r[11]), soft = real_of(r[14]), span = max(1.f, soft);
    if (!(w > 0.f && h > 0.f)) {
        platePut(p, index_, 0.f);
        return;
    }
    float u = float(index_ % p[0]) + 0.5f - real_of(r[1]) - w, v = float(index_ / p[0]) + 0.5f - real_of(r[2]) - h;
    float x = u - real_of(r[12]), y = v - real_of(r[13]), d = effect_boxDistance(u, v, w, h, radius);
    float s = shade > 0.f ? effect_boxDistance(x, y, w, h, radius) - span : 1e30f;
    if (min(d - 0.75f, s) >= 0.f) {
        platePut(p, index_, 0.f);
        return;
    }
    float4 c = plateAt(p, index_);
    if (!(-d - 0.75f - border >= 0.f)) {
        float area = effect_boxCover(u, v, w, h, radius), ink = 0.f;
        if (area > 0.f && opacity > 0.f) ink = max(0.f, area - effect_boxCover(u, v, w - border, h - border, max(0.f, radius - border))) * opacity;
        c = c * (area - ink) + ink * float4(vec_load(r, 7), 1.f);
    }
    if (shade > 0.f && c.w < 1.f) c.w += (1.f - c.w) * shade * effect_shadowCover(x, y, w, h, radius, span, soft);
    platePut(p, index_, c);
}

// ---- Directional blur: effect.streaked ----

// The list holds three words for each tap: dx, dy and the weight.
// @kernel streak: p=buffer from=buffer taps=buffer count=whole clear=flag
static void effect_streak(device uint *p, device uint *from, device uint *taps, uint count, bool clear, uint index_) {
    int w = int(p[0]), h = int(p[1]), x = int(index_) % w, y = int(index_) / w;
    float4 sum = 0.f;
    for (uint i = 0; i < count; i++) {
        int u = x + int(taps[i * 3]), v = y + int(taps[i * 3 + 1]);
        if (u < 0 || v < 0 || u >= w || v >= h) {
            if (clear) continue;
            u = clamp(u, 0, w - 1);
            v = clamp(v, 0, h - 1);
        }
        sum += plateAt(from, uint(v * w + u)) * real_of(taps[i * 3 + 2]);
    }
    platePut(p, index_, sum);
}

// ---- Glow: effect.glowOn ----

// effect.brightRow.
// @kernel bright: p=buffer v=buffer threshold=real knee=real
static void effect_bright(device uint *p, device uint *v, float threshold, float knee, uint index_) {
    float4 c = plateAt(p, index_);
    float d = min(max(max(c.x, c.y), c.z), c.w) - c.w * threshold, k = c.w * knee, t = d + k;
    if (t > 0.f) {
        t = min(t, 2.f * k);
        d = max(d, k > 0.f ? t * t / (4.f * k) : 0.f);
    } else d = 0.f;
    v[index_] = word_of(d);
}

// effect.widenLight: what a level of w by h cells shows at (x, y) of the finer one.
static float lightAt(const device uint *v, uint at, uint w, uint h, uint x, uint y) {
    float4 kx = x & 1 ? float4(0.03125f, 0.46875f, 0.46875f, 0.03125f) : float4(0.1875f, 0.625f, 0.1875f, 0.f);
    float4 ky = y & 1 ? float4(0.03125f, 0.46875f, 0.46875f, 0.03125f) : float4(0.1875f, 0.625f, 0.1875f, 0.f);
    int i = int(x / 2) - 1, j = int(y / 2) - 1;
    float sum = 0.f;
    for (int b = 0; b < 4; b++) {
        if (j + b < 0 || j + b >= int(h)) continue;
        for (int a = 0; a < 4; a++)
            if (i + a >= 0 && i + a < int(w)) sum += real_of(v[at + uint((j + b) * int(w) + i + a)]) * (kx[a] * ky[b]);
    }
    return sum;
}

// effect.spreadLight.
// @kernel spread: v=buffer to=whole across=whole at=whole w=whole h=whole padX=whole padY=whole weight=real
static void effect_spread(device uint *v, uint to, uint across, uint at, uint w, uint h, uint padX, uint padY, float weight, uint index_) {
    float light = lightAt(v, at, w, h, index_ % across + padX, index_ / across + padY);
    v[to + index_] = word_of(real_of(v[to + index_]) * (1.f - weight) + light * weight);
}

// effect.finishGlow.
// @kernel shine: p=buffer v=buffer at=whole w=whole h=whole padX=whole padY=whole gain=real falloff=real r=real g=real b=real most=real mix_=real
static void effect_shine(device uint *p, device uint *v, uint at, uint w, uint h, uint padX, uint padY, float gain, float falloff, float r, float g, float b, float most, float mix_, uint index_) {
    float k = lightAt(v, at, w, h, index_ % p[0] + padX, index_ / p[0] + padY) * gain;
    k = k / (1.f + k);
    if (falloff != 1.f) k = raised(k, falloff);
    float4 c = plateAt(p, index_);
    if (c.w == 0.f && k == 0.f) return;
    float3 ink = min(max(c.xyz, 0.f), c.w);
    ink += (1.f - ink) * (k * float3(r, g, b));
    platePut(p, index_, float4(c.xyz + (ink - c.xyz) * mix_, c.w + (1.f - c.w) * k * most * mix_));
}

// ---- Matte cleanup and drop shadow ----

// The alpha of a plate, or of a picture that has nothing else. That one has a header of
// eight words too.
static float alphaOf(const device uint *p, uint i, bool thin) { return real_of(thin ? p[8 + i] : p[11 + i * 4]); }

// effect.alphaRange: the lowest and highest alpha of a tile.
// @kernel tiles: p=buffer own=buffer thin=flag cols=whole
static void effect_tiles(device uint *p, device uint *own, bool thin, uint cols, uint index_) {
    uint x0 = index_ % cols * effect_TILE, y0 = index_ / cols * effect_TILE, x1 = min(x0 + effect_TILE, p[0]), y1 = min(y0 + effect_TILE, p[1]);
    float low = INFINITY, high = 0.f;
    for (uint y = y0; y < y1; y++)
        for (uint x = x0; x < x1; x++) {
            float a = max(alphaOf(p, y * p[0] + x, thin), 0.f);
            low = min(low, a);
            high = max(high, a);
        }
    own[index_ * 2] = word_of(low);
    own[index_ * 2 + 1] = word_of(high);
}

// The same with the eight tiles around it, behind the first list.
// @kernel ranges: own=buffer cols=whole rows=whole
static void effect_ranges(device uint *own, uint cols, uint rows, uint index_) {
    uint x = index_ % cols, y = index_ / cols;
    float low = INFINITY, high = 0.f;
    for (uint j = y > 0 ? y - 1 : 0; j < min(y + 2, rows); j++)
        for (uint i = x > 0 ? x - 1 : 0; i < min(x + 2, cols); i++) {
            low = min(low, real_of(own[(j * cols + i) * 2]));
            high = max(high, real_of(own[(j * cols + i) * 2 + 1]));
        }
    own[(cols * rows + index_) * 2] = word_of(low);
    own[(cols * rows + index_) * 2 + 1] = word_of(high);
}
static float2 rangeOf(const device uint *own, uint2 at, uint w, uint h) {
    uint cols = (w + effect_TILE - 1) / effect_TILE, rows = (h + effect_TILE - 1) / effect_TILE;
    uint t = (cols * rows + at.y / effect_TILE * cols + at.x / effect_TILE) * 2;
    return as_type<float2>(uint2(own[t], own[t + 1]));
}

// effect.addCover: a pixel with its alpha changed.
static float4 recovered(float4 c, float alpha, float4 donor) {
    if (alpha == c.w) return c;
    if (alpha <= 0.f) return 0.f;
    if (alpha < c.w) return float4(c.xyz * (alpha / c.w), alpha);
    return float4(c.xyz + donor.xyz * ((alpha - c.w) / max(donor.w, 1e-20f)), alpha);
}

static uint heldAt(int2 q, uint w, uint h) { return uint(clamp(q.y, 0, int(h) - 1)) * w + uint(clamp(q.x, 0, int(w) - 1)); }

// effect.chokePixel. The list holds dx, dy and dx^2 + dy^2 for each point of a disc, nearest
// first, and the first `inner` of them belong to the smaller of two radii.
// @kernel choke: p=buffer from=buffer own=buffer taps=buffer keys=buffer count=whole inner=whole grow=flag part=real thin=flag
static void effect_choke(device uint *p, device uint *from, device uint *own, device uint *taps, device uint *keys, uint count, uint inner, bool grow, float part, bool thin, uint index_) {
    uint w = from[0], h = from[1];
    uint2 at = uint2(index_ % w, index_ / w);
    float2 range = rangeOf(own, at, w, h);
    float top = alphaOf(from, index_, thin), best = grow ? range.y : range.x;
    if (range.x == range.y || top == best) return;
    uint a = index_, b = index_;
    // Distinct double alphas may both round to the tile maximum. For a
    // spread keep looking for a strictly larger donor, in the CPU tap order.
    bool colors = grow && !thin;
    const device ulong *alpha = (const device ulong *)keys;
    for (uint i = 0; i < count && (colors || top != best); i++) {
        uint q = heldAt(int2(at) + int2(int(taps[i * 3]), int(taps[i * 3 + 1])), w, h);
        float v = alphaOf(from, q, thin);
        if (colors ? alpha[q] > alpha[b] : (grow ? v > top : v < top)) {
            top = v;
            b = q;
            if (i < inner) a = q;
        }
    }
    if (thin) {
        p[8 + index_] = word_of(real_of(from[8 + a]) * (1.f - part) + real_of(from[8 + b]) * part);
        return;
    }
    float4 c = plateAt(from, index_), one = plateAt(from, a), two = plateAt(from, b), out = recovered(c, one.w, one) * (1.f - part);
    if (part > 0.f) out += recovered(c, two.w, two) * part;
    platePut(p, index_, out);
}

// effect.featherPixel. The third word of a tap is its weight.
// @kernel feather: p=buffer from=buffer own=buffer taps=buffer count=whole amount=real protection=real
static void effect_feather(device uint *p, device uint *from, device uint *own, device uint *taps, uint count, float amount, float protection, uint index_) {
    uint w = from[0], h = from[1];
    uint2 at = uint2(index_ % w, index_ / w);
    float2 range = rangeOf(own, at, w, h);
    if (range.x == range.y) return;
    float4 c = plateAt(from, index_), donor = 0.f;
    float mass = 1.f, delta = 0.f;
    for (uint i = 0; i < count; i++) {
        uint q = heldAt(int2(at) + int2(int(taps[i * 3]), int(taps[i * 3 + 1])), w, h);
        float4 v = plateAt(from, q);
        float gap = v.w - c.w, k = 1.f - protection * gap * gap;
        k = real_of(taps[i * 3 + 2]) * k * k;
        mass += k;
        delta += gap * k;
        if (gap > 0.f) donor += v * k;
    }
    if (delta == 0.f) return;
    platePut(p, index_, recovered(c, saturate(c.w + amount * delta / mass), donor));
}

// effect.alphaRow: the alpha of a plate with `pad` clear pixels around it.
// @kernel veil: p=buffer to=buffer pad=whole
static void effect_veil(device uint *p, device uint *to, uint pad, uint index_) {
    uint w = p[0] + 2 * pad, x = index_ % w - pad, y = index_ / w - pad;
    to[8 + index_] = x < p[0] && y < p[1] ? p[(y * p[0] + x) * 4 + 11] : 0;
}

// effect.underRow: the shadow under a plate, moved by a part of a pixel. Pixel (0, 0) of the
// plate reads the shadow at (left, top) + part.
// @kernel under: p=buffer shade=buffer w=whole h=whole left=whole top=whole fx=real fy=real r=real g=real b=real alpha=real only=flag
static void effect_under(device uint *p, device uint *shade, uint w, uint h, uint left, uint top, float fx, float fy, float r, float g, float b, float alpha, bool only, uint index_) {
    float4 c = only ? float4(0.f) : plateAt(p, index_);
    int x = int(index_ % p[0]) + int(left), y = int(index_ / p[0]) + int(top);
    if (c.w < 1.f && x >= 0 && y >= 0 && x + 1 < int(w) && y + 1 < int(h)) {
        const device float *s = (const device float *)shade + 8 + uint(y) * w + uint(x);
        float k = (s[0] * (1.f - fx) + s[1] * fx) * (1.f - fy) + (s[w] * (1.f - fx) + s[w + 1] * fx) * fy;
        k *= alpha * (1.f - c.w);
        c += float4(r, g, b, 1.f) * k;
    }
    platePut(p, index_, c);
}

// ---- A plane in space: effect.projected ----

// The list holds the record of the effect, then the lines a x + b y + c of its edges.
// @kernel project: p=buffer from=buffer r=buffer edges=whole x0=real y0=real x1=real y1=real
static void effect_project(device uint *p, device uint *from, device uint *r, uint edges, float x0, float y0, float x1, float y1, uint index_) {
    float px = float(index_ % p[0]) + 0.5f, py = float(index_ / p[0]) + 0.5f, cover = 1.f;
    for (uint k = 0; k < edges; k++) cover *= saturate(real_of(r[16 + k * 3]) * px + real_of(r[17 + k * 3]) * py + real_of(r[18 + k * 3]) + 0.5f);
    float zx = real_of(r[3]), zy = real_of(r[6]), z = zx * px + zy * py + real_of(r[9]);
    float4 out = 0.f;
    if (cover > 0.f && z > 0.f) {
        // effect.planePixel.
        float s = (real_of(r[1]) * px + real_of(r[4]) * py + real_of(r[7])) / z, t = (real_of(r[2]) * px + real_of(r[5]) * py + real_of(r[8])) / z;
        float2 d = float2(real_of(r[1]) - zx * s, real_of(r[2]) - zx * t) / z, e = float2(real_of(r[4]) - zy * s, real_of(r[5]) - zy * t) / z;
        float2 low = min(float2(x0, y0) + 0.5f, float2(x0 + x1, y0 + y1) * 0.5f), high = float2(x1, y1) - 0.5f;
        if (dot(d, d) <= 4.f && dot(e, e) <= 4.f) {
            float2 q = max(low, min(high, float2(s, t))) - 0.5f;
            out = clearTap(from, q.x, q.y) * cover;
        } else {
            for (uint j = 0; j < 4; j++) {
                float2 q = float2(s, t) + d * (j & 1 ? 0.25f : -0.25f) + e * (j & 2 ? 0.25f : -0.25f);
                q = max(low, min(high, q)) - 0.5f;
                out += clearTap(from, q.x, q.y) * (cover * 0.25f);
            }
        }
    }
    platePut(p, index_, out);
}

// ---- Light wrap: effect.wrapped ----

// effect.openTiles in two steps: the lowest and highest alpha of a tile, then whether light
// can reach it. The words of the second step come behind those of the first.
// @kernel wrapTiles: p=buffer own=buffer cols=whole
static void effect_wrapTiles(device uint *p, device uint *own, uint cols, uint index_) {
    uint x0 = index_ % cols * effect_WRAP_TILE, y0 = index_ / cols * effect_WRAP_TILE, x1 = min(x0 + effect_WRAP_TILE, p[0]), y1 = min(y0 + effect_WRAP_TILE, p[1]);
    float low = INFINITY, high = 0.f;
    for (uint y = y0; y < y1; y++)
        for (uint x = x0; x < x1; x++) {
            float a = max(alphaOf(p, y * p[0] + x, false), 0.f);
            low = min(low, a);
            high = max(high, a);
        }
    own[index_ * 2] = word_of(low);
    own[index_ * 2 + 1] = word_of(high);
}

// @kernel wrapOpen: own=buffer cols=whole rows=whole far=whole
static void effect_wrapOpen(device uint *own, uint cols, uint rows, uint far, uint index_) {
    uint x = index_ % cols, y = index_ / cols, open = 0;
    float high = real_of(own[index_ * 2 + 1]);
    if (high > 0.f)
        for (uint j = y > far ? y - far : 0; j < min(y + far + 1, rows) && !open; j++)
            for (uint i = x > far ? x - far : 0; i < min(x + far + 1, cols); i++)
                if (real_of(own[(j * cols + i) * 2]) < high) open = 1;
    own[cols * rows * 2 + index_] = open;
}

// effect.reaches: whether light goes on from here to an open tile in this column.
static bool wrapReaches(const device uint *open, uint cols, uint rows, uint x, uint band, uint far) {
    for (uint j = band > far ? band - far : 0; j < min(band + far + 1, rows); j++)
        if (open[j * cols + x]) return true;
    return false;
}

// effect.donorRow and coverRow: the light of the backdrop through what a pixel leaves open.
// @kernel wrapDonors: p=buffer back=buffer light=buffer ma=real mb=real mc=real md=real me=real mf=real
static void effect_wrapDonors(device uint *p, device uint *back, device uint *light, float ma, float mb, float mc, float md, float me, float mf, uint index_) {
    float a = saturate(alphaOf(p, index_, false)), open = 1.f - a, u = float(index_ % p[0]) + 0.5f, v = float(index_ / p[0]) + 0.5f;
    float4 b = 0.f;
    if (open > 0.f) b = clearTap(back, ma * u + mc * v + me - 0.5f, mb * u + md * v + mf - 0.5f) * open;
    ((device float4 *)light)[index_] = b;
}

// effect.acrossRow. The list holds the weights of the two filters, `reach` + 1 each.
// @kernel wrapRow: p=buffer light=buffer mass=buffer own=buffer k=buffer reach=whole cols=whole rows=whole far=whole
static void effect_wrapRow(device uint *p, device uint *light, device uint *mass, device uint *own, device uint *k, uint reach, uint cols, uint rows, uint far, uint index_) {
    int w = int(p[0]), x = int(index_) % w;
    uint row = index_ - uint(x), size = p[0] * p[1];
    if (!wrapReaches(own + cols * rows * 2, cols, rows, uint(x) / effect_WRAP_TILE, index_ / p[0] / effect_WRAP_TILE, far)) return;
    float4 sum = 0.f;
    float open = 0.f, cover = 0.f;
    for (int j = -int(reach); j <= int(reach); j++) {
        uint q = row + uint(clamp(x + j, 0, w - 1));
        float wide = real_of(k[uint(abs(j))]), near = real_of(k[reach + 1 + uint(abs(j))]), a = saturate(alphaOf(p, q, false));
        if (wide != 0.f) sum += ((const device float4 *)light)[q] * wide;
        open += (1.f - a) * wide;
        cover += a * near;
    }
    ((device float4 *)light)[size + index_] = sum;
    ((device float2 *)mass)[index_] = float2(open, cover);
}

// effect.downRow and wrapRow.
// @kernel wrapOver: p=buffer light=buffer mass=buffer own=buffer k=buffer reach=whole cols=whole rows=whole strength=real slope=real lighten=flag show=flag
static void effect_wrapOver(device uint *p, device uint *light, device uint *mass, device uint *own, device uint *k, uint reach, uint cols, uint rows, float strength, float slope, bool lighten, bool show, uint index_) {
    int w = int(p[0]), h = int(p[1]), x = int(index_) % w, y = int(index_) / w;
    float4 c = plateAt(p, index_);
    if (!(c.w > 0.f)) return;
    if (!own[cols * rows * 2 + uint(y) / effect_WRAP_TILE * cols + uint(x) / effect_WRAP_TILE]) {
        // Ink that light does not reach shows as black.
        if (show) platePut(p, index_, float4(0.f, 0.f, 0.f, c.w));
        return;
    }
    float4 sum = 0.f;
    float open = 0.f, cover = 0.f;
    for (int j = -int(reach); j <= int(reach); j++) {
        uint q = uint(clamp(y + j, 0, h - 1) * w + x);
        float wide = real_of(k[uint(abs(j))]), near = real_of(k[reach + 1 + uint(abs(j))]);
        float2 m = ((const device float2 *)mass)[q];
        if (wide != 0.f) sum += ((const device float4 *)light)[p[0] * p[1] + q] * wide;
        open += m.x * wide;
        cover += m.y * near;
    }
    float edge = saturate(2.f * (c.w - cover)), amount = 0.f;
    if (edge < 0.000004f) edge = 0.f;
    if (edge > 0.f) amount = strength * edge / (edge + (1.f - edge) * slope);
    float gain = amount / max(0.03125f, max(open, sum.w));
    if (show) c.xyz = c.w * gain * sum.w;
    else {
        float3 d = c.w * sum.xyz - c.xyz * sum.w;
        c.xyz += gain * (lighten ? max(d, 0.f) : d);
    }
    platePut(p, index_, c);
}

// ---- Tracked surfaces: effect.surfaced ----
// src/mac/shaders/fx_surface.metal.inc

// effect.surfaceFixed. Add the three terms before rounding to a float.
static float sheetFloat(ulong word) {
    bool negative = (word >> 63) != 0;
    ulong magnitude = negative ? 0ul - word : word;
    float value = float(uint(magnitude >> 32)) * 0x1p-16f + float(uint(magnitude)) * 0x1p-48f;
    return negative ? -value : value;
}

// The last fraction of a texel matters where a foil print takes the
// square root of nearly black ink. Divide the homogeneous coordinates
// once, then recover the residual using the high and low halves of Q48.
static float sheetResidual(ulong a, ulong q, float u, float denom) {
    float hi = float(int(a >> 32)) * 0x1p-16f, lo = float(uint(a)) * 0x1p-48f;
    float qi = float(int(q >> 32)) * 0x1p-16f, qf = float(uint(q)) * 0x1p-48f;
    return (fma(-u, qi, hi) + fma(-u, qf, lo)) / denom;
}

// effect.clothTap, with the offset measured from a nearby whole texel.
// Clamp to the source box before computing the four bilinear weights.
static void sheetTap(thread uint *out, const device uint *p, const device uint *r, float x, float y, float sx, float sy, float weight) {
    float w = real_of(r[6]), h = real_of(r[7]);
    float left = real_of(r[4]) - 0.5f, top = real_of(r[5]) - 0.5f;
    float low = clamp(left + min(0.5f, w * 0.5f), 0.f, float(p[0] - 1));
    float high = clamp(left + w - 0.5f, low, float(p[0] - 1));
    float dx = clamp(sx, low - x, high - x);
    low = clamp(top + min(0.5f, h * 0.5f), 0.f, float(p[1] - 1));
    high = clamp(top + h - 0.5f, low, float(p[1] - 1));
    float dy = clamp(sy, low - y, high - y);
    uint column = uint(x + floor(dx)), row = uint(y + floor(dy));
    float u = dx - floor(dx), v = dy - floor(dy);
    uint i0 = 8 + (row * p[0] + column) * 4;
    uint i1 = column + 1 < p[0] ? i0 + 4 : i0;
    uint stride = row + 1 < p[1] ? p[0] * 4 : 0;
    for (uint l = 0; l < 4; l++) {
        float a = (1.f - u) * real_of(p[i0 + l]) + u * real_of(p[i1 + l]);
        float b = (1.f - u) * real_of(p[i0 + stride + l]) + u * real_of(p[i1 + stride + l]);
        out[l] = word_of(real_of(out[l]) + weight * ((1.f - v) * a + v * b));
    }
}

// effect.artPixel and effect.fabricPixel. The two unused words 12 and 13
// of each sample carry the projected coordinates' residuals.
static void sheetPixel(device uint *p, uint to, device uint *src, device uint *r, device uint *k, thread uint *quad, uint i, thread uint *g) {
    uint o = i * effect_QUAD;
    float w = real_of(r[6]), h = real_of(r[7]);
    float left = real_of(r[4]) - 0.5f, top = real_of(r[5]) - 0.5f;
    float u = real_of(quad[o]), v = real_of(quad[o + 1]), iz = 1.f / real_of(quad[o + 2]);
    float du = real_of(quad[o + 3]), dv = real_of(quad[o + 4]);
    float s = u + du, t = v + dv;
    float x = floor(s * w + left), y = floor(t * h + top);
    float a = fma(s, w, left - x) + ((u - s + du) + real_of(quad[o + 12])) * w;
    float b = fma(t, h, top - y) + ((v - t + dv) + real_of(quad[o + 13])) * h;
    float dx = ((real_of(g[0]) - u * real_of(g[2])) * iz + effect_along(quad, i, 3)) * w;
    float dy = ((real_of(g[1]) - v * real_of(g[2])) * iz + effect_along(quad, i, 4)) * h;
    float ex = ((real_of(g[3]) - u * real_of(g[5])) * iz + effect_down(quad, i, 3)) * w;
    float ey = ((real_of(g[4]) - v * real_of(g[5])) * iz + effect_down(quad, i, 4)) * h;
    float four = effect_smooth(max(dx * dx + dy * dy, ex * ex + ey * ey) - 4.f, 1.0625f);
    uint scratch[8] = {};
    if (four < 1.f) sheetTap(scratch, src, r, x, y, a, b, 1.f - four);
    if (four > 0.f) for (uint j = 0; j < 4; j++) {
        float h1 = j % 2 ? 0.25f : -0.25f, h2 = j / 2 ? 0.25f : -0.25f;
        sheetTap(scratch, src, r, x, y, a + h1 * dx + h2 * ex, b + h1 * dy + h2 * ey, 0.25f * four);
    }
    if (!k[2]) {
        for (uint l = 0; l < 4; l++) p[to + l] = scratch[l];
        return;
    }
    float alpha = real_of(scratch[3]);
    float gain = 1.f + (real_of(quad[o + 5]) - 1.f) * real_of(k[6]);
    float glow = alpha * real_of(k[7]) * real_of(quad[o + 6]);
    bool printed = real_of(k[10]) > 0.f && real_of(k[11]) > 0.f;
    if (printed) {
        for (uint l = 0; l < 3; l++) scratch[4 + l] = scratch[l];
        effect_printed(scratch, quad, i, k, gain);
    }
    float seen = 1.f + (real_of(quad[o + 7]) - 1.f) * real_of(k[8]);
    for (uint l = 0; l < 3; l++) {
        float value = real_of(scratch[l]) * gain + glow;
        if (printed) value += (real_of(scratch[4 + l]) - value) * real_of(k[11]);
        p[to + l] = word_of(value * seen);
    }
    p[to + 3] = word_of(alpha * seen);
}

// One thread owns a 2 by 2 block, even where an edge divides it. Each
// visible face needs all four samples for the differences of fabricQuad.
// The helper samples never write a neighbouring face's pixels.
// @kernel cloth: p=buffer from=buffer r=buffer owner=buffer planes=buffer fields=buffer
static void sheetBlock(device uint *p, device uint *from, device uint *r, device uint *owner, device uint *planes, device uint *fields, uint index_) {
    uint w = p[0], h = p[1], across = (w + 1) / 2;
    uint x = 2 * (index_ % across), y = 2 * (index_ / across);
    uint tags[4], at[4];
    for (uint i = 0; i < 4; i++) {
        uint px = x + i % 2, py = y + i / 2;
        tags[i] = 0;
        if (px >= w || py >= h) continue;
        uint pixel = py * w + px;
        tags[i] = owner[pixel];
        at[i] = 8 + pixel * 4;
        if (!tags[i]) for (uint l = 0; l < 4; l++) p[at[i] + l] = 0;
    }
    device uint *k = r + 16;
    for (uint first = 0; first < 4; first++) {
        uint face = tags[first];
        if (!face) continue;
        const device ulong *m = (const device ulong *)planes + (face - 1) * 9;
        uint g[6], quad[4 * effect_QUAD], scratch[8];
        for (uint l = 0; l < 6; l++) g[l] = word_of(sheetFloat(m[l]));
        for (uint i = 0; i < 4; i++) {
            ulong px = x + i % 2, py = y + i / 2;
            ulong depth = m[8] + px * m[2] + py * m[5];
            float q = max(sheetFloat(depth), 1.f / 4096.f);
            uint o = i * effect_QUAD;
            for (uint l = 0; l < 2; l++) {
                ulong a = m[6 + l] + px * m[l] + py * m[3 + l];
                float u = sheetFloat(a) / q;
                quad[o + l] = word_of(u);
                quad[o + 12 + l] = word_of(q <= 1.f / 4096.f ? 0.f : sheetResidual(a, depth, u, q));
            }
            quad[o + 2] = word_of(q);
        }
        if (k[2]) effect_fabricQuad(quad, scratch, from, r, fields, k);
        // Keep the displacement itself for differences. Subtracting two
        // rounded positions here would lose precision on a wide plate.
        for (uint i = 0; i < 4; i++) {
            uint o = i * effect_QUAD;
            for (uint l = 0; l < 2; l++) {
                float shift = k[2] ? effect_detail(fields, k, real_of(quad[o]), real_of(quad[o + 1]), l) * real_of(k[5]) / 32768.f : 0.f;
                quad[o + 3 + l] = word_of(shift);
            }
        }
        for (uint i = first; i < 4; i++) {
            if (tags[i] != face) continue;
            tags[i] = 0;
            sheetPixel(p, at[i], from, r, k, quad, i, g);
        }
    }
}

// ---- Pictures of a transition: transition.picture ----

// @kernel picture: c=buffer p=buffer x0=whole y0=whole across=whole left=real top=real w=real h=real alpha=real
static void effect_picture(device uint *c, device uint *p, uint x0, uint y0, uint across, float left, float top, float w, float h, float alpha, uint index_) {
    uint x = x0 + index_ % across, y = y0 + index_ / across, to = y * c[0] + x, n = p[0], m = p[1];
    float2 k[4];
    uint2 a[4], b[4];
    bool2 in[4];
    // Four samples across a pixel, each between two texels.
    for (uint j = 0; j < 4; j++) {
        float2 u = (float2(float(x - x0), float(y - y0)) + (float(j) + 0.5f) * 0.25f) * float2(w, h) + float2(left, top);
        in[j] = u >= 0.f && u < 1.f;
        float2 q = clamp(u * float2(n, m) - 0.5f, 0.f, float2(n - 1, m - 1));
        a[j] = uint2(q);
        b[j] = min(a[j] + 1, uint2(n - 1, m - 1));
        k[j] = q - float2(a[j]);
    }
    float4 s = 0.f;
    for (uint j = 0; j < 4; j++) {
        if (!in[j].y) continue;
        for (uint i = 0; i < 4; i++) {
            if (!in[i].x) continue;
            float4 up = mix(plateAt(p, a[j].y * n + a[i].x), plateAt(p, a[j].y * n + b[i].x), k[i].x);
            float4 down = mix(plateAt(p, b[j].y * n + a[i].x), plateAt(p, b[j].y * n + b[i].x), k[i].x);
            s += mix(up, down, k[j].y);
        }
    }
    s *= alpha * 0.0625f;
    if (all(s == 0.f)) return;
    inkPut(c, to, s + inkAt(c, to) * (1.f - s.w));
}
