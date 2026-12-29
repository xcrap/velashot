// The film look: what works in another way on the GPU than in the packages grade,
// gradefilm, gradebloom and so on. The formulas of a pixel come from there.

static bool color_finite(float x) { return (word_of(x) & 0x7F800000u) != 0x7F800000u; }

// The CPU has a table for this one, up to 65.
template <typename A> static float gradeaperture_fall(A, float x) { return x < 65.f ? exp(-x) : 0.f; }

// Which color one row of a larger level sees of the horizontal wings around it, for
// gradebloom.wings.
template <typename A> static float3 look_wing(A p, uint from, uint w, uint h, float y, uint dw, float stretch, uint i) {
    float py = clamp(y, 0.f, float(h - 1));
    uint j = uint(py), under = j + 1 < h ? w * 4 : 0;
    float f = py - float(j), x = (float(i) + 0.5f) * float(w) / float(dw) - 0.5f;
    uint line = from + j * w * 4;
    float3 sum = 0.f;
    for (int t = -4; t <= 4; t++) {
        if (!t) continue;
        float u = x + float(t) * (0.65f + 0.25f * stretch), low = floor(u), e = u - low;
        uint a = line + uint(clamp(int(low), 0, int(w) - 1)) * 4, b = line + uint(clamp(int(low) + 1, 0, int(w) - 1)) * 4;
        float3 one = mix(vec_load(p, a), vec_load(p, a + under), f), two = mix(vec_load(p, b), vec_load(p, b + under), f);
        sum += mix(one, two, e) * (float(5 - abs(t)) * 0.05f);
    }
    return sum;
}

// @translated

// ---- Blurs ----

// The weights of grade.blur: one thread for each distance from the middle.
// @kernel bell: to=buffer sigma=real total=real
static void solve_bell(device uint *to, float sigma, float total, uint index_) {
    float x = float(index_) / sigma;
    to[index_] = word_of(exp(-0.5f * x * x) / total);
}

// grade.smooth for all rows, or with `down` for all columns.
// @kernel smooth: from=buffer to=buffer bell=buffer fromAt=whole toAt=whole w=whole h=whole reach=whole down=whole
static void solve_smooth(device uint *from, device uint *to, device uint *bell, uint fromAt, uint toAt, uint w, uint h, uint reach, uint down, uint index_) {
    uint x = index_ % w, y = index_ / w, i = down ? y : x, last = (down ? h : w) - 1, step = down ? 3 * w : 3;
    uint line = fromAt + 3 * (down ? x : y * w);
    float3 sum = vec_load(from, line + i * step) * real_of(bell[0]);
    for (uint j = 1; j <= reach; j++) {
        uint a = i > j ? i - j : 0, b = min(i + j, last);
        sum += (vec_load(from, line + a * step) + vec_load(from, line + b * step)) * real_of(bell[j]);
    }
    vec_store(to, toAt + 3 * index_, sum);
}

// gradebloom.across: rows of n channels by a list of windows, which starts at word `list`
// of `t`. One thread for each cell that comes out.
// @kernel across: src=buffer out=buffer t=buffer from=whole w=whole to=whole dw=whole n=whole list=whole share=real
static void solve_across(device uint *src, device uint *out, device uint *t, uint from, uint w, uint to, uint dw, uint n, uint list, float share, uint index_) {
    uint j = index_ % dw, y = index_ / dw, taps = t[list], e = list + 1 + j * (taps + 1);
    for (uint q = 0; q < n; q++) {
        uint s = from + (y * w + t[e]) * n + q, b = to + index_ * n + q;
        float v = 0.f;
        for (uint k = 0; k < taps; k++) v += real_of(t[e + 1 + k]) * real_of(src[s + k * n]);
        float old = share == 1.f ? 0.f : real_of(out[b]);
        out[b] = word_of(old + (v - old) * share);
    }
}

// gradebloom.along: the same down the columns, for rows of w words.
// @kernel along: src=buffer out=buffer t=buffer from=whole w=whole to=whole list=whole
static void solve_along(device uint *src, device uint *out, device uint *t, uint from, uint w, uint to, uint list, uint index_) {
    uint taps = t[list], e = list + 1 + index_ / w * (taps + 1), s = from + t[e] * w + index_ % w;
    float v = 0.f;
    for (uint k = 0; k < taps; k++) v += real_of(t[e + 1 + k]) * real_of(src[s + k * w]);
    out[to + index_] = word_of(v);
}

// ---- The lens ----

// gradefilm.padded: the canvas with its border repeated.
// @kernel padded: c=buffer p=buffer
static void solve_padded(device uint *c, device uint *p, uint index_) {
    uint w = c[0], h = c[1], side = w + 2 * gradefilm_EDGE;
    int2 at = clamp(int2(index_ % side, index_ / side) - int(gradefilm_EDGE), int2(0), int2(w, h) - 1);
    uint3 v = vec_words(c, 8 + (uint(at.y) * w + uint(at.x)) * 3);
    p[index_ * 3] = v.x;
    p[index_ * 3 + 1] = v.y;
    p[index_ * 3 + 2] = v.z;
}

// @kernel dim: c=buffer at=whole by=real
static void solve_dim(device uint *c, uint at, float by, uint index_) { c[at + index_] = word_of(real_of(c[at + index_]) * by); }

// ---- The negative and the print ----

// gradetone.toneRow, with the exact functions of one color in place of its tables.
// @kernel tone: c=buffer p=buffer gain=real
static void solve_tone(device uint *c, device uint *p, float gain, uint index_) {
    uint w = c[0], h = c[1], at = 8 + index_ * 3;
    float aspect = float(w) / float(h), edge = gradetone_edgeOf(p, aspect);
    float u = ((float(index_ % w) + 0.5f) / float(w) - 0.5f) * aspect, v = (float(index_ / w) + 0.5f) / float(h) - 0.5f;
    float k = 1.f / (1.f + edge * u * u + edge * v * v);
    float3 l = vec_load(c, at) * (k * k * gain);
    color_Rgb o = {l.x, l.y, l.z};
    float dyes = real_of(p[gradelook_SUB_SAT]), stock = real_of(p[gradelook_STOCK]), warmth = real_of(p[gradelook_PRINT_WARMTH]), lift = real_of(p[gradelook_TOE]);
    if (dyes > 0.f) o = gradetone_dye(o, dyes);
    float slope = real_of(p[gradelook_CONTRAST]);
    o = real_of(p[gradelook_OCIO]) > 0.5f ? gradetone_ocio(o, slope) : grade_agx(o.r, o.g, o.b, slope);
    if (stock > 0.f) o = gradetone_printMix(o, stock);
    if (warmth != 0.f || lift > 0.f) o = gradetone_chemistry(o, warmth, lift, real_of(p[gradelook_TOE_WARMTH]));
    vec_store(c, at, float3(o.r, o.g, o.b));
}

// ---- Paper and grain ----

// One octave of gradegrain.weave at pixel (x, y).
static float look_octave(uint x, uint y, uint seed, uint salt, float step, float shift, float k) {
    float u = (float(x) + 0.5f) * step + shift, v = (float(y) + 0.5f) * step + shift;
    uint i = uint(u), j = uint(v), a = grade_hash32(seed * 3 + 1) ^ salt, b = grade_hash32(seed * 3 + 2) ^ salt, c = grade_hash32(seed * 3 + 3) ^ salt;
    float f = u - float(i), g = v - float(j);
    f = f * f * (3.f - 2.f * f);
    g = g * g * (3.f - 2.f * g);
    i += 8192;
    j += 8192;
    float top = mix(gradegrain_corner(i, j, a, b, c), gradegrain_corner(i + 1, j, a, b, c), f);
    float bottom = mix(gradegrain_corner(i, j + 1, a, b, c), gradegrain_corner(i + 1, j + 1, a, b, c), f);
    return mix(top, bottom, g) * k;
}

// gradegrain.sheetRow, with the numbers of gradegrain.loom.
static float look_sheet(uint x, uint y, uint h, uint seed) {
    float step = 459.f / float(h), third = 0.7f / 1.5f;
    return look_octave(x, y, seed, 0, step, 0.f, third) + look_octave(x, y, seed, 0x68E31DA4u, step * 2.f, 7.31f, third * 0.5f) + 0.15f;
}

// gradegrain.silverRow: what one pixel of brightness l gets.
static float look_silver(uint x, uint y, uint seed, float amount, float stock, float l, float covered) {
    if (!(l < 1.f)) return 0.f;
    uint a = grade_hash32(seed), above = grade_hash32(y + (a ^ 0x85EBCA6Bu)), below = grade_hash32(y + 1 + (a ^ 0x85EBCA6Bu));
    uint clump = (grade_hash32(x + above) >> 8) + (grade_hash32(x + 1 + above) >> 8) + (grade_hash32(x + below) >> 8) + (grade_hash32(x + 1 + below) >> 8);
    uint n = (grade_hash32(x + grade_hash32(y + a)) >> 8) + (grade_hash32(x + grade_hash32(y + (a ^ 0x9E3779B9u))) >> 8);
    float s = min(l * 5.f, 1.f), k = (1.f - l * l) * (0.4f + 0.6f * s * s * (3.f - 2.f * s));
    if (stock > 0.f) {
        s = clamp((l - 0.015f) * 5.714285714285714f, 0.f, 1.f);
        k += (sqrt(max(4.f * l * (1.f - l), 0.f)) * s * s * (3.f - 2.f * s) - k) * stock;
        k *= 1.f - covered * stock;
    }
    return k * amount * ((float(n) * 0.75f + float(clump) * 0.525f) * 5.960464477539063e-8f - 1.8f);
}

// gradegrain.dyeRow: the noise of all clouds at a pixel, straight from the hashes that the
// CPU keeps in tables. `t` is gradegrain.cloudPlan.
static float3 look_dyes(device uint *t, uint x, uint y) {
    float3 sum = 0.f;
    for (uint m = 0; m < t[0]; m++) {
        device uint *o = t + gradegrain_LIST + m * gradegrain_OCTAVE;
        float u = real_of(o[gradegrain_FROM_U]) + real_of(o[gradegrain_STEP_UY]) * (float(y) + 0.5f) + real_of(o[gradegrain_STEP_UX]) * float(x);
        float v = real_of(o[gradegrain_FROM_V]) + real_of(o[gradegrain_STEP_VY]) * (float(y) + 0.5f) + real_of(o[gradegrain_STEP_VX]) * float(x);
        uint i = uint(u), j = uint(v);
        float2 f = float2(u - float(i), v - float(j));
        f = f * f * f * (f * (f * 6.f - 15.f) + 10.f);
        float2 k = 1.f / sqrt(1.f - 2.f * f * (1.f - f)), low = (1.f - f) * k, high = f * k;
        uint one = grade_hash32(o[gradegrain_FIRST_J] + j + o[gradegrain_SEED]) + o[gradegrain_FIRST_I] + i;
        uint two = grade_hash32(o[gradegrain_FIRST_J] + j + 1 + o[gradegrain_SEED]) + o[gradegrain_FIRST_I] + i;
        float4 n = float4(uint4(grade_hash32(one), grade_hash32(one + 1), grade_hash32(two), grade_hash32(two + 1)) >> 8) * 5.960464477539063e-8f - 0.5f;
        sum += ((n.x * low.x + n.y * high.x) * low.y + (n.z * low.x + n.w * high.x) * high.y) * vec_load(o, gradegrain_STRENGTH);
    }
    return sum;
}

// gradegrain.finishRow. `titles` is 1 when `over` holds a plate with lettering, `dyed` when
// `t` holds clouds, and `last` when the result must stay between 0 and 1.
// @kernel finish: c=buffer p=buffer t=buffer over=buffer seed=whole plate=whole titles=whole dyed=whole last=whole
static void solve_finish(device uint *c, device uint *p, device uint *t, device uint *over, uint seed, uint plate, uint titles, uint dyed, uint last, uint index_) {
    uint w = c[0], h = c[1], x = index_ % w, y = index_ / w, at = 8 + index_ * 3;
    float3 v = vec_load(c, at);
    v = float3(color_encode(v.x > 0.f ? min(v.x, 1.f) : 0.f), color_encode(v.y > 0.f ? min(v.y, 1.f) : 0.f), color_encode(v.z > 0.f ? min(v.z, 1.f) : 0.f));
    float tooth = real_of(p[gradelook_TOOTH]), amount = real_of(p[gradelook_GRAIN]);
    if (tooth > 0.001f) {
        float k = 1.f - 0.24f * tooth * (1.f - saturate(4.f * look_sheet(x, y, h, 4) - 1.1f));
        float lift = 0.025f * tooth * saturate(2.6f - 4.f * look_sheet(x, y, h, 9));
        v = v * (k * (1.f - lift)) + lift;
    }
    if (amount > 0.f) {
        float l = v.x * 0.2126f + v.y * 0.7152f + v.z * 0.0722f, covered = titles ? real_of(over[8 + index_ * 4 + 3]) : 0.f;
        if (!dyed) v += look_silver(x, y, seed, amount, plate ? real_of(p[gradelook_STOCK]) : 0.f, l, covered);
        else if (l > 0.f && l < 1.f) {
            float k = 1.f;
            if (l < 0.14f) {
                k = l * 7.142857142857143f;
                k = k * k * (3.f - 2.f * k);
            }
            if (l > 0.45f) {
                float s = (l - 0.45f) * 1.8181818181818181f;
                k *= 1.f - 0.8f * s * s * (3.f - 2.f * s);
            }
            v += look_dyes(t, x, y) * (k * (1.f - l * l * l * l) * amount * (1.f - covered));
        }
    }
    v = float3(color_decode(v.x > 0.f ? min(v.x, 1.f) : 0.f), color_decode(v.y > 0.f ? min(v.y, 1.f) : 0.f), color_decode(v.z > 0.f ? min(v.z, 1.f) : 0.f));
    vec_store(c, at, last ? saturate(v) : v);
}

// ---- Rays of an iris ----

static float look_cell(device uint *a, uint w, uint h, int x, int y) {
    return x < 0 || y < 0 || x >= int(w) || y >= int(h) ? 0.f : real_of(a[uint(y) * w + uint(x)]);
}

// gradeaperture.shifted: a plane read (dx, dy) away, dark outside.
static float look_shifted(device uint *a, uint w, uint h, uint x, uint y, float dx, float dy) {
    float fx = floor(dx), fy = floor(dy), ax = dx - fx, ay = dy - fy;
    int i = int(x) + int(fx), j = int(y) + int(fy);
    return mix(mix(look_cell(a, w, h, i, j), look_cell(a, w, h, i + 1, j), ax), mix(look_cell(a, w, h, i, j + 1), look_cell(a, w, h, i + 1, j + 1), ax), ay);
}

// Five taps along (dx, dy): gradeaperture.comb and tent, and gradeprint.step.
// @kernel comb: src=buffer out=buffer w=whole h=whole dx=real dy=real own=real near=real far=real
static void solve_comb(device uint *src, device uint *out, uint w, uint h, float dx, float dy, float own, float near, float far, uint index_) {
    uint x = index_ % w, y = index_ / w;
    float sum = real_of(src[index_]) * own + (look_shifted(src, w, h, x, y, dx, dy) + look_shifted(src, w, h, x, y, -dx, -dy)) * near;
    if (far != 0.f) sum += (look_shifted(src, w, h, x, y, 2.f * dx, 2.f * dy) + look_shifted(src, w, h, x, y, -2.f * dx, -2.f * dy)) * far;
    out[index_] = word_of(sum);
}

// @kernel gather: src=buffer out=buffer at=whole
static void solve_gather(device uint *src, device uint *out, uint at, uint index_) { out[at + index_] = word_of(real_of(out[at + index_]) + real_of(src[index_])); }

// Registers of the meter. DARK is not zero when nothing in the picture spreads.
constant uint LOOK_DARK = 3900, LOOK_ANY = 3901, LOOK_TOTAL = 3902, LOOK_MX = 3903, LOOK_MY = 3904, LOOK_M2 = 3905;

// What pixel (x, y) spreads, and its weight for the middle of the light: the first loop of
// gradeaperture.stopBy.
static float2 look_metered(device uint *c, device uint *stars, uint stellar, uint x, uint y) {
    if (stellar) return real_of(stars[y * c[0] + x]);
    float3 l = max(vec_load(c, 8 + (y * c[0] + x) * 3), 0.f);
    if (!any(l > 4.f)) return 0.f;
    float m = max(l.x, max(l.y, l.z)), t = min((m - 4.f) * 0.16666666666666666f, 1.f);
    return float2((m - 4.f) * t * t * (3.f - 2.f * t), l.x * 0.38f + l.y * 0.52f + l.z * 0.1f - 4.f);
}

// One thread for each cell of half the size. `sums` gets four numbers of each cell.
// @kernel meter: c=buffer stars=buffer energy=buffer sums=buffer stellar=whole
static void solve_meter(device uint *c, device uint *stars, device uint *energy, device uint *sums, uint stellar, uint index_, uint total_) {
    uint w = c[0], h = c[1], hw = (w + 1) / 2;
    float light = 0.f, weight = 0.f, mx = 0.f, my = 0.f;
    for (uint n = 0; n < 4; n++) {
        uint x = index_ % hw * 2 + (n & 1), y = index_ / hw * 2 + (n >> 1);
        if (x >= w || y >= h) continue;
        float2 a = look_metered(c, stars, stellar, x, y);
        if (a.x > 0.f) light += 0.25f * a.x;
        if (a.y > 0.f) {
            weight += a.y;
            mx += (float(x) + 0.5f - 0.5f * float(w)) * a.y;
            my += (float(y) + 0.5f - 0.5f * float(h)) * a.y;
        }
    }
    energy[index_] = word_of(light);
    sums[index_] = light > 0.f ? 1 : 0;
    sums[total_ + index_] = word_of(weight);
    sums[2 * total_ + index_] = word_of(mx);
    sums[3 * total_ + index_] = word_of(my);
}

// How far the light is from its middle, squared. The CPU takes this from sums of doubles.
// @kernel meterWide: c=buffer stars=buffer sums=buffer stellar=whole
static void solve_meterWide(device uint *c, device uint *stars, device uint *sums, device uint *held_, uint stellar, uint index_) {
    uint w = c[0], h = c[1], hw = (w + 1) / 2;
    float total = real_of(held_[LOOK_TOTAL]), sum = 0.f;
    float2 middle = float2(real_of(held_[LOOK_MX]), real_of(held_[LOOK_MY])) / total;
    for (uint n = 0; total > 0.f && n < 4; n++) {
        uint x = index_ % hw * 2 + (n & 1), y = index_ / hw * 2 + (n >> 1);
        if (x >= w || y >= h) continue;
        float2 a = look_metered(c, stars, stellar, x, y), d = float2(float(x), float(y)) + 0.5f - 0.5f * float2(w, h) - middle;
        if (a.y > 0.f) sum += dot(d, d) * a.y;
    }
    sums[index_] = word_of(sum);
}

// The head of a stop, from the sums. `k1080` is 1080 over the height of the frame.
// @kernel meterDone: s=buffer k1080=real stock=real stellar=whole
static void solve_meterDone(device uint *s, device uint *held_, float k1080, float stock, uint stellar) {
    held_[LOOK_DARK] = held_[LOOK_ANY] ? 0 : 1;
    s[gradeaperture_LIT] = held_[LOOK_ANY] ? 1 : 0;
    float total = real_of(held_[LOOK_TOTAL]);
    if (!held_[LOOK_ANY] || !(total > 0.f)) return;
    s[gradeaperture_CENTER_X] = word_of(real_of(held_[LOOK_MX]) / total);
    s[gradeaperture_CENTER_Y] = word_of(real_of(held_[LOOK_MY]) / total);
    float variance = max(real_of(held_[LOOK_M2]) / total, 0.f), pitch = stellar ? k1080 * k1080 : 1.f;
    float flux = total * k1080 * k1080, seen = total * pitch;
    float point = exp(-variance * pitch / 83.f) * seen / (seen + 27.f + (2.6f - 27.f) * stock);
    s[gradeaperture_FLUX] = word_of(flux);
    s[gradeaperture_RMS] = word_of(sqrt(variance) * k1080);
    s[gradeaperture_POINT] = word_of(point);
    s[gradeaperture_BUNDLE] = word_of(stock * (1.f - point) * exp(-flux / 31000.f));
}

// The six ghosts of gradeaperture.coating. `g` is gradeaperture.ghosts.
// @kernel ghosts: c=buffer s=buffer g=buffer coat=real k1=real over=real bx=real by=real
static void solve_ghosts(device uint *c, device uint *s, device uint *g, float coat, float k1, float over, float bx, float by, uint index_) {
    float flux = real_of(s[gradeaperture_FLUX]);
    if (!(flux > 0.f)) return;
    float w = float(c[0]), h = float(c[1]), k1080 = real_of(s[gradeaperture_SCALE]), rms = real_of(s[gradeaperture_RMS]);
    float2 middle = float2(real_of(s[gradeaperture_CENTER_X]), real_of(s[gradeaperture_CENTER_Y])) * k1080, axis = middle / max(1.f, length(middle));
    float2 d = float2(float(index_ % c[0]), float(index_ / c[0])) + 0.5f - 0.5f * float2(w, h);
    float2 at = (d * (over * (1.f - k1 * 4.f / (w * w + h * h) * dot(d, d))) + float2(bx, by)) * k1080;
    float compact = 1.f / (1.f + 0.014f * rms), k = flux / (flux + 1.3f) * coat * (0.52f + 0.92f * compact), a = 0.16f * rms, q = 0.09f + 0.23f * (1.f - compact);
    float3 sum = 0.f;
    for (uint n = 0; n < 6; n++) {
        device uint *o = g + n * 7;
        float radius = real_of(o[1]) + real_of(o[2]) * a, soft = q + real_of(o[3]);
        float2 p = (at - real_of(o[0]) * middle) / radius;
        sum += gradeaperture_ghost(p.x, p.y, axis.x, axis.y, soft, g) * k * vec_load(o, 4);
    }
    vec_store(c, 8 + index_ * 3, vec_load(c, 8 + index_ * 3) + sum);
}

// ---- Print optics ----

// gradeprint.layerRow: a soft plane of lw x lh cells from word `at`, with the stain of its depth.
// @kernel layer: c=buffer soft=buffer at=whole lw=whole lh=whole red=real green=real blue=real
static void solve_layer(device uint *c, device uint *soft, uint at, uint lw, uint lh, float red, float green, float blue, uint index_) {
    uint w = c[0], h = c[1];
    float2 p = clamp(float2((float(index_ % w) + 0.5f) * (float(lw) / float(w)), (float(index_ / w) + 0.5f) * (float(lh) / float(h))) - 0.5f, 0.f, float2(lw - 1, lh - 1));
    uint i = uint(p.x), j = uint(p.y), a = at + j * lw + i, right = i + 1 < lw ? 1 : 0, under = j + 1 < lh ? lw : 0;
    float2 f = p - float2(i, j);
    float v = mix(mix(real_of(soft[a]), real_of(soft[a + right]), f.x), mix(real_of(soft[a + under]), real_of(soft[a + under + right]), f.x), f.y) * red;
    if (v > 0.f) vec_store(c, 8 + index_ * 3, vec_load(c, 8 + index_ * 3) + v * float3(1.f, green, blue));
}

// gradeprint.bright for the three channels, one plane behind the other.
// @kernel bright: c=buffer out=buffer threshold=real
static void solve_bright(device uint *c, device uint *out, float threshold, uint index_, uint total_) {
    float3 v = vec_load(c, 8 + index_ * 3), l = float3(gradeprint_capped(v.x), gradeprint_capped(v.y), gradeprint_capped(v.z));
    l *= any(v > threshold) ? gradeprint_passed(l.x, l.y, l.z, threshold) : 0.f;
    for (uint q = 0; q < 3; q++) out[q * total_ + index_] = word_of(l[q]);
}

// gradeprint.shine: a plane goes into one channel.
// @kernel shine: c=buffer a=buffer channel=whole k=real
static void solve_shine(device uint *c, device uint *a, uint channel, float k, uint index_) {
    uint at = 8 + index_ * 3 + channel;
    c[at] = word_of(real_of(c[at]) + real_of(a[index_]) * k);
}
