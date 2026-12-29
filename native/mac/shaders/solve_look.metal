// Made by solve.py from solve_core.metal, solve_look_core.metal and the
// packages below. Do not edit: change those and run it again.
// from dbae5c0b888e8b15de101ce47df7fe921d52c8c8: color fluid gpulook grade num solve vec
// What every solver on the GPU shares: numbers, vectors, sums over all cells and
// prefix sums. solve.py puts the kernels that it makes from the packages behind it.
#include <metal_stdlib>
using namespace metal;

#pragma METAL fp math_mode(safe)

#define far_call __attribute__((noinline))

// ---- Words ----

// Every array of the CPU keeps its layout. A whole number stays one and a double
// becomes the bits of a float.
static float real_of(uint b) { return as_type<float>(b); }
static uint word_of(float x) { return as_type<uint>(x); }

// ---- Numbers, for packages/num ----

static bool fluid_finite(float x) { return (word_of(x) & 0x7F800000u) != 0x7F800000u; }
static float num_pi() { return M_PI_F; }
static float num_tau() { return 2.f * M_PI_F; }
static float num_abs(float x) { return abs(x); }
static float num_min(float a, float b) { return a < b ? a : b; }
static float num_max(float a, float b) { return a > b ? a : b; }
static float num_clamp(float x, float low, float high) { return min(max(x, low), high); }
static float num_clamp01(float x) { return saturate(x); }
static float num_mix(float a, float b, float u) { return a + (b - a) * u; }
static float num_floor(float x) { return floor(x); }
static float num_ceil(float x) { return ceil(x); }
static float num_round(float x) { return floor(x + 0.5f); }
static float num_exp(float x) { return exp(x); }
static float num_log(float x) { return log(x); }
static float num_log2(float x) { return log2(x); }
static float num_log10(float x) { return log10(x); }
static float num_pow(float a, float y) { return y == 0.f ? 1.f : a <= 0.f ? 0.f : pow(a, y); }
static float num_sin(float x) { return sin(x); }
static float num_cos(float x) { return cos(x); }
static float num_tan(float x) { return tan(x); }
static float num_atan(float x) { return atan(x); }
static float num_atan2(float y, float x) { return x == 0.f && y == 0.f ? 0.f : atan2(y, x); }
static float num_asin(float x) { return asin(clamp(x, -1.f, 1.f)); }
static float num_acos(float x) { return acos(clamp(x, -1.f, 1.f)); }

// ---- Vectors, for packages/vec ----

static float3 vec_add(float3 a, float3 b) { return a + b; }
static float3 vec_sub(float3 a, float3 b) { return a - b; }
static float3 vec_mul(float3 a, float k) { return a * k; }
static float3 vec_scale(float3 a, float3 b) { return a * b; }
static float vec_dot(float3 a, float3 b) { return dot(a, b); }
static float3 vec_cross(float3 a, float3 b) { return cross(a, b); }
static float3 vec_mix(float3 a, float3 b, float u) { return a + (b - a) * u; }
template <typename A> static float3 vec_load(A a, uint at) { return as_type<float3>(uint3(a[at], a[at + 1], a[at + 2])); }
template <typename A> static uint3 vec_words(A a, uint at) { return uint3(a[at], a[at + 1], a[at + 2]); }
template <typename A> static void vec_store(A a, uint at, float3 v) {
    a[at] = word_of(v.x);
    a[at + 1] = word_of(v.y);
    a[at + 2] = word_of(v.z);
}

// ---- Buffers ----

// @kernel fill: to=buffer at=whole value=whole
static void solve_fill(device uint *to, uint at, uint value, uint index_) {
    to[at + index_] = value;
}

// @kernel fillReal: to=buffer at=whole value=real
static void solve_fillReal(device uint *to, uint at, float value, uint index_) { to[at + index_] = word_of(value); }

// @kernel copy: from=buffer to=buffer fromAt=whole toAt=whole
static void solve_copy(device uint *from, device uint *to, uint fromAt, uint toAt, uint index_) {
    to[toAt + index_] = from[fromAt + index_];
}

// ---- Sums ----

// One number for each 256 words. The caller repeats this until one is left, which
// goes to the register `place`. The order of the additions depends on nothing but how
// many words there are, so the same words always give the same sum.
constant uint FOLD = 256;

static void solve_folded(device uint *sums, device uint *held_, uint word, uint toAt, uint many, uint place, uint index_) {
    if (many <= FOLD) held_[place] = word;
    else sums[toAt + index_] = word;
}

// @kernel foldSum: words=buffer sums=buffer at=whole toAt=whole many=whole place=whole
static void solve_foldSum(device uint *words, device uint *sums, device uint *held_, uint at, uint toAt, uint many, uint place, uint index_) {
    float sum = 0.f, rest = 0.f;
    for (uint i = index_ * FOLD, end = min(many, i + FOLD); i < end; i++) {
        // Kahan's sum, since a float has only seven digits.
        float x = real_of(words[at + i]) - rest, next = sum + x;
        rest = (next - sum) - x;
        sum = next;
    }
    solve_folded(sums, held_, word_of(sum), toAt, many, place, index_);
}

// @kernel foldMax: words=buffer sums=buffer at=whole toAt=whole many=whole place=whole
static void solve_foldMax(device uint *words, device uint *sums, device uint *held_, uint at, uint toAt, uint many, uint place, uint index_) {
    // What is not a number must not get lost.
    float most = real_of(words[at + index_ * FOLD]);
    for (uint i = index_ * FOLD + 1, end = min(many, index_ * FOLD + FOLD); i < end && most == most; i++) {
        float x = real_of(words[at + i]);
        if (!(x <= most)) most = x;
    }
    solve_folded(sums, held_, word_of(most), toAt, many, place, index_);
}

// Whole numbers, and 'any' as well.
// @kernel foldCount: words=buffer sums=buffer at=whole toAt=whole many=whole place=whole
static void solve_foldCount(device uint *words, device uint *sums, device uint *held_, uint at, uint toAt, uint many, uint place, uint index_) {
    uint sum = 0;
    for (uint i = index_ * FOLD, end = min(many, i + FOLD); i < end; i++) sum += words[at + i];
    solve_folded(sums, held_, sum, toAt, many, place, index_);
}

// Set a register.
// @kernel hold: place=whole value=whole
static void solve_hold(device uint *held_, uint place, uint value) { held_[place] = value; }

// @kernel holdReal: place=whole value=real
static void solve_holdReal(device uint *held_, uint place, float value) { held_[place] = word_of(value); }

// A register goes to a word of a buffer.
// @kernel release: to=buffer at=whole place=whole
static void solve_release(device uint *to, device uint *held_, uint at, uint place) { to[at] = held_[place]; }

// ---- Prefix sums ----

// The words from `at` become the sums of those before each of them, and the word behind
// the last one the whole sum. Three rounds of 256 reach 16 million words.

// @kernel scanUp: words=buffer sums=buffer at=whole toAt=whole many=whole
static void solve_scanUp(device uint *words, device uint *sums, uint at, uint toAt, uint many, uint index_) {
    uint sum = 0;
    for (uint i = index_ * FOLD, end = min(many, i + FOLD); i < end; i++) sum += words[at + i];
    sums[toAt + index_] = sum;
}

// The top: one thread for all.
// @kernel scanTop: words=buffer at=whole many=whole
static void solve_scanTop(device uint *words, uint at, uint many) {
    uint sum = 0;
    for (uint i = 0; i < many; i++) {
        uint own = words[at + i];
        words[at + i] = sum;
        sum += own;
    }
    words[at + many] = sum;
}

// @kernel scanDown: words=buffer sums=buffer at=whole toAt=whole many=whole
static void solve_scanDown(device uint *words, device uint *sums, uint at, uint toAt, uint many, uint index_) {
    uint sum = sums[toAt + index_], end = min(many, index_ * FOLD + FOLD);
    for (uint i = index_ * FOLD; i < end; i++) {
        uint own = words[at + i];
        words[at + i] = sum;
        sum += own;
    }
    if (end == many) words[at + many] = sum;
}

// ---- Conjugate gradients ----

// The registers of a run. DONE is 0 while it goes on, 1 when it is finished and 2 when
// it broke down. The caller skips all kernels once DONE is set.
constant uint DONE = 0, RHO = 1, PRODUCT = 2, ALPHA = 3, BETA = 4, WORST = 5, NEXT = 6, GOAL = 7, ROUNDS = 8;

static bool solve_good(float x) { return x > 0.f && x < INFINITY; }

// Before the first round: WORST holds the largest residual and NEXT its product with
// the preconditioned one.
// @kernel cgFirst:
static void solve_cgFirst(device uint *held_) {
    held_[RHO] = held_[NEXT];
    if (!solve_good(real_of(held_[NEXT]))) held_[DONE] = 1;
}

// @kernel cgLength:
static void solve_cgLength(device uint *held_) {
    held_[ROUNDS] += 1;
    float product = real_of(held_[PRODUCT]);
    if (!solve_good(product)) held_[DONE] = real_of(held_[RHO]) == 0.f ? 1 : 2;
    else held_[ALPHA] = word_of(real_of(held_[RHO]) / product);
}

// x += alpha p and r -= alpha q, with |r| to sum up.
// @kernel cgStep: a=buffer sums_=buffer x=whole r=whole p=whole q=whole
static void solve_cgStep(device uint *a, device uint *sums_, device uint *held_, uint x, uint r, uint p, uint q, uint index_) {
    float alpha = real_of(held_[ALPHA]);
    a[x + index_] = word_of(real_of(a[x + index_]) + alpha * real_of(a[p + index_]));
    float left = real_of(a[r + index_]) - alpha * real_of(a[q + index_]);
    a[r + index_] = word_of(left);
    sums_[index_] = word_of(abs(left));
}

// @kernel cgCheck:
static void solve_cgCheck(device uint *held_) {
    float worst = real_of(held_[WORST]);
    if (!(worst < INFINITY)) held_[DONE] = 2;
    else if (worst <= real_of(held_[GOAL])) held_[DONE] = 1;
}

// @kernel cgProduct: a=buffer sums_=buffer x=whole y=whole
static void solve_cgProduct(device uint *a, device uint *sums_, uint x, uint y, uint index_) {
    sums_[index_] = word_of(real_of(a[x + index_]) * real_of(a[y + index_]));
}

// @kernel cgBeta:
static void solve_cgBeta(device uint *held_) {
    float next = real_of(held_[NEXT]);
    if (!solve_good(next)) held_[DONE] = next == 0.f ? 1 : 2;
    held_[BETA] = word_of(next / real_of(held_[RHO]));
    held_[RHO] = held_[NEXT];
}

// @kernel cgTurn: a=buffer p=whole z=whole
static void solve_cgTurn(device uint *a, device uint *held_, uint p, uint z, uint index_) {
    a[p + index_] = word_of(real_of(a[z + index_]) + real_of(held_[BETA]) * real_of(a[p + index_]));
}

// ---- Multigrid ----

// A system on a box of cells: blocks of `size` words, one after the other from `at`, with
// the diagonal, the links to the next cells along x, y and z, a right side and an answer.
// Every block has a spare layer of cells on both sides. Cells with no diagonal are not
// part of it. The coarse systems are sums over 2 x 2 x 2 cells (Galerkin), and the V-cycle
// is symmetric, so conjugate gradients may use it.

struct Box { uint nx, ny, nz; };

static float mg_beside(const device uint *a, uint at, uint size, uint c, uint x, Box b) {
    uint nxy = b.nx * b.ny, lx = at + size, ly = lx + size, lz = ly + size;
    return real_of(a[lx + c - 1]) * real_of(a[x + c - 1]) + real_of(a[lx + c]) * real_of(a[x + c + 1])
         + real_of(a[ly + c - b.nx]) * real_of(a[x + c - b.nx]) + real_of(a[ly + c]) * real_of(a[x + c + b.nx])
         + real_of(a[lz + c - nxy]) * real_of(a[x + c - nxy]) + real_of(a[lz + c]) * real_of(a[x + c + nxy]);
}

// q = A p, with p q to sum up. `p` and `q` count blocks.
// @kernel mgProduct: a=buffer sums_=buffer at=whole size=whole nx=whole ny=whole nz=whole p=whole q=whole
static void solve_mgProduct(device uint *a, device uint *sums_, uint at, uint size, uint nx, uint ny, uint nz, uint p, uint q, uint index_) {
    float d = real_of(a[at + index_]), v = 0.f, own = 0.f;
    if (d > 0.f) {
        own = real_of(a[at + p * size + index_]);
        v = d * own + mg_beside(a, at, size, index_, at + p * size, Box{nx, ny, nz});
    }
    a[at + q * size + index_] = word_of(v);
    sums_[index_] = word_of(own * v);
}

// The first half of a sweep, from an answer of zero.
// @kernel mgStart: a=buffer at=whole size=whole nx=whole ny=whole r=whole x=whole
static void solve_mgStart(device uint *a, uint at, uint size, uint nx, uint ny, uint r, uint x, uint index_) {
    uint i = index_ % nx, j = index_ / nx % ny, k = index_ / nx / ny;
    float d = real_of(a[at + index_]);
    a[at + x * size + index_] = (i + j + k) % 2 == 0 && d > 0.f ? word_of(real_of(a[at + r * size + index_]) / d) : 0;
}

// Half a sweep over the cells of one color. One thread for two cells along x.
// @kernel mgSweep: a=buffer at=whole size=whole nx=whole ny=whole nz=whole r=whole x=whole color=whole
static void solve_mgSweep(device uint *a, uint at, uint size, uint nx, uint ny, uint nz, uint r, uint x, uint color, uint index_) {
    uint half_ = (nx + 1) / 2, j = index_ / half_ % ny, k = index_ / half_ / ny, i = 2 * (index_ % half_) + ((j + k + color) & 1);
    if (i >= nx) return;
    uint c = (k * ny + j) * nx + i;
    float d = real_of(a[at + c]);
    if (d > 0.f) a[at + x * size + c] = word_of((real_of(a[at + r * size + c]) - mg_beside(a, at, size, c, at + x * size, Box{nx, ny, nz})) / d);
}

// The first of the eight cells below a coarse one.
static uint3 mg_below(uint index_, uint cx, uint cy) { return 2 * uint3(index_ % cx, index_ / cx % cy, index_ / cx / cy); }

// The coarse system, one thread for each of its cells.
// @kernel mgCoarsen: a=buffer at=whole size=whole nx=whole ny=whole nz=whole coarse=whole coarseSize=whole
static void solve_mgCoarsen(device uint *a, uint at, uint size, uint nx, uint ny, uint nz, uint coarse, uint coarseSize, uint index_) {
    uint3 low = mg_below(index_, (nx + 1) / 2, (ny + 1) / 2);
    float all = 0.f, inner = 0.f;
    float3 links = 0.f;
    for (uint n = 0; n < 8; n++) {
        uint3 side = uint3(n & 1, n >> 1 & 1, n >> 2), p = low + side;
        if (p.x >= nx || p.y >= ny || p.z >= nz) continue;
        uint c = (p.z * ny + p.y) * nx + p.x;
        float d = real_of(a[at + c]);
        if (!(d > 0.f)) continue;
        all += d;
        for (uint axis = 0; axis < 3; axis++) {
            float link = real_of(a[at + (axis + 1) * size + c]);
            if (side[axis]) links[axis] += link;
            else inner += link;
        }
    }
    float left = all + 2.f * inner;
    // A closed pocket within one coarse cell has no answer of its own.
    a[coarse + index_] = left > 1e-5f * all ? word_of(left) : 0;
    for (uint axis = 0; axis < 3; axis++) a[coarse + (axis + 1) * coarseSize + index_] = word_of(links[axis]);
}

// What is left of the right side goes to the coarse one.
// @kernel mgDown: a=buffer at=whole size=whole nx=whole ny=whole nz=whole r=whole x=whole coarse=whole coarseSize=whole
static void solve_mgDown(device uint *a, uint at, uint size, uint nx, uint ny, uint nz, uint r, uint x, uint coarse, uint coarseSize, uint index_) {
    uint3 low = mg_below(index_, (nx + 1) / 2, (ny + 1) / 2);
    float sum = 0.f;
    for (uint n = 0; n < 8; n++) {
        uint3 p = low + uint3(n & 1, n >> 1 & 1, n >> 2);
        if (p.x >= nx || p.y >= ny || p.z >= nz) continue;
        uint c = (p.z * ny + p.y) * nx + p.x;
        float d = real_of(a[at + c]);
        if (d > 0.f) sum += real_of(a[at + r * size + c]) - d * real_of(a[at + x * size + c]) - mg_beside(a, at, size, c, at + x * size, Box{nx, ny, nz});
    }
    a[coarse + 4 * coarseSize + index_] = word_of(sum);
}

// The coarse answer goes back. `more` makes up for coarse links that are too stiff when
// cells are only summed up (Braess 1995).
// @kernel mgUp: a=buffer at=whole size=whole nx=whole ny=whole x=whole coarse=whole coarseSize=whole more=real
static void solve_mgUp(device uint *a, uint at, uint size, uint nx, uint ny, uint x, uint coarse, uint coarseSize, float more, uint index_) {
    if (!(real_of(a[at + index_]) > 0.f)) return;
    uint3 p = uint3(index_ % nx, index_ / nx % ny, index_ / nx / ny) / 2;
    uint c = (p.z * ((ny + 1) / 2) + p.y) * ((nx + 1) / 2) + p.x, own = at + x * size + index_;
    a[own] = word_of(real_of(a[own]) + more * real_of(a[coarse + 5 * coarseSize + c]));
}

// The coarsest system, solved in one thread with sweeps forth and back.
// @kernel mgBottom: a=buffer at=whole size=whole nx=whole ny=whole nz=whole sweeps=whole
static void solve_mgBottom(device uint *a, uint at, uint size, uint nx, uint ny, uint nz, uint sweeps) {
    uint n = nx * ny * nz, r = at + 4 * size, x = at + 5 * size;
    for (uint c = 0; c < n; c++) a[x + c] = 0;
    for (uint s = 0; s < 2 * sweeps; s++)
        for (uint i = 0; i < n; i++) {
            uint c = s < sweeps ? i : n - 1 - i;
            float d = real_of(a[at + c]);
            if (d > 0.f) a[x + c] = word_of((real_of(a[r + c]) - mg_beside(a, at, size, c, x, Box{nx, ny, nz})) / d);
        }
}

// The film look: what works in another way on the GPU than in the packages grade,
// gradefilm, gradebloom and so on. The formulas of a pixel come from there.

static bool color_finite(float x) { return (word_of(x) & 0x7F800000u) != 0x7F800000u; }

struct color_Rgb {
    float r;
    float g;
    float b;
};

static float grade_finite(float x) {
    if (x > 0.0f && x < 1e+30f) {
        return x;
    }
    return 0.0f;
}

template <typename C_, typename SOURCE_>
static void grade_k_appleSource(C_ c, SOURCE_ source, uint index_) {
    uint at_ = index_;
    uint i = at_;
    source[i] = word_of(num_clamp01(grade_finite(real_of(c[i + 8u]))));
}

static float color_knee() {
    return 0.00313066844250063f;
}

static float color_decode(float coded) {
    if (!color_finite(coded)) {
        return 0.0f;
    }
    float x = num_abs(coded);
    if (x <= 12.92f * color_knee()) {
        return coded / 12.92f;
    }
    float y = num_pow((x + 0.055f) / 1.055f, 2.4f);
    if (coded < 0.0f) {
        return 0.0f - y;
    }
    return y;
}

static uint grade_least(uint a, uint b) {
    if (a < b) {
        return a;
    }
    return b;
}

static float grade_excess(float m, float threshold, float knee) {
    float soft = num_clamp(m - threshold + knee, 0.0f, 2.0f * knee);
    return num_max(soft * soft / (4.0f * knee + 1e-05f), m - threshold);
}

template <typename LIGHT_, typename SOURCE_>
static void grade_k_appleLight(LIGHT_ light, SOURCE_ source, uint j, uint w, uint h, uint index_) {
    float threshold = color_decode(0.62f);
    float knee = threshold * 0.5f;
    uint qw = (w + 3u) / 4u;
    uint at_ = index_;
    uint i = at_;
    uint cell = (j * qw + i) * 3u;
    float cr = 0.0f;
    float cg = 0.0f;
    float cb = 0.0f;
    for (uint y = j * 4u, y_end = grade_least(j * 4u + 4u, h); y < y_end; y++) {
        for (uint x = i * 4u, x_end = grade_least(i * 4u + 4u, w); x < x_end; x++) {
            uint at = (y * w + x) * 3u;
            float r = real_of(source[at]);
            float g = real_of(source[at + 1u]);
            float b = real_of(source[at + 2u]);
            float m = num_max(r, num_max(g, b));
            float k = grade_excess(m, threshold, knee) / num_max(1e-05f, m) * 0.0625f;
            cr = cr + r * k;
            cg = cg + g * k;
            cb = cb + b * k;
        }
    }
    light[cell] = word_of(cr);
    light[cell + 1u] = word_of(cg);
    light[cell + 2u] = word_of(cb);
}

template <typename PLANE_>
static float grade_tap(PLANE_ plane, uint base, uint w, uint h, float x, float y, uint ch) {
    float px = num_clamp(x, 0.0f, float(w - 1u));
    float py = num_clamp(y, 0.0f, float(h - 1u));
    uint i = uint(px);
    uint j = uint(py);
    float fx = px - float(i);
    float fy = py - float(j);
    uint right = i;
    if (i + 1u < w) {
        right = i + 1u;
    }
    uint below = j;
    if (j + 1u < h) {
        below = j + 1u;
    }
    float a = real_of(plane[base + (j * w + i) * 3u + ch]);
    float b = real_of(plane[base + (j * w + right) * 3u + ch]);
    float c = real_of(plane[base + (below * w + i) * 3u + ch]);
    float d = real_of(plane[base + (below * w + right) * 3u + ch]);
    return num_mix(num_mix(a, b, fx), num_mix(c, d, fx), fy);
}

static float color_encode(float linear) {
    if (!color_finite(linear)) {
        return 0.0f;
    }
    float x = num_abs(linear);
    if (x <= color_knee()) {
        return 12.92f * linear;
    }
    float y = 1.055f * num_pow(x, 1.0f / 2.4f) - 0.055f;
    if (linear < 0.0f) {
        return 0.0f - y;
    }
    return y;
}

static uint grade_hash32(uint n) {
    uint x = n & 0xFFFFFFFFu;
    x = ((x ^ (x >> 16u)) * 0x7FEB352Du) & 0xFFFFFFFFu;
    x = ((x ^ (x >> 15u)) * 0x846CA68Bu) & 0xFFFFFFFFu;
    return x ^ (x >> 16u);
}

static float grade_noise(uint x, uint y, uint seed) {
    return float(grade_hash32(x + grade_hash32(y + seed)) >> 8u) / 16777216.0f;
}

template <typename C_, typename SOURCE_, typename LIGHT_>
static void grade_k_apple(C_ c, SOURCE_ source, LIGHT_ light, uint y, float edge, float pr, float pg, float pb, uint index_) {
    uint w = c[0u];
    uint h = c[1u];
    uint qw = (w + 3u) / 4u;
    uint qh = (h + 3u) / 4u;
    float aspect = float(w) / float(h);
    float shift = 0.4f * float(h) / 1080.0f;
    float v = (float(y) + 0.5f) / float(h) - 0.5f;
    uint at_ = index_;
    uint x = at_;
    uint at = (y * w + x) * 3u;
    float u = ((float(x) + 0.5f) / float(w) - 0.5f) * aspect;
    float d2 = u * u + v * v;
    float r2 = d2 * 4.0f / (1.0f + aspect * aspect);
    float offset = shift * r2 / num_max(1e-06f, sqrt(d2));
    float r = grade_tap(source, 0u, w, h, float(x) - u * offset, float(y) - v * offset, 0u);
    float g = real_of(source[at + 1u]);
    float b = grade_tap(source, 0u, w, h, float(x) + u * offset, float(y) + v * offset, 2u);
    float dv = v + 0.12f;
    float pool = num_exp((0.0f - u * u - dv * dv) / (0.85f * 0.85f));
    r = r + pr * pool * (1.0f - r);
    g = g + pg * pool * (1.0f - g);
    b = b + pb * pool * (1.0f - b);
    float a = (float(x) + 0.5f) * 0.25f - 0.5f;
    float d = (float(y) + 0.5f) * 0.25f - 0.5f;
    float gain = 1.0f / (1.0f + edge * r2);
    gain = gain * gain;
    r = color_encode((r + grade_tap(light, 0u, qw, qh, a, d, 0u)) * gain);
    g = color_encode((g + grade_tap(light, 0u, qw, qh, a, d, 1u)) * gain);
    b = color_encode((b + grade_tap(light, 0u, qw, qh, a, d, 2u)) * gain);
    float fine = grade_noise(x, y, 0u) + grade_noise(x, y, 0x9E3779B9u) - 1.0f;
    float clump = grade_noise(x, y, 0x85EBCA6Bu) + grade_noise(x + 1u, y, 0x85EBCA6Bu) + grade_noise(x, y + 1u, 0x85EBCA6Bu) + grade_noise(x + 1u, y + 1u, 0x85EBCA6Bu);
    float l = r * 0.2126f + g * 0.7152f + b * 0.0722f;
    float s = num_clamp01(l * 5.0f);
    s = s * s * (3.0f - 2.0f * s);
    float grain = (fine * 0.75f + (clump * 0.5f - 1.0f) * 1.05f) * 0.012f * (1.0f - l * l) * (0.4f + 0.6f * s);
    c[at + 8u] = word_of(color_decode(num_clamp01(r + grain)));
    c[at + 9u] = word_of(color_decode(num_clamp01(g + grain)));
    c[at + 10u] = word_of(color_decode(num_clamp01(b + grain)));
}

template <typename C_>
static float grade_block(C_ c, uint p, uint q, uint r, uint s, uint ch) {
    return (real_of(c[p * 3u + ch]) + real_of(c[q * 3u + ch]) + real_of(c[r * 3u + ch]) + real_of(c[s * 3u + ch])) * 0.25f;
}

template <typename LIGHT_, typename C_>
static void grade_k_cinemaLight(LIGHT_ light, C_ c, uint j, float threshold, float knee, uint index_) {
    uint w = c[0u];
    uint h = c[1u];
    uint qw = (w + 3u) / 4u;
    uint at_ = index_;
    uint i = at_;
    float r = 0.0f;
    float g = 0.0f;
    float b = 0.0f;
    for (uint t = 0u; t < 4u; t++) {
        uint x0 = grade_least(i * 4u + (t & 1u) * 2u, w - 1u);
        uint x1 = grade_least(i * 4u + (t & 1u) * 2u + 1u, w - 1u);
        uint y0 = grade_least(j * 4u + (t & 2u), h - 1u) * w;
        uint y1 = grade_least(j * 4u + (t & 2u) + 1u, h - 1u) * w;
        float m0 = grade_finite(grade_block(c, y0 + x0, y0 + x1, y1 + x0, y1 + x1, 8u));
        float m1 = grade_finite(grade_block(c, y0 + x0, y0 + x1, y1 + x0, y1 + x1, 9u));
        float m2 = grade_finite(grade_block(c, y0 + x0, y0 + x1, y1 + x0, y1 + x1, 10u));
        float m = num_max(m0, num_max(m1, m2));
        float k = grade_excess(m, threshold, knee) / num_max(1e-05f, m) * 0.25f;
        r = r + m0 * k;
        g = g + m1 * k;
        b = b + m2 * k;
    }
    uint at = (j * qw + i) * 3u;
    light[at] = word_of(r);
    light[at + 1u] = word_of(g);
    light[at + 2u] = word_of(b);
}

static float grade_curve(float x) {
    float p = 15.5f * x - 40.14f;
    p = p * x + 31.96f;
    p = p * x - 6.868f;
    p = p * x + 0.4298f;
    p = p * x + 0.1191f;
    return p * x - 0.00232f;
}

static float grade_encodeLog(float x, float contrast) {
    float v = num_clamp01((num_log2(num_max(x, 1e-07f)) + 12.47393f) / 16.5f);
    return num_clamp01((v - 0.6060606060606061f) * contrast + 0.6060606060606061f);
}

static color_Rgb grade_agx(float r, float g, float b, float contrast) {
    float x = grade_curve(grade_encodeLog(r * 0.84247906f + g * 0.0784336f + b * 0.07922375f, contrast));
    float y = grade_curve(grade_encodeLog(r * 0.04232824f + g * 0.87846864f + b * 0.07916613f, contrast));
    float z = grade_curve(grade_encodeLog(r * 0.04237565f + g * 0.0784336f + b * 0.87914297f, contrast));
    float red = num_clamp01(x * 1.196879f - y * 0.09802088f - z * 0.09902974f);
    float green = num_clamp01(y * 1.151903f - x * 0.05289685f - z * 0.09896118f);
    float blue = num_clamp01(z * 1.151074f - x * 0.05297164f - y * 0.09804345f);
    return color_Rgb{num_pow(red, 2.2f), num_pow(green, 2.2f), num_pow(blue, 2.2f)};
}

template <typename C_, typename LIGHT_>
static void grade_k_cinema(C_ c, LIGHT_ light, uint y, float contrast, float bloom, float edge, uint index_) {
    uint w = c[0u];
    uint h = c[1u];
    uint qw = (w + 3u) / 4u;
    uint qh = (h + 3u) / 4u;
    float aspect = float(w) / float(h);
    float v = (float(y) + 0.5f) / float(h) - 0.5f;
    uint at_ = index_;
    uint x = at_;
    uint at = 8u + (y * w + x) * 3u;
    float r = grade_finite(real_of(c[at]));
    float g = grade_finite(real_of(c[at + 1u]));
    float b = grade_finite(real_of(c[at + 2u]));
    if (bloom > 0.0f) {
        float a = (float(x) + 0.5f) * 0.25f - 0.5f;
        float d = (float(y) + 0.5f) * 0.25f - 0.5f;
        r = r + grade_tap(light, 0u, qw, qh, a, d, 0u);
        g = g + grade_tap(light, 0u, qw, qh, a, d, 1u);
        b = b + grade_tap(light, 0u, qw, qh, a, d, 2u);
    }
    float u = ((float(x) + 0.5f) / float(w) - 0.5f) * aspect;
    float gain = 1.0f / (1.0f + edge * (u * u + v * v) * 4.0f / (1.0f + aspect * aspect));
    gain = gain * gain;
    color_Rgb out = grade_agx(r * gain, g * gain, b * gain, contrast);
    c[at] = word_of(out.r);
    c[at + 1u] = word_of(out.g);
    c[at + 2u] = word_of(out.b);
}

template <typename LIGHT_, typename TAIL_>
static void grade_k_scatter(LIGHT_ light, TAIL_ tail, float bloom, float halation, uint index_) {
    uint at_ = index_;
    uint i = at_;
    float r = real_of(tail[i * 3u]);
    float g = real_of(tail[i * 3u + 1u]);
    float b = real_of(tail[i * 3u + 2u]);
    float stain = (r * 0.55f + g * 0.35f + b * 0.1f) * halation;
    light[i * 3u] = word_of((real_of(light[i * 3u]) * 0.55f + r * 0.45f) * bloom + stain);
    light[i * 3u + 1u] = word_of((real_of(light[i * 3u + 1u]) * 0.55f + g * 0.45f) * bloom + stain * 0.26f);
    light[i * 3u + 2u] = word_of((real_of(light[i * 3u + 2u]) * 0.55f + b * 0.45f) * bloom + stain * 0.08f);
}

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

// kernel appleSource: c=buffer source=buffer
kernel void appleSource(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    grade_k_appleSource(buffer0, buffer1, index_);
}

// kernel appleLight: light=buffer source=buffer w=whole h=whole first=whole per=whole size=whole base=whole
kernel void appleLight(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    grade_k_appleLight(buffer0, buffer1, (words_[2] + index_ / words_[3]), words_[0], words_[1], index_ % words_[3]);
}

// kernel apple: c=buffer source=buffer light=buffer edge=real pr=real pg=real pb=real first=whole per=whole size=whole base=whole
kernel void apple(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    grade_k_apple(buffer0, buffer1, buffer2, (words_[4] + index_ / words_[5]), real_of(words_[0]), real_of(words_[1]), real_of(words_[2]), real_of(words_[3]), index_ % words_[5]);
}

// kernel cinemaLight: light=buffer c=buffer threshold=real knee=real first=whole per=whole size=whole base=whole
kernel void cinemaLight(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    grade_k_cinemaLight(buffer0, buffer1, (words_[2] + index_ / words_[3]), real_of(words_[0]), real_of(words_[1]), index_ % words_[3]);
}

// kernel cinema: c=buffer light=buffer contrast=real bloom=real edge=real first=whole per=whole size=whole base=whole
kernel void cinema(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    grade_k_cinema(buffer0, buffer1, (words_[3] + index_ / words_[4]), real_of(words_[0]), real_of(words_[1]), real_of(words_[2]), index_ % words_[4]);
}

// kernel scatter: light=buffer tail=buffer bloom=real halation=real
kernel void scatter(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    grade_k_scatter(buffer0, buffer1, real_of(words_[0]), real_of(words_[1]), index_);
}

// kernel fill: to=buffer at=whole value=whole
kernel void fill(device uint *buffer0 [[buffer(0)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    solve_fill(buffer0, words_[0], words_[1], index_);
}

// kernel fillReal: to=buffer at=whole value=real
kernel void fillReal(device uint *buffer0 [[buffer(0)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    solve_fillReal(buffer0, words_[0], real_of(words_[1]), index_);
}

// kernel copy: from=buffer to=buffer fromAt=whole toAt=whole
kernel void copy(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    solve_copy(buffer0, buffer1, words_[0], words_[1], index_);
}

// kernel foldSum: words=buffer sums=buffer at=whole toAt=whole many=whole place=whole
kernel void foldSum(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    solve_foldSum(buffer0, buffer1, held_, words_[0], words_[1], words_[2], words_[3], index_);
}

// kernel foldMax: words=buffer sums=buffer at=whole toAt=whole many=whole place=whole
kernel void foldMax(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    solve_foldMax(buffer0, buffer1, held_, words_[0], words_[1], words_[2], words_[3], index_);
}

// kernel foldCount: words=buffer sums=buffer at=whole toAt=whole many=whole place=whole
kernel void foldCount(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    solve_foldCount(buffer0, buffer1, held_, words_[0], words_[1], words_[2], words_[3], index_);
}

// kernel hold: place=whole value=whole
kernel void hold(constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    solve_hold(held_, words_[0], words_[1]);
}

// kernel holdReal: place=whole value=real
kernel void holdReal(constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    solve_holdReal(held_, words_[0], real_of(words_[1]));
}

// kernel release: to=buffer at=whole place=whole
kernel void release(device uint *buffer0 [[buffer(0)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    solve_release(buffer0, held_, words_[0], words_[1]);
}

// kernel scanUp: words=buffer sums=buffer at=whole toAt=whole many=whole
kernel void scanUp(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    solve_scanUp(buffer0, buffer1, words_[0], words_[1], words_[2], index_);
}

// kernel scanTop: words=buffer at=whole many=whole
kernel void scanTop(device uint *buffer0 [[buffer(0)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    solve_scanTop(buffer0, words_[0], words_[1]);
}

// kernel scanDown: words=buffer sums=buffer at=whole toAt=whole many=whole
kernel void scanDown(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    solve_scanDown(buffer0, buffer1, words_[0], words_[1], words_[2], index_);
}

// kernel cgFirst: 
kernel void cgFirst(constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    solve_cgFirst(held_);
}

// kernel cgLength: 
kernel void cgLength(constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    solve_cgLength(held_);
}

// kernel cgStep: a=buffer sums_=buffer x=whole r=whole p=whole q=whole
kernel void cgStep(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    solve_cgStep(buffer0, buffer1, held_, words_[0], words_[1], words_[2], words_[3], index_);
}

// kernel cgCheck: 
kernel void cgCheck(constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    solve_cgCheck(held_);
}

// kernel cgProduct: a=buffer sums_=buffer x=whole y=whole
kernel void cgProduct(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    solve_cgProduct(buffer0, buffer1, words_[0], words_[1], index_);
}

// kernel cgBeta: 
kernel void cgBeta(constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    solve_cgBeta(held_);
}

// kernel cgTurn: a=buffer p=whole z=whole
kernel void cgTurn(device uint *buffer0 [[buffer(0)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    solve_cgTurn(buffer0, held_, words_[0], words_[1], index_);
}

// kernel mgProduct: a=buffer sums_=buffer at=whole size=whole nx=whole ny=whole nz=whole p=whole q=whole
kernel void mgProduct(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    solve_mgProduct(buffer0, buffer1, words_[0], words_[1], words_[2], words_[3], words_[4], words_[5], words_[6], index_);
}

// kernel mgStart: a=buffer at=whole size=whole nx=whole ny=whole r=whole x=whole
kernel void mgStart(device uint *buffer0 [[buffer(0)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    solve_mgStart(buffer0, words_[0], words_[1], words_[2], words_[3], words_[4], words_[5], index_);
}

// kernel mgSweep: a=buffer at=whole size=whole nx=whole ny=whole nz=whole r=whole x=whole color=whole
kernel void mgSweep(device uint *buffer0 [[buffer(0)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    solve_mgSweep(buffer0, words_[0], words_[1], words_[2], words_[3], words_[4], words_[5], words_[6], words_[7], index_);
}

// kernel mgCoarsen: a=buffer at=whole size=whole nx=whole ny=whole nz=whole coarse=whole coarseSize=whole
kernel void mgCoarsen(device uint *buffer0 [[buffer(0)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    solve_mgCoarsen(buffer0, words_[0], words_[1], words_[2], words_[3], words_[4], words_[5], words_[6], index_);
}

// kernel mgDown: a=buffer at=whole size=whole nx=whole ny=whole nz=whole r=whole x=whole coarse=whole coarseSize=whole
kernel void mgDown(device uint *buffer0 [[buffer(0)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    solve_mgDown(buffer0, words_[0], words_[1], words_[2], words_[3], words_[4], words_[5], words_[6], words_[7], words_[8], index_);
}

// kernel mgUp: a=buffer at=whole size=whole nx=whole ny=whole x=whole coarse=whole coarseSize=whole more=real
kernel void mgUp(device uint *buffer0 [[buffer(0)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    solve_mgUp(buffer0, words_[0], words_[1], words_[2], words_[3], words_[4], words_[5], words_[6], real_of(words_[7]), index_);
}

// kernel mgBottom: a=buffer at=whole size=whole nx=whole ny=whole nz=whole sweeps=whole
kernel void mgBottom(device uint *buffer0 [[buffer(0)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    solve_mgBottom(buffer0, words_[0], words_[1], words_[2], words_[3], words_[4], words_[5]);
}

// kernel bell: to=buffer sigma=real total=real
kernel void bell(device uint *buffer0 [[buffer(0)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    solve_bell(buffer0, real_of(words_[0]), real_of(words_[1]), index_);
}

// kernel smooth: from=buffer to=buffer bell=buffer fromAt=whole toAt=whole w=whole h=whole reach=whole down=whole
kernel void smooth(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    solve_smooth(buffer0, buffer1, buffer2, words_[0], words_[1], words_[2], words_[3], words_[4], words_[5], index_);
}
