// Made by solve.py from solve_core.metal, solve_look_core.metal and the
// packages below. Do not edit: change those and run it again.
// from 4499dc139f031380bff4aab5b532355247fe964a: color fluid gpulook grade gradeaperture gradebloom gradefilm gradegrain gradelook gradeprint gradetone num solve vec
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

constant float gradeaperture_AX = 0.956305f;
constant float gradeaperture_AY = 0.292372f;
constant uint gradeaperture_BUNDLE = 8u;
constant float gradeaperture_BX = 0.224951f;
constant float gradeaperture_BY = 0.97437f;
constant uint gradeaperture_CENTER_X = 3u;
constant uint gradeaperture_CENTER_Y = 4u;
constant float gradeaperture_CX = -0.731354f;
constant float gradeaperture_CY = 0.681998f;
constant uint gradeaperture_FLUX = 5u;
constant uint gradeaperture_HALF_H = 1u;
constant uint gradeaperture_HALF_W = 0u;
constant uint gradeaperture_HEAD = 16u;
constant uint gradeaperture_LIT = 10u;
constant uint gradeaperture_POINT = 7u;
constant uint gradeaperture_RMS = 6u;
constant uint gradeaperture_SCALE = 2u;
constant uint gradeaperture_STELLAR = 9u;
constant uint gradebloom_PAD = 10u;
constant uint gradefilm_EDGE = 8u;
constant uint gradefilm_RINGS = 1024u;
constant uint gradegrain_FIRST_I = 11u;
constant uint gradegrain_FIRST_J = 12u;
constant uint gradegrain_FROM_U = 2u;
constant uint gradegrain_FROM_V = 5u;
constant uint gradegrain_LIST = 2u;
constant uint gradegrain_OCTAVE = 16u;
constant uint gradegrain_SEED = 13u;
constant uint gradegrain_STEP_UX = 0u;
constant uint gradegrain_STEP_UY = 1u;
constant uint gradegrain_STEP_VX = 3u;
constant uint gradegrain_STEP_VY = 4u;
constant uint gradegrain_STRENGTH = 6u;
constant uint gradelook_AMBIENT = 7u;
constant uint gradelook_AMBIENT_V = 12u;
constant uint gradelook_BLOOM = 2u;
constant uint gradelook_CA = 4u;
constant uint gradelook_CONTRAST = 20u;
constant uint gradelook_CORNER = 27u;
constant uint gradelook_DIFFUSION = 19u;
constant uint gradelook_GRAIN = 6u;
constant uint gradelook_HALATION = 3u;
constant uint gradelook_HAL_SPREAD = 33u;
constant uint gradelook_HAL_THRESHOLD = 22u;
constant uint gradelook_MTF = 26u;
constant uint gradelook_OCIO = 21u;
constant uint gradelook_PRINT_WARMTH = 32u;
constant uint gradelook_PYRAMID = 15u;
constant uint gradelook_RADIUS = 13u;
constant uint gradelook_STOCK = 16u;
constant uint gradelook_STRENGTH = 10u;
constant uint gradelook_SUB_SAT = 31u;
constant uint gradelook_THRESHOLD = 0u;
constant uint gradelook_TOE = 29u;
constant uint gradelook_TOE_WARMTH = 30u;
constant uint gradelook_TOOTH = 14u;
constant uint gradelook_VIGNETTE = 5u;
constant float gradetone_CURVE_HIGH = 0.7151982862790444f;
constant float gradetone_CURVE_LOW = -0.5656756066543746f;
constant float gradetone_CURVE_Y = 0.4894370895738783f;
constant float gradetone_OCIO_OFFSET = 12.473931188332411f;
constant float gradetone_PIVOT = 0.6060606060606061f;
constant float gradetone_SPAN = 16.5f;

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

struct color_Rgb {
    float r;
    float g;
    float b;
};

struct gradebloom_Knee {
    float threshold;
    float width;
};

struct gradelook_Bend {
    float k1;
    float over;
    float dx;
    float dy;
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

static float gradebloom_lowest(float bloom, bool own, float red) {
    float floor = bloom;
    if (own && red < floor) {
        floor = red;
    }
    if (floor < 0.0f) {
        return 0.0f;
    }
    return floor;
}

static float gradebloom_shoulder(float m, gradebloom_Knee k, float inverse) {
    float soft = m - k.threshold + k.width;
    if (soft <= 0.0f) {
        return 0.0f;
    }
    if (soft >= 2.0f * k.width) {
        return m - k.threshold;
    }
    return soft * soft * inverse;
}

template <typename SRC_, typename OUT_>
static void gradebloom_k_extract(SRC_ src, OUT_ out, uint from, uint w, uint h, uint y, float start, float width, bool own, float redStart, float redWidth, bool linear, uint index_) {
    uint hw = (w + 1u) / 2u;
    gradebloom_Knee bloom = gradebloom_Knee{start, width};
    gradebloom_Knee red = gradebloom_Knee{redStart, redWidth};
    float floor = gradebloom_lowest(start - width, own, redStart - redWidth);
    float k = 0.25f / width;
    float q = 0.25f / redWidth;
    uint at_ = index_;
    uint x = at_;
    float r = 0.0f;
    float g = 0.0f;
    float b = 0.0f;
    float a = 0.0f;
    for (uint t = 0u; t < 4u; t++) {
        uint i = x * 2u + (t & 1u);
        if (i >= w) {
            i = w - 1u;
        }
        uint j = y * 2u + t / 2u;
        if (j >= h) {
            j = h - 1u;
        }
        uint at = from + (j * w + i) * 3u;
        float cr = num_max(0.0f, real_of(src[at]));
        float cg = num_max(0.0f, real_of(src[at + 1u]));
        float cb = num_max(0.0f, real_of(src[at + 2u]));
        float m = cr;
        if (cg > m) {
            m = cg;
        }
        if (cb > m) {
            m = cb;
        }
        if (m > floor) {
            float lift = 0.25f / num_max(m, 1e-05f);
            if (!linear) {
                lift = lift * (1.0f + 2.0f * m * m);
            }
            float e = gradebloom_shoulder(m, bloom, k) * lift;
            r = r + cr * e;
            g = g + cg * e;
            b = b + cb * e;
            if (own) {
                a = a + (cr * 0.65f + cg * 0.27f + cb * 0.08f) * gradebloom_shoulder(m, red, q) * lift;
            }
        }
    }
    if (!own) {
        a = r * 0.65f + g * 0.27f + b * 0.08f;
    }
    uint at = (y * hw + x) * 4u;
    out[at] = word_of(r);
    out[at + 1u] = word_of(g);
    out[at + 2u] = word_of(b);
    out[at + 3u] = word_of(a);
}

template <typename SUM_, typename P_>
static void gradebloom_tap(SUM_ sum, P_ p, uint from, uint w, uint h, float x, float y, float k) {
    float px = num_clamp(x, 0.0f, float(w - 1u));
    float py = num_clamp(y, 0.0f, float(h - 1u));
    uint i = uint(px);
    uint j = uint(py);
    float fx = px - float(i);
    float fy = py - float(j);
    uint right = 0u;
    if (i + 1u < w) {
        right = 4u;
    }
    uint below = 0u;
    if (j + 1u < h) {
        below = w * 4u;
    }
    uint at = from + (j * w + i) * 4u;
    float a = (1.0f - fx) * (1.0f - fy) * k;
    float b = fx * (1.0f - fy) * k;
    float c = (1.0f - fx) * fy * k;
    float d = fx * fy * k;
    for (uint n = 0u; n < 4u; n++) {
        sum[n] = word_of(real_of(sum[n]) + real_of(p[at + n]) * a + real_of(p[at + right + n]) * b + real_of(p[at + below + n]) * c + real_of(p[at + below + right + n]) * d);
    }
}

template <typename SUM_, typename P_>
far_call static void gradebloom_corners(SUM_ sum, P_ p, uint from, uint w, uint h, float x, float y, float d, float k) {
    gradebloom_tap(sum, p, from, w, h, x - d, y - d, k);
    gradebloom_tap(sum, p, from, w, h, x + d, y - d, k);
    gradebloom_tap(sum, p, from, w, h, x - d, y + d, k);
    gradebloom_tap(sum, p, from, w, h, x + d, y + d, k);
}

template <typename P_, typename SUM_>
static void gradebloom_k_reduce(P_ p, SUM_ sum, uint from, uint w, uint h, uint to, uint dw, uint dh, uint index_) {
    bool even = (w == dw * 2u) && (h == dh * 2u);
    uint at_ = index_;
    uint i = at_ % (dw);
    at_ = at_ / (dw);
    uint j = at_;
    bool inner = (even && j > 0u) && j + 1u < dh;
    uint at = to + (j * dw + i) * 4u;
    if ((inner && i > 0u) && i + 1u < dw) {
        uint a = from + ((j * 2u - 1u) * w + i * 2u - 1u) * 4u;
        uint b = a + w * 4u;
        uint c = b + w * 4u;
        uint d = c + w * 4u;
        for (uint n = 0u; n < 4u; n++) {
            float ring = real_of(p[a + n]) + real_of(p[a + n + 4u]) + real_of(p[a + n + 8u]) + real_of(p[a + n + 12u]);
            ring = ring + real_of(p[d + n]) + real_of(p[d + n + 4u]) + real_of(p[d + n + 8u]) + real_of(p[d + n + 12u]);
            ring = ring + real_of(p[b + n]) + real_of(p[b + n + 12u]) + real_of(p[c + n]) + real_of(p[c + n + 12u]);
            float mid = real_of(p[b + n + 4u]) + real_of(p[b + n + 8u]) + real_of(p[c + n + 4u]) + real_of(p[c + n + 8u]);
            p[at + n] = word_of((ring + mid * 5.0f) * 0.03125f);
        }
    } else {
        float x = (float(i) + 0.5f) * float(w) / float(dw) - 0.5f;
        float y = (float(j) + 0.5f) * float(h) / float(dh) - 0.5f;
        for (uint n = 0u; n < 4u; n++) {
            sum[n] = 0u;
        }
        gradebloom_tap(sum, p, from, w, h, x, y, 0.5f);
        gradebloom_corners(sum, p, from, w, h, x, y, 1.0f, 0.125f);
        for (uint n = 0u; n < 4u; n++) {
            p[at + n] = sum[n];
        }
    }
}

template <typename P_, typename LINE_, typename OUT_>
static void gradebloom_wings(P_ p, uint from, uint w, uint h, float y, uint dw, float stretch, LINE_ line, OUT_ out) {
    float py = num_clamp(y, 0.0f, float(h - 1u));
    uint j = uint(py);
    float f = py - float(j);
    uint a = from + j * w * 4u;
    uint b = a;
    if (j + 1u < h) {
        b = a + w * 4u;
    }
    for (uint i = 0u, i_end = w + 2u * gradebloom_PAD; i < i_end; i++) {
        uint k = 0u;
        if (i > gradebloom_PAD) {
            k = i - gradebloom_PAD;
        }
        if (k >= w) {
            k = w - 1u;
        }
        for (uint n = 0u; n < 3u; n++) {
            line[i * 3u + n] = word_of(real_of(p[a + k * 4u + n]) * (1.0f - f) + real_of(p[b + k * 4u + n]) * f);
        }
    }
    float ratio = float(w) / float(dw);
    for (uint i = 0u, i_end = dw; i < i_end; i++) {
        float x = (float(i) + 0.5f) * ratio - 0.5f + 10.0f;
        float r = 0.0f;
        float g = 0.0f;
        float b2 = 0.0f;
        for (uint t = 1u; t < 5u; t++) {
            float d = float(t) * (0.65f + 0.25f * stretch);
            float k = float(5u - t) * 0.05f;
            float u = x + d;
            uint s = uint(u);
            float f2 = (u - float(s)) * k;
            float e = k - f2;
            r = r + real_of(line[s * 3u]) * e + real_of(line[s * 3u + 3u]) * f2;
            g = g + real_of(line[s * 3u + 1u]) * e + real_of(line[s * 3u + 4u]) * f2;
            b2 = b2 + real_of(line[s * 3u + 2u]) * e + real_of(line[s * 3u + 5u]) * f2;
            u = x - d;
            s = uint(u);
            f2 = (u - float(s)) * k;
            e = k - f2;
            r = r + real_of(line[s * 3u]) * e + real_of(line[s * 3u + 3u]) * f2;
            g = g + real_of(line[s * 3u + 1u]) * e + real_of(line[s * 3u + 4u]) * f2;
            b2 = b2 + real_of(line[s * 3u + 2u]) * e + real_of(line[s * 3u + 5u]) * f2;
        }
        out[i * 4u] = word_of(r);
        out[i * 4u + 1u] = word_of(g);
        out[i * 4u + 2u] = word_of(b2);
    }
}

template <typename P_, typename SUM_, typename WING_>
static void gradebloom_k_expand(P_ p, SUM_ sum, WING_ wing, uint from, uint w, uint h, uint to, uint dw, uint dh, float light, float red, float stretch, uint index_) {
    
    float share = 0.0f;
    if (stretch > 0.0f) {
        share = stretch / (stretch + 2.0f);
    }
    bool even = (((dw == w * 2u) && (dh == h * 2u)) && w >= 5u) && h >= 5u;
    uint at_ = index_;
    uint i = at_ % (dw);
    at_ = at_ / (dw);
    uint j = at_;
    float y = (float(j) + 0.5f) * float(h) / float(dh) - 0.5f;
    if (share > 0.0f) {
        
    }
    bool inner = (even && j >= 4u) && j + 4u < dh;
    uint row = to + j * dw * 4u;
    uint at = row + i * 4u;
    if ((inner && i >= 4u) && i + 4u < dw) {
        uint s = 4u;
        if ((i & 1u) == 1u) {
            s = 0u - 4u;
        }
        uint down = w * 4u;
        if ((j & 1u) == 1u) {
            down = 0u - w * 4u;
        }
        uint c = from + (j / 2u * w + i / 2u) * 4u;
        uint b = c - down;
        uint a = b - down;
        uint d = c + down;
        for (uint n = 0u; n < 4u; n++) {
            float v = real_of(p[a + n - s]) + real_of(p[b + n - 2u * s]) + 3.0f * (real_of(p[a + n]) + real_of(p[c + n - 2u * s]));
            v = v + 24.0f * real_of(p[b + n - s]) + 34.0f * (real_of(p[b + n]) + real_of(p[c + n - s])) + 38.0f * real_of(p[c + n]);
            v = v + 9.0f * (real_of(p[b + n + s]) + real_of(p[d + n - s])) + 17.0f * (real_of(p[c + n + s]) + real_of(p[d + n])) + 2.0f * real_of(p[d + n + s]);
            sum[n] = word_of(v * 0.005208333333333333f);
        }
    } else {
        float x = (float(i) + 0.5f) * float(w) / float(dw) - 0.5f;
        for (uint n = 0u; n < 4u; n++) {
            sum[n] = 0u;
        }
        float k = 1.0f / 12.0f;
        gradebloom_corners(sum, p, from, w, h, x, y, 0.5f, 2.0f * k);
        gradebloom_tap(sum, p, from, w, h, x - 1.0f, y, k);
        gradebloom_tap(sum, p, from, w, h, x + 1.0f, y, k);
        gradebloom_tap(sum, p, from, w, h, x, y - 1.0f, k);
        gradebloom_tap(sum, p, from, w, h, x, y + 1.0f, k);
    }
    for (uint n = 0u; n < 3u; n++) {
        float v = real_of(sum[n]);
        v = v + (look_wing(p, from, w, h, y, dw, stretch, i)[n] - v) * share;
        float old = real_of(p[at + n]);
        p[at + n] = word_of(old + (v - old) * light);
    }
    float old = real_of(p[at + 3u]);
    p[at + 3u] = word_of(old + (real_of(sum[3u]) - old) * red);
}

template <typename P_, typename LIGHT_, typename OUT_>
static void gradebloom_k_glow(P_ p, LIGHT_ light, OUT_ out, bool linear, uint index_) {
    float bloom = real_of(p[gradelook_BLOOM]);
    float red = real_of(p[gradelook_HALATION]);
    float g = 0.095f;
    float b = 0.035f;
    float stock = 0.0f;
    if (linear) {
        stock = real_of(p[gradelook_STOCK]);
        g = num_mix(0.095f, 0.025f, stock);
        b = num_mix(0.035f, 0.009f, stock);
        float spread = real_of(p[gradelook_HAL_SPREAD]);
        g = num_mix(g, 0.14f, spread * 0.55f);
        b = num_mix(b, 0.028f, spread * 0.55f);
        if (real_of(p[gradelook_HAL_THRESHOLD]) > 0.0f) {
            stock = 0.0f;
        }
    }
    uint at_ = index_;
    uint i = at_;
    float x = real_of(light[i * 4u]);
    float a = real_of(light[i * 4u + 3u]);
    a = (a + (x - a) * 0.7f * stock) * red;
    out[8u + i * 3u] = word_of(x * bloom + a);
    out[9u + i * 3u] = word_of(real_of(light[i * 4u + 1u]) * bloom + a * g);
    out[10u + i * 3u] = word_of(real_of(light[i * 4u + 2u]) * bloom + a * b);
}

static float gradebloom_grown(float m, gradebloom_Knee k, float inverse) {
    float soft = m - k.threshold + k.width;
    if (soft <= 0.0f) {
        return 0.0f;
    }
    if (soft > 2.0f * k.width) {
        soft = 2.0f * k.width;
    }
    float a = soft * soft * inverse;
    float b = m - k.threshold;
    if (b > a) {
        return b;
    }
    return a;
}

template <typename SRC_, typename OUT_>
static void gradebloom_k_quarter(SRC_ src, OUT_ out, uint from, uint w, uint h, uint y, float start, float width, bool own, float redStart, float redWidth, bool linear, uint index_) {
    uint qw = (w + 3u) / 4u;
    gradebloom_Knee bloom = gradebloom_Knee{start, width};
    gradebloom_Knee red = gradebloom_Knee{redStart, redWidth};
    float k = 1.0f / (4.0f * width + 1e-05f);
    float q = 1.0f / (4.0f * redWidth + 1e-05f);
    float floor = gradebloom_lowest(start - width, own, redStart - redWidth);
    uint cells = 4u;
    float share = 0.0625f;
    if (linear) {
        cells = 2u;
        share = 0.25f;
    }
    uint at_ = index_;
    uint x = at_;
    float r = 0.0f;
    float g = 0.0f;
    float b = 0.0f;
    float a = 0.0f;
    for (uint t = 0u, t_end = cells * cells; t < t_end; t++) {
        float cr = 0.0f;
        float cg = 0.0f;
        float cb = 0.0f;
        if (linear) {
            uint i = x * 4u + (t & 1u) * 2u;
            uint j = y * 4u + (t & 2u);
            for (uint n = 0u; n < 4u; n++) {
                uint px = i + (n & 1u);
                if (px >= w) {
                    px = w - 1u;
                }
                uint py = j + n / 2u;
                if (py >= h) {
                    py = h - 1u;
                }
                uint at = from + (py * w + px) * 3u;
                cr = cr + real_of(src[at]) * 0.25f;
                cg = cg + real_of(src[at + 1u]) * 0.25f;
                cb = cb + real_of(src[at + 2u]) * 0.25f;
            }
            cr = num_max(0.0f, cr);
            cg = num_max(0.0f, cg);
            cb = num_max(0.0f, cb);
        } else {
            uint i = x * 4u + (t & 3u);
            uint j = y * 4u + t / 4u;
            if (i < w && j < h) {
                uint at = from + (j * w + i) * 3u;
                cr = real_of(src[at]);
                cg = real_of(src[at + 1u]);
                cb = real_of(src[at + 2u]);
            }
        }
        float m = cr;
        if (cg > m) {
            m = cg;
        }
        if (cb > m) {
            m = cb;
        }
        if (m > floor) {
            float e = gradebloom_grown(m, bloom, k) * share / num_max(m, 1e-05f);
            r = r + cr * e;
            g = g + cg * e;
            b = b + cb * e;
            if (own) {
                a = a + (cr * 0.55f + cg * 0.35f + cb * 0.1f) * gradebloom_grown(m, red, q) * share / num_max(m, 1e-05f);
            }
        }
    }
    uint at = (y * qw + x) * 4u;
    out[at] = word_of(r);
    out[at + 1u] = word_of(g);
    out[at + 2u] = word_of(b);
    out[at + 3u] = word_of(a);
}

template <typename LIGHT_, typename OUT_>
static void gradebloom_k_haloCore(LIGHT_ light, OUT_ out, uint index_) {
    uint at_ = index_;
    uint i = at_;
    for (uint q = 0u; q < 3u; q++) {
        out[8u + i * 3u + q] = light[i * 4u + q];
    }
}

template <typename P_, typename LIGHT_, typename TAIL_>
static void gradebloom_k_haloOwn(P_ p, LIGHT_ light, TAIL_ tail, uint index_) {
    float red = real_of(p[gradelook_HALATION]);
    uint at_ = index_;
    uint i = at_;
    tail[8u + i * 3u] = word_of(real_of(light[i * 4u + 3u]) * red);
    tail[9u + i * 3u] = word_of(real_of(light[i * 4u + 3u]) * red * 0.26f);
    tail[10u + i * 3u] = word_of(real_of(light[i * 4u + 3u]) * red * 0.08f);
}

template <typename P_, typename OUT_, typename TAIL_>
static void gradebloom_k_haloTail(P_ p, OUT_ out, TAIL_ tail, uint index_) {
    float raw = real_of(p[gradelook_HAL_THRESHOLD]);
    bool own = raw > 0.0f;
    float bloom = real_of(p[gradelook_BLOOM]);
    float red = real_of(p[gradelook_HALATION]);
    uint at_ = index_;
    uint i = at_;
    uint at = 8u + i * 3u;
    float r = real_of(out[at]);
    float g = real_of(out[at + 1u]);
    float b = real_of(out[at + 2u]);
    float s = 0.0f;
    if (!own) {
        s = (r * 0.55f + g * 0.35f + b * 0.1f) * red;
    }
    tail[at] = word_of(real_of(tail[at]) + r * 0.45f * bloom + s);
    tail[at + 1u] = word_of(real_of(tail[at + 1u]) + g * 0.45f * bloom + s * 0.26f);
    tail[at + 2u] = word_of(real_of(tail[at + 2u]) + b * 0.45f * bloom + s * 0.08f);
}

template <typename P_, typename OUT_, typename TAIL_>
static void gradebloom_k_haloSum(P_ p, OUT_ out, TAIL_ tail, uint index_) {
    float bloom = real_of(p[gradelook_BLOOM]);
    uint at_ = index_;
    uint i = (8u) + (at_);
    out[i] = word_of(real_of(tail[i]) + real_of(out[i]) * 0.55f * bloom);
}

template <typename C_, typename LIGHT_>
static void gradebloom_k_bent(C_ c, LIGHT_ light, uint y, uint step, float k1, float over, float bx, float by, uint index_) {
    uint w = c[0u];
    uint h = c[1u];
    uint lw = light[0u];
    uint lh = light[1u];
    float size = 1.0f / float(step);
    float turn = k1 * 4.0f / (float(w) * float(w) + float(h) * float(h));
    float right = float(lw - 1u);
    float bottom = float(lh - 1u);
    float dy = float(y) + 0.5f - 0.5f * float(h);
    uint at_ = index_;
    uint x = at_;
    float dx = float(x) + 0.5f - 0.5f * float(w);
    float k = over * (1.0f - turn * (dx * dx + dy * dy));
    float u = (dx * k + bx + 0.5f * float(w)) * size - 0.5f;
    float v = (dy * k + by + 0.5f * float(h)) * size - 0.5f;
    uint along = 3u;
    uint down = lw * 3u;
    if (u < 0.0f) {
        u = 0.0f;
    }
    if (v < 0.0f) {
        v = 0.0f;
    }
    if (u >= right) {
        u = right;
        along = 0u;
    }
    if (v >= bottom) {
        v = bottom;
        down = 0u;
    }
    uint i = uint(u);
    uint j = uint(v);
    float e11 = (u - float(i)) * (v - float(j));
    float e10 = u - float(i) - e11;
    float e01 = v - float(j) - e11;
    float e00 = 1.0f - (u - float(i)) - e01;
    uint at = 8u + (j * lw + i) * 3u;
    uint under = at + down;
    uint to = 8u + (y * w + x) * 3u;
    c[to] = word_of(real_of(c[to]) + real_of(light[at]) * e00 + real_of(light[at + along]) * e10 + real_of(light[under]) * e01 + real_of(light[under + along]) * e11);
    c[to + 1u] = word_of(real_of(c[to + 1u]) + real_of(light[at + 1u]) * e00 + real_of(light[at + along + 1u]) * e10 + real_of(light[under + 1u]) * e01 + real_of(light[under + along + 1u]) * e11);
    c[to + 2u] = word_of(real_of(c[to + 2u]) + real_of(light[at + 2u]) * e00 + real_of(light[at + along + 2u]) * e10 + real_of(light[under + 2u]) * e01 + real_of(light[under + along + 2u]) * e11);
}

template <typename C_>
static void gradefilm_k_clean(C_ c, uint index_) {
    uint at_ = index_;
    uint i = (8u) + (at_);
    float x = real_of(c[i]);
    if (!(x <= 65504.0f) || x < -65504.0f) {
        if (x - x != 0.0f) {
            c[i] = 0u;
        } else if (x > 0.0f) {
            c[i] = word_of(65504.0f);
        } else {
            c[i] = word_of(-65504.0f);
        }
    }
}

template <typename C_>
static void gradefilm_k_units(C_ c, uint from, uint index_) {
    uint at_ = index_;
    uint i = (from) + (at_);
    float x = real_of(c[i]);
    if (!(x > 0.0f)) {
        c[i] = 0u;
    } else if (x > 1.0f) {
        c[i] = word_of(1.0f);
    }
}

template <typename C_, typename FLARE_>
static void gradefilm_k_veilRest(C_ c, FLARE_ flare, float share, uint index_) {
    uint at_ = index_;
    uint i = (8u) + (at_);
    flare[i] = word_of(real_of(flare[i]) - real_of(c[i]) * (1.0f - share));
}

template <typename SRC_>
static float gradefilm_tap(SRC_ src, uint w, uint h, float x0, float y0, uint q) {
    float x = num_clamp(x0, 0.0f, float(w - 1u)) + float(gradefilm_EDGE);
    float y = num_clamp(y0, 0.0f, float(h - 1u)) + float(gradefilm_EDGE);
    uint i = uint(x);
    uint j = uint(y);
    float a = x - float(i);
    float b = y - float(j);
    uint side = (w + 2u * gradefilm_EDGE) * 3u;
    uint at = j * side + i * 3u + q;
    float top = real_of(src[at]) * (1.0f - a) + real_of(src[at + 3u]) * a;
    return top * (1.0f - b) + (real_of(src[at + side]) * (1.0f - a) + real_of(src[at + side + 3u]) * a) * b;
}

template <typename SRC_>
static float gradefilm_wide(SRC_ src, uint w, uint h, float x, float y, uint q, float center, float step, float w1, float w3) {
    float w2 = w1 * w1;
    float s = center + (gradefilm_tap(src, w, h, x + step, y, q) + gradefilm_tap(src, w, h, x - step, y, q) + gradefilm_tap(src, w, h, x, y + step, q) + gradefilm_tap(src, w, h, x, y - step, q)) * w1;
    float total = 1.0f + 4.0f * w1;
    if (w2 >= 1e-05f) {
        s = s + (gradefilm_tap(src, w, h, x + step, y + step, q) + gradefilm_tap(src, w, h, x + step, y - step, q) + gradefilm_tap(src, w, h, x - step, y + step, q) + gradefilm_tap(src, w, h, x - step, y - step, q)) * w2;
        total = total + 4.0f * w2;
    }
    if (w3 > 0.0f) {
        float far = 2.0f * step;
        s = s + (gradefilm_tap(src, w, h, x + far, y, q) + gradefilm_tap(src, w, h, x - far, y, q) + gradefilm_tap(src, w, h, x, y + far, q) + gradefilm_tap(src, w, h, x, y - far, q)) * w3;
        total = total + 4.0f * w3;
    }
    return s / total;
}

template <typename C_, typename SRC_, typename P_, typename RINGS_>
static void gradefilm_k_lens(C_ c, SRC_ src, P_ p, RINGS_ rings, uint y, float k1, float over, float bx, float by, uint index_) {
    uint w = c[0u];
    uint h = c[1u];
    uint side = (w + 2u * gradefilm_EDGE) * 3u;
    float aspect = float(w) / float(h);
    float round = 4.0f / (1.0f + aspect * aspect);
    float ca = real_of(p[gradelook_CA]);
    float stock = real_of(p[gradelook_STOCK]);
    float haze = real_of(p[gradelook_DIFFUSION]);
    float d = num_min(0.76f, 0.51f * float(h) / 1080.0f);
    bool blurs = real_of(p[gradelook_MTF]) > 0.0f || real_of(p[gradelook_CORNER]) > 0.0f;
    float dy = (float(y) + 0.5f) / float(h) - 0.5f;
    uint at_ = index_;
    uint x = at_;
    float dx = ((float(x) + 0.5f) / float(w) - 0.5f) * aspect;
    float d2 = dx * dx + dy * dy;
    float r2 = d2 * round;
    float k = (1.0f - k1 * r2) * over;
    float sx = (dx / aspect * k + 0.5f) * float(w) + bx - 0.5f;
    float sy = (dy * k + 0.5f) * float(h) + by - 0.5f;
    if (sx < -3.0f) {
        sx = -3.0f;
    }
    if (sy < -3.0f) {
        sy = -3.0f;
    }
    if (sx > float(w + 2u)) {
        sx = float(w + 2u);
    }
    if (sy > float(h + 2u)) {
        sy = float(h + 2u);
    }
    uint i = uint(sx + 8.0f);
    uint j = uint(sy + 8.0f);
    float fx = sx + 8.0f - float(i);
    float fy = sy + 8.0f - float(j);
    float e11 = fx * fy;
    float e10 = fx - e11;
    float e01 = fy - e11;
    float e00 = 1.0f - fx - e01;
    float step = 1.0f;
    float w1 = 0.0f;
    float w3 = 0.0f;
    if (blurs) {
        float t = r2 * 1024.0f;
        uint n = uint(t);
        if (n > gradefilm_RINGS) {
            n = gradefilm_RINGS;
        }
        t = t - float(n);
        n = n * 3u;
        step = real_of(rings[n]) + (real_of(rings[n + 3u]) - real_of(rings[n])) * t;
        w1 = real_of(rings[n + 1u]) + (real_of(rings[n + 4u]) - real_of(rings[n + 1u])) * t;
        w3 = real_of(rings[n + 2u]) + (real_of(rings[n + 5u]) - real_of(rings[n + 2u])) * t;
    }
    float h0 = 0.0f;
    float h1 = 0.0f;
    float h2 = 0.0f;
    float h3 = 0.0f;
    float v0 = 0.0f;
    float v1 = 0.0f;
    float v2 = 0.0f;
    float v3 = 0.0f;
    if (haze > 0.0f) {
        float t = fx - d;
        if (t < 0.0f) {
            h0 = 0.0f - t;
            h1 = 1.0f + t;
        } else {
            h1 = 1.0f - t;
            h2 = t;
        }
        t = fx + d;
        if (t < 1.0f) {
            h1 = h1 + 1.0f - t;
            h2 = h2 + t;
        } else {
            h2 = h2 + 2.0f - t;
            h3 = t - 1.0f;
        }
        t = fy - d;
        if (t < 0.0f) {
            v0 = 0.0f - t;
            v1 = 1.0f + t;
        } else {
            v1 = 1.0f - t;
            v2 = t;
        }
        t = fy + d;
        if (t < 1.0f) {
            v1 = v1 + 1.0f - t;
            v2 = v2 + t;
        } else {
            v2 = v2 + 2.0f - t;
            v3 = t - 1.0f;
        }
    }
    bool tight = (w1 > 0.0f && (step == 1.0f)) && (w3 == 0.0f);
    float total = 1.0f;
    float near = 1.0f - haze;
    float mist = haze * 0.25f;
    float m0 = 0.0f;
    float m1 = 0.0f;
    float m2 = 0.0f;
    float m3 = 0.0f;
    float n0 = 0.0f;
    float n1 = 0.0f;
    float n2 = 0.0f;
    float n3 = 0.0f;
    if (tight) {
        total = 1.0f / ((1.0f + 2.0f * w1) * (1.0f + 2.0f * w1));
        near = (near - 1.0f) * total;
        mist = mist * total;
        m0 = (1.0f - fx) * w1;
        m1 = 1.0f - fx + fx * w1;
        m2 = fx + (1.0f - fx) * w1;
        m3 = fx * w1;
        n0 = (1.0f - fy) * w1 * total;
        n1 = (1.0f - fy + fy * w1) * total;
        n2 = (fy + (1.0f - fy) * w1) * total;
        n3 = fy * w1 * total;
    }
    v0 = v0 * mist;
    v1 = v1 * mist;
    v2 = v2 * mist;
    v3 = v3 * mist;
    uint at = j * side + i * 3u;
    uint to = 8u + (y * w + x) * 3u;
    for (uint q = 0u; q < 3u; q++) {
        uint r1 = at + q;
        uint r0 = r1 - side;
        uint r2nd = r1 + side;
        uint r3 = r2nd + side;
        float a1 = real_of(src[r1]);
        float a2 = real_of(src[r1 + 3u]);
        float b1 = real_of(src[r2nd]);
        float b2 = real_of(src[r2nd + 3u]);
        float raw = a1 * e00 + a2 * e10 + b1 * e01 + b2 * e11;
        float s = raw * near;
        if (tight || haze > 0.0f) {
            float z0 = real_of(src[r0 - 3u]);
            float z1 = real_of(src[r0]);
            float z2 = real_of(src[r0 + 3u]);
            float z3 = real_of(src[r0 + 6u]);
            float a0 = real_of(src[r1 - 3u]);
            float a3 = real_of(src[r1 + 6u]);
            float b0 = real_of(src[r2nd - 3u]);
            float b3 = real_of(src[r2nd + 6u]);
            float c0 = real_of(src[r3 - 3u]);
            float c1 = real_of(src[r3]);
            float c2 = real_of(src[r3 + 3u]);
            float c3 = real_of(src[r3 + 6u]);
            if (haze > 0.0f) {
                s = s + (z0 * h0 + z1 * h1 + z2 * h2 + z3 * h3) * v0 + (a0 * h0 + a1 * h1 + a2 * h2 + a3 * h3) * v1 + (b0 * h0 + b1 * h1 + b2 * h2 + b3 * h3) * v2 + (c0 * h0 + c1 * h1 + c2 * h2 + c3 * h3) * v3;
            }
            if (tight) {
                s = s + (z0 * m0 + z1 * m1 + z2 * m2 + z3 * m3) * n0 + (a0 * m0 + a1 * m1 + a2 * m2 + a3 * m3) * n1 + (b0 * m0 + b1 * m1 + b2 * m2 + b3 * m3) * n2 + (c0 * m0 + c1 * m1 + c2 * m2 + c3 * m3) * n3;
            }
        }
        if (w1 > 0.0f && !tight) {
            s = gradefilm_wide(src, w, h, sx, sy, q, s, step, w1, w3);
        }
        if (ca > 0.0f && (q != 1u)) {
            s = s - raw;
        }
        c[to + q] = word_of(s);
    }
    if (ca > 0.0f) {
        float t = sqrt(d2);
        if (t < 1e-06f) {
            t = 1e-06f;
        }
        k = ca / t;
        float a = dx * r2;
        float e = dy * r2;
        if (stock > 0.0f) {
            t = num_clamp01((sqrt(r2) - 0.88f) * 8.333333333333334f);
            t = t * t * (3.0f - 2.0f * t);
            a = a + ((0.0f - dy * t) - a) * stock;
            e = e + (dx * t - e) * stock;
        }
        a = a * k;
        e = e * k;
        float s = real_of(c[to]) + gradefilm_tap(src, w, h, sx - a, sy - e, 0u);
        if (s < 0.0f) {
            s = 0.0f;
        }
        c[to] = word_of(s);
        s = real_of(c[to + 2u]) + gradefilm_tap(src, w, h, sx + a, sy + e, 2u);
        if (s < 0.0f) {
            s = 0.0f;
        }
        c[to + 2u] = word_of(s);
    }
}

template <typename C_, typename SRC_, typename P_>
static void gradefilm_k_disperse(C_ c, SRC_ src, P_ p, uint y, uint index_) {
    uint w = c[0u];
    uint h = c[1u];
    uint side = (w + 2u * gradefilm_EDGE) * 3u;
    float aspect = float(w) / float(h);
    float ca = real_of(p[gradelook_CA]);
    float stock = real_of(p[gradelook_STOCK]);
    float round = 4.0f / (1.0f + aspect * aspect);
    float dy = (float(y) + 0.5f) / float(h) - 0.5f;
    uint at_ = index_;
    uint x = at_;
    float dx = ((float(x) + 0.5f) / float(w) - 0.5f) * aspect;
    float d2 = dx * dx + dy * dy;
    float r2 = d2 * round;
    float d = sqrt(d2);
    if (d < 1e-06f) {
        d = 1e-06f;
    }
    float k = ca / d;
    float a = dx * r2;
    float b = dy * r2;
    if (stock > 0.0f) {
        float t = (sqrt(r2) - 0.88f) * 8.333333333333334f;
        if (t < 0.0f) {
            t = 0.0f;
        }
        if (t > 1.0f) {
            t = 1.0f;
        }
        t = t * t * (3.0f - 2.0f * t);
        a = a + ((0.0f - dy * t) - a) * stock;
        b = b + (dx * t - b) * stock;
    }
    a = a * k;
    b = b * k;
    uint to = 8u + (y * w + x) * 3u;
    float u = float(x) - a;
    float v = float(y) - b;
    for (uint q = 0u; q < 2u; q++) {
        if (q == 1u) {
            u = float(x) + a;
            v = float(y) + b;
        }
        if (u < 0.0f) {
            u = 0.0f;
        }
        if (v < 0.0f) {
            v = 0.0f;
        }
        if (u > float(w - 1u)) {
            u = float(w - 1u);
        }
        if (v > float(h - 1u)) {
            v = float(h - 1u);
        }
        uint i = uint(u);
        uint j = uint(v);
        float fx = u - float(i);
        float fy = v - float(j);
        float e11 = fx * fy;
        float e10 = fx - e11;
        float e01 = fy - e11;
        uint at = (j + gradefilm_EDGE) * side + (i + gradefilm_EDGE) * 3u + q * 2u;
        float s = real_of(src[at]) * (1.0f - fx - e01) + real_of(src[at + 3u]) * e10 + real_of(src[at + side]) * e01 + real_of(src[at + side + 3u]) * e11;
        if (s < 0.0f) {
            s = 0.0f;
        }
        c[to + q * 2u] = word_of(s);
    }
}

template <typename C_, typename P_, typename ACROSS_>
static void gradefilm_k_ambient(C_ c, P_ p, ACROSS_ across, uint y, uint q, uint index_) {
    uint w = c[0u];
    uint h = c[1u];
    float strength = real_of(p[gradelook_STRENGTH]);
    float r = real_of(p[gradelook_RADIUS]);
    float fall = 1.0f / (r * r);
    float d = (float(y) + 0.5f) / float(h) - real_of(p[gradelook_AMBIENT_V]);
    float down = strength * num_exp(0.0f - d * d * fall);
    float k = down * real_of(p[gradelook_AMBIENT + q]);
    uint at_ = index_;
    uint x = at_;
    uint at = 8u + (y * w + x) * 3u + q;
    float v = real_of(c[at]);
    if (v < 1.0f) {
        float room = 1.0f;
        if (v > 0.0f) {
            room = 1.0f - v;
        }
        c[at] = word_of(v + k * real_of(across[x]) * room);
    }
}

static float grade_falloff(float vignette) {
    return 1.0f / sqrt(1.0f - num_clamp(vignette, 0.0f, 0.9f)) - 1.0f;
}

template <typename C_>
static void gradefilm_k_falloff(C_ c, uint y, float amount, uint index_) {
    uint w = c[0u];
    uint h = c[1u];
    float aspect = float(w) / float(h);
    float edge = grade_falloff(amount) * 4.0f / (1.0f + aspect * aspect);
    float v = (float(y) + 0.5f) / float(h) - 0.5f;
    float down = 1.0f + edge * v * v;
    uint at_ = index_;
    uint x = at_;
    float u = ((float(x) + 0.5f) / float(w) - 0.5f) * aspect;
    float k = 1.0f / (down + edge * u * u);
    k = k * k;
    uint at = 8u + (y * w + x) * 3u;
    c[at] = word_of(real_of(c[at]) * k);
    c[at + 1u] = word_of(real_of(c[at + 1u]) * k);
    c[at + 2u] = word_of(real_of(c[at + 2u]) * k);
}

template <typename C_>
static void gradefilm_k_sensor(C_ c, uint y, float stops, float shoulder, uint index_) {
    float k = num_pow(2.0f, stops);
    uint at_ = index_;
    uint i = (8u + y * c[0u] * 3u) + (at_);
    float x = real_of(c[i]) * k;
    if (shoulder > 0.0f && x > 0.0f) {
        x = x + (x / sqrt(1.0f + x * x * 0.0625f) - x) * shoulder;
    }
    c[i] = word_of(x);
}

template <typename C_, typename TITLES_>
static void gradefilm_k_over(C_ c, TITLES_ titles, uint y, uint index_) {
    uint at_ = index_;
    uint i = (y * c[0u]) + (at_);
    uint from = 8u + i * 4u;
    float a = real_of(titles[from + 3u]);
    if (a > 0.0f || (titles[from] != 0u) || (titles[from + 1u] != 0u) || (titles[from + 2u] != 0u)) {
        uint to = 8u + i * 3u;
        c[to] = word_of(real_of(titles[from]) + real_of(c[to]) * (1.0f - a));
        c[to + 1u] = word_of(real_of(titles[from + 1u]) + real_of(c[to + 1u]) * (1.0f - a));
        c[to + 2u] = word_of(real_of(titles[from + 2u]) + real_of(c[to + 2u]) * (1.0f - a));
    }
}

template <typename P_>
static float gradeaperture_stretchOf(P_ p) {
    return num_clamp(real_of(p[gradelook_PYRAMID]) - 1.0f, 0.0f, 6.0f);
}

template <typename C_>
static float gradeaperture_turn(C_ c, gradelook_Bend b) {
    float w = float(c[0u]);
    float h = float(c[1u]);
    return b.k1 * 4.0f / (w * w + h * h);
}

template <typename C_, typename S_, typename P_>
static void gradeaperture_k_spikes(C_ c, S_ s, P_ p, uint y, float star, float k1, float over, float bx, float by, uint index_) {
    uint w = c[0u];
    uint h = c[1u];
    uint hw = s[gradeaperture_HALF_W];
    uint hh = s[gradeaperture_HALF_H];
    float stretch = gradeaperture_stretchOf(p);
    float bundle = real_of(s[gradeaperture_BUNDLE]);
    float ar = star * (0.11f + bundle * 1.09f);
    float ag = star * (0.11f * 0.64f + bundle * 1.09f * 0.77f);
    float ab = star * (0.11f * 0.33f + bundle * 1.09f * 0.53f);
    float br = star * (0.083f * stretch + bundle * 0.37f);
    float bg = star * (0.083f * stretch * 0.44f + bundle * 0.64f);
    float bb = star * (0.083f * stretch * 0.19f + bundle * 0.96f);
    gradelook_Bend b = gradelook_Bend{k1, over, bx, by};
    float k2 = gradeaperture_turn(c, b);
    float sx = float(hw) / float(w);
    float sy = float(hh) / float(h);
    uint second = gradeaperture_HEAD + hw * hh;
    float right = float(hw - 1u);
    float bottom = float(hh - 1u);
    float dv = float(y) + 0.5f - 0.5f * float(h);
    float lens = b.over * (1.0f - k2 * dv * dv);
    uint row = 8u + y * w * 3u;
    uint at_ = index_;
    uint x = at_;
    float du = float(x) + 0.5f - 0.5f * float(w);
    float k = lens - b.over * k2 * du * du;
    float u = (du * k + b.dx + 0.5f * float(w)) * sx - 0.5f;
    float v = (dv * k + b.dy + 0.5f * float(h)) * sy - 0.5f;
    if (u < 0.0f) {
        u = 0.0f;
    }
    if (u > right) {
        u = right;
    }
    if (v < 0.0f) {
        v = 0.0f;
    }
    if (v > bottom) {
        v = bottom;
    }
    uint i = uint(u);
    uint j = uint(v);
    float f = u - float(i);
    float g = v - float(j);
    uint near = 0u;
    if (i + 1u < hw) {
        near = 1u;
    }
    uint next = 0u;
    if (j + 1u < hh) {
        next = hw;
    }
    uint at = gradeaperture_HEAD + j * hw + i;
    float a = (real_of(s[at]) * (1.0f - f) + real_of(s[at + near]) * f) * (1.0f - g) + (real_of(s[at + next]) * (1.0f - f) + real_of(s[at + next + near]) * f) * g;
    at = second + j * hw + i;
    float d = (real_of(s[at]) * (1.0f - f) + real_of(s[at + near]) * f) * (1.0f - g) + (real_of(s[at + next]) * (1.0f - f) + real_of(s[at + next + near]) * f) * g;
    if (a + d > 0.0f) {
        at = row + x * 3u;
        c[at] = word_of(real_of(c[at]) + a * ar + d * br);
        c[at + 1u] = word_of(real_of(c[at + 1u]) + a * ag + d * bg);
        c[at + 2u] = word_of(real_of(c[at + 2u]) + a * ab + d * bb);
    }
}

template <typename C_, typename S_, typename P_, typename T_>
static void gradeaperture_k_glint(C_ c, S_ s, P_ p, T_ t, uint y, float star, float k1, float over, float bx, float by, uint index_) {
    gradelook_Bend b = gradelook_Bend{k1, over, bx, by};
    float k = star * real_of(s[gradeaperture_POINT]);
    uint w = c[0u];
    uint h = c[1u];
    float stretch = gradeaperture_stretchOf(p);
    float stock = real_of(p[gradelook_STOCK]);
    float unitScale = real_of(s[gradeaperture_SCALE]);
    float cx = real_of(s[gradeaperture_CENTER_X]);
    float cy = real_of(s[gradeaperture_CENTER_Y]);
    bool stellar = s[gradeaperture_STELLAR] == 1u;
    float k2 = gradeaperture_turn(c, b);
    float lineFall = 0.015f - stock * 0.003f;
    float dv = float(y) + 0.5f - 0.5f * float(h);
    float lens = b.over * (1.0f - k2 * dv * dv);
    uint row = 8u + y * w * 3u;
    if (!(real_of(s[gradeaperture_POINT]) >= 0.0001f)) return;
    uint at_ = index_;
    uint x = at_;
    float du = float(x) + 0.5f - 0.5f * float(w);
    float e = lens - b.over * k2 * du * du;
    float px = du * e + b.dx;
    float py = dv * e + b.dy;
    float dx = (px - cx) * unitScale;
    float dy = (py - cy) * unitScale;
    float r = sqrt(dx * dx + dy * dy);
    float a = 132.0f / (1.0f + 0.044f * r * r) * gradeaperture_fall(t, r * 0.017f);
    float z = 0.48f * gradeaperture_fall(t, 0.013f * r);
    float red = a + z;
    float green = a * 0.67f + z * 0.41f;
    float blue = a * 0.34f + z * 0.16f;
    float wide = 1.26f + 0.003f * r;
    float edge = 1.0f;
    if (stellar) {
        edge = wide / sqrt(wide * wide + 0.000256f * r * r);
    }
    z = gradeaperture_fall(t, r * lineFall);
    if (z > 0.0f) {
        float q = edge / wide;
        q = q * q;
        float lr = 0.0f;
        float lg = 0.0f;
        float lb = 0.0f;
        float near = edge / (0.83f + 0.0014f * r);
        for (uint i = 0u; i < 3u; i++) {
            float n = dy * gradeaperture_AX - dx * gradeaperture_AY;
            if (i == 1u) {
                n = dy * gradeaperture_BX - dx * gradeaperture_BY;
            }
            if (i == 2u) {
                n = dy * gradeaperture_CX - dx * gradeaperture_CY;
            }
            float m = n * n * q;
            lr = lr + 1.0f / (1.0f + m * 0.81f);
            lg = lg + 1.0f / (1.0f + m);
            lb = lb + 1.0f / (1.0f + m * 1.26000625f);
            if (stock > 0.0f) {
                n = num_abs(n);
                m = (n - r * 0.0159f) * near;
                if (m * m < 60.0f) {
                    lr = lr + stock * 0.27f * gradeaperture_fall(t, m * m);
                }
                m = (n - r * 0.0137f) * near;
                if (m * m < 60.0f) {
                    lg = lg + stock * 0.27f * gradeaperture_fall(t, m * m);
                }
                m = (n - r * 0.0118f) * near;
                if (m * m < 60.0f) {
                    lb = lb + stock * 0.27f * gradeaperture_fall(t, m * m);
                }
            }
        }
        z = z * edge * 4.4f;
        red = red + z * lr;
        green = green + z * 0.71f * lg;
        blue = blue + z * 0.48f * lb;
    }
    if (stretch > 0.0f || stock > 0.0f) {
        wide = 1.0f + 0.0019f * r;
        float far = num_abs(dx);
        float cylinder = 1.0f;
        if (stellar) {
            cylinder = wide / sqrt(wide * wide + 0.003025f * dx * dx);
        }
        float long_ = stretch * cylinder;
        if (stock > 0.0f) {
            z = stock * long_ * gradeaperture_fall(t, far * 0.0038f);
            float q = cylinder / wide;
            float n = (dy - 0.0026f * dx) * q;
            red = red + z * 0.43f / (1.0f + n * n);
            n = dy * q;
            green = green + z * 0.67f / (1.0f + n * n);
            n = (dy + 0.0026f * dx) * q;
            blue = blue + z * 0.95f / (1.0f + n * n);
            z = stock * 0.21f * gradeaperture_fall(t, r * 0.0087f);
            red = red + z;
            green = green + z * 0.4f;
            blue = blue + z * 0.09f;
        }
        float n = dy * cylinder / (1.3f + 0.002f * r);
        z = long_ * 0.56f * gradeaperture_fall(t, far * 0.0056f) / (1.0f + n * n);
        red = red + z;
        green = green + z * 0.51f;
        blue = blue + z * 0.25f;
    }
    if (stock < 1.0f) {
        float q = unitScale * unitScale;
        float gx = px + 0.72f * cx;
        float gy = py + 0.72f * cy;
        float m = (gx * gx + gy * gy) * q / 900.0f;
        if (m < 60.0f) {
            z = (1.0f - stock) * gradeaperture_fall(t, m);
            red = red + z * 0.028f;
            green = green + z * 0.058f;
            blue = blue + z * 0.052f;
        }
        gx = px + 1.36f * cx;
        gy = py + 1.36f * cy;
        m = (gx * gx + gy * gy) * q / 3364.0f;
        if (m < 60.0f) {
            z = (1.0f - stock) * gradeaperture_fall(t, m);
            red = red + z * 0.014f;
            green = green + z * 0.004f;
            blue = blue + z * 0.002f;
        }
        gx = px - 0.38f * cx;
        gy = py - 0.38f * cy;
        m = (gx * gx + gy * gy) * q / 64.0f;
        if (m < 60.0f) {
            z = (1.0f - stock) * gradeaperture_fall(t, m);
            red = red + z * 0.028f;
            green = green + z * 0.008f;
            blue = blue + z * 0.004f;
        }
    }
    uint at = row + x * 3u;
    c[at] = word_of(real_of(c[at]) + red * k);
    c[at + 1u] = word_of(real_of(c[at + 1u]) + green * k);
    c[at + 2u] = word_of(real_of(c[at + 2u]) + blue * k);
}

static float gradeaperture_unit(float x) {
    if (!(x > 0.0f)) {
        return 0.0f;
    }
    if (x > 1.0f) {
        return 1.0f;
    }
    return x;
}

static float gradeaperture_smooth(float low, float high, float x) {
    float t = gradeaperture_unit((x - low) / (high - low));
    return t * t * (3.0f - 2.0f * t);
}

template <typename C_, typename S_, typename T_>
static void gradeaperture_k_wash(C_ c, S_ s, T_ t, uint y, float veil, float k1, float over, float bx, float by, uint index_) {
    uint w = c[0u];
    uint h = c[1u];
    gradelook_Bend b = gradelook_Bend{k1, over, bx, by};
    float k1080 = real_of(s[gradeaperture_SCALE]);
    float cx = real_of(s[gradeaperture_CENTER_X]) * k1080;
    float cy = real_of(s[gradeaperture_CENTER_Y]) * k1080;
    float flux = real_of(s[gradeaperture_FLUX]);
    float gain = flux / (flux + 1.3f);
    float k2 = gradeaperture_turn(c, b);
    float k = gain * veil * (0.53f + 0.47f * gradeaperture_smooth(50.0f, 15000.0f, flux));
    float wide = 1.0f / (158.0f + 0.51f * real_of(s[gradeaperture_RMS]));
    float dv = float(y) + 0.5f - 0.5f * float(h);
    float lens = b.over * (1.0f - k2 * dv * dv);
    if (!(real_of(s[gradeaperture_FLUX]) > 0.f)) return;
    uint at_ = index_;
    uint x = at_;
    float du = float(x) + 0.5f - 0.5f * float(w);
    float e = lens - b.over * k2 * du * du;
    float px = (du * e + b.dx) * k1080 - cx;
    float py = (dv * e + b.dy) * k1080 - cy;
    float r = sqrt(px * px + py * py);
    float z = k * (0.88f * gradeaperture_fall(t, r * wide) + 0.2f * gradeaperture_fall(t, r * 0.0017064846416382253f));
    uint at = 8u + (y * w + x) * 3u;
    c[at] = word_of(real_of(c[at]) + z);
    c[at + 1u] = word_of(real_of(c[at + 1u]) + z * 0.49f);
    c[at + 2u] = word_of(real_of(c[at + 2u]) + z * 0.19f);
}

template <typename C_, typename SRC_, typename BAND_>
static void gradeprint_k_prism(C_ c, SRC_ src, BAND_ band, uint y, float reach, uint index_) {
    uint w = c[0u];
    uint h = c[1u];
    float sw = float(w);
    float sh = float(h);
    float scale = 1.0f / sqrt(sw * sw + sh * sh);
    float qy = float(y) + 0.5f;
    float fy = (2.0f * qy - sh) * scale;
    float room = qy;
    if (sh - qy < room) {
        room = sh - qy;
    }
    room = room - 1.5f;
    uint at_ = index_;
    uint x = at_;
    float qx = float(x) + 0.5f;
    float fx = (2.0f * qx - sw) * scale;
    float k = (fx * fx + fy * fy) * reach;
    float dx = fx * k;
    float dy = fy * k;
    float near = qx;
    if (sw - qx < near) {
        near = sw - qx;
    }
    near = near - 1.5f;
    float ax = dx;
    if (ax < 0.0f) {
        ax = 0.0f - ax;
    }
    float ay = dy;
    if (ay < 0.0f) {
        ay = 0.0f - ay;
    }
    float u = 1.0f;
    if (near < 1.25f * ax || near < 1.25e-06f) {
        u = near / num_max(ax * 1.25f, 1e-06f);
    }
    if (room < 1.25f * ay || room < 1.25e-06f) {
        float v = room / num_max(ay * 1.25f, 1e-06f);
        if (v < u) {
            u = v;
        }
    }
    if (u > 1.0f) {
        u = 1.0f;
    }
    if (u > 0.0f && k > 0.0f) {
        u = u * u * (3.0f - 2.0f * u);
        dx = dx * u;
        dy = dy * u;
        float r = 0.0f;
        float g = 0.0f;
        float b = 0.0f;
        for (uint i = 0u; i < 8u; i++) {
            float shift = real_of(band[i * 4u]);
            float px = float(x) + shift * dx;
            float py = float(y) + shift * dy;
            uint ix = uint(px);
            uint iy = uint(py);
            float tx = px - float(ix);
            float ty = py - float(iy);
            float e11 = tx * ty;
            float e10 = tx - e11;
            float e01 = ty - e11;
            float e00 = 1.0f - tx - e01;
            uint at = (iy * w + ix) * 3u;
            uint under = at + w * 3u;
            if (i > 0u) {
                r = r + real_of(band[i * 4u + 1u]) * (real_of(src[at]) * e00 + real_of(src[at + 3u]) * e10 + real_of(src[under]) * e01 + real_of(src[under + 3u]) * e11);
            }
            g = g + real_of(band[i * 4u + 2u]) * (real_of(src[at + 1u]) * e00 + real_of(src[at + 4u]) * e10 + real_of(src[under + 1u]) * e01 + real_of(src[under + 4u]) * e11);
            if (i < 5u) {
                b = b + real_of(band[i * 4u + 3u]) * (real_of(src[at + 2u]) * e00 + real_of(src[at + 5u]) * e10 + real_of(src[under + 2u]) * e01 + real_of(src[under + 5u]) * e11);
            }
        }
        uint at = (y * w + x) * 3u;
        c[8u + at] = word_of(r + real_of(src[at]) * real_of(band[1u]));
        c[8u + at + 1u] = word_of(g);
        c[8u + at + 2u] = word_of(b + real_of(src[at + 2u]) * (real_of(band[23u]) + real_of(band[27u]) + real_of(band[31u])));
    }
}

static float gradeprint_capped(float x) {
    if (!(x > 0.0f)) {
        return 0.0f;
    }
    if (x > 262016.0f) {
        return 262016.0f;
    }
    return x;
}

static float gradeprint_passed(float r, float g, float b, float threshold) {
    float m = num_max(r, num_max(g, b));
    if (!(m > threshold)) {
        return 0.0f;
    }
    return (m - threshold) / num_max(m, 1e-06f);
}

static float gradeprint_density(float r0, float g0, float b0, float threshold) {
    float r = gradeprint_capped(r0);
    float g = gradeprint_capped(g0);
    float b = gradeprint_capped(b0);
    return (r * 0.55f + g * 0.35f + b * 0.1f) * gradeprint_passed(r, g, b, threshold);
}

template <typename C_, typename P_, typename STAIN_>
static void gradeprint_k_stain(C_ c, P_ p, STAIN_ stain, uint index_) {
    float raw = real_of(p[gradelook_HAL_THRESHOLD]);
    if (!(raw > 0.0f)) {
        raw = real_of(p[gradelook_THRESHOLD]);
    }
    if (raw <= 1.0f) {
        raw = color_decode(raw);
    }
    uint at_ = index_;
    uint i = at_;
    uint at = 8u + i * 3u;
    float r = real_of(c[at]);
    float g = real_of(c[at + 1u]);
    float b = real_of(c[at + 2u]);
    if (r > raw || g > raw || b > raw) {
        stain[i] = word_of(gradeprint_density(r, g, b, raw));
    }
}

template <typename T_>
static float gradeaperture_ghost(float x, float y, float ax, float ay, float soft, T_ t) {
    float outer = 1.1f + soft;
    float ox = x - 0.21f * ax;
    float oy = y - 0.21f * ay;
    float far = ox * ox + oy * oy;
    if (!(far < outer * outer)) {
        return 0.0f;
    }
    float n = 0.09f * (x * ax + y * ay);
    float qx = x + ax * n;
    float qy = y + ay * n;
    float r = sqrt(qx * qx + qy * qy);
    float z = (r - 0.64f) * (1.0f / (0.36f + soft));
    if (z < 0.0f) {
        z = 0.0f;
    }
    if (z > 1.0f) {
        z = 1.0f;
    }
    float a = (1.0f - z * z * (3.0f - 2.0f * z)) * (0.44f + 0.18f * r);
    z = (r - 0.92f) * (1.0f / soft);
    a = a + 0.36f * gradeaperture_fall(t, z * z);
    z = (sqrt(far) - 0.73f) * (1.0f / (outer - 0.73f));
    if (z < 0.0f) {
        z = 0.0f;
    }
    if (z > 1.0f) {
        z = 1.0f;
    }
    return a * (1.0f - z * z * (3.0f - 2.0f * z));
}

static float gradegrain_corner(uint i, uint j, uint a, uint b, uint c) {
    return grade_noise(i, j, a) * 0.2126f + grade_noise(i, j, b) * 0.7152f + grade_noise(i, j, c) * 0.0722f;
}

static float gradetone_smooth(float low, float high, float x) {
    float t = num_clamp01((x - low) / (high - low));
    return t * t * (3.0f - 2.0f * t);
}

static color_Rgb gradetone_clamped(float r, float g, float b) {
    return color_Rgb{num_clamp01(r), num_clamp01(g), num_clamp01(b)};
}

static color_Rgb gradetone_shadowTint(float w) {
    if (w >= 0.0f) {
        return color_Rgb{1.0f + 0.28f * w, 1.0f + 0.14f * w, num_max(1.0f - 0.42f * w, 0.25f)};
    }
    return color_Rgb{num_max(1.0f + 0.36f * w, 0.25f), 1.0f - 0.1f * w, 1.0f - 0.34f * w};
}

static color_Rgb gradetone_chemistry(color_Rgb c, float warmth, float lift, float shadow) {
    color_Rgb out = c;
    if (warmth != 0.0f) {
        float y = 0.2126f * out.r + 0.7152f * out.g + 0.0722f * out.b;
        float k = gradetone_smooth(0.02f, 0.38f, y) * (1.0f - 0.25f * gradetone_smooth(0.82f, 1.0f, y)) * warmth;
        if (warmth > 0.0f) {
            out = gradetone_clamped(out.r * (1.0f + 0.14f * k), out.g * (1.0f + 0.03f * k), out.b * (1.0f - 0.17f * k));
        } else {
            out = gradetone_clamped(out.r * (1.0f + 0.14f * k), out.g * (1.0f - 0.025f * k), out.b * (1.0f - 0.13f * k));
        }
    }
    if (lift > 0.0f) {
        float y = 0.2126f * out.r + 0.7152f * out.g + 0.0722f * out.b;
        float toe = num_exp(0.0f - y * 16.0f);
        color_Rgb t = gradetone_shadowTint(shadow);
        float add = color_decode(lift) * toe;
        float k = toe * 0.45f;
        out = gradetone_clamped(out.r * (1.0f + (t.r - 1.0f) * k) + t.r * add, out.g * (1.0f + (t.g - 1.0f) * k) + t.g * add, out.b * (1.0f + (t.b - 1.0f) * k) + t.b * add);
    }
    return out;
}

static float gradetone_most(float a, float b, float c) {
    return num_max(a, num_max(b, c));
}

static float gradetone_least(float a, float b, float c) {
    return num_min(a, num_min(b, c));
}

static color_Rgb gradetone_dye(color_Rgb c, float amount) {
    float high = num_max(0.0f, gradetone_most(c.r, c.g, c.b));
    float low = num_max(0.0f, gradetone_least(c.r, c.g, c.b));
    float chroma = 0.0f;
    if (high > 1e-05f) {
        chroma = (high - low) / high;
    }
    float keep = 1.0f / (1.0f + num_max(high - 1.5f, 0.0f) * 0.25f);
    float k = num_max(1.0f - amount * chroma * chroma * keep * 0.72f, 0.35f);
    return color_Rgb{c.r * k, c.g * k, c.b * k};
}

template <typename P_>
static float gradetone_edgeOf(P_ p, float aspect) {
    float edge = grade_falloff(real_of(p[gradelook_VIGNETTE]));
    return edge * 4.0f / (1.0f + aspect * aspect);
}

static float gradetone_hue(float r, float g, float b) {
    float high = gradetone_most(r, g, b);
    float d = high - gradetone_least(r, g, b);
    if (d <= 0.0f) {
        return 0.0f;
    }
    float h = (r - g) / d + 4.0f;
    if (high == g) {
        h = (b - r) / d + 2.0f;
    }
    if (high == r) {
        h = (g - b) / d;
    }
    if (h < 0.0f) {
        return h / 6.0f + 1.0f;
    }
    return h / 6.0f;
}

static float gradetone_triangle(float h) {
    float m = h;
    if (m >= 6.0f) {
        m = m - 6.0f;
    }
    return num_clamp01(num_abs(m - 3.0f) - 1.0f);
}

static float gradetone_luminance2015(float r, float g, float b) {
    return r * 0.210351141f + g * 0.64979777f + b * 0.139851089f;
}

static color_Rgb gradetone_guard(float r, float g, float b) {
    float low = gradetone_least(r, g, b);
    if (low >= 0.0f) {
        return gradetone_clamped(r, g, b);
    }
    float y = gradetone_luminance2015(r, g, b);
    float a = num_clamp01(num_pow(y, 0.08f));
    y = num_mix(2.0f * y - low, y, a);
    float n = gradetone_luminance2015(r - low, g - low, b - low);
    a = num_clamp01(num_pow(n, 0.08f));
    n = num_mix(2.0f * n, n, a);
    float k = 1.0f;
    if (n > y) {
        k = y / num_max(n, 1e-12f);
    }
    return gradetone_clamped((r - low) * k, (g - low) * k, (b - low) * k);
}

static color_Rgb gradetone_ocioView(float before, float r, float g, float b) {
    float x = r;
    float y = g;
    float z = b;
    float high = gradetone_most(r, g, b);
    float low = gradetone_least(r, g, b);
    float d = high - low;
    if (d > 1e-12f && high > 0.0f) {
        float turn = gradetone_hue(r, g, b) - before;
        if (turn > 0.5f) {
            turn = turn - 1.0f;
        } else if (turn < -0.5f) {
            turn = turn + 1.0f;
        }
        float h = before + 0.4f * turn;
        h = (h - num_floor(h)) * 6.0f;
        x = low + gradetone_triangle(h) * d;
        y = low + gradetone_triangle(h + 4.0f) * d;
        z = low + gradetone_triangle(h + 2.0f) * d;
    }
    return gradetone_guard(x * 1.964894029f - y * 0.856007909f - z * 0.10888612f, y * 1.326391892f - x * 0.299309079f - z * 0.027082813f, z * 1.402563846f - x * 0.164356444f - y * 0.238207402f);
}

static float gradetone_ocioCurve(float x) {
    float s = gradetone_CURVE_HIGH;
    if (x < gradetone_PIVOT) {
        s = gradetone_CURVE_LOW;
    }
    float t = num_clamp(2.4f * (x - gradetone_PIVOT) / s, 0.0f, 1000000000000.0f);
    return s * (t / num_pow(1.0f + t * sqrt(t), 2.0f / 3.0f)) + gradetone_CURVE_Y;
}

static float gradetone_ocioChannel(float v, float slope) {
    float x = (num_log2(num_max(v, 1e-10f)) + gradetone_OCIO_OFFSET) / gradetone_SPAN;
    if (slope != 1.0f) {
        x = (x - gradetone_PIVOT) * slope + gradetone_PIVOT;
    }
    float s = gradetone_ocioCurve(num_clamp(x, -10.0f, 10.0f));
    if (s > 0.0f) {
        return num_pow(s, 2.4f);
    }
    return 0.0f;
}

static color_Rgb gradetone_ocio(color_Rgb c, float slope) {
    float r = num_max(c.r, 0.0f);
    float g = num_max(c.g, 0.0f);
    float b = num_max(c.b, 0.0f);
    float x = r * 0.544812996f + g * 0.373796137f + b * 0.081390866f;
    float y = r * 0.140415538f + g * 0.754143246f + b * 0.105441215f;
    float z = r * 0.088811903f + g * 0.178885106f + b * 0.732302991f;
    return gradetone_ocioView(gradetone_hue(x, y, z), gradetone_ocioChannel(x, slope), gradetone_ocioChannel(y, slope), gradetone_ocioChannel(z, slope));
}

static color_Rgb color_mix(color_Rgb a, color_Rgb b, float u) {
    float k = num_clamp01(u);
    return color_Rgb{a.r + (b.r - a.r) * k, a.g + (b.g - a.g) * k, a.b + (b.b - a.b) * k};
}

static color_Rgb gradetone_release(color_Rgb c) {
    float y = 0.2126f * c.r + 0.7152f * c.g + 0.0722f * c.b;
    float dye = 1.04f + 0.1f * (1.0f - y);
    float k = 0.86f + 0.18f * gradetone_smooth(0.024f, 0.405f, y);
    float r = (y + (c.r - y) * dye) * k;
    float g = (y + (c.g - y) * dye) * k;
    float b = (y + (c.b - y) * dye) * k;
    float red = num_clamp01(2.7f * (r - num_max(g, b)));
    float toe = num_exp(0.0f - y * 13.0f);
    r = r * (1.0f + 0.05f * red) * (1.0f - 0.17f * toe) + 0.00118f * toe;
    g = g * (1.0f - 0.22f * red) * (1.0f - 0.035f * toe) + 0.00171f * toe;
    b = b * (1.0f - 0.14f * red) * (1.0f + 0.12f * toe) + 0.0037f * toe;
    float light = gradetone_smooth(0.47f, 0.995f, y);
    return color_Rgb{num_clamp01(r), num_clamp01(g) * (1.0f - 0.024f * light), num_clamp01(b) * (1.0f - 0.097f * light)};
}

static color_Rgb gradetone_printMix(color_Rgb c, float weight) {
    return color_mix(c, gradetone_release(c), weight);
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

// kernel extract: src=buffer out=buffer from=whole w=whole h=whole start=real width=real own=flag redStart=real redWidth=real linear=flag first=whole per=whole size=whole base=whole
kernel void extract(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    gradebloom_k_extract(buffer0, buffer1, words_[0], words_[1], words_[2], (words_[9] + index_ / words_[10]), real_of(words_[3]), real_of(words_[4]), words_[5] != 0u, real_of(words_[6]), real_of(words_[7]), words_[8] != 0u, index_ % words_[10]);
}

// kernel reduce: p=buffer from=whole w=whole h=whole to=whole dw=whole dh=whole
kernel void reduce(device uint *buffer0 [[buffer(0)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    uint own_sum[4];
    gradebloom_k_reduce(buffer0, own_sum, words_[0], words_[1], words_[2], words_[3], words_[4], words_[5], index_);
}

// kernel expand: p=buffer from=whole w=whole h=whole to=whole dw=whole dh=whole light=real red=real stretch=real
kernel void expand(device uint *buffer0 [[buffer(0)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    uint own_sum[4];
    uint own_wing[1];
    gradebloom_k_expand(buffer0, own_sum, own_wing, words_[0], words_[1], words_[2], words_[3], words_[4], words_[5], real_of(words_[6]), real_of(words_[7]), real_of(words_[8]), index_);
}

// kernel glow: p=buffer light=buffer out=buffer linear=flag
kernel void glow(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    gradebloom_k_glow(buffer0, buffer1, buffer2, words_[0] != 0u, index_);
}

// kernel quarter: src=buffer out=buffer from=whole w=whole h=whole start=real width=real own=flag redStart=real redWidth=real linear=flag first=whole per=whole size=whole base=whole
kernel void quarter(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    gradebloom_k_quarter(buffer0, buffer1, words_[0], words_[1], words_[2], (words_[9] + index_ / words_[10]), real_of(words_[3]), real_of(words_[4]), words_[5] != 0u, real_of(words_[6]), real_of(words_[7]), words_[8] != 0u, index_ % words_[10]);
}

// kernel haloCore: light=buffer out=buffer
kernel void haloCore(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    gradebloom_k_haloCore(buffer0, buffer1, index_);
}

// kernel haloOwn: p=buffer light=buffer tail=buffer
kernel void haloOwn(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    gradebloom_k_haloOwn(buffer0, buffer1, buffer2, index_);
}

// kernel haloTail: p=buffer out=buffer tail=buffer
kernel void haloTail(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    gradebloom_k_haloTail(buffer0, buffer1, buffer2, index_);
}

// kernel haloSum: p=buffer out=buffer tail=buffer
kernel void haloSum(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    gradebloom_k_haloSum(buffer0, buffer1, buffer2, index_);
}

// kernel bent: c=buffer light=buffer step=whole k1=real over=real bx=real by=real first=whole per=whole size=whole base=whole
kernel void bent(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    gradebloom_k_bent(buffer0, buffer1, (words_[5] + index_ / words_[6]), words_[0], real_of(words_[1]), real_of(words_[2]), real_of(words_[3]), real_of(words_[4]), index_ % words_[6]);
}

// kernel clean: c=buffer
kernel void clean(device uint *buffer0 [[buffer(0)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    gradefilm_k_clean(buffer0, index_);
}

// kernel units: c=buffer from=whole
kernel void units(device uint *buffer0 [[buffer(0)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    gradefilm_k_units(buffer0, words_[0], index_);
}

// kernel veilRest: c=buffer flare=buffer share=real
kernel void veilRest(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    gradefilm_k_veilRest(buffer0, buffer1, real_of(words_[0]), index_);
}

// kernel lens: c=buffer src=buffer p=buffer rings=buffer k1=real over=real bx=real by=real first=whole per=whole size=whole base=whole
kernel void lens(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], device uint *buffer3 [[buffer(3)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    gradefilm_k_lens(buffer0, buffer1, buffer2, buffer3, (words_[4] + index_ / words_[5]), real_of(words_[0]), real_of(words_[1]), real_of(words_[2]), real_of(words_[3]), index_ % words_[5]);
}

// kernel disperse: c=buffer src=buffer p=buffer first=whole per=whole size=whole base=whole
kernel void disperse(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    gradefilm_k_disperse(buffer0, buffer1, buffer2, (words_[0] + index_ / words_[1]), index_ % words_[1]);
}

// kernel ambient: c=buffer p=buffer across=buffer q=whole first=whole per=whole size=whole base=whole
kernel void ambient(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    gradefilm_k_ambient(buffer0, buffer1, buffer2, (words_[1] + index_ / words_[2]), words_[0], index_ % words_[2]);
}

// kernel falloff: c=buffer amount=real first=whole per=whole size=whole base=whole
kernel void falloff(device uint *buffer0 [[buffer(0)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    gradefilm_k_falloff(buffer0, (words_[1] + index_ / words_[2]), real_of(words_[0]), index_ % words_[2]);
}

// kernel sensor: c=buffer stops=real shoulder=real first=whole per=whole size=whole base=whole
kernel void sensor(device uint *buffer0 [[buffer(0)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    gradefilm_k_sensor(buffer0, (words_[2] + index_ / words_[3]), real_of(words_[0]), real_of(words_[1]), index_ % words_[3]);
}

// kernel over: c=buffer titles=buffer first=whole per=whole size=whole base=whole
kernel void over(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    gradefilm_k_over(buffer0, buffer1, (words_[0] + index_ / words_[1]), index_ % words_[1]);
}

// kernel spikes: c=buffer s=buffer p=buffer star=real k1=real over=real bx=real by=real first=whole per=whole size=whole base=whole
kernel void spikes(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    gradeaperture_k_spikes(buffer0, buffer1, buffer2, (words_[5] + index_ / words_[6]), real_of(words_[0]), real_of(words_[1]), real_of(words_[2]), real_of(words_[3]), real_of(words_[4]), index_ % words_[6]);
}

// kernel glint: c=buffer s=buffer p=buffer t=buffer star=real k1=real over=real bx=real by=real first=whole per=whole size=whole base=whole
kernel void glint(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], device uint *buffer3 [[buffer(3)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    gradeaperture_k_glint(buffer0, buffer1, buffer2, buffer3, (words_[5] + index_ / words_[6]), real_of(words_[0]), real_of(words_[1]), real_of(words_[2]), real_of(words_[3]), real_of(words_[4]), index_ % words_[6]);
}

// kernel wash: c=buffer s=buffer t=buffer veil=real k1=real over=real bx=real by=real first=whole per=whole size=whole base=whole
kernel void wash(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    gradeaperture_k_wash(buffer0, buffer1, buffer2, (words_[5] + index_ / words_[6]), real_of(words_[0]), real_of(words_[1]), real_of(words_[2]), real_of(words_[3]), real_of(words_[4]), index_ % words_[6]);
}

// kernel prism: c=buffer src=buffer band=buffer reach=real first=whole per=whole size=whole base=whole
kernel void prism(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    gradeprint_k_prism(buffer0, buffer1, buffer2, (words_[1] + index_ / words_[2]), real_of(words_[0]), index_ % words_[2]);
}

// kernel stain: c=buffer p=buffer stain=buffer
kernel void stain(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    gradeprint_k_stain(buffer0, buffer1, buffer2, index_);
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

// kernel across: src=buffer out=buffer t=buffer from=whole w=whole to=whole dw=whole n=whole list=whole share=real
kernel void across(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    solve_across(buffer0, buffer1, buffer2, words_[0], words_[1], words_[2], words_[3], words_[4], words_[5], real_of(words_[6]), index_);
}

// kernel along: src=buffer out=buffer t=buffer from=whole w=whole to=whole list=whole
kernel void along(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    solve_along(buffer0, buffer1, buffer2, words_[0], words_[1], words_[2], words_[3], index_);
}

// kernel padded: c=buffer p=buffer
kernel void padded(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    solve_padded(buffer0, buffer1, index_);
}

// kernel dim: c=buffer at=whole by=real
kernel void dim(device uint *buffer0 [[buffer(0)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    solve_dim(buffer0, words_[0], real_of(words_[1]), index_);
}

// kernel tone: c=buffer p=buffer gain=real
kernel void tone(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    solve_tone(buffer0, buffer1, real_of(words_[0]), index_);
}

// kernel finish: c=buffer p=buffer t=buffer over=buffer seed=whole plate=whole titles=whole dyed=whole last=whole
kernel void finish(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], device uint *buffer3 [[buffer(3)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    solve_finish(buffer0, buffer1, buffer2, buffer3, words_[0], words_[1], words_[2], words_[3], words_[4], index_);
}

// kernel comb: src=buffer out=buffer w=whole h=whole dx=real dy=real own=real near=real far=real
kernel void comb(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    solve_comb(buffer0, buffer1, words_[0], words_[1], real_of(words_[2]), real_of(words_[3]), real_of(words_[4]), real_of(words_[5]), real_of(words_[6]), index_);
}

// kernel gather: src=buffer out=buffer at=whole
kernel void gather(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    solve_gather(buffer0, buffer1, words_[0], index_);
}

// kernel meter: c=buffer stars=buffer energy=buffer sums=buffer stellar=whole
kernel void meter(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], device uint *buffer3 [[buffer(3)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    solve_meter(buffer0, buffer1, buffer2, buffer3, words_[0], index_, total_);
}

// kernel meterWide: c=buffer stars=buffer sums=buffer stellar=whole
kernel void meterWide(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    solve_meterWide(buffer0, buffer1, buffer2, held_, words_[0], index_);
}

// kernel meterDone: s=buffer k1080=real stock=real stellar=whole
kernel void meterDone(device uint *buffer0 [[buffer(0)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    solve_meterDone(buffer0, held_, real_of(words_[0]), real_of(words_[1]), words_[2]);
}

// kernel ghosts: c=buffer s=buffer g=buffer coat=real k1=real over=real bx=real by=real
kernel void ghosts(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    solve_ghosts(buffer0, buffer1, buffer2, real_of(words_[0]), real_of(words_[1]), real_of(words_[2]), real_of(words_[3]), real_of(words_[4]), index_);
}

// kernel layer: c=buffer soft=buffer at=whole lw=whole lh=whole red=real green=real blue=real
kernel void layer(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    solve_layer(buffer0, buffer1, words_[0], words_[1], words_[2], real_of(words_[3]), real_of(words_[4]), real_of(words_[5]), index_);
}

// kernel bright: c=buffer out=buffer threshold=real
kernel void bright(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    solve_bright(buffer0, buffer1, real_of(words_[0]), index_, total_);
}

// kernel shine: c=buffer a=buffer channel=whole k=real
kernel void shine(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    solve_shine(buffer0, buffer1, words_[0], real_of(words_[1]), index_);
}
