// Made by solve.py from solve_core.metal, solve_effect_core.metal, solve_effect_lens_core.metal and the
// packages below. Do not edit: change those and run it again.
// from 2fa2f2ed0479dc34fbe8bda9646731e1917adc92: color effect fluid layer num solve vec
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

constant uint color_CUBE_HEADER = 16u;
constant uint effect_HX = 0x9e3779b1u;
constant uint effect_HY = 0x85ebca77u;
constant uint effect_HZ = 0xc2b2ae3du;
constant uint effect_LOW32 = 0xffffffffu;
constant uint effect_QUAD = 17u;
constant uint effect_SECOND_FIELD = 0x68bc21ebu;
constant uint effect_TILE = 16u;
constant float effect_TOP = 65504.0f;
constant uint effect_WRAP_TILE = 32u;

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

struct color_Step {
    uint i;
    float t;
};

struct color_Rgb {
    float r;
    float g;
    float b;
};

template <typename P_>
static void effect_k_invert(P_ p, uint from, uint index_) {
    uint i = from;
    uint at_ = index_;
    i = i + index_ * 4u;
    uint x = at_;
    float a = real_of(p[i + 3u]);
    for (uint l = 0u; l < 3u; l++) {
        float v = a - real_of(p[i + l]);
        if (v < 0.0f) {
            v = 0.0f;
        }
        p[i + l] = word_of(v);
    }
}

static float effect_smooth(float d, float width) {
    if (width == 0.0f) {
        if (d > 0.0f) {
            return 1.0f;
        }
        return 0.0f;
    }
    float x = d / width;
    if (!(x > 0.0f)) {
        return 0.0f;
    }
    if (x >= 1.0f) {
        return 1.0f;
    }
    return x * x * (3.0f - 2.0f * x);
}

static float effect_roomFor(float v, float y, float a) {
    if (v < 0.0f) {
        return y / (y - v);
    }
    if (v > a) {
        return (a - y) / (v - y);
    }
    return 1.0f;
}

template <typename P_, typename R_>
static void effect_k_chroma(P_ p, R_ r, uint from, uint index_) {
    float total = num_max(1.0f / 255.0f, real_of(r[1u]) + real_of(r[2u]) + real_of(r[3u]));
    float sx = (real_of(r[1u]) - real_of(r[2u])) / total;
    float sy = (real_of(r[2u]) - real_of(r[3u])) / total;
    float sz = (real_of(r[3u]) - real_of(r[1u])) / total;
    float ax = sx - sz;
    float ay = sy - sx;
    float az = sz - sy;
    float size = num_max(1e-06f, sqrt(ax * ax + ay * ay + az * az));
    ax = ax / size;
    ay = ay / size;
    az = az / size;
    float bx = (ay - az) / 3.0f;
    float by = (az - ax) / 3.0f;
    float bz = (ax - ay) / 3.0f;
    float grey = ax * 0.2126f + ay * 0.7152f + az * 0.0722f;
    float tolerance = real_of(r[4u]);
    float feather = real_of(r[5u]);
    float spill = real_of(r[6u]);
    float strength = real_of(r[7u]);
    bool show = r[8u] != 0u;
    uint i = from;
    uint at_ = index_;
    i = i + index_ * 4u;
    uint x = at_;
    float a = real_of(p[i + 3u]);
    float cr = real_of(p[i]);
    float cg = real_of(p[i + 1u]);
    float cb = real_of(p[i + 2u]);
    if (!(cr > 0.0f)) {
        cr = 0.0f;
    }
    if (!(cg > 0.0f)) {
        cg = 0.0f;
    }
    if (!(cb > 0.0f)) {
        cb = 0.0f;
    }
    if (cr > a) {
        cr = a;
    }
    if (cg > a) {
        cg = a;
    }
    if (cb > a) {
        cb = a;
    }
    float sum = cr + cg + cb;
    if (sum < a / 255.0f) {
        sum = a / 255.0f;
    }
    if (sum < 1e-12f) {
        sum = 1e-12f;
    }
    float dx = (cr - cg) / sum - sx;
    float dy = (cg - cb) / sum - sy;
    float dz = (cb - cr) / sum - sz;
    float d = sqrt((dx * dx + dy * dy + dz * dz) / 6.0f);
    if (d > 1.0f) {
        d = 1.0f;
    }
    float keep = 1.0f - strength * (1.0f - effect_smooth(d - tolerance, feather));
    float excess = cr * ax + cg * ay + cb * az - num_abs(cr * bx + cg * by + cb * bz);
    if (excess > 0.0f && spill > 0.0f) {
        float y = cr * 0.2126f + cg * 0.7152f + cb * 0.0722f;
        float nr = cr - excess * (ax - grey);
        float ng = cg - excess * (ay - grey);
        float nb = cb - excess * (az - grey);
        float fit = num_min(num_min(effect_roomFor(nr, y, a), effect_roomFor(ng, y, a)), effect_roomFor(nb, y, a));
        float k = spill * strength;
        cr = cr + (y + (nr - y) * fit - cr) * k;
        cg = cg + (y + (ng - y) * fit - cg) * k;
        cb = cb + (y + (nb - y) * fit - cb) * k;
    }
    a = a * keep;
    if (show) {
        p[i] = word_of(a);
        p[i + 1u] = word_of(a);
        p[i + 2u] = word_of(a);
        p[i + 3u] = word_of(1.0f);
    } else {
        p[i] = word_of(cr * keep);
        p[i + 1u] = word_of(cg * keep);
        p[i + 2u] = word_of(cb * keep);
        p[i + 3u] = word_of(a);
    }
}

template <typename P_>
static void effect_k_luma(P_ p, uint from, float level, float tolerance, float feather, float strength, bool show, uint index_) {
    uint i = from;
    uint at_ = index_;
    i = i + index_ * 4u;
    uint x = at_;
    float a = real_of(p[i + 3u]);
    for (uint l = 0u; l < 3u; l++) {
        float v = real_of(p[i + l]);
        if (!(v > 0.0f)) {
            v = 0.0f;
        }
        if (v > a) {
            v = a;
        }
        p[i + l] = word_of(v);
    }
    float light = real_of(p[i]) * 0.2126f + real_of(p[i + 1u]) * 0.7152f + real_of(p[i + 2u]) * 0.0722f;
    float y = light;
    if (a != 1.0f) {
        y = light / num_max(a, 1e-12f);
    }
    if (y > 1.0f) {
        y = 1.0f;
    }
    float d = y - level;
    if (d < 0.0f) {
        d = 0.0f - d;
    }
    d = d - tolerance;
    float keep = 1.0f;
    if (!(d >= feather) || !(d > 0.0f)) {
        keep = 1.0f - strength * (1.0f - effect_smooth(d, feather));
    }
    if (show) {
        for (uint l = 0u; l < 3u; l++) {
            p[i + l] = word_of(a * keep);
        }
        p[i + 3u] = word_of(1.0f);
    } else if (keep != 1.0f) {
        for (uint l = 0u; l < 4u; l++) {
            p[i + l] = word_of(real_of(p[i + l]) * keep);
        }
    }
}

static float effect_fall(float d, float width, float least) {
    if (width > 0.0f) {
        return 1.0f - effect_smooth(d, width);
    }
    if (d <= least) {
        return 1.0f;
    }
    return 0.0f;
}

static float effect_wheelAt(float h) {
    float t = h;
    if (t < 0.0f) {
        t = t + 6.0f;
    }
    if (t >= 6.0f) {
        t = t - 6.0f;
    }
    if (t >= 6.0f) {
        t = t - 6.0f;
    }
    float d = num_abs(t - 3.0f) - 1.0f;
    if (d < 0.0f) {
        d = 0.0f;
    }
    if (d > 1.0f) {
        d = 1.0f;
    }
    return 2.0f * d - 1.0f;
}

template <typename P_, typename S_>
static void effect_k_select(P_ p, S_ s, uint from, float mix, uint index_) {
    float centre = real_of(s[1u]);
    float radius = real_of(s[2u]);
    float feather = real_of(s[3u]);
    float satLow = real_of(s[4u]);
    float satHigh = real_of(s[5u]);
    float satFeather = real_of(s[6u]);
    float lowFeather = num_min(satLow, satFeather);
    float low = real_of(s[7u]);
    float high = real_of(s[8u]);
    float lightFeather = real_of(s[9u]);
    float turn = real_of(s[10u]);
    float vivid = real_of(s[11u]);
    float gain = real_of(s[12u]);
    bool turned = (turn != 0.0f) || (vivid != 1.0f);
    uint i = from;
    uint at_ = index_;
    i = i + index_ * 4u;
    uint x = at_;
    float a = real_of(p[i + 3u]);
    if (a > 0.0f) {
        float r = real_of(p[i]);
        float g = real_of(p[i + 1u]);
        float b = real_of(p[i + 2u]);
        float least = 0.0f;
        if (r < least) {
            least = r;
        }
        if (g < least) {
            least = g;
        }
        if (b < least) {
            least = b;
        }
        float y = r * 0.2126f + g * 0.7152f + b * 0.0722f;
        float vr = sqrt(r - least);
        float vg = sqrt(g - least);
        float vb = sqrt(b - least);
        float top = vr;
        if (vg > top) {
            top = vg;
        }
        if (vb > top) {
            top = vb;
        }
        float bottom = vr;
        if (vg < bottom) {
            bottom = vg;
        }
        if (vb < bottom) {
            bottom = vb;
        }
        float range = top - bottom;
        float mask = 0.0f;
        float hue = 0.0f;
        float sat = 0.0f;
        if (range > top * 1e-06f && y > 0.0f) {
            sat = range / (top + bottom);
            if (sat > 1.0f) {
                sat = 1.0f;
            }
            if (top == vr) {
                hue = (vg - vb) / range;
            } else if (top == vg) {
                hue = 2.0f + (vb - vr) / range;
            } else {
                hue = 4.0f + (vr - vg) / range;
            }
            float d = 60.0f * hue - centre;
            if (d > 180.0f) {
                d = d - 360.0f;
            }
            if (d < -180.0f) {
                d = d + 360.0f;
            }
            if (d > 180.0f) {
                d = d - 360.0f;
            }
            if (d < 0.0f) {
                d = 0.0f - d;
            }
            d = d - radius;
            if (d < feather || d <= 0.0001f) {
                mask = effect_fall(d, feather, 0.0001f) * effect_fall(satLow - sat, lowFeather, 1e-06f) * effect_fall(sat - satHigh, satFeather, 1e-06f);
            }
            if (mask > 0.0f && (low > -24.0f || high < 24.0f)) {
                float ev = num_log2(num_max(1e-20f, y / (0.18f * a)));
                if (low > -24.0f) {
                    mask = mask * effect_fall(low - ev, lightFeather, 1e-05f);
                }
                if (high < 24.0f) {
                    mask = mask * effect_fall(ev - high, lightFeather, 1e-05f);
                }
            }
        }
        if (s[13u] != 0u) {
            mask = 1.0f - mask;
        }
        if (s[14u] != 0u) {
            for (uint l = 0u; l < 3u; l++) {
                p[i + l] = word_of(mask * a);
            }
        } else if (mask > 0.0f) {
            float wr = r;
            float wg = g;
            float wb = b;
            if (sat > 0.0f && turned) {
                float k = sat * vivid;
                if (k > 1.0f) {
                    k = 1.0f;
                }
                vr = 1.0f + k * effect_wheelAt(hue + turn);
                vg = 1.0f + k * effect_wheelAt(hue + turn + 4.0f);
                vb = 1.0f + k * effect_wheelAt(hue + turn + 2.0f);
                vr = vr * vr;
                vg = vg * vg;
                vb = vb * vb;
                float f = (y - least) / (vr * 0.2126f + vg * 0.7152f + vb * 0.0722f);
                wr = least + vr * f;
                wg = least + vg * f;
                wb = least + vb * f;
            }
            float m = mask * mix;
            float most = a * effect_TOP;
            p[i] = word_of(r * (1.0f - m) + m * num_clamp(wr * gain, 0.0f - most, most));
            p[i + 1u] = word_of(g * (1.0f - m) + m * num_clamp(wg * gain, 0.0f - most, most));
            p[i + 2u] = word_of(b * (1.0f - m) + m * num_clamp(wb * gain, 0.0f - most, most));
        }
    } else {
        for (uint l = 0u; l < 4u; l++) {
            p[i + l] = 0u;
        }
    }
}

static float color_knee() {
    return 0.00313066844250063f;
}

template <typename LUT_>
static color_Step color_gridStep(LUT_ lut, uint axis, float x) {
    float low = real_of(lut[3u + axis]);
    if (!(x > low)) {
        return color_Step{0u, 0.0f};
    }
    uint last = lut[0u] - 2u;
    if (x >= real_of(lut[6u + axis])) {
        return color_Step{last, 1.0f};
    }
    float p = (x - low) * real_of(lut[9u + axis]);
    uint i = uint(p);
    if (i > last) {
        i = last;
    }
    float t = p - float(i);
    if (t > 1.0f) {
        t = 1.0f;
    }
    return color_Step{i, t};
}

template <typename LUT_>
static float color_lerpAt(LUT_ lut, uint a, uint b, float t) {
    return (1.0f - t) * real_of(lut[a]) + t * real_of(lut[b]);
}

template <typename LUT_>
static float color_trilinear(LUT_ lut, uint at, uint dy, uint dz, float r, float g, float b) {
    float low = (1.0f - g) * color_lerpAt(lut, at, at + 3u, r) + g * color_lerpAt(lut, at + dy, at + dy + 3u, r);
    float high = (1.0f - g) * color_lerpAt(lut, at + dz, at + dz + 3u, r) + g * color_lerpAt(lut, at + dy + dz, at + dy + dz + 3u, r);
    return (1.0f - b) * low + b * high;
}

template <typename LUT_>
static color_Rgb color_sampleCube(LUT_ lut, color_Rgb c, uint mode) {
    color_Step r = color_gridStep(lut, 0u, c.r);
    color_Step g = color_gridStep(lut, 1u, c.g);
    color_Step b = color_gridStep(lut, 2u, c.b);
    if (lut[1u] == 0u) {
        uint x = color_CUBE_HEADER + 3u * r.i;
        uint y = color_CUBE_HEADER + 3u * g.i + 1u;
        uint z = color_CUBE_HEADER + 3u * b.i + 2u;
        return color_Rgb{color_lerpAt(lut, x, x + 3u, r.t), color_lerpAt(lut, y, y + 3u, g.t), color_lerpAt(lut, z, z + 3u, b.t)};
    }
    uint dy = 3u * lut[0u];
    uint dz = dy * lut[0u];
    uint at = color_CUBE_HEADER + 3u * r.i + dy * g.i + dz * b.i;
    if (mode == 0u) {
        return color_Rgb{color_trilinear(lut, at, dy, dz, r.t, g.t, b.t), color_trilinear(lut, at + 1u, dy, dz, r.t, g.t, b.t), color_trilinear(lut, at + 2u, dy, dz, r.t, g.t, b.t)};
    }
    uint one = 3u;
    uint two = 3u + dy;
    float high = r.t;
    float middle = g.t;
    float low = b.t;
    if (r.t >= g.t) {
        if (b.t > g.t) {
            middle = b.t;
            low = g.t;
            two = 3u + dz;
            if (b.t > r.t) {
                high = b.t;
                middle = r.t;
                one = dz;
            }
        }
    } else {
        one = dy;
        high = g.t;
        middle = r.t;
        if (b.t > r.t) {
            middle = b.t;
            low = r.t;
            two = dy + dz;
            if (b.t > g.t) {
                high = b.t;
                middle = g.t;
                one = dz;
            }
        }
    }
    uint far = 3u + dy + dz;
    float u = 1.0f - high;
    float v = high - middle;
    float w = middle - low;
    return color_Rgb{u * real_of(lut[at]) + v * real_of(lut[at + one]) + w * real_of(lut[at + two]) + low * real_of(lut[at + far]), u * real_of(lut[at + 1u]) + v * real_of(lut[at + one + 1u]) + w * real_of(lut[at + two + 1u]) + low * real_of(lut[at + far + 1u]), u * real_of(lut[at + 2u]) + v * real_of(lut[at + one + 2u]) + w * real_of(lut[at + two + 2u]) + low * real_of(lut[at + far + 2u])};
}

template <typename QUAD_>
static float effect_along(QUAD_ quad, uint i, uint l) {
    return real_of(quad[(i | 1u) * effect_QUAD + l]) - real_of(quad[i / 2u * 2u * effect_QUAD + l]);
}

static float effect_cornerArea(float x0, float x1, float y0, float y1, float cx, float cy, float r) {
    float step = (y1 - y0) / 16.0f;
    float sum = 0.0f;
    for (uint i = 0u; i < 16u; i++) {
        float y = num_max(0.0f, num_abs(y0 + (float(i) + 0.5f) * step) - cy);
        float x = cx + sqrt(num_max(0.0f, (r - y) * (r + y)));
        sum = sum + num_max(0.0f, num_min(x1, x) - num_max(x0, 0.0f - x));
    }
    return sum * step;
}

static float effect_boxCover(float x, float y, float w, float h, float r) {
    float x0 = num_max(0.0f - w, x - 0.5f);
    float x1 = num_min(w, x + 0.5f);
    float y0 = num_max(0.0f - h, y - 0.5f);
    float y1 = num_min(h, y + 0.5f);
    if (x1 <= x0 || y1 <= y0) {
        return 0.0f;
    }
    float whole = (x1 - x0) * (y1 - y0);
    float dx = num_abs(x) - w + r;
    float dy = num_abs(y) - h + r;
    if ((r == 0.0f) || dx <= -0.5f || dy <= -0.5f) {
        return whole;
    }
    float px = num_max(0.0f, dx);
    float py = num_max(0.0f, dy);
    float d = sqrt(px * px + py * py) - r;
    if (d < -0.708f) {
        return whole;
    }
    if (d > 0.708f) {
        return 0.0f;
    }
    if (dy > dx) {
        return num_min(whole, effect_cornerArea(y0, y1, x0, x1, h - r, w - r, r));
    }
    return num_min(whole, effect_cornerArea(x0, x1, y0, y1, w - r, h - r, r));
}

static float effect_boxDistance(float x, float y, float w, float h, float r) {
    float dx = num_abs(x) - w + r;
    float dy = num_abs(y) - h + r;
    if (dx > 0.0f && dy > 0.0f) {
        return sqrt(dx * dx + dy * dy) - r;
    }
    if (dx > dy) {
        return dx - r;
    }
    return dy - r;
}

static uint effect_pcg(uint n) {
    uint v = (n * 747796405u + 2891336453u) & effect_LOW32;
    uint u = ((v >> (v >> 28u) + 4u) ^ v) * 277803737u & effect_LOW32;
    return (u >> 22u) ^ u;
}

static float effect_columnAt(uint seed, uint h, float ty, float tz) {
    float a = float(effect_pcg(seed ^ (h & effect_LOW32)) >> 8u);
    float b = float(effect_pcg(seed ^ (h + effect_HY & effect_LOW32)) >> 8u);
    float v = a + (b - a) * ty;
    if (tz > 0.0f) {
        a = float(effect_pcg(seed ^ (h + effect_HZ & effect_LOW32)) >> 8u);
        b = float(effect_pcg(seed ^ (h + effect_HZ + effect_HY & effect_LOW32)) >> 8u);
        v = v + (a + (b - a) * ty - v) * tz;
    }
    return v * 1.1920928955078125e-07f - 1.0f;
}

template <typename GRIDS_>
static float effect_fieldMix(GRIDS_ grids, uint at, uint step, uint row, float s, float t) {
    float top = real_of(grids[at]) * (1.0f - s) + real_of(grids[at + step]) * s;
    float low = real_of(grids[at + row]) * (1.0f - s) + real_of(grids[at + row + step]) * s;
    return top * (1.0f - t) + low * t;
}

template <typename GRIDS_, typename K_>
static float effect_detail(GRIDS_ grids, K_ k, float u, float v, uint l) {
    uint n = k[2u];
    float x = num_clamp01(u) * float(n - 1u);
    float y = num_clamp01(v) * float(n - 1u);
    uint i = uint(x);
    uint j = uint(y);
    if (i > n - 2u) {
        i = n - 2u;
    }
    if (j > n - 2u) {
        j = n - 2u;
    }
    float s = x - float(i);
    float t = y - float(j);
    uint at = (j * n + i) * 6u + l;
    float a = effect_fieldMix(grids, k[0u] + at, 6u, 6u * n, s, t);
    if (k[1u] == k[0u]) {
        return a;
    }
    return a + (effect_fieldMix(grids, k[1u] + at, 6u, 6u * n, s, t) - a) * real_of(k[4u]);
}

template <typename QUAD_>
static float effect_down(QUAD_ quad, uint i, uint l) {
    return real_of(quad[(i | 2u) * effect_QUAD + l]) - real_of(quad[i % 2u * effect_QUAD + l]);
}

static float effect_ellipseDistance(float x, float y, float w, float h, float reach) {
    if (w == h) {
        return sqrt(x * x + y * y) - w;
    }
    float a = w;
    float b = h;
    float px = num_abs(x);
    float py = num_abs(y);
    if (w < h) {
        a = h;
        b = w;
        px = num_abs(y);
        py = num_abs(x);
    }
    float s = px * (b / a);
    float near = sqrt(s * s + py * py) - b;
    if (num_abs(near) >= reach) {
        return near;
    }
    float k = (a - b) * (a + b);
    float l = a * px - k;
    float u = a * px + k;
    float v = b * py;
    float left = 0.0f;
    float right = 1.0f;
    for (uint i = 0u; i < 30u; i++) {
        float t = (left + right) * 0.5f;
        if (2.0f * t * (l + t * t * u) < v * (1.0f - t * t * t * t)) {
            left = t;
        } else {
            right = t;
        }
    }
    float t = (left + right) * 0.5f;
    float dx = px - a * (1.0f - t * t) / (1.0f + t * t);
    float dy = py - 2.0f * b * t / (1.0f + t * t);
    float d = sqrt(dx * dx + dy * dy);
    if (near < 0.0f) {
        return 0.0f - d;
    }
    return d;
}

template <typename QUAD_>
static float effect_footprint(QUAD_ quad, uint i) {
    float a = effect_along(quad, i, 0u);
    float b = effect_along(quad, i, 1u);
    float c = effect_down(quad, i, 0u);
    float d = effect_down(quad, i, 1u);
    return sqrt(num_max(a * a + b * b, c * c + d * d));
}

template <typename GRIDS_>
static float effect_pairMix(GRIDS_ grids, uint at, uint row, float s, float t, bool light) {
    float sum = 0.0f;
    for (uint i = 0u; i < 4u; i++) {
        uint pair = uint(real_of(grids[at + i % 2u + i / 2u * row]));
        float x = (float(pair & 65535u) - 16384.0f) / 32768.0f;
        if (light) {
            float root = float(pair >> 16u) / 192.0f;
            x = root * root;
        }
        if (i % 2u == 0u) {
            x = x * (1.0f - s);
        } else {
            x = x * s;
        }
        if (i < 2u) {
            x = x * (1.0f - t);
        } else {
            x = x * t;
        }
        sum = sum + x;
    }
    return sum;
}

template <typename GRIDS_, typename K_>
static float effect_dense(GRIDS_ grids, K_ k, float u, float v, bool light) {
    uint n = k[3u];
    float x = num_clamp01(u) * float(n - 1u);
    float y = num_clamp01(v) * float(n - 1u);
    uint i = uint(x);
    uint j = uint(y);
    if (i > n - 2u) {
        i = n - 2u;
    }
    if (j > n - 2u) {
        j = n - 2u;
    }
    float s = x - float(i);
    float t = y - float(j);
    uint at = 6u * k[2u] * k[2u] + j * n + i;
    float a = effect_pairMix(grids, k[0u] + at, n, s, t, light);
    if (k[1u] == k[0u]) {
        return a;
    }
    return a + (effect_pairMix(grids, k[1u] + at, n, s, t, light) - a) * real_of(k[4u]);
}

template <typename OUT_, typename SRC_>
static void effect_addTexel(OUT_ out, uint to, SRC_ src, float x, float y, float k) {
    if (!(((x >= 0.0f && y >= 0.0f) && x < float(src[0u])) && y < float(src[1u]))) {
        return;
    }
    uint from = 8u + (uint(y) * src[0u] + uint(x)) * 4u;
    for (uint l = 0u; l < 4u; l++) {
        out[to + l] = word_of(real_of(out[to + l]) + real_of(src[from + l]) * k);
    }
}

template <typename OUT_, typename SRC_>
static void effect_addSample(OUT_ out, uint to, SRC_ src, float x, float y, float k) {
    if (!(x > -1.0f && y > -1.0f)) {
        return;
    }
    uint w = src[0u];
    uint h = src[1u];
    if (!(x < float(w) && y < float(h))) {
        return;
    }
    if (x >= 0.0f && y >= 0.0f) {
        uint i = uint(x);
        uint j = uint(y);
        if (i + 1u < w && j + 1u < h) {
            float a = x - float(i);
            float b = y - float(j);
            uint n = 8u + (j * w + i) * 4u;
            uint s = n + w * 4u;
            float wb = a * b * k;
            float wa = b * k - wb;
            float tb = a * k - wb;
            float ta = k - a * k - wa;
            out[to] = word_of(real_of(out[to]) + real_of(src[n]) * ta + real_of(src[n + 4u]) * tb + real_of(src[s]) * wa + real_of(src[s + 4u]) * wb);
            out[to + 1u] = word_of(real_of(out[to + 1u]) + real_of(src[n + 1u]) * ta + real_of(src[n + 5u]) * tb + real_of(src[s + 1u]) * wa + real_of(src[s + 5u]) * wb);
            out[to + 2u] = word_of(real_of(out[to + 2u]) + real_of(src[n + 2u]) * ta + real_of(src[n + 6u]) * tb + real_of(src[s + 2u]) * wa + real_of(src[s + 6u]) * wb);
            out[to + 3u] = word_of(real_of(out[to + 3u]) + real_of(src[n + 3u]) * ta + real_of(src[n + 7u]) * tb + real_of(src[s + 3u]) * wa + real_of(src[s + 7u]) * wb);
            return;
        }
    }
    float i = num_floor(x);
    float j = num_floor(y);
    float a = x - i;
    float b = y - j;
    effect_addTexel(out, to, src, i, j, (1.0f - a) * (1.0f - b) * k);
    effect_addTexel(out, to, src, i + 1.0f, j, a * (1.0f - b) * k);
    effect_addTexel(out, to, src, i, j + 1.0f, (1.0f - a) * b * k);
    effect_addTexel(out, to, src, i + 1.0f, j + 1.0f, a * b * k);
}

template <typename P_, typename SRC_, typename R_>
static void effect_clothTap(P_ p, uint to, SRC_ src, R_ r, float x, float y, float k) {
    float left = real_of(r[4u]) - 0.5f;
    float top = real_of(r[5u]) - 0.5f;
    float w = real_of(r[6u]);
    float h = real_of(r[7u]);
    float x0 = num_clamp(left + num_min(0.5f, 0.5f * w), 0.0f, float(src[0u] - 1u));
    float x1 = num_clamp(left + w - 0.5f, x0, float(src[0u] - 1u));
    float y0 = num_clamp(top + num_min(0.5f, 0.5f * h), 0.0f, float(src[1u] - 1u));
    float y1 = num_clamp(top + h - 0.5f, y0, float(src[1u] - 1u));
    effect_addSample(p, to, src, num_clamp(x, x0, x1), num_clamp(y, y0, y1), k);
}

template <typename SCRATCH_, typename SRC_, typename R_>
far_call static float effect_artAlpha(SCRATCH_ scratch, SRC_ src, R_ r, float x, float y) {
    for (uint l = 0u; l < 4u; l++) {
        scratch[l] = 0u;
    }
    effect_clothTap(scratch, 0u, src, r, x, y, 1.0f);
    return real_of(scratch[3u]);
}

template <typename GRIDS_, typename K_>
far_call static float effect_fabricField(GRIDS_ grids, K_ k, float u, float v, bool heightOnly) {
    float relief = real_of(k[9u]);
    float light = 0.0f;
    if (!heightOnly) {
        light = effect_detail(grids, k, u, v, 2u) / 4096.0f;
        if (relief == 0.0f) {
            return light;
        }
    }
    float z = effect_detail(grids, k, u, v, 5u) / 32768.0f * float(k[2u] - 1u) * 0.5f;
    if (heightOnly) {
        return z;
    }
    return light + (z - light) * relief;
}

template <typename GRIDS_, typename K_>
far_call static float effect_fabricSlope(GRIDS_ grids, K_ k, float u, float v, bool vertical, float fine) {
    float d = 1.0f / float(k[2u] - 1u);
    float e = 1.0f / float(k[3u] - 1u);
    float du = d;
    float dv = 0.0f;
    float eu = e;
    float ev = 0.0f;
    if (vertical) {
        du = 0.0f;
        dv = d;
        eu = 0.0f;
        ev = e;
    }
    float slope = effect_fabricField(grids, k, u - du, v - dv, false) - effect_fabricField(grids, k, u + du, v + dv, false);
    if (fine > 0.0f) {
        float coarse = effect_fabricField(grids, k, u - du, v - dv, true) - effect_fabricField(grids, k, u + du, v + dv, true);
        float sharp = 0.5f * float(k[3u] - 1u) * (effect_dense(grids, k, u - eu, v - ev, false) - effect_dense(grids, k, u + eu, v + ev, false));
        slope = slope + fine * (sharp - coarse);
    }
    return slope;
}

static float effect_hyperbolic(float x) {
    if (x > 20.0f) {
        return 1.0f;
    }
    if (x < -20.0f) {
        return -1.0f;
    }
    float e = num_exp(2.0f * x);
    return (e - 1.0f) / (e + 1.0f);
}

template <typename QUAD_, typename SCRATCH_, typename SRC_, typename R_, typename GRIDS_, typename K_>
static void effect_fabricQuad(QUAD_ quad, SCRATCH_ scratch, SRC_ src, R_ r, GRIDS_ grids, K_ k) {
    uint kind = uint(real_of(k[10u]));
    if (real_of(k[11u]) == 0.0f) {
        kind = 0u;
    }
    float scale = real_of(k[14u]);
    float keyX = real_of(k[12u]);
    float keyY = real_of(k[13u]);
    float w = real_of(r[6u]);
    float h = real_of(r[7u]);
    float long_ = num_max(w, h);
    for (uint i = 0u; i < 4u; i++) {
        uint o = i * effect_QUAD;
        float u = real_of(quad[o]);
        float v = real_of(quad[o + 1u]);
        float light = effect_detail(grids, k, u, v, 2u) / 4096.0f;
        float sheen = effect_detail(grids, k, u, v, 3u) / 4096.0f;
        float wide = effect_footprint(quad, i) * float(k[3u] - 1u);
        float near = effect_smooth(wide - 0.65f, 0.85f);
        float gain = effect_dense(grids, k, u, v, true);
        gain = gain + (light - gain) * near;
        sheen = sheen * num_min(1.0f, gain / num_max(light, 0.001f));
        float s = u + effect_detail(grids, k, u, v, 0u) / 32768.0f * real_of(k[5u]);
        float t = v + effect_detail(grids, k, u, v, 1u) / 32768.0f * real_of(k[5u]);
        quad[o + 3u] = word_of(s - u);
        quad[o + 4u] = word_of(t - v);
        quad[o + 5u] = word_of(gain);
        quad[o + 6u] = word_of(sheen);
        quad[o + 7u] = word_of(effect_detail(grids, k, u, v, 4u) / 4096.0f);
        quad[o + 8u] = word_of(s);
        quad[o + 9u] = word_of(t);
        if (kind > 0u) {
            float x = real_of(r[4u]) - 0.5f + s * w;
            float y = real_of(r[5u]) - 0.5f + t * h;
            float radius = num_max(0.85f, long_ * scale * 0.0037f);
            float rimX = effect_artAlpha(scratch, src, r, x - radius, y) - effect_artAlpha(scratch, src, r, x + radius, y);
            float rimY = effect_artAlpha(scratch, src, r, x, y - radius) - effect_artAlpha(scratch, src, r, x, y + radius);
            float lip = num_clamp(keyX * rimX + keyY * rimY, -1.0f, 1.0f);
            quad[o + 10u] = word_of(lip);
            float px = (s - 0.5f) * w / long_;
            float py = (t - 0.5f) * h / long_;
            if (kind == 1u) {
                quad[o + 14u] = word_of(px * 263.0f / scale);
                quad[o + 15u] = word_of((py + px * 0.08f) * 251.0f / scale);
            }
            if (kind == 2u) {
                float qx = px * 119.0f / scale;
                float qy = py * 119.0f / scale;
                float thread_ = 0.81f * qx + 0.586f * qy;
                float row = 0.81f * qy - 0.586f * qx + 2.1f * num_sin(s * 15.0f) + 1.7f * num_sin(t * 13.0f);
                quad[o + 14u] = word_of(row);
                quad[o + 15u] = word_of(thread_ / 6.0f + 0.22f * num_cos(num_pi() * row));
                quad[o + 16u] = word_of(2.0f * row + 0.43f * thread_);
            }
            if (kind >= 3u) {
                float fine = real_of(k[9u]) * (1.0f - near);
                float slope = keyX * effect_fabricSlope(grids, k, u, v, false, fine) + keyY * effect_fabricSlope(grids, k, u, v, true, fine);
                float across = keyX * px + keyY * py;
                float beside = keyX * py - keyY * px;
                float at = across + 0.105f * effect_hyperbolic(1.25f * slope) + 0.04f * sheen + 0.09f * num_sin(beside * 7.0f) + 0.035f * lip;
                quad[o + 11u] = word_of(at);
                quad[o + 14u] = word_of(at * 2.35f + 0.18f);
                quad[o + 15u] = word_of(at * 4.1f - 0.16f);
                quad[o + 16u] = word_of((across + beside * 0.07f) * 218.0f / scale);
            }
        }
    }
}

static float effect_fade(float t) {
    return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f);
}

template <typename QUAD_>
static float effect_thread(QUAD_ quad, uint i, uint l) {
    float wide = num_max(num_abs(effect_along(quad, i, l)), num_abs(effect_down(quad, i, l)));
    return num_cos(num_tau() * real_of(quad[i * effect_QUAD + l])) * (1.0f - effect_smooth(wide - 0.26f, 0.24f));
}

template <typename C_, typename QUAD_, typename K_>
static void effect_printed(C_ c, QUAD_ quad, uint i, K_ k, float gain) {
    uint o = i * effect_QUAD;
    uint kind = uint(real_of(k[10u]));
    float alpha = real_of(c[3u]);
    float a = alpha * num_clamp01(gain);
    float sheen = real_of(quad[o + 6u]);
    float lip = real_of(quad[o + 10u]);
    float edge = num_max(lip, 0.0f);
    float times = gain;
    float light = 0.0f;
    float more = 0.0f;
    if (kind == 1u) {
        times = gain * (0.96f + 0.072f * (effect_thread(quad, i, 14u) + effect_thread(quad, i, 15u)) + 0.05f * lip);
        light = a * (0.004f + 0.018f * sheen);
    }
    if (kind == 2u) {
        float s = real_of(quad[o + 8u]);
        float t = real_of(quad[o + 9u]);
        float angle = 0.63f + 0.28f * num_sin(t * 10.0f) + 0.12f * num_sin(s * 18.0f);
        float ridge = effect_thread(quad, i, 14u);
        float join = num_max(effect_thread(quad, i, 15u), 0.0f);
        float twist = effect_thread(quad, i, 16u);
        float glint = num_clamp01(1.0f - num_abs(num_cos(angle) * real_of(k[12u]) + num_sin(angle) * real_of(k[13u])));
        times = gain * (0.92f + 0.35f * ridge + 0.085f * twist - 0.16f * join * join * join * join * join * join) * (1.0f + 0.68f * lip);
        more = a * ((0.082f + 0.14f * glint * glint) * (0.48f + 0.46f * ridge) + 0.32f * edge + 0.1f * sheen);
    }
    if (kind == 3u) {
        float x = real_of(quad[o + 11u]) - 0.11f;
        times = gain * (1.01f + 0.26f * lip);
        light = a * (0.012f + 0.125f * num_exp(-84.0f * x * x) + 0.135f * sheen + 0.3f * edge);
    }
    if (kind == 4u) {
        float bar = 0.5f + 0.5f * effect_thread(quad, i, 14u);
        float strip = 0.5f + 0.5f * effect_thread(quad, i, 15u);
        float brush = effect_thread(quad, i, 16u);
        times = 0.0f;
        more = a * (0.19f + 0.98f * bar + 0.61f * strip * strip + 0.036f * brush) * (0.86f + 0.38f * lip);
        light = a * (0.025f + 0.21f * num_max(strip * strip * strip * strip * strip, 0.0f) + 0.32f * edge + 0.22f * sheen);
    }
    light = light + alpha * real_of(k[7u]) * sheen;
    float peak = -3e+38f;
    for (uint l = 4u; l < 7u; l++) {
        float pigment = real_of(c[l]);
        float tint = sqrt(num_clamp01(pigment / num_max(alpha, 0.001f)));
        if (kind == 2u) {
            tint = 1.0f + (tint - 1.0f) * 0.55f;
        }
        float x = pigment * times + tint * more + light;
        c[l] = word_of(x);
        peak = num_max(peak, x);
    }
    float over = num_max(peak - 0.64f * alpha, 0.0f);
    float f = 1.0f - over * over / num_max(peak * (0.35f * alpha + over), 1e-12f);
    for (uint l = 4u; l < 7u; l++) {
        c[l] = word_of(real_of(c[l]) * f);
    }
}

static float effect_shadowCover(float x, float y, float w, float h, float r, float span, float soft) {
    float c = effect_smooth(span - effect_boxDistance(x, y, w, h, r), 2.0f * span);
    if (soft < 1.0f) {
        c = soft * c + (1.0f - soft) * effect_boxCover(x, y, w, h, r);
    }
    return c;
}

static float layer_edgeCover(float x, uint n, float edge) {
    if (!(x >= -0.5f) || !(x < float(n) - 0.5f)) {
        return 0.0f;
    }
    return num_clamp01((num_min(x, float(n - 1u) - x) + 0.5f) * edge + 0.5f);
}

static float layer_screenLight(float x) {
    return 0.0046f + x * (0.85f + 2.25f * x * x);
}

static float layer_tap(uint i, float t, bool soft) {
    if (soft) {
        if (i == 1u) {
            return 1.0f - t;
        }
        if (i == 2u) {
            return t;
        }
        return 0.0f;
    }
    if (i == 0u) {
        return t * (-0.5f + t * (1.0f - 0.5f * t));
    }
    if (i == 1u) {
        return 1.0f + t * t * (-2.5f + 1.5f * t);
    }
    if (i == 2u) {
        return t * (0.5f + t * (2.0f - 1.5f * t));
    }
    return t * t * (-0.5f + 0.5f * t);
}

static uint layer_texel(float i, uint n) {
    return uint(num_clamp(i, 0.0f, float(n - 1u)));
}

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

// kernel invert: p=buffer first=whole per=whole size=whole base=whole
kernel void invert(device uint *buffer0 [[buffer(0)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    effect_k_invert(buffer0, words_[3] + (words_[0] + index_ / words_[1]) * words_[2], index_ % words_[1]);
}

// kernel chroma: p=buffer r=buffer first=whole per=whole size=whole base=whole
kernel void chroma(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    effect_k_chroma(buffer0, buffer1, words_[3] + (words_[0] + index_ / words_[1]) * words_[2], index_ % words_[1]);
}

// kernel luma: p=buffer level=real tolerance=real feather=real strength=real show=flag first=whole per=whole size=whole base=whole
kernel void luma(device uint *buffer0 [[buffer(0)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    effect_k_luma(buffer0, words_[8] + (words_[5] + index_ / words_[6]) * words_[7], real_of(words_[0]), real_of(words_[1]), real_of(words_[2]), real_of(words_[3]), words_[4] != 0u, index_ % words_[6]);
}

// kernel select: p=buffer s=buffer mix=real first=whole per=whole size=whole base=whole
kernel void select(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    effect_k_select(buffer0, buffer1, words_[4] + (words_[1] + index_ / words_[2]) * words_[3], real_of(words_[0]), index_ % words_[2]);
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

// kernel layer: c=buffer p=buffer mask=buffer x0=whole y0=whole across=whole route=whole sx=whole sy=whole ga=real gb=real gc=real gd=real ge=real gf=real soft=flag edge=real fade=real mode=whole matted=whole
kernel void layer(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    effect_layer(buffer0, buffer1, buffer2, words_[0], words_[1], words_[2], words_[3], words_[4], words_[5], real_of(words_[6]), real_of(words_[7]), real_of(words_[8]), real_of(words_[9]), real_of(words_[10]), real_of(words_[11]), words_[12] != 0u, real_of(words_[13]), real_of(words_[14]), words_[15], words_[16], index_);
}

// kernel adjust: c=buffer p=buffer mask=buffer matted=flag route=whole strength=real red=real green=real blue=real
kernel void adjust(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    effect_adjust(buffer0, buffer1, buffer2, words_[0] != 0u, words_[1], real_of(words_[2]), real_of(words_[3]), real_of(words_[4]), real_of(words_[5]), index_);
}

// kernel matte: o=buffer p=buffer x0=whole y0=whole across=whole ga=real gb=real gc=real gd=real ge=real gf=real soft=flag edge=real fade=real
kernel void matte(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    effect_matte(buffer0, buffer1, words_[0], words_[1], words_[2], real_of(words_[3]), real_of(words_[4]), real_of(words_[5]), real_of(words_[6]), real_of(words_[7]), real_of(words_[8]), words_[9] != 0u, real_of(words_[10]), real_of(words_[11]), index_);
}

// kernel opaque: c=buffer p=buffer
kernel void opaque(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    effect_opaque(buffer0, buffer1, index_);
}

// kernel lanczosRow: p=buffer rows=buffer table=buffer first=whole w=whole matted=flag
kernel void lanczosRow(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    effect_lanczosRow(buffer0, buffer1, buffer2, words_[0], words_[1], words_[2] != 0u, index_);
}

// kernel lanczosColumn: c=buffer rows=buffer table=buffer first=whole h=whole at=whole matted=flag matte=real opacity=real
kernel void lanczosColumn(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    effect_lanczosColumn(buffer0, buffer1, buffer2, words_[0], words_[1], words_[2], words_[3] != 0u, real_of(words_[4]), real_of(words_[5]), index_);
}

// kernel pupil: photo=buffer to=buffer weights=buffer level=whole low=whole wide=whole
kernel void pupil(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    effect_pupil(buffer0, buffer1, buffer2, words_[0], words_[1], words_[2], index_);
}

// kernel blurRow: from=buffer to=buffer fromAt=whole toAt=whole w=whole across=whole step=whole shift=whole r=whole held=flag k0=real k1=real k2=real k3=real k4=real k5=real k6=real k7=real k8=real
kernel void blurRow(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    effect_blurRow(buffer0, buffer1, words_[0], words_[1], words_[2], words_[3], words_[4], words_[5], words_[6], words_[7] != 0u, real_of(words_[8]), real_of(words_[9]), real_of(words_[10]), real_of(words_[11]), real_of(words_[12]), real_of(words_[13]), real_of(words_[14]), real_of(words_[15]), real_of(words_[16]), index_);
}

// kernel blurColumn: from=buffer to=buffer fromAt=whole toAt=whole w=whole h=whole step=whole shift=whole r=whole held=flag k0=real k1=real k2=real k3=real k4=real k5=real k6=real k7=real k8=real
kernel void blurColumn(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    effect_blurColumn(buffer0, buffer1, words_[0], words_[1], words_[2], words_[3], words_[4], words_[5], words_[6], words_[7] != 0u, real_of(words_[8]), real_of(words_[9]), real_of(words_[10]), real_of(words_[11]), real_of(words_[12]), real_of(words_[13]), real_of(words_[14]), real_of(words_[15]), real_of(words_[16]), index_);
}

// kernel thinRow: from=buffer to=buffer fromAt=whole toAt=whole w=whole across=whole step=whole shift=whole r=whole held=flag k0=real k1=real k2=real k3=real k4=real k5=real k6=real k7=real k8=real
kernel void thinRow(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    effect_thinRow(buffer0, buffer1, words_[0], words_[1], words_[2], words_[3], words_[4], words_[5], words_[6], words_[7] != 0u, real_of(words_[8]), real_of(words_[9]), real_of(words_[10]), real_of(words_[11]), real_of(words_[12]), real_of(words_[13]), real_of(words_[14]), real_of(words_[15]), real_of(words_[16]), index_);
}

// kernel thinColumn: from=buffer to=buffer fromAt=whole toAt=whole w=whole h=whole step=whole shift=whole r=whole held=flag k0=real k1=real k2=real k3=real k4=real k5=real k6=real k7=real k8=real
kernel void thinColumn(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    effect_thinColumn(buffer0, buffer1, words_[0], words_[1], words_[2], words_[3], words_[4], words_[5], words_[6], words_[7] != 0u, real_of(words_[8]), real_of(words_[9]), real_of(words_[10]), real_of(words_[11]), real_of(words_[12]), real_of(words_[13]), real_of(words_[14]), real_of(words_[15]), real_of(words_[16]), index_);
}

// kernel widenRow: from=buffer to=buffer fromAt=whole toAt=whole w=whole across=whole n=whole thin=flag
kernel void widenRow(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    effect_widenRow(buffer0, buffer1, words_[0], words_[1], words_[2], words_[3], words_[4], words_[5] != 0u, index_);
}

// kernel widenColumn: from=buffer to=buffer fromAt=whole toAt=whole w=whole n=whole thin=flag
kernel void widenColumn(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    effect_widenColumn(buffer0, buffer1, words_[0], words_[1], words_[2], words_[3], words_[4] != 0u, index_);
}

// kernel grade: p=buffer k=buffer mix_=real
kernel void grade(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    effect_grade(buffer0, buffer1, real_of(words_[0]), index_);
}

// kernel cube: p=buffer lut=buffer strength=real coded=flag
kernel void cube(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    effect_cube(buffer0, buffer1, real_of(words_[0]), words_[1] != 0u, index_);
}

// kernel noise: p=buffer r=buffer seed=whole left=whole top=whole
kernel void noise(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    effect_noise(buffer0, buffer1, words_[0], words_[1], words_[2], index_);
}

// kernel displace: p=buffer from=buffer r=buffer seed=whole left=whole top=whole
kernel void displace(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    effect_displace(buffer0, buffer1, buffer2, words_[0], words_[1], words_[2], index_);
}

// kernel grain: p=buffer r=buffer seed=whole axes=buffer
kernel void grain(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    effect_grain(buffer0, buffer1, words_[0], buffer2, index_);
}

// kernel cut: p=buffer r=buffer cos_=real sin_=real
kernel void cut(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    effect_cut(buffer0, buffer1, real_of(words_[0]), real_of(words_[1]), index_);
}

// kernel rim: p=buffer r=buffer
kernel void rim(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    effect_rim(buffer0, buffer1, index_);
}

// kernel streak: p=buffer from=buffer taps=buffer count=whole clear=flag
kernel void streak(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    effect_streak(buffer0, buffer1, buffer2, words_[0], words_[1] != 0u, index_);
}

// kernel bright: p=buffer v=buffer threshold=real knee=real
kernel void bright(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    effect_bright(buffer0, buffer1, real_of(words_[0]), real_of(words_[1]), index_);
}

// kernel spread: v=buffer to=whole across=whole at=whole w=whole h=whole padX=whole padY=whole weight=real
kernel void spread(device uint *buffer0 [[buffer(0)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    effect_spread(buffer0, words_[0], words_[1], words_[2], words_[3], words_[4], words_[5], words_[6], real_of(words_[7]), index_);
}

// kernel shine: p=buffer v=buffer at=whole w=whole h=whole padX=whole padY=whole gain=real falloff=real r=real g=real b=real most=real mix_=real
kernel void shine(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    effect_shine(buffer0, buffer1, words_[0], words_[1], words_[2], words_[3], words_[4], real_of(words_[5]), real_of(words_[6]), real_of(words_[7]), real_of(words_[8]), real_of(words_[9]), real_of(words_[10]), real_of(words_[11]), index_);
}

// kernel tiles: p=buffer own=buffer thin=flag cols=whole
kernel void tiles(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    effect_tiles(buffer0, buffer1, words_[0] != 0u, words_[1], index_);
}

// kernel ranges: own=buffer cols=whole rows=whole
kernel void ranges(device uint *buffer0 [[buffer(0)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    effect_ranges(buffer0, words_[0], words_[1], index_);
}

// kernel choke: p=buffer from=buffer own=buffer taps=buffer keys=buffer count=whole inner=whole grow=flag part=real thin=flag
kernel void choke(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], device uint *buffer3 [[buffer(3)]], device uint *buffer4 [[buffer(4)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    effect_choke(buffer0, buffer1, buffer2, buffer3, buffer4, words_[0], words_[1], words_[2] != 0u, real_of(words_[3]), words_[4] != 0u, index_);
}

// kernel feather: p=buffer from=buffer own=buffer taps=buffer count=whole amount=real protection=real
kernel void feather(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], device uint *buffer3 [[buffer(3)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    effect_feather(buffer0, buffer1, buffer2, buffer3, words_[0], real_of(words_[1]), real_of(words_[2]), index_);
}

// kernel veil: p=buffer to=buffer pad=whole
kernel void veil(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    effect_veil(buffer0, buffer1, words_[0], index_);
}

// kernel under: p=buffer shade=buffer w=whole h=whole left=whole top=whole fx=real fy=real r=real g=real b=real alpha=real only=flag
kernel void under(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    effect_under(buffer0, buffer1, words_[0], words_[1], words_[2], words_[3], real_of(words_[4]), real_of(words_[5]), real_of(words_[6]), real_of(words_[7]), real_of(words_[8]), real_of(words_[9]), words_[10] != 0u, index_);
}

// kernel project: p=buffer from=buffer r=buffer edges=whole x0=real y0=real x1=real y1=real
kernel void project(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    effect_project(buffer0, buffer1, buffer2, words_[0], real_of(words_[1]), real_of(words_[2]), real_of(words_[3]), real_of(words_[4]), index_);
}

// kernel wrapTiles: p=buffer own=buffer cols=whole
kernel void wrapTiles(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    effect_wrapTiles(buffer0, buffer1, words_[0], index_);
}

// kernel wrapOpen: own=buffer cols=whole rows=whole far=whole
kernel void wrapOpen(device uint *buffer0 [[buffer(0)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    effect_wrapOpen(buffer0, words_[0], words_[1], words_[2], index_);
}

// kernel wrapDonors: p=buffer back=buffer light=buffer ma=real mb=real mc=real md=real me=real mf=real
kernel void wrapDonors(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    effect_wrapDonors(buffer0, buffer1, buffer2, real_of(words_[0]), real_of(words_[1]), real_of(words_[2]), real_of(words_[3]), real_of(words_[4]), real_of(words_[5]), index_);
}

// kernel wrapRow: p=buffer light=buffer mass=buffer own=buffer k=buffer reach=whole cols=whole rows=whole far=whole
kernel void wrapRow(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], device uint *buffer3 [[buffer(3)]], device uint *buffer4 [[buffer(4)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    effect_wrapRow(buffer0, buffer1, buffer2, buffer3, buffer4, words_[0], words_[1], words_[2], words_[3], index_);
}

// kernel wrapOver: p=buffer light=buffer mass=buffer own=buffer k=buffer reach=whole cols=whole rows=whole strength=real slope=real lighten=flag show=flag
kernel void wrapOver(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], device uint *buffer3 [[buffer(3)]], device uint *buffer4 [[buffer(4)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    effect_wrapOver(buffer0, buffer1, buffer2, buffer3, buffer4, words_[0], words_[1], words_[2], real_of(words_[3]), real_of(words_[4]), words_[5] != 0u, words_[6] != 0u, index_);
}

// kernel cloth: p=buffer from=buffer r=buffer owner=buffer planes=buffer fields=buffer
kernel void cloth(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], device uint *buffer3 [[buffer(3)]], device uint *buffer4 [[buffer(4)]], device uint *buffer5 [[buffer(5)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    sheetBlock(buffer0, buffer1, buffer2, buffer3, buffer4, buffer5, index_);
}

// kernel picture: c=buffer p=buffer x0=whole y0=whole across=whole left=real top=real w=real h=real alpha=real
kernel void picture(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    effect_picture(buffer0, buffer1, words_[0], words_[1], words_[2], real_of(words_[3]), real_of(words_[4]), real_of(words_[5]), real_of(words_[6]), real_of(words_[7]), index_);
}

// kernel cardTexture: p=buffer t=buffer
kernel void cardTexture(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    lens_texture(buffer0, buffer1, index_);
}

// kernel cardLight: lights=buffer p=buffer radiance=real
kernel void cardLight(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    lens_light(buffer0, buffer1, real_of(words_[0]), index_);
}

// kernel cardDevelop: p=buffer lights=buffer sides=buffer t=buffer gutter=whole lit=flag matted=flag radius=real bevel=real shadow=real alpha=real feather=real
kernel void cardDevelop(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], device uint *buffer3 [[buffer(3)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    lens_develop(buffer0, buffer1, buffer2, buffer3, words_[0], words_[1] != 0u, words_[2] != 0u, real_of(words_[3]), real_of(words_[4]), real_of(words_[5]), real_of(words_[6]), real_of(words_[7]), index_);
}

// kernel cardReduce: t=buffer level=whole
kernel void cardReduce(device uint *buffer0 [[buffer(0)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    lens_reduce(buffer0, words_[0], index_);
}

// kernel cardProject: c=buffer photo=buffer soft=buffer table=buffer x0=whole y0=whole across=whole gutter=whole flatCard=flag radius=real dx=real dy=real taps=whole reach=real fringe=flag red=real blue=real opacity=real exposure=real
kernel void cardProject(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], device uint *buffer3 [[buffer(3)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    lens_project(buffer0, buffer1, buffer2, buffer3, words_[0], words_[1], words_[2], words_[3], words_[4] != 0u, real_of(words_[5]), real_of(words_[6]), real_of(words_[7]), words_[8], real_of(words_[9]), words_[10] != 0u, real_of(words_[11]), real_of(words_[12]), real_of(words_[13]), real_of(words_[14]), index_);
}
