// Made by solve.py from solve_core.metal, solve_sand_core.metal and the
// packages below. Do not edit: change those and run it again.
// from adef0cd493216b41c52f531a0183467fee9a99e1: fluid num sand solve vec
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

constant uint sand_CELL = 2u;
constant float sand_CFL = 0.5f;
constant uint sand_COLUMNS = 12u;
constant uint sand_EXCHANGE = 8u;
constant uint sand_FAR = 24u;
constant float sand_FASTEST = 1.5f;
constant uint sand_FLOW_DEPTH = 9u;
constant uint sand_HEAD = 16u;
constant uint sand_HEIGHT = 3u;
constant uint sand_LIMIT = 4u;
constant uint sand_NEAR = 16u;
constant uint sand_NX = 0u;
constant uint sand_NZ = 1u;
constant uint sand_OPEN = 10u;
constant uint sand_PAD = 40u;
constant uint sand_REST = 1u;
constant uint sand_ROCK = 0u;
constant uint sand_ROLL = 2u;
constant float sand_ROOT_HALF = 0.7071067811865476f;
constant uint sand_SENDS = 12u;
constant uint sand_SENT = 6u;
constant uint sand_SHORT = 32u;
constant uint sand_SPEED = 7u;
constant uint sand_STEEP = 8u;
constant uint sand_TAKE = 5u;
constant uint sand_TAN_REPOSE = 13u;

// The three sweeps of sand.step use the same grid. Each column has a private
// scratch pad for its eight neighbors and the slopes of the eight triangles.
// sand.send and sand.ring see the pad at a fixed offset above any grid word.
constant uint slope_pad = 0x80000000u;

struct SlopeWord {
    device uint *s;
    thread uint *pad;
    uint i;
    operator uint() const { return i < slope_pad ? s[i] : pad[i - slope_pad]; }
    void operator=(uint v) {
        if (i < slope_pad) s[i] = v;
        else pad[i - slope_pad] = v;
    }
    void operator=(SlopeWord w) { *this = uint(w); }
};

struct SlopeColumn {
    device uint *s;
    thread uint *pad;
    SlopeWord operator[](uint i) const { return SlopeWord{s, pad, i}; }
};

struct sand_Pass {
    float inverse;
    float dt;
    uint pad;
};

static int sand_stepX(uint k) {
    if ((k == 0u) || (k == 1u) || (k == 7u)) {
        return 1u;
    }
    if ((k == 2u) || (k == 6u)) {
        return 0u;
    }
    return -1;
}

static int sand_stepZ(uint k) {
    if ((k == 0u) || (k == 4u)) {
        return 0u;
    }
    if (k < 4u) {
        return -1;
    }
    return 1u;
}

template <typename S_>
static uint sand_beside(S_ s, uint x, uint z, uint k) {
    int a = int(x) + sand_stepX(k);
    int b = int(z) + sand_stepZ(k);
    if (a < 0 || b < 0 || a >= int(s[sand_NX]) || b >= int(s[sand_NZ])) {
        return z * s[sand_NX] + x;
    }
    return uint(b) * s[sand_NX] + uint(a);
}

template <typename S_>
static float sand_accept(S_ s, uint x, uint z) {
    uint n = s[sand_COLUMNS];
    uint c = z * s[sand_NX] + x;
    uint sent = sand_HEAD + sand_SENT * n;
    uint height = sand_HEAD + sand_HEIGHT * n;
    float into = 0.0f;
    float away = 0.0f;
    float h = real_of(s[height + c]);
    for (uint k = 0u; k < 8u; k++) {
        uint q = sand_beside(s, x, z, k);
        float d = real_of(s[height + q]) - h;
        if (d > 0.0f) {
            into = into + real_of(s[sent + q * sand_SENDS + ((k + 4u) & 7u)]) / d;
        } else if (d < 0.0f) {
            away = away - real_of(s[sent + c * sand_SENDS + k]) / d;
        }
    }
    if (into + away > 1.0f) {
        return num_max(1.0f - away, 0.0f) / into;
    }
    return 1.0f;
}

template <typename S_>
static void sand_k_receive(S_ s, uint index_) {
    uint n = s[sand_COLUMNS];
    uint nx = s[sand_NX];
    uint take = sand_HEAD + sand_TAKE * n;
    uint at_ = index_;
    uint x = at_ % (nx);
    at_ = at_ / (nx);
    uint z = at_;
    s[take + z * nx + x] = word_of(sand_accept(s, x, z));
}

template <typename S_>
static void sand_gather(S_ s, uint x, uint z) {
    uint n = s[sand_COLUMNS];
    uint nx = s[sand_NX];
    uint c = z * nx + x;
    uint sent = sand_HEAD + sand_SENT * n;
    uint take = sand_HEAD + sand_TAKE * n;
    uint o = sent + c * sand_SENDS;
    float sum = 0.0f;
    if (((x > 0u && x + 1u < nx) && z > 0u) && z + 1u < s[sand_NZ]) {
        uint up = o - nx * sand_SENDS;
        uint down = o + nx * sand_SENDS;
        sum = real_of(s[o + sand_SENDS + 4u]) + real_of(s[up + sand_SENDS + 5u]) + real_of(s[up + 6u]) + real_of(s[up - sand_SENDS + 7u]) + real_of(s[o - sand_SENDS]) + real_of(s[down - sand_SENDS + 1u]) + real_of(s[down + 2u]) + real_of(s[down + sand_SENDS + 3u]);
    } else {
        for (uint k = 0u; k < 8u; k++) {
            uint q = sand_beside(s, x, z, k);
            if (q != c) {
                sum = sum + real_of(s[sent + q * sand_SENDS + ((k + 4u) & 7u)]);
            }
        }
    }
    sum = sum * real_of(s[take + c]);
    for (uint k = 0u; k < 8u; k++) {
        float f = real_of(s[o + k]);
        if (f > 0.0f) {
            sum = sum + f * (1.0f - real_of(s[take + sand_beside(s, x, z, k)]));
        }
    }
    float rest = real_of(s[o + 8u]);
    float roll = real_of(s[o + 9u]) + sum;
    s[sand_HEAD + sand_REST * n + c] = word_of(rest);
    s[sand_HEAD + sand_ROLL * n + c] = word_of(roll);
    s[sand_HEAD + sand_HEIGHT * n + c] = word_of(real_of(s[sand_HEAD + sand_ROCK * n + c]) + rest + roll);
}

template <typename S_>
static void sand_k_gather(S_ s, uint index_) {
    uint nx = s[sand_NX];
    uint at_ = index_;
    uint x = at_ % (nx);
    at_ = at_ / (nx);
    uint z = at_;
    sand_gather(s, x, z);
}

template <typename S_>
static float sand_real(S_ s, uint i) {
    return real_of(s[i]);
}

template <typename S_>
static void sand_ring(S_ s, uint pad, uint x, uint z, bool open) {
    uint nx = s[sand_NX];
    uint nz = s[sand_NZ];
    uint c = sand_HEAD + sand_HEIGHT * s[sand_COLUMNS] + z * nx + x;
    if (((x > 0u && x + 1u < nx) && z > 0u) && z + 1u < nz) {
        s[pad] = s[c + 1u];
        s[pad + 1u] = s[c - nx + 1u];
        s[pad + 2u] = s[c - nx];
        s[pad + 3u] = s[c - nx - 1u];
        s[pad + 4u] = s[c - 1u];
        s[pad + 5u] = s[c + nx - 1u];
        s[pad + 6u] = s[c + nx];
        s[pad + 7u] = s[c + nx + 1u];
        return;
    }
    uint here = z * nx + x;
    uint first = c - here;
    for (uint k = 0u; k < 8u; k++) {
        uint q = sand_beside(s, x, z, k);
        s[pad + k] = s[first + q];
        if ((q == here) && open) {
            uint back = sand_beside(s, x, z, (k + 4u) & 7u);
            float h = real_of(s[c]);
            float behind = real_of(s[first + back]);
            if ((back != here) && behind > h) {
                s[pad + k] = word_of(h - (behind - h));
            }
        }
    }
}

template <typename S_>
static float sand_facets(S_ s, uint pad, float h, float inverse) {
    float top = 0.0f;
    for (uint k = 0u; k < 8u; k++) {
        float h1 = real_of(s[pad + ((((k + 1u) >> 1u) << 1u) & 7u)]);
        float h2 = real_of(s[pad + (k | 1u)]);
        uint other = (k + 2u) & 7u;
        if ((k & 1u) == 1u) {
            other = k - 1u;
        }
        float a = (h - h1) * inverse;
        float b = (h1 - h2) * inverse;
        float steep = 0.0f;
        float near = 0.0f;
        float far = 0.0f;
        float short_ = 1.0f;
        bool free = h1 <= h || real_of(s[pad + other]) <= h;
        if (a > 0.0f && b <= 0.0f) {
            steep = a;
            near = 1.0f;
        } else if (free && b >= a) {
            float d = (h - h2) * inverse * sand_ROOT_HALF;
            if (d > 0.0f) {
                steep = d;
                far = 1.0f;
                short_ = sand_ROOT_HALF;
            }
        } else if ((a > 0.0f && b > 0.0f) && free) {
            steep = sqrt(a * a + b * b);
            far = b / a;
            near = 1.0f - far;
            short_ = a / steep;
        } else if (a > 0.0f) {
            steep = a;
            near = 1.0f;
        }
        s[pad + sand_STEEP + k] = word_of(steep);
        s[pad + sand_NEAR + k] = word_of(near);
        s[pad + sand_FAR + k] = word_of(far);
        s[pad + sand_SHORT + k] = word_of(short_);
        if (steep > top) {
            top = steep;
        }
    }
    return top;
}

template <typename S_>
static void sand_send(S_ s, sand_Pass p, uint x, uint z) {
    uint n = s[sand_COLUMNS];
    uint c = z * s[sand_NX] + x;
    uint out = sand_HEAD + sand_SENT * n + c * sand_SENDS;
    for (uint i = 0u; i < sand_SENDS; i++) {
        s[out + i] = 0u;
    }
    float rest = real_of(s[sand_HEAD + sand_REST * n + c]);
    float roll = real_of(s[sand_HEAD + sand_ROLL * n + c]);
    if (rest <= 0.0f && roll <= 0.0f) {
        return;
    }
    bool open = s[sand_OPEN] == 1u;
    float cell = real_of(s[sand_CELL]);
    float speed = real_of(s[sand_SPEED]);
    float exchange = real_of(s[sand_EXCHANGE]);
    float depth = real_of(s[sand_FLOW_DEPTH]);
    float repose = real_of(s[sand_TAN_REPOSE]);
    float h = real_of(s[sand_HEAD + sand_HEIGHT * n + c]);
    sand_ring(s, p.pad, x, z, open);
    float g = sand_facets(s, p.pad, h, p.inverse);
    bool moved = roll > 0.0f;
    if (g > repose) {
        float over = g - repose;
        float dig = exchange * num_min(roll, num_max(0.5f * cell, 0.35f * depth)) * over * p.dt;
        float limit = real_of(s[sand_HEAD + sand_LIMIT * n + c]);
        if (rest > 0.0f && g > limit) {
            float rate = num_min(exchange * p.dt, 1000000.0f);
            dig = dig + (g - limit) * cell * (rate / (1.0f + rate)) * 0.5f;
        }
        float room = num_max(0.0f, num_max(1.5f * cell, depth) - roll);
        dig = num_min(dig, num_min(rest, num_min(room, 0.25f * over * cell)));
        if (dig > 0.0f) {
            rest = rest - dig;
            roll = roll + dig;
            moved = true;
        }
    } else if (roll > 0.0f) {
        float rate = num_max(exchange, exchange * 0.4f * speed / num_max(cell, depth));
        float t = num_min(rate * (repose - g) * p.dt, 1000000.0f);
        float settle = roll * (t / (1.0f + t));
        if (roll - settle < 1e-07f * cell) {
            rest = rest + roll;
            roll = 0.0f;
        } else {
            rest = rest + settle;
            roll = roll - settle;
        }
    }
    s[out + 8u] = word_of(rest);
    s[out + 9u] = word_of(roll);
    if (moved) {
        s[out + 11u] = 1u;
    }
    if (roll <= 0.0f || g <= 1e-12f || speed <= 0.0f) {
        return;
    }
    float share = num_min(sand_CFL, speed * num_min(sand_FASTEST, g / num_max(repose, 0.0001f)) * p.dt * p.inverse);
    float sum = 0.0f;
    for (uint k = 0u; k < 8u; k++) {
        float a = real_of(s[p.pad + sand_STEEP + k]) / g - 0.995f;
        if (a > 0.0f) {
            sum = sum + a * a;
        }
    }
    if (sum <= 0.0f) {
        return;
    }
    float base = num_min(roll * share, 0.25f * g * cell) / sum;
    float total = 0.0f;
    for (uint k = 0u; k < 8u; k++) {
        float a = real_of(s[p.pad + sand_STEEP + k]) / g - 0.995f;
        if (a > 0.0f) {
            float f = base * (a * a) * real_of(s[p.pad + sand_SHORT + k]);
            uint near = out + ((((k + 1u) >> 1u) << 1u) & 7u);
            uint far = out + (k | 1u);
            s[near] = word_of(real_of(s[near]) + f * real_of(s[p.pad + sand_NEAR + k]));
            s[far] = word_of(real_of(s[far]) + f * real_of(s[p.pad + sand_FAR + k]));
        }
    }
    float lost = 0.0f;
    if ((x == 0u) || (z == 0u) || (x + 1u == s[sand_NX]) || (z + 1u == s[sand_NZ])) {
        for (uint k = 0u; k < 8u; k++) {
            if (sand_beside(s, x, z, k) == c) {
                if (open) {
                    lost = lost + real_of(s[out + k]);
                }
                s[out + k] = 0u;
            }
        }
    }
    for (uint k = 0u; k < 8u; k++) {
        total = total + real_of(s[out + k]);
    }
    total = total + lost;
    if (total >= roll && total > 0.0f) {
        float fit = roll / total;
        for (uint k = 0u; k < 8u; k++) {
            s[out + k] = word_of(real_of(s[out + k]) * fit);
        }
        lost = lost * fit;
        roll = 0.0f;
    } else {
        roll = roll - total;
    }
    s[out + 9u] = word_of(roll);
    s[out + 10u] = word_of(lost);
}

// @kernel send: s=buffer loss=buffer dt=real
static void slope_send(device uint *s, device uint *loss, float dt, uint index_) {
    uint nx = s[sand_NX], pad[sand_PAD];
    sand_send(SlopeColumn{s, pad}, sand_Pass{1.f / real_of(s[sand_CELL]), dt, slope_pad}, index_ % nx, index_ / nx);
    uint out = sand_HEAD + sand_SENT * s[sand_COLUMNS] + index_ * sand_SENDS;
    loss[index_] = word_of(real_of(loss[index_]) + real_of(s[out + 10]));
}

// Report a bad result before writing the first column back to the CPU.
// @kernel check: s=buffer loss=buffer
static void slope_check(device uint *s, device uint *loss, uint index_) {
    uint n = s[sand_COLUMNS], i = sand_HEAD + index_;
    float rest = real_of(s[i + sand_REST * n]), roll = real_of(s[i + sand_ROLL * n]);
    if (rest < 0.f || roll < 0.f || !fluid_finite(rest + roll) || !fluid_finite(real_of(s[i + sand_HEIGHT * n])))
        loss[index_] = word_of(NAN);
}

// kernel receive: s=buffer
kernel void receive(device uint *buffer0 [[buffer(0)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    sand_k_receive(buffer0, index_);
}

// kernel gather: s=buffer
kernel void gather(device uint *buffer0 [[buffer(0)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    sand_k_gather(buffer0, index_);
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

// kernel send: s=buffer loss=buffer dt=real
kernel void send(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    slope_send(buffer0, buffer1, real_of(words_[0]), index_);
}

// kernel check: s=buffer loss=buffer
kernel void check(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    slope_check(buffer0, buffer1, index_);
}
