// Made by solve.py from solve_core.metal, solve_mpm_core.metal and the
// packages below. Do not edit: change those and run it again.
// from 92afb3a2a25f11572bfb5556e4a0add6d87498af: fluid liquid mesh mpm mpmmatter mpmsvd num solve vec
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

constant uint liquid_fieldsAt = 51u;
constant uint liquid_friction = 24u;
constant uint liquid_particlesAt = 52u;
constant uint liquid_solidField = 25u;
constant uint liquid_solidMoving = 18u;
constant uint liquid_solidPlace = 6u;
constant uint liquid_solidShape = 0u;
constant uint liquid_solidSizes = 2u;
constant uint liquid_solidSpin = 21u;
constant uint liquid_solidTurn = 9u;
constant uint liquid_solidWords = 32u;
constant uint liquid_solids = 49u;
constant uint liquid_solidsAt = 50u;
constant uint mpm_AFFINE = 22u;
constant uint mpm_CELL = 3u;
constant uint mpm_GRAVITY = 7u;
constant uint mpm_GRID = 112u;
constant uint mpm_KIND = 9u;
constant uint mpm_MASS = 6u;
constant uint mpm_MATTER = 15u;
constant uint mpm_MATTERS_AT = 105u;
constant uint mpm_NODE = 4u;
constant uint mpm_NX = 0u;
constant uint mpm_NY = 1u;
constant uint mpm_NZ = 2u;
constant uint mpm_ORIGIN = 4u;
constant uint mpm_OWN = 80u;
constant uint mpm_PACKED = 8u;
constant uint mpm_PAD = 17u;
constant uint mpm_PARTICLE = 31u;
constant uint mpm_SHAPE = 13u;
constant uint mpm_SPEED = 3u;
constant uint mpm_STICKY = 26u;
constant uint mpm_STICKY_FLOOR = 16u;
constant uint mpm_VOLUME = 7u;
constant uint mpm_WALL_FRICTION = 15u;
constant uint mpmmatter_EXTRA = 9u;
constant uint mpmmatter_KIND = 0u;
constant uint mpmmatter_LAMBDA = 2u;
constant uint mpmmatter_MU = 1u;
constant uint mpmmatter_TAU = 48u;
constant uint mpmsvd_B = 30u;
constant uint mpmsvd_F = 0u;
constant uint mpmsvd_S = 18u;
constant uint mpmsvd_U = 9u;
constant uint mpmsvd_V = 21u;
constant uint mpmsvd_W = 39u;

// The sand, snow, mud and jelly of packages/mpm: what works in another way on the GPU than
// in the package. A node collects from the particles around it, which lie in a list for
// each cell, sorted by their number. So the same world always gives the same words.
//
// A particle belongs to the cell of the first of its 27 nodes. The list has a start for each
// cell and one more, a spare word and then the particles.

// What a particle brings to its nodes: its place in cells from the corner, its mass, its
// momentum, and the columns of the matrix `a` of mpm.scatter.
constant uint SEND = 16;

static bool mesh_finite(float x) { return fluid_finite(x); }

// Strains are small, and they pass through these once a substep.
#define num_log mpm_log
#define num_exp mpm_exp
#define num_pow mpm_pow
static float mpm_log(float x) { return precise::log(x); }
static float mpm_exp(float x) { return precise::exp(x); }
static float mpm_pow(float a, float y) { return y == 0.f ? 1.f : a <= 0.f ? 0.f : precise::pow(a, y); }

static void mpm_send(device uint *w, device uint *to, device uint *list, device uint *cells, uint index_, float3 at, float4 load, float3 x, float3 y, float3 z);

// The same as in the package, without its loops. With them, Metal 32023.928 for an M4 Pro
// loses the last row that the next mpmsvd.join writes.
template <typename S_> static void mpmsvd_even(S_ s, uint frame, float x, float y, float z, uint to) {
    float3 size = float3(x, y, z), r0 = vec_load(s, frame), r1 = vec_load(s, frame + 3), r2 = vec_load(s, frame + 6);
    float3 a = r0 * size, b = r1 * size, c = r2 * size;
    vec_store(s, to, float3(dot(a, r0), dot(a, r1), dot(a, r2)));
    vec_store(s, to + 3, float3(dot(a, r1), dot(b, r1), dot(b, r2)));
    vec_store(s, to + 6, float3(dot(a, r2), dot(b, r2), dot(c, r2)));
}

template <typename W_>
static float mpm_real(W_ w, uint at) {
    return real_of(w[at]);
}

template <typename S_>
static void mpmsvd_identity(S_ s, uint at) {
    for (uint i = 0u; i < 9u; i++) {
        s[at + i] = 0u;
        if (i % 4u == 0u) {
            s[at + i] = word_of(1.0f);
        }
    }
}

template <typename S_>
static bool mpmsvd_turn(S_ s, uint p, uint q) {
    float ax = real_of(s[p]);
    float ay = real_of(s[p + 1u]);
    float az = real_of(s[p + 2u]);
    float bx = real_of(s[q]);
    float by = real_of(s[q + 1u]);
    float bz = real_of(s[q + 2u]);
    float alpha = ax * ax + ay * ay + az * az;
    float beta = bx * bx + by * by + bz * bz;
    float gamma = ax * bx + ay * by + az * bz;
    float size = gamma;
    if (size < 0.0f) {
        size = 0.0f - size;
    }
    if (size <= 1e-7f * sqrt(alpha * beta) || size <= 1.2e-38f) {
        return false;
    }
    float zeta = (beta - alpha) / (2.0f * gamma);
    float far = zeta;
    if (far < 0.0f) {
        far = 0.0f - far;
    }
    float t = 0.0f;
    if (far > 3e+38f) {
        t = 0.5f / zeta;
    } else {
        t = 1.0f / (far + sqrt(1.0f + zeta * zeta));
        if (zeta < 0.0f) {
            t = 0.0f - t;
        }
    }
    float c = 1.0f / sqrt(1.0f + t * t);
    float n = c * t;
    s[p] = word_of(c * ax - n * bx);
    s[p + 1u] = word_of(c * ay - n * by);
    s[p + 2u] = word_of(c * az - n * bz);
    s[q] = word_of(n * ax + c * bx);
    s[q + 1u] = word_of(n * ay + c * by);
    s[q + 2u] = word_of(n * az + c * bz);
    for (uint i = mpmsvd_W - mpmsvd_B, i_end = mpmsvd_W - mpmsvd_B + 3u; i < i_end; i++) {
        float x = real_of(s[p + i]);
        float y = real_of(s[q + i]);
        s[p + i] = word_of(c * x - n * y);
        s[q + i] = word_of(n * x + c * y);
    }
    return true;
}

template <typename S_>
static float mpmsvd_long(S_ s, uint at) {
    float x = real_of(s[at]);
    float y = real_of(s[at + 1u]);
    float z = real_of(s[at + 2u]);
    return sqrt(x * x + y * y + z * z);
}

template <typename S_>
static void mpmsvd_swap(S_ s, uint p, uint q) {
    for (uint i = 0u; i < 3u; i++) {
        for (uint part = 0u; part < 2u; part++) {
            uint at = i + part * (mpmsvd_W - mpmsvd_B);
            uint x = s[p + at];
            s[p + at] = s[q + at];
            s[q + at] = word_of(0.0f - real_of(x));
        }
    }
}

template <typename S_>
static float mpmsvd_det(S_ s, uint at) {
    float a = real_of(s[at + 4u]) * real_of(s[at + 8u]) - real_of(s[at + 5u]) * real_of(s[at + 7u]);
    float b = real_of(s[at + 3u]) * real_of(s[at + 8u]) - real_of(s[at + 5u]) * real_of(s[at + 6u]);
    float c = real_of(s[at + 3u]) * real_of(s[at + 7u]) - real_of(s[at + 4u]) * real_of(s[at + 6u]);
    return real_of(s[at]) * a - real_of(s[at + 1u]) * b + real_of(s[at + 2u]) * c;
}

template <typename S_>
static void mpmsvd_split(S_ s) {
    float scale = 0.0f;
    bool fine = true;
    for (uint i = 0u; i < 9u; i++) {
        float x = real_of(s[mpmsvd_F + i]);
        if (!mesh_finite(x)) {
            fine = false;
        }
        scale = num_max(scale, num_abs(x));
    }
    if (!fine || !(scale > 1.2e-38f)) {
        mpmsvd_identity(s, mpmsvd_U);
        mpmsvd_identity(s, mpmsvd_V);
        for (uint i = 0u; i < 3u; i++) {
            s[mpmsvd_S + i] = 0u;
        }
        return;
    }
    float down = 1.0f / scale;
    for (uint c = 0u; c < 3u; c++) {
        for (uint r = 0u; r < 3u; r++) {
            s[mpmsvd_B + c * 3u + r] = word_of(real_of(s[mpmsvd_F + r * 3u + c]) * down);
            s[mpmsvd_W + c * 3u + r] = 0u;
        }
        s[mpmsvd_W + c * 4u] = word_of(1.0f);
    }
    uint round = 0u;
    while (round < 16u) {
        bool a = mpmsvd_turn(s, mpmsvd_B, mpmsvd_B + 3u);
        bool b = mpmsvd_turn(s, mpmsvd_B, mpmsvd_B + 6u);
        bool c = mpmsvd_turn(s, mpmsvd_B + 3u, mpmsvd_B + 6u);
        round = round + 1u;
        if ((!a && !b) && !c) {
            round = 16u;
        }
    }
    float s0 = mpmsvd_long(s, mpmsvd_B);
    float s1 = mpmsvd_long(s, mpmsvd_B + 3u);
    float s2 = mpmsvd_long(s, mpmsvd_B + 6u);
    if (s0 < s1) {
        mpmsvd_swap(s, mpmsvd_B, mpmsvd_B + 3u);
        float x = s0;
        s0 = s1;
        s1 = x;
    }
    if (s0 < s2) {
        mpmsvd_swap(s, mpmsvd_B, mpmsvd_B + 6u);
        float x = s0;
        s0 = s2;
        s2 = x;
    }
    if (s1 < s2) {
        mpmsvd_swap(s, mpmsvd_B + 3u, mpmsvd_B + 6u);
        float x = s1;
        s1 = s2;
        s2 = x;
    }
    float ax = 1.0f;
    float ay = 0.0f;
    float az = 0.0f;
    if (s0 > 1e-14f) {
        ax = real_of(s[mpmsvd_B]) / s0;
        ay = real_of(s[mpmsvd_B + 1u]) / s0;
        az = real_of(s[mpmsvd_B + 2u]) / s0;
    }
    float bx = 0.0f;
    float by = 0.0f;
    float bz = 0.0f;
    float size = 0.0f;
    if (s1 > 1e-7f) {
        bx = real_of(s[mpmsvd_B + 3u]) / s1;
        by = real_of(s[mpmsvd_B + 4u]) / s1;
        bz = real_of(s[mpmsvd_B + 5u]) / s1;
        float d = ax * bx + ay * by + az * bz;
        bx = bx - ax * d;
        by = by - ay * d;
        bz = bz - az * d;
        size = sqrt(bx * bx + by * by + bz * bz);
    }
    if (size <= 1e-4f) {
        if (num_abs(ax) < 0.9f) {
            bx = 0.0f;
            by = az;
            bz = 0.0f - ay;
        } else {
            bx = 0.0f - az;
            by = 0.0f;
            bz = ax;
        }
        size = sqrt(bx * bx + by * by + bz * bz);
    }
    bx = bx / size;
    by = by / size;
    bz = bz / size;
    float cx = ay * bz - az * by;
    float cy = az * bx - ax * bz;
    float cz = ax * by - ay * bx;
    size = sqrt(cx * cx + cy * cy + cz * cz);
    cx = cx / size;
    cy = cy / size;
    cz = cz / size;
    s[mpmsvd_U] = word_of(ax);
    s[mpmsvd_U + 1u] = word_of(bx);
    s[mpmsvd_U + 2u] = word_of(cx);
    s[mpmsvd_U + 3u] = word_of(ay);
    s[mpmsvd_U + 4u] = word_of(by);
    s[mpmsvd_U + 5u] = word_of(cy);
    s[mpmsvd_U + 6u] = word_of(az);
    s[mpmsvd_U + 7u] = word_of(bz);
    s[mpmsvd_U + 8u] = word_of(cz);
    s[mpmsvd_S] = word_of((ax * real_of(s[mpmsvd_B]) + ay * real_of(s[mpmsvd_B + 1u]) + az * real_of(s[mpmsvd_B + 2u])) * scale);
    s[mpmsvd_S + 1u] = word_of((bx * real_of(s[mpmsvd_B + 3u]) + by * real_of(s[mpmsvd_B + 4u]) + bz * real_of(s[mpmsvd_B + 5u])) * scale);
    float last = (cx * real_of(s[mpmsvd_B + 6u]) + cy * real_of(s[mpmsvd_B + 7u]) + cz * real_of(s[mpmsvd_B + 8u])) * scale;
    for (uint c = 0u; c < 3u; c++) {
        for (uint r = 0u; r < 3u; r++) {
            s[mpmsvd_V + r * 3u + c] = s[mpmsvd_W + c * 3u + r];
        }
    }
    if (mpmsvd_det(s, mpmsvd_V) < 0.0f) {
        last = 0.0f - last;
        for (uint r = 0u; r < 3u; r++) {
            s[mpmsvd_V + r * 3u + 2u] = word_of(0.0f - real_of(s[mpmsvd_V + r * 3u + 2u]));
        }
    }
    s[mpmsvd_S + 2u] = word_of(last);
}

template <typename S_>
static void mpmsvd_join(S_ s, float x, float y, float z, uint to) {
    for (uint r = 0u; r < 3u; r++) {
        float a = real_of(s[mpmsvd_U + r * 3u]) * x;
        float b = real_of(s[mpmsvd_U + r * 3u + 1u]) * y;
        float c = real_of(s[mpmsvd_U + r * 3u + 2u]) * z;
        s[to + r * 3u] = word_of(a * real_of(s[mpmsvd_V]) + b * real_of(s[mpmsvd_V + 1u]) + c * real_of(s[mpmsvd_V + 2u]));
        s[to + r * 3u + 1u] = word_of(a * real_of(s[mpmsvd_V + 3u]) + b * real_of(s[mpmsvd_V + 4u]) + c * real_of(s[mpmsvd_V + 5u]));
        s[to + r * 3u + 2u] = word_of(a * real_of(s[mpmsvd_V + 6u]) + b * real_of(s[mpmsvd_V + 7u]) + c * real_of(s[mpmsvd_V + 8u]));
    }
}

static float mpmmatter_flow(float two, float a, float n, float r) {
    float high = r / two;
    if (!(a > 1e-12f) || !(high > 1e-18f)) {
        return high;
    }
    float low = 0.0f;
    float x = 0.5f * high;
    for (uint i = 0u; i < 14u; i++) {
        float p = num_pow(x, n);
        float g = two * x + a * p - r;
        if (num_abs(g) <= 1e-10f * r) {
            return x;
        }
        if (g < 0.0f) {
            low = x;
        } else {
            high = x;
        }
        float next = x - g / (two + a * n * (p / num_max(x, 1e-30f)));
        if (next > low && next < high) {
            x = next;
        } else {
            x = 0.5f * (low + high);
        }
    }
    return x;
}

template <typename S_, typename W_>
static float mpmmatter_settle(S_ s, W_ w, uint at, float before, float dt) {
    mpmsvd_split(s);
    float mu = real_of(w[at + mpmmatter_MU]);
    float lambda = real_of(w[at + mpmmatter_LAMBDA]);
    float p0 = real_of(w[at + 4u]);
    float p1 = real_of(w[at + 5u]);
    float p2 = real_of(w[at + 6u]);
    float x = real_of(s[mpmsvd_S]);
    float y = real_of(s[mpmsvd_S + 1u]);
    float z = real_of(s[mpmsvd_S + 2u]);
    float jp = num_clamp(before, 0.1f, 10.0f);
    uint kind = w[at + mpmmatter_KIND];
    if (kind == 1u) {
        x = num_clamp(x, 0.0001f, 100.0f);
        y = num_clamp(y, 0.0001f, 100.0f);
        z = num_clamp(z, 0.0001f, 100.0f);
        float all = x * y * z;
        x = num_clamp(x, 1.0f - p1, 1.0f + p2);
        y = num_clamp(y, 1.0f - p1, 1.0f + p2);
        z = num_clamp(z, 1.0f - p1, 1.0f + p2);
        float j = x * y * z;
        jp = num_clamp(jp * (all / j), 0.1f, 10.0f);
        float h = num_clamp(num_exp(p0 * (1.0f - jp)), 0.1f, 5.0f);
        mu = mu * h;
        float v = lambda * h * (j - 1.0f) * j;
        mpmsvd_even(s, mpmsvd_U, 2.0f * mu * (x - 1.0f) * x + v, 2.0f * mu * (y - 1.0f) * y + v, 2.0f * mu * (z - 1.0f) * z + v, mpmmatter_TAU);
        mpmsvd_join(s, x, y, z, mpmsvd_F);
        return jp;
    }
    if (kind == 3u) {
        x = num_clamp(x, -10.0f, 10.0f);
        y = num_clamp(y, -10.0f, 10.0f);
        z = num_clamp(z, -10.0f, 10.0f);
        float j = num_clamp(x * y * z, 0.05f, 20.0f);
        float v = lambda * (j - 1.0f) * j;
        mpmsvd_even(s, mpmsvd_U, 2.0f * mu * (x - 1.0f) * x + v, 2.0f * mu * (y - 1.0f) * y + v, 2.0f * mu * (z - 1.0f) * z + v, mpmmatter_TAU);
        mpmsvd_join(s, x, y, z, mpmsvd_F);
        return jp;
    }
    float least = 0.0001f;
    if (kind == 2u) {
        least = 0.001f;
    }
    x = num_log(num_clamp(x, least, 100.0f));
    y = num_log(num_clamp(y, least, 100.0f));
    z = num_log(num_clamp(z, least, 100.0f));
    if (((kind == 0u) && before > 1.0f) && mesh_finite(before)) {
        float shift = num_log(num_min(before, 10000.0f)) / 3.0f;
        x = x + shift;
        y = y + shift;
        z = z + shift;
    }
    float sum = x + y + z;
    float mean = sum / 3.0f;
    float hx = x - mean;
    float hy = y - mean;
    float hz = z - mean;
    float shear = sqrt(hx * hx + hy * hy + hz * hz);
    float after = sum;
    if (kind == 0u) {
        float open = sum - real_of(w[at + mpmmatter_EXTRA + 1u]);
        if (open >= 0.0f) {
            x = 0.0f;
            y = 0.0f;
            z = 0.0f;
            after = 0.0f;
        } else if (shear > 1e-12f) {
            float over = shear + real_of(w[at + mpmmatter_EXTRA]) * open;
            float smooth = real_of(w[at + mpmmatter_EXTRA + 2u]);
            if (smooth >= 0.0f) {
                over = shear - smooth;
            }
            if (over > 0.0f) {
                float keep = num_max(0.0f, (shear - over) / shear);
                x = hx * keep + mean;
                y = hy * keep + mean;
                z = hz * keep + mean;
                after = x + y + z;
            }
        }
    } else {
        float trial = 2.0f * mu * shear;
        float rest = sqrt(2.0f) * p0;
        float keep = 1.0f;
        if (trial > rest && trial > 1e-12f) {
            float r = trial - rest;
            float d = r / (2.0f * mu);
            if (p1 > 1e-09f && dt > 1e-12f) {
                d = mpmmatter_flow(2.0f * mu, sqrt(2.0f) * p1 * num_pow(sqrt(2.0f) / dt, p2), p2, r);
            }
            keep = num_max(0.0f, (trial - 2.0f * mu * d) / trial);
        }
        after = num_clamp(sum, -0.5f, real_of(w[at + mpmmatter_EXTRA]));
        x = hx * keep + after / 3.0f;
        y = hy * keep + after / 3.0f;
        z = hz * keep + after / 3.0f;
    }
    float v = lambda * after;
    mpmsvd_even(s, mpmsvd_U, 2.0f * mu * x + v, 2.0f * mu * y + v, 2.0f * mu * z + v, mpmmatter_TAU);
    mpmsvd_join(s, num_exp(x), num_exp(y), num_exp(z), mpmsvd_F);
    if (kind == 0u) {
        return num_exp(num_clamp(sum - after, 0.0f, num_log(10000.0f)));
    }
    return num_clamp(jp * num_exp(num_clamp(sum - after, -2.0f, 2.0f)), 0.1f, 10.0f);
}

template <typename W_, typename SEND_, typename LIST_, typename CELLS_, typename S_>
static void mpm_k_settle(W_ w, SEND_ send, LIST_ list, CELLS_ cells, S_ s, float dt, uint index_) {
    float dx = real_of(w[mpm_OWN + mpm_CELL]);
    float inverse = 1.0f / dx;
    float push4 = -4.0f * dt * inverse * inverse;
    float ox = real_of(w[mpm_OWN + mpm_ORIGIN]);
    float oy = real_of(w[mpm_OWN + mpm_ORIGIN + 1u]);
    float oz = real_of(w[mpm_OWN + mpm_ORIGIN + 2u]);
    uint matters = w[mpm_MATTERS_AT];
    uint p = w[liquid_particlesAt];
    uint at_ = index_;
    p = p + index_ * mpm_PARTICLE;
    uint n = at_;
    for (uint r = 0u; r < 3u; r++) {
        uint c = p + mpm_AFFINE + r * 3u;
        float a = dt * real_of(w[c]);
        float b = dt * real_of(w[c + 1u]);
        float d = dt * real_of(w[c + 2u]);
        if (r == 0u) {
            a = a + 1.0f;
        }
        if (r == 1u) {
            b = b + 1.0f;
        }
        if (r == 2u) {
            d = d + 1.0f;
        }
        s[r * 3u] = word_of(a * real_of(w[p + 13u]) + b * real_of(w[p + 16u]) + d * real_of(w[p + 19u]));
        s[r * 3u + 1u] = word_of(a * real_of(w[p + 14u]) + b * real_of(w[p + 17u]) + d * real_of(w[p + 20u]));
        s[r * 3u + 2u] = word_of(a * real_of(w[p + 15u]) + b * real_of(w[p + 18u]) + d * real_of(w[p + 21u]));
    }
    w[p + mpm_PACKED] = word_of(mpmmatter_settle(s, w, matters + w[p + mpm_KIND] * mpm_MATTER, real_of(w[p + mpm_PACKED]), dt));
    for (uint i = 0u; i < 9u; i++) {
        w[p + mpm_SHAPE + i] = s[i];
    }
    float mass = real_of(w[p + mpm_MASS]);
    float k = push4 * real_of(w[p + mpm_VOLUME]);
    uint t = mpmmatter_TAU;
    float a00 = k * real_of(s[t]) + mass * real_of(w[p + 22u]);
    float a01 = k * real_of(s[t + 1u]) + mass * real_of(w[p + 23u]);
    float a02 = k * real_of(s[t + 2u]) + mass * real_of(w[p + 24u]);
    float a10 = k * real_of(s[t + 3u]) + mass * real_of(w[p + 25u]);
    float a11 = k * real_of(s[t + 4u]) + mass * real_of(w[p + 26u]);
    float a12 = k * real_of(s[t + 5u]) + mass * real_of(w[p + 27u]);
    float a20 = k * real_of(s[t + 6u]) + mass * real_of(w[p + 28u]);
    float a21 = k * real_of(s[t + 7u]) + mass * real_of(w[p + 29u]);
    float a22 = k * real_of(s[t + 8u]) + mass * real_of(w[p + 30u]);
    float mx = mass * real_of(w[p + mpm_SPEED]);
    float my = mass * real_of(w[p + mpm_SPEED + 1u]);
    float mz = mass * real_of(w[p + mpm_SPEED + 2u]);
    float x = (real_of(w[p]) - ox) * inverse;
    float y = (real_of(w[p + 1u]) - oy) * inverse;
    float z = (real_of(w[p + 2u]) - oz) * inverse;
    mpm_send(w, send + SEND * index_, list, cells, index_, float3(x, y, z), float4(mass, mx, my, mz), float3(a00, a10, a20), float3(a01, a11, a21), float3(a02, a12, a22));
}

template <typename W_>
static float3 mpm_at3(W_ w, uint at) {
    return float3(real_of(w[at]), real_of(w[at + 1u]), real_of(w[at + 2u]));
}

template <typename W_>
static uint liquid_solidWord(uint slot, W_ w) {
    return w[liquid_solidsAt] + slot * liquid_solidWords;
}

template <typename W_>
static float3 liquid_toLocal(W_ w, uint at, float3 p) {
    float x = p.x - real_of(w[at + liquid_solidPlace]);
    float y = p.y - real_of(w[at + liquid_solidPlace + 1u]);
    float z = p.z - real_of(w[at + liquid_solidPlace + 2u]);
    uint t = at + liquid_solidTurn;
    return float3(real_of(w[t]) * x + real_of(w[t + 3u]) * y + real_of(w[t + 6u]) * z, real_of(w[t + 1u]) * x + real_of(w[t + 4u]) * y + real_of(w[t + 7u]) * z, real_of(w[t + 2u]) * x + real_of(w[t + 5u]) * y + real_of(w[t + 8u]) * z);
}

static float liquid_corner2(float x, float y) {
    if (x <= 0.0f && y <= 0.0f) {
        return num_max(x, y);
    }
    if (x <= 0.0f) {
        return y;
    }
    if (y <= 0.0f) {
        return x;
    }
    return sqrt(x * x + y * y);
}

template <typename W_>
static float liquid_sample(W_ w, uint start, uint nx, uint ny, uint nz, float gx, float gy, float gz) {
    float x = gx;
    float y = gy;
    float z = gz;
    if (!(x > 0.0f)) {
        x = 0.0f;
    }
    if (!(y > 0.0f)) {
        y = 0.0f;
    }
    if (!(z > 0.0f)) {
        z = 0.0f;
    }
    if (x > float(nx - 1u)) {
        x = float(nx - 1u);
    }
    if (y > float(ny - 1u)) {
        y = float(ny - 1u);
    }
    if (z > float(nz - 1u)) {
        z = float(nz - 1u);
    }
    uint i = uint(x);
    uint j = uint(y);
    uint k = uint(z);
    uint dx = 0u;
    uint dy = 0u;
    uint dz = 0u;
    if (i + 1u < nx) {
        dx = 1u;
    }
    if (j + 1u < ny) {
        dy = nx;
    }
    if (k + 1u < nz) {
        dz = nx * ny;
    }
    float tx = x - float(i);
    float ty = y - float(j);
    float tz = z - float(k);
    uint a = start + (k * ny + j) * nx + i;
    uint b = a + dy;
    uint c = a + dz;
    uint d = c + dy;
    float va = real_of(w[a]);
    float vb = real_of(w[b]);
    float vc = real_of(w[c]);
    float vd = real_of(w[d]);
    va = va + (real_of(w[a + dx]) - va) * tx;
    vb = vb + (real_of(w[b + dx]) - vb) * tx;
    vc = vc + (real_of(w[c + dx]) - vc) * tx;
    vd = vd + (real_of(w[d + dx]) - vd) * tx;
    va = va + (vb - va) * ty;
    vc = vc + (vd - vc) * ty;
    return va + (vc - va) * tz;
}

template <typename W_>
static float liquid_fieldAt(W_ w, uint start, float3 p) {
    uint nx = w[start];
    uint ny = w[start + 1u];
    uint nz = w[start + 2u];
    float h = real_of(w[start + 4u]);
    return liquid_sample(w, start + 16u, nx, ny, nz, (p.x - real_of(w[start + 5u])) / h - 0.5f, (p.y - real_of(w[start + 6u])) / h - 0.5f, (p.z - real_of(w[start + 7u])) / h - 0.5f);
}

template <typename W_>
far_call static float liquid_distance(W_ w, uint at, float3 p) {
    uint shape = w[at + liquid_solidShape];
    float a = real_of(w[at + liquid_solidSizes]);
    float b = real_of(w[at + liquid_solidSizes + 1u]);
    float c = real_of(w[at + liquid_solidSizes + 2u]);
    float d = real_of(w[at + liquid_solidSizes + 3u]);
    if (shape == 0u) {
        return sqrt(p.x * p.x + p.y * p.y + p.z * p.z) - a;
    }
    if (shape == 6u) {
        float y = num_max(0.0f, num_abs(p.y) - b);
        return sqrt(p.x * p.x + y * y + p.z * p.z) - a;
    }
    if (shape == 1u) {
        float x = num_abs(p.x) - a;
        float y = num_abs(p.y) - b;
        float z = num_abs(p.z) - c;
        float ox = num_max(x, 0.0f);
        float oy = num_max(y, 0.0f);
        float oz = num_max(z, 0.0f);
        return sqrt(ox * ox + oy * oy + oz * oz) + num_min(num_max(x, num_max(y, z)), 0.0f);
    }
    if (shape == 2u) {
        return liquid_corner2(sqrt(p.x * p.x + p.z * p.z) - a, num_abs(p.y) - b);
    }
    if (shape == 3u) {
        float r = sqrt(p.x * p.x + p.z * p.z);
        float outer = liquid_corner2(r - (a + b), num_abs(p.y - 0.5f * c) - 0.5f * c);
        float hollow = liquid_corner2(r - a, d - p.y);
        return num_max(outer, 0.0f - hollow);
    }
    if (shape == 4u) {
        return a * p.x + b * p.y + c * p.z - d;
    }
    float v = liquid_fieldAt(w, w[liquid_fieldsAt] + w[at + liquid_solidField], p);
    if (fluid_finite(v)) {
        return v;
    }
    return 1.0f;
}

template <typename W_>
static float3 liquid_turned(W_ w, uint at, float3 v) {
    uint t = at + liquid_solidTurn;
    return float3(real_of(w[t]) * v.x + real_of(w[t + 1u]) * v.y + real_of(w[t + 2u]) * v.z, real_of(w[t + 3u]) * v.x + real_of(w[t + 4u]) * v.y + real_of(w[t + 5u]) * v.z, real_of(w[t + 6u]) * v.x + real_of(w[t + 7u]) * v.y + real_of(w[t + 8u]) * v.z);
}

static float vec_length(float3 a) {
    return sqrt(vec_dot(a, a));
}

static float3 liquid_unitOr(float3 v, float3 other) {
    float n = vec_length(v);
    if (n > 1e-08f && fluid_finite(n)) {
        return vec_mul(v, 1.0f / n);
    }
    return other;
}

template <typename W_>
static float3 liquid_read(W_ w, uint at) {
    return float3(real_of(w[at]), real_of(w[at + 1u]), real_of(w[at + 2u]));
}

template <typename W_>
static float3 liquid_normal(W_ w, uint at, float3 p, float eps) {
    float3 up = float3(0.0f, 1.0f, 0.0f);
    if (w[at + liquid_solidShape] == 0u) {
        return liquid_unitOr(p, up);
    }
    if (w[at + liquid_solidShape] == 4u) {
        return liquid_read(w, at + liquid_solidSizes);
    }
    float e = num_max(eps, 1e-05f);
    float x = liquid_distance(w, at, float3(p.x + e, p.y, p.z)) - liquid_distance(w, at, float3(p.x - e, p.y, p.z));
    float y = liquid_distance(w, at, float3(p.x, p.y + e, p.z)) - liquid_distance(w, at, float3(p.x, p.y - e, p.z));
    float z = liquid_distance(w, at, float3(p.x, p.y, p.z + e)) - liquid_distance(w, at, float3(p.x, p.y, p.z - e));
    return liquid_unitOr(float3(x, y, z), up);
}

template <typename W_>
static float3 liquid_speedAt(W_ w, uint at, float3 p) {
    return vec_add(liquid_read(w, at + liquid_solidMoving), vec_cross(liquid_read(w, at + liquid_solidSpin), vec_sub(p, liquid_read(w, at + liquid_solidPlace))));
}

static float3 mpm_touch(float3 v, float3 c, float3 n, float friction) {
    float x = v.x - c.x;
    float y = v.y - c.y;
    float z = v.z - c.z;
    float into = x * n.x + y * n.y + z * n.z;
    if (into >= 0.0f) {
        return v;
    }
    x = x - into * n.x;
    y = y - into * n.y;
    z = z - into * n.z;
    float slide = sqrt(x * x + y * y + z * z);
    float grip = 0.0f - friction * into;
    if (slide <= grip || slide <= 1e-15f) {
        return c;
    }
    float k = 1.0f - grip / slide;
    return float3(c.x + x * k, c.y + y * k, c.z + z * k);
}

template <typename W_>
static float3 mpm_touchSolid(W_ w, uint at, float3 p, float3 n, float3 v) {
    float3 c = liquid_speedAt(w, at, p);
    if (w[at + mpm_STICKY] == 1u) {
        return c;
    }
    return mpm_touch(v, c, n, real_of(w[at + liquid_friction]));
}

template <typename W_, typename SUMS__>
static void mpm_k_drive(W_ w, SUMS__ sums_, float dt, uint index_, uint total_) {
    float dx = real_of(w[mpm_OWN + mpm_CELL]);
    float3 o = mpm_at3(w, mpm_OWN + mpm_ORIGIN);
    float3 fall = vec_mul(mpm_at3(w, mpm_OWN + mpm_GRAVITY), dt);
    uint pad = w[mpm_OWN + mpm_PAD];
    uint nx = w[mpm_OWN + mpm_NX];
    uint ny = w[mpm_OWN + mpm_NY];
    uint nz = w[mpm_OWN + mpm_NZ];
    float rub = real_of(w[mpm_OWN + mpm_WALL_FRICTION]);
    float3 still = float3(0.0f, 0.0f, 0.0f);
    uint solids = w[liquid_solids];
    uint at_ = index_;
    uint active = 0u;
    uint i = at_ % (nx);
    at_ = at_ / (nx);
    uint j = at_ % (ny);
    at_ = at_ / (ny);
    uint k = at_;
    uint g = mpm_GRID + ((k * ny + j) * nx + i) * mpm_NODE;
    float m = real_of(w[g]);
    if (m > 1e-20f) {
        active = active + 1u;
        float3 v = float3(real_of(w[g + 1u]) / m + fall.x, real_of(w[g + 2u]) / m + fall.y, real_of(w[g + 3u]) / m + fall.z);
        if (solids > 0u) {
            float3 p = float3(o.x + float(i) * dx, o.y + float(j) * dx, o.z + float(k) * dx);
            for (uint s = 0u, s_end = solids; s < s_end; s++) {
                uint at = liquid_solidWord(s, w);
                float3 q = liquid_toLocal(w, at, p);
                if (liquid_distance(w, at, q) < 0.0f) {
                    float3 normal = liquid_turned(w, at, liquid_normal(w, at, q, 0.1f * dx));
                    v = mpm_touchSolid(w, at, p, normal, v);
                }
            }
        }
        if (i < pad) {
            v = mpm_touch(v, still, float3(1.0f, 0.0f, 0.0f), rub);
        } else if (i >= nx - pad) {
            v = mpm_touch(v, still, float3(-1.0f, 0.0f, 0.0f), rub);
        }
        if (j < pad) {
            if (w[mpm_OWN + mpm_STICKY_FLOOR] == 1u) {
                v = still;
            } else {
                v = mpm_touch(v, still, float3(0.0f, 1.0f, 0.0f), rub);
            }
        } else if (j >= ny - pad) {
            v = mpm_touch(v, still, float3(0.0f, -1.0f, 0.0f), rub);
        }
        if (k < pad) {
            v = mpm_touch(v, still, float3(0.0f, 0.0f, 1.0f), rub);
        } else if (k >= nz - pad) {
            v = mpm_touch(v, still, float3(0.0f, 0.0f, -1.0f), rub);
        }
        w[g + 1u] = word_of(v.x);
        w[g + 2u] = word_of(v.y);
        w[g + 3u] = word_of(v.z);
    }
    sums_[0u * total_ + index_] = active;
}

static uint mpm_least(uint a, uint b) {
    if (a < b) {
        return a;
    }
    return b;
}

static uint mpm_first(float x, uint n) {
    float b = x - 0.5f;
    if (!(b > 0.0f)) {
        return 0u;
    }
    return mpm_least(uint(b), n - 3u);
}

template <typename W_>
static void mpm_k_gather(W_ w, float dt, uint index_) {
    float dx = real_of(w[mpm_OWN + mpm_CELL]);
    float inverse = 1.0f / dx;
    float four = 4.0f * inverse * inverse;
    float ox = real_of(w[mpm_OWN + mpm_ORIGIN]);
    float oy = real_of(w[mpm_OWN + mpm_ORIGIN + 1u]);
    float oz = real_of(w[mpm_OWN + mpm_ORIGIN + 2u]);
    uint nx = w[mpm_OWN + mpm_NX];
    uint ny = w[mpm_OWN + mpm_NY];
    uint nz = w[mpm_OWN + mpm_NZ];
    uint solids = w[liquid_solids];
    uint p = w[liquid_particlesAt];
    uint at_ = index_;
    p = p + index_ * mpm_PARTICLE;
    uint n = at_;
    float x = (real_of(w[p]) - ox) * inverse;
    float y = (real_of(w[p + 1u]) - oy) * inverse;
    float z = (real_of(w[p + 2u]) - oz) * inverse;
    uint bx = mpm_first(x, nx);
    uint by = mpm_first(y, ny);
    uint bz = mpm_first(z, nz);
    float fx = x - float(bx);
    float fy = y - float(by);
    float fz = z - float(bz);
    float u0 = 0.5f * (1.5f - fx) * (1.5f - fx);
    float u1 = 0.75f - (fx - 1.0f) * (fx - 1.0f);
    float u2 = 0.5f * (fx - 0.5f) * (fx - 0.5f);
    float x0 = (0.0f - fx) * dx;
    float x1 = (1.0f - fx) * dx;
    float x2 = (2.0f - fx) * dx;
    float vx = 0.0f;
    float vy = 0.0f;
    float vz = 0.0f;
    float c0 = 0.0f;
    float c1 = 0.0f;
    float c2 = 0.0f;
    float c3 = 0.0f;
    float c4 = 0.0f;
    float c5 = 0.0f;
    float c6 = 0.0f;
    float c7 = 0.0f;
    float c8 = 0.0f;
    for (uint dk = 0u; dk < 3u; dk++) {
        float ez = (float(dk) - fz) * dx;
        float wz = 0.75f - (fz - 1.0f) * (fz - 1.0f);
        if (dk == 0u) {
            wz = 0.5f * (1.5f - fz) * (1.5f - fz);
        }
        if (dk == 2u) {
            wz = 0.5f * (fz - 0.5f) * (fz - 0.5f);
        }
        for (uint dj = 0u; dj < 3u; dj++) {
            float ey = (float(dj) - fy) * dx;
            float wy = 0.75f - (fy - 1.0f) * (fy - 1.0f);
            if (dj == 0u) {
                wy = 0.5f * (1.5f - fy) * (1.5f - fy);
            }
            if (dj == 2u) {
                wy = 0.5f * (fy - 0.5f) * (fy - 0.5f);
            }
            wy = wy * wz;
            uint g = mpm_GRID + (((bz + dk) * ny + by + dj) * nx + bx) * mpm_NODE;
            float a = u0 * real_of(w[g + 1u]);
            float b = u1 * real_of(w[g + 5u]);
            float c = u2 * real_of(w[g + 9u]);
            float sum = (a + b + c) * wy;
            vx = vx + sum;
            c0 = c0 + (a * x0 + b * x1 + c * x2) * wy;
            c1 = c1 + sum * ey;
            c2 = c2 + sum * ez;
            a = u0 * real_of(w[g + 2u]);
            b = u1 * real_of(w[g + 6u]);
            c = u2 * real_of(w[g + 10u]);
            sum = (a + b + c) * wy;
            vy = vy + sum;
            c3 = c3 + (a * x0 + b * x1 + c * x2) * wy;
            c4 = c4 + sum * ey;
            c5 = c5 + sum * ez;
            a = u0 * real_of(w[g + 3u]);
            b = u1 * real_of(w[g + 7u]);
            c = u2 * real_of(w[g + 11u]);
            sum = (a + b + c) * wy;
            vz = vz + sum;
            c6 = c6 + (a * x0 + b * x1 + c * x2) * wy;
            c7 = c7 + sum * ey;
            c8 = c8 + sum * ez;
        }
    }
    w[p + 22u] = word_of(c0 * four);
    w[p + 23u] = word_of(c1 * four);
    w[p + 24u] = word_of(c2 * four);
    w[p + 25u] = word_of(c3 * four);
    w[p + 26u] = word_of(c4 * four);
    w[p + 27u] = word_of(c5 * four);
    w[p + 28u] = word_of(c6 * four);
    w[p + 29u] = word_of(c7 * four);
    w[p + 30u] = word_of(c8 * four);
    float3 to = float3(real_of(w[p]) + vx * dt, real_of(w[p + 1u]) + vy * dt, real_of(w[p + 2u]) + vz * dt);
    float3 v = float3(vx, vy, vz);
    for (uint s = 0u, s_end = solids; s < s_end; s++) {
        uint at = liquid_solidWord(s, w);
        float3 q = liquid_toLocal(w, at, to);
        float d = liquid_distance(w, at, q);
        if (d < 0.0f) {
            float3 normal = liquid_turned(w, at, liquid_normal(w, at, q, 0.1f * dx));
            v = mpm_touchSolid(w, at, to, normal, v);
            to = float3(to.x - normal.x * d, to.y - normal.y * d, to.z - normal.z * d);
        }
    }
    for (uint axis = 0u; axis < 3u; axis++) {
        uint n1 = w[mpm_OWN + axis];
        float corner = real_of(w[mpm_OWN + mpm_ORIGIN + axis]);
        float low = corner + (float(w[mpm_OWN + mpm_PAD]) - 0.98f) * dx;
        float high = corner + (float(n1 - w[mpm_OWN + mpm_PAD]) - 0.02f) * dx;
        float e = to.x;
        float f = v.x;
        if (axis == 1u) {
            e = to.y;
            f = v.y;
        }
        if (axis == 2u) {
            e = to.z;
            f = v.z;
        }
        if (e < low) {
            e = low;
            if (f < 0.0f) {
                f = 0.0f;
            }
        }
        if (e > high) {
            e = high;
            if (f > 0.0f) {
                f = 0.0f;
            }
        }
        w[p + axis] = word_of(e);
        w[p + mpm_SPEED + axis] = word_of(f);
    }
}

static void mpm_send(device uint *w, device uint *to, device uint *list, device uint *cells, uint index_, float3 at, float4 load, float3 x, float3 y, float3 z) {
    vec_store(to, 0, at);
    to[3] = word_of(load.x);
    vec_store(to, 4, load.yzw);
    vec_store(to, 7, x);
    vec_store(to, 10, y);
    vec_store(to, 13, z);
    uint nx = w[mpm_OWN + mpm_NX], ny = w[mpm_OWN + mpm_NY], nz = w[mpm_OWN + mpm_NZ];
    uint cell = (mpm_first(at.z, nz) * ny + mpm_first(at.y, ny)) * nx + mpm_first(at.x, nx);
    cells[index_] = cell;
    atomic_fetch_add_explicit((device atomic_uint *)(list + cell), 1u, memory_order_relaxed);
}

// `next` starts as a copy of the starts.
// @kernel binPlace: list=buffer cells=buffer next=buffer n=whole
static void mpm_binPlace(device uint *list, device uint *cells, device uint *next, uint n, uint index_) {
    list[n + 2 + atomic_fetch_add_explicit((device atomic_uint *)(next + cells[index_]), 1u, memory_order_relaxed)] = index_;
}

// The threads above came in any order. This brings back the one of the particles.
// @kernel binSort: list=buffer n=whole
static void mpm_binSort(device uint *list, uint n, uint index_) {
    uint from = list[index_], to = list[index_ + 1];
    device uint *item = list + n + 2;
    for (uint i = from + 1; i < to; i++) {
        uint own = item[i], at = i;
        for (; at > from && item[at - 1] > own; at--) item[at] = item[at - 1];
        item[at] = own;
    }
}

// The weight of node number `one` of three, f cells after the first.
static float mpm_weight(uint one, float f) {
    if (one == 1) return 0.75f - (f - 1.f) * (f - 1.f);
    float d = one == 0 ? 1.5f - f : f - 0.5f;
    return 0.5f * d * d;
}

// The second half of mpm.scatter from the side of a node.
// @kernel lay: w=buffer list=buffer send=buffer n=whole
static void mpm_lay(device uint *w, device uint *list, device uint *send, uint n, uint index_) {
    uint3 size = vec_words(w, mpm_OWN + mpm_NX), g = uint3(index_ % size.x, index_ / size.x % size.y, index_ / size.x / size.y);
    float dx = real_of(w[mpm_OWN + mpm_CELL]);
    uint3 low = g - min(g, 2), high = min(g, size - 3);
    float4 sum = 0.f;
    for (uint k = low.z; k <= high.z; k++)
        for (uint j = low.y; j <= high.y; j++) {
            uint row = (k * size.y + j) * size.x;
            for (uint i = low.x; i <= high.x; i++) {
                uint3 one = g - uint3(i, j, k);
                for (uint t = list[row + i], end = list[row + i + 1]; t < end; t++) {
                    device uint *p = send + SEND * list[n + 2 + t];
                    float3 f = vec_load(p, 0) - float3(i, j, k), d = (float3(one) - f) * dx;
                    float share = mpm_weight(one.x, f.x) * mpm_weight(one.y, f.y) * mpm_weight(one.z, f.z);
                    sum.x += share * real_of(p[3]);
                    sum.yzw += share * (vec_load(p, 4) + vec_load(p, 7) * d.x + vec_load(p, 10) * d.y + vec_load(p, 13) * d.z);
                }
            }
        }
    uint to = mpm_GRID + index_ * mpm_NODE;
    w[to] = word_of(sum.x);
    vec_store(w, to + 1, sum.yzw);
}

// kernel settle: w=buffer send=buffer list=buffer cells=buffer dt=real
kernel void settle(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], device uint *buffer3 [[buffer(3)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    uint own_s[57];
    mpm_k_settle(buffer0, buffer1, buffer2, buffer3, own_s, real_of(words_[0]), index_);
}

// kernel drive: w=buffer sums_=buffer dt=real
kernel void drive(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    mpm_k_drive(buffer0, buffer1, real_of(words_[0]), index_, total_);
}

// kernel gather: w=buffer dt=real
kernel void gather(device uint *buffer0 [[buffer(0)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    mpm_k_gather(buffer0, real_of(words_[0]), index_);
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

// kernel binPlace: list=buffer cells=buffer next=buffer n=whole
kernel void binPlace(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    mpm_binPlace(buffer0, buffer1, buffer2, words_[0], index_);
}

// kernel binSort: list=buffer n=whole
kernel void binSort(device uint *buffer0 [[buffer(0)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    mpm_binSort(buffer0, words_[0], index_);
}

// kernel lay: w=buffer list=buffer send=buffer n=whole
kernel void lay(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    mpm_lay(buffer0, buffer1, buffer2, words_[0], index_);
}
