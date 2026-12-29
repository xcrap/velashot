// Made by solve.py from solve_core.metal, solve_surface_core.metal and the
// packages below. Do not edit: change those and run it again.
// from 6905853bfba95c06b390abd2baa3cb72cb288709: fluid fluidsurface mesh num sdf solve vec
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

constant uint fluid_cloudHead = 8u;
constant uint fluid_hashCells = 3u;
constant uint fluid_hashHead = 4u;
constant uint fluid_hashInverse = 0u;
constant uint fluid_hashMask = 1u;
constant uint fluid_hashNext = 2u;
constant uint fluid_radiusAt = 3u;
constant uint fluid_velocityAt = 5u;
constant uint fluidsurface_bricksAt = 8u;
constant uint fluidsurface_centering = 4u;
constant uint fluidsurface_gridAt = 7u;
constant uint fluidsurface_hashAt = 5u;
constant uint fluidsurface_kernelBox = 3u;
constant uint fluidsurface_kernelCount = 3u;
constant uint fluidsurface_kernelMap = 6u;
constant uint fluidsurface_kernelRadius = 13u;
constant uint fluidsurface_kernelWeight = 12u;
constant uint fluidsurface_kernelWords = 14u;
constant uint fluidsurface_kernelsAt = 4u;
constant uint fluidsurface_lanesAt = 17u;
constant uint fluidsurface_longest = 5u;
constant uint fluidsurface_looseScale = 7u;
constant uint fluidsurface_mapAt = 11u;
constant uint fluidsurface_packedAt = 8u;
constant uint fluidsurface_packedScale = 6u;
constant uint fluidsurface_planLevel = 15u;
constant uint fluidsurface_planReach = 16u;
constant uint fluidsurface_reach = 1u;
constant uint fluidsurface_reachAt = 13u;
constant uint fluidsurface_speedsAt = 12u;
constant uint fluidsurface_valuesAt = 10u;
constant float sdf_axisEpsilon = 1e-20f;
constant uint sdf_brick = 8u;
constant uint sdf_high = 6u;
constant uint sdf_iso = 9u;
constant uint sdf_low = 3u;
constant uint sdf_nx = 0u;
constant uint sdf_ny = 1u;
constant uint sdf_nz = 2u;

// The surface of packages/fluidsurface: what works in another way on the GPU than in the
// package. The kernels, their sums and the normals come from the package. Written by hand
// are the index of the particles, sums that do not depend on the order of the threads, and
// the numbers of vertices and triangles, which on the CPU follow from one after another.
//
// Two buffers have layouts of the CPU: `s` is a prepared surface, with some words more in
// its head, and `m` a mesh. An index has the layout of fluid.index.

// More words of a prepared surface: where the sums in fixed point start, and how many units
// of theirs make 1, for the first of the lanes and for the others.
constant uint coat_fixedAt = 18, coat_first = 19, coat_rest = 20;

// ---- For the package ----

static uint fluid_slot(int x, int y, int z) {
    uint h = uint(x) * 0x9E3779B1u ^ uint(y) * 0x85EBCA77u ^ uint(z) * 0xC2B2AE3Du;
    return h ^ h >> 15;
}

// The list of neighbors only counts them here: the second loop walks over them again.
static void solve_clear(thread uint *list) { list[0] = 0; }
static void solve_push(thread uint *list, uint) { list[0]++; }
static void vec_append(thread uint *, float3) {}

// Sums in fixed point with 64 bits, so that every order of the kernels gives the same one.
static void coat_add(device uint *s, uint to, float x) {
    uint word = to - s[fluidsurface_valuesAt];
    long v = long(rint(x * real_of(s[word % s[fluidsurface_lanesAt] ? coat_rest : coat_first])));
    device atomic_uint *at = (device atomic_uint *)(s + s[coat_fixedAt] + 2 * word);
    uint low = uint(v), high = uint(ulong(v) >> 32), old = atomic_fetch_add_explicit(at, low, memory_order_relaxed);
    if (old + low < old) high++;
    if (high) atomic_fetch_add_explicit(at + 1, high, memory_order_relaxed);
}

// A vertex goes to its own place in the mesh. `finish` gives it a normal later.
struct Place { device uint *m; uint id, uvs; };
constant uint sdf_noKey = 0;
static bool sdf_finite(float x) { return fluid_finite(x); }
static uint sdf_key(uint, uint, uint, uint) { return 0; }
static uint sdf_edgeCorner(uint e) { return uint(0x321054106420ul >> (e * 4)) & 15; }
template <typename G_> static uint sdf_vertex(Place v, G_ g, float3 p, float3 n, uint key);

template <typename O_>
static float fluidsurface_real(O_ o, uint word) {
    return real_of(o[word]);
}

template <typename C_>
static float3 fluid_position(C_ c, uint i) {
    return vec_load(c, fluid_cloudHead + i * c[1u]);
}

static int fluid_cellOf(float x, float inverse) {
    return int(num_clamp(num_floor(x * inverse), -4e+18f, 4e+18f));
}

template <typename C_>
static float fluid_radius(C_ c, uint i) {
    return real_of(c[fluid_cloudHead + i * c[1u] + fluid_radiusAt]);
}

template <typename H_>
static uint fluid_seek(H_ h, uint from, int x, int y, int z) {
    uint one = from;
    while (one != 0u) {
        uint at = h[fluid_hashCells] + (one - 1u) * 3u;
        if (((h[at] == uint(x)) && (h[at + 1u] == uint(y))) && (h[at + 2u] == uint(z))) {
            return one;
        }
        one = h[h[fluid_hashNext] + one - 1u];
    }
    return 0u;
}

template <typename H_>
static uint fluid_first(H_ h, int x, int y, int z) {
    return fluid_seek(h, h[fluid_hashHead + (fluid_slot(x, y, z) & h[fluid_hashMask])], x, y, z);
}

template <typename H_>
static uint fluid_after(H_ h, uint one, int x, int y, int z) {
    return fluid_seek(h, h[h[fluid_hashNext] + one - 1u], x, y, z);
}

template <typename A_, typename V_>
static void fluidsurface_turn(A_ a, V_ v, uint p, uint q) {
    float app = real_of(a[p * 3u + p]);
    float aqq = real_of(a[q * 3u + q]);
    float apq = real_of(a[p * 3u + q]);
    float tau = (aqq - app) / (2.0f * apq);
    float t = 0.0f;
    if (num_abs(tau) > 3e+38f) {
        t = 0.5f / tau;
    } else if (tau >= 0.0f) {
        t = 1.0f / (tau + sqrt(1.0f + tau * tau));
    } else {
        t = -1.0f / (sqrt(1.0f + tau * tau) - tau);
    }
    float c = 1.0f / sqrt(1.0f + t * t);
    float s = t * c;
    uint r = 3u - p - q;
    float arp = real_of(a[r * 3u + p]);
    float arq = real_of(a[r * 3u + q]);
    a[p * 3u + p] = word_of(app - t * apq);
    a[q * 3u + q] = word_of(aqq + t * apq);
    a[p * 3u + q] = 0u;
    a[q * 3u + p] = 0u;
    a[r * 3u + p] = word_of(c * arp - s * arq);
    a[p * 3u + r] = a[r * 3u + p];
    a[r * 3u + q] = word_of(s * arp + c * arq);
    a[q * 3u + r] = a[r * 3u + q];
    for (uint row = 0u; row < 3u; row++) {
        float vp = real_of(v[p * 3u + row]);
        float vq = real_of(v[q * 3u + row]);
        v[p * 3u + row] = word_of(c * vp - s * vq);
        v[q * 3u + row] = word_of(s * vp + c * vq);
    }
}

template <typename A_, typename V_>
static void fluidsurface_trade(A_ a, V_ v, uint p, uint q) {
    if (real_of(a[p * 4u]) < real_of(a[q * 4u])) {
        uint t = a[p * 4u];
        a[p * 4u] = a[q * 4u];
        a[q * 4u] = t;
        for (uint r = 0u; r < 3u; r++) {
            t = v[p * 3u + r];
            v[p * 3u + r] = v[q * 3u + r];
            v[q * 3u + r] = t;
        }
    }
}

template <typename A_, typename V_>
static void fluidsurface_eigen(A_ a, V_ v) {
    for (uint i = 0u; i < 9u; i++) {
        v[i] = 0u;
    }
    for (uint i = 0u; i < 3u; i++) {
        v[i * 4u] = word_of(1.0f);
    }
    bool busy = true;
    uint round = 0u;
    while (busy && round < 24u) {
        uint p = 0u;
        uint q = 1u;
        float off = num_abs(real_of(a[1u]));
        if (num_abs(real_of(a[2u])) > off) {
            q = 2u;
            off = num_abs(real_of(a[2u]));
        }
        if (num_abs(real_of(a[5u])) > off) {
            p = 1u;
            q = 2u;
            off = num_abs(real_of(a[5u]));
        }
        float size = num_abs(real_of(a[0u])) + num_abs(real_of(a[4u])) + num_abs(real_of(a[8u]));
        if (off <= 1e-30f || off <= 1e-15f * size) {
            busy = false;
        } else {
            fluidsurface_turn(a, v, p, q);
        }
        round = round + 1u;
    }
    for (uint i = 0u; i < 3u; i++) {
        a[i * 4u] = word_of(num_max(0.0f, real_of(a[i * 4u])));
    }
    fluidsurface_trade(a, v, 0u, 1u);
    fluidsurface_trade(a, v, 1u, 2u);
    fluidsurface_trade(a, v, 0u, 1u);
}

template <typename OUT_>
static void fluidsurface_addTo(OUT_ out, uint at, float x) {
    out[at] = word_of(real_of(out[at]) + x);
}

template <typename OUT_>
static void fluidsurface_ball(OUT_ out, uint at, float r) {
    for (uint j = 0u; j < 9u; j++) {
        out[at + fluidsurface_kernelBox + j] = 0u;
    }
    for (uint j = 0u; j < 3u; j++) {
        out[at + fluidsurface_kernelBox + j] = word_of(r);
    }
    out[at + fluidsurface_kernelMap] = word_of(1.0f / r);
    out[at + fluidsurface_kernelMap + 3u] = word_of(1.0f / r);
    out[at + fluidsurface_kernelMap + 5u] = word_of(1.0f / r);
}

template <typename C_, typename H_, typename O_, typename NEAR_, typename A_, typename V_, typename OUT_>
static float fluidsurface_kernel(C_ c, H_ h, uint i, O_ o, NEAR_ near, A_ a, V_ v, OUT_ out, uint at) {
    float3 p = fluid_position(c, i);
    float far = real_of(o[fluidsurface_reach]);
    float inverse = real_of(h[fluid_hashInverse]);
    int x = fluid_cellOf(p.x, inverse) - 1;
    int y = fluid_cellOf(p.y, inverse) - 1;
    int z = fluid_cellOf(p.z, inverse) - 1;
    float ri = fluid_radius(c, i);
    solve_clear(near);
    float mx = 0.0f;
    float my = 0.0f;
    float mz = 0.0f;
    float sum = 0.0f;
    float dense = 0.0f;
    for (uint s = 0u; s < 27u; s++) {
        int cx = x + int(s % 3u);
        int cy = y + int(s / 3u % 3u);
        int cz = z + int(s / 9u);
        uint one = fluid_first(h, cx, cy, cz);
        while (one != 0u) {
            float3 d = vec_sub(fluid_position(c, one - 1u), p);
            float d2 = vec_dot(d, d);
            if (d2 < far * far) {
                float q = sqrt(d2) / far;
                float w = 1.0f - q * q * q;
                mx = mx + w * d.x;
                my = my + w * d.y;
                mz = mz + w * d.z;
                sum = sum + w;
                float u = 1.0f - d2 / (far * far);
                float rr = fluid_radius(c, one - 1u) / ri;
                dense = dense + rr * rr * rr * u * u * u;
                vec_append(near, d);
                solve_push(near, word_of(w));
            }
            one = fluid_after(h, one, cx, cy, cz);
        }
    }
    float bx = mx / sum;
    float by = my / sum;
    float bz = mz / sum;
    float k = real_of(o[fluidsurface_centering]);
    vec_store(out, at, float3(p.x + k * bx, p.y + k * by, p.z + k * bz));
    out[at + fluidsurface_kernelRadius] = word_of(ri);
    uint others = near[0] - 1u;
    if (others >= o[fluidsurface_packedAt]) {
        for (uint j = 0u; j < 9u; j++) {
            a[j] = 0u;
        }
        for (uint t = 0u; t < 27u; t++) for (uint one = fluid_first(h, x + int(t % 3u), y + int(t / 3u % 3u), z + int(t / 9u)); one != 0u; one = fluid_after(h, one, x + int(t % 3u), y + int(t / 3u % 3u), z + int(t / 9u))) {
            float3 d = vec_sub(fluid_position(c, one - 1u), p);
            float d2 = vec_dot(d, d);
            if (!(d2 < far * far)) continue;
            float q = sqrt(d2) / far;
            float w = (1.0f - q * q * q) / sum;
            float ux = (d.x - bx) / far;
            float uy = (d.y - by) / far;
            float uz = (d.z - bz) / far;
            a[0u] = word_of(real_of(a[0u]) + w * ux * ux);
            a[1u] = word_of(real_of(a[1u]) + w * ux * uy);
            a[2u] = word_of(real_of(a[2u]) + w * ux * uz);
            a[4u] = word_of(real_of(a[4u]) + w * uy * uy);
            a[5u] = word_of(real_of(a[5u]) + w * uy * uz);
            a[8u] = word_of(real_of(a[8u]) + w * uz * uz);
        }
        a[3u] = a[1u];
        a[6u] = a[2u];
        a[7u] = a[5u];
        fluidsurface_eigen(a, v);
        float s0 = sqrt(real_of(a[0u]));
        if (s0 > 1e-12f) {
            float s1 = num_max(sqrt(real_of(a[4u])), s0 / real_of(o[fluidsurface_longest]));
            float s2 = num_max(sqrt(real_of(a[8u])), s0 / real_of(o[fluidsurface_longest]));
            float scale = real_of(o[fluidsurface_packedScale]);
            float size = far * scale / num_pow(s0 * s1 * s2, 1.0f / 3.0f);
            for (uint j = 0u; j < 9u; j++) {
                out[at + fluidsurface_kernelBox + j] = 0u;
            }
            for (uint n = 0u; n < 3u; n++) {
                float axis = s0 * size;
                if (n == 1u) {
                    axis = s1 * size;
                }
                if (n == 2u) {
                    axis = s2 * size;
                }
                float3 e = vec_load(v, n * 3u);
                fluidsurface_addTo(out, at + fluidsurface_kernelBox, axis * axis * e.x * e.x);
                fluidsurface_addTo(out, at + fluidsurface_kernelBox + 1u, axis * axis * e.y * e.y);
                fluidsurface_addTo(out, at + fluidsurface_kernelBox + 2u, axis * axis * e.z * e.z);
                fluidsurface_addTo(out, at + fluidsurface_kernelMap, e.x * e.x / axis);
                fluidsurface_addTo(out, at + fluidsurface_kernelMap + 1u, e.x * e.y / axis);
                fluidsurface_addTo(out, at + fluidsurface_kernelMap + 2u, e.x * e.z / axis);
                fluidsurface_addTo(out, at + fluidsurface_kernelMap + 3u, e.y * e.y / axis);
                fluidsurface_addTo(out, at + fluidsurface_kernelMap + 4u, e.y * e.z / axis);
                fluidsurface_addTo(out, at + fluidsurface_kernelMap + 5u, e.z * e.z / axis);
            }
            for (uint j = 0u; j < 3u; j++) {
                out[at + fluidsurface_kernelBox + j] = word_of(sqrt(real_of(out[at + fluidsurface_kernelBox + j])));
            }
            out[at + fluidsurface_kernelWeight] = word_of(1.0f / (dense * scale * scale * scale));
            return s0 * size;
        }
    }
    float scale = real_of(o[fluidsurface_looseScale]);
    fluidsurface_ball(out, at, far * scale);
    out[at + fluidsurface_kernelWeight] = word_of(1.0f / (dense * scale * scale * scale));
    return far * scale;
}

template <typename O_, typename NEAR_, typename H_, typename KERNELS_, typename LIST_, typename A_, typename V_, typename SUMS__>
static void fluidsurface_k_ellipsoids(O_ o, NEAR_ near, H_ h, KERNELS_ kernels, LIST_ list, A_ a, V_ v, SUMS__ sums_, uint index_, uint total_) {
    uint at_ = index_;
    float far = real_of(o[fluidsurface_reach]);
    uint i = at_;
    far = num_max(far, fluidsurface_kernel(near, h, i, o, list, a, v, kernels, i * fluidsurface_kernelWords));
    sums_[0u * total_ + index_] = word_of(far);
}

template <typename O_, typename NEAR_, typename KERNELS_>
static void fluidsurface_k_balls(O_ o, NEAR_ near, KERNELS_ kernels, uint index_) {
    float far = real_of(o[fluidsurface_reach]);
    uint at_ = index_;
    uint i = at_;
    vec_store(kernels, i * fluidsurface_kernelWords, fluid_position(near, i));
    fluidsurface_ball(kernels, i * fluidsurface_kernelWords, far);
    kernels[i * fluidsurface_kernelWords + fluidsurface_kernelRadius] = word_of(fluid_radius(near, i));
}

template <typename C_>
static float3 fluid_velocity(C_ c, uint i) {
    return vec_load(c, fluid_cloudHead + i * c[1u] + fluid_velocityAt);
}

template <typename NEAR_, typename S_>
static void fluidsurface_k_speeds(NEAR_ near, S_ s, uint index_) {
    uint at_ = index_;
    uint i = at_;
    vec_store(s, s[fluidsurface_speedsAt] + i * 3u, fluid_velocity(near, i));
}

template <typename S_>
static void fluidsurface_splat(S_ s, uint i) {
    uint at = s[fluidsurface_kernelsAt] + i * fluidsurface_kernelWords;
    uint g = s[fluidsurface_gridAt];
    float3 low = vec_load(s, g + sdf_low);
    float3 high = vec_load(s, g + sdf_high);
    float step = (high.x - low.x) / float(s[g + sdf_nx]);
    uint nbx = (s[g + sdf_nx] + 7u) / 8u;
    uint nby = (s[g + sdf_ny] + 7u) / 8u;
    float3 m = vec_sub(vec_load(s, at), low);
    float3 e = vec_load(s, at + fluidsurface_kernelBox);
    float g00 = real_of(s[at + fluidsurface_kernelMap]);
    float g01 = real_of(s[at + fluidsurface_kernelMap + 1u]);
    float g02 = real_of(s[at + fluidsurface_kernelMap + 2u]);
    float g11 = real_of(s[at + fluidsurface_kernelMap + 3u]);
    float g12 = real_of(s[at + fluidsurface_kernelMap + 4u]);
    float g22 = real_of(s[at + fluidsurface_kernelMap + 5u]);
    float weight = real_of(s[at + fluidsurface_kernelWeight]);
    float r = real_of(s[at + fluidsurface_kernelRadius]);
    uint lanes = s[fluidsurface_lanesAt];
    uint x0 = uint(num_max(0.0f, num_ceil((m.x - e.x) / step)));
    uint x1 = uint(num_floor((m.x + e.x) / step)) + 1u;
    for (uint z = uint(num_max(0.0f, num_ceil((m.z - e.z) / step))), z_end = uint(num_floor((m.z + e.z) / step)) + 1u; z < z_end; z++) {
        float rz = float(z) * step - m.z;
        for (uint y = uint(num_max(0.0f, num_ceil((m.y - e.y) / step))), y_end = uint(num_floor((m.y + e.y) / step)) + 1u; y < y_end; y++) {
            float ry = float(y) * step - m.y;
            uint bricks = s[fluidsurface_mapAt] + (z / 8u * nby + y / 8u) * nbx;
            uint inside = ((z & 7u) * 8u + (y & 7u)) * 8u;
            for (uint x = x0, x_end = x1; x < x_end; x++) {
                float rx = float(x) * step - m.x;
                float qx = g00 * rx + g01 * ry + g02 * rz;
                float qy = g01 * rx + g11 * ry + g12 * rz;
                float qz = g02 * rx + g12 * ry + g22 * rz;
                float u = 1.0f - (qx * qx + qy * qy + qz * qz);
                if (u > 0.0f) {
                    uint b = s[bricks + x / 8u];
                    if (b > 0u) {
                        uint to = s[fluidsurface_valuesAt] + ((b - 1u) * 512u + inside + (x & 7u)) * lanes;
                        float w = u * u * u;
                        if (lanes == 1u) {
                            coat_add(s, to, weight * w);
                        } else {
                            coat_add(s, to, w);
                            coat_add(s, to + 1u, -w * rx);
                            coat_add(s, to + 2u, -w * ry);
                            coat_add(s, to + 3u, -w * rz);
                            coat_add(s, to + 4u, w * r);
                        }
                    }
                }
            }
        }
    }
}

template <typename S_>
static void fluidsurface_k_splat(S_ s, uint index_) {
    uint at_ = index_;
    uint i = at_;
    fluidsurface_splat(s, i);
}

template <typename RING_, typename SOURCE_, typename OUT_>
static void fluidsurface_k_laplacian(RING_ ring, SOURCE_ source, OUT_ out, uint from, float factor, uint to, uint listAt, uint index_) {
    uint at_ = index_;
    uint i = at_;
    float px = real_of(source[from + i * 3u]);
    float py = real_of(source[from + i * 3u + 1u]);
    float pz = real_of(source[from + i * 3u + 2u]);
    float dx = 0.0f;
    float dy = 0.0f;
    float dz = 0.0f;
    for (uint k = ring[i], k_end = ring[i + 1u]; k < k_end; k++) {
        uint q = from + ring[k + listAt] * 3u;
        dx = dx + real_of(source[q]) - px;
        dy = dy + real_of(source[q + 1u]) - py;
        dz = dz + real_of(source[q + 2u]) - pz;
    }
    float k = 0.0f;
    if (ring[i + 1u] > ring[i]) {
        k = factor / float(ring[i + 1u] - ring[i]);
    }
    out[to + i * 3u] = word_of(px + dx * k);
    out[to + i * 3u + 1u] = word_of(py + dy * k);
    out[to + i * 3u + 2u] = word_of(pz + dz * k);
}

template <typename M_>
static float3 mesh_position(M_ m, uint i) {
    return vec_load(m, 8u + i * 3u);
}

template <typename S_>
static uint fluidsurface_seek(S_ s, uint from, int x, int y, int z) {
    uint h = s[fluidsurface_hashAt];
    uint one = from;
    while (one != 0u) {
        uint at = h + s[h + fluid_hashCells] + (one - 1u) * 3u;
        if (((s[at] == uint(x)) && (s[at + 1u] == uint(y))) && (s[at + 2u] == uint(z))) {
            return one;
        }
        one = s[h + s[h + fluid_hashNext] + one - 1u];
    }
    return 0u;
}

template <typename S_>
static uint fluidsurface_first(S_ s, int x, int y, int z) {
    uint h = s[fluidsurface_hashAt];
    return fluidsurface_seek(s, s[h + fluid_hashHead + (fluid_slot(x, y, z) & s[h + fluid_hashMask])], x, y, z);
}

template <typename S_>
static uint fluidsurface_after(S_ s, uint one, int x, int y, int z) {
    uint h = s[fluidsurface_hashAt];
    return fluidsurface_seek(s, s[h + s[h + fluid_hashNext] + one - 1u], x, y, z);
}

static float fluidsurface_balls(float w, float x, float y, float z, float r, float far) {
    if (w <= 1e-12f) {
        return far;
    }
    return sqrt(x * x + y * y + z * z) / w - r / w;
}

template <typename S_, typename M_, typename OUT_, typename SUMS_>
static void fluidsurface_k_finish(S_ s, M_ m, OUT_ out, SUMS_ sums, uint from, uint index_) {
    uint g = s[fluidsurface_gridAt];
    float h = 0.5f * (real_of(s[g + sdf_high]) - real_of(s[g + sdf_low])) / float(s[g + sdf_nx]);
    float far = real_of(s[fluidsurface_reachAt]);
    float inverse = real_of(s[s[fluidsurface_hashAt] + fluid_hashInverse]);
    float wide = real_of(s[fluidsurface_planReach]);
    uint lanes = s[fluidsurface_lanesAt];
    uint at_ = index_;
    uint i = (from) + (at_);
    float3 p = mesh_position(m, i);
    for (uint j = 0u; j < 40u; j++) {
        sums[j] = 0u;
    }
    float vx = 0.0f;
    float vy = 0.0f;
    float vz = 0.0f;
    float total = 0.0f;
    float best = 3e+38f;
    uint nearest = 0u;
    int x0 = fluid_cellOf(p.x - h - far, inverse);
    int y0 = fluid_cellOf(p.y - h - far, inverse);
    int z0 = fluid_cellOf(p.z - h - far, inverse);
    uint nx = uint(fluid_cellOf(p.x + h + far, inverse) - x0) + 1u;
    uint ny = uint(fluid_cellOf(p.y + h + far, inverse) - y0) + 1u;
    uint nz = uint(fluid_cellOf(p.z + h + far, inverse) - z0) + 1u;
    for (uint c = 0u, c_end = nx * ny * nz; c < c_end; c++) {
        int cx = x0 + int(c % nx);
        int cy = y0 + int(c / nx % ny);
        int cz = z0 + int(c / nx / ny);
        uint one = fluidsurface_first(s, cx, cy, cz);
        while (one != 0u) {
            uint at = s[fluidsurface_kernelsAt] + (one - 1u) * fluidsurface_kernelWords;
            float rx = p.x - real_of(s[at]);
            float ry = p.y - real_of(s[at + 1u]);
            float rz = p.z - real_of(s[at + 2u]);
            float d2 = rx * rx + ry * ry + rz * rz;
            if (d2 < best) {
                best = d2;
                nearest = one - 1u;
            }
            if (d2 < far * far) {
                float u = 1.0f - d2 / (far * far);
                float w = u * u * u;
                uint v = s[fluidsurface_speedsAt] + (one - 1u) * 3u;
                vx = vx + w * real_of(s[v]);
                vy = vy + w * real_of(s[v + 1u]);
                vz = vz + w * real_of(s[v + 2u]);
                total = total + w;
            }
            float g00 = real_of(s[at + fluidsurface_kernelMap]);
            float g01 = real_of(s[at + fluidsurface_kernelMap + 1u]);
            float g02 = real_of(s[at + fluidsurface_kernelMap + 2u]);
            float g11 = real_of(s[at + fluidsurface_kernelMap + 3u]);
            float g12 = real_of(s[at + fluidsurface_kernelMap + 4u]);
            float g22 = real_of(s[at + fluidsurface_kernelMap + 5u]);
            if ((num_abs(rx) < real_of(s[at + fluidsurface_kernelBox]) + h && num_abs(ry) < real_of(s[at + fluidsurface_kernelBox + 1u]) + h) && num_abs(rz) < real_of(s[at + fluidsurface_kernelBox + 2u]) + h) {
                for (uint k = 0u; k < 8u; k++) {
                    float ax = rx + (float(k & 1u) * 2.0f - 1.0f) * h;
                    float ay = ry + (float((k >> 1u) & 1u) * 2.0f - 1.0f) * h;
                    float az = rz + (float(k >> 2u) * 2.0f - 1.0f) * h;
                    float qx = g00 * ax + g01 * ay + g02 * az;
                    float qy = g01 * ax + g11 * ay + g12 * az;
                    float qz = g02 * ax + g12 * ay + g22 * az;
                    float e = 1.0f - (qx * qx + qy * qy + qz * qz);
                    if (e > 0.0f) {
                        e = e * e * e;
                        if (lanes == 1u) {
                            sums[k * 5u] = word_of(real_of(sums[k * 5u]) + real_of(s[at + fluidsurface_kernelWeight]) * e);
                        } else {
                            sums[k * 5u] = word_of(real_of(sums[k * 5u]) + e);
                            sums[k * 5u + 1u] = word_of(real_of(sums[k * 5u + 1u]) - e * ax);
                            sums[k * 5u + 2u] = word_of(real_of(sums[k * 5u + 2u]) - e * ay);
                            sums[k * 5u + 3u] = word_of(real_of(sums[k * 5u + 3u]) - e * az);
                            sums[k * 5u + 4u] = word_of(real_of(sums[k * 5u + 4u]) + e * real_of(s[at + fluidsurface_kernelRadius]));
                        }
                    }
                }
            }
            one = fluidsurface_after(s, one, cx, cy, cz);
        }
    }
    float gx = 0.0f;
    float gy = 0.0f;
    float gz = 0.0f;
    for (uint k = 0u; k < 8u; k++) {
        float d = 0.0f - real_of(sums[k * 5u]);
        if (lanes == 5u) {
            d = fluidsurface_balls(real_of(sums[k * 5u]), real_of(sums[k * 5u + 1u]), real_of(sums[k * 5u + 2u]), real_of(sums[k * 5u + 3u]), real_of(sums[k * 5u + 4u]), wide);
        }
        d = d / (8.0f * h);
        gx = gx + (float(k & 1u) * 2.0f - 1.0f) * d;
        gy = gy + (float((k >> 1u) & 1u) * 2.0f - 1.0f) * d;
        gz = gz + (float(k >> 2u) * 2.0f - 1.0f) * d;
    }
    uint to3 = (i - from) * 6u;
    float size = sqrt(gx * gx + gy * gy + gz * gz);
    if (fluid_finite(size) && size >= 1e-08f) {
        vec_store(out, to3, float3(gx / size, gy / size, gz / size));
    }
    float3 speed = vec_load(s, s[fluidsurface_speedsAt] + nearest * 3u);
    if (total > 1e-15f) {
        speed = float3(vx / total, vy / total, vz / total);
    } else if (best == 3e+38f) {
        for (uint j = 0u, j_end = s[fluidsurface_kernelCount]; j < j_end; j++) {
            float3 d = vec_sub(p, vec_load(s, s[fluidsurface_kernelsAt] + j * fluidsurface_kernelWords));
            if (vec_dot(d, d) < best) {
                best = vec_dot(d, d);
                speed = vec_load(s, s[fluidsurface_speedsAt] + j * 3u);
            }
        }
    }
    vec_store(out, to3 + 3u, speed);
}

static uint fluidsurface_brickHigh(float center, float half_, float step, uint count) {
    return uint(num_clamp(num_floor((center + half_ + step) / (step * 8.0f)), 0.0f, float(count - 1u)));
}

static uint fluidsurface_brickLow(float center, float half_, float step, uint count) {
    return uint(num_clamp(num_floor((center - half_ - step) / (step * 8.0f)), 0.0f, float(count - 1u)));
}

static uint sdf_least(uint a, uint b) {
    if (a < b) {
        return a;
    }
    return b;
}

static uint sdf_extent(uint start, uint cells) {
    return sdf_least(sdf_brick, cells - start);
}

static float sdf_crossing(float a, float b, float level) {
    float d = b - a;
    if (num_abs(d) > sdf_axisEpsilon) {
        return num_clamp((level - a) / d, 1e-05f, 0.99999f);
    }
    return 0.5f;
}

template <typename G_>
static float3 sdf_cellSize(G_ g) {
    float3 s = vec_sub(vec_load(g, sdf_high), vec_load(g, sdf_low));
    return float3(s.x / float(g[sdf_nx]), s.y / float(g[sdf_ny]), s.z / float(g[sdf_nz]));
}

template <typename VALS_>
static float3 sdf_brickSlope(VALS_ vals, uint sx, uint sy, uint sz, float3 step, uint x, uint y, uint z) {
    uint xm = x;
    if (x > 0u) {
        xm = x - 1u;
    }
    uint xp = sdf_least(x + 1u, sx - 1u);
    uint ym = y;
    if (y > 0u) {
        ym = y - 1u;
    }
    uint yp = sdf_least(y + 1u, sy - 1u);
    uint zm = z;
    if (z > 0u) {
        zm = z - 1u;
    }
    uint zp = sdf_least(z + 1u, sz - 1u);
    uint row = (z * 9u + y) * 9u;
    float gx = (real_of(vals[row + xp]) - real_of(vals[row + xm])) / (float(xp - xm) * step.x);
    float gy = (real_of(vals[(z * 9u + yp) * 9u + x]) - real_of(vals[(z * 9u + ym) * 9u + x])) / (float(yp - ym) * step.y);
    float gz = (real_of(vals[(zp * 9u + y) * 9u + x]) - real_of(vals[(zm * 9u + y) * 9u + x])) / (float(zp - zm) * step.z);
    return float3(gx, gy, gz);
}

static float vec_length(float3 a) {
    return sqrt(vec_dot(a, a));
}

static float3 sdf_unit(float3 v) {
    float d = vec_length(v);
    if (sdf_finite(d) && d > 1e-12f) {
        return vec_mul(v, 1.0f / d);
    }
    return float3(0.0f, 1.0f, 0.0f);
}

template <typename VERTS_, typename VALS_, typename G_>
static uint sdf_cubeVertex(VERTS_ verts, VALS_ vals, G_ g, uint x0, uint y0, uint z0, uint lx, uint ly, uint lz, uint axis) {
    uint bnx = sdf_extent(x0, g[sdf_nx]);
    uint bny = sdf_extent(y0, g[sdf_ny]);
    uint bnz = sdf_extent(z0, g[sdf_nz]);
    uint hx = lx;
    uint hy = ly;
    uint hz = lz;
    bool border = false;
    if (axis == 0u) {
        hx = lx + 1u;
        border = (ly == 0u) || (ly == bny) || (lz == 0u) || (lz == bnz);
    } else if (axis == 1u) {
        hy = ly + 1u;
        border = (lx == 0u) || (lx == bnx) || (lz == 0u) || (lz == bnz);
    } else {
        hz = lz + 1u;
        border = (lx == 0u) || (lx == bnx) || (ly == 0u) || (ly == bny);
    }
    float t = sdf_crossing(real_of(vals[(lz * 9u + ly) * 9u + lx]), real_of(vals[(hz * 9u + hy) * 9u + hx]), real_of(g[sdf_iso]));
    float3 step = sdf_cellSize(g);
    float3 a = vec_load(g, sdf_low);
    float3 p = float3(a.x + float(x0 + lx) * step.x, a.y + float(y0 + ly) * step.y, a.z + float(z0 + lz) * step.z);
    if (axis == 0u) {
        p.x = p.x + t * step.x;
    } else if (axis == 1u) {
        p.y = p.y + t * step.y;
    } else {
        p.z = p.z + t * step.z;
    }
    float3 n0 = sdf_brickSlope(vals, bnx + 1u, bny + 1u, bnz + 1u, step, lx, ly, lz);
    float3 n1 = sdf_brickSlope(vals, bnx + 1u, bny + 1u, bnz + 1u, step, hx, hy, hz);
    float3 n = sdf_unit(vec_add(vec_mul(n0, 1.0f - t), vec_mul(n1, t)));
    ulong k = sdf_noKey;
    if (border) {
        k = sdf_key(x0 + lx, y0 + ly, z0 + lz, axis);
    }
    return sdf_vertex(verts, g, p, n, k);
}

template <typename VERTS_, typename G_>
static void sdf_project2(VERTS_ verts, uint at, G_ g, float3 p, float3 n) {
    float3 a = vec_load(g, sdf_low);
    float3 b = vec_load(g, sdf_high);
    float rx = (p.x - a.x) * (1.0f / (b.x - a.x));
    float ry = (p.y - a.y) * (1.0f / (b.y - a.y));
    float rz = (p.z - a.z) * (1.0f / (b.z - a.z));
    float ax = num_abs(n.x);
    float ay = num_abs(n.y);
    float az = num_abs(n.z);
    float u = rx;
    float v = ry;
    if (ay >= ax && ay >= az) {
        v = rz;
    } else if (ax >= az) {
        u = rz;
    }
    verts[at] = word_of(u);
    verts[at + 1u] = word_of(v);
}

template <typename G_> static uint sdf_vertex(Place v, G_ g, float3 p, float3 n, uint) {
    vec_store(v.m, 8 + 3 * v.id, p);
    sdf_project2(v.m, v.uvs + 2 * v.id, g, p, n);
    return v.id;
}

// ---- An index ----

static int3 coat_cell(device uint *h, uint at, uint i) { return int3(vec_words(h, at + h[at + fluid_hashCells] + 3 * i)); }

static uint coat_bucket(device uint *h, uint at, uint i) {
    int3 c = coat_cell(h, at, i);
    return fluid_slot(c.x, c.y, c.z) & h[at + fluid_hashMask];
}

// The cells of points that start at word `from` and lie `stride` words apart.
// @kernel indexCells: c=buffer h=buffer at=whole from=whole stride=whole
static void coat_indexCells(device uint *c, device uint *h, uint at, uint from, uint stride, uint index_) {
    float3 p = vec_load(c, from + stride * index_);
    float inverse = real_of(h[at + fluid_hashInverse]);
    device uint *to = h + at + h[at + fluid_hashCells] + 3 * index_;
    for (uint a = 0; a < 3; a++) to[a] = uint(fluid_cellOf(p[a], inverse));
}

// The CPU gives the cells where floats are too coarse for places.
// @kernel indexGiven: c=buffer h=buffer
static void coat_indexGiven(device uint *c, device uint *h, uint index_) {
    device uint *to = h + h[fluid_hashCells] + 3 * index_;
    for (uint a = 0; a < 3; a++) to[a] = c[6 * index_ + 3 + a];
}

// A chain starts with its last point.
// @kernel indexCount: h=buffer starts=buffer at=whole
static void coat_indexCount(device uint *h, device uint *starts, uint at, uint index_) {
    uint b = coat_bucket(h, at, index_);
    atomic_fetch_add_explicit((device atomic_uint *)(starts + b), 1u, memory_order_relaxed);
    atomic_fetch_max_explicit((device atomic_uint *)(h + at + fluid_hashHead + b), index_ + 1, memory_order_relaxed);
}

// @kernel indexFill: h=buffer starts=buffer used=buffer items=buffer at=whole
static void coat_indexFill(device uint *h, device uint *starts, device uint *used, device uint *items, uint at, uint index_) {
    uint b = coat_bucket(h, at, index_);
    items[starts[b] + atomic_fetch_add_explicit((device atomic_uint *)(used + b), 1u, memory_order_relaxed)] = index_;
}

// The next point of a chain is the largest number below the own one, as on the CPU.
// @kernel indexNext: h=buffer starts=buffer items=buffer at=whole
static void coat_indexNext(device uint *h, device uint *starts, device uint *items, uint at, uint index_) {
    uint b = coat_bucket(h, at, index_), next = 0;
    for (uint t = starts[b], end = starts[b + 1]; t < end; t++) {
        uint other = items[t];
        if (other < index_) next = max(next, other + 1);
    }
    h[at + h[at + fluid_hashNext] + index_] = next;
}

// ---- Particles ----

// Whether a particle has `lonely` others within `size`. A place is a cell and the way from
// its corner, so that a lone drop far away takes no digits from the others.
// @kernel crowd: c=buffer h=buffer flags=buffer size=real lonely=whole
static void coat_crowd(device uint *c, device uint *h, device uint *flags, float size, uint lonely, uint index_) {
    int3 own = coat_cell(h, 0, index_);
    float3 p = vec_load(c, 6 * index_);
    uint count = 0;
    for (uint s = 0; s < 27 && count < lonely; s++) {
        int3 side = int3(s % 3, s / 3 % 3, s / 9) - 1, at = own + side;
        for (uint one = fluid_first(h, at.x, at.y, at.z); one && count < lonely; one = fluid_after(h, one, at.x, at.y, at.z)) {
            float3 d = float3(side) * size + (vec_load(c, 6 * (one - 1)) - p);
            if (one != index_ + 1 && dot(d, d) < size * size) count++;
        }
    }
    flags[index_] = count >= lonely;
}

// The box around all kernels, as six numbers that look for their largest.
// @kernel bounds: kernels=buffer sums_=buffer
static void coat_bounds(device uint *kernels, device uint *sums_, uint index_, uint total_) {
    float3 m = vec_load(kernels, index_ * fluidsurface_kernelWords), e = vec_load(kernels, index_ * fluidsurface_kernelWords + fluidsurface_kernelBox);
    for (uint a = 0; a < 3; a++) {
        sums_[a * total_ + index_] = word_of(-(m[a] - e[a]));
        sums_[(3 + a) * total_ + index_] = word_of(m[a] + e[a]);
    }
}

// ---- Bricks ----

// @kernel marks: kernels=buffer marks=buffer x=real y=real z=real step=real nbx=whole nby=whole nbz=whole
static void coat_marks(device uint *kernels, device uint *marks, float x, float y, float z, float step, uint nbx, uint nby, uint nbz, uint index_) {
    float3 m = vec_load(kernels, index_ * fluidsurface_kernelWords) - float3(x, y, z), e = vec_load(kernels, index_ * fluidsurface_kernelWords + fluidsurface_kernelBox);
    uint3 n = uint3(nbx, nby, nbz), low, high;
    for (uint a = 0; a < 3; a++) {
        low[a] = fluidsurface_brickLow(m[a], e[a], step, n[a]);
        high[a] = fluidsurface_brickHigh(m[a], e[a], step, n[a]);
    }
    for (uint bz = low.z; bz <= high.z; bz++)
        for (uint by = low.y; by <= high.y; by++)
            for (uint bx = low.x; bx <= high.x; bx++) atomic_store_explicit((device atomic_uint *)(marks + (bz * nby + by) * nbx + bx), 1u, memory_order_relaxed);
}

// `order` holds how many active bricks come before each one.
// @kernel mapBricks: s=buffer marks=buffer order=buffer
static void coat_mapBricks(device uint *s, device uint *marks, device uint *order, uint index_) {
    s[s[fluidsurface_mapAt] + index_] = marks[index_] ? order[index_] + 1 : 0;
    if (marks[index_]) s[s[fluidsurface_bricksAt] + order[index_]] = index_;
}

// @kernel settle: s=buffer
static void coat_settle(device uint *s, uint index_) {
    uint at = s[coat_fixedAt] + 2 * index_;
    long v = long(ulong(s[at + 1]) << 32 | s[at]);
    s[s[fluidsurface_valuesAt] + index_] = word_of(float(v) / real_of(s[index_ % s[fluidsurface_lanesAt] ? coat_rest : coat_first]));
}

// ---- Contour ----

struct Lattice { uint3 cells, bricks; };

static Lattice coat_lattice(device uint *s) {
    uint3 n = vec_words(s, s[fluidsurface_gridAt] + sdf_nx);
    return Lattice{n, (n + 7) / 8};
}

// The number of a corner of the grid among the samples of the active bricks, plus one.
static uint coat_slot(device uint *s, Lattice l, uint3 p) {
    if (any(p >= l.cells)) return 0;
    uint3 q = p / 8, r = p & 7;
    uint b = s[s[fluidsurface_mapAt] + (q.z * l.bricks.y + q.y) * l.bricks.x + q.x];
    return b ? (b - 1) * 512 + (r.z * 8 + r.y) * 8 + r.x + 1 : 0;
}

static uint3 coat_corner(device uint *s, Lattice l, uint slot) {
    uint b = s[s[fluidsurface_bricksAt] + slot / 512];
    return 8 * uint3(b % l.bricks.x, b / l.bricks.x % l.bricks.y, b / l.bricks.x / l.bricks.y) + uint3(slot & 7, slot >> 3 & 7, slot >> 6 & 7);
}

// fluidsurface.sampled at a corner.
static float coat_sample(device uint *s, Lattice l, uint3 p) {
    uint slot = coat_slot(s, l, p), lanes = s[fluidsurface_lanesAt];
    if (lanes == 1) {
        float level = real_of(s[fluidsurface_planLevel]);
        return slot ? level - real_of(s[s[fluidsurface_valuesAt] + slot - 1]) : level;
    }
    if (!slot) return real_of(s[fluidsurface_planReach]);
    uint at = s[fluidsurface_valuesAt] + (slot - 1) * 5;
    return fluidsurface_balls(real_of(s[at]), real_of(s[at + 1]), real_of(s[at + 2]), real_of(s[at + 3]), real_of(s[at + 4]), real_of(s[fluidsurface_planReach]));
}

static bool coat_inside(device uint *s, Lattice l, uint3 p) { return coat_sample(s, l, p) <= real_of(s[s[fluidsurface_gridAt] + sdf_iso]); }

// Every corner owns the three edges that go up from it. Bits of `edges` say which of them
// the surface crosses, and each crossing is a vertex.
// @kernel edges: s=buffer edges=buffer counts=buffer
static void coat_edges(device uint *s, device uint *edges, device uint *counts, uint index_) {
    Lattice l = coat_lattice(s);
    uint3 p = coat_corner(s, l, index_);
    uint crossed = 0;
    if (all(p < l.cells)) {
        bool own = coat_inside(s, l, p);
        for (uint a = 0; a < 3; a++) {
            uint3 q = p;
            q[a]++;
            if (coat_inside(s, l, q) != own) crossed |= 1u << a;
        }
    }
    edges[index_] = crossed;
    counts[index_] = popcount(crossed);
}

static uint coat_case(device uint *s, Lattice l, uint3 p) {
    uint mask = 0;
    if (all(p < l.cells))
        for (uint c = 0; c < 8; c++) mask |= uint(coat_inside(s, l, p + uint3(c & 1, c >> 1 & 1, c >> 2))) << c;
    return mask;
}

// @kernel faces: s=buffer table=buffer counts=buffer
static void coat_faces(device uint *s, device uint *table, device uint *counts, uint index_) {
    Lattice l = coat_lattice(s);
    uint mask = coat_case(s, l, coat_corner(s, l, index_));
    counts[index_] = mask == 0 || mask == 255 ? 0 : table[2 * mask + 1] >> 28;
}

// The samples that sdf.cubes sees in one brick.
struct Block {
    device uint *s;
    Lattice l;
    uint3 low;
    uint operator[](uint i) const { return word_of(coat_sample(s, l, low + uint3(i % 9, i / 9 % 9, i / 81))); }
};

// @kernel vertices: s=buffer edges=buffer starts=buffer m=buffer uvs=whole
static void coat_vertices(device uint *s, device uint *edges, device uint *starts, device uint *m, uint uvs, uint index_) {
    if (!edges[index_]) return;
    Lattice l = coat_lattice(s);
    uint3 p = coat_corner(s, l, index_);
    uint id = starts[index_];
    for (uint a = 0; a < 3; a++) {
        if (!(edges[index_] >> a & 1)) continue;
        // On the CPU the first brick with a cell at this edge makes the vertex.
        uint3 cell = p;
        for (uint b = 0; b < 3; b++) if (b != a && cell[b] > 0) cell[b]--;
        uint3 low = cell / 8 * 8, at = p - low;
        sdf_cubeVertex(Place{m, id++, uvs}, Block{s, l, low}, s + s[fluidsurface_gridAt], low.x, low.y, low.z, at.x, at.y, at.z, a);
    }
}

// @kernel triangles: s=buffer table=buffer edges=buffer starts=buffer order=buffer m=buffer base=whole
static void coat_triangles(device uint *s, device uint *table, device uint *edges, device uint *starts, device uint *order, device uint *m, uint base, uint index_) {
    if (order[index_] == order[index_ + 1]) return;
    Lattice l = coat_lattice(s);
    uint3 p = coat_corner(s, l, index_);
    uint mask = coat_case(s, l, p), count = 3 * (order[index_ + 1] - order[index_]);
    for (uint j = 0; j < count; j++) {
        uint e = table[2 * mask + j / 8] >> (j % 8 * 4) & 15, c = sdf_edgeCorner(e);
        uint own = coat_slot(s, l, p + uint3(c & 1, c >> 1 & 1, c >> 2)) - 1;
        m[base + 3 * order[index_] + j] = starts[own] + popcount(edges[own] & ((1u << (e >> 2)) - 1));
    }
}

// ---- Rings, as fluidsurface.rings ----

// @kernel ringCount: m=buffer ring=buffer base=whole
static void coat_ringCount(device uint *m, device uint *ring, uint base, uint index_) {
    atomic_fetch_add_explicit((device atomic_uint *)(ring + m[base + index_]), 2u, memory_order_relaxed);
}

// @kernel ringFill: m=buffer ring=buffer used=buffer list=buffer base=whole
static void coat_ringFill(device uint *m, device uint *ring, device uint *used, device uint *list, uint base, uint index_) {
    uint t = base + index_ / 3 * 3, k = index_ % 3, a = m[t + k];
    uint at = ring[a] + atomic_fetch_add_explicit((device atomic_uint *)(used + a), 2u, memory_order_relaxed);
    list[at] = m[t + (k + 1) % 3];
    list[at + 1] = m[t + (k + 2) % 3];
}

// Sorted, each neighbor once and never the vertex itself.
// @kernel ringSort: ring=buffer list=buffer counts=buffer
static void coat_ringSort(device uint *ring, device uint *list, device uint *counts, uint index_) {
    uint from = ring[index_], to = ring[index_ + 1], kept = from;
    for (uint i = from + 1; i < to; i++) {
        uint own = list[i], at = i;
        for (; at > from && list[at - 1] > own; at--) list[at] = list[at - 1];
        list[at] = own;
    }
    for (uint i = from; i < to; i++) {
        uint own = list[i];
        if (own != index_ && (kept == from || list[kept - 1] != own)) list[kept++] = own;
    }
    counts[index_] = kept - from;
}

// @kernel ringPack: ring=buffer list=buffer packed=buffer many=whole
static void coat_ringPack(device uint *ring, device uint *list, device uint *packed, uint many, uint index_) {
    for (uint i = packed[index_], n = 0; i < packed[index_ + 1]; i++, n++) packed[many + 1 + i] = list[ring[index_] + n];
}

// kernel ellipsoids: o=buffer near=buffer h=buffer kernels=buffer sums_=buffer
kernel void ellipsoids(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], device uint *buffer3 [[buffer(3)]], device uint *buffer4 [[buffer(4)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    uint own_list[1];
    uint own_a[9];
    uint own_v[9];
    fluidsurface_k_ellipsoids(buffer0, buffer1, buffer2, buffer3, own_list, own_a, own_v, buffer4, index_, total_);
}

// kernel balls: o=buffer near=buffer kernels=buffer
kernel void balls(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    fluidsurface_k_balls(buffer0, buffer1, buffer2, index_);
}

// kernel speeds: near=buffer s=buffer
kernel void speeds(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    fluidsurface_k_speeds(buffer0, buffer1, index_);
}

// kernel splat: s=buffer
kernel void splat(device uint *buffer0 [[buffer(0)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    fluidsurface_k_splat(buffer0, index_);
}

// kernel laplacian: ring=buffer source=buffer out=buffer from=whole factor=real to=whole listAt=whole
kernel void laplacian(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    fluidsurface_k_laplacian(buffer0, buffer1, buffer2, words_[0], real_of(words_[1]), words_[2], words_[3], index_);
}

// kernel finish: s=buffer m=buffer out=buffer from=whole
kernel void finish(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    uint own_sums[40];
    fluidsurface_k_finish(buffer0, buffer1, buffer2, own_sums, words_[0], index_);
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

// kernel indexCells: c=buffer h=buffer at=whole from=whole stride=whole
kernel void indexCells(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    coat_indexCells(buffer0, buffer1, words_[0], words_[1], words_[2], index_);
}

// kernel indexGiven: c=buffer h=buffer
kernel void indexGiven(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    coat_indexGiven(buffer0, buffer1, index_);
}

// kernel indexCount: h=buffer starts=buffer at=whole
kernel void indexCount(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    coat_indexCount(buffer0, buffer1, words_[0], index_);
}

// kernel indexFill: h=buffer starts=buffer used=buffer items=buffer at=whole
kernel void indexFill(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], device uint *buffer3 [[buffer(3)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    coat_indexFill(buffer0, buffer1, buffer2, buffer3, words_[0], index_);
}

// kernel indexNext: h=buffer starts=buffer items=buffer at=whole
kernel void indexNext(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    coat_indexNext(buffer0, buffer1, buffer2, words_[0], index_);
}

// kernel crowd: c=buffer h=buffer flags=buffer size=real lonely=whole
kernel void crowd(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    coat_crowd(buffer0, buffer1, buffer2, real_of(words_[0]), words_[1], index_);
}

// kernel bounds: kernels=buffer sums_=buffer
kernel void bounds(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    coat_bounds(buffer0, buffer1, index_, total_);
}

// kernel marks: kernels=buffer marks=buffer x=real y=real z=real step=real nbx=whole nby=whole nbz=whole
kernel void marks(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    coat_marks(buffer0, buffer1, real_of(words_[0]), real_of(words_[1]), real_of(words_[2]), real_of(words_[3]), words_[4], words_[5], words_[6], index_);
}

// kernel mapBricks: s=buffer marks=buffer order=buffer
kernel void mapBricks(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    coat_mapBricks(buffer0, buffer1, buffer2, index_);
}

// kernel settle: s=buffer
kernel void settle(device uint *buffer0 [[buffer(0)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    coat_settle(buffer0, index_);
}

// kernel edges: s=buffer edges=buffer counts=buffer
kernel void edges(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    coat_edges(buffer0, buffer1, buffer2, index_);
}

// kernel faces: s=buffer table=buffer counts=buffer
kernel void faces(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    coat_faces(buffer0, buffer1, buffer2, index_);
}

// kernel vertices: s=buffer edges=buffer starts=buffer m=buffer uvs=whole
kernel void vertices(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], device uint *buffer3 [[buffer(3)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    coat_vertices(buffer0, buffer1, buffer2, buffer3, words_[0], index_);
}

// kernel triangles: s=buffer table=buffer edges=buffer starts=buffer order=buffer m=buffer base=whole
kernel void triangles(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], device uint *buffer3 [[buffer(3)]], device uint *buffer4 [[buffer(4)]], device uint *buffer5 [[buffer(5)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    coat_triangles(buffer0, buffer1, buffer2, buffer3, buffer4, buffer5, words_[0], index_);
}

// kernel ringCount: m=buffer ring=buffer base=whole
kernel void ringCount(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    coat_ringCount(buffer0, buffer1, words_[0], index_);
}

// kernel ringFill: m=buffer ring=buffer used=buffer list=buffer base=whole
kernel void ringFill(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], device uint *buffer3 [[buffer(3)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    coat_ringFill(buffer0, buffer1, buffer2, buffer3, words_[0], index_);
}

// kernel ringSort: ring=buffer list=buffer counts=buffer
kernel void ringSort(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    coat_ringSort(buffer0, buffer1, buffer2, index_);
}

// kernel ringPack: ring=buffer list=buffer packed=buffer many=whole
kernel void ringPack(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    coat_ringPack(buffer0, buffer1, buffer2, words_[0], index_);
}
