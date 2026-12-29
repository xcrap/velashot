// Made by solve.py from solve_core.metal, solve_burst_core.metal and the
// packages below. Do not edit: change those and run it again.
// from 80fcd88e7940cbe761b03a0481f2e8d727effbad: fluid num solve tracesmokebrick tracesmokeburst tracesmokespray vec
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

constant uint tracesmokebrick_AP = 13u;
constant uint tracesmokebrick_BACK = 18u;
constant uint tracesmokebrick_BRICK = 512u;
constant uint tracesmokebrick_BX = 3u;
constant uint tracesmokebrick_BY = 4u;
constant uint tracesmokebrick_BZ = 5u;
constant uint tracesmokebrick_CAP = 7u;
constant uint tracesmokebrick_EXTRA = 42u;
constant uint tracesmokebrick_FACES = 24u;
constant uint tracesmokebrick_FIELDS = 40u;
constant uint tracesmokebrick_GUESS = 28u;
constant uint tracesmokebrick_HOME = 17u;
constant uint tracesmokebrick_NEAR = 20u;
constant uint tracesmokebrick_NEXT = 19u;
constant uint tracesmokebrick_NONE = 0xFFFFFFFFu;
constant uint tracesmokebrick_NX = 0u;
constant uint tracesmokebrick_NZ = 2u;
constant uint tracesmokebrick_P = 12u;
constant uint tracesmokebrick_PAGE = 16u;
constant uint tracesmokebrick_PARENT = 36u;
constant uint tracesmokebrick_PHI = 10u;
constant uint tracesmokebrick_RHS = 11u;
constant uint tracesmokebrick_RIGHT = 32u;
constant uint tracesmokebrick_SMOKE = 6u;
constant uint tracesmokebrick_SMOKE1 = 8u;
constant uint tracesmokebrick_SPOT = 41u;
constant uint tracesmokebrick_U1 = 3u;
constant uint tracesmokebrick_WARM = 7u;
constant uint tracesmokebrick_WARM1 = 9u;
constant uint tracesmokeburst_BRICK = 512u;
constant float tracesmokeburst_GRAVITY = 9.80665f;
constant uint tracesmokeburst_NONE = 0xFFFFFFFFu;
constant uint tracesmokespray_AIR = 24u;
constant uint tracesmokespray_AIR_KELVIN = 13u;
constant uint tracesmokespray_BELL = 6u;
constant uint tracesmokespray_BEYOND = 7u;
constant float tracesmokespray_BOIL = 373.15f;
constant uint tracesmokespray_CLOCK = 20u;
constant uint tracesmokespray_CONFINE = 25u;
constant uint tracesmokespray_COVERED = 4u;
constant uint tracesmokespray_CROSS = 8u;
constant uint tracesmokespray_CURL = 9u;
constant uint tracesmokespray_DT = 0u;
constant uint tracesmokespray_FACE = 12u;
constant uint tracesmokespray_FAILED = 10u;
constant uint tracesmokespray_FAR = 12u;
constant uint tracesmokespray_GAS = 0u;
constant uint tracesmokespray_GHOST = 7u;
constant uint tracesmokespray_GROUP = 2u;
constant uint tracesmokespray_KELVIN = 11u;
constant uint tracesmokespray_K_AIR = 3u;
constant uint tracesmokespray_K_AXIS = 7u;
constant uint tracesmokespray_K_BELLS = 16u;
constant uint tracesmokespray_K_DUST = 12u;
constant uint tracesmokespray_K_HEADER = 11u;
constant uint tracesmokespray_K_PLATE = 10u;
constant uint tracesmokespray_K_PORT = 14u;
constant uint tracesmokespray_K_RELEASE = 2u;
constant uint tracesmokespray_K_SPRAY = 13u;
constant uint tracesmokespray_LAST_FAR = 3u;
constant float tracesmokespray_LATENT = 2260.0f;
constant uint tracesmokespray_NEXT = 1u;
constant uint tracesmokespray_NORMAL = 6u;
constant uint tracesmokespray_ORIGIN = 0u;
constant uint tracesmokespray_OUTSIDE = 28u;
constant uint tracesmokespray_PITCH = 10u;
constant float tracesmokespray_PRESSURE = 101325.0f;
constant uint tracesmokespray_RATIO = 11u;
constant uint tracesmokespray_RIM = 3u;
constant uint tracesmokespray_SEAM = 12u;
constant uint tracesmokespray_SEAM_LOW = 15u;
constant float tracesmokespray_SETTLE = 0.22f;
constant uint tracesmokespray_SPEED = 10u;
constant uint tracesmokespray_VOLUME = 5u;
constant uint tracesmokespray_WALLS = 2u;
constant uint tracesmokespray_WATER_KELVIN = 12u;
constant uint tracesmokespray_WIND = 15u;

// The impact of packages/tracesmokeburst on the bricks of packages/tracesmokebrick: what
// works in another way on the GPU than in the packages. All that moves gas, water, heat
// and dust comes from the packages. Written by hand are the parts of the pressure solver
// in which many cells add to one on the CPU, and a place of its own for each thread where
// the CPU has one for all.
//
// A grid has the layout of tracesmokespray.make, with a pool of just the bricks in use.

// A brick behind the pool: this and 0 for a page without a slot, 1 for a wall and 2 for an
// open face. On the CPU these numbers need more than 32 bits.
constant uint burst_none = 0xFFFFFFF0u;

// The volume of air at rest. It is 1, but a float has so few digits that a cell of still
// air would seem to grow a little. So cells are compared with what still air gives here.
constant uint burst_rest = 15;

// What lies outside the fine grid. Each thread has these 8 numbers for itself, and they
// follow the words of the grid from here on.
constant uint burst_outside = 0xFFFFFF00u;

struct Beside {
    device uint *v;
    thread uint *outside;
    uint operator[](uint i) const { return i >= burst_outside ? outside[i - burst_outside] : v[i]; }
};

template <typename C_> static void tracesmokeburst_edge(thread uint *outside, C_ c, uint x, uint y, uint z, uint axis);

struct tracesmokespray_State {
    float kelvin;
    float liquid;
    float mass;
    float volume;
};

static uint tracesmokebrick_cells(uint level) {
    return 512u >> (3u * level);
}

static uint tracesmokebrick_local(uint x, uint y, uint z, uint n) {
    if (n == 1u) {
        return 0u;
    }
    return (x + y + z & 1u) * (n * n * n / 2u) + (z * n + y) * (n / 2u) + x / 2u;
}

template <typename V_>
static void tracesmokebrick_k_link(V_ v, uint s, uint l, uint index_) {
    uint n = 8u >> l;
    uint m = tracesmokebrick_cells(l);
    uint last = v[tracesmokebrick_CAP] * m;
    s = index_ / m;
    uint near = v[tracesmokebrick_NEAR + l] + s * m * 6u;
    uint at_ = index_ % m;
    uint i = at_ % (n);
    at_ = at_ / (n);
    uint j = at_ % (n);
    at_ = at_ / (n);
    uint k = at_;
    uint at = near + tracesmokebrick_local(i, j, k, n) * 6u;
    for (uint d = 0u; d < 6u; d++) {
        uint x1 = i;
        uint y1 = j;
        uint z1 = k;
        bool out = false;
        if (d == 0u) {
            if (i == 0u) {
                out = true;
                x1 = n - 1u;
            } else {
                x1 = i - 1u;
            }
        }
        if (d == 1u) {
            if (i == n - 1u) {
                out = true;
                x1 = 0u;
            } else {
                x1 = i + 1u;
            }
        }
        if (d == 2u) {
            if (j == 0u) {
                out = true;
                y1 = n - 1u;
            } else {
                y1 = j - 1u;
            }
        }
        if (d == 3u) {
            if (j == n - 1u) {
                out = true;
                y1 = 0u;
            } else {
                y1 = j + 1u;
            }
        }
        if (d == 4u) {
            if (k == 0u) {
                out = true;
                z1 = n - 1u;
            } else {
                z1 = k - 1u;
            }
        }
        if (d == 5u) {
            if (k == n - 1u) {
                out = true;
                z1 = 0u;
            } else {
                z1 = k + 1u;
            }
        }
        uint b = s;
        if (out) {
            b = v[v[tracesmokebrick_NEXT] + s * 6u + d];
        }
        if (b >= burst_none) {
            v[at + d] = last + b - burst_none;
        } else {
            v[at + d] = b * m + tracesmokebrick_local(x1, y1, z1, n);
        }
    }
}

template <typename V_>
static uint tracesmokebrick_field(V_ v, uint f) {
    return v[tracesmokebrick_FIELDS] + f * (v[tracesmokebrick_CAP] * tracesmokebrick_BRICK + 3u);
}

template <typename V_>
static float tracesmokebrick_row(V_ v, uint l, uint x, uint i) {
    uint n = v[tracesmokebrick_NEAR + l] + i * 6u;
    uint c = v[tracesmokebrick_FACES + l];
    uint x1 = v[n + 1u];
    uint y1 = v[n + 3u];
    uint z1 = v[n + 5u];
    return real_of(v[c + i * 4u + 3u]) * real_of(v[x + i]) - real_of(v[c + i * 4u]) * real_of(v[x + v[n]]) - real_of(v[c + x1 * 4u]) * real_of(v[x + x1]) - real_of(v[c + i * 4u + 1u]) * real_of(v[x + v[n + 2u]]) - real_of(v[c + y1 * 4u + 1u]) * real_of(v[x + y1]) - real_of(v[c + i * 4u + 2u]) * real_of(v[x + v[n + 4u]]) - real_of(v[c + z1 * 4u + 2u]) * real_of(v[x + z1]);
}

template <typename V_>
static void tracesmokebrick_k_residual(V_ v, uint index_) {
    uint phi = tracesmokebrick_field(v, tracesmokebrick_PHI);
    uint rhs = tracesmokebrick_field(v, tracesmokebrick_RHS);
    uint r = v[tracesmokebrick_RIGHT];
    uint at_ = index_;
    uint i = at_;
    v[r + i] = word_of(real_of(v[rhs + i]) - tracesmokebrick_row(v, 0u, phi, i));
}

template <typename V_, typename SUMS__>
static void tracesmokebrick_k_product(V_ v, SUMS__ sums_, uint index_, uint total_) {
    uint p = tracesmokebrick_field(v, tracesmokebrick_P);
    uint ap = tracesmokebrick_field(v, tracesmokebrick_AP);
    uint at_ = index_;
    float sum = 0.0f;
    uint i = at_;
    float a = tracesmokebrick_row(v, 0u, p, i);
    v[ap + i] = word_of(a);
    sum = sum + a * real_of(v[p + i]);
    sums_[0u * total_ + index_] = word_of(sum);
}

template <typename V_>
static void tracesmokebrick_k_prolong(V_ v, float coarse, uint up, uint index_) {
    uint l = 2u - up;
    uint m = tracesmokebrick_cells(l);
    uint x = v[tracesmokebrick_GUESS + l];
    uint from = v[tracesmokebrick_GUESS + l + 1u];
    uint at_ = index_;
    uint i = at_ % (m / 2u);
    at_ = at_ / (m / 2u);
    uint s = at_;
    uint j = x + s * m + i;
    v[j] = word_of(real_of(v[j]) + coarse * real_of(v[from + s * (m / 8u) + v[v[tracesmokebrick_PARENT + l] + i]]));
}

template <typename V_>
static uint tracesmokeburst_part(V_ v, uint k) {
    return v[v[tracesmokebrick_EXTRA] + k];
}

template <typename V_>
static uint tracesmokeburst_rim(V_ v, uint i, uint axis) {
    uint spot = v[tracesmokebrick_SPOT] + i % tracesmokeburst_BRICK * 3u;
    return tracesmokeburst_part(v, tracesmokespray_RIM) + i / tracesmokeburst_BRICK * 192u + 64u * axis + 8u * v[spot + (axis + 2u) % 3u] + v[spot + (axis + 1u) % 3u];
}

template <typename V_>
static float tracesmokeburst_positive(V_ v, uint i, uint axis) {
    uint last = v[tracesmokebrick_CAP] * tracesmokeburst_BRICK;
    uint n = v[v[tracesmokebrick_NEAR] + i * 6u + axis * 2u + 1u];
    if (n < last) {
        return real_of(v[tracesmokebrick_field(v, axis) + n]);
    }
    if (n == last + 1u) {
        return 0.0f;
    }
    return real_of(v[tracesmokeburst_rim(v, i, axis)]);
}

template <typename V_, typename SUMS__>
static void tracesmokeburst_k_rush(V_ v, SUMS__ sums_, uint index_, uint total_) {
    uint at_ = index_;
    float most = 0.0f;
    uint i = at_;
    float rate = tracesmokespray_SETTLE;
    for (uint axis = 0u; axis < 3u; axis++) {
        float m = real_of(v[tracesmokebrick_field(v, axis) + i]);
        float p = tracesmokeburst_positive(v, i, axis);
        rate = rate + num_max(num_max(num_abs(p), num_abs(m)), num_max(p, 0.0f) + num_max(0.0f - m, 0.0f));
    }
    if (rate > most) {
        most = rate;
    }
    sums_[0u * total_ + index_] = word_of(most);
}

template <typename V_>
static uint tracesmokebrick_index(V_ v, uint x, uint y, uint z) {
    uint s = v[v[tracesmokebrick_PAGE] + (z / 8u * v[tracesmokebrick_BY] + y / 8u) * v[tracesmokebrick_BX] + x / 8u];
    if (s == tracesmokebrick_NONE) {
        return tracesmokebrick_NONE;
    }
    return s * tracesmokebrick_BRICK + tracesmokebrick_local(x & 7u, y & 7u, z & 7u, 8u);
}

template <typename A_, typename B_, typename C_, typename K_>
static void tracesmokeburst_k_feed(A_ a, B_ b, C_ c, K_ k, uint index_) {
    uint r = tracesmokeburst_part(a, tracesmokespray_RATIO);
    uint bx = a[tracesmokebrick_BX];
    uint by = a[tracesmokebrick_BY];
    uint bz = a[tracesmokebrick_BZ];
    float scale = 0.0f;
    if (c[tracesmokespray_LAST_FAR] != 0u) {
        scale = float(r) * real_of(c[tracesmokespray_DT]) / real_of(c[tracesmokespray_LAST_FAR]);
    }
    uint at_ = index_;
    uint j = at_;
    uint x = j % bx * 8u + 4u + r;
    uint y = j / bx % by * 8u + 4u + r;
    uint z = j / (bx * by) * 8u + 4u + r;
    if (j % bx == 0u) {
        x = r - 1u;
    }
    if (j / (bx * by) == 0u) {
        z = r - 1u;
    }
    if (j % bx + 1u == bx) {
        x = bx * 8u + r;
    }
    if (j / bx % by + 1u == by) {
        y = by * 8u + r;
    }
    if (j / (bx * by) + 1u == bz) {
        z = bz * 8u + r;
    }
    uint n = tracesmokebrick_index(b, x / r + c[tracesmokespray_SEAM_LOW] - 1u, y / r - 1u, z / r + c[tracesmokespray_SEAM_LOW + 2u] - 1u);
    uint g = tracesmokeburst_part(a, tracesmokespray_GHOST) + j * 4u;
    uint back = a[tracesmokebrick_BACK] + j;
    for (uint w = 0u; w < 4u; w++) {
        if (n == tracesmokeburst_NONE) {
            a[g + w] = k[tracesmokespray_K_AIR + w];
        } else {
            a[g + w] = b[tracesmokeburst_part(b, tracesmokespray_GAS) + n * 4u + w];
        }
    }
    a[back] = 0u;
    if (n != tracesmokeburst_NONE) {
        a[back] = word_of(real_of(b[tracesmokebrick_field(b, tracesmokebrick_PHI) + n]) * scale);
    }
}

template <typename C_>
static uint tracesmokespray_side(C_ c, uint d) {
    uint x = c[tracesmokespray_SEAM + 1u] * c[tracesmokespray_SEAM + 2u];
    uint y = c[tracesmokespray_SEAM + 2u] * c[tracesmokespray_SEAM];
    uint z = c[tracesmokespray_SEAM] * c[tracesmokespray_SEAM + 1u];
    if (d < 2u) {
        return d * x;
    }
    if (d < 4u) {
        return 2u * x + (d - 2u) * y;
    }
    return 2u * (x + y) + (d - 4u) * z;
}

template <typename V_>
static bool tracesmokeburst_far(V_ v) {
    return tracesmokeburst_part(v, tracesmokespray_FAR) == 1u;
}

template <typename V_>
static uint tracesmokebrick_across(V_ v, uint page, uint d) {
    if (d == 0u) {
        return page - 1u;
    }
    if (d == 1u) {
        return page + 1u;
    }
    if (d == 2u) {
        return page - v[tracesmokebrick_BX];
    }
    if (d == 3u) {
        return page + v[tracesmokebrick_BX];
    }
    if (d == 4u) {
        return page - v[tracesmokebrick_BX] * v[tracesmokebrick_BY];
    }
    return page + v[tracesmokebrick_BX] * v[tracesmokebrick_BY];
}

template <typename V_>
static uint tracesmokeburst_place(V_ v, uint i, uint n, uint d, uint spare) {
    uint last = v[tracesmokebrick_CAP] * tracesmokeburst_BRICK;
    if (n < last) {
        return tracesmokeburst_part(v, tracesmokespray_GAS) + n * 4u;
    }
    if (n > last) {
        return spare;
    }
    if (tracesmokeburst_far(v)) {
        return v[tracesmokebrick_EXTRA] + tracesmokespray_AIR;
    }
    return tracesmokeburst_part(v, tracesmokespray_GHOST) + tracesmokebrick_across(v, v[v[tracesmokebrick_HOME] + i / tracesmokeburst_BRICK], d) * 4u;
}

template <typename V_, typename O_>
static void tracesmokeburst_cross(V_ v, float speed, float k, uint ll, uint l, uint r, uint rr, bool level, O_ o, uint at) {
    for (uint n = 0u; n < 4u; n++) {
        float c = speed * k;
        if (level && (n == 3u)) {
            c = c - tracesmokespray_SETTLE * k;
        }
        float up = 0.0f;
        float a = 0.0f;
        float b = 0.0f;
        if (c >= 0.0f) {
            up = real_of(v[l + n]);
            a = up - real_of(v[ll + n]);
            b = real_of(v[r + n]) - up;
        } else {
            up = real_of(v[r + n]);
            a = up - real_of(v[rr + n]);
            b = real_of(v[l + n]) - up;
        }
        float slope = 0.0f;
        if (a * b > 0.0f) {
            slope = a;
            if (num_abs(b) < num_abs(a)) {
                slope = b;
            }
        }
        o[at + n] = c * (up + 0.5f * (1.0f - num_abs(c)) * slope);
    }
}

template <typename A_, typename B_, typename C_, typename K_, typename I_>
static void tracesmokeburst_k_note(A_ a, B_ b, C_ c, K_ k, I_ i, uint d, uint index_) {
    uint r = tracesmokeburst_part(a, tracesmokespray_RATIO);
    bool fresh = c[tracesmokespray_GROUP] == c[tracesmokespray_DT];
    float dt = real_of(c[tracesmokespray_DT]);
    float rate = dt / real_of(tracesmokeburst_part(a, tracesmokespray_PITCH));
    float share = 1.0f / float(r * r);
    uint outside_[8] = {};
    uint spare = burst_outside;
    float o[4u] = {};
    uint axis = d / 2u;
    uint u = (axis + 1u) % 3u;
    uint w = (axis + 2u) % 3u;
    uint high = d & 1u;
    uint wide = c[tracesmokespray_SEAM + u];
    uint at_ = index_;
    uint n = at_;
    uint at = tracesmokespray_CLOCK + (tracesmokespray_side(c, d) + n) * tracesmokespray_FACE;
    if (fresh) {
        for (uint q = 0u; q < tracesmokespray_FACE; q++) {
            c[at + q] = 0u;
        }
    }
    uint cell[3u] = {};
    cell[axis] = 0u;
    if (high == 1u) {
        cell[axis] = c[tracesmokespray_SEAM + axis] - 1u;
    }
    cell[u] = n % wide;
    cell[w] = n / wide;
    uint out[3u] = {};
    for (uint q = 0u; q < 3u; q++) {
        out[q] = cell[q] + c[tracesmokespray_SEAM_LOW + q];
    }
    uint outer = tracesmokeburst_NONE;
    uint next = tracesmokeburst_NONE;
    if (d != 2u) {
        if (high == 1u) {
            out[axis] = out[axis] + 1u;
        } else {
            out[axis] = out[axis] - 1u;
        }
        outer = tracesmokebrick_index(b, out[0u], out[1u], out[2u]);
        next = outer;
        if (high == 1u) {
            out[axis] = out[axis] + 1u;
            next = tracesmokebrick_index(b, out[0u], out[1u], out[2u]);
        }
    }
    for (uint q = 0u; q < 4u; q++) {
        uint value = k[tracesmokespray_K_AIR + q];
        if (outer != tracesmokeburst_NONE) {
            value = b[tracesmokeburst_part(b, tracesmokespray_GAS) + outer * 4u + q];
        }
        c[at + tracesmokespray_BEYOND + q] = value;
        outside_[q] = value;
    }
    c[at + tracesmokespray_NORMAL] = i[tracesmokespray_WIND + axis];
    if (next != tracesmokeburst_NONE) {
        c[at + tracesmokespray_NORMAL] = b[tracesmokebrick_field(b, axis) + next];
    }
    for (uint l = 0u, l_end = r * r; l < l_end; l++) {
        uint near[3u] = {};
        near[axis] = 0u;
        if (high == 1u) {
            near[axis] = cell[axis] * r + r - 1u;
        }
        near[u] = cell[u] * r + l % r;
        near[w] = cell[w] * r + l / r;
        uint m = tracesmokebrick_index(a, near[0u], near[1u], near[2u]);
        if (m != tracesmokeburst_NONE) {
            if (fresh) {
                c[at + tracesmokespray_COVERED] = word_of(real_of(c[at + tracesmokespray_COVERED]) + share);
            }
            if (((a[tracesmokeburst_part(a, tracesmokespray_WALLS) + m] >> d) & 1u) == 0u) {
                float speed = real_of(a[tracesmokebrick_field(a, axis) + m]);
                if (high == 1u) {
                    speed = tracesmokeburst_positive(a, m, axis);
                }
                uint here = tracesmokeburst_part(a, tracesmokespray_GAS) + m * 4u;
                uint inside = tracesmokeburst_place(a, m, a[a[tracesmokebrick_NEAR] + m * 6u + (d ^ 1u)], d ^ 1u, spare);
                if (high == 1u) {
                    tracesmokeburst_cross(Beside{a, outside_}, speed, rate, inside, here, spare, spare, axis == 1u, o, 0u);
                } else {
                    tracesmokeburst_cross(Beside{a, outside_}, speed, rate, spare, spare, here, inside, axis == 1u, o, 0u);
                }
                for (uint q = 0u; q < 4u; q++) {
                    c[at + q] = word_of(real_of(c[at + q]) + o[q] * share / float(r));
                }
                c[at + tracesmokespray_VOLUME] = word_of(real_of(c[at + tracesmokespray_VOLUME]) + share * speed * dt);
            }
        }
    }
}

template <typename V_>
static uint tracesmokeburst_first(V_ v, uint s, uint axis) {
    uint page = v[v[tracesmokebrick_HOME] + s];
    if (axis == 0u) {
        return page % v[tracesmokebrick_BX] * 8u;
    }
    if (axis == 1u) {
        return page / v[tracesmokebrick_BX] % v[tracesmokebrick_BY] * 8u;
    }
    return page / (v[tracesmokebrick_BX] * v[tracesmokebrick_BY]) * 8u;
}

template <typename V_, typename C_>
static bool tracesmokeburst_owned(V_ v, C_ c, uint x, uint y, uint z) {
    if (!tracesmokeburst_far(v)) {
        return true;
    }
    uint lx = c[tracesmokespray_SEAM_LOW];
    uint lz = c[tracesmokespray_SEAM_LOW + 2u];
    return x < lx || z < lz || x >= lx + c[tracesmokespray_SEAM] || y >= c[tracesmokespray_SEAM + 1u] || z >= lz + c[tracesmokespray_SEAM + 2u];
}

template <typename C_>
static uint tracesmokespray_faceOf(C_ c, int x, int y, int z, uint axis) {
    int p = x;
    int q = y;
    int r = z;
    if (axis == 1u) {
        p = y;
        q = z;
        r = x;
    }
    if (axis == 2u) {
        p = z;
        q = x;
        r = y;
    }
    uint wide = c[tracesmokespray_SEAM + (axis + 1u) % 3u];
    if (q < int(0u) || r < int(0u) || q >= int(wide) || r >= int(c[tracesmokespray_SEAM + (axis + 2u) % 3u])) {
        return 0u;
    }
    uint d = axis * 2u;
    if (p == int(c[tracesmokespray_SEAM + axis])) {
        d = d + 1u;
    } else if (p != int(0u)) {
        return 0u;
    }
    return tracesmokespray_CLOCK + (tracesmokespray_side(c, d) + uint(r) * wide + uint(q)) * tracesmokespray_FACE;
}

template <typename C_, typename O_>
static void tracesmokeburst_blend(C_ c, uint row, O_ o, uint at) {
    float rest = 1.0f - num_clamp01(real_of(c[row + tracesmokespray_COVERED]));
    for (uint n = 0u; n < 4u; n++) {
        o[at + n] = o[at + n] * rest + real_of(c[row + n]);
    }
}

template <typename V_, typename C_, typename SUMS__>
static void tracesmokeburst_k_transport(V_ v, C_ c, SUMS__ sums_, uint index_, uint total_) {
    uint e = v[tracesmokebrick_EXTRA];
    uint last = v[tracesmokebrick_CAP] * tracesmokeburst_BRICK;
    float k = real_of(c[tracesmokespray_DT]) / real_of(tracesmokeburst_part(v, tracesmokespray_PITCH));
    bool distant = tracesmokeburst_far(v);
    uint r = tracesmokeburst_part(v, tracesmokespray_RATIO);
    uint q = tracesmokeburst_part(v, tracesmokespray_GAS);
    uint next = tracesmokeburst_part(v, tracesmokespray_NEXT);
    uint mass = tracesmokeburst_part(v, tracesmokespray_CROSS);
    uint walls = tracesmokeburst_part(v, tracesmokespray_WALLS);
    uint outside_[8] = {};
    uint spare = e + tracesmokespray_AIR;
    if (!distant) {
        spare = burst_outside;
    }
    float o[8u] = {};
    float sum[4u] = {};
    uint at_ = index_;
    float water = 0.0f;
    float heat = 0.0f;
    uint j = at_ % (tracesmokeburst_BRICK);
    at_ = at_ / (tracesmokeburst_BRICK);
    uint s = at_;
    uint i = s * tracesmokeburst_BRICK + j;
    uint spot = v[tracesmokebrick_SPOT] + j * 3u;
    uint x = tracesmokeburst_first(v, s, 0u) + v[spot];
    uint y = tracesmokeburst_first(v, s, 1u) + v[spot + 1u];
    uint z = tracesmokeburst_first(v, s, 2u) + v[spot + 2u];
    int rx = int(x) - int(c[tracesmokespray_SEAM_LOW]);
    int ry = int(y);
    int rz = int(z) - int(c[tracesmokespray_SEAM_LOW + 2u]);
    bool seam = ((((distant && rx >= int(0u) - int(1u)) && rz >= int(0u) - int(1u)) && rx <= int(c[tracesmokespray_SEAM])) && ry <= int(c[tracesmokespray_SEAM + 1u])) && rz <= int(c[tracesmokespray_SEAM + 2u]);
    bool mine = tracesmokeburst_owned(v, c, x, y, z);
    uint self = q + i * 4u;
    for (uint n = 0u; n < 4u; n++) {
        sum[n] = real_of(v[self + n]);
    }
    uint wall = v[walls + i];
    for (uint axis = 0u; axis < 3u; axis++) {
        uint one = v[v[tracesmokebrick_NEAR] + i * 6u + axis * 2u];
        uint two = v[v[tracesmokebrick_NEAR] + i * 6u + axis * 2u + 1u];
        uint low = spare;
        uint high = spare;
        if (!distant) {
            high = spare + 4u;
            uint g = x;
            if (axis == 1u) {
                g = y;
            }
            if (axis == 2u) {
                g = z;
            }
            if (g < 2u || g + 2u >= v[axis]) {
                tracesmokeburst_edge(outside_, c, x / r, y / r, z / r, axis);
            }
        }
        uint m = tracesmokeburst_place(v, i, one, axis * 2u, low);
        uint p = tracesmokeburst_place(v, i, two, axis * 2u + 1u, high);
        uint mm = m;
        uint pp = p;
        if (one < last) {
            mm = tracesmokeburst_place(v, one, v[v[tracesmokebrick_NEAR] + one * 6u + axis * 2u], axis * 2u, low);
        }
        if (two < last) {
            pp = tracesmokeburst_place(v, two, v[v[tracesmokebrick_NEAR] + two * 6u + axis * 2u + 1u], axis * 2u + 1u, high);
        }
        tracesmokeburst_cross(Beside{v, outside_}, real_of(v[tracesmokebrick_field(v, axis) + i]), k, mm, m, self, p, axis == 1u, o, 0u);
        tracesmokeburst_cross(Beside{v, outside_}, tracesmokeburst_positive(v, i, axis), k, m, self, p, pp, axis == 1u, o, 4u);
        uint rowA = 0u;
        uint rowB = 0u;
        if (seam) {
            rowA = tracesmokespray_faceOf(c, rx, ry, rz, axis);
            if (axis == 0u) {
                rowB = tracesmokespray_faceOf(c, rx + int(1u), ry, rz, axis);
            }
            if (axis == 1u) {
                rowB = tracesmokespray_faceOf(c, rx, ry + int(1u), rz, axis);
            }
            if (axis == 2u) {
                rowB = tracesmokespray_faceOf(c, rx, ry, rz + int(1u), axis);
            }
            if (rowA != 0u) {
                tracesmokeburst_blend(c, rowA, o, 0u);
            }
            if (rowB != 0u) {
                tracesmokeburst_blend(c, rowB, o, 4u);
            }
        }
        if (((wall >> (2u * axis)) & 1u) == 1u) {
            for (uint n = 0u; n < 4u; n++) {
                o[n] = 0.0f;
            }
        }
        if (((wall >> (2u * axis + 1u)) & 1u) == 1u) {
            for (uint n = 4u; n < 8u; n++) {
                o[n] = 0.0f;
            }
        }
        v[mass + i * 6u + axis * 2u] = word_of(o[0u] + o[1u] + o[3u]);
        v[mass + i * 6u + axis * 2u + 1u] = word_of(o[4u] + o[5u] + o[7u]);
        for (uint n = 0u; n < 4u; n++) {
            sum[n] = sum[n] + o[n] - o[n + 4u];
        }
        if (mine) {
            if (one >= last || (rowA != 0u)) {
                water = water - o[1u];
                heat = heat - o[2u];
            }
            if (two >= last || (rowB != 0u)) {
                water = water + o[5u];
                heat = heat + o[6u];
            }
        }
    }
    for (uint n = 0u; n < 4u; n++) {
        v[next + i * 4u + n] = word_of(sum[n]);
    }
    sums_[0u * total_ + index_] = word_of(water);
    sums_[1u * total_ + index_] = word_of(heat);
}

template <typename V_, typename C_>
static float tracesmokeburst_open(V_ v, C_ c, uint x, uint y, uint z, uint d, float face, float inside) {
    uint r = tracesmokeburst_part(v, tracesmokespray_RATIO);
    uint axis = d / 2u;
    int stop = int(c[tracesmokespray_SEAM + axis] * (d & 1u));
    int p = int(x / r);
    int q = int(y / r);
    int w = int(z / r);
    if (axis == 0u) {
        p = stop;
    }
    if (axis == 1u) {
        q = stop;
    }
    if (axis == 2u) {
        w = stop;
    }
    float outside = real_of(c[tracesmokespray_faceOf(c, p, q, w, axis) + tracesmokespray_NORMAL]);
    float sign = -1.0f;
    if ((d & 1u) == 1u) {
        sign = 1.0f;
    }
    float h = real_of(tracesmokeburst_part(v, tracesmokespray_PITCH));
    float leaves = num_max(0.0f, sign * (face + inside) * 0.5f);
    float enters = num_max(0.0f, 0.0f - sign * (face + outside) * 0.5f);
    return face + real_of(c[tracesmokespray_DT]) * (leaves * (inside - face) / h + enters * (outside - face) / (h * float(r)));
}

template <typename V_>
static float tracesmokeburst_carried(V_ v, uint f, uint i, uint d, float value, float flux, float wind) {
    uint last = v[tracesmokebrick_CAP] * tracesmokeburst_BRICK;
    uint near = v[tracesmokebrick_NEAR];
    uint j = v[near + i * 6u + d];
    if (j >= last) {
        if (flux > 0.0f) {
            return value;
        }
        return wind;
    }
    uint donor = i;
    uint back = v[near + i * 6u + (d ^ 1u)];
    float b = real_of(v[f + j]);
    if (flux < 0.0f) {
        donor = j;
        back = v[near + j * 6u + d];
        b = value;
    }
    float a = real_of(v[f + donor]);
    if (back >= last) {
        return a;
    }
    float dl = a - real_of(v[f + back]);
    float dr = b - a;
    if (dl * dr <= 0.0f) {
        return a;
    }
    if (num_abs(dl) < num_abs(dr)) {
        return a + 0.5f * dl;
    }
    return a + 0.5f * dr;
}

template <typename V_>
static float tracesmokeburst_heavy(V_ v, uint at) {
    return real_of(v[at]) + real_of(v[at + 1u]) + real_of(v[at + 3u]);
}

template <typename V_, typename C_, typename I_>
static void tracesmokeburst_k_momentum(V_ v, C_ c, I_ i, uint index_) {
    uint last = v[tracesmokebrick_CAP] * tracesmokeburst_BRICK;
    uint near = v[tracesmokebrick_NEAR];
    uint next = tracesmokeburst_part(v, tracesmokespray_NEXT);
    uint mass = tracesmokeburst_part(v, tracesmokespray_CROSS);
    uint walls = tracesmokeburst_part(v, tracesmokespray_WALLS);
    bool distant = tracesmokeburst_far(v);
    uint at_ = index_;
    uint j = at_ % (tracesmokeburst_BRICK);
    at_ = at_ / (tracesmokeburst_BRICK);
    uint s = at_;
    uint m = s * tracesmokeburst_BRICK + j;
    uint spot = v[tracesmokebrick_SPOT] + j * 3u;
    for (uint axis = 0u; axis < 3u; axis++) {
        uint f = tracesmokebrick_field(v, axis);
        uint to = tracesmokebrick_field(v, tracesmokebrick_U1 + axis) + m;
        float wind = real_of(i[tracesmokespray_WIND + axis]);
        float face = real_of(v[f + m]);
        uint n = v[near + m * 6u + axis * 2u];
        if (!distant && (v[spot + axis] == 7u)) {
            if (v[near + m * 6u + axis * 2u + 1u] == last + 2u) {
                uint at = tracesmokeburst_rim(v, m, axis);
                v[at] = word_of(tracesmokeburst_open(v, c, tracesmokeburst_first(v, s, 0u) + v[spot], tracesmokeburst_first(v, s, 1u) + v[spot + 1u], tracesmokeburst_first(v, s, 2u) + v[spot + 2u], axis * 2u + 1u, real_of(v[at]), face));
            }
        }
        if (((v[walls + m] >> (axis * 2u)) & 1u) == 1u) {
            v[to] = 0u;
        } else if (n >= last) {
            v[to] = word_of(wind);
            if ((n == last + 2u) && !distant) {
                v[to] = word_of(tracesmokeburst_open(v, c, tracesmokeburst_first(v, s, 0u) + v[spot], tracesmokeburst_first(v, s, 1u) + v[spot + 1u], tracesmokeburst_first(v, s, 2u) + v[spot + 2u], axis * 2u, face, real_of(v[f + v[near + m * 6u + axis * 2u + 1u]])));
            }
        } else {
            float change = 0.0f;
            for (uint d = 0u; d < 6u; d++) {
                float flux = real_of(v[mass + m * 6u + d]) + real_of(v[mass + n * 6u + d]);
                if ((d & 1u) == 0u) {
                    flux = 0.0f - flux;
                }
                if (flux != 0.0f) {
                    change = change + flux * (face - tracesmokeburst_carried(v, f, m, d, face, flux, wind));
                }
            }
            v[to] = word_of(face + change / num_max(tracesmokeburst_heavy(v, next + m * 4u) + tracesmokeburst_heavy(v, next + n * 4u), 1e-08f));
        }
    }
}

template <typename V_>
static uint tracesmokespray_part(V_ v, uint k) {
    return v[v[tracesmokebrick_EXTRA] + k];
}

template <typename V_>
static float tracesmokespray_low(V_ v, uint axis) {
    if (axis == 0u) {
        return -0.5f * real_of(tracesmokespray_part(v, tracesmokespray_PITCH)) * float(v[tracesmokebrick_NX]);
    }
    if (axis == 1u) {
        return 0.0f;
    }
    return -0.5f * real_of(tracesmokespray_part(v, tracesmokespray_PITCH)) * float(v[tracesmokebrick_NZ]);
}

static float vec_length(float3 a) {
    return sqrt(vec_dot(a, a));
}

static float tracesmokespray_bell(float3 d, float3 axis, float r, float h) {
    float z = vec_dot(d, axis);
    return num_max(0.0f, 1.0f - num_abs(z) / h) * num_clamp01(0.5f + (r - vec_length(vec_sub(d, vec_mul(axis, z)))) / h);
}

static float3 vec_unit(float3 a) {
    float n = vec_length(a);
    if (n < 1.2e-38f) {
        return float3(0.0f, 0.0f, 0.0f);
    }
    return vec_mul(a, 1.0f / n);
}

static float tracesmokespray_capacity(float dry, float water, float dust, float vapor) {
    return 1.005f * dry + 4.184f * (water - vapor) + 1.86f * vapor + 0.8f * dust;
}

static float tracesmokespray_warmth(float dry, float water, float heat, float dust, float vapor) {
    return tracesmokespray_BOIL + (heat - tracesmokespray_LATENT * vapor) / num_max(tracesmokespray_capacity(dry, water, dust, vapor), 1e-08f);
}

static float tracesmokespray_full(float t) {
    if (t >= tracesmokespray_BOIL) {
        return 100000000.0f;
    }
    float c = num_max(t - 273.15f, -100.0f);
    float e = num_min(tracesmokespray_PRESSURE - 1.0f, 610.94f * num_exp(17.625f * c / (243.04f + c)));
    return 287.05f / 461.5f * e / (tracesmokespray_PRESSURE - e);
}

far_call static tracesmokespray_State tracesmokespray_settle(float dry, float water, float heat, float dust) {
    float vapor = water;
    float t = tracesmokespray_warmth(dry, water, heat, dust, vapor);
    if (t < tracesmokespray_BOIL) {
        if (water > dry * tracesmokespray_full(t)) {
            float cold = num_max(t, 150.0f);
            float warm = num_min(tracesmokespray_BOIL, tracesmokespray_warmth(dry, water, heat, dust, 0.0f));
            for (uint k = 0u; k < 17u; k++) {
                float mid = (cold + warm) * 0.5f;
                if (tracesmokespray_warmth(dry, water, heat, dust, num_min(water, dry * tracesmokespray_full(mid))) > mid) {
                    cold = mid;
                } else {
                    warm = mid;
                }
            }
            float d = 0.5f * (cold + warm) - tracesmokespray_BOIL;
            vapor = num_clamp((heat - tracesmokespray_capacity(dry, water, dust, 0.0f) * d) / (tracesmokespray_LATENT - 2.324f * d), 0.0f, water);
            t = tracesmokespray_warmth(dry, water, heat, dust, vapor);
        }
    }
    float liquid = water - vapor;
    return tracesmokespray_State{t, liquid, dry + water + dust, (287.05f * dry + 461.5f * vapor) * t / tracesmokespray_PRESSURE + liquid / 1000.0f + dust / 2600.0f};
}

template <typename V_, typename C_, typename K_, typename I_, typename SUMS__>
static void tracesmokeburst_k_feedIn(V_ v, C_ c, K_ k, I_ i, SUMS__ sums_, uint index_, uint total_) {
    float dt = real_of(c[tracesmokespray_DT]);
    float h = real_of(tracesmokeburst_part(v, tracesmokespray_PITCH));
    uint q = tracesmokeburst_part(v, tracesmokespray_GAS);
    uint next = tracesmokeburst_part(v, tracesmokespray_NEXT);
    uint walls = tracesmokeburst_part(v, tracesmokespray_WALLS);
    float3 axis = vec_load(k, tracesmokespray_K_AXIS);
    float3 origin = vec_load(i, tracesmokespray_ORIGIN);
    float radius = real_of(i[tracesmokespray_BELL]);
    bool fires = (k[tracesmokespray_K_BELLS + 3u] != 0u) || (k[tracesmokespray_K_BELLS + 13u * 4u + 3u] != 0u);
    float reach = 5.0f + radius + 2.0f * h;
    float hot = real_of(i[tracesmokespray_KELVIN]) - tracesmokespray_BOIL;
    float cold = real_of(i[tracesmokespray_WATER_KELVIN]) - tracesmokespray_BOIL;
    float mild = real_of(i[tracesmokespray_AIR_KELVIN]) - tracesmokespray_BOIL;
    float release = real_of(k[tracesmokespray_K_RELEASE]);
    uint temp = tracesmokebrick_field(v, tracesmokebrick_SMOKE);
    uint liquid = tracesmokebrick_field(v, tracesmokebrick_WARM);
    uint rho = tracesmokebrick_field(v, tracesmokebrick_SMOKE1);
    uint expand = tracesmokebrick_field(v, tracesmokebrick_WARM1);
    uint at_ = index_;
    float water = 0.0f;
    float heat = 0.0f;
    uint j = at_ % (tracesmokeburst_BRICK);
    at_ = at_ / (tracesmokeburst_BRICK);
    uint s = at_;
    uint m = s * tracesmokeburst_BRICK + j;
    uint spot = v[tracesmokebrick_SPOT] + j * 3u;
    uint x = tracesmokeburst_first(v, s, 0u) + v[spot];
    uint y = tracesmokeburst_first(v, s, 1u) + v[spot + 1u];
    uint z = tracesmokeburst_first(v, s, 2u) + v[spot + 2u];
    float3 p = float3(tracesmokespray_low(v, 0u) + (float(x) + 0.5f) * h, (float(y) + 0.5f) * h, tracesmokespray_low(v, 2u) + (float(z) + 0.5f) * h);
    uint wall = v[walls + m];
    bool solid = (wall & 64u) != 0u;
    float jet = 0.0f;
    float spray = 0.0f;
    float dust = 0.0f;
    float3 push = float3(0.0f, 0.0f, 0.0f);
    if ((((fires && !solid) && num_abs(p.x - origin.x) < reach) && num_abs(p.y - origin.y) < reach) && num_abs(p.z - origin.z) < reach) {
        if (tracesmokeburst_owned(v, c, x, y, z)) {
            for (uint n = 0u; n < 33u; n++) {
                uint b = tracesmokespray_K_BELLS + n * 4u;
                if (k[b + 3u] != 0u) {
                    jet = jet + real_of(k[b + 3u]) * tracesmokespray_bell(vec_sub(p, vec_load(k, b)), axis, radius, h);
                }
            }
        }
    }
    if ((!solid && !tracesmokeburst_far(v)) && p.y < 13.0f) {
        float r = sqrt(p.x * p.x + p.z * p.z);
        float ux = p.x / num_max(r, 0.001f);
        float uz = p.z / num_max(r, 0.001f);
        if ((r <= 7.0f && ((wall & 4u) != 0u)) && p.y < 2.0f) {
            spray = real_of(k[tracesmokespray_K_PLATE]);
            float spin = 0.08f * num_sin(12.0f * num_atan2(p.z, p.x) + real_of(k[tracesmokespray_K_PORT]));
            push = float3(-0.2f * ux - spin * uz, 1.0f, -0.2f * uz + spin * ux);
        } else if (num_abs(r - 7.5f) <= h && num_abs(p.y - 11.3f) < 0.5f * h) {
            spray = real_of(k[tracesmokespray_K_HEADER]);
            push = float3(0.0f - ux, -1.0f, 0.0f - uz);
        }
        if ((r > 8.0f && r < 12.0f) && p.y < h) {
            dust = real_of(k[tracesmokespray_K_DUST]);
        }
        if (spray > 0.0f) {
            push = vec_mul(vec_unit(push), real_of(k[tracesmokespray_K_SPRAY]) * spray);
        }
    }
    uint a = q + m * 4u;
    uint g = next + m * 4u;
    float gas = real_of(v[g]);
    float wet = real_of(v[g + 1u]);
    float warm = real_of(v[g + 2u]);
    float soil = real_of(v[g + 3u]);
    for (uint n = 0u; n < 4u; n++) {
        v[g + n] = 0u;
    }
    if (jet + spray + dust > 0.0f) {
        float vapor = dt * 0.45f * jet;
        float more = (1.005f * dt * 0.55f * jet + 1.86f * vapor) * hot + vapor * tracesmokespray_LATENT + spray * dt * 4.184f * cold + dust * dt * 0.8f * mild;
        gas = gas + dt * 0.55f * jet;
        wet = wet + vapor + dt * spray;
        warm = warm + more;
        soil = soil + dt * dust;
        water = water + vapor + dt * spray;
        heat = heat + more;
        vec_store(v, g, vec_mul(vec_add(vec_mul(axis, jet * real_of(i[tracesmokespray_SPEED])), push), dt));
        v[g + 3u] = word_of((jet + spray + dust) * dt);
    }
    v[a] = word_of(gas);
    v[a + 1u] = word_of(wet);
    v[a + 2u] = word_of(warm);
    v[a + 3u] = word_of(soil);
    tracesmokespray_State t = tracesmokespray_settle(gas, wet, warm, soil);
    if (!(t.kelvin < 20000.0f && t.kelvin >= 100.0f) || wet < -1e-06f || !(gas > 0.0f)) {
        c[tracesmokespray_FAILED] = c[tracesmokespray_FAILED] | 4u;
    }
    v[temp + m] = word_of(t.kelvin);
    v[liquid + m] = word_of(t.liquid);
    v[rho + m] = word_of(t.mass);
    v[expand + m] = word_of(h * (t.volume - real_of(k[burst_rest])) / (dt * t.volume + num_max(h / 343.0f, release * t.volume)));
    if (solid) {
        v[liquid + m] = 0u;
        v[rho + m] = word_of(-1.0f);
        v[expand + m] = 0u;
    }
    sums_[0u * total_ + index_] = word_of(water);
    sums_[1u * total_ + index_] = word_of(heat);
}

template <typename V_>
static float tracesmokeburst_lower(V_ v, uint f, uint i, uint axis) {
    uint n = v[v[tracesmokebrick_NEAR] + i * 6u + axis * 2u];
    if (n >= v[tracesmokebrick_CAP] * tracesmokeburst_BRICK) {
        return real_of(v[f + i]);
    }
    return real_of(v[f + n]);
}

template <typename V_>
static float3 tracesmokeburst_curl(V_ v, uint i, float h) {
    uint a = tracesmokebrick_field(v, 0u);
    uint b = tracesmokebrick_field(v, 1u);
    uint c = tracesmokebrick_field(v, 2u);
    float x = real_of(v[a + i]);
    float y = real_of(v[b + i]);
    float z = real_of(v[c + i]);
    return float3((z - tracesmokeburst_lower(v, c, i, 1u) - y + tracesmokeburst_lower(v, b, i, 2u)) / h, (x - tracesmokeburst_lower(v, a, i, 2u) - z + tracesmokeburst_lower(v, c, i, 0u)) / h, (y - tracesmokeburst_lower(v, b, i, 0u) - x + tracesmokeburst_lower(v, a, i, 1u)) / h);
}

template <typename V_>
static void tracesmokeburst_k_curls(V_ v, uint index_) {
    uint last = v[tracesmokebrick_CAP] * tracesmokeburst_BRICK;
    uint w = tracesmokeburst_part(v, tracesmokespray_CURL);
    float h = real_of(tracesmokeburst_part(v, tracesmokespray_PITCH));
    uint at_ = index_;
    uint i = at_;
    float3 o = tracesmokeburst_curl(v, i, h);
    v[w + i] = word_of(vec_length(o));
    vec_store(v, w + last + i * 3u, o);
}

template <typename V_>
static void tracesmokeburst_k_vortices(V_ v, uint index_) {
    uint last = v[tracesmokebrick_CAP] * tracesmokeburst_BRICK;
    uint w = tracesmokeburst_part(v, tracesmokespray_CURL);
    uint at_ = index_;
    uint i = at_;
    float g[3u] = {};
    for (uint axis = 0u; axis < 3u; axis++) {
        uint up = v[v[tracesmokebrick_NEAR] + i * 6u + axis * 2u + 1u];
        if (up >= last) {
            up = i;
        }
        g[axis] = real_of(v[w + up]) - tracesmokeburst_lower(v, w, i, axis);
    }
    float3 d = float3(g[0u], g[1u], g[2u]);
    vec_store(v, tracesmokeburst_part(v, tracesmokespray_CROSS) + i * 6u, vec_cross(vec_mul(d, 1.0f / num_max(1e-05f, vec_length(d))), vec_load(v, w + last + i * 3u)));
}

template <typename V_, typename C_, typename K_, typename I_>
static void tracesmokeburst_k_force(V_ v, C_ c, K_ k, I_ i, uint index_) {
    uint last = v[tracesmokebrick_CAP] * tracesmokeburst_BRICK;
    float dt = real_of(c[tracesmokespray_DT]);
    float h = real_of(tracesmokeburst_part(v, tracesmokespray_PITCH));
    uint q = tracesmokeburst_part(v, tracesmokespray_GAS);
    uint next = tracesmokeburst_part(v, tracesmokespray_NEXT);
    uint walls = tracesmokeburst_part(v, tracesmokespray_WALLS);
    uint turn = tracesmokeburst_part(v, tracesmokespray_CROSS);
    uint rho = tracesmokebrick_field(v, tracesmokebrick_SMOKE1);
    float calm = real_of(k[tracesmokespray_K_AIR]) + real_of(k[tracesmokespray_K_AIR + 1u]);
    float keep = real_of(i[tracesmokespray_CONFINE]);
    uint at_ = index_;
    uint m = at_;
    for (uint axis = 0u; axis < 3u; axis++) {
        uint f = tracesmokebrick_field(v, tracesmokebrick_U1 + axis) + m;
        if (((v[walls + m] >> (2u * axis)) & 1u) == 1u) {
            v[f] = 0u;
        } else {
            uint j = v[v[tracesmokebrick_NEAR] + m * 6u + axis * 2u];
            if (j >= last) {
                j = m;
            }
            float speed = real_of(v[f]);
            if (axis == 1u) {
                speed = speed + dt * tracesmokeburst_GRAVITY * (2.0f * calm / (real_of(v[rho + m]) + real_of(v[rho + j])) - 1.0f);
            }
            float came = real_of(v[next + m * 4u + 3u]) + real_of(v[next + j * 4u + 3u]);
            if (came > 0.0f) {
                float all = num_max(1e-08f, tracesmokeburst_heavy(v, q + m * 4u) + tracesmokeburst_heavy(v, q + j * 4u));
                speed = speed + (real_of(v[next + m * 4u + axis]) + real_of(v[next + j * 4u + axis])) / all - came / all * speed;
            }
            if (keep > 0.0f) {
                speed = speed + 0.5f * keep * h * dt * (real_of(v[turn + m * 6u + axis]) + real_of(v[turn + j * 6u + axis]));
            }
            v[f] = word_of(speed);
        }
    }
}

template <typename B_, typename A_, typename C_>
static void tracesmokeburst_k_gather(B_ b, A_ a, C_ c, uint index_) {
    uint r = tracesmokeburst_part(a, tracesmokespray_RATIO);
    uint walls = tracesmokeburst_part(b, tracesmokespray_WALLS);
    uint q = tracesmokeburst_part(b, tracesmokespray_GAS);
    uint aq = tracesmokeburst_part(a, tracesmokespray_GAS);
    uint aw = tracesmokeburst_part(a, tracesmokespray_WALLS);
    float dt = real_of(c[tracesmokespray_DT]);
    float sum[3u] = {};
    uint count[3u] = {};
    float got[4u] = {};
    uint cell[3u] = {};
    uint at_ = index_;
    uint j = at_ % (tracesmokeburst_BRICK);
    at_ = at_ / (tracesmokeburst_BRICK);
    uint s = at_;
    uint m = s * tracesmokeburst_BRICK + j;
    uint spot = b[tracesmokebrick_SPOT] + j * 3u;
    uint x = tracesmokeburst_first(b, s, 0u) + b[spot];
    uint y = tracesmokeburst_first(b, s, 1u) + b[spot + 1u];
    uint z = tracesmokeburst_first(b, s, 2u) + b[spot + 2u];
    uint lx = c[tracesmokespray_SEAM_LOW];
    uint lz = c[tracesmokespray_SEAM_LOW + 2u];
    bool reached = (((x >= lx && z >= lz) && x <= lx + c[tracesmokespray_SEAM]) && y <= c[tracesmokespray_SEAM + 1u]) && z <= lz + c[tracesmokespray_SEAM + 2u];
    if (reached && ((b[walls + m] & 64u) == 0u)) {
        cell[0u] = x - lx;
        cell[1u] = y;
        cell[2u] = z - lz;
        bool inner = (cell[0u] < c[tracesmokespray_SEAM] && cell[1u] < c[tracesmokespray_SEAM + 1u]) && cell[2u] < c[tracesmokespray_SEAM + 2u];
        for (uint n = 0u; n < 3u; n++) {
            sum[n] = 0.0f;
            count[n] = 0u;
        }
        uint covered = 0u;
        if (inner) {
            uint n4 = 0u;
            for (uint n = 0u; n < 4u; n++) {
                got[n] = 0.0f;
            }
            for (uint l = 0u, l_end = r * r * r; l < l_end; l++) {
                uint ox = l % r;
                uint oy = l / r % r;
                uint oz = l / (r * r);
                uint n1 = tracesmokebrick_index(a, cell[0u] * r + ox, cell[1u] * r + oy, cell[2u] * r + oz);
                if (n1 != tracesmokeburst_NONE) {
                    covered = covered + 1u;
                    if ((a[aw + n1] & 64u) == 0u) {
                        for (uint n = 0u; n < 4u; n++) {
                            got[n] = got[n] + real_of(a[aq + n1 * 4u + n]);
                        }
                        n4 = n4 + 1u;
                    }
                    if (ox == 0u) {
                        sum[0u] = sum[0u] + real_of(a[tracesmokebrick_field(a, 0u) + n1]);
                        count[0u] = count[0u] + 1u;
                    }
                    if (oy == 0u) {
                        sum[1u] = sum[1u] + real_of(a[tracesmokebrick_field(a, 1u) + n1]);
                        count[1u] = count[1u] + 1u;
                    }
                    if (oz == 0u) {
                        sum[2u] = sum[2u] + real_of(a[tracesmokebrick_field(a, 2u) + n1]);
                        count[2u] = count[2u] + 1u;
                    }
                }
            }
            if (n4 > 0u) {
                for (uint n = 0u; n < 4u; n++) {
                    got[n] = (got[n] + float(r * r * r - n4) * real_of(b[q + m * 4u + n])) / float(r * r * r);
                }
                for (uint n = 0u; n < 4u; n++) {
                    b[q + m * 4u + n] = word_of(got[n]);
                }
                tracesmokespray_State t = tracesmokespray_settle(got[0u], got[1u], got[2u], got[3u]);
                b[tracesmokebrick_field(b, tracesmokebrick_SMOKE) + m] = word_of(t.kelvin);
                b[tracesmokebrick_field(b, tracesmokebrick_WARM) + m] = word_of(t.liquid);
                b[tracesmokebrick_field(b, tracesmokebrick_SMOKE1) + m] = word_of(t.mass);
            }
        }
        if (covered == r * r * r) {
            b[walls + m] = b[walls + m] | 128u;
        }
        for (uint axis = 0u; axis < 3u; axis++) {
            uint f = tracesmokebrick_field(b, tracesmokebrick_U1 + axis) + m;
            if (((count[axis] != r * r) && cell[axis] > 0u) && inner) {
                for (uint l = 0u, l_end = r * r; l < l_end; l++) {
                    uint at[3u] = {};
                    for (uint n = 0u; n < 3u; n++) {
                        at[n] = cell[n] * r;
                    }
                    at[(axis + 1u) % 3u] = at[(axis + 1u) % 3u] + l % r;
                    at[(axis + 2u) % 3u] = at[(axis + 2u) % 3u] + l / r;
                    if (tracesmokebrick_index(a, at[0u], at[1u], at[2u]) == tracesmokeburst_NONE) {
                        at[axis] = at[axis] - 1u;
                        uint n1 = tracesmokebrick_index(a, at[0u], at[1u], at[2u]);
                        if (n1 != tracesmokeburst_NONE) {
                            sum[axis] = sum[axis] + tracesmokeburst_positive(a, n1, axis);
                            count[axis] = count[axis] + 1u;
                        }
                    }
                }
            }
            uint row = tracesmokespray_faceOf(c, int(cell[0u]), int(cell[1u]), int(cell[2u]), axis);
            float speed = real_of(b[f]);
            if (row != 0u) {
                speed = real_of(c[row + tracesmokespray_VOLUME]) / dt + speed * (1.0f - num_clamp01(real_of(c[row + tracesmokespray_COVERED])));
            } else if (count[axis] > 0u) {
                speed = (sum[axis] + float(r * r - count[axis]) * speed) / float(r * r);
            }
            b[f] = word_of(speed);
            if (((b[walls + m] >> (2u * axis)) & 1u) == 1u) {
                b[f] = 0u;
            }
        }
    }
}

template <typename V_>
static float tracesmokeburst_reachOut(V_ v) {
    if (tracesmokeburst_far(v)) {
        return 1.0f;
    }
    return 1.0f / float(tracesmokeburst_part(v, tracesmokespray_RATIO));
}

template <typename V_, typename I_>
static float tracesmokeburst_loose(V_ v, I_ i, uint m, uint axis, uint n) {
    if ((n == v[tracesmokebrick_CAP] * tracesmokeburst_BRICK + 2u) && !tracesmokeburst_far(v)) {
        return real_of(v[tracesmokeburst_rim(v, m, axis)]);
    }
    return real_of(i[tracesmokespray_WIND + axis]);
}

template <typename V_>
static float tracesmokeburst_beyond(V_ v, uint i, uint d, uint n) {
    uint page = v[v[tracesmokebrick_HOME] + i / tracesmokeburst_BRICK];
    if (n == v[tracesmokebrick_CAP] * tracesmokeburst_BRICK) {
        return real_of(v[v[tracesmokebrick_BACK] + tracesmokebrick_across(v, page, d)]);
    }
    return real_of(v[v[tracesmokebrick_BACK] + page]);
}

template <typename V_, typename I_>
static void tracesmokeburst_k_projectFaces(V_ v, I_ i, uint index_) {
    uint last = v[tracesmokebrick_CAP] * tracesmokeburst_BRICK;
    uint near = v[tracesmokebrick_NEAR];
    uint walls = tracesmokeburst_part(v, tracesmokespray_WALLS);
    uint rho = tracesmokebrick_field(v, tracesmokebrick_SMOKE1);
    uint grown = tracesmokebrick_field(v, tracesmokebrick_WARM1);
    uint faces = v[tracesmokebrick_FACES];
    float ghost = tracesmokeburst_reachOut(v);
    bool distant = tracesmokeburst_far(v);
    uint at_ = index_;
    uint m = at_;
    for (uint w = 0u; w < 4u; w++) {
        v[faces + m * 4u + w] = 0u;
    }
    float mine = real_of(v[rho + m]);
    uint mask = v[walls + m];
    float right = 0.0f;
    if (mine > 0.0f) {
        float sum = 0.0f;
        float flow = 0.0f;
        float outside = 0.0f;
        for (uint d = 0u; d < 6u; d++) {
            uint f = tracesmokebrick_field(v, tracesmokebrick_U1 + d / 2u);
            uint j = v[near + m * 6u + d];
            bool shutFace = (j == last + 1u) || (((mask >> d) & 1u) == 1u);
            if ((d & 1u) == 0u) {
                flow = flow - real_of(v[f + m]);
            } else if (!shutFace) {
                if (j < last) {
                    flow = flow + real_of(v[f + j]);
                } else {
                    flow = flow + tracesmokeburst_loose(v, i, m, d / 2u, j);
                }
            }
            if (!shutFace) {
                if (j < last) {
                    float b = 2.0f / (mine + real_of(v[rho + j]));
                    sum = sum + b;
                    if ((d & 1u) == 0u) {
                        v[faces + m * 4u + d / 2u] = word_of(b);
                    }
                } else {
                    sum = sum + ghost / mine;
                    outside = outside + tracesmokeburst_beyond(v, m, d, j) * ghost / mine;
                }
            }
        }
        v[faces + m * 4u + 3u] = word_of(sum);
        right = real_of(v[grown + m]) - flow + outside;
        if (distant && ((mask & 128u) != 0u)) {
            right = 0.0f;
        }
    }
    v[tracesmokebrick_field(v, tracesmokebrick_RHS) + m] = word_of(right);
}

template <typename V_, typename I_>
static void tracesmokeburst_k_projectSpeeds(V_ v, I_ i, uint index_) {
    uint last = v[tracesmokebrick_CAP] * tracesmokeburst_BRICK;
    uint near = v[tracesmokebrick_NEAR];
    uint walls = tracesmokeburst_part(v, tracesmokespray_WALLS);
    uint rho = tracesmokebrick_field(v, tracesmokebrick_SMOKE1);
    uint phi = tracesmokebrick_field(v, tracesmokebrick_PHI);
    float ghost = tracesmokeburst_reachOut(v);
    uint at_ = index_;
    uint m = at_;
    float mine = real_of(v[rho + m]);
    float here = real_of(v[phi + m]);
    uint mask = v[walls + m];
    for (uint axis = 0u; axis < 3u; axis++) {
        uint j = v[near + m * 6u + axis * 2u];
        uint up = v[near + m * 6u + axis * 2u + 1u];
        if (up >= last) {
            uint at = tracesmokeburst_rim(v, m, axis);
            if ((up == last + 1u) || (((mask >> (axis * 2u + 1u)) & 1u) == 1u)) {
                v[at] = 0u;
            } else {
                v[at] = word_of(tracesmokeburst_loose(v, i, m, axis, up) - (tracesmokeburst_beyond(v, m, axis * 2u + 1u, up) - here) * ghost / mine);
            }
        }
        float value = 0.0f;
        if ((((mask >> (axis * 2u)) & 1u) == 0u) && (j != last + 1u)) {
            float b = ghost / mine;
            float other = 0.0f;
            if (j < last) {
                b = 2.0f / (mine + real_of(v[rho + j]));
                other = real_of(v[phi + j]);
            } else {
                other = tracesmokeburst_beyond(v, m, axis * 2u, j);
            }
            value = real_of(v[tracesmokebrick_field(v, tracesmokebrick_U1 + axis) + m]) - b * (here - other);
        }
        v[tracesmokebrick_field(v, axis) + m] = word_of(value);
    }
}

template <typename C_> static void tracesmokeburst_edge(thread uint *outside, C_ c, uint x, uint y, uint z, uint axis) {
    for (uint high = 0; high < 2; high++) {
        int3 p = int3(x, y, z);
        p[axis] = int(c[tracesmokespray_SEAM + axis] * high);
        uint row = tracesmokespray_faceOf(c, p.x, p.y, p.z, axis);
        for (uint n = 0; n < 4; n++) outside[high * 4 + n] = c[row + tracesmokespray_BEYOND + n];
    }
}

// @kernel rest: k=buffer
static void burst_air(device uint *k) {
    uint at = tracesmokespray_K_AIR;
    k[burst_rest] = word_of(tracesmokespray_settle(real_of(k[at]), real_of(k[at + 1]), real_of(k[at + 2]), real_of(k[at + 3])).volume);
}

// ---- Multigrid on bricks ----

// Where a cell of a brick with n cells a side is: tracesmokebrick.local backwards.
static uint3 brick_spot(uint i, uint n) {
    if (n == 1) return 0;
    uint half_ = n * n * n / 2, color = i / half_, r = i % half_, y = r / (n / 2) % n, z = r / (n / 2) / n;
    return uint3(2 * (r % (n / 2)) + ((color + y + z) & 1), y, z);
}

// What the six neighbors of a cell add to it.
static float brick_beside(device uint *v, uint level, uint x, uint i) {
    uint n = v[tracesmokebrick_NEAR + level] + i * 6, c = v[tracesmokebrick_FACES + level];
    float sum = 0.f;
    for (uint a = 0; a < 3; a++) {
        uint low = v[n + 2 * a], high = v[n + 2 * a + 1];
        sum += real_of(v[c + i * 4 + a]) * real_of(v[x + low]) + real_of(v[c + high * 4 + a]) * real_of(v[x + high]);
    }
    return sum;
}

// tracesmokebrick.sweep, one thread for each cell of a color. Bricks of one cell
// alternate as a whole.
// @kernel sweep: v=buffer level=whole color=whole zero=whole
static void brick_sweep(device uint *v, uint level, uint color, uint zero, uint index_) {
    uint m = tracesmokebrick_cells(level), i = index_;
    if (m == 1) {
        uint page = v[v[tracesmokebrick_HOME] + index_], bx = v[tracesmokebrick_BX], by = v[tracesmokebrick_BY];
        if (((page % bx + page / bx % by + page / (bx * by)) & 1) != color) return;
    } else i = index_ / (m / 2) * m + color * (m / 2) + index_ % (m / 2);
    uint x = v[tracesmokebrick_GUESS + level];
    float whole = real_of(v[v[tracesmokebrick_FACES + level] + i * 4 + 3]), value = 0.f;
    if (whole > 0.f) {
        value = real_of(v[v[tracesmokebrick_RIGHT + level] + i]);
        if (!zero) value += brick_beside(v, level, x, i);
        value /= whole;
    }
    v[x + i] = word_of(value);
}

// The coarser operators of tracesmokebrick.coarsen, one thread for each coarse cell.
// @kernel coarsen: v=buffer level=whole
static void brick_coarsen(device uint *v, uint level, uint index_) {
    uint m = tracesmokebrick_cells(level), n = 8 >> level, s = index_ / m;
    uint3 low = 2 * brick_spot(index_ % m, n);
    float4 sum = 0.f;
    for (uint k = 0; k < 8; k++) {
        uint3 side = uint3(k & 1, k >> 1 & 1, k >> 2), p = low + side;
        uint f = v[tracesmokebrick_FACES + level - 1] + (s * m * 8 + tracesmokebrick_local(p.x, p.y, p.z, 2 * n)) * 4;
        sum.w += real_of(v[f + 3]);
        for (uint a = 0; a < 3; a++) {
            // A face between two of the eight cells is none of the coarse one.
            if (side[a]) sum.w -= 2.f * real_of(v[f + a]);
            else sum[a] += real_of(v[f + a]);
        }
    }
    for (uint a = 0; a < 4; a++) v[v[tracesmokebrick_FACES + level] + index_ * 4 + a] = word_of(sum[a]);
}

// The error of the even cells becomes the right side of the next level.
// @kernel restrict: v=buffer level=whole
static void brick_restrict(device uint *v, uint level, uint index_) {
    uint m = tracesmokebrick_cells(level + 1), n = 4 >> level, s = index_ / m;
    uint3 low = 2 * brick_spot(index_ % m, n);
    float sum = 0.f;
    for (uint k = 0; k < 8; k++) {
        if (popcount(k) & 1) continue;
        uint3 p = low + uint3(k & 1, k >> 1 & 1, k >> 2);
        uint j = s * m * 8 + tracesmokebrick_local(p.x, p.y, p.z, 2 * n);
        sum += real_of(v[v[tracesmokebrick_RIGHT + level] + j]) - tracesmokebrick_row(v, level, v[tracesmokebrick_GUESS + level], j);
    }
    v[v[tracesmokebrick_RIGHT + level + 1] + index_] = word_of(sum);
}

// The lengths of tracesmokebrick.solve. It always takes the same number of rounds.
// @kernel firstPower:
static void brick_firstPower(device uint *held_) { held_[RHO] = held_[NEXT]; }

// @kernel alpha:
static void brick_alpha(device uint *held_) {
    float sum = real_of(held_[PRODUCT]);
    held_[ALPHA] = word_of(sum > 1e-30f ? real_of(held_[RHO]) / sum : 0.f);
}

// @kernel beta:
static void brick_beta(device uint *held_) {
    float power = real_of(held_[RHO]);
    held_[BETA] = word_of(power > 1e-30f ? real_of(held_[NEXT]) / power : 0.f);
    held_[RHO] = held_[NEXT];
}

// kernel link: v=buffer s=whole l=whole
kernel void link(device uint *buffer0 [[buffer(0)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    tracesmokebrick_k_link(buffer0, words_[0], words_[1], index_);
}

// kernel residual: v=buffer
kernel void residual(device uint *buffer0 [[buffer(0)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    tracesmokebrick_k_residual(buffer0, index_);
}

// kernel product: v=buffer sums_=buffer
kernel void product(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    tracesmokebrick_k_product(buffer0, buffer1, index_, total_);
}

// kernel prolong: v=buffer coarse=real up=whole
kernel void prolong(device uint *buffer0 [[buffer(0)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    tracesmokebrick_k_prolong(buffer0, real_of(words_[0]), words_[1], index_);
}

// kernel rush: v=buffer sums_=buffer
kernel void rush(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    tracesmokeburst_k_rush(buffer0, buffer1, index_, total_);
}

// kernel feed: a=buffer b=buffer c=buffer k=buffer
kernel void feed(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], device uint *buffer3 [[buffer(3)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    tracesmokeburst_k_feed(buffer0, buffer1, buffer2, buffer3, index_);
}

// kernel note: a=buffer b=buffer c=buffer k=buffer i=buffer d=whole
kernel void note(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], device uint *buffer3 [[buffer(3)]], device uint *buffer4 [[buffer(4)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    tracesmokeburst_k_note(buffer0, buffer1, buffer2, buffer3, buffer4, words_[0], index_);
}

// kernel transport: v=buffer c=buffer sums_=buffer
kernel void transport(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    tracesmokeburst_k_transport(buffer0, buffer1, buffer2, index_, total_);
}

// kernel momentum: v=buffer c=buffer i=buffer
kernel void momentum(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    tracesmokeburst_k_momentum(buffer0, buffer1, buffer2, index_);
}

// kernel feedIn: v=buffer c=buffer k=buffer i=buffer sums_=buffer
kernel void feedIn(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], device uint *buffer3 [[buffer(3)]], device uint *buffer4 [[buffer(4)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    tracesmokeburst_k_feedIn(buffer0, buffer1, buffer2, buffer3, buffer4, index_, total_);
}

// kernel curls: v=buffer
kernel void curls(device uint *buffer0 [[buffer(0)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    tracesmokeburst_k_curls(buffer0, index_);
}

// kernel vortices: v=buffer
kernel void vortices(device uint *buffer0 [[buffer(0)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    tracesmokeburst_k_vortices(buffer0, index_);
}

// kernel force: v=buffer c=buffer k=buffer i=buffer
kernel void force(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], device uint *buffer3 [[buffer(3)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    tracesmokeburst_k_force(buffer0, buffer1, buffer2, buffer3, index_);
}

// kernel gather: b=buffer a=buffer c=buffer
kernel void gather(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    tracesmokeburst_k_gather(buffer0, buffer1, buffer2, index_);
}

// kernel projectFaces: v=buffer i=buffer
kernel void projectFaces(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    tracesmokeburst_k_projectFaces(buffer0, buffer1, index_);
}

// kernel projectSpeeds: v=buffer i=buffer
kernel void projectSpeeds(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    tracesmokeburst_k_projectSpeeds(buffer0, buffer1, index_);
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

// kernel rest: k=buffer
kernel void rest(device uint *buffer0 [[buffer(0)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    burst_air(buffer0);
}

// kernel sweep: v=buffer level=whole color=whole zero=whole
kernel void sweep(device uint *buffer0 [[buffer(0)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    brick_sweep(buffer0, words_[0], words_[1], words_[2], index_);
}

// kernel coarsen: v=buffer level=whole
kernel void coarsen(device uint *buffer0 [[buffer(0)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    brick_coarsen(buffer0, words_[0], index_);
}

// kernel restrict: v=buffer level=whole
kernel void restrict(device uint *buffer0 [[buffer(0)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    brick_restrict(buffer0, words_[0], index_);
}

// kernel firstPower: 
kernel void firstPower(constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    brick_firstPower(held_);
}

// kernel alpha: 
kernel void alpha(constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    brick_alpha(held_);
}

// kernel beta: 
kernel void beta(constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    brick_beta(held_);
}
