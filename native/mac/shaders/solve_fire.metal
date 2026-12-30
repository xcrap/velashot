// Made by solve.py from solve_core.metal, solve_fire_core.metal and the
// packages below. Do not edit: change those and run it again.
// from 4cf705ab836d0cac08d1f358356a5e6d0f176a60: fluid gpuflare light num pyro pyroair pyrofire pyroflame pyroflare pyronoise pyrotile solve vec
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

constant uint light_areaAt = 19u;
constant uint light_axisAt = 13u;
constant uint light_centerAt = 4u;
constant uint light_innerAt = 20u;
constant uint light_kindAt = 0u;
constant uint light_outerAt = 21u;
constant uint light_powerAt = 16u;
constant uint light_scatterAt = 28u;
constant uint light_size = 48u;
constant uint light_softAt = 24u;
constant uint pyro_BASE = 0u;
constant uint pyro_BREAKUP = 14u;
constant uint pyro_BURST = 13u;
constant uint pyro_DURATION = 12u;
constant uint pyro_EXPANSION = 32u;
constant uint pyro_HEIGHT = 10u;
constant uint pyro_RADIANCE = 6u;
constant uint pyro_RADIUS = 9u;
constant uint pyro_SEED = 19u;
constant uint pyro_SETTLING = 31u;
constant uint pyro_SOOT = 17u;
constant uint pyro_TRAIL_EXTINCTION = 37u;
constant uint pyro_TRAIL_LAST = 35u;
constant uint pyro_TRAIL_RADIUS = 36u;
constant uint pyro_TRAIL_SLOPE = 38u;
constant uint pyro_TRAIL_START = 34u;
constant uint pyro_TURBULENCE = 18u;
constant uint pyro_VELOCITY = 3u;
constant uint pyro_advectReflect = 512u;
constant uint pyro_billowing = 8u;
constant uint pyro_combustion = 2048u;
constant uint pyro_flowMap = 4u;
constant uint pyro_openBounds = 1u;
constant uint pyro_scaleInvariant = 16u;
constant uint pyro_steamOnly = 32u;
constant uint pyro_wavelets = 1024u;
constant uint pyroair_CENTER = 9u;
constant float pyroair_DAMP = 0.8f;
constant uint pyroair_EARLY = 0u;
constant uint pyroair_FLOWS = 8u;
constant uint pyroair_FLOW_GAIN = 40u;
constant uint pyroair_GASES = 16u;
constant uint pyroair_GAS_GAIN = 24u;
constant uint pyroair_HALF = 12u;
constant uint pyroair_HALFWAY = 4u;
constant uint pyroair_LONG = 144u;
constant uint pyroair_LONG_A = 56u;
constant uint pyroair_LONG_B = 62u;
constant uint pyroair_MOVER = 22u;
constant uint pyroair_SPEED = 15u;
constant uint pyroair_SPIN = 18u;
constant uint pyroair_WHEN = 21u;
constant uint pyrofire_ART = 464u;
constant uint pyrofire_ASH = 12u;
constant uint pyrofire_BUOYANCY = 16u;
constant uint pyrofire_CELLS = 3u;
constant uint pyrofire_CHEMI = 7u;
constant uint pyrofire_COOLING = 11u;
constant uint pyrofire_CORE = 10u;
constant uint pyrofire_DENSITY_CEIL = 1u;
constant uint pyrofire_DENSITY_GAMMA = 2u;
constant uint pyrofire_DENSITY_TOE = 0u;
constant uint pyrofire_DETAIL_AMP = 18u;
constant uint pyrofire_DETAIL_STYLE = 17u;
constant uint pyrofire_DRAGGED = 76u;
constant uint pyrofire_DT = 4u;
constant uint pyrofire_EMIT_TOE = 3u;
constant uint pyrofire_EXTRA = 73u;
constant uint pyrofire_FLAGS = 72u;
constant uint pyrofire_FLIGHT = 18u;
constant uint pyrofire_FUEL = 11u;
constant uint pyrofire_GAS = 4u;
constant uint pyrofire_GUESS = 0u;
constant uint pyrofire_HZ = 13u;
constant uint pyrofire_JETS = 15u;
constant uint pyrofire_LIFESPAN = 14u;
constant uint pyrofire_LIGHT_SCALE = 9u;
constant uint pyrofire_LOW = 5u;
constant uint pyrofire_MAP = 8u;
constant uint pyrofire_MAP2 = 11u;
constant uint pyrofire_MIXED = 4u;
constant uint pyrofire_MOTION = 12u;
constant uint pyrofire_MOVERS = 74u;
constant uint pyrofire_MOVERS_AT = 75u;
constant uint pyrofire_NX = 0u;
constant uint pyrofire_NY = 1u;
constant uint pyrofire_NZ = 2u;
constant uint pyrofire_PITCH = 8u;
constant uint pyrofire_PLUME = 32u;
constant uint pyrofire_RAD_COOLING = 12u;
constant uint pyrofire_RHS = 16u;
constant uint pyrofire_SCRATCH = 21u;
constant uint pyrofire_SHADOW = 8u;
constant uint pyrofire_SKIN = 14u;
constant float pyrofire_SOLID = 0.99f;
constant uint pyrofire_SOOT_MASK = 6u;
constant uint pyrofire_SPIN = 8u;
constant uint pyrofire_STATES = 19u;
constant uint pyrofire_SURFACE = 18u;
constant uint pyrofire_SWEEP = 12u;
constant uint pyrofire_VORTICITY = 15u;
constant uint pyrofire_WIND = 0u;
constant uint pyrofire_YIELD = 13u;
constant uint pyroflame_CELL = 0u;
constant uint pyroflame_HEAD = 16u;
constant uint pyroflame_HEAT = 8u;
constant uint pyroflame_HEAT0 = 9u;
constant uint pyroflame_LIGHT = 20u;
constant uint pyroflame_PATTERN = 16u;
constant uint pyroflame_RAW = 0u;
constant uint pyroflame_REST = 10u;
constant uint pyroflame_REST2 = 13u;
constant uint pyroflame_ROW = 8u;
constant uint pyroflame_STENCIL = 12u;
constant uint pyroflame_STEP_X = 1u;
constant uint pyroflame_STEP_Y = 2u;
constant uint pyroflame_STEP_Z = 3u;
constant uint pyroflame_WARPED = 4u;
constant uint pyroflame_WORK = 24u;
constant uint pyroflare_AFTER = 9u;
constant uint pyroflare_BASE_Y = 84u;
constant uint pyroflare_BEFORE = 8u;
constant uint pyroflare_BLEND = 21u;
constant uint pyroflare_CREASED = 1048576u;
constant uint pyroflare_DETAIL = 13u;
constant uint pyroflare_ENERGY = 18u;
constant uint pyroflare_FLAGS = 3u;
constant uint pyroflare_FOLD = 16u;
constant uint pyroflare_FOLD2 = 19u;
constant uint pyroflare_GAS = 4u;
constant uint pyroflare_GAS_Y = 1u;
constant uint pyroflare_HEAD = 352u;
constant uint pyroflare_HEIGHT = 85u;
constant uint pyroflare_LOG_PEAK = 86u;
constant uint pyroflare_LOW = 4u;
constant uint pyroflare_LUT = 96u;
constant uint pyroflare_MAP = 10u;
constant uint pyroflare_MAP2 = 13u;
constant float pyroflare_MEAN = 0.5949f;
constant uint pyroflare_NX = 0u;
constant uint pyroflare_NY = 1u;
constant uint pyroflare_NZ = 2u;
constant uint pyroflare_PEAK = 19u;
constant uint pyroflare_PITCH = 7u;
constant uint pyroflare_POWER = 15u;
constant uint pyroflare_RADIUS = 10u;
constant uint pyroflare_ROUGH = 12u;
constant uint pyroflare_SEED = 14u;
constant uint pyroflare_SOOT = 11u;
constant uint pyroflare_STYLE = 64u;
constant uint pyroflare_WIND = 0u;
constant uint pyronoise_LOW32 = 0xFFFFFFFFu;
constant uint pyrotile_LOW32 = 0xFFFFFFFFu;
constant uint pyrotile_WAVES = 524288u;

// What the light of fire and smoke needs beside the loops of the packages.
// solve.py puts it in front of the translated kernels.

// The moment of pyroflame.instant. packages/gpuflare writes it behind the streams in the
// head of a fire, because the GPU cannot stop a film with a message, and because the tick
// of an age has to be found in doubles.
constant uint moment_at = 500;

struct pyroflame_Instant {
    uint before;
    uint now;
    float time;
    float blend;
    uint step;
};

static pyroflame_Instant pyroflame_instant(const device uint *f, float age) {
    pyroflame_Instant m;
    m.before = f[moment_at];
    m.now = f[moment_at + 1];
    m.time = real_of(f[moment_at + 2]);
    m.blend = real_of(f[moment_at + 3]);
    m.step = f[moment_at + 4];
    return m;
}

struct pyrofire_Push {
    float feed;
    float vx;
    float vy;
    float vz;
    float growth;
};

template <typename F_>
static void pyrofire_k_predict(F_ f, uint tick, uint index_) {
    uint nx = f[pyrofire_NX];
    uint ny = f[pyrofire_NY];
    uint nz = f[pyrofire_NZ];
    uint n = f[pyrofire_CELLS];
    uint plane = nx * ny;
    float dt = real_of(f[pyrofire_DT]);
    float px = real_of(f[pyrofire_PITCH]);
    float py = real_of(f[pyrofire_PITCH + 1u]);
    float pz = real_of(f[pyrofire_PITCH + 2u]);
    float sx = dt / px;
    float sy = dt / py;
    float sz = dt / pz;
    float mx = float(nx) - 1.0f;
    float my = float(ny) - 1.0f;
    float mz = float(nz) - 1.0f;
    uint a = f[pyrofire_STATES + (tick - 1u & 1u)];
    uint b = f[pyrofire_STATES + (tick & 1u)];
    uint wind = a + n * pyrofire_WIND;
    uint gas = a + n * pyrofire_GAS;
    uint map = a + n * pyrofire_MAP;
    uint map2 = a + n * pyrofire_MAP2;
    uint toMap = b + n * pyrofire_MAP;
    uint toMap2 = b + n * pyrofire_MAP2;
    uint guess = f[pyrofire_SCRATCH] + n * pyrofire_GUESS;
    uint mixed = f[pyrofire_SCRATCH] + n * pyrofire_MIXED;
    uint spin = f[pyrofire_SCRATCH] + n * pyrofire_SPIN;
    uint motion = f[pyrofire_SCRATCH] + n * pyrofire_MOTION;
    bool sealed = (f[pyrofire_FLAGS] & pyro_openBounds) > 0u && (f[pyrofire_FLAGS] & (pyro_advectReflect | pyro_combustion)) > 0u;
    float keepA = 1.0f;
    if (tick % 24u == 0u) {
        keepA = 0.0f;
    }
    float keepB = 1.0f;
    if (tick % 24u == 12u) {
        keepB = 0.0f;
    }
    uint at_ = index_;
    uint x = at_ % (nx);
    at_ = at_ / (nx);
    uint y = at_ % (ny);
    at_ = at_ / (ny);
    uint z = at_;
    uint i = (z * ny + y) * nx + x;
    uint i4 = i * 4u;
    float qx = float(x);
    float qy = float(y);
    float qz = float(z);
    float cx = qx - 0.5f * sx * real_of(f[wind + i4]);
    float cy = qy - 0.5f * sy * real_of(f[wind + i4 + 1u]);
    float cz = qz - 0.5f * sz * real_of(f[wind + i4 + 2u]);
    if (cx < 0.0f) {
        cx = 0.0f;
    }
    if (cx > mx) {
        cx = mx;
    }
    if (cy < 0.0f) {
        cy = 0.0f;
    }
    if (cy > my) {
        cy = my;
    }
    if (cz < 0.0f) {
        cz = 0.0f;
    }
    if (cz > mz) {
        cz = mz;
    }
    uint ix = uint(cx);
    uint iy = uint(cy);
    uint iz = uint(cz);
    float gx = cx - float(ix);
    float gy = cy - float(iy);
    float gz = cz - float(iz);
    uint dx = 0u;
    if (ix + 1u < nx) {
        dx = 4u;
    }
    uint dy = 0u;
    if (iy + 1u < ny) {
        dy = nx * 4u;
    }
    uint dz = 0u;
    if (iz + 1u < nz) {
        dz = plane * 4u;
    }
    uint at = wind + ((iz * ny + iy) * nx + ix) * 4u;
    float w0 = (1.0f - gx) * (1.0f - gy);
    float w1 = gx * (1.0f - gy);
    float w2 = (1.0f - gx) * gy;
    float w3 = gx * gy;
    float hz = 1.0f - gz;
    float ox = hz * (w0 * real_of(f[at]) + w1 * real_of(f[at + dx]) + w2 * real_of(f[at + dy]) + w3 * real_of(f[at + dy + dx])) + gz * (w0 * real_of(f[at + dz]) + w1 * real_of(f[at + dz + dx]) + w2 * real_of(f[at + dz + dy]) + w3 * real_of(f[at + dz + dy + dx]));
    at = at + 1u;
    float oy = hz * (w0 * real_of(f[at]) + w1 * real_of(f[at + dx]) + w2 * real_of(f[at + dy]) + w3 * real_of(f[at + dy + dx])) + gz * (w0 * real_of(f[at + dz]) + w1 * real_of(f[at + dz + dx]) + w2 * real_of(f[at + dz + dy]) + w3 * real_of(f[at + dz + dy + dx]));
    at = at + 1u;
    float oz = hz * (w0 * real_of(f[at]) + w1 * real_of(f[at + dx]) + w2 * real_of(f[at + dy]) + w3 * real_of(f[at + dy + dx])) + gz * (w0 * real_of(f[at + dz]) + w1 * real_of(f[at + dz + dx]) + w2 * real_of(f[at + dz + dy]) + w3 * real_of(f[at + dz + dy + dx]));
    float fx = qx - sx * ox;
    float fy = qy - sy * oy;
    float fz = qz - sz * oz;
    f[motion + i4] = word_of(fx);
    f[motion + i4 + 1u] = word_of(fy);
    f[motion + i4 + 2u] = word_of(fz);
    f[motion + i4 + 3u] = 0u;
    float tx = (fx - qx) * px;
    float ty = (fy - qy) * py;
    float tz = (fz - qz) * pz;
    if (fx < 0.0f) {
        fx = 0.0f;
    }
    if (fx > mx) {
        fx = mx;
    }
    if (fy < 0.0f) {
        fy = 0.0f;
    }
    if (fy > my) {
        fy = my;
    }
    if (fz < 0.0f) {
        fz = 0.0f;
    }
    if (fz > mz) {
        fz = mz;
    }
    ix = uint(fx);
    iy = uint(fy);
    iz = uint(fz);
    gx = fx - float(ix);
    gy = fy - float(iy);
    gz = fz - float(iz);
    dx = 0u;
    if (ix + 1u < nx) {
        dx = 1u;
    }
    dy = 0u;
    if (iy + 1u < ny) {
        dy = nx;
    }
    dz = 0u;
    if (iz + 1u < nz) {
        dz = plane;
    }
    uint j = (iz * ny + iy) * nx + ix;
    hz = 1.0f - gz;
    w0 = (1.0f - gx) * (1.0f - gy) * hz;
    w1 = gx * (1.0f - gy) * hz;
    w2 = (1.0f - gx) * gy * hz;
    w3 = gx * gy * hz;
    float w4 = (1.0f - gx) * (1.0f - gy) * gz;
    float w5 = gx * (1.0f - gy) * gz;
    float w6 = (1.0f - gx) * gy * gz;
    float w7 = gx * gy * gz;
    uint j1 = j + dx;
    uint j2 = j + dy;
    uint j3 = j2 + dx;
    uint j4 = j + dz;
    uint j5 = j4 + dx;
    uint j6 = j4 + dy;
    uint j7 = j6 + dx;
    for (uint k = 0u; k < 4u; k++) {
        uint o = wind + k;
        f[guess + i4 + k] = word_of(w0 * real_of(f[o + j * 4u]) + w1 * real_of(f[o + j1 * 4u]) + w2 * real_of(f[o + j2 * 4u]) + w3 * real_of(f[o + j3 * 4u]) + w4 * real_of(f[o + j4 * 4u]) + w5 * real_of(f[o + j5 * 4u]) + w6 * real_of(f[o + j6 * 4u]) + w7 * real_of(f[o + j7 * 4u]));
        o = gas + k;
        f[mixed + i4 + k] = word_of(w0 * real_of(f[o + j * 4u]) + w1 * real_of(f[o + j1 * 4u]) + w2 * real_of(f[o + j2 * 4u]) + w3 * real_of(f[o + j3 * 4u]) + w4 * real_of(f[o + j4 * 4u]) + w5 * real_of(f[o + j5 * 4u]) + w6 * real_of(f[o + j6 * 4u]) + w7 * real_of(f[o + j7 * 4u]));
    }
    if (sealed) {
        cx = real_of(f[motion + i4]);
        cy = real_of(f[motion + i4 + 1u]);
        cz = real_of(f[motion + i4 + 2u]);
        if (cx < -0.5f || cy < -0.5f || cz < -0.5f || cx > mx + 0.5f || cy > my + 0.5f || cz > mz + 0.5f) {
            for (uint k = 0u; k < 4u; k++) {
                f[guess + i4 + k] = 0u;
                f[mixed + i4 + k] = 0u;
            }
        }
    }
    for (uint k = 0u; k < 3u; k++) {
        float t = tx;
        if (k == 1u) {
            t = ty;
        }
        if (k == 2u) {
            t = tz;
        }
        uint o = map + k;
        f[toMap + i * 3u + k] = word_of(keepA * (t + w0 * real_of(f[o + j * 3u]) + w1 * real_of(f[o + j1 * 3u]) + w2 * real_of(f[o + j2 * 3u]) + w3 * real_of(f[o + j3 * 3u]) + w4 * real_of(f[o + j4 * 3u]) + w5 * real_of(f[o + j5 * 3u]) + w6 * real_of(f[o + j6 * 3u]) + w7 * real_of(f[o + j7 * 3u])));
        o = map2 + k;
        f[toMap2 + i * 3u + k] = word_of(keepB * (t + w0 * real_of(f[o + j * 3u]) + w1 * real_of(f[o + j1 * 3u]) + w2 * real_of(f[o + j2 * 3u]) + w3 * real_of(f[o + j3 * 3u]) + w4 * real_of(f[o + j4 * 3u]) + w5 * real_of(f[o + j5 * 3u]) + w6 * real_of(f[o + j6 * 3u]) + w7 * real_of(f[o + j7 * 3u])));
    }
    uint l = wind + i4;
    uint r = l;
    if (x > 0u) {
        l = l - 4u;
    }
    if (x + 1u < nx) {
        r = r + 4u;
    }
    uint d = wind + i4;
    uint u = d;
    if (y > 0u) {
        d = d - nx * 4u;
    }
    if (y + 1u < ny) {
        u = u + nx * 4u;
    }
    uint h = wind + i4;
    uint g = h;
    if (z > 0u) {
        h = h - plane * 4u;
    }
    if (z + 1u < nz) {
        g = g + plane * 4u;
    }
    float ax = 0.5f * (real_of(f[u + 2u]) - real_of(f[d + 2u]) - (real_of(f[g + 1u]) - real_of(f[h + 1u])));
    float ay = 0.5f * (real_of(f[g]) - real_of(f[h]) - (real_of(f[r + 2u]) - real_of(f[l + 2u])));
    float az = 0.5f * (real_of(f[r + 1u]) - real_of(f[l + 1u]) - (real_of(f[u]) - real_of(f[d])));
    f[spin + i4] = word_of(ax);
    f[spin + i4 + 1u] = word_of(ay);
    f[spin + i4 + 2u] = word_of(az);
    f[spin + i4 + 3u] = word_of(sqrt(ax * ax + ay * ay + az * az));
}

template <typename F_>
static float3 pyrofire_vector3(F_ f, uint word) {
    return vec_load(f, pyrofire_PLUME + word);
}

template <typename F_>
static float pyrofire_get(F_ f, uint word) {
    return real_of(f[pyrofire_PLUME + word]);
}

static float pyronoise_smooth(float a, float b, float x) {
    if (a == b) {
        if (x >= b) {
            return 1.0f;
        }
        return 0.0f;
    }
    float t = (x - a) / (b - a);
    if (t <= 0.0f) {
        return 0.0f;
    }
    if (t >= 1.0f) {
        return 1.0f;
    }
    return t * t * (3.0f - 2.0f * t);
}

template <typename F_>
static float pyrofire_art(F_ f, uint word) {
    return real_of(f[pyrofire_ART + word]);
}

template <typename F_>
static bool pyrofire_cold(F_ f) {
    if ((f[pyrofire_FLAGS] & pyro_steamOnly) > 0u) {
        return false;
    }
    float3 light = pyrofire_vector3(f, pyro_RADIANCE);
    return num_max(light.x, num_max(light.y, light.z)) == 0.0f;
}

static uint pyronoise_hash32(uint n) {
    uint a = n & pyronoise_LOW32;
    a = (a ^ (a >> 16u)) * 0x7feb352du & pyronoise_LOW32;
    a = (a ^ (a >> 15u)) * 0x846ca68bu & pyronoise_LOW32;
    return a ^ (a >> 16u);
}

static float pyronoise_unit(uint n) {
    return float(pyronoise_hash32(n) >> 8u) * 5.960464477539063e-08f;
}

static float pyronoise_lattice(float x, float y, float z, uint row, uint layer) {
    int ix = int(x);
    if (float(ix) > x) {
        ix = ix - 1;
    }
    int iy = int(y);
    if (float(iy) > y) {
        iy = iy - 1;
    }
    int iz = int(z);
    if (float(iz) > z) {
        iz = iz - 1;
    }
    float fx = x - float(ix);
    float fy = y - float(iy);
    float fz = z - float(iz);
    fx = fx * fx * (3.0f - 2.0f * fx);
    fy = fy * fy * (3.0f - 2.0f * fy);
    fz = fz * fz * (3.0f - 2.0f * fz);
    uint k = uint(ix) + row * uint(iy) + layer * uint(iz);
    float a = float(pyronoise_hash32(k) >> 8u);
    a = a + (float(pyronoise_hash32(k + 1u) >> 8u) - a) * fx;
    float b = float(pyronoise_hash32(k + row) >> 8u);
    b = b + (float(pyronoise_hash32(k + row + 1u) >> 8u) - b) * fx;
    a = a + (b - a) * fy;
    k = k + layer;
    float c = float(pyronoise_hash32(k) >> 8u);
    c = c + (float(pyronoise_hash32(k + 1u) >> 8u) - c) * fx;
    float d = float(pyronoise_hash32(k + row) >> 8u);
    d = d + (float(pyronoise_hash32(k + row + 1u) >> 8u) - d) * fx;
    c = c + (d - c) * fy;
    return (a + (c - a) * fz) * 5.960464477539063e-08f;
}

far_call static float pyronoise_noise(float x, float y, float z) {
    return pyronoise_lattice(x, y, z, 631u, 136117u);
}

static float vec_length(float3 a) {
    return sqrt(vec_dot(a, a));
}

template <typename F_, typename S_>
static pyrofire_Push pyrofire_streams(F_ f, S_ s, float3 p, float3 wind) {
    if ((s[0u] == 0u) || vec_dot(p, p) > real_of(s[1u])) {
        return pyrofire_Push{0.0f, wind.x, wind.y, wind.z, 0.0f};
    }
    float o = float(f[pyrofire_PLUME + pyro_SEED] % 83u);
    float burst = pyrofire_get(f, pyro_BURST);
    float gx = 3.91f * p.x + o;
    float gy = 3.91f * p.y + o;
    float gz = 3.91f * p.z + o;
    float coarse = pyronoise_noise(gx, gy, gz) - 0.5f;
    float fine = pyronoise_noise(gz * 2.718f + coarse * 2.51f, gx * 2.718f + coarse * 2.51f, gy * 2.718f + coarse * 2.51f) - 0.5f;
    float span = 1.0f + coarse * 0.827f + 0.497f * fine;
    float load = 0.0f;
    float flow = 0.0f;
    float growth = 0.0f;
    float3 impulse = float3(0.0f, 0.0f, 0.0f);
    for (uint i = 0u, i_end = s[0u]; i < i_end; i++) {
        uint at = 2u + i * pyrofire_SWEEP;
        float3 a = vec_load(s, at);
        float3 way = vec_sub(vec_load(s, at + 3u), a);
        float u = num_clamp01(vec_dot(vec_sub(p, a), way) / num_max(1e-06f, vec_dot(way, way)));
        float3 r = vec_sub(p, vec_add(a, vec_mul(way, u)));
        float width = real_of(s[at + 9u]) * span;
        float q2 = vec_dot(r, r) / num_max(width * width, 1e-09f);
        if (q2 <= 1.831f) {
            float q = sqrt(q2);
            float3 d = vec_load(s, at + 6u);
            float3 scaled = vec_mul(r, 1.0f / num_max(width, 0.0001f));
            float forward = vec_dot(scaled, d);
            float3 side = vec_sub(scaled, vec_mul(d, forward));
            float off = vec_length(side);
            float field = (1.0f - pyronoise_smooth(0.481f, 1.191f, q)) * real_of(s[at + 10u]);
            float skin = num_exp(-32.0f * (q - 0.699f) * (q - 0.699f));
            load = num_max(load, field * (0.31f + 1.48f * skin));
            float core = 1.0f - pyronoise_smooth(0.198f, 0.994f, off);
            float3 ring = vec_mul(vec_sub(vec_mul(side, (forward + 0.343f) * 1.42f), vec_mul(d, off - 0.417f)), 0.82f);
            float3 axis = vec_add(vec_add(vec_mul(d, 0.22f + 0.78f * core), ring), vec_mul(scaled, 0.512f));
            float carry = num_min(1.41f, real_of(s[at + 11u]) / num_max(0.1f, burst));
            impulse = vec_add(impulse, vec_mul(axis, field * carry));
            flow = flow + field;
            growth = num_max(growth, field * (0.271f + 0.73f * skin));
        }
    }
    float3 v = wind;
    if (flow > 0.0f) {
        v = vec_mix(wind, vec_mul(impulse, burst / num_max(1.0f, flow)), num_clamp01(79.0f * real_of(f[pyrofire_DT]) * flow));
    }
    float feed = num_min(2.241f, load * (1.071f + coarse * 0.71f + fine * 0.455f)) * num_min(1.319f, burst * 0.288f);
    return pyrofire_Push{feed, v.x, v.y, v.z, growth};
}

template <typename F_>
static float pyrofire_reach(F_ f, float3 ray_) {
    float seed = float(f[pyrofire_PLUME + pyro_SEED] % 87u);
    float gx = num_sin(4.37f * (ray_.y + 0.63f * seed) + 1.32f * num_sin(6.56f * ray_.z + seed));
    float gy = num_sin(4.37f * (ray_.z + 0.47f * seed) + 1.32f * num_sin(6.56f * ray_.x + seed));
    float gz = num_sin(4.37f * (ray_.x + 0.16f * seed) + 1.32f * num_sin(6.56f * ray_.y + seed));
    float e = gx * 0.39f + gy * 0.27f + gz * 0.34f;
    float q = pyronoise_noise(3.43f * ray_.x + seed + gx * 0.31f, 3.43f * ray_.y + seed + gy * 0.31f, 3.43f * ray_.z + seed + gz * 0.31f);
    float r = pyronoise_noise(8.45f * ray_.x + gx * 0.357f + seed, 8.45f * ray_.y + gy * 0.357f + seed, 8.45f * ray_.z + gz * 0.357f + seed) - 0.5f;
    float o = seed * 2.849f;
    float s = pyronoise_noise(13.17f * ray_.x + gx * 0.483f + o, 13.17f * ray_.y + gy * 0.483f + o, 13.17f * ray_.z + gz * 0.483f + o) - 0.5f;
    float broad = pyronoise_smooth(-0.42f, 0.53f, e + 0.858f * (q - 0.5f));
    return 1.0f + (0.389f + 1.064f * num_clamp01(broad + 0.398f * r + 0.173f * s) - 1.0f) * pyrofire_get(f, pyro_BREAKUP);
}

template <typename F_>
static pyrofire_Push pyrofire_blast(F_ f, float3 delta, float3 wind, float age) {
    pyrofire_Push still = pyrofire_Push{0.0f, wind.x, wind.y, wind.z, 0.0f};
    float burst = pyrofire_get(f, pyro_BURST);
    if ((burst == 0.0f) || age >= 0.121f) {
        return still;
    }
    float kick = pyrofire_get(f, pyro_BREAKUP);
    float d = vec_length(delta);
    float r = d / (pyrofire_get(f, pyro_RADIUS) + (0.53f + 0.49f * kick) * burst * age);
    if (r >= 1.73f) {
        return still;
    }
    float3 dir = vec_mul(delta, 1.0f / sqrt(num_max(1e-06f, d * d)));
    float o = float(f[pyrofire_PLUME + pyro_SEED] % 43u);
    float angle = pyronoise_noise(dir.x * 2.43f + o, dir.y * 2.43f + o, dir.z * 2.43f + o);
    float drive = 1.0f - pyronoise_smooth(0.021f, 0.12f, age);
    float front = drive * (1.0f - pyronoise_smooth(0.57f, 1.32f, r)) * (0.31f + 1.32f * angle);
    float speed = burst * front * pyronoise_smooth(0.018f, 0.47f, r);
    float3 up = float3(dir.x, dir.y + 0.224f, dir.z);
    if (kick > 0.0f) {
        float far = pyrofire_reach(f, dir);
        float relative = r / far;
        float stretch = (0.13f + 1.19f * num_clamp01(far - 0.239f)) * (1.0f - pyronoise_smooth(0.71f, 1.11f, relative));
        front = num_mix(front, drive * (0.275f + 0.928f * pyronoise_smooth(0.08f, 0.63f, relative)) * stretch, kick);
        speed = num_mix(speed, burst * drive * stretch * pyronoise_smooth(0.03f, 0.46f, relative), kick);
        up = vec_add(up, vec_mul(vec_cross(dir, float3(-0.39f, 0.627f, 0.481f)), kick * (0.357f - 0.756f * angle)));
    }
    float3 v = vec_add(wind, vec_mul(up, num_max(0.0f, speed - vec_dot(wind, dir)) * 0.723f));
    return pyrofire_Push{front * num_min(1.73f, burst * 0.288f), v.x, v.y, v.z, 0.0f};
}

template <typename F_>
static float3 pyrofire_windAt(F_ f, uint wind, float3 p) {
    uint nx = f[pyrofire_NX];
    uint ny = f[pyrofire_NY];
    float x = num_clamp(p.x, 0.0f, float(nx) - 1.0f);
    float y = num_clamp(p.y, 0.0f, float(ny) - 1.0f);
    float z = num_clamp(p.z, 0.0f, float(f[pyrofire_NZ]) - 1.0f);
    uint ix = uint(x);
    uint iy = uint(y);
    uint iz = uint(z);
    float gx = x - float(ix);
    float gy = y - float(iy);
    float gz = z - float(iz);
    float3 out = float3(0.0f, 0.0f, 0.0f);
    for (uint k = 0u; k < 8u; k++) {
        uint jx = ix + k % 2u;
        uint jy = iy + k / 2u % 2u;
        uint jz = iz + k / 4u;
        if ((jx < nx && jy < ny) && jz < f[pyrofire_NZ]) {
            float w = gx;
            if (k % 2u == 0u) {
                w = 1.0f - gx;
            }
            if (k / 2u % 2u == 0u) {
                w = w * (1.0f - gy);
            } else {
                w = w * gy;
            }
            if (k / 4u == 0u) {
                w = w * (1.0f - gz);
            } else {
                w = w * gz;
            }
            out = vec_add(out, vec_mul(vec_load(f, wind + ((jz * ny + jy) * nx + jx) * 4u), w));
        }
    }
    return out;
}

template <typename F_>
static void pyrofire_fly(F_ f, uint i, uint from, uint to) {
    uint n = f[pyrofire_CELLS];
    uint at = from + n * pyrofire_FLIGHT + i * 4u;
    float3 moved = vec_load(f, at);
    float time = real_of(f[at + 3u]);
    if (time < 1.68f) {
        uint nx = f[pyrofire_NX];
        uint ny = f[pyrofire_NY];
        float dt = real_of(f[pyrofire_DT]);
        float3 pitch = vec_load(f, pyrofire_PITCH);
        float3 pos = float3(float(i % nx), float(i / nx % ny), float(i / (nx * ny)));
        float3 step = float3(dt / pitch.x, dt / pitch.y, dt / pitch.z);
        float3 where = float3(pos.x + moved.x / pitch.x, pos.y + moved.y / pitch.y, pos.z + moved.z / pitch.z);
        uint wind = from + n * pyrofire_WIND;
        float3 mid = vec_add(where, vec_mul(vec_scale(step, pyrofire_windAt(f, wind, where)), 0.5f));
        float3 drift = vec_mul(pyrofire_windAt(f, wind, mid), 0.712f);
        drift = float3(drift.x, drift.y + 0.306f - 0.641f * time, drift.z);
        float3 next = vec_add(where, vec_scale(step, drift));
        float wx = float(nx);
        float wy = float(ny);
        float wz = float(f[pyrofire_NZ]);
        next = float3(num_clamp(next.x, 0.011f * wx - 0.5f, 0.989f * wx - 0.5f), num_clamp(next.y, 0.011f * wy - 0.5f, 0.989f * wy - 0.5f), num_clamp(next.z, 0.011f * wz - 0.5f, 0.989f * wz - 0.5f));
        moved = vec_scale(vec_sub(next, pos), pitch);
        time = time + dt;
    }
    at = to + n * pyrofire_FLIGHT + i * 4u;
    vec_store(f, at, moved);
    f[at + 3u] = word_of(time);
}

template <typename F_>
static float pyrofire_kindle(F_ f, uint tick, uint i, float3 p, float heat, float oxygen, float dry, float age) {
    uint at = f[pyrofire_SURFACE] + i * 4u;
    float timber = real_of(f[at + 1u]);
    float leaf = real_of(f[at + 2u]);
    float extent = timber + leaf;
    if (extent <= 0.0f) {
        return 0.0f;
    }
    uint n = f[pyrofire_CELLS];
    uint from = f[pyrofire_STATES + (tick - 1u & 1u)];
    uint to = f[pyrofire_STATES + (tick & 1u)];
    uint skin = from + n * pyrofire_SKIN + i * 4u;
    float dt = real_of(f[pyrofire_DT]);
    float seed = float(f[pyrofire_PLUME + pyro_SEED] % 79u);
    float green = num_min(1.0f, leaf / extent);
    float pre = num_clamp01(real_of(f[skin]) * num_exp(0.0f - dt * 0.531f) + dt * (4.8f + 7.8f * green) * num_max(0.0f, heat - 0.306f));
    float spent = real_of(f[skin + 1u]);
    float burn = real_of(f[skin + 3u]);
    float supply = 0.0f;
    if (burn > 0.0f || age >= real_of(f[at + 3u]) || pre > 0.417f + 0.386f * dry) {
        float o = 0.13f * seed;
        float patch = pyronoise_noise(4.73f * p.x + o, 4.73f * p.y + o, 4.73f * p.z + o);
        float tau = (3.03f + (0.861f - 3.03f) * green) * (0.466f + 0.77f * patch + 0.426f * dry);
        burn = burn + dt;
        spent = num_clamp01(spent + dt * (0.42f + 0.58f * oxygen) / tau);
        float front = pyronoise_smooth(0.0f, 0.096f, burn) * (1.0f - pyronoise_smooth(0.428f, 1.0f, spent));
        float load = pyronoise_smooth(0.008f, 0.667f, extent);
        float pulse = pyronoise_noise(7.2f * p.x, 7.2f * p.y + age * 3.67f, 7.2f * p.z + p.z);
        supply = front * (0.138f + 0.862f * load) * (0.382f + 1.127f * pulse) * (0.73f + 0.48f * dry) * (0.337f + 0.663f * oxygen);
    }
    skin = to + n * pyrofire_SKIN + i * 4u;
    f[skin] = word_of(pre);
    f[skin + 1u] = word_of(spent);
    f[skin + 2u] = word_of(supply);
    f[skin + 3u] = word_of(burn);
    if ((f[pyrofire_ASH] > 0u && leaf > 0.0f) && spent > 0.562f) {
        pyrofire_fly(f, i, from, to);
    }
    return supply;
}

template <typename F_>
static float3 pyrofire_disturb(F_ f, float3 p, float age, float hot, float smoke, float3 shade) {
    uint seed = f[pyrofire_PLUME + pyro_SEED];
    float o = 0.437f * float(seed % 97u);
    float wx = p.x * 9.28f + 0.63f * age + o;
    float wy = p.y * 9.28f - 1.94f * age + o;
    float wz = p.z * 9.28f + 0.415f * age + o;
    float ex = num_cos(wy + 0.65f * num_sin(wz)) - num_sin(wz - 0.544f * num_cos(wy));
    float ey = num_cos(wz + 0.65f * num_sin(wx)) - num_sin(wx - 0.544f * num_cos(wz));
    float ez = num_cos(wx + 0.65f * num_sin(wy)) - num_sin(wy - 0.544f * num_cos(wx));
    float fx = num_sin(2.57f * wz + ex) - num_cos(2.87f * wy);
    float fy = num_sin(2.57f * wx + ey) - num_cos(2.87f * wz);
    float fz = num_sin(2.57f * wy + ez) - num_cos(2.87f * wx);
    float rim = (0.69f - hot) * num_clamp01(4.0f * hot);
    float dose = num_clamp01(1.41f * hot + 0.21f * smoke);
    float rough = pyrofire_get(f, pyro_TURBULENCE);
    float3 roll = float3(rough * (3.15f * ex + 2.27f * fx) * dose, rough * (12.31f * rim + (3.15f * ey + 2.27f * fy) * dose), rough * (3.15f * ez + 2.27f * fz) * dose);
    float kick = pyrofire_get(f, pyro_BREAKUP);
    if (kick > 0.0f) {
        float k = 1.0f / num_max(0.01f, pyrofire_get(f, pyro_RADIUS));
        float q = 0.312f * float(seed % 47u);
        float qx = p.x * k + q;
        float qy = p.y * k + q;
        float qz = p.z * k + q;
        float3 swirl = float3(num_sin(qz * 4.71f + 1.18f * num_cos(qy * 2.92f)), num_sin(qx * 4.71f + 1.18f * num_cos(qz * 2.92f)), num_sin(qy * 4.71f + 1.18f * num_cos(qx * 2.92f)));
        float3 d = vec_sub(p, pyrofire_vector3(f, pyro_BASE));
        float3 twist = vec_cross(swirl, vec_mul(d, 1.0f / sqrt(0.1f + vec_dot(d, d))));
        roll = vec_add(roll, vec_mul(twist, kick * (36.87f * hot + 7.52f * num_min(smoke, 1.0f))));
    }
    if (f[pyrofire_JETS] > 0u) {
        float steep = vec_length(shade);
        float3 shear = vec_cross(vec_mul(shade, 1.0f / sqrt(num_max(1e-06f, steep * steep))), float3(ex, ey, ez));
        roll = vec_add(roll, vec_mul(vec_add(vec_mul(shear, 10.72f), vec_mul(float3(fx, fy, fz), 6.71f)), rough * num_clamp01(6.4f * steep)));
    }
    return vec_mul(roll, real_of(f[pyrofire_DT]));
}

template <typename F_, typename TAPS_>
static void pyrofire_k_react(F_ f, TAPS_ taps, uint tick, uint tapsAt, uint index_) {
    uint nx = f[pyrofire_NX];
    uint ny = f[pyrofire_NY];
    uint nz = f[pyrofire_NZ];
    uint n = f[pyrofire_CELLS];
    uint plane = nx * ny;
    float dt = real_of(f[pyrofire_DT]);
    float px = real_of(f[pyrofire_PITCH]);
    float py = real_of(f[pyrofire_PITCH + 1u]);
    float pz = real_of(f[pyrofire_PITCH + 2u]);
    float sx = dt / px;
    float sy = dt / py;
    float sz = dt / pz;
    float mx = float(nx) - 1.0f;
    float my = float(ny) - 1.0f;
    float mz = float(nz) - 1.0f;
    uint a = f[pyrofire_STATES + (tick - 1u & 1u)];
    uint b = f[pyrofire_STATES + (tick & 1u)];
    uint wind = a + n * pyrofire_WIND;
    uint gas = a + n * pyrofire_GAS;
    uint toGas = b + n * pyrofire_GAS;
    uint guess = f[pyrofire_SCRATCH] + n * pyrofire_GUESS;
    uint mixed = f[pyrofire_SCRATCH] + n * pyrofire_MIXED;
    uint spin = f[pyrofire_SCRATCH] + n * pyrofire_SPIN;
    uint motion = f[pyrofire_SCRATCH] + n * pyrofire_MOTION;
    uint rhs = f[pyrofire_SCRATCH] + n * pyrofire_RHS;
    uint surface = f[pyrofire_SURFACE];
    uint seed = f[pyrofire_PLUME + pyro_SEED];
    float3 base = pyrofire_vector3(f, pyro_BASE);
    float3 low = vec_load(f, pyrofire_LOW);
    float3 push = pyrofire_vector3(f, pyro_VELOCITY);
    float radius = pyrofire_get(f, pyro_RADIUS);
    float burst = pyrofire_get(f, pyro_BURST);
    float kick = pyrofire_get(f, pyro_BREAKUP);
    float rough = pyrofire_get(f, pyro_TURBULENCE);
    float age = float(tick) * dt;
    float life = num_clamp(pyrofire_get(f, pyro_HEIGHT) / push.y, 0.072f, 5.0f);
    float on = 1.0f;
    float duration = pyrofire_get(f, pyro_DURATION);
    if (duration > 0.0f) {
        on = 1.0f - pyronoise_smooth(0.68f, 1.0f, age / duration);
    }
    float limit = num_max(4.9f, 1.12f * burst);
    float wear = 0.296f;
    float pull = 3.7f;
    float roll = 1.0f;
    uint flags = f[pyrofire_FLAGS];
    bool open = (flags & pyro_openBounds) > 0u;
    bool capped = (flags & (pyro_advectReflect | pyro_combustion)) > 0u;
    bool burning = (flags & pyro_combustion) > 0u;
    bool even = (flags & pyro_scaleInvariant) > 0u;
    uint asIs[8u] = {};
    if ((flags & (pyro_flowMap | pyro_advectReflect)) > 0u) {
        for (uint k = 0u; k < 4u; k++) {
            asIs[k] = 1u;
        }
    }
    if ((flags & pyro_flowMap) > 0u) {
        for (uint k = 4u; k < 8u; k++) {
            asIs[k] = 1u;
        }
    }
    if ((flags & pyro_advectReflect) > 0u) {
        wear = 0.08f;
        limit = num_max(7.2f, 1.25f * burst);
    }
    if (burning) {
        pull = 6.2f;
        limit = num_max(9.5f, 1.35f * burst);
    }
    if (even) {
        roll = 0.82f;
    }
    float slow = num_clamp(pyrofire_get(f, pyro_HEIGHT) / num_max(push.y * 0.58f, 0.25f), 0.22f, 6.0f);
    if (pyrofire_art(f, pyrofire_LIFESPAN) > 0.0f) {
        life = num_max(pyrofire_art(f, pyrofire_LIFESPAN), 0.001f);
        slow = life;
    }
    roll = roll * pyrofire_art(f, pyrofire_VORTICITY);
    bool smoking = pyrofire_cold(f);
    float vaporLoss = num_exp(-0.38f * dt);
    float smokeLoss = num_exp(-0.044f * dt);
    float pilotGain = 1.0f - 0.731f * kick;
    if (f[pyrofire_JETS] > 0u) {
        pilotGain = 0.46f * pilotGain;
    }
    uint out[8u] = {};
    uint at_ = index_;
    uint x = at_ % (nx);
    at_ = at_ / (nx);
    uint y = at_ % (ny);
    at_ = at_ / (ny);
    uint z = at_;
    uint i = (z * ny + y) * nx + x;
    uint i4 = i * 4u;
    f[rhs + i] = 0u;
    if (real_of(f[surface + i4]) > pyrofire_SOLID) {
        for (uint k = 0u; k < 4u; k++) {
            f[motion + i4 + k] = 0u;
            f[toGas + i4 + k] = 0u;
            if (f[pyrofire_FUEL] > 0u) {
                f[b + n * pyrofire_SKIN + i4 + k] = 0u;
            }
            if (f[pyrofire_ASH] > 0u) {
                f[b + n * pyrofire_FLIGHT + i4 + k] = 0u;
            }
        }
    } else {
        float qx = float(x);
        float qy = float(y);
        float qz = float(z);
        float cx = real_of(f[motion + i4]);
        float cy = real_of(f[motion + i4 + 1u]);
        float cz = real_of(f[motion + i4 + 2u]);
        if (cx < 0.0f) {
            cx = 0.0f;
        }
        if (cx > mx) {
            cx = mx;
        }
        if (cy < 0.0f) {
            cy = 0.0f;
        }
        if (cy > my) {
            cy = my;
        }
        if (cz < 0.0f) {
            cz = 0.0f;
        }
        if (cz > mz) {
            cz = mz;
        }
        uint ix = uint(cx);
        uint iy = uint(cy);
        uint iz = uint(cz);
        uint e0 = ((iz * ny + iy) * nx + ix) * 4u;
        uint e1 = e0;
        if (ix + 1u < nx) {
            e1 = e0 + 4u;
        }
        uint ey = 0u;
        if (iy + 1u < ny) {
            ey = nx * 4u;
        }
        uint ez = 0u;
        if (iz + 1u < nz) {
            ez = plane * 4u;
        }
        uint e2 = e0 + ey;
        uint e3 = e1 + ey;
        cx = qx + 0.5f * sx * real_of(f[guess + i4]);
        cy = qy + 0.5f * sy * real_of(f[guess + i4 + 1u]);
        cz = qz + 0.5f * sz * real_of(f[guess + i4 + 2u]);
        if (cx < 0.0f) {
            cx = 0.0f;
        }
        if (cx > mx) {
            cx = mx;
        }
        if (cy < 0.0f) {
            cy = 0.0f;
        }
        if (cy > my) {
            cy = my;
        }
        if (cz < 0.0f) {
            cz = 0.0f;
        }
        if (cz > mz) {
            cz = mz;
        }
        ix = uint(cx);
        iy = uint(cy);
        iz = uint(cz);
        float gx = cx - float(ix);
        float gy = cy - float(iy);
        float gz = cz - float(iz);
        uint dx = 0u;
        if (ix + 1u < nx) {
            dx = 4u;
        }
        uint dy = 0u;
        if (iy + 1u < ny) {
            dy = nx * 4u;
        }
        uint dz = 0u;
        if (iz + 1u < nz) {
            dz = plane * 4u;
        }
        uint at = guess + ((iz * ny + iy) * nx + ix) * 4u;
        float w0 = (1.0f - gx) * (1.0f - gy);
        float w1 = gx * (1.0f - gy);
        float w2 = (1.0f - gx) * gy;
        float w3 = gx * gy;
        float hz = 1.0f - gz;
        float ox = hz * (w0 * real_of(f[at]) + w1 * real_of(f[at + dx]) + w2 * real_of(f[at + dy]) + w3 * real_of(f[at + dy + dx])) + gz * (w0 * real_of(f[at + dz]) + w1 * real_of(f[at + dz + dx]) + w2 * real_of(f[at + dz + dy]) + w3 * real_of(f[at + dz + dy + dx]));
        at = at + 1u;
        float oy = hz * (w0 * real_of(f[at]) + w1 * real_of(f[at + dx]) + w2 * real_of(f[at + dy]) + w3 * real_of(f[at + dy + dx])) + gz * (w0 * real_of(f[at + dz]) + w1 * real_of(f[at + dz + dx]) + w2 * real_of(f[at + dz + dy]) + w3 * real_of(f[at + dz + dy + dx]));
        at = at + 1u;
        float oz = hz * (w0 * real_of(f[at]) + w1 * real_of(f[at + dx]) + w2 * real_of(f[at + dy]) + w3 * real_of(f[at + dy + dx])) + gz * (w0 * real_of(f[at + dz]) + w1 * real_of(f[at + dz + dx]) + w2 * real_of(f[at + dz + dy]) + w3 * real_of(f[at + dz + dy + dx]));
        cx = qx + sx * ox;
        cy = qy + sy * oy;
        cz = qz + sz * oz;
        if (cx < 0.0f) {
            cx = 0.0f;
        }
        if (cx > mx) {
            cx = mx;
        }
        if (cy < 0.0f) {
            cy = 0.0f;
        }
        if (cy > my) {
            cy = my;
        }
        if (cz < 0.0f) {
            cz = 0.0f;
        }
        if (cz > mz) {
            cz = mz;
        }
        ix = uint(cx);
        iy = uint(cy);
        iz = uint(cz);
        gx = cx - float(ix);
        gy = cy - float(iy);
        gz = cz - float(iz);
        dx = 0u;
        if (ix + 1u < nx) {
            dx = 4u;
        }
        dy = 0u;
        if (iy + 1u < ny) {
            dy = nx * 4u;
        }
        dz = 0u;
        if (iz + 1u < nz) {
            dz = plane * 4u;
        }
        uint j = ((iz * ny + iy) * nx + ix) * 4u;
        hz = 1.0f - gz;
        w0 = (1.0f - gx) * (1.0f - gy) * hz;
        w1 = gx * (1.0f - gy) * hz;
        w2 = (1.0f - gx) * gy * hz;
        w3 = gx * gy * hz;
        float w4 = (1.0f - gx) * (1.0f - gy) * gz;
        float w5 = gx * (1.0f - gy) * gz;
        float w6 = (1.0f - gx) * gy * gz;
        float w7 = gx * gy * gz;
        for (uint k = 0u; k < 8u; k++) {
            uint o = guess + k;
            uint v = wind + k;
            if (k > 3u) {
                o = mixed + k - 4u;
                v = gas + k - 4u;
            }
            float back = w0 * real_of(f[o + j]) + w1 * real_of(f[o + j + dx]) + w2 * real_of(f[o + j + dy]) + w3 * real_of(f[o + j + dy + dx]) + w4 * real_of(f[o + j + dz]) + w5 * real_of(f[o + j + dz + dx]) + w6 * real_of(f[o + j + dz + dy]) + w7 * real_of(f[o + j + dz + dy + dx]);
            float c = real_of(f[o + i4]) + 0.5f * (real_of(f[v + i4]) - back);
            float g = real_of(f[v + e0]);
            float h = g;
            float t = real_of(f[v + e1]);
            if (t < g) {
                g = t;
            }
            if (t > h) {
                h = t;
            }
            t = real_of(f[v + e2]);
            if (t < g) {
                g = t;
            }
            if (t > h) {
                h = t;
            }
            t = real_of(f[v + e3]);
            if (t < g) {
                g = t;
            }
            if (t > h) {
                h = t;
            }
            if (ez > 0u) {
                t = real_of(f[v + e0 + ez]);
                if (t < g) {
                    g = t;
                }
                if (t > h) {
                    h = t;
                }
                t = real_of(f[v + e1 + ez]);
                if (t < g) {
                    g = t;
                }
                if (t > h) {
                    h = t;
                }
                t = real_of(f[v + e2 + ez]);
                if (t < g) {
                    g = t;
                }
                if (t > h) {
                    h = t;
                }
                t = real_of(f[v + e3 + ez]);
                if (t < g) {
                    g = t;
                }
                if (t > h) {
                    h = t;
                }
            }
            if (c > h) {
                c = h;
            }
            if (c < g) {
                c = g;
            }
            out[k] = word_of(c);
            if (asIs[k] > 0u) {
                out[k] = f[o + i4];
            }
        }
        float vx = real_of(out[0u]);
        float vy = real_of(out[1u]);
        float vz = real_of(out[2u]);
        float heat = real_of(out[3u]);
        float vapor = real_of(out[4u]);
        float smoke = real_of(out[5u]);
        float glow = real_of(out[6u]);
        float oxygen = 1.0f - num_clamp01(real_of(out[7u]));
        float wx = low.x + (qx + 0.5f) * px;
        float wy = low.y + (qy + 0.5f) * py;
        float wz = low.z + (qz + 0.5f) * pz;
        float rx = wx - base.x;
        float ry = wy - base.y;
        float rz = wz - base.z;
        float dry = pyronoise_unit(seed + x + 631u * y + 136117u * z);
        float pilot = 0.0f;
        float near = sqrt(rx * rx + ry * ry + rz * rz);
        if (near < radius) {
            pilot = on * (1.0f - pyronoise_smooth(0.12f, 1.0f, near / radius));
        }
        float front = 0.0f;
        if (f[pyrofire_JETS] > 0u) {
            if (taps[tapsAt] > 0u) {
                pyrofire_Push w = pyrofire_streams(f, taps + tapsAt, float3(rx, ry, rz), float3(vx, vy, vz));
                front = w.feed;
                vx = w.vx;
                vy = w.vy;
                vz = w.vz;
                f[rhs + i] = word_of(w.growth);
            }
        } else if (burst > 0.0f && age < 0.121f) {
            pyrofire_Push w = pyrofire_blast(f, float3(rx, ry, rz), float3(vx, vy, vz), age);
            front = w.feed;
            vx = w.vx;
            vy = w.vy;
            vz = w.vz;
        }
        pilot = pilot * pilotGain;
        float feed = pilot;
        if (f[pyrofire_FUEL] > 0u && !smoking) {
            feed = num_max(pilot, pyrofire_kindle(f, tick, i, float3(wx, wy, wz), heat, oxygen, dry, age));
        }
        feed = feed + front;
        if (pilot > 0.0f) {
            float t = num_clamp01(pull * pilot * dt);
            float g = 0.39f + 0.61f * dry;
            vx = vx + (push.x * g - vx) * t;
            vy = vy + (push.y * g - vy) * t;
            vz = vz + (push.z * g - vz) * t;
        }
        float hot = 0.0f;
        if (smoking) {
            smoke = smoke + dt * 8.4f * pilot;
        } else if ((feed != 0.0f) || (vapor != 0.0f) || (heat != 0.0f) || (glow != 0.0f) || (smoke != 0.0f) || (oxygen != 1.0f)) {
            vapor = num_min(1.72f, vapor + dt * 12.68f * feed);
            heat = heat + dt * 7.87f * feed;
            float ignition = pyronoise_smooth(0.139f, 0.49f, heat + 0.442f * feed);
            float rate = ignition * pyronoise_smooth(0.088f, 0.846f, oxygen) * num_min(5.1f, 12.35f * vapor);
            float mass = num_min(vapor, rate * dt);
            vapor = (vapor - mass) * vaporLoss;
            float rich = num_clamp01(0.91f * vapor + 0.74f * (1.0f - oxygen));
            if (burning) {
                heat = num_min(2.2f, heat + 1.75f * mass) * num_exp(0.0f - dt * (0.62f + 0.28f * heat) * pyrofire_art(f, pyrofire_COOLING) / slow);
                float t = heat * heat;
                heat = heat / (1.0f + dt * 0.14f * t * t * pyrofire_art(f, pyrofire_RAD_COOLING) / slow);
                hot = num_max(glow * num_exp(0.0f - dt * (1.35f + 1.45f * oxygen) / slow), num_clamp01(mass / (dt * 3.1f)));
                oxygen = num_clamp01(oxygen - 0.85f * mass + dt * (1.0f - oxygen) * 0.68f);
                smoke = (smoke + mass * pyrofire_art(f, pyrofire_YIELD) * (0.88f + 2.25f * rich)) * num_exp(0.0f - dt * 0.28f * num_min(heat, 1.2f) * oxygen);
                vy = vy + dt * (14.8f * num_min(1.75f, heat) * pyrofire_art(f, pyrofire_BUOYANCY) - 0.06f * smoke);
            } else {
                heat = num_min(1.46f, heat + 1.22f * mass) * num_exp(0.0f - dt * (1.21f + 0.68f * heat) * pyrofire_art(f, pyrofire_COOLING) / life);
                hot = num_max(glow * num_exp(0.0f - dt * (2.41f + 2.45f * oxygen) / life), num_clamp01(mass / (dt * 4.16f)));
                oxygen = num_clamp01(oxygen - 0.941f * mass + dt * (1.0f - oxygen) * 0.482f);
                smoke = (smoke + mass * pyrofire_art(f, pyrofire_YIELD) * (0.184f + 0.613f * rich)) * num_exp(0.0f - dt * 0.781f * heat * oxygen);
                vy = vy + dt * (8.82f * num_min(1.139f, heat) * pyrofire_art(f, pyrofire_BUOYANCY) - 0.14f * smoke);
            }
        }
        f[toGas + i4] = word_of(vapor);
        f[toGas + i4 + 1u] = word_of(num_min(6.0f, smoke * smokeLoss));
        f[toGas + i4 + 2u] = word_of(hot);
        f[toGas + i4 + 3u] = word_of(1.0f - oxygen);
        uint l = i4;
        uint r = i4;
        if (x > 0u) {
            l = l - 4u;
        }
        if (x + 1u < nx) {
            r = r + 4u;
        }
        uint d = i4;
        uint u = i4;
        if (y > 0u) {
            d = d - nx * 4u;
        }
        if (y + 1u < ny) {
            u = u + nx * 4u;
        }
        uint q = i4;
        uint p = i4;
        if (z > 0u) {
            q = q - plane * 4u;
        }
        if (z + 1u < nz) {
            p = p + plane * 4u;
        }
        float ax = real_of(f[spin + r + 3u]) - real_of(f[spin + l + 3u]);
        float ay = real_of(f[spin + u + 3u]) - real_of(f[spin + d + 3u]);
        float az = real_of(f[spin + p + 3u]) - real_of(f[spin + q + 3u]);
        float t = ax * ax + ay * ay + az * az;
        if (t < 1e-07f) {
            t = 1e-07f;
        }
        t = dt * (17.46f + 6.18f * kick) * rough * roll / sqrt(t);
        float kx = real_of(f[spin + i4]);
        float ky = real_of(f[spin + i4 + 1u]);
        float kz = real_of(f[spin + i4 + 2u]);
        vx = vx + t * (ay * kz - az * ky);
        vy = vy + t * (az * kx - ax * kz);
        vz = vz + t * (ax * ky - ay * kx);
        if (hot + smoke > 0.009f && !even) {
            float3 shade = float3(real_of(f[guess + r + 3u]) - real_of(f[guess + l + 3u]), real_of(f[guess + u + 3u]) - real_of(f[guess + d + 3u]), real_of(f[guess + p + 3u]) - real_of(f[guess + q + 3u]));
            float3 more = pyrofire_disturb(f, float3(wx, wy, wz), age, hot, smoke, shade);
            vx = vx + more.x;
            vy = vy + more.y;
            vz = vz + more.z;
        }
        t = num_exp(0.0f - dt * (wear + 5.73f * real_of(f[surface + i4 + 1u]) + 1.06f * real_of(f[surface + i4 + 2u])));
        float g = vx * vx + vy * vy + vz * vz;
        g = sqrt(num_max(1e-08f, g * t * t));
        if (g > limit) {
            t = t * limit / g;
        }
        vx = vx * t;
        vy = vy * t;
        vz = vz * t;
        if (open) {
            if (vy < 0.0f) {
                if ((y == 0u) || (capped && (y + 1u == ny))) {
                    vy = 0.0f;
                }
            }
        } else {
            if ((x == 0u) || (x + 1u == nx)) {
                vx = 0.0f;
            }
            if ((y == 0u) || (y + 1u == ny)) {
                vy = 0.0f;
            }
            if ((z == 0u) || (z + 1u == nz)) {
                vz = 0.0f;
            }
        }
        f[motion + i4] = word_of(vx);
        f[motion + i4 + 1u] = word_of(vy);
        f[motion + i4 + 2u] = word_of(vz);
        f[motion + i4 + 3u] = word_of(heat);
    }
}

template <typename F_, typename SOLID_, typename RHS_>
static void pyrofire_k_divergence(F_ f, SOLID_ solid, RHS_ rhs, uint tick, uint index_) {
    uint nx = f[pyrofire_NX];
    uint ny = f[pyrofire_NY];
    uint nz = f[pyrofire_NZ];
    uint n = f[pyrofire_CELLS];
    uint plane = nx * ny;
    uint motion = f[pyrofire_SCRATCH] + n * pyrofire_MOTION;
    uint from = f[pyrofire_SCRATCH] + n * pyrofire_RHS;
    uint glow = f[pyrofire_STATES + (tick & 1u)] + n * pyrofire_GAS + 2u;
    float age = real_of(f[pyrofire_DT]) * float(tick);
    float drive = 1.0f - pyronoise_smooth(0.021f, 0.12f, age);
    float burst = pyrofire_get(f, pyro_BURST);
    float kick = pyrofire_get(f, pyro_BREAKUP);
    float wide = pyrofire_get(f, pyro_RADIUS);
    float radius = wide + (0.53f + 0.49f * kick) * burst * age;
    float3 low = vec_load(f, pyrofire_LOW);
    float3 pitch = vec_load(f, pyrofire_PITCH);
    float3 base = pyrofire_vector3(f, pyro_BASE);
    float stream = 1.238f * burst * pitch.y / num_max(0.051f, wide);
    float gain = 0.023f;
    if ((f[pyrofire_FLAGS] & pyro_combustion) > 0u) {
        gain = 0.038f;
    }
    if (f[pyrofire_EXTRA] > 0u) {
        gain = gain + 0.028f * num_max(pyrofire_get(f, pyro_EXPANSION), 0.0f);
    }
    uint at_ = index_;
    uint x = at_ % (nx);
    at_ = at_ / (nx);
    uint y = at_ % (ny);
    at_ = at_ / (ny);
    uint z = at_;
    uint i = (z * ny + y) * nx + x;
    uint i4 = motion + i * 4u;
    float vx = real_of(f[i4]);
    float vy = real_of(f[i4 + 1u]);
    float vz = real_of(f[i4 + 2u]);
    float l = vx;
    float r = vx;
    if (x > 0u) {
        if (solid[i - 1u] > 0u) {
            l = 0.0f - vx;
        } else {
            l = real_of(f[i4 - 4u]);
        }
    }
    if (x + 1u < nx) {
        if (solid[i + 1u] > 0u) {
            r = 0.0f - vx;
        } else {
            r = real_of(f[i4 + 4u]);
        }
    }
    float d = vy;
    float u = vy;
    if (y > 0u) {
        if (solid[i - nx] > 0u) {
            d = 0.0f - vy;
        } else {
            d = real_of(f[i4 + 1u - nx * 4u]);
        }
    }
    if (y + 1u < ny) {
        if (solid[i + nx] > 0u) {
            u = 0.0f - vy;
        } else {
            u = real_of(f[i4 + 1u + nx * 4u]);
        }
    }
    float h = vz;
    float g = vz;
    if (z > 0u) {
        if (solid[i - plane] > 0u) {
            h = 0.0f - vz;
        } else {
            h = real_of(f[i4 + 2u - plane * 4u]);
        }
    }
    if (z + 1u < nz) {
        if (solid[i + plane] > 0u) {
            g = 0.0f - vz;
        } else {
            g = real_of(f[i4 + 2u + plane * 4u]);
        }
    }
    float more = gain * real_of(f[glow + i * 4u]);
    if (f[pyrofire_JETS] > 0u) {
        more = more + stream * real_of(f[from + i]);
    } else if (burst > 0.0f && drive > 0.0f) {
        float3 p = float3(low.x + (float(x) + 0.5f) * pitch.x - base.x, low.y + (float(y) + 0.5f) * pitch.y - base.y, low.z + (float(z) + 0.5f) * pitch.z - base.z);
        float far = vec_length(p);
        float share = 1.0f;
        if (kick > 0.0f && far < radius * 1.47f) {
            share = pyrofire_reach(f, vec_mul(p, 1.0f / num_max(1e-05f, far)));
        }
        more = more + 1.61f * burst * drive * (1.0f - pyronoise_smooth(0.18f, 1.0f, far / (share * radius))) * share * pitch.y / radius;
    }
    rhs[i] = word_of(0.5f * (r - l + u - d + g - h) - more);
}

template <typename SOLID_, typename RHS_, typename P_, typename OUT_>
static void pyrofire_k_relax(SOLID_ solid, RHS_ rhs, P_ p, OUT_ out, uint nx, uint ny, uint nz, bool walls, uint index_) {
    uint plane = nx * ny;
    uint at_ = index_;
    uint x = at_ % (nx);
    at_ = at_ / (nx);
    uint y = at_ % (ny);
    at_ = at_ / (ny);
    uint z = at_;
    uint row = (z * ny + y) * nx;
    uint down = row;
    if (y > 0u) {
        down = row - nx;
    }
    uint up = row;
    if (y + 1u < ny) {
        up = row + nx;
    }
    uint back = row;
    if (z > 0u) {
        back = row - plane;
    }
    uint front = row;
    if (z + 1u < nz) {
        front = row + plane;
    }
    uint i = row + x;
    float v = real_of(p[i]);
    float a = v;
    if (x > 0u) {
        a = real_of(p[i - 1u]);
    }
    float b = v;
    if (x + 1u < nx) {
        b = real_of(p[i + 1u]);
    }
    float c = real_of(p[down + x]);
    float d = real_of(p[up + x]);
    float e = real_of(p[back + x]);
    float g = real_of(p[front + x]);
    if (walls) {
        if (x > 0u) {
            if (solid[i - 1u] > 0u) {
                a = v;
            }
        }
        if (x + 1u < nx) {
            if (solid[i + 1u] > 0u) {
                b = v;
            }
        }
        if (solid[down + x] > 0u) {
            c = v;
        }
        if (solid[up + x] > 0u) {
            d = v;
        }
        if (solid[back + x] > 0u) {
            e = v;
        }
        if (solid[front + x] > 0u) {
            g = v;
        }
        if (solid[i] > 0u) {
            out[i] = 0u;
        } else {
            out[i] = word_of((b + a + d + c + e + g - real_of(rhs[i])) / 6.0f);
        }
    } else {
        out[i] = word_of((b + a + d + c + e + g - real_of(rhs[i])) * 0.16666666666666666f);
    }
}

template <typename F_, typename SOLID_, typename P_>
static void pyrofire_k_project(F_ f, SOLID_ solid, P_ p, uint tick, uint index_) {
    uint nx = f[pyrofire_NX];
    uint ny = f[pyrofire_NY];
    uint nz = f[pyrofire_NZ];
    uint n = f[pyrofire_CELLS];
    uint plane = nx * ny;
    uint motion = f[pyrofire_SCRATCH] + n * pyrofire_MOTION;
    uint wind = f[pyrofire_STATES + (tick & 1u)] + n * pyrofire_WIND;
    uint at_ = index_;
    uint x = at_ % (nx);
    at_ = at_ / (nx);
    uint y = at_ % (ny);
    at_ = at_ / (ny);
    uint z = at_;
    uint i = (z * ny + y) * nx + x;
    uint i4 = i * 4u;
    if (solid[i] > 0u) {
        for (uint k = 0u; k < 4u; k++) {
            f[wind + i4 + k] = 0u;
        }
    } else {
        float v = real_of(p[i]);
        float vx = 0.0f;
        if (x > 0u && x + 1u < nx) {
            float a = v;
            if (solid[i - 1u] == 0u) {
                a = real_of(p[i - 1u]);
            }
            float b = v;
            if (solid[i + 1u] == 0u) {
                b = real_of(p[i + 1u]);
            }
            vx = real_of(f[motion + i4]) - 0.5f * (b - a);
        }
        float vy = 0.0f;
        if (y > 0u && y + 1u < ny) {
            float a = v;
            if (solid[i - nx] == 0u) {
                a = real_of(p[i - nx]);
            }
            float b = v;
            if (solid[i + nx] == 0u) {
                b = real_of(p[i + nx]);
            }
            vy = real_of(f[motion + i4 + 1u]) - 0.5f * (b - a);
        }
        float vz = 0.0f;
        if (z > 0u && z + 1u < nz) {
            float a = v;
            if (solid[i - plane] == 0u) {
                a = real_of(p[i - plane]);
            }
            float b = v;
            if (solid[i + plane] == 0u) {
                b = real_of(p[i + plane]);
            }
            vz = real_of(f[motion + i4 + 2u]) - 0.5f * (b - a);
        }
        f[wind + i4] = word_of(vx);
        f[wind + i4 + 1u] = word_of(vy);
        f[wind + i4 + 2u] = word_of(vz);
        f[wind + i4 + 3u] = f[motion + i4 + 3u];
    }
}

template <typename F_>
static float3 pyroair_stride(F_ f, float share) {
    float3 p = vec_load(f, pyrofire_PITCH);
    float k = share * real_of(f[pyrofire_DT]);
    return float3(k / p.x, k / p.y, k / p.z);
}

template <typename S_>
static void pyroflame_aim(uint nx, uint ny, uint nz, float px, float py, float pz, S_ s) {
    float x = px;
    if (x > float(nx) - 1.0f) {
        x = float(nx) - 1.0f;
    }
    if (x < 0.0f) {
        x = 0.0f;
    }
    float y = py;
    if (y > float(ny) - 1.0f) {
        y = float(ny) - 1.0f;
    }
    if (y < 0.0f) {
        y = 0.0f;
    }
    float z = pz;
    if (z > float(nz) - 1.0f) {
        z = float(nz) - 1.0f;
    }
    if (z < 0.0f) {
        z = 0.0f;
    }
    uint ix = uint(x);
    uint iy = uint(y);
    uint iz = uint(z);
    float gx = x - float(ix);
    float gy = y - float(iy);
    float gz = z - float(iz);
    s[pyroflame_CELL] = (iz * ny + iy) * nx + ix;
    s[pyroflame_STEP_X] = 0u;
    if (ix + 1u < nx) {
        s[pyroflame_STEP_X] = 1u;
    }
    s[pyroflame_STEP_Y] = 0u;
    if (iy + 1u < ny) {
        s[pyroflame_STEP_Y] = nx;
    }
    s[pyroflame_STEP_Z] = 0u;
    if (iz + 1u < nz) {
        s[pyroflame_STEP_Z] = nx * ny;
    }
    s[4u] = word_of((1.0f - gx) * (1.0f - gy) * (1.0f - gz));
    s[5u] = word_of(gx * (1.0f - gy) * (1.0f - gz));
    s[6u] = word_of((1.0f - gx) * gy * (1.0f - gz));
    s[7u] = word_of(gx * gy * (1.0f - gz));
    s[8u] = word_of((1.0f - gx) * (1.0f - gy) * gz);
    s[9u] = word_of(gx * (1.0f - gy) * gz);
    s[10u] = word_of((1.0f - gx) * gy * gz);
    s[11u] = word_of(gx * gy * gz);
}

template <typename F_, typename S_, typename O_>
static void pyroair_take(F_ f, uint at, uint size, uint count, S_ s, O_ o, uint to) {
    uint a = at + s[0u] * size;
    uint dx = s[1u] * size;
    uint dy = s[2u] * size;
    uint b = a + s[3u] * size;
    float w0 = real_of(s[4u]);
    float w1 = real_of(s[5u]);
    float w2 = real_of(s[6u]);
    float w3 = real_of(s[7u]);
    float w4 = real_of(s[8u]);
    float w5 = real_of(s[9u]);
    float w6 = real_of(s[10u]);
    float w7 = real_of(s[11u]);
    for (uint k = 0u, k_end = count; k < k_end; k++) {
        uint i = a + k;
        uint j = b + k;
        o[to + k] = word_of(w0 * real_of(f[i]) + w1 * real_of(f[i + dx]) + w2 * real_of(f[i + dy]) + w3 * real_of(f[i + dy + dx]) + w4 * real_of(f[j]) + w5 * real_of(f[j + dx]) + w6 * real_of(f[j + dy]) + w7 * real_of(f[j + dy + dx]));
    }
}

template <typename F_, typename S_, typename O_>
far_call static float3 pyroair_donor(F_ f, uint at, uint i, float3 q, float3 k, S_ s, O_ o) {
    float3 half_ = vec_sub(q, vec_mul(vec_scale(k, vec_load(f, at + i * 4u)), 0.5f));
    pyroflame_aim(f[0u], f[1u], f[2u], half_.x, half_.y, half_.z, s);
    pyroair_take(f, at, 4u, 3u, s, o, 0u);
    return vec_sub(q, vec_scale(k, vec_load(o, 0u)));
}

static bool pyroair_outside(float3 p, uint nx, uint ny, uint nz) {
    return p.x < -0.5f || p.y < -0.5f || p.z < -0.5f || p.x > float(nx) - 0.5f || p.y > float(ny) - 0.5f || p.z > float(nz) - 0.5f;
}

template <typename F_>
static uint pyroair_field(F_ f, uint which) {
    return f[pyrofire_EXTRA] + f[pyrofire_CELLS] * which;
}

template <typename F_, typename S_, typename O_>
far_call static void pyroair_pullBack(F_ f, uint map, uint k, float3 c, float3 back, bool fresh, uint old, S_ s, O_ o) {
    uint nx = f[0u];
    uint ny = f[1u];
    uint nz = f[2u];
    pyroflame_aim(nx, ny, nz, back.x, back.y, back.z, s);
    pyroair_take(f, pyroair_field(f, pyroair_FLOWS + k * 4u), 4u, 4u, s, o, 0u);
    float3 wind = vec_load(o, 0u);
    float3 pitch = vec_load(f, pyrofire_PITCH);
    float mx = float(nx) - 0.5f;
    float my = float(ny) - 0.5f;
    float mz = float(nz) - 0.5f;
    pyroflame_aim(nx, ny, nz, num_min(c.x + 1.0f, mx), c.y, c.z, s);
    pyroair_take(f, map, 3u, 3u, s, o, 4u);
    pyroflame_aim(nx, ny, nz, num_max(c.x - 1.0f, -0.5f), c.y, c.z, s);
    pyroair_take(f, map, 3u, 3u, s, o, 7u);
    float3 jx = vec_mul(vec_sub(vec_load(o, 4u), vec_load(o, 7u)), 0.5f / pitch.x);
    pyroflame_aim(nx, ny, nz, c.x, num_min(c.y + 1.0f, my), c.z, s);
    pyroair_take(f, map, 3u, 3u, s, o, 4u);
    pyroflame_aim(nx, ny, nz, c.x, num_max(c.y - 1.0f, -0.5f), c.z, s);
    pyroair_take(f, map, 3u, 3u, s, o, 7u);
    float3 jy = vec_mul(vec_sub(vec_load(o, 4u), vec_load(o, 7u)), 0.5f / pitch.y);
    pyroflame_aim(nx, ny, nz, c.x, c.y, num_min(c.z + 1.0f, mz), s);
    pyroair_take(f, map, 3u, 3u, s, o, 4u);
    pyroflame_aim(nx, ny, nz, c.x, c.y, num_max(c.z - 1.0f, -0.5f), s);
    pyroair_take(f, map, 3u, 3u, s, o, 7u);
    float3 jz = vec_mul(vec_sub(vec_load(o, 4u), vec_load(o, 7u)), 0.5f / pitch.z);
    jx = float3(jx.x + 1.0f, jx.y, jx.z);
    jy = float3(jy.x, jy.y + 1.0f, jy.z);
    jz = float3(jz.x, jz.y, jz.z + 1.0f);
    float det = vec_dot(jx, vec_cross(jy, jz));
    if ((det > 0.28f && det < 3.5f) && !fresh) {
        wind = vec_add(vec_mul(wind, 0.18f), vec_mul(float3(vec_dot(jx, wind), vec_dot(jy, wind), vec_dot(jz, wind)), 0.82f));
    }
    float heat = real_of(o[3u]);
    if (!fresh) {
        pyroflame_aim(nx, ny, nz, c.x, c.y, c.z, s);
        pyroair_take(f, pyroair_field(f, pyroair_FLOW_GAIN + k * 8u + old * 4u), 4u, 4u, s, o, 4u);
        wind = vec_add(wind, vec_load(o, 4u));
        heat = heat + real_of(o[7u]);
    }
    vec_store(o, 0u, wind);
    o[3u] = word_of(num_max(0.0f, heat));
}

template <typename F_>
static void pyroair_k_trace(F_ f, uint tick, uint index_) {
    uint nx = f[pyrofire_NX];
    uint ny = f[pyrofire_NY];
    uint nz = f[pyrofire_NZ];
    uint n = f[pyrofire_CELLS];
    uint a = f[pyrofire_STATES + (tick - 1u & 1u)];
    uint b = f[pyrofire_STATES + (tick & 1u)];
    uint gas = a + n * pyrofire_GAS;
    uint scratch = f[pyrofire_SCRATCH];
    uint guess = scratch + n * pyrofire_GUESS;
    uint mixed = scratch + n * pyrofire_MIXED;
    uint spin = scratch + n * pyrofire_SPIN;
    uint motion = scratch + n * pyrofire_MOTION;
    float3 pitch = vec_load(f, pyrofire_PITCH);
    float3 unit = float3(1.0f / pitch.x, 1.0f / pitch.y, 1.0f / pitch.z);
    float3 k = pyroair_stride(f, 1.0f);
    bool open = (f[pyrofire_FLAGS] & pyro_openBounds) > 0u;
    bool sealed = (f[pyrofire_FLAGS] & (pyro_advectReflect | pyro_combustion)) > 0u;
    uint old = tick - 1u & 1u;
    uint phase = tick % 24u;
    float w = 0.5f - 0.5f * num_cos(float(phase) * num_tau() / 24.0f);
    uint long_ = tick % pyroair_LONG;
    float mx = float(nx) - 0.5f;
    float my = float(ny) - 0.5f;
    float mz = float(nz) - 0.5f;
    uint s[pyroflame_STENCIL] = {};
    uint o[12u] = {};
    uint e[16u] = {};
    uint at_ = index_;
    uint x = at_ % (nx);
    at_ = at_ / (nx);
    uint y = at_ % (ny);
    at_ = at_ / (ny);
    uint z = at_;
    uint i = (z * ny + y) * nx + x;
    float3 q = float3(float(x), float(y), float(z));
    float3 c = pyroair_donor(f, a, i, q, k, s, o);
    vec_store(f, motion + i * 4u, c);
    f[motion + i * 4u + 3u] = 0u;
    bool out = open && pyroair_outside(c, nx, ny, nz);
    c = float3(num_clamp(c.x, -0.5f, mx), num_clamp(c.y, -0.5f, my), num_clamp(c.z, -0.5f, mz));
    if (out) {
        for (uint j = 0u; j < 3u; j++) {
            f[b + n * pyrofire_MAP + i * 3u + j] = 0u;
            f[b + n * pyrofire_MAP2 + i * 3u + j] = 0u;
            f[pyroair_field(f, pyroair_LONG_A + (tick & 1u) * 3u) + i * 3u + j] = 0u;
            f[pyroair_field(f, pyroair_LONG_B + (tick & 1u) * 3u) + i * 3u + j] = 0u;
            f[guess + i * 4u + j] = 0u;
            if (!sealed) {
                f[guess + i * 4u + j] = f[a + i * 4u + j];
            }
        }
        f[guess + i * 4u + 3u] = 0u;
        for (uint j = 0u; j < 4u; j++) {
            f[mixed + i * 4u + j] = 0u;
        }
    } else {
        float3 way = vec_scale(vec_sub(c, q), pitch);
        pyroflame_aim(nx, ny, nz, c.x, c.y, c.z, s);
        pyroair_take(f, a, 4u, 4u, s, e, 0u);
        pyroair_take(f, gas, 4u, 4u, s, e, 4u);
        float3 rA = way;
        if (phase != 0u) {
            pyroair_take(f, a + n * pyrofire_MAP, 3u, 3u, s, o, 0u);
            rA = vec_add(way, vec_load(o, 0u));
        }
        float3 rB = way;
        if (phase != 12u) {
            pyroair_take(f, a + n * pyrofire_MAP2, 3u, 3u, s, o, 0u);
            rB = vec_add(way, vec_load(o, 0u));
        }
        float3 lA = way;
        if (long_ != 0u) {
            pyroair_take(f, pyroair_field(f, pyroair_LONG_A + old * 3u), 3u, 3u, s, o, 0u);
            lA = vec_add(way, vec_load(o, 0u));
        }
        float3 lB = way;
        if (long_ != pyroair_LONG / 2u) {
            pyroair_take(f, pyroair_field(f, pyroair_LONG_B + old * 3u), 3u, 3u, s, o, 0u);
            lB = vec_add(way, vec_load(o, 0u));
        }
        vec_store(f, pyroair_field(f, pyroair_LONG_A + (tick & 1u) * 3u) + i * 3u, lA);
        vec_store(f, pyroair_field(f, pyroair_LONG_B + (tick & 1u) * 3u) + i * 3u, lB);
        vec_store(f, b + n * pyrofire_MAP + i * 3u, rA);
        vec_store(f, b + n * pyrofire_MAP2 + i * 3u, rB);
        for (uint j = 8u; j < 16u; j++) {
            e[j] = 0u;
        }
        if (phase != 0u) {
            pyroair_take(f, pyroair_field(f, pyroair_GAS_GAIN + old * 4u), 4u, 4u, s, e, 8u);
        }
        if (phase != 12u) {
            pyroair_take(f, pyroair_field(f, pyroair_GAS_GAIN + 8u + old * 4u), 4u, 4u, s, e, 12u);
        }
        float3 backA = vec_add(q, vec_scale(rA, unit));
        float3 backB = vec_add(q, vec_scale(rB, unit));
        pyroflame_aim(nx, ny, nz, backA.x, backA.y, backA.z, s);
        pyroair_take(f, pyroair_field(f, pyroair_GASES), 4u, 4u, s, o, 0u);
        pyroflame_aim(nx, ny, nz, backB.x, backB.y, backB.z, s);
        pyroair_take(f, pyroair_field(f, pyroair_GASES + 4u), 4u, 4u, s, o, 4u);
        for (uint j = 0u; j < 4u; j++) {
            float gA = num_max(0.0f, real_of(o[j]) + real_of(e[8u + j]));
            float gB = num_max(0.0f, real_of(o[4u + j]) + real_of(e[12u + j]));
            float g = real_of(e[4u + j]);
            f[mixed + i * 4u + j] = word_of(g + (gB + (gA - gB) * w - g) * 0.86f);
        }
        pyroair_pullBack(f, a + n * pyrofire_MAP, 0u, c, backA, phase == 0u, old, s, o);
        float3 uA = vec_load(o, 0u);
        float hA = real_of(o[3u]);
        pyroair_pullBack(f, a + n * pyrofire_MAP2, 1u, c, backB, phase == 12u, old, s, o);
        float3 uB = vec_load(o, 0u);
        float hB = real_of(o[3u]);
        float3 u = vec_add(uB, vec_mul(vec_sub(uA, uB), w));
        float3 plain = vec_load(e, 0u);
        float most = vec_length(plain) * 1.45f + 0.5f;
        float fast = vec_length(u);
        if (fast > num_max(most, 2.0f)) {
            u = vec_mul(u, most / fast);
        }
        vec_store(f, guess + i * 4u, vec_add(plain, vec_mul(vec_sub(u, plain), 0.78f)));
        float heat = real_of(e[3u]);
        f[guess + i * 4u + 3u] = word_of(heat + (hB + (hA - hB) * w - heat) * 0.78f);
    }
    uint l = a + i * 4u;
    uint r = l;
    uint d = l;
    uint h = l;
    uint t = l;
    uint g0 = l;
    if (x > 0u) {
        l = l - 4u;
    }
    if (x + 1u < nx) {
        r = r + 4u;
    }
    if (y > 0u) {
        d = d - nx * 4u;
    }
    if (y + 1u < ny) {
        h = h + nx * 4u;
    }
    if (z > 0u) {
        t = t - nx * ny * 4u;
    }
    if (z + 1u < nz) {
        g0 = g0 + nx * ny * 4u;
    }
    float ax = 0.5f * (real_of(f[h + 2u]) - real_of(f[d + 2u]) - (real_of(f[g0 + 1u]) - real_of(f[t + 1u])));
    float ay = 0.5f * (real_of(f[g0]) - real_of(f[t]) - (real_of(f[r + 2u]) - real_of(f[l + 2u])));
    float az = 0.5f * (real_of(f[r + 1u]) - real_of(f[l + 1u]) - (real_of(f[h]) - real_of(f[d])));
    vec_store(f, spin + i * 4u, float3(ax, ay, az));
    f[spin + i * 4u + 3u] = word_of(sqrt(ax * ax + ay * ay + az * az));
}

template <typename F_>
static float3 pyroair_fence(float3 v, uint x, uint y, uint z, F_ f, bool capped) {
    if ((f[pyrofire_FLAGS] & pyro_openBounds) > 0u) {
        if (v.y < 0.0f) {
            if ((y == 0u) || (capped && (y + 1u == f[pyrofire_NY]))) {
                return float3(v.x, 0.0f, v.z);
            }
        }
        return v;
    }
    float a = v.x;
    float b = v.y;
    float c = v.z;
    if ((x == 0u) || (x + 1u == f[pyrofire_NX])) {
        a = 0.0f;
    }
    if ((y == 0u) || (y + 1u == f[pyrofire_NY])) {
        b = 0.0f;
    }
    if ((z == 0u) || (z + 1u == f[pyrofire_NZ])) {
        c = 0.0f;
    }
    return float3(a, b, c);
}

template <typename F_, typename SOLID_>
static void pyroair_k_carryOut(F_ f, SOLID_ solid, uint from, uint along, uint first, uint index_) {
    uint nx = f[pyrofire_NX];
    uint ny = f[pyrofire_NY];
    uint nz = f[pyrofire_NZ];
    bool open = (f[pyrofire_FLAGS] & pyro_openBounds) > 0u;
    float3 k = pyroair_stride(f, 0.5f);
    uint s[pyroflame_STENCIL] = {};
    uint o[4u] = {};
    uint e[4u] = {};
    uint at_ = index_;
    uint x = at_ % (nx);
    at_ = at_ / (nx);
    uint y = at_ % (ny);
    at_ = at_ / (ny);
    uint z = at_;
    uint i = (z * ny + y) * nx + x;
    for (uint j = 0u; j < 4u; j++) {
        e[j] = 0u;
    }
    if (solid[i] == 0u) {
        float3 c = pyroair_donor(f, along, i, float3(float(x), float(y), float(z)), k, s, o);
        if (!(open && pyroair_outside(c, nx, ny, nz))) {
            pyroflame_aim(nx, ny, nz, c.x, c.y, c.z, s);
            pyroair_take(f, from, 4u, 4u, s, e, 0u);
        }
        vec_store(e, 0u, pyroair_fence(vec_load(e, 0u), x, y, z, f, true));
    }
    for (uint j = 0u; j < 4u; j++) {
        f[first + i * 4u + j] = e[j];
    }
}

template <typename F_, typename SOLID_, typename S_, typename O_, typename E_>
static void pyroair_k_carryBack(F_ f, SOLID_ solid, S_ s, O_ o, E_ e, uint from, uint along, uint first, uint to, uint index_) {
    uint nx = f[pyrofire_NX];
    uint ny = f[pyrofire_NY];
    uint nz = f[pyrofire_NZ];
    float3 k = pyroair_stride(f, 0.5f);
    uint at_ = index_;
    uint x = at_ % (nx);
    at_ = at_ / (nx);
    uint y = at_ % (ny);
    at_ = at_ / (ny);
    uint z = at_;
    uint i = (z * ny + y) * nx + x;
    for (uint j = 0u; j < 4u; j++) {
        e[j] = f[first + i * 4u + j];
    }
    if (solid[i] == 0u) {
        float3 q = float3(float(x), float(y), float(z));
        float3 c = pyroair_donor(f, along, i, q, k, s, o);
        if (!pyroair_outside(c, nx, ny, nz)) {
            float3 p = vec_add(q, vec_mul(vec_scale(k, vec_load(f, along + i * 4u)), 0.5f));
            pyroflame_aim(nx, ny, nz, p.x, p.y, p.z, s);
            pyroair_take(f, along, 4u, 3u, s, o, 0u);
            float3 home = vec_add(q, vec_scale(k, vec_load(o, 0u)));
            if (!pyroair_outside(home, nx, ny, nz)) {
                pyroflame_aim(nx, ny, nz, home.x, home.y, home.z, s);
                pyroair_take(f, first, 4u, 4u, s, o, 0u);
                pyroflame_aim(nx, ny, nz, c.x, c.y, c.z, s);
                for (uint j = 0u; j < 4u; j++) {
                    float v = real_of(e[j]) + 0.5f * (real_of(f[from + i * 4u + j]) - real_of(o[j]));
                    float low = 3e+38f;
                    float high = -3e+38f;
                    for (uint m = 0u; m < 8u; m++) {
                        float t = real_of(f[from + (s[0u] + (m & 1u) * s[1u] + ((m >> 1u) & 1u) * s[2u] + (m >> 2u) * s[3u]) * 4u + j]);
                        if (t < low) {
                            low = t;
                        }
                        if (t > high) {
                            high = t;
                        }
                    }
                    e[j] = word_of(num_clamp(v, low, high));
                }
                vec_store(e, 0u, pyroair_fence(vec_load(e, 0u), x, y, z, f, true));
            }
        }
    }
    for (uint j = 0u; j < 4u; j++) {
        f[to + i * 4u + j] = e[j];
    }
}

template <typename F_, typename SOLID_>
static void pyroair_k_mirror(F_ f, SOLID_ solid, uint index_) {
    uint nx = f[pyrofire_NX];
    uint ny = f[pyrofire_NY];
    uint nz = f[pyrofire_NZ];
    uint n = f[pyrofire_CELLS];
    uint early = pyroair_field(f, pyroair_EARLY);
    uint halfway = pyroair_field(f, pyroair_HALFWAY);
    uint motion = f[pyrofire_SCRATCH] + n * pyrofire_MOTION;
    bool open = (f[pyrofire_FLAGS] & pyro_openBounds) > 0u;
    float most = num_max(12.0f, 2.2f * pyrofire_get(f, pyro_BURST));
    uint at_ = index_;
    uint x = at_ % (nx);
    at_ = at_ / (nx);
    uint y = at_ % (ny);
    at_ = at_ / (ny);
    uint z = at_;
    uint i = (z * ny + y) * nx + x;
    for (uint j = 0u; j < 4u; j++) {
        f[motion + i * 4u + j] = 0u;
    }
    if (solid[i] == 0u) {
        float3 p = vec_load(f, early + i * 4u);
        float3 a = vec_load(f, halfway + i * 4u);
        float3 v = vec_sub(vec_mul(p, 2.0f), a);
        if (open && (x < 2u || y < 2u || z < 2u || x + 2u >= nx || y + 2u >= ny || z + 2u >= nz)) {
            v = p;
        }
        float limit = num_min(most, sqrt(num_max(vec_dot(a, a), vec_dot(p, p))) + 0.15f);
        float fast = vec_length(v);
        if (fast > limit) {
            v = vec_mul(v, limit / fast);
        }
        vec_store(f, motion + i * 4u, pyroair_fence(v, x, y, z, f, true));
        f[motion + i * 4u + 3u] = word_of(num_max(0.0f, real_of(f[early + i * 4u + 3u])));
    }
}

static int pyrotile_whole(float x) {
    int i = int(x);
    if (float(i) > x) {
        return i - 1;
    }
    return i;
}

static float pyrotile_signed(uint n) {
    return float(pyronoise_hash32(n) >> 8u) * 1.1920928955078125e-07f - 1.0f;
}

far_call static float pyrotile_grain(float x, float y, float z) {
    int ix = pyrotile_whole(x);
    int iy = pyrotile_whole(y);
    int iz = pyrotile_whole(z);
    float fx = x - float(ix);
    float fy = y - float(iy);
    float fz = z - float(iz);
    fx = fx * fx * (3.0f - 2.0f * fx);
    fy = fy * fy * (3.0f - 2.0f * fy);
    fz = fz * fz * (3.0f - 2.0f * fz);
    uint b = uint(ix) + 1319u * uint(iy) + 195017u * uint(iz) & pyrotile_LOW32;
    float a0 = pyrotile_signed(b);
    float a1 = pyrotile_signed(b + 1u);
    float a2 = pyrotile_signed(b + 1319u);
    float a3 = pyrotile_signed(b + 1320u);
    uint c = b + 195017u;
    a0 = a0 + (pyrotile_signed(c) - a0) * fz;
    a1 = a1 + (pyrotile_signed(c + 1u) - a1) * fz;
    a2 = a2 + (pyrotile_signed(c + 1319u) - a2) * fz;
    a3 = a3 + (pyrotile_signed(c + 1320u) - a3) * fz;
    a0 = a0 + (a1 - a0) * fx;
    a2 = a2 + (a3 - a2) * fx;
    return a0 + (a2 - a0) * fy;
}

static float3 pyrotile_potential(float3 q) {
    float3 r = float3(2.09f * (0.8f * q.y + 0.6f * q.z) + 7.21f, 2.09f * (0.6f * q.y - 0.8f * q.z) + 7.21f, 2.09f * q.x + 7.21f);
    float x = pyrotile_grain(q.x, q.y, q.z) + 0.45f * pyrotile_grain(r.x, r.y, r.z);
    float y = pyrotile_grain(q.x + 17.3f, q.y + 17.3f, q.z + 17.3f) + 0.45f * pyrotile_grain(r.x + 17.3f, r.y + 17.3f, r.z + 17.3f);
    float z = pyrotile_grain(q.x - 9.1f, q.y - 9.1f, q.z - 9.1f) + 0.45f * pyrotile_grain(r.x - 9.1f, r.y - 9.1f, r.z - 9.1f);
    return float3(x, y, z);
}

static float3 pyrotile_curl(float3 p) {
    float e = 0.12f;
    float3 x = vec_sub(pyrotile_potential(float3(p.x + e, p.y, p.z)), pyrotile_potential(float3(p.x - e, p.y, p.z)));
    float3 y = vec_sub(pyrotile_potential(float3(p.x, p.y + e, p.z)), pyrotile_potential(float3(p.x, p.y - e, p.z)));
    float3 z = vec_sub(pyrotile_potential(float3(p.x, p.y, p.z + e)), pyrotile_potential(float3(p.x, p.y, p.z - e)));
    return vec_mul(float3(y.z - z.y, z.x - x.z, x.y - y.x), 1.0f / (2.0f * e));
}

template <typename F_, typename SOLID_>
static void pyroair_k_stir(F_ f, SOLID_ solid, uint tick, uint index_) {
    uint nx = f[pyrofire_NX];
    uint ny = f[pyrofire_NY];
    uint nz = f[pyrofire_NZ];
    uint n = f[pyrofire_CELLS];
    float dt = real_of(f[pyrofire_DT]);
    uint motion = f[pyrofire_SCRATCH] + n * pyrofire_MOTION;
    uint gas = f[pyrofire_STATES + (tick & 1u)] + n * pyrofire_GAS;
    float3 low = vec_load(f, pyrofire_LOW);
    float3 pitch = vec_load(f, pyrofire_PITCH);
    float3 base = pyrofire_vector3(f, pyro_BASE);
    float radius = pyrofire_get(f, pyro_RADIUS);
    float rough = pyrofire_get(f, pyro_TURBULENCE);
    bool steam = (f[pyrofire_FLAGS] & pyro_steamOnly) > 0u;
    float often = 1.45f / num_max(radius * 2.0f, 0.25f);
    float wide = num_max(radius, 0.25f);
    float age = float(tick) * dt;
    uint at_ = index_;
    uint x = at_ % (nx);
    at_ = at_ / (nx);
    uint y = at_ % (ny);
    at_ = at_ / (ny);
    uint z = at_;
    uint i = (z * ny + y) * nx + x;
    uint at = motion + i * 4u;
    if (solid[i] > 0u) {
        for (uint j = 0u; j < 4u; j++) {
            f[at + j] = 0u;
        }
    } else {
        float3 v = vec_load(f, at);
        float smoke = real_of(f[gas + i * 4u + 1u]);
        float hot = real_of(f[gas + i * 4u + 2u]);
        float rho = smoke + hot;
        if (rho > 0.004f) {
            float3 p = float3(low.x + (float(x) + 0.5f) * pitch.x, low.y + (float(y) + 0.5f) * pitch.y, low.z + (float(z) + 0.5f) * pitch.z);
            float3 c = pyrotile_curl(float3(p.x * often, p.y * often - age * 0.65f, p.z * often));
            float mask = pyronoise_smooth(0.01f, 0.28f, rho) * (1.25f - 0.55f * pyronoise_smooth(0.55f, 1.4f, rho));
            v = vec_add(v, vec_mul(c, dt * rough * radius * 6.8f * mask));
            if (steam) {
                float heat = real_of(f[at + 3u]);
                float hug = pyronoise_smooth(0.04f, 0.24f, smoke) * (1.0f - pyronoise_smooth(0.18f, 0.65f, hot)) * (1.0f - pyronoise_smooth(0.3f * wide, 1.75f * wide, num_max(p.y, 0.0f)));
                float vy = v.y - dt * hug * (0.68f * 8.82f * num_min(1.139f, heat) + 0.18f + 3.4f * num_max(v.y, 0.0f));
                float rx = p.x - base.x;
                float rz = p.z - base.z;
                float far = sqrt(rx * rx + rz * rz);
                if (far > 0.001f) {
                    rx = rx / far;
                    rz = rz / far;
                } else {
                    rx = 0.0f;
                    rz = 0.0f;
                }
                uint l = gas + i * 4u + 1u;
                uint r = l;
                uint q = l;
                uint d = l;
                if (x > 0u) {
                    l = l - 4u;
                }
                if (x + 1u < nx) {
                    r = r + 4u;
                }
                if (z > 0u) {
                    q = q - nx * ny * 4u;
                }
                if (z + 1u < nz) {
                    d = d + nx * ny * 4u;
                }
                float gx = real_of(f[r]) - real_of(f[l]);
                float gz = real_of(f[d]) - real_of(f[q]);
                v = float3(v.x + dt * hug * (0.28f * rx - 0.55f * gx + 0.95f * (0.31f - v.x)), vy, v.z + dt * hug * (0.28f * rz - 0.55f * gz + 0.95f * (-0.09f - v.z)));
            }
        }
        vec_store(f, at, pyroair_fence(v, x, y, z, f, false));
    }
}

template <typename F_, typename SOLID_, typename LINE_>
static void pyroair_k_settle(F_ f, SOLID_ solid, LINE_ line, uint tick, uint index_) {
    uint nx = f[pyrofire_NX];
    uint ny = f[pyrofire_NY];
    uint n = f[pyrofire_CELLS];
    float speed = pyrofire_get(f, pyro_SETTLING);
    float dt = real_of(f[pyrofire_DT]);
    float cells = speed * dt / real_of(f[pyrofire_PITCH + 1u]);
    float share = num_clamp01(cells);
    uint motion = f[pyrofire_SCRATCH] + n * pyrofire_MOTION;
    uint gas = f[pyrofire_STATES + (tick & 1u)] + n * pyrofire_GAS;
    bool open = (f[pyrofire_FLAGS] & pyro_openBounds) > 0u;
    float top = float(ny);
    uint at_ = index_;
    uint x = at_ % (nx);
    at_ = at_ / (nx);
    uint z = at_;
    for (uint y = 0u, y_end = ny; y < y_end; y++) {
        line[y] = f[gas + ((z * ny + y) * nx + x) * 4u + 1u];
    }
    for (uint y = 0u, y_end = ny; y < y_end; y++) {
        uint i = (z * ny + y) * nx + x;
        if (solid[i] > 0u) {
            for (uint j = 0u; j < 4u; j++) {
                f[gas + i * 4u + j] = 0u;
                f[motion + i * 4u + j] = 0u;
            }
        } else {
            float here = real_of(line[y]);
            float left = 0.0f;
            bool above = false;
            if (y + 1u < ny) {
                above = solid[i + nx] > 0u;
            }
            float from = float(y) + cells;
            if (above) {
                left = here * (1.0f - share);
            } else if (from + 0.5f <= top) {
                if (from > top - 1.0f) {
                    from = top - 1.0f;
                }
                uint j = uint(from);
                float t = from - float(j);
                left = real_of(line[j]);
                if (t > 0.0f) {
                    left = left + (real_of(line[j + 1u]) - left) * t;
                }
            } else if (!open) {
                left = real_of(line[ny - 1u]) * num_clamp01(1.0f - (from + 0.5f - top));
            }
            bool rests = y == 0u;
            if (y > 0u) {
                rests = solid[i - nx] > 0u;
            }
            if (rests) {
                left = num_min(6.0f, left + here * share * 0.65f);
            }
            left = num_max(0.0f, left);
            f[gas + i * 4u + 1u] = word_of(left);
            float3 v = vec_load(f, motion + i * 4u);
            v = float3(v.x, v.y - dt * num_min(speed * 1.4f, 8.0f) * num_clamp01(left * 0.35f), v.z);
            vec_store(f, motion + i * 4u, pyroair_fence(v, x, y, z, f, true));
        }
    }
}

template <typename F_, typename NOW_>
static void pyroair_k_places(F_ f, NOW_ now, uint tick, uint index_) {
    float age = float(tick) * real_of(f[pyrofire_DT]);
    uint at_ = index_;
    uint m = at_;
    uint r = f[pyrofire_MOVERS_AT] + m * pyroair_MOVER;
    float t = age - real_of(f[r + pyroair_WHEN]);
    vec_store(now, m * 6u, vec_add(vec_load(f, r + pyroair_CENTER), vec_mul(vec_load(f, r + pyroair_SPEED), t)));
    vec_store(now, m * 6u + 3u, vec_mul(vec_load(f, r + pyroair_SPIN), 0.0f - t));
}

static float3 pyroair_swung(float3 v, float3 turn) {
    float angle = vec_length(turn);
    if (angle < 1e-06f) {
        return v;
    }
    float3 k = vec_mul(turn, 1.0f / angle);
    float c = num_cos(angle);
    return vec_add(vec_add(vec_mul(v, c), vec_mul(vec_cross(k, v), num_sin(angle))), vec_mul(k, vec_dot(k, v) * (1.0f - c)));
}

static float3 pyroair_slowed(float3 v) {
    float fast = vec_length(v);
    if (fast > 25.0f) {
        return vec_mul(v, 25.0f / fast);
    }
    return v;
}

template <typename F_, typename STILL_, typename SOLID_, typename NOW_>
static void pyroair_k_shove(F_ f, STILL_ still, SOLID_ solid, NOW_ now, uint tick, uint index_) {
    uint nx = f[pyrofire_NX];
    uint ny = f[pyrofire_NY];
    uint n = f[pyrofire_CELLS];
    uint motion = f[pyrofire_SCRATCH] + n * pyrofire_MOTION;
    uint gas = f[pyrofire_STATES + (tick & 1u)] + n * pyrofire_GAS;
    float3 low = vec_load(f, pyrofire_LOW);
    float3 pitch = vec_load(f, pyrofire_PITCH);
    float cell = num_max(pitch.x, num_max(pitch.y, pitch.z));
    uint dragged = f[pyrofire_DRAGGED];
    uint count = f[pyrofire_MOVERS];
    uint at_ = index_;
    uint i = at_;
    solid[i] = still[i];
    bool hit = false;
    float3 v = float3(0.0f, 0.0f, 0.0f);
    float near = 0.0f;
    float3 halo = v;
    if (dragged > 0u) {
        if (f[dragged + i * 4u + 3u] > 0u) {
            hit = true;
            v = vec_load(f, dragged + i * 4u);
        }
    }
    if ((still[i] == 0u) || dragged > 0u) {
        float3 p = vec_add(low, vec_scale(pitch, float3(float(i % nx) + 0.5f, float(i / nx % ny) + 0.5f, float(i / (nx * ny)) + 0.5f)));
        for (uint m = 0u, m_end = count; m < m_end; m++) {
            uint r = f[pyrofire_MOVERS_AT] + m * pyroair_MOVER;
            float3 arm = vec_sub(p, vec_load(now, m * 6u));
            float3 q = pyroair_swung(arm, vec_load(now, m * 6u + 3u));
            float3 half_ = vec_load(f, r + pyroair_HALF);
            float ox = num_max(0.0f, num_abs(vec_dot(vec_load(f, r), q)) - half_.x);
            float oy = num_max(0.0f, num_abs(vec_dot(vec_load(f, r + 3u), q)) - half_.y);
            float oz = num_max(0.0f, num_abs(vec_dot(vec_load(f, r + 6u), q)) - half_.z);
            float d = ox * ox + oy * oy + oz * oz;
            if (d < cell * cell * 2.25f) {
                float3 pace = vec_add(vec_load(f, r + pyroair_SPEED), vec_cross(vec_load(f, r + pyroair_SPIN), arm));
                if (d <= 0.0f) {
                    hit = true;
                    v = pace;
                } else if (!hit) {
                    float w = 1.0f - sqrt(d) / (1.5f * cell);
                    if (w > near) {
                        near = w;
                        halo = pace;
                    }
                }
            }
        }
    }
    uint at = motion + i * 4u;
    if (hit || still[i] > 0u) {
        solid[i] = 1u;
        for (uint j = 0u; j < 4u; j++) {
            f[gas + i * 4u + j] = 0u;
        }
        f[at + 3u] = 0u;
        vec_store(f, at, pyroair_slowed(v));
    } else if (near > 0.0f) {
        float3 u = vec_load(f, at);
        vec_store(f, at, vec_add(u, vec_mul(vec_sub(pyroair_slowed(halo), u), 0.35f * near)));
    }
}

template <typename SIZES_, typename TAGS_>
static void pyroair_k_coarsen(SIZES_ sizes, TAGS_ tags, uint l, uint index_) {
    uint nx = sizes[l * 4u];
    uint ny = sizes[l * 4u + 1u];
    uint fx = sizes[l * 4u - 4u];
    uint fy = sizes[l * 4u - 3u];
    uint fz = sizes[l * 4u - 2u];
    uint from = sizes[l * 4u - 1u];
    uint at_ = index_;
    uint i = at_;
    uint sum = 0u;
    for (uint k = 0u; k < 8u; k++) {
        uint x = i % nx * 2u + (k & 1u);
        uint y = i / nx % ny * 2u + ((k >> 1u) & 1u);
        uint z = i / (nx * ny) * 2u + (k >> 2u);
        if (x >= fx) {
            x = fx - 1u;
        }
        if (y >= fy) {
            y = fy - 1u;
        }
        if (z >= fz) {
            z = fz - 1u;
        }
        sum = sum + tags[from + (z * fy + y) * fx + x];
    }
    tags[sizes[l * 4u + 3u] + i] = 0u;
    if (sum >= 5u) {
        tags[sizes[l * 4u + 3u] + i] = 1u;
    }
}

template <typename F_, typename SOLID_>
static float pyroair_beside(F_ f, uint at, SOLID_ solid, uint j, float own) {
    if (solid[j] > 0u) {
        return 2.0f * real_of(f[at + j * 4u]) - own;
    }
    return real_of(f[at + j * 4u]);
}

template <typename F_, typename SOLID_, typename G_, typename SIZES_>
static void pyroair_k_sides(F_ f, SOLID_ solid, G_ g, SIZES_ sizes, uint tick, uint from, bool plain, uint index_) {
    uint nx = f[pyrofire_NX];
    uint ny = f[pyrofire_NY];
    uint nz = f[pyrofire_NZ];
    uint n = f[pyrofire_CELLS];
    uint plane = nx * ny;
    uint flags = f[pyrofire_FLAGS];
    bool open = (flags & pyro_openBounds) > 0u;
    uint total = sizes[16u];
    uint gas = f[pyrofire_STATES + (tick & 1u)] + n * pyrofire_GAS + 2u;
    uint pulse = f[pyrofire_SCRATCH] + n * pyrofire_RHS;
    float gain = 0.023f;
    if ((flags & pyro_combustion) > 0u) {
        gain = 0.038f;
    }
    gain = gain + 0.028f * num_max(pyrofire_get(f, pyro_EXPANSION), 0.0f);
    float burst = pyrofire_get(f, pyro_BURST);
    float radius = pyrofire_get(f, pyro_RADIUS);
    float age = float(tick) * real_of(f[pyrofire_DT]);
    float3 low = vec_load(f, pyrofire_LOW);
    float3 pitch = vec_load(f, pyrofire_PITCH);
    float3 base = pyrofire_vector3(f, pyro_BASE);
    float size = num_max(0.0001f, radius + (0.53f + 0.49f * pyrofire_get(f, pyro_BREAKUP)) * burst * age);
    float drive = 1.0f - pyronoise_smooth(0.021f, 0.12f, age);
    uint at_ = index_;
    uint x = at_ % (nx);
    at_ = at_ / (nx);
    uint y = at_ % (ny);
    at_ = at_ / (ny);
    uint z = at_;
    uint i = (z * ny + y) * nx + x;
    float vx = real_of(f[from + i * 4u]);
    float vy = real_of(f[from + i * 4u + 1u]);
    float vz = real_of(f[from + i * 4u + 2u]);
    float ex = 0.0f - vx;
    float ey = 0.0f - vy;
    float ez = 0.0f - vz;
    if (open) {
        ex = vx;
        ey = vy;
        ez = vz;
    }
    float l = ex;
    float r = ex;
    float d = 0.0f - vy;
    float u = ey;
    float h = ez;
    float t = ez;
    if (x > 0u) {
        l = pyroair_beside(f, from, solid, i - 1u, vx);
    }
    if (x + 1u < nx) {
        r = pyroair_beside(f, from, solid, i + 1u, vx);
    }
    if (y > 0u) {
        d = pyroair_beside(f, from + 1u, solid, i - nx, vy);
    }
    if (y + 1u < ny) {
        u = pyroair_beside(f, from + 1u, solid, i + nx, vy);
    }
    if (z > 0u) {
        h = pyroair_beside(f, from + 2u, solid, i - plane, vz);
    }
    if (z + 1u < nz) {
        t = pyroair_beside(f, from + 2u, solid, i + plane, vz);
    }
    float more = 0.0f;
    if (!plain) {
        more = gain * real_of(f[gas + i * 4u]);
        if (f[pyrofire_JETS] > 0u) {
            more = more + 1.238f * burst * real_of(f[pulse + i]) * pitch.y / num_max(0.051f, radius);
        } else if (burst > 0.0f && age < 0.121f) {
            float far = vec_length(vec_sub(vec_add(low, vec_scale(pitch, float3(float(x) + 0.5f, float(y) + 0.5f, float(z) + 0.5f))), base));
            more = more + 1.61f * burst * drive * (1.0f - pyronoise_smooth(0.18f, 1.0f, far / size)) * pitch.y / size;
        }
    }
    g[2u * total + i] = 0.5f * (r - l + u - d + t - h) - more;
    g[i] = 0.0f;
}

template <typename G_, typename TAGS_>
static float pyroair_around(G_ g, uint p, TAGS_ tags, uint nx, uint ny, uint nz, uint at, uint x, uint y, uint z, bool open) {
    uint i = at + (z * ny + y) * nx + x;
    float v = g[p + i];
    float edge = v;
    if (open) {
        edge = 0.0f;
    }
    float sum = 0.0f;
    if (x > 0u) {
        if (tags[i - 1u] == 0u) {
            sum = sum + g[p + i - 1u];
        } else {
            sum = sum + v;
        }
    } else {
        sum = sum + edge;
    }
    if (x + 1u < nx) {
        if (tags[i + 1u] == 0u) {
            sum = sum + g[p + i + 1u];
        } else {
            sum = sum + v;
        }
    } else {
        sum = sum + edge;
    }
    if (y > 0u) {
        if (tags[i - nx] == 0u) {
            sum = sum + g[p + i - nx];
        } else {
            sum = sum + v;
        }
    } else {
        sum = sum + v;
    }
    if (y + 1u < ny) {
        if (tags[i + nx] == 0u) {
            sum = sum + g[p + i + nx];
        } else {
            sum = sum + v;
        }
    } else {
        sum = sum + edge;
    }
    if (z > 0u) {
        if (tags[i - nx * ny] == 0u) {
            sum = sum + g[p + i - nx * ny];
        } else {
            sum = sum + v;
        }
    } else {
        sum = sum + edge;
    }
    if (z + 1u < nz) {
        if (tags[i + nx * ny] == 0u) {
            sum = sum + g[p + i + nx * ny];
        } else {
            sum = sum + v;
        }
    } else {
        sum = sum + edge;
    }
    return sum;
}

template <typename SIZES_, typename TAGS_, typename G_>
static void pyroair_k_smooth(SIZES_ sizes, TAGS_ tags, G_ g, uint l, bool open, uint from, uint index_) {
    uint nx = sizes[l * 4u];
    uint ny = sizes[l * 4u + 1u];
    uint nz = sizes[l * 4u + 2u];
    uint at = sizes[l * 4u + 3u];
    uint total = sizes[16u];
    uint p = from * total;
    uint q = (1u - from) * total;
    uint rhs = 2u * total;
    uint plane = nx * ny;
    uint at_ = index_;
    uint x = at_ % (nx);
    at_ = at_ / (nx);
    uint y = at_ % (ny);
    at_ = at_ / (ny);
    uint z = at_;
    uint row = at + (z * ny + y) * nx;
    bool inner = ((y > 0u && y + 1u < ny) && z > 0u) && z + 1u < nz;
    uint i = row + x;
    if (tags[i] > 0u) {
        g[q + i] = 0.0f;
    } else {
        float v = g[p + i];
        bool clear = (inner && x > 0u) && x + 1u < nx;
        if (clear) {
            clear = tags[i - 1u] + tags[i + 1u] + tags[i - nx] + tags[i + nx] + tags[i - plane] + tags[i + plane] == 0u;
        }
        float sum = 0.0f;
        if (clear) {
            sum = g[p + i - 1u] + g[p + i + 1u] + g[p + i - nx] + g[p + i + nx] + g[p + i - plane] + g[p + i + plane];
        } else {
            sum = pyroair_around(g, p, tags, nx, ny, nz, at, x, y, z, open);
        }
        g[q + i] = v + ((sum - g[rhs + i]) * 0.16666666666666666f - v) * pyroair_DAMP;
    }
}

template <typename SIZES_, typename TAGS_, typename G_>
static void pyroair_k_restrict(SIZES_ sizes, TAGS_ tags, G_ g, uint l, bool open, uint index_) {
    uint fx = sizes[l * 4u];
    uint fy = sizes[l * 4u + 1u];
    uint fz = sizes[l * 4u + 2u];
    uint at = sizes[l * 4u + 3u];
    uint nx = sizes[l * 4u + 4u];
    uint ny = sizes[l * 4u + 5u];
    uint to = sizes[l * 4u + 7u];
    uint total = sizes[16u];
    uint at_ = index_;
    uint x = at_ % (nx);
    at_ = at_ / (nx);
    uint y = at_ % (ny);
    at_ = at_ / (ny);
    uint z = at_;
    float sum = 0.0f;
    float count = 0.0f;
    for (uint k = 0u; k < 8u; k++) {
        uint a = x * 2u + (k & 1u);
        uint b = y * 2u + ((k >> 1u) & 1u);
        uint c = z * 2u + (k >> 2u);
        if ((a < fx && b < fy) && c < fz) {
            uint i = at + (c * fy + b) * fx + a;
            if (tags[i] == 0u) {
                sum = sum + g[2u * total + i] - (pyroair_around(g, 0u, tags, fx, fy, fz, at, a, b, c, open) - 6.0f * g[i]);
                count = count + 1.0f;
            }
        }
    }
    uint i = to + (z * ny + y) * nx + x;
    g[2u * total + i] = 0.0f;
    if (count > 0.0f) {
        g[2u * total + i] = 4.0f * sum / count;
    }
    g[i] = 0.0f;
}

template <typename SIZES_, typename TAGS_, typename G_>
static void pyroair_k_prolong(SIZES_ sizes, TAGS_ tags, G_ g, uint l, uint index_) {
    uint nx = sizes[l * 4u];
    uint ny = sizes[l * 4u + 1u];
    uint nz = sizes[l * 4u + 2u];
    uint at = sizes[l * 4u + 3u];
    uint cx = sizes[l * 4u + 4u];
    uint cy = sizes[l * 4u + 5u];
    uint cz = sizes[l * 4u + 6u];
    uint from = sizes[l * 4u + 7u];
    uint total = sizes[16u];
    uint s[pyroflame_STENCIL] = {};
    float sx = float(cx) / float(nx);
    float sy = float(cy) / float(ny);
    float sz = float(cz) / float(nz);
    uint at_ = index_;
    uint x = at_ % (nx);
    at_ = at_ / (nx);
    uint y = at_ % (ny);
    at_ = at_ / (ny);
    uint z = at_;
    uint i = at + (z * ny + y) * nx + x;
    if (tags[i] > 0u) {
        g[total + i] = 0.0f;
    } else {
        pyroflame_aim(cx, cy, cz, (float(x) + 0.5f) * sx - 0.5f, (float(y) + 0.5f) * sy - 0.5f, (float(z) + 0.5f) * sz - 0.5f, s);
        uint a = from + s[0u];
        uint b = a + s[3u];
        uint dx = s[1u];
        uint dy = s[2u];
        g[total + i] = g[i] + real_of(s[4u]) * g[a] + real_of(s[5u]) * g[a + dx] + real_of(s[6u]) * g[a + dy] + real_of(s[7u]) * g[a + dy + dx] + real_of(s[8u]) * g[b] + real_of(s[9u]) * g[b + dx] + real_of(s[10u]) * g[b + dy] + real_of(s[11u]) * g[b + dy + dx];
    }
}

template <typename F_, typename SOLID_, typename G_>
static void pyroair_k_ends(F_ f, SOLID_ solid, G_ g, uint from, uint to, uint index_) {
    uint nx = f[pyrofire_NX];
    uint ny = f[pyrofire_NY];
    uint nz = f[pyrofire_NZ];
    uint plane = nx * ny;
    uint flags = f[pyrofire_FLAGS];
    bool open = (flags & pyro_openBounds) > 0u;
    bool capped = (flags & (pyro_advectReflect | pyro_combustion)) > 0u;
    uint at_ = index_;
    uint x = at_ % (nx);
    at_ = at_ / (nx);
    uint y = at_ % (ny);
    at_ = at_ / (ny);
    uint z = at_;
    uint i = (z * ny + y) * nx + x;
    float3 v = vec_load(f, from + i * 4u);
    if (solid[i] > 0u) {
        vec_store(f, to + i * 4u, v);
        f[to + i * 4u + 3u] = 0u;
    } else {
        float own = g[i];
        float edge = own;
        if (open) {
            edge = 0.0f;
        }
        float l = edge;
        float r = edge;
        float d = own;
        float u = edge;
        float h = edge;
        float t = edge;
        if (x > 0u) {
            if (solid[i - 1u] > 0u) {
                l = own;
            } else {
                l = g[i - 1u];
            }
        }
        if (x + 1u < nx) {
            if (solid[i + 1u] > 0u) {
                r = own;
            } else {
                r = g[i + 1u];
            }
        }
        if (y > 0u) {
            if (solid[i - nx] > 0u) {
                d = own;
            } else {
                d = g[i - nx];
            }
        }
        if (y + 1u < ny) {
            if (solid[i + nx] > 0u) {
                u = own;
            } else {
                u = g[i + nx];
            }
        }
        if (z > 0u) {
            if (solid[i - plane] > 0u) {
                h = own;
            } else {
                h = g[i - plane];
            }
        }
        if (z + 1u < nz) {
            if (solid[i + plane] > 0u) {
                t = own;
            } else {
                t = g[i + plane];
            }
        }
        vec_store(f, to + i * 4u, pyroair_fence(float3(v.x - 0.5f * (r - l), v.y - 0.5f * (u - d), v.z - 0.5f * (t - h)), x, y, z, f, capped));
        f[to + i * 4u + 3u] = f[from + i * 4u + 3u];
    }
}

template <typename F_>
static void pyroair_k_collect(F_ f, uint tick, uint index_) {
    uint nx = f[pyrofire_NX];
    uint ny = f[pyrofire_NY];
    uint nz = f[pyrofire_NZ];
    uint n = f[pyrofire_CELLS];
    uint a = f[pyrofire_STATES + (tick - 1u & 1u)];
    uint b = f[pyrofire_STATES + (tick & 1u)];
    uint guess = f[pyrofire_SCRATCH] + n * pyrofire_GUESS;
    uint mixed = f[pyrofire_SCRATCH] + n * pyrofire_MIXED;
    uint gas = b + n * pyrofire_GAS;
    uint old = tick - 1u & 1u;
    uint phase = tick % 24u;
    float3 k = pyroair_stride(f, 1.0f);
    uint s[pyroflame_STENCIL] = {};
    uint o[4u] = {};
    uint at_ = index_;
    uint x = at_ % (nx);
    at_ = at_ / (nx);
    uint y = at_ % (ny);
    at_ = at_ / (ny);
    uint z = at_;
    uint i = (z * ny + y) * nx + x;
    float3 c = pyroair_donor(f, a, i, float3(float(x), float(y), float(z)), k, s, o);
    pyroflame_aim(nx, ny, nz, c.x, c.y, c.z, s);
    for (uint m = 0u; m < 4u; m++) {
        uint at = pyroair_field(f, pyroair_GAS_GAIN + m * 8u);
        for (uint j = 0u; j < 4u; j++) {
            o[j] = 0u;
        }
        if (phase != (m & 1u) * 12u) {
            pyroair_take(f, at + old * 4u * n, 4u, 4u, s, o, 0u);
        }
        uint to = at + (tick & 1u) * 4u * n + i * 4u;
        for (uint j = 0u; j < 4u; j++) {
            float more = real_of(f[gas + i * 4u + j]) - real_of(f[mixed + i * 4u + j]);
            if (m > 1u) {
                more = real_of(f[b + i * 4u + j]) - real_of(f[guess + i * 4u + j]);
            }
            f[to + j] = word_of(real_of(o[j]) + more);
        }
    }
}

template <typename F_, typename S_>
static float pyroflame_one(F_ f, uint at, uint size, S_ s) {
    uint i = at + s[pyroflame_CELL] * size;
    uint dx = s[pyroflame_STEP_X] * size;
    uint dy = s[pyroflame_STEP_Y] * size;
    uint j = i + s[pyroflame_STEP_Z] * size;
    float low = real_of(s[4u]) * real_of(f[i]) + real_of(s[5u]) * real_of(f[i + dx]) + real_of(s[6u]) * real_of(f[i + dy]) + real_of(s[7u]) * real_of(f[i + dy + dx]);
    return low + real_of(s[8u]) * real_of(f[j]) + real_of(s[9u]) * real_of(f[j + dx]) + real_of(s[10u]) * real_of(f[j + dy]) + real_of(s[11u]) * real_of(f[j + dy + dx]);
}

template <typename F_, typename S_, typename OUT_>
far_call static void pyroflame_tween(F_ f, uint a, uint b, uint size, uint count, float t, S_ s, OUT_ out, uint to) {
    for (uint k = 0u, k_end = count; k < k_end; k++) {
        float x = pyroflame_one(f, a + k, size, s);
        out[to + k] = word_of(x + (pyroflame_one(f, b + k, size, s) - x) * t);
    }
}

static float pyroflame_fraction(float x) {
    return x - num_floor(x);
}

template <typename F_>
static float pyroflame_vent(F_ f, float3 p, float3 uv, float elapsed) {
    float drag = 0.216f;
    float3 v0 = pyrofire_vector3(f, pyro_VELOCITY);
    float speed = sqrt(v0.x * v0.x + v0.z * v0.z);
    if (!(speed > 0.0f)) {
        return 0.0f;
    }
    float rise = v0.y;
    float slope = pyrofire_get(f, pyro_TRAIL_SLOPE);
    float height = pyrofire_get(f, pyro_HEIGHT);
    float last = pyrofire_get(f, pyro_TRAIL_LAST);
    float r = pyrofire_get(f, pyro_TRAIL_RADIUS);
    float rough = pyrofire_get(f, pyro_TURBULENCE);
    float ax = v0.x / speed;
    float az = v0.z / speed;
    float qx = p.x * ax + p.z * az;
    float qy = p.y;
    float kx = speed;
    float ky = 0.0f - (rise + speed * slope);
    float lateral = p.z * ax - p.x * az;
    float life = (height - drag * ky) / rise;
    if (qx < 0.0f || qy > height || elapsed > life + last) {
        return 0.0f;
    }
    float age = num_clamp((qy - qx * ky / speed) / rise, 0.0f, life);
    float vx = 0.0f;
    float vy = 0.0f;
    float ex = 0.0f;
    float ey = 0.0f;
    for (uint j = 0u; j < 3u; j++) {
        float e = num_exp(0.0f - age / drag);
        vx = kx * e;
        vy = ky * e + rise;
        ex = qx - kx * drag * (1.0f - e);
        ey = qy - ky * drag * (1.0f - e) - rise * age;
        if (j < 2u) {
            age = num_clamp(age + (ex * vx + ey * vy) / (vx * vx + vy * vy), 0.0f, life);
        }
    }
    float born = elapsed - age;
    if (age <= 0.0f || age >= life || born < -0.27f || born > last) {
        return 0.0f;
    }
    float z = age / life;
    float lifted = 1.0f - num_exp(0.0f - age / drag);
    float opening = num_clamp01(born / last);
    float blow = num_exp(-8.9f * opening);
    float echo = num_exp(-136.0f * (opening - 0.364f) * (opening - 0.364f));
    float pressure = (0.39f + 0.67f * blow + 0.428f * echo) * (1.0f - pyronoise_smooth(0.64f, 1.0f, opening));
    float w = r * (0.82f + 1.56f * lifted + 4.54f * z) * (0.892f + 0.27f * pressure);
    float length = sqrt(vx * vx + vy * vy);
    float x = (ey * vx - ex * vy) / length / w;
    float y = lateral / w;
    if (x * x + y * y > 19.0f) {
        return 0.0f;
    }
    float seed = pyroflame_fraction(float(f[pyrofire_PLUME + pyro_SEED]) * 0.618034f);
    float sweep = num_tau() * seed + 5.71f * age - 1.897f * elapsed;
    float swirl = lifted * rough;
    float nose = born * length / w;
    float head = num_exp(-0.49f * (nose - 0.87f) * (nose - 0.87f));
    x = x - swirl * (0.73f * num_sin(sweep + 0.77f * num_sin(age * 7.2f)) - 0.69f * head);
    y = y - swirl * (0.51f * num_cos(0.73f * sweep + 4.6f * born) + 0.34f * num_sin(2.31f * sweep));
    float a = swirl * (0.94f * sweep + 3.57f * num_exp(-0.71f * (x * x + y * y)));
    float ca = num_cos(a);
    float sa = num_sin(a);
    float yx = x * ca + y * sa;
    float yy = y * ca - x * sa;
    float o = seed * 37.83f;
    float mx = 0.81f * yx + o;
    float my = 0.81f * yy + o;
    float mz = 3.71f * born + 0.39f * age + o;
    float wx = pyronoise_noise(mx, my, mz) - 0.5f;
    float wy = pyronoise_noise(mz + 47.3f, mx + 47.3f, my + 47.3f) - 0.5f;
    float wz = pyronoise_noise(my + 13.7f, mz + 13.7f, mx + 13.7f) - 0.5f;
    mx = mx + 1.12f * swirl * wx;
    my = my + 1.12f * swirl * wy;
    mz = mz + 1.12f * swirl * wz;
    float roll = pyronoise_noise(mx * 1.41f, my * 1.41f, mz * 1.41f) - 0.5f;
    o = 1.54f * roll;
    float lace = pyronoise_noise(mz * 3.27f + o, mx * 3.27f + o, my * 3.27f + o) - 0.5f;
    o = 1.43f * lace;
    float grain = pyronoise_noise(my * 6.95f + o, mz * 6.95f + o, mx * 6.95f + o) - 0.5f;
    yx = yx + swirl * (1.42f * wx + 0.39f * lace);
    yy = yy + swirl * (1.42f * wy + 0.39f * roll);
    float r2 = yx * yx + yy * yy;
    float radius = sqrt(r2);
    float core = num_exp(-1.18f * r2);
    float rim = num_exp(-8.4f * (radius - 0.94f) * (radius - 0.94f));
    float knots = 1.14f * roll + 0.72f * lace + 0.36f * grain;
    float fog = core * (1.0f + 0.67f * knots) + rim * (0.78f * head + 0.21f * swirl);
    float fray = pyronoise_smooth(-0.366f, 0.165f, knots + 0.31f - 0.38f * radius);
    float mist = fog * (1.0f + (0.126f + 1.17f * fray - 1.0f) * swirl);
    float dose = pyronoise_smooth(-0.62f, 0.66f, nose + 0.59f * wz) * pyronoise_smooth(0.0f, 0.026f, elapsed);
    float edge = num_min(num_min(num_min(uv.x, 1.0f - uv.x), num_min(uv.y, 1.0f - uv.y)), num_min(uv.z, 1.0f - uv.z));
    float fade = pyronoise_smooth(0.0f, 0.89f * r, qx) * (1.0f - pyronoise_smooth(0.57f, 1.0f, z)) * pyronoise_smooth(0.0f, 0.111f, edge);
    return pyrofire_get(f, pyro_TRAIL_EXTINCTION) * pressure * dose * fade * mist * num_pow(r / w, 0.72f);
}

template <typename F_>
far_call static float pyroflame_trail(F_ f, float cx, float cy, float cz, float time) {
    float extinction = pyrofire_get(f, pyro_TRAIL_EXTINCTION);
    float elapsed = time - pyrofire_get(f, pyro_TRAIL_START);
    float last = pyrofire_get(f, pyro_TRAIL_LAST);
    float thin = pyrofire_get(f, pyro_TRAIL_RADIUS);
    if (!(extinction > 0.0f) || !(elapsed > 0.0f) || !(last > 0.0f) || !(thin > 0.0f)) {
        return 0.0f;
    }
    float3 pitch = vec_load(f, pyrofire_PITCH);
    float3 p = vec_sub(vec_add(vec_load(f, pyrofire_LOW), vec_scale(float3(cx, cy, cz), pitch)), pyrofire_vector3(f, pyro_BASE));
    if (pyrofire_get(f, pyro_TRAIL_SLOPE) > 0.0f) {
        return pyroflame_vent(f, p, float3(cx / float(f[pyrofire_NX]), cy / float(f[pyrofire_NY]), cz / float(f[pyrofire_NZ])), elapsed);
    }
    float h = pyrofire_get(f, pyro_HEIGHT);
    float z = p.y / h;
    if (z <= 0.0f || z >= 1.0f) {
        return 0.0f;
    }
    float3 v = pyrofire_vector3(f, pyro_VELOCITY);
    float travel = z * (1.0f + 0.33f * z) * h / v.y;
    float born = (elapsed - travel) / last;
    if (born <= 0.0f || born >= 1.0f) {
        return 0.0f;
    }
    float x = p.x - travel * v.x;
    float y = p.z - travel * v.z;
    float bend = h * (0.037f + 0.134f * z) * pyronoise_smooth(0.0f, 0.22f, z);
    float breadth = thin * (1.07f + 2.91f * z + 4.19f * z * z);
    float far = bend + 3.5f * breadth;
    if (x * x + y * y > far * far) {
        return 0.0f;
    }
    float up = elapsed * v.y / h;
    float seed = pyroflame_fraction(0.618034f * float(f[pyrofire_PLUME + pyro_SEED]));
    float px = 4.2f * seed;
    float py = 3.76f * z - 0.92f * up;
    float pz = 1.17f * z;
    float drift = pyronoise_noise(px, py, pz) - 0.5f;
    float tangle = pyronoise_noise(pz * 3.12f + drift, px * 3.12f + drift, py * 3.12f + drift) - 0.5f;
    float phase = 8.63f * z * (1.0f + 0.253f * z) - 2.019f * up + 2.77f + num_tau() * seed + 1.29f * drift + 0.417f * tangle;
    x = x - bend * num_sin(phase + 0.29f * num_sin(1.86f * phase + 0.52f));
    y = y - bend * 0.48f * num_cos(0.91f * phase);
    float r2 = (x * x + y * y) / (breadth * breadth);
    if (r2 > 10.0f) {
        return 0.0f;
    }
    float roll = pyronoise_smooth(0.08f, 0.85f, z) * (4.71f + 1.21f * num_sin(phase * 0.71f));
    float angle = 0.784f * phase + roll * num_exp(-0.69f * r2);
    float ca = num_cos(angle);
    float sa = num_sin(angle);
    float mx = x / thin;
    float my = y / thin;
    float mz = (elapsed - travel) * v.y / thin;
    float billow = pyronoise_noise(0.203f * mx, 0.203f * my, 0.203f * mz) - 0.5f;
    float o = 1.64f * billow;
    float fine = pyronoise_noise(0.511f * mx + o, 0.511f * my + o, 0.511f * mz + o) - 0.5f;
    float along = (ca * x + sa * y) / breadth;
    float across = (ca * y - sa * x) / thin;
    float curve = 0.47f * num_sin(phase + 2.64f * along) + (0.48f + 1.83f * z) * billow + 0.62f * z * fine;
    float fold = (across - curve) / (0.534f + 0.301f * z);
    float split = pyronoise_smooth(0.17f, 0.62f, z);
    float wisp = (across + curve - 2.37f * split) / 0.73f;
    float sheets = num_exp(0.0f - along * along) * (num_exp(0.0f - fold * fold) + 0.47f * split * num_exp(0.0f - wisp * wisp));
    float dose = pyronoise_smooth(0.0f, 0.18f, born) * (1.0f - pyronoise_smooth(0.48f, 1.0f, born));
    float fade = pyronoise_smooth(0.0f, 0.024f, z) * (1.0f - pyronoise_smooth(0.59f, 1.0f, z));
    return extinction * dose * fade * (sheets + 0.063f * num_exp(-0.52f * r2)) * num_clamp01(0.82f + 0.65f * billow + 0.58f * fine);
}

template <typename OUT_>
static void pyroflame_pattern(float x, float y, float z, float share, OUT_ out, uint at) {
    float dx = pyronoise_noise(0.179f * x, 0.179f * y, 0.179f * z) - 0.5f;
    float dy = pyronoise_noise(0.203f * y + 27.31f, 0.203f * z + 27.31f, 0.203f * x + 27.31f) - 0.5f;
    float dz = pyronoise_noise(0.173f * z + 1.113f, 0.173f * x + 1.113f, 0.173f * y + 1.113f) - 0.5f;
    float e = pyronoise_noise(0.478f * x + 2.3f * dx, 0.478f * y + 2.3f * dy, 0.478f * z + 2.3f * dz) - 0.5f;
    out[at] = word_of(real_of(out[at]) + share * dx);
    out[at + 1u] = word_of(real_of(out[at + 1u]) + share * dy);
    out[at + 2u] = word_of(real_of(out[at + 2u]) + share * dz);
    out[at + 3u] = word_of(real_of(out[at + 3u]) + share * e);
}

static float3 pyroflame_carbon(float t) {
    float x = 1.0f / (1190.0f + 1120.0f * t);
    float red = num_exp(23587.0f * (1.0f / 2310.0f - x));
    return float3(red, red * 2.024f * num_exp(-3757.0f * x), red * 4.12f * num_exp(-9320.0f * x));
}

static float pyroflame_noiseAt(float x, float y, float z, float scale, float ox, float oy, float oz) {
    return pyronoise_noise(x * scale + ox, y * scale + oy, z * scale + oz);
}

template <typename F_, typename S_>
far_call static float pyroflame_release(F_ f, pyroflame_Instant now, float x, float y, float z, S_ s) {
    uint n = f[pyrofire_CELLS];
    pyroflame_aim(f[pyrofire_NX], f[pyrofire_NY], f[pyrofire_NZ], x, y, z, s);
    float a = pyroflame_one(f, now.before + n * pyrofire_GAS + 2u, 4u, s);
    return a + (pyroflame_one(f, now.now + n * pyrofire_GAS + 2u, 4u, s) - a) * now.blend;
}

template <typename F_, typename W_, typename S_>
static void pyroflame_sheet(F_ f, pyroflame_Instant now, float3 pos, float3 a, float3 b, float mix, W_ w, S_ s) {
    float e = real_of(w[pyroflame_PATTERN + 3u]);
    float lx = real_of(w[pyroflame_PATTERN]) * 1.84f + 0.77f * e;
    float ly = real_of(w[pyroflame_PATTERN + 1u]) * 1.84f + 0.77f * e;
    float lz = real_of(w[pyroflame_PATTERN + 2u]) * 1.84f + 0.77f * e;
    float ridge = num_mix(pyroflame_noiseAt(b.x, b.y, b.z, 0.089f, lx, ly, lz), pyroflame_noiseAt(a.x, a.y, a.z, 0.089f, lx, ly, lz), mix) - 0.5f;
    float k = 1.811f;
    float fine = num_mix(pyroflame_noiseAt(b.x, b.y, b.z, 0.411f, k * lx, k * ly, k * lz), pyroflame_noiseAt(a.x, a.y, a.z, 0.411f, k * lx, k * ly, k * lz), mix) - 0.5f;
    k = 2.433f;
    float n = num_mix(pyroflame_noiseAt(b.x, b.y, b.z, 0.262f, k * lx, k * ly, k * lz), pyroflame_noiseAt(a.x, a.y, a.z, 0.262f, k * lx, k * ly, k * lz), mix) - 0.5f;
    float fold = ridge * 1.09f + e * 0.923f + fine * 0.718f + 0.511f * n;
    float gx = real_of(w[pyroflame_WARPED]);
    float gy = real_of(w[pyroflame_WARPED + 1u]);
    float gz = real_of(w[pyroflame_WARPED + 2u]);
    float gw = real_of(w[pyroflame_WARPED + 3u]);
    float raw = real_of(w[pyroflame_RAW + 2u]);
    float heat = real_of(w[pyroflame_HEAT]);
    float heat0 = real_of(w[pyroflame_HEAT0]);
    float soot = pyrofire_get(f, pyro_SOOT);
    float mixture = gz + 0.312f * gx - 0.579f * gw + fold * 0.32f + 0.129f * n;
    float t = (mixture - 0.321f) * 13.37f;
    float surface = num_exp(0.0f - t * t) * pyronoise_smooth(0.033f, 0.169f, gz);
    float exposed = pyronoise_smooth(-0.28f, 0.261f, fold);
    float intensity = num_clamp01(0.122f + 0.361f * heat + 0.385f * gz + 0.361f * fold);
    float veil = num_clamp01(gz * 2.186f);
    veil = veil * veil;
    float layer = (0.027f + 0.189f * exposed) * raw * raw + surface * (0.082f + 6.485f * exposed);
    float hot = pyronoise_smooth(0.075f, 0.371f, gz + 0.131f * heat);
    float3 burn = vec_mul(pyroflame_carbon(0.344f + 0.656f * intensity), layer * hot);
    t = 0.0131f * veil * exposed * hot;
    burn = vec_add(burn, float3(t, t * 0.265f, t * 0.021f));
    float smoke = gy * soot * (1.618f + (0.592f - 1.618f) * exposed);
    if (f[pyrofire_JETS] > 0u) {
        float ex = pyroflame_release(f, now, pos.x + 0.5f, pos.y, pos.z, s) - pyroflame_release(f, now, pos.x - 0.5f, pos.y, pos.z, s);
        float ey = pyroflame_release(f, now, pos.x, pos.y + 0.5f, pos.z, s) - pyroflame_release(f, now, pos.x, pos.y - 0.5f, pos.z, s);
        float ez = pyroflame_release(f, now, pos.x, pos.y, pos.z + 0.5f, s) - pyroflame_release(f, now, pos.x, pos.y, pos.z - 0.5f, s);
        float vapor = real_of(w[pyroflame_RAW]);
        float ash = real_of(w[pyroflame_RAW + 1u]);
        float used = real_of(w[pyroflame_RAW + 3u]);
        float oxygen = 1.0f - num_clamp01(used);
        float grade = pyronoise_smooth(0.045f, 0.273f, sqrt(ex * ex + ey * ey + ez * ez));
        float contact = 1.0f - pyronoise_smooth(0.043f, 0.155f, now.time);
        exposed = pyronoise_smooth(-0.259f, 0.241f, fold);
        float rich = num_clamp01(1.38f * vapor + 0.46f * used);
        float seam = raw + 0.265f * vapor - 0.52f * used - 0.51f + 0.197f * fold + 0.092f * n;
        float film = num_exp(-116.0f * seam * seam) * (0.241f + 0.921f * grade);
        float fresh = pyronoise_smooth(0.113f, 0.491f, raw) * pyronoise_smooth(0.069f, 0.355f, heat0);
        float quench = 1.0f - pyronoise_smooth(0.311f, 0.782f, ash * (1.081f - 0.604f * exposed));
        float coat = grade * raw * oxygen * (1.0f - 0.65f * rich);
        float tracer = (0.12f + 3.38f * exposed) * film + coat * (0.167f + 0.541f * exposed);
        float mist = (0.029f + 0.119f * exposed) * raw * (1.0f - 0.893f * rich);
        intensity = num_clamp01(0.589f + 0.19f * heat0 + 0.143f * raw + 0.266f * fold + 0.108f * ridge + 0.129f * contact);
        float x = 1.0f / (1170.0f + 1775.0f * intensity);
        float red = num_exp(23587.0f * (1.0f / 2945.0f - x)) * (tracer + mist) * fresh * (0.278f + 0.722f * raw) * quench * (0.974f + 4.097f * contact);
        burn = float3(red, red * 2.024f * num_exp(-3757.0f * x), red * 4.12f * num_exp(-9320.0f * x));
        burn = vec_add(burn, vec_mul(pyroflame_carbon(0.83f), fresh * raw * 0.017f * exposed));
        smoke = (ash + (gy - ash) * 0.414f) * soot * (1.621f + (0.647f - 1.621f) * exposed) + (1.64f - 0.861f * contact) * raw * rich;
        surface = film * fresh;
    }
    float share = pyrofire_get(f, pyro_BREAKUP);
    vec_store(w, pyroflame_LIGHT, vec_mix(vec_load(w, pyroflame_LIGHT), vec_scale(pyrofire_vector3(f, pyro_RADIANCE), burn), share));
    w[pyroflame_LIGHT + 3u] = word_of(num_mix(real_of(w[pyroflame_LIGHT + 3u]), smoke + 0.721f * surface, share));
}

template <typename F_, typename G_>
static void pyroflame_k_flame(F_ f, G_ g, float age, uint index_) {
    pyroflame_Instant now = pyroflame_instant(f, age);
    uint nx = f[pyrofire_NX];
    uint ny = f[pyrofire_NY];
    uint nz = f[pyrofire_NZ];
    uint n = f[pyrofire_CELLS];
    float t = now.blend;
    float w = 0.5f - 0.5f * num_cos(now.time * float(f[pyrofire_HZ]) * (num_tau() / 24.0f));
    float ta = t;
    if ((now.step % 24u == 0u) && t < 1.0f) {
        ta = 0.0f;
    }
    float tb = t;
    if ((now.step % 24u == 12u) && t < 1.0f) {
        tb = 0.0f;
    }
    float3 pitch = vec_load(f, pyrofire_PITCH);
    float3 low = vec_load(f, pyrofire_LOW);
    float scale = 1.0f / pitch.y;
    float shift = 0.267f * float(f[pyrofire_PLUME + pyro_SEED] % 257u);
    float rough = pyrofire_get(f, pyro_TURBULENCE);
    float soot = pyrofire_get(f, pyro_SOOT);
    bool torn = pyrofire_get(f, pyro_BREAKUP) > 0.0f;
    float3 radiance = pyrofire_vector3(f, pyro_RADIANCE);
    bool threads = pyrofire_get(f, pyro_TRAIL_EXTINCTION) > 0.0f;
    uint s[pyroflame_STENCIL] = {};
    uint o[pyroflame_WORK] = {};
    uint at_ = index_;
    uint x = at_ % (nx * 2u);
    at_ = at_ / (nx * 2u);
    uint y = at_ % (ny * 2u);
    at_ = at_ / (ny * 2u);
    uint z = at_;
    uint at = pyroflame_HEAD + ((z * 2u * ny + y) * 2u * nx + x) * 4u;
    float px = float(x) * 0.5f - 0.25f;
    float py = float(y) * 0.5f - 0.25f;
    float pz = float(z) * 0.5f - 0.25f;
    pyroflame_aim(nx, ny, nz, px, py, pz, s);
    pyroflame_tween(f, now.before + n * pyrofire_GAS, now.now + n * pyrofire_GAS, 4u, 4u, t, s, o, pyroflame_RAW);
    float thread_ = 0.0f;
    if (threads) {
        thread_ = pyroflame_trail(f, px + 0.5f, py + 0.5f, pz + 0.5f, now.time);
    }
    if (real_of(o[pyroflame_RAW + 1u]) + real_of(o[pyroflame_RAW + 2u]) < 0.00012f) {
        g[at + 3u] = word_of(num_min(thread_, 65000.0f));
    } else {
        pyroflame_tween(f, now.before + 3u, now.now + 3u, 4u, 1u, t, s, o, pyroflame_HEAT0);
        pyroflame_tween(f, now.before + n * pyrofire_MAP, now.now + n * pyrofire_MAP, 3u, 3u, ta, s, o, pyroflame_REST);
        pyroflame_tween(f, now.before + n * pyrofire_MAP2, now.now + n * pyrofire_MAP2, 3u, 3u, tb, s, o, pyroflame_REST2);
        float3 p = float3((low.x + (px + 0.5f) * pitch.x) * scale + shift, (low.y + (py + 0.5f) * pitch.y) * scale + shift, (low.z + (pz + 0.5f) * pitch.z) * scale + shift);
        float3 a = vec_add(p, vec_mul(vec_load(o, pyroflame_REST), scale));
        float3 b = vec_add(p, vec_mul(vec_load(o, pyroflame_REST2), scale));
        b = float3(b.x + 29.375f, b.y + 29.375f, b.z + 29.375f);
        for (uint k = 0u; k < 4u; k++) {
            o[pyroflame_PATTERN + k] = 0u;
        }
        pyroflame_pattern(b.x, b.y, b.z, 1.0f - w, o, pyroflame_PATTERN);
        pyroflame_pattern(a.x, a.y, a.z, w, o, pyroflame_PATTERN);
        float e = real_of(o[pyroflame_PATTERN + 3u]);
        pyroflame_aim(nx, ny, nz, px + rough * (2.414f * real_of(o[pyroflame_PATTERN]) + 0.929f * e), py + rough * (2.414f * real_of(o[pyroflame_PATTERN + 1u]) + 0.929f * e), pz + rough * (2.414f * real_of(o[pyroflame_PATTERN + 2u]) + 0.929f * e), s);
        pyroflame_tween(f, now.before + n * pyrofire_GAS, now.now + n * pyrofire_GAS, 4u, 4u, t, s, o, pyroflame_WARPED);
        pyroflame_tween(f, now.before + 3u, now.now + 3u, 4u, 1u, t, s, o, pyroflame_HEAT);
        for (uint k = 0u; k < 4u; k++) {
            float r = real_of(o[pyroflame_RAW + k]);
            o[pyroflame_WARPED + k] = word_of(r + (real_of(o[pyroflame_WARPED + k]) - r) * 0.896f);
        }
        float raw = real_of(o[pyroflame_RAW + 2u]);
        float gx = real_of(o[pyroflame_WARPED]);
        float gz = real_of(o[pyroflame_WARPED + 2u]);
        float3 glow = vec_mul(pyroflame_carbon(num_clamp01(0.306f + 0.396f * real_of(o[pyroflame_HEAT0]) + 0.226f * raw)), 2.47f * raw * raw);
        float phi = 2.0f * num_clamp01(0.894f * gx + 0.428f * real_of(o[pyroflame_WARPED + 3u]) + 0.421f * gz + 0.248f * rough * e) - 1.0f;
        float reaction = gz * (1.0f - phi * phi) * (1.0f - phi * phi);
        float flame = pyronoise_smooth(0.051f, 0.427f, reaction) * (0.194f + 1.16f * reaction);
        float theta = num_clamp01(0.223f + 0.412f * real_of(o[pyroflame_HEAT]) + 0.302f * gz + 0.271f * rough * e);
        vec_store(o, pyroflame_LIGHT, vec_scale(radiance, vec_add(vec_mul(pyroflame_carbon(theta), 14.9f * flame), glow)));
        o[pyroflame_LIGHT + 3u] = word_of(real_of(o[pyroflame_WARPED + 1u]) * soot + 0.748f * flame);
        if (torn) {
            pyroflame_sheet(f, now, float3(px, py, pz), a, b, w, o, s);
        }
        for (uint k = 0u; k < 3u; k++) {
            g[at + k] = word_of(num_min(real_of(o[pyroflame_LIGHT + k]), 65000.0f));
        }
        g[at + 3u] = word_of(num_min(65000.0f, real_of(o[pyroflame_LIGHT + 3u]) + thread_));
    }
}

template <typename F_, typename S_>
far_call static float pyroflame_shadow(F_ f, uint smoke, float3 p, float3 d, float far, S_ s) {
    float3 pitch = vec_load(f, pyrofire_PITCH);
    float sx = d.x / pitch.x / 7.0f;
    float sy = d.y / pitch.y / 7.0f;
    float sz = d.z / pitch.z / 7.0f;
    float ex = float(f[pyrofire_NX]) - 0.5f;
    float ey = float(f[pyrofire_NY]) - 0.5f;
    float ez = float(f[pyrofire_NZ]) - 0.5f;
    float amount = 0.0f;
    for (uint j = 0u; j < 7u; j++) {
        float k = float(j) + 0.5f;
        float x = p.x + sx * k;
        float y = p.y + sy * k;
        float z = p.z + sz * k;
        if (((((x > -0.5f && y > -0.5f) && z > -0.5f) && x < ex) && y < ey) && z < ez) {
            pyroflame_aim(f[pyrofire_NX], f[pyrofire_NY], f[pyrofire_NZ], x, y, z, s);
            amount = amount + pyroflame_one(f, smoke, 4u, s);
        }
    }
    return num_exp(0.0f - amount * pyrofire_get(f, pyro_SOOT) * pyrofire_art(f, pyrofire_SHADOW) / 7.0f * far);
}

template <typename F_, typename CLOSE_, typename S_>
static float pyroflame_through(F_ f, CLOSE_ close, float3 p, float3 d, S_ s) {
    float far = vec_length(d);
    float stop = num_min(far, 19.0f * pyrofire_get(f, pyro_TRAIL_RADIUS));
    float3 pitch = vec_load(f, pyrofire_PITCH);
    float k = stop / num_max(0.0001f, far);
    float depth = 0.0f;
    for (uint i = 0u; i < 8u; i++) {
        float u = (float(i) + 0.5f) * 0.125f;
        float x = p.x + d.x * k / pitch.x * u * u + 0.5f;
        float y = p.y + d.y * k / pitch.y * u * u + 0.5f;
        float z = p.z + d.z * k / pitch.z * u * u + 0.5f;
        if (((((x > 0.0f && y > 0.0f) && z > 0.0f) && x < float(f[pyrofire_NX])) && y < float(f[pyrofire_NY])) && z < float(f[pyrofire_NZ])) {
            pyroflame_aim(close[0u], close[1u], close[2u], 2.0f * x - 0.5f, 2.0f * y - 0.5f, 2.0f * z - 0.5f, s);
            depth = depth + pyroflame_one(close, pyroflame_HEAD + 3u, 4u, s) * u * 0.25f;
        }
    }
    return num_exp(0.0f - depth * stop);
}

template <typename F_, typename CLOSE_, typename LAMPS_, typename G_, typename KEYS_, typename FIRES_>
static void pyroflame_k_scatter(F_ f, CLOSE_ close, LAMPS_ lamps, G_ g, KEYS_ keys, FIRES_ fires, float age, float3 sky, uint index_) {
    pyroflame_Instant now = pyroflame_instant(f, age);
    uint nx = f[pyrofire_NX];
    uint ny = f[pyrofire_NY];
    uint n = f[pyrofire_CELLS];
    float torn = pyrofire_get(f, pyro_BREAKUP);
    float soot = pyrofire_get(f, pyro_SOOT);
    float slope = pyrofire_get(f, pyro_TRAIL_SLOPE);
    bool threads = pyrofire_get(f, pyro_TRAIL_EXTINCTION) > 0.0f && now.time > pyrofire_get(f, pyro_TRAIL_START);
    float strength = 0.0194f + (0.0337f - 0.0194f) * torn;
    float round = 4.0f * num_pi();
    float fillShare = (0.109f + (0.035f - 0.109f) * torn) / round;
    float3 pale = float3(0.77f, 0.85f, 0.93f);
    if (slope > 0.0f) {
        pale = float3(0.96f, 0.97f, 0.98f);
    }
    pale = vec_mul(pale, 1.0f / (round * strength));
    float3 pitch = vec_load(f, pyrofire_PITCH);
    float3 low = vec_load(f, pyrofire_LOW);
    uint smoke = now.now + n * pyrofire_GAS + 1u;
    uint before = now.before + n * pyrofire_GAS + 1u;
    uint s[pyroflame_STENCIL] = {};
    uint at_ = index_;
    uint i = at_;
    uint at = pyroflame_HEAD + i * 4u;
    uint x = i % nx;
    uint y = i / nx % ny;
    uint z = i / (nx * ny);
    float a = real_of(f[before + i * 4u]);
    float fog = soot * (a + (real_of(f[smoke + i * 4u]) - a) * now.blend);
    if (f[pyrofire_FUEL] > 0u) {
        a = real_of(f[now.before + n * pyrofire_SKIN + i * 4u + 1u]);
        g[at + 3u] = word_of(a + (real_of(f[now.now + n * pyrofire_SKIN + i * 4u + 1u]) - a) * now.blend);
    }
    float3 q = float3(float(x), float(y), float(z));
    float ash = 0.0f;
    if (threads) {
        ash = pyroflame_trail(f, q.x + 0.5f, q.y + 0.5f, q.z + 0.5f, now.time);
    }
    if (fog + ash > 0.00035f) {
        float3 p = float3(low.x + (q.x + 0.5f) * pitch.x, low.y + (q.y + 0.5f) * pitch.y, low.z + (q.z + 0.5f) * pitch.z);
        float up = pitch.y * (float(ny) - q.y - 0.5f);
        float open = pyroflame_shadow(f, smoke, q, float3(0.0f, up, 0.0f), up, s);
        float3 sum = vec_mul(sky, num_mix(0.22f + 0.27f * open, 0.189f + 0.741f * open, torn));
        for (uint j = 0u, j_end = keys[8u]; j < j_end; j++) {
            uint o = keys[j] * light_size;
            float3 d = float3(real_of(lamps[o + light_centerAt]) - p.x, real_of(lamps[o + light_centerAt + 1u]) - p.y, real_of(lamps[o + light_centerAt + 2u]) - p.z);
            float d2 = vec_dot(d, d);
            float far = sqrt(num_max(d2, 1e-09f));
            float mu = 0.0f - (real_of(lamps[o + light_axisAt]) * d.x + real_of(lamps[o + light_axisAt + 1u]) * d.y + real_of(lamps[o + light_axisAt + 2u]) * d.z) / far;
            float inner = real_of(lamps[o + light_innerAt]);
            float outer = real_of(lamps[o + light_outerAt]);
            uint kind = lamps[o + light_kindAt];
            float beam = 1.0f;
            if (kind == 6u) {
                beam = 1.0f / (d2 + real_of(lamps[o + light_softAt]));
                if (outer >= 0.0f) {
                    beam = beam * pyronoise_smooth(outer, inner, mu);
                }
            } else {
                float area = real_of(lamps[o + light_areaAt]);
                if (kind == 4u) {
                    beam = num_max(mu, 0.0f) * pyronoise_smooth(outer, inner, mu);
                }
                beam = beam * area / (d2 + area);
            }
            beam = beam * real_of(lamps[o + light_scatterAt]) * strength;
            if (beam > 0.0f) {
                if (slope > 0.0f) {
                    beam = beam * pyroflame_through(f, close, q, d, s);
                } else {
                    beam = beam * pyroflame_shadow(f, smoke, q, d, sqrt(d2), s);
                }
                sum = vec_add(sum, vec_mul(float3(real_of(lamps[o + light_powerAt]), real_of(lamps[o + light_powerAt + 1u]), real_of(lamps[o + light_powerAt + 2u])), beam));
            }
        }
        for (uint j = 0u, j_end = keys[9u]; j < j_end; j++) {
            uint o = j * pyroflame_ROW;
            float3 d = float3(real_of(fires[o]) - p.x, real_of(fires[o + 1u]) - p.y, real_of(fires[o + 2u]) - p.z);
            float d2 = vec_dot(d, d);
            float k = fillShare * pyrofire_art(f, pyrofire_LIGHT_SCALE) * pyroflame_shadow(f, smoke, q, d, sqrt(d2), s) / (d2 + real_of(fires[o + 6u]) + 0.0051f);
            sum = vec_add(sum, vec_mul(float3(real_of(fires[o + 3u]), real_of(fires[o + 4u]), real_of(fires[o + 5u])), k));
        }
        g[at] = word_of(num_min(65000.0f, sum.x * (fog + ash * pale.x)));
        g[at + 1u] = word_of(num_min(65000.0f, sum.y * (fog + ash * pale.y)));
        g[at + 2u] = word_of(num_min(65000.0f, sum.z * (fog + ash * pale.z)));
    }
}

template <typename P_>
static float pyroflare_real(P_ p, uint at) {
    return real_of(p[at]);
}

template <typename P_, typename S_, typename O_>
far_call static void pyroflare_look(P_ p, uint which, uint size, uint count, float x, float y, float z, S_ s, O_ o, uint to) {
    pyroflame_aim(p[pyroflare_NX], p[pyroflare_NY], p[pyroflare_NZ], x, y, z, s);
    uint at = pyroflare_HEAD + p[pyroflare_NX] * p[pyroflare_NY] * p[pyroflare_NZ] * which;
    for (uint k = 0u, k_end = count; k < k_end; k++) {
        o[to + k] = word_of(pyroflame_one(p, at + k, size, s));
    }
}

template <typename P_, typename S_>
far_call static float pyroflare_smoke(P_ p, uint which, float x, float y, float z, S_ s) {
    pyroflame_aim(p[pyroflare_NX], p[pyroflare_NY], p[pyroflare_NZ], x, y, z, s);
    return pyroflame_one(p, pyroflare_HEAD + p[pyroflare_NX] * p[pyroflare_NY] * p[pyroflare_NZ] * which, 1u, s);
}

template <typename P_, typename S_, typename O_>
static float pyroflare_missing(P_ p, float x, float y, float z, S_ s, O_ o) {
    pyroflare_look(p, pyroflare_WIND, 4u, 3u, x, y, z, s, o, 0u);
    float3 here = vec_load(o, 0u);
    float3 sum = float3(0.0f, 0.0f, 0.0f);
    float shear = 0.0f;
    for (uint k = 0u; k < 3u; k++) {
        float a = 0.0f;
        float b = 0.0f;
        float c = 0.0f;
        if (k == 0u) {
            a = 1.0f;
        }
        if (k == 1u) {
            b = 1.0f;
        }
        if (k == 2u) {
            c = 1.0f;
        }
        pyroflare_look(p, pyroflare_WIND, 4u, 3u, x + a, y + b, z + c, s, o, 0u);
        pyroflare_look(p, pyroflare_WIND, 4u, 3u, x - a, y - b, z - c, s, o, 3u);
        float3 high = vec_load(o, 0u);
        float3 low = vec_load(o, 3u);
        sum = vec_add(sum, vec_add(high, low));
        float3 d = vec_sub(high, low);
        shear = shear + vec_dot(d, d);
    }
    float3 d = vec_sub(here, vec_mul(sum, 1.0f / 6.0f));
    return num_clamp(sqrt((0.5f * vec_dot(d, d) + 0.035f * shear) / real_of(p[pyroflare_ENERGY])), 0.18f, 2.2f);
}

static float3 pyroflare_placed(float3 v, float size, float shift) {
    return float3(v.x / size + shift, v.y / size + shift, v.z / size + shift);
}

template <typename T_, typename OUT_>
far_call static void pyrotile_read(T_ t, uint at, uint size, uint count, float3 p, OUT_ out, uint to) {
    float x = p.x * 64.0f - 0.5f;
    float y = p.y * 64.0f - 0.5f;
    float z = p.z * 64.0f - 0.5f;
    int ix = pyrotile_whole(x);
    int iy = pyrotile_whole(y);
    int iz = pyrotile_whole(z);
    float fx = x - float(ix);
    float fy = y - float(iy);
    float fz = z - float(iz);
    uint x0 = uint(ix) & 63u;
    uint x1 = x0 + 1u & 63u;
    uint y0 = (uint(iy) & 63u) << 6u;
    uint y1 = y0 + 64u & 4032u;
    uint z0 = (uint(iz) & 63u) << 12u;
    uint z1 = z0 + 4096u & 258048u;
    uint a = at + (z0 + y0 + x0) * size;
    uint b = at + (z0 + y0 + x1) * size;
    uint c = at + (z0 + y1 + x0) * size;
    uint d = at + (z0 + y1 + x1) * size;
    uint e = at + (z1 + y0 + x0) * size;
    uint f = at + (z1 + y0 + x1) * size;
    uint g = at + (z1 + y1 + x0) * size;
    uint h = at + (z1 + y1 + x1) * size;
    float w0 = (1.0f - fx) * (1.0f - fy);
    float w1 = fx * (1.0f - fy);
    float w2 = (1.0f - fx) * fy;
    float w3 = fx * fy;
    for (uint k = 0u, k_end = count; k < k_end; k++) {
        float low = w0 * real_of(t[a + k]) + w1 * real_of(t[b + k]) + w2 * real_of(t[c + k]) + w3 * real_of(t[d + k]);
        float high = w0 * real_of(t[e + k]) + w1 * real_of(t[f + k]) + w2 * real_of(t[g + k]) + w3 * real_of(t[h + k]);
        out[to + k] = word_of(low + (high - low) * fz);
    }
}

static float pyroflare_gain(float apart, float cell, float w) {
    float alike = num_exp(-2.8f * apart / num_max(cell * cell, 0.0001f));
    return 1.0f / sqrt(num_max(w * w + (1.0f - w) * (1.0f - w) + 2.0f * w * (1.0f - w) * alike, 0.25f));
}

static float3 pyroflare_turned(float3 v) {
    return float3(0.8f * v.x - 0.36f * v.y + 0.48f * v.z, 0.6f * v.x + 0.48f * v.y - 0.64f * v.z, 0.8f * v.y + 0.6f * v.z);
}

template <typename TILES_, typename O_>
static void pyroflare_wavelet(TILES_ tiles, float3 a, float3 b, float w, float apart, float size, float cell, float shift, float stretch, O_ o, uint to) {
    float tall = 0.92f - 0.46f * stretch;
    float long_ = num_max(size, 0.001f);
    float3 q = pyroflare_placed(float3(a.x, a.y * tall, a.z), long_, shift);
    float3 r = pyroflare_placed(float3(b.x, b.y * tall, b.z), long_, shift);
    float wave = size * 0.125f;
    float level = 1.0f;
    for (uint j = 0u; j < 4u; j++) {
        o[to + j] = 0u;
    }
    for (uint k = 0u; k < 4u; k++) {
        if (k == 1u) {
            level = 0.5612f;
        }
        if (k == 2u) {
            level = 0.315f;
        }
        if (k == 3u) {
            level = 0.1768f;
        }
        float fine = pyronoise_smooth(2.2f * cell, 4.8f * cell, wave);
        if (fine > 0.005f) {
            pyrotile_read(tiles, pyrotile_WAVES, 4u, 4u, q, o, to + 4u);
            pyrotile_read(tiles, pyrotile_WAVES, 4u, 4u, r, o, to + 8u);
            float share = level * pyroflare_gain(apart, wave, w) * fine;
            for (uint j = 0u; j < 4u; j++) {
                float v = real_of(o[to + 8u + j]);
                o[to + j] = word_of(real_of(o[to + j]) + share * (v + (real_of(o[to + 4u + j]) - v) * w));
            }
        }
        q = pyroflare_turned(q);
        q = float3(q.x * 2.03f + 0.173f, q.y * 2.03f + 0.173f, q.z * 2.03f + 0.173f);
        r = pyroflare_turned(r);
        r = float3(r.x * 2.03f + 0.173f, r.y * 2.03f + 0.173f, r.z * 2.03f + 0.173f);
        wave = wave * 0.4926f;
    }
}

template <typename P_, typename S_, typename O_>
static float pyroflare_strain(P_ p, uint which, float x, float y, float z, S_ s, O_ o) {
    float3 pitch = vec_load(p, pyroflare_PITCH);
    pyroflare_look(p, which, 3u, 3u, x + 1.0f, y, z, s, o, 0u);
    pyroflare_look(p, which, 3u, 3u, x - 1.0f, y, z, s, o, 3u);
    float3 a = vec_mul(vec_sub(vec_load(o, 0u), vec_load(o, 3u)), 0.5f / pitch.x);
    pyroflare_look(p, which, 3u, 3u, x, y + 1.0f, z, s, o, 0u);
    pyroflare_look(p, which, 3u, 3u, x, y - 1.0f, z, s, o, 3u);
    float3 b = vec_mul(vec_sub(vec_load(o, 0u), vec_load(o, 3u)), 0.5f / pitch.y);
    pyroflare_look(p, which, 3u, 3u, x, y, z + 1.0f, s, o, 0u);
    pyroflare_look(p, which, 3u, 3u, x, y, z - 1.0f, s, o, 3u);
    float3 c = vec_mul(vec_sub(vec_load(o, 0u), vec_load(o, 3u)), 0.5f / pitch.z);
    a = float3(a.x + 1.0f, a.y, a.z);
    b = float3(b.x, b.y + 1.0f, b.z);
    c = float3(c.x, c.y, c.z + 1.0f);
    float xx = vec_dot(a, a) - 1.0f;
    float yy = vec_dot(b, b) - 1.0f;
    float zz = vec_dot(c, c) - 1.0f;
    float xy = vec_dot(a, b);
    float xz = vec_dot(a, c);
    float yz = vec_dot(b, c);
    float much = sqrt(xx * xx + yy * yy + zz * zz + 2.0f * (xy * xy + xz * xz + yz * yz));
    return 1.0f - 0.36f * pyronoise_smooth(1.6f, 6.5f, much);
}

template <typename TILES_, typename O_>
static float pyroflare_lobe(TILES_ tiles, float3 a, float3 b, float size, float shift, float fadeA, float fadeB, float w, float up, O_ o) {
    pyrotile_read(tiles, 0u, 2u, 2u, pyroflare_placed(a, size, shift), o, 0u);
    pyrotile_read(tiles, 0u, 2u, 2u, pyroflare_placed(b, size, shift), o, 2u);
    float x = (pyroflare_MEAN - pyronoise_smooth(0.04f, 0.88f, real_of(o[0u]))) * fadeA;
    float y = (pyroflare_MEAN - pyronoise_smooth(0.04f, 0.88f, real_of(o[2u]))) * fadeB;
    return (y + (x - y) * w) * up + 0.55f - pyroflare_MEAN;
}

template <typename P_, typename S_>
far_call static float pyroflare_flat(P_ p, uint channel, float x, float y, float z, S_ s) {
    pyroflame_aim(p[pyroflare_NX], p[pyroflare_NY], p[pyroflare_NZ], x, y, z, s);
    return pyroflame_one(p, pyroflare_HEAD + p[pyroflare_NX] * p[pyroflare_NY] * p[pyroflare_NZ] * pyroflare_GAS + channel, 4u, s);
}

template <typename P_, typename S_>
static float pyroflare_spline(P_ p, float x, float y, float z, S_ s) {
    float ax = num_floor(x);
    float ay = num_floor(y);
    float az = num_floor(z);
    float fx = x - ax;
    float fy = y - ay;
    float fz = z - az;
    float ox = 1.0f - fx;
    float oy = 1.0f - fy;
    float oz = 1.0f - fz;
    float bx = (4.0f + 3.0f * fx * fx * fx - 6.0f * fx * fx) / 6.0f;
    float by = (4.0f + 3.0f * fy * fy * fy - 6.0f * fy * fy) / 6.0f;
    float bz = (4.0f + 3.0f * fz * fz * fz - 6.0f * fz * fz) / 6.0f;
    float lx = ox * ox * ox / 6.0f + bx;
    float ly = oy * oy * oy / 6.0f + by;
    float lz = oz * oz * oz / 6.0f + bz;
    float x0 = ax - 1.0f + bx / lx;
    float y0 = ay - 1.0f + by / ly;
    float z0 = az - 1.0f + bz / lz;
    float x1 = ax + 1.0f + fx * fx * fx / 6.0f / (1.0f - lx);
    float y1 = ay + 1.0f + fy * fy * fy / 6.0f / (1.0f - ly);
    float z1 = az + 1.0f + fz * fz * fz / 6.0f / (1.0f - lz);
    uint at = pyroflare_GAS_Y;
    float a = pyroflare_flat(p, at, x0, y0, z0, s) * lx + pyroflare_flat(p, at, x1, y0, z0, s) * (1.0f - lx);
    float b = pyroflare_flat(p, at, x0, y1, z0, s) * lx + pyroflare_flat(p, at, x1, y1, z0, s) * (1.0f - lx);
    float c = pyroflare_flat(p, at, x0, y0, z1, s) * lx + pyroflare_flat(p, at, x1, y0, z1, s) * (1.0f - lx);
    float d = pyroflare_flat(p, at, x0, y1, z1, s) * lx + pyroflare_flat(p, at, x1, y1, z1, s) * (1.0f - lx);
    return (a * ly + b * (1.0f - ly)) * lz + (c * ly + d * (1.0f - ly)) * (1.0f - lz);
}

template <typename P_>
static float pyroflare_remap(P_ p, uint word, float x) {
    float toe = real_of(p[pyroflare_STYLE + word]);
    float top = real_of(p[pyroflare_STYLE + word + 1u]);
    float gamma = real_of(p[pyroflare_STYLE + word + 2u]);
    float u = num_clamp01((x - toe) / num_max(top - toe, 0.0001f));
    if ((u == 0.0f) || (gamma == 1.0f)) {
        return u;
    }
    return num_pow(u, gamma);
}

static float pyroflare_location(float k) {
    return num_clamp((1.0f / 600.0f - 1.0f / num_clamp(k, 600.0f, 8000.0f)) * (63.0f / (1.0f / 600.0f - 1.0f / 8000.0f)), 0.0f, 63.0f);
}

template <typename P_>
static float pyroflare_logLight(P_ p, float u) {
    uint i = uint(num_min(u, 62.0f));
    uint at = pyroflare_LUT + i * 4u;
    return num_mix(real_of(p[at + 3u]), real_of(p[at + 7u]), u - float(i));
}

template <typename P_>
static float3 pyroflare_incandescent(P_ p, float kelvin) {
    float u = pyroflare_location(kelvin);
    uint i = uint(num_min(u, 62.0f));
    uint at = pyroflare_LUT + i * 4u;
    float gain = num_min(pyroflare_logLight(p, u) - real_of(p[pyroflare_LOG_PEAK]), 2.0f);
    if (gain < -28.0f) {
        return float3(0.0f, 0.0f, 0.0f);
    }
    float3 c = vec_mix(vec_load(p, at), vec_load(p, at + 4u), u - float(i));
    return vec_mul(c, num_exp(gain * 0.6099695188927519f));
}

template <typename P_>
static float pyroflare_gainAt(P_ p, float x) {
    if (x <= 1e-05f) {
        return 0.0f;
    }
    return pyroflare_remap(p, pyrofire_EMIT_TOE, x) / x;
}

template <typename P_, typename O_>
static void pyroflare_emit(P_ p, float vapor, float used, float fuel, float heat, float rho, float wave, float height, O_ o, uint to) {
    float peak = real_of(p[pyroflare_PEAK]);
    float ws = num_clamp(wave, -1.0f, 1.0f) * real_of(p[pyroflare_ROUGH]);
    float z = num_clamp01(0.56f * vapor + 0.32f * used + 0.5f * fuel);
    float band = num_exp(-56.0f * (z - 0.44f) * (z - 0.44f));
    float active = pyronoise_smooth(0.08f, 0.27f, fuel);
    float sheet = band * active * pyronoise_smooth(0.42f, 0.72f, heat);
    float mantle = num_exp(-34.0f * (z - 0.58f) * (z - 0.58f)) * active * pyronoise_smooth(0.56f, 0.96f, heat);
    float core = pyronoise_smooth(0.4f, 0.84f, fuel) * pyronoise_smooth(0.72f, 1.32f, heat);
    float blue = real_of(p[pyroflare_STYLE + pyrofire_CHEMI]);
    float clear = num_exp(-1.25f * rho);
    float delay = 1.0f - 0.92f * blue * num_exp(0.0f - num_max(0.0f, height) * (5.2f + 2.8f * z)) * clear;
    float scale = num_max(0.28f * real_of(p[pyroflare_SOOT]), 0.25f);
    float nascent = (0.3f + 0.7f * num_clamp01(rho * 1.15f + 0.35f * fuel)) * delay;
    float absorption = (sheet * 1.65f + mantle * 0.68f + core * real_of(p[pyroflare_STYLE + pyrofire_CORE]) * 2.55f) * nascent * (1.0f + 0.22f * ws);
    float extra = absorption * (0.24f * scale);
    float body = extra / (0.24f * (0.35f + 0.65f * scale));
    float soot = num_clamp01(rho * 0.8f) * (1.0f - 0.6f * core) * delay * pyronoise_smooth(0.66f, 1.14f, heat) * (0.82f + 0.14f * ws);
    float h = num_clamp01(heat * 0.68f);
    float t = num_clamp01(0.04f + 0.46f * h + 0.28f * num_clamp01(fuel * 1.15f) + 0.3f * core + 0.18f * band * h + 0.04f * ws);
    float curve = t * t * (1.3f - 0.3f * t);
    float ember = num_clamp01((heat - 0.58f) * 1.25f);
    float3 hot = pyroflare_incandescent(p, num_mix(1150.0f, peak, curve));
    float3 cool = pyroflare_incandescent(p, num_mix(1000.0f, num_min(1580.0f, peak), ember));
    float3 c = vec_add(vec_mul(hot, body * 5.2f * pyroflare_gainAt(p, curve)), vec_mul(cool, soot * 0.55f * pyroflare_gainAt(p, num_min(ember, curve))));
    float mask = num_exp(-3.2f * rho / (1.0f + rho) * (1.0f - 0.55f * core));
    c = vec_mul(c, num_mix(1.0f, mask, real_of(p[pyroflare_STYLE + pyrofire_SOOT_MASK])));
    if (blue > 0.0f) {
        float lean = 1.0f - pyronoise_smooth(0.28f, 0.82f, used);
        float fresh = pyronoise_smooth(0.01f, 0.22f, vapor + 0.65f * fuel);
        float rim = num_exp(-22.0f * (z - 0.28f) * (z - 0.28f)) + 0.3f * band;
        float up = num_max(height - 0.04f, 0.0f) * (3.6f + 2.6f * z);
        float zone = fresh * lean * clear * rim * num_exp(-0.95f * up * up - 0.65f * up) * pyronoise_smooth(0.08f, 0.34f, heat);
        c = vec_add(c, vec_mul(float3(0.0f, num_mix(0.0217f, 0.1741f, num_clamp01(z * 2.2f)), 1.0f), blue * zone * 2.2f));
    }
    vec_store(o, to, vec_scale(vec_load(p, pyroflare_POWER), c));
    o[to + 3u] = word_of(extra);
}

template <typename P_, typename O_>
static void pyroflare_glow(P_ p, float fuel, float heat, O_ o, uint to) {
    float k = 1.0f / (1250.0f + 1600.0f * num_clamp01(0.18f + 0.48f * heat + 0.42f * fuel));
    float body = num_exp(23587.0f * (1.0f / 2850.0f - k));
    float burns = pyronoise_smooth(0.06f, 0.48f, fuel) * pyronoise_smooth(0.22f, 0.68f, heat) * fuel;
    float3 c = vec_mul(float3(1.0f, 2.024f * num_exp(-3757.0f * k), 4.12f * num_exp(-9320.0f * k)), body * burns * 3.8f);
    vec_store(o, to, vec_scale(vec_load(p, pyroflare_POWER), c));
    o[to + 3u] = word_of(burns * 0.45f * real_of(p[pyroflare_SOOT]));
}

template <typename P_, typename TILES_, typename OUT_>
static void pyroflare_k_smoke(P_ p, TILES_ tiles, OUT_ out, uint iz, uint from, uint index_) {
    uint nx = p[pyroflare_NX];
    uint ny = p[pyroflare_NY];
    uint nz = p[pyroflare_NZ];
    uint flags = p[pyroflare_FLAGS];
    float3 low = vec_load(p, pyroflare_LOW);
    float3 pitch = vec_load(p, pyroflare_PITCH);
    float soot = real_of(p[pyroflare_SOOT]);
    float detail = real_of(p[pyroflare_DETAIL]);
    float seed = real_of(p[pyroflare_SEED]);
    float w = real_of(p[pyroflare_BLEND]);
    float3 power = vec_load(p, pyroflare_POWER);
    bool billows = detail > 0.01f && (flags & pyro_billowing) > 0u;
    bool waves = (flags & pyro_wavelets) > 0u;
    bool burning = (flags & pyro_combustion) > 0u;
    bool dim = (flags & pyro_steamOnly) > 0u || power.x + power.y + power.z <= 0.0001f;
    float cell = 0.5f * pitch.y;
    float radius = num_max(real_of(p[pyroflare_RADIUS]), pitch.y * 4.0f);
    float reach = num_min(detail, 1.9f);
    if (waves) {
        reach = num_max(reach, 0.9f);
    }
    reach = num_min(0.55f * radius * reach, pitch.y * float(ny) * 0.14f);
    uint s[pyroflame_STENCIL] = {};
    uint o[16u] = {};
    uint e[16u] = {};
    float z = float(iz) * 0.5f - 0.25f;
    uint at_ = index_;
    uint ix = at_ % (nx * 2u);
    at_ = at_ / (nx * 2u);
    uint iy = at_;
    uint at = from + (iy * nx * 2u + ix) * 4u;
    for (uint k = 0u; k < 4u; k++) {
        out[at + k] = 0u;
    }
    float x = float(ix) * 0.5f - 0.25f;
    float y = float(iy) * 0.5f - 0.25f;
    pyroflare_look(p, pyroflare_GAS, 4u, 4u, x, y, z, s, e, 0u);
    float rho = real_of(e[1u]);
    float fuel = real_of(e[2u]);
    bool some = rho + fuel >= 0.0001f;
    if (!some && (billows || waves)) {
        for (uint k = 0u; k < 6u; k++) {
            if (!some) {
                float a = 0.0f;
                float b = 0.0f;
                float c = 0.0f;
                float far = reach;
                if ((k & 1u) > 0u) {
                    far = 0.0f - reach;
                }
                if (k < 2u) {
                    a = far / pitch.x;
                } else if (k < 4u) {
                    b = far / pitch.y;
                } else {
                    c = far / pitch.z;
                }
                some = pyroflare_smoke(p, pyroflare_BEFORE, x + a, y + b, z + c, s) >= 0.00015f;
                if (!some) {
                    some = pyroflare_smoke(p, pyroflare_AFTER, x + a, y + b, z + c, s) >= 0.00015f;
                }
            }
        }
    }
    if (some) {
        pyroflare_look(p, pyroflare_WIND, 4u, 4u, x, y, z, s, o, 0u);
        float heat = real_of(o[3u]);
        float vapor = real_of(e[0u]);
        float used = real_of(e[3u]);
        float wave = 0.0f;
        float crease = 1.0f;
        float sx = 0.0f;
        float sy = 0.0f;
        float sz = 0.0f;
        float3 place = float3(low.x + (x + 0.5f) * pitch.x, low.y + (y + 0.5f) * pitch.y, low.z + (z + 0.5f) * pitch.z);
        float3 rA = place;
        float3 rB = place;
        if (billows || waves) {
            pyroflare_look(p, pyroflare_MAP, 3u, 3u, x, y, z, s, o, 0u);
            pyroflare_look(p, pyroflare_MAP2, 3u, 3u, x, y, z, s, o, 3u);
            rA = vec_load(o, 0u);
            rB = vec_load(o, 3u);
        }
        if (waves) {
            float much = pyroflare_missing(p, x, y, z, s, o);
            float k = 1.0f;
            if (detail > 0.01f) {
                k = num_min(detail, 2.0f);
            }
            k = k * (0.45f + 0.55f * real_of(p[pyroflare_ROUGH]));
            float3 gap = vec_sub(rA, rB);
            pyroflare_wavelet(tiles, vec_add(place, rA), vec_add(place, rB), w, vec_dot(gap, gap), num_max(1.15f * radius, 8.0f * cell) * 8.0f, cell, seed, num_clamp01(fuel * 1.6f), o, 0u);
            float push = 0.13f * radius * k * num_min(much, 1.5f);
            sx = real_of(o[0u]) * push;
            sy = real_of(o[1u]) * push;
            sz = real_of(o[2u]) * push;
            wave = real_of(o[3u]) * num_min(much, 1.4f);
            pyroflare_look(p, pyroflare_GAS, 4u, 4u, x - sx / pitch.x, y - sy / pitch.y, z - sz / pitch.z, s, e, 0u);
            pyroflare_look(p, pyroflare_WIND, 4u, 4u, x - sx / pitch.x, y - sy / pitch.y, z - sz / pitch.z, s, o, 0u);
            heat = heat + (real_of(o[3u]) - heat) * 0.85f;
            vapor = real_of(e[0u]);
            used = real_of(e[3u]);
            rho = num_max(0.0f, (rho + (real_of(e[1u]) - rho) * 0.85f) * num_clamp(1.0f + 0.34f * k * wave, 0.25f, 1.85f));
            fuel = real_of(e[2u]);
        }
        if (billows) {
            rA = float3(rA.x, num_clamp(rA.y, -0.78f * radius, 0.78f * radius), rA.z);
            rB = float3(rB.x, num_clamp(rB.y, -0.78f * radius, 0.78f * radius), rB.z);
            float3 gap = vec_sub(rA, rB);
            float apart = vec_dot(gap, gap);
            float l0 = num_max(1.65f * radius, 10.0f * cell);
            float l1 = num_max(0.56f * radius, 5.5f * cell);
            float l2 = num_max(0.22f * radius, 3.6f * cell);
            float3 a0 = vec_add(place, rA);
            float3 b0 = vec_add(place, rB);
            float3 a1 = pyroflare_turned(a0);
            float3 b1 = pyroflare_turned(b0);
            float fadeA = pyroflare_strain(p, pyroflare_FOLD, x, y, z, s, o);
            float fadeB = pyroflare_strain(p, pyroflare_FOLD2, x, y, z, s, o);
            pyrotile_read(tiles, 0u, 2u, 1u, pyroflare_placed(a0, l0 * 17.2f, seed + 0.53f), o, 0u);
            pyrotile_read(tiles, 0u, 2u, 1u, pyroflare_placed(b0, l0 * 17.2f, seed + 0.53f), o, 1u);
            float patchA = 0.48f + 0.94f * pyronoise_smooth(0.18f, 0.78f, real_of(o[0u]));
            float patchB = 0.48f + 0.94f * pyronoise_smooth(0.18f, 0.78f, real_of(o[1u]));
            float patch = patchB + (patchA - patchB) * w;
            float big = pyroflare_lobe(tiles, a0, b0, l0 * 8.0f, seed, fadeA, fadeB, w, pyroflare_gain(apart, l0, w), o);
            float seamA = real_of(o[1u]);
            float seamB = real_of(o[3u]);
            float mid = pyroflare_lobe(tiles, a1, b1, l1 * 8.0f, seed + 0.19f, fadeA, fadeB, w, pyroflare_gain(apart, l1, w), o) * patch;
            seamA = num_min(seamA, real_of(o[1u]) + 0.08f);
            seamB = num_min(seamB, real_of(o[3u]) + 0.08f);
            float small = pyroflare_lobe(tiles, pyroflare_turned(a1), pyroflare_turned(b1), l2 * 8.0f, seed + 0.31f, fadeA, fadeB, w, pyroflare_gain(apart, l2, w), o) * patch * 1.15f;
            float xp = pyroflare_spline(p, x + 1.0f, y, z, s);
            float xm = pyroflare_spline(p, x - 1.0f, y, z, s);
            float yp = pyroflare_spline(p, x, y + 1.0f, z, s);
            float ym = pyroflare_spline(p, x, y - 1.0f, z, s);
            float zp = pyroflare_spline(p, x, y, z + 1.0f, s);
            float zm = pyroflare_spline(p, x, y, z - 1.0f, s);
            float3 normal = float3((xm - xp) * 0.5f / pitch.x, (ym - yp) * 0.5f / pitch.y, (zm - zp) * 0.5f / pitch.z);
            float steep = vec_length(normal);
            if (steep > 1e-05f) {
                normal = vec_mul(normal, 1.0f / steep);
            } else {
                normal = float3(0.0f, 1.0f, 0.0f);
            }
            float thick = 1.0f - num_exp(0.0f - rho * soot * radius);
            float shell = pyronoise_smooth(0.004f, 0.14f, num_max(thick, 0.08f * (xp + xm + yp + ym + zp + zm))) * (1.0f - pyronoise_smooth(0.84f, 0.995f, thick));
            float dk = num_min(detail, 1.9f);
            float out0 = radius * dk * (0.34f * big + 0.19f * mid + 0.085f * small);
            float moved = pyroflare_spline(p, num_clamp(x - (sx * 0.65f + normal.x * out0) / pitch.x, -0.5f, float(nx) - 0.5f), num_clamp(y - (sy * 0.65f + normal.y * out0) / pitch.y, -0.5f, float(ny) - 0.5f), num_clamp(z - (sz * 0.65f + normal.z * out0) / pitch.z, -0.5f, float(nz) - 0.5f), s);
            float carve = big * 0.42f + mid * 0.72f + small * 0.56f;
            float skin = 1.0f - pyronoise_smooth(0.12f, 0.92f, moved);
            rho = num_max(0.0f, (rho + (moved - rho) * shell) * num_clamp(1.0f + carve * dk * (0.45f + 0.85f * skin), 0.0f, 2.25f) - num_max(0.0f, 0.0f - carve) * 0.16f * dk * skin);
            float sharp = num_clamp((detail - 0.6f) * 0.95f, 0.0f, 0.96f);
            if (sharp > 0.001f) {
                float edge = pyronoise_smooth(0.012f, 0.18f - 0.132f * sharp, rho);
                rho = rho + (edge * num_max(rho, 0.34f * edge) - rho) * sharp * 0.88f;
            }
            float grit = num_clamp01((detail - 1.6f) / 1.4f);
            float foldA = seamA;
            float foldB = seamB;
            if (grit > 0.001f && rho > 0.0f) {
                float l3 = num_max(0.095f * radius, 2.2f * cell);
                float dust = pyroflare_lobe(tiles, pyroflare_turned(pyroflare_turned(a1)), pyroflare_turned(pyroflare_turned(b1)), l3 * 8.0f, seed + 0.71f, fadeA, fadeB, w, pyroflare_gain(apart, l3, w), o);
                float edge = 1.0f - pyronoise_smooth(0.06f, 0.78f, rho);
                float a = 1.0f - pyronoise_smooth(0.01f, 0.14f, num_min(seamA, real_of(o[1u]) + 0.05f));
                float b = 1.0f - pyronoise_smooth(0.01f, 0.14f, num_min(seamB, real_of(o[3u]) + 0.05f));
                foldA = num_min(seamA, real_of(o[1u]) + 0.06f);
                foldB = num_min(seamB, real_of(o[3u]) + 0.06f);
                rho = num_max(0.0f, rho * num_clamp(1.0f + grit * dust * (0.55f + 0.75f * edge), 0.15f, 1.85f) - grit * (0.28f * num_max(0.0f, 0.0f - dust) + 0.22f * (b + (a - b) * w)) * (0.35f + 0.65f * edge));
            }
            fuel = num_max(0.0f, fuel * num_clamp(1.0f + (big + 0.4f * mid) * dk, 0.0f, 2.0f));
            float a = 1.0f - pyronoise_smooth(0.01f, 0.16f, foldA);
            float b = 1.0f - pyronoise_smooth(0.01f, 0.16f, foldB);
            crease = 1.0f - num_mix(0.2f, 0.38f, grit) * num_max(shell, skin * 0.55f) * (b + (a - b) * w);
        }
        uint style = p[pyroflare_STYLE + pyrofire_DETAIL_STYLE];
        float amp = real_of(p[pyroflare_STYLE + pyrofire_DETAIL_AMP]);
        float cool = 1.0f - pyronoise_smooth(0.08f, 0.6f, fuel + heat * 0.45f);
        if (style == 1u) {
            rho = num_mix(rho, real_of(e[1u]), cool * num_clamp01(2.0f * amp));
        }
        if (style == 2u) {
            rho = rho * num_max(0.0f, 1.0f + amp * wave * cool);
        }
        if (style == 3u) {
            rho = rho * num_max(0.0f, 1.0f + amp * (1.0f - crease) * cool);
        }
        if (style == 4u) {
            rho = num_mix(rho, num_max(0.0f, real_of(e[1u])), 0.45f * cool * amp);
        }
        if ((real_of(p[pyroflare_STYLE + pyrofire_DENSITY_TOE]) != 0.0f) || (real_of(p[pyroflare_STYLE + pyrofire_DENSITY_CEIL]) != 1.0f) || (real_of(p[pyroflare_STYLE + pyrofire_DENSITY_GAMMA]) != 1.0f)) {
            rho = num_mix(rho, pyroflare_remap(p, pyrofire_DENSITY_TOE, rho), cool);
        }
        float sigma = rho * soot;
        if (!dim) {
            for (uint k = 0u; k < 4u; k++) {
                o[k] = 0u;
            }
            if (burning) {
                if (fuel > 0.004f || heat > 0.2f) {
                    pyroflare_emit(p, vapor, used, fuel, heat, rho, wave, (low.y + (y + 0.5f) * pitch.y - real_of(p[pyroflare_BASE_Y])) / real_of(p[pyroflare_HEIGHT]), o, 0u);
                }
            } else if (fuel > 0.008f) {
                pyroflare_glow(p, fuel, heat, o, 0u);
            }
            for (uint k = 0u; k < 3u; k++) {
                out[at + k] = o[k];
            }
            sigma = sigma + real_of(o[3u]);
        }
        if ((flags & pyroflare_CREASED) > 0u) {
            out[at] = word_of(crease);
        }
        out[at + 3u] = word_of(sigma);
    }
}

static float pyroflare_relief(float3 p, float3 wide) {
    float x = wide.x / sqrt(12.0f);
    float y = wide.y / sqrt(12.0f);
    float z = wide.z / sqrt(12.0f);
    float a = pyrotile_grain(p.x + x, p.y + y, p.z + z) + pyrotile_grain(p.x + x, p.y - y, p.z - z);
    return 0.25f * (a + pyrotile_grain(p.x - x, p.y + y, p.z - z) + pyrotile_grain(p.x - x, p.y - y, p.z + z));
}

template <typename P_, typename AT_, typename OUT_>
static void pyroflare_k_droplets(P_ p, AT_ at, OUT_ out, uint iz, uint from, uint index_) {
    uint nx = p[pyroflare_NX];
    float3 low = vec_load(p, pyroflare_LOW);
    float3 pitch = vec_load(p, pyroflare_PITCH);
    float3 base = vec_load(at, 0u);
    float soot = real_of(p[pyroflare_SOOT]);
    float detail = num_clamp01(real_of(p[pyroflare_DETAIL]));
    float w = real_of(p[pyroflare_BLEND]);
    float big = num_max(pitch.x, num_max(pitch.y, pitch.z));
    float scale = num_max(0.35f * real_of(p[pyroflare_RADIUS]), 2.0f * big);
    float3 wide = vec_mul(pitch, 0.5f / scale);
    uint s[pyroflame_STENCIL] = {};
    uint o[6u] = {};
    float z = float(iz) * 0.5f - 0.25f;
    uint at_ = index_;
    uint ix = at_ % (nx * 2u);
    at_ = at_ / (nx * 2u);
    uint iy = at_;
    uint to = from + (iy * nx * 2u + ix) * 4u;
    float x = float(ix) * 0.5f - 0.25f;
    float y = float(iy) * 0.5f - 0.25f;
    float rho = num_max(0.0f, pyroflare_flat(p, pyroflare_GAS_Y, x, y, z, s));
    if (rho > 0.0f && detail > 0.0f) {
        float dx = pyroflare_flat(p, pyroflare_GAS_Y, x + 1.0f, y, z, s) - pyroflare_flat(p, pyroflare_GAS_Y, x - 1.0f, y, z, s);
        float dy = pyroflare_flat(p, pyroflare_GAS_Y, x, y + 1.0f, z, s) - pyroflare_flat(p, pyroflare_GAS_Y, x, y - 1.0f, z, s);
        float dz = pyroflare_flat(p, pyroflare_GAS_Y, x, y, z + 1.0f, s) - pyroflare_flat(p, pyroflare_GAS_Y, x, y, z - 1.0f, s);
        float edge = num_clamp01(sqrt(dx * dx + dy * dy + dz * dz) / (2.0f * rho + 0.01f)) * num_exp(0.0f - rho * soot * big);
        pyroflare_look(p, pyroflare_MAP, 3u, 3u, x, y, z, s, o, 0u);
        pyroflare_look(p, pyroflare_MAP2, 3u, 3u, x, y, z, s, o, 3u);
        float3 q = float3((low.x + (x + 0.5f) * pitch.x - base.x) / scale, (low.y + (y + 0.5f) * pitch.y - base.y) / scale, (low.z + (z + 0.5f) * pitch.z - base.z) / scale);
        q = vec_add(q, float3(real_of(at[3u]), real_of(at[3u]), real_of(at[3u])));
        float a = pyroflare_relief(vec_add(q, vec_mul(vec_load(o, 0u), 1.0f / scale)), wide);
        float b = pyroflare_relief(vec_add(q, vec_mul(vec_load(o, 3u), 1.0f / scale)), wide);
        rho = rho * (1.0f + 0.12f * edge * detail * (b + (a - b) * w));
    }
    out[to] = word_of(rho * soot);
    out[to + 1u] = 0u;
    out[to + 2u] = 0u;
    out[to + 3u] = out[to];
}

// kernel predict: f=buffer tick=whole
kernel void predict(device uint *buffer0 [[buffer(0)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    pyrofire_k_predict(buffer0, words_[0], index_);
}

// kernel react: f=buffer taps=buffer tick=whole tapsAt=whole
kernel void react(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    pyrofire_k_react(buffer0, buffer1, words_[0], words_[1], index_);
}

// kernel divergence: f=buffer solid=buffer rhs=buffer tick=whole
kernel void divergence(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    pyrofire_k_divergence(buffer0, buffer1, buffer2, words_[0], index_);
}

// kernel relax: solid=buffer rhs=buffer p=buffer out=buffer nx=whole ny=whole nz=whole walls=flag
kernel void relax(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], device uint *buffer3 [[buffer(3)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    pyrofire_k_relax(buffer0, buffer1, buffer2, buffer3, words_[0], words_[1], words_[2], words_[3] != 0u, index_);
}

// kernel project: f=buffer solid=buffer p=buffer tick=whole
kernel void project(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    pyrofire_k_project(buffer0, buffer1, buffer2, words_[0], index_);
}

// kernel trace: f=buffer tick=whole
kernel void trace(device uint *buffer0 [[buffer(0)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    pyroair_k_trace(buffer0, words_[0], index_);
}

// kernel carryOut: f=buffer solid=buffer from=whole along=whole first=whole
kernel void carryOut(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    pyroair_k_carryOut(buffer0, buffer1, words_[0], words_[1], words_[2], index_);
}

// kernel carryBack: f=buffer solid=buffer from=whole along=whole first=whole to=whole
kernel void carryBack(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    uint own_s[12];
    uint own_o[4];
    uint own_e[4];
    pyroair_k_carryBack(buffer0, buffer1, own_s, own_o, own_e, words_[0], words_[1], words_[2], words_[3], index_);
}

// kernel mirror: f=buffer solid=buffer
kernel void mirror(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    pyroair_k_mirror(buffer0, buffer1, index_);
}

// kernel stir: f=buffer solid=buffer tick=whole
kernel void stir(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    pyroair_k_stir(buffer0, buffer1, words_[0], index_);
}

// kernel settle: f=buffer solid=buffer tick=whole
kernel void settle(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    uint own_line[512];
    pyroair_k_settle(buffer0, buffer1, own_line, words_[0], index_);
}

// kernel places: f=buffer now=buffer tick=whole
kernel void places(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    pyroair_k_places(buffer0, buffer1, words_[0], index_);
}

// kernel shove: f=buffer still=buffer solid=buffer now=buffer tick=whole
kernel void shove(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], device uint *buffer3 [[buffer(3)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    pyroair_k_shove(buffer0, buffer1, buffer2, buffer3, words_[0], index_);
}

// kernel coarsen: sizes=buffer tags=buffer l=whole
kernel void coarsen(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    pyroair_k_coarsen(buffer0, buffer1, words_[0], index_);
}

// kernel sides: f=buffer solid=buffer g=buffer sizes=buffer tick=whole from=whole plain=flag
kernel void sides(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], device uint *buffer3 [[buffer(3)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    pyroair_k_sides(buffer0, buffer1, (device float *)buffer2, buffer3, words_[0], words_[1], words_[2] != 0u, index_);
}

// kernel smooth: sizes=buffer tags=buffer g=buffer l=whole open=flag from=whole
kernel void smooth(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    pyroair_k_smooth(buffer0, buffer1, (device float *)buffer2, words_[0], words_[1] != 0u, words_[2], index_);
}

// kernel restrict: sizes=buffer tags=buffer g=buffer l=whole open=flag
kernel void restrict(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    pyroair_k_restrict(buffer0, buffer1, (device float *)buffer2, words_[0], words_[1] != 0u, index_);
}

// kernel prolong: sizes=buffer tags=buffer g=buffer l=whole
kernel void prolong(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    pyroair_k_prolong(buffer0, buffer1, (device float *)buffer2, words_[0], index_);
}

// kernel ends: f=buffer solid=buffer g=buffer from=whole to=whole
kernel void ends(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    pyroair_k_ends(buffer0, buffer1, (device float *)buffer2, words_[0], words_[1], index_);
}

// kernel collect: f=buffer tick=whole
kernel void collect(device uint *buffer0 [[buffer(0)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    pyroair_k_collect(buffer0, words_[0], index_);
}

// kernel flame: f=buffer g=buffer age=real
kernel void flame(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    pyroflame_k_flame(buffer0, buffer1, real_of(words_[0]), index_);
}

// kernel scatter: f=buffer close=buffer lamps=buffer g=buffer keys=buffer fires=buffer age=real skyX=real skyY=real skyZ=real
kernel void scatter(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], device uint *buffer3 [[buffer(3)]], device uint *buffer4 [[buffer(4)]], device uint *buffer5 [[buffer(5)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    pyroflame_k_scatter(buffer0, buffer1, buffer2, buffer3, buffer4, buffer5, real_of(words_[0]), float3(real_of(words_[1]), real_of(words_[2]), real_of(words_[3])), index_);
}

// kernel smoke: p=buffer tiles=buffer out=buffer iz=whole from=whole
kernel void smoke(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    pyroflare_k_smoke(buffer0, buffer1, buffer2, words_[0], words_[1], index_);
}

// kernel droplets: p=buffer at=buffer out=buffer iz=whole from=whole
kernel void droplets(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    pyroflare_k_droplets(buffer0, buffer1, buffer2, words_[0], words_[1], index_);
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
