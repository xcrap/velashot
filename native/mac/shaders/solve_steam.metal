// Made by solve.py from solve_core.metal, solve_steam_core.metal and the
// packages below. Do not edit: change those and run it again.
// from 0514271c8478f30d2ef159ada8fec4f7de838e61: fluid gpusteam num solve tracesmokebox tracesmokecone tracesmokejet tracesmokelamp tracesmokelobe tracesmokeorder tracesmokesolve vec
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

constant uint tracesmokebox_ALBEDO = 8u;
constant uint tracesmokebox_BOUNCES = 1u;
constant uint tracesmokebox_DROPLET = 12u;
constant uint tracesmokebox_FLAGS = 0u;
constant float tracesmokebox_FLAT = 0.07957747154594767f;
constant uint tracesmokebox_GEE = 11u;
constant uint tracesmokebox_GROUND = 28u;
constant uint tracesmokebox_LIGHTS = 72u;
constant uint tracesmokebox_LOW32 = 0xFFFFFFFFu;
constant uint tracesmokebox_MEAN = 19u;
constant uint tracesmokebox_PHASE = 56u;
constant uint tracesmokebox_ROW = 12u;
constant uint tracesmokebox_ROWS = 80u;
constant uint tracesmokebox_SCRATCH = 64u;
constant uint tracesmokebox_SEED = 0u;
constant uint tracesmokebox_SHADOWS = 74u;
constant uint tracesmokebox_SHAPES = 73u;
constant uint tracesmokebox_SKY = 24u;
constant uint tracesmokebox_SUN = 16u;
constant uint tracesmokebox_SUNLIGHT = 20u;
constant uint tracesmokebox_SUNNY = 3u;
constant uint tracesmokebox_combustion = 2048u;
constant uint tracesmokebox_impact = 256u;
constant uint tracesmokebox_steamOnly = 32u;
constant uint tracesmokecone_CELLS = 13u;
constant uint tracesmokecone_COUNT = 15u;
constant uint tracesmokecone_HEAD = 256u;
constant uint tracesmokecone_HEARTHS = 14u;
constant uint tracesmokecone_LEVELS = 3u;
constant uint tracesmokecone_LOOK = 48u;
constant uint tracesmokecone_LOW = 4u;
constant uint tracesmokecone_NX = 0u;
constant uint tracesmokecone_NY = 1u;
constant uint tracesmokecone_NZ = 2u;
constant uint tracesmokecone_PITCH = 10u;
constant uint tracesmokecone_ROW = 8u;
constant uint tracesmokecone_SPAN = 7u;
constant uint tracesmokecone_TABLE = 16u;
constant uint tracesmokejet_ABSORBS = 9u;
constant uint tracesmokejet_ACTIVE = 21u;
constant uint tracesmokejet_AXIS = 3u;
constant uint tracesmokejet_CELLS = 14u;
constant uint tracesmokejet_CORE = 13u;
constant uint tracesmokejet_FAR = 7u;
constant uint tracesmokejet_LENGTH = 8u;
constant uint tracesmokejet_MOST = 4u;
constant uint tracesmokejet_NEAR = 6u;
constant uint tracesmokejet_ORIGIN = 0u;
constant uint tracesmokejet_PAIR = 48u;
constant uint tracesmokejet_POSE = 28u;
constant uint tracesmokejet_P_ABSORBS = 12u;
constant uint tracesmokejet_P_AXIS = 3u;
constant uint tracesmokejet_P_CELLS = 14u;
constant uint tracesmokejet_P_CLOCK = 15u;
constant uint tracesmokejet_P_CORE = 13u;
constant uint tracesmokejet_P_FAR = 10u;
constant uint tracesmokejet_P_LENGTH = 11u;
constant uint tracesmokejet_P_LIGHT = 6u;
constant uint tracesmokejet_P_NEAR = 9u;
constant uint tracesmokejet_P_SHEATH = 16u;
constant uint tracesmokejet_P_SPEED = 19u;
constant uint tracesmokejet_P_X = 20u;
constant uint tracesmokejet_P_Y = 23u;
constant uint tracesmokejet_RADIANCE = 10u;
constant uint tracesmokejet_ROW = 24u;
constant uint tracesmokejet_SEED = 15u;
constant uint tracesmokejet_SHEATH = 18u;
constant uint tracesmokejet_SPEED = 17u;
constant uint tracesmokejet_TIME = 16u;
constant uint tracesmokelamp_AREA = 3u;
constant uint tracesmokelamp_AXIS = 4u;
constant uint tracesmokelamp_DOOR_U = 21u;
constant uint tracesmokelamp_DOOR_V = 22u;
constant uint tracesmokelamp_FLUX = 8u;
constant uint tracesmokelamp_FRONT = 19u;
constant uint tracesmokelamp_HIGH = 32u;
constant uint tracesmokelamp_INNER = 11u;
constant uint tracesmokelamp_KIND = 18u;
constant uint tracesmokelamp_OUTER = 7u;
constant uint tracesmokelamp_PACKED = 10u;
constant uint tracesmokelamp_PLACE = 0u;
constant uint tracesmokelamp_PROFILE = 20u;
constant uint tracesmokelamp_ROW = 24u;
constant uint tracesmokelamp_SOFT = 23u;
constant uint tracesmokelamp_TABLE = 1024u;
constant uint tracesmokelamp_U = 12u;
constant uint tracesmokelamp_V = 15u;
constant uint tracesmokelamp_WIDE = 32u;
constant uint tracesmokeorder_SMOKE = 256u;
constant uint tracesmokeorder_STEPS = 18u;
constant uint tracesmokeorder_TURNS = 10u;
constant uint tracesmokesolve_AIR = 0u;
constant uint tracesmokesolve_BATCHES = 16u;
constant uint tracesmokesolve_BLOCKED_AT = 10u;
constant uint tracesmokesolve_BUSY_AT = 45u;
constant uint tracesmokesolve_CELLS = 11u;
constant uint tracesmokesolve_CONE = 16u;
constant uint tracesmokesolve_EYE = 37u;
constant float tracesmokesolve_FARTHEST = 65000.0f;
constant uint tracesmokesolve_FINE_AT = 44u;
constant uint tracesmokesolve_FLOW_AT = 35u;
constant uint tracesmokesolve_FOG = 1u;
constant uint tracesmokesolve_FX = 12u;
constant uint tracesmokesolve_GROUPS = 4u;
constant uint tracesmokesolve_JETS = 5u;
constant uint tracesmokesolve_JETS_AT = 6u;
constant uint tracesmokesolve_LAMPS = 7u;
constant uint tracesmokesolve_LAMPS_AT = 8u;
constant uint tracesmokesolve_LANES = 9u;
constant uint tracesmokesolve_LAST_AT = 34u;
constant uint tracesmokesolve_LAYERS = 3u;
constant uint tracesmokesolve_LOOK = 48u;
constant uint tracesmokesolve_LOW = 15u;
constant uint tracesmokesolve_MEDIUM_AT = 32u;
constant uint tracesmokesolve_NX = 0u;
constant uint tracesmokesolve_NY = 1u;
constant uint tracesmokesolve_NZ = 2u;
constant uint tracesmokesolve_ORDERS_AT = 33u;
constant uint tracesmokesolve_PACKETS = 43u;
constant uint tracesmokesolve_PACKETS_AT = 36u;
constant uint tracesmokesolve_POWER = 30u;
constant uint tracesmokesolve_SKIES = 12u;
constant uint tracesmokesolve_SMOKE_AT = 31u;
constant uint tracesmokesolve_SPAN = 18u;
constant uint tracesmokesolve_STEP = 21u;
constant uint tracesmokesolve_STRATA = 64u;
constant uint tracesmokesolve_TABLES_AT = 9u;
constant uint tracesmokesolve_TURNS = 40u;
constant uint tracesmokesolve_WALL = 2u;
constant uint tracesmokesolve_ZENITH = 27u;

// The light in dense smoke: what works in another way on the GPU than in the packages
// tracesmokecone, tracesmokeorder and tracesmokesolve. All other kernels come from there.

// Random numbers start from 64 bits.
static ulong num_hash(ulong x) {
    ulong z = x + 0x9E3779B97F4A7C15ul;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ul;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBul;
    return z ^ (z >> 31);
}
static ulong num_hash2(ulong a, ulong b) { return num_hash(num_hash(a) ^ b); }
static ulong num_mix64(ulong x) {
    ulong a = (x ^ (x >> 33)) * 0xFF51AFD7ED558CCDul, b = (a ^ (a >> 33)) * 0xC4CEB9FE1A85EC53ul;
    return b ^ (b >> 33);
}
template <typename R_> static void tracesmokebox_begin(R_ r, ulong seed, uint salt) {
    uint s = uint(num_mix64(num_hash2(seed, salt)));
    r[0] = s ? s : 1;
}

// What packets leave, in fixed point with 64 bits, so that every order of the threads gives
// the same sums. The first word holds how many units make 1, and the sums start at word 2.
static void tracesmokesolve_plus(device uint *out, uint at, float3 v) {
    for (uint k = 0; k < 3; k++) {
        ulong units = ulong(long(rint(v[k] * real_of(out[0]))));
        device atomic_uint *sum = (device atomic_uint *)(out + 2 + 2 * (at + k));
        uint low = uint(units), high = uint(units >> 32), old = atomic_fetch_add_explicit(sum, low, memory_order_relaxed);
        if (old + low < old) high++;
        if (high) atomic_fetch_add_explicit(sum + 1, high, memory_order_relaxed);
    }
}

struct tracesmokebox_Phase {
    float narrow;
    float wide;
    float alpha;
    float share;
    float norm;
    float g;
    bool wet;
};

struct tracesmokejet_Spot {
    float x;
    float y;
    float z;
    float r;
    float g;
    float b;
    float odds;
};

struct tracesmokejet_Span {
    float start;
    float end;
};

struct tracesmokelamp_Beam {
    float x;
    float y;
    float z;
    float far;
    float r;
    float g;
    float b;
};

struct tracesmokelobe_Lobes {
    float narrow;
    float wide;
    float share;
};

struct tracesmokebox_Span {
    float start;
    float end;
};

struct tracesmokebox_Four {
    float r;
    float g;
    float b;
    float a;
};

template <typename W_>
static float3 tracesmokebox_whiteness(W_ w, uint s) {
    float3 a = vec_load(w, s + tracesmokebox_ALBEDO);
    a = float3(num_clamp(a.x, 0.0f, 0.999f), num_clamp(a.y, 0.0f, 0.999f), num_clamp(a.z, 0.0f, 0.999f));
    if (a.x + a.y + a.z < 0.0001f) {
        return float3(0.92f, 0.93f, 0.95f);
    }
    return a;
}

static float vec_length(float3 a) {
    return sqrt(vec_dot(a, a));
}

template <typename P_>
static float tracesmokecone_real(P_ p, uint at) {
    return real_of(p[at]);
}

static float3 tracesmokebox_gray(float x) {
    return float3(x, x, x);
}

template <typename P_>
far_call static float tracesmokecone_level(P_ p, uint base, uint size, uint l, float u, float v, float t) {
    uint b = tracesmokecone_TABLE + l * 4u;
    uint nx = p[b];
    uint ny = p[b + 1u];
    uint nz = p[b + 2u];
    float x = u * float(nx) + 0.5f;
    float y = v * float(ny) + 0.5f;
    float z = t * float(nz) + 0.5f;
    if (x < 0.0f || y < 0.0f || z < 0.0f) {
        return 0.0f;
    }
    uint ix = uint(x);
    uint iy = uint(y);
    uint iz = uint(z);
    if (ix > nx || iy > ny || iz > nz) {
        return 0.0f;
    }
    x = x - float(ix);
    y = y - float(iy);
    z = z - float(iz);
    uint from = base + p[b + 3u] * size;
    uint row = nx * size;
    uint sheet = nx * ny * size;
    if (((((ix > 0u && iy > 0u) && iz > 0u) && ix < nx) && iy < ny) && iz < nz) {
        uint at = from + ((iz - 1u) * ny + iy - 1u) * row + (ix - 1u) * size;
        float a = real_of(p[at]);
        a = a + (real_of(p[at + size]) - a) * x;
        float c = real_of(p[at + row]);
        c = c + (real_of(p[at + row + size]) - c) * x;
        a = a + (c - a) * y;
        at = at + sheet;
        float d = real_of(p[at]);
        d = d + (real_of(p[at + size]) - d) * x;
        c = real_of(p[at + row]);
        c = c + (real_of(p[at + row + size]) - c) * x;
        d = d + (c - d) * y;
        return a + (d - a) * z;
    }
    float sum = 0.0f;
    for (uint k = 0u; k < 8u; k++) {
        uint i = ix + (k & 1u);
        uint j = iy + ((k >> 1u) & 1u);
        uint m = iz + (k >> 2u);
        if (((((i > 0u && j > 0u) && m > 0u) && i <= nx) && j <= ny) && m <= nz) {
            float wx = 1.0f - x;
            if ((k & 1u) > 0u) {
                wx = x;
            }
            float wy = 1.0f - y;
            if ((k & 2u) > 0u) {
                wy = y;
            }
            float wz = 1.0f - z;
            if ((k & 4u) > 0u) {
                wz = z;
            }
            sum = sum + real_of(p[from + ((m - 1u) * ny + j - 1u) * row + (i - 1u) * size]) * wx * wy * wz;
        }
    }
    return sum;
}

template <typename P_>
static float tracesmokecone_look(P_ p, uint base, uint size, float lod, float u, float v, float t) {
    float most = float(p[tracesmokecone_LEVELS] - 1u);
    if (lod >= most) {
        return tracesmokecone_level(p, base, size, p[tracesmokecone_LEVELS] - 1u, u, v, t);
    }
    if (lod <= 0.0f) {
        return tracesmokecone_level(p, base, size, 0u, u, v, t);
    }
    uint l = uint(lod);
    float a = tracesmokecone_level(p, base, size, l, u, v, t);
    float f = lod - float(l);
    if (f == 0.0f) {
        return a;
    }
    return a + (tracesmokecone_level(p, base, size, l + 1u, u, v, t) - a) * f;
}

template <typename W_>
static float tracesmokelamp_real(W_ w, uint at) {
    return real_of(w[at]);
}

template <typename W_>
static bool tracesmokelamp_visible(W_ w, uint s, float3 p, uint lamp) {
    if (w[s + tracesmokebox_SHADOWS] == 0u) {
        return true;
    }
    uint grid = s + w[s + tracesmokebox_SHADOWS];
    float3 base = vec_load(w, grid + 3u);
    float3 scale = vec_load(w, grid + 6u);
    float3 q = vec_scale(vec_sub(p, base), scale);
    uint x = uint(num_clamp(q.x, 0.0f, float(w[grid] - 1u)));
    uint y = uint(num_clamp(q.y, 0.0f, float(w[grid + 1u] - 1u)));
    uint z = uint(num_clamp(q.z, 0.0f, float(w[grid + 2u] - 1u)));
    return (uint(real_of(w[grid + 9u + (z * w[grid + 1u] + y) * w[grid] + x])) & (1u << lamp)) == 0u;
}

template <typename P_>
static float tracesmokecone_cone(P_ p, float3 x, float3 d, float far) {
    float cell = real_of(p[tracesmokecone_PITCH + 1u]);
    float sx = 1.0f / real_of(p[tracesmokecone_SPAN]);
    float sy = 1.0f / real_of(p[tracesmokecone_SPAN + 1u]);
    float sz = 1.0f / real_of(p[tracesmokecone_SPAN + 2u]);
    float ux = (x.x - real_of(p[tracesmokecone_LOW])) * sx;
    float uy = (x.y - real_of(p[tracesmokecone_LOW + 1u])) * sy;
    float uz = (x.z - real_of(p[tracesmokecone_LOW + 2u])) * sz;
    float vx = d.x * sx;
    float vy = d.y * sy;
    float vz = d.z * sz;
    float off = 0.0f;
    float ds = cell * 0.75f;
    float tau = 0.0f;
    float run = -0.41503749927884376f;
    for (uint j = 0u; j < 30u; j++) {
        if (off >= far || tau >= 56.0f) {
            return tau;
        }
        float step = num_min(ds, far - off);
        float k = off + 0.5f * step;
        float u = ux + vx * k;
        float v = uy + vy * k;
        float t = uz + vz * k;
        if (u < 0.0f || v < 0.0f || t < 0.0f || u > 1.0f || v > 1.0f || t > 1.0f) {
            return tau;
        }
        float lod = num_min(num_max(run, 0.0f), 6.0f);
        if (step < ds) {
            lod = num_clamp(num_log2(num_max(step / cell, 1.0f)), 0.0f, 6.0f);
        }
        tau = tau + tracesmokecone_look(p, tracesmokecone_HEAD, 1u, lod, u, v, t) * step;
        off = off + step;
        ds = ds * 1.24f;
        run = run + 0.3103401206121505f;
    }
    return tau;
}

static float tracesmokebox_luma(float3 c) {
    return 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z;
}

static float tracesmokebox_smooth(float a, float b, float x) {
    float t = num_clamp01((x - a) / (b - a));
    return t * t * (3.0f - 2.0f * t);
}

static float3 vec_unit(float3 a) {
    float n = vec_length(a);
    if (n < 1.2e-38f) {
        return float3(0.0f, 0.0f, 0.0f);
    }
    return vec_mul(a, 1.0f / n);
}

static float tracesmokelamp_door(float width, float x) {
    if (!(width > 0.0f)) {
        return 1.0f;
    }
    return 1.0f - tracesmokebox_smooth(width - num_min(0.012f, width * 0.1f), width, num_abs(x));
}

template <typename W_>
static float tracesmokelamp_projected(W_ w, uint table, float x, float y) {
    float u = num_clamp(x * float(tracesmokelamp_WIDE) - 0.5f, 0.0f, float(tracesmokelamp_WIDE) - 1.0f);
    float v = num_clamp(y * float(tracesmokelamp_HIGH) - 0.5f, 0.0f, float(tracesmokelamp_HIGH) - 1.0f);
    uint i = uint(u);
    uint j = uint(v);
    uint right = i;
    uint down = j;
    if (i + 1u < tracesmokelamp_WIDE) {
        right = i + 1u;
    }
    if (j + 1u < tracesmokelamp_HIGH) {
        down = j + 1u;
    }
    float a = num_mix(real_of(w[table + j * tracesmokelamp_WIDE + i]), real_of(w[table + j * tracesmokelamp_WIDE + right]), u - float(i));
    float b = num_mix(real_of(w[table + down * tracesmokelamp_WIDE + i]), real_of(w[table + down * tracesmokelamp_WIDE + right]), u - float(i));
    return num_max(0.0f, num_mix(a, b, v - float(j)));
}

template <typename W_>
static float tracesmokelamp_cell(W_ w, uint at, int x, int y) {
    int n = int(tracesmokelamp_WIDE);
    int i = x % n;
    if (i < int(0u)) {
        i = i + n;
    }
    int j = y;
    if (j < int(0u)) {
        j = int(0u);
    }
    if (j >= int(tracesmokelamp_HIGH)) {
        j = int(tracesmokelamp_HIGH) - int(1u);
    }
    return real_of(w[at + uint(j) * tracesmokelamp_WIDE + uint(i)]);
}

template <typename W_>
static float tracesmokelamp_gain(W_ w, uint at, uint table, float3 way) {
    float down = vec_dot(way, vec_load(w, at + tracesmokelamp_AXIS));
    float x = vec_dot(way, vec_load(w, at + tracesmokelamp_U));
    float y = vec_dot(way, vec_load(w, at + tracesmokelamp_V));
    float turn = 0.0f;
    if (x * x + y * y > 1e-12f) {
        turn = num_atan2(y, x) / num_tau();
    }
    if (turn < 0.0f) {
        turn = turn + 1.0f;
    }
    float u = turn * float(tracesmokelamp_WIDE) - 0.5f;
    float v = num_acos(num_clamp(down, -1.0f, 1.0f)) / num_pi() * float(tracesmokelamp_HIGH) - 0.5f;
    float fx = num_floor(u);
    float fy = num_floor(v);
    int i = int(fx);
    int j = int(fy);
    int one = int(1u);
    float a = num_mix(tracesmokelamp_cell(w, table, i, j), tracesmokelamp_cell(w, table, i + one, j), u - fx);
    float b = num_mix(tracesmokelamp_cell(w, table, i, j + one), tracesmokelamp_cell(w, table, i + one, j + one), u - fx);
    return num_max(0.0f, num_mix(a, b, v - fy));
}

template <typename W_>
far_call static float tracesmokelamp_shape(W_ w, uint at, uint tables, float3 way) {
    float mu = 0.0f - vec_dot(way, vec_load(w, at + tracesmokelamp_AXIS));
    float outer = real_of(w[at + tracesmokelamp_OUTER]);
    float k = 1.0f;
    if (outer >= 0.0f) {
        if (mu <= outer) {
            return 0.0f;
        }
        k = tracesmokebox_smooth(outer, real_of(w[at + tracesmokelamp_INNER]), mu);
    }
    uint profile = w[at + tracesmokelamp_PROFILE];
    if (w[at + tracesmokelamp_KIND] == 1u) {
        if ((w[at + tracesmokelamp_FRONT] != 0u) && mu <= 0.0f) {
            return 0.0f;
        }
        k = k * num_abs(mu);
        if (outer >= 0.0f) {
            float x = 0.0f - vec_dot(way, vec_unit(vec_load(w, at + tracesmokelamp_U))) / mu;
            float y = 0.0f - vec_dot(way, vec_unit(vec_load(w, at + tracesmokelamp_V))) / mu;
            k = k * tracesmokelamp_door(real_of(w[at + tracesmokelamp_DOOR_U]), x) * tracesmokelamp_door(real_of(w[at + tracesmokelamp_DOOR_V]), y);
            if ((profile != 0u) && k > 0.0f) {
                float half_ = 0.5f * outer / sqrt(num_max(1e-20f, 1.0f - outer * outer));
                k = k * tracesmokelamp_projected(w, tables + (profile - 1u) * tracesmokelamp_TABLE, 0.5f + half_ * x, 0.5f - half_ * y);
            }
        }
        if (w[at + tracesmokelamp_SOFT] != 0u) {
            k = k * 0.25f;
        }
    } else if (profile != 0u) {
        k = k * tracesmokelamp_gain(w, at, tables + (profile - 1u) * tracesmokelamp_TABLE, vec_mul(way, -1.0f));
    }
    return k;
}

template <typename P_>
static float tracesmokecone_beam(P_ p, uint at, float3 ld, float square, float cell) {
    float area = real_of(p[at + 3u]);
    float outer = real_of(p[at + 7u]);
    float mu = 0.0f - vec_dot(vec_load(p, at + 4u), ld);
    float k = 1.0f;
    if (p[tracesmokecone_LOOK + tracesmokebox_SHAPES] != 0u) {
        uint first = tracesmokecone_LOOK + p[tracesmokecone_LOOK + tracesmokebox_SHAPES];
        uint slot = (at - tracesmokecone_LOOK - tracesmokebox_ROWS) / tracesmokebox_ROW;
        k = tracesmokelamp_shape(p, first + slot * tracesmokelamp_ROW, first + tracesmokelamp_PACKED * tracesmokelamp_ROW, ld);
        if ((area > 0.0f && (p[first + slot * tracesmokelamp_ROW + tracesmokelamp_KIND] == 0u)) && outer >= 0.0f) {
            k = k * num_max(mu, 0.0f);
        }
    } else if (outer >= 0.0f) {
        k = tracesmokebox_smooth(outer, real_of(p[at + 11u]), mu);
        if (area > 0.0f) {
            k = k * num_max(mu, 0.0f);
        }
    }
    float soft = num_max(num_abs(area), cell * cell * 4.0f);
    if (area > 0.0f) {
        k = k * area;
    }
    return k / (square + soft);
}

static float3 tracesmokecone_exp3(float a, float x, float y, float z) {
    return float3(num_exp(0.0f - a * x), num_exp(0.0f - a * y), num_exp(0.0f - a * z));
}

template <typename P_, typename NONE_, typename OUT_>
static void tracesmokecone_k_direct(P_ p, NONE_ none, OUT_ out, uint iz, uint to, uint index_) {
    uint nx = p[tracesmokecone_NX];
    uint ny = p[tracesmokecone_NY];
    uint kind = none[0u];
    uint flags = p[tracesmokecone_LOOK + tracesmokebox_FLAGS];
    bool dry = (flags & tracesmokebox_steamOnly) == 0u;
    bool burning = (flags & tracesmokebox_combustion) > 0u;
    float3 white = tracesmokebox_whiteness(p, tracesmokecone_LOOK);
    float3 square4 = vec_scale(vec_scale(white, white), vec_scale(white, white));
    float3 span = vec_load(p, tracesmokecone_SPAN);
    float long_ = vec_length(span);
    float cell = real_of(p[tracesmokecone_PITCH + 1u]);
    float3 sun = vec_load(p, tracesmokecone_LOOK + tracesmokebox_SUN);
    float3 sunlight = vec_load(p, tracesmokecone_LOOK + tracesmokebox_SUNLIGHT);
    float3 sky = vec_load(p, tracesmokecone_LOOK + tracesmokebox_SKY);
    float3 ground = vec_load(p, tracesmokecone_LOOK + tracesmokebox_GROUND);
    bool strong = kind == 2u;
    float soft2 = num_max(cell * cell * 18.0f, 0.004f * long_ * long_);
    float wide = 0.22f;
    float wider = 0.06f;
    float3 tint = vec_scale(white, white);
    if (burning) {
        soft2 = num_max(cell * cell * 6.0f, 0.0012f * long_ * long_);
        wide = 0.55f;
        wider = 0.2f;
        tint = vec_scale(white, vec_add(tracesmokebox_gray(0.5f), vec_mul(white, 0.5f)));
    }
    float round = 4.0f * num_pi();
    uint at_ = index_;
    uint i = at_;
    for (uint once_ = 0u; once_ < 1u; once_++) {
        uint at = to + i * 12u;
        for (uint k = 0u; k < 12u; k++) {
            out[at + k] = 0u;
        }
        float sigma = real_of(p[tracesmokecone_HEAD + iz * nx * ny + i]);
        if (sigma >= 0.0001f) {
            float u = (float(i % nx) + 0.5f) / float(nx);
            float v = (float(i / nx) + 0.5f) / float(ny);
            float t = (float(iz) + 0.5f) / float(p[tracesmokecone_NZ]);
            float above = 0.0f;
            float below = 0.0f;
            float beside = 0.0f;
            for (uint j = 0u; j < 5u; j++) {
                float l = float(j);
                float r = cell * 1.35f * float(1u << j);
                above = above + r * tracesmokecone_look(p, tracesmokecone_HEAD, 1u, l, u, v + r / span.y, t);
                below = below + r * tracesmokecone_look(p, tracesmokecone_HEAD, 1u, l, u, v - r / span.y, t);
                beside = beside + r * 0.25f * (tracesmokecone_look(p, tracesmokecone_HEAD, 1u, l, u, v, t + r / span.z) + tracesmokecone_look(p, tracesmokecone_HEAD, 1u, l, u, v, t - r / span.z) + tracesmokecone_look(p, tracesmokecone_HEAD, 1u, l, u + r / span.x, v, t) + tracesmokecone_look(p, tracesmokecone_HEAD, 1u, l, u - r / span.x, v, t));
            }
            float openSky = num_clamp(num_exp(-0.34f * above) * 0.62f + num_exp(-0.3f * beside) * 0.38f, 0.0f, 1.0f);
            float openLow = num_exp(-0.42f * below);
            float3 x = float3(real_of(p[tracesmokecone_LOW]) + u * span.x, real_of(p[tracesmokecone_LOW + 1u]) + v * span.y, real_of(p[tracesmokecone_LOW + 2u]) + t * span.z);
            float3 hot = tracesmokebox_gray(0.0f);
            float3 more = tracesmokebox_gray(0.0f);
            float3 lean = tracesmokebox_gray(0.0f);
            float all = 0.0f;
            float kept = 0.0f;
            if ((p[tracesmokecone_LOOK + tracesmokebox_SUNNY] != 0u) && tracesmokelamp_visible(p, tracesmokecone_LOOK, x, 0u)) {
                float tau = tracesmokecone_cone(p, x, sun, long_);
                float k = num_exp(0.0f - tau);
                float3 e = vec_scale(sunlight, white);
                float y = tracesmokebox_luma(e);
                hot = vec_mul(e, k);
                lean = vec_mul(sun, y * k);
                if (strong) {
                    more = vec_mul(vec_scale(sunlight, square4), num_max(num_exp(-0.3f * tau) - k, 0.0f) * 0.16f);
                }
                all = y;
                kept = y * k;
            }
            for (uint j = 0u, j_end = p[tracesmokecone_LOOK + tracesmokebox_LIGHTS]; j < j_end; j++) {
                if (!tracesmokelamp_visible(p, tracesmokecone_LOOK, x, j + 1u)) {
                    continue;
                }
                uint q = tracesmokecone_LOOK + tracesmokebox_ROWS + j * tracesmokebox_ROW;
                float3 way = vec_sub(vec_load(p, q), x);
                float d2 = vec_dot(way, way);
                float far = sqrt(num_max(d2, 1e-06f));
                way = vec_mul(way, 1.0f / far);
                float gain = tracesmokecone_beam(p, q, way, d2, cell);
                if (gain > 0.0f) {
                    float3 flux = vec_load(p, q + 8u);
                    float tau = tracesmokecone_cone(p, x, way, far);
                    float k = num_exp(0.0f - tau);
                    float3 e = vec_mul(vec_scale(flux, white), gain);
                    float y = tracesmokebox_luma(e);
                    hot = vec_add(hot, vec_mul(e, k));
                    lean = vec_add(lean, vec_mul(way, y * k));
                    if (strong) {
                        more = vec_add(more, vec_mul(vec_scale(flux, square4), gain * num_max(num_exp(-0.3f * tau) - k, 0.0f) * 0.16f));
                    }
                    all = all + y;
                    kept = kept + y * k;
                }
            }
            if (dry) {
                for (uint j = 0u, j_end = p[tracesmokecone_COUNT]; j < j_end; j++) {
                    uint q = p[tracesmokecone_HEARTHS] + j * tracesmokecone_ROW;
                    float3 way = vec_sub(vec_load(p, q), x);
                    float d2 = vec_dot(way, way);
                    float far = sqrt(num_max(d2, 1e-06f));
                    way = vec_mul(way, 1.0f / far);
                    float3 power = vec_load(p, q + 3u);
                    float tau = tracesmokecone_cone(p, x, way, far);
                    float k = num_exp(0.0f - tau);
                    float gain = 1.0f / (d2 + real_of(p[q + 6u]) + soft2);
                    float3 e = vec_mul(vec_scale(power, white), gain);
                    float y = tracesmokebox_luma(e);
                    hot = vec_add(hot, vec_mul(e, k));
                    lean = vec_add(lean, vec_mul(way, y * k));
                    if (strong) {
                        float3 a = tracesmokecone_exp3(tau, 0.28f, 0.36f, 0.48f);
                        float3 b = tracesmokecone_exp3(tau, 0.11f, 0.16f, 0.26f);
                        float3 c = float3(num_max(a.x - k, 0.0f) * wide + num_max(b.x - k, 0.0f) * wider, num_max(a.y - k, 0.0f) * wide + num_max(b.y - k, 0.0f) * wider, num_max(a.z - k, 0.0f) * wide + num_max(b.z - k, 0.0f) * wider);
                        more = vec_add(more, vec_mul(vec_scale(vec_scale(power, tint), c), gain));
                    }
                    all = all + y;
                    kept = kept + y * k;
                }
            }
            float3 cool = vec_mul(vec_scale(white, vec_add(vec_mul(sky, openSky), vec_mul(ground, openLow))), 0.5f);
            float full = 1.0f - num_exp(0.0f - sigma * cell);
            if (strong) {
                float share = 0.0f;
                if (all > 1e-06f) {
                    share = num_clamp(kept / all, 0.0f, 1.0f);
                }
                vec_store(out, at, vec_mul(vec_add(cool, vec_mul(more, 1.0f / round)), full));
                vec_store(out, at + 4u, vec_mul(hot, full / round));
                out[at + 7u] = word_of(share);
                vec_store(out, at + 8u, vec_mul(lean, full / num_max(kept, 1e-05f)));
                out[at + 11u] = word_of(full);
            } else {
                lean.y = lean.y + num_pi() * (tracesmokebox_luma(vec_scale(sky, white)) * openSky - tracesmokebox_luma(vec_scale(ground, white)) * openLow);
                vec_store(out, at, vec_mul(vec_add(cool, vec_mul(hot, 1.0f / round)), full));
                vec_store(out, at + 4u, vec_mul(lean, full / round));
                out[at + 7u] = word_of(openSky);
            }
            out[at + 3u] = word_of(full);
        }
    }
}

static float tracesmokecone_weight(float c, uint k) {
    if (k == 0u) {
        return c * 0.56f;
    }
    if (k == 1u) {
        return num_pow(c, 2.2f) * 0.48f;
    }
    if (k == 2u) {
        return num_pow(c, 4.5f) * 0.4f;
    }
    if (k == 3u) {
        return num_pow(c, 9.0f) * 0.3f;
    }
    if (k == 4u) {
        return num_pow(c, 18.0f) * 0.22f;
    }
    return num_pow(c, 36.0f) * 0.15f;
}

template <typename P_>
static float3 tracesmokecone_lights(P_ p, uint base, float lod, float u, float v, float t) {
    return float3(tracesmokecone_look(p, base, 4u, lod, u, v, t), tracesmokecone_look(p, base + 1u, 4u, lod, u, v, t), tracesmokecone_look(p, base + 2u, 4u, lod, u, v, t));
}

static float tracesmokecone_lodOf(uint k) {
    if (k == 0u) {
        return 0.9f;
    }
    if (k == 1u) {
        return 1.6f;
    }
    if (k == 2u) {
        return 2.4f;
    }
    if (k == 3u) {
        return 3.3f;
    }
    if (k == 4u) {
        return 4.2f;
    }
    return 5.1f;
}

static float tracesmokecone_wideOf(uint k) {
    if (k == 0u) {
        return 1.86606598f;
    }
    if (k == 1u) {
        return 3.03143311f;
    }
    if (k == 2u) {
        return 5.27803183f;
    }
    if (k == 3u) {
        return 9.84915543f;
    }
    if (k == 4u) {
        return 18.3791733f;
    }
    return 34.2967491f;
}

static float tracesmokecone_barOf(uint k) {
    if (k == 0u) {
        return 0.410534531f;
    }
    if (k == 1u) {
        return 0.666915298f;
    }
    return 1.0f;
}

static float tracesmokecone_leanOf(uint k) {
    if (k == 0u) {
        return 0.380800009f;
    }
    if (k == 1u) {
        return 0.221952006f;
    }
    if (k == 2u) {
        return 0.125772804f;
    }
    if (k == 3u) {
        return 0.0641441271f;
    }
    if (k == 4u) {
        return 0.0319865383f;
    }
    return 0.0148301227f;
}

template <typename P_, typename EXTRA_, typename OUT_>
static void tracesmokecone_k_cascade(P_ p, EXTRA_ extra, OUT_ out, uint iz, uint to, uint many, uint index_) {
    uint nx = p[tracesmokecone_NX];
    uint ny = p[tracesmokecone_NY];
    uint kind = extra[0u];
    bool fine = extra[1u] != 0u;
    uint flags = p[tracesmokecone_LOOK + tracesmokebox_FLAGS];
    float3 white = tracesmokebox_whiteness(p, tracesmokecone_LOOK);
    float cell = real_of(p[tracesmokecone_PITCH + 1u]);
    uint firstA = tracesmokecone_HEAD + p[tracesmokecone_CELLS];
    uint firstB = firstA + p[tracesmokecone_CELLS] * 4u;
    uint k6[18u] = {};
    float3 wc = float3(num_max(white.x, 1e-06f), num_max(white.y, 1e-06f), num_max(white.z, 1e-06f));
    for (uint k = 0u; k < 6u; k++) {
        vec_store(k6, k * 3u, float3(tracesmokecone_weight(wc.x, k), tracesmokecone_weight(wc.y, k), tracesmokecone_weight(wc.z, k)));
    }
    uint at_ = index_;
    uint i = at_;
    uint at = to + i * 8u;
    for (uint k = 0u; k < 8u; k++) {
        out[at + k] = 0u;
    }
    uint c = iz * nx * ny + i;
    if (many > 2u) {
        out[at + 3u] = extra[2u + c];
    }
    if (real_of(p[tracesmokecone_HEAD + c]) >= 0.0001f) {
        float u = (float(i % nx) + 0.5f) / float(nx);
        float v = (float(i / nx) + 0.5f) / float(ny);
        float t = (float(iz) + 0.5f) / float(p[tracesmokecone_NZ]);
        float full = real_of(p[firstA + c * 4u + 3u]);
        float w = num_max(full, 1e-05f);
        float3 a = vec_mul(vec_load(p, firstA + c * 4u), 1.0f / w);
        float3 b = vec_mul(vec_load(p, firstB + c * 4u), 1.0f / w);
        if (kind == 1u) {
            float3 near = vec_mul(tracesmokecone_lights(p, firstA, 2.4f, u, v, t), 1.0f / num_max(tracesmokecone_look(p, firstA + 3u, 4u, 2.4f, u, v, t), 0.0001f));
            float3 wide = vec_mul(tracesmokecone_lights(p, firstA, 4.0f, u, v, t), 1.0f / num_max(tracesmokecone_look(p, firstA + 3u, 4u, 4.0f, u, v, t), 0.0001f));
            near = vec_mul(vec_scale(near, white), 0.45f * (1.0f - num_exp(0.0f - tracesmokecone_look(p, tracesmokecone_HEAD, 1u, 2.4f, u, v, t) * cell * 5.2f)));
            wide = vec_mul(vec_scale(wide, vec_scale(white, white)), 0.25f * (1.0f - num_exp(0.0f - tracesmokecone_look(p, tracesmokecone_HEAD, 1u, 4.0f, u, v, t) * cell * 16.0f)));
            a = vec_add(a, vec_add(near, wide));
        } else {
            bool strong = kind == 2u;
            float deep = 0.0f;
            float scale = cell;
            if (strong) {
                scale = cell * 1.4f;
                float tau = 0.0f - num_log(num_max(real_of(p[firstB + c * 4u + 3u]), 1e-05f));
                deep = 0.15f * num_max(tau - 1.2f, 0.0f);
                if ((flags & tracesmokebox_steamOnly) > 0u) {
                    deep = 0.28f * num_max(tau - 1.2f, 0.0f);
                }
                if (fine) {
                    deep = 0.44f * num_max(tau - 1.0f, 0.0f);
                }
            }
            float3 sum = tracesmokebox_gray(0.0f);
            float3 lean = tracesmokebox_gray(0.0f);
            for (uint k = 0u; k < 6u; k++) {
                float lod = tracesmokecone_lodOf(k);
                float m = tracesmokecone_look(p, firstA + 3u, 4u, lod, u, v, t);
                if (m >= 0.0001f) {
                    float3 cold = vec_mul(tracesmokecone_lights(p, firstA, lod, u, v, t), 1.0f / m);
                    float3 hot = vec_mul(tracesmokecone_lights(p, firstB, lod, u, v, t), 1.0f / m);
                    float caught = 1.0f - num_exp(0.0f - tracesmokecone_look(p, tracesmokecone_HEAD, 1u, lod, u, v, t) * scale * tracesmokecone_wideOf(k));
                    if (strong) {
                        float bar = num_exp(0.0f - deep * tracesmokecone_barOf(k));
                        if (fine) {
                            cold = vec_mul(cold, num_mix(1.0f, bar, tracesmokebox_smooth(0.1f, 0.55f, (cold.x - cold.z) / num_max(cold.x + cold.z, 1e-05f))));
                        }
                        cold = vec_add(cold, vec_mul(hot, bar));
                    } else {
                        lean = vec_add(lean, vec_mul(hot, tracesmokecone_leanOf(k) * caught));
                    }
                    sum = vec_add(sum, vec_mul(vec_scale(cold, vec_load(k6, k * 3u)), caught));
                }
            }
            if (kind == 4u) {
                a = sum;
                b = lean;
            } else {
                a = vec_add(a, sum);
            }
        }
        vec_store(out, at, vec_mul(a, full));
        vec_store(out, at + 4u, vec_mul(b, full));
        out[at + 7u] = word_of(full);
    }
}

template <typename P_>
static float tracesmokeorder_real(P_ p, uint at) {
    return real_of(p[at]);
}

static uint tracesmokecone_at2(uint i, uint n) {
    if (i < n) {
        return i;
    }
    return n - 1u;
}

template <typename P_, typename BLOCKED_, typename OUT_>
static void tracesmokeorder_k_orderFirst(P_ p, BLOCKED_ blocked, OUT_ out, uint iz, uint to, uint many, uint index_) {
    uint nx = p[tracesmokecone_NX];
    uint ny = p[tracesmokecone_NY];
    uint nz = p[tracesmokecone_NZ];
    uint hx = (nx + 1u) / 2u;
    uint hy = (ny + 1u) / 2u;
    uint hz = (nz + 1u) / 2u;
    uint look = tracesmokecone_LOOK;
    float3 span = vec_load(p, tracesmokecone_SPAN);
    float3 low = vec_load(p, tracesmokecone_LOW);
    float long_ = vec_length(span);
    float cell = real_of(p[tracesmokecone_PITCH + 1u]);
    float3 white = tracesmokebox_whiteness(p, look);
    bool dry = (p[look + tracesmokebox_FLAGS] & tracesmokebox_steamOnly) == 0u;
    float soft2 = num_max(cell * cell * 18.0f, 0.004f * long_ * long_);
    uint at_ = index_;
    uint i = at_;
    for (uint once_ = 0u; once_ < 1u; once_++) {
        uint at = to + i * 8u;
        for (uint k = 0u; k < 8u; k++) {
            out[at + k] = 0u;
        }
        float sigma = 0.0f;
        uint walls = 0u;
        for (uint k = 0u; k < 8u; k++) {
            uint x = tracesmokecone_at2(i % hx * 2u + (k & 1u), nx);
            uint y = tracesmokecone_at2(i / hx * 2u + ((k >> 1u) & 1u), ny);
            uint z = tracesmokecone_at2(iz * 2u + (k >> 2u), nz);
            uint c = (z * ny + y) * nx + x;
            sigma = sigma + real_of(p[tracesmokecone_HEAD + c]) * 0.125f;
            if (many > 1u) {
                if (real_of(blocked[c]) > 0.99f) {
                    walls = walls + 1u;
                }
            }
        }
        if (walls >= 6u) {
            out[at + 2u] = word_of(1.0f);
        } else if (sigma >= 0.0001f) {
            float3 x = float3(low.x + (float(i % hx) + 0.5f) / float(hx) * span.x, low.y + (float(i / hx) + 0.5f) / float(hy) * span.y, low.z + (float(iz) + 0.5f) / float(hz) * span.z);
            float3 sum = tracesmokebox_gray(0.0f);
            for (uint j = 0u, j_end = p[look + tracesmokebox_LIGHTS]; j < j_end; j++) {
                if (!tracesmokelamp_visible(p, look, x, j + 1u)) {
                    continue;
                }
                uint r = look + tracesmokebox_ROWS + j * tracesmokebox_ROW;
                float3 way = vec_sub(vec_load(p, r), x);
                float d2 = vec_dot(way, way);
                float far = sqrt(num_max(d2, 1e-06f));
                way = vec_mul(way, 1.0f / far);
                float gain = tracesmokecone_beam(p, r, way, d2, cell);
                if (gain > 0.0f) {
                    sum = vec_add(sum, vec_mul(vec_scale(vec_load(p, r + 8u), white), gain * num_exp(0.0f - tracesmokecone_cone(p, x, way, far))));
                }
            }
            if (dry) {
                for (uint j = 0u, j_end = p[tracesmokecone_COUNT]; j < j_end; j++) {
                    uint r = p[tracesmokecone_HEARTHS] + j * tracesmokecone_ROW;
                    float3 way = vec_sub(vec_load(p, r), x);
                    float d2 = vec_dot(way, way);
                    float far = sqrt(num_max(d2, 1e-06f));
                    sum = vec_add(sum, vec_mul(vec_scale(vec_load(p, r + 3u), white), num_exp(0.0f - tracesmokecone_cone(p, x, vec_mul(way, 1.0f / far), far)) / (d2 + real_of(p[r + 6u]) + soft2)));
                }
            }
            out[at] = word_of(sigma);
            if ((p[look + tracesmokebox_SUNNY] != 0u) && tracesmokelamp_visible(p, look, x, 0u)) {
                out[at + 1u] = word_of(num_exp(0.0f - tracesmokecone_cone(p, x, vec_load(p, look + tracesmokebox_SUN), long_)));
            }
            out[at + 3u] = word_of(1.0f);
            vec_store(out, at + 4u, sum);
        }
    }
}

template <typename Q_>
static uint tracesmokeorder_cellsOf(Q_ q) {
    return q[tracesmokecone_CELLS];
}

template <typename W_>
static float tracesmokebox_real(W_ w, uint at) {
    return real_of(w[at]);
}

template <typename W_>
static tracesmokebox_Phase tracesmokebox_phaseOf(W_ w, uint s) {
    uint a = s + tracesmokebox_PHASE;
    return tracesmokebox_Phase{real_of(w[a]), real_of(w[a + 1u]), real_of(w[a + 2u]), real_of(w[a + 3u]), real_of(w[a + 4u]), real_of(w[a + 5u]), w[a + 6u] != 0u};
}

static uint tracesmokeorder_salt(uint x, uint y, uint z) {
    return ((x * 73856093u ^ y * 19349663u) ^ z * 83492791u) & tracesmokebox_LOW32;
}

static float tracesmokeorder_low24(uint x) {
    return float((x & tracesmokebox_LOW32) >> 8u) * 5.960464477539063e-08f;
}

static float tracesmokeorder_fraction(float x) {
    return x - num_floor(x);
}

static float tracesmokebox_pickLobe(float u, float g) {
    if (num_abs(g) < 0.001f) {
        return 2.0f * u - 1.0f;
    }
    float s = (1.0f - g * g) / (1.0f - g + 2.0f * g * u);
    return num_clamp((1.0f + g * g - s * s) / (2.0f * g), -1.0f, 1.0f);
}

static float tracesmokebox_pickDraine(float uIn, float g, float a) {
    float u = num_clamp(uIn, 1e-05f, 0.99999f);
    if (g < 0.02f || a < 0.001f) {
        return tracesmokebox_pickLobe(u, g);
    }
    float g2 = g * g;
    float g3 = g * g2;
    float g4 = g2 * g2;
    float g6 = g2 * g4;
    float k = (1.0f + g2) * (1.0f + g2);
    float t1 = a * g4 - a;
    float part = a - a * g2;
    float t2 = -1296.0f * (g2 - 1.0f) * part * t1 * (4.0f * g2 + a * k);
    float t3 = 3.0f * g2 * (1.0f + g * (2.0f * u - 1.0f)) + a * (2.0f + g2 + g3 * (1.0f + 2.0f * g2) * (2.0f * u - 1.0f));
    float t4a = 432.0f * t1 * t1 * t1 + t2 + 432.0f * part * t3 * t3;
    float t4b = -144.0f * a * g2 + 288.0f * a * g4 - 144.0f * a * g6;
    float t4 = t4a + sqrt(num_max(0.0f, t4a * t4a - 4.0f * t4b * t4b * t4b));
    float root = num_pow(num_max(num_abs(t4), 1e-20f), 1.0f / 3.0f);
    if (t4 < 0.0f) {
        root = 0.0f - root;
    }
    if (num_abs(root) < 1e-10f) {
        return tracesmokebox_pickLobe(u, g);
    }
    float c = 1.2599210498948732f;
    float t6 = (2.0f * t1 + 48.0f * c * (2.0f * a * g4 - a * g2 - a * g6) / root + root / (3.0f * c)) / part;
    float t5 = sqrt(num_max(1e-06f, 6.0f * (1.0f + g2) + t6));
    float r = 0.5f * sqrt(num_max(0.0f, 6.0f * (1.0f + g2) - 8.0f * t3 / (a * (g2 - 1.0f) * t5) - t6)) - 0.5f * t5;
    return num_clamp((1.0f + g2 - r * r) / (2.0f * g), -1.0f, 1.0f);
}

static float tracesmokebox_pick(tracesmokebox_Phase h, float u, float choose) {
    if (!h.wet) {
        return tracesmokebox_pickLobe(u, h.g);
    }
    if (choose < h.share) {
        return tracesmokebox_pickDraine(u, h.wide, h.alpha);
    }
    return tracesmokebox_pickLobe(u, h.narrow);
}

template <typename Q_, typename ORDER_, typename OUT_>
static void tracesmokeorder_k_orderGather(Q_ q, ORDER_ order, OUT_ out, uint iz, uint to, uint index_) {
    uint nx = q[0u];
    uint ny = q[1u];
    uint nz = q[2u];
    uint look = tracesmokecone_LOOK;
    uint c = tracesmokeorder_cellsOf(q);
    uint k = order[0u];
    uint before = tracesmokeorder_SMOKE + c * 4u + k - 2u;
    float3 span = vec_load(q, tracesmokecone_SPAN);
    float3 pitch = vec_load(q, tracesmokecone_PITCH);
    float small = num_min(pitch.x, num_min(pitch.y, pitch.z));
    float long_ = vec_length(span);
    float3 sun = vec_mul(vec_load(q, look + tracesmokebox_SUN), -1.0f);
    float3 ref = float3(0.0f, 1.0f, 0.0f);
    if (num_abs(sun.y) >= 0.95f) {
        ref = float3(1.0f, 0.0f, 0.0f);
    }
    float3 tx = vec_unit(vec_cross(ref, sun));
    float3 ty = vec_cross(sun, tx);
    float mean = num_max(num_clamp(real_of(q[look + tracesmokebox_MEAN]), -0.95f, 0.98f), 0.0f);
    tracesmokebox_Phase h = tracesmokebox_phaseOf(q, look);
    if (!h.wet || k > 2u) {
        float g = num_clamp(real_of(q[look + tracesmokebox_GEE]), -0.95f, 0.95f);
        if (k == 3u) {
            g = mean * mean;
        }
        if (k == 4u) {
            g = mean * mean * mean;
        }
        h = tracesmokebox_Phase{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, g, false};
    }
    uint at_ = index_;
    uint i = at_;
    out[to + i] = 0u;
    uint at = tracesmokeorder_SMOKE + (iz * nx * ny + i) * 4u;
    if (real_of(q[at + 3u]) > 0.5f && (q[look + tracesmokebox_SUNNY] != 0u)) {
        float u = (float(i % nx) + 0.5f) / float(nx);
        float v = (float(i / nx) + 0.5f) / float(ny);
        float t = (float(iz) + 0.5f) / float(nz);
        uint seed = (tracesmokeorder_salt(i % nx, i / nx, iz) ^ k * 99991u) | 1u;
        float u1 = tracesmokeorder_low24(seed * 2654435761u);
        float u2 = tracesmokeorder_low24((seed ^ 0x517cc1b7u) * 2246822519u);
        float sum = 0.0f;
        for (uint m = 0u; m < tracesmokeorder_TURNS; m++) {
            float a = (float(m) + tracesmokeorder_fraction(u1 + 0.618033989f * float(m))) / float(tracesmokeorder_TURNS);
            float phi = num_tau() * tracesmokeorder_fraction(u2 + 0.754877666f * float(m));
            float mu = tracesmokebox_pick(h, a, tracesmokeorder_fraction(u1 * 0.5f + 0.569840291f * float(m)));
            float st = sqrt(num_max(0.0f, 1.0f - mu * mu));
            float x = st * num_cos(phi);
            float y = st * num_sin(phi);
            float3 way = vec_unit(float3(0.0f - tx.x * x - ty.x * y - sun.x * mu, 0.0f - tx.y * x - ty.y * y - sun.y * mu, 0.0f - tx.z * x - ty.z * y - sun.z * mu));
            way = float3(way.x / span.x, way.y / span.y, way.z / span.z);
            float off = small * 0.45f;
            float ds = small * 0.85f;
            float keeps = 1.0f;
            for (uint n = 0u; n < tracesmokeorder_STEPS; n++) {
                if (off >= long_ || keeps <= 0.003f) {
                    break;
                }
                float r = off + 0.5f * ds;
                float qu = u + way.x * r;
                float qv = v + way.y * r;
                float qt = t + way.z * r;
                if (qu < 0.0f || qv < 0.0f || qt < 0.0f || qu > 1.0f || qv > 1.0f || qt > 1.0f) {
                    break;
                }
                if (tracesmokecone_level(q, tracesmokeorder_SMOKE + 2u, 4u, 0u, qu, qv, qt) > 0.5f) {
                    break;
                }
                float sigma = tracesmokecone_level(q, tracesmokeorder_SMOKE, 4u, 0u, qu, qv, qt);
                if (sigma > 0.0001f) {
                    float pass = num_exp(0.0f - sigma * ds);
                    sum = sum + keeps * (1.0f - pass) * tracesmokecone_level(q, before, 4u, 0u, qu, qv, qt);
                    keeps = keeps * pass;
                }
                off = off + ds;
                ds = ds * 1.2f;
            }
        }
        out[to + i] = word_of(sum / float(tracesmokeorder_TURNS));
    }
}

template <typename Q_, typename OUT_>
static void tracesmokeorder_k_orderSky(Q_ q, OUT_ out, uint iz, uint to, uint index_) {
    uint nx = q[0u];
    uint ny = q[1u];
    uint nz = q[2u];
    float3 span = vec_load(q, tracesmokecone_SPAN);
    float3 pitch = vec_load(q, tracesmokecone_PITCH);
    float small = num_min(pitch.x, num_min(pitch.y, pitch.z));
    float long_ = vec_length(span);
    uint at_ = index_;
    uint i = at_;
    out[to + i] = word_of(1.0f);
    uint at = tracesmokeorder_SMOKE + (iz * nx * ny + i) * 4u;
    if (real_of(q[at + 3u]) > 0.5f) {
        float u = (float(i % nx) + 0.5f) / float(nx);
        float v = (float(i / nx) + 0.5f) / float(ny);
        float t = (float(iz) + 0.5f) / float(nz);
        float turn = tracesmokeorder_low24((tracesmokeorder_salt(i % nx, i / nx, iz) | 1u) * 2654435761u) * num_tau();
        float sum = 0.0f;
        for (uint m = 0u; m < 8u; m++) {
            float y = 1.0f - (float(m) + 0.5f) * 0.25f;
            float r = sqrt(num_max(0.0f, 1.0f - y * y));
            float a = 2.39996323f * float(m) + turn;
            float dx = num_cos(a) * r / span.x;
            float dy = y / span.y;
            float dz = num_sin(a) * r / span.z;
            float off = 0.0f;
            float ds = small * 0.75f;
            float tau = 0.0f;
            for (uint n = 0u; n < 32u; n++) {
                if (off >= long_ || tau >= 28.0f) {
                    break;
                }
                float step = num_min(ds, long_ - off);
                float s = off + 0.5f * step;
                float qu = u + dx * s;
                float qv = v + dy * s;
                float qt = t + dz * s;
                if (qu < 0.0f || qv < 0.0f || qt < 0.0f || qu > 1.0f || qv > 1.0f || qt > 1.0f) {
                    break;
                }
                if (tracesmokecone_level(q, tracesmokeorder_SMOKE + 2u, 4u, 0u, qu, qv, qt) > 0.5f) {
                    tau = 36.0f;
                    break;
                }
                tau = tau + tracesmokecone_level(q, tracesmokeorder_SMOKE, 4u, 0u, qu, qv, qt) * step;
                off = off + step;
                ds = ds * 1.12f;
            }
            sum = sum + num_exp(0.0f - tau) * 0.125f;
        }
        out[to + i] = word_of(sum);
    }
}

template <typename W_>
static float tracesmokejet_two(W_ w, uint at, uint k, float time) {
    float a = real_of(w[at + k]);
    return a + (real_of(w[at + tracesmokejet_ROW + k]) - a) * time;
}

template <typename E_>
static void tracesmokejet_put(E_ e, uint at, float3 v) {
    e[at] = v.x;
    e[at + 1u] = v.y;
    e[at + 2u] = v.z;
}

template <typename W_>
static float tracesmokejet_real(W_ w, uint at) {
    return real_of(w[at]);
}

static float tracesmokejet_fraction(float x) {
    return x - num_floor(x);
}

template <typename W_, typename E_>
static void tracesmokejet_pose(W_ w, uint at, float time, E_ e, uint to) {
    for (uint k = 0u; k < 3u; k++) {
        e[to + k] = tracesmokejet_two(w, at, tracesmokejet_ORIGIN + k, time);
    }
    float3 axis = vec_unit(float3(tracesmokejet_two(w, at, tracesmokejet_AXIS, time), tracesmokejet_two(w, at, tracesmokejet_AXIS + 1u, time), tracesmokejet_two(w, at, tracesmokejet_AXIS + 2u, time)));
    tracesmokejet_put(e, to + tracesmokejet_P_AXIS, axis);
    float a = (1.0f - time) * float(w[at + tracesmokejet_ACTIVE]);
    float b = time * float(w[at + tracesmokejet_ROW + tracesmokejet_ACTIVE]);
    for (uint k = 0u; k < 3u; k++) {
        e[to + tracesmokejet_P_LIGHT + k] = a * real_of(w[at + tracesmokejet_RADIANCE + k]) + b * real_of(w[at + tracesmokejet_ROW + tracesmokejet_RADIANCE + k]);
        e[to + tracesmokejet_P_SHEATH + k] = a * real_of(w[at + tracesmokejet_SHEATH + k]) + b * real_of(w[at + tracesmokejet_ROW + tracesmokejet_SHEATH + k]);
    }
    e[to + tracesmokejet_P_NEAR] = tracesmokejet_two(w, at, tracesmokejet_NEAR, time);
    e[to + tracesmokejet_P_FAR] = tracesmokejet_two(w, at, tracesmokejet_FAR, time);
    e[to + tracesmokejet_P_LENGTH] = tracesmokejet_two(w, at, tracesmokejet_LENGTH, time);
    e[to + tracesmokejet_P_ABSORBS] = a * real_of(w[at + tracesmokejet_ABSORBS]) + b * real_of(w[at + tracesmokejet_ROW + tracesmokejet_ABSORBS]);
    e[to + tracesmokejet_P_CORE] = tracesmokejet_two(w, at, tracesmokejet_CORE, time);
    e[to + tracesmokejet_P_CELLS] = tracesmokejet_two(w, at, tracesmokejet_CELLS, time);
    float seed = float(w[at + tracesmokejet_SEED] % 65536u) * (1.0f - time) + float(w[at + tracesmokejet_ROW + tracesmokejet_SEED] % 65536u) * time;
    e[to + tracesmokejet_P_CLOCK] = tracesmokejet_fraction(0.61803399f * seed) - tracesmokejet_two(w, at, tracesmokejet_TIME, time);
    e[to + tracesmokejet_P_SPEED] = tracesmokejet_two(w, at, tracesmokejet_SPEED, time);
    float3 ref = float3(0.0f, 1.0f, 0.0f);
    if (num_abs(axis.y) >= 0.95f) {
        ref = float3(1.0f, 0.0f, 0.0f);
    }
    float3 x = vec_unit(vec_cross(ref, axis));
    tracesmokejet_put(e, to + tracesmokejet_P_X, x);
    tracesmokejet_put(e, to + tracesmokejet_P_Y, vec_cross(axis, x));
}

template <typename W_, typename GIVEN_>
far_call static void tracesmokejet_poses(W_ w, uint at, uint count, float time, GIVEN_ e) {
    for (uint i_ = 0; i_ < count * tracesmokejet_POSE + 1u; i_++) {
        e[i_] = 0;
    }
    for (uint k = 0u, k_end = count; k < k_end; k++) {
        tracesmokejet_pose(w, at + k * tracesmokejet_PAIR, time, e, k * tracesmokejet_POSE);
    }
    return;
}

template <typename P_>
static float tracesmokesolve_real(P_ p, uint at) {
    return real_of(p[at]);
}

static uint tracesmokesolve_small(uint a, uint n) {
    if (a < n) {
        return a;
    }
    return n - 1u;
}

template <typename P_>
static bool tracesmokesolve_wallAt(P_ p, uint i, uint k) {
    if (p[tracesmokesolve_BLOCKED_AT] == 0u) {
        return false;
    }
    uint x = tracesmokesolve_small(i % p[tracesmokesolve_NX] * 2u + (k & 1u), p[tracesmokesolve_FX]);
    uint y = tracesmokesolve_small(i / p[tracesmokesolve_NX] % p[tracesmokesolve_NY] * 2u + ((k >> 1u) & 1u), p[tracesmokesolve_FX + 1u]);
    uint z = tracesmokesolve_small(i / (p[tracesmokesolve_NX] * p[tracesmokesolve_NY]) * 2u + (k >> 2u), p[tracesmokesolve_FX + 2u]);
    return real_of(p[p[tracesmokesolve_BLOCKED_AT] + (z * p[tracesmokesolve_FX + 1u] + y) * p[tracesmokesolve_FX] + x]) > 0.99f;
}

template <typename P_>
static uint tracesmokesolve_countWalls(P_ p, uint i) {
    if (p[tracesmokesolve_BLOCKED_AT] == 0u) {
        return 0u;
    }
    uint sum = 0u;
    for (uint k = 0u; k < 8u; k++) {
        if (tracesmokesolve_wallAt(p, i, k)) {
            sum = sum + 1u;
        }
    }
    return sum;
}

template <typename P_>
static float3 tracesmokesolve_middle(P_ p, uint i) {
    float x = float(i % p[tracesmokesolve_NX]) + 0.5f;
    float y = float(i / p[tracesmokesolve_NX] % p[tracesmokesolve_NY]) + 0.5f;
    float z = float(i / (p[tracesmokesolve_NX] * p[tracesmokesolve_NY])) + 0.5f;
    uint walls = tracesmokesolve_countWalls(p, i);
    if (walls > 0u && walls < 8u) {
        float sx = 0.0f;
        float sy = 0.0f;
        float sz = 0.0f;
        for (uint k = 0u; k < 8u; k++) {
            if (!tracesmokesolve_wallAt(p, i, k)) {
                sx = sx + float(k & 1u) - 0.5f;
                sy = sy + float((k >> 1u) & 1u) - 0.5f;
                sz = sz + float(k >> 2u) - 0.5f;
            }
        }
        x = x + 0.5f * sx / float(8u - walls);
        y = y + 0.5f * sy / float(8u - walls);
        z = z + 0.5f * sz / float(8u - walls);
    }
    float3 s = vec_load(p, tracesmokesolve_STEP);
    float3 l = vec_load(p, tracesmokesolve_LOW);
    return float3(l.x + x * s.x, l.y + y * s.y, l.z + z * s.z);
}

template <typename E_>
static float tracesmokejet_radius(E_ e, uint a, float z) {
    return e[a + tracesmokejet_P_NEAR] + (e[a + tracesmokejet_P_FAR] - e[a + tracesmokejet_P_NEAR]) * z;
}

template <typename E_>
static float3 tracesmokejet_get(E_ e, uint at) {
    return float3(e[at], e[at + 1u], e[at + 2u]);
}

static float tracesmokejet_smooth(float a, float b, float x) {
    float t = num_clamp01((x - a) / (b - a));
    return t * t * (3.0f - 2.0f * t);
}

static float tracesmokejet_flute(float radius, float angle, float ring, float count, float spread) {
    float offset = (tracesmokejet_fraction(angle * (count / num_tau()) + 0.5f) - 0.5f) * (num_tau() / count);
    float d2 = (radius - ring) * (radius - ring) + 2.0f * radius * ring * (1.0f - num_cos(offset));
    return num_exp(0.0f - d2 / (spread * spread));
}

template <typename E_>
static float3 tracesmokejet_cluster(E_ e, uint a, float z, float px, float py) {
    float pi = num_pi();
    float cells = e[a + tracesmokejet_P_CELLS];
    float core = e[a + tracesmokejet_P_CORE];
    float clock = e[a + tracesmokejet_P_CLOCK];
    float h = z * e[a + tracesmokejet_P_LENGTH] / e[a + tracesmokejet_P_NEAR];
    float run = h + clock * e[a + tracesmokejet_P_SPEED] / e[a + tracesmokejet_P_NEAR];
    float w = run + 0.22f * num_sin(0.91f * run + 1.2f * py);
    float rx = num_sin(2.2f * w) + 0.53f * num_cos(5.41f * run + 1.7f * py);
    float ry = num_cos(2.57f * w) + 0.57f * num_sin(6.19f * run - 1.8f * px);
    float mixed = tracesmokejet_smooth(0.0f, 1.4f, h);
    float vx = px - 0.076f * mixed * rx;
    float vy = py - 0.076f * mixed * ry;
    float r = sqrt(vx * vx + vy * vy);
    float t = num_atan2(vy, vx + 1e-07f);
    float twist = 0.09f * num_sin(2.32f * w) + 0.035f * num_sin(5.3f * t - 3.7f * w);
    float wide = 0.104f + 0.018f * num_min(4.0f, h);
    float jets = tracesmokejet_flute(r, t + twist - pi / 20.0f, 0.75f, 20.0f, wide) + tracesmokejet_flute(r, t - 0.84f * twist, 0.414f, 10.0f, wide) + tracesmokejet_flute(r, t + twist, 0.16f, 3.0f, wide);
    float b = num_tau() * z * cells + 0.22f * num_sin(num_tau() * clock);
    float shock = 1.0f;
    if (cells > 0.0f) {
        shock = 0.5f + 0.5f * num_cos(b) * num_cos(8.0f * r + 0.7f * num_sin(b));
    }
    float torn = num_sin(5.0f * t + 3.2f * w) + 0.66f * num_cos(9.0f * t - 7.3f * run + 4.0f * r) + 0.42f * num_sin(17.0f * t + 12.1f * w + 5.0f * r);
    float shear = mixed * tracesmokejet_smooth(0.46f, 0.76f, r) * torn;
    float edge = r - 0.07f * shear;
    float keeps = 1.0f - tracesmokejet_smooth(core, num_max(core + 0.0001f, 1.0f), z);
    float sharp = num_exp(-0.27f * h);
    float hot = num_exp(-1.85f * h) * num_clamp01(0.2f + 0.55f * jets + 0.25f * shock) * (1.0f - tracesmokejet_smooth(0.24f, 0.78f, r));
    float shape = 1.0f - tracesmokejet_smooth(0.39f, 1.0f, edge);
    float light = shape * shape * (1.0f + sharp * (1.23f * jets + 0.34f * shock - 0.55f));
    light = light + 0.07f * (1.0f - tracesmokejet_smooth(0.68f, 1.0f, edge)) * num_max(0.0f, 0.7f + shear) + 0.32f * sharp * jets * num_exp(-1.8f * h);
    return vec_mul(vec_mix(tracesmokejet_get(e, a + tracesmokejet_P_SHEATH), tracesmokejet_get(e, a + tracesmokejet_P_LIGHT), hot), keeps * light * (1.0f - tracesmokejet_smooth(0.925f, 1.0f, sqrt(px * px + py * py))));
}

template <typename E_>
static float3 tracesmokejet_shine(E_ e, uint a, float z, float x, float y) {
    if (e[a + tracesmokejet_P_SPEED] > 0.0f) {
        return tracesmokejet_cluster(e, a, z, x, y);
    }
    float rr = x * x + y * y;
    float core = 1.0f - tracesmokejet_smooth(e[a + tracesmokejet_P_CORE], num_max(e[a + tracesmokejet_P_CORE] + 0.0001f, 1.0f), z);
    float rim = num_clamp01(1.0f - rr);
    float shock = 1.0f;
    if (e[a + tracesmokejet_P_CELLS] > 0.0f) {
        shock = 0.5f + 0.5f * num_cos(num_tau() * (z * e[a + tracesmokejet_P_CELLS] + e[a + tracesmokejet_P_CLOCK]));
    }
    return vec_mul(tracesmokejet_get(e, a + tracesmokejet_P_LIGHT), rim * rim * core * (shock + (1.0f - shock) * rr));
}

template <typename E_>
far_call static tracesmokejet_Spot tracesmokejet_pickEven(E_ e, uint a, float u, float v, float t, float odds) {
    float r = tracesmokejet_radius(e, a, u);
    float phi = num_tau() * t;
    float far = sqrt(v);
    float x = far * num_cos(phi);
    float y = far * num_sin(phi);
    float3 p = vec_add(vec_add(tracesmokejet_get(e, a), vec_mul(tracesmokejet_get(e, a + tracesmokejet_P_AXIS), u * e[a + tracesmokejet_P_LENGTH])), vec_add(vec_mul(tracesmokejet_get(e, a + tracesmokejet_P_X), r * x), vec_mul(tracesmokejet_get(e, a + tracesmokejet_P_Y), r * y)));
    float3 j = vec_mul(tracesmokejet_shine(e, a, u, x, y), num_pi() * r * r * e[a + tracesmokejet_P_LENGTH] * odds);
    return tracesmokejet_Spot{p.x, p.y, p.z, j.x, j.y, j.z, odds};
}

template <typename E_>
static tracesmokejet_Spot tracesmokejet_pick(E_ e, uint a, float u, float v, float t) {
    if (e[a + tracesmokejet_P_SPEED] > 0.0f) {
        return tracesmokejet_pickEven(e, a, u, v, t, 1.0f);
    }
    float edge = num_pow(1.0f - v, 1.0f / 3.0f);
    return tracesmokejet_pickEven(e, a, u, 1.0f - edge, t, 1.0f / (3.0f * edge * edge));
}

static float tracesmokesolve_fraction(float x) {
    return x - num_floor(x);
}

static float tracesmokesolve_fade(float dist, float radius) {
    float x = dist / radius;
    if (x > 12.0f) {
        return 1.0f / (dist * dist);
    }
    if (x < 0.001f) {
        return 3.0f / (radius * radius);
    }
    float q = (1.0f - x * x) * num_log((1.0f + x) / num_max(num_abs(1.0f - x), 1e-07f)) / (2.0f * x);
    return 1.5f * (1.0f + q) / (radius * radius);
}

template <typename E_>
static tracesmokejet_Span tracesmokejet_span(E_ e, uint a, float3 p, float3 d, float far) {
    float3 n = tracesmokejet_get(e, a + tracesmokejet_P_AXIS);
    float3 v = vec_sub(p, tracesmokejet_get(e, a));
    float z = vec_dot(v, n);
    float dz = vec_dot(d, n);
    float long_ = e[a + tracesmokejet_P_LENGTH];
    float low = 0.0f;
    float high = far;
    if (num_abs(dz) < 1e-12f) {
        if (z < 0.0f || z > long_) {
            return tracesmokejet_Span{0.0f, 0.0f};
        }
    } else {
        float u = (0.0f - z) / dz;
        float q = (long_ - z) / dz;
        low = num_max(0.0f, num_min(u, q));
        high = num_min(far, num_max(u, q));
        if (high <= low) {
            return tracesmokejet_Span{0.0f, 0.0f};
        }
    }
    float h = num_clamp(0.0f - vec_dot(v, d), low, high);
    v = vec_add(v, vec_mul(d, h));
    z = vec_dot(v, n);
    float3 s = vec_sub(d, vec_mul(n, dz));
    float3 b = vec_sub(v, vec_mul(n, z));
    float r = e[a + tracesmokejet_P_NEAR] + (e[a + tracesmokejet_P_FAR] - e[a + tracesmokejet_P_NEAR]) * z / long_;
    float k = dz * (e[a + tracesmokejet_P_FAR] - e[a + tracesmokejet_P_NEAR]) / long_;
    float aa = vec_dot(s, s) - k * k;
    float bb = vec_dot(s, b) - k * r;
    float cc = vec_dot(b, b) - r * r;
    if (num_abs(aa) < 1e-12f) {
        if (num_abs(bb) < 1e-14f) {
            if (cc > 0.0f) {
                return tracesmokejet_Span{0.0f, 0.0f};
            }
        } else if (bb < 0.0f) {
            low = num_max(low, h - 0.5f * cc / bb);
        } else {
            high = num_min(high, h - 0.5f * cc / bb);
        }
    } else {
        float disc = bb * bb - aa * cc;
        if (disc < 0.0f) {
            if (aa < 0.0f) {
                return tracesmokejet_Span{low, high};
            }
            return tracesmokejet_Span{0.0f, 0.0f};
        }
        float root = sqrt(disc);
        if (bb < 0.0f) {
            root = 0.0f - root;
        }
        float q = 0.0f - bb - root;
        float x = h + q / aa;
        float y = h - bb / aa;
        if (q != 0.0f) {
            y = h + cc / q;
        }
        if (aa > 0.0f) {
            high = num_min(high, num_max(x, y));
            low = num_max(low, num_min(x, y));
        } else if (k < 0.0f) {
            high = num_min(high, num_min(x, y));
        } else if (k > 0.0f) {
            low = num_max(low, num_max(x, y));
        }
    }
    if (high > low) {
        return tracesmokejet_Span{low, high};
    }
    return tracesmokejet_Span{0.0f, 0.0f};
}

template <typename E_>
far_call static float tracesmokejet_depth(E_ e, uint count, float3 p, float3 d, float far) {
    float sum = 0.0f;
    for (uint k = 0u, k_end = count; k < k_end; k++) {
        if (e[k * tracesmokejet_POSE + tracesmokejet_P_ABSORBS] > 0.0f) {
            tracesmokejet_Span c = tracesmokejet_span(e, k * tracesmokejet_POSE, p, d, far);
            sum = sum + e[k * tracesmokejet_POSE + tracesmokejet_P_ABSORBS] * (c.end - c.start);
        }
    }
    return sum;
}

static float tracesmokesolve_leaves(float u, float v, float t, float dx, float dy, float dz) {
    float far = 3e+38f;
    if (dx > 1e-20f) {
        far = num_min(far, (1.0f - u) / dx);
    } else if (dx < -1e-20f) {
        far = num_min(far, (0.0f - u) / dx);
    }
    if (dy > 1e-20f) {
        far = num_min(far, (1.0f - v) / dy);
    } else if (dy < -1e-20f) {
        far = num_min(far, (0.0f - v) / dy);
    }
    if (dz > 1e-20f) {
        far = num_min(far, (1.0f - t) / dz);
    } else if (dz < -1e-20f) {
        far = num_min(far, (0.0f - t) / dz);
    }
    return far;
}

template <typename P_, typename E_>
far_call static float tracesmokesolve_passes(P_ p, E_ e, uint layer, float3 q, float3 way, float dist) {
    float tau = tracesmokejet_depth(e, p[tracesmokesolve_JETS], q, way, dist);
    float3 span = vec_load(p, tracesmokesolve_SPAN);
    float3 low = vec_load(p, tracesmokesolve_LOW);
    uint nx = p[tracesmokesolve_FX];
    uint ny = p[tracesmokesolve_FX + 1u];
    uint nz = p[tracesmokesolve_FX + 2u];
    float fx = float(nx);
    float fy = float(ny);
    float fz = float(nz);
    float u = (q.x - low.x) / span.x;
    float v = (q.y - low.y) / span.y;
    float t = (q.z - low.z) / span.z;
    float dx = way.x / span.x;
    float dy = way.y / span.y;
    float dz = way.z / span.z;
    float far = num_min(dist, tracesmokesolve_leaves(u, v, t, dx, dy, dz));
    if (!(far > 0.0f)) {
        return num_exp(0.0f - tau);
    }
    uint count = uint(num_max(1.0f, num_ceil(num_max(num_abs(dx) * fx, num_max(num_abs(dy) * fy, num_abs(dz) * fz)) * far * 1.25f)));
    float ds = far / float(count);
    uint base = p[tracesmokesolve_SMOKE_AT] + layer * nx * ny * nz;
    uint walls = p[tracesmokesolve_BLOCKED_AT];
    uint sy = nx;
    uint sz = nx * ny;
    for (uint k = 0u, k_end = count; k < k_end; k++) {
        if (tau >= 24.0f) {
            break;
        }
        float r = (float(k) + 0.5f) * ds;
        float x = num_clamp((u + dx * r) * fx, 0.0f, fx - 1e-06f);
        float y = num_clamp((v + dy * r) * fy, 0.0f, fy - 1e-06f);
        float z = num_clamp((t + dz * r) * fz, 0.0f, fz - 1e-06f);
        if (walls != 0u) {
            if (real_of(p[walls + (uint(z) * ny + uint(y)) * nx + uint(x)]) > 0.99f) {
                return 0.0f;
            }
        }
        x = num_clamp(x - 0.5f, 0.0f, fx - 1.0f);
        y = num_clamp(y - 0.5f, 0.0f, fy - 1.0f);
        z = num_clamp(z - 0.5f, 0.0f, fz - 1.0f);
        uint ix = uint(x);
        uint iy = uint(y);
        uint iz = uint(z);
        x = x - float(ix);
        y = y - float(iy);
        z = z - float(iz);
        uint ox = 0u;
        uint oy = 0u;
        uint oz = 0u;
        if (ix + 1u < nx) {
            ox = 1u;
        }
        if (iy + 1u < ny) {
            oy = sy;
        }
        if (iz + 1u < nz) {
            oz = sz;
        }
        uint at = base + (iz * ny + iy) * nx + ix;
        float a = real_of(p[at]);
        a = a + (real_of(p[at + ox]) - a) * x;
        float b = real_of(p[at + oy]);
        b = b + (real_of(p[at + oy + ox]) - b) * x;
        a = a + (b - a) * y;
        at = at + oz;
        float c = real_of(p[at]);
        c = c + (real_of(p[at + ox]) - c) * x;
        b = real_of(p[at + oy]);
        b = b + (real_of(p[at + oy + ox]) - b) * x;
        c = c + (b - c) * y;
        tau = tau + ds * (a + (c - a) * z);
    }
    return num_exp(0.0f - tau);
}

static tracesmokelamp_Beam tracesmokelamp_none() {
    return tracesmokelamp_Beam{0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
}

template <typename W_>
static tracesmokelamp_Beam tracesmokelamp_beam(W_ w, uint at, uint tables, float3 p, float a, float b) {
    float3 flux = vec_load(w, at + tracesmokelamp_FLUX);
    float3 axis = vec_load(w, at + tracesmokelamp_AXIS);
    uint kind = w[at + tracesmokelamp_KIND];
    if (kind == 2u) {
        return tracesmokelamp_Beam{axis.x, axis.y, axis.z, 3e+38f, flux.x, flux.y, flux.z};
    }
    float3 from = vec_load(w, at + tracesmokelamp_PLACE);
    if (kind == 1u) {
        from = vec_add(from, vec_add(vec_mul(vec_load(w, at + tracesmokelamp_U), a), vec_mul(vec_load(w, at + tracesmokelamp_V), b)));
    }
    float3 way = vec_sub(from, p);
    float d2 = vec_dot(way, way);
    if (!(d2 > 0.0f)) {
        return tracesmokelamp_none();
    }
    float far = sqrt(d2);
    way = vec_mul(way, 1.0f / far);
    float k = tracesmokelamp_shape(w, at, tables, way);
    if (kind == 1u) {
        k = k * real_of(w[at + tracesmokelamp_AREA]) / d2;
    } else {
        k = k / (d2 - real_of(w[at + tracesmokelamp_AREA]));
    }
    return tracesmokelamp_Beam{way.x, way.y, way.z, far, flux.x * k, flux.y * k, flux.z * k};
}

static float tracesmokesolve_rise(float y, float power) {
    if (power == 0.0f) {
        return 1.0f;
    }
    if (y <= 0.0f) {
        return 0.0f;
    }
    return num_pow(y, power);
}

template <typename P_, typename AT_, typename OUT_>
static void tracesmokesolve_k_first(P_ p, AT_ at, OUT_ out, uint iz, uint to, uint index_) {
    uint nx = p[tracesmokesolve_NX];
    uint ny = p[tracesmokesolve_NY];
    uint layer = at[0u];
    float3 white = vec_load(p, tracesmokesolve_LOOK + tracesmokebox_ALBEDO);
    float e[tracesmokejet_MOST * tracesmokejet_POSE + 1];
    tracesmokejet_poses(p, p[tracesmokesolve_JETS_AT], p[tracesmokesolve_JETS], float(layer), (thread float *)(e));
    float3 zenith = vec_load(p, tracesmokesolve_ZENITH);
    bool above = zenith.x + zenith.y + zenith.z > 0.0f;
    float power = real_of(p[tracesmokesolve_POWER]);
    uint at_ = index_;
    uint i = at_;
    for (uint g = 0u, g_end = p[tracesmokesolve_GROUPS]; g < g_end; g++) {
        uint o = to + (g * nx * ny + i) * 8u;
        for (uint k = 0u; k < 8u; k++) {
            out[o + k] = 0u;
        }
        uint c = iz * nx * ny + i;
        uint m = p[tracesmokesolve_MEDIUM_AT] + (layer * p[tracesmokesolve_CELLS] + c) * 4u;
        if ((real_of(p[m + 2u]) < 0.5f && real_of(p[m + 1u]) > 0.0f) && white.x + white.y + white.z > 0.0f) {
            float3 q = tracesmokesolve_middle(p, c);
            float3 sum = tracesmokebox_gray(0.0f);
            float3 lean = tracesmokebox_gray(0.0f);
            if ((g == 0u) && p[tracesmokesolve_JETS] > 0u) {
                for (uint j = 0u, j_end = p[tracesmokesolve_JETS]; j < j_end; j++) {
                    uint a = j * tracesmokejet_POSE;
                    for (uint k = 0u; k < tracesmokesolve_STRATA; k++) {
                        float u = (float(k) + 0.5f) / float(tracesmokesolve_STRATA);
                        tracesmokejet_Spot s = tracesmokejet_pick(e, a, u, tracesmokesolve_fraction((float(k) + 0.5f) * 0.61803399f), tracesmokesolve_fraction(float(k) * 0.41421356f));
                        float3 way = vec_sub(float3(s.x, s.y, s.z), q);
                        float dist = vec_length(way);
                        if (dist > 0.0f) {
                            way = vec_mul(way, 1.0f / dist);
                        } else {
                            way = tracesmokejet_get(e, a + tracesmokejet_P_AXIS);
                        }
                        float r = tracesmokejet_radius(e, a, u);
                        float ball = num_pow(0.75f * r * r * e[a + tracesmokejet_P_LENGTH] * s.odds / float(tracesmokesolve_STRATA), 1.0f / 3.0f);
                        float3 light = vec_mul(float3(s.r, s.g, s.b), tracesmokesolve_fade(dist, ball) * tracesmokesolve_passes(p, e, layer, q, way, dist) / float(tracesmokesolve_STRATA));
                        sum = vec_add(sum, light);
                        lean = vec_add(lean, vec_mul(way, tracesmokebox_luma(light)));
                    }
                }
            } else {
                for (uint j = 0u, j_end = p[tracesmokesolve_LAMPS]; j < j_end; j++) {
                    tracesmokelamp_Beam b = tracesmokelamp_beam(p, p[tracesmokesolve_LAMPS_AT] + j * tracesmokelamp_ROW, p[tracesmokesolve_TABLES_AT], q, 0.0f, 0.0f);
                    if (b.r + b.g + b.b > 0.0f) {
                        float3 way = float3(b.x, b.y, b.z);
                        float3 light = vec_mul(float3(b.r, b.g, b.b), tracesmokesolve_passes(p, e, layer, q, way, b.far));
                        sum = vec_add(sum, light);
                        lean = vec_add(lean, vec_mul(way, tracesmokebox_luma(light)));
                    }
                }
                if (above) {
                    for (uint k = 0u; k < tracesmokesolve_SKIES; k++) {
                        float y = 1.0f - 2.0f * (float(k) + 0.5f) / float(tracesmokesolve_SKIES);
                        float r = sqrt(1.0f - y * y);
                        float a = 2.39996323f * float(k);
                        float3 way = float3(r * num_cos(a), y, r * num_sin(a));
                        float high = tracesmokesolve_rise(y, power);
                        if (high > 0.0f) {
                            float3 light = vec_mul(zenith, high * tracesmokesolve_passes(p, e, layer, q, way, 3e+38f) * 4.0f * num_pi() / float(tracesmokesolve_SKIES));
                            sum = vec_add(sum, light);
                            lean = vec_add(lean, vec_mul(way, tracesmokebox_luma(light)));
                        }
                    }
                }
            }
            vec_store(out, o, vec_scale(sum, white));
            out[o + 3u] = word_of(1.0f);
            vec_store(out, o + 4u, vec_mul(lean, 1.0f / num_max(tracesmokebox_luma(sum), 1e-20f)));
            out[o + 7u] = word_of(1.0f);
        }
    }
}

static tracesmokebox_Phase tracesmokebox_phase(float gIn, float droplet) {
    float g = num_clamp(gIn, -0.95f, 0.95f);
    if (!(droplet >= 2.0f)) {
        return tracesmokebox_Phase{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, g, false};
    }
    float d = num_clamp(droplet, 2.0f, 200.0f);
    float narrow = num_clamp(num_exp(-0.0990567f / (d - 1.67154f)), 0.05f, 0.992f);
    float wide = num_clamp(num_exp(-2.20679f / (d + 3.91029f) - 0.428934f), 0.05f, 0.95f);
    float alpha = num_clamp(num_exp(3.62489f - 8.29288f / (d + 5.52825f)), 0.05f, 42.0f);
    float share = num_clamp(num_exp(-0.599085f / (d - 0.641583f) - 0.665888f), 0.0f, 0.95f);
    float square = wide * wide;
    float norm = (1.0f - square) / (4.0f * (1.0f + alpha * (1.0f + 2.0f * square) / 3.0f) * num_pi());
    return tracesmokebox_Phase{narrow, wide, alpha, share, norm, g, true};
}

static tracesmokelobe_Lobes tracesmokelobe_of(float g, float droplet) {
    if (droplet >= 2.0f) {
        tracesmokebox_Phase h = tracesmokebox_phase(g, droplet);
        float d = h.wide;
        float a = h.alpha;
        return tracesmokelobe_Lobes{h.narrow, d * (1.0f + a * (3.0f + 2.0f * d * d) / 5.0f) / (1.0f + a * (1.0f + 2.0f * d * d) / 3.0f), h.share};
    }
    float delta = num_min(0.07f, num_min(num_abs(g) * 0.25f, 0.98f - num_abs(g)));
    if (g < 0.0f) {
        delta = 0.0f - delta;
    }
    return tracesmokelobe_Lobes{g + delta, g - 3.0f * delta, 0.25f};
}

template <typename W_>
static tracesmokelobe_Lobes tracesmokelobe_lobesOf(W_ w, uint s) {
    return tracesmokelobe_of(real_of(w[s + tracesmokebox_GEE]), real_of(w[s + tracesmokebox_DROPLET]));
}

static float tracesmokelobe_mean(tracesmokelobe_Lobes l) {
    return l.narrow + (l.wide - l.narrow) * l.share;
}

static float tracesmokelobe_forward(tracesmokelobe_Lobes l, float3 white) {
    if (!(tracesmokelobe_mean(l) > 0.0f)) {
        return 0.0f;
    }
    float a = l.narrow * l.narrow;
    return (a + (l.wide * l.wide - a) * l.share) * num_min(white.x, num_min(white.y, white.z));
}

template <typename P_>
static uint tracesmokesolve_planes(P_ p) {
    return 2u * p[tracesmokesolve_GROUPS] * p[tracesmokesolve_LAYERS];
}

template <typename P_>
static uint tracesmokesolve_plane(P_ p, uint k, uint group, uint layer, bool turn) {
    uint at = 2u * group * p[tracesmokesolve_LAYERS] + layer;
    if (turn) {
        at = at + p[tracesmokesolve_LAYERS];
    }
    return p[tracesmokesolve_ORDERS_AT] + (k * tracesmokesolve_planes(p) + at) * p[tracesmokesolve_CELLS] * 4u;
}

static float3 tracesmokebox_bend(float3 d, float mu, float phi) {
    float st = sqrt(num_max(0.0f, 1.0f - mu * mu));
    float3 ref = float3(0.0f, 1.0f, 0.0f);
    if (num_abs(d.y) >= 0.95f) {
        ref = float3(1.0f, 0.0f, 0.0f);
    }
    float3 t = vec_unit(vec_cross(ref, d));
    float3 b = vec_cross(d, t);
    float x = st * num_cos(phi);
    float y = st * num_sin(phi);
    return vec_unit(float3(t.x * x + b.x * y + d.x * mu, t.y * x + b.y * y + d.y * mu, t.z * x + b.z * y + d.z * mu));
}

static float tracesmokebox_lobe(float mu, float g) {
    float d = num_max(1e-05f, 1.0f + g * g - 2.0f * g * num_clamp(mu, -1.0f, 1.0f));
    return (1.0f - g * g) * tracesmokebox_FLAT / (d * sqrt(d));
}

static float tracesmokelobe_turned(tracesmokelobe_Lobes l, float mu) {
    float a = tracesmokebox_lobe(mu, l.narrow);
    return a + (tracesmokebox_lobe(mu, l.wide) - a) * l.share;
}

static float tracesmokelobe_blurred(tracesmokelobe_Lobes l, float3 d, float3 m) {
    float c = vec_length(m);
    if (c <= 1e-06f) {
        return tracesmokebox_FLAT;
    }
    float k = num_min(c, 1.0f);
    return tracesmokelobe_turned(tracesmokelobe_Lobes{l.narrow * k, l.wide * k, l.share}, vec_dot(d, m) / c);
}

template <typename P_, typename AT_, typename OUT_>
static void tracesmokesolve_k_gather(P_ p, AT_ at, OUT_ out, uint iz, uint to, uint index_) {
    uint nx = p[tracesmokesolve_NX];
    uint ny = p[tracesmokesolve_NY];
    uint nz = p[tracesmokesolve_NZ];
    uint n = p[tracesmokesolve_CELLS];
    uint order = at[2u];
    float3 white = vec_load(p, tracesmokesolve_LOOK + tracesmokebox_ALBEDO);
    tracesmokelobe_Lobes l = tracesmokelobe_lobesOf(p, tracesmokesolve_LOOK);
    float ahead = 0.0f;
    if (order == 4u) {
        ahead = tracesmokelobe_forward(l, white);
    }
    uint light = tracesmokesolve_plane(p, order - 1u, at[1u], at[0u], false);
    uint turn = tracesmokesolve_plane(p, order - 1u, at[1u], at[0u], true);
    uint medium = p[tracesmokesolve_MEDIUM_AT] + at[0u] * n * 4u;
    float3 span = vec_load(p, tracesmokesolve_SPAN);
    float fx = float(nx);
    float fy = float(ny);
    float fz = float(nz);
    uint at_ = index_;
    uint i = at_;
    uint o = to + i * 8u;
    for (uint k = 0u; k < 8u; k++) {
        out[o + k] = 0u;
    }
    uint c = iz * nx * ny + i;
    if (real_of(p[turn + c * 4u + 3u]) > 0.0f) {
        float3 f = vec_load(p, turn + c * 4u);
        float long_ = vec_length(f);
        float3 axis = float3(0.0f, 1.0f, 0.0f);
        if (long_ > 0.0f) {
            axis = vec_mul(f, 1.0f / long_);
        }
        float k = num_min(long_, 1.0f);
        float ga = l.narrow * k;
        float gb = l.wide * k;
        float u = (float(i % nx) + 0.5f) / fx;
        float v = (float(i / nx) + 0.5f) / fy;
        float t = (float(iz) + 0.5f) / fz;
        float sumR = 0.0f;
        float sumG = 0.0f;
        float sumB = 0.0f;
        float3 lean = tracesmokebox_gray(0.0f);
        for (uint j = 0u; j < tracesmokesolve_TURNS; j++) {
            float g = 0.0f;
            float many = float(tracesmokesolve_TURNS - 2u * tracesmokesolve_CONE);
            if (j < 2u * tracesmokesolve_CONE) {
                many = float(tracesmokesolve_CONE);
            }
            if (j < tracesmokesolve_CONE) {
                g = ga;
            } else if (j < 2u * tracesmokesolve_CONE) {
                g = gb;
            }
            float mu = tracesmokebox_pickLobe((float(j % tracesmokesolve_CONE) + 0.5f) / many, g);
            float3 way = tracesmokebox_bend(axis, mu, 2.39996323f * (float(j) + 0.37f * float(order)));
            float odds = (float(tracesmokesolve_CONE) * (tracesmokebox_lobe(mu, ga) + tracesmokebox_lobe(mu, gb)) + float(tracesmokesolve_TURNS - 2u * tracesmokesolve_CONE) * tracesmokebox_FLAT) / float(tracesmokesolve_TURNS);
            float dx = way.x / span.x;
            float dy = way.y / span.y;
            float dz = way.z / span.z;
            float far = tracesmokesolve_leaves(u, v, t, dx, dy, dz);
            float ds = 0.75f / num_max(num_abs(dx) * fx, num_max(num_abs(dy) * fy, num_abs(dz) * fz));
            float keeps = 1.0f;
            float r = 0.0f;
            float red = 0.0f;
            float green = 0.0f;
            float blue = 0.0f;
            while (r < far && keeps > 1e-05f) {
                float h = num_min(far - r, ds);
                uint x = uint(num_clamp((u + dx * (r + 0.5f * h)) * fx, 0.0f, fx - 0.5f));
                uint y = uint(num_clamp((v + dy * (r + 0.5f * h)) * fy, 0.0f, fy - 0.5f));
                uint z = uint(num_clamp((t + dz * (r + 0.5f * h)) * fz, 0.0f, fz - 0.5f));
                uint q = ((z * ny + y) * nx + x) * 4u;
                if (real_of(p[medium + q + 2u]) > 0.5f) {
                    break;
                }
                float wet = real_of(p[medium + q + 1u]);
                float sigma = real_of(p[medium + q]) + real_of(p[medium + q + 3u]) - wet * ahead;
                if (sigma > 0.0f) {
                    float pass = num_exp(0.0f - h * sigma);
                    if (wet > 0.0f) {
                        float w = keeps * (1.0f - pass) * wet / sigma * tracesmokelobe_blurred(l, way, vec_load(p, turn + q));
                        red = red + real_of(p[light + q]) * w;
                        green = green + real_of(p[light + q + 1u]) * w;
                        blue = blue + real_of(p[light + q + 2u]) * w;
                    }
                    keeps = keeps * pass;
                }
                r = r + ds;
            }
            sumR = sumR + red / odds;
            sumG = sumG + green / odds;
            sumB = sumB + blue / odds;
            lean = vec_add(lean, vec_mul(way, (0.2126f * red + 0.7152f * green + 0.0722f * blue) / odds));
        }
        float3 sum = vec_mul(float3(sumR, sumG, sumB), 1.0f / float(tracesmokesolve_TURNS));
        if (order < 4u) {
            vec_store(out, o + 4u, vec_mul(lean, 1.0f / num_max(tracesmokebox_luma(vec_mul(sum, float(tracesmokesolve_TURNS))), 1e-20f)));
            out[o + 7u] = word_of(1.0f);
            sum = vec_scale(sum, white);
        }
        vec_store(out, o, sum);
        out[o + 3u] = word_of(1.0f);
    }
}

template <typename R_>
static float tracesmokebox_draw(R_ r) {
    uint s = r[tracesmokebox_SEED];
    s = (s ^ (s << 13u)) & tracesmokebox_LOW32;
    s = s ^ (s >> 17u);
    s = (s ^ (s << 5u)) & tracesmokebox_LOW32;
    r[tracesmokebox_SEED] = s;
    return float(s >> 8u) * 5.960464477539063e-08f;
}

template <typename P_>
static uint tracesmokesolve_shareOf(P_ p, uint id) {
    return (p[tracesmokesolve_PACKETS] + p[tracesmokesolve_JETS] - 1u - id % p[tracesmokesolve_JETS]) / p[tracesmokesolve_JETS];
}

template <typename E_>
static tracesmokejet_Spot tracesmokejet_launch(E_ e, uint a, float u, float v, float t) {
    float core = e[a + tracesmokejet_P_CORE];
    float norm = 0.5f * (1.0f + core);
    float x = u * norm;
    float axial = 1.0f;
    if (x > core) {
        axial = sqrt((1.0f - u) * (1.0f + core) / (1.0f - core));
        x = 1.0f - axial * (1.0f - core);
    }
    float flat = 0.18f;
    float edge = 1.0f - v / flat;
    if (v >= flat) {
        edge = num_pow((1.0f - v) / (1.0f - flat), 1.0f / 3.0f);
    }
    float radial = flat + 3.0f * (1.0f - flat) * edge * edge;
    return tracesmokejet_pickEven(e, a, x, 1.0f - edge, t, norm / (axial * radial));
}

template <typename P_, typename E_, typename R_>
static tracesmokejet_Spot tracesmokesolve_born(P_ p, E_ e, uint layer, uint id, R_ r) {
    tracesmokebox_begin(r, num_hash2(id, layer), 0x9acu);
    float u = num_min((float(id / p[tracesmokesolve_JETS]) + tracesmokebox_draw(r)) / float(tracesmokesolve_shareOf(p, id)), 0.99999994f);
    float v = tracesmokebox_draw(r);
    return tracesmokejet_launch(e, id % p[tracesmokesolve_JETS] * tracesmokejet_POSE, u, v, tracesmokebox_draw(r));
}

static tracesmokebox_Span tracesmokebox_chord(float3 p, float3 d, float3 low, float3 high, float far) {
    float from = 0.0f;
    float to = far;
    if (num_abs(d.x) < 1e-24f) {
        if (p.x < low.x || p.x > high.x) {
            return tracesmokebox_Span{0.0f, 0.0f};
        }
    } else {
        float a = (low.x - p.x) / d.x;
        float b = (high.x - p.x) / d.x;
        from = num_max(from, num_min(a, b));
        to = num_min(to, num_max(a, b));
    }
    if (num_abs(d.y) < 1e-24f) {
        if (p.y < low.y || p.y > high.y) {
            return tracesmokebox_Span{0.0f, 0.0f};
        }
    } else {
        float a = (low.y - p.y) / d.y;
        float b = (high.y - p.y) / d.y;
        from = num_max(from, num_min(a, b));
        to = num_min(to, num_max(a, b));
    }
    if (num_abs(d.z) < 1e-24f) {
        if (p.z < low.z || p.z > high.z) {
            return tracesmokebox_Span{0.0f, 0.0f};
        }
    } else {
        float a = (low.z - p.z) / d.z;
        float b = (high.z - p.z) / d.z;
        from = num_max(from, num_min(a, b));
        to = num_min(to, num_max(a, b));
    }
    if (to <= from) {
        return tracesmokebox_Span{0.0f, 0.0f};
    }
    return tracesmokebox_Span{from, to};
}

static float3 tracesmokebox_along(float3 p, float3 d, float t) {
    return float3(p.x + d.x * t, p.y + d.y * t, p.z + d.z * t);
}

template <typename P_>
static float tracesmokesolve_tap(P_ p, uint at, uint nx, uint ny, uint nz, float xIn, float yIn, float zIn) {
    float x = num_clamp(xIn, 0.0f, float(nx) - 1.0f);
    float y = num_clamp(yIn, 0.0f, float(ny) - 1.0f);
    float z = num_clamp(zIn, 0.0f, float(nz) - 1.0f);
    uint i = uint(x);
    uint j = uint(y);
    uint k = uint(z);
    uint ox = 0u;
    uint oy = 0u;
    uint oz = 0u;
    if (i + 1u < nx) {
        ox = 1u;
    }
    if (j + 1u < ny) {
        oy = nx;
    }
    if (k + 1u < nz) {
        oz = nx * ny;
    }
    uint c = at + (k * ny + j) * nx + i;
    float a = num_mix(num_mix(real_of(p[c]), real_of(p[c + ox]), x - float(i)), num_mix(real_of(p[c + oy]), real_of(p[c + oy + ox]), x - float(i)), y - float(j));
    c = c + oz;
    float b = num_mix(num_mix(real_of(p[c]), real_of(p[c + ox]), x - float(i)), num_mix(real_of(p[c + oy]), real_of(p[c + oy + ox]), x - float(i)), y - float(j));
    return num_mix(a, b, z - float(k));
}

static float tracesmokelobe_spike(tracesmokelobe_Lobes l) {
    if (l.narrow > 0.9f) {
        return l.narrow * l.narrow;
    }
    return 0.0f;
}

template <typename P_, typename E_, typename OUT_>
static void tracesmokesolve_score(P_ p, E_ e, uint jets, tracesmokelobe_Lobes l, float3 light, float3 q, float3 d, float3 eye, float chance, float moment, OUT_ out, uint at) {
    if (chance <= 0.0f) {
        return;
    }
    float t = moment / chance;
    float3 c = vec_mul(light, chance * num_exp(0.0f - tracesmokejet_depth(e, jets, q, d, t)));
    float y = tracesmokebox_luma(c);
    float mu = vec_dot(d, vec_unit(vec_sub(eye, tracesmokebox_along(q, d, t))));
    float f = tracesmokelobe_spike(l);
    float g = l.narrow;
    if (f > 0.0f) {
        g = g / (1.0f + g);
    }
    float share = num_mix((1.0f - f) * tracesmokebox_lobe(mu, g), tracesmokebox_lobe(mu, l.wide), l.share);
    tracesmokesolve_plus(out, at, c);
    tracesmokesolve_plus(out, at + 3u, vec_mul(d, 0.0f - y));
    tracesmokesolve_plus(out, at + 6u, vec_mul(c, share));
}

template <typename R_>
static float3 tracesmokelobe_scatter(tracesmokelobe_Lobes l, float3 d, R_ r) {
    float g = l.narrow;
    if (tracesmokebox_draw(r) < l.share) {
        g = l.wide;
    }
    float mu = tracesmokebox_pickLobe(tracesmokebox_draw(r), g);
    return tracesmokebox_bend(d, mu, num_tau() * tracesmokebox_draw(r));
}

template <typename P_, typename E_, typename R_, typename OUT_>
static void tracesmokesolve_packet(P_ p, E_ e, uint layer, uint id, R_ r, OUT_ out, uint to) {
    uint nx = p[tracesmokesolve_NX];
    uint ny = p[tracesmokesolve_NY];
    uint nz = p[tracesmokesolve_NZ];
    uint fx = nx * 4u;
    uint fy = ny * 4u;
    uint fz = nz * 4u;
    uint jets = p[tracesmokesolve_JETS];
    float3 low = vec_load(p, tracesmokesolve_LOW);
    float3 span = vec_load(p, tracesmokesolve_SPAN);
    float3 step = vec_load(p, tracesmokesolve_STEP);
    float ds = 0.25f * num_min(step.x, num_min(step.y, step.z));
    float3 white = vec_load(p, tracesmokesolve_LOOK + tracesmokebox_ALBEDO);
    tracesmokelobe_Lobes l = tracesmokelobe_lobesOf(p, tracesmokesolve_LOOK);
    float3 eye = vec_load(p, tracesmokesolve_EYE + layer * 3u);
    uint walls = p[tracesmokesolve_BLOCKED_AT];
    uint fine = p[tracesmokesolve_FINE_AT] + layer * fx * fy * fz;
    uint busy = p[tracesmokesolve_BUSY_AT];
    tracesmokejet_Spot s = tracesmokesolve_born(p, e, layer, id, r);
    float3 c = vec_mul(float3(s.r, s.g, s.b), 4.0f * num_pi() / float(tracesmokesolve_shareOf(p, id)));
    float3 q = float3(s.x, s.y, s.z);
    float mu = 2.0f * tracesmokebox_draw(r) - 1.0f;
    float3 d = tracesmokebox_bend(float3(0.0f, 1.0f, 0.0f), mu, num_tau() * tracesmokebox_draw(r));
    tracesmokebox_Span enter = tracesmokebox_chord(q, d, low, vec_add(low, span), 3e+38f);
    bool alive = enter.end > enter.start && c.x + c.y + c.z > 0.0f;
    if (alive && enter.start > 0.0f) {
        c = vec_mul(c, num_exp(0.0f - tracesmokejet_depth(e, jets, q, d, enter.start)));
        q = tracesmokebox_along(q, d, enter.start);
    }
    uint order = 1u;
    while (alive && order <= p[tracesmokesolve_LOOK + tracesmokebox_BOUNCES]) {
        float u = num_clamp01((q.x - low.x) / span.x);
        float v = num_clamp01((q.y - low.y) / span.y);
        float w = num_clamp01((q.z - low.z) / span.z);
        float dx = d.x / span.x;
        float dy = d.y / span.y;
        float dz = d.z / span.z;
        float end = tracesmokesolve_leaves(u, v, w, dx, dy, dz);
        if (!(end > 0.0f)) {
            break;
        }
        uint cell = 0u;
        float chance = 0.0f;
        float moment = 0.0f;
        float flight = 0.0f - num_log(tracesmokebox_draw(r) + 2.980232238769531e-08f);
        float t = 0.0f;
        bool struck = false;
        while (t < end && !struck) {
            float h = num_min(end - t, ds);
            float x = num_clamp01(u + (t + 0.5f * h) * dx);
            float y = num_clamp01(v + (t + 0.5f * h) * dy);
            float z = num_clamp01(w + (t + 0.5f * h) * dz);
            uint k = (tracesmokesolve_small(uint(z * float(nz)), nz) * ny + tracesmokesolve_small(uint(y * float(ny)), ny)) * nx + tracesmokesolve_small(uint(x * float(nx)), nx);
            if (walls != 0u) {
                if (real_of(p[walls + (tracesmokesolve_small(uint(z * float(nz * 2u)), nz * 2u) * ny * 2u + tracesmokesolve_small(uint(y * float(ny * 2u)), ny * 2u)) * nx * 2u + tracesmokesolve_small(uint(x * float(nx * 2u)), nx * 2u)]) > 0.99f) {
                    end = t;
                    break;
                }
            }
            if (p[busy + k] == 0u) {
                t = t + h;
            } else {
                float tau = h * tracesmokesolve_tap(p, fine, fx, fy, fz, x * float(fx) - 0.5f, y * float(fy) - 0.5f, z * float(fz) - 0.5f);
                if (order >= 2u && tau > 0.0f) {
                    if (k != cell) {
                        tracesmokesolve_score(p, e, jets, l, c, q, d, eye, chance, moment, out, to + cell * tracesmokesolve_LANES);
                        cell = k;
                        chance = 0.0f;
                        moment = 0.0f;
                    }
                    float pass = num_exp(0.0f - tau);
                    float part = 1.0f - pass;
                    float middleOf = 0.5f - tau / 12.0f;
                    if (tau >= 0.05f) {
                        middleOf = 1.0f / tau - pass / part;
                    }
                    float blend = 1.0f / (1.0f + 4.0f * tau);
                    chance = chance + blend * part;
                    moment = moment + blend * part * (t + h * middleOf);
                    if (flight < tau) {
                        chance = chance + 1.0f - blend;
                        moment = moment + (1.0f - blend) * (t + h * flight / tau);
                    }
                }
                if (flight < tau) {
                    t = t + h * flight / tau;
                    struck = true;
                } else {
                    t = t + h;
                    flight = flight - tau;
                }
            }
        }
        tracesmokesolve_score(p, e, jets, l, c, q, d, eye, chance, moment, out, to + cell * tracesmokesolve_LANES);
        if (struck) {
            c = vec_mul(vec_scale(c, white), num_exp(0.0f - tracesmokejet_depth(e, jets, q, d, t)));
            q = tracesmokebox_along(q, d, t);
            d = tracesmokelobe_scatter(l, d, r);
            alive = c.x + c.y + c.z > 0.0f;
        } else {
            alive = false;
        }
        order = order + 1u;
    }
}

template <typename P_, typename AT_, typename OUT_>
static void tracesmokesolve_k_packet(P_ p, AT_ at, OUT_ out, uint lane, uint to, uint index_) {
    float e[tracesmokejet_MOST * tracesmokejet_POSE + 1];
    tracesmokejet_poses(p, p[tracesmokesolve_JETS_AT], p[tracesmokesolve_JETS], float(at[0u]), (thread float *)(e));
    uint r[tracesmokebox_SCRATCH] = {};
    uint at_ = index_;
    uint i = at_;
    tracesmokesolve_packet(p, e, at[0u], lane + i * tracesmokesolve_BATCHES, r, out, to);
}

static float tracesmokesolve_weigh(uint a, uint wide, float side, float blend) {
    if (a == wide) {
        return 1.0f;
    }
    if ((a + 1u == wide) || (a == wide + 1u)) {
        return side;
    }
    return 0.042f * blend;
}

template <typename P_, typename OUT_>
static void tracesmokesolve_k_collect(P_ p, OUT_ out, uint layer, uint order, uint index_) {
    uint nx = p[tracesmokesolve_NX];
    uint ny = p[tracesmokesolve_NY];
    uint nz = p[tracesmokesolve_NZ];
    uint n = p[tracesmokesolve_CELLS];
    float3 white = vec_load(p, tracesmokesolve_LOOK + tracesmokebox_ALBEDO);
    float3 step = vec_load(p, tracesmokesolve_STEP);
    uint medium = p[tracesmokesolve_MEDIUM_AT] + layer * n * 4u;
    uint from = p[tracesmokesolve_PACKETS_AT] + layer * n * tracesmokesolve_LANES;
    uint turn = tracesmokesolve_plane(p, 0u, 0u, layer, true);
    bool seen = order == 2u;
    uint at_ = index_;
    uint i = at_;
    for (uint k = 0u; k < 8u; k++) {
        out[i * 8u + k] = 0u;
    }
    if (real_of(p[turn + i * 4u + 3u]) > 0.0f) {
        float3 sum = tracesmokebox_gray(0.0f);
        float3 lean = tracesmokebox_gray(0.0f);
        if (order <= 2u) {
            float blend = 0.0f;
            if (seen) {
                blend = tracesmokebox_smooth(0.05f, 1.0f, real_of(p[medium + i * 4u + 1u]) * num_min(step.x, num_min(step.y, step.z)));
            }
            float side = 0.25f;
            if (seen) {
                side = 0.125f;
            }
            side = num_mix(side, 0.34f, blend);
            uint wide = 1u;
            if (blend > 0.0f) {
                wide = 2u;
            }
            float mass = 0.0f;
            uint x = i % nx;
            uint y = i / nx % ny;
            uint z = i / (nx * ny);
            for (uint c = 0u, c_end = (2u * wide + 1u) * (2u * wide + 1u) * (2u * wide + 1u); c < c_end; c++) {
                uint a = c % (2u * wide + 1u);
                uint b = c / (2u * wide + 1u) % (2u * wide + 1u);
                uint d = c / ((2u * wide + 1u) * (2u * wide + 1u));
                if (((((x + a >= wide && y + b >= wide) && z + d >= wide) && x + a < nx + wide) && y + b < ny + wide) && z + d < nz + wide) {
                    uint j = ((z + d - wide) * ny + y + b - wide) * nx + x + a - wide;
                    if (!(real_of(p[medium + j * 4u + 2u]) > 0.0f)) {
                        float w = tracesmokesolve_weigh(a, wide, side, blend) * tracesmokesolve_weigh(b, wide, side, blend) * tracesmokesolve_weigh(d, wide, side, blend);
                        uint at = from + j * tracesmokesolve_LANES;
                        if (seen) {
                            sum = vec_add(sum, vec_mul(vec_load(p, at + 6u), w));
                        } else {
                            sum = vec_add(sum, vec_mul(vec_load(p, at), w));
                            lean = vec_add(lean, vec_mul(vec_load(p, at + 3u), w));
                        }
                        mass = mass + w * real_of(p[medium + j * 4u + 1u]);
                    }
                }
            }
            if (!seen) {
                lean = vec_mul(lean, 1.0f / num_max(tracesmokebox_luma(sum), 1e-20f));
            }
            sum = vec_mul(vec_scale(sum, white), 1.0f / num_max(mass * step.x * step.y * step.z, 1e-20f));
        }
        vec_store(out, i * 8u, sum);
        out[i * 8u + 3u] = word_of(1.0f);
        vec_store(out, i * 8u + 4u, lean);
        out[i * 8u + 7u] = word_of(1.0f);
    }
}

static float tracesmokebox_peak(float3 c) {
    return num_max(c.x, num_max(c.y, c.z));
}

template <typename P_>
static float3 tracesmokesolve_screen(P_ p, uint medium, uint c, uint axis, bool up, float h, float3 white) {
    uint nx = p[tracesmokesolve_NX];
    uint ny = p[tracesmokesolve_NY];
    uint at = c % nx;
    if (axis == 1u) {
        at = c / nx % ny;
    }
    if (axis == 2u) {
        at = c / (nx * ny);
    }
    uint jump = 1u;
    if (axis == 1u) {
        jump = nx;
    }
    if (axis == 2u) {
        jump = nx * ny;
    }
    uint many = at;
    if (up) {
        many = p[axis] - 1u - at;
    }
    if (many == 0u) {
        return tracesmokebox_gray(1.0f);
    }
    uint j = c;
    float r = 0.0f;
    float g = 0.0f;
    float b = 0.0f;
    for (uint k = 0u, k_end = many; k < k_end; k++) {
        if (up) {
            j = j + jump;
        } else {
            j = j - jump;
        }
        uint m = medium + j * 4u;
        if (real_of(p[m + 2u]) > 0.0f) {
            return tracesmokebox_gray(0.0f);
        }
        float all = real_of(p[m]) + real_of(p[m + 3u]);
        if (k == 0u) {
            if (all > 0.0f) {
                return tracesmokebox_gray(0.0f);
            }
        } else {
            float wet = real_of(p[m + 1u]);
            r = r + h * num_max(0.0f, all - wet * white.x);
            g = g + h * num_max(0.0f, all - wet * white.y);
            b = b + h * num_max(0.0f, all - wet * white.z);
        }
    }
    return float3(num_exp(0.0f - r), num_exp(0.0f - g), num_exp(0.0f - b));
}

template <typename P_, typename TAG_, typename DARK_, typename FAR_, typename RHS_, typename PHI_>
static void tracesmokesolve_k_spreadStart(P_ p, TAG_ tag, DARK_ dark, FAR_ far, RHS_ rhs, PHI_ phi, uint layer, uint index_) {
    uint n = p[tracesmokesolve_CELLS];
    float3 step = vec_load(p, tracesmokesolve_STEP);
    float3 white = vec_load(p, tracesmokesolve_LOOK + tracesmokebox_ALBEDO);
    float3 sky = vec_load(p, tracesmokesolve_LOOK + tracesmokebox_SKY);
    bool lit = sky.x + sky.y + sky.z > 0.0f;
    bool impact = (p[tracesmokesolve_LOOK + tracesmokebox_FLAGS] & tracesmokebox_impact) != 0u;
    tracesmokelobe_Lobes l = tracesmokelobe_lobesOf(p, tracesmokesolve_LOOK);
    float g = tracesmokelobe_mean(l);
    float ahead = tracesmokelobe_forward(l, white);
    float least = num_min(step.x, num_min(step.y, step.z));
    uint medium = p[tracesmokesolve_MEDIUM_AT] + layer * n * 4u;
    uint last = p[tracesmokesolve_LAST_AT] + layer * p[tracesmokesolve_GROUPS] * n * 4u;
    uint at_ = index_;
    uint i = at_;
    float total = real_of(p[medium + i * 4u]) + real_of(p[medium + i * 4u + 3u]);
    float wet = real_of(p[medium + i * 4u + 1u]);
    if (real_of(p[medium + i * 4u + 2u]) > 0.5f || ((wet == 0.0f) && total * least >= 1.0f)) {
        tag[i] = tracesmokesolve_WALL;
    } else if (total > 0.0f) {
        tag[i] = tracesmokesolve_FOG;
        float turns = wet * tracesmokebox_peak(white);
        far[i] = num_min(1.0f / (3.0f * (total - turns + turns * (1.0f - g))), tracesmokesolve_FARTHEST);
        float3 f = vec_load(p, last + i * 4u);
        if (p[tracesmokesolve_GROUPS] > 1u) {
            f = vec_add(f, vec_load(p, last + (n + i) * 4u));
        }
        dark[i * 3u] = num_max(0.0f, total - wet * white.x);
        dark[i * 3u + 1u] = num_max(0.0f, total - wet * white.y);
        dark[i * 3u + 2u] = num_max(0.0f, total - wet * white.z);
        rhs[i * 3u] = wet * (white.x - ahead) * f.x;
        rhs[i * 3u + 1u] = wet * (white.y - ahead) * f.y;
        rhs[i * 3u + 2u] = wet * (white.z - ahead) * f.z;
        if (lit) {
            float3 open = tracesmokebox_gray(0.0f);
            for (uint k = 0u; k < 3u; k++) {
                for (uint side = 0u; side < 2u; side++) {
                    float h = step.x;
                    if (k == 1u) {
                        h = step.y;
                    }
                    if (k == 2u) {
                        h = step.z;
                    }
                    float view = 1.0f;
                    if (impact) {
                        view = 0.5f;
                        if (k == 1u) {
                            view = float(side);
                        }
                    }
                    open = vec_add(open, vec_mul(tracesmokesolve_screen(p, medium, i, k, side == 1u, h, white), view / h));
                }
            }
            rhs[i * 3u] = rhs[i * 3u] + num_tau() * sky.x * open.x;
            rhs[i * 3u + 1u] = rhs[i * 3u + 1u] + num_tau() * sky.y * open.y;
            rhs[i * 3u + 2u] = rhs[i * 3u + 2u] + num_tau() * sky.z * open.z;
        }
        if (impact) {
            phi[i * 3u] = num_tau() * sky.x;
            phi[i * 3u + 1u] = num_tau() * sky.y;
            phi[i * 3u + 2u] = num_tau() * sky.z;
        }
    }
}

template <typename S_, typename TAG_, typename DARK_, typename FAR_>
static void tracesmokesolve_k_spreadCoarsen(S_ s, TAG_ tag, DARK_ dark, FAR_ far, uint l, uint index_) {
    uint fx = s[l * 4u - 4u];
    uint fy = s[l * 4u - 3u];
    uint fz = s[l * 4u - 2u];
    uint nx = s[l * 4u];
    uint ny = s[l * 4u + 1u];
    uint at_ = index_;
    uint i = at_;
    uint to = s[l * 4u + 3u] + i;
    float sum = 0.0f;
    float r = 0.0f;
    float g = 0.0f;
    float b = 0.0f;
    uint count = 0u;
    uint walls = 0u;
    for (uint k = 0u; k < 8u; k++) {
        uint x = i % nx * 2u + (k & 1u);
        uint y = i / nx % ny * 2u + ((k >> 1u) & 1u);
        uint z = i / (nx * ny) * 2u + (k >> 2u);
        if ((x < fx && y < fy) && z < fz) {
            uint c = s[l * 4u - 1u] + (z * fy + y) * fx + x;
            if (tag[c] == tracesmokesolve_WALL) {
                walls = walls + 1u;
            }
            if (tag[c] == tracesmokesolve_FOG) {
                sum = sum + far[c];
                r = r + dark[c * 3u];
                g = g + dark[c * 3u + 1u];
                b = b + dark[c * 3u + 2u];
                count = count + 1u;
            }
        }
    }
    tag[to] = tracesmokesolve_AIR;
    if (walls > 0u) {
        tag[to] = tracesmokesolve_WALL;
    } else if (count > 0u) {
        tag[to] = tracesmokesolve_FOG;
        far[to] = sum / float(count);
        dark[to * 3u] = r * 0.125f;
        dark[to * 3u + 1u] = g * 0.125f;
        dark[to * 3u + 2u] = b * 0.125f;
    }
}

template <typename S_, typename TAG_, typename FAR_, typename PHI_, typename OUT_>
static void tracesmokesolve_faces(S_ s, uint l, float3 step, TAG_ tag, FAR_ far, PHI_ phi, uint x, uint y, uint z, OUT_ out) {
    uint nx = s[l * 4u];
    uint ny = s[l * 4u + 1u];
    uint nz = s[l * 4u + 2u];
    uint c = s[l * 4u + 3u] + (z * ny + y) * nx + x;
    float own = far[c];
    float loss = 0.0f;
    float r = 0.0f;
    float g = 0.0f;
    float b = 0.0f;
    for (uint f = 0u; f < 6u; f++) {
        uint j = c;
        float h = 1.0f / step.x;
        bool there = false;
        if (f == 0u) {
            there = x > 0u;
        } else if (f == 1u) {
            there = x + 1u < nx;
        } else if (f == 2u) {
            there = y > 0u;
        } else if (f == 3u) {
            there = y + 1u < ny;
        } else if (f == 4u) {
            there = z > 0u;
        } else {
            there = z + 1u < nz;
        }
        if (there) {
            if (f == 0u) {
                j = c - 1u;
            } else if (f == 1u) {
                j = c + 1u;
            } else if (f == 2u) {
                j = c - nx;
            } else if (f == 3u) {
                j = c + nx;
            } else if (f == 4u) {
                j = c - nx * ny;
            } else {
                j = c + nx * ny;
            }
        }
        if ((f == 2u) || (f == 3u)) {
            h = 1.0f / step.y;
        }
        if (f > 3u) {
            h = 1.0f / step.z;
        }
        if (there) {
            there = tag[j] == tracesmokesolve_FOG;
        }
        if (there) {
            float a = 2.0f * own * far[j] / num_max(own + far[j], 1e-30f) * h * h;
            loss = loss + a;
            r = r + a * phi[j * 3u];
            g = g + a * phi[j * 3u + 1u];
            b = b + a * phi[j * 3u + 2u];
        } else {
            loss = loss + 0.5f * h;
        }
    }
    out[0u] = loss;
    out[1u] = r;
    out[2u] = g;
    out[3u] = b;
}

template <typename S_, typename TAG_, typename DARK_, typename FAR_, typename RHS_, typename PHI_, typename NEXT_>
static void tracesmokesolve_k_spreadSmooth(S_ s, TAG_ tag, DARK_ dark, FAR_ far, RHS_ rhs, PHI_ phi, NEXT_ next, uint l, float3 step, uint index_) {
    uint nx = s[l * 4u];
    uint ny = s[l * 4u + 1u];
    uint base = s[l * 4u + 3u];
    float o[4u] = {};
    uint at_ = index_;
    uint i = at_;
    uint c = base + i;
    if (tag[c] == tracesmokesolve_FOG) {
        tracesmokesolve_faces(s, l, step, tag, far, phi, i % nx, i / nx % ny, i / (nx * ny), o);
        for (uint k = 0u; k < 3u; k++) {
            next[c * 3u + k] = phi[c * 3u + k] * 0.2f + 0.8f * (rhs[c * 3u + k] + o[1u + k]) / num_max(dark[c * 3u + k] + o[0u], 1e-30f);
        }
    }
}

template <typename S_, typename TAG_, typename PHI_>
static void tracesmokesolve_k_spreadProlong(S_ s, TAG_ tag, PHI_ phi, uint l, uint index_) {
    uint nx = s[l * 4u];
    uint ny = s[l * 4u + 1u];
    uint nz = s[l * 4u + 2u];
    uint cx = s[l * 4u + 4u];
    uint cy = s[l * 4u + 5u];
    uint cz = s[l * 4u + 6u];
    uint base = s[l * 4u + 7u];
    uint at_ = index_;
    uint i = at_;
    uint c = s[l * 4u + 3u] + i;
    uint x = i % nx;
    uint y = i / nx % ny;
    uint z = i / (nx * ny);
    if ((tag[c] == tracesmokesolve_FOG) && (tag[base + (z / 2u * cy + y / 2u) * cx + x / 2u] == tracesmokesolve_FOG)) {
        float u = num_clamp((float(x) + 0.5f) * float(cx) / float(nx) - 0.5f, 0.0f, float(cx - 1u));
        float v = num_clamp((float(y) + 0.5f) * float(cy) / float(ny) - 0.5f, 0.0f, float(cy - 1u));
        float t = num_clamp((float(z) + 0.5f) * float(cz) / float(nz) - 0.5f, 0.0f, float(cz - 1u));
        x = uint(u);
        y = uint(v);
        z = uint(t);
        u = u - float(x);
        v = v - float(y);
        t = t - float(z);
        uint sx = 0u;
        uint sy = 0u;
        uint sz = 0u;
        if (x + 1u < cx) {
            sx = 3u;
        }
        if (y + 1u < cy) {
            sy = cx * 3u;
        }
        if (z + 1u < cz) {
            sz = cx * cy * 3u;
        }
        uint at = (base + (z * cy + y) * cx + x) * 3u;
        for (uint k = 0u; k < 3u; k++) {
            float a = num_mix(num_mix(phi[at + k], phi[at + sx + k], u), num_mix(phi[at + sy + k], phi[at + sx + sy + k], u), v);
            float b = num_mix(num_mix(phi[at + sz + k], phi[at + sz + sx + k], u), num_mix(phi[at + sz + sy + k], phi[at + sz + sx + sy + k], u), v);
            phi[c * 3u + k] = phi[c * 3u + k] + a + (b - a) * t;
        }
    }
}

template <typename P_>
static tracesmokebox_Four tracesmokesolve_between(P_ p, uint at, float u, float v, float t) {
    uint nx = p[tracesmokesolve_NX];
    uint ny = p[tracesmokesolve_NY];
    uint nz = p[tracesmokesolve_NZ];
    float x = num_clamp(u * float(nx) - 0.5f, 0.0f, float(nx - 1u));
    float y = num_clamp(v * float(ny) - 0.5f, 0.0f, float(ny - 1u));
    float z = num_clamp(t * float(nz) - 0.5f, 0.0f, float(nz - 1u));
    float r = 0.0f;
    float g = 0.0f;
    float b = 0.0f;
    float a = 0.0f;
    for (uint k = 0u; k < 8u; k++) {
        float w = 1.0f;
        uint i = uint(x);
        uint j = uint(y);
        uint l = uint(z);
        if ((k & 1u) == 1u) {
            w = w * (x - float(i));
            i = tracesmokesolve_small(i + 1u, nx);
        } else {
            w = w * (1.0f - x + float(i));
        }
        if (((k >> 1u) & 1u) == 1u) {
            w = w * (y - float(j));
            j = tracesmokesolve_small(j + 1u, ny);
        } else {
            w = w * (1.0f - y + float(j));
        }
        if ((k >> 2u) == 1u) {
            w = w * (z - float(l));
            l = tracesmokesolve_small(l + 1u, nz);
        } else {
            w = w * (1.0f - z + float(l));
        }
        w = w / float(p[tracesmokesolve_LAYERS]);
        if (w > 0.0f) {
            for (uint layer = 0u, layer_end = p[tracesmokesolve_LAYERS]; layer < layer_end; layer++) {
                uint c = at + (layer * p[tracesmokesolve_CELLS] + (l * ny + j) * nx + i) * 4u;
                r = r + w * real_of(p[c]);
                g = g + w * real_of(p[c + 1u]);
                b = b + w * real_of(p[c + 2u]);
                a = a + w * real_of(p[c + 3u]);
            }
        }
    }
    return tracesmokebox_Four{r, g, b, a};
}

template <typename P_, typename LIGHT_, typename TURN_>
static void tracesmokesolve_k_pack(P_ p, LIGHT_ light, TURN_ turn, uint index_) {
    uint at_ = index_;
    uint i = at_;
    float u = (float(i % light[0u]) + 0.5f) / float(light[0u]);
    float v = (float(i / light[0u] % light[1u]) + 0.5f) / float(light[1u]);
    float w = (float(i / (light[0u] * light[1u])) + 0.5f) / float(light[2u]);
    float3 e = tracesmokebox_gray(0.0f);
    for (uint g = 0u, g_end = p[tracesmokesolve_GROUPS]; g < g_end; g++) {
        uint many = 4u;
        if ((g == 0u) && (p[tracesmokesolve_PACKETS_AT] != 0u)) {
            many = 2u;
        }
        for (uint k = 0u, k_end = many; k < k_end; k++) {
            tracesmokebox_Four a = tracesmokesolve_between(p, tracesmokesolve_plane(p, k, g, 0u, false), u, v, w);
            e = vec_add(e, float3(a.r, a.g, a.b));
        }
    }
    tracesmokebox_Four a = tracesmokesolve_between(p, p[tracesmokesolve_FLOW_AT], u, v, w);
    vec_store(light, 16u + i * 4u, float3(a.r, a.g, a.b));
    vec_store(turn, 16u + i * 4u, e);
    turn[16u + i * 4u + 3u] = word_of(a.a);
}

template <typename W_>
static float tracesmokebox_pitch(W_ w, uint g, uint k) {
    if (w[g + 8u + k] == 0u) {
        return real_of(w[g + 4u]);
    }
    return real_of(w[g + 8u + k]);
}

template <typename P_, typename GRID_, typename OUT_>
static void tracesmokesolve_k_given(P_ p, GRID_ grid, OUT_ out, uint index_) {
    uint n = grid[0u] * grid[1u] * grid[2u];
    float high = tracesmokebox_pitch(grid, 0u, 1u);
    uint at_ = index_;
    uint i = at_;
    float sigma = 0.0f;
    for (uint t = 0u, t_end = p[tracesmokesolve_LAYERS]; t < t_end; t++) {
        sigma = sigma + real_of(p[p[tracesmokesolve_SMOKE_AT] + t * n + i]) / float(p[tracesmokesolve_LAYERS]);
    }
    float full = 1.0f - num_exp(0.0f - sigma * high);
    float u = (float(i % grid[0u]) + 0.5f) / float(grid[0u]);
    float v = (float(i / grid[0u] % grid[1u]) + 0.5f) / float(grid[1u]);
    float w = (float(i / (grid[0u] * grid[1u])) + 0.5f) / float(grid[2u]);
    for (uint g = 0u, g_end = p[tracesmokesolve_GROUPS]; g < g_end; g++) {
        tracesmokebox_Four a = tracesmokesolve_between(p, tracesmokesolve_plane(p, 0u, g, 0u, false), u, v, w);
        if (a.a > 0.0f) {
            float k = full * tracesmokebox_FLAT / a.a;
            uint at = i * 8u;
            if ((g == 0u) && p[tracesmokesolve_JETS] > 0u) {
                at = at + 4u;
            }
            vec_store(out, at, float3(a.r * k, a.g * k, a.b * k));
        }
    }
    out[i * 8u + 3u] = word_of(full);
    out[i * 8u + 7u] = word_of(1.0f);
}

// tracesmokesolve.restrict adds each fine cell to the coarse one above it. Here each coarse
// cell collects the up to eight below it, in the same order.
// @kernel spreadDown: s=buffer tag=buffer dark=floats far=floats rhs=floats phi=floats l=whole step=vector
static void steam_spreadDown(device uint *s, device uint *tag, device float *dark, device float *far, device float *rhs, device float *phi, uint l, float3 step, uint index_) {
    uint nx = s[l * 4], ny = s[l * 4 + 1], nz = s[l * 4 + 2], cx = s[l * 4 + 4], cy = s[l * 4 + 5];
    uint to = (s[l * 4 + 7] + index_) * 3;
    uint3 low = 2 * uint3(index_ % cx, index_ / cx % cy, index_ / (cx * cy));
    float3 sum = float3(0.0f);
    for (uint k = 0; k < 8; k++) {
        uint x = low.x + (k & 1), y = low.y + (k >> 1 & 1), z = low.z + (k >> 2);
        if (x >= nx || y >= ny || z >= nz) continue;
        uint c = s[l * 4 + 3] + (z * ny + y) * nx + x;
        if (tag[c] != tracesmokesolve_FOG) continue;
        float o[4];
        tracesmokesolve_faces(s, l, step, tag, far, phi, x, y, z, o);
        for (uint j = 0; j < 3; j++) sum[j] += 0.125f * (rhs[c * 3 + j] + o[1 + j] - (dark[c * 3 + j] + o[0]) * phi[c * 3 + j]);
    }
    for (uint j = 0; j < 3; j++) {
        rhs[to + j] = sum[j];
        phi[to + j] = 0.0f;
    }
}

// The light of one packet out of `stride`, for the scale of the sums.
// @kernel packetBright: p=buffer out=buffer layer=whole stride=whole
static void steam_packetBright(device uint *p, device uint *out, uint layer, uint stride, uint index_) {
    uint id = index_ * stride + index_ % stride;
    float e[tracesmokejet_MOST * tracesmokejet_POSE + 1];
    tracesmokejet_poses(p, p[tracesmokesolve_JETS_AT], p[tracesmokesolve_JETS], float(layer), (thread float *)e);
    uint r[tracesmokebox_SCRATCH] = {};
    tracesmokejet_Spot s = tracesmokesolve_born(p, (thread float *)e, layer, id, r);
    out[index_] = word_of(max(max(s.r, s.g), s.b) * 4.0f * M_PI_F / float(tracesmokesolve_shareOf(p, id)));
}

// A packet adds at most about its light to a cell, once for each flight. With 2^28 units for
// the brightest one, 2^26 packets of 100 flights stay below 2^61, and that leaves room for
// some that are brighter than all in the sample.
// @kernel packetScale: out=buffer most=held-real
static void steam_packetScale(device uint *out, float most, uint index_) {
    out[0] = word_of(most > 0.0f ? 268435456.0f / most : 0.0f);
    out[1] = word_of(most / 268435456.0f);
}

// @kernel packetSums: out=buffer sums=buffer
static void steam_packetSums(device uint *out, device uint *sums, uint index_) {
    long units = long(ulong(out[3 + 2 * index_]) << 32 | out[2 + 2 * index_]);
    sums[index_] = word_of(float(units) * real_of(out[1]));
}

// kernel direct: p=buffer none=buffer out=buffer first=whole per=whole size=whole base=whole
kernel void direct(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    tracesmokecone_k_direct(buffer0, buffer1, buffer2, (words_[0] + index_ / words_[1]), words_[3] + (words_[0] + index_ / words_[1]) * words_[2], index_ % words_[1]);
}

// kernel cascade: p=buffer extra=buffer out=buffer many=whole first=whole per=whole size=whole base=whole
kernel void cascade(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    tracesmokecone_k_cascade(buffer0, buffer1, buffer2, (words_[1] + index_ / words_[2]), words_[4] + (words_[1] + index_ / words_[2]) * words_[3], words_[0], index_ % words_[2]);
}

// kernel orderFirst: p=buffer blocked=buffer out=buffer many=whole first=whole per=whole size=whole base=whole
kernel void orderFirst(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    tracesmokeorder_k_orderFirst(buffer0, buffer1, buffer2, (words_[1] + index_ / words_[2]), words_[4] + (words_[1] + index_ / words_[2]) * words_[3], words_[0], index_ % words_[2]);
}

// kernel orderGather: q=buffer order=buffer out=buffer first=whole per=whole size=whole base=whole
kernel void orderGather(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    tracesmokeorder_k_orderGather(buffer0, buffer1, buffer2, (words_[0] + index_ / words_[1]), words_[3] + (words_[0] + index_ / words_[1]) * words_[2], index_ % words_[1]);
}

// kernel orderSky: q=buffer out=buffer first=whole per=whole size=whole base=whole
kernel void orderSky(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    tracesmokeorder_k_orderSky(buffer0, buffer1, (words_[0] + index_ / words_[1]), words_[3] + (words_[0] + index_ / words_[1]) * words_[2], index_ % words_[1]);
}

// kernel first: p=buffer at=buffer out=buffer first=whole per=whole size=whole base=whole
kernel void first(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    tracesmokesolve_k_first(buffer0, buffer1, buffer2, (words_[0] + index_ / words_[1]), words_[3] + (words_[0] + index_ / words_[1]) * words_[2], index_ % words_[1]);
}

// kernel gather: p=buffer at=buffer out=buffer first=whole per=whole size=whole base=whole
kernel void gather(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    tracesmokesolve_k_gather(buffer0, buffer1, buffer2, (words_[0] + index_ / words_[1]), words_[3] + (words_[0] + index_ / words_[1]) * words_[2], index_ % words_[1]);
}

// kernel packet: p=buffer at=buffer out=buffer lane=whole to=whole
kernel void packet(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    tracesmokesolve_k_packet(buffer0, buffer1, buffer2, words_[0], words_[1], index_);
}

// kernel collect: p=buffer out=buffer layer=whole order=whole
kernel void collect(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    tracesmokesolve_k_collect(buffer0, buffer1, words_[0], words_[1], index_);
}

// kernel spreadStart: p=buffer tag=buffer dark=buffer far=buffer rhs=buffer phi=buffer layer=whole
kernel void spreadStart(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], device uint *buffer3 [[buffer(3)]], device uint *buffer4 [[buffer(4)]], device uint *buffer5 [[buffer(5)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    tracesmokesolve_k_spreadStart(buffer0, buffer1, (device float *)buffer2, (device float *)buffer3, (device float *)buffer4, (device float *)buffer5, words_[0], index_);
}

// kernel spreadCoarsen: s=buffer tag=buffer dark=buffer far=buffer l=whole
kernel void spreadCoarsen(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], device uint *buffer3 [[buffer(3)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    tracesmokesolve_k_spreadCoarsen(buffer0, buffer1, (device float *)buffer2, (device float *)buffer3, words_[0], index_);
}

// kernel spreadSmooth: s=buffer tag=buffer dark=buffer far=buffer rhs=buffer phi=buffer next=buffer l=whole stepX=real stepY=real stepZ=real
kernel void spreadSmooth(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], device uint *buffer3 [[buffer(3)]], device uint *buffer4 [[buffer(4)]], device uint *buffer5 [[buffer(5)]], device uint *buffer6 [[buffer(6)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    tracesmokesolve_k_spreadSmooth(buffer0, buffer1, (device float *)buffer2, (device float *)buffer3, (device float *)buffer4, (device float *)buffer5, (device float *)buffer6, words_[0], float3(real_of(words_[1]), real_of(words_[2]), real_of(words_[3])), index_);
}

// kernel spreadProlong: s=buffer tag=buffer phi=buffer l=whole
kernel void spreadProlong(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    tracesmokesolve_k_spreadProlong(buffer0, buffer1, (device float *)buffer2, words_[0], index_);
}

// kernel pack: p=buffer light=buffer turn=buffer
kernel void pack(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    tracesmokesolve_k_pack(buffer0, buffer1, buffer2, index_);
}

// kernel given: p=buffer grid=buffer out=buffer
kernel void given(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    tracesmokesolve_k_given(buffer0, buffer1, buffer2, index_);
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

// kernel spreadDown: s=buffer tag=buffer dark=buffer far=buffer rhs=buffer phi=buffer l=whole stepX=real stepY=real stepZ=real
kernel void spreadDown(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], device uint *buffer3 [[buffer(3)]], device uint *buffer4 [[buffer(4)]], device uint *buffer5 [[buffer(5)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    steam_spreadDown(buffer0, buffer1, (device float *)buffer2, (device float *)buffer3, (device float *)buffer4, (device float *)buffer5, words_[0], float3(real_of(words_[1]), real_of(words_[2]), real_of(words_[3])), index_);
}

// kernel packetBright: p=buffer out=buffer layer=whole stride=whole
kernel void packetBright(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    steam_packetBright(buffer0, buffer1, words_[0], words_[1], index_);
}

// kernel packetScale: out=buffer most=held-real
kernel void packetScale(device uint *buffer0 [[buffer(0)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    steam_packetScale(buffer0, real_of(held_[words_[0]]), index_);
}

// kernel packetSums: out=buffer sums=buffer
kernel void packetSums(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    steam_packetSums(buffer0, buffer1, index_);
}
