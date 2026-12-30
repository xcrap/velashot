// Made by solve.py from solve_core.metal,  and the
// packages below. Do not edit: change those and run it again.
// from d952ab7fe50c0577b2687cd24f824480aaca541c: elastic fluid hair hairvolume liquid num solid solidpcg solve vec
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

constant uint elastic_COUNT = 81u;
constant uint elastic_FIRST = 80u;
constant uint elastic_GAP = 88u;
constant uint elastic_MASS = 13u;
constant uint elastic_METRIC = 126u;
constant uint elastic_OLD = 6u;
constant uint elastic_PLACE = 0u;
constant uint elastic_RADIUS = 12u;
constant uint elastic_SPEED = 3u;
constant uint elastic_STRIDE = 82u;
constant uint hair_BEND = 20u;
constant uint hair_BEND_RATIO = 106u;
constant uint hair_DAMPING = 2u;
constant uint hair_DRAG = 3u;
constant uint hair_EXTEND = 19u;
constant uint hair_GOAL = 14u;
constant uint elastic_GRAVITY = 83u;
constant uint hair_GRAVITY = elastic_GRAVITY;
constant uint hair_HEAD = 0u;
constant uint hair_HOLD = 5u;
constant uint hair_INVERSE = 17u;
constant uint elastic_ITERATIONS = 87u;
constant uint hair_ITERATIONS = elastic_ITERATIONS;
constant uint hair_KNOTS = 1u;
constant uint hair_LENGTH = 18u;
constant uint hair_MOMENT = 22u;
constant uint hairvolume_NODE = 41u;
constant uint hair_NODE = hairvolume_NODE;
constant uint hair_POLE = 28u;
constant uint hair_STAY = 4u;
constant uint hair_STRAND = 8u;
constant uint hair_TENSION = 21u;
constant uint hairvolume_AMBIENT = 91u;
constant uint hair_WIND = hairvolume_AMBIENT;
constant uint hairvolume_ACTIVE = 101u;
constant uint hairvolume_CELLS = 3u;
constant uint hairvolume_CLING = 97u;
constant uint hairvolume_COMMON = 10u;
constant uint hairvolume_DAMPING = 96u;
constant uint hairvolume_DX = 4u;
constant uint hairvolume_ENTRAINMENT = 98u;
constant uint hairvolume_FIELD = 6u;
constant uint hairvolume_FRICTION = 95u;
constant uint hairvolume_HEAD = 16u;
constant uint hairvolume_LOW = 5u;
constant uint hairvolume_NX = 0u;
constant uint hairvolume_NY = 1u;
constant uint hairvolume_NZ = 2u;
constant uint hairvolume_PUSH = 34u;
constant uint hairvolume_RATE = 37u;
constant uint hairvolume_SCALE = 9u;
constant uint hairvolume_SUM = 5u;
constant uint hairvolume_USUAL = 33u;
constant uint hairvolume_VOLUME = 31u;
constant uint hairvolume_WAVE = 8u;
constant uint hairvolume_WIND = 38u;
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
constant uint solid_BIND = 4u;
constant uint solid_BULK = 99u;
constant uint solid_CELL = 33u;
constant uint solid_CELLS = 94u;
constant uint solid_CORRECTION = 18u;
constant uint solid_DAMPING = 100u;
constant uint solid_DRAG = 101u;
constant uint solid_GRAVITY = elastic_GRAVITY;
constant uint solid_MU = 98u;
constant uint solid_NX = 90u;
constant uint solid_NY = 91u;
constant uint solid_NZ = 92u;
constant uint solid_PEAK = 19u;
constant uint solid_PIN = 17u;
constant uint solid_SIZE = 93u;
constant uint solid_SPLIT = 114u;
constant uint solid_TARGET = 14u;
constant uint solid_VERTICES = 96u;
constant uint solidpcg_BODY = 12u;
constant uint solidpcg_BULK = 1u;
constant uint solidpcg_CELL = 242u;
constant uint solidpcg_CONTACT = 14u;
constant uint solidpcg_COUNT = 3u;
constant uint solidpcg_DJ = 154u;
constant uint solidpcg_GRADS = 8u;
constant uint solidpcg_HEAD = 200u;
constant uint solidpcg_INV = 13u;
constant uint solidpcg_LINKS = 20u;
constant uint solidpcg_MU = 0u;
constant uint solidpcg_NEXT = 202u;
constant uint solidpcg_NODE = 31u;
constant uint solidpcg_P = 2u;
constant uint solidpcg_PRESS = 9u;
constant uint solidpcg_PRODUCT = 178u;
constant uint solidpcg_Q = 3u;
constant uint solidpcg_QUAD = 210u;
constant uint solidpcg_R = 1u;
constant uint solidpcg_SCALE = 6u;
constant uint solidpcg_STATE = 10u;
constant uint solidpcg_VIRTUAL = 7u;
constant uint solidpcg_VISCOUS = 2u;
constant uint solidpcg_VOL = 8u;
constant uint solidpcg_Z = 4u;

struct hairvolume_Spot {
    uint base;
    float3 t;
};

template <typename GRID_>
static uint hairvolume_field(GRID_ grid, uint c) {
    return hairvolume_HEAD + hairvolume_SUM * grid[hairvolume_CELLS] + hairvolume_FIELD * c;
}

static float hairvolume_pressure(float phi, float usual, float dx, float dt, float fast, float scale) {
    if (!(phi > usual) || !(dt > 0.0f) || !(scale > 0.0f)) {
        return 0.0f;
    }
    float excess = phi / usual - 1.0f;
    float wave = 0.5f * dx / dt;
    float speed2 = num_min(0.03f * fast * phi * phi, wave * wave);
    return num_min(4.0f * wave * wave, scale * speed2 * excess * excess / (excess + 0.1f));
}

template <typename GRID_>
static void hairvolume_solveCell(GRID_ grid, uint c, float dt) {
    uint nx = grid[hairvolume_NX];
    uint ny = grid[hairvolume_NY];
    uint x = c % nx;
    uint y = c / nx % ny;
    uint z = c / (nx * ny);
    if (((((x > 0u && y > 0u) && z > 0u) && x + 1u < nx) && y + 1u < ny) && z + 1u < grid[hairvolume_NZ]) {
        float phi = 0.0f;
        float3 mean = float3(0.0f, 0.0f, 0.0f);
        float rest = 0.0f;
        for (uint k = 0u; k < 27u; k++) {
            uint i = k % 3u;
            uint j = k / 3u % 3u;
            uint l = k / 9u;
            uint p = hairvolume_HEAD + hairvolume_SUM * (c - 1u - nx - nx * ny + i + nx * (j + ny * l));
            float q = 0.015625f;
            if (i == 1u) {
                q = 2.0f * q;
            }
            if (j == 1u) {
                q = 2.0f * q;
            }
            if (l == 1u) {
                q = 2.0f * q;
            }
            phi = phi + q * real_of(grid[p]);
            mean = vec_add(mean, vec_mul(vec_load(grid, p + 1u), q));
            rest = rest + q * real_of(grid[p + 4u]);
        }
        float inv = 1.0f / num_max(phi, 1e-12f);
        float usual = num_max(rest * inv, num_max(1e-09f, 0.2f * real_of(grid[hairvolume_COMMON])));
        phi = num_min(phi, 0.65f);
        uint out = hairvolume_field(grid, c);
        grid[out] = word_of(phi);
        vec_store(grid, out + 1u, vec_mul(mean, inv));
        grid[out + 4u] = word_of(usual);
        grid[out + 5u] = word_of(hairvolume_pressure(phi, usual, real_of(grid[hairvolume_DX]), dt, real_of(grid[hairvolume_WAVE]), real_of(grid[hairvolume_SCALE])));
    }
}

template <typename GRID_>
static void hairvolume_k_density(GRID_ grid, float dt, uint index_) {
    uint at_ = index_;
    uint c = at_;
    hairvolume_solveCell(grid, c, dt);
}

template <typename W_>
static float3 liquid_read(W_ w, uint at) {
    return float3(real_of(w[at]), real_of(w[at + 1u]), real_of(w[at + 2u]));
}

template <typename GRID_>
static hairvolume_Spot hairvolume_locate(GRID_ grid, float3 x) {
    float3 d = vec_mul(vec_sub(x, vec_load(grid, hairvolume_LOW)), 1.0f / real_of(grid[hairvolume_DX]));
    float a = num_clamp(d.x, 1.0f, float(grid[hairvolume_NX] - 3u));
    float b = num_clamp(d.y, 1.0f, float(grid[hairvolume_NY] - 3u));
    float c = num_clamp(d.z, 1.0f, float(grid[hairvolume_NZ] - 3u));
    float3 local = float3(a - num_floor(a), b - num_floor(b), c - num_floor(c));
    return hairvolume_Spot{uint(a) + grid[hairvolume_NX] * (uint(b) + grid[hairvolume_NY] * uint(c)), local};
}

template <typename GRID_>
static uint hairvolume_offset(GRID_ grid, uint k) {
    return k % 2u + grid[hairvolume_NX] * (k / 2u % 2u + grid[hairvolume_NY] * (k / 4u));
}

static float hairvolume_side(uint n, float t) {
    if (n == 0u) {
        return 1.0f - t;
    }
    return t;
}

static float hairvolume_weight(uint k, float3 t) {
    return hairvolume_side(k % 2u, t.x) * hairvolume_side(k / 2u % 2u, t.y) * hairvolume_side(k / 4u, t.z);
}

template <typename GRID_>
static float3 hairvolume_gradient(GRID_ grid, uint p) {
    uint y = hairvolume_FIELD * grid[hairvolume_NX];
    uint z = y * grid[hairvolume_NY];
    float x = real_of(grid[p + hairvolume_FIELD]) - real_of(grid[p - hairvolume_FIELD]);
    float b = real_of(grid[p + y]) - real_of(grid[p - y]);
    float c = real_of(grid[p + z]) - real_of(grid[p - z]);
    return vec_mul(float3(x, b, c), 0.5f / real_of(grid[hairvolume_DX]));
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
static void liquid_write(W_ w, uint at, float3 v) {
    w[at] = word_of(v.x);
    w[at + 1u] = word_of(v.y);
    w[at + 2u] = word_of(v.z);
}

template <typename W_, typename GRID_>
static void hairvolume_gatherOne(W_ w, uint at, GRID_ grid, float dt) {
    if (w[at + hairvolume_VOLUME] != 0u) {
        float3 a = liquid_read(w, at - hairvolume_NODE);
        float3 b = liquid_read(w, at);
        hairvolume_Spot spot = hairvolume_locate(grid, vec_mix(a, b, 0.5f));
        float phi = 0.0f;
        float over = 0.0f;
        float usual = 0.0f;
        float3 mean = float3(0.0f, 0.0f, 0.0f);
        float3 pushOut = mean;
        float3 slope = mean;
        float dx = real_of(grid[hairvolume_DX]);
        for (uint k = 0u; k < 8u; k++) {
            uint p = hairvolume_field(grid, spot.base + hairvolume_offset(grid, k));
            float t = hairvolume_weight(k, spot.t);
            phi = phi + t * real_of(grid[p]);
            mean = vec_add(mean, vec_mul(vec_load(grid, p + 1u), t));
            usual = usual + t * real_of(grid[p + 4u]);
            over = over + t * real_of(grid[p + 5u]);
            slope = vec_add(slope, vec_mul(hairvolume_gradient(grid, p), t));
            pushOut = vec_sub(pushOut, vec_mul(hairvolume_gradient(grid, p + 5u), t));
        }
        if (dt == 0.0f) {
            w[at + hairvolume_USUAL] = word_of(num_clamp(phi, 0.002f, 0.65f));
        } else {
            float3 force = vec_mul(pushOut, num_min(1.0f, 0.5f * dx / (dt * dt * num_max(1e-10f, vec_length(pushOut)))));
            float cling = real_of(w[hairvolume_CLING]);
            if ((cling > 0.0f && phi > 0.0f) && phi < usual) {
                float3 tangent = liquid_unitOr(vec_sub(b, a), float3(0.0f, 1.0f, 0.0f));
                float3 lateral = vec_sub(slope, vec_mul(tangent, vec_dot(slope, tangent)));
                float u = phi / usual;
                float amount = num_min(cling * num_min(u / 0.05f, 1.0f) * (1.0f - u) * (1.0f - u), 0.25f * dx / (dt * dt));
                force = vec_add(force, vec_mul(lateral, amount / (vec_length(lateral) + 0.0025f / dx)));
            }
            float relative = vec_length(vec_sub(liquid_read(w, at + elastic_SPEED), mean));
            float share = num_min(phi / 0.01f, 1.0f);
            float friction = real_of(w[hairvolume_FRICTION]);
            float rub = (friction * over / dx + num_max(friction, 0.25f) * cling * share) / (relative + 0.01f);
            float rate = num_min(1000000.0f, rub + 0.25f * sqrt(over) / dx + real_of(w[hairvolume_DAMPING]) * share);
            float hold = real_of(w[hairvolume_ENTRAINMENT]) * share;
            float shelter = hold / (1.0f + hold);
            liquid_write(w, at + hairvolume_PUSH, vec_add(force, vec_mul(mean, rate)));
            w[at + hairvolume_RATE] = word_of(rate);
            liquid_write(w, at + hairvolume_WIND, vec_mul(vec_sub(mean, liquid_read(w, hairvolume_AMBIENT)), shelter));
        }
    }
}

template <typename W_>
static uint elastic_node(W_ w, uint i) {
    return w[liquid_particlesAt] + w[elastic_FIRST] + i * w[elastic_STRIDE];
}

template <typename W_, typename GRID_>
static void hairvolume_k_gatherHair(W_ w, GRID_ grid, float dt, uint index_) {
    uint at_ = index_;
    uint i = at_;
    hairvolume_gatherOne(w, elastic_node(w, i), grid, dt);
}

template <typename W_>
static uint hair_strand(W_ w, uint i) {
    return w[liquid_particlesAt] + i * hair_STRAND;
}

template <typename W_>
static float3 hair_curve(W_ w, uint a, uint b, uint c, uint field) {
    float3 last = vec_sub(liquid_read(w, c + field), liquid_read(w, b + field));
    if (a == b) {
        return last;
    }
    return vec_sub(last, vec_sub(liquid_read(w, b + field), liquid_read(w, a + field)));
}

template <typename W_>
static void hair_bend(W_ w, uint a, uint b, uint c, float dt, float damping) {
    float3 now = hair_curve(w, a, b, c, 0u);
    float3 error = vec_sub(now, hair_curve(w, a, b, c, hair_GOAL));
    float3 change = vec_sub(now, hair_curve(w, a, b, c, elastic_OLD));
    float wa = real_of(w[a + hair_INVERSE]);
    float wb = real_of(w[b + hair_INVERSE]);
    float wc = real_of(w[c + hair_INVERSE]);
    float alpha = real_of(w[c + hair_BEND]) / (dt * dt);
    float3 old = liquid_read(w, c + hair_MOMENT);
    float3 force = vec_add(error, vec_add(vec_mul(old, alpha), vec_mul(change, damping)));
    float3 dl = vec_mul(force, -1.0f / (alpha + (1.0f + damping) * (wa + 4.0f * wb + wc)));
    float ratio = real_of(w[hair_BEND_RATIO]);
    if (ratio > 0.0f && (ratio != 1.0f)) {
        float3 pole = liquid_read(w, c + hair_POLE);
        float3 direction = vec_sub(liquid_read(w, c), liquid_read(w, b));
        float3 axis = vec_sub(pole, vec_mul(direction, vec_dot(direction, pole) / num_max(1e-20f, vec_dot(direction, direction))));
        float len = vec_length(axis);
        if (len > 1e-12f) {
            axis = vec_mul(axis, 1.0f / len);
            float compliance = alpha / num_clamp(ratio, 0.001f, 1000.0f);
            float load = vec_dot(force, axis) + (compliance - alpha) * vec_dot(old, axis);
            float delta = -load / (compliance + (1.0f + damping) * (wa + 4.0f * wb + wc));
            dl = vec_add(dl, vec_mul(axis, delta - vec_dot(axis, dl)));
        }
    }
    liquid_write(w, c + hair_MOMENT, vec_add(old, dl));
    if (wa > 0.0f) {
        liquid_write(w, a, vec_add(liquid_read(w, a), vec_mul(dl, wa)));
    }
    if (wb > 0.0f) {
        liquid_write(w, b, vec_sub(liquid_read(w, b), vec_mul(dl, 2.0f * wb)));
    }
    liquid_write(w, c, vec_add(liquid_read(w, c), vec_mul(dl, wc)));
}

template <typename W_>
static void hair_stretch(W_ w, uint a, uint b, float dt, float damping) {
    float3 xa = liquid_read(w, a);
    float3 xb = liquid_read(w, b);
    float3 d = vec_sub(xb, xa);
    float l = vec_length(d);
    if (l > 1e-10f) {
        float3 n = vec_mul(d, 1.0f / l);
        float wa = real_of(w[a + hair_INVERSE]);
        float wb = real_of(w[b + hair_INVERSE]);
        float alpha = real_of(w[b + hair_EXTEND]) / (dt * dt);
        float3 change = vec_sub(d, vec_sub(liquid_read(w, b + elastic_OLD), liquid_read(w, a + elastic_OLD)));
        float old = real_of(w[b + hair_TENSION]);
        float dl = (real_of(w[b + hair_LENGTH]) - l - alpha * old - damping * vec_dot(change, n)) / (alpha + (1.0f + damping) * (wa + wb));
        w[b + hair_TENSION] = word_of(old + dl);
        liquid_write(w, a, vec_sub(xa, vec_mul(n, wa * dl)));
        liquid_write(w, b, vec_add(xb, vec_mul(n, wb * dl)));
    }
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

template <typename W_>
far_call static float3 elastic_contact(W_ w, uint at, float3 predicted, float dt) {
    float3 p = predicted;
    float radius = real_of(w[at + elastic_RADIUS]) + real_of(w[elastic_GAP]);
    for (uint i = 0u, i_end = w[liquid_solids]; i < i_end; i++) {
        uint solid = liquid_solidWord(i, w);
        float3 local = liquid_toLocal(w, solid, p);
        float depth = radius - liquid_distance(w, solid, local);
        if (depth > 0.0f) {
            float3 n = liquid_turned(w, solid, liquid_normal(w, solid, local, 1e-05f));
            float friction = real_of(w[solid + liquid_friction]);
            if (friction > 0.0f) {
                float3 surface = vec_mul(liquid_speedAt(w, solid, p), dt);
                float3 relative = vec_sub(vec_sub(p, liquid_read(w, at + elastic_OLD)), surface);
                float3 slip = vec_sub(relative, vec_mul(n, vec_dot(relative, n)));
                p = vec_sub(p, vec_mul(slip, num_min(1.0f, friction * depth / num_max(1e-12f, vec_length(slip)))));
            }
            p = vec_add(p, vec_mul(n, depth));
        }
    }
    return p;
}

template <typename W_>
static void hair_advance(W_ w, uint i, float dt, float fraction) {
    uint d = hair_strand(w, i);
    uint start = elastic_node(w, w[d + hair_HEAD]);
    uint count = w[d + hair_KNOTS];
    float3 gravity = vec_sub(liquid_read(w, hair_GRAVITY), liquid_read(w, d + hair_HOLD));
    float drag = dt * real_of(w[d + hair_DRAG]);
    float3 wind = vec_mul(liquid_read(w, hair_WIND), drag);
    float stay = dt * real_of(w[d + hair_STAY]);
    float damping = real_of(w[d + hair_DAMPING]) / dt;
    for (uint j = 0u, j_end = count; j < j_end; j++) {
        uint p = start + j * hair_NODE;
        float3 x = liquid_read(w, p);
        float3 goal = liquid_read(w, p + hair_GOAL);
        liquid_write(w, p + elastic_OLD, x);
        if (j == 0u) {
            liquid_write(w, p, vec_mix(x, goal, fraction));
        } else {
            float3 v = vec_add(liquid_read(w, p + elastic_SPEED), vec_add(vec_mul(gravity, dt), wind));
            v = vec_add(v, vec_mul(vec_sub(goal, x), stay));
            float resistance = 1.0f + drag + stay * dt;
            if (w[hairvolume_ACTIVE] != 0u) {
                v = vec_add(v, vec_mul(liquid_read(w, p + hairvolume_PUSH), dt));
                v = vec_add(v, vec_mul(liquid_read(w, p + hairvolume_WIND), drag));
                resistance = resistance + dt * real_of(w[p + hairvolume_RATE]);
            }
            liquid_write(w, p, vec_add(x, vec_mul(v, dt / resistance)));
            for (uint k = 0u; k < 4u; k++) {
                w[p + hair_TENSION + k] = 0u;
            }
        }
    }
    for (uint round = 0u, round_end = w[hair_ITERATIONS]; round < round_end; round++) {
        for (uint j = 1u, j_end = count; j < j_end; j++) {
            uint k = j;
            if (round % 2u == 1u) {
                k = count - j;
            }
            uint c = start + k * hair_NODE;
            uint b = c - hair_NODE;
            uint a = b;
            if (k > 1u) {
                a = b - hair_NODE;
            }
            hair_bend(w, a, b, c, dt, damping);
            hair_stretch(w, b, c, dt, damping);
        }
        if (w[liquid_solids] > 0u) {
            for (uint j = 1u, j_end = count; j < j_end; j++) {
                uint p = start + j * hair_NODE;
                float3 x = elastic_contact(w, p, liquid_read(w, p), dt);
                liquid_write(w, p, x);
            }
        }
    }
    for (uint j = 0u, j_end = count; j < j_end; j++) {
        uint p = start + j * hair_NODE;
        float3 delta = vec_sub(liquid_read(w, p), liquid_read(w, p + elastic_OLD));
        liquid_write(w, p + elastic_SPEED, vec_mul(delta, 1.0f / dt));
    }
}

template <typename W_>
static void hair_k_strands(W_ w, float dt, float fraction, uint index_) {
    uint at_ = index_;
    uint i = at_;
    hair_advance(w, i, dt, fraction);
}

template <typename E_>
static float solidpcg_weight(E_ e, uint at, uint q) {
    if (e[solidpcg_VIRTUAL] != 0u) {
        return real_of(e[at + solidpcg_QUAD + q * 4u + 3u]);
    }
    return 0.125f;
}

static float3 solidpcg_zero() {
    return float3(0.0f, 0.0f, 0.0f);
}

static float3 solidpcg_sign(uint k) {
    return float3(2.0f * float(k % 2u) - 1.0f, 2.0f * float(k / 2u % 2u) - 1.0f, 2.0f * float(k / 4u) - 1.0f);
}

static float3 solidpcg_derivative(float3 xi, uint k, float scale) {
    float3 s = solidpcg_sign(k);
    float x = 1.0f + xi.x * s.x;
    float y = 1.0f + xi.y * s.y;
    float z = 1.0f + xi.z * s.z;
    float3 g = float3(s.x * y * z, s.y * x * z, s.z * x * y);
    return vec_mul(g, scale);
}

template <typename E_>
static float3 solidpcg_gradient(E_ e, uint at, uint q, uint k) {
    if (e[solidpcg_VIRTUAL] != 0u) {
        return solidpcg_derivative(vec_load(e, at + solidpcg_QUAD + q * 4u), k, real_of(e[solidpcg_SCALE]));
    }
    return vec_load(e, solidpcg_GRADS + q * 24u + k * 3u);
}

template <typename E_, typename FIELD_, typename OUT_>
static void solidpcg_deformation(E_ e, uint at, uint q, FIELD_ field, uint start, uint stride, OUT_ out) {
    float3 x = solidpcg_zero();
    float3 y = solidpcg_zero();
    float3 z = solidpcg_zero();
    float3 origin = vec_load(field, start + e[at] * stride);
    for (uint k = 1u; k < 8u; k++) {
        float3 d = vec_sub(vec_load(field, start + e[at + k] * stride), origin);
        float3 g = solidpcg_gradient(e, at, q, k);
        x = vec_add(x, vec_mul(d, g.x));
        y = vec_add(y, vec_mul(d, g.y));
        z = vec_add(z, vec_mul(d, g.z));
    }
    vec_store(out, 0u, x);
    vec_store(out, 3u, y);
    vec_store(out, 6u, z);
}

static float3 solidpcg_differential(float3 a, float3 b, float3 da, float3 db) {
    return vec_add(vec_cross(da, b), vec_cross(a, db));
}

template <typename F_>
static float3 solidpcg_transpose(F_ f, float3 x) {
    return float3(vec_dot(vec_load(f, 0u), x), vec_dot(vec_load(f, 3u), x), vec_dot(vec_load(f, 6u), x));
}

static float3 solidpcg_combine(float3 x, float3 y, float3 z, float3 d) {
    return vec_add(vec_add(vec_mul(x, d.x), vec_mul(y, d.y)), vec_mul(z, d.z));
}

template <typename F_>
static float3 solidpcg_times(F_ f, float3 x) {
    return solidpcg_combine(vec_load(f, 0u), vec_load(f, 3u), vec_load(f, 6u), x);
}

template <typename E_, typename SYS_>
static void solidpcg_applyCell(E_ e, uint at, SYS_ sys) {
    float mu = real_of(e[solidpcg_MU]);
    float bulk = real_of(e[solidpcg_BULK]);
    float damp = real_of(e[solidpcg_VISCOUS]);
    float pressure = real_of(e[at + solidpcg_PRESS]);
    float vol = real_of(e[at + solidpcg_VOL]);
    uint start = solidpcg_P * 3u * e[solidpcg_COUNT];
    float dmean = 0.0f;
    for (uint k = 0u; k < 8u; k++) {
        dmean = dmean + vec_dot(vec_load(e, at + solidpcg_DJ + 3u * k), vec_load(sys, start + 3u * e[at + k]));
    }
    for (uint k = 0u; k < 8u; k++) {
        float3 d = vec_mul(vec_load(e, at + solidpcg_DJ + 3u * k), vol * bulk * dmean);
        vec_store(e, at + solidpcg_PRODUCT + 3u * k, d);
    }
    uint f[9u] = {};
    uint df[9u] = {};
    uint dp[9u] = {};
    for (uint q = 0u; q < 8u; q++) {
        float fraction = solidpcg_weight(e, at, q);
        if (fraction == 0.0f) {
            continue;
        }
        uint state = at + solidpcg_STATE + q * 18u;
        for (uint k = 0u; k < 9u; k++) {
            f[k] = e[state + k];
        }
        solidpcg_deformation(e, at, q, sys, start, 3u, df);
        for (uint k = 0u; k < 3u; k++) {
            uint j = (k + 1u) % 3u * 3u;
            uint l = (k + 2u) % 3u * 3u;
            float3 co = solidpcg_differential(vec_load(f, j), vec_load(f, l), vec_load(df, j), vec_load(df, l));
            float3 v = vec_load(df, k * 3u);
            float3 slope = vec_add(vec_mul(v, mu), vec_mul(co, pressure));
            if (damp > 0.0f) {
                float3 dc = vec_add(solidpcg_transpose(f, v), solidpcg_transpose(df, vec_load(f, k * 3u)));
                slope = vec_add(slope, vec_mul(solidpcg_times(df, vec_load(e, state + 9u + k * 3u)), damp));
                slope = vec_add(slope, vec_mul(solidpcg_times(f, dc), damp));
            }
            vec_store(dp, k * 3u, slope);
        }
        for (uint k = 0u; k < 8u; k++) {
            float3 g = solidpcg_gradient(e, at, q, k);
            uint j = at + solidpcg_PRODUCT + k * 3u;
            vec_store(e, j, vec_add(vec_load(e, j), vec_mul(solidpcg_times(dp, g), vol * fraction)));
        }
    }
}

template <typename E_, typename SYS_>
static void solidpcg_k_hexApply(E_ e, SYS_ sys, uint index_) {
    uint at_ = index_;
    uint i = at_;
    solidpcg_applyCell(e, solidpcg_HEAD + i * solidpcg_CELL, sys);
}

template <typename NODES_, typename E_, typename SYS_, typename SUMS__>
static void solidpcg_k_hexGather(NODES_ nodes, E_ e, SYS_ sys, SUMS__ sums_, uint index_, uint total_) {
    uint at_ = index_;
    float dot = 0.0f;
    uint i = at_;
    uint n = solidpcg_NODE * i;
    float3 d = vec_load(sys, solidpcg_P * 3u * e[solidpcg_COUNT] + 3u * i);
    float3 y = solidpcg_zero();
    if (nodes[n + solidpcg_BODY] != 0u) {
        uint c = n + solidpcg_CONTACT;
        float3 a = vec_load(nodes, c);
        float3 b = float3(a.y, real_of(nodes[c + 3u]), real_of(nodes[c + 4u]));
        float3 z = float3(a.z, b.z, real_of(nodes[c + 5u]));
        y = vec_add(vec_mul(d, real_of(nodes[n + solidpcg_BODY])), solidpcg_combine(a, b, z, d));
        for (uint k = 0u; k < 8u; k++) {
            uint at = nodes[n + solidpcg_LINKS + k];
            while (at != 0u) {
                y = vec_add(y, vec_load(e, at));
                at = e[at - solidpcg_PRODUCT - 3u * k + solidpcg_NEXT + k];
            }
        }
    }
    vec_store(sys, solidpcg_Q * 3u * e[solidpcg_COUNT] + 3u * i, y);
    dot = dot + vec_dot(d, y);
    sums_[0u * total_ + index_] = word_of(dot);
}

template <typename NODES_, typename E_, typename SYS_, typename SUMS__>
static void solidpcg_k_hexPrecondition(NODES_ nodes, E_ e, SYS_ sys, SUMS__ sums_, uint index_, uint total_) {
    uint at_ = index_;
    float dot = 0.0f;
    uint i = at_;
    float3 r = vec_load(sys, solidpcg_R * 3u * e[solidpcg_COUNT] + 3u * i);
    float3 z = vec_mul(r, real_of(nodes[i * solidpcg_NODE + solidpcg_INV]));
    vec_store(sys, solidpcg_Z * 3u * e[solidpcg_COUNT] + 3u * i, z);
    dot = dot + vec_dot(r, z);
    sums_[0u * total_ + index_] = word_of(dot);
}

template <typename W_>
static void solid_k_predict(W_ w, float dt, uint first, uint index_) {
    uint at_ = index_;
    uint i = at_;
    uint p = elastic_node(w, i);
    if (first != 0u) {
        w[p + solid_PEAK] = 0u;
    }
    if (w[p + solid_PIN] == 0u) {
        float3 x = liquid_read(w, p);
        float3 v = vec_add(liquid_read(w, p + elastic_SPEED), vec_mul(liquid_read(w, solid_GRAVITY), dt));
        float3 target = vec_add(x, vec_mul(v, dt / (1.0f + dt * real_of(w[solid_DRAG]))));
        liquid_write(w, p + elastic_OLD, x);
        liquid_write(w, p + solid_TARGET, target);
        liquid_write(w, p, target);
    } else {
        liquid_write(w, p + elastic_OLD, liquid_read(w, p));
    }
}

template <typename W_>
static uint solid_cell(W_ w, uint i) {
    return elastic_node(w, w[elastic_COUNT]) + i * solid_CELL;
}

template <typename W_>
static uint solid_baseOf(W_ w, uint i) {
    if (w[solid_SPLIT] != 0u) {
        return i;
    }
    uint nx = w[solid_NX];
    uint ny = w[solid_NY];
    return i % nx + (nx + 1u) * (i / nx % ny + (ny + 1u) * (i / (nx * ny)));
}

template <typename W_>
static uint solid_binding(W_ w, uint i) {
    return solid_cell(w, w[solid_CELLS]) + i * solid_BIND;
}

template <typename W_>
static uint solid_corner(W_ w, uint base, uint k) {
    if (w[solid_SPLIT] != 0u) {
        return w[solid_binding(w, w[solid_VERTICES]) + 9u * base + k];
    }
    return base + k % 2u + (w[solid_NX] + 1u) * (k / 2u % 2u + (w[solid_NY] + 1u) * (k / 4u));
}

static float3 solid_sign(uint k) {
    return float3(2.0f * float(k % 2u) - 1.0f, 2.0f * float(k / 2u % 2u) - 1.0f, 2.0f * float(k / 4u) - 1.0f);
}

template <typename W_, typename OUT_>
far_call static void solid_gradient(W_ w, uint base, uint field, OUT_ out) {
    float3 x = float3(0.0f, 0.0f, 0.0f);
    float3 y = x;
    float3 z = x;
    float3 center = x;
    float3 origin = liquid_read(w, elastic_node(w, solid_corner(w, base, 0u)) + field);
    for (uint k = 0u; k < 8u; k++) {
        float3 p = vec_sub(liquid_read(w, elastic_node(w, solid_corner(w, base, k)) + field), origin);
        float3 s = solid_sign(k);
        x = vec_add(x, vec_mul(p, s.x));
        y = vec_add(y, vec_mul(p, s.y));
        z = vec_add(z, vec_mul(p, s.z));
        center = vec_add(center, p);
    }
    float scale = 0.25f / real_of(w[solid_SIZE]);
    vec_store(out, 0u, vec_mul(x, scale));
    vec_store(out, 3u, vec_mul(y, scale));
    vec_store(out, 6u, vec_mul(z, scale));
    vec_store(out, 9u, vec_add(origin, vec_mul(center, 0.125f)));
}

static float3 solid_strain(float3 x, float3 y, float3 z, float3 column) {
    return float3(vec_dot(x, column), vec_dot(y, column), vec_dot(z, column));
}

static float3 solid_combine(float3 x, float3 y, float3 z, float3 s) {
    return vec_add(vec_add(vec_mul(x, s.x), vec_mul(y, s.y)), vec_mul(z, s.z));
}

template <typename W_>
static float3 elastic_place(W_ w, uint i) {
    return liquid_read(w, elastic_node(w, i));
}

template <typename W_>
static float3 solid_place(W_ w, uint i) {
    return elastic_place(w, i);
}

template <typename W_>
static void solid_forces(W_ w, uint i, float dt) {
    uint at = solid_cell(w, i);
    float volume = real_of(w[at]);
    if (volume > 0.0f) {
        uint base = solid_baseOf(w, i);
        float h = real_of(w[solid_SIZE]);
        uint scratch[12u] = {};
        solid_gradient(w, base, elastic_PLACE, scratch);
        float3 fx = vec_load(scratch, 0u);
        float3 fy = vec_load(scratch, 3u);
        float3 fz = vec_load(scratch, 6u);
        float3 center = vec_load(scratch, 9u);
        float3 cx = vec_cross(fy, fz);
        float3 cy = vec_cross(fz, fx);
        float3 cz = vec_cross(fx, fy);
        float mu = real_of(w[solid_MU]);
        float bulk = real_of(w[solid_BULK]);
        float pressure = bulk * (vec_dot(fx, cx) - 1.0f) - mu;
        float3 px = vec_add(vec_mul(fx, mu), vec_mul(cx, pressure));
        float3 py = vec_add(vec_mul(fy, mu), vec_mul(cy, pressure));
        float3 pz = vec_add(vec_mul(fz, mu), vec_mul(cz, pressure));
        float damping = mu * real_of(w[solid_DAMPING]) / dt;
        if (damping > 0.0f) {
            solid_gradient(w, base, elastic_OLD, scratch);
            float3 ox = vec_load(scratch, 0u);
            float3 oy = vec_load(scratch, 3u);
            float3 oz = vec_load(scratch, 6u);
            float3 dx = vec_sub(solid_strain(fx, fy, fz, fx), solid_strain(ox, oy, oz, ox));
            float3 dy = vec_sub(solid_strain(fx, fy, fz, fy), solid_strain(ox, oy, oz, oy));
            float3 dz = vec_sub(solid_strain(fx, fy, fz, fz), solid_strain(ox, oy, oz, oz));
            px = vec_add(px, vec_mul(solid_combine(fx, fy, fz, dx), damping));
            py = vec_add(py, vec_mul(solid_combine(fx, fy, fz, dy), damping));
            pz = vec_add(pz, vec_mul(solid_combine(fx, fy, fz, dz), damping));
        }
        float hour = mu / (h * h);
        for (uint k = 0u; k < 8u; k++) {
            float3 s = solid_sign(k);
            float3 current = solid_place(w, solid_corner(w, base, k));
            float3 predicted = vec_add(center, vec_mul(solid_combine(fx, fy, fz, s), 0.5f * h));
            float3 correction = vec_mul(vec_sub(predicted, current), hour);
            float3 grad = vec_mul(s, 0.25f / h);
            float3 normal = solid_combine(cx, cy, cz, grad);
            float diagonal = hour + (mu + 2.0f * damping) * vec_dot(grad, grad) + bulk * vec_dot(normal, normal);
            float3 force = vec_mul(vec_sub(correction, solid_combine(px, py, pz, grad)), volume);
            liquid_write(w, at + 1u + 4u * k, force);
            w[at + 4u + 4u * k] = word_of(diagonal * volume);
        }
    }
}

template <typename W_>
static void solid_k_forces(W_ w, float dt, uint index_) {
    uint at_ = index_;
    uint i = at_;
    solid_forces(w, i, dt);
}

template <typename W_>
static void solid_solveNode(W_ w, uint i, float dt) {
    uint at = elastic_node(w, i);
    if (w[at + solid_PIN] == 0u) {
        uint nx = w[solid_NX];
        uint ny = w[solid_NY];
        uint nz = w[solid_NZ];
        uint x = i % (nx + 1u);
        uint y = i / (nx + 1u) % (ny + 1u);
        uint z = i / ((nx + 1u) * (ny + 1u));
        float inertia = real_of(w[at + elastic_MASS]) * (1.0f + dt * real_of(w[solid_DRAG])) / (dt * dt);
        float3 p = liquid_read(w, at);
        float3 residual = vec_mul(vec_sub(liquid_read(w, at + solid_TARGET), p), inertia);
        float stiffness = 0.0f;
        for (uint k = 0u; k < 8u; k++) {
            uint a = x - k % 2u;
            uint b = y - k / 2u % 2u;
            uint c = z - k / 4u;
            if ((a < nx && b < ny) && c < nz) {
                uint from = solid_cell(w, a + nx * (b + ny * c)) + 1u + 4u * k;
                residual = vec_add(residual, liquid_read(w, from));
                stiffness = stiffness + real_of(w[from + 3u]);
            }
        }
        float3 delta = vec_mul(residual, 1.0f / (inertia + 3.0f * stiffness));
        float3 next = elastic_contact(w, at, vec_add(p, delta), dt);
        w[at + solid_CORRECTION] = word_of(vec_length(vec_sub(next, p)) / dt);
        liquid_write(w, at, next);
    }
}

template <typename W_>
static void solid_k_correct(W_ w, float dt, uint index_) {
    uint at_ = index_;
    uint i = at_;
    solid_solveNode(w, i, dt);
}

template <typename W_>
static void solid_k_velocities(W_ w, float dt, uint index_) {
    uint at_ = index_;
    uint i = at_;
    uint p = elastic_node(w, i);
    if (w[p + solid_PIN] == 0u) {
        float3 velocity = vec_mul(vec_sub(liquid_read(w, p), liquid_read(w, p + elastic_OLD)), 1.0f / dt);
        liquid_write(w, p + elastic_SPEED, velocity);
        w[p + solid_PEAK] = word_of(num_max(real_of(w[p + solid_PEAK]), real_of(w[p + solid_CORRECTION])));
    }
}

template <typename W_, typename OUTPUT_>
static void elastic_k_pack(W_ w, OUTPUT_ output, uint index_) {
    uint at_ = index_;
    uint i = at_;
    uint at = elastic_node(w, i);
    for (uint k = 0u; k < 6u; k++) {
        output[i * 7u + k] = w[at + k];
    }
    output[i * 7u + 6u] = w[at + w[elastic_METRIC]];
}

// kernel density: grid=buffer dt=real
kernel void density(device uint *buffer0 [[buffer(0)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    hairvolume_k_density(buffer0, real_of(words_[0]), index_);
}

// kernel gatherHair: w=buffer grid=buffer dt=real
kernel void gatherHair(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    hairvolume_k_gatherHair(buffer0, buffer1, real_of(words_[0]), index_);
}

// kernel strands: w=buffer dt=real fraction=real
kernel void strands(device uint *buffer0 [[buffer(0)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    hair_k_strands(buffer0, real_of(words_[0]), real_of(words_[1]), index_);
}

// kernel hexApply: e=buffer sys=buffer
kernel void hexApply(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    solidpcg_k_hexApply(buffer0, buffer1, index_);
}

// kernel hexGather: nodes=buffer e=buffer sys=buffer sums_=buffer
kernel void hexGather(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], device uint *buffer3 [[buffer(3)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    solidpcg_k_hexGather(buffer0, buffer1, buffer2, buffer3, index_, total_);
}

// kernel hexPrecondition: nodes=buffer e=buffer sys=buffer sums_=buffer
kernel void hexPrecondition(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], device uint *buffer3 [[buffer(3)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    solidpcg_k_hexPrecondition(buffer0, buffer1, buffer2, buffer3, index_, total_);
}

// kernel predict: w=buffer dt=real first=whole
kernel void predict(device uint *buffer0 [[buffer(0)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    solid_k_predict(buffer0, real_of(words_[0]), words_[1], index_);
}

// kernel forces: w=buffer dt=real
kernel void forces(device uint *buffer0 [[buffer(0)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    solid_k_forces(buffer0, real_of(words_[0]), index_);
}

// kernel correct: w=buffer dt=real
kernel void correct(device uint *buffer0 [[buffer(0)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    solid_k_correct(buffer0, real_of(words_[0]), index_);
}

// kernel velocities: w=buffer dt=real
kernel void velocities(device uint *buffer0 [[buffer(0)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    solid_k_velocities(buffer0, real_of(words_[0]), index_);
}

// kernel pack: w=buffer output=buffer
kernel void pack(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    elastic_k_pack(buffer0, buffer1, index_);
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
