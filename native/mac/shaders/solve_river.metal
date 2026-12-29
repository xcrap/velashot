// Made by solve.py from solve_core.metal, solve_river_core.metal and the
// packages below. Do not edit: change those and run it again.
// from c510c7f472ee1cb23368f3ac3af208c126a39727: fluid num river riverair riverflood riverlight riveroptics riverrapids riverrock riverstone riverview solve vec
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

constant uint river_airAt = 38u;
constant uint river_bedAt = 30u;
constant uint river_bounceAt = 33u;
constant uint river_cells = 34u;
constant uint river_channelWords = 14u;
constant uint river_coverAt = 31u;
constant uint river_delay = 13u;
constant uint river_downhill = 9u;
constant uint river_drag = 12u;
constant uint river_gate = 8u;
constant uint river_gravity = 11u;
constant uint river_headWords = 64u;
constant uint river_level = 9u;
constant uint river_lightAt = 32u;
constant uint river_lines = 28u;
constant uint river_mapInlay = 6u;
constant uint river_mapReach = 3u;
constant uint river_mapSize = 2u;
constant uint river_mapWarp = 5u;
constant uint river_mapX = 0u;
constant uint river_mapY = 1u;
constant uint river_origin = 11u;
constant uint river_patchColumns = 39u;
constant uint river_patchRate = 25u;
constant uint river_patchRows = 40u;
constant uint river_patchSamples = 41u;
constant uint river_patchStep = 24u;
constant uint river_patchSubsteps = 42u;
constant uint river_patchWave = 26u;
constant uint river_patchX = 22u;
constant uint river_patchY = 23u;
constant uint river_plainFrom = 17u;
constant uint river_plainGrade = 19u;
constant uint river_plainTo = 18u;
constant uint river_rate = 13u;
constant uint river_route = 2u;
constant uint river_samples = 35u;
constant uint river_shoaling = 7u;
constant uint river_slope = 6u;
constant uint river_span = 3u;
constant uint river_speed = 10u;
constant uint river_substeps = 36u;
constant uint river_surgeAt = 14u;
constant uint river_surgeHead = 16u;
constant uint river_surgeHold = 20u;
constant uint river_surgeWidth = 15u;
constant uint river_swaling = 8u;
constant uint river_tapeAt = 37u;
constant uint river_tiles = 32u;
constant uint river_tilesAt = 7u;
constant uint river_toBed = 0u;
constant uint river_toCrack = 1u;
constant uint river_uplift = 5u;
constant uint river_valley = 4u;
constant uint river_wavesAt = 43u;
constant uint river_wetSize = 21u;
constant float riverair_windX = -24.0f;
constant float riverair_windY = -34.0f;
constant uint riverflood_cellWords = 4u;
constant uint riverflood_fixedWords = 4u;
constant uint riverlight_aperture = 6u;
constant uint riverlight_azimuth = 3u;
constant uint riverlight_breakWords = 8u;
constant uint riverlight_breaks = 29u;
constant uint riverlight_breaksAt = 30u;
constant uint riverlight_changes = 16u;
constant uint riverlight_elevation = 4u;
constant uint riverlight_eta = 24u;
constant uint riverlight_focal = 5u;
constant uint riverlight_focus = 7u;
constant uint riverlight_lensWidth = 2u;
constant uint riverlight_lensX = 0u;
constant uint riverlight_lensY = 1u;
constant uint riverlight_mist = 15u;
constant uint riverlight_panX = 10u;
constant uint riverlight_panY = 11u;
constant uint riverlight_pixelsX = 22u;
constant uint riverlight_pixelsY = 23u;
constant uint riverlight_pulseAt = 8u;
constant uint riverlight_pupils = 25u;
constant uint riverlight_roll = 12u;
constant uint riverlight_skylight = 14u;
constant float riverlight_sunX = 0.574f;
constant float riverlight_sunY = -0.771f;
constant float riverlight_sunZ = 0.276f;
constant uint riverlight_sunlight = 13u;
constant uint riverlight_ticks = 26u;
constant uint riverlight_time = 21u;
constant uint riverlight_travel = 9u;
constant uint riverlight_ventWords = 5u;
constant uint riverlight_vents = 27u;
constant uint riverlight_ventsAt = 28u;
constant uint riverrapids_cellWords = 4u;
constant uint riverstone_aspect = 7u;
constant uint riverstone_bevel = 9u;
constant float riverstone_chipPitch = 8.92f;
constant uint riverstone_face = 14u;
constant uint riverstone_high = 13u;
constant uint riverstone_hitN = 18u;
constant uint riverstone_hitSize = 22u;
constant uint riverstone_hitTint = 21u;
constant uint riverstone_hitZ = 17u;
constant uint riverstone_lean = 4u;
constant uint riverstone_long = 2u;
constant uint riverstone_low = 12u;
constant uint riverstone_middle = 0u;
constant float riverstone_noStone = -192.0f;
constant uint riverstone_thick = 8u;
constant uint riverstone_tint = 10u;
constant uint riverstone_wide = 6u;

// Rivers: what works in another way on the GPU than in the packages river, riverflood and
// riverrapids. All kernels come from there.

// Cells of the noise are whole numbers with 32 bits that may be negative.
static uint river_whole(float x) { return uint(int(floor(x))); }
static float riverstone_signedCell(uint i) { return float(int(i)); }
static uint river_scramble(uint a) {
    a = (a ^ (a >> 16)) * 0x7feb352du;
    a = (a ^ (a >> 15)) * 0x846ca68bu;
    return a ^ (a >> 16);
}
static float river_noise(float x, float y) {
    float i = floor(x), j = floor(y), fx = x - i, fy = y - j;
    uint n = uint(int(i)) + uint(int(j)) * 0x9e3779b9u;
    uint4 h = uint4(river_scramble(n), river_scramble(n + 1), river_scramble(n + 0x9e3779b9u), river_scramble(n + 0x9e3779bau));
    float4 v = float4(h >> 8) * 0x1p-23f - 1.f;
    float sx = fx * fx * (3.f - 2.f * fx), sy = fy * fy * (3.f - 2.f * fy);
    float p = v.x + (v.y - v.x) * sx, q = v.z + (v.w - v.z) * sx;
    return p + (q - p) * sy;
}

// Halves, rounded to the nearest one and to an even one between two, without infinities.
static uint river_toHalf(float x) {
    uint sign = x < 0.f ? 0x8000u : 0u;
    float m = abs(x);
    if (!(m < 65504.f)) return m >= 65504.f ? sign + 0x7bffu : 0u;
    if (m < 0x1p-14f) return sign + uint(rint(m * 0x1p24f));
    uint b = word_of(m) - (112u << 23);
    return sign + ((b + 0xfffu + ((b >> 13) & 1u)) >> 13);
}
static float river_ofHalf(uint h) {
    uint m = h & 0x7fffu;
    float x = m < 0x400u ? float(m) * 0x1p-24f : real_of((m << 13) + (112u << 23));
    return h & 0x8000u ? 0.f - x : x;
}

// The recording has words with 64 bits. They are the last ones of a chart, and here each
// takes two words. The last word of the head holds where they start.
template <typename A> static uint river_packedAt(A a, uint at) {
    uint from = a[river_headWords - 1];
    return from + 2 * (at - from);
}
template <typename A> static uint2 river_packed(A a, uint at) {
    uint k = river_packedAt(a, at);
    return uint2(a[k], a[k + 1]);
}
static void riverflood_keep(device uint *a, uint cell, uint k, float h, float x, float y, float z) {
    uint at = river_packedAt(a, a[river_tapeAt] + k * a[river_cells] * a[river_lines] + cell);
    a[at] = river_toHalf(h) + (river_toHalf(h * (z + h)) << 16);
    a[at + 1] = river_toHalf(x) + (river_toHalf(y) << 16);
}
// A step reads the air of the last sample while its neighbors write the next one, so nobody
// may touch more than the 16 bits of a sample.
static device ushort *river_airAtSample(device uint *a, uint cell, uint k) {
    return (device ushort *)(a + river_packedAt(a, a[river_airAt] + k / 4 * a[river_cells] * a[river_lines] + cell)) + k % 4;
}
static void riverflood_keepAir(device uint *a, uint cell, uint k, float air) { *river_airAtSample(a, cell, k) = ushort(river_toHalf(air)); }
static float riverflood_airOf(device uint *a, uint cell, uint k) { return river_ofHalf(*river_airAtSample(a, cell, k)); }
static void riverrapids_keep(device uint *a, uint cell, uint k, float h, float air) {
    uint at = river_packedAt(a, a[river_wavesAt] + k / 2 * a[river_patchColumns] * a[river_patchRows] + cell);
    a[at + k % 2] = river_toHalf(h) + (river_toHalf(air) << 16);
}

struct river_Two {
    float x;
    float y;
};

struct river_Four {
    float x;
    float y;
    float z;
    float w;
};

struct riverrock_Ground {
    float z;
    float pond;
};

struct riverflood_Flux {
    float mass;
    float ahead;
    float side;
};

struct riverflood_Water {
    float depth;
    float x;
    float y;
};

struct riverflood_Speed {
    float x;
    float y;
};

struct riverrapids_Breaker {
    float energy;
    float air;
    float impact;
    float backX;
    float backY;
};

struct riverrapids_Swell {
    float x;
    float y;
    float z;
};

struct riverair_Wet {
    float z;
    float ink;
    float x;
    float y;
    float wave;
    float foam;
    float use;
};

struct riveroptics_Boundary {
    float reflects;
    float cosine;
};

struct riveroptics_Damp {
    float stain;
    float spill;
};

struct riveroptics_Footprint {
    float sweepX;
    float sweepY;
    float cameraX;
    float cameraY;
    float seconds;
    float pixel;
    float rakeX;
    float rakeY;
};

struct riveroptics_Site {
    uint i;
    uint j;
    float x;
    float y;
    float weight;
};

struct riveroptics_Facet {
    float x;
    float y;
    float lost;
};

template <typename A_>
static river_Two river_chartPoint(A_ a, float u, float v) {
    float size = real_of(a[river_mapSize]);
    return river_Two{real_of(a[river_mapX]) + u * size, real_of(a[river_mapY]) + v * size};
}

static river_Two river_rot(float x, float y) {
    return river_Two{0.8f * x + 0.6f * y, 0.8f * y - 0.6f * x};
}

static river_Two river_pairNoise(float x, float y) {
    river_Two r = river_rot(x, y);
    return river_Two{river_noise(x, y), river_noise(r.x + 71.2f, r.y + 71.2f)};
}

static river_Two riverrock_weather(float x, float y) {
    river_Two q = river_rot(x, y);
    river_Two a = river_pairNoise(q.x * 0.032f, q.y * 0.032f);
    river_Two b = river_pairNoise(x * 0.083f, y * 0.083f);
    river_Two c = river_pairNoise(q.x * 0.204f, q.y * 0.204f);
    river_Two d = river_pairNoise(x * 0.547f, y * 0.547f);
    river_Two e = river_pairNoise(q.x * 1.36f, q.y * 1.36f);
    return river_Two{6.7f * a.x + 2.86f * b.x + 1.42f * c.x + 0.54f * d.x + 0.24f * e.x, 6.7f * a.y + 2.86f * b.y + 1.42f * c.y + 0.54f * d.y + 0.24f * e.y};
}

static river_Two riverrock_deposition(float x, float y) {
    river_Two r = river_rot(x, y);
    river_Two n = river_pairNoise(x * 0.007f, y * 0.007f);
    float qx = r.x + 21.0f * n.x;
    float qy = r.y + 21.0f * n.y;
    river_Two a = river_pairNoise(qx * 0.0091f, qy * 0.0091f);
    river_Two b = river_pairNoise(x * 0.0168f, y * 0.0168f);
    river_Two s = river_rot(qx, qy);
    river_Two c = river_pairNoise(s.x * 0.036f, s.y * 0.036f);
    return river_Two{x + 30.0f * a.x + 10.7f * b.x + 4.7f * c.x, y + 30.0f * a.y + 10.7f * b.y + 4.7f * c.y};
}

template <typename A_>
static river_Two river_chartUv(A_ a, float x, float y) {
    float size = real_of(a[river_mapSize]);
    return river_Two{(x - real_of(a[river_mapX])) / size, (y - real_of(a[river_mapY])) / size};
}

template <typename A_>
static uint river_tileOf(A_ a, float x, float y) {
    river_Two p = river_chartUv(a, x, y);
    uint i = uint(p.x * float(river_tiles));
    uint j = uint(p.y * float(river_tiles));
    if (i >= river_tiles) {
        i = river_tiles - 1u;
    }
    if (j >= river_tiles) {
        j = river_tiles - 1u;
    }
    return a[river_tilesAt] + 4u * (j * river_tiles + i);
}

static float river_sat(float x) {
    if (!(x > 0.0f)) {
        return 0.0f;
    }
    if (x > 1.0f) {
        return 1.0f;
    }
    return x;
}

static float river_smooth(float low, float high, float x) {
    float t = (x - low) / (high - low);
    if (!(t > 0.0f)) {
        return 0.0f;
    }
    if (t > 1.0f) {
        return 1.0f;
    }
    return t * t * (3.0f - 2.0f * t);
}

static float river_exp2(float x) {
    return num_exp(x * 0.6931471805599453f);
}

static float river_mix(float a, float b, float t) {
    return a + (b - a) * t;
}

template <typename A_, typename C_>
far_call static void river_channels(A_ a, float x, float y, float wx, float wy, float bx, float by, C_ c) {
    uint t = river_tileOf(a, x, y);
    float warp = real_of(a[river_mapWarp]);
    float farBed = real_of(a[river_mapReach]);
    float farInlay = real_of(a[river_mapInlay]);
    float qx = x + num_clamp(wx - x, 0.0f - warp, warp);
    float qy = y + num_clamp(wy - y, 0.0f - warp, warp);
    float nearBed = farBed;
    float nearInlay = farInlay;
    float nearValley = farBed;
    float lift = 0.0f;
    float shoals = 0.0f;
    float swales = 0.0f;
    float downX = 0.0f;
    float downY = 0.0f;
    float sumS = 0.0f;
    float sumR = 0.0f;
    float sum1 = 0.0f;
    float bankV = 0.0f;
    float bank1 = 0.0f;
    float gradeV = 0.0f;
    float grade1 = 0.0f;
    for (uint j = 9u; j < river_channelWords; j++) {
        c[j] = 0u;
    }
    for (uint i = a[t], i_end = a[t + 1u]; i < i_end; i++) {
        uint e = a[i];
        float sx = real_of(a[e]);
        float sy = real_of(a[e + 1u]);
        float r0 = real_of(a[e + 2u]);
        float r1 = real_of(a[e + 6u]);
        float vx = real_of(a[e + 4u]) - sx;
        float vy = real_of(a[e + 5u]) - sy;
        float role = real_of(a[e + 8u]);
        float dx = qx - sx;
        float dy = qy - sy;
        float k = num_max(1e-10f, vx * vx + vy * vy);
        float f = river_sat((dx * vx + dy * vy) / k);
        float r = r0 + (r1 - r0) * f;
        float ox = dx - vx * f;
        float oy = dy - vy * f;
        float away = sqrt(ox * ox + oy * oy);
        if (role >= 2.0f) {
            float amount = real_of(a[e + 9u]) * (1.0f - river_smooth(0.056f, 1.0f, away / r));
            if (role == 2.0f) {
                shoals = num_max(shoals, amount);
            } else {
                swales = num_max(swales, amount);
            }
        } else if (role < 0.0f) {
            float hx = bx - sx;
            float hy = by - sy;
            float grow = r1 - r0;
            float h = (hx * vx + hy * vy) / k;
            if (num_abs(grow) >= sqrt(k)) {
                h = 0.0f;
                if (grow > 0.0f) {
                    h = 1.0f;
                }
            } else {
                float ex = hx - h * vx;
                float ey = hy - h * vy;
                h = river_sat(h + grow * sqrt(ex * ex + ey * ey) / sqrt(k * (k - grow * grow)));
            }
            float width = r0 + (r1 - r0) * h;
            float shoulder = width * 0.314f;
            float ex = hx - h * vx;
            float ey = hy - h * vy;
            float depth = sqrt(width * width + shoulder * shoulder) - sqrt(ex * ex + ey * ey + shoulder * shoulder);
            float up = 0.0f - role * depth;
            if (up > 0.0f) {
                lift = num_max(lift, up);
                float w = sqrt(k) * river_exp2(num_min(26.0f, 0.143f * up)) * river_smooth(0.0f, 9.0f, up);
                gradeV = gradeV - role * w;
                grade1 = grade1 + w;
            }
        } else {
            float s = away - r;
            float flatX = x - sx;
            float flatY = y - sy;
            float u = (flatX * vx + flatY * vy) / k;
            if (role > 0.0f) {
                nearBed = num_min(nearBed, s);
                float m = river_sat(u);
                float ex = flatX - vx * m;
                float ey = flatY - vy * m;
                float bank = sqrt(ex * ex + ey * ey) - (r0 + (r1 - r0) * m);
                nearValley = num_min(nearValley, bank);
                float weight = sqrt(k) * river_exp2(-0.109f * num_max(0.0f, bank));
                bankV = bankV + bank * weight;
                bank1 = bank1 + weight;
            } else if (s < nearInlay) {
                nearInlay = s;
                c[river_origin] = a[e + 9u];
                c[river_origin + 1u] = a[e + 10u];
                c[river_delay] = word_of(num_max(0.0f, river_mix(real_of(a[e + 3u]), real_of(a[e + 7u]), f) - real_of(a[e + 11u])));
            }
            float wide = farInlay;
            if (role > 0.0f) {
                wide = farBed;
            }
            float support = r + num_min(r * 0.74f + 5.0f, wide);
            float w = river_sat(1.0f - away * away / (support * support));
            w = w * w * w * sqrt(k) / support;
            if (role > 0.0f) {
                downX = downX + w * vx / sqrt(k);
                downY = downY + w * vy / sqrt(k);
            }
            sumS = sumS + river_mix(real_of(a[e + 3u]), real_of(a[e + 7u]), u) * w;
            sumR = sumR + r * w;
            sum1 = sum1 + w;
        }
    }
    c[river_slope] = word_of(1.0f);
    if (grade1 > 0.0f) {
        c[river_slope] = word_of(gradeV / grade1);
    }
    if (bank1 > 1e-08f) {
        float weight = river_smooth(4.0f, 28.0f, nearValley) * (1.0f - river_smooth(0.72f * farBed, farBed, nearValley));
        nearValley = river_mix(nearValley, bankV / bank1 - 6.7f, weight * 0.93f);
    }
    c[river_route] = 0u;
    c[river_span] = word_of(1.0f);
    if (sum1 > 0.0f) {
        c[river_route] = word_of(sumS / sum1);
        c[river_span] = word_of(sumR / sum1);
    }
    float n = 1.0f / sqrt(0.0001f + downX * downX + downY * downY);
    c[river_downhill] = word_of(downX * n);
    c[river_downhill + 1u] = word_of(downY * n);
    c[river_toBed] = word_of(nearBed);
    c[river_toCrack] = word_of(nearInlay);
    c[river_valley] = word_of(nearValley);
    c[river_uplift] = word_of(lift);
    c[river_shoaling] = word_of(shoals);
    c[river_swaling] = word_of(swales);
}

static float river_signed(uint h) {
    return float(h >> 8u) * 1.1920928955078125e-07f - 1.0f;
}

static float riverrock_cup(float x, float y) {
    uint i = river_whole(x);
    uint j = river_whole(y);
    float fx = x - num_floor(x) - 0.5f;
    float fy = y - num_floor(y) - 0.5f;
    float least = 2.0f;
    for (uint b = 0u; b < 3u; b++) {
        for (uint a = 0u; a < 3u; a++) {
            uint n = i + a + 0xffffffffu + (j + b + 0xffffffffu) * 0x9e3779b9u;
            float rx = fx - (float(a) - 1.0f) - 0.38f * river_signed(river_scramble(n));
            float ry = fy - (float(b) - 1.0f) - 0.38f * river_signed(river_scramble(n + 1u));
            float d = rx * rx + ry * ry;
            if (d < least) {
                least = d;
            }
        }
    }
    return 0.34f - sqrt(0.017f + least);
}

static float riverrock_fracture(float x, float y) {
    river_Two q = river_rot(x, y);
    float s = river_noise(q.x * 0.022f, q.y * 0.022f) + 0.41f * river_noise(x * 0.054f, y * 0.054f) + 0.19f * river_noise(q.x * 0.155f, q.y * 0.155f);
    return river_smooth(0.23f, 0.82f, s);
}

static float river_sq(float x) {
    return x * x;
}

static float riverrock_terrace(float step, float x, float y) {
    float z = step - 0.162f * num_sin(step * 1.53f);
    if (step < 1.0f || step > 7.0f) {
        return z;
    }
    float ax = x + step * 279.0f;
    float ay = y - step * 419.0f;
    river_Two r = river_rot(ax, ay);
    float flood = river_noise(ax * 0.0073f, ay * 0.0073f) + 0.31f * river_noise(r.x * 0.018f, r.y * 0.018f) + 0.14f * river_noise(ax * 0.046f, ay * 0.046f);
    return river_mix(z, step + 1.0f - 0.162f * num_sin((step + 1.0f) * 1.53f), river_smooth(0.269f, 0.751f, flood));
}

static float river_bell(float x) {
    return num_exp(0.0f - x * x);
}

static river_Four river_lattice(uint i, uint j) {
    uint n = i + j * 0x9e3779b9u;
    return river_Four{river_signed(river_scramble(n)), river_signed(river_scramble(n + 1u)), river_signed(river_scramble(n + 0x9e3779b9u)), river_signed(river_scramble(n + 0x9e3779bau))};
}

far_call static float riverrock_chip(float x, float y, float pitch, float cover) {
    float qx = x / pitch;
    float qy = y / pitch;
    uint i = river_whole(qx);
    uint j = river_whole(qy);
    river_Four z = river_lattice(i + 1783u, j + 0xfffffcd4u);
    float masked = river_smooth(0.96f - 1.91f * cover, 1.06f - 1.91f * cover, z.x);
    if (masked == 0.0f) {
        return 0.0f;
    }
    river_Four h = river_lattice(i, j);
    float ux = qx - num_floor(qx) - 0.5f - 0.136f * h.x;
    float uy = qy - num_floor(qy) - 0.5f - 0.136f * h.y;
    float cs = num_cos(3.14f * z.y);
    float sn = num_sin(3.14f * z.y);
    float ax = cs * ux + sn * uy;
    float ay = cs * uy - sn * ux;
    float kx = ax + 0.25f * z.z * ay;
    float ky = ay * (1.44f + 0.327f * h.y);
    float r = 0.205f + 0.085f * h.w;
    float rim = num_max(num_max(num_abs(kx), num_abs(ky)), num_max(0.94f * ky - 0.83f * kx, 0.6f * kx - 0.96f * ky));
    rim = num_max(rim, 1.04f * kx + 0.61f * ky);
    float plane = r * (0.538f + 0.256f * h.z) + 0.218f * ax + 0.194f * z.w * ay;
    plane = num_min(plane, r * 0.79f - 0.569f * ax + 0.36f * ay);
    return pitch * masked * num_max(0.0f, num_min(plane, (r - rim) * (2.28f + 0.63f * z.w)));
}

template <typename C_>
static riverrock_Ground riverrock_chalk(float x, float y, C_ c, float wx, float wy) {
    river_Two s = river_rot(x, y);
    float d = real_of(c[river_toBed]);
    float crack = real_of(c[river_toCrack]);
    float valley = real_of(c[river_valley]);
    float lift = real_of(c[river_uplift]);
    float strike = river_noise(x * 0.0087f, y * 0.0087f) + 0.39f * river_noise(s.x * 0.023f, s.y * 0.023f);
    river_Two q = riverrock_deposition(x, y);
    river_Two rq = river_rot(q.x, q.y);
    float wind = 0.64f * river_noise(q.x * 0.0096f, q.y * 0.0096f) + 0.46f * river_noise(s.x * 0.0192f, s.y * 0.0192f);
    float dome = lift + 8.2f * wind + 5.041f * river_noise(q.x * 0.0147f, q.y * 0.0147f) + 1.67f * river_noise(x * 0.041f, y * 0.041f);
    float cap = num_max(0.0f, num_max(0.083f * valley + 6.4f * strike, dome));
    float coast = num_max(0.796f * valley + 0.204f * d, 0.0f);
    float fan = 0.54f * river_noise(rq.x * 0.013f, rq.y * 0.013f) + 0.42f * river_noise(s.x * 0.031f, s.y * 0.031f) + 0.19f * river_noise(x * 0.073f, y * 0.073f);
    float reach = num_clamp(37.0f + 0.524f * cap + 14.0f * strike + 15.0f * fan, 26.0f, 94.0f);
    float cut = river_sat(coast / reach);
    float grade = river_mix(cut, river_smooth(0.0f, 1.0f, cut), 0.48f);
    float h = cap * grade - real_of(c[river_swaling]) * river_smooth(1.0f, 17.0f, d);
    river_Two drift = river_rot(x + h * 0.35f + 0.23f * (q.x - x), y - h * 0.18f + 0.23f * (q.y - y));
    river_Two n = river_pairNoise(x * 0.027f, y * 0.027f);
    float lobe = riverrock_cup(drift.x / 53.0f + 0.12f * n.x, drift.y / 53.0f + 0.12f * n.y);
    n = river_pairNoise(s.x * 0.04f, s.y * 0.04f);
    float flutes = riverrock_cup(x / 19.4f + n.x * 0.093f, y / 19.4f + n.y * 0.093f);
    float inlet = 1.0f - river_smooth(-4.0f, 14.0f, crack);
    float retreat = 6.46f * inlet * (0.53f + 0.47f * river_smooth(12.0f, 41.0f, h));
    h = h + river_smooth(0.0f, 23.0f, coast) * (11.84f * lobe + 3.061f * flutes - retreat + 3.9f * fan);
    float flake = 0.77f * river_noise(s.x * 0.084f, s.y * 0.084f) + 0.49f * river_noise(x * 0.178f, y * 0.178f) + 0.24f * river_noise(s.x * 0.317f, s.y * 0.317f);
    float level = num_clamp((h + flake) / 8.17f, 0.0f, 10.33f);
    level = level + 0.162f * num_sin(level * 1.53f);
    float step = num_floor(level);
    float u = level - step;
    float kx = x + step * 731.0f;
    float ky = y + step * 273.0f;
    river_Two k = river_rot(kx, ky);
    float ledge = river_noise(kx * 0.045f, ky * 0.045f);
    float crag = river_noise(k.x * 0.32f, k.y * 0.32f);
    float grit = river_noise(kx * 0.784f, ky * 0.784f);
    float age = 0.38f * ledge + 0.42f * river_noise(kx * 0.137f, ky * 0.137f) + 0.29f * crag;
    float apron = (1.0f - river_smooth(0.231f, 0.406f, real_of(c[river_slope]))) * river_smooth(5.0f, 27.0f, lift);
    float parting = 0.79f * river_noise(k.x * 0.023f, k.y * 0.023f) + 0.41f * ledge + 0.28f * river_noise(kx * 0.087f, ky * 0.087f);
    float fault = riverrock_fracture(x, y);
    float scar = river_smooth(0.269f, 0.731f, parting + 0.21f * crag + 0.36f * fault);
    float wear = 0.148f * age + 0.067f * crag + 0.039f * grit;
    float joint = river_noise(kx * 0.103f, ky * 0.103f) + 0.34f * river_noise(k.x * 0.231f, k.y * 0.231f) + 0.12f * grit;
    float seam = river_exp2(0.0f - river_sq(joint * (9.4f - 3.43f * scar)));
    float spall = river_smooth(0.083f, 0.631f, 0.53f * ledge + 0.42f * crag + 0.28f * grit);
    float broken = scar * spall;
    float face = u + (wear - 0.18f * scar - 0.167f * broken - 0.069f * seam * scar) * (4.0f * u * (1.0f - u));
    float start = river_mix(0.647f, 0.45f, apron) + 0.109f * ledge - 0.045f * fault;
    float ramp = river_smooth(start, 0.944f - 0.054f * parting, face);
    float talus = river_smooth(start - 0.157f, 0.91f, face);
    float fall = 4.0f * ramp * (1.0f - ramp);
    float table = riverrock_terrace(step, s.x, s.y);
    float next = riverrock_terrace(step + 1.0f, s.x, s.y);
    float solid = river_smooth(0.04f, 0.63f, next - table);
    float collapse = river_smooth(0.451f, 0.849f, parting + 0.39f * fault);
    float form = river_mix(ramp, talus, 0.149f + 0.28f * fault + 0.387f * collapse);
    float bite = (0.37f + 0.62f * scar) * seam * fall + 1.18f * broken * fall;
    float shelf = 6.117f * river_mix(table, next, form) - solid * bite;
    float foot = river_bell((face - start + 0.088f) * 6.25f) * solid;
    float rim = 5.54f * river_smooth(-1.43f, 4.84f + 1.37f * strike, d) + 1.27f * river_smooth(1.9f, 13.37f, d);
    float bank = river_bell((d - 2.0f) * 0.186f);
    float cluster = river_smooth(-0.24f, 0.59f, 0.77f * river_noise(s.x * 0.042f, s.y * 0.042f) + 0.58f * river_noise(x * 0.097f, y * 0.097f));
    float toe = scar * solid * river_bell((face - start + 0.174f) * 4.89f);
    float spill = foot * (0.33f + 0.51f * cluster) + 0.38f * bank + toe * 0.85f;
    float crumbs = riverrock_chip(s.x * 0.86f + x * 0.37f, s.y * 0.86f + y * 0.37f, 3.35f, 0.094f + 0.216f * cluster + 0.65f * spill);
    float dust = riverrock_chip(x * 0.381f - s.x, y * 0.381f - s.y, 1.42f, 0.31f + 0.22f * cluster + 0.29f * spill);
    float pieces = ((1.17f + 0.58f * spill) * crumbs + 1.52f * dust) * (1.0f - 0.71f * fall);
    fall = fall * solid;
    float rind = 0.108f * river_noise(x * 0.303f, y * 0.303f) + 0.134f * river_noise(s.x * 0.118f, s.y * 0.118f) + 0.096f * river_noise(wx * 0.81f, wy * 0.81f) + 0.051f * river_noise(s.x * 1.61f, s.y * 1.61f);
    float crust = 0.61f * river_noise(s.x * 0.75f, s.y * 0.75f) + 0.33f * river_noise(x * 1.57f, y * 1.57f);
    float dry = rim + shelf * river_smooth(-0.4f, 5.0f, d) + rind;
    dry = dry + crust * (1.04f * fall + 0.79f * bank) + 0.41f * fall * grit;
    float submerged = river_smooth(1.5f, 8.6f, 0.0f - d);
    float bedrock = 0.53f * river_noise(s.x * 0.046f, s.y * 0.046f) + 0.45f * river_noise(x * 0.087f, y * 0.087f) + 0.17f * river_noise(s.x * 0.208f, s.y * 0.208f);
    float shoal = river_noise(x * 0.027f, y * 0.027f) + 0.31f * river_noise(s.x * 0.047f, s.y * 0.047f) + 0.17f * river_noise(x * 0.115f, y * 0.115f);
    float bar = 2.97f * river_smooth(0.56f, 0.99f, shoal);
    float debris = 0.81f * riverrock_chip(s.x, s.y, 9.7f, 0.48f) + 0.81f * riverrock_chip(x, y, 5.3f, 0.65f) + 0.59f * riverrock_chip(s.x, s.y, 2.28f, 0.75f);
    dry = dry + submerged * (bedrock + bar + debris);
    float slot = river_smooth(16.0f, 29.0f, real_of(c[river_span]));
    dry = dry - (7.9f - 1.1f * slot) * (1.0f - river_exp2(0.0f - river_mix(0.294f, 0.148f, slot) * num_max(0.0f - d, 0.0f)));
    float lip = river_bell(num_min(u, 1.0f - u) / 0.118f);
    float alcove = river_smooth(0.065f, 0.141f, u) * (1.0f - river_smooth(0.41f, 0.585f, u));
    float intact = river_smooth(6.4f, 17.0f, num_min(d, crack * 1.85f));
    float sinter = lip * (0.35f + 0.18f * river_noise(s.x * 0.29f, s.y * 0.29f)) * (0.49f + 0.51f * solid);
    float spring = river_smooth(-0.075f, 0.41f, river_noise(s.x * 0.014f, s.y * 0.014f) + 0.42f * river_noise(x * 0.043f, y * 0.043f) - 0.21f * scar);
    float basin = intact * alcove * spring;
    float pond = 0.0f;
    if ((((u < 0.59f && intact > 0.0f) && step > 0.0f) && spring > 0.0f) && num_abs(table - step + 0.162f * num_sin(step * 1.53f)) < 0.01f) {
        pond = 6.81f + 6.117f * table - 0.147f;
    }
    dry = dry + sinter * river_smooth(9.0f, 22.0f, d) - 0.85f * basin;
    pieces = pieces * (1.0f - 0.88f * basin);
    float rise = real_of(c[river_shoaling]);
    float gravel = river_smooth(0.39f, 3.76f, rise) * river_smooth(0.09f, 0.74f, cluster + 0.3f * bedrock);
    if (rise > 0.0f) {
        float sand = riverrock_chip(s.x * 0.79f, s.y * 0.79f, 3.1f, 0.67f) + riverrock_chip(s.x + x * 0.71f, s.y + y * 0.71f, 2.17f, 0.813f);
        float draw = rise * (0.959f + 0.203f * bedrock + 0.147f * crust) + 1.51f * gravel * sand;
        dry = dry + num_min(num_max(0.0f, -0.46f - dry), draw) * submerged;
    }
    dry = dry + 0.64f * debris * gravel;
    float fissure = 1.0f - river_smooth(-0.65f, 0.71f, crack);
    float notch = (1.0f - river_smooth(-0.46f, 1.78f, crack)) * (0.491f + 1.91f * fall + 0.38f * scar);
    float etched = (fissure * 1.061f + notch) * river_smooth(0.1f, 3.0f, d);
    return riverrock_Ground{dry + pieces * river_smooth(-1.3f, 1.8f, num_min(d, crack)) - etched, pond};
}

template <typename A_, typename OUT_, typename C_>
static void riverrock_k_ground(A_ a, OUT_ out, C_ c, uint y, uint to, uint index_) {
    uint n = a[a[river_bedAt]];
    uint at_ = index_;
    uint x = at_;
    river_Two p = river_chartPoint(a, (float(x) + 0.5f) / float(n), (float(y) + 0.5f) / float(n));
    river_Two w = riverrock_weather(p.x, p.y);
    river_Two q = riverrock_deposition(p.x, p.y);
    river_channels(a, p.x, p.y, p.x + w.x, p.y + w.y, q.x, q.y, c);
    riverrock_Ground g = riverrock_chalk(p.x, p.y, c, p.x + w.x, p.y + w.y);
    float d = real_of(c[river_toBed]);
    float crack = real_of(c[river_toCrack]);
    float s = 0.0f - g.pond;
    if (d <= 1.0f) {
        s = real_of(c[river_route]);
    } else if (crack < 4.0f) {
        s = real_of(c[river_delay]);
    }
    out[to + x * 4u] = word_of(g.z);
    out[to + x * 4u + 1u] = word_of(d);
    out[to + x * 4u + 2u] = word_of(crack);
    out[to + x * 4u + 3u] = word_of(s);
}

template <typename S_>
static void riverstone_shard(S_ s, uint i, uint j, float spacing) {
    river_Four v = river_lattice(i + 47u, j + 181u);
    river_Four f = river_lattice(i + 1172u, j + 43u);
    float turn = f.x * 3.14159265f;
    s[riverstone_middle] = word_of((riverstone_signedCell(i) + 0.5f + 0.143f * v.x) * spacing);
    s[riverstone_middle + 1u] = word_of((riverstone_signedCell(j) + 0.5f + 0.143f * v.y) * spacing);
    s[riverstone_long] = word_of(num_cos(turn));
    s[riverstone_long + 1u] = word_of(num_sin(turn));
    s[riverstone_lean] = word_of(0.247f * v.z);
    s[riverstone_lean + 1u] = word_of(0.364f * f.w);
    s[riverstone_wide] = word_of(spacing * (0.17f + 0.079f * v.w));
    s[riverstone_aspect] = word_of(0.674f + 0.217f * f.y);
    s[riverstone_thick] = word_of(0.581f + 0.265f * f.z);
    s[riverstone_bevel] = word_of(0.23f + 0.17f * v.y);
    s[riverstone_tint] = word_of(0.5f + 0.5f * v.z);
}

template <typename A_>
static river_Four river_flat4(A_ a, uint base, uint n, float u, float v) {
    float top = float(n - 1u);
    float x = u * float(n) - 0.5f;
    float y = v * float(n) - 0.5f;
    if (!(x > 0.0f)) {
        x = 0.0f;
    }
    if (!(y > 0.0f)) {
        y = 0.0f;
    }
    if (x > top) {
        x = top;
    }
    if (y > top) {
        y = top;
    }
    uint i = uint(x);
    uint j = uint(y);
    float fx = x - float(i);
    float fy = y - float(j);
    uint right = 4u;
    if (i + 1u >= n) {
        right = 0u;
    }
    uint down = n * 4u;
    if (j + 1u >= n) {
        down = 0u;
    }
    uint at = base + (j * n + i) * 4u;
    float p = (1.0f - fx) * (1.0f - fy);
    float q = fx * (1.0f - fy);
    float r = (1.0f - fx) * fy;
    float s = fx * fy;
    uint d = at + down;
    uint e = at + right;
    uint f = d + right;
    return river_Four{real_of(a[at]) * p + real_of(a[e]) * q + real_of(a[d]) * r + real_of(a[f]) * s, real_of(a[at + 1u]) * p + real_of(a[e + 1u]) * q + real_of(a[d + 1u]) * r + real_of(a[f + 1u]) * s, real_of(a[at + 2u]) * p + real_of(a[e + 2u]) * q + real_of(a[d + 2u]) * r + real_of(a[f + 2u]) * s, real_of(a[at + 3u]) * p + real_of(a[e + 3u]) * q + real_of(a[d + 3u]) * r + real_of(a[f + 3u]) * s};
}

static uint river_sideOf(uint n, uint lod) {
    uint m = n >> lod;
    if (m == 0u) {
        return 1u;
    }
    return m;
}

static river_Four river_mix4(river_Four p, river_Four q, float f) {
    return river_Four{p.x + (q.x - p.x) * f, p.y + (q.y - p.y) * f, p.z + (q.z - p.z) * f, p.w + (q.w - p.w) * f};
}

template <typename A_>
static river_Four river_sample(A_ a, uint plane, float u, float v, float lod) {
    uint n = a[plane];
    if (!(lod > 0.0f)) {
        return river_flat4(a, a[plane + 2u], n, u, v);
    }
    uint k = a[plane + 1u] - 1u;
    if (lod >= float(k)) {
        return river_flat4(a, a[plane + 2u + k], 1u, u, v);
    }
    k = uint(lod);
    river_Four p = river_flat4(a, a[plane + 2u + k], river_sideOf(n, k), u, v);
    float f = lod - float(k);
    if (f == 0.0f) {
        return p;
    }
    river_Four q = river_flat4(a, a[plane + 3u + k], river_sideOf(n, k + 1u), u, v);
    return river_mix4(p, q, f);
}

template <typename A_>
static float river_texel(A_ a, uint plane) {
    return real_of(a[river_mapSize]) / float(a[plane]);
}

template <typename A_>
static float river_real(A_ a, uint word) {
    return real_of(a[word]);
}

template <typename A_>
static float river_flat(A_ a, uint base, uint n, uint c, float u, float v) {
    float top = float(n - 1u);
    float x = u * float(n) - 0.5f;
    float y = v * float(n) - 0.5f;
    if (!(x > 0.0f)) {
        x = 0.0f;
    }
    if (!(y > 0.0f)) {
        y = 0.0f;
    }
    if (x > top) {
        x = top;
    }
    if (y > top) {
        y = top;
    }
    uint i = uint(x);
    uint j = uint(y);
    float fx = x - float(i);
    float fy = y - float(j);
    uint right = 4u;
    if (i + 1u >= n) {
        right = 0u;
    }
    uint down = n * 4u;
    if (j + 1u >= n) {
        down = 0u;
    }
    uint at = base + (j * n + i) * 4u + c;
    float p = real_of(a[at]);
    float q = real_of(a[at + down]);
    p = p + (real_of(a[at + right]) - p) * fx;
    q = q + (real_of(a[at + down + right]) - q) * fx;
    return p + (q - p) * fy;
}

template <typename A_>
static float river_channel(A_ a, uint plane, uint c, float u, float v, float lod) {
    uint n = a[plane];
    if (!(lod > 0.0f)) {
        return river_flat(a, a[plane + 2u], n, c, u, v);
    }
    uint k = a[plane + 1u] - 1u;
    if (lod >= float(k)) {
        return river_flat(a, a[plane + 2u + k], 1u, c, u, v);
    }
    k = uint(lod);
    float p = river_flat(a, a[plane + 2u + k], river_sideOf(n, k), c, u, v);
    float f = lod - float(k);
    if (f == 0.0f) {
        return p;
    }
    return p + (river_flat(a, a[plane + 3u + k], river_sideOf(n, k + 1u), c, u, v) - p) * f;
}

template <typename A_>
static float river_height(A_ a, uint plane, float u, float v, float lod) {
    return river_channel(a, plane, 0u, u, v, lod);
}

static uint riverstone_halfCell(uint i) {
    return ((i & 0xffffffffu) >> 1u) | (i & 0x80000000u);
}

template <typename S_>
static float3 riverstone_toLocal(S_ s, float x, float y, float z) {
    float ax = real_of(s[riverstone_long]);
    float ay = real_of(s[riverstone_long + 1u]);
    float p = x * ax + y * ay;
    float q = y * ax - x * ay;
    return float3(p, q / real_of(s[riverstone_aspect]), z - p * real_of(s[riverstone_lean]) - q * real_of(s[riverstone_lean + 1u]));
}

template <typename A_, typename S_>
static float riverstone_seat(A_ a, S_ s, uint i, uint j, bool big) {
    uint ground = a[river_bedAt];
    float x = real_of(s[riverstone_middle]);
    float y = real_of(s[riverstone_middle + 1u]);
    river_Two at = river_chartUv(a, x, y);
    river_Four rock = river_sample(a, ground, at.x, at.y, 0.47f);
    float r = real_of(s[riverstone_wide]);
    if (rock.y < -2.6f * r || rock.z < 0.62f * r) {
        return riverstone_noStone;
    }
    float px = river_texel(a, ground);
    float size = real_of(a[river_mapSize]);
    float toe = river_height(a, ground, at.x, at.y, num_log2(6.4f / px)) - rock.x;
    river_Two q = river_rot(x, y);
    float group = river_smooth(-0.09f, 0.61f, river_noise(x * 0.042f, y * 0.042f) + 0.28f * river_noise(q.x * 0.101f, q.y * 0.101f));
    float gully = river_smooth(0.069f, 1.59f, toe);
    float shore = 1.0f - river_smooth(2.0f, 11.0f, rock.y);
    float crowd = river_sat(0.49f * group + 0.39f * riverrock_fracture(x, y) + 0.76f * gully + 0.28f * shore);
    float kept = 0.912f * crowd * crowd;
    if (big) {
        kept = 0.85f * crowd * crowd * crowd;
    } else {
        river_Four n = river_lattice(riverstone_halfCell(i) + 0xffffff48u, riverstone_halfCell(j) + 1642u);
        kept = river_sat(kept + 0.44f * river_smooth(0.01f, 0.46f, crowd - 0.5f - 0.5f * n.x));
    }
    river_Four n = river_lattice(i + 0xffffff48u, j + 1642u);
    if (0.5f + 0.5f * n.x > kept) {
        return riverstone_noStone;
    }
    float top = rock.x;
    float bottom = rock.x;
    for (uint k = 0u; k < 4u; k++) {
        float far = -0.62f * r;
        if ((k & 1u) == 1u) {
            far = 0.562f * r;
        }
        float ox = real_of(s[riverstone_long]) * far;
        float oy = real_of(s[riverstone_long + 1u]) * far;
        if (k >= 2u) {
            float swap = ox;
            ox = 0.0f - oy * real_of(s[riverstone_aspect]);
            oy = swap * real_of(s[riverstone_aspect]);
        }
        float3 here = riverstone_toLocal(s, ox, oy, 0.0f);
        float z = river_height(a, ground, at.x + ox / size, at.y + oy / size, 0.39f) + here.z;
        top = num_max(top, z);
        bottom = num_min(bottom, z);
    }
    if (top - bottom > 1.17f * r || top - rock.x > 0.64f * r + 0.06f) {
        return riverstone_noStone;
    }
    return top - (0.128f * r + 0.062f);
}

template <typename S_>
static void riverstone_clip(S_ s, float3 p, float3 d, float nx, float ny, float nz, float k) {
    float rate = d.x * nx + d.y * ny + d.z * nz;
    float away = k - (p.x * nx + p.y * ny + p.z * nz);
    if (rate >= 0.0f) {
        float t = away / num_max(1e-09f, rate);
        if (t < real_of(s[riverstone_high])) {
            s[riverstone_high] = word_of(t);
            s[riverstone_face] = word_of(nx);
            s[riverstone_face + 1u] = word_of(ny);
            s[riverstone_face + 2u] = word_of(nz);
        }
    } else {
        float t = 0.0f - away / num_max(1e-09f, 0.0f - rate);
        if (t > real_of(s[riverstone_low])) {
            s[riverstone_low] = word_of(t);
        }
    }
}

template <typename S_>
far_call static void riverstone_cleave(S_ s, float3 x, float3 v, float support, bool divided) {
    float3 p = riverstone_toLocal(s, x.x - real_of(s[riverstone_middle]), x.y - real_of(s[riverstone_middle + 1u]), x.z - support);
    float3 d = riverstone_toLocal(s, v.x, v.y, v.z);
    float r = real_of(s[riverstone_wide]);
    float h = r * real_of(s[riverstone_thick]);
    float b = real_of(s[riverstone_bevel]);
    s[riverstone_low] = word_of(-100000.0f);
    s[riverstone_high] = word_of(100000.0f);
    for (uint i = 0u; i < 3u; i++) {
        s[riverstone_face + i] = 0u;
    }
    riverstone_clip(s, p, d, 0.0f, 0.0f, -1.0f, 0.0f);
    riverstone_clip(s, p, d, 0.0f, 0.0f, 1.0f, h);
    riverstone_clip(s, p, d, 1.0f, 0.13f, 0.09f, 0.88f * r);
    riverstone_clip(s, p, d, -1.0f, -0.03f, 0.21f, 0.97f * r);
    riverstone_clip(s, p, d, -0.18f, 1.0f, 0.12f, 0.79f * r);
    riverstone_clip(s, p, d, 0.13f, -1.0f, 0.04f, 0.94f * r);
    riverstone_clip(s, p, d, 0.85f, -0.91f, 0.23f, 0.974f * r);
    riverstone_clip(s, p, d, -0.81f, 0.69f, 0.08f, (0.83f + b) * r);
    riverstone_clip(s, p, d, -0.64f, -0.75f, -0.09f, 1.06f * r);
    riverstone_clip(s, p, d, 0.76f, 0.79f, -0.16f, 0.99f * r);
    riverstone_clip(s, p, d, 0.56f, -0.17f, 1.0f, h + b * r * 0.43f);
    riverstone_clip(s, p, d, -0.12f, 0.69f, 1.0f, h + 0.237f * r);
    riverstone_clip(s, p, d, -0.19f, -0.38f, -1.0f, 0.147f * r);
    float t = real_of(s[riverstone_high]);
    float shade = real_of(s[riverstone_tint]);
    if ((divided && shade < 0.39f) && t >= real_of(s[riverstone_low])) {
        float ny = 0.422f - b;
        float nz = 0.34f - shade;
        float half_ = (0.038f + 0.08f * shade) * r;
        float y = p.x + t * d.x + (p.y + t * d.y) * ny + (p.z + t * d.z) * nz - (b - 0.16f) * r;
        if (num_abs(y) < half_) {
            float rate = d.x + d.y * ny + d.z * nz;
            float sign = 1.0f;
            if (rate < 0.0f) {
                sign = -1.0f;
            }
            s[riverstone_high] = word_of(t - (half_ + sign * y) / num_max(1e-08f, num_abs(rate)));
            s[riverstone_face] = word_of(sign);
            s[riverstone_face + 1u] = word_of(sign * ny);
            s[riverstone_face + 2u] = word_of(sign * nz);
        }
    }
}

template <typename A_, typename S_>
far_call static float riverstone_lay(A_ a, S_ s, float x, float y, float spacing, bool big) {
    uint i = river_whole(x / spacing);
    uint j = river_whole(y / spacing);
    riverstone_shard(s, i, j, spacing);
    float z = riverstone_seat(a, s, i, j, big);
    if (z == riverstone_noStone) {
        return z;
    }
    float3 p = riverstone_toLocal(s, x - real_of(s[riverstone_middle]), y - real_of(s[riverstone_middle + 1u]), 0.0f);
    float r = real_of(s[riverstone_wide]);
    float u = p.x / r;
    float v = p.y / r;
    if (river_mix(num_max(num_abs(u), num_abs(v)), sqrt(u * u + v * v), 0.64f) < 1.43f) {
        riverstone_cleave(s, float3(x, y, 0.0f), float3(0.0f, 0.0f, 1.0f), z, true);
        if (real_of(s[riverstone_high]) >= real_of(s[riverstone_low])) {
            s[riverstone_hitZ] = word_of(num_max(real_of(s[riverstone_hitZ]), real_of(s[riverstone_high])));
        }
    }
    return z;
}

template <typename S_>
far_call static float riverstone_crust(S_ s, float3 p, float x, float y, float z) {
    float r = real_of(s[riverstone_wide]);
    float qx = p.x / r * 1.071f;
    float qy = p.y / r * 1.139f;
    float qz = (p.z / r / real_of(s[riverstone_thick]) - 0.372f) * 1.773f;
    float band = river_noise(0.86f * z, 0.19f * x + 0.13f * y);
    river_Two t = river_rot(x, y);
    float ux = t.x + z * 0.419f;
    float uy = t.y - z * 0.71f;
    t = river_rot(ux, uy);
    float slag = river_noise(ux * 0.319f, uy * 0.319f) + 0.56f * river_noise(t.x * 0.649f, t.y * 0.649f);
    float vein = river_noise(z * 0.49f + 0.23f * slag, 0.24f * uy);
    float square = num_max(num_max(num_abs(qx), num_abs(qy)), num_abs(qz) * 1.13f);
    float rim = num_max(0.41f * qx - 0.54f * qy + 0.99f * qz - 0.94f, 0.28f * qy - 0.49f * qx + 0.87f * qz - 0.87f);
    float worn = river_mix(sqrt(qx * qx + qy * qy + qz * qz), square, 0.31f + 0.57f * river_smooth(0.048f, 0.32f, real_of(s[riverstone_bevel])));
    float strata = z * 1.32f + ux * 0.193f - uy * 0.082f + 0.41f * band;
    float notch = river_bell((river_noise(strata, 0.227f * ux) - 0.32f) * 6.17f);
    return r * num_max(rim, worn - 1.0f) + (0.174f * slag + 0.176f * band + 0.127f * vein + 0.032f) * sqrt(r) + 0.116f * notch;
}

static float vec_length(float3 a) {
    return sqrt(vec_dot(a, a));
}

static float3 vec_unit(float3 a) {
    float n = vec_length(a);
    if (n < 1.2e-38f) {
        return float3(0.0f, 0.0f, 0.0f);
    }
    return vec_mul(a, 1.0f / n);
}

template <typename S_>
static void riverstone_wear(S_ s, float3 x, float3 ray_, float support) {
    riverstone_cleave(s, x, ray_, support, false);
    float t = real_of(s[riverstone_high]);
    float bottom = real_of(s[riverstone_low]);
    if (t <= bottom) {
        return;
    }
    float3 base = riverstone_toLocal(s, x.x - real_of(s[riverstone_middle]), x.y - real_of(s[riverstone_middle + 1u]), x.z - support);
    float3 d = riverstone_toLocal(s, ray_.x, ray_.y, ray_.z);
    float gz = d.z * 1.773f / real_of(s[riverstone_thick]);
    float rate = 1.0f / sqrt(d.x * d.x * 1.147041f + d.y * d.y * 1.297321f + gz * gz);
    for (uint i = 0u; i < 23u; i++) {
        float3 at = vec_add(base, vec_mul(d, t));
        float3 p = vec_add(x, vec_mul(ray_, t));
        float r = riverstone_crust(s, at, p.x, p.y, p.z);
        if (r <= 0.019f) {
            if (i > 0u || r > -0.11f) {
                float e = num_clamp(real_of(s[riverstone_wide]) * 0.018f, 0.026f, 0.134f);
                float ax = real_of(s[riverstone_long]);
                float ay = real_of(s[riverstone_long + 1u]);
                float k = real_of(s[riverstone_aspect]);
                float nx = riverstone_crust(s, float3(at.x + e, at.y, at.z), p.x + e * ax, p.y + e * ay, p.z + e * real_of(s[riverstone_lean])) - r;
                float ny = riverstone_crust(s, float3(at.x, at.y + e, at.z), p.x - e * ay * k, p.y + e * ax * k, p.z + e * real_of(s[riverstone_lean + 1u]) * k) - r;
                float nz = riverstone_crust(s, float3(at.x, at.y, at.z + e), p.x, p.y, p.z + e) - r;
                float3 n = vec_unit(float3(nx, ny, nz + 1e-05f));
                if (i == 0u) {
                    n = vec_unit(vec_mix(n, vec_unit(vec_load(s, riverstone_face)), river_smooth(0.01f, 0.11f, 0.0f - r)));
                }
                vec_store(s, riverstone_face, n);
            }
            s[riverstone_high] = word_of(t);
            return;
        }
        t = t - num_max(0.024f, r * 0.82f) * rate;
        if (t <= bottom) {
            s[riverstone_high] = word_of(t);
            return;
        }
    }
    s[riverstone_high] = s[riverstone_low];
}

template <typename S_>
static float3 riverstone_toWorld(S_ s, float3 n) {
    float ax = real_of(s[riverstone_long]);
    float ay = real_of(s[riverstone_long + 1u]);
    float p = n.x - real_of(s[riverstone_lean]) * n.z;
    float q = n.y / real_of(s[riverstone_aspect]) - real_of(s[riverstone_lean + 1u]) * n.z;
    return vec_unit(float3(ax * p - ay * q, ay * p + ax * q, n.z));
}

template <typename S_>
static void riverstone_keep(S_ s, float z, float size) {
    float top = z + real_of(s[riverstone_high]);
    if (real_of(s[riverstone_high]) > real_of(s[riverstone_low]) && top > real_of(s[riverstone_hitZ])) {
        s[riverstone_hitZ] = word_of(top);
        vec_store(s, riverstone_hitN, riverstone_toWorld(s, vec_load(s, riverstone_face)));
        s[riverstone_hitTint] = s[riverstone_tint];
        s[riverstone_hitSize] = word_of(size);
    }
}

template <typename A_, typename S_>
far_call static void riverstone_boulders(A_ a, S_ s, uint tile, float3 x, float3 ray_) {
    uint ground = a[river_bedAt];
    uint list = a[river_tilesAt] + tile * 4u + 2u;
    for (uint i = a[list], i_end = a[list + 1u]; i < i_end; i++) {
        uint k = a[i];
        float cx = real_of(a[k]);
        float cy = real_of(a[k + 1u]);
        float r = real_of(a[k + 2u]);
        float dx = cx - x.x;
        float dy = cy - x.y;
        float t = num_max(0.0f, (ray_.x * dx + ray_.y * dy) / num_max(1e-05f, ray_.x * ray_.x + ray_.y * ray_.y));
        float ox = dx - t * ray_.x;
        float oy = dy - t * ray_.y;
        if (ox * ox + oy * oy <= 1.33f * r * r) {
            river_Four f = river_lattice(river_whole(5.1f * cx), river_whole(5.1f * cy));
            river_Two at = river_chartUv(a, cx, cy);
            float sole = river_height(a, ground, at.x, at.y, 0.81f) - 0.16f * r;
            s[riverstone_middle] = a[k];
            s[riverstone_middle + 1u] = a[k + 1u];
            s[riverstone_wide] = a[k + 2u];
            s[riverstone_lean] = word_of(f.x * 0.338f);
            s[riverstone_lean + 1u] = word_of(f.y * 0.351f);
            s[riverstone_long] = a[k + 4u];
            s[riverstone_long + 1u] = a[k + 5u];
            s[riverstone_thick] = word_of(real_of(a[k + 3u]) / r + 0.198f);
            s[riverstone_aspect] = a[k + 6u];
            s[riverstone_bevel] = word_of(0.21f + 0.16f * f.z);
            s[riverstone_tint] = word_of(0.415f + 0.375f * f.w);
            riverstone_wear(s, x, ray_, sole);
            riverstone_keep(s, x.z, r);
        }
    }
}

template <typename A_, typename OUT_, typename S_>
static void riverstone_k_stones(A_ a, OUT_ out, S_ s, uint y, uint to, uint index_) {
    uint ground = a[river_bedAt];
    uint n = a[ground];
    uint at_ = index_;
    uint x = at_;
    river_Two p = river_chartPoint(a, (float(x) + 0.5f) / float(n), (float(y) + 0.5f) / float(n));
    s[riverstone_hitZ] = a[a[ground + 2u] + (y * n + x) * 4u];
    float big = riverstone_lay(a, s, p.x, p.y, 2.0f * riverstone_chipPitch, true);
    float small = riverstone_lay(a, s, p.x, p.y, riverstone_chipPitch, false);
    uint tile = y * river_tiles / n * river_tiles + x * river_tiles / n;
    uint list = a[river_tilesAt] + tile * 4u + 2u;
    uint bin = 0u;
    if (a[list] < a[list + 1u]) {
        riverstone_boulders(a, s, tile, float3(p.x, p.y, 0.0f), float3(0.0f, 0.0f, 1.0f));
        bin = tile + 1u;
    }
    out[to + x * 4u] = s[riverstone_hitZ];
    out[to + x * 4u + 1u] = word_of(big);
    out[to + x * 4u + 2u] = word_of(small);
    out[to + x * 4u + 3u] = word_of(float(bin));
}

template <typename A_>
static float3 river_normal(A_ a, uint plane, float u, float v, float wide, float e, float lod) {
    float d = e / float(a[plane]);
    float x = river_height(a, plane, u - d, v, lod) - river_height(a, plane, u + d, v, lod);
    float y = river_height(a, plane, u, v - d, lod) - river_height(a, plane, u, v + d, lod);
    return vec_unit(float3(x, y, 2.0f * e * wide));
}

template <typename A_>
static float riverlight_visibility(A_ a, uint plane, float u, float v, float z) {
    float size = real_of(a[river_mapSize]);
    float px = river_texel(a, plane);
    float shadow = 1.0f;
    float t = px * 0.78f;
    for (uint k = 0u; k < 37u; k++) {
        if (shadow > 0.0f) {
            float high = river_height(a, plane, u + riverlight_sunX / size * t, v + riverlight_sunY / size * t, num_max(0.0f, num_log2(0.031f * t / px)));
            float slack = z + 0.087f + riverlight_sunZ * t - high;
            shadow = num_min(shadow, river_sat(0.5f + slack / (0.117f + 0.095f * t)));
            t = t * 1.127f + px;
        }
    }
    return shadow;
}

static float riverlight_cloud(float x, float y, float z) {
    float qx = x - z * (riverlight_sunX / riverlight_sunZ);
    float qy = y - z * (riverlight_sunY / riverlight_sunZ);
    river_Two r = river_rot(qx, qy);
    float cover = river_noise(r.x * 0.0037f, r.y * 0.0052f) + 0.41f * river_noise(qx * 0.0099f, qy * 0.0099f);
    float hole = river_noise(r.x * 0.023f, r.y * 0.013f) + 0.53f * river_noise(qx * 0.042f, qy * 0.042f);
    return 0.17f + 0.87f * river_smooth(-0.465f, 0.593f, cover + 0.219f * hole) + 0.28f * river_smooth(0.37f, 0.99f, hole);
}

template <typename A_>
static float riverlight_openSky(A_ a, uint plane, float u, float v, float z) {
    float size = real_of(a[river_mapSize]);
    float px = river_texel(a, plane);
    float sum = 0.0f;
    float dx = 0.8660254f;
    float dy = 0.5f;
    for (uint sector = 0u; sector < 8u; sector++) {
        float h = 0.0f;
        float step = 1.23f * px;
        for (uint i = 0u; i < 6u; i++) {
            float m = river_height(a, plane, u + dx * (step / size), v + dy * (step / size), num_max(0.0f, num_log2(0.38f * step / px)));
            h = num_max(h, (m - z - 0.06f) / (step + 0.34f));
            step = step * 2.92f;
        }
        sum = sum + h / sqrt(1.0f + h * h);
        float turned = 0.70710678f * (dx - dy);
        dy = 0.70710678f * (dx + dy);
        dx = turned;
    }
    return river_sat(1.0f - sum * 0.119f);
}

template <typename A_, typename OUT_, typename C_>
static void riverlight_k_light(A_ a, OUT_ out, C_ c, uint y, uint to, uint index_) {
    uint ground = a[river_bedAt];
    uint cover = a[river_coverAt];
    uint n = a[ground];
    float px = river_texel(a, ground);
    uint at_ = index_;
    uint x = at_;
    float u = (float(x) + 0.5f) / float(n);
    float v = (float(y) + 0.5f) / float(n);
    uint at = a[ground + 2u] + (y * n + x) * 4u;
    float z = real_of(a[at]);
    float d = real_of(a[at + 1u]);
    float3 fine = river_normal(a, ground, u, v, px, 1.0f, 0.0f);
    float3 broad = river_normal(a, ground, u, v, px, 2.4f, 1.9f);
    float wall = 1.0f - river_smooth(0.4f, 0.975f, broad.z);
    fine = vec_unit(vec_mix(fine, broad, wall * 0.48f));
    river_Two p = river_chartPoint(a, u, v);
    float seen = riverlight_visibility(a, cover, u, v, z) * riverlight_cloud(p.x, p.y, z);
    float dx = 0.0f;
    float dy = 0.0f;
    if (d <= 1.0f || real_of(a[at + 2u]) < 4.0f) {
        river_Two w = riverrock_weather(p.x, p.y);
        river_Two q = riverrock_deposition(p.x, p.y);
        river_channels(a, p.x, p.y, p.x + w.x, p.y + w.y, q.x, q.y, c);
        dx = real_of(c[river_downhill]);
        dy = real_of(c[river_downhill + 1u]);
        if (d > 1.0f) {
            river_Two from = river_chartUv(a, real_of(c[river_origin]), real_of(c[river_origin + 1u]));
            dx = from.x;
            dy = from.y;
        }
    }
    float facing = fine.x * riverlight_sunX + fine.y * riverlight_sunY + fine.z * riverlight_sunZ;
    float cosine = river_sat(0.978f * 0.5f * (facing + sqrt(facing * facing + 0.01f)) + 0.005f);
    out[to + x * 4u] = word_of(seen * cosine);
    out[to + x * 4u + 1u] = word_of(riverlight_openSky(a, cover, u, v, z));
    out[to + x * 4u + 2u] = word_of(dx);
    out[to + x * 4u + 3u] = word_of(dy);
}

template <typename A_, typename OUT_, typename C_>
static void riverlight_k_bounce(A_ a, OUT_ out, C_ c, uint y, uint to, uint index_) {
    uint ground = a[river_bedAt];
    uint cover = a[river_coverAt];
    uint light = a[river_lightAt];
    uint n = a[a[river_bounceAt]];
    float size = real_of(a[river_mapSize]);
    float px = river_texel(a, ground);
    uint at_ = index_;
    uint x = at_;
    float u = (float(x) + 0.5f) / float(n);
    float v = (float(y) + 0.5f) / float(n);
    float z = river_height(a, ground, u, v, 1.66f);
    float3 m = river_normal(a, ground, u, v, px, 2.34f, 1.66f);
    float sunny = 0.0f;
    float blue = 0.0f;
    float closed = 0.0f;
    float dx = 0.965925826f;
    float dy = 0.258819045f;
    for (uint sector = 0u; sector < 12u; sector++) {
        float across = m.x * dx + m.y * dy;
        float horizon = 0.0f - across / sqrt(m.z * m.z + across * across + 1e-05f);
        float t = 1.85f;
        for (uint j = 0u; j < 10u; j++) {
            float su = u + dx * (t / size);
            float sv = v + dy * (t / size);
            float lod = num_log2(num_max(2.66f, 0.205f * t / px));
            float dz = river_height(a, cover, su, sv, lod) - z - 0.096f;
            float pole = dz / sqrt(t * t + dz * dz);
            if (pole > horizon) {
                float mid = 0.5f * (pole + horizon);
                float lit = num_max(0.0f, m.z * mid + across * sqrt(num_max(0.0f, 1.0f - mid * mid))) * (pole - horizon);
                sunny = sunny + river_channel(a, light, 0u, su, sv, lod) * lit;
                blue = blue + river_channel(a, light, 1u, su, sv, lod) * lit;
                closed = closed + lit;
                horizon = pole;
            }
            t = t * 1.62f;
        }
        float turned = 0.8660254f * dx - 0.5f * dy;
        dy = 0.5f * dx + 0.8660254f * dy;
        dx = turned;
    }
    out[to + x * 4u] = word_of(sunny / 6.0f);
    out[to + x * 4u + 1u] = word_of(blue / 6.0f);
    out[to + x * 4u + 2u] = word_of(closed / 6.0f);
    out[to + x * 4u + 3u] = word_of(river_channel(a, light, 0u, u, v, num_log2(1.74f / px)));
}

template <typename A_>
static float riverflood_chartOf(A_ a, float x) {
    return (x - 0.5f) * (real_of(a[river_wetSize]) / real_of(a[river_mapSize])) + 0.5f;
}

template <typename A_, typename OUT_>
static void riverflood_k_still(A_ a, OUT_ out, uint index_) {
    uint n = a[river_cells];
    uint ground = a[river_bedAt];
    float dx = real_of(a[river_wetSize]) / float(n);
    float lod = num_max(0.0f, num_log2(0.69f * dx / river_texel(a, ground)));
    uint at_ = index_;
    uint x = at_ % (n);
    at_ = at_ / (n);
    uint y = at_;
    float u = riverflood_chartOf(a, (float(x) + 0.5f) / float(n));
    float v = riverflood_chartOf(a, (float(y) + 0.5f) / float(n));
    uint at = (y * n + x) * riverflood_fixedWords;
    river_Four rock = river_sample(a, ground, u, v, lod);
    float z = 12.0f;
    if (rock.y < 3.7f) {
        z = num_max(rock.x, river_height(a, a[river_coverAt], u, v, lod));
    }
    river_Four stone = river_sample(a, ground, u, v, 0.0f);
    float route = 1000000.0f;
    if (stone.y < 1.0f) {
        route = stone.w;
    }
    river_Four way = river_sample(a, a[river_lightAt], u, v, 2.0f);
    out[at] = word_of(route);
    out[at + 1u] = word_of(way.z);
    out[at + 2u] = word_of(way.w);
    out[at + 3u] = word_of(z);
}

static riverflood_Flux riverflood_flux(float h, float u, float t, float z, float h2, float u2, float t2, float z2, float g) {
    float sill = z;
    if (z2 > z) {
        sill = z2;
    }
    float l = h + (z - sill);
    if (!(l > 0.0f)) {
        l = 0.0f;
    }
    float r = h2 + (z2 - sill);
    if (!(r > 0.0f)) {
        r = 0.0f;
    }
    if (l + r <= 0.0f) {
        return riverflood_Flux{0.0f, h * u * (u + num_abs(u) + sqrt(g * h)), 0.0f};
    }
    float c = sqrt(g * l);
    float d = sqrt(g * r);
    float plus = num_max(0.0f, num_max(u + c, u2 + d));
    float minus = num_max(0.0f, num_max(c - u, d - u2));
    if (r == 0.0f) {
        plus = num_max(plus, u + 2.0f * c);
    }
    if (l == 0.0f) {
        minus = num_max(minus, 2.0f * d - u2);
    }
    float inv = 1.0f / num_max(1e-05f, plus + minus);
    float p = plus * (u + minus) * l * inv;
    float q = minus * (u2 - plus) * r * inv;
    return riverflood_Flux{p + q, p * u + q * u2 + 0.5f * g * minus * inv * (r - l) * (r + l), p * t + q * t2};
}

template <typename S_>
static riverflood_Water riverflood_advance(S_ s, uint nx, uint ny, uint x, uint y, float g, float scale) {
    uint at = (y * nx + x) * riverflood_cellWords;
    float h = real_of(s[at]);
    float qx = real_of(s[at + 1u]);
    float qy = real_of(s[at + 2u]);
    float z = real_of(s[at + 3u]);
    uint l = at;
    uint r = at;
    uint t = at;
    uint b = at;
    if (x > 0u) {
        l = at - riverflood_cellWords;
    }
    if (x + 1u < nx) {
        r = at + riverflood_cellWords;
    }
    if (y > 0u) {
        t = at - nx * riverflood_cellWords;
    }
    if (y + 1u < ny) {
        b = at + nx * riverflood_cellWords;
    }
    if (h + real_of(s[l]) + real_of(s[r]) + real_of(s[t]) + real_of(s[b]) <= 0.0f) {
        return riverflood_Water{0.0f, 0.0f, 0.0f};
    }
    float n = 1.0f / num_max(h, 0.018f);
    float u = qx * n;
    float v = qy * n;
    n = 1.0f / num_max(real_of(s[l]), 0.018f);
    float m = 0.0f - real_of(s[l + 1u]) * n;
    if (l == at) {
        m = 0.0f - m;
    }
    riverflood_Flux f = riverflood_flux(h, 0.0f - u, v, z, real_of(s[l]), m, real_of(s[l + 2u]) * n, real_of(s[l + 3u]), g);
    float mass = f.mass;
    float outX = 0.0f - f.ahead;
    float outY = f.side;
    n = 1.0f / num_max(real_of(s[r]), 0.018f);
    m = real_of(s[r + 1u]) * n;
    if (r == at) {
        m = 0.0f - m;
    }
    f = riverflood_flux(h, u, v, z, real_of(s[r]), m, real_of(s[r + 2u]) * n, real_of(s[r + 3u]), g);
    mass = mass + f.mass;
    outX = outX + f.ahead;
    outY = outY + f.side;
    n = 1.0f / num_max(real_of(s[t]), 0.018f);
    m = 0.0f - real_of(s[t + 2u]) * n;
    if (t == at) {
        m = 0.0f - m;
    }
    f = riverflood_flux(h, 0.0f - v, u, z, real_of(s[t]), m, real_of(s[t + 1u]) * n, real_of(s[t + 3u]), g);
    mass = mass + f.mass;
    outX = outX + f.side;
    outY = outY - f.ahead;
    n = 1.0f / num_max(real_of(s[b]), 0.018f);
    m = real_of(s[b + 2u]) * n;
    if (b == at) {
        m = 0.0f - m;
    }
    f = riverflood_flux(h, v, u, z, real_of(s[b]), m, real_of(s[b + 1u]) * n, real_of(s[b + 3u]), g);
    mass = mass + f.mass;
    outX = outX + f.side;
    outY = outY + f.ahead;
    return riverflood_Water{h - scale * mass, qx - scale * outX, qy - scale * outY};
}

template <typename S_>
static riverflood_Speed riverflood_speedOf(S_ s, uint cell) {
    float n = 1.0f / num_max(real_of(s[cell * riverflood_cellWords]), 0.018f);
    return riverflood_Speed{real_of(s[cell * riverflood_cellWords + 1u]) * n, real_of(s[cell * riverflood_cellWords + 2u]) * n};
}

template <typename S_>
static river_Four riverflood_cellAt(S_ s, uint at) {
    return river_Four{real_of(s[at]), real_of(s[at + 1u]), real_of(s[at + 2u]), real_of(s[at + 3u])};
}

template <typename S_>
static river_Four riverflood_column(S_ s, uint nx, uint ny, float x, float y) {
    float px = num_clamp(x, 0.0f, float(nx - 1u));
    float py = num_clamp(y, 0.0f, float(ny - 1u));
    uint i = uint(px);
    uint j = uint(py);
    uint right = riverflood_cellWords;
    if (i + 1u >= nx) {
        right = 0u;
    }
    uint down = nx * riverflood_cellWords;
    if (j + 1u >= ny) {
        down = 0u;
    }
    uint at = (j * nx + i) * riverflood_cellWords;
    river_Four p = river_mix4(riverflood_cellAt(s, at), riverflood_cellAt(s, at + right), px - float(i));
    river_Four q = river_mix4(riverflood_cellAt(s, at + down), riverflood_cellAt(s, at + down + right), px - float(i));
    return river_mix4(p, q, py - float(j));
}

template <typename A_>
static float riverflood_airNear(A_ a, uint k, float x, float y) {
    uint nx = a[river_cells];
    uint ny = a[river_lines];
    float px = num_clamp(x, 0.0f, float(nx - 1u));
    float py = num_clamp(y, 0.0f, float(ny - 1u));
    uint i = uint(px);
    uint j = uint(py);
    uint right = i + 1u;
    if (right >= nx) {
        right = i;
    }
    uint down = j + 1u;
    if (down >= ny) {
        down = j;
    }
    float fx = px - float(i);
    float p = river_mix(riverflood_airOf(a, j * nx + i, k), riverflood_airOf(a, j * nx + right, k), fx);
    float q = river_mix(riverflood_airOf(a, down * nx + i, k), riverflood_airOf(a, down * nx + right, k), fx);
    return river_mix(p, q, py - float(j));
}

template <typename A_, typename S_>
static float riverflood_carry(A_ a, S_ s, float x, float y, float vx, float vy, float scale, uint k) {
    uint nx = a[river_cells];
    uint ny = a[river_lines];
    float count = num_clamp(num_ceil(sqrt(vx * vx + vy * vy) * scale), 1.0f, 10.0f);
    float step = scale / count;
    float px = x;
    float py = y;
    float ux = vx;
    float uy = vy;
    for (uint i = 0u, i_end = uint(count); i < i_end; i++) {
        river_Four mid = riverflood_column(s, nx, ny, px - ux * (0.5f * step), py - uy * (0.5f * step));
        if (mid.x < 0.019f) {
            return 0.0f;
        }
        float n = 1.0f / num_max(mid.x, 0.018f);
        ux = mid.y * n;
        uy = mid.z * n;
        px = px - step * ux;
        py = py - step * uy;
    }
    return riverflood_airNear(a, k - 1u, px, py);
}

template <typename A_, typename S_>
static void riverflood_aerate(A_ a, S_ s, uint x, uint y, float h, float qx, float qy, float z, uint k, float dt, float dx, float g) {
    uint nx = a[river_cells];
    uint ny = a[river_lines];
    uint cell = y * nx + x;
    float air = 0.0f;
    if (k > 0u && h > 0.017f) {
        float vx = qx / num_max(h, 0.018f);
        float vy = qy / num_max(h, 0.018f);
        uint l = cell;
        uint r = cell;
        uint t = cell;
        uint b = cell;
        if (x > 0u) {
            l = cell - 1u;
        }
        if (x + 1u < nx) {
            r = cell + 1u;
        }
        if (y > 0u) {
            t = cell - nx;
        }
        if (y + 1u < ny) {
            b = cell + nx;
        }
        riverflood_Speed vl = riverflood_speedOf(s, l);
        riverflood_Speed vr = riverflood_speedOf(s, r);
        riverflood_Speed vt = riverflood_speedOf(s, t);
        riverflood_Speed vb = riverflood_speedOf(s, b);
        float wave = sqrt(num_max(0.001f, g * h));
        float squeeze = (vl.x - vr.x + vt.y - vb.y) / wave;
        float eddy = num_abs(vl.y - vr.y - vt.x + vb.x) / wave;
        float fast = sqrt(vx * vx + vy * vy);
        float froude = fast / wave;
        float jump = river_smooth(0.153f, 0.81f, squeeze + 0.143f * eddy);
        float turn = 0.21f * river_smooth(0.47f, 1.25f, eddy);
        float jet = river_smooth(0.47f, 1.37f, froude);
        float reach = 1.26f / num_max(fast, 1.0f);
        river_Four down = riverflood_column(s, nx, ny, float(x) + reach * vx, float(y) + reach * vy);
        float nose = (1.0f - river_smooth(0.022f, 0.18f, down.x)) * river_smooth(0.02f, 0.58f, z + h - down.w);
        float burst = nose * (1.0f - river_smooth(0.27f, 1.33f, h)) * river_smooth(0.75f, 1.99f, froude);
        float born = river_sat((jump + turn) * jet + 0.29f * burst);
        float old = riverflood_carry(a, s, float(x), float(y), vx, vy, dt / dx, k) * num_exp(0.0f - dt * (1.84f + 1.13f * (1.0f - jet)));
        air = river_mix(old, 1.0f, 1.0f - num_exp(0.0f - dt * 13.8f * born)) * river_smooth(0.021f, 0.29f, h);
    }
    riverflood_keepAir(a, cell, k, air);
}

template <typename A_, typename STILL_, typename S_, typename NEXT_>
static void riverflood_k_flood(A_ a, STILL_ still, S_ s, NEXT_ next, uint k, uint index_) {
    uint n = a[river_cells];
    float dt = 1.0f / (real_of(a[river_rate]) * float(a[river_substeps]));
    float dx = real_of(a[river_wetSize]) / float(n);
    float inlet = real_of(a[river_gate]);
    float top = real_of(a[river_level]);
    float pace = real_of(a[river_speed]);
    float g = real_of(a[river_gravity]);
    float rough = real_of(a[river_drag]);
    float now = float(k) * dt - real_of(a[river_surgeAt]);
    float phase = (now - num_clamp(now, 0.0f, real_of(a[river_surgeHold]))) / real_of(a[river_surgeWidth]);
    float crest = real_of(a[river_surgeHead]) * river_bell(phase);
    float from = real_of(a[river_plainFrom]);
    float to = real_of(a[river_plainTo]);
    float level = real_of(a[river_plainGrade]);
    bool record = k % a[river_substeps] == 0u;
    uint at_ = index_;
    uint x = at_ % (n);
    at_ = at_ / (n);
    uint y = at_;
    uint cell = y * n + x;
    uint at = cell * riverflood_cellWords;
    float z = real_of(still[cell * riverflood_fixedWords + 3u]);
    float h = 0.0f;
    float qx = 0.0f;
    float qy = 0.0f;
    if (z < 6.8f) {
        float route = real_of(still[cell * riverflood_fixedWords]);
        float wayX = real_of(still[cell * riverflood_fixedWords + 1u]);
        float wayY = real_of(still[cell * riverflood_fixedWords + 2u]);
        if ((k == 0u) || route < inlet - 52.0f) {
            if (route < inlet) {
                h = num_max(0.0f, top + crest - z);
            }
            float kick = 2.0f * (sqrt(g * h) - sqrt(g * num_max(0.0f, top - z)));
            qx = h * (pace + kick) * wayX;
            qy = h * (pace + kick) * wayY;
        } else {
            riverflood_Water w = riverflood_advance(s, n, n, x, y, g, dt / dx);
            if (w.depth > 1e-05f) {
                h = w.depth;
                float run = num_max(0.0f, route - inlet);
                float pull = dt * h * (rough * pace * pace / 6.0f) * river_mix(1.0f, level, river_smooth(from, to, run));
                qx = w.x + pull * wayX;
                qy = w.y + pull * wayY;
                float slow = 1.0f / (1.0f + dt * rough * sqrt(qx * qx + qy * qy) / num_max(h, 0.018f) / num_max(0.038f, h));
                qx = qx * slow;
                qy = qy * slow;
                float spill = num_max(0.0f, z + h - 3.83f);
                float left = 1.0f - num_min(0.08f, dt * 2.1f * spill / h);
                h = h * left;
                qx = qx * left;
                qy = qy * left;
            }
        }
    }
    next[at] = word_of(h);
    next[at + 1u] = word_of(qx);
    next[at + 2u] = word_of(qy);
    next[at + 3u] = word_of(z);
    if (record) {
        riverflood_keep(a, cell, k / a[river_substeps], h, qx, qy, z);
        riverflood_aerate(a, s, x, y, h, qx, qy, z, k / a[river_substeps], 1.0f / real_of(a[river_rate]), dx, g);
    }
}

template <typename A_>
static float riverflood_cellOf(A_ a, float x) {
    return (x - 0.5f) * (real_of(a[river_mapSize]) / real_of(a[river_wetSize])) + 0.5f;
}

template <typename A_>
static river_Four riverflood_observe(A_ a, float u, float v, float slot) {
    uint nx = a[river_cells];
    uint ny = a[river_lines];
    float x = num_clamp(u * float(nx) - 0.5f, 0.0f, float(nx - 1u));
    float y = num_clamp(v * float(ny) - 0.5f, 0.0f, float(ny - 1u));
    uint i = uint(x);
    uint j = uint(y);
    float fx = x - float(i);
    float fy = y - float(j);
    uint right = 1u;
    if (i + 1u >= nx) {
        right = 0u;
    }
    uint down = nx;
    if (j + 1u >= ny) {
        down = 0u;
    }
    uint k = uint(slot);
    uint last = a[river_samples] - 1u;
    if (k > last) {
        k = last;
    }
    uint at = a[river_tapeAt] + k * nx * ny + j * nx + i;
    uint later = nx * ny;
    if (k == last) {
        later = 0u;
    }
    float f = 0.0f;
    if (slot > 0.0f) {
        f = slot - num_floor(slot);
    }
    float h = 0.0f;
    float m = 0.0f;
    float qx = 0.0f;
    float qy = 0.0f;
    for (uint t = 0u; t < 8u; t++) {
        uint w = at;
        float share = 1.0f - fx;
        if ((t & 1u) == 1u) {
            w = w + right;
            share = fx;
        }
        if ((t & 2u) == 2u) {
            w = w + down;
            share = share * fy;
        } else {
            share = share * (1.0f - fy);
        }
        if ((t & 4u) == 4u) {
            w = w + later;
            share = share * f;
        } else {
            share = share * (1.0f - f);
        }
        uint2 c = river_packed(a, w);
        if (any(c != 0u) && share > 0.0f) {
            h = h + share * river_ofHalf(c.x & 0x7fffu);
            m = m + share * river_ofHalf(c.x >> 16u);
            qx = qx + share * river_ofHalf(c.y & 0xffffu);
            qy = qy + share * river_ofHalf(c.y >> 16u);
        }
    }
    float n = 1.0f / num_max(0.001f, h);
    return river_Four{h, m * n, qx * n, qy * n};
}

static float riverrapids_tanh(float x) {
    if (x > 20.0f) {
        return 1.0f;
    }
    float e = num_exp(2.0f * x);
    return (e - 1.0f) / (e + 1.0f);
}

template <typename A_>
static river_Two riverflood_carrier(A_ a, float u, float v, float slot) {
    river_Four q = riverflood_observe(a, u, v, num_clamp(slot, 0.0f, float(a[river_samples] - 1u)));
    float f = river_smooth(0.016f, 0.38f, q.x);
    return river_Two{q.z * f, q.w * f};
}

template <typename A_>
static riverrapids_Breaker riverrapids_whitewater(A_ a, float u, float v, float slot, river_Four q, float h, float cu, float cv) {
    uint cover = a[river_coverAt];
    float span = real_of(a[river_wetSize]);
    float size = real_of(a[river_mapSize]);
    float g = real_of(a[river_gravity]);
    float s = 1.0f / float(a[river_cells]);
    river_Two l = riverflood_carrier(a, u - s, v, slot);
    river_Two r = riverflood_carrier(a, u + s, v, slot);
    river_Two t = riverflood_carrier(a, u, v - s, slot);
    river_Two b = riverflood_carrier(a, u, v + s, slot);
    float fast = sqrt(q.z * q.z + q.w * q.w);
    float inv = 1.0f / sqrt(g * num_max(0.19f, q.x));
    float squeeze = (l.x - r.x + t.y - b.y) * inv;
    float shear = num_abs(l.y - r.y + b.x - t.x) * inv;
    float jet = river_smooth(0.32f, 1.18f, fast * inv);
    float compression = river_smooth(0.13f, 0.79f, squeeze);
    float eddy = river_smooth(0.21f, 1.08f, shear);
    float ax = q.z / num_max(1.0f, fast);
    float ay = q.w / num_max(1.0f, fast);
    float lookX = ax * (2.31f * real_of(a[river_patchStep]));
    float lookY = ay * (2.31f * real_of(a[river_patchStep]));
    river_Four up = riverflood_observe(a, u - lookX / span, v - lookY / span, slot);
    river_Four dn = riverflood_observe(a, u + lookX / span, v + lookY / span, slot);
    float u1 = up.z * ax + up.w * ay;
    float u2 = dn.z * ax + dn.w * ay;
    float c1 = sqrt(g * num_max(0.097f, up.x));
    float c2 = sqrt(g * num_max(0.097f, dn.x));
    float bore = river_smooth(1.18f, 1.88f, u1 / c1) * (1.0f - river_smooth(0.89f, 1.24f, u2 / c2));
    bore = bore * river_smooth(0.085f, 0.47f, (dn.y - up.y) / num_max(0.19f, up.x)) * river_smooth(0.17f, 0.61f, (u1 - u2) / c1);
    bore = bore * river_smooth(0.061f, 0.39f, num_min(up.x, dn.x)) * river_smooth(0.0f, 0.48f, dn.x - up.x);
    float before = river_height(a, cover, cu - lookX / size, cv - lookY / size, 1.0f);
    float after = river_height(a, cover, cu + lookX / size, cv + lookY / size, 1.0f);
    float over = river_smooth(0.035f, 0.35f, num_min(up.x, up.y - before)) * river_smooth(0.0f, 40.0f, u1);
    float drop = river_smooth(0.34f, 2.57f, before - q.y + h) * (1.0f - river_smooth(0.51f, 2.43f, q.y - before)) * over;
    float pillow = river_smooth(0.24f, 2.41f, after - q.y + h) * (1.0f - river_smooth(0.29f, 2.1f, q.y - after));
    float front = (1.0f - river_smooth(0.032f, 0.395f, dn.x)) * river_smooth(0.06f, 0.67f, q.y - after);
    float run = jet * river_smooth(0.08f, 0.73f, h);
    float left = river_height(a, cover, cu + lookY / size, cv - lookX / size, 1.41f);
    float right = river_height(a, cover, cu - lookY / size, cv + lookX / size, 1.41f);
    float rampX = ax * (after - before) - ay * (right - left);
    float rampY = ay * (after - before) + ax * (right - left);
    float approach = num_max(0.0f, up.z * rampX + up.w * rampY) / sqrt(rampX * rampX + rampY * rampY + 0.64f);
    float impact = pillow * river_smooth(0.082f, 1.39f, approach * approach / g) * river_smooth(0.12f, 0.66f, up.x);
    float rim = num_max(0.87f * pillow, drop);
    float energy = run * (0.63f * compression + 0.33f * eddy + 0.79f * rim + 0.45f * front) + 0.93f * bore + 0.89f * impact;
    float foam = run * (0.36f * compression + 0.082f * eddy + 0.391f * front) + bore + 0.81f * drop * jet + 1.32f * impact;
    float back = 0.0f - (fast + 0.128f * u1) * bore;
    return riverrapids_Breaker{river_sat(energy), river_sat(foam), impact, ax * back, ay * back};
}

static float riverrapids_beat(uint n, float clock) {
    float k = num_floor(clock);
    float f = clock - k;
    uint seed = n + river_whole(k) * 0xbaa31791u;
    float l = float(river_scramble(seed) >> 8u) * 1.1920928955078125e-07f;
    float r = float(river_scramble(seed + 0xbaa31791u) >> 8u) * 1.1920928955078125e-07f;
    return (r - l) * 6.0f * f * (1.0f - f);
}

static float river_fract(float x) {
    return x - num_floor(x);
}

far_call static float riverrapids_impulse(float x, float y, float t) {
    river_Two r = river_rot(x, y);
    float ux = r.x * 0.154f;
    float uy = r.y * 0.154f;
    uint i = river_whole(ux);
    uint j = river_whole(uy);
    river_Four pace = river_lattice(i + 197u, j + 197u);
    river_Four start = river_lattice(i + 0xfffffd39u, j + 0xfffffd39u);
    uint n = i + j * 0x9e3779b9u;
    float a = riverrapids_beat(n, (7.16f + 2.35f * pace.x) * t + start.x);
    float b = riverrapids_beat(n + 1u, (7.16f + 2.35f * pace.y) * t + start.y);
    float c = riverrapids_beat(n + 0x9e3779b9u, (7.16f + 2.35f * pace.z) * t + start.z);
    float d = riverrapids_beat(n + 0x9e3779bau, (7.16f + 2.35f * pace.w) * t + start.w);
    float zx = river_smooth(0.0f, 1.0f, river_fract(ux));
    float zy = river_smooth(0.0f, 1.0f, river_fract(uy));
    return river_mix(river_mix(a, b, zx), river_mix(c, d, zx), zy);
}

template <typename S_>
far_call static river_Four riverrapids_between(S_ s, uint nx, uint ny, float x, float y) {
    return riverflood_column(s, nx, ny, x, y);
}

template <typename S_>
static river_Four riverrapids_ripple(S_ s, uint nx, uint ny, float x, float y, float c2, float lift, float dt, float absorb, float limit, float source, float rollX, float rollY) {
    river_Four q = riverrapids_between(s, nx, ny, x, y);
    river_Four l = riverrapids_between(s, nx, ny, x - 1.0f, y);
    river_Four r = riverrapids_between(s, nx, ny, x + 1.0f, y);
    river_Four t = riverrapids_between(s, nx, ny, x, y - 1.0f);
    river_Four b = riverrapids_between(s, nx, ny, x, y + 1.0f);
    float kick = num_min(q.z, l.z) * (l.x - q.x) + num_min(q.z, r.z) * (r.x - q.x) + num_min(q.z, t.z) * (t.x - q.x) + num_min(q.z, b.z) * (b.x - q.x);
    float fx = river_fract(x);
    float fy = river_fract(y);
    float full = num_max(0.0001f, q.z);
    float wx = 0.47f * fx * (1.0f - fx) * river_sat(num_min(l.z, r.z) / full);
    float wy = 0.47f * fy * (1.0f - fy) * river_sat(num_min(t.z, b.z) / full);
    float ax = q.x - wx * (l.x + r.x - 2.0f * q.x) - wy * (t.x + b.x - 2.0f * q.x);
    float ay = q.y - wx * (l.y + r.y - 2.0f * q.y) - wy * (t.y + b.y - 2.0f * q.y);
    float aw = q.w - wx * (l.w + r.w - 2.0f * q.w) - wy * (t.w + b.w - 2.0f * q.w);
    float heave = (ay + kick + lift) * num_exp(0.0f - dt * (3.88f + absorb));
    float h = (ax + heave) * num_exp(0.0f - dt * (1.372f + absorb));
    float steep = sqrt(river_sq(r.x - l.x) + river_sq(b.x - t.x));
    float fold = river_smooth(0.36f, 0.88f, steep) * river_smooth(0.021f, 0.27f, h);
    float breaking = river_sat(fold + river_smooth(0.41f, 0.93f, h / limit));
    h = num_clamp(h, 0.0f - limit, limit);
    heave = heave * (1.0f - 0.47f * breaking);
    if (rollX * rollX + rollY * rollY > 1e-05f) {
        river_Four back = riverrapids_between(s, nx, ny, x - rollX, y - rollY);
        aw = back.w;
    }
    float air = river_sat(aw) * num_exp(0.0f - dt * (1.51f + absorb));
    air = river_mix(air, 1.0f, 1.0f - num_exp(0.0f - dt * (source + 9.31f * breaking)));
    return river_Four{h, heave, c2, air};
}

template <typename S_>
static void riverrapids_put(S_ s, uint at, river_Four q) {
    s[at] = word_of(q.x);
    s[at + 1u] = word_of(q.y);
    s[at + 2u] = word_of(q.z);
    s[at + 3u] = word_of(q.w);
}

template <typename A_, typename S_, typename NEXT_>
static void riverrapids_k_rapids(A_ a, S_ s, NEXT_ next, uint k, uint index_) {
    uint nx = a[river_patchColumns];
    uint ny = a[river_patchRows];
    float dx = real_of(a[river_patchStep]);
    float number = real_of(a[river_patchWave]);
    float g = real_of(a[river_gravity]);
    float dt = 1.0f / (real_of(a[river_patchRate]) * float(a[river_patchSubsteps]));
    float now = float(k) * dt;
    float rate = real_of(a[river_rate]);
    float slot = num_min(now * rate, float(a[river_samples] - 1u));
    float span = real_of(a[river_wetSize]);
    uint at_ = index_;
    uint x = at_ % (nx);
    at_ = at_ / (nx);
    uint y = at_;
    float px = real_of(a[river_patchX]) + (float(x) + 0.5f) * dx;
    float py = real_of(a[river_patchY]) + (float(y) + 0.5f) * dx;
    river_Two c = river_chartUv(a, px, py);
    float u = riverflood_cellOf(a, c.x);
    float v = riverflood_cellOf(a, c.y);
    river_Four out = river_Four{0.0f, 0.0f, 0.0f, 0.0f};
    if (((u >= 0.0f && v >= 0.0f) && u < 1.0f) && v < 1.0f) {
        river_Four q = riverflood_observe(a, u, v, slot);
        if (q.x > 0.018f) {
            float h = num_min(q.x, q.y - river_height(a, a[river_coverAt], c.x, c.y, 0.68f));
            if (h > 0.029f) {
                float wet = river_smooth(0.029f, 0.41f, h);
                out.z = wet * g * riverrapids_tanh(number * h) / number * (dt / dx) * (dt / dx);
                if (k > 0u) {
                    river_Two w = riverflood_carrier(a, u - 0.5f * dt * q.z / span, v - 0.5f * dt * q.w / span, slot - 0.5f * dt * rate);
                    riverrapids_Breaker jet = riverrapids_whitewater(a, u, v, slot, q, h, c.x, c.y);
                    float pulse = riverrapids_impulse(px, py, now);
                    float surge = riverrapids_impulse(px * 0.54f + 39.0f, py * 0.54f + 39.0f, now * 0.367f);
                    float force = g * (0.073f * jet.impact * (1.0f + 0.226f * surge) + jet.energy * (0.138f * pulse + 0.047f * surge));
                    float foam = 22.4f * jet.air * num_max(0.0f, 0.362f + 0.612f * pulse + 0.585f * surge);
                    float rim = num_min(num_min(float(x), float(nx - 1u - x)), num_min(float(y), float(ny - 1u - y)));
                    float damp = 92.0f * (1.0f - river_smooth(0.0f, 14.0f, rim)) + 29.0f * (1.0f - wet);
                    out = riverrapids_ripple(s, nx, ny, float(x) - w.x * (dt / dx), float(y) - w.y * (dt / dx), out.z, force * dt * dt, dt, damp, num_clamp(0.312f * h, 0.01f, 0.93f), foam, jet.backX * (dt / dx), jet.backY * (dt / dx));
                    out.w = out.w * wet;
                }
            }
        }
    }
    riverrapids_put(next, (y * nx + x) * riverrapids_cellWords, out);
    if (k % a[river_patchSubsteps] == 0u) {
        riverrapids_keep(a, y * nx + x, k / a[river_patchSubsteps], out.x, out.w);
    }
}

template <typename A_, typename O_>
static float riverview_slotOf(A_ a, O_ o) {
    return num_clamp((real_of(o[riverlight_pulseAt]) - real_of(a[river_gate])) * real_of(o[riverlight_ticks]), 0.0f, float(a[river_samples] - 1u));
}

template <typename A_>
static river_Four riverflood_water(A_ a, float u, float v, float slot) {
    float x = riverflood_cellOf(a, u);
    float y = riverflood_cellOf(a, v);
    if (x < 0.0f || y < 0.0f || x >= 1.0f || y >= 1.0f) {
        return river_Four{0.0f, 0.0f, 0.0f, 0.0f};
    }
    return riverflood_observe(a, x, y, slot);
}

template <typename A_>
static river_Two riverrapids_layer(A_ a, uint k, float x, float y) {
    uint nx = a[river_patchColumns];
    uint i = uint(x);
    uint j = uint(y);
    float fx = x - float(i);
    float fy = y - float(j);
    uint base = a[river_wavesAt] + k / 2u * nx * a[river_patchRows] + j * nx + i;
    uint shift = k % 2u * 32u;
    float h = 0.0f;
    float air = 0.0f;
    for (uint t = 0u; t < 4u; t++) {
        uint at = base + (t & 1u);
        float share = 1.0f - fx;
        if ((t & 1u) == 1u) {
            share = fx;
        }
        if (t >= 2u) {
            at = at + nx;
            share = share * fy;
        } else {
            share = share * (1.0f - fy);
        }
        if (share > 0.0f) {
            uint w = river_packed(a, at)[k % 2u];
            h = h + share * river_ofHalf(w & 0xffffu);
            air = air + share * river_ofHalf((w >> 16u) & 0xffffu);
        }
    }
    return river_Two{h, air};
}

template <typename A_>
far_call static riverrapids_Swell riverrapids_swell(A_ a, float u, float v, float slot) {
    if (a[river_patchColumns] == 0u) {
        return riverrapids_Swell{0.0f, 0.0f, 0.0f};
    }
    uint nx = a[river_patchColumns];
    uint ny = a[river_patchRows];
    river_Two p = river_chartPoint(a, u, v);
    float x = (p.x - real_of(a[river_patchX])) / real_of(a[river_patchStep]);
    float y = (p.y - real_of(a[river_patchY])) / real_of(a[river_patchStep]);
    float use = river_smooth(1.0f, 15.0f, num_min(num_min(x, float(nx) - x), num_min(y, float(ny) - y)));
    if (use <= 0.0f) {
        return riverrapids_Swell{0.0f, 0.0f, 0.0f};
    }
    uint last = a[river_patchSamples] - 1u;
    float tick = num_min(slot * real_of(a[river_patchRate]) / real_of(a[river_rate]), float(last));
    uint k = uint(tick);
    uint later = k + 1u;
    if (later > last) {
        later = last;
    }
    river_Two l = riverrapids_layer(a, k, x - 0.5f, y - 0.5f);
    river_Two r = riverrapids_layer(a, later, x - 0.5f, y - 0.5f);
    float f = river_fract(tick);
    return riverrapids_Swell{river_mix(l.x, r.x, f) * use, river_mix(l.y, r.y, f) * use, use};
}

template <typename A_>
far_call static float riverair_wick(A_ a, float u, float v, float transit, float slot) {
    float when = slot - transit;
    if (when < 0.0f) {
        return 0.0f;
    }
    river_Four from = river_sample(a, a[river_lightAt], u, v, 0.0f);
    river_Four q = riverflood_water(a, from.z, from.w, when);
    return river_smooth(0.06f, 0.88f, q.x);
}

template <typename A_, typename O_>
far_call static riverair_Wet riverair_top(A_ a, O_ o, river_Four m, float u, float v, float slot) {
    riverair_Wet w = riverair_Wet{m.x, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (m.y > 3.9f && m.z > 0.52f) {
        if ((m.w < 0.0f && m.y > 7.0f) && m.z > 3.7f) {
            w.z = num_max(w.z, 0.0f - m.w);
        }
        return w;
    }
    if (m.y <= 3.9f) {
        river_Four q = riverflood_water(a, u, v, slot);
        float h = num_max(0.0f, num_min(q.x, q.y - m.x));
        w.ink = river_smooth(0.019f, 0.278f, h);
        w.x = q.z;
        w.y = q.w;
        float meniscus = 0.045f * num_exp(0.0f - num_max(0.0f, 0.0f - m.y - 0.18f) * 2.4f);
        if (h > 0.038f) {
            riverrapids_Swell s = riverrapids_swell(a, u, v, slot);
            w.wave = s.x;
            w.foam = s.y;
            w.use = s.z;
        }
        w.z = river_mix(m.x, num_max(m.x, q.y + meniscus + w.wave * river_smooth(0.038f, 0.36f, h)), w.ink);
    }
    if (m.z < 0.52f && m.y > -0.5f) {
        float arrival = 0.0f;
        if (m.y > 1.65f) {
            arrival = riverair_wick(a, u, v, m.w * real_of(o[riverlight_ticks]), slot);
        } else {
            river_Four q = riverflood_water(a, u, v, slot);
            arrival = river_smooth(0.03f, 0.54f, q.x);
        }
        float spirit = 1.0f - river_smooth(7.4f, 23.7f, m.x);
        float ink = arrival * (1.0f - river_smooth(-0.48f, 0.31f, m.z)) * (0.45f + 0.55f * spirit);
        w.z = num_max(w.z, m.x + 0.95f * ink * river_smooth(-0.5f, 1.93f, m.y));
        w.ink = num_max(w.ink, ink);
    }
    return w;
}

template <typename A_, typename O_>
static float riverview_topAt(A_ a, O_ o, float x, float y, float z, float slot) {
    river_Two p = river_chartUv(a, x, y);
    river_Four m = river_sample(a, a[river_bedAt], p.x, p.y, 0.0f);
    if ((m.w >= 0.0f && m.y >= 4.0f) && m.z >= 0.55f) {
        return m.x;
    }
    if (z > 14.0f && m.y < 4.0f) {
        return num_max(m.x, 5.0f);
    }
    riverair_Wet w = riverair_top(a, o, m, p.x, p.y, slot);
    return w.z;
}

template <typename A_, typename S_>
far_call static void riverstone_loose(A_ a, S_ s, uint i, uint j, float pitch, float support, float3 x, float3 ray_) {
    riverstone_shard(s, i, j, pitch);
    riverstone_cleave(s, x, ray_, support, true);
    riverstone_keep(s, x.z, real_of(s[riverstone_wide]));
}

template <typename A_, typename S_>
static void riverstone_trace(A_ a, S_ s, float3 x, float sx, float sy, float ceiling) {
    uint cover = a[river_coverAt];
    uint n = a[cover];
    float3 ray_ = float3(sx, sy, 1.0f);
    s[riverstone_hitZ] = word_of(x.z);
    for (uint k = 1u; k < 6u; k++) {
        s[riverstone_hitZ + k] = 0u;
    }
    float px = x.x / riverstone_chipPitch;
    float py = x.y / riverstone_chipPitch;
    float ci = num_floor(px);
    float cj = num_floor(py);
    float stepX = riverstone_chipPitch / num_max(num_abs(sx), 1e-06f);
    float stepY = riverstone_chipPitch / num_max(num_abs(sy), 1e-06f);
    float goX = -1.0f;
    float goY = -1.0f;
    float nextX = stepX * (px - ci);
    float nextY = stepY * (py - cj);
    if (sx >= 0.0f) {
        goX = 1.0f;
        nextX = stepX * (1.0f - (px - ci));
    }
    if (sy >= 0.0f) {
        goY = 1.0f;
        nextY = stepY * (1.0f - (py - cj));
    }
    float lastX = -10000.0f;
    float lastY = -10000.0f;
    uint bin = 0u;
    float bottom = x.z;
    uint k = 0u;
    while (k < 256u && bottom < ceiling) {
        k = k + 1u;
        river_Two at = river_chartUv(a, (ci + 0.5f) * riverstone_chipPitch, (cj + 0.5f) * riverstone_chipPitch);
        if (at.x < 0.0f || at.y < 0.0f || at.x >= 1.0f || at.y >= 1.0f) {
            return;
        }
        uint w = a[cover + 2u] + (uint(at.y * float(n)) * n + uint(at.x * float(n))) * 4u;
        uint tile = uint(real_of(a[w + 3u]));
        if ((tile != bin) && tile > 0u) {
            bin = tile;
            riverstone_boulders(a, s, bin - 1u, x, ray_);
        }
        float top = x.z + num_min(nextX, nextY);
        float small = real_of(a[w + 2u]);
        if (small >= bottom - 3.3f && small <= top + 1.34f) {
            riverstone_loose(a, s, river_whole(ci), river_whole(cj), riverstone_chipPitch, small, x, ray_);
        }
        float bigX = num_floor(ci * 0.5f);
        float bigY = num_floor(cj * 0.5f);
        float big = real_of(a[w + 1u]);
        if (((bigX != lastX) || (bigY != lastY)) && big >= bottom - 6.6f) {
            riverstone_loose(a, s, river_whole(bigX), river_whole(bigY), 2.0f * riverstone_chipPitch, big, x, ray_);
            lastX = bigX;
            lastY = bigY;
        }
        if (nextX < nextY) {
            ci = ci + goX;
            nextX = nextX + stepX;
        } else {
            cj = cj + goY;
            nextY = nextY + stepY;
        }
        bottom = top;
    }
}

static float riverlight_billow(float x, float y, float z) {
    float k = num_floor(z);
    float f = z - k;
    float p = river_noise(x + k * 71.0f, y + k * 173.0f);
    float q = river_noise(x + (k + 1.0f) * 71.0f, y + (k + 1.0f) * 173.0f);
    return river_mix(p, q, f * f * (3.0f - 2.0f * f));
}

template <typename O_>
static float riverlight_skyOpen(O_ o, float x, float y, float z) {
    float qx = x - z * (riverlight_sunX / riverlight_sunZ);
    float qy = y - z * (riverlight_sunY / riverlight_sunZ);
    float n = 1.0f / sqrt(riverlight_sunX * riverlight_sunX + riverlight_sunY * riverlight_sunY);
    float ax = riverlight_sunX * n;
    float ay = riverlight_sunY * n;
    float sum = 0.0f;
    for (uint i = 0u, i_end = o[riverlight_breaks]; i < i_end; i++) {
        uint s = o[riverlight_breaksAt] + i * riverlight_breakWords;
        float gx = qx - real_of(o[s]);
        float gy = qy - real_of(o[s + 1u]);
        float far = (gx * ax + gy * ay) * real_of(o[s + 3u]);
        float side = (gy * ax - gx * ay + (real_of(o[s + 5u]) - real_of(o[riverlight_time])) * real_of(o[s + 4u])) * real_of(o[s + 2u]);
        float d = far * far + side * side;
        if (d < 7.0f) {
            sum = sum + real_of(o[s + 6u]) * num_exp(0.0f - d);
        }
    }
    return sum;
}

static float3 riverlight_sun() {
    return float3(riverlight_sunX, riverlight_sunY, riverlight_sunZ);
}

static float3 riverlight_carbonate(float x, float y, float z, float steep, float foot, float pores) {
    river_Two q = river_rot(x, y);
    float lens = 0.66f * river_noise(q.x * 0.0053f, q.y * 0.0097f) + 0.38f * river_noise(x * 0.0157f, y * 0.0157f) + 0.14f * river_noise(q.x * 0.0421f, q.y * 0.0421f);
    float seam = river_noise(0.17f * z + 0.82f * lens + 0.131f * river_noise(x * 0.065f, y * 0.065f), q.y * 0.008f);
    float silt = 0.28f * seam + 0.21f * pores + 0.55f * lens;
    float ochre = river_smooth(-0.02f, 0.88f, 0.45f * steep + 0.17f * foot + silt);
    float3 milk = vec_mix(float3(0.935f, 0.97f, 1.067f), float3(1.01f, 0.958f, 0.805f), river_smooth(-0.54f, 0.64f, lens + 0.29f * pores));
    return vec_mix(milk, float3(0.976f, 0.787f, 0.444f), 0.65f * ochre);
}

template <typename O_>
static float3 riverlight_key(O_ o) {
    return vec_mul(float3(5.83f, 3.44f, 1.61f), real_of(o[riverlight_sunlight]));
}

template <typename O_>
static float3 riverlight_dome(O_ o) {
    return vec_mul(float3(0.108f, 0.146f, 0.213f), real_of(o[riverlight_skylight]));
}

template <typename O_>
static float3 riverlight_daylight(O_ o, float3 n, float direct, float open, river_Four scatter, float wall, float steep) {
    float3 k = riverlight_key(o);
    float3 s = riverlight_dome(o);
    float opening = river_mix(0.78f * open * open + 0.22f, 1.0f - river_sat(scatter.z), 0.39f);
    float beam = river_mix(direct, scatter.w, 0.078f + 0.079f * wall);
    float3 primary = vec_mul(k, beam * (1.0f - 0.306f * wall));
    float rake = river_smooth(0.312f, 0.818f, vec_dot(n, riverlight_sun())) * river_smooth(0.112f, 0.612f, direct);
    float gold = river_sat(0.78f * rake + 0.22f * steep * rake + 0.29f * river_smooth(0.3f, 0.59f, scatter.w));
    primary = vec_scale(primary, vec_mix(float3(0.943f, 0.984f, 1.054f), float3(1.145f, 1.022f, 0.579f), gold));
    float3 warm = vec_scale(vec_mul(k, scatter.x), float3(0.558f, 0.445f, 0.367f));
    float3 cool = vec_scale(vec_mul(s, scatter.y), float3(0.537f, 0.543f, 0.561f));
    float3 bounced = vec_mul(vec_add(warm, cool), 1.0f - 0.118f * wall);
    return vec_add(vec_add(primary, vec_mul(s, opening * (1.0f - 0.099f * steep))), bounced);
}

static riveroptics_Boundary riveroptics_boundary(float cosine, float eta) {
    float ci = num_clamp(cosine, 0.0f, 1.0f);
    if (ci == 1.0f) {
        return riveroptics_Boundary{river_sq((eta - 1.0f) / (eta + 1.0f)), 1.0f};
    }
    if (eta == 1.0f) {
        return riveroptics_Boundary{0.0f, ci};
    }
    float e = eta * ci;
    float k = (1.0f - eta) * (1.0f + eta) + e * e;
    if (k <= 0.0f) {
        return riveroptics_Boundary{1.0f, 0.0f};
    }
    float ct = sqrt(num_min(1.0f, k));
    float s = (e - ct) / (e + ct);
    float p = (ci - eta * ct) / (ci + eta * ct);
    return riveroptics_Boundary{0.5f * (s * s + p * p), ct};
}

static float riveroptics_fresnel(float cosine, float eta) {
    riveroptics_Boundary b = riveroptics_boundary(cosine, eta);
    return b.reflects;
}

static float riveroptics_lobe(float nv, float nl, float nh, float alpha, float spread) {
    float a2 = alpha * alpha + spread;
    if (nv <= 0.0f || nl <= 0.0f || a2 <= 0.0f) {
        return 0.0f;
    }
    float h = num_clamp(nh, 0.0f, 1.0f);
    float d = 1.0f - h * h + a2 * h * h;
    float gv = sqrt(a2 + (1.0f - a2) * nv * nv);
    float gl = sqrt(a2 + (1.0f - a2) * nl * nl);
    return 0.5f * a2 / (num_pi() * d * d) / (nl * gv + nv * gl);
}

template <typename O_>
far_call static float3 riveroptics_cleavage(O_ o, float x, float y, float3 n, float3 view, float grain, float lit, float crown, float crystal, float px) {
    river_Two r = river_rot(x, y);
    river_Two c = river_pairNoise(r.x * 0.29f + 0.13f * grain, r.y * 0.29f + 0.13f * grain);
    float3 face = vec_unit(float3(n.x + c.x * 0.16f, n.y + c.y * 0.16f, n.z));
    float3 h = vec_unit(vec_add(view, riverlight_sun()));
    float root = sqrt(0.042f);
    float shine = riveroptics_fresnel(river_sat(vec_dot(view, h)), (1.0f - root) / (1.0f + root));
    float flash = lit * shine * riveroptics_lobe(river_sat(vec_dot(view, face)), river_sat(vec_dot(riverlight_sun(), face)), river_sat(vec_dot(h, face)), river_mix(0.184f, 0.051f, crystal), 0.011f * px * px) * (0.291f + 1.05f * crystal);
    float sugar = crystal * crystal * (0.28f + 0.72f * crown);
    float rim = (0.081f + 0.37f * crystal + 2.15f * sugar) * crown;
    float3 pale = vec_mul(float3(1.0f, 0.863f, 0.687f), real_of(o[riverlight_sunlight]) * lit * (4.63f * rim + 1.23f * sugar));
    return vec_add(vec_mul(riverlight_key(o), num_min(3.6f, flash)), pale);
}

static float riveroptics_linebreak(float x, float y, float h, float up) {
    float strata = h * 0.372f + 0.21f * river_noise(x * 0.173f, y * 0.173f) + 0.62f * river_noise(x * 0.043f, y * 0.043f);
    float trace = river_noise(strata, y * 0.061f) + river_noise(strata * 0.734f, x * 0.041f);
    river_Two r = river_rot(x, y);
    float joint = river_noise(r.x * 0.207f + h * 0.015f, r.y * 0.207f + h * 0.015f) + 0.181f * river_noise(x * 0.61f, y * 0.61f);
    float dry = river_smooth(0.14f, 0.69f, 0.43f * river_noise(x * 0.134f, y * 0.134f) + river_noise(x * 0.056f, y * 0.056f));
    return num_max(river_bell(joint * 11.7f), river_bell(trace * 7.11f)) * (0.18f + 0.82f * dry) * (1.0f - up * 0.6f);
}

template <typename A_>
static river_Four riveroptics_bedOf(A_ a, float u, float v) {
    return river_sample(a, a[river_bedAt], u, v, 0.0f);
}

template <typename A_, typename O_>
far_call static riveroptics_Damp riveroptics_contact(A_ a, O_ o, float u, float v, river_Four m, float slot) {
    float stain = 0.0f;
    float spill = 0.0f;
    if (m.y < 10.0f) {
        uint ground = a[river_bedAt];
        float e = 1.0f / float(a[ground]);
        float ox = river_channel(a, ground, 1u, u + e, v, 0.0f) - river_channel(a, ground, 1u, u - e, v, 0.0f);
        float oy = river_channel(a, ground, 1u, u, v + e, 0.0f) - river_channel(a, ground, 1u, u, v - e, 0.0f);
        float n = num_max(0.0f, m.y + 3.8f) / real_of(a[river_mapSize]) / sqrt(ox * ox + oy * oy + 0.01f);
        float fps = real_of(a[river_rate]);
        river_Two p = river_chartPoint(a, u, v);
        river_Two r = river_rot(p.x, p.y);
        float pores = 0.41f * river_noise(p.x * 0.351f, p.y * 0.351f) + 0.23f * river_noise(r.x * 1.24f, r.y * 1.24f);
        for (uint i = 0u; i < 4u; i++) {
            float age = 0.0f;
            if (i == 1u) {
                age = 0.125f;
            }
            if (i == 2u) {
                age = 0.48f;
            }
            if (i == 3u) {
                age = 1.17f;
            }
            float when = slot - age * fps;
            if (when >= 0.0f) {
                river_Four q = riverflood_water(a, u - ox * n, v - oy * n, when);
                float soaked = river_smooth(0.031f, 0.74f, q.x);
                float rise = 0.113f + sqrt(age) * (0.63f + pores * 0.71f);
                float gap = m.x - q.y;
                stain = num_max(stain, soaked * (1.0f - river_smooth(-0.16f, 0.38f, gap - rise + pores * 0.57f)) * (1.0f - 0.173f * age));
                if (i == 0u) {
                    spill = soaked * num_exp(-0.31f * num_max(0.0f, gap));
                }
            }
        }
    }
    if (m.z < 1.8f && m.y > 1.65f) {
        float ink = riverair_wick(a, u, v, m.w * real_of(o[riverlight_ticks]), slot);
        stain = num_max(stain, 0.81f * ink * (1.0f - river_smooth(-0.4f, 1.37f, m.z)));
    }
    return riveroptics_Damp{stain, spill};
}

static float3 riveroptics_grey(float x) {
    return float3(x, x, x);
}

template <typename A_, typename O_, typename S_>
static float3 riveroptics_stone(A_ a, O_ o, S_ s, float x, float y, float3 view, float slot) {
    uint ground = a[river_bedAt];
    uint cover = a[river_coverAt];
    float z = real_of(s[riverstone_hitZ]);
    float size = real_of(s[riverstone_hitSize]);
    float shade = real_of(s[riverstone_hitTint]);
    float3 up = vec_load(s, riverstone_hitN);
    river_Two at = river_chartUv(a, x, y);
    river_Four near = river_sample(a, a[river_lightAt], at.x, at.y, 0.7f);
    river_Four scatter = river_sample(a, a[river_bounceAt], at.x, at.y, 0.0f);
    float toe = river_smooth(0.08f, 0.75f * size + 0.27f, z - river_height(a, ground, at.x, at.y, 0.0f));
    river_Two r = river_rot(x, y);
    float ux = r.x + z * 0.453f;
    float uy = r.y - z * 0.29f;
    float half_ = 0.53f * river_noise(ux * 0.36f, uy * 0.36f);
    float seam = river_noise(z * 1.78f + half_, x * 0.427f + half_);
    float grit = 0.49f * river_noise(ux * 1.97f, uy * 1.97f) + 0.69f * riverlight_billow(x * 1.31f, y * 1.31f, z * 1.31f);
    river_Two p = river_pairNoise(ux * 1.21f, uy * 1.21f);
    river_Two q = river_pairNoise(ux * 0.38f, uy * 0.38f);
    float3 n = vec_unit(float3(up.x + 0.16f * p.x + 0.217f * q.x + 0.19f * seam, up.y + 0.16f * p.y + 0.217f * q.y + 0.19f * grit, up.z + grit * 0.219f));
    float sunny = riverlight_visibility(a, cover, at.x, at.y, z + 0.102f) * riverlight_cloud(x, y, z) * (1.0f + riverlight_skyOpen(o, x, y, z));
    float lit = river_sat(vec_dot(n, riverlight_sun())) * sunny;
    float open = river_mix(near.y, 1.0f, 0.807f * toe);
    float3 chalk = riverlight_carbonate(x, y, z, 0.38f, 1.0f - toe, grit);
    float side = 1.0f - river_sat(n.z);
    float3 light = riverlight_daylight(o, n, lit, open, scatter, 0.36f * side, side);
    float exposed = river_smooth(2.2f, 6.51f, size);
    light = vec_add(light, vec_mul(riverlight_dome(o), (0.164f + 0.52f * toe) * open * exposed));
    float3 paint = vec_mul(vec_scale(chalk, light), (1.0f + 0.39f * shade + 0.136f * grit) * (0.573f + 0.36f * toe));
    paint = vec_add(paint, vec_mul(chalk, 0.146f * sunny * river_smooth(0.58f, 1.0f, toe) * (0.47f + 0.53f * n.z)));
    float footprint = real_of(o[riverlight_lensWidth]) / real_of(o[riverlight_pixelsX]);
    float3 spark = riveroptics_cleavage(o, x, y, n, view, grit, lit, river_sat(n.z), shade, footprint);
    float curd = river_noise(ux * 3.41f + 0.43f * grit, uy * 3.41f + 0.43f * grit);
    float rings = river_noise(0.93f * z + river_noise(x * 0.14f, y * 0.14f), x * 0.081f);
    r = river_rot(ux, uy);
    float vug = river_noise(r.x * 4.51f + 0.25f * curd, r.y * 4.51f + 0.25f * curd) + 0.55f * riverlight_billow(x * 3.37f, y * 3.37f, z * 3.37f);
    float layer = 2.11f * z + 0.326f * ux + 0.281f * uy + 0.39f * river_noise(ux * 0.173f, uy * 0.173f);
    float bands = river_noise(layer, ux * 0.173f) + 0.36f * river_noise(1.627f * layer, uy * 0.217f);
    float vein = river_bell(6.8f * (bands + 0.31f * seam - 0.18f));
    float salt = riverlight_billow(x * 3.71f + 0.31f * curd, y * 3.71f + 0.31f * curd, z * 3.71f + 0.31f * curd) + 0.47f * river_noise(ux * 6.21f, uy * 6.21f);
    float chips = river_smooth(0.38f, 0.89f, 0.64f * salt + 0.46f * vug + 0.27f * curd);
    float dark = 1.0f - 0.541f * river_smooth(0.437f, 0.93f, 0.71f * grit + 0.41f * curd + 0.27f * vug);
    float crack = riveroptics_linebreak(x, y, z, up.z);
    float pores = num_clamp(1.0f + 0.19f * rings + 0.213f * seam + 0.32f * vug + 0.459f * salt - 0.67f * chips, 0.24f, 1.98f);
    float fleck = (0.32f + 0.68f * river_sat(n.z)) * (0.47f * open + 0.52f * lit) * (0.232f * vein + 0.142f * river_smooth(0.34f, 0.782f, bands) + 0.83f * chips) * (0.38f + 0.62f * exposed);
    paint = vec_mul(vec_add(paint, vec_mul(chalk, fleck)), pores * dark * (1.0f - 0.547f * crack) * (1.0f - 0.41f * num_max(0.0f, 0.0f - bands)));
    paint = vec_add(paint, vec_mul(spark, 0.53f + 0.38f * curd));
    river_Four m = riveroptics_bedOf(a, at.x, at.y);
    if (m.y < 9.0f) {
        m.x = z;
        riveroptics_Damp wet = riveroptics_contact(a, o, at.x, at.y, m, slot);
        float stain = wet.stain;
        if (m.y < 0.0f) {
            float far = (0.83f * size + 1.8f) / real_of(a[river_mapSize]);
            for (uint i = 0u; i < 4u; i++) {
                float step = far;
                if ((i & 1u) == 1u) {
                    step = 0.0f - far;
                }
                float du = step;
                float dv = 0.0f;
                if (i >= 2u) {
                    du = 0.0f;
                    dv = step;
                }
                river_Four w = riverflood_water(a, at.x + du, at.y + dv, slot);
                stain = num_max(stain, river_smooth(0.19f, 1.8f, w.x) * river_smooth(-2.17f, 0.1f, w.y - z + 0.32f * grit));
            }
        }
        float film = stain * stain * (0.73f + 0.47f * curd);
        paint = vec_scale(paint, vec_mix(riveroptics_grey(1.0f), float3(0.271f, 0.153f, 0.112f), stain));
        float h = river_sat(vec_dot(n, vec_unit(vec_add(view, riverlight_sun()))));
        float sheen = 0.0f;
        if (h > 0.0f) {
            sheen = num_exp(173.0f * num_log(h));
        }
        float gloss = riveroptics_fresnel(vec_dot(n, view), real_of(o[riverlight_eta]));
        paint = vec_add(paint, vec_mul(vec_add(vec_mul(riverlight_dome(o), gloss * 0.78f), vec_mul(riverlight_key(o), sheen * sunny * 0.66f)), film));
        paint = vec_add(paint, vec_mul(riverlight_key(o), stain * lit * river_bell((1.0f - h) / 0.043f) * (1.32f + 0.64f * curd)));
    }
    return paint;
}

static uint riverair_cellOf(float x) {
    return river_whole(x);
}

template <typename A_>
far_call static float riverflood_foam(A_ a, float u, float v, float slot) {
    float x = u * float(a[river_cells]) - 0.5f;
    float y = v * float(a[river_lines]) - 0.5f;
    uint last = a[river_samples] - 1u;
    uint k = uint(slot);
    if (k >= last) {
        return riverflood_airNear(a, last, x, y);
    }
    float f = 0.0f;
    if (slot > 0.0f) {
        f = slot - float(k);
    }
    float p = riverflood_airNear(a, k, x, y);
    if (f == 0.0f) {
        return p;
    }
    return river_mix(p, riverflood_airNear(a, k + 1u, x, y), f);
}

static float riverair_hold(float x) {
    return num_clamp(x, -1.0f, 1.0f);
}

template <typename A_>
static float riverlight_mistLight(A_ a, uint plane, float u, float v, float z) {
    float size = real_of(a[river_mapSize]);
    float t = 5.0f;
    float seen = 1.0f;
    for (uint i = 0u; i < 7u; i++) {
        float soft = 0.102f * t + 1.0f;
        float h = river_height(a, plane, u + riverlight_sunX * (t / size), v + riverlight_sunY * (t / size), num_log2(soft * float(a[plane]) / size));
        seen = num_min(seen, river_smooth(0.0f - soft, soft, z + riverlight_sunZ * t - h));
        t = t * 1.82f;
    }
    return seen;
}

template <typename A_, typename O_>
far_call static float3 riverair_spray(A_ a, O_ o, float3 paint, float3 p, float3 eye, float slot) {
    float px = real_of(o[riverlight_lensWidth]) / real_of(o[riverlight_pixelsX]);
    float close = 1.0f - river_smooth(333.0f, 751.0f, real_of(o[riverlight_lensWidth]));
    if (p.z >= 10.0f || close <= 0.0f) {
        return paint;
    }
    uint cover = a[river_coverAt];
    float3 key = riverlight_key(o);
    float3 sky = vec_mul(riverlight_dome(o), 3.16f);
    float g = real_of(a[river_gravity]);
    float fps = real_of(a[river_rate]);
    float size = real_of(a[river_mapSize]);
    float pitch = 2.86f;
    float bx = p.x / pitch;
    float by = p.y / pitch;
    float ci = num_floor(bx);
    float cj = num_floor(by);
    float dx = pitch / num_max(num_abs(eye.x), 1e-06f);
    float dy = pitch / num_max(num_abs(eye.y), 1e-06f);
    float goX = -1.0f;
    float goY = -1.0f;
    float nextX = dx * (bx - ci);
    float nextY = dy * (by - cj);
    if (eye.x >= 0.0f) {
        goX = 1.0f;
        nextX = dx * (1.0f - (bx - ci));
    }
    if (eye.y >= 0.0f) {
        goY = 1.0f;
        nextY = dy * (1.0f - (by - cj));
    }
    float3 shine = float3(0.0f, 0.0f, 0.0f);
    float t0 = 0.0f;
    uint k = 0u;
    while (k < 21u && p.z + t0 * eye.z < 10.0f) {
        k = k + 1u;
        uint i = riverair_cellOf(ci);
        uint j = riverair_cellOf(cj);
        river_Four salt = river_lattice(i, j);
        float period = (1.34f + 0.21f * salt.x) * sqrt(8.0f * 2.58f / g);
        float age = slot / (fps * period) + salt.w;
        uint turn = river_whole(age);
        float flight = river_fract(age) * period;
        float from = slot - flight * fps;
        if (from > 0.0f) {
            river_Four aim = river_lattice(i + 783u * turn, j + 175u * turn);
            float rootX = (ci + 0.5f + 0.134f * aim.x) * pitch;
            float rootY = (cj + 0.5f + 0.134f * aim.y) * pitch;
            river_Two at = river_chartUv(a, rootX, rootY);
            riverrapids_Swell crest = riverrapids_swell(a, at.x, at.y, from);
            float air = crest.y + (1.0f - crest.z) * riverflood_foam(a, riverflood_cellOf(a, at.x), riverflood_cellOf(a, at.y), from);
            if (air > 0.093f) {
                river_Four q = riverflood_water(a, at.x, at.y, from);
                float z0 = q.y + crest.x;
                if ((p.z + t0 * eye.z < z0 + 2.7f && q.x > 0.16f) && z0 > river_height(a, cover, at.x, at.y, 0.0f)) {
                    float3 way = vec_unit(float3(q.z + 0.013f, q.w + 0.059f, 0.0f));
                    float ahead = 2.71f / size;
                    river_Four tail = riverflood_water(a, at.x + way.x * ahead, at.y + way.y * ahead, from);
                    float inv = 1.0f / sqrt(g * num_max(0.23f, q.x));
                    float slowing = ((q.z - tail.z) * way.x + (q.w - tail.w) * way.y) * inv;
                    float wall = river_smooth(-0.32f, 0.56f, river_height(a, cover, at.x + way.x * ahead, at.y + way.y * ahead, 1.31f) - z0);
                    float breaker = river_smooth(0.064f, 0.59f, slowing) + 0.55f * river_smooth(0.06f, 0.29f, crest.x);
                    float kick = river_smooth(0.093f, 0.433f, air) * river_smooth(0.316f, 1.15f, sqrt(q.z * q.z + q.w * q.w) * inv);
                    kick = kick * river_sat(breaker + 0.67f * wall);
                    if (kick > 0.026f) {
                        for (uint n = 0u; n < 4u; n++) {
                            river_Four r = river_lattice(i + 1397u * n + 189u * turn, j + 0xfffffe5fu * n + 113u * turn);
                            float apex = 0.18f + kick * (1.316f + 1.026f * r.w);
                            float w = flight * sqrt(g / (8.0f * apex));
                            if (w < 1.0f) {
                                float z = z0 + apex * 4.0f * w * (1.0f - w);
                                float3 d = float3(rootX + w * riverair_hold(way.x * (0.55f + 0.57f * r.x) + 0.85f * r.z) - p.x, rootY + w * riverair_hold(way.y * (0.55f + 0.57f * r.x) + 0.85f * r.y) - p.y, z - p.z);
                                float far = vec_dot(d, eye);
                                float radius = 0.027f + 0.069f * river_sq(0.54f + 0.46f * r.y);
                                float spread = radius * radius + 0.27f * px * px;
                                float3 off = vec_sub(d, vec_mul(eye, far));
                                float miss = vec_dot(off, off);
                                if (far > 0.0f && miss <= 3.17f * spread) {
                                    float3 c = vec_add(p, vec_mul(eye, far));
                                    river_Two hit = river_chartUv(a, c.x, c.y);
                                    river_Four bath = riverflood_water(a, hit.x, hit.y, slot);
                                    riverrapids_Swell s = riverrapids_swell(a, hit.x, hit.y, slot);
                                    if (c.z >= num_max(river_height(a, cover, hit.x, hit.y, 0.0f), bath.y + s.x)) {
                                        float shown = river_smooth(0.0f, 0.063f, w) * (1.0f - river_smooth(0.86f, 1.0f, w));
                                        float beam = riverlight_mistLight(a, cover, hit.x, hit.y, c.z) * riverlight_cloud(c.x, c.y, c.z) * (1.0f + riverlight_skyOpen(o, c.x, c.y, c.z));
                                        float area = shown * kick * num_exp(0.0f - miss / spread) * radius * radius / spread;
                                        shine = vec_add(shine, vec_mul(vec_add(sky, vec_mul(key, beam * (1.43f + 2.72f * r.x * r.x))), area));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        t0 = num_min(nextX, nextY);
        if (nextX < nextY) {
            ci = ci + goX;
            nextX = nextX + dx;
        } else {
            cj = cj + goY;
            nextY = nextY + dy;
        }
    }
    return vec_add(paint, vec_mul(shine, 0.76f * close));
}

template <typename A_, typename O_>
far_call static float3 riverair_mist(A_ a, O_ o, float3 scene, float3 p, float3 view, float far, float slot, float jitter) {
    float amount = real_of(o[riverlight_mist]);
    if (amount <= 0.0f) {
        return scene;
    }
    float3 sky = riverlight_dome(o);
    float3 key = riverlight_key(o);
    float fps = real_of(a[river_rate]);
    float time = real_of(o[riverlight_time]);
    float3 paint = scene;
    float breeze = 0.0f - vec_dot(view, riverlight_sun());
    float phase = 0.73f * num_pow(num_max(0.2f, 1.25f - breeze), -1.5f);
    float slant = 1.0f - river_smooth(0.51f, 0.927f, view.z);
    float first = 1000000.0f;
    float last = -1000000.0f;
    float rx = view.x / view.z;
    float ry = view.y / view.z;
    float sx = rx - riverair_windX * 0.0174f;
    float sy = ry - riverair_windY * 0.0174f;
    float bx = p.x - p.z * rx;
    float by = p.y - p.z * ry;
    float det = num_max(1e-06f, sx * sx + sy * sy);
    for (uint k = 0u, k_end = o[riverlight_vents]; k < k_end; k++) {
        uint s = o[riverlight_ventsAt] + riverlight_ventWords * k;
        float gx = real_of(o[s]) - bx;
        float gy = real_of(o[s + 1u]) - by;
        float mid = (gx * sx + gy * sy) / det;
        float dx = gx - mid * sx;
        float dy = gy - mid * sy;
        float q = river_sq(2.2f / real_of(o[s + 2u]) + 73.0f) - dx * dx - dy * dy;
        if (q > 0.0f) {
            first = num_min(first, mid - sqrt(q / det));
            last = num_max(last, mid + sqrt(q / det));
        }
    }
    if (last > num_max(0.0f, p.z) && first < 136.0f) {
        float bottom = num_max(num_max(0.0f, p.z), first);
        float upper = num_min(num_min(last, 124.0f), slot / (fps * 0.0174f));
        uint taps = uint(num_clamp(num_ceil((upper - bottom) / (0.718f + view.z * 2.08f)), 1.0f, 81.0f));
        float stride = (upper - bottom) / float(taps);
        uint j = 0u;
        while (j < taps && stride > 0.0f) {
            float z = bottom + (float(j) + jitter) * stride;
            float late = z * 0.0174f;
            j = j + 1u;
            if (slot <= fps * late) {
                j = taps;
            } else {
                float x = bx + z * rx;
                float y = by + z * ry;
                float fromX = x - riverair_windX * late;
                float fromY = y - riverair_windY * late;
                float ax = x - riverair_windX * time;
                float ay = y - riverair_windY * time;
                float az = z - 24.0f * time;
                float updraft = riverlight_billow(ax * 0.011f, ay * 0.016f, az * 0.0072f);
                float drift = riverlight_billow(ax * 0.014f - 7.0f + 0.51f * updraft, ay * 0.011f + 18.0f + 0.51f * updraft, az * 0.018f + 31.0f + 0.51f * updraft);
                float tx = ax + drift * 26.0f;
                float ty = ay - updraft * 33.0f;
                float tz = az + 0.63f * drift * 34.0f;
                float fold = riverlight_billow(tx * 0.089f + 0.64f * drift, ty * 0.076f + 0.64f * drift, tz * 0.054f + 0.64f * drift);
                float reach = num_min(35.0f, 0.74f * z);
                float footX = fromX + (drift + 0.33f * fold) * reach;
                float footY = fromY + (0.33f * fold - updraft) * reach;
                float source = 0.0f;
                for (uint k = 0u, k_end = o[riverlight_vents]; k < k_end; k++) {
                    uint s = o[riverlight_ventsAt] + riverlight_ventWords * k;
                    float width = real_of(o[s + 2u]);
                    float open = 1.0f / (1.0f + 0.248f * z * width);
                    float ox = (footX - real_of(o[s])) * width * open;
                    float oy = (footY - real_of(o[s + 1u])) * width * open;
                    float r = ox * ox + oy * oy;
                    if (r <= 5.29f) {
                        river_Two at = river_chartUv(a, real_of(o[s]), real_of(o[s + 1u]));
                        river_Four q = riverflood_water(a, at.x, at.y, slot - fps * late);
                        source = source + real_of(o[s + 3u]) * num_exp(0.0f - r - real_of(o[s + 4u]) * num_max(0.0f, z - 3.0f)) * open * river_smooth(0.09f, 2.41f, q.x);
                    }
                }
                if (z < 29.0f && slant > 0.0f) {
                    river_Two at = river_chartUv(a, fromX + drift * z * 0.436f, fromY - updraft * z * 0.436f);
                    river_Four q = riverflood_water(a, at.x, at.y, slot - fps * late);
                    source = source + 0.038f * river_smooth(0.384f, 3.84f, q.x) * num_exp(-0.181f * z);
                }
                if (source >= 0.002f) {
                    float gauze = riverlight_billow(tx * 0.149f + fold * 0.921f, ty * 0.163f + fold * 0.921f, tz * 0.071f + fold * 0.921f);
                    float fray = riverlight_billow(tx * 0.154f + gauze, ty * 0.154f + fold, tz * 0.154f + drift);
                    float t = 0.29f * updraft + 0.29f * drift + 0.674f * fold + 0.487f * gauze + 0.326f * fray;
                    float tuft = river_smooth(-0.33f, 0.81f, t);
                    float fringe = river_bell((t - 0.36f) * 6.2f);
                    float plume = (0.089f + 1.84f * tuft * tuft * tuft + 0.416f * fringe) * source;
                    float density = plume * river_smooth(-1.5f, 3.1f, z);
                    float tau = 0.0059f * amount * density * stride / view.z * (0.136f + 0.864f * slant);
                    river_Two at = river_chartUv(a, x, y);
                    float beam = riverlight_mistLight(a, a[river_bedAt], at.x, at.y, z) * riverlight_cloud(x, y, z) * (1.0f + riverlight_skyOpen(o, x, y, z));
                    float shine = phase * beam * (1.13f + 0.68f * fringe) * num_exp(-0.379f * plume);
                    float3 glow = vec_add(vec_mul(sky, 1.36f), vec_mul(vec_scale(key, float3(0.61f, 0.698f, 0.827f)), shine));
                    paint = vec_mix(paint, glow, 1.0f - num_exp(0.0f - tau));
                }
            }
        }
    }
    float haze = amount * (2.8e-05f + 0.000186f * slant) * num_max(0.0f, far - 62.0f);
    return vec_mix(paint, vec_add(vec_mul(sky, 1.641f), vec_mul(key, 0.094f)), 1.0f - num_exp(0.0f - haze));
}

template <typename A_, typename O_>
far_call static float3 riveroptics_mineral(A_ a, O_ o, float x, float y, river_Four m, float sunny, float open, float3 view, float u, float v, float lod, riveroptics_Damp wet, river_Four scatter) {
    uint ground = a[river_bedAt];
    float px = river_texel(a, ground);
    river_Two q = river_rot(x, y);
    float fleck = river_noise(x * 1.54f, y * 1.54f);
    float crumb = river_noise(q.x * 0.73f, q.y * 0.73f);
    float rust = 0.51f * river_noise(x * 0.077f, y * 0.077f) + 0.43f * river_noise(q.x * 0.196f, q.y * 0.196f);
    float3 n = river_normal(a, ground, u, v, px, 1.6f, lod);
    float3 major = river_normal(a, ground, u, v, px, 3.1f, 2.0f);
    float wall = 1.0f - river_smooth(0.42f, 0.998f, n.z);
    float steep = 1.0f - river_smooth(0.47f, 0.98f, major.z);
    float side = num_abs(major.x);
    float pores = river_mix(river_noise(x * 1.39f, -1.39f * m.x), river_noise(y * 1.39f, m.x * 1.39f), side);
    river_Two p = river_rot(x, 0.0f - m.x);
    river_Two r = river_rot(y, m.x);
    float rock = river_mix(river_noise(p.x * 0.57f, p.y * 0.57f), river_noise(r.x * 0.57f, r.y * 0.57f), side);
    float grit = 0.48f * pores + 0.59f * rock + 0.21f * crumb;
    float grains = 0.18f * rust + 0.142f * crumb + 0.12f * fleck;
    float dust = 0.27f * river_noise(x * 0.331f, y * 0.331f) + 0.27f * river_noise(q.x * 0.193f, q.y * 0.193f) + 0.28f * rust + 0.37f * crumb;
    float variation = 1.0f + 0.13f * river_noise(x * 0.016f, y * 0.016f) + 0.055f * river_noise(q.x * 0.063f, q.y * 0.063f);
    float strata = m.x * 0.843f + 0.63f * rust + 0.94f * river_noise(q.x * 0.032f, q.y * 0.032f);
    float lamina = river_noise(strata, q.y * 0.033f);
    float fissure = wall * river_smooth(0.19f, 0.86f, lamina + 0.23f * rock);
    float rim = river_smooth(0.11f, 0.7f, steep) * river_smooth(0.73f, 0.96f, n.z);
    float dirt = 1.0f - 0.72f * river_smooth(0.39f, 0.81f, 0.45f * fleck + 0.87f * dust + 0.4f * grit);
    float low = river_height(a, ground, u, v, num_log2(4.05f / px));
    float high = river_height(a, ground, u, v, num_log2(1.09f / px));
    float relief = num_clamp(0.33f * (m.x - low) + 0.31f * (m.x - high), -1.0f, 1.0f);
    float crown = river_smooth(0.17f, 0.77f, relief) * (0.5f + 0.5f * n.z);
    float foot = river_smooth(0.034f, 0.59f, 0.0f - relief);
    float crack = river_smooth(0.3f, 0.89f, grit + 0.16f * rust) * steep;
    float3 light = riverlight_daylight(o, major, sunny, open, scatter, wall, steep);
    float3 plaster = vec_scale(light, riverlight_carbonate(x, y, m.x, steep, foot, grit));
    float marl = 0.41f * river_noise(q.x * 0.412f, q.y * 0.412f) + 0.36f * river_noise(x * 0.264f, y * 0.264f) + 0.46f * river_noise(x * 1.21f, y * 1.21f);
    float thin = river_smooth(0.29f, 0.85f, marl + 0.26f * crumb);
    float shade = (0.923f + 0.264f * river_noise(x * 0.006f, y * 0.006f)) * variation * (1.0f + grains + 0.27f * dust + 0.436f * wall * grit);
    shade = shade * (1.0f - 0.51f * foot) * dirt * (1.0f - 0.16f * fissure + 0.24f * rim - 0.41f * crack - 0.52f * thin);
    float sparkle = river_smooth(-0.21f, 0.66f, 0.42f * rust + 0.52f * crumb + 0.49f * pores + 0.21f * grit);
    float footprint = real_of(o[riverlight_lensWidth]) / real_of(o[riverlight_pixelsX]);
    float erosion = riverrock_fracture(x, y);
    float ux = y + 0.136f * x;
    float uy = m.x - 0.121f * y;
    float vx = x - 0.073f * y;
    float vy = m.x + 0.173f * x;
    river_Two ru = river_rot(ux, uy);
    river_Two rv = river_rot(vx, vy);
    float axis = river_smooth(0.39f, 0.89f, side);
    float scab = river_mix(river_noise(vx * 1.18f, vy * 1.18f), river_noise(ux * 1.18f, uy * 1.18f), axis);
    float plate = river_noise(q.x * 0.774f + 0.43f * rust, q.y * 0.774f + 0.43f * rust);
    float section = river_mix(plate, scab, wall);
    float shell = river_mix(river_noise(rv.x * 2.79f, rv.y * 2.79f), river_noise(ru.x * 2.79f, ru.y * 2.79f), axis);
    float sieve = river_mix(river_noise(x * 2.39f, y * 2.39f), shell, wall);
    float vug = river_smooth(0.45f, 0.87f, 0.61f * section + 0.43f * sieve + 0.17f * grit + 0.12f * erosion);
    float dusting = river_noise(q.x * 4.81f + 0.37f * section, q.y * 4.81f + 0.37f * section) + 0.53f * river_noise(x * 6.59f, y * 6.59f);
    dusting = dusting + 0.51f * river_mix(river_noise(vx * 3.43f, vy * 3.43f), river_noise(ux * 3.43f, uy * 3.43f), axis);
    float fine = 1.0f - river_smooth(0.19f, 0.86f, footprint);
    float grain = 0.246f * section + 0.206f * sieve + fine * 0.284f * dusting;
    float collapse = river_smooth(0.17f, 0.65f, erosion + 0.31f * wall);
    float porosity = vug * (0.63f + 0.36f * collapse);
    shade = shade * num_max(0.24f, 1.0f + grain * (1.08f + 0.46f * wall)) * (1.0f - river_sat(porosity) * 0.828f);
    shade = shade * (1.0f - 0.519f * wall * river_smooth(0.42f, 0.96f, 0.81f * rock - 0.47f * scab + 0.53f * grit));
    plaster = vec_mul(plaster, shade);
    float salt = river_smooth(0.27f, 0.94f, section + 0.51f * sieve + 0.33f * dusting);
    float fresh = river_sat(0.081f + 0.62f * crown + 0.28f * wall + 0.27f * erosion);
    plaster = vec_add(plaster, vec_mul(riverlight_key(o), sunny * salt * salt * salt * fresh * (0.71f + 0.84f * fine)));
    plaster = vec_mul(plaster, 1.0f - 0.66f * riveroptics_linebreak(x, y, m.x, major.z) * wall);
    plaster = vec_add(plaster, riveroptics_cleavage(o, x, y, n, view, crumb, sunny, crown, sparkle, footprint));
    float3 dry = vec_mul(plaster, 1.029f * river_mix(0.46f, 1.0f, river_smooth(-3.5f, 6.8f, m.z)));
    float dye = wet.stain * (1.0f - river_smooth(0.2f, 3.2f, num_max(m.z, 0.0f) + 0.51f * rust + 0.52f * grit));
    float3 face = vec_unit(vec_add(n, vec_mul(major, 0.21f)));
    float spark = river_bell((1.0f - river_sat(vec_dot(face, vec_unit(vec_add(view, riverlight_sun()))))) / 0.027f);
    float3 cap = vec_add(vec_scale(dry, float3(0.316f, 0.161f, 0.081f)), vec_mul(riverlight_key(o), sunny * spark * 0.37f));
    dry = vec_scale(dry, vec_mix(riveroptics_grey(1.0f), float3(0.754f, 0.529f, 0.311f), wet.spill * (1.0f - dye) * 0.68f));
    return vec_mix(dry, cap, dye);
}

template <typename O_>
static river_Two riveroptics_chartShift(O_ o, float x, float y, float z) {
    float panX = real_of(o[riverlight_panX]);
    float panY = real_of(o[riverlight_panY]);
    bool still = true;
    for (uint i = 0u; i < 5u; i++) {
        if (real_of(o[riverlight_changes + i]) != 0.0f) {
            still = false;
        }
    }
    if (still) {
        return river_Two{panX, panY};
    }
    float deg = num_pi() / 180.0f;
    float bank = real_of(o[riverlight_changes + 4u]) * deg;
    float wide = real_of(o[riverlight_lensWidth]);
    float yaw = real_of(o[riverlight_azimuth]) * deg;
    float pitch = real_of(o[riverlight_elevation]) * deg;
    float long_ = real_of(o[riverlight_focal]);
    float rx = x - real_of(o[riverlight_lensX]);
    float ry = y - real_of(o[riverlight_lensY]);
    float cx = num_cos(yaw);
    float cy = num_cos(pitch);
    float sx = num_sin(yaw);
    float sy = num_sin(pitch);
    float ahead = sx * rx - cx * ry;
    float span = num_max(0.001f, wide + (ahead * cy - z * sy) / long_);
    float fx = (rx * cx + ry * sx) / span;
    float fy = (0.0f - ahead * sy - z * cy) / span;
    float c = num_cos(bank);
    float s = num_sin(bank);
    float gx = c * fx - s * fy;
    float gy = c * fy + s * fx;
    wide = wide + real_of(o[riverlight_changes]);
    yaw = yaw + real_of(o[riverlight_changes + 1u]) * deg;
    pitch = pitch + real_of(o[riverlight_changes + 2u]) * deg;
    long_ = long_ + real_of(o[riverlight_changes + 3u]);
    cx = num_cos(yaw);
    cy = num_cos(pitch);
    sx = num_sin(yaw);
    sy = num_sin(pitch);
    float far = wide * long_;
    float t = (far * sy - z) / num_max(0.001f, far * sy + cy * gy * wide);
    float h = far * cy * (t - 1.0f) - gy * wide * t * sy;
    return river_Two{panX + cx * t * gx * wide + sx * h - rx, panY + sx * t * gx * wide - cx * h - ry};
}

template <typename A_, typename O_>
static riveroptics_Footprint riveroptics_footprintAt(A_ a, O_ o, float x, float y, float vx, float vy, float z, float3 view) {
    float dt = real_of(o[riverlight_travel]) * real_of(o[riverlight_ticks]) / real_of(a[river_rate]);
    river_Two c = riveroptics_chartShift(o, x, y, z);
    float wide = real_of(o[riverlight_lensWidth]);
    float slant = num_max(0.08f, view.z);
    float stretch = num_max(0.25f, (num_sin(real_of(o[riverlight_elevation]) * num_pi() / 180.0f) - z / (wide * real_of(o[riverlight_focal]))) / slant);
    return riveroptics_Footprint{vx * dt - c.x, vy * dt - c.y, c.x, c.y, dt, wide * stretch / real_of(o[riverlight_pixelsX]), view.x / slant, view.y / slant};
}

static float riveroptics_anchor(uint stamp) {
    river_Four n = river_lattice(81u, stamp);
    return riverstone_signedCell(stamp) + 0.178f * n.w;
}

template <typename A_>
static river_Two riverflood_passage(A_ a, float u, float v, float sx, float sy, float slot, float count, float inv) {
    float ds = count / 10.0f;
    float dx = ds * inv;
    float px = u;
    float py = v;
    float s = slot;
    for (uint i = 0u; i < 10u; i++) {
        river_Two q = river_Two{sx, sy};
        if (i > 0u) {
            q = riverflood_carrier(a, px, py, s);
        }
        river_Two m = riverflood_carrier(a, px + 0.5f * dx * q.x, py + 0.5f * dx * q.y, s + 0.5f * ds);
        px = px + dx * m.x;
        py = py + dx * m.y;
        s = s + ds;
    }
    return river_Two{px, py};
}

template <typename A_, typename P_>
static void riveroptics_parcel(A_ a, float u, float v, float x, float y, float vx, float vy, float slot, P_ p) {
    float fps = real_of(a[river_rate]);
    float size = real_of(a[river_wetSize]);
    float phase = slot / (0.397f * fps);
    uint stamp = river_whole(phase);
    if (riveroptics_anchor(stamp) > phase) {
        stamp = (stamp + 0xffffffffu) & 0xffffffffu;
    } else if (riveroptics_anchor((stamp + 1u) & 0xffffffffu) <= phase) {
        stamp = (stamp + 1u) & 0xffffffffu;
    }
    uint ages[2u] = {};
    for (uint i = 0u; i < 2u; i++) {
        uint here = (stamp + i) & 0xffffffffu;
        float age = (phase - riveroptics_anchor(here)) * 0.397f * fps;
        ages[i] = word_of(age);
        river_Two q = riverflood_passage(a, u, v, vx, vy, slot, 0.0f - age, 1.0f / (fps * size));
        river_Four from = river_lattice(1967u, here);
        p[i * 2u] = word_of(x + size * (q.x - u) + 371.0f * from.x);
        p[i * 2u + 1u] = word_of(y + size * (q.y - v) + 371.0f * from.y);
        river_Two w = riverflood_carrier(a, q.x, q.y, slot - age);
        float n = 1.0f / sqrt(0.01f + w.x * w.x + w.y * w.y);
        p[4u + i * 2u] = word_of(w.x * n);
        p[5u + i * 2u] = word_of(w.y * n);
        p[8u + i] = word_of(age / fps);
    }
    float f = real_of(ages[0u]) / (real_of(ages[0u]) - real_of(ages[1u]));
    river_Two r = river_rot(x, y);
    float shift = 0.61f * river_noise(x * 0.0123f, y * 0.0123f) + 0.28f * river_noise(r.x * 0.0227f, r.y * 0.0227f);
    float w = river_smooth(0.0f, 1.0f, f + f * (1.0f - f) * shift);
    p[10u] = word_of(w);
    p[11u] = word_of(1.0f / sqrt(w * w + (1.0f - w) * (1.0f - w)));
}

static river_Two riveroptics_wrinkle(float x, float y, float ax, float ay) {
    river_Four h = river_lattice(river_whole(x), river_whole(y));
    float fx = river_fract(x);
    float fy = river_fract(y);
    float tx = fx * fx * (3.0f - 2.0f * fx);
    float ty = fy * fy * (3.0f - 2.0f * fy);
    float p = river_mix(h.x, h.y, tx);
    float q = river_mix(h.z, h.w, tx);
    float l = river_mix(h.x, h.z, ty);
    float r = river_mix(h.y, h.w, ty);
    return river_Two{river_mix(p, q, ty), 6.0f * fx * (1.0f - fx) * ax * (r - l) + 6.0f * fy * (1.0f - fy) * ay * (q - p)};
}

far_call static river_Four riveroptics_filaments(float x, float y, float ax, float ay, riveroptics_Footprint px) {
    river_Two c = river_rot(0.0f - ay, ax);
    river_Two d = river_rot(c.x, c.y);
    float w = num_max(num_abs(ax * px.sweepY - ay * px.sweepX), px.pixel * sqrt(1.0f + river_sq(ax * px.rakeY - ay * px.rakeX)));
    river_Two p = river_rot(x, y);
    river_Two s = river_rot(ax, ay);
    river_Two wide = river_Two{0.0f, 0.0f};
    river_Two thin = river_Two{0.0f, 0.0f};
    for (uint i = 0u; i < 11u; i++) {
        float t = float(i) - 5.0f;
        float weight = 1.0f - 0.71f * river_sq(t / 5.5f);
        float ox = 0.716f * s.x * t;
        float oy = 0.716f * s.y * t;
        river_Two n = riveroptics_wrinkle(p.x * 0.274f + ox, p.y * 0.274f + oy, c.x, c.y);
        wide = river_Two{wide.x + weight * n.x, wide.y + weight * n.y};
        river_Two r = river_rot(p.x * 0.691f + ox, p.y * 0.691f + oy);
        n = riveroptics_wrinkle(r.x, r.y, d.x, d.y);
        thin = river_Two{thin.x + weight * n.x, thin.y + weight * n.y};
    }
    float f = 0.289f * (1.0f - river_smooth(0.49f, 1.28f, w * 0.274f));
    float g = 0.289f * (1.0f - river_smooth(0.49f, 1.28f, w * 0.691f));
    return river_Four{wide.x * f, thin.x * g, wide.y * f, thin.y * g};
}

static riveroptics_Site riveroptics_siteOf(float x, float y, uint k) {
    float i = num_floor(x);
    float j = num_floor(y);
    float dx = x - i - float(k & 1u);
    float dy = y - j - float(k >> 1u);
    return riveroptics_Site{river_whole(i) + (k & 1u), river_whole(j) + (k >> 1u), dx, dy, river_sq(river_sat(1.0f - dx * dx - dy * dy))};
}

far_call static riveroptics_Facet riveroptics_wavelets(float x, float y, float age, float h, float g, riveroptics_Footprint px) {
    float spacing = 16.8f;
    river_Two q = river_rot(x, y);
    float sumX = 0.0f;
    float sumY = 0.0f;
    float energy = 0.0f;
    float lost = 0.0f;
    for (uint n = 0u; n < 4u; n++) {
        riveroptics_Site s = riveroptics_siteOf(q.x / spacing, q.y / spacing, n);
        river_Four r = river_lattice(s.i * 913u + s.j, s.j * 73u - s.i);
        float sx = spacing * (0.8f * s.x - 0.6f * s.y);
        float sy = spacing * (0.6f * s.x + 0.8f * s.y);
        float size = 1.0f / sqrt(r.x * r.x + r.y * r.y + 0.0001f);
        float dx = r.x * size;
        float dy = r.y * size;
        float k = 0.473f + 1.37f * river_sq(0.5f + 0.5f * r.z);
        float omega = sqrt(g * k * riverrapids_tanh(k * h));
        float ft = num_abs(k * (dx * px.sweepX + dy * px.sweepY) + px.seconds * omega);
        float fs = k * px.pixel * sqrt(1.0f + river_sq(dx * px.rakeX + dy * px.rakeY));
        float kept = 1.0f - river_smooth(0.95f, 2.17f, num_max(ft, fs));
        float c = s.weight * kept * num_cos(k * (dx * sx + dy * sy) - omega * age + 3.14159f * r.w);
        sumX = sumX + dx * c;
        sumY = sumY + dy * c;
        energy = energy + s.weight * s.weight;
        lost = lost + s.weight * s.weight * (1.0f - kept * kept);
    }
    float n = 1.0f / sqrt(energy);
    return riveroptics_Facet{sumX * n, sumY * n, 0.25f * lost / energy};
}

far_call static riveroptics_Facet riveroptics_dimples(float x, float y, riveroptics_Footprint px) {
    float scale = 4.913f;
    river_Two q = river_rot(x, y);
    float sumX = 0.0f;
    float sumY = 0.0f;
    float lost = 0.0f;
    float energy = 0.0f;
    for (uint n = 0u; n < 4u; n++) {
        riveroptics_Site s = riveroptics_siteOf(q.x / scale + 0.281f, q.y / scale + 0.281f, n);
        river_Four r = river_lattice(s.i * 871u, s.j * 113u);
        float ox = scale * (0.8f * s.x - 0.6f * s.y);
        float oy = scale * (0.6f * s.x + 0.8f * s.y);
        float size = 1.0f / sqrt(r.x * r.x + r.y * r.y + 0.0001f);
        float ax = r.x * size;
        float ay = r.y * size;
        float k = 2.117f + 1.148f * r.z;
        float ft = k * num_abs(ax * px.sweepX + ay * px.sweepY);
        float fs = px.pixel * k * sqrt(1.0f + river_sq(ax * px.rakeX + ay * px.rakeY));
        float kept = 1.0f - river_smooth(0.912f, 2.112f, num_max(ft, fs));
        float phase = k * (ax * ox + ay * oy) + 3.14159f * r.w;
        float c = s.weight * kept * (num_cos(phase) + 0.31f * kept * num_cos(0.61f * phase + 1.21f));
        sumX = sumX + ax * c;
        sumY = sumY + ay * c;
        energy = energy + s.weight * s.weight;
        lost = lost + s.weight * s.weight * (1.0f - kept * kept);
    }
    float n = 1.0f / sqrt(energy);
    return riveroptics_Facet{sumX * n, sumY * n, 0.27f * lost / energy};
}

template <typename A_>
far_call static riveroptics_Facet riveroptics_ripples(A_ a, float x, float y, float slot, float u, float v, float scale, float pin, riveroptics_Footprint px) {
    float pitch = (1.62f + 0.23f * pin) * scale;
    float size = real_of(a[river_wetSize]);
    float g = real_of(a[river_gravity]);
    river_Two q = river_rot(x, y);
    float sumX = 0.0f;
    float sumY = 0.0f;
    float lost = 0.0f;
    float energy = 0.0f;
    for (uint n = 0u; n < 4u; n++) {
        riveroptics_Site s = riveroptics_siteOf(q.x / pitch + 0.163f, q.y / pitch + 0.163f, n);
        river_Four r = river_lattice(s.i * 733u - s.j, s.j * 97u + s.i);
        float ox = pitch * (0.8f * s.x - 0.6f * s.y);
        float oy = pitch * (0.6f * s.x + 0.8f * s.y);
        river_Four w = riverflood_observe(a, u - ox / size, v - oy / size, slot);
        float pace = num_max(sqrt(w.z * w.z + w.w * w.w), 1.0f);
        float ax = w.z / pace;
        float ay = w.w / pace;
        float k = (2.92f + 1.81f * r.x) / scale;
        float drive = river_mix(-25.9f - 13.1f * r.z, -13.61f - 14.12f * r.z, pin);
        float along = (drive - sqrt(g * k * riverrapids_tanh(k * w.x))) / (k * pace);
        float side = sqrt(river_sat(1.0f - along * along));
        if (r.y < 0.0f) {
            side = 0.0f - side;
        }
        float ahead = num_clamp(along, -1.0f, 1.0f);
        float wx = k * (ahead * ax - side * ay);
        float wy = k * (ahead * ay + side * ax);
        float ft = num_abs(wx * px.cameraX + wy * px.cameraY - drive * px.seconds);
        float fs = px.pixel * sqrt(k * k + river_sq(wx * px.rakeX + wy * px.rakeY));
        float kept = (1.0f - river_smooth(0.962f, 2.49f, ft)) * (1.0f - river_smooth(1.163f, 2.73f, fs));
        float amplitude = s.weight * (1.0f - river_smooth(0.82f, 1.11f, num_abs(along)));
        float c = amplitude * kept * num_cos(wx * ox + wy * oy + 3.14159f * r.w - drive * (slot / real_of(a[river_rate])));
        sumX = sumX + wx / k * c;
        sumY = sumY + wy / k * c;
        lost = lost + amplitude * amplitude * (1.0f - kept * kept);
        energy = energy + s.weight * s.weight;
    }
    float n = 1.0f / sqrt(energy);
    return riveroptics_Facet{sumX * n, sumY * n, 0.25f * lost / energy};
}

static float3 riveroptics_reflect(float3 v, float3 n) {
    return vec_sub(v, vec_mul(n, 2.0f * vec_dot(v, n)));
}

static float riveroptics_skyBreak(float3 r, float3 center, float wide, float deep, float blur) {
    float3 axis = vec_unit(float3(0.0f - center.y, center.x, 0.0f));
    float3 across = vec_cross(axis, center);
    float3 d = vec_sub(r, center);
    float w = wide * wide + blur;
    float h = deep * deep + blur;
    float s = river_sq(vec_dot(d, axis)) / w + river_sq(vec_dot(d, across)) / h;
    return river_sat(vec_dot(r, center)) * wide * deep / sqrt(w * h) / river_sq(1.0f + s);
}

template <typename A_, typename O_>
far_call static float3 riveroptics_reflected(A_ a, O_ o, float u, float v, float z, float3 r, float3 sky, float rough) {
    uint cover = a[river_coverAt];
    float size = real_of(a[river_mapSize]);
    float last = 0.08f;
    float t = 0.51f;
    float3 sum = riveroptics_grey(0.0f);
    float through = 1.0f;
    uint i = 0u;
    while (i < 20u) {
        i = i + 1u;
        float cone = 0.089f + t * rough;
        float lod = num_max(0.0f, num_log2(cone * float(a[cover]) / size));
        float gap = river_height(a, cover, u + r.x * (t / size), v + r.y * (t / size), lod) - z - t * r.z;
        float hit = river_smooth(-0.31f * cone, 0.93f * cone, gap);
        if (hit > 0.0f) {
            float lo = last;
            float hi = t;
            for (uint j = 0u; j < 4u; j++) {
                float mid = (lo + hi) * 0.5f;
                if (river_height(a, cover, u + r.x * (mid / size), v + r.y * (mid / size), lod) > z + mid * r.z) {
                    hi = mid;
                } else {
                    lo = mid;
                }
            }
            float au = u + r.x * (hi / size);
            float av = v + r.y * (hi / size);
            float h = river_height(a, cover, au, av, lod);
            river_Four lum = river_sample(a, a[river_lightAt], au, av, lod);
            river_Two p = river_chartPoint(a, au, av);
            float sunny = lum.x * (1.0f + riverlight_skyOpen(o, p.x, p.y, h));
            float lip = river_smooth(0.08f, 1.37f, h - river_height(a, cover, au, av, lod + 1.9f));
            float3 stone = vec_add(vec_mul(riverlight_key(o), sunny * (0.53f + 0.89f * lip)), vec_mul(riverlight_dome(o), lum.y));
            stone = vec_add(stone, vec_mul(float3(2.3f, 1.94f, 1.61f), sunny * lip));
            stone = vec_scale(stone, vec_mix(float3(0.41f, 0.083f, 0.052f), riveroptics_grey(1.0f), river_smooth(0.5f, 5.3f, h)));
            sum = vec_add(sum, vec_mul(stone, through * hit));
            through = through * (1.0f - hit);
            if (through < 0.007f) {
                i = 20u;
            }
        }
        last = t;
        t = t * 1.341f + 0.34f;
    }
    return vec_add(sum, vec_mul(sky, through));
}

template <typename A_, typename O_>
static float3 riveroptics_bottom(A_ a, O_ o, float u, float v, float z, float3 view, float3 n, float h, float3 pigment, float density, float focusing, float grain) {
    uint ground = a[river_bedAt];
    uint cover = a[river_coverAt];
    float size = real_of(a[river_mapSize]);
    float eta = real_of(o[riverlight_eta]);
    float d = 0.0f - vec_dot(view, n);
    float k = 1.0f - eta * eta * (1.0f - d * d);
    float3 ray_ = riveroptics_grey(0.0f);
    if (k >= 0.0f) {
        ray_ = vec_sub(vec_mul(view, 0.0f - eta), vec_mul(n, eta * d + sqrt(k)));
    }
    float slope = num_max(0.32f, 0.0f - ray_.z);
    float sx = ray_.x / size;
    float sy = ray_.y / size;
    float lo = 0.0f;
    float hi = (h + 0.95f) / slope;
    float f0 = h;
    float f1 = z - slope * hi - river_height(a, cover, u + sx * hi, v + sy * hi, 0.0f);
    if (f1 > 0.0f) {
        hi = num_max(hi, (z + 10.0f) / slope);
        f1 = z - slope * hi - river_height(a, cover, u + sx * hi, v + sy * hi, 0.0f);
    }
    for (uint i = 0u; i < 5u; i++) {
        float t = 0.5f * (lo + hi);
        float f = z - slope * t - river_height(a, cover, u + sx * t, v + sy * t, 0.0f);
        if (f > 0.0f) {
            lo = t;
            f0 = f;
        } else {
            hi = t;
            f1 = f;
        }
    }
    float way = river_mix(lo, hi, river_sat(f0 / num_max(0.0001f, f0 - f1)));
    float au = u + sx * way;
    float av = v + sy * way;
    float px = river_texel(a, ground);
    float lod = num_max(0.0f, num_log2((grain + 0.035f * way) / px));
    river_Four rock = river_sample(a, ground, au, av, 0.0f);
    rock.z = num_min(rock.y, rock.z);
    river_Four ir = river_sample(a, a[river_lightAt], au, av, lod);
    river_Four scatter = river_sample(a, a[river_bounceAt], au, av, num_max(lod - 2.0f, 0.0f));
    river_Two p = river_chartPoint(a, au, av);
    float patch = riverlight_skyOpen(o, p.x, p.y, rock.x);
    float sunny = ir.x * (1.0f + patch);
    scatter.x = scatter.x * (1.0f + 0.48f * patch);
    scatter.w = scatter.w * (1.0f + 0.7f * patch);
    float3 ground3 = riveroptics_mineral(a, o, p.x, p.y, rock, sunny, ir.y, vec_mul(ray_, -1.0f), au, av, lod, riveroptics_Damp{0.0f, 0.0f}, scatter);
    riveroptics_Boundary b = riveroptics_boundary(riverlight_sunZ, eta);
    float optical = way * (1.0f + slope / b.cosine) * density;
    ground3 = vec_scale(ground3, float3(0.8f, 0.64f, 0.59f));
    float rise = river_height(a, cover, au, av, 0.0f) - rock.x;
    float3 cap = river_normal(a, cover, au, av, px, 1.55f, lod);
    river_Two r = river_rot(p.x, p.y);
    float freshet = river_noise(r.x * 0.91f, r.y * 0.91f) + 0.716f * river_noise(p.x * 1.77f, p.y * 1.77f);
    float opaque = river_smooth(0.23f, 1.44f, rise);
    float facing = river_sat(vec_dot(cap, riverlight_sun()));
    float3 wet = vec_add(vec_mul(riverlight_dome(o), 0.46f + 0.39f * cap.z), vec_mul(riverlight_key(o), (0.17f + 0.51f * sunny) * facing * facing));
    wet = vec_mul(wet, num_clamp(0.67f + 0.419f * freshet, 0.16f, 1.35f));
    ground3 = vec_mix(ground3, wet, opaque);
    float3 trans = float3(num_exp(-0.38f * optical), num_exp(-2.75f * optical), num_exp(-3.15f * optical));
    float deep = 0.0f - way * density;
    float3 back = float3(1.0f - num_exp(0.54f * deep), 1.0f - num_exp(2.15f * deep), 1.0f - num_exp(2.55f * deep));
    float3 body = vec_add(vec_mul(vec_scale(ground3, trans), focusing), vec_scale(pigment, back));
    float trapped = opaque * (1.0f - river_smooth(0.09f, 0.72f, way));
    return vec_mul(body, 1.0f - trapped * (0.87f - 0.069f * freshet));
}

static float riveroptics_sunFacet(float3 n, float3 view, float eta, float steep, float spread) {
    float3 h = vec_unit(vec_add(view, riverlight_sun()));
    float nv = vec_dot(n, view);
    float nl = vec_dot(n, riverlight_sun());
    if (num_min(nl, nv) < 0.004f) {
        return 0.0f;
    }
    return riveroptics_fresnel(vec_dot(view, h), eta) * nl * riveroptics_lobe(nv, nl, river_sat(vec_dot(n, h)), 0.0168f + 0.041f * steep, 1.13f * spread);
}

far_call static float3 riveroptics_raft(float x, float y, float px, float moved) {
    river_Two q = river_rot(x, y);
    river_Two n = river_pairNoise(q.x * 0.26f, q.y * 0.26f);
    float fx = x + 0.833f * n.x;
    float fy = y + 0.833f * n.y;
    river_Two r = river_rot(fx, fy);
    float cluster = river_noise(fx * 0.377f, fy * 0.377f) + 0.38f * river_noise(q.x * 0.671f, q.y * 0.671f);
    float vein = river_noise(r.x * 0.814f, r.y * 0.814f) + 0.46f * river_noise(x * 1.86f, y * 1.86f);
    float rim = river_bell((vein + 0.35f * cluster) * 6.7f);
    n = river_pairNoise(x * 0.71f, y * 0.71f);
    float pores = river_bell((riverrock_cup(r.x * 1.18f + 0.417f * n.x, r.y * 1.18f + 0.417f * n.y) + 0.075f) * 16.0f);
    float micro = river_noise(q.x * 2.63f, q.y * 2.63f) + 0.57f * river_noise(fx * 3.913f, fy * 3.913f);
    float shape = river_smooth(0.092f, 0.78f, cluster + 0.37f * vein + 0.29f * micro);
    float glint = (0.58f * pores + 0.51f * rim) * river_smooth(0.09f, 0.77f, micro);
    float d = num_max(px, 0.273f * moved);
    return float3(river_mix(0.24f, shape, 1.0f - river_smooth(0.35f, 1.47f, d * 0.8f)), river_mix(0.04f, glint, 1.0f - river_smooth(0.35f, 1.47f, d * 1.52f)), river_mix(0.046f, rim * pores, 1.0f - river_smooth(0.35f, 1.47f, d * 1.453f)));
}

template <typename A_, typename O_>
far_call static float3 riveroptics_liquid(A_ a, O_ o, float x, float y, river_Four m, river_Four ir, float u, float v, float z, float3 view, float slot, riverair_Wet wet) {
    uint ground = a[river_bedAt];
    uint cover = a[river_coverAt];
    float size = real_of(a[river_mapSize]);
    float span = real_of(a[river_wetSize]);
    float eta = real_of(o[riverlight_eta]);
    float texels = float(a[ground]);
    float h = num_max(0.003f, z - river_height(a, cover, u, v, 0.0f));
    float free = river_smooth(0.0f, 4.15f, h);
    float vein = river_smooth(0.34f, 2.16f, m.y);
    float vx = wet.x * (1.0f - vein);
    float vy = wet.y * (1.0f - vein);
    float pace = sqrt(vx * vx + vy * vy);
    float au = riverflood_cellOf(a, u);
    float av = riverflood_cellOf(a, v);
    float drive = (0.07f + 0.93f * river_smooth(2.0f, 47.0f, pace)) * (1.0f - vein);
    riveroptics_Footprint px = riveroptics_footprintAt(a, o, x, y, vx, vy, z, view);
    uint p[12u] = {};
    riveroptics_parcel(a, au, av, x, y, vx, vy, slot, p);
    float blend = real_of(p[10u]);
    float power = real_of(p[11u]);
    river_Four fa = riveroptics_filaments(real_of(p[0u]), real_of(p[1u]), real_of(p[4u]), real_of(p[5u]), px);
    river_Four fb = riveroptics_filaments(real_of(p[2u]), real_of(p[3u]), real_of(p[6u]), real_of(p[7u]), px);
    river_Four streak = river_mix4(fa, fb, blend);
    float fade = power * (0.39f + 0.61f * river_smooth(0.7f, 44.0f, pace)) * (1.0f - vein);
    float s1 = streak.x * fade;
    float s2 = streak.y * fade;
    float e = 0.481f * span / (float(a[river_cells]) * size);
    if (m.y > 1.5f) {
        e = 1.31f / texels;
    }
    riverair_Wet l = riverair_top(a, o, riveroptics_bedOf(a, u - e, v), u - e, v, slot);
    riverair_Wet r = riverair_top(a, o, riveroptics_bedOf(a, u + e, v), u + e, v, slot);
    riverair_Wet t = riverair_top(a, o, riveroptics_bedOf(a, u, v - e), u, v - e, slot);
    riverair_Wet b = riverair_top(a, o, riveroptics_bedOf(a, u, v + e), u, v + e, slot);
    float dl = (l.z - z) * l.ink;
    float dr = (r.z - z) * r.ink;
    float dt = (t.z - z) * t.ink;
    float db = (b.z - z) * b.ink;
    float gx = (dr - dl) / (2.0f * e * size);
    float gy = (db - dt) / (2.0f * e * size);
    float n = river_mix(0.91f, 0.73f, free) / sqrt(1.0f + 3.24f * (gx * gx + gy * gy));
    gx = gx * n;
    gy = gy * n;
    float acrossX = l.x - r.x;
    float acrossY = l.y - r.y;
    float alongX = t.x - b.x;
    float alongY = t.y - b.y;
    float g = real_of(a[river_gravity]);
    float froude = pace / sqrt(g * num_max(0.17f, h));
    float swift = river_smooth(0.31f, 1.51f, froude);
    float shock = river_smooth(14.0f, 96.0f, acrossX + alongY + 0.29f * num_abs(acrossY - alongX));
    float cap = river_smooth(0.46f, 4.53f, river_height(a, cover, u, v, 0.34f) - m.x);
    float wetLip = cap * (1.0f - river_smooth(0.12f, 0.83f, h));
    float air = (wet.foam + (1.0f - wet.use) * riverflood_foam(a, au, av, slot)) * (1.0f - vein);
    float slip = sqrt(river_sq(l.foam - r.foam) + river_sq(t.foam - b.foam));
    float shear = river_smooth(0.16f, 0.79f, sqrt(acrossY * acrossY + alongX * alongX) / sqrt(g * num_max(0.25f, h)));
    float margin = river_smooth(0.01f, 0.19f, slip);
    float crown = river_smooth(0.016f, 0.286f, wet.wave);
    float churn = river_sat(0.69f * shock + 0.31f * air + 0.61f * crown + 0.26f * shear + 0.26f * margin);
    float jump = churn * river_smooth(0.025f, 0.27f, h);
    river_Two q = river_rot(x, y);
    float breath = river_sat(0.597f + 0.28f * river_noise(q.x * 0.045f, q.y * 0.045f) + 0.219f * s1 + 0.091f * s2);
    float strength = (0.14f + 0.86f * drive) * (0.026f + 0.026f * swift + 0.048f * jump) * (0.72f + 0.53f * breath);
    riveroptics_Facet wa = riveroptics_wavelets(real_of(p[0u]), real_of(p[1u]), real_of(p[8u]), h, g, px);
    riveroptics_Facet wb = riveroptics_wavelets(real_of(p[2u]), real_of(p[3u]), real_of(p[9u]), h, g, px);
    float lost = (river_sq(1.0f - blend) * wa.lost + blend * blend * wb.lost) * river_sq(power * strength);
    float ax = vx / num_max(1.0f, pace);
    float ay = vy / num_max(1.0f, pace);
    float bump = river_height(a, cover, u + ax * (3.71f / size), v + ay * (3.71f / size), 1.87f);
    float face = river_height(a, cover, u - ax * (3.36f / size), v - ay * (3.36f / size), 1.74f);
    float spring = river_smooth(0.14f, 1.51f, num_abs(bump - face));
    float collar = river_smooth(-2.01f, 0.14f, num_max(face, bump) - z) * spring;
    float pinned = river_sat(0.87f * collar + 0.61f * shock + 0.34f * shear + 0.163f * margin);
    if (cap > 0.001f && h < 3.56f) {
        float3 bank = river_normal(a, cover, u, v, river_texel(a, ground), 2.21f, 1.11f);
        float attack = num_max(0.0f, 0.0f - ax * bank.x - ay * bank.y);
        float roll = cap * (1.0f - river_smooth(0.049f, 3.56f, h));
        float shove = roll * attack * river_smooth(0.251f, 1.16f, froude);
        n = 0.191f * shove + 0.066f * roll - 0.112f * wetLip;
        gx = gx - bank.x * n;
        gy = gy - bank.y * n;
        collar = river_sat(collar + 1.21f * shove);
        jump = river_sat(jump + 0.71f * shove);
    }
    float weight = (0.009f + 0.014f * drive) * (1.0f - 0.53f * jump) * (1.0f - vein);
    float dimple = (1.0f - river_smooth(24.0f, 62.0f, pace)) * (1.0f - vein) * river_smooth(0.04f, 1.03f, h) * (0.063f + 0.042f * shear + 0.023f * breath);
    if (dimple > 0.0001f) {
        riveroptics_Facet da = riveroptics_dimples(real_of(p[0u]), real_of(p[1u]), px);
        riveroptics_Facet dd = riveroptics_dimples(real_of(p[2u]), real_of(p[3u]), px);
        gx = gx + dimple * power * river_mix(da.x, dd.x, blend);
        gy = gy + dimple * power * river_mix(da.y, dd.y, blend);
        lost = lost + river_sq(dimple * power) * (river_sq(1.0f - blend) * da.lost + blend * blend * dd.lost);
    }
    n = weight * num_clamp((streak.z + 0.7f * streak.w) * power, -1.75f, 1.75f);
    gx = gx - ay * n;
    gy = gy + ax * n;
    river_Two pair = river_pairNoise(x * 0.816f + z * 0.71f, y * 0.816f + z * 0.71f);
    float bendX = 1.61f * gx + 0.38f * wet.wave * ax + 0.34f * pair.x;
    float bendY = 1.61f * gy + 0.38f * wet.wave * ay + 0.34f * pair.y;
    pair = river_pairNoise(q.x * 0.71f, q.y * 0.71f);
    float fleckX = 0.21f * pair.x - 0.75f * bendX;
    float fleckY = 0.21f * pair.y - 0.75f * bendY;
    riveroptics_Facet r1 = riveroptics_ripples(a, x + bendX, y + bendY, slot, au + bendX / span, av + bendY / span, 1.196f, 0.0f, px);
    riveroptics_Facet r2 = riveroptics_ripples(a, x + fleckX, y + fleckY, slot, au + fleckX / span, av + fleckY / span, 0.467f, 0.0f, px);
    riveroptics_Facet r3 = riveroptics_ripples(a, x, y, slot, au, av, 0.229f, 1.0f, px);
    float band = drive * (0.087f + 0.078f * swift + 0.079f * jump) * (0.408f + 1.074f * breath);
    float force = drive * (0.066f + 0.122f * pinned) * (0.51f + 0.67f * breath);
    gx = gx + strength * river_mix(wa.x, wb.x, blend) * power + band * (r1.x + 0.84f * r2.x) + force * r3.x;
    gy = gy + strength * river_mix(wa.y, wb.y, blend) * power + band * (r1.y + 0.84f * r2.y) + force * r3.y;
    lost = lost + band * band * (r1.lost + 0.7056f * r2.lost) + force * force * r3.lost;
    float3 normal = vec_unit(float3(0.0f - gx, 0.0f - gy, 1.0f));
    normal = vec_unit(vec_add(normal, vec_mul(view, num_max(0.0f, 0.067f - vec_dot(normal, view)))));
    float3 mirror = riveroptics_reflect(vec_mul(view, -1.0f), normal);
    float nv = vec_dot(normal, view);
    float shine = riveroptics_fresnel(nv, eta);
    float rough = 0.0038f + 0.009f * jump + 0.0016f * (1.0f - free);
    float3 half_ = vec_unit(vec_add(view, riverlight_sun()));
    float align = (half_.y * ax - half_.x * ay) / sqrt(half_.x * half_.x + half_.y * half_.y + 0.006f);
    float spread = lost + river_sq(0.0126f * num_min(1.8f, px.pixel / num_max(0.18f, nv)));
    float blur = rough * rough + 2.0f * (1.0f + nv * nv) * spread;
    float lamp = real_of(o[riverlight_sunlight]);
    float aureole = num_exp(-53.0f * (1.0f - river_sat(vec_dot(mirror, riverlight_sun()))));
    float horizon = river_bell((mirror.z - 0.177f) / 0.267f);
    float up = river_smooth(-0.073f, 0.197f, mirror.z);
    float gapA = riveroptics_skyBreak(mirror, vec_unit(float3(0.132f, -0.871f, 0.472f)), 0.289f, 0.084f, blur);
    float gapB = riveroptics_skyBreak(mirror, vec_unit(float3(0.693f, -0.392f, 0.603f)), 0.258f, 0.062f, blur);
    float sail = riveroptics_skyBreak(mirror, vec_unit(float3(0.008f * real_of(o[riverlight_time]) - 0.187f, -0.183f, 0.964f)), 0.284f, 0.029f, blur);
    float ice = riveroptics_skyBreak(mirror, vec_unit(float3(0.073f, -0.067f, 0.996f)), 0.192f, 0.0087f, blur);
    float glint = riveroptics_skyBreak(mirror, vec_unit(float3(0.061f, -0.74f, 0.671f)), 0.246f, 0.018f, blur);
    float crest = river_smooth(0.153f, 0.893f, s1 + 0.51f * s2 + 0.54f * wet.wave);
    float rolloff = river_smooth(0.54f, 0.91f, view.z);
    float broken = (0.043f + 0.957f * crest) * (0.357f + 0.643f * swift);
    float glow = broken * (rolloff * (4.17f * sail + 20.1f * ice) + 5.19f * glint) * lamp;
    float3 pearl = float3(0.883f, 0.793f, 0.64f);
    float3 sky = vec_add(vec_mul(riverlight_dome(o), 0.254f + 1.088f * horizon), vec_mul(pearl, 0.124f * aureole + 0.611f * gapA + 1.032f * gapB + 0.714f * sail + glow));
    float3 light = riveroptics_reflected(a, o, u, v, z, mirror, vec_mul(sky, up), sqrt(blur));
    float sunny = riverlight_visibility(a, cover, u, v, z + 0.174f) * riverlight_cloud(x, y, z) * (1.0f + riverlight_skyOpen(o, x, y, z));
    float tone = s1 + 0.41f * s2;
    float strand = river_smooth(0.109f, 0.96f, tone);
    float facing = 0.55f + 0.49f * ir.y + (0.38f + 0.08f * rolloff) * sunny;
    float source = 0.0142f + 0.0096f * tone + (0.0165f + 0.0115f * rolloff) * strand + 0.0105f * air + 0.0064f * shock;
    float3 pigment = vec_add(vec_mul(float3(1.0f, 0.03f, 0.022f), num_max(0.0035f, source) * facing), float3(0.0012f, 0.00018f, 0.00028f));
    float fissure = vein * (1.0f - river_smooth(-1.18f, 0.73f, m.z));
    float wall = 0.0f;
    if (vein > 0.0f) {
        float3 slope = river_normal(a, ground, u, v, river_texel(a, ground), 2.12f, 0.0f);
        wall = vein * (1.0f - river_smooth(0.24f, 0.86f, slope.z));
    }
    pigment = vec_add(pigment, vec_mul(float3(0.018f, 0.0016f, 0.0008f), fissure * (0.19f + 0.58f * ir.y + 0.82f * sunny)));
    float curvature = (dr + dl + db + dt) / river_sq(e * size);
    float focusing = num_clamp(1.0f - 0.251f * ir.x * h * curvature, 0.71f, 1.39f);
    float3 body = riveroptics_bottom(a, o, u, v, z, view, normal, h, pigment, 1.023f + 0.91f * vein, focusing, px.pixel);
    float glimmer = riveroptics_sunFacet(normal, view, eta, 0.57f * jump + 0.11f * swift, spread * (0.792f + 0.45f * align * align));
    float3 direct = vec_scale(vec_mul(riverlight_key(o), sunny * num_min(8.2f, 0.0415f * glimmer)), float3(0.846f, 1.05f, 1.43f));
    float3 paint = vec_add(vec_mix(body, light, shine * (1.0f - 0.56f * vein)), vec_mul(direct, 1.0f - 0.71f * vein));
    float dark = vein * (0.24f * (1.0f - river_smooth(0.27f, 0.9f, ir.y)) + 0.12f * river_sat(s2)) + 0.531f * wall;
    paint = vec_mul(paint, (1.0f - river_sat(wetLip * (0.79f + 0.2f * s1))) * (1.0f - num_min(0.83f, dark)));
    if (air < 0.009f || vein >= 1.0f) {
        return paint;
    }
    float folds = river_sat(0.87f * shock + 0.51f * margin + 0.37f * crown + 0.19f * shear + 0.96f * collar);
    float supply = river_smooth(0.016f, 0.54f, air);
    float moved = sqrt(px.sweepX * px.sweepX + px.sweepY * px.sweepY);
    float3 foam = vec_mix(riveroptics_raft(real_of(p[0u]), real_of(p[1u]), px.pixel, moved), riveroptics_raft(real_of(p[2u]), real_of(p[3u]), px.pixel, moved), blend);
    float ribbon = river_smooth(0.16f, 0.96f, s1 + 0.48f * s2);
    float white = supply * folds * (0.18f + 0.76f * foam.x + 0.54f * foam.z);
    float froth = supply * ribbon * (0.2f + 0.5f * foam.x + 0.58f * foam.z);
    float3 tint = vec_mix(float3(0.52f, 0.075f, 0.062f), float3(0.96f, 0.8f, 0.76f), river_sat(white + 0.78f * folds));
    float3 glows = vec_add(vec_mul(riverlight_dome(o), 1.64f), vec_mul(riverlight_key(o), (0.15f + 0.085f * crown) * num_min(1.43f, sunny)));
    float3 beads = vec_mul(pearl, (0.34f + 2.6f * sunny) * foam.y * (froth + 0.68f * white));
    return vec_add(vec_mix(paint, vec_scale(tint, glows), river_sat(0.5f * white + 0.42f * froth)), beads);
}

template <typename A_, typename O_, typename S_>
static float3 riverview_look(A_ a, O_ o, S_ s, float slot, float x, float y, float sx, float sy, float3 view, float eye, float jitter) {
    uint ground = a[river_bedAt];
    uint cover = a[river_coverAt];
    float ceiling = num_min(118.0f, eye);
    float z = ceiling;
    float before = z;
    float lateral = sqrt(sx * sx + sy * sy);
    float stride = 9.3f;
    float pace = 0.37f;
    float least = 0.116f;
    if (o[riverlight_pupils] > 1u) {
        stride = num_min(5.1f, 11.0f / (lateral + 0.15f));
        pace = num_min(0.31f, 0.71f / (lateral + 0.19f));
        least = 0.055f;
    }
    uint i = 0u;
    while (i < 224u) {
        i = i + 1u;
        float dz = z - riverview_topAt(a, o, x + z * sx, y + z * sy, z, slot);
        if (dz < 0.0f) {
            i = 224u;
        } else {
            before = z;
            z = z - num_max(least, num_min(stride, dz * pace));
        }
    }
    float lo = z;
    float hi = before;
    for (uint j = 0u; j < 6u; j++) {
        float mid = 0.5f * (hi + lo);
        river_Two p = river_chartUv(a, x + mid * sx, y + mid * sy);
        riverair_Wet w = riverair_top(a, o, river_sample(a, ground, p.x, p.y, 0.0f), p.x, p.y, slot);
        if (mid < w.z) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    z = 0.5f * (hi + lo);
    float px = x + sx * z;
    float py = y + sy * z;
    float aimX = real_of(o[riverlight_lensX]);
    float aimY = real_of(o[riverlight_lensY]);
    riverstone_trace(a, s, float3(px, py, z), sx, sy, num_min(103.0f, ceiling));
    float high = real_of(s[riverstone_hitZ]);
    if (high > z) {
        px = x + sx * high;
        py = y + sy * high;
        float3 at = float3(px, py, high);
        float3 paint = riveroptics_stone(a, o, s, px, py, view, slot);
        paint = riverair_spray(a, o, paint, at, view, slot);
        return riverair_mist(a, o, paint, at, view, (aimX - px) * view.x + (aimY - py) * view.y - high * view.z, slot, jitter);
    }
    river_Two p = river_chartUv(a, px, py);
    float wide = river_texel(a, ground);
    float footprint = real_of(o[riverlight_lensWidth]) / real_of(o[riverlight_pixelsX]);
    float lod = num_max(0.0f, num_log2(footprint / wide) - 0.42f);
    river_Four m = river_sample(a, ground, p.x, p.y, 0.0f);
    river_Four ir = river_sample(a, a[river_lightAt], p.x, p.y, lod);
    river_Four scatter = river_sample(a, a[river_bounceAt], p.x, p.y, num_max(0.0f, lod - 2.0f));
    float patch = riverlight_skyOpen(o, px, py, z);
    ir.x = ir.x * (1.0f + patch);
    scatter.x = scatter.x * (1.0f + 0.48f * patch);
    scatter.w = scatter.w * (1.0f + 0.7f * patch);
    riverair_Wet w = riverair_top(a, o, m, p.x, p.y, slot);
    float3 paint = float3(0.0f, 0.0f, 0.0f);
    if (w.ink < 1.0f) {
        riveroptics_Damp damp = riveroptics_contact(a, o, p.x, p.y, m, slot);
        paint = riveroptics_mineral(a, o, px, py, river_Four{m.x, m.y, num_min(m.y, m.z), m.w}, ir.x, ir.y, view, p.x, p.y, lod, damp, scatter);
        float blur = num_max(lod, num_log2(1.23f / wide));
        float lip = river_height(a, cover, p.x, p.y, blur) - river_height(a, ground, p.x, p.y, blur);
        paint = vec_mul(paint, 1.0f - 0.54f * river_smooth(0.02f, 0.58f, lip));
    }
    if (w.ink > 0.0f) {
        paint = vec_mix(paint, riveroptics_liquid(a, o, px, py, m, ir, p.x, p.y, z, view, slot, w), w.ink);
    }
    if (((m.w < 0.0f && m.y > 7.0f) && m.z > 3.7f) && m.x < 0.0f - m.w) {
        float depth = 0.0f - m.w - m.x;
        float drift = real_of(o[riverlight_time]) * 0.13f;
        river_Two g = river_pairNoise(px * 0.28f + drift, py * 0.28f + drift);
        float3 n = vec_unit(float3(0.006f * g.x, 0.006f * g.y, 1.0f));
        float3 mirror = riveroptics_reflect(vec_mul(view, -1.0f), n);
        float blaze = riveroptics_skyBreak(mirror, riverlight_sun(), 0.051f, 0.036f, 0.0006f);
        float3 sky = vec_add(vec_mul(riverlight_dome(o), 2.43f + mirror.z), vec_mul(riverlight_key(o), 10.4f * blaze));
        float3 back = riveroptics_reflected(a, o, p.x, p.y, z, mirror, sky, 0.036f);
        float3 under = vec_scale(paint, float3(0.462f, 0.54f, 0.487f));
        float3 pool = vec_mix(under, back, riveroptics_fresnel(vec_dot(view, n), real_of(o[riverlight_eta])));
        paint = vec_mix(paint, pool, river_smooth(0.008f, 0.138f, depth));
    }
    float3 at = float3(px, py, z);
    if (m.y < 24.0f) {
        paint = riverair_spray(a, o, paint, at, view, slot);
    }
    return riverair_mist(a, o, paint, at, view, (aimX - px) * view.x + (aimY - py) * view.y - z * view.z, slot, jitter);
}

template <typename A_, typename O_, typename OUT_, typename S_>
static void riverview_k_picture(A_ a, O_ o, OUT_ out, S_ s, uint y, uint to, uint index_) {
    float slot = riverview_slotOf(a, o);
    float w = real_of(o[riverlight_pixelsX]);
    float h = real_of(o[riverlight_pixelsY]);
    float aimX = real_of(o[riverlight_lensX]);
    float aimY = real_of(o[riverlight_lensY]);
    float span = real_of(o[riverlight_lensWidth]);
    float focal = real_of(o[riverlight_focal]);
    float pupil = real_of(o[riverlight_aperture]);
    float yaw = real_of(o[riverlight_azimuth]) * num_pi() / 180.0f;
    float pitch = real_of(o[riverlight_elevation]) * num_pi() / 180.0f;
    float bank = real_of(o[riverlight_roll]) * num_pi() / 180.0f;
    float3 right = float3(num_cos(yaw), num_sin(yaw), 0.0f);
    float3 along = float3(num_sin(yaw) * num_cos(pitch), 0.0f - num_cos(yaw) * num_cos(pitch), 0.0f - num_sin(pitch));
    float3 down = float3(0.0f - num_sin(yaw) * num_sin(pitch), num_cos(yaw) * num_sin(pitch), 0.0f - num_cos(pitch));
    float3 target = float3(aimX, aimY, 0.0f);
    float3 eye = vec_sub(target, vec_mul(along, span * focal));
    float cb = num_cos(bank);
    float sb = num_sin(bank);
    uint count = o[riverlight_pupils];
    float beat = river_fract(real_of(o[riverlight_time]) * 60.0f);
    uint at_ = index_;
    uint x = at_;
    river_Four n = river_lattice(x, y);
    river_Four turn = river_Four{0.0f, 0.0f, 0.0f, 0.0f};
    if (count >= 4u) {
        turn = river_Four{river_fract(0.5f * n.x + 0.5f + beat), river_fract(0.5f * n.y + 0.5f + 3.0f * beat), river_fract(0.5f * n.z + 0.5f + 5.0f * beat), river_fract(0.5f * n.w + 0.5f + 7.0f * beat)};
    }
    float3 sum = float3(0.0f, 0.0f, 0.0f);
    for (uint i = 0u, i_end = count; i < i_end; i++) {
        float f = (float(i) + 0.5f) / float(count);
        float phase = num_tau() * river_fract((float(i) + 0.5f) * 0.38196601f + turn.z);
        float away = sqrt(river_fract(f + turn.w)) * pupil;
        float ax = away * num_cos(phase);
        float ay = away * num_sin(phase);
        float jx = river_fract((float(i) + 0.5f) * 0.754877666f + turn.x) - 0.5f;
        float jy = river_fract((float(i) + 0.5f) * 0.56984029f + turn.y) - 0.5f;
        if (count <= 2u) {
            float side = 0.0f;
            if (count == 2u) {
                side = 2.0f * float(i) - 1.0f;
            }
            jx = 0.25f * side;
            jy = 0.125f * side;
            ax = 0.51f * side * pupil;
            ay = -0.49f * side * pupil;
        }
        float u = (float(x) + 0.5f + jx - 0.5f * w) * (span / w);
        float v = (float(y) + 0.5f + jy - 0.5f * h) * (span / w);
        float3 origin = vec_add(eye, vec_add(vec_mul(right, cb * ax - sb * ay), vec_mul(down, sb * ax + cb * ay)));
        float3 ray_ = vec_sub(vec_add(target, vec_add(vec_mul(right, cb * u - sb * v), vec_mul(down, sb * u + cb * v))), eye);
        float3 sharp = vec_add(eye, vec_mul(ray_, 1.0f + real_of(o[riverlight_focus]) / (span * focal)));
        ray_ = vec_sub(sharp, origin);
        float sx = ray_.x / ray_.z;
        float sy = ray_.y / ray_.z;
        float jitter = river_fract(f + 0.5f * n.z + 0.5f + beat * 0.58f);
        sum = vec_add(sum, riverview_look(a, o, s, slot, origin.x - sx * origin.z, origin.y - sy * origin.z, sx, sy, vec_mul(vec_unit(ray_), -1.0f), origin.z, jitter));
    }
    vec_store(out, to + x * 3u, vec_mul(sum, 1.0f / float(count)));
}

// kernel ground: a=buffer out=buffer first=whole per=whole size=whole base=whole
kernel void ground(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    uint own_c[14];
    riverrock_k_ground(buffer0, buffer1, own_c, (words_[0] + index_ / words_[1]), words_[3] + (words_[0] + index_ / words_[1]) * words_[2], index_ % words_[1]);
}

// kernel stones: a=buffer out=buffer first=whole per=whole size=whole base=whole
kernel void stones(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    uint own_s[24];
    riverstone_k_stones(buffer0, buffer1, own_s, (words_[0] + index_ / words_[1]), words_[3] + (words_[0] + index_ / words_[1]) * words_[2], index_ % words_[1]);
}

// kernel light: a=buffer out=buffer first=whole per=whole size=whole base=whole
kernel void light(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    uint own_c[14];
    riverlight_k_light(buffer0, buffer1, own_c, (words_[0] + index_ / words_[1]), words_[3] + (words_[0] + index_ / words_[1]) * words_[2], index_ % words_[1]);
}

// kernel bounce: a=buffer out=buffer first=whole per=whole size=whole base=whole
kernel void bounce(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    uint own_c[1];
    riverlight_k_bounce(buffer0, buffer1, own_c, (words_[0] + index_ / words_[1]), words_[3] + (words_[0] + index_ / words_[1]) * words_[2], index_ % words_[1]);
}

// kernel still: a=buffer out=buffer
kernel void still(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    riverflood_k_still(buffer0, buffer1, index_);
}

// kernel flood: a=buffer still=buffer s=buffer next=buffer k=whole
kernel void flood(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], device uint *buffer3 [[buffer(3)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    riverflood_k_flood(buffer0, buffer1, buffer2, buffer3, words_[0], index_);
}

// kernel rapids: a=buffer s=buffer next=buffer k=whole
kernel void rapids(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    riverrapids_k_rapids(buffer0, buffer1, buffer2, words_[0], index_);
}

// kernel picture: a=buffer o=buffer out=buffer first=whole per=whole size=whole base=whole
kernel void picture(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    uint own_s[24];
    riverview_k_picture(buffer0, buffer1, buffer2, own_s, (words_[0] + index_ / words_[1]), words_[3] + (words_[0] + index_ / words_[1]) * words_[2], index_ % words_[1]);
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
