// Made by solve.py from solve_core.metal, solve_liquid_core.metal and the
// packages below. Do not edit: change those and run it again.
// from e400df640a9d550ccbe5de93b7088420f073ec3e: fluid liquid liquidgrid liquidpressure liquidsheet liquidsolid liquidsolver liquidsystem liquidtension liquidviscosity num solve vec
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

constant uint liquid_adhesion = 24u;
constant uint liquid_affine = 26u;
constant uint liquid_band = 27u;
constant uint liquid_calm = 41u;
constant uint liquid_cellSize = 6u;
constant uint liquid_cells = 3u;
constant uint liquid_contactAngle = 23u;
constant uint liquid_count = 48u;
constant uint liquid_density = 10u;
constant uint liquid_faceArea = 3u;
constant uint liquid_faceAt = 66u;
constant uint liquid_faceBefore = 1u;
constant uint liquid_faceCount = 69u;
constant uint liquid_faceOwner = 6u;
constant uint liquid_faceSolid = 4u;
constant uint liquid_faceValid = 5u;
constant uint liquid_faceWeight = 2u;
constant uint liquid_farValue = 53u;
constant uint liquid_fieldsAt = 51u;
constant uint liquid_flip = 25u;
constant uint liquid_flowModel = 13u;
constant uint liquid_flowWords = 14u;
constant uint liquid_friction = 24u;
constant uint liquid_gravity = 7u;
constant uint liquid_implicitTension = 22u;
constant uint liquid_inverseCell = 44u;
constant uint liquid_levelAt = 73u;
constant uint liquid_mostParticles = 29u;
constant uint liquid_nodeAt = 74u;
constant uint liquid_origin = 0u;
constant uint liquid_particleAffine = 6u;
constant uint liquid_particleMass = 15u;
constant uint liquid_particleSpeed = 3u;
constant uint liquid_particleWords = 16u;
constant uint liquid_particlesAt = 52u;
constant uint liquid_perAxis = 28u;
constant uint liquid_pressureAt = 72u;
constant uint liquid_push3 = 26u;
constant uint liquid_solidAt = 75u;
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
constant uint liquid_surfaceTension = 11u;
constant uint liquid_viscosity = 12u;
constant uint liquid_wallBack = 16u;
constant uint liquid_wallCeiling = 8u;
constant uint liquid_wallFloor = 4u;
constant uint liquid_wallFront = 32u;
constant uint liquid_wallLeft = 1u;
constant uint liquid_wallRight = 2u;
constant uint liquid_walls = 39u;
constant uint liquidgrid_kernelFirst = 0u;
constant uint liquidgrid_kernelShift = 1u;
constant uint liquidgrid_kernelWeights = 2u;
constant uint liquidgrid_kernelWords = 5u;
constant uint liquidpressure_answer = 5u;
constant uint liquidpressure_blockSize = 3u;
constant uint liquidpressure_diagonal = 0u;
constant uint liquidpressure_linkX = 1u;
constant uint liquidpressure_residual = 6u;
constant uint liquidpressure_right = 4u;
constant uint liquidpressure_search = 8u;
constant uint liquidpressure_sizeX = 0u;
constant uint liquidpressure_sizeY = 1u;
constant uint liquidpressure_systemHead = 4u;
constant uint liquidsystem_air = 0u;
constant uint liquidsystem_answer = 3u;
constant uint liquidsystem_count = 0u;
constant uint liquidsystem_diagonal = 1u;
constant uint liquidsystem_head = 2u;
constant uint liquidsystem_image = 5u;
constant uint liquidsystem_inverse = 4u;
constant uint liquidsystem_residual = 6u;
constant uint liquidsystem_right = 2u;
constant uint liquidsystem_room = 1u;
constant uint liquidsystem_search = 7u;
constant uint liquidsystem_single = 0u;
constant uint liquidsystem_solid = 1u;
constant uint liquidsystem_unknown = 2u;
constant uint liquidviscosity_cellA = 3u;
constant uint liquidviscosity_cellB = 4u;
constant uint liquidviscosity_cellS = 5u;
constant uint liquidviscosity_firstA = 6u;
constant uint liquidviscosity_firstB = 7u;
constant uint liquidviscosity_firstS = 8u;
constant uint liquidviscosity_secondA = 9u;
constant uint liquidviscosity_secondB = 10u;
constant uint liquidviscosity_secondS = 11u;
constant uint liquidviscosity_sizeA = 0u;
constant uint liquidviscosity_sizeB = 1u;
constant uint liquidviscosity_wallA0 = 12u;
constant uint liquidviscosity_wallA1 = 13u;
constant uint liquidviscosity_wallB0 = 14u;
constant uint liquidviscosity_wallB1 = 15u;

// The liquid of packages/liquidsolver: what works in another way on the GPU than in the
// packages. Particles lie in a list for each cell, sorted by their number, so a face or a
// cell can collect from the particles around it in an order that never changes. Adapted in
// part from bloodshot src/mac/shaders/liquid_bins.metal.inc.
//
// The list has the layout of liquidsheet.buckets: a start for each cell and one more, a
// spare word, the particles and then their places.

// maintain counts the particles that it wants with this.
#define liquidsheet_seedOne(w, i, j, k) 1u

// ---- Springs, for liquidsystem ----

// A spring between up to four faces a - b + c - d has four words: its weight, which of
// the faces are unknowns, and the speed of the others. Its force goes to a list of its own.
// The number of an unknown is that of its face, counted over all three axes.
constant uint SPRING = 4;

template <typename S_> static uint liquid_unknown(S_ sys, uint i, float mass, float speed) {
    uint room = sys[liquidsystem_room] + 1, at = liquidsystem_head + i;
    sys[at + liquidsystem_single * room] = word_of(mass);
    sys[at + liquidsystem_right * room] = word_of(mass * speed);
    sys[at + liquidsystem_answer * room] = word_of(speed);
    return i + liquidsystem_unknown;
}

// `code` and `speed` belong to face number n of the spring. False when it is in the air,
// where no spring holds.
static bool liquid_end(thread uint3 &spring, uint n, uint code, uint speed) {
    if (code == liquidsystem_air) return false;
    if (code >= liquidsystem_unknown) spring.y |= 1u << n;
    else {
        spring.x = 1;
        spring.z = word_of(real_of(spring.z) + (n & 1 ? -real_of(speed) : real_of(speed)));
    }
    return true;
}

template <typename P_> static void liquid_hold(P_ to, uint3 spring, float weight, float grip) {
    if (spring.x) weight *= grip;
    if (!(weight > 0.f) || !spring.y) return;
    to[0] = word_of(weight);
    to[1] = spring.y;
    to[2] = spring.z;
}

template <typename S_, typename P_>
static void liquidsystem_pair(S_ sys, P_ to, uint a, uint va, uint b, uint vb, float weight) {
    uint3 spring = 0;
    if (liquid_end(spring, 0, a, va) && liquid_end(spring, 1, b, vb)) liquid_hold(to, spring, weight, 1.f);
}

template <typename S_, typename P_, typename A_, typename B_>
static void liquidsystem_quad(S_ sys, P_ to, A_ p, uint a, uint b, B_ q, uint c, uint d, float weight, float grip) {
    uint3 spring = 0;
    if (liquid_end(spring, 0, p[2 * a], p[2 * a + 1]) && liquid_end(spring, 1, p[2 * b], p[2 * b + 1]) && liquid_end(spring, 2, q[2 * c], q[2 * c + 1]) &&
        liquid_end(spring, 3, q[2 * d], q[2 * d + 1])) liquid_hold(to, spring, weight, grip);
}

// liquidsystem.pin to a wall at rest. `side` is the place of the face in the spring.
template <typename P_> static void liquid_wall(P_ to, uint side, uint code, float weight) {
    if (code >= liquidsystem_unknown) liquid_hold(to, uint3(0, 1u << side, 0), weight, 1.f);
}

// solve.py puts other calls in the place of these two. A kernel that still has one of
// them does not compile.
template <typename S_> static void liquidsystem_pin(S_ sys, uint code, float speed, float weight) = delete;
template <typename W_, typename L_, typename F_>
static bool liquidsheet_bridgePair(W_ w, L_ list, F_ fresh, uint q, uint other, float far2, float apart) = delete;

static bool liquid_bridge(device uint *w, device uint *list, device uint *counts, device uint *pairs, uint fill, uint q, uint other, float far2, float apart, uint n);

struct liquid_Near {
    float distance;
    uint owner;
};

struct liquidgrid_Read {
    float speed;
    float change;
    float x;
    float y;
    float z;
};

struct liquidsolid_Hit {
    float x;
    float y;
    float z;
    float vx;
    float vy;
    float vz;
};

struct liquidtension_Wall {
    float distance;
    float x;
    float y;
    float z;
};

struct liquid_Cell {
    uint i;
    uint j;
    uint k;
    uint at;
};

struct liquidsheet_Around {
    uint i0;
    uint i1;
    uint j0;
    uint j1;
    uint k0;
    uint k1;
};

struct liquidsheet_Three {
    float low;
    float mid;
    float high;
};

template <typename W_>
static float3 liquid_read(W_ w, uint at) {
    return float3(real_of(w[at]), real_of(w[at + 1u]), real_of(w[at + 2u]));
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
static float3 liquid_toLocal(W_ w, uint at, float3 p) {
    float x = p.x - real_of(w[at + liquid_solidPlace]);
    float y = p.y - real_of(w[at + liquid_solidPlace + 1u]);
    float z = p.z - real_of(w[at + liquid_solidPlace + 2u]);
    uint t = at + liquid_solidTurn;
    return float3(real_of(w[t]) * x + real_of(w[t + 3u]) * y + real_of(w[t + 6u]) * z, real_of(w[t + 1u]) * x + real_of(w[t + 4u]) * y + real_of(w[t + 7u]) * z, real_of(w[t + 2u]) * x + real_of(w[t + 5u]) * y + real_of(w[t + 8u]) * z);
}

template <typename W_>
static liquid_Near liquid_nearest(W_ w, float3 p) {
    float best = real_of(w[liquid_farValue]);
    uint owner = 0u;
    for (uint s = 0u, s_end = w[liquid_solids]; s < s_end; s++) {
        uint at = w[liquid_solidsAt] + s * liquid_solidWords;
        float d = liquid_distance(w, at, liquid_toLocal(w, at, p));
        if (d < best) {
            best = d;
            owner = s + 1u;
        }
    }
    return liquid_Near{best, owner};
}

template <typename W_>
static void liquidsolid_k_solidNodes(W_ w, uint index_) {
    uint nx = w[liquid_cells];
    uint ny = w[liquid_cells + 1u];
    float h = real_of(w[liquid_cellSize]);
    float3 o = liquid_read(w, liquid_origin);
    uint node = w[liquid_nodeAt];
    uint at = node;
    uint at_ = index_;
    at = at + index_;
    uint i = at_ % (nx + 1u);
    at_ = at_ / (nx + 1u);
    uint j = at_ % (ny + 1u);
    at_ = at_ / (ny + 1u);
    uint k = at_;
    liquid_Near near = liquid_nearest(w, float3(o.x + float(i) * h, o.y + float(j) * h, o.z + float(k) * h));
    w[at] = word_of(near.distance);
}

template <typename W_>
static float3 liquid_center(W_ w, uint i, uint j, uint k) {
    float h = real_of(w[liquid_cellSize]);
    return float3(real_of(w[liquid_origin]) + (float(i) + 0.5f) * h, real_of(w[liquid_origin + 1u]) + (float(j) + 0.5f) * h, real_of(w[liquid_origin + 2u]) + (float(k) + 0.5f) * h);
}

template <typename W_>
static void liquidsolid_k_solidCells(W_ w, uint index_) {
    uint nx = w[liquid_cells];
    uint ny = w[liquid_cells + 1u];
    uint node = w[liquid_nodeAt];
    uint at = node;
    at = w[liquid_solidAt];
    uint at_ = index_;
    at = at + index_;
    uint i = at_ % (nx);
    at_ = at_ / (nx);
    uint j = at_ % (ny);
    at_ = at_ / (ny);
    uint k = at_;
    liquid_Near near = liquid_nearest(w, liquid_center(w, i, j, k));
    w[at] = word_of(near.distance);
}

static float liquidsolid_share1(float a, float b) {
    if (a < 0.0f && b < 0.0f) {
        return 1.0f;
    }
    if (a < 0.0f && a - b < -1e-12f) {
        return a / (a - b);
    }
    if (b < 0.0f && b - a < -1e-12f) {
        return b / (b - a);
    }
    return 0.0f;
}

static float liquidsolid_share2(float low, float right, float upper, float far) {
    uint n = 0u;
    if (low < 0.0f) {
        n = n + 1u;
    }
    if (right < 0.0f) {
        n = n + 1u;
    }
    if (upper < 0.0f) {
        n = n + 1u;
    }
    if (far < 0.0f) {
        n = n + 1u;
    }
    if (n == 0u) {
        return 0.0f;
    }
    if (n == 4u) {
        return 1.0f;
    }
    float a = low;
    float b = right;
    float c = far;
    float d = upper;
    if (n == 3u) {
        uint r = 0u;
        while (a < 0.0f && r < 4u) {
            float t = a;
            a = b;
            b = c;
            c = d;
            d = t;
            r = r + 1u;
        }
        return num_clamp01(1.0f - 0.5f * (1.0f - liquidsolid_share1(a, d)) * (1.0f - liquidsolid_share1(a, b)));
    }
    uint r = 0u;
    while (a >= 0.0f && r < 4u) {
        float t = a;
        a = b;
        b = c;
        c = d;
        d = t;
        r = r + 1u;
    }
    if (n == 1u) {
        return num_clamp01(0.5f * liquidsolid_share1(a, d) * liquidsolid_share1(a, b));
    }
    if (b < 0.0f) {
        return num_clamp01(0.5f * (liquidsolid_share1(a, d) + liquidsolid_share1(b, c)));
    }
    if (c < 0.0f) {
        if (a + b + c + d < 0.0f) {
            float p = (1.0f - liquidsolid_share1(b, a)) * (1.0f - liquidsolid_share1(b, c));
            float q = (1.0f - liquidsolid_share1(d, c)) * (1.0f - liquidsolid_share1(d, a));
            return num_clamp01(1.0f - 0.5f * (p + q));
        }
        return num_clamp01(0.5f * (liquidsolid_share1(a, b) * liquidsolid_share1(a, d) + liquidsolid_share1(c, b) * liquidsolid_share1(c, d)));
    }
    return num_clamp01(0.5f * (liquidsolid_share1(a, b) + liquidsolid_share1(d, c)));
}

template <typename W_>
static float3 liquidsolid_middle(W_ w, uint axis, uint i, uint j, uint k) {
    float h = real_of(w[liquid_cellSize]);
    float x = float(i) + 0.5f;
    float y = float(j) + 0.5f;
    float z = float(k) + 0.5f;
    if (axis == 0u) {
        x = float(i);
    }
    if (axis == 1u) {
        y = float(j);
    }
    if (axis == 2u) {
        z = float(k);
    }
    return float3(real_of(w[liquid_origin]) + x * h, real_of(w[liquid_origin + 1u]) + y * h, real_of(w[liquid_origin + 2u]) + z * h);
}

static float3 liquidsolid_along(uint axis, float x) {
    if (axis == 0u) {
        return float3(x, 0.0f, 0.0f);
    }
    if (axis == 1u) {
        return float3(0.0f, x, 0.0f);
    }
    return float3(0.0f, 0.0f, x);
}

template <typename W_>
static bool liquid_crosses(W_ w, uint at, float3 a, float3 b) {
    float inner = real_of(w[at + liquid_solidSizes]);
    float outer = inner + real_of(w[at + liquid_solidSizes + 1u]);
    float h = real_of(w[at + liquid_solidSizes + 2u]);
    float thick = real_of(w[at + liquid_solidSizes + 3u]);
    if ((a.y > h && b.y > h) || (a.y < 0.0f && b.y < 0.0f)) {
        return false;
    }
    bool insideA = (a.x * a.x + a.z * a.z < inner * inner && a.y > thick) && a.y <= h;
    bool insideB = (b.x * b.x + b.z * b.z < inner * inner && b.y > thick) && b.y <= h;
    if (insideA != insideB) {
        float rise = b.y - a.y;
        if ((a.y > h || b.y > h) && num_abs(rise) > 1e-09f) {
            float t = (h - a.y) / rise;
            if (t >= 0.0f && t <= 1.0f) {
                float x = a.x + (b.x - a.x) * t;
                float z = a.z + (b.z - a.z) * t;
                if (x * x + z * z < inner * inner) {
                    return false;
                }
            }
        }
        return true;
    }
    if (insideA) {
        return false;
    }
    if (liquid_distance(w, at, float3((a.x + b.x) * 0.5f, (a.y + b.y) * 0.5f, (a.z + b.z) * 0.5f)) < 0.0f) {
        return true;
    }
    if ((a.y < 0.0f && b.y >= 0.0f) || (b.y < 0.0f && a.y >= 0.0f)) {
        float t = (0.0f - a.y) / (b.y - a.y);
        float x = a.x + (b.x - a.x) * t;
        float z = a.z + (b.z - a.z) * t;
        if (x * x + z * z <= outer * outer) {
            return true;
        }
    }
    return false;
}

template <typename W_>
static uint liquid_blocker(W_ w, float3 a, float3 b) {
    for (uint s = 0u, s_end = w[liquid_solids]; s < s_end; s++) {
        uint at = w[liquid_solidsAt] + s * liquid_solidWords;
        if (w[at + liquid_solidShape] == 3u) {
            if (liquid_crosses(w, at, liquid_toLocal(w, at, a), liquid_toLocal(w, at, b))) {
                return s + 1u;
            }
        }
    }
    return 0u;
}

static float liquidsolid_component(float3 v, uint axis) {
    if (axis == 0u) {
        return v.x;
    }
    if (axis == 1u) {
        return v.y;
    }
    return v.z;
}

template <typename W_>
static float3 liquid_speedAt(W_ w, uint at, float3 p) {
    return vec_add(liquid_read(w, at + liquid_solidMoving), vec_cross(liquid_read(w, at + liquid_solidSpin), vec_sub(p, liquid_read(w, at + liquid_solidPlace))));
}

template <typename W_>
static uint liquid_solidWord(uint slot, W_ w) {
    return w[liquid_solidsAt] + slot * liquid_solidWords;
}

template <typename W_>
static void liquidsolid_k_solidFaces(W_ w, uint axis, uint index_) {
    uint nx = w[liquid_cells];
    uint ny = w[liquid_cells + 1u];
    uint nz = w[liquid_cells + 2u];
    float h = real_of(w[liquid_cellSize]);
    bool empty = w[liquid_solids] == 0u;
    uint node = w[liquid_nodeAt];
    uint one = word_of(1.0f);
    uint nsx = nx + 1u;
    uint nsxy = nsx * (ny + 1u);
    uint size[3u] = {};
    size[0u] = nx;
    size[1u] = ny;
    size[2u] = nz;
    uint last = size[axis];
    size[axis] = last + 1u;
    uint d1 = 1u;
    uint d2 = nsxy;
    if (axis == 0u) {
        d1 = nsx;
    }
    if (axis == 2u) {
        d2 = nsx;
    }
    bool lowWall = (w[liquid_walls] & (1u << (axis * 2u))) != 0u;
    bool highWall = (w[liquid_walls] & (2u << (axis * 2u))) != 0u;
    uint faces = w[liquid_faceCount + axis];
    uint area = w[liquid_faceAt + axis] + faces * liquid_faceArea;
    uint speed = w[liquid_faceAt + axis] + faces * liquid_faceSolid;
    uint owner = w[liquid_faceAt + axis] + faces * liquid_faceOwner;
    uint f = 0u;
    uint at_ = index_;
    f = f + index_;
    uint i = at_ % (size[0u]);
    at_ = at_ / (size[0u]);
    uint j = at_ % (size[1u]);
    at_ = at_ / (size[1u]);
    uint k = at_;
    w[area + f] = one;
    w[speed + f] = 0u;
    w[owner + f] = 0u;
    uint n = i;
    if (axis == 1u) {
        n = j;
    }
    if (axis == 2u) {
        n = k;
    }
    if (((n == 0u) && lowWall) || ((n == last) && highWall)) {
        w[area + f] = 0u;
    } else if (!empty) {
        uint c = node + k * nsxy + j * nsx + i;
        float open = 1.0f - liquidsolid_share2(real_of(w[c]), real_of(w[c + d1]), real_of(w[c + d2]), real_of(w[c + d1 + d2]));
        float3 p = liquidsolid_middle(w, axis, i, j, k);
        uint own = 0u;
        if (n > 0u && n < last) {
            float3 half_ = liquidsolid_along(axis, 0.5f * h);
            own = liquid_blocker(w, vec_sub(p, half_), vec_add(p, half_));
            if (own > 0u) {
                open = 0.0f;
            }
        }
        if (open < 1.0f) {
            if (own == 0u) {
                liquid_Near near = liquid_nearest(w, p);
                own = near.owner;
            }
            w[area + f] = word_of(open);
            w[owner + f] = own;
            if (own > 0u) {
                w[speed + f] = word_of(liquidsolid_component(liquid_speedAt(w, liquid_solidWord(own - 1u, w), p), axis));
            }
        }
    }
}

template <typename W_>
far_call static float3 liquid_flowAt(W_ w, float3 p) {
    float g = real_of(w[liquid_inverseCell]);
    float x = (p.x - real_of(w[liquid_origin])) * g;
    float y = (p.y - real_of(w[liquid_origin + 1u])) * g;
    float z = (p.z - real_of(w[liquid_origin + 2u])) * g;
    uint nx = w[liquid_cells];
    uint ny = w[liquid_cells + 1u];
    uint nz = w[liquid_cells + 2u];
    float u = liquid_sample(w, w[liquid_faceAt], nx + 1u, ny, nz, x, y - 0.5f, z - 0.5f);
    float v = liquid_sample(w, w[liquid_faceAt + 1u], nx, ny + 1u, nz, x - 0.5f, y, z - 0.5f);
    float s = liquid_sample(w, w[liquid_faceAt + 2u], nx, ny, nz + 1u, x - 0.5f, y - 0.5f, z);
    return float3(u, v, s);
}

template <typename W_, typename OUT_>
static void liquidgrid_k_advect(W_ w, OUT_ out, uint from, uint axis, float dt, uint index_) {
    uint sx = w[liquid_cells];
    uint sy = w[liquid_cells + 1u];
    uint sz = w[liquid_cells + 2u];
    if (axis == 0u) {
        sx = sx + 1u;
    }
    if (axis == 1u) {
        sy = sy + 1u;
    }
    if (axis == 2u) {
        sz = sz + 1u;
    }
    float3 o = liquid_read(w, liquid_origin);
    float h = real_of(w[liquid_cellSize]);
    float g = real_of(w[liquid_inverseCell]);
    float3 shift = float3(0.5f, 0.5f, 0.5f);
    if (axis == 0u) {
        shift.x = 0.0f;
    }
    if (axis == 1u) {
        shift.y = 0.0f;
    }
    if (axis == 2u) {
        shift.z = 0.0f;
    }
    uint at = 0u;
    uint at_ = index_;
    at = at + index_;
    uint i = at_ % (sx);
    at_ = at_ / (sx);
    uint j = at_ % (sy);
    at_ = at_ / (sy);
    uint k = at_;
    float z = o.z + (float(k) + shift.z) * h;
    float y = o.y + (float(j) + shift.y) * h;
    float x = o.x + (float(i) + shift.x) * h;
    float3 a = liquid_flowAt(w, float3(x, y, z));
    float3 b = liquid_flowAt(w, float3(x - a.x * 0.5f * dt, y - a.y * 0.5f * dt, z - a.z * 0.5f * dt));
    out[at] = word_of(liquid_sample(w, from, sx, sy, sz, (x - b.x * dt - o.x) * g - shift.x, (y - b.y * dt - o.y) * g - shift.y, (z - b.z * dt - o.z) * g - shift.z));
}

template <typename W_, typename CARRIED_>
static void liquidgrid_k_average(W_ w, CARRIED_ carried, uint axis, uint carries, uint index_) {
    uint faces = w[liquid_faceCount + axis];
    uint at = w[liquid_faceAt + axis];
    uint weight = at + faces * liquid_faceWeight;
    uint valid = at + faces * liquid_faceValid;
    uint at_ = index_;
    uint i = at_;
    float m = real_of(w[weight + i]);
    if (m > 1e-12f) {
        w[at + i] = word_of(real_of(w[at + i]) / m);
        w[valid + i] = 1u;
    } else if (carries > 0u) {
        w[at + i] = carried[i];
        w[valid + i] = 1u;
    }
}

template <typename W_, typename LEVEL_, typename CARRIED_>
static void liquidgrid_k_below(W_ w, LEVEL_ level, CARRIED_ carried, uint axis, uint index_) {
    uint nx = w[liquid_cells];
    uint ny = w[liquid_cells + 1u];
    uint size[3u] = {};
    for (uint a = 0u; a < 3u; a++) {
        size[a] = w[liquid_cells + a];
    }
    uint last = size[axis];
    size[axis] = last + 1u;
    uint stride = 1u;
    if (axis == 1u) {
        stride = nx;
    }
    if (axis == 2u) {
        stride = nx * ny;
    }
    uint at = w[liquid_faceAt + axis];
    float inner = 0.0f - num_max(0.75f, real_of(w[liquid_band]) - 1.0f) * real_of(w[liquid_cellSize]);
    uint f = 0u;
    uint at_ = index_;
    f = f + index_;
    uint i = at_ % (size[0u]);
    at_ = at_ / (size[0u]);
    uint j = at_ % (size[1u]);
    at_ = at_ / (size[1u]);
    uint k = at_;
    uint n = i;
    if (axis == 1u) {
        n = j;
    }
    if (axis == 2u) {
        n = k;
    }
    uint r = (k * ny + j) * nx + i;
    uint l = r;
    if (n > 0u) {
        l = r - stride;
    }
    if (n == last) {
        r = l;
    }
    if (0.5f * (real_of(level[l]) + real_of(level[r])) < inner) {
        w[at + f] = carried[f];
    }
}

template <typename W_, typename CARRIED_>
static void liquidgrid_k_levelCarried(W_ w, CARRIED_ carried, uint index_) {
    float h = real_of(w[liquid_cellSize]);
    uint level = w[liquid_levelAt];
    float inner = 0.0f - num_max(0.75f, real_of(w[liquid_band]) - 1.0f) * h;
    uint at_ = index_;
    uint c = at_;
    float d = real_of(carried[c]);
    if (d < inner && d < real_of(w[level + c])) {
        w[level + c] = carried[c];
    }
}

template <typename W_, typename BEFORE_>
static void liquidgrid_k_soak(W_ w, BEFORE_ before, uint index_) {
    uint nx = w[liquid_cells];
    uint ny = w[liquid_cells + 1u];
    uint nz = w[liquid_cells + 2u];
    uint nxy = nx * ny;
    uint level = w[liquid_levelAt];
    uint solid = w[liquid_solidAt];
    uint ax = w[liquid_faceAt] + w[liquid_faceCount] * liquid_faceArea;
    uint ay = w[liquid_faceAt + 1u] + w[liquid_faceCount + 1u] * liquid_faceArea;
    uint az = w[liquid_faceAt + 2u] + w[liquid_faceCount + 2u] * liquid_faceArea;
    float under = -0.5f * real_of(w[liquid_cellSize]);
    uint at_ = index_;
    uint i = at_ % (nx);
    at_ = at_ / (nx);
    uint j = at_ % (ny);
    at_ = at_ / (ny);
    uint k = at_;
    uint c = (k * ny + j) * nx + i;
    if (real_of(w[solid + c]) < 0.0f) {
        float best = real_of(before[c]);
        uint u = c + k * ny + j;
        uint v = c + k * nx;
        if (i > 0u && real_of(w[ax + u]) > 0.0f) {
            best = num_min(best, real_of(before[c - 1u]));
        }
        if (i + 1u < nx && real_of(w[ax + u + 1u]) > 0.0f) {
            best = num_min(best, real_of(before[c + 1u]));
        }
        if (j > 0u && real_of(w[ay + v]) > 0.0f) {
            best = num_min(best, real_of(before[c - nx]));
        }
        if (j + 1u < ny && real_of(w[ay + v + nx]) > 0.0f) {
            best = num_min(best, real_of(before[c + nx]));
        }
        if (k > 0u && real_of(w[az + c]) > 0.0f) {
            best = num_min(best, real_of(before[c - nxy]));
        }
        if (k + 1u < nz && real_of(w[az + c + nxy]) > 0.0f) {
            best = num_min(best, real_of(before[c + nxy]));
        }
        if (best < 0.0f) {
            w[level + c] = word_of(num_min(real_of(w[level + c]), under));
        }
    }
}

static bool liquidgrid_beside(uint closed, uint i, uint n, uint bit) {
    if ((i == 0u) && ((closed & (1u << bit)) == 0u)) {
        return true;
    }
    return (i + 1u == n) && ((closed & (2u << bit)) == 0u);
}

template <typename W_, typename FROZEN_, typename D_>
static void liquidgrid_k_distanceEdge(W_ w, FROZEN_ frozen, D_ d, uint index_) {
    uint nx = w[liquid_cells];
    uint ny = w[liquid_cells + 1u];
    uint nz = w[liquid_cells + 2u];
    uint nxy = nx * ny;
    uint level = w[liquid_levelAt];
    float h = real_of(w[liquid_cellSize]);
    float far = real_of(w[liquid_farValue]);
    bool calm = w[liquid_calm] != 0u;
    uint closed = w[liquid_walls];
    uint at_ = index_;
    uint i = at_ % (nx);
    at_ = at_ / (nx);
    uint j = at_ % (ny);
    at_ = at_ / (ny);
    uint k = at_;
    uint c = (k * ny + j) * nx + i;
    uint at = level + c;
    bool wet = real_of(w[at]) < 0.0f;
    bool edge = false;
    if (i > 0u && ((real_of(w[at - 1u]) < 0.0f) != wet)) {
        edge = true;
    }
    if (i + 1u < nx && ((real_of(w[at + 1u]) < 0.0f) != wet)) {
        edge = true;
    }
    if (j > 0u && ((real_of(w[at - nx]) < 0.0f) != wet)) {
        edge = true;
    }
    if (j + 1u < ny && ((real_of(w[at + nx]) < 0.0f) != wet)) {
        edge = true;
    }
    if (k > 0u && ((real_of(w[at - nxy]) < 0.0f) != wet)) {
        edge = true;
    }
    if (k + 1u < nz && ((real_of(w[at + nxy]) < 0.0f) != wet)) {
        edge = true;
    }
    d[c] = word_of(far);
    if (edge) {
        frozen[c] = 1u;
        d[c] = word_of(num_min(num_abs(real_of(w[at])), far));
    }
    if ((calm && wet) && (liquidgrid_beside(closed, i, nx, 0u) || liquidgrid_beside(closed, j, ny, 2u) || liquidgrid_beside(closed, k, nz, 4u))) {
        frozen[c] = 1u;
        d[c] = word_of(num_min(real_of(d[c]), 0.5f * h));
    }
}

template <typename W_, typename D_>
static void liquidgrid_k_distanceEnd(W_ w, D_ d, uint index_) {
    uint level = w[liquid_levelAt];
    float far = real_of(w[liquid_farValue]);
    uint at_ = index_;
    uint c = at_;
    float v = num_min(real_of(d[c]), far);
    if (real_of(w[level + c]) < 0.0f) {
        v = 0.0f - v;
    }
    w[level + c] = word_of(v);
}

template <typename W_>
static void liquidgrid_k_remember(W_ w, uint axis, uint index_) {
    uint faces = w[liquid_faceCount + axis];
    uint at = w[liquid_faceAt + axis];
    uint at_ = index_;
    uint i = at_;
    w[at + faces * liquid_faceBefore + i] = w[at + i];
}

template <typename W_>
static bool liquidgrid_wetFace(W_ w, uint valid, uint n, uint last, uint c, uint stride) {
    if (valid != 0u) {
        return true;
    }
    uint level = w[liquid_levelAt];
    if (n > 0u && real_of(w[level + c - stride]) < 0.0f) {
        return true;
    }
    return n < last && real_of(w[level + c]) < 0.0f;
}

template <typename W_>
static void liquidgrid_k_pull(W_ w, float dt, uint axis, uint index_) {
    uint nx = w[liquid_cells];
    uint ny = w[liquid_cells + 1u];
    float g = real_of(w[liquid_gravity + axis]) * dt;
    uint size[3u] = {};
    for (uint a = 0u; a < 3u; a++) {
        size[a] = w[liquid_cells + a];
    }
    uint last = size[axis];
    size[axis] = last + 1u;
    uint stride = 1u;
    if (axis == 1u) {
        stride = nx;
    }
    if (axis == 2u) {
        stride = nx * ny;
    }
    uint faces = w[liquid_faceCount + axis];
    uint at = w[liquid_faceAt + axis];
    uint f = at;
    uint at_ = index_;
    f = f + index_;
    uint i = at_ % (size[0u]);
    at_ = at_ / (size[0u]);
    uint j = at_ % (size[1u]);
    at_ = at_ / (size[1u]);
    uint k = at_;
    if (real_of(w[f + faces * liquid_faceArea]) > 0.0f) {
        uint n = i;
        if (axis == 1u) {
            n = j;
        }
        if (axis == 2u) {
            n = k;
        }
        if (liquidgrid_wetFace(w, w[f + faces * liquid_faceValid], n, last, (k * ny + j) * nx + i, stride)) {
            w[f] = word_of(real_of(w[f]) + g);
        }
    }
}

template <typename W_, typename TODO_>
static void liquidgrid_k_reachFind(W_ w, TODO_ todo, uint at, uint mark, uint sx, uint sy, uint sz, uint push_todo, uint index_) {
    uint sxy = sx * sy;
    uint at_ = index_;
    uint i = at_ % (sx);
    at_ = at_ / (sx);
    uint j = at_ % (sy);
    at_ = at_ / (sy);
    uint k = at_;
    uint c = (k * sy + j) * sx + i;
    if (w[mark + c] == 0u) {
        float sum = 0.0f;
        uint near = todo[c] = 0u;
        if (i > 0u && (w[mark + c - 1u] != 0u)) {
            sum = sum + real_of(w[at + c - 1u]);
            near = near + 1u;
        }
        if (i + 1u < sx && (w[mark + c + 1u] != 0u)) {
            sum = sum + real_of(w[at + c + 1u]);
            near = near + 1u;
        }
        if (j > 0u && (w[mark + c - sx] != 0u)) {
            sum = sum + real_of(w[at + c - sx]);
            near = near + 1u;
        }
        if (j + 1u < sy && (w[mark + c + sx] != 0u)) {
            sum = sum + real_of(w[at + c + sx]);
            near = near + 1u;
        }
        if (k > 0u && (w[mark + c - sxy] != 0u)) {
            sum = sum + real_of(w[at + c - sxy]);
            near = near + 1u;
        }
        if (k + 1u < sz && (w[mark + c + sxy] != 0u)) {
            sum = sum + real_of(w[at + c + sxy]);
            near = near + 1u;
        }
        if (near > 0u) {
            todo[c] = 1u;
            todo[sx * sy * sz + c] = word_of(sum / float(near));
        }
    }
}

template <typename W_, typename CHANGE_>
static void liquidgrid_k_extendChange(W_ w, CHANGE_ change, uint axis, uint push_change, uint index_) {
    uint faces = w[liquid_faceCount + axis];
    uint at = w[liquid_faceAt + axis];
    uint before = at + faces * liquid_faceBefore;
    uint valid = at + faces * liquid_faceValid;
    uint at_ = index_;
    uint i = at_;
    float d = 0.0f;
    if (w[valid + i] != 0u) {
        d = real_of(w[at + i]) - real_of(w[before + i]);
    }
    change[push_change] = word_of(d);
}

template <typename W_, typename CHANGE_>
static void liquidgrid_k_extendKeep(W_ w, CHANGE_ change, uint axis, uint index_) {
    uint faces = w[liquid_faceCount + axis];
    uint at = w[liquid_faceAt + axis];
    uint before = at + faces * liquid_faceBefore;
    uint weight = at + faces * liquid_faceWeight;
    uint area = at + faces * liquid_faceArea;
    uint valid = at + faces * liquid_faceValid;
    uint at_ = index_;
    uint i = at_;
    if ((((w[valid + i] == 0u) && (change[faces + i] != 0u)) && real_of(w[weight + i]) > 0.0001f) && real_of(w[area + i]) > 0.0f) {
        w[at + i] = word_of(real_of(w[before + i]) + real_of(change[i]));
        w[valid + i] = 1u;
    }
}

template <typename W_>
static void liquidgrid_k_extendSolid(W_ w, uint axis, uint index_) {
    uint faces = w[liquid_faceCount + axis];
    uint at = w[liquid_faceAt + axis];
    uint area = at + faces * liquid_faceArea;
    uint solid = at + faces * liquid_faceSolid;
    uint at_ = index_;
    uint i = at_;
    if (real_of(w[area + i]) <= 0.0f) {
        w[at + i] = w[solid + i];
    }
}

template <typename W_>
static float3 liquid_corner(W_ w) {
    float h = real_of(w[liquid_cellSize]);
    return float3(real_of(w[liquid_origin]) + float(w[liquid_cells]) * h, real_of(w[liquid_origin + 1u]) + float(w[liquid_cells + 1u]) * h, real_of(w[liquid_origin + 2u]) + float(w[liquid_cells + 2u]) * h);
}

template <typename W_>
static uint liquid_word(W_ w, uint i) {
    return w[liquid_particlesAt] + i * liquid_particleWords;
}

template <typename T_>
static void liquidgrid_kernel(T_ t, uint at, float g) {
    float low = num_floor(g - 0.5f);
    float f = g - low;
    float a = 1.5f - f;
    float b = f - 1.0f;
    float c = f - 0.5f;
    t[at + liquidgrid_kernelFirst] = uint(int(low));
    t[at + liquidgrid_kernelShift] = word_of(f);
    t[at + liquidgrid_kernelWeights] = word_of(0.5f * a * a);
    t[at + liquidgrid_kernelWeights + 1u] = word_of(0.75f - b * b);
    t[at + liquidgrid_kernelWeights + 2u] = word_of(0.5f * c * c);
}

template <typename W_, typename T_>
far_call static void liquidgrid_kernels(W_ w, float3 p, T_ t) {
    float g = real_of(w[liquid_inverseCell]);
    float x = (p.x - real_of(w[liquid_origin])) * g;
    float y = (p.y - real_of(w[liquid_origin + 1u])) * g;
    float z = (p.z - real_of(w[liquid_origin + 2u])) * g;
    liquidgrid_kernel(t, 0u, x);
    liquidgrid_kernel(t, liquidgrid_kernelWords, x - 0.5f);
    liquidgrid_kernel(t, 2u * liquidgrid_kernelWords, y);
    liquidgrid_kernel(t, 3u * liquidgrid_kernelWords, y - 0.5f);
    liquidgrid_kernel(t, 4u * liquidgrid_kernelWords, z);
    liquidgrid_kernel(t, 5u * liquidgrid_kernelWords, z - 0.5f);
}

static uint liquidgrid_blockOf(uint axis, uint along) {
    if (axis == along) {
        return 2u * along * liquidgrid_kernelWords;
    }
    return (2u * along + 1u) * liquidgrid_kernelWords;
}

static uint liquidgrid_startOf(uint first) {
    int b = int(first);
    if (b >= 0) {
        return 0u;
    }
    if (b < -2) {
        return 3u;
    }
    return uint(int(0u) - b);
}

static uint liquidgrid_stopOf(uint first, uint n) {
    int room = int(n) - int(first);
    if (room >= 3) {
        return 3u;
    }
    if (room <= 0) {
        return 0u;
    }
    return uint(room);
}

template <typename W_, typename T_>
far_call static liquidgrid_Read liquidgrid_gather(W_ w, T_ t, uint axis, bool wantChange, bool wantSlope) {
    uint tx = liquidgrid_blockOf(axis, 0u);
    uint ty = liquidgrid_blockOf(axis, 1u);
    uint tz = liquidgrid_blockOf(axis, 2u);
    uint sx = w[liquid_cells];
    uint sy = w[liquid_cells + 1u];
    uint sz = w[liquid_cells + 2u];
    if (axis == 0u) {
        sx = sx + 1u;
    }
    if (axis == 1u) {
        sy = sy + 1u;
    }
    if (axis == 2u) {
        sz = sz + 1u;
    }
    float fx = real_of(t[tx + liquidgrid_kernelShift]);
    float fy = real_of(t[ty + liquidgrid_kernelShift]);
    float fz = real_of(t[tz + liquidgrid_kernelShift]);
    uint field = w[liquid_faceAt + axis];
    uint toBefore = w[liquid_faceCount + axis] * liquid_faceBefore;
    uint a0 = liquidgrid_startOf(t[tx]);
    uint a1 = liquidgrid_stopOf(t[tx], sx);
    uint b0 = liquidgrid_startOf(t[ty]);
    uint b1 = liquidgrid_stopOf(t[ty], sy);
    uint c0 = liquidgrid_startOf(t[tz]);
    uint c1 = liquidgrid_stopOf(t[tz], sz);
    float sum = 0.0f;
    float v = 0.0f;
    float d = 0.0f;
    float mx = 0.0f;
    float my = 0.0f;
    float mz = 0.0f;
    float px = 0.0f;
    float py = 0.0f;
    float pz = 0.0f;
    for (uint c = c0, c_end = c1; c < c_end; c++) {
        float wz = real_of(t[tz + liquidgrid_kernelWeights + c]);
        float oz = float(c) - fz;
        for (uint b = b0, b_end = b1; b < b_end; b++) {
            float wy = real_of(t[ty + liquidgrid_kernelWeights + b]) * wz;
            float oy = float(b) - fy;
            uint row = field + ((t[tz] + c) * sy + t[ty] + b) * sx + t[tx];
            float rs = 0.0f;
            float rv = 0.0f;
            for (uint a = a0, a_end = a1; a < a_end; a++) {
                float m = real_of(t[tx + liquidgrid_kernelWeights + a]) * wy;
                float q = m * real_of(w[row + a]);
                float ox = float(a) - fx;
                rs = rs + m;
                rv = rv + q;
                mx = mx + q * ox;
                px = px + m * ox;
                if (wantChange) {
                    d = d + q - m * real_of(w[row + a + toBefore]);
                }
            }
            sum = sum + rs;
            v = v + rv;
            my = my + rv * oy;
            mz = mz + rv * oz;
            py = py + rs * oy;
            pz = pz + rs * oz;
        }
    }
    if (sum <= 1e-12f) {
        return liquidgrid_Read{0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }
    v = v / sum;
    if (!wantSlope) {
        return liquidgrid_Read{v, d / sum, 0.0f, 0.0f, 0.0f};
    }
    float k = 4.0f * real_of(w[liquid_inverseCell]);
    return liquidgrid_Read{v, d / sum, (mx - v * px) * k, (my - v * py) * k, (mz - v * pz) * k};
}

static liquidsolid_Hit liquidsolid_hitAt(float3 p, float3 v) {
    return liquidsolid_Hit{p.x, p.y, p.z, v.x, v.y, v.z};
}

template <typename W_>
static float3 liquid_turned(W_ w, uint at, float3 v) {
    uint t = at + liquid_solidTurn;
    return float3(real_of(w[t]) * v.x + real_of(w[t + 1u]) * v.y + real_of(w[t + 2u]) * v.z, real_of(w[t + 3u]) * v.x + real_of(w[t + 4u]) * v.y + real_of(w[t + 5u]) * v.z, real_of(w[t + 6u]) * v.x + real_of(w[t + 7u]) * v.y + real_of(w[t + 8u]) * v.z);
}

template <typename W_>
static float3 liquid_toWorld(W_ w, uint at, float3 p) {
    return vec_add(liquid_read(w, at + liquid_solidPlace), liquid_turned(w, at, p));
}

template <typename W_>
static float3 liquidsolid_slide(W_ w, uint at, float3 p, float3 n, float3 v) {
    float3 own = liquid_speedAt(w, at, p);
    float3 rel = vec_sub(v, own);
    float into = vec_dot(rel, n);
    if (into >= 0.0f) {
        return v;
    }
    float keep = 1.0f - num_clamp01(real_of(w[at + liquid_friction]));
    return vec_add(own, vec_mul(vec_sub(rel, vec_mul(n, into)), keep));
}

template <typename W_>
far_call static liquidsolid_Hit liquidsolid_rest(W_ w, uint at, float3 p, float3 n, float3 v) {
    float3 q = liquid_toWorld(w, at, p);
    return liquidsolid_hitAt(q, liquidsolid_slide(w, at, q, liquid_turned(w, at, n), v));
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
static liquidsolid_Hit liquidsolid_collideCup(W_ w, uint at, float3 from, float3 to, float3 v) {
    float h = real_of(w[liquid_cellSize]);
    float inner = real_of(w[at + liquid_solidSizes]);
    float wall = real_of(w[at + liquid_solidSizes + 1u]);
    float outer = inner + wall;
    float height = real_of(w[at + liquid_solidSizes + 2u]);
    float thick = real_of(w[at + liquid_solidSizes + 3u]);
    float margin = num_max(num_min(0.02f * h, 0.2f * num_min(wall, num_min(thick, inner))), 1e-05f);
    float3 a = liquid_toLocal(w, at, from);
    float3 b = liquid_toLocal(w, at, to);
    if (a.y > height && b.y <= height) {
        float3 r = vec_add(a, vec_mul(vec_sub(b, a), (a.y - height) / (a.y - b.y)));
        float across = sqrt(r.x * r.x + r.z * r.z);
        if (across >= inner && across <= outer) {
            return liquidsolid_rest(w, at, float3(r.x, height + margin, r.z), float3(0.0f, 1.0f, 0.0f), v);
        }
        a = r;
    }
    float ra = sqrt(a.x * a.x + a.z * a.z);
    float rb = sqrt(b.x * b.x + b.z * b.z);
    if ((ra < inner && a.y >= thick) && a.y <= height + 1e-06f) {
        float most = num_max(inner - margin, 0.0f);
        liquidsolid_Hit out = liquidsolid_hitAt(to, v);
        float x = b.x;
        float y = b.y;
        float z = b.z;
        if (rb > most) {
            bool over = false;
            if (b.y > height && rb - ra > 1e-09f) {
                over = a.y + (b.y - a.y) * num_clamp01((inner - ra) / (rb - ra)) > height;
            }
            if (!over) {
                float rx = 1.0f;
                float rz = 0.0f;
                if (rb > 1e-09f) {
                    rx = b.x / rb;
                    rz = b.z / rb;
                }
                x = rx * most;
                z = rz * most;
                out = liquidsolid_rest(w, at, float3(x, y, z), float3(0.0f - rx, 0.0f, 0.0f - rz), v);
            }
        }
        if (y < thick + margin) {
            out = liquidsolid_rest(w, at, float3(x, thick + margin, z), float3(0.0f, 1.0f, 0.0f), float3(out.vx, out.vy, out.vz));
        }
        return out;
    }
    float most = outer + margin;
    if ((a.y <= 0.0f && b.y > 0.0f - margin) && rb < most) {
        return liquidsolid_rest(w, at, float3(b.x, 0.0f - margin, b.z), float3(0.0f, -1.0f, 0.0f), v);
    }
    if ((ra >= outer && b.y >= 0.0f - margin) && b.y <= height) {
        if (rb < most) {
            float rx = a.x / num_max(ra, 1e-09f);
            float rz = a.z / num_max(ra, 1e-09f);
            if (rb > 1e-09f) {
                rx = b.x / rb;
                rz = b.z / rb;
            }
            return liquidsolid_rest(w, at, float3(rx * most, b.y, rz * most), float3(rx, 0.0f, rz), v);
        }
        float dx = b.x - a.x;
        float dz = b.z - a.z;
        float qa = dx * dx + dz * dz;
        if (qa > 1e-12f) {
            float qb = 2.0f * (a.x * dx + a.z * dz);
            float disc = qb * qb - 4.0f * qa * (a.x * a.x + a.z * a.z - most * most);
            if (disc >= 0.0f) {
                float t = (0.0f - qb - sqrt(disc)) / (2.0f * qa);
                if (t >= 0.0f && t <= 1.0f) {
                    float3 p = vec_add(a, vec_mul(vec_sub(b, a), t));
                    if (p.y >= 0.0f && p.y <= height) {
                        float r = num_max(sqrt(p.x * p.x + p.z * p.z), 1e-09f);
                        return liquidsolid_rest(w, at, float3(p.x / r * most, p.y, p.z / r * most), float3(p.x / r, 0.0f, p.z / r), v);
                    }
                }
            }
        }
    }
    float d = liquid_distance(w, at, b);
    if (d < margin) {
        float3 n = liquid_normal(w, at, b, 0.25f * margin);
        return liquidsolid_rest(w, at, vec_add(b, vec_mul(n, margin - d)), n, v);
    }
    return liquidsolid_hitAt(to, v);
}

static uint liquid_least(uint a, uint b) {
    if (a < b) {
        return a;
    }
    return b;
}

template <typename W_>
static liquidsolid_Hit liquidsolid_collideShape(W_ w, uint at, float3 from, float3 to, float3 v) {
    float h = real_of(w[liquid_cellSize]);
    float margin = 0.001f * h;
    float3 a = liquid_toLocal(w, at, from);
    float3 b = liquid_toLocal(w, at, to);
    float3 p = b;
    float d = liquid_distance(w, at, b);
    float long_ = vec_length(vec_sub(b, a));
    if (long_ > 0.25f * h) {
        uint samples = liquid_least(uint(num_ceil(long_ / (0.25f * h))), 8u);
        uint s = 1u;
        while (s <= samples) {
            float3 q = vec_add(a, vec_mul(vec_sub(b, a), float(s) / float(samples)));
            float e = liquid_distance(w, at, q);
            if (e < margin) {
                p = q;
                d = e;
                s = samples;
            }
            s = s + 1u;
        }
    }
    if (d < margin) {
        float3 n = liquid_normal(w, at, p, num_min(0.0001f, 0.05f * h));
        return liquidsolid_rest(w, at, vec_add(p, vec_mul(n, margin - d)), n, v);
    }
    return liquidsolid_hitAt(to, v);
}

template <typename W_>
static liquidsolid_Hit liquidsolid_collide(W_ w, float3 from, float3 to, float3 v) {
    liquidsolid_Hit out = liquidsolid_hitAt(to, v);
    for (uint s = 0u, s_end = w[liquid_solids]; s < s_end; s++) {
        uint at = liquid_solidWord(s, w);
        float3 p = float3(out.x, out.y, out.z);
        float3 u = float3(out.vx, out.vy, out.vz);
        if (w[at + liquid_solidShape] == 3u) {
            out = liquidsolid_collideCup(w, at, from, p, u);
        } else {
            out = liquidsolid_collideShape(w, at, from, p, u);
        }
    }
    float eps = 0.001f * real_of(w[liquid_cellSize]);
    float3 lo = liquid_read(w, liquid_origin);
    float3 hi = liquid_corner(w);
    uint closed = w[liquid_walls];
    if (((closed & liquid_wallLeft) != 0u) && out.x < lo.x + eps) {
        out.x = lo.x + eps;
        out.vx = num_max(out.vx, 0.0f);
    }
    if (((closed & liquid_wallRight) != 0u) && out.x > hi.x - eps) {
        out.x = hi.x - eps;
        out.vx = num_min(out.vx, 0.0f);
    }
    if (((closed & liquid_wallFloor) != 0u) && out.y < lo.y + eps) {
        out.y = lo.y + eps;
        out.vy = num_max(out.vy, 0.0f);
    }
    if (((closed & liquid_wallCeiling) != 0u) && out.y > hi.y - eps) {
        out.y = hi.y - eps;
        out.vy = num_min(out.vy, 0.0f);
    }
    if (((closed & liquid_wallBack) != 0u) && out.z < lo.z + eps) {
        out.z = lo.z + eps;
        out.vz = num_max(out.vz, 0.0f);
    }
    if (((closed & liquid_wallFront) != 0u) && out.z > hi.z - eps) {
        out.z = hi.z - eps;
        out.vz = num_min(out.vz, 0.0f);
    }
    return out;
}

template <typename W_>
static void liquid_write(W_ w, uint at, float3 v) {
    w[at] = word_of(v.x);
    w[at + 1u] = word_of(v.y);
    w[at + 2u] = word_of(v.z);
}

template <typename W_, typename SUMS__>
static void liquidgrid_k_carry(W_ w, SUMS__ sums_, float dt, uint index_, uint total_) {
    float blend = real_of(w[liquid_flip]);
    bool slopes = w[liquid_affine] != 0u;
    float3 lo = liquid_read(w, liquid_origin);
    float3 hi = liquid_corner(w);
    float pad = 0.5f * real_of(w[liquid_cellSize]);
    uint t[6u * liquidgrid_kernelWords] = {};
    uint at_ = index_;
    uint kept = 0u;
    uint q = at_;
    uint at = liquid_word(w, q);
    float3 p = liquid_read(w, at);
    float3 old = liquid_read(w, at + liquid_particleSpeed);
    liquidgrid_kernels(w, p, t);
    liquidgrid_Read x = liquidgrid_gather(w, t, 0u, blend > 0.0f, slopes);
    liquidgrid_Read y = liquidgrid_gather(w, t, 1u, blend > 0.0f, slopes);
    liquidgrid_Read z = liquidgrid_gather(w, t, 2u, blend > 0.0f, slopes);
    float3 v = float3(x.speed, y.speed, z.speed);
    if (blend > 0.0f) {
        v = vec_add(vec_mul(v, 1.0f - blend), vec_mul(vec_add(old, float3(x.change, y.change, z.change)), blend));
    }
    float3 a = liquid_flowAt(w, p);
    float3 b = liquid_flowAt(w, vec_add(p, vec_mul(a, 0.5f * dt)));
    float3 c = liquid_flowAt(w, vec_add(p, vec_mul(b, 0.75f * dt)));
    float3 to = float3(p.x + (a.x * 2.0f + b.x * 3.0f + c.x * 4.0f) / 9.0f * dt, p.y + (a.y * 2.0f + b.y * 3.0f + c.y * 4.0f) / 9.0f * dt, p.z + (a.z * 2.0f + b.z * 3.0f + c.z * 4.0f) / 9.0f * dt);
    liquidsolid_Hit hit = liquidsolid_collide(w, p, to, v);
    if (((((hit.x >= lo.x - pad && hit.x <= hi.x + pad) && hit.y >= lo.y - pad) && hit.y <= hi.y + pad) && hit.z >= lo.z - pad) && hit.z <= hi.z + pad) {
        uint into = at;
        liquid_write(w, into, float3(hit.x, hit.y, hit.z));
        liquid_write(w, into + liquid_particleSpeed, float3(hit.vx, hit.vy, hit.vz));
        liquid_write(w, into + liquid_particleAffine, float3(x.x, x.y, x.z));
        liquid_write(w, into + liquid_particleAffine + 3u, float3(y.x, y.y, y.z));
        liquid_write(w, into + liquid_particleAffine + 6u, float3(z.x, z.y, z.z));
        w[into + liquid_particleMass] = w[at + liquid_particleMass];
        kept = kept + 1u;
    }
    sums_[0u * total_ + index_] = kept;
}

template <typename W_>
static float liquidtension_gap(W_ w, float3 p, float x, float y, float z) {
    liquid_Near a = liquid_nearest(w, float3(p.x + x, p.y + y, p.z + z));
    liquid_Near b = liquid_nearest(w, float3(p.x - x, p.y - y, p.z - z));
    return a.distance - b.distance;
}

template <typename W_>
far_call static liquidtension_Wall liquidtension_nearestWall(W_ w, float3 p) {
    float3 lo = liquid_read(w, liquid_origin);
    float3 hi = liquid_corner(w);
    uint closed = w[liquid_walls];
    liquidtension_Wall out = liquidtension_Wall{real_of(w[liquid_farValue]), 0.0f, 1.0f, 0.0f};
    if (((closed & liquid_wallLeft) != 0u) && p.x - lo.x < out.distance) {
        out = liquidtension_Wall{p.x - lo.x, 1.0f, 0.0f, 0.0f};
    }
    if (((closed & liquid_wallRight) != 0u) && hi.x - p.x < out.distance) {
        out = liquidtension_Wall{hi.x - p.x, -1.0f, 0.0f, 0.0f};
    }
    if (((closed & liquid_wallFloor) != 0u) && p.y - lo.y < out.distance) {
        out = liquidtension_Wall{p.y - lo.y, 0.0f, 1.0f, 0.0f};
    }
    if (((closed & liquid_wallCeiling) != 0u) && hi.y - p.y < out.distance) {
        out = liquidtension_Wall{hi.y - p.y, 0.0f, -1.0f, 0.0f};
    }
    if (((closed & liquid_wallBack) != 0u) && p.z - lo.z < out.distance) {
        out = liquidtension_Wall{p.z - lo.z, 0.0f, 0.0f, 1.0f};
    }
    if (((closed & liquid_wallFront) != 0u) && hi.z - p.z < out.distance) {
        out = liquidtension_Wall{hi.z - p.z, 0.0f, 0.0f, -1.0f};
    }
    if (w[liquid_solids] > 0u) {
        liquid_Near near = liquid_nearest(w, p);
        if (near.owner > 0u && near.distance < out.distance) {
            float e = num_max(0.05f * real_of(w[liquid_cellSize]), 1e-05f);
            float3 n = liquid_unitOr(float3(liquidtension_gap(w, p, e, 0.0f, 0.0f), liquidtension_gap(w, p, 0.0f, e, 0.0f), liquidtension_gap(w, p, 0.0f, 0.0f, e)), float3(out.x, out.y, out.z));
            out = liquidtension_Wall{near.distance, n.x, n.y, n.z};
        }
    }
    return out;
}

template <typename W_>
static float liquidtension_levelBeside(W_ w, uint c, bool inside, uint other) {
    if (inside) {
        return real_of(w[w[liquid_levelAt] + other]);
    }
    return real_of(w[w[liquid_levelAt] + c]);
}

template <typename W_, typename PUSH3_>
static void liquidtension_k_adhereField(W_ w, PUSH3_ push3, uint index_) {
    float strength = real_of(w[liquid_adhesion]);
    uint nx = w[liquid_cells];
    uint ny = w[liquid_cells + 1u];
    uint nz = w[liquid_cells + 2u];
    uint nxy = nx * ny;
    float h = real_of(w[liquid_cellSize]);
    float reach = 1.5f * h;
    uint level = w[liquid_levelAt];
    float cosine = num_cos(real_of(w[liquid_contactAngle]));
    uint at_ = index_;
    uint i = at_ % (nx);
    at_ = at_ / (nx);
    uint j = at_ % (ny);
    at_ = at_ / (ny);
    uint k = at_;
    uint c = (k * ny + j) * nx + i;
    float own = real_of(w[level + c]);
    if (own <= reach) {
        liquidtension_Wall near = liquidtension_nearestWall(w, liquid_center(w, i, j, k));
        if (near.distance < reach && near.distance >= -0.5f * h) {
            float3 wall = float3(near.x, near.y, near.z);
            float share = num_clamp01(1.0f - num_max(near.distance, 0.0f) / reach);
            float3 a = vec_mul(wall, 0.0f - strength * 0.5f * (1.0f + cosine) * share);
            if (num_abs(own) < reach) {
                float x = liquidtension_levelBeside(w, c, i + 1u < nx, c + 1u) - liquidtension_levelBeside(w, c, i > 0u, c - 1u);
                float y = liquidtension_levelBeside(w, c, j + 1u < ny, c + nx) - liquidtension_levelBeside(w, c, j > 0u, c - nx);
                float z = liquidtension_levelBeside(w, c, k + 1u < nz, c + nxy) - liquidtension_levelBeside(w, c, k > 0u, c - nxy);
                float3 g = vec_mul(float3(x, y, z), 0.5f / h);
                if (vec_length(g) > 0.0001f) {
                    float3 n = vec_mul(g, 1.0f / vec_length(g));
                    float now = vec_dot(n, wall);
                    float3 t = vec_sub(n, vec_mul(wall, now));
                    if (vec_length(t) > 0.0001f) {
                        a = vec_add(a, vec_mul(t, strength * share * (1.0f - num_abs(own) / reach) * (cosine - now) / vec_length(t)));
                    }
                }
            }
            vec_store(push3, 3u * c, a);
        }
    }
}

template <typename W_, typename PUSH3_>
static void liquidtension_k_adhereFaces(W_ w, PUSH3_ push3, float dt, uint axis, uint index_) {
    uint nx = w[liquid_cells];
    uint ny = w[liquid_cells + 1u];
    uint nxy = nx * ny;
    uint size[3u] = {};
    for (uint a = 0u; a < 3u; a++) {
        size[a] = w[liquid_cells + a];
    }
    uint last = size[axis];
    size[axis] = last + 1u;
    uint stride = 1u;
    if (axis == 1u) {
        stride = nx;
    }
    if (axis == 2u) {
        stride = nxy;
    }
    uint f = w[liquid_faceAt + axis];
    uint at_ = index_;
    f = f + index_;
    uint i = at_ % (size[0u]);
    at_ = at_ / (size[0u]);
    uint j = at_ % (size[1u]);
    at_ = at_ / (size[1u]);
    uint k = at_;
    if (real_of(w[f + w[liquid_faceCount + axis] * liquid_faceArea]) > 0.0f) {
        uint n = i;
        if (axis == 1u) {
            n = j;
        }
        if (axis == 2u) {
            n = k;
        }
        uint c = (k * ny + j) * nx + i;
        float a = 0.0f;
        if (n > 0u) {
            a = real_of(push3[3u * (c - stride) + axis]);
        }
        if (n < last) {
            a = a + real_of(push3[3u * c + axis]);
        }
        if (n > 0u && n < last) {
            a = 0.5f * a;
        }
        w[f] = word_of(real_of(w[f]) + a * dt);
    }
}

template <typename W_, typename S_>
static void liquidtension_k_tensionDry(W_ w, S_ s, float shift, uint index_) {
    uint nx = w[liquid_cells];
    uint ny = w[liquid_cells + 1u];
    uint nz = w[liquid_cells + 2u];
    uint nxy = nx * ny;
    uint level = w[liquid_levelAt];
    uint solid = w[liquid_solidAt];
    uint at_ = index_;
    uint i = at_ % (nx);
    at_ = at_ / (nx);
    uint j = at_ % (ny);
    at_ = at_ / (ny);
    uint k = at_;
    uint c = (k * ny + j) * nx + i;
    if (real_of(w[solid + c]) < 0.0f) {
        float sum = 0.0f;
        uint near = 0u;
        for (uint side = 0u; side < 6u; side++) {
            bool ok = false;
            uint o = c;
            if ((side == 0u) && i > 0u) {
                ok = true;
                o = c - 1u;
            }
            if ((side == 1u) && i + 1u < nx) {
                ok = true;
                o = c + 1u;
            }
            if ((side == 2u) && j > 0u) {
                ok = true;
                o = c - nx;
            }
            if ((side == 3u) && j + 1u < ny) {
                ok = true;
                o = c + nx;
            }
            if ((side == 4u) && k > 0u) {
                ok = true;
                o = c - nxy;
            }
            if ((side == 5u) && k + 1u < nz) {
                ok = true;
                o = c + nxy;
            }
            if (ok && real_of(w[solid + o]) >= 0.0f) {
                sum = sum + real_of(w[level + o]);
                near = near + 1u;
            }
        }
        if (near > 0u) {
            s[c] = word_of(sum / float(near) - shift);
        }
    }
}

template <typename S_>
static float liquidtension_beside(S_ s, uint c, bool inside, uint other, uint wall, float shift) {
    if (inside) {
        return real_of(s[other]);
    }
    if (wall != 0u) {
        return real_of(s[c]) - shift;
    }
    return real_of(s[c]);
}

template <typename W_, typename S_, typename T_>
static void liquidtension_k_tensionSmooth(W_ w, S_ s, T_ t, float shift, uint index_) {
    uint nx = w[liquid_cells];
    uint ny = w[liquid_cells + 1u];
    uint nz = w[liquid_cells + 2u];
    uint nxy = nx * ny;
    uint closed = w[liquid_walls];
    uint at_ = index_;
    uint i = at_ % (nx);
    at_ = at_ / (nx);
    uint j = at_ % (ny);
    at_ = at_ / (ny);
    uint k = at_;
    uint c = (k * ny + j) * nx + i;
    float v = 6.0f * real_of(s[c]);
    v = v + liquidtension_beside(s, c, i > 0u, c - 1u, closed & liquid_wallLeft, shift);
    v = v + liquidtension_beside(s, c, i + 1u < nx, c + 1u, closed & liquid_wallRight, shift);
    v = v + liquidtension_beside(s, c, j > 0u, c - nx, closed & liquid_wallFloor, shift);
    v = v + liquidtension_beside(s, c, j + 1u < ny, c + nx, closed & liquid_wallCeiling, shift);
    v = v + liquidtension_beside(s, c, k > 0u, c - nxy, closed & liquid_wallBack, shift);
    v = v + liquidtension_beside(s, c, k + 1u < nz, c + nxy, closed & liquid_wallFront, shift);
    t[c] = word_of(v / 12.0f);
}

template <typename W_>
static bool liquidtension_angled(W_ w) {
    return num_abs(real_of(w[liquid_contactAngle]) - 1.5707963267948966f) > 0.0001f;
}

template <typename W_>
static float liquidtension_shiftOf(W_ w) {
    if (!liquidtension_angled(w)) {
        return 0.0f;
    }
    return real_of(w[liquid_cellSize]) * num_cos(real_of(w[liquid_contactAngle]));
}

static float3 liquidtension_bend(float3 n, float3 wall, float cosine, float sine, float share) {
    float3 t = vec_sub(n, vec_mul(wall, vec_dot(n, wall)));
    float long_ = vec_length(t);
    if (long_ < 1e-05f) {
        return n;
    }
    float3 want = vec_add(vec_mul(wall, cosine), vec_mul(t, sine / long_));
    return liquid_unitOr(vec_add(vec_mul(n, 1.0f - share), vec_mul(want, share)), n);
}

template <typename W_, typename S_, typename OUT_>
static void liquidtension_k_tensionNormals(W_ w, S_ s, OUT_ out, uint index_) {
    uint nx = w[liquid_cells];
    uint ny = w[liquid_cells + 1u];
    uint nz = w[liquid_cells + 2u];
    uint nxy = nx * ny;
    float h = real_of(w[liquid_cellSize]);
    uint closed = w[liquid_walls];
    bool turned = liquidtension_angled(w);
    float cosine = num_cos(real_of(w[liquid_contactAngle]));
    float sine = num_sin(real_of(w[liquid_contactAngle]));
    float shift = liquidtension_shiftOf(w);
    uint at_ = index_;
    uint i = at_ % (nx);
    at_ = at_ / (nx);
    uint j = at_ % (ny);
    at_ = at_ / (ny);
    uint k = at_;
    uint c = (k * ny + j) * nx + i;
    if (num_abs(real_of(w[w[liquid_levelAt] + c])) <= 3.0f * h) {
        float x = liquidtension_beside(s, c, i + 1u < nx, c + 1u, closed & liquid_wallRight, shift) - liquidtension_beside(s, c, i > 0u, c - 1u, closed & liquid_wallLeft, shift);
        float y = liquidtension_beside(s, c, j + 1u < ny, c + nx, closed & liquid_wallCeiling, shift) - liquidtension_beside(s, c, j > 0u, c - nx, closed & liquid_wallFloor, shift);
        float z = liquidtension_beside(s, c, k + 1u < nz, c + nxy, closed & liquid_wallFront, shift) - liquidtension_beside(s, c, k > 0u, c - nxy, closed & liquid_wallBack, shift);
        float3 g = vec_mul(float3(x, y, z), 0.5f / h);
        float long_ = vec_length(g);
        if (long_ >= 0.0001f) {
            float3 n = vec_mul(g, 1.0f / long_);
            if (turned) {
                liquidtension_Wall wall = liquidtension_nearestWall(w, liquid_center(w, i, j, k));
                if (wall.distance < 1.5f * h) {
                    float share = num_clamp01(1.0f - num_max(wall.distance, 0.0f) / (1.5f * h));
                    n = liquidtension_bend(n, float3(wall.x, wall.y, wall.z), cosine, sine, share);
                }
            }
            vec_store(out, 3u * c, n);
        }
    }
}

template <typename A_>
static float3 liquidtension_loadV(A_ a, uint c) {
    return float3(real_of(a[3u * c]), real_of(a[3u * c + 1u]), real_of(a[3u * c + 2u]));
}

template <typename M_>
static float liquidtension_sideNormal(M_ m, uint c, bool inside, uint other, uint wall, uint axis, float into, float cosine, float sine) {
    float3 own = liquidtension_loadV(m, c);
    float3 n = own;
    if (inside) {
        n = liquidtension_loadV(m, other);
        if (vec_dot(n, n) <= 0.25f) {
            n = own;
        }
    } else if (wall != 0u) {
        float3 d = float3(0.0f, 0.0f, into);
        if (axis == 0u) {
            d = float3(into, 0.0f, 0.0f);
        }
        if (axis == 1u) {
            d = float3(0.0f, into, 0.0f);
        }
        n = liquidtension_bend(own, d, cosine, sine, 1.0f);
    }
    if (axis == 0u) {
        return n.x;
    }
    if (axis == 1u) {
        return n.y;
    }
    return n.z;
}

template <typename W_, typename M_, typename OUT_>
static void liquidtension_k_tensionCurve(W_ w, M_ m, OUT_ out, uint index_) {
    uint nx = w[liquid_cells];
    uint ny = w[liquid_cells + 1u];
    uint nz = w[liquid_cells + 2u];
    uint nxy = nx * ny;
    float h = real_of(w[liquid_cellSize]);
    uint closed = 0u;
    if (liquidtension_angled(w)) {
        closed = w[liquid_walls];
    }
    float cosine = num_cos(real_of(w[liquid_contactAngle]));
    float sine = num_sin(real_of(w[liquid_contactAngle]));
    uint at_ = index_;
    uint i = at_ % (nx);
    at_ = at_ / (nx);
    uint j = at_ % (ny);
    at_ = at_ / (ny);
    uint k = at_;
    uint c = (k * ny + j) * nx + i;
    float3 own = liquidtension_loadV(m, c);
    if (num_abs(real_of(w[w[liquid_levelAt] + c])) <= 2.5f * h && vec_dot(own, own) >= 0.25f) {
        float x = liquidtension_sideNormal(m, c, i + 1u < nx, c + 1u, closed & liquid_wallRight, 0u, -1.0f, cosine, sine) - liquidtension_sideNormal(m, c, i > 0u, c - 1u, closed & liquid_wallLeft, 0u, 1.0f, cosine, sine);
        float y = liquidtension_sideNormal(m, c, j + 1u < ny, c + nx, closed & liquid_wallCeiling, 1u, -1.0f, cosine, sine) - liquidtension_sideNormal(m, c, j > 0u, c - nx, closed & liquid_wallFloor, 1u, 1.0f, cosine, sine);
        float z = liquidtension_sideNormal(m, c, k + 1u < nz, c + nxy, closed & liquid_wallFront, 2u, -1.0f, cosine, sine) - liquidtension_sideNormal(m, c, k > 0u, c - nxy, closed & liquid_wallBack, 2u, 1.0f, cosine, sine);
        float v = (x + y + z) * 0.5f / h;
        if (v - v == 0.0f) {
            out[c] = word_of(num_clamp(v, -2.0f / h, 2.0f / h));
        }
    }
}

template <typename W_, typename FILL_, typename SUMS__>
static void liquidviscosity_k_wetShare(W_ w, FILL_ fill, SUMS__ sums_, uint index_, uint total_) {
    uint at_ = index_;
    bool wet = false;
    uint c = at_;
    float x = num_clamp01(0.5f - real_of(w[w[liquid_levelAt] + c]) * real_of(w[liquid_inverseCell]));
    fill[c] = word_of(x);
    if (x > 0.0001f) {
        wet = true;
    }
    if (wet) {
        sums_[0u * total_ + index_] = 1u;
    } else {
        sums_[0u * total_ + index_] = 0u;
    }
}

static float liquidviscosity_positive(float x) {
    if (x > 0.0f && fluid_finite(x)) {
        return x;
    }
    return 0.0f;
}

static float fluid_clampFinite(float x, float low, float high, float other) {
    if (!fluid_finite(x)) {
        return other;
    }
    return num_clamp(x, low, high);
}

template <typename O_>
static float liquidviscosity_viscosityOf(O_ o, float rate) {
    float a = real_of(o[liquid_flowWords]);
    float b = real_of(o[liquid_flowWords + 1u]);
    float c = real_of(o[liquid_flowWords + 2u]);
    float g = liquidviscosity_positive(rate);
    if (o[liquid_flowModel] == 1u) {
        float n = fluid_clampFinite(real_of(o[liquid_flowWords + 3u]), -3e+38f, 3e+38f, 1.0f);
        float e = real_of(o[liquid_flowWords + 4u]);
        if (!(e > 0.001f) || !fluid_finite(e)) {
            e = 2.0f;
        }
        float x = liquidviscosity_positive(c) * g;
        if (x <= 0.0f) {
            return liquidviscosity_positive(a);
        }
        return liquidviscosity_positive(liquidviscosity_positive(b) + (liquidviscosity_positive(a) - liquidviscosity_positive(b)) * num_pow(1.0f + num_pow(x, e), (n - 1.0f) / e));
    }
    if (o[liquid_flowModel] == 2u) {
        float pace = c;
        if (!(c > 1e-06f) || !fluid_finite(c)) {
            pace = 0.001f;
        }
        float x = sqrt(g / pace);
        float share = 0.0f;
        if (x < 0.0001f) {
            share = (1.0f - 0.5f * x + x * x / 6.0f) / sqrt(pace);
        } else {
            share = (1.0f - num_exp(0.0f - x)) / sqrt(g);
        }
        float s = sqrt(liquidviscosity_positive(b)) + sqrt(liquidviscosity_positive(a)) * share;
        return liquidviscosity_positive(s * s);
    }
    return liquidviscosity_positive(real_of(o[liquid_viscosity]));
}

template <typename O_, typename OUT_>
static void liquidviscosity_k_viscosityEven(O_ o, OUT_ out, uint index_) {
    uint v = word_of(liquidviscosity_viscosityOf(o, 0.0f));
    uint at_ = index_;
    uint c = at_;
    out[c] = v;
}

template <typename W_>
static float liquidviscosity_change(W_ w, uint at, uint stride, uint n, uint size, bool low, bool high, float grip) {
    float own = real_of(w[at]);
    float before = own;
    float after = own;
    if (n > 0u) {
        before = real_of(w[at - stride]);
    } else if (low) {
        before = (1.0f - 2.0f * grip) * own;
    }
    if (n + 1u < size) {
        after = real_of(w[at + stride]);
    } else if (high) {
        after = (1.0f - 2.0f * grip) * own;
    }
    return 0.5f * (after - before);
}

template <typename W_, typename O_, typename FILL_, typename OUT_>
static void liquidviscosity_k_viscosityCells(W_ w, O_ o, FILL_ fill, OUT_ out, float grip, uint index_) {
    uint nx = w[liquid_cells];
    uint ny = w[liquid_cells + 1u];
    uint nz = w[liquid_cells + 2u];
    float g = real_of(w[liquid_inverseCell]);
    uint closed = w[liquid_walls];
    bool lx = (closed & liquid_wallLeft) != 0u;
    bool hx = (closed & liquid_wallRight) != 0u;
    bool ly = (closed & liquid_wallFloor) != 0u;
    bool hy = (closed & liquid_wallCeiling) != 0u;
    bool lz = (closed & liquid_wallBack) != 0u;
    bool hz = (closed & liquid_wallFront) != 0u;
    uint nxy = nx * ny;
    uint at_ = index_;
    uint i = at_ % (nx);
    at_ = at_ / (nx);
    uint j = at_ % (ny);
    at_ = at_ / (ny);
    uint k = at_;
    uint c = (k * ny + j) * nx + i;
    if (real_of(fill[c]) > 0.0f) {
        uint u = w[liquid_faceAt] + c + k * ny + j;
        uint v = w[liquid_faceAt + 1u] + c + k * nx;
        uint s = w[liquid_faceAt + 2u] + c;
        float xx = real_of(w[u + 1u]) - real_of(w[u]);
        float yy = real_of(w[v + nx]) - real_of(w[v]);
        float zz = real_of(w[s + nxy]) - real_of(w[s]);
        float uy = liquidviscosity_change(w, u, nx + 1u, j, ny, ly, hy, grip) + liquidviscosity_change(w, u + 1u, nx + 1u, j, ny, ly, hy, grip);
        float vx = liquidviscosity_change(w, v, 1u, i, nx, lx, hx, grip) + liquidviscosity_change(w, v + nx, 1u, i, nx, lx, hx, grip);
        float uz = liquidviscosity_change(w, u, (nx + 1u) * ny, k, nz, lz, hz, grip) + liquidviscosity_change(w, u + 1u, (nx + 1u) * ny, k, nz, lz, hz, grip);
        float wx = liquidviscosity_change(w, s, 1u, i, nx, lx, hx, grip) + liquidviscosity_change(w, s + nxy, 1u, i, nx, lx, hx, grip);
        float vz = liquidviscosity_change(w, v, nx * (ny + 1u), k, nz, lz, hz, grip) + liquidviscosity_change(w, v + nx, nx * (ny + 1u), k, nz, lz, hz, grip);
        float wy = liquidviscosity_change(w, s, nx, j, ny, ly, hy, grip) + liquidviscosity_change(w, s + nxy, nx, j, ny, ly, hy, grip);
        float xy = 0.25f * (uy + vx);
        float xz = 0.25f * (uz + wx);
        float yz = 0.25f * (vz + wy);
        out[c] = word_of(liquidviscosity_viscosityOf(o, g * sqrt(2.0f * (xx * xx + yy * yy + zz * zz + 2.0f * (xy * xy + xz * xz + yz * yz)))));
    }
}

template <typename S_>
static void liquidsystem_plus(S_ s, uint b, uint i, float x) {
    uint at = liquidsystem_head + b * (s[liquidsystem_room] + 1u) + i;
    s[at] = word_of(real_of(s[at]) + x);
}

template <typename S_>
static uint liquidsystem_add(S_ s, float mass, float speed) {
    uint i = s[liquidsystem_count];
    s[liquidsystem_count] = i + 1u;
    liquidsystem_plus(s, liquidsystem_single, i, mass);
    liquidsystem_plus(s, liquidsystem_diagonal, i, mass);
    liquidsystem_plus(s, liquidsystem_right, i, mass * speed);
    liquidsystem_plus(s, liquidsystem_answer, i, speed);
    return i + liquidsystem_unknown;
}

template <typename W_, typename SYS_, typename FILL_, typename OUT_>
static void liquidviscosity_k_faceKinds(W_ w, SYS_ sys, FILL_ fill, OUT_ out, uint axis, uint base, uint index_) {
    uint nx = w[liquid_cells];
    uint ny = w[liquid_cells + 1u];
    uint size[3u] = {};
    for (uint a = 0u; a < 3u; a++) {
        size[a] = w[liquid_cells + a];
    }
    uint last = size[axis];
    size[axis] = last + 1u;
    uint stride = 1u;
    if (axis == 1u) {
        stride = nx;
    }
    if (axis == 2u) {
        stride = nx * ny;
    }
    uint faces = w[liquid_faceCount + axis];
    uint at = w[liquid_faceAt + axis];
    uint level = w[liquid_levelAt];
    uint row = nx + 1u;
    uint sheet = row * (ny + 1u);
    uint d1 = 1u;
    uint d2 = sheet;
    if (axis == 0u) {
        d1 = row;
    }
    if (axis == 2u) {
        d2 = row;
    }
    uint f = 0u;
    uint at_ = index_;
    f = f + index_;
    uint i = at_ % (size[0u]);
    at_ = at_ / (size[0u]);
    uint j = at_ % (size[1u]);
    at_ = at_ / (size[1u]);
    uint k = at_;
    float area = real_of(w[at + faces * liquid_faceArea + f]);
    float deep = 1.0f;
    if (w[liquid_solids] > 0u && area < 1.0f) {
        uint c = w[liquid_nodeAt] + k * sheet + j * row + i;
        deep = real_of(w[c]) + real_of(w[c + d1]) + real_of(w[c + d2]) + real_of(w[c + d1 + d2]);
    }
    if (area <= 0.0f || (area < 0.5f && deep < 0.0f)) {
        out[2u * f] = liquidsystem_solid;
        out[2u * f + 1u] = w[at + faces * liquid_faceSolid + f];
    } else {
        uint n = i;
        if (axis == 1u) {
            n = j;
        }
        if (axis == 2u) {
            n = k;
        }
        uint c = (k * ny + j) * nx + i;
        float mass = 0.0f;
        bool wet = w[at + faces * liquid_faceValid + f] != 0u;
        if (n > 0u) {
            mass = real_of(fill[c - stride]);
            if (real_of(w[level + c - stride]) < 0.0f) {
                wet = true;
            }
        }
        if (n < last) {
            mass = mass + real_of(fill[c]);
            if (real_of(w[level + c]) < 0.0f) {
                wet = true;
            }
        }
        if (0.5f * mass > 0.0001f && wet) {
            out[2u * f] = liquid_unknown(sys, base + f, 0.5f * mass, real_of(w[at + f]));
        }
    }
}

template <typename W_, typename FILL_, typename MU_, typename U_, typename V_, typename S_, typename SYS_, typename PAIRS_>
static void liquidviscosity_k_cellSprings(W_ w, FILL_ fill, MU_ mu, U_ u, V_ v, S_ s, SYS_ sys, PAIRS_ pairs, float dt, uint index_) {
    uint nx = w[liquid_cells];
    uint ny = w[liquid_cells + 1u];
    uint nxy = nx * ny;
    float h = real_of(w[liquid_cellSize]);
    float alpha = dt / (real_of(w[liquid_density]) * h * h);
    uint at_ = index_;
    uint i = at_ % (nx);
    at_ = at_ / (nx);
    uint j = at_ % (ny);
    at_ = at_ / (ny);
    uint k = at_;
    uint c = (k * ny + j) * nx + i;
    if (real_of(fill[c]) > 0.0f) {
        float m = 2.0f * alpha * real_of(fill[c]) * real_of(mu[c]);
        uint iu = 2u * (c + k * ny + j);
        uint iv = 2u * (c + k * nx);
        uint is = 2u * c;
        liquidsystem_pair(sys, pairs + SPRING * (3u * index_ + 0u), u[iu + 2u], u[iu + 3u], u[iu], u[iu + 1u], m);
        liquidsystem_pair(sys, pairs + SPRING * (3u * index_ + 1u), v[iv + 2u * nx], v[iv + 2u * nx + 1u], v[iv], v[iv + 1u], m);
        liquidsystem_pair(sys, pairs + SPRING * (3u * index_ + 2u), s[is + 2u * nxy], s[is + 2u * nxy + 1u], s[is], s[is + 1u], m);
    }
}

template <typename FILL_, typename MU_>
static float liquidviscosity_mean4(FILL_ fill, MU_ mu, uint a, uint b, uint c, uint d, float other) {
    float x = real_of(fill[a]);
    float y = real_of(fill[b]);
    float z = real_of(fill[c]);
    float t = real_of(fill[d]);
    if (x + y + z + t > 1e-12f) {
        return (x * real_of(mu[a]) + y * real_of(mu[b]) + z * real_of(mu[c]) + t * real_of(mu[d])) / (x + y + z + t);
    }
    return other;
}

template <typename FILL_, typename MU_>
static float liquidviscosity_mean2(FILL_ fill, MU_ mu, uint a, uint b, float other) {
    float x = real_of(fill[a]);
    float y = real_of(fill[b]);
    if (x + y > 1e-12f) {
        return (x * real_of(mu[a]) + y * real_of(mu[b])) / (x + y);
    }
    return other;
}

template <typename SYS_, typename P_, typename FIRST_, typename SECOND_, typename FILL_, typename MU_, typename SPRINGS_>
static void liquidviscosity_k_edgeSprings(SYS_ sys, P_ p, FIRST_ first, SECOND_ second, FILL_ fill, MU_ mu, SPRINGS_ springs, float alpha, float grip, float other, uint from, uint index_) {
    uint na = p[liquidviscosity_sizeA];
    uint nb = p[liquidviscosity_sizeB];
    uint at_ = index_;
    uint a = at_ % (na + 1u);
    at_ = at_ / (na + 1u);
    uint b = at_ % (nb + 1u);
    at_ = at_ / (nb + 1u);
    uint s = at_;
    uint cs = s * p[liquidviscosity_cellS];
    uint fs = s * p[liquidviscosity_firstS];
    uint gs = s * p[liquidviscosity_secondS];
    bool innerA = a > 0u && a < na;
    bool innerB = b > 0u && b < nb;
    if (innerA && innerB) {
        uint c00 = cs + (b - 1u) * p[liquidviscosity_cellB] + (a - 1u) * p[liquidviscosity_cellA];
        uint c10 = c00 + p[liquidviscosity_cellA];
        uint c01 = c00 + p[liquidviscosity_cellB];
        uint c11 = c01 + p[liquidviscosity_cellA];
        float v = 0.25f * (real_of(fill[c00]) + real_of(fill[c10]) + real_of(fill[c01]) + real_of(fill[c11]));
        if (v > 0.0f) {
            float m = liquidviscosity_mean4(fill, mu, c00, c10, c01, c11, other);
            uint ia = fs + b * p[liquidviscosity_firstB] + a * p[liquidviscosity_firstA];
            uint ib = gs + b * p[liquidviscosity_secondB] + a * p[liquidviscosity_secondA];
            liquidsystem_quad(sys, springs + SPRING * (from + index_), first, ia, ia - p[liquidviscosity_firstB], second, ib, ib - p[liquidviscosity_secondA], alpha * v * m, grip);
        }
    } else if (((b == 0u) && (p[liquidviscosity_wallB0] != 0u)) || ((b == nb) && (p[liquidviscosity_wallB1] != 0u))) {
        uint row = 0u;
        if (b == nb) {
            row = nb - 1u;
        }
        float v = 0.0f;
        float m = 0.0f;
        if (innerA) {
            uint c0 = cs + row * p[liquidviscosity_cellB] + (a - 1u) * p[liquidviscosity_cellA];
            uint c1 = c0 + p[liquidviscosity_cellA];
            v = 0.5f * (real_of(fill[c0]) + real_of(fill[c1]));
            m = liquidviscosity_mean2(fill, mu, c0, c1, other);
        } else if ((a == 0u) && (p[liquidviscosity_wallA0] == 0u)) {
            uint c0 = cs + row * p[liquidviscosity_cellB];
            v = 0.5f * real_of(fill[c0]);
            m = real_of(mu[c0]);
        } else if ((a == na) && (p[liquidviscosity_wallA1] == 0u)) {
            uint c0 = cs + row * p[liquidviscosity_cellB] + (na - 1u) * p[liquidviscosity_cellA];
            v = 0.5f * real_of(fill[c0]);
            m = real_of(mu[c0]);
        }
        if (v > 0.0f) {
            liquid_wall(springs + SPRING * (from + index_), b == nb ? 1u : 0u, first[2u * (fs + row * p[liquidviscosity_firstB] + a * p[liquidviscosity_firstA])], 2.0f * grip * alpha * v * m);
        }
    } else if (innerB) {
        uint row = 0u;
        if (a == na) {
            row = na - 1u;
        }
        uint c0 = cs + (b - 1u) * p[liquidviscosity_cellB] + row * p[liquidviscosity_cellA];
        uint c1 = c0 + p[liquidviscosity_cellB];
        float m = liquidviscosity_mean2(fill, mu, c0, c1, other);
        float v = real_of(fill[c0]) + real_of(fill[c1]);
        if (((a == 0u) && (p[liquidviscosity_wallA0] != 0u)) || ((a == na) && (p[liquidviscosity_wallA1] != 0u))) {
            if (v > 0.0f) {
                liquid_wall(springs + SPRING * (from + index_), a == na ? 3u : 2u, second[2u * (gs + b * p[liquidviscosity_secondB] + row * p[liquidviscosity_secondA])], grip * alpha * v * m);
            }
        } else if (v > 0.0f) {
            uint r0 = fs + b * p[liquidviscosity_firstB] + a * p[liquidviscosity_firstA];
            uint r1 = r0 - p[liquidviscosity_firstB];
            float k = 1.0f;
            if ((first[2u * r0] == liquidsystem_solid) || (first[2u * r1] == liquidsystem_solid)) {
                k = grip;
            }
            liquidsystem_pair(sys, springs + SPRING * (from + index_), first[2u * r0], first[2u * r0 + 1u], first[2u * r1], first[2u * r1 + 1u], k * alpha * 0.25f * v * m);
        }
    }
}

template <typename S_>
static uint liquidsystem_block(S_ s, uint b) {
    return liquidsystem_head + b * (s[liquidsystem_room] + 1u);
}

template <typename W_, typename SYS_, typename CODES_>
static void liquidviscosity_k_faceSpeeds(W_ w, SYS_ sys, CODES_ codes, uint axis, uint index_) {
    uint x = liquidsystem_block(sys, liquidsystem_answer);
    uint faces = w[liquid_faceCount + axis];
    uint at = w[liquid_faceAt + axis];
    uint at_ = index_;
    uint f = at_;
    uint code = codes[2u * f];
    if (code >= liquidsystem_unknown) {
        float v = real_of(sys[x + code - liquidsystem_unknown]);
        if (v - v == 0.0f) {
            w[at + f] = word_of(v);
        }
    } else if (code == liquidsystem_solid) {
        w[at + f] = w[at + faces * liquid_faceSolid + f];
    }
}

static float liquidtension_delta(float level, float eps) {
    if (num_abs(level) >= eps) {
        return 0.0f;
    }
    return 0.5f / eps * (1.0f + num_cos(num_pi() * level / eps));
}

template <typename W_, typename S_, typename M_, typename KAPPA_, typename CODES_, typename SPIKE_, typename NORM_, typename SYS_>
static void liquidtension_k_linkFaces(W_ w, S_ s, M_ m, KAPPA_ kappa, CODES_ codes, SPIKE_ spike, NORM_ norm, SYS_ sys, uint axis, float dt, uint index_) {
    uint nx = w[liquid_cells];
    uint ny = w[liquid_cells + 1u];
    float h = real_of(w[liquid_cellSize]);
    uint size[3u] = {};
    for (uint a = 0u; a < 3u; a++) {
        size[a] = w[liquid_cells + a];
    }
    uint last = size[axis];
    size[axis] = last + 1u;
    uint sx = size[0u];
    uint sy = size[1u];
    uint stride = 1u;
    if (axis == 1u) {
        stride = nx;
    }
    if (axis == 2u) {
        stride = nx * ny;
    }
    uint faces = w[liquid_faceCount + axis];
    uint at = w[liquid_faceAt + axis];
    uint level = w[liquid_levelAt];
    float eps = 1.5f * h;
    float tension = real_of(w[liquid_surfaceTension]);
    float rho = real_of(w[liquid_density]);
    float force = dt * tension / rho;
    uint f = 0u;
    uint at_ = index_;
    f = f + index_;
    uint i = at_ % (sx);
    at_ = at_ / (sx);
    uint j = at_ % (sy);
    at_ = at_ / (sy);
    uint k = at_;
    if (real_of(w[at + faces * liquid_faceArea + f]) > 0.0f) {
        uint n = i;
        if (axis == 1u) {
            n = j;
        }
        if (axis == 2u) {
            n = k;
        }
        uint r = (k * ny + j) * nx + i;
        uint l = r;
        bool wet = false;
        if (n > 0u) {
            l = r - stride;
            wet = real_of(w[level + l]) < 0.0f;
        }
        if (n < last) {
            if (real_of(w[level + r]) < 0.0f) {
                wet = true;
            }
        } else {
            r = l;
        }
        float here = 0.5f * (real_of(s[l]) + real_of(s[r]));
        if (num_abs(here) < eps + h && ((w[at + faces * liquid_faceValid + f] != 0u) || wet)) {
            float3 d = liquid_unitOr(vec_add(liquidtension_loadV(m, l), liquidtension_loadV(m, r)), float3(0.0f, 0.0f, 0.0f));
            float bent = 0.5f * (real_of(kappa[l]) + real_of(kappa[r]));
            spike[f] = word_of(liquidtension_delta(here, eps));
            float own = d.z;
            if (axis == 0u) {
                own = d.x;
            }
            if (axis == 1u) {
                own = d.y;
            }
            codes[f] = liquid_unknown(sys, f, 1.0f, real_of(w[at + f]));
            liquidsystem_plus(sys, liquidsystem_right, codes[f] - liquidsystem_unknown, 0.0f - force * bent * real_of(spike[f]) * own);
            vec_store(norm, 3u * f, d);
        }
    }
}

template <typename SYS_, typename PAIRS_, typename CODES_, typename SPIKE_, typename NORM_>
static void liquidtension_link(SYS_ sys, PAIRS_ pairs, CODES_ codes, SPIKE_ spike, NORM_ norm, uint a, uint b, uint axis, float spreads) {
    if (codes[b] != liquidsystem_air) {
        float n = 0.5f * (real_of(norm[3u * a + axis]) + real_of(norm[3u * b + axis]));
        float d = 0.5f * (real_of(spike[a]) + real_of(spike[b]));
        liquidsystem_pair(sys, pairs, codes[a], 0u, codes[b], 0u, spreads * d * (1.0f - 0.5f * n * n));
    }
}

template <typename W_, typename CODES_, typename SPIKE_, typename NORM_, typename SYS_, typename PAIRS_>
static void liquidtension_k_linkSprings(W_ w, CODES_ codes, SPIKE_ spike, NORM_ norm, SYS_ sys, PAIRS_ pairs, uint axis, float dt, uint index_) {
    float h = real_of(w[liquid_cellSize]);
    uint size[3u] = {};
    for (uint a = 0u; a < 3u; a++) {
        size[a] = w[liquid_cells + a];
    }
    uint last = size[axis];
    size[axis] = last + 1u;
    uint sx = size[0u];
    uint sy = size[1u];
    uint sz = size[2u];
    float tension = real_of(w[liquid_surfaceTension]);
    float rho = real_of(w[liquid_density]);
    float spreads = tension * dt * dt / (rho * h * h);
    uint f = 0u;
    f = 0u;
    uint at_ = index_;
    f = f + index_;
    uint i = at_ % (sx);
    at_ = at_ / (sx);
    uint j = at_ % (sy);
    at_ = at_ / (sy);
    uint k = at_;
    if (codes[f] != liquidsystem_air) {
        if (i + 1u < sx) {
            liquidtension_link(sys, pairs + SPRING * (3u * index_ + 0u), codes, spike, norm, f, f + 1u, 0u, spreads);
        }
        if (j + 1u < sy) {
            liquidtension_link(sys, pairs + SPRING * (3u * index_ + 1u), codes, spike, norm, f, f + sx, 1u, spreads);
        }
        if (k + 1u < sz) {
            liquidtension_link(sys, pairs + SPRING * (3u * index_ + 2u), codes, spike, norm, f, f + sx * sy, 2u, spreads);
        }
    }
}

template <typename W_, typename CODES_, typename SYS_>
static void liquidtension_k_linkSpeeds(W_ w, CODES_ codes, SYS_ sys, uint axis, uint index_) {
    uint at = w[liquid_faceAt + axis];
    uint x = liquidsystem_block(sys, liquidsystem_answer);
    uint at_ = index_;
    uint i = at_;
    if (codes[i] != liquidsystem_air) {
        float v = real_of(sys[x + codes[i] - liquidsystem_unknown]);
        if (v - v == 0.0f) {
            w[at + i] = word_of(v);
        }
    }
}

template <typename W_, typename S_, typename T_>
static void liquidpressure_k_curveSmooth(W_ w, S_ s, T_ t, uint index_) {
    uint nx = w[liquid_cells];
    uint ny = w[liquid_cells + 1u];
    uint nz = w[liquid_cells + 2u];
    uint nxy = nx * ny;
    uint at_ = index_;
    uint i = at_ % (nx);
    at_ = at_ / (nx);
    uint j = at_ % (ny);
    at_ = at_ / (ny);
    uint k = at_;
    uint km = nxy * liquid_least(k, 1u);
    uint kp = nxy * liquid_least(nz - 1u - k, 1u);
    uint jm = nx * liquid_least(j, 1u);
    uint jp = nx * liquid_least(ny - 1u - j, 1u);
    uint im = liquid_least(i, 1u);
    uint ip = liquid_least(nx - 1u - i, 1u);
    uint c = (k * ny + j) * nx + i;
    t[c] = word_of((6.0f * real_of(s[c]) + real_of(s[c - im]) + real_of(s[c + ip]) + real_of(s[c - jm]) + real_of(s[c + jp]) + real_of(s[c - km]) + real_of(s[c + kp])) / 12.0f);
}

static bool liquidpressure_finite(float x) {
    return x - x == 0.0f;
}

template <typename W_, typename S_, typename OUT_>
static void liquidpressure_k_curve(W_ w, S_ s, OUT_ out, uint index_) {
    uint nx = w[liquid_cells];
    uint ny = w[liquid_cells + 1u];
    uint nz = w[liquid_cells + 2u];
    uint nxy = nx * ny;
    uint level = w[liquid_levelAt];
    float h = real_of(w[liquid_cellSize]);
    float cap = 2.0f / h;
    float one = 0.5f / h;
    float two = 1.0f / (h * h);
    uint at_ = index_;
    uint i = at_ % (nx);
    at_ = at_ / (nx);
    uint j = at_ % (ny);
    at_ = at_ / (ny);
    uint k = at_;
    uint km = nxy * liquid_least(k, 1u);
    uint kp = nxy * liquid_least(nz - 1u - k, 1u);
    uint jm = nx * liquid_least(j, 1u);
    uint jp = nx * liquid_least(ny - 1u - j, 1u);
    uint c = (k * ny + j) * nx + i;
    if (num_abs(real_of(w[level + c])) <= 2.5f * h) {
        uint im = liquid_least(i, 1u);
        uint ip = liquid_least(nx - 1u - i, 1u);
        float f = real_of(s[c]);
        float x = (real_of(s[c + ip]) - real_of(s[c - im])) * one;
        float y = (real_of(s[c + jp]) - real_of(s[c - jm])) * one;
        float z = (real_of(s[c + kp]) - real_of(s[c - km])) * one;
        float g = x * x + y * y + z * z;
        if (g >= 1e-08f) {
            float xx = (real_of(s[c + ip]) - 2.0f * f + real_of(s[c - im])) * two;
            float yy = (real_of(s[c + jp]) - 2.0f * f + real_of(s[c - jm])) * two;
            float zz = (real_of(s[c + kp]) - 2.0f * f + real_of(s[c - km])) * two;
            float xy = (real_of(s[c + ip + jp]) - real_of(s[c + ip - jm]) - real_of(s[c - im + jp]) + real_of(s[c - im - jm])) * 0.25f * two;
            float xz = (real_of(s[c + ip + kp]) - real_of(s[c + ip - km]) - real_of(s[c - im + kp]) + real_of(s[c - im - km])) * 0.25f * two;
            float yz = (real_of(s[c + jp + kp]) - real_of(s[c + jp - km]) - real_of(s[c - jm + kp]) + real_of(s[c - jm - km])) * 0.25f * two;
            float top = x * x * (yy + zz) + y * y * (xx + zz) + z * z * (xx + yy) - 2.0f * (x * y * xy + x * z * xz + y * z * yz);
            float v = top / (g * sqrt(g));
            if (liquidpressure_finite(v)) {
                out[c] = word_of(num_clamp(v, 0.0f - cap, cap));
            }
        }
    }
}

template <typename A_>
static uint liquidpressure_block(A_ a, uint b) {
    return liquidpressure_systemHead + b * a[liquidpressure_blockSize] + a[liquidpressure_sizeX] * a[liquidpressure_sizeY];
}

template <typename W_>
static float liquidpressure_flux(W_ w, uint f, uint faces) {
    float open = real_of(w[f + faces * liquid_faceArea]);
    return open * real_of(w[f]) + (1.0f - open) * real_of(w[f + faces * liquid_faceSolid]);
}

static float liquidpressure_theta(float wet, float dry) {
    float d = wet - dry;
    if (d >= -1e-12f) {
        return 1.0f;
    }
    return num_clamp(wet / d, 0.01f, 1.0f);
}

template <typename W_, typename A_, typename KAPPA_, typename SUMS__>
static void liquidpressure_k_pressureSystem(W_ w, A_ a, KAPPA_ kappa, SUMS__ sums_, float dt, uint index_, uint total_) {
    uint nx = w[liquid_cells];
    uint ny = w[liquid_cells + 1u];
    uint nxy = nx * ny;
    float h = real_of(w[liquid_cellSize]);
    float rho = real_of(w[liquid_density]);
    uint level = w[liquid_levelAt];
    float scale = dt / (rho * h);
    float tension = real_of(w[liquid_surfaceTension]);
    bool curved = tension > 0.0f && (w[liquid_implicitTension] == 0u);
    float pull = 0.0f;
    if (curved) {
        pull = scale * num_min(tension, 0.5f * rho * h * h * h / (num_tau() * dt * dt));
    }
    uint d = liquidpressure_block(a, liquidpressure_diagonal);
    uint links = liquidpressure_block(a, liquidpressure_linkX);
    uint b = liquidpressure_block(a, liquidpressure_right);
    uint size[3u] = {};
    uint stride[3u] = {};
    for (uint x = 0u; x < 3u; x++) {
        size[x] = w[liquid_cells + x];
    }
    stride[0u] = 1u;
    stride[1u] = nx;
    stride[2u] = nxy;
    uint place[3u] = {};
    uint at_ = index_;
    bool openAir = false;
    uint total = 0u;
    float sum = 0.0f;
    uint i = at_ % (nx);
    at_ = at_ / (nx);
    uint j = at_ % (ny);
    at_ = at_ / (ny);
    uint k = at_;
    place[2u] = k;
    place[1u] = j;
    place[0u] = i;
    uint c = (k * ny + j) * nx + i;
    float own = real_of(w[level + c]);
    if (own < 0.0f) {
        float div = 0.0f;
        float diag = 0.0f;
        float force = 0.0f;
        float area = 0.0f;
        for (uint axis = 0u; axis < 3u; axis++) {
            uint f = w[liquid_faceAt + axis] + c;
            if (axis == 0u) {
                f = f + k * ny + j;
            }
            if (axis == 1u) {
                f = f + k * nx;
            }
            uint faces = w[liquid_faceCount + axis];
            div = div + liquidpressure_flux(w, f + stride[axis], faces) - liquidpressure_flux(w, f, faces);
            for (uint side = 0u; side < 2u; side++) {
                float open = real_of(w[f + side * stride[axis] + faces * liquid_faceArea]);
                area = area + open;
                if (open > 0.0f) {
                    float other = 0.5f * h;
                    uint next = c;
                    if ((side == 0u) && place[axis] > 0u) {
                        next = c - stride[axis];
                    }
                    if ((side == 1u) && place[axis] + 1u < size[axis]) {
                        next = c + stride[axis];
                    }
                    if (next != c) {
                        other = real_of(w[level + next]);
                    }
                    if (other < 0.0f) {
                        diag = diag + open;
                        if (side == 1u) {
                            a[links + axis * a[liquidpressure_blockSize] + c] = word_of(0.0f - open);
                        }
                    } else {
                        float th = liquidpressure_theta(own, other);
                        diag = diag + open / th;
                        if (curved) {
                            force = force + open / th * pull * ((1.0f - th) * real_of(kappa[c]) + th * real_of(kappa[next]));
                        }
                        openAir = true;
                    }
                }
            }
        }
        if (area > 1e-12f) {
            a[d + c] = word_of(diag);
            a[b + c] = word_of(force - div);
            total = total + 1u;
            sum = sum + force - div;
        }
    }
    if (openAir) {
        sums_[0u * total_ + index_] = 1u;
    } else {
        sums_[0u * total_ + index_] = 0u;
    }
    sums_[1u * total_ + index_] = total;
    sums_[2u * total_ + index_] = word_of(sum);
}

template <typename A_>
static void liquidpressure_k_pressureMean(A_ a, float mean, uint index_) {
    uint d = liquidpressure_block(a, liquidpressure_diagonal);
    uint b = liquidpressure_block(a, liquidpressure_right);
    uint at_ = index_;
    uint c = at_;
    if (real_of(a[d + c]) > 0.0f) {
        a[b + c] = word_of(real_of(a[b + c]) - mean);
    }
}

template <typename W_, typename A_>
static void liquidpressure_k_pressureWrite(W_ w, A_ a, float dt, uint index_) {
    float h = real_of(w[liquid_cellSize]);
    float rho = real_of(w[liquid_density]);
    float scale = dt / (rho * h);
    uint d = liquidpressure_block(a, liquidpressure_diagonal);
    uint x = liquidpressure_block(a, liquidpressure_answer);
    uint at_ = index_;
    uint c = at_;
    if (real_of(a[d + c]) > 0.0f) {
        w[w[liquid_pressureAt] + c] = word_of(real_of(a[x + c]) / scale);
    }
}

template <typename W_, typename A_, typename KAPPA_>
static void liquidpressure_k_pressurePush(W_ w, A_ a, KAPPA_ kappa, uint axis, float pull, uint index_) {
    uint nx = w[liquid_cells];
    uint ny = w[liquid_cells + 1u];
    uint size[3u] = {};
    for (uint x = 0u; x < 3u; x++) {
        size[x] = w[liquid_cells + x];
    }
    uint last = size[axis];
    size[axis] = last + 1u;
    uint stride = 1u;
    if (axis == 1u) {
        stride = nx;
    }
    if (axis == 2u) {
        stride = nx * ny;
    }
    uint level = w[liquid_levelAt];
    uint faces = w[liquid_faceCount + axis];
    uint x = liquidpressure_block(a, liquidpressure_answer);
    float air = 0.5f * real_of(w[liquid_cellSize]);
    uint f = w[liquid_faceAt + axis];
    uint at_ = index_;
    f = f + index_;
    uint i = at_ % (size[0u]);
    at_ = at_ / (size[0u]);
    uint j = at_ % (size[1u]);
    at_ = at_ / (size[1u]);
    uint k = at_;
    uint valid = f + faces * liquid_faceValid;
    w[valid] = 0u;
    if (real_of(w[f + faces * liquid_faceArea]) <= 0.0f) {
        w[f] = w[f + faces * liquid_faceSolid];
    } else {
        uint n = i;
        if (axis == 1u) {
            n = j;
        }
        if (axis == 2u) {
            n = k;
        }
        uint r = (k * ny + j) * nx + i;
        uint l = r;
        float pl = air;
        float pr = air;
        if (n > 0u) {
            l = r - stride;
            pl = real_of(w[level + l]);
        }
        if (n < last) {
            pr = real_of(w[level + r]);
        } else {
            r = l;
        }
        if (pl < 0.0f || pr < 0.0f) {
            float g = 0.0f;
            if (pl < 0.0f && pr < 0.0f) {
                g = real_of(a[x + r]) - real_of(a[x + l]);
            } else if (pl < 0.0f) {
                float th = liquidpressure_theta(pl, pr);
                float ghost = 0.0f;
                if (pull > 0.0f) {
                    ghost = pull * ((1.0f - th) * real_of(kappa[l]) + th * real_of(kappa[r]));
                }
                g = (ghost - real_of(a[x + l])) / th;
            } else {
                float th = liquidpressure_theta(pr, pl);
                float ghost = 0.0f;
                if (pull > 0.0f) {
                    ghost = pull * ((1.0f - th) * real_of(kappa[r]) + th * real_of(kappa[l]));
                }
                g = (real_of(a[x + r]) - ghost) / th;
            }
            w[f] = word_of(real_of(w[f]) - g);
            w[valid] = 1u;
        }
    }
}

template <typename W_, typename A_, typename SUMS__>
static void liquidpressure_k_divergence(W_ w, A_ a, SUMS__ sums_, uint index_, uint total_) {
    uint nx = w[liquid_cells];
    uint ny = w[liquid_cells + 1u];
    uint nxy = nx * ny;
    float h = real_of(w[liquid_cellSize]);
    uint d = liquidpressure_block(a, liquidpressure_diagonal);
    uint at_ = index_;
    float worst = 0.0f;
    uint i = at_ % (nx);
    at_ = at_ / (nx);
    uint j = at_ % (ny);
    at_ = at_ / (ny);
    uint k = at_;
    uint c = (k * ny + j) * nx + i;
    if (real_of(a[d + c]) > 0.0f) {
        uint fx = w[liquid_faceAt] + c + k * ny + j;
        uint fy = w[liquid_faceAt + 1u] + c + k * nx;
        uint fz = w[liquid_faceAt + 2u] + c;
        float v = liquidpressure_flux(w, fx + 1u, w[liquid_faceCount]) - liquidpressure_flux(w, fx, w[liquid_faceCount]);
        v = v + liquidpressure_flux(w, fy + nx, w[liquid_faceCount + 1u]) - liquidpressure_flux(w, fy, w[liquid_faceCount + 1u]);
        v = v + liquidpressure_flux(w, fz + nxy, w[liquid_faceCount + 2u]) - liquidpressure_flux(w, fz, w[liquid_faceCount + 2u]);
        worst = num_max(worst, num_abs(v) / h);
    }
    sums_[0u * total_ + index_] = word_of(worst);
}

template <typename W_>
static float3 liquid_position(W_ w, uint i) {
    return liquid_read(w, w[liquid_particlesAt] + i * liquid_particleWords);
}

template <typename W_>
static liquid_Cell liquid_cellOf(W_ w, float3 p) {
    float g = real_of(w[liquid_inverseCell]);
    uint i = liquid_least(uint(num_max((p.x - real_of(w[liquid_origin])) * g, 0.0f)), w[liquid_cells] - 1u);
    uint j = liquid_least(uint(num_max((p.y - real_of(w[liquid_origin + 1u])) * g, 0.0f)), w[liquid_cells + 1u] - 1u);
    uint k = liquid_least(uint(num_max((p.z - real_of(w[liquid_origin + 2u])) * g, 0.0f)), w[liquid_cells + 2u] - 1u);
    return liquid_Cell{i, j, k, (k * w[liquid_cells + 1u] + j) * w[liquid_cells] + i};
}

template <typename W_>
static float liquid_mass(W_ w, uint i) {
    return real_of(w[w[liquid_particlesAt] + i * liquid_particleWords + liquid_particleMass]);
}

template <typename W_>
static liquidsheet_Around liquidsheet_around(W_ w, float3 p, float reach, uint steps) {
    liquid_Cell m = liquid_cellOf(w, p);
    liquid_Cell a = liquid_cellOf(w, float3(p.x - reach, p.y - reach, p.z - reach));
    liquid_Cell b = liquid_cellOf(w, float3(p.x + reach, p.y + reach, p.z + reach));
    liquidsheet_Around out = liquidsheet_Around{a.i, b.i, a.j, b.j, a.k, b.k};
    if (a.i + steps < m.i) {
        out.i0 = m.i - steps;
    }
    if (a.j + steps < m.j) {
        out.j0 = m.j - steps;
    }
    if (a.k + steps < m.k) {
        out.k0 = m.k - steps;
    }
    out.i1 = liquid_least(b.i, m.i + steps) + 1u;
    out.j1 = liquid_least(b.j, m.j + steps) + 1u;
    out.k1 = liquid_least(b.k, m.k + steps) + 1u;
    return out;
}

template <typename W_, typename LIST_, typename NEAR_>
static uint liquidsheet_surrounding(W_ w, LIST_ list, uint q, float3 p, float reach, uint steps, NEAR_ near) {
    uint nx = w[liquid_cells];
    uint ny = w[liquid_cells + 1u];
    uint items = nx * ny * w[liquid_cells + 2u] + 2u;
    uint places = items + w[liquid_count];
    liquidsheet_Around m = liquidsheet_around(w, p, reach, steps);
    uint found = 0u;
    for (uint k = m.k0, k_end = m.k1; k < k_end; k++) {
        for (uint j = m.j0, j_end = m.j1; j < j_end; j++) {
            uint row = (k * ny + j) * nx;
            for (uint t = list[row + m.i0], t_end = list[row + m.i1]; t < t_end; t++) {
                float x = p.x - real_of(list[places + 3u * t]);
                float y = p.y - real_of(list[places + 3u * t + 1u]);
                float z = p.z - real_of(list[places + 3u * t + 2u]);
                if (x * x + y * y + z * z < reach * reach && (list[items + t] != q)) {
                    near[found] = t;
                    found = found + 1u;
                    if (found == 25u) {
                        return found;
                    }
                }
            }
        }
    }
    return found;
}

static float liquidsheet_distance2(float3 a, float3 b) {
    return (a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y) + (a.z - b.z) * (a.z - b.z);
}

static liquidsheet_Three liquidsheet_ordered(float x, float y, float z) {
    return liquidsheet_Three{num_min(x, num_min(y, z)), num_max(num_min(x, y), num_min(num_max(x, y), z)), num_max(x, num_max(y, z))};
}

static liquidsheet_Three liquidsheet_eigenvalues(float xx, float xy, float xz, float yy, float yz, float zz) {
    float off = xy * xy + xz * xz + yz * yz;
    if (off <= 1e-30f) {
        return liquidsheet_ordered(xx, yy, zz);
    }
    float q = (xx + yy + zz) / 3.0f;
    float a = xx - q;
    float b = yy - q;
    float c = zz - q;
    float p = sqrt((a * a + b * b + c * c + 2.0f * off) / 6.0f);
    if (p <= 1e-30f) {
        return liquidsheet_Three{q, q, q};
    }
    a = a / p;
    b = b / p;
    c = c / p;
    float d = xy / p;
    float e = xz / p;
    float f = yz / p;
    float r = 0.5f * (a * (b * c - f * f) - d * (d * c - f * e) + e * (d * f - b * e));
    float turn = 0.0f;
    if (r <= -1.0f) {
        turn = num_pi() / 3.0f;
    } else if (r < 1.0f) {
        turn = num_acos(r) / 3.0f;
    }
    float high = q + 2.0f * p * num_cos(turn);
    float low = q + 2.0f * p * num_cos(turn + 2.0943951023931953f);
    return liquidsheet_ordered(low, 3.0f * q - low - high, high);
}

template <typename W_, typename LIST_, typename COUNTS_, typename PAIRS_>
static void liquidsheet_k_bridgePairs(W_ w, LIST_ list, COUNTS_ counts, PAIRS_ pairs, float split, uint fill, uint index_) {
    uint nx = w[liquid_cells];
    uint ny = w[liquid_cells + 1u];
    uint items = nx * ny * w[liquid_cells + 2u] + 2u;
    uint n = w[liquid_count];
    uint places = items + n;
    uint room = w[liquid_mostParticles];
    float h = real_of(w[liquid_cellSize]);
    float reach = num_max(1.6f * h, split * 1.8f);
    float r2 = reach * reach;
    uint steps = liquid_least(uint(num_ceil(reach / h)), 2u);
    uint near[25u] = {};
    uint at_ = index_;
    uint q = at_;
    float3 p = liquid_position(w, q);
    liquid_Cell m = liquid_cellOf(w, p);
    if ((liquid_mass(w, q) >= 0.25f) && real_of(w[w[liquid_levelAt] + m.at]) >= -2.0f * h) {
        uint found = liquidsheet_surrounding(w, list, q, p, reach, steps, near);
        if (found >= 3u && found <= 24u) {
            float sum = 1.0f;
            float mx = p.x;
            float my = p.y;
            float mz = p.z;
            for (uint i = 0u, i_end = found; i < i_end; i++) {
                float3 o = vec_load(list, places + 3u * near[i]);
                float weight = 1.0f - liquidsheet_distance2(p, o) / r2;
                sum = sum + weight;
                mx = mx + weight * o.x;
                my = my + weight * o.y;
                mz = mz + weight * o.z;
            }
            mx = mx / sum;
            my = my / sum;
            mz = mz / sum;
            float x = p.x - mx;
            float y = p.y - my;
            float z = p.z - mz;
            float xx = x * x;
            float xy = x * y;
            float xz = x * z;
            float yy = y * y;
            float yz = y * z;
            float zz = z * z;
            for (uint i = 0u, i_end = found; i < i_end; i++) {
                float3 o = vec_load(list, places + 3u * near[i]);
                float weight = 1.0f - liquidsheet_distance2(p, o) / r2;
                x = o.x - mx;
                y = o.y - my;
                z = o.z - mz;
                xx = xx + weight * x * x;
                xy = xy + weight * x * y;
                xz = xz + weight * x * z;
                yy = yy + weight * y * y;
                yz = yz + weight * y * z;
                zz = zz + weight * z * z;
            }
            liquidsheet_Three e = liquidsheet_eigenvalues(xx, xy, xz, yy, yz, zz);
            if (e.mid > 1e-06f * h * h && e.low < 0.12f * e.mid) {
                uint own = 0u;
                for (uint i = 0u, i_end = found; i < i_end; i++) {
                    if (true) {
                        if (liquid_bridge(w, list, counts, pairs, fill, q, list[items + near[i]], split * split, 0.42f * split, own)) {
                            own = own + 1u;
                        }
                    }
                }
            }
        }
    }
}

static uint liquid_most(uint a, uint b) {
    if (a > b) {
        return a;
    }
    return b;
}

template <typename W_, typename COUNTS_, typename SUMS__>
static void liquidsheet_k_seedsWanted(W_ w, COUNTS_ counts, SUMS__ sums_, uint index_, uint total_) {
    float deep = real_of(w[liquid_band]) * real_of(w[liquid_cellSize]);
    bool narrow = deep > 0.0f;
    float h = real_of(w[liquid_cellSize]);
    uint level = w[liquid_levelAt];
    uint solid = w[liquid_solidAt];
    uint nx = w[liquid_cells];
    uint ny = w[liquid_cells + 1u];
    uint full = w[liquid_perAxis] * w[liquid_perAxis] * w[liquid_perAxis];
    uint few = 1u;
    uint want = liquid_most(full / 2u, 1u);
    if (narrow) {
        few = want;
        want = full;
    }
    uint at_ = index_;
    uint added = 0u;
    uint i = at_ % (nx);
    at_ = at_ / (nx);
    uint j = at_ % (ny);
    at_ = at_ / (ny);
    uint k = at_;
    uint c = (k * ny + j) * nx + i;
    float v = real_of(w[level + c]);
    bool ok = (v < -0.75f * h && real_of(w[solid + c]) > 0.0f) && counts[c] < few;
    if (narrow) {
        ok = ok && (v >= 0.0f - deep || real_of(w[solid + c]) <= 1.5f * h);
    } else {
        ok = ok && v < -1.25f * h;
    }
    if (ok) {
        for (uint s = counts[c], s_end = want; s < s_end; s++) {
            if (w[liquid_count] < w[liquid_mostParticles]) {
                added = added + liquidsheet_seedOne(w, i, j, k);
            }
        }
    }
    sums_[0u * total_ + index_] = added;
}

template <typename W_, typename SUMS__>
static void liquidsolver_k_measure(W_ w, SUMS__ sums_, uint index_, uint total_) {
    float g = real_of(w[liquid_inverseCell]);
    uint at_ = index_;
    uint wet = 0u;
    float sum = 0.0f;
    uint c = at_;
    float v = real_of(w[w[liquid_levelAt] + c]);
    if (v < 0.0f) {
        wet = wet + 1u;
    }
    sum = sum + num_clamp01(0.5f - v * g) * num_clamp01(0.5f + real_of(w[w[liquid_solidAt] + c]) * g);
    sums_[0u * total_ + index_] = wet;
    sums_[1u * total_ + index_] = word_of(sum);
}

template <typename W_>
static float3 liquid_velocity(W_ w, uint i) {
    return liquid_read(w, w[liquid_particlesAt] + i * liquid_particleWords + liquid_particleSpeed);
}

template <typename W_, typename SUMS__>
static void liquidsolver_k_fastest(W_ w, SUMS__ sums_, uint index_, uint total_) {
    uint at_ = index_;
    float top = 0.0f;
    uint q = at_;
    float3 v = liquid_velocity(w, q);
    float s = v.x * v.x + v.y * v.y + v.z * v.z;
    if (s > top && (s - s == 0.0f)) {
        top = s;
    }
    sums_[0u * total_ + index_] = word_of(top);
}

template <typename W_>
static bool liquid_inSolid(W_ w, float3 p) {
    float3 hi = liquid_corner(w);
    uint closed = w[liquid_walls];
    if (((closed & liquid_wallLeft) != 0u) && p.x < real_of(w[liquid_origin])) {
        return true;
    }
    if (((closed & liquid_wallRight) != 0u) && p.x > hi.x) {
        return true;
    }
    if (((closed & liquid_wallFloor) != 0u) && p.y < real_of(w[liquid_origin + 1u])) {
        return true;
    }
    if (((closed & liquid_wallCeiling) != 0u) && p.y > hi.y) {
        return true;
    }
    if (((closed & liquid_wallBack) != 0u) && p.z < real_of(w[liquid_origin + 2u])) {
        return true;
    }
    if (((closed & liquid_wallFront) != 0u) && p.z > hi.z) {
        return true;
    }
    if (w[liquid_solids] == 0u) {
        return false;
    }
    liquid_Near near = liquid_nearest(w, p);
    return near.distance < 0.0f;
}

static float liquid_radiusCells(uint across) {
    if (across <= 1u) {
        return 0.58f;
    }
    if (across == 2u) {
        return 0.63f;
    }
    return 0.52f;
}

template <typename W_>
static float liquid_particleRadius(W_ w) {
    return liquid_radiusCells(w[liquid_perAxis]) * real_of(w[liquid_cellSize]);
}

static float liquidgrid_eikonal(float x, float y, float z, float h) {
    float a = x;
    float b = y;
    float c = z;
    if (a > b) {
        a = y;
        b = x;
    }
    if (b > c) {
        c = b;
        b = z;
    }
    if (a > b) {
        float t = a;
        a = b;
        b = t;
    }
    if (a + h <= b) {
        return a + h;
    }
    float disc = 2.0f * h * h - (b - a) * (b - a);
    float d = b + h;
    if (disc >= 0.0f) {
        d = 0.5f * (a + b + sqrt(disc));
    }
    if (d <= c) {
        return d;
    }
    float s = a + b + c;
    disc = s * s - 3.0f * (a * a + b * b + c * c - h * h);
    if (disc >= 0.0f) {
        return (s + sqrt(disc)) / 3.0f;
    }
    return d;
}

template <typename W_>
static void liquidgrid_readGrid(W_ w, uint at) {
    uint t[6u * liquidgrid_kernelWords] = {};
    liquidgrid_kernels(w, liquid_read(w, at), t);
    for (uint axis = 0u; axis < 3u; axis++) {
        liquidgrid_Read r = liquidgrid_gather(w, t, axis, false, w[liquid_affine] != 0u);
        w[at + liquid_particleSpeed + axis] = word_of(r.speed);
        liquid_write(w, at + liquid_particleAffine + 3u * axis, float3(r.x, r.y, r.z));
    }
}

// ---- Particles by cell ----

// `cells` keeps the cell of each particle.
// @kernel binCount: w=buffer list=buffer cells=buffer
static void liquid_binCount(device uint *w, device uint *list, device uint *cells, uint index_) {
    uint c = liquid_cellOf(w, liquid_position(w, index_)).at;
    cells[index_] = c;
    atomic_fetch_add_explicit((device atomic_uint *)(list + c), 1u, memory_order_relaxed);
}

// `next` starts as a copy of the starts.
// @kernel binPlace: list=buffer cells=buffer next=buffer n=whole
static void liquid_binPlace(device uint *list, device uint *cells, device uint *next, uint n, uint index_) {
    list[n + 2 + atomic_fetch_add_explicit((device atomic_uint *)(next + cells[index_]), 1u, memory_order_relaxed)] = index_;
}

// The threads above came in any order. This brings back the one of the particles.
// @kernel binSort: list=buffer n=whole
static void liquid_binSort(device uint *list, uint n, uint index_) {
    uint from = list[index_], to = list[index_ + 1];
    device uint *item = list + n + 2;
    for (uint i = from + 1; i < to; i++) {
        uint own = item[i], at = i;
        for (; at > from && item[at - 1] > own; at--) item[at] = item[at - 1];
        item[at] = own;
    }
}

// The places in the list, and all words of the particles in the same order.
// @kernel binCopy: w=buffer list=buffer sorted=buffer n=whole many=whole
static void liquid_binCopy(device uint *w, device uint *list, device uint *sorted, uint n, uint many, uint index_) {
    uint from = liquid_word(w, list[n + 2 + index_]);
    for (uint a = 0; a < 3; a++) list[n + 2 + many + 3 * index_ + a] = w[from + a];
    for (uint i = 0; i < liquid_particleWords; i++) sorted[index_ * liquid_particleWords + i] = w[from + i];
}

// liquidgrid.scatter from the side of a face.
static float liquid_share(float d) {
    d = abs(d);
    if (d < 0.5f) return 0.75f - d * d;
    d = 1.5f - d;
    return d > 0.f ? 0.5f * d * d : 0.f;
}

// @kernel spread: w=buffer list=buffer sorted=buffer axis=whole
static void liquid_spread(device uint *w, device uint *list, device uint *sorted, uint axis, uint index_) {
    int3 n = int3(w[liquid_cells], w[liquid_cells + 1], w[liquid_cells + 2]), size = n;
    size[axis]++;
    int3 f = int3(index_ % size.x, index_ / size.x % size.y, index_ / size.x / size.y);
    int3 low = f - 1, high = f + 1;
    low[axis]--;
    low = max(low, 0);
    high = min(high, n - 1);
    float3 origin = vec_load(w, liquid_origin), at = float3(f), slope = 0.f;
    float g = real_of(w[liquid_inverseCell]), h = real_of(w[liquid_cellSize]);
    for (uint a = 0; a < 3; a++) if (a != axis) at[a] += 0.5f;
    bool affine = w[liquid_affine] != 0;
    float sum = 0.f, mass = 0.f;
    for (int k = low.z; k <= high.z; k++)
        for (int j = low.y; j <= high.y; j++) {
            uint row = (k * n.y + j) * n.x;
            for (uint t = list[row + low.x], end = list[row + high.x + 1]; t < end; t++) {
                device uint *p = sorted + t * liquid_particleWords;
                float3 d = (vec_load(p, 0) - origin) * g - at;
                float m = liquid_share(d.x) * liquid_share(d.y) * liquid_share(d.z) * real_of(p[liquid_particleMass]);
                if (!(m > 0.f)) continue;
                if (affine) slope = vec_load(p, liquid_particleAffine + 3 * axis) * h;
                sum += m * (real_of(p[liquid_particleSpeed + axis]) - dot(slope, d));
                mass += m;
            }
        }
    uint field = w[liquid_faceAt + axis] + index_, faces = w[liquid_faceCount + axis];
    w[field] = word_of(sum);
    w[field + faces * liquid_faceWeight] = word_of(mass);
    w[field + faces * liquid_faceValid] = 0;
}

// The first half of liquidgrid.surface.
// @kernel surface: w=buffer list=buffer sorted=buffer cups=whole
static void liquid_surface(device uint *w, device uint *list, device uint *sorted, uint cups, uint index_) {
    int3 n = int3(w[liquid_cells], w[liquid_cells + 1], w[liquid_cells + 2]);
    int3 c = int3(index_ % n.x, index_ / n.x % n.y, index_ / n.x / n.y), low = max(c - 1, 0), high = min(c + 1, n - 1);
    float3 at = liquid_center(w, c.x, c.y, c.z);
    float best = INFINITY, away = real_of(w[liquid_farValue]);
    for (int k = low.z; k <= high.z; k++)
        for (int j = low.y; j <= high.y; j++) {
            uint row = (k * n.y + j) * n.x;
            for (uint t = list[row + low.x], end = list[row + high.x + 1]; t < end; t++) {
                float3 p = vec_load(sorted, t * liquid_particleWords);
                float d = length_squared(p - at);
                if (d < best && (!cups || liquid_blocker(w, p, at) == 0)) best = d;
            }
        }
    w[w[liquid_levelAt] + index_] = word_of(best < INFINITY ? min(away, sqrt(best) - liquid_particleRadius(w)) : away);
}

// A sweep of liquidgrid.distances over the cells of one color.
// @kernel sweep: w=buffer frozen=buffer d=buffer color=whole
static void liquid_sweep(device uint *w, device uint *frozen, device uint *d, uint color, uint index_) {
    uint nx = w[liquid_cells], ny = w[liquid_cells + 1], nz = w[liquid_cells + 2], nxy = nx * ny;
    uint i = index_ % nx, j = index_ / nx % ny, k = index_ / nxy, c = index_;
    if (((i + j + k) & 1) != color || frozen[c]) return;
    float away = real_of(w[liquid_farValue]);
    float x = min(i > 0 ? real_of(d[c - 1]) : away, i + 1 < nx ? real_of(d[c + 1]) : away);
    float y = min(j > 0 ? real_of(d[c - nx]) : away, j + 1 < ny ? real_of(d[c + nx]) : away);
    float z = min(k > 0 ? real_of(d[c - nxy]) : away, k + 1 < nz ? real_of(d[c + nxy]) : away);
    float next = liquidgrid_eikonal(x, y, z, real_of(w[liquid_cellSize]));
    if (next < real_of(d[c])) d[c] = word_of(next);
}

// The second half of a round of liquidgrid.reach.
// @kernel reachWrite: w=buffer todo=buffer at=whole mark=whole many=whole
static void liquid_reachWrite(device uint *w, device uint *todo, uint at, uint mark, uint many, uint index_) {
    if (w[mark + index_] || !todo[index_]) return;
    w[at + index_] = todo[many + index_];
    w[mark + index_] = 1;
}

// ---- Fewer and more particles ----

// Particles from number `first` on whose flag was 1 before the prefix sum move together.
// @kernel compact: w=buffer flags=buffer to=buffer first=whole
static void liquid_compact(device uint *w, device uint *flags, device uint *to, uint first, uint index_) {
    if (flags[index_] == flags[index_ + 1]) return;
    uint from = liquid_word(w, first + index_), at = flags[index_] * liquid_particleWords;
    for (uint i = 0; i < liquid_particleWords; i++) to[at + i] = w[from + i];
}

// The first loop of liquidsheet.maintain.
// @kernel keepCount: w=buffer flags=buffer counts=buffer
static void liquid_keepCount(device uint *w, device uint *flags, device uint *counts, uint index_) {
    float h = real_of(w[liquid_cellSize]), deep = real_of(w[liquid_band]) * h;
    uint c = liquid_cellOf(w, liquid_position(w, index_)).at;
    bool gone = deep > 0.f && real_of(w[w[liquid_levelAt] + c]) < -deep && real_of(w[w[liquid_solidAt] + c]) > 1.5f * h;
    flags[index_] = !gone;
    if (!gone) atomic_fetch_add_explicit((device atomic_uint *)(counts + c), 1u, memory_order_relaxed);
}

// liquidsheet.seedOne, one thread for each particle that a cell wants. `starts` says which
// cell that is. The numbers are those that liquid.next draws in the same order.
static float liquid_random(ulong state, uint n) {
    ulong z = state + (n + 1ul) * 0x9E3779B97F4A7C15ul;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ul;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBul;
    return float((z ^ (z >> 31)) >> 40) / 16777216.f;
}

// @kernel seed: w=buffer starts=buffer flags=buffer first=whole stateLow=whole stateHigh=whole
static void liquid_seed(device uint *w, device uint *starts, device uint *flags, uint first, uint stateLow, uint stateHigh, uint index_) {
    uint nx = w[liquid_cells], ny = w[liquid_cells + 1], low = 0, high = nx * ny * w[liquid_cells + 2];
    while (low + 1 < high) {
        uint mid = (low + high) / 2;
        if (starts[mid] <= index_) low = mid;
        else high = mid;
    }
    uint i = low % nx, j = low / nx % ny, k = low / nx / ny;
    ulong state = ulong(stateLow) | ulong(stateHigh) << 32;
    float3 r = 0.1f + 0.8f * float3(liquid_random(state, 3 * index_), liquid_random(state, 3 * index_ + 1), liquid_random(state, 3 * index_ + 2));
    float3 p = vec_load(w, liquid_origin) + (float3(i, j, k) + r) * real_of(w[liquid_cellSize]);
    bool good = !liquid_inSolid(w, p) && liquid_blocker(w, liquid_center(w, i, j, k), p) == 0;
    flags[index_] = good;
    if (!good) return;
    uint at = liquid_word(w, first + index_);
    vec_store(w, at, p);
    w[at + liquid_particleMass] = word_of(1.f);
    liquidgrid_readGrid(w, at);
}

// ---- Thin sheets ----

// Pairs of particles that liquidsheet.preserve may bridge or join, without what depends on
// the pairs before them. packages/gpuliquid goes through the short list in order. The first
// round (`fill` = 0) counts the pairs of each particle, the second one writes them.
constant uint PAIR = 7;

static void liquid_pair(device uint *w, device uint *counts, device uint *pairs, uint fill, uint q, uint other, uint n) {
    if (!fill) {
        counts[q] = n + 1;
        return;
    }
    device uint *to = pairs + PAIR * (counts[q] + n);
    to[0] = q;
    to[1] = other;
    vec_store(to, 2, (liquid_position(w, q) + liquid_position(w, other)) * 0.5f);
    to[5] = word_of(liquid_mass(w, q));
    to[6] = word_of(liquid_mass(w, other));
}

// The old particles in liquidsheet.crowded.
static bool liquid_crowded(device uint *w, device uint *list, float3 p, float apart) {
    uint nx = w[liquid_cells], ny = w[liquid_cells + 1], places = nx * ny * w[liquid_cells + 2] + 2 + w[liquid_count];
    auto m = liquidsheet_around(w, p, apart, 1);
    for (uint k = m.k0; k < m.k1; k++)
        for (uint j = m.j0; j < m.j1; j++) {
            uint row = (k * ny + j) * nx;
            for (uint t = list[row + m.i0], end = list[row + m.i1]; t < end; t++)
                if (length_squared(vec_load(list, places + 3 * t) - p) < apart * apart) return true;
        }
    return false;
}

// liquidsheet.bridgePair as far as one pair can tell.
static bool liquid_bridge(device uint *w, device uint *list, device uint *counts, device uint *pairs, uint fill, uint q, uint other, float far2, float apart, uint n) {
    if (other <= q || liquid_mass(w, other) < 0.25f) return false;
    float3 a = liquid_position(w, q), b = liquid_position(w, other), p = (a + b) * 0.5f;
    if (length_squared(a - b) <= far2 || liquid_inSolid(w, p) || liquid_blocker(w, a, b) > 0 || liquid_crowded(w, list, p, apart)) return false;
    liquid_pair(w, counts, pairs, fill, q, other, n);
    return true;
}

// liquidsheet.partner, all of them.
// @kernel joinPairs: w=buffer list=buffer counts=buffer pairs=buffer fill=whole close=real
static void liquid_joinPairs(device uint *w, device uint *list, device uint *counts, device uint *pairs, uint fill, float close, uint index_) {
    float3 p = liquid_position(w, index_);
    uint c = liquid_cellOf(w, p).at, made = 0;
    if (list[c + 1] - list[c] <= 2) return;
    uint nx = w[liquid_cells], ny = w[liquid_cells + 1], items = nx * ny * w[liquid_cells + 2] + 2, places = items + w[liquid_count];
    auto m = liquidsheet_around(w, p, close, 1);
    for (uint k = m.k0; k < m.k1; k++)
        for (uint j = m.j0; j < m.j1; j++) {
            uint row = (k * ny + j) * nx;
            for (uint t = list[row + m.i0], end = list[row + m.i1]; t < end; t++) {
                if (list[items + t] <= index_ || !(length_squared(p - vec_load(list, places + 3 * t)) < close * close)) continue;
                liquid_pair(w, counts, pairs, fill, index_, list[items + t], made++);
            }
        }
}

// The new particle of a bridge, in `fresh`. `made` holds the two particles, the mass, and
// then what the two weigh after it: another bridge may take from them as well.
// @kernel bridgeMake: w=buffer made=buffer fresh=buffer
static void liquid_bridgeMake(device uint *w, device uint *made, device uint *fresh, uint index_) {
    device uint *own = made + 3 * index_, *to = fresh + index_ * liquid_particleWords;
    uint x = liquid_word(w, own[0]), y = liquid_word(w, own[1]);
    for (uint i = 0; i < liquid_particleMass; i++) to[i] = word_of(0.5f * (real_of(w[x + i]) + real_of(w[y + i])));
    to[liquid_particleMass] = own[2];
}

// Particles that weigh less now: a number and a mass.
// @kernel setMass: w=buffer made=buffer at=whole
static void liquid_setMass(device uint *w, device uint *made, uint at, uint index_) {
    w[liquid_word(w, made[at + 2 * index_]) + liquid_particleMass] = made[at + 2 * index_ + 1];
}

// The second particle of a pair becomes part of the first one.
// @kernel joinMake: w=buffer made=buffer flags=buffer at=whole
static void liquid_joinMake(device uint *w, device uint *made, device uint *flags, uint at, uint index_) {
    uint q = made[at + 2 * index_], other = made[at + 2 * index_ + 1], x = liquid_word(w, q), y = liquid_word(w, other);
    float a = real_of(w[x + liquid_particleMass]), b = real_of(w[y + liquid_particleMass]);
    for (uint i = 0; i < liquid_particleMass; i++) w[x + i] = word_of((real_of(w[x + i]) * a + real_of(w[y + i]) * b) / (a + b));
    w[x + liquid_particleMass] = word_of(a + b);
    flags[other] = 0;
}

// ---- Impulses ----

// liquidsolid.addImpulses: what 256 faces of an axis give to one solid.
// @kernel impulseParts: w=buffer sums_=buffer axis=whole blocks=whole dt=real
static void liquid_impulseParts(device uint *w, device uint *sums_, uint axis, uint blocks, float dt, uint index_) {
    uint own = index_ / blocks, block = index_ % blocks, faces = w[liquid_faceCount + axis];
    uint3 size = uint3(w[liquid_cells], w[liquid_cells + 1], w[liquid_cells + 2]);
    uint nx = size.x, ny = size.y, last = size[axis], stride = axis == 0 ? 1 : axis == 1 ? nx : nx * ny;
    size[axis]++;
    uint field = w[liquid_faceAt + axis], level = w[liquid_levelAt], press = w[liquid_pressureAt];
    float h = real_of(w[liquid_cellSize]);
    float3 push = 0.f, twist = 0.f, place = vec_load(w, liquid_solidWord(own, w) + liquid_solidPlace);
    for (uint f = block * FOLD; f < min(faces, block * FOLD + FOLD); f++) {
        float shut = 1.f - real_of(w[field + faces * liquid_faceArea + f]);
        if (w[field + faces * liquid_faceOwner + f] != own + 1 || !(shut > 0.f)) continue;
        uint3 p = uint3(f % size.x, f / size.x % size.y, f / size.x / size.y);
        uint c = (p.z * ny + p.y) * nx + p.x;
        float dp = 0.f;
        if (p[axis] > 0 && real_of(w[level + c - stride]) < 0.f) dp = real_of(w[press + c - stride]);
        if (p[axis] < last && real_of(w[level + c]) < 0.f) dp -= real_of(w[press + c]);
        float3 one = liquidsolid_along(axis, dp * shut * h * h * dt);
        push += one;
        twist += cross(liquidsolid_middle(w, axis, p.x, p.y, p.z) - place, one);
    }
    for (uint a = 0; a < 3; a++) {
        sums_[(6 * own + a) * blocks + block] = word_of(push[a]);
        sums_[(6 * own + 3 + a) * blocks + block] = word_of(twist[a]);
    }
}

// @kernel impulseSum: w=buffer sums_=buffer blocks=whole
static void liquid_impulseSum(device uint *w, device uint *sums_, uint blocks, uint index_) {
    uint at = liquid_solidWord(index_ / 6, w) + liquid_push3 + index_ % 6;
    float sum = 0.f;
    for (uint i = 0; i < blocks; i++) sum += real_of(sums_[index_ * blocks + i]);
    w[at] = word_of(real_of(w[at]) + sum);
}

// ---- Viscosity ----

// The springs lie in this order: three for each cell, then one for each edge along z, y
// and x. A list of edges has one more place than cells along the two axes across it.
struct Springs { uint n[3], first[4], edges[3]; };

static Springs liquid_springs(device uint *w) {
    Springs s;
    for (uint a = 0; a < 3; a++) s.n[a] = w[liquid_cells + a];
    uint all = s.n[0] * s.n[1] * s.n[2];
    s.edges[0] = (s.n[0] + 1) * (s.n[1] + 1) * s.n[2];
    s.edges[1] = (s.n[0] + 1) * (s.n[2] + 1) * s.n[1];
    s.edges[2] = (s.n[1] + 1) * (s.n[2] + 1) * s.n[0];
    s.first[0] = 0;
    s.first[1] = 3 * all;
    for (uint p = 1; p < 3; p++) s.first[p + 1] = s.first[p] + s.edges[p - 1];
    return s;
}

// The unknown on a face, counted over all axes.
static uint liquid_faceOf(Springs s, uint axis, uint3 p) {
    uint n[3] = {s.n[0], s.n[1], s.n[2]}, before = 0;
    for (uint a = 0; a < axis; a++) before += s.n[0] * s.n[1] * s.n[2] / s.n[a] * (s.n[a] + 1);
    n[axis]++;
    return before + (p.z * n[1] + p.y) * n[0] + p.x;
}

// The four faces of a spring: both beside a cell, or those around an edge.
static uint4 liquid_ends(Springs s, uint spring) {
    if (spring < s.first[1]) {
        uint c = spring / 3, axis = spring % 3;
        uint3 p = uint3(c % s.n[0], c / s.n[0] % s.n[1], c / s.n[0] / s.n[1]), q = p;
        q[axis]++;
        return uint4(liquid_faceOf(s, axis, q), liquid_faceOf(s, axis, p), 0, 0);
    }
    uint plane = spring < s.first[2] ? 0 : spring < s.first[3] ? 1 : 2, e = spring - s.first[plane + 1];
    uint a = plane == 2 ? 1 : 0, b = plane == 0 ? 1 : 2, along = 3 - a - b, na = s.n[a] + 1, nb = s.n[b] + 1;
    uint3 p, q;
    p[a] = e % na;
    p[b] = e / na % nb;
    p[along] = e / na / nb;
    uint4 ends;
    // A face beyond the grid is never an unknown of the spring, so any number will do.
    ends[0] = p[b] < s.n[b] ? liquid_faceOf(s, a, p) : 0;
    q = p;
    q[b]--;
    ends[1] = p[b] > 0 ? liquid_faceOf(s, a, q) : 0;
    ends[2] = p[a] < s.n[a] ? liquid_faceOf(s, b, p) : 0;
    q = p;
    q[a]--;
    ends[3] = p[a] > 0 ? liquid_faceOf(s, b, q) : 0;
    return ends;
}

// The force of every spring for the block `x`.
// @kernel springPull: w=buffer sys=buffer springs=buffer pull=buffer x=whole
static void liquid_springPull(device uint *w, device uint *sys, device uint *springs, device uint *pull, uint x, uint index_) {
    device uint *own = springs + SPRING * index_;
    float sum = 0.f;
    if (own[0]) {
        uint4 ends = liquid_ends(liquid_springs(w), index_);
        uint at = liquidsystem_block(sys, x);
        for (uint n = 0; n < 4; n++)
            if (own[1] >> n & 1) sum += n & 1 ? -real_of(sys[at + ends[n]]) : real_of(sys[at + ends[n]]);
        sum *= real_of(own[0]);
    }
    pull[index_] = word_of(sum);
}

// The springs of the face with this number, and its place in each of them.
struct Around { uint many; uint spring[6]; uint side[6]; };

static Around liquid_aroundFace(Springs s, uint f) {
    uint axis = 0, all = s.n[0] * s.n[1] * s.n[2];
    for (; axis < 2; axis++) {
        uint faces = all / s.n[axis] * (s.n[axis] + 1);
        if (f < faces) break;
        f -= faces;
    }
    uint n[3] = {s.n[0], s.n[1], s.n[2]};
    n[axis]++;
    uint3 p = uint3(f % n[0], f / n[0] % n[1], f / n[0] / n[1]);
    Around r;
    r.many = 0;
    uint stride = axis == 0 ? 1 : axis == 1 ? s.n[0] : s.n[0] * s.n[1], c = (p.z * s.n[1] + p.y) * s.n[0] + p.x;
    if (p[axis] > 0) {
        r.spring[r.many] = 3 * (c - stride) + axis;
        r.side[r.many++] = 0;
    }
    if (p[axis] < s.n[axis]) {
        r.spring[r.many] = 3 * c + axis;
        r.side[r.many++] = 1;
    }
    for (uint other = 0; other < 3; other++) {
        if (other == axis) continue;
        uint a = min(axis, other), b = max(axis, other), along = 3 - a - b, plane = a == 1 ? 2 : b == 1 ? 0 : 1;
        uint na = s.n[a] + 1, nb = s.n[b] + 1;
        uint e = s.first[plane + 1] + (p[along] * nb + p[b]) * na + p[a];
        r.spring[r.many] = e;
        r.side[r.many++] = axis == a ? 0 : 2;
        r.spring[r.many] = e + (other == a ? 1 : na);
        r.side[r.many++] = axis == a ? 1 : 3;
    }
    return r;
}

// The diagonal and the right side of every unknown, from its springs.
// @kernel springRows: w=buffer sys=buffer springs=buffer
static void liquid_springRows(device uint *w, device uint *sys, device uint *springs, uint index_) {
    uint room = sys[liquidsystem_room] + 1, at = liquidsystem_head + index_;
    float d = real_of(sys[at + liquidsystem_single * room]), r = real_of(sys[at + liquidsystem_right * room]);
    if (d > 0.f) {
        Around near = liquid_aroundFace(liquid_springs(w), index_);
        for (uint n = 0; n < near.many; n++) {
            device uint *own = springs + SPRING * near.spring[n];
            if (!own[0] || !(own[1] >> near.side[n] & 1)) continue;
            float weight = real_of(own[0]), fixed_ = real_of(own[2]);
            d += weight;
            r -= weight * (near.side[n] & 1 ? -fixed_ : fixed_);
        }
    }
    sys[at + liquidsystem_diagonal * room] = word_of(d);
    sys[at + liquidsystem_right * room] = word_of(r);
}

// liquidsystem.multiply from the side of an unknown, with the product to sum up.
// @kernel springSum: w=buffer sys=buffer springs=buffer pull=buffer sums_=buffer x=whole
static void liquid_springSum(device uint *w, device uint *sys, device uint *springs, device uint *pull, device uint *sums_, uint x, uint index_) {
    uint room = sys[liquidsystem_room] + 1, at = liquidsystem_head + index_;
    float mass = real_of(sys[at + liquidsystem_single * room]), own = real_of(sys[at + x * room]), sum = 0.f;
    if (mass > 0.f) {
        sum = mass * own;
        Around near = liquid_aroundFace(liquid_springs(w), index_);
        for (uint n = 0; n < near.many; n++) {
            uint s = near.spring[n];
            if (springs[SPRING * s] && springs[SPRING * s + 1] >> near.side[n] & 1) sum += near.side[n] & 1 ? -real_of(pull[s]) : real_of(pull[s]);
        }
    }
    sys[at + liquidsystem_image * room] = word_of(sum);
    sums_[index_] = word_of(own * sum);
}

// ---- The implicit tension ----

// The same for the springs of liquidtension.applyAxis: three for each face, to the next
// ones along x, y and z.

// @kernel linkSum: sys=buffer springs=buffer sums_=buffer x=whole sx=whole sy=whole
static void liquid_linkSum(device uint *sys, device uint *springs, device uint *sums_, uint x, uint sx, uint sy, uint index_) {
    uint room = sys[liquidsystem_room] + 1, at = liquidsystem_head + index_, from = at + x * room;
    float mass = real_of(sys[at + liquidsystem_single * room]), own = real_of(sys[from]), sum = 0.f;
    if (mass > 0.f) {
        sum = mass * own;
        uint stride[3] = {1, sx, sx * sy};
        for (uint a = 0; a < 3; a++) {
            float up = real_of(springs[SPRING * (3 * index_ + a)]);
            if (up > 0.f) sum += up * (own - real_of(sys[from + stride[a]]));
            float down = index_ >= stride[a] ? real_of(springs[SPRING * (3 * (index_ - stride[a]) + a)]) : 0.f;
            if (down > 0.f) sum += down * (own - real_of(sys[from - stride[a]]));
        }
    }
    sys[at + liquidsystem_image * room] = word_of(sum);
    sums_[index_] = word_of(own * sum);
}

// @kernel linkRows: sys=buffer springs=buffer sx=whole sy=whole
static void liquid_linkRows(device uint *sys, device uint *springs, uint sx, uint sy, uint index_) {
    uint room = sys[liquidsystem_room] + 1, at = liquidsystem_head + index_, stride[3] = {1, sx, sx * sy};
    float d = real_of(sys[at + liquidsystem_single * room]);
    for (uint a = 0; a < 3 && d > 0.f; a++) {
        d += real_of(springs[SPRING * (3 * index_ + a)]);
        if (index_ >= stride[a]) d += real_of(springs[SPRING * (3 * (index_ - stride[a]) + a)]);
    }
    sys[at + liquidsystem_diagonal * room] = word_of(d);
}

// The first residual of both systems and the largest right side. `lane` is where the
// second list of numbers to sum up starts, and the third one follows it.
// @kernel springFirst: sys=buffer sums_=buffer lane=whole
static void liquid_springFirst(device uint *sys, device uint *sums_, uint lane, uint index_) {
    uint room = sys[liquidsystem_room] + 1, at = liquidsystem_head + index_;
    float d = real_of(sys[at + liquidsystem_diagonal * room]), b = real_of(sys[at + liquidsystem_right * room]);
    float e = d > 0.f ? b - real_of(sys[at + liquidsystem_image * room]) : 0.f, z = d > 0.f ? e / d : 0.f;
    sys[at + liquidsystem_residual * room] = word_of(e);
    sys[at + liquidsystem_inverse * room] = word_of(z);
    sys[at + liquidsystem_search * room] = word_of(z);
    sums_[index_] = word_of(abs(b));
    sums_[lane + index_] = word_of(abs(e));
    sums_[2 * lane + index_] = word_of(e * z);
}

// Divide the residual by the diagonal.
// @kernel springNext: sys=buffer sums_=buffer
static void liquid_springNext(device uint *sys, device uint *sums_, uint index_) {
    uint room = sys[liquidsystem_room] + 1, at = liquidsystem_head + index_;
    float d = real_of(sys[at + liquidsystem_diagonal * room]), e = real_of(sys[at + liquidsystem_residual * room]);
    float z = d > 0.f ? e / d : 0.f;
    sys[at + liquidsystem_inverse * room] = word_of(z);
    sums_[index_] = word_of(e * z);
}

// The goal from the largest right side, which lies in the register PRODUCT.
// @kernel springGoal: tolerance=real
static void liquid_springGoal(device uint *held_, float tolerance) {
    held_[GOAL] = word_of(max(tolerance * max(real_of(held_[PRODUCT]), 1e-12f), 1e-15f));
    if (real_of(held_[WORST]) <= real_of(held_[GOAL])) held_[DONE] = 1;
}

// ---- Pressure ----

// The registers hold how many cells are wet, whether one of them touches the air, and the
// sum of the right sides. A full closed tank has a free constant, so its mean goes.
// @kernel flowMean: total=whole openAir=whole sum=whole mean=whole
static void liquid_flowMean(device uint *held_, uint total, uint openAir, uint sum, uint mean) {
    if (held_[total] == 0) held_[DONE] = 1;
    held_[mean] = held_[openAir] || held_[total] == 0 ? 0 : word_of(real_of(held_[sum]) / float(held_[total]));
}

// The first residual is the right side, and the answer starts at zero.
// @kernel flowFirst: a=buffer sums_=buffer at=whole size=whole
static void liquid_flowFirst(device uint *a, device uint *sums_, uint at, uint size, uint index_) {
    bool wet = real_of(a[at + index_]) > 0.f;
    float b = wet ? real_of(a[at + liquidpressure_right * size + index_]) : 0.f;
    a[at + liquidpressure_residual * size + index_] = word_of(b);
    a[at + liquidpressure_answer * size + index_] = 0;
    a[at + liquidpressure_search * size + index_] = 0;
    sums_[index_] = word_of(abs(b));
}

// kernel solidNodes: w=buffer
kernel void solidNodes(device uint *buffer0 [[buffer(0)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    liquidsolid_k_solidNodes(buffer0, index_);
}

// kernel solidCells: w=buffer
kernel void solidCells(device uint *buffer0 [[buffer(0)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    liquidsolid_k_solidCells(buffer0, index_);
}

// kernel solidFaces: w=buffer axis=whole
kernel void solidFaces(device uint *buffer0 [[buffer(0)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    liquidsolid_k_solidFaces(buffer0, words_[0], index_);
}

// kernel advect: w=buffer out=buffer from=whole axis=whole dt=real
kernel void advect(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    liquidgrid_k_advect(buffer0, buffer1, words_[0], words_[1], real_of(words_[2]), index_);
}

// kernel average: w=buffer carried=buffer axis=whole carries=whole
kernel void average(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    liquidgrid_k_average(buffer0, buffer1, words_[0], words_[1], index_);
}

// kernel below: w=buffer level=buffer carried=buffer axis=whole
kernel void below(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    liquidgrid_k_below(buffer0, buffer1, buffer2, words_[0], index_);
}

// kernel levelCarried: w=buffer carried=buffer
kernel void levelCarried(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    liquidgrid_k_levelCarried(buffer0, buffer1, index_);
}

// kernel soak: w=buffer before=buffer
kernel void soak(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    liquidgrid_k_soak(buffer0, buffer1, index_);
}

// kernel distanceEdge: w=buffer frozen=buffer d=buffer
kernel void distanceEdge(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    liquidgrid_k_distanceEdge(buffer0, buffer1, buffer2, index_);
}

// kernel distanceEnd: w=buffer d=buffer
kernel void distanceEnd(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    liquidgrid_k_distanceEnd(buffer0, buffer1, index_);
}

// kernel remember: w=buffer axis=whole
kernel void remember(device uint *buffer0 [[buffer(0)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    liquidgrid_k_remember(buffer0, words_[0], index_);
}

// kernel pull: w=buffer dt=real axis=whole
kernel void pull(device uint *buffer0 [[buffer(0)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    liquidgrid_k_pull(buffer0, real_of(words_[0]), words_[1], index_);
}

// kernel reachFind: w=buffer todo=buffer at=whole mark=whole sx=whole sy=whole sz=whole
kernel void reachFind(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    liquidgrid_k_reachFind(buffer0, buffer1, words_[0], words_[1], words_[2], words_[3], words_[4], 0u, index_);
}

// kernel extendChange: w=buffer change=buffer axis=whole
kernel void extendChange(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    liquidgrid_k_extendChange(buffer0, buffer1, words_[0], index_, index_);
}

// kernel extendKeep: w=buffer change=buffer axis=whole
kernel void extendKeep(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    liquidgrid_k_extendKeep(buffer0, buffer1, words_[0], index_);
}

// kernel extendSolid: w=buffer axis=whole
kernel void extendSolid(device uint *buffer0 [[buffer(0)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    liquidgrid_k_extendSolid(buffer0, words_[0], index_);
}

// kernel carry: w=buffer sums_=buffer dt=real
kernel void carry(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    liquidgrid_k_carry(buffer0, buffer1, real_of(words_[0]), index_, total_);
}

// kernel adhereField: w=buffer push3=buffer
kernel void adhereField(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    liquidtension_k_adhereField(buffer0, buffer1, index_);
}

// kernel adhereFaces: w=buffer push3=buffer dt=real axis=whole
kernel void adhereFaces(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    liquidtension_k_adhereFaces(buffer0, buffer1, real_of(words_[0]), words_[1], index_);
}

// kernel tensionDry: w=buffer s=buffer shift=real
kernel void tensionDry(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    liquidtension_k_tensionDry(buffer0, buffer1, real_of(words_[0]), index_);
}

// kernel tensionSmooth: w=buffer s=buffer t=buffer shift=real
kernel void tensionSmooth(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    liquidtension_k_tensionSmooth(buffer0, buffer1, buffer2, real_of(words_[0]), index_);
}

// kernel tensionNormals: w=buffer s=buffer out=buffer
kernel void tensionNormals(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    liquidtension_k_tensionNormals(buffer0, buffer1, buffer2, index_);
}

// kernel tensionCurve: w=buffer m=buffer out=buffer
kernel void tensionCurve(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    liquidtension_k_tensionCurve(buffer0, buffer1, buffer2, index_);
}

// kernel wetShare: w=buffer fill=buffer sums_=buffer
kernel void wetShare(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    liquidviscosity_k_wetShare(buffer0, buffer1, buffer2, index_, total_);
}

// kernel viscosityEven: o=buffer out=buffer
kernel void viscosityEven(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    liquidviscosity_k_viscosityEven(buffer0, buffer1, index_);
}

// kernel viscosityCells: w=buffer o=buffer fill=buffer out=buffer grip=real
kernel void viscosityCells(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], device uint *buffer3 [[buffer(3)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    liquidviscosity_k_viscosityCells(buffer0, buffer1, buffer2, buffer3, real_of(words_[0]), index_);
}

// kernel faceKinds: w=buffer sys=buffer fill=buffer out=buffer axis=whole base=whole
kernel void faceKinds(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], device uint *buffer3 [[buffer(3)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    liquidviscosity_k_faceKinds(buffer0, buffer1, buffer2, buffer3, words_[0], words_[1], index_);
}

// kernel cellSprings: w=buffer fill=buffer mu=buffer u=buffer v=buffer s=buffer sys=buffer pairs=buffer dt=real
kernel void cellSprings(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], device uint *buffer3 [[buffer(3)]], device uint *buffer4 [[buffer(4)]], device uint *buffer5 [[buffer(5)]], device uint *buffer6 [[buffer(6)]], device uint *buffer7 [[buffer(7)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    liquidviscosity_k_cellSprings(buffer0, buffer1, buffer2, buffer3, buffer4, buffer5, buffer6, buffer7, real_of(words_[0]), index_);
}

// kernel edgeSprings: sys=buffer p=buffer first=buffer second=buffer fill=buffer mu=buffer springs=buffer alpha=real grip=real other=real from=whole
kernel void edgeSprings(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], device uint *buffer3 [[buffer(3)]], device uint *buffer4 [[buffer(4)]], device uint *buffer5 [[buffer(5)]], device uint *buffer6 [[buffer(6)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    liquidviscosity_k_edgeSprings(buffer0, buffer1, buffer2, buffer3, buffer4, buffer5, buffer6, real_of(words_[0]), real_of(words_[1]), real_of(words_[2]), words_[3], index_);
}

// kernel faceSpeeds: w=buffer sys=buffer codes=buffer axis=whole
kernel void faceSpeeds(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    liquidviscosity_k_faceSpeeds(buffer0, buffer1, buffer2, words_[0], index_);
}

// kernel linkFaces: w=buffer s=buffer m=buffer kappa=buffer codes=buffer spike=buffer norm=buffer sys=buffer axis=whole dt=real
kernel void linkFaces(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], device uint *buffer3 [[buffer(3)]], device uint *buffer4 [[buffer(4)]], device uint *buffer5 [[buffer(5)]], device uint *buffer6 [[buffer(6)]], device uint *buffer7 [[buffer(7)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    liquidtension_k_linkFaces(buffer0, buffer1, buffer2, buffer3, buffer4, buffer5, buffer6, buffer7, words_[0], real_of(words_[1]), index_);
}

// kernel linkSprings: w=buffer codes=buffer spike=buffer norm=buffer sys=buffer pairs=buffer axis=whole dt=real
kernel void linkSprings(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], device uint *buffer3 [[buffer(3)]], device uint *buffer4 [[buffer(4)]], device uint *buffer5 [[buffer(5)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    liquidtension_k_linkSprings(buffer0, buffer1, buffer2, buffer3, buffer4, buffer5, words_[0], real_of(words_[1]), index_);
}

// kernel linkSpeeds: w=buffer codes=buffer sys=buffer axis=whole
kernel void linkSpeeds(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    liquidtension_k_linkSpeeds(buffer0, buffer1, buffer2, words_[0], index_);
}

// kernel curveSmooth: w=buffer s=buffer t=buffer
kernel void curveSmooth(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    liquidpressure_k_curveSmooth(buffer0, buffer1, buffer2, index_);
}

// kernel curve: w=buffer s=buffer out=buffer
kernel void curve(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    liquidpressure_k_curve(buffer0, buffer1, buffer2, index_);
}

// kernel pressureSystem: w=buffer a=buffer kappa=buffer sums_=buffer dt=real
kernel void pressureSystem(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], device uint *buffer3 [[buffer(3)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    liquidpressure_k_pressureSystem(buffer0, buffer1, buffer2, buffer3, real_of(words_[0]), index_, total_);
}

// kernel pressureMean: a=buffer mean=held-real
kernel void pressureMean(device uint *buffer0 [[buffer(0)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    liquidpressure_k_pressureMean(buffer0, real_of(held_[words_[0]]), index_);
}

// kernel pressureWrite: w=buffer a=buffer dt=real
kernel void pressureWrite(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    liquidpressure_k_pressureWrite(buffer0, buffer1, real_of(words_[0]), index_);
}

// kernel pressurePush: w=buffer a=buffer kappa=buffer axis=whole pull=real
kernel void pressurePush(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    liquidpressure_k_pressurePush(buffer0, buffer1, buffer2, words_[0], real_of(words_[1]), index_);
}

// kernel divergence: w=buffer a=buffer sums_=buffer
kernel void divergence(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    liquidpressure_k_divergence(buffer0, buffer1, buffer2, index_, total_);
}

// kernel bridgePairs: w=buffer list=buffer counts=buffer pairs=buffer split=real fill=whole
kernel void bridgePairs(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], device uint *buffer3 [[buffer(3)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    liquidsheet_k_bridgePairs(buffer0, buffer1, buffer2, buffer3, real_of(words_[0]), words_[1], index_);
}

// kernel seedsWanted: w=buffer counts=buffer sums_=buffer
kernel void seedsWanted(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    liquidsheet_k_seedsWanted(buffer0, buffer1, buffer2, index_, total_);
}

// kernel measure: w=buffer sums_=buffer
kernel void measure(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    liquidsolver_k_measure(buffer0, buffer1, index_, total_);
}

// kernel fastest: w=buffer sums_=buffer
kernel void fastest(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    liquidsolver_k_fastest(buffer0, buffer1, index_, total_);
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

// kernel binCount: w=buffer list=buffer cells=buffer
kernel void binCount(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    liquid_binCount(buffer0, buffer1, buffer2, index_);
}

// kernel binPlace: list=buffer cells=buffer next=buffer n=whole
kernel void binPlace(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    liquid_binPlace(buffer0, buffer1, buffer2, words_[0], index_);
}

// kernel binSort: list=buffer n=whole
kernel void binSort(device uint *buffer0 [[buffer(0)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    liquid_binSort(buffer0, words_[0], index_);
}

// kernel binCopy: w=buffer list=buffer sorted=buffer n=whole many=whole
kernel void binCopy(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    liquid_binCopy(buffer0, buffer1, buffer2, words_[0], words_[1], index_);
}

// kernel spread: w=buffer list=buffer sorted=buffer axis=whole
kernel void spread(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    liquid_spread(buffer0, buffer1, buffer2, words_[0], index_);
}

// kernel surface: w=buffer list=buffer sorted=buffer cups=whole
kernel void surface(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    liquid_surface(buffer0, buffer1, buffer2, words_[0], index_);
}

// kernel sweep: w=buffer frozen=buffer d=buffer color=whole
kernel void sweep(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    liquid_sweep(buffer0, buffer1, buffer2, words_[0], index_);
}

// kernel reachWrite: w=buffer todo=buffer at=whole mark=whole many=whole
kernel void reachWrite(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    liquid_reachWrite(buffer0, buffer1, words_[0], words_[1], words_[2], index_);
}

// kernel compact: w=buffer flags=buffer to=buffer first=whole
kernel void compact(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    liquid_compact(buffer0, buffer1, buffer2, words_[0], index_);
}

// kernel keepCount: w=buffer flags=buffer counts=buffer
kernel void keepCount(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    liquid_keepCount(buffer0, buffer1, buffer2, index_);
}

// kernel seed: w=buffer starts=buffer flags=buffer first=whole stateLow=whole stateHigh=whole
kernel void seed(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    liquid_seed(buffer0, buffer1, buffer2, words_[0], words_[1], words_[2], index_);
}

// kernel joinPairs: w=buffer list=buffer counts=buffer pairs=buffer fill=whole close=real
kernel void joinPairs(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], device uint *buffer3 [[buffer(3)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    liquid_joinPairs(buffer0, buffer1, buffer2, buffer3, words_[0], real_of(words_[1]), index_);
}

// kernel bridgeMake: w=buffer made=buffer fresh=buffer
kernel void bridgeMake(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    liquid_bridgeMake(buffer0, buffer1, buffer2, index_);
}

// kernel setMass: w=buffer made=buffer at=whole
kernel void setMass(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    liquid_setMass(buffer0, buffer1, words_[0], index_);
}

// kernel joinMake: w=buffer made=buffer flags=buffer at=whole
kernel void joinMake(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    liquid_joinMake(buffer0, buffer1, buffer2, words_[0], index_);
}

// kernel impulseParts: w=buffer sums_=buffer axis=whole blocks=whole dt=real
kernel void impulseParts(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    liquid_impulseParts(buffer0, buffer1, words_[0], words_[1], real_of(words_[2]), index_);
}

// kernel impulseSum: w=buffer sums_=buffer blocks=whole
kernel void impulseSum(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    liquid_impulseSum(buffer0, buffer1, words_[0], index_);
}

// kernel springPull: w=buffer sys=buffer springs=buffer pull=buffer x=whole
kernel void springPull(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], device uint *buffer3 [[buffer(3)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    liquid_springPull(buffer0, buffer1, buffer2, buffer3, words_[0], index_);
}

// kernel springRows: w=buffer sys=buffer springs=buffer
kernel void springRows(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    liquid_springRows(buffer0, buffer1, buffer2, index_);
}

// kernel springSum: w=buffer sys=buffer springs=buffer pull=buffer sums_=buffer x=whole
kernel void springSum(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], device uint *buffer3 [[buffer(3)]], device uint *buffer4 [[buffer(4)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    liquid_springSum(buffer0, buffer1, buffer2, buffer3, buffer4, words_[0], index_);
}

// kernel linkSum: sys=buffer springs=buffer sums_=buffer x=whole sx=whole sy=whole
kernel void linkSum(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    liquid_linkSum(buffer0, buffer1, buffer2, words_[0], words_[1], words_[2], index_);
}

// kernel linkRows: sys=buffer springs=buffer sx=whole sy=whole
kernel void linkRows(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    liquid_linkRows(buffer0, buffer1, words_[0], words_[1], index_);
}

// kernel springFirst: sys=buffer sums_=buffer lane=whole
kernel void springFirst(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    liquid_springFirst(buffer0, buffer1, words_[0], index_);
}

// kernel springNext: sys=buffer sums_=buffer
kernel void springNext(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    liquid_springNext(buffer0, buffer1, index_);
}

// kernel springGoal: tolerance=real
kernel void springGoal(constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    liquid_springGoal(held_, real_of(words_[0]));
}

// kernel flowMean: total=whole openAir=whole sum=whole mean=whole
kernel void flowMean(constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    liquid_flowMean(held_, words_[0], words_[1], words_[2], words_[3]);
}

// kernel flowFirst: a=buffer sums_=buffer at=whole size=whole
kernel void flowFirst(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    liquid_flowFirst(buffer0, buffer1, words_[0], words_[1], index_);
}
