// Made by solve.py from solve_core.metal, solve_stamp_core.metal and the
// packages below. Do not edit: change those and run it again.
// from f55677bfbd7d3bedb77f0c3971d931ed07f433c4: color fluid num solve stamp stampcloud stampgfx vec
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

constant uint stampcloud_blown = 6u;
constant uint stampcloud_deep = 2u;
constant uint stampcloud_envelope = 12u;
constant uint stampcloud_erode = 5u;
constant uint stampcloud_glow = 20u;
constant uint stampcloud_lit = 19u;
constant uint stampcloud_mass = 13u;
constant uint stampcloud_peaks = 23u;
constant uint stampcloud_seedWord = 7u;
constant uint stampcloud_shift = 3u;
constant uint stampcloud_sigma = 4u;
constant uint stampcloud_sun = 8u;
constant uint stampcloud_tall = 1u;
constant uint stampcloud_wide = 0u;

// Stamps, lens cards, clouds and waves. For packages/gpustamp.

// ---- For packages/stamp and its relatives ----

// Interleaved gradient noise of whole numbers, which decides where a print has a dot. A
// float would lose the digits that matter, so this counts in parts of 2^64.
static uint stamp_dot(uint x, uint y, ulong times) {
    ulong a = 1237971324963329280ul * x + 107676412169853712ul * y;
    return uint((a >> 32) * times >> 26);
}

static float stamp_ign(float x, float y) {
    // Whole parts exactly, and what is left as a float.
    float i = floor(x), j = floor(y), rest = fract(0.06711056f * (x - i) + 0.00583715f * (y - j));
    ulong a = 1237971324963329280ul * uint(i) + 107676412169853712ul * uint(j) + (ulong(rest * 0x1p24f) << 40);
    return float(uint((a >> 32) * 3555623499ul >> 26)) * 0x1p-32f;
}

static float stampcloud_jitter(uint x, uint y) { return float(stamp_dot(x, y, 3555561832ul)) * 0x1p-32f; }

struct stamp_Rect {
    float x;
    float y;
    float w;
    float h;
};

struct color_Rgb {
    float r;
    float g;
    float b;
};

template <typename G_>
static float stampcloud_floorOf(G_ g) {
    return -0.08f - 1.5f * real_of(g[stampcloud_erode]);
}

static float stampcloud_cell(float x, float y, float z, float rx, float ry, float rz) {
    float a = x / rx;
    float b = y / ry;
    float e = z / rz;
    return (1.0f - sqrt(a * a + b * b + e * e)) * num_min(rx, num_min(ry, rz));
}

static float stampcloud_weld(float a, float b) {
    float over = num_max(0.0f, 0.44f - num_abs(a - b));
    return num_max(a, b) + over * over / 0.44f * 0.25f;
}

far_call static float stampcloud_body(float x, float y, float z) {
    float d = stampcloud_cell(x, y + 1.14f, z, 4.45f, 1.12f, 3.16f);
    d = stampcloud_weld(d, stampcloud_cell(x + 0.66f, y - 0.1f, z + 0.42f, 1.87f, 2.17f, 1.6f));
    d = stampcloud_weld(d, stampcloud_cell(x + 2.02f, y - 0.02f, z - 0.47f, 1.29f, 1.46f, 1.28f));
    d = stampcloud_weld(d, stampcloud_cell(x - 0.65f, y + 0.21f, z - 0.89f, 1.49f, 1.36f, 1.55f));
    d = stampcloud_weld(d, stampcloud_cell(x - 2.38f, y + 0.3f, z + 0.47f, 1.43f, 1.29f, 1.58f));
    return num_min(d, y + 1.82f);
}

static uint stamp_low32(float x) {
    return uint(int(x)) & 0xFFFFFFFFu;
}

static uint stamp_stir(uint v) {
    uint x = (v ^ (v >> 16u)) * 0x7FEB352Du & 0xFFFFFFFFu;
    x = (x ^ (x >> 15u)) * 0x846CA68Bu & 0xFFFFFFFFu;
    return x ^ (x >> 16u);
}

static float stampcloud_corner(uint i) {
    return float(stamp_stir(i & 0xFFFFFFFFu) >> 8u) / 8388608.0f - 1.0f;
}

far_call static float stampcloud_grain(float x, float y, float z) {
    float ix = num_floor(x);
    float iy = num_floor(y);
    float iz = num_floor(z);
    uint i = stamp_low32(ix) + 1319u * stamp_low32(iy) + 195017u * stamp_low32(iz);
    float fx = x - ix;
    float fy = y - iy;
    float fz = z - iz;
    fx = fx * fx * (3.0f - 2.0f * fx);
    fy = fy * fy * (3.0f - 2.0f * fy);
    fz = fz * fz * (3.0f - 2.0f * fz);
    float a = stampcloud_corner(i);
    a = a + (stampcloud_corner(i + 195017u) - a) * fz;
    float b = stampcloud_corner(i + 1u);
    b = b + (stampcloud_corner(i + 195018u) - b) * fz;
    a = a + (b - a) * fx;
    float e = stampcloud_corner(i + 1319u);
    e = e + (stampcloud_corner(i + 196336u) - e) * fz;
    b = stampcloud_corner(i + 1320u);
    b = b + (stampcloud_corner(i + 196337u) - b) * fz;
    e = e + (b - e) * fx;
    return a + (e - a) * fy;
}

static float stampcloud_shape(float x, float y, float z, float qx, float qy, float qz) {
    float wx = stampcloud_grain(qx * 0.81f, qy * 0.81f, qz * 0.81f);
    float wy = stampcloud_grain(qx * 0.87f + 9.0f, qy * 0.87f + 9.0f, qz * 0.87f + 9.0f);
    float wz = stampcloud_grain(qx * 0.83f - 4.0f, qy * 0.83f - 4.0f, qz * 0.83f - 4.0f);
    float d = stampcloud_body(x + 0.36f * wx, y + 0.36f * wy, z + 0.36f * wz);
    float rx = qx * 1.43f + 0.43f * wx;
    float ry = qy * 1.43f + 0.43f * wy;
    float rz = qz * 1.43f + 0.43f * wz;
    float scale = 0.63f;
    for (uint i = 0u; i < 4u; i++) {
        d = d + scale * (0.33f - num_abs(stampcloud_grain(rx, ry, rz)));
        float nx = 2.1f * (0.8f * ry + 0.6f * rz) + 7.21f;
        float ny = 2.1f * (0.6f * ry - 0.8f * rz) + 7.21f;
        rz = 2.1f * rx + 7.21f;
        rx = nx;
        ry = ny;
        scale = scale * 0.55f;
    }
    return num_min(num_min(1.0f - num_abs(x) * 0.2f, num_min(1.0f - num_abs(y) / 3.0f, 1.0f - num_abs(z) * 0.25f)) * 3.3f - 0.27f, d);
}

template <typename G_>
static void stampcloud_k_cloudShape(G_ g, uint z, uint to, uint index_) {
    uint w = g[stampcloud_wide];
    uint h = g[stampcloud_tall];
    uint d = g[stampcloud_deep];
    float t = real_of(g[stampcloud_blown]);
    float sx = float(g[stampcloud_seedWord] & 255u) * 0.81f;
    float sy = float((g[stampcloud_seedWord] >> 8u) & 255u) * 0.81f;
    float sz = float((g[stampcloud_seedWord] >> 16u) & 255u) * 0.81f;
    float skip = stampcloud_floorOf(g) - 1.06f - 11.0f / float(w) * 1.733f;
    float pz = ((float(z) + 0.5f) / float(d) - 0.5f) * 8.0f;
    uint at_ = index_;
    uint x = at_ % (w);
    at_ = at_ / (w);
    uint y = at_;
    float py = ((float(y) + 0.5f) / float(h) - 0.5f) * 6.0f;
    float px = ((float(x) + 0.5f) / float(w) - 0.5f) * 10.0f;
    float rough = stampcloud_body(px, py, pz);
    if (rough > skip || (x == 0u) || (y == 0u) || (z == 0u) || (x + 1u == w) || (y + 1u == h) || (z + 1u == d)) {
        rough = stampcloud_shape(px, py, pz, px + sx - t * (1.0f + 0.18f * py), py + sy - 0.31f * t, pz + sz - 0.06f * t);
    } else {
        rough = rough + 1.06f;
    }
    g[to + y * w + x] = word_of(rough);
}

static float stampcloud_smooth(float a, float b, float x) {
    float t = num_clamp01((x - a) / (b - a));
    return t * t * (3.0f - 2.0f * t);
}

static float stampcloud_mist(float d) {
    return stampcloud_smooth(-0.08f, 0.23f, d);
}

template <typename G_>
static void stampcloud_k_cloudMist(G_ g, uint index_) {
    uint at_ = index_;
    uint i = at_;
    float rough = real_of(g[g[stampcloud_envelope] + i]);
    if (rough > -0.08f) {
        g[g[stampcloud_mass] + i] = word_of(stampcloud_mist(rough));
    }
}

template <typename G_>
static void stampcloud_k_cloudHalve(G_ g, uint from, uint n, uint first, uint to, uint w, uint h, uint index_) {
    uint at_ = index_;
    uint x = at_ % (w / 2u);
    at_ = at_ / (w / 2u);
    uint y = at_ % (h / 2u);
    at_ = at_ / (h / 2u);
    uint z = at_;
    uint p = from + ((z * 2u * h + y * 2u) * w + x * 2u) * n + first;
    uint q = p + w * h * n;
    float sum = real_of(g[p]) + real_of(g[p + n]) + real_of(g[p + w * n]) + real_of(g[p + w * n + n]);
    sum = sum + real_of(g[q]) + real_of(g[q + n]) + real_of(g[q + w * n]) + real_of(g[q + w * n + n]);
    g[to + (z * (h / 2u) + y) * (w / 2u) + x] = word_of(sum / 8.0f);
}

template <typename G_>
static void stampcloud_k_cloudPeaks(G_ g, uint index_) {
    uint w = g[stampcloud_wide];
    uint h = g[stampcloud_tall];
    uint d = g[stampcloud_deep];
    uint at_ = index_;
    uint bx = at_ % (w / 4u);
    at_ = at_ / (w / 4u);
    uint by = at_ % (h / 4u);
    at_ = at_ / (h / 4u);
    uint bz = at_;
    float top = -1000000000.0f;
    if ((bx == 0u) || (by == 0u) || (bz == 0u) || (bx + 1u == w / 4u) || (by + 1u == h / 4u) || (bz + 1u == d / 4u)) {
        top = 0.0f;
    }
    for (uint z = 0u; z < 6u; z++) {
        for (uint y = 0u; y < 6u; y++) {
            uint cy = by * 4u + y;
            uint cz = bz * 4u + z;
            if (((cy >= 1u && cz >= 1u) && cy <= h) && cz <= d) {
                for (uint x = 0u; x < 6u; x++) {
                    uint cx = bx * 4u + x;
                    if (cx >= 1u && cx <= w) {
                        float v = real_of(g[g[stampcloud_envelope] + ((cz - 1u) * h + cy - 1u) * w + cx - 1u]);
                        if (v > top) {
                            top = v;
                        }
                    }
                }
            }
        }
    }
    g[g[stampcloud_peaks] + (bz * (h / 4u) + by) * (w / 4u) + bx] = word_of(top);
}

template <typename G_>
far_call static float stampcloud_tap(G_ g, uint at, uint w, uint h, uint d, uint n, float u, float v, float s) {
    float x = u * float(w) + 0.5f;
    float y = v * float(h) + 0.5f;
    float z = s * float(d) + 0.5f;
    if (!(x > 0.0f) || !(y > 0.0f) || !(z > 0.0f) || x >= float(w + 1u) || y >= float(h + 1u) || z >= float(d + 1u)) {
        return 0.0f;
    }
    uint i = uint(x);
    uint j = uint(y);
    uint k = uint(z);
    float fx = x - float(i);
    float fy = y - float(j);
    float fz = z - float(k);
    if (((((i >= 1u && j >= 1u) && k >= 1u) && i < w) && j < h) && k < d) {
        uint p = at + (((k - 1u) * h + j - 1u) * w + i - 1u) * n;
        float a = real_of(g[p]);
        a = a + (real_of(g[p + n]) - a) * fx;
        uint q = p + w * n;
        float b = real_of(g[q]);
        b = b + (real_of(g[q + n]) - b) * fx;
        a = a + (b - a) * fy;
        p = p + w * h * n;
        q = q + w * h * n;
        b = real_of(g[p]);
        b = b + (real_of(g[p + n]) - b) * fx;
        float e = real_of(g[q]);
        e = e + (real_of(g[q + n]) - e) * fx;
        return a + (b + (e - b) * fy - a) * fz;
    }
    float sum = 0.0f;
    for (uint m = 0u; m < 8u; m++) {
        uint cx = i + m % 2u;
        uint cy = j + m / 2u % 2u;
        uint cz = k + m / 4u;
        if (((((cx >= 1u && cy >= 1u) && cz >= 1u) && cx <= w) && cy <= h) && cz <= d) {
            float a = fx;
            if (m % 2u == 0u) {
                a = 1.0f - fx;
            }
            float b = fy;
            if (m / 2u % 2u == 0u) {
                b = 1.0f - fy;
            }
            float e = fz;
            if (m / 4u == 0u) {
                e = 1.0f - fz;
            }
            sum = sum + a * b * e * real_of(g[at + (((cz - 1u) * h + cy - 1u) * w + cx - 1u) * n]);
        }
    }
    return sum;
}

template <typename G_>
static float stampcloud_massAt(G_ g, float x, float y, float z, float level) {
    float lod = num_max(level - float(g[stampcloud_shift]), 0.0f);
    uint i = uint(lod);
    float u = x / 10.0f + 0.5f;
    float v = y / 6.0f + 0.5f;
    float s = z / 8.0f + 0.5f;
    float a = stampcloud_tap(g, g[stampcloud_mass + i], g[stampcloud_wide] >> i, g[stampcloud_tall] >> i, g[stampcloud_deep] >> i, 1u, u, v, s);
    if (lod == float(i)) {
        return a;
    }
    i = i + 1u;
    return a + (stampcloud_tap(g, g[stampcloud_mass + i], g[stampcloud_wide] >> i, g[stampcloud_tall] >> i, g[stampcloud_deep] >> i, 1u, u, v, s) - a) * (lod - float(i - 1u));
}

template <typename G_>
static bool stampcloud_wanted(G_ g, uint x, uint y, uint z, float low) {
    uint bw = g[stampcloud_wide] / 4u;
    uint bh = g[stampcloud_tall] / 4u;
    uint bd = g[stampcloud_deep] / 4u;
    for (uint m = 0u; m < 8u; m++) {
        uint cx = x / 4u;
        if (m % 2u == 1u) {
            if ((x % 4u == 0u) && cx > 0u) {
                cx = cx - 1u;
            }
            if ((x % 4u == 3u) && cx + 1u < bw) {
                cx = cx + 1u;
            }
        }
        uint cy = y / 4u;
        if (m / 2u % 2u == 1u) {
            if ((y % 4u == 0u) && cy > 0u) {
                cy = cy - 1u;
            }
            if ((y % 4u == 3u) && cy + 1u < bh) {
                cy = cy + 1u;
            }
        }
        uint cz = z / 4u;
        if (m / 4u == 1u) {
            if ((z % 4u == 0u) && cz > 0u) {
                cz = cz - 1u;
            }
            if ((z % 4u == 3u) && cz + 1u < bd) {
                cz = cz + 1u;
            }
        }
        if (real_of(g[g[stampcloud_peaks] + (cz * bh + cy) * bw + cx]) >= low) {
            return true;
        }
    }
    return false;
}

template <typename G_, typename STEPS_>
static void stampcloud_k_cloudLight(G_ g, STEPS_ steps, uint z, uint to, uint index_) {
    uint w = g[stampcloud_wide];
    uint h = g[stampcloud_tall];
    uint d = g[stampcloud_deep];
    float thick = real_of(g[stampcloud_sigma]);
    float lx = real_of(g[stampcloud_sun]);
    float ly = real_of(g[stampcloud_sun + 1u]);
    float lz = real_of(g[stampcloud_sun + 2u]);
    float low = stampcloud_floorOf(g);
    float pz = ((float(z) + 0.5f) / float(d) - 0.5f) * 8.0f;
    uint at_ = index_;
    uint x = at_ % (w);
    at_ = at_ / (w);
    uint y = at_;
    float py = ((float(y) + 0.5f) / float(h) - 0.5f) * 6.0f;
    float px = ((float(x) + 0.5f) / float(w) - 0.5f) * 10.0f;
    float near = stampcloud_massAt(g, px, py, pz, 1.0f);
    bool seen = stampcloud_wanted(g, x, y, z, low);
    if (near > 0.0f || seen) {
        float tau = 0.0f;
        for (uint j = 0u; j < 18u; j++) {
            if (tau < 32.0f) {
                float a = real_of(steps[j * 3u]);
                tau = tau + thick * real_of(steps[j * 3u + 1u]) * stampcloud_massAt(g, px + lx * a, py + ly * a, pz + lz * a, real_of(steps[j * 3u + 2u]));
            }
        }
        uint p = to + (y * w + x) * 4u;
        g[p] = word_of(tau);
        g[p + 3u] = word_of(near * num_exp(-0.28f * tau));
        if (seen) {
            float up = 0.0f;
            float under = 0.0f;
            float r = 0.11f;
            for (uint j = 0u; j < 5u; j++) {
                up = up + r * stampcloud_massAt(g, px, py + r, pz, float(j));
                under = under + r * stampcloud_massAt(g, px, py - r, pz, float(j));
                r = r * 2.0f;
            }
            g[p + 1u] = word_of(num_exp(-0.5f * thick * up));
            g[p + 2u] = word_of(num_exp(-0.5f * thick * under));
        }
    }
}

static float stampcloud_phase(float c, float g) {
    float f = num_max(0.002f, 1.0f + g * g - 2.0f * g * c);
    return (1.0f - g * g) / sqrt(f) / f;
}

static uint stamp_pin(float x, uint limit) {
    if (!(x > 0.0f)) {
        return 0u;
    }
    if (x >= float(limit)) {
        return limit;
    }
    return uint(x);
}

template <typename C_, typename GIVEN_, typename G_>
static void stampcloud_k_clouds(C_ c, GIVEN_ given, G_ g, uint y, uint to, uint index_) {
    uint x0 = given[0u];
    uint step = given[2u];
    stamp_Rect r = stamp_Rect{real_of(given[3u]), real_of(given[4u]), real_of(given[5u]), real_of(given[6u])};
    float k = real_of(given[7u]);
    float al = real_of(given[8u]);
    uint mode = given[9u];
    uint w = given[10u];
    uint h = given[11u];
    uint d = given[12u];
    float fx = real_of(given[13u]);
    float fy = real_of(given[14u]);
    float fz = real_of(given[15u]);
    float rx = real_of(given[16u]);
    float ry = real_of(given[17u]);
    float rz = real_of(given[18u]);
    float ux = real_of(given[19u]);
    float uy = real_of(given[20u]);
    float uz = real_of(given[21u]);
    float zoom = real_of(given[22u]);
    float lx = real_of(given[23u]);
    float ly = real_of(given[24u]);
    float lz = real_of(given[25u]);
    color_Rgb key = color_Rgb{real_of(given[26u]), real_of(given[27u]), real_of(given[28u])};
    float thick = real_of(given[29u]);
    float erosion = real_of(given[30u]);
    float bounce = real_of(given[31u]);
    float low = real_of(given[32u]);
    float t = real_of(given[33u]);
    float sx = real_of(given[34u]);
    float sy = real_of(given[35u]);
    float sz = real_of(given[36u]);
    uint bw = given[37u];
    uint bh = given[38u];
    uint bd = given[39u];
    float lod = real_of(given[40u]);
    uint fine = given[41u];
    float eyeX = real_of(given[42u]);
    float eyeY = real_of(given[43u]);
    float eyeZ = real_of(given[44u]);
    float ey = ((float(y) + 0.5f) / k - r.y - 0.5f * r.h) * (0.0f - zoom);
    uint at_ = index_;
    uint x = (x0) + (at_);
    float ex = ((float(x) + 0.5f) / k - r.x - 0.5f * r.w) * zoom;
    float dx = fx + ex * rx + ey * ux;
    float dy = fy + ex * ry + ey * uy;
    float dz = fz + ex * rz + ey * uz;
    float far = sqrt(dx * dx + dy * dy + dz * dz);
    dx = dx / far;
    dy = dy / far;
    dz = dz / far;
    float mu = num_clamp(dx * lx + dy * ly + dz * lz, -1.0f, 1.0f);
    float near = 0.0f;
    float last = 1000000000.0f;
    for (uint axis = 0u; axis < 3u; axis++) {
        float along = dx;
        float from = eyeX;
        float half_ = 5.0f;
        if (axis == 1u) {
            along = dy;
            from = eyeY;
            half_ = 3.0f;
        }
        if (axis == 2u) {
            along = dz;
            from = eyeZ;
            half_ = 4.0f;
        }
        float turn = 1.0f / num_max(num_abs(along), 1e-07f);
        if (along < 0.0f) {
            turn = 0.0f - turn;
        }
        float a = (0.0f - half_ - from) * turn;
        float b = (half_ - from) * turn;
        near = num_max(near, num_min(a, b));
        last = num_min(last, num_max(a, b));
    }
    float stride = num_max(0.036f, (last - near) / 288.0f);
    float offset = stampcloud_jitter(x, y);
    float beam = 0.21f * stampcloud_phase(mu, 0.72f) + 0.032f * stampcloud_phase(mu, 0.925f) + 0.072f * stampcloud_phase(mu, -0.24f);
    float left = 1.0f;
    float lr = 0.0f;
    float lg = 0.0f;
    float lb = 0.0f;
    uint j = 0u;
    while ((j < 288u && left > 0.002f) && near + float(j) * stride < last) {
        float s = near + float(j) * stride;
        float ds = num_min(stride, last - s);
        s = s + offset * ds;
        float px = eyeX + dx * s;
        float py = eyeY + dy * s;
        float pz = eyeZ + dz * s;
        float u = px / 10.0f + 0.5f;
        float v = py / 6.0f + 0.5f;
        float q = pz / 8.0f + 0.5f;
        uint bx = stamp_pin(u * float(bw), bw - 1u);
        uint by = stamp_pin(v * float(bh), bh - 1u);
        uint bz = stamp_pin(q * float(bd), bd - 1u);
        j = j + 1u;
        if (real_of(g[g[stampcloud_peaks] + (bz * bh + by) * bw + bx]) < low) {
            uint a = bx;
            if (dx > 0.0f) {
                a = bx + 1u;
            }
            float out = 1000000000.0f;
            if (num_abs(dx) > 1e-06f) {
                out = ((float(a) / float(bw) - 0.5f) * 10.0f - eyeX) / dx;
            }
            a = by;
            if (dy > 0.0f) {
                a = by + 1u;
            }
            if (num_abs(dy) > 1e-06f) {
                out = num_min(out, ((float(a) / float(bh) - 0.5f) * 6.0f - eyeY) / dy);
            }
            a = bz;
            if (dz > 0.0f) {
                a = bz + 1u;
            }
            if (num_abs(dz) > 1e-06f) {
                out = num_min(out, ((float(a) / float(bd) - 0.5f) * 8.0f - eyeZ) / dz);
            }
            out = num_clamp((out - near) / stride - offset, 0.0f, 288.0f);
            if (uint(out) > j) {
                j = uint(out);
            }
        } else {
            float e = stampcloud_tap(g, g[stampcloud_envelope], w, h, d, 1u, u, v, q);
            if (e >= low) {
                if (e < 0.23f + 1.5f * erosion && erosion > 0.0f) {
                    float qx = (px + sx - t * (1.0f + 0.18f * py)) * 16.0f;
                    float qy = (py + sy) * 16.0f;
                    float qz = (pz + sz) * 16.0f;
                    e = e + erosion * (stampcloud_grain(qx, qy, qz) + 0.5f * stampcloud_grain(2.1f * (0.8f * qy + 0.6f * qz) + 7.21f, 2.1f * (0.6f * qy - 0.8f * qz) + 7.21f, 2.1f * qx + 7.21f));
                }
                float rho = stampcloud_mist(e);
                if (rho > 0.0f) {
                    float tau = stampcloud_tap(g, g[stampcloud_lit], w, h, d, 4u, u, v, q);
                    float direct = num_exp(0.0f - tau);
                    float nr = key.r * beam * direct;
                    float ng = key.g * beam * direct;
                    float nb = key.b * beam * direct;
                    if (mode == 0u) {
                        float wideLight = 0.0f;
                        if (fine == 0u) {
                            wideLight = stampcloud_tap(g, g[stampcloud_lit] + 3u, w, h, d, 4u, u, v, q);
                        } else {
                            wideLight = stampcloud_tap(g, g[stampcloud_glow + fine - 1u], w >> fine, h >> fine, d >> fine, 1u, u, v, q);
                        }
                        if (lod > float(fine)) {
                            wideLight = wideLight + (stampcloud_tap(g, g[stampcloud_glow + fine], w >> (fine + 1u), h >> (fine + 1u), d >> (fine + 1u), 1u, u, v, q) - wideLight) * (lod - float(fine));
                        }
                        float above = stampcloud_tap(g, g[stampcloud_lit] + 1u, w, h, d, 4u, u, v, q);
                        float below = stampcloud_tap(g, g[stampcloud_lit] + 2u, w, h, d, 4u, u, v, q);
                        float many = 0.43f * num_exp(-0.3f * tau) + 0.17f * num_exp(-0.075f * tau) + 0.52f * wideLight;
                        nr = nr + bounce * (key.r * many + 0.074f * above + 0.08f * below);
                        ng = ng + bounce * (key.g * many + 0.13f * above + 0.059f * below);
                        nb = nb + bounce * (key.b * many + 0.245f * above + 0.056f * below);
                    }
                    if (mode == 1u) {
                        nr = 1.0f;
                        ng = 1.0f;
                        nb = 1.0f;
                    }
                    if (mode == 2u) {
                        nr = direct;
                        ng = direct;
                        nb = direct;
                    }
                    float taken = left * (1.0f - num_exp(0.0f - thick * rho * ds));
                    lr = lr + taken * nr;
                    lg = lg + taken * ng;
                    lb = lb + taken * nb;
                    left = left - taken;
                }
            }
        }
    }
    if ((mode == 0u) || (mode == 3u)) {
        float warm = num_max(mu, 0.0f);
        float rise = 1.0f - num_exp(-5.6f * num_max(0.0f, dy));
        float a = 1.0f - mu;
        float disc = 0.009f / (a + 0.004f) + 68.0f * num_exp(-33500.0f * a);
        a = 0.18f + 0.24f * warm;
        lr = lr + (a + (0.013f - a) * rise + key.r * disc) * left;
        a = 0.215f + 0.09f * warm;
        lg = lg + (a + (0.055f - a) * rise + key.g * disc) * left;
        a = 0.28f - 0.065f * warm;
        lb = lb + (a + (0.184f - a) * rise + key.b * disc) * left;
    }
    uint at = to + (x - x0) * step;
    c[at] = word_of(num_mix(real_of(c[at]), lr, al));
    c[at + 1u] = word_of(num_mix(real_of(c[at + 1u]), lg, al));
    c[at + 2u] = word_of(num_mix(real_of(c[at + 2u]), lb, al));
    if (step == 4u) {
        c[at + 3u] = word_of(num_mix(real_of(c[at + 3u]), 1.0f, al));
    }
}

static float stampgfx_smooth(float a, float b, float x) {
    float t = num_clamp01((x - a) / (b - a));
    return t * t * (3.0f - 2.0f * t);
}

static float stampgfx_frame(float px, float py, float w, float h, float start) {
    return 1.0f - stampgfx_smooth(start, 1.0f, num_max(num_abs(px) / w, num_abs(py) / h) * 2.0f);
}

template <typename C_>
static void stampgfx_lay(C_ c, uint at, uint step, float r, float g, float b, float cover) {
    if (((cover <= 0.0f && r < 0.0001f) && g < 0.0001f) && b < 0.0001f) {
        return;
    }
    c[at] = word_of(real_of(c[at]) * (1.0f - cover) + r);
    c[at + 1u] = word_of(real_of(c[at + 1u]) * (1.0f - cover) + g);
    c[at + 2u] = word_of(real_of(c[at + 2u]) * (1.0f - cover) + b);
    if (step == 4u) {
        float a = real_of(c[at + 3u]);
        c[at + 3u] = word_of(a + (1.0f - a) * cover);
    }
}

template <typename C_, typename GIVEN_>
static void stampgfx_k_orb(C_ c, GIVEN_ given, uint y, uint to, uint index_) {
    uint x0 = given[0u];
    uint step = given[2u];
    stamp_Rect r = stamp_Rect{real_of(given[3u]), real_of(given[4u]), real_of(given[5u]), real_of(given[6u])};
    float k = real_of(given[7u]);
    float w = real_of(given[8u]);
    float h = real_of(given[9u]);
    float tr = real_of(given[10u]);
    float tg = real_of(given[11u]);
    float tb = real_of(given[12u]);
    float gain = real_of(given[13u]);
    float radius = real_of(given[14u]);
    float ax = real_of(given[15u]);
    float ay = real_of(given[16u]);
    float ca = real_of(given[17u]);
    float sa = real_of(given[18u]);
    float cs = real_of(given[19u]);
    float ss = real_of(given[20u]);
    float metal_ = real_of(given[21u]);
    float rim = real_of(given[22u]);
    float solid = real_of(given[23u]);
    float py = float(y) + 0.5f - r.y * k - 0.5f * h;
    uint at_ = index_;
    uint x = (x0) + (at_);
    float px = float(x) + 0.5f - r.x * k - 0.5f * w;
    if (num_abs(px) <= 0.5f * w && num_abs(py) <= 0.5f * h) {
        float qx = (px * ca + py * sa) / ax;
        float qy = (py * ca - px * sa) / ay;
        float rho = sqrt(qx * qx + qy * qy);
        float sd = (rho - 1.0f) * num_max(rho, 0.001f) / num_max(sqrt(qx * qx / (ax * ax) + qy * qy / (ay * ay)), 1e-06f);
        float body = num_clamp01(0.5f - sd);
        float fx = (px / radius - 0.1f) / 0.79f;
        float fy = (py / radius - 0.96f) / 0.15f;
        float edge = stampgfx_frame(px, py, w, h, 0.91f);
        float shadow = 0.62f * num_exp(0.0f - fx * fx - fy * fy) * edge;
        float haze = 0.1f * num_exp(num_max(sd, 0.0f) * -8.0f / radius) * (1.0f - body) * edge;
        float lr = tr * haze;
        float lg = tg * haze;
        float lb = tb * haze;
        if (body > 0.0f) {
            float nx = qx * ca - qy * sa;
            float ny = qy * ca + qx * sa;
            float nz = sqrt(num_clamp01(1.0f - qx * qx - qy * qy));
            float lambert = num_clamp01(nz * 0.5f - nx * 0.48f - ny * 0.72f);
            float fresnel = num_pow(1.0f - nz, 2.4f) * rim;
            float ux = (nx - 0.24f) * 1.65f;
            float uy = (ny - 0.57f) * 3.1f;
            float pool = num_exp(0.0f - ux * ux - uy * uy) * (1.0f - metal_);
            float base = 0.042f + 0.64f * lambert + 0.28f * nz * nz + 1.45f * pool;
            ux = ((nx + 0.36f) * cs + (ny + 0.54f) * ss) * 3.4f;
            uy = ((ny + 0.54f) * cs - (nx + 0.36f) * ss) * 7.9f;
            float spec = num_exp(0.0f - ux * ux - uy * uy);
            ux = (ny + 0.18f + 0.24f * nx) * 13.0f;
            uy = (rho - 0.86f) * 19.0f;
            float shine = 1.8f * spec + 0.42f * metal_ * num_exp(0.0f - ux * ux) + 0.34f * num_exp(0.0f - uy * uy) * num_clamp01(ny + 0.24f * nx);
            float halo = fresnel * (0.56f + lambert);
            float m = metal_ * 0.77f;
            base = base + halo + spec * 0.72f;
            lr = lr + body * (tr * base + (1.0f + (tr - 1.0f) * m) * shine + 0.48f * halo);
            lg = lg + body * (tg * base + (1.0f + (tg - 1.0f) * m) * shine + 0.48f * halo);
            lb = lb + body * (tb * base + (1.0f + (tb - 1.0f) * m) * shine + 0.48f * halo);
        }
        stampgfx_lay(c, to + (x - x0) * step, step, lr * gain, lg * gain, lb * gain, (body + (1.0f - body) * shadow) * solid);
    }
}

static float stampgfx_band(float d, float width) {
    return num_clamp01(d + 0.5f + 0.5f * width) - num_clamp01(d + 0.5f - 0.5f * width);
}

template <typename C_, typename GIVEN_>
static void stampgfx_k_comet(C_ c, GIVEN_ given, uint y, uint to, uint index_) {
    uint x0 = given[0u];
    uint step = given[2u];
    stamp_Rect r = stamp_Rect{real_of(given[3u]), real_of(given[4u]), real_of(given[5u]), real_of(given[6u])};
    bool left = given[7u] != 0u;
    float dx = real_of(given[8u]);
    float dy = real_of(given[9u]);
    float k = real_of(given[10u]);
    float sx = real_of(given[11u]);
    float sy = real_of(given[12u]);
    float tr = real_of(given[13u]);
    float tg = real_of(given[14u]);
    float tb = real_of(given[15u]);
    float gain = real_of(given[16u]);
    float radius = real_of(given[17u]);
    float taper = real_of(given[18u]);
    float dither = real_of(given[19u]);
    float glow = real_of(given[20u]);
    float ry = float(y) + 0.5f - (r.y + r.h * 0.5f) * k;
    uint at_ = index_;
    uint x = (x0) + (at_);
    float rx = float(x) + 0.5f - (r.x + r.w * 0.5f) * k;
    float px = rx * dx + ry * dy;
    float py = ry * dx - rx * dy;
    if (((num_abs(px) <= 0.5f * sx && num_abs(py) <= 0.5f * sy) && num_abs(rx) <= 0.5f * r.w * k) && num_abs(ry) <= 0.5f * r.h * k) {
        float back = 0.4f * sx - px;
        if (left) {
            back = 0.4f * sx + px;
        }
        float age = num_clamp01(back / (0.9f * sx));
        float fall = num_exp(-3.5f * age) * (1.0f - stampgfx_smooth(0.78f, 1.0f, age)) * stampgfx_frame(px, py, sx, sy, 0.8f) * gain;
        if (fall > 0.0f) {
            float width = radius * num_pow(num_max(1.0f - age, 1e-05f), taper);
            float d = num_abs(py);
            if (back < 0.0f) {
                d = sqrt(back * back + py * py);
            }
            float hot = num_exp((back * back + py * py) / (0.0f - radius * radius)) * 0.84f;
            float fuzz = 0.0f;
            if (dither > 0.0f) {
                fuzz = dither * (stamp_ign(float(x), float(y)) - 0.5f);
            }
            float ribbon = stampgfx_band(d + fuzz * num_min(width, 1.0f), 2.0f * width);
            float sheath = num_exp((0.0f - d) / num_max(0.32f, 1.05f * width)) * (1.0f + fuzz * 0.35f);
            float q = d / num_max(0.35f, width * 0.36f);
            float core = num_exp(0.0f - q * q) * 0.68f;
            float body = ribbon * 0.66f + sheath * glow + core * 0.68f;
            float white = core * 0.32f + hot;
            stampgfx_lay(c, to + (x - x0) * step, step, fall * (tr * body + white), fall * (tg * body + white), fall * (tb * body + white), 0.0f);
        }
    }
}

static float stamp_part(uint h) {
    return float(h >> 8u) / 16777216.0f;
}

template <typename C_, typename GIVEN_>
static void stampgfx_k_shock(C_ c, GIVEN_ given, uint y, uint to, uint index_) {
    uint x0 = given[0u];
    uint step = given[2u];
    stamp_Rect r = stamp_Rect{real_of(given[3u]), real_of(given[4u]), real_of(given[5u]), real_of(given[6u])};
    float k = real_of(given[7u]);
    float w = real_of(given[8u]);
    float h = real_of(given[9u]);
    float t = real_of(given[10u]);
    float scale = real_of(given[11u]);
    float extent = real_of(given[12u]);
    float radius = real_of(given[13u]);
    float wide = real_of(given[14u]);
    float shift = real_of(given[15u]);
    float tr = real_of(given[16u]);
    float tg = real_of(given[17u]);
    float tb = real_of(given[18u]);
    float flash = real_of(given[19u]);
    float density = real_of(given[20u]);
    uint seed = given[21u];
    float py = float(y) + 0.5f - r.y * k - 0.5f * h;
    uint at_ = index_;
    uint x = (x0) + (at_);
    float px = float(x) + 0.5f - r.x * k - 0.5f * w;
    float far = sqrt(px * px + py * py);
    if ((far < extent && num_abs(px) <= 0.5f * w) && num_abs(py) <= 0.5f * h) {
        float d = far - radius;
        float glow = 0.21f * num_exp((0.0f - num_abs(d)) / num_max(wide * 3.2f, 1.0f)) + 0.27f * num_exp(-7.0f * t - 3.0f * far / extent);
        float gr = stampgfx_band(d - shift, wide) * 1.32f;
        float gg = stampgfx_band(d, wide) * 1.32f;
        float gb = stampgfx_band(d + shift, wide) * 1.32f;
        float lr = gr * (tr + 0.24f) + tr * glow;
        float lg = gg * (tg + 0.24f) + tg * glow;
        float lb = gb * (tb + 0.24f) + tb * glow;
        if (density > 0.0f && far > 1.0f) {
            float lane = (num_atan2(py, px) * 0.159154943f + 0.5f) * 192.0f;
            uint id = (uint(lane) % 192u + seed) & 0xFFFFFFFFu;
            float chance = stamp_part(stamp_stir(id));
            float v = stamp_part(stamp_stir(id ^ 0x949A6535u));
            float place = 0.18f + 0.64f * stamp_part(stamp_stir(id ^ 0x3165B21Du));
            float across = (lane - num_floor(lane) - place) * 0.032724924f * far;
            float head = radius + (v - 0.31f) * extent * (0.08f + 0.48f * t);
            float age = 1.0f - num_clamp01((head - far) / num_max(1.0f, extent * (0.015f + 0.092f * v)));
            float spark = stampgfx_band(across, (0.38f + v) * scale) * num_clamp01(head - far + 0.5f) * age * age * num_clamp01((density - chance) * 24.0f);
            lr = lr + (tr + 0.51f) * spark;
            lg = lg + (tg + 0.51f) * spark;
            lb = lb + (tb + 0.51f) * spark;
        }
        float gain = flash * (1.0f - stampgfx_smooth(0.9f, 1.0f, far / extent));
        stampgfx_lay(c, to + (x - x0) * step, step, lr * gain, lg * gain, lb * gain, 0.0f);
    }
}

template <typename C_, typename GIVEN_>
static void stampgfx_k_flare(C_ c, GIVEN_ given, uint y, uint to, uint index_) {
    uint x0 = given[0u];
    uint step = given[2u];
    stamp_Rect r = stamp_Rect{real_of(given[3u]), real_of(given[4u]), real_of(given[5u]), real_of(given[6u])};
    float k = real_of(given[7u]);
    float w = real_of(given[8u]);
    float h = real_of(given[9u]);
    float tr = real_of(given[10u]);
    float tg = real_of(given[11u]);
    float tb = real_of(given[12u]);
    float gain = real_of(given[13u]);
    float radius = real_of(given[14u]);
    float half_ = real_of(given[15u]);
    float count = real_of(given[16u]);
    uint last = given[17u];
    float ca = real_of(given[18u]);
    float sa = real_of(given[19u]);
    float cs = real_of(given[20u]);
    float ss = real_of(given[21u]);
    float py = float(y) + 0.5f - r.y * k - 0.5f * h;
    uint at_ = index_;
    uint x = (x0) + (at_);
    float px = float(x) + 0.5f - r.x * k - 0.5f * w;
    if (num_abs(px) <= 0.5f * w && num_abs(py) <= 0.5f * h) {
        float qx = num_abs(px * ca + py * sa);
        float qy = num_abs(py * ca - px * sa);
        float u = qx / half_;
        float line = 0.0f;
        if (u < 1.0f) {
            line = stampgfx_band(qy, 0.31f * radius) + 0.45f * num_exp(-1.38f * qy / radius);
            for (uint i = 0u, i_end = last; i < i_end; i++) {
                float n = float(i);
                line = line + num_clamp01(count - n) * stampgfx_band(qy - (0.73f + 0.63f * n) * radius, 0.14f * radius) * (0.31f / (1.0f + n)) * num_exp(0.0f - u * n);
            }
            line = line * num_exp(-3.7f * u) * (1.0f - stampgfx_smooth(0.72f, 1.0f, u));
        }
        float far = sqrt(px * px + py * py) / radius;
        line = line + 0.38f * num_exp(-0.51f * far);
        float star = num_min(num_abs(px * cs + py * ss), num_abs(py * cs - px * ss));
        float glint = 1.8f * num_exp(0.0f - far * far) + stampgfx_band(star, 0.27f * radius) * num_exp(-0.33f * far);
        float edge = gain * stampgfx_frame(px, py, w, h, 0.81f);
        line = line + 0.15f * glint;
        stampgfx_lay(c, to + (x - x0) * step, step, edge * (tr * line + 0.85f * glint), edge * (tg * line + 0.85f * glint), edge * (tb * line + 0.85f * glint), 0.0f);
    }
}

// kernel cloudShape: g=buffer first=whole per=whole size=whole base=whole
kernel void cloudShape(device uint *buffer0 [[buffer(0)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    stampcloud_k_cloudShape(buffer0, (words_[0] + index_ / words_[1]), words_[3] + (words_[0] + index_ / words_[1]) * words_[2], index_ % words_[1]);
}

// kernel cloudMist: g=buffer
kernel void cloudMist(device uint *buffer0 [[buffer(0)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    stampcloud_k_cloudMist(buffer0, index_);
}

// kernel cloudHalve: g=buffer from=whole n=whole first=whole to=whole w=whole h=whole
kernel void cloudHalve(device uint *buffer0 [[buffer(0)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    stampcloud_k_cloudHalve(buffer0, words_[0], words_[1], words_[2], words_[3], words_[4], words_[5], index_);
}

// kernel cloudPeaks: g=buffer
kernel void cloudPeaks(device uint *buffer0 [[buffer(0)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    stampcloud_k_cloudPeaks(buffer0, index_);
}

// kernel cloudLight: g=buffer steps=buffer first=whole per=whole size=whole base=whole
kernel void cloudLight(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    stampcloud_k_cloudLight(buffer0, buffer1, (words_[0] + index_ / words_[1]), words_[3] + (words_[0] + index_ / words_[1]) * words_[2], index_ % words_[1]);
}

// kernel clouds: c=buffer given=buffer g=buffer first=whole per=whole size=whole base=whole
kernel void clouds(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    stampcloud_k_clouds(buffer0, buffer1, buffer2, (words_[0] + index_ / words_[1]), words_[3] + (words_[0] + index_ / words_[1]) * words_[2], index_ % words_[1]);
}

// kernel orb: c=buffer given=buffer first=whole per=whole size=whole base=whole
kernel void orb(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    stampgfx_k_orb(buffer0, buffer1, (words_[0] + index_ / words_[1]), words_[3] + (words_[0] + index_ / words_[1]) * words_[2], index_ % words_[1]);
}

// kernel comet: c=buffer given=buffer first=whole per=whole size=whole base=whole
kernel void comet(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    stampgfx_k_comet(buffer0, buffer1, (words_[0] + index_ / words_[1]), words_[3] + (words_[0] + index_ / words_[1]) * words_[2], index_ % words_[1]);
}

// kernel shock: c=buffer given=buffer first=whole per=whole size=whole base=whole
kernel void shock(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    stampgfx_k_shock(buffer0, buffer1, (words_[0] + index_ / words_[1]), words_[3] + (words_[0] + index_ / words_[1]) * words_[2], index_ % words_[1]);
}

// kernel flare: c=buffer given=buffer first=whole per=whole size=whole base=whole
kernel void flare(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    stampgfx_k_flare(buffer0, buffer1, (words_[0] + index_ / words_[1]), words_[3] + (words_[0] + index_ / words_[1]) * words_[2], index_ % words_[1]);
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
