// Made by solve.py from solve_core.metal, solve_stamp_core.metal and the
// packages below. Do not edit: change those and run it again.
// from 411e75816a7cb4a65330601900dc65ad2fad14ad: color fluid num solve stamp stampcloud stampgfx stampglitch stampink stampstorm stampwave vec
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

constant float stamp_cell = 2.0f;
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

// Stamps, clouds and waves. For packages/gpustamp.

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

// Single precision already gives the rounding of stamp.narrow. The product
// involving q stays unrounded until the sum, as it does in stamp.hash.
static float stamp_hash(float x, float y) {
    float p = fract(x * 123.34f), q = fract(y * 456.21f);
    float v = fma(q, q + 45.32f, p * (p + 45.32f));
    return fract((p + v) * (q + v));
}

// Each thread visits a cell only once. The CPU memo is never read here.
template <typename M>
static float stamp_noise(float x, float y, M memo, uint octave) {
    float i = floor(x), j = floor(y);
    float u = x - i, v = y - j;
    u = u * u * (3.f - 2.f * u);
    v = v * v * (3.f - 2.f * v);
    float a = stamp_hash(i, j), b = stamp_hash(i, j + 1.f);
    a += (stamp_hash(i + 1.f, j) - a) * u;
    b += (stamp_hash(i + 1.f, j + 1.f) - b) * u;
    return a + (b - a) * v;
}

// The CPU adds 1025 whole tiles before taking an unsigned column and row.
// A float at that scale loses the fine motion of ink. Wrap the signed texel
// indices instead, keeping the fraction of the original coordinates.
static float stampink_tap(device uint *cloth, float u, float v, uint channel) {
    float x = u * 128.f - 0.5f, y = v * 128.f - 0.5f;
    uint i = uint(int(floor(x))), j = uint(int(floor(y)));
    uint left = (i & 127u) * 4, right = ((i + 1u) & 127u) * 4;
    uint top = (j & 127u) * 512 + channel, low = ((j + 1u) & 127u) * 512 + channel;
    float a = real_of(cloth[top + left]), b = real_of(cloth[low + left]);
    a += (real_of(cloth[top + right]) - a) * fract(x);
    b += (real_of(cloth[low + right]) - b) * fract(x);
    return a + (b - a) * fract(y);
}

static float stampink_fbm(device uint *cloth, float u, float v) {
    return 0.5f * stampink_tap(cloth, u, v, 0)
         + 0.3f * stampink_tap(cloth, u * 2.07f + 0.31f, v * 2.07f + 0.67f, 1)
         + 0.2f * stampink_tap(cloth, u * 4.13f + 0.83f, v * 4.13f + 0.19f, 2);
}

static bool color_finite(float x) { return fluid_finite(x); }

// Near a spark boundary the float angle can round to the next lane. Test the
// side of the exact ray with the three fixed-point coefficients of gpustamp.shock.
static ulong stamp_pair(device uint *args, uint at) {
    return ulong(args[at]) | (ulong(args[at + 1]) << 32);
}

static float stamp_lane(float px, float py, uint x, uint y, device uint *args) {
    float lane = (num_atan2(py, px) * 0.159154943f + 0.5f) * 192.f;
    float edge = floor(lane + 0.5f);
    if (abs(lane - edge) > 0.002f) return lane;
    uint i = uint(edge) % 192u;
    uint at = 22u + 6u * i;
    ulong side = stamp_pair(args, at) * x + stamp_pair(args, at + 2) * y + stamp_pair(args, at + 4);
    bool below = (side >> 63) != 0;
    // At the cut of atan2, zero itself belongs to the positive half.
    if (!i) {
        if (below) return edge == 0.f ? max(0.f, lane) : 0.f;
        edge = 192.f;
        if (lane < 1.f) lane = edge;
        below = true;
    }
    return below ? min(lane, real_of(word_of(edge) - 1u)) : max(lane, edge);
}

// gradegrain.encodeRow for the three channels sampled through frosted glass.
// 256 table entries per octave, starting at 2^-9. A float has 23 fraction bits.
static float stamp_code(float x, device uint *curve) {
    float value = 0.f;
    if (x > 0.0031308f) {
        uint n = word_of(min(x, 1.f)), k = (n >> 15) - (118u << 8);
        float a = real_of(curve[k]);
        value = a + (real_of(curve[k + 1]) - a) * (float(n & 32767u) * 0x1p-15f);
    } else if (x > 0.f) value = x * 12.92f;
    return value;
}

static uint stampstorm_shine(uint word, float level, device uint *curve) {
    float x = real_of(word);
    if (x >= 1.f) return word;
    float v = (1.f - (1.f - stamp_code(x, curve)) * (1.f - min(level, 1.f))) * 4096.f;
    uint i = uint(v);
    float a = real_of(curve[2306 + i]);
    return word_of(max(x, a + (real_of(curve[2307 + i]) - a) * (v - float(i))));
}

// @kernel coded: c=buffer dst=buffer curve=buffer w=whole base=whole step=whole line=whole
static void stamp_coded(device uint *c, device uint *dst, device uint *curve, uint w, uint base, uint step, uint line, uint index_) {
    uint at = base + (index_ / w) * line + (index_ % w) * step;
    for (uint j = 0; j < 3; j++) {
        dst[index_ * 3 + j] = word_of(stamp_code(real_of(c[at + j]), curve));
    }
}

// @kernel snapshot: c=buffer dst=buffer curve=buffer step=whole
static void stamp_snapshot(device uint *c, device uint *dst, device uint *curve, uint step, uint index_) {
    uint at = index_ * step;
    for (uint j = 0; j < 3; j++) {
        dst[at + j] = word_of(stamp_code(real_of(c[8 + at + j]), curve));
    }
    if (step == 4) dst[at + 3] = c[8 + at + 3];
}

// The snapshot is already coded, with no canvas header.
static float stampglitch_codedAt(device uint *src, device uint *curve, uint index) {
    return real_of(src[index]);
}

static float stampglitch_alphaAt(device uint *src, uint index) {
    return real_of(src[index]);
}

static void stampglitch_dispute(device uint *list, uint pixel) {
    uint i = atomic_fetch_add_explicit((device atomic_uint *)list, 1u, memory_order_relaxed);
    list[i + 1u] = pixel;
}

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

struct stampwave_Place {
    float x;
    float y;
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
            float lane = stamp_lane(px, py, x, y, given);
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

template <typename M_>
static float stamp_fbm(float x, float y, uint count, M_ m, uint first) {
    float px = x;
    float py = y;
    float sum = 0.0f;
    float a = 0.5f;
    for (uint i = 0u, i_end = count; i < i_end; i++) {
        sum = sum + a * stamp_noise(px, py, m, first + i);
        float next = (0.8f * px - 0.6f * py) * 2.03f + 11.7f;
        py = (0.6f * px + 0.8f * py) * 2.03f + 11.7f;
        px = next;
        a = a * 0.5f;
    }
    return sum;
}

template <typename M_>
static float stamp_caustic(float x, float y, float seed, float t, M_ m) {
    float px = x / 30.0f + seed * 3.1f;
    float py = y / 14.0f + seed * 1.7f;
    float a = num_sin(px * 2.1f - t * 1.1f + stamp_fbm(px - t * 0.35f, py, 4u, m, 0u) * 3.6f);
    float b = num_sin(py * 2.8f + t * 0.85f + stamp_fbm(px * 1.2f, py * 1.2f + t * 0.25f, 4u, m, 4u) * 3.0f);
    return num_pow(num_clamp01(0.5f + 0.5f * (a * b)), 1.3f);
}

static float stamp_smooth(float a, float b, float x) {
    float t = num_clamp01((x - a) / (b - a));
    return t * t * (3.0f - 2.0f * t);
}

static float stamp_threshold(uint x, uint y) {
    return stamp_ign(num_floor((float(x) + 0.5f) / stamp_cell), num_floor((float(y) + 0.5f) / stamp_cell));
}

static float color_knee() {
    return 0.00313066844250063f;
}

static float color_decode(float coded) {
    if (!color_finite(coded)) {
        return 0.0f;
    }
    float x = num_abs(coded);
    if (x <= 12.92f * color_knee()) {
        return coded / 12.92f;
    }
    float y = num_pow((x + 0.055f) / 1.055f, 2.4f);
    if (coded < 0.0f) {
        return 0.0f - y;
    }
    return y;
}

template <typename C_>
static void stamp_put(C_ c, uint at, uint step, float r, float g, float b) {
    c[at] = word_of(color_decode(num_clamp01(r)));
    c[at + 1u] = word_of(color_decode(num_clamp01(g)));
    c[at + 2u] = word_of(color_decode(num_clamp01(b)));
    if (step == 4u) {
        c[at + 3u] = word_of(1.0f);
    }
}

template <typename C_, typename GIVEN_, typename M_>
static void stamp_k_bar(C_ c, GIVEN_ given, M_ m, uint y, uint to, uint index_) {
    uint x0 = given[0u];
    uint step = given[2u];
    stamp_Rect r = stamp_Rect{real_of(given[3u]), real_of(given[4u]), real_of(given[5u]), real_of(given[6u])};
    float alpha = real_of(given[7u]);
    float k = real_of(given[8u]);
    float half_ = real_of(given[9u]);
    float edge = real_of(given[10u]);
    float end = real_of(given[11u]);
    float t = real_of(given[12u]);
    float muted = real_of(given[13u]);
    float e = real_of(given[14u]);
    bool sheet = given[15u] != 0u;
    float ground = real_of(given[16u]);
    color_Rgb base = color_Rgb{real_of(given[17u]), real_of(given[18u]), real_of(given[19u])};
    color_Rgb hot = color_Rgb{real_of(given[20u]), real_of(given[21u]), real_of(given[22u])};
    float gap = real_of(given[23u]);
    float wake = real_of(given[24u]);
    float line = real_of(given[25u]);
    float frame = real_of(given[26u]);
    float seed = real_of(given[27u]);
    float knockLeft = real_of(given[28u]);
    float knockRight = real_of(given[29u]);
    float ly = (float(y) + 0.5f) / k - (r.y + half_);
    uint at_ = index_;
    uint x = (x0) + (at_);
    float lx = (float(x) + 0.5f) / k - r.x;
    if (num_abs(ly) <= half_) {
        if (lx >= 0.0f && lx <= edge) {
            uint at = to + (x - x0) * step;
            if (lx <= end) {
                float ux = num_clamp01(lx / num_max(end, 1.0f));
                float wave = stamp_caustic(lx, ly, seed, t + e * 1.4f, m);
                float tip = stamp_smooth(0.68f, 1.0f, ux) * (0.28f + e * 0.42f);
                float lit = num_clamp01((0.44f + 0.6f * wave + tip + e * 0.36f) * alpha);
                float u = stamp_smooth(0.55f, 1.0f, ux) * e * 0.65f;
                float red = ground;
                float green = ground;
                float blue = ground;
                if (lit >= stamp_threshold(x, y)) {
                    red = base.r + (hot.r - base.r) * u;
                    green = base.g + (hot.g - base.g) * u;
                    blue = base.b + (hot.b - base.b) * u;
                }
                float grey = 0.2f * alpha;
                stamp_put(c, at, step, red + (grey - red) * muted, green + (grey - green) * muted, blue + (grey - blue) * muted);
            }
            if (lx > end) {
                if ((sheet && wake > 0.5f) && lx <= end + wake) {
                    float damp = num_pow(1.0f - (lx - end) / wake, 1.5f) * stamp_smooth(0.0f, 26.0f, wake);
                    if (damp * (0.36f + 0.62f * stamp_caustic(lx, ly, seed, t, m)) * alpha > stamp_threshold(x, y)) {
                        stamp_put(c, at, step, base.r, base.g, base.b);
                    }
                }
                if (gap >= 0.004f) {
                    float glow = 0.0f;
                    float d = lx + ly;
                    d = d - 6.0f * num_floor(d / 6.0f);
                    if (d < 1.1f && !(lx >= knockLeft && lx <= knockRight)) {
                        glow = line;
                    }
                    if (num_abs(num_abs(ly) - (half_ - 0.4f)) < 0.55f || lx >= edge - 0.8f) {
                        glow = frame;
                    }
                    for (uint i = 0u; i < 3u; i++) {
                        if (real_of(c[at + i]) < glow) {
                            c[at + i] = word_of(glow);
                        }
                    }
                    if (step == 4u) {
                        c[at + 3u] = word_of(1.0f);
                    }
                }
            }
        }
    }
}

static float stamp_dropEdge(float x, float y) {
    float r1 = 0.376f;
    float r2 = r1 * 0.1266f;
    float h = r1 * 1.487f;
    float b = (r1 - r2) / h;
    float a = sqrt(1.0f - b * b);
    float py = y + r1 * 0.3068f;
    float px = num_abs(x);
    float k = py * a - px * b;
    if (k < 0.0f) {
        return sqrt(px * px + py * py) - r1;
    }
    if (k > a * h) {
        return sqrt(px * px + (py - h) * (py - h)) - r2;
    }
    return px * a + py * b - r1;
}

static float color_encode(float linear) {
    if (!color_finite(linear)) {
        return 0.0f;
    }
    float x = num_abs(linear);
    if (x <= color_knee()) {
        return 12.92f * linear;
    }
    float y = 1.055f * num_pow(x, 1.0f / 2.4f) - 0.055f;
    if (linear < 0.0f) {
        return 0.0f - y;
    }
    return y;
}

template <typename C_, typename GIVEN_, typename M_>
static void stamp_k_drop(C_ c, GIVEN_ given, M_ m, uint y, uint to, uint index_) {
    uint x0 = given[0u];
    uint step = given[2u];
    float heat = real_of(given[3u]);
    float time = real_of(given[4u]);
    float alpha = real_of(given[5u]);
    float k = real_of(given[6u]);
    float cx = real_of(given[7u]);
    float cy = real_of(given[8u]);
    float size = real_of(given[9u]);
    float half_ = real_of(given[10u]);
    float ground = real_of(given[11u]);
    color_Rgb base = color_Rgb{real_of(given[12u]), real_of(given[13u]), real_of(given[14u])};
    bool solid = given[15u] != 0u;
    float dy = cy - (float(y) + 0.5f) / k;
    uint at_ = index_;
    uint x = (x0) + (at_);
    float dx = (float(x) + 0.5f) / k - cx;
    if (num_abs(dy) <= half_) {
        if (num_abs(dx) <= half_) {
            float u = dx / size;
            float v = dy / size;
            float d = stamp_dropEdge(u, v);
            float cover = 0.0f;
            float red = base.r;
            float green = base.g;
            float blue = base.b;
            if (solid) {
                cover = num_clamp01(0.5f - d * size * k / 1.5f) * num_clamp01(alpha);
            } else if (d <= 0.004f) {
                cover = stamp_smooth(0.004f, -0.004f, d);
                float px = u * (3.6f + d * 4.0f);
                float py = v * (3.6f + d * 4.0f);
                float a = num_sin(px * 2.6f + time * 1.1f + stamp_fbm(px + time * 0.25f, py + time * 0.25f, 5u, m, 0u) * 4.2f);
                float b = num_sin(py * 3.1f - time * 0.9f + stamp_fbm(px * 1.3f - time * 0.2f, py * 1.3f - time * 0.2f, 5u, m, 5u) * 3.8f);
                float wave = num_pow(num_clamp01(0.5f + 0.5f * (a * b)), 1.4f);
                float lit = num_clamp01(0.38f + 0.68f * wave + stamp_smooth(-0.04f, 0.0f, d) * 0.65f + heat) * alpha;
                if (lit < stamp_threshold(x, y)) {
                    red = ground;
                    green = ground;
                    blue = ground;
                }
            }
            if (cover > 0.0f) {
                uint at = to + (x - x0) * step;
                float over = 1.0f;
                if (step == 4u) {
                    over = real_of(c[at + 3u]);
                }
                if (cover < 1.0f) {
                    float was = color_encode(num_clamp01(real_of(c[at])));
                    red = was + (red - was) * cover;
                    was = color_encode(num_clamp01(real_of(c[at + 1u])));
                    green = was + (green - was) * cover;
                    was = color_encode(num_clamp01(real_of(c[at + 2u])));
                    blue = was + (blue - was) * cover;
                }
                stamp_put(c, at, step, red, green, blue);
                if (step == 4u) {
                    c[at + 3u] = word_of(over + (1.0f - over) * cover);
                }
            }
        }
    }
}

static color_Rgb stamp_body(uint style, color_Rgb tint, float v) {
    float u = num_clamp01(v);
    u = u * u * (3.0f - 2.0f * u);
    float r = 1.0f;
    float g = 1.0f;
    float b = 1.0f;
    if (style == 1u) {
        r = 0.00857f + (0.00335f - 0.00857f) * u;
        g = 0.00913f + (0.00335f - 0.00913f) * u;
        b = 0.01096f + (0.00402f - 0.01096f) * u;
    }
    if (style == 2u) {
        r = 0.007f + (0.00368f - 0.007f) * u;
        g = 0.0075f + (0.00402f - 0.0075f) * u;
        b = 0.00972f + (0.00518f - 0.00972f) * u;
    }
    return color_Rgb{r * num_max(tint.r, 0.0f), g * num_max(tint.g, 0.0f), b * num_max(tint.b, 0.0f)};
}

static float stamp_density(uint style, float v) {
    if (style != 0u) {
        return 1.0f;
    }
    float u = num_clamp01(v);
    return 0.03f + (0.01f - 0.03f) * (u * u * (3.0f - 2.0f * u));
}

static float stamp_cardEdge(float x, float y, float hw, float hh, float r) {
    float rr = r * 1.2f;
    if (hw < rr) {
        rr = hw;
    }
    if (hh < rr) {
        rr = hh;
    }
    float qx = x;
    if (qx < 0.0f) {
        qx = 0.0f - qx;
    }
    qx = qx - (hw - rr);
    float qy = y;
    if (qy < 0.0f) {
        qy = 0.0f - qy;
    }
    qy = qy - (hh - rr);
    if (qx <= 0.0f || qy <= 0.0f) {
        if (qx > qy) {
            return qx - rr;
        }
        return qy - rr;
    }
    return num_pow(num_pow(qx, 2.6f) + num_pow(qy, 2.6f), 1.0f / 2.6f) - rr;
}

static float stamp_shade(float d, float sigma) {
    return 1.0f / (1.0f + num_exp(1.702f * d / num_max(sigma, 0.01f)));
}

static uint stamp_pcg(uint v) {
    uint s = (v * 747796405u + 2891336453u) & 0xFFFFFFFFu;
    uint w = (((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u) & 0xFFFFFFFFu;
    return (w >> 22u) ^ w;
}

static float stamp_tpdf(uint x, uint y) {
    return stamp_ign(float(x), float(y)) - float(stamp_pcg((stamp_pcg(x) + y) & 0xFFFFFFFFu) >> 8u) / 16777216.0f;
}

template <typename C_, typename T_>
static void stamp_dither(C_ c, uint at, uint x, uint y, float amount, T_ t) {
    float shake = amount * stamp_tpdf(x, y) / 255.0f;
    for (uint i = 0u; i < 3u; i++) {
        float v = real_of(c[at + i]);
        if (v > 0.0f && v < 1.0f) {
            float room = v * 3294.6f;
            float top = (1.0f - v) * 112.094f;
            if (top < room) {
                room = top;
            }
            if (room > 1.0f) {
                room = 1.0f;
            }
            float s = sqrt(v) * 256.0f;
            uint k = uint(s);
            float a = real_of(t[k]);
            float slope = a + (real_of(t[k + 1u]) - a) * (s - float(k));
            c[at + i] = word_of(v + shake * room * slope);
        }
    }
}

template <typename C_, typename GIVEN_, typename TABLE_, typename M_>
static void stamp_k_card(C_ c, GIVEN_ given, TABLE_ table, M_ m, uint y, uint to, uint index_) {
    uint x0 = given[0u];
    uint step = given[2u];
    stamp_Rect r = stamp_Rect{real_of(given[3u]), real_of(given[4u]), real_of(given[5u]), real_of(given[6u])};
    color_Rgb tint = color_Rgb{real_of(given[7u]), real_of(given[8u]), real_of(given[9u])};
    bool under = given[10u] != 0u;
    float k = real_of(given[11u]);
    float hw = real_of(given[12u]);
    float hh = real_of(given[13u]);
    float lift = real_of(given[14u]);
    float side = real_of(given[15u]);
    float above = real_of(given[16u]);
    float rad = real_of(given[17u]);
    float al = real_of(given[18u]);
    float grain = real_of(given[19u]);
    float fine = real_of(given[20u]);
    float deep = real_of(given[21u]);
    float rimPower = real_of(given[22u]);
    float lxn = real_of(given[23u]);
    float lyn = real_of(given[24u]);
    uint kind = given[25u];
    float seed = real_of(given[26u]);
    float py = (float(y) + 0.5f) / k - (r.y + hh);
    bool reached = py >= 0.0f - hh - above && py <= hh + side;
    float v = py / num_max(r.h, 1.0f) + 0.5f;
    color_Rgb ink = stamp_body((kind), tint, v);
    float fa = stamp_density((kind), v);
    uint at_ = index_;
    uint x = (x0) + (at_);
    float px = (float(x) + 0.5f) / k - (r.x + hw);
    if (reached && num_abs(px) <= hw + side) {
        float d = stamp_cardEdge(px, py, hw, hh, rad);
        float cover = 0.0f;
        float shadow = 0.0f;
        float rim = 0.0f;
        if (d <= deep) {
            cover = 1.0f;
        } else if (d <= 0.75f / k) {
            float nx = (stamp_cardEdge(px + 0.25f, py, hw, hh, rad) - stamp_cardEdge(px - 0.25f, py, hw, hh, rad)) * 2.0f;
            float ny = (stamp_cardEdge(px, py + 0.25f, hw, hh, rad) - stamp_cardEdge(px, py - 0.25f, hw, hh, rad)) * 2.0f;
            float gl = num_max(sqrt(nx * nx + ny * ny), 0.0001f);
            float near = d / gl;
            cover = num_clamp01(0.5f - near * k);
            float di = num_max(0.0f - near, 0.0f);
            float facing = (nx * lxn + ny * lyn) / gl;
            float lit = num_clamp01(facing);
            float back = num_clamp01(0.0f - facing);
            float hair = 1.0f - stamp_smooth(0.15f, 1.15f, di);
            float bevel = 1.0f - stamp_smooth(0.0f, 9.0f, di);
            rim = rimPower * (hair * (0.03f + 0.25f * num_pow(lit, 1.6f) + 0.012f * back) + bevel * bevel * 0.016f * lit);
        }
        if (lift > 0.001f && cover < 1.0f) {
            float amb = 0.3f * stamp_shade(stamp_cardEdge(px, py - 1.5f * lift, hw, hh, rad), 3.0f * lift + 0.5f);
            float key = 0.42f * stamp_shade(stamp_cardEdge(px, py - 11.0f * lift, num_max(hw - 3.0f, 0.0f), num_max(hh - 3.0f, 0.0f), num_max(rad - 3.0f, 0.0f)), 13.0f * lift + 0.5f);
            shadow = num_clamp01(amb + key * (1.0f - amb));
        }
        if (cover > 0.0f || shadow >= 0.003f) {
            float brush = 1.0f;
            if (kind == 2u) {
                float streak = stamp_noise(px * 0.021f + seed * 7.3f, py * 2.3f + seed * 3.1f, m, 0u);
                float thin = 0.0f;
                if (fine > 0.0f) {
                    thin = (stamp_noise(px * 0.09f + seed, py * 5.1f, m, 1u) - 0.5f) * fine;
                }
                brush = 1.0f + 0.28f * (0.65f * (streak - 0.5f) + 0.35f * thin);
            }
            uint at = to + (x - x0) * step;
            float has = 1.0f;
            if (step == 4u) {
                has = real_of(c[at + 3u]);
            }
            float w = cover * al;
            float hide = (cover * fa + shadow * (1.0f - cover)) * al;
            float mine = 1.0f;
            float keep = 1.0f - hide;
            if (under) {
                mine = 1.0f - has;
                keep = 1.0f;
            }
            c[at] = word_of(mine * (ink.r * brush * fa + rim) * w + keep * real_of(c[at]));
            c[at + 1u] = word_of(mine * (ink.g * brush * fa + rim) * w + keep * real_of(c[at + 1u]));
            c[at + 2u] = word_of(mine * (ink.b * brush * fa + rim) * w + keep * real_of(c[at + 2u]));
            if (step == 4u) {
                c[at + 3u] = word_of(mine * hide + keep * has);
            }
            if (grain > 0.0f) {
                stamp_dither(c, at, x, y, grain, table);
            }
        }
    }
}

static float stamp_bell(float d, float sigma) {
    float q = d / num_max(sigma, 0.001f);
    return num_exp(-0.5f * q * q);
}

static float stamp_expose(float under, float light) {
    if (under >= 1.0f) {
        return under;
    }
    float base = under;
    if (base < 0.0f) {
        base = 0.0f;
    }
    return 1.0f - (1.0f - base) * num_exp(0.0f - light);
}

template <typename C_, typename GIVEN_, typename COLS_, typename TABLE_>
static void stamp_k_beam(C_ c, GIVEN_ given, COLS_ cols, TABLE_ table, uint y, uint to, uint index_) {
    uint x0 = given[0u];
    uint step = given[2u];
    stamp_Rect r = stamp_Rect{real_of(given[3u]), real_of(given[4u]), real_of(given[5u]), real_of(given[6u])};
    float k = real_of(given[7u]);
    float half_ = real_of(given[8u]);
    float needle = real_of(given[9u]);
    float head = real_of(given[10u]);
    float core = real_of(given[11u]);
    float limit = real_of(given[12u]);
    float e = real_of(given[13u]);
    float tr = real_of(given[14u]);
    float tg = real_of(given[15u]);
    float tb = real_of(given[16u]);
    float top = real_of(given[17u]);
    float warm = real_of(given[18u]);
    float whiteR = real_of(given[19u]);
    float whiteG = real_of(given[20u]);
    float whiteB = real_of(given[21u]);
    float hn = real_of(given[22u]);
    float grow = real_of(given[23u]);
    float coreGain = real_of(given[24u]);
    float spike = real_of(given[25u]);
    float flare = real_of(given[26u]);
    float dy = (float(y) + 0.5f) / k - (r.y + half_);
    float ady = num_abs(dy);
    float fade = 1.0f - stamp_smooth(0.72f * half_, half_, ady);
    float v = ady / hn;
    float v2 = num_min(v * v, 1.0f);
    float spindle = spike * stamp_bell(dy, 0.272f * hn);
    float edge = 2.7f * (1.0f - stamp_smooth(0.8f, 1.15f, v));
    float wide = 3.3f * core * (1.0f - 0.6f * v2);
    float tall = stamp_smooth(0.7f, 0.95f, v) * num_exp((0.0f - num_max(ady - 0.85f * hn, 0.0f)) / (0.3f * needle));
    float hairline = 0.07f * num_exp((0.0f - ady) / (1.6f * needle));
    float spot = stamp_bell(dy, 0.11f * needle);
    float streak = 0.2f * stamp_bell(dy, 0.6f * core);
    float oval = 0.24f * stamp_bell(dy, 0.78f * needle * grow);
    float pile = 0.36f * stamp_bell(dy, 0.6f * needle * grow);
    uint at_ = index_;
    uint x = (x0) + (at_);
    uint i = (x - x0) * 11u;
    float gain = real_of(cols[i + 1u]) * fade;
    if (gain > 0.0f) {
        float lx = real_of(cols[i]);
        float dx = lx - head;
        if (dx <= limit) {
            float w = 0.0f;
            float sheath = 0.0f;
            if (head > 0.01f) {
                float d = ady;
                if (lx < 0.0f) {
                    d = sqrt(lx * lx + dy * dy);
                }
                if (lx > head) {
                    d = sqrt(dx * dx + dy * dy);
                }
                float along = real_of(cols[i + 3u]);
                float strength = real_of(cols[i + 2u]);
                float q = d / (core * (0.95f + 0.45f * along));
                if (q < 9.0f) {
                    w = coreGain * strength * num_exp(-0.5f * q * q);
                }
                q = d / (core * (1.6f + 1.6f * along));
                if (q < 24.0f) {
                    sheath = 7.5f * num_exp(0.0f - q);
                }
                float cap = real_of(cols[i + 4u]);
                q = d / core;
                if (q < 120.0f) {
                    sheath = sheath + cap * 0.82f * num_exp(-0.2f * q);
                }
                sheath = strength * (sheath + cap * 0.13f * num_exp(q / -30.0f));
            }
            float fringe = 0.0f;
            float ember = 0.0f;
            if (e > 0.001f) {
                w = w + spindle * real_of(cols[i + 5u]);
                float q = dx / num_max(wide, 0.001f);
                if ((edge > 0.0f && q < 9.0f) && q > -9.0f) {
                    fringe = edge * num_exp(-0.5f * q * q);
                }
                fringe = fringe + tall * real_of(cols[i + 6u]) + hairline * real_of(cols[i + 7u]) + spot * real_of(cols[i + 8u]) + streak * real_of(cols[i + 9u]);
                q = (dx + 0.45f * needle) / (0.23f * needle);
                ember = oval * real_of(cols[i + 10u]);
                if (q < 9.0f && q > -9.0f) {
                    ember = ember + pile * num_exp(-0.5f * q * q);
                }
                fringe = fringe * flare;
                ember = ember * flare;
            }
            float both = sheath + fringe + ember;
            float er = gain * (whiteR * w + tr * both);
            float eg = gain * (whiteG * w + tg * both + warm * top * (0.13f * fringe + 0.21f * ember));
            float eb = gain * (whiteB * w + tb * both + warm * top * (0.07f * fringe + 0.09f * ember));
            if (er >= 0.0002f || eg >= 0.0002f || eb >= 0.0002f) {
                uint at = to + (x - x0) * step;
                c[at] = word_of(stamp_expose(real_of(c[at]), er));
                c[at + 1u] = word_of(stamp_expose(real_of(c[at + 1u]), eg));
                c[at + 2u] = word_of(stamp_expose(real_of(c[at + 2u]), eb));
                stamp_dither(c, at, x, y, 1.0f, table);
            }
        }
    }
}

template <typename C_, typename GIVEN_, typename TABLE_>
static void stamp_k_hatch(C_ c, GIVEN_ given, TABLE_ table, uint y, uint to, uint index_) {
    uint x0 = given[0u];
    uint step = given[2u];
    stamp_Rect r = stamp_Rect{real_of(given[3u]), real_of(given[4u]), real_of(given[5u]), real_of(given[6u])};
    float k = real_of(given[7u]);
    float reveal = real_of(given[8u]);
    float width = real_of(given[9u]);
    float period = real_of(given[10u]);
    float fill = real_of(given[11u]);
    float lead = real_of(given[12u]);
    float ir = real_of(given[13u]);
    float ig = real_of(given[14u]);
    float ib = real_of(given[15u]);
    float top = real_of(given[16u]);
    float knockLeft = real_of(given[17u]);
    float knockRight = real_of(given[18u]);
    float ly = (float(y) + 0.5f) / k - r.y;
    float rows = num_clamp01(ly * k + 0.5f) * num_clamp01((r.h - ly) * k + 0.5f);
    float hair = num_clamp01((width - ly) * k + 0.5f) * 1.25f;
    uint at_ = index_;
    uint x = (x0) + (at_);
    float lx = (float(x) + 0.5f) / k - r.x;
    float cover = rows * num_clamp01(lx * k + 0.5f) * num_clamp01((reveal - lx) * k + 0.5f);
    if (cover > 0.0f) {
        float d = lx + ly;
        d = num_abs(d - period * num_floor(d / period) - 0.5f * period) * 0.70710678f;
        float mark = num_clamp01((0.5f * width - d) * k + 0.5f);
        if (knockRight > knockLeft) {
            mark = mark * (1.0f - stamp_smooth(knockLeft - 5.0f, knockLeft, lx) * (1.0f - stamp_smooth(knockRight, knockRight + 5.0f, lx)));
        }
        if (hair > mark) {
            mark = hair;
        }
        if (fill > mark) {
            mark = fill;
        }
        if (lead > 0.0f) {
            mark = mark * (1.0f + lead * num_exp((lx - reveal) / 28.0f));
        }
        mark = mark * cover;
        if (top * mark >= 0.0002f) {
            uint at = to + (x - x0) * step;
            c[at] = word_of(stamp_expose(real_of(c[at]), ir * mark));
            c[at + 1u] = word_of(stamp_expose(real_of(c[at + 1u]), ig * mark));
            c[at + 2u] = word_of(stamp_expose(real_of(c[at + 2u]), ib * mark));
            stamp_dither(c, at, x, y, 1.0f, table);
        }
    }
}

template <typename DST_, typename FIXES_>
static void stampglitch_k_codecFix(DST_ dst, FIXES_ fixes, uint step, uint index_) {
    uint at_ = index_;
    uint i = at_;
    uint to = fixes[i * 5u];
    for (uint j = 0u, j_end = step; j < j_end; j++) {
        dst[to + j] = fixes[i * 5u + j + 1u];
    }
}

static float stampglitch_luma(float r, float g, float b) {
    return 0.299f * r + 0.587f * g + 0.114f * b;
}

template <typename SRC_, typename CURVE_>
static float stampglitch_brightness(SRC_ src, CURVE_ curve, uint p) {
    return stampglitch_luma(stampglitch_codedAt(src, curve, p), stampglitch_codedAt(src, curve, p + 1u), stampglitch_codedAt(src, curve, p + 2u));
}

static bool stampglitch_close(float x, float y) {
    return num_abs(x - y) < 2e-06f;
}

template <typename STATS_, typename GRIDS_, typename SRC_, typename CURVE_>
static void stampglitch_codecCell(STATS_ stats, uint to, GRIDS_ grids, SRC_ src, CURVE_ curve, uint kind, uint step, uint i) {
    uint cols = grids[kind * 4u];
    uint base = grids[kind * 4u + 3u];
    stats[to + 4u] = 0u;
    uint x = base + (i % cols) * 3u;
    uint y = base + (cols + i / cols) * 3u;
    if (kind < 3u) {
        uint i0 = (grids[x] + grids[y]) * step;
        uint i1 = (grids[x + 1u] + grids[y + 1u]) * step;
        uint i2 = (grids[x + 2u] + grids[y + 1u]) * step;
        uint i3 = (grids[x + 1u] + grids[y + 2u]) * step;
        uint i4 = (grids[x + 2u] + grids[y + 2u]) * step;
        float y0 = stampglitch_brightness(src, curve, i0);
        float y1 = stampglitch_brightness(src, curve, i1);
        float y2 = stampglitch_brightness(src, curve, i2);
        float y3 = stampglitch_brightness(src, curve, i3);
        float y4 = stampglitch_brightness(src, curve, i4);
        float yMax = num_max(y0, num_max(num_max(y1, y2), num_max(y3, y4)));
        float yDc = 0.28f * y0 + 0.18f * (y1 + y2 + y3 + y4);
        if (stampglitch_close(yMax, 0.15f) || stampglitch_close(yMax, 0.135f)) {
            stats[to + 4u] = 1u;
        }
        if (yMax >= 0.15f) {
            yDc = yDc + (yMax - yDc) * 0.56f;
        }
        float edge = num_clamp01((yMax - num_min(y0, num_min(num_min(y1, y2), num_min(y3, y4))) - 0.1f) * 2.2f);
        float full = 0.0f;
        if (step == 4u) {
            full = num_max(stampglitch_alphaAt(src, i0 + 3u), num_max(num_max(stampglitch_alphaAt(src, i1 + 3u), stampglitch_alphaAt(src, i2 + 3u)), num_max(stampglitch_alphaAt(src, i3 + 3u), stampglitch_alphaAt(src, i4 + 3u))));
        }
        stats[to] = word_of(yMax);
        stats[to + 1u] = word_of(yDc);
        stats[to + 2u] = word_of(edge);
        stats[to + 3u] = word_of(full);
    } else if (kind < 6u) {
        uint i0 = (grids[x] + grids[y]) * step;
        uint i1 = (grids[x + 1u] + grids[y + 1u]) * step;
        uint i2 = (grids[x + 2u] + grids[y + 2u]) * step;
        float y0 = stampglitch_brightness(src, curve, i0);
        stats[to] = word_of(num_max(y0, num_max(stampglitch_brightness(src, curve, i1), stampglitch_brightness(src, curve, i2)) * 0.88f));
        stats[to + 1u] = word_of(stampglitch_codedAt(src, curve, i0) - y0);
        stats[to + 2u] = word_of(stampglitch_codedAt(src, curve, i0 + 2u) - y0);
    } else {
        float peakR = 0.0f;
        float peakB = 0.0f;
        for (uint n = 0u; n < 9u; n++) {
            uint i0 = (grids[x + n % 3u] + grids[y + n / 3u]) * step;
            float y0 = stampglitch_brightness(src, curve, i0);
            float red = stampglitch_codedAt(src, curve, i0) - y0;
            float blue = stampglitch_codedAt(src, curve, i0 + 2u) - y0;
            if (stampglitch_close(red, peakR) && !stampglitch_close(blue, peakB)) {
                stats[to + 4u] = 1u;
            }
            if (red > peakR) {
                peakR = red;
                peakB = blue;
            }
        }
        stats[to] = word_of(peakR);
        stats[to + 1u] = word_of(peakB);
    }
}

template <typename STATS_, typename GRIDS_, typename SRC_, typename CURVE_>
static void stampglitch_k_codecCells(STATS_ stats, GRIDS_ grids, SRC_ src, CURVE_ curve, uint kind, uint step, uint index_) {
    uint first = grids[kind * 4u + 2u];
    uint at_ = index_;
    uint i = at_;
    stampglitch_codecCell(stats, (first + i) * 5u, grids, src, curve, kind, step, i);
}

static uint stampglitch_sample(uint x, uint bias, uint w) {
    uint v = x + bias;
    if (v < w) {
        return 0u;
    }
    if (v >= w * 2u) {
        return w - 1u;
    }
    return v - w;
}

static bool stampglitch_split(float x) {
    return num_abs(x - num_floor(x) - 0.5f) < 4e-05f;
}

static float stampglitch_smooth(float a, float b, float x) {
    float t = num_clamp01((x - a) / (b - a));
    return t * t * (3.0f - 2.0f * t);
}

template <typename CURVE_>
static uint stampglitch_linear(float v, CURVE_ curve) {
    float q = num_clamp01(v) * 4096.0f;
    uint n = uint(q);
    float a = real_of(curve[n]);
    return word_of(a + (real_of(curve[n + 1u]) - a) * (q - float(n)));
}

template <typename CURVE_, typename GIVEN_>
static uint stampglitch_fade(float a, float b, float al, CURVE_ curve, GIVEN_ given) {
    float v = num_clamp01(b);
    if ((a == 0.0f) && (v == 1.0f)) {
        return given[31u];
    }
    if ((a == 1.0f) && (v == 0.0f)) {
        return given[32u];
    }
    return stampglitch_linear(a + (v - a) * al, curve);
}

template <typename C_, typename GIVEN_, typename AXES_, typename SRC_, typename CURVE_, typename COORDS_, typename STATS_, typename LIST_>
static void stampglitch_k_video(C_ c, GIVEN_ given, AXES_ axes, SRC_ src, CURVE_ curve, COORDS_ coords, STATS_ stats, LIST_ list, uint y, uint to, uint index_) {
    uint step = given[2u];
    uint w = given[3u];
    uint h = given[4u];
    float al = real_of(given[5u]);
    float die = real_of(given[7u]);
    float boost = real_of(given[8u]);
    float white = real_of(given[9u]);
    float haze = real_of(given[10u]);
    float crt = real_of(given[11u]);
    float chroma = real_of(given[13u]);
    uint row = y * 8u;
    float glowLine = real_of(axes[row + 3u]);
    float dy = real_of(axes[row + 4u]);
    uint at_ = index_;
    uint x = (given[0u]) + (at_);
    uint col = h * 8u + x * 3u;
    uint home = (y * w + x) * step;
    float lr = 0.0f;
    float lg = 0.0f;
    float lb = 0.0f;
    float keep = 1.0f;
    bool uncertain = false;
    if ((axes[row + 1u] == 0u) || (axes[col + 1u] == 0u)) {
        float dx = real_of(axes[col + 2u]);
        float far = sqrt(dx * dx + dy * dy * 1.15f) / real_of(given[6u]);
        float core = 1.55f * num_exp(far * -0.42f) * num_clamp01(crt * 3.5f) * die;
        float red = 0.66f * num_exp(far * -0.11f) * num_clamp01(crt * 2.6f) * die;
        lr = 8.0f / 255.0f + 0.86f * red + core;
        lg = 8.0f / 255.0f + 0.12f * red + 0.98f * core;
        lb = 10.0f / 255.0f + 0.23f * red + 0.95f * core;
    } else {
        uint qx = axes[col];
        uint q = (axes[row] + stampglitch_sample(qx, axes[row + 5u], w)) * step;
        uint pos = 0u;
        uint flags = 0u;
        if (given[19u] > 0u) {
            pos = ((y - given[21u]) * given[19u] + x - given[20u]) * given[33u] * 2u;
            q = coords[pos] * step;
            if (given[33u] > 1u) {
                flags = coords[pos + 2u] & 255u;
            }
        }
        lr = stampglitch_codedAt(src, curve, q);
        lg = stampglitch_codedAt(src, curve, q + 1u);
        lb = stampglitch_codedAt(src, curve, q + 2u);
        if (step == 4u) {
            keep = num_max(stampglitch_alphaAt(src, home + 3u), stampglitch_alphaAt(src, q + 3u));
        }
        float busy = stampglitch_luma(lr, lg, lb);
        bool solidR = false;
        bool solidG = false;
        bool solidB = false;
        if (given[22u] != 0u) {
            float crunched = real_of(given[22u]);
            float levels = real_of(given[24u]);
            float colours = real_of(given[25u]);
            uint block = coords[pos + 4u] * 5u;
            uint detail = coords[pos + 5u] * 5u;
            uint cellAt = coords[pos + 3u] * 5u;
            if ((stats[block + 4u] != 0u) || (stats[cellAt + 4u] != 0u)) {
                uncertain = true;
            }
            float yMax = real_of(stats[block]);
            float yDc = real_of(stats[block + 1u]);
            float edge = real_of(stats[block + 2u]);
            keep = num_max(keep, real_of(stats[block + 3u]));
            busy = num_max(busy, yMax);
            float yTile = real_of(stats[detail]);
            float ownR = real_of(stats[detail + 1u]);
            float ownB = real_of(stats[detail + 2u]);
            float peakR = real_of(stats[cellAt]);
            float peakB = real_of(stats[cellAt + 1u]);
            float level = yDc;
            if ((flags & 1u) == 0u) {
                level = yTile + (yDc - yTile) * 0.3f * crunched;
            }
            if (yMax < 0.135f) {
                level = level * 0.42f + 0.018f;
            } else {
                float check = edge * 0.13f * crunched;
                if ((flags & 2u) != 0u) {
                    check = 0.0f - check;
                }
                if (stampglitch_split(num_clamp01(level + check) * levels)) {
                    uncertain = true;
                }
                level = num_floor(num_clamp01(level + check) * levels + 0.5f) / levels;
                if ((flags & 4u) != 0u) {
                    if (stampglitch_close(level, 0.35f)) {
                        uncertain = true;
                    }
                    float seam = 0.11f;
                    if (level > 0.35f) {
                        seam = -0.15f;
                    }
                    level = num_clamp(level + seam * crunched, 0.031f, 1.0f);
                }
            }
            float cr = peakR * 0.92f;
            float cb = peakB * 0.92f;
            if (stampglitch_close(ownR, peakR) && ((ownR != peakR) || (ownB != peakB))) {
                uncertain = true;
            }
            if (ownR > peakR) {
                cr = ownR;
                cb = ownB;
            }
            busy = num_max(busy, peakR * 1.5f);
            float gate = stampglitch_smooth(0.08f, 0.24f, yMax + peakR * 0.85f);
            if (stampglitch_split(cr * colours) || stampglitch_split(cb * colours)) {
                uncertain = true;
            }
            cr = num_floor(cr * colours + 0.5f) / colours * gate;
            cb = num_floor(cb * colours + 0.5f) / colours * gate;
            level = num_max(level, num_max(cr - 0.08f, 0.0f) * 0.3f * crunched * gate);
            if ((given[29u] == 1u) && ((flags & 8u) == 0u)) {
                bool whiteLevel = ((given[30u] == 1u) && (level == 1.0f)) && ((flags & 4u) == 0u);
                solidR = level + cr * 1.22f > 1.0001f || (whiteLevel && (cr == 0.0f));
                solidG = level - 0.509f * cr - 0.194f * cb > 1.0001f || ((whiteLevel && (cr == 0.0f)) && (cb == 0.0f));
                solidB = level + cb > 1.0001f || (whiteLevel && (cb == 0.0f));
            }
            float m = real_of(given[23u]);
            lr = lr + (num_clamp01(level + cr * 1.22f) - lr) * m;
            lg = lg + (num_clamp01(level - 0.509f * cr - 0.194f * cb) - lg) * m;
            lb = lb + (num_clamp01(level + cb) - lb) * m;
        }
        if (chroma > 0.0f) {
            uint i0 = (axes[row] + stampglitch_sample(qx, axes[row + 6u], w)) * step;
            uint i1 = (axes[row] + stampglitch_sample(qx, axes[row + 7u], w)) * step;
            if (given[19u] > 0u) {
                uint sourceRow = coords[pos] / w * w;
                if (given[33u] == 4u) {
                    i0 = (sourceRow + coords[pos + 6u]) * step;
                    i1 = (sourceRow + coords[pos + 7u]) * step;
                } else {
                    uint pair = coords[pos + 1u];
                    i0 = (sourceRow + (pair & 65535u)) * step;
                    i1 = (sourceRow + (pair >> 16u)) * step;
                }
            }
            if (step == 4u) {
                keep = num_max(keep, num_max(stampglitch_alphaAt(src, i0 + 3u), stampglitch_alphaAt(src, i1 + 3u)));
            }
            lr = lr + (num_max(lr, stampglitch_codedAt(src, curve, i0) * 0.88f) - lr) * chroma;
            lg = lg + (num_max(lg, 0.22f * num_max(stampglitch_codedAt(src, curve, i0 + 1u), stampglitch_codedAt(src, curve, i1 + 1u))) - lg) * chroma * 0.5f;
            lb = lb + (num_max(lb, stampglitch_codedAt(src, curve, i1 + 2u) * 0.86f) - lb) * chroma;
        }
        if ((flags & 8u) != 0u) {
            float m = real_of(given[26u]);
            lr = lr * m;
            lg = lg * m;
            lb = lb * m;
        }
        if (((flags & 16u) != 0u) && stampglitch_close(busy, 0.1f)) {
            uncertain = true;
        }
        if (((flags & 16u) != 0u) && busy > 0.1f) {
            float m = real_of(given[27u]);
            if (!solidR && stampglitch_split(num_clamp01(lr) * m)) {
                uncertain = true;
            }
            if (!solidG && stampglitch_split(num_clamp01(lg) * m)) {
                uncertain = true;
            }
            if (!solidB && stampglitch_split(num_clamp01(lb) * m)) {
                uncertain = true;
            }
            lr = num_floor(num_clamp01(lr) * m + 0.5f) / m;
            lg = num_floor(num_clamp01(lg) * m + 0.5f) / m;
            lb = num_floor(num_clamp01(lb) * m + 0.5f) / m;
        }
        if (((flags & 32u) != 0u) && (stampglitch_close(busy, 0.15f) || stampglitch_close(busy, 0.3f))) {
            uncertain = true;
        }
        if (((flags & 32u) != 0u) && busy > 0.15f) {
            uint wrongRow = coords[pos + 2u] >> 8u;
            uint i0 = (wrongRow * w + coords[pos] % w) * step;
            float y0 = stampglitch_brightness(src, curve, i0);
            if (stampglitch_close(y0, 0.12f) || stampglitch_close(y0, 0.18f) || stampglitch_close(stampglitch_codedAt(src, curve, i0), stampglitch_codedAt(src, curve, i0 + 1u) + 0.16f)) {
                uncertain = true;
            }
            if (stampglitch_codedAt(src, curve, i0) > stampglitch_codedAt(src, curve, i0 + 1u) + 0.16f || ((flags & 64u) != 0u)) {
                lr = 0.18f;
                lg = 0.03f;
                lb = 0.06f;
                if (y0 > 0.12f || busy > 0.3f) {
                    lr = 0.863f;
                    lg = 0.122f;
                    lb = 0.227f;
                }
            } else {
                lr = 0.031f;
                lg = 0.031f;
                lb = 0.039f;
                if (y0 > 0.18f) {
                    lr = 0.96f;
                    lg = 0.952f;
                    lb = 0.935f;
                }
            }
        }
        if (axes[row + 2u] == 1u) {
            float m = num_clamp01((lr - num_max(lg, lb)) * 1.75f);
            lr = num_clamp01(0.965f - lr + (0.863f - 0.965f + lr) * m);
            lg = num_clamp01(0.958f - lg + (0.075f - 0.958f + lg) * m);
            lb = num_clamp01(0.942f - lb + (0.195f - 0.942f + lb) * m);
        }
        if (given[12u] == 1u) {
            float sr = 0.0f;
            float sg = 0.0f;
            float sb = 0.0f;
            for (uint j = 0u; j < 5u; j++) {
                uint tap = (given[14u + j] + qx) * step;
                sr = sr + stampglitch_codedAt(src, curve, tap);
                sg = sg + stampglitch_codedAt(src, curve, tap + 1u);
                sb = sb + stampglitch_codedAt(src, curve, tap + 2u);
            }
            float m = 0.45f * white * (1.0f - glowLine);
            float n = num_clamp01(white * (0.72f + 0.36f * glowLine));
            lr = (lr + sr * 0.45f * haze) * boost + 0.92f * m;
            lg = (lg + sg * 0.45f * haze) * boost + 0.16f * m;
            lb = (lb + sb * 0.45f * haze) * boost + 0.26f * m;
            lr = 8.0f / 255.0f + (num_clamp01(lr + (1.0f - lr) * n) - 8.0f / 255.0f) * die;
            lg = 8.0f / 255.0f + (num_clamp01(lg + (0.98f - lg) * n) - 8.0f / 255.0f) * die;
            lb = 10.0f / 255.0f + (num_clamp01(lb + (0.96f - lb) * n) - 10.0f / 255.0f) * die;
        }
    }
    if (uncertain && (given[28u] != 0u)) {
        stampglitch_dispute(list, y * w + x);
    }
    uint dst = to + (x - given[0u]) * step;
    c[dst] = stampglitch_fade(stampglitch_codedAt(src, curve, home), lr, al, curve, given);
    c[dst + 1u] = stampglitch_fade(stampglitch_codedAt(src, curve, home + 1u), lg, al, curve, given);
    c[dst + 2u] = stampglitch_fade(stampglitch_codedAt(src, curve, home + 2u), lb, al, curve, given);
    if (step == 4u) {
        c[dst + 3u] = word_of(keep);
    }
}

static float stampstorm_smooth(float a, float b, float x) {
    float t = num_clamp01((x - a) / (b - a));
    return t * t * (3.0f - 2.0f * t);
}

static float stampstorm_code(float x) {
    return x / 255.0f;
}

static float stampstorm_screen(float v, float l) {
    if (l <= 0.0f || v >= 1.0f) {
        return v;
    }
    return color_decode(1.0f - (1.0f - color_encode(num_max(v, 0.0f))) * (1.0f - num_min(l, 1.0f)));
}

template <typename C_>
static void stampstorm_colour(C_ c, uint at, float ls, float off, float grain, float length, float fade, uint which, float radius, float power, float flash) {
    float other = grain + 0.6180339f - num_floor(grain + 0.6180339f);
    float head = stampstorm_smooth(length - 2.4f, length - 0.5f, ls) * (1.0f - stampstorm_smooth(length - 0.1f, length + 0.6f, ls));
    float cover = num_pow(num_clamp01(ls / num_max(length, 1.0f)), 1.85f) * (0.36f + 0.64f * num_min(power, 1.0f));
    float cr = 0.285f;
    float cg = 0.028f;
    float cb = 0.074f;
    float wet = 0.0f;
    if (which == 0u) {
        if (flash * 1.15f >= other) {
            cr = stampstorm_code(220.0f);
            cg = stampstorm_code(31.0f);
            cb = stampstorm_code(58.0f);
        }
        cover = cover * 0.82f + flash * 0.28f;
    } else {
        cr = stampstorm_code(220.0f);
        cg = stampstorm_code(31.0f);
        cb = stampstorm_code(58.0f);
        wet = head * 0.55f;
        if (which == 2u) {
            wet = head * 0.82f;
            cover = cover * 1.08f + 0.06f + flash * 0.35f;
        } else {
            cover = cover * 0.94f + flash * 0.32f;
        }
        cr = cr + (stampstorm_code(244.0f) - cr) * wet;
        cg = cg + (stampstorm_code(104.0f) - cg) * wet;
        cb = cb + (stampstorm_code(118.0f) - cb) * wet;
    }
    float lit = 0.0f;
    if (cover >= grain + 0.004f) {
        lit = 1.0f;
    }
    if (power >= 0.08f) {
        if (which == 0u) {
            lit = num_max(lit, head * 0.55f);
        } else {
            lit = num_max(lit, head);
        }
    }
    if (flash * 1.25f >= other + 0.02f) {
        cr = cr + (stampstorm_code(245.0f) - cr) * head;
        cg = cg + (stampstorm_code(238.0f) - cg) * head;
        cb = cb + (stampstorm_code(228.0f) - cb) * head;
    }
    float a = (1.0f - stampstorm_smooth(radius - 0.25f, radius + 0.35f, off)) * lit * fade;
    if (a > 0.004f) {
        c[at] = word_of(stampstorm_screen(real_of(c[at]), cr * a));
        c[at + 1u] = word_of(stampstorm_screen(real_of(c[at + 1u]), cg * a));
        c[at + 2u] = word_of(stampstorm_screen(real_of(c[at + 2u]), cb * a));
    }
}

template <typename C_, typename GIVEN_, typename NEEDLES_, typename BINS_, typename POINTS_>
static void stampstorm_k_rain(C_ c, GIVEN_ given, NEEDLES_ needles, BINS_ bins, POINTS_ points, uint y, uint to, uint index_) {
    uint row = y - given[3u];
    float k = real_of(given[5u]);
    float fx = real_of(given[6u]);
    float fy = real_of(given[7u]);
    float power = real_of(given[8u]);
    float flash = real_of(given[9u]);
    float gy = real_of(points[given[1u] - given[0u] + row]);
    uint at_ = index_;
    uint x = (given[0u]) + (at_);
    uint col = x - given[0u];
    uint tile = (row / 16u) * given[4u] + col / 16u;
    float grain = stamp_ign(real_of(points[col]), gy);
    for (uint j = bins[tile], j_end = bins[tile + 1u]; j < j_end; j++) {
        uint at = bins[j];
        if (((y >= needles[at] && y < needles[at + 1u]) && x >= needles[at + 2u]) && x < needles[at + 3u]) {
            uint which = needles[at + 4u];
            float radius = real_of(points[given[10u] + which]);
            float lx = float(x - needles[at + 2u]) / k;
            float ly = float(y - needles[at]) / k;
            float ls = lx * fx + ly * fy + real_of(needles[at + 5u]);
            float off = num_abs(lx * fy - ly * fx + real_of(needles[at + 6u]));
            float length = real_of(needles[at + 7u]);
            if ((ls >= 0.0f && ls <= length + 0.8f) && off <= radius + 0.45f) {
                stampstorm_colour(c, to + col * given[2u], ls, off, grain, length, real_of(needles[at + 8u]), which, radius, power, flash);
            }
        }
    }
}

static float stampstorm_segment(float px, float py, float ax, float ay, float bx, float by) {
    float ux = bx - ax;
    float uy = by - ay;
    float h = num_clamp01(((px - ax) * ux + (py - ay) * uy) / num_max(ux * ux + uy * uy, 1e-05f));
    float dx = px - ax - ux * h;
    float dy = py - ay - uy * h;
    return sqrt(dx * dx + dy * dy);
}

template <typename ARGS_, typename LIMBS_, typename NEAR_, typename LIVE_>
static color_Rgb stampstorm_light(float lx, float px, float py, float at, float grain, ARGS_ args, LIMBS_ limbs, NEAR_ near, LIVE_ live, uint base, uint flags) {
    float power = real_of(args[3u]);
    float k = real_of(args[4u]);
    float w = real_of(args[5u]);
    float origin = real_of(args[6u]);
    float x0 = real_of(args[7u]);
    float spread = real_of(args[8u]);
    float coreR = real_of(args[9u]);
    float coreG = real_of(args[10u]);
    float coreB = real_of(args[11u]);
    float full = num_min(power, 1.0f);
    float far = 39.0f * k;
    float dx = lx / w - origin;
    float dy = (at - 0.22f) * 0.85f;
    float back = power * num_exp(sqrt(dx * dx + dy * dy) / -0.65f);
    float lr = 0.155f * back * 0.92f;
    float lg = 0.015f * back * 0.92f;
    float lb = 0.04f * back * 0.92f;
    if (back * back * 0.2f >= grain + 0.01f) {
        lr = lr + 0.275f * 0.55f;
        lg = lg + 0.026f * 0.55f;
        lb = lb + 0.07f * 0.55f;
    }
    if (num_abs(lx - x0) <= 260.0f * spread) {
        float edge = 1000000.0f;
        float corona = 0.0f;
        float weight = 0.0f;
        for (uint i = 0u; i < 5u; i++) {
            if (live[flags + i] == 1u) {
                float d = 1000000.0f;
                for (uint n = 0u; n < 3u; n++) {
                    uint q = i * 12u + n * 4u;
                    d = num_min(d, stampstorm_segment(px, py, real_of(near[base + q]), real_of(near[base + q + 1u]), real_of(near[base + q + 2u]), real_of(near[base + q + 3u])));
                }
                if (i == 0u) {
                    weight = num_clamp01((real_of(limbs[1u]) - at) / 0.06f);
                }
                if (d * k < far) {
                    if (i == 0u) {
                        edge = d * k - (0.72f + 0.32f * full) * (0.45f + 0.55f * weight);
                        float e = num_max(edge, 0.0f);
                        corona = weight * (0.85f * num_exp(0.0f - e / (1.7f * k)) + 0.5f * num_exp(0.0f - e / (6.5f * k)));
                    } else {
                        float thin = num_clamp01((real_of(limbs[i * 8u + 1u]) - at) / 0.07f) * real_of(limbs[i * 8u + 5u]);
                        float e = d * k - (0.62f + 0.26f * full) * thin;
                        if (e < edge) {
                            edge = e;
                            weight = num_max(weight, thin);
                        }
                        e = num_max(e, 0.0f);
                        corona = num_max(corona, thin * (0.78f * num_exp(0.0f - e / (1.4f * k)) + 0.42f * num_exp(0.0f - e / (5.25f * k))));
                    }
                }
            }
        }
        if (edge < far) {
            corona = corona * num_min(power, 1.2f);
            float plasma = 0.0f;
            float fleck = 0.0f;
            if (corona * 0.92f >= grain + 0.004f && edge >= 0.0f) {
                plasma = 1.0f;
                float other = grain + 0.417f - num_floor(grain + 0.417f);
                if (corona * corona * 0.85f >= other + 0.01f) {
                    fleck = 1.0f;
                }
            }
            float core = 0.0f;
            if (weight >= 0.02f && num_min(power * 2.4f, 1.0f) >= grain + 0.23f - num_floor(grain + 0.23f)) {
                core = 1.0f - stampstorm_smooth(-0.42f, 0.48f, edge);
            }
            float a = num_max(core, plasma);
            if (a > 0.0f) {
                float cr = stampstorm_code(220.0f) + (num_mix(stampstorm_code(244.0f), stampstorm_code(248.0f), 0.45f) - stampstorm_code(220.0f)) * fleck;
                float cg = stampstorm_code(31.0f) + (num_mix(stampstorm_code(104.0f), stampstorm_code(242.0f), 0.45f) - stampstorm_code(31.0f)) * fleck;
                float cb = stampstorm_code(58.0f) + (num_mix(stampstorm_code(118.0f), stampstorm_code(234.0f), 0.45f) - stampstorm_code(58.0f)) * fleck;
                lr = 1.0f - (1.0f - lr) * (1.0f - (cr + (coreR - cr) * core) * a);
                lg = 1.0f - (1.0f - lg) * (1.0f - (cg + (coreG - cg) * core) * a);
                lb = 1.0f - (1.0f - lb) * (1.0f - (cb + (coreB - cb) * core) * a);
            }
        }
    }
    return color_Rgb{lr, lg, lb};
}

template <typename C_, typename GIVEN_, typename ROWS_, typename LIMBS_, typename CURVE_>
static void stampstorm_k_lightning(C_ c, GIVEN_ given, ROWS_ rows, LIMBS_ limbs, CURVE_ curve, uint y, uint to, uint index_) {
    uint base = (y - given[12u]) * 67u;
    float at = real_of(rows[base + 65u]);
    float gy = real_of(rows[base + 66u]);
    uint at_ = index_;
    uint x = (given[0u]) + (at_);
    uint col = (given[13u] - given[12u]) * 67u + (x - given[0u]) * 3u;
    float lx = real_of(rows[col]);
    float grain = stamp_ign(real_of(rows[col + 1u]), gy);
    color_Rgb lit = stampstorm_light(lx, real_of(rows[col + 2u]), 0.0f, at, grain, given, limbs, rows, rows, base, base + 60u);
    if (lit.r > 0.002f || lit.g > 0.002f || lit.b > 0.002f) {
        uint p = to + (x - given[0u]) * given[2u];
        c[p] = stampstorm_shine(c[p], lit.r, curve);
        c[p + 1u] = stampstorm_shine(c[p + 1u], lit.g, curve);
        c[p + 2u] = stampstorm_shine(c[p + 2u], lit.b, curve);
    }
}

static float stampink_smooth(float a, float b, float x) {
    float t = (x - a) / (b - a);
    if (t <= 0.0f) {
        return 0.0f;
    }
    if (t >= 1.0f) {
        return 1.0f;
    }
    return t * t * (3.0f - 2.0f * t);
}

template <typename C_, typename GIVEN_, typename CLOTH_, typename D_, typename BEAT_>
static void stampink_k_water(C_ c, GIVEN_ given, CLOTH_ cloth, D_ d, BEAT_ beat, uint y, uint to, uint index_) {
    uint x0 = given[0u];
    uint step = given[2u];
    stamp_Rect r = stamp_Rect{real_of(given[3u]), real_of(given[4u]), real_of(given[5u]), real_of(given[6u])};
    uint phase = given[7u];
    float k = real_of(given[8u]);
    float ex0 = real_of(given[9u]);
    float ey0 = real_of(given[10u]);
    float ex1 = real_of(given[11u]);
    float ey1 = real_of(given[12u]);
    float al = real_of(given[13u]);
    float zoom = real_of(given[14u]);
    float unit = real_of(given[15u]);
    uint live = given[16u];
    float emerge = real_of(given[17u]);
    float boost = real_of(given[18u]);
    float stir = real_of(given[19u]);
    float br = real_of(given[20u]);
    float bg = real_of(given[21u]);
    float bb = real_of(given[22u]);
    float wr = real_of(given[23u]);
    float wg = real_of(given[24u]);
    float wb = real_of(given[25u]);
    float dropX = real_of(given[26u]);
    float dropY = real_of(given[27u]);
    float rows = num_clamp01(num_min(float(y) + 1.0f, ey1) - num_max(float(y), ey0));
    float py = ((float(y) + 0.5f) / k - r.y) / zoom;
    float cy = py / 900.0f;
    uint at_ = index_;
    uint x = (x0) + (at_);
    uint at = to + (x - x0) * step;
    float has = 0.0f;
    if (step == 4u) {
        has = real_of(c[at + 3u]);
    }
    float share = al * rows * num_clamp01(num_min(float(x) + 1.0f, ex1) - num_max(float(x), ex0));
    if (has < 1.0f && share > 0.0f) {
        float px = ((float(x) + 0.5f) / k - r.x) / zoom;
        float cx = px / 900.0f;
        float late = num_clamp01((stampink_tap(cloth, cx * 0.3f + 0.17f, cy * 0.3f + 0.53f, 3u) * 0.75f + stampink_tap(cloth, cx * 0.7f + 0.6f, cy * 0.7f + 0.2f, 0u) * 0.25f - 0.25f) / 0.5f);
        float come = stampink_smooth(late * 0.6f, late * 0.6f + 0.4f, emerge);
        float dens = 0.0f;
        float swell = 0.0f;
        if (come > 0.0f) {
            float ox = 0.0f;
            float oy = 0.0f;
            float raw = 0.0f;
            for (uint i = 0u, i_end = live; i < i_end; i++) {
                uint q = i * 8u;
                float dx = px - real_of(beat[q + 1u]);
                float dy = py - real_of(beat[q + 2u]);
                float far = sqrt(dx * dx + dy * dy);
                if (far > 1.0f) {
                    dx = dx / far;
                    dy = dy / far;
                }
                uint slot = beat[q];
                float warp = (stampink_fbm(cloth, cx * 0.85f + float(slot) * 0.19f + real_of(d[12u + slot * 2u]), cy * 0.85f + real_of(d[13u + slot * 2u])) - 0.5f) * 92.0f;
                float off = (far + warp - real_of(beat[q + 3u])) / real_of(beat[q + 4u]);
                if (off < 7.0f && off > -7.0f) {
                    float m = num_exp(0.0f - off * off) * real_of(beat[q + 5u]);
                    ox = ox + (dx * 54.0f - dy * warp * 0.24f) * m;
                    oy = oy + (dy * 54.0f + dx * warp * 0.24f) * m;
                    raw = raw + m;
                }
            }
            if (raw > 0.0f) {
                swell = (1.0f - num_exp(raw * -1.15f)) * boost;
            }
            float sx = (px - ox + (stampink_tap(cloth, cx * 2.4f, cy * 2.4f, 0u) - 0.5f) * 3.8f) / 900.0f;
            float sy = (py - oy + (stampink_tap(cloth, cx * 2.4f + 0.5f, cy * 2.4f + 0.5f, 1u) - 0.5f) * 3.8f) / 900.0f;
            float fx = stampink_fbm(cloth, sx * 0.45f + real_of(d[0u]), sy * 0.45f + real_of(d[1u])) - 0.5f;
            float fy = stampink_fbm(cloth, sx * 0.45f + 0.5f + real_of(d[2u]), sy * 0.45f + 0.9f + real_of(d[3u])) - 0.5f;
            float ux = sx * 0.3f;
            float uy = sy * 0.16f;
            float m = stampink_tap(cloth, ux + fx * 0.16f + real_of(d[4u]), uy + fy * 0.16f + real_of(d[5u]), 0u) * 0.66f;
            m = m + stampink_tap(cloth, ux * 2.07f + fx * 0.22f + 0.31f + real_of(d[6u]), uy * 2.07f + fy * 0.22f + 0.67f + real_of(d[7u]), 1u) * 0.26f;
            m = m + stampink_tap(cloth, ux * 4.13f + fx * 0.2f + 0.83f, uy * 4.13f + fy * 0.2f + 0.19f, 2u) * 0.08f;
            float gx = (px - dropX - 150.0f) / 520.0f;
            float gy = (py - dropY - 190.0f) / 430.0f;
            m = m + 0.17f * num_exp(0.0f - gx * gx - gy * gy);
            float pool = stampink_smooth(0.45f, 0.75f, m);
            float thick = 0.0f;
            if (pool > 0.0f) {
                thick = pool * (0.8f + 0.2f * stampink_fbm(cloth, sx * 1.1f + fx * 0.4f + real_of(d[8u]), sy * 1.1f + fy * 0.4f + real_of(d[9u])));
            }
            float silt = 0.035f + 0.085f * stampink_smooth(0.35f, 0.8f, stampink_fbm(cloth, sx * 0.35f + fx * 0.6f + real_of(d[10u]), sy * 0.35f + fy * 0.6f + real_of(d[11u])));
            dens = thick + silt;
            if (come < 1.0f) {
                dens = dens * num_pow(come, 0.7f);
            }
            gx = px - dropX;
            gy = py - dropY;
            float close = num_exp((gx * gx + gy * gy) / (-0.11f * 810000.0f));
            float moved = num_clamp01(sqrt(ox * ox + oy * oy) * 0.5f / (0.025f * unit));
            dens = num_clamp01(dens * (0.62f + 0.58f * close + 0.34f * moved + 0.2f * stir * close + 0.68f * swell));
        }
        float warm = swell * stampink_smooth(0.05f, 0.48f, dens);
        float gx = float(x) + 0.5f + float(phase) * 5.588238f;
        float gy = float(y) + 0.5f + float(phase) * 5.588238f;
        float shake = (stamp_ign(gx, gy) - 0.5f) / 255.0f * stampink_smooth(0.0f, 0.04f, dens);
        float lr = color_decode(num_clamp01(br + wr * dens + 28.0f / 255.0f * warm + shake));
        float lg = color_decode(num_clamp01(bg + wg * dens + 4.0f / 255.0f * warm + shake));
        float lb = color_decode(num_clamp01(bb + wb * dens + 8.0f / 255.0f * warm + shake));
        if (step == 4u) {
            share = share * (1.0f - has);
            c[at] = word_of(real_of(c[at]) + lr * share);
            c[at + 1u] = word_of(real_of(c[at + 1u]) + lg * share);
            c[at + 2u] = word_of(real_of(c[at + 2u]) + lb * share);
            c[at + 3u] = word_of(has + share);
        } else {
            c[at] = word_of(real_of(c[at]) * (1.0f - share) + lr * share);
            c[at + 1u] = word_of(real_of(c[at + 1u]) * (1.0f - share) + lg * share);
            c[at + 2u] = word_of(real_of(c[at + 2u]) * (1.0f - share) + lb * share);
        }
    }
}

template <typename C_, typename GIVEN_, typename DOTS_, typename CELLS_>
static void stampink_k_trail(C_ c, GIVEN_ given, DOTS_ dots, CELLS_ cells, uint y, uint to, uint index_) {
    uint x0 = given[0u];
    uint x1 = given[1u];
    uint step = given[2u];
    stamp_Rect r = stamp_Rect{real_of(given[3u]), real_of(given[4u]), real_of(given[5u]), real_of(given[6u])};
    float half_ = real_of(given[7u]);
    float k = real_of(given[8u]);
    uint y0 = given[9u];
    float cool = real_of(given[10u]);
    float al = real_of(given[11u]);
    float ir = real_of(given[12u]);
    float ig = real_of(given[13u]);
    float ib = real_of(given[14u]);
    float py = (float(y) + 0.5f) / k - r.y;
    uint at_ = index_;
    uint x = (x0) + (at_);
    float px = (float(x) + 0.5f) / k - r.x;
    if (((px >= 0.0f && py >= 0.0f) && px <= r.w) && py <= r.h) {
        float best = 1e+18f;
        uint spot = 0u;
        for (uint i = 0u; i < 25u; i++) {
            float dx = px - real_of(dots[i * 2u]);
            float dy = py - real_of(dots[i * 2u + 1u]);
            float d = dx * dx + dy * dy;
            if (d < best) {
                best = d;
                spot = i;
            }
        }
        if (best <= half_ * half_) {
            float h = real_of(cells[cells[x1 - x0 + y - y0] + cells[x - x0]]);
            float fade = 1.0f;
            if (cool > 0.0f) {
                fade = num_pow(1.0f - float(spot) / 24.0f, cool);
            }
            float a = al * (1.0f - stampink_smooth(half_ * 0.35f, half_, sqrt(best))) * (0.55f + 0.45f * h) * (0.35f + 0.65f * fade);
            if (a > 0.004f) {
                uint at = to + (x - x0) * step;
                float v = color_encode(num_clamp01(real_of(c[at])));
                c[at] = word_of(color_decode(v + (ir - v) * a));
                v = color_encode(num_clamp01(real_of(c[at + 1u])));
                c[at + 1u] = word_of(color_decode(v + (ig - v) * a));
                v = color_encode(num_clamp01(real_of(c[at + 2u])));
                c[at + 2u] = word_of(color_decode(v + (ib - v) * a));
            }
        }
    }
}

template <typename C_, typename GIVEN_, typename TABLE_>
static void stampink_k_window(C_ c, GIVEN_ given, TABLE_ table, uint y, uint to, uint index_) {
    uint x0 = given[0u];
    uint step = given[2u];
    stamp_Rect r = stamp_Rect{real_of(given[3u]), real_of(given[4u]), real_of(given[5u]), real_of(given[6u])};
    float alpha = real_of(given[7u]);
    float k = real_of(given[8u]);
    float gr = real_of(given[9u]);
    float gg = real_of(given[10u]);
    float gb = real_of(given[11u]);
    float out0 = real_of(given[12u]);
    float in0 = real_of(given[13u]);
    float in1 = real_of(given[14u]);
    float out1 = real_of(given[15u]);
    float v = ((float(y) + 0.5f) / k - r.y) / num_max(r.h, 0.001f);
    float m = num_clamp01((v - out0) / num_max(in0 - out0, 0.0001f)) * num_clamp01((out1 - v) / num_max(out1 - in1, 0.0001f)) * num_clamp01(alpha);
    uint at_ = index_;
    uint x = (x0) + (at_);
    if (m < 0.9999f) {
        uint at = to + (x - x0) * step;
        if (m <= 0.0001f) {
            c[at] = word_of(color_decode(gr));
            c[at + 1u] = word_of(color_decode(gg));
            c[at + 2u] = word_of(color_decode(gb));
        } else {
            float a = color_encode(num_clamp01(real_of(c[at])));
            float b = color_encode(num_clamp01(real_of(c[at + 1u])));
            float d = color_encode(num_clamp01(real_of(c[at + 2u])));
            if ((step == 4u) || num_abs(a - gr) > 0.5f / 255.0f || num_abs(b - gg) > 0.5f / 255.0f || num_abs(d - gb) > 0.5f / 255.0f) {
                c[at] = word_of(color_decode(gr + (a - gr) * m));
                c[at + 1u] = word_of(color_decode(gg + (b - gg) * m));
                c[at + 2u] = word_of(color_decode(gb + (d - gb) * m));
                if (step == 3u) {
                    stamp_dither(c, at, x, y, 1.0f, table);
                }
            }
        }
        if (step == 4u) {
            float keep = m;
            if (m <= 0.0001f) {
                keep = 0.0f;
            }
            c[at + 3u] = word_of(real_of(c[at + 3u]) * keep);
        }
    }
}

template <typename C_, typename GIVEN_, typename SRC_>
static void stampwave_k_bend(C_ c, GIVEN_ given, SRC_ src, uint y, uint to, uint index_) {
    uint x0 = given[0u];
    uint step = given[2u];
    float strength = real_of(given[3u]);
    float k = real_of(given[4u]);
    float span = real_of(given[5u]);
    uint first = given[6u];
    uint line = given[7u];
    float mx = real_of(given[8u]);
    float my = real_of(given[9u]);
    float band = real_of(given[10u]);
    float right = real_of(given[11u]);
    float foot = real_of(given[12u]);
    float waveRadius = real_of(given[13u]);
    float refract = real_of(given[14u]);
    float dispersion = real_of(given[15u]);
    uint cols = given[16u];
    uint rows = given[17u];
    uint at_ = index_;
    uint x = (x0) + (at_);
    float vx = float(x) + 0.5f - mx;
    float vy = float(y) + 0.5f - my;
    float far = sqrt(vx * vx + vy * vy);
    float d = (far / span - waveRadius) / band;
    if ((d <= 3.0f && d >= -3.0f) && far > 0.0f) {
        float crest = strength * num_exp(0.0f - d * d);
        float push = refract * k * 0.5f * crest / far;
        float swing = num_sin(d * 1.85f);
        float gain = 1.0f + 0.08f * crest;
        uint at = to + (x - x0) * step;
        for (uint ch = 0u, ch_end = step; ch < ch_end; ch++) {
            float s = swing;
            if (ch == 0u) {
                s = swing + dispersion * 0.14f;
            }
            if (ch == 2u) {
                s = swing - dispersion * 0.14f;
            }
            if (ch == 3u) {
                gain = 1.0f;
            }
            float qx = num_clamp(float(x) - vx * push * s, 0.0f, right);
            float qy = num_clamp(float(y) - vy * push * s, 0.0f, foot);
            uint i = uint(qx);
            uint j = uint(qy);
            uint side = step;
            if (i + 1u >= cols) {
                side = 0u;
            }
            uint down = line;
            if (j + 1u >= rows) {
                down = 0u;
            }
            uint p = (j - first) * line + i * step + ch;
            float fx = qx - float(i);
            float a = real_of(src[p]);
            a = a + (real_of(src[p + side]) - a) * fx;
            float b = real_of(src[p + down]);
            b = b + (real_of(src[p + down + side]) - b) * fx;
            c[at + ch] = word_of((a + (b - a) * (qy - float(j))) * gain);
        }
    }
}

static float stampwave_edge(float x, float y, float hw, float hh, float r) {
    float qx = num_abs(x) - hw + r;
    float qy = num_abs(y) - hh + r;
    float ox = num_max(qx, 0.0f);
    float oy = num_max(qy, 0.0f);
    return sqrt(ox * ox + oy * oy) + num_min(num_max(qx, qy), 0.0f) - r;
}

static float stampwave_smooth(float a, float b, float x) {
    float t = num_clamp01((x - a) / (b - a));
    return t * t * (3.0f - 2.0f * t);
}

static stampwave_Place stampwave_hold(float x, float y, float hw, float hh, float r, float k) {
    float gap = stampwave_edge(x, y, hw, hh, r) * k + 1.5f;
    if (gap <= 0.0f) {
        return stampwave_Place{x, y};
    }
    float sx = 1.0f;
    if (x < 0.0f) {
        sx = -1.0f;
    }
    float sy = 1.0f;
    if (y < 0.0f) {
        sy = -1.0f;
    }
    float qx = num_abs(x) - hw + r;
    float qy = num_abs(y) - hh + r;
    float ox = num_max(qx, 0.0f);
    float oy = num_max(qy, 0.0f);
    float far = sqrt(ox * ox + oy * oy);
    if (far > 0.0001f) {
        return stampwave_Place{x - sx * ox / far * gap / k, y - sy * oy / far * gap / k};
    }
    if (qx > qy) {
        return stampwave_Place{x - sx * gap / k, y};
    }
    return stampwave_Place{x, y - sy * gap / k};
}

template <typename SRC_>
static float stampwave_tap(SRC_ src, uint w, uint h, float x, float y, uint ch) {
    float u = 0.0f;
    if (x > 0.0f) {
        u = x;
    }
    if (u > float(w - 1u)) {
        u = float(w - 1u);
    }
    float v = 0.0f;
    if (y > 0.0f) {
        v = y;
    }
    if (v > float(h - 1u)) {
        v = float(h - 1u);
    }
    uint i = uint(u);
    uint j = uint(v);
    float fx = u - float(i);
    float fy = v - float(j);
    uint at = (j * w + i) * 3u + ch;
    uint across = 3u;
    if (i + 1u >= w) {
        across = 0u;
    }
    uint down = w * 3u;
    if (j + 1u >= h) {
        down = 0u;
    }
    float a = real_of(src[at]);
    a = a + (real_of(src[at + across]) - a) * fx;
    float b = real_of(src[at + down]);
    b = b + (real_of(src[at + down + across]) - b) * fx;
    return a + (b - a) * fy;
}

static float stampwave_hue(float phase) {
    return num_clamp01(0.68f + 0.32f * num_cos(num_tau() * phase));
}

static uint stamp_wang(uint v) {
    uint x = ((v ^ 61u) ^ (v >> 16u)) * 9u & 0xFFFFFFFFu;
    x = (x ^ (x >> 4u)) * 668265261u & 0xFFFFFFFFu;
    return x ^ (x >> 15u);
}

far_call static float stampwave_fleck(float x, float y, float cell, uint seed, float time, float k, float pk) {
    float i = num_floor(x / cell);
    float j = num_floor(y / cell);
    uint h = stamp_wang((((uint(i) * 73856093u) & 0xFFFFFFFFu) ^ ((uint(j) * 19349663u) & 0xFFFFFFFFu)) ^ seed);
    if (stamp_part(h) > 0.22f) {
        return 0.0f;
    }
    float dx = x - i * cell - 2.6f - (cell - 5.2f) * stamp_part(stamp_wang(h ^ 0x517CC1B7u));
    float dy = y - j * cell - 2.6f - (cell - 5.2f) * stamp_part(stamp_wang(h ^ 0x27D4EB2Fu));
    float d = sqrt(dx * dx + dy * dy) * k;
    float size = (0.46f + 0.56f * stamp_part(stamp_wang(h ^ 0x9E3779B9u))) * pk * 1.15f;
    if (d > size + 0.7f) {
        return 0.0f;
    }
    float rate = 4.4f + 3.6f * stamp_part(stamp_wang(h ^ 0x13579BDFu));
    return (1.0f - stampwave_smooth(size - 0.48f, size + 0.52f, d)) * (0.74f + 0.26f * num_sin(time * rate + stamp_part(stamp_wang(h ^ 0x2468ACE1u)) * 6.2831853f));
}

template <typename C_, typename GIVEN_, typename SRC_, typename WEIGHTS_>
static void stampwave_k_frosted(C_ c, GIVEN_ given, SRC_ src, WEIGHTS_ weights, uint y, uint to, uint index_) {
    uint x0 = given[0u];
    uint step = given[2u];
    stamp_Rect r = stamp_Rect{real_of(given[3u]), real_of(given[4u]), real_of(given[5u]), real_of(given[6u])};
    float time = real_of(given[7u]);
    float strength = real_of(given[8u]);
    float k = real_of(given[9u]);
    uint sw = given[10u];
    uint sh = given[11u];
    uint line = given[12u];
    float pk = real_of(given[13u]);
    float wp = real_of(given[14u]);
    float hp = real_of(given[15u]);
    float hw = real_of(given[16u]);
    float hh = real_of(given[17u]);
    bool card = given[18u] != 0u;
    float round = real_of(given[19u]);
    float span = real_of(given[20u]);
    float band = real_of(given[21u]);
    float trail = real_of(given[22u]);
    float ts = real_of(given[23u]);
    float refract = real_of(given[24u]);
    float disp = real_of(given[25u]);
    float frost = real_of(given[26u]);
    float light = real_of(given[27u]);
    float speckle = real_of(given[28u]);
    uint seed = given[29u];
    float tr = real_of(given[30u]);
    float tg = real_of(given[31u]);
    float tb = real_of(given[32u]);
    float pure = real_of(given[33u]);
    float airy = real_of(given[34u]);
    float ridge = real_of(given[35u]);
    float waveX = real_of(given[36u]);
    float waveY = real_of(given[37u]);
    float radius = real_of(given[38u]);
    float turn = real_of(given[39u]);
    uint atX = given[40u];
    uint atY = given[41u];
    float ly = (float(y) + 0.5f) / k - r.y;
    uint at_ = index_;
    uint x = (x0) + (at_);
    float lx = (float(x) + 0.5f) / k - r.x;
    float dx = lx / span - waveX * wp / span;
    float dy = ly / span - waveY * hp / span;
    float far = sqrt(dx * dx + dy * dy);
    float u = (far - radius) / band;
    bool seen = u < 4.3f && u > -4.3f;
    float inside = 100000.0f;
    float cover = 1.0f;
    if (seen && card) {
        float sd = stampwave_edge(lx - hw, ly - hh, hw, hh, round) * k;
        if (sd > 0.5f) {
            seen = false;
        }
        cover = 1.0f - stampwave_smooth(-1.0f, 0.5f, sd);
        inside = num_max(0.0f - sd, 0.0f);
    }
    float amount = 0.0f;
    float wide = 0.0f;
    float rim = 0.0f;
    if (seen) {
        float v = (u + 1.48f) / 0.72f;
        amount = num_clamp((num_exp(0.0f - u * u) + trail * num_exp(0.0f - v * v)) * strength, 0.0f, 1.5f);
        v = u / 1.55f;
        wide = num_exp(0.0f - v * v) * strength;
        if (card) {
            rim = (1.0f - stampwave_smooth(4.0f * k, 26.0f * k, inside)) * (0.76f * num_exp(0.0f - inside / (8.0f * k)) + 0.24f * num_exp(0.0f - inside / (17.0f * k)));
        }
        if (amount <= 0.0012f && rim * wide * ts <= 0.0012f) {
            seen = false;
        }
    }
    if (seen) {
        float ux = 1.0f;
        float uy = 0.0f;
        if (far > 1e-05f) {
            ux = dx / far;
            uy = dy / far;
        }
        float curve = num_sin(num_clamp(u, -1.5707963f, 1.5707963f));
        float move1 = curve * amount * refract * pk;
        float prism = (0.1f * refract + 0.14f * frost) * disp * amount * pk;
        float blur = frost * amount * pk;
        float grain = stamp_ign(float(x), float(y));
        float most = num_abs(move1) * (1.0f + 0.42f * disp) + prism;
        float shiftR = move1 * (1.0f + 0.42f * disp) + prism;
        float shiftB = move1 * (1.0f - 0.42f * disp) - prism;
        float px = float(x - atX);
        float py = float(y - atY);
        float cr = 0.0f;
        float cg = 0.0f;
        float cb = 0.0f;
        uint count = 35u;
        float spreadA = 1.05f * blur;
        float spreadB = 0.78f * blur;
        float other = grain + 0.6180339f - num_floor(grain + 0.6180339f);
        float jitterA = (grain - 0.5f) * 0.24f * spreadA;
        float jitterB = (other - 0.5f) * 0.3f * spreadB;
        float near = most + (1.12f * spreadA + 1.15f * spreadB) * (1.0f + 0.08f * disp) + 2.0f;
        if (blur < 0.25f) {
            count = 1u;
            near = most + 2.0f;
        }
        bool close = card && inside <= near;
        float fr = 1.0f + 0.08f * disp;
        float fb = 1.0f - 0.08f * disp;
        float ax = px - ux * shiftR;
        float ay = py - uy * shiftR;
        float gx0 = px - ux * move1;
        float gy0 = py - uy * move1;
        float bx0 = px - ux * shiftB;
        float by0 = py - uy * shiftB;
        if (((((!close && (count == 35u)) && px > near) && py > near) && px + near < float(sw - 1u)) && py + near < float(sh - 1u)) {
            for (uint n = 0u; n < 35u; n++) {
                float weight = real_of(weights[n * 3u]);
                float a = real_of(weights[n * 3u + 1u]) * spreadA + jitterA;
                float b = real_of(weights[n * 3u + 2u]) * spreadB + jitterB;
                float ox = ux * a - uy * b;
                float oy = uy * a + ux * b;
                float tx = ax + ox * fr;
                float ty = ay + oy * fr;
                uint i = uint(tx);
                uint j = uint(ty);
                tx = tx - float(i);
                uint q = (j * sw + i) * 3u;
                a = real_of(src[q]);
                a = a + (real_of(src[q + 3u]) - a) * tx;
                q = q + line;
                b = real_of(src[q]);
                b = b + (real_of(src[q + 3u]) - b) * tx;
                cr = cr + weight * (a + (b - a) * (ty - float(j)));
                tx = gx0 + ox;
                ty = gy0 + oy;
                i = uint(tx);
                j = uint(ty);
                tx = tx - float(i);
                q = (j * sw + i) * 3u + 1u;
                a = real_of(src[q]);
                a = a + (real_of(src[q + 3u]) - a) * tx;
                q = q + line;
                b = real_of(src[q]);
                b = b + (real_of(src[q + 3u]) - b) * tx;
                cg = cg + weight * (a + (b - a) * (ty - float(j)));
                tx = bx0 + ox * fb;
                ty = by0 + oy * fb;
                i = uint(tx);
                j = uint(ty);
                tx = tx - float(i);
                q = (j * sw + i) * 3u + 2u;
                a = real_of(src[q]);
                a = a + (real_of(src[q + 3u]) - a) * tx;
                q = q + line;
                b = real_of(src[q]);
                b = b + (real_of(src[q + 3u]) - b) * tx;
                cb = cb + weight * (a + (b - a) * (ty - float(j)));
            }
        } else {
            float mx = (float(atX) + 0.5f) / k - r.x - hw;
            float my = (float(atY) + 0.5f) / k - r.y - hh;
            for (uint n = 0u, n_end = count; n < n_end; n++) {
                float weight = 1.0f;
                float ox = 0.0f;
                float oy = 0.0f;
                if (count == 35u) {
                    weight = real_of(weights[n * 3u]);
                    float a = real_of(weights[n * 3u + 1u]) * spreadA + jitterA;
                    float b = real_of(weights[n * 3u + 2u]) * spreadB + jitterB;
                    ox = ux * a - uy * b;
                    oy = uy * a + ux * b;
                }
                float rx = ax + ox * fr;
                float ry = ay + oy * fr;
                float gx = gx0 + ox;
                float gy = gy0 + oy;
                float bx = bx0 + ox * fb;
                float by = by0 + oy * fb;
                if (close) {
                    stampwave_Place p = stampwave_hold(rx / k + mx, ry / k + my, hw, hh, round, k);
                    rx = (p.x - mx) * k;
                    ry = (p.y - my) * k;
                    p = stampwave_hold(gx / k + mx, gy / k + my, hw, hh, round, k);
                    gx = (p.x - mx) * k;
                    gy = (p.y - my) * k;
                    p = stampwave_hold(bx / k + mx, by / k + my, hw, hh, round, k);
                    bx = (p.x - mx) * k;
                    by = (p.y - my) * k;
                }
                cr = cr + weight * stampwave_tap(src, sw, sh, rx, ry, 0u);
                cg = cg + weight * stampwave_tap(src, sw, sh, gx, gy, 1u);
                cb = cb + weight * stampwave_tap(src, sw, sh, bx, by, 2u);
            }
        }
        float phase = num_atan2(dy, dx) * 0.15915494f + 0.26f * u + 0.09f * turn;
        float hr = stampwave_hue(phase);
        float hg = stampwave_hue(phase + 0.33f);
        float hb = stampwave_hue(phase + 0.67f);
        hr = hr + (tr + (hr - tr) * 0.1f - hr) * pure;
        hg = hg + (tg + (hg - tg) * 0.1f - hg) * pure;
        hb = hb + (tb + (hb - tb) * 0.1f - hb) * pure;
        float glow = num_clamp(rim * wide * ts * 0.62f * airy + amount * ts * 0.24f * airy, 0.0f, 0.85f);
        float shade = num_clamp01(curve) * amount * 0.038f * ridge;
        float glint = num_exp(u * u * -3.5f) * amount * 0.028f * ridge;
        float bezel = 0.0f;
        if (card) {
            bezel = num_exp(0.0f - inside / (2.0f * k)) * wide * 0.2f * num_min(ts + 0.25f, 1.0f);
        }
        float white = glint * 1.3f + bezel;
        float lr = num_clamp01((cr * (1.0f - shade) + glint) * (1.0f + (0.32f + 0.68f * hr - 1.0f) * glow));
        float lg = num_clamp01((cg * (1.0f - shade) + glint) * (1.0f + (0.32f + 0.68f * hg - 1.0f) * glow));
        float lb = num_clamp01((cb * (1.0f - shade) + glint) * (1.0f + (0.32f + 0.68f * hb - 1.0f) * glow));
        cr = 1.0f - (1.0f - cr) * (1.0f - num_clamp(hr * glow * 0.7f + white, 0.0f, 0.9f));
        cg = 1.0f - (1.0f - cg) * (1.0f - num_clamp(hg * glow * 0.7f + 0.97f * white, 0.0f, 0.9f));
        cb = 1.0f - (1.0f - cb) * (1.0f - num_clamp(hb * glow * 0.7f + 0.98f * white, 0.0f, 0.9f));
        cr = cr + (lr - cr) * light;
        cg = cg + (lg - cg) * light;
        cb = cb + (lb - cb) * light;
        float dust = num_clamp01(amount * 1.12f + rim * wide * 0.68f) * speckle;
        if (dust > 0.008f) {
            float spot = num_max(stampwave_fleck(lx, ly, 19.0f, seed, time, k, pk), stampwave_fleck(lx, ly, 31.0f, (seed + 83492791u) & 0xFFFFFFFFu, time, k, pk));
            if (spot > 0.004f) {
                float m = num_clamp(spot * dust * (0.84f - 0.22f * light), 0.0f, 0.9f);
                float a = hr + (1.0f - hr) * 0.7f;
                cr = cr + (a + (0.12f + (0.16f * hr - 0.12f) * 0.35f - a) * light - cr) * m;
                a = hg + (0.97f - hg) * 0.7f;
                cg = cg + (a + (0.13f + (0.16f * hg - 0.13f) * 0.35f - a) * light - cg) * m;
                a = hb + (0.98f - hb) * 0.7f;
                cb = cb + (a + (0.15f + (0.16f * hb - 0.15f) * 0.35f - a) * light - cb) * m;
            }
        }
        float shake = (grain - 0.5f) * 0.75f / 255.0f;
        uint at = to + (x - x0) * step;
        uint was = ((y - atY) * sw + x - atX) * 3u;
        float a = real_of(src[was]);
        c[at] = word_of(color_decode(num_clamp01(a + (num_clamp01(cr) - a) * cover + shake)));
        a = real_of(src[was + 1u]);
        c[at + 1u] = word_of(color_decode(num_clamp01(a + (num_clamp01(cg) - a) * cover + shake)));
        a = real_of(src[was + 2u]);
        c[at + 2u] = word_of(color_decode(num_clamp01(a + (num_clamp01(cb) - a) * cover + shake)));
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

// kernel bar: c=buffer given=buffer first=whole per=whole size=whole base=whole
kernel void bar(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    uint own_m[1];
    stamp_k_bar(buffer0, buffer1, own_m, (words_[0] + index_ / words_[1]), words_[3] + (words_[0] + index_ / words_[1]) * words_[2], index_ % words_[1]);
}

// kernel drop: c=buffer given=buffer first=whole per=whole size=whole base=whole
kernel void drop(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    uint own_m[1];
    stamp_k_drop(buffer0, buffer1, own_m, (words_[0] + index_ / words_[1]), words_[3] + (words_[0] + index_ / words_[1]) * words_[2], index_ % words_[1]);
}

// kernel card: c=buffer given=buffer table=buffer first=whole per=whole size=whole base=whole
kernel void card(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    uint own_m[1];
    stamp_k_card(buffer0, buffer1, buffer2, own_m, (words_[0] + index_ / words_[1]), words_[3] + (words_[0] + index_ / words_[1]) * words_[2], index_ % words_[1]);
}

// kernel beam: c=buffer given=buffer cols=buffer table=buffer first=whole per=whole size=whole base=whole
kernel void beam(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], device uint *buffer3 [[buffer(3)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    stamp_k_beam(buffer0, buffer1, buffer2, buffer3, (words_[0] + index_ / words_[1]), words_[3] + (words_[0] + index_ / words_[1]) * words_[2], index_ % words_[1]);
}

// kernel hatch: c=buffer given=buffer table=buffer first=whole per=whole size=whole base=whole
kernel void hatch(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    stamp_k_hatch(buffer0, buffer1, buffer2, (words_[0] + index_ / words_[1]), words_[3] + (words_[0] + index_ / words_[1]) * words_[2], index_ % words_[1]);
}

// kernel codecFix: dst=buffer fixes=buffer step=whole
kernel void codecFix(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    stampglitch_k_codecFix(buffer0, buffer1, words_[0], index_);
}

// kernel codecCells: stats=buffer grids=buffer src=buffer curve=buffer kind=whole step=whole
kernel void codecCells(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], device uint *buffer3 [[buffer(3)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    stampglitch_k_codecCells(buffer0, buffer1, buffer2, buffer3, words_[0], words_[1], index_);
}

// kernel video: c=buffer given=buffer axes=buffer src=buffer curve=buffer coords=buffer stats=buffer list=buffer first=whole per=whole size=whole base=whole
kernel void video(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], device uint *buffer3 [[buffer(3)]], device uint *buffer4 [[buffer(4)]], device uint *buffer5 [[buffer(5)]], device uint *buffer6 [[buffer(6)]], device uint *buffer7 [[buffer(7)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    stampglitch_k_video(buffer0, buffer1, buffer2, buffer3, buffer4, buffer5, buffer6, buffer7, (words_[0] + index_ / words_[1]), words_[3] + (words_[0] + index_ / words_[1]) * words_[2], index_ % words_[1]);
}

// kernel rain: c=buffer given=buffer needles=buffer bins=buffer points=buffer first=whole per=whole size=whole base=whole
kernel void rain(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], device uint *buffer3 [[buffer(3)]], device uint *buffer4 [[buffer(4)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    stampstorm_k_rain(buffer0, buffer1, buffer2, buffer3, buffer4, (words_[0] + index_ / words_[1]), words_[3] + (words_[0] + index_ / words_[1]) * words_[2], index_ % words_[1]);
}

// kernel lightning: c=buffer given=buffer rows=buffer limbs=buffer curve=buffer first=whole per=whole size=whole base=whole
kernel void lightning(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], device uint *buffer3 [[buffer(3)]], device uint *buffer4 [[buffer(4)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    stampstorm_k_lightning(buffer0, buffer1, buffer2, buffer3, buffer4, (words_[0] + index_ / words_[1]), words_[3] + (words_[0] + index_ / words_[1]) * words_[2], index_ % words_[1]);
}

// kernel water: c=buffer given=buffer cloth=buffer d=buffer beat=buffer first=whole per=whole size=whole base=whole
kernel void water(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], device uint *buffer3 [[buffer(3)]], device uint *buffer4 [[buffer(4)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    stampink_k_water(buffer0, buffer1, buffer2, buffer3, buffer4, (words_[0] + index_ / words_[1]), words_[3] + (words_[0] + index_ / words_[1]) * words_[2], index_ % words_[1]);
}

// kernel trail: c=buffer given=buffer dots=buffer cells=buffer first=whole per=whole size=whole base=whole
kernel void trail(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], device uint *buffer3 [[buffer(3)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    stampink_k_trail(buffer0, buffer1, buffer2, buffer3, (words_[0] + index_ / words_[1]), words_[3] + (words_[0] + index_ / words_[1]) * words_[2], index_ % words_[1]);
}

// kernel window: c=buffer given=buffer table=buffer first=whole per=whole size=whole base=whole
kernel void window(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    stampink_k_window(buffer0, buffer1, buffer2, (words_[0] + index_ / words_[1]), words_[3] + (words_[0] + index_ / words_[1]) * words_[2], index_ % words_[1]);
}

// kernel bend: c=buffer given=buffer src=buffer first=whole per=whole size=whole base=whole
kernel void bend(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    stampwave_k_bend(buffer0, buffer1, buffer2, (words_[0] + index_ / words_[1]), words_[3] + (words_[0] + index_ / words_[1]) * words_[2], index_ % words_[1]);
}

// kernel frosted: c=buffer given=buffer src=buffer weights=buffer first=whole per=whole size=whole base=whole
kernel void frosted(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], device uint *buffer3 [[buffer(3)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    stampwave_k_frosted(buffer0, buffer1, buffer2, buffer3, (words_[0] + index_ / words_[1]), words_[3] + (words_[0] + index_ / words_[1]) * words_[2], index_ % words_[1]);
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

// kernel coded: c=buffer dst=buffer curve=buffer w=whole base=whole step=whole line=whole
kernel void coded(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    stamp_coded(buffer0, buffer1, buffer2, words_[0], words_[1], words_[2], words_[3], index_);
}

// kernel snapshot: c=buffer dst=buffer curve=buffer step=whole
kernel void snapshot(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    stamp_snapshot(buffer0, buffer1, buffer2, words_[0], index_);
}
