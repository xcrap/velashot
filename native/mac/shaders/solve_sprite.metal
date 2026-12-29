// Made by solve.py from solve_core.metal, solve_sprite_core.metal and the
// packages below. Do not edit: change those and run it again.
// from 5b84b2030b56a79af940e144023364109c84a9fa: color fluid num particle random solve stage stagepaint vec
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

constant uint particle_AGE_S = 13u;
constant uint particle_BITANGENT = 209u;
constant uint particle_BURST = 2u;
constant uint particle_CAP = 212u;
constant uint particle_CLOUD_HEAD = 8u;
constant uint particle_COUNT = 52u;
constant uint particle_DIRECTION = 16u;
constant uint particle_DRAG = 25u;
constant uint particle_DRIFT = 13u;
constant uint particle_ELAPSED = 214u;
constant uint particle_EXTENT = 7u;
constant uint particle_FIELDS = 77u;
constant uint particle_FIELD_WORDS = 8u;
constant uint particle_FIRST = 213u;
constant uint particle_FLOOR = 69u;
constant uint particle_GRAVITY = 22u;
constant uint particle_ID = 4u;
constant uint particle_INK = 9u;
constant uint particle_ITEM = 15u;
constant uint particle_LIFE = 4u;
constant uint particle_LIFE_S = 14u;
constant uint particle_OPACITY = 30u;
constant uint particle_ORIGIN = 10u;
constant uint particle_RADIUS = 3u;
constant uint particle_RATE = 3u;
constant uint particle_ROTATION = 34u;
constant uint particle_SECOND = 1000000000u;
constant uint particle_SEED = 0u;
constant uint particle_SHAPE = 6u;
constant uint particle_SHORTEN = 205u;
constant uint particle_SIZE = 26u;
constant uint particle_SPEED = 20u;
constant uint particle_SPEED_RANDOM = 21u;
constant uint particle_START = 1u;
constant uint particle_STOPS = 53u;
constant uint particle_STREAK = 51u;
constant uint particle_TANGENT = 206u;
constant uint particle_TINT = 38u;
constant uint particle_TURN = 8u;
constant uint particle_VARIATION = 73u;
constant uint particle_VELOCITY = 5u;
constant ulong random_GAMMA = 0x9E3779B97F4A7C15ul;

// Sprites: what works in another way on the GPU than in the packages particle and
// stagepaint. The way of each sprite and the clip come from there.

// Random numbers start from 64 bits, and so do times in nanoseconds.
static ulong num_hash(ulong x) {
    ulong z = x + 0x9E3779B97F4A7C15ul;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ul;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBul;
    return z ^ (z >> 31);
}
template <typename A> static ulong word64(A a, uint low, uint high) { return ulong(a[low]) | ulong(a[high]) << 32; }

// The upper half of a product with 128 bits.
static ulong particle_mulHigh(ulong a, ulong b) {
    ulong al = uint(a), ah = a >> 32, bl = uint(b), bh = b >> 32;
    ulong mid = ah * bl + (al * bl >> 32), mid2 = al * bh + uint(mid);
    return ah * bh + (mid >> 32) + (mid2 >> 32);
}
static float color_cbrt(float x) { return x > 0.f ? pow(x, 1.f / 3.f) : 0.f; }

struct particle_Motion {
    float a;
    float b;
    float decay;
};

struct particle_Flight {
    float x;
    float h;
    float vx;
    float vh;
    uint hits;
};

static ulong random_word(ulong seed, ulong k) {
    return num_hash(seed + k * random_GAMMA);
}

static float particle_high24(ulong w) {
    return float(uint(w >> 40u)) * 5.960464477539063e-08f;
}

static float particle_low24(ulong w) {
    return float(uint(w & 0xFFFFFFu)) * 5.960464477539063e-08f;
}

static float3 particle_cap(ulong w, float height) {
    float d = height * particle_high24(w);
    float r = sqrt(d * (2.0f - d));
    float a = num_tau() * particle_low24(w);
    return float3(r * num_cos(a), r * num_sin(a), 1.0f - d);
}

static float3 particle_offset(uint kind, float3 extent, ulong key) {
    if (kind == 0u) {
        return float3(0.0f, 0.0f, 0.0f);
    }
    ulong w = random_word(key, 0u);
    if (kind == 1u) {
        return vec_mul(extent, particle_high24(w));
    }
    if (kind == 2u) {
        ulong z = random_word(key, 1u);
        return float3(extent.x * (2.0f * particle_high24(w) - 1.0f), extent.y * (2.0f * particle_low24(w) - 1.0f), extent.z * (2.0f * particle_high24(z) - 1.0f));
    }
    float r = extent.x;
    if (kind == 4u) {
        r = r * color_cbrt(particle_high24(random_word(key, 1u)));
    }
    return vec_mul(particle_cap(w, 2.0f), r);
}

template <typename S_>
static float particle_real(S_ s, uint at) {
    return real_of(s[at]);
}

template <typename P_>
static float3 particle_launch(P_ p, ulong key) {
    float speed = real_of(p[particle_SPEED]);
    float wide = real_of(p[particle_SPEED_RANDOM]);
    if (wide > 0.0f) {
        speed = speed * (1.0f + wide * (2.0f * particle_high24(random_word(key, 2u)) - 1.0f));
    }
    float3 w = vec_load(p, particle_DIRECTION);
    float height = real_of(p[particle_CAP]);
    if (height == 0.0f) {
        return vec_mul(w, speed);
    }
    float3 d = particle_cap(random_word(key, 3u), height);
    float3 u = vec_load(p, particle_TANGENT);
    float3 v = vec_load(p, particle_BITANGENT);
    return float3((w.x * d.z + u.x * d.x + v.x * d.y) * speed, (w.y * d.z + u.y * d.x + v.y * d.y) * speed, (w.z * d.z + u.z * d.x + v.z * d.y) * speed);
}

static particle_Motion particle_integrals(float t, float k) {
    float z = k * t;
    if (z < 0.001f) {
        float near = t * t * (0.5f - z * (1.0f / 6.0f - z / 24.0f));
        float first = t - k * near;
        return particle_Motion{first, near, 1.0f - k * first};
    }
    float decay = num_exp(0.0f - z);
    float a = (1.0f - decay) / k;
    return particle_Motion{a, (t - a) / k, decay};
}

template <typename P_>
static float particle_curveAt(P_ p, uint at, float u) {
    float mid = real_of(p[at + 1u]);
    float place = real_of(p[at + 3u]);
    if (u < place) {
        float start = real_of(p[at]);
        return start + (mid - start) * (u / place);
    }
    return mid + (real_of(p[at + 2u]) - mid) * ((u - place) / (1.0f - place));
}

static float particle_varied(float amount, float draw) {
    return 1.0f + amount * (2.0f * draw - 1.0f);
}

static particle_Flight particle_advance(particle_Flight f, float a, float g, float drag, float dt) {
    particle_Motion m = particle_integrals(dt, drag);
    return particle_Flight{f.x + f.vx * m.a + a * m.b, f.h + f.vh * m.a + g * m.b, f.vx * m.decay + a * m.a, f.vh * m.decay + g * m.a, f.hits};
}

static float particle_turning(float speed, float g, float drag) {
    float t = 0.0f - speed / g;
    float z = t * drag;
    if (z < 1e-05f) {
        return t * (1.0f - z * (0.5f - z / 3.0f));
    }
    return num_log(1.0f + z) / drag;
}

static float particle_touch(float h, float speed, float g, float drag, float dt) {
    if ((h == 0.0f) && speed < 0.0f) {
        return 0.0f;
    }
    if (speed >= 0.0f && g >= 0.0f) {
        return -1.0f;
    }
    float high = dt;
    if (g > 0.0f) {
        high = num_min(dt, particle_turning(speed, g, drag));
    }
    particle_Motion m = particle_integrals(high, drag);
    if (h + speed * m.a + g * m.b > 0.0f) {
        return -1.0f;
    }
    if (drag == 0.0f) {
        float w = sqrt(num_max(0.0f, speed * speed - 2.0f * g * h));
        float a = 2.0f * h / num_max(1e-30f, w - speed);
        if (speed > 0.0f) {
            a = (speed + w) / (0.0f - g);
        }
        return num_min(a, high);
    }
    float low = 0.0f;
    if (speed > 0.0f) {
        low = particle_turning(speed, g, drag);
    }
    if (low >= high) {
        return -1.0f;
    }
    float t = high;
    for (uint i = 0u; i < 36u; i++) {
        particle_Motion n = particle_integrals(t, drag);
        float gap = h + speed * n.a + g * n.b;
        if (num_abs(gap) < 1e-10f || high - low < 1e-11f) {
            return t;
        }
        if (gap > 0.0f) {
            low = t;
        } else {
            high = t;
        }
        float slope = speed * n.decay + g * n.a;
        float next = high;
        if (slope < 0.0f) {
            next = t - gap / slope;
        }
        if (next > low && next < high) {
            t = next;
        } else {
            t = (low + high) * 0.5f;
        }
    }
    return t;
}

static particle_Flight particle_collide(particle_Flight start, float tangent, float g, float drag, float slide, float rebound, float duration) {
    particle_Flight f = start;
    float dt = duration;
    for (uint i = 0u; i < 12u; i++) {
        if (dt <= 0.0f) {
            return f;
        }
        if (((f.h == 0.0f) && (f.vh == 0.0f)) && g <= 0.0f) {
            return particle_advance(f, tangent, 0.0f, drag, dt);
        }
        float t = particle_touch(f.h, f.vh, g, drag, dt);
        if (t < 0.0f) {
            f = particle_advance(f, tangent, g, drag, dt);
            f.h = num_max(0.0f, f.h);
            return f;
        }
        f = particle_advance(f, tangent, g, drag, t);
        f.h = 0.0f;
        f.vx = f.vx * slide;
        f.vh = num_max(0.0f, 0.0f - f.vh) * rebound;
        f.hits = f.hits + 1u;
        if (f.hits >= 12u || f.vh * f.vh <= 0.0f - 0.002f * g) {
            f.vh = 0.0f;
        }
        dt = dt - t;
        if (f.vh == 0.0f) {
            return particle_advance(f, tangent, num_max(0.0f, g), drag, dt);
        }
    }
    return f;
}

template <typename P_, typename OUT_>
static void particle_fly(P_ p, ulong stamp, ulong age, ulong key, float ox, float oy, float vx, float vy, float size, uint out0, OUT_ out) {
    bool solid = p[particle_FLOOR + 3u] != 0u;
    float nx = 0.0f;
    float ny = 1.0f;
    float d = 0.0f;
    if (solid) {
        nx = real_of(p[particle_FLOOR]);
        ny = real_of(p[particle_FLOOR + 1u]);
        d = real_of(p[particle_FLOOR + 2u]);
    }
    float tx = ny;
    float ty = 0.0f - nx;
    if (solid) {
        tx = 0.0f - ny;
        ty = nx;
    }
    particle_Flight f = particle_Flight{ox * tx + oy * ty, ox * nx + oy * ny - d, vx * tx + vy * ty, vx * nx + vy * ny, 0u};
    if (solid && f.h < 0.0f) {
        f.h = 0.0f;
    }
    ulong x = random_word(key, 4u);
    ulong y = random_word(key, 5u);
    float gravity = particle_varied(real_of(p[particle_VARIATION]), particle_high24(x));
    float wind = particle_varied(real_of(p[particle_VARIATION + 1u]), particle_low24(x));
    float drag = particle_varied(real_of(p[particle_VARIATION + 2u]), particle_high24(y));
    float loss = particle_varied(real_of(p[particle_VARIATION + 3u]), particle_low24(y));
    float slip = particle_high24(random_word(key, 6u));
    ulong now = stamp - age;
    uint n = p[particle_COUNT];
    for (uint i = 0u, i_end = n; i < i_end; i++) {
        ulong until = stamp;
        if (i + 1u < n && word64(p, particle_STOPS + i + 1u, 215u + particle_STOPS + i + 1u) < stamp) {
            until = word64(p, particle_STOPS + i + 1u, 215u + particle_STOPS + i + 1u);
        }
        if (now < stamp && until > now) {
            float dt = float(until - now) * 1e-09f;
            uint at = particle_FIELDS + i * particle_FIELD_WORDS;
            float ax = real_of(p[at]) * gravity + real_of(p[at + 2u]) * wind;
            float ay = real_of(p[at + 1u]) * gravity + real_of(p[at + 3u]) * wind;
            float k = real_of(p[at + 4u]) * drag;
            if (solid) {
                float friction = num_clamp01(real_of(p[at + 6u]) * particle_varied(real_of(p[at + 7u]), slip));
                float bounce = 1.0f - num_clamp01(real_of(p[at + 5u]) * loss);
                f = particle_collide(f, tx * ax + ty * ay, nx * ax + ny * ay, k, 1.0f - friction, bounce, dt);
            } else {
                f = particle_advance(f, tx * ax + ty * ay, nx * ax + ny * ay, k, dt);
            }
            now = until;
        }
    }
    if (solid) {
        float radius = size * 0.5f;
        float gap = num_max(0.0f, f.h - radius);
        f.h = radius + gap;
        float tail = f.vh * real_of(p[particle_STREAK]);
        if (tail > gap) {
            f.vx = f.vx * (gap / tail);
            f.vh = f.vh * (gap / tail);
        }
    }
    out[out0] = word_of(tx * f.x + nx * (f.h + d));
    out[out0 + 1u] = word_of(ty * f.x + ny * (f.h + d));
    out[out0 + particle_VELOCITY] = word_of(tx * f.vx + nx * f.vh);
    out[out0 + particle_VELOCITY + 1u] = word_of(ty * f.vx + ny * f.vh);
}

template <typename P_>
static float particle_at4(P_ p, uint a, uint b, float u) {
    float x = real_of(p[a]);
    return x + (real_of(p[b]) - x) * u;
}

template <typename P_, typename OUT_>
static bool particle_sample(P_ p, ulong index, ulong t, uint slot, OUT_ out) {
    ulong birth = 0u;
    ulong burst = word64(p, particle_BURST, 215u + particle_BURST);
    if (index >= burst) {
        ulong n = index - burst + 1u;
        ulong rate = word64(p, particle_RATE, 215u + particle_RATE);
        birth = (n / rate) * particle_SECOND + ((n % rate) * particle_SECOND) / rate;
    }
    ulong age = t - birth;
    ulong key = random_word(word64(p, particle_SEED, 215u + particle_SEED), index);
    ulong life = word64(p, particle_LIFE, 215u + particle_LIFE) - particle_mulHigh(key, word64(p, particle_SHORTEN, 215u + particle_SHORTEN));
    if (age >= life) {
        return false;
    }
    float u = float(age) / float(life);
    float ageS = float(age) * 1e-09f;
    float birthS = float(birth) * 1e-09f;
    float3 o = particle_offset((p[particle_SHAPE]), vec_load(p, particle_EXTENT), key);
    float ox = real_of(p[particle_ORIGIN]) + real_of(p[particle_DRIFT]) * birthS + o.x;
    float oy = real_of(p[particle_ORIGIN + 1u]) + real_of(p[particle_DRIFT + 1u]) * birthS + o.y;
    float oz = real_of(p[particle_ORIGIN + 2u]) + real_of(p[particle_DRIFT + 2u]) * birthS + o.z;
    float3 v0 = particle_launch(p, key);
    particle_Motion m = particle_integrals(ageS, real_of(p[particle_DRAG]));
    float3 g = vec_load(p, particle_GRAVITY);
    float size = particle_curveAt(p, particle_SIZE, u);
    uint at = particle_CLOUD_HEAD + slot * particle_ITEM;
    out[at] = word_of(ox + v0.x * m.a + g.x * m.b);
    out[at + 1u] = word_of(oy + v0.y * m.a + g.y * m.b);
    out[at + 2u] = word_of(oz + v0.z * m.a + g.z * m.b);
    out[at + particle_RADIUS] = word_of(size * 0.5f);
    out[at + particle_ID] = uint(index);
    out[at + particle_VELOCITY] = word_of(v0.x * m.decay + g.x * m.a);
    out[at + particle_VELOCITY + 1u] = word_of(v0.y * m.decay + g.y * m.a);
    out[at + particle_VELOCITY + 2u] = word_of(v0.z * m.decay + g.z * m.a);
    if (p[particle_COUNT] > 0u) {
        particle_fly(p, word64(p, particle_START, 215u + particle_START) + t, age, key, ox, oy, v0.x, v0.y, size, at, out);
    }
    out[at + particle_TURN] = word_of(particle_curveAt(p, particle_ROTATION, u));
    uint from = particle_TINT;
    uint to = particle_TINT + 4u;
    float place = real_of(p[particle_TINT + 12u]);
    float k = 0.0f;
    if (u < place) {
        k = u / place;
    } else {
        from = particle_TINT + 4u;
        to = particle_TINT + 8u;
        k = (u - place) / (1.0f - place);
    }
    float alpha = particle_at4(p, from + 3u, to + 3u, k) * particle_curveAt(p, particle_OPACITY, u);
    for (uint c = 0u; c < 3u; c++) {
        out[at + particle_INK + c] = word_of(particle_at4(p, from + c, to + c, k) * alpha);
    }
    out[at + particle_INK + 3u] = word_of(alpha);
    out[at + particle_AGE_S] = word_of(ageS);
    out[at + particle_LIFE_S] = word_of(float(life) * 1e-09f);
    return true;
}

template <typename P_, typename OUT_>
static void particle_k_every(P_ p, OUT_ out, uint index_) {
    uint at_ = index_;
    uint i = at_;
    if (!particle_sample(p, word64(p, particle_FIRST, 215u + particle_FIRST) + i, word64(p, particle_ELAPSED, 215u + particle_ELAPSED), i, out)) {
        out[particle_CLOUD_HEAD + i * particle_ITEM + particle_LIFE_S] = 0u;
    }
}

template <typename C_>
static float stagepaint_coverAll(C_ c, float x, float y) {
    float a = 1.0f;
    float left = x;
    float over = y;
    float right = x + 1.0f;
    float under = y + 1.0f;
    float px = x + 0.5f;
    float py = y + 0.5f;
    for (uint k = 0u, k_end = c[0u]; k < k_end; k++) {
        uint at = 1u;
        if (k > 0u) {
            at = 2u + k * 5u;
        }
        float x0 = real_of(c[at]);
        float y0 = real_of(c[at + 1u]);
        float x1 = real_of(c[at + 2u]);
        float y1 = real_of(c[at + 3u]);
        if (x >= x1 || y >= y1 || x + 1.0f <= x0 || y + 1.0f <= y0) {
            return 0.0f;
        }
        float r = real_of(c[at + 4u]);
        if ((r > 0.01f && (px < x0 + r || px > x1 - r)) && (py < y0 + r || py > y1 - r)) {
            float dx = num_max(x0 + r - px, px - x1 + r);
            float dy = num_max(y0 + r - py, py - y1 + r);
            a = num_min(a, num_clamp(0.5f - sqrt(dx * dx + dy * dy) + r, 0.0f, 1.0f));
        } else {
            left = num_max(left, x0);
            over = num_max(over, y0);
            right = num_min(right, x1);
            under = num_min(under, y1);
        }
    }
    if (left >= right || over >= under) {
        return 0.0f;
    }
    a = a * (right - left) * (under - over);
    if (c[0u] == 0u) {
        return a;
    }
    float f = real_of(c[6u]);
    if (f > 0.0f) {
        a = a * num_clamp(num_min(py - real_of(c[2u]), real_of(c[4u]) - py) / f, 0.0f, 1.0f);
    }
    return a;
}

template <typename C_>
static float stagepaint_cover(C_ c, float x, float y) {
    if (c[0u] != 1u) {
        return stagepaint_coverAll(c, x, y);
    }
    float x0 = real_of(c[1u]);
    float y0 = real_of(c[2u]);
    float x1 = real_of(c[3u]);
    float y1 = real_of(c[4u]);
    if (x >= x1 || y >= y1 || x + 1.0f <= x0 || y + 1.0f <= y0) {
        return 0.0f;
    }
    float r = real_of(c[5u]);
    float a = 1.0f;
    float px = x + 0.5f;
    float py = y + 0.5f;
    if ((r > 0.01f && (px < x0 + r || px > x1 - r)) && (py < y0 + r || py > y1 - r)) {
        float dx = num_max(x0 + r - px, px - x1 + r);
        float dy = num_max(y0 + r - py, py - y1 + r);
        a = num_clamp(0.5f - sqrt(dx * dx + dy * dy) + r, 0.0f, 1.0f);
    } else {
        a = (num_min(x + 1.0f, x1) - num_max(x, x0)) * (num_min(y + 1.0f, y1) - num_max(y, y0));
    }
    float f = real_of(c[6u]);
    if (f > 0.0f) {
        a = a * num_clamp(num_min(py - y0, y1 - py) / f, 0.0f, 1.0f);
    }
    return a;
}

// ---- Painting: stagepaint.dots ----
// Adapted from Bloodshot's src/mac/shaders/particle.metal.inc. Each sprite is one box, and
// the GPU blends them in the order of the list. They start on an empty layer, which
// native/mac/gpu_sprite.m lays over the canvas: the light in rgb, and in w how much of the
// canvas shows through, or the sum of all alphas when light adds up.

// The middle of the round end is at base + part, so that far from the corner of the canvas
// no digits are lost. The tail goes back along `axis`.
struct SpriteDot { float2 base, part; float4 ink; float2 axis; float r, tail; };
struct SpriteView { float2 size; uint additive, spare; };
struct SpriteBox {
    float4 position [[position]];
    float2 base [[flat]], part [[flat]], axis [[flat]], reach [[flat]];
    float4 ink [[flat]];
};

vertex SpriteBox spriteBox(uint v [[vertex_id]], uint i [[instance_id]], device const SpriteDot *dots [[buffer(0)]], constant SpriteView &view [[buffer(1)]]) {
    SpriteDot d = dots[i];
    float pad = d.r + 0.5f;
    float2 at;
    if (!(d.r > 0.f)) at = float2(0.f);
    else if (d.tail > 0.f && max(pad, d.tail) < 4096.f && all(abs(d.base) < 16384.f)) {
        // A bit wider, because corners go to the nearest 256th of a pixel.
        float2 q = float2(v & 1 ? pad + 0.1f : -d.tail - pad - 0.1f, v & 2 ? pad + 0.1f : -pad - 0.1f);
        at = d.base + (d.part + d.axis * q.x + float2(-d.axis.y, d.axis.x) * q.y);
    } else {
        float2 end = d.part - d.axis * d.tail;
        float2 low = d.base + floor(min(d.part, end) - pad), high = d.base + ceil(max(d.part, end) + pad);
        at = clamp(select(low, high, bool2(v & 1, v & 2)), float2(0.f), view.size);
    }
    return {float4(at.x * 2.f / view.size.x - 1.f, 1.f - at.y * 2.f / view.size.y, 0.f, 1.f), d.base, d.part, d.axis, float2(pad, d.tail), d.ink};
}

fragment float4 spriteInk(SpriteBox in [[stage_in]], float4 under [[color(0)]], constant SpriteView &view [[buffer(1)]], device uint *clip [[buffer(2)]]) {
    float2 pixel = floor(in.position.xy), d = (pixel - in.base) + (0.5f - in.part);
    float along = dot(d, in.axis);
    along -= clamp(along, -in.reach.y, 0.f);
    float across = d.y * in.axis.x - d.x * in.axis.y;
    float f = min(in.reach.x - sqrt(along * along + across * across), 1.f);
    if (!(f > 0.f)) return under;
    if (clip[0] > 0) f *= stagepaint_cover(clip, pixel.x, pixel.y);
    if (view.additive) return under + in.ink * f;
    float keep = 1.f - in.ink.w * f;
    return float4(under.rgb * keep + in.ink.rgb * f, under.w * keep);
}

// Composite only the scissored part of the render target. In ordinary mode
// layer.w is transmittance. For additive light it is the sum of coverages.
kernel void spriteOverlay(texture2d<float, access::read> layer [[texture(0)]], device float *c [[buffer(0)]],
                          constant uint *args [[buffer(1)]], uint2 offset [[thread_position_in_grid]]) {
    uint2 xy = offset + uint2(args[0], args[1]);
    float4 ink = layer.read(xy);
    float keep = args[4] ? 1.f : ink.w;
    device float *p = c + 8 + (xy.y * args[2] + xy.x) * args[3];
    for (uint i = 0; i < 3; i++) p[i] = p[i] * keep + ink[i];
    if (args[3] == 4) p[3] = min(p[3] * keep + (args[4] ? ink.w : 1.f - ink.w), 1.f);
}

// kernel every: p=buffer out=buffer
kernel void every(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    particle_k_every(buffer0, buffer1, index_);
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
