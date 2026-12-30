// Made by solve.py from solve_core.metal, solve_paint_core.metal and the
// packages below. Do not edit: change those and run it again.
// from da0afae252da76752b22344826cb6603df1eb3ad: fluid num solve stagepaint vec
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
far_call static float stagepaint_cover(C_ c, float x, float y) {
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

template <typename C_, typename CLIP_, typename LIFT_>
static void stagepaint_k_stageBox(C_ c, CLIP_ clip, LIFT_ lift, uint how, bool squircle, uint wide, uint left, uint y, uint step, float x0, float y0, float x1, float y1, float cx, float cy, float innerW, float innerH, float r, float bw, float fr, float fg, float fb, float fa, float br, float bg, float bb, float ba, uint index_) {
    float row = float(y);
    float qy = num_abs(row + 0.5f - cy) - innerH;
    float tall = num_min(row + 1.0f, y1) - num_max(row, y0);
    float inner = num_max(num_min(row + 1.0f, y1 - bw) - num_max(row, y0 + bw), 0.0f);
    uint line = y * wide;
    bool sent = false;
    uint at_ = index_;
    uint i = (left) + (at_);
    float x = float(i);
    float qx = num_abs(x + 0.5f - cx) - innerW;
    float full = 0.0f;
    float inside = 0.0f;
    if ((r > 0.01f && qx > 0.0f) && qy > 0.0f) {
        float d = 0.0f;
        if (squircle) {
            float a = num_max(qx, qy);
            float t = num_min(qx, qy) / a * 64.0f;
            uint j = uint(t);
            float k = real_of(lift[j]);
            d = a * (k + (real_of(lift[j + 1u]) - k) * (t - float(j))) - r;
        } else {
            d = sqrt(qx * qx + qy * qy) - r;
        }
        full = num_clamp(0.5f - d, 0.0f, 1.0f);
        if (bw > 0.0f) {
            inside = num_clamp(0.5f - d - bw, 0.0f, 1.0f);
        } else {
            inside = full;
        }
    } else {
        full = (num_min(x + 1.0f, x1) - num_max(x, x0)) * tall;
        inside = num_max(num_min(x + 1.0f, x1 - bw) - num_max(x, x0 + bw), 0.0f) * inner;
    }
    if (full > 0.0f) {
        float ring = num_clamp(full - inside, 0.0f, 1.0f);
        float hold = full - ring * ba;
        float k = 1.0f;
        if (how == 1u) {
            k = stagepaint_cover(clip, x, row);
        }
        float a = (ba * ring + fa * hold) * k;
        if (a > 0.0f) {
            float keep = 1.0f - a;
            uint d = 8u + (line + i) * step;
            if (!sent) {
                c[d] = word_of(real_of(c[d]) * keep + (br * ring + fr * hold) * k);
                c[d + 1u] = word_of(real_of(c[d + 1u]) * keep + (bg * ring + fg * hold) * k);
                c[d + 2u] = word_of(real_of(c[d + 2u]) * keep + (bb * ring + fb * hold) * k);
                if (step == 4u) {
                    c[d + 3u] = word_of(real_of(c[d + 3u]) * keep + a);
                }
            }
        }
    }
}

template <typename T_>
static float stagepaint_tail(T_ t, float x) {
    if (x <= -4.0f) {
        return 1.0f;
    }
    if (x >= 4.0f) {
        return 0.0f;
    }
    float p = (x + 4.0f) * 64.0f;
    uint i = uint(p);
    float a = real_of(t[i]);
    return a + (real_of(t[i + 1u]) - a) * (p - float(i));
}

template <typename T_>
static float stagepaint_shadowAt(T_ t, float x, float y, float halfW, float halfH, float r, float sigma) {
    float s = num_max(sigma * 0.5f, 0.5f);
    float k = 1.0f / (1.41421356f * s);
    float ax = num_abs(x);
    float ay = num_abs(y);
    if (r <= 0.0f) {
        float gx = 1.0f - stagepaint_tail(t, (halfW - ax) * k) - stagepaint_tail(t, (halfW + ax) * k);
        float gy = 1.0f - stagepaint_tail(t, (halfH - ay) * k) - stagepaint_tail(t, (halfH + ay) * k);
        return num_clamp(gx * gy, 0.0f, 1.0f);
    }
    float qx = ax - halfW + r;
    float qy = ay - halfH + r;
    float ox = num_max(qx, 0.0f);
    float oy = num_max(qy, 0.0f);
    float d = sqrt(ox * ox + oy * oy) + num_min(num_max(qx, qy), 0.0f) - r;
    float base = stagepaint_tail(t, d * k);
    float turn = 0.0f;
    if (qx > 0.0f && qy > 0.0f) {
        turn = 1.0f;
    } else if (qy > 0.0f) {
        turn = num_clamp(0.5f + qx * (0.5f / s), 0.0f, 1.0f);
    } else if (qx > 0.0f) {
        turn = num_clamp(0.5f + qy * (0.5f / s), 0.0f, 1.0f);
    }
    if (turn <= 0.0f) {
        return base;
    }
    float more = 3.0f * s * s / (2.0f * num_max(r, 0.001f));
    float arc = 0.6666667f * base + 0.3333333f * stagepaint_tail(t, (d + more) * k);
    return base + (arc - base) * turn;
}

template <typename C_>
static void stagepaint_layPixels(C_ c, uint from, uint to, float r, float g, float b, float a) {
    if (from >= to) {
        return;
    }
    uint step = 3u;
    if (c[4u] == 4u) {
        step = 4u;
    }
    uint d = 8u + from * step;
    uint end = 8u + to * step;
    if (a >= 1.0f) {
        uint rb = word_of(r);
        uint gb = word_of(g);
        uint bb = word_of(b);
        while (d < end) {
            c[d] = rb;
            c[d + 1u] = gb;
            c[d + 2u] = bb;
            if (step == 4u) {
                c[d + 3u] = word_of(1.0f);
            }
            d = d + step;
        }
        return;
    }
    if (((!(a > 0.0f) && (r == 0.0f)) && (g == 0.0f)) && (b == 0.0f)) {
        return;
    }
    float keep = 1.0f - a;
    while (d < end) {
        c[d] = word_of(real_of(c[d]) * keep + r);
        c[d + 1u] = word_of(real_of(c[d + 1u]) * keep + g);
        c[d + 2u] = word_of(real_of(c[d + 2u]) * keep + b);
        if (step == 4u) {
            c[d + 3u] = word_of(real_of(c[d + 3u]) * keep + a);
        }
        d = d + step;
    }
}

template <typename C_, typename CLIP_, typename T_>
static void stagepaint_k_stageShadow(C_ c, CLIP_ clip, T_ t, uint how, uint wide, uint left, uint y, float cx, float cy, float halfW, float halfH, float r, float blur, float alpha, bool even, float band, uint flatLeft, uint flatRight, bool solid, uint hideLeft, uint hideRight, float hideTop, float hideBottom, uint index_) {
    float py = float(y) + 0.5f - cy;
    bool central = even && num_abs(py) < band;
    bool hidden = (solid && float(y) >= hideTop) && float(y) + 1.0f <= hideBottom;
    uint at_ = index_;
    uint i = (left) + (at_);
    if (!hidden || i < hideLeft || i >= hideRight) {
        bool across = ((((how == 2u) && even) && !central) && i >= flatLeft) && i < flatRight;
        float px = float(i) + 0.5f - cx;
        float sy = py;
        if (across) {
            px = 0.0f;
        }
        if (central) {
            sy = 0.0f;
        }
        float a = stagepaint_shadowAt(t, px, sy, halfW, halfH, r, blur) * alpha;
        if (how == 1u) {
            a = a * stagepaint_cover(clip, float(i), float(y));
        }
        if (across || a > 0.0005f) {
            uint at1 = y * wide + i;
            stagepaint_layPixels(c, at1, at1 + 1u, 0.0f, 0.0f, 0.0f, a);
        }
    }
}

static float stagepaint_edgeDistance(float x, float y, float halfW, float halfH, float r) {
    float qx = num_abs(x) - halfW + r;
    float qy = num_abs(y) - halfH + r;
    float ox = num_max(qx, 0.0f);
    float oy = num_max(qy, 0.0f);
    return sqrt(ox * ox + oy * oy) + num_min(num_max(qx, qy), 0.0f) - r;
}

template <typename C_, typename CLIP_>
static void stagepaint_k_stageGradient(C_ c, CLIP_ clip, uint how, uint wide, uint left, uint y, bool upright, float x0, float y0, float w, float h, float r, float bw, float rim, float scale, float r0, float g0, float b0, float a0, float r1, float g1, float b1, float a1, uint index_) {
    float row = float(y);
    float tall = num_min(row + 1.0f, y0 + h) - num_max(row, y0);
    uint at_ = index_;
    uint i = (left) + (at_);
    float x = float(i);
    float u = 0.0f;
    if (upright) {
        u = num_clamp((row + 0.5f - y0) / num_max(h, scale), 0.0f, 1.0f);
    } else {
        u = num_clamp((x + 0.5f - x0) / num_max(w, scale), 0.0f, 1.0f);
    }
    float full = (num_min(x + 1.0f, x0 + w) - num_max(x, x0)) * tall;
    float ring = 0.0f;
    if (r > 0.01f || bw > 0.0f) {
        float d = stagepaint_edgeDistance(x + 0.5f - x0 - w * 0.5f, row + 0.5f - y0 - h * 0.5f, w * 0.5f, h * 0.5f, r);
        if (r > 0.01f) {
            full = num_clamp(0.5f - d, 0.0f, 1.0f);
        }
        if (bw > 0.0f && rim > 0.001f) {
            ring = num_clamp(rim * (full - num_clamp(0.5f - d - bw, 0.0f, 1.0f)), 0.0f, 1.0f);
        }
    }
    float k = 1.0f;
    if (how == 1u) {
        k = stagepaint_cover(clip, x, row);
    }
    float hold = num_max(full - ring, 0.0f) * k;
    ring = ring * k;
    uint at1 = y * wide + i;
    stagepaint_layPixels(c, at1, at1 + 1u, ring + (r0 + (r1 - r0) * u) * hold, ring + (g0 + (g1 - g0) * u) * hold, ring + (b0 + (b1 - b0) * u) * hold, ring + (a0 + (a1 - a0) * u) * hold);
}

template <typename C_, typename CLIP_, typename TABLE_>
static void stagepaint_k_stageGlow(C_ c, CLIP_ clip, TABLE_ table, uint how, uint wide, uint left, uint y, float cx, float cy, float halfW, float halfH, float r, float g, float b, float a, uint index_) {
    float uy = (float(y) + 0.5f - cy) / halfH;
    uint at_ = index_;
    uint i = (left) + (at_);
    float ux = (float(i) + 0.5f - cx) / halfW;
    float d2 = ux * ux + uy * uy;
    if (d2 < 1.0f) {
        float p = d2 * 1024.0f;
        uint j = uint(p);
        float f = real_of(table[j]) + (real_of(table[j + 1u]) - real_of(table[j])) * (p - float(j));
        if (how == 1u) {
            f = f * stagepaint_cover(clip, float(i), float(y));
        }
        if (a * f > 0.0005f) {
            stagepaint_layPixels(c, y * wide + i, y * wide + i + 1u, r * f, g * f, b * f, a * f);
        }
    }
}

template <typename C_, typename CLIP_, typename W_, typename T_>
static void stagepaint_k_stagePour(C_ c, CLIP_ clip, W_ w, T_ t, uint how, uint x, uint y, uint j, uint step, float r, float g, float b, float alpha, uint index_) {
    uint at_ = index_;
    uint i = at_;
    uint from = 8u + (j * w[0u] + i) * 4u + 3u;
    uint o = 8u + ((y + j) * c[0u] + x + i) * step;
    if (w[from] != 0u) {
        float p = num_min(real_of(w[from]), 1.0f) * 64.0f;
        uint q = uint(p);
        float a = real_of(t[q]);
        a = (a + (real_of(t[q + 1u]) - a) * (p - float(q))) * alpha;
        if (how == 1u) {
            a = a * stagepaint_cover(clip, float(x + i), float(y + j));
        }
        float keep = 1.0f - a;
        c[o] = word_of(real_of(c[o]) * keep + r * a);
        c[o + 1u] = word_of(real_of(c[o + 1u]) * keep + g * a);
        c[o + 2u] = word_of(real_of(c[o + 2u]) * keep + b * a);
        if (step == 4u) {
            c[o + 3u] = word_of(real_of(c[o + 3u]) * keep + a);
        }
    }
}

template <typename C_, typename CLIP_, typename W_>
static void stagepaint_k_stageOver(C_ c, CLIP_ clip, W_ w, uint how, uint x, uint y, uint j, uint step, float alpha, uint index_) {
    uint at_ = index_;
    uint i = at_;
    uint from = 8u + (j * w[0u] + i) * 4u;
    uint o = 8u + ((y + j) * c[0u] + x + i) * step;
    if (w[from + 3u] != 0u) {
        float k = alpha;
        if (how == 1u) {
            k = k * stagepaint_cover(clip, float(x + i), float(y + j));
        }
        float a = real_of(w[from + 3u]) * k;
        float keep = 1.0f - a;
        c[o] = word_of(real_of(c[o]) * keep + real_of(w[from]) * k);
        c[o + 1u] = word_of(real_of(c[o + 1u]) * keep + real_of(w[from + 1u]) * k);
        c[o + 2u] = word_of(real_of(c[o + 2u]) * keep + real_of(w[from + 2u]) * k);
        if (step == 4u) {
            c[o + 3u] = word_of(real_of(c[o + 3u]) * keep + a);
        }
    }
}

// Drawing: the canvas, the shutter, shapes, text and the bytes of a frame. For packages/gpupaint.
// Canvases come with their header, so pixels begin at word 8, which is the third float4.

static bool4 paint_wild(uint4 bits) { return (bits & 0x7F800000u) == 0x7F800000u; }

// ---- The shutter, for canvas.gather and film.polish ----

// Four channels of sum += c * weight. One that is infinite or not a number adds nothing and
// counts in the register `place`.
// @kernel gather: sum=buffer c=buffer words=whole weight=real place=whole
static void paint_gather(device uint *sum, device uint *c, device uint *held_, uint words, float weight, uint place, uint index_) {
    uint at = 8 + index_ * 4;
    uint4 bits = ((device uint4 *)c)[2 + index_];
    bool4 real = uint4(at, at + 1, at + 2, at + 3) < words, drop = paint_wild(bits);
    device float4 &to = ((device float4 *)sum)[2 + index_];
    to += select(as_type<float4>(bits), float4(0.f), drop || !real) * weight;
    if (any(drop && real)) atomic_fetch_add_explicit((device atomic_uint *)(held_ + place), popcount(uint(dot(float4(drop && real), float4(1.f, 2.f, 4.f, 8.f)))), memory_order_relaxed);
}

// The register becomes 1 when two canvases differ in four channels, as numbers with their bits.
// @kernel differ: a=buffer b=buffer words=whole place=whole
static void paint_differ(device uint *a, device uint *b, device uint *held_, uint words, uint place, uint index_) {
    uint at = 8 + index_ * 4;
    bool4 real = uint4(at, at + 1, at + 2, at + 3) < words;
    if (any((((device uint4 *)a)[2 + index_] != ((device uint4 *)b)[2 + index_]) && real)) atomic_store_explicit((device atomic_uint *)(held_ + place), 1u, memory_order_relaxed);
}

// The colors of a plate for the finish of a film, and back.
// @kernel undress: plate=buffer c=buffer
static void paint_undress(device uint *plate, device uint *c, uint index_) { ((device packed_uint3 *)(c + 8))[index_] = ((device uint4 *)plate)[2 + index_].xyz; }
// @kernel dress: plate=buffer c=buffer
static void paint_dress(device uint *plate, device uint *c, uint index_) { *(device packed_uint3 *)((device uint4 *)plate + 2 + index_) = ((device packed_uint3 *)(c + 8))[index_]; }

// ---- Movie bytes. native/frame.c and Bloodshot's src/mac/shaders/canvas_film.metal.inc ----
// table is the CPU's sRGB curve sampled at squared distances. The layout numbers
// follow encode.Layout. Write the final bytes directly, including a partial last word.
static float paint_coded(device float *table, float x) {
    if (!(x > 0.f)) return 0.f;
    if (x >= 1.f) return 1.f;
    if (x <= 0.0031308f) return x * 12.92f;
    float u = sqrt(x) * 4096.f;
    uint i = uint(u);
    return table[i] + (table[i + 1] - table[i]) * (u - float(i));
}

static uint paint_pcg(uint v) {
    uint s = v * 747796405u + 2891336453u;
    uint w = ((s >> ((s >> 28) + 4)) ^ s) * 277803737u;
    return (w >> 22) ^ w;
}

static float paint_noise(uint x, uint y, uint channel, uint plain) {
    if (plain) return 0.5f;
    return float(paint_pcg(paint_pcg(paint_pcg(x) + y) + channel) >> 8) * (1.f / 16777216.f);
}

struct PaintYcc { float y, b, r; };

static PaintYcc paint_ycc(float r, float g, float b) {
    float y = 0.2126f * r + 0.7152f * g + 0.0722f * b;
    return PaintYcc{y, (b - y) * (1.f / 1.8556f), (r - y) * (1.f / 1.5748f)};
}

// RGB16, AYUV16, BGRA8 and RGBA16. Only the two alpha layouts want straight color.
// @kernel filmPixels: c=floats table=floats out=buffer width=whole channels=whole kind=whole plain=whole
static void paint_pixels(device float *c, device float *table, device uint *out, uint width, uint channels, uint kind, uint plain, uint index_) {
    device float *p = c + 8 + index_ * channels;
    float alpha = channels == 4 ? clamp(p[3], 0.f, 1.f) : 1.f;
    float k = (kind != 3 && kind != 5) || alpha == 1.f ? 1.f : alpha * 65535.f >= 0.5f ? 1.f / alpha : 0.f;
    float rgb[3];
    for (uint j = 0; j < 3; j++) rgb[j] = paint_coded(table, p[j] * k);
    if (kind == 4) {
        float n = paint_noise(index_ % width, index_ / width, 0, plain);
        uint pixel = 0xff000000u;
        for (uint j = 0; j < 3; j++) {
            float v = rgb[j] * 255.f, nearest = round(v);
            uint code = uint(abs(v - nearest) < 0.0625f ? nearest : floor(v + n));
            pixel |= code << (16 - 8 * j);
        }
        out[index_] = pixel;
    } else {
        device ushort *to = (device ushort *)out + index_ * (kind == 0 ? 3 : 4);
        if (kind == 3) {
            PaintYcc v = paint_ycc(rgb[0], rgb[1], rgb[2]);
            to[0] = ushort(alpha * 65535.f + 0.5f);
            to[1] = ushort((16.f + 219.f * v.y) * 256.f + 0.5f);
            to[2] = ushort((128.f + 224.f * v.b) * 256.f + 0.5f);
            to[3] = ushort((128.f + 224.f * v.r) * 256.f + 0.5f);
        } else {
            for (uint j = 0; j < 3; j++) to[j] = ushort(rgb[j] * 65535.f + 0.5f);
            if (kind == 5) to[3] = ushort(alpha * 65535.f + 0.5f);
        }
    }
}

static PaintYcc paint_sample(device float *p, device float *table) {
    return paint_ycc(paint_coded(table, p[0]), paint_coded(table, p[1]), paint_coded(table, p[2]));
}

static void paint_store(device uint *out, uint at, float value, bool deep) {
    if (deep) ((device ushort *)out)[at] = ushort(uint(value) << 6);
    else ((device uchar *)out)[at] = uchar(value);
}

// One thread owns a 2 by 2 block, with chroma centered on the left column.
// @kernel film420: c=floats table=floats out=buffer width=whole height=whole channels=whole kind=whole plain=whole
static void paint_420(device float *c, device float *table, device uint *out, uint width, uint height, uint channels, uint kind, uint plain, uint index_) {
    uint x = (index_ * 2) % width, y = (index_ * 2 / width) * 2;
    bool deep = kind == 2;
    float scale = deep ? 4.f : 1.f;
    float cb = 0.f, cr = 0.f;
    for (uint j = 0; j < 2; j++) {
        uint at = (y + j) * width + x;
        PaintYcc side = paint_sample(c + 8 + (x ? at - 1 : at) * channels, table);
        cb += 0.125f * side.b;
        cr += 0.125f * side.r;
        for (uint i = 0; i < 2; i++) {
            PaintYcc v = paint_sample(c + 8 + (at + i) * channels, table);
            float k = i ? 0.125f : 0.25f;
            cb += k * v.b;
            cr += k * v.r;
            float code = floor((16.f + 219.f * v.y) * scale + paint_noise(x + i, y + j, 0, plain));
            paint_store(out, at + i, min(code, 235.f * scale), deep);
        }
    }
    uint at = width * height + index_ * 2;
    float b = floor((128.f + 224.f * cb) * scale + paint_noise(x, y, 1, plain));
    float r = floor((128.f + 224.f * cr) * scale + paint_noise(x, y, 2, plain));
    paint_store(out, at, clamp(b, 16.f * scale, 240.f * scale), deep);
    paint_store(out, at + 1, clamp(r, 16.f * scale, 240.f * scale), deep);
}

// ---- Ordered fills, shapes, glyphs and stage ink. See native/mac/paint.h. ----
// No two threads write the same pixel. Only one thread needs its original
// value, even if a dozen glyphs or translucent panels overlap there.
struct PaintRun {
    uint first, stop;
    float r, g, b, a, keep;
};

static void paint_pixel(device float *c, device const uint *list, uint base, uint pixels, uint channels, uint tiles, uint index_) {
    uint i = base + index_;
    if (i >= pixels) return;
    uint tile = index_ / 32;
    uint from = list[tile], to = list[tile + 1];
    if (from == to) return;
    device const PaintRun *runs = (device const PaintRun *)(list + list[tiles]);
    device float *p = c + 8 + i * channels;
    // A solid first fill can be the first write to an uncleared canvas.
    // The run might cover only a few of the pixels assigned to this tile.
    PaintRun first = runs[list[from]];
    float r, g, b, a;
    if (first.keep == 0.f && i >= first.first && i < first.stop) {
        r = first.r;
        g = first.g;
        b = first.b;
        a = first.a;
        from++;
    } else {
        r = p[0];
        g = p[1];
        b = p[2];
        a = channels == 4 ? p[3] : 0.f;
    }
    for (uint j = from; j < to; j++) {
        PaintRun ink = runs[list[j]];
        if (i < ink.first || i >= ink.stop) continue;
        if (ink.keep == 0.f) {
            r = ink.r;
            g = ink.g;
            b = ink.b;
            a = ink.a;
        } else {
            r = r * ink.keep + ink.r;
            g = g * ink.keep + ink.g;
            b = b * ink.keep + ink.b;
            a = a * ink.keep + ink.a;
        }
    }
    p[0] = r;
    p[1] = g;
    p[2] = b;
    if (channels == 4) p[3] = a;
}

kernel void paintSpans(device float *c [[buffer(0)]], device const uint *list [[buffer(1)]],
                       constant uint *args [[buffer(2)]], uint index_ [[thread_position_in_grid]]) {
    paint_pixel(c, list, args[0], args[1], args[2], args[3], index_);
}

// A PNG scanline starts with a filter byte. Pack in linear order while
// the canvas is still resident. The second word in a bucket is the first
// representable float that rounds to the next sRGB code.
// @kernel stillRgb: c=floats table=buffer out=buffer width=whole
static void paint_still(device float *c, device uint *table, device uint *out, uint width, uint index_) {
    uint y = index_ / width;
    device uchar *row = (device uchar *)out + y + index_ * 3;
    if (index_ == y * width) row[0] = 0;
    for (uint j = 0; j < 3; j++) {
        float x = clamp(c[8 + 3 * index_ + j], 0.f, 1.f);
        uint bucket = uint(x * 4096.f) * 2;
        row[j + 1] = uchar(table[bucket] + uint(x >= as_type<float>(table[bucket + 1])));
    }
}

// kernel stageBox: c=buffer clip=buffer lift=buffer how=whole squircle=flag wide=whole left=whole step=whole x0=real y0=real x1=real y1=real cx=real cy=real innerW=real innerH=real r=real bw=real fr=real fg=real fb=real fa=real br=real bg=real bb=real ba=real first=whole per=whole size=whole base=whole
kernel void stageBox(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    stagepaint_k_stageBox(buffer0, buffer1, buffer2, words_[0], words_[1] != 0u, words_[2], words_[3], (words_[23] + index_ / words_[24]), words_[4], real_of(words_[5]), real_of(words_[6]), real_of(words_[7]), real_of(words_[8]), real_of(words_[9]), real_of(words_[10]), real_of(words_[11]), real_of(words_[12]), real_of(words_[13]), real_of(words_[14]), real_of(words_[15]), real_of(words_[16]), real_of(words_[17]), real_of(words_[18]), real_of(words_[19]), real_of(words_[20]), real_of(words_[21]), real_of(words_[22]), index_ % words_[24]);
}

// kernel stageShadow: c=buffer clip=buffer t=buffer how=whole wide=whole left=whole cx=real cy=real halfW=real halfH=real r=real blur=real alpha=real even=flag band=real flatLeft=whole flatRight=whole solid=flag hideLeft=whole hideRight=whole hideTop=real hideBottom=real first=whole per=whole size=whole base=whole
kernel void stageShadow(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    stagepaint_k_stageShadow(buffer0, buffer1, buffer2, words_[0], words_[1], words_[2], (words_[19] + index_ / words_[20]), real_of(words_[3]), real_of(words_[4]), real_of(words_[5]), real_of(words_[6]), real_of(words_[7]), real_of(words_[8]), real_of(words_[9]), words_[10] != 0u, real_of(words_[11]), words_[12], words_[13], words_[14] != 0u, words_[15], words_[16], real_of(words_[17]), real_of(words_[18]), index_ % words_[20]);
}

// kernel stageGradient: c=buffer clip=buffer how=whole wide=whole left=whole upright=flag x0=real y0=real w=real h=real r=real bw=real rim=real scale=real r0=real g0=real b0=real a0=real r1=real g1=real b1=real a1=real first=whole per=whole size=whole base=whole
kernel void stageGradient(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    stagepaint_k_stageGradient(buffer0, buffer1, words_[0], words_[1], words_[2], (words_[20] + index_ / words_[21]), words_[3] != 0u, real_of(words_[4]), real_of(words_[5]), real_of(words_[6]), real_of(words_[7]), real_of(words_[8]), real_of(words_[9]), real_of(words_[10]), real_of(words_[11]), real_of(words_[12]), real_of(words_[13]), real_of(words_[14]), real_of(words_[15]), real_of(words_[16]), real_of(words_[17]), real_of(words_[18]), real_of(words_[19]), index_ % words_[21]);
}

// kernel stageGlow: c=buffer clip=buffer table=buffer how=whole wide=whole left=whole cx=real cy=real halfW=real halfH=real r=real g=real b=real a=real first=whole per=whole size=whole base=whole
kernel void stageGlow(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    stagepaint_k_stageGlow(buffer0, buffer1, buffer2, words_[0], words_[1], words_[2], (words_[11] + index_ / words_[12]), real_of(words_[3]), real_of(words_[4]), real_of(words_[5]), real_of(words_[6]), real_of(words_[7]), real_of(words_[8]), real_of(words_[9]), real_of(words_[10]), index_ % words_[12]);
}

// kernel stagePour: c=buffer clip=buffer w=buffer t=buffer how=whole x=whole y=whole step=whole r=real g=real b=real alpha=real first=whole per=whole size=whole base=whole
kernel void stagePour(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], device uint *buffer3 [[buffer(3)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    stagepaint_k_stagePour(buffer0, buffer1, buffer2, buffer3, words_[0], words_[1], words_[2], (words_[8] + index_ / words_[9]), words_[3], real_of(words_[4]), real_of(words_[5]), real_of(words_[6]), real_of(words_[7]), index_ % words_[9]);
}

// kernel stageOver: c=buffer clip=buffer w=buffer how=whole x=whole y=whole step=whole alpha=real first=whole per=whole size=whole base=whole
kernel void stageOver(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    stagepaint_k_stageOver(buffer0, buffer1, buffer2, words_[0], words_[1], words_[2], (words_[5] + index_ / words_[6]), words_[3], real_of(words_[4]), index_ % words_[6]);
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

// kernel gather: sum=buffer c=buffer words=whole weight=real place=whole
kernel void gather(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    paint_gather(buffer0, buffer1, held_, words_[0], real_of(words_[1]), words_[2], index_);
}

// kernel differ: a=buffer b=buffer words=whole place=whole
kernel void differ(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    paint_differ(buffer0, buffer1, held_, words_[0], words_[1], index_);
}

// kernel undress: plate=buffer c=buffer
kernel void undress(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    paint_undress(buffer0, buffer1, index_);
}

// kernel dress: plate=buffer c=buffer
kernel void dress(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    paint_dress(buffer0, buffer1, index_);
}

// kernel filmPixels: c=buffer table=buffer out=buffer width=whole channels=whole kind=whole plain=whole
kernel void filmPixels(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    paint_pixels((device float *)buffer0, (device float *)buffer1, buffer2, words_[0], words_[1], words_[2], words_[3], index_);
}

// kernel film420: c=buffer table=buffer out=buffer width=whole height=whole channels=whole kind=whole plain=whole
kernel void film420(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    paint_420((device float *)buffer0, (device float *)buffer1, buffer2, words_[0], words_[1], words_[2], words_[3], words_[4], index_);
}

// kernel stillRgb: c=buffer table=buffer out=buffer width=whole
kernel void stillRgb(device uint *buffer0 [[buffer(0)]], device uint *buffer1 [[buffer(1)]], device uint *buffer2 [[buffer(2)]], constant uint *words_ [[buffer(29)]], device uint *held_ [[buffer(30)]], uint index_ [[thread_position_in_grid]], uint total_ [[threads_per_grid]]) {
    if (words_[63] && held_[words_[63] - 1u]) return;
    paint_still((device float *)buffer0, buffer1, buffer2, words_[0], index_);
}
