// The sand, snow, mud and jelly of packages/mpm: what works in another way on the GPU than
// in the package. A node collects from the particles around it, which lie in a list for
// each cell, sorted by their number. So the same world always gives the same words.
//
// A particle belongs to the cell of the first of its 27 nodes. The list has a start for each
// cell and one more, a spare word and then the particles.

// What a particle brings to its nodes: its place in cells from the corner, its mass, its
// momentum, and the columns of the matrix `a` of mpm.scatter.
constant uint SEND = 16;

static bool mesh_finite(float x) { return fluid_finite(x); }

// Strains are small, and they pass through these once a substep.
#define num_log mpm_log
#define num_exp mpm_exp
#define num_pow mpm_pow
static float mpm_log(float x) { return precise::log(x); }
static float mpm_exp(float x) { return precise::exp(x); }
static float mpm_pow(float a, float y) { return y == 0.f ? 1.f : a <= 0.f ? 0.f : precise::pow(a, y); }

static void mpm_send(device uint *w, device uint *to, device uint *list, device uint *cells, uint index_, float3 at, float4 load, float3 x, float3 y, float3 z);

// The same as in the package, without its loops. With them, Metal 32023.928 for an M4 Pro
// loses the last row that the next mpmsvd.join writes.
template <typename S_> static void mpmsvd_even(S_ s, uint frame, float x, float y, float z, uint to) {
    float3 size = float3(x, y, z), r0 = vec_load(s, frame), r1 = vec_load(s, frame + 3), r2 = vec_load(s, frame + 6);
    float3 a = r0 * size, b = r1 * size, c = r2 * size;
    vec_store(s, to, float3(dot(a, r0), dot(a, r1), dot(a, r2)));
    vec_store(s, to + 3, float3(dot(a, r1), dot(b, r1), dot(b, r2)));
    vec_store(s, to + 6, float3(dot(a, r2), dot(b, r2), dot(c, r2)));
}

// @translated

static void mpm_send(device uint *w, device uint *to, device uint *list, device uint *cells, uint index_, float3 at, float4 load, float3 x, float3 y, float3 z) {
    vec_store(to, 0, at);
    to[3] = word_of(load.x);
    vec_store(to, 4, load.yzw);
    vec_store(to, 7, x);
    vec_store(to, 10, y);
    vec_store(to, 13, z);
    uint nx = w[mpm_OWN + mpm_NX], ny = w[mpm_OWN + mpm_NY], nz = w[mpm_OWN + mpm_NZ];
    uint cell = (mpm_first(at.z, nz) * ny + mpm_first(at.y, ny)) * nx + mpm_first(at.x, nx);
    cells[index_] = cell;
    atomic_fetch_add_explicit((device atomic_uint *)(list + cell), 1u, memory_order_relaxed);
}

// `next` starts as a copy of the starts.
// @kernel binPlace: list=buffer cells=buffer next=buffer n=whole
static void mpm_binPlace(device uint *list, device uint *cells, device uint *next, uint n, uint index_) {
    list[n + 2 + atomic_fetch_add_explicit((device atomic_uint *)(next + cells[index_]), 1u, memory_order_relaxed)] = index_;
}

// The threads above came in any order. This brings back the one of the particles.
// @kernel binSort: list=buffer n=whole
static void mpm_binSort(device uint *list, uint n, uint index_) {
    uint from = list[index_], to = list[index_ + 1];
    device uint *item = list + n + 2;
    for (uint i = from + 1; i < to; i++) {
        uint own = item[i], at = i;
        for (; at > from && item[at - 1] > own; at--) item[at] = item[at - 1];
        item[at] = own;
    }
}

// The weight of node number `one` of three, f cells after the first.
static float mpm_weight(uint one, float f) {
    if (one == 1) return 0.75f - (f - 1.f) * (f - 1.f);
    float d = one == 0 ? 1.5f - f : f - 0.5f;
    return 0.5f * d * d;
}

// The second half of mpm.scatter from the side of a node.
// @kernel lay: w=buffer list=buffer send=buffer n=whole
static void mpm_lay(device uint *w, device uint *list, device uint *send, uint n, uint index_) {
    uint3 size = vec_words(w, mpm_OWN + mpm_NX), g = uint3(index_ % size.x, index_ / size.x % size.y, index_ / size.x / size.y);
    float dx = real_of(w[mpm_OWN + mpm_CELL]);
    uint3 low = g - min(g, 2), high = min(g, size - 3);
    float4 sum = 0.f;
    for (uint k = low.z; k <= high.z; k++)
        for (uint j = low.y; j <= high.y; j++) {
            uint row = (k * size.y + j) * size.x;
            for (uint i = low.x; i <= high.x; i++) {
                uint3 one = g - uint3(i, j, k);
                for (uint t = list[row + i], end = list[row + i + 1]; t < end; t++) {
                    device uint *p = send + SEND * list[n + 2 + t];
                    float3 f = vec_load(p, 0) - float3(i, j, k), d = (float3(one) - f) * dx;
                    float share = mpm_weight(one.x, f.x) * mpm_weight(one.y, f.y) * mpm_weight(one.z, f.z);
                    sum.x += share * real_of(p[3]);
                    sum.yzw += share * (vec_load(p, 4) + vec_load(p, 7) * d.x + vec_load(p, 10) * d.y + vec_load(p, 13) * d.z);
                }
            }
        }
    uint to = mpm_GRID + index_ * mpm_NODE;
    w[to] = word_of(sum.x);
    vec_store(w, to + 1, sum.yzw);
}
