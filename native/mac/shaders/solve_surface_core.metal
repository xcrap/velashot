// The surface of packages/fluidsurface: what works in another way on the GPU than in the
// package. The kernels, their sums and the normals come from the package. Written by hand
// are the index of the particles, sums that do not depend on the order of the threads, and
// the numbers of vertices and triangles, which on the CPU follow from one after another.
//
// Two buffers have layouts of the CPU: `s` is a prepared surface, with some words more in
// its head, and `m` a mesh. An index has the layout of fluid.index.

// More words of a prepared surface: where the sums in fixed point start, and how many units
// of theirs make 1, for the first of the lanes and for the others.
constant uint coat_fixedAt = 18, coat_first = 19, coat_rest = 20;

// ---- For the package ----

static uint fluid_slot(int x, int y, int z) {
    uint h = uint(x) * 0x9E3779B1u ^ uint(y) * 0x85EBCA77u ^ uint(z) * 0xC2B2AE3Du;
    return h ^ h >> 15;
}

// The list of neighbors only counts them here: the second loop walks over them again.
static void solve_clear(thread uint *list) { list[0] = 0; }
static void solve_push(thread uint *list, uint) { list[0]++; }
static void vec_append(thread uint *, float3) {}

// Sums in fixed point with 64 bits, so that every order of the kernels gives the same one.
static void coat_add(device uint *s, uint to, float x) {
    uint word = to - s[fluidsurface_valuesAt];
    long v = long(rint(x * real_of(s[word % s[fluidsurface_lanesAt] ? coat_rest : coat_first])));
    device atomic_uint *at = (device atomic_uint *)(s + s[coat_fixedAt] + 2 * word);
    uint low = uint(v), high = uint(ulong(v) >> 32), old = atomic_fetch_add_explicit(at, low, memory_order_relaxed);
    if (old + low < old) high++;
    if (high) atomic_fetch_add_explicit(at + 1, high, memory_order_relaxed);
}

// A vertex goes to its own place in the mesh. `finish` gives it a normal later.
struct Place { device uint *m; uint id, uvs; };
constant uint sdf_noKey = 0;
static bool sdf_finite(float x) { return fluid_finite(x); }
static uint sdf_key(uint, uint, uint, uint) { return 0; }
static uint sdf_edgeCorner(uint e) { return uint(0x321054106420ul >> (e * 4)) & 15; }
template <typename G_> static uint sdf_vertex(Place v, G_ g, float3 p, float3 n, uint key);

// @translated

template <typename G_> static uint sdf_vertex(Place v, G_ g, float3 p, float3 n, uint) {
    vec_store(v.m, 8 + 3 * v.id, p);
    sdf_project2(v.m, v.uvs + 2 * v.id, g, p, n);
    return v.id;
}

// ---- An index ----

static int3 coat_cell(device uint *h, uint at, uint i) { return int3(vec_words(h, at + h[at + fluid_hashCells] + 3 * i)); }

static uint coat_bucket(device uint *h, uint at, uint i) {
    int3 c = coat_cell(h, at, i);
    return fluid_slot(c.x, c.y, c.z) & h[at + fluid_hashMask];
}

// The cells of points that start at word `from` and lie `stride` words apart.
// @kernel indexCells: c=buffer h=buffer at=whole from=whole stride=whole
static void coat_indexCells(device uint *c, device uint *h, uint at, uint from, uint stride, uint index_) {
    float3 p = vec_load(c, from + stride * index_);
    float inverse = real_of(h[at + fluid_hashInverse]);
    device uint *to = h + at + h[at + fluid_hashCells] + 3 * index_;
    for (uint a = 0; a < 3; a++) to[a] = uint(fluid_cellOf(p[a], inverse));
}

// The CPU gives the cells where floats are too coarse for places.
// @kernel indexGiven: c=buffer h=buffer
static void coat_indexGiven(device uint *c, device uint *h, uint index_) {
    device uint *to = h + h[fluid_hashCells] + 3 * index_;
    for (uint a = 0; a < 3; a++) to[a] = c[6 * index_ + 3 + a];
}

// A chain starts with its last point.
// @kernel indexCount: h=buffer starts=buffer at=whole
static void coat_indexCount(device uint *h, device uint *starts, uint at, uint index_) {
    uint b = coat_bucket(h, at, index_);
    atomic_fetch_add_explicit((device atomic_uint *)(starts + b), 1u, memory_order_relaxed);
    atomic_fetch_max_explicit((device atomic_uint *)(h + at + fluid_hashHead + b), index_ + 1, memory_order_relaxed);
}

// @kernel indexFill: h=buffer starts=buffer used=buffer items=buffer at=whole
static void coat_indexFill(device uint *h, device uint *starts, device uint *used, device uint *items, uint at, uint index_) {
    uint b = coat_bucket(h, at, index_);
    items[starts[b] + atomic_fetch_add_explicit((device atomic_uint *)(used + b), 1u, memory_order_relaxed)] = index_;
}

// The next point of a chain is the largest number below the own one, as on the CPU.
// @kernel indexNext: h=buffer starts=buffer items=buffer at=whole
static void coat_indexNext(device uint *h, device uint *starts, device uint *items, uint at, uint index_) {
    uint b = coat_bucket(h, at, index_), next = 0;
    for (uint t = starts[b], end = starts[b + 1]; t < end; t++) {
        uint other = items[t];
        if (other < index_) next = max(next, other + 1);
    }
    h[at + h[at + fluid_hashNext] + index_] = next;
}

// ---- Particles ----

// Whether a particle has `lonely` others within `size`. A place is a cell and the way from
// its corner, so that a lone drop far away takes no digits from the others.
// @kernel crowd: c=buffer h=buffer flags=buffer size=real lonely=whole
static void coat_crowd(device uint *c, device uint *h, device uint *flags, float size, uint lonely, uint index_) {
    int3 own = coat_cell(h, 0, index_);
    float3 p = vec_load(c, 6 * index_);
    uint count = 0;
    for (uint s = 0; s < 27 && count < lonely; s++) {
        int3 side = int3(s % 3, s / 3 % 3, s / 9) - 1, at = own + side;
        for (uint one = fluid_first(h, at.x, at.y, at.z); one && count < lonely; one = fluid_after(h, one, at.x, at.y, at.z)) {
            float3 d = float3(side) * size + (vec_load(c, 6 * (one - 1)) - p);
            if (one != index_ + 1 && dot(d, d) < size * size) count++;
        }
    }
    flags[index_] = count >= lonely;
}

// The box around all kernels, as six numbers that look for their largest.
// @kernel bounds: kernels=buffer sums_=buffer
static void coat_bounds(device uint *kernels, device uint *sums_, uint index_, uint total_) {
    float3 m = vec_load(kernels, index_ * fluidsurface_kernelWords), e = vec_load(kernels, index_ * fluidsurface_kernelWords + fluidsurface_kernelBox);
    for (uint a = 0; a < 3; a++) {
        sums_[a * total_ + index_] = word_of(-(m[a] - e[a]));
        sums_[(3 + a) * total_ + index_] = word_of(m[a] + e[a]);
    }
}

// ---- Bricks ----

// @kernel marks: kernels=buffer marks=buffer x=real y=real z=real step=real nbx=whole nby=whole nbz=whole
static void coat_marks(device uint *kernels, device uint *marks, float x, float y, float z, float step, uint nbx, uint nby, uint nbz, uint index_) {
    float3 m = vec_load(kernels, index_ * fluidsurface_kernelWords) - float3(x, y, z), e = vec_load(kernels, index_ * fluidsurface_kernelWords + fluidsurface_kernelBox);
    uint3 n = uint3(nbx, nby, nbz), low, high;
    for (uint a = 0; a < 3; a++) {
        low[a] = fluidsurface_brickLow(m[a], e[a], step, n[a]);
        high[a] = fluidsurface_brickHigh(m[a], e[a], step, n[a]);
    }
    for (uint bz = low.z; bz <= high.z; bz++)
        for (uint by = low.y; by <= high.y; by++)
            for (uint bx = low.x; bx <= high.x; bx++) atomic_store_explicit((device atomic_uint *)(marks + (bz * nby + by) * nbx + bx), 1u, memory_order_relaxed);
}

// `order` holds how many active bricks come before each one.
// @kernel mapBricks: s=buffer marks=buffer order=buffer
static void coat_mapBricks(device uint *s, device uint *marks, device uint *order, uint index_) {
    s[s[fluidsurface_mapAt] + index_] = marks[index_] ? order[index_] + 1 : 0;
    if (marks[index_]) s[s[fluidsurface_bricksAt] + order[index_]] = index_;
}

// @kernel settle: s=buffer
static void coat_settle(device uint *s, uint index_) {
    uint at = s[coat_fixedAt] + 2 * index_;
    long v = long(ulong(s[at + 1]) << 32 | s[at]);
    s[s[fluidsurface_valuesAt] + index_] = word_of(float(v) / real_of(s[index_ % s[fluidsurface_lanesAt] ? coat_rest : coat_first]));
}

// ---- Contour ----

struct Lattice { uint3 cells, bricks; };

static Lattice coat_lattice(device uint *s) {
    uint3 n = vec_words(s, s[fluidsurface_gridAt] + sdf_nx);
    return Lattice{n, (n + 7) / 8};
}

// The number of a corner of the grid among the samples of the active bricks, plus one.
static uint coat_slot(device uint *s, Lattice l, uint3 p) {
    if (any(p >= l.cells)) return 0;
    uint3 q = p / 8, r = p & 7;
    uint b = s[s[fluidsurface_mapAt] + (q.z * l.bricks.y + q.y) * l.bricks.x + q.x];
    return b ? (b - 1) * 512 + (r.z * 8 + r.y) * 8 + r.x + 1 : 0;
}

static uint3 coat_corner(device uint *s, Lattice l, uint slot) {
    uint b = s[s[fluidsurface_bricksAt] + slot / 512];
    return 8 * uint3(b % l.bricks.x, b / l.bricks.x % l.bricks.y, b / l.bricks.x / l.bricks.y) + uint3(slot & 7, slot >> 3 & 7, slot >> 6 & 7);
}

// fluidsurface.sampled at a corner.
static float coat_sample(device uint *s, Lattice l, uint3 p) {
    uint slot = coat_slot(s, l, p), lanes = s[fluidsurface_lanesAt];
    if (lanes == 1) {
        float level = real_of(s[fluidsurface_planLevel]);
        return slot ? level - real_of(s[s[fluidsurface_valuesAt] + slot - 1]) : level;
    }
    if (!slot) return real_of(s[fluidsurface_planReach]);
    uint at = s[fluidsurface_valuesAt] + (slot - 1) * 5;
    return fluidsurface_balls(real_of(s[at]), real_of(s[at + 1]), real_of(s[at + 2]), real_of(s[at + 3]), real_of(s[at + 4]), real_of(s[fluidsurface_planReach]));
}

static bool coat_inside(device uint *s, Lattice l, uint3 p) { return coat_sample(s, l, p) <= real_of(s[s[fluidsurface_gridAt] + sdf_iso]); }

// Every corner owns the three edges that go up from it. Bits of `edges` say which of them
// the surface crosses, and each crossing is a vertex.
// @kernel edges: s=buffer edges=buffer counts=buffer
static void coat_edges(device uint *s, device uint *edges, device uint *counts, uint index_) {
    Lattice l = coat_lattice(s);
    uint3 p = coat_corner(s, l, index_);
    uint crossed = 0;
    if (all(p < l.cells)) {
        bool own = coat_inside(s, l, p);
        for (uint a = 0; a < 3; a++) {
            uint3 q = p;
            q[a]++;
            if (coat_inside(s, l, q) != own) crossed |= 1u << a;
        }
    }
    edges[index_] = crossed;
    counts[index_] = popcount(crossed);
}

static uint coat_case(device uint *s, Lattice l, uint3 p) {
    uint mask = 0;
    if (all(p < l.cells))
        for (uint c = 0; c < 8; c++) mask |= uint(coat_inside(s, l, p + uint3(c & 1, c >> 1 & 1, c >> 2))) << c;
    return mask;
}

// @kernel faces: s=buffer table=buffer counts=buffer
static void coat_faces(device uint *s, device uint *table, device uint *counts, uint index_) {
    Lattice l = coat_lattice(s);
    uint mask = coat_case(s, l, coat_corner(s, l, index_));
    counts[index_] = mask == 0 || mask == 255 ? 0 : table[2 * mask + 1] >> 28;
}

// The samples that sdf.cubes sees in one brick.
struct Block {
    device uint *s;
    Lattice l;
    uint3 low;
    uint operator[](uint i) const { return word_of(coat_sample(s, l, low + uint3(i % 9, i / 9 % 9, i / 81))); }
};

// @kernel vertices: s=buffer edges=buffer starts=buffer m=buffer uvs=whole
static void coat_vertices(device uint *s, device uint *edges, device uint *starts, device uint *m, uint uvs, uint index_) {
    if (!edges[index_]) return;
    Lattice l = coat_lattice(s);
    uint3 p = coat_corner(s, l, index_);
    uint id = starts[index_];
    for (uint a = 0; a < 3; a++) {
        if (!(edges[index_] >> a & 1)) continue;
        // On the CPU the first brick with a cell at this edge makes the vertex.
        uint3 cell = p;
        for (uint b = 0; b < 3; b++) if (b != a && cell[b] > 0) cell[b]--;
        uint3 low = cell / 8 * 8, at = p - low;
        sdf_cubeVertex(Place{m, id++, uvs}, Block{s, l, low}, s + s[fluidsurface_gridAt], low.x, low.y, low.z, at.x, at.y, at.z, a);
    }
}

// @kernel triangles: s=buffer table=buffer edges=buffer starts=buffer order=buffer m=buffer base=whole
static void coat_triangles(device uint *s, device uint *table, device uint *edges, device uint *starts, device uint *order, device uint *m, uint base, uint index_) {
    if (order[index_] == order[index_ + 1]) return;
    Lattice l = coat_lattice(s);
    uint3 p = coat_corner(s, l, index_);
    uint mask = coat_case(s, l, p), count = 3 * (order[index_ + 1] - order[index_]);
    for (uint j = 0; j < count; j++) {
        uint e = table[2 * mask + j / 8] >> (j % 8 * 4) & 15, c = sdf_edgeCorner(e);
        uint own = coat_slot(s, l, p + uint3(c & 1, c >> 1 & 1, c >> 2)) - 1;
        m[base + 3 * order[index_] + j] = starts[own] + popcount(edges[own] & ((1u << (e >> 2)) - 1));
    }
}

// ---- Rings, as fluidsurface.rings ----

// @kernel ringCount: m=buffer ring=buffer base=whole
static void coat_ringCount(device uint *m, device uint *ring, uint base, uint index_) {
    atomic_fetch_add_explicit((device atomic_uint *)(ring + m[base + index_]), 2u, memory_order_relaxed);
}

// @kernel ringFill: m=buffer ring=buffer used=buffer list=buffer base=whole
static void coat_ringFill(device uint *m, device uint *ring, device uint *used, device uint *list, uint base, uint index_) {
    uint t = base + index_ / 3 * 3, k = index_ % 3, a = m[t + k];
    uint at = ring[a] + atomic_fetch_add_explicit((device atomic_uint *)(used + a), 2u, memory_order_relaxed);
    list[at] = m[t + (k + 1) % 3];
    list[at + 1] = m[t + (k + 2) % 3];
}

// Sorted, each neighbor once and never the vertex itself.
// @kernel ringSort: ring=buffer list=buffer counts=buffer
static void coat_ringSort(device uint *ring, device uint *list, device uint *counts, uint index_) {
    uint from = ring[index_], to = ring[index_ + 1], kept = from;
    for (uint i = from + 1; i < to; i++) {
        uint own = list[i], at = i;
        for (; at > from && list[at - 1] > own; at--) list[at] = list[at - 1];
        list[at] = own;
    }
    for (uint i = from; i < to; i++) {
        uint own = list[i];
        if (own != index_ && (kept == from || list[kept - 1] != own)) list[kept++] = own;
    }
    counts[index_] = kept - from;
}

// @kernel ringPack: ring=buffer list=buffer packed=buffer many=whole
static void coat_ringPack(device uint *ring, device uint *list, device uint *packed, uint many, uint index_) {
    for (uint i = packed[index_], n = 0; i < packed[index_ + 1]; i++, n++) packed[many + 1 + i] = list[ring[index_] + n];
}
