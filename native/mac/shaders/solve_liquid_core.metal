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

// @translated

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
