// The impact of packages/tracesmokeburst on the bricks of packages/tracesmokebrick: what
// works in another way on the GPU than in the packages. All that moves gas, water, heat
// and dust comes from the packages. Written by hand are the parts of the pressure solver
// in which many cells add to one on the CPU, and a place of its own for each thread where
// the CPU has one for all.
//
// A grid has the layout of tracesmokespray.make, with a pool of just the bricks in use.

// A brick behind the pool: this and 0 for a page without a slot, 1 for a wall and 2 for an
// open face. On the CPU these numbers need more than 32 bits.
constant uint burst_none = 0xFFFFFFF0u;

// The volume of air at rest. It is 1, but a float has so few digits that a cell of still
// air would seem to grow a little. So cells are compared with what still air gives here.
constant uint burst_rest = 15;

// What lies outside the fine grid. Each thread has these 8 numbers for itself, and they
// follow the words of the grid from here on.
constant uint burst_outside = 0xFFFFFF00u;

struct Beside {
    device uint *v;
    thread uint *outside;
    uint operator[](uint i) const { return i >= burst_outside ? outside[i - burst_outside] : v[i]; }
};

template <typename C_> static void tracesmokeburst_edge(thread uint *outside, C_ c, uint x, uint y, uint z, uint axis);

// @translated

template <typename C_> static void tracesmokeburst_edge(thread uint *outside, C_ c, uint x, uint y, uint z, uint axis) {
    for (uint high = 0; high < 2; high++) {
        int3 p = int3(x, y, z);
        p[axis] = int(c[tracesmokespray_SEAM + axis] * high);
        uint row = tracesmokespray_faceOf(c, p.x, p.y, p.z, axis);
        for (uint n = 0; n < 4; n++) outside[high * 4 + n] = c[row + tracesmokespray_BEYOND + n];
    }
}

// @kernel rest: k=buffer
static void burst_air(device uint *k) {
    uint at = tracesmokespray_K_AIR;
    k[burst_rest] = word_of(tracesmokespray_settle(real_of(k[at]), real_of(k[at + 1]), real_of(k[at + 2]), real_of(k[at + 3])).volume);
}

// ---- Multigrid on bricks ----

// Where a cell of a brick with n cells a side is: tracesmokebrick.local backwards.
static uint3 brick_spot(uint i, uint n) {
    if (n == 1) return 0;
    uint half_ = n * n * n / 2, color = i / half_, r = i % half_, y = r / (n / 2) % n, z = r / (n / 2) / n;
    return uint3(2 * (r % (n / 2)) + ((color + y + z) & 1), y, z);
}

// What the six neighbors of a cell add to it.
static float brick_beside(device uint *v, uint level, uint x, uint i) {
    uint n = v[tracesmokebrick_NEAR + level] + i * 6, c = v[tracesmokebrick_FACES + level];
    float sum = 0.f;
    for (uint a = 0; a < 3; a++) {
        uint low = v[n + 2 * a], high = v[n + 2 * a + 1];
        sum += real_of(v[c + i * 4 + a]) * real_of(v[x + low]) + real_of(v[c + high * 4 + a]) * real_of(v[x + high]);
    }
    return sum;
}

// tracesmokebrick.sweep, one thread for each cell of a color. Bricks of one cell
// alternate as a whole.
// @kernel sweep: v=buffer level=whole color=whole zero=whole
static void brick_sweep(device uint *v, uint level, uint color, uint zero, uint index_) {
    uint m = tracesmokebrick_cells(level), i = index_;
    if (m == 1) {
        uint page = v[v[tracesmokebrick_HOME] + index_], bx = v[tracesmokebrick_BX], by = v[tracesmokebrick_BY];
        if (((page % bx + page / bx % by + page / (bx * by)) & 1) != color) return;
    } else i = index_ / (m / 2) * m + color * (m / 2) + index_ % (m / 2);
    uint x = v[tracesmokebrick_GUESS + level];
    float whole = real_of(v[v[tracesmokebrick_FACES + level] + i * 4 + 3]), value = 0.f;
    if (whole > 0.f) {
        value = real_of(v[v[tracesmokebrick_RIGHT + level] + i]);
        if (!zero) value += brick_beside(v, level, x, i);
        value /= whole;
    }
    v[x + i] = word_of(value);
}

// The coarser operators of tracesmokebrick.coarsen, one thread for each coarse cell.
// @kernel coarsen: v=buffer level=whole
static void brick_coarsen(device uint *v, uint level, uint index_) {
    uint m = tracesmokebrick_cells(level), n = 8 >> level, s = index_ / m;
    uint3 low = 2 * brick_spot(index_ % m, n);
    float4 sum = 0.f;
    for (uint k = 0; k < 8; k++) {
        uint3 side = uint3(k & 1, k >> 1 & 1, k >> 2), p = low + side;
        uint f = v[tracesmokebrick_FACES + level - 1] + (s * m * 8 + tracesmokebrick_local(p.x, p.y, p.z, 2 * n)) * 4;
        sum.w += real_of(v[f + 3]);
        for (uint a = 0; a < 3; a++) {
            // A face between two of the eight cells is none of the coarse one.
            if (side[a]) sum.w -= 2.f * real_of(v[f + a]);
            else sum[a] += real_of(v[f + a]);
        }
    }
    for (uint a = 0; a < 4; a++) v[v[tracesmokebrick_FACES + level] + index_ * 4 + a] = word_of(sum[a]);
}

// The error of the even cells becomes the right side of the next level.
// @kernel restrict: v=buffer level=whole
static void brick_restrict(device uint *v, uint level, uint index_) {
    uint m = tracesmokebrick_cells(level + 1), n = 4 >> level, s = index_ / m;
    uint3 low = 2 * brick_spot(index_ % m, n);
    float sum = 0.f;
    for (uint k = 0; k < 8; k++) {
        if (popcount(k) & 1) continue;
        uint3 p = low + uint3(k & 1, k >> 1 & 1, k >> 2);
        uint j = s * m * 8 + tracesmokebrick_local(p.x, p.y, p.z, 2 * n);
        sum += real_of(v[v[tracesmokebrick_RIGHT + level] + j]) - tracesmokebrick_row(v, level, v[tracesmokebrick_GUESS + level], j);
    }
    v[v[tracesmokebrick_RIGHT + level + 1] + index_] = word_of(sum);
}

// The lengths of tracesmokebrick.solve. It always takes the same number of rounds.
// @kernel firstPower:
static void brick_firstPower(device uint *held_) { held_[RHO] = held_[NEXT]; }

// @kernel alpha:
static void brick_alpha(device uint *held_) {
    float sum = real_of(held_[PRODUCT]);
    held_[ALPHA] = word_of(sum > 1e-30f ? real_of(held_[RHO]) / sum : 0.f);
}

// @kernel beta:
static void brick_beta(device uint *held_) {
    float power = real_of(held_[RHO]);
    held_[BETA] = word_of(power > 1e-30f ? real_of(held_[NEXT]) / power : 0.f);
    held_[RHO] = held_[NEXT];
}
