// The film look: what works in another way on the GPU than in the packages grade,
// gradefilm, gradebloom and so on. The formulas of a pixel come from there.

static bool color_finite(float x) { return (word_of(x) & 0x7F800000u) != 0x7F800000u; }

// @translated

// ---- Blurs ----

// The weights of grade.blur: one thread for each distance from the middle.
// @kernel bell: to=buffer sigma=real total=real
static void solve_bell(device uint *to, float sigma, float total, uint index_) {
    float x = float(index_) / sigma;
    to[index_] = word_of(exp(-0.5f * x * x) / total);
}

// grade.smooth for all rows, or with `down` for all columns.
// @kernel smooth: from=buffer to=buffer bell=buffer fromAt=whole toAt=whole w=whole h=whole reach=whole down=whole
static void solve_smooth(device uint *from, device uint *to, device uint *bell, uint fromAt, uint toAt, uint w, uint h, uint reach, uint down, uint index_) {
    uint x = index_ % w, y = index_ / w, i = down ? y : x, last = (down ? h : w) - 1, step = down ? 3 * w : 3;
    uint line = fromAt + 3 * (down ? x : y * w);
    float3 sum = vec_load(from, line + i * step) * real_of(bell[0]);
    for (uint j = 1; j <= reach; j++) {
        uint a = i > j ? i - j : 0, b = min(i + j, last);
        sum += (vec_load(from, line + a * step) + vec_load(from, line + b * step)) * real_of(bell[j]);
    }
    vec_store(to, toAt + 3 * index_, sum);
}
