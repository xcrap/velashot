// The light in dense smoke: what works in another way on the GPU than in the packages
// tracesmokecone, tracesmokeorder and tracesmokesolve. All other kernels come from there.

// Random numbers start from 64 bits.
static ulong num_hash(ulong x) {
    ulong z = x + 0x9E3779B97F4A7C15ul;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ul;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBul;
    return z ^ (z >> 31);
}
static ulong num_hash2(ulong a, ulong b) { return num_hash(num_hash(a) ^ b); }
static ulong num_mix64(ulong x) {
    ulong a = (x ^ (x >> 33)) * 0xFF51AFD7ED558CCDul, b = (a ^ (a >> 33)) * 0xC4CEB9FE1A85EC53ul;
    return b ^ (b >> 33);
}
template <typename R_> static void tracesmokebox_begin(R_ r, ulong seed, uint salt) {
    uint s = uint(num_mix64(num_hash2(seed, salt)));
    r[0] = s ? s : 1;
}

// What packets leave, in fixed point with 64 bits, so that every order of the threads gives
// the same sums. The first word holds how many units make 1, and the sums start at word 2.
static void tracesmokesolve_plus(device uint *out, uint at, float3 v) {
    for (uint k = 0; k < 3; k++) {
        ulong units = ulong(long(rint(v[k] * real_of(out[0]))));
        device atomic_uint *sum = (device atomic_uint *)(out + 2 + 2 * (at + k));
        uint low = uint(units), high = uint(units >> 32), old = atomic_fetch_add_explicit(sum, low, memory_order_relaxed);
        if (old + low < old) high++;
        if (high) atomic_fetch_add_explicit(sum + 1, high, memory_order_relaxed);
    }
}

// @translated

// tracesmokesolve.restrict adds each fine cell to the coarse one above it. Here each coarse
// cell collects the up to eight below it, in the same order.
// @kernel spreadDown: s=buffer tag=buffer dark=floats far=floats rhs=floats phi=floats l=whole step=vector
static void steam_spreadDown(device uint *s, device uint *tag, device float *dark, device float *far, device float *rhs, device float *phi, uint l, float3 step, uint index_) {
    uint nx = s[l * 4], ny = s[l * 4 + 1], nz = s[l * 4 + 2], cx = s[l * 4 + 4], cy = s[l * 4 + 5];
    uint to = (s[l * 4 + 7] + index_) * 3;
    uint3 low = 2 * uint3(index_ % cx, index_ / cx % cy, index_ / (cx * cy));
    float3 sum = float3(0.0f);
    for (uint k = 0; k < 8; k++) {
        uint x = low.x + (k & 1), y = low.y + (k >> 1 & 1), z = low.z + (k >> 2);
        if (x >= nx || y >= ny || z >= nz) continue;
        uint c = s[l * 4 + 3] + (z * ny + y) * nx + x;
        if (tag[c] != tracesmokesolve_FOG) continue;
        float o[4];
        tracesmokesolve_faces(s, l, step, tag, far, phi, x, y, z, o);
        for (uint j = 0; j < 3; j++) sum[j] += 0.125f * (rhs[c * 3 + j] + o[1 + j] - (dark[c * 3 + j] + o[0]) * phi[c * 3 + j]);
    }
    for (uint j = 0; j < 3; j++) {
        rhs[to + j] = sum[j];
        phi[to + j] = 0.0f;
    }
}

// The light of one packet out of `stride`, for the scale of the sums.
// @kernel packetBright: p=buffer out=buffer layer=whole stride=whole
static void steam_packetBright(device uint *p, device uint *out, uint layer, uint stride, uint index_) {
    uint id = index_ * stride + index_ % stride;
    float e[tracesmokejet_MOST * tracesmokejet_POSE + 1];
    tracesmokejet_poses(p, p[tracesmokesolve_JETS_AT], p[tracesmokesolve_JETS], float(layer), (thread float *)e);
    uint r[tracesmokebox_SCRATCH] = {};
    tracesmokejet_Spot s = tracesmokesolve_born(p, (thread float *)e, layer, id, r);
    out[index_] = word_of(max(max(s.r, s.g), s.b) * 4.0f * M_PI_F / float(tracesmokesolve_shareOf(p, id)));
}

// A packet adds at most about its light to a cell, once for each flight. With 2^28 units for
// the brightest one, 2^26 packets of 100 flights stay below 2^61, and that leaves room for
// some that are brighter than all in the sample.
// @kernel packetScale: out=buffer most=held-real
static void steam_packetScale(device uint *out, float most, uint index_) {
    out[0] = word_of(most > 0.0f ? 268435456.0f / most : 0.0f);
    out[1] = word_of(most / 268435456.0f);
}

// @kernel packetSums: out=buffer sums=buffer
static void steam_packetSums(device uint *out, device uint *sums, uint index_) {
    long units = long(ulong(out[3 + 2 * index_]) << 32 | out[2 + 2 * index_]);
    sums[index_] = word_of(float(units) * real_of(out[1]));
}
