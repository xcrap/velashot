// Rivers: what works in another way on the GPU than in the packages river, riverflood and
// riverrapids. All kernels come from there.

// Cells of the noise are whole numbers with 32 bits that may be negative.
static uint river_whole(float x) { return uint(int(floor(x))); }
static float riverstone_signedCell(uint i) { return float(int(i)); }
static uint river_scramble(uint a) {
    a = (a ^ (a >> 16)) * 0x7feb352du;
    a = (a ^ (a >> 15)) * 0x846ca68bu;
    return a ^ (a >> 16);
}
static float river_noise(float x, float y) {
    float i = floor(x), j = floor(y), fx = x - i, fy = y - j;
    uint n = uint(int(i)) + uint(int(j)) * 0x9e3779b9u;
    uint4 h = uint4(river_scramble(n), river_scramble(n + 1), river_scramble(n + 0x9e3779b9u), river_scramble(n + 0x9e3779bau));
    float4 v = float4(h >> 8) * 0x1p-23f - 1.f;
    float sx = fx * fx * (3.f - 2.f * fx), sy = fy * fy * (3.f - 2.f * fy);
    float p = v.x + (v.y - v.x) * sx, q = v.z + (v.w - v.z) * sx;
    return p + (q - p) * sy;
}

// Halves, rounded to the nearest one and to an even one between two, without infinities.
static uint river_toHalf(float x) {
    uint sign = x < 0.f ? 0x8000u : 0u;
    float m = abs(x);
    if (!(m < 65504.f)) return m >= 65504.f ? sign + 0x7bffu : 0u;
    if (m < 0x1p-14f) return sign + uint(rint(m * 0x1p24f));
    uint b = word_of(m) - (112u << 23);
    return sign + ((b + 0xfffu + ((b >> 13) & 1u)) >> 13);
}
static float river_ofHalf(uint h) {
    uint m = h & 0x7fffu;
    float x = m < 0x400u ? float(m) * 0x1p-24f : real_of((m << 13) + (112u << 23));
    return h & 0x8000u ? 0.f - x : x;
}

// The recording has words with 64 bits. They are the last ones of a chart, and here each
// takes two words. The last word of the head holds where they start.
template <typename A> static uint river_packedAt(A a, uint at) {
    uint from = a[river_headWords - 1];
    return from + 2 * (at - from);
}
template <typename A> static uint2 river_packed(A a, uint at) {
    uint k = river_packedAt(a, at);
    return uint2(a[k], a[k + 1]);
}
static void riverflood_keep(device uint *a, uint cell, uint k, float h, float x, float y, float z) {
    uint at = river_packedAt(a, a[river_tapeAt] + k * a[river_cells] * a[river_lines] + cell);
    a[at] = river_toHalf(h) + (river_toHalf(h * (z + h)) << 16);
    a[at + 1] = river_toHalf(x) + (river_toHalf(y) << 16);
}
// A step reads the air of the last sample while its neighbors write the next one, so nobody
// may touch more than the 16 bits of a sample.
static device ushort *river_airAtSample(device uint *a, uint cell, uint k) {
    return (device ushort *)(a + river_packedAt(a, a[river_airAt] + k / 4 * a[river_cells] * a[river_lines] + cell)) + k % 4;
}
static void riverflood_keepAir(device uint *a, uint cell, uint k, float air) { *river_airAtSample(a, cell, k) = ushort(river_toHalf(air)); }
static float riverflood_airOf(device uint *a, uint cell, uint k) { return river_ofHalf(*river_airAtSample(a, cell, k)); }
static void riverrapids_keep(device uint *a, uint cell, uint k, float h, float air) {
    uint at = river_packedAt(a, a[river_wavesAt] + k / 2 * a[river_patchColumns] * a[river_patchRows] + cell);
    a[at + k % 2] = river_toHalf(h) + (river_toHalf(air) << 16);
}

// @translated
