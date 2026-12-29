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
