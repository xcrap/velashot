// The part of the wide path tracer that is written by hand: numbers, random
// keys, ray casts through Metal's structures. wide_paths.metal follows it, made
// by translate.py from the CPU packages, which are the reference.
#include <metal_stdlib>
using namespace metal;
using namespace raytracing;

#ifndef WIDE_MOVES
#define WIDE_MOVES 0    // Objects or vertices move while the shutter is open.
#endif
#ifndef WIDE_TESTS
#define WIDE_TESTS 0    // Alpha maps that cut holes, or balls.
#endif

#pragma METAL fp math_mode(safe)

#define far_call __attribute__((noinline))

// ---- Words ----

// Every array of the CPU keeps its layout. A whole number stays one and a double
// becomes the bits of a float.
static float real_of(uint b) { return as_type<float>(b); }
static uint word_of(float x) { return as_type<uint>(x); }

template <typename A> static ulong word64(A a, uint low, uint high) { return ulong(a[low]) | ulong(a[high]) << 32; }
template <typename A> static void set_word64(A a, uint low, uint high, ulong x) {
    a[low] = uint(x);
    a[high] = uint(x >> 32);
}

// Words of the scene's header, of a material, a light and the plan. The host sets
// the bit of each word that is not zero in all of them. The compiler then drops
// the code behind the others.
#ifndef WIDE_HEADER
#define WIDE_HEADER ~0ul, ~0ul, ~0ul
#define WIDE_LOOKS ~0ul, ~0ul, ~0ul
#define WIDE_LAMPS ~0ul, ~0ul, ~0ul
#define WIDE_PLAN ~0ul, ~0ul, ~0ul
#endif
template <ulong A, ulong B, ulong C> static bool wide_has(uint i) {
    return i >= 192u || ((i < 64u ? A >> i : i < 128u ? B >> (i - 64u) : C >> (i - 128u)) & 1ul);
}
template <typename W_> static uint scene_word(W_ w, uint i) { return wide_has<WIDE_HEADER>(i) ? w[i] : 0u; }
template <typename W_> static uint look_word(W_ w, uint m, uint i) { return wide_has<WIDE_LOOKS>(i) ? w[m + i] : 0u; }
template <typename W_> static uint lamp_word(W_ w, uint m, uint i) { return wide_has<WIDE_LAMPS>(i) ? w[m + i] : 0u; }
template <typename O_> static uint plan_word(O_ o, uint i) { return wide_has<WIDE_PLAN>(i) ? o[i] : 0u; }

// ---- Numbers, for packages/num ----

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
static bool texture_finite(float x) { return (word_of(x) & 0x7F800000u) != 0x7F800000u; }
// Below 1 in single precision too.
static float num_unit(ulong x) { return float(uint(x >> 40)) * 0x1p-24f; }

// ---- Vectors, for packages/vec ----

static float3 vec_add(float3 a, float3 b) { return a + b; }
static float3 vec_sub(float3 a, float3 b) { return a - b; }
static float3 vec_mul(float3 a, float k) { return a * k; }
static float3 vec_scale(float3 a, float3 b) { return a * b; }
static float vec_dot(float3 a, float3 b) { return dot(a, b); }
static float3 vec_cross(float3 a, float3 b) { return cross(a, b); }
static float3 vec_mix(float3 a, float3 b, float u) { return a + (b - a) * u; }
template <typename A> static float3 vec_load(A a, uint at) { return as_type<float3>(uint3(a[at], a[at + 1], a[at + 2])); }
template <typename A> static void vec_store(A a, uint at, float3 v) {
    a[at] = word_of(v.x);
    a[at + 1] = word_of(v.y);
    a[at + 2] = word_of(v.z);
}

// ---- Rays, for packages/worldcast ----

struct worldcast_Hit {
    float t, u, v;
    uint triangle, object;
    bool found;
};


// All passes, including picking and shadows, query the same cached tree.
#if WIDE_MOVES == (WIDE_TRANSFORMS | WIDE_PRIMITIVES)
#define WIDE_TREE_TAGS instancing, primitive_motion, instance_motion
#elif WIDE_MOVES == WIDE_TRANSFORMS
#define WIDE_TREE_TAGS instancing, instance_motion
#elif WIDE_MOVES == WIDE_PRIMITIVES
#define WIDE_TREE_TAGS instancing, primitive_motion
#else
#define WIDE_TREE_TAGS instancing
#endif
#define WIDE_TAGS triangle_data, world_space_data, WIDE_TREE_TAGS
typedef acceleration_structure<WIDE_TREE_TAGS> WideTree;

struct Rays {
    WideTree tree;
    intersection_function_table<WIDE_TAGS> tests;
    device const WidePlaced *placed;
    device const uint *order;
};

// How far the numbers behind the last surfaces reach. A ray leaves a surface by
// a margin that grows with them, because single precision knows no smaller step.
struct Reach {
    float3 at[4];
    float far[4];
    uint next;
    uint failed;    // The first `fail` of the packages that this pixel ran into, or 0
};

// The scene as the array of words that the CPU has.
struct Scene {
    device const uint *words;
    constant Rays *rays;
    thread Reach *reach;
    uint operator[](uint i) const { return words[i]; }
    void fail(uint n) const { if (reach && !reach->failed) reach->failed = n; }
    void touch(float3 p, float far) const {
        uint i = reach->next++ & 3;
        reach->at[i] = p;
        reach->far[i] = far;
    }
};

// The plan and the picture behind the scene, which the CPU asks for their length.
struct Plan {
    constant uint *words;
    uint len;
    uint operator[](uint i) const { return words[i]; }
};
struct Empty {
    static constant uint len = 0;
    uint operator[](uint) const { return 0; }
};
struct Plate {
    device const uint *words;
    uint len;
    uint operator[](uint i) const { return words[i]; }
};

static float peak(float3 v) { return max3(v.x, v.y, v.z); }

// For traceskin.off. Its step of 1e-6 is below what a float can hold.
static float margin(Scene w, float3 p) {
    float most = 0.f, near = peak(abs(p));
    for (uint i = 0; i < 4; i++) {
        if (all(w.reach->at[i] == p)) return 0x1p-20f * max(near, w.reach->far[i]) + 1.0e-6f;
        most = max(most, w.reach->far[i]);
    }
    return 0x1p-20f * max(near, most) + 1.0e-6f;
}
static float3 traceskin_off(Scene w, float3 p, float3 g) { return p + g * margin(w, p); }
static float3 tracelamp_offHair(Scene w, float3 q, float3 g, float3 d) {
    float e = 0x1p-20f * max(0.01f, peak(abs(q)));
    return q + g * (dot(g, d) < 0.f ? -e : e);
}

// Written by hand below the translation, which calls them.
template <typename W_> static uint tracemap_head(W_ w, uint map);
template <typename W_> static uint tracevolume_grid(W_ w, uint look);
static worldcast_Hit worldcast_nearest(Scene w, float3 o, float3 d, float limit, uint mask, float time);
static bool worldcast_blocked(Scene w, float3 o, float3 d, float limit, uint mask, float time);
static float worldcast_chance(float3 o, float3 d, uint triangle);

// An unsigned 64-bit fixed-point sum split across two atomic words.
// Carry follows the old low word. The host reads only after all dispatches.
static void tracephoton_deposit(device atomic_uint *bins, uint at, float x) {
    if (!(x > 0.f)) return;
    ulong n = ulong(min(x, 0x1p32f) * 0x1p28f + 0.5f);
    uint old = atomic_fetch_add_explicit(bins + 2 * at, uint(n), memory_order_relaxed);
    uint high = uint(n >> 32) + uint(old + uint(n) < old);
    if (high) atomic_fetch_add_explicit(bins + 2 * at + 1, high, memory_order_relaxed);
}
static void tracephoton_countBand(device atomic_uint *bins, uint at, uint n) {
    if (n) atomic_fetch_add_explicit(bins + 2 * at, n, memory_order_relaxed);
}
struct traceprobe_Ray { ulong seed; float time; };

// The CPU offset uses only the surface. The Metal offset needs the scene
// as well, so it can bound the error from single-precision coordinates.
#define tracepick_leave(s,d) pick_origin(w, s, d)
template <typename S_> static float3 pick_origin(Scene w, S_ s, float3 d);

// @translated

template <typename S_> static float3 pick_origin(Scene w, S_ s, float3 d) {
    float3 x = vec_load(s, bsdfwide_point), g = vec_load(s, bsdfwide_geometric);
    if (s[bsdfwide_hair]) return tracelamp_offHair(w, x, g, d);
    return traceskin_off(w, x, dot(g, d) < 0.f && real_of(s[bsdfwide_through]) > 0.f ? -g : g);
}

// The first word of a texture or a volume. The host leaves out the mark that tells
// them apart, and refuses a scene that mixes them up.
template <typename W_> static uint tracemap_head(W_ w, uint map) {
    uint base = w[11];
    return base + w[base + (map & 4095u)];
}
template <typename W_> static uint tracevolume_grid(W_ w, uint look) {
    uint base = w[11];
    return base + w[base + w[look + material_volume]];
}

static uint triangle_of(WidePlaced at, device const uint *order, uint primitive) {
    return at.order == WIDE_NONE ? at.first + primitive : order[at.order + primitive];
}

// Whether a ray meets a triangle and not a hole in it.
[[intersection(triangle, WIDE_TAGS)]] bool wide_hole(
    float3 o [[world_space_origin]], float3 d [[world_space_direction]], float2 uv [[barycentric_coord]], uint instance [[instance_id]],
    uint primitive [[primitive_id]], device const uint *words [[buffer(0)]], device const WidePlaced *placed [[buffer(1)]], device const uint *order [[buffer(2)]]) {
    Scene w = {words, nullptr, nullptr};
    WidePlaced at = placed[instance];
    uint triangle = triangle_of(at, order, primitive);
    uint object = at.object == WIDE_NONE ? w[64u + triangle * 20u + 19u] : at.object;
    uint look = w[w[14] + object * worldwide_objectSize + worldwide_objectMaterial];
    if (look == worldwide_perTriangle) look = w[64u + triangle * 20u + 18u];
    return worldcast_covered(w, look, triangle, uv.x, uv.y, o, d);
}

struct WideBox {
    bool accept [[accept_intersection]];
    bool go [[continue_search]];
    float distance [[distance]];
};

[[intersection(bounding_box, WIDE_TAGS)]] WideBox wide_ball(
    float3 o [[origin]], float3 d [[direction]], float limit [[max_distance]], uint instance [[instance_id]], uint primitive [[primitive_id]],
#if WIDE_MOVES & WIDE_PRIMITIVES
    float time [[time]],
#endif
    device const uint *words [[buffer(0)]], device const WidePlaced *placed [[buffer(1)]]) {
#if !(WIDE_MOVES & WIDE_PRIMITIVES)
    const float time = 0.5f;    // Any ball that drifts enables primitive motion.
#endif
    Scene w = {words, nullptr, nullptr};
    float t = worldcast_ballHit(w, placed[instance].first + primitive * 20u, o, d, limit, time);
    return {t > 0.f, true, t};
}

// A long narrow triangle can produce a positive hardware distance even
// when the ray starts in front of it and points away. Test the plane in
// coordinates relative to the ray, using the two shorter edges for stability.
static bool behind_origin(Scene w, worldcast_Hit h, float3 o, float3 d, float time) {
    bool moving = (tracesurface_bitsOf(w, h.triangle) & worldwide_hasSweep) != 0u;
    float3 a = tracesurface_corner(w, h, 0, time, moving, false);
    float3 b = tracesurface_corner(w, h, 1, time, moving, false);
    float3 c = tracesurface_corner(w, h, 2, time, moving, false);
    float3 x = b - a, y = c - b, z = a - c;
    float3x3 basis(1.f);
    float3 delta = -o;
    if (w[w[14] + h.object * worldwide_objectSize] == 1u) {
        basis = float3x3(worldcast_poseAxis(w, h.object, 0, time),
                         worldcast_poseAxis(w, h.object, 1, time),
                         worldcast_poseAxis(w, h.object, 2, time));
        delta += worldcast_poseAxis(w, h.object, 3, time);
        x = basis * x;
        y = basis * y;
        z = basis * z;
    }
    float xx = dot(x, x), yy = dot(y, y), zz = dot(z, z);
    float3 n = cross(z, x), anchor = a;
    if (xx >= yy && xx >= zz) { n = cross(y, z); anchor = c; }
    else if (zz > yy) { n = cross(x, y); anchor = b; }
    float dir = dot(d, n), dist = dot(basis * anchor + delta, n);
    if (!(abs(dir) > 1.e-30f && abs(dir) < 1.e30f && abs(dist) < 1.e30f)) return false;
    return dist == 0.f || (dir < 0.f) != (dist < 0.f);
}

static worldcast_Hit cast(Scene w, float3 o, float3 d, float limit, bool any, uint mask, float time) {
    worldcast_Hit hit = {limit, 0.f, 0.f, 0u, WIDE_NONE, false};
    ray r(o, d, 1.0e-6f, limit);
    intersector<WIDE_TAGS> trace;
    trace.accept_any_intersection(any);
#if WIDE_TESTS
    trace.assume_geometry_type(geometry_type::triangle | geometry_type::bounding_box);
#else
    trace.assume_geometry_type(geometry_type::triangle);
#endif
#if !WIDE_TESTS
    trace.force_opacity(forced_opacity::opaque);
#endif
    for (uint attempt = 0; attempt < 9; ++attempt) {
#if WIDE_MOVES && WIDE_TESTS
        auto q = trace.intersect(r, w.rays->tree, mask, time, w.rays->tests);
#elif WIDE_MOVES
        auto q = trace.intersect(r, w.rays->tree, mask, time);
#elif WIDE_TESTS
        auto q = trace.intersect(r, w.rays->tree, mask, w.rays->tests);
#else
        auto q = trace.intersect(r, w.rays->tree, mask);
#endif
        if (q.type == intersection_type::none) break;
        WidePlaced at = w.rays->placed[q.instance_id];
        hit.t = q.distance;
        hit.found = true;
        if (q.type == intersection_type::bounding_box) {
            hit.triangle = (at.first + q.primitive_id * 20u - w[20]) / 20u;
            hit.object = at.object;
            return hit;
        }
        hit.u = q.triangle_barycentric_coord.x;
        hit.v = q.triangle_barycentric_coord.y;
        hit.triangle = triangle_of(at, w.rays->order, q.primitive_id);
        hit.object = at.object == WIDE_NONE ? w[64u + hit.triangle * 20u + 19u] : at.object;
        if (!behind_origin(w, hit, o, d, time)) return hit;
        if (any) {
            // An unordered result may hide a real blocker closer than the
            // rejected hit. Restart in nearest order without skipping it.
            any = false;
            trace.accept_any_intersection(false);
        } else {
            r.min_distance = as_type<float>(as_type<uint>(q.distance) + 1u);
            if (r.min_distance >= limit) break;
        }
    }
    hit = worldcast_Hit{limit, 0.f, 0.f, 0u, WIDE_NONE, false};
    return hit;
}

far_call static worldcast_Hit worldcast_nearest(Scene w, float3 o, float3 d, float limit, uint mask, float time) {
    return cast(w, o, d, limit, false, mask, time);
}
far_call static bool worldcast_blocked(Scene w, float3 o, float3 d, float limit, uint mask, float time) {
    return cast(w, o, d, limit, true, mask, time).found;
}

// A number from 0 to 1 that belongs to a ray and a triangle. The CPU hashes the
// bits of doubles, so its number is another one.
static float worldcast_chance(float3 o, float3 d, uint triangle) {
    return num_unit(num_hash2(ulong(word_of(o.x + d.x)) << 32 ^ word_of(o.y + d.y), (ulong(word_of(o.z + d.z)) << 32) + triangle));
}

// ---- The picture: `pixel` of packages/tracewide in batches ----

// What a pixel keeps between two batches: the sums, then what else its loop knows.
struct Kept {
    uint sums[WIDE_SUMS];
    tracewide_Pixel rest;
};
static_assert(sizeof(Kept) <= WIDE_STATE * 4, "wide_abi.h: a pixel needs more room between batches");
static_assert(tracewide_arena == WIDE_SUMS, "wide_abi.h: the sums of a pixel have another size");
static_assert(tracevolume_walkSize <= 64, "the scratch array k is too short for a walk through a volume");

kernel void WIDE_NAME(constant WideParams &e [[buffer(0)]], device const uint *words [[buffer(1)]], constant Rays &rays [[buffer(2)]],
                      device const uint *t [[buffer(3)]], device const uint *lut [[buffer(4)]], constant uint *plan [[buffer(5)]],
                      device const ushort *digits [[buffer(6)]], device const uint *behind [[buffer(7)]], device uint *states [[buffer(8)]],
                      device uint *film [[buffer(9)]], device uint &failed [[buffer(10)]], uint2 here [[thread_position_in_grid]]) {
    const uint x = here.x + e.x, y = here.y + e.y, to = (y * e.width + x) * e.words;
    Plan o = {plan, traceplan_size};
    Plate plate = {behind, e.plate};
    Reach reach = {};
    Scene w = {words, &rays, &reach};
// The same acceleration structure serves all auxiliary ray passes. In
// particular each photon can land on any pixel, in any tile.
#if WIDE_PASS == 9
    // One ray per active light and solver cell. Keep a compact bit mask
    // so the cone, order and random-walk passes see the same shadow.
    float3 cell = float3(x, y % t[1], y / t[1]) + 0.5f;
    float3 p = vec_load(t, 3) + cell / vec_load(t, 6);
    uint mask = 0;
    for (uint j = 0; j < 11; ++j) {
        if (!t[15 + 4 * j]) continue;
        float3 way = vec_load(t, 12 + 4 * j);
        float end = 1.e30f;
        if (j) {
            way -= p;
            end = length(way);
            if (end <= 1.e-6f) continue;
            way /= end;
        }
        if (worldcast_blocked(w, p, way, end * 0.999996185302734375f, worldwide_shadow, 0.5f)) mask |= 1u << j;
    }
    film[to] = word_of(float(mask));
#elif WIDE_PASS >= 2
    uint c[tracelens_size] = {}, s[bsdfwide_size] = {}, v[16] = {};
    uint q[tracestack_size * 2] = {}, l[tracelamp_lampSize] = {};
    tracelens_aim(o, 0.5f, c);
#if WIDE_PASS == 2
    uint b[tracephoton_size] = {};
    uint id = y * e.width + x;
    if (id >= o[traceplan_photons]) return;
    for (uint j = 0; j < w[18]; j++) {
        if (tracephoton_marked(w, j))
            tracephoton_launch(w, t, o, lut, (device atomic_uint *)film, b, s, q, c, v, id, j);
    }
#elif WIDE_PASS == 3
    uint b[tracephoton_size] = {};
    tracephoton_guidePixel(w, o, c, b, v, s, film, to, x, y);
#elif WIDE_PASS == 4
    traceshaft_shaftPixel(w, t, o, q, s, v, c, film, to, x, y);
#elif WIDE_PASS == 5
    vec_store(film, to, traceshaft_blend(w, t, o, behind, q, s, v, c, x, y));
#elif WIDE_PASS == 6
    uint mass[6] = {}, r[bsdfwide_size] = {};
    traceprobe_cell(w, t, o, lut, behind, e.turn, s, r, q, v, l, mass, film, y * e.width + x, to);
#elif WIDE_PASS == 7
    tracereservoir_pixelSeed(w, t, o, lut, v, s, l, c, film, to, x, y, e.turn);
#elif WIDE_PASS == 8
    static_assert(bsdfwide_size == 512 && tracepick_head == 64 && tracepick_span == 16 && tracepick_ways == 64, "pick ABI");
    uint r[bsdfwide_size] = {};
    for (uint j = 0; j < bsdfwide_size; j++) s[j] = behind[j];
    for (uint j = 0; j < 16; j++) v[j] = behind[bsdfwide_size + j];
    float pitch = real_of(behind[bsdfwide_size + 16]);
    device uint *p = film + to;
    for (uint j = 0; j < e.words; j++) p[j] = behind[bsdfwide_size + 17 + j];
    ulong seed = num_hash2(num_hash2(word64(o, traceplan_seed, traceplan_size), p[tracepick_yAt] * o[0] + p[tracepick_xAt]), 0x51a7e1du);
    if (x < e.turn) tracepick_lamp(p, tracepick_head + x * tracepick_span, w, t, o, s, r, q, v, l, seed);
    else if (x == e.turn) {
        if (w[24]) tracepick_sky(p, w, t, o, s, r, q, v, l, seed);
    } else tracepick_paths(p, w, t, o, lut, s, r, q, v, l, pitch, seed, x - e.turn - 1, x - e.turn);
#endif
    if (reach.failed) failed = reach.failed;
#else
    device Kept &kept = *(device Kept *)(states + (here.y * e.tile + here.x) * WIDE_STATE);
    uint b[WIDE_SUMS] = {}, p[tracepath_size] = {}, s[bsdfwide_size] = {}, r[bsdfwide_size] = {}, q[tracestack_size * 2] = {}, v[16] = {}, l[tracelamp_lampSize] = {}, k[64] = {};
    tracewide_Pixel z = {};
#define ALL w, t, lut, o, digits, plate, (thread uint *)p, (thread uint *)s, (thread uint *)r, (thread uint *)q, (thread uint *)v, (thread uint *)l, (thread uint *)k, (thread uint *)b, film, to, x, y, z
    bool on;
    if (e.first) {
        z = kept.rest;
        on = z.count != 0;
        for (uint i = 0; i < WIDE_SUMS; i++) b[i] = kept.sums[i];
    } else on = tracewide_pixel_start(ALL);
    if (on) tracewide_pixel_step(ALL, e.first + e.count);
    if (reach.failed) failed = reach.failed;
    if (!e.last) {
        for (uint i = 0; i < WIDE_SUMS; i++) kept.sums[i] = b[i];
        kept.rest = z;
    } else if (on) tracewide_pixel_finish(ALL);
#endif
}

// Successive passes alternate between two full images. Preserve normals,
// depth and surface ids between denoising passes.
kernel void wide_filter(constant uint *plan [[buffer(0)]], device const uint *src [[buffer(1)]],
                        device const uint *geo [[buffer(2)]], device uint *out [[buffer(3)]],
                        constant uint &pass [[buffer(4)]], constant uint &photons [[buffer(5)]],
                        uint2 at [[thread_position_in_grid]]) {
    Plan o = {plan, traceplan_size};
    if (photons) {
        if (pass < 2) tracephoton_gatherPixel(src, geo, o[0], o[1], pass == 1, out, at.x, at.y);
        else tracephoton_minglePixel(src, geo, o[0], o[1], pass == 3, out, at.x, at.y);
    } else {
        const uint p = (at.y * o[0] + at.x) * 18;
        if (pass + 1 < o[6]) for (uint j = 8; j < 18; j++) out[p + j] = src[p + j];
        trace_denoise(src, o, out, p, at.x, at.y, pass);
    }
}
