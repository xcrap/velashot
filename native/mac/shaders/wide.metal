// Made by translate.py from wide_core.metal and the packages below. Do not edit:
// change those and run it again.
// from 4af955200d9b605edbe8e835268e677569472ff2: bsdf bsdfcloth bsdffiber bsdffuzz bsdfwide light lightdome lightstar lighttree material materialvolume num oidn pyronoise pyrotile scene texture trace traceair tracefire tracegrain tracelamp tracelens tracemap tracemist tracepane tracepath tracephoton tracepick traceplan traceprobe tracereservoir traceshaft traceskin tracesmokebox tracesmokefine tracesmokejet tracesmokelamp tracesmokelobe tracesmokemany tracesmokewalk tracesmokewet tracestack tracestellar tracesurface traceveil tracevolume traceweather tracewide vec world worldcast worldwide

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

constant uint bsdffiber_axisAt = 37u;
constant uint bsdffiber_bulkAt = 9u;
constant uint bsdffiber_chordAt = 25u;
constant uint bsdffiber_clipAt = 17u;
constant uint bsdffiber_cosineAt = 15u;
constant uint bsdffiber_diffuseAt = 19u;
constant uint bsdffiber_first = 9u;
constant uint bsdffiber_normalAt = 6u;
constant uint bsdffiber_offset = 10u;
constant uint bsdffiber_opticalAt = 3u;
constant uint bsdffiber_panelsAt = 20u;
constant uint bsdffiber_radialAt = 0u;
constant uint bsdffiber_ratioAt = 12u;
constant uint bsdffiber_returnAt = 48u;
constant uint bsdffiber_scaleAt = 16u;
constant uint bsdffiber_sineAt = 14u;
constant uint bsdffiber_sinesAt = 40u;
constant uint bsdffiber_size = 64u;
constant uint bsdffiber_step = 11u;
constant uint bsdffiber_tail = 6u;
constant uint bsdffiber_transverseAt = 18u;
constant uint bsdffiber_trt = 3u;
constant uint bsdffiber_tt = 0u;
constant uint bsdffiber_varianceAt = 13u;
constant uint bsdffiber_weightsAt = 21u;
constant uint bsdfwide_alphaX = 141u;
constant uint bsdfwide_alphaY = 142u;
constant uint bsdfwide_ao = 38u;
constant uint bsdfwide_around = 73u;
constant uint bsdfwide_base = 27u;
constant uint bsdfwide_bed = 72u;
constant uint bsdfwide_block = 1568u;
constant uint bsdfwide_boost = 111u;
constant uint bsdfwide_cached = 75u;
constant uint bsdfwide_cloth = 160u;
constant uint bsdfwide_clothPick = 172u;
constant uint bsdfwide_clothWidths = 164u;
constant uint bsdfwide_coat = 54u;
constant uint bsdfwide_coatBoost = 117u;
constant uint bsdfwide_coatFrame = 9u;
constant uint bsdfwide_coatIor = 150u;
constant uint bsdfwide_coatPick = 157u;
constant uint bsdfwide_coatRough = 34u;
constant uint bsdfwide_coatTint = 147u;
constant uint bsdfwide_coatView = 99u;
constant uint bsdfwide_coatWiden = 35u;
constant uint bsdfwide_emission = 30u;
constant uint bsdfwide_f0 = 105u;
constant uint bsdfwide_f0d = 108u;
constant uint bsdfwide_fiberAt = 192u;
constant uint bsdfwide_film = 154u;
constant uint bsdfwide_footprint = 39u;
constant uint bsdfwide_forwardG = 145u;
constant uint bsdfwide_forwardShare = 146u;
constant uint bsdfwide_frame = 0u;
constant uint bsdfwide_front = 40u;
constant uint bsdfwide_fuzz = 152u;
constant uint bsdfwide_fuzzBase = 78400u;
constant uint bsdfwide_fuzzPick = 153u;
constant uint bsdfwide_fuzzTerms = 126u;
constant uint bsdfwide_fuzzTint = 123u;
constant uint bsdfwide_geometric = 24u;
constant uint bsdfwide_gloss = 155u;
constant uint bsdfwide_glossPick = 156u;
constant uint bsdfwide_hair = 161u;
constant uint bsdfwide_headings = 5u;
constant uint bsdfwide_kd = 102u;
constant uint bsdfwide_level = 41u;
constant uint bsdfwide_local = 21u;
constant uint bsdfwide_lock = 74u;
constant uint bsdfwide_look = 69u;
constant uint bsdfwide_matte = 151u;
constant uint bsdfwide_metal = 36u;
constant uint bsdfwide_object = 70u;
constant uint bsdfwide_path = 120u;
constant uint bsdfwide_pile = 163u;
constant uint bsdfwide_point = 18u;
constant uint bsdfwide_rock = 162u;
constant uint bsdfwide_rough = 33u;
constant uint bsdfwide_scratch = 448u;
constant uint bsdfwide_size = 512u;
constant uint bsdfwide_spot = 55u;
constant uint bsdfwide_strand = 46u;
constant uint bsdfwide_swatch = 51u;
constant uint bsdfwide_tail = 129u;
constant uint bsdfwide_tailD = 132u;
constant uint bsdfwide_through = 158u;
constant uint bsdfwide_tissue = 44u;
constant uint bsdfwide_triangle = 71u;
constant uint bsdfwide_under = 114u;
constant uint bsdfwide_view = 96u;
constant uint bsdfwide_water = 37u;
constant uint bsdfwide_weft = 48u;
constant uint bsdfwide_weftBoost = 138u;
constant uint bsdfwide_weftF0 = 135u;
constant uint bsdfwide_weftMix = 159u;
constant uint bsdfwide_weftRough = 50u;
constant uint bsdfwide_weftShare = 49u;
constant uint bsdfwide_weftX = 143u;
constant uint bsdfwide_weftY = 144u;
constant uint light_areaAt = 19u;
constant uint light_axisAt = 13u;
constant uint light_centerAt = 4u;
constant uint light_deltaAt = 8u;
constant uint light_densityAt = 7u;
constant uint light_domeLight = 0xFFFFFFFFu;
constant uint light_doorUAt = 22u;
constant uint light_doorVAt = 23u;
constant uint light_dualUAt = 32u;
constant uint light_dualVAt = 35u;
constant uint light_farAt = 6u;
constant uint light_frontAt = 29u;
constant uint light_glossAt = 27u;
constant uint light_groupAt = 2u;
constant uint light_highAt = 39u;
constant uint light_ignoreAt = 3u;
constant uint light_innerAt = 20u;
constant uint light_kindAt = 0u;
constant uint light_lastAt = 10u;
constant uint light_lightAt = 3u;
constant uint light_mapAt = 26u;
constant uint light_maskAt = 1u;
constant uint light_numberAt = 9u;
constant uint light_outerAt = 21u;
constant uint light_photonsAt = 30u;
constant uint light_powerAt = 16u;
constant uint light_radiusAt = 25u;
constant uint light_sampleSize = 16u;
constant uint light_scatterAt = 28u;
constant uint light_size = 48u;
constant uint light_softAt = 24u;
constant uint light_tableCounts = 18u;
constant uint light_tableDome = 1u;
constant uint light_tableFar = 2u;
constant uint light_tableFarCount = 14u;
constant uint light_tableFarList = 13u;
constant uint light_tableHead = 24u;
constant uint light_tableList = 6u;
constant uint light_tableLocal = 21u;
constant uint light_tableMeetCount = 10u;
constant uint light_tableMeets = 9u;
constant uint light_tableNear = 3u;
constant uint light_tablePicked = 4u;
constant uint light_tableProbes = 17u;
constant uint light_tableRanks = 8u;
constant uint light_tableSeeds = 16u;
constant uint light_tableSunCount = 12u;
constant uint light_tableSuns = 11u;
constant uint light_tableTree = 7u;
constant uint light_uAt = 7u;
constant uint light_vAt = 10u;
constant uint light_wayAt = 0u;
constant uint light_wideAt = 38u;
constant uint lightdome_areasAt = 9u;
constant uint lightdome_cosinesAt = 10u;
constant uint lightdome_headSize = 16u;
constant uint lightdome_highAt = 1u;
constant uint lightdome_rowsAt = 8u;
constant uint lightdome_smoothAt = 4u;
constant uint lightdome_strengthAt = 2u;
constant uint lightdome_sumsAt = 7u;
constant uint lightdome_turnAt = 3u;
constant uint lightdome_wideAt = 0u;
constant uint lightstar_activityAt = 12u;
constant uint lightstar_capAt = 23u;
constant uint lightstar_churnAt = 21u;
constant uint lightstar_dustAt = 8u;
constant uint lightstar_electronsAt = 7u;
constant uint lightstar_filterAt = 20u;
constant uint lightstar_hydrogenAt = 9u;
constant uint lightstar_powerAt = 16u;
constant uint lightstar_skyAt = 10u;
constant uint lightstar_thickAt = 11u;
constant uint lightstar_timeAt = 22u;
constant uint lighttree_size = 16u;
constant uint material_albedo = 0u;
constant uint material_albedoMap = 88u;
constant uint material_alphaCutoff = 87u;
constant uint material_alphaMap = 94u;
constant uint material_anisotropy = 12u;
constant uint material_anisotropyMask = 112u;
constant uint material_aoMap = 98u;
constant uint material_aoStrength = 85u;
constant uint material_aoStrengthMask = 121u;
constant uint material_baseIor = 5u;
constant uint material_baseIorMask = 106u;
constant uint material_clearcoat = 6u;
constant uint material_clearcoatMask = 100u;
constant uint material_coatColor = 20u;
constant uint material_coatColorMask = 103u;
constant uint material_coatIor = 8u;
constant uint material_coatIorMask = 101u;
constant uint material_coatNormalMap = 95u;
constant uint material_coatNormalStrength = 23u;
constant uint material_coatNormalStrengthMask = 102u;
constant uint material_coatRoughness = 7u;
constant uint material_coatRoughnessMap = 96u;
constant uint material_coverWarp = 129u;
constant uint material_coverWeft = 130u;
constant uint material_crevice = 139u;
constant uint material_creviceColor = 141u;
constant uint material_creviceRadius = 140u;
constant uint material_diffuseRoughness = 13u;
constant uint material_diffuseRoughnessMask = 108u;
constant uint material_diffuseTransmission = 15u;
constant uint material_diffuseTransmissionMask = 115u;
constant uint material_dispersion = 41u;
constant uint material_dualScattering = 79u;
constant uint material_emission = 9u;
constant uint material_emissiveMap = 93u;
constant uint material_fiber = 70u;
constant uint material_fiberSurface = 135u;
constant uint material_fiberThrough = 133u;
constant uint material_fiberThroughRoughness = 134u;
constant uint material_fiberTint = 136u;
constant uint material_filmIor = 29u;
constant uint material_filmSigma = 30u;
constant uint material_filmThickness = 28u;
constant uint material_filmThicknessMask = 113u;
constant uint material_fire = 69u;
constant uint material_flipNormalY = 83u;
constant uint material_forwardG = 131u;
constant uint material_forwardWeight = 132u;
constant uint material_fuzzColor = 24u;
constant uint material_fuzzColorMask = 111u;
constant uint material_fuzzRoughness = 27u;
constant uint material_fuzzRoughnessMask = 110u;
constant uint material_fuzzWeight = 14u;
constant uint material_fuzzWeightMask = 109u;
constant uint material_grain = 59u;
constant uint material_grimeAmount = 154u;
constant uint material_grimeBase = 159u;
constant uint material_grimeColor = 155u;
constant uint material_grimeHeight = 158u;
constant uint material_hair = 71u;
constant uint material_heightMap = 99u;
constant uint material_heightScale = 86u;
constant uint material_heightScaleMask = 122u;
constant uint material_holdout = 54u;
constant uint material_indexBits = 4095u;
constant uint material_invertBit = 0x40000u;
constant uint material_ior = 38u;
constant uint material_iorMask = 118u;
constant uint material_lightGroup = 58u;
constant uint material_majorant = 169u;
constant uint material_matteGroup = 57u;
constant uint material_melaninRandom = 77u;
constant uint material_meshUvBit = 0x400000u;
constant uint material_metallic = 3u;
constant uint material_metallicMap = 91u;
constant uint material_metallicRoughnessMap = 92u;
constant uint material_microBump = 146u;
constant uint material_mottle = 144u;
constant uint material_normalMap = 89u;
constant uint material_normalStrength = 82u;
constant uint material_normalStrengthMask = 107u;
constant uint material_phaseG = 49u;
constant uint material_printColor = 65u;
constant uint material_printMix = 68u;
constant uint material_priority = 51u;
constant uint material_reflectionSet = 56u;
constant uint material_replaceBit = 0x80000u;
constant uint material_roughness = 4u;
constant uint material_roughnessBreakup = 145u;
constant uint material_roughnessMap = 90u;
constant uint material_roughnessRandom = 78u;
constant uint material_shadowGroup = 55u;
constant uint material_sigmaA = 43u;
constant uint material_sigmaS = 46u;
constant uint material_specularAa = 31u;
constant uint material_specularTint = 17u;
constant uint material_specularTintMask = 105u;
constant uint material_specularWeight = 16u;
constant uint material_specularWeightMask = 104u;
constant uint material_streakAmount = 160u;
constant uint material_streakScale = 161u;
constant uint material_subsurface = 32u;
constant uint material_subsurfaceAnisotropy = 37u;
constant uint material_subsurfaceMask = 114u;
constant uint material_subsurfaceRadius = 33u;
constant uint material_subsurfaceWalk = 36u;
constant uint material_textureScale = 61u;
constant uint material_textureStrength = 60u;
constant uint material_thinThickness = 50u;
constant uint material_topAmount = 148u;
constant uint material_topColor = 149u;
constant uint material_topRoughness = 152u;
constant uint material_topThreshold = 153u;
constant uint material_transformBit = 0x10000000u;
constant uint material_transmission = 39u;
constant uint material_transmissionMask = 116u;
constant uint material_transmissionRoughness = 40u;
constant uint material_transmissionRoughnessMask = 117u;
constant uint material_transparentShadows = 52u;
constant uint material_triplanarBit = 0x200000u;
constant uint material_triplanarScale = 81u;
constant uint material_uvScale = 80u;
constant uint material_volume = 162u;
constant uint material_volumeAbsorb = 174u;
constant uint material_volumeAbsorbBase = 171u;
constant uint material_volumeBackG = 183u;
constant uint material_volumeBackWeight = 182u;
constant uint material_volumeCenter = 166u;
constant uint material_volumeEmit = 180u;
constant uint material_volumeEmitColor = 177u;
constant uint material_volumeFrost = 187u;
constant uint material_volumeG = 181u;
constant uint material_volumeHalf = 163u;
constant uint material_volumeLit = 184u;
constant uint material_volumeScatter = 170u;
constant uint material_volumeScatters = 186u;
constant uint material_volumeSteps = 185u;
constant uint material_wear = 62u;
constant uint material_wearMask = 119u;
constant uint material_weatherScale = 147u;
constant uint material_weathering = 63u;
constant uint material_weatheringMask = 120u;
constant uint material_weaveWarp = 123u;
constant uint material_weftAnisotropy = 128u;
constant uint material_weftRoughness = 127u;
constant uint material_weftTint = 124u;
constant uint material_wetness = 64u;
constant uint material_wetnessMap = 97u;
constant uint material_wetnessMeshUv = 84u;
constant uint materialvolume_head = 16u;
constant uint oidn_front = 3u;
constant uint oidn_guides = 8u;
constant uint pyronoise_LOW32 = 0xFFFFFFFFu;
constant uint pyrotile_LOW32 = 0xFFFFFFFFu;
constant uint texture_channels = 2u;
constant float texture_coordMax = 134217728.0f;
constant uint texture_head = 8u;
constant uint texture_height = 1u;
constant uint texture_levels = 5u;
constant uint texture_width = 0u;
constant uint trace_coverageAt = 94u;
constant uint trace_depthAt = 144u;
constant uint trace_marked = 11u;
constant uint trace_normalAt = 95u;
constant uint tracefire_coals = 3u;
constant uint tracefire_coupled = 7u;
constant uint tracefire_flameClose = 1u;
constant uint tracefire_flameOpen = 0u;
constant uint tracefire_model = 4u;
constant uint tracefire_nextFire = 5u;
constant uint tracefire_scatter = 2u;
constant uint tracelamp_diffuseAt = 16u;
constant uint tracelamp_glossyAt = 19u;
constant uint tracelamp_groupAt = 14u;
constant uint tracelamp_ignoreAt = 15u;
constant uint tracelamp_lampSize = 96u;
constant uint tracelamp_lightAt = 3u;
constant uint tracelamp_meanAt = 22u;
constant uint tracelamp_moreAt = 23u;
constant uint tracelamp_room = 16u;
constant uint tracelamp_shareAt = 13u;
constant uint tracelamp_slot = 24u;
constant uint tracelamp_startAt = 10u;
constant uint tracelens_eye = 0u;
constant uint tracelens_focus = 13u;
constant uint tracelens_forward = 9u;
constant uint tracelens_radius = 14u;
constant uint tracelens_right = 3u;
constant uint tracelens_size = 16u;
constant uint tracelens_slope = 12u;
constant uint tracelens_up = 6u;
constant uint tracemap_spotNormal = 9u;
constant uint tracemap_spotPitch = 12u;
constant uint tracemap_spotPoint = 6u;
constant uint tracemap_spotScale = 13u;
constant uint tracemist_boxFeather = 15u;
constant uint tracemist_boxHalf = 12u;
constant uint tracemist_boxShift = 9u;
constant uint tracemist_center = 9u;
constant uint tracemist_extinction = 15u;
constant uint tracemist_folds = 22u;
constant uint tracemist_roll = 21u;
constant uint tracemist_seed = 23u;
constant uint tracemist_source = 18u;
constant uint tracemist_travel = 12u;
constant uint tracepane_broadAt = 23u;
constant uint tracepane_colorAt = 28u;
constant uint tracepane_dualX = 12u;
constant uint tracepane_dualY = 15u;
constant uint tracepane_dustAt = 26u;
constant uint tracepane_edgeX = 3u;
constant uint tracepane_filmAt = 31u;
constant uint tracepane_indexAt = 18u;
constant uint tracepane_legAt = 22u;
constant uint tracepane_mapAt = 27u;
constant uint tracepane_origin = 0u;
constant uint tracepane_out = 9u;
constant uint tracepane_sigmaAt = 19u;
constant uint tracepane_signAt = 25u;
constant uint tracepane_slopeAt = 24u;
constant uint tracepane_turnAt = 32u;
constant uint tracepath_airLight = 73u;
constant uint tracepath_apparent = 50u;
constant uint tracepath_between = 144u;
constant uint tracepath_camera = 120u;
constant uint tracepath_caustic = 42u;
constant uint tracepath_chain = 46u;
constant uint tracepath_chainTint = 47u;
constant uint tracepath_depth = 66u;
constant uint tracepath_diff = 28u;
constant uint tracepath_diffPart = 31u;
constant uint tracepath_ends = 2u;
constant uint tracepath_fireShare = 57u;
constant uint tracepath_fogDist = 44u;
constant uint tracepath_fogHides = 45u;
constant uint tracepath_fogs = 43u;
constant uint tracepath_forkFrom = 85u;
constant uint tracepath_forkMask = 95u;
constant uint tracepath_forkWay = 88u;
constant uint tracepath_forkWeight = 91u;
constant uint tracepath_forkWidth = 94u;
constant uint tracepath_forked = 84u;
constant uint tracepath_free = 38u;
constant uint tracepath_from = 0u;
constant uint tracepath_gone = 40u;
constant uint tracepath_groups = 96u;
constant uint tracepath_id = 69u;
constant uint tracepath_image = 0xFFFFFFFDu;
constant uint tracepath_key = 54u;
constant uint tracepath_lambda = 17u;
constant uint tracepath_lastDist = 27u;
constant uint tracepath_lastGloss = 12u;
constant uint tracepath_lid = 151u;
constant uint tracepath_lidOn = 154u;
constant uint tracepath_lightFrom = 21u;
constant uint tracepath_lightNormal = 24u;
constant uint tracepath_limit = 37u;
constant uint tracepath_local = 70u;
constant uint tracepath_maskAt = 15u;
constant uint tracepath_matte = 82u;
constant uint tracepath_meter = 150u;
constant uint tracepath_minAlpha = 20u;
constant uint tracepath_mirrored = 155u;
constant uint tracepath_normal = 60u;
constant uint tracepath_passes = 0u;
constant uint tracepath_pdf = 16u;
constant uint tracepath_pitch = 56u;
constant uint tracepath_receiver = 41u;
constant uint tracepath_rough = 67u;
constant uint tracepath_sample = 55u;
constant uint tracepath_scatters = 52u;
constant uint tracepath_second = 68u;
constant uint tracepath_size = 158u + 1u;
constant uint tracepath_skip = 39u;
constant uint tracepath_skyLight = 76u;
constant uint tracepath_spotAt = 83u;
constant uint tracepath_spread = 18u;
constant uint tracepath_sum = 9u;
constant uint tracepath_sumAfter = 34u;
constant uint tracepath_through = 79u;
constant uint tracepath_time = 53u;
constant uint tracepath_tint = 63u;
constant uint tracepath_turns = 1u;
constant uint tracepath_way = 3u;
constant uint tracepath_weight = 6u;
constant uint tracepath_width = 19u;
constant uint tracephoton_bands = 576u;
constant uint tracephoton_pass = 592u;
constant uint tracephoton_size = 600u;
constant uint tracephoton_views = 560u;
constant uint tracepick_clearAt = 13u;
constant uint tracepick_coatShareAt = 10u;
constant uint tracepick_diffuseAt = 4u;
constant uint tracepick_farAt = 10u;
constant uint tracepick_flagsAt = 2u;
constant uint tracepick_glossAt = 7u;
constant uint tracepick_grid = 4u;
constant uint tracepick_head = 64u;
constant uint tracepick_lampAt = 0u;
constant uint tracepick_listedAt = 33u;
constant uint tracepick_othersAt = 43u;
constant uint tracepick_passAt = 14u;
constant uint tracepick_skyDiffuseAt = 37u;
constant uint tracepick_skyGlossAt = 40u;
constant uint tracepick_skyRays = 32u;
constant uint tracepick_span = 16u;
constant uint tracepick_ways = 64u;
constant uint tracepick_xAt = 50u;
constant uint tracepick_yAt = 51u;
constant uint traceplan_adaptive = 74u;
constant uint traceplan_airAbsorb = 113u;
constant uint traceplan_airBase = 125u;
constant uint traceplan_airBilateral = 121u;
constant uint traceplan_airBoxed = 128u;
constant uint traceplan_airCenter = 129u;
constant uint traceplan_airDistance = 115u;
constant uint traceplan_airEquiangular = 120u;
constant uint traceplan_airFalloff = 124u;
constant uint traceplan_airFeather = 135u;
constant uint traceplan_airFrequency = 118u;
constant uint traceplan_airG = 114u;
constant uint traceplan_airHalf = 132u;
constant uint traceplan_airLayer = 1u;
constant uint traceplan_airLimit = 127u;
constant uint traceplan_airLobe = 123u;
constant uint traceplan_airLobeG = 122u;
constant uint traceplan_airLoop = 126u;
constant uint traceplan_airScatter = 112u;
constant uint traceplan_airSteps = 116u;
constant uint traceplan_airTime = 119u;
constant uint traceplan_airVariation = 117u;
constant uint traceplan_bladeAngle = 81u;
constant uint traceplan_blades = 80u;
constant uint traceplan_bounces = 3u;
constant uint traceplan_candidates = 88u;
constant uint traceplan_catsEye = 82u;
constant uint traceplan_clearShadows = 160u;
constant uint traceplan_closeCamera = 32u;
constant uint traceplan_contactLoss = 73u;
constant uint traceplan_contactRange = 72u;
constant uint traceplan_denoise = 6u;
constant uint traceplan_edgeSamples = 92u;
constant uint traceplan_exposure = 5u;
constant uint traceplan_filter = 167u;
constant uint traceplan_filterGlossy = 68u;
constant uint traceplan_firefly = 69u;
constant uint traceplan_fogBase = 98u;
constant uint traceplan_fogColor = 101u;
constant uint traceplan_fogDensity = 96u;
constant uint traceplan_fogFalloff = 97u;
constant uint traceplan_fogFrequency = 109u;
constant uint traceplan_fogG = 105u;
constant uint traceplan_fogLoop = 111u;
constant uint traceplan_fogMost = 100u;
constant uint traceplan_fogSkyBlend = 107u;
constant uint traceplan_fogSkyDistance = 106u;
constant uint traceplan_fogStart = 99u;
constant uint traceplan_fogSun = 104u;
constant uint traceplan_fogTime = 110u;
constant uint traceplan_fogVariation = 108u;
constant uint traceplan_groupLayer = 4u;
constant uint traceplan_guideLayer = 32u;
constant uint traceplan_height = 1u;
constant uint traceplan_layers = 77u;
constant uint traceplan_least = 75u;
constant uint traceplan_lightShare = 162u;
constant uint traceplan_mapPitch = 161u;
constant uint traceplan_matteLayer = 2u;
constant uint traceplan_neighbours = 89u;
constant uint traceplan_openCamera = 16u;
constant uint traceplan_past = 90u;
constant uint traceplan_photons = 70u;
constant uint traceplan_placeLayer = 8u;
constant uint traceplan_probeAt = 136u;
constant uint traceplan_probeCells = 140u;
constant uint traceplan_probeStep = 139u;
constant uint traceplan_samples = 2u;
constant uint traceplan_seed = 4u;
constant uint traceplan_shiftX = 86u;
constant uint traceplan_shiftY = 87u;
constant uint traceplan_simpleShadows = 163u;
constant uint traceplan_size = 192u;
constant uint traceplan_sky = 7u;
constant uint traceplan_skyPower = 67u;
constant uint traceplan_splitGlass = 71u;
constant uint traceplan_splits = 165u;
constant uint traceplan_squeeze = 83u;
constant uint traceplan_starLayer = 16u;
constant uint traceplan_starry = 166u;
constant uint traceplan_tiltX = 84u;
constant uint traceplan_tiltY = 85u;
constant uint traceplan_until = 48u;
constant uint traceplan_width = 0u;
constant uint traceplan_within = 170u;
constant uint traceplan_zenith = 64u;
constant uint traceprobe_face = 4u;
constant uint traceprobe_probeSize = 30u;
constant uint traceprobe_squares = 24u;
constant uint tracereservoir_about = 5u;
constant uint tracereservoir_chosenAt = 95u;
constant uint tracereservoir_each = 4u;
constant uint tracereservoir_fieldsAt = 0u;
constant uint tracereservoir_head = 2u;
constant float tracereservoir_step = 2.3283064365386963e-10f;
constant uint traceskin_found = 40u;
constant uint traceskin_other = 25u;
constant uint traceskin_place = 16u;
constant uint tracesmokebox_ALBEDO = 8u;
constant uint tracesmokebox_BOUNCES = 1u;
constant uint tracesmokebox_BRICKS = 4u;
constant uint tracesmokebox_CELL = 70u;
constant uint tracesmokebox_CLOSE = 1u;
constant uint tracesmokebox_COALS = 3u;
constant uint tracesmokebox_CORNER = 64u;
constant uint tracesmokebox_DETAIL = 13u;
constant uint tracesmokebox_DROPLET = 12u;
constant uint tracesmokebox_FEATHER = 15u;
constant uint tracesmokebox_FINE = 71u;
constant uint tracesmokebox_FLAGS = 0u;
constant float tracesmokebox_FLAT = 0.07957747154594767f;
constant uint tracesmokebox_GEE = 11u;
constant uint tracesmokebox_GROUND = 28u;
constant uint tracesmokebox_HEAT = 1u;
constant uint tracesmokebox_HIGH = 51u;
constant uint tracesmokebox_HIT = 15u;
constant uint tracesmokebox_KIND = 4u;
constant uint tracesmokebox_LAMPS = 32u;
constant uint tracesmokebox_LIGHT = 2u;
constant uint tracesmokebox_LOW = 48u;
constant uint tracesmokebox_LOW32 = 0xFFFFFFFFu;
constant uint tracesmokebox_MEAN = 19u;
constant uint tracesmokebox_MOST = 16u;
constant uint tracesmokebox_NEXT = 5u;
constant uint tracesmokebox_OPEN = 0u;
constant uint tracesmokebox_ORDERS = 6u;
constant uint tracesmokebox_PEAKS = 7u;
constant uint tracesmokebox_PHASE = 56u;
constant uint tracesmokebox_RATE = 67u;
constant uint tracesmokebox_SCRATCH = 64u;
constant uint tracesmokebox_SECONDS = 14u;
constant uint tracesmokebox_SEED = 0u;
constant uint tracesmokebox_SETTINGS = 6u;
constant uint tracesmokebox_SHADOWS = 74u;
constant uint tracesmokebox_SHAPES = 73u;
constant uint tracesmokebox_SKY = 24u;
constant uint tracesmokebox_SOME = 54u;
constant uint tracesmokebox_STILL = 2u;
constant uint tracesmokebox_SUM = 11u;
constant uint tracesmokebox_SUN = 16u;
constant uint tracesmokebox_SUNLIGHT = 20u;
constant uint tracesmokebox_SUNNY = 3u;
constant uint tracesmokebox_TURN = 5u;
constant uint tracesmokebox_WET = 7u;
constant uint tracesmokebox_billowing = 8u;
constant uint tracesmokebox_combustion = 2048u;
constant uint tracesmokebox_impact = 256u;
constant uint tracesmokebox_steamOnly = 32u;
constant uint tracesmokefine_CLOSE = 4u;
constant uint tracesmokefine_FIELD = 40u;
constant uint tracesmokefine_FLOW = 6u;
constant uint tracesmokefine_LIGHT = 7u;
constant uint tracesmokefine_MAPS = 1u;
constant uint tracesmokefine_OPEN = 0u;
constant float tracesmokefine_PERIOD = 144.0f;
constant uint tracesmokefine_RADIUS = 8u;
constant uint tracesmokefine_SHIFT = 12u;
constant uint tracesmokefine_TAP = 24u;
constant uint tracesmokefine_TILE = 10u;
constant uint tracesmokefine_TURN = 9u;
constant uint tracesmokejet_ABSORBS = 9u;
constant uint tracesmokejet_ACTIVE = 21u;
constant uint tracesmokejet_AXIS = 3u;
constant uint tracesmokejet_CELLS = 14u;
constant uint tracesmokejet_CORE = 13u;
constant uint tracesmokejet_FAR = 7u;
constant uint tracesmokejet_LENGTH = 8u;
constant uint tracesmokejet_MOST = 4u;
constant uint tracesmokejet_NEAR = 6u;
constant uint tracesmokejet_ORIGIN = 0u;
constant uint tracesmokejet_PAIR = 48u;
constant uint tracesmokejet_POSE = 28u;
constant uint tracesmokejet_P_ABSORBS = 12u;
constant uint tracesmokejet_P_AXIS = 3u;
constant uint tracesmokejet_P_CELLS = 14u;
constant uint tracesmokejet_P_CLOCK = 15u;
constant uint tracesmokejet_P_CORE = 13u;
constant uint tracesmokejet_P_FAR = 10u;
constant uint tracesmokejet_P_LENGTH = 11u;
constant uint tracesmokejet_P_LIGHT = 6u;
constant uint tracesmokejet_P_NEAR = 9u;
constant uint tracesmokejet_P_SHEATH = 16u;
constant uint tracesmokejet_P_SPEED = 19u;
constant uint tracesmokejet_P_X = 20u;
constant uint tracesmokejet_P_Y = 23u;
constant uint tracesmokejet_RADIANCE = 10u;
constant uint tracesmokejet_ROW = 24u;
constant uint tracesmokejet_SEED = 15u;
constant uint tracesmokejet_SHEATH = 18u;
constant uint tracesmokejet_SPEED = 17u;
constant uint tracesmokejet_TIME = 16u;
constant uint tracesmokelamp_AREA = 3u;
constant uint tracesmokelamp_AXIS = 4u;
constant uint tracesmokelamp_DOOR_U = 21u;
constant uint tracesmokelamp_DOOR_V = 22u;
constant uint tracesmokelamp_FLUX = 8u;
constant uint tracesmokelamp_FRONT = 19u;
constant uint tracesmokelamp_HIGH = 32u;
constant uint tracesmokelamp_INNER = 11u;
constant uint tracesmokelamp_KIND = 18u;
constant uint tracesmokelamp_OUTER = 7u;
constant uint tracesmokelamp_PACKED = 10u;
constant uint tracesmokelamp_PLACE = 0u;
constant uint tracesmokelamp_PROFILE = 20u;
constant uint tracesmokelamp_ROW = 24u;
constant uint tracesmokelamp_SOFT = 23u;
constant uint tracesmokelamp_TABLE = 1024u;
constant uint tracesmokelamp_U = 12u;
constant uint tracesmokelamp_V = 15u;
constant uint tracesmokelamp_WIDE = 32u;
constant uint tracesmokemany_OWN = 27u;
constant uint tracesmokemany_SEEN = 24u;
constant float tracesmokewalk_NEVER = 3e+38f;
constant uint tracesmokewet_AROUND = 16u;
constant uint tracesmokewet_BEAM = 6u;
constant uint tracesmokewet_BLOCKED_AT = 10u;
constant uint tracesmokewet_EARLY = 0u;
constant uint tracesmokewet_FIRST = 9u;
constant uint tracesmokewet_FLOW_AT = 8u;
constant uint tracesmokewet_GROUPS = 1u;
constant uint tracesmokewet_JETS = 2u;
constant uint tracesmokewet_JETS_AT = 3u;
constant uint tracesmokewet_LAMPS = 4u;
constant uint tracesmokewet_LAMPS_AT = 5u;
constant uint tracesmokewet_LAYERS = 0u;
constant uint tracesmokewet_ORDERS_AT = 7u;
constant uint tracesmokewet_PACKETS = 11u;
constant uint tracesmokewet_POWER = 15u;
constant uint tracesmokewet_TABLES_AT = 6u;
constant uint tracesmokewet_TAIL = 3u;
constant uint tracesmokewet_WORDS = 9u;
constant uint tracesmokewet_ZENITH = 12u;
constant uint tracestack_ids = 1u;
constant uint tracestack_looks = 17u;
constant uint tracestack_most = 8u;
constant uint tracestack_none = 0xFFFFFFFFu;
constant uint tracestack_ranks = 9u;
constant uint tracestack_size = 25u;
constant uint tracesurface_bumps = 476u;
constant uint tracesurface_coatUv = 470u;
constant uint tracesurface_edgeA = 454u;
constant uint tracesurface_edgeB = 457u;
constant uint tracesurface_forward = 6u;
constant uint tracesurface_mapPixel = 10u;
constant uint tracesurface_mapsUv = 464u;
constant uint tracesurface_pixel = 9u;
constant uint tracesurface_right = 0u;
constant uint tracesurface_triScale = 480u;
constant uint tracesurface_up = 3u;
constant uint tracesurface_uv0 = 448u;
constant uint tracesurface_uvA = 450u;
constant uint tracesurface_uvB = 452u;
constant uint tracesurface_wayAt = 460u;
constant float traceveil_endScale = 0.9999961853027344f;
constant uint tracevolume_bricksAt = 15u;
constant uint tracevolume_budget = 18u;
constant uint tracevolume_cell = 0u;
constant uint tracevolume_delta = 12u;
constant uint tracevolume_end = 16u;
constant float tracevolume_endless = 3e+38f;
constant uint tracevolume_field = 24u;
constant uint tracevolume_floorRate = 20u;
constant uint tracevolume_glows = 32u;
constant uint tracevolume_heading = 28u;
constant uint tracevolume_hullCountAt = 20u;
constant uint tracevolume_hullSize = 8u;
constant uint tracevolume_hullsAt = 19u;
constant uint tracevolume_key = 31u;
constant uint tracevolume_last = 6u;
constant uint tracevolume_next = 9u;
constant uint tracevolume_now = 15u;
constant uint tracevolume_origin = 25u;
constant uint tracevolume_rate = 17u;
constant uint tracevolume_rateScale = 22u;
constant uint tracevolume_reach = 19u;
constant uint tracevolume_scatterScale = 21u;
constant uint tracevolume_simpleScatters = 6u;
constant uint tracevolume_stride = 3u;
constant uint tracevolume_table = 23u;
constant uint tracevolume_walkSize = 40u + 1u;
constant uint tracewide_extra = 40u;
constant uint tracewide_arena = tracewide_extra + 40u;
constant uint tracewide_guide = 20u;
constant uint tracewide_top = 8u;
constant uint worldcast_none = 0xFFFFFFFFu;
constant uint worldwide_clearSize = 16u;
constant uint worldwide_derived = 188u;
constant uint worldwide_extraAlpha = 61u;
constant uint worldwide_extraBits = 27u;
constant uint worldwide_extraClose = 43u;
constant uint worldwide_extraCloseNormal = 52u;
constant uint worldwide_extraColor = 6u;
constant uint worldwide_extraDelta = 37u;
constant uint worldwide_extraSource = 28u;
constant uint worldwide_extraTangent = 15u;
constant uint worldwide_hasCards = 4096u;
constant uint worldwide_hasColor = 2u;
constant uint worldwide_hasPaint = 8u;
constant uint worldwide_hasSweep = 16u;
constant uint worldwide_hasTangent = 4u;
constant uint worldwide_hasUv = 1u;
constant uint worldwide_hasVertexAlpha = 32u;
constant uint worldwide_hasVolume = 256u;
constant uint worldwide_indirect = 4u;
constant uint worldwide_isCard = 1u;
constant uint worldwide_isFibrous = 4u;
constant uint worldwide_isFrontOnly = 2u;
constant uint worldwide_isGlossOnly = 4u;
constant uint worldwide_isMasked = 1u;
constant uint worldwide_isPlain = 16u;
constant uint worldwide_isSheer = 8u;
constant uint worldwide_isShell = 8u;
constant uint worldwide_isWeathered = 2u;
constant uint worldwide_mistSize = 24u;
constant uint worldwide_objectDuty = 13u;
constant uint worldwide_objectGroom = 12u;
constant uint worldwide_objectInverse = 32u;
constant uint worldwide_objectKeys = 7u;
constant uint worldwide_objectLongest = 10u;
constant uint worldwide_objectLoss = 14u;
constant uint worldwide_objectMask = 2u;
constant uint worldwide_objectMaterial = 1u;
constant uint worldwide_objectPoses = 6u;
constant uint worldwide_objectRoll = 9u;
constant uint worldwide_objectShell = 15u;
constant uint worldwide_objectSize = 64u;
constant uint worldwide_onlySolid = 3u;
constant uint worldwide_paneSize = 48u;
constant uint worldwide_perTriangle = 0xFFFFFFFFu;
constant uint worldwide_primary = 1u;
constant uint worldwide_rock = 189u;
constant uint worldwide_shadow = 2u;
constant uint worldwide_surveyMap = 190u;
constant uint worldwide_surveyRect = 165u;

struct trace_Pair {
    float a;
    float b;
};

struct bsdf_Pair {
    float a;
    float b;
};

struct trace_Ray {
    float ox;
    float oy;
    float oz;
    float dx;
    float dy;
    float dz;
};

struct tracelens_Shot {
    float ox;
    float oy;
    float oz;
    float dx;
    float dy;
    float dz;
    float flux;
};

struct worldcast_Ray {
    float ox;
    float oy;
    float oz;
    float dx;
    float dy;
    float dz;
};

struct tracesurface_Side {
    float x;
    float y;
    float z;
    bool front;
};

struct light_Met {
    float t;
    uint light;
    bool found;
};

struct tracegrain_Relief {
    float x;
    float y;
    float z;
    float v;
};

struct traceair_Loop {
    float first;
    float second;
    float a;
    float b;
    float k;
};

struct tracestellar_Column {
    float px;
    float py;
    float pz;
    float dx;
    float dy;
    float dz;
    float start;
    float end;
};

struct tracepane_Met {
    float t;
    uint at;
};

struct tracesmokebox_Span {
    float start;
    float end;
};

struct tracefire_Span {
    float start;
    float end;
};

struct tracefire_Heat {
    float r;
    float g;
    float b;
    float a;
};

struct tracesmokebox_Phase {
    float narrow;
    float wide;
    float alpha;
    float share;
    float norm;
    float g;
    bool wet;
};

struct tracesmokefine_Clock {
    float a;
    float b;
    float blend;
    float size;
};

struct tracesmokebox_Four {
    float r;
    float g;
    float b;
    float a;
};

struct tracesmokefine_Skin {
    float sigma;
    float seam;
    float shell;
};

struct tracesmokejet_Span {
    float start;
    float end;
};

struct tracesmokelobe_Lobes {
    float narrow;
    float wide;
    float share;
};

struct tracesmokewet_Two {
    float wet;
    float all;
};

struct tracesmokelamp_Beam {
    float x;
    float y;
    float z;
    float far;
    float r;
    float g;
    float b;
};

struct tracesmokewet_Ray {
    uint block;
    uint s;
    uint f;
    float time;
};

struct tracesmokejet_Spot {
    float x;
    float y;
    float z;
    float r;
    float g;
    float b;
    float odds;
};

struct tracesmokewet_Look {
    uint kind;
    float ahead;
    bool project;
};

struct tracesmokemany_Lit {
    float x;
    float y;
    float z;
    float all;
    float turned;
};

struct traceair_Chord {
    float start;
    float end;
};

struct tracemist_Spot {
    float x;
    float y;
};

struct traceair_Fog {
    float r;
    float g;
    float b;
    float hides;
};

struct traceair_Bank {
    float dense;
    float above;
};

struct light_Glow {
    float r;
    float g;
    float b;
    float density;
};

struct texture_Tap {
    uint a;
    uint b;
    float t;
};

struct texture_Rgba {
    float r;
    float g;
    float b;
    float a;
};

struct tracemap_Uv {
    float x;
    float y;
    float ax;
    float ay;
    float bx;
    float by;
};

struct traceveil_Veil {
    float r;
    float g;
    float b;
    bool skipped;
};

struct materialvolume_Local {
    float scatter;
    float absorbR;
    float absorbG;
    float absorbB;
    float emitR;
    float emitG;
    float emitB;
};

struct traceveil_Event {
    uint from;
    float scale;
    float rates;
};

struct tracemap_Bump {
    float x;
    float y;
    float z;
    float length;
};

struct lighttree_Pick {
    uint light;
    float chance;
};

struct light_Portal {
    float width;
    float height;
    float x;
    float y;
    float z;
    float warp;
};

struct light_Edge {
    float x;
    float density;
};

struct bsdfwide_Bend {
    float x;
    float y;
    float z;
    float r;
    float g;
    float b;
    uint kind;
};

struct bsdffiber_Panel {
    float x;
    float y;
    float wx;
    float wy;
};

struct bsdfcloth_Widths {
    float along;
    float across;
    float throughAlong;
    float throughAcross;
};

struct bsdf_Value {
    float dr;
    float dg;
    float db;
    float sr;
    float sg;
    float sb;
    float pdf;
};

struct bsdfcloth_Pair {
    float surface;
    float through;
};

struct tracelens_Landing {
    float x;
    float y;
    float z;
};

static ulong num_hash(ulong x) {
    ulong z = x + 0x9E3779B97F4A7C15ul;
    z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ul;
    z = (z ^ (z >> 27u)) * 0x94D049BB133111EBul;
    return z ^ (z >> 31u);
}

static ulong num_hash2(ulong a, ulong b) {
    return num_hash(num_hash(a) ^ b);
}

static uint trace_missed() {
    return 0xFFFFFFFFu;
}

static uint tracewide_layerAt(uint layers, uint layer) {
    uint at = 18u;
    if (layer == traceplan_airLayer) {
        return at;
    }
    if ((layers & traceplan_airLayer) != 0u) {
        at = at + 9u;
    }
    if (layer == traceplan_matteLayer) {
        return at;
    }
    if ((layers & traceplan_matteLayer) != 0u) {
        at = at + 3u;
    }
    if (layer == traceplan_groupLayer) {
        return at;
    }
    if ((layers & traceplan_groupLayer) != 0u) {
        at = at + 24u;
    }
    if (layer == traceplan_placeLayer) {
        return at;
    }
    if ((layers & traceplan_placeLayer) != 0u) {
        at = at + 3u;
    }
    if (layer == traceplan_starLayer) {
        return at;
    }
    if ((layers & traceplan_starLayer) != 0u) {
        at = at + 1u;
    }
    if (layer == traceplan_guideLayer) {
        return at;
    }
    if ((layers & traceplan_guideLayer) != 0u) {
        at = at + oidn_guides + oidn_front;
    }
    return at;
}

template <typename O_>
static uint tracewide_wordsOf(O_ o) {
    if ((plan_word(o, traceplan_denoise) == 0u) && (plan_word(o, traceplan_layers) == 0u)) {
        return 3u;
    }
    return tracewide_layerAt(plan_word(o, traceplan_layers), 0u);
}

static uint trace_axes() {
    return 96u;
}

static uint trace_reverse(uint n) {
    uint x = ((n >> 1u) & 0x55555555u) | ((n & 0x55555555u) << 1u);
    x = ((x >> 2u) & 0x33333333u) | ((x & 0x33333333u) << 2u);
    x = ((x >> 4u) & 0x0F0F0F0Fu) | ((x & 0x0F0F0F0Fu) << 4u);
    x = ((x >> 8u) & 0x00FF00FFu) | ((x & 0x00FF00FFu) << 8u);
    return ((x >> 16u) & 0xFFFFu) | ((x & 0xFFFFu) << 16u);
}

static uint trace_scramble(uint n, uint seed) {
    uint x = n ^ (n * 0x3D20ADEAu);
    x = x + seed;
    x = x * (((seed >> 16u) & 0xFFFFu) | 1u);
    x = x ^ (x * 0x05526C56u);
    x = x ^ (x * 0x53A22864u);
    return x & 0xFFFFFFFFu;
}

template <typename DIGITS_>
far_call static trace_Pair trace_draw(DIGITS_ digits, ulong key, uint sample, uint dim) {
    if (dim + 1u >= trace_axes()) {
        ulong h = num_hash2(key + sample, dim);
        return trace_Pair{num_unit(h), num_unit(num_hash(h))};
    }
    ulong h = num_hash((key + (sample >> 10u)) ^ dim);
    uint at = (sample & 1023u) * trace_axes() + dim;
    uint a = trace_reverse(trace_scramble(digits[at], uint(h & 0xFFFFFFFFu)));
    uint b = trace_reverse(trace_scramble(digits[at + 1u], uint(h >> 32u)));
    return trace_Pair{(float(a) + 0.5f) * 2.3283064365386963e-10f, (float(b) + 0.5f) * 2.3283064365386963e-10f};
}

template <typename V_>
static float tracelens_real(V_ v, uint at) {
    return real_of(v[at]);
}

static float vec_length(float3 a) {
    return sqrt(vec_dot(a, a));
}

static float3 vec_unit(float3 a) {
    float n = vec_length(a);
    if (n < 1.2e-38f) {
        return float3(0.0f, 0.0f, 0.0f);
    }
    return vec_mul(a, 1.0f / n);
}

template <typename PLAN_, typename C_>
static void tracelens_aim(PLAN_ plan, float t, C_ c) {
    uint a = traceplan_openCamera;
    uint b = traceplan_closeCamera;
    float3 e = vec_mix(vec_load(plan, a), vec_load(plan, b), t);
    float3 p = vec_add(vec_load(plan, a), vec_mul(vec_load(plan, a + 9u), real_of(plan[a + 12u])));
    float3 q = vec_add(vec_load(plan, b), vec_mul(vec_load(plan, b + 9u), real_of(plan[b + 12u])));
    float3 f = vec_unit(vec_sub(vec_mix(p, q, t), e));
    float3 r = vec_mix(vec_load(plan, a + 3u), vec_load(plan, b + 3u), t);
    r = vec_unit(vec_sub(r, vec_mul(f, vec_dot(r, f))));
    vec_store(c, tracelens_eye, e);
    vec_store(c, tracelens_right, r);
    vec_store(c, tracelens_up, vec_cross(r, f));
    vec_store(c, tracelens_forward, f);
    c[tracelens_slope] = word_of(num_mix(real_of(plan[a + 13u]), real_of(plan[b + 13u]), t));
    c[tracelens_focus] = word_of(num_mix(real_of(plan[a + 12u]), real_of(plan[b + 12u]), t));
    c[tracelens_radius] = word_of(num_mix(real_of(plan[a + 14u]), real_of(plan[b + 14u]), t));
}

static float tracestellar_bellOffset(float u) {
    float x = (2.0f * u - 1.0f) * 0.9901f;
    float y = 0.0f - num_log(1.0f - x * x) / 0.147f;
    float a = 2.0f / (num_pi() * 0.147f) - 0.0735f * y;
    float k = 0.4165f * sqrt(2.0f * y / (sqrt(a * a + y) + a));
    if (x < 0.0f) {
        return 0.5f - k;
    }
    return 0.5f + k;
}

template <typename PLAN_>
static bool tracelens_special(PLAN_ plan) {
    if (plan[traceplan_blades] > 2u || real_of(plan[traceplan_catsEye]) > 0.0f || (real_of(plan[traceplan_squeeze]) != 1.0f)) {
        return true;
    }
    return (real_of(plan[traceplan_tiltX]) != 0.0f) || (real_of(plan[traceplan_tiltY]) != 0.0f) || (real_of(plan[traceplan_shiftX]) != 0.0f) || (real_of(plan[traceplan_shiftY]) != 0.0f);
}

static bsdf_Pair bsdf_disk(float a, float b) {
    uint q = uint(a * 4.0f + 0.5f);
    float r = (a * 4.0f - float(q)) * 1.5707963267948966f;
    float z = r * r;
    float s = 1.6059043836821613e-10f * z - 2.505210838544172e-08f;
    s = s * z + 2.7557319223985893e-06f;
    s = s * z - 0.0001984126984126984f;
    s = s * z + 0.008333333333333333f;
    s = s * z - 0.16666666666666666f;
    s = r + r * z * s;
    float c = 2.08767569878681e-09f * z - 2.755731922398589e-07f;
    c = c * z + 2.48015873015873e-05f;
    c = c * z - 0.001388888888888889f;
    c = c * z + 0.041666666666666664f;
    c = c * z - 0.5f;
    c = 1.0f + z * c;
    float k = sqrt(b);
    if ((q & 1u) == 1u) {
        float t = c;
        c = 0.0f - s;
        s = t;
    }
    if ((q & 2u) == 2u) {
        k = 0.0f - k;
    }
    return bsdf_Pair{c * k, s * k};
}

template <typename PLAN_>
static trace_Ray trace_primary(PLAN_ plan, float x, float y, float t, float a, float b) {
    float ex = num_mix(real_of(plan[16u]), real_of(plan[32u]), t);
    float ey = num_mix(real_of(plan[17u]), real_of(plan[33u]), t);
    float ez = num_mix(real_of(plan[18u]), real_of(plan[34u]), t);
    float p = real_of(plan[28u]);
    float q = real_of(plan[44u]);
    float fx = num_mix(real_of(plan[16u]) + real_of(plan[25u]) * p, real_of(plan[32u]) + real_of(plan[41u]) * q, t) - ex;
    float fy = num_mix(real_of(plan[17u]) + real_of(plan[26u]) * p, real_of(plan[33u]) + real_of(plan[42u]) * q, t) - ey;
    float fz = num_mix(real_of(plan[18u]) + real_of(plan[27u]) * p, real_of(plan[34u]) + real_of(plan[43u]) * q, t) - ez;
    float3 f = vec_unit(float3(fx, fy, fz));
    float3 r = vec_mix(vec_load(plan, 19u), vec_load(plan, 35u), t);
    r = vec_unit(vec_sub(r, vec_mul(f, vec_dot(r, f))));
    float3 u = vec_cross(r, f);
    float w = float(plan[0u]);
    float h = float(plan[1u]);
    float slope = num_mix(real_of(plan[29u]), real_of(plan[45u]), t) / h;
    float sx = (2.0f * x - w) * slope;
    float sy = (h - 2.0f * y) * slope;
    float dx = f.x + r.x * sx + u.x * sy;
    float dy = f.y + r.y * sx + u.y * sy;
    float dz = f.z + r.z * sx + u.z * sy;
    float lens = num_mix(real_of(plan[30u]), real_of(plan[46u]), t);
    if (lens > 0.0f) {
        bsdf_Pair spot = bsdf_disk(a, b);
        float px = spot.a * lens;
        float py = spot.b * lens;
        float ax = r.x * px + u.x * py;
        float ay = r.y * px + u.y * py;
        float az = r.z * px + u.z * py;
        float focus = num_mix(p, q, t);
        ex = ex + ax;
        ey = ey + ay;
        ez = ez + az;
        dx = dx * focus - ax;
        dy = dy * focus - ay;
        dz = dz * focus - az;
    }
    float k = 1.0f / sqrt(dx * dx + dy * dy + dz * dz);
    return trace_Ray{ex, ey, ez, dx * k, dy * k, dz * k};
}

template <typename PLAN_>
far_call static bsdf_Pair tracelens_pupil(PLAN_ plan, float a, float b) {
    uint n = plan[traceplan_blades];
    if (n < 3u) {
        return bsdf_disk(a, b);
    }
    float k = a * float(n);
    float i = num_floor(k);
    float turn = i / float(n) + real_of(plan[traceplan_bladeAngle]) / 360.0f;
    turn = turn - num_floor(turn);
    float after = turn + 1.0f / float(n);
    bsdf_Pair p = bsdf_disk(turn, 1.0f);
    bsdf_Pair q = bsdf_disk(after - num_floor(after), 1.0f);
    float s = sqrt(b);
    return bsdf_Pair{(p.a + (q.a - p.a) * (k - i)) * s, (p.b + (q.b - p.b) * (k - i)) * s};
}

template <typename PLAN_, typename C_>
static tracelens_Shot tracelens_ray(PLAN_ plan, C_ c, float x, float y, float t, float a, float b) {
    if (!tracelens_special(plan)) {
        trace_Ray q = trace_primary(plan, x, y, t, a, b);
        return tracelens_Shot{q.ox, q.oy, q.oz, q.dx, q.dy, q.dz, 1.0f};
    }
    float w = float(plan[traceplan_width]);
    float h = float(plan[traceplan_height]);
    float fx = (2.0f * x - w + 2.0f * real_of(plan[traceplan_shiftX]) * w) / h;
    float fy = (h - 2.0f * y + 2.0f * real_of(plan[traceplan_shiftY]) * h) / h;
    float k = real_of(c[tracelens_slope]);
    float3 r = vec_load(c, tracelens_right);
    float3 u = vec_load(c, tracelens_up);
    float3 axis = vec_add(vec_load(c, tracelens_forward), vec_add(vec_mul(r, fx * k), vec_mul(u, fy * k)));
    float3 e = vec_load(c, tracelens_eye);
    float wide = real_of(c[tracelens_radius]);
    float flux = 1.0f;
    float px = 0.0f;
    float py = 0.0f;
    if (wide > 0.0f) {
        float cat = real_of(plan[traceplan_catsEye]);
        if (cat > 0.0f) {
            float q = h / sqrt(w * w + h * h);
            float gx = fx * q;
            float gy = fy * q;
            float far = sqrt(gx * gx + gy * gy);
            q = num_min(0.6f * cat, 0.95f / num_max(far, 1e-06f));
            gx = gx * q;
            gy = gy * q;
            bsdf_Pair rim = tracelens_pupil(plan, a, 1.0f);
            float d2 = gx * gx + gy * gy;
            float along = rim.a * gx + rim.b * gy;
            if (plan[traceplan_blades] < 3u) {
                q = num_abs(along) * 0.5f;
                flux = sqrt(1.0f - 0.25f * d2 + q * q) - q;
                px = rim.a * sqrt(b) * flux - 0.5f * gx;
                py = rim.b * sqrt(b) * flux - 0.5f * gy;
            } else {
                q = rim.a * rim.a + rim.b * rim.b;
                flux = num_min(1.0f, (sqrt(along * along + q * (1.0f - d2)) - along) / q);
                px = rim.a * sqrt(b) * flux;
                py = rim.b * sqrt(b) * flux;
            }
            flux = flux * flux;
        } else {
            bsdf_Pair spot = tracelens_pupil(plan, a, b);
            px = spot.a;
            py = spot.b;
        }
        px = px / real_of(plan[traceplan_squeeze]) * wide;
        py = py * wide;
    }
    float lean = 1.0f - fx * k * num_tan(real_of(plan[traceplan_tiltY])) - fy * k * num_tan(real_of(plan[traceplan_tiltX]));
    float3 off = vec_add(vec_mul(r, px), vec_mul(u, py));
    float3 way = vec_unit(vec_sub(vec_mul(axis, real_of(c[tracelens_focus])), vec_mul(off, lean)));
    float3 from = vec_add(e, off);
    return tracelens_Shot{from.x, from.y, from.z, way.x, way.y, way.z, flux};
}

template <typename P_>
static void tracepath_ray(P_ p, float3 o, float3 d) {
    vec_store(p, tracepath_from, o);
    vec_store(p, tracepath_way, d);
}

static float3 tracepath_gray(float x) {
    return float3(x, x, x);
}

template <typename P_>
static void tracepath_put(P_ p, uint at, float x) {
    p[at] = word_of(x);
}

template <typename P_>
static float tracepath_real(P_ p, uint at) {
    return real_of(p[at]);
}

template <typename Q_>
static void tracestack_wipe(Q_ q, uint at) {
    q[at] = 0u;
}

template <typename Q_>
static bool tracestack_has(Q_ q, uint at, uint id) {
    for (uint i = 0u, i_end = q[at]; i < i_end; i++) {
        if (q[at + tracestack_ids + i] == id) {
            return true;
        }
    }
    return false;
}

template <typename Q_>
static void tracestack_shift(Q_ q, uint at, uint to, uint from) {
    q[at + tracestack_ids + to] = q[at + tracestack_ids + from];
    q[at + tracestack_ranks + to] = q[at + tracestack_ranks + from];
    q[at + tracestack_looks + to] = q[at + tracestack_looks + from];
}

template <typename Q_>
static void tracestack_write(Q_ q, uint at, uint i, uint id, uint rank, uint look) {
    q[at + tracestack_ids + i] = id;
    q[at + tracestack_ranks + i] = rank;
    q[at + tracestack_looks + i] = look;
}

template <typename Q_>
static void tracestack_enter(Q_ q, uint at, uint id, uint rank, uint look) {
    if (tracestack_has(q, at, id)) {
        return;
    }
    uint n = q[at];
    uint i = n;
    while (i > 0u && q[at + tracestack_ranks + i - 1u] > rank) {
        i = i - 1u;
    }
    if (n < tracestack_most) {
        uint j = n;
        while (j > i) {
            tracestack_shift(q, at, j, j - 1u);
            j = j - 1u;
        }
        tracestack_write(q, at, i, id, rank, look);
        q[at] = n + 1u;
    } else if (i == 0u) {
        return;
    } else if (rank > q[at + tracestack_ranks]) {
        for (uint j = 0u, j_end = i - 1u; j < j_end; j++) {
            tracestack_shift(q, at, j, j + 1u);
        }
        tracestack_write(q, at, i - 1u, id, rank, look);
    } else {
        tracestack_write(q, at, tracestack_most - 1u, id, rank, look);
    }
}

template <typename W_>
static uint tracestack_rankOf(W_ w, uint look) {
    return look_word(w, look, material_priority);
}

template <typename W_>
static float tracevolume_real(W_ w, uint at) {
    return real_of(w[at]);
}

template <typename W_>
static bool tracevolume_open(W_ w, uint look) {
    return (look_word(w, look, material_volume) != 0u) && !(real_of(look_word(w, look, material_ior)) > 1.0f);
}

template <typename W_>
static uint worldcast_lookOf(W_ w, worldcast_Hit h) {
    uint look = w[scene_word(w, 14u) + h.object * worldwide_objectSize + worldwide_objectMaterial];
    if (look == worldwide_perTriangle) {
        look = w[64u + h.triangle * 20u + 18u];
    }
    return scene_word(w, 4u) + look * scene_word(w, 10u);
}

template <typename W_>
static float worldcast_poseWord(W_ w, uint object, uint k, float time) {
    uint o = scene_word(w, 14u) + object * worldwide_objectSize;
    uint at = scene_word(w, 22u) + w[o + worldwide_objectPoses] * 12u + k;
    uint keys = w[o + worldwide_objectKeys];
    if (keys < 2u) {
        return real_of(w[at]);
    }
    float s = num_clamp01(time) * float(keys - 1u);
    uint i = uint(s);
    if (i > keys - 2u) {
        i = keys - 2u;
    }
    float a = real_of(w[at + i * 12u]);
    return a + (real_of(w[at + i * 12u + 12u]) - a) * (s - float(i));
}

template <typename W_>
static float3 worldcast_poseAxis(W_ w, uint object, uint axis, float time) {
    return float3(worldcast_poseWord(w, object, axis * 3u, time), worldcast_poseWord(w, object, axis * 3u + 1u, time), worldcast_poseWord(w, object, axis * 3u + 2u, time));
}

template <typename W_>
far_call static worldcast_Ray worldcast_inward(W_ w, uint object, float3 o, float3 d, float time) {
    uint rec = scene_word(w, 14u) + object * worldwide_objectSize;
    if (w[rec + worldwide_objectKeys] < 2u) {
        uint at = scene_word(w, 22u) + w[rec + worldwide_objectPoses] * 12u + 9u;
        float px = o.x - real_of(w[at]);
        float py = o.y - real_of(w[at + 1u]);
        float pz = o.z - real_of(w[at + 2u]);
        uint i = rec + worldwide_objectInverse;
        return worldcast_Ray{real_of(w[i]) * px + real_of(w[i + 1u]) * py + real_of(w[i + 2u]) * pz, real_of(w[i + 3u]) * px + real_of(w[i + 4u]) * py + real_of(w[i + 5u]) * pz, real_of(w[i + 6u]) * px + real_of(w[i + 7u]) * py + real_of(w[i + 8u]) * pz, real_of(w[i]) * d.x + real_of(w[i + 1u]) * d.y + real_of(w[i + 2u]) * d.z, real_of(w[i + 3u]) * d.x + real_of(w[i + 4u]) * d.y + real_of(w[i + 5u]) * d.z, real_of(w[i + 6u]) * d.x + real_of(w[i + 7u]) * d.y + real_of(w[i + 8u]) * d.z};
    }
    float3 x = worldcast_poseAxis(w, object, 0u, time);
    float3 y = worldcast_poseAxis(w, object, 1u, time);
    float3 z = worldcast_poseAxis(w, object, 2u, time);
    float3 a = vec_cross(y, z);
    float k = vec_dot(x, a);
    if (num_abs(k) < 1e-30f) {
        return worldcast_Ray{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }
    a = vec_mul(a, 1.0f / k);
    float3 b = vec_mul(vec_cross(z, x), 1.0f / k);
    float3 c = vec_mul(vec_cross(x, y), 1.0f / k);
    float3 p = vec_sub(o, worldcast_poseAxis(w, object, 3u, time));
    return worldcast_Ray{vec_dot(a, p), vec_dot(b, p), vec_dot(c, p), vec_dot(a, d), vec_dot(b, d), vec_dot(c, d)};
}

template <typename S_>
static float tracesurface_real(S_ s, uint at) {
    return real_of(s[at]);
}

template <typename W_>
far_call static float3 worldcast_normalOut(W_ w, uint object, float3 n, float time) {
    uint rec = scene_word(w, 14u) + object * worldwide_objectSize;
    if (w[rec + worldwide_objectKeys] < 2u) {
        float3 a = vec_load(w, rec + worldwide_objectInverse);
        float3 b = vec_load(w, rec + worldwide_objectInverse + 3u);
        float3 c = vec_load(w, rec + worldwide_objectInverse + 6u);
        return float3(a.x * n.x + b.x * n.y + c.x * n.z, a.y * n.x + b.y * n.y + c.y * n.z, a.z * n.x + b.z * n.y + c.z * n.z);
    }
    float3 x = worldcast_poseAxis(w, object, 0u, time);
    float3 y = worldcast_poseAxis(w, object, 1u, time);
    float3 z = worldcast_poseAxis(w, object, 2u, time);
    float3 a = vec_cross(y, z);
    float3 b = vec_cross(z, x);
    float3 c = vec_cross(x, y);
    float sign = 1.0f;
    if (vec_dot(x, a) < 0.0f) {
        sign = -1.0f;
    }
    return float3((a.x * n.x + b.x * n.y + c.x * n.z) * sign, (a.y * n.x + b.y * n.y + c.y * n.z) * sign, (a.z * n.x + b.z * n.y + c.z * n.z) * sign);
}

template <typename W_>
static uint tracesurface_bitsOf(W_ w, uint triangle) {
    if (scene_word(w, 9u) == 0u) {
        return 0u;
    }
    return w[scene_word(w, 9u) + triangle * scene_word(w, 16u) + worldwide_extraBits];
}

template <typename W_>
static float3 tracesurface_corner(W_ w, worldcast_Hit h, uint k, float time, bool sweeps, bool normal) {
    uint at = 64u + h.triangle * 20u + k * 3u;
    uint more = worldwide_extraClose;
    if (normal) {
        at = at + 9u;
        more = worldwide_extraCloseNormal;
    }
    float3 a = vec_load(w, at);
    if (!sweeps) {
        return a;
    }
    return vec_mix(a, vec_load(w, scene_word(w, 9u) + h.triangle * scene_word(w, 16u) + more + k * 3u), time);
}

template <typename W_>
far_call static float3 tracesurface_turned(W_ w, uint object, float3 v, float time) {
    float3 x = worldcast_poseAxis(w, object, 0u, time);
    float3 y = worldcast_poseAxis(w, object, 1u, time);
    float3 z = worldcast_poseAxis(w, object, 2u, time);
    return vec_add(vec_mul(x, v.x), vec_add(vec_mul(y, v.y), vec_mul(z, v.z)));
}

static float3 tracesurface_negate(float3 v) {
    return float3(0.0f - v.x, 0.0f - v.y, 0.0f - v.z);
}

template <typename W_>
far_call static tracesurface_Side tracesurface_side(W_ w, worldcast_Hit h, float3 o, float3 d, float time) {
    uint rec = scene_word(w, 14u) + h.object * worldwide_objectSize;
    if (w[rec] == 2u) {
        uint item = scene_word(w, 20u) + h.triangle * 20u;
        worldcast_Ray r = worldcast_inward(w, h.object, o, d, time);
        float3 c = vec_add(vec_load(w, item), vec_mul(vec_load(w, item + 5u), time - 0.5f));
        float3 p = float3(r.ox + r.dx * h.t - c.x, r.oy + r.dy * h.t - c.y, r.oz + r.dz * h.t - c.z);
        float3 axis = vec_load(w, item + 9u);
        float stretch = real_of(w[item + 8u]);
        float k = vec_dot(p, axis);
        float3 n = vec_unit(worldcast_normalOut(w, h.object, vec_add(p, vec_mul(axis, k / (stretch * stretch) - k)), time));
        if (vec_dot(n, d) > 0.0f) {
            return tracesurface_Side{0.0f - n.x, 0.0f - n.y, 0.0f - n.z, false};
        }
        return tracesurface_Side{n.x, n.y, n.z, true};
    }
    bool sweeps = (tracesurface_bitsOf(w, h.triangle) & worldwide_hasSweep) != 0u;
    float3 a = tracesurface_corner(w, h, 0u, time, sweeps, false);
    float3 b = vec_sub(tracesurface_corner(w, h, 1u, time, sweeps, false), a);
    float3 c = vec_sub(tracesurface_corner(w, h, 2u, time, sweeps, false), a);
    float q = 1.0f - h.u - h.v;
    float3 n = vec_add(vec_mul(tracesurface_corner(w, h, 0u, time, sweeps, true), q), vec_add(vec_mul(tracesurface_corner(w, h, 1u, time, sweeps, true), h.u), vec_mul(tracesurface_corner(w, h, 2u, time, sweeps, true), h.v)));
    if (w[rec] == 1u) {
        b = tracesurface_turned(w, h.object, b, time);
        c = tracesurface_turned(w, h.object, c, time);
        n = worldcast_normalOut(w, h.object, n, time);
    }
    float3 g = vec_unit(vec_cross(b, c));
    if (vec_dot(n, n) < 1e-20f) {
        n = g;
    }
    if (vec_dot(g, d) > 0.0f) {
        g = tracesurface_negate(g);
    }
    return tracesurface_Side{g.x, g.y, g.z, vec_dot(n, d) <= 0.0f};
}

static float tracevolume_gap(float3 p) {
    return 1e-06f * (1.0f + num_abs(p.x) + num_abs(p.y) + num_abs(p.z));
}

static float3 tracepath_along(float3 o, float3 d, float t) {
    return float3(o.x + d.x * t, o.y + d.y * t, o.z + d.z * t);
}

template <typename W_>
static worldcast_Hit worldcast_solid(W_ w, float3 o, float3 d, float limit, uint mask, float time) {
    if ((scene_word(w, 13u) & worldwide_hasVolume) == 0u) {
        return worldcast_nearest(w, o, d, limit, mask, time);
    }
    return worldcast_nearest(w, o, d, limit, mask << worldwide_onlySolid, time);
}

template <typename W_>
static worldcast_Hit tracevolume_solidAt(W_ w, worldcast_Hit h, float3 o, float3 d, float before, float after, uint mask, float time) {
    float start = num_max(0.0f, h.t - before - 1e-06f);
    worldcast_Hit s = worldcast_solid(w, vec_add(o, vec_mul(d, start)), d, h.t + after - start, mask, time);
    if (!s.found) {
        return h;
    }
    return worldcast_Hit{start + s.t, s.u, s.v, s.triangle, s.object, true};
}

template <typename W_>
static worldcast_Hit tracepath_behind(W_ w, worldcast_Hit h, float3 a, float3 d, uint mask, float when) {
    if (!tracevolume_open(w, worldcast_lookOf(w, h))) {
        return h;
    }
    tracesurface_Side g = tracesurface_side(w, h, a, d, when);
    float slant = num_max(num_abs(d.x * g.x + d.y * g.y + d.z * g.z), 0.02f);
    float e = tracevolume_gap(tracepath_along(a, d, h.t));
    return tracevolume_solidAt(w, h, a, d, e, e / slant * 2.0f + 1e-06f, mask, when);
}

template <typename W_>
static uint light_recordOf(W_ w, uint id) {
    return scene_word(w, 17u) + id * light_size;
}

template <typename W_>
static float light_real(W_ w, uint at) {
    return real_of(w[at]);
}

template <typename W_>
static float light_ball(W_ w, uint at, float3 o, float3 d) {
    float3 to = vec_sub(vec_load(w, at + light_centerAt), o);
    float along = vec_dot(to, d);
    if (along <= 0.0f) {
        return 0.0f;
    }
    float r = real_of(lamp_word(w, at, light_radiusAt));
    float3 side = vec_sub(to, vec_mul(d, along));
    float rest = r * r - vec_dot(side, side);
    if (rest <= 0.0f) {
        return 0.0f;
    }
    return along - sqrt(rest);
}

template <typename W_, typename T_>
static light_Met light_nearest(W_ w, T_ t, float3 o, float3 d, float limit, uint mask) {
    light_Met best = light_Met{limit, 0u, false};
    uint list = t[light_tableMeets];
    for (uint i = 0u, i_end = t[light_tableMeetCount]; i < i_end; i++) {
        uint id = t[list + i];
        uint at = light_recordOf(w, id);
        if ((lamp_word(w, at, light_maskAt) & mask) != 0u) {
            float3 z = vec_load(w, at + light_axisAt);
            float down = vec_dot(z, d);
            if (lamp_word(w, at, light_kindAt) == 7u) {
                float far = light_ball(w, at, o, d);
                if (far > 0.0f && far < best.t) {
                    best = light_Met{far, id, true};
                }
            } else if (down != 0.0f) {
                float3 to = vec_sub(vec_load(w, at + light_centerAt), o);
                float far = vec_dot(z, to) / down;
                if (far > 0.0f && far < best.t) {
                    float3 p = vec_sub(vec_mul(d, far), to);
                    if (num_abs(vec_dot(p, vec_load(w, at + light_dualUAt))) <= 0.5f && num_abs(vec_dot(p, vec_load(w, at + light_dualVAt))) <= 0.5f) {
                        best = light_Met{far, id, true};
                    }
                }
            }
        }
    }
    return best;
}

template <typename W_>
static bool tracestellar_isStar(W_ w, uint id) {
    return lamp_word(w, light_recordOf(w, id), light_kindAt) == 7u;
}

template <typename W_>
static float tracestellar_real(W_ w, uint at) {
    return real_of(w[at]);
}

static float tracestellar_asinh(float x) {
    float a = num_abs(x);
    float y = num_log(a + sqrt(a * a + 1.0f));
    if (x < 0.0f) {
        return 0.0f - y;
    }
    return y;
}

static float tracestellar_sinh(float x) {
    if (num_abs(x) < 0.001f) {
        return x * (1.0f + x * x / 6.0f);
    }
    return 0.5f * (num_exp(x) - num_exp(0.0f - x));
}

static uint tracegrain_cell(float x) {
    return uint(int(num_clamp(x, -2000000000.0f, 2000000000.0f)));
}

static uint tracegrain_mix32(uint n) {
    uint k = n & 0xFFFFFFFFu;
    k = ((k ^ (k >> 16u)) * 0x7FEB352Du) & 0xFFFFFFFFu;
    k = ((k ^ (k >> 15u)) * 0x846CA68Bu) & 0xFFFFFFFFu;
    return k ^ (k >> 16u);
}

static float tracegrain_dice(uint k) {
    return (float(tracegrain_mix32(k) >> 9u) + 0.5f) * 1.1920928955078125e-07f;
}

far_call static tracegrain_Relief tracegrain_relief(float3 p) {
    float ax = num_floor(p.x);
    float ay = num_floor(p.y);
    float az = num_floor(p.z);
    float fx = p.x - ax;
    float fy = p.y - ay;
    float fz = p.z - az;
    float ux = fx * fx * (3.0f - 2.0f * fx);
    float uy = fy * fy * (3.0f - 2.0f * fy);
    float uz = fz * fz * (3.0f - 2.0f * fz);
    uint k = tracegrain_cell(ax) + 379u * tracegrain_cell(ay) + 104729u * tracegrain_cell(az);
    float a = tracegrain_dice(k);
    float b = tracegrain_dice(k + 1u);
    float c = tracegrain_dice(k + 379u);
    float d = tracegrain_dice(k + 380u);
    float a2 = tracegrain_dice(k + 104729u) - a;
    float b2 = tracegrain_dice(k + 104730u) - b;
    float c2 = tracegrain_dice(k + 105108u) - c;
    float d2 = tracegrain_dice(k + 105109u) - d;
    a = a + uz * a2;
    b = b + uz * b2;
    c = c + uz * c2;
    d = d + uz * d2;
    float low = a + (b - a) * ux;
    float high = c + (d - c) * ux;
    float zl = a2 + (b2 - a2) * ux;
    float zh = c2 + (d2 - c2) * ux;
    return tracegrain_Relief{6.0f * fx * (1.0f - fx) * (b - a + (d - c - b + a) * uy), 6.0f * fy * (1.0f - fy) * (high - low), 6.0f * fz * (1.0f - fz) * (zl + (zh - zl) * uy), low + (high - low) * uy - 0.5f};
}

static float tracegrain_height(float3 p) {
    tracegrain_Relief r = tracegrain_relief(p);
    return r.v;
}

template <typename O_>
static float traceair_real(O_ o, uint at) {
    return real_of(o[at]);
}

static float traceair_smooth(float a, float b, float x) {
    float t = num_clamp01((x - a) / (b - a));
    return t * t * (3.0f - 2.0f * t);
}

static traceair_Loop traceair_loop(float time, float rate) {
    float x = time * rate;
    float u = x - num_floor(x);
    float v = u + 0.5f;
    v = v - num_floor(v);
    float s = num_sin(num_pi() * u);
    float a = s * s;
    float b = 1.0f - a;
    return traceair_Loop{u / rate, v / rate, a, b, 1.0f / sqrt(a * a + b * b)};
}

static float3 traceair_sines(float3 p) {
    return float3(num_sin(p.x), num_sin(p.y), num_sin(p.z));
}

static float3 traceair_cosines(float3 p) {
    return float3(num_cos(p.x), num_cos(p.y), num_cos(p.z));
}

static float3 traceair_billow(float3 q, float t) {
    float3 p = float3(q.x * 1.51f + 0.19f * t, q.y * 1.51f - 0.14f * t, q.z * 1.51f + 0.11f * t);
    float3 a = traceair_sines(float3(p.z, p.x, p.y));
    float3 b = traceair_cosines(float3(p.y, p.z, p.x));
    a = traceair_cosines(float3(p.y + 0.73f * a.x, p.z + 0.73f * a.y, p.x + 0.73f * a.z));
    b = traceair_sines(float3(p.z - 0.57f * b.x, p.x - 0.57f * b.y, p.y - 0.57f * b.z));
    float3 c = float3(q.x + (a.x - b.x) * 0.46f + 0.13f * t, q.y + (a.y - b.y) * 0.46f - 0.106f * t, q.z + (a.z - b.z) * 0.46f + 0.048f * t);
    float3 e = traceair_cosines(float3(c.y * 2.37f + 0.13f * t, c.z * 2.37f + 0.13f * t, c.x * 2.37f + 0.13f * t));
    e = traceair_sines(float3(c.z * 3.04f + e.x, c.x * 3.04f + e.y, c.y * 3.04f + e.z));
    return float3(c.x + 0.18f * e.x, c.y + 0.18f * e.y, c.z + 0.18f * e.z);
}

static float traceair_noise(float x, float y, float z) {
    return tracegrain_height(float3(x, y, z)) + 0.5f;
}

far_call static float traceair_folds(float3 q, float t) {
    float3 b = traceair_billow(q, t);
    return 0.59f * traceair_noise(b.x, b.y, b.z) + 0.275f * traceair_noise(b.x * 2.71f, b.y * 2.71f, b.z * 2.71f) + 0.135f * traceair_noise(b.x * 6.31f, b.y * 6.31f, b.z * 6.31f);
}

template <typename O_>
far_call static float traceair_density(O_ o, float3 p) {
    if (o.len == 0u) {
        return (1.0f + tracegrain_height(vec_mul(p, 6.7f))) / num_max(1.0f, vec_dot(p, p));
    }
    float k = 1.0f;
    float feather = real_of(plan_word(o, traceplan_airFeather));
    if ((plan_word(o, traceplan_airBoxed) != 0u) && feather > 0.0f) {
        k = traceair_smooth(0.0f, feather, 1.0f - num_abs(p.x - real_of(plan_word(o, traceplan_airCenter))) / real_of(plan_word(o, traceplan_airHalf)));
        k = k * traceair_smooth(0.0f, feather, 1.0f - num_abs(p.y - real_of(o[traceplan_airCenter + 1u])) / real_of(o[traceplan_airHalf + 1u]));
        k = k * traceair_smooth(0.0f, feather, 1.0f - num_abs(p.z - real_of(o[traceplan_airCenter + 2u])) / real_of(o[traceplan_airHalf + 2u]));
    }
    float fall = real_of(plan_word(o, traceplan_airFalloff));
    if (fall > 0.0f) {
        float e = 0.0f - fall * num_max(0.0f, p.y - real_of(plan_word(o, traceplan_airBase)));
        if (e < -80.0f) {
            return 0.0f;
        }
        k = k * num_exp(e);
    }
    float vary = real_of(plan_word(o, traceplan_airVariation));
    if ((vary == 0.0f) || k <= 0.0f) {
        return k;
    }
    float3 q = vec_mul(p, real_of(plan_word(o, traceplan_airFrequency)));
    float f = 0.0f;
    if (real_of(plan_word(o, traceplan_airLoop)) > 0.0f) {
        traceair_Loop l = traceair_loop(real_of(plan_word(o, traceplan_airTime)), real_of(plan_word(o, traceplan_airLoop)));
        float a = traceair_folds(q, l.first);
        float b = traceair_folds(float3(q.x + 17.3f, q.y + 5.7f, q.z - 11.9f), l.second);
        f = num_clamp01(0.5f + (l.a * (a - 0.5f) + l.b * (b - 0.5f)) * l.k);
    } else {
        f = traceair_folds(q, real_of(plan_word(o, traceplan_airTime)));
    }
    float smoke = 0.2f + 1.4f * traceair_smooth(0.26f, 0.73f, f) + 0.42f * num_exp(num_abs(f - 0.49f) * -24.0f);
    return k * num_mix(1.0f, smoke, vary);
}

static float traceair_chance(ulong seed, uint k) {
    return num_unit(num_hash2(seed, k));
}

static float3 traceair_along(float3 p, float3 d, float t) {
    return float3(p.x + d.x * t, p.y + d.y * t, p.z + d.z * t);
}

template <typename O_>
far_call static float traceair_comb(O_ o, float3 p, float3 d, float tau, ulong seed, uint taps) {
    if (tau == 0.0f) {
        return 1.0f;
    }
    float ends = traceair_density(o, vec_add(p, d)) - traceair_density(o, p);
    float alive = num_clamp(tau * 0.15f, 0.015625f, 0.1f);
    bool correct = traceair_chance(seed, 1000u) < alive;
    uint y[9u] = {};
    uint k = 0u;
    bool going = true;
    while (going) {
        float shift = traceair_chance(seed, k);
        float sum = (0.5f - shift) * ends;
        for (uint j = 0u, j_end = taps; j < j_end; j++) {
            sum = sum + traceair_density(o, traceair_along(p, d, (float(j) + shift) / float(taps)));
        }
        float x = 0.0f - tau * sum / float(taps);
        if (!correct) {
            return num_exp(x);
        }
        if (k < 3u) {
            y[k] = word_of(x);
        }
        if (k >= 2u) {
            for (uint i = 0u; i < 3u; i++) {
                float here = real_of(y[i]);
                if (k == 2u) {
                    float a = real_of(y[(i + 1u) % 3u]) - here;
                    float b = real_of(y[(i + 2u) % 3u]) - here;
                    float s = 0.5f / alive;
                    y[3u + i] = word_of(s * a * b);
                    y[6u + i] = word_of(1.0f + s * (a + b) + s * a * b);
                } else {
                    y[3u + i] = word_of(real_of(y[3u + i]) * 0.5f * (x - here));
                    y[6u + i] = word_of(real_of(y[6u + i]) + real_of(y[3u + i]));
                }
            }
            if (traceair_chance(seed, 2000u + k) * float(k + 1u) >= 2.0f) {
                going = false;
            }
        }
        k = k + 1u;
    }
    float out = 0.0f;
    for (uint i = 0u; i < 3u; i++) {
        float e = num_exp(real_of(y[i]));
        if (e > 0.0f) {
            out = out + e * real_of(y[6u + i]);
        }
    }
    return out / 3.0f;
}

template <typename W_>
static float lightstar_real(W_ w, uint at) {
    return real_of(w[at]);
}

static float lightstar_sq(float x) {
    return x * x;
}

static float lightstar_bell(float x) {
    if (x > 27.0f || x < -27.0f) {
        return 0.0f;
    }
    return num_exp(0.0f - x * x);
}

static float lightstar_noise(float3 p) {
    return tracegrain_height(p) + 0.5f;
}

static float3 lightstar_at(float3 p, float k, float more) {
    return float3(p.x * k + more, p.y * k + more, p.z * k + more);
}

static float lightstar_smooth(float a, float b, float x) {
    float t = num_clamp01((x - a) / (b - a));
    return t * t * (3.0f - 2.0f * t);
}

static float lightstar_fall(float x) {
    if (x < -700.0f) {
        return 0.0f;
    }
    return num_exp(x);
}

static float lightstar_filament(float3 p, float3 foot, float height, float lean, float width) {
    float3 middle = vec_unit(foot);
    float h = vec_dot(p, middle) - 1.0f;
    if (h < 0.0f || h > height + 4.0f * width) {
        return 0.0f;
    }
    float3 x = vec_unit(vec_cross(float3(0.0f, 0.0f, 1.0f), middle));
    float u = vec_dot(p, x);
    float across = u * lean + vec_dot(p, vec_cross(middle, x));
    float bend = u - (0.35f + lean) * h + 0.009f * (lightstar_noise(vec_mul(p, 63.0f)) - 0.5f);
    float k = bend * (1.49f + 0.52f * lean);
    float dr = sqrt(k * k + h * h) - height + 0.016f * (lightstar_noise(vec_mul(p, 47.0f)) - 0.5f);
    float core = lightstar_fall(0.0f - lightstar_sq(dr / width) - lightstar_sq(across / (3.0f * width)));
    float veil = lightstar_fall(0.0f - lightstar_sq((dr + 2.9f * width) / (1.3f * width)) - lightstar_sq((across - width) / (5.0f * width)));
    if (core + veil <= 0.0f) {
        return 0.0f;
    }
    return (core + 0.46f * veil) * (0.02f + 2.3f * lightstar_sq(lightstar_noise(vec_mul(p, 157.0f))));
}

far_call static float lightstar_hydrogen(float3 p, float h, bool active) {
    float strands = lightstar_noise(vec_mul(p, 183.0f)) + 0.33f * lightstar_noise(vec_mul(p, 478.0f));
    float ground = lightstar_fall(0.0f - h / (0.0028f + 0.0016f * strands)) * (1.0f + 3.0f * lightstar_sq(strands));
    float loops = lightstar_filament(p, float3(0.906f, 0.422f, 0.048f), 0.046f, 0.39f, 0.0028f);
    loops = loops + lightstar_filament(p, float3(0.349f, 0.937f, -0.04f), 0.095f, -0.27f, 0.0032f);
    loops = loops + lightstar_filament(p, float3(0.42f, 0.907f, -0.025f), 0.05f, 0.16f, 0.0021f);
    loops = loops + lightstar_filament(p, float3(-0.967f, 0.253f, 0.025f), 0.101f, -0.47f, 0.003f);
    loops = loops + lightstar_filament(p, float3(-0.246f, -0.969f, 0.054f), 0.082f, 0.32f, 0.0025f);
    loops = loops + lightstar_filament(p, float3(0.783f, -0.622f, -0.025f), 0.067f, 0.18f, 0.0021f);
    float more = 0.0f;
    if (active) {
        more = lightstar_filament(p, float3(-0.958f, 0.288f, 0.044f), 0.138f, -0.38f, 0.0022f);
        more = more + lightstar_filament(p, float3(0.398f, 0.919f, -0.02f), 0.083f, -0.21f, 0.0026f);
        more = more + lightstar_filament(p, float3(-0.285f, -0.959f, 0.038f), 0.069f, 0.51f, 0.0021f);
        more = more + lightstar_filament(p, float3(0.829f, -0.559f, -0.051f), 0.091f, -0.26f, 0.0021f);
    }
    return 16.0f * ground + 119.0f * loops + 126.0f * more;
}

template <typename W_>
far_call static float3 lightstar_quiet(W_ w, uint star, float3 p, float3 d) {
    float inv = 1.0f / sqrt(num_max(1.0f, vec_dot(p, p)));
    float r = 1.0f / inv;
    float h = r - 1.0f;
    float3 n = vec_mul(p, inv);
    float3 pole = vec_unit(float3(-0.251f, 0.959f, 0.13f));
    float mu = vec_dot(pole, n);
    float sheet = mu + 0.17f * n.x * n.z + 0.068f * (2.0f * lightstar_sq(n.z) - 1.0f);
    float helmet = lightstar_bell(sheet / (0.043f + 0.42f * num_exp(-3.7f * h)));
    float3 side = vec_sub(n, vec_mul(pole, mu));
    float3 field = vec_unit(vec_add(vec_add(n, vec_mul(side, 0.33f * (1.0f - inv) * mu)), vec_mul(vec_cross(pole, n), 0.053f * (1.0f - inv))));
    float3 foot = vec_add(field, vec_mul(pole, 0.029f * (lightstar_noise(vec_mul(field, 6.0f)) - 0.5f)));
    foot = float3(foot.x, foot.y, foot.z * (0.4f + 0.18f * mu * mu));
    float plume = lightstar_noise(vec_mul(foot, 8.1f));
    float wisps = lightstar_noise(lightstar_at(foot, 29.0f, 0.62f * plume));
    float silk = lightstar_noise(lightstar_at(foot, 104.0f, 0.8f * wisps));
    float k = 0.44f * plume + 0.31f * wisps + 0.25f * silk;
    float grown = 0.09f + 3.76f * k * k * k;
    float wind = (0.16f + 1.35f * helmet + 0.29f * lightstar_sq(1.0f - mu * mu)) * grown;
    float ct = vec_dot(d, n);
    float ends = 1.0f - lightstar_smooth(3.4f, 5.5f, r);
    float free = num_pow(inv, 3.5f) * wind;
    float closed = 9.0f * num_pow(inv, 28.0f) * (0.32f + 0.86f * grown);
    float white = real_of(lamp_word(w, star, lightstar_electronsAt)) * 0.75f * (1.0f + ct * ct) * inv * inv * (free + closed) * ends;
    float dust = real_of(lamp_word(w, star, lightstar_dustAt)) * num_pow(inv, 3.1f) * (0.08f + wind) * (0.46f + 1.6f * lightstar_sq(0.5f - 0.5f * ct)) * ends;
    float line = real_of(lamp_word(w, star, lightstar_hydrogenAt));
    if ((line != 0.0f) && h < 0.12f) {
        line = line * lightstar_hydrogen(p, h, false) * ends;
    } else {
        line = 0.0f;
    }
    return float3(0.94f * white + dust + line, white + 0.012f * dust + 0.002f * line, 1.083f * white + 0.036f * dust + 0.014f * line);
}

static float3 lightstar_mixed(float3 a, float3 b, float k) {
    return float3(a.x + (b.x - a.x) * k, a.y + (b.y - a.y) * k, a.z + (b.z - a.z) * k);
}

template <typename W_>
far_call static float3 lightstar_magnetic(W_ w, uint star, float3 p, float3 d) {
    float inv = 1.0f / sqrt(num_max(1.0f, vec_dot(p, p)));
    float r = 1.0f / inv;
    float h = r - 1.0f;
    float loose = 1.0f - inv;
    float3 n = vec_mul(p, inv);
    float3 b = float3(0.967f * p.x + 0.255f * p.y, 0.967f * p.y - 0.255f * p.x, p.z);
    float flat = b.x * b.x + b.y * b.y;
    float ux = b.x / sqrt(num_max(1e-05f, flat));
    float uy = b.y / sqrt(num_max(1e-05f, flat));
    float ct = vec_dot(d, n);
    float mu = uy + 0.068f * b.z * inv + 0.037f * ux;
    float sheet = mu - 0.145f * ux * n.z + 0.057f * lightstar_sq(n.z);
    float cusp = lightstar_bell(sheet / (0.052f + 0.46f * num_exp(-2.5f * h)));
    float fan = lightstar_bell((mu + 0.33f * ux - 0.13f * n.z) / (0.036f + 0.25f * inv));
    float pole = num_abs(uy);
    float3 along = float3(0.0f - uy, ux, 0.0f);
    float3 feet = vec_add(vec_unit(float3(ux, uy * (1.0f + 0.94f * loose * (1.0f - pole)), 0.0f)), vec_mul(along, loose * ux * (0.18f - 0.39f * uy * uy)));
    feet = float3(feet.x, feet.y, 0.074f * b.z * inv);
    float weather = lightstar_noise(vec_mul(feet, 6.7f));
    float tide = lightstar_noise(lightstar_at(feet, 17.0f, weather));
    float tilt = num_sin(8.0f * h + 15.0f * weather + 1.3f * b.z);
    float3 strand = vec_add(feet, vec_mul(along, 0.069f * (weather - 0.5f) + 0.019f * (tide - 0.5f) + 0.012f * tilt + 0.013f * n.z));
    float ropes = lightstar_noise(lightstar_at(strand, 57.0f, 0.22f * tide));
    float threads = lightstar_noise(lightstar_at(strand, 217.0f, 0.54f * ropes));
    float3 other = vec_sub(feet, vec_mul(along, 0.069f * loose + 0.017f * tilt));
    float swirl = lightstar_noise(lightstar_at(other, 96.0f, 0.8f * weather));
    float silk = lightstar_noise(lightstar_at(other, 343.0f, 0.45f * swirl));
    float broad = 0.13f + 3.28f * lightstar_sq(0.59f * weather + 0.41f * tide);
    float braid = 0.09f + 2.78f * lightstar_sq(0.53f * ropes + 0.47f * threads) + 1.54f * lightstar_sq(0.7f * swirl + 0.3f * silk);
    float polar = 0.17f + 0.33f * pole + 0.26f * lightstar_sq(1.0f - pole);
    float height = num_max(0.0f, sqrt(flat) - 1.0f);
    float pinch = 1.0f - num_exp(-1.56f * height);
    float spine = uy + ux * (0.034f - 0.095f * pinch) + 0.0023f * b.z;
    float label = spine * (1.0f + 0.98f * pinch) + 0.029f * pinch * num_sin(24.0f * spine + 3.8f * height + b.z * 0.6f);
    float loop = spine - 0.12f * ux * pinch;
    float seat = lightstar_bell(1.13f * label) * (0.68f + 0.52f * lightstar_sq(num_sin(4.36f * label + ux * 1.46f)));
    float3 q = float3(label, 1.68f * ux + 0.31f * height, 0.21f * b.z);
    float clump = lightstar_noise(float3(q.x * 15.0f, q.y, q.z));
    float veil = lightstar_noise(lightstar_at(float3(q.x * 79.0f, q.y * 2.0f, q.z * 2.0f), 1.0f, 0.47f * clump));
    float fibre = lightstar_noise(lightstar_at(float3(q.x * 281.0f, q.y * 3.0f, q.z * 3.0f), 1.0f, 0.43f * veil));
    float helix = lightstar_noise(lightstar_at(float3(loop * 172.0f, 1.7f * ux + height, b.z * 0.37f), 1.0f, 0.31f * clump));
    float fibres = lightstar_sq(0.2f + clump) * (0.24f + 2.4f * lightstar_sq(veil) + 4.9f * lightstar_sq(lightstar_sq(fibre)) + 1.5f * lightstar_sq(helix));
    float streamer = seat * fibres * lightstar_bell(0.86f * b.z);
    float wind = (0.99f * polar + 1.27f * cusp + 0.68f * fan) * broad * braid + 1.42f * streamer;
    float closed = 8.1f * num_pow(inv, 28.0f) * (0.29f + 0.43f * braid);
    float ends = 1.0f - lightstar_smooth(3.4f, 5.5f, r);
    float white = real_of(lamp_word(w, star, lightstar_electronsAt)) * 0.75f * (1.0f + ct * ct) * (closed + num_pow(inv, 4.72f) * wind) * ends;
    float dust = real_of(lamp_word(w, star, lightstar_dustAt)) * num_pow(inv, 3.02f) * (0.16f + 0.87f * wind) * (0.49f + 1.45f * lightstar_sq(0.5f - 0.5f * ct));
    float line = real_of(lamp_word(w, star, lightstar_hydrogenAt));
    if ((line != 0.0f) && h < 0.15f) {
        line = line * lightstar_hydrogen(p, h, true);
    } else {
        line = 0.0f;
    }
    float3 pearl = lightstar_mixed(float3(0.76f, 0.948f, 1.27f), float3(0.98f, 1.028f, 1.037f), tide);
    float red = (dust * (0.18f + 1.32f * lightstar_sq(loose) + 1.15f * lightstar_sq(helix)) + line) * ends;
    return float3(pearl.x * white + red, pearl.y * white + 0.007f * red, pearl.z * white + 0.034f * red);
}

template <typename W_>
static float3 lightstar_glow(W_ w, uint star, float3 p, float3 d) {
    float k = real_of(lamp_word(w, star, lightstar_activityAt));
    if (k <= 0.0f) {
        return lightstar_quiet(w, star, p, d);
    }
    if (k >= 1.0f) {
        return lightstar_magnetic(w, star, p, d);
    }
    return lightstar_mixed(lightstar_quiet(w, star, p, d), lightstar_magnetic(w, star, p, d), k);
}

static float trace_lum(float r, float g, float b) {
    return r * 0.2126f + g * 0.7152f + b * 0.0722f;
}

template <typename W_>
static float3 tracestellar_gathered(W_ w, uint r, tracestellar_Column q, uint s, uint strata, ulong seed) {
    float3 total = float3(0.0f, 0.0f, 0.0f);
    if (q.start >= q.end) {
        return total;
    }
    float3 p = float3(q.px, q.py, q.pz);
    float3 way = float3(q.dx, q.dy, q.dz);
    float b2 = vec_dot(p, p);
    float width = 0.045f + num_min(1.9f, 1.5f * num_abs(b2 - 1.0f));
    float first = tracestellar_asinh(q.start / width);
    uint budget = 48u;
    if (b2 < 3.0f) {
        budget = 80u;
    }
    if (b2 < 1.27f) {
        budget = 144u;
    }
    if (real_of(lamp_word(w, r, lightstar_activityAt)) > 0.0f) {
        budget = 28u;
        if (b2 < 3.0f) {
            budget = 48u;
        }
        if (b2 < 1.39f) {
            budget = 192u;
        }
    }
    uint steps = (budget + strata - 1u) / strata;
    float dx = (tracestellar_asinh(q.end / width) - first) / float(steps);
    float thick = real_of(lamp_word(w, r, lightstar_thickAt));
    float tr = 1.0f;
    float before = q.start;
    Empty radial;
    for (uint j = 0u, j_end = steps; j < j_end; j++) {
        float z = width * tracestellar_sinh(first + dx * (float(j) + (float(s) + 0.5f) / float(strata)));
        if (thick > 0.0f && z > before) {
            float d = z - before;
            uint taps = 8u;
            if (steps > 1u) {
                taps = uint(num_clamp(num_ceil(8.0f * d / (q.end - q.start)), 1.0f, 8.0f));
            }
            tr = tr * traceair_comb(radial, vec_add(p, vec_mul(way, before)), vec_mul(way, d), d * thick, num_hash2(seed, j), taps);
            before = z;
        }
        float3 c = lightstar_glow(w, r, vec_add(p, vec_mul(way, z)), way);
        total = vec_add(total, vec_mul(c, tr * sqrt(width * width + z * z)));
    }
    float3 power = vec_load(w, r + light_powerAt);
    return vec_mul(total, dx * trace_lum(power.x, power.y, power.z) * real_of(lamp_word(w, r, lightstar_filterAt)));
}

static float lightstar_root(float x) {
    if (x <= 0.0f) {
        return 0.0f;
    }
    return sqrt(x);
}

static float3 lightstar_turned(float3 p, float t) {
    float c = num_cos(0.0047f * t);
    float s = num_sin(0.0047f * t);
    return float3(p.x * c - p.z * s, p.y, p.x * s + p.z * c);
}

template <typename W_>
static tracestellar_Column tracestellar_column(W_ w, uint r, float3 o, float3 d, float far) {
    float radius = real_of(lamp_word(w, r, light_radiusAt));
    float t = real_of(lamp_word(w, r, lightstar_timeAt));
    float3 from = vec_mul(vec_sub(o, vec_load(w, r + light_centerAt)), 1.0f / radius);
    float k = 0.0f - vec_dot(from, d);
    float3 p = vec_add(from, vec_mul(d, k));
    float half_ = lightstar_root(5.5f * 5.5f - vec_dot(p, p));
    float3 a = lightstar_turned(p, t);
    float3 b = lightstar_turned(d, t);
    return tracestellar_Column{a.x, a.y, a.z, b.x, b.y, b.z, num_max(0.0f - k, 0.0f - half_), num_min(far / radius - k, half_)};
}

template <typename W_>
static float3 tracestellar_corona(W_ w, uint r, float3 o, float3 d, float far, uint s, uint strata, ulong seed) {
    if ((real_of(lamp_word(w, r, lightstar_electronsAt)) <= 0.0f && real_of(lamp_word(w, r, lightstar_dustAt)) <= 0.0f) && real_of(lamp_word(w, r, lightstar_hydrogenAt)) <= 0.0f) {
        return float3(0.0f, 0.0f, 0.0f);
    }
    return tracestellar_gathered(w, r, tracestellar_column(w, r, o, d, far), s % strata, strata, seed);
}

template <typename P_>
static ulong tracepath_saltOf(P_ p, uint event) {
    return num_hash2(word64(p, tracepath_key, 158u) + p[tracepath_sample] * 0x9E3779B97F4A7C15ul, event);
}

template <typename P_>
static void tracepath_shine(P_ p, uint group, float3 c) {
    vec_store(p, tracepath_sum, vec_add(vec_load(p, tracepath_sum), c));
    uint at = tracepath_groups + group * 3u;
    vec_store(p, at, vec_add(vec_load(p, at), c));
}

static float3 lightstar_galaxy(float3 d, float pitch) {
    float3 q = vec_mul(d, 88.0f);
    float cloud = lightstar_noise(q);
    float wisp = lightstar_noise(lightstar_at(q, 3.3f, 1.5f * cloud));
    float knot = lightstar_noise(lightstar_at(q, 11.0f, 0.9f * wisp));
    float dust = lightstar_noise(lightstar_at(q, 38.0f, 0.65f * knot));
    float deep = 0.42f * cloud + 0.31f * wisp + 0.18f * knot + 0.09f * dust;
    float height = vec_dot(vec_unit(float3(0.382f, 0.924f, 0.0089f)), d) + 0.009f * (cloud - 0.5f) + 0.002f * (wisp - 0.5f);
    float lane = lightstar_bell(height / 0.0098f);
    float dark = lightstar_smooth(0.31f, 0.66f, deep) * lightstar_bell((height + 0.0014f) / 0.0043f);
    float3 mist = vec_mul(lightstar_mixed(float3(0.41f, 0.54f, 0.88f), float3(1.0f, 0.77f, 0.565f), wisp), 0.018f * lane * (0.36f + 1.85f * lightstar_sq(deep)) * (1.0f - 0.93f * dark));
    float x = 935.0f * d.x;
    float y = 935.0f * d.y;
    uint k = tracegrain_mix32(tracegrain_cell(num_floor(x)) * 1733u + tracegrain_cell(num_floor(y)) * 0xa511e9b3u);
    float dx = x - num_floor(x) - (0.16f + 0.68f * tracegrain_dice(k + 3u));
    float dy = y - num_floor(y) - (0.16f + 0.68f * tracegrain_dice(k + 13u));
    float3 tint = lightstar_mixed(float3(0.45f, 0.6f, 1.0f), float3(1.0f, 0.61f, 0.34f), tracegrain_dice(k + 119u));
    float power = num_pow(tracegrain_dice(k + 1u), 32.0f) * (0.038f + 0.18f * lane) * (1.0f - 0.86f * dark);
    float wide = num_max(1e-06f, 935.0f * pitch);
    return vec_add(mist, vec_mul(tint, power * lightstar_fall(-1.47f * (dx * dx + dy * dy) / (wide * wide))));
}

static float3 lightstar_sky(float3 d, float pitch, float activity) {
    float x = num_abs(d.x);
    float y = num_abs(d.y);
    float z = num_abs(d.z);
    float3 f = d;
    if (x > num_max(y, z)) {
        f = float3(d.y, d.z, d.x);
    } else if (y > z) {
        f = float3(d.z, d.x, d.y);
    }
    float k = 255.0f / num_max(1e-10f, num_abs(f.z));
    float u = f.x * k;
    float v = f.y * k;
    uint seed = tracegrain_cell(num_floor(u)) + 1733u * tracegrain_cell(num_floor(v));
    if (f.z > 0.0f) {
        seed = seed + 811u;
    }
    seed = tracegrain_mix32(seed);
    float wide = num_max(1e-07f, 255.0f * pitch);
    float dx = (u - num_floor(u) - (0.12f + 0.76f * tracegrain_dice(seed))) / wide;
    float dy = (v - num_floor(v) - (0.12f + 0.76f * tracegrain_dice(seed + 23u))) / wide;
    float bright = tracegrain_dice(seed + 61u);
    float r = dx * dx + dy * dy;
    float kind = tracegrain_dice(seed + 357u);
    float3 s = vec_mul(lightstar_mixed(float3(0.58f, 0.72f, 1.0f), float3(1.0f, 0.82f, 0.62f), kind), lightstar_fall(-1.43f * r) * num_pow(bright, 12.0f));
    if (activity <= 0.0f) {
        return s;
    }
    float3 hot = lightstar_mixed(float3(0.42f, 0.59f, 1.0f), float3(1.0f, 0.623f, 0.34f), kind);
    float spot = lightstar_fall(-1.02f * r) + 0.042f * lightstar_fall(-0.14f * r);
    return lightstar_mixed(s, vec_add(lightstar_galaxy(d, pitch), vec_mul(hot, spot * num_pow(bright, 16.0f))), activity);
}

template <typename W_>
static float3 tracestellar_behind(W_ w, uint r, float3 d, float pitch) {
    float k = real_of(lamp_word(w, r, lightstar_skyAt));
    if (k <= 0.0f) {
        return float3(0.0f, 0.0f, 0.0f);
    }
    return vec_mul(lightstar_sky(d, pitch, real_of(lamp_word(w, r, lightstar_activityAt))), k);
}

template <typename W_, typename T_, typename O_, typename P_>
static void tracepath_halo(W_ w, T_ t, O_ o, P_ p, float3 a, float3 d, float far, bool met, uint x) {
    uint strata = plan_word(o, traceplan_samples);
    if (t[light_tableCounts] != 0u) {
        strata = t[t[light_tableCounts] + x];
    }
    if ((plan_word(o, traceplan_past) != 0u) || (plan_word(o, traceplan_adaptive) != 0u)) {
        strata = 1u;
    }
    for (uint i = 0u, i_end = scene_word(w, 18u); i < i_end; i++) {
        if (tracestellar_isStar(w, i)) {
            uint r = light_recordOf(w, i);
            float3 c = tracestellar_corona(w, r, a, d, far, p[tracepath_sample], strata, tracepath_saltOf(p, 0x51u + i));
            tracepath_shine(p, lamp_word(w, r, light_groupAt), c);
            vec_store(p, tracepath_airLight, vec_add(vec_load(p, tracepath_airLight), c));
            if (!met) {
                float3 e = tracestellar_behind(w, r, d, real_of(p[tracepath_pitch]));
                tracepath_shine(p, 0u, e);
                vec_store(p, tracepath_airLight, vec_add(vec_load(p, tracepath_airLight), e));
            }
        }
    }
}

template <typename W_>
static bool tracepane_onFace(W_ w, uint at, float3 q) {
    return num_abs(vec_dot(q, vec_load(w, at + tracepane_dualX))) < 0.5f && num_abs(vec_dot(q, vec_load(w, at + tracepane_dualY))) < 0.5f;
}

template <typename W_>
static tracepane_Met tracepane_nearest(W_ w, float3 o, float3 d, float far) {
    tracepane_Met best = tracepane_Met{far, 0u};
    for (uint i = 0u, i_end = scene_word(w, 28u); i < i_end; i++) {
        uint at = scene_word(w, 27u) + i * worldwide_paneSize;
        float3 n = vec_load(w, at + tracepane_out);
        float down = vec_dot(n, d);
        if (down != 0.0f) {
            float3 to = vec_sub(vec_load(w, at + tracepane_origin), o);
            float t = vec_dot(n, to) / down;
            if ((t > 0.0f && t < best.t) && tracepane_onFace(w, at, vec_sub(vec_mul(d, t), to))) {
                best = tracepane_Met{t, at};
            }
        }
    }
    return best;
}

static float tracepath_peak(float3 v) {
    return num_max(v.x, num_max(v.y, v.z));
}

template <typename W_>
static bool tracefire_alone(W_ w) {
    return ((w[scene_word(w, 29u) + tracefire_model] == 0u) && (w[scene_word(w, 29u) + tracefire_nextFire] == 0u)) && (w[scene_word(w, 29u) + tracefire_coupled] == 0u);
}

static tracesmokebox_Span tracesmokebox_chord(float3 p, float3 d, float3 low, float3 high, float far) {
    float from = 0.0f;
    float to = far;
    if (num_abs(d.x) < 1e-24f) {
        if (p.x < low.x || p.x > high.x) {
            return tracesmokebox_Span{0.0f, 0.0f};
        }
    } else {
        float a = (low.x - p.x) / d.x;
        float b = (high.x - p.x) / d.x;
        from = num_max(from, num_min(a, b));
        to = num_min(to, num_max(a, b));
    }
    if (num_abs(d.y) < 1e-24f) {
        if (p.y < low.y || p.y > high.y) {
            return tracesmokebox_Span{0.0f, 0.0f};
        }
    } else {
        float a = (low.y - p.y) / d.y;
        float b = (high.y - p.y) / d.y;
        from = num_max(from, num_min(a, b));
        to = num_min(to, num_max(a, b));
    }
    if (num_abs(d.z) < 1e-24f) {
        if (p.z < low.z || p.z > high.z) {
            return tracesmokebox_Span{0.0f, 0.0f};
        }
    } else {
        float a = (low.z - p.z) / d.z;
        float b = (high.z - p.z) / d.z;
        from = num_max(from, num_min(a, b));
        to = num_min(to, num_max(a, b));
    }
    if (to <= from) {
        return tracesmokebox_Span{0.0f, 0.0f};
    }
    return tracesmokebox_Span{from, to};
}

template <typename W_>
static float tracesmokebox_real(W_ w, uint at) {
    return real_of(w[at]);
}

template <typename W_>
static float tracesmokebox_pitch(W_ w, uint g, uint k) {
    if (w[g + 8u + k] == 0u) {
        return real_of(w[g + 4u]);
    }
    return real_of(w[g + 8u + k]);
}

template <typename W_>
static float3 tracesmokebox_corner(W_ w, uint g) {
    return float3(real_of(w[g + 5u]) + float(w[g]) * tracesmokebox_pitch(w, g, 0u), real_of(w[g + 6u]) + float(w[g + 1u]) * tracesmokebox_pitch(w, g, 1u), real_of(w[g + 7u]) + float(w[g + 2u]) * tracesmokebox_pitch(w, g, 2u));
}

template <typename W_>
far_call static tracesmokebox_Span tracesmokemany_boxOf(W_ w, uint block, float3 p, float3 d, float far) {
    if (w[block + tracesmokebox_KIND] == 0u) {
        uint g = block + w[block + tracesmokebox_LIGHT];
        return tracesmokebox_chord(p, d, vec_load(w, g + 5u), tracesmokebox_corner(w, g), far);
    }
    uint s = block + w[block + tracesmokebox_SETTINGS];
    if (w[s + tracesmokebox_SOME] == 0u) {
        return tracesmokebox_Span{0.0f, 0.0f};
    }
    return tracesmokebox_chord(p, d, vec_load(w, s + tracesmokebox_LOW), vec_load(w, s + tracesmokebox_HIGH), far);
}

template <typename W_>
static float tracesmokemany_real(W_ w, uint at) {
    return real_of(w[at]);
}

template <typename W_>
static float3 tracesmokemany_spot(W_ w, uint g, float3 p) {
    return float3((p.x - real_of(w[g + 5u])) / tracesmokebox_pitch(w, g, 0u) - 0.5f, (p.y - real_of(w[g + 6u])) / tracesmokebox_pitch(w, g, 1u) - 0.5f, (p.z - real_of(w[g + 7u])) / tracesmokebox_pitch(w, g, 2u) - 0.5f);
}

static float3 tracesmokebox_along(float3 p, float3 d, float t) {
    return float3(p.x + d.x * t, p.y + d.y * t, p.z + d.z * t);
}

template <typename W_>
static float tracesmokebox_one(W_ w, uint g, uint k, float x, float y, float z) {
    uint nx = w[g];
    uint ny = w[g + 1u];
    uint nz = w[g + 2u];
    float a = x;
    float b = y;
    float c = z;
    if (a > float(nx) - 1.0f) {
        a = float(nx) - 1.0f;
    }
    if (!(a > 0.0f)) {
        a = 0.0f;
    }
    if (b > float(ny) - 1.0f) {
        b = float(ny) - 1.0f;
    }
    if (!(b > 0.0f)) {
        b = 0.0f;
    }
    if (c > float(nz) - 1.0f) {
        c = float(nz) - 1.0f;
    }
    if (!(c > 0.0f)) {
        c = 0.0f;
    }
    uint ix = uint(a);
    uint iy = uint(b);
    uint iz = uint(c);
    a = a - float(ix);
    b = b - float(iy);
    c = c - float(iz);
    uint at = g + 16u + k + ((iz * ny + iy) * nx + ix) * 4u;
    uint sx = 0u;
    uint sy = 0u;
    uint sz = 0u;
    if (ix + 1u < nx) {
        sx = 4u;
    }
    if (iy + 1u < ny) {
        sy = nx * 4u;
    }
    if (iz + 1u < nz) {
        sz = nx * ny * 4u;
    }
    float p = real_of(w[at]);
    p = p + (real_of(w[at + sx]) - p) * a;
    float q = real_of(w[at + sy]);
    q = q + (real_of(w[at + sy + sx]) - q) * a;
    p = p + (q - p) * b;
    at = at + sz;
    float u = real_of(w[at]);
    u = u + (real_of(w[at + sx]) - u) * a;
    q = real_of(w[at + sy]);
    q = q + (real_of(w[at + sy + sx]) - q) * a;
    u = u + (q - u) * b;
    return p + (u - p) * c;
}

static float tracesmokebox_smooth(float a, float b, float x) {
    float t = num_clamp01((x - a) / (b - a));
    return t * t * (3.0f - 2.0f * t);
}

static float tracesmokebox_feather(float3 u, float wide) {
    if (!(wide > 0.0f)) {
        return 1.0f;
    }
    return tracesmokebox_smooth(0.0f, wide, 1.0f - num_abs(2.0f * u.x - 1.0f)) * tracesmokebox_smooth(0.0f, wide, 1.0f - num_abs(2.0f * u.y - 1.0f)) * tracesmokebox_smooth(0.0f, wide, 1.0f - num_abs(2.0f * u.z - 1.0f));
}

template <typename W_>
static float tracesmokemany_left(W_ w, uint first, float3 p, float3 d, float far, float time, float phase, uint seed) {
    float keeps = 1.0f;
    uint block = first;
    bool more = true;
    while (more) {
        tracesmokebox_Span c = tracesmokemany_boxOf(w, block, p, d, far);
        if (c.end > c.start) {
            float step = (c.end - c.start) / 36.0f;
            bool plain = w[block + tracesmokebox_KIND] == 0u;
            uint g = block + w[block + tracesmokebox_OPEN];
            uint h = block + w[block + tracesmokebox_CLOSE];
            float wide = 0.0f;
            bool still = false;
            if (!plain) {
                uint s = block + w[block + tracesmokebox_SETTINGS];
                wide = real_of(w[s + tracesmokebox_FEATHER]);
                still = w[s + tracesmokebox_STILL] != 0u;
            }
            float mass = 0.0f;
            for (uint i = 0u; i < 36u; i++) {
                float3 q = tracesmokemany_spot(w, g, tracesmokebox_along(p, d, c.start + step * (float(i) + phase)));
                float a = tracesmokebox_one(w, g, 3u, q.x, q.y, q.z);
                if (!still) {
                    a = a + (tracesmokebox_one(w, h, 3u, q.x, q.y, q.z) - a) * time;
                }
                if (wide > 0.0f) {
                    a = a * tracesmokebox_feather(float3((q.x + 0.5f) / float(w[g]), (q.y + 0.5f) / float(w[g + 1u]), (q.z + 0.5f) / float(w[g + 2u])), wide);
                }
                mass = mass + a;
                if (mass * step > 9.2f) {
                    return 0.0f;
                }
            }
            keeps = keeps * num_exp(0.0f - mass * step);
        }
        more = w[block + tracesmokebox_NEXT] != 0u;
        block = block + w[block + tracesmokebox_NEXT];
    }
    return keeps;
}

template <typename W_>
static uint tracefire_part(W_ w, uint which) {
    return scene_word(w, 29u) + w[scene_word(w, 29u) + which];
}

template <typename W_>
static float tracefire_real(W_ w, uint at) {
    return real_of(w[at]);
}

template <typename W_>
static float tracefire_cell(W_ w, uint g, uint k) {
    float x = real_of(w[g + 8u + k]);
    if (x == 0.0f) {
        return real_of(w[g + 4u]);
    }
    return x;
}

template <typename W_>
static tracefire_Span tracefire_span(W_ w, float3 p, float3 d, float far) {
    uint g = tracefire_part(w, tracefire_scatter);
    float from = 0.0f;
    float to = far;
    for (uint k = 0u; k < 3u; k++) {
        float low = real_of(w[g + 5u + k]);
        float high = low + float(w[g + k]) * tracefire_cell(w, g, k);
        float o = p.x;
        float way = d.x;
        if (k == 1u) {
            o = p.y;
            way = d.y;
        }
        if (k == 2u) {
            o = p.z;
            way = d.z;
        }
        if (num_abs(way) < 1e-24f) {
            if (o < low || o > high) {
                return tracefire_Span{0.0f, 0.0f};
            }
        } else {
            float a = (low - o) / way;
            float b = (high - o) / way;
            from = num_max(from, num_min(a, b));
            to = num_min(to, num_max(a, b));
        }
    }
    return tracefire_Span{from, to};
}

template <typename W_>
static float3 tracefire_inside(W_ w, uint g, float3 p) {
    return float3((p.x - real_of(w[g + 5u])) / tracefire_cell(w, g, 0u) - 0.5f, (p.y - real_of(w[g + 6u])) / tracefire_cell(w, g, 1u) - 0.5f, (p.z - real_of(w[g + 7u])) / tracefire_cell(w, g, 2u) - 0.5f);
}

static float3 tracefire_along(float3 p, float3 d, float t) {
    return float3(p.x + d.x * t, p.y + d.y * t, p.z + d.z * t);
}

static float tracefire_near(float x, uint n) {
    if (x < 0.0f) {
        return 0.0f;
    }
    if (x > float(n) - 1.0f) {
        return float(n) - 1.0f;
    }
    return x;
}

template <typename W_>
static float tracefire_four(W_ w, uint at, uint sx, uint sy, float fx, float fy) {
    float a = real_of(w[at]);
    a = a + (real_of(w[at + sx]) - a) * fx;
    float b = real_of(w[at + sy]);
    b = b + (real_of(w[at + sy + sx]) - b) * fx;
    return a + (b - a) * fy;
}

template <typename W_>
static float tracefire_eight(W_ w, uint at, uint sx, uint sy, uint sz, float fx, float fy, float fz) {
    float a = tracefire_four(w, at, sx, sy, fx, fy);
    return a + (tracefire_four(w, at + sz, sx, sy, fx, fy) - a) * fz;
}

template <typename W_>
far_call static tracefire_Heat tracefire_tap(W_ w, uint g, float3 q) {
    uint nx = w[g];
    uint ny = w[g + 1u];
    uint nz = w[g + 2u];
    float x = tracefire_near(q.x, nx);
    float y = tracefire_near(q.y, ny);
    float z = tracefire_near(q.z, nz);
    uint ix = uint(x);
    uint iy = uint(y);
    uint iz = uint(z);
    uint at = g + 16u + ((iz * ny + iy) * nx + ix) * 4u;
    uint sx = 0u;
    uint sy = 0u;
    uint sz = 0u;
    if (ix + 1u < nx) {
        sx = 4u;
    }
    if (iy + 1u < ny) {
        sy = nx * 4u;
    }
    if (iz + 1u < nz) {
        sz = nx * ny * 4u;
    }
    x = x - float(ix);
    y = y - float(iy);
    z = z - float(iz);
    return tracefire_Heat{tracefire_eight(w, at, sx, sy, sz, x, y, z), tracefire_eight(w, at + 1u, sx, sy, sz, x, y, z), tracefire_eight(w, at + 2u, sx, sy, sz, x, y, z), tracefire_eight(w, at + 3u, sx, sy, sz, x, y, z)};
}

template <typename W_>
static tracefire_Heat tracefire_flame(W_ w, float3 q, float time) {
    tracefire_Heat a = tracefire_tap(w, tracefire_part(w, tracefire_flameOpen), q);
    tracefire_Heat b = tracefire_tap(w, tracefire_part(w, tracefire_flameClose), q);
    return tracefire_Heat{num_mix(a.r, b.r, time), num_mix(a.g, b.g, time), num_mix(a.b, b.b, time), num_mix(a.a, b.a, time)};
}

template <typename W_>
far_call static float tracefire_left(W_ w, float3 p, float3 d, float far, float time, float phase) {
    if (!tracefire_alone(w)) {
        return tracesmokemany_left(w, scene_word(w, 29u), p, d, far, time, phase, word_of(phase));
    }
    tracefire_Span c = tracefire_span(w, p, d, far);
    if (c.end <= c.start) {
        return 1.0f;
    }
    uint g = tracefire_part(w, tracefire_flameOpen);
    float step = (c.end - c.start) / 9.0f;
    float3 a = tracefire_inside(w, g, tracefire_along(p, d, c.start + step * phase));
    float3 b = vec_sub(tracefire_inside(w, g, tracefire_along(p, d, c.start + step * (phase + 1.0f))), a);
    float mass = 0.0f;
    for (uint i = 0u; i < 9u; i++) {
        tracefire_Heat h = tracefire_flame(w, tracefire_along(a, b, float(i)), time);
        mass = mass + h.a;
    }
    return num_exp(0.0f - mass * step);
}

static ulong num_mix64(ulong x) {
    ulong a = (x ^ (uint(x >> 33u))) * 0xFF51AFD7ED558CCDul;
    ulong b = (a ^ (uint(a >> 33u))) * 0xC4CEB9FE1A85EC53ul;
    return b ^ (uint(b >> 33u));
}

template <typename R_>
static void tracesmokebox_begin(R_ r, ulong seed, uint salt) {
    uint s = uint(num_mix64(num_hash2(seed, salt)) & tracesmokebox_LOW32);
    if (s == 0u) {
        s = 1u;
    }
    r[tracesmokebox_SEED] = s;
}

static ulong tracesmokemany_hash(uint seed, float phase) {
    return num_hash2(seed, word_of(phase));
}

static float3 tracesmokebox_gray(float x) {
    return float3(x, x, x);
}

template <typename W_>
static tracesmokebox_Phase tracesmokebox_phaseOf(W_ w, uint s) {
    uint a = s + tracesmokebox_PHASE;
    return tracesmokebox_Phase{real_of(w[a]), real_of(w[a + 1u]), real_of(w[a + 2u]), real_of(w[a + 3u]), real_of(w[a + 4u]), real_of(w[a + 5u]), w[a + 6u] != 0u};
}

template <typename W_>
static float tracesmokefine_real(W_ w, uint at) {
    return real_of(w[at]);
}

static float tracesmokefine_register(float x, float y, float t, float late, float time) {
    if (num_ceil((x - late) / tracesmokefine_PERIOD) == num_ceil((y - late) / tracesmokefine_PERIOD)) {
        return time;
    }
    if (num_ceil((t - late) / tracesmokefine_PERIOD) == num_ceil((x - late) / tracesmokefine_PERIOD)) {
        return 0.0f;
    }
    return 1.0f;
}

template <typename W_>
static tracesmokefine_Clock tracesmokefine_clock(W_ w, uint fine, float time, float tall) {
    float x = real_of(w[fine + tracesmokefine_OPEN]);
    float y = real_of(w[fine + tracesmokefine_CLOSE]);
    float t = x + (y - x) * time;
    return tracesmokefine_Clock{tracesmokefine_register(x, y, t, 0.0f, time), tracesmokefine_register(x, y, t, 72.0f, time), 0.5f - 0.5f * num_cos(t * num_tau() / tracesmokefine_PERIOD), num_max(0.22f * real_of(w[fine + tracesmokefine_RADIUS]), 3.6f * tall)};
}

template <typename W_>
static uint tracesmokewalk_index(W_ w, uint b, uint k, float x) {
    float u = (x - real_of(w[b + 5u + k])) / real_of(w[b + 8u + k]);
    if (!(u > 0.0f)) {
        return 0u;
    }
    uint i = uint(u);
    if (i >= w[b + k]) {
        return w[b + k] - 1u;
    }
    return i;
}

template <typename W_>
static float tracesmokewalk_face(W_ w, uint b, uint k, float p, float d, float q) {
    if (num_abs(d) <= 1e-08f) {
        return tracesmokewalk_NEVER;
    }
    float i = float(tracesmokewalk_index(w, b, k, q));
    if (d > 0.0f) {
        i = i + 1.0f;
    }
    return (real_of(w[b + 5u + k]) + i * real_of(w[b + 8u + k]) - p) / d;
}

template <typename W_>
far_call static float tracesmokewalk_brickEnd(W_ w, uint b, float3 p, float3 d, float t, float far) {
    float e = num_max(1e-06f, num_abs(t) * 1e-06f);
    float3 q = tracesmokebox_along(p, d, t + e);
    float x = num_min(tracesmokewalk_face(w, b, 0u, p.x, d.x, q.x), num_min(tracesmokewalk_face(w, b, 1u, p.y, d.y, q.y), tracesmokewalk_face(w, b, 2u, p.z, d.z, q.z)));
    return num_min(far, num_max(x, t + e));
}

template <typename W_>
static float tracesmokewalk_brick(W_ w, uint b, float3 p) {
    return real_of(w[b + 16u + ((tracesmokewalk_index(w, b, 2u, p.z) * w[b + 1u] + tracesmokewalk_index(w, b, 1u, p.y)) * w[b] + tracesmokewalk_index(w, b, 0u, p.x)) * 2u]);
}

static float tracesmokefine_fraction(float x) {
    return x - num_floor(x);
}

template <typename W_>
far_call static float tracesmokebox_thick(W_ w, uint block, uint s, float3 p, float time) {
    float x = (p.x - real_of(w[s + tracesmokebox_CORNER])) * real_of(w[s + tracesmokebox_RATE]) - 0.5f;
    float y = (p.y - real_of(w[s + tracesmokebox_CORNER + 1u])) * real_of(w[s + tracesmokebox_RATE + 1u]) - 0.5f;
    float z = (p.z - real_of(w[s + tracesmokebox_CORNER + 2u])) * real_of(w[s + tracesmokebox_RATE + 2u]) - 0.5f;
    float a = tracesmokebox_one(w, block + w[block + tracesmokebox_OPEN], 3u, x, y, z);
    if (w[s + tracesmokebox_STILL] != 0u) {
        return a;
    }
    return a + (tracesmokebox_one(w, block + w[block + tracesmokebox_CLOSE], 3u, x, y, z) - a) * time;
}

template <typename W_>
far_call static tracesmokebox_Four tracesmokebox_four(W_ w, uint g, float x, float y, float z) {
    return tracesmokebox_Four{tracesmokebox_one(w, g, 0u, x, y, z), tracesmokebox_one(w, g, 1u, x, y, z), tracesmokebox_one(w, g, 2u, x, y, z), tracesmokebox_one(w, g, 3u, x, y, z)};
}

static uint tracesmokefine_mapWord(uint k) {
    if (k == 3u) {
        return 5u;
    }
    return tracesmokefine_MAPS + k;
}

static float3 tracesmokefine_turned(float3 v) {
    return float3(0.8f * v.x - 0.36f * v.y + 0.48f * v.z, 0.6f * v.x + 0.48f * v.y - 0.64f * v.z, 0.8f * v.y + 0.6f * v.z);
}

static int pyrotile_whole(float x) {
    int i = int(x);
    if (float(i) > x) {
        return i - 1;
    }
    return i;
}

template <typename T_, typename OUT_>
far_call static void pyrotile_read(T_ t, uint at, uint size, uint count, float3 p, OUT_ out, uint to) {
    float x = p.x * 64.0f - 0.5f;
    float y = p.y * 64.0f - 0.5f;
    float z = p.z * 64.0f - 0.5f;
    int ix = pyrotile_whole(x);
    int iy = pyrotile_whole(y);
    int iz = pyrotile_whole(z);
    float fx = x - float(ix);
    float fy = y - float(iy);
    float fz = z - float(iz);
    uint x0 = uint(ix) & 63u;
    uint x1 = x0 + 1u & 63u;
    uint y0 = (uint(iy) & 63u) << 6u;
    uint y1 = y0 + 64u & 4032u;
    uint z0 = (uint(iz) & 63u) << 12u;
    uint z1 = z0 + 4096u & 258048u;
    uint a = at + (z0 + y0 + x0) * size;
    uint b = at + (z0 + y0 + x1) * size;
    uint c = at + (z0 + y1 + x0) * size;
    uint d = at + (z0 + y1 + x1) * size;
    uint e = at + (z1 + y0 + x0) * size;
    uint f = at + (z1 + y0 + x1) * size;
    uint g = at + (z1 + y1 + x0) * size;
    uint h = at + (z1 + y1 + x1) * size;
    float w0 = (1.0f - fx) * (1.0f - fy);
    float w1 = fx * (1.0f - fy);
    float w2 = (1.0f - fx) * fy;
    float w3 = fx * fy;
    for (uint k = 0u, k_end = count; k < k_end; k++) {
        float low = w0 * real_of(t[a + k]) + w1 * real_of(t[b + k]) + w2 * real_of(t[c + k]) + w3 * real_of(t[d + k]);
        float high = w0 * real_of(t[e + k]) + w1 * real_of(t[f + k]) + w2 * real_of(t[g + k]) + w3 * real_of(t[h + k]);
        out[to + k] = word_of(low + (high - low) * fz);
    }
}

template <typename W_, typename R_>
far_call static void tracesmokefine_band(W_ w, uint tile, float3 a, float3 b, float footA, float footB, float size, float shift, float blend, float apart, float share, R_ r) {
    float fa = 1.0f - tracesmokebox_smooth(0.26f, 0.5f, footA / size);
    float fb = 1.0f - tracesmokebox_smooth(0.26f, 0.5f, footB / size);
    if (num_max(fa, fb) <= 0.0f) {
        return;
    }
    float k = 0.125f / size;
    pyrotile_read(w, tile, 2u, 2u, float3(a.x * k + shift, a.y * k + shift, a.z * k + shift), r, tracesmokefine_TAP);
    pyrotile_read(w, tile, 2u, 2u, float3(b.x * k + shift, b.y * k + shift, b.z * k + shift), r, tracesmokefine_TAP + 2u);
    float ax = 0.5949f - tracesmokebox_smooth(0.04f, 0.88f, real_of(r[tracesmokefine_TAP]));
    float ay = tracesmokebox_smooth(0.22f, 0.59f, real_of(r[tracesmokefine_TAP])) * (1.0f - tracesmokebox_smooth(0.012f, 0.14f, real_of(r[tracesmokefine_TAP + 1u])));
    float bx = 0.5949f - tracesmokebox_smooth(0.04f, 0.88f, real_of(r[tracesmokefine_TAP + 2u]));
    float by = tracesmokebox_smooth(0.22f, 0.59f, real_of(r[tracesmokefine_TAP + 2u])) * (1.0f - tracesmokebox_smooth(0.012f, 0.14f, real_of(r[tracesmokefine_TAP + 3u])));
    float alike = num_exp(-2.8f * apart / num_max(size * size, 1e-10f));
    float gain = 1.0f / sqrt(num_max(0.5f, 1.0f - 2.0f * blend * (1.0f - blend) * (1.0f - alike)));
    r[tracesmokefine_FIELD] = word_of(real_of(r[tracesmokefine_FIELD]) + share * num_mix(fb * bx, fa * ax, blend) * gain);
    r[tracesmokefine_FIELD + 1u] = word_of(real_of(r[tracesmokefine_FIELD + 1u]) + share * num_mix(fb * by, fa * ay, blend));
}

template <typename W_, typename R_>
far_call static tracesmokefine_Skin tracesmokefine_detail(W_ w, uint fine, float3 p, tracesmokefine_Clock k, float cell, float foot, float raw, float strength, R_ r) {
    float q = raw * cell;
    float shell = tracesmokebox_smooth(0.0008f, 0.014f, q) * (1.0f - tracesmokebox_smooth(0.3f, 0.85f, q)) * strength;
    if (shell < 0.001f || foot >= 0.25f * k.size) {
        return tracesmokefine_Skin{raw, 0.0f, 0.0f};
    }
    uint g = fine + w[fine + tracesmokefine_MAPS];
    float x = (p.x - real_of(w[g + 5u])) / tracesmokebox_pitch(w, g, 0u) - 0.5f;
    float y = (p.y - real_of(w[g + 6u])) / tracesmokebox_pitch(w, g, 1u) - 0.5f;
    float z = (p.z - real_of(w[g + 7u])) / tracesmokebox_pitch(w, g, 2u) - 0.5f;
    tracesmokebox_Four a0 = tracesmokebox_four(w, g, x, y, z);
    tracesmokebox_Four b0 = tracesmokebox_four(w, fine + w[fine + tracesmokefine_mapWord(1u)], x, y, z);
    tracesmokebox_Four a1 = tracesmokebox_four(w, fine + w[fine + tracesmokefine_mapWord(2u)], x, y, z);
    tracesmokebox_Four b1 = tracesmokebox_four(w, fine + w[fine + tracesmokefine_mapWord(3u)], x, y, z);
    float3 a = vec_mix(float3(a0.r, a0.g, a0.b), float3(a1.r, a1.g, a1.b), k.a);
    float3 b = vec_mix(float3(b0.r, b0.g, b0.b), float3(b1.r, b1.g, b1.b), k.b);
    float footA = foot * num_max(num_mix(a0.a, a1.a, k.a), 1.0f);
    float footB = foot * num_max(num_mix(b0.a, b1.a, k.b), 1.0f);
    if (num_min(footA, footB) >= 0.25f * k.size) {
        return tracesmokefine_Skin{raw, 0.0f, 0.0f};
    }
    float3 gap = vec_sub(a, b);
    float apart = vec_dot(gap, gap);
    uint tile = fine + w[fine + tracesmokefine_TILE];
    float shift = real_of(w[fine + tracesmokefine_SHIFT]);
    a = tracesmokefine_turned(vec_add(p, a));
    b = tracesmokefine_turned(vec_add(p, b));
    r[tracesmokefine_FIELD] = 0u;
    r[tracesmokefine_FIELD + 1u] = 0u;
    tracesmokefine_band(w, tile, a, b, footA, footB, 0.5f * k.size, shift + 0.41f, k.blend, apart, 0.49f, r);
    a = tracesmokefine_turned(a);
    b = tracesmokefine_turned(b);
    tracesmokefine_band(w, tile, a, b, footA, footB, 0.261f * k.size, shift + 0.63f, k.blend, apart, 0.32f, r);
    a = tracesmokefine_turned(a);
    b = tracesmokefine_turned(b);
    tracesmokefine_band(w, tile, a, b, footA, footB, 0.136f * k.size, shift + 0.87f, k.blend, apart, 0.19f, r);
    float lobe = real_of(r[tracesmokefine_FIELD]);
    float e = (q - 0.07f) / (q + 0.07f);
    float d = 1.65f * lobe;
    float moved = 0.5f * (tracesmokebox_smooth(-0.46f, 0.46f, e + d) - tracesmokebox_smooth(-0.46f, 0.46f, e - d));
    return tracesmokefine_Skin{raw * num_clamp(1.0f + shell * (1.55f * lobe + 1.1f * moved), 0.07f, 2.15f), shell * real_of(r[tracesmokefine_FIELD + 1u]), shell};
}

template <typename W_>
static float3 tracesmokebox_inside(W_ w, uint s, uint g, float3 p) {
    return float3((p.x - real_of(w[s + tracesmokebox_CORNER])) * real_of(w[s + tracesmokebox_RATE]) / float(w[g]), (p.y - real_of(w[s + tracesmokebox_CORNER + 1u])) * real_of(w[s + tracesmokebox_RATE + 1u]) / float(w[g + 1u]), (p.z - real_of(w[s + tracesmokebox_CORNER + 2u])) * real_of(w[s + tracesmokebox_RATE + 2u]) / float(w[g + 2u]));
}

static float tracesmokebox_lobe(float mu, float g) {
    float d = num_max(1e-05f, 1.0f + g * g - 2.0f * g * num_clamp(mu, -1.0f, 1.0f));
    return (1.0f - g * g) * tracesmokebox_FLAT / (d * sqrt(d));
}

static float tracesmokebox_draine(float mu, float g, float alpha, float norm) {
    float u = num_clamp(mu, -1.0f, 1.0f);
    float d = num_max(1e-05f, 1.0f + g * g - 2.0f * g * u);
    return norm * (1.0f + alpha * u * u) / (d * sqrt(d));
}

static float tracesmokebox_turned(tracesmokebox_Phase h, float mu, float relax) {
    if (relax >= 0.99f) {
        return tracesmokebox_FLAT;
    }
    float p = 0.0f;
    if (h.wet) {
        p = (1.0f - h.share) * tracesmokebox_lobe(mu, h.narrow) + h.share * tracesmokebox_draine(mu, h.wide, h.alpha, h.norm);
    } else {
        p = tracesmokebox_lobe(mu, h.g);
    }
    return p + (tracesmokebox_FLAT - p) * relax;
}

static float tracesmokebox_luma(float3 c) {
    return 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z;
}

template <typename W_, typename R_>
static float3 tracesmokefine_shade(W_ w, uint block, uint s, uint fine, tracesmokebox_Phase h, tracesmokefine_Clock k, float3 p, float3 d, float time, float cell, float foot, float raw, tracesmokefine_Skin v, float strength, float3 many, float3 hotIn, R_ r) {
    uint g = fine + w[fine + tracesmokefine_FLOW];
    tracesmokebox_Four f = tracesmokebox_four(w, g, (p.x - real_of(w[g + 5u])) / tracesmokebox_pitch(w, g, 0u) - 0.5f, (p.y - real_of(w[g + 6u])) / tracesmokebox_pitch(w, g, 1u) - 0.5f, (p.z - real_of(w[g + 7u])) / tracesmokebox_pitch(w, g, 2u) - 0.5f);
    float3 j = vec_mul(float3(f.r, f.g, f.b), 1.0f / num_max(f.a, 1e-05f));
    float square = vec_dot(j, j);
    float3 key = vec_mul(j, 1.0f / sqrt(num_max(square, 1e-09f)));
    float clear = tracesmokebox_smooth(0.025f, 0.48f, square);
    float3 hot = vec_mul(hotIn, num_mix(1.0f, num_clamp(4.0f * num_pi() * tracesmokebox_turned(h, vec_dot(d, key), 0.14f), 0.3f, 8.5f), clear));
    if (v.shell < 0.001f) {
        return vec_add(many, hot);
    }
    float share = clear * tracesmokebox_smooth(0.025f, 0.38f, tracesmokebox_luma(hot) / num_max(tracesmokebox_luma(vec_add(hot, many)), 1e-05f));
    float3 way = vec_mix(float3(0.0f, 1.0f, 0.0f), key, share);
    float size = vec_dot(way, way);
    if (size > 1e-05f) {
        way = vec_mul(way, 1.0f / sqrt(size));
    } else {
        way = float3(0.0f, 1.0f, 0.0f);
    }
    float e = num_clamp(1.12f * foot, 0.16f * cell, 0.42f * cell);
    float3 q = tracesmokebox_along(p, way, e);
    float3 low = vec_load(w, s + tracesmokebox_CORNER);
    float3 top = tracesmokebox_corner(w, block + w[block + tracesmokebox_OPEN]);
    float beyond = 0.0f;
    if (((((q.x >= low.x && q.y >= low.y) && q.z >= low.z) && q.x <= top.x) && q.y <= top.y) && q.z <= top.z) {
        beyond = tracesmokebox_thick(w, block, s, q, time);
    }
    tracesmokefine_Skin other = tracesmokefine_detail(w, fine, q, k, cell, foot, beyond, strength, r);
    float slope = v.shell * (v.sigma - other.sigma) / (v.sigma + other.sigma + 0.014f / cell);
    float shadow = num_exp(0.0f - num_clamp(0.5f * e * (v.sigma - raw + other.sigma - beyond) + 0.36f * num_max(0.0f - slope, 0.0f), -0.2f, 0.78f));
    return vec_add(vec_mul(many, (1.0f - 0.21f * v.seam) * (1.0f + num_mix(0.42f, 0.2f, share) * slope)), vec_mul(hot, (1.0f - 0.12f * v.seam) * num_clamp(1.0f + 0.93f * slope, 0.36f, 1.75f) * shadow));
}

template <typename W_, typename R_>
far_call static void tracesmokebox_heat(W_ w, uint block, uint s, float3 p, float time, R_ r) {
    float x = (p.x - real_of(w[s + tracesmokebox_CORNER])) * real_of(w[s + tracesmokebox_RATE]) - 0.5f;
    float y = (p.y - real_of(w[s + tracesmokebox_CORNER + 1u])) * real_of(w[s + tracesmokebox_RATE + 1u]) - 0.5f;
    float z = (p.z - real_of(w[s + tracesmokebox_CORNER + 2u])) * real_of(w[s + tracesmokebox_RATE + 2u]) - 0.5f;
    uint g = block + w[block + tracesmokebox_OPEN];
    uint h = block + w[block + tracesmokebox_CLOSE];
    for (uint k = 0u; k < 4u; k++) {
        float a = tracesmokebox_one(w, g, k, x, y, z);
        if (w[s + tracesmokebox_STILL] == 0u) {
            a = a + (tracesmokebox_one(w, h, k, x, y, z) - a) * time;
        }
        r[tracesmokebox_HEAT + k] = word_of(a);
    }
}

template <typename W_, typename R_>
static float tracesmokefine_cross(W_ w, uint block, float3 p, float3 d, float far, float time, float phase, float pitch, R_ r) {
    uint s = block + w[block + tracesmokebox_SETTINGS];
    uint fine = block + w[s + tracesmokebox_FINE];
    vec_store(r, tracesmokebox_SUM, tracesmokebox_gray(0.0f));
    if (w[s + tracesmokebox_SOME] == 0u) {
        return 1.0f;
    }
    tracesmokebox_Span c = tracesmokebox_chord(p, d, vec_load(w, s + tracesmokebox_LOW), vec_load(w, s + tracesmokebox_HIGH), far);
    if (c.end <= c.start) {
        return 1.0f;
    }
    bool eye = pitch > 0.0f;
    float cut = 0.004f;
    if (eye) {
        cut = 0.001f;
    }
    tracesmokebox_Phase h = tracesmokebox_phaseOf(w, s);
    float cell = real_of(w[s + tracesmokebox_CELL]);
    float amount = real_of(w[s + tracesmokebox_DETAIL]);
    float strength = num_clamp01((amount - 0.55f) / 1.3f);
    float floor = num_mix(0.76f, 0.58f, num_clamp01((amount - 1.6f) / 1.4f));
    tracesmokefine_Clock k = tracesmokefine_clock(w, fine, time, 1.0f / real_of(w[s + tracesmokebox_RATE + 1u]));
    uint b = block + w[s + tracesmokebox_BRICKS];
    uint g = fine + w[fine + tracesmokefine_LIGHT];
    uint turn = fine + w[fine + tracesmokefine_TURN];
    uint open = block + w[block + tracesmokebox_OPEN];
    float wide = real_of(w[s + tracesmokebox_FEATHER]);
    float3 sum = tracesmokebox_gray(0.0f);
    float keeps = 1.0f;
    float prior = 0.0f;
    bool split = false;
    float t = c.start;
    while (t < c.end && keeps > cut) {
        float stop = tracesmokewalk_brickEnd(w, b, p, d, t, c.end);
        if (tracesmokewalk_brick(w, b, tracesmokebox_along(p, d, 0.5f * (t + stop))) > 1e-05f) {
            float at = t;
            float u = phase;
            for (uint turnNo = 0u; turnNo < 96u; turnNo++) {
                if (at >= stop || keeps <= cut) {
                    break;
                }
                bool near = eye && keeps >= 0.12f;
                float edge = num_clamp(0.93f * at * pitch, 0.16f * cell, 0.32f * cell);
                float wish = 1.25f * cell;
                if (near) {
                    wish = edge;
                    if (prior < 0.001f) {
                        wish = 0.56f * cell;
                    } else if (prior > 0.85f) {
                        wish = 0.36f * cell;
                    }
                } else if (eye && keeps > 0.02f) {
                    wish = 0.78f * cell;
                }
                float least = (stop - at) / float(96u - turnNo);
                float ds = num_min(stop - at, num_max(wish, least));
                u = tracesmokefine_fraction(u + 0.754877666f);
                float jitter = 0.25f + 0.5f * u;
                float3 x = tracesmokebox_along(p, d, at + ds * jitter);
                float raw = tracesmokebox_thick(w, block, s, x, time);
                if (((near && prior < 0.001f) && raw * cell > 0.001f) && ds > 1.12f * edge) {
                    ds = num_max(least, edge);
                    x = tracesmokebox_along(p, d, at + ds * jitter);
                    raw = tracesmokebox_thick(w, block, s, x, time);
                }
                if (((near && !split) && prior < 0.03f) && raw * cell >= 0.03f) {
                    if (cell * tracesmokebox_thick(w, block, s, tracesmokebox_along(p, d, at), time) < 0.03f && cell * tracesmokebox_thick(w, block, s, tracesmokebox_along(p, d, at + ds), time) >= 0.03f) {
                        float part = 0.75f;
                        if (cell * tracesmokebox_thick(w, block, s, tracesmokebox_along(p, d, at + 0.5f * ds), time) >= 0.03f) {
                            part = 0.25f;
                        }
                        ds = num_max(least, ds * part);
                        split = true;
                        x = tracesmokebox_along(p, d, at + ds * jitter);
                        raw = tracesmokebox_thick(w, block, s, x, time);
                    }
                }
                float foot = num_max((at + ds * jitter) * pitch, ds);
                prior = raw * cell;
                float much = strength * tracesmokebox_smooth(0.12f, 0.23f, keeps);
                tracesmokefine_Skin v = tracesmokefine_Skin{raw, 0.0f, 0.0f};
                if (near && raw > 0.0001f) {
                    v = tracesmokefine_detail(w, fine, x, k, cell, foot, raw, much, r);
                }
                float sigma = v.sigma;
                if (wide > 0.0f) {
                    sigma = sigma * tracesmokebox_feather(tracesmokebox_inside(w, s, open, x), wide);
                }
                if (sigma > 0.0001f) {
                    float qx = (x.x - real_of(w[g + 5u])) / tracesmokebox_pitch(w, g, 0u) - 0.5f;
                    float qy = (x.y - real_of(w[g + 6u])) / tracesmokebox_pitch(w, g, 1u) - 0.5f;
                    float qz = (x.z - real_of(w[g + 7u])) / tracesmokebox_pitch(w, g, 2u) - 0.5f;
                    tracesmokebox_Four m = tracesmokebox_four(w, g, qx, qy, qz);
                    tracesmokebox_Four e = tracesmokebox_four(w, turn, qx, qy, qz);
                    float f = tracesmokebox_smooth(0.0f, 0.06f, e.a) / num_max(e.a, 0.0001f);
                    float3 light = tracesmokefine_shade(w, block, s, fine, h, k, x, d, time, cell, foot, raw, v, much, float3(m.r * f, m.g * f, m.b * f), float3(e.r * f, e.g * f, e.b * f), r);
                    tracesmokebox_heat(w, block, s, x, time, r);
                    light = vec_mul(light, num_clamp(real_of(r[tracesmokebox_HEAT]), floor, 1.02f));
                    float pass = num_exp(0.0f - ds * sigma);
                    sum = vec_add(sum, vec_mul(light, keeps * (1.0f - pass)));
                    keeps = keeps * pass;
                }
                at = at + ds;
            }
        }
        t = stop;
    }
    vec_store(r, tracesmokebox_SUM, sum);
    return keeps;
}

template <typename W_>
static float tracesmokejet_two(W_ w, uint at, uint k, float time) {
    float a = real_of(w[at + k]);
    return a + (real_of(w[at + tracesmokejet_ROW + k]) - a) * time;
}

template <typename E_>
static void tracesmokejet_put(E_ e, uint at, float3 v) {
    e[at] = v.x;
    e[at + 1u] = v.y;
    e[at + 2u] = v.z;
}

template <typename W_>
static float tracesmokejet_real(W_ w, uint at) {
    return real_of(w[at]);
}

static float tracesmokejet_fraction(float x) {
    return x - num_floor(x);
}

template <typename W_, typename E_>
static void tracesmokejet_pose(W_ w, uint at, float time, E_ e, uint to) {
    for (uint k = 0u; k < 3u; k++) {
        e[to + k] = tracesmokejet_two(w, at, tracesmokejet_ORIGIN + k, time);
    }
    float3 axis = vec_unit(float3(tracesmokejet_two(w, at, tracesmokejet_AXIS, time), tracesmokejet_two(w, at, tracesmokejet_AXIS + 1u, time), tracesmokejet_two(w, at, tracesmokejet_AXIS + 2u, time)));
    tracesmokejet_put(e, to + tracesmokejet_P_AXIS, axis);
    float a = (1.0f - time) * float(w[at + tracesmokejet_ACTIVE]);
    float b = time * float(w[at + tracesmokejet_ROW + tracesmokejet_ACTIVE]);
    for (uint k = 0u; k < 3u; k++) {
        e[to + tracesmokejet_P_LIGHT + k] = a * real_of(w[at + tracesmokejet_RADIANCE + k]) + b * real_of(w[at + tracesmokejet_ROW + tracesmokejet_RADIANCE + k]);
        e[to + tracesmokejet_P_SHEATH + k] = a * real_of(w[at + tracesmokejet_SHEATH + k]) + b * real_of(w[at + tracesmokejet_ROW + tracesmokejet_SHEATH + k]);
    }
    e[to + tracesmokejet_P_NEAR] = tracesmokejet_two(w, at, tracesmokejet_NEAR, time);
    e[to + tracesmokejet_P_FAR] = tracesmokejet_two(w, at, tracesmokejet_FAR, time);
    e[to + tracesmokejet_P_LENGTH] = tracesmokejet_two(w, at, tracesmokejet_LENGTH, time);
    e[to + tracesmokejet_P_ABSORBS] = a * real_of(w[at + tracesmokejet_ABSORBS]) + b * real_of(w[at + tracesmokejet_ROW + tracesmokejet_ABSORBS]);
    e[to + tracesmokejet_P_CORE] = tracesmokejet_two(w, at, tracesmokejet_CORE, time);
    e[to + tracesmokejet_P_CELLS] = tracesmokejet_two(w, at, tracesmokejet_CELLS, time);
    float seed = float(w[at + tracesmokejet_SEED] % 65536u) * (1.0f - time) + float(w[at + tracesmokejet_ROW + tracesmokejet_SEED] % 65536u) * time;
    e[to + tracesmokejet_P_CLOCK] = tracesmokejet_fraction(0.61803399f * seed) - tracesmokejet_two(w, at, tracesmokejet_TIME, time);
    e[to + tracesmokejet_P_SPEED] = tracesmokejet_two(w, at, tracesmokejet_SPEED, time);
    float3 ref = float3(0.0f, 1.0f, 0.0f);
    if (num_abs(axis.y) >= 0.95f) {
        ref = float3(1.0f, 0.0f, 0.0f);
    }
    float3 x = vec_unit(vec_cross(ref, axis));
    tracesmokejet_put(e, to + tracesmokejet_P_X, x);
    tracesmokejet_put(e, to + tracesmokejet_P_Y, vec_cross(axis, x));
}

template <typename W_, typename GIVEN_>
static void tracesmokejet_poses(W_ w, uint at, uint count, float time, GIVEN_ e) {
    for (uint i_ = 0; i_ < count * tracesmokejet_POSE + 1u; i_++) {
        e[i_] = 0;
    }
    for (uint k = 0u, k_end = count; k < k_end; k++) {
        tracesmokejet_pose(w, at + k * tracesmokejet_PAIR, time, e, k * tracesmokejet_POSE);
    }
    return;
}

template <typename E_>
static float3 tracesmokejet_get(E_ e, uint at) {
    return float3(e[at], e[at + 1u], e[at + 2u]);
}

template <typename E_>
static tracesmokejet_Span tracesmokejet_span(E_ e, uint a, float3 p, float3 d, float far) {
    float3 n = tracesmokejet_get(e, a + tracesmokejet_P_AXIS);
    float3 v = vec_sub(p, tracesmokejet_get(e, a));
    float z = vec_dot(v, n);
    float dz = vec_dot(d, n);
    float long_ = e[a + tracesmokejet_P_LENGTH];
    float low = 0.0f;
    float high = far;
    if (num_abs(dz) < 1e-12f) {
        if (z < 0.0f || z > long_) {
            return tracesmokejet_Span{0.0f, 0.0f};
        }
    } else {
        float u = (0.0f - z) / dz;
        float q = (long_ - z) / dz;
        low = num_max(0.0f, num_min(u, q));
        high = num_min(far, num_max(u, q));
        if (high <= low) {
            return tracesmokejet_Span{0.0f, 0.0f};
        }
    }
    float h = num_clamp(0.0f - vec_dot(v, d), low, high);
    v = vec_add(v, vec_mul(d, h));
    z = vec_dot(v, n);
    float3 s = vec_sub(d, vec_mul(n, dz));
    float3 b = vec_sub(v, vec_mul(n, z));
    float r = e[a + tracesmokejet_P_NEAR] + (e[a + tracesmokejet_P_FAR] - e[a + tracesmokejet_P_NEAR]) * z / long_;
    float k = dz * (e[a + tracesmokejet_P_FAR] - e[a + tracesmokejet_P_NEAR]) / long_;
    float aa = vec_dot(s, s) - k * k;
    float bb = vec_dot(s, b) - k * r;
    float cc = vec_dot(b, b) - r * r;
    if (num_abs(aa) < 1e-12f) {
        if (num_abs(bb) < 1e-14f) {
            if (cc > 0.0f) {
                return tracesmokejet_Span{0.0f, 0.0f};
            }
        } else if (bb < 0.0f) {
            low = num_max(low, h - 0.5f * cc / bb);
        } else {
            high = num_min(high, h - 0.5f * cc / bb);
        }
    } else {
        float disc = bb * bb - aa * cc;
        if (disc < 0.0f) {
            if (aa < 0.0f) {
                return tracesmokejet_Span{low, high};
            }
            return tracesmokejet_Span{0.0f, 0.0f};
        }
        float root = sqrt(disc);
        if (bb < 0.0f) {
            root = 0.0f - root;
        }
        float q = 0.0f - bb - root;
        float x = h + q / aa;
        float y = h - bb / aa;
        if (q != 0.0f) {
            y = h + cc / q;
        }
        if (aa > 0.0f) {
            high = num_min(high, num_max(x, y));
            low = num_max(low, num_min(x, y));
        } else if (k < 0.0f) {
            high = num_min(high, num_min(x, y));
        } else if (k > 0.0f) {
            low = num_max(low, num_max(x, y));
        }
    }
    if (high > low) {
        return tracesmokejet_Span{low, high};
    }
    return tracesmokejet_Span{0.0f, 0.0f};
}

static tracesmokebox_Phase tracesmokebox_phase(float gIn, float droplet) {
    float g = num_clamp(gIn, -0.95f, 0.95f);
    if (!(droplet >= 2.0f)) {
        return tracesmokebox_Phase{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, g, false};
    }
    float d = num_clamp(droplet, 2.0f, 200.0f);
    float narrow = num_clamp(num_exp(-0.0990567f / (d - 1.67154f)), 0.05f, 0.992f);
    float wide = num_clamp(num_exp(-2.20679f / (d + 3.91029f) - 0.428934f), 0.05f, 0.95f);
    float alpha = num_clamp(num_exp(3.62489f - 8.29288f / (d + 5.52825f)), 0.05f, 42.0f);
    float share = num_clamp(num_exp(-0.599085f / (d - 0.641583f) - 0.665888f), 0.0f, 0.95f);
    float square = wide * wide;
    float norm = (1.0f - square) / (4.0f * (1.0f + alpha * (1.0f + 2.0f * square) / 3.0f) * num_pi());
    return tracesmokebox_Phase{narrow, wide, alpha, share, norm, g, true};
}

static tracesmokelobe_Lobes tracesmokelobe_of(float g, float droplet) {
    if (droplet >= 2.0f) {
        tracesmokebox_Phase h = tracesmokebox_phase(g, droplet);
        float d = h.wide;
        float a = h.alpha;
        return tracesmokelobe_Lobes{h.narrow, d * (1.0f + a * (3.0f + 2.0f * d * d) / 5.0f) / (1.0f + a * (1.0f + 2.0f * d * d) / 3.0f), h.share};
    }
    float delta = num_min(0.07f, num_min(num_abs(g) * 0.25f, 0.98f - num_abs(g)));
    if (g < 0.0f) {
        delta = 0.0f - delta;
    }
    return tracesmokelobe_Lobes{g + delta, g - 3.0f * delta, 0.25f};
}

template <typename W_>
static tracesmokelobe_Lobes tracesmokelobe_lobesOf(W_ w, uint s) {
    return tracesmokelobe_of(real_of(w[s + tracesmokebox_GEE]), real_of(w[s + tracesmokebox_DROPLET]));
}

template <typename W_>
static float tracesmokewet_real(W_ w, uint at) {
    return real_of(w[at]);
}

template <typename R_>
static float tracesmokebox_draw(R_ r) {
    uint s = r[tracesmokebox_SEED];
    s = (s ^ (s << 13u)) & tracesmokebox_LOW32;
    s = s ^ (s >> 17u);
    s = (s ^ (s << 5u)) & tracesmokebox_LOW32;
    r[tracesmokebox_SEED] = s;
    return float(s >> 8u) * 5.960464477539063e-08f;
}

template <typename R_>
static float tracesmokewet_draw(R_ r) {
    return 0.0f - num_log(tracesmokebox_draw(r) + 2.980232238769531e-08f);
}

static float tracesmokewet_onward(float t, float h) {
    return t + num_max(h, num_max(1e-07f, t * 2e-07f));
}

static float tracesmokewet_turnAt(float x, float rate) {
    if (num_abs(rate) <= 1e-20f) {
        return 3e+38f;
    }
    float a = x - 0.5f;
    if (rate < 0.0f) {
        a = 0.0f - a;
    }
    return (1.0f - (a - num_floor(a))) / num_abs(rate);
}

template <typename W_>
static float tracesmokewet_knot(W_ w, uint s, float3 p, float3 d) {
    float rx = real_of(w[s + tracesmokebox_RATE]);
    float ry = real_of(w[s + tracesmokebox_RATE + 1u]);
    float rz = real_of(w[s + tracesmokebox_RATE + 2u]);
    float x = tracesmokewet_turnAt((p.x - real_of(w[s + tracesmokebox_CORNER])) * rx, d.x * rx);
    float y = tracesmokewet_turnAt((p.y - real_of(w[s + tracesmokebox_CORNER + 1u])) * ry, d.y * ry);
    float z = tracesmokewet_turnAt((p.z - real_of(w[s + tracesmokebox_CORNER + 2u])) * rz, d.z * rz);
    return num_min(x, num_min(y, z));
}

template <typename W_>
far_call static tracesmokewet_Two tracesmokewet_both(W_ w, uint block, uint s, float3 p, float time) {
    float x = (p.x - real_of(w[s + tracesmokebox_CORNER])) * real_of(w[s + tracesmokebox_RATE]) - 0.5f;
    float y = (p.y - real_of(w[s + tracesmokebox_CORNER + 1u])) * real_of(w[s + tracesmokebox_RATE + 1u]) - 0.5f;
    float z = (p.z - real_of(w[s + tracesmokebox_CORNER + 2u])) * real_of(w[s + tracesmokebox_RATE + 2u]) - 0.5f;
    uint g = block + w[block + tracesmokebox_OPEN];
    float a = tracesmokebox_one(w, g, 0u, x, y, z);
    float b = tracesmokebox_one(w, g, 3u, x, y, z);
    if (w[s + tracesmokebox_STILL] != 0u) {
        return tracesmokewet_Two{a, b};
    }
    g = block + w[block + tracesmokebox_CLOSE];
    return tracesmokewet_Two{a + (tracesmokebox_one(w, g, 0u, x, y, z) - a) * time, b + (tracesmokebox_one(w, g, 3u, x, y, z) - b) * time};
}

template <typename W_>
static tracesmokewet_Two tracesmokewet_average(W_ w, uint block, uint s, float3 a, float3 b, float time) {
    tracesmokewet_Two p = tracesmokewet_both(w, block, s, vec_mix(a, b, 0.21132486540518713f), time);
    tracesmokewet_Two q = tracesmokewet_both(w, block, s, vec_mix(a, b, 0.7886751345948129f), time);
    return tracesmokewet_Two{0.5f * (p.wet + q.wet), 0.5f * (p.all + q.all)};
}

template <typename W_, typename R_>
far_call static float tracesmokewet_track(W_ w, uint block, uint s, float3 p, float3 d, float far, float time, bool whole, R_ r) {
    float gone = -1.0f;
    if (whole) {
        gone = 1.0f;
    }
    if (w[s + tracesmokebox_SOME] == 0u) {
        return gone;
    }
    tracesmokebox_Span c = tracesmokebox_chord(p, d, vec_load(w, s + tracesmokebox_LOW), vec_load(w, s + tracesmokebox_HIGH), far);
    if (c.end <= c.start) {
        return gone;
    }
    uint b = block + w[s + tracesmokebox_BRICKS];
    bool dense = (w[s + tracesmokebox_FLAGS] & tracesmokebox_impact) != 0u;
    float keeps = 1.0f;
    float t = c.start;
    while (t < c.end) {
        float stop = tracesmokewalk_brickEnd(w, b, p, d, t, c.end);
        float3 q = tracesmokebox_along(p, d, 0.5f * (t + stop));
        uint at = b + 16u + ((tracesmokewalk_index(w, b, 2u, q.z) * w[b + 1u] + tracesmokewalk_index(w, b, 1u, q.y)) * w[b] + tracesmokewalk_index(w, b, 0u, q.x)) * 2u;
        float most = real_of(w[at]);
        float least = 0.0f;
        if (whole) {
            least = real_of(w[at + 1u]);
        }
        float m = most - least;
        if (dense && m * (stop - t) > 12.0f) {
            float flight = 3e+38f;
            if (!whole) {
                flight = tracesmokewet_draw(r);
            }
            float a = t;
            while (a < stop) {
                q = tracesmokebox_along(p, d, a);
                float next = num_min(stop, tracesmokewet_onward(a, tracesmokewet_knot(w, s, q, d)));
                float h = next - a;
                tracesmokewet_Two rho = tracesmokewet_average(w, block, s, q, tracesmokebox_along(p, d, next), time);
                float depth = h * rho.all;
                if (flight < depth) {
                    float low = 0.0f;
                    float high = h;
                    for (uint j = 0u; j < 17u; j++) {
                        float mid = 0.5f * (low + high);
                        tracesmokewet_Two part = tracesmokewet_average(w, block, s, q, tracesmokebox_along(q, d, mid), time);
                        if (mid * part.all < flight) {
                            low = mid;
                        } else {
                            high = mid;
                        }
                    }
                    float at2 = a + 0.5f * (low + high);
                    r[tracesmokebox_HIT] = word_of(at2);
                    tracesmokewet_Two e = tracesmokewet_both(w, block, s, tracesmokebox_along(p, d, at2), time);
                    if (e.all > 0.0f) {
                        return e.wet / e.all;
                    }
                    return 1.0f;
                }
                if (whole) {
                    keeps = keeps * num_exp(0.0f - depth);
                } else {
                    flight = flight - depth;
                }
                a = next;
            }
            if (keeps == 0.0f) {
                return 0.0f;
            }
        } else if (stop > t && most > 0.0f) {
            if (least > 0.0f) {
                keeps = keeps * num_exp(0.0f - least * (stop - t));
            }
            float tau = 0.0f;
            bool inside = m > 0.0f;
            while (inside) {
                tau = tau + tracesmokewet_draw(r);
                if (tau >= (stop - t) * m) {
                    inside = false;
                } else {
                    float a = t + tau / m;
                    tracesmokewet_Two e = tracesmokewet_both(w, block, s, tracesmokebox_along(p, d, a), time);
                    if (whole) {
                        keeps = keeps * num_clamp(1.0f - (e.all - least) / m, 0.0f, 1.0f);
                        if (keeps == 0.0f) {
                            return 0.0f;
                        }
                    } else if (tracesmokebox_draw(r) * m < e.all) {
                        r[tracesmokebox_HIT] = word_of(a);
                        return e.wet / e.all;
                    }
                }
            }
        }
        t = stop;
    }
    if (whole) {
        return keeps;
    }
    return -1.0f;
}

static float tracesmokebox_peak(float3 c) {
    return num_max(c.x, num_max(c.y, c.z));
}

template <typename W_>
far_call static bool tracesmokewet_stopped(W_ w, uint block, uint s, uint f, float3 p, float3 d, float far) {
    if (w[f + tracesmokewet_BLOCKED_AT] == 0u) {
        return false;
    }
    uint g = block + w[block + tracesmokebox_LIGHT];
    tracesmokebox_Span c = tracesmokebox_chord(p, d, vec_load(w, s + tracesmokebox_CORNER), tracesmokebox_corner(w, g), far);
    if (c.end <= c.start) {
        return false;
    }
    float px = tracesmokebox_pitch(w, g, 0u);
    float py = tracesmokebox_pitch(w, g, 1u);
    float pz = tracesmokebox_pitch(w, g, 2u);
    float ds = 0.5f * num_min(px, num_min(py, pz));
    float t = c.start + 0.5f * ds;
    while (t < c.end) {
        float3 q = tracesmokebox_along(p, d, t);
        uint x = uint(num_clamp((q.x - real_of(w[g + 5u])) / px, 0.0f, float(w[g]) - 0.5f));
        uint y = uint(num_clamp((q.y - real_of(w[g + 6u])) / py, 0.0f, float(w[g + 1u]) - 0.5f));
        uint z = uint(num_clamp((q.z - real_of(w[g + 7u])) / pz, 0.0f, float(w[g + 2u]) - 0.5f));
        if (real_of(w[f + w[f + tracesmokewet_BLOCKED_AT] + (z * w[g + 1u] + y) * w[g] + x]) > 0.99f) {
            return true;
        }
        t = t + ds;
    }
    return false;
}

template <typename E_>
far_call static float tracesmokejet_depth(E_ e, uint count, float3 p, float3 d, float far) {
    float sum = 0.0f;
    for (uint k = 0u, k_end = count; k < k_end; k++) {
        if (e[k * tracesmokejet_POSE + tracesmokejet_P_ABSORBS] > 0.0f) {
            tracesmokejet_Span c = tracesmokejet_span(e, k * tracesmokejet_POSE, p, d, far);
            sum = sum + e[k * tracesmokejet_POSE + tracesmokejet_P_ABSORBS] * (c.end - c.start);
        }
    }
    return sum;
}

static tracesmokelamp_Beam tracesmokelamp_none() {
    return tracesmokelamp_Beam{0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
}

template <typename W_>
static float tracesmokelamp_real(W_ w, uint at) {
    return real_of(w[at]);
}

static float tracesmokelamp_door(float width, float x) {
    if (!(width > 0.0f)) {
        return 1.0f;
    }
    return 1.0f - tracesmokebox_smooth(width - num_min(0.012f, width * 0.1f), width, num_abs(x));
}

template <typename W_>
static float tracesmokelamp_projected(W_ w, uint table, float x, float y) {
    float u = num_clamp(x * float(tracesmokelamp_WIDE) - 0.5f, 0.0f, float(tracesmokelamp_WIDE) - 1.0f);
    float v = num_clamp(y * float(tracesmokelamp_HIGH) - 0.5f, 0.0f, float(tracesmokelamp_HIGH) - 1.0f);
    uint i = uint(u);
    uint j = uint(v);
    uint right = i;
    uint down = j;
    if (i + 1u < tracesmokelamp_WIDE) {
        right = i + 1u;
    }
    if (j + 1u < tracesmokelamp_HIGH) {
        down = j + 1u;
    }
    float a = num_mix(real_of(w[table + j * tracesmokelamp_WIDE + i]), real_of(w[table + j * tracesmokelamp_WIDE + right]), u - float(i));
    float b = num_mix(real_of(w[table + down * tracesmokelamp_WIDE + i]), real_of(w[table + down * tracesmokelamp_WIDE + right]), u - float(i));
    return num_max(0.0f, num_mix(a, b, v - float(j)));
}

template <typename W_>
static float tracesmokelamp_cell(W_ w, uint at, int x, int y) {
    int n = int(tracesmokelamp_WIDE);
    int i = x % n;
    if (i < int(0u)) {
        i = i + n;
    }
    int j = y;
    if (j < int(0u)) {
        j = int(0u);
    }
    if (j >= int(tracesmokelamp_HIGH)) {
        j = int(tracesmokelamp_HIGH) - int(1u);
    }
    return real_of(w[at + uint(j) * tracesmokelamp_WIDE + uint(i)]);
}

template <typename W_>
static float tracesmokelamp_gain(W_ w, uint at, uint table, float3 way) {
    float down = vec_dot(way, vec_load(w, at + tracesmokelamp_AXIS));
    float x = vec_dot(way, vec_load(w, at + tracesmokelamp_U));
    float y = vec_dot(way, vec_load(w, at + tracesmokelamp_V));
    float turn = 0.0f;
    if (x * x + y * y > 1e-12f) {
        turn = num_atan2(y, x) / num_tau();
    }
    if (turn < 0.0f) {
        turn = turn + 1.0f;
    }
    float u = turn * float(tracesmokelamp_WIDE) - 0.5f;
    float v = num_acos(num_clamp(down, -1.0f, 1.0f)) / num_pi() * float(tracesmokelamp_HIGH) - 0.5f;
    float fx = num_floor(u);
    float fy = num_floor(v);
    int i = int(fx);
    int j = int(fy);
    int one = int(1u);
    float a = num_mix(tracesmokelamp_cell(w, table, i, j), tracesmokelamp_cell(w, table, i + one, j), u - fx);
    float b = num_mix(tracesmokelamp_cell(w, table, i, j + one), tracesmokelamp_cell(w, table, i + one, j + one), u - fx);
    return num_max(0.0f, num_mix(a, b, v - fy));
}

template <typename W_>
far_call static float tracesmokelamp_shape(W_ w, uint at, uint tables, float3 way) {
    float mu = 0.0f - vec_dot(way, vec_load(w, at + tracesmokelamp_AXIS));
    float outer = real_of(w[at + tracesmokelamp_OUTER]);
    float k = 1.0f;
    if (outer >= 0.0f) {
        if (mu <= outer) {
            return 0.0f;
        }
        k = tracesmokebox_smooth(outer, real_of(w[at + tracesmokelamp_INNER]), mu);
    }
    uint profile = w[at + tracesmokelamp_PROFILE];
    if (w[at + tracesmokelamp_KIND] == 1u) {
        if ((w[at + tracesmokelamp_FRONT] != 0u) && mu <= 0.0f) {
            return 0.0f;
        }
        k = k * num_abs(mu);
        if (outer >= 0.0f) {
            float x = 0.0f - vec_dot(way, vec_unit(vec_load(w, at + tracesmokelamp_U))) / mu;
            float y = 0.0f - vec_dot(way, vec_unit(vec_load(w, at + tracesmokelamp_V))) / mu;
            k = k * tracesmokelamp_door(real_of(w[at + tracesmokelamp_DOOR_U]), x) * tracesmokelamp_door(real_of(w[at + tracesmokelamp_DOOR_V]), y);
            if ((profile != 0u) && k > 0.0f) {
                float half_ = 0.5f * outer / sqrt(num_max(1e-20f, 1.0f - outer * outer));
                k = k * tracesmokelamp_projected(w, tables + (profile - 1u) * tracesmokelamp_TABLE, 0.5f + half_ * x, 0.5f - half_ * y);
            }
        }
        if (w[at + tracesmokelamp_SOFT] != 0u) {
            k = k * 0.25f;
        }
    } else if (profile != 0u) {
        k = k * tracesmokelamp_gain(w, at, tables + (profile - 1u) * tracesmokelamp_TABLE, vec_mul(way, -1.0f));
    }
    return k;
}

template <typename W_>
static tracesmokelamp_Beam tracesmokelamp_beam(W_ w, uint at, uint tables, float3 p, float a, float b) {
    float3 flux = vec_load(w, at + tracesmokelamp_FLUX);
    float3 axis = vec_load(w, at + tracesmokelamp_AXIS);
    uint kind = w[at + tracesmokelamp_KIND];
    if (kind == 2u) {
        return tracesmokelamp_Beam{axis.x, axis.y, axis.z, 3e+38f, flux.x, flux.y, flux.z};
    }
    float3 from = vec_load(w, at + tracesmokelamp_PLACE);
    if (kind == 1u) {
        from = vec_add(from, vec_add(vec_mul(vec_load(w, at + tracesmokelamp_U), a), vec_mul(vec_load(w, at + tracesmokelamp_V), b)));
    }
    float3 way = vec_sub(from, p);
    float d2 = vec_dot(way, way);
    if (!(d2 > 0.0f)) {
        return tracesmokelamp_none();
    }
    float far = sqrt(d2);
    way = vec_mul(way, 1.0f / far);
    float k = tracesmokelamp_shape(w, at, tables, way);
    if (kind == 1u) {
        k = k * real_of(w[at + tracesmokelamp_AREA]) / d2;
    } else {
        k = k / (d2 - real_of(w[at + tracesmokelamp_AREA]));
    }
    return tracesmokelamp_Beam{way.x, way.y, way.z, far, flux.x * k, flux.y * k, flux.z * k};
}

static float tracesmokelobe_turned(tracesmokelobe_Lobes l, float mu) {
    float a = tracesmokebox_lobe(mu, l.narrow);
    return a + (tracesmokebox_lobe(mu, l.wide) - a) * l.share;
}

template <typename W_, typename E_, typename R_>
static float tracesmokewet_connected(W_ w, tracesmokewet_Ray y, E_ e, float3 p, float3 d, float far, R_ r) {
    float keeps = tracesmokewet_track(w, y.block, y.s, p, d, far, y.time, true, r);
    if (keeps == 0.0f) {
        return 0.0f;
    }
    if (tracesmokewet_stopped(w, y.block, y.s, y.f, p, d, far)) {
        return 0.0f;
    }
    return keeps * num_exp(0.0f - tracesmokejet_depth(e, w[y.f + tracesmokewet_JETS], p, d, far));
}

static float tracesmokebox_pickLobe(float u, float g) {
    if (num_abs(g) < 0.001f) {
        return 2.0f * u - 1.0f;
    }
    float s = (1.0f - g * g) / (1.0f - g + 2.0f * g * u);
    return num_clamp((1.0f + g * g - s * s) / (2.0f * g), -1.0f, 1.0f);
}

static float3 tracesmokebox_bend(float3 d, float mu, float phi) {
    float st = sqrt(num_max(0.0f, 1.0f - mu * mu));
    float3 ref = float3(0.0f, 1.0f, 0.0f);
    if (num_abs(d.y) >= 0.95f) {
        ref = float3(1.0f, 0.0f, 0.0f);
    }
    float3 t = vec_unit(vec_cross(ref, d));
    float3 b = vec_cross(d, t);
    float x = st * num_cos(phi);
    float y = st * num_sin(phi);
    return vec_unit(float3(t.x * x + b.x * y + d.x * mu, t.y * x + b.y * y + d.y * mu, t.z * x + b.z * y + d.z * mu));
}

template <typename R_>
static float3 tracesmokelobe_scatter(tracesmokelobe_Lobes l, float3 d, R_ r) {
    float g = l.narrow;
    if (tracesmokebox_draw(r) < l.share) {
        g = l.wide;
    }
    float mu = tracesmokebox_pickLobe(tracesmokebox_draw(r), g);
    return tracesmokebox_bend(d, mu, num_tau() * tracesmokebox_draw(r));
}

static float tracesmokewet_rise(float y, float power) {
    if (power == 0.0f) {
        return 1.0f;
    }
    if (y <= 0.0f) {
        return 0.0f;
    }
    return num_pow(y, power);
}

template <typename E_>
static float tracesmokejet_radius(E_ e, uint a, float z) {
    return e[a + tracesmokejet_P_NEAR] + (e[a + tracesmokejet_P_FAR] - e[a + tracesmokejet_P_NEAR]) * z;
}

static float tracesmokejet_smooth(float a, float b, float x) {
    float t = num_clamp01((x - a) / (b - a));
    return t * t * (3.0f - 2.0f * t);
}

static float tracesmokejet_flute(float radius, float angle, float ring, float count, float spread) {
    float offset = (tracesmokejet_fraction(angle * (count / num_tau()) + 0.5f) - 0.5f) * (num_tau() / count);
    float d2 = (radius - ring) * (radius - ring) + 2.0f * radius * ring * (1.0f - num_cos(offset));
    return num_exp(0.0f - d2 / (spread * spread));
}

template <typename E_>
static float3 tracesmokejet_cluster(E_ e, uint a, float z, float px, float py) {
    float pi = num_pi();
    float cells = e[a + tracesmokejet_P_CELLS];
    float core = e[a + tracesmokejet_P_CORE];
    float clock = e[a + tracesmokejet_P_CLOCK];
    float h = z * e[a + tracesmokejet_P_LENGTH] / e[a + tracesmokejet_P_NEAR];
    float run = h + clock * e[a + tracesmokejet_P_SPEED] / e[a + tracesmokejet_P_NEAR];
    float w = run + 0.22f * num_sin(0.91f * run + 1.2f * py);
    float rx = num_sin(2.2f * w) + 0.53f * num_cos(5.41f * run + 1.7f * py);
    float ry = num_cos(2.57f * w) + 0.57f * num_sin(6.19f * run - 1.8f * px);
    float mixed = tracesmokejet_smooth(0.0f, 1.4f, h);
    float vx = px - 0.076f * mixed * rx;
    float vy = py - 0.076f * mixed * ry;
    float r = sqrt(vx * vx + vy * vy);
    float t = num_atan2(vy, vx + 1e-07f);
    float twist = 0.09f * num_sin(2.32f * w) + 0.035f * num_sin(5.3f * t - 3.7f * w);
    float wide = 0.104f + 0.018f * num_min(4.0f, h);
    float jets = tracesmokejet_flute(r, t + twist - pi / 20.0f, 0.75f, 20.0f, wide) + tracesmokejet_flute(r, t - 0.84f * twist, 0.414f, 10.0f, wide) + tracesmokejet_flute(r, t + twist, 0.16f, 3.0f, wide);
    float b = num_tau() * z * cells + 0.22f * num_sin(num_tau() * clock);
    float shock = 1.0f;
    if (cells > 0.0f) {
        shock = 0.5f + 0.5f * num_cos(b) * num_cos(8.0f * r + 0.7f * num_sin(b));
    }
    float torn = num_sin(5.0f * t + 3.2f * w) + 0.66f * num_cos(9.0f * t - 7.3f * run + 4.0f * r) + 0.42f * num_sin(17.0f * t + 12.1f * w + 5.0f * r);
    float shear = mixed * tracesmokejet_smooth(0.46f, 0.76f, r) * torn;
    float edge = r - 0.07f * shear;
    float keeps = 1.0f - tracesmokejet_smooth(core, num_max(core + 0.0001f, 1.0f), z);
    float sharp = num_exp(-0.27f * h);
    float hot = num_exp(-1.85f * h) * num_clamp01(0.2f + 0.55f * jets + 0.25f * shock) * (1.0f - tracesmokejet_smooth(0.24f, 0.78f, r));
    float shape = 1.0f - tracesmokejet_smooth(0.39f, 1.0f, edge);
    float light = shape * shape * (1.0f + sharp * (1.23f * jets + 0.34f * shock - 0.55f));
    light = light + 0.07f * (1.0f - tracesmokejet_smooth(0.68f, 1.0f, edge)) * num_max(0.0f, 0.7f + shear) + 0.32f * sharp * jets * num_exp(-1.8f * h);
    return vec_mul(vec_mix(tracesmokejet_get(e, a + tracesmokejet_P_SHEATH), tracesmokejet_get(e, a + tracesmokejet_P_LIGHT), hot), keeps * light * (1.0f - tracesmokejet_smooth(0.925f, 1.0f, sqrt(px * px + py * py))));
}

template <typename E_>
far_call static float3 tracesmokejet_shine(E_ e, uint a, float z, float x, float y) {
    if (e[a + tracesmokejet_P_SPEED] > 0.0f) {
        return tracesmokejet_cluster(e, a, z, x, y);
    }
    float rr = x * x + y * y;
    float core = 1.0f - tracesmokejet_smooth(e[a + tracesmokejet_P_CORE], num_max(e[a + tracesmokejet_P_CORE] + 0.0001f, 1.0f), z);
    float rim = num_clamp01(1.0f - rr);
    float shock = 1.0f;
    if (e[a + tracesmokejet_P_CELLS] > 0.0f) {
        shock = 0.5f + 0.5f * num_cos(num_tau() * (z * e[a + tracesmokejet_P_CELLS] + e[a + tracesmokejet_P_CLOCK]));
    }
    return vec_mul(tracesmokejet_get(e, a + tracesmokejet_P_LIGHT), rim * rim * core * (shock + (1.0f - shock) * rr));
}

template <typename E_>
static tracesmokejet_Spot tracesmokejet_pickEven(E_ e, uint a, float u, float v, float t, float odds) {
    float r = tracesmokejet_radius(e, a, u);
    float phi = num_tau() * t;
    float far = sqrt(v);
    float x = far * num_cos(phi);
    float y = far * num_sin(phi);
    float3 p = vec_add(vec_add(tracesmokejet_get(e, a), vec_mul(tracesmokejet_get(e, a + tracesmokejet_P_AXIS), u * e[a + tracesmokejet_P_LENGTH])), vec_add(vec_mul(tracesmokejet_get(e, a + tracesmokejet_P_X), r * x), vec_mul(tracesmokejet_get(e, a + tracesmokejet_P_Y), r * y)));
    float3 j = vec_mul(tracesmokejet_shine(e, a, u, x, y), num_pi() * r * r * e[a + tracesmokejet_P_LENGTH] * odds);
    return tracesmokejet_Spot{p.x, p.y, p.z, j.x, j.y, j.z, odds};
}

template <typename E_>
static tracesmokejet_Spot tracesmokejet_pick(E_ e, uint a, float u, float v, float t) {
    if (e[a + tracesmokejet_P_SPEED] > 0.0f) {
        return tracesmokejet_pickEven(e, a, u, v, t, 1.0f);
    }
    float edge = num_pow(1.0f - v, 1.0f / 3.0f);
    return tracesmokejet_pickEven(e, a, u, 1.0f - edge, t, 1.0f / (3.0f * edge * edge));
}

template <typename E_>
static float tracesmokejet_rim(E_ e, uint a, float3 p) {
    float3 v = vec_sub(p, tracesmokejet_get(e, a));
    float h = vec_dot(v, tracesmokejet_get(e, a + tracesmokejet_P_AXIS));
    float r = tracesmokejet_radius(e, a, h / e[a + tracesmokejet_P_LENGTH]);
    return (vec_dot(v, v) - h * h) / (r * r);
}

template <typename E_>
static bool tracesmokejet_inside(E_ e, uint a, float3 p) {
    float3 v = vec_sub(p, tracesmokejet_get(e, a));
    float h = vec_dot(v, tracesmokejet_get(e, a + tracesmokejet_P_AXIS));
    if (h < 0.0f || h > e[a + tracesmokejet_P_LENGTH]) {
        return false;
    }
    float r = e[a + tracesmokejet_P_NEAR] + (e[a + tracesmokejet_P_FAR] - e[a + tracesmokejet_P_NEAR]) * h / e[a + tracesmokejet_P_LENGTH];
    return vec_dot(v, v) - h * h <= r * r;
}

template <typename E_>
static float3 tracesmokejet_glow(E_ e, uint a, float3 p) {
    if (!tracesmokejet_inside(e, a, p)) {
        return float3(0.0f, 0.0f, 0.0f);
    }
    float3 v = vec_sub(p, tracesmokejet_get(e, a));
    float z = vec_dot(v, tracesmokejet_get(e, a + tracesmokejet_P_AXIS)) / e[a + tracesmokejet_P_LENGTH];
    float r = tracesmokejet_radius(e, a, z);
    return tracesmokejet_shine(e, a, z, vec_dot(v, tracesmokejet_get(e, a + tracesmokejet_P_X)) / r, vec_dot(v, tracesmokejet_get(e, a + tracesmokejet_P_Y)) / r);
}

template <typename W_, typename E_, typename R_>
static float3 tracesmokewet_gather(W_ w, tracesmokewet_Ray y, E_ e, tracesmokelobe_Lobes l, float3 p, float3 d, bool even, R_ r) {
    uint f = y.f;
    float3 sum = tracesmokebox_gray(0.0f);
    for (uint j = 0u, j_end = w[f + tracesmokewet_LAMPS]; j < j_end; j++) {
        float a = tracesmokebox_draw(r) - 0.5f;
        float b = tracesmokebox_draw(r) - 0.5f;
        tracesmokelamp_Beam c = tracesmokelamp_beam(w, f + w[f + tracesmokewet_LAMPS_AT] + j * tracesmokelamp_ROW, f + w[f + tracesmokewet_TABLES_AT], p, a, b);
        if (c.r + c.g + c.b > 0.0f) {
            float3 way = float3(c.x, c.y, c.z);
            float k = tracesmokelobe_turned(l, vec_dot(d, way));
            if (k > 0.0f) {
                sum = vec_add(sum, vec_mul(float3(c.r, c.g, c.b), k * tracesmokewet_connected(w, y, e, p, way, c.far, r)));
            }
        }
    }
    float3 zenith = vec_load(w, f + tracesmokewet_ZENITH);
    float3 around = tracesmokebox_gray(0.0f);
    if (even) {
        around = vec_load(w, f + tracesmokewet_AROUND);
    }
    if (tracesmokebox_peak(zenith) + tracesmokebox_peak(around) > 0.0f) {
        float3 way = tracesmokelobe_scatter(l, d, r);
        float3 c = vec_add(around, vec_mul(zenith, tracesmokewet_rise(way.y, real_of(w[f + tracesmokewet_POWER]))));
        if (tracesmokebox_peak(c) > 0.0f) {
            sum = vec_add(sum, vec_mul(c, tracesmokewet_connected(w, y, e, p, way, 3e+38f, r)));
        }
    }
    for (uint i = 0u, i_end = w[f + tracesmokewet_JETS]; i < i_end; i++) {
        uint a = i * tracesmokejet_POSE;
        for (uint j = 0u; j < 4u; j++) {
            float3 way = tracesmokebox_gray(0.0f);
            float dist = 0.0f;
            float chord = 0.0f;
            if (j < 3u) {
                float u = (float(j) + tracesmokebox_draw(r)) / 3.0f;
                float v = tracesmokebox_draw(r);
                tracesmokejet_Spot x = tracesmokejet_pick(e, a, u, v, tracesmokebox_draw(r));
                way = vec_sub(float3(x.x, x.y, x.z), p);
                dist = vec_length(way);
                if (dist > 0.0f) {
                    way = vec_mul(way, 1.0f / dist);
                    tracesmokejet_Span c = tracesmokejet_span(e, a, p, way, 3e+38f);
                    chord = c.end - c.start;
                }
            } else {
                way = tracesmokelobe_scatter(l, d, r);
                tracesmokejet_Span c = tracesmokejet_span(e, a, p, way, 3e+38f);
                chord = c.end - c.start;
                dist = c.start + chord * tracesmokebox_draw(r);
            }
            if (chord > 0.0f && dist > 0.0f) {
                float3 x = tracesmokebox_along(p, way, dist);
                float at = vec_dot(vec_sub(x, tracesmokejet_get(e, a)), tracesmokejet_get(e, a + tracesmokejet_P_AXIS)) / e[a + tracesmokejet_P_LENGTH];
                float big = tracesmokejet_radius(e, a, at);
                float rim = num_clamp01(1.0f - tracesmokejet_rim(e, a, x));
                float shape = 1.0f;
                if (e[a + tracesmokejet_P_SPEED] <= 0.0f) {
                    shape = 3.0f * rim * rim;
                }
                float k = tracesmokelobe_turned(l, vec_dot(d, way));
                float odds = 3.0f * shape * dist * dist / (num_pi() * big * big * e[a + tracesmokejet_P_LENGTH]) + k / chord;
                float3 c = vec_mul(tracesmokejet_glow(e, a, x), k / odds);
                if (tracesmokebox_peak(c) > 0.0f) {
                    sum = vec_add(sum, vec_mul(c, tracesmokewet_connected(w, y, e, p, way, dist, r)));
                }
            }
        }
    }
    return sum;
}

template <typename W_, typename E_, typename R_>
static bool tracesmokewet_path(W_ w, tracesmokewet_Ray y, E_ e, tracesmokelobe_Lobes l, float3 from, float3 dIn, float far, bool once, R_ r) {
    float3 white = vec_load(w, y.s + tracesmokebox_ALBEDO);
    float3 sum = tracesmokebox_gray(0.0f);
    float3 share = tracesmokebox_gray(1.0f);
    float3 p = from;
    float3 d = dIn;
    float end = far;
    bool free = true;
    for (uint b = 0u, b_end = w[y.s + tracesmokebox_BOUNCES]; b < b_end; b++) {
        float wet = tracesmokewet_track(w, y.block, y.s, p, d, end, y.time, false, r);
        if (wet < 0.0f) {
            break;
        }
        free = false;
        if ((wet == 0.0f) || (tracesmokebox_peak(white) == 0.0f)) {
            break;
        }
        float t = real_of(r[tracesmokebox_HIT]);
        if (b > 0u) {
            if (tracesmokewet_stopped(w, y.block, y.s, y.f, p, d, t)) {
                break;
            }
        }
        share = vec_mul(share, wet * num_exp(0.0f - tracesmokejet_depth(e, w[y.f + tracesmokewet_JETS], p, d, t)));
        if (tracesmokebox_peak(share) <= 0.0f) {
            break;
        }
        p = tracesmokebox_along(p, d, t);
        sum = vec_add(sum, vec_scale(vec_scale(share, white), tracesmokewet_gather(w, y, e, l, p, d, !once, r)));
        if (once) {
            break;
        }
        share = vec_scale(share, white);
        if (b >= 4u) {
            float odds = num_clamp(tracesmokebox_peak(share), 0.05f, 1.0f);
            if (tracesmokebox_draw(r) >= odds) {
                break;
            }
            share = vec_mul(share, 1.0f / odds);
        }
        d = tracesmokelobe_scatter(l, d, r);
        end = 3e+38f;
    }
    vec_store(r, tracesmokebox_SUM, sum);
    return free;
}

static float tracesmokelobe_mean(tracesmokelobe_Lobes l) {
    return l.narrow + (l.wide - l.narrow) * l.share;
}

static float tracesmokelobe_forward(tracesmokelobe_Lobes l, float3 white) {
    if (!(tracesmokelobe_mean(l) > 0.0f)) {
        return 0.0f;
    }
    float a = l.narrow * l.narrow;
    return (a + (l.wide * l.wide - a) * l.share) * num_min(white.x, num_min(white.y, white.z));
}

static float tracesmokelobe_spike(tracesmokelobe_Lobes l) {
    if (l.narrow > 0.9f) {
        return l.narrow * l.narrow;
    }
    return 0.0f;
}

template <typename O_>
static void tracesmokewet_put(O_ o, uint at, float3 v) {
    o[at] = v.x;
    o[at + 1u] = v.y;
    o[at + 2u] = v.z;
}

template <typename W_, typename O_>
static void tracesmokewet_flat(W_ w, uint block, uint s, float3 p, float wet, O_ o) {
    uint g = block + w[block + tracesmokebox_LIGHT];
    uint t = block + w[s + tracesmokebox_TURN];
    float x = (p.x - real_of(w[g + 5u])) / tracesmokebox_pitch(w, g, 0u) - 0.5f;
    float y = (p.y - real_of(w[g + 6u])) / tracesmokebox_pitch(w, g, 1u) - 0.5f;
    float z = (p.z - real_of(w[g + 7u])) / tracesmokebox_pitch(w, g, 2u) - 0.5f;
    tracesmokebox_Four a = tracesmokebox_four(w, g, x, y, z);
    tracesmokebox_Four b = tracesmokebox_four(w, t, x, y, z);
    if (b.a > 0.0f) {
        tracesmokewet_put(o, tracesmokewet_EARLY, vec_mul(float3(a.r + b.r, a.g + b.g, a.b + b.b), wet / b.a));
    }
}

static float tracesmokelobe_blurred(tracesmokelobe_Lobes l, float3 d, float3 m) {
    float c = vec_length(m);
    if (c <= 1e-06f) {
        return tracesmokebox_FLAT;
    }
    float k = num_min(c, 1.0f);
    return tracesmokelobe_turned(tracesmokelobe_Lobes{l.narrow * k, l.wide * k, l.share}, vec_dot(d, m) / c);
}

template <typename W_>
static float3 tracesmokewet_order(W_ w, uint f, uint flight, float x, float y, float z, float3 d, float time, tracesmokelobe_Lobes l, uint start, uint end) {
    uint layers = w[f + tracesmokewet_LAYERS];
    uint size = w[f + tracesmokewet_WORDS];
    uint base = f + w[f + tracesmokewet_ORDERS_AT] + flight * 2u * w[f + tracesmokewet_GROUPS] * layers * size;
    float3 sum = tracesmokebox_gray(0.0f);
    for (uint j = start, j_end = end; j < j_end; j++) {
        float3 c = tracesmokebox_gray(0.0f);
        float full = 0.0f;
        for (uint t = 0u, t_end = layers; t < t_end; t++) {
            tracesmokebox_Four a = tracesmokebox_four(w, base + (2u * j * layers + t) * size, x, y, z);
            if (a.a > 0.0f) {
                tracesmokebox_Four m = tracesmokebox_four(w, base + (2u * j * layers + layers + t) * size, x, y, z);
                float k = 1.0f;
                if (layers > 1u) {
                    if (t == 0u) {
                        k = 1.0f - time;
                    } else {
                        k = time;
                    }
                }
                float turned = tracesmokelobe_blurred(l, d, float3(m.r / a.a, m.g / a.a, m.b / a.a));
                c = vec_add(c, vec_mul(float3(a.r, a.g, a.b), k * turned));
                full = full + k * a.a;
            }
        }
        if (full > 0.0f) {
            sum = vec_add(sum, vec_mul(c, 1.0f / full));
        }
    }
    return sum;
}

template <typename W_, typename O_>
static void tracesmokewet_sources(W_ w, uint f, tracesmokelobe_Lobes l, float3 white, tracesmokewet_Look k, float3 p, float3 d, float timeIn, float wet, O_ o) {
    for (uint i = 0u; i < 12u; i++) {
        o[i] = 0.0f;
    }
    uint layers = w[f + tracesmokewet_LAYERS];
    uint groups = w[f + tracesmokewet_GROUPS];
    uint size = w[f + tracesmokewet_WORDS];
    uint g = f + w[f + tracesmokewet_FLOW_AT];
    float x = (p.x - real_of(w[g + 5u])) / real_of(w[g + 8u]);
    float y = (p.y - real_of(w[g + 6u])) / real_of(w[g + 9u]);
    float z = (p.z - real_of(w[g + 7u])) / real_of(w[g + 10u]);
    uint c = 16u + ((uint(num_clamp(z, 0.0f, float(w[g + 2u]) - 0.5f)) * w[g + 1u] + uint(num_clamp(y, 0.0f, float(w[g + 1u]) - 0.5f))) * w[g] + uint(num_clamp(x, 0.0f, float(w[g]) - 0.5f))) * 4u + 3u;
    bool open = real_of(w[g + c]) > 0.0f;
    bool close = false;
    if (layers > 1u) {
        close = real_of(w[g + size + c]) > 0.0f;
    }
    if (!open && !close) {
        return;
    }
    float time = timeIn;
    if ((layers == 1u) || !close) {
        time = 0.0f;
    } else if (!open) {
        time = 1.0f;
    }
    x = x - 0.5f;
    y = y - 0.5f;
    z = z - 0.5f;
    uint packets = 0u;
    if (w[f + tracesmokewet_PACKETS] != 0u) {
        packets = 1u;
    }
    uint seen = 0u;
    if (k.project) {
        seen = 1u;
    }
    float3 low = tracesmokebox_gray(0.0f);
    if (k.kind != 4u) {
        low = tracesmokewet_order(w, f, 0u, x, y, z, d, time, l, seen, groups);
    }
    if (k.project) {
        uint at = f + w[f + tracesmokewet_ORDERS_AT] + 4u * groups * layers * size;
        tracesmokebox_Four v = tracesmokebox_four(w, at, x, y, z);
        if (layers > 1u) {
            tracesmokebox_Four u = tracesmokebox_four(w, at + size, x, y, z);
            v = tracesmokebox_Four{num_mix(v.r, u.r, time), num_mix(v.g, u.g, time), num_mix(v.b, u.b, time), num_mix(v.a, u.a, time)};
        }
        if (v.a > 0.0f) {
            tracesmokewet_put(o, tracesmokewet_BEAM, vec_mul(float3(v.r, v.g, v.b), wet / v.a));
        }
        tracesmokewet_put(o, tracesmokewet_FIRST, vec_mul(tracesmokewet_order(w, f, 0u, x, y, z, d, time, l, 0u, 1u), wet));
    }
    low = vec_add(low, tracesmokewet_order(w, f, 1u, x, y, z, d, time, l, seen, groups));
    low = vec_add(low, tracesmokewet_order(w, f, 2u, x, y, z, d, time, l, packets, groups));
    float3 high = tracesmokewet_order(w, f, 3u, x, y, z, d, time, l, packets, groups);
    tracesmokebox_Four v = tracesmokebox_four(w, g, x, y, z);
    if (layers > 1u) {
        tracesmokebox_Four u = tracesmokebox_four(w, g + size, x, y, z);
        v = tracesmokebox_Four{num_mix(v.r, u.r, time), num_mix(v.g, u.g, time), num_mix(v.b, u.b, time), num_mix(v.a, u.a, time)};
    }
    if (v.a > 0.0f) {
        float n = tracesmokebox_FLAT / v.a;
        high = vec_add(high, float3((white.x - k.ahead) * v.r * n, (white.y - k.ahead) * v.g * n, (white.z - k.ahead) * v.b * n));
    }
    tracesmokewet_put(o, tracesmokewet_EARLY, vec_mul(low, wet));
    tracesmokewet_put(o, tracesmokewet_TAIL, vec_mul(high, wet));
}

static float tracesmokewet_over(float h, float sigma) {
    float tau = h * sigma;
    if (num_abs(tau) < 0.001f) {
        return h * (1.0f - 0.5f * tau + tau * tau / 6.0f);
    }
    return (1.0f - num_exp(0.0f - tau)) / sigma;
}

template <typename O_>
static float3 tracesmokewet_take(O_ o, uint at, float k) {
    return float3(o[at] * k, o[at + 1u] * k, o[at + 2u] * k);
}

template <typename W_, typename R_>
far_call static float tracesmokewet_cross(W_ w, uint block, float3 p, float3 d, float far, float time, bool eye, R_ r) {
    vec_store(r, tracesmokebox_SUM, tracesmokebox_gray(0.0f));
    uint s = block + w[block + tracesmokebox_SETTINGS];
    uint f = block + w[block + tracesmokebox_WET];
    uint kind = w[block + tracesmokebox_KIND];
    uint jets = w[f + tracesmokewet_JETS];
    float e[tracesmokejet_MOST * tracesmokejet_POSE + 1];
    tracesmokejet_poses(w, f + w[f + tracesmokewet_JETS_AT], jets, time, (thread float *)(e));
    tracesmokebox_Span gas = tracesmokebox_Span{0.0f, 0.0f};
    if (w[s + tracesmokebox_SOME] != 0u) {
        gas = tracesmokebox_chord(p, d, vec_load(w, s + tracesmokebox_LOW), vec_load(w, s + tracesmokebox_HIGH), far);
    }
    bool steam = gas.end > gas.start;
    float t = far;
    float finish = 0.0f;
    if (steam) {
        t = gas.start;
        finish = gas.end;
    }
    float inner[tracesmokejet_MOST * 2u] = {};
    bool lit = false;
    for (uint k = 0u, k_end = jets; k < k_end; k++) {
        tracesmokejet_Span c = tracesmokejet_span(e, k * tracesmokejet_POSE, p, d, far);
        inner[k * 2u] = c.start;
        inner[k * 2u + 1u] = c.end;
        if (c.end > c.start) {
            t = num_min(t, c.start);
            finish = num_max(finish, c.end);
            lit = true;
        }
    }
    if (t >= finish) {
        return 1.0f;
    }
    tracesmokelobe_Lobes l = tracesmokelobe_lobesOf(w, s);
    float3 white = vec_load(w, s + tracesmokebox_ALBEDO);
    bool exact = kind == 3u;
    bool hybrid = kind == 4u;
    float3 sum = tracesmokebox_gray(0.0f);
    if (steam && (exact || hybrid)) {
        bool free = tracesmokewet_path(w, tracesmokewet_Ray{block, s, f, time}, e, l, p, d, far, hybrid, r);
        sum = vec_load(r, tracesmokebox_SUM);
        if (exact && !lit) {
            if (free) {
                return 1.0f;
            }
            return 0.0f;
        }
    }
    float ahead = tracesmokelobe_forward(l, white);
    bool project = (eye && (w[f + tracesmokewet_PACKETS] != 0u)) && (hybrid || (kind == 5u));
    tracesmokewet_Look look = tracesmokewet_Look{kind, ahead, project};
    float straight = tracesmokelobe_spike(l) * (1.0f - l.share) * white.x;
    uint b = block + w[s + tracesmokebox_BRICKS];
    float o[12u] = {};
    float keeps = 1.0f;
    float tail = 1.0f;
    float beam = 1.0f;
    while (t < finish && tail > 0.0f) {
        bool inGas = (steam && t >= gas.start) && t < gas.end;
        float stop = finish;
        bool occupied = false;
        if (inGas) {
            stop = tracesmokewalk_brickEnd(w, b, p, d, t, gas.end);
            occupied = tracesmokewalk_brick(w, b, tracesmokebox_along(p, d, 0.5f * (t + stop))) > 0.0f;
        } else if (steam && t < gas.start) {
            stop = gas.start;
        }
        float ds = 3e+38f;
        bool shining = false;
        for (uint k = 0u, k_end = jets; k < k_end; k++) {
            if (inner[k * 2u + 1u] > inner[k * 2u]) {
                if (t < inner[k * 2u]) {
                    stop = num_min(stop, inner[k * 2u]);
                } else if (t < inner[k * 2u + 1u]) {
                    shining = true;
                    stop = num_min(stop, inner[k * 2u + 1u]);
                    uint a = k * tracesmokejet_POSE;
                    float long_ = inner[k * 2u + 1u] - inner[k * 2u];
                    float cells = e[a + tracesmokejet_P_CELLS] * long_ * num_abs(vec_dot(tracesmokejet_get(e, a + tracesmokejet_P_AXIS), d)) / e[a + tracesmokejet_P_LENGTH];
                    float many = 16.0f;
                    if (e[a + tracesmokejet_P_SPEED] > 0.0f) {
                        many = 28.0f;
                    }
                    ds = num_min(ds, long_ / (many + 6.0f * cells));
                }
            }
        }
        while (((occupied || shining) && t < stop) && tail > 0.0f) {
            float3 q = tracesmokebox_along(p, d, t);
            float h = ds;
            if (occupied) {
                h = num_min(h, tracesmokewet_knot(w, s, q, d));
            }
            float next = num_min(stop, tracesmokewet_onward(t, h));
            h = next - t;
            for (uint k = 0u; k < 12u; k++) {
                o[k] = 0.0f;
            }
            float sigma = 0.0f;
            float smoke = 0.0f;
            float less = 0.0f;
            if (occupied) {
                tracesmokewet_Two rho = tracesmokewet_average(w, block, s, q, tracesmokebox_along(p, d, next), time);
                smoke = rho.all;
                sigma = smoke;
                if (rho.wet > 0.0f && tracesmokebox_peak(white) > 0.0f) {
                    float3 mid = tracesmokebox_along(p, d, t + 0.5f * h);
                    if (kind == 2u) {
                        tracesmokewet_flat(w, block, s, mid, rho.wet, o);
                    } else if (!exact) {
                        tracesmokewet_sources(w, f, l, white, look, mid, d, time, rho.wet, o);
                        less = rho.wet * ahead;
                    }
                }
            }
            float part = 0.5f * h;
            if (exact && shining) {
                part = h * tracesmokebox_draw(r);
            }
            float3 glow = tracesmokebox_gray(0.0f);
            if (shining) {
                float3 at = tracesmokebox_along(p, d, t + part);
                for (uint k = 0u, k_end = jets; k < k_end; k++) {
                    if (t >= inner[k * 2u] && t < inner[k * 2u + 1u]) {
                        glow = vec_add(glow, tracesmokejet_glow(e, k * tracesmokejet_POSE, at));
                        sigma = sigma + e[k * tracesmokejet_POSE + tracesmokejet_P_ABSORBS];
                    }
                }
            }
            float k = keeps * tracesmokewet_over(h, sigma);
            sum = vec_add(sum, tracesmokewet_take(o, tracesmokewet_EARLY, k));
            if (project) {
                float n = beam * tracesmokewet_over(h, sigma - straight * smoke);
                beam = beam * num_exp(0.0f - h * (sigma - straight * smoke));
                sum = vec_add(sum, tracesmokewet_take(o, tracesmokewet_BEAM, n));
                if (hybrid) {
                    sum = vec_add(sum, tracesmokewet_take(o, tracesmokewet_FIRST, n - k));
                } else {
                    sum = vec_add(sum, tracesmokewet_take(o, tracesmokewet_FIRST, n));
                }
            }
            float n = k;
            if (exact && shining) {
                float thick = sigma - smoke;
                if (occupied) {
                    tracesmokewet_Two before = tracesmokewet_average(w, block, s, q, tracesmokebox_along(p, d, t + part), time);
                    thick = thick + before.all;
                }
                n = keeps * h * num_exp(0.0f - part * thick);
            }
            sum = vec_add(sum, vec_mul(glow, n));
            keeps = keeps * num_exp(0.0f - h * sigma);
            sum = vec_add(sum, tracesmokewet_take(o, tracesmokewet_TAIL, tail * tracesmokewet_over(h, sigma - less)));
            tail = tail * num_exp(0.0f - h * (sigma - less));
            t = next;
        }
        t = num_max(t, stop);
    }
    if (!exact && far >= 3e+38f) {
        sum = vec_add(sum, vec_mul(vec_load(w, s + tracesmokebox_SKY), tail - keeps));
    }
    vec_store(r, tracesmokebox_SUM, sum);
    return keeps;
}

template <typename W_>
static float3 tracesmokebox_whiteness(W_ w, uint s) {
    float3 a = vec_load(w, s + tracesmokebox_ALBEDO);
    a = float3(num_clamp(a.x, 0.0f, 0.999f), num_clamp(a.y, 0.0f, 0.999f), num_clamp(a.z, 0.0f, 0.999f));
    if (a.x + a.y + a.z < 0.0001f) {
        return float3(0.92f, 0.93f, 0.95f);
    }
    return a;
}

template <typename W_, typename R_>
far_call static float tracesmokewalk_track(W_ w, uint block, uint s, float3 p, float3 d, float far, float time, bool whole, R_ r) {
    if (w[s + tracesmokebox_SOME] == 0u) {
        return 1.0f;
    }
    uint b = block + w[s + tracesmokebox_BRICKS];
    tracesmokebox_Span c = tracesmokebox_chord(p, d, vec_load(w, s + tracesmokebox_LOW), vec_load(w, s + tracesmokebox_HIGH), far);
    if (c.end <= c.start) {
        return 1.0f;
    }
    int nx = int(w[b]);
    int ny = int(w[b + 1u]);
    int nz = int(w[b + 2u]);
    float px = real_of(w[b + 8u]);
    float py = real_of(w[b + 9u]);
    float pz = real_of(w[b + 10u]);
    float ox = real_of(w[b + 5u]);
    float oy = real_of(w[b + 6u]);
    float oz = real_of(w[b + 7u]);
    int ix = int(num_clamp((p.x + d.x * c.start - ox) / px, 0.0f, float(nx) - 0.5f));
    int iy = int(num_clamp((p.y + d.y * c.start - oy) / py, 0.0f, float(ny) - 0.5f));
    int iz = int(num_clamp((p.z + d.z * c.start - oz) / pz, 0.0f, float(nz) - 0.5f));
    float far3 = 3e+38f;
    float tx = far3;
    float ty = far3;
    float tz = far3;
    float dx = far3;
    float dy = far3;
    float dz = far3;
    int sx = int(1u);
    int sy = int(1u);
    int sz = int(1u);
    if (d.x > 1e-08f) {
        tx = (ox + float(ix + 1) * px - p.x) / d.x;
    } else if (d.x < -1e-08f) {
        tx = (ox + float(ix) * px - p.x) / d.x;
    }
    if (d.y > 1e-08f) {
        ty = (oy + float(iy + 1) * py - p.y) / d.y;
    } else if (d.y < -1e-08f) {
        ty = (oy + float(iy) * py - p.y) / d.y;
    }
    if (d.z > 1e-08f) {
        tz = (oz + float(iz + 1) * pz - p.z) / d.z;
    } else if (d.z < -1e-08f) {
        tz = (oz + float(iz) * pz - p.z) / d.z;
    }
    if (num_abs(d.x) > 1e-08f) {
        dx = num_abs(px / d.x);
    }
    if (num_abs(d.y) > 1e-08f) {
        dy = num_abs(py / d.y);
    }
    if (num_abs(d.z) > 1e-08f) {
        dz = num_abs(pz / d.z);
    }
    if (d.x < 0.0f) {
        sx = int(0u) - 1;
    }
    if (d.y < 0.0f) {
        sy = int(0u) - 1;
    }
    if (d.z < 0.0f) {
        sz = int(0u) - 1;
    }
    float keeps = 1.0f;
    float t = c.start;
    while (t < c.end) {
        float next = tx;
        if (ty < next) {
            next = ty;
        }
        if (tz < next) {
            next = tz;
        }
        if (next > c.end) {
            next = c.end;
        }
        float most = real_of(w[b + 16u + uint((iz * ny + iy) * nx + ix) * 2u]);
        if (most > 1e-05f) {
            float at = t;
            bool inside = true;
            while (inside) {
                at = at - num_log(num_max(1e-06f, 1.0f - tracesmokebox_draw(r))) / most;
                if (at >= next) {
                    inside = false;
                } else {
                    float3 x = float3(p.x + d.x * at, p.y + d.y * at, p.z + d.z * at);
                    if (whole) {
                        keeps = keeps * num_clamp(1.0f - tracesmokebox_thick(w, block, s, x, time) / most, 0.0f, 1.0f);
                        if (keeps < 0.002f) {
                            return 0.0f;
                        }
                    } else {
                        float u = tracesmokebox_draw(r);
                        if (u * most < tracesmokebox_thick(w, block, s, x, time)) {
                            tracesmokebox_heat(w, block, s, x, time, r);
                            r[tracesmokebox_HIT] = word_of(at);
                            return 0.0f;
                        }
                    }
                }
            }
        }
        t = next;
        if (tx <= ty && tx <= tz) {
            tx = tx + dx;
            ix = ix + sx;
            if (ix < int(0u) || ix >= nx) {
                return keeps;
            }
        } else if (ty <= tz) {
            ty = ty + dy;
            iy = iy + sy;
            if (iy < int(0u) || iy >= ny) {
                return keeps;
            }
        } else {
            tz = tz + dz;
            iz = iz + sz;
            if (iz < int(0u) || iz >= nz) {
                return keeps;
            }
        }
    }
    return keeps;
}

template <typename W_, typename R_>
static bool tracesmokewalk_collides(W_ w, uint block, uint s, float3 p, float3 d, float far, float time, R_ r) {
    return tracesmokewalk_track(w, block, s, p, d, far, time, false, r) == 0.0f;
}

template <typename W_>
static bool tracesmokelamp_visible(W_ w, uint s, float3 p, uint lamp) {
    if (w[s + tracesmokebox_SHADOWS] == 0u) {
        return true;
    }
    uint grid = s + w[s + tracesmokebox_SHADOWS];
    float3 base = vec_load(w, grid + 3u);
    float3 scale = vec_load(w, grid + 6u);
    float3 q = vec_scale(vec_sub(p, base), scale);
    uint x = uint(num_clamp(q.x, 0.0f, float(w[grid] - 1u)));
    uint y = uint(num_clamp(q.y, 0.0f, float(w[grid + 1u] - 1u)));
    uint z = uint(num_clamp(q.z, 0.0f, float(w[grid + 2u] - 1u)));
    return (uint(real_of(w[grid + 9u + (z * w[grid + 1u] + y) * w[grid] + x])) & (1u << lamp)) == 0u;
}

template <typename W_, typename R_>
static float tracesmokewalk_left(W_ w, uint block, uint s, float3 p, float3 d, float far, float time, R_ r) {
    return tracesmokewalk_track(w, block, s, p, d, far, time, true, r);
}

template <typename W_>
static float tracesmokelamp_pointShape(W_ w, uint s, uint j, float3 way) {
    if (w[s + tracesmokebox_SHAPES] == 0u) {
        return 1.0f;
    }
    uint base = s + w[s + tracesmokebox_SHAPES];
    return tracesmokelamp_shape(w, base + (8u + j) * tracesmokelamp_ROW, base + tracesmokelamp_PACKED * tracesmokelamp_ROW, way);
}

template <typename W_, typename R_>
far_call static float3 tracesmokewalk_gather(W_ w, uint block, uint s, tracesmokebox_Phase h, float3 p, float3 d, float time, float relax, R_ r) {
    float3 sum = float3(0.0f, 0.0f, 0.0f);
    if ((w[s + tracesmokebox_SUNNY] != 0u) && tracesmokelamp_visible(w, s, p, 0u)) {
        float3 way = vec_load(w, s + tracesmokebox_SUN);
        float share = tracesmokebox_turned(h, vec_dot(d, way), relax);
        if (share > 1e-06f) {
            sum = vec_mul(vec_load(w, s + tracesmokebox_SUNLIGHT), share * tracesmokewalk_left(w, block, s, p, way, tracesmokewalk_NEVER, time, r));
        }
    }
    for (uint k = 0u; k < 2u; k++) {
        uint at = s + tracesmokebox_LAMPS + k * 8u;
        float soft = real_of(w[at + 3u]);
        if (soft > 0.0f && tracesmokelamp_visible(w, s, p, k + 9u)) {
            float3 to = vec_sub(vec_load(w, at), p);
            float square = num_max(vec_dot(to, to), 1e-06f);
            float far = sqrt(square);
            float3 way = vec_mul(to, 1.0f / far);
            float share = num_min(tracesmokebox_turned(h, vec_dot(d, way), relax), 2.5f);
            sum = vec_add(sum, vec_mul(vec_load(w, at + 4u), share * tracesmokelamp_pointShape(w, s, k, way) * tracesmokewalk_left(w, block, s, p, way, far, time, r) / (square + num_max(soft, 0.25f))));
        }
    }
    float mu = 2.0f * tracesmokebox_draw(r) - 1.0f;
    float3 way = tracesmokebox_bend(float3(0.0f, 1.0f, 0.0f), mu, num_tau() * tracesmokebox_draw(r));
    float3 c = vec_load(w, s + tracesmokebox_GROUND);
    if (way.y >= 0.0f) {
        c = vec_load(w, s + tracesmokebox_SKY);
    }
    if (c.x + c.y + c.z <= 0.0f) {
        return sum;
    }
    return vec_add(sum, vec_mul(c, tracesmokebox_turned(h, vec_dot(d, way), relax) * tracesmokewalk_left(w, block, s, p, way, tracesmokewalk_NEVER, time, r) * 4.0f * num_pi()));
}

static float tracesmokebox_pickDraine(float uIn, float g, float a) {
    float u = num_clamp(uIn, 1e-05f, 0.99999f);
    if (g < 0.02f || a < 0.001f) {
        return tracesmokebox_pickLobe(u, g);
    }
    float g2 = g * g;
    float g3 = g * g2;
    float g4 = g2 * g2;
    float g6 = g2 * g4;
    float k = (1.0f + g2) * (1.0f + g2);
    float t1 = a * g4 - a;
    float part = a - a * g2;
    float t2 = -1296.0f * (g2 - 1.0f) * part * t1 * (4.0f * g2 + a * k);
    float t3 = 3.0f * g2 * (1.0f + g * (2.0f * u - 1.0f)) + a * (2.0f + g2 + g3 * (1.0f + 2.0f * g2) * (2.0f * u - 1.0f));
    float t4a = 432.0f * t1 * t1 * t1 + t2 + 432.0f * part * t3 * t3;
    float t4b = -144.0f * a * g2 + 288.0f * a * g4 - 144.0f * a * g6;
    float t4 = t4a + sqrt(num_max(0.0f, t4a * t4a - 4.0f * t4b * t4b * t4b));
    float root = num_pow(num_max(num_abs(t4), 1e-20f), 1.0f / 3.0f);
    if (t4 < 0.0f) {
        root = 0.0f - root;
    }
    if (num_abs(root) < 1e-10f) {
        return tracesmokebox_pickLobe(u, g);
    }
    float c = 1.2599210498948732f;
    float t6 = (2.0f * t1 + 48.0f * c * (2.0f * a * g4 - a * g2 - a * g6) / root + root / (3.0f * c)) / part;
    float t5 = sqrt(num_max(1e-06f, 6.0f * (1.0f + g2) + t6));
    float r = 0.5f * sqrt(num_max(0.0f, 6.0f * (1.0f + g2) - 8.0f * t3 / (a * (g2 - 1.0f) * t5) - t6)) - 0.5f * t5;
    return num_clamp((1.0f + g2 - r * r) / (2.0f * g), -1.0f, 1.0f);
}

static float tracesmokebox_pick(tracesmokebox_Phase h, float u, float choose) {
    if (!h.wet) {
        return tracesmokebox_pickLobe(u, h.g);
    }
    if (choose < h.share) {
        return tracesmokebox_pickDraine(u, h.wide, h.alpha);
    }
    return tracesmokebox_pickLobe(u, h.narrow);
}

template <typename R_>
far_call static float3 tracesmokebox_scatter(tracesmokebox_Phase h, float3 d, float relax, R_ r) {
    float a = tracesmokebox_draw(r);
    float b = tracesmokebox_draw(r);
    float c = tracesmokebox_draw(r);
    float mu = 2.0f * a - 1.0f;
    if (c >= relax) {
        float e = 0.0f;
        if (h.wet) {
            e = tracesmokebox_draw(r);
        }
        mu = tracesmokebox_pick(h, a, e);
    }
    return tracesmokebox_bend(d, mu, num_tau() * b);
}

template <typename W_, typename R_>
static bool tracesmokewalk_path(W_ w, uint block, uint s, tracesmokebox_Phase h, float3 share, float3 from, float3 way, float far, float time, uint first, R_ r) {
    float3 white = tracesmokebox_whiteness(w, s);
    bool glows = (w[s + tracesmokebox_FLAGS] & tracesmokebox_steamOnly) == 0u;
    float3 sum = vec_load(r, tracesmokebox_SUM);
    float3 k = share;
    float3 p = from;
    float3 d = way;
    float end = far;
    for (uint b = first, b_end = w[s + tracesmokebox_BOUNCES]; b < b_end; b++) {
        if (!tracesmokewalk_collides(w, block, s, p, d, end, time, r)) {
            vec_store(r, tracesmokebox_SUM, sum);
            return b == 0u;
        }
        p = tracesmokebox_along(p, d, real_of(r[tracesmokebox_HIT]));
        float sigma = real_of(r[tracesmokebox_HEAT + 3u]);
        if (glows && sigma > 1e-05f) {
            sum = vec_add(sum, vec_mul(vec_scale(k, vec_load(r, tracesmokebox_HEAT)), 1.0f / sigma));
        }
        float relax = 0.0f;
        if (b > 3u) {
            relax = num_min(float(b - 3u) / 6.0f, 0.85f);
        }
        k = vec_scale(k, white);
        sum = vec_add(sum, vec_scale(k, tracesmokewalk_gather(w, block, s, h, p, d, time, relax, r)));
        if (b >= 4u) {
            float odds = num_clamp(tracesmokebox_peak(k), 0.05f, 0.96f);
            if (tracesmokebox_draw(r) > odds) {
                vec_store(r, tracesmokebox_SUM, sum);
                return false;
            }
            k = vec_mul(k, 1.0f / odds);
        }
        d = tracesmokebox_scatter(h, d, relax, r);
        end = tracesmokewalk_NEVER;
    }
    vec_store(r, tracesmokebox_SUM, sum);
    return false;
}

template <typename W_>
static float3 tracesmokemany_residual(W_ w, uint block, uint s, float3 p, float3 d) {
    uint g = block + w[block + tracesmokebox_LIGHT];
    float3 q = tracesmokemany_spot(w, g, p);
    tracesmokebox_Four a = tracesmokebox_four(w, g, q.x, q.y, q.z);
    tracesmokebox_Four b = tracesmokebox_four(w, block + w[s + tracesmokebox_TURN], q.x, q.y, q.z);
    float k = tracesmokebox_smooth(0.0f, 0.015f, b.a) / num_max(b.a, 0.0001f);
    float3 light = float3(a.r * k, a.g * k, a.b * k);
    float3 lean = float3(b.r * k, b.g * k, b.b * k);
    float long_ = vec_length(lean);
    if (long_ <= 0.0001f) {
        return light;
    }
    return vec_mul(light, num_clamp(1.0f + 0.55f * vec_dot(d, lean) / long_ * num_clamp(long_ / num_max((light.x + light.y + light.z) * 0.33f, 0.001f), 0.0f, 1.0f), 0.45f, 1.85f));
}

static float tracesmokemany_fraction(float x) {
    return x - num_floor(x);
}

static uint pyronoise_hash32(uint n) {
    uint a = n & pyronoise_LOW32;
    a = (a ^ (a >> 16u)) * 0x7feb352du & pyronoise_LOW32;
    a = (a ^ (a >> 15u)) * 0x846ca68bu & pyronoise_LOW32;
    return a ^ (a >> 16u);
}

static float pyrotile_signed(uint n) {
    return float(pyronoise_hash32(n) >> 8u) * 1.1920928955078125e-07f - 1.0f;
}

far_call static float pyrotile_grain(float x, float y, float z) {
    int ix = pyrotile_whole(x);
    int iy = pyrotile_whole(y);
    int iz = pyrotile_whole(z);
    float fx = x - float(ix);
    float fy = y - float(iy);
    float fz = z - float(iz);
    fx = fx * fx * (3.0f - 2.0f * fx);
    fy = fy * fy * (3.0f - 2.0f * fy);
    fz = fz * fz * (3.0f - 2.0f * fz);
    uint b = uint(ix) + 1319u * uint(iy) + 195017u * uint(iz) & pyrotile_LOW32;
    float a0 = pyrotile_signed(b);
    float a1 = pyrotile_signed(b + 1u);
    float a2 = pyrotile_signed(b + 1319u);
    float a3 = pyrotile_signed(b + 1320u);
    uint c = b + 195017u;
    a0 = a0 + (pyrotile_signed(c) - a0) * fz;
    a1 = a1 + (pyrotile_signed(c + 1u) - a1) * fz;
    a2 = a2 + (pyrotile_signed(c + 1319u) - a2) * fz;
    a3 = a3 + (pyrotile_signed(c + 1320u) - a3) * fz;
    a0 = a0 + (a1 - a0) * fx;
    a2 = a2 + (a3 - a2) * fx;
    return a0 + (a2 - a0) * fy;
}

static float tracesmokemany_relief(float sigma, float3 p, float cell, float detail, float seconds) {
    float skin = (1.0f - tracesmokebox_smooth(0.2f, 3.2f, sigma)) * tracesmokebox_smooth(0.002f, 0.1f, sigma);
    if (skin <= 0.005f) {
        return sigma;
    }
    float k = 1.0f / num_max(cell * 2.2f, 0.01f);
    float x = p.x * k;
    float y = p.y * k - seconds * 0.28f;
    float z = p.z * k;
    float a = pyrotile_grain(x, y, z);
    float b = pyrotile_grain(x * 2.07f + 5.7f, y * 2.07f + 5.7f, z * 2.07f + 5.7f);
    float grit = num_clamp01((detail - 1.6f) / 1.4f);
    float d = (0.68f - a * a) * 0.68f + (0.68f - b * b) * 0.32f;
    if (grit > 0.001f) {
        float c = pyrotile_grain(x * 4.23f + 11.3f, y * 4.23f + 11.3f, z * 4.23f + 11.3f);
        d = d + (d * 0.72f + (0.55f - c * c) * 0.48f - d) * grit;
    }
    float m = d * skin * num_min(detail, num_mix(1.8f, 2.6f, grit));
    return num_max(0.0f, sigma * num_clamp(1.0f + m * num_mix(0.42f, 0.78f, grit), num_mix(0.35f, 0.0f, grit), num_mix(1.38f, 1.65f, grit)) - num_max(0.0f, 0.0f - m) * num_mix(0.12f, 0.32f, grit));
}

template <typename W_>
far_call static float tracesmokebox_cubic(W_ w, uint g, uint k, float x, float y, float z) {
    float ax = num_floor(x);
    float ay = num_floor(y);
    float az = num_floor(z);
    float fx = x - ax;
    float fy = y - ay;
    float fz = z - az;
    float ux = (1.0f + 3.0f * (fx + fx * fx - fx * fx * fx)) / 6.0f + fx * fx * fx / 6.0f;
    float uy = (1.0f + 3.0f * (fy + fy * fy - fy * fy * fy)) / 6.0f + fy * fy * fy / 6.0f;
    float uz = (1.0f + 3.0f * (fz + fz * fz - fz * fz * fz)) / 6.0f + fz * fz * fz / 6.0f;
    float x0 = ax - 1.0f + (4.0f + 3.0f * fx * fx * fx - 6.0f * fx * fx) / 6.0f / (1.0f - ux);
    float y0 = ay - 1.0f + (4.0f + 3.0f * fy * fy * fy - 6.0f * fy * fy) / 6.0f / (1.0f - uy);
    float z0 = az - 1.0f + (4.0f + 3.0f * fz * fz * fz - 6.0f * fz * fz) / 6.0f / (1.0f - uz);
    float x1 = ax + 1.0f + fx * fx * fx / 6.0f / ux;
    float y1 = ay + 1.0f + fy * fy * fy / 6.0f / uy;
    float z1 = az + 1.0f + fz * fz * fz / 6.0f / uz;
    float a = num_mix(tracesmokebox_one(w, g, k, x0, y0, z0), tracesmokebox_one(w, g, k, x1, y0, z0), ux);
    float b = num_mix(tracesmokebox_one(w, g, k, x0, y1, z0), tracesmokebox_one(w, g, k, x1, y1, z0), ux);
    float c = num_mix(tracesmokebox_one(w, g, k, x0, y0, z1), tracesmokebox_one(w, g, k, x1, y0, z1), ux);
    float d = num_mix(tracesmokebox_one(w, g, k, x0, y1, z1), tracesmokebox_one(w, g, k, x1, y1, z1), ux);
    return num_mix(num_mix(a, b, uy), num_mix(c, d, uy), uz);
}

template <typename W_>
static tracesmokebox_Four tracesmokebox_cubics(W_ w, uint g, float x, float y, float z) {
    return tracesmokebox_Four{tracesmokebox_cubic(w, g, 0u, x, y, z), tracesmokebox_cubic(w, g, 1u, x, y, z), tracesmokebox_cubic(w, g, 2u, x, y, z), tracesmokebox_cubic(w, g, 3u, x, y, z)};
}

static tracesmokemany_Lit tracesmokemany_more(tracesmokemany_Lit l, float3 way, float e, float turned) {
    return tracesmokemany_Lit{l.x + way.x * e, l.y + way.y * e, l.z + way.z * e, l.all + e, l.turned + e * turned};
}

template <typename W_>
static float3 tracesmokemany_normal(W_ w, uint block, uint s, float3 p, float3 d, float time, float cell) {
    float hx = 1.0f / real_of(w[s + tracesmokebox_RATE]);
    float hy = 1.0f / real_of(w[s + tracesmokebox_RATE + 1u]);
    float hz = 1.0f / real_of(w[s + tracesmokebox_RATE + 2u]);
    float gx = (tracesmokebox_thick(w, block, s, float3(p.x - hx, p.y, p.z), time) - tracesmokebox_thick(w, block, s, float3(p.x + hx, p.y, p.z), time)) * 0.5f / hx;
    float gy = (tracesmokebox_thick(w, block, s, float3(p.x, p.y - hy, p.z), time) - tracesmokebox_thick(w, block, s, float3(p.x, p.y + hy, p.z), time)) * 0.5f / hy;
    float gz = (tracesmokebox_thick(w, block, s, float3(p.x, p.y, p.z - hz), time) - tracesmokebox_thick(w, block, s, float3(p.x, p.y, p.z + hz), time)) * 0.5f / hz;
    float long_ = sqrt(gx * gx + gy * gy + gz * gz);
    float3 back = vec_mul(d, -1.0f);
    if (long_ <= 1e-05f) {
        return back;
    }
    float3 n = vec_mix(back, float3(gx / long_, gy / long_, gz / long_), tracesmokebox_smooth(0.04f, 0.85f, long_ * cell));
    float size = vec_length(n);
    if (size <= 1e-05f) {
        return back;
    }
    return vec_mul(n, 1.0f / size);
}

static float tracesmokemany_edge(uint k) {
    if (k == 0u) {
        return 0.0f;
    }
    if (k == 1u) {
        return 1.0f;
    }
    if (k == 2u) {
        return 3.0f;
    }
    if (k == 3u) {
        return 6.0f;
    }
    return 10.5f;
}

template <typename W_>
far_call static float tracesmokemany_detail(W_ w, uint block, uint s, float3 p, float3 d, float sigma, float cell, float time) {
    uint g = block + w[block + tracesmokebox_OPEN];
    tracesmokebox_Span c = tracesmokebox_chord(p, d, vec_load(w, s + tracesmokebox_CORNER), tracesmokebox_corner(w, g), cell * 10.5f);
    float long_ = num_max(0.0f, c.end - num_max(0.0f, c.start));
    if (long_ < cell * 0.25f) {
        return 0.0f;
    }
    float sum = 0.0f;
    float last = sigma;
    for (uint k = 0u; k < 4u; k++) {
        float a = num_min(tracesmokemany_edge(k) * cell, long_);
        float b = num_min(tracesmokemany_edge(k + 1u) * cell, long_);
        if (b - a <= 1e-06f) {
            break;
        }
        last = tracesmokebox_thick(w, block, s, tracesmokebox_along(p, d, 0.5f * (a + b)), time);
        sum = sum + last * (b - a);
    }
    return num_clamp(sum - 0.5f * (sigma + last) * long_, -0.7f, 1.6f);
}

template <typename W_, typename R_>
far_call static float tracesmokemany_point(W_ w, uint block, float3 p, float3 d, float time, float keepIn, float through, R_ r) {
    uint s = block + w[block + tracesmokebox_SETTINGS];
    uint kind = w[block + tracesmokebox_KIND];
    float3 zero = tracesmokebox_gray(0.0f);
    vec_store(r, tracesmokemany_SEEN, zero);
    vec_store(r, tracesmokemany_OWN, zero);
    float keep = keepIn;
    if (real_of(w[s + tracesmokebox_FEATHER]) > 0.0f) {
        keep = keep * tracesmokebox_feather(tracesmokebox_inside(w, s, block + w[block + tracesmokebox_OPEN], p), real_of(w[s + tracesmokebox_FEATHER]));
    }
    if (keep <= 0.0f) {
        return 0.0f;
    }
    tracesmokebox_heat(w, block, s, p, time, r);
    float sigma = real_of(r[tracesmokebox_HEAT + 3u]);
    uint flags = w[s + tracesmokebox_FLAGS];
    bool steam = (flags & tracesmokebox_steamOnly) > 0u;
    float fine = real_of(w[s + tracesmokebox_DETAIL]);
    float cell = real_of(w[s + tracesmokebox_CELL]);
    float crease = real_of(r[tracesmokebox_HEAT]);
    if (((sigma > 0.0001f && fine > 0.5f) && (flags & tracesmokebox_billowing) > 0u) && ((kind == 2u) || (kind == 5u))) {
        sigma = tracesmokemany_relief(sigma, p, cell, fine, real_of(w[s + tracesmokebox_SECONDS]));
    }
    sigma = sigma * keep;
    if (!steam) {
        vec_store(r, tracesmokemany_OWN, vec_mul(vec_load(r, tracesmokebox_HEAT), keep));
    }
    if (sigma <= 0.0001f) {
        return sigma;
    }
    float3 white = tracesmokebox_whiteness(w, s);
    tracesmokebox_Phase h = tracesmokebox_phaseOf(w, s);
    if ((kind == 3u) || (kind == 4u)) {
        float3 c = vec_scale(white, tracesmokewalk_gather(w, block, s, h, p, d, time, 0.0f, r));
        if (kind == 4u) {
            c = vec_add(c, tracesmokemany_residual(w, block, s, p, d));
        } else {
            vec_store(r, tracesmokebox_SUM, zero);
            bool behind = tracesmokewalk_path(w, block, s, h, white, p, tracesmokebox_scatter(h, d, 0.0f, r), tracesmokewalk_NEVER, time, 1u, r);
            c = vec_add(c, vec_load(r, tracesmokebox_SUM));
        }
        vec_store(r, tracesmokemany_SEEN, c);
        return sigma;
    }
    uint g = block + w[block + tracesmokebox_LIGHT];
    uint turn = block + w[s + tracesmokebox_TURN];
    float3 q = tracesmokemany_spot(w, g, p);
    bool sunny = (w[s + tracesmokebox_SUNNY] != 0u) && tracesmokelamp_visible(w, s, p, 0u);
    float3 sun = vec_load(w, s + tracesmokebox_SUN);
    float3 sunlight = vec_load(w, s + tracesmokebox_SUNLIGHT);
    float bright = 0.0f;
    float muSun = 0.0f;
    if (sunny) {
        bright = tracesmokebox_luma(sunlight);
        muSun = vec_dot(d, sun);
    }
    float round = 4.0f * num_pi();
    float3 light = zero;
    if (kind == 1u) {
        tracesmokebox_Four a = tracesmokebox_four(w, g, q.x, q.y, q.z);
        tracesmokebox_Four b = tracesmokebox_four(w, turn, q.x, q.y, q.z);
        float k = tracesmokebox_smooth(0.0f, 0.06f, b.a) / num_max(b.a, 0.0001f);
        light = float3(a.r * k, a.g * k, a.b * k);
        float lean = k * sqrt(b.r * b.r + b.g * b.g + b.b * b.b);
        if (lean > 0.0001f && sunny) {
            light = vec_mul(light, num_mix(1.0f, num_clamp(tracesmokebox_turned(h, muSun, 0.1f) * round, 0.28f, 9.0f), 0.55f * num_clamp01(lean / num_max(tracesmokebox_luma(light), 0.001f))));
        }
    } else {
        tracesmokebox_Four a = tracesmokebox_cubics(w, g, q.x, q.y, q.z);
        tracesmokebox_Four b = tracesmokebox_cubics(w, turn, q.x, q.y, q.z);
        float k = tracesmokebox_smooth(0.0f, 0.06f, b.a) / num_max(b.a, 0.0001f);
        float3 many = float3(a.r * k, a.g * k, a.b * k);
        float3 near = float3(b.r * k, b.g * k, b.b * k);
        bool orders = kind == 5u;
        tracesmokemany_Lit l = tracesmokemany_Lit{0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float relax = 0.14f;
        if (orders) {
            relax = 0.28f;
        } else if (sunny) {
            l = tracesmokemany_more(l, sun, bright, num_clamp(tracesmokebox_turned(h, muSun, 0.1f) * round, 0.28f, 9.0f));
        }
        for (uint j = 0u; j < 2u; j++) {
            uint at = s + tracesmokebox_LAMPS + j * 8u;
            if (real_of(w[at + 3u]) > 0.0f && tracesmokelamp_visible(w, s, p, j + 9u)) {
                float3 way = vec_sub(vec_load(w, at), p);
                float d2 = vec_dot(way, way);
                way = vec_mul(way, 1.0f / sqrt(num_max(d2, 1e-06f)));
                float turned = tracesmokebox_turned(h, vec_dot(d, way), relax);
                if (orders) {
                    turned = num_clamp(turned, 0.02f, 0.9f);
                } else {
                    turned = num_clamp(turned * round, 0.3f, 8.5f);
                }
                l = tracesmokemany_more(l, way, tracesmokebox_luma(vec_load(w, at + 4u)) * tracesmokelamp_pointShape(w, s, j, way) / (d2 + real_of(w[at + 3u])), turned);
            }
        }
        float fire = 0.0f;
        if ((!orders && !steam) && (flags & tracesmokebox_combustion) > 0u) {
            fire = tracesmokebox_luma(near) * 4.0f;
            if (fire > 1e-05f) {
                float3 low = vec_load(w, s + tracesmokebox_CORNER);
                float3 top = tracesmokebox_corner(w, g);
                float3 way = float3(0.5f * (low.x + top.x) - p.x, 0.5f * (low.y + top.y) - 0.325f * (top.y - low.y) - p.y, 0.5f * (low.z + top.z) - p.z);
                l = tracesmokemany_more(l, vec_mul(way, 1.0f / sqrt(num_max(vec_dot(way, way), 0.0001f))), fire, 1.0f);
            } else {
                fire = 0.0f;
            }
        }
        float turned = 1.0f;
        if (orders) {
            turned = tracesmokebox_FLAT;
        }
        if (l.all > 1e-06f || (orders && l.all > 0.0f)) {
            turned = l.turned / num_max(l.all, 1e-08f);
        }
        float3 way = float3(l.x, l.y, l.z);
        if (orders && sunny) {
            way = vec_add(way, vec_mul(sun, bright));
        }
        float size = vec_length(way);
        if (size > 1e-05f) {
            way = vec_mul(way, 1.0f / size);
        } else {
            way = float3(0.0f, 1.0f, 0.0f);
        }
        float3 n = vec_mul(d, -1.0f);
        float shade = 1.0f;
        bool close = through > 0.015f && sigma > 0.02f;
        if (close) {
            n = tracesmokemany_normal(w, block, s, p, d, time, cell);
        }
        float facing = 0.5f + 0.5f * vec_dot(n, way);
        if (orders) {
            if (close && size > 1e-05f) {
                shade = num_exp(0.0f - tracesmokemany_detail(w, block, s, p, way, sigma, cell, time)) * num_mix(0.84f, 1.16f, facing);
            }
            float3 beams = zero;
            if (bright > 0.0f) {
                uint t = block + w[s + tracesmokebox_ORDERS];
                float3 x = tracesmokemany_spot(w, t, p);
                tracesmokebox_Four e = tracesmokebox_cubics(w, t, x.x, x.y, x.z);
                uint table = block + w[s + tracesmokebox_PEAKS];
                float u = num_clamp((0.5f + 0.5f * muSun) * 1024.0f - 0.5f, 0.0f, 1023.0f);
                uint i = uint(u);
                if (i > 1022u) {
                    i = 1022u;
                }
                float f = u - float(i);
                float k1 = e.r * k * tracesmokebox_turned(h, muSun, 0.0f);
                float k2 = e.g * k * num_mix(real_of(w[table + i * 4u + 1u]), real_of(w[table + i * 4u + 5u]), f);
                float k3 = e.b * k * num_mix(real_of(w[table + i * 4u + 2u]), real_of(w[table + i * 4u + 6u]), f);
                float k4 = e.a * k * num_mix(real_of(w[table + i * 4u + 3u]), real_of(w[table + i * 4u + 7u]), f);
                beams = float3(white.x * (k1 + white.x * (k2 + white.x * (k3 + white.x * k4))), white.y * (k1 + white.y * (k2 + white.y * (k3 + white.y * k4))), white.z * (k1 + white.z * (k2 + white.z * (k3 + white.z * k4))));
                beams = vec_scale(beams, sunlight);
            }
            float g5 = num_max(num_clamp(real_of(w[s + tracesmokebox_MEAN]), -0.95f, 0.98f), 0.0f);
            float soft = tracesmokebox_lobe(vec_dot(d, way), g5 * g5 * g5 * g5 * g5 * 0.8f);
            float around = num_mix(tracesmokebox_FLAT, soft, 0.28f) * num_mix(0.8f, 1.16f, 0.5f + 0.5f * n.y);
            light = vec_add(vec_mul(vec_add(beams, vec_mul(near, turned)), shade), vec_mul(vec_scale(white, many), around));
        } else {
            if (close) {
                if (l.all > 1e-06f && tracesmokebox_luma(near) > 1e-05f) {
                    float extra = tracesmokemany_detail(w, block, s, p, way, sigma, cell, time);
                    if (fire > 0.0f) {
                        shade = num_exp(-1.55f * extra) * num_mix(0.42f, 1.48f, facing);
                    } else {
                        shade = num_exp(-1.15f * extra) * num_mix(0.7f, 1.28f, facing);
                    }
                }
                if (fire > 0.0f) {
                    many = vec_mul(many, num_mix(1.22f, 0.68f, 0.5f + 0.5f * n.y));
                } else {
                    many = vec_mul(many, num_mix(0.82f, 1.14f, 0.5f + 0.5f * n.y));
                }
            }
            light = vec_add(many, vec_mul(near, turned * shade));
        }
    }
    if (steam) {
        light = vec_mul(light, num_clamp(crease, num_mix(0.76f, 0.58f, num_clamp01((fine - 1.6f) / 1.4f)), 1.02f));
    }
    vec_store(r, tracesmokemany_SEEN, light);
    return sigma;
}

template <typename W_, typename R_>
static float tracesmokemany_single(W_ w, uint block, float3 p, float3 d, float far, float time, float phase, R_ r) {
    uint s = block + w[block + tracesmokebox_SETTINGS];
    uint kind = w[block + tracesmokebox_KIND];
    vec_store(r, tracesmokebox_SUM, tracesmokebox_gray(0.0f));
    if (w[s + tracesmokebox_SOME] == 0u) {
        return 1.0f;
    }
    if (kind == 3u) {
        if (tracesmokewalk_path(w, block, s, tracesmokebox_phaseOf(w, s), tracesmokebox_gray(1.0f), p, d, far, time, 0u, r)) {
            return 1.0f;
        }
        return 0.0f;
    }
    if (kind == 4u) {
        if (!tracesmokewalk_collides(w, block, s, p, d, far, time, r)) {
            return 1.0f;
        }
        float3 x = tracesmokebox_along(p, d, real_of(r[tracesmokebox_HIT]));
        float3 c = tracesmokebox_gray(0.0f);
        float sigma = real_of(r[tracesmokebox_HEAT + 3u]);
        if (sigma > 1e-05f && ((w[s + tracesmokebox_FLAGS] & tracesmokebox_steamOnly) == 0u)) {
            c = vec_mul(vec_load(r, tracesmokebox_HEAT), 1.0f / sigma);
        }
        c = vec_add(c, vec_scale(tracesmokebox_whiteness(w, s), tracesmokewalk_gather(w, block, s, tracesmokebox_phaseOf(w, s), x, d, time, 0.0f, r)));
        vec_store(r, tracesmokebox_SUM, vec_add(c, tracesmokemany_residual(w, block, s, x, d)));
        return 0.0f;
    }
    tracesmokebox_Span c = tracesmokebox_chord(p, d, vec_load(w, s + tracesmokebox_LOW), vec_load(w, s + tracesmokebox_HIGH), far);
    if (c.end <= c.start) {
        return 1.0f;
    }
    float cell = real_of(w[s + tracesmokebox_CELL]);
    uint b = block + w[s + tracesmokebox_BRICKS];
    float3 sum = tracesmokebox_gray(0.0f);
    float keeps = 1.0f;
    float t = c.start;
    float u = phase;
    while (t < c.end && keeps > 0.0005f) {
        float stop = tracesmokewalk_brickEnd(w, b, p, d, t, c.end);
        if (tracesmokewalk_brick(w, b, tracesmokebox_along(p, d, 0.5f * (t + stop))) > 1e-05f) {
            float at = t;
            u = phase;
            while (at < stop && keeps > 0.0005f) {
                float ds = num_min(stop - at, cell * num_mix(0.36f, 1.25f, 1.0f - tracesmokebox_smooth(0.02f, 0.45f, keeps)));
                u = tracesmokemany_fraction(u + 0.754877666f);
                float sigma = tracesmokemany_point(w, block, tracesmokebox_along(p, d, at + ds * (0.25f + 0.5f * u)), d, time, 1.0f, keeps, r);
                if (sigma > 0.0001f) {
                    float tau = ds * sigma;
                    float pass = num_exp(0.0f - tau);
                    float wide = ds * (1.0f - 0.5f * tau);
                    if (tau >= 0.001f) {
                        wide = (1.0f - pass) / sigma;
                    }
                    sum = vec_add(sum, vec_mul(vec_add(vec_mul(vec_load(r, tracesmokemany_SEEN), 1.0f - pass), vec_mul(vec_load(r, tracesmokemany_OWN), wide)), keeps));
                    keeps = keeps * pass;
                }
                at = at + ds;
            }
        }
        t = stop;
    }
    vec_store(r, tracesmokebox_SUM, sum);
    return keeps;
}

template <typename W_, typename BLOCKS_, typename CHORDS_>
static float tracesmokemany_skip(W_ w, BLOCKS_ blocks, uint count, CHORDS_ chords, float3 p, float3 d, float t, float far) {
    float3 q = tracesmokebox_along(p, d, t + num_min(num_max(1e-06f, num_abs(t) * 1e-06f), 0.25f * (far - t)));
    float out = far;
    for (uint i = 0u, i_end = count; i < i_end; i++) {
        if (t >= chords[i * 2u] && t < chords[i * 2u + 1u]) {
            if (w[blocks[i] + tracesmokebox_KIND] == 0u) {
                return t;
            }
            uint b = blocks[i] + w[blocks[i] + w[blocks[i] + tracesmokebox_SETTINGS] + tracesmokebox_BRICKS];
            if (tracesmokewalk_brick(w, b, q) > 1e-05f) {
                return t;
            }
            out = num_min(out, tracesmokewalk_brickEnd(w, b, p, d, t, far));
        }
    }
    return out;
}

template <typename W_, typename R_>
static float tracesmokemany_flame(W_ w, uint block, float3 p, float time, R_ r) {
    uint g = block + w[block + tracesmokebox_OPEN];
    uint h = block + w[block + tracesmokebox_CLOSE];
    float3 q = tracesmokemany_spot(w, g, p);
    tracesmokebox_Four a = tracesmokebox_four(w, g, q.x, q.y, q.z);
    tracesmokebox_Four b = tracesmokebox_four(w, h, q.x, q.y, q.z);
    float sigma = num_mix(a.a, b.a, time);
    float3 c = float3(num_mix(a.r, b.r, time), num_mix(a.g, b.g, time), num_mix(a.b, b.b, time));
    if (sigma > 0.0001f) {
        uint l = block + w[block + tracesmokebox_LIGHT];
        float3 x = tracesmokemany_spot(w, l, p);
        tracesmokebox_Four e = tracesmokebox_four(w, l, x.x, x.y, x.z);
        c = vec_add(c, float3(e.r, e.g, e.b));
    }
    vec_store(r, tracesmokemany_SEEN, tracesmokebox_gray(0.0f));
    vec_store(r, tracesmokemany_OWN, c);
    return sigma;
}

template <typename W_, typename R_>
static float tracesmokemany_chain(W_ w, uint first, float3 p, float3 d, float far, float time, float phase, R_ r) {
    uint blocks[tracesmokebox_MOST] = {};
    float chords[tracesmokebox_MOST * 2u] = {};
    float cells[tracesmokebox_MOST] = {};
    uint count = 0u;
    float start = tracesmokewalk_NEVER;
    float end = 0.0f;
    uint block = first;
    bool more = true;
    while (more) {
        tracesmokebox_Span c = tracesmokemany_boxOf(w, block, p, d, far);
        if (c.end > c.start && count < tracesmokebox_MOST) {
            uint g = block + w[block + tracesmokebox_OPEN];
            blocks[count] = block;
            chords[count * 2u] = c.start;
            chords[count * 2u + 1u] = c.end;
            cells[count] = num_min(tracesmokebox_pitch(w, g, 0u), num_min(tracesmokebox_pitch(w, g, 1u), tracesmokebox_pitch(w, g, 2u)));
            start = num_min(start, c.start);
            end = num_max(end, c.end);
            count = count + 1u;
        }
        more = w[block + tracesmokebox_NEXT] != 0u;
        block = block + w[block + tracesmokebox_NEXT];
    }
    vec_store(r, tracesmokebox_SUM, tracesmokebox_gray(0.0f));
    if (count == 0u) {
        return 1.0f;
    }
    float3 sum = tracesmokebox_gray(0.0f);
    float keeps = 1.0f;
    float u = phase;
    float t = start;
    while (t < end && keeps > 0.0005f) {
        float next = end;
        float small = tracesmokewalk_NEVER;
        for (uint i = 0u, i_end = count; i < i_end; i++) {
            if (t < chords[i * 2u]) {
                next = num_min(next, chords[i * 2u]);
            } else if (t < chords[i * 2u + 1u]) {
                next = num_min(next, chords[i * 2u + 1u]);
                small = num_min(small, cells[i]);
            }
        }
        if (small < tracesmokewalk_NEVER) {
            float wish = num_max(small * 0.75f, (next - t) / 256.0f);
            float at = t;
            while (at < next && keeps > 0.0005f) {
                float on = tracesmokemany_skip(w, blocks, count, chords, p, d, at, next);
                if (on > at) {
                    at = on;
                } else {
                    float ds = num_min(next - at, wish);
                    u = tracesmokemany_fraction(u + 0.754877666f);
                    float3 x = tracesmokebox_along(p, d, at + ds * (0.25f + 0.5f * u));
                    float sigma = 0.0f;
                    float3 source = tracesmokebox_gray(0.0f);
                    for (uint i = 0u, i_end = count; i < i_end; i++) {
                        if (t >= chords[i * 2u] && t < chords[i * 2u + 1u]) {
                            float a = 0.0f;
                            if (w[blocks[i] + tracesmokebox_KIND] == 0u) {
                                a = tracesmokemany_flame(w, blocks[i], x, time, r);
                            } else {
                                a = tracesmokemany_point(w, blocks[i], x, d, time, 1.0f, keeps, r);
                            }
                            sigma = sigma + a;
                            source = vec_add(source, vec_add(vec_mul(vec_load(r, tracesmokemany_SEEN), a), vec_load(r, tracesmokemany_OWN)));
                        }
                    }
                    if (sigma > 1e-06f || tracesmokebox_peak(source) > 0.0f) {
                        float tau = ds * sigma;
                        float pass = num_exp(0.0f - tau);
                        float wide = ds * (1.0f - 0.5f * tau);
                        if (tau >= 0.001f) {
                            wide = (1.0f - pass) / sigma;
                        }
                        sum = vec_add(sum, vec_mul(source, keeps * wide));
                        keeps = keeps * pass;
                    }
                    at = at + ds;
                }
            }
        }
        t = next;
    }
    vec_store(r, tracesmokebox_SUM, sum);
    return keeps;
}

template <typename W_, typename OUT_>
far_call static void tracesmokemany_look(W_ w, uint first, float3 p, float3 d, float far, float time, float phase, uint seed, float pitch, OUT_ out, uint at) {
    uint r[tracesmokebox_SCRATCH] = {};
    tracesmokebox_begin(r, tracesmokemany_hash(seed, phase), 0x51du);
    float keeps = 1.0f;
    bool lone = (w[first + tracesmokebox_NEXT] == 0u) && (w[first + tracesmokebox_KIND] != 0u);
    bool sharp = false;
    if (lone) {
        sharp = w[first + w[first + tracesmokebox_SETTINGS] + tracesmokebox_FINE] != 0u;
    }
    if (sharp) {
        keeps = tracesmokefine_cross(w, first, p, d, far, time, phase, pitch, r);
    } else if (w[first + tracesmokebox_WET] != 0u) {
        keeps = tracesmokewet_cross(w, first, p, d, far, time, pitch > 0.0f, r);
    } else if (lone) {
        keeps = tracesmokemany_single(w, first, p, d, far, time, phase, r);
    } else {
        keeps = tracesmokemany_chain(w, first, p, d, far, time, phase, r);
    }
    for (uint k = 0u; k < 3u; k++) {
        out[at + k] = r[tracesmokebox_SUM + k];
    }
    out[at + 3u] = word_of(keeps);
}

template <typename W_, typename OUT_>
static void tracesmokemany_cross(W_ w, uint first, float3 p, float3 d, float far, float time, float phase, uint seed, OUT_ out, uint at) {
    tracesmokemany_look(w, first, p, d, far, time, phase, seed, 0.0f, out, at);
}

template <typename W_, typename OUT_>
far_call static void tracefire_cross(W_ w, float3 p, float3 d, float far, float time, float phase, OUT_ out, uint at) {
    if (!tracefire_alone(w)) {
        tracesmokemany_cross(w, scene_word(w, 29u), p, d, far, time, phase, word_of(phase), out, at);
        return;
    }
    for (uint i = 0u; i < 3u; i++) {
        out[at + i] = 0u;
    }
    out[at + 3u] = word_of(1.0f);
    tracefire_Span c = tracefire_span(w, p, d, far);
    if (c.end <= c.start) {
        return;
    }
    uint g = tracefire_part(w, tracefire_scatter);
    uint fine = tracefire_part(w, tracefire_flameOpen);
    float long_ = c.end - c.start;
    float3 a = tracefire_inside(w, g, tracefire_along(p, d, c.start));
    float3 axis = vec_sub(tracefire_inside(w, g, tracefire_along(p, d, c.end)), a);
    float most = num_max(num_abs(axis.x), num_max(num_abs(axis.y), num_abs(axis.z)));
    uint n = uint(num_clamp(num_ceil(most * 1.62f), 1.0f, 144.0f));
    float3 step = vec_mul(axis, 1.0f / float(n));
    float3 b = tracefire_inside(w, fine, tracefire_along(p, d, c.start));
    float3 fineStep = vec_mul(vec_sub(tracefire_inside(w, fine, tracefire_along(p, d, c.end)), b), 1.0f / float(n));
    float ds = long_ / float(n);
    float t = 1.0f;
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    for (uint j = 0u, j_end = n; j < j_end; j++) {
        float k = float(j) + phase;
        tracefire_Heat h = tracefire_flame(w, tracefire_along(b, fineStep, k), time);
        if (h.a > 0.0001f) {
            tracefire_Heat e = tracefire_tap(w, g, tracefire_along(a, step, k));
            h.r = h.r + e.r;
            h.g = h.g + e.g;
            h.b = h.b + e.b;
        }
        float tau = ds * h.a;
        float keeps = 1.0f;
        float wide = ds;
        if (tau > 0.0f) {
            keeps = num_exp(0.0f - tau);
            if (tau < 0.001f) {
                wide = ds * (1.0f - 0.5f * tau);
            } else {
                wide = (1.0f - keeps) / num_max(1e-08f, h.a);
            }
        }
        x = x + h.r * t * wide;
        y = y + h.g * t * wide;
        z = z + h.b * t * wide;
        t = t * keeps;
    }
    vec_store(out, at, float3(x, y, z));
    out[at + 3u] = word_of(t);
}

template <typename W_, typename OUT_>
static void tracefire_look(W_ w, float3 p, float3 d, float far, float time, float phase, float pitch, OUT_ out, uint at) {
    if (tracefire_alone(w)) {
        tracefire_cross(w, p, d, far, time, phase, out, at);
    } else {
        tracesmokemany_look(w, scene_word(w, 29u), p, d, far, time, phase, word_of(phase), pitch, out, at);
    }
}

template <typename P_>
static void tracepath_float(P_ p, float3 share) {
    float3 c = vec_scale(vec_load(p, tracepath_weight), vec_scale(share, vec_load(p, tracepath_between)));
    tracepath_shine(p, 0u, c);
    if (p[tracepath_maskAt] == worldwide_primary) {
        vec_store(p, tracepath_airLight, vec_add(vec_load(p, tracepath_airLight), c));
    }
}

template <typename W_, typename DIGITS_, typename P_>
static void tracepath_burn(W_ w, DIGITS_ digits, P_ p, float far, trace_Pair u) {
    float3 share = tracepath_gray(1.0f);
    if (real_of(p[tracepath_pdf]) > 0.0f) {
        share = vec_load(p, tracepath_fireShare);
    }
    float3 a = vec_load(p, tracepath_from);
    float3 d = vec_load(p, tracepath_way);
    if (tracepath_peak(share) <= 0.0f) {
        vec_store(p, tracepath_weight, vec_mul(vec_load(p, tracepath_weight), tracefire_left(w, a, d, far, real_of(p[tracepath_time]), u.a)));
        return;
    }
    if (p[tracepath_maskAt] == worldwide_primary) {
        tracefire_look(w, a, d, far, real_of(p[tracepath_time]), u.a, real_of(p[tracepath_pitch]), p, tracepath_between);
    } else {
        tracefire_cross(w, a, d, far, real_of(p[tracepath_time]), u.a, p, tracepath_between);
    }
    tracepath_float(p, share);
    vec_store(p, tracepath_weight, vec_mul(vec_load(p, tracepath_weight), real_of(p[tracepath_between + 3u])));
}

template <typename O_>
static bool traceair_hazy(O_ o) {
    return real_of(plan_word(o, traceplan_airScatter)) > 0.0f || real_of(plan_word(o, traceplan_airAbsorb)) > 0.0f;
}

template <typename O_>
static traceair_Chord traceair_chord(O_ o, float3 p, float3 d, float end) {
    float from = 0.0f;
    float to = num_min(end, real_of(plan_word(o, traceplan_airDistance)));
    if (plan_word(o, traceplan_airBoxed) == 0u) {
        return traceair_Chord{from, to};
    }
    for (uint k = 0u; k < 3u; k++) {
        float q = real_of(o[traceplan_airCenter + k]);
        float size = real_of(o[traceplan_airHalf + k]);
        float way = d.x;
        if (k == 0u) {
            q = q - p.x;
        } else if (k == 1u) {
            q = q - p.y;
            way = d.y;
        } else {
            q = q - p.z;
            way = d.z;
        }
        if (num_abs(way) < 1e-24f) {
            if (num_abs(q) > size) {
                return traceair_Chord{0.0f, 0.0f};
            }
        } else {
            float a = (q - size) / way;
            float b = (q + size) / way;
            from = num_max(from, num_min(a, b));
            to = num_min(to, num_max(a, b));
        }
    }
    return traceair_Chord{from, to};
}

template <typename O_>
static float traceair_rimMean(O_ o, float3 p, float3 d) {
    uint stop[8u] = {};
    stop[1u] = word_of(1.0f);
    uint n = 2u;
    float keep = 1.0f - real_of(plan_word(o, traceplan_airFeather));
    for (uint i = 0u; i < 3u; i++) {
        float q = real_of(o[traceplan_airCenter + i]);
        float way = d.x;
        if (i == 0u) {
            q = q - p.x;
        } else if (i == 1u) {
            q = q - p.y;
            way = d.y;
        } else {
            q = q - p.z;
            way = d.z;
        }
        if (num_abs(way) > 1e-24f) {
            for (uint side = 0u; side < 2u; side++) {
                float t = (q + (float(side) * 2.0f - 1.0f) * real_of(o[traceplan_airHalf + i]) * keep) / way;
                if (t > 0.0f && t < 1.0f) {
                    uint j = n;
                    n = n + 1u;
                    while (j > 0u && real_of(stop[j - 1u]) > t) {
                        stop[j] = stop[j - 1u];
                        j = j - 1u;
                    }
                    stop[j] = word_of(t);
                }
            }
        }
    }
    float total = 0.0f;
    for (uint j = 1u, j_end = n; j < j_end; j++) {
        float arc = real_of(stop[j]) - real_of(stop[j - 1u]);
        float m = (real_of(stop[j]) + real_of(stop[j - 1u])) * 0.5f;
        float a = 0.2692346550528415f * arc;
        float b = 0.453089922969332f * arc;
        total = total + arc * (0.28444444444444444f * traceair_density(o, traceair_along(p, d, m)) + 0.23931433524968324f * (traceair_density(o, traceair_along(p, d, m - a)) + traceair_density(o, traceair_along(p, d, m + a))) + 0.11846344252809454f * (traceair_density(o, traceair_along(p, d, m - b)) + traceair_density(o, traceair_along(p, d, m + b))));
    }
    return total;
}

static float traceair_share(float x) {
    if (x < 0.0001f) {
        return 1.0f - 0.5f * x + x * x * 0.16666666666666666f;
    }
    return (1.0f - num_exp(0.0f - num_min(x, 80.0f))) / x;
}

static float traceair_aboveMean(float k, float a, float b) {
    float u = 0.0f - k * a;
    float v = 0.0f - k * b;
    float most = num_max(u, v);
    if (most < -80.0f) {
        return 0.0f;
    }
    return num_exp(most) * traceair_share(num_abs(u - v));
}

static float traceair_heightMean(float k, float a, float b) {
    if (a <= 0.0f && b <= 0.0f) {
        return 1.0f;
    }
    if (a >= 0.0f && b >= 0.0f) {
        return traceair_aboveMean(k, a, b);
    }
    float s = 0.0f - a / (b - a);
    if (a < 0.0f) {
        return s + (1.0f - s) * traceair_aboveMean(k, 0.0f, b);
    }
    return s * traceair_aboveMean(k, a, 0.0f) + (1.0f - s);
}

template <typename O_>
far_call static float traceair_left(O_ o, float3 p, float3 d, float far, ulong seed) {
    traceair_Chord c = traceair_chord(o, p, d, far);
    float span = c.end - c.start;
    if (!(span > 0.0f)) {
        return 1.0f;
    }
    float tau = (real_of(plan_word(o, traceplan_airScatter)) + real_of(plan_word(o, traceplan_airAbsorb))) * span;
    if (tau <= 0.0f) {
        return 1.0f;
    }
    float3 from = traceair_along(p, d, c.start);
    float vary = real_of(plan_word(o, traceplan_airVariation));
    float soft = 0.0f;
    if (plan_word(o, traceplan_airBoxed) != 0u) {
        soft = real_of(plan_word(o, traceplan_airFeather));
    }
    float fall = real_of(plan_word(o, traceplan_airFalloff));
    float3 step = vec_mul(d, span);
    if (((fall == 0.0f) && (real_of(plan_word(o, traceplan_airLoop)) == 0.0f)) && (real_of(plan_word(o, traceplan_airLimit)) == 0.0f)) {
        if (vary == 0.0f) {
            if (soft > 0.0f) {
                tau = tau * traceair_rimMean(o, from, step);
            }
            return num_exp(0.0f - tau);
        }
        float n = num_ceil(num_min(span * real_of(plan_word(o, traceplan_airFrequency)), 22.0f * tau * num_max(vary, soft)));
        return traceair_comb(o, from, step, tau, seed, uint(num_clamp(n, 2.0f, 8.0f)));
    }
    if ((vary == 0.0f) && (soft == 0.0f)) {
        if (fall > 0.0f) {
            tau = tau * traceair_heightMean(fall, from.y - real_of(plan_word(o, traceplan_airBase)), from.y + step.y - real_of(plan_word(o, traceplan_airBase)));
        }
        return num_exp(0.0f - num_max(0.0f, tau));
    }
    float u = 0.5f;
    if (real_of(plan_word(o, traceplan_airLimit)) == 0.0f) {
        u = traceair_chance(seed, 0u);
    }
    float sum = 0.0f;
    for (uint i = 0u; i < 8u; i++) {
        sum = sum + traceair_density(o, traceair_along(from, step, (float(i) + u) / 8.0f));
    }
    return num_exp(0.0f - num_max(0.0f, tau * sum / 8.0f));
}

template <typename O_>
static bool traceair_foggy(O_ o) {
    return real_of(plan_word(o, traceplan_fogDensity)) > 0.0f;
}

static float tracemist_sq(float x) {
    return x * x;
}

template <typename W_>
static float tracemist_real(W_ w, uint at) {
    return real_of(w[at]);
}

template <typename W_>
static float tracemist_kept(W_ w, float3 p) {
    float least = 1.0f;
    for (uint j = 0u, j_end = scene_word(w, 31u); j < j_end; j++) {
        uint at = scene_word(w, 30u) + j * worldwide_clearSize;
        float x = num_max(0.0f, num_abs(vec_dot(vec_load(w, at), p) + real_of(w[at + tracemist_boxShift])) - real_of(w[at + tracemist_boxHalf]));
        float y = num_max(0.0f, num_abs(vec_dot(vec_load(w, at + 3u), p) + real_of(w[at + tracemist_boxShift + 1u])) - real_of(w[at + tracemist_boxHalf + 1u]));
        float z = num_max(0.0f, num_abs(vec_dot(vec_load(w, at + 6u), p) + real_of(w[at + tracemist_boxShift + 2u])) - real_of(w[at + tracemist_boxHalf + 2u]));
        float gap = x * x + y * y + z * z;
        if (gap <= 0.0f) {
            return 0.0f;
        }
        float soft = real_of(w[at + tracemist_boxFeather]);
        if (gap < soft * soft) {
            float u = sqrt(gap) / soft;
            least = num_min(least, u * u * (3.0f - 2.0f * u));
        }
    }
    return least;
}

static float tracemist_noise(float x, float y, float z) {
    return tracegrain_height(float3(x, y, z)) + 0.5f;
}

static tracemist_Spot tracemist_swells(float x, float y, float k) {
    return tracemist_Spot{k * num_cos(x), k * num_cos(y)};
}

static tracemist_Spot tracemist_plus(tracemist_Spot p, tracemist_Spot q) {
    return tracemist_Spot{p.x + q.x, p.y + q.y};
}

static tracemist_Spot tracemist_waves(float x, float y, float k) {
    return tracemist_Spot{k * num_sin(x), k * num_sin(y)};
}

static tracemist_Spot tracemist_eddy(tracemist_Spot p, float x, float y, float strength) {
    float a = p.x - x;
    float b = p.y - y;
    float k = strength / (0.065f + a * a + b * b);
    float c = num_cos(k);
    float s = num_sin(k);
    return tracemist_Spot{x + c * a - s * b, y + c * b + s * a};
}

static float tracemist_exp2(float x) {
    return num_exp(x * 0.6931471805599453f);
}

far_call static float tracemist_thread(float x0, float y0, float z, float turn, float s) {
    float core = num_clamp01(1.0f - x0 * x0 - y0 * y0 - z * z);
    float a = s + 0.47f * turn;
    float bx = x0 + 0.018f * turn;
    float by = y0 - 0.035f * turn;
    float bz = 0.033f * z + 0.04f * turn;
    float cx = 0.012f * tracemist_noise(121.0f * bx + s, 121.0f * by + s, 121.0f * bz + s) + 0.032f * tracemist_noise(29.0f * bx + s, 29.0f * by + s, 29.0f * bz + s) + 0.085f * tracemist_noise(9.0f * bx + s, 9.0f * by + s, 9.0f * bz + s);
    float cy = 0.012f * tracemist_noise(139.0f * bx - s, 139.0f * by - s, 139.0f * bz - s) + 0.032f * tracemist_noise(31.0f * bx - s, 31.0f * by - s, 31.0f * bz - s) + 0.085f * tracemist_noise(11.0f * bx - s, 11.0f * by - s, 11.0f * bz - s);
    tracemist_Spot p = tracemist_Spot{x0 + 0.811f * (cx - 0.063f), y0 + 0.811f * (cy - 0.063f)};
    tracemist_Spot c = tracemist_swells(7.0f * p.x + s, 7.0f * p.y + s, 1.0f);
    p = tracemist_plus(p, tracemist_plus(tracemist_waves(11.0f * p.y + c.x + a, 11.0f * p.x + c.y + a, 0.037f), tracemist_waves(53.0f * p.y + 0.12f * z - a, 53.0f * p.x + 0.12f * z - a, 0.008f)));
    p.x = p.x + 0.1f * num_sin(6.0f * p.y + 0.086f * z - a);
    p.y = p.y + 0.213f * num_sin(5.0f * p.x + 0.108f * z + s) + 0.076f * num_sin(10.0f * p.x + 0.38f * z + a);
    p = tracemist_eddy(p, -0.32f, 0.055f + 0.018f * z, 0.327f + 0.372f * turn);
    p = tracemist_eddy(p, 0.31f, 0.08f * num_cos(2.0f * a) - 0.053f, 0.0f - 0.363f - 0.352f * turn);
    c = tracemist_waves(6.0f * p.x + 0.14f * z, 6.0f * p.y + 0.14f * z, 1.7f);
    p = tracemist_plus(p, tracemist_waves(15.0f * p.y + c.x + a, 15.0f * p.x + c.y + a, 0.067f));
    p = tracemist_eddy(p, 0.19f * num_cos(a), 0.103f * num_sin(s), 0.125f + 0.137f * turn);
    c = tracemist_swells(23.0f * p.x + s, 23.0f * p.y + s, 1.36f);
    p = tracemist_plus(p, tracemist_waves(49.0f * p.y + c.x + a, 49.0f * p.x + c.y + a, 0.021f));
    c = tracemist_waves(47.0f * p.x + s, 47.0f * p.y + s, 0.8f);
    p = tracemist_plus(p, tracemist_swells(119.0f * p.y + c.x + a, 119.0f * p.x + c.y + a, 0.007f));
    float u = p.y + 0.04f * num_sin(12.0f * p.x + s) + 0.019f * z;
    float group = 0.5f + 0.5f * num_cos(10.0f * p.x + 0.39f * z - a);
    float edge = u - 0.017f - 0.098f * group;
    float wisp = u + 0.064f + 0.153f * num_sin(6.23f * p.x + 0.06f * z + a);
    float body = 0.187f * tracemist_exp2(-17.0f * u * u) + 0.479f * tracemist_exp2(-115.0f * u * u) + 1.27f * tracemist_exp2(-1921.0f * u * u) + 2.98f * tracemist_exp2(-18300.0f * u * u);
    float fringe = 1.36f * tracemist_exp2(-4600.0f * edge * edge) + 1.23f * tracemist_exp2(-4190.0f * wisp * wisp) + 0.91f * tracemist_exp2(-8230.0f * tracemist_sq(wisp + 0.093f * group)) + 0.24f * tracemist_exp2(-115.0f * wisp * wisp);
    return core * (0.001f + body + fringe) * tracemist_exp2(-2.26f * z * z);
}

template <typename W_>
static trace_Pair tracemist_chord(W_ w, uint at, float3 o, float3 d, float far, float time, float phase, uint boxes) {
    float3 from = vec_sub(o, vec_add(vec_load(w, at + tracemist_center), vec_mul(vec_load(w, at + tracemist_travel), time)));
    float3 p = float3(vec_dot(vec_load(w, at), from), vec_dot(vec_load(w, at + 3u), from), vec_dot(vec_load(w, at + 6u), from));
    float3 q = float3(vec_dot(vec_load(w, at), d), vec_dot(vec_load(w, at + 3u), d), vec_dot(vec_load(w, at + 6u), d));
    float inv = 1.0f / sqrt(num_max(vec_dot(q, q), 1e-24f));
    q = vec_mul(q, inv);
    float t = vec_dot(p, q);
    float3 h = vec_sub(p, vec_mul(q, t));
    float k = 1.0f - vec_dot(h, h);
    if (k <= 0.0f) {
        return trace_Pair{0.0f, 0.0f};
    }
    float a = num_max(0.0f - sqrt(k), t);
    float b = num_min(sqrt(k), t + num_min(far, 1e+30f) / inv);
    if (b <= a) {
        return trace_Pair{0.0f, 0.0f};
    }
    float middle = num_max(0.0f, (0.5f * (a + b) - t) * inv);
    float mid = tracemist_sq(0.5f * (a + b));
    float v = tracemist_sq(0.5f * (b - a));
    float mass = tracemist_sq(k - mid) + (2.0f * mid - 2.0f * k / 3.0f) * v + 0.2f * v * v;
    float span = (b - a) * inv;
    float fold = real_of(w[at + tracemist_folds]);
    if (boxes > 0u) {
        uint steps = 16u;
        while (steps < 24u && float(steps) < 24.0f * fold) {
            steps = steps + 1u;
        }
        float turn = real_of(w[at + tracemist_seed]) * 0.618034f;
        turn = num_tau() * (turn - num_floor(turn));
        float rest = 0.0f;
        for (uint j = 0u, j_end = steps; j < j_end; j++) {
            float u = num_mix(a, b, (float(j) + phase) / float(steps));
            float share = tracemist_kept(w, vec_add(o, vec_mul(d, (u - t) * inv)));
            if (share > 0.0f) {
                float here = tracemist_sq(k - u * u);
                if (fold != 0.0f) {
                    here = num_mix(here, tracemist_thread(h.x + q.x * u, h.y + q.y * u, h.z + q.z * u, real_of(w[at + tracemist_roll]), turn), fold);
                }
                rest = rest + here * share;
            }
        }
        return trace_Pair{span * rest / float(steps), middle};
    }
    if (fold == 0.0f) {
        return trace_Pair{span * mass, middle};
    }
    float s = real_of(w[at + tracemist_seed]) * 0.618034f;
    s = num_tau() * (s - num_floor(s));
    float sum = 0.0f;
    for (uint j = 0u; j < 24u; j++) {
        float u = num_mix(a, b, (float(j) + phase) / 24.0f);
        sum = sum + tracemist_thread(h.x + q.x * u, h.y + q.y * u, h.z + q.z * u, real_of(w[at + tracemist_roll]), s);
    }
    return trace_Pair{span * num_mix(mass, sum / 24.0f, fold), middle};
}

static float tracemist_phaseOf(float phase, uint j) {
    float u = phase + 0.618034f * float(j);
    return u - num_floor(u);
}

static traceair_Fog traceair_noFog() {
    return traceair_Fog{0.0f, 0.0f, 0.0f, 0.0f};
}

template <typename O_>
static float traceair_depthOf(O_ o, float y, float slope, float a, float b) {
    float dense = real_of(plan_word(o, traceplan_fogDensity));
    float fall = real_of(plan_word(o, traceplan_fogFalloff));
    if (b <= a) {
        return 0.0f;
    }
    if (fall <= 0.0f) {
        return num_min(dense * (b - a), 1e+30f);
    }
    float u = 0.0f - fall * (y + a * slope - real_of(plan_word(o, traceplan_fogBase)));
    float v = 0.0f - fall * (y + b * slope - real_of(plan_word(o, traceplan_fogBase)));
    float most = num_max(u, v);
    if (most < -80.0f) {
        return 0.0f;
    }
    if (most > 80.0f) {
        return 1e+30f;
    }
    return num_min(dense * (b - a) * traceair_share(num_abs(u - v)) * num_exp(most), 1e+30f);
}

static float traceair_expm1(float x) {
    if (num_abs(x) < 1e-05f) {
        return x * (1.0f + x * (0.5f + x * 0.16666666666666666f));
    }
    return num_exp(x) - 1.0f;
}

static float traceair_log1p(float x) {
    if (num_abs(x) < 1e-05f) {
        return x * (1.0f - x * (0.5f - x * 0.3333333333333333f));
    }
    return num_log(1.0f + x);
}

template <typename O_>
far_call static float traceair_reach(O_ o, float y, float slope, float a, float b, float total, float value) {
    if (value <= 0.0f) {
        return a;
    }
    if (value >= total) {
        return b;
    }
    float dense = real_of(plan_word(o, traceplan_fogDensity));
    float fall = real_of(plan_word(o, traceplan_fogFalloff));
    if (fall <= 0.0f) {
        return num_clamp(a + value / dense, a, b);
    }
    float u = 0.0f - fall * (y + a * slope - real_of(plan_word(o, traceplan_fogBase)));
    float v = 0.0f - fall * (y + b * slope - real_of(plan_word(o, traceplan_fogBase)));
    float k = 0.0f - fall * slope;
    float gap = num_abs(v - u);
    if (gap < 0.0001f || num_abs(k) < 1e-30f) {
        if (num_max(u, v) > 80.0f || total >= 1e+30f) {
            return a;
        }
        return num_clamp(a + value / total * (b - a), a, b);
    }
    if (k > 0.0f) {
        if (value < 1e-37f) {
            return a;
        }
        float c = num_log(k) + num_log(value) - num_log(num_max(dense, 1e-37f));
        if (c < u) {
            float e = 0.0f;
            if (c - u >= -80.0f) {
                e = traceair_log1p(num_exp(c - u));
            }
            return num_clamp(a + e / k, a, b);
        }
        float e = c;
        if (u - c >= -80.0f) {
            e = c + traceair_log1p(num_exp(u - c));
        }
        if (e - u <= v - e) {
            return num_clamp(a + (e - u) / k, a, b);
        }
        return num_clamp(b + (e - v) / k, a, b);
    }
    k = 0.0f - k;
    if (u > 80.0f || total >= 1e+30f) {
        if (value < 1e-37f) {
            return a;
        }
        float c = num_log(k) + num_log(value) - num_log(num_max(dense, 1e-37f)) - u;
        if (c < -80.0f) {
            return a;
        }
        float r = num_min(num_exp(num_min(c, 0.0f)), 1.0f - 1e-07f);
        return num_clamp(a - traceair_log1p(0.0f - r) / k, a, b);
    }
    float f = num_clamp01(value / total);
    float e = 0.0f;
    if (gap <= 80.0f) {
        e = num_exp(0.0f - gap);
    }
    float r = f * (1.0f - e);
    if (r < 0.5f) {
        return num_clamp(a - traceair_log1p(0.0f - r) / k, a, b);
    }
    return num_clamp(a - num_log(num_max(1.0f - f + f * e, 1e-37f)) / k, a, b);
}

static float traceair_mild(float x, float y, float z, float sharp) {
    if (sharp <= 0.0f) {
        return 0.5f;
    }
    return num_mix(0.5f, traceair_noise(x, y, z), sharp);
}

far_call static traceair_Bank traceair_bankAt(float3 q, float t, float foot) {
    float3 d = float3(q.x + 0.085f * t, q.y - 0.008f * t, q.z + 0.032f * t);
    float3 a = traceair_sines(float3(d.z * 1.15f + 0.04f * t, d.x * 1.15f - 0.03f * t, d.y * 1.15f + 0.025f * t));
    float3 b = traceair_cosines(float3(d.y * 1.9f - 0.03f * t, d.z * 1.9f - 0.03f * t, d.x * 1.9f - 0.03f * t));
    d = float3(d.x + 0.46f * (a.x + 0.5f * b.x), d.y + 0.46f * (a.y + 0.5f * b.y), d.z + 0.46f * (a.z + 0.5f * b.z));
    float s0 = 1.0f - traceair_smooth(0.55f, 1.65f, foot);
    float s1 = 1.0f - traceair_smooth(0.55f, 1.65f, foot * 2.13f);
    float s2 = 1.0f - traceair_smooth(0.55f, 1.65f, foot * 4.37f);
    float dense = 0.56f * traceair_mild(d.x, d.y, d.z, s0) + 0.29f * traceair_mild(d.x * 2.13f, d.y * 2.13f, d.z * 2.13f, s1) + 0.15f * traceair_mild(d.x * 4.37f, d.y * 4.37f, d.z * 4.37f, s2);
    return traceair_Bank{dense, 0.68f * traceair_mild(d.x, d.y + 0.62f, d.z, s0) + 0.32f * traceair_mild(d.x * 2.13f, d.y * 2.13f + 0.85f, d.z * 2.13f, s1)};
}

template <typename O_>
static traceair_Bank traceair_bank(O_ o, float3 q, float foot) {
    float t = real_of(plan_word(o, traceplan_fogTime));
    float rate = real_of(plan_word(o, traceplan_fogLoop));
    if (rate <= 0.0f) {
        return traceair_bankAt(q, t, foot);
    }
    traceair_Loop l = traceair_loop(t, rate);
    traceair_Bank a = traceair_bankAt(q, l.first, foot);
    traceair_Bank b = traceair_bankAt(float3(q.x + 17.3f, q.y + 5.7f, q.z - 11.9f), l.second, foot);
    return traceair_Bank{num_clamp01(0.5f + (l.a * (a.dense - 0.5f) + l.b * (b.dense - 0.5f)) * l.k), num_clamp01(0.5f + (l.a * (a.above - 0.5f) + l.b * (b.above - 0.5f)) * l.k)};
}

static uint lightdome_cellOf(float x, uint n) {
    uint i = uint(num_max(0.0f, x * float(n)));
    if (i >= n) {
        return n - 1u;
    }
    return i;
}

template <typename W_>
static float3 lightdome_pixel(W_ w, uint at, uint x, uint y) {
    return vec_load(w, at + lightdome_headSize + (y * w[at + lightdome_wideAt] + x) * 3u);
}

template <typename W_>
static float3 lightdome_blend(W_ w, uint at, float u, float v) {
    uint wide = w[at + lightdome_wideAt];
    uint high = w[at + lightdome_highAt];
    float fx = u * float(wide) - 0.5f;
    float fy = num_clamp(v * float(high) - 0.5f, 0.0f, float(high) - 1.0f);
    float ix = num_floor(fx);
    float iy = num_floor(fy);
    uint x0 = uint(ix + float(wide)) % wide;
    uint x1 = (x0 + 1u) % wide;
    uint y0 = uint(iy);
    uint y1 = y0;
    if (y0 + 1u < high) {
        y1 = y0 + 1u;
    }
    float3 top = vec_mix(lightdome_pixel(w, at, x0, y0), lightdome_pixel(w, at, x1, y0), fx - ix);
    float3 low = vec_mix(lightdome_pixel(w, at, x0, y1), lightdome_pixel(w, at, x1, y1), fx - ix);
    return vec_mix(top, low, fy - iy);
}

template <typename W_>
static float lightdome_densityAt(W_ w, uint at, uint x, uint y, float share) {
    uint i = at + w[at + lightdome_sumsAt] + y * w[at + lightdome_wideAt] + x;
    return share * (real_of(w[i + 1u]) - real_of(w[i])) / real_of(w[at + w[at + lightdome_areasAt] + y]);
}

template <typename W_>
far_call static light_Glow lightdome_look(W_ w, float share, float3 way) {
    uint at = scene_word(w, 24u);
    float u = 0.5f + (real_of(w[at + lightdome_turnAt]) - num_atan2(way.x, way.z)) / num_tau();
    u = u - num_floor(u);
    float v = num_acos(num_clamp(way.y, -1.0f, 1.0f)) / num_pi();
    uint x = lightdome_cellOf(u, w[at + lightdome_wideAt]);
    uint y = lightdome_cellOf(v, w[at + lightdome_highAt]);
    float3 c = float3(0.0f, 0.0f, 0.0f);
    if (w[at + lightdome_smoothAt] != 0u) {
        c = lightdome_blend(w, at, u, v);
    } else {
        c = lightdome_pixel(w, at, x, y);
    }
    float k = real_of(w[at + lightdome_strengthAt]);
    return light_Glow{c.x * k, c.y * k, c.z * k, lightdome_densityAt(w, at, x, y, share)};
}

template <typename W_, typename O_>
static float3 traceair_horizon(W_ w, O_ o, float3 d) {
    float3 h = float3(d.x, num_max(d.y, 0.0f), d.z);
    float size = vec_length(h);
    if (size > 1e-06f) {
        h = vec_mul(h, 1.0f / size);
    } else {
        h = float3(0.0f, 1.0f, 0.0f);
    }
    float3 c = vec_load(o, traceplan_sky);
    float3 z = vec_load(o, traceplan_zenith);
    if (z.x + z.y + z.z > 0.0f) {
        c = vec_add(c, vec_mul(z, num_pow(num_clamp01(h.y), real_of(plan_word(o, traceplan_skyPower)))));
    }
    if (scene_word(w, 24u) == 0u) {
        return c;
    }
    float fan = num_min(d.y * -1.8f, 0.36f);
    if ((d.y < 0.0f && size > 1e-06f) && fan >= 0.0001f) {
        for (uint i = 0u; i < 5u; i++) {
            float a = (float(i) - 2.0f) * fan * 0.5f;
            float k = 0.06f;
            if ((i == 1u) || (i == 3u)) {
                k = 0.24f;
            } else if (i == 2u) {
                k = 0.4f;
            }
            light_Glow e = lightdome_look(w, 1.0f, float3(h.x * num_cos(a) - h.z * num_sin(a), 0.0f, h.x * num_sin(a) + h.z * num_cos(a)));
            c = float3(c.x + e.r * k, c.y + e.g * k, c.z + e.b * k);
        }
        return c;
    }
    light_Glow e = lightdome_look(w, 1.0f, h);
    return float3(c.x + e.r, c.y + e.g, c.z + e.b);
}

template <typename W_, typename O_>
far_call static traceair_Fog traceair_fog(W_ w, O_ o, float3 p, float3 d, float far, float gone, float hidden) {
    float from = num_max(0.0f, real_of(plan_word(o, traceplan_fogStart)) - gone);
    float most = real_of(plan_word(o, traceplan_fogMost));
    if (real_of(plan_word(o, traceplan_fogDensity)) <= 0.0f || most <= 0.0f || hidden >= most || far <= from) {
        return traceair_noFog();
    }
    float vary = real_of(plan_word(o, traceplan_fogVariation));
    float end = num_min(far, 1e+20f);
    float total = traceair_depthOf(o, p.y, d.y, from, end);
    if (!(total > 0.0f)) {
        return traceair_noFog();
    }
    float raw = 0.0f - traceair_expm1(0.0f - num_min(total, 80.0f));
    if (total > 80.0f) {
        raw = 1.0f;
    }
    float lit = 1.0f;
    if (vary > 0.0f && total > 1e-06f) {
        float stop = num_min(total, 12.0f);
        float range = traceair_log1p(stop / 0.75f);
        float rate = real_of(plan_word(o, traceplan_fogFrequency));
        float fall = real_of(plan_word(o, traceplan_fogFalloff));
        float left = 1.0f;
        float light = 0.0f;
        float a = 0.0f;
        float ta = from;
        uint k = 0u;
        while (k < 24u) {
            float b = stop;
            if (k < 23u) {
                b = 0.75f * traceair_expm1(float(k + 1u) / 24.0f * range);
            }
            float step = num_max(0.0f, b - a);
            float mid = 0.5f * (a + b);
            float tb = num_max(ta, traceair_reach(o, p.y, d.y, from, end, total, b));
            float3 q = traceair_along(p, d, num_clamp(traceair_reach(o, p.y, d.y, from, end, total, mid), ta, tb));
            float foot = tb - ta;
            if (fall > 0.0f) {
                float u = 0.0f - fall * (q.y - real_of(plan_word(o, traceplan_fogBase)));
                if (u > 80.0f) {
                    foot = 0.0f;
                } else if (u > -80.0f) {
                    float s = real_of(plan_word(o, traceplan_fogDensity)) * num_exp(u);
                    if (s > 1e-30f) {
                        foot = num_min(foot, step / s);
                    }
                }
            }
            float mix = vary * (1.0f - traceair_smooth(8.0f, 12.0f, mid));
            traceair_Bank n = traceair_bank(o, float3(q.x * rate, q.y * 2.8f * rate, q.z * rate), foot * rate * 0.28f);
            step = num_clamp(step * num_mix(1.0f, 0.04f + 2.15f * traceair_smooth(0.28f, 0.72f, n.dense), mix), 0.0f, 80.0f);
            float keep = num_exp(0.0f - step);
            light = light + left * (1.0f - keep) * num_mix(1.0f, 0.42f + 1.16f * traceair_smooth(0.22f, 0.78f, 1.0f - n.above), mix * 0.9f);
            left = left * keep;
            a = b;
            ta = tb;
            k = k + 1u;
            if (left < 0.0001f) {
                k = 24u;
            }
        }
        if (total > stop && left >= 0.0001f) {
            float keep = 0.0f;
            if (total - stop <= 80.0f) {
                keep = num_exp(stop - total);
            }
            light = light + left * (1.0f - keep);
            left = left * keep;
        }
        raw = 1.0f - left;
        if (raw > 1e-06f) {
            lit = light / raw;
        }
    }
    float rest = 1.0f - hidden;
    float hides = 0.0f;
    if (rest > 1e-06f) {
        hides = num_max(0.0f, (num_min(most, hidden + rest * raw) - hidden) / rest);
    }
    if (hides <= 0.0f) {
        return traceair_noFog();
    }
    float3 c = vec_load(o, traceplan_fogColor);
    float blend = real_of(plan_word(o, traceplan_fogSkyBlend));
    if (blend > 0.0f) {
        c = vec_mix(c, traceair_horizon(w, o, d), blend);
    }
    c = vec_mul(c, lit);
    float sun = real_of(plan_word(o, traceplan_fogSun));
    if (sun > 0.0f) {
        float g = real_of(plan_word(o, traceplan_fogG));
        for (uint i = 0u, i_end = scene_word(w, 18u); i < i_end; i++) {
            uint at = light_recordOf(w, i);
            if (lamp_word(w, at, light_kindAt) == 5u) {
                float k = num_max(0.0001f, 1.0f + g * g + 2.0f * g * vec_dot(d, vec_load(w, at + light_axisAt)));
                c = vec_add(c, vec_mul(vec_load(w, at + light_powerAt), sun * (1.0f - g * g) / (4.0f * num_pi() * k * sqrt(k))));
            }
        }
    }
    return traceair_Fog{c.x, c.y, c.z, hides};
}

static float tracemist_gathered(float tau, float sum) {
    return (1.0f - num_exp(0.0f - tau)) * sum / num_max(tau, 1e-10f);
}

template <typename W_, typename PLAN_, typename OUT_>
static void tracemist_cross(W_ w, PLAN_ plan, float3 o, float3 d, float far, float time, float phase, float gone, float hides, OUT_ out, uint at) {
    bool foggy = traceair_foggy(plan);
    float3 tau = float3(0.0f, 0.0f, 0.0f);
    float3 sum = tau;
    for (uint j = 0u, j_end = scene_word(w, 26u); j < j_end; j++) {
        uint m = scene_word(w, 25u) + j * worldwide_mistSize;
        trace_Pair c = tracemist_chord(w, m, o, d, far, time, tracemist_phaseOf(phase, j), scene_word(w, 31u));
        if (c.a > 0.0f) {
            float3 optical = vec_mul(vec_load(w, m + tracemist_extinction), c.a);
            float3 light = vec_load(w, m + tracemist_source);
            if (foggy) {
                traceair_Fog f = traceair_fog(w, plan, o, d, c.b, gone, hides);
                light = vec_mix(light, float3(f.r, f.g, f.b), f.hides);
            }
            tau = vec_add(tau, optical);
            sum = vec_add(sum, vec_scale(optical, light));
        }
    }
    vec_store(out, at, float3(tracemist_gathered(tau.x, sum.x), tracemist_gathered(tau.y, sum.y), tracemist_gathered(tau.z, sum.z)));
    vec_store(out, at + 3u, float3(num_exp(0.0f - tau.x), num_exp(0.0f - tau.y), num_exp(0.0f - tau.z)));
}

static float traceskin_chance(ulong salt, uint k) {
    return num_unit(num_hash2(salt, k));
}

template <typename W_, typename O_, typename P_>
far_call static void tracepath_spray(W_ w, O_ o, P_ p, float far, float walked, bool first, uint turn) {
    float before = real_of(p[tracepath_fogDist]);
    if (first) {
        before = real_of(p[tracepath_gone]);
    }
    tracemist_cross(w, o, vec_load(p, tracepath_from), vec_load(p, tracepath_way), far, real_of(p[tracepath_time]), traceskin_chance(tracepath_saltOf(p, 0x391b31u + 7177u * turn), 1u), before + walked, real_of(p[tracepath_fogHides]), p, tracepath_between);
    tracepath_float(p, tracepath_gray(1.0f));
    vec_store(p, tracepath_weight, vec_scale(vec_load(p, tracepath_weight), vec_load(p, tracepath_between + 3u)));
}

static float tracepane_bent(float ci, float eta) {
    float k = 1.0f - eta * eta * (1.0f - ci * ci);
    if (k <= 0.0f) {
        return 0.0f;
    }
    return sqrt(k);
}

static float bsdf_fresnel(float cosine, float eta) {
    float k = 1.0f - eta * eta * (1.0f - cosine * cosine);
    if (k <= 0.0f) {
        return 1.0f;
    }
    float t = sqrt(k);
    float s = (eta * cosine - t) / (eta * cosine + t);
    float p = (eta * t - cosine) / (eta * t + cosine);
    return 0.5f * (s * s + p * p);
}

static float bsdfwide_insideCosine(float mu, float n) {
    return sqrt(num_max(1e-08f, 1.0f - (1.0f - mu * mu) / (n * n)));
}

static float bsdfwide_airy(float a, float b, float cosine, float weight) {
    float a2 = a * a;
    float b2 = b * b;
    float q = a2 * b2;
    float mean = a2 + (1.0f - a2) * (1.0f - a2) * b2 / num_max(1e-08f, 1.0f - q);
    float z = 2.0f * a * b * cosine;
    return num_clamp01(num_mix(mean, (a2 + b2 + z) / num_max(1e-08f, 1.0f + q + z), weight));
}

static float bsdfwide_filmBand(float k, float nm, float spread, float as, float bs, float ap, float bp) {
    float c = num_cos(2.0f * k * nm);
    float sharp = num_exp(-2.0f * k * k * spread);
    return 0.5f * (bsdfwide_airy(as, bs, c, sharp) + bsdfwide_airy(ap, bp, c, sharp));
}

template <typename W_>
far_call static float3 bsdfwide_filmed(W_ w, uint m, float mu, float inner, float nm) {
    float c0 = num_max(1e-05f, num_clamp01(mu));
    if (nm == 0.0f) {
        float r = bsdf_fresnel(c0, 1.0f / inner);
        return float3(r, r, r);
    }
    float nf = real_of(look_word(w, m, material_filmIor));
    float c1 = bsdfwide_insideCosine(c0, nf);
    float c2 = bsdfwide_insideCosine(c0, inner);
    float as = (c0 - nf * c1) / (c0 + nf * c1);
    float bs = (nf * c1 - inner * c2) / (nf * c1 + inner * c2);
    float ap = (nf * c0 - c1) / (nf * c0 + c1);
    float bp = (inner * c1 - nf * c2) / (inner * c1 + nf * c2);
    float sigma = real_of(look_word(w, m, material_filmSigma));
    float r = real_of(look_word(w, m, material_coatRoughness));
    float blur = r * r * (1.0f - c1);
    float spread = sigma * sigma + nm * nm * (0.0016f + blur * blur);
    float k = num_tau() * nf * c1;
    return float3(bsdfwide_filmBand(k / 610.0f, nm, spread, as, bs, ap, bp), bsdfwide_filmBand(k / 550.0f, nm, spread, as, bs, ap, bp), bsdfwide_filmBand(k / 460.0f, nm, spread, as, bs, ap, bp));
}

template <typename W_>
static float bsdfwide_filmBacking(W_ w, uint m, float coated, float coatIndex) {
    float n = real_of(look_word(w, m, material_ior));
    if (coated > 0.0f || n <= 1.0f) {
        return coatIndex;
    }
    return n;
}

template <typename W_>
static float3 bsdfwide_filmOf(W_ w, uint m, float mu) {
    float n = real_of(look_word(w, m, material_coatIor));
    return bsdfwide_filmed(w, m, mu, bsdfwide_filmBacking(w, m, real_of(look_word(w, m, material_clearcoat)), n), real_of(look_word(w, m, material_filmThickness)));
}

template <typename W_>
static float3 tracepane_reflects(W_ w, uint at, float ci, float eta) {
    if (w[at + tracepane_filmAt] != 0u) {
        return bsdfwide_filmOf(w, scene_word(w, 4u) + (w[at + tracepane_filmAt] - 1u) * scene_word(w, 10u), ci);
    }
    float r = bsdf_fresnel(ci, eta);
    return float3(r, r, r);
}

static float3 tracepath_mirror(float3 d, float3 n) {
    float k = -2.0f * vec_dot(d, n);
    return float3(d.x + n.x * k, d.y + n.y * k, d.z + n.z * k);
}

template <typename W_>
static float tracepane_real(W_ w, uint at) {
    return real_of(w[at]);
}

template <typename W_>
static uint tracemap_levels(W_ w, uint at) {
    uint n = w[at + texture_levels];
    if (n < 1u) {
        return 1u;
    }
    return n;
}

static float texture_safeCoord(float x) {
    if (!texture_finite(x)) {
        return 0.0f;
    }
    if (x > texture_coordMax) {
        return texture_coordMax;
    }
    if (x < -texture_coordMax) {
        return -texture_coordMax;
    }
    return x;
}

template <typename BANK_>
static float3 material_mapped(BANK_ bank, uint base, uint map, float u, float v, float point) {
    uint id = (map >> 16u) & material_indexBits;
    if ((id == 0u) || id > bank[base]) {
        return float3(u, v, 0.0f);
    }
    uint head = base + bank[base + id];
    if ((bank[head] != 2u) || (bank[head + 1u] != 1u) || (bank[head + 2u] != 3u)) {
        return float3(u, v, 0.0f);
    }
    float3 p = float3(u, v, point);
    float a = vec_dot(vec_load(bank, head + texture_head), p);
    float b = vec_dot(vec_load(bank, head + texture_head + 3u), p);
    return float3(a, b, 0.0f);
}

static uint texture_half(uint n, uint level) {
    uint m = n >> level;
    if (m == 0u) {
        return 1u;
    }
    return m;
}

static uint texture_wrapIndex(int i, uint n, uint mode) {
    if (n <= 1u) {
        return 0u;
    }
    int size = int(n);
    if (mode == 0u) {
        if (i >= 0 && i < size) {
            return uint(i);
        }
        int r = i % size;
        if (r < 0) {
            return uint(r + size);
        }
        return uint(r);
    }
    if (mode == 1u) {
        if (i <= 0) {
            return 0u;
        }
        if (i >= size) {
            return n - 1u;
        }
        return uint(i);
    }
    int p = size * 2;
    int r = i % p;
    if (r < 0) {
        r = r + p;
    }
    if (r >= size) {
        return uint(p - 1 - r);
    }
    return uint(r);
}

static texture_Tap texture_tap(float u, uint n, uint mode) {
    float f = texture_safeCoord(texture_safeCoord(u) * float(n) - 0.5f);
    float whole = num_floor(f);
    int i = int(whole);
    return texture_Tap{texture_wrapIndex(i, n, mode), texture_wrapIndex(i + 1, n, mode), f - whole};
}

static texture_Rgba texture_mixRgba(texture_Rgba a, texture_Rgba b, float u) {
    return texture_Rgba{a.r + (b.r - a.r) * u, a.g + (b.g - a.g) * u, a.b + (b.b - a.b) * u, a.a + (b.a - a.a) * u};
}

template <typename BANK_>
static texture_Rgba material_texel(BANK_ bank, uint at, uint n) {
    float r = real_of(bank[at]);
    if (n == 1u) {
        return texture_Rgba{r, r, r, 1.0f};
    }
    float g = real_of(bank[at + 1u]);
    if (n == 2u) {
        return texture_Rgba{r, g, 0.0f, 1.0f};
    }
    if (n == 3u) {
        return texture_Rgba{r, g, real_of(bank[at + 2u]), 1.0f};
    }
    return texture_Rgba{r, g, real_of(bank[at + 2u]), real_of(bank[at + 3u])};
}

template <typename BANK_>
far_call static texture_Rgba material_lookLevel(BANK_ bank, uint map, uint head, float u, float v, uint level) {
    uint w = bank[head + texture_width];
    uint h = bank[head + texture_height];
    uint n = bank[head + texture_channels];
    uint at = head + texture_head;
    for (uint i = 0u, i_end = level; i < i_end; i++) {
        at = at + w * h * n;
        w = texture_half(w, 1u);
        h = texture_half(h, 1u);
    }
    uint wrap = (map >> 12u) & 15u;
    texture_Tap x = texture_tap(u, w, wrap % 3u);
    texture_Tap y = texture_tap(v, h, wrap / 3u);
    texture_Rgba p = texture_mixRgba(material_texel(bank, at + (y.a * w + x.a) * n, n), material_texel(bank, at + (y.a * w + x.b) * n, n), x.t);
    texture_Rgba q = texture_mixRgba(material_texel(bank, at + (y.b * w + x.a) * n, n), material_texel(bank, at + (y.b * w + x.b) * n, n), x.t);
    return texture_mixRgba(p, q, y.t);
}

template <typename W_>
far_call static texture_Rgba tracemap_tap(W_ w, uint map, tracemap_Uv q) {
    if (map == 0u) {
        return texture_Rgba{1.0f, 1.0f, 1.0f, 1.0f};
    }
    uint at = tracemap_head(w, map);
    float wide = float(w[at + texture_width]);
    float high = float(w[at + texture_height]);
    uint n = tracemap_levels(w, at);
    float u = texture_safeCoord(q.x);
    float v = texture_safeCoord(q.y);
    float ax = q.ax * wide;
    float ay = q.ay * high;
    float bx = q.bx * wide;
    float by = q.by * high;
    if ((map & material_transformBit) != 0u) {
        float3 point = material_mapped(w, scene_word(w, 11u), map, q.x, q.y, 1.0f);
        float3 da = material_mapped(w, scene_word(w, 11u), map, q.ax, q.ay, 0.0f);
        float3 db = material_mapped(w, scene_word(w, 11u), map, q.bx, q.by, 0.0f);
        u = texture_safeCoord(point.x);
        v = texture_safeCoord(point.y);
        ax = da.x * wide;
        ay = da.y * high;
        bx = db.x * wide;
        by = db.y * high;
    }
    float xx = ax * ax + bx * bx;
    float xy = ax * ay + bx * by;
    float yy = ay * ay + by * by;
    float root = sqrt((xx - yy) * (xx - yy) + 4.0f * xy * xy);
    float large = 0.5f * (xx + yy + root);
    if (!(large < 1e+18f)) {
        return material_lookLevel(w, map, at, u, v, n - 1u);
    }
    if (large <= 1.0f || n < 2u) {
        return material_lookLevel(w, map, at, u, v, 0u);
    }
    float major = sqrt(large);
    float minor = num_max(num_max(1.0f, major / 16.0f), sqrt(num_max(0.0f, 0.5f * (xx + yy - root))));
    float level = num_log2(minor);
    if (level >= float(n - 1u)) {
        return material_lookLevel(w, map, at, u, v, n - 1u);
    }
    uint i = uint(level);
    uint count = uint(num_clamp(num_ceil(major / minor - 0.05f), 1.0f, 16.0f));
    float sx = xy;
    float sy = large - xx;
    if (xx > yy) {
        sx = large - yy;
        sy = xy;
    }
    float k = major / num_max(1e-15f, sqrt(sx * sx + sy * sy));
    sx = sx * k / wide;
    sy = sy * k / high;
    float r = 0.0f;
    float g = 0.0f;
    float b = 0.0f;
    float a = 0.0f;
    for (uint j = 0u, j_end = count; j < j_end; j++) {
        float t = (float(j) + 0.5f) / float(count) - 0.5f;
        texture_Rgba c = material_lookLevel(w, map, at, u + sx * t, v + sy * t, i);
        if (level != float(i)) {
            c = texture_mixRgba(c, material_lookLevel(w, map, at, u + sx * t, v + sy * t, i + 1u), level - float(i));
        }
        r = r + c.r;
        g = g + c.g;
        b = b + c.b;
        a = a + c.a;
    }
    k = 1.0f / float(count);
    return texture_Rgba{r * k, g * k, b * k, a * k};
}

template <typename W_>
static float tracepane_clean(W_ w, uint at, float3 p, float ci, float width) {
    float tau = real_of(w[at + tracepane_dustAt]);
    if (tau <= 0.0f) {
        return 1.0f;
    }
    if (w[at + tracepane_mapAt] != 0u) {
        float3 q = vec_sub(p, vec_load(w, at + tracepane_origin));
        float x = 0.5f + real_of(w[at + tracepane_signAt]) * vec_dot(q, vec_load(w, at + tracepane_dualX));
        float y = 0.5f - vec_dot(q, vec_load(w, at + tracepane_dualY));
        float wide = width / num_max(0.054f, ci);
        tracemap_Uv foot = tracemap_Uv{x, y, wide * vec_length(vec_load(w, at + tracepane_dualX)), 0.0f, 0.0f, wide * vec_length(vec_load(w, at + tracepane_dualY))};
        texture_Rgba c = tracemap_tap(w, w[at + tracepane_mapAt], foot);
        tau = tau * c.r;
    }
    return num_exp(0.0f - tau / num_max(1e-05f, ci));
}

static float3 light_dark() {
    return float3(0.0f, 0.0f, 0.0f);
}

static float light_smooth(float low, float high, float x) {
    if (high == low) {
        if (x < low) {
            return 0.0f;
        }
        return 1.0f;
    }
    float t = num_clamp01((x - low) / (high - low));
    return t * t * (3.0f - 2.0f * t);
}

static float light_door(float half_, float x) {
    if (!(half_ > 0.0f)) {
        return 1.0f;
    }
    return 1.0f - light_smooth(half_ - num_min(0.012f, half_ * 0.1f), half_, num_abs(x));
}

static float light_root(float x) {
    return sqrt(num_max(0.0f, x));
}

template <typename W_>
static texture_Rgba tracemap_tapLevel(W_ w, uint map, float x, float y, float level) {
    if (map == 0u) {
        return texture_Rgba{1.0f, 1.0f, 1.0f, 1.0f};
    }
    uint at = tracemap_head(w, map);
    uint n = tracemap_levels(w, at);
    float u = texture_safeCoord(x);
    float v = texture_safeCoord(y);
    if ((map & material_transformBit) != 0u) {
        float3 t = material_mapped(w, scene_word(w, 11u), map, x, y, 1.0f);
        u = texture_safeCoord(t.x);
        v = texture_safeCoord(t.y);
    }
    float k = num_clamp(level, 0.0f, float(n - 1u));
    uint i = uint(k);
    texture_Rgba a = material_lookLevel(w, map, at, u, v, i);
    if ((k == float(i)) || i + 1u >= n) {
        return a;
    }
    return texture_mixRgba(a, material_lookLevel(w, map, at, u, v, i + 1u), k - float(i));
}

template <typename W_>
static float light_mapAlong(W_ w, uint map, float x, float y) {
    texture_Rgba c = tracemap_tapLevel(w, map, x, y, 0.0f);
    return c.r;
}

template <typename W_>
far_call static float3 lightstar_face(W_ w, uint r, float3 n, float3 way) {
    float3 power = vec_load(w, r + lightstar_powerAt);
    float share = real_of(lamp_word(w, r, lightstar_churnAt));
    if (share <= 0.0f) {
        return power;
    }
    float mu = num_clamp01(vec_dot(n, way));
    float t = real_of(lamp_word(w, r, lightstar_timeAt));
    float dim = 1.0f - mu;
    float3 middle = float3(1.0f - 0.43f * dim, 1.0f - 0.61f * dim, 1.0f - 0.78f * dim);
    float3 edge = float3(num_mix(0.46f, 1.0f, lightstar_smooth(0.04f, 0.39f, mu)), num_mix(0.087f, 1.0f, lightstar_smooth(0.153f, 0.53f, mu)), num_mix(0.014f, 1.0f, lightstar_smooth(0.198f, 0.625f, mu)));
    float3 p = lightstar_turned(n, t);
    float cells = lightstar_noise(lightstar_at(p, 415.0f, 0.061f * t)) - 0.5f;
    float3 flux = vec_mul(vec_scale(middle, edge), 1.0f + (0.39f - 0.27f * mu) * cells);
    float active = real_of(lamp_word(w, r, lightstar_activityAt));
    if (active > 0.0f) {
        float eddy = lightstar_noise(lightstar_at(p, 31.0f, 0.047f * t));
        float pores = lightstar_noise(lightstar_at(p, 128.0f, 0.73f * eddy - 0.11f * t));
        float convection = 0.5f * pores + 0.28f * eddy + 0.22f * cells;
        float lane = lightstar_bell((pores - 0.48f - 0.13f * cells) * 13.0f);
        float h = num_clamp01(mu + (0.34f * (convection - 0.39f) - 0.034f * lane) * dim);
        float3 rim = float3(num_mix(0.176f, 1.0f, lightstar_smooth(0.01f, 0.49f, h)), num_mix(0.043f, 1.0f, lightstar_smooth(0.086f, 0.71f, h)), num_mix(0.0032f, 1.0f, lightstar_smooth(0.24f, 0.89f, h)));
        flux = lightstar_mixed(flux, vec_mul(vec_scale(middle, rim), 1.0f + (0.45f - 0.36f * mu) * cells - 0.13f * lane), active);
    }
    return vec_scale(power, lightstar_mixed(float3(1.0f, 1.0f, 1.0f), flux, share));
}

template <typename W_>
far_call static float3 light_emitted(W_ w, uint id, float3 p, float3 way) {
    uint at = light_recordOf(w, id);
    float3 power = vec_load(w, at + light_powerAt);
    uint kind = lamp_word(w, at, light_kindAt);
    if ((kind == 1u) || (kind == 0u)) {
        if ((lamp_word(w, at, light_frontAt) != 0u) && vec_dot(vec_load(w, at + light_axisAt), way) <= 0.0f) {
            return light_dark();
        }
        return power;
    }
    if (kind == 4u) {
        float z = vec_dot(vec_load(w, at + light_axisAt), way);
        float outer = real_of(lamp_word(w, at, light_outerAt));
        if (z <= outer) {
            return light_dark();
        }
        float k = light_smooth(outer, real_of(lamp_word(w, at, light_innerAt)), z);
        float x = vec_dot(vec_load(w, at + light_uAt), way) / (z * num_max(1e-30f, real_of(lamp_word(w, at, light_wideAt))));
        float y = vec_dot(vec_load(w, at + light_vAt), way) / (z * num_max(1e-30f, real_of(lamp_word(w, at, light_highAt))));
        k = k * light_door(real_of(lamp_word(w, at, light_doorUAt)), x) * light_door(real_of(lamp_word(w, at, light_doorVAt)), y);
        if ((lamp_word(w, at, light_mapAt) != 0u) && k > 0.0f) {
            float half_ = 0.5f * outer / light_root(1.0f - outer * outer);
            k = k * light_mapAlong(w, lamp_word(w, at, light_mapAt), 0.5f + x * half_, 0.5f - y * half_);
        }
        return vec_mul(power, k);
    }
    if (kind == 7u) {
        return lightstar_face(w, at, vec_unit(vec_sub(p, vec_load(w, at + light_centerAt))), way);
    }
    if ((kind == 2u) || (kind == 3u)) {
        float3 to = vec_sub(p, vec_load(w, at + light_centerAt));
        float a = num_cos(num_pi() * vec_dot(to, vec_load(w, at + light_dualUAt)));
        float b = num_cos(num_pi() * vec_dot(to, vec_load(w, at + light_dualVAt)));
        return vec_mul(power, a * a * b * b);
    }
    return power;
}

template <typename W_, typename T_>
static bool light_hides(W_ w, T_ t, float3 o, float3 d, float limit) {
    if (t[light_tableMeetCount] == 0u) {
        return false;
    }
    light_Met m = light_nearest(w, t, o, d, limit, worldwide_shadow);
    return m.found;
}

static traceveil_Veil traceveil_dark() {
    return traceveil_Veil{0.0f, 0.0f, 0.0f, false};
}

template <typename W_>
static float tracevolume_share(W_ w, uint look, uint k, float x) {
    return (x - real_of(w[look + material_volumeCenter + k])) / (2.0f * real_of(w[look + material_volumeHalf + k])) + 0.5f;
}

template <typename D_, typename W_, typename T_>
static void tracevolume_begin(D_ d, W_ w, T_ t, uint object, uint look, float time, float3 o, float3 way, float far, uint steps, float scale, float rates, ulong k) {
    worldcast_Ray r = worldcast_inward(w, object, o, way, time);
    vec_store(d, tracevolume_origin, float3(r.ox, r.oy, r.oz));
    vec_store(d, tracevolume_heading, float3(r.dx, r.dy, r.dz));
    uint from = tracevolume_grid(w, look);
    d[tracevolume_field] = from;
    d[tracevolume_table] = t[t[tracevolume_bricksAt] + (look - scene_word(w, 4u)) / scene_word(w, 10u)];
    d[tracevolume_budget] = word_of(0.25f * float(steps) / num_max(far, 0.0001f));
    d[tracevolume_reach] = word_of(far);
    d[tracevolume_now] = 0u;
    d[tracevolume_end] = 0u;
    d[tracevolume_rate] = 0u;
    d[tracevolume_floorRate] = 0u;
    d[tracevolume_glows] = 0u;
    d[tracevolume_scatterScale] = word_of(scale);
    d[tracevolume_rateScale] = word_of(rates);
    set_word64(d, tracevolume_key, 40u, k);
    for (uint a = 0u; a < 3u; a++) {
        float size = float(w[from + a]) * 0.125f;
        float half_ = real_of(w[look + material_volumeHalf + a]);
        float at = tracevolume_share(w, look, a, real_of(d[tracevolume_origin + a])) * size;
        float slope = real_of(d[tracevolume_heading + a]) * size * 0.5f / half_;
        uint top = (w[from + a] - 1u) / 8u;
        uint c = uint(num_clamp(at, 0.0f, float(top)));
        d[tracevolume_cell + a] = c;
        d[tracevolume_last + a] = 0u;
        d[tracevolume_stride + a] = 0u;
        float face = float(c);
        if (slope > 0.0f) {
            d[tracevolume_last + a] = top;
            d[tracevolume_stride + a] = 1u;
            face = face + 1.0f;
        }
        d[tracevolume_next + a] = word_of(tracevolume_endless);
        d[tracevolume_delta + a] = word_of(1.0f);
        if (slope != 0.0f) {
            d[tracevolume_delta + a] = word_of(num_abs(1.0f / slope));
            if (c != d[tracevolume_last + a]) {
                d[tracevolume_next + a] = word_of(num_max((face - at) / slope, 0.0f));
            }
        }
    }
}

static float tracevolume_largest(float a, float b, float c) {
    return num_max(a, num_max(b, c));
}

template <typename D_, typename W_, typename T_>
far_call static bool tracevolume_advance(D_ d, W_ w, T_ t, uint look) {
    set_word64(d, tracevolume_key, 40u, num_hash(word64(d, tracevolume_key, 40u) + 0x9E3779B97F4A7C15ul));
    float tau = 0.0f - num_log(1.0f - num_unit(word64(d, tracevolume_key, 40u)) * 0.9999999999f);
    float far = real_of(d[tracevolume_reach]);
    while (tau >= (real_of(d[tracevolume_end]) - real_of(d[tracevolume_now])) * real_of(d[tracevolume_rate])) {
        if (real_of(d[tracevolume_end]) >= far) {
            return false;
        }
        tau = num_max(0.0f, tau - (real_of(d[tracevolume_end]) - real_of(d[tracevolume_now])) * real_of(d[tracevolume_rate]));
        d[tracevolume_now] = d[tracevolume_end];
        uint b = d[tracevolume_table];
        uint at = b + 3u + ((d[tracevolume_cell + 2u] * t[b + 1u] + d[tracevolume_cell + 1u]) * t[b] + d[tracevolume_cell]) * 4u;
        float dense = num_clamp01(real_of(t[at + 3u]));
        float scatter = num_max(0.0f, real_of(t[at])) * dense * real_of(look_word(w, look, material_volumeScatter)) * real_of(d[tracevolume_scatterScale]);
        float k = num_max(0.0f, real_of(t[at + 1u])) * dense;
        float absorb = tracevolume_largest(real_of(look_word(w, look, material_volumeAbsorbBase)) + k * real_of(look_word(w, look, material_volumeAbsorb)), real_of(w[look + material_volumeAbsorbBase + 1u]) + k * real_of(w[look + material_volumeAbsorb + 1u]), real_of(w[look + material_volumeAbsorbBase + 2u]) + k * real_of(w[look + material_volumeAbsorb + 2u]));
        float bound = scatter + absorb;
        float x = num_max(1.002f * bound, num_min(real_of(d[tracevolume_rateScale]) * bound, real_of(d[tracevolume_budget])));
        if ((d[tracevolume_glows] != 0u) && real_of(t[at + 2u]) * dense > 0.0f) {
            x = num_max(x, real_of(d[tracevolume_budget]));
        }
        if (x > 0.0f) {
            x = num_max(num_min(x, num_max(real_of(look_word(w, look, material_majorant)), 1e-06f)), 1.0001f * bound);
            if (scatter > 0.0f) {
                x = num_max(x, real_of(d[tracevolume_floorRate]));
            }
        }
        d[tracevolume_rate] = word_of(x);
        float edge = num_min(num_min(real_of(d[tracevolume_next]), num_min(real_of(d[tracevolume_next + 1u]), real_of(d[tracevolume_next + 2u]))), far);
        d[tracevolume_end] = word_of(edge);
        for (uint a = 0u; a < 3u; a++) {
            if (real_of(d[tracevolume_next + a]) <= edge) {
                if (d[tracevolume_stride + a] == 1u) {
                    d[tracevolume_cell + a] = d[tracevolume_cell + a] + 1u;
                } else {
                    d[tracevolume_cell + a] = d[tracevolume_cell + a] - 1u;
                }
                if (d[tracevolume_cell + a] == d[tracevolume_last + a]) {
                    d[tracevolume_next + a] = word_of(tracevolume_endless);
                } else {
                    d[tracevolume_next + a] = word_of(real_of(d[tracevolume_next + a]) + real_of(d[tracevolume_delta + a]));
                }
            }
        }
    }
    float x = real_of(d[tracevolume_rate]);
    if (!(x > 0.0f)) {
        return false;
    }
    x = num_min(real_of(d[tracevolume_end]), real_of(d[tracevolume_now]) + tau / x);
    d[tracevolume_now] = word_of(x);
    return x < far;
}

static float texture_finiteOr(float x, float other) {
    if (texture_finite(x)) {
        return x;
    }
    return other;
}

static texture_Tap materialvolume_axis(float x, uint n) {
    float top = float(n - 1u);
    float g = texture_finiteOr(x, 0.0f) * float(n) - 0.5f;
    if (!(g > 0.0f)) {
        g = 0.0f;
    }
    if (g > top) {
        g = top;
    }
    uint i = uint(g);
    uint j = i + 1u;
    if (j == n) {
        j = i;
    }
    return texture_Tap{i, j, g - float(i)};
}

template <typename V_>
static texture_Rgba materialvolume_read(V_ v, uint from, uint x, uint y, uint z) {
    uint at = from + materialvolume_head + ((z * v[from + 1u] + y) * v[from] + x) * 4u;
    return texture_Rgba{real_of(v[at]), real_of(v[at + 1u]), real_of(v[at + 2u]), real_of(v[at + 3u])};
}

template <typename V_>
static texture_Rgba materialvolume_sampleAt(V_ v, uint from, float u, float w, float d) {
    texture_Tap x = materialvolume_axis(u, v[from]);
    texture_Tap y = materialvolume_axis(w, v[from + 1u]);
    texture_Tap z = materialvolume_axis(d, v[from + 2u]);
    texture_Rgba a = texture_mixRgba(materialvolume_read(v, from, x.a, y.a, z.a), materialvolume_read(v, from, x.b, y.a, z.a), x.t);
    texture_Rgba b = texture_mixRgba(materialvolume_read(v, from, x.a, y.b, z.a), materialvolume_read(v, from, x.b, y.b, z.a), x.t);
    texture_Rgba c = texture_mixRgba(materialvolume_read(v, from, x.a, y.a, z.b), materialvolume_read(v, from, x.b, y.a, z.b), x.t);
    texture_Rgba e = texture_mixRgba(materialvolume_read(v, from, x.a, y.b, z.b), materialvolume_read(v, from, x.b, y.b, z.b), x.t);
    return texture_mixRgba(texture_mixRgba(a, b, y.t), texture_mixRgba(c, e, y.t), z.t);
}

template <typename W_>
far_call static materialvolume_Local tracevolume_sampleAt(W_ w, uint from, uint look, float3 p) {
    texture_Rgba c = materialvolume_sampleAt(w, from, tracevolume_share(w, look, 0u, p.x), tracevolume_share(w, look, 1u, p.y), tracevolume_share(w, look, 2u, p.z));
    float dense = num_clamp01(c.a);
    float k = num_max(c.g, 0.0f) * dense;
    float e = num_max(c.b, 0.0f) * dense * real_of(look_word(w, look, material_volumeEmit));
    uint a = look + material_volumeAbsorbBase;
    uint b = look + material_volumeAbsorb;
    uint g = look + material_volumeEmitColor;
    return materialvolume_Local{num_max(c.r, 0.0f) * dense * real_of(look_word(w, look, material_volumeScatter)), real_of(w[a]) + real_of(w[b]) * k, real_of(w[a + 1u]) + real_of(w[b + 1u]) * k, real_of(w[a + 2u]) + real_of(w[b + 2u]) * k, real_of(w[g]) * e, real_of(w[g + 1u]) * e, real_of(w[g + 2u]) * e};
}

template <typename D_, typename W_>
static materialvolume_Local tracevolume_here(D_ d, W_ w, uint look) {
    float k = real_of(d[tracevolume_now]);
    return tracevolume_sampleAt(w, d[tracevolume_field], look, float3(real_of(d[tracevolume_origin]) + real_of(d[tracevolume_heading]) * k, real_of(d[tracevolume_origin + 1u]) + real_of(d[tracevolume_heading + 1u]) * k, real_of(d[tracevolume_origin + 2u]) + real_of(d[tracevolume_heading + 2u]) * k));
}

template <typename W_, typename T_>
far_call static float3 tracevolume_left(W_ w, T_ t, uint object, uint look, float time, float3 o, float3 way, float far, ulong seed, float scale, float rates, float roulette) {
    float r = 1.0f;
    float g = 1.0f;
    float b = 1.0f;
    if (!(far > 0.0f)) {
        return float3(r, g, b);
    }
    uint steps = look_word(w, look, material_volumeSteps);
    if ((look_word(w, look, material_volumeLit) == 0u) && steps > 256u) {
        steps = 256u;
    }
    uint d[tracevolume_walkSize] = {};
    tracevolume_begin(d, w, t, object, look, time, o, way, far, steps, scale, rates, seed);
    uint i = 0u;
    while (i < steps) {
        i = i + 1u;
        if (tracevolume_advance(d, w, t, look)) {
            materialvolume_Local c = tracevolume_here(d, w, look);
            float k = 1.0f / real_of(d[tracevolume_rate]);
            float s = c.scatter * scale;
            r = r * num_max(0.0f, 1.0f - (s + c.absorbR) * k);
            g = g * num_max(0.0f, 1.0f - (s + c.absorbG) * k);
            b = b * num_max(0.0f, 1.0f - (s + c.absorbB) * k);
            float best = tracevolume_largest(r, g, b);
            if (best <= 0.0f) {
                return float3(0.0f, 0.0f, 0.0f);
            }
            if (best < roulette) {
                set_word64(d, tracevolume_key, 40u, num_hash(word64(d, tracevolume_key, 40u) + 0x6a09e667u));
                if (uint(word64(d, tracevolume_key, 40u) & 3u) != 0u) {
                    return float3(0.0f, 0.0f, 0.0f);
                }
                r = r * 4.0f;
                g = g * 4.0f;
                b = b * 4.0f;
            }
        } else {
            i = steps;
        }
    }
    return float3(r, g, b);
}

template <typename W_>
static float3 tracevolume_beer(W_ w, uint look, float far) {
    float3 a = vec_load(w, look + material_sigmaA);
    if (a.x + a.y + a.z <= 0.0f) {
        return float3(1.0f, 1.0f, 1.0f);
    }
    return float3(num_exp(0.0f - a.x * far), num_exp(0.0f - a.y * far), num_exp(0.0f - a.z * far));
}

template <typename W_, typename T_>
static float3 tracevolume_stretch(W_ w, T_ t, uint object, uint look, float time, float3 o, float3 way, float far, ulong seed) {
    if (!(far > 0.0f)) {
        return float3(1.0f, 1.0f, 1.0f);
    }
    if (look_word(w, look, material_volume) != 0u) {
        return tracevolume_left(w, t, object, look, time, o, way, far, seed, 1.0f, 8.0f, 0.025f);
    }
    return tracevolume_beer(w, look, far);
}

template <typename W_, typename T_>
static float3 traceveil_part(W_ w, T_ t, uint object, uint look, float time, float3 at, float3 d, float far, ulong salt, traceveil_Event e) {
    if ((e.from == object + 1u) && (look_word(w, look, material_volume) != 0u)) {
        return tracevolume_left(w, t, object, look, time, at, d, far, salt, e.scale, e.rates, 0.05f);
    }
    return tracevolume_stretch(w, t, object, look, time, at, d, far, salt);
}

template <typename Q_>
static uint tracestack_top(Q_ q, uint at) {
    if (q[at] == 0u) {
        return tracestack_none;
    }
    return q[at + tracestack_ids + q[at] - 1u];
}

template <typename Q_>
static uint tracestack_lookAt(Q_ q, uint at) {
    if (q[at] == 0u) {
        return tracestack_none;
    }
    return q[at + tracestack_looks + q[at] - 1u];
}

static ulong tracevolume_salt(float3 p, ulong seed) {
    return num_hash(num_hash2(word_of(p.x), word_of(p.y)) ^ num_hash2(word_of(p.z), seed));
}

template <typename W_>
static float traceveil_real(W_ w, uint at) {
    return real_of(w[at]);
}

static float traceveil_pass(float r, float t) {
    return (1.0f - r) * (1.0f - r) * t / num_max(1.0f - r * r * t * t, 1e-06f);
}

template <typename W_>
static float3 traceveil_wall(W_ w, uint look, uint object, float3 d, float time) {
    float3 n = vec_unit(vec_cross(worldcast_poseAxis(w, object, 0u, time), worldcast_poseAxis(w, object, 1u, time)));
    float ci = num_clamp01(num_abs(vec_dot(d, n)));
    float eta = 1.0f / real_of(look_word(w, look, material_ior));
    float f = bsdf_fresnel(ci, eta);
    float3 r = float3(f, f, f);
    if (real_of(look_word(w, look, material_filmThickness)) > 0.0f) {
        r = bsdfwide_filmOf(w, look, ci);
    }
    float ct = sqrt(num_max(1e-12f, 1.0f - (1.0f - ci * ci) * eta * eta));
    float3 b = tracevolume_beer(w, look, real_of(w[scene_word(w, 14u) + object * worldwide_objectSize + worldwide_objectShell]) / ct);
    return float3(sqrt(traceveil_pass(r.x, b.x)), sqrt(traceveil_pass(r.y, b.y)), sqrt(traceveil_pass(r.z, b.z)));
}

template <typename Q_>
static void tracestack_leave(Q_ q, uint at, uint id) {
    uint i = q[at];
    while (i > 0u) {
        i = i - 1u;
        if (q[at + tracestack_ids + i] == id) {
            for (uint j = i, j_end = q[at] - 1u; j < j_end; j++) {
                tracestack_shift(q, at, j, j + 1u);
            }
            q[at] = q[at] - 1u;
            return;
        }
    }
}

template <typename Q_>
far_call static void tracestack_cross(Q_ q, uint at, uint id, uint rank, uint look, bool entering) {
    if (entering) {
        tracestack_enter(q, at, id, rank, look);
    } else {
        tracestack_leave(q, at, id);
    }
}

template <typename W_, typename T_>
static bool tracevolume_within(W_ w, T_ t, uint at, float3 p, float time) {
    worldcast_Ray r = worldcast_inward(w, t[at], p, float3(0.0f, 0.0f, 1.0f), time);
    return ((((r.ox > real_of(t[at + 2u]) && r.oy > real_of(t[at + 3u])) && r.oz > real_of(t[at + 4u])) && r.ox < real_of(t[at + 5u])) && r.oy < real_of(t[at + 6u])) && r.oz < real_of(t[at + 7u]);
}

template <typename W_, typename T_, typename Q_>
static void tracevolume_crossOthers(W_ w, T_ t, Q_ q, uint from, uint object, float3 p, float3 g, uint mask, float time) {
    if (t[tracevolume_hullCountAt] < 2u) {
        return;
    }
    float3 e = vec_mul(g, tracevolume_gap(p));
    for (uint i = 0u, i_end = t[tracevolume_hullCountAt]; i < i_end; i++) {
        uint at = t[tracevolume_hullsAt] + i * tracevolume_hullSize;
        if ((t[at] == object) || ((w[scene_word(w, 14u) + t[at] * worldwide_objectSize + worldwide_objectMask] & mask) == 0u)) {
            continue;
        }
        bool was = tracevolume_within(w, t, at, vec_add(p, e), time);
        if (was != tracevolume_within(w, t, at, vec_sub(p, e), time)) {
            tracestack_cross(q, from, t[at], tracestack_rankOf(w, t[at + 1u]), t[at + 1u], !was);
        }
    }
}

template <typename W_>
static bool tracestack_solid(W_ w, uint look) {
    float ior = real_of(look_word(w, look, material_ior));
    return ior > 1.0f || ((look_word(w, look, material_priority) > 0u && (ior == 1.0f)) && (real_of(look_word(w, look, material_thinThickness)) == 0.0f));
}

template <typename W_>
static float3 traceveil_sheet(W_ w, uint look) {
    float ior = real_of(look_word(w, look, material_ior));
    float f = (ior - 1.0f) / (ior + 1.0f);
    float3 r = float3(f * f, f * f, f * f);
    if (real_of(look_word(w, look, material_filmThickness)) > 0.0f) {
        r = bsdfwide_filmOf(w, look, 1.0f);
    }
    float k = num_clamp01(real_of(look_word(w, look, material_specularWeight)));
    float3 t = tracevolume_beer(w, look, real_of(look_word(w, look, material_thinThickness)));
    return float3(traceveil_pass(r.x * k, t.x), traceveil_pass(r.y * k, t.y), traceveil_pass(r.z * k, t.z));
}

template <typename Q_>
static bool tracestack_hidden(Q_ q, uint at, uint id, uint rank, bool entering) {
    uint n = q[at];
    if (n == 0u) {
        return false;
    }
    if (entering) {
        return rank < q[at + tracestack_ranks + n - 1u];
    }
    return q[at + tracestack_ids + n - 1u] != id;
}

template <typename W_>
static float tracestack_indexOf(W_ w, uint look, float lambda) {
    float k = real_of(look_word(w, look, material_dispersion));
    float ior = real_of(look_word(w, look, material_ior));
    if (k > 0.0f && lambda > 0.0f) {
        return ior + k * (1.0f / (lambda * lambda) - 2.896252527269955f);
    }
    return ior;
}

template <typename W_, typename Q_>
static float tracestack_eta(W_ w, Q_ q, uint at, uint id, uint rank, float ior, bool entering, float lambda) {
    uint n = q[at];
    if (entering) {
        if (n == 0u) {
            return 1.0f / ior;
        }
        if (rank < q[at + tracestack_ranks + n - 1u]) {
            return 1.0f;
        }
        float from = tracestack_indexOf(w, q[at + tracestack_looks + n - 1u], lambda);
        if (from == ior) {
            return 1.0f;
        }
        return from / ior;
    }
    uint i = n;
    while (i > 0u && (q[at + tracestack_ids + i - 1u] != id)) {
        i = i - 1u;
    }
    uint outer = tracestack_none;
    if (i == 0u) {
        if (n > 0u) {
            outer = n - 1u;
        }
    } else if (i == n) {
        if (n >= 2u) {
            outer = n - 2u;
        }
    } else {
        outer = n - 1u;
    }
    if (outer == tracestack_none) {
        return ior;
    }
    if ((n > 0u && (outer == n - 1u)) && (q[at + tracestack_ids + n - 1u] != id)) {
        return 1.0f;
    }
    float to = tracestack_indexOf(w, q[at + tracestack_looks + outer], lambda);
    if (ior == to) {
        return 1.0f;
    }
    return ior / to;
}

template <typename S_>
static void tracesurface_put(S_ s, uint at, float x) {
    s[at] = word_of(x);
}

template <typename S_, typename W_, typename VIEW_>
static void tracesurface_begin(S_ s, W_ w, uint m, worldcast_Hit h, VIEW_ view) {
    s[bsdfwide_look] = m;
    s[bsdfwide_object] = h.object;
    s[bsdfwide_triangle] = h.triangle;
    vec_store(s, bsdfwide_base, vec_load(w, m + material_albedo));
    vec_store(s, bsdfwide_emission, vec_load(w, m + material_emission));
    s[bsdfwide_rough] = look_word(w, m, material_roughness);
    s[bsdfwide_coatRough] = look_word(w, m, material_coatRoughness);
    s[bsdfwide_coatWiden] = 0u;
    s[bsdfwide_cached] = 0u;
    s[bsdfwide_metal] = look_word(w, m, material_metallic);
    s[bsdfwide_water] = 0u;
    tracesurface_put(s, bsdfwide_ao, 1.0f);
    s[bsdfwide_footprint] = view[tracesurface_pixel];
    tracesurface_put(s, bsdfwide_tissue, 1.0f);
    s[bsdfwide_tissue + 1u] = 0u;
    s[bsdfwide_strand] = 0u;
    s[bsdfwide_strand + 1u] = 0u;
    s[bsdfwide_weft] = 0u;
    s[bsdfwide_weftShare] = 0u;
    s[bsdfwide_weftRough] = look_word(w, m, material_roughness);
    vec_store(s, bsdfwide_swatch, float3(1.0f, 1.0f, 1.0f));
    s[bsdfwide_coat] = look_word(w, m, material_clearcoat);
    s[bsdfwide_bed] = 0u;
    for (uint i = 0u; i < 14u; i++) {
        s[bsdfwide_spot + i] = 0u;
    }
}

template <typename W_>
far_call static float3 worldcast_outward(W_ w, uint object, float3 p, float time) {
    float3 x = worldcast_poseAxis(w, object, 0u, time);
    float3 y = worldcast_poseAxis(w, object, 1u, time);
    float3 z = worldcast_poseAxis(w, object, 2u, time);
    float3 o = worldcast_poseAxis(w, object, 3u, time);
    return float3(x.x * p.x + y.x * p.y + z.x * p.z + o.x, x.y * p.x + y.y * p.y + z.y * p.z + o.y, x.z * p.x + y.z * p.y + z.z * p.z + o.z);
}

template <typename S_>
static void tracesurface_tintBase(S_ s, float3 c) {
    vec_store(s, bsdfwide_base, vec_scale(vec_load(s, bsdfwide_base), c));
}

static float3 tracesurface_spin(float3 q, float k, float3 v) {
    float3 t = vec_mul(vec_cross(q, v), 2.0f);
    return vec_add(v, vec_add(vec_mul(t, k), vec_cross(q, t)));
}

static float3 tracesurface_across(float3 n) {
    if (num_abs(n.y) < 0.99f) {
        return vec_unit(float3(n.z, 0.0f, 0.0f - n.x));
    }
    return vec_unit(float3(0.0f, n.z, 0.0f - n.y));
}

template <typename S_>
static void tracesurface_frameAt(S_ s, uint at, float3 n, float3 t, float3 b) {
    float3 x = vec_sub(t, vec_mul(n, vec_dot(n, t)));
    if (vec_dot(x, x) > 1e-16f) {
        x = vec_unit(x);
    } else {
        x = tracesurface_across(n);
    }
    float3 y = vec_cross(n, x);
    if (vec_dot(y, b) < 0.0f) {
        y = tracesurface_negate(y);
    }
    vec_store(s, at, x);
    vec_store(s, at + 3u, y);
    vec_store(s, at + 6u, n);
}

template <typename S_, typename VIEW_>
static tracemap_Uv tracesurface_spread(S_ s, VIEW_ view, float k, float size) {
    float3 a = vec_load(s, tracesurface_edgeA);
    float3 b = vec_load(s, tracesurface_edgeB);
    float3 d = vec_load(s, tracesurface_wayAt);
    float3 x = vec_cross(b, d);
    float3 y = vec_cross(d, a);
    float det = vec_dot(a, x);
    float u = real_of(s[tracesurface_uv0]) * k;
    float v = 1.0f - real_of(s[tracesurface_uv0 + 1u]) * k;
    if (num_abs(det) <= 1e-24f) {
        return tracemap_Uv{u, v, 0.0f, 0.0f, 0.0f, 0.0f};
    }
    float q = k * size / det;
    float3 r = vec_load(view, tracesurface_right);
    float ar = vec_dot(x, r);
    float br = vec_dot(y, r);
    r = vec_load(view, tracesurface_up);
    float au = vec_dot(x, r);
    float bu = vec_dot(y, r);
    float ua = real_of(s[tracesurface_uvA]);
    float va = real_of(s[tracesurface_uvA + 1u]);
    float ub = real_of(s[tracesurface_uvB]);
    float vb = real_of(s[tracesurface_uvB + 1u]);
    return tracemap_Uv{u, v, q * (ua * ar + ub * br), 0.0f - q * (va * ar + vb * br), q * (ua * au + ub * bu), 0.0f - q * (va * au + vb * bu)};
}

template <typename S_>
static void tracemap_setUv(S_ s, uint at, tracemap_Uv q) {
    s[at] = word_of(q.x);
    s[at + 1u] = word_of(q.y);
    s[at + 2u] = word_of(q.ax);
    s[at + 3u] = word_of(q.ay);
    s[at + 4u] = word_of(q.bx);
    s[at + 5u] = word_of(q.by);
}

static float tracemap_channel(uint m, texture_Rgba c) {
    uint k = (m >> 16u) & 3u;
    if (k == 0u) {
        return c.r;
    }
    if (k == 1u) {
        return c.g;
    }
    if (k == 2u) {
        return c.b;
    }
    return c.a;
}

static float3 material_axes(float3 n) {
    float x = n.x * n.x * n.x * n.x;
    float y = n.y * n.y * n.y * n.y;
    float z = n.z * n.z * n.z * n.z;
    float sum = x + y + z;
    if (!(sum > 1e-12f)) {
        return float3(0.0f, 0.0f, 1.0f);
    }
    return float3(x / sum, y / sum, z / sum);
}

static float tracemap_lod(float footprint) {
    if (!(footprint > 1.0f)) {
        return 0.0f;
    }
    return num_log2(num_min(footprint, 1000000000.0f));
}

template <typename W_>
static float tracemap_longer(W_ w, uint map) {
    uint at = tracemap_head(w, map);
    if (w[at + texture_width] > w[at + texture_height]) {
        return float(w[at + texture_width]);
    }
    return float(w[at + texture_height]);
}

static texture_Rgba material_plus(texture_Rgba a, texture_Rgba b, float k) {
    return texture_Rgba{a.r + b.r * k, a.g + b.g * k, a.b + b.b * k, a.a + b.a * k};
}

template <typename W_>
static texture_Rgba tracemap_image(W_ w, uint map, float a, float b, float scale, float level) {
    return tracemap_tapLevel(w, map, a * scale, 1.0f - b * scale, level);
}

template <typename S_>
static tracemap_Uv tracemap_uvAt(S_ s, uint at) {
    return tracemap_Uv{real_of(s[at]), real_of(s[at + 1u]), real_of(s[at + 2u]), real_of(s[at + 3u]), real_of(s[at + 4u]), real_of(s[at + 5u])};
}

template <typename W_, typename S_>
far_call static texture_Rgba tracemap_mask(W_ w, uint m, S_ s, uint at) {
    texture_Rgba c = texture_Rgba{0.0f, 0.0f, 0.0f, 0.0f};
    float k = real_of(s[at + tracemap_spotScale]);
    if ((m & material_triplanarBit) != 0u) {
        float3 p = vec_load(s, at + tracemap_spotPoint);
        float3 a = material_axes(vec_load(s, at + tracemap_spotNormal));
        float level = tracemap_lod(real_of(s[at + tracemap_spotPitch]) * num_abs(k) * tracemap_longer(w, m));
        if (a.x > 0.0001f) {
            c = material_plus(c, tracemap_image(w, m, p.z, p.y, k, level), a.x);
        }
        if (a.y > 0.0001f) {
            c = material_plus(c, tracemap_image(w, m, p.x, p.z, k, level), a.y);
        }
        if (a.z > 0.0001f) {
            c = material_plus(c, tracemap_image(w, m, p.x, p.y, k, level), a.z);
        }
    } else {
        tracemap_Uv q = tracemap_uvAt(s, at);
        if ((((m & material_meshUvBit) != 0u) && (k != 1.0f)) && num_abs(k) > 1e-12f) {
            q = tracemap_Uv{q.x / k, (q.y - 1.0f) / k + 1.0f, q.ax / k, q.ay / k, q.bx / k, q.by / k};
        }
        c = tracemap_tap(w, m, q);
    }
    if ((m & material_invertBit) != 0u) {
        return texture_Rgba{1.0f - c.r, 1.0f - c.g, 1.0f - c.b, 1.0f - c.a};
    }
    return c;
}

template <typename W_, typename S_>
static float tracemap_value(W_ w, uint m, float base, S_ s, uint at) {
    if (m == 0u) {
        return base;
    }
    float x = tracemap_channel(m, tracemap_mask(w, m, s, at));
    if ((m & material_replaceBit) != 0u) {
        return x;
    }
    return base * x;
}

template <typename W_, typename S_>
static float tracesurface_masked(W_ w, S_ s, uint m, uint at, uint mask) {
    return tracemap_value(w, w[m + mask], real_of(w[m + at]), s, bsdfwide_spot);
}

template <typename S_>
static float3 bsdfwide_into(S_ s, uint at, float3 d) {
    return float3(real_of(s[at]) * d.x + real_of(s[at + 1u]) * d.y + real_of(s[at + 2u]) * d.z, real_of(s[at + 3u]) * d.x + real_of(s[at + 4u]) * d.y + real_of(s[at + 5u]) * d.z, real_of(s[at + 6u]) * d.x + real_of(s[at + 7u]) * d.y + real_of(s[at + 8u]) * d.z);
}

static float tracegrain_smooth(float a, float b, float x) {
    float t = num_clamp01((x - a) / (b - a));
    return t * t * (3.0f - 2.0f * t);
}

template <typename W_>
static float tracesurface_heightAt(W_ w, uint map, float x, float y, float level) {
    texture_Rgba c = tracemap_tapLevel(w, map, x, y, level);
    return num_clamp01(c.r);
}

template <typename W_, typename S_>
static tracemap_Uv tracesurface_parallax(W_ w, S_ s, uint map, float height, tracemap_Uv q, float scale) {
    float ua = real_of(s[tracesurface_uvA]);
    float va = real_of(s[tracesurface_uvA + 1u]);
    float ub = real_of(s[tracesurface_uvB]);
    float vb = real_of(s[tracesurface_uvB + 1u]);
    float det = ua * vb - va * ub;
    if (num_abs(det) <= 1e-12f || num_abs(scale) <= 1e-06f) {
        return q;
    }
    float3 v = bsdfwide_into(s, bsdfwide_frame, tracesurface_negate(vec_load(s, tracesurface_wayAt)));
    float graze = tracegrain_smooth(0.15f, 0.45f, v.z);
    uint at = tracemap_head(w, map);
    float wide = float(w[at + texture_width]);
    float high = float(w[at + texture_height]);
    float foot = num_max(sqrt(q.ax * q.ax * wide * wide + q.ay * q.ay * high * high), sqrt(q.bx * q.bx * wide * wide + q.by * q.by * high * high));
    if (graze <= 0.0f || !(foot < 4.0f)) {
        return q;
    }
    float depth = height * graze * (1.0f - tracegrain_smooth(2.0f, 4.0f, foot));
    if (depth <= 1e-07f) {
        return q;
    }
    float3 a = vec_load(s, tracesurface_edgeA);
    float3 b = vec_load(s, tracesurface_edgeB);
    float k = 1.0f / det;
    float wu = num_max(vec_length(vec_mul(vec_sub(vec_mul(a, vb), vec_mul(b, va)), k)), 1e-06f);
    float wv = num_max(vec_length(vec_mul(vec_sub(vec_mul(b, ua), vec_mul(a, ub)), k)), 1e-06f);
    k = depth / num_max(v.z, 0.25f);
    float px = num_clamp(0.0f - v.x * (scale / wu) * k, -16.0f, 16.0f);
    float py = num_clamp(v.y * (scale / wv) * k, -16.0f, 16.0f);
    uint steps = uint(num_mix(20.0f, 6.0f, num_clamp01(v.z)));
    float one = 1.0f / float(steps);
    float level = tracemap_lod(foot);
    float x = q.x;
    float y = q.y;
    float ox = x;
    float oy = y;
    float layer = 0.0f;
    float before = 0.0f;
    float deep = 1.0f - tracesurface_heightAt(w, map, x, y, level);
    uint i = 0u;
    while (i < steps && layer < deep) {
        ox = x;
        oy = y;
        before = layer;
        x = x + px * one;
        y = y + py * one;
        layer = layer + one;
        deep = 1.0f - tracesurface_heightAt(w, map, x, y, level);
        i = i + 1u;
    }
    if (layer > before && layer >= deep) {
        for (uint n = 0u; n < 4u; n++) {
            float mx = 0.5f * (ox + x);
            float my = 0.5f * (oy + y);
            float mid = 0.5f * (before + layer);
            if (mid < 1.0f - tracesurface_heightAt(w, map, mx, my, level)) {
                before = mid;
                ox = mx;
                oy = my;
            } else {
                layer = mid;
                x = mx;
                y = my;
            }
        }
        x = 0.5f * (ox + x);
        y = 0.5f * (oy + y);
    }
    return tracemap_Uv{x, y, q.ax, q.ay, q.bx, q.by};
}

static float3 tracemap_color(texture_Rgba c) {
    return float3(c.r, c.g, c.b);
}

static float tracemap_sign(float x) {
    if (x < 0.0f) {
        return -1.0f;
    }
    return 1.0f;
}

template <typename W_>
static float3 tracemap_triMap(W_ w, uint map, float3 p, float3 n, float scale, float pitch) {
    if (map == 0u) {
        return float3(1.0f, 1.0f, 1.0f);
    }
    float3 k = material_axes(n);
    float level = tracemap_lod(pitch * scale * tracemap_longer(w, map));
    float3 sum = float3(0.0f, 0.0f, 0.0f);
    if (k.x > 0.0001f) {
        sum = vec_add(sum, vec_mul(tracemap_color(tracemap_image(w, map, 0.0f - tracemap_sign(n.x) * p.z, p.y, scale, level)), k.x));
    }
    if (k.y > 0.0001f) {
        sum = vec_add(sum, vec_mul(tracemap_color(tracemap_image(w, map, p.x, 0.0f - tracemap_sign(n.y) * p.z, scale, level)), k.y));
    }
    if (k.z > 0.0001f) {
        sum = vec_add(sum, vec_mul(tracemap_color(tracemap_image(w, map, tracemap_sign(n.z) * p.x, p.y, scale, level)), k.z));
    }
    return sum;
}

template <typename W_, typename S_>
far_call static float3 tracesurface_colorMap(W_ w, S_ s, uint map, uint at) {
    float k = real_of(s[tracesurface_triScale]);
    if (k > 0.0f) {
        return tracemap_triMap(w, map, vec_load(s, bsdfwide_point), vec_load(s, bsdfwide_level), k, real_of(s[bsdfwide_footprint]));
    }
    return tracemap_color(tracemap_tap(w, map, tracemap_uvAt(s, at)));
}

template <typename S_>
static void tracesurface_scaleBy(S_ s, uint at, float k) {
    tracesurface_put(s, at, real_of(s[at]) * k);
}

template <typename S_, typename W_, typename VIEW_>
far_call static void tracesurface_maps(S_ s, W_ w, uint m, VIEW_ view, bool relief, bool layered, float3 raw, bool shown, float time) {
    float uvScale = real_of(look_word(w, m, material_uvScale));
    tracemap_Uv q = tracesurface_spread(s, view, uvScale, real_of(view[tracesurface_mapPixel]));
    tracemap_setUv(s, tracesurface_mapsUv, q);
    tracemap_setUv(s, tracesurface_coatUv, q);
    s[tracesurface_triScale] = look_word(w, m, material_triplanarScale);
    s[tracesurface_bumps] = look_word(w, m, material_normalStrength);
    s[tracesurface_bumps + 1u] = look_word(w, m, material_coatNormalStrength);
    s[tracesurface_bumps + 2u] = look_word(w, m, material_wear);
    s[tracesurface_bumps + 3u] = look_word(w, m, material_weathering);
    float high = real_of(look_word(w, m, material_heightScale));
    bool any = (look_word(w, m, worldwide_derived) & worldwide_isMasked) != 0u;
    uint yarn = look_word(w, m, material_weaveWarp);
    if (any || (yarn != 0u)) {
        tracemap_setUv(s, bsdfwide_spot, q);
        vec_store(s, bsdfwide_spot + tracemap_spotPoint, vec_load(s, bsdfwide_local));
        float3 n = raw;
        uint object = s[bsdfwide_object];
        if (!shown) {
            n = float3(vec_dot(worldcast_poseAxis(w, object, 0u, time), raw), vec_dot(worldcast_poseAxis(w, object, 1u, time), raw), vec_dot(worldcast_poseAxis(w, object, 2u, time), raw));
        }
        n = vec_unit(n);
        if (vec_dot(n, n) < 0.5f) {
            n = float3(0.0f, 0.0f, 1.0f);
        }
        vec_store(s, bsdfwide_spot + tracemap_spotNormal, n);
        tracesurface_put(s, bsdfwide_spot + tracemap_spotPitch, real_of(s[bsdfwide_footprint]) / num_max(real_of(w[scene_word(w, 14u) + object * worldwide_objectSize + worldwide_objectLongest]), 1e-06f));
        s[bsdfwide_spot + tracemap_spotScale] = look_word(w, m, material_uvScale);
    }
    if (any) {
        tracesurface_put(s, bsdfwide_coat, num_clamp01(tracesurface_masked(w, s, m, material_clearcoat, material_clearcoatMask)));
        high = num_max(0.0f, tracesurface_masked(w, s, m, material_heightScale, material_heightScaleMask));
    }
    if (((relief && (real_of(s[tracesurface_triScale]) == 0.0f)) && (look_word(w, m, material_heightMap) != 0u)) && high > 0.0f) {
        q = tracesurface_parallax(w, s, look_word(w, m, material_heightMap), high, q, uvScale);
        tracemap_setUv(s, tracesurface_mapsUv, q);
        if (real_of(s[bsdfwide_coat]) <= 0.3f) {
            tracemap_setUv(s, tracesurface_coatUv, q);
        }
        tracemap_setUv(s, bsdfwide_spot, q);
    }
    if (yarn != 0u) {
        float cover = num_clamp01(tracemap_value(w, yarn, 1.0f, s, bsdfwide_spot));
        float3 tint = vec_load(w, m + material_weftTint);
        float twist = 0.0f - num_max(real_of(look_word(w, m, material_weftAnisotropy)), 1e-06f);
        if (cover <= 1e-05f) {
            tracesurface_tintBase(s, tint);
            s[bsdfwide_rough] = look_word(w, m, material_weftRoughness);
            tracesurface_put(s, bsdfwide_weft, twist);
        } else if (cover < 0.99999f) {
            tracesurface_tintBase(s, vec_mix(tint, float3(1.0f, 1.0f, 1.0f), cover));
            tracesurface_put(s, bsdfwide_weft, twist);
            tracesurface_put(s, bsdfwide_weftShare, 1.0f - cover);
            s[bsdfwide_weftRough] = look_word(w, m, material_weftRoughness);
        }
    }
    bool both = real_of(s[bsdfwide_weftShare]) > 0.0f;
    if (look_word(w, m, material_albedoMap) != 0u) {
        tracesurface_tintBase(s, tracesurface_colorMap(w, s, look_word(w, m, material_albedoMap), tracesurface_mapsUv));
    }
    if (look_word(w, m, material_roughnessMap) != 0u) {
        float3 c = tracesurface_colorMap(w, s, look_word(w, m, material_roughnessMap), tracesurface_mapsUv);
        tracesurface_scaleBy(s, bsdfwide_rough, c.x);
        if (both) {
            tracesurface_scaleBy(s, bsdfwide_weftRough, c.x);
        }
        tracesurface_put(s, bsdfwide_tissue, c.y);
        tracesurface_put(s, bsdfwide_tissue + 1u, c.z);
    }
    if (look_word(w, m, material_subsurfaceMask) != 0u) {
        tracesurface_put(s, bsdfwide_tissue, num_clamp01(tracemap_value(w, look_word(w, m, material_subsurfaceMask), 1.0f, s, bsdfwide_spot)));
        s[bsdfwide_tissue + 1u] = 0u;
    }
    float packedAo = 1.0f;
    if (look_word(w, m, material_metallicRoughnessMap) != 0u) {
        float3 c = tracesurface_colorMap(w, s, look_word(w, m, material_metallicRoughnessMap), tracesurface_mapsUv);
        packedAo = c.x;
        tracesurface_scaleBy(s, bsdfwide_rough, c.y);
        tracesurface_scaleBy(s, bsdfwide_metal, c.z);
        if (both) {
            tracesurface_scaleBy(s, bsdfwide_weftRough, c.y);
        }
    }
    if (look_word(w, m, material_emissiveMap) != 0u) {
        vec_store(s, bsdfwide_emission, vec_scale(vec_load(s, bsdfwide_emission), tracesurface_colorMap(w, s, look_word(w, m, material_emissiveMap), tracesurface_mapsUv)));
    }
    if (look_word(w, m, material_metallicMap) != 0u) {
        float3 c = tracesurface_colorMap(w, s, look_word(w, m, material_metallicMap), tracesurface_mapsUv);
        tracesurface_scaleBy(s, bsdfwide_metal, c.x);
    }
    if (!layered) {
        return;
    }
    if (look_word(w, m, material_coatRoughnessMap) != 0u) {
        float3 c = tracesurface_colorMap(w, s, look_word(w, m, material_coatRoughnessMap), tracesurface_coatUv);
        tracesurface_put(s, bsdfwide_coatRough, num_clamp01(real_of(s[bsdfwide_coatRough]) * c.x));
    }
    if (look_word(w, m, material_aoMap) != 0u) {
        float k = num_clamp01(tracesurface_masked(w, s, m, material_aoStrength, material_aoStrengthMask));
        if (look_word(w, m, material_aoMap) != look_word(w, m, material_metallicRoughnessMap)) {
            float3 c = tracesurface_colorMap(w, s, look_word(w, m, material_aoMap), tracesurface_mapsUv);
            packedAo = c.x;
        }
        tracesurface_put(s, bsdfwide_ao, num_mix(1.0f, num_clamp01(packedAo), k));
    }
    if (any) {
        tracesurface_put(s, tracesurface_bumps, num_max(0.0f, tracesurface_masked(w, s, m, material_normalStrength, material_normalStrengthMask)));
        tracesurface_put(s, tracesurface_bumps + 2u, num_clamp01(tracesurface_masked(w, s, m, material_wear, material_wearMask)));
        tracesurface_put(s, tracesurface_bumps + 3u, num_clamp01(tracesurface_masked(w, s, m, material_weathering, material_weatheringMask)));
        if (look_word(w, m, material_coatNormalStrengthMask) != 0u) {
            tracemap_Uv held = tracemap_uvAt(s, bsdfwide_spot);
            tracemap_setUv(s, bsdfwide_spot, tracemap_uvAt(s, tracesurface_coatUv));
            tracesurface_put(s, tracesurface_bumps + 1u, num_max(0.0f, tracesurface_masked(w, s, m, material_coatNormalStrength, material_coatNormalStrengthMask)));
            tracemap_setUv(s, bsdfwide_spot, held);
        }
    }
}

template <typename W_>
static texture_Rgba tracemap_upright(W_ w, uint map, texture_Rgba c) {
    if (w[tracemap_head(w, map) + texture_channels] != 2u) {
        return c;
    }
    return texture_Rgba{c.r, c.g, 1.0f, 1.0f};
}

template <typename W_>
static tracemap_Bump tracemap_triBump(W_ w, uint map, float3 p, float3 n, float scale, float pitch, float flip, float strength) {
    float3 k = material_axes(n);
    float level = tracemap_lod(pitch * scale * tracemap_longer(w, map));
    float dx = 0.0f;
    float dy = 0.0f;
    float dz = 0.0f;
    float size = 0.0f;
    if (k.x > 0.0001f) {
        texture_Rgba q = tracemap_upright(w, map, tracemap_image(w, map, 0.0f - tracemap_sign(n.x) * p.z, p.y, scale, level));
        size = size + k.x * sqrt(q.r * q.r + q.g * q.g + q.b * q.b);
        float s = strength / num_max(0.1f, q.b);
        dy = dy + k.x * q.g * flip * s;
        dz = dz - k.x * tracemap_sign(n.x) * q.r * s;
    }
    if (k.y > 0.0001f) {
        texture_Rgba q = tracemap_upright(w, map, tracemap_image(w, map, p.x, 0.0f - tracemap_sign(n.y) * p.z, scale, level));
        size = size + k.y * sqrt(q.r * q.r + q.g * q.g + q.b * q.b);
        float s = strength / num_max(0.1f, q.b);
        dx = dx + k.y * q.r * s;
        dz = dz - k.y * tracemap_sign(n.y) * q.g * flip * s;
    }
    if (k.z > 0.0001f) {
        texture_Rgba q = tracemap_upright(w, map, tracemap_image(w, map, tracemap_sign(n.z) * p.x, p.y, scale, level));
        size = size + k.z * sqrt(q.r * q.r + q.g * q.g + q.b * q.b);
        float s = strength / num_max(0.1f, q.b);
        dx = dx + k.z * tracemap_sign(n.z) * q.r * s;
        dy = dy + k.z * q.g * flip * s;
    }
    float t = n.x * dx + n.y * dy + n.z * dz;
    return tracemap_Bump{dx - n.x * t, dy - n.y * t, dz - n.z * t, size};
}

template <typename S_>
static float3 tracegrain_slope(S_ s, float x, float y) {
    return vec_add(vec_mul(vec_load(s, bsdfwide_frame), x), vec_mul(vec_load(s, bsdfwide_frame + 3u), y));
}

template <typename W_, typename S_>
far_call static tracemap_Bump tracesurface_slopeOf(W_ w, S_ s, uint m, uint map, uint at, float strength) {
    float flip = 1.0f;
    if (look_word(w, m, material_flipNormalY) != 0u) {
        flip = -1.0f;
    }
    float k = real_of(s[tracesurface_triScale]);
    if (k > 0.0f) {
        return tracemap_triBump(w, map, vec_load(s, bsdfwide_point), vec_load(s, bsdfwide_level), k, real_of(s[bsdfwide_footprint]), flip, strength);
    }
    texture_Rgba c = tracemap_upright(w, map, tracemap_tap(w, map, tracemap_uvAt(s, at)));
    float q = strength / num_max(0.1f, c.b);
    float3 b = tracegrain_slope(s, c.r * q, c.g * flip * q);
    return tracemap_Bump{b.x, b.y, b.z, sqrt(c.r * c.r + c.g * c.g + c.b * c.b)};
}

static float tracemap_triKept(float3 n) {
    float3 k = material_axes(n);
    float sum = 0.0f;
    if (k.x > 0.0001f) {
        sum = sum + k.x;
    }
    if (k.y > 0.0001f) {
        sum = sum + k.y;
    }
    if (k.z > 0.0001f) {
        sum = sum + k.z;
    }
    return sum;
}

static float tracesurface_lostSlope(float length, float strength, float share) {
    return 2.0f * share * strength * strength * num_max(0.0f, (1.0f - length) / num_max(length, 0.05f) - 3e-05f);
}

static float tracesurface_widened(float rough, float v) {
    return sqrt(sqrt(num_min(1.0f, rough * rough * rough * rough + v)));
}

template <typename S_>
static void tracesurface_raise(S_ s, uint at, float v) {
    float r = real_of(s[at]);
    tracesurface_put(s, at, sqrt(num_clamp01(r * r + v)));
}

template <typename W_, typename S_>
static float3 tracesurface_surveyed(W_ w, S_ s, uint m, float3 bump) {
    float wide = real_of(w[m + worldwide_surveyRect + 2u]);
    float high = real_of(w[m + worldwide_surveyRect + 3u]);
    tracemap_Uv q = tracemap_uvAt(s, tracesurface_mapsUv);
    float x = (q.x - real_of(w[m + worldwide_surveyRect])) / wide;
    float y = (q.y - real_of(w[m + worldwide_surveyRect + 1u])) / high;
    float k = tracegrain_smooth(0.0f, 0.03f, num_min(num_min(x, 1.0f - x), num_min(y, 1.0f - y)));
    if (k <= 0.0f) {
        return bump;
    }
    texture_Rgba c = tracemap_tap(w, look_word(w, m, worldwide_surveyMap), tracemap_Uv{x, y, q.ax / wide, q.ay / high, q.bx / wide, q.by / high});
    return vec_mix(bump, tracegrain_slope(s, c.r, c.g), k);
}

static float tracefire_smooth(float a, float b, float x) {
    float t = num_clamp01((x - a) / (b - a));
    return t * t * (3.0f - 2.0f * t);
}

template <typename S_>
static void tracefire_mixTo(S_ s, uint at, float3 c, float k) {
    vec_store(s, at, vec_mix(vec_load(s, at), c, k));
}

template <typename W_>
static bool tracefire_within(W_ w, uint g, float3 q) {
    if (q.x < -0.5f || q.y < -0.5f || q.z < -0.5f) {
        return false;
    }
    return (q.x <= float(w[g]) - 0.5f && q.y <= float(w[g + 1u]) - 0.5f) && q.z <= float(w[g + 2u]) - 0.5f;
}

template <typename S_>
static void tracefire_burnt(S_ s, float3 base, float ash) {
    vec_store(s, bsdfwide_base, vec_scale(base, vec_mix(float3(1.0f, 1.0f, 1.0f), float3(0.134f, 0.073f, 0.049f), ash)));
    s[bsdfwide_rough] = word_of(num_mix(real_of(s[bsdfwide_rough]), 0.901f, ash));
}

template <typename S_, typename W_>
static void tracefire_char(S_ s, W_ w, uint m, float spent) {
    uint kind = look_word(w, m, material_fire);
    if ((kind == 0u) || (kind == 1u)) {
        return;
    }
    float3 base = vec_load(s, bsdfwide_base);
    if (kind == 4u) {
        float dry = tracefire_smooth(0.014f, 0.326f, spent);
        vec_store(s, bsdfwide_base, vec_scale(base, vec_mix(float3(1.0f, 1.0f, 1.0f), float3(1.49f, 0.532f, 0.169f), dry)));
        tracefire_mixTo(s, bsdfwide_base, float3(0.012f, 0.007f, 0.004f), tracefire_smooth(0.221f, 0.57f, spent));
        s[bsdfwide_rough] = word_of(num_mix(real_of(s[bsdfwide_rough]), 0.945f, dry));
        float k = tracefire_smooth(0.47f, 0.62f, spent) * (1.0f - tracefire_smooth(0.63f, 0.967f, spent));
        vec_store(s, bsdfwide_emission, vec_add(vec_load(s, bsdfwide_emission), float3(1.79f * k, 0.217f * k, 0.012f * k)));
        return;
    }
    uint at = scene_word(w, 29u);
    while (true) {
        uint g = at + w[at + tracefire_scatter];
        float3 q = tracefire_inside(w, g, vec_load(s, bsdfwide_point));
        if (tracefire_within(w, g, q)) {
            tracefire_Heat h = tracefire_tap(w, g, q);
            tracefire_burnt(s, base, tracefire_smooth(0.036f, 0.63f, h.a));
            return;
        }
        if (w[at + tracefire_nextFire] == 0u) {
            return;
        }
        at = at + w[at + tracefire_nextFire];
    }
}

template <typename W_>
static float3 tracesurface_unrolled(W_ w, uint object, float3 p, float time) {
    float3 a = worldcast_poseAxis(w, object, 3u, 0.0f);
    float3 b = worldcast_poseAxis(w, object, 3u, 1.0f);
    float dx = b.x - a.x;
    float dz = b.z - a.z;
    float3 x = worldcast_poseAxis(w, object, 0u, time);
    float travel = sqrt(dx * dx + dz * dz);
    float radius = vec_length(x);
    if (travel <= 1e-07f || radius <= 1e-07f) {
        return p;
    }
    float3 way = float3(dz, 0.0f, 0.0f - dx);
    float k = 1.0f / (radius * travel);
    float3 axis = float3(vec_dot(x, way) * k, vec_dot(worldcast_poseAxis(w, object, 1u, time), way) * k, vec_dot(worldcast_poseAxis(w, object, 2u, time), way) * k);
    float angle = 0.0f - time * travel / radius;
    float c = num_cos(angle);
    return vec_add(vec_mul(p, c), vec_add(vec_mul(vec_cross(axis, p), num_sin(angle)), vec_mul(axis, (1.0f - c) * vec_dot(axis, p))));
}

template <typename S_>
static void tracegrain_dim(S_ s, float k) {
    vec_store(s, bsdfwide_base, vec_mul(vec_load(s, bsdfwide_base), k));
}

template <typename S_>
static void tracegrain_put(S_ s, uint at, float x) {
    s[at] = word_of(x);
}

template <typename S_>
static float tracegrain_real(S_ s, uint at) {
    return real_of(s[at]);
}

template <typename S_>
static void tracegrain_agate(S_ s, float3 p, float width, float strength) {
    float warp = 0.51f * (tracegrain_height(float3(p.z * 2.31f, p.x * 2.31f, p.y * 2.31f)) + 0.5f);
    float fold = tracegrain_height(float3(1.63f * p.x + warp, 1.63f * p.y + warp, 1.63f * p.z + warp)) + 0.5f;
    float u = p.x * 0.39f + p.y * 0.71f - p.z * 0.331f + 0.37f * fold + 0.067f * (tracegrain_height(vec_mul(p, 4.19f)) + 0.5f);
    float vein = num_sin(7.83f * u + 2.7f * fold);
    float silk = 0.0f;
    if (width < 0.041f) {
        silk = (1.0f - tracegrain_smooth(0.008f, 0.041f, width)) * num_pow(num_clamp01(0.5f + 0.5f * num_cos(29.7f * u + vein)), 12.0f);
    }
    tracegrain_dim(s, num_max(0.12f, 1.0f + strength * (0.269f * vein + 0.67f * (fold - 0.5f) + 0.49f * silk)));
    tracegrain_put(s, bsdfwide_rough, num_clamp01(real_of(s[bsdfwide_rough]) + 0.036f * strength * (fold - 0.5f)));
}

static float tracegrain_far(float x) {
    return num_clamp(x, -1000000000.0f, 1000000000.0f);
}

template <typename S_>
static float3 tracegrain_knit(S_ s, float3 p, float u, float v, tracemap_Uv q, float strength) {
    float3 zero = float3(0.0f, 0.0f, 0.0f);
    if (strength <= 0.0f) {
        return zero;
    }
    float du = sqrt(q.ax * q.ax + q.bx * q.bx);
    float dv = sqrt(q.ay * q.ay + q.by * q.by);
    float x = tracegrain_far(u);
    float y = tracegrain_far(v);
    float fu = 1.0f - tracegrain_smooth(0.17f, 0.63f, du);
    float fv = 1.0f - tracegrain_smooth(0.17f, 0.63f, dv);
    float su = 1.0f - tracegrain_smooth(1.2f, 7.0f, du);
    float sv = 1.0f - tracegrain_smooth(1.2f, 7.0f, dv);
    float line = num_max(su, sv);
    float soft = 0.5f * (su + sv);
    float blend = 0.0f;
    if (su * sv > 0.0f) {
        blend = su * sv * tracegrain_height(float3(0.23f * x, 0.054f * y, 0.2f));
    }
    if (su * (1.0f - sv) > 0.0f) {
        blend = blend + su * (1.0f - sv) * tracegrain_height(float3(0.23f * x, 0.008f * y, 1.7f));
    }
    if (sv * (1.0f - su) > 0.0f) {
        blend = blend + sv * (1.0f - su) * tracegrain_height(float3(0.008f * x, 0.054f * y, 3.1f));
    }
    float fleck = 0.0f;
    if (soft > 0.0f) {
        fleck = tracegrain_height(vec_mul(p, 0.37f));
    }
    float wide = 0.0f;
    if (line < 1.0f) {
        float k = 1.0f - tracegrain_smooth(140.0f, 700.0f, du);
        if (k > 0.0f) {
            wide = tracegrain_height(float3(0.0035f * x, 0.0007f * y, 5.3f)) * k;
        }
        k = 1.0f - tracegrain_smooth(140.0f, 700.0f, dv);
        if (k > 0.0f) {
            wide = wide + tracegrain_height(float3(0.0007f * x, 0.0035f * y, 7.9f)) * k;
        }
        wide = wide * (1.0f - line);
    }
    float shade = 1.0f - num_clamp01(strength) * 0.08f * (1.0f - 0.5f * (fu + fv));
    tracegrain_dim(s, num_max(0.2f, (1.0f + strength * (0.42f * blend + 0.25f * soft * fleck + 0.18f * wide)) * shade));
    float r = num_clamp01(real_of(s[bsdfwide_rough]) + strength * (0.093f * blend + 0.055f * soft * fleck + 0.04f * wide));
    float3 bump = zero;
    if (fu > 0.0f || fv > 0.0f) {
        float a = num_tau() * x;
        float ca = 0.0f;
        float sa = 0.0f;
        if (fu > 0.0f) {
            ca = num_cos(a);
            sa = num_sin(a);
        }
        float loop = num_tau() * y + 0.98f * fu * ca;
        float cl = 0.0f;
        float sl = 0.0f;
        if (fv > 0.0f) {
            cl = num_cos(loop);
            sl = num_sin(loop);
        }
        tracegrain_dim(s, num_max(0.25f, 1.0f + strength * (0.13f * fu * ca + 0.12f * fv * cl)));
        bump = tracegrain_slope(s, strength * 0.17f * fu * sa * (1.0f - 0.63f * fv * sl), strength * 0.114f * fv * sl);
    }
    float k = num_min(strength, 2.0f);
    tracegrain_put(s, bsdfwide_rough, sqrt(num_clamp01(r * r + k * k * (0.09f * (1.0f - fu * fu) + 0.05f * (1.0f - fv * fv)))));
    return bump;
}

static float tracegrain_of(uint mode, float plain, float twill, float satin, float kilim) {
    if (mode == 9u) {
        return plain;
    }
    if (mode == 10u) {
        return twill;
    }
    if (mode == 11u) {
        return satin;
    }
    return kilim;
}

static float tracegrain_threadDice(uint x, uint y, uint mode) {
    return float(tracegrain_mix32(x + 379u * y + 104729u * mode) >> 8u) * 5.960464477539063e-08f - 0.5f;
}

template <typename S_>
static float3 tracegrain_weave(S_ s, uint mode, float u, float v, float scale, tracemap_Uv q, float strength) {
    if (strength <= 0.0f || scale <= 0.0f) {
        return float3(0.0f, 0.0f, 0.0f);
    }
    bool kilim = mode == 12u;
    float tall = tracegrain_of(mode, 1.0f, 1.0f, 1.0f, 3.5f);
    float ampU = tracegrain_of(mode, 0.28f, 0.3f, 0.12f, 0.24f);
    float ampV = tracegrain_of(mode, 0.28f, 0.26f, 0.18f, 0.36f);
    float twist = tracegrain_of(mode, 0.08f, 0.1f, 0.03f, 0.14f);
    float crevice = tracegrain_of(mode, 0.18f, 0.16f, 0.08f, 0.24f);
    float heather = tracegrain_of(mode, 0.07f, 0.09f, 0.025f, 0.12f);
    float slub = tracegrain_of(mode, 0.04f, 0.05f, 0.015f, 0.16f);
    float du = sqrt(q.ax * q.ax + q.bx * q.bx);
    float dv = sqrt(q.ay * q.ay + q.by * q.by) * tall;
    float x = tracegrain_far(u * scale);
    float y = tracegrain_far(v * scale * tall);
    if (kilim) {
        float k = 1.0f - tracegrain_smooth(2.0f, 12.0f, du);
        if (k > 0.0f) {
            y = y + slub * k * tracegrain_height(float3(0.19f * x, 0.07f * num_floor(y), 2.3f));
        }
    }
    float lx = num_floor(x);
    float ly = num_floor(y);
    uint ix = uint(int(lx));
    uint iy = uint(int(ly));
    float fx = x - lx - 0.5f;
    float fy = y - ly - 0.5f;
    bool up = false;
    float float_ = 1.0f;
    if (mode == 9u) {
        up = ((ix + iy) & 1u) == 0u;
    }
    if (mode == 10u) {
        up = ((ix + iy) & 3u) < 2u;
        float_ = 2.0f;
    }
    if (mode == 11u) {
        up = uint((int(ix) + int(2u) * int(iy)) % int(5u) + int(5u)) % 5u < 4u;
        if (up) {
            float_ = 4.0f;
        }
    }
    float fu = 1.0f - tracegrain_smooth(0.18f, 0.65f, du);
    float fv = 1.0f - tracegrain_smooth(0.18f, 0.65f, dv);
    float near = fu * fv;
    float su = 0.0f;
    float sv = 0.0f;
    if (fu > 0.0f) {
        su = num_sin(num_pi() * fx);
    }
    if (fv > 0.0f) {
        sv = num_sin(num_pi() * fy);
    }
    float bx = 0.0f;
    float by = 0.0f;
    float crown = 0.0f;
    if (near > 0.0f) {
        float fine = (1.0f - tracegrain_smooth(0.06f, 0.22f, du)) * (1.0f - tracegrain_smooth(0.06f, 0.22f, dv));
        float au = num_cos(num_pi() * fx);
        float av = num_cos(num_pi() * fy);
        float ply = 0.0f;
        if (up && !kilim) {
            if (fine > 0.0f) {
                ply = num_sin(num_tau() * (2.5f * fy + 1.5f * fx)) * twist * fine;
            }
            bx = ampU * 1.1f * su + ply * 0.85f;
            by = ampV * (0.48f / float_) * sv + ply * 1.4f;
            crown = au * (0.55f + 0.45f * av);
        } else {
            if (fine > 0.0f) {
                ply = num_sin(num_tau() * (2.5f * fx - 1.5f * fy)) * twist * fine;
            }
            if (kilim) {
                float bundle = 1.0f + slub * 0.6f * tracegrain_height(float3(0.31f * lx, 0.04f * y, 4.1f));
                float rib = -1.0f;
                if (((ix + iy) & 1u) == 0u) {
                    rib = 1.0f;
                }
                bx = ampU * 1.1f * rib * su * bundle + ply * 1.4f;
                by = ampV * 1.15f * sv * bundle - ply * 0.85f;
                crown = av * (0.35f + 0.65f * (0.5f + 0.5f * rib * au));
            } else {
                bx = ampU * (0.48f / float_) * su + ply * 1.4f;
                by = ampV * 1.1f * sv - ply * 0.85f;
                crown = av * (0.55f + 0.45f * au);
            }
        }
    }
    float ribU = su * ampU * 0.55f * tracegrain_of(mode, 1.0f, 1.0f, 1.0f, 0.35f);
    float ribV = sv * ampV * 0.55f * tracegrain_of(mode, 1.0f, 1.0f, 1.0f, 1.15f);
    float3 bump = tracegrain_slope(s, strength * num_mix(ribU, bx, near) * fu, strength * num_mix(ribV, by, near) * fv);
    float open = num_mix(1.0f - crevice * 0.45f, 1.0f - crevice * (1.0f - crown), near);
    float hu = 0.0f;
    float hv = 0.0f;
    float k = 1.0f - tracegrain_smooth(0.6f, 3.0f, du);
    if (k > 0.0f) {
        hu = tracegrain_threadDice(ix, 17u, mode) * k;
    }
    k = 1.0f - tracegrain_smooth(0.6f, 3.0f, dv);
    if (k > 0.0f) {
        hv = tracegrain_threadDice(29u, iy, mode) * k;
    }
    float thread_ = hv;
    if (up) {
        thread_ = hu;
    }
    float shade = thread_ * near + (1.0f - near) * 0.5f * (hu + hv);
    float mu = 0.0f;
    float mv = 0.0f;
    if (near < 1.0f) {
        k = 1.0f - tracegrain_smooth(25.0f, 120.0f, du);
        if (k > 0.0f) {
            mu = tracegrain_height(float3(0.012f * x, 0.002f * y, 6.1f)) * k;
        }
        if (k < 1.0f) {
            mu = mu + tracegrain_height(float3(0.0025f * x, 0.0005f * y, 11.3f)) * (1.0f - tracegrain_smooth(140.0f, 700.0f, du)) * (1.0f - k);
        }
        k = 1.0f - tracegrain_smooth(25.0f, 120.0f, dv);
        if (k > 0.0f) {
            mv = tracegrain_height(float3(0.002f * x, 0.012f * y, 8.7f)) * k;
        }
        if (k < 1.0f) {
            mv = mv + tracegrain_height(float3(0.0005f * x, 0.0025f * y, 13.7f)) * (1.0f - tracegrain_smooth(140.0f, 700.0f, dv)) * (1.0f - k);
        }
    }
    float broad = (mu + mv) * heather + mv * slub * 1.4f;
    float3 warp = float3(1.0f, tracegrain_of(mode, 1.0f, 0.99f, 1.0f, 0.8f), tracegrain_of(mode, 1.0f, 0.98f, 1.0f, 0.77f));
    if (kilim) {
        warp = float3(0.82f, 0.8f, 0.77f);
    }
    float3 weft = float3(tracegrain_of(mode, 0.94f, 0.86f, 0.93f, 1.0f), tracegrain_of(mode, 0.94f, 0.87f, 0.93f, 0.99f), tracegrain_of(mode, 0.94f, 0.89f, 0.94f, 0.97f));
    float3 mean = vec_mix(weft, warp, tracegrain_of(mode, 0.5f, 0.5f, 0.8f, 0.15f));
    float3 own = mean;
    if (!kilim) {
        own = weft;
        if (up) {
            own = warp;
        }
    }
    float3 tint = vec_mix(mean, own, near);
    k = open * num_clamp(1.0f - 0.5f * heather + heather * shade + (1.0f - near) * 0.65f * broad, 0.25f, 1.0f);
    float t = num_clamp01(strength);
    vec_store(s, bsdfwide_base, vec_scale(vec_load(s, bsdfwide_base), vec_mix(float3(1.0f, 1.0f, 1.0f), vec_mul(tint, k), t)));
    float r = num_clamp01(real_of(s[bsdfwide_rough]) + t * (0.04f * shade + 0.03f * (1.0f - open) + (1.0f - near) * 0.06f * broad));
    k = num_min(strength, 2.0f);
    tracegrain_put(s, bsdfwide_rough, sqrt(num_clamp01(r * r + k * k * (tracegrain_of(mode, 0.1f, 0.11f, 0.035f, 0.14f) * (1.0f - fu * fu) + tracegrain_of(mode, 0.1f, 0.09f, 0.045f, 0.18f) * (1.0f - fv * fv)))));
    return bump;
}

static float3 tracegrain_stretched(float3 p, float3 k, float f) {
    return float3(p.x * k.x * f, p.y * k.y * f, p.z * k.z * f);
}

template <typename S_, typename W_>
static float3 tracegrain_grain(S_ s, W_ w, uint m, float3 p, float width, float wear, bool raw) {
    float strength = real_of(look_word(w, m, material_textureStrength));
    float3 stretch = float3(1.0f, 1.0f, 1.0f);
    float f = 18.0f;
    float size = 0.17f;
    uint kind = look_word(w, m, material_grain);
    if (kind == 1u) {
        stretch = float3(1.0f, 3.0f, 1.0f);
        f = 76.0f;
        size = 0.081f;
    } else if (kind == 2u) {
        f = 58.0f;
        size = 0.036f;
    } else if (kind == 3u) {
        f = 28.0f;
        size = 0.24f;
    } else if (kind == 4u) {
        stretch = float3(3.0f, 0.35f, 3.0f);
        f = 9.0f;
        size = 0.58f;
    } else if (kind == 5u) {
        f = 6.0f;
        size = 0.44f;
    } else if (real_of(look_word(w, m, material_metallic)) > 0.5f) {
        stretch = float3(0.4f, 6.0f, 1.0f);
    }
    float roll = width * num_abs(real_of(look_word(w, m, material_textureScale))) * f;
    tracegrain_Relief r = tracegrain_Relief{0.0f, 0.0f, 0.0f, 0.0f};
    if (roll < 1.5f) {
        tracegrain_Relief a = tracegrain_relief(tracegrain_stretched(p, stretch, f));
        float k = 1.0f - tracegrain_smooth(0.4f, 1.5f, roll);
        r = tracegrain_Relief{a.x * k, a.y * k, a.z * k, a.v * k};
    }
    if (roll < 0.35f) {
        tracegrain_Relief a = tracegrain_relief(tracegrain_stretched(p, stretch, f * 3.81f));
        float k = 0.47f * (1.0f - tracegrain_smooth(0.1f, 0.35f, roll));
        r = tracegrain_Relief{r.x + a.x * k, r.y + a.y * k, r.z + a.z * k, r.v + a.v * k};
    }
    float t = r.v * strength;
    tracegrain_dim(s, num_max(0.1f, 1.0f + size * t));
    tracegrain_put(s, bsdfwide_rough, num_clamp01(real_of(s[bsdfwide_rough]) + 0.19f * t + wear * num_clamp01(0.2f + r.v)));
    float k = size * strength * 0.5f;
    if (raw) {
        return float3(r.x * stretch.x * k, r.y * stretch.y * k, r.z * stretch.z * k);
    }
    return tracegrain_slope(s, r.x * k, r.y * k);
}

template <typename W_>
static float tracesurface_grainSize(W_ w, uint m) {
    uint kind = look_word(w, m, material_grain);
    if (kind == 1u) {
        return 0.081f;
    }
    if (kind == 2u) {
        return 0.036f;
    }
    if (kind == 3u) {
        return 0.24f;
    }
    if (kind == 4u) {
        return 0.58f;
    }
    if (kind == 5u) {
        return 0.44f;
    }
    return 0.17f;
}

template <typename S_, typename W_, typename VIEW_>
static float3 tracesurface_grained(S_ s, W_ w, uint m, worldcast_Hit h, VIEW_ view, uint e, uint bits, float time) {
    uint kind = look_word(w, m, material_grain);
    float scale = real_of(look_word(w, m, material_textureScale));
    float strength = real_of(look_word(w, m, material_textureStrength));
    float width = real_of(s[bsdfwide_footprint]);
    float pitch = width;
    float3 p = vec_load(s, bsdfwide_local);
    float3 a = vec_load(s, tracesurface_edgeA);
    float3 b = vec_load(s, tracesurface_edgeB);
    bool painted = (bits & worldwide_hasPaint) != 0u;
    float3 gu = float3(0.0f, 0.0f, 0.0f);
    float3 gv = gu;
    float3 da = gu;
    float3 db = gu;
    if (painted) {
        p = vec_load(w, e + worldwide_extraSource);
        da = vec_sub(vec_load(w, e + worldwide_extraSource + 3u), p);
        db = vec_sub(vec_load(w, e + worldwide_extraSource + 6u), p);
        p = vec_add(p, vec_add(vec_mul(da, h.u), vec_mul(db, h.v)));
        float3 g = vec_cross(a, b);
        float k = vec_dot(g, g);
        float3 d = vec_load(s, tracesurface_wayAt);
        float det = vec_dot(g, d);
        if (k >= 1e-32f) {
            gu = vec_mul(vec_cross(b, g), 1.0f / k);
            gv = vec_mul(vec_cross(g, a), 1.0f / k);
            if (num_abs(det) >= 1e-24f) {
                float3 x = vec_cross(b, d);
                float3 y = vec_cross(d, a);
                float3 r = vec_load(view, tracesurface_right);
                float3 q = vec_add(vec_mul(da, vec_dot(x, r)), vec_mul(db, vec_dot(y, r)));
                r = vec_load(view, tracesurface_up);
                float3 t = vec_add(vec_mul(da, vec_dot(x, r)), vec_mul(db, vec_dot(y, r)));
                pitch = width * sqrt(num_max(vec_dot(q, q), vec_dot(t, t))) / num_abs(det);
            }
        }
    }
    p = vec_mul(p, scale);
    uint object = s[bsdfwide_object];
    if ((w[scene_word(w, 14u) + object * worldwide_objectSize + worldwide_objectRoll] != 0u) && ((kind == 3u) || (kind == 6u))) {
        p = tracesurface_unrolled(w, object, p, time);
    }
    if (kind == 6u) {
        tracegrain_agate(s, p, pitch * scale, strength);
        return float3(0.0f, 0.0f, 0.0f);
    }
    if (kind == 7u) {
        if (scale <= 0.0f) {
            return float3(0.0f, 0.0f, 0.0f);
        }
        return tracegrain_knit(s, p, real_of(s[tracesurface_uv0]) * scale, real_of(s[tracesurface_uv0 + 1u]) * scale, tracesurface_spread(s, view, scale, width), strength);
    }
    if (kind >= 8u) {
        if (scale <= 0.0f) {
            return float3(0.0f, 0.0f, 0.0f);
        }
        return tracegrain_weave(s, kind + 1u, real_of(s[tracesurface_uv0]), real_of(s[tracesurface_uv0 + 1u]), scale, tracesurface_spread(s, view, scale, width), strength);
    }
    float3 g = tracegrain_grain(s, w, m, p, pitch, real_of(s[tracesurface_bumps + 2u]), painted);
    if (!painted) {
        return g;
    }
    float3 x = vec_add(vec_mul(gu, vec_dot(da, g)), vec_mul(gv, vec_dot(db, g)));
    float k = 0.5f * strength * tracesurface_grainSize(w, m);
    if (k <= 0.0f) {
        return float3(0.0f, 0.0f, 0.0f);
    }
    x = vec_mul(x, 1.0f / k);
    float3 n = vec_load(s, bsdfwide_frame + 6u);
    x = vec_sub(x, vec_mul(n, vec_dot(n, x)));
    return vec_mul(x, k / sqrt(num_max(1.0f, vec_dot(x, x))));
}

template <typename W_>
static float traceweather_at(W_ w, uint m, uint word) {
    return real_of(w[m + word]);
}

static float traceweather_rock(float3 p, float x, float y, float z) {
    return tracegrain_height(float3(p.x * x, p.y * y, p.z * z));
}

template <typename S_, typename W_>
far_call static float3 traceweather_apply(S_ s, W_ w, uint m, float3 p, float3 n, float width, float3 slope) {
    float3 bump = slope;
    float scale = num_max(traceweather_at(w, m, material_weatherScale), 0.0001f);
    float3 color = vec_load(s, bsdfwide_base);
    float rough = real_of(s[bsdfwide_rough]);
    float metal_ = real_of(s[bsdfwide_metal]);
    float mottle = traceweather_at(w, m, material_mottle);
    float breakup = traceweather_at(w, m, material_roughnessBreakup);
    float micro = traceweather_at(w, m, material_microBump);
    if (mottle > 0.0f || breakup > 0.0f || micro > 0.0f) {
        float3 q = vec_mul(p, scale);
        float f0 = 1.0f - tracegrain_smooth(0.25f, 0.9f, width * scale);
        float f1 = 1.0f - tracegrain_smooth(0.25f, 0.9f, width * scale * 3.17f);
        float f2 = 1.0f - tracegrain_smooth(0.25f, 0.9f, width * scale * 11.3f);
        tracegrain_Relief a = tracegrain_Relief{0.0f, 0.0f, 0.0f, 0.0f};
        tracegrain_Relief b = a;
        tracegrain_Relief c = a;
        if (f0 > 0.0f) {
            a = tracegrain_relief(q);
        }
        if (f1 > 0.0f) {
            float k = 0.65f * a.v;
            b = tracegrain_relief(float3(q.y * 3.17f + k, q.z * 3.17f + k, q.x * 3.17f + k));
        }
        if (f2 > 0.0f) {
            float k = 0.45f * b.v;
            c = tracegrain_relief(float3(q.z * 11.3f + k, q.x * 11.3f + k, q.y * 11.3f + k));
        }
        float value = f0 * 0.55f * a.v + f1 * 0.3f * b.v + f2 * 0.15f * c.v;
        if (mottle > 0.0f) {
            float k = f0 * a.v;
            color = float3(num_clamp01(color.x * num_max(0.12f, 1.0f + mottle * (1.15f * value + 0.08f * k))), num_clamp01(color.y * num_max(0.12f, 1.0f + mottle * (1.15f * value + 0.01f * k))), num_clamp01(color.z * num_max(0.12f, 1.0f + mottle * (1.15f * value - 0.09f * k))));
        }
        if (breakup > 0.0f) {
            rough = num_clamp01(rough + breakup * (0.65f * value + 0.25f * f1 * b.v));
        }
        if (micro > 0.0f) {
            float ka = f0 * 0.35f;
            float kb = f1 * 0.45f;
            float kc = f2 * 0.55f;
            float3 g = float3(ka * a.x + kb * b.z + kc * c.y, ka * a.y + kb * b.x + kc * c.z, ka * a.z + kb * b.y + kc * c.x);
            bump = vec_sub(bump, vec_mul(vec_sub(g, vec_mul(n, vec_dot(n, g))), micro));
            float k = num_min(micro, 1.5f);
            rough = sqrt(num_clamp01(rough * rough + (1.0f - f2 * f2) * 0.04f * k * k));
        }
    }
    float dirt = 0.0f;
    float amount = traceweather_at(w, m, material_grimeAmount);
    float high = traceweather_at(w, m, material_grimeHeight);
    if (amount > 0.0f && high > 0.0f) {
        float h = (p.y - traceweather_at(w, m, material_grimeBase)) / num_max(high, 0.0001f);
        float k = 0.65f * traceweather_rock(p, 1.8f * scale, 0.9f * scale, 1.8f * scale) + 0.35f * traceweather_rock(p, 6.1f * scale, 2.7f * scale, 6.1f * scale);
        dirt = amount * (1.0f - tracegrain_smooth(0.0f, 1.0f, h + 0.55f * k));
    }
    float streak = traceweather_at(w, m, material_streakAmount);
    if (streak > 0.0f) {
        float wall = tracegrain_smooth(0.15f, 0.65f, 1.0f - num_abs(n.y));
        if (wall > 0.0f) {
            float k = num_max(traceweather_at(w, m, material_streakScale), 0.0001f);
            float3 q = float3(p.x * 6.5f * k, p.y * 0.38f * k, p.z * 6.5f * k);
            float a = tracegrain_height(q) + 0.5f;
            float b = tracegrain_height(float3(q.x * 2.7f, q.y * 1.6f + 1.3f * a, q.z * 2.7f)) + 0.5f;
            float run = streak * wall * tracegrain_smooth(0.46f, 0.78f, 0.62f * a + 0.38f * b);
            dirt = dirt + run * (1.0f - dirt);
        }
    }
    dirt = num_clamp01(dirt);
    if (dirt > 0.0f) {
        color = vec_mix(color, vec_load(w, m + material_grimeColor), dirt);
        rough = num_mix(rough, num_max(rough, 0.86f), dirt * 0.75f);
        metal_ = metal_ * (1.0f - 0.85f * dirt);
    }
    float top = traceweather_at(w, m, material_topAmount);
    if (top > 0.0f) {
        float3 up = vec_add(n, bump);
        float k = vec_dot(up, up);
        float y = n.y;
        if (k > 1e-12f) {
            y = up.y / sqrt(k);
        }
        k = 2.3f * scale;
        float a = 0.6f * tracegrain_height(float3(p.x * k + 13.7f, p.y * k, p.z * k + 7.1f)) + 0.4f * tracegrain_height(vec_mul(p, 8.9f * scale));
        float edge = traceweather_at(w, m, material_topThreshold);
        k = top * tracegrain_smooth(edge - 0.18f, edge + 0.18f, y + 0.42f * a);
        if (k > 0.0f) {
            color = vec_mix(color, vec_load(w, m + material_topColor), k);
            rough = num_mix(rough, traceweather_at(w, m, material_topRoughness), k);
            metal_ = metal_ * (1.0f - k);
            bump = vec_mul(bump, 1.0f - 0.35f * k);
        }
    }
    vec_store(s, bsdfwide_base, color);
    s[bsdfwide_rough] = word_of(rough);
    s[bsdfwide_metal] = word_of(metal_);
    return bump;
}

static float3 bsdfwide_clip(float3 v) {
    return float3(num_clamp01(v.x), num_clamp01(v.y), num_clamp01(v.z));
}

template <typename S_>
static void tracesurface_clipBase(S_ s) {
    vec_store(s, bsdfwide_base, bsdfwide_clip(vec_load(s, bsdfwide_base)));
}

template <typename S_, typename W_, typename VIEW_>
far_call static void tracesurface_dress(S_ s, W_ w, uint m, worldcast_Hit h, VIEW_ view, uint e, uint bits, float time) {
    float3 zero = float3(0.0f, 0.0f, 0.0f);
    float3 n = vec_load(s, bsdfwide_level);
    float3 d = vec_load(s, tracesurface_wayAt);
    float width = real_of(s[bsdfwide_footprint]);
    bool both = real_of(s[bsdfwide_weftShare]) > 0.0f;
    float3 bump = zero;
    float clean = real_of(s[bsdfwide_coatRough]);
    bool ownCoat = look_word(w, m, material_coatNormalMap) != 0u;
    float share = real_of(look_word(w, m, material_specularAa));
    bool tri = real_of(s[tracesurface_triScale]) > 0.0f;
    if (look_word(w, m, material_normalMap) != 0u) {
        float strength = real_of(s[tracesurface_bumps]);
        tracemap_Bump b = tracesurface_slopeOf(w, s, m, look_word(w, m, material_normalMap), tracesurface_mapsUv, strength);
        bump = float3(b.x, b.y, b.z);
        float size = b.length;
        if (share > 0.0f) {
            if (tri) {
                size = size / tracemap_triKept(n);
            }
            float k = tracesurface_lostSlope(size, strength, share);
            tracesurface_put(s, bsdfwide_rough, tracesurface_widened(real_of(s[bsdfwide_rough]), k));
            if (both) {
                tracesurface_put(s, bsdfwide_weftRough, tracesurface_widened(real_of(s[bsdfwide_weftRough]), k));
            }
            if (!ownCoat) {
                float r = tracesurface_widened(clean, k);
                tracesurface_put(s, bsdfwide_coatRough, r);
                tracesurface_put(s, bsdfwide_coatWiden, r * r * r * r - clean * clean * clean * clean);
            }
        } else if (size > 0.05f && size < 0.999f) {
            float k = num_min(strength, 1.5f);
            k = (1.0f - size) / size * k * k;
            tracesurface_raise(s, bsdfwide_rough, k);
            if (both) {
                tracesurface_raise(s, bsdfwide_weftRough, k);
            }
            if (!ownCoat) {
                tracesurface_raise(s, bsdfwide_coatRough, k);
            }
        }
    }
    float3 coatBump = zero;
    if (ownCoat) {
        float strength = real_of(s[tracesurface_bumps + 1u]);
        tracemap_Bump b = tracesurface_slopeOf(w, s, m, look_word(w, m, material_coatNormalMap), tracesurface_coatUv, strength);
        coatBump = float3(b.x, b.y, b.z);
        float size = b.length;
        if (share > 0.0f) {
            if (tri) {
                size = size / tracemap_triKept(n);
            }
            tracesurface_put(s, bsdfwide_coatRough, tracesurface_widened(real_of(s[bsdfwide_coatRough]), tracesurface_lostSlope(size, strength, share)));
        } else if (size > 0.05f && size < 0.999f) {
            float k = num_min(strength, 1.5f);
            tracesurface_raise(s, bsdfwide_coatRough, (1.0f - size) / size * k * k);
        }
    }
    if (look_word(w, m, worldwide_surveyMap) != 0u) {
        bump = tracesurface_surveyed(w, s, m, bump);
    }
    float woven = real_of(s[bsdfwide_rough]);
    if (scene_word(w, 29u) != 0u) {
        tracefire_char(s, w, m, real_of(s[tracesurface_uv0 + 1u]));
    }
    if (real_of(look_word(w, m, material_textureStrength)) > 0.0f || real_of(s[tracesurface_bumps + 2u]) > 0.0f) {
        bump = vec_add(bump, tracesurface_grained(s, w, m, h, view, e, bits, time));
    }
    bool seasons = (look_word(w, m, worldwide_derived) & worldwide_isWeathered) != 0u;
    float3 p = vec_load(s, bsdfwide_point);
    float wet = real_of(look_word(w, m, material_wetness));
    float stains = real_of(s[tracesurface_bumps + 3u]);
    if (stains > 0.0f || wet > 0.0f) {
        tracegrain_Relief a = tracegrain_relief(vec_mul(p, 2.6f));
        tracegrain_Relief b = tracegrain_relief(vec_mul(p, 11.7f));
        float level = a.v + 0.31f * b.v;
        float k = num_clamp01(0.45f + level) * stains;
        tracesurface_tintBase(s, vec_mix(float3(1.0f, 1.0f, 1.0f), float3(0.79f, 0.66f, 0.41f), k));
        tracesurface_put(s, bsdfwide_rough, num_mix(real_of(s[bsdfwide_rough]), 0.87f, k));
        bump = vec_add(bump, tracegrain_slope(s, (a.x + 0.31f * b.x) * k * 0.24f, (a.y + 0.31f * b.y) * k * 0.24f));
        if (seasons) {
            bump = traceweather_apply(s, w, m, p, n, width, bump);
        }
        float source = 1.0f - tracegrain_smooth(-0.15f, 0.28f, level);
        uint map = look_word(w, m, material_wetnessMap);
        if (map != 0u) {
            float3 c = float3(0.0f, 0.0f, 0.0f);
            if (look_word(w, m, material_wetnessMeshUv) != 0u) {
                c = tracemap_color(tracemap_tap(w, map, tracesurface_spread(s, view, 1.0f, real_of(view[tracesurface_mapPixel]))));
            } else {
                c = tracesurface_colorMap(w, s, map, tracesurface_mapsUv);
            }
            source = c.x;
        }
        float water = wet * source;
        tracesurface_put(s, bsdfwide_water, water);
        k = num_clamp01(water);
        if (k > 0.0f) {
            vec_store(s, bsdfwide_base, vec_mul(vec_load(s, bsdfwide_base), 1.0f - 0.6f * k));
            tracesurface_put(s, bsdfwide_rough, num_mix(real_of(s[bsdfwide_rough]), 0.39f, k));
        }
        if (water > 0.45f) {
            k = tracegrain_smooth(0.45f, 0.95f, water);
            bump = vec_mul(bump, 1.0f - k);
            if (!ownCoat) {
                tracesurface_put(s, bsdfwide_coatRough, num_mix(real_of(s[bsdfwide_coatRough]), clean, k));
            }
            if (real_of(s[bsdfwide_coatWiden]) > 0.0f) {
                float r = real_of(s[bsdfwide_coatRough]);
                tracesurface_put(s, bsdfwide_coatWiden, num_min(real_of(s[bsdfwide_coatWiden]), num_max(0.0f, r * r * r * r - clean * clean * clean * clean)));
            }
        }
    } else if (seasons) {
        bump = traceweather_apply(s, w, m, p, n, width, bump);
    }
    float3 x = vec_load(s, bsdfwide_frame);
    float3 y = vec_load(s, bsdfwide_frame + 3u);
    if (vec_dot(bump, bump) > 0.0f) {
        float3 t = vec_unit(vec_add(n, bump));
        if (vec_dot(t, d) < -1e-05f) {
            tracesurface_frameAt(s, bsdfwide_frame, t, x, y);
        }
    }
    if (ownCoat) {
        float k = 0.0f - vec_dot(coatBump, d);
        if (k < 0.0f) {
            coatBump = vec_mul(coatBump, num_min(1.0f, 0.8f * vec_dot(n, d) / k));
        }
        tracesurface_frameAt(s, bsdfwide_coatFrame, vec_unit(vec_add(n, coatBump)), x, y);
    } else {
        for (uint i = 0u; i < 9u; i++) {
            s[bsdfwide_coatFrame + i] = s[bsdfwide_frame + i];
        }
    }
    if (both) {
        tracesurface_put(s, bsdfwide_weftRough, num_clamp01(real_of(s[bsdfwide_weftRough]) + real_of(s[bsdfwide_rough]) - woven));
    }
    tracesurface_clipBase(s);
}

template <typename S_, typename W_, typename VIEW_>
static void tracesurface_ball(S_ s, W_ w, worldcast_Hit h, float3 o, float3 d, float time, VIEW_ view) {
    uint m = s[bsdfwide_look];
    uint item = scene_word(w, 20u) + h.triangle * 20u;
    worldcast_Ray r = worldcast_inward(w, h.object, o, d, time);
    float k = time - 0.5f;
    float3 c = vec_add(vec_load(w, item), vec_mul(vec_load(w, item + 5u), k));
    float3 p = float3(r.ox + r.dx * h.t - c.x, r.oy + r.dy * h.t - c.y, r.oz + r.dz * h.t - c.z);
    float radius = real_of(w[item + 3u]);
    float stretch = real_of(w[item + 8u]);
    float3 axis = vec_load(w, item + 9u);
    k = vec_dot(p, axis);
    float3 q = vec_unit(vec_add(vec_sub(p, vec_mul(axis, k)), vec_mul(axis, k / stretch)));
    k = vec_dot(q, axis);
    float3 flat = vec_sub(q, vec_mul(axis, k));
    p = vec_mul(vec_add(flat, vec_mul(axis, k * stretch)), radius);
    float3 n0 = vec_unit(vec_add(flat, vec_mul(axis, k / stretch)));
    float3 local = vec_add(c, p);
    vec_store(s, bsdfwide_point, worldcast_outward(w, h.object, local, time));
    w.touch(vec_load(s, bsdfwide_point), radius);
    vec_store(s, bsdfwide_local, local);
    float3 n = vec_unit(worldcast_normalOut(w, h.object, n0, time));
    s[bsdfwide_front] = 1u;
    if (vec_dot(n, d) > 0.0f) {
        n = tracesurface_negate(n);
        s[bsdfwide_front] = 0u;
    }
    vec_store(s, bsdfwide_geometric, n);
    vec_store(s, bsdfwide_level, n);
    s[bsdfwide_water] = look_word(w, m, material_wetness);
    tracesurface_tintBase(s, vec_load(w, item + 12u));
    float3 turn = vec_load(w, item + 15u);
    k = real_of(w[item + 18u]);
    float3 nl = tracesurface_spin(tracesurface_negate(turn), k, n0);
    float r2 = nl.x * nl.x + nl.z * nl.z;
    float sine = sqrt(r2);
    float3 tl = float3(1.0f, 0.0f, 0.0f);
    if (r2 > 1e-12f) {
        tl = float3(nl.z / sine, 0.0f, 0.0f - nl.x / sine);
    }
    float3 tx = tracesurface_turned(w, h.object, tracesurface_spin(turn, k, tl), time);
    float3 ty = tracesurface_turned(w, h.object, tracesurface_spin(turn, k, vec_cross(nl, tl)), time);
    tracesurface_frameAt(s, bsdfwide_frame, n, tx, ty);
    for (uint i = 0u; i < 9u; i++) {
        s[bsdfwide_coatFrame + i] = s[bsdfwide_frame + i];
    }
    if ((look_word(w, m, worldwide_derived) & worldwide_isPlain) == 0u) {
        float u = 0.0f;
        if (r2 > 1e-12f) {
            u = num_atan2(0.0f - nl.z, nl.x) * 0.15915494309189535f;
            if (u < 0.0f) {
                u = u + 1.0f;
            }
        }
        tracesurface_put(s, tracesurface_uv0, u);
        tracesurface_put(s, tracesurface_uv0 + 1u, 1.0f - num_acos(num_clamp(nl.y, -1.0f, 1.0f)) * 0.3183098861837907f);
        float big = radius * real_of(w[scene_word(w, 14u) + h.object * worldwide_objectSize + worldwide_objectLongest]);
        float3 x = vec_load(s, bsdfwide_frame);
        float3 y = vec_load(s, bsdfwide_frame + 3u);
        vec_store(s, tracesurface_edgeA, x);
        vec_store(s, tracesurface_edgeB, y);
        tracesurface_put(s, tracesurface_uvA, 0.15915494309189535f / (num_max(big, 1e-09f) * num_max(sine, 0.02f)));
        s[tracesurface_uvA + 1u] = 0u;
        s[tracesurface_uvB] = 0u;
        tracesurface_put(s, tracesurface_uvB + 1u, 0.3183098861837907f / num_max(big, 1e-09f));
        vec_store(s, tracesurface_wayAt, d);
        tracesurface_maps(s, w, m, view, false, true, n0, true, time);
        tracesurface_dress(s, w, m, h, view, 0u, 0u, time);
    }
    tracesurface_clipBase(s);
    tracesurface_put(s, bsdfwide_rough, num_clamp01(real_of(s[bsdfwide_rough])));
}

template <typename W_>
static float3 tracesurface_lerp3(W_ w, uint at, uint step, float u, float v) {
    float a = 1.0f - u - v;
    return float3(real_of(w[at]) * a + real_of(w[at + step]) * u + real_of(w[at + 2u * step]) * v, real_of(w[at + 1u]) * a + real_of(w[at + step + 1u]) * u + real_of(w[at + 2u * step + 1u]) * v, real_of(w[at + 2u]) * a + real_of(w[at + step + 2u]) * u + real_of(w[at + 2u * step + 2u]) * v);
}

template <typename S_, typename W_>
static void tracesurface_shift(S_ s, W_ w, uint e, worldcast_Hit h) {
    float q = 1.0f - h.u - h.v;
    uint at = e + worldwide_extraDelta;
    float dr = real_of(w[at]) * q + real_of(w[at + 2u]) * h.u + real_of(w[at + 4u]) * h.v;
    float dm = real_of(w[at + 1u]) * q + real_of(w[at + 3u]) * h.u + real_of(w[at + 5u]) * h.v;
    if ((dr == 0.0f) && (dm == 0.0f)) {
        return;
    }
    tracesurface_put(s, bsdfwide_rough, num_clamp01(real_of(s[bsdfwide_rough]) + dr));
    if (real_of(s[bsdfwide_weftShare]) > 0.0f) {
        tracesurface_put(s, bsdfwide_weftRough, num_clamp01(real_of(s[bsdfwide_weftRough]) + dr));
    }
    tracesurface_put(s, bsdfwide_metal, num_clamp01(real_of(s[bsdfwide_metal]) + dm));
}

static float3 bsdffiber_across(float3 n) {
    if (num_abs(n.y) < 0.99f) {
        return vec_unit(float3(n.z, 0.0f, 0.0f - n.x));
    }
    return vec_unit(float3(0.0f, n.z, 0.0f - n.y));
}

static float3 bsdffiber_radial(float3 axis, float3 view) {
    float3 x = vec_cross(axis, view);
    if (vec_dot(x, x) > 1e-14f) {
        return vec_unit(vec_cross(x, axis));
    }
    return bsdffiber_across(axis);
}

static float bsdffiber_nearestWhole(float x) {
    return num_floor(x + 0.5f);
}

static float bsdffiber_impact(float3 axis, float3 view, float3 r, float3 edge, float turn) {
    float3 side = vec_cross(bsdffiber_radial(axis, view), axis);
    float3 facet = vec_cross(axis, edge);
    float h = vec_dot(r, side);
    if (vec_dot(facet, facet) <= 0.0f || turn <= 1.1920928955078125e-07f) {
        return h;
    }
    facet = vec_unit(facet);
    if (vec_dot(facet, r) < 0.0f) {
        facet = vec_mul(facet, -1.0f);
    }
    float wide = 2.0f * num_asin(num_min(0.5f * turn, 0.8660254037844386f));
    float a = num_acos(num_clamp(vec_dot(side, facet), -1.0f, 1.0f));
    float x = a - 0.5f * wide;
    float y = num_pi() - a - 0.5f * wide;
    float right = num_cos(x - wide * bsdffiber_nearestWhole(x / wide));
    float left = num_cos(y - wide * bsdffiber_nearestWhole(y / wide));
    return (2.0f * h + left - right) / (right + left);
}

static float tracesurface_uniform(uint x) {
    uint k = (x ^ (x >> 16u)) * 0x7FEB352Du & 0xFFFFFFFFu;
    k = (k ^ (k >> 15u)) * 0x846CA68Bu & 0xFFFFFFFFu;
    return (float((k ^ (k >> 16u)) >> 9u) + 0.5f) * 1.1920928955078125e-07f;
}

template <typename S_, typename W_>
static void tracesurface_pigment(S_ s, W_ w, uint m, float u, float v) {
    float dense = 1.0f + 0.12f * (1.0f - num_clamp01(v));
    float a = real_of(look_word(w, m, material_melaninRandom));
    float b = real_of(look_word(w, m, material_roughnessRandom));
    if (a > 0.0f || b > 0.0f) {
        uint key = uint(num_max(0.0f, u) * 4096.0f);
        dense = dense * num_exp((2.0f * tracesurface_uniform(key) - 1.0f) * a);
        tracesurface_put(s, bsdfwide_rough, real_of(s[bsdfwide_rough]) * (1.0f + b * (2.0f * tracesurface_uniform(key ^ 0x9E3779B9u) - 1.0f)));
    }
    float e = sqrt(dense);
    for (uint i = 0u; i < 3u; i++) {
        tracesurface_put(s, bsdfwide_base + i, num_pow(num_max(num_clamp01(real_of(s[bsdfwide_base + i])), 1e-10f), e));
    }
}

template <typename S_, typename W_>
static void tracesurface_hair(S_ s, W_ w, uint m, worldcast_Hit h, uint e, float time, bool sweeps, bool shown, float3 face, float3 raw, float3 d) {
    float3 view = tracesurface_negate(d);
    float3 g = vec_load(s, bsdfwide_geometric);
    bool entry = vec_dot(face, view) >= 0.0f;
    float3 n = vec_load(s, bsdfwide_level);
    if (s[bsdfwide_front] == 0u) {
        n = tracesurface_negate(n);
    }
    float ua = 0.0f;
    float va = 0.0f;
    float ub = 0.0f;
    float vb = 0.0f;
    float uc = 0.0f;
    float vc = 0.0f;
    if (e != 0u) {
        ua = real_of(w[e]);
        va = real_of(w[e + 1u]);
        ub = real_of(w[e + 2u]);
        vb = real_of(w[e + 3u]);
        uc = real_of(w[e + 4u]);
        vc = real_of(w[e + 5u]);
    }
    uint x = 0u;
    uint y = 1u;
    if (vb == vc) {
        x = 2u;
    } else if (va == vc) {
        y = 2u;
    }
    float3 edge = vec_sub(tracesurface_corner(w, h, x, time, sweeps, false), tracesurface_corner(w, h, y, time, sweeps, false));
    if (shown) {
        edge = tracesurface_turned(w, h.object, edge, time);
    }
    float turn = vec_length(vec_sub(tracesurface_corner(w, h, x, time, sweeps, true), tracesurface_corner(w, h, y, time, sweeps, true)));
    float radius = vec_length(edge) / num_max(0.125f, turn);
    float cross = 0.0f;
    float3 axis = vec_load(s, bsdfwide_frame + 3u);
    s[bsdfwide_bed] = 0u;
    bool lone = (va == vb) || (vb == vc) || (va == vc);
    if ((va == vb) && (vb == vc)) {
        axis = g;
        if (entry != (va > 0.5f)) {
            axis = tracesurface_negate(g);
        }
    } else if ((turn > 0.0f && lone) && ((ua == ub) || (ub == uc) || (ua == uc))) {
        float k = vec_length(raw);
        if (!entry) {
            k = 0.0f - k;
        }
        cross = bsdffiber_impact(axis, view, vec_mul(n, k), edge, turn);
    } else {
        radius = 1e-30f;
        s[bsdfwide_bed] = 1u;
        float3 z = vec_load(s, bsdfwide_frame + 6u);
        float3 v = vec_sub(vec_mul(vec_load(s, tracesurface_edgeB), real_of(s[tracesurface_uvA])), vec_mul(vec_load(s, tracesurface_edgeA), real_of(s[tracesurface_uvB])));
        v = vec_sub(v, vec_mul(z, vec_dot(v, z)));
        if (vec_dot(v, v) > 1e-24f) {
            v = vec_unit(v);
            if (vec_dot(axis, v) < 0.0f) {
                v = tracesurface_negate(v);
            }
            axis = v;
            float3 t = vec_cross(axis, z);
            if (vec_dot(t, vec_load(s, bsdfwide_frame)) < 0.0f) {
                t = tracesurface_negate(t);
            }
            vec_store(s, bsdfwide_frame, t);
        }
    }
    s[bsdfwide_front] = 0u;
    if (entry) {
        s[bsdfwide_front] = 1u;
    } else {
        radius = 0.0f - radius;
    }
    vec_store(s, bsdfwide_frame + 3u, axis);
    for (uint i = 0u; i < 9u; i++) {
        s[bsdfwide_coatFrame + i] = s[bsdfwide_frame + i];
    }
    tracesurface_put(s, bsdfwide_strand, num_clamp(cross, -1.0f, 1.0f));
    tracesurface_put(s, bsdfwide_strand + 1u, radius);
    float a = real_of(look_word(w, m, material_anisotropy));
    tracesurface_put(s, bsdfwide_around, 0.3f);
    if (a > 0.0f) {
        tracesurface_put(s, bsdfwide_around, num_max(0.1f, a));
    }
    s[bsdfwide_lock] = 0u;
    if ((look_word(w, m, material_hair) != 0u) && !(real_of(look_word(w, m, material_printMix)) > 0.0f)) {
        if (look_word(w, m, material_dualScattering) != 0u) {
            s[bsdfwide_lock] = 1u;
        }
        if (w[scene_word(w, 14u) + h.object * worldwide_objectSize + worldwide_objectGroom] != 0u) {
            tracesurface_pigment(s, w, m, ua, real_of(s[tracesurface_uvB]));
        }
    }
    tracesurface_clipBase(s);
    tracesurface_put(s, bsdfwide_rough, num_clamp01(real_of(s[bsdfwide_rough])));
    s[bsdfwide_metal] = 0u;
    s[bsdfwide_coat] = 0u;
}

template <typename S_, typename W_, typename VIEW_>
far_call static void tracesurface_read(S_ s, W_ w, worldcast_Hit h, float3 o, float3 d, float time, VIEW_ view, bool relief) {
    uint m = worldcast_lookOf(w, h);
    tracesurface_begin(s, w, m, h, view);
    uint rec = scene_word(w, 14u) + h.object * worldwide_objectSize;
    if (w[rec] == 2u) {
        tracesurface_ball(s, w, h, o, d, time, view);
        return;
    }
    uint bits = tracesurface_bitsOf(w, h.triangle);
    bool sweeps = (bits & worldwide_hasSweep) != 0u;
    bool shown = w[rec] == 1u;
    float3 a = tracesurface_corner(w, h, 0u, time, sweeps, false);
    float3 b = vec_sub(tracesurface_corner(w, h, 1u, time, sweeps, false), a);
    float3 c = vec_sub(tracesurface_corner(w, h, 2u, time, sweeps, false), a);
    float3 na = tracesurface_corner(w, h, 0u, time, sweeps, true);
    float3 nb = tracesurface_corner(w, h, 1u, time, sweeps, true);
    float3 nc = tracesurface_corner(w, h, 2u, time, sweeps, true);
    float q = 1.0f - h.u - h.v;
    float3 raw = float3(na.x * q + nb.x * h.u + nc.x * h.v, na.y * q + nb.y * h.u + nc.y * h.v, na.z * q + nb.z * h.u + nc.z * h.v);
    float3 p = vec_add(a, vec_add(vec_mul(b, h.u), vec_mul(c, h.v)));
    float3 n = raw;
    float3 local = p;
    if (shown) {
        p = worldcast_outward(w, h.object, local, time);
        n = worldcast_normalOut(w, h.object, raw, time);
        b = tracesurface_turned(w, h.object, b, time);
        c = tracesurface_turned(w, h.object, c, time);
    } else {
        worldcast_Ray r = worldcast_inward(w, h.object, p, d, time);
        local = float3(r.ox, r.oy, r.oz);
    }
    float3 g = vec_unit(vec_cross(b, c));
    n = vec_unit(n);
    if (vec_dot(n, n) < 0.5f) {
        n = g;
    }
    bool entry = vec_dot(g, d) <= 0.0f;
    s[bsdfwide_front] = 1u;
    if (vec_dot(n, d) > 0.0f) {
        n = tracesurface_negate(n);
        s[bsdfwide_front] = 0u;
    }
    float3 face = g;
    if (!entry) {
        g = tracesurface_negate(g);
    }
    vec_store(s, bsdfwide_point, p);
    w.touch(vec_load(s, bsdfwide_point), max(peak(abs(b)), peak(abs(c))));
    vec_store(s, bsdfwide_local, local);
    vec_store(s, bsdfwide_geometric, g);
    vec_store(s, bsdfwide_level, n);
    bool plain = (look_word(w, m, worldwide_derived) & worldwide_isPlain) != 0u;
    if (((bits == 0u) && plain) && (real_of(look_word(w, m, material_anisotropy)) == 0.0f)) {
        tracesurface_frameAt(s, bsdfwide_frame, n, float3(0.0f, 0.0f, 0.0f), n);
        for (uint i = 0u; i < 9u; i++) {
            s[bsdfwide_coatFrame + i] = s[bsdfwide_frame + i];
        }
        tracesurface_clipBase(s);
        return;
    }
    uint e = 0u;
    if (bits != 0u) {
        e = scene_word(w, 9u) + h.triangle * scene_word(w, 16u);
    }
    for (uint i = tracesurface_uv0; i < tracesurface_edgeA; i++) {
        s[i] = 0u;
    }
    vec_store(s, tracesurface_edgeA, b);
    vec_store(s, tracesurface_edgeB, c);
    vec_store(s, tracesurface_wayAt, d);
    if ((bits & worldwide_hasUv) != 0u) {
        for (uint i = 0u; i < 2u; i++) {
            s[tracesurface_uv0 + i] = word_of(real_of(w[e + i]) * q + real_of(w[e + 2u + i]) * h.u + real_of(w[e + 4u + i]) * h.v);
            s[tracesurface_uvA + i] = word_of(real_of(w[e + 2u + i]) - real_of(w[e + i]));
            s[tracesurface_uvB + i] = word_of(real_of(w[e + 4u + i]) - real_of(w[e + i]));
        }
    }
    float ua = real_of(s[tracesurface_uvA]);
    float va = real_of(s[tracesurface_uvA + 1u]);
    float ub = real_of(s[tracesurface_uvB]);
    float vb = real_of(s[tracesurface_uvB + 1u]);
    float det = ua * vb - va * ub;
    float3 tx = vec_sub(vec_mul(b, vb), vec_mul(c, va));
    if (det < 0.0f) {
        tx = tracesurface_negate(tx);
    }
    float3 ty = vec_mul(vec_sub(vec_mul(c, ua), vec_mul(b, ub)), det);
    if ((bits & worldwide_hasTangent) != 0u) {
        float3 t = tracesurface_lerp3(w, e + worldwide_extraTangent, 4u, h.u, h.v);
        if (vec_dot(t, t) > 1e-12f) {
            tx = t;
            if (shown) {
                tx = tracesurface_turned(w, h.object, t, time);
            }
            ty = vec_mul(vec_cross(n, tx), real_of(w[e + worldwide_extraTangent + 3u]));
            if (s[bsdfwide_front] == 0u) {
                ty = tracesurface_negate(ty);
            }
        }
    }
    tracesurface_frameAt(s, bsdfwide_frame, n, tx, ty);
    if ((bits & worldwide_hasColor) != 0u) {
        tracesurface_tintBase(s, tracesurface_lerp3(w, e + worldwide_extraColor, 3u, h.u, h.v));
    }
    if ((look_word(w, m, worldwide_rock) == 1u) && (look_word(w, m, material_albedoMap) == 0u)) {
        vec_store(s, bsdfwide_base, vec_mul(vec_load(s, bsdfwide_base), real_of(s[tracesurface_uv0])));
    }
    if (plain) {
        if ((bits & worldwide_hasPaint) != 0u) {
            tracesurface_shift(s, w, e, h);
        }
        for (uint i = 0u; i < 9u; i++) {
            s[bsdfwide_coatFrame + i] = s[bsdfwide_frame + i];
        }
        tracesurface_clipBase(s);
        return;
    }
    if (look_word(w, m, material_fiber) == 0u) {
        tracesurface_maps(s, w, m, view, relief, true, raw, shown, time);
        if ((bits & worldwide_hasPaint) != 0u) {
            tracesurface_shift(s, w, e, h);
        }
        tracesurface_dress(s, w, m, h, view, e, bits, time);
        return;
    }
    tracesurface_maps(s, w, m, view, false, false, raw, shown, time);
    if ((bits & worldwide_hasPaint) != 0u) {
        tracesurface_shift(s, w, e, h);
    }
    tracesurface_hair(s, w, m, h, e, time, sweeps, shown, face, raw, d);
}

static float bsdfcloth_gaps(float warp, float weft, float3 x, float3 y, float3 z, float3 d) {
    float dt = vec_dot(d, x);
    float db = vec_dot(d, y);
    float dn = vec_dot(d, z);
    float a = 1.0f;
    float b = 1.0f;
    if (warp > 0.0f) {
        a = num_max(0.0f, 1.0f - warp / sqrt(num_max(1e-12f, dn * dn + db * db)));
    }
    if (weft > 0.0f) {
        b = num_max(0.0f, 1.0f - weft / sqrt(num_max(1e-12f, dn * dn + dt * dt)));
    }
    return a * b;
}

template <typename W_, typename S_, typename VIEW_>
static float tracesurface_weaveGap(W_ w, worldcast_Hit h, float3 o, float3 d, float time, S_ s, VIEW_ view) {
    tracesurface_read(s, w, h, o, d, time, view, false);
    uint m = s[bsdfwide_look];
    return bsdfcloth_gaps(real_of(look_word(w, m, material_coverWarp)), real_of(look_word(w, m, material_coverWeft)), vec_load(s, bsdfwide_frame), vec_load(s, bsdfwide_frame + 3u), vec_load(s, bsdfwide_frame + 6u), d);
}

template <typename W_, typename T_, typename O_, typename Q_, typename S_, typename VIEW_>
far_call static traceveil_Veil traceveil_onward(W_ w, T_ t, O_ o, Q_ q, uint from, S_ s, VIEW_ view, float3 p, float3 d, float far, float time, uint ignore, ulong seed, traceveil_Event e) {
    float end = far * traceveil_endScale;
    if (light_hides(w, t, p, d, end)) {
        return traceveil_dark();
    }
    if ((ignore == 0u) && (plan_word(o, traceplan_simpleShadows) != 0u)) {
        if (worldcast_blocked(w, p, d, end, worldwide_shadow, time)) {
            return traceveil_dark();
        }
        return traceveil_Veil{1.0f, 1.0f, 1.0f, false};
    }
    for (uint i = 0u; i < tracestack_size; i++) {
        q[i] = q[from + i];
    }
    bool clear = plan_word(o, traceplan_clearShadows) != 0u;
    float3 tau = float3(1.0f, 1.0f, 1.0f);
    float3 at = p;
    float gone = 0.0f;
    uint solids = 0u;
    bool skipped = false;
    for (uint step = 0u; step < 32u; step++) {
        worldcast_Hit h = worldcast_nearest(w, at, d, end - gone, worldwide_shadow, time);
        if (!h.found) {
            if (q[0u] > 0u && far < 1e+29f) {
                float3 k = traceveil_part(w, t, tracestack_top(q, 0u), tracestack_lookAt(q, 0u), time, at, d, end - gone, tracevolume_salt(p, seed + step), e);
                tau = vec_scale(tau, k);
            }
            return traceveil_Veil{tau.x, tau.y, tau.z, skipped};
        }
        uint look = worldcast_lookOf(w, h);
        if (t[tracevolume_hullCountAt] > 0u && tracevolume_open(w, look)) {
            float near = 2e-06f * (1.0f + h.t);
            h = tracevolume_solidAt(w, h, at, d, near, num_min(near, end - gone - h.t), worldwide_shadow, time);
            look = worldcast_lookOf(w, h);
        }
        if (q[0u] > 0u) {
            float3 k = traceveil_part(w, t, tracestack_top(q, 0u), tracestack_lookAt(q, 0u), time, at, d, h.t, tracevolume_salt(p, seed + step), e);
            tau = vec_scale(tau, k);
        }
        uint rank = tracestack_rankOf(w, look);
        bool thin = real_of(look_word(w, look, material_thinThickness)) > 0.0f;
        bool lets = (look_word(w, look, material_transparentShadows) != 0u) && real_of(look_word(w, look, material_transmission)) > 0.0f;
        if ((ignore != 0u) && (look_word(w, look, material_shadowGroup) == ignore)) {
            skipped = true;
        } else if ((w[scene_word(w, 14u) + h.object * worldwide_objectSize + worldwide_objectDuty] & worldwide_isShell) != 0u) {
            tau = vec_scale(tau, traceveil_wall(w, look, h.object, d, time));
        } else if (tracevolume_open(w, look)) {
            tracesurface_Side f = tracesurface_side(w, h, at, d, time);
            if (!f.front && (q[0u] == 0u)) {
                tau = vec_scale(tau, traceveil_part(w, t, h.object, look, time, at, d, h.t, tracevolume_salt(p, seed + step), e));
            }
            tracestack_cross(q, 0u, h.object, rank, look, f.front);
            tracevolume_crossOthers(w, t, q, 0u, h.object, vec_add(at, vec_mul(d, h.t)), float3(f.x, f.y, f.z), worldwide_shadow, time);
        } else if (tracestack_solid(w, look) && (lets || (clear && (real_of(look_word(w, look, material_dispersion)) == 0.0f)))) {
            if (thin) {
                solids = solids + 1u;
                if (solids > 8u || !(real_of(look_word(w, look, material_transmission)) > 0.0f)) {
                    return traceveil_dark();
                }
                tau = vec_mul(vec_scale(tau, traceveil_sheet(w, look)), real_of(look_word(w, look, material_transmission)));
            } else {
                tracesurface_Side f = tracesurface_side(w, h, at, d, time);
                bool hidden = tracestack_hidden(q, 0u, h.object, rank, f.front);
                float eta = 1.0f;
                if (!hidden) {
                    eta = tracestack_eta(w, q, 0u, h.object, rank, real_of(look_word(w, look, material_ior)), f.front, 0.0f);
                }
                if (num_abs(eta - 1.0f) >= 0.0001f) {
                    float k = (eta - 1.0f) / (eta + 1.0f);
                    float f0 = k * k;
                    if (lets) {
                        solids = solids + 1u;
                        if (solids > 8u) {
                            return traceveil_dark();
                        }
                        float c = 1.0f - num_clamp01(num_abs(d.x * f.x + d.y * f.y + d.z * f.z));
                        f0 = num_min(f0 + (1.0f - f0) * c * c * c * c * c, 0.92f);
                    }
                    tau = vec_mul(tau, 1.0f - f0);
                }
                if (!f.front && (q[0u] == 0u)) {
                    tau = vec_scale(tau, traceveil_part(w, t, h.object, look, time, at, d, h.t, tracevolume_salt(p, seed + step), e));
                }
                if (!f.front && !hidden) {
                    if (lets) {
                        tau = vec_mul(tau, real_of(look_word(w, look, material_transmission)));
                    }
                    float3 a = vec_load(w, look + material_sigmaA);
                    if ((look_word(w, look, material_volume) == 0u) && a.x + a.y + a.z <= 0.0f) {
                        tau = vec_scale(tau, vec_load(w, look + material_albedo));
                    }
                }
                tracestack_cross(q, 0u, h.object, rank, look, f.front);
            }
        } else if (real_of(look_word(w, look, material_coverWarp)) > 0.0f || real_of(look_word(w, look, material_coverWeft)) > 0.0f) {
            tau = vec_mul(tau, tracesurface_weaveGap(w, h, at, d, time, s, view));
        } else {
            return traceveil_dark();
        }
        if (num_max(tau.x, num_max(tau.y, tau.z)) < 1e-06f) {
            return traceveil_dark();
        }
        gone = gone + h.t;
        if (gone + 1e-06f >= end) {
            return traceveil_Veil{tau.x, tau.y, tau.z, skipped};
        }
        at = vec_add(p, vec_mul(d, gone));
    }
    return traceveil_dark();
}

template <typename W_>
static float3 tracepane_beer(W_ w, uint at, float far) {
    return float3(num_exp(0.0f - real_of(w[at + tracepane_sigmaAt]) * far), num_exp(0.0f - real_of(w[at + tracepane_sigmaAt + 1u]) * far), num_exp(0.0f - real_of(w[at + tracepane_sigmaAt + 2u]) * far));
}

static float tracepane_both(float r, float b) {
    return b * (1.0f - r) * (1.0f - r) / num_max(1e-08f, 1.0f - r * r * b * b);
}

template <typename W_>
static float3 tracepane_plate(W_ w, uint at, float ci) {
    float eta = 1.0f / real_of(w[at + tracepane_indexAt]);
    float3 r = tracepane_reflects(w, at, ci, eta);
    float3 b = tracepane_beer(w, at, real_of(w[at + tracepane_legAt]) / num_max(1e-06f, tracepane_bent(ci, eta)));
    return float3(tracepane_both(r.x, b.x), tracepane_both(r.y, b.y), tracepane_both(r.z, b.z));
}

template <typename W_>
static float3 tracepane_through(W_ w, float3 p, float3 d, float far) {
    float3 c = float3(1.0f, 1.0f, 1.0f);
    for (uint i = 0u, i_end = scene_word(w, 28u); i < i_end; i++) {
        uint at = scene_word(w, 27u) + i * worldwide_paneSize;
        float3 n = vec_load(w, at + tracepane_out);
        float ci = 0.0f - vec_dot(n, d);
        if (ci > 0.0f) {
            float3 to = vec_sub(vec_load(w, at + tracepane_origin), p);
            float t = 0.0f - vec_dot(n, to) / ci;
            if ((t > 0.0f && t < far) && tracepane_onFace(w, at, vec_sub(vec_mul(d, t), to))) {
                c = vec_scale(c, tracepane_plate(w, at, ci));
                c = vec_mul(c, tracepane_clean(w, at, vec_add(p, vec_mul(d, t)), ci, 0.0f));
            }
        }
    }
    return c;
}

template <typename W_, typename T_, typename O_, typename Q_, typename S_, typename VIEW_>
far_call static traceveil_Veil traceveil_after(W_ w, T_ t, O_ o, Q_ q, uint from, S_ s, VIEW_ view, float3 p, float3 d, float far, float time, uint ignore, ulong seed, traceveil_Event e) {
    traceveil_Veil v = traceveil_onward(w, t, o, q, from, s, view, p, d, far, time, ignore, seed, e);
    if (scene_word(w, 28u) == 0u) {
        return v;
    }
    float3 c = tracepane_through(w, p, d, far * traceveil_endScale);
    return traceveil_Veil{v.r * c.x, v.g * c.y, v.b * c.z, v.skipped};
}

template <typename W_, typename T_, typename O_, typename Q_, typename S_, typename VIEW_>
static traceveil_Veil traceveil_through(W_ w, T_ t, O_ o, Q_ q, uint from, S_ s, VIEW_ view, float3 p, float3 d, float far, float time, uint ignore, ulong seed) {
    traceveil_Event e = traceveil_Event{0u, 1.0f, 8.0f};
    return traceveil_after(w, t, o, q, from, s, view, p, d, far, time, ignore, seed, e);
}

template <typename W_, typename T_, typename O_, typename P_, typename R_, typename Q_, typename V_>
static float3 tracepath_dusty(W_ w, T_ t, O_ o, P_ p, R_ r, Q_ q, V_ v, float3 x, float3 n, float thick, float a, float b, ulong seed) {
    float3 all = tracepath_gray(0.0f);
    for (uint j = 0u, j_end = scene_word(w, 18u); j < j_end; j++) {
        uint at = light_recordOf(w, j);
        uint kind = lamp_word(w, at, light_kindAt);
        float glow = real_of(lamp_word(w, at, light_scatterAt));
        if ((glow > 0.0f && (kind != 6u)) && (kind != 5u)) {
            float3 spot = vec_add(vec_load(w, at + light_centerAt), vec_add(vec_mul(vec_load(w, at + light_uAt), a - 0.5f), vec_mul(vec_load(w, at + light_vAt), b - 0.5f)));
            float3 start = traceskin_off(w, x, n);
            if (vec_dot(vec_sub(spot, x), n) <= 0.0f) {
                start = traceskin_off(w, vec_sub(x, vec_mul(n, thick)), vec_mul(n, -1.0f));
            }
            float3 to = vec_sub(spot, start);
            float far = vec_length(to);
            if (far > 1e-06f) {
                float3 d = vec_mul(to, 1.0f / far);
                float omega = num_min(num_tau(), num_abs(vec_dot(vec_load(w, at + light_axisAt), d)) * real_of(lamp_word(w, at, light_areaAt)) / (far * far));
                float3 c = light_emitted(w, j, spot, vec_mul(d, -1.0f));
                if (tracepath_peak(c) > 0.0f) {
                    traceveil_Veil e = traceveil_through(w, t, o, q, tracestack_size, r, v, start, d, far, real_of(p[tracepath_time]), lamp_word(w, at, light_ignoreAt), seed + j);
                    float k = omega * glow;
                    all = vec_add(all, float3(c.x * e.r * k, c.y * e.g * k, c.z * e.b * k));
                }
            }
        }
    }
    return vec_mul(all, 0.25f / num_pi());
}

static float3 tracepath_exp3(float3 a, float k) {
    return float3(num_exp(0.0f - a.x * k), num_exp(0.0f - a.y * k), num_exp(0.0f - a.z * k));
}

template <typename W_>
static float3 tracepane_ripple(W_ w, uint at, float3 d, float3 n, float a, float b) {
    float s = real_of(w[at + tracepane_slopeAt]);
    float3 wide = float3(0.0f, 0.0f, 0.0f);
    if (s > 0.0f) {
        bsdf_Pair q = bsdf_disk(b, -2.0f * num_log(num_max(1e-30f, a)));
        float turn = real_of(w[at + tracepane_turnAt]);
        float k = sqrt(1.0f - 0.94f * num_abs(turn));
        float x = q.a * s / k;
        float y = q.b * s * k;
        if (turn < 0.0f) {
            x = q.a * s * k;
            y = q.b * s / k;
        }
        float3 side = vec_unit(vec_load(w, at + tracepane_edgeX));
        wide = vec_add(vec_mul(side, x), vec_mul(vec_cross(n, side), y));
        wide = vec_mul(wide, num_min(1.0f, -0.45f * vec_dot(d, n) / num_max(1e-08f, vec_length(wide))));
    }
    float3 m = vec_unit(vec_add(n, wide));
    return vec_sub(d, vec_mul(m, 2.0f * vec_dot(d, m)));
}

template <typename W_>
far_call static bool tracepath_averted(W_ w, uint object, uint duty, float3 d, float when) {
    return ((duty & worldwide_isFrontOnly) != 0u) && vec_dot(worldcast_poseAxis(w, object, 2u, when), d) >= 0.0f;
}

template <typename V_, typename P_>
static void tracepath_view(V_ v, P_ p, float3 d, uint event, float wide, float sharp) {
    v[tracesurface_pixel] = word_of(wide);
    v[tracesurface_mapPixel] = word_of(wide);
    if (event == 0u) {
        for (uint i = 0u; i < 9u; i++) {
            v[i] = p[tracepath_camera + tracelens_right + i];
        }
        float k = sharp * num_max(0.0f, vec_dot(d, vec_load(p, tracepath_camera + tracelens_forward)));
        if (k < 1.0f && (p[tracepath_maskAt] == worldwide_primary)) {
            v[tracesurface_mapPixel] = word_of(wide * k);
        }
        return;
    }
    float3 x = tracesurface_across(d);
    vec_store(v, tracesurface_right, x);
    vec_store(v, tracesurface_up, vec_cross(d, x));
    vec_store(v, tracesurface_forward, d);
}

template <typename W_>
static float tracepath_shown(W_ w, uint object) {
    return 1.0f - real_of(w[scene_word(w, 14u) + object * worldwide_objectSize + worldwide_objectLoss]);
}

static float trace_balance(float a, float b) {
    float r = b / num_max(1e-30f, a);
    return 1.0f / (1.0f + r * r);
}

template <typename W_, typename T_>
static light_Glow light_disk(W_ w, T_ t, uint k, float3 way) {
    uint id = t[t[light_tableSuns] + k];
    uint at = light_recordOf(w, id);
    float cosine = real_of(lamp_word(w, at, light_innerAt));
    if (-vec_dot(way, vec_load(w, at + light_axisAt)) < cosine) {
        return light_Glow{0.0f, 0.0f, 0.0f, 0.0f};
    }
    float3 c = vec_mul(vec_load(w, at + light_powerAt), 1.0f / (num_pi() * (1.0f - cosine) * (1.0f + cosine)));
    return light_Glow{c.x, c.y, c.z, real_of(t[light_tableHead + id]) / (num_tau() * (1.0f - cosine))};
}

template <typename W_, typename T_, typename O_, typename PLATE_, typename P_>
far_call static void tracepath_escape(W_ w, T_ t, O_ o, PLATE_ plate, P_ p, float3 d, bool last, bool first, uint x) {
    float3 c = tracepath_gray(0.0f);
    float from0 = real_of(p[tracepath_pdf]);
    bool shown = first && plate.len > 0u;
    if (shown) {
        c = vec_load(plate, 8u + x * 3u);
    } else {
        if (!last) {
            c = vec_load(o, traceplan_sky);
            float3 z = vec_load(o, traceplan_zenith);
            if (z.x + z.y + z.z > 0.0f) {
                c = vec_add(c, vec_mul(z, num_pow(num_clamp01(d.y), real_of(plan_word(o, traceplan_skyPower)))));
            }
        }
        if (scene_word(w, 24u) != 0u) {
            light_Glow e = lightdome_look(w, real_of(t[light_tableDome]), d);
            float k = 1.0f;
            if (from0 > 0.0f) {
                k = trace_balance(from0, e.density);
            }
            c = float3(c.x + e.r * k, c.y + e.g * k, c.z + e.b * k);
        }
    }
    float3 a = vec_load(p, tracepath_weight);
    float3 all = vec_scale(a, c);
    tracepath_shine(p, 0u, all);
    for (uint i = 0u, i_end = t[light_tableSunCount]; i < i_end; i++) {
        light_Glow e = light_disk(w, t, i, d);
        if (e.r + e.g + e.b > 0.0f) {
            float k = 1.0f;
            if (from0 > 0.0f) {
                k = trace_balance(from0, e.density);
            }
            c = vec_scale(a, float3(e.r * k, e.g * k, e.b * k));
            all = vec_add(all, c);
            tracepath_shine(p, lamp_word(w, light_recordOf(w, t[t[light_tableSuns] + i]), light_groupAt), c);
        }
    }
    if (first && (p[tracepath_maskAt] == worldwide_primary)) {
        vec_store(p, tracepath_skyLight, all);
    }
}

template <typename W_, typename T_, typename O_, typename PLATE_, typename P_, typename R_, typename V_>
far_call static bool tracepath_source(W_ w, T_ t, O_ o, PLATE_ plate, P_ p, R_ r, V_ v, float3 a, float3 d, worldcast_Hit h, light_Met m, float3 gain, float wide, bool open) {
    if (m.found) {
        uint at = light_recordOf(w, m.light);
        float3 e = light_emitted(w, m.light, tracepath_along(a, d, m.t), vec_mul(d, -1.0f));
        tracepath_shine(p, lamp_word(w, at, light_groupAt), vec_scale(gain, vec_mul(e, real_of(lamp_word(w, at, light_glossAt)))));
        return true;
    }
    if (h.found) {
        uint look = worldcast_lookOf(w, h);
        float3 e = vec_load(w, look + material_emission);
        uint duty = w[scene_word(w, 14u) + h.object * worldwide_objectSize + worldwide_objectDuty];
        if ((duty & worldwide_isCard) != 0u) {
            if (!(tracepath_peak(e) > 0.0f)) {
                return false;
            }
            if (tracepath_averted(w, h.object, duty, d, real_of(p[tracepath_time]))) {
                return true;
            }
            if (look_word(w, look, material_emissiveMap) != 0u) {
                tracepath_view(v, p, d, 1u, wide, 1.0f);
                tracesurface_read(r, w, h, a, d, real_of(p[tracepath_time]), v, false);
                e = vec_load(r, bsdfwide_emission);
            }
            tracepath_shine(p, look_word(w, look, material_lightGroup), vec_scale(gain, vec_mul(e, tracepath_shown(w, h.object))));
            return true;
        }
        if (real_of(look_word(w, look, material_ior)) > 1.0f || (look_word(w, look, material_emissiveMap) != 0u) || !(tracepath_peak(e) > 0.0f)) {
            return false;
        }
        tracepath_shine(p, look_word(w, look, material_lightGroup), vec_scale(gain, e));
        return true;
    }
    if (!open) {
        return false;
    }
    float3 held = vec_load(p, tracepath_weight);
    uint before = p[tracepath_pdf];
    p[tracepath_pdf] = 0u;
    vec_store(p, tracepath_weight, gain);
    tracepath_escape(w, t, o, plate, p, d, false, false, 0u);
    vec_store(p, tracepath_weight, held);
    p[tracepath_pdf] = before;
    return true;
}

template <typename W_, typename T_, typename O_, typename PLATE_, typename P_, typename R_, typename V_>
far_call static bool tracepath_pure(W_ w, T_ t, O_ o, PLATE_ plate, P_ p, R_ r, V_ v, float3 a, float3 d, float3 gain, float walked) {
    if (((scene_word(w, 13u) & worldwide_hasVolume) != 0u) || scene_word(w, 26u) + scene_word(w, 29u) > 0u) {
        return false;
    }
    uint mask = worldwide_indirect;
    worldcast_Hit h = worldcast_nearest(w, a, d, 1e+30f, mask, real_of(p[tracepath_time]));
    light_Met m = light_nearest(w, t, a, d, h.t, mask);
    tracepane_Met pane = tracepane_nearest(w, a, d, m.t);
    if (pane.at != 0u) {
        return false;
    }
    if ((h.found || m.found) && traceair_foggy(o)) {
        return false;
    }
    float k = 1.0f;
    if (traceair_hazy(o)) {
        k = traceair_left(o, a, d, num_min(h.t, m.t), tracepath_saltOf(p, 0x62u));
    }
    return tracepath_source(w, t, o, plate, p, r, v, a, d, h, m, vec_mul(gain, k), real_of(p[tracepath_spread]) * (walked + h.t), true);
}

template <typename W_, typename T_, typename O_, typename DIGITS_, typename PLATE_, typename P_, typename R_, typename Q_, typename V_>
far_call static float tracepath_window(W_ w, T_ t, O_ o, DIGITS_ digits, PLATE_ plate, P_ p, R_ r, Q_ q, V_ v, uint event, uint turn, tracepane_Met f, float walked) {
    ulong salt = tracepath_saltOf(p, 0x9a7e0000u + event * 32u + turn);
    uint at = f.at;
    float3 d = vec_load(p, tracepath_way);
    float3 x = tracepath_along(vec_load(p, tracepath_from), d, f.t);
    float3 n = vec_load(w, at + tracepane_out);
    bool entry = vec_dot(d, n) < 0.0f;
    if (!entry) {
        n = vec_mul(n, -1.0f);
    }
    float ci = num_clamp01(0.0f - vec_dot(n, d));
    float index = real_of(w[at + tracepane_indexAt]);
    float inv = 1.0f / index;
    float eta = index;
    if (entry) {
        eta = inv;
    }
    float ct = tracepane_bent(ci, eta);
    float outerCos = ct;
    if (entry) {
        outerCos = ci;
    }
    float3 rho = tracepath_gray(1.0f);
    if (ct > 0.0f) {
        rho = tracepane_reflects(w, at, outerCos, inv);
    }
    float3 m = tracepath_mirror(d, n);
    float3 on = vec_add(vec_mul(d, eta), vec_mul(n, eta * ci - ct));
    float gap = f.t;
    if (!entry) {
        gap = f.t * inv;
    }
    float done = walked + gap;
    float3 sigma = vec_load(w, at + tracepane_sigmaAt);
    float3 k = vec_load(p, tracepath_weight);
    if (entry && real_of(w[at + tracepane_dustAt]) > 0.0f) {
        float kept = tracepane_clean(w, at, x, ci, done * real_of(p[tracepath_spread]));
        if ((event == 0u) && kept < 1.0f) {
            float3 c = tracepath_dusty(w, t, o, p, r, q, v, x, n, real_of(w[at + tracepane_legAt]), traceskin_chance(salt, 1u), traceskin_chance(salt, 2u), salt);
            c = vec_scale(vec_scale(k, c), vec_mul(vec_load(w, at + tracepane_colorAt), 1.0f - kept));
            tracepath_shine(p, 0u, c);
            if (p[tracepath_maskAt] == worldwide_primary) {
                vec_store(p, tracepath_airLight, vec_add(vec_load(p, tracepath_airLight), c));
            }
        }
        k = vec_mul(k, kept);
    }
    if (!entry) {
        k = vec_scale(k, tracepath_exp3(sigma, f.t));
    }
    float choose = traceskin_chance(salt, 0u);
    bool whole = false;
    float leg = real_of(w[at + tracepane_legAt]) / num_max(1e-06f, ct);
    float3 rear = tracepath_along(x, on, leg);
    float3 back = tracepath_along(rear, tracepath_mirror(on, n), leg);
    if (entry && (w[at + tracepane_broadAt] != 0u)) {
        whole = tracepane_onFace(w, at, vec_sub(rear, vec_load(w, at))) && tracepane_onFace(w, at, vec_sub(back, vec_load(w, at)));
    }
    if (!whole) {
        float odds = num_clamp01(trace_lum(rho.x, rho.y, rho.z));
        bool turns0 = ct <= 0.0f || choose < odds;
        if (turns0) {
            vec_store(p, tracepath_weight, vec_mul(vec_scale(k, rho), 1.0f / num_max(odds, 1e-08f)));
            tracepath_ray(p, traceskin_off(w, x, n), vec_unit(m));
            p[tracepath_maskAt] = worldwide_indirect;
        } else {
            vec_store(p, tracepath_weight, vec_mul(vec_scale(k, vec_sub(tracepath_gray(1.0f), rho)), 1.0f / num_max(1.0f - odds, 1e-08f)));
            tracepath_ray(p, traceskin_off(w, x, vec_mul(n, -1.0f)), vec_unit(on));
        }
        p[tracepath_pdf] = 0u;
        return done;
    }
    if (real_of(w[at + tracepane_slopeAt]) > 0.0f) {
        m = tracepane_ripple(w, at, d, n, traceskin_chance(salt, 3u), traceskin_chance(salt, 4u));
    }
    if ((event == 0u) && (p[tracepath_lidOn] == 0u)) {
        vec_store(p, tracepath_lid, n);
        p[tracepath_lidOn] = 1u;
    }
    float3 beer = tracepath_exp3(sigma, leg);
    float3 left = vec_sub(tracepath_gray(1.0f), rho);
    float3 front = rho;
    float3 pass = vec_scale(vec_scale(left, left), beer);
    float3 ghost = vec_scale(vec_scale(pass, rho), beer);
    float3 tail = vec_scale(vec_scale(vec_scale(left, vec_scale(rho, rho)), beer), beer);
    float3 outer = traceskin_off(w, x, n);
    float3 inner = traceskin_off(w, back, n);
    if (event == 0u) {
        if (tracepath_pure(w, t, o, plate, p, r, v, outer, m, vec_scale(k, front), done)) {
            front = tracepath_gray(0.0f);
        }
        if (tracepath_pure(w, t, o, plate, p, r, v, inner, m, vec_scale(k, ghost), done + 2.0f * leg * inv)) {
            ghost = tracepath_gray(0.0f);
        }
    }
    float a = tracepath_peak(front);
    float b = tracepath_peak(ghost);
    float c = tracepath_peak(pass);
    float e = tracepath_peak(tail);
    float total = a + b + c + e;
    float pick = choose * total;
    if (pick < a + b) {
        bool behind = pick >= a;
        if (behind) {
            vec_store(p, tracepath_weight, vec_mul(vec_scale(k, ghost), total / num_max(1e-20f, b)));
            tracepath_ray(p, inner, m);
            done = done + 2.0f * leg * inv;
        } else {
            vec_store(p, tracepath_weight, vec_mul(vec_scale(k, front), total / num_max(1e-20f, a)));
            tracepath_ray(p, outer, m);
        }
        p[tracepath_maskAt] = worldwide_indirect;
        p[tracepath_pdf] = 0u;
        return done;
    }
    if (pick < a + b + c || !(e > 0.0f)) {
        vec_store(p, tracepath_weight, vec_mul(vec_scale(k, pass), total / num_max(1e-20f, c)));
        tracepath_ray(p, traceskin_off(w, rear, vec_mul(n, -1.0f)), d);
        return done + leg * inv;
    }
    vec_store(p, tracepath_weight, vec_mul(vec_scale(k, tail), total / e));
    tracepath_ray(p, traceskin_off(w, back, vec_mul(n, -1.0f)), vec_unit(on));
    return done + 2.0f * leg * inv;
}

template <typename W_, typename O_, typename P_>
static void tracepath_veil(W_ w, O_ o, P_ p, float ahead, bool first) {
    float3 d = vec_load(p, tracepath_way);
    float3 a = vec_load(p, tracepath_from);
    float before = real_of(p[tracepath_fogDist]);
    float far = ahead;
    if (first) {
        a = tracepath_along(a, d, 0.0f - real_of(p[tracepath_gone]));
        far = far + real_of(p[tracepath_gone]);
        before = 0.0f;
    }
    traceair_Fog f = traceair_fog(w, o, a, d, far, before, real_of(p[tracepath_fogHides]));
    if (f.hides <= 0.0f) {
        return;
    }
    float3 c = vec_scale(vec_load(p, tracepath_weight), float3(f.r * f.hides, f.g * f.hides, f.b * f.hides));
    tracepath_shine(p, 0u, c);
    vec_store(p, tracepath_weight, vec_mul(vec_load(p, tracepath_weight), 1.0f - f.hides));
    float x = real_of(p[tracepath_fogHides]);
    tracepath_put(p, tracepath_fogHides, num_min(real_of(plan_word(o, traceplan_fogMost)), x + (1.0f - x) * f.hides));
    if (first && (p[tracepath_maskAt] == worldwide_primary)) {
        vec_store(p, tracepath_airLight, vec_add(vec_load(p, tracepath_airLight), c));
        vec_store(p, tracepath_through, vec_mul(vec_load(p, tracepath_through), 1.0f - f.hides));
    }
}

template <typename W_>
static float tracevolume_simpler(W_ w, uint look, uint scatters) {
    if (scatters < tracevolume_simpleScatters) {
        return 1.0f;
    }
    float k = real_of(look_word(w, look, material_volumeBackWeight));
    float g = (1.0f - k) * real_of(look_word(w, look, material_volumeG)) - k * real_of(look_word(w, look, material_volumeBackG));
    if (g > 0.05f) {
        return num_max(1.0f - g, 0.05f);
    }
    return 1.0f;
}

template <typename D_>
static float tracepath_roll(D_ d) {
    set_word64(d, tracevolume_key, 40u, num_hash(word64(d, tracevolume_key, 40u) + 0x9E3779B97F4A7C15ul));
    return num_unit(word64(d, tracevolume_key, 40u));
}

template <typename W_>
static uint lightdome_search(W_ w, uint from, uint n, float x) {
    uint low = 0u;
    uint high = n;
    while (low + 1u < high) {
        uint mid = (low + high) / 2u;
        if (real_of(w[from + mid]) <= x) {
            low = mid;
        } else {
            high = mid;
        }
    }
    return low;
}

template <typename OUT_>
static void light_send(OUT_ out, float3 way, float3 power, float far, float density, bool delta) {
    vec_store(out, light_wayAt, way);
    vec_store(out, light_lightAt, power);
    out[light_farAt] = word_of(far);
    out[light_densityAt] = word_of(density);
    out[light_deltaAt] = 0u;
    if (delta) {
        out[light_deltaAt] = 1u;
    }
}

template <typename W_, typename OUT_>
static void lightdome_sample(W_ w, float share, float a, float b, OUT_ out) {
    uint at = scene_word(w, 24u);
    uint wide = w[at + lightdome_wideAt];
    uint y = lightdome_search(w, at + w[at + lightdome_rowsAt], w[at + lightdome_highAt], a);
    uint sums = at + w[at + lightdome_sumsAt] + y * wide;
    uint x = lightdome_search(w, sums, wide, a);
    float low = real_of(w[sums + x]);
    float span = real_of(w[sums + x + 1u]) - low;
    float k = 0.0f;
    if (span > 0.0f) {
        k = num_clamp01((a - low) / span);
    }
    float turn = num_tau() * (0.5f - (float(x) + k) / float(wide)) + real_of(w[at + lightdome_turnAt]);
    uint cosines = at + w[at + lightdome_cosinesAt] + y;
    float mu = num_mix(real_of(w[cosines]), real_of(w[cosines + 1u]), b);
    float r = sqrt(num_max(0.0f, 1.0f - mu * mu));
    float3 way = float3(r * num_sin(turn), mu, r * num_cos(turn));
    float3 c = float3(0.0f, 0.0f, 0.0f);
    if (w[at + lightdome_smoothAt] != 0u) {
        c = lightdome_blend(w, at, (float(x) + k) / float(wide), num_acos(num_clamp(mu, -1.0f, 1.0f)) / num_pi());
    } else {
        c = lightdome_pixel(w, at, x, y);
    }
    light_send(out, way, vec_mul(c, real_of(w[at + lightdome_strengthAt])), 1e+30f, lightdome_densityAt(w, at, x, y, share), false);
    out[light_numberAt] = light_domeLight;
}

template <typename OUT_>
static void light_nothing(OUT_ out) {
    out[light_densityAt] = 0u;
    out[light_numberAt] = light_domeLight;
    out[light_deltaAt] = 0u;
}

static float light_energy(float3 c) {
    return 0.5f * (0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z + num_max(c.x, num_max(c.y, c.z)));
}

static float lighttree_cosLess(float sa, float ca, float sb, float cb) {
    if (ca >= cb) {
        return 1.0f;
    }
    return num_clamp(ca * cb + sa * sb, -1.0f, 1.0f);
}

template <typename W_>
static float light_localWeight(W_ w, uint at, float3 p, float3 n) {
    uint kind = lamp_word(w, at, light_kindAt);
    if ((kind == 5u) || (kind == 7u)) {
        return 0.0f;
    }
    float3 to = vec_sub(vec_load(w, at + light_centerAt), p);
    float d2 = vec_dot(to, to);
    float flux = light_energy(vec_load(w, at + light_powerAt));
    bool point = kind == 6u;
    bool cone = (kind == 4u) || (point && real_of(lamp_word(w, at, light_outerAt)) >= 0.0f);
    bool two = !cone && (lamp_word(w, at, light_frontAt) == 0u);
    bool faces = vec_dot(n, n) > 0.25f;
    float3 axis = vec_load(w, at + light_axisAt);
    float r = real_of(lamp_word(w, at, light_radiusAt));
    float extent = r;
    float depth = r;
    float denom = d2;
    float outer = 0.0f;
    if (cone) {
        outer = real_of(lamp_word(w, at, light_outerAt));
    }
    float edge = outer;
    if (point) {
        denom = denom + real_of(lamp_word(w, at, light_softAt));
    } else {
        float3 u = vec_load(w, at + light_uAt);
        float3 v = vec_load(w, at + light_vAt);
        r = 0.5f * sqrt(vec_dot(u, u) + vec_dot(v, v) + 2.0f * num_abs(vec_dot(u, v)));
        extent = 0.5f * (num_abs(vec_dot(n, u)) + num_abs(vec_dot(n, v)));
        depth = 0.5f * (num_abs(vec_dot(axis, u)) + num_abs(vec_dot(axis, v)));
        flux = flux * real_of(lamp_word(w, at, light_areaAt));
        if ((kind == 2u) || (kind == 3u)) {
            flux = flux * 0.25f;
        }
        float x = real_of(lamp_word(w, at, light_doorUAt));
        float y = real_of(lamp_word(w, at, light_doorVAt));
        if ((cone && outer > 0.0f) && (x > 0.0f || y > 0.0f)) {
            float radius = light_root(1.0f - outer * outer) / outer;
            if (!(x > 0.0f && x < radius)) {
                x = radius;
            }
            if (!(y > 0.0f && y < radius)) {
                y = radius;
            }
            float diagonal = sqrt(1.0f + x * x + y * y);
            edge = num_max(edge, 1.0f / diagonal);
            float area = 4.0f / num_pi() * num_atan(x * y / diagonal);
            flux = flux * sqrt(num_clamp(area / num_max(1e-20f, 2.0f * (1.0f - edge)), 0.0001f, 1.0f));
        }
    }
    float slack = 1e-05f * num_max(1.0f, sqrt(d2) + r);
    if (faces && vec_dot(n, to) + extent <= -slack) {
        return 0.0f;
    }
    if ((!two && (cone || !point)) && depth - vec_dot(axis, to) <= -slack) {
        return 0.0f;
    }
    if (d2 > r * r * 1.0002f && d2 > 1e-20f) {
        float inv = 1.0f / sqrt(d2);
        float3 way = vec_mul(to, inv);
        float su = num_min(1.0f, r * inv);
        float cu = light_root(1.0f - su * su);
        if (!point || cone) {
            float ct = num_clamp(-vec_dot(axis, way), -1.0f, 1.0f);
            if (two) {
                ct = num_abs(ct);
            }
            float send = lighttree_cosLess(light_root(1.0f - ct * ct), ct, su, cu);
            if (send <= edge - 0.0002f) {
                return 0.0f;
            }
            if (!point) {
                flux = flux * num_max(0.0001f, send);
            }
            if (cone) {
                flux = flux * num_max(0.0001f, light_smooth(outer, real_of(lamp_word(w, at, light_innerAt)), send + 0.0002f));
            }
        }
        if (faces) {
            float ci = num_clamp(vec_dot(n, way), -1.0f, 1.0f);
            float receive = lighttree_cosLess(light_root(1.0f - ci * ci), ci, su, cu);
            if (receive <= -0.0002f) {
                return 0.0f;
            }
            flux = flux * num_max(0.0001f, receive);
        }
    }
    return num_clamp(flux / num_max(denom, num_max(0.25f * r * r, 0.0001f)), 1e-28f, 1e+28f);
}

template <typename W_, typename T_>
far_call static lighttree_Pick light_localPick(W_ w, T_ t, float3 p, float3 n, float u, uint target) {
    uint weights[16u] = {};
    float total = 0.0f;
    uint live = 0u;
    for (uint i = 0u, i_end = t[light_tablePicked]; i < i_end; i++) {
        uint id = t[t[light_tableList] + 2u * i];
        float value = light_localWeight(w, light_recordOf(w, id), p, n);
        weights[i] = word_of(value);
        total = total + value;
        if (value > 0.0f) {
            live = live + 1u;
        }
    }
    if (live == 0u) {
        return lighttree_Pick{0u, 0.0f};
    }
    float floor = total * 1e-06f;
    total = total + float(live) * floor;
    float run = 0.0f;
    lighttree_Pick found = lighttree_Pick{0u, 0.0f};
    for (uint i = 0u, i_end = t[light_tablePicked]; i < i_end; i++) {
        float value = real_of(weights[i]);
        if (!(value > 0.0f)) {
            continue;
        }
        uint id = t[t[light_tableList] + 2u * i];
        run = run + value + floor;
        if ((target != light_domeLight) && (target != id)) {
            continue;
        }
        found = lighttree_Pick{id, (value + floor) / total};
        if ((target == id) || run > u * total) {
            return found;
        }
    }
    return found;
}

static float lighttree_below(float u) {
    return num_clamp(u, 0.0f, 0.99999999999f);
}

template <typename T_>
static float lighttree_real(T_ t, uint at) {
    return real_of(t[at]);
}

template <typename B_>
static float lighttree_middle(B_ b, uint at, uint k) {
    return 0.5f * (real_of(b[at + k]) + real_of(b[at + 3u + k]));
}

template <typename T_>
static float lighttree_gap(T_ t, uint at, uint k, float x) {
    return x - num_clamp(x, real_of(t[at + k]), real_of(t[at + 3u + k]));
}

static float lighttree_along(float3 n, float x, float y, float z) {
    return num_abs(n.x) * x + num_abs(n.y) * y + num_abs(n.z) * z;
}

static float lighttree_root(float x) {
    return sqrt(num_max(0.0f, x));
}

static float lighttree_sinLess(float sa, float ca, float sb, float cb) {
    if (ca >= cb) {
        return 0.0f;
    }
    return num_clamp(sa * cb - ca * sb, 0.0f, 1.0f);
}

template <typename T_>
far_call static float lighttree_importance(T_ t, uint at, float3 p, float3 n) {
    float flux = real_of(t[at + 6u]);
    if (!(flux > 0.0f)) {
        return 0.0f;
    }
    float hx = 0.5f * (real_of(t[at + 3u]) - real_of(t[at]));
    float hy = 0.5f * (real_of(t[at + 4u]) - real_of(t[at + 1u]));
    float hz = 0.5f * (real_of(t[at + 5u]) - real_of(t[at + 2u]));
    float r2 = hx * hx + hy * hy + hz * hz;
    float3 to = vec_sub(float3(lighttree_middle(t, at, 0u), lighttree_middle(t, at, 1u), lighttree_middle(t, at, 2u)), p);
    float d2 = vec_dot(to, to);
    float gx = lighttree_gap(t, at, 0u, p.x);
    float gy = lighttree_gap(t, at, 1u, p.y);
    float gz = lighttree_gap(t, at, 2u, p.z);
    float box = gx * gx + gy * gy + gz * gz;
    bool faces = vec_dot(n, n) > 0.25f;
    bool omni = (t[at + 15u] & 2u) != 0u;
    bool two = (t[at + 15u] & 1u) != 0u;
    float slack = 1e-05f * num_max(1.0f, sqrt(d2) + sqrt(r2));
    float above = 0.0f;
    if (faces) {
        above = vec_dot(n, to) + lighttree_along(n, hx, hy, hz);
        if (above <= -slack) {
            return 0.0f;
        }
    }
    float3 axis = vec_load(t, at + 7u);
    float co = real_of(t[at + 10u]);
    float ce = real_of(t[at + 11u]);
    float so = lighttree_root(1.0f - co * co);
    if (((!omni && !two) && co > 0.0f) && ce >= 0.0f) {
        float both = co * ce - so * lighttree_root(1.0f - ce * ce);
        if (both >= 0.0f) {
            float front = lighttree_along(axis, hx, hy, hz) - vec_dot(axis, to);
            if (front <= num_max(0.0f, both - 0.0002f) * sqrt(box) - slack) {
                return 0.0f;
            }
        }
    }
    float sent = 1.0f;
    float taken = 1.0f;
    if (d2 > r2 * 1.0002f && d2 > 1e-20f) {
        float k = 1.0f / sqrt(d2);
        float3 way = vec_mul(to, k);
        float su = num_min(1.0f, sqrt(r2) * k);
        float cu = lighttree_root(1.0f - su * su);
        if (!omni) {
            float ct = -vec_dot(axis, way);
            if (two) {
                ct = num_abs(ct);
            }
            ct = num_clamp(ct, -1.0f, 1.0f);
            float st = lighttree_root(1.0f - ct * ct);
            float left = lighttree_cosLess(lighttree_sinLess(st, ct, so, co), lighttree_cosLess(st, ct, so, co), su, cu);
            if (left <= ce - 0.0002f) {
                return 0.0f;
            }
            float least = 0.25f;
            if (ce >= 0.0f) {
                least = 0.0001f;
            }
            sent = num_max(left, least);
        }
        if (faces) {
            float ci = num_clamp(vec_dot(n, way), -1.0f, 1.0f);
            float left = lighttree_cosLess(lighttree_root(1.0f - ci * ci), ci, su, cu);
            if (left <= -0.0002f) {
                return 0.0f;
            }
            taken = num_max(left, 0.0001f);
        }
    } else if (box > 1e-12f) {
        if (faces) {
            taken = num_clamp(above / sqrt(num_max(box, above * above)), 0.0001f, 1.0f);
        }
        if (((!omni && !two) && co > 0.9999f) && ce >= 0.0f) {
            float front = lighttree_along(axis, hx, hy, hz) - vec_dot(axis, to);
            sent = num_clamp(front / sqrt(num_max(box, front * front)), 0.0001f, 1.0f);
        }
    }
    return num_min(1e+30f, flux * sent * taken / num_max(d2, num_max(0.25f * r2, 0.0001f)));
}

template <typename T_>
static float lighttree_leftChance(T_ t, uint left, uint right, float3 p, float3 n) {
    float a = lighttree_importance(t, left, p, n);
    float b = lighttree_importance(t, right, p, n);
    if (a <= 0.0f && b <= 0.0f) {
        a = real_of(t[left + 6u]);
        b = real_of(t[right + 6u]);
        if (a <= 0.0f && b <= 0.0f) {
            return 0.5f;
        }
    }
    if (b <= 0.0f) {
        return 1.0f;
    }
    if (a <= 0.0f) {
        return 0.0f;
    }
    return num_clamp(a / (a + b), 1e-06f, 1.0f - 1e-06f);
}

template <typename T_>
static lighttree_Pick lighttree_sample(T_ t, uint at, float3 p, float3 n, float select) {
    float u = lighttree_below(select);
    uint node = at;
    float chance = 1.0f;
    while (t[node + 14u] > 1u) {
        uint right = at + t[node + 12u] * lighttree_size;
        float k = lighttree_leftChance(t, node + lighttree_size, right, p, n);
        if (k >= 1.0f) {
            node = node + lighttree_size;
        } else if (k <= 0.0f) {
            node = right;
        } else if (u < k) {
            u = lighttree_below(u / k);
            chance = chance * k;
            node = node + lighttree_size;
        } else {
            u = lighttree_below((u - k) / (1.0f - k));
            chance = chance * (1.0f - k);
            node = right;
        }
    }
    return lighttree_Pick{t[node + 12u], chance};
}

template <typename W_>
far_call static float3 light_pointFlux(W_ w, uint at, float3 way, float d2) {
    float k = 1.0f;
    float down = vec_dot(way, vec_load(w, at + light_axisAt));
    if (real_of(lamp_word(w, at, light_outerAt)) >= 0.0f) {
        k = light_smooth(real_of(lamp_word(w, at, light_outerAt)), real_of(lamp_word(w, at, light_innerAt)), down);
    }
    if ((lamp_word(w, at, light_mapAt) != 0u) && k > 0.0f) {
        float x = vec_dot(way, vec_load(w, at + light_uAt));
        float y = vec_dot(way, vec_load(w, at + light_vAt));
        float turn = 0.0f;
        if (x * x + y * y > 1e-12f) {
            turn = num_atan2(y, x) / num_tau();
            if (turn < 0.0f) {
                turn = turn + 1.0f;
            }
        }
        k = k * num_max(0.0f, light_mapAlong(w, lamp_word(w, at, light_mapAt), turn, num_acos(num_clamp(down, -1.0f, 1.0f)) / num_pi()));
    }
    return vec_mul(vec_load(w, at + light_powerAt), k / (real_of(lamp_word(w, at, light_softAt)) + d2));
}

static float3 light_besides(float3 n) {
    if (num_abs(n.y) < 0.99f) {
        return vec_unit(float3(n.z, 0.0f, -n.x));
    }
    return vec_unit(float3(0.0f, n.z, -n.y));
}

static float3 light_about(float3 axis, float z, float b) {
    float3 x = light_besides(axis);
    float3 y = vec_cross(axis, x);
    float r = light_root(1.0f - z * z);
    return vec_add(vec_mul(axis, z), vec_add(vec_mul(x, r * num_cos(num_tau() * b)), vec_mul(y, r * num_sin(num_tau() * b))));
}

template <typename W_, typename OUT_>
static void light_samplePoint(W_ w, uint at, float3 p, float a, float b, float pick, OUT_ out) {
    float3 to = vec_sub(vec_load(w, at + light_centerAt), p);
    float d2 = vec_dot(to, to);
    float r = real_of(lamp_word(w, at, light_radiusAt));
    if (!(r > 0.0f)) {
        if (d2 <= 0.0f) {
            return;
        }
        float far = sqrt(d2);
        float3 way = vec_mul(to, 1.0f / far);
        light_send(out, way, light_pointFlux(w, at, vec_mul(way, -1.0f), d2), far, pick, true);
        return;
    }
    float r2 = r * r;
    if (d2 > r2) {
        float s2 = num_clamp01(r2 / d2);
        float h = s2 / (1.0f + light_root(1.0f - s2));
        float3 way = light_about(vec_mul(to, 1.0f / sqrt(d2)), 1.0f - a * h, b);
        float along = vec_dot(to, way);
        float3 side = vec_sub(to, vec_mul(way, along));
        float far = num_max(0.0f, along - light_root(r2 - vec_dot(side, side)));
        light_send(out, way, vec_mul(light_pointFlux(w, at, vec_mul(way, -1.0f), d2), 2.0f / (2.0f - h)), far, pick, true);
        return;
    }
    float z = 1.0f - 2.0f * a;
    float ring = light_root(1.0f - z * z);
    to = vec_add(to, float3(r * ring * num_cos(num_tau() * b), r * ring * num_sin(num_tau() * b), r * z));
    float far = vec_length(to);
    if (far <= 1e-06f) {
        return;
    }
    float3 way = vec_mul(to, 1.0f / far);
    light_send(out, way, light_pointFlux(w, at, vec_mul(way, -1.0f), d2), far, pick, true);
}

static float lightstar_cap(float radius, float d2) {
    float s = num_clamp01(radius * radius / num_max(1e-30f, d2));
    return s / (1.0f + lightstar_root(1.0f - s));
}

template <typename W_, typename OUT_>
static void light_sampleStar(W_ w, uint at, float3 p, float a, float b, float pick, OUT_ out) {
    float3 to = vec_sub(vec_load(w, at + light_centerAt), p);
    float r = real_of(lamp_word(w, at, light_radiusAt));
    float d2 = vec_dot(to, to);
    if (d2 <= r * r) {
        return;
    }
    float h = lightstar_cap(r, d2);
    if ((out[light_lastAt] != 0u) && real_of(lamp_word(w, at, lightstar_capAt)) > 0.0f) {
        h = num_min(h, real_of(lamp_word(w, at, lightstar_capAt)));
    }
    float3 way = light_about(vec_mul(to, 1.0f / sqrt(d2)), 1.0f - a * h, b);
    float along = vec_dot(to, way);
    float3 side = vec_sub(to, vec_mul(way, along));
    float far = along - light_root(r * r - vec_dot(side, side));
    float3 n = vec_mul(vec_sub(vec_mul(way, far), to), 1.0f / r);
    light_send(out, way, lightstar_face(w, at, n, vec_mul(way, -1.0f)), far, pick / num_max(1e-20f, num_tau() * h), false);
}

static float light_sq(float x) {
    return x * x;
}

template <typename W_>
static light_Portal light_portal(W_ w, uint at, float3 p) {
    float wide = real_of(lamp_word(w, at, light_wideAt));
    float high = real_of(lamp_word(w, at, light_highAt));
    float3 to = vec_sub(vec_load(w, at + light_centerAt), p);
    float r2 = 0.25f * num_max(wide * wide, high * high);
    float z = num_abs(vec_dot(vec_load(w, at + light_axisAt), to));
    light_Portal none = light_Portal{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (z * z >= r2) {
        return none;
    }
    float3 u = vec_load(w, at + light_uAt);
    float3 v = vec_load(w, at + light_vAt);
    if (num_abs(vec_dot(u, v)) > 1e-05f * real_of(lamp_word(w, at, light_areaAt))) {
        return none;
    }
    float a = vec_dot(u, to) / wide;
    float b = vec_dot(v, to) / high;
    float d2 = z * z + light_sq(num_max(0.0f, num_abs(a) - 0.5f * wide)) + light_sq(num_max(0.0f, num_abs(b) - 0.5f * high));
    if (d2 >= r2) {
        return none;
    }
    return light_Portal{wide, high, a, b, z, num_min(1.0f, 1.5f * (1.0f - d2 / r2))};
}

static light_Edge light_interval(float x, float w, float k, float u) {
    float a = x - 0.5f * w;
    float b = x + 0.5f * w;
    float sa = 1.0f + k * num_abs(a);
    float sb = 1.0f + k * num_abs(b);
    if (a >= 0.0f || b <= 0.0f) {
        float t = sb + u * (sa - sb);
        return light_Edge{a + u * w * (sa / t), t * t / (sa * sb)};
    }
    float low = a / sa;
    float delta = b / sb - low;
    float q = low + u * delta;
    float left = 1.0f - k * num_abs(q);
    return light_Edge{num_clamp(q / left, a, b), w * left * left / delta};
}

static float light_stripX(light_Portal l) {
    float y = num_max(0.0f, num_abs(l.y) - 0.5f * l.height);
    return l.warp / num_max(0.02f * l.width, sqrt(l.z * l.z + y * y));
}

static float light_stripY(light_Portal l, float x) {
    return l.warp / num_max(0.02f * l.height, sqrt(l.z * l.z + x * x));
}

template <typename W_, typename T_, typename OUT_>
static void light_sample(W_ w, T_ t, float3 p, float3 from, float3 n, float a, float b, float select, OUT_ out) {
    light_nothing(out);
    if (t[light_tablePicked] == 0u) {
        return;
    }
    float share = real_of(t[light_tableDome]);
    float u = num_clamp((select - share) / (1.0f - share), 0.0f, 0.99999999999f);
    uint id = 0u;
    float pick = 0.0f;
    bool local = t[light_tableLocal] != 0u;
    if (((t[light_tableTree] != 0u) || local) && u >= real_of(t[light_tableFar])) {
        float far = real_of(t[light_tableFar]);
        lighttree_Pick found = lighttree_Pick{0u, 0.0f};
        if (local) {
            found = light_localPick(w, t, from, n, (u - far) / (1.0f - far), light_domeLight);
        } else {
            found = lighttree_sample(t, t[light_tableTree], from, n, (u - far) / (1.0f - far));
        }
        id = found.light;
        pick = found.chance * real_of(t[light_tableNear]);
    } else {
        uint list = t[light_tableList];
        uint left = 0u;
        uint right = t[light_tablePicked] - 1u;
        if ((t[light_tableTree] != 0u) || local) {
            list = t[light_tableFarList];
            right = t[light_tableFarCount] - 1u;
            u = u / real_of(t[light_tableFar]);
        }
        while (left < right) {
            uint mid = (left + right) / 2u;
            if (real_of(t[list + mid * 2u + 1u]) > u) {
                right = mid;
            } else {
                left = mid + 1u;
            }
        }
        id = t[list + left * 2u];
        pick = real_of(t[light_tableHead + id]);
    }
    if (!(pick > 0.0f)) {
        return;
    }
    out[light_numberAt] = id;
    uint at = light_recordOf(w, id);
    uint kind = lamp_word(w, at, light_kindAt);
    if (kind == 6u) {
        light_samplePoint(w, at, p, a, b, pick, out);
        return;
    }
    if (kind == 5u) {
        float cosine = real_of(lamp_word(w, at, light_innerAt));
        float3 way = vec_mul(vec_load(w, at + light_axisAt), -1.0f);
        float3 power = vec_mul(vec_load(w, at + light_powerAt), 2.0f / (1.0f + cosine));
        if (cosine >= 1.0f) {
            light_send(out, way, power, 1e+30f, pick, true);
            return;
        }
        float open = num_tau() * (1.0f - cosine);
        light_send(out, light_about(way, 1.0f - a * (1.0f - cosine), b), vec_mul(power, 1.0f / open), 1e+30f, pick / open, false);
        return;
    }
    if (kind == 7u) {
        light_sampleStar(w, at, p, a, b, pick, out);
        return;
    }
    float3 place = vec_load(w, at + light_centerAt);
    light_Portal l = light_portal(w, at, p);
    float dense = 1.0f;
    if (l.warp == 0.0f) {
        place = vec_add(place, vec_add(vec_mul(vec_load(w, at + light_uAt), a - 0.5f), vec_mul(vec_load(w, at + light_vAt), b - 0.5f)));
    } else {
        light_Edge x = light_interval(l.x, l.width, light_stripX(l), a);
        light_Edge y = light_interval(l.y, l.height, light_stripY(l, x.x), b);
        dense = x.density * y.density;
        place = vec_add(place, vec_add(vec_mul(vec_load(w, at + light_uAt), (x.x - l.x) / l.width), vec_mul(vec_load(w, at + light_vAt), (y.x - l.y) / l.height)));
    }
    float3 to = vec_sub(place, p);
    float far = vec_length(to);
    if (far < 1e-08f) {
        return;
    }
    float3 way = vec_mul(to, 1.0f / far);
    float3 back = vec_mul(way, -1.0f);
    if ((lamp_word(w, at, light_frontAt) != 0u) && vec_dot(vec_load(w, at + light_axisAt), back) <= 0.0f) {
        return;
    }
    light_send(out, way, light_emitted(w, id, place, back), far, dense * pick * far * far / num_max(1e-15f, num_abs(vec_dot(way, vec_load(w, at + light_axisAt))) * real_of(lamp_word(w, at, light_areaAt))), false);
}

template <typename W_, typename T_, typename L_>
far_call static void tracelamp_propose(W_ w, T_ t, float3 q, float3 a0, float3 n, float a, float b, float select, L_ l) {
    float share = real_of(t[light_tableDome]);
    if (select < share) {
        lightdome_sample(w, share, a, b, l);
    } else {
        light_sample(w, t, q, a0, n, a, b, select, l);
    }
}

static float tracevolume_henyey(float mu, float g) {
    float d = num_max(1e-06f, 1.0f + g * g - 2.0f * g * num_clamp(mu, -1.0f, 1.0f));
    return (1.0f - g * g) * 0.07957747154594767f / (d * sqrt(d));
}

template <typename W_>
static float tracevolume_phase(W_ w, uint look, float mu, bool simple) {
    if (simple) {
        return 0.07957747154594767f;
    }
    float f = tracevolume_henyey(mu, real_of(look_word(w, look, material_volumeG)));
    float k = real_of(look_word(w, look, material_volumeBackWeight));
    if (k > 0.0f) {
        return f + (tracevolume_henyey(mu, 0.0f - real_of(look_word(w, look, material_volumeBackG))) - f) * k;
    }
    return f;
}

template <typename W_, typename T_, typename O_, typename DIGITS_, typename P_, typename R_, typename Q_, typename V_, typename L_>
far_call static void tracepath_directSmoke(W_ w, T_ t, O_ o, DIGITS_ digits, P_ p, R_ r, Q_ q, V_ v, L_ l, uint look, float3 x, float3 gain, bool simple, traceveil_Event e, uint axis) {
    trace_Pair place = trace_draw(digits, word64(p, tracepath_key, 158u), p[tracepath_sample], axis);
    trace_Pair select = trace_draw(digits, word64(p, tracepath_key, 158u), p[tracepath_sample], axis + 2u);
    tracelamp_propose(w, t, x, x, tracepath_gray(0.0f), place.a, place.b, select.a, l);
    float dense = real_of(l[light_densityAt]);
    float3 c = vec_load(l, light_lightAt);
    if (!(dense > 0.0f) || !(tracepath_peak(c) > 0.0f)) {
        return;
    }
    if (real_of(look_word(w, look, material_ior)) > 1.0f && (l[light_deltaAt] == 0u)) {
        return;
    }
    float3 d = vec_load(l, light_wayAt);
    float f = tracevolume_phase(w, look, vec_dot(vec_load(p, tracepath_way), d), simple);
    if (!(f > 0.0f)) {
        return;
    }
    uint group = 0u;
    uint ignore = 0u;
    bool found = true;
    if (l[light_numberAt] != light_domeLight) {
        uint at = light_recordOf(w, l[light_numberAt]);
        group = lamp_word(w, at, light_groupAt);
        ignore = lamp_word(w, at, light_ignoreAt);
        found = (lamp_word(w, at, light_maskAt) & worldwide_indirect) != 0u;
    }
    float k = 1.0f;
    if (found && (l[light_deltaAt] == 0u)) {
        k = trace_balance(dense, f);
    }
    float far = real_of(l[light_farAt]);
    ulong seed = tracepath_saltOf(p, axis + 0x7f4a7c15u);
    traceveil_Veil a = traceveil_after(w, t, o, q, tracestack_size, r, v, x, d, far, real_of(p[tracepath_time]), ignore, seed, e);
    if (a.skipped) {
        k = 1.0f;
    }
    if (traceair_hazy(o)) {
        k = k * traceair_left(o, x, d, far, num_hash(seed));
    }
    if (scene_word(w, 29u) != 0u) {
        k = k * tracefire_left(w, x, d, far, real_of(p[tracepath_time]), traceskin_chance(seed, 47u));
    }
    k = k * f / dense;
    tracepath_shine(p, group, vec_scale(vec_scale(float3(c.x * k, c.y * k, c.z * k), float3(a.r, a.g, a.b)), gain));
}

static float3 tracevolume_beside(float3 n) {
    if (num_abs(n.y) < 0.99f) {
        return vec_unit(float3(n.z, 0.0f, 0.0f - n.x));
    }
    return vec_unit(float3(0.0f, n.z, 0.0f - n.y));
}

static float3 tracevolume_turn(float3 d, float g, float a, float b) {
    float mu = 2.0f * a - 1.0f;
    if (num_abs(g) >= 0.001f) {
        float k = (1.0f - g * g) / (1.0f - g + 2.0f * g * a);
        mu = (1.0f + g * g - k * k) / (2.0f * g);
    }
    bsdf_Pair p = bsdf_disk(b, num_clamp01(1.0f - mu * mu));
    float3 x = tracevolume_beside(d);
    float3 y = vec_cross(d, x);
    return vec_unit(float3(x.x * p.a + y.x * p.b + d.x * mu, x.y * p.a + y.y * p.b + d.y * mu, x.z * p.a + y.z * p.b + d.z * mu));
}

template <typename W_>
static float3 tracevolume_sampleTurn(W_ w, uint look, float3 d, bool simple, float a, float b, float c) {
    if (simple) {
        return tracevolume_turn(d, 0.0f, a, b);
    }
    if (c < real_of(look_word(w, look, material_volumeBackWeight))) {
        return tracevolume_turn(d, 0.0f - real_of(look_word(w, look, material_volumeBackG)), a, b);
    }
    return tracevolume_turn(d, real_of(look_word(w, look, material_volumeG)), a, b);
}

template <typename P_, typename O_>
static void tracepath_soften(P_ p, O_ o, float alpha) {
    float k = real_of(plan_word(o, traceplan_filterGlossy));
    if (k <= 0.0f) {
        return;
    }
    tracepath_put(p, tracepath_minAlpha, num_max(real_of(p[tracepath_minAlpha]), num_clamp01(alpha * k / (k + 1.0f))));
}

template <typename P_, typename O_>
static void tracepath_cloud(P_ p, O_ o, float3 q, float flight) {
    tracepath_put(p, tracepath_width, real_of(p[tracepath_width]) + flight * real_of(p[tracepath_spread]));
    tracepath_put(p, tracepath_spread, num_max(real_of(p[tracepath_spread]), 0.35f));
    tracepath_soften(p, o, 0.35f);
    vec_store(p, tracepath_lastGloss, tracepath_gray(0.0f));
    vec_store(p, tracepath_fireShare, tracepath_gray(1.0f));
    p[tracepath_receiver] = 0u;
    p[tracepath_fogs] = 0u;
    p[tracepath_chain] = 0u;
    p[tracepath_lastDist] = 0u;
    vec_store(p, tracepath_lightFrom, q);
    vec_store(p, tracepath_lightNormal, tracepath_gray(0.0f));
    p[tracepath_maskAt] = worldwide_indirect;
}

template <typename W_, typename T_, typename O_, typename DIGITS_, typename P_, typename R_, typename Q_, typename V_, typename L_, typename D_>
static uint tracepath_smoke(W_ w, T_ t, O_ o, DIGITS_ digits, P_ p, R_ r, Q_ q, V_ v, L_ l, D_ d, uint object, uint look, float dist, bool first, bool last, uint axis) {
    if (!(dist > 0.0f)) {
        return tracepath_passes;
    }
    bool lit = look_word(w, look, material_volumeLit) != 0u;
    uint group = look_word(w, look, material_lightGroup);
    bool gather = ((lit && !last) && first) && (p[tracepath_maskAt] == worldwide_primary);
    bool glows = real_of(look_word(w, look, material_volumeEmit)) > 0.0f;
    bool open = !(real_of(look_word(w, look, material_ior)) > 1.0f);
    bool simplify = (!gather && open) && !glows;
    float scale = 1.0f;
    if (simplify) {
        scale = tracevolume_simpler(w, look, p[tracepath_scatters]);
    }
    bool foggy = first && traceair_foggy(o);
    uint steps = look_word(w, look, material_volumeSteps);
    float rates = 1.0f;
    if (gather || last || glows) {
        rates = 8.0f;
    }
    float3 from0 = vec_load(p, tracepath_from);
    float3 way0 = vec_load(p, tracepath_way);
    tracevolume_begin(d, w, t, object, look, real_of(p[tracepath_time]), from0, way0, dist, steps, scale, rates, tracepath_saltOf(p, axis + 0x51a7c3e5u));
    if ((!gather && !last) && !glows) {
        d[tracevolume_budget] = 0u;
    }
    if (gather) {
        d[tracevolume_floorRate] = word_of(num_min(24.0f / num_max(dist, 0.0001f), real_of(d[tracevolume_budget])));
    }
    if (glows) {
        d[tracevolume_glows] = 1u;
    }
    float3 k = vec_load(p, tracepath_weight);
    float faint = 0.001f * tracepath_peak(k);
    float3 tr = k;
    float stop = -1.0f;
    float total = 0.0f;
    float3 part = tracepath_gray(0.0f);
    float at = 0.0f;
    float3 glow = tracepath_gray(0.0f);
    float3 lost = tracepath_gray(0.0f);
    float mid = 0.0f;
    float heft = 0.0f;
    uint i = 0u;
    while (i < steps) {
        i = i + 1u;
        if (tracevolume_advance(d, w, t, look)) {
            float x = real_of(d[tracevolume_now]);
            float rate = real_of(d[tracevolume_rate]);
            materialvolume_Local c = tracevolume_here(d, w, look);
            float s = c.scatter * scale;
            bool skipped = false;
            if (gather) {
                float3 b = vec_mul(tr, s / rate);
                float amount = tracepath_peak(b);
                if (amount > 0.0f) {
                    total = total + amount;
                    if (tracepath_roll(d) * total < amount) {
                        part = vec_mul(b, 1.0f / amount);
                        at = x;
                    }
                }
                tr = vec_scale(tr, float3(num_max(0.0f, 1.0f - (s + c.absorbR) / rate), num_max(0.0f, 1.0f - (s + c.absorbG) / rate), num_max(0.0f, 1.0f - (s + c.absorbB) / rate)));
                if (stop >= 0.0f) {
                    skipped = true;
                    if (tracepath_peak(tr) <= faint) {
                        if (tracepath_roll(d) >= 0.5f) {
                            i = steps;
                        } else {
                            tr = vec_mul(tr, 2.0f);
                        }
                    }
                }
            }
            if (!skipped) {
                if (glows) {
                    float3 e = vec_scale(k, float3(c.emitR / rate, c.emitG / rate, c.emitB / rate));
                    if (foggy) {
                        glow = vec_add(glow, e);
                        mid = mid + x * tracepath_peak(e);
                        heft = heft + tracepath_peak(e);
                    } else {
                        tracepath_shine(p, group, e);
                    }
                }
                bool caught = false;
                if (!last) {
                    caught = tracepath_roll(d) < num_clamp01(s / rate);
                }
                if (caught) {
                    stop = x;
                    if (!gather) {
                        i = steps;
                    }
                } else {
                    float a = 1.0f / rate;
                    float more = s;
                    if (!last) {
                        more = 0.0f;
                        a = 0.0f;
                        if (rate > s) {
                            a = 1.0f / (rate - s);
                        }
                    }
                    float3 e = float3(num_max(0.0f, 1.0f - (more + c.absorbR) * a), num_max(0.0f, 1.0f - (more + c.absorbG) * a), num_max(0.0f, 1.0f - (more + c.absorbB) * a));
                    if (foggy) {
                        float3 b = float3(k.x * (1.0f - e.x), k.y * (1.0f - e.y), k.z * (1.0f - e.z));
                        lost = vec_add(lost, b);
                        mid = mid + x * tracepath_peak(b);
                        heft = heft + tracepath_peak(b);
                    }
                    k = vec_scale(k, e);
                    if (tracepath_peak(k) <= 0.0f) {
                        i = steps;
                    }
                }
            }
        } else {
            i = steps;
        }
    }
    vec_store(p, tracepath_weight, k);
    float behind = real_of(p[tracepath_gone]);
    float3 eye = tracepath_along(from0, way0, 0.0f - behind);
    if (foggy && heft > 0.0f) {
        traceair_Fog f = traceair_fog(w, o, eye, way0, behind + mid / heft, 0.0f, 0.0f);
        float3 e = vec_scale(lost, float3(f.r * f.hides, f.g * f.hides, f.b * f.hides));
        tracepath_shine(p, 0u, e);
        tracepath_shine(p, group, vec_mul(glow, 1.0f - f.hides));
        if (p[tracepath_maskAt] == worldwide_primary) {
            vec_store(p, tracepath_airLight, vec_add(vec_load(p, tracepath_airLight), e));
        }
    }
    if ((stop >= 0.0f && !gather) && foggy) {
        tracepath_veil(w, o, p, stop, true);
    }
    uint more = look_word(w, look, material_volumeScatters);
    if (gather && total > 0.0f) {
        float3 e = vec_mul(part, total);
        if (foggy) {
            traceair_Fog f = traceair_fog(w, o, eye, way0, behind + at, 0.0f, 0.0f);
            e = vec_mul(e, 1.0f - f.hides);
        }
        tracepath_directSmoke(w, t, o, digits, p, r, q, v, l, look, tracepath_along(from0, way0, at), e, false, traceveil_Event{object + 1u, 1.0f, 8.0f}, axis);
    } else if ((stop >= 0.0f && lit) && !gather) {
        float after = 1.0f;
        uint deeper = p[tracepath_scatters];
        if (deeper < more) {
            deeper = deeper + 1u;
        }
        if (simplify) {
            after = tracevolume_simpler(w, look, deeper);
        }
        tracepath_directSmoke(w, t, o, digits, p, r, q, v, l, look, tracepath_along(from0, way0, stop), vec_load(p, tracepath_weight), scale < 1.0f, traceveil_Event{object + 1u, after, 2.0f}, axis);
    }
    if (stop < 0.0f) {
        return tracepath_passes;
    }
    if (gather && foggy) {
        tracepath_veil(w, o, p, stop, true);
    }
    float3 x = tracepath_along(from0, way0, stop);
    trace_Pair u = trace_draw(digits, word64(p, tracepath_key, 158u), p[tracepath_sample], axis + 3u);
    trace_Pair c = trace_draw(digits, word64(p, tracepath_key, 158u), p[tracepath_sample], axis + 5u);
    float3 d1 = tracevolume_sampleTurn(w, look, way0, scale < 1.0f, u.a, u.b, c.a);
    tracepath_ray(p, x, d1);
    tracepath_cloud(p, o, x, stop);
    p[tracepath_caustic] = 0u;
    p[tracepath_pdf] = 0u;
    if (lit && open) {
        tracepath_put(p, tracepath_pdf, tracevolume_phase(w, look, vec_dot(way0, d1), scale < 1.0f));
    }
    if (p[tracepath_scatters] < more) {
        p[tracepath_scatters] = p[tracepath_scatters] + 1u;
        p[tracepath_limit] = p[tracepath_limit] + 1u;
    }
    if (lit) {
        bool deep = p[tracepath_scatters] >= 8u;
        float most = tracepath_peak(vec_load(p, tracepath_weight));
        float live = num_min(1.0f, 4.0f * most);
        float pick = c.b;
        if (deep) {
            live = num_min(1.0f, most);
            pick = traceskin_chance(tracepath_saltOf(p, axis), 9u);
        }
        if (pick >= live) {
            return tracepath_ends;
        }
        vec_store(p, tracepath_weight, vec_mul(vec_load(p, tracepath_weight), 1.0f / live));
    }
    return tracepath_turns;
}

static float tracepath_spent(float rate, float t) {
    if (rate * t < 1e-06f) {
        return t;
    }
    return (1.0f - num_exp(0.0f - rate * t)) / rate;
}

template <typename W_, typename O_, typename DIGITS_, typename P_>
static bool tracepath_haze(W_ w, O_ o, DIGITS_ digits, P_ p, uint look, float dist, bool last, uint axis) {
    float flight = dist;
    float3 a = vec_load(w, look + material_sigmaA);
    float3 b = vec_load(w, look + material_sigmaS);
    float3 glow = vec_load(w, look + material_emission);
    bool glows = tracepath_peak(glow) > 0.0f && (look_word(w, look, material_emissiveMap) == 0u);
    uint group = look_word(w, look, material_lightGroup);
    float3 k = vec_load(p, tracepath_weight);
    if ((b.x != b.y) || (b.y != b.z)) {
        float3 total = vec_add(a, b);
        float3 left = float3(num_exp(0.0f - total.x * dist), num_exp(0.0f - total.y * dist), num_exp(0.0f - total.z * dist));
        if (glows) {
            tracepath_shine(p, group, vec_scale(k, vec_scale(glow, float3(tracepath_spent(total.x, dist), tracepath_spent(total.y, dist), tracepath_spent(total.z, dist)))));
        }
        if (last) {
            k = vec_scale(k, left);
        } else {
            float3 c = float3(num_max(k.x, 0.0f), num_max(k.y, 0.0f), num_max(k.z, 0.0f));
            float all = c.x + c.y + c.z;
            if (all > 1e-12f) {
                c = vec_mul(c, 1.0f / all);
            } else {
                c = tracepath_gray(0.3333333333333333f);
            }
            float u = traceskin_chance(tracepath_saltOf(p, axis), 1u);
            float rate = total.z;
            if (u < c.x || (c.y <= 0.0f && c.z <= 0.0f)) {
                rate = total.x;
            } else if (u < c.x + c.y || c.z <= 0.0f) {
                rate = total.y;
            }
            trace_Pair z = trace_draw(digits, word64(p, tracepath_key, 158u), p[tracepath_sample], axis - 1u);
            u = num_clamp(z.a, 1e-12f, 1.0f);
            float t = dist;
            if (rate > 0.0f) {
                t = 0.0f - num_log(u) / rate;
            }
            if (t < dist) {
                flight = t;
                left = float3(num_exp(0.0f - total.x * t), num_exp(0.0f - total.y * t), num_exp(0.0f - total.z * t));
                k = vec_mul(vec_scale(k, vec_scale(b, left)), 1.0f / num_max(vec_dot(c, vec_scale(total, left)), 1e-20f));
            } else {
                k = vec_mul(vec_scale(k, left), 1.0f / num_max(vec_dot(c, left), 1e-20f));
            }
        }
    } else {
        if (b.x > 0.0f) {
            trace_Pair z = trace_draw(digits, word64(p, tracepath_key, 158u), p[tracepath_sample], axis - 1u);
            float u = num_clamp(z.a, 1e-12f, 1.0f);
            flight = num_min(flight, 0.0f - num_log(u) / b.x);
        }
        if (glows) {
            tracepath_shine(p, group, vec_scale(k, vec_scale(glow, float3(tracepath_spent(a.x, flight), tracepath_spent(a.y, flight), tracepath_spent(a.z, flight)))));
        }
        k = vec_scale(k, float3(num_exp(0.0f - a.x * flight), num_exp(0.0f - a.y * flight), num_exp(0.0f - a.z * flight)));
    }
    vec_store(p, tracepath_weight, k);
    if (flight >= dist) {
        return false;
    }
    trace_Pair u = trace_draw(digits, word64(p, tracepath_key, 158u), p[tracepath_sample], axis + 3u);
    float3 d = vec_load(p, tracepath_way);
    float3 q = tracepath_along(vec_load(p, tracepath_from), d, flight);
    tracepath_ray(p, q, tracevolume_turn(d, real_of(look_word(w, look, material_phaseG)), u.a, u.b));
    tracepath_cloud(p, o, q, flight);
    p[tracepath_pdf] = 0u;
    return true;
}

template <typename W_, typename S_>
static float3 tracepath_pigment(W_ w, S_ s, uint look, float3 ink) {
    float3 b = vec_load(w, look + material_albedo);
    float3 c = vec_load(s, bsdfwide_base);
    return float3(ink.x * c.x / num_max(b.x, 1e-05f), ink.y * c.y / num_max(b.y, 1e-05f), ink.z * c.z / num_max(b.z, 1e-05f));
}

static float tracepath_density(float aim) {
    float a = 0.0f;
    float b = 1.0f;
    for (uint i = 0u; i < 40u; i++) {
        float x = (a + b) * 0.5f;
        float q = 15.5f * x - 40.14f;
        q = q * x + 31.96f;
        q = q * x - 6.868f;
        q = q * x + 0.4298f;
        q = q * x + 0.1191f;
        q = q * x - 0.00232f;
        if (q < aim) {
            a = x;
        } else {
            b = x;
        }
    }
    return num_exp(num_min(3.86f, 8.25f * (a + b) - 12.47393f) * 0.6931471805599453f);
}

static float3 tracepath_negative(float3 ink) {
    float r = num_pow(num_clamp01(ink.x), 0.45454545454545453f);
    float g = num_pow(num_clamp01(ink.y), 0.45454545454545453f);
    float b = num_pow(num_clamp01(ink.z), 0.45454545454545453f);
    float x = tracepath_density(r * 0.84247906f + g * 0.0784336f + b * 0.07922375f);
    float y = tracepath_density(r * 0.04232824f + g * 0.87846864f + b * 0.07916613f);
    float z = tracepath_density(r * 0.04237565f + g * 0.0784336f + b * 0.87914297f);
    return float3(num_max(0.0f, x * 1.196879f - y * 0.09802088f - z * 0.09902974f), num_max(0.0f, y * 1.151903f - x * 0.05289685f - z * 0.09896118f), num_max(0.0f, z * 1.151074f - x * 0.05297164f - y * 0.09804345f));
}

template <typename P_>
static void tracepath_onward(P_ p, float far) {
    tracepath_put(p, tracepath_width, real_of(p[tracepath_width]) + real_of(p[tracepath_spread]) * far);
    if (real_of(p[tracepath_pdf]) > 0.0f) {
        tracepath_put(p, tracepath_lastDist, real_of(p[tracepath_lastDist]) + far);
    }
}

template <typename P_>
static void tracepath_free16(P_ p) {
    if (p[tracepath_free] < 16u) {
        p[tracepath_free] = p[tracepath_free] + 1u;
        p[tracepath_limit] = p[tracepath_limit] + 1u;
    }
}

template <typename T_>
static float lighttree_chanceOf(T_ t, uint at, float3 p, float3 n, uint rank) {
    uint node = at;
    float chance = 1.0f;
    while (t[node + 14u] > 1u && chance > 0.0f) {
        uint right = at + t[node + 12u] * lighttree_size;
        float k = lighttree_leftChance(t, node + lighttree_size, right, p, n);
        if (rank < t[right + 13u]) {
            chance = chance * k;
            node = node + lighttree_size;
        } else {
            chance = chance * (1.0f - k);
            node = right;
        }
    }
    return chance;
}

template <typename T_>
static float light_chanceOf(T_ t, uint id, float3 from, float3 n) {
    if (t[light_tableTree] == 0u) {
        return real_of(t[light_tableHead + id]);
    }
    return real_of(t[light_tableNear]) * lighttree_chanceOf(t, t[light_tableTree], from, n, t[t[light_tableRanks] + id]);
}

template <typename W_, typename T_>
static float light_shareOf(W_ w, T_ t, uint id, float3 from, float3 n) {
    uint kind = lamp_word(w, light_recordOf(w, id), light_kindAt);
    if ((kind == 5u) || (kind == 7u)) {
        return real_of(t[light_tableHead + id]);
    }
    if (t[light_tableLocal] != 0u) {
        lighttree_Pick found = light_localPick(w, t, from, n, 0.0f, id);
        return real_of(t[light_tableNear]) * found.chance;
    }
    if (!(real_of(t[light_tableHead + id]) > 0.0f)) {
        return 0.0f;
    }
    return light_chanceOf(t, id, from, n);
}

static float light_ratio(float x, float w, float k, float v) {
    float a = x - 0.5f * w;
    float b = x + 0.5f * w;
    float sa = 1.0f + k * num_abs(a);
    float sb = 1.0f + k * num_abs(b);
    float j = sa * sb;
    if (a < 0.0f && b > 0.0f) {
        j = w / (b / sb - a / sa);
    }
    return j / light_sq(1.0f + k * num_abs(v));
}

template <typename W_>
static float light_portalDensity(W_ w, uint at, float3 p, float3 ray_) {
    light_Portal l = light_portal(w, at, p);
    if (l.warp == 0.0f) {
        return 1.0f;
    }
    float x = vec_dot(ray_, vec_load(w, at + light_uAt)) / l.width;
    float y = vec_dot(ray_, vec_load(w, at + light_vAt)) / l.height;
    return light_ratio(l.x, l.width, light_stripX(l), x) * light_ratio(l.y, l.height, light_stripY(l, x), y);
}

template <typename W_, typename T_>
static float light_density(W_ w, T_ t, uint id, float3 o, float3 way, float far, float3 from, float3 n) {
    uint at = light_recordOf(w, id);
    if (lamp_word(w, at, light_kindAt) == 7u) {
        float3 to = vec_sub(vec_load(w, at + light_centerAt), o);
        return real_of(t[light_tableHead + id]) / num_max(1e-20f, num_tau() * lightstar_cap(real_of(lamp_word(w, at, light_radiusAt)), vec_dot(to, to)));
    }
    float side = vec_dot(way, vec_load(w, at + light_axisAt));
    if ((lamp_word(w, at, light_frontAt) != 0u) && side >= 0.0f) {
        return 0.0f;
    }
    float pick = light_shareOf(w, t, id, from, n);
    return pick * far * far / num_max(1e-15f, num_abs(side) * real_of(lamp_word(w, at, light_areaAt))) * light_portalDensity(w, at, o, vec_mul(way, far));
}

template <typename W_>
static float tracestellar_left(W_ w, uint r, float3 o, float3 d, float far, ulong seed) {
    float thick = real_of(lamp_word(w, r, lightstar_thickAt));
    if (thick == 0.0f) {
        return 1.0f;
    }
    tracestellar_Column q = tracestellar_column(w, r, o, d, far);
    if (q.start >= q.end) {
        return 1.0f;
    }
    Empty radial;
    float3 way = float3(q.dx, q.dy, q.dz);
    float span = q.end - q.start;
    return traceair_comb(radial, vec_add(float3(q.px, q.py, q.pz), vec_mul(way, q.start)), vec_mul(way, span), span * thick, seed, 8u);
}

template <typename W_, typename O_, typename P_>
static float tracepath_disk(W_ w, O_ o, P_ p, uint r, float3 at, float3 a, float3 d, float far, bool first, ulong salt) {
    if (lamp_word(w, r, light_kindAt) != 7u) {
        return 1.0f;
    }
    float k = tracestellar_left(w, r, a, d, far, salt);
    if (!first) {
        return k;
    }
    vec_store(p, tracepath_through, vec_mul(vec_load(p, tracepath_through), k));
    k = k * real_of(lamp_word(w, r, lightstar_filterAt));
    float3 c = vec_scale(vec_load(p, tracepath_weight), lightstar_face(w, r, vec_unit(vec_sub(at, vec_load(w, r + light_centerAt))), vec_mul(d, -1.0f)));
    tracepath_put(p, tracepath_meter, real_of(p[tracepath_meter]) + k * (0.6f * c.x + 0.32f * c.y + 0.08f * c.z));
    return k;
}

static float tracepath_share(float part, float gloss, float dull) {
    return part * dull / num_max(1e-10f, part * dull + (1.0f - part) * gloss);
}

template <typename W_, typename P_>
static void tracepath_glare(W_ w, P_ p, float3 c, float gloss, float dull, uint group, uint event) {
    float3 e = c;
    if (gloss < 1.0f || dull < 1.0f) {
        float3 a = vec_load(p, tracepath_lastGloss);
        e = float3(c.x * (dull + (gloss - dull) * a.x), c.y * (dull + (gloss - dull) * a.y), c.z * (dull + (gloss - dull) * a.z));
    }
    e = vec_scale(e, vec_load(p, tracepath_weight));
    tracepath_shine(p, group, e);
    float3 part = vec_load(p, tracepath_diffPart);
    if (((gloss < 1.0f || dull < 1.0f) && (event == p[tracepath_skip] + 1u)) && tracepath_peak(part) > 0.0f) {
        float3 a = float3(tracepath_share(part.x, gloss, dull), tracepath_share(part.y, gloss, dull), tracepath_share(part.z, gloss, dull));
        vec_store(p, tracepath_diff, vec_add(vec_load(p, tracepath_diff), vec_scale(e, a)));
        vec_store(p, tracepath_sumAfter, vec_add(vec_load(p, tracepath_sumAfter), e));
    }
}

template <typename W_, typename P_>
static void tracepath_beam(W_ w, P_ p, uint object, uint duty, float3 c, uint group, uint event) {
    if (tracepath_averted(w, object, duty, vec_load(p, tracepath_way), real_of(p[tracepath_time]))) {
        return;
    }
    float dull = 1.0f;
    if ((duty & worldwide_isGlossOnly) != 0u) {
        dull = 0.0f;
    }
    tracepath_glare(w, p, c, tracepath_shown(w, object), dull, group, event);
}

static float3 trace_valid(float3 g, float3 v, float3 n) {
    float k = 2.0f * vec_dot(v, n);
    float3 r = float3(n.x * k - v.x, n.y * k - v.y, n.z * k - v.z);
    float up = vec_dot(r, g);
    float limit = num_min(0.08f, num_max(0.0f, vec_dot(v, g)));
    if (up >= limit) {
        return n;
    }
    float3 p = float3(r.x - g.x * up, r.y - g.y * up, r.z - g.z * up);
    float size = vec_length(p);
    if (size > 1e-06f) {
        k = sqrt(1.0f - limit * limit) / size;
        r = float3(p.x * k + g.x * limit, p.y * k + g.y * limit, p.z * k + g.z * limit);
    } else {
        r = g;
    }
    float3 h = vec_unit(vec_add(v, r));
    if (vec_dot(h, h) == 0.0f) {
        return g;
    }
    return h;
}

template <typename S_>
static void tracepath_straighten(S_ s, uint at, float3 g, float3 v) {
    float3 n = vec_load(s, at + 6u);
    float3 m = trace_valid(g, v, n);
    if (((m.x == n.x) && (m.y == n.y)) && (m.z == n.z)) {
        return;
    }
    float3 a = vec_load(s, at);
    float3 b = vec_load(s, at + 3u);
    tracesurface_frameAt(s, at, m, a, b);
}

template <typename W_, typename S_>
static float bsdfwide_masked(W_ w, S_ s, uint m, uint at, uint mask) {
    return tracemap_value(w, w[m + mask], real_of(w[m + at]), s, bsdfwide_spot);
}

template <typename W_, typename S_>
static float tracepath_frosted(W_ w, uint look, uint object, S_ s, float when) {
    float k = real_of(look_word(w, look, material_volumeFrost));
    if (!(k > 0.0f)) {
        return 1.0f;
    }
    worldcast_Ray a = worldcast_inward(w, object, vec_load(s, bsdfwide_point), vec_load(s, bsdfwide_geometric), when);
    float3 n = vec_unit(float3(a.dx, a.dy, a.dz));
    float half_ = num_min(real_of(look_word(w, look, material_volumeHalf)), num_min(real_of(w[look + material_volumeHalf + 1u]), real_of(w[look + material_volumeHalf + 2u])));
    materialvolume_Local c = tracevolume_sampleAt(w, tracevolume_grid(w, look), look, float3(a.ox - n.x * 0.012f * half_, a.oy - n.y * 0.012f * half_, a.oz - n.z * 0.012f * half_));
    float most = num_max(real_of(look_word(w, look, material_majorant)), 1e-06f);
    return 1.0f - num_clamp01(k * traceair_smooth(0.15f * most, 0.9f * most, c.scatter));
}

template <typename W_, typename T_, typename O_, typename Q_, typename S_, typename VIEW_>
static traceveil_Veil traceveil_solids(W_ w, T_ t, O_ o, Q_ q, uint from, S_ s, VIEW_ view, float3 p, float3 d, float far, float time, uint ignore, ulong seed) {
    traceveil_Event e = traceveil_Event{0u, 1.0f, 8.0f};
    return traceveil_onward(w, t, o, q, from, s, view, p, d, far, time, ignore, seed, e);
}

template <typename W_, typename T_, typename O_, typename P_, typename S_, typename R_, typename Q_, typename V_>
static void tracepath_corners(W_ w, T_ t, O_ o, P_ p, S_ s, R_ r, Q_ q, V_ v, uint look, uint event) {
    uint n = 1u;
    if (event == 0u) {
        n = 2u;
    }
    float3 g = vec_load(s, bsdfwide_geometric);
    float3 x = tracesurface_across(g);
    float3 y = vec_cross(g, x);
    float3 start = traceskin_off(w, vec_load(s, bsdfwide_point), g);
    ulong salt = tracepath_saltOf(p, 0x3c6ef372u + event);
    float hits = 0.0f;
    for (uint i = 0u, i_end = n; i < i_end; i++) {
        float u = traceskin_chance(salt, i * 2u);
        bsdf_Pair e = bsdf_disk(traceskin_chance(salt, i * 2u + 1u), u);
        float3 d = vec_add(vec_mul(g, sqrt(1.0f - u)), vec_add(vec_mul(x, e.a), vec_mul(y, e.b)));
        q[0u] = 0u;
        traceveil_Veil a = traceveil_solids(w, t, o, q, 0u, r, v, start, d, real_of(look_word(w, look, material_creviceRadius)), real_of(p[tracepath_time]), 0u, salt + i);
        hits = hits + 1.0f - num_clamp01(0.2126f * a.r + 0.7152f * a.g + 0.0722f * a.b);
    }
    float k = hits / float(n) * real_of(look_word(w, look, material_crevice));
    if (k <= 0.0f) {
        return;
    }
    float3 b = vec_load(s, bsdfwide_base);
    vec_store(s, bsdfwide_base, vec_mix(b, vec_scale(b, vec_load(w, look + material_creviceColor)), k));
    float a = real_of(s[bsdfwide_rough]);
    tracepath_put(s, bsdfwide_rough, num_mix(a, num_max(a, 0.92f), k * 0.75f));
    tracepath_put(s, bsdfwide_metal, real_of(s[bsdfwide_metal]) * (1.0f - 0.65f * k));
}

template <typename W_, typename S_>
static bool tracepath_smoothCover(W_ w, S_ s, uint look) {
    if ((look_word(w, look, material_normalMap) != 0u) && (real_of(look_word(w, look, material_normalStrength)) > 0.0f || (look_word(w, look, material_normalStrengthMask) != 0u))) {
        return false;
    }
    if (real_of(look_word(w, look, material_textureStrength)) > 0.0f || real_of(look_word(w, look, material_weathering)) > 0.0f || real_of(look_word(w, look, material_microBump)) > 0.0f) {
        return false;
    }
    return num_clamp01(bsdfwide_masked(w, s, look, material_transmissionRoughness, material_transmissionRoughnessMask)) <= 0.06f;
}

template <typename W_>
static float worldcast_mapRed(W_ w, uint map, float u, float v) {
    uint base = scene_word(w, 11u);
    uint head = base + w[base + (map & material_indexBits)];
    float3 t = float3(u, 1.0f - v, 0.0f);
    if ((map & material_transformBit) != 0u) {
        t = material_mapped(w, base, map, t.x, t.y, 1.0f);
    }
    texture_Rgba c = material_lookLevel(w, map, head, t.x, t.y, 0u);
    return c.r;
}

template <typename W_>
static bool tracepath_faint(W_ w, uint look, worldcast_Hit h) {
    uint map = look_word(w, look, material_alphaMap);
    if ((map == 0u) || (scene_word(w, 9u) == 0u) || real_of(look_word(w, look, material_alphaCutoff)) > 0.0f || (w[scene_word(w, 14u) + h.object * worldwide_objectSize] == 2u)) {
        return false;
    }
    uint e = scene_word(w, 9u) + h.triangle * scene_word(w, 16u);
    float a = 1.0f - h.u - h.v;
    float x = real_of(w[e]) * a + real_of(w[e + 2u]) * h.u + real_of(w[e + 4u]) * h.v;
    float y = real_of(w[e + 1u]) * a + real_of(w[e + 3u]) * h.u + real_of(w[e + 5u]) * h.v;
    float k = real_of(look_word(w, look, material_uvScale));
    return worldcast_mapRed(w, map, x * k, y * k) < 0.35f;
}

template <typename S_>
static float3 tracepath_lacquered(S_ s) {
    float3 n = vec_load(s, bsdfwide_frame + 6u);
    float a = real_of(s[bsdfwide_coat]);
    float b = real_of(s[bsdfwide_coatRough]);
    if (!(a > 0.5f) || !(b < 0.25f)) {
        return n;
    }
    a = num_clamp01(a * 2.0f - 1.0f);
    b = num_clamp01(b * 4.0f);
    return vec_unit(vec_mix(n, vec_load(s, bsdfwide_coatFrame + 6u), a * a * (3.0f - 2.0f * a) * (1.0f - b * b * (3.0f - 2.0f * b)) * 0.5f));
}

static float tracepath_slab(float r, float t) {
    return r + (1.0f - r) * (1.0f - r) * r * t * t / num_max(1.0f - r * r * t * t, 1e-06f);
}

template <typename W_, typename T_, typename O_, typename DIGITS_, typename PLATE_, typename P_, typename R_, typename Q_, typename V_>
far_call static bool tracepath_glint(W_ w, T_ t, O_ o, DIGITS_ digits, PLATE_ plate, P_ p, R_ r, Q_ q, V_ v, float3 a, float3 d, uint mask, float3 gain, uint event) {
    if (((scene_word(w, 13u) & worldwide_hasVolume) != 0u) || scene_word(w, 26u) + scene_word(w, 29u) > 0u) {
        return false;
    }
    worldcast_Hit h = worldcast_nearest(w, a, d, 1e+30f, mask, real_of(p[tracepath_time]));
    light_Met m = light_nearest(w, t, a, d, h.t, mask);
    bool open = plan_word(o, traceplan_splitGlass) != 0u;
    tracepane_Met pane = tracepane_Met{num_min(h.t, m.t), 0u};
    if (scene_word(w, 28u) > 0u) {
        pane = tracepane_nearest(w, a, d, pane.t);
    }
    if ((pane.at != 0u) && (event > 0u || !open)) {
        return false;
    }
    if (((pane.at == 0u) && (h.found || m.found)) && traceair_foggy(o)) {
        return false;
    }
    float k = 1.0f;
    if (traceair_hazy(o)) {
        k = traceair_left(o, a, d, pane.t, tracepath_saltOf(p, 0x61u));
    }
    float wide = real_of(p[tracepath_width]) + real_of(p[tracepath_spread]) * h.t;
    if (pane.at == 0u) {
        return tracepath_source(w, t, o, plate, p, r, v, a, d, h, m, vec_mul(gain, k), wide, open);
    }
    uint held[11u] = {};
    for (uint i = 0u; i < 3u; i++) {
        held[i] = p[tracepath_from + i];
        held[3u + i] = p[tracepath_way + i];
        held[6u + i] = p[tracepath_weight + i];
    }
    held[9u] = p[tracepath_pdf];
    held[10u] = p[tracepath_maskAt];
    tracepath_ray(p, a, d);
    vec_store(p, tracepath_weight, vec_mul(gain, k));
    p[tracepath_maskAt] = mask;
    float walked = 0.0f;
    uint turn = 0u;
    float3 c = a;
    float3 e = d;
    while ((pane.at != 0u) && turn < 32u) {
        walked = tracepath_window(w, t, o, digits, plate, p, r, q, v, 1u, turn, pane, walked);
        turn = turn + 1u;
        c = vec_load(p, tracepath_from);
        e = vec_load(p, tracepath_way);
        h = worldcast_nearest(w, c, e, 1e+30f, p[tracepath_maskAt], real_of(p[tracepath_time]));
        m = light_nearest(w, t, c, e, h.t, p[tracepath_maskAt]);
        bool outside = vec_dot(e, vec_load(w, pane.at + tracepane_out)) > 0.0f;
        pane = tracepane_nearest(w, c, e, num_min(h.t, m.t));
        if (outside && traceair_hazy(o)) {
            vec_store(p, tracepath_weight, vec_mul(vec_load(p, tracepath_weight), traceair_left(o, c, e, pane.t, tracepath_saltOf(p, 0x63u + turn * 0x101u))));
        }
    }
    bool done = pane.at != 0u;
    if (!done && !((h.found || m.found) && traceair_foggy(o))) {
        wide = real_of(p[tracepath_width]) + real_of(p[tracepath_spread]) * (walked + h.t);
        done = tracepath_source(w, t, o, plate, p, r, v, c, e, h, m, vec_load(p, tracepath_weight), wide, open);
    }
    for (uint i = 0u; i < 3u; i++) {
        p[tracepath_from + i] = held[i];
        p[tracepath_way + i] = held[3u + i];
        p[tracepath_weight + i] = held[6u + i];
    }
    p[tracepath_pdf] = held[9u];
    p[tracepath_maskAt] = held[10u];
    return done;
}

template <typename P_>
static void tracepath_bounced(P_ p, uint bounce, bool outside) {
    p[tracepath_maskAt] = bounce;
    vec_store(p, tracepath_lastGloss, tracepath_gray(1.0f));
    if (outside && (p[tracepath_chain] != 0u)) {
        p[tracepath_id] = tracepath_image;
    }
    p[tracepath_chain] = 0u;
    p[tracepath_pdf] = 0u;
    p[tracepath_lastDist] = 0u;
}

template <typename S_>
static float3 bsdfwide_out(S_ s, uint at, float3 d) {
    return float3(real_of(s[at]) * d.x + real_of(s[at + 3u]) * d.y + real_of(s[at + 6u]) * d.z, real_of(s[at + 1u]) * d.x + real_of(s[at + 4u]) * d.y + real_of(s[at + 7u]) * d.z, real_of(s[at + 2u]) * d.x + real_of(s[at + 5u]) * d.y + real_of(s[at + 8u]) * d.z);
}

static float3 bsdfwide_visible(float3 from, float ax, float ay, float px, float py) {
    float3 w = vec_unit(float3(from.x * ax, from.y * ay, from.z));
    float3 t = float3(1.0f, 0.0f, 0.0f);
    if (w.z < 0.99999f) {
        t = vec_unit(float3(0.0f - w.y, w.x, 0.0f));
    }
    float3 s = vec_cross(w, t);
    float q = sqrt(num_clamp01(1.0f - px * px));
    float y = q + (py - q) * 0.5f * (1.0f + w.z);
    float z = sqrt(num_clamp01(1.0f - px * px - y * y));
    return vec_unit(float3((t.x * px + s.x * y + w.x * z) * ax, (t.y * px + s.y * y + w.y * z) * ay, num_max(0.0f, t.z * px + s.z * y + w.z * z)));
}

static float3 bsdfwide_gray(float x) {
    return float3(x, x, x);
}

static float bsdfwide_smith(float3 v, float ax, float ay) {
    return 2.0f * v.z / num_max(1e-07f, v.z + sqrt(v.x * v.x * ax * ax + v.y * v.y * ay * ay + v.z * v.z));
}

template <typename S_, typename W_>
static bsdfwide_Bend bsdfwide_bend(S_ s, W_ w, float3 way, float eta, float roughness, uint depth, float a, float b, float pick) {
    uint m = s[bsdfwide_look];
    bsdfwide_Bend lost = bsdfwide_Bend{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0u};
    float alpha = num_max(0.0001f, roughness * roughness);
    float3 v = vec_mul(way, -1.0f);
    float3 lv = bsdfwide_into(s, bsdfwide_frame, v);
    if (lv.z <= 1e-06f) {
        return lost;
    }
    bsdf_Pair p = bsdf_disk(a, num_clamp01(b));
    float3 h = vec_unit(bsdfwide_out(s, bsdfwide_frame, bsdfwide_visible(lv, alpha, alpha, p.a, p.b)));
    float vh = num_min(vec_dot(v, h), 1.0f);
    if (vh <= 1e-06f) {
        return lost;
    }
    float ct = sqrt(num_clamp01(1.0f - eta * eta * (1.0f - vh * vh)));
    float3 rho = bsdfwide_gray(1.0f);
    if (ct > 0.0f) {
        rho = bsdfwide_gray(bsdf_fresnel(vh, eta));
        if (real_of(look_word(w, m, material_filmThickness)) > 0.0f) {
            float c = vh;
            if (s[bsdfwide_front] == 0u) {
                c = ct;
            }
            rho = bsdfwide_filmOf(w, m, c);
        }
    }
    float fr = num_clamp01((rho.x + rho.y + rho.z) * 0.3333333333333333f);
    float chance = fr;
    if (depth < 4u) {
        chance = num_max(fr, 0.15f);
    }
    uint kind = 2u;
    if (fr <= 1e-06f) {
        chance = 0.0f;
    } else if (fr >= 0.999999f || ct <= 0.0f) {
        chance = 1.0f;
    }
    if (chance >= 1.0f || (chance > 0.0f && pick < chance)) {
        kind = 1u;
    }
    if (kind == 1u) {
        float3 o = vec_unit(vec_sub(vec_mul(h, 2.0f * vh), v));
        float3 lo = bsdfwide_into(s, bsdfwide_frame, o);
        if (lo.z <= 0.0f || vec_dot(o, vec_load(s, bsdfwide_geometric)) <= 0.0f) {
            return lost;
        }
        float k = bsdfwide_smith(lo, alpha, alpha) / chance;
        if (ct <= 0.0f) {
            kind = 3u;
        }
        return bsdfwide_Bend{o.x, o.y, o.z, rho.x * k, rho.y * k, rho.z * k, kind};
    }
    float3 o = vec_unit(vec_add(vec_mul(way, eta), vec_mul(h, eta * vh - ct)));
    float3 lo = bsdfwide_into(s, bsdfwide_frame, o);
    if (lo.z >= 0.0f || vec_dot(o, vec_load(s, bsdfwide_geometric)) >= 0.0f || vec_dot(o, h) >= 0.0f) {
        return lost;
    }
    float k = bsdfwide_smith(float3(lo.x, lo.y, 0.0f - lo.z), alpha, alpha) / num_max(1.0f - chance, 1e-06f);
    if (!(rho.x < 1.0f || rho.y < 1.0f || rho.z < 1.0f)) {
        return lost;
    }
    return bsdfwide_Bend{o.x, o.y, o.z, (1.0f - rho.x) * k, (1.0f - rho.y) * k, (1.0f - rho.z) * k, 2u};
}

template <typename W_, typename T_, typename O_, typename DIGITS_, typename PLATE_, typename P_, typename S_, typename R_, typename Q_, typename V_>
static bool tracepath_glass(W_ w, T_ t, O_ o, DIGITS_ digits, PLATE_ plate, P_ p, S_ s, R_ r, Q_ q, V_ v, uint rank, float index, uint axis, uint event, uint bounce, float dist, bool forks) {
    uint look = s[bsdfwide_look];
    float3 d = vec_load(p, tracepath_way);
    float3 x = vec_load(s, bsdfwide_point);
    float3 g = vec_load(s, bsdfwide_geometric);
    float3 n = vec_load(s, bsdfwide_frame + 6u);
    float3 k = vec_load(p, tracepath_weight);
    bool inside = q[tracestack_size] > 0u;
    trace_Pair choice = trace_draw(digits, word64(p, tracepath_key, 158u), p[tracepath_sample], axis + 2u);
    float3 outer = traceskin_off(w, x, g);
    bool probes = (!inside && event + 1u < p[tracepath_limit]) && event < 4u;
    bool films = real_of(look_word(w, look, material_filmThickness)) > 0.0f;
    float thin = real_of(look_word(w, look, material_thinThickness));
    if (thin > 0.0f) {
        float ci = num_clamp01(num_abs(vec_dot(d, n)));
        float ct = sqrt(num_max(0.01f, 1.0f - (1.0f - ci * ci) / (index * index)));
        float3 a = tracepath_gray(bsdf_fresnel(ci, 1.0f / index));
        if (films) {
            a = bsdfwide_filmOf(w, look, ci);
        }
        a = vec_mul(a, num_clamp01(bsdfwide_masked(w, s, look, material_specularWeight, material_specularWeightMask)));
        float3 b = tracevolume_beer(w, look, thin / ct);
        float3 front = float3(tracepath_slab(a.x, b.x), tracepath_slab(a.y, b.y), tracepath_slab(a.z, b.z));
        float3 pass = float3(traceveil_pass(a.x, b.x), traceveil_pass(a.y, b.y), traceveil_pass(a.z, b.z));
        float3 m = tracepath_mirror(d, n);
        bool aimed = (p[tracepath_receiver] != 0u) && plan_word(o, traceplan_photons) > 0u;
        if ((probes && !aimed) && tracepath_peak(front) > 1e-07f) {
            if (tracepath_glint(w, t, o, digits, plate, p, r, q, v, outer, m, bounce, vec_scale(k, front), event)) {
                front = tracepath_gray(0.0f);
            }
        }
        if (((((forks && (p[tracepath_forked] == 0u)) && (event == 0u)) && event + 1u < p[tracepath_limit]) && (plan_word(o, traceplan_splitGlass) != 0u)) && tracepath_peak(front) > 0.0001f) {
            p[tracepath_forked] = 1u;
            vec_store(p, tracepath_forkFrom, outer);
            vec_store(p, tracepath_forkWay, m);
            vec_store(p, tracepath_forkWeight, vec_scale(k, front));
            p[tracepath_forkWidth] = p[tracepath_width];
            p[tracepath_forkMask] = bounce;
            front = tracepath_gray(0.0f);
        }
        float rr = tracepath_peak(front);
        float tt = tracepath_peak(pass);
        float all = rr + tt;
        if (all <= 1e-12f) {
            return false;
        }
        if ((rr == 0.0f) || (tt > 0.0f && choice.a * all >= rr)) {
            vec_store(p, tracepath_weight, vec_mul(vec_scale(k, pass), all / tt));
            bool clear = (look_word(w, look, material_transparentShadows) != 0u) || (plan_word(o, traceplan_clearShadows) != 0u);
            if (clear && real_of(p[tracepath_pdf]) > 0.0f) {
                tracepath_put(p, tracepath_lastDist, real_of(p[tracepath_lastDist]) + dist);
            } else {
                if (!clear) {
                    p[tracepath_caustic] = 1u;
                }
                p[tracepath_pdf] = 0u;
                p[tracepath_lastDist] = 0u;
            }
            tracepath_free16(p);
            tracepath_ray(p, traceskin_off(w, x, vec_mul(g, -1.0f)), d);
            return true;
        }
        vec_store(p, tracepath_weight, vec_mul(vec_scale(k, front), all / rr));
        tracepath_ray(p, outer, m);
        if (plan_word(o, traceplan_photons) > 0u) {
            if (p[tracepath_receiver] != 0u) {
                p[tracepath_caustic] = 1u;
            }
        } else {
            p[tracepath_receiver] = 0u;
        }
        tracepath_bounced(p, bounce, true);
        return true;
    }
    bool spectral = real_of(look_word(w, look, material_dispersion)) > 0.0f && (real_of(p[tracepath_lambda]) == 0.0f);
    uint band = (p[tracepath_sample] + uint(num_hash(word64(p, tracepath_key, 158u) + 31u) % 3u)) % 3u;
    if (spectral) {
        float u = num_unit(num_hash2(word64(p, tracepath_key, 158u), p[tracepath_sample] / 3u + 47u));
        float nm = 0.425f + 0.085f * u;
        if (band == 0u) {
            nm = 0.6f + 0.07f * u;
        } else if (band == 1u) {
            nm = 0.51f + 0.09f * u;
        }
        tracepath_put(p, tracepath_lambda, nm);
    }
    bool entry = s[bsdfwide_front] != 0u;
    float ior = index;
    if (real_of(look_word(w, look, material_dispersion)) > 0.0f) {
        ior = index + tracestack_indexOf(w, look, real_of(p[tracepath_lambda])) - real_of(look_word(w, look, material_ior));
    }
    uint object = s[bsdfwide_object];
    float eta = tracestack_eta(w, q, tracestack_size, object, rank, ior, entry, real_of(p[tracepath_lambda]));
    float frost = num_clamp01(bsdfwide_masked(w, s, look, material_transmissionRoughness, material_transmissionRoughnessMask));
    bool crosses = false;
    bool total = false;
    float3 to = d;
    if (frost > 0.0f) {
        trace_Pair u = trace_draw(digits, word64(p, tracepath_key, 158u), p[tracepath_sample], axis + 3u);
        bsdfwide_Bend b = bsdfwide_bend(s, w, d, eta, frost, event, u.a, u.b, choice.a);
        if (b.kind == 0u) {
            return false;
        }
        crosses = b.kind == 2u;
        total = b.kind == 3u;
        to = float3(b.x, b.y, b.z);
        k = vec_scale(k, float3(b.r, b.g, b.b));
        if (frost > 0.06f) {
            p[tracepath_chain] = 0u;
        }
        float alpha = num_max(0.0001f, frost * frost);
        if (crosses) {
            tracepath_put(p, tracepath_spread, real_of(p[tracepath_spread]) * eta);
        }
        tracepath_put(p, tracepath_spread, num_max(real_of(p[tracepath_spread]), alpha));
        tracepath_soften(p, o, alpha);
    } else {
        float ci = num_clamp01(0.0f - vec_dot(n, d));
        float c2 = 1.0f - eta * eta * (1.0f - ci * ci);
        to = tracepath_mirror(d, n);
        total = c2 <= 0.0f;
        if (!total) {
            float ct = sqrt(c2);
            float3 rho = tracepath_gray(bsdf_fresnel(ci, eta));
            if (films) {
                if (entry) {
                    rho = bsdfwide_filmOf(w, look, ci);
                } else {
                    rho = bsdfwide_filmOf(w, look, ct);
                }
            }
            float odds = (rho.x + rho.y + rho.z) * 0.3333333333333333f;
            if (probes && odds > 0.0f) {
                if (tracepath_glint(w, t, o, digits, plate, p, r, q, v, outer, to, bounce, vec_scale(k, rho), event)) {
                    odds = 0.0f;
                }
            }
            if (choice.a < odds) {
                k = vec_mul(vec_scale(k, rho), 1.0f / odds);
            } else {
                crosses = true;
                k = vec_mul(vec_scale(k, vec_sub(tracepath_gray(1.0f), rho)), 1.0f / (1.0f - odds));
                to = vec_unit(vec_add(vec_mul(d, eta), vec_mul(n, eta * ci - ct)));
                tracepath_put(p, tracepath_spread, real_of(p[tracepath_spread]) * eta);
            }
        }
    }
    if ((crosses && real_of(p[tracepath_pdf]) > 0.0f) && ((w[scene_word(w, 14u) + object * worldwide_objectSize + worldwide_objectDuty] & worldwide_isShell) != 0u)) {
        tracepath_put(p, tracepath_lastDist, real_of(p[tracepath_lastDist]) + dist);
        tracestack_cross(q, tracestack_size, object, rank, look, entry);
        tracepath_ray(p, traceskin_off(w, x, vec_mul(g, -1.0f)), to);
        vec_store(p, tracepath_weight, k);
        return true;
    }
    p[tracepath_pdf] = 0u;
    p[tracepath_lastDist] = 0u;
    if (crosses) {
        if (spectral) {
            float3 hero = float3(0.0f, 0.0f, k.z * 3.0f);
            if (band == 0u) {
                hero = float3(k.x * 3.0f, 0.0f, 0.0f);
            } else if (band == 1u) {
                hero = float3(0.0f, k.y * 3.0f, 0.0f);
            }
            k = hero;
        }
        tracestack_cross(q, tracestack_size, object, rank, look, entry);
        p[tracepath_caustic] = 1u;
        if (num_abs(eta - 1.0f) < 0.0001f) {
            tracepath_free16(p);
        }
        tracepath_ray(p, traceskin_off(w, x, vec_mul(g, -1.0f)), to);
    } else {
        if (spectral) {
            p[tracepath_lambda] = 0u;
        }
        tracepath_ray(p, outer, to);
        if (!total) {
            p[tracepath_receiver] = 0u;
        }
        tracepath_bounced(p, bounce, !total);
    }
    vec_store(p, tracepath_weight, k);
    return true;
}

template <typename W_>
static uint worldwide_asks(W_ w, uint look) {
    return worldwide_indirect | (worldwide_indirect << look_word(w, look, material_reflectionSet));
}

static float bsdffiber_sat(float x) {
    return num_clamp01(x);
}

template <typename F_>
static void bsdffiber_chord(F_ f, uint at, float h, uint to) {
    float t = h * real_of(f[at + bsdffiber_ratioAt]);
    float fr = bsdf_fresnel(bsdffiber_sat(real_of(f[at + bsdffiber_cosineAt]) * sqrt(bsdffiber_sat(1.0f - h * h))), 1.0f / 1.55f);
    float root = sqrt(num_max(0.0f, 1.0f - t * t));
    for (uint c = 0u; c < 3u; c++) {
        float beam = num_exp(real_of(f[at + bsdffiber_opticalAt + c]) * root);
        float bounce = fr * beam;
        float a = (1.0f - fr) * (1.0f - fr) * beam;
        f[to + bsdffiber_tt + c] = word_of(a);
        f[to + bsdffiber_trt + c] = word_of(a * bounce);
        f[to + bsdffiber_tail + c] = word_of(a * bounce * bounce / num_max(1.0f - bounce, 1e-10f));
    }
    f[to + bsdffiber_first] = word_of(fr);
    f[to + bsdffiber_offset] = word_of(-2.0f * num_asin(num_clamp(h, -1.0f, 1.0f)));
    f[to + bsdffiber_step] = word_of(num_pi() + 2.0f * num_asin(num_clamp(t, -1.0f, 1.0f)));
}

template <typename V_>
static float bsdffiber_lum(V_ v, uint at) {
    return 0.2126f * real_of(v[at]) + 0.7152f * real_of(v[at + 1u]) + 0.0722f * real_of(v[at + 2u]);
}

template <typename F_>
static void bsdffiber_neighbors(F_ f, uint at) {
    uint o = at + bsdffiber_opticalAt;
    float a = bsdffiber_sat(0.2126f * num_exp(real_of(f[o])) + 0.7152f * num_exp(real_of(f[o + 1u])) + 0.0722f * num_exp(real_of(f[o + 2u])));
    float k = 0.75f * a * a;
    for (uint i = 0u; i < 3u; i++) {
        float x = real_of(f[at + bsdffiber_chordAt + i]);
        f[at + bsdffiber_bulkAt + i] = word_of(x * k);
        f[at + bsdffiber_chordAt + i] = word_of(x - x * k);
    }
    f[at + bsdffiber_diffuseAt] = word_of(bsdffiber_lum(f, at + bsdffiber_bulkAt));
    f[at + bsdffiber_returnAt] = word_of(0.035f * a / (1.0f - 0.93f * a));
}

static bsdffiber_Panel bsdffiber_panel(float a, float w) {
    float x = a + w * 0.2113248654051871f;
    float y = a + w * 0.7886751345948129f;
    float k = (num_sin(a + w) - num_sin(a)) / (num_cos(x) + num_cos(y));
    return bsdffiber_Panel{num_sin(x), num_sin(y), k * num_cos(x), k * num_cos(y)};
}

static float bsdffiber_escape(float m, float v) {
    float x = num_max(m, 0.0f);
    return x / num_max(x + v, 1e-10f);
}

template <typename F_>
static float bsdffiber_beds(F_ f, uint at, float3 color) {
    float scale = real_of(f[at + bsdffiber_scaleAt]);
    float clip = real_of(f[at + bsdffiber_clipAt]);
    float tv = bsdffiber_sat(vec_dot(vec_load(f, at + bsdffiber_radialAt), vec_load(f, at + bsdffiber_normalAt)));
    float ts = sqrt(bsdffiber_sat(1.0f - tv * tv));
    f[at + bsdffiber_transverseAt] = word_of(tv);
    uint panels = uint(num_max(8.0f, num_ceil(0.5f * num_pi() / scale)));
    f[at + bsdffiber_panelsAt] = panels;
    uint table = at + bsdffiber_size + 12u;
    for (uint j = 0u; j < 16u; j++) {
        float q = num_mix(clip, 1.0f - clip, (float(j) + 0.5f) / 16.0f);
        float lg = scale * num_log(q / (1.0f - q));
        f[table + j * 2u] = word_of(num_cos(lg));
        f[table + j * 2u + 1u] = word_of(num_sin(lg));
    }
    float rest = 0.5f - tv * 0.3183098861837907f;
    if (ts > 0.0f) {
        rest = 0.5f - tv * 0.3183098861837907f * num_log((1.0f + ts) / num_max(tv, 1e-10f)) / ts;
    }
    for (uint k = 0u; k < 4u; k++) {
        f[at + bsdffiber_weightsAt + k] = 0u;
    }
    float wide = 0.5f * num_pi() / float(panels);
    uint c = at + bsdffiber_size;
    for (uint i = 0u, i_end = panels * 2u; i < i_end; i++) {
        bsdffiber_Panel q = bsdffiber_panel(float(i / 2u) * wide, wide);
        float h = q.x;
        float k = q.wx;
        if ((i & 1u) == 1u) {
            h = q.y;
            k = q.wy;
        }
        bsdffiber_chord(f, at, h, c);
        for (uint order = 0u; order < 4u; order++) {
            float free = rest;
            if (order < 3u) {
                float base = real_of(f[c + bsdffiber_offset]) + real_of(f[c + bsdffiber_step]) * float(order);
                float cb = num_cos(base);
                float sb = num_sin(base);
                free = 0.0f;
                for (uint j = 0u; j < 16u; j++) {
                    float cj = real_of(f[table + j * 2u]);
                    float sj = real_of(f[table + j * 2u + 1u]);
                    float x = tv * (cb * cj - sb * sj);
                    float y = ts * (sb * cj + cb * sj);
                    free = free + bsdffiber_escape(x + y, tv) + bsdffiber_escape(x - y, tv);
                }
                free = free / 32.0f;
            }
            if (order == 0u) {
                float e = real_of(f[c + bsdffiber_first]);
                f[at + bsdffiber_weightsAt] = word_of(real_of(f[at + bsdffiber_weightsAt]) + k * free * e);
                for (uint b = 0u; b < 3u; b++) {
                    f[at + bsdffiber_bulkAt + b] = word_of(real_of(f[at + bsdffiber_bulkAt + b]) + k * (1.0f - free) * e);
                }
            } else {
                uint from = c + (order - 1u) * 3u;
                f[at + bsdffiber_weightsAt + order] = word_of(real_of(f[at + bsdffiber_weightsAt + order]) + k * free * bsdffiber_lum(f, from));
                for (uint b = 0u; b < 3u; b++) {
                    f[at + bsdffiber_bulkAt + b] = word_of(real_of(f[at + bsdffiber_bulkAt + b]) + k * (1.0f - free) * real_of(f[from + b]));
                }
            }
        }
    }
    vec_store(f, at + bsdffiber_bulkAt, vec_scale(vec_load(f, at + bsdffiber_bulkAt), color));
    f[at + bsdffiber_diffuseAt] = word_of(bsdffiber_lum(f, at + bsdffiber_bulkAt));
    float total = real_of(f[at + bsdffiber_diffuseAt]);
    for (uint k = 0u; k < 4u; k++) {
        total = total + real_of(f[at + bsdffiber_weightsAt + k]);
    }
    return total;
}

template <typename F_>
static void bsdffiber_setup(F_ f, uint at, float3 axis, float3 view, float3 color, float rough, float around, float h, bool bed, float3 normal, bool lock) {
    float3 r = bsdffiber_radial(axis, view);
    vec_store(f, at + bsdffiber_radialAt, r);
    vec_store(f, at + bsdffiber_axisAt, axis);
    float sine = num_clamp(vec_dot(view, axis), -1.0f, 1.0f);
    float cosine = sqrt(bsdffiber_sat(1.0f - sine * sine));
    f[at + bsdffiber_sineAt] = word_of(sine);
    f[at + bsdffiber_cosineAt] = word_of(cosine);
    float ct = sqrt(1.0f - sine / 1.55f * (sine / 1.55f));
    f[at + bsdffiber_ratioAt] = word_of(cosine / (1.55f * ct));
    float n = num_clamp(around, 0.04f, 1.0f);
    float scale = 0.626657069f * (0.265f * n + 1.194f * n * n + 5.372f * num_pow(n, 22.0f));
    float clip = 1.0f / (1.0f + num_exp(num_pi() / scale));
    f[at + bsdffiber_scaleAt] = word_of(scale);
    f[at + bsdffiber_clipAt] = word_of(clip);
    float d = 5.969f + n * (-0.215f + n * (2.532f + n * (-10.73f + n * (5.574f + 0.245f * n))));
    float3 a = float3(num_log(num_max(color.x, 1e-10f)) / d, num_log(num_max(color.y, 1e-10f)) / d, num_log(num_max(color.z, 1e-10f)) / d);
    vec_store(f, at + bsdffiber_opticalAt, vec_mul(vec_scale(a, a), -2.0f / ct));
    float beta = num_clamp(rough, 0.04f, 1.0f);
    float v = 0.726f * beta + 0.812f * beta * beta + 3.7f * num_pow(beta, 20.0f);
    f[at + bsdffiber_varianceAt] = word_of(v * v);
    for (uint i = 0u; i < 4u; i++) {
        float shift = 0.0f;
        if (i == 0u) {
            shift = -2.0f;
        }
        if (i == 1u) {
            shift = 1.0f;
        }
        if (i == 2u) {
            shift = 4.0f;
        }
        shift = shift * 0.05235987755982988f;
        float s = num_sin(shift);
        float c = num_cos(shift);
        f[at + bsdffiber_sinesAt + i * 2u] = word_of(cosine * s - sine * c);
        f[at + bsdffiber_sinesAt + i * 2u + 1u] = word_of(num_abs(cosine * c + sine * s));
    }
    f[at + bsdffiber_panelsAt] = 0u;
    f[at + bsdffiber_diffuseAt] = 0u;
    f[at + bsdffiber_returnAt] = 0u;
    vec_store(f, at + bsdffiber_bulkAt, float3(0.0f, 0.0f, 0.0f));
    vec_store(f, at + bsdffiber_normalAt, normal);
    float total = 0.0f;
    if (!bed) {
        bsdffiber_chord(f, at, num_clamp(h, -1.0f, 1.0f), at + bsdffiber_chordAt);
        if (lock) {
            bsdffiber_neighbors(f, at);
        }
        f[at + bsdffiber_weightsAt] = f[at + bsdffiber_chordAt + bsdffiber_first];
        for (uint k = 0u; k < 3u; k++) {
            f[at + bsdffiber_weightsAt + 1u + k] = word_of(bsdffiber_lum(f, at + bsdffiber_chordAt + k * 3u));
        }
        for (uint k = 0u; k < 4u; k++) {
            total = total + real_of(f[at + bsdffiber_weightsAt + k]);
        }
        total = total + real_of(f[at + bsdffiber_diffuseAt]);
    } else {
        total = bsdffiber_beds(f, at, color);
    }
    for (uint k = 0u; k < 4u; k++) {
        f[at + bsdffiber_weightsAt + k] = word_of(real_of(f[at + bsdffiber_weightsAt + k]) / total);
    }
    f[at + bsdffiber_diffuseAt] = word_of(real_of(f[at + bsdffiber_diffuseAt]) / total);
}

template <typename S_>
static float bsdfwide_real(S_ s, uint at) {
    return real_of(s[at]);
}

template <typename S_>
static void bsdfwide_put(S_ s, uint at, float x) {
    s[at] = word_of(x);
}

template <typename W_, typename S_>
static float3 tracemap_tint(W_ w, uint m, float3 base, S_ s, uint at) {
    if (m == 0u) {
        return base;
    }
    float3 c = tracemap_color(tracemap_mask(w, m, s, at));
    if ((m & material_replaceBit) != 0u) {
        return c;
    }
    return vec_scale(base, c);
}

template <typename W_, typename S_>
static float3 bsdfwide_maskedColor(W_ w, S_ s, uint m, uint at, uint mask) {
    return tracemap_tint(w, w[m + mask], vec_load(w, m + at), s, bsdfwide_spot);
}

static float bsdfwide_aspectOf(float anisotropy) {
    return sqrt(1.0f - 0.92f * num_abs(anisotropy));
}

template <typename S_>
static void bsdfwide_setWidths(S_ s, uint at, float alpha, float anisotropy) {
    float aspect = bsdfwide_aspectOf(anisotropy);
    uint x = word_of(num_max(0.0004f, alpha / aspect));
    uint y = word_of(num_max(0.0004f, alpha * aspect));
    if (anisotropy < 0.0f) {
        s[at] = y;
        s[at + 1u] = x;
    } else {
        s[at] = x;
        s[at + 1u] = y;
    }
}

static float bsdf_normalReflectance(float ior) {
    float r = (1.0f - ior) / (1.0f + ior);
    return r * r;
}

static bool bsdfwide_oneOf(float3 x) {
    return ((x.x == 1.0f) && (x.y == 1.0f)) && (x.z == 1.0f);
}

static float bsdfwide_largest(float3 v) {
    return num_max(v.x, num_max(v.y, v.z));
}

static float3 bsdfwide_over(float3 a, float3 b) {
    return float3(a.x + (1.0f - a.x) * b.x, a.y + (1.0f - a.y) * b.y, a.z + (1.0f - a.z) * b.z);
}

template <typename S_>
static void bsdfwide_keepWidths(S_ s, uint at, bsdfcloth_Widths x) {
    bsdfwide_put(s, at, x.along);
    bsdfwide_put(s, at + 1u, x.across);
    bsdfwide_put(s, at + 2u, x.throughAlong);
    bsdfwide_put(s, at + 3u, x.throughAcross);
}

static bsdfcloth_Widths bsdfcloth_widths(float rough, float through, float anisotropy) {
    float k = num_clamp01(num_abs(anisotropy));
    float a = num_clamp(0.5f * num_max(0.015f, rough * rough), 0.012f, 2.0f);
    float b = num_clamp(0.5f * num_max(0.025f, through * through), 0.02f, 2.0f);
    return bsdfcloth_Widths{a, num_clamp(num_mix(a, 1.5f, k), 0.012f, 4.0f), b, num_clamp(num_mix(b, 2.5f, k), 0.02f, 4.0f)};
}

static float bsdfcloth_surfaceShare(float surface, float through) {
    if (surface <= 1e-06f) {
        return 0.0f;
    }
    if (through <= 1e-06f) {
        return 1.0f;
    }
    return num_clamp(surface / (surface + through), 0.1f, 0.9f);
}

template <typename S_, typename W_>
static float3 bsdfwide_yarns(S_ s, W_ w, uint m, float3 lv, float3 fd, float3 td, float3 f, float3 t, float alpha, float weftAlpha, float stretch, float twist, float mix, float part) {
    float dye = real_of(look_word(w, m, material_fiberThrough));
    float soft = num_max(0.04f, real_of(look_word(w, m, material_fiberThroughRoughness)));
    float crisp = real_of(look_word(w, m, material_fiberSurface));
    float k = 1.0f - num_clamp01(lv.z);
    k = k * k * k * k * k;
    float3 clear = bsdfwide_clip(vec_mul(bsdfwide_over(fd, vec_mul(td, k)), crisp));
    float3 top = bsdfwide_clip(vec_mul(bsdfwide_over(f, vec_mul(t, k)), crisp));
    float3 tint = vec_load(w, m + material_fiberTint);
    float3 other = bsdfwide_gray(1.0f);
    if (look_word(w, m, material_weaveWarp) != 0u) {
        other = vec_load(w, m + material_weftTint);
    }
    if ((twist != 0.0f) && !(mix > 0.0f)) {
        tint = vec_scale(tint, other);
    }
    float q = (1.0f - part) * dye * real_of(s[bsdfwide_ao]);
    float3 left = float3(1.0f - clear.x, 1.0f - clear.y, 1.0f - clear.z);
    float3 deep = vec_mul(left, q);
    float r = sqrt(alpha);
    float3 first = vec_scale(deep, tint);
    s[bsdfwide_cloth] = 1u;
    if (stretch < 0.0f) {
        s[bsdfwide_cloth] = 2u;
    }
    vec_store(s, bsdfwide_f0d, top);
    vec_store(s, bsdfwide_boost, first);
    bsdfwide_keepWidths(s, bsdfwide_clothWidths, bsdfcloth_widths(r, num_max(soft, r), stretch));
    bsdfwide_put(s, bsdfwide_clothPick, bsdfcloth_surfaceShare(bsdfwide_largest(top), bsdfwide_largest(first)));
    float3 total = vec_add(top, first);
    if (mix > 0.0f) {
        r = sqrt(weftAlpha);
        float3 second = vec_scale(first, other);
        vec_store(s, bsdfwide_weftBoost, second);
        bsdfwide_keepWidths(s, bsdfwide_clothWidths + 4u, bsdfcloth_widths(r, num_max(soft, r), twist));
        bsdfwide_put(s, bsdfwide_clothPick + 1u, bsdfcloth_surfaceShare(bsdfwide_largest(top), bsdfwide_largest(second)));
        total = vec_mix(total, vec_add(top, second), mix);
    }
    vec_store(s, bsdfwide_under, bsdfwide_clip(vec_mul(left, 1.0f - dye)));
    return total;
}

template <typename LUT_>
static bsdf_Pair bsdfwide_energyAt(LUT_ lut, uint k, float x, float y) {
    uint i = uint(x);
    uint j = uint(y);
    if (i > 26u) {
        i = 26u;
    }
    if (j > 26u) {
        j = 26u;
    }
    float fx = x - float(i);
    float fy = y - float(j);
    uint p = k * bsdfwide_block + (j * 28u + i) * 2u;
    float a = real_of(lut[p]) * (1.0f - fx) + real_of(lut[p + 2u]) * fx;
    float b = real_of(lut[p + 56u]) * (1.0f - fx) + real_of(lut[p + 58u]) * fx;
    float c = real_of(lut[p + 1u]) * (1.0f - fx) + real_of(lut[p + 3u]) * fx;
    float d = real_of(lut[p + 57u]) * (1.0f - fx) + real_of(lut[p + 59u]) * fx;
    return bsdf_Pair{a + (b - a) * fy, c + (d - c) * fy};
}

static float bsdfwide_stretchOf(float anisotropy) {
    return num_clamp01((1.0f - bsdfwide_aspectOf(anisotropy)) * 1.3943767519361134f) * 9.0f;
}

template <typename LUT_>
far_call static bsdf_Pair bsdfwide_energy(LUT_ lut, float3 v, float roughness, float anisotropy) {
    float x = sqrt(num_clamp01(v.z)) * 27.0f;
    float y = num_clamp01(roughness) * 27.0f;
    if (anisotropy == 0.0f) {
        return bsdfwide_energyAt(lut, 0u, x, y);
    }
    float s = bsdfwide_stretchOf(anisotropy);
    float q = v.x * v.x;
    if (anisotropy < 0.0f) {
        q = v.y * v.y;
    }
    float t = num_clamp01(q / num_max(1e-07f, v.x * v.x + v.y * v.y)) * 4.0f;
    uint i = uint(s);
    uint j = uint(t);
    if (i > 8u) {
        i = 8u;
    }
    if (j > 3u) {
        j = 3u;
    }
    uint k = i * bsdfwide_headings + j;
    float fs = s - float(i);
    float ft = t - float(j);
    bsdf_Pair a = bsdfwide_energyAt(lut, k, x, y);
    bsdf_Pair b = bsdfwide_energyAt(lut, k + 1u, x, y);
    bsdf_Pair c = bsdfwide_energyAt(lut, k + bsdfwide_headings, x, y);
    bsdf_Pair d = bsdfwide_energyAt(lut, k + bsdfwide_headings + 1u, x, y);
    return bsdf_Pair{num_mix(num_mix(a.a, b.a, ft), num_mix(c.a, d.a, ft), fs), num_mix(num_mix(a.b, b.b, ft), num_mix(c.b, d.b, ft), fs)};
}

static float3 bsdfwide_gained(float3 f, bsdf_Pair e) {
    float k = (1.0f - e.a) / num_max(0.0001f, e.a);
    return float3(1.0f + f.x * k, 1.0f + f.y * k, 1.0f + f.z * k);
}

static float3 bsdfwide_totalOf(float3 f, float3 t, bsdf_Pair e, float3 g) {
    return float3(g.x * (f.x * e.a + (1.0f - f.x) * t.x * e.b), g.y * (f.y * e.a + (1.0f - f.y) * t.y * e.b), g.z * (f.z * e.a + (1.0f - f.z) * t.z * e.b));
}

static float bsdf_trapped(float ior) {
    float hemi = num_max(0.0f, num_log((10893.0f * ior - 1438.2f) / (10212.0f * ior + 1.0f - 774.4f * ior * ior)));
    return 1.0f - (1.0f - hemi) / (ior * ior);
}

static float3 bsdfwide_power(float3 c, float k) {
    return float3(num_pow(c.x, k), num_pow(c.y, k), num_pow(c.z, k));
}

static float3 bsdfwide_coatPath(float3 tint, float ior, float mu) {
    if (bsdfwide_oneOf(tint)) {
        return float3(1.0f, 1.0f, 1.0f);
    }
    return bsdfwide_power(tint, 0.5f / bsdfwide_insideCosine(mu, ior));
}

template <typename S_>
static float3 bsdfwide_escapes(S_ s, float3 d, float3 below, float3 total, float3 up, float3 tint, float ior, float mu, float alpha) {
    float inner = bsdf_trapped(ior);
    float direct = bsdf_fresnel(mu, 1.0f / ior);
    vec_store(s, bsdfwide_scratch, d);
    vec_store(s, bsdfwide_scratch + 3u, below);
    vec_store(s, bsdfwide_scratch + 6u, total);
    vec_store(s, bsdfwide_scratch + 9u, up);
    vec_store(s, bsdfwide_scratch + 12u, tint);
    vec_store(s, bsdfwide_scratch + 15u, bsdfwide_coatPath(tint, ior, mu));
    for (uint c = 0u; c < 3u; c++) {
        float shine = real_of(s[bsdfwide_scratch + 6u + c]);
        float whole = num_clamp01(shine + real_of(s[bsdfwide_scratch + 3u + c]) * real_of(s[bsdfwide_scratch + c]));
        float part = num_clamp01(shine / num_max(whole, 1e-06f)) * (1.0f - alpha);
        float k = inner + (direct - inner) * part;
        float color = real_of(s[bsdfwide_scratch + 12u + c]);
        bsdfwide_put(s, bsdfwide_path + c, (1.0f - real_of(s[bsdfwide_scratch + 9u + c])) * (1.0f - k) / num_max(1e-06f, 1.0f - k * whole * color) * real_of(s[bsdfwide_scratch + 15u + c]));
    }
    return vec_load(s, bsdfwide_path);
}

template <typename TABLE_>
static float3 bsdffuzz_terms(TABLE_ table, uint at, float cosine, float rough) {
    float r = num_clamp(rough, 0.01f, 1.0f) * 31.0f;
    float c = num_clamp01(cosine) * 31.0f;
    uint i = uint(r);
    uint j = uint(c);
    if (i > 30u) {
        i = 30u;
    }
    if (j > 30u) {
        j = 30u;
    }
    uint p = at + (i * 32u + j) * 3u;
    float3 a = vec_mix(vec_load(table, p), vec_load(table, p + 3u), c - float(j));
    float3 b = vec_mix(vec_load(table, p + 96u), vec_load(table, p + 99u), c - float(j));
    return vec_mix(a, b, r - float(i));
}

template <typename S_, typename LUT_, typename W_>
static void bsdfwide_addFuzz(S_ s, LUT_ lut, W_ w, uint m, float z, float weight) {
    float cover = num_clamp01(bsdfwide_masked(w, s, m, material_fuzzWeight, material_fuzzWeightMask));
    if (!(cover > 0.0f)) {
        return;
    }
    float3 terms = bsdffuzz_terms(lut, bsdfwide_fuzzBase, z, num_clamp01(bsdfwide_masked(w, s, m, material_fuzzRoughness, material_fuzzRoughnessMask)));
    if (terms.x < 1e-05f || terms.z < 1e-05f) {
        return;
    }
    float3 color = vec_mul(bsdfwide_clip(bsdfwide_maskedColor(w, s, m, material_fuzzColor, material_fuzzColorMask)), real_of(s[bsdfwide_ao]));
    bsdfwide_put(s, bsdfwide_fuzz, cover);
    vec_store(s, bsdfwide_fuzzTint, color);
    vec_store(s, bsdfwide_fuzzTerms, terms);
    float a = cover * terms.z * bsdfwide_largest(color);
    float b = (1.0f - cover * terms.z) * weight;
    if (a > 1e-06f) {
        float pick = 1.0f;
        if (b > 1e-06f) {
            pick = num_clamp(a / (a + b), 0.05f * cover, 0.95f);
        }
        bsdfwide_put(s, bsdfwide_fuzzPick, pick);
        bsdfwide_put(s, bsdfwide_coatPick, real_of(s[bsdfwide_coatPick]) * (1.0f - pick));
        bsdfwide_put(s, bsdfwide_glossPick, real_of(s[bsdfwide_glossPick]) * (1.0f - pick));
    }
}

template <typename S_, typename LUT_, typename W_>
static void bsdfwide_setup(S_ s, LUT_ lut, W_ w, float3 v) {
    uint m = s[bsdfwide_look];
    float3 lv = bsdfwide_into(s, bsdfwide_frame, v);
    lv = float3(lv.x, lv.y, num_max(lv.z, 1e-05f));
    vec_store(s, bsdfwide_view, lv);
    float3 cv = bsdfwide_into(s, bsdfwide_coatFrame, v);
    cv = float3(cv.x, cv.y, num_max(cv.z, 1e-05f));
    vec_store(s, bsdfwide_coatView, cv);
    for (uint i = bsdfwide_kd; i < bsdfwide_fiberAt; i++) {
        s[i] = 0u;
    }
    float3 albedo = vec_load(s, bsdfwide_base);
    vec_store(s, bsdfwide_kd, albedo);
    vec_store(s, bsdfwide_under, bsdfwide_gray(1.0f));
    vec_store(s, bsdfwide_weftBoost, bsdfwide_gray(1.0f));
    if (real_of(s[bsdfwide_strand + 1u]) != 0.0f) {
        float n = real_of(s[bsdfwide_around]);
        bsdffiber_setup(s, bsdfwide_fiberAt, vec_load(s, bsdfwide_frame + 3u), v, albedo, real_of(s[bsdfwide_rough]), n, real_of(s[bsdfwide_strand]), s[bsdfwide_bed] != 0u, vec_load(s, bsdfwide_frame + 6u), s[bsdfwide_lock] != 0u);
        s[bsdfwide_hair] = 1u;
        vec_store(s, bsdfwide_kd, bsdfwide_gray(0.0f));
        bsdfwide_put(s, bsdfwide_glossPick, 1.0f);
        bsdfwide_put(s, bsdfwide_gloss, real_of(s[bsdfwide_rough]));
        s[bsdfwide_alphaX] = s[bsdfwide_rough];
        bsdfwide_put(s, bsdfwide_alphaY, n);
        return;
    }
    uint bits = look_word(w, m, worldwide_derived);
    s[bsdfwide_rock] = look_word(w, m, worldwide_rock);
    float coated = real_of(s[bsdfwide_coat]);
    float leaving = num_max(0.0f, real_of(look_word(w, m, material_diffuseTransmission)));
    float diffuseRough = num_clamp01(real_of(look_word(w, m, material_diffuseRoughness)));
    float strength = num_max(0.0f, real_of(look_word(w, m, material_specularWeight)));
    float3 tinted = bsdfwide_clip(vec_load(w, m + material_specularTint));
    float baseIndex = real_of(look_word(w, m, material_baseIor));
    float nm = real_of(look_word(w, m, material_filmThickness));
    float stretch = real_of(look_word(w, m, material_anisotropy));
    float3 coatColor = vec_load(w, m + material_coatColor);
    float coatIndex = real_of(look_word(w, m, material_coatIor));
    if ((bits & worldwide_isMasked) != 0u) {
        diffuseRough = num_clamp01(bsdfwide_masked(w, s, m, material_diffuseRoughness, material_diffuseRoughnessMask));
        strength = num_max(0.0f, bsdfwide_masked(w, s, m, material_specularWeight, material_specularWeightMask));
        tinted = bsdfwide_clip(bsdfwide_maskedColor(w, s, m, material_specularTint, material_specularTintMask));
        if (look_word(w, m, material_baseIorMask) != 0u) {
            baseIndex = num_clamp(bsdfwide_masked(w, s, m, material_baseIor, material_baseIorMask), 1.0f, 3.0f);
        }
        if (look_word(w, m, material_coatColorMask) != 0u) {
            coatColor = bsdfwide_clip(bsdfwide_maskedColor(w, s, m, material_coatColor, material_coatColorMask));
        }
        if (look_word(w, m, material_coatIorMask) != 0u) {
            coatIndex = num_clamp(bsdfwide_masked(w, s, m, material_coatIor, material_coatIorMask), 1.0f, 3.0f);
        }
        nm = num_clamp(bsdfwide_masked(w, s, m, material_filmThickness, material_filmThicknessMask), 0.0f, 1000000.0f);
        stretch = num_clamp(bsdfwide_masked(w, s, m, material_anisotropy, material_anisotropyMask), -1.0f, 1.0f);
        if (look_word(w, m, material_diffuseTransmissionMask) != 0u) {
            leaving = num_clamp01(bsdfwide_masked(w, s, m, material_diffuseTransmission, material_diffuseTransmissionMask));
        }
    }
    float mix = real_of(s[bsdfwide_weftShare]);
    float twist = real_of(s[bsdfwide_weft]);
    if ((twist != 0.0f) && !(mix > 0.0f)) {
        stretch = twist;
    }
    bool fibers = (bits & worldwide_isFibrous) != 0u;
    if ((bits & worldwide_isSheer) != 0u) {
        bsdfwide_put(s, bsdfwide_forwardG, num_min(real_of(look_word(w, m, material_forwardG)), 0.9f));
        s[bsdfwide_forwardShare] = look_word(w, m, material_forwardWeight);
    }
    bsdfwide_put(s, bsdfwide_coat, coated);
    bsdfwide_put(s, bsdfwide_through, leaving);
    bsdfwide_put(s, bsdfwide_matte, diffuseRough);
    bsdfwide_put(s, bsdfwide_film, nm);
    vec_store(s, bsdfwide_coatTint, coatColor);
    bsdfwide_put(s, bsdfwide_coatIor, coatIndex);
    float coatWidth = real_of(s[bsdfwide_coatRough]);
    if ((coated > 0.0f && leaving > 0.0f) && real_of(s[bsdfwide_footprint]) > 0.0f) {
        float k = num_clamp01(real_of(s[bsdfwide_footprint]) * 18.0f);
        coatWidth = sqrt(num_clamp01(coatWidth * coatWidth + k * k * 0.14f));
    }
    float r = real_of(s[bsdfwide_rough]);
    float alpha = r * r;
    float wider = 0.0f;
    if (coated > 0.0f) {
        float k = coatWidth * coatWidth;
        wider = 2.0f * coated * num_max(0.0f, k * k - real_of(s[bsdfwide_coatWiden]));
        alpha = sqrt(num_min(1.0f, alpha * alpha + wider));
    }
    bsdfwide_setWidths(s, bsdfwide_alphaX, alpha, stretch);
    float weftAlpha = alpha;
    if (mix > 0.0f) {
        float k = real_of(s[bsdfwide_weftRough]);
        weftAlpha = k * k;
        if (coated > 0.0f) {
            weftAlpha = sqrt(num_min(1.0f, weftAlpha * weftAlpha + wider));
        }
        bsdfwide_setWidths(s, bsdfwide_weftX, weftAlpha, twist);
    }
    if (s[bsdfwide_rock] != 0u) {
        return;
    }
    float part = real_of(s[bsdfwide_metal]);
    float normal = bsdf_normalReflectance(baseIndex);
    if (coated > 0.0f) {
        normal = num_mix(normal, bsdf_normalReflectance(baseIndex / coatIndex), coated);
    }
    float dielectric = num_min(1.0f, normal * strength);
    float wet = 1.0f - 0.94f * real_of(s[bsdfwide_water]);
    float3 fd = float3(num_min(1.0f, dielectric * tinted.x), num_min(1.0f, dielectric * tinted.y), num_min(1.0f, dielectric * tinted.z));
    float edge = num_min(1.0f, strength * num_clamp01(25.0f * normal));
    float3 f = vec_mul(vec_mix(fd, albedo, part), wet);
    float3 td = bsdfwide_gray(edge);
    if (!bsdfwide_oneOf(tinted)) {
        float k = edge * (1.0f - dielectric * wet);
        td = float3(k * tinted.x / num_max(1.0f - fd.x * wet, 1e-06f), k * tinted.y / num_max(1.0f - fd.y * wet, 1e-06f), k * tinted.z / num_max(1.0f - fd.z * wet, 1e-06f));
    }
    float3 t = vec_mix(td, bsdfwide_gray(1.0f), part);
    float3 ff = f;
    if (mix > 0.0f) {
        bsdfwide_put(s, bsdfwide_weftMix, mix);
        if (part > 0.0f && (look_word(w, m, material_weaveWarp) != 0u)) {
            float3 wt = vec_load(w, m + material_weftTint);
            float3 even = vec_mix(wt, bsdfwide_gray(1.0f), 1.0f - mix);
            float3 plain = bsdfwide_clip(float3(albedo.x / num_max(even.x, 0.0001f), albedo.y / num_max(even.y, 0.0001f), albedo.z / num_max(even.z, 0.0001f)));
            f = vec_mul(vec_mix(fd, plain, part), wet);
            ff = vec_mul(vec_mix(fd, vec_scale(plain, wt), part), wet);
        }
    }
    fd = vec_mul(fd, wet);
    vec_store(s, bsdfwide_f0d, fd);
    vec_store(s, bsdfwide_tailD, td);
    vec_store(s, bsdfwide_tail, t);
    vec_store(s, bsdfwide_f0, f);
    vec_store(s, bsdfwide_weftF0, ff);
    float3 d = vec_mul(albedo, (1.0f - part) * real_of(s[bsdfwide_ao]));
    vec_store(s, bsdfwide_kd, d);
    float weight = bsdfwide_largest(d);
    if ((bsdfwide_largest(f) != 0.0f) || coated > 0.0f || (bsdfwide_largest(t) != 0.0f) || fibers) {
        float3 below = bsdfwide_gray(1.0f);
        float3 total = bsdfwide_gray(0.0f);
        if (fibers) {
            total = bsdfwide_yarns(s, w, m, lv, fd, td, f, t, alpha, weftAlpha, stretch, twist, mix, part);
            below = vec_load(s, bsdfwide_under);
        } else {
            bsdf_Pair e = bsdfwide_energy(lut, lv, sqrt(alpha), stretch);
            float3 g = bsdfwide_gained(f, e);
            vec_store(s, bsdfwide_boost, g);
            total = bsdfwide_totalOf(f, t, e, g);
            float3 clear = bsdfwide_totalOf(fd, td, e, bsdfwide_gained(fd, e));
            if (mix > 0.0f) {
                e = bsdfwide_energy(lut, lv, sqrt(weftAlpha), twist);
                g = bsdfwide_gained(ff, e);
                vec_store(s, bsdfwide_weftBoost, g);
                total = vec_mix(total, bsdfwide_totalOf(ff, t, e, g), mix);
                clear = vec_mix(clear, bsdfwide_totalOf(fd, td, e, bsdfwide_gained(fd, e)), mix);
            }
            below = bsdfwide_clip(float3(1.0f - clear.x, 1.0f - clear.y, 1.0f - clear.z));
            if (part > 0.0f && part < 1.0f) {
                float k = 1.0f / (1.0f - part);
                below = float3(num_min(below.x, num_clamp01((1.0f - total.x) * k)), num_min(below.y, num_clamp01((1.0f - total.y) * k)), num_min(below.z, num_clamp01((1.0f - total.z) * k)));
            }
            vec_store(s, bsdfwide_under, below);
        }
        float3 up = bsdfwide_gray(0.0f);
        float3 passes = bsdfwide_gray(1.0f);
        if (coated > 0.0f) {
            bsdfwide_put(s, bsdfwide_gloss, num_max(0.0004f, coatWidth * coatWidth));
            bsdf_Pair e = bsdfwide_energyAt(lut, 0u, sqrt(num_clamp01(cv.z)) * 27.0f, num_clamp01(coatWidth) * 27.0f);
            float3 fc = bsdfwide_filmed(w, m, 1.0f, coatIndex, nm);
            float3 g = bsdfwide_gained(fc, e);
            vec_store(s, bsdfwide_coatBoost, g);
            up = bsdfwide_clip(bsdfwide_totalOf(fc, bsdfwide_gray(1.0f), e, g));
            passes = bsdfwide_escapes(s, d, below, total, up, coatColor, coatIndex, cv.z, alpha);
            up = vec_mul(up, coated);
            passes = vec_mix(bsdfwide_gray(1.0f), passes, coated);
        }
        float wc = bsdfwide_largest(up);
        float ws = bsdfwide_largest(vec_scale(passes, total));
        float wd = bsdfwide_largest(vec_scale(passes, vec_scale(below, d)));
        weight = wc + ws + wd;
        float pc = 0.0f;
        float ps = 0.0f;
        if (weight > 1e-06f) {
            if (coated > 0.0f) {
                pc = num_clamp(wc / weight, coated * num_mix(0.25f, 0.05f, coatWidth), 0.95f);
            }
            if (ws > 1e-06f) {
                ps = 1.0f - pc;
                if (wd > 1e-06f) {
                    ps = ps * num_clamp(ws / num_max(ws + wd, 1e-06f), num_mix(0.25f, 0.05f, sqrt(alpha)), 0.98f);
                }
            }
        }
        bsdfwide_put(s, bsdfwide_glossPick, ps);
        bsdfwide_put(s, bsdfwide_coatPick, pc);
        if ((fibers && (ps == 0.0f)) && (pc == 0.0f)) {
            vec_store(s, bsdfwide_kd, vec_scale(d, below));
            vec_store(s, bsdfwide_under, bsdfwide_gray(1.0f));
        }
    } else {
        bsdfwide_put(s, bsdfwide_gloss, num_max(0.0004f, coatWidth * coatWidth));
    }
    bsdfwide_addFuzz(s, lut, w, m, lv.z, weight);
    if ((look_word(w, m, material_grain) == 7u) && !(real_of(s[bsdfwide_fuzz]) > 0.0f)) {
        bsdfwide_put(s, bsdfwide_pile, 0.187f * num_clamp01(real_of(look_word(w, m, material_textureStrength))) * (1.0f - real_of(look_word(w, m, material_metallic))));
    }
}

template <typename W_>
static bool worldcast_walled(W_ w, float3 o, float3 d, float limit, uint mask, float time) {
    if ((scene_word(w, 13u) & worldwide_hasVolume) == 0u) {
        return worldcast_blocked(w, o, d, limit, mask, time);
    }
    return worldcast_blocked(w, o, d, limit, mask << worldwide_onlySolid, time);
}

template <typename W_>
static bool tracepath_fleshy(W_ w, uint look) {
    return real_of(look_word(w, look, material_subsurface)) > 0.0f || real_of(look_word(w, look, material_subsurfaceRadius)) > 0.0f || real_of(w[look + material_subsurfaceRadius + 1u]) > 0.0f || real_of(w[look + material_subsurfaceRadius + 2u]) > 0.0f;
}

template <typename S_>
static float traceskin_real(S_ s, uint at) {
    return real_of(s[at]);
}

static float3 traceskin_each(float x) {
    return float3(x, x, x);
}

template <typename S_>
static float bsdfwide_fuzzChance(S_ s) {
    float p = real_of(s[bsdfwide_fuzzPick]);
    if (!(p > 0.0f)) {
        return 0.0f;
    }
    return num_min(p, num_max(0.0f, 1.0f - real_of(s[bsdfwide_glossPick]) - real_of(s[bsdfwide_coatPick])));
}

template <typename S_>
static void traceskin_put(S_ s, uint at, float x) {
    s[at] = word_of(x);
}

template <typename S_>
static void traceskin_glossOnly(S_ s) {
    vec_store(s, bsdfwide_kd, traceskin_each(0.0f));
    float pf = bsdfwide_fuzzChance(s);
    float ps = real_of(s[bsdfwide_glossPick]);
    float pc = real_of(s[bsdfwide_coatPick]);
    float sum = ps + pc + pf;
    if (sum > 0.0f) {
        traceskin_put(s, bsdfwide_glossPick, ps / sum);
        traceskin_put(s, bsdfwide_coatPick, pc / sum);
        traceskin_put(s, bsdfwide_fuzzPick, pf / sum);
    } else {
        traceskin_put(s, bsdfwide_glossPick, 1.0f);
        s[bsdfwide_coatPick] = 0u;
    }
}

static float traceskin_diffusion(float base, float k) {
    float q = num_abs(base - 0.33f);
    return num_max(k / (3.5f + 100.0f * q * q * q * q), 1e-20f);
}

template <typename W_>
static float3 traceskin_reach(W_ w, uint m, float3 base) {
    float mm = real_of(look_word(w, m, material_subsurface));
    float3 r = vec_load(w, m + material_subsurfaceRadius);
    if (num_max(r.x, num_max(r.y, r.z)) > 0.0f) {
        float k = 1.0f;
        if (mm > 0.0f) {
            k = mm;
        }
        return float3(num_max(r.x * k, 1e-05f), num_max(r.y * k, 1e-05f), num_max(r.z * k, 1e-05f));
    }
    return float3(traceskin_diffusion(base.x, 2.353f * mm), traceskin_diffusion(base.y, 0.879f * mm), traceskin_diffusion(base.z, 0.666f * mm));
}

static float traceskin_single(float a, float g) {
    float v = 4.09712f + 4.20863f * a - sqrt(num_max(0.0f, 9.59217f + 41.6808f * a + 17.7126f * a * a));
    float s = num_clamp01(v * v);
    return num_clamp((1.0f - s) / num_max(1e-06f, 1.0f - g * s), 0.0f, 0.999999f);
}

template <typename W_>
static worldcast_Hit traceskin_wall(W_ w, uint object, float3 o, float3 d, float far, float time) {
    float gone = 0.0f;
    float3 at = o;
    for (uint i = 0u; i < 16u; i++) {
        worldcast_Hit h = worldcast_solid(w, at, d, far - gone, worldwide_shadow, time);
        if (!h.found) {
            return h;
        }
        gone = gone + h.t;
        if (h.object == object) {
            return worldcast_Hit{gone, h.u, h.v, h.triangle, h.object, true};
        }
        at = vec_add(o, vec_mul(d, gone));
        if (far - gone <= 1e-06f) {
            return worldcast_Hit{far, 0.0f, 0.0f, 0u, worldcast_none, false};
        }
    }
    return worldcast_Hit{far, 0.0f, 0.0f, 0u, worldcast_none, false};
}

static float traceskin_faded(float s, float t) {
    float x = s * t;
    if (x > 80.0f) {
        return 0.0f;
    }
    return num_exp(0.0f - x);
}

template <typename K_>
static void traceskin_basis(K_ k, float3 d) {
    float3 x = tracesurface_across(d);
    vec_store(k, tracesurface_right, x);
    vec_store(k, tracesurface_up, vec_cross(d, x));
    vec_store(k, tracesurface_forward, d);
}

template <typename W_, typename R_>
static float3 traceskin_normalOf(W_ w, R_ r) {
    float3 n = vec_load(r, bsdfwide_level);
    float sign = 1.0f;
    if (r[bsdfwide_front] == 0u) {
        sign = -1.0f;
    }
    if (look_word(w, r[bsdfwide_look], material_normalMap) == 0u) {
        return vec_mul(n, sign);
    }
    float3 z = vec_load(r, bsdfwide_frame + 6u);
    float k = num_max(0.05f, vec_dot(z, n));
    float3 slope = vec_sub(vec_mul(z, 1.0f / k), n);
    return vec_unit(vec_add(vec_mul(n, sign), slope));
}

template <typename W_, typename R_, typename K_>
static bool traceskin_walk(W_ w, uint object, float3 base, float3 p, float3 axis, float3 d, float g, float time, ulong seed, R_ r, K_ k) {
    float3 a = bsdfwide_clip(base);
    if (num_max(a.x, num_max(a.y, a.z)) <= 0.0f) {
        return false;
    }
    float3 st = float3(1.0f / d.x, 1.0f / d.y, 1.0f / d.z);
    float3 ss = float3(traceskin_single(a.x, g) * st.x, traceskin_single(a.y, g) * st.y, traceskin_single(a.z, g) * st.z);
    float3 down = vec_mul(axis, -1.0f);
    float3 at = traceskin_off(w, p, down);
    uint n = 0u;
    float u = traceskin_chance(seed, 0u) * 0.9999f;
    bsdf_Pair q = bsdf_disk(traceskin_chance(seed, 1u), u);
    float3 x = tracesurface_across(down);
    float3 y = vec_cross(down, x);
    float3 way = vec_unit(vec_add(vec_mul(down, sqrt(num_max(1e-06f, 1.0f - u))), vec_add(vec_mul(x, q.a), vec_mul(y, q.b))));
    float3 f = traceskin_each(1.0f);
    n = 2u;
    for (uint step = 0u; step < 32u; step++) {
        float sum = f.x + f.y + f.z;
        if (!(sum > 1e-20f)) {
            return false;
        }
        u = traceskin_chance(seed, n);
        float rate = st.z;
        if (u < f.x / sum) {
            rate = st.x;
        } else if (u < (f.x + f.y) / sum) {
            rate = st.y;
        }
        float t = 0.0f - num_log(num_max(1e-07f, 1.0f - traceskin_chance(seed, n + 1u))) / rate;
        if (!(t > 0.0f)) {
            return false;
        }
        worldcast_Hit h = traceskin_wall(w, object, at, way, t, time);
        if (h.found) {
            float3 e = float3(traceskin_faded(st.x, h.t), traceskin_faded(st.y, h.t), traceskin_faded(st.z, h.t));
            float pdf = (f.x * e.x + f.y * e.y + f.z * e.z) / sum;
            if (!(pdf > 1e-30f)) {
                return false;
            }
            f = vec_mul(vec_scale(f, e), 1.0f / pdf);
            vec_store(k, traceskin_found, float3(num_clamp(f.x, 0.0f, 64.0f), num_clamp(f.y, 0.0f, 64.0f), num_clamp(f.z, 0.0f, 64.0f)));
            traceskin_basis(k, way);
            tracesurface_read(r, w, h, at, way, time, k, false);
            float3 facet = vec_mul(vec_load(r, bsdfwide_geometric), -1.0f);
            float3 normal = traceskin_normalOf(w, r);
            if (vec_dot(normal, facet) < 0.0f) {
                normal = vec_mul(vec_load(r, bsdfwide_level), -1.0f);
            }
            if (vec_dot(normal, facet) < 0.0f) {
                normal = facet;
            }
            vec_store(k, traceskin_place, vec_load(r, bsdfwide_point));
            vec_store(k, traceskin_place + 3u, normal);
            vec_store(k, traceskin_place + 6u, facet);
            return true;
        }
        at = vec_add(at, vec_mul(way, t));
        float3 e = float3(traceskin_faded(st.x, t), traceskin_faded(st.y, t), traceskin_faded(st.z, t));
        float pdf = (f.x * st.x * e.x + f.y * st.y * e.y + f.z * st.z * e.z) / sum;
        if (!(pdf > 1e-30f)) {
            return false;
        }
        f = vec_mul(vec_scale(f, vec_scale(ss, e)), 1.0f / pdf);
        if (step >= 4u) {
            float live = num_clamp(num_max(f.x, num_max(f.y, f.z)), 0.05f, 0.95f);
            if (traceskin_chance(seed, n + 2u) >= live) {
                return false;
            }
            f = vec_mul(f, 1.0f / live);
        }
        way = tracevolume_turn(way, g, traceskin_chance(seed, n + 3u), traceskin_chance(seed, n + 4u));
        n = n + 5u;
    }
    return false;
}

template <typename S_>
static void traceskin_frames(S_ s, float3 n) {
    float3 x = tracesurface_across(n);
    float3 y = vec_cross(n, x);
    for (uint i = 0u; i < 2u; i++) {
        uint at = i * 9u;
        vec_store(s, bsdfwide_frame + at, x);
        vec_store(s, bsdfwide_frame + at + 3u, y);
        vec_store(s, bsdfwide_frame + at + 6u, n);
    }
}

template <typename S_>
static float3 bsdfwide_seen(S_ s) {
    float3 c = vec_scale(vec_load(s, bsdfwide_kd), vec_load(s, bsdfwide_under));
    float k = real_of(s[bsdfwide_coat]);
    if (k > 0.0f) {
        float3 q = vec_scale(vec_load(s, bsdfwide_path), bsdfwide_coatPath(vec_load(s, bsdfwide_coatTint), real_of(s[bsdfwide_coatIor]), 0.6666666666666666f));
        c = vec_scale(c, vec_mix(bsdfwide_gray(1.0f), q, k));
    }
    if (real_of(s[bsdfwide_fuzz]) > 0.0f) {
        float3 q = vec_load(s, bsdfwide_fuzzTint);
        c = vec_mix(c, q, real_of(s[bsdfwide_fuzz]) * real_of(s[bsdfwide_fuzzTerms + 2u]));
    }
    return c;
}

template <typename S_, typename K_>
static void traceskin_arrive(S_ s, K_ k, uint at, bool base) {
    vec_store(s, bsdfwide_point, vec_load(k, at));
    vec_store(s, bsdfwide_geometric, vec_load(k, at + 6u));
    float3 n = vec_load(k, at + 3u);
    traceskin_frames(s, n);
    if (real_of(s[bsdfwide_coat]) > 0.0f && base) {
        float3 c = bsdfwide_seen(s);
        vec_store(s, bsdfwide_kd, c);
        vec_store(s, bsdfwide_under, traceskin_each(1.0f));
    }
    float3 up = float3(0.0f, 0.0f, 1.0f);
    vec_store(s, bsdfwide_view, up);
    vec_store(s, bsdfwide_coatView, up);
    s[bsdfwide_glossPick] = 0u;
    s[bsdfwide_coatPick] = 0u;
    s[bsdfwide_coat] = 0u;
}

template <typename W_, typename R_, typename K_>
static bool traceskin_receiver(W_ w, uint object, float3 start, float3 axis, float far, float time, float side, float metalDraw, R_ r, K_ k, uint to) {
    float3 d = vec_mul(axis, -1.0f);
    worldcast_Hit h = worldcast_solid(w, start, d, far, worldwide_shadow, time);
    if (!h.found || (h.object != object)) {
        return false;
    }
    traceskin_basis(k, d);
    tracesurface_read(r, w, h, start, d, time, k, false);
    float3 n = vec_load(r, bsdfwide_level);
    if (r[bsdfwide_front] == 0u) {
        n = vec_mul(n, -1.0f);
    }
    float3 g = vec_load(r, bsdfwide_geometric);
    if (vec_dot(n, axis) * side < 0.66f || num_abs(vec_dot(g, axis)) < 0.66f) {
        return false;
    }
    if (vec_dot(n, g) < 0.0f) {
        g = vec_mul(g, -1.0f);
    }
    uint m = r[bsdfwide_look];
    if (((look_word(w, m, material_subsurfaceMask) != 0u) || (look_word(w, m, material_roughnessMap) != 0u)) && real_of(r[bsdfwide_tissue]) < 0.5f) {
        return false;
    }
    if ((look_word(w, m, material_metallicMap) != 0u) || (look_word(w, m, material_metallicRoughnessMap) != 0u)) {
        float metal_ = real_of(r[bsdfwide_metal]);
        if (metal_ >= 1.0f || metalDraw < metal_) {
            return false;
        }
    }
    vec_store(k, to, vec_add(start, vec_mul(d, h.t)));
    vec_store(k, to + 3u, traceskin_normalOf(w, r));
    vec_store(k, to + 6u, g);
    return true;
}

static float3 traceskin_fade(float3 d, float x) {
    return float3(num_exp(0.0f - x / (3.0f * d.x)), num_exp(0.0f - x / (3.0f * d.y)), num_exp(0.0f - x / (3.0f * d.z)));
}

template <typename S_, typename W_, typename R_, typename K_>
static float3 traceskin_emerge(S_ s, W_ w, uint object, float time, float width, float a, ulong salt, R_ r, K_ k) {
    if (real_of(s[bsdfwide_metal]) >= 1.0f || traceskin_chance(salt, 1u) >= real_of(s[bsdfwide_tissue])) {
        return traceskin_each(1.0f);
    }
    uint m = s[bsdfwide_look];
    float pf = bsdfwide_fuzzChance(s);
    float sum = real_of(s[bsdfwide_glossPick]) + real_of(s[bsdfwide_coatPick]);
    float spec = 0.0f;
    float3 f = vec_load(s, bsdfwide_f0);
    if (pf > 0.0f) {
        spec = num_clamp(sum + pf, 0.25f, 0.9f);
    } else if (num_max(f.x, num_max(f.y, f.z)) > 0.0f || real_of(s[bsdfwide_glossPick]) > 0.0f || real_of(s[bsdfwide_coat]) > 0.0f) {
        spec = num_clamp(sum, 0.25f, 0.6f);
    }
    if (traceskin_chance(salt, 2u) < spec) {
        traceskin_glossOnly(s);
        return traceskin_each(1.0f / spec);
    }
    float3 base = vec_load(s, bsdfwide_base);
    float3 d = traceskin_reach(w, m, base);
    k[tracesurface_pixel] = word_of(width);
    k[tracesurface_mapPixel] = word_of(width);
    float3 p = vec_load(s, bsdfwide_point);
    float3 axis = vec_load(s, bsdfwide_geometric);
    float cover = real_of(s[bsdfwide_fuzz]) * real_of(s[bsdfwide_fuzzTerms + 2u]);
    if (look_word(w, m, material_subsurfaceWalk) != 0u) {
        if (!traceskin_walk(w, object, base, p, axis, d, real_of(look_word(w, m, material_subsurfaceAnisotropy)), time, num_hash2(salt, word_of(a)), r, k)) {
            return traceskin_each(0.0f);
        }
        float3 gain = vec_load(k, traceskin_found);
        vec_store(s, bsdfwide_kd, traceskin_each(real_of(s[bsdfwide_ao]) * (1.0f - real_of(s[bsdfwide_metal]))));
        s[bsdfwide_matte] = 0u;
        if (real_of(s[bsdfwide_fuzz]) > 0.0f) {
            gain = vec_mul(gain, 1.0f - cover);
            s[bsdfwide_fuzz] = 0u;
            s[bsdfwide_fuzzPick] = 0u;
        }
        traceskin_arrive(s, k, traceskin_place, true);
        return vec_mul(gain, 1.0f / (1.0f - spec));
    }
    float big = 3.0f * num_max(d.x, num_max(d.y, d.z));
    float tail = (1.0f - a) * (1.0f + 0.82f * a);
    float far = 0.0f - big * num_log(tail);
    float slope = big * (0.18f + 1.64f * a) / tail;
    vec_store(k, traceskin_place, p);
    vec_store(k, traceskin_place + 3u, vec_load(s, bsdfwide_level));
    if (look_word(w, m, material_normalMap) != 0u) {
        vec_store(k, traceskin_place + 3u, vec_load(s, bsdfwide_frame + 6u));
    }
    vec_store(k, traceskin_place + 6u, axis);
    bsdf_Pair ring = bsdf_disk(traceskin_chance(salt, 3u), 1.0f);
    float high = 0.44f * far;
    float dist = far;
    float scale = 1.0f;
    float3 x = tracesurface_across(axis);
    float3 y = vec_cross(axis, x);
    float3 start = vec_add(p, vec_add(vec_mul(axis, high), vec_add(vec_mul(x, ring.a * far), vec_mul(y, ring.b * far))));
    float step = vec_length(vec_sub(traceskin_off(w, p, axis), p));
    if (high > step && traceskin_receiver(w, object, start, axis, 2.0f * high, time, 1.0f, traceskin_chance(salt, 5u), r, k, traceskin_place)) {
        dist = num_max(far, vec_length(vec_sub(vec_load(k, traceskin_place), p)));
        scale = far / (dist * num_abs(vec_dot(axis, vec_load(k, traceskin_place + 6u))));
    }
    float3 e = traceskin_fade(d, dist);
    float q = 0.25f * scale * slope;
    float3 gain = float3((e.x + e.x * e.x * e.x) / d.x * q, (e.y + e.y * e.y * e.y) / d.y * q, (e.z + e.z * e.z * e.z) / d.z * q);
    uint at = traceskin_place;
    float thin = real_of(s[bsdfwide_tissue + 1u]);
    if (thin > 0.15f) {
        float3 g = vec_load(k, traceskin_place + 6u);
        float3 inside = traceskin_off(w, vec_load(k, traceskin_place), vec_mul(g, -1.0f));
        if (traceskin_receiver(w, object, inside, g, 12.0f * num_max(real_of(look_word(w, m, material_subsurface)), num_max(d.x, num_max(d.y, d.z))), time, -1.0f, traceskin_chance(salt, 6u), r, k, traceskin_other)) {
            float3 share = vec_mul(traceskin_fade(d, vec_length(vec_sub(vec_load(k, traceskin_place), vec_load(k, traceskin_other)))), 0.5f * thin);
            float odds = num_max(share.x, num_max(share.y, share.z));
            if (traceskin_chance(salt, 4u) < odds) {
                gain = vec_scale(gain, vec_mul(share, 1.0f / odds));
                at = traceskin_other;
            } else {
                gain = vec_scale(gain, vec_mul(vec_sub(traceskin_each(1.0f), share), 1.0f / (1.0f - odds)));
            }
        }
    }
    if (real_of(s[bsdfwide_fuzz]) > 0.0f) {
        gain = vec_mul(gain, 1.0f - cover);
        s[bsdfwide_fuzz] = 0u;
        s[bsdfwide_fuzzPick] = 0u;
    }
    traceskin_arrive(s, k, at, true);
    return vec_mul(gain, 1.0f / (1.0f - spec));
}

template <typename P_>
static float traceprobe_real(P_ p, uint at) {
    return real_of(p[at]);
}

template <typename O_>
static float3 traceprobe_cellsOf(O_ o, float3 p, float3 n) {
    return vec_add(vec_mul(vec_sub(p, vec_load(o, traceplan_probeAt)), 1.0f / real_of(plan_word(o, traceplan_probeStep))), vec_mul(n, 0.16f));
}

static float traceprobe_beyond(float x, uint n) {
    return x - num_clamp(x, 0.0f, float(n) - 1.0f);
}

template <typename O_, typename T_>
static float traceprobe_weight(O_ o, T_ t, float3 p, float3 n) {
    if (t[light_tableProbes] == 0u) {
        return 0.0f;
    }
    float3 c = traceprobe_cellsOf(o, p, n);
    float3 a = float3(traceprobe_beyond(c.x, plan_word(o, traceplan_probeCells)), traceprobe_beyond(c.y, o[traceplan_probeCells + 1u]), traceprobe_beyond(c.z, o[traceplan_probeCells + 2u]));
    float x = num_clamp01(vec_length(a) - 0.5f);
    return 1.0f - x * x * (3.0f - 2.0f * x);
}

static float3 traceprobe_gray(float x) {
    return float3(x, x, x);
}

template <typename S_>
static float3 traceprobe_albedo(S_ s) {
    float3 c = vec_scale(vec_load(s, bsdfwide_kd), vec_load(s, bsdfwide_under));
    float k = real_of(s[bsdfwide_coat]);
    if (k > 0.0f) {
        c = vec_scale(c, vec_mix(traceprobe_gray(1.0f), vec_scale(vec_load(s, bsdfwide_path), bsdfwide_coatPath(vec_load(s, bsdfwide_coatTint), real_of(s[bsdfwide_coatIor]), 2.0f / 3.0f)), k));
    }
    k = real_of(s[bsdfwide_fuzz]);
    if (k > 0.0f) {
        k = k * real_of(s[bsdfwide_fuzzTerms + 2u]);
        c = vec_add(vec_mul(c, 1.0f - k), vec_mul(vec_load(s, bsdfwide_fuzzTint), k));
    }
    return c;
}

static float traceprobe_axis(float3 v, uint i) {
    if (i == 0u) {
        return v.x;
    }
    if (i == 1u) {
        return v.y;
    }
    return v.z;
}

static uint traceprobe_sideOf(float3 v, uint i) {
    if (traceprobe_axis(v, i) < 0.0f) {
        return i * 2u + 1u;
    }
    return i * 2u;
}

template <typename G_, typename O_>
far_call static float3 traceprobe_around(G_ g, uint base, O_ o, float3 p, float3 n) {
    float3 c = traceprobe_cellsOf(o, p, n);
    float step = real_of(plan_word(o, traceplan_probeStep));
    uint wide = plan_word(o, traceplan_probeCells);
    uint high = o[traceplan_probeCells + 1u];
    float x = num_clamp(c.x, 0.0f, float(wide) - 1.0001f);
    float y = num_clamp(c.y, 0.0f, float(high) - 1.0001f);
    float z = num_clamp(c.z, 0.0f, float(o[traceplan_probeCells + 2u]) - 1.0001f);
    float fx = num_floor(x);
    float fy = num_floor(y);
    float fz = num_floor(z);
    float3 sum = traceprobe_gray(0.0f);
    float total = 0.0f;
    for (uint k = 0u; k < 8u; k++) {
        float ix = float(k & 1u);
        float iy = float((k >> 1u) & 1u);
        float iz = float(k >> 2u);
        float w = num_mix(1.0f - x + fx, x - fx, ix) * num_mix(1.0f - y + fy, y - fy, iy) * num_mix(1.0f - z + fz, z - fz, iz);
        uint at = base + (uint(fx + ix) + wide * (uint(fy + iy) + high * uint(fz + iz))) * traceprobe_probeSize;
        float3 delta = vec_mul(vec_sub(c, float3(fx + ix, fy + iy, fz + iz)), step);
        float far = num_max(1e-05f, vec_length(delta));
        float3 d = vec_mul(delta, 1.0f / far);
        float3 glow = traceprobe_gray(0.0f);
        float mean = 0.0f;
        float second = 0.0f;
        for (uint j = 0u; j < 3u; j++) {
            float q = traceprobe_axis(n, j);
            glow = vec_add(glow, vec_mul(vec_load(g, at + traceprobe_sideOf(n, j) * traceprobe_face), q * q));
            q = traceprobe_axis(d, j);
            mean = mean + q * q * real_of(g[at + traceprobe_sideOf(d, j) * traceprobe_face + 3u]);
            second = second + q * q * real_of(g[at + traceprobe_squares + traceprobe_sideOf(d, j)]);
        }
        float q = 0.035f * step;
        float spread = num_max(q * q, second - mean * mean);
        q = num_max(0.0f, far - mean);
        float tail = spread / (spread + q * q);
        q = num_clamp01(0.5f - 0.5f * vec_dot(n, d));
        w = w * (0.016f + q * q) * tail * tail * tail;
        sum = vec_add(sum, vec_mul(glow, w));
        total = total + w;
    }
    return vec_mul(sum, 1.0f / num_max(0.001f, total));
}

template <typename G_, typename O_>
static float3 traceprobe_indirect(G_ g, uint base, O_ o, float3 p, float3 n, float through) {
    float3 a = vec_mul(traceprobe_around(g, base, o, p, n), 1.0f - through);
    if (through > 0.0f) {
        a = vec_add(a, vec_mul(traceprobe_around(g, base, o, p, vec_mul(n, -1.0f)), through));
    }
    return a;
}

template <typename P_>
static float tracelamp_real(P_ p, uint at) {
    return real_of(p[at]);
}

static float3 tracelamp_gray(float x) {
    return float3(x, x, x);
}

template <typename S_, typename T_>
static float3 tracelamp_steer(S_ s, T_ t) {
    if (((t[light_tableTree] == 0u) && (t[light_tableLocal] == 0u)) || (s[bsdfwide_hair] != 0u) || real_of(s[bsdfwide_through]) > 0.0f) {
        return tracelamp_gray(0.0f);
    }
    float3 n = vec_load(s, bsdfwide_frame + 6u);
    if (real_of(s[bsdfwide_coat]) > 0.0f && vec_dot(vec_load(s, bsdfwide_coatFrame + 6u), n) < 0.9999f) {
        return tracelamp_gray(0.0f);
    }
    return n;
}

static float tracelamp_peak(float3 v) {
    return num_max(v.x, num_max(v.y, v.z));
}

template <typename F_>
static float bsdffiber_varianceOf(F_ f, uint at, uint order) {
    float v = real_of(f[at + bsdffiber_varianceAt]);
    if (order == 0u) {
        return v;
    }
    if (order == 1u) {
        return v * 0.25f;
    }
    return v * 4.0f;
}

static float bsdffiber_bessel(float x) {
    if (x < 8.0f) {
        float sum = 1.0f;
        float term = 1.0f;
        for (uint k = 1u; k < 15u; k++) {
            term = term * 0.25f * x * x / float(k * k);
            sum = sum + term;
        }
        return sum * num_exp(0.0f - x);
    }
    float y = 0.125f / x;
    return (1.0f + y * (1.0f + y * (4.5f + y * (37.5f + y * 459.375f)))) / sqrt(num_tau() * x);
}

template <typename F_>
static float bsdffiber_logistic(F_ f, uint at, float angle) {
    float scale = real_of(f[at + bsdffiber_scaleAt]);
    float x = angle - num_tau() * bsdffiber_nearestWhole(angle / num_tau());
    float e = num_exp(0.0f - num_abs(x) / scale);
    return e / (scale * (1.0f + e) * (1.0f + e) * (1.0f - 2.0f * real_of(f[at + bsdffiber_clipAt])));
}

template <typename F_>
static float bsdffiber_phase(F_ f, uint at, float3 d) {
    float mu = bsdffiber_sat(0.0f - vec_dot(vec_load(f, at + bsdffiber_radialAt), d) * real_of(f[at + bsdffiber_cosineAt]) - vec_dot(vec_load(f, at + bsdffiber_axisAt), d) * real_of(f[at + bsdffiber_sineAt]));
    return num_mix(2.0f * mu * mu * mu, 0.25f, real_of(f[at + bsdffiber_returnAt])) * 0.3183098861837907f;
}

template <typename F_>
static bsdf_Value bsdffiber_eval(F_ f, uint at, float3 d) {
    uint panels = f[at + bsdffiber_panelsAt];
    float nl = vec_dot(vec_load(f, at + bsdffiber_normalAt), d);
    if (panels > 0u && nl <= 0.0f) {
        return bsdf_Value{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }
    float3 axis = vec_load(f, at + bsdffiber_axisAt);
    float3 r = vec_load(f, at + bsdffiber_radialAt);
    float si = num_clamp(vec_dot(axis, d), -1.0f, 1.0f);
    float ci = sqrt(bsdffiber_sat(1.0f - si * si));
    float phi = 0.0f;
    if (ci > 0.0f) {
        phi = num_atan2(vec_dot(vec_cross(axis, r), d), vec_dot(r, d));
    }
    uint m = at + bsdffiber_size;
    for (uint i = 0u; i < 4u; i++) {
        float v = bsdffiber_varianceOf(f, at, i);
        float mx = real_of(f[at + bsdffiber_sinesAt + i * 2u]);
        float my = real_of(f[at + bsdffiber_sinesAt + i * 2u + 1u]);
        float far = (si - mx) * (si - mx) + (ci - my) * (ci - my);
        f[m + i] = word_of(bsdffiber_bessel(ci * my / v) * num_exp(-0.5f * far / v) / (v * (1.0f - num_exp(-2.0f / v))));
    }
    if (panels == 0u) {
        float pdf = 0.0f;
        float sr = 0.0f;
        float sg = 0.0f;
        float sb = 0.0f;
        uint c = at + bsdffiber_chordAt;
        for (uint i = 0u; i < 4u; i++) {
            float n = 0.15915494309189535f;
            if (i < 3u) {
                n = bsdffiber_logistic(f, at, phi - real_of(f[c + bsdffiber_offset]) - real_of(f[c + bsdffiber_step]) * float(i));
            }
            float k = real_of(f[m + i]) * n;
            pdf = pdf + real_of(f[at + bsdffiber_weightsAt + i]) * k;
            if (i == 0u) {
                float e = real_of(f[c + bsdffiber_first]) * k;
                sr = e;
                sg = e;
                sb = e;
            } else {
                uint from = c + (i - 1u) * 3u;
                sr = sr + real_of(f[from]) * k;
                sg = sg + real_of(f[from + 1u]) * k;
                sb = sb + real_of(f[from + 2u]) * k;
            }
        }
        if (real_of(f[at + bsdffiber_diffuseAt]) > 0.0f) {
            float k = bsdffiber_phase(f, at, d);
            pdf = pdf + real_of(f[at + bsdffiber_diffuseAt]) * k;
            sr = sr + real_of(f[at + bsdffiber_bulkAt]) * k;
            sg = sg + real_of(f[at + bsdffiber_bulkAt + 1u]) * k;
            sb = sb + real_of(f[at + bsdffiber_bulkAt + 2u]) * k;
        }
        return bsdf_Value{0.0f, 0.0f, 0.0f, sr, sg, sb, pdf};
    }
    float sr = 0.0f;
    float sg = 0.0f;
    float sb = 0.0f;
    float wide = 0.5f * num_pi() / float(panels);
    uint c = m + 4u;
    for (uint j = 0u, j_end = panels * 2u; j < j_end; j++) {
        bsdffiber_Panel q = bsdffiber_panel(float(j / 2u) * wide, wide);
        float h = q.x;
        float k = q.wx;
        if ((j & 1u) == 1u) {
            h = q.y;
            k = q.wy;
        }
        bsdffiber_chord(f, at, h, c);
        for (uint i = 0u; i < 4u; i++) {
            float n = 0.15915494309189535f;
            if (i < 3u) {
                float center = real_of(f[c + bsdffiber_offset]) + real_of(f[c + bsdffiber_step]) * float(i);
                n = 0.5f * (bsdffiber_logistic(f, at, phi - center) + bsdffiber_logistic(f, at, 0.0f - phi - center));
            }
            float e = k * n * real_of(f[m + i]);
            if (i == 0u) {
                e = e * real_of(f[c + bsdffiber_first]);
                sr = sr + e;
                sg = sg + e;
                sb = sb + e;
            } else {
                uint from = c + (i - 1u) * 3u;
                sr = sr + real_of(f[from]) * e;
                sg = sg + real_of(f[from + 1u]) * e;
                sb = sb + real_of(f[from + 2u]) * e;
            }
        }
    }
    float share = nl / (nl + ci * real_of(f[at + bsdffiber_transverseAt]));
    float flat = nl * 0.3183098861837907f;
    float pdf = nl * real_of(f[at + bsdffiber_diffuseAt]);
    for (uint i = 0u; i < 4u; i++) {
        pdf = pdf + real_of(f[at + bsdffiber_weightsAt + i]) * real_of(f[m + i]);
    }
    return bsdf_Value{0.0f, 0.0f, 0.0f, sr * share + real_of(f[at + bsdffiber_bulkAt]) * flat, sg * share + real_of(f[at + bsdffiber_bulkAt + 1u]) * flat, sb * share + real_of(f[at + bsdffiber_bulkAt + 2u]) * flat, pdf * 0.3183098861837907f};
}

static bsdf_Value bsdfwide_nothing() {
    return bsdf_Value{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
}

static float bsdfcloth_phase(float mu, float g) {
    float d = num_max(1e-06f, 1.0f + g * g - 2.0f * g * num_clamp(mu, -1.0f, 1.0f));
    return (1.0f - g * g) * 0.07957747154594767f / (d * sqrt(d));
}

static float bsdfcloth_forward(float3 v, float3 l, float g) {
    float3 f = vec_mul(vec_unit(v), -1.0f);
    return bsdfcloth_phase(vec_dot(l, f), g) + bsdfcloth_phase(vec_dot(float3(l.x, l.y, 0.0f - l.z), f), g);
}

static float bsdfcloth_logistic(float x, float s) {
    float e = num_exp(0.0f - num_abs(x) / s);
    return e / (s * (1.0f + e) * (1.0f + e));
}

static float bsdfcloth_below(float x, float s) {
    if (x >= 0.0f) {
        return 1.0f / (1.0f + num_exp(0.0f - x / s));
    }
    float e = num_exp(x / s);
    return e / (1.0f + e);
}

static float bsdfcloth_trimmed(float x, float mu, float s) {
    return bsdfcloth_logistic(x - mu, s) / num_max(bsdfcloth_below(1.0f - mu, s) - bsdfcloth_below(-1.0f - mu, s), 1e-06f);
}

far_call static bsdfcloth_Pair bsdfcloth_density(float3 v, float3 l, bool weft, bsdfcloth_Widths w, float share) {
    float sv = v.y;
    float wv = v.x;
    float sl = l.y;
    float wl = l.x;
    if (weft) {
        sv = v.x;
        wv = v.y;
        sl = l.x;
        wl = l.y;
    }
    sv = num_clamp(sv, -0.999999f, 0.999999f);
    sl = num_clamp(sl, -0.999999f, 0.999999f);
    float tv = num_clamp(wv / sqrt(num_max(1e-12f, 1.0f - sv * sv)), -1.0f, 1.0f);
    float c = sqrt(num_max(1e-12f, 1.0f - sl * sl));
    float tl = num_clamp(wl / c, -1.0f, 1.0f);
    float k = num_clamp01(l.z / c);
    float a = 0.0f;
    float b = 0.0f;
    if (share > 0.0f) {
        a = bsdfcloth_trimmed(sl, 0.0f - sv, w.along) * bsdfcloth_trimmed(tl, 0.0f - tv, w.across) * k;
    }
    if (share < 1.0f) {
        b = bsdfcloth_trimmed(sl, 0.0f - sv, w.throughAlong) * bsdfcloth_trimmed(tl, 0.0f - tv, w.throughAcross) * k;
    }
    return bsdfcloth_Pair{a, b};
}

template <typename S_>
static bsdfcloth_Widths bsdfwide_widthsAt(S_ s, uint at) {
    return bsdfcloth_Widths{real_of(s[at]), real_of(s[at + 1u]), real_of(s[at + 2u]), real_of(s[at + 3u])};
}

static float bsdfwide_density(float3 v, float3 h, float ax, float ay) {
    float x = h.x / ax;
    float y = h.y / ay;
    float k = x * x + y * y + h.z * h.z;
    return bsdfwide_smith(v, ax, ay) / (12.566370614359172f * ax * ay * k * k * num_max(1e-06f, v.z));
}

static float bsdfwide_slopeLoss(float mu) {
    float m = num_clamp01(mu);
    float q = sqrt(num_max(0.0f, 1.0f - m * m));
    float a = q * (num_acos(m) - m * q);
    float b = 0.6666666666666666f * q * (m * (1.0f + q + q * q) / (1.0f + q) - 1.0f);
    return (a + b) * 0.3183098861837907f;
}

static float3 bsdfwide_roughDiffuse(float sigma, float3 l, float3 v) {
    float r = num_clamp01(sigma);
    float c1 = 0.2877934092080613f;
    float c2 = 0.07251411073942952f;
    float af = 1.0f / (1.0f + c1 * r);
    float k = l.x * v.x + l.y * v.y;
    float t = 1.0f;
    if (k > 0.0f) {
        t = num_max(1e-06f, num_max(l.z, v.z));
    }
    float mean = af * (1.0f + c2 * r);
    float dv = num_max(0.0f, c1 - bsdfwide_slopeLoss(v.z));
    float dl = num_max(0.0f, c1 - bsdfwide_slopeLoss(l.z));
    float n = l.z * 0.3183098861837907f;
    return float3(af * num_max(0.0f, 1.0f + r * k / t) * n, mean * af * r * dv * dl / (c1 - c2) * n, 1.0f - mean);
}

static float bsdfwide_roughChannel(float3 q, float rho) {
    return q.x * rho + q.y * rho * rho / num_max(1e-07f, 1.0f - rho * q.z);
}

static float bsdfwide_rockPhase(float mu, float g) {
    float d = 1.0f + g * g - 2.0f * g * mu;
    return (1.0f - g * g) / (d * sqrt(d));
}

static float bsdfwide_many(float albedo, float nl, float nv) {
    float g = sqrt(1.0f - num_min(albedo, 0.76f));
    return (1.0f + 2.0f * nl) * (1.0f + 2.0f * nv) / ((1.0f + 2.0f * nl * g) * (1.0f + 2.0f * nv * g)) - 1.0f;
}

template <typename S_>
static float3 bsdfwide_rockColor(S_ s, float3 d) {
    float3 v = vec_load(s, bsdfwide_view);
    float c = num_clamp(vec_dot(d, v), -1.0f, 1.0f);
    float r2 = real_of(s[bsdfwide_alphaX]);
    float a = 1.0f - 0.5f * r2 / (r2 + 0.33f);
    float b = 0.45f * r2 / (r2 + 0.09f);
    float relief = a + b * num_max(0.0f, c - v.z * d.z) / num_max(d.z, v.z);
    float3 color = vec_load(s, bsdfwide_kd);
    if (s[bsdfwide_rock] != 2u) {
        return vec_mul(color, d.z * 0.3183098861837907f * relief);
    }
    float glow = 1.32f / (1.0f + sqrt((1.0f - c) / num_max(1e-06f, 1.0f + c)) / 0.066f);
    float p = (0.79f * bsdfwide_rockPhase(c, 0.355f) + 0.21f * bsdfwide_rockPhase(c, -0.32f)) * (1.0f + glow);
    float k = 1.0f - v.z;
    float dust = (1.0f + 0.44f * k * k * k * k * k * num_clamp01(0.0f - c)) * d.z / (12.566370614359172f * (d.z + v.z));
    return float3(color.x * dust * (p + bsdfwide_many(color.x, d.z, v.z) * relief), color.y * dust * (p + bsdfwide_many(color.y, d.z, v.z) * relief), color.z * dust * (p + bsdfwide_many(color.z, d.z, v.z) * relief));
}

static float bsdffuzz_density(float3 v, float3 l, float a, float b) {
    if (l.z <= 0.0f || a < 1e-05f) {
        return 0.0f;
    }
    float x = l.x;
    float y = l.y;
    float k = v.x * v.x + v.y * v.y;
    if (k > 1e-10f) {
        k = 1.0f / sqrt(k);
        x = (v.x * l.x + v.y * l.y) * k;
        y = (v.x * l.y - v.y * l.x) * k;
    }
    x = a * x + b * l.z;
    y = a * y;
    float size = x * x + y * y + l.z * l.z;
    if (!(size > 1e-20f)) {
        return 0.0f;
    }
    float q = a / size;
    return l.z * 0.3183098861837907f * q * q;
}

template <typename S_, typename W_>
far_call static bsdf_Value bsdfwide_eval(S_ s, W_ w, float3 dir) {
    if (s[bsdfwide_hair] != 0u) {
        return bsdffiber_eval(s, bsdfwide_fiberAt, dir);
    }
    float3 d = bsdfwide_into(s, bsdfwide_frame, dir);
    float3 v = vec_load(s, bsdfwide_view);
    float coated = real_of(s[bsdfwide_coat]);
    float3 dc = d;
    if (coated > 0.0f) {
        dc = bsdfwide_into(s, bsdfwide_coatFrame, dir);
    }
    float nl = d.z;
    float leaving = real_of(s[bsdfwide_through]);
    if ((nl <= 0.0f && (leaving == 0.0f)) && !(coated > 0.0f && dc.z > 0.0f)) {
        return bsdfwide_nothing();
    }
    float3 passes = bsdfwide_gray(1.0f);
    if (coated > 0.0f) {
        passes = vec_mix(passes, vec_scale(vec_load(s, bsdfwide_path), bsdfwide_coatPath(vec_load(s, bsdfwide_coatTint), real_of(s[bsdfwide_coatIor]), num_max(1e-05f, num_abs(dc.z)))), coated);
    }
    float ps = real_of(s[bsdfwide_glossPick]);
    float pc = real_of(s[bsdfwide_coatPick]);
    float pf = bsdfwide_fuzzChance(s);
    float3 diffuse = bsdfwide_gray(0.0f);
    float3 glossy = bsdfwide_gray(0.0f);
    float pdf = 0.0f;
    if (nl > 0.0f || leaving > 0.0f) {
        float flat = (1.0f - leaving) * nl * 0.3183098861837907f;
        if (nl <= 0.0f) {
            flat = 0.0f - leaving * nl * 0.3183098861837907f;
            float k = real_of(s[bsdfwide_forwardShare]);
            if (k > 0.0f) {
                flat = leaving * num_mix(0.0f - nl * 0.3183098861837907f, bsdfcloth_forward(v, d, real_of(s[bsdfwide_forwardG])), k);
            }
        }
        pdf = flat * num_max(0.0f, 1.0f - ps - pc - pf);
        float3 color = vec_load(s, bsdfwide_kd);
        float3 left = vec_load(s, bsdfwide_under);
        if (nl > 0.0f && ps > 0.0f) {
            float3 h = vec_unit(vec_add(v, d));
            float q = 0.0f;
            if (s[bsdfwide_cloth] != 0u) {
                bsdfcloth_Pair p = bsdfcloth_density(v, d, s[bsdfwide_cloth] == 2u, bsdfwide_widthsAt(s, bsdfwide_clothWidths), real_of(s[bsdfwide_clothPick]));
                float k = real_of(s[bsdfwide_clothPick]);
                q = k * p.surface + (1.0f - k) * p.through;
                glossy = vec_add(vec_mul(vec_load(s, bsdfwide_f0d), p.surface), vec_mul(vec_load(s, bsdfwide_boost), p.through));
                float mix = real_of(s[bsdfwide_weftMix]);
                if (mix > 0.0f) {
                    k = real_of(s[bsdfwide_clothPick + 1u]);
                    p = bsdfcloth_density(v, d, true, bsdfwide_widthsAt(s, bsdfwide_clothWidths + 4u), k);
                    q = num_mix(q, k * p.surface + (1.0f - k) * p.through, mix);
                    glossy = vec_mix(glossy, vec_add(vec_mul(vec_load(s, bsdfwide_f0d), p.surface), vec_mul(vec_load(s, bsdfwide_weftBoost), p.through)), mix);
                }
            } else {
                float k = 1.0f - num_clamp01(vec_dot(v, h));
                k = k * k * k * k * k;
                float3 t = vec_mul(vec_load(s, bsdfwide_tail), k);
                float3 f = bsdfwide_over(vec_load(s, bsdfwide_f0), t);
                float3 g = bsdfwide_over(vec_load(s, bsdfwide_f0d), vec_mul(vec_load(s, bsdfwide_tailD), k));
                left = float3(num_min(1.0f - g.x, left.x), num_min(1.0f - g.y, left.y), num_min(1.0f - g.z, left.z));
                float ax = real_of(s[bsdfwide_alphaX]);
                float ay = real_of(s[bsdfwide_alphaY]);
                q = bsdfwide_density(v, h, ax, ay);
                glossy = vec_mul(vec_scale(f, vec_load(s, bsdfwide_boost)), q * bsdfwide_smith(d, ax, ay));
                float mix = real_of(s[bsdfwide_weftMix]);
                if (mix > 0.0f) {
                    ax = real_of(s[bsdfwide_weftX]);
                    ay = real_of(s[bsdfwide_weftY]);
                    k = bsdfwide_density(v, h, ax, ay);
                    glossy = vec_mix(glossy, vec_mul(vec_scale(bsdfwide_over(vec_load(s, bsdfwide_weftF0), t), vec_load(s, bsdfwide_weftBoost)), k * bsdfwide_smith(d, ax, ay)), mix);
                    q = num_mix(q, k, mix);
                }
            }
            pdf = pdf + ps * q;
            glossy = vec_scale(glossy, passes);
            if (real_of(s[bsdfwide_matte]) > 0.0f) {
                float3 r = bsdfwide_roughDiffuse(real_of(s[bsdfwide_matte]), d, v);
                diffuse = vec_mul(vec_scale(float3(bsdfwide_roughChannel(r, color.x) * left.x, bsdfwide_roughChannel(r, color.y) * left.y, bsdfwide_roughChannel(r, color.z) * left.z), passes), 1.0f - leaving);
            } else {
                diffuse = vec_mul(vec_scale(vec_scale(color, left), passes), flat);
            }
            float mix = real_of(s[bsdfwide_pile]);
            if (mix > 0.0f) {
                float k = 2.0f / (1.0f + sqrt(real_of(s[bsdfwide_alphaX]) * real_of(s[bsdfwide_alphaY])));
                q = (2.0f + k) * num_pow(num_clamp01(1.0f - h.z * h.z), 0.5f * k) * 0.15915494309189535f * nl / (4.0f * (nl + v.z - nl * v.z));
                diffuse = vec_mul(diffuse, 1.0f - mix);
                glossy = vec_mix(glossy, vec_mul(passes, q), mix);
            }
        } else if (s[bsdfwide_rock] != 0u) {
            if (nl > 0.0f) {
                diffuse = bsdfwide_rockColor(s, d);
            }
        } else if (nl > 0.0f && real_of(s[bsdfwide_matte]) > 0.0f) {
            float3 r = bsdfwide_roughDiffuse(real_of(s[bsdfwide_matte]), d, v);
            diffuse = vec_mul(vec_scale(float3(bsdfwide_roughChannel(r, color.x) * left.x, bsdfwide_roughChannel(r, color.y) * left.y, bsdfwide_roughChannel(r, color.z) * left.z), passes), 1.0f - leaving);
        } else {
            float3 c = vec_scale(color, left);
            if (nl < 0.0f && leaving > 0.0f) {
                float k = 1.0f / num_max(bsdfwide_largest(color), 0.0001f);
                c = vec_scale(c, bsdfwide_power(bsdfwide_clip(vec_mul(color, k)), 0.42f));
            }
            diffuse = vec_mul(vec_scale(c, passes), flat);
        }
    }
    if ((coated > 0.0f && ps + pc > 0.0f) && dc.z > 0.0f) {
        float3 vc = vec_load(s, bsdfwide_coatView);
        float3 h = vec_unit(vec_add(vc, dc));
        float k = real_of(s[bsdfwide_gloss]);
        float q = bsdfwide_density(vc, h, k, k);
        float3 f = bsdfwide_filmed(w, s[bsdfwide_look], num_clamp01(vec_dot(vc, h)), real_of(s[bsdfwide_coatIor]), real_of(s[bsdfwide_film]));
        glossy = vec_add(glossy, vec_mul(vec_scale(f, vec_load(s, bsdfwide_coatBoost)), q * coated * bsdfwide_smith(dc, k, k)));
        pdf = pdf + pc * q;
    }
    float k = real_of(s[bsdfwide_fuzz]);
    if (k > 0.0f) {
        float keep = 1.0f - k * real_of(s[bsdfwide_fuzzTerms + 2u]);
        diffuse = vec_mul(diffuse, keep);
        glossy = vec_mul(glossy, keep);
        if (nl > 0.0f) {
            float q = bsdffuzz_density(v, d, real_of(s[bsdfwide_fuzzTerms]), real_of(s[bsdfwide_fuzzTerms + 1u]));
            diffuse = vec_add(diffuse, vec_mul(vec_load(s, bsdfwide_fuzzTint), (1.0f - keep) * q));
            pdf = pdf + pf * q;
        }
    }
    return bsdf_Value{diffuse.x, diffuse.y, diffuse.z, glossy.x, glossy.y, glossy.z, pdf};
}

template <typename W_, typename T_, typename S_, typename L_>
far_call static float tracelamp_offer(W_ w, T_ t, S_ s, L_ l, uint at, float a, float b, float select, bool last) {
    float3 x = vec_load(s, bsdfwide_point);
    float3 g = vec_load(s, bsdfwide_geometric);
    float3 base = x;
    if (s[bsdfwide_hair] == 0u) {
        base = traceskin_off(w, x, g);
    }
    float3 n = tracelamp_steer(s, t);
    float3 start = base;
    l[light_lastAt] = 0u;
    if (last) {
        l[light_lastAt] = 1u;
    }
    tracelamp_propose(w, t, base, base, n, a, b, select, l);
    if ((real_of(s[bsdfwide_through]) > 0.0f && real_of(l[light_densityAt]) > 0.0f) && vec_dot(vec_load(s, bsdfwide_frame + 6u), vec_load(l, light_wayAt)) < 0.0f) {
        start = traceskin_off(w, x, vec_mul(g, -1.0f));
        tracelamp_propose(w, t, start, base, n, a, b, select, l);
    }
    for (uint i = 0u; i < light_sampleSize; i++) {
        l[at + i] = l[i];
    }
    vec_store(l, at + tracelamp_diffuseAt, tracelamp_gray(0.0f));
    vec_store(l, at + tracelamp_glossyAt, tracelamp_gray(0.0f));
    l[at + tracelamp_meanAt] = 0u;
    float dense = real_of(l[light_densityAt]);
    float3 c = vec_load(l, light_lightAt);
    if (!(dense > 0.0f) || !(tracelamp_peak(c) > 0.0f)) {
        return 0.0f;
    }
    bsdf_Value f = bsdfwide_eval(s, w, vec_load(l, light_wayAt));
    float gloss = 1.0f;
    bool found = true;
    l[at + tracelamp_groupAt] = 0u;
    l[at + tracelamp_ignoreAt] = 0u;
    if (l[light_numberAt] != light_domeLight) {
        uint lamp = light_recordOf(w, l[light_numberAt]);
        gloss = real_of(lamp_word(w, lamp, light_glossAt));
        l[at + tracelamp_groupAt] = lamp_word(w, lamp, light_groupAt);
        l[at + tracelamp_ignoreAt] = lamp_word(w, lamp, light_ignoreAt);
        found = (lamp_word(w, lamp, light_maskAt) & worldwide_indirect) != 0u;
    }
    if (!(f.dr + f.dg + f.db + (f.sr + f.sg + f.sb) * gloss > 0.0f)) {
        return 0.0f;
    }
    float k = 1.0f;
    if ((!last && found) && (l[light_deltaAt] == 0u)) {
        k = trace_balance(dense, f.pdf);
    }
    float known = real_of(s[bsdfwide_cached]);
    float more = 1.0f;
    if (known > 0.0f) {
        if (l[light_numberAt] == light_domeLight) {
            f = bsdf_Value{f.dr * (1.0f - known), f.dg * (1.0f - known), f.db * (1.0f - known), f.sr, f.sg, f.sb, f.pdf};
        } else if (k > 0.0f && k < 1.0f) {
            more = num_mix(k, 1.0f, known) / k;
            f = bsdf_Value{f.dr * more, f.dg * more, f.db * more, f.sr, f.sg, f.sb, f.pdf};
        }
    }
    l[at + tracelamp_moreAt] = word_of(more);
    vec_store(l, at + tracelamp_startAt, start);
    l[at + tracelamp_shareAt] = word_of(k);
    vec_store(l, at + tracelamp_diffuseAt, float3(f.dr, f.dg, f.db));
    vec_store(l, at + tracelamp_glossyAt, float3(f.sr * gloss, f.sg * gloss, f.sb * gloss));
    float mean = (c.x * (f.dr + f.sr * gloss) + c.y * (f.dg + f.sg * gloss) + c.z * (f.db + f.sb * gloss)) * k / dense / 3.0f;
    l[at + tracelamp_meanAt] = word_of(mean);
    return mean;
}

template <typename P_>
static float tracereservoir_real(P_ p, uint at) {
    return real_of(p[at]);
}

template <typename S_>
static uint tracereservoir_support(S_ s) {
    float3 b = vec_load(s, bsdfwide_base);
    float k = real_of(s[bsdfwide_through]);
    float cut = 0.02f * num_max(b.x, num_max(b.y, b.z));
    uint n = 0u;
    if (b.x > cut) {
        n = n | 1u;
    }
    if (b.y > cut) {
        n = n | 2u;
    }
    if (b.z > cut) {
        n = n | 4u;
    }
    if (k > 0.01f) {
        n = n | 8u;
    }
    if (k > 0.99f) {
        n = n | 16u;
    }
    if (b.x > 0.0f) {
        n = n | 32u;
    }
    if (b.y > 0.0f) {
        n = n | 64u;
    }
    if (b.z > 0.0f) {
        n = n | 128u;
    }
    if (k > 0.0f) {
        n = n | 256u;
    }
    if (k == 1.0f) {
        n = n | 512u;
    }
    return n;
}

template <typename S_, typename L_>
static bool tracereservoir_faces(S_ s, float3 normal, L_ l, uint at) {
    if ((s[bsdfwide_hair] != 0u) || real_of(s[bsdfwide_through]) > 0.0f) {
        return true;
    }
    return vec_dot(normal, vec_load(l, at + light_wayAt)) > 0.0f;
}

template <typename W_, typename T_, typename O_, typename S_, typename L_>
static float tracereservoir_reuse(W_ w, T_ t, O_ o, S_ s, L_ l, float a, float b, float select, uint pixel, float distance, ulong key, uint sample, bool last) {
    uint base = t[light_tableSeeds];
    uint fields = t[base + tracereservoir_fieldsAt];
    uint span = tracereservoir_about + fields * tracereservoir_each;
    uint field = sample % fields;
    uint wide = plan_word(o, traceplan_width);
    uint high = plan_word(o, traceplan_height);
    ulong seed = num_hash(key + sample * 2039u + 0x3701f5cdu);
    uint fresh = tracelamp_room;
    uint pick = fresh;
    uint spare = fresh + tracelamp_slot;
    float kept = tracelamp_offer(w, t, s, l, fresh, a, b, select, last);
    float sum = kept;
    float count = 1.0f;
    float extra = 0.0f;
    float fade = 0.5f * num_max(0.0f, float(sample / fields) - 1.0f);
    float decay = 1.0f / (1.0f + fade * fade);
    float trust = decay * float(plan_word(o, traceplan_candidates));
    uint more = plan_word(o, traceplan_neighbours) + 1u;
    if (decay < 0.0001f) {
        more = 0u;
    }
    uint code = 0u;
    if (more > 0u) {
        code = tracereservoir_support(s);
    }
    float3 n = vec_load(s, bsdfwide_frame + 6u);
    for (uint j = 1u, j_end = more + 1u; j < j_end; j++) {
        uint at = pixel;
        bool inside = true;
        if (j > 1u) {
            ulong step2 = num_hash(seed + 17u * j);
            uint x = pixel % wide + uint(step2 % 13u);
            uint y = pixel / wide + uint((step2 >> 16u) % 13u);
            inside = ((x >= 6u && x - 6u < wide) && y >= 6u) && y - 6u < high;
            if (inside) {
                at = (y - 6u) * wide + x - 6u;
            }
        }
        if (inside) {
            uint to = base + tracereservoir_head + at * span;
            uint place = to + tracereservoir_about + field * tracereservoir_each;
            float3 normal = vec_load(t, to);
            float grade = real_of(t[place + 2u]);
            if (((grade > 0.0f && (t[to + 4u] == code)) && num_abs(real_of(t[to + 3u]) - distance) <= 0.075f * distance) && vec_dot(normal, n) >= 0.91f) {
                if (!tracereservoir_faces(s, normal, l, fresh)) {
                    extra = extra + trust;
                }
                float k = tracelamp_offer(w, t, s, l, spare, float(t[place]) * tracereservoir_step, float(t[place + 3u]) * tracereservoir_step, real_of(t[place + 1u]), last);
                float weight = grade * trust * k;
                if (!tracereservoir_faces(s, normal, l, spare)) {
                    weight = 0.0f;
                }
                sum = sum + weight;
                if (num_unit(num_hash(seed + 31u * j)) * sum < weight) {
                    uint old = pick;
                    pick = spare;
                    spare = old;
                    if (old == fresh) {
                        spare = fresh + 2u * tracelamp_slot;
                    }
                    kept = k;
                }
                count = count + trust;
            }
        }
    }
    if (extra > 0.0f) {
        float k = real_of(l[fresh + tracelamp_meanAt]);
        sum = sum + extra * k;
        if (num_unit(num_hash(seed + 2u)) * sum < extra * k) {
            pick = fresh;
            kept = k;
        }
    }
    l[tracereservoir_chosenAt] = pick;
    if (!(sum > 0.0f) || !(kept > 0.0f) || !(sum < 3e+38f)) {
        return 0.0f;
    }
    return sum / (count * kept);
}

template <typename W_>
static bool tracesurface_enters(W_ w, worldcast_Hit h, float3 d, float time) {
    bool sweeps = (tracesurface_bitsOf(w, h.triangle) & worldwide_hasSweep) != 0u;
    float3 a = tracesurface_corner(w, h, 0u, time, sweeps, false);
    float3 b = vec_sub(tracesurface_corner(w, h, 1u, time, sweeps, false), a);
    float3 c = vec_sub(tracesurface_corner(w, h, 2u, time, sweeps, false), a);
    if (w[scene_word(w, 14u) + h.object * worldwide_objectSize] == 1u) {
        b = tracesurface_turned(w, h.object, b, time);
        c = tracesurface_turned(w, h.object, c, time);
    }
    return vec_dot(vec_cross(b, c), d) < 0.0f;
}

template <typename W_, typename S_>
static float tracelamp_wall(W_ w, S_ s, float3 o, float3 d, float when, float end) {
    float r = real_of(s[bsdfwide_strand + 1u]);
    if (num_abs(r) <= 1e-20f || (s[bsdfwide_bed] != 0u) || vec_dot(d, vec_load(s, bsdfwide_geometric)) >= 0.0f) {
        return 0.0f;
    }
    float reach = 3.0f * num_abs(r) / num_max(0.01f, vec_length(vec_cross(d, vec_load(s, bsdfwide_frame + 3u))));
    worldcast_Hit h = worldcast_nearest(w, o, d, num_min(reach, end), worldwide_indirect, when);
    if (!h.found) {
        return 0.0f;
    }
    if (h.object != s[bsdfwide_object]) {
        return 0.0f;
    }
    if (tracesurface_enters(w, h, d, when) == (r > 0.0f)) {
        return 0.0f;
    }
    return num_min(end, h.t + num_max(1e-06f * reach, h.t * 1e-06f));
}

static float3 tracelamp_along(float3 o, float3 d, float t) {
    return float3(o.x + d.x * t, o.y + d.y * t, o.z + d.z * t);
}

template <typename W_, typename S_>
far_call static bsdf_Pair tracelamp_exit(W_ w, S_ s, float3 o, float3 d, float when, float end) {
    float start = tracelamp_wall(w, s, o, d, when, end);
    uint f = bsdfwide_fiberAt;
    if (!(real_of(s[f + bsdffiber_returnAt]) > 0.0f) || real_of(s[f + bsdffiber_diffuseAt]) < 0.001f || start >= end) {
        return bsdf_Pair{start, 0.0f};
    }
    uint walls = 0u;
    bool going = true;
    while (going && walls < 16u) {
        worldcast_Hit h = worldcast_nearest(w, tracelamp_along(o, d, start), d, end - start, worldwide_indirect, when);
        going = h.found && (h.object == s[bsdfwide_object]);
        if (going) {
            walls = walls + 1u;
            start = num_min(end, start + h.t + num_max(1e-08f, h.t * 1e-06f));
            going = start < end;
        }
    }
    if (walls == 0u) {
        return bsdf_Pair{start, 0.0f};
    }
    float a = real_of(s[f + bsdffiber_sineAt]) / 1.55f;
    float b = vec_dot(d, vec_load(s, bsdfwide_frame + 3u)) / 1.55f;
    return bsdf_Pair{start, sqrt(num_max(0.0f, 1.0f - a * a) / (1.0f - b * b)) * 0.39269908169872414f * float(walls)};
}

template <typename S_>
static float3 tracelamp_dyed(S_ s, float3 c, float k) {
    if (k == 0.0f) {
        return c;
    }
    float3 a = vec_load(s, bsdfwide_fiberAt + bsdffiber_opticalAt);
    return float3(c.x * num_exp(a.x * k), c.y * num_exp(a.y * k), c.z * num_exp(a.z * k));
}

template <typename W_>
static bool traceveil_carded(W_ w, uint look, float3 p, float3 d, float far, float time) {
    float3 at = p;
    float gone = 0.0f;
    uint mask = worldwide_asks(w, look);
    for (uint step = 0u; step < 32u; step++) {
        worldcast_Hit h = worldcast_nearest(w, at, d, far * traceveil_endScale - gone, mask, time);
        if (!h.found) {
            return false;
        }
        if ((w[scene_word(w, 14u) + h.object * worldwide_objectSize + worldwide_objectMask] & worldwide_shadow) == 0u) {
            return true;
        }
        gone = gone + h.t * 1.000001f + 1e-06f;
        if (gone >= far * traceveil_endScale) {
            return false;
        }
        at = vec_add(p, vec_mul(d, gone));
    }
    return false;
}

template <typename W_>
static float tracestellar_leftOf(W_ w, uint id, float3 o, float3 d, float far, ulong seed) {
    uint r = light_recordOf(w, id);
    if (lamp_word(w, r, light_kindAt) != 7u) {
        return 1.0f;
    }
    return tracestellar_left(w, r, o, d, far, seed);
}

template <typename W_, typename T_, typename O_, typename S_, typename R_, typename Q_, typename V_, typename L_>
static bool tracelamp_connect(W_ w, T_ t, O_ o, S_ s, R_ r, Q_ q, V_ v, L_ l, uint at, float time, ulong seed, float scale) {
    float3 c = vec_load(l, at + tracelamp_lightAt);
    float3 d = vec_load(l, at + light_wayAt);
    float far = real_of(l[at + light_farAt]);
    float3 start = vec_load(l, at + tracelamp_startAt);
    float k = real_of(l[at + tracelamp_shareAt]);
    if (s[bsdfwide_hair] != 0u) {
        start = tracelamp_offHair(w, vec_load(s, bsdfwide_point), vec_load(s, bsdfwide_geometric), d);
        bsdf_Pair e = tracelamp_exit(w, s, start, d, time, far);
        start = tracelamp_along(start, d, e.a);
        far = far - e.a;
        c = tracelamp_dyed(s, c, e.b);
        if (!(far > 0.0f)) {
            return false;
        }
    }
    traceveil_Veil a = traceveil_through(w, t, o, q, tracestack_size, r, v, start, d, far, time, l[at + tracelamp_ignoreAt], seed);
    if (!(a.r + a.g + a.b > 0.0f)) {
        return false;
    }
    if (a.skipped || ((k < 1.0f && ((scene_word(w, 13u) & worldwide_hasCards) != 0u)) && traceveil_carded(w, s[bsdfwide_look], start, d, far, time))) {
        k = 1.0f;
        vec_store(l, at + tracelamp_diffuseAt, vec_mul(vec_load(l, at + tracelamp_diffuseAt), 1.0f / real_of(l[at + tracelamp_moreAt])));
    }
    if (traceair_hazy(o)) {
        k = k * traceair_left(o, start, d, far, num_hash(seed));
    }
    if (scene_word(w, 29u) != 0u) {
        k = k * tracefire_left(w, start, d, far, time, traceskin_chance(seed, 47u));
    }
    if ((plan_word(o, traceplan_starry) != 0u) && (l[at + light_numberAt] != light_domeLight)) {
        k = k * tracestellar_leftOf(w, l[at + light_numberAt], start, d, far, num_hash2(seed, 4u));
    }
    k = k * scale / real_of(l[at + light_densityAt]);
    vec_store(l, at + tracelamp_lightAt, vec_scale(float3(c.x * k, c.y * k, c.z * k), float3(a.r, a.g, a.b)));
    return true;
}

template <typename W_, typename T_, typename O_, typename DIGITS_, typename P_, typename S_, typename R_, typename Q_, typename V_, typename L_>
static void tracepath_direct(W_ w, T_ t, O_ o, DIGITS_ digits, P_ p, S_ s, R_ r, Q_ q, V_ v, L_ l, uint axis, bool last, bool split, float keep) {
    trace_Pair u = trace_draw(digits, word64(p, tracepath_key, 158u), p[tracepath_sample], axis);
    trace_Pair select = trace_draw(digits, word64(p, tracepath_key, 158u), p[tracepath_sample], axis + 2u);
    float scale = 1.0f;
    ulong seed = tracepath_saltOf(p, axis);
    uint at = tracelamp_room;
    if (((axis == 5u) && (t[light_tableSeeds] != 0u)) && ((plan_word(o, traceplan_past) == 0u) || real_of(s[bsdfwide_metal]) < 0.75f)) {
        scale = tracereservoir_reuse(w, t, o, s, l, u.a, u.b, select.a, p[tracepath_spotAt], vec_length(vec_sub(vec_load(s, bsdfwide_point), vec_load(p, tracepath_camera))), word64(p, tracepath_key, 158u), p[tracepath_sample], last);
        at = l[tracereservoir_chosenAt];
        if (!(scale > 0.0f)) {
            return;
        }
    } else if (!(tracelamp_offer(w, t, s, l, at, u.a, u.b, select.a, last) > 0.0f)) {
        return;
    }
    if (!tracelamp_connect(w, t, o, s, r, q, v, l, at, real_of(p[tracepath_time]), seed, scale * keep)) {
        return;
    }
    float3 c = vec_scale(vec_load(l, at + tracelamp_lightAt), vec_load(p, tracepath_weight));
    float3 f = vec_load(l, at + tracelamp_diffuseAt);
    float3 g = vec_load(l, at + tracelamp_glossyAt);
    tracepath_shine(p, l[at + tracelamp_groupAt], float3(c.x * (f.x + g.x), c.y * (f.y + g.y), c.z * (f.z + g.z)));
    if (split) {
        vec_store(p, tracepath_diff, vec_add(vec_load(p, tracepath_diff), vec_scale(c, f)));
    }
}

template <typename W_>
static float tracesmokemany_power(W_ w, uint block) {
    uint c = block + w[block + tracesmokebox_COALS];
    if (w[c] == 0u) {
        return 0.0f;
    }
    return real_of(w[c + 8u + (w[c] - 1u) * 8u + 7u]);
}

template <typename W_>
static float tracesmokemany_glow(W_ w, uint first) {
    float sum = tracesmokemany_power(w, first);
    uint block = first;
    while (w[block + tracesmokebox_NEXT] != 0u) {
        block = block + w[block + tracesmokebox_NEXT];
        sum = sum + tracesmokemany_power(w, block);
    }
    return sum;
}

template <typename W_>
static uint tracesmokemany_pick(W_ w, uint first, float u) {
    float x = u * tracesmokemany_glow(w, first);
    if (!(tracesmokemany_glow(w, first) > 0.0f)) {
        return 0u;
    }
    uint block = first;
    while ((w[block + tracesmokebox_NEXT] != 0u) && x >= tracesmokemany_power(w, block)) {
        x = x - tracesmokemany_power(w, block);
        block = block + w[block + tracesmokebox_NEXT];
    }
    if (!(tracesmokemany_power(w, block) > 0.0f)) {
        return 0u;
    }
    uint c = block + w[block + tracesmokebox_COALS];
    uint low = 0u;
    uint high = w[c] - 1u;
    while (low < high) {
        uint j = (low + high) / 2u;
        if (real_of(w[c + 8u + j * 8u + 7u]) <= x) {
            low = j + 1u;
        } else {
            high = j;
        }
    }
    return c + 8u + low * 8u;
}

template <typename W_>
static float tracefire_glow(W_ w) {
    if (!tracefire_alone(w)) {
        return tracesmokemany_glow(w, scene_word(w, 29u));
    }
    uint c = tracefire_part(w, tracefire_coals);
    if (w[c] == 0u) {
        return 0.0f;
    }
    return real_of(w[c + 8u + (w[c] - 1u) * 8u + 7u]);
}

template <typename W_>
static uint tracefire_pick(W_ w, float u) {
    if (!tracefire_alone(w)) {
        return tracesmokemany_pick(w, scene_word(w, 29u), u);
    }
    uint c = tracefire_part(w, tracefire_coals);
    if (w[c] == 0u) {
        return 0u;
    }
    float total = tracefire_glow(w);
    if (!(total > 0.0f)) {
        return 0u;
    }
    uint low = 0u;
    uint high = w[c] - 1u;
    while (low < high) {
        uint j = (low + high) / 2u;
        if (real_of(w[c + 8u + j * 8u + 7u]) <= u * total) {
            low = j + 1u;
        } else {
            high = j;
        }
    }
    return c + 8u + low * 8u;
}

static float tracefire_cone(float slope, float mu) {
    return (1.0f - tracefire_smooth(0.028f, 0.103f, slope)) * tracefire_smooth(0.813f, 0.956f, mu);
}

template <typename S_>
static float tracepath_slopeOf(S_ s) {
    float k = num_min(real_of(s[bsdfwide_alphaX]), real_of(s[bsdfwide_alphaY]));
    if (real_of(s[bsdfwide_coat]) > 0.0f) {
        return num_min(k, real_of(s[bsdfwide_gloss]));
    }
    return k;
}

template <typename W_, typename T_, typename O_, typename DIGITS_, typename P_, typename S_, typename R_, typename Q_, typename V_>
static void tracepath_embers(W_ w, T_ t, O_ o, DIGITS_ digits, P_ p, S_ s, R_ r, Q_ q, V_ v, uint axis, bool last, bool split, float keep) {
    trace_Pair u = trace_draw(digits, word64(p, tracepath_key, 158u), p[tracepath_sample], axis + 7u);
    trace_Pair z = trace_draw(digits, word64(p, tracepath_key, 158u), p[tracepath_sample], axis + 9u);
    uint at = tracefire_pick(w, u.a);
    if (at == 0u) {
        return;
    }
    float3 power = vec_load(w, at + 3u);
    float square = real_of(w[at + 6u]);
    if (tracepath_peak(power) <= 0.0f) {
        return;
    }
    float3 flux = vec_mul(power, tracefire_glow(w) / num_max(1e-20f, power.x + power.y + power.z));
    float3 x = vec_load(s, bsdfwide_point);
    float3 g = vec_load(s, bsdfwide_geometric);
    float3 n = vec_load(s, bsdfwide_frame + 6u);
    float3 to = vec_sub(vec_load(w, at), x);
    float3 side = tracesurface_across(vec_unit(float3(to.x + 1e-06f, to.y, to.z)));
    float3 up = vec_cross(vec_unit(float3(to.x + 1e-06f, to.y, to.z)), side);
    bsdf_Pair b = bsdf_disk(z.a, square * u.b);
    to = vec_add(to, vec_add(vec_mul(side, b.a), vec_mul(up, b.b)));
    bool hairy = s[bsdfwide_hair] != 0u;
    bool leaves = real_of(s[bsdfwide_through]) > 0.0f;
    float3 start = x;
    if (!hairy) {
        if (leaves && vec_dot(to, n) < 0.0f) {
            start = traceskin_off(w, x, vec_mul(g, -1.0f));
        } else {
            start = traceskin_off(w, x, g);
        }
    }
    to = vec_sub(to, vec_sub(start, x));
    float d2 = vec_dot(to, to);
    if (d2 < 1e-10f) {
        return;
    }
    float far = sqrt(d2);
    float3 d = vec_mul(to, 1.0f / far);
    if (((!hairy && !leaves) && vec_dot(d, n) <= 0.0f) && !(real_of(s[bsdfwide_coat]) > 0.0f && vec_dot(d, vec_load(s, bsdfwide_coatFrame + 6u)) > 0.0f)) {
        return;
    }
    bsdf_Value f = bsdfwide_eval(s, w, d);
    if (!(f.dr + f.dg + f.db + f.sr + f.sg + f.sb > 0.0f)) {
        return;
    }
    if (hairy) {
        start = tracelamp_offHair(w, x, g, d);
        bsdf_Pair e = tracelamp_exit(w, s, start, d, real_of(p[tracepath_time]), far);
        start = tracepath_along(start, d, e.a);
        far = far - e.a;
        flux = tracelamp_dyed(s, flux, e.b);
        if (!(far > 0.0f)) {
            return;
        }
    }
    ulong seed = tracepath_saltOf(p, axis + 7u);
    traceveil_Veil a = traceveil_through(w, t, o, q, tracestack_size, r, v, start, d, far, real_of(p[tracepath_time]), 0u, seed);
    if (!(a.r + a.g + a.b > 0.0f)) {
        return;
    }
    float k = tracefire_left(w, start, d, far, real_of(p[tracepath_time]), z.b) * keep / (d2 + square);
    if (traceair_hazy(o)) {
        k = k * traceair_left(o, start, d, far, num_hash(seed));
    }
    float3 c = vec_scale(vec_scale(vec_mul(flux, k), float3(a.r, a.g, a.b)), vec_load(p, tracepath_weight));
    float shiny = 1.0f;
    if (!last) {
        shiny = 1.0f - tracefire_cone(tracepath_slopeOf(s), vec_dot(tracepath_mirror(vec_load(p, tracepath_way), n), d));
    }
    tracepath_shine(p, 0u, float3(c.x * (f.dr + f.sr * shiny), c.y * (f.dg + f.sg * shiny), c.z * (f.db + f.sb * shiny)));
    if (split) {
        vec_store(p, tracepath_diff, vec_add(vec_load(p, tracepath_diff), float3(c.x * f.dr, c.y * f.dg, c.z * f.db)));
    }
}

template <typename F_>
static float3 bsdffiber_sample(F_ f, uint at, float x, float y, float z) {
    float3 axis = vec_load(f, at + bsdffiber_axisAt);
    float3 normal = vec_load(f, at + bsdffiber_normalAt);
    float flat = real_of(f[at + bsdffiber_diffuseAt]);
    if (z < flat && (f[at + bsdffiber_panelsAt] == 0u)) {
        float3 ahead = vec_sub(vec_mul(vec_load(f, at + bsdffiber_radialAt), 0.0f - real_of(f[at + bsdffiber_cosineAt])), vec_mul(axis, real_of(f[at + bsdffiber_sineAt])));
        float3 t = bsdffiber_across(ahead);
        float mu = sqrt(sqrt(y));
        if (z < flat * real_of(f[at + bsdffiber_returnAt])) {
            mu = 2.0f * y - 1.0f;
        }
        float wide = sqrt(bsdffiber_sat(1.0f - mu * mu));
        float turn = num_tau() * x;
        return vec_add(vec_mul(ahead, mu), vec_add(vec_mul(t, wide * num_cos(turn)), vec_mul(vec_cross(ahead, t), wide * num_sin(turn))));
    }
    if (z < flat) {
        bsdf_Pair p = bsdf_disk(x, y);
        return vec_add(vec_mul(normal, sqrt(1.0f - y)), vec_add(vec_mul(axis, p.a), vec_mul(vec_cross(axis, normal), p.b)));
    }
    float left = z - flat;
    uint order = 0u;
    while (order < 3u && left >= real_of(f[at + bsdffiber_weightsAt + order])) {
        left = left - real_of(f[at + bsdffiber_weightsAt + order]);
        order = order + 1u;
    }
    float q = bsdffiber_sat(left / num_max(1e-20f, real_of(f[at + bsdffiber_weightsAt + order])));
    float v = bsdffiber_varianceOf(f, at, order);
    float mx = real_of(f[at + bsdffiber_sinesAt + order * 2u]);
    float my = real_of(f[at + bsdffiber_sinesAt + order * 2u + 1u]);
    float c = num_clamp(1.0f + v * num_log(num_max(1e-30f, num_mix(num_exp(-2.0f / v), 1.0f, x))), -1.0f, 1.0f);
    float si = num_clamp(mx * c + my * sqrt(bsdffiber_sat(1.0f - c * c)) * num_cos(num_tau() * y), -1.0f, 1.0f);
    float phi = num_tau() * q;
    float3 r = vec_load(f, at + bsdffiber_radialAt);
    if (f[at + bsdffiber_panelsAt] > 0u) {
        phi = (q - 0.5f) * num_pi();
        r = normal;
    } else if (order < 3u) {
        float clip = real_of(f[at + bsdffiber_clipAt]);
        float t = clip + (1.0f - 2.0f * clip) * num_min(q, 1.0f - q);
        float a = real_of(f[at + bsdffiber_scaleAt]) * num_log(num_max(1e-30f, t) / (1.0f - t));
        if (q >= 0.5f) {
            a = 0.0f - a;
        }
        phi = real_of(f[at + bsdffiber_chordAt + bsdffiber_offset]) + float(order) * real_of(f[at + bsdffiber_chordAt + bsdffiber_step]) + num_clamp(a, 0.0f - num_pi(), num_pi());
    }
    float k = sqrt(bsdffiber_sat(1.0f - si * si));
    return vec_add(vec_mul(axis, si), vec_add(vec_mul(r, k * num_cos(phi)), vec_mul(vec_cross(axis, r), k * num_sin(phi))));
}

static float3 bsdffuzz_sample(float3 v, float x, float y, float z, float a, float b) {
    float3 d = float3(x - z * b, y, z * a);
    float size = vec_dot(d, d);
    if (!(size > 1e-20f)) {
        return float3(0.0f, 0.0f, 1.0f);
    }
    d = vec_mul(d, 1.0f / sqrt(size));
    float k = v.x * v.x + v.y * v.y;
    if (k <= 1e-10f) {
        return d;
    }
    k = 1.0f / sqrt(k);
    return float3((v.x * d.x - v.y * d.y) * k, (v.y * d.x + v.x * d.y) * k, d.z);
}

static float3 bsdfcloth_sampleForward(float3 v, float g, float a, float b) {
    float3 f = vec_mul(vec_unit(v), -1.0f);
    float mu = 2.0f * a - 1.0f;
    if (num_abs(g) >= 0.001f) {
        float k = (1.0f - g * g) / (1.0f - g + 2.0f * g * a);
        mu = (1.0f + g * g - k * k) / (2.0f * g);
    }
    mu = num_clamp(mu, -1.0f, 1.0f);
    float r = sqrt(num_max(0.0f, 1.0f - mu * mu));
    float3 x = float3(0.0f, f.z, 0.0f - f.y);
    if (num_abs(f.y) < 0.99f) {
        x = float3(f.z, 0.0f, 0.0f - f.x);
    }
    x = vec_unit(x);
    float3 y = vec_cross(f, x);
    float phi = num_tau() * b;
    float3 l = vec_add(vec_mul(f, mu), vec_add(vec_mul(x, r * num_cos(phi)), vec_mul(y, r * num_sin(phi))));
    return vec_unit(float3(l.x, l.y, 0.0f - num_max(1e-06f, num_abs(l.z))));
}

static float3 bsdfwide_mirrored(float3 v, float3 h) {
    float k = 2.0f * vec_dot(v, h);
    return float3(h.x * k - v.x, h.y * k - v.y, h.z * k - v.z);
}

static float bsdfcloth_drawTrimmed(float u, float mu, float s) {
    float p = num_clamp(num_mix(bsdfcloth_below(-1.0f - mu, s), bsdfcloth_below(1.0f - mu, s), u), 1e-07f, 0.9999999f);
    return num_clamp(mu + s * num_log(p / (1.0f - p)), -0.999999f, 0.999999f);
}

static float3 bsdfcloth_sample(float3 v, bool weft, float along, float across, float a, float b) {
    float sv = v.y;
    float wv = v.x;
    if (weft) {
        sv = v.x;
        wv = v.y;
    }
    sv = num_clamp(sv, -0.999999f, 0.999999f);
    float tv = num_clamp(wv / sqrt(num_max(1e-12f, 1.0f - sv * sv)), -1.0f, 1.0f);
    float sl = bsdfcloth_drawTrimmed(a, 0.0f - sv, along);
    float tl = bsdfcloth_drawTrimmed(b, 0.0f - tv, across);
    float c = sqrt(num_max(0.0f, 1.0f - sl * sl));
    float wl = c * tl;
    float up = num_max(1e-06f, c * sqrt(num_max(0.0f, 1.0f - tl * tl)));
    if (weft) {
        return vec_unit(float3(sl, wl, up));
    }
    return vec_unit(float3(wl, sl, up));
}

template <typename S_>
static float3 bsdfwide_sample(S_ s, float a, float b, float z) {
    if (s[bsdfwide_hair] != 0u) {
        return bsdffiber_sample(s, bsdfwide_fiberAt, a, b, z);
    }
    float ps = real_of(s[bsdfwide_glossPick]);
    float pc = real_of(s[bsdfwide_coatPick]);
    float pf = bsdfwide_fuzzChance(s);
    float3 v = vec_load(s, bsdfwide_view);
    if (pf > 0.0f && z >= 1.0f - pf) {
        bsdf_Pair p = bsdf_disk(a, b);
        return bsdfwide_out(s, bsdfwide_frame, bsdffuzz_sample(v, p.a, p.b, sqrt(num_max(0.0f, 1.0f - b)), real_of(s[bsdfwide_fuzzTerms]), real_of(s[bsdfwide_fuzzTerms + 1u])));
    }
    if (z >= ps + pc) {
        float part = real_of(s[bsdfwide_through]) * num_max(0.0f, 1.0f - pf - ps - pc);
        float side = 1.0f;
        if (z >= 1.0f - pf - part) {
            side = -1.0f;
            if (z - (1.0f - pf - part) < real_of(s[bsdfwide_forwardShare]) * part) {
                return bsdfwide_out(s, bsdfwide_frame, bsdfcloth_sampleForward(v, real_of(s[bsdfwide_forwardG]), a, b));
            }
        }
        bsdf_Pair p = bsdf_disk(a, b);
        return bsdfwide_out(s, bsdfwide_frame, float3(p.a, p.b, side * sqrt(1.0f - b)));
    }
    float mix = real_of(s[bsdfwide_weftMix]);
    if (real_of(s[bsdfwide_coat]) > 0.0f && z < pc) {
        float k = real_of(s[bsdfwide_gloss]);
        bsdf_Pair p = bsdf_disk(a, b);
        float3 c = vec_load(s, bsdfwide_coatView);
        return bsdfwide_out(s, bsdfwide_coatFrame, bsdfwide_mirrored(c, bsdfwide_visible(c, k, k, p.a, p.b)));
    }
    if (s[bsdfwide_cloth] != 0u) {
        float u = num_clamp((z - pc) / num_max(ps, 1e-07f), 0.0f, 0.9999999f);
        bool crossing = false;
        if (mix > 0.0f) {
            if (u >= 1.0f - mix) {
                crossing = true;
                u = (u - 1.0f + mix) / num_max(mix, 1e-07f);
            } else {
                u = u / num_max(1.0f - mix, 1e-07f);
            }
        }
        uint at = bsdfwide_clothWidths;
        float pick = real_of(s[bsdfwide_clothPick]);
        if (crossing) {
            at = bsdfwide_clothWidths + 4u;
            pick = real_of(s[bsdfwide_clothPick + 1u]);
        }
        if (u >= pick) {
            at = at + 2u;
        }
        return bsdfwide_out(s, bsdfwide_frame, bsdfcloth_sample(v, crossing || (s[bsdfwide_cloth] == 2u), real_of(s[at]), real_of(s[at + 1u]), a, b));
    }
    bsdf_Pair p = bsdf_disk(a, b);
    uint at = bsdfwide_alphaX;
    if (mix > 0.0f && z >= pc + ps * (1.0f - mix)) {
        at = bsdfwide_weftX;
    }
    return bsdfwide_out(s, bsdfwide_frame, bsdfwide_mirrored(v, bsdfwide_visible(v, real_of(s[at]), real_of(s[at + 1u]), p.a, p.b)));
}

template <typename W_, typename T_, typename LUT_, typename O_, typename DIGITS_, typename PLATE_, typename P_, typename S_, typename R_, typename Q_, typename V_, typename L_, typename K_>
far_call static bool tracepath_step(W_ w, T_ t, LUT_ lut, O_ o, DIGITS_ digits, PLATE_ plate, P_ p, S_ s, R_ r, Q_ q, V_ v, L_ l, K_ k, uint event, uint x, bool other) {
    bool last = event >= p[tracepath_limit];
    uint axis = 5u + event * 12u;
    float3 a = vec_load(p, tracepath_from);
    float3 d = vec_load(p, tracepath_way);
    float when = real_of(p[tracepath_time]);
    uint mask = p[tracepath_maskAt];
    bool first = event == p[tracepath_skip];
    bool seen = first && (mask == worldwide_primary);
    worldcast_Hit h = worldcast_nearest(w, a, d, 1e+30f, mask, when);
    if (h.found && t[tracevolume_hullCountAt] > 0u) {
        h = tracepath_behind(w, h, a, d, mask, when);
    }
    light_Met m = light_nearest(w, t, a, d, h.t, mask);
    bool met = m.found;
    float far = h.t;
    if (met) {
        far = m.t;
    }
    bool inside = q[tracestack_size] > 0u;
    if (((event == 0u) && !other) && (plan_word(o, traceplan_starry) != 0u)) {
        tracepath_halo(w, t, o, p, a, d, far, met || h.found, x);
    }
    tracepane_Met pane = tracepane_Met{far, 0u};
    if (scene_word(w, 28u) > 0u) {
        pane = tracepane_nearest(w, a, d, far);
    }
    if (!inside && (scene_word(w, 29u) != 0u)) {
        tracepath_burn(w, digits, p, pane.t, trace_draw(digits, word64(p, tracepath_key, 158u), p[tracepath_sample], axis + 10u));
    }
    if (!inside && traceair_hazy(o)) {
        vec_store(p, tracepath_weight, vec_mul(vec_load(p, tracepath_weight), traceair_left(o, a, d, pane.t, tracepath_saltOf(p, axis + 0x53u))));
    }
    if (scene_word(w, 26u) + scene_word(w, 28u) > 0u) {
        bool sprays = (scene_word(w, 26u) > 0u && !inside) && ((event == 0u) || ((event == 1u) && (p[tracepath_pdf] == 0u)));
        float walked = 0.0f;
        uint turn = 0u;
        if (sprays) {
            tracepath_spray(w, o, p, pane.t, walked, first, turn);
        }
        while ((pane.at != 0u) && turn < 32u) {
            bool entry = vec_dot(vec_load(p, tracepath_way), vec_load(w, pane.at + tracepane_out)) < 0.0f;
            walked = tracepath_window(w, t, o, digits, plate, p, r, q, v, event, turn, pane, walked);
            turn = turn + 1u;
            a = vec_load(p, tracepath_from);
            d = vec_load(p, tracepath_way);
            mask = p[tracepath_maskAt];
            h = worldcast_nearest(w, a, d, 1e+30f, mask, when);
            if (h.found && t[tracevolume_hullCountAt] > 0u) {
                h = tracepath_behind(w, h, a, d, mask, when);
            }
            m = light_nearest(w, t, a, d, h.t, mask);
            far = h.t;
            if (m.found) {
                far = m.t;
            }
            bool outside = vec_dot(d, vec_load(w, pane.at + tracepane_out)) > 0.0f;
            pane = tracepane_nearest(w, a, d, far);
            if (scene_word(w, 29u) != 0u) {
                tracepath_burn(w, digits, p, pane.t, trace_Pair{traceskin_chance(tracepath_saltOf(p, axis), 40u + turn), 0.0f});
            }
            if (outside && traceair_hazy(o)) {
                vec_store(p, tracepath_weight, vec_mul(vec_load(p, tracepath_weight), traceair_left(o, a, d, pane.t, tracepath_saltOf(p, axis + 0x53u + turn * 0x101u))));
            }
            if (sprays && turn < 32u) {
                tracepath_spray(w, o, p, pane.t, walked, first, turn);
            }
        }
        if (pane.at != 0u) {
            return false;
        }
        met = m.found;
        a = tracepath_along(a, d, 0.0f - walked);
        vec_store(p, tracepath_from, a);
        far = far + walked;
        h.t = h.t + walked;
        m.t = m.t + walked;
        seen = first && (mask == worldwide_primary);
    }
    bool foggy = traceair_foggy(o);
    if (first && (mask != worldwide_primary)) {
        p[tracepath_id] = tracepath_image;
        vec_store(p, tracepath_lastGloss, tracepath_gray(1.0f));
    }
    if (mask != worldwide_primary) {
        p[tracepath_chain] = 0u;
    }
    if (seen) {
        vec_store(p, tracepath_through, vec_load(p, tracepath_weight));
    }
    if (!met && !h.found) {
        float end = real_of(plan_word(o, traceplan_fogSkyDistance));
        if (foggy && end > 0.0f) {
            if (first) {
                tracepath_veil(w, o, p, num_max(0.0f, end - real_of(p[tracepath_gone])), true);
            } else if ((!last && (p[tracepath_fogs] != 0u)) && !inside) {
                tracepath_veil(w, o, p, num_max(0.0f, end - real_of(p[tracepath_fogDist])), false);
            }
        }
        tracepath_escape(w, t, o, plate, p, d, last, first, x);
        return false;
    }
    if (p[tracepath_chain] != 0u) {
        float e = 1.0f;
        if (inside) {
            e = num_max(1.0f, real_of(look_word(w, tracestack_lookAt(q, tracestack_size), material_ior)));
        }
        tracepath_put(p, tracepath_apparent, real_of(p[tracepath_apparent]) + far / e);
    }
    if (first) {
        if (p[tracepath_id] != tracepath_image) {
            p[tracepath_id] = h.object;
            if (met) {
                p[tracepath_id] = 0x80000000u + m.light;
            }
        }
        tracepath_put(p, tracepath_depth, (real_of(p[tracepath_gone]) + far) * vec_dot(d, vec_load(p, tracepath_camera + tracelens_forward)));
    } else if (!other && (event == p[tracepath_skip] + 1u)) {
        tracepath_put(p, tracepath_second, far);
    }
    if (inside) {
        uint look = tracestack_lookAt(q, tracestack_size);
        if (look_word(w, look, material_volume) != 0u) {
            uint does = tracepath_smoke(w, t, o, digits, p, r, q, v, l, k, tracestack_top(q, tracestack_size), look, far, first, last, axis);
            if (does == tracepath_turns) {
                if (first && (p[tracepath_id] != tracepath_image)) {
                    p[tracepath_id] = trace_missed();
                }
                return true;
            }
            if (does == tracepath_ends) {
                return false;
            }
        } else {
            if (tracepath_haze(w, o, digits, p, look, far, last, axis)) {
                return true;
            }
            if (p[tracepath_chain] != 0u) {
                vec_store(p, tracepath_chainTint, vec_scale(vec_load(p, tracepath_chainTint), tracevolume_beer(w, look, far)));
            }
        }
    }
    uint look = 0u;
    if (!met) {
        look = worldcast_lookOf(w, h);
    }
    if ((!met && seen) && (look_word(w, look, material_holdout) != 0u)) {
        float3 c = tracepath_gray(0.0f);
        float ink = real_of(look_word(w, look, material_printMix));
        if (plate.len > 0u) {
            c = vec_mul(vec_load(plate, 8u + x * 3u), 1.0f - ink);
        }
        vec_store(p, tracepath_skyLight, vec_scale(vec_load(p, tracepath_weight), c));
        if (ink > 0.0f) {
            float3 b = vec_load(w, look + material_printColor);
            if ((look_word(w, look, material_albedoMap) != 0u) && (w[scene_word(w, 14u) + h.object * worldwide_objectSize] != 2u)) {
                tracepath_view(v, p, d, event, real_of(p[tracepath_width]) + real_of(p[tracepath_spread]) * far, real_of(plan_word(o, traceplan_mapPitch)));
                tracesurface_read(s, w, h, a, d, when, v, true);
                b = tracepath_pigment(w, s, look, b);
            }
            c = vec_add(c, vec_mul(tracepath_negative(b), ink / num_max(1e-05f, real_of(plan_word(o, traceplan_exposure)))));
        }
        tracepath_shine(p, 0u, vec_scale(vec_load(p, tracepath_weight), c));
        return false;
    }
    uint rank = 0u;
    if (!met) {
        rank = tracestack_rankOf(w, look);
    }
    if (!met && tracevolume_open(w, look)) {
        if (first) {
            if (p[tracepath_id] != tracepath_image) {
                p[tracepath_id] = trace_missed();
            }
            p[tracepath_skip] = p[tracepath_skip] + 1u;
            tracepath_put(p, tracepath_gone, real_of(p[tracepath_gone]) + far);
        }
        tracepath_onward(p, far);
        tracesurface_Side e = tracesurface_side(w, h, a, d, when);
        tracestack_cross(q, tracestack_size, h.object, rank, look, e.front);
        float3 c = tracepath_along(a, d, far);
        tracevolume_crossOthers(w, t, q, tracestack_size, h.object, c, float3(e.x, e.y, e.z), mask, when);
        vec_store(p, tracepath_from, traceskin_off(w, c, float3(0.0f - e.x, 0.0f - e.y, 0.0f - e.z)));
        tracepath_free16(p);
        return true;
    }
    if (foggy) {
        if (first) {
            tracepath_veil(w, o, p, far, true);
            tracepath_put(p, tracepath_fogDist, real_of(p[tracepath_gone]) + far);
        } else if ((!last && (p[tracepath_fogs] != 0u)) && !inside) {
            tracepath_veil(w, o, p, far, false);
            tracepath_put(p, tracepath_fogDist, real_of(p[tracepath_fogDist]) + far);
        }
    }
    if (met) {
        uint at = light_recordOf(w, m.light);
        if ((((p[tracepath_receiver] != 0u) && (p[tracepath_caustic] != 0u)) && !inside) && ((plan_word(o, traceplan_clearShadows) != 0u) || (plan_word(o, traceplan_photons) > 0u && (lamp_word(w, at, light_photonsAt) != 0u)))) {
            return false;
        }
        float e = 1.0f;
        if (real_of(p[tracepath_pdf]) > 0.0f) {
            float back = real_of(p[tracepath_lastDist]);
            e = trace_balance(real_of(p[tracepath_pdf]), light_density(w, t, m.light, tracepath_along(a, d, 0.0f - back), d, far + back, vec_load(p, tracepath_lightFrom), vec_load(p, tracepath_lightNormal)));
        }
        if (plan_word(o, traceplan_starry) != 0u) {
            e = e * tracepath_disk(w, o, p, at, tracepath_along(a, d, far), a, d, far, (event == 0u) && !other, num_hash2(tracepath_saltOf(p, axis), 4u));
        }
        float3 c = vec_mul(light_emitted(w, m.light, tracepath_along(a, d, far), vec_mul(d, -1.0f)), e);
        tracepath_glare(w, p, c, real_of(lamp_word(w, at, light_glossAt)), 1.0f, lamp_word(w, at, light_groupAt), event);
        return false;
    }
    bool sheer = real_of(look_word(w, look, material_coverWarp)) > 0.0f || real_of(look_word(w, look, material_coverWeft)) > 0.0f;
    bool solid = tracestack_solid(w, look);
    tracepath_view(v, p, d, event, real_of(p[tracepath_width]) + real_of(p[tracepath_spread]) * far, real_of(plan_word(o, traceplan_mapPitch)));
    if ((sheer && !solid) && p[tracepath_free] < 16u) {
        float e = tracesurface_weaveGap(w, h, a, d, when, r, v);
        if (e > 0.0f && traceskin_chance(tracepath_saltOf(p, axis), 5u) < e) {
            if (first) {
                if (p[tracepath_id] != tracepath_image) {
                    p[tracepath_id] = trace_missed();
                }
                p[tracepath_skip] = p[tracepath_skip] + 1u;
                tracepath_put(p, tracepath_gone, real_of(p[tracepath_gone]) + far);
            }
            tracepath_onward(p, far);
            vec_store(p, tracepath_from, traceskin_off(w, tracepath_along(a, d, far), vec_mul(vec_load(r, bsdfwide_geometric), -1.0f)));
            tracepath_free16(p);
            return true;
        }
    }
    float3 c = vec_load(w, look + material_emission);
    bool mapped = look_word(w, look, material_emissiveMap) != 0u;
    uint duty = w[scene_word(w, 14u) + h.object * worldwide_objectSize + worldwide_objectDuty];
    if (((!last && !solid) && !mapped) && tracepath_peak(c) > 0.0f) {
        if ((((p[tracepath_receiver] != 0u) && (p[tracepath_caustic] != 0u)) && !inside) && (plan_word(o, traceplan_clearShadows) != 0u)) {
            return false;
        }
        if ((duty & worldwide_isCard) != 0u) {
            tracepath_beam(w, p, h.object, duty, c, look_word(w, look, material_lightGroup), event);
        } else {
            tracepath_glare(w, p, c, 1.0f, 1.0f, look_word(w, look, material_lightGroup), event);
        }
        return false;
    }
    if (last) {
        return false;
    }
    tracepath_put(p, tracepath_width, real_of(p[tracepath_width]) + real_of(p[tracepath_spread]) * far);
    tracesurface_read(s, w, h, a, d, when, v, event < 2u);
    bool front = s[bsdfwide_front] != 0u;
    bool thin = real_of(look_word(w, look, material_thinThickness)) > 0.0f;
    float3 g = vec_load(s, bsdfwide_geometric);
    if ((solid && !thin) && tracestack_hidden(q, tracestack_size, h.object, rank, front)) {
        tracestack_cross(q, tracestack_size, h.object, rank, look, front);
        if (real_of(p[tracepath_pdf]) > 0.0f) {
            tracepath_put(p, tracepath_lastDist, real_of(p[tracepath_lastDist]) + far);
        }
        tracepath_free16(p);
        vec_store(p, tracepath_from, traceskin_off(w, vec_load(s, bsdfwide_point), vec_mul(g, -1.0f)));
        return true;
    }
    float3 out = vec_mul(d, -1.0f);
    bool hairy = real_of(s[bsdfwide_strand + 1u]) != 0.0f;
    if (!solid && !hairy) {
        tracepath_straighten(s, bsdfwide_frame, g, out);
        tracepath_straighten(s, bsdfwide_coatFrame, g, out);
    }
    if (mapped && ((duty & worldwide_isCard) != 0u)) {
        tracepath_beam(w, p, h.object, duty, vec_load(s, bsdfwide_emission), look_word(w, look, material_lightGroup), event);
        return false;
    }
    if (mapped || ((scene_word(w, 29u) != 0u) && !solid)) {
        tracepath_shine(p, look_word(w, look, material_lightGroup), vec_scale(vec_load(p, tracepath_weight), vec_load(s, bsdfwide_emission)));
    }
    trace_Pair fate = trace_draw(digits, word64(p, tracepath_key, 158u), p[tracepath_sample], axis + 5u);
    float rest = fate.b;
    float clear = 0.0f;
    float index = real_of(look_word(w, look, material_ior));
    if (solid) {
        clear = num_clamp01(bsdfwide_masked(w, s, look, material_transmission, material_transmissionMask));
        if (look_word(w, look, material_iorMask) != 0u) {
            index = num_max(1.0001f, bsdfwide_masked(w, s, look, material_ior, material_iorMask));
        }
        if (front && (look_word(w, look, material_volume) != 0u)) {
            clear = clear * tracepath_frosted(w, look, h.object, s, when);
        }
    }
    bool glassy = false;
    if (solid) {
        glassy = clear >= 1.0f || (!front && inside) || tracestack_has(q, tracestack_size, h.object) || rest < clear;
    }
    if ((((event < 2u && !solid) && !hairy) && real_of(look_word(w, look, material_crevice)) > 0.0f) && real_of(look_word(w, look, material_creviceRadius)) > 0.0f) {
        tracepath_corners(w, t, o, p, s, r, q, v, look, event);
    }
    bool cover = false;
    if ((solid && clear >= 1.0f) && ((p[tracepath_chain] != 0u) || ((event == 0u) && (plan_word(o, traceplan_edgeSamples) != 0u)))) {
        cover = tracepath_smoothCover(w, s, look);
        if (cover && (event == 0u)) {
            vec_store(p, tracepath_lid, vec_load(s, bsdfwide_frame + 6u));
            p[tracepath_lidOn] = 1u;
        }
        cover = cover && (p[tracepath_chain] != 0u);
    }
    bool guides = first || ((p[tracepath_chain] != 0u) && !cover);
    if (((((guides && (event == 0u)) && (plan_word(o, traceplan_filter) != 0u)) && (plan_word(o, traceplan_denoise) == 0u)) && (mask == worldwide_primary)) && !solid) {
        if (tracepath_faint(w, look, h)) {
            p[tracepath_id] = tracepath_image;
            p[tracepath_chain] = 0u;
            guides = false;
        }
    }
    if (guides) {
        vec_store(p, tracepath_normal, vec_load(s, bsdfwide_frame + 6u));
        if ((plan_word(o, traceplan_filter) != 0u) && !glassy) {
            vec_store(p, tracepath_normal, tracepath_lacquered(s));
        }
        if ((((plan_word(o, traceplan_filter) != 0u) && plan_word(o, traceplan_denoise) > 0u) && (event == 0u)) && hairy) {
            vec_store(p, tracepath_normal, float3(0.0f, 0.0f, -2.0f));
        }
        p[tracepath_matte] = 0u;
        if (p[tracepath_maskAt] == worldwide_primary) {
            p[tracepath_matte] = look_word(w, look, material_matteGroup);
        }
        vec_store(p, tracepath_local, vec_load(s, bsdfwide_local));
        if (!first) {
            p[tracepath_depth] = p[tracepath_apparent];
            if (p[tracepath_id] != tracepath_image) {
                p[tracepath_id] = h.object;
            }
        }
        vec_store(p, tracepath_tint, tracepath_gray(1.0f));
        tracepath_put(p, tracepath_rough, -0.5f);
        if (!glassy) {
            p[tracepath_rough] = s[bsdfwide_rough];
        }
    }
    float ink = real_of(look_word(w, look, material_printMix));
    if (first && ink > 0.0f) {
        c = vec_load(w, look + material_printColor);
        if (look_word(w, look, material_albedoMap) != 0u) {
            c = tracepath_pigment(w, s, look, c);
        }
        tracepath_shine(p, 0u, vec_scale(vec_load(p, tracepath_weight), vec_mul(tracepath_negative(c), ink / num_max(1e-05f, real_of(plan_word(o, traceplan_exposure))))));
        if (ink >= 1.0f) {
            return false;
        }
        vec_store(p, tracepath_weight, vec_mul(vec_load(p, tracepath_weight), 1.0f - ink));
    }
    if (!cover) {
        p[tracepath_chain] = 0u;
    }
    if (glassy) {
        return tracepath_glass(w, t, o, digits, plate, p, s, r, q, v, rank, index, axis, event, worldwide_asks(w, look), far, !other);
    }
    if (clear > 0.0f) {
        rest = (rest - clear) / (1.0f - clear);
    }
    p[tracepath_maskAt] = worldwide_asks(w, look);
    if (event > 0u && real_of(p[tracepath_minAlpha]) > 0.0f) {
        float e = sqrt(real_of(p[tracepath_minAlpha]));
        tracepath_put(s, bsdfwide_rough, num_max(real_of(s[bsdfwide_rough]), e));
        tracepath_put(s, bsdfwide_coatRough, num_max(real_of(s[bsdfwide_coatRough]), e));
    }
    bsdfwide_setup(s, lut, w, out);
    if (guides) {
        c = vec_load(s, bsdfwide_base);
        c = vec_mul(c, num_mix(real_of(s[bsdfwide_ao]), 1.0f, real_of(s[bsdfwide_metal])));
        float e = real_of(s[bsdfwide_fuzz]);
        if (e > 0.0f) {
            c = vec_mix(c, vec_mul(vec_load(s, bsdfwide_fuzzTint), real_of(s[bsdfwide_ao])), num_clamp01(num_clamp01(e) * real_of(s[bsdfwide_fuzzTerms + 2u])));
        }
        if (look_word(w, look, material_weaveWarp) != 0u) {
            c = vec_scale(c, vec_load(s, bsdfwide_swatch));
        }
        if (!first) {
            c = vec_scale(c, vec_load(p, tracepath_chainTint));
        }
        vec_store(p, tracepath_tint, float3(num_max(0.002f, c.x), num_max(0.002f, c.y), num_max(0.002f, c.z)));
    }
    float range = real_of(plan_word(o, traceplan_contactRange));
    if ((((event == 0u) && range > 0.0f) && !hairy) && tracepath_peak(vec_load(s, bsdfwide_kd)) > 0.0f) {
        float e = traceskin_chance(tracepath_saltOf(p, 0x7ebf5b1du), 1u);
        bsdf_Pair b = bsdf_disk(traceskin_chance(tracepath_saltOf(p, 0x7ebf5b1du), 2u), e);
        float3 y = tracesurface_across(g);
        c = vec_add(vec_mul(g, sqrt(1.0f - e)), vec_add(vec_mul(y, b.a), vec_mul(vec_cross(g, y), b.b)));
        float3 foot = traceskin_off(w, vec_load(s, bsdfwide_point), g);
        if (light_hides(w, t, foot, c, range) || worldcast_walled(w, foot, c, range, worldwide_shadow, when)) {
            vec_store(s, bsdfwide_kd, vec_mul(vec_load(s, bsdfwide_kd), 1.0f - real_of(plan_word(o, traceplan_contactLoss))));
        }
    }
    if (front && tracepath_fleshy(w, look)) {
        c = traceskin_emerge(s, w, h.object, when, real_of(p[tracepath_width]), fate.a, tracepath_saltOf(p, axis + 0x5cu), r, k);
        if (!(tracepath_peak(c) > 0.0f)) {
            return false;
        }
        vec_store(p, tracepath_weight, vec_scale(vec_load(p, tracepath_weight), c));
        g = vec_load(s, bsdfwide_geometric);
    }
    float3 point = vec_load(s, bsdfwide_point);
    float wet = 0.0f;
    float3 sea = g;
    if (real_of(s[bsdfwide_water]) > 0.0f) {
        if (real_of(s[bsdfwide_coat]) > 0.0f) {
            sea = vec_load(s, bsdfwide_coatFrame + 6u);
        }
        wet = real_of(s[bsdfwide_water]) * bsdf_fresnel(num_clamp01(0.0f - vec_dot(d, sea)), 0.7501875468867217f);
    }
    bool lamps = plan_word(o, traceplan_lightShare) != 0u;
    bool split = first && (p[tracepath_id] != tracepath_image);
    float known = 0.0f;
    if ((t[light_tableProbes] != 0u) && !hairy) {
        float3 n = vec_load(s, bsdfwide_frame + 6u);
        known = traceprobe_weight(o, t, point, n);
        s[bsdfwide_cached] = word_of(known);
        if (known > 0.0f) {
            if (real_of(s[bsdfwide_glossPick]) > 0.0f) {
                tracepath_put(s, bsdfwide_glossPick, num_mix(real_of(s[bsdfwide_glossPick]), 1.0f - real_of(s[bsdfwide_coatPick]), known));
            }
            c = vec_scale(traceprobe_albedo(s), traceprobe_indirect(t, t[light_tableProbes], o, point, n, real_of(s[bsdfwide_through])));
            c = vec_scale(vec_load(p, tracepath_weight), vec_mul(c, known * (1.0f - wet)));
            tracepath_shine(p, 0u, c);
            if (split) {
                vec_store(p, tracepath_diff, vec_add(vec_load(p, tracepath_diff), c));
            }
        }
    }
    float lobes = real_of(s[bsdfwide_glossPick]) + real_of(s[bsdfwide_coatPick]);
    bool final = (((event > p[tracepath_skip] && (event + 1u == p[tracepath_limit])) && lamps) && lobes > 0.0f) && known < 1.0f;
    bool ending = event + 1u >= p[tracepath_limit] && !final;
    if (lamps) {
        tracepath_direct(w, t, o, digits, p, s, r, q, v, l, axis, ending, split, 1.0f - wet);
    }
    if (scene_word(w, 29u) != 0u) {
        tracepath_embers(w, t, o, digits, p, s, r, q, v, axis, ending, split, 1.0f - wet);
    }
    if (ending) {
        return false;
    }
    if (wet > 0.0f) {
        float e = num_min(0.95f, num_max(wet, 0.56f * real_of(s[bsdfwide_water])));
        if (rest < e) {
            vec_store(p, tracepath_weight, vec_mul(vec_load(p, tracepath_weight), wet / e));
            tracepath_ray(p, traceskin_off(w, point, g), tracepath_mirror(d, sea));
            vec_store(p, tracepath_lastGloss, tracepath_gray(1.0f));
            p[tracepath_pdf] = 0u;
            p[tracepath_lastDist] = 0u;
            return true;
        }
        rest = (rest - e) / (1.0f - e);
        vec_store(p, tracepath_weight, vec_mul(vec_load(p, tracepath_weight), (1.0f - wet) / (1.0f - e)));
    }
    p[tracepath_receiver] = 0u;
    if (event == 0u) {
        p[tracepath_receiver] = 1u;
    }
    p[tracepath_caustic] = 0u;
    bool fibrous = s[bsdfwide_hair] != 0u;
    bool leaves = real_of(s[bsdfwide_through]) > 0.0f;
    trace_Pair turn = trace_draw(digits, word64(p, tracepath_key, 158u), p[tracepath_sample], axis + 3u);
    c = bsdfwide_sample(s, turn.a, turn.b, fate.a);
    if (known >= 1.0f && (real_of(s[bsdfwide_glossPick]) == 0.0f)) {
        return false;
    }
    bool coat = real_of(s[bsdfwide_coat]) > 0.0f && fate.a < real_of(s[bsdfwide_coatPick]);
    float3 b = vec_load(s, bsdfwide_frame + 6u);
    if (coat) {
        b = vec_load(s, bsdfwide_coatFrame + 6u);
    }
    bool below = vec_dot(c, b) < 0.0f || ((!fibrous && !leaves) && vec_dot(c, g) <= 0.0f);
    if ((below && !fibrous) && (!leaves || fate.a < lobes)) {
        return false;
    }
    bsdf_Value f = bsdfwide_eval(s, w, c);
    if (!(f.pdf > 1e-09f)) {
        return false;
    }
    if (known > 0.0f) {
        f = bsdf_Value{f.dr * (1.0f - known), f.dg * (1.0f - known), f.db * (1.0f - known), f.sr, f.sg, f.sb, f.pdf};
    }
    tracepath_put(p, tracepath_pdf, f.pdf);
    p[tracepath_lastDist] = 0u;
    vec_store(p, tracepath_lightNormal, tracelamp_steer(s, t));
    float3 start = point;
    if (!fibrous) {
        start = traceskin_off(w, point, g);
    }
    vec_store(p, tracepath_lightFrom, start);
    float3 whole = float3(f.dr + f.sr, f.dg + f.sg, f.db + f.sb);
    vec_store(p, tracepath_lastGloss, float3(f.sr / num_max(1e-10f, whole.x), f.sg / num_max(1e-10f, whole.y), f.sb / num_max(1e-10f, whole.z)));
    if (scene_word(w, 29u) != 0u) {
        vec_store(p, tracepath_fireShare, vec_mul(vec_load(p, tracepath_lastGloss), tracefire_cone(tracepath_slopeOf(s), vec_dot(tracepath_mirror(d, vec_load(s, bsdfwide_frame + 6u)), c))));
    }
    if (split) {
        vec_store(p, tracepath_diffPart, float3(f.dr / num_max(1e-10f, whole.x), f.dg / num_max(1e-10f, whole.y), f.db / num_max(1e-10f, whole.z)));
        for (uint i = 0u; i < 3u; i++) {
            p[tracepath_sumAfter + i] = p[tracepath_sum + i];
        }
    }
    b = vec_mul(vec_scale(vec_load(p, tracepath_weight), whole), 1.0f / f.pdf);
    float most = tracepath_peak(b);
    if (!(most > 0.0f)) {
        return false;
    }
    if (event >= 2u) {
        float live = num_min(0.96f, sqrt(most));
        if (rest >= live) {
            return false;
        }
        b = vec_mul(b, 1.0f / live);
    }
    vec_store(p, tracepath_weight, b);
    float alpha = 1.0f;
    if (fate.a < lobes) {
        alpha = real_of(s[bsdfwide_rough]) * real_of(s[bsdfwide_rough]);
        if (fate.a < real_of(s[bsdfwide_coatPick])) {
            alpha = real_of(s[bsdfwide_gloss]);
        }
    }
    if (!(fate.a < lobes) || alpha >= 0.25f) {
        p[tracepath_fogs] = 0u;
    }
    tracepath_put(p, tracepath_spread, num_max(real_of(p[tracepath_spread]), 0.32f * alpha));
    tracepath_soften(p, o, alpha);
    if (fibrous) {
        start = tracelamp_offHair(w, point, g, c);
        bsdf_Pair e = tracelamp_exit(w, s, start, c, when, 1e+30f);
        tracepath_put(p, tracepath_lastDist, e.a);
        vec_store(p, tracepath_weight, tracelamp_dyed(s, vec_load(p, tracepath_weight), e.b));
        tracepath_ray(p, tracepath_along(start, c, e.a), c);
        return true;
    }
    if (below) {
        start = traceskin_off(w, point, vec_mul(g, -1.0f));
    }
    tracepath_ray(p, start, c);
    return true;
}

template <typename W_, typename T_, typename LUT_, typename O_, typename DIGITS_, typename PLATE_, typename P_, typename S_, typename R_, typename Q_, typename V_, typename L_, typename K_>
static void tracepath_follow(W_ w, T_ t, LUT_ lut, O_ o, DIGITS_ digits, PLATE_ plate, P_ p, S_ s, R_ r, Q_ q, V_ v, L_ l, K_ k, ulong seed, uint n, uint x, uint y) {
    for (uint i = 0u; i < tracepath_size; i++) {
        p[i] = 0u;
    }
    trace_Pair film = trace_draw(digits, seed, n, 0u);
    trace_Pair lens = trace_draw(digits, seed, n, 2u);
    trace_Pair when = trace_draw(digits, seed, n, 4u);
    set_word64(p, tracepath_key, 158u, seed);
    p[tracepath_spotAt] = y * plan_word(o, traceplan_width) + x;
    p[tracepath_sample] = n;
    p[tracepath_time] = word_of(when.a);
    tracelens_aim(o, when.a, v);
    for (uint i = 0u; i < tracelens_size; i++) {
        p[tracepath_camera + i] = v[i];
    }
    float fx = film.a;
    float fy = film.b;
    if (plan_word(o, traceplan_starry) == 2u) {
        fx = tracestellar_bellOffset(fx);
        fy = tracestellar_bellOffset(fy);
    }
    tracelens_Shot c = tracelens_ray(o, v, float(x) + fx, float(y) + fy, when.a, lens.a, lens.b);
    tracepath_ray(p, float3(c.ox, c.oy, c.oz), float3(c.dx, c.dy, c.dz));
    vec_store(p, tracepath_weight, tracepath_gray(c.flux));
    p[tracepath_maskAt] = worldwide_primary;
    tracepath_put(p, tracepath_pitch, 2.0f * real_of(p[tracepath_camera + tracelens_slope]) / float(plan_word(o, traceplan_height)));
    p[tracepath_spread] = p[tracepath_pitch];
    p[tracepath_limit] = plan_word(o, traceplan_bounces);
    p[tracepath_fogs] = 1u;
    if ((plan_word(o, traceplan_splits) != 0u) && (plan_word(o, traceplan_denoise) == 0u)) {
        p[tracepath_chain] = 1u;
    }
    vec_store(p, tracepath_chainTint, tracepath_gray(1.0f));
    vec_store(p, tracepath_tint, tracepath_gray(1.0f));
    vec_store(p, tracepath_through, tracepath_gray(c.flux));
    tracepath_put(p, tracepath_depth, 60000.0f);
    tracepath_put(p, tracepath_rough, -1.0f);
    p[tracepath_id] = trace_missed();
    tracestack_wipe(q, tracestack_size);
    for (uint i = 0u, i_end = plan_word(o, traceplan_within); i < i_end; i++) {
        uint at = o[traceplan_within + 1u + i];
        uint look = scene_word(w, 4u) + w[scene_word(w, 14u) + at * worldwide_objectSize + worldwide_objectMaterial] * scene_word(w, 10u);
        tracestack_enter(q, tracestack_size, at, tracestack_rankOf(w, look), look);
    }
    uint pixel = y * plan_word(o, traceplan_width) + x;
    uint event = 0u;
    while (tracepath_step(w, t, lut, o, digits, plate, p, s, r, q, v, l, k, event, pixel, false)) {
        event = event + 1u;
    }
    if (p[tracepath_forked] == 0u) {
        return;
    }
    for (uint i = 0u; i < 3u; i++) {
        p[tracepath_mirrored + i] = p[tracepath_sum + i];
    }
    for (uint i = 0u; i < 3u; i++) {
        p[tracepath_from + i] = p[tracepath_forkFrom + i];
        p[tracepath_way + i] = p[tracepath_forkWay + i];
        p[tracepath_weight + i] = p[tracepath_forkWeight + i];
    }
    vec_store(p, tracepath_lastGloss, tracepath_gray(1.0f));
    p[tracepath_width] = p[tracepath_forkWidth];
    p[tracepath_maskAt] = p[tracepath_forkMask];
    p[tracepath_spread] = p[tracepath_pitch];
    for (uint i = tracepath_pdf, i_end = tracepath_lambda + 1u; i < i_end; i++) {
        p[i] = 0u;
    }
    p[tracepath_minAlpha] = 0u;
    p[tracepath_lastDist] = 0u;
    p[tracepath_limit] = plan_word(o, traceplan_bounces);
    for (uint i = tracepath_free; i < tracepath_chainTint; i++) {
        p[i] = 0u;
    }
    p[tracepath_scatters] = 0u;
    set_word64(p, tracepath_key, 158u, word64(p, tracepath_key, 158u) ^ 0x5bd1e995u);
    tracestack_wipe(q, tracestack_size);
    event = 1u;
    while (tracepath_step(w, t, lut, o, digits, plate, p, s, r, q, v, l, k, event, pixel, true)) {
        event = event + 1u;
    }
    vec_store(p, tracepath_mirrored, vec_sub(vec_load(p, tracepath_sum), vec_load(p, tracepath_mirrored)));
}

static bool tracewide_finite(float x) {
    return x > -3e+38f && x < 3e+38f;
}

template <typename V_>
static float trace_peak(V_ v, uint at) {
    return num_max(real_of(v[at]), num_max(real_of(v[at + 1u]), real_of(v[at + 2u])));
}

template <typename SUM_, typename ONE_>
static void trace_add(SUM_ sum, ONE_ one, uint at, float scale) {
    float k = num_abs(scale);
    float sign = 1.0f;
    if (scale < 0.0f) {
        sign = -1.0f;
    }
    float a = 0.0f;
    float b = 0.0f;
    for (uint i = 0u; i < 3u; i++) {
        float d = real_of(one[at + 3u + i]) * k;
        float g = real_of(one[at + i]) * k - d;
        a = a + d * d;
        b = b + g * g;
        sum[i] = word_of(real_of(sum[i]) + d * sign);
        sum[4u + i] = word_of(real_of(sum[4u + i]) + g * sign);
    }
    sum[3u] = word_of(real_of(sum[3u]) + a * sign / 3.0f);
    sum[7u] = word_of(real_of(sum[7u]) + b * sign / 3.0f);
}

template <typename B_>
static void tracewide_plus(B_ b, uint at, float x) {
    b[at] = word_of(real_of(b[at]) + x);
}

static uint trace_mixed() {
    return 0xFFFFFFFEu;
}

template <typename O_, typename B_>
static uint tracewide_budget(O_ o, B_ b, uint id, uint seen, uint far, bool rim, uint count) {
    float n = float(seen);
    float rough = real_of(b[tracewide_guide + 7u]);
    float sigma = num_max(0.009f, rough * rough);
    float3 normal = vec_load(b, tracewide_guide);
    float spread = n * n * (1.0f - vec_dot(normal, normal));
    bool polished = (rough > 0.0f && rough < 0.25f) && (id != trace_missed());
    bool mixed = id == trace_mixed();
    bool curved = (((seen > 1u && rough >= 0.0f) && rough < 0.25f) && (id != trace_missed())) && spread > n * sigma * n * sigma;
    bool steep = (curved && !mixed) && spread > 9.0f * n * sigma * n * sigma;
    float pitch = 2.0f * real_of(o[traceplan_openCamera + 13u]) * real_of(b[tracewide_guide + 6u]) / float(plan_word(o, traceplan_height));
    bool contact = ((!mixed && polished) && far > 0u) && real_of(b[tracewide_guide + 8u]) * sigma * 4.358898943540674f < 1.5f * pitch;
    if (rim || contact || steep) {
        return plan_word(o, traceplan_edgeSamples);
    }
    if (!mixed && !curved) {
        return count;
    }
    uint some = 2u * plan_word(o, traceplan_samples);
    if (some < (plan_word(o, traceplan_edgeSamples) + 3u) / 4u) {
        some = (plan_word(o, traceplan_edgeSamples) + 3u) / 4u;
    }
    if (some > plan_word(o, traceplan_edgeSamples)) {
        some = plan_word(o, traceplan_edgeSamples);
    }
    if (some < count) {
        return count;
    }
    return some;
}

static float3 trace_lightRange(float3 c) {
    float top = num_max(c.x, num_max(c.y, c.z));
    float gain = 1.0f;
    if (top > 65000.0f) {
        gain = 65000.0f / top;
    }
    return float3(num_clamp(c.x * gain, 0.0f, 65000.0f), num_clamp(c.y * gain, 0.0f, 65000.0f), num_clamp(c.z * gain, 0.0f, 65000.0f));
}

struct tracewide_Pixel {
    uint count;
    ulong seed;
    bool keeps;
    uint layers;
    float third;
    uint seen;
    uint far;
    uint id;
    float mean;
    float square;
    float wobble;
    float knee;
    bool refine;
    uint lids;
    uint images;
    float3 leaning;
    uint n;
};

template <typename W_, typename T_, typename LUT_, typename O_, typename DIGITS_, typename PLATE_, typename P_, typename S_, typename R_, typename Q_, typename V_, typename L_, typename K_, typename B_, typename FILM_>
static bool tracewide_pixel_start(W_ w, T_ t, LUT_ lut, O_ o, DIGITS_ digits, PLATE_ plate, P_ p, S_ s, R_ r, Q_ q, V_ v, L_ l, K_ k, B_ b, FILM_ film, uint to, uint x, uint y, thread tracewide_Pixel &z_) {
    z_.count = plan_word(o, traceplan_samples);
    if (t[light_tableCounts] != 0u) {
        z_.count = t[t[light_tableCounts] + y * plan_word(o, traceplan_width) + x];
    }
    if (z_.count == 0u) {
        if (plan_word(o, traceplan_splits) != 0u) {
            for (uint i = 11u; i < 14u; i++) {
                film[to + i] = word_of(1.0f);
            }
        }
        return false;
    }
    z_.seed = num_hash(num_hash2(word64(o, traceplan_seed, 192u), y * plan_word(o, traceplan_width) + x));
    z_.keeps = plan_word(o, traceplan_splits) != 0u;
    z_.layers = plan_word(o, traceplan_layers);
    for (uint i = 0u; i < tracewide_arena; i++) {
        b[i] = 0u;
    }
    uint one[6u] = {};
    z_.third = 0.0f;
    z_.seen = 0u;
    z_.far = 0u;
    z_.id = trace_missed();
    z_.mean = 0.0f;
    z_.square = 0.0f;
    z_.wobble = real_of(plan_word(o, traceplan_adaptive));
    z_.knee = real_of(plan_word(o, traceplan_firefly));
    z_.refine = ((plan_word(o, traceplan_past) == 0u) && plan_word(o, traceplan_edgeSamples) > z_.count) && (plan_word(o, traceplan_starry) == 0u);
    z_.lids = 0u;
    z_.images = 0u;
    z_.leaning = float3(0.0f, 0.0f, 0.0f);
    z_.n = 0u;
    if (plan_word(o, traceplan_until) > 0u) {
        z_.n = film[to + tracewide_wordsOf(o)];
    }
    if (z_.n > 0u) {
        uint at = to + tracewide_wordsOf(o);
        z_.count = film[at + 1u];
        z_.refine = film[at + 2u] != 0u;
        z_.id = film[at + 3u];
        z_.seen = film[at + 4u];
        z_.far = film[at + 5u];
        z_.lids = film[at + 6u];
        z_.images = film[at + 7u];
        z_.third = real_of(film[at + 8u]);
        z_.mean = real_of(film[at + 9u]);
        z_.square = real_of(film[at + 10u]);
        z_.leaning = vec_load(film, at + 11u);
        for (uint i = 0u, i_end = tracewide_guide + 12u; i < i_end; i++) {
            b[i] = film[at + 14u + i];
        }
        if (z_.layers != 0u) {
            for (uint i = 0u; i < 40u; i++) {
                b[tracewide_extra + i] = film[at + 46u + i];
            }
        }
    }
    return true;
}

template <typename W_, typename T_, typename LUT_, typename O_, typename DIGITS_, typename PLATE_, typename P_, typename S_, typename R_, typename Q_, typename V_, typename L_, typename K_, typename B_, typename FILM_>
static void tracewide_pixel_step(W_ w, T_ t, LUT_ lut, O_ o, DIGITS_ digits, PLATE_ plate, P_ p, S_ s, R_ r, Q_ q, V_ v, L_ l, K_ k, B_ b, FILM_ film, uint to, uint x, uint y, thread tracewide_Pixel &z_, uint stop_) {
    uint one[6u] = {};
    while (z_.n < z_.count && z_.n < stop_) {
        tracepath_follow(w, t, lut, o, digits, plate, p, s, r, q, v, l, k, z_.seed, z_.n, x, y);
        for (uint i = 0u; i < 3u; i++) {
            float c = real_of(p[tracepath_sum + i]);
            if (!tracewide_finite(c)) {
                c = 0.0f;
            }
            one[i] = word_of(c);
            float d = real_of(p[tracepath_diff + i]) + (c - real_of(p[tracepath_sumAfter + i])) * real_of(p[tracepath_diffPart + i]);
            if (!tracewide_finite(d)) {
                d = 0.0f;
            }
            one[3u + i] = word_of(num_min(num_max(c, 0.0f), num_max(d, 0.0f)));
        }
        float most = trace_peak(one, 0u);
        if (most > z_.third) {
            uint low = tracewide_top + 6u;
            if (trace_peak(b, tracewide_top) <= trace_peak(b, tracewide_top + 6u)) {
                low = tracewide_top;
            }
            if (most > trace_peak(b, low)) {
                z_.third = trace_peak(b, low);
                for (uint i = 0u; i < 6u; i++) {
                    b[low + i] = one[i];
                }
            } else {
                z_.third = most;
            }
        }
        trace_add(b, one, 0u, 1.0f);
        if ((z_.layers & traceplan_guideLayer) != 0u) {
            for (uint i = 0u; i < 3u; i++) {
                tracewide_plus(b, tracewide_extra + 37u + i, real_of(p[tracepath_mirrored + i]));
            }
        }
        if (z_.keeps || z_.refine) {
            uint here = p[tracepath_id];
            if ((z_.n == 0u) || ((z_.id == tracepath_image) && (here != z_.id))) {
                z_.id = here;
                z_.seen = 0u;
                z_.far = 0u;
            }
            bool shows = (here != tracepath_image) || (z_.id == here);
            if (here == tracepath_image) {
                z_.images = z_.images + 1u;
            }
            if (shows && (here != z_.id)) {
                z_.id = trace_mixed();
            }
            if (shows && (here != trace_missed())) {
                if (here == tracepath_image) {
                    z_.seen = 0u;
                    z_.far = 0u;
                }
                z_.seen = z_.seen + 1u;
                for (uint i = 0u; i < 8u; i++) {
                    tracewide_plus(b, tracewide_guide + i, (real_of(p[tracepath_normal + i]) - real_of(b[tracewide_guide + i])) / float(z_.seen));
                }
                for (uint i = 0u; i < 3u; i++) {
                    tracewide_plus(b, tracewide_guide + 9u + i, (real_of(p[tracepath_local + i]) - real_of(b[tracewide_guide + 9u + i])) / float(z_.seen));
                }
                if (p[tracepath_second] != 0u) {
                    z_.far = z_.far + 1u;
                    tracewide_plus(b, tracewide_guide + 8u, (real_of(p[tracepath_second]) - real_of(b[tracewide_guide + 8u])) / float(z_.far));
                }
            }
            if ((z_.layers & traceplan_starLayer) != 0u) {
                tracewide_plus(b, tracewide_extra + 36u, real_of(p[tracepath_meter]));
            }
            if ((z_.layers & traceplan_airLayer) != 0u) {
                for (uint i = 0u; i < 9u; i++) {
                    tracewide_plus(b, tracewide_extra + i, real_of(p[tracepath_airLight + i]));
                }
            }
            if (((z_.layers & traceplan_matteLayer) != 0u) && p[tracepath_matte] > 0u) {
                tracewide_plus(b, tracewide_extra + 8u + p[tracepath_matte], 1.0f);
            }
            if ((z_.layers & traceplan_groupLayer) != 0u) {
                for (uint i = 0u; i < 24u; i++) {
                    tracewide_plus(b, tracewide_extra + 12u + i, real_of(p[tracepath_groups + i]));
                }
            }
        }
        if (p[tracepath_lidOn] != 0u) {
            z_.lids = z_.lids + 1u;
            z_.leaning = vec_add(z_.leaning, vec_load(p, tracepath_lid));
        }
        z_.n = z_.n + 1u;
        if (z_.refine && ((z_.n == 16u) || (z_.n == z_.count))) {
            z_.refine = false;
            float a = float(z_.n);
            bool rim = (z_.lids > 0u && (z_.lids < z_.n || a * a - vec_dot(z_.leaning, z_.leaning) > 0.0004f * a * a)) || (z_.lids > 0u && float(z_.images) > 0.2f * a);
            z_.count = tracewide_budget(o, b, z_.id, z_.n - z_.images, z_.far, rim, z_.count);
        }
        if (z_.wobble > 0.0f) {
            float c = trace_lum(real_of(one[0u]), real_of(one[1u]), real_of(one[2u]));
            float d = c - z_.mean;
            z_.mean = z_.mean + d / float(z_.n);
            z_.square = z_.square + d * (c - z_.mean);
            if ((z_.n >= plan_word(o, traceplan_least) && (z_.n % 4u == 0u)) && real_of(p[tracepath_rough]) >= 0.0f) {
                float aim = z_.wobble * num_max(0.004f, z_.mean);
                if (z_.square <= float(z_.n - 1u) * float(z_.n) * aim * aim) {
                    z_.count = z_.n;
                }
            }
        }
        if (z_.n == plan_word(o, traceplan_until)) {
            break;
        }
    }
}

template <typename W_, typename T_, typename LUT_, typename O_, typename DIGITS_, typename PLATE_, typename P_, typename S_, typename R_, typename Q_, typename V_, typename L_, typename K_, typename B_, typename FILM_>
static void tracewide_pixel_finish(W_ w, T_ t, LUT_ lut, O_ o, DIGITS_ digits, PLATE_ plate, P_ p, S_ s, R_ r, Q_ q, V_ v, L_ l, K_ k, B_ b, FILM_ film, uint to, uint x, uint y, thread tracewide_Pixel &z_) {
    uint one[6u] = {};
    if (plan_word(o, traceplan_until) > 0u) {
        uint at = to + tracewide_wordsOf(o);
        film[at] = z_.n;
        film[at + 1u] = z_.count;
        film[at + 2u] = 0u;
        if (z_.refine) {
            film[at + 2u] = 1u;
        }
        film[at + 3u] = z_.id;
        film[at + 4u] = z_.seen;
        film[at + 5u] = z_.far;
        film[at + 6u] = z_.lids;
        film[at + 7u] = z_.images;
        film[at + 8u] = word_of(z_.third);
        film[at + 9u] = word_of(z_.mean);
        film[at + 10u] = word_of(z_.square);
        vec_store(film, at + 11u, z_.leaning);
        for (uint i = 0u, i_end = tracewide_guide + 12u; i < i_end; i++) {
            film[at + 14u + i] = b[i];
        }
        if (z_.layers != 0u) {
            for (uint i = 0u; i < 40u; i++) {
                film[at + 46u + i] = b[tracewide_extra + i];
            }
        }
        z_.count = z_.n;
    }
    if (z_.knee > 0.0f && z_.count >= 4u) {
        z_.knee = num_max(z_.knee, 4.0f * z_.third);
        for (uint i = 0u; i < 2u; i++) {
            float most = trace_peak(b, tracewide_top + i * 6u);
            if (most > z_.knee) {
                float c = z_.knee / most;
                for (uint j = 0u; j < 6u; j++) {
                    one[j] = b[tracewide_top + i * 6u + j];
                }
                trace_add(b, one, 0u, c * (2.0f - c));
                trace_add(b, one, 0u, -1.0f);
            }
        }
    }
    float exposure = real_of(plan_word(o, traceplan_exposure));
    float c = exposure / float(z_.count);
    if (!z_.keeps) {
        vec_store(film, to, trace_lightRange(vec_mul(vec_add(vec_load(b, 0u), vec_load(b, 4u)), c)));
        return;
    }
    for (uint lobe = 0u; lobe < 2u; lobe++) {
        float d = 0.0f;
        for (uint i = 0u; i < 3u; i++) {
            z_.mean = real_of(b[lobe * 4u + i]) / float(z_.count);
            d = d + z_.mean * z_.mean / 3.0f;
            film[to + lobe * 4u + i] = word_of(z_.mean * exposure);
        }
        d = num_max(0.0f, real_of(b[lobe * 4u + 3u]) / float(z_.count) - d);
        film[to + lobe * 4u + 3u] = word_of(d / num_max(1.0f, float(z_.count) - 1.0f) * exposure * exposure);
    }
    for (uint i = 0u; i < 3u; i++) {
        film[to + 8u + i] = b[tracewide_guide + i];
        film[to + 11u + i] = b[tracewide_guide + 3u + i];
        if (z_.id >= trace_mixed()) {
            film[to + 11u + i] = word_of(1.0f);
        }
    }
    film[to + 14u] = b[tracewide_guide + 6u];
    film[to + 15u] = b[tracewide_guide + 7u];
    if (z_.seen == 0u) {
        film[to + 14u] = word_of(60000.0f);
        film[to + 15u] = word_of(-1.0f);
    }
    film[to + 16u] = b[tracewide_guide + 8u];
    film[to + 17u] = z_.id;
    if ((z_.layers & traceplan_guideLayer) != 0u) {
        uint at = to + tracewide_layerAt(z_.layers, traceplan_guideLayer);
        uint shown = z_.n;
        if (z_.id != tracepath_image) {
            shown = z_.n - z_.images;
        }
        float share = float(z_.seen) / float(shown);
        float darkest = 0.002f;
        if (plan_word(o, traceplan_denoise) > 0u) {
            darkest = 0.015f;
        }
        for (uint i = 0u; i < 3u; i++) {
            film[at + i] = word_of(num_max(darkest, real_of(b[tracewide_guide + 3u + i]) * share + 1.0f - share));
            film[at + 4u + i] = word_of(real_of(b[tracewide_guide + i]) * share);
            film[at + 8u + i] = word_of(real_of(b[tracewide_extra + 37u + i]) * c);
        }
        film[at + 3u] = word_of(real_of(b[tracewide_guide + 7u]) * share - 1.0f + share);
        film[at + 7u] = word_of(real_of(b[tracewide_guide + 6u]) * share + 60000.0f * (1.0f - share));
        if (z_.id == tracepath_image) {
            for (uint i = 0u; i < 3u; i++) {
                film[at + i] = word_of(1.0f);
                film[at + 4u + i] = 0u;
            }
            film[at + 3u] = word_of(-0.5f);
            film[at + 7u] = word_of(60000.0f);
        } else if (plan_word(o, traceplan_denoise) > 0u && z_.lids > 0u) {
            float a = float(z_.n);
            if (z_.lids < z_.n || a * a - vec_dot(z_.leaning, z_.leaning) > 0.0004f * a * a || float(z_.images) > 0.2f * a) {
                for (uint i = 0u; i < 3u; i++) {
                    film[at + i] = word_of(1.0f);
                }
                film[at + 3u] = word_of(-0.5f);
                vec_store(film, at + 4u, vec_mul(z_.leaning, 1.0f / float(z_.lids)));
            }
        }
    }
    if ((z_.layers & traceplan_airLayer) != 0u) {
        uint at = to + tracewide_layerAt(z_.layers, traceplan_airLayer);
        for (uint i = 0u; i < 6u; i++) {
            film[at + i] = word_of(real_of(b[tracewide_extra + i]) * c);
        }
        for (uint i = 6u; i < 9u; i++) {
            film[at + i] = word_of(num_clamp01(real_of(b[tracewide_extra + i]) / float(z_.count)));
        }
    }
    if ((z_.layers & traceplan_matteLayer) != 0u) {
        uint at = to + tracewide_layerAt(z_.layers, traceplan_matteLayer);
        for (uint i = 0u; i < 3u; i++) {
            film[at + i] = word_of(num_clamp01(real_of(b[tracewide_extra + 9u + i]) / float(z_.count)));
        }
    }
    if ((z_.layers & traceplan_groupLayer) != 0u) {
        uint at = to + tracewide_layerAt(z_.layers, traceplan_groupLayer);
        for (uint i = 0u; i < 24u; i++) {
            film[at + i] = word_of(real_of(b[tracewide_extra + 12u + i]) * c);
        }
    }
    if ((z_.layers & traceplan_starLayer) != 0u) {
        film[to + tracewide_layerAt(z_.layers, traceplan_starLayer)] = word_of(real_of(b[tracewide_extra + 36u]) * c);
    }
    if ((z_.layers & traceplan_placeLayer) != 0u) {
        uint at = to + tracewide_layerAt(z_.layers, traceplan_placeLayer);
        for (uint i = 0u; i < 3u; i++) {
            film[at + i] = b[tracewide_guide + 9u + i];
        }
    }
}

template <typename PLAN_>
static float trace_knob(PLAN_ plan, uint at, float usual) {
    if (plan[trace_marked] == 0u) {
        return usual;
    }
    return real_of(plan[at]);
}

static float trace_coverage() {
    return 0.62f;
}

template <typename FILM_>
static float trace_squares(FILM_ film, uint at) {
    float r = real_of(film[at]);
    float g = real_of(film[at + 1u]);
    float b = real_of(film[at + 2u]);
    return r * r + g * g + b * b;
}

static float trace_binomial(uint i) {
    if (i == 2u) {
        return 6.0f;
    }
    if ((i == 1u) || (i == 3u)) {
        return 4.0f;
    }
    return 1.0f;
}

template <typename NEAR_>
static float trace_agreement(NEAR_ near, uint i, uint j) {
    float delta = 0.0f;
    float light = 0.0f;
    for (uint n = 0u; n < 9u; n++) {
        if (n != 4u) {
            uint p = ((n / 3u + 2u) * 7u + n % 3u + 2u) * 5u;
            uint q = ((n / 3u + j) * 7u + n % 3u + i) * 5u;
            float a = real_of(near[p]) - real_of(near[q]);
            float b = real_of(near[p + 1u]) - real_of(near[q + 1u]);
            float c = real_of(near[p + 2u]) - real_of(near[q + 2u]);
            delta = delta + num_max(0.0f, a * a + b * b + c * c - 3.0f * (real_of(near[p + 3u]) + real_of(near[q + 3u])));
            light = light + real_of(near[p + 4u]) + real_of(near[q + 4u]);
        }
    }
    float r = delta / (0.4704f + 0.14f * light);
    return 1.0f / (1.0f + r * r);
}

static float trace_protect(float power, float variance, bool edge, bool flat, uint spp) {
    float cv2 = (variance + 0.0784f) / (power + 1e-05f);
    float keep = num_clamp01(1.0f - 2.0f * cv2);
    keep = 0.375f * keep * keep;
    if (flat) {
        keep = num_max(0.56f * num_clamp01(4.0f * power), 0.8f * num_clamp01(1.0f - 2.0f * cv2));
    }
    if (edge) {
        keep = num_clamp01(1.0f - 6.0f * cv2);
        keep = keep * keep;
    }
    return keep * num_clamp01((float(spp) - 1.0f) / 3.0f);
}

template <typename PLAN_>
static uint trace_budgetOf(PLAN_ plan) {
    if (plan[trace_marked] == 0u) {
        return plan[2u];
    }
    if (plan[91u] > 0u && plan[91u] < plan[2u]) {
        return plan[91u];
    }
    return plan[2u];
}

template <typename FILM_, typename PLAN_, typename OUT_>
far_call static void trace_soften(FILM_ film, PLAN_ plan, OUT_ out, uint to, uint x, uint y, float share) {
    uint w = plan[0u];
    uint h = plan[1u];
    uint near[49u * 5u] = {};
    bool ring = ((x >= 3u && x + 3u < w) && y >= 3u) && y + 3u < h;
    for (uint j = 0u; j < 7u; j++) {
        for (uint i = 0u; i < 7u; i++) {
            if (((x + i >= 3u && x + i - 3u < w) && y + j >= 3u) && y + j - 3u < h) {
                uint q = ((y + j - 3u) * w + x + i - 3u) * 18u;
                uint at = (j * 7u + i) * 5u;
                for (uint c = 0u; c < 4u; c++) {
                    near[at + c] = word_of(real_of(film[q + c]) + real_of(film[q + 4u + c]));
                }
                near[at + 4u] = word_of(trace_squares(near, at));
            } else {
                near[(j * 7u + i) * 5u + 3u] = word_of(-1.0f);
            }
        }
    }
    uint mid = 24u * 5u;
    float r = real_of(near[mid]);
    float g = real_of(near[mid + 1u]);
    float b = real_of(near[mid + 2u]);
    float v = real_of(near[mid + 3u]);
    float light = trace_lum(r, g, b);
    float sr = 0.0f;
    float sg = 0.0f;
    float sb = 0.0f;
    float mass = 0.0f;
    for (uint j = 0u; j < 5u; j++) {
        for (uint i = 0u; i < 5u; i++) {
            uint at = ((j + 1u) * 7u + i + 1u) * 5u;
            float tv = real_of(near[at + 3u]);
            if (tv >= 0.0f) {
                float k = trace_binomial(i) * trace_binomial(j);
                float a = real_of(near[at]) - r;
                float c = real_of(near[at + 1u]) - g;
                float d = real_of(near[at + 2u]) - b;
                float d2 = a * a + c * c + d * d;
                if (ring) {
                    if (at != mid) {
                        float room = 0.16f + 0.18f * light;
                        float excess = num_max(0.0f, d2 / (3.0f * (room * room + 9.0f * (v + tv))) - 1.0f);
                        k = k * trace_agreement(near, i, j) / (1.0f + excess * excess);
                    }
                } else {
                    float both = trace_lum(real_of(near[at]), real_of(near[at + 1u]), real_of(near[at + 2u]));
                    float reach = 0.192f + 0.04f * (light + both) + 2.35f * sqrt(v + tv);
                    k = k / (1.0f + d2 / 3.0f / (reach * reach));
                }
                mass = mass + k;
                sr = sr + real_of(near[at]) * k;
                sg = sg + real_of(near[at + 1u]) * k;
                sb = sb + real_of(near[at + 2u]) * k;
            }
        }
    }
    float k = share * (1.0f - trace_protect((r * r + g * g + b * b) / 3.0f, v, true, false, trace_budgetOf(plan)));
    out[to] = word_of(num_mix(r, sr / mass, k));
    out[to + 1u] = word_of(num_mix(g, sg / mass, k));
    out[to + 2u] = word_of(num_mix(b, sb / mass, k));
}

template <typename FILM_>
static bool trace_glassy(FILM_ film, uint p) {
    float rough = real_of(film[p + 15u]);
    return rough < 0.0f && rough > -0.9f;
}

static float trace_normalSpread() {
    return 0.095f;
}

static float trace_depthSpread() {
    return 0.004f;
}

template <typename FILM_, typename OUT_, typename SUM_>
static void trace_settle(FILM_ film, uint at, OUT_ out, uint to, SUM_ sum, uint base, float3 scale, float mass, float own, float filter) {
    float k = filter / mass;
    float raw = 1.0f - filter;
    out[to] = word_of(real_of(film[at]) * raw + real_of(sum[base]) * scale.x * k);
    out[to + 1u] = word_of(real_of(film[at + 1u]) * raw + real_of(sum[base + 1u]) * scale.y * k);
    out[to + 2u] = word_of(real_of(film[at + 2u]) * raw + real_of(sum[base + 2u]) * scale.z * k);
    out[to + 3u] = word_of(k * k * real_of(sum[base + 3u]) + raw * (raw + 2.0f * k * own) * real_of(film[at + 3u]));
}

template <typename FILM_, typename PLAN_, typename OUT_>
far_call static void trace_refine(FILM_ film, PLAN_ plan, OUT_ out, uint to, uint x, uint y, uint pass) {
    uint w = plan[0u];
    uint h = plan[1u];
    uint p = (y * w + x) * 18u;
    float rough = real_of(film[p + 15u]);
    if ((rough < 0.0f && pass >= 2u) && pass + 1u < plan[6u]) {
        for (uint i = 0u; i < 8u; i++) {
            out[to + i] = film[p + i];
        }
        return;
    }
    uint step = 1u << pass;
    float nx = real_of(film[p + 8u]);
    float ny = real_of(film[p + 9u]);
    float nz = real_of(film[p + 10u]);
    float tr = real_of(film[p + 11u]);
    float tg = real_of(film[p + 12u]);
    float tb = real_of(film[p + 13u]);
    float z = real_of(film[p + 14u]);
    float second = real_of(film[p + 16u]);
    float dr = real_of(film[p]) / tr;
    float dg = real_of(film[p + 1u]) / tg;
    float db = real_of(film[p + 2u]) / tb;
    float dv = real_of(film[p + 3u]);
    float gr = real_of(film[p + 4u]);
    float gg = real_of(film[p + 5u]);
    float gb = real_of(film[p + 6u]);
    float gv = real_of(film[p + 7u]);
    float dl = trace_lum(dr * tr, dg * tg, db * tb);
    float gl = trace_lum(gr, gg, gb);
    float pigment = num_max(0.01f, trace_lum(tr, tg, tb));
    float slope = (real_of(plan[29u]) + real_of(plan[45u])) * 0.5f;
    float foot = float(step) * 2.0f * slope * z / float(h);
    foot = foot * foot;
    bool narrow = rough >= 0.0f && rough < 0.5f;
    bool glass = trace_glassy(film, p);
    float apart = trace_knob(plan, trace_normalAt, trace_normalSpread());
    float deep = trace_knob(plan, trace_depthAt, trace_depthSpread());
    uint spp = trace_budgetOf(plan);
    float r4 = rough * rough * rough * rough;
    uint sum[8u] = {};
    float mass = 0.0f;
    float own = 0.0f;
    float glossMass = 0.0f;
    float glossOwn = 0.0f;
    for (uint j = 0u; j < 5u; j++) {
        uint ty = y + j * step;
        if (ty >= 2u * step && ty - 2u * step < h) {
            for (uint i = 0u; i < 5u; i++) {
                uint tx = x + i * step;
                if (tx >= 2u * step && tx - 2u * step < w) {
                    uint q = ((ty - 2u * step) * w + tx - 2u * step) * 18u;
                    if (film[q + 17u] == film[p + 17u]) {
                        float lobe = 1.0f;
                        if (narrow) {
                            float other = real_of(film[q + 16u]);
                            float reach = second;
                            if (other > 0.0f && (second <= 0.0f || other < second)) {
                                reach = other;
                            }
                            if (reach > 0.0f) {
                                float di = float(i) - 2.0f;
                                float dj = float(j) - 2.0f;
                                float d2 = (di * di + dj * dj) * foot;
                                float c2 = reach * reach * r4;
                                if (d2 > 19.0f * c2) {
                                    lobe = 0.0f;
                                } else {
                                    lobe = 1.0f / (1.0f + d2 / num_max(1e-12f, c2));
                                    lobe = lobe * lobe;
                                }
                            }
                        }
                        float a = nx - real_of(film[q + 8u]);
                        float b = ny - real_of(film[q + 9u]);
                        float c = nz - real_of(film[q + 10u]);
                        float ur = real_of(film[q + 11u]);
                        float ug = real_of(film[q + 12u]);
                        float ub = real_of(film[q + 13u]);
                        float uz = real_of(film[q + 14u]);
                        float cost = (a * a + b * b + c * c) / (apart * apart);
                        cost = cost + num_abs(z - uz) / num_max(0.0001f, deep * float(step) * num_min(z, uz));
                        cost = cost + 5.0f * ((tr - ur) * (tr - ur) + (tg - ug) * (tg - ug) + (tb - ub) * (tb - ub));
                        cost = cost + 3.0f * num_abs(rough - real_of(film[q + 15u]));
                        if (cost < 60.0f) {
                            float k = trace_binomial(i) * trace_binomial(j) * num_exp(cost * -0.6931471805599453f);
                            float vr = real_of(film[q]);
                            float vg = real_of(film[q + 1u]);
                            float vb = real_of(film[q + 2u]);
                            float v = real_of(film[q + 3u]);
                            float reach = 0.012f + 0.04f * (dl + trace_lum(vr, vg, vb)) + 2.35f * sqrt(v + dv);
                            vr = vr / ur;
                            vg = vg / ug;
                            vb = vb / ub;
                            a = vr - dr;
                            b = vg - dg;
                            c = vb - db;
                            float m = k / (1.0f + (a * a + b * b + c * c) / 3.0f * pigment * pigment / (reach * reach));
                            if (p == q) {
                                own = m;
                            }
                            mass = mass + m;
                            sum[0u] = word_of(real_of(sum[0u]) + vr * m);
                            sum[1u] = word_of(real_of(sum[1u]) + vg * m);
                            sum[2u] = word_of(real_of(sum[2u]) + vb * m);
                            sum[3u] = word_of(real_of(sum[3u]) + v * m * m);
                            if (lobe > 0.0f) {
                                vr = real_of(film[q + 4u]);
                                vg = real_of(film[q + 5u]);
                                vb = real_of(film[q + 6u]);
                                v = real_of(film[q + 7u]);
                                reach = 0.012f + 0.04f * (gl + trace_lum(vr, vg, vb)) + 2.35f * sqrt(v + gv);
                                if (rough < 0.0f) {
                                    reach = num_min(reach, 0.08f + 2.0f * gl + sqrt(gv));
                                }
                                a = vr - gr;
                                b = vg - gg;
                                c = vb - gb;
                                m = k * lobe;
                                if (glass) {
                                    reach = 0.0012f + 0.0275f * (gl + trace_lum(vr, vg, vb)) + 1.95f * sqrt(v + gv);
                                    m = m * num_exp(-0.6931471805599453f * sqrt((a * a + b * b + c * c) / 3.0f) / reach);
                                } else {
                                    m = m / (1.0f + (a * a + b * b + c * c) / 3.0f / (reach * reach));
                                }
                                if (p == q) {
                                    glossOwn = m;
                                }
                                glossMass = glossMass + m;
                                sum[4u] = word_of(real_of(sum[4u]) + vr * m);
                                sum[5u] = word_of(real_of(sum[5u]) + vg * m);
                                sum[6u] = word_of(real_of(sum[6u]) + vb * m);
                                sum[7u] = word_of(real_of(sum[7u]) + v * m * m);
                            }
                        }
                    }
                }
            }
        }
    }
    float trust = trace_protect(trace_squares(film, p) / 3.0f, dv, false, rough < 0.0f, spp);
    trace_settle(film, p, out, to, sum, 0u, float3(tr, tg, tb), mass, own, 1.0f - trust);
    trust = trace_protect(trace_squares(film, p + 4u) / 3.0f, gv, false, rough < 0.0f, spp);
    float share = 1.0f - trust;
    if (glass && (pass == 1u)) {
        share = share * (0.48f + 0.5f * num_clamp01(sqrt(gv) / num_max(0.001f, gl)));
    }
    trace_settle(film, p + 4u, out, to + 4u, sum, 4u, float3(1.0f, 1.0f, 1.0f), glossMass, glossOwn, share);
}

template <typename FILM_, typename PLAN_, typename OUT_>
static void trace_denoise(FILM_ film, PLAN_ plan, OUT_ out, uint to, uint x, uint y, uint pass) {
    uint p = (y * plan[0u] + x) * 18u;
    bool last = pass + 1u == plan[6u];
    float cover = trace_knob(plan, trace_coverageAt, trace_coverage());
    float share = 0.0f;
    if (film[p + 17u] == trace_mixed()) {
        share = 1.0f;
    }
    if ((last && cover > 0.0f) && film[p + 17u] < trace_mixed()) {
        float slope = (real_of(plan[29u]) + real_of(plan[45u])) * 0.5f;
        float lens = (real_of(plan[30u]) + real_of(plan[46u])) * 0.5f;
        float focus = (1.0f / real_of(plan[28u]) + 1.0f / real_of(plan[44u])) * 0.5f;
        float blur = lens * float(plan[1u]) / (2.0f * slope) * num_abs(1.0f / num_max(0.0001f, real_of(film[p + 14u])) - focus);
        blur = num_clamp01((blur - 0.45f) / 1.95f);
        share = blur * blur * (3.0f - 2.0f * blur);
    }
    if (share > 0.0f) {
        if (last) {
            trace_soften(film, plan, out, to, x, y, share * cover);
        } else {
            for (uint i = 0u; i < 8u; i++) {
                out[to + i] = film[p + i];
            }
        }
        return;
    }
    if (!last) {
        trace_refine(film, plan, out, to, x, y, pass);
        return;
    }
    if (pass >= 2u && real_of(film[p + 15u]) < 0.0f) {
        if (cover > 0.0f && trace_glassy(film, p)) {
            trace_soften(film, plan, out, to, x, y, cover);
        } else {
            for (uint i = 0u; i < 3u; i++) {
                out[to + i] = word_of(real_of(film[p + i]) + real_of(film[p + 4u + i]));
            }
        }
        return;
    }
    uint both[8u] = {};
    trace_refine(film, plan, both, 0u, x, y, pass);
    for (uint i = 0u; i < 3u; i++) {
        out[to + i] = word_of(real_of(both[i]) + real_of(both[4u + i]));
    }
}

static float tracephoton_exp2(float x) {
    return num_exp(x * 0.6931471805599453f);
}

template <typename FROM_, typename GEO_, typename OUT_>
static void tracephoton_gatherPixel(FROM_ from, GEO_ geo, uint wide, uint high, bool down, OUT_ out, uint x, uint y) {
    uint p = (y * wide + x) * 4u;
    float z = real_of(geo[p + 3u]);
    float3 n = vec_load(geo, p);
    float r = 0.0f;
    float g = 0.0f;
    float b = 0.0f;
    float many = 0.0f;
    float total = 0.0f;
    for (uint i = 0u; i < 11u; i++) {
        uint a = x + 5u;
        uint e = y + 5u;
        if (down) {
            e = y + i;
        } else {
            a = x + i;
        }
        if (((a >= 5u && a - 5u < wide) && e >= 5u) && e - 5u < high) {
            uint q = ((e - 5u) * wide + a - 5u) * 4u;
            float far = float(i) - 5.0f;
            float3 m = vec_sub(vec_load(geo, q), n);
            float k = tracephoton_exp2(-0.209f * far * far - num_min(30.0f, num_abs(real_of(geo[q + 3u]) - z) / num_max(0.0001f, 0.009f * z) + 12.0f * vec_dot(m, m)));
            r = r + k * real_of(from[q]);
            g = g + k * real_of(from[q + 1u]);
            b = b + k * real_of(from[q + 2u]);
            many = many + k * real_of(from[q + 3u]);
            total = total + k;
        }
    }
    out[p] = word_of(r / total);
    out[p + 1u] = word_of(g / total);
    out[p + 2u] = word_of(b / total);
    out[p + 3u] = word_of(many / total);
}

template <typename B_>
static void tracephoton_look(B_ b, float3 d, float wide) {
    float3 x = tracesurface_across(d);
    vec_store(b, tracephoton_views + tracesurface_right, x);
    vec_store(b, tracephoton_views + tracesurface_up, vec_cross(d, x));
    vec_store(b, tracephoton_views + tracesurface_forward, d);
    b[tracephoton_views + tracesurface_pixel] = word_of(wide);
    b[tracephoton_views + tracesurface_mapPixel] = word_of(wide);
}

template <typename W_, typename O_, typename C_, typename B_, typename V_, typename S_, typename PART_>
static void tracephoton_guidePixel(W_ w, O_ o, C_ c, B_ b, V_ v, S_ s, PART_ part, uint at, uint x, uint y) {
    tracelens_Shot r = tracelens_ray(o, c, float(x) + 0.5f, float(y) + 0.5f, 0.5f, 0.0f, 0.0f);
    float3 p = float3(r.ox, r.oy, r.oz);
    float3 d = float3(r.dx, r.dy, r.dz);
    worldcast_Hit h = worldcast_solid(w, p, d, 1e+30f, worldwide_primary, 0.5f);
    part[at + 3u] = word_of(60000.0f);
    if (h.found) {
        tracephoton_look(b, d, 0.0f);
        for (uint j = 0u; j < 16u; j++) {
            v[j] = b[tracephoton_views + j];
        }
        tracesurface_read(s, w, h, p, d, 0.5f, v, false);
        for (uint j = 0u; j < 3u; j++) {
            part[at + j] = s[bsdfwide_frame + 6u + j];
        }
        part[at + 3u] = word_of(h.t * vec_dot(d, vec_load(c, tracelens_forward)));
    }
}

static float tracephoton_chance(ulong key) {
    return num_unit(num_hash(key));
}

template <typename W_>
static float tracephoton_real(W_ w, uint at) {
    return real_of(w[at]);
}

static float tracephoton_peak(float3 c) {
    return num_max(c.x, num_max(c.y, c.z));
}

template <typename W_>
static bool tracepane_any(W_ w) {
    return scene_word(w, 28u) > 0u;
}

template <typename PLAN_, typename C_>
static tracelens_Landing tracelens_land(PLAN_ plan, C_ c, float3 p, float px, float py) {
    float3 r = vec_load(c, tracelens_right);
    float3 u = vec_load(c, tracelens_up);
    float3 to = vec_sub(p, vec_load(c, tracelens_eye));
    float z = vec_dot(to, vec_load(c, tracelens_forward));
    if (!(z > 0.0f)) {
        return tracelens_Landing{0.0f, 0.0f, 0.0f};
    }
    float f = 1.0f / real_of(c[tracelens_focus]);
    float tx = num_tan(real_of(plan[traceplan_tiltX]));
    float ty = num_tan(real_of(plan[traceplan_tiltY]));
    float dx = (vec_dot(to, r) - px) / z + px * f;
    float dy = (vec_dot(to, u) - py) / z + py * f;
    float a = 1.0f + px * f * ty;
    float b = px * f * tx;
    float e = py * f * ty;
    float g = 1.0f + py * f * tx;
    float k = a * g - b * e;
    if (num_abs(k) < 1e-09f) {
        return tracelens_Landing{0.0f, 0.0f, 0.0f};
    }
    float fx = (dx * g - b * dy) / k / real_of(c[tracelens_slope]);
    float fy = (a * dy - e * dx) / k / real_of(c[tracelens_slope]);
    float w = float(plan[traceplan_width]);
    float h = float(plan[traceplan_height]);
    return tracelens_Landing{0.5f * (fx * h + w - 2.0f * real_of(plan[traceplan_shiftX]) * w), 0.5f * (h - fy * h + 2.0f * real_of(plan[traceplan_shiftY]) * h), z};
}

template <typename W_, typename O_, typename LUT_, typename BINS_, typename B_, typename S_, typename C_>
static void tracephoton_connect(W_ w, O_ o, LUT_ lut, BINS_ bins, B_ b, S_ s, C_ c, worldcast_Hit h, float3 d, float time, ulong key, float3 flux) {
    tracelens_aim(o, time, c);
    float wide = real_of(c[tracelens_radius]);
    float px = 0.0f;
    float py = 0.0f;
    if (wide > 0.0f) {
        trace_Pair q = trace_Pair{tracephoton_chance(key + 411u), tracephoton_chance(key + 412u)};
        bsdf_Pair spot = tracelens_pupil(o, q.a, q.b);
        px = spot.a * wide / real_of(plan_word(o, traceplan_squeeze));
        py = spot.b * wide;
    }
    float3 eye = vec_add(vec_load(c, tracelens_eye), vec_add(vec_mul(vec_load(c, tracelens_right), px), vec_mul(vec_load(c, tracelens_up), py)));
    float3 point = vec_load(s, bsdfwide_point);
    float3 n = vec_load(s, bsdfwide_frame + 6u);
    float3 delta = vec_sub(point, eye);
    float3 view = vec_mul(vec_unit(delta), -1.0f);
    float3 toward = vec_mul(d, -1.0f);
    float nv = vec_dot(n, view);
    float nl = vec_dot(n, toward);
    if (nv <= 0.0f || nl <= 0.0f) {
        return;
    }
    tracelens_Landing at = tracelens_land(o, c, point, px, py);
    float wideF = float(plan_word(o, traceplan_width));
    float highF = float(plan_word(o, traceplan_height));
    if (!(at.z > 0.0f) || !(((at.x >= 0.0f && at.x < wideF) && at.y >= 0.0f) && at.y < highF)) {
        return;
    }
    float3 way = vec_mul(view, -1.0f);
    worldcast_Hit seen = worldcast_solid(w, eye, way, 1e+30f, worldwide_primary, time);
    if (!seen.found || (seen.object != h.object) || num_abs(seen.t - vec_length(delta)) > 0.0005f * seen.t) {
        return;
    }
    float3 f = flux;
    if (traceair_hazy(o)) {
        f = vec_mul(f, traceair_left(o, eye, way, seen.t, key + 233u));
    }
    if (scene_word(w, 29u) != 0u) {
        f = vec_mul(f, tracefire_left(w, eye, way, seen.t, time, tracephoton_chance(key + 234u)));
    }
    if (tracepane_any(w)) {
        f = vec_scale(f, tracepane_through(w, eye, way, seen.t));
    }
    bsdfwide_setup(s, lut, w, view);
    bsdf_Value e = bsdfwide_eval(s, w, toward);
    float pitch = 2.0f * real_of(c[tracelens_slope]) * at.z / highF;
    float area = pitch * pitch * vec_dot(way, vec_load(c, tracelens_forward)) / nv;
    float k = real_of(plan_word(o, traceplan_exposure)) / (num_max(0.002f, nl) * area);
    uint pixel = (uint(at.y) * plan_word(o, traceplan_width) + uint(at.x)) * 4u;
    tracephoton_deposit(bins, pixel, (e.dr + e.sr) * f.x * k);
    tracephoton_deposit(bins, pixel + 1u, (e.dg + e.sg) * f.y * k);
    tracephoton_deposit(bins, pixel + 2u, (e.db + e.sb) * f.z * k);
    tracephoton_countBand(bins, pixel + 3u, b[tracephoton_pass]);
}

static float tracephoton_lobe(float nm, float center, float left, float right) {
    float k = left;
    if (nm >= center) {
        k = right;
    }
    float t = (nm - center) * k;
    return num_exp(-0.5f * t * t);
}

template <typename B_>
static void tracephoton_spectrum(uint id, uint source, ulong key, B_ b) {
    uint stratum = uint((id ^ num_hash((id >> 6u) + source * 0x9e3779b9u)) & 63u);
    float u = (float(stratum) + tracephoton_chance(key + 19u)) / 64.0f;
    float interval = 1.0f / (0.48613f * 0.48613f) - 1.0f / (0.65627f * 0.65627f);
    uint raw[16u] = {};
    for (uint k = 0u; k < 4u; k++) {
        float nm = 380.0f + 80.0f * (float(k) + u);
        float x = 0.362f * tracephoton_lobe(nm, 442.0f, 0.0624f, 0.0374f) + 1.056f * tracephoton_lobe(nm, 599.8f, 0.0264f, 0.0323f) - 0.065f * tracephoton_lobe(nm, 501.1f, 0.049f, 0.0382f);
        float y = 0.821f * tracephoton_lobe(nm, 568.8f, 0.0213f, 0.0247f) + 0.286f * tracephoton_lobe(nm, 530.9f, 0.0613f, 0.0322f);
        float z = 1.217f * tracephoton_lobe(nm, 437.0f, 0.0845f, 0.0278f) + 0.681f * tracephoton_lobe(nm, 459.0f, 0.0385f, 0.0725f);
        float um = nm * 0.001f;
        float shift = (1.0f / (um * um) - 1.0f / (0.58756f * 0.58756f)) * (1.9103885f / interval);
        b[tracephoton_bands + k * 4u] = word_of(1.0f / sqrt(1.0f / (0.5876f * 0.5876f) + shift));
        raw[k * 4u] = word_of(num_max(x, num_max(y, z)));
        raw[k * 4u + 1u] = word_of(3.2404542f * x - 1.5371385f * y - 0.4985314f * z);
        raw[k * 4u + 2u] = word_of(1.8760108f * y - 0.969266f * x + 0.041556f * z);
        raw[k * 4u + 3u] = word_of(0.0556434f * x - 0.2040259f * y + 1.0572252f * z);
    }
    for (uint c = 1u; c < 4u; c++) {
        float sum = 0.0f;
        for (uint k = 0u; k < 4u; k++) {
            float a = real_of(raw[k * 4u + c]);
            float m = real_of(raw[k * 4u]);
            float x = num_max(0.0f, a + sqrt(a * a + 0.0025f * m * m));
            b[tracephoton_bands + k * 4u + c] = word_of(x);
            sum = sum + x;
        }
        for (uint k = 0u; k < 4u; k++) {
            b[tracephoton_bands + k * 4u + c] = word_of(real_of(b[tracephoton_bands + k * 4u + c]) / num_max(sum, 1e-08f));
        }
    }
}

template <typename W_, typename T_, typename O_, typename LUT_, typename BINS_, typename B_, typename S_, typename Q_, typename C_, typename V_>
static void tracephoton_follow(W_ w, T_ t, O_ o, LUT_ lut, BINS_ bins, B_ b, S_ s, Q_ q, C_ c, V_ v, uint id, uint source, ulong key, float time, float spread, float3 from, float3 way, float3 power, uint lane) {
    float3 a = from;
    float3 d = way;
    float3 flux = power;
    bool through = false;
    float lambda = 0.0f;
    b[tracephoton_pass] = 0u;
    tracestack_wipe(q, 0u);
    uint limit = 12u;
    uint skips = 0u;
    uint depth = 0u;
    while (depth < limit && tracephoton_peak(flux) > 0.0f) {
        depth = depth + 1u;
        ulong salt = key + (depth - 1u) * 0x27d4eb2du;
        worldcast_Hit h = worldcast_solid(w, a, d, 1e+30f, worldwide_shadow, time);
        if (!h.found) {
            return;
        }
        light_Met lamp = light_nearest(w, t, a, d, h.t, worldwide_shadow);
        if (lamp.found) {
            return;
        }
        uint m = worldcast_lookOf(w, h);
        bool inside = q[0u] > 0u;
        if (inside) {
            uint around = tracestack_lookAt(q, 0u);
            flux = vec_scale(flux, tracevolume_stretch(w, t, tracestack_top(q, 0u), around, time, a, d, h.t, salt));
            if (look_word(w, around, material_volume) == 0u) {
                float3 x = vec_load(w, around + material_sigmaS);
                flux = float3(flux.x * num_exp(0.0f - x.x * h.t), flux.y * num_exp(0.0f - x.y * h.t), flux.z * num_exp(0.0f - x.z * h.t));
            }
        } else if (traceair_hazy(o)) {
            flux = vec_mul(flux, traceair_left(o, a, d, h.t, salt + 541u));
        }
        if (tracepane_any(w)) {
            flux = vec_scale(flux, tracepane_through(w, a, d, h.t));
        }
        tracephoton_look(b, d, h.t * spread);
        for (uint i = 0u; i < 16u; i++) {
            v[i] = b[tracephoton_views + i];
        }
        tracesurface_read(s, w, h, a, d, time, v, false);
        bool front = s[bsdfwide_front] != 0u;
        float3 g = vec_load(s, bsdfwide_geometric);
        float3 n = vec_load(s, bsdfwide_frame + 6u);
        float3 x = vec_load(s, bsdfwide_point);
        float3 outer = traceskin_off(w, x, g);
        float3 inner = traceskin_off(w, x, vec_mul(g, -1.0f));
        uint rank = tracestack_rankOf(w, m);
        float thin = real_of(look_word(w, m, material_thinThickness));
        float passes = real_of(look_word(w, m, material_transmission));
        bool solid = tracestack_solid(w, m);
        bool clear = (look_word(w, m, material_transparentShadows) != 0u) || ((w[scene_word(w, 14u) + h.object * worldwide_objectSize + worldwide_objectDuty] & worldwide_isShell) != 0u);
        if (tracevolume_open(w, m) || ((solid && (thin == 0.0f)) && tracestack_hidden(q, 0u, h.object, rank, front))) {
            tracestack_cross(q, 0u, h.object, rank, m, front);
            if (skips < 16u) {
                skips = skips + 1u;
                limit = limit + 1u;
            }
            a = inner;
        } else if (!solid || passes <= 0.0f) {
            if (through && !inside) {
                tracephoton_connect(w, o, lut, bins, b, s, c, h, d, time, key, flux);
            }
            return;
        } else if (thin > 0.0f) {
            float index = real_of(look_word(w, m, material_ior));
            float ci = num_clamp01(0.0f - vec_dot(n, d));
            float ct = num_max(0.1f, tracepane_bent(ci, 1.0f / index));
            float r = bsdf_fresnel(ci, 1.0f / index);
            float3 rho = float3(r, r, r);
            if (real_of(look_word(w, m, material_filmThickness)) > 0.0f) {
                rho = bsdfwide_filmOf(w, m, ci);
            }
            rho = vec_mul(rho, num_clamp01(real_of(look_word(w, m, material_specularWeight))));
            float3 tau = tracevolume_beer(w, m, thin / ct);
            float3 back = float3(tracepath_slab(rho.x, tau.x), tracepath_slab(rho.y, tau.y), tracepath_slab(rho.z, tau.z));
            float3 on = float3(traceveil_pass(rho.x, tau.x), traceveil_pass(rho.y, tau.y), traceveil_pass(rho.z, tau.z));
            if (!inside) {
                flux = vec_mul(flux, passes);
            }
            float rr = tracephoton_peak(back);
            float tt = tracephoton_peak(on);
            if (rr + tt <= 1e-12f) {
                return;
            }
            if (rr > 0.0f && (tt <= 0.0f || tracephoton_chance(salt + 31u) * (rr + tt) < rr)) {
                flux = vec_mul(vec_scale(flux, back), (rr + tt) / rr);
                a = outer;
                d = tracepath_mirror(d, n);
                through = true;
            } else {
                flux = vec_mul(vec_scale(flux, on), (rr + tt) / tt);
                a = inner;
                if (!clear) {
                    through = true;
                }
                if (skips < 16u) {
                    skips = skips + 1u;
                    limit = limit + 1u;
                }
            }
        } else {
            if ((lambda == 0.0f) && real_of(look_word(w, m, material_dispersion)) > 0.0f) {
                if (lane == 0u) {
                    tracephoton_spectrum(id, source, key, b);
                }
                lambda = real_of(b[tracephoton_bands + lane * 4u]);
                flux = vec_scale(flux, vec_load(b, tracephoton_bands + lane * 4u + 1u));
                b[tracephoton_pass] = 1u;
            }
            float index = tracestack_indexOf(w, m, lambda);
            float eta = tracestack_eta(w, q, 0u, h.object, rank, index, front, lambda);
            float ci = num_clamp01(0.0f - vec_dot(n, d));
            float ct = tracepane_bent(ci, eta);
            if (ct <= 0.0f) {
                a = outer;
                d = tracepath_mirror(d, n);
            } else {
                float k = 1.0f - bsdf_fresnel(ci, eta);
                if (front) {
                    k = k * passes;
                }
                flux = vec_mul(flux, k);
                a = inner;
                d = vec_unit(vec_add(vec_mul(d, eta), vec_mul(n, eta * ci - ct)));
                if (!clear) {
                    through = true;
                }
                tracestack_cross(q, 0u, h.object, rank, m, front);
            }
        }
    }
}

template <typename W_, typename T_, typename O_, typename LUT_, typename BINS_, typename B_, typename S_, typename Q_, typename C_, typename V_>
static void tracephoton_launch(W_ w, T_ t, O_ o, LUT_ lut, BINS_ bins, B_ b, S_ s, Q_ q, C_ c, V_ v, uint id, uint source) {
    uint at = light_recordOf(w, source);
    float count = float(plan_word(o, traceplan_photons));
    ulong key = num_hash(num_hash2(id, source) + word64(o, traceplan_seed, 192u) * 0x805f6fabu);
    float3 axis = vec_load(w, at + light_axisAt);
    float3 across = vec_load(w, at + light_uAt);
    float3 along = vec_load(w, at + light_vAt);
    float3 p = vec_add(vec_load(w, at + light_centerAt), vec_add(vec_mul(across, tracephoton_chance(key) - 0.5f), vec_mul(along, tracephoton_chance(key + 1u) - 0.5f)));
    float x = (float(id) + 0.5f) / count;
    float y = (float((id * 0x9e3779b9u + source * 0x21ac7315u & 0xFFFFFFFFu) >> 9u) + 0.5f) / 8388608.0f;
    float cosine = real_of(lamp_word(w, at, light_outerAt));
    float solid = num_tau() * (1.0f - cosine);
    float3 d = axis;
    bool narrow = false;
    if (cosine > 0.0f) {
        float r = sqrt(1.0f - cosine * cosine) / cosine;
        float wide = r;
        float high = r;
        if (real_of(lamp_word(w, at, light_doorUAt)) > 0.0f) {
            wide = num_min(r, real_of(lamp_word(w, at, light_doorUAt)));
        }
        if (real_of(lamp_word(w, at, light_doorVAt)) > 0.0f) {
            high = num_min(r, real_of(lamp_word(w, at, light_doorVAt)));
        }
        if (4.0f * wide * high < solid) {
            narrow = true;
            d = vec_unit(vec_add(axis, vec_add(vec_mul(vec_unit(across), (2.0f * x - 1.0f) * wide), vec_mul(vec_unit(along), (2.0f * y - 1.0f) * high))));
            float k = vec_dot(axis, d);
            solid = 4.0f * wide * high * k * k * k;
        }
    }
    if (!narrow) {
        d = light_about(axis, 1.0f - x * (1.0f - cosine), y);
    }
    float3 flux = vec_mul(light_emitted(w, source, p, d), real_of(lamp_word(w, at, light_areaAt)) * vec_dot(axis, d) * solid / count);
    if (!(tracephoton_peak(flux) > 0.0f)) {
        return;
    }
    float time = tracephoton_chance(key + 3u);
    float3 from = traceskin_off(w, p, axis);
    uint lane = 0u;
    while (lane < 4u) {
        tracephoton_follow(w, t, o, lut, bins, b, s, q, c, v, id, source, key, time, sqrt(solid / count), from, d, flux, lane);
        lane = lane + 1u;
        if ((b[tracephoton_pass] == 0u) && (lane == 1u)) {
            lane = 4u;
        }
    }
}

template <typename W_>
static bool tracephoton_marked(W_ w, uint i) {
    uint at = light_recordOf(w, i);
    return (lamp_word(w, at, light_photonsAt) != 0u) && (lamp_word(w, at, light_kindAt) == 4u);
}

template <typename P_>
static float tracephoton_luma(P_ p, uint at) {
    return trace_lum(real_of(p[at]), real_of(p[at + 1u]), real_of(p[at + 2u]));
}

template <typename FROM_, typename GEO_, typename OUT_>
static void tracephoton_minglePixel(FROM_ from, GEO_ geo, uint wide, uint high, bool down, OUT_ out, uint x, uint y) {
    uint p = (y * wide + x) * 4u;
    for (uint j = 0u; j < 4u; j++) {
        out[p + j] = from[p + j];
    }
    float many = real_of(from[p + 3u]);
    if (many > 0.0f && many < 2.0f) {
        float ya = tracephoton_luma(from, p);
        float z = real_of(geo[p + 3u]);
        float3 n = vec_load(geo, p);
        float3 c = vec_load(from, p);
        float3 delta = float3(0.0f, 0.0f, 0.0f);
        for (uint i = 0u; i < 9u; i++) {
            uint a = x + 12u;
            uint e = y + 12u;
            if (down) {
                e = y + 3u * i;
            } else {
                a = x + 3u * i;
            }
            if (((((i != 4u) && a >= 12u) && a - 12u < wide) && e >= 12u) && e - 12u < high) {
                uint q = ((e - 12u) * wide + a - 12u) * 4u;
                float other = real_of(from[q + 3u]);
                if (other > 0.0f && other < 2.0f) {
                    float3 m = vec_sub(vec_load(geo, q), n);
                    float far = float(i) - 4.0f;
                    float uz = real_of(geo[q + 3u]);
                    float edge = num_abs(uz - z) / num_max(0.0001f, 0.009f * num_min(uz, z)) + 8.0f * vec_dot(m, m);
                    float u = num_clamp01((num_max(many, other) - 0.1f) / 1.9f);
                    float k = 0.18f * tracephoton_exp2(-0.1f * far * far - edge) * (1.0f - u * u * (3.0f - 2.0f * u));
                    float yb = tracephoton_luma(from, q);
                    k = k / num_max(1e-08f, num_max(ya, yb));
                    delta = vec_add(delta, vec_sub(vec_mul(vec_load(from, q), k * ya), vec_mul(c, k * yb)));
                }
            }
        }
        vec_store(out, p, vec_add(c, delta));
    }
}

template <typename T_>
static float tracepick_selector(T_ t, uint id) {
    float before = 0.0f;
    float share = real_of(t[light_tableDome]);
    for (uint i = 0u, i_end = t[light_tablePicked]; i < i_end; i++) {
        float here = real_of(t[t[light_tableList] + i * 2u + 1u]);
        if (t[t[light_tableList] + i * 2u] == id) {
            return share + (1.0f - share) * (before + here) * 0.5f;
        }
        before = here;
    }
    return -1.0f;
}

static float tracepick_fract(float x) {
    return x - num_floor(x);
}

static float tracepick_chance(ulong seed, uint k) {
    return num_unit(num_hash2(seed, k));
}

template <typename P_>
static float tracepick_real(P_ p, uint at) {
    return real_of(p[at]);
}

static float tracepick_peak(float3 c) {
    return num_max(c.x, num_max(c.y, c.z));
}

static float3 tracepick_sum(bsdf_Value f, float gloss) {
    return float3(f.dr + f.sr * gloss, f.dg + f.sg * gloss, f.db + f.sb * gloss);
}

static float tracepick_luma(float3 c) {
    return trace_lum(c.x, c.y, c.z);
}

template <typename S_, typename W_>
static float3 bsdfwide_evalCoat(S_ s, W_ w, float3 dir) {
    float coated = real_of(s[bsdfwide_coat]);
    if ((s[bsdfwide_hair] != 0u) || !(coated > 0.0f) || (real_of(s[bsdfwide_glossPick]) + real_of(s[bsdfwide_coatPick]) == 0.0f)) {
        return bsdfwide_gray(0.0f);
    }
    float3 d = bsdfwide_into(s, bsdfwide_coatFrame, dir);
    if (d.z <= 0.0f) {
        return bsdfwide_gray(0.0f);
    }
    float3 v = vec_load(s, bsdfwide_coatView);
    float3 h = vec_unit(vec_add(v, d));
    float k = real_of(s[bsdfwide_gloss]);
    float3 f = bsdfwide_filmed(w, s[bsdfwide_look], num_clamp01(vec_dot(v, h)), real_of(s[bsdfwide_coatIor]), real_of(s[bsdfwide_film]));
    return vec_mul(vec_scale(f, vec_load(s, bsdfwide_coatBoost)), bsdfwide_density(v, h, k, k) * coated * bsdfwide_smith(d, k, k) * (1.0f - real_of(s[bsdfwide_fuzz]) * real_of(s[bsdfwide_fuzzTerms + 2u])));
}

template <typename P_>
static void tracepick_add(P_ p, uint at, float3 c, float k) {
    float3 x = float3(c.x * k, c.y * k, c.z * k);
    if (!((x.x >= 0.0f && x.y >= 0.0f) && x.z >= 0.0f) || tracepick_peak(x) > 3e+38f) {
        return;
    }
    vec_store(p, at, vec_add(vec_load(p, at), x));
}

template <typename P_, typename W_, typename S_>
far_call static void tracepick_spread(P_ p, uint at, W_ w, S_ s, float3 way, bsdf_Value f, float3 c, float gloss, float k) {
    float3 coat = bsdfwide_evalCoat(s, w, way);
    coat = float3(num_min(coat.x, f.sr), num_min(coat.y, f.sg), num_min(coat.z, f.sb));
    tracepick_add(p, at + tracepick_diffuseAt, vec_scale(c, float3(f.dr, f.dg, f.db)), k);
    tracepick_add(p, at + tracepick_glossAt, vec_scale(c, float3(f.sr - coat.x, f.sg - coat.y, f.sb - coat.z)), k * gloss);
    tracepick_add(p, at + tracepick_coatShareAt, vec_scale(c, coat), k * gloss);
}

template <typename P_>
static void tracepick_put(P_ p, uint at, float x) {
    p[at] = word_of(x);
}

template <typename P_, typename W_, typename T_, typename O_, typename S_, typename R_, typename Q_, typename V_, typename L_>
static void tracepick_lamp(P_ p, uint at, W_ w, T_ t, O_ o, S_ s, R_ r, Q_ q, V_ v, L_ l, ulong seed) {
    uint id = p[at + tracepick_lampAt];
    uint rec = light_recordOf(w, id);
    float select = tracepick_selector(t, id);
    if (select < 0.0f) {
        return;
    }
    float picked = real_of(t[light_tableHead + id]);
    float gloss = real_of(lamp_word(w, rec, light_glossAt));
    bool found = (lamp_word(w, rec, light_maskAt) & worldwide_indirect) != 0u;
    uint n = tracepick_grid * tracepick_grid;
    uint tested = 0u;
    uint open = 0u;
    uint closed = 0u;
    float clear = 0.0f;
    float left = 0.0f;
    for (uint i = 0u, i_end = n; i < i_end; i++) {
        float k = float(i + 1u);
        float a = (float(i % tracepick_grid) + tracepick_fract(tracepick_chance(seed, id * 2u + 1u) + k * 0.7548776662f)) / float(tracepick_grid);
        float b = (float(i / tracepick_grid) + tracepick_fract(tracepick_chance(seed, id * 2u + 2u) + k * 0.5698402909f)) / float(tracepick_grid);
        float3 start = tracepick_leave(s, vec_load(s, bsdfwide_geometric));
        l[light_lastAt] = 0u;
        light_sample(w, t, start, start, float3(0.0f, 0.0f, 0.0f), a, b, select, l);
        float3 d = vec_load(l, light_wayAt);
        if (real_of(l[light_densityAt]) > 0.0f && vec_dot(vec_load(s, bsdfwide_geometric), d) < 0.0f) {
            start = tracepick_leave(s, d);
            light_sample(w, t, start, start, float3(0.0f, 0.0f, 0.0f), a, b, select, l);
            d = vec_load(l, light_wayAt);
        }
        float dense = real_of(l[light_densityAt]) / picked;
        float3 c = vec_load(l, light_lightAt);
        if (!(dense > 0.0f) || !(tracepick_peak(c) > 0.0f)) {
            continue;
        }
        bsdf_Value f = bsdfwide_eval(s, w, d);
        if (!(tracepick_peak(tracepick_sum(f, 1.0f)) > 0.0f)) {
            continue;
        }
        clear = clear + tracepick_luma(vec_scale(tracepick_sum(f, gloss), c)) / dense / float(n);
        float far = real_of(l[light_farAt]);
        if (s[bsdfwide_hair] != 0u) {
            bsdf_Pair e = tracelamp_exit(w, s, start, d, 0.5f, far);
            start = tracelamp_along(start, d, e.a);
            far = far - e.a;
            c = tracelamp_dyed(s, c, e.b);
        }
        traceveil_Veil e = traceveil_through(w, t, o, q, tracestack_size, r, v, start, d, far, 0.5f, lamp_word(w, rec, light_ignoreAt), num_hash2(seed, i));
        float pass = num_clamp01(trace_lum(e.r, e.g, e.b));
        tested = tested + 1u;
        left = left + pass;
        if (pass > 0.0001f) {
            open = open + 1u;
        } else {
            closed = closed + 1u;
        }
        if (pass <= 0.0f) {
            continue;
        }
        k = 1.0f;
        if ((found && (l[light_deltaAt] == 0u)) && !e.skipped) {
            k = trace_balance(float(n) * dense, float(tracepick_ways) * f.pdf);
        }
        tracepick_spread(p, at, w, s, d, f, vec_scale(c, float3(e.r, e.g, e.b)), gloss, k / (dense * float(n)));
    }
    if (tested > 0u && (open == 0u)) {
        p[at + tracepick_flagsAt] = p[at + tracepick_flagsAt] | 2u;
    }
    if (open > 0u && closed > 0u) {
        p[at + tracepick_flagsAt] = p[at + tracepick_flagsAt] | 4u;
    }
    tracepick_put(p, at + tracepick_clearAt, clear);
    if (tested > 0u) {
        tracepick_put(p, at + tracepick_passAt, left / float(tested));
    }
}

template <typename P_>
static uint tracepick_slotOf(P_ p, uint id) {
    for (uint i = 0u, i_end = p[tracepick_listedAt]; i < i_end; i++) {
        if (p[tracepick_head + i * tracepick_span + tracepick_lampAt] == id) {
            return tracepick_head + i * tracepick_span;
        }
    }
    return 0u;
}

template <typename P_, typename W_, typename T_, typename O_, typename LUT_, typename S_, typename R_, typename Q_, typename V_, typename L_>
static void tracepick_paths(P_ p, W_ w, T_ t, O_ o, LUT_ lut, S_ s, R_ r, Q_ q, V_ v, L_ l, float pitch, ulong seed, uint first, uint stop) {
    uint z[bsdfwide_size] = {};
    uint mask = worldwide_asks(w, s[bsdfwide_look]);
    float wide = pitch * real_of(p[tracepick_farAt]);
    for (uint i = first, i_end = stop; i < i_end; i++) {
        float k = float(i + 1u);
        float3 d = bsdfwide_sample(s, tracepick_fract(tracepick_chance(seed, 911u) + k * 0.8191725134f), tracepick_fract(tracepick_chance(seed, 912u) + k * 0.6710436067f), tracepick_fract(tracepick_chance(seed, 913u) + k * 0.5497004779f));
        if (!(vec_dot(d, d) > 1e-12f)) {
            continue;
        }
        d = vec_unit(d);
        bsdf_Value f = bsdfwide_eval(s, w, d);
        if (!(f.pdf > 1e-12f)) {
            continue;
        }
        float each = 1.0f / (float(tracepick_ways) * f.pdf);
        float3 start = tracepick_leave(s, d);
        if (s[bsdfwide_hair] != 0u) {
            start = tracelamp_along(start, d, tracelamp_wall(w, s, start, d, 0.5f, 1e+30f));
        }
        worldcast_Hit h = worldcast_solid(w, start, d, 1e+30f, mask, 0.5f);
        light_Met m = light_nearest(w, t, start, d, h.t, worldwide_indirect);
        if (m.found) {
            uint at = tracepick_slotOf(p, m.light);
            if (at != 0u) {
                uint rec = light_recordOf(w, m.light);
                float dense = light_density(w, t, m.light, start, d, m.t, start, float3(0.0f, 0.0f, 0.0f)) / num_max(1.2e-38f, real_of(t[light_tableHead + m.light]));
                float3 c = light_emitted(w, m.light, vec_add(start, vec_mul(d, m.t)), vec_mul(d, -1.0f));
                tracepick_spread(p, at, w, s, d, f, c, real_of(lamp_word(w, rec, light_glossAt)), each * trace_balance(float(tracepick_ways) * f.pdf, float(tracepick_grid * tracepick_grid) * dense));
            }
            continue;
        }
        if (!h.found) {
            float3 c = vec_load(o, traceplan_sky);
            c = vec_add(c, vec_mul(vec_load(o, traceplan_zenith), num_pow(num_clamp01(d.y), real_of(plan_word(o, traceplan_skyPower)))));
            if (scene_word(w, 24u) != 0u) {
                light_Glow e = lightdome_look(w, 1.0f, d);
                c = vec_add(c, vec_mul(float3(e.r, e.g, e.b), trace_balance(float(tracepick_ways) * f.pdf, float(tracepick_skyRays) * e.density)));
            }
            tracepick_add(p, tracepick_skyDiffuseAt, vec_scale(c, float3(f.dr, f.dg, f.db)), each);
            tracepick_add(p, tracepick_skyGlossAt, vec_scale(c, float3(f.sr, f.sg, f.sb)), each);
            for (uint j = 0u, j_end = t[light_tableSunCount]; j < j_end; j++) {
                light_Glow e = light_disk(w, t, j, d);
                uint id = t[t[light_tableSuns] + j];
                uint at = tracepick_slotOf(p, id);
                if ((at == 0u) || !(e.r + e.g + e.b > 0.0f)) {
                    continue;
                }
                float dense = e.density / num_max(1.2e-38f, real_of(t[light_tableHead + id]));
                tracepick_spread(p, at, w, s, d, f, float3(e.r, e.g, e.b), 1.0f, each * trace_balance(float(tracepick_ways) * f.pdf, float(tracepick_grid * tracepick_grid) * dense));
            }
            continue;
        }
        float3 a = tracesurface_across(d);
        vec_store(v, tracesurface_right, a);
        vec_store(v, tracesurface_up, vec_cross(d, a));
        vec_store(v, tracesurface_forward, d);
        float size = wide + h.t * num_max(0.01f, real_of(s[bsdfwide_rough]));
        tracepick_put(v, tracesurface_pixel, size);
        tracepick_put(v, tracesurface_mapPixel, size);
        tracesurface_read(z, w, h, start, d, 0.5f, v, false);
        float3 glow = vec_load(z, bsdfwide_emission);
        float3 c = tracepick_sum(f, 1.0f);
        uint duty = w[scene_word(w, 14u) + h.object * worldwide_objectSize + worldwide_objectDuty];
        if (((duty & worldwide_isCard) != 0u) && tracepick_peak(glow) > 0.0f) {
            float3 dull = float3(f.dr, f.dg, f.db);
            if ((duty & worldwide_isGlossOnly) != 0u) {
                dull = float3(0.0f, 0.0f, 0.0f);
            }
            c = vec_add(dull, vec_mul(float3(f.sr, f.sg, f.sb), tracepath_shown(w, h.object)));
            if (!tracepath_averted(w, h.object, duty, d, 0.5f)) {
                tracepick_add(p, tracepick_othersAt, vec_scale(c, glow), each);
            }
            continue;
        }
        tracepick_add(p, tracepick_othersAt, vec_scale(c, glow), each);
        if (tracestack_solid(w, worldcast_lookOf(w, h)) || ((scene_word(w, 18u) == 0u) && (scene_word(w, 24u) == 0u))) {
            continue;
        }
        bsdfwide_setup(z, lut, w, vec_mul(d, -1.0f));
        k = tracelamp_offer(w, t, z, l, tracelamp_room, tracepick_chance(seed, 2000u + i * 3u), tracepick_chance(seed, 2001u + i * 3u), tracepick_chance(seed, 2002u + i * 3u), true);
        if (!(k > 0.0f)) {
            continue;
        }
        if (tracelamp_connect(w, t, o, z, r, q, v, l, tracelamp_room, 0.5f, num_hash2(seed, 3000u + i), 1.0f)) {
            uint at = tracelamp_room;
            float3 got = vec_scale(vec_load(l, at + tracelamp_lightAt), vec_add(vec_load(l, at + tracelamp_diffuseAt), vec_load(l, at + tracelamp_glossyAt)));
            tracepick_add(p, tracepick_othersAt, vec_scale(c, got), each);
        }
    }
}

template <typename P_, typename W_, typename T_, typename O_, typename S_, typename R_, typename Q_, typename V_, typename L_>
static void tracepick_sky(P_ p, W_ w, T_ t, O_ o, S_ s, R_ r, Q_ q, V_ v, L_ l, ulong seed) {
    for (uint i = 0u; i < tracepick_skyRays; i++) {
        float k = float(i + 1u);
        lightdome_sample(w, 1.0f, tracepick_fract(tracepick_chance(seed, 901u) + k * 0.7548776662f), tracepick_fract(tracepick_chance(seed, 902u) + k * 0.5698402909f), l);
        float3 d = vec_load(l, light_wayAt);
        float3 c = vec_load(l, light_lightAt);
        float dense = real_of(l[light_densityAt]);
        if (!(dense > 0.0f) || !(tracepick_peak(c) > 0.0f)) {
            continue;
        }
        bsdf_Value f = bsdfwide_eval(s, w, d);
        if (!(tracepick_peak(tracepick_sum(f, 1.0f)) > 0.0f)) {
            continue;
        }
        float3 start = tracepick_leave(s, d);
        if (s[bsdfwide_hair] != 0u) {
            start = tracelamp_along(start, d, tracelamp_wall(w, s, start, d, 0.5f, 1e+30f));
        }
        traceveil_Veil e = traceveil_through(w, t, o, q, tracestack_size, r, v, start, d, 1e+30f, 0.5f, 0u, num_hash2(seed, 1000u + i));
        k = trace_balance(float(tracepick_skyRays) * dense, float(tracepick_ways) * f.pdf) / (dense * float(tracepick_skyRays));
        c = vec_scale(c, float3(e.r, e.g, e.b));
        tracepick_add(p, tracepick_skyDiffuseAt, vec_scale(c, float3(f.dr, f.dg, f.db)), k);
        tracepick_add(p, tracepick_skyGlossAt, vec_scale(c, float3(f.sr, f.sg, f.sb)), k);
    }
}

template <typename W_, typename T_, typename O_>
static float3 traceprobe_background(W_ w, T_ t, O_ o, float3 d) {
    float3 c = vec_add(vec_load(o, traceplan_sky), vec_mul(vec_load(o, traceplan_zenith), num_pow(num_clamp01(d.y), real_of(plan_word(o, traceplan_skyPower)))));
    if (scene_word(w, 24u) != 0u) {
        light_Glow e = lightdome_look(w, real_of(t[light_tableDome]), d);
        c = vec_add(c, float3(e.r, e.g, e.b));
    }
    return c;
}

static float traceprobe_peak(float3 c) {
    return num_max(c.x, num_max(c.y, c.z));
}

template <typename W_, typename T_, typename O_, typename LUT_, typename BEFORE_, typename S_, typename R_, typename Q_, typename V_, typename L_>
static float3 traceprobe_received(W_ w, T_ t, O_ o, LUT_ lut, BEFORE_ before, uint turn, S_ s, R_ r, Q_ q, V_ v, L_ l, worldcast_Hit h, float3 a, float3 d, traceprobe_Ray k) {
    if (!h.found) {
        return traceprobe_background(w, t, o, d);
    }
    uint look = worldcast_lookOf(w, h);
    if (real_of(look_word(w, look, material_ior)) > 1.0f || (look_word(w, look, material_volume) != 0u)) {
        return traceprobe_gray(0.0f);
    }
    float3 e = vec_load(w, look + material_emission);
    if ((look_word(w, look, material_emissiveMap) == 0u) && traceprobe_peak(e) > 0.0f) {
        return e;
    }
    float3 x = tracesurface_across(d);
    vec_store(v, tracesurface_right, x);
    vec_store(v, tracesurface_up, vec_cross(d, x));
    vec_store(v, tracesurface_forward, d);
    v[tracesurface_pixel] = word_of(0.125f * h.t);
    v[tracesurface_mapPixel] = v[tracesurface_pixel];
    tracesurface_read(s, w, h, a, d, k.time, v, false);
    if (s[bsdfwide_hair] != 0u) {
        return traceprobe_gray(0.0f);
    }
    bsdfwide_setup(s, lut, w, vec_mul(d, -1.0f));
    float3 c = vec_load(s, bsdfwide_emission);
    float3 kd = traceprobe_albedo(s);
    if (scene_word(w, 18u) > 0u) {
        vec_store(s, bsdfwide_kd, kd);
        vec_store(s, bsdfwide_under, traceprobe_gray(1.0f));
        s[bsdfwide_glossPick] = 0u;
        s[bsdfwide_coatPick] = 0u;
        s[bsdfwide_coat] = 0u;
        s[bsdfwide_fuzz] = 0u;
        s[bsdfwide_fuzzPick] = 0u;
        float dome = real_of(t[light_tableDome]);
        float select = dome + (1.0f - dome) * num_unit(num_hash(k.seed + 3u));
        if (tracelamp_offer(w, t, s, l, tracelamp_room, num_unit(num_hash(k.seed + 1u)), num_unit(num_hash(k.seed + 2u)), select, true) > 0.0f) {
            if (tracelamp_connect(w, t, o, s, r, q, v, l, tracelamp_room, k.time, k.seed + 331u, 1.0f - dome)) {
                float3 f = vec_load(l, tracelamp_room + tracelamp_diffuseAt);
                c = vec_add(c, vec_scale(vec_load(l, tracelamp_room + tracelamp_lightAt), f));
            }
        }
    }
    if (turn > 0u) {
        c = vec_add(c, vec_scale(kd, traceprobe_indirect(before, 0u, o, vec_load(s, bsdfwide_point), vec_load(s, bsdfwide_frame + 6u), real_of(s[bsdfwide_through]))));
    }
    return c;
}

template <typename W_, typename T_, typename O_, typename LUT_, typename BEFORE_, typename S_, typename R_, typename Q_, typename V_, typename L_, typename MASS_, typename PART_>
static void traceprobe_cell(W_ w, T_ t, O_ o, LUT_ lut, BEFORE_ before, uint turn, S_ s, R_ r, Q_ q, V_ v, L_ l, MASS_ mass, PART_ part, uint index, uint to) {
    uint wide = plan_word(o, traceplan_probeCells);
    uint high = o[traceplan_probeCells + 1u];
    float step = real_of(plan_word(o, traceplan_probeStep));
    float3 a = vec_add(vec_load(o, traceplan_probeAt), vec_mul(float3(float(index % wide), float(index / wide % high), float(index / (wide * high))), step));
    for (uint j = 0u; j < 6u; j++) {
        mass[j] = 0u;
    }
    float shift = num_unit(num_hash(index));
    for (uint j = 0u; j < 64u; j++) {
        float y = (float(j) + 0.5f) / 32.0f - 1.0f;
        float x = 0.618033989f * float(j) + shift;
        bsdf_Pair b = bsdf_disk(x - num_floor(x), 1.0f - y * y);
        float3 d = float3(b.a, y, b.b);
        ulong seed = num_hash(64u * index + j);
        traceprobe_Ray k = traceprobe_Ray{seed, num_unit(num_hash(seed))};
        worldcast_Hit h = worldcast_solid(w, a, d, 1e+30f, worldwide_indirect, k.time);
        float far = 1e+30f;
        if (h.found) {
            far = h.t;
        }
        float3 c = traceprobe_received(w, t, o, lut, before, turn, s, r, q, v, l, h, a, d, k);
        if (traceprobe_peak(c) > 0.0f && traceair_hazy(o)) {
            c = vec_mul(c, traceair_left(o, a, d, far, seed + 61u));
        }
        far = num_min(far, 2.5f * step);
        for (uint m = 0u; m < 3u; m++) {
            uint side = traceprobe_sideOf(d, m);
            float u = num_abs(traceprobe_axis(d, m));
            uint f = to + side * traceprobe_face;
            vec_store(part, f, vec_add(vec_load(part, f), vec_mul(c, u)));
            part[f + 3u] = word_of(real_of(part[f + 3u]) + u * far);
            part[to + traceprobe_squares + side] = word_of(real_of(part[to + traceprobe_squares + side]) + u * far * far);
            mass[side] = word_of(real_of(mass[side]) + u);
        }
    }
    for (uint j = 0u; j < 6u; j++) {
        float u = 1.0f / real_of(mass[j]);
        for (uint m = 0u; m < 4u; m++) {
            part[to + j * traceprobe_face + m] = word_of(real_of(part[to + j * traceprobe_face + m]) * u);
        }
        part[to + traceprobe_squares + j] = word_of(real_of(part[to + traceprobe_squares + j]) * u);
    }
}

template <typename W_>
static bool tracereservoir_skips(W_ w, uint look) {
    if (real_of(look_word(w, look, material_ior)) > 1.0f || (look_word(w, look, material_volume) != 0u) || (look_word(w, look, material_holdout) != 0u)) {
        return true;
    }
    float3 e = vec_load(w, look + material_emission);
    return (look_word(w, look, material_emissiveMap) == 0u) && num_max(e.x, num_max(e.y, e.z)) > 0.0f;
}

template <typename V_, typename C_>
static void tracereservoir_view(V_ v, C_ c, float3 d, float wide) {
    for (uint i = 0u; i < 3u; i++) {
        v[tracesurface_right + i] = c[tracelens_right + i];
        v[tracesurface_up + i] = c[tracelens_up + i];
        v[tracesurface_forward + i] = c[tracelens_forward + i];
    }
    v[tracesurface_pixel] = word_of(wide);
    v[tracesurface_mapPixel] = word_of(wide);
}

static uint tracereservoir_low32(ulong x) {
    return uint(x & 0xFFFFFFFFu);
}

template <typename W_, typename T_, typename O_, typename LUT_, typename V_, typename S_, typename L_, typename C_, typename PART_>
static void tracereservoir_pixelSeed(W_ w, T_ t, O_ o, LUT_ lut, V_ v, S_ s, L_ l, C_ c, PART_ part, uint to, uint x, uint y, uint fields) {
    uint many = plan_word(o, traceplan_candidates);
    uint wide = plan_word(o, traceplan_width);
    uint high = plan_word(o, traceplan_height);
    uint pixel = y * wide + x;
    tracelens_Shot r = tracelens_ray(o, c, float(x) + 0.5f, float(y) + 0.5f, 0.5f, 0.0f, 0.0f);
    float3 p = float3(r.ox, r.oy, r.oz);
    float3 d = float3(r.dx, r.dy, r.dz);
    worldcast_Hit h = worldcast_solid(w, p, d, 1e+30f, worldwide_primary, 0.5f);
    if (h.found) {
        if (!tracereservoir_skips(w, worldcast_lookOf(w, h))) {
            tracereservoir_view(v, c, d, 2.0f * h.t * real_of(c[tracelens_slope]) / float(high));
            tracesurface_read(s, w, h, p, d, 0.5f, v, true);
            bsdfwide_setup(s, lut, w, vec_mul(d, -1.0f));
            float k = traceprobe_weight(o, t, vec_load(s, bsdfwide_point), vec_load(s, bsdfwide_frame + 6u));
            s[bsdfwide_cached] = word_of(k);
            if (k > 0.0f && real_of(s[bsdfwide_glossPick]) > 0.0f) {
                s[bsdfwide_glossPick] = word_of(num_mix(real_of(s[bsdfwide_glossPick]), 1.0f - real_of(s[bsdfwide_coatPick]), k));
            }
            for (uint j = 0u; j < 3u; j++) {
                part[to + j] = s[bsdfwide_frame + 6u + j];
            }
            part[to + 3u] = word_of(h.t);
            part[to + 4u] = tracereservoir_support(s);
            ulong salt = word64(o, traceplan_seed, 192u) * 0x9e3779b9u + pixel + 0x87e15badu;
            for (uint f = 0u, f_end = fields; f < f_end; f++) {
                ulong seed = num_hash(salt);
                salt = salt + 0xb84615cbu;
                float sum = 0.0f;
                float kept = 1.0f;
                for (uint j = 0u, j_end = many; j < j_end; j++) {
                    ulong key = seed + 4u * j;
                    uint a = tracereservoir_low32(num_hash(key));
                    uint b = tracereservoir_low32(num_hash(key + 1u));
                    float e = (float(j) + num_unit(num_hash(key + 2u))) / float(many);
                    k = tracelamp_offer(w, t, s, l, tracelamp_room, float(a) * tracereservoir_step, float(b) * tracereservoir_step, e, plan_word(o, traceplan_bounces) == 1u);
                    k = num_min(1e+30f, num_max(1e-14f, k));
                    sum = sum + k;
                    if ((j == 0u) || num_unit(num_hash(key + 3u)) * sum < k) {
                        part[to + tracereservoir_about + f * tracereservoir_each] = a;
                        part[to + tracereservoir_about + f * tracereservoir_each + 3u] = b;
                        part[to + tracereservoir_about + f * tracereservoir_each + 1u] = word_of(e);
                        kept = k;
                    }
                }
                part[to + tracereservoir_about + f * tracereservoir_each + 2u] = word_of(sum / (float(many) * kept));
            }
        }
    }
}

template <typename O_, typename C_>
static tracelens_Shot traceshaft_axis(O_ o, C_ c, float x, float y) {
    return tracelens_ray(o, c, x, y, 0.5f, 0.0f, 0.0f);
}

template <typename O_>
static float traceshaft_real(O_ o, uint at) {
    return real_of(o[at]);
}

template <typename W_, typename O_>
static float traceshaft_reach(W_ w, O_ o, float3 p, float3 d) {
    float far = real_of(plan_word(o, traceplan_airDistance));
    worldcast_Hit h = worldcast_solid(w, p, d, far, worldwide_primary, 0.5f);
    if (h.found) {
        return h.t;
    }
    return far;
}

static float traceshaft_sq(float x) {
    return x * x;
}

template <typename W_>
static traceair_Chord traceshaft_cone(W_ w, uint at, float3 p, float3 d, traceair_Chord c) {
    traceair_Chord none = traceair_Chord{0.0f, 0.0f};
    float outer = real_of(lamp_word(w, at, light_outerAt));
    bool spot = lamp_word(w, at, light_kindAt) == 4u;
    if (!spot && ((lamp_word(w, at, light_kindAt) != 6u) || outer < 0.0f)) {
        return c;
    }
    if (outer > 0.99999f) {
        return c;
    }
    float wide = 0.0f;
    if (spot) {
        wide = 0.5005f * (real_of(lamp_word(w, at, light_wideAt)) + real_of(lamp_word(w, at, light_highAt)));
    }
    float k = num_max(0.0f, outer - 0.0001f);
    float3 axis = vec_load(w, at + light_axisAt);
    float3 from = vec_sub(p, vec_load(w, at + light_centerAt));
    float t0 = c.start;
    float t1 = c.end;
    float high = vec_dot(from, axis);
    float fall = vec_dot(d, axis);
    if (num_abs(fall) < 1e-09f) {
        if (high < 0.0f) {
            return none;
        }
    } else if (fall > 0.0f) {
        t0 = num_max(t0, 0.0f - high / fall);
    } else {
        t1 = num_min(t1, 0.0f - high / fall);
    }
    if (t1 <= t0) {
        return none;
    }
    if (k <= 0.0f) {
        return traceair_Chord{t0, t1};
    }
    float3 q = vec_add(vec_add(from, vec_mul(d, t0)), vec_mul(axis, wide * k / sqrt(num_max(1e-08f, 1.0f - k * k))));
    float low = 0.0f;
    float top = t1 - t0;
    float b0 = vec_dot(q, axis);
    float a = fall * fall - k * k;
    float b = b0 * fall - k * k * vec_dot(q, d);
    float e = b0 * b0 - k * k * vec_dot(q, q);
    if (num_abs(a) < 1e-07f) {
        if (num_abs(b) < 1e-09f) {
            if (e < 0.0f) {
                return none;
            }
        } else if (b > 0.0f) {
            low = num_max(low, 0.0f - e / (2.0f * b));
        } else {
            top = num_min(top, 0.0f - e / (2.0f * b));
        }
    } else {
        float s = b * b - a * e;
        if (a < 0.0f) {
            if (s <= 0.0f) {
                return none;
            }
            float r = sqrt(s);
            low = num_max(low, (r - b) / a);
            top = num_min(top, (0.0f - b - r) / a);
        } else if (s > 0.0f) {
            float r = sqrt(s);
            if (fall > 0.0f) {
                low = num_max(low, (r - b) / a);
            } else {
                top = num_min(top, (0.0f - b - r) / a);
            }
        }
    }
    if (top <= low) {
        return none;
    }
    return traceair_Chord{t0 + low, t0 + top};
}

static float traceshaft_fract(float x) {
    return x - num_floor(x);
}

static float3 light_poleFor(float3 z) {
    if (num_abs(z.y) > 0.999f) {
        return float3(0.0f, 0.0f, 1.0f);
    }
    return float3(0.0f, 1.0f, 0.0f);
}

static float3 traceshaft_cap(float3 axis, float least, float x, float y) {
    float z = 1.0f - x * (1.0f - least);
    bsdf_Pair r = bsdf_disk(y, num_max(0.0f, 1.0f - z * z));
    float3 side = vec_unit(vec_cross(axis, light_poleFor(axis)));
    return vec_add(vec_mul(axis, z), vec_add(vec_mul(side, r.a), vec_mul(vec_cross(axis, side), r.b)));
}

template <typename W_>
static bool tracemist_any(W_ w) {
    return scene_word(w, 26u) > 0u;
}

template <typename W_>
static trace_Pair tracemist_column(W_ w, uint at, float3 o, float3 d, float far, float time, float phase) {
    return tracemist_chord(w, at, o, d, far, time, phase, 0u);
}

template <typename W_>
static float3 tracemist_left(W_ w, float3 o, float3 d, float far, float time, float phase) {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    for (uint j = 0u, j_end = scene_word(w, 26u); j < j_end; j++) {
        uint at = scene_word(w, 25u) + j * worldwide_mistSize;
        trace_Pair c = tracemist_column(w, at, o, d, far, time, tracemist_phaseOf(phase, j));
        x = x + real_of(w[at + tracemist_extinction]) * c.a;
        y = y + real_of(w[at + tracemist_extinction + 1u]) * c.a;
        z = z + real_of(w[at + tracemist_extinction + 2u]) * c.a;
    }
    return float3(num_exp(0.0f - x), num_exp(0.0f - y), num_exp(0.0f - z));
}

static float traceshaft_hg(float mu, float g) {
    float a = num_max(1e-10f, 1.0f + g * g - 2.0f * g * num_clamp(mu, -1.0f, 1.0f));
    return (1.0f - g * g) / (4.0f * num_pi() * a * sqrt(a));
}

template <typename O_>
static float traceshaft_phase(O_ o, float mu) {
    float k = traceshaft_hg(mu, real_of(plan_word(o, traceplan_airG)));
    if (real_of(plan_word(o, traceplan_airLobe)) > 0.0f) {
        k = num_mix(k, traceshaft_hg(mu, real_of(plan_word(o, traceplan_airLobeG))), real_of(plan_word(o, traceplan_airLobe)));
    }
    return k;
}

template <typename W_, typename T_, typename O_, typename Q_, typename S_, typename VIEW_>
far_call static float3 traceshaft_gather(W_ w, T_ t, O_ o, Q_ q, S_ s, VIEW_ view, float3 p, float3 d, traceair_Chord c, ulong seed) {
    uint n = plan_word(o, traceplan_airSteps);
    float3 sum = float3(0.0f, 0.0f, 0.0f);
    float shift = num_unit(num_hash(seed));
    bool even = plan_word(o, traceplan_airEquiangular) == 0u;
    float most = real_of(plan_word(o, traceplan_airLimit));
    for (uint j = 0u, j_end = scene_word(w, 18u); j < j_end; j++) {
        uint at = light_recordOf(w, j);
        uint kind = lamp_word(w, at, light_kindAt);
        float share = real_of(lamp_word(w, at, light_scatterAt));
        if ((share > 0.0f && (kind != 2u)) && (kind != 0u)) {
            bool sun = kind == 5u;
            bool point = kind == 6u;
            traceair_Chord span = c;
            if (!even) {
                span = traceshaft_cone(w, at, p, d, c);
            }
            if (span.end > span.start) {
                float3 center = vec_load(w, at + light_centerAt);
                float3 to = vec_sub(center, p);
                float mid = vec_dot(d, to);
                float area = real_of(lamp_word(w, at, light_areaAt));
                float radius = 0.35f * sqrt(num_max(0.0f, area));
                if (point) {
                    radius = sqrt(num_max(0.0f, real_of(lamp_word(w, at, light_softAt))));
                }
                float near = num_max(vec_length(vec_sub(to, vec_mul(d, mid))), num_max(0.001f, radius));
                float first = num_atan((span.start - mid) / near);
                float arc = num_atan((span.end - mid) / near) - first;
                ulong key = num_hash2(seed, j * 13u);
                float bx = (float(uint(key & 65535u)) + 0.5f) / 65536.0f;
                float by = (float(uint((key >> 16u) & 65535u)) + 0.5f) / 65536.0f;
                for (uint k = 0u, k_end = n; k < k_end; k++) {
                    float u = (float(k) + traceshaft_fract(shift + 0.618033989f * float(k) + 0.381966f * float(j))) / float(n);
                    float jac = span.end - span.start;
                    float a = span.start + jac * u;
                    if ((!even && !sun) && arc > 1e-06f) {
                        float e = num_tan(first + u * arc);
                        a = num_clamp(mid + near * e, span.start, span.end);
                        jac = arc * near * (1.0f + e * e);
                    }
                    float3 here = vec_add(p, vec_mul(d, a));
                    float x = traceshaft_fract(bx + 0.754877666f * float(k));
                    float y = traceshaft_fract(by + 0.569840296f * float(k));
                    float3 way = float3(0.0f, 0.0f, 0.0f);
                    float3 flux = way;
                    float far = 1e+30f;
                    if (sun) {
                        float disk = real_of(lamp_word(w, at, light_innerAt));
                        way = traceshaft_cap(vec_mul(vec_load(w, at + light_axisAt), -1.0f), disk, x, y);
                        flux = vec_mul(vec_load(w, at + light_powerAt), 2.0f / (1.0f + disk));
                    } else {
                        float3 spot = center;
                        if (!point) {
                            spot = vec_add(center, vec_add(vec_mul(vec_load(w, at + light_uAt), x - 0.5f), vec_mul(vec_load(w, at + light_vAt), y - 0.5f)));
                        }
                        float3 delta = vec_sub(spot, here);
                        far = vec_length(delta);
                        if (far >= 1e-08f) {
                            way = vec_mul(delta, 1.0f / far);
                            float3 back = vec_mul(way, -1.0f);
                            if (point) {
                                flux = light_pointFlux(w, at, back, far * far);
                            } else {
                                flux = light_emitted(w, j, spot, back);
                                flux = vec_mul(flux, num_min(num_tau(), num_abs(vec_dot(vec_load(w, at + light_axisAt), way)) * area / (far * far)));
                            }
                        }
                    }
                    if (num_max(flux.x, num_max(flux.y, flux.z)) > 0.0f) {
                        ulong salt = num_hash2(key, k);
                        traceveil_Veil v = traceveil_through(w, t, o, q, tracestack_size, s, view, here, way, far, 0.5f, lamp_word(w, at, light_ignoreAt), salt);
                        flux = float3(flux.x * v.r, flux.y * v.g, flux.z * v.b);
                        if (num_max(flux.x, num_max(flux.y, flux.z)) > 0.0f) {
                            if (tracemist_any(w)) {
                                flux = vec_scale(flux, tracemist_left(w, p, d, a, 0.5f, num_unit(num_hash2(salt, 0x51A7u))));
                            }
                            float mass = real_of(plan_word(o, traceplan_airScatter)) * traceair_density(o, here) * traceair_left(o, p, d, a, num_hash2(salt, 1u)) * jac / float(n);
                            mass = mass * traceair_left(o, here, way, far, num_hash2(salt, 2u)) * share * traceshaft_phase(o, vec_dot(way, d));
                            flux = vec_mul(flux, mass);
                            if (most > 0.0f) {
                                float e = num_max(flux.x, num_max(flux.y, flux.z)) * float(n);
                                if (e > most) {
                                    flux = vec_mul(flux, most / e);
                                }
                            }
                            sum = vec_add(sum, flux);
                        }
                    }
                }
            }
        }
    }
    return sum;
}

template <typename W_, typename T_, typename O_, typename HALF_, typename Q_, typename S_, typename VIEW_, typename C_>
static float3 traceshaft_blend(W_ w, T_ t, O_ o, HALF_ half_, Q_ q, S_ s, VIEW_ view, C_ c, uint x, uint y) {
    uint hw = (plan_word(o, traceplan_width) + 1u) / 2u;
    uint hh = (plan_word(o, traceplan_height) + 1u) / 2u;
    if (plan_word(o, traceplan_airBilateral) == 0u) {
        return vec_load(half_, (y / 2u * hw + x / 2u) * 4u);
    }
    tracelens_Shot r = traceshaft_axis(o, c, float(x) + 0.5f, float(y) + 0.5f);
    float3 p = float3(r.ox, r.oy, r.oz);
    float3 d = float3(r.dx, r.dy, r.dz);
    float far = traceshaft_reach(w, o, p, d);
    float range = num_max(0.001f, 0.035f * far);
    float3 sum = float3(0.0f, 0.0f, 0.0f);
    float mass = 0.0f;
    for (uint j = 0u; j < 5u; j++) {
        for (uint i = 0u; i < 5u; i++) {
            uint a = x / 2u + i;
            uint b = y / 2u + j;
            if (((a >= 2u && b >= 2u) && a < hw + 2u) && b < hh + 2u) {
                uint at = ((b - 2u) * hw + a - 2u) * 4u;
                float k = num_exp(-0.6931471805599453f * (0.44f * (traceshaft_sq(float(a) - 2.0f - 0.5f * float(x)) + traceshaft_sq(float(b) - 2.0f - 0.5f * float(y))) + traceshaft_sq((far - real_of(half_[at + 3u])) / range)));
                sum = vec_add(sum, vec_mul(vec_load(half_, at), k));
                mass = mass + k;
            }
        }
    }
    if (mass > 1e-07f) {
        return vec_mul(sum, 1.0f / mass);
    }
    traceair_Chord span = traceair_chord(o, p, d, far);
    if (span.start < span.end) {
        return traceshaft_gather(w, t, o, q, s, view, p, d, span, num_hash2(word64(o, traceplan_seed, 192u) ^ 0x5Du, y * plan_word(o, traceplan_width) + x));
    }
    return float3(0.0f, 0.0f, 0.0f);
}

template <typename W_, typename T_, typename O_, typename Q_, typename S_, typename VIEW_, typename C_, typename PART_>
static void traceshaft_shaftPixel(W_ w, T_ t, O_ o, Q_ q, S_ s, VIEW_ view, C_ c, PART_ part, uint at, uint x, uint y) {
    tracelens_Shot r = traceshaft_axis(o, c, float(x) * 2.0f + 0.5f, float(y) * 2.0f + 0.5f);
    float3 p = float3(r.ox, r.oy, r.oz);
    float3 d = float3(r.dx, r.dy, r.dz);
    float far = traceshaft_reach(w, o, p, d);
    traceair_Chord span = traceair_chord(o, p, d, far);
    if (span.start < span.end) {
        vec_store(part, at, traceshaft_gather(w, t, o, q, s, view, p, d, span, num_hash2(word64(o, traceplan_seed, 192u), y * ((plan_word(o, traceplan_width) + 1u) / 2u) + x)));
    }
    part[at + 3u] = word_of(far);
}

static float worldcast_roots(float3 f, float3 d, float radius, float limit) {
    float a = vec_dot(d, d);
    if (a <= 0.0f) {
        return -1.0f;
    }
    float b = 0.0f - vec_dot(f, d);
    float k = b / a;
    float3 q = float3(f.x + d.x * k, f.y + d.y * k, f.z + d.z * k);
    float disc = radius * radius - vec_dot(q, q);
    if (disc < 0.0f) {
        return -1.0f;
    }
    float s = sqrt(a * disc);
    if (b < 0.0f) {
        s = 0.0f - s;
    }
    float e = b + s;
    float near = -1.0f;
    float far = -1.0f;
    if (e == 0.0f) {
        far = sqrt(disc / a);
        near = 0.0f - far;
    } else {
        near = (vec_dot(f, f) - radius * radius) / e;
        far = e / a;
        if (near > far) {
            k = near;
            near = far;
            far = k;
        }
    }
    if (near > 1e-06f && near < limit) {
        return near;
    }
    if (far > 1e-06f && far < limit) {
        return far;
    }
    return -1.0f;
}

template <typename W_>
static float worldcast_ballHit(W_ w, uint p, float3 o, float3 d, float limit, float time) {
    float k = time - 0.5f;
    float3 f = float3(o.x - real_of(w[p]) - real_of(w[p + 5u]) * k, o.y - real_of(w[p + 1u]) - real_of(w[p + 6u]) * k, o.z - real_of(w[p + 2u]) - real_of(w[p + 7u]) * k);
    float radius = real_of(w[p + 3u]);
    float stretch = real_of(w[p + 8u]);
    if (stretch == 1.0f) {
        return worldcast_roots(f, d, radius, limit);
    }
    float3 axis = vec_load(w, p + 9u);
    float s = 1.0f / stretch - 1.0f;
    return worldcast_roots(vec_add(f, vec_mul(axis, s * vec_dot(f, axis))), vec_add(d, vec_mul(axis, s * vec_dot(d, axis))), radius, limit);
}

template <typename W_>
static bool worldcast_covered(W_ w, uint look, uint triangle, float u, float v, float3 o, float3 d) {
    uint m = scene_word(w, 4u) + look * scene_word(w, 10u);
    uint map = look_word(w, m, material_alphaMap);
    if (map == 0u) {
        return true;
    }
    if (scene_word(w, 9u) == 0u) {
        return true;
    }
    uint e = scene_word(w, 9u) + triangle * scene_word(w, 16u);
    float a = 1.0f - u - v;
    float s = real_of(w[e]) * a + real_of(w[e + 2u]) * u + real_of(w[e + 4u]) * v;
    float t = real_of(w[e + 1u]) * a + real_of(w[e + 3u]) * u + real_of(w[e + 5u]) * v;
    float k = real_of(look_word(w, m, material_uvScale));
    float alpha = num_clamp01(worldcast_mapRed(w, map, s * k, t * k));
    if ((w[e + worldwide_extraBits] & worldwide_hasVertexAlpha) != 0u) {
        uint at = e + worldwide_extraAlpha;
        alpha = alpha * (a * real_of(w[at]) + u * real_of(w[at + 1u]) + v * real_of(w[at + 2u]));
    }
    float cutoff = real_of(look_word(w, m, material_alphaCutoff));
    if (cutoff > 0.0f) {
        return alpha >= cutoff;
    }
    return alpha > worldcast_chance(o, d, triangle);
}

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
