// The path tracer of packages/trace and the surface of packages/bsdf in single
// precision, on Metal's ray tracing acceleration structures. Every pixel draws
// the same sample points as the CPU, so both make the same picture and share
// their noise. gpu_trace.m puts trace_abi.h in front of this file.
#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace raytracing;

typedef const device TraceMaterial *Materials;
typedef const device TraceLight *Lights;

static float3 vec3(const device float *p) { return float3(p[0], p[1], p[2]); }
static float3 vec3(constant float *p) { return float3(p[0], p[1], p[2]); }
static float peak(float3 c) { return max(c.x, max(c.y, c.z)); }
static float3 light_range(float3 c) {
    float top = peak(c);
    return clamp(top > 65000.f ? c * (65000.f / top) : c, 0.f, 65000.f);
}
static float lum(float3 c) { return dot(c, float3(0.2126f, 0.7152f, 0.0722f)); }
static float3 unit(float3 v) {
    float n = length(v);
    return n > 0.f ? v / n : float3(0.f);
}

// ---- Sampling, as in packages/num and packages/trace ----

static ulong hash(ulong x) {
    ulong z = x + 0x9E3779B97F4A7C15ul;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ul;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBul;
    return z ^ (z >> 31);
}

static ulong hash2(ulong a, ulong b) { return hash(hash(a) ^ b); }

// A uniform number below one. Rounding to single precision could reach it.
static float below(float x) { return min(x, 0x1.fffffep-1f); }

static uint scramble(uint n, uint seed) {
    uint x = n ^ (n * 0x3D20ADEAu);
    x += seed;
    x *= (seed >> 16) | 1u;
    x ^= x * 0x05526C56u;
    x ^= x * 0x53A22864u;
    return x;
}

static float2 draw(const device ushort *digits, ulong key, uint sample, uint dim) {
    if (dim + 1 >= TRACE_AXES) {
        ulong h = hash2(key + sample, dim);
        ulong g = hash(h);
        return float2(below(float(uint(h >> 32)) * 0x1p-32f), below(float(uint(g >> 32)) * 0x1p-32f));
    }
    ulong h = hash((key + (sample >> 10)) ^ dim);
    uint at = (sample & 1023u) * TRACE_AXES + dim;
    uint a = reverse_bits(scramble(digits[at], uint(h)));
    uint b = reverse_bits(scramble(digits[at + 1], uint(h >> 32)));
    return float2(below((float(a) + 0.5f) * 0x1p-32f), below((float(b) + 0.5f) * 0x1p-32f));
}

static float balance(float a, float b) {
    float r = b / max(1.0e-30f, a);
    return 1.f / (1.f + r * r);
}

static float2 disk(float a, float b) {
    float c, s = sincos(a * 2.f * M_PI_F, c);
    return float2(c, s) * sqrt(b);
}

// ---- The layered surface of packages/bsdf ----

struct Surface {
    float3 x, y, n, view;
    float3 diffuse, f0, boost, under, through;
    float f0d, tail, tailD, alpha, gloss, coat, coatBoost, coatEta;
    float baseShare, coatShare, baseMask, coatMask;
};

struct Value {
    float3 diffuse, glossy;
    float pdf;
};

static float fresnel(float cosine, float eta) {
    float k = 1.f - eta * eta * (1.f - cosine * cosine);
    if (k <= 0.f) return 1.f;
    float t = sqrt(k);
    float s = (eta * cosine - t) / (eta * cosine + t);
    float p = (eta * t - cosine) / (eta * t + cosine);
    return 0.5f * (s * s + p * p);
}

static float normal_reflectance(float ior) {
    float r = (1.f - ior) / (1.f + ior);
    return r * r;
}

static float smith(float z, float alpha) {
    return 2.f * z / max(1.0e-7f, z + sqrt((1.f - z * z) * alpha * alpha + z * z));
}

// `sine2` is the squared sine of the half vector. One minus the squared cosine
// would lose it to rounding on a polished surface.
static float ggx(float sine2, float alpha) {
    float a2 = alpha * alpha;
    float k = sine2 + (1.f - sine2) * a2;
    return a2 / (M_PI_F * k * k);
}

static float3 mirror(float3 v, float alpha, float2 r) {
    float2 p = disk(r.x, r.y);
    float3 w = unit(float3(v.xy * alpha, v.z));
    float3 t = w.z < 0.99999f ? unit(float3(-w.y, w.x, 0.f)) : float3(1.f, 0.f, 0.f);
    float3 s = cross(w, t);
    float q = sqrt(saturate(1.f - p.x * p.x));
    p.y = q + (p.y - q) * 0.5f * (1.f + w.z);
    float z = sqrt(saturate(1.f - p.x * p.x - p.y * p.y));
    float3 h = t * p.x + s * p.y + w * z;
    h = unit(float3(h.xy * alpha, max(0.f, h.z)));
    return h * (2.f * dot(v, h)) - v;
}

static float2 energy(const device float2 *lut, float z, float rough) {
    float x = sqrt(saturate(z)) * 27.f, y = saturate(rough) * 27.f;
    uint i = min(uint(x), 26u), j = min(uint(y), 26u);
    uint p = j * 28 + i;
    float2 a = mix(lut[p], lut[p + 1], x - float(i));
    float2 b = mix(lut[p + 28], lut[p + 29], x - float(i));
    return mix(a, b, y - float(j));
}

static float trapped(float ior) {
    float hemi = max(0.f, log((10893.f * ior - 1438.2f) / (10212.f * ior + 1.f - 774.4f * ior * ior)));
    return 1.f - (1.f - hemi) / (ior * ior);
}

static Surface surface(const device float2 *lut, const device TraceMaterial &m, float3 n, float3 v) {
    Surface s;
    s.x = unit(abs(n.y) < 0.99f ? float3(n.z, 0.f, -n.x) : float3(0.f, n.z, -n.y));
    s.y = cross(n, s.x);
    s.n = n;
    float vz = max(0.00001f, dot(v, n));
    s.view = float3(dot(v, s.x), dot(v, s.y), vz);
    float metal = m.metallic, coat = m.coat, coatRough = m.coatRoughness;
    float alpha = m.roughness * m.roughness;
    if (coat > 0.f) {
        float r2 = coatRough * coatRough;
        alpha = sqrt(min(1.f, alpha * alpha + 2.f * coat * r2 * r2));
    }
    s.alpha = max(0.0004f, alpha);
    float f0d = normal_reflectance(m.ior);
    if (coat > 0.f) f0d = mix(f0d, normal_reflectance(m.ior / m.coatIor), coat);
    f0d = min(1.f, f0d);
    s.f0d = f0d;
    s.tailD = saturate(25.f * f0d);
    s.tail = mix(s.tailD, 1.f, metal);
    float2 e = energy(lut, vz, sqrt(alpha));
    float gain = (1.f - e.x) / max(0.0001f, e.x);
    float albedoD = (1.f + f0d * gain) * (f0d * e.x + (1.f - f0d) * s.tailD * e.y);
    s.baseMask = smith(vz, s.alpha) / (4.f * vz);
    s.coat = coat;
    s.gloss = max(0.0004f, coatRough * coatRough);
    s.coatBoost = 0.f;
    s.coatMask = 0.f;
    s.coatEta = 0.f;
    float refl = 0.f, inner = 0.f, direct = 0.f;
    if (coat > 0.f) {
        float2 ec = energy(lut, vz, coatRough);
        s.coatEta = 1.f / m.coatIor;
        float fc = fresnel(1.f, s.coatEta);
        s.coatBoost = 1.f + fc * (1.f - ec.x) / max(0.0001f, ec.x);
        refl = saturate(s.coatBoost * (fc * ec.x + (1.f - fc) * ec.y));
        inner = trapped(m.coatIor);
        direct = fresnel(vz, s.coatEta);
        s.coatMask = smith(vz, s.gloss) / (4.f * vz);
    }
    float3 base = vec3(m.albedo);
    s.diffuse = base * (1.f - metal);
    s.f0 = f0d + (base - f0d) * metal;
    s.boost = 1.f + s.f0 * gain;
    float3 albedo = s.boost * (s.f0 * e.x + (1.f - s.f0) * s.tail * e.y);
    s.under = saturate(1.f - albedoD);
    if (metal > 0.f && metal < 1.f) s.under = min(s.under, saturate((1.f - albedo) / (1.f - metal)));
    s.through = 1.f;
    if (coat > 0.f) {
        float3 whole = saturate(albedo + s.under * s.diffuse);
        float3 fraction = saturate(albedo / max(whole, 1.0e-6f)) * (1.f - alpha);
        float3 q = inner + (direct - inner) * fraction;
        s.through = 1.f - coat + coat * (1.f - refl) * (1.f - q) / max(1.0e-6f, 1.f - q * whole);
    }
    float glossy = max(0.f, peak(s.through * albedo));
    float matte = max(0.f, peak(s.through * s.under * s.diffuse));
    float top = coat * refl, all = top + glossy + matte;
    s.coatShare = 0.f;
    s.baseShare = 0.f;
    if (all > 1.0e-6f) {
        if (coat > 0.f) s.coatShare = clamp(top / all, coat * mix(0.25f, 0.05f, coatRough), 0.95f);
        if (glossy > 1.0e-6f) {
            s.baseShare = 1.f - s.coatShare;
            if (matte > 1.0e-6f)
                s.baseShare *= clamp(glossy / max(glossy + matte, 1.0e-6f), mix(0.25f, 0.05f, sqrt(alpha)), 0.98f);
        }
    }
    return s;
}

static Value evaluate(thread const Surface &s, float3 d) {
    Value f = {float3(0.f), float3(0.f), 0.f};
    float3 l = float3(dot(d, s.x), dot(d, s.y), dot(d, s.n));
    if (l.z <= 0.f) return f;
    l.z = min(l.z, 1.f);
    float ps = s.baseShare, pc = s.coatShare;
    float3 under = s.under;
    float lambert = l.z * M_1_PI_F;
    f.pdf = max(0.f, 1.f - ps - pc) * lambert;
    if (ps > 0.f || pc > 0.f) {
        float3 h = s.view + l;
        float size2 = dot(h, h);
        if (size2 > 1.0e-30f) {
            float sine2 = saturate(dot(h.xy, h.xy) / size2);
            float vh = saturate(dot(s.view, h) / sqrt(size2));
            if (ps > 0.f) {
                float m = 1.f - vh, p5 = m * m * m * m * m;
                under = min(under, (1.f - s.f0d) * (1.f - s.tailD * p5));
                float q = ggx(sine2, s.alpha) * s.baseMask;
                f.pdf += ps * q;
                q *= smith(l.z, s.alpha);
                f.glossy = q * (s.f0 + (1.f - s.f0) * s.tail * p5) * s.boost * s.through;
            }
            if (s.coat > 0.f) {
                float q = ggx(sine2, s.gloss) * s.coatMask;
                f.pdf += pc * q;
                f.glossy += q * s.coat * fresnel(vh, s.coatEta) * smith(l.z, s.gloss) * s.coatBoost;
            }
        }
    }
    f.diffuse = s.diffuse * under * s.through * lambert;
    return f;
}

static float3 sample_surface(thread const Surface &s, float2 r, float lobe) {
    float3 d;
    if (lobe >= s.baseShare + s.coatShare) d = float3(disk(r.x, r.y), sqrt(1.f - r.y));
    else d = mirror(s.view, lobe < s.coatShare ? s.gloss : s.alpha, r);
    return s.x * d.x + s.y * d.y + s.n * d.z;
}

// ---- Rays ----

// Leave a triangle by a margin that grows with the numbers behind its plane.
// A step by the size of the point alone, as in upstream's ray_origin, falls
// short on a long triangle: a wall 30 units wide then shadows itself.
static float3 ray_origin(float3 p, float3 a, float3 b, float3 c, float3 n) {
    float3 far = max(max(abs(a), abs(b)), max(abs(c), abs(p)));
    return p + n * (0x1.8p-17f * peak(far) + 1.0e-6f);
}

static float3 valid(float3 g, float3 v, float3 n) {
    float3 r = n * (2.f * dot(v, n)) - v;
    float up = dot(r, g), limit = min(0.08f, max(0.f, dot(v, g)));
    if (up >= limit) return n;
    float3 p = r - g * up;
    float size = length(p);
    r = size > 1.0e-6f ? p * (sqrt(1.f - limit * limit) / size) + g * limit : g;
    float3 h = unit(v + r);
    return dot(h, h) == 0.f ? g : h;
}

struct Lamp {
    float t;
    uint index;
    bool found;
};

static Lamp lamp(Lights lights, uint count, float3 o, float3 d) {
    Lamp best = {1.0e30f, 0u, false};
    for (uint i = 0; i < count; i++) {
        const device TraceLight &l = lights[i];
        float slope = dot(d, vec3(l.normal));
        if (slope == 0.f) continue;
        float3 c = vec3(l.center) - o;
        float t = dot(c, vec3(l.normal)) / slope;
        if (!(t > 0.f && t < best.t)) continue;
        float3 p = d * t - c, u = vec3(l.u), v = vec3(l.v);
        if (abs(dot(p, u)) <= dot(u, u) && abs(dot(p, v)) <= dot(v, v)) best = Lamp{t, i, true};
    }
    return best;
}

static float lamp_density(const device TraceLight &l, float3 d, float t) {
    return l.chance * t * t / max(1.0e-15f, abs(dot(d, vec3(l.normal))) * l.area);
}

struct Primary {
    float3 o, d;
};

static Primary primary(constant TraceParams &p, float2 film, float t, float2 lensDraw) {
    constant TraceCamera &a = p.open, &b = p.close;
    float3 eye = mix(vec3(a.eye), vec3(b.eye), t);
    // Differences first: a long shot far from the origin keeps its precision.
    float3 f = unit(mix(vec3(a.forward) * a.focus, vec3(b.forward) * b.focus, t));
    float3 r = mix(vec3(a.right), vec3(b.right), t);
    r = unit(r - f * dot(r, f));
    float3 u = cross(r, f);
    float2 size = float2(p.width, p.height);
    float slope = mix(a.slope, b.slope, t) / size.y;
    float3 d = f + r * ((2.f * film.x - size.x) * slope) + u * ((size.y - 2.f * film.y) * slope);
    float lens = mix(a.lens, b.lens, t);
    if (lens > 0.f) {
        float2 spot = disk(lensDraw.x, lensDraw.y) * lens;
        float3 at = r * spot.x + u * spot.y;
        eye += at;
        d = d * mix(a.focus, b.focus, t) - at;
    }
    return Primary{eye, normalize(d)};
}

// ---- Paths ----

struct Path {
    float3 o, d, axis, weight, light, direct, share, first;
    float3 normal, tint;
    float pdf, depth, rough, second;
    uint id, bounce;
};

struct Scene {
    primitive_acceleration_structure tree;
    const device packed_float3 *corners;
    const device packed_float3 *normals;
    const device uint *owners;
    Materials materials;
    Lights lights;
    const device float2 *lut;
    const device ushort *digits;
};

static Path begin(constant TraceParams &p, const device ushort *digits, ulong key, uint sample, uint2 at) {
    float2 film = draw(digits, key, sample, 0), lens = draw(digits, key, sample, 2);
    float time = draw(digits, key, sample, 4).x;
    Primary ray = primary(p, float2(at) + film, time, lens);
    Path s;
    s.o = ray.o;
    s.d = ray.d;
    s.axis = ray.d;
    s.weight = 1.f;
    s.light = 0.f;
    s.direct = 0.f;
    s.share = 0.f;
    s.first = 0.f;
    s.normal = 0.f;
    s.tint = 0.f;
    s.pdf = 0.f;
    s.depth = 0.f;
    s.rough = 0.f;
    s.second = 0.f;
    s.id = TRACE_MISSED;
    s.bounce = 0;
    return s;
}

// Follow a path to its next surface and light it there. False ends the path.
static bool advance(thread Path &s, constant TraceParams &p, thread const Scene &w, ulong key, uint sample) {
    uint bounces = p.bounces, depth = s.bounce++;
    Lamp glow = {1.0e30f, 0u, false};
    if (depth > 0) glow = lamp(w.lights, p.lights, s.o, s.d);
    // The last ray only completes the light sampling of the surface.
    if (depth == bounces && !glow.found) return false;
    intersector<triangle_data> nearest;
    nearest.assume_geometry_type(geometry_type::triangle);
    nearest.force_opacity(forced_opacity::opaque);
    nearest.accept_any_intersection(depth == bounces);
    intersection_result<triangle_data> hit = nearest.intersect(ray(s.o, s.d, 0.f, glow.t), w.tree);
    bool found = hit.type == intersection_type::triangle;
    float t = found ? hit.distance : glow.t;
    if (depth == 1 && (found || glow.found)) s.second = t;
    if (!found) {
        if (glow.found) {
            const device TraceLight &l = w.lights[glow.index];
            s.light += s.weight * vec3(l.radiance) * balance(s.pdf, lamp_density(l, s.d, glow.t));
        } else if (depth < bounces) s.light += s.weight * vec3(p.env);
        return false;
    }
    if (depth == bounces) return false;

    uint tri = hit.primitive_id * 3, owner = w.owners[hit.primitive_id];
    const device TraceMaterial &m = w.materials[owner];
    float3 a = w.corners[tri], ab = float3(w.corners[tri + 1]) - a, ac = float3(w.corners[tri + 2]) - a;
    float2 uv = hit.triangle_barycentric_coord;
    float3 g = unit(cross(ab, ac)), v = -s.d;
    float3 n = unit(float3(w.normals[tri]) * (1.f - uv.x - uv.y) + float3(w.normals[tri + 1]) * uv.x + float3(w.normals[tri + 2]) * uv.y);
    // Interpolated normals can point through a winding that faces away.
    if (dot(g, n) < 0.f) g = -g;
    if (dot(g, v) < 0.f) {
        g = -g;
        n = -n;
    }
    n = valid(g, v, n);
    if (depth == 0) {
        s.normal = n;
        s.tint = max(0.002f, vec3(m.albedo));
        s.depth = t * dot(s.d, s.axis);
        s.rough = m.roughness;
        s.id = owner;
    }
    float3 emission = vec3(m.emission);
    if (emission.x + emission.y + emission.z > 0.f) {
        s.light += s.weight * emission;
        return false;
    }
    Surface face = surface(w.lut, m, n, v);
    // The corners place the hit better than the distance along the ray does.
    s.o = ray_origin(a + ab * uv.x + ac * uv.y, a, a + ab, a + ac, g);
    bool final = depth > 0 && depth + 1 == bounces && p.lights > 0 && face.baseShare + face.coatShare > 0.f;
    bool last = depth + 1 == bounces && !final;
    uint axis = 5 + depth * 12;
    float2 fate = draw(w.digits, key, sample, axis + 5);
    if (p.lights > 0) {
        float2 place = draw(w.digits, key, sample, axis) * 2.f - 1.f;
        float pick = draw(w.digits, key, sample, axis + 2).x;
        uint i = 0;
        while (i + 1 < p.lights && pick >= w.lights[i].running) i++;
        const device TraceLight &l = w.lights[i];
        float3 to = vec3(l.center) + vec3(l.u) * place.x + vec3(l.v) * place.y - s.o;
        float far = length(to);
        if (far > 1.0e-8f) {
            float3 d = to / far;
            Value f = evaluate(face, d);
            float q = lamp_density(l, d, far);
            if (q > 0.f && peak(f.diffuse + f.glossy) > 0.f) {
                intersector<> shadow;
                shadow.assume_geometry_type(geometry_type::triangle);
                shadow.force_opacity(forced_opacity::opaque);
                shadow.accept_any_intersection(true);
                if (shadow.intersect(ray(s.o, d, 0.f, far * 0.999996185302734375f), w.tree).type == intersection_type::none) {
                    float3 r = s.weight * vec3(l.radiance) * ((last ? 1.f : balance(q, f.pdf)) / q);
                    s.light += r * (f.diffuse + f.glossy);
                    if (depth == 0) s.direct = r * f.diffuse;
                }
            }
        }
    }
    if (last) return false;
    s.d = sample_surface(face, draw(w.digits, key, sample, axis + 3), fate.x);
    if (!(dot(s.d, g) > 0.f)) return false;
    Value f = evaluate(face, s.d);
    if (!(f.pdf > 1.0e-9f)) return false;
    float3 whole = f.diffuse + f.glossy;
    if (depth == 0) {
        s.share = f.diffuse / max(1.0e-10f, whole);
        s.first = s.light;
    }
    s.pdf = f.pdf;
    s.weight *= whole / f.pdf;
    float most = peak(s.weight);
    if (!(most > 0.f)) return false;
    // Russian roulette once the path has bounced twice.
    if (depth >= 2) {
        float live = min(0.96f, sqrt(most));
        s.weight /= live;
        return fate.y < live;
    }
    return true;
}

// ---- Pixels ----

// Add a sample, given as its light and its diffuse share, to both lobes.
static void add(device TraceState &p, thread const float *one) {
    float a = 0.f, b = 0.f;
    for (uint i = 0; i < 3; i++) {
        float d = one[3 + i], g = one[i] - d;
        a += d * d;
        b += g * g;
        p.sum[i] += d;
        p.sum[4 + i] += g;
    }
    p.sum[3] += a / 3.f;
    p.sum[7] += b / 3.f;
}

static void keep(device TraceState &p, thread const Path &s) {
    float3 light = s.light, diffuse = min(light, s.direct + (light - s.first) * s.share);
    float one[6] = {light.x, light.y, light.z, diffuse.x, diffuse.y, diffuse.z};
    float most = peak(light);
    if (most > p.third) {
        float peaks[2] = {max(p.top[0], max(p.top[1], p.top[2])), max(p.top[6], max(p.top[7], p.top[8]))};
        uint low = peaks[0] <= peaks[1] ? 0 : 1;
        // `low` holds the smaller of the two kept samples. It joins the sum
        // when a brighter one takes its place.
        if (most > peaks[low]) {
            p.third = peaks[low];
            for (uint i = 0; i < 6; i++) {
                float old = p.top[low * 6 + i];
                p.top[low * 6 + i] = one[i];
                one[i] = old;
            }
        } else p.third = most;
    }
    add(p, one);
}

static void guide(device TraceState &p, thread const Path &s, uint sample) {
    if (sample == 0) p.id = s.id;
    if (s.id != p.id) p.id = TRACE_MIXED;
    if (s.id == TRACE_MISSED) return;
    float k = 1.f / float(++p.seen);
    float values[8] = {s.normal.x, s.normal.y, s.normal.z, s.tint.x, s.tint.y, s.tint.z, s.depth, s.rough};
    for (uint i = 0; i < 8; i++) p.guide[i] += (values[i] - p.guide[i]) * k;
    if (s.second != 0.f) p.guide[8] += (s.second - p.guide[8]) / float(++p.far);
}

// Add a batch of samples to every pixel of a tile. One loop runs all bounces
// of all samples, so a lane that finishes a path early starts the next one.
kernel void trace_paths(constant TraceParams &p [[buffer(0)]],
                        constant TraceTile &tile [[buffer(1)]],
                        const device packed_float3 *corners [[buffer(2)]],
                        const device packed_float3 *normals [[buffer(3)]],
                        const device uint *owners [[buffer(4)]],
                        Materials materials [[buffer(5)]],
                        Lights lights [[buffer(6)]],
                        const device float2 *lut [[buffer(7)]],
                        const device ushort *digits [[buffer(8)]],
                        primitive_acceleration_structure tree [[buffer(9)]],
                        device TraceState *states [[buffer(10)]],
                        uint2 at [[thread_position_in_grid]]) {
    device TraceState &state = states[at.y * tile.width + at.x];
    if (tile.first == 0) state = TraceState{};
    uint2 px = at + uint2(tile.x, tile.y);
    ulong seed = (ulong(p.seedHigh) << 32) | p.seedLow;
    ulong key = hash(hash2(seed, ulong(px.y) * p.width + px.x));
    Scene scene = {tree, corners, normals, owners, materials, lights, lut, digits};
    uint sample = tile.first, stop = tile.first + tile.count;
    Path path = begin(p, digits, key, sample, px);
    while (true) {
        if (advance(path, p, scene, key, sample)) continue;
        keep(state, path);
        if (p.passes > 0) guide(state, path, sample);
        if (++sample == stop) break;
        path = begin(p, digits, key, sample, px);
    }
}

// Turn the sums of a tile into light: finished rgb without the denoiser, or
// both lobes with their variances and the guide.
// Validate the last store without reading the whole output back to the CPU.
static void finish_rgb(device packed_float3 *out, uint at, float3 rgb, device atomic_uint *invalid) {
    float3 value = light_range(rgb);
    if (any((as_type<uint3>(value) & 0x7f800000u) == 0x7f800000u))
        atomic_store_explicit(invalid, 1u, memory_order_relaxed);
    out[at] = value;
}

kernel void trace_resolve(constant TraceParams &p [[buffer(0)]],
                          constant TraceTile &tile [[buffer(1)]],
                          device TraceState *states [[buffer(2)]],
                          device float4 *lobes [[buffer(3)]],
                          device TraceGuide *guides [[buffer(4)]],
                          device packed_float3 *out [[buffer(5)]],
                          device atomic_uint *invalid [[buffer(6)]],
                          uint2 at [[thread_position_in_grid]]) {
    device TraceState &s = states[at.y * tile.width + at.x];
    uint to = (at.y + tile.y) * p.width + at.x + tile.x;
    float count = float(p.samples), knee = INFINITY;
    if (p.samples >= 4) knee = max(p.firefly, 4.f * s.third);
    for (uint i = 0; i < 2; i++) {
        float one[6];
        for (uint k = 0; k < 6; k++) one[k] = s.top[i * 6 + k];
        float most = max(one[0], max(one[1], one[2]));
        if (most > knee) {
            float k = knee / most;
            k *= 2.f - k;
            for (uint j = 0; j < 6; j++) one[j] *= k;
        }
        add(s, one);
    }
    if (p.passes == 0) {
        float3 light = float3(s.sum[0] + s.sum[4], s.sum[1] + s.sum[5], s.sum[2] + s.sum[6]);
        finish_rgb(out, to, light * (p.exposure / count), invalid);
        return;
    }
    for (uint lobe = 0; lobe < 2; lobe++) {
        float3 mean = float3(s.sum[lobe * 4], s.sum[lobe * 4 + 1], s.sum[lobe * 4 + 2]) / count;
        float spread = max(0.f, s.sum[lobe * 4 + 3] / count - dot(mean, mean) / 3.f);
        lobes[to * 2 + lobe] = float4(mean * p.exposure, spread / max(1.f, count - 1.f) * p.exposure * p.exposure);
    }
    device TraceGuide &g = guides[to];
    for (uint i = 0; i < 3; i++) {
        g.normal[i] = s.guide[i];
        g.tint[i] = s.id >= TRACE_MIXED ? 1.f : s.guide[3 + i];
    }
    g.depth = s.seen == 0 ? 60000.f : s.guide[6];
    g.rough = s.seen == 0 ? -1.f : s.guide[7];
    g.second = s.guide[8];
    g.id = s.id;
    if (p.means == 0) return;
    // For another denoiser: the albedo over all samples, where a miss is white, and the
    // share of the samples that hit something.
    float share = float(s.seen) / count;
    device float4 *means = (device float4 *)out;
    means[to] = float4(float3(s.guide[3], s.guide[4], s.guide[5]) * share + 1.f - share, share);
}

// ---- Denoiser ----

struct Film {
    const device float4 *lobes;
    const device TraceGuide *guides;
};

static float binomial(uint i) { return i == 2 ? 6.f : i == 1 || i == 3 ? 4.f : 1.f; }

static float protect(float power, float variance, bool edge, bool flat, uint spp) {
    float cv2 = (variance + 0.0784f) / (power + 1.0e-5f);
    float keep = saturate(1.f - 2.f * cv2);
    keep = 0.375f * keep * keep;
    if (flat) keep = max(0.56f * saturate(4.f * power), 0.8f * saturate(1.f - 2.f * cv2));
    if (edge) {
        keep = saturate(1.f - 6.f * cv2);
        keep = keep * keep;
    }
    return keep * saturate((float(spp) - 1.f) / 3.f);
}

static float4 settle(float4 raw, float4 sum, float3 scale, float mass, float own, float filter) {
    float k = filter / mass, rest = 1.f - filter;
    return float4(raw.xyz * rest + sum.xyz * scale * k, k * k * sum.w + rest * (rest + 2.f * k * own) * raw.w);
}

struct Lobes {
    float4 diffuse, glossy;
};

static Lobes refine(constant TraceParams &p, Film film, uint2 at, uint pass) {
    int w = int(p.width), h = int(p.height), x = int(at.x), y = int(at.y);
    int here = y * w + x;
    const device TraceGuide &g = film.guides[here];
    float4 rawD = film.lobes[here * 2], rawG = film.lobes[here * 2 + 1];
    float rough = g.rough;
    if (rough < 0.f && pass >= 2 && pass + 1 < p.passes) return Lobes{rawD, rawG};
    int step = 1 << pass;
    float3 n = vec3(g.normal), tint = vec3(g.tint);
    float z = g.depth, second = g.second;
    float3 d0 = rawD.xyz / tint;
    float dl = lum(rawD.xyz), gl = lum(rawG.xyz), pigment = max(0.01f, lum(tint));
    // A sharp reflection may only be averaged over the width of its lobe.
    float foot = float(step) * (p.open.slope + p.close.slope) * z / float(h);
    foot = foot * foot;
    bool narrow = rough >= 0.f && rough < 0.5f;
    float r4 = rough * rough * rough * rough;
    float4 sumD = 0.f, sumG = 0.f;
    float mass = 0.f, own = 0.f, glossMass = 0.f, glossOwn = 0.f;
    for (int j = 0; j < 5; j++) {
        int ty = y + (j - 2) * step;
        if (ty < 0 || ty >= h) continue;
        for (int i = 0; i < 5; i++) {
            int tx = x + (i - 2) * step;
            if (tx < 0 || tx >= w) continue;
            int q = ty * w + tx;
            const device TraceGuide &u = film.guides[q];
            if (u.id != g.id) continue;
            float lobe = 1.f;
            if (narrow) {
                float other = u.second, reach = second;
                if (other > 0.f && (second <= 0.f || other < second)) reach = other;
                if (reach > 0.f) {
                    float di = float(i) - 2.f, dj = float(j) - 2.f;
                    float d2 = (di * di + dj * dj) * foot, c2 = reach * reach * r4;
                    lobe = d2 > 19.f * c2 ? 0.f : 1.f / (1.f + d2 / max(1.0e-12f, c2));
                    lobe = lobe * lobe;
                }
            }
            float3 dn = n - vec3(u.normal), tintU = vec3(u.tint), dt = tint - tintU;
            float cost = dot(dn, dn) / (p.normalSpread * p.normalSpread);
            cost += abs(z - u.depth) / max(0.0001f, p.depthSpread * float(step) * min(z, u.depth));
            cost += 5.f * dot(dt, dt) + 3.f * abs(rough - u.rough);
            if (!(cost < 60.f)) continue;
            float k = binomial(uint(i)) * binomial(uint(j)) * exp2(-cost);
            float4 v = film.lobes[q * 2];
            float reach = 0.012f + 0.04f * (dl + lum(v.xyz)) + 2.35f * sqrt(v.w + rawD.w);
            v.xyz /= tintU;
            float3 e = v.xyz - d0;
            float m = k / (1.f + dot(e, e) / 3.f * pigment * pigment / (reach * reach));
            if (q == here) own = m;
            mass += m;
            sumD += float4(v.xyz * m, v.w * m * m);
            if (lobe > 0.f) {
                v = film.lobes[q * 2 + 1];
                reach = 0.012f + 0.04f * (gl + lum(v.xyz)) + 2.35f * sqrt(v.w + rawG.w);
                if (rough < 0.f) reach = min(reach, 0.08f + 2.f * gl + sqrt(rawG.w));
                e = v.xyz - rawG.xyz;
                m = k * lobe / (1.f + dot(e, e) / 3.f / (reach * reach));
                if (q == here) glossOwn = m;
                glossMass += m;
                sumG += float4(v.xyz * m, v.w * m * m);
            }
        }
    }
    float trust = protect(dot(rawD.xyz, rawD.xyz) / 3.f, rawD.w, false, rough < 0.f, p.samples);
    Lobes out;
    out.diffuse = settle(rawD, sumD, tint, mass, own, 1.f - trust);
    trust = protect(dot(rawG.xyz, rawG.xyz) / 3.f, rawG.w, false, rough < 0.f, p.samples);
    out.glossy = settle(rawG, sumG, float3(1.f), glossMass, glossOwn, 1.f - trust);
    return out;
}

// Compare the eight neighbors of the center with those of tap (i, j).
static float agreement(thread const float4 *near, uint i, uint j) {
    float delta = 0.f, light = 0.f;
    for (uint n = 0; n < 9; n++) {
        if (n == 4) continue;
        float4 p = near[(n / 3 + 2) * 7 + n % 3 + 2], q = near[(n / 3 + j) * 7 + n % 3 + i];
        float3 e = p.xyz - q.xyz;
        delta += max(0.f, dot(e, e) - 3.f * (p.w + q.w));
        light += dot(p.xyz, p.xyz) + dot(q.xyz, q.xyz);
    }
    float r = delta / (0.4704f + 0.14f * light);
    return 1.f / (1.f + r * r);
}

static float3 soften(constant TraceParams &p, Film film, uint2 at, float share) {
    int w = int(p.width), h = int(p.height), x = int(at.x), y = int(at.y);
    float4 near[49];
    bool ring = x >= 3 && x + 3 < w && y >= 3 && y + 3 < h;
    for (int j = 0; j < 7; j++)
        for (int i = 0; i < 7; i++) {
            int tx = x + i - 3, ty = y + j - 3, q = ty * w + tx;
            bool inside = tx >= 0 && tx < w && ty >= 0 && ty < h;
            near[j * 7 + i] = inside ? film.lobes[q * 2] + film.lobes[q * 2 + 1] : float4(0.f, 0.f, 0.f, -1.f);
        }
    float4 mid = near[24], sum = 0.f;
    float light = lum(mid.xyz), mass = 0.f;
    for (uint j = 0; j < 5; j++)
        for (uint i = 0; i < 5; i++) {
            float4 tap = near[(j + 1) * 7 + i + 1];
            if (tap.w < 0.f) continue;
            float k = binomial(i) * binomial(j);
            float3 e = tap.xyz - mid.xyz;
            float d2 = dot(e, e);
            if (ring) {
                if (i != 2 || j != 2) {
                    float room = 0.16f + 0.18f * light;
                    float excess = max(0.f, d2 / (3.f * (room * room + 9.f * (mid.w + tap.w))) - 1.f);
                    k *= agreement(near, i, j) / (1.f + excess * excess);
                }
            } else {
                float reach = 0.192f + 0.04f * (light + lum(tap.xyz)) + 2.35f * sqrt(mid.w + tap.w);
                k /= 1.f + d2 / 3.f / (reach * reach);
            }
            mass += k;
            sum.xyz += tap.xyz * k;
        }
    float k = share * (1.f - protect(dot(mid.xyz, mid.xyz) / 3.f, mid.w, true, false, p.samples));
    return mix(mid.xyz, sum.xyz / mass, k);
}

// One a-trous pass. The last one writes finished rgb, the others both lobes.
kernel void trace_denoise(constant TraceParams &p [[buffer(0)]],
                          constant TraceTile &tile [[buffer(1)]],
                          const device float4 *lobes [[buffer(2)]],
                          const device TraceGuide *guides [[buffer(3)]],
                          device float4 *next [[buffer(4)]],
                          device packed_float3 *out [[buffer(5)]],
                          device atomic_uint *invalid [[buffer(6)]],
                          uint2 at [[thread_position_in_grid]]) {
    Film film = {lobes, guides};
    uint here = at.y * p.width + at.x;
    const device TraceGuide &g = guides[here];
    float share = g.id == TRACE_MIXED ? 1.f : 0.f;
    if (tile.last && g.id < TRACE_MIXED) {
        float slope = (p.open.slope + p.close.slope) * 0.5f, lens = (p.open.lens + p.close.lens) * 0.5f;
        float focus = (1.f / p.open.focus + 1.f / p.close.focus) * 0.5f;
        float blur = lens * float(p.height) / (2.f * slope) * abs(1.f / max(0.0001f, g.depth) - focus);
        blur = saturate((blur - 0.45f) / 1.95f);
        share = blur * blur * (3.f - 2.f * blur);
    }
    if (share > 0.f) {
        if (tile.last) finish_rgb(out, here, soften(p, film, at, share * p.coverage), invalid);
        else {
            next[here * 2] = lobes[here * 2];
            next[here * 2 + 1] = lobes[here * 2 + 1];
        }
        return;
    }
    Lobes both = refine(p, film, at, tile.pass);
    if (tile.last) finish_rgb(out, here, both.diffuse.xyz + both.glossy.xyz, invalid);
    else {
        next[here * 2] = both.diffuse;
        next[here * 2 + 1] = both.glossy;
    }
}
