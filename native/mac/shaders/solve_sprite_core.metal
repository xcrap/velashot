// Sprites: what works in another way on the GPU than in the packages particle and
// stagepaint. The way of each sprite and the clip come from there.

// Random numbers start from 64 bits, and so do times in nanoseconds.
static ulong num_hash(ulong x) {
    ulong z = x + 0x9E3779B97F4A7C15ul;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ul;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBul;
    return z ^ (z >> 31);
}
template <typename A> static ulong word64(A a, uint low, uint high) { return ulong(a[low]) | ulong(a[high]) << 32; }

// The upper half of a product with 128 bits.
static ulong particle_mulHigh(ulong a, ulong b) {
    ulong al = uint(a), ah = a >> 32, bl = uint(b), bh = b >> 32;
    ulong mid = ah * bl + (al * bl >> 32), mid2 = al * bh + uint(mid);
    return ah * bh + (mid >> 32) + (mid2 >> 32);
}
static float color_cbrt(float x) { return x > 0.f ? pow(x, 1.f / 3.f) : 0.f; }

// @translated

// ---- Painting: stagepaint.dots ----
// Adapted from Bloodshot's src/mac/shaders/particle.metal.inc. Each sprite is one box, and
// the GPU blends them in the order of the list. They start on an empty layer, which
// native/mac/gpu_sprite.m lays over the canvas: the light in rgb, and in w how much of the
// canvas shows through, or the sum of all alphas when light adds up.

// The middle of the round end is at base + part, so that far from the corner of the canvas
// no digits are lost. The tail goes back along `axis`.
struct SpriteDot { float2 base, part; float4 ink; float2 axis; float r, tail; };
struct SpriteView { float2 size; uint additive, spare; };
struct SpriteBox {
    float4 position [[position]];
    float2 base [[flat]], part [[flat]], axis [[flat]], reach [[flat]];
    float4 ink [[flat]];
};

vertex SpriteBox spriteBox(uint v [[vertex_id]], uint i [[instance_id]], device const SpriteDot *dots [[buffer(0)]], constant SpriteView &view [[buffer(1)]]) {
    SpriteDot d = dots[i];
    float pad = d.r + 0.5f;
    float2 at;
    if (!(d.r > 0.f)) at = float2(0.f);
    else if (d.tail > 0.f && max(pad, d.tail) < 4096.f && all(abs(d.base) < 16384.f)) {
        // A bit wider, because corners go to the nearest 256th of a pixel.
        float2 q = float2(v & 1 ? pad + 0.1f : -d.tail - pad - 0.1f, v & 2 ? pad + 0.1f : -pad - 0.1f);
        at = d.base + (d.part + d.axis * q.x + float2(-d.axis.y, d.axis.x) * q.y);
    } else {
        float2 end = d.part - d.axis * d.tail;
        float2 low = d.base + floor(min(d.part, end) - pad), high = d.base + ceil(max(d.part, end) + pad);
        at = clamp(select(low, high, bool2(v & 1, v & 2)), float2(0.f), view.size);
    }
    return {float4(at.x * 2.f / view.size.x - 1.f, 1.f - at.y * 2.f / view.size.y, 0.f, 1.f), d.base, d.part, d.axis, float2(pad, d.tail), d.ink};
}

fragment float4 spriteInk(SpriteBox in [[stage_in]], float4 under [[color(0)]], constant SpriteView &view [[buffer(1)]], device uint *clip [[buffer(2)]]) {
    float2 pixel = floor(in.position.xy), d = (pixel - in.base) + (0.5f - in.part);
    float along = dot(d, in.axis);
    along -= clamp(along, -in.reach.y, 0.f);
    float across = d.y * in.axis.x - d.x * in.axis.y;
    float f = min(in.reach.x - sqrt(along * along + across * across), 1.f);
    if (!(f > 0.f)) return under;
    if (clip[0] > 0) f *= stagepaint_cover(clip, pixel.x, pixel.y);
    if (view.additive) return under + in.ink * f;
    float keep = 1.f - in.ink.w * f;
    return float4(under.rgb * keep + in.ink.rgb * f, under.w * keep);
}

// Composite only the scissored part of the render target. In ordinary mode
// layer.w is transmittance. For additive light it is the sum of coverages.
kernel void spriteOverlay(texture2d<float, access::read> layer [[texture(0)]], device float *c [[buffer(0)]],
                          constant uint *args [[buffer(1)]], uint2 offset [[thread_position_in_grid]]) {
    uint2 xy = offset + uint2(args[0], args[1]);
    float4 ink = layer.read(xy);
    float keep = args[4] ? 1.f : ink.w;
    device float *p = c + 8 + (xy.y * args[2] + xy.x) * args[3];
    for (uint i = 0; i < 3; i++) p[i] = p[i] * keep + ink[i];
    if (args[3] == 4) p[3] = min(p[3] * keep + (args[4] ? ink.w : 1.f - ink.w), 1.f);
}
