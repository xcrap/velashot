// Linear preview, after Bloodshot's linear_stack_bgra. The two weights for
// each axis are rounded independently so a tiny nonzero share stays nonzero.
#include <metal_stdlib>
using namespace metal;
struct Axis { uint lo, hi; float a, b; };

kernel void linearPreview(device const float4 *plate [[buffer(0)]],
                          device const Axis *axes [[buffer(1)]],
                          device uchar4 *out [[buffer(2)]],
                          constant uint3 &shape [[buffer(3)]],
                          device atomic_uint *retry [[buffer(4)]],
                          uint2 p [[thread_position_in_grid]]) {
    Axis x = axes[p.x], y = axes[shape.y + p.y];
    float4 a = plate[y.lo * shape.x + x.lo] * x.a;
    float4 b = plate[y.lo * shape.x + x.hi] * x.b;
    float4 c = plate[y.hi * shape.x + x.lo] * x.a;
    float4 d = plate[y.hi * shape.x + x.hi] * x.b;
    float4 rgba = (a + b) * y.a + (c + d) * y.b;
    float alpha = shape.z ? rgba.a : 1.0f;
    uint i = p.y * shape.y + p.x;
    if (alpha <= 0.0f) { out[i] = uchar4(0); return; }
    // Signed plates can almost cancel. If the error of the weighted sum
    // could affect more than one code after division, keep CPU precision.
    float3 mass = (abs(a.rgb) + abs(b.rgb)) * y.a + (abs(c.rgb) + abs(d.rgb)) * y.b;
    if (any(mass > 256.0f * max(abs(rgba.rgb), float3(alpha)))) {
        atomic_store_explicit(retry, 1u, memory_order_relaxed);
        return;
    }
    float3 v = saturate(rgba.bgr / alpha);
    float3 code = select(1.0992968268f * pow(v, float3(0.45f)) - 0.0992968268f,
                         4.5f * v, v < 0.0180539685f);
    out[i] = uchar4(saturate(float4(code, alpha)) * 255.0f + 0.5f);
}
