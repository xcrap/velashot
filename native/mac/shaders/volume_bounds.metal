#include <metal_stdlib>
using namespace metal;

// One SIMD group per 8^3 brick. Include the one-voxel apron sampled by
// trilinear interpolation. The CPU tracer can reuse these same bounds.
kernel void volumeBounds(device const uint2 *words [[buffer(0)]],
                         device uint2 *bounds [[buffer(1)]],
                         constant uint3 &size [[buffer(2)]],
                         uint3 group [[threadgroup_position_in_grid]],
                         uint simd [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    uint3 dims = (size + 7u) / 8u;
    uint3 cell = uint3(group.x * 4u + simd, group.y, group.z);
    if (cell.x >= dims.x) return;
    uint3 base = cell * 8u;
    uint3 lo = max(base, 1u) - 1u;
    uint3 span = min(base + 9u, size) - lo;
    uint xy = span.x * span.y;
    uint4 high = 0, low = 0;
    for (uint i = lane; i < xy * span.z; i += 32u) {
        uint z = i / xy, rem = i - z * xy;
        uint y = rem / span.x, x = rem - y * span.x;
        uint offset = (((lo.z + z) * size.y + lo.y + y) * size.x + lo.x + x) * 4u;
        uint2 r = words[offset], g = words[offset+1], b = words[offset+2], a = words[offset+3];
        // Nonnegative finite doubles sort lexicographically by their high
        // and low words. Keep all 53 bits of precision without Metal doubles.
        uint4 h(r.y,g.y,b.y,a.y), l(r.x,g.x,b.x,a.x);
        bool4 larger = (h < 0x80000000u) & ((h > high) | ((h == high) & (l > low)));
        high = select(high, h, larger);
        low = select(low, l, larger);
    }
    uint4 top = simd_max(high);
    uint4 tail = simd_max(select(uint4(0), low, high == top));
    if (lane == 0) {
        uint offset = ((cell.z * dims.y + cell.y) * dims.x + cell.x) * 4u;
        for (uint k = 0; k < 4; ++k) bounds[offset + k] = uint2(tail[k], top[k]);
    }
}
