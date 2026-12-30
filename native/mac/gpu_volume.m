// The volume is already part of Vela's contiguous scene. Borrow the pages
// only until this command finishes, then return the small table of bounds.
#import "mac.h"
#include <unistd.h>

static const char source[] = {
#embed "shaders/volume_bounds.metal"
    , 0};

vx_result vx_ext_hostVolumeBounds(const uint64_t *words, uint64_t len, uint64_t start,
                                  uint64_t nx, uint64_t ny, uint64_t nz,
                                  uint64_t *bounds, uint64_t count) {
    @autoreleasepool {
        if (!nx || !ny || !nz || nx > 512 || ny > 512 || nz > 512 || nx * ny * nz > 67108864 ||
            start > len || nx * ny * nz > (len - start) / 4) return vx_error("invalid volume dimensions");
        const uint64_t bx = (nx + 7) / 8, by = (ny + 7) / 8, bz = (nz + 7) / 8;
        if (count != bx * by * bz * 4) return vx_error("invalid volume bounds table");
        NSString *why = nil;
        id<MTLDevice> device = mac_device(&why);
        if (!device) return mac_fail(@"%@", why);
        id<MTLComputePipelineState> kernel = mac_pipeline(@(source), @"volumeBounds", &why);
        if (!kernel) return mac_fail(@"%@", why);
        if (kernel.threadExecutionWidth != 32 || kernel.maxTotalThreadsPerThreadgroup < 128)
            return vx_error("volume bounds need 32-lane SIMD groups");
        const uint64_t *data = words + start;
        const size_t mask = (size_t)getpagesize() - 1;
        const size_t skip = (uintptr_t)data & mask;
        const size_t bytes = nx * ny * nz * 4 * sizeof(*words);
        const size_t covered = (skip + bytes + mask) & ~mask;
        id<MTLBuffer> input = [device newBufferWithBytesNoCopy:(void *)((uintptr_t)data - skip)
                                                      length:covered options:MTLResourceStorageModeShared deallocator:nil];
        id<MTLBuffer> result = [device newBufferWithLength:count * sizeof(*bounds) options:MTLResourceStorageModeShared];
        if (!input || !result) return vx_error("unable to map the volume for Metal");
        id<MTLCommandBuffer> work = [mac_queue() commandBuffer];
        id<MTLComputeCommandEncoder> pass = [work computeCommandEncoder];
        if (!pass) return vx_error("cannot start volume bounds");
        const uint32_t shape[4] = {(uint32_t)nx, (uint32_t)ny, (uint32_t)nz, 0};
        [pass setComputePipelineState:kernel];
        [pass setBuffer:input offset:skip atIndex:0];
        [pass setBuffer:result offset:0 atIndex:1];
        [pass setBytes:shape length:sizeof shape atIndex:2];
        [pass dispatchThreadgroups:MTLSizeMake((bx + 3) / 4, by, bz) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [pass endEncoding];
        [work commit];
        if (!mac_wait(work, @"volume bounds", &why)) return mac_fail(@"%@", why);
        memcpy(bounds, result.contents, count * sizeof(*bounds));
        return mac_ok();
    }
}
