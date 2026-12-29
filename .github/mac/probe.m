#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <bsm/audit.h>
#include <bsm/audit_session.h>
#include <stdint.h>
#include <stdio.h>

static int stop(int code, const char *reason, NSError *error) {
    fprintf(stderr, "%s\n", reason);
    if (error) fprintf(stderr, "%s\n", error.localizedDescription.UTF8String);
    return code;
}

int main(void) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) return stop(4, "No Metal device is visible to this runner.", nil);
        fprintf(stdout, "Metal device %s, supportsRaytracing=%d, Apple2=%d\n", device.name.UTF8String, device.supportsRaytracing, [device supportsFamily:MTLGPUFamilyApple2]);

        // Match hostHasScreen in native/pool.c. VideoToolbox needs a desktop session.
        auditinfo_addr_t info;
        int screen = !getaudit_addr(&info, sizeof info) && (info.ai_flags & AU_SESSION_FLAG_HAS_GRAPHIC_ACCESS);
        printf("Desktop session: %d\n", screen);

        NSString *source = @"#include <metal_stdlib>\n"
                           "using namespace metal;\n"
                           "kernel void twice(device uint *x [[buffer(0)]]) { x[0] *= 2u; }";
        NSError *error = nil;
        id<MTLLibrary> library = [device newLibraryWithSource:source options:nil error:&error];
        if (!library) return stop(5, "Metal shader compilation failed.", error);
        id<MTLFunction> function = [library newFunctionWithName:@"twice"];
        if (!function) return stop(5, "Metal kernel was not found.", nil);
        id<MTLComputePipelineState> pipeline =
            [device newComputePipelineStateWithFunction:function error:&error];
        if (!pipeline) return stop(5, "Metal pipeline creation failed.", error);

        uint32_t input = 21;
        id<MTLBuffer> data = [device newBufferWithBytes:&input length:sizeof input
                                                options:MTLResourceStorageModeShared];
        id<MTLCommandQueue> queue = [device newCommandQueue];
        id<MTLCommandBuffer> command = [queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
        if (!data || !encoder) return stop(6, "Could not start Metal compute.", nil);

        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:data offset:0 atIndex:0];
        [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        [encoder endEncoding];
        [command commit];
        [command waitUntilCompleted];
        if (command.status != MTLCommandBufferStatusCompleted)
            return stop(6, "Metal command failed.", command.error);
        if (!data.contents || *(const uint32_t *)data.contents != 42)
            return stop(7, "Metal returned the wrong result.", nil);
        puts("Metal compute verified (21 x 2 = 42).");
        return 0;
    }
}
