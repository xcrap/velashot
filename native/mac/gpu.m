// The Metal device, queue and pipeline cache behind packages/gpu. Adapted from
// bloodshot src/mac/metal_shared.m.
#import "mac.h"
#include <stdlib.h>

id<MTLDevice> mac_device(NSString **why) {
    static id<MTLDevice> device;
    static NSString *reason;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        // VELASHOT_NO_GPU makes a machine with a GPU act like one without.
        const char *off = getenv("VELASHOT_NO_GPU");
        if (off && *off && strcmp(off, "0")) reason = @"VELASHOT_NO_GPU turns the GPU off";
        else {
            device = MTLCreateSystemDefaultDevice();
            if (!device) reason = @"this machine has no Metal GPU";
        }
    });
    if (!device && why) *why = reason;
    return device;
}

id<MTLCommandQueue> mac_queue(void) {
    static id<MTLCommandQueue> queue;
    static dispatch_once_t once;
    dispatch_once(&once, ^{ queue = [mac_device(NULL) newCommandQueue]; });
    return queue;
}

id<MTLComputePipelineState> mac_pipeline(NSString *source, NSString *name, NSString **why) {
    static NSMutableDictionary<NSString *, id<MTLComputePipelineState>> *made;
    static NSMutableDictionary<NSString *, id<MTLLibrary>> *libraries;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        made = [NSMutableDictionary new];
        libraries = [NSMutableDictionary new];
    });
    id<MTLDevice> device = mac_device(why);
    if (!device) return nil;
    @synchronized (made) {
        id<MTLComputePipelineState> pipeline = made[name];
        if (pipeline) return pipeline;
        NSError *error = nil;
        id<MTLLibrary> library = libraries[source];
        if (!library) {
            library = [device newLibraryWithSource:source options:nil error:&error];
            if (!library) {
                // Metal puts the first real error after every warning.
                NSString *all = mac_reason(error);
                NSRange at = [all rangeOfString:@"error:"];
                if (at.location != NSNotFound) all = [all substringFromIndex:[all lineRangeForRange:at].location];
                *why = [NSString stringWithFormat:@"the Metal library of %@ did not compile: %@", name, all];
                return nil;
            }
            libraries[source] = library;
        }
        id<MTLFunction> function = [library newFunctionWithName:name];
        if (!function) {
            *why = [NSString stringWithFormat:@"the Metal library has no function %@", name];
            return nil;
        }
        pipeline = [device newComputePipelineStateWithFunction:function error:&error];
        if (!pipeline) {
            *why = [NSString stringWithFormat:@"no Metal pipeline for %@: %@", name, mac_reason(error)];
            return nil;
        }
        made[name] = pipeline;
        return pipeline;
    }
}

bool mac_wait(id<MTLCommandBuffer> work, NSString *what, NSString **why) {
    if (work) {
        [work waitUntilCompleted];
        if (work.status == MTLCommandBufferStatusCompleted && !work.error) return true;
    }
    *why = [NSString stringWithFormat:@"%@ failed on the GPU: %@", what, work ? mac_reason(work.error) : @"no command buffer"];
    return false;
}

// The name of the GPU, or why there is none that can trace rays.
vx_result vx_ext_hostGpu(void) {
    @autoreleasepool {
        NSString *why = nil;
        id<MTLDevice> device = mac_device(&why);
        if (!device) return mac_fail(@"%@", why);
        if (!device.supportsRaytracing) return mac_fail(@"%@ cannot trace rays", device.name);
        return mac_text(device.name);
    }
}
