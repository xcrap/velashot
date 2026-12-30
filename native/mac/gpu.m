// The Metal device, queue and pipeline cache behind packages/gpu. Adapted from
// bloodshot src/mac/metal_shared.m.
#import "mac.h"
#include <stdlib.h>
#include <unistd.h>

// Metal does not survive a fork: its compiler is gone and its queues hang or crash.
static pid_t started;
__attribute__((constructor)) static void remember(void) { started = getpid(); }

id<MTLDevice> mac_device(NSString **why) {
    if (getpid() != started) {
        if (why) *why = @"a forked process cannot use the GPU";
        return nil;
    }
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

// A function of a library that is compiled at first use.
// What Metal made of one source. A film that tailors its shader to each scene could
// fill the memory with them, so only the last few stay.
@interface VelashotMade : NSObject {
@public
    id<MTLLibrary> library;
    NSString *sourceKey;
    NSMutableDictionary<NSString *, id<MTLFunction>> *functions;
    NSMutableDictionary<NSString *, id<MTLComputePipelineState>> *pipelines;
}
@end
@implementation VelashotMade
@end
enum { SOURCES = 8 };

static VelashotMade *made_of(NSString *source, NSString *name, NSString **why) {
    static NSMutableDictionary<NSString *, VelashotMade *> *all;
    static NSMutableArray<NSString *> *order;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        all = [NSMutableDictionary new];
        order = [NSMutableArray new];
    });
    id<MTLDevice> device = mac_device(why);
    if (!device) return nil;
    @synchronized (all) {
        VelashotMade *made = all[source];
        if (made) {
            [order removeObject:source];
            [order addObject:source];
            return made;
        }
        NSError *error = nil;
        made = [VelashotMade new];
        made->sourceKey = mac_archive_source(source);
        made->library = [device newLibraryWithSource:source options:nil error:&error];
        if (!made->library) {
            // Metal puts the first real error after every warning.
            NSString *text = mac_reason(error);
            NSRange at = [text rangeOfString:@"error:"];
            if (at.location != NSNotFound) text = [text substringFromIndex:[text lineRangeForRange:at].location];
            *why = [NSString stringWithFormat:@"the Metal library of %@ did not compile: %@", name, text];
            return nil;
        }
        made->functions = [NSMutableDictionary new];
        made->pipelines = [NSMutableDictionary new];
        if (order.count == SOURCES) {
            [all removeObjectForKey:order[0]];
            [order removeObjectAtIndex:0];
        }
        all[source] = made;
        [order addObject:source];
        return made;
    }
}

static id<MTLFunction> function_of(VelashotMade *made, NSString *name, NSString **why) {
    @synchronized (made) {
        id<MTLFunction> function = made->functions[name];
        if (!function) function = [made->library newFunctionWithName:name];
        if (function) made->functions[name] = function;
        else *why = [NSString stringWithFormat:@"the Metal library has no function %@", name];
        return function;
    }
}

id<MTLFunction> mac_function(NSString *source, NSString *name, NSString **why) {
    VelashotMade *made = made_of(source, name, why);
    return made ? function_of(made, name, why) : nil;
}

id<MTLComputePipelineState> mac_pipeline(NSString *source, NSString *name, NSString **why) { return mac_pipeline_with(source, name, nil, why); }

// `tests` names intersection functions that the rays of this function may call.
id<MTLComputePipelineState> mac_pipeline_with(NSString *source, NSString *name, NSArray<NSString *> *tests, NSString **why) {
    VelashotMade *made = made_of(source, name, why);
    if (!made) return nil;
    @synchronized (made) {
        NSString *key = tests.count ? [NSString stringWithFormat:@"%@/%@", name, [tests componentsJoinedByString:@"/"]] : name;
        id<MTLComputePipelineState> pipeline = made->pipelines[key];
        if (pipeline) return pipeline;
        MTLComputePipelineDescriptor *shape = [MTLComputePipelineDescriptor new];
        shape.computeFunction = function_of(made, name, why);
        if (!shape.computeFunction) return nil;
        if (tests.count) {
            NSMutableArray<id<MTLFunction>> *links = [NSMutableArray new];
            for (NSString *test in tests) {
                id<MTLFunction> link = function_of(made, test, why);
                if (!link) return nil;
                [links addObject:link];
            }
            shape.linkedFunctions = [MTLLinkedFunctions linkedFunctions];
            shape.linkedFunctions.functions = links;
        }
        NSError *error = nil;
        pipeline = mac_compute_state(made->sourceKey, key, shape, &error);
        if (!pipeline) {
            *why = [NSString stringWithFormat:@"no Metal pipeline for %@: %@", name, mac_reason(error)];
            return nil;
        }
        made->pipelines[key] = pipeline;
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

// A Metal device can run 2D kernels even when it cannot trace rays.
static vx_result gpu_name(bool rays) {
    @autoreleasepool {
        NSString *why = nil;
        id<MTLDevice> device = mac_device(&why);
        if (!device) return mac_fail(@"%@", why);
        if (rays && !device.supportsRaytracing) return mac_fail(@"%@ cannot trace rays", device.name);
        return mac_text(device.name);
    }
}

vx_result vx_ext_hostGpu(void) { return gpu_name(true); }
vx_result vx_ext_hostGpuCompute(void) { return gpu_name(false); }
