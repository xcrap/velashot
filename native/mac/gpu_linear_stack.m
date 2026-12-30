// Stage decoded HALF plates as they arrive. One dispatch composites the whole
// stack and rounds only at the end. Failures leave the Vela destination intact.
#import "mac.h"
#include <math.h>

static const char source[] = {
#embed "shaders/gpu_linear_stack.metal"
    , 0};

enum { MaxLayers = 8 };
typedef struct { float rgb, coverage, tail; } Gain;
typedef struct { Gain layer[MaxLayers]; uint32_t mode[MaxLayers], count, transparent, pixels; } Stack;

@interface VSLinearStack : NSObject {
@public
    Stack stack;
    NSUInteger staged;
    id<MTLBuffer> data;
}
@end
@implementation VSLinearStack
@end

vx_result vx_ext_hostLinearLayer(const uint64_t *plate, uint64_t words, const uint64_t *spec,
                                 uint64_t count, uint64_t *dest, uint64_t length) {
    @autoreleasepool {
        NSString *key = @"velashot.linear.stack";
        NSMutableDictionary *thread = NSThread.currentThread.threadDictionary;
        VSLinearStack *s = thread[key];
        // Consume any pending stack. A zero layer count cancels the frame
        // after a media read error, releasing the staging buffer immediately.
        [thread removeObjectForKey:key];
        if (count == 6 && !spec[1]) return mac_ok();
        if (count != 6 || spec[1] > MaxLayers || spec[0] >= spec[1] || spec[5] > 3 ||
            words < 12 || words != length || words > 8 + 4 * 8847360 || (words - 8) % 4)
            return vx_error("invalid linear layer");
        NSString *why = nil;
        id<MTLDevice> device = mac_device(&why);
        if (!device) return mac_fail(@"%@", why);
        NSUInteger i = spec[0], layers = spec[1], pixels = (words - 8) / 4;
        if (!i) {
            s = [VSLinearStack new];
            s->stack.count = (uint32_t)layers;
            s->stack.transparent = spec[2] != 0;
            s->stack.pixels = (uint32_t)pixels;
            s->data = [device newBufferWithLength:8 * pixels * layers options:MTLResourceStorageModeShared];
            if (!s->data) return vx_error("not enough memory for a linear stack");
        }
        if (!s || s->staged != i || s->stack.count != layers || s->stack.pixels != pixels)
            return vx_error("linear layers out of order");
        double gain = mac_double(spec[3]);
        s->stack.layer[i] = (Gain){(float)gain, mac_float(spec[4]), (float)(gain - (double)(float)gain)};
        s->stack.mode[i] = (uint32_t)spec[5];
        mac_wake(plate, words);
        __fp16 *out = (__fp16 *)s->data.contents + 4 * pixels * i;
        for (NSUInteger j = 0; j < pixels * 4; ++j) out[j] = (__fp16)mac_double(plate[8 + j]);
        if (++s->staged < layers) {
            thread[key] = s;
            return mac_ok();
        }
        id<MTLComputePipelineState> kernel = mac_pipeline(@(source), @"linearStack", &why);
        if (!kernel) return mac_fail(@"%@", why);
        id<MTLBuffer> result = [device newBufferWithLength:8 * pixels + 4 options:MTLResourceStorageModeShared];
        if (!result) return vx_error("not enough memory for the linear result");
        uint32_t *bad = (uint32_t *)result.contents + 2 * pixels;
        *bad = 0;
        id<MTLCommandBuffer> work = [mac_queue() commandBuffer];
        id<MTLComputeCommandEncoder> pass = [work computeCommandEncoder];
        if (!pass) return vx_error("cannot start the linear stack");
        [pass setComputePipelineState:kernel];
        [pass setBuffer:result offset:0 atIndex:0];
        [pass setBuffer:s->data offset:0 atIndex:1];
        [pass setBytes:&s->stack length:sizeof(Stack) atIndex:2];
        [pass setBuffer:result offset:8 * pixels atIndex:3];
        [pass dispatchThreads:MTLSizeMake(pixels, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [pass endEncoding];
        [work commit];
        if (!mac_wait(work, @"linear stack", &why)) return mac_fail(@"%@", why);
        if (*bad) return vx_error("invalid linear layer values");
        const __fp16 *values = result.contents;
        for (NSUInteger j = 0; j < pixels * 4; ++j) dest[8 + j] = mac_bits(values[j]);
        ++mac_solved;
        return mac_ok();
    }
}
