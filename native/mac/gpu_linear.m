// Convert a cropped, associated linear plate to scaled Rec.709 preview bytes.
// Exports and the plate itself keep their original precision.
#import "mac.h"
#include <math.h>

static const char source[] = {
#embed "shaders/gpu_linear.metal"
    , 0};

typedef struct { uint32_t lo, hi; float a, b; } Axis;

static void positions(Axis *out, uint32_t size, uint32_t count) {
    for (uint32_t i = 0; i < count; ++i) {
        double p = (i + 0.5) * size / count - 0.5, lo = floor(p);
        out[i] = (Axis){(uint32_t)fmax(0, lo), (uint32_t)fmin(size - 1, lo + 1),
                        (float)(1 - (p - lo)), (float)(p - lo)};
    }
}

vx_result vx_ext_hostLinearPreview(const uint64_t *plate, uint64_t words,
                                    const uint64_t *box, uint64_t count,
                                    uint8_t *raw, uint64_t bytes) {
    @autoreleasepool {
        if (count != 7 || words < 8) return vx_error("invalid linear preview");
        uint64_t x = box[0], y = box[1], w = box[2], h = box[3], width = box[4], height = box[5];
        if (!w || !h || !width || !height || x >= plate[0] || y >= plate[1] ||
            w > plate[0] - x || h > plate[1] - y || plate[0] > (words - 8) / 4 / plate[1] ||
            w > 8847360 / h || width > 8847360 / height || width > bytes / 4 / height)
            return vx_error("invalid linear preview dimensions");
        NSString *why = nil;
        id<MTLDevice> device = mac_device(&why);
        if (!device) return mac_fail(@"%@", why);
        id<MTLComputePipelineState> kernel = mac_pipeline(@(source), @"linearPreview", &why);
        if (!kernel) return mac_fail(@"%@", why);
        id<MTLBuffer> data = [device newBufferWithLength:16 * w * h options:MTLResourceStorageModeShared];
        id<MTLBuffer> axes = [device newBufferWithLength:sizeof(Axis) * (width + height) options:MTLResourceStorageModeShared];
        id<MTLBuffer> result = [device newBufferWithLength:4 * width * height + 4 options:MTLResourceStorageModeShared];
        if (!data || !axes || !result) return vx_error("not enough memory for a linear preview");
        mac_wake(plate, words);
        for (uint64_t j = 0; j < h; ++j) {
            const uint64_t *row = plate + 8 + ((y + j) * plate[0] + x) * 4;
            float *dest = (float *)data.contents + j * w * 4;
            for (uint64_t i = 0; i < w * 4; ++i) {
                dest[i] = mac_float(row[i]);
                if (!isfinite(dest[i])) return vx_error("nonfinite linear preview sample");
            }
        }
        positions(axes.contents, w, width);
        positions((Axis *)axes.contents + width, h, height);
        uint32_t shape[4] = {(uint32_t)w, (uint32_t)width, box[6] != 0, 0};
        uint32_t *retry = (uint32_t *)result.contents + width * height;
        *retry = 0;
        id<MTLCommandBuffer> work = [mac_queue() commandBuffer];
        id<MTLComputeCommandEncoder> pass = [work computeCommandEncoder];
        if (!pass) return vx_error("cannot start the linear preview");
        [pass setComputePipelineState:kernel];
        [pass setBuffer:data offset:0 atIndex:0];
        [pass setBuffer:axes offset:0 atIndex:1];
        [pass setBuffer:result offset:0 atIndex:2];
        [pass setBytes:shape length:sizeof shape atIndex:3];
        [pass setBuffer:result offset:4 * width * height atIndex:4];
        [pass dispatchThreads:MTLSizeMake(width, height, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        [pass endEncoding];
        [work commit];
        if (!mac_wait(work, @"linear preview", &why)) return mac_fail(@"%@", why);
        if (*retry) return vx_error("signed linear preview needs double precision");
        memcpy(raw, result.contents, 4 * width * height);
        ++mac_solved;
        return mac_ok();
    }
}
