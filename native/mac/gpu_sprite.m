// Paints sprites for packages/gpusprite with the shaders of shaders/solve_sprite.metal.
// Adapted from Bloodshot's src/mac/particle_mac.m. The GPU blends sprites on a layer.
// In a guarded frame it lays the layer over the canvas too.
#import "mac.h"
#include <math.h>
#include <stdatomic.h>

// As in the shader.
typedef struct { float base[2], part[2], ink[4], axis[2], r, tail; } Dot;
typedef struct { float size[2]; uint32_t additive, spare; } View;
typedef struct { uint64_t left, right, top, bottom; double area; } Box;

enum { LANES = 9, HEAD = 8, MOST = 16384, PART = 8192 };
// A command of many seconds could be cut off, so one pass covers at most this many pixels.
static const double PASS = 2.0e9;

static double held(double x, double low, double high) { return x > low ? (x < high ? x : high) : low; }
static double finer(double a, double b) { return a < b ? a : b; }
static double wider(double a, double b) { return a > b ? a : b; }

// One sprite in pixels: the same lines as in stagepaint.dots, and the box of its pixels.
static Box placed(const uint64_t *s, double streak, double k, double dx, double dy, uint64_t wide, uint64_t high, Dot *to) {
    memset(to, 0, sizeof *to);
    Box none = {UINT64_MAX, 0, UINT64_MAX, 0, 0.0};
    double r = finer(mac_double(s[2]) * k, 1.0e7);
    if (!(r > 0.0)) return none;
    double x = held(mac_double(s[0]), -1.0e15, 1.0e15) * k + dx, y = held(mac_double(s[1]), -1.0e15, 1.0e15) * k + dy;
    double tx = 0.0, ty = 0.0, tail = 0.0;
    if (streak > 0.0) {
        tx = held(mac_double(s[3]) * streak * k, -1.0e7, 1.0e7);
        ty = held(mac_double(s[4]) * streak * k, -1.0e7, 1.0e7);
        tail = sqrt(tx * tx + ty * ty);
    }
    double pad = r + 0.5;
    Box box = {(uint64_t)held(floor(finer(x, x - tx) - pad), 0.0, (double)wide), (uint64_t)held(ceil(wider(x, x - tx) + pad), 0.0, (double)wide),
               (uint64_t)held(floor(finer(y, y - ty) - pad), 0.0, (double)high), (uint64_t)held(ceil(wider(y, y - ty) + pad), 0.0, (double)high), 0.0};
    if (box.left >= box.right || box.top >= box.bottom) return none;
    box.area = tail > 0.0 ? finer((tail + 2.0 * pad) * 2.0 * pad, (double)(box.right - box.left) * (double)(box.bottom - box.top))
                          : (double)(box.right - box.left) * (double)(box.bottom - box.top);
    double thin = finer(2.0 * r, 1.0);
    to->base[0] = (float)floor(x);
    to->base[1] = (float)floor(y);
    to->part[0] = (float)(x - floor(x));
    to->part[1] = (float)(y - floor(y));
    for (int i = 0; i < 4; i++) to->ink[i] = (float)(mac_double(s[5 + i]) * thin);
    to->axis[0] = tail > 0.0 ? (float)(tx / tail) : 1.0f;
    to->axis[1] = tail > 0.0 ? (float)(ty / tail) : 0.0f;
    to->r = (float)r;
    to->tail = (float)tail;
    return box;
}

static id<MTLRenderPipelineState> pipeline(NSString **why) {
    static id<MTLRenderPipelineState> made;
    if (made) return made;
    NSString *source = mac_solver("sprite", why);
    if (!source) return nil;
    MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
    d.vertexFunction = mac_function(source, @"spriteBox", why);
    d.fragmentFunction = d.vertexFunction ? mac_function(source, @"spriteInk", why) : nil;
    if (!d.fragmentFunction) return nil;
    // The shader blends by itself, so that every GPU of Apple can use floats.
    d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA32Float;
    NSError *error = nil;
    made = [mac_device(why) newRenderPipelineStateWithDescriptor:d error:&error];
    if (!made) *why = [NSString stringWithFormat:@"the sprites do not compile: %@", mac_reason(error)];
    return made;
}

static bool bigger(id<MTLBuffer> __strong *buffer, uint64_t bytes) {
    if (!*buffer || (*buffer).length < bytes) {
        *buffer = nil;
        *buffer = [mac_device(NULL) newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    }
    return *buffer != nil;
}

// Lay `dots`, nine words for each as in stagepaint.dots, over a canvas. `view` holds whether
// light adds up, the seconds of a tail, and what turns points into pixels. A canvas that
// this cannot paint stays as it was.
vx_result vx_ext_hostSprites(uint64_t *canvas, uint64_t canvasLen, const uint64_t *dots, uint64_t dotsLen, const uint64_t *view, uint64_t viewLen, const uint64_t *clip, uint64_t clipLen) {
    @autoreleasepool {
        NSString *why = nil;
        id<MTLDevice> device = mac_device(&why);
        if (!device) return mac_fail(@"%@", why);
        if (![device supportsFamily:MTLGPUFamilyApple2]) return mac_fail(@"this GPU cannot blend in a shader");
        uint64_t count = dotsLen / LANES, wide = canvasLen > HEAD ? canvas[0] : 0, high = canvasLen > HEAD ? canvas[1] : 0;
        uint64_t step = canvasLen > HEAD && canvas[4] == 4 ? 4 : 3;
        if (viewLen < 5 || !clipLen || !wide || !high) return mac_fail(@"sprites without a canvas");
        if (wide > MOST || high > MOST) return mac_fail(@"a canvas of %llu x %llu is too large", wide, high);
        if (canvasLen < HEAD + wide * high * step) return mac_fail(@"a canvas with too few words");
        if (!count) return mac_ok();
        id<MTLRenderPipelineState> state = pipeline(&why);
        if (!state) return mac_fail(@"%@", why);

        // A guarded frame gives us its twin. Submit any work on the same
        // queue before using it. The render passes below wait for completion.
        uint64_t slot = viewLen > 5 ? view[5] : 0;
        id<MTLBuffer> twin = mac_canvas(slot);
        static id<MTLComputePipelineState> overlay;
        if (slot) {
            if (!twin || twin.length / 4 < HEAD + wide * high * step) return mac_fail(@"no canvas for sprites");
            if (!overlay) {
                NSString *source = mac_solver("sprite", &why);
                if (source) overlay = mac_pipeline(source, @"spriteOverlay", &why);
                if (!overlay) return mac_fail(@"%@", why);
            }
            mac_send();
        }

        static id<MTLBuffer> placedDots, layer, cut;
        static id<MTLTexture> target;
        if (!bigger(&placedDots, count * sizeof(Dot)) || !bigger(&cut, clipLen * 4)) return mac_fail(@"%llu sprites do not fit in GPU memory", count);
        double streak = mac_double(view[1]), k = mac_double(view[2]), dx = mac_double(view[3]), dy = mac_double(view[4]);
        Dot *to = placedDots.contents;
        uint64_t parts = (count + PART - 1) / PART;
        Box *boxes = malloc(parts * sizeof(Box));
        if (!boxes) return mac_fail(@"no memory for %llu sprites", count);
        dispatch_apply((size_t)parts, DISPATCH_APPLY_AUTO, ^(size_t p) {
            Box all = {UINT64_MAX, 0, UINT64_MAX, 0, 0.0};
            for (uint64_t i = p * PART; i < MIN(count, (p + 1) * (uint64_t)PART); i++) {
                Box b = placed(dots + i * LANES, streak, k, dx, dy, wide, high, to + i);
                all = (Box){MIN(all.left, b.left), MAX(all.right, b.right), MIN(all.top, b.top), MAX(all.bottom, b.bottom), all.area + b.area};
            }
            boxes[p] = all;
        });
        Box all = {UINT64_MAX, 0, UINT64_MAX, 0, 0.0};
        for (uint64_t p = 0; p < parts; p++) {
            Box b = boxes[p];
            all = (Box){MIN(all.left, b.left), MAX(all.right, b.right), MIN(all.top, b.top), MAX(all.bottom, b.bottom), all.area + b.area};
        }
        if (all.left >= all.right || all.top >= all.bottom) {
            free(boxes);
            return mac_ok();
        }
        uint32_t *c = cut.contents;
        for (uint64_t i = 0; i < clipLen; i++) {
            float x = mac_float(clip[i]);
            if (i) memcpy(c + i, &x, 4);
            else c[0] = (uint32_t)clip[0];
        }

        uint64_t across = all.right - all.left, down = all.bottom - all.top;
        if (!target || target.width != wide || target.height != high) {
            MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float width:wide height:high mipmapped:NO];
            d.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
            d.storageMode = MTLStorageModePrivate;
            target = nil;
            target = [device newTextureWithDescriptor:d];
        }
        if (!target || (!twin && !bigger(&layer, across * down * 16))) {
            free(boxes);
            return mac_fail(@"a layer of %llu x %llu does not fit in GPU memory", wide, high);
        }
        View seen = {{(float)wide, (float)high}, view[0] == 1, 0};
        for (uint64_t p = 0; p < parts;) {
            uint64_t first = p;
            double area = 0.0;
            do area += boxes[p++].area; while (p < parts && area + boxes[p].area <= PASS);
            MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
            pass.colorAttachments[0].texture = target;
            pass.colorAttachments[0].loadAction = first ? MTLLoadActionLoad : MTLLoadActionClear;
            pass.colorAttachments[0].storeAction = MTLStoreActionStore;
            pass.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, seen.additive ? 0.0 : 1.0);
            id<MTLCommandBuffer> work = [mac_queue() commandBuffer];
            id<MTLRenderCommandEncoder> draw = [work renderCommandEncoderWithDescriptor:pass];
            if (!draw) {
                free(boxes);
                return mac_fail(@"cannot start a render pass for sprites");
            }
            [draw setRenderPipelineState:state];
            [draw setScissorRect:(MTLScissorRect){all.left, all.top, across, down}];
            [draw setVertexBuffer:placedDots offset:0 atIndex:0];
            [draw setVertexBytes:&seen length:sizeof seen atIndex:1];
            [draw setFragmentBytes:&seen length:sizeof seen atIndex:1];
            [draw setFragmentBuffer:cut offset:0 atIndex:2];
            [draw drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4 instanceCount:MIN(count, p * PART) - first * PART baseInstance:first * PART];
            [draw endEncoding];
            if (p == parts && twin) {
                id<MTLComputeCommandEncoder> finish = [work computeCommandEncoder];
                if (!finish) {
                    free(boxes);
                    return mac_fail(@"cannot blend the sprite layer");
                }
                uint32_t args[] = {(uint32_t)all.left, (uint32_t)all.top, (uint32_t)wide, (uint32_t)step, seen.additive};
                [finish setComputePipelineState:overlay];
                [finish setTexture:target atIndex:0];
                [finish setBuffer:twin offset:0 atIndex:0];
                [finish setBytes:args length:sizeof args atIndex:1];
                NSUInteger group = MIN((NSUInteger)256, overlay.maxTotalThreadsPerThreadgroup);
                [finish dispatchThreads:MTLSizeMake(across, down, 1) threadsPerThreadgroup:MTLSizeMake(MIN(group, (NSUInteger)across), 1, 1)];
                [finish endEncoding];
            } else if (p == parts) {
                id<MTLBlitCommandEncoder> copy = [work blitCommandEncoder];
                if (!copy) {
                    free(boxes);
                    return mac_fail(@"cannot copy the sprite layer");
                }
                [copy copyFromTexture:target sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(all.left, all.top, 0) sourceSize:MTLSizeMake(across, down, 1)
                             toBuffer:layer destinationOffset:0 destinationBytesPerRow:across * 16 destinationBytesPerImage:across * down * 16];
                [copy endEncoding];
            }
            [work commit];
            if (!mac_wait(work, @"painting sprites", &why)) {
                free(boxes);
                return mac_fail(@"%@", why);
            }
        }
        free(boxes);
        mac_solved++;
        if (twin) return mac_ok();

        mac_wake_mut(canvas, canvasLen);
        const float *over = layer.contents;
        dispatch_apply((size_t)down, DISPATCH_APPLY_AUTO, ^(size_t row) {
            const float *l = over + row * across * 4;
            uint64_t *px = canvas + HEAD + ((all.top + row) * wide + all.left) * step;
            for (uint64_t i = 0; i < across; i++, l += 4, px += step) {
                double keep = seen.additive ? 1.0 : l[3];
                for (int j = 0; j < 3; j++) px[j] = mac_bits(mac_double(px[j]) * keep + l[j]);
                if (step == 4) px[3] = mac_bits(finer(mac_double(px[3]) * keep + (seen.additive ? l[3] : 1.0 - l[3]), 1.0));
            }
        });
        return mac_ok();
    }
}
