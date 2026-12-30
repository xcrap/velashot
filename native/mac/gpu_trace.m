// Runs shaders/trace.metal over a World. The pattern of one cached
// acceleration structure and short command buffers follows bloodshot
// src/mac/pathtrace_blas_mac.m and src/mac/pathtrace_exec_mac.m.
#import "mac.h"
#include "trace_abi.h"
#include "surface.h"
#include <math.h>
#include <stdlib.h>

static const char trace_source[] = {
#embed "trace_abi.h"
    , '\n',
#embed "shaders/trace.metal"
    , 0};

// A command buffer that runs for seconds would freeze the screen, and macOS
// stops one that runs for longer.
enum { TILE_SIDE = 768, PATHS_PER_BATCH = 2 << 20, IN_FLIGHT = 3 };

// The scene on the GPU. Consecutive frames of a film mostly share a world.
@interface VelashotScene : NSObject {
@public
    uint64_t key, words;
    id<MTLBuffer> corners, normals, owners, materials;
    id<MTLAccelerationStructure> tree;
}
@end
@implementation VelashotScene
@end

static uint64_t digest(const uint64_t *w, uint64_t n) {
    uint64_t h = 0x9E3779B97F4A7C15ull ^ n;
    for (uint64_t i = 0; i < n; i++) {
        h = (h ^ w[i]) * 0xBF58476D1CE4E5B9ull;
        h ^= h >> 29;
    }
    return h;
}

static bool section(uint64_t base, uint64_t count, uint64_t stride, uint64_t length) {
    return base <= length && count <= (length - base) / stride;
}

// Why the last picture failed: 1 for a feature that only the CPU draws, 2 for a new
// command that made the rest of the picture useless.
enum { REFUSED = 1, STOPPED };
static uint64_t refused;
uint64_t vx_ext_hostGpuRefused(void) { return refused; }
vx_result mac_refuse(NSString *why) {
    refused = REFUSED;
    return mac_fail(@"%@", why);
}
vx_result mac_stop(void) {
    refused = STOPPED;
    return mac_fail(@"a new command stopped the picture");
}

// Words of a material. Header word 10 names it, and 0 stands for the first
// layout of 16.
static uint64_t material_size(const uint64_t *w) { return w[10] ? w[10] : 16; }

// The feature of a material that this tracer does not draw, or nil.
static NSString *unknown_surface(const uint64_t *m, uint64_t size) {
    bool checked[256] = {false};
    for (size_t i = 0; i < sizeof surface_tuning / sizeof *surface_tuning; i++)
        for (int k = 0; k < surface_tuning[i][1]; k++) checked[surface_tuning[i][0] + k] = true;
    for (size_t i = 0; i < sizeof surface_rules / sizeof *surface_rules; i++) {
        const struct SurfaceRule *r = &surface_rules[i];
        for (int k = r->first; k < r->first + r->count; k++) {
            checked[k] = true;
            if ((uint64_t)k < size && m[k] != r->neutral && (!r->when || m[r->when])) return @(r->name);
        }
    }
    for (uint64_t k = 12; k < size; k++)
        if (m[k] && (k >= 256 || !checked[k])) return [NSString stringWithFormat:@"word %llu", k];
    return nil;
}

// What this tracer cannot draw. A feature it does not know must not turn into
// a picture without that feature.
static NSString *unsupported(const uint64_t *w, uint64_t n) {
    refused = 0;
    if (n < 64) return @"the world has no header";
    const uint64_t size = material_size(w);
    if (size < 12 || size > 1 << 16) return [NSString stringWithFormat:@"the world has materials of %llu words", size];
    if (!section(w[0], w[1], 20, n) || !section(w[4], w[5], size, n) || !section(w[6], w[7], 16, n)) return @"the world is cut short";
    for (uint64_t i = 0; i < w[1]; i++)
        if (w[w[0] + i * 20 + 18] >= w[5]) return @"a triangle names a missing material";
    refused = REFUSED;
    if (w[9]) return @"the scene has texture coordinates, vertex colors or tangents";
    if (w[11] || w[12]) return @"the scene has texture maps";
    for (int i = 13; i < 32; i++)
        if (w[i]) return [NSString stringWithFormat:@"the scene uses header word %d", i];
    for (uint64_t i = 0; i < w[5]; i++) {
        NSString *what = unknown_surface(w + w[4] + i * size, size);
        if (what) return [NSString stringWithFormat:@"material %llu uses %@", i, what];
    }
    for (uint64_t i = 0; i < w[1]; i++)
        if (w[w[0] + i * 20 + 19]) return @"a triangle uses word 19";
    refused = 0;
    return nil;
}

// The same for the words of a plan that packages/trace leaves at zero today.
static NSString *unknown_plan(const uint64_t *plan, uint64_t n, uint64_t lights) {
    refused = REFUSED;
    if (n != 64 + lights * 2) return @"the plan has another layout";
    for (int i = 11; i < 64; i++)
        if (plan[i] && (i < 16 || i == 31 || i >= 47)) return [NSString stringWithFormat:@"the plan uses word %d", i];
    refused = 0;
    return nil;
}

static VelashotScene *load_scene(id<MTLDevice> device, const uint64_t *w, uint64_t n, NSString **why) {
    static VelashotScene *held;
    uint64_t key = digest(w, n);
    if (held && held->key == key && held->words == n) return held;
    held = nil;
    if ((*why = unsupported(w, n))) return nil;
    VelashotScene *s = [VelashotScene new];
    s->key = key;
    s->words = n;
    uint64_t count = w[1], solid = MAX(count, 1ull);
    const MTLResourceOptions shared = MTLResourceStorageModeShared;
    s->corners = [device newBufferWithLength:solid * 36 options:shared];
    s->normals = [device newBufferWithLength:solid * 36 options:shared];
    s->owners = [device newBufferWithLength:solid * 4 options:shared];
    s->materials = [device newBufferWithLength:MAX(w[5], 1ull) * sizeof(struct TraceMaterial) options:shared];
    if (!s->corners || !s->normals || !s->owners || !s->materials) {
        *why = @"the scene does not fit in GPU memory";
        return nil;
    }
    float *corners = s->corners.contents, *normals = s->normals.contents;
    uint32_t *owners = s->owners.contents;
    for (uint64_t i = 0; i < count; i++) {
        const uint64_t *t = w + w[0] + i * 20;
        for (int k = 0; k < 9; k++) {
            corners[i * 9 + k] = mac_float(t[k]);
            normals[i * 9 + k] = mac_float(t[9 + k]);
        }
        owners[i] = (uint32_t)t[18];
    }
    struct TraceMaterial *materials = s->materials.contents;
    for (uint64_t i = 0; i < w[5]; i++) {
        float *to = (float *)&materials[i];
        for (int k = 0; k < 12; k++) to[k] = mac_float(w[w[4] + i * material_size(w) + k]);
    }
    MTLPrimitiveAccelerationStructureDescriptor *shape = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
    MTLAccelerationStructureTriangleGeometryDescriptor *triangles = [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
    triangles.vertexBuffer = s->corners;
    triangles.vertexStride = 12;
    triangles.vertexFormat = MTLAttributeFormatFloat3;
    // An empty world gets one triangle without a surface, which no ray hits.
    triangles.triangleCount = solid;
    triangles.opaque = YES;
    shape.geometryDescriptors = @[triangles];
    MTLAccelerationStructureSizes sizes = [device accelerationStructureSizesWithDescriptor:shape];
    s->tree = [device newAccelerationStructureWithSize:sizes.accelerationStructureSize];
    id<MTLBuffer> scratch = [device newBufferWithLength:MAX(sizes.buildScratchBufferSize, 1ul) options:MTLResourceStorageModePrivate];
    if (!s->tree || !scratch) {
        *why = @"the ray tracing structure does not fit in GPU memory";
        return nil;
    }
    id<MTLCommandBuffer> work = [mac_queue() commandBuffer];
    id<MTLAccelerationStructureCommandEncoder> encoder = [work accelerationStructureCommandEncoder];
    [encoder buildAccelerationStructure:s->tree descriptor:shape scratchBuffer:scratch scratchBufferOffset:0];
    [encoder endEncoding];
    [work commit];
    if (!mac_wait(work, @"building the ray tracing structure", why)) return nil;
    held = s;
    return s;
}

static struct TraceCamera camera(const uint64_t *c) {
    struct TraceCamera out;
    float *to = (float *)&out;
    for (int i = 0; i < 16; i++) to[i] = mac_float(c[i]);
    return out;
}

static void dispatch(id<MTLComputeCommandEncoder> encoder, id<MTLComputePipelineState> pipeline, NSUInteger w, NSUInteger h) {
    [encoder setComputePipelineState:pipeline];
    [encoder dispatchThreads:MTLSizeMake(w, h, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
}

// How often this process took something from the GPU: pictures, steps of a simulation, sprites.
static uint64_t pictures;
uint64_t vx_ext_hostGpuPictures(void) { return pictures + mac_solved; }

// The film that the denoiser starts from, in the 18 words of trace.pixel: both
// lobes with their variances, normal, tint, depth, roughness, second hit, id. With 26,
// `means` adds albedo, roughness, normal and depth over all samples.
enum { FILM_WORDS = 18, FILM_AND_MEANS = 26 };
static bool raw_film(uint64_t *film, uint64_t size, const float *lobes, const struct TraceGuide *guides, const float *means, uint64_t pixels) {
    for (uint64_t i = 0; i < pixels; i++) {
        const struct TraceGuide *g = guides + i;
        const float *from = lobes + i * 8;
        const float rest[9] = {g->normal[0], g->normal[1], g->normal[2], g->tint[0], g->tint[1], g->tint[2], g->depth, g->rough, g->second};
        for (int k = 0; k < 8; k++) if (!isfinite(from[k])) return false;
        for (int k = 0; k < 9; k++) if (!isfinite(rest[k])) return false;
    }
    for (uint64_t i = 0; i < pixels; i++) {
        const struct TraceGuide *g = guides + i;
        uint64_t *to = film + i * size;
        for (int k = 0; k < 8; k++) to[k] = mac_bits(lobes[i * 8 + k]);
        for (int k = 0; k < 3; k++) {
            to[8 + k] = mac_bits(g->normal[k]);
            to[11 + k] = mac_bits(g->tint[k]);
        }
        to[14] = mac_bits(g->depth);
        to[15] = mac_bits(g->rough);
        to[16] = mac_bits(g->second);
        to[17] = g->id;
        if (size == FILM_WORDS) continue;
        // The share of the samples that hit anything comes after the albedo.
        const float *mean = means + i * 4, share = mean[3];
        for (int k = 0; k < 3; k++) {
            to[18 + k] = mac_bits(mean[k]);
            to[22 + k] = mac_bits(g->normal[k] * share);
        }
        to[21] = mac_bits(share > 0 ? g->rough * share - (1 - share) : -1);
        to[25] = mac_bits(share > 0 ? g->depth * share + 60000 * (1 - share) : 60000);
    }
    return true;
}

// Trace a plan of packages/trace into a canvas. `tune` holds the firefly limit
// and the three spreads of the denoiser, as doubles. A fifth word that is not
// zero asks for that many words a pixel of the film before the denoiser instead, without
// a header.
vx_result vx_ext_hostGpuTrace(uint64_t *canvas, uint64_t canvasLen, const uint64_t *world, uint64_t worldLen,
                              const uint64_t *plan, uint64_t planLen, const uint64_t *lut, uint64_t lutLen,
                              const uint64_t *digits, uint64_t digitsLen, const uint64_t *tune, uint64_t tuneLen) {
    @autoreleasepool {
        NSString *why = nil;
        refused = 0;
        id<MTLDevice> device = mac_device(&why);
        if (!device) return mac_fail(@"%@", why);
        if (!device.supportsRaytracing) return mac_fail(@"%@ cannot trace rays", device.name);
        // packages/gpuwide sends a longer plan than packages/gpu.
        if (worldLen >= 64 && world[13] && planLen >= 192 && tuneLen >= 5 && (tuneLen >= 5 + 24 || tune[4] >= 2)) {
            return mac_wide(canvas, canvasLen, world, worldLen, plan, planLen, lut, lutLen, digits, digitsLen, tune, tuneLen, &pictures);
        }
        if (planLen < 64 || tuneLen < 4 || lutLen < 28 * 28 * 2) return mac_fail(@"the render plan is cut short");
        const uint64_t width = plan[0], height = plan[1], samples = plan[2];
        const uint64_t raw = tuneLen > 4 ? tune[4] : 0;
        if (raw && raw != FILM_WORDS && raw != FILM_AND_MEANS) return mac_fail(@"a film has %d or %d words a pixel", FILM_WORDS, FILM_AND_MEANS);
        const uint64_t passes = raw ? 1 : plan[6];
        if (!width || !height || width > 16384 || height > 16384) return mac_fail(@"the picture must be from 1 to 16384 pixels wide and high");
        const uint64_t pixels = width * height;
        if (raw && canvasLen != pixels * raw) return mac_fail(@"the film does not match the plan");
        if (!raw && (canvasLen < 8 + pixels * 3 || canvas[0] != width || canvas[1] != height)) return mac_fail(@"the canvas does not match the plan");
        if (!samples || samples > UINT32_MAX || plan[3] > 1024 || passes > 8) return mac_fail(@"the plan asks for too many samples, bounces or passes");
        const uint64_t net = MIN(samples, (uint64_t)TRACE_NET);
        if (digitsLen < net * TRACE_AXES) return mac_fail(@"the sample table is cut short");
        VelashotScene *scene = load_scene(device, world, worldLen, &why);
        if (!scene) return mac_fail(@"%@", why);
        const uint64_t lights = world[7];
        if (planLen < 64 + lights * 2) return mac_fail(@"the light table is cut short");
        if ((why = unknown_plan(plan, planLen, lights))) return mac_fail(@"%@", why);
        // A held frame asks for the same picture again.
        static id<MTLBuffer> last;
        static uint64_t lastKey;
        const uint64_t key = digest(plan, planLen) ^ digest(tune, tuneLen) * 3 ^ scene->key * 5;
        if (!raw && last && lastKey == key && last.length == pixels * 12) {
            if (!mac_canvas_rgb(canvas, canvasLen, last)) {
                const float *from = last.contents;
                for (uint64_t i = 0; i < pixels * 3; i++) canvas[8 + i] = mac_bits(from[i]);
            }
            pictures++;
            return mac_ok();
        }

        // This frame is a cache miss. Release stale pixels before allocating the next frame.
        last = nil;
        NSString *source = @(trace_source);
        id<MTLComputePipelineState> paths = mac_pipeline(source, @"trace_paths", &why);
        id<MTLComputePipelineState> resolve = paths ? mac_pipeline(source, @"trace_resolve", &why) : nil;
        id<MTLComputePipelineState> denoise = resolve ? mac_pipeline(source, @"trace_denoise", &why) : nil;
        if (!denoise) return mac_fail(@"%@", why);

        struct TraceParams p = {
            .width = (uint32_t)width, .height = (uint32_t)height, .samples = (uint32_t)samples, .bounces = (uint32_t)plan[3],
            .seedLow = (uint32_t)plan[4], .seedHigh = (uint32_t)(plan[4] >> 32), .lights = (uint32_t)lights, .passes = (uint32_t)passes, .means = raw == FILM_AND_MEANS,
            .exposure = mac_float(plan[5]), .env = {mac_float(plan[7]), mac_float(plan[8]), mac_float(plan[9])},
            .firefly = mac_float(tune[0]), .normalSpread = mac_float(tune[1]), .depthSpread = mac_float(tune[2]), .coverage = mac_float(tune[3]),
            .open = camera(plan + 16), .close = camera(plan + 32),
        };
        const MTLResourceOptions shared = MTLResourceStorageModeShared, own = MTLResourceStorageModePrivate;
        const uint64_t tileW = MIN(width, (uint64_t)TILE_SIDE), tileH = MIN(height, (uint64_t)TILE_SIDE);
        id<MTLBuffer> lamps = [device newBufferWithLength:MAX(lights, 1ull) * sizeof(struct TraceLight) options:shared];
        id<MTLBuffer> table = [device newBufferWithLength:28 * 28 * 8 options:shared];
        id<MTLBuffer> points = [device newBufferWithLength:net * TRACE_AXES * 2 options:shared];
        id<MTLBuffer> states = [device newBufferWithLength:tileW * tileH * sizeof(struct TraceState) options:own];
        id<MTLBuffer> lobes = [device newBufferWithLength:passes ? pixels * 32 : 32 options:raw ? shared : own];
        id<MTLBuffer> next = [device newBufferWithLength:passes > 1 ? pixels * 32 : 32 options:own];
        id<MTLBuffer> guides = [device newBufferWithLength:passes ? pixels * sizeof(struct TraceGuide) : 64 options:raw ? shared : own];
        id<MTLBuffer> invalid = [device newBufferWithLength:4 options:shared];
        if (!invalid) return mac_fail(@"no memory for trace validation");
        id<MTLBuffer> out = [device newBufferWithLength:pixels * (raw ? 16 : 12) options:shared];
        if (!lamps || !table || !points || !states || !lobes || !next || !guides || !out) return mac_fail(@"a %llu x %llu picture does not fit in GPU memory", width, height);
        for (uint64_t i = 0; i < lights; i++) {
            float *to = (float *)lamps.contents + i * (sizeof(struct TraceLight) / 4);
            for (int k = 0; k < 16; k++) to[k] = mac_float(world[world[6] + i * 16 + k]);
            to[16] = mac_float(plan[64 + i * 2]);
            to[17] = mac_float(plan[65 + i * 2]);
        }
        for (int i = 0; i < 28 * 28 * 2; i++) ((float *)table.contents)[i] = mac_float(lut[i]);
        for (uint64_t i = 0; i < net * TRACE_AXES; i++) ((uint16_t *)points.contents)[i] = (uint16_t)digits[i];

        id<MTLCommandQueue> queue = mac_queue();
        NSMutableArray<id<MTLCommandBuffer>> *flight = [NSMutableArray new];
        for (uint64_t y = 0; y < height; y += TILE_SIDE)
            for (uint64_t x = 0; x < width; x += TILE_SIDE) {
                struct TraceTile tile = {
                    .x = (uint32_t)x, .y = (uint32_t)y,
                    .width = (uint32_t)MIN(width - x, (uint64_t)TILE_SIDE), .height = (uint32_t)MIN(height - y, (uint64_t)TILE_SIDE),
                };
                const uint64_t batch = MAX(1ull, (uint64_t)PATHS_PER_BATCH / ((uint64_t)tile.width * tile.height));
                for (uint64_t from = 0; from < samples; from += batch) {
                    if (mac_called()) {
                        for (id<MTLCommandBuffer> work in flight) [work waitUntilCompleted];
                        return mac_stop();
                    }
                    tile.first = (uint32_t)from;
                    tile.count = (uint32_t)MIN(batch, samples - from);
                    id<MTLCommandBuffer> work = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> encoder = [work computeCommandEncoder];
                    [encoder setBytes:&p length:sizeof p atIndex:0];
                    [encoder setBytes:&tile length:sizeof tile atIndex:1];
                    [encoder setBuffer:scene->corners offset:0 atIndex:2];
                    [encoder setBuffer:scene->normals offset:0 atIndex:3];
                    [encoder setBuffer:scene->owners offset:0 atIndex:4];
                    [encoder setBuffer:scene->materials offset:0 atIndex:5];
                    [encoder setBuffer:lamps offset:0 atIndex:6];
                    [encoder setBuffer:table offset:0 atIndex:7];
                    [encoder setBuffer:points offset:0 atIndex:8];
                    [encoder setAccelerationStructure:scene->tree atBufferIndex:9];
                    [encoder setBuffer:states offset:0 atIndex:10];
                    dispatch(encoder, paths, tile.width, tile.height);
                    [encoder endEncoding];
                    if (from + batch >= samples) {
                        encoder = [work computeCommandEncoder];
                        [encoder setBytes:&p length:sizeof p atIndex:0];
                        [encoder setBytes:&tile length:sizeof tile atIndex:1];
                        [encoder setBuffer:states offset:0 atIndex:2];
                        [encoder setBuffer:lobes offset:0 atIndex:3];
                        [encoder setBuffer:guides offset:0 atIndex:4];
                        [encoder setBuffer:out offset:0 atIndex:5];
                        [encoder setBuffer:invalid offset:0 atIndex:6];
                        dispatch(encoder, resolve, tile.width, tile.height);
                        [encoder endEncoding];
                    }
                    [work commit];
                    [flight addObject:work];
                    if (flight.count >= IN_FLIGHT) {
                        if (!mac_wait(flight[0], @"tracing", &why)) return mac_fail(@"%@", why);
                        [flight removeObjectAtIndex:0];
                    }
                }
            }
        for (uint64_t pass = 0; pass < passes && !raw; pass++) {
            struct TraceTile tile = {.width = (uint32_t)width, .height = (uint32_t)height, .pass = (uint32_t)pass, .last = pass + 1 == passes};
            id<MTLCommandBuffer> work = [queue commandBuffer];
            id<MTLComputeCommandEncoder> encoder = [work computeCommandEncoder];
            [encoder setBytes:&p length:sizeof p atIndex:0];
            [encoder setBytes:&tile length:sizeof tile atIndex:1];
            [encoder setBuffer:lobes offset:0 atIndex:2];
            [encoder setBuffer:guides offset:0 atIndex:3];
            [encoder setBuffer:next offset:0 atIndex:4];
            [encoder setBuffer:out offset:0 atIndex:5];
            [encoder setBuffer:invalid offset:0 atIndex:6];
            dispatch(encoder, denoise, width, height);
            [encoder endEncoding];
            [work commit];
            [flight addObject:work];
            id<MTLBuffer> swap = lobes;
            lobes = next;
            next = swap;
        }
        for (id<MTLCommandBuffer> work in flight)
            if (!mac_wait(work, @"tracing", &why)) return mac_fail(@"%@", why);
        if (raw) {
            if (!raw_film(canvas, raw, lobes.contents, guides.contents, out.contents, pixels)) return mac_fail(@"the GPU returned a pixel that is not a number");
            pictures++;
            return mac_ok();
        }
        if (*(uint32_t *)invalid.contents) return mac_fail(@"the GPU returned a pixel that is not a number");
        if (!mac_canvas_rgb(canvas, canvasLen, out)) {
            const float *from = out.contents;
            for (uint64_t i = 0; i < pixels * 3; i++) canvas[8 + i] = mac_bits(from[i]);
        }
        last = out;
        lastKey = key;
        pictures++;
        return mac_ok();
    }
}
