// Runs shaders/wide.metal over a World of packages/worldwide. The path
// tracer and auxiliary passes share the scene and acceleration structures.
#import "mac.h"
#include "wide_abi.h"
#include "wide_pace.h"
#include "wide_upload.h"
#include <math.h>
#include <stdlib.h>

static const char wide_source[] = {
#embed "wide_abi.h"
    , '\n',
#embed "shaders/wide.metal"
    , 0};

// The World header and the records of an object, as packages/worldwide has them.
enum {
    KIND = 0, MATERIAL = 1, MASK = 2, FIRST = 3, COUNT = 4, POSES = 6, KEYS = 7, SWEEPS = 8, SPECIAL = 11, OBJECT_SIZE = 64,
    TRIANGLE = 20, BALL = 20, EXTRA_CLOSE = 43, HAS_ALPHA = 2, HAS_MASKS = 4, PER_TRIANGLE = 0xFFFFFFFF, INDEX_BITS = 4095,
};
static const uint64_t volume_flag = 1ull << 40;

// A command buffer that runs for long would freeze the screen. This one aims at
// a sixth of a second.
static const double aim = 0.16;

@interface VelashotWide : NSObject {
@public
    uint64_t key, length, cutouts, pathCap, pathSamples, pathBounces;
    uint64_t mapStart, mapLength, mapKey;
    uint32_t motion;    // Transform keys, primitive motion, or both
    bool tests;         // Holes or balls
    id<MTLBuffer> words, placed, order;
    id<MTLAccelerationStructure> tree;
    NSMutableArray<id<MTLAccelerationStructure>> *parts;
}
@end
@implementation VelashotWide
@end

static id<MTLBuffer> upload(id<MTLDevice> device, const uint64_t *w, uint64_t n) {
    id<MTLBuffer> b = [device newBufferWithLength:MAX(n, 1ull) * 4 options:MTLResourceStorageModeShared];
    if (b) wide_copy(b.contents, w, n);
    return b;
}

static bool within(uint64_t base, uint64_t count, uint64_t stride, uint64_t length) {
    return base <= length && count <= (length - base) / stride;
}

static NSString *broken(const uint64_t *w, uint64_t n) {
    if (n < 64 || n > UINT32_MAX) return @"the world has no header or more words than the GPU can count";
    if (w[0] != 64 || !within(64, w[23], TRIANGLE, n) || w[1] > w[23] || !within(w[14], w[15], OBJECT_SIZE, n) || !within(w[4], w[5], w[10], n) ||
        !within(w[20], w[21], BALL, n) || (w[9] && !within(w[9], w[23], w[16], n))) return @"the world is cut short";
    for (uint64_t i = 0; i < w[15]; i++) {
        const uint64_t *o = w + w[14] + i * OBJECT_SIZE;
        if (!within(w[22] + o[POSES] * 12, o[KEYS] < 2 ? 1 : o[KEYS], 12, n)) return @"the world is cut short";
        if (o[KIND] == 1 && (o[FIRST] > w[23] || o[COUNT] > w[23] - o[FIRST])) return @"an object names missing triangles";
        if (o[KIND] == 2 && (o[FIRST] > w[21] || o[COUNT] > w[21] - o[FIRST])) return @"an object names missing balls";
        if (o[MATERIAL] != PER_TRIANGLE && o[MATERIAL] >= w[5]) return @"an object names a missing material";
    }
    for (uint64_t i = 0; i < w[23]; i++)
        if (w[64 + i * TRIANGLE + 18] >= w[5]) return @"a triangle names a missing material";
    return nil;
}

// Whether the alpha map of a material can cut a hole.
static uint64_t alpha_word;
static bool cuts(const uint64_t *w, uint64_t look) { return w[9] && w[w[4] + look * w[10] + alpha_word]; }

static MTLAccelerationStructureGeometryDescriptor *mesh(id<MTLBuffer> open, id<MTLBuffer> close, uint64_t offset, uint64_t count) {
    if (close) {
        MTLAccelerationStructureMotionTriangleGeometryDescriptor *g = [MTLAccelerationStructureMotionTriangleGeometryDescriptor descriptor];
        MTLMotionKeyframeData *a = [MTLMotionKeyframeData data], *b = [MTLMotionKeyframeData data];
        a.buffer = open;
        b.buffer = close;
        a.offset = b.offset = offset * 36;
        g.vertexBuffers = @[a, b];
        g.vertexStride = 12;
        g.vertexFormat = MTLAttributeFormatFloat3;
        g.triangleCount = count;
        return g;
    }
    MTLAccelerationStructureTriangleGeometryDescriptor *g = [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
    g.vertexBuffer = open;
    g.vertexBufferOffset = offset * 36;
    g.vertexStride = 12;
    g.vertexFormat = MTLAttributeFormatFloat3;
    g.triangleCount = count;
    return g;
}

static id<MTLAccelerationStructure> grow(id<MTLDevice> device, id<MTLCommandBuffer> work, MTLAccelerationStructureDescriptor *shape) {
    MTLAccelerationStructureSizes sizes = [device accelerationStructureSizesWithDescriptor:shape];
    id<MTLAccelerationStructure> tree = [device newAccelerationStructureWithSize:sizes.accelerationStructureSize];
    id<MTLBuffer> scratch = [device newBufferWithLength:MAX(sizes.buildScratchBufferSize, 1ul) options:MTLResourceStorageModePrivate];
    if (!tree || !scratch) return nil;
    id<MTLAccelerationStructureCommandEncoder> encoder = [work accelerationStructureCommandEncoder];
    [encoder buildAccelerationStructure:tree descriptor:shape scratchBuffer:scratch scratchBufferOffset:0];
    [encoder endEncoding];
    return tree;
}

static MTLPrimitiveAccelerationStructureDescriptor *one(MTLAccelerationStructureGeometryDescriptor *g, bool sweeps) {
    MTLPrimitiveAccelerationStructureDescriptor *d = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
    d.geometryDescriptors = @[g];
    if (sweeps) {
        d.motionKeyframeCount = 2;
        d.motionStartTime = 0;
        d.motionEndTime = 1;
    }
    return d;
}

static MTLPackedFloat4x3 pose(const uint64_t *w, uint64_t at) {
    MTLPackedFloat4x3 m;
    for (int c = 0; c < 4; c++)
        for (int r = 0; r < 3; r++) m.columns[c].elements[r] = mac_float(w[at + c * 3 + r]);
    return m;
}

static VelashotWide *load(id<MTLDevice> device, const uint64_t *w, uint64_t n, NSString **why) {
    static VelashotWide *held;
    if (n < 64 || n > UINT32_MAX || (w[11] && (w[11] >= n || !w[12] || w[12] > n - w[11] || w[w[11]] >= w[12]))) {
        *why = @"invalid scene map table";
        return nil;
    }
    // Key large map banks separately so changes to lights, transforms or
    // geometry can leave their packed pixels in the shared Metal allocation.
    uint64_t start = w[11] && w[12] >= WIDE_CHUNK ? w[11] : n;
    uint64_t size = start == n ? 0 : w[12], end = start + size;
    uint64_t mapKey = size ? wide_digest(w + start, size) : 0;
    uint64_t key = wide_digest(w, start);
    if (end < n) key = digest((uint64_t[]){key, wide_digest(w + end, n - end)}, 2);
    bool same = held && held->length == n && held->mapStart == start && held->mapLength == size && held->mapKey == mapKey;
    if (same && held->key == key) return held;
    id<MTLBuffer> reuse = same && size ? held->words : nil;
    held = nil;
    if ((*why = broken(w, n))) return nil;
    VelashotWide *s = [VelashotWide new];
    s->key = key;
    s->length = n;
    s->mapStart = start;
    s->mapLength = size;
    s->mapKey = mapKey;
    if (reuse) {
        // The last tracing command completed before returning its readback.
        s->words = reuse;
        uint32_t *to = reuse.contents;
        wide_copy(to, w, start);
        wide_copy(to + end, w + end, n - end);
    } else {
        s->words = upload(device, w, n);
    }
    *why = @"the scene does not fit in GPU memory";
    if (!s->words) return nil;
    // The mark of a volume in the table of maps does not fit in 32 bits.
    if (w[11] && !reuse)
        for (uint64_t i = 1; i <= w[w[11]]; i++) {
            const uint64_t at = w[w[11] + i];
            ((uint32_t *)s->words.contents)[w[11] + i] = (uint32_t)(at >= volume_flag ? at - volume_flag : at);
        }
    const uint64_t count = w[23], solid = MAX(count, 1ull);
    bool sweeps = false;
    for (uint64_t i = 0; i < w[15]; i++) {
        const uint64_t *o = w + w[14] + i * OBJECT_SIZE;
        if (!o[MASK] || !o[COUNT]) continue;
        if (o[KIND] == 1 && o[SWEEPS]) sweeps = true;
        if (o[KIND] && o[KEYS] > 1) s->motion |= WIDE_TRANSFORMS;
        if (o[KIND] == 2) {
            s->tests = true;
            // A droplet drifts inside a fixed box. Its intersection function
            // needs the shutter time, but the box needs no transform keys.
            for (uint64_t j = 0; j < o[COUNT] && !sweeps && !(s->motion & WIDE_PRIMITIVES); j++) {
                const uint64_t *b = w + w[20] + (o[FIRST] + j) * BALL;
                if ((b[5] | b[6] | b[7]) << 1) s->motion |= WIDE_PRIMITIVES;
            }
        }
    }
    if (sweeps) s->motion |= WIDE_PRIMITIVES;
    const MTLResourceOptions shared = MTLResourceStorageModeShared;
    id<MTLBuffer> open = [device newBufferWithLength:solid * 36 options:shared];
    id<MTLBuffer> close = sweeps ? [device newBufferWithLength:solid * 36 options:shared] : nil;
    id<MTLBuffer> grouped = [device newBufferWithLength:MAX(w[1], 1ull) * 36 options:shared];
    s->order = [device newBufferWithLength:MAX(w[1], 1ull) * 4 options:shared];
    if (!open || !grouped || !s->order || (sweeps && !close)) return nil;
    for (uint64_t i = 0; i < count * 9; i++) {
        const uint64_t t = i / 9, k = i % 9;
        ((float *)open.contents)[i] = mac_float(w[64 + t * TRIANGLE + k]);
        if (sweeps) ((float *)close.contents)[i] = mac_float(w[w[9] + t * w[16] + EXTRA_CLOSE + k]);
    }

    // Placed meshes, one structure for each kind of rays that sees them.
    id<MTLCommandBuffer> work = [mac_queue() commandBuffer];
    s->parts = [NSMutableArray new];
    NSMutableArray<NSNumber *> *kinds = [NSMutableArray new];
    NSMutableData *records = [NSMutableData new], *instances = [NSMutableData new];
    NSMutableData *poses = (s->motion & WIDE_TRANSFORMS) ? [NSMutableData new] : nil;
    // All placements in a tree use the same descriptor layout. A deforming
    // mesh can still have a fixed transform stored inline in its descriptor.
    void (^add)(uint64_t, uint32_t, bool, struct WidePlaced) = ^(uint64_t part, uint32_t mask, bool opaque, struct WidePlaced at) {
        const MTLAccelerationStructureInstanceOptions how = opaque ? MTLAccelerationStructureInstanceOptionOpaque : MTLAccelerationStructureInstanceOptionNonOpaque;
        const uint64_t from = at.object == WIDE_NONE ? 0 : w[22] + w[w[14] + at.object * OBJECT_SIZE + POSES] * 12;
        MTLPackedFloat4x3 same = {.columns = {{{{1, 0, 0}}}, {{{0, 1, 0}}}, {{{0, 0, 1}}}, {{{0, 0, 0}}}}};
        if (poses) {
            const uint32_t keys = at.object == WIDE_NONE ? 1 : (uint32_t)MAX(w[w[14] + at.object * OBJECT_SIZE + KEYS], 1ull);
            MTLAccelerationStructureMotionInstanceDescriptor descriptor = {
                .options = how, .mask = mask, .accelerationStructureIndex = (uint32_t)part,
                .motionTransformsStartIndex = (uint32_t)(poses.length / sizeof same), .motionTransformsCount = keys,
                .motionStartBorderMode = MTLMotionBorderModeClamp, .motionEndBorderMode = MTLMotionBorderModeClamp, .motionStartTime = 0, .motionEndTime = 1};
            for (uint32_t k = 0; k < keys; k++) {
                MTLPackedFloat4x3 m = from ? pose(w, from + k * 12) : same;
                [poses appendBytes:&m length:sizeof m];
            }
            [instances appendBytes:&descriptor length:sizeof descriptor];
        } else {
            MTLAccelerationStructureInstanceDescriptor descriptor = {
                .transformationMatrix = from ? pose(w, from) : same, .options = how, .mask = mask, .accelerationStructureIndex = (uint32_t)part};
            [instances appendBytes:&descriptor length:sizeof descriptor];
        }
        [records appendBytes:&at length:sizeof at];
    };
    if (w[1]) {
        NSMutableDictionary<NSNumber *, NSMutableData *> *groups = [NSMutableDictionary new];
        uint64_t lastCutout = UINT64_MAX;
        for (uint64_t i = 0; i < w[1]; i++) {
            const uint64_t *t = w + 64 + i * TRIANGLE, *o = w + w[14] + t[19] * OBJECT_SIZE;
            if (!o[MASK]) continue;
            const uint64_t look = o[MATERIAL] == PER_TRIANGLE ? t[18] : o[MATERIAL];
            const bool hole = cuts(w, look);
            if (hole && lastCutout != t[19]) {
                lastCutout = t[19];
                ++s->cutouts;
            }
            NSNumber *kind = @((o[MASK] & UINT32_MAX) << 1 | (hole ? 1 : 0));
            if (!groups[kind]) {
                groups[kind] = [NSMutableData new];
                [kinds addObject:kind];
            }
            const uint32_t id = (uint32_t)i;
            [groups[kind] appendBytes:&id length:4];
        }
        uint64_t from = 0;
        for (NSNumber *kind in kinds) {
            const uint32_t *list = groups[kind].bytes;
            const uint64_t m = groups[kind].length / 4;
            for (uint64_t i = 0; i < m; i++) {
                ((uint32_t *)s->order.contents)[from + i] = list[i];
                memcpy((float *)grouped.contents + (from + i) * 9, (float *)open.contents + (uint64_t)list[i] * 9, 36);
            }
            const bool holes = kind.unsignedLongLongValue & 1;
            s->tests |= holes;
            id<MTLAccelerationStructure> part = grow(device, work, one(mesh(grouped, nil, from, m), false));
            if (!part) return nil;
            [s->parts addObject:part];
            add(s->parts.count - 1, (uint32_t)(kind.unsignedLongLongValue >> 1), !holes, (struct WidePlaced){WIDE_NONE, 0, (uint32_t)from, 0});
            from += m;
        }
    }
    // Objects of their own. Those that show the same triangles share a structure.
    NSMutableDictionary<NSNumber *, NSNumber *> *known = [NSMutableDictionary new];
    id<MTLBuffer> boxes = [device newBufferWithLength:MAX(w[21], 1ull) * 24 options:shared];
    if (!boxes) return nil;
    for (uint64_t i = 0; i < w[21]; i++) {
        const uint64_t *b = w + w[20] + i * BALL;
        const double r = mac_double(b[3]) * MAX(1.0, mac_double(b[8]));
        for (int k = 0; k < 3; k++) {
            const double c = mac_double(b[k]), reach = r + 0.5 * fabs(mac_double(b[5 + k])) + 1.0e-6 * (fabs(c) + r);
            ((float *)boxes.contents)[i * 6 + k] = (float)(c - reach);
            ((float *)boxes.contents)[i * 6 + 3 + k] = (float)(c + reach);
        }
    }
    for (uint64_t i = 0; i < w[15]; i++) {
        const uint64_t *o = w + w[14] + i * OBJECT_SIZE;
        if (!o[KIND] || !o[COUNT] || !o[MASK]) continue;
        const uint64_t at = w[22] + o[POSES] * 12;
        double m[9];
        for (int k = 0; k < 9; k++) m[k] = mac_double(w[at + k]);
        const double det = m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6]) + m[2] * (m[3] * m[7] - m[4] * m[6]);
        // No ray meets an object that is squashed flat.
        if (o[KEYS] < 2 && fabs(det) < 1.0e-30) continue;
        // The validated world fits in 32-bit words. Each triangle or ball
        // costs 20 words, so two low bits are free for its geometry type.
        // Repeated placements share a part regardless of their transforms.
        const uint64_t type = o[KIND] == 2 ? 2 : (o[SWEEPS] != 0);
        NSNumber *shape = @((o[FIRST] << 32) | (o[COUNT] << 2) | type);
        NSNumber *index = known[shape];
        if (!index) {
            MTLAccelerationStructureGeometryDescriptor *g;
            if (o[KIND] == 2) {
                MTLAccelerationStructureBoundingBoxGeometryDescriptor *b = [MTLAccelerationStructureBoundingBoxGeometryDescriptor descriptor];
                b.boundingBoxBuffer = boxes;
                b.boundingBoxBufferOffset = o[FIRST] * 24;
                b.boundingBoxCount = o[COUNT];
                b.intersectionFunctionTableOffset = 1;
                g = b;
            } else g = mesh(open, o[SWEEPS] ? close : nil, o[FIRST], o[COUNT]);
            id<MTLAccelerationStructure> part = grow(device, work, one(g, o[KIND] == 1 && o[SWEEPS]));
            if (!part) return nil;
            [s->parts addObject:part];
            index = @(s->parts.count - 1);
            known[shape] = index;
        }
        bool holes = false;
        if (o[KIND] == 1) {
            if (o[MATERIAL] != PER_TRIANGLE) holes = cuts(w, o[MATERIAL]);
            else for (uint64_t k = 0; k < o[COUNT] && !holes; k++) holes = cuts(w, w[64 + (o[FIRST] + k) * TRIANGLE + 18]);
        }
        s->tests |= holes;
        s->cutouts += holes;
        const uint64_t first = o[KIND] == 2 ? w[20] + o[FIRST] * BALL : o[FIRST];
        add(index.unsignedLongLongValue, (uint32_t)o[MASK], o[KIND] == 1 && !holes, (struct WidePlaced){(uint32_t)i, (uint32_t)first, WIDE_NONE, 0});
    }
    // A scene of lights alone keeps one triangle without a surface.
    if (!s->parts.count) {
        id<MTLAccelerationStructure> part = grow(device, work, one(mesh(grouped, nil, 0, 1), false));
        if (!part) return nil;
        [s->parts addObject:part];
        add(0, 0, true, (struct WidePlaced){WIDE_NONE, 0, 0, 0});
    }
    s->placed = [device newBufferWithBytes:records.bytes length:records.length options:shared];
    MTLInstanceAccelerationStructureDescriptor *all = [MTLInstanceAccelerationStructureDescriptor descriptor];
    all.instancedAccelerationStructures = s->parts;
    all.instanceCount = records.length / sizeof(struct WidePlaced);
    all.instanceDescriptorBuffer = [device newBufferWithBytes:instances.bytes length:instances.length options:shared];
    if (!s->placed || !all.instanceDescriptorBuffer) return nil;
    if (poses) {
        all.instanceDescriptorType = MTLAccelerationStructureInstanceDescriptorTypeMotion;
        all.instanceDescriptorStride = sizeof(MTLAccelerationStructureMotionInstanceDescriptor);
        all.motionTransformBuffer = [device newBufferWithBytes:poses.bytes length:poses.length options:shared];
        if (!all.motionTransformBuffer) return nil;
        all.motionTransformCount = poses.length / sizeof(MTLPackedFloat4x3);
    }
    s->tree = grow(device, work, all);
    if (!s->tree) return nil;
    [work commit];
    if (!mac_wait(work, @"building the ray tracing structure", why)) return nil;
    *why = nil;
    held = s;
    return s;
}

// Trace the film of tracewide.exposeBy. `extra` holds the words of a pixel of
// the film, the length of the light table, the word of a material that names its
// alpha map, the most samples that a pixel may take and whether to tailor the
// shader, then the table and the plate.
// Pass codes as in packages/gpuwide. For auxiliary passes extra[3] holds
// the probe turn or number of fields and digits holds the previous image.
enum { EXTRA_HEAD = 5, TAILORED = 1, PHOTONS, GUIDE, SHAFTS, BLEND, PROBES, SEEDS, PICK, PLUME };

// Which `fail` of the packages a number stands for.
static NSString *stop_of(NSString *source, uint32_t n) {
    NSString *mark = [NSString stringWithFormat:@"// fail %u: ", n];
    const NSRange at = [source rangeOfString:mark];
    if (at.location == NSNotFound) return @"something";
    const NSRange line = [source lineRangeForRange:at];
    return [[source substringWithRange:NSMakeRange(NSMaxRange(at), NSMaxRange(line) - NSMaxRange(at))] stringByTrimmingCharactersInSet:NSCharacterSet.newlineCharacterSet];
}

// Which of the first 192 words are not zero in some of these records.
static NSString *known(const uint64_t *w, uint64_t count, uint64_t stride) {
    uint64_t bits[3] = {0};
    for (uint64_t i = 0; i < count; i++)
        for (uint64_t k = 0; k < MIN(stride, 192ull); k++)
            if (w[i * stride + k]) bits[k >> 6] |= 1ull << (k & 63);
    return [NSString stringWithFormat:@"%lluul, %lluul, %lluul", bits[0], bits[1], bits[2]];
}

// The driver may wrap the interactivity error. Any specific Metal failure
// other than a timeout takes precedence over a description in the chain.
static bool wide_preempted(NSError *error) {
    bool retry = false;
    for (int i = 0; error && i < 4; ++i, error = error.userInfo[NSUnderlyingErrorKey]) {
        if ([error.domain isEqualToString:MTLCommandBufferErrorDomain]) {
            if (error.code == MTLCommandBufferErrorTimeout) retry = true;
            else if (error.code != MTLCommandBufferErrorInternal) return false;
        }
        NSString *message = error.localizedDescription;
        if ([message localizedCaseInsensitiveContainsString:@"impacting interactivity"] ||
            [message localizedCaseInsensitiveContainsString:@"impactinginteractivity"]) retry = true;
    }
    return retry;
}

vx_result mac_wide(uint64_t *film, uint64_t filmLen, const uint64_t *world, uint64_t worldLen, const uint64_t *plan, uint64_t planLen,
                   const uint64_t *lut, uint64_t lutLen, const uint64_t *digits, uint64_t digitsLen, const uint64_t *extra, uint64_t extraLen,
                   uint64_t *pictures) {
    NSString *why = nil;
    id<MTLDevice> device = mac_device(&why);
    uint64_t width = plan[0], height = plan[1];
    const uint64_t words = extra[0], tableLen = extra[1], pass = extra[4];
    const bool aux = pass >= PHOTONS;
    if (pass > PLUME || tableLen > extraLen - EXTRA_HEAD || (pass != GUIDE && tableLen < 24)) return mac_fail(@"invalid wide pass or light table");
    const uint64_t plateLen = aux ? digitsLen : extraLen - EXTRA_HEAD - tableLen;
    if (!strncmp(wide_source, "// stale: ", 10)) {
        const char *end = strchr(wide_source, '\n');
        return mac_refuse([NSString stringWithFormat:@"the tracer has code that native/mac/shaders/translate.py cannot translate (%.*s)", (int)(end - wide_source - 10), wide_source + 10]);
    }
    if (!width || !height || width > 16384 || height > 16384 || !words || words > UINT32_MAX) return mac_fail(@"invalid wide film dimensions");
    const uint64_t pixels = width * height;
    if (pass == PICK) {
        if (extra[3] != MIN(world[18], 64ull) || words != 64 + 16 * extra[3] || plateLen != 512 + 17 + words)
            return mac_fail(@"invalid pick buffers");
        width = extra[3] + 1 + 64;
        height = 1;
    } else if (pass == PLUME) {
        const uint64_t *grid = extra + EXTRA_HEAD;
        if (tableLen != 56 || words != 1 || grid[0] != width || grid[1] != height || !grid[2] || grid[2] > 16384)
            return mac_fail(@"invalid plume visibility grid");
        height *= grid[2];
    } else if (pass == SHAFTS) {
        width = (width + 1) / 2;
        height = (height + 1) / 2;
    } else if (pass == PROBES) {
        if (!plan[140] || !plan[141] || !plan[142] || plan[140] > 65536 || plan[141] > 65536 || plan[142] > 65536)
            return mac_fail(@"invalid probe grid");
        width = plan[140];
        height = plan[141] * plan[142];
    }
    const uint64_t turn = aux ? extra[3] : 0;
    if (width * height > UINT32_MAX / words || filmLen != width * height * words ||
        (pass >= PHOTONS && pass <= SHAFTS && words != 4) ||
        (pass == BLEND && (words != 3 || plateLen != ((width + 1) / 2) * ((height + 1) / 2) * 4)) ||
        (pass == PROBES && (words != 30 || plateLen != filmLen || turn >= plan[143])) ||
        (pass == SEEDS && (turn < 1 || turn > 4 || words != 5 + turn * 4)))
        return mac_fail(@"the film does not match the pass");
    if (pass == PHOTONS) {
        if (!plan[70] || plan[70] > UINT32_MAX - 511 || pixels > UINT32_MAX / 8) return mac_refuse(@"too many photons or pixels");
        width = MIN(512ull, plan[70]);
        height = (plan[70] + width - 1) / width;
    }
    const uint64_t *table = extra + EXTRA_HEAD, *plate = aux ? digits : table + tableLen;
    alpha_word = extra[2];
    VelashotWide *scene = load(device, world, worldLen, &why);
    if (!scene) return mac_fail(@"%@", why);
    const uint64_t samples = aux ? 1 : extra[3];

    NSString *kind = [NSString stringWithFormat:@"wide_paths_%u%d", scene->motion, scene->tests];
    NSString *facts = @"";
    if (aux) facts = [NSString stringWithFormat:@"#define WIDE_PASS %llu\n", pass];
    if (pass == TAILORED) facts = [NSString stringWithFormat:@"#define WIDE_HEADER %@\n#define WIDE_LOOKS %@\n#define WIDE_LAMPS %@\n#define WIDE_PLAN %@\n",
        known(world, 1, 64), known(world + world[4], world[5], world[10]), known(world + world[17], world[18], 48), known(plan, 1, 192)];
    NSString *source = [facts stringByAppendingFormat:@"#define WIDE_NAME %@\n#define WIDE_MOVES %u\n#define WIDE_TESTS %d\n%s", kind, scene->motion, scene->tests, wide_source];
    id<MTLComputePipelineState> paths = mac_pipeline_with(source, kind, scene->tests ? @[@"wide_hole", @"wide_ball"] : nil, &why);
    if (!paths) return mac_fail(@"%@", why);

    const MTLResourceOptions shared = MTLResourceStorageModeShared;
    id<MTLBuffer> bufTable = upload(device, table, tableLen), bufLut = upload(device, lut, lutLen), bufPlate = upload(device, plate, plateLen);
    // The seed takes two words, so its upper half goes behind the plan.
    id<MTLBuffer> bufPlan = [device newBufferWithLength:(planLen + 1) * 4 options:shared];
    id<MTLBuffer> points = [device newBufferWithLength:aux ? 4 : MAX(digitsLen, 1ull) * 2 options:shared];
    const uint64_t side = pass == PROBES ? 32 : WIDE_TILE;
    id<MTLBuffer> states = [device newBufferWithLength:aux ? 4 : MIN(width, side) * MIN(height, side) * WIDE_STATE * 4 options:MTLResourceStorageModePrivate];
    id<MTLBuffer> out = [device newBufferWithLength:filmLen * (pass == PHOTONS ? 8 : 4) options:shared];
    id<MTLBuffer> rays = [device newBufferWithLength:32 options:shared], failed = [device newBufferWithLength:4 options:shared];
    if (!bufTable || !bufLut || !bufPlate || !bufPlan || !points || !states || !out || !rays || !failed) return mac_fail(@"a %llu x %llu picture does not fit in GPU memory", width, height);
    for (uint64_t i = 0; i < planLen; i++) ((uint32_t *)bufPlan.contents)[i] = narrow(plan[i]);
    ((uint32_t *)bufPlan.contents)[4] = (uint32_t)plan[4];
    ((uint32_t *)bufPlan.contents)[planLen] = (uint32_t)(plan[4] >> 32);
    if (!aux) for (uint64_t i = 0; i < digitsLen; i++) ((uint16_t *)points.contents)[i] = (uint16_t)digits[i];
    memset(out.contents, 0, out.length);
    MTLResourceID root = scene->tree.gpuResourceID;
    memcpy(rays.contents, &root, 8);
    ((uint64_t *)rays.contents)[2] = scene->placed.gpuAddress;
    ((uint64_t *)rays.contents)[3] = scene->order.gpuAddress;
    id<MTLIntersectionFunctionTable> tests = nil;
    if (scene->tests) {
        MTLIntersectionFunctionTableDescriptor *shape = [MTLIntersectionFunctionTableDescriptor intersectionFunctionTableDescriptor];
        shape.functionCount = 2;
        tests = [paths newIntersectionFunctionTableWithDescriptor:shape];
        if (!tests) return mac_fail(@"no table for the tests of holes and balls");
        NSArray<NSString *> *names = @[@"wide_hole", @"wide_ball"];
        for (NSUInteger i = 0; i < 2; i++) {
            id<MTLFunction> test = mac_function(source, names[i], &why);
            id<MTLFunctionHandle> handle = test ? [paths functionHandleWithFunction:test] : nil;
            if (!handle) return mac_fail(@"no handle for %@", names[i]);
            [tests setFunction:handle atIndex:i];
        }
        [tests setBuffer:scene->words offset:0 atIndex:0];
        [tests setBuffer:scene->placed offset:0 atIndex:1];
        [tests setBuffer:scene->order offset:0 atIndex:2];
        MTLResourceID at = tests.gpuResourceID;
        memcpy((char *)rays.contents + 8, &at, 8);
    }

    double pace = 2.0e6;    // Paths a second, from the last batch
    bool recent = false;
    if (@available(macOS 14.0, *)) recent = [device supportsFamily:MTLGPUFamilyApple9];
    const uint64_t pathsPerBatch = MAX(1ull, wide_segments(recent, scene->cutouts) / MAX(1ull, plan[3]));
    struct WideQueue q = {.cap = aux ? side * side : MIN(side * side, pathsPerBatch)};
    if (!aux && scene->pathSamples == samples && scene->pathBounces == plan[3] && scene->pathCap)
        q.cap = MIN(q.cap, scene->pathCap);
    for (uint64_t top = 0; top < height; top += side)
        for (uint64_t left = 0; left < width; left += side) {
            q.tiles[q.count++] = (struct WideTile){left, top, MIN(width - left, side), MIN(height - top, side)};
            while (q.count) {
                struct WideTile tile = q.tiles[--q.count];
                const uint64_t x = tile.x, y = tile.y, w = tile.w, h = tile.h;
                if (w * h > q.cap && wide_split(&q, tile, false)) continue;
                uint64_t from = 0;
                while (from < samples) {
                    if (mac_called()) return mac_stop();
                    const uint64_t budget = MIN(pathsPerBatch, (uint64_t)(pace * aim));
                    const uint64_t batch = MIN(samples - from, MAX(1ull, budget / (w * h)));
                    struct WideParams p = {
                        .width = (uint32_t)width, .height = (uint32_t)height, .words = (uint32_t)words, .plate = (uint32_t)plateLen,
                        .x = (uint32_t)x, .y = (uint32_t)y, .first = (uint32_t)from, .count = (uint32_t)batch, .tile = (uint32_t)w, .last = from + batch >= samples, .turn = (uint32_t)turn};
                    id<MTLCommandBuffer> work = [mac_queue() commandBuffer];
                    id<MTLComputeCommandEncoder> encoder = [work computeCommandEncoder];
                    [encoder setComputePipelineState:paths];
                    [encoder setBytes:&p length:sizeof p atIndex:0];
                    [encoder setBuffer:scene->words offset:0 atIndex:1];
                    [encoder setBuffer:rays offset:0 atIndex:2];
                    [encoder setBuffer:bufTable offset:0 atIndex:3];
                    [encoder setBuffer:bufLut offset:0 atIndex:4];
                    [encoder setBuffer:bufPlan offset:0 atIndex:5];
                    [encoder setBuffer:points offset:0 atIndex:6];
                    [encoder setBuffer:bufPlate offset:0 atIndex:7];
                    [encoder setBuffer:states offset:0 atIndex:8];
                    [encoder setBuffer:out offset:0 atIndex:9];
                    [encoder setBuffer:failed offset:0 atIndex:10];
                    [encoder useResource:scene->tree usage:MTLResourceUsageRead];
                    [encoder useResource:scene->placed usage:MTLResourceUsageRead];
                    [encoder useResource:scene->order usage:MTLResourceUsageRead];
                    if (tests) [encoder useResource:tests usage:MTLResourceUsageRead];
                    for (id<MTLAccelerationStructure> part in scene->parts) [encoder useResource:part usage:MTLResourceUsageRead];
                    [encoder dispatchThreads:MTLSizeMake(w, h, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                    [encoder endEncoding];
                    [work commit];
                    if (!mac_wait(work, @"tracing", &why)) {
                        if (aux || !wide_preempted(work.error) || *(uint32_t *)failed.contents ||
                            !wide_retry(&q, tile, out.contents, width, words)) return mac_fail(@"%@", why);
                        pace = MIN(pace, (double)(w * h) * 0.5 / aim);
                        break;
                    }
                    if (*(uint32_t *)failed.contents) return mac_fail(@"%@ stopped the picture", stop_of(source, *(uint32_t *)failed.contents));
                    const double took = work.GPUEndTime - work.GPUStartTime;
                    if (took > 0) pace = (double)(w * h * batch) / took;
                    if (!aux && batch == 1) wide_observe(&q, recent, scene->cutouts, w * h, took);
                    from += batch;
                }
            }
        }
    if (!aux) {
        scene->pathCap = q.cap;
        scene->pathSamples = samples;
        scene->pathBounces = plan[3];
    }
    const uint32_t *got = out.contents;
    for (uint64_t i = 0; i < filmLen; i++) {
        if (pass == PHOTONS) {
            uint64_t value = got[2 * i] | ((uint64_t)got[2 * i + 1] << 32);
            film[i] = mac_bits(i % 4 == 3 ? (double)value : MIN(value, 1ull << 60) * 0x1p-28);
            continue;
        }
        const uint64_t offset = i % words;
        if (pass == PICK) {
            // Only the sky, indirect light and individual lamp contributions
            // are read back. The CPU retains all original surface metadata.
            if (offset >= 64 && (offset - 64) % 16 == 2) { film[i] = got[i]; continue; }
            if (offset < 37 || (offset >= 46 && offset < 64) || (offset >= 64 && (offset - 64) % 16 < 4)) continue;
        }
        if ((!aux && offset == 17) || (pass == SEEDS &&
            (offset == 4 || (offset >= 5 && ((offset - 5) % 4 == 0 || (offset - 5) % 4 == 3))))) {
            film[i] = got[i];
            continue;
        }
        float f;
        memcpy(&f, &got[i], 4);
        if (!isfinite(f)) return mac_fail(@"the GPU returned a pixel that is not a number");
        film[i] = mac_bits(f);
    }
    ++*pictures;
    return mac_ok();
}

// Denoise a wide film, or smooth the photon map against its geometry.
// Use the translated CPU functions for both. In particular, clear glass,
// sample budgets and coverage differ from the plain scene denoiser.
vx_result vx_ext_hostGpuWideFilter(uint64_t *out, uint64_t outLen, const uint64_t *film, uint64_t filmLen,
                                   const uint64_t *geo, uint64_t geoLen, const uint64_t *plan, uint64_t planLen, uint64_t words) {
    @autoreleasepool {
        if (planLen < 192 || !plan[0] || !plan[1] || plan[0] > 16384 || plan[1] > 16384) return mac_fail(@"invalid filter plan");
        const uint64_t n = plan[0] * plan[1];
        const uint32_t photons = geoLen != 0, stride = photons ? 4 : 18;
        if (n > UINT32_MAX / stride || words > UINT32_MAX || filmLen != n * words ||
            (photons ? (words != 4 || geoLen != n * 4 || outLen != n * 4) :
                       (words < 18 || outLen != 8 + n * 3 || !plan[6] || plan[6] > 8)))
            return mac_fail(@"the film does not match the filter");
        NSString *why = nil;
        id<MTLDevice> device = mac_device(&why);
        if (!device) return mac_fail(@"%@", why);
        NSString *source = [NSString stringWithFormat:@"#define WIDE_NAME wide_paths_00\n#define WIDE_MOVES 0\n#define WIDE_TESTS 0\n%s", wide_source];
        id<MTLComputePipelineState> filter = mac_pipeline(source, @"wide_filter", &why);
        if (!filter) return mac_fail(@"%@", why);
        const uint64_t bytes = n * stride * 4;
        id<MTLBuffer> a = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> b = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> geometry = upload(device, geo, geoLen), p = upload(device, plan, planLen);
        if (!a || !b || !geometry || !p) return mac_fail(@"the filter does not fit in GPU memory");
        uint32_t *to = a.contents;
        uint32_t passes = photons ? 2 : (uint32_t)plan[6];
        for (uint64_t i = 0; i < n; i++) {
            for (uint32_t k = 0; k < stride; k++) to[i * stride + k] = narrow(film[i * words + k]);
            if (photons && film[i * 4 + 3]) passes = 4;
        }
        for (uint32_t pass = 0; pass < passes; pass++) {
            if (mac_called()) return mac_stop();
            id<MTLCommandBuffer> work = [mac_queue() commandBuffer];
            id<MTLComputeCommandEncoder> encoder = [work computeCommandEncoder];
            [encoder setComputePipelineState:filter];
            [encoder setBuffer:p offset:0 atIndex:0];
            [encoder setBuffer:a offset:0 atIndex:1];
            [encoder setBuffer:geometry offset:0 atIndex:2];
            [encoder setBuffer:b offset:0 atIndex:3];
            [encoder setBytes:&pass length:4 atIndex:4];
            [encoder setBytes:&photons length:4 atIndex:5];
            [encoder dispatchThreads:MTLSizeMake(plan[0], plan[1], 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
            [encoder endEncoding];
            [work commit];
            if (!mac_wait(work, @"filtering", &why)) return mac_fail(@"%@", why);
            id<MTLBuffer> swap = a;
            a = b;
            b = swap;
        }
        const float *from = a.contents;
        const uint32_t channels = photons ? 4 : 3;
        for (uint64_t i = 0; i < n; i++) {
            const float *pixel = from + i * stride;
            const float top = fmaxf(pixel[0], fmaxf(pixel[1], pixel[2]));
            const float gain = !photons && top > 65000.f ? 65000.f / top : 1.f;
            for (uint32_t k = 0; k < channels; k++) {
                float v = pixel[k] * gain;
                if (!isfinite(v)) return mac_fail(@"the filter returned a nonfinite value");
                out[(photons ? 0 : 8) + i * channels + k] = mac_bits(photons ? v : fminf(65000, fmaxf(0, v)));
            }
        }
        mac_solved++;
        return mac_ok();
    }
}
