// Runs shaders/wide.metal over a World of packages/worldwide. It stands in for
// the loop over all pixels in packages/tracewide and gives the same film, so
// everything before and after that loop stays the same code for both.
#import "mac.h"
#include "wide_abi.h"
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
enum { WIDE_TILE = 512 };
static const double aim = 0.16;

@interface VelashotWide : NSObject {
@public
    uint64_t key, length;
    bool moves, tests;    // Things that move, and holes or balls
    id<MTLBuffer> words, placed, order;
    id<MTLAccelerationStructure> tree;
    NSMutableArray<id<MTLAccelerationStructure>> *parts;
}
@end
@implementation VelashotWide
@end

static uint64_t digest(const uint64_t *w, uint64_t n) {
    uint64_t h = 0x9E3779B97F4A7C15ull ^ n;
    for (uint64_t i = 0; i < n; i++) {
        h = (h ^ w[i]) * 0xBF58476D1CE4E5B9ull;
        h ^= h >> 29;
    }
    return h;
}

// A whole number stays one. A double becomes a float, and one that is too large
// or too small for it becomes the last one that fits, not infinity or zero.
static uint32_t narrow(uint64_t x) {
    if (!(x >> 32)) return (uint32_t)x;
    double v = mac_double(x);
    float f = (float)v;
    if (isfinite(v)) {
        if (!isfinite(f)) f = v > 0 ? 3.4e38f : -3.4e38f;
        else if (v != 0 && fabsf(f) < 1.2e-38f) f = v > 0 ? 1.2e-38f : -1.2e-38f;
    }
    uint32_t bits;
    memcpy(&bits, &f, sizeof bits);
    return bits;
}

static id<MTLBuffer> upload(id<MTLDevice> device, const uint64_t *w, uint64_t n) {
    id<MTLBuffer> b = [device newBufferWithLength:MAX(n, 1ull) * 4 options:MTLResourceStorageModeShared];
    uint32_t *to = b.contents;
    if (!b) return nil;
    const uint64_t part = 1 << 18;
    dispatch_apply((n + part - 1) / part, DISPATCH_APPLY_AUTO, ^(size_t i) {
        for (uint64_t k = i * part; k < MIN(n, (i + 1) * part); k++) to[k] = narrow(w[k]);
    });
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
    const uint64_t key = digest(w, n);
    if (held && held->key == key && held->length == n) return held;
    held = nil;
    if ((*why = broken(w, n))) return nil;
    VelashotWide *s = [VelashotWide new];
    s->key = key;
    s->length = n;
    s->words = upload(device, w, n);
    *why = @"the scene does not fit in GPU memory";
    if (!s->words) return nil;
    // The mark of a volume in the table of maps does not fit in 32 bits.
    if (w[11])
        for (uint64_t i = 1; i <= w[w[11]]; i++) {
            const uint64_t at = w[w[11] + i];
            ((uint32_t *)s->words.contents)[w[11] + i] = (uint32_t)(at >= volume_flag ? at - volume_flag : at);
        }
    const uint64_t count = w[23], solid = MAX(count, 1ull);
    bool sweeps = false;
    for (uint64_t i = 0; i < w[15]; i++) {
        const uint64_t *o = w + w[14] + i * OBJECT_SIZE;
        if (o[KIND] == 1 && o[SWEEPS]) sweeps = true;
        if (o[KIND] && o[KEYS] > 1) s->moves = true;
        if (o[KIND] == 2) s->tests = true;
    }
    for (uint64_t i = 0; i < w[21] * 3; i++)
        if (w[w[20] + i / 3 * BALL + 5 + i % 3] << 1) s->moves = true;
    if (sweeps) s->moves = true;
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
    NSMutableData *records = [NSMutableData new], *still = [NSMutableData new], *moving = [NSMutableData new], *poses = [NSMutableData new];
    // What Metal wants for every instance, whichever kind the structure has.
    void (^add)(uint64_t, uint32_t, bool, struct WidePlaced) = ^(uint64_t part, uint32_t mask, bool opaque, struct WidePlaced at) {
        const MTLAccelerationStructureInstanceOptions how = opaque ? MTLAccelerationStructureInstanceOptionOpaque : MTLAccelerationStructureInstanceOptionNonOpaque;
        const uint32_t keys = at.object == WIDE_NONE ? 1 : (uint32_t)MAX(w[w[14] + at.object * OBJECT_SIZE + KEYS], 1ull);
        const uint64_t from = at.object == WIDE_NONE ? 0 : w[22] + w[w[14] + at.object * OBJECT_SIZE + POSES] * 12;
        MTLPackedFloat4x3 same = {.columns = {{{{1, 0, 0}}}, {{{0, 1, 0}}}, {{{0, 0, 1}}}, {{{0, 0, 0}}}}};
        MTLAccelerationStructureInstanceDescriptor a = {
            .transformationMatrix = from ? pose(w, from) : same, .options = how, .mask = mask, .accelerationStructureIndex = (uint32_t)part};
        MTLAccelerationStructureMotionInstanceDescriptor b = {
            .options = how, .mask = mask, .accelerationStructureIndex = (uint32_t)part, .userID = 0,
            .motionTransformsStartIndex = (uint32_t)(poses.length / sizeof same), .motionTransformsCount = keys,
            .motionStartBorderMode = MTLMotionBorderModeClamp, .motionEndBorderMode = MTLMotionBorderModeClamp, .motionStartTime = 0, .motionEndTime = 1};
        for (uint32_t k = 0; k < keys; k++) {
            MTLPackedFloat4x3 m = from ? pose(w, from + k * 12) : same;
            [poses appendBytes:&m length:sizeof m];
        }
        [still appendBytes:&a length:sizeof a];
        [moving appendBytes:&b length:sizeof b];
        [records appendBytes:&at length:sizeof at];
    };
    if (w[1]) {
        NSMutableDictionary<NSNumber *, NSMutableData *> *groups = [NSMutableDictionary new];
        for (uint64_t i = 0; i < w[1]; i++) {
            const uint64_t *t = w + 64 + i * TRIANGLE, *o = w + w[14] + t[19] * OBJECT_SIZE;
            const uint64_t look = o[MATERIAL] == PER_TRIANGLE ? t[18] : o[MATERIAL];
            NSNumber *kind = @((o[MASK] & UINT32_MAX) << 1 | (cuts(w, look) ? 1 : 0));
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
    NSMutableDictionary<NSString *, NSNumber *> *known = [NSMutableDictionary new];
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
        if (!o[KIND] || !o[COUNT]) continue;
        const uint64_t at = w[22] + o[POSES] * 12;
        double m[9];
        for (int k = 0; k < 9; k++) m[k] = mac_double(w[at + k]);
        const double det = m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6]) + m[2] * (m[3] * m[7] - m[4] * m[6]);
        // No ray meets an object that is squashed flat.
        if (o[KEYS] < 2 && fabs(det) < 1.0e-30) continue;
        NSString *name = [NSString stringWithFormat:@"%llu %llu %llu %llu", o[KIND], o[FIRST], o[COUNT], o[SWEEPS]];
        if (!known[name]) {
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
            known[name] = @(s->parts.count - 1);
        }
        bool holes = false;
        if (o[KIND] == 1) {
            if (o[MATERIAL] != PER_TRIANGLE) holes = cuts(w, o[MATERIAL]);
            else for (uint64_t k = 0; k < o[COUNT] && !holes; k++) holes = cuts(w, w[64 + (o[FIRST] + k) * TRIANGLE + 18]);
        }
        s->tests |= holes;
        const uint64_t first = o[KIND] == 2 ? w[20] + o[FIRST] * BALL : o[FIRST];
        add(known[name].unsignedLongLongValue, (uint32_t)o[MASK], o[KIND] == 1 && !holes, (struct WidePlaced){(uint32_t)i, (uint32_t)first, WIDE_NONE, 0});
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
    NSData *list = s->moves ? moving : still;
    all.instanceDescriptorBuffer = [device newBufferWithBytes:list.bytes length:list.length options:shared];
    if (s->moves) {
        all.instanceDescriptorType = MTLAccelerationStructureInstanceDescriptorTypeMotion;
        all.instanceDescriptorStride = sizeof(MTLAccelerationStructureMotionInstanceDescriptor);
        all.motionTransformBuffer = [device newBufferWithBytes:poses.bytes length:poses.length options:shared];
        all.motionTransformCount = poses.length / sizeof(MTLPackedFloat4x3);
    }
    s->tree = grow(device, work, all);
    if (!s->placed || !all.instanceDescriptorBuffer || !s->tree) return nil;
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
enum { EXTRA_HEAD = 5 };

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

vx_result mac_wide(uint64_t *film, uint64_t filmLen, const uint64_t *world, uint64_t worldLen, const uint64_t *plan, uint64_t planLen,
                   const uint64_t *lut, uint64_t lutLen, const uint64_t *digits, uint64_t digitsLen, const uint64_t *extra, uint64_t extraLen,
                   uint64_t *pictures) {
    NSString *why = nil;
    id<MTLDevice> device = mac_device(&why);
    const uint64_t width = plan[0], height = plan[1], words = extra[0], tableLen = extra[1], plateLen = extraLen - EXTRA_HEAD - tableLen;
    if (!strncmp(wide_source, "// stale: ", 10)) {
        const char *end = strchr(wide_source, '\n');
        return mac_refuse([NSString stringWithFormat:@"the tracer has code that native/mac/shaders/translate.py cannot translate (%.*s)", (int)(end - wide_source - 10), wide_source + 10]);
    }
    if (!width || !height || width > 16384 || height > 16384 || filmLen != width * height * words) return mac_fail(@"the film does not match the plan");
    const uint64_t *table = extra + EXTRA_HEAD, *plate = table + tableLen;
    alpha_word = extra[2];
    VelashotWide *scene = load(device, world, worldLen, &why);
    if (!scene) return mac_fail(@"%@", why);
    const uint64_t samples = extra[3];

    NSString *kind = [NSString stringWithFormat:@"wide_paths_%d%d", scene->moves, scene->tests];
    NSString *facts = @"";
    if (extra[4]) facts = [NSString stringWithFormat:@"#define WIDE_HEADER %@\n#define WIDE_LOOKS %@\n#define WIDE_LAMPS %@\n#define WIDE_PLAN %@\n",
        known(world, 1, 64), known(world + world[4], world[5], world[10]), known(world + world[17], world[18], 48), known(plan, 1, 192)];
    NSString *source = [facts stringByAppendingFormat:@"#define WIDE_NAME %@\n#define WIDE_MOVES %d\n#define WIDE_TESTS %d\n%s", kind, scene->moves, scene->tests, wide_source];
    id<MTLComputePipelineState> paths = mac_pipeline_with(source, kind, scene->tests ? @[@"wide_hole", @"wide_ball"] : nil, &why);
    if (!paths) return mac_fail(@"%@", why);

    const MTLResourceOptions shared = MTLResourceStorageModeShared;
    id<MTLBuffer> bufTable = upload(device, table, tableLen), bufLut = upload(device, lut, lutLen), bufPlate = upload(device, plate, plateLen);
    // The seed takes two words, so its upper half goes behind the plan.
    id<MTLBuffer> bufPlan = [device newBufferWithLength:(planLen + 1) * 4 options:shared];
    id<MTLBuffer> points = [device newBufferWithLength:MAX(digitsLen, 1ull) * 2 options:shared];
    const uint64_t side = WIDE_TILE;
    id<MTLBuffer> states = [device newBufferWithLength:MIN(width, side) * MIN(height, side) * WIDE_STATE * 4 options:MTLResourceStorageModePrivate];
    id<MTLBuffer> out = [device newBufferWithLength:filmLen * 4 options:shared];
    id<MTLBuffer> rays = [device newBufferWithLength:32 options:shared], failed = [device newBufferWithLength:4 options:shared];
    if (!bufTable || !bufLut || !bufPlate || !bufPlan || !points || !states || !out || !rays || !failed) return mac_fail(@"a %llu x %llu picture does not fit in GPU memory", width, height);
    for (uint64_t i = 0; i < planLen; i++) ((uint32_t *)bufPlan.contents)[i] = narrow(plan[i]);
    ((uint32_t *)bufPlan.contents)[4] = (uint32_t)plan[4];
    ((uint32_t *)bufPlan.contents)[planLen] = (uint32_t)(plan[4] >> 32);
    for (uint64_t i = 0; i < digitsLen; i++) ((uint16_t *)points.contents)[i] = (uint16_t)digits[i];
    memset(out.contents, 0, filmLen * 4);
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
    for (uint64_t y = 0; y < height; y += side)
        for (uint64_t x = 0; x < width; x += side) {
            const uint64_t w = MIN(width - x, side), h = MIN(height - y, side);
            uint64_t from = 0;
            while (from < samples) {
                if (mac_called()) return mac_stop();
                const uint64_t batch = MIN(samples - from, (uint64_t)MAX(1.0, pace * aim / (double)(w * h)));
                struct WideParams p = {
                    .width = (uint32_t)width, .height = (uint32_t)height, .words = (uint32_t)words, .plate = (uint32_t)plateLen,
                    .x = (uint32_t)x, .y = (uint32_t)y, .first = (uint32_t)from, .count = (uint32_t)batch, .tile = (uint32_t)w, .last = from + batch >= samples};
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
                if (!mac_wait(work, @"tracing", &why)) return mac_fail(@"%@", why);
                if (*(uint32_t *)failed.contents) return mac_fail(@"%@ stopped the picture", stop_of(source, *(uint32_t *)failed.contents));
                const double took = work.GPUEndTime - work.GPUStartTime;
                if (took > 0) pace = (double)(w * h * batch) / took;
                from += batch;
            }
        }
    const uint32_t *got = out.contents;
    for (uint64_t i = 0; i < filmLen; i++) {
        if (words > 3 && i % words == 17) {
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
