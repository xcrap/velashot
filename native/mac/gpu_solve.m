// Runs the kernels of shaders/solve_*.metal for packages/gpusolve. The arrays of a
// solver live in numbered buffers, with a word of 32 bits for each of the 64 on the
// CPU: whole numbers stay whole and doubles become floats. One call runs a list of
// kernels in order, and the next one starts when all have written their words. The call does
// not wait for them. Whoever wants to read or replace words that a kernel may still use does.
#import "mac.h"
#include <math.h>
#include <stdlib.h>

// Buffer 63 holds the registers: numbers that one kernel leaves for the next.
enum { SLOTS = 256, HELD = 63, HELD_WORDS = 4096, WORDS_AT = 29, HELD_AT = 30, WORDS = 64, GUARD = WORDS - 1, GROUP = 256 };

static const char liquid_source[] = {
#embed "shaders/solve_liquid.metal"
    , 0};
static const char surface_source[] = {
#embed "shaders/solve_surface.metal"
    , 0};
static const char burst_source[] = {
#embed "shaders/solve_burst.metal"
    , 0};
static const char elastic_source[] = {
#embed "shaders/solve_elastic.metal"
    , 0};
static const char mpm_source[] = {
#embed "shaders/solve_mpm.metal"
    , 0};
static const char sand_source[] = {
#embed "shaders/solve_sand.metal"
    , 0};
static const char text_source[] = {
#embed "shaders/solve_text.metal"
    , 0};
static const char fire_source[] = {
#embed "shaders/solve_fire.metal"
    , 0};
static const char steam_source[] = {
#embed "shaders/solve_steam.metal"
    , 0};
static const char sprite_source[] = {
#embed "shaders/solve_sprite.metal"
    , 0};
static const char river_source[] = {
#embed "shaders/solve_river.metal"
    , 0};
static const char paint_source[] = {
#embed "shaders/solve_paint.metal"
    , 0};
static const char look_source[] = {
#embed "shaders/solve_look.metal"
    , 0};
static const char effect_source[] = {
#embed "shaders/solve_effect.metal"
    , 0};
static const char stamp_source[] = {
#embed "shaders/solve_stamp.metal"
    , 0};

static const char *source_of(const char *library) {
    if (!strcmp(library, "liquid")) return liquid_source;
    if (!strcmp(library, "surface")) return surface_source;
    if (!strcmp(library, "burst")) return burst_source;
    if (!strcmp(library, "elastic")) return elastic_source;
    if (!strcmp(library, "mpm")) return mpm_source;
    if (!strcmp(library, "sand")) return sand_source;
    if (!strcmp(library, "text")) return text_source;
    if (!strcmp(library, "fire")) return fire_source;
    if (!strcmp(library, "steam")) return steam_source;
    if (!strcmp(library, "sprite")) return sprite_source;
    if (!strcmp(library, "river")) return river_source;
    if (!strcmp(library, "paint")) return paint_source;
    if (!strcmp(library, "look")) return look_source;
    if (!strcmp(library, "effect")) return effect_source;
    if (!strcmp(library, "stamp")) return stamp_source;
    return NULL;
}

static id<MTLBuffer> buffers[SLOTS];
// The command buffer that used each of them last.
static uint64_t serials[SLOTS];

// Shared bytes for the movie frame and its transfer curve. A caller that cannot
// wait may only use a buffer that is already idle.
uint8_t *mac_frame_buffer(uint64_t slot, uint64_t bytes, bool wait) {
    if (slot >= SLOTS || !buffers[slot] || !mac_device(NULL) || buffers[slot].length < bytes) return NULL;
    if (!wait && !mac_passed(serials[slot])) return NULL;
    if (!mac_until(serials[slot], NULL)) return NULL;
    return buffers[slot].contents;
}

// Numbers from MAC_CANVASES on are the twins of canvases, in gpu_canvas.m.
static id<MTLBuffer> buffer_of(uint64_t slot) { return slot < SLOTS ? buffers[slot] : mac_canvas(slot); }

static void used_now(uint64_t slot) {
    if (slot < SLOTS) serials[slot] = mac_serial();
    else mac_canvas_used(slot);
}

// ---- Words ----

// The word of 32 bits for one of 64. A double has something in its upper half, and a
// whole number below 2^32 has nothing there. A small negative one has only ones.
static uint32_t shorter(uint64_t w) {
    uint32_t high = (uint32_t)(w >> 32);
    if (!high || high == UINT32_MAX) return (uint32_t)w;
    double x = mac_double(w);
    if (x > 3.0e38) x = 3.0e38;
    if (x < -3.0e38) x = -3.0e38;
    float f = (float)x;
    uint32_t bits;
    memcpy(&bits, &f, sizeof bits);
    return bits;
}

static void in_parts(uint64_t count, void (^part)(uint64_t from, uint64_t to)) {
    enum { PART = 1 << 16 };
    if (count <= PART) {
        if (count) part(0, count);
        return;
    }
    dispatch_apply((size_t)((count + PART - 1) / PART), DISPATCH_APPLY_AUTO, ^(size_t i) {
        part(i * PART, MIN(count, (i + 1) * (uint64_t)PART));
    });
}

static bool room(uint64_t slot, uint64_t words, NSString **why) {
    id<MTLDevice> device = mac_device(why);
    if (!device) return false;
    if (slot >= SLOTS) {
        *why = [NSString stringWithFormat:@"there is no buffer %llu", slot];
        return false;
    }
    uint64_t bytes = MAX(words, 1ull) * 4;
    id<MTLBuffer> old = buffers[slot];
    if (old && old.length >= bytes) return true;
    // The old words move, so the GPU has to be done with them.
    if (old && !mac_until(serials[slot], why)) return false;
    id<MTLBuffer> new = bytes <= device.maxBufferLength ? [device newBufferWithLength:bytes options:MTLResourceStorageModeShared] : nil;
    if (!new) {
        *why = [NSString stringWithFormat:@"%llu MB for a solver do not fit in GPU memory", bytes >> 20];
        return false;
    }
    if (old) memcpy(new.contents, old.contents, old.length);
    buffers[slot] = new;
    serials[slot] = 0;
    return true;
}

// A buffer of at least this many words, whose old words do not matter. The kernels that still
// use the last one keep it, so this never waits.
vx_result vx_ext_hostSolveFresh(uint64_t slot, uint64_t words) {
    @autoreleasepool {
        NSString *why = nil;
        if (!mac_device(&why)) return mac_fail(@"%@", why);
        if (slot >= SLOTS || slot == HELD) return mac_fail(@"there is no buffer %llu", slot);
        uint64_t bytes = MAX(words, 1ull) * 4;
        if (buffers[slot] && buffers[slot].length >= bytes && mac_passed(serials[slot])) return mac_ok();
        id<MTLBuffer> new = mac_get(bytes, true, &why);
        if (!new) return mac_fail(@"%@", why);
        mac_give(buffers[slot], serials[slot]);
        buffers[slot] = new;
        serials[slot] = 0;
        return mac_ok();
    }
}

// A buffer of at least this many words. It keeps its words when it grows.
vx_result vx_ext_hostSolveRoom(uint64_t slot, uint64_t words) {
    @autoreleasepool {
        NSString *why = nil;
        return room(slot, words, &why) ? mac_ok() : mac_fail(@"%@", why);
    }
}

// Whether the solvers of this process have left the GPU. 1 makes them leave it and frees
// the buffers. 2 is for tests: from now on it looks as if the GPU had failed.
uint64_t vx_ext_hostSolveOff(uint64_t leave) {
    static bool off;
    if (leave == 2) {
        mac_break();
        return off;
    }
    // A forked process leaves the buffers of its parent alone.
    if (leave && !off && mac_device(NULL)) @autoreleasepool {
        mac_canvas_home();
        mac_finish(NULL);
        for (int i = 0; i < SLOTS; i++) buffers[i] = nil;
        mac_forget();
    }
    if (leave) off = true;
    return off;
}

// Ranges come as four words: the first one in the caller's list, the first one in the
// buffer, how many, and what they are: 0 whole numbers, 1 floats, 2 whole numbers that
// may be negative, 3 words that keep all their 64 bits and take two words in the buffer.
enum { LONG = 3 };
static bool inside(uint64_t from, uint64_t count, uint64_t size) { return from <= size && count <= size - from; }

// Packed OpenType tables. A shader checks the byte offset against len before
// reading any of the four bytes in a word.
vx_result vx_ext_hostSolveLoadBytes(uint64_t slot, const uint8_t *bytes, uint64_t len) {
    @autoreleasepool {
        NSString *why = nil;
        if (slot >= SLOTS || !buffers[slot] || len > buffers[slot].length) return mac_fail(@"bytes do not fit buffer %llu", slot);
        if (!mac_until(serials[slot], &why)) return mac_fail(@"%@", why);
        if (len) memcpy(buffers[slot].contents, bytes, len);
        return mac_ok();
    }
}

vx_result vx_ext_hostSolveLoad(uint64_t slot, const uint64_t *words, uint64_t len, const uint64_t *ranges, uint64_t rangesLen) {
    @autoreleasepool {
        NSString *why = nil;
        if (slot >= SLOTS || !buffers[slot]) return mac_fail(@"buffer %llu is empty", slot);
        if (!mac_until(serials[slot], &why)) return mac_fail(@"%@", why);
        mac_wake(words, len);
        uint32_t *held = buffers[slot].contents;
        for (uint64_t r = 0; r + 3 < rangesLen; r += 4) {
            uint64_t count = ranges[r + 2], kind = ranges[r + 3], size = kind == LONG ? 2 : 1;
            if (!inside(ranges[r], count, len) || !inside(ranges[r + 1], count * size, buffers[slot].length / 4)) return mac_fail(@"%llu words do not fit into buffer %llu", count, slot);
            const uint64_t *from = words + ranges[r];
            uint32_t *to = held + ranges[r + 1];
            in_parts(count, ^(uint64_t a, uint64_t b) {
                if (kind == LONG) memcpy(to + 2 * a, from + a, (b - a) * 8);
                else for (uint64_t i = a; i < b; i++) to[i] = shorter(from[i]);
            });
        }
        return mac_ok();
    }
}

vx_result vx_ext_hostSolveTake(uint64_t slot, uint64_t *words, uint64_t len, const uint64_t *ranges, uint64_t rangesLen) {
    @autoreleasepool {
        NSString *why = nil;
        if (slot >= SLOTS || !buffers[slot]) return mac_fail(@"buffer %llu is empty", slot);
        if (!mac_until(serials[slot], &why)) return mac_fail(@"%@", why);
        mac_wake_mut(words, len);
        const uint32_t *held = buffers[slot].contents;
        for (uint64_t r = 0; r + 3 < rangesLen; r += 4) {
            uint64_t count = ranges[r + 2], kind = ranges[r + 3], size = kind == LONG ? 2 : 1;
            if (!inside(ranges[r], count, len) || !inside(ranges[r + 1], count * size, buffers[slot].length / 4)) return mac_fail(@"buffer %llu has no such %llu words", slot, count);
            uint64_t *to = words + ranges[r];
            const uint32_t *from = held + ranges[r + 1];
            in_parts(count, ^(uint64_t a, uint64_t b) {
                if (kind == LONG) memcpy(to + a, from + 2 * a, (b - a) * 8);
                else for (uint64_t i = a; i < b; i++) {
                    if (kind == 1) {
                        float x;
                        memcpy(&x, from + i, sizeof x);
                        to[i] = mac_bits(x);
                    } else to[i] = kind == 2 ? (uint64_t)(int64_t)(int32_t)from[i] : from[i];
                }
            });
        }
        return mac_ok();
    }
}

// ---- Kernels ----

enum { MOST_ARGS = 32, NAME = 24, BUFFER = 0, WHOLE, REAL };

@interface VelashotKernel : NSObject {
@public
    id<MTLComputePipelineState> pipeline;
    int count;
    char names[MOST_ARGS][NAME];
    int kinds[MOST_ARGS];
}
@end
@implementation VelashotKernel
@end

@interface VelashotSolver : NSObject {
@public
    NSString *source;
    NSMutableDictionary<NSString *, VelashotKernel *> *kernels;
}
@end
@implementation VelashotSolver
@end

// The kernels of a library, from the comments in front of them.
static VelashotSolver *solver_of(const char *library, NSString **why) {
    static NSMutableDictionary<NSString *, VelashotSolver *> *all;
    if (!all) all = [NSMutableDictionary new];
    if (all[@(library)]) return all[@(library)];
    const char *source = source_of(library);
    if (!source) {
        *why = [NSString stringWithFormat:@"there is no solver %s", library];
        return nil;
    }
    if (!strncmp(source, "// stale: ", 10)) {
        const char *end = strchr(source, '\n');
        *why = [NSString stringWithFormat:@"a package has code that native/mac/shaders/solve.py cannot translate (%.*s)", (int)(end - source - 10), source + 10];
        return nil;
    }
    VelashotSolver *solver = [VelashotSolver new];
    solver->source = @(source);
    solver->kernels = [NSMutableDictionary new];
    static const char mark[] = "\n// kernel ";
    for (const char *at = strstr(source, mark); at; at = strstr(at + 1, mark)) {
        const char *name = at + sizeof mark - 1, *colon = strchr(name, ':'), *end = strchr(name, '\n');
        if (!colon || !end || colon > end) continue;
        VelashotKernel *k = [VelashotKernel new];
        for (const char *p = colon + 1; p < end;) {
            while (*p == ' ') p++;
            size_t n = strcspn(p, "=\n"), m = p[n] == '=' ? strcspn(p + n + 1, " \n") : 0;
            if (!m || n >= NAME || k->count == MOST_ARGS) break;
            memcpy(k->names[k->count], p, n);
            const char *kind = p + n + 1;
            // A number that another kernel left behind comes as the place of its register.
            k->kinds[k->count++] = !strncmp(kind, "buffer", m) ? BUFFER : !strncmp(kind, "real", m) ? REAL : WHOLE;
            p = kind + m;
        }
        solver->kernels[[[NSString alloc] initWithBytes:name length:(NSUInteger)(colon - name) encoding:NSUTF8StringEncoding]] = k;
    }
    all[@(library)] = solver;
    return solver;
}

NSString *mac_solver(const char *library, NSString **why) {
    VelashotSolver *solver = solver_of(library, why);
    return solver ? solver->source : nil;
}

// Arguments of the kernels: name=number. A later one hides an earlier one.
typedef struct { char name[NAME]; uint64_t value; } Bound;
typedef struct { Bound list[128]; int count; } Bounds;

// Read the arguments at `p` up to the end of the line.
static const char *arguments(const char *p, Bounds *to) {
    while (*p == ' ') {
        while (*p == ' ') p++;
        size_t n = strcspn(p, "= \n");
        if (p[n] != '=' || !n || n >= NAME) return NULL;
        Bound *b = NULL;
        for (int i = 0; i < to->count && !b; i++)
            if (!strncmp(to->list[i].name, p, n) && !to->list[i].name[n]) b = to->list + i;
        if (!b) {
            if (to->count == 128) return NULL;
            b = to->list + to->count++;
            memcpy(b->name, p, n);
            b->name[n] = 0;
        }
        char *end;
        b->value = strtoull(p + n + 1, &end, 10);
        if (end == p + n + 1) return NULL;
        p = end;
    }
    return *p == '\n' || !*p ? p : NULL;
}

static const Bound *bound(const Bounds *in, const char *name) {
    for (int i = 0; i < in->count; i++)
        if (!strcmp(in->list[i].name, name)) return in->list + i;
    return NULL;
}

// Without an encoder this only checks the step.
static bool encode(id<MTLComputeCommandEncoder> work, VelashotSolver *solver, NSString *name, uint64_t threads, const Bounds *own, const Bounds *common, uint32_t guard, NSString **why) {
    VelashotKernel *k = solver->kernels[name];
    if (!k) *why = [NSString stringWithFormat:@"there is no kernel %@", name];
    else if (threads > UINT32_MAX) *why = [NSString stringWithFormat:@"the kernel %@ has too many threads", name];
    if (*why) return false;
    if (!threads) return true;
    if (!k->pipeline && !(k->pipeline = mac_pipeline(solver->source, name, why))) return false;
    uint32_t words[WORDS] = {0};
    int count = 0, used = 0;
    NSUInteger slot = 0;
    [work setComputePipelineState:k->pipeline];
    for (int i = 0; i < k->count; i++) {
        const Bound *b = bound(own, k->names[i]);
        if (b) used++;
        else b = bound(common, k->names[i]);
        if (!b) {
            *why = [NSString stringWithFormat:@"the kernel %@ got no %s", name, k->names[i]];
            return false;
        }
        if (k->kinds[i] == BUFFER) {
            if (!buffer_of(b->value)) {
                *why = [NSString stringWithFormat:@"%s of the kernel %@ is in the empty buffer %llu", k->names[i], name, b->value];
                return false;
            }
            if (work) {
                [work setBuffer:buffer_of(b->value) offset:0 atIndex:slot++];
                used_now(b->value);
            }
        } else words[count++] = k->kinds[i] == REAL ? shorter(b->value) : (uint32_t)b->value;
    }
    if (used != own->count) {
        *why = [NSString stringWithFormat:@"the kernel %@ got an argument that it does not take", name];
        return false;
    }
    if (!work) return true;
    words[GUARD] = guard;
    [work setBytes:words length:sizeof words atIndex:WORDS_AT];
    [work setBuffer:buffers[HELD] offset:0 atIndex:HELD_AT];
    used_now(HELD);
    NSUInteger group = MIN(MIN((NSUInteger)GROUP, k->pipeline.maxTotalThreadsPerThreadgroup), (NSUInteger)threads);
    [work dispatchThreads:MTLSizeMake((NSUInteger)threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(group, 1, 1)];
    return true;
}

// Read a list of steps. Without an encoder this only checks them.
static bool walk(const char *library, VelashotSolver *solver, const char *steps, id<MTLComputeCommandEncoder> encoder, int *kernels, NSString **why) {
    static Bounds own, common;
    common.count = 0;
    uint32_t guard = 0;
    bool good = true;
    for (const char *p = steps; good && *p;) {
        const char *line = p, *end = NULL;
        if (*p == ':') end = arguments(p + 1, &common);
        else if (*p == '?') {
            char *after = (char *)p + 1;
            guard = p[1] == ' ' ? (uint32_t)strtoul(p + 1, &after, 10) + 1 : 0;
            end = guard <= HELD_WORDS ? after : NULL;
        } else {
            size_t n = strcspn(p, " \n");
            char *after = NULL;
            uint64_t threads = p[n] == ' ' ? strtoull(p + n, &after, 10) : 0;
            own.count = 0;
            ++*kernels;
            if (after && after != p + n && (end = arguments(after, &own)))
                good = encode(encoder, solver, [[NSString alloc] initWithBytes:p length:n encoding:NSUTF8StringEncoding], threads, &own, &common, guard, why);
        }
        if (good && (!end || (*end && *end != '\n'))) {
            *why = [NSString stringWithFormat:@"a step of the solver %s makes no sense: %.*s", library, (int)strcspn(line, "\n"), line];
            good = false;
        }
        if (good) p = *end ? end + 1 : end;
    }
    return good;
}

uint64_t mac_solved;

// Run kernels in order. Each line of `steps` is one of
//
//     NAME THREADS argument=number ...    a kernel, with a double as its bits
//     : argument=number ...               arguments for all kernels below
//     ? register                          skip the kernels below while it is not zero
//     ?                                   no longer
//
// Either all of them go to the GPU or, with a reason, none. This does not wait for them.
vx_result vx_ext_hostSolveRun(const char *library, const char *steps) {
    @autoreleasepool {
        NSString *why = nil;
        if (!mac_device(&why)) return mac_fail(@"%@", why);
        VelashotSolver *solver = solver_of(library, &why);
        if (!solver || !room(HELD, HELD_WORDS, &why)) return mac_fail(@"%@", why);
        int kernels = 0, again = 0;
        if (!walk(library, solver, steps, nil, &kernels, &why)) return mac_fail(@"%@", why);
        id<MTLComputeCommandEncoder> work = mac_compute();
        if (!work) {
            // A nil encoder means validation to walk(), never a successful dispatch.
            vx_ext_hostSolveOff(1);
            return mac_fail(@"cannot start a compute pass on the GPU");
        }
        if (!walk(library, solver, steps, work, &again, &why)) return mac_fail(@"%@", why);
        mac_step(kernels);
        mac_solved++;
        return mac_ok();
    }
}
