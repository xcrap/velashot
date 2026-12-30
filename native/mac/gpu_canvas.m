// Canvases whose newest pixels are on the GPU, for packages/gpucanvas.
//
// Such a canvas is an ordinary array of Vela, but its pixels begin on a page of memory of
// their own. While the GPU has the newest ones, these pages are locked. Code that reads or
// writes a pixel on the CPU, in a package or in a film, then stops at the page, `fault`
// brings the pixels back, and the code goes on where it was. So nobody can see old pixels or
// lose new ones, and no package has to know about any of this.
//
// The hooks in arrays.m place the one array that hostPixels announced and tell us
// when a canvas has ended. All other allocations go to the system.
#import "mac.h"
#include "arrays.h"
#include "paint.h"
#include <crt_externs.h>
#include <errno.h>
#include <math.h>
#include <os/lock.h>
#include <pthread.h>
#include <signal.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <unistd.h>

enum { PAGE = 16384, HEAD = 8, HEAD_BYTES = HEAD * 8, RECORDS = MAC_CANVAS_MOST - MAC_CANVASES, GUESTS = 16 };

// Where the newest pixels are. A new canvas is black, and no page of it exists yet.
typedef enum { UNUSED = 0, BLACK, CPU, BOTH, GPU } Where;

typedef struct {
    Where where;
    // The pages with the pixels, and the words of the array, which begin 64 bytes before.
    // A guest is an array from elsewhere. It has no pages, so its pixels go there and back.
    uint8_t *pages;
    size_t bytes;
    uint64_t *words, count;
    // The command buffer that used the twin last, and when a package asked for it.
    uint64_t serial, asked;
    // The frame that it was made in, for `hostCanvasGuard`.
    uint64_t frame;
    // Whether the pages have ever held a pixel, and the header that the twin has.
    bool used;
    uint32_t head[HEAD];
} Record;

static Record records[RECORDS];
static id<MTLBuffer> twins[RECORDS];
// All pages lie between these two, so most pointers need one comparison.
static uintptr_t low = UINTPTR_MAX, high;
static int highest;
static uint64_t clock_, twinBytes, frame_;
static bool guarded, lost, forked;
static os_unfair_lock lock = OS_UNFAIR_LOCK_INIT;

uint64_t vx_ext_hostSolveOff(uint64_t leave);

// One snapshot per worker. Its key is the actual drawing list up to an item
// boundary chosen by stage. The rig stays immutable while the worker owns it.
enum { STAGE_WORDS = 65536, STAGE_BYTES = 64 << 20 };
static struct {
    bool active;
    const uint64_t *rig;
    uint64_t rigLen, header[HEAD - 1], count, saved, serial;
    Record *target;
} stage;
static uint64_t stageKey[STAGE_WORDS];
static id<MTLBuffer> snapshot;
static uint64_t restores;

static void forget_stage(void) {
    if (forked) return;
    if (snapshot) mac_give(snapshot, stage.serial);
    snapshot = nil;
    memset(&stage, 0, sizeof stage);
}

// ---- Pages ----

static void protect(Record *r, int how) {
    if (mprotect(r->pages, r->bytes, how)) {
        static const char text[] = "velashot: cannot lock the pixels of a canvas\n";
        write(2, text, sizeof text - 1);
        _exit(1);
    }
}

static void move_to(Record *r, Where where) {
    static const int how[] = {[BLACK] = PROT_NONE, [CPU] = PROT_READ | PROT_WRITE, [BOTH] = PROT_READ, [GPU] = PROT_NONE};
    if (r->pages && how[r->where] != how[where]) protect(r, how[where]);
    if (where == CPU) r->used = true;
    r->where = where;
}

static Record *record_of(const void *address) {
    uintptr_t a = (uintptr_t)address;
    if (a < low || a >= high) return NULL;
    for (int i = 0; i < highest; i++) {
        Record *r = records + i;
        if (r->where && r->pages && a >= (uintptr_t)r->pages - HEAD_BYTES && a < (uintptr_t)r->pages + r->bytes) return r;
    }
    return NULL;
}

static uint64_t slot_of(const Record *r) { return MAC_CANVASES + (uint64_t)(r - records); }

// Only a canvas owned by this frame can accept deferred ink. The list ends
// on a change of destination, before any other GPU use or CPU access, or
// when full. Discarding a canvas also discards its unneeded ink.
static Record *painting;
static uint32_t inkChannels;
static PaintList ink;

static void forget_ink(void) {
    painting = NULL;
    ink.count = ink.links = 0;
}

// The first read of a locked pixel may flush a list in the fault handler.
// Compile its pipeline on the first draw, before any such access.
static id<MTLComputePipelineState> inkPipeline;

static bool ready_ink(NSString **why) {
    if (!inkPipeline) {
        NSString *source = mac_solver("paint", why);
        if (source) inkPipeline = mac_pipeline(source, @"paintSpans", why);
    }
    return inkPipeline != nil;
}

static bool flush_ink(NSString **why) {
    if (!painting) return true;
    id<MTLBuffer> list = mac_get(paint_bytes(&ink), true, why);
    id<MTLComputeCommandEncoder> encoder = list ? mac_compute() : nil;
    if (!encoder) {
        if (!*why) *why = @"cannot draw the runs of a canvas";
        lost = true;
        forget_ink();
        return false;
    }
    paint_pack(&ink, list.contents);
    uint32_t tiles = paint_tiles(&ink);
    uint32_t args[] = {ink.firstTile * PAINT_TILE, (uint32_t)((painting->count - HEAD) / inkChannels), inkChannels, tiles};
    [encoder setComputePipelineState:inkPipeline];
    [encoder setBuffer:twins[painting - records] offset:0 atIndex:0];
    [encoder setBuffer:list offset:0 atIndex:1];
    [encoder setBytes:args length:sizeof args atIndex:2];
    NSUInteger threads = tiles * PAINT_TILE;
    NSUInteger group = MIN(threads, MIN((NSUInteger)256, inkPipeline.maxTotalThreadsPerThreadgroup));
    [encoder dispatchThreads:MTLSizeMake(threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(group, 1, 1)];
    painting->serial = mac_serial();
    mac_give(list, painting->serial);
    forget_ink();
    mac_step(1);
    mac_solved++;
    return true;
}

static void drop_twin(Record *r) {
    if (r == painting) forget_ink();
    id<MTLBuffer> twin = twins[r - records];
    if (!twin) return;
    twinBytes -= twin.length;
    twins[r - records] = nil;
    // A child of a fork must not even release what belongs to Metal.
    if (forked) (void)CFBridgingRetain(twin);
    else mac_give(twin, r->serial);
}

// ---- Pixels there and back ----

enum { PART = 1 << 16 };

static void in_parts(uint64_t count, void (^part)(uint64_t from, uint64_t to)) {
    if (count <= PART) part(0, count);
    else dispatch_apply((size_t)((count + PART - 1) / PART), DISPATCH_APPLY_AUTO, ^(size_t i) { part(i * PART, MIN(count, (i + 1) * (uint64_t)PART)); });
}

static void to_floats(const uint64_t *from, float *to, uint64_t count) {
    in_parts(count, ^(uint64_t a, uint64_t b) {
        const double *x = (const double *)from;
        for (uint64_t i = a; i < b; i++) {
            // A number that is only too large for a float stays a number.
            double most = isfinite(x[i]) ? fmin(fmax(x[i], -3.0e38), 3.0e38) : x[i];
            to[i] = (float)most;
        }
    });
}

static void to_doubles(const float *from, uint64_t *to, uint64_t count) {
    in_parts(count, ^(uint64_t a, uint64_t b) {
        double *x = (double *)to;
        for (uint64_t i = a; i < b; i++) x[i] = from[i];
    });
}

// The words of the header as the kernels read them: numbers stay whole and doubles become
// floats, as in gpu_solve.m.
static void header(const uint64_t *from, uint32_t *to) {
    for (int i = 0; i < HEAD; i++) {
        float f = (float)mac_double(from[i]);
        if (from[i] >> 32) memcpy(to + i, &f, 4);
        else to[i] = (uint32_t)from[i];
    }
}

// The GPU failed, and with it went pixels that nobody else has. The film runner draws the
// frame again on the CPU when all of them belong to that frame. Everybody else stops here,
// because a wrong picture must not get out.
static void lose(Record *r, NSString *why) {
    if (!guarded || (r->pages && r->frame < frame_)) {
        fprintf(stderr, "velashot: %s, and a picture was lost. Without --gpu the CPU draws everything\n", why.UTF8String ?: "the GPU failed");
        _exit(1);
    }
    lost = true;
}

// Bring the newest pixels back to the array. It keeps its twin.
static void home(Record *r) {
    if (r->where != GPU) return;
    NSString *why = nil;
    bool good = (r != painting || flush_ink(&why)) && mac_until(r->serial, &why);
    if (r->pages) protect(r, PROT_READ | PROT_WRITE);
    if (!good) {
        lose(r, why);
        // A guest is copied back synchronously. Its original words are still good, even
        // if the array predates the frame. Only blank pages of the discarded frame.
        if (r->pages) memset(r->words + HEAD, 0, (r->count - HEAD) * 8);
        r->used = true;
        r->where = CPU;
        drop_twin(r);
        return;
    }
    to_doubles((const float *)twins[r - records].contents + HEAD, r->words + HEAD, r->count - HEAD);
    if (r->pages) protect(r, PROT_READ);
    r->used = true;
    r->where = BOTH;
}

static struct sigaction before[2];

// A thread touched a page that is locked. SIGBUS comes for ours, and SIGSEGV on some systems.
static void fault(int signal, siginfo_t *info, void *context) {
    (void)context;
    int saved = errno;
    os_unfair_lock_lock(&lock);
    Record *r = record_of(info->si_addr);
    if (r) {
        // Another thread may have been here first, and then the access just happens again.
        if (r->where == GPU) @autoreleasepool { home(r); }
        else if (r->where == BLACK || r->where == BOTH) {
            move_to(r, CPU);
            drop_twin(r);
        }
    }
    os_unfair_lock_unlock(&lock);
    errno = saved;
    // Not ours: the access happens again without this handler, and the program ends as it
    // would have without us.
    if (!r) sigaction(signal, &before[signal == SIGBUS], NULL);
}

// ---- Forks ----

// A child cannot use Metal, so every canvas comes home before one starts.
static void before_fork(void) {
    os_unfair_lock_lock(&lock);
    @autoreleasepool {
        for (int i = 0; i < highest; i++) home(records + i);
    }
}
static void after_fork(void) { os_unfair_lock_unlock(&lock); }
static void in_child(void) {
    lock = OS_UNFAIR_LOCK_INIT;
    forked = true;
}

static void prepare(void) {
    static bool ready;
    if (ready) return;
    ready = true;
    struct sigaction ours = {.sa_sigaction = fault, .sa_flags = SA_SIGINFO};
    sigaction(SIGSEGV, &ours, &before[0]);
    sigaction(SIGBUS, &ours, &before[1]);
    pthread_atfork(before_fork, after_fork, in_child);
}

// ---- Arrays ----

static _Thread_local uint64_t announced;

static bool chosen(void) {
    static int known;
    if (!known) {
        known = 1;
        char **argv = *_NSGetArgv();
        for (int i = 1; i < *_NSGetArgc(); i++)
            if (!strcmp(argv[i], "--gpu")) known = 2;
    }
    return known == 2;
}

uint64_t vx_ext_hostNoted(uint64_t i);

// The next array of so many words is a canvas. `always` is 1 for tests, and otherwise only a
// run with --gpu gets one. Gives whether it will be.
uint64_t vx_ext_hostPixels(uint64_t words, uint64_t always) {
    announced = 0;
    if (words <= HEAD || forked) return 0;
    // 4 is host.recording: the runner only wants the items of a stage.
    if (!always && (!chosen() || vx_ext_hostNoted(4) == 4)) return 0;
    if (vx_ext_hostSolveOff(0) || !mac_device(NULL)) return 0;
    announced = words;
    return 1;
}

static uint64_t *place(uint64_t words) {
    Record *r = NULL;
    os_unfair_lock_lock(&lock);
    for (int i = 0; i < RECORDS - GUESTS && !r; i++)
        if (!records[i].where) r = records + i;
    uint64_t *out = NULL;
    size_t bytes = ((words - HEAD) * 8 + PAGE - 1) / PAGE * PAGE;
    uint8_t *map = r ? mmap(NULL, bytes + PAGE, PROT_NONE, MAP_ANON | MAP_PRIVATE, -1, 0) : MAP_FAILED;
    if (map != MAP_FAILED && !mprotect(map, PAGE, PROT_READ | PROT_WRITE)) {
        prepare();
        *r = (Record){.where = BLACK, .pages = map + PAGE, .bytes = bytes, .words = (uint64_t *)(map + PAGE - HEAD_BYTES), .count = words, .frame = frame_};
        if ((uintptr_t)map < low) low = (uintptr_t)map;
        if ((uintptr_t)map + PAGE + bytes > high) high = (uintptr_t)map + PAGE + bytes;
        if (r - records >= highest) highest = (int)(r - records) + 1;
        out = r->words;
    }
    os_unfair_lock_unlock(&lock);
    return out;
}

static void *allocate_array(size_t count, size_t size) {
    if (!announced) return NULL;
    uint64_t words = announced;
    size_t bytes;
    if (__builtin_mul_overflow(count, size, &bytes) || bytes != words * 8) return NULL;
    announced = 0;
    return place(words);
}

static bool release_array(void *p) {
    uintptr_t a = (uintptr_t)p;
    if (a >= low && a < high) {
        os_unfair_lock_lock(&lock);
        Record *r = record_of(p);
        if (r && r->words == p) {
            if (stage.target == r) stage.target = NULL;
            drop_twin(r);
            uint8_t *map = r->pages - PAGE;
            size_t bytes = r->bytes + PAGE;
            *r = (Record){0};
            // The pages go back to the system, and with them their lock. The next array that
            // gets this address has new ones.
            munmap(map, bytes);
            os_unfair_lock_unlock(&lock);
            return true;
        }
        os_unfair_lock_unlock(&lock);
    }
    return false;
}

__attribute__((constructor))
static void register_arrays(void) {
    mac_arrays(allocate_array, release_array);
}

// ---- For packages/gpucanvas ----

id<MTLBuffer> mac_canvas(uint64_t slot) { return slot >= MAC_CANVASES && slot < MAC_CANVAS_MOST ? twins[slot - MAC_CANVASES] : nil; }

void mac_canvas_used(uint64_t slot) { records[slot - MAC_CANVASES].serial = mac_serial(); }

// All pixels to the CPU, and no twin stays: the process leaves the GPU.
void mac_canvas_home(void) {
    os_unfair_lock_lock(&lock);
    forget_stage();
    for (int i = 0; i < RECORDS; i++) {
        Record *r = records + i;
        home(r);
        if (r->where == BOTH) move_to(r, CPU);
        drop_twin(r);
        if (r->where && !r->pages) *r = (Record){0};
    }
    os_unfair_lock_unlock(&lock);
}

// Send home whoever was not asked for the longest time, when the twins take too much room.
static void make_room(uint64_t bytes) {
    uint64_t most = mac_device(NULL).recommendedMaxWorkingSetSize / 8;
    while (twinBytes + bytes > most) {
        Record *oldest = NULL;
        for (int i = 0; i < highest; i++) {
            Record *r = records + i;
            // One step works on a few canvases at once, and none of them may go.
            if (twins[i] && r->asked + 8 < clock_ && (!oldest || r->asked < oldest->asked)) oldest = r;
        }
        if (!oldest) return;
        home(oldest);
        if (oldest->where == BOTH) move_to(oldest, CPU);
        drop_twin(oldest);
    }
}

static bool new_twin(Record *r, bool idle, NSString **why) {
    drop_twin(r);
    uint64_t bytes = r->count * 4;
    make_room(bytes);
    id<MTLBuffer> twin = mac_get(bytes, idle, why);
    if (!twin) return false;
    twins[r - records] = twin;
    twinBytes += twin.length;
    r->serial = 0;
    return true;
}

// A place for an array from elsewhere. It is the one that was not asked for the longest time.
static Record *guest(const uint64_t *words, uint64_t count) {
    Record *r = records + RECORDS - GUESTS;
    for (int i = RECORDS - GUESTS; i < RECORDS; i++) {
        if (records[i].words == words) { r = records + i; break; }
        if (records[i].asked < r->asked) r = records + i;
    }
    uint64_t serial = r->serial;
    if (r->count != count) {
        drop_twin(r);
        serial = 0;
    }
    *r = (Record){.where = CPU, .words = (uint64_t *)(uintptr_t)words, .count = count, .serial = serial};
    return r;
}

// The header of a twin that the GPU may still use. It goes there in the order of the work.
static bool send_header(Record *r, const uint32_t *now, NSString **why) {
    enum { HEADERS = 1024 };
    static id<MTLBuffer> ring;
    static uint64_t serials[HEADERS];
    static int at;
    if (!ring && !(ring = mac_get(HEADERS * sizeof r->head, true, why))) return false;
    if (!mac_until(serials[at], why)) return false;
    id<MTLBlitCommandEncoder> copy = [mac_work() blitCommandEncoder];
    if (!copy) {
        *why = @"cannot copy a canvas header on the GPU";
        return false;
    }
    memcpy((uint8_t *)ring.contents + (size_t)at * sizeof r->head, now, sizeof r->head);
    [copy copyFromBuffer:ring sourceOffset:(NSUInteger)at * sizeof r->head toBuffer:twins[r - records] destinationOffset:0 size:sizeof r->head];
    [copy endEncoding];
    r->serial = serials[at] = mac_serial();
    at = (at + 1) % HEADERS;
    mac_step(1);
    return true;
}

static bool bring(Record *r, id<MTLBuffer> start, bool overwrite, NSString **why) {
    r->asked = ++clock_;
    int i = (int)(r - records);
    // The header lies on a page that is never locked, so it may have changed. Word 7 is the
    // look of a stage. No kernel wants it, and it changes often.
    uint32_t now[HEAD];
    header(r->words, now);
    now[7] = 0;
    if (r->where == BLACK) {
        // A saved stage or a full opaque run can replace the clear. The header
        // always comes from this canvas.
        if (!new_twin(r, false, why)) return false;
        if (!overwrite) {
            id<MTLBlitCommandEncoder> fill = [mac_work() blitCommandEncoder];
            if (!fill) {
                *why = @"cannot initialize a canvas on the GPU";
                return false;
            }
            if (start) {
                [fill copyFromBuffer:start sourceOffset:0 toBuffer:twins[i] destinationOffset:HEAD * 4 size:(r->count - HEAD) * 4];
                if (start == snapshot) stage.serial = mac_serial();
            } else {
                [fill fillBuffer:twins[i] range:NSMakeRange(HEAD * 4, (r->count - HEAD) * 4) value:0];
            }
            [fill endEncoding];
            r->serial = mac_serial();
        }
        if (!send_header(r, now, why)) return false;
        r->where = GPU;
    } else if (r->where == CPU) {
        if ((!twins[i] || !mac_passed(r->serial)) && !new_twin(r, true, why)) return false;
        memcpy(twins[i].contents, now, sizeof now);
        to_floats(r->words + HEAD, (float *)twins[i].contents + HEAD, r->count - HEAD);
        if (r->pages) move_to(r, BOTH);
    } else if (memcmp(r->head, now, sizeof now) && !send_header(r, now, why)) return false;
    memcpy(r->head, now, sizeof now);
    return true;
}

static bool is_canvas(const uint64_t *c, uint64_t len) {
    uint64_t pixels, words;
    return len > HEAD && !__builtin_mul_overflow(c[0], c[1], &pixels) && !__builtin_mul_overflow(pixels, c[4] == 4 ? 4 : 3, &words) && words <= len - HEAD;
}

static Record *find(const uint64_t *c, uint64_t len) {
    Record *r = record_of(c);
    return r && r->words == c && r->count == len ? r : NULL;
}

// ---- The unchanged beginning of a stage ----

// Each enter starts a new lifetime, even if an allocator reused the address.
uint64_t vx_ext_hostStageRig(const uint64_t *rig, uint64_t len, uint64_t enter) {
    if (forked) return 0;
    os_unfair_lock_lock(&lock);
    if (enter != 2) {
        forget_stage();
        if (enter == 1) {
            stage.rig = rig;
            stage.rigLen = len;
            stage.active = true;
        }
    }
    bool same = stage.active && stage.rig == rig && stage.rigLen == len;
    os_unfair_lock_unlock(&lock);
    return same;
}

// A plain tracer produces contiguous float RGB, already in the twin's
// format. A fresh canvas can adopt a blit of those pixels without ever
// touching its double-precision pages. The original stays in the trace
// cache, independent of subsequent drawing and film looks.
bool mac_canvas_rgb(uint64_t *c, uint64_t len, id<MTLBuffer> pixels) {
    if (!guarded || lost || forked || len <= HEAD || c[4] == 4 ||
        pixels.length / 4 != len - HEAD || vx_ext_hostSolveOff(0)) return false;
    bool ok = false;
    os_unfair_lock_lock(&lock);
    Record *r = find(c, len);
    if (r && r->where == BLACK && r->frame == frame_) {
        NSString *why = nil;
        ok = flush_ink(&why) && bring(r, pixels, false, &why);
        if (!ok) lost = true;
    }
    os_unfair_lock_unlock(&lock);
    return ok;
}

static Record *stage_canvas(const uint64_t *c, uint64_t len) {
    if (!stage.active || !guarded || lost || forked || vx_ext_hostSolveOff(0) ||
        vx_ext_hostNoted(4) == 4 || len > HEAD + STAGE_BYTES / 4) return NULL;
    Record *r = find(c, len);
    if (!r || r->frame != frame_ || !is_canvas(c, len) ||
        c[0] * c[1] * (c[4] == 4 ? 4 : 3) != len - HEAD) return NULL;
    return r;
}

// Word 7 (the look) belongs to this frame's finish, never to its cached pixels.
uint64_t vx_ext_hostStageMatch(const uint64_t *c, uint64_t len, const uint64_t *key, uint64_t words) {
    if (words && words <= STAGE_WORDS) mac_wake(key, words);
    os_unfair_lock_lock(&lock);
    Record *r = stage_canvas(c, len);
    uint64_t same = 0;
    stage.target = NULL;
    if (r && r->where == BLACK && words && words <= STAGE_WORDS) {
        if (!memcmp(stage.header, c, sizeof stage.header)) {
            while (same < stage.count && same < words && stageKey[same] == key[same]) same++;
        }
        memcpy(stage.header, c, sizeof stage.header);
        memcpy(stageKey + same, key + same, (words - same) * sizeof *key);
        stage.count = words;
        stage.target = r;
    } else stage.count = 0;
    if (same < stage.saved) stage.saved = 0;
    os_unfair_lock_unlock(&lock);
    return same;
}

uint64_t vx_ext_hostStageRestore(uint64_t *c, uint64_t len) {
    os_unfair_lock_lock(&lock);
    Record *r = stage_canvas(c, len);
    uint64_t words = 0;
    if (r && r == stage.target && r->where == BLACK && stage.saved &&
        !memcmp(stage.header, c, sizeof stage.header)) @autoreleasepool {
        NSString *why = nil;
        if (flush_ink(&why) && bring(r, snapshot, false, &why)) {
            words = stage.saved;
            restores++;
        } else lost = true;
    }
    os_unfair_lock_unlock(&lock);
    return words;
}

// Only GPU pixels are eligible. Never round a CPU result just to cache it.
// Both directions use the same command queue as the draws around them.
uint64_t vx_ext_hostStageSave(const uint64_t *c, uint64_t len, uint64_t words) {
    os_unfair_lock_lock(&lock);
    Record *r = stage_canvas(c, len);
    bool saved = false;
    if (r && r == stage.target && (r->where == GPU || r->where == BOTH) &&
        words && words <= stage.count && !memcmp(stage.header, c, sizeof stage.header)) @autoreleasepool {
        uint64_t bytes = (len - HEAD) * 4;
        if (snapshot.length < bytes) {
            if (snapshot) mac_give(snapshot, stage.serial);
            stage.saved = 0;
            snapshot = mac_get(bytes, false, NULL);
        }
        NSString *why = nil;
        if (snapshot && flush_ink(&why)) {
            id<MTLBlitCommandEncoder> copy = [mac_work() blitCommandEncoder];
            if (copy) {
                [copy copyFromBuffer:twins[r - records] sourceOffset:HEAD * 4 toBuffer:snapshot destinationOffset:0 size:bytes];
                [copy endEncoding];
                stage.serial = r->serial = mac_serial();
                stage.saved = words;
                mac_step(1);
                saved = true;
            }
        }
        stage.target = NULL;
    }
    os_unfair_lock_unlock(&lock);
    return saved;
}

// A contiguous run of premultiplied ink. Keep is separate from alpha so
// clipping can multiply all four channels without adding any color.
// A zero return leaves this run to the original Vela loop.
uint64_t vx_ext_hostCanvasInk(uint64_t *c, uint64_t len, uint64_t first, uint64_t stop,
                              uint64_t red, uint64_t green, uint64_t blue, uint64_t alpha, uint64_t keep) {
    if (!guarded || lost || forked || len <= HEAD || len > UINT32_MAX || first >= stop ||
        (uintptr_t)c < low || (uintptr_t)c >= high || vx_ext_hostSolveOff(0) || vx_ext_hostNoted(4) == 4) return 0;
    uint32_t channels = c[4] == 4 ? 4 : 3;
    uint64_t pixels = (len - HEAD) / channels;
    if (stop > pixels || pixels < 16384 || (stop - 1) / PAINT_TILE - first / PAINT_TILE >= PAINT_LINKS) return 0;
    PaintRun run = {(uint32_t)first, (uint32_t)stop, mac_float(red), mac_float(green), mac_float(blue),
                    mac_float(alpha), mac_float(keep)};
    os_unfair_lock_lock(&lock);
    if (painting && painting->words == c && painting->count == len && inkChannels == channels && paint_add(&ink, run)) {
        os_unfair_lock_unlock(&lock);
        return 1;
    }
    Record *r = find(c, len);
    bool drawn = false;
    if (r && r->frame == frame_) @autoreleasepool {
        NSString *why = nil;
        bool overwrite = !first && stop * channels == len - HEAD && run.keep == 0;
        if (ready_ink(&why) && flush_ink(&why) && bring(r, nil, overwrite, &why)) {
            if (r->where == BOTH) move_to(r, GPU);
            painting = r;
            inkChannels = channels;
            drawn = paint_add(&ink, run);
        } else {
            lost = true;
        }
    }
    os_unfair_lock_unlock(&lock);
    return drawn;
}

// The number of the buffer with the newest pixels of a canvas or plate. Nobody waits for the GPU.
vx_count vx_ext_hostCanvasBring(const uint64_t *c, uint64_t len) {
    @autoreleasepool {
        NSString *why = nil;
        if (!mac_device(&why)) return (vx_count){0, vx_error(why.UTF8String).error};
        if (vx_ext_hostSolveOff(0)) return (vx_count){0, vx_error("this process has left the GPU").error};
        if (!is_canvas(c, len)) return (vx_count){0, vx_error("this is not a canvas").error};
        os_unfair_lock_lock(&lock);
        Record *r = find(c, len);
        if (!r) r = guest(c, len);
        bool good = flush_ink(&why) && bring(r, nil, false, &why);
        if (!good && guarded) lost = true;
        os_unfair_lock_unlock(&lock);
        return good ? (vx_count){slot_of(r), vx_ok("", 0).error} : (vx_count){0, vx_error(why.UTF8String ?: "no reason given").error};
    }
}

// A kernel wrote to that buffer.
void vx_ext_hostCanvasTouched(uint64_t *c, uint64_t len) {
    os_unfair_lock_lock(&lock);
    Record *r = find(c, len);
    if (r) {
        if (r->where == BOTH) move_to(r, GPU);
    } else {
        for (int i = RECORDS - GUESTS; i < RECORDS; i++)
            if (records[i].words == c && records[i].count == len) r = records + i;
        // Nothing can lock a guest, so its pixels come home at once.
        if (r) @autoreleasepool {
            r->where = GPU;
            home(r);
            r->where = CPU;
        }
    }
    os_unfair_lock_unlock(&lock);
}

// 0 when the CPU has the newest pixels, 1 when the GPU has them too or alone, and 2 for a new
// canvas, which is black.
uint64_t vx_ext_hostCanvasThere(const uint64_t *c, uint64_t len) {
    if ((uintptr_t)c < low || (uintptr_t)c >= high) return 0;
    os_unfair_lock_lock(&lock);
    Record *r = find(c, len);
    uint64_t out = !r || r->where == CPU ? 0 : r->where == BLACK ? 2 : 1;
    os_unfair_lock_unlock(&lock);
    return out;
}

// Make a canvas black without looking at its pixels. 0 when the CPU has to do it.
uint64_t vx_ext_hostCanvasErase(uint64_t *c, uint64_t len) {
    if ((uintptr_t)c < low || (uintptr_t)c >= high) return 0;
    os_unfair_lock_lock(&lock);
    Record *r = find(c, len);
    if (r && !forked && !vx_ext_hostSolveOff(0)) {
        // Pages that the CPU used go back, and new ones are black.
        if (r->used && mmap(r->pages, r->bytes, PROT_NONE, MAP_ANON | MAP_PRIVATE | MAP_FIXED, -1, 0) == MAP_FAILED) r = NULL;
        if (r) {
            if (stage.target == r) stage.target = NULL;
            r->used = false;
            r->where = BLACK;
            @autoreleasepool { drop_twin(r); }
        }
    } else r = NULL;
    os_unfair_lock_unlock(&lock);
    return r != NULL;
}

void vx_ext_hostCanvasSettle(const uint64_t *c, uint64_t len) {
    os_unfair_lock_lock(&lock);
    Record *r = find(c, len);
    if (r) @autoreleasepool { home(r); }
    os_unfair_lock_unlock(&lock);
}

// For the film runner. A frame cannot go out until every command that made it has
// finished. On failure release its twins while the frame can still be discarded.
// The caller then leaves the GPU and draws the entire frame again.
uint64_t vx_ext_hostCanvasGuard(uint64_t on) {
    // A package can ask whether a failure can still be recovered by redrawing.
    if (on == 2) return guarded && !lost;
    if (on == 3) return guarded;
    if (on) {
        frame_++;
        guarded = true;
        lost = false;
        return 0;
    }
    if (!guarded) return 0;
    if (!forked && mac_device(NULL)) @autoreleasepool {
        NSString *why = nil;
        if (!flush_ink(&why)) lost = true;
        if (!mac_finish(NULL)) lost = true;
        if (lost) mac_canvas_home();
    }
    bool retry = lost || vx_ext_hostSolveOff(0);
    guarded = false;
    lost = false;
    return retry;
}

// 0 how many canvases there are, 1 the bytes of their twins, 2 stage restores.
uint64_t vx_ext_hostCanvasCount(uint64_t what) {
    if (what == 1) return twinBytes;
    if (what == 2) return restores;
    // For tests/gpucanvas.py: an access outside of all canvases.
    if (what == 99) return *(volatile uint64_t *)(uintptr_t)16;
    uint64_t n = 0;
    for (int i = 0; i < RECORDS; i++) n += records[i].where != UNUSED;
    return n;
}
