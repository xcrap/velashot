// Shared by the macOS half of the native bridge. Every call that can fail
// returns a vx_result: the reason in `error`, never a wrong picture or file.
#ifndef VELASHOT_MAC_H
#define VELASHOT_MAC_H
@import Foundation;
@import Metal;
#include "vela.h"
#include <stdbool.h>
#include <string.h>

// Empty text means success.
static inline vx_result mac_ok(void) { return vx_ok("", 0); }

static inline vx_result mac_text(NSString *s) {
    const char *bytes = s.UTF8String ?: "";
    return vx_ok(bytes, strlen(bytes));
}

__attribute__((format(NSString, 1, 2)))
static inline vx_result mac_fail(NSString *format, ...) {
    va_list args;
    va_start(args, format);
    NSString *s = [[NSString alloc] initWithFormat:format arguments:args];
    va_end(args);
    return vx_error(s.UTF8String ?: "an error without a readable message");
}

static inline NSString *mac_reason(NSError *e) {
    return e ? e.localizedDescription : @"no reason given";
}

static inline double mac_double(uint64_t bits) {
    double x;
    memcpy(&x, &bits, sizeof x);
    return x;
}

static inline float mac_float(uint64_t bits) { return (float)mac_double(bits); }

static inline uint64_t mac_bits(double x) {
    uint64_t bits;
    memcpy(&bits, &x, sizeof bits);
    return bits;
}

// The GPU every pass shares. Nil with a reason when there is none to use.
id<MTLDevice> mac_device(NSString **why);
id<MTLCommandQueue> mac_queue(void);
id<MTLFunction> mac_function(NSString *source, NSString *name, NSString **why);
id<MTLComputePipelineState> mac_pipeline(NSString *source, NSString *name, NSString **why);
id<MTLComputePipelineState> mac_pipeline_with(NSString *source, NSString *name, NSArray<NSString *> *tests, NSString **why);
NSString *mac_archive_source(NSString *source);
id<MTLComputePipelineState> mac_compute_state(NSString *sourceKey, NSString *key, MTLComputePipelineDescriptor *shape, NSError **error);
id<MTLRenderPipelineState> mac_sprite_state(NSString *source, MTLRenderPipelineDescriptor *shape, NSError **error);
// Wait for a command buffer and turn a failure into text.
bool mac_wait(id<MTLCommandBuffer> work, NSString *what, NSString **why);
// ---- gpu_queue.m: work that nobody waits for yet ----
// The open command buffer, with no encoder in it, and the encoder for kernels. The number of
// the open one is `mac_serial`. Call `mac_step` after each step: it sends the work off when
// the GPU has nothing to do or many steps have come together.
id<MTLCommandBuffer> mac_work(void);
id<MTLComputeCommandEncoder> mac_compute(void);
uint64_t mac_serial(void);
void mac_step(int kernels);
void mac_send(void);
// Whether the GPU is done with that command buffer. The others wait for it, or for all work.
bool mac_passed(uint64_t serial);
bool mac_until(uint64_t serial, NSString **why);
bool mac_finish(NSString **why);
void mac_break(void);
// Buffers that go around. Who gives one back says which command buffer used it last.
id<MTLBuffer> mac_get(uint64_t bytes, bool idle, NSString **why);
void mac_give(id<MTLBuffer> buffer, uint64_t serial);
void mac_forget(void);

// ---- gpu_canvas.m: canvases with their pixels on the GPU ----
// Numbers of buffers from here on belong to canvases.
enum { MAC_CANVASES = 256, MAC_CANVAS_MOST = 1040 };
id<MTLBuffer> mac_canvas(uint64_t slot);
void mac_canvas_used(uint64_t slot);
void mac_canvas_home(void);
bool mac_canvas_rgb(uint64_t *c, uint64_t len, id<MTLBuffer> pixels);
// Pixels that the GPU has come back at the first touch, but only one thread may touch them.
// So call this before threads or the system get a canvas or anything else from Vela.
static inline void mac_wake(const uint64_t *words, uint64_t len) {
    if (len > 8) (void)*(volatile const uint64_t *)(words + 8);
}
// The same for one that they write to.
static inline void mac_wake_mut(uint64_t *words, uint64_t len) {
    if (len > 8) *(volatile uint64_t *)(words + 8) = *(volatile uint64_t *)(words + 8);
}

// The Metal source of a solver, from gpu_solve.m.
NSString *mac_solver(const char *library, NSString **why);
// How often this process solved or painted something on the GPU, apart from path tracing.
extern uint64_t mac_solved;
uint8_t *mac_frame_buffer(uint64_t slot, uint64_t bytes, bool wait);
// A failure that leaves the scene to the CPU.
vx_result mac_refuse(NSString *why);
// Whether a new command waits, and the failure that says so. See hostCalled in native/pool.c.
uint64_t vx_ext_hostCalled(void);
static inline bool mac_called(void) { return vx_ext_hostCalled() != 0; }
vx_result mac_stop(void);
// Scenes of packages/worldwide, in gpu_wide.m. `film` takes the words of
// tracewide.exposeBy, and `extra` packs what the plain tracer has no place for.
// Counts a finished film in `pictures`.
vx_result mac_wide(uint64_t *film, uint64_t filmLen, const uint64_t *world, uint64_t worldLen, const uint64_t *plan, uint64_t planLen,
                   const uint64_t *lut, uint64_t lutLen, const uint64_t *digits, uint64_t digitsLen, const uint64_t *extra, uint64_t extraLen,
                   uint64_t *pictures);
#endif
