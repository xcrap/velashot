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
// Wait for a command buffer and turn a failure into text.
bool mac_wait(id<MTLCommandBuffer> work, NSString *what, NSString **why);
// The Metal source of a solver, from gpu_solve.m.
NSString *mac_solver(const char *library, NSString **why);
// How often this process solved or painted something on the GPU, apart from path tracing.
extern uint64_t mac_solved;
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
