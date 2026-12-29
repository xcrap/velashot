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
id<MTLComputePipelineState> mac_pipeline(NSString *source, NSString *name, NSString **why);
// Wait for a command buffer and turn a failure into text.
bool mac_wait(id<MTLCommandBuffer> work, NSString *what, NSString **why);
#endif
