// The work that waits for the GPU. Kernels and pictures go into one command buffer after
// another without a stop, and only who needs a result waits. The order stays, because all of
// it goes through one queue and Metal watches which buffer each step writes.
#import "mac.h"
#include <os/lock.h>

// So many kernels go to the GPU at once while it is busy, and any number when it is idle.
enum { STEPS = 64, FLIGHTS = 16 };

static id<MTLCommandBuffer> pending;
static id<MTLComputeCommandEncoder> encoder;
static int steps;
// Command buffers have numbers. `flying` holds those that may still run, the oldest first.
static uint64_t opened = 1, finished;
static id<MTLCommandBuffer> flying[FLIGHTS];
static int flights;
static NSString *broken;

uint64_t mac_serial(void) { return opened; }

static void retire(id<MTLCommandBuffer> work) {
    if ((work.status != MTLCommandBufferStatusCompleted || work.error) && !broken) broken = mac_reason(work.error);
    finished++;
}

// Drop the oldest ones that are done.
static void look(void) {
    int done = 0;
    while (done < flights && flying[done].status >= MTLCommandBufferStatusCompleted) retire(flying[done++]);
    for (int i = 0; i < flights; i++) flying[i] = i + done < flights ? flying[i + done] : nil;
    flights -= done;
}

bool mac_passed(uint64_t serial) {
    if (serial <= finished) return true;
    look();
    return serial <= finished;
}

static void end_encoder(void) {
    [encoder endEncoding];
    encoder = nil;
}

id<MTLCommandBuffer> mac_work(void) {
    if (encoder) end_encoder();
    if (!pending) pending = [mac_queue() commandBuffer];
    return pending;
}

id<MTLComputeCommandEncoder> mac_compute(void) {
    if (!encoder) encoder = [mac_work() computeCommandEncoder];
    return encoder;
}

void mac_send(void) {
    if (!pending) return;
    if (encoder) end_encoder();
    if (flights == FLIGHTS) {
        [flying[0] waitUntilCompleted];
        look();
    }
    [pending commit];
    flying[flights++] = pending;
    pending = nil;
    steps = 0;
    opened++;
}

void mac_step(int kernels) {
    steps += kernels;
    look();
    if (!flights || steps >= STEPS) mac_send();
}

bool mac_until(uint64_t serial, NSString **why) {
    if (serial >= opened) mac_send();
    while (finished < serial && flights) {
        [flying[0] waitUntilCompleted];
        look();
    }
    if (!broken) return true;
    if (why) *why = [NSString stringWithFormat:@"the GPU failed: %@", broken];
    return false;
}

void mac_break(void) { broken = @"a test said so"; }

bool mac_finish(NSString **why) { return mac_until(opened - (pending ? 0 : 1), why); }

// ---- Buffers that go around ----

enum { SPARES = 256 };
static struct { id<MTLBuffer> buffer; uint64_t serial; } spares[SPARES];
static uint64_t spareBytes;

void mac_give(id<MTLBuffer> buffer, uint64_t serial) {
    if (!buffer) return;
    int at = 0;
    for (int i = 0; i < SPARES; i++) {
        if (!spares[i].buffer) { at = i; break; }
        if (spares[i].serial < spares[at].serial) at = i;
    }
    if (spares[at].buffer) spareBytes -= spares[at].buffer.length;
    spares[at].buffer = buffer;
    spares[at].serial = serial;
    spareBytes += buffer.length;
}

void mac_forget(void) {
    for (int i = 0; i < SPARES; i++) spares[i].buffer = nil;
    spareBytes = 0;
}

// A buffer with any words in it. With `idle` the GPU no longer uses it, so that the CPU may
// write into it at once.
id<MTLBuffer> mac_get(uint64_t bytes, bool idle, NSString **why) {
    id<MTLDevice> device = mac_device(why);
    if (!device) return nil;
    uint64_t size = 16384;
    // Sizes in steps of a quarter, so that buffers fit again.
    while (size < bytes) size *= 2;
    if (size > 65536 && size / 2 + size / 8 >= bytes) size = size / 2 + size / 8;
    else if (size > 65536 && size / 2 + size / 4 >= bytes) size = size / 2 + size / 4;
    int best = -1;
    for (int i = 0; i < SPARES; i++) {
        if (!spares[i].buffer || spares[i].buffer.length != size) continue;
        if (idle && !mac_passed(spares[i].serial)) continue;
        if (best < 0 || spares[i].serial < spares[best].serial) best = i;
    }
    if (best >= 0) {
        id<MTLBuffer> found = spares[best].buffer;
        spares[best].buffer = nil;
        spareBytes -= size;
        return found;
    }
    // Do not let the spare ones grow without end.
    if (spareBytes > device.recommendedMaxWorkingSetSize / 8) mac_forget();
    id<MTLBuffer> made = size <= device.maxBufferLength ? [device newBufferWithLength:size options:MTLResourceStorageModeShared] : nil;
    if (!made) {
        mac_forget();
        if (size <= device.maxBufferLength) made = [device newBufferWithLength:size options:MTLResourceStorageModeShared];
    }
    if (!made && why) *why = [NSString stringWithFormat:@"%llu MB do not fit in GPU memory", bytes >> 20];
    return made;
}
