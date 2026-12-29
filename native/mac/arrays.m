// Vela gets arrays from calloc and ends them with free. Keep these functions in
// their own archive member. Even a tiny program calls free, and pulling in the
// GPU would also require Vela's optional Result helpers.
#include "arrays.h"
#include <dlfcn.h>
#include <stdlib.h>

static void *(*canvas_allocate)(size_t, size_t);
static bool (*canvas_release)(void *);

void mac_arrays(void *(*allocate)(size_t, size_t), bool (*release)(void *)) {
    canvas_allocate = allocate;
    canvas_release = release;
}

void *calloc(size_t count, size_t size) {
    static void *(*system_)(size_t, size_t);
    if (canvas_allocate) {
        void *out = canvas_allocate(count, size);
        if (out) return out;
    }
    if (!system_) system_ = (void *(*)(size_t, size_t))dlsym(RTLD_NEXT, "calloc");
    return system_(count, size);
}

void free(void *p) {
    static void (*system_)(void *);
    if (canvas_release && canvas_release(p)) return;
    if (!system_) system_ = (void (*)(void *))dlsym(RTLD_NEXT, "free");
    system_(p);
}
