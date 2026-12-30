// Intel's Open Image Denoise, chosen with BLOODSHOT_DENOISE=oidn. After bloodshot
// src/mac/pathtrace_oidn_mac.m (loading and running the library) and the shader in
// src/mac/pathtrace_resolve_mac.m (what a pixel needs before and after it).
//
// The library is not part of Velashot. It is looked for when a film asks for it,
// and nothing here is needed to build or link. The declarations below cover only
// the functions that are called, by the C interface of version 2.
#import "mac.h"
#include <dirent.h>
#include <dispatch/dispatch.h>
#include <dlfcn.h>
#include <limits.h>
#include <math.h>
#include <mach/mach_time.h>
#include <stdlib.h>
#include <string.h>

enum { METAL_DEVICE = 5, FLOAT3 = 3, HALF3 = 259, NO_ERROR = 0, BAD_ARGUMENT = 2 };
enum { FAST = 4, BALANCED = 5, HIGH = 6 };
enum Aux { PREFILTER, CLEAN, NOISY };
enum { COLOR, ALBEDO, NORMAL, PLANES };

typedef void *Device;
typedef void *Buffer;
typedef void *Filter;

static struct {
    bool (*oidnIsMetalDeviceSupported)(void *);
    Device (*oidnNewMetalDevice)(void *const *, int);
    Buffer (*oidnNewSharedBufferFromMetal)(Device, void *);
    int (*oidnGetDeviceInt)(Device, const char *);
    void (*oidnSetFilterInt)(Filter, const char *, int);
    Device (*oidnNewDevice)(int);
    void (*oidnReleaseDevice)(Device);
    void (*oidnCommitDevice)(Device);
    int (*oidnGetDeviceError)(Device, const char **);
    Buffer (*oidnNewBuffer)(Device, size_t);
    void (*oidnReleaseBuffer)(Buffer);
    void (*oidnWriteBuffer)(Buffer, size_t, size_t, const void *);
    void (*oidnReadBuffer)(Buffer, size_t, size_t, void *);
    Filter (*oidnNewFilter)(Device, const char *);
    void (*oidnReleaseFilter)(Filter);
    void (*oidnSetFilterImage)(Filter, const char *, Buffer, int, size_t, size_t, size_t, size_t, size_t);
    void (*oidnSetFilterBool)(Filter, const char *, bool);
    void (*oidnCommitFilter)(Filter);
    void (*oidnExecuteFilter)(Filter);
} api;

static struct {
    void *library;
    Device device;
    int version;
    // For light with guides, light alone, and the guides themselves.
    Filter guided, lone, albedo, normal;
    Buffer planes[PLANES];
    __strong id<MTLBuffer> memory[PLANES];
    bool shared, single;
    size_t bytes;
    // What the filters were set up for. Zero means that they were not.
    uint64_t guidedFor, loneFor;
} oidn;

#define SWITCH @"BLOODSHOT_DENOISE=oidn"

static bool setting_is(const char *name, const char *value) {
    const char *v = getenv(name);
    return v && !strcmp(v, value);
}

static int quality_wanted(void) {
    const char *v = getenv("BLOODSHOT_DENOISE_QUALITY");
    if (v && !strcmp(v, "balanced")) return BALANCED;
    return v && !strcmp(v, "fast") ? FAST : HIGH;
}

// The guides only need smoothing, so they get the next lower quality.
static int below(int quality) { return quality > FAST ? quality - 1 : FAST; }

static const char *quality_name(int q) { return q == FAST ? "fast" : q == BALANCED ? "balanced" : "high"; }

// A path that scatters in a lit volume leaves no guide, so guides seen through
// one are noisy and get a filter of their own first.
static enum Aux guides_wanted(bool noisy) {
    const char *v = getenv("BLOODSHOT_DENOISE_AUX");
    if (!v || !*v || !strcmp(v, "auto")) return noisy ? PREFILTER : CLEAN;
    if (!strcmp(v, "prefilter")) return PREFILTER;
    return strcmp(v, "noisy") ? CLEAN : NOISY;
}

static const char *aux_name(enum Aux a) { return a == CLEAN ? "clean" : a == NOISY ? "noisy" : "prefilter"; }

static bool floats_wanted(void) { return setting_is("BLOODSHOT_DENOISE_F32", "1"); }

static double milliseconds(uint64_t since) {
    static mach_timebase_info_data_t base;
    if (!base.denom) mach_timebase_info(&base);
    return (double)(mach_absolute_time() - since) * base.numer / base.denom / 1e6;
}

// ---- Finding the library ----

// Whether the folder of a loaded library also has its part for Metal.
static bool has_metal(void *library) {
    void *one = dlsym(library, "oidnNewDevice");
    Dl_info info;
    if (!one || !dladdr(one, &info) || !info.dli_fname) return false;
    char folder[PATH_MAX];
    strlcpy(folder, info.dli_fname, sizeof folder);
    char *slash = strrchr(folder, '/');
    if (!slash) return false;
    *slash = 0;
    DIR *d = opendir(folder);
    if (!d) return false;
    bool found = false;
    for (struct dirent *e; !found && (e = readdir(d));)
        found = !strncmp(e->d_name, "libOpenImageDenoise_device_metal", 32) && strstr(e->d_name, ".dylib");
    closedir(d);
    return found;
}

// Upstream's places in upstream's order. It ends with the bare name, for which the
// system would also look into the current folder. The folders of the dynamic
// loader stand here instead, so that a film cannot bring a library along.
static NSArray<NSString *> *places(void) {
    NSMutableArray<NSString *> *all = [NSMutableArray new];
    NSString *name = @"libOpenImageDenoise.dylib";
    const char *home = getenv("HOME");
    if (home && *home) {
        [all addObject:[NSString stringWithFormat:@"%s/.local/opt/oidn/lib/%@", home, name]];
        [all addObject:[NSString stringWithFormat:@"%s/.local/opt/oidn-2.5.1/lib/%@", home, name]];
    }
    [all addObject:[@"/opt/homebrew/opt/open-image-denoise/lib/" stringByAppendingString:name]];
    [all addObject:[@"/Applications/Blender.app/Contents/Resources/lib/" stringByAppendingString:name]];
    const char *more = getenv("DYLD_LIBRARY_PATH");
    for (NSString *folder in [@(more ? more : "") componentsSeparatedByString:@":"])
        if (folder.absolutePath) [all addObject:[folder stringByAppendingPathComponent:name]];
    [all addObject:[@"/usr/local/lib/" stringByAppendingString:name]];
    return all;
}

static void *open_library(NSString **why) {
    const char *chosen = getenv("BLOODSHOT_OIDN_LIB");
    if (chosen && *chosen) {
        void *library = dlopen(chosen, RTLD_NOW | RTLD_LOCAL);
        const char *said = library ? NULL : dlerror();
        if (!library) *why = [NSString stringWithFormat:SWITCH ": cannot load BLOODSHOT_OIDN_LIB='%s': %s", chosen, said ? said : "unknown reason"];
        return library;
    }
    NSString *cpu = nil;
    NSArray<NSString *> *all = places();
    for (NSString *path in all) {
        void *library = dlopen(path.UTF8String, RTLD_NOW | RTLD_LOCAL);
        if (!library) continue;
        if (dlsym(library, "oidnNewMetalDevice") && has_metal(library)) return library;
        if (!cpu) cpu = path;
        dlclose(library);
    }
    if (cpu) *why = [NSString stringWithFormat:SWITCH ": %@ has no part for Metal (libOpenImageDenoise_device_metal). Set BLOODSHOT_OIDN_LIB to a library that has one", cpu];
    else *why = [NSString stringWithFormat:SWITCH " needs Open Image Denoise 2, which is in none of these places:\n  %@\nInstall it or Blender, or set BLOODSHOT_OIDN_LIB to the library file", [all componentsJoinedByString:@"\n  "]];
    return NULL;
}

static bool load_functions(void *library, NSString **why) {
#define FROM(name, must) {(void **)&api.name, #name, must}
    const struct { void **to; const char *name; bool must; } all[] = {
        FROM(oidnIsMetalDeviceSupported, false), FROM(oidnNewMetalDevice, false), FROM(oidnNewSharedBufferFromMetal, false),
        FROM(oidnGetDeviceInt, false), FROM(oidnSetFilterInt, false),
        FROM(oidnNewDevice, true), FROM(oidnReleaseDevice, true), FROM(oidnCommitDevice, true), FROM(oidnGetDeviceError, true),
        FROM(oidnNewBuffer, true), FROM(oidnReleaseBuffer, true), FROM(oidnWriteBuffer, true), FROM(oidnReadBuffer, true),
        FROM(oidnNewFilter, true), FROM(oidnReleaseFilter, true), FROM(oidnSetFilterImage, true), FROM(oidnSetFilterBool, true),
        FROM(oidnCommitFilter, true), FROM(oidnExecuteFilter, true),
    };
#undef FROM
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) {
        *all[i].to = dlsym(library, all[i].name);
        if (*all[i].to || !all[i].must) continue;
        *why = [NSString stringWithFormat:SWITCH ": the library has no function %s", all[i].name];
        return false;
    }
    return true;
}

// ---- Device and filters ----

static bool fine(NSString *what, NSString **why) {
    const char *said = NULL;
    const int code = api.oidnGetDeviceError(oidn.device, &said);
    if (code == NO_ERROR) return true;
    *why = [NSString stringWithFormat:SWITCH ": %@ failed with code %d: %s", what, code, said ? said : "unknown error"];
    return false;
}

// Versions before 2.1 know no quality, and later ones may lack a level.
static bool set_quality(Filter f, int quality, NSString **why) {
    if (!api.oidnSetFilterInt || (oidn.version > 0 && oidn.version < 20100)) return true;
    api.oidnSetFilterInt(f, "quality", quality);
    const char *said = NULL;
    const int code = api.oidnGetDeviceError(oidn.device, &said);
    if (code == NO_ERROR || code == BAD_ARGUMENT) return true;
    *why = [NSString stringWithFormat:SWITCH ": setting the quality failed with code %d: %s", code, said ? said : "unknown error"];
    return false;
}

static bool need_filter(Filter *slot, bool hdr, NSString **why) {
    if (*slot) return true;
    Filter f = api.oidnNewFilter(oidn.device, "RT");
    if (!fine(@"making a filter", why)) return false;
    if (!f) {
        *why = SWITCH ": the library made no filter";
        return false;
    }
    api.oidnSetFilterBool(f, "hdr", hdr);
    if (!fine(@"setting up a filter", why)) {
        api.oidnReleaseFilter(f);
        return false;
    }
    *slot = f;
    return true;
}

static void forget(void) {
    if (oidn.device) api.oidnReleaseDevice(oidn.device);
    if (oidn.library) dlclose(oidn.library);
    oidn.device = NULL;
    oidn.library = NULL;
}

static bool ready(NSString **why) {
    if (oidn.device) return true;
    const uint64_t began = mach_absolute_time();
    id<MTLDevice> metal = mac_device(why);
    if (!metal) {
        *why = [NSString stringWithFormat:SWITCH ": %@", *why];
        return false;
    }
    oidn.library = open_library(why);
    if (!oidn.library) return false;
    if (!load_functions(oidn.library, why)) {
        forget();
        return false;
    }
    if (api.oidnIsMetalDeviceSupported && !api.oidnIsMetalDeviceSupported((__bridge void *)metal)) {
        *why = [NSString stringWithFormat:SWITCH ": the library does not support %@", metal.name];
        forget();
        return false;
    }
    if (api.oidnNewMetalDevice) {
        void *queue = (__bridge void *)mac_queue();
        oidn.device = api.oidnNewMetalDevice(&queue, 1);
    }
    if (!oidn.device) {
        (void)api.oidnGetDeviceError(NULL, NULL);
        oidn.device = api.oidnNewDevice(METAL_DEVICE);
    }
    if (!oidn.device) {
        const char *said = NULL;
        const int code = api.oidnGetDeviceError(NULL, &said);
        *why = [NSString stringWithFormat:SWITCH ": no Metal device, code %d: %s", code, said ? said : "unknown error"];
        forget();
        return false;
    }
    api.oidnCommitDevice(oidn.device);
    if (!fine(@"starting the device", why)) {
        forget();
        return false;
    }
    oidn.version = api.oidnGetDeviceInt ? api.oidnGetDeviceInt(oidn.device, "version") : 0;
    if (getenv("BLOODSHOT_GPU_INFO")) {
        Dl_info info = {0};
        dladdr((void *)api.oidnNewDevice, &info);
        fprintf(stderr, "trace: oidn %d.%d.%d from %s, ready in %.0f ms\n", oidn.version / 10000, oidn.version / 100 % 100, oidn.version % 100,
                info.dli_fname ? info.dli_fname : "an unknown place", milliseconds(began));
    }
    return true;
}

static void drop_planes(void) {
    for (int i = 0; i < PLANES; i++) {
        if (oidn.planes[i]) api.oidnReleaseBuffer(oidn.planes[i]);
        oidn.planes[i] = NULL;
        oidn.memory[i] = nil;
    }
    oidn.bytes = 0;
    oidn.guidedFor = oidn.loneFor = 0;
}

static bool need_planes(size_t bytes, NSString **why) {
    if (oidn.bytes >= bytes) return true;
    drop_planes();
    for (int i = 0; i < PLANES; i++) {
        oidn.memory[i] = [mac_device(why) newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (!oidn.memory[i]) {
            *why = SWITCH ": the picture does not fit in GPU memory";
            drop_planes();
            return false;
        }
    }
    oidn.shared = api.oidnNewSharedBufferFromMetal != NULL;
    for (int i = 0; i < PLANES && oidn.shared; i++) {
        oidn.planes[i] = api.oidnNewSharedBufferFromMetal(oidn.device, (__bridge void *)oidn.memory[i]);
        oidn.shared = oidn.planes[i] != NULL;
    }
    if (api.oidnGetDeviceError(oidn.device, NULL) != NO_ERROR) oidn.shared = false;
    for (int i = 0; i < PLANES && !oidn.shared; i++) {
        if (oidn.planes[i]) api.oidnReleaseBuffer(oidn.planes[i]);
        oidn.planes[i] = api.oidnNewBuffer(oidn.device, bytes);
        if (!fine(@"making room for the picture", why)) {
            drop_planes();
            return false;
        }
    }
    oidn.bytes = bytes;
    return true;
}

static void image(Filter f, const char *name, int plane, size_t w, size_t h) {
    const size_t pixel = oidn.single ? 16 : 8;
    api.oidnSetFilterImage(f, name, oidn.planes[plane], oidn.single ? FLOAT3 : HALF3, w, h, 0, pixel, w * pixel);
}

// A filter that works on one plane in place.
static bool alone(Filter *slot, bool hdr, const char *name, int plane, size_t w, size_t h, int quality, NSString **why) {
    if (!need_filter(slot, hdr, why) || !set_quality(*slot, quality, why)) return false;
    image(*slot, name, plane, w, h);
    image(*slot, "output", plane, w, h);
    api.oidnCommitFilter(*slot);
    return fine([NSString stringWithFormat:@"setting up the filter for %s", name], why);
}

// Setting up a filter takes longer than running it, so it is kept while pictures
// have the same size and settings.
static bool prepare(size_t w, size_t h, bool with, enum Aux aux, int quality, NSString **why) {
    const bool single = floats_wanted();
    if (single != oidn.single) oidn.guidedFor = oidn.loneFor = 0;
    oidn.single = single;
    if (!need_planes(w * h * (single ? 16 : 8), why)) return false;
    const uint64_t key = 1ull << 63 | (uint64_t)w << 32 | (uint64_t)h << 8 | (uint64_t)quality << 4 | aux;
    if (!with) {
        if (oidn.loneFor == key) return true;
        oidn.loneFor = 0;
        if (!alone(&oidn.lone, true, "color", COLOR, w, h, quality, why)) return false;
        oidn.loneFor = key;
        return true;
    }
    if (oidn.guidedFor == key) return true;
    oidn.guidedFor = 0;
    if (!need_filter(&oidn.guided, true, why) || !set_quality(oidn.guided, quality, why)) return false;
    api.oidnSetFilterBool(oidn.guided, "cleanAux", aux != NOISY);
    image(oidn.guided, "color", COLOR, w, h);
    image(oidn.guided, "albedo", ALBEDO, w, h);
    image(oidn.guided, "normal", NORMAL, w, h);
    image(oidn.guided, "output", COLOR, w, h);
    api.oidnCommitFilter(oidn.guided);
    if (!fine(@"setting up the filter", why)) return false;
    if (aux == PREFILTER && (!alone(&oidn.albedo, false, "albedo", ALBEDO, w, h, below(quality), why) ||
                             !alone(&oidn.normal, false, "normal", NORMAL, w, h, below(quality), why))) return false;
    oidn.guidedFor = key;
    return true;
}

static bool run(Filter f, NSString *what, NSString **why) {
    api.oidnExecuteFilter(f);
    return fine(what, why);
}

// ---- Pixels ----

typedef struct { float x, y, z; } Rgb;

// Where the parts of a pixel are in the film. Both lobes with their variances come
// first, as packages/trace has them.
struct Film {
    const uint64_t *words;
    uint64_t across, size, guides, front, left, top, w, h;
    bool mist, bypass, clamp;
};

static float finite_part(uint64_t bits) {
    const float x = mac_float(bits);
    return isfinite(x) ? x : 0.f;
}

static Rgb three(const uint64_t *at) { return (Rgb){finite_part(at[0]), finite_part(at[1]), finite_part(at[2])}; }
static float held(float x, float low, float high) { return fminf(fmaxf(x, low), high); }
static Rgb light_range(Rgb c) {
    const float top = fmaxf(c.x, fmaxf(c.y, c.z));
    const float gain = top > 65000.f ? 65000.f / top : 1.f;
    return (Rgb){held(c.x * gain, 0, 65000), held(c.y * gain, 0, 65000), held(c.z * gain, 0, 65000)};
}
static float luma(Rgb c) { return .2126f * c.x + .7152f * c.y + .0722f * c.z; }

static const uint64_t *pixel_at(const struct Film *f, int64_t x, int64_t y) {
    return f->words + ((f->top + (uint64_t)y) * f->across + f->left + (uint64_t)x) * f->size;
}

static Rgb lit(const uint64_t *p) {
    const Rgb a = three(p), b = three(p + 4);
    return light_range((Rgb){a.x + b.x, a.y + b.y, a.z + b.z});
}

// A lamp or the sky, seen by all samples of a pixel: the roughness of a miss is -1.
static bool lamp(const struct Film *f, const uint64_t *p) {
    const float rough = mac_float(p[f->guides + 3]);
    return isfinite(rough) && rough < -.99f;
}

static void sort(float *v, int n) {
    for (int i = 1; i < n; i++) {
        const float x = v[i];
        int j = i;
        for (; j > 0 && v[j - 1] > x; j--) v[j] = v[j - 1];
        v[j] = x;
    }
}

static float middle(const float *v, int n) { return n & 1 ? v[n / 2] : .5f * (v[n / 2 - 1] + v[n / 2]); }

static bool inside(const struct Film *f, int64_t x, int64_t y) { return x >= 0 && y >= 0 && (uint64_t)x < f->w && (uint64_t)y < f->h; }

// The brightest that a pixel may be among its neighbors. A single bright path stands
// out from all of them. The second brightest neighbor is always allowed, which keeps
// edges and thin bright lines.
static float ceiling(const struct Film *f, int64_t x, int64_t y) {
    float all[8], off[8];
    int n = 0;
    for (int64_t j = y - 1; j <= y + 1; j++)
        for (int64_t i = x - 1; i <= x + 1; i++) {
            if ((i == x && j == y) || !inside(f, i, j)) continue;
            const uint64_t *q = pixel_at(f, i, j);
            if (f->guides && !f->mist && lamp(f, q)) continue;
            all[n++] = luma(lit(q));
        }
    if (n < 3) return INFINITY;
    sort(all, n);
    const float mid = middle(all, n);
    for (int i = 0; i < n; i++) off[i] = fabsf(all[i] - mid);
    sort(off, n);
    const float spread = 1.4826f * middle(off, n);
    return fmaxf(mid + 8.f * fmaxf(spread, .05f + .25f * mid), all[n - 2]);
}

// What the filter sees in place of a lamp: the surfaces around it, so that a bright
// spot neither bleeds nor darkens its border. False next to a pixel that is partly
// something else, and inside of a large lamp.
static bool around(const struct Film *f, int64_t x, int64_t y, Rgb *color, Rgb *albedo, Rgb *normal) {
    float r[8], g[8], b[8];
    Rgb tint = {0}, lean = {0};
    int n = 0;
    for (int64_t j = y - 1; j <= y + 1; j++)
        for (int64_t i = x - 1; i <= x + 1; i++) {
            if ((i == x && j == y) || !inside(f, i, j)) continue;
            const uint64_t *q = pixel_at(f, i, j), *guide = q + f->guides;
            if (lamp(f, q)) continue;
            const float rough = mac_float(guide[3]);
            const Rgb way = {mac_float(guide[4]), mac_float(guide[5]), mac_float(guide[6])};
            const float size = way.x * way.x + way.y * way.y + way.z * way.z;
            if (!isfinite(rough) || rough < 0.f || !isfinite(size) || size < .9f) return false;
            const Rgb c = lit(q), a = three(guide);
            r[n] = c.x, g[n] = c.y, b[n] = c.z;
            tint.x += held(a.x, 0, 1), tint.y += held(a.y, 0, 1), tint.z += held(a.z, 0, 1);
            lean.x += way.x, lean.y += way.y, lean.z += way.z;
            n++;
        }
    if (!n) return false;
    sort(r, n), sort(g, n), sort(b, n);
    *color = (Rgb){middle(r, n), middle(g, n), middle(b, n)};
    *albedo = (Rgb){tint.x / n, tint.y / n, tint.z / n};
    *normal = (Rgb){lean.x / n, lean.y / n, lean.z / n};
    return true;
}

static void store(int plane, uint64_t at, Rgb c) {
    if (oidn.single) {
        float *to = (float *)oidn.memory[plane].contents + at * 4;
        to[0] = c.x, to[1] = c.y, to[2] = c.z, to[3] = 0;
    } else {
        _Float16 *to = (_Float16 *)oidn.memory[plane].contents + at * 4;
        to[0] = (_Float16)c.x, to[1] = (_Float16)c.y, to[2] = (_Float16)c.z, to[3] = 0;
    }
}

static Rgb fetch(uint64_t at) {
    Rgb c;
    if (oidn.single) {
        const float *from = (const float *)oidn.memory[COLOR].contents + at * 4;
        c = (Rgb){from[0], from[1], from[2]};
    } else {
        const _Float16 *from = (const _Float16 *)oidn.memory[COLOR].contents + at * 4;
        c = (Rgb){from[0], from[1], from[2]};
    }
    return light_range((Rgb){isfinite(c.x) ? c.x : 0, isfinite(c.y) ? c.y : 0, isfinite(c.z) ? c.z : 0});
}

// Fill the planes for one pixel. True when its light is a lamp without noise, which
// goes around the filter. `kept` then holds it.
static bool pack(const struct Film *f, int64_t x, int64_t y, Rgb *kept) {
    const uint64_t *p = pixel_at(f, x, y), *guide = p + f->guides;
    const uint64_t at = (uint64_t)y * f->w + (uint64_t)x;
    Rgb c = lit(p), glint = {0};
    const bool shines = f->guides && !f->mist && lamp(f, p);
    const float bright = luma(c);
    if (f->clamp && !shines && bright > .4f && f->w >= 2 && f->h >= 2) {
        const float most = ceiling(f, x, y);
        if (bright > most) c = (Rgb){c.x * most / bright, c.y * most / bright, c.z * most / bright};
    }
    if (f->front) {
        // The mirror image in a split pane is part of the light of the film, but no
        // stray path. It stays out of the limit above.
        glint = light_range(three(p + f->front));
        const Rgb whole = lit(p);
        const Rgb rest = light_range((Rgb){whole.x - glint.x, whole.y - glint.y, whole.z - glint.z});
        const float k = bright > 0.f ? luma(c) / bright : 1.f;
        if (k < 1.f) c = light_range((Rgb){rest.x * k + glint.x, rest.y * k + glint.y, rest.z * k + glint.z});
    }
    if (!f->guides) {
        store(COLOR, at, c);
        return false;
    }
    const float depth = mac_float(guide[7]), noise = mac_float(p[3]) + mac_float(p[7]);
    Rgb albedo = three(guide), normal = {mac_float(guide[4]), mac_float(guide[5]), mac_float(guide[6])};
    albedo = (Rgb){held(albedo.x, 0, 1), held(albedo.y, 0, 1), held(albedo.z, 0, 1)};
    const float size = normal.x * normal.x + normal.y * normal.y + normal.z * normal.z;
    const bool clean = f->bypass && shines && mac_float(guide[3]) < -.999f && isfinite(size) && size < 1e-8f && depth > 0.f && depth < 10000.f &&
                       !(glint.x > 0.f || glint.y > 0.f || glint.z > 0.f) && isfinite(noise) && noise >= 0.f && noise < 64900.f &&
                       noise <= 1e-4f * (c.x * c.x + c.y * c.y + c.z * c.z) / 3.f;
    if (clean) {
        *kept = c;
        Rgb a, b, n;
        if (around(f, x, y, &a, &b, &n)) c = a, albedo = b, normal = n;
    }
    const float longer = sqrtf(normal.x * normal.x + normal.y * normal.y + normal.z * normal.z);
    // A pixel mostly of hairs, which packages/tracepath marks with a normal of -2, has none.
    if (!isfinite(longer) || normal.z < -1.25f) normal = (Rgb){0};
    else if (longer > 1.f) normal = (Rgb){normal.x / longer, normal.y / longer, normal.z / longer};
    store(COLOR, at, c);
    store(ALBEDO, at, albedo);
    store(NORMAL, at, normal);
    return clean;
}

// ---- For packages/oidn ----

vx_result vx_ext_hostDenoiseReady(uint64_t mist) {
    (void)mist;
    @autoreleasepool {
        NSString *why = nil;
        return ready(&why) ? mac_ok() : mac_fail(@"%@", why);
    }
}

// Denoise a film into a canvas. `how` says what the film is: width, height, words of a
// pixel, where its eight guides start (albedo, roughness, normal, depth) and where the
// light of the mirror image is, both 0 for none, then a sum of 1 for a lit volume in
// the scene, 2 when lamps may go around the filter and 4 for the limit on single
// bright pixels, 16 for a finite aperture, and last the part to work on: left, top, width, height.
vx_result vx_ext_hostDenoise(uint64_t *canvas, uint64_t canvasLen, const uint64_t *film, uint64_t filmLen, const uint64_t *how, uint64_t howLen) {
    @autoreleasepool {
        if (howLen < 10) return mac_fail(SWITCH ": the description of the film is cut short");
        mac_wake_mut(canvas, canvasLen);
        mac_wake(film, filmLen);
        const uint64_t across = how[0], down = how[1];
        const struct Film f = {
            .words = film, .across = across, .size = how[2], .guides = how[3], .front = how[4],
            .mist = how[5] & 1, .bypass = how[5] & 2, .clamp = how[5] & 4, .left = how[6], .top = how[7], .w = how[8], .h = how[9],
        };
        if (!across || !down || across > 16384 || down > 16384) return mac_fail(@"the picture must be from 1 to 16384 pixels wide and high");
        if (f.size < 8 || (f.guides && (f.guides < 8 || f.guides + 8 > f.size)) || (f.front && (f.front < 8 || f.front + 3 > f.size)) || filmLen != across * down * f.size)
            return mac_fail(SWITCH ": the film does not match its description");
        if (canvasLen < 8 + across * down * 3 || canvas[0] != across || canvas[1] != down) return mac_fail(SWITCH ": the canvas does not match the film");
        if (!f.w || !f.h || f.left >= across || f.top >= down || f.w > across - f.left || f.h > down - f.top) return mac_fail(SWITCH ": the part is outside of the picture");
        NSString *why = nil;
        const enum Aux aux = guides_wanted(f.mist || (how[5] & 16));
        const int quality = quality_wanted();
        const uint64_t began = mach_absolute_time();
        if (!ready(&why) || !prepare(f.w, f.h, f.guides != 0, aux, quality, &why)) return mac_fail(@"%@", why);
        const double setup = milliseconds(began);
        float *kept = malloc(f.w * f.h * 3 * sizeof *kept);
        if (!kept) return mac_fail(SWITCH ": not enough memory");
        const struct Film *const all = &f;
        dispatch_apply(f.h, DISPATCH_APPLY_AUTO, ^(size_t y) {
            for (uint64_t x = 0; x < all->w; x++) {
                float *to = kept + (y * all->w + x) * 3;
                Rgb c;
                to[0] = -1.f;
                if (pack(all, (int64_t)x, (int64_t)y, &c)) to[0] = c.x, to[1] = c.y, to[2] = c.z;
            }
        });
        const size_t bytes = f.w * f.h * (oidn.single ? 16 : 8);
        const int planes = f.guides ? PLANES : 1;
        const uint64_t started = mach_absolute_time();
        bool ok = true;
        for (int i = 0; i < planes && ok && !oidn.shared; i++) {
            api.oidnWriteBuffer(oidn.planes[i], 0, bytes, oidn.memory[i].contents);
            ok = fine(@"handing over the picture", &why);
        }
        if (ok && f.guides && aux == PREFILTER) ok = run(oidn.albedo, @"filtering the albedo", &why) && run(oidn.normal, @"filtering the normals", &why);
        ok = ok && run(f.guides ? oidn.guided : oidn.lone, @"filtering the picture", &why);
        if (ok && !oidn.shared) {
            api.oidnReadBuffer(oidn.planes[COLOR], 0, bytes, oidn.memory[COLOR].contents);
            ok = fine(@"reading the picture", &why);
        }
        if (!ok) {
            free(kept);
            return mac_fail(@"%@", why);
        }
        if (getenv("BLOODSHOT_GPU_INFO"))
            fprintf(stderr, "trace: oidn %llux%llu oidn_init_ms=%.2f oidn_exec_ms=%.2f shared=%d aux=%s quality=%s f32=%d\n", f.w, f.h, setup, milliseconds(started),
                    oidn.shared, f.guides ? aux_name(aux) : "none", quality_name(quality), oidn.single);
        dispatch_apply(f.h, DISPATCH_APPLY_AUTO, ^(size_t y) {
            for (uint64_t x = 0; x < all->w; x++) {
                const uint64_t at = y * all->w + x;
                const float *from = kept + at * 3;
                const Rgb c = from[0] >= 0.f ? (Rgb){from[0], from[1], from[2]} : fetch(at);
                uint64_t *to = canvas + 8 + ((all->top + y) * all->across + all->left + x) * 3;
                to[0] = mac_bits(c.x), to[1] = mac_bits(c.y), to[2] = mac_bits(c.z);
            }
        });
        free(kept);
        return mac_ok();
    }
}
