// Core Text for the `font` package, for what its own shaper does not cover:
// scripts that reorder their letters, Apple's morx and kerx tables, cursive
// attachment, private outline formats, color glyphs and the system's choice of a
// font for a missing character. From upstream's src/mac/text_font_cache_mac.m
// (faces), text_metrics_mac.m (lines) and text_anim_mac.m (glyphs and clusters).
//
// Core Text does not survive a fork: a child whose parent used it crashes. Films
// set text before they start their workers, so no film process calls Core Text.
// Each starts a helper instead, which is this same program under the name in
// HELPER, and asks it over a pipe. Answers are kept, and a forked worker inherits
// them. The first half of this file is plain C and runs in the film. The second
// half runs in the helper.
@import CoreText;
@import Foundation;
#include "vela.h"
#include <crt_externs.h>
#include <errno.h>
#include <fcntl.h>
#include <mach-o/dyld.h>
#include <spawn.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define HELPER "--vela-text-helper"
#define MOST_TEXT (1u << 20)
#define MOST_REPLY (1ull << 30)
#define NATIVE (1ull << 63)     // Marks the word that names a font the helper found.
#define PICTURE 8               // Outline flag of a corner of a color glyph.

enum { FONT = 1, SHAPE, OUTLINE, PIXELS };
enum { DONE, REFUSED, NEEDS_FONT };
// A shape request: these words, `axes` pairs of tag and value, then the characters,
// each with bit 32 set where a cluster starts.
enum { Q_FACE, Q_DESIGN, Q_WEIGHT, Q_PT, Q_RTL, Q_AXES, Q_COUNT, Q_HEAD };
// Its answer: these words, 6 for each glyph (font, glyph, x, y, cluster, width) and 2
// for each cluster (left and right edge).
enum { A_GLYPHS, A_WIDTH, A_CLUSTERS, A_MISSING, A_HEAD };

typedef struct { uint64_t kind, length; } Header;

static bool send_all(int to, const void *data, uint64_t len) {
    const uint8_t *p = data;
    while (len) {
        ssize_t n = write(to, p, len);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        p += n;
        len -= (uint64_t)n;
    }
    return true;
}

static bool read_all(int from, void *data, uint64_t len) {
    uint8_t *p = data;
    while (len) {
        ssize_t n = read(from, p, len);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        p += n;
        len -= (uint64_t)n;
    }
    return true;
}

static uint64_t hash(uint64_t h, const void *data, uint64_t len) {
    const uint8_t *p = data;
    for (uint64_t i = 0; i < len; i++) h = (h ^ p[i]) * 0x100000001B3;
    return h;
}

#define SEED 0xCBF29CE484222325

static double real(uint64_t bits) {
    double x;
    memcpy(&x, &bits, sizeof x);
    return x;
}

static uint64_t bits(double x) {
    uint64_t b;
    memcpy(&b, &x, sizeof b);
    return b;
}

// -------------------------------------------------------------------- film side

typedef struct { uint8_t *key, *value; uint64_t hash, key_length, length; } Entry;
typedef struct { Entry *rows; uint64_t room, count, bytes; } Table;

static Table answers, fonts, pictures;
static struct { pid_t owner; int in, out; } line = {.in = -1, .out = -1};
static uint64_t *last, last_count;
static char why[400];

static void *own(uint64_t bytes) {
    void *p = malloc(bytes ? bytes : 1);
    if (!p) abort();
    return p;
}

static Entry *spot(const Table *t, uint64_t h, const void *key, uint64_t n) {
    for (uint64_t i = h & (t->room - 1);; i = (i + 1) & (t->room - 1)) {
        Entry *e = &t->rows[i];
        if (!e->key || (e->hash == h && e->key_length == n && !memcmp(e->key, key, n))) return e;
    }
}

static const Entry *known(const Table *t, const void *key, uint64_t n) {
    if (!t->room) return NULL;
    const Entry *e = spot(t, hash(SEED, key, n), key, n);
    return e->key ? e : NULL;
}

// Takes `value`, copies `key`.
static const Entry *keep(Table *t, const void *key, uint64_t n, uint8_t *value, uint64_t length) {
    if (t->count * 2 >= t->room) {
        Table wide = {calloc(t->room ? t->room * 2 : 256, sizeof(Entry)), t->room ? t->room * 2 : 256, t->count, t->bytes};
        if (!wide.rows) abort();
        for (uint64_t i = 0; i < t->room; i++) {
            Entry *e = &t->rows[i];
            if (e->key) *spot(&wide, e->hash, e->key, e->key_length) = *e;
        }
        free(t->rows);
        *t = wide;
    }
    uint64_t h = hash(SEED, key, n);
    Entry *e = spot(t, h, key, n);
    if (e->key) {
        free(value);
        return e;
    }
    *e = (Entry){memcpy(own(n), key, n), value, h, n, length};
    t->count++;
    t->bytes += n + length;
    return e;
}

static void empty(Table *t) {
    for (uint64_t i = 0; i < t->room; i++) {
        free(t->rows[i].key);
        free(t->rows[i].value);
    }
    free(t->rows);
    *t = (Table){0};
}

static void hang_up(void) {
    if (line.in >= 0) close(line.in);
    if (line.out >= 0) close(line.out);
    line.in = line.out = -1;
    line.owner = 0;
}

// Every process has its own helper. One inherited by a fork belongs to the parent.
static bool connect_helper(void) {
    if (line.owner == getpid()) return true;
    hang_up();
    int ask[2], tell[2];
    if (pipe(ask)) return false;
    if (pipe(tell)) {
        close(ask[0]);
        close(ask[1]);
        return false;
    }
    for (int i = 0; i < 2; i++) {
        fcntl(ask[i], F_SETFD, FD_CLOEXEC);
        fcntl(tell[i], F_SETFD, FD_CLOEXEC);
    }
    fcntl(ask[1], F_SETNOSIGPIPE, 1);
    char path[4096];
    uint32_t size = sizeof path;
    char *argv[] = {path, HELPER, NULL};
    posix_spawn_file_actions_t moves;
    posix_spawnattr_t rules;
    posix_spawn_file_actions_init(&moves);
    posix_spawnattr_init(&rules);
    posix_spawnattr_setflags(&rules, POSIX_SPAWN_CLOEXEC_DEFAULT);
    posix_spawn_file_actions_adddup2(&moves, ask[0], 0);
    posix_spawn_file_actions_adddup2(&moves, tell[1], 1);
    posix_spawn_file_actions_addinherit_np(&moves, 2);
    pid_t pid = -1;
    bool good = !_NSGetExecutablePath(path, &size) && !posix_spawn(&pid, path, &moves, &rules, argv, *_NSGetEnviron());
    posix_spawn_file_actions_destroy(&moves);
    posix_spawnattr_destroy(&rules);
    close(ask[0]);
    close(tell[1]);
    line.out = ask[1];
    line.in = tell[0];
    line.owner = getpid();
    if (!good) hang_up();
    return good;
}

// One question and its answer, which the caller owns. The status, or -1 when the
// helper is gone.
static int ask(uint64_t kind, const void *data, uint64_t n, uint8_t **answer, uint64_t *length) {
    Header h = {kind, n};
    if (!connect_helper() || !send_all(line.out, &h, sizeof h) || !send_all(line.out, data, n) || !read_all(line.in, &h, sizeof h) || h.length > MOST_REPLY) {
        hang_up();
        return -1;
    }
    *answer = own(h.length + 1);
    *length = h.length;
    if (!read_all(line.in, *answer, h.length)) {
        free(*answer);
        hang_up();
        return -1;
    }
    (*answer)[h.length] = 0;
    return (int)h.kind;
}

static uint32_t be32(const uint8_t *p) { return (uint32_t)p[0] << 24 | (uint32_t)p[1] << 16 | (uint32_t)p[2] << 8 | p[3]; }
static uint32_t be16(const uint8_t *p) { return (uint32_t)p[0] << 8 | p[1]; }

// The tables of one font lie inside the buffer.
static bool sound(const uint8_t *d, uint64_t n, uint64_t start) {
    if (start > n || n - start < 12) return false;
    uint64_t count = be16(d + start + 4);
    if (!count || n - start - 12 < count * 16) return false;
    for (uint64_t i = 0; i < count; i++) {
        const uint8_t *t = d + start + 12 + 16 * i;
        if (be32(t + 8) > n || n - be32(t + 8) < be32(t + 12)) return false;
    }
    return true;
}

// What tells one font from another wherever it lies in a buffer: the tags, sums and
// lengths of its tables, and its head table.
static uint64_t face_mark(const uint8_t *d, uint64_t start) {
    uint64_t h = SEED;
    for (uint64_t i = 0; i < be16(d + start + 4); i++) {
        const uint8_t *t = d + start + 12 + 16 * i;
        h = hash(h, t, 8);
        h = hash(h, t + 12, 4);
        if (!memcmp(t, "head", 4)) h = hash(h, d + be32(t + 8), be32(t + 12));
    }
    return h ? h : 1;
}

// Send one font of the buffer as a file of its own, after its mark.
static bool send_face(const uint8_t *d, uint64_t start, uint64_t mark) {
    uint64_t count = be16(d + start + 4), n = 8 + 12 + count * 16;
    for (uint64_t i = 0; i < count; i++) n += (be32(d + start + 12 + 16 * i + 12) + 3ull) & ~3ull;
    uint8_t *file = calloc(1, n);
    if (!file) abort();
    memcpy(file, &mark, 8);
    memcpy(file + 8, d + start, 12 + count * 16);
    uint64_t at = 12 + count * 16;
    for (uint64_t i = 0; i < count; i++) {
        uint8_t *t = file + 8 + 12 + 16 * i;
        uint32_t length = be32(t + 12);
        memcpy(file + 8 + at, d + be32(t + 8), length);
        for (int k = 0; k < 4; k++) t[8 + k] = (uint8_t)(at >> (24 - 8 * k));
        at += (length + 3ull) & ~3ull;
    }
    uint8_t *answer = NULL;
    uint64_t length = 0;
    int status = ask(FONT, file, n, &answer, &length);
    if (status == REFUSED) snprintf(why, sizeof why, "%s", (const char *)answer);
    if (status >= 0) free(answer);
    free(file);
    return status == DONE;
}

static vx_count refuse(void) { return (vx_count){0, vx_error(why).error}; }

static vx_count offer(const Entry *e) {
    last = (uint64_t *)(void *)e->value;
    last_count = e->length / 8;
    return (vx_count){last_count, vx_ok("", 0).error};
}

static void room(void) {
    if (answers.bytes > 128u << 20) empty(&answers);
}

// The words of the last answer that shaping or an outline gave.
void vx_ext_textTake(uint64_t *out, uint64_t n) { memcpy(out, last, (n < last_count ? n : last_count) * 8); }

// Shape one run that reads one way. `q` holds the words of a request up to the axes,
// with the start of the font in `d` for Q_FACE. Gives the length of the answer.
vx_count vx_ext_textShape(const uint8_t *d, uint64_t d_length, const uint64_t *q, uint64_t q_length, const uint64_t *codes, uint64_t n) {
    snprintf(why, sizeof why, "the Core Text helper stopped");
    uint64_t axes = q_length < Q_HEAD ? 0 : q[Q_AXES], bytes = (Q_HEAD + axes * 2 + n) * 8, start = q_length ? q[Q_FACE] : 0;
    if (q_length < Q_HEAD || axes > 64 || q_length != Q_HEAD + axes * 2 || !n || n > MOST_TEXT || (!q[Q_DESIGN] && !sound(d, d_length, start))) {
        snprintf(why, sizeof why, "text for Core Text needs a complete font and at most %u characters", MOST_TEXT);
        return refuse();
    }
    uint64_t *key = own(bytes);
    memcpy(key, q, q_length * 8);
    memcpy(key + q_length, codes, n * 8);
    key[Q_COUNT] = n;
    key[Q_FACE] = q[Q_DESIGN] ? 0 : face_mark(d, start);
    const Entry *e = known(&answers, key, bytes);
    for (int turn = 0; !e && turn < 3; turn++) {
        uint8_t *answer = NULL;
        uint64_t length = 0;
        int status = ask(SHAPE, key, bytes, &answer, &length);
        if (status == DONE) {
            room();
            e = keep(&answers, key, bytes, answer, length);
            // Remember which question found each font, for a helper that has not seen it.
            const uint64_t *a = (const uint64_t *)(const void *)e->value;
            for (uint64_t i = 0; i < a[A_GLYPHS]; i++) {
                uint64_t id = a[A_HEAD + i * 6];
                if (!known(&fonts, &id, 8)) keep(&fonts, &id, 8, memcpy(own(bytes), key, bytes), bytes);
            }
        } else if (status == NEEDS_FONT) {
            free(answer);
            if (!send_face(d, start, key[Q_FACE])) break;
        } else if (status == REFUSED) {
            snprintf(why, sizeof why, "%s", (const char *)answer);
            free(answer);
            break;
        }
    }
    free(key);
    return e ? offer(e) : refuse();
}

// Ask about one glyph of a font that shaping found. `d` and `start` name the font it
// began with, in case a new helper has to find it again.
static const Entry *glyph(uint64_t kind, const uint8_t *d, uint64_t d_length, uint64_t start, uint64_t font, uint64_t id, uint64_t pt) {
    uint64_t key[4] = {kind, font, id, pt};
    snprintf(why, sizeof why, "the Core Text helper stopped");
    const Entry *e = known(&answers, key, sizeof key);
    for (int turn = 0; !e && turn < 4; turn++) {
        uint8_t *answer = NULL;
        uint64_t length = 0;
        int status = ask(kind, key + 1, 24, &answer, &length);
        if (status == DONE) {
            room();
            return keep(&answers, key, sizeof key, answer, length);
        }
        if (status == REFUSED) {
            snprintf(why, sizeof why, "%s", (const char *)answer);
            free(answer);
            return NULL;
        }
        if (status < 0) continue;
        free(answer);
        const Entry *first = known(&fonts, &font, 8);
        if (!first) {
            snprintf(why, sizeof why, "this glyph comes from a font that no text in this process has used");
            return NULL;
        }
        status = ask(SHAPE, first->value, first->length, &answer, &length);
        if (status >= 0) free(answer);
        if (status == NEEDS_FONT) {
            uint64_t mark = ((const uint64_t *)(const void *)first->value)[Q_FACE];
            if (!sound(d, d_length, start) || face_mark(d, start) != mark) {
                // Not the font of the caller, so look through the others.
                bool found = false;
                if (d_length >= 12 && !memcmp(d, "ttcf", 4)) {
                    for (uint64_t i = 0; i < be32(d + 8) && 16 + i * 4 <= d_length && !found; i++) {
                        start = be32(d + 12 + i * 4);
                        found = sound(d, d_length, start) && face_mark(d, start) == mark;
                    }
                }
                if (!found) {
                    snprintf(why, sizeof why, "this glyph belongs to another font than the one given");
                    return NULL;
                }
            }
            if (!send_face(d, start, mark)) return NULL;
        }
    }
    return e;
}

// The outline of a glyph as x, y down and flag, or the four corners of its picture.
// `start` is the first font in `d`.
vx_count vx_ext_textOutline(const uint8_t *d, uint64_t d_length, uint64_t start, uint64_t font, uint64_t id, uint64_t pt) {
    const Entry *e = glyph(OUTLINE, d, d_length, start, font, id, pt);
    if (!e) return refuse();
    const uint64_t *a = (const uint64_t *)(const void *)e->value;
    if (e->length >= 24 && a[2] & PICTURE) {
        uint64_t name = a[2] >> 8, which[2] = {font, id};
        if (!known(&pictures, &name, 8)) keep(&pictures, &name, 8, memcpy(own(16), which, 16), 16);
        // While the font is at hand, so that drawing needs no font.
        if (!glyph(PIXELS, d, d_length, start, font, id, 0)) return refuse();
        // That may have made room by dropping the outline.
        if (!(e = glyph(OUTLINE, d, d_length, start, font, id, pt))) return refuse();
    }
    return offer(e);
}

// The pixels of a color glyph: width and height in 4 bytes each, low byte first, then
// sRGB with premultiplied alpha, 4 bytes a pixel, top row first. Empty when unknown.
vx_buffer vx_ext_textPicture(uint64_t name) {
    const Entry *e = known(&pictures, &name, 8);
    if (e) {
        const uint64_t *which = (const uint64_t *)(const void *)e->value;
        e = glyph(PIXELS, NULL, 0, 0, which[0], which[1], 0);
    }
    if (!e) return (vx_buffer){own(1), 0};
    return (vx_buffer){memcpy(own(e->length), e->value, e->length), e->length};
}

// ------------------------------------------------------------------ helper side

static NSMutableDictionary<NSNumber *, id> *faces;      // descriptor by mark
static NSMutableDictionary<NSNumber *, id> *found;      // font by the word that names it
static NSMutableDictionary<NSNumber *, NSNumber *> *sizes;
static NSMutableDictionary<NSData *, id> *bases;        // font by the head of a request
static int replies = -1;

static void reply(uint64_t status, const void *data, uint64_t n) {
    Header h = {status, n};
    if (!send_all(replies, &h, sizeof h) || !send_all(replies, data, n)) _exit(0);
}

static void refuse_with(const char *message) { reply(REFUSED, message, strlen(message)); }

// The weight trait of a place on the system font's weight axis. Upstream sets the
// traits of its slots, and these are the axis values that Core Text gives for them.
static double trait(double weight) {
    static const double axis[] = {1, 100, 274.315, 400, 510, 590, 700, 860, 1000}, value[] = {-0.8, -0.6, -0.4, 0, 0.23, 0.3, 0.4, 0.56, 0.62};
    if (weight <= axis[0]) return value[0];
    for (int i = 1; i < 9; i++) {
        if (weight <= axis[i]) return value[i - 1] + (value[i] - value[i - 1]) * (weight - axis[i - 1]) / (axis[i] - axis[i - 1]);
    }
    return value[8];
}

// Designs: 1 system, 2 its fixed width face, 3 rounded, 4 serif, plus 8 for italic.
static CTFontRef system_font(uint64_t design, double weight, double pt) {
    CTFontRef plain = CTFontCreateUIFontForLanguage(kCTFontUIFontSystem, pt, NULL);
    if (!plain) return NULL;
    NSArray *names = @[@"NSCTFontUIFontDesignDefault", @"NSCTFontUIFontDesignMonospaced", @"NSCTFontUIFontDesignRounded", @"NSCTFontUIFontDesignSerif"];
    NSMutableDictionary *traits = [@{(id)kCTFontWeightTrait: @(trait(weight)), @"NSCTFontUIFontDesignTrait": names[((design & 7) - 1) & 3]} mutableCopy];
    if (design & 8) traits[(id)kCTFontSymbolicTrait] = @(kCTFontTraitItalic);
    CTFontDescriptorRef from = CTFontCopyFontDescriptor(plain);
    CTFontDescriptorRef to = CTFontDescriptorCreateCopyWithAttributes(from, (__bridge CFDictionaryRef)@{(id)kCTFontTraitsAttribute: traits});
    CTFontRef font = to ? CTFontCreateWithFontDescriptor(to, pt, NULL) : NULL;
    if (to) CFRelease(to);
    CFRelease(from);
    if (!font) return plain;
    CFRelease(plain);
    return font;
}

static id base_font(const uint64_t *q) {
    NSMutableData *key = [NSMutableData dataWithBytes:q length:(Q_PT + 1) * 8];
    [key appendBytes:q + Q_HEAD length:q[Q_AXES] * 16];
    id font = bases[key];
    if (font) return font;
    if (q[Q_DESIGN]) {
        font = CFBridgingRelease(system_font(q[Q_DESIGN], real(q[Q_WEIGHT]), real(q[Q_PT])));
    } else {
        CTFontDescriptorRef face = (__bridge CTFontDescriptorRef)faces[@(q[Q_FACE])];
        NSMutableDictionary *axes = [NSMutableDictionary dictionary];
        for (uint64_t i = 0; i < q[Q_AXES]; i++) axes[@(q[Q_HEAD + i * 2])] = @(real(q[Q_HEAD + i * 2 + 1]));
        if (axes.count) {
            CTFontDescriptorRef set = CTFontDescriptorCreateCopyWithAttributes(face, (__bridge CFDictionaryRef)@{(id)kCTFontVariationAttribute: axes});
            font = CFBridgingRelease(CTFontCreateWithFontDescriptor(set, real(q[Q_PT]), NULL));
            CFRelease(set);
        } else {
            font = CFBridgingRelease(CTFontCreateWithFontDescriptor(face, real(q[Q_PT]), NULL));
        }
    }
    if (font) bases[key] = font;
    return font;
}

static void take_face(NSData *data) {
    if (data.length < 20) return refuse_with("a font for Core Text is too short");
    uint64_t mark;
    memcpy(&mark, data.bytes, 8);
    NSData *file = [data subdataWithRange:NSMakeRange(8, data.length - 8)];
    id face = CFBridgingRelease(CTFontManagerCreateFontDescriptorFromData((__bridge CFDataRef)file));
    if (!face) return refuse_with("Core Text cannot read this font");
    faces[@(mark)] = face;
    reply(DONE, "", 0);
}

static void shape(NSData *data) {
    const uint64_t *q = data.bytes;
    uint64_t words = data.length / 8;
    if (words < Q_HEAD || q[Q_AXES] > 64 || q[Q_COUNT] > MOST_TEXT || words != Q_HEAD + q[Q_AXES] * 2 + q[Q_COUNT]) return refuse_with("a damaged question for Core Text");
    if (!q[Q_DESIGN] && !faces[@(q[Q_FACE])]) return reply(NEEDS_FONT, "", 0);
    id font = base_font(q);
    if (!font) return refuse_with("Core Text cannot open this font");
    const uint64_t *codes = q + Q_HEAD + q[Q_AXES] * 2, n = q[Q_COUNT];
    bool rtl = q[Q_RTL];
    // UTF-16, and the cluster of every unit.
    NSMutableData *units = [NSMutableData dataWithLength:n * 4], *owner = [NSMutableData dataWithLength:(n * 2 + 1) * 8], *begins = [NSMutableData dataWithLength:(n + 1) * 8];
    unichar *u = units.mutableBytes;
    uint64_t *whose = owner.mutableBytes, *begin = begins.mutableBytes, length = 0, clusters = 0;
    for (uint64_t i = 0; i < n; i++) {
        uint32_t c = (uint32_t)codes[i];
        if (codes[i] >> 32 || i == 0) begin[clusters++] = length;
        if (c > 0x10FFFF || (c >= 0xD800 && c < 0xE000)) c = 0xFFFD;
        whose[length] = clusters - 1;
        if (c < 0x10000) {
            u[length++] = (unichar)c;
        } else {
            u[length++] = (unichar)(0xD7C0 + (c >> 10));
            whose[length] = clusters - 1;
            u[length++] = (unichar)(0xDC00 + (c & 0x3FF));
        }
    }
    begin[clusters] = length;
    NSString *s = [NSString stringWithCharacters:u length:length];
    // The caller has settled the order of the runs, so this one is held to its side.
    CTWritingDirection side = rtl ? kCTWritingDirectionRightToLeft : kCTWritingDirectionLeftToRight;
    CTParagraphStyleSetting setting = {kCTParagraphStyleSpecifierBaseWritingDirection, sizeof side, &side};
    id paragraph = CFBridgingRelease(CTParagraphStyleCreate(&setting, 1));
    NSAttributedString *text = [[NSAttributedString alloc] initWithString:s attributes:@{
        (id)kCTFontAttributeName: font,
        (id)kCTParagraphStyleAttributeName: paragraph,
        (id)kCTWritingDirectionAttributeName: @[@((int)side | (int)kCTWritingDirectionOverride)],
    }];
    id held = CFBridgingRelease(CTLineCreateWithAttributedString((__bridge CFAttributedStringRef)text));
    CTLineRef made = (__bridge CTLineRef)held;
    if (!made) return refuse_with("Core Text could not set this text");
    double width = CTLineGetTypographicBounds(made, NULL, NULL, NULL);
    // Spaces at the end of a line that reads from the right hang out on its left. This
    // is only a run, so they come back in.
    double hung = 0;
    if (rtl && CTLineGetTrailingWhitespaceWidth(made) > 0) {
        for (id item in (__bridge NSArray *)CTLineGetGlyphRuns(made)) {
            CTRunRef run = (__bridge CTRunRef)item;
            for (CFIndex i = 0; i < CTRunGetGlyphCount(run); i++) {
                CGPoint place;
                CTRunGetPositions(run, CFRangeMake(i, 1), &place);
                hung = fmax(hung, -place.x);
            }
        }
    }
    NSMutableData *out = [NSMutableData dataWithLength:A_HEAD * 8];
    NSMutableIndexSet *lost = [NSMutableIndexSet indexSet];
    uint64_t glyphs = 0;
    for (id item in (__bridge NSArray *)CTLineGetGlyphRuns(made)) {
        CTRunRef run = (__bridge CTRunRef)item;
        CFIndex count = CTRunGetGlyphCount(run);
        id face = ((__bridge NSDictionary *)CTRunGetAttributes(run))[(id)kCTFontAttributeName] ?: font;
        NSString *name = CFBridgingRelease(CTFontCopyPostScriptName((__bridge CTFontRef)face)) ?: @"";
        bool last_resort = [name isEqualToString:@"LastResort"];
        uint64_t id = hash(hash(SEED, q, (Q_PT + 1) * 8), q + Q_HEAD, q[Q_AXES] * 16);
        id = hash(id, name.UTF8String, strlen(name.UTF8String)) | NATIVE;
        if (!found[@(id)]) {
            found[@(id)] = face;
            sizes[@(id)] = @(real(q[Q_PT]));
        }
        CGGlyph *ids = own((uint64_t)count * sizeof *ids);
        CGPoint *places = own((uint64_t)count * sizeof *places);
        CGSize *steps = own((uint64_t)count * sizeof *steps);
        CFIndex *from = own((uint64_t)count * sizeof *from);
        CTRunGetGlyphs(run, CFRangeMake(0, 0), ids);
        CTRunGetPositions(run, CFRangeMake(0, 0), places);
        CTRunGetAdvances(run, CFRangeMake(0, 0), steps);
        CTRunGetStringIndices(run, CFRangeMake(0, 0), from);
        for (CFIndex i = 0; i < count; i++) {
            uint64_t unit = from[i] < 0 ? 0 : (uint64_t)from[i];
            if (unit >= length) unit = length - 1;
            if (last_resort || !ids[i]) [lost addIndex:whose[unit]];
            if (ids[i] == kCGFontIndexInvalid) continue;
            uint64_t row[6] = {id, ids[i], bits(places[i].x + hung), bits(-places[i].y), whose[unit], bits(steps[i].width)};
            [out appendBytes:row length:sizeof row];
            glyphs++;
        }
        free(ids);
        free(places);
        free(steps);
        free(from);
    }
    // Core Text has no caret inside what it counts as one character. Upstream takes the
    // place before it, and so does this.
    for (uint64_t k = 1; k < clusters; k++) begin[k] = [s rangeOfComposedCharacterSequenceAtIndex:begin[k]].location;
    for (uint64_t k = 0; k < clusters; k++) {
        double a = begin[k] ? hung + CTLineGetOffsetForStringIndex(made, (CFIndex)begin[k], NULL) : rtl ? width : 0;
        double b = k + 1 == clusters ? rtl ? 0 : width : begin[k + 1] ? hung + CTLineGetOffsetForStringIndex(made, (CFIndex)begin[k + 1], NULL) : rtl ? width : 0;
        uint64_t row[2] = {bits(rtl ? b : a), bits(rtl ? a : b)};
        [out appendBytes:row length:sizeof row];
    }
    uint64_t *head = out.mutableBytes;
    head[A_GLYPHS] = glyphs;
    head[A_WIDTH] = bits(width);
    head[A_CLUSTERS] = clusters;
    head[A_MISSING] = lost.count;
    reply(DONE, out.bytes, out.length);
}

typedef struct { __unsafe_unretained NSMutableData *out; CGPoint start; uint64_t first; bool open; } Pen;

static void point(Pen *pen, CGPoint p, uint64_t flag) {
    uint64_t row[3] = {bits(p.x), bits(-p.y), flag};
    [pen->out appendBytes:row length:sizeof row];
}

// End a contour on its last point. One that repeats the first point goes.
static void finish(Pen *pen) {
    if (!pen->open) return;
    pen->open = false;
    uint64_t *all = pen->out.mutableBytes, n = pen->out.length / 24;
    if (n - pen->first > 1 && all[n * 3 - 1] & 1 && all[n * 3 - 3] == all[pen->first * 3] && all[n * 3 - 2] == all[pen->first * 3 + 1]) n--;
    if (n - pen->first < 2) n = pen->first; else all[n * 3 - 1] |= 2;
    pen->out.length = n * 24;
}

static void element(void *info, const CGPathElement *e) {
    Pen *pen = info;
    switch (e->type) {
    case kCGPathElementMoveToPoint:
        finish(pen);
        pen->first = pen->out.length / 24;
        pen->start = e->points[0];
        pen->open = true;
        point(pen, e->points[0], 1);
        return;
    case kCGPathElementCloseSubpath: finish(pen); return;
    default: break;
    }
    if (!pen->open) {
        // A path may go on from where the last contour began.
        pen->first = pen->out.length / 24;
        pen->open = true;
        point(pen, pen->start, 1);
    }
    if (e->type == kCGPathElementAddLineToPoint) {
        point(pen, e->points[0], 1);
    } else if (e->type == kCGPathElementAddQuadCurveToPoint) {
        point(pen, e->points[0], 0);
        point(pen, e->points[1], 1);
    } else {
        point(pen, e->points[0], 4);
        point(pen, e->points[1], 4);
        point(pen, e->points[2], 1);
    }
}

// Pictures come at the largest size Apple's emoji have, others larger.
static CTFontRef strike(CTFontRef font) {
    CFDataRef bitmaps = CTFontCopyTable(font, kCTFontTableSbix, kCTFontTableOptionNoOptions);
    CTFontRef big = CTFontCreateCopyWithAttributes(font, bitmaps ? 160 : 512, NULL, NULL);
    if (bitmaps) CFRelease(bitmaps);
    return big;
}

static CGRect frame(CTFontRef font, CGGlyph g) { return CTFontGetBoundingRectsForGlyphs(font, kCTFontOrientationHorizontal, &g, NULL, 1); }
// The whole pixels that a picture takes from its left and lower edge.
static CGSize sheet(CGRect tight) { return CGSizeMake(ceil(tight.size.width - 0.01), ceil(tight.size.height - 0.01)); }

static void trace_glyph(const uint64_t *q) {
    CTFontRef font = (__bridge CTFontRef)found[@(q[0])];
    if (!font) return reply(NEEDS_FONT, "", 0);
    CGGlyph g = (CGGlyph)q[1];
    double pt = real(q[2]), own_pt = sizes[@(q[0])].doubleValue;
    id copy = pt == own_pt ? nil : CFBridgingRelease(CTFontCreateCopyWithAttributes(font, CTFontGetSize(font) * pt / own_pt, NULL, NULL));
    if (copy) font = (__bridge CTFontRef)copy;
    NSMutableData *out = [NSMutableData data];
    CGPathRef path = CTFontGetSymbolicTraits(font) & kCTFontTraitColorGlyphs ? NULL : CTFontCreatePathForGlyph(font, g, NULL);
    if (path && !CGPathIsEmpty(path)) {
        Pen pen = {.out = out};
        CGPathApply(path, &pen, element);
        finish(&pen);
    } else {
        id big = CFBridgingRelease(strike(font));
        CGRect small = frame(font, g), tight = frame((__bridge CTFontRef)big, g);
        if (small.size.width > 0 && small.size.height > 0 && tight.size.width > 0 && tight.size.height > 0) {
            CGSize all = sheet(tight);
            double x0 = small.origin.x, x1 = x0 + small.size.width * all.width / tight.size.width;
            double y0 = small.origin.y, y1 = y0 + small.size.height * all.height / tight.size.height;
            uint64_t name = hash(SEED, q, 16) >> 8 << 8 | PICTURE | 1;
            Pen pen = {.out = out};
            point(&pen, CGPointMake(x0, y1), name);
            point(&pen, CGPointMake(x1, y1), name);
            point(&pen, CGPointMake(x1, y0), name);
            point(&pen, CGPointMake(x0, y0), name | 2);
        }
    }
    if (path) CFRelease(path);
    reply(DONE, out.bytes, out.length);
}

static void draw_glyph(const uint64_t *q) {
    CTFontRef font = (__bridge CTFontRef)found[@(q[0])];
    if (!font) return reply(NEEDS_FONT, "", 0);
    CGGlyph g = (CGGlyph)q[1];
    id big = CFBridgingRelease(strike(font));
    CGRect tight = frame((__bridge CTFontRef)big, g);
    CGSize all = sheet(tight);
    if (!(all.width >= 1 && all.height >= 1 && all.width <= 4096 && all.height <= 4096)) return refuse_with("a color glyph has no usable size");
    uint32_t size[2] = {(uint32_t)all.width, (uint32_t)all.height};
    NSMutableData *out = [NSMutableData dataWithLength:8 + (uint64_t)size[0] * size[1] * 4];
    memcpy(out.mutableBytes, size, 8);
    CGColorSpaceRef space = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    CGContextRef c = CGBitmapContextCreate((uint8_t *)out.mutableBytes + 8, size[0], size[1], 8, (size_t)size[0] * 4, space, (CGBitmapInfo)kCGImageAlphaPremultipliedLast);
    CGColorSpaceRelease(space);
    if (!c) return refuse_with("no memory for a color glyph");
    CGContextSetTextMatrix(c, CGAffineTransformIdentity);
    CGPoint at = CGPointMake(-tight.origin.x, -tight.origin.y);
    CTFontDrawGlyphs((__bridge CTFontRef)big, &g, &at, 1, c);
    CGContextRelease(c);
    reply(DONE, out.bytes, out.length);
}

// In every process that links this file, before main. Anything but a helper goes on.
__attribute__((constructor)) static void serve(int argc, char **argv) {
    if (argc != 2 || strcmp(argv[1], HELPER)) return;
    int questions = fcntl(0, F_DUPFD_CLOEXEC, 3), quiet = open("/dev/null", O_RDWR | O_CLOEXEC);
    replies = fcntl(1, F_DUPFD_CLOEXEC, 3);
    if (questions < 0 || replies < 0 || quiet < 0) _exit(1);
    // Nothing the frameworks print may end up between two answers.
    dup2(quiet, 0);
    dup2(quiet, 1);
    fcntl(replies, F_SETNOSIGPIPE, 1);
    faces = [NSMutableDictionary dictionary];
    found = [NSMutableDictionary dictionary];
    sizes = [NSMutableDictionary dictionary];
    bases = [NSMutableDictionary dictionary];
    Header h;
    while (read_all(questions, &h, sizeof h)) {
        @autoreleasepool {
            NSMutableData *data = h.length <= MOST_REPLY ? [NSMutableData dataWithLength:h.length] : nil;
            if (!data || !read_all(questions, data.mutableBytes, h.length)) _exit(1);
            if (h.kind == FONT) take_face(data);
            else if (h.kind == SHAPE) shape(data);
            else if (h.kind == OUTLINE && h.length == 24) trace_glyph(data.bytes);
            else if (h.kind == PIXELS && h.length == 24) draw_glyph(data.bytes);
            else refuse_with("an unknown question for Core Text");
        }
    }
    _exit(0);
}
