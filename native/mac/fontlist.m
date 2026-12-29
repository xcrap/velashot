// The fonts installed on this Mac, as Core Text lists them, and the file behind one
// name. packages/projecttextfont has the calls. From upstream's
// src/mac/project_os_mac.m. Nothing here turns a font on or downloads one.
//
// Core Text does not survive a fork (see text.m), and a project looks its fonts up
// before its workers start. So the program only starts itself again under the name in
// HELPER and reads the answer from a pipe: the length, then texts with a zero byte
// behind each.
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
#include <sys/wait.h>
#include <unistd.h>

#define HELPER "--vela-font-list"
#define MOST_REPLY (1ull << 30)

// ------------------------------------------------------------------ program side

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

// The first byte is 1 and the answer follows, or it is 0 when Core Text gave none.
static vx_buffer ask(const char *name) {
    int tell[2];
    uint8_t *answer = NULL;
    uint64_t length = 0;
    if (!pipe(tell)) {
        fcntl(tell[0], F_SETFD, FD_CLOEXEC);
        fcntl(tell[1], F_SETFD, FD_CLOEXEC);
        char path[4096];
        uint32_t size = sizeof path;
        char *argv[] = {path, HELPER, (char *)(uintptr_t)name, NULL};
        posix_spawn_file_actions_t moves;
        posix_spawnattr_t rules;
        posix_spawn_file_actions_init(&moves);
        posix_spawnattr_init(&rules);
        posix_spawnattr_setflags(&rules, POSIX_SPAWN_CLOEXEC_DEFAULT);
        posix_spawn_file_actions_addopen(&moves, 0, "/dev/null", O_RDONLY, 0);
        posix_spawn_file_actions_adddup2(&moves, tell[1], 1);
        // Core Text writes a note there about every hidden name it is asked for.
        posix_spawn_file_actions_addopen(&moves, 2, "/dev/null", O_WRONLY, 0);
        pid_t pid = -1;
        bool good = !_NSGetExecutablePath(path, &size) && !posix_spawn(&pid, path, &moves, &rules, argv, *_NSGetEnviron());
        posix_spawn_file_actions_destroy(&moves);
        posix_spawnattr_destroy(&rules);
        close(tell[1]);
        good = good && read_all(tell[0], &length, sizeof length) && length <= MOST_REPLY && (answer = malloc(length + 1));
        if (good && !read_all(tell[0], answer + 1, length)) good = false;
        close(tell[0]);
        while (pid > 0 && waitpid(pid, NULL, 0) < 0 && errno == EINTR) {}
        if (good) {
            answer[0] = 1;
            return (vx_buffer){answer, length + 1};
        }
        free(answer);
    }
    answer = calloc(1, 1);
    return (vx_buffer){answer, answer ? 1 : 0};
}

// PostScript name, family, style and path of every font, in Core Text's order. The path
// is empty for a font without a file.
vx_buffer vx_ext_fontListAll(void) { return ask(NULL); }

// Fonts that were found, because a project asks for the same ones at every check and a
// helper takes 20 ms. A forked worker inherits them. A font that is not there is looked up
// every time.
static struct { char *name; vx_buffer answer; } found[64];
static size_t finds;

static vx_buffer copy_of(vx_buffer b) {
    uint8_t *data = malloc(b.length);
    if (!data) return (vx_buffer){0};
    memcpy(data, b.data, b.length);
    return (vx_buffer){data, b.length};
}

// The PostScript name and the path of the font that Core Text takes for `name`, which is
// another one when no font has that name. Nothing when it has no file.
vx_buffer vx_ext_fontListFind(const char *name) {
    for (size_t i = 0; i < finds; i++) {
        if (!strcmp(found[i].name, name)) return copy_of(found[i].answer);
    }
    vx_buffer b = ask(name);
    size_t n = strlen(name) + 1;
    if (finds < sizeof found / sizeof *found && b.length > n && !memcmp(b.data + 1, name, n)) {
        char *word = strdup(name);
        vx_buffer kept = word ? copy_of(b) : (vx_buffer){0};
        if (kept.data) {
            found[finds].name = word;
            found[finds++].answer = kept;
        } else {
            free(word);
        }
    }
    return b;
}

// ------------------------------------------------------------------- helper side

static void add(NSMutableData *out, CFStringRef s) {
    const char *text = s ? ((__bridge NSString *)s).UTF8String : "";
    if (!text) _exit(1);
    [out appendBytes:text length:strlen(text) + 1];
}

static CFStringRef path_of(CFURLRef url) { return url ? CFURLCopyFileSystemPath(url, kCFURLPOSIXPathStyle) : NULL; }

static void drop(CFTypeRef thing) {
    if (thing) CFRelease(thing);
}

static void list(NSMutableData *out) {
    NSDictionary *rules = @{(__bridge NSString *)kCTFontCollectionDisallowAutoActivationOption: @YES};
    CTFontCollectionRef all = CTFontCollectionCreateFromAvailableFonts((__bridge CFDictionaryRef)rules);
    if (!all) _exit(1);
    CFArrayRef fonts = CTFontCollectionCreateMatchingFontDescriptors(all);
    CFRelease(all);
    for (CFIndex i = 0; fonts && i < CFArrayGetCount(fonts); i++) {
        CTFontDescriptorRef font = CFArrayGetValueAtIndex(fonts, i);
        CFStringRef parts[] = {
            CTFontDescriptorCopyAttribute(font, kCTFontNameAttribute),
            CTFontDescriptorCopyAttribute(font, kCTFontFamilyNameAttribute),
            CTFontDescriptorCopyAttribute(font, kCTFontStyleNameAttribute),
        };
        CFURLRef url = CTFontDescriptorCopyAttribute(font, kCTFontURLAttribute);
        CFStringRef path = path_of(url);
        for (int k = 0; k < 3; k++) {
            add(out, parts[k]);
            drop(parts[k]);
        }
        add(out, path);
        drop(path);
        drop(url);
    }
    drop(fonts);
}

static void find(NSMutableData *out, const char *words) {
    NSString *name = [NSString stringWithUTF8String:words];
    if (!name) _exit(1);
    CTFontRef font = CTFontCreateWithNameAndOptions((__bridge CFStringRef)name, 0, NULL,
        kCTFontOptionsPreventAutoActivation | kCTFontOptionsPreventAutoDownload);
    if (!font) return;
    CFStringRef own = CTFontCopyPostScriptName(font);
    CFURLRef url = CTFontCopyAttribute(font, kCTFontURLAttribute);
    CFStringRef path = path_of(url);
    CFRelease(font);
    if (own && path) {
        add(out, own);
        add(out, path);
    }
    drop(path);
    drop(url);
    drop(own);
}

// In every process that links this file, before main. Anything but a helper goes on.
__attribute__((constructor)) static void serve(int argc, char **argv) {
    if (argc < 2 || argc > 3 || strcmp(argv[1], HELPER)) return;
    // Nothing the frameworks print may end up in the answer.
    int answer = fcntl(1, F_DUPFD_CLOEXEC, 3), quiet = open("/dev/null", O_RDWR | O_CLOEXEC);
    if (answer < 0 || quiet < 0) _exit(1);
    dup2(quiet, 1);
    fcntl(answer, F_SETNOSIGPIPE, 1);
    @autoreleasepool {
        uint64_t length = 0;
        NSMutableData *out = [NSMutableData dataWithBytes:&length length:sizeof length];
        if (argc == 3) find(out, argv[2]);
        else list(out);
        length = out.length - sizeof length;
        [out replaceBytesInRange:NSMakeRange(0, sizeof length) withBytes:&length];
        const uint8_t *p = out.bytes;
        for (uint64_t left = out.length; left;) {
            ssize_t n = write(answer, p, left);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) _exit(1);
            p += n;
            left -= (uint64_t)n;
        }
    }
    _exit(0);
}
