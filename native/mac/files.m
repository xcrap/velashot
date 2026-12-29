// Folders that stay the same folder while other programs work beside us, the
// disk, and Unicode's own places to break a line. From bloodshot
// src/project_posix.h and src/mac/project_os_mac.m. packages/mediafolder has the
// calls. A name is looked up inside an open folder and never through a link, so
// nobody can swap a folder between a check and the use of it.
@import Foundation;
#include "vela.h"
#include <dirent.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdio.h>
#include <sys/file.h>
#include <sys/mount.h>
#include <sys/stat.h>
#include <unistd.h>

// Negative numbers are reasons, in the order of mediafolder.Trouble.
static int64_t trouble(int e) {
    switch (e) {
        case ENOENT: return -2;
        case EEXIST: return -3;
        case ELOOP: return -4;
        case ENOTDIR: return -5;
        case EISDIR: return -6;
        case EACCES: case EPERM: return -7;
        case ENOTEMPTY: return -8;
        case EINVAL: return -9;
        case ENOSPC: case EDQUOT: return -10;
        case EROFS: return -11;
        case EFBIG: return -12;
        default: return -1;
    }
}

static int64_t outcome(int64_t rc) { return rc < 0 ? trouble(errno) : rc; }
static int folder(int64_t dir) { return dir < 0 ? AT_FDCWD : (int)dir; }

int64_t vx_ext_hostFolderOpen(int64_t dir, const char *path) {
    return outcome(openat(folder(dir), path, O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW_ANY));
}

int64_t vx_ext_hostFolderClose(int64_t dir) { return dir < 3 ? 0 : outcome(close((int)dir)); }

// Kind (1 file, 2 folder, 3 link, 0 other), device, file number, size, the times
// of the last change to the content and to the entry, links and mode. An empty
// name asks about the folder itself.
int64_t vx_ext_hostFolderInfo(int64_t dir, const char *name, uint64_t *out, uint64_t count) {
    struct stat s;
    if (count < 8 || (!*name && dir < 0)) return -9;
    if (*name ? fstatat(folder(dir), name, &s, AT_SYMLINK_NOFOLLOW) : fstat((int)dir, &s)) return trouble(errno);
    out[0] = S_ISREG(s.st_mode) ? 1 : S_ISDIR(s.st_mode) ? 2 : S_ISLNK(s.st_mode) ? 3 : 0;
    out[1] = (uint64_t)s.st_dev;
    out[2] = s.st_ino;
    out[3] = (uint64_t)s.st_size;
    out[4] = (uint64_t)(s.st_mtimespec.tv_sec * 1000000000ll + s.st_mtimespec.tv_nsec);
    out[5] = (uint64_t)(s.st_ctimespec.tv_sec * 1000000000ll + s.st_ctimespec.tv_nsec);
    out[6] = s.st_nlink;
    out[7] = s.st_mode;
    return 0;
}

int64_t vx_ext_hostFolderMake(int64_t dir, const char *name) { return outcome(mkdirat(folder(dir), name, 0755)); }

int64_t vx_ext_hostFolderDrop(int64_t dir, const char *name, uint64_t whole) {
    return outcome(unlinkat(folder(dir), name, whole ? AT_REMOVEDIR : 0));
}

// The permission bits of a file or folder that is no link. An empty name means the
// folder itself. Without a folder only the last part of the path must not be a link.
int64_t vx_ext_hostFolderMode(int64_t dir, const char *name, uint64_t bits) {
    int link = dir < 0 ? O_NOFOLLOW : O_NOFOLLOW_ANY;
    int file = *name ? openat(folder(dir), name, O_RDONLY | O_NONBLOCK | O_CLOEXEC | link) : (int)dir;
    if (file < 0) return *name ? trouble(errno) : -9;
    int64_t done = outcome(fchmod(file, (mode_t)(bits & 07777)));
    if (*name) close(file);
    return done;
}

// Hold an open folder with others (1) or alone (2) until it is closed, or let go of it
// (0). With `now` this gives 0 instead of waiting for somebody else, and 1 otherwise.
int64_t vx_ext_hostFolderLock(int64_t dir, uint64_t hold, uint64_t now) {
    if (dir < 0 || hold > 2) return -9;
    int how = hold == 2 ? LOCK_EX : hold == 1 ? LOCK_SH : LOCK_UN;
    while (flock((int)dir, now ? how | LOCK_NB : how)) {
        if (errno == EWOULDBLOCK) return 0;
        if (errno != EINTR) return trouble(errno);
    }
    return 1;
}

// Never over something that is there.
int64_t vx_ext_hostFolderMove(int64_t from, const char *name, int64_t to, const char *other) {
    return outcome(renameatx_np(folder(from), name, folder(to), other, RENAME_EXCL));
}

// The names in a folder, each with a zero byte behind it. The first byte is 1,
// or 0 when the folder could not be read.
vx_buffer vx_ext_hostFolderNames(int64_t dir) {
    NSMutableData *all = [NSMutableData dataWithBytes:"\1" length:1];
    int copy = dir < 0 ? -1 : openat((int)dir, ".", O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    DIR *d = copy < 0 ? NULL : fdopendir(copy);
    if (copy >= 0 && !d) close(copy);
    errno = d ? 0 : EBADF;
    for (struct dirent *e; d && (e = readdir(d));) {
        if (strcmp(e->d_name, ".") && strcmp(e->d_name, "..")) [all appendBytes:e->d_name length:strlen(e->d_name) + 1];
    }
    if (errno) [all replaceBytesInRange:NSMakeRange(0, 1) withBytes:"\0"];
    if (d) closedir(d);
    uint8_t *data = malloc(all.length);
    if (!data) return (vx_buffer){0};
    memcpy(data, all.bytes, all.length);
    return (vx_buffer){data, all.length};
}

// A whole file that is no link, of at most `limit` bytes. The first byte is 1,
// or 0 with the reason in the second.
vx_buffer vx_ext_hostFolderRead(int64_t dir, const char *name, uint64_t limit) {
    struct stat s;
    int file = openat(folder(dir), name, O_RDONLY | O_NONBLOCK | O_CLOEXEC | O_NOFOLLOW_ANY);
    int e = file < 0 ? errno : fstat(file, &s) ? errno : !S_ISREG(s.st_mode) ? EISDIR : (uint64_t)s.st_size > limit ? EFBIG : 0;
    size_t size = e ? 0 : (size_t)s.st_size, at = 0;
    uint8_t *data = malloc(size + 2);
    while (data && !e && at < size) {
        ssize_t n = read(file, data + 1 + at, size - at);
        if (n > 0) at += (size_t)n;
        else if (n == 0) size = at;
        else if (errno != EINTR) e = errno;
    }
    if (file >= 0) close(file);
    if (!data) return (vx_buffer){0};
    data[0] = !e;
    if (e) data[1] = (uint8_t)-trouble(e);
    return (vx_buffer){data, e ? 2 : size + 1};
}

// A new file with this content. Nothing stays behind when it fails.
int64_t vx_ext_hostFolderWrite(int64_t dir, const char *name, const uint8_t *data, uint64_t size) {
    int file = openat(folder(dir), name, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW_ANY, 0644), e = 0;
    if (file < 0) return trouble(errno);
    for (uint64_t at = 0; at < size && !e;) {
        ssize_t n = write(file, data + at, size - at);
        if (n > 0) at += (uint64_t)n;
        else if (n == 0 || errno != EINTR) e = n ? errno : EIO;
    }
    if (close(file) && !e) e = errno;
    if (!e) return 0;
    unlinkat(folder(dir), name, 0);
    return trouble(e);
}

// Bytes that a program without special rights can still write there.
int64_t vx_ext_hostDiskFree(const char *path) {
    struct statfs s;
    return statfs(path, &s) ? trouble(errno) : (int64_t)(s.f_bavail * (uint64_t)s.f_bsize);
}

// ---- Unicode, from the copy of ICU inside macOS ----

static struct {
    void *(*open)(int32_t, const char *, const uint16_t *, int32_t, int32_t *);
    int32_t (*next)(void *);
    void (*close)(void *);
    int32_t (*direction)(int32_t);
    int8_t (*type)(int32_t), (*alnum)(int32_t), (*space)(int32_t);
} icu;

static void find_icu(void) {
    void *h = dlopen("/usr/lib/libicucore.A.dylib", RTLD_LAZY);
    if (!h) return;
    icu.open = dlsym(h, "ubrk_open");
    icu.next = dlsym(h, "ubrk_next");
    icu.close = dlsym(h, "ubrk_close");
    icu.direction = dlsym(h, "u_charDirection");
    icu.type = dlsym(h, "u_charType");
    icu.alnum = dlsym(h, "u_isalnum");
    icu.space = dlsym(h, "u_isUWhiteSpace");
}
static pthread_once_t once = PTHREAD_ONCE_INIT;

// Byte offsets after which a line may end (`kind` 2) or a character does (0), by
// Unicode's rules without a language. Gives how many there are.
int64_t vx_ext_hostTextBreaks(uint64_t kind, const char *text, uint64_t *out, uint64_t room) {
    pthread_once(&once, find_icu);
    size_t bytes = strlen(text), n = 0;
    if (!icu.open || !icu.next || !icu.close || bytes > 16u << 20 || (kind != 0 && kind != 2)) return -1;
    if (!bytes) return 0;
    uint16_t *wide = malloc((bytes + 1) * sizeof *wide);
    uint32_t *map = malloc((bytes + 2) * sizeof *map);
    int64_t found = wide && map ? 0 : -1;
    // Vela's strings are always whole UTF-8.
    for (size_t i = 0; found == 0 && i < bytes;) {
        uint8_t b = (uint8_t)text[i];
        size_t step = b < 0x80 ? 1 : b < 0xE0 ? 2 : b < 0xF0 ? 3 : 4;
        uint32_t c = step == 1 ? b : b & (0xFFu >> (step + 1));
        if (i + step > bytes) { found = -1; break; }
        for (size_t k = 1; k < step; k++) c = c << 6 | ((uint8_t)text[i + k] & 63);
        map[n] = (uint32_t)i;
        if (c > 0xFFFF) {
            wide[n++] = (uint16_t)(0xD800 | (c - 0x10000) >> 10);
            map[n] = (uint32_t)i;
            c = 0xDC00 | ((c - 0x10000) & 0x3FF);
        }
        wide[n++] = (uint16_t)c;
        i += step;
    }
    if (found == 0) {
        map[n] = (uint32_t)bytes;
        int32_t status = 0;
        void *it = icu.open((int32_t)kind, "root", wide, (int32_t)n, &status);
        if (!it || status > 0) found = -1;
        for (int32_t end; found >= 0 && (end = icu.next(it)) >= 0;) {
            if ((uint64_t)found < room) out[found] = map[end];
            found++;
        }
        if (it) icu.close(it);
    }
    free(wide);
    free(map);
    return found;
}

// Bits of a character: 1 written from the right, 2 a format sign, 4 a letter or
// digit, 8 a space. Negative without ICU.
int64_t vx_ext_hostTextTraits(uint64_t c) {
    pthread_once(&once, find_icu);
    if (!icu.direction || !icu.type || !icu.alnum || !icu.space || c > 0x10FFFF) return -1;
    int32_t code = (int32_t)c, side = icu.direction(code);
    // U_RIGHT_TO_LEFT, U_ARABIC_NUMBER, U_RIGHT_TO_LEFT_ARABIC; U_FORMAT_CHAR.
    return (side == 1 || side == 5 || side == 13) | (icu.type(code) == 16) << 1 | !!icu.alnum(code) << 2 | !!icu.space(code) << 3;
}
