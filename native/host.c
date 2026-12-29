// File, process and binary I/O for Velashot. See packages/host/host.vel.
#include "vela.h"
#include <CommonCrypto/CommonDigest.h>
#include <errno.h>
#include <fcntl.h>
#include <libproc.h>
#include <limits.h>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/event.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

extern char **environ;

uint64_t vx_ext_hostExists(const char *path) {
    struct stat s;
    return stat(path, &s) == 0 && S_ISREG(s.st_mode);
}

vx_buffer vx_ext_hostRead(const char *path) {
    FILE *f = fopen(path, "rb");
    struct stat s;
    if (!f || fstat(fileno(f), &s) || !S_ISREG(s.st_mode)) goto bad;
    size_t n = (size_t)s.st_size;
    uint8_t *data = malloc(n ? n : 1);
    if (!data || fread(data, 1, n, f) != n) goto bad;
    fclose(f);
    return (vx_buffer){data, n};
bad:
    fprintf(stderr, "cannot read %s: %s\n", path, strerror(errno));
    exit(1);
}

uint64_t vx_ext_hostWrite(const char *path, const uint8_t *data, uint64_t len, uint64_t count) {
    if (count > len) return 0;
    FILE *f = fopen(path, "wb");
    if (!f) return 0;
    size_t n = count ? fwrite(data, 1, count, f) : 0;
    return (fclose(f) == 0) & (n == count);
}

// The size of a file in bytes, or ~0 when there is no such file or it is not a plain one.
uint64_t vx_ext_hostFileSize(const char *path) {
    struct stat s;
    return stat(path, &s) || !S_ISREG(s.st_mode) ? ~0ull : (uint64_t)s.st_size;
}

// The pixels of a canvas can be on the GPU, on pages that are locked here: gpu_canvas.m. They
// come back when the program touches one, but a call of the system only fails. So whoever
// hands words of Vela to the system touches one first.
static void wake(const uint64_t *words, uint64_t n) {
    if (n > 8) (void)*(volatile const uint64_t *)(words + 8);
}
static void wake_mut(uint64_t *words, uint64_t n) {
    if (n > 8) *(volatile uint64_t *)(words + 8) = *(volatile uint64_t *)(words + 8);
}

// Read `room` bytes from offset `from` into memory. Gives how many there were, or ~0 for a
// file that cannot be read.
static uint64_t read_part(const char *path, uint64_t from, void *out, uint64_t room) {
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return ~0ull;
    uint64_t n = 0;
    while (n < room && from + n <= INT64_MAX) {
        size_t step = room - n > (1u << 30) ? 1u << 30 : (size_t)(room - n);
        ssize_t got = pread(fd, (char *)out + n, step, (off_t)(from + n));
        if (got < 0 && errno == EINTR) continue;
        if (got < 0) { n = ~0ull; break; }
        if (!got) break;
        n += (uint64_t)got;
    }
    close(fd);
    return n;
}

// Up to `count` bytes from the middle of a file, fewer at its end. Empty when it cannot be
// read, which hostFileSize tells apart.
vx_buffer vx_ext_hostReadPart(const char *path, uint64_t from, uint64_t count) {
    uint64_t size = vx_ext_hostFileSize(path);
    if (size == ~0ull || from >= size) count = 0;
    else if (count > size - from) count = size - from;
    uint8_t *data = malloc(count ? count : 1);
    if (!data) return (vx_buffer){0};
    uint64_t n = count ? read_part(path, from, data, count) : 0;
    return (vx_buffer){data, n == ~0ull ? 0 : n};
}

// The words of hostAppend back into a buffer, from word `from` on. Gives how many.
uint64_t vx_ext_hostReadWords(const char *path, uint64_t from, uint64_t *out, uint64_t room) {
    if (from > INT64_MAX / 8) return 0;
    wake_mut(out, room);
    uint64_t n = read_part(path, from * 8, out, room * 8);
    return n == ~0ull ? 0 : n / 8;
}

// The same at the end of a file, for words as they lie in memory.
uint64_t vx_ext_hostAppend(const char *path, const uint64_t *words, uint64_t count) {
    wake(words, count);
    FILE *f = fopen(path, "ab");
    if (!f) return 0;
    size_t n = count ? fwrite(words, sizeof *words, count, f) : 0;
    return (fclose(f) == 0) & (n == count);
}

uint64_t vx_ext_hostMakeDir(const char *path) {
    char part[4096];
    size_t n = strlen(path);
    if (!n || n >= sizeof part) return 0;
    memcpy(part, path, n + 1);
    for (size_t i = 1; i <= n; i++) {
        if (part[i] != '/' && part[i]) continue;
        char held = part[i];
        part[i] = 0;
        if (mkdir(part, 0755) && errno != EEXIST) return 0;
        part[i] = held;
    }
    struct stat s;
    return stat(path, &s) == 0 && S_ISDIR(s.st_mode);
}

uint64_t vx_ext_hostRemove(const char *path) {
    return remove(path) == 0 || errno == ENOENT;
}

int64_t vx_ext_hostFork(void) {
    fflush(NULL);
    return fork();
}

uint64_t vx_ext_hostWait(int64_t pid) {
    int status;
    while (waitpid((pid_t)pid, &status, 0) < 0)
        if (errno != EINTR) return 1;
    return WIFEXITED(status) ? (uint64_t)WEXITSTATUS(status) : 1;
}

// Nanoseconds that this Mac was awake, for limits.
uint64_t host_now(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }

// The same with a limit in milliseconds. Gives the exit status, 1 for a process that a
// signal ended, or 256 while it still runs, which may be asked again.
uint64_t vx_ext_hostWaitWithin(int64_t pid, uint64_t limit) {
    uint64_t end = host_now(), span = limit > INT64_MAX / 1000000 ? INT64_MAX : limit * 1000000;
    end = end > UINT64_MAX - span ? UINT64_MAX : end + span;
    int status, events = kqueue();
    struct kevent e;
    EV_SET(&e, pid, EVFILT_PROC, EV_ADD | EV_ONESHOT, NOTE_EXIT, 0, NULL);
    // A process that has ended already cannot be watched any more.
    bool ended = events < 0 || kevent(events, &e, 1, NULL, 0, NULL);
    while (!ended) {
        uint64_t now = host_now(), left = now < end ? end - now : 0;
        struct timespec time = {(time_t)(left / 1000000000), (long)(left % 1000000000)};
        int n = kevent(events, NULL, 0, &e, 1, &time);
        if (n > 0 || (n < 0 && errno != EINTR)) ended = true;
        else if (!left) break;
    }
    if (events >= 0) close(events);
    pid_t got;
    // The mark comes a moment before there is a status to collect.
    while ((got = waitpid((pid_t)pid, &status, ended ? 0 : WNOHANG)) < 0)
        if (errno != EINTR) return 1;
    if (!got) return 256;
    return WIFEXITED(status) ? (uint64_t)WEXITSTATUS(status) : 1;
}

// End a process and all that it started. The children first, so that none of them loses
// its parent before it is found.
void host_end(int64_t pid) {
    pid_t below[256];
    kill((pid_t)pid, SIGSTOP);
    int n = proc_listchildpids((pid_t)pid, below, sizeof below);
    for (int i = 0; i < n && i < 256; i++) host_end(below[i]);
    kill((pid_t)pid, SIGKILL);
}

void vx_ext_hostExit(uint64_t code) {
    fflush(NULL);
    _exit((int)code);
}

// The arguments of a command with one on every line. The caller frees the list and
// then `*copy`, which holds the words. NULL without memory.
char **host_arguments(const char *command, char **copy) {
    size_t lines = 1, n = 0;
    for (const char *p = command; (p = strchr(p, '\n')); p++) lines++;
    char **argv = calloc(lines + 1, sizeof *argv);
    *copy = strdup(command);
    if (!argv || !*copy) {
        free(argv);
        free(*copy);
        return NULL;
    }
    for (char *p = *copy; p;) {
        argv[n++] = p;
        p = strchr(p, '\n');
        if (p) *p++ = 0;
    }
    return argv;
}

// Start a program with one argument per line and `input` as its standard input,
// or this program's own when that is negative. Zero on failure.
static pid_t start(const char *command, int input) {
    char *copy, **argv = host_arguments(command, &copy);
    if (!argv) return 0;
    posix_spawn_file_actions_t moves;
    posix_spawn_file_actions_init(&moves);
    if (input >= 0) posix_spawn_file_actions_adddup2(&moves, input, 0);
    pid_t pid;
    int failed = posix_spawnp(&pid, argv[0], &moves, NULL, argv, environ);
    posix_spawn_file_actions_destroy(&moves);
    if (failed && failed != ENOENT) fprintf(stderr, "cannot start %s: %s\n", argv[0], strerror(failed));
    free(argv);
    free(copy);
    return failed ? 0 : pid;
}

uint64_t vx_ext_hostRun(const char *command) {
    pid_t pid = start(command, -1);
    return pid ? vx_ext_hostWait(pid) : 127;
}

// One program at a time can read what hostFeed writes.
static pid_t fed;
static int feed = -1;

uint64_t vx_ext_hostFeedOpen(const char *command) {
    int ends[2];
    if (fed || pipe(ends)) return 0;
    fcntl(ends[0], F_SETFD, FD_CLOEXEC);
    fcntl(ends[1], F_SETFD, FD_CLOEXEC);
    // A program that dies early must give a short write, not end this one.
    signal(SIGPIPE, SIG_IGN);
    setenv("SVT_LOG", "1", 1);  // AV1 reports errors only
    fed = start(command, ends[0]);
    close(ends[0]);
    if (!fed) close(ends[1]);
    else feed = ends[1];
    return fed != 0;
}

uint64_t vx_ext_hostFeed(const uint8_t *data, uint64_t len) {
    while (len) {
        ssize_t n = write(feed, data, len);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return 0;
        data += n;
        len -= (uint64_t)n;
    }
    return 1;
}

uint64_t vx_ext_hostFeedClose(void) {
    if (!fed) return 127;
    close(feed);
    pid_t pid = fed;
    fed = 0;
    feed = -1;
    return vx_ext_hostWait(pid);
}

uint64_t vx_ext_hostRename(const char *from, const char *to) { return rename(from, to) == 0; }

// A variable of the environment, empty when it is not set.
vx_buffer vx_ext_hostEnv(const char *name) {
    const char *value = getenv(name);
    size_t n = value ? strlen(value) : 0;
    uint8_t *data = malloc(n ? n : 1);
    if (!data) return (vx_buffer){0};
    if (n) memcpy(data, value, n);
    return (vx_buffer){data, n};
}

uint64_t vx_ext_hostPutEnv(const char *name, const char *value) { return setenv(name, value, 1) == 0; }

// 0 for nothing, 1 for a folder and 2 for anything else.
uint64_t vx_ext_hostKind(const char *path) {
    struct stat s;
    if (stat(path, &s)) return 0;
    return S_ISDIR(s.st_mode) ? 1 : 2;
}

uint64_t vx_ext_hostProcess(void) { return (uint64_t)getpid(); }

uint64_t vx_ext_hostNow(void) { return host_now(); }

// One line on standard error, where progress does not mix with results.
void vx_ext_hostSay(const char *line) { fprintf(stderr, "%s\n", line); }

// Lines that one part of this process leaves for another, the oldest first.
static struct Jot { struct Jot *next; size_t len; char text[]; } *oldest, **newest = &oldest;

void vx_ext_hostJot(const char *line) {
    size_t n = strlen(line);
    struct Jot *j = malloc(sizeof *j + n);
    if (!j) { fprintf(stderr, "out of memory\n"); exit(1); }
    j->next = NULL;
    j->len = n;
    memcpy(j->text, line, n);
    *newest = j;
    newest = &j->next;
}

vx_buffer vx_ext_hostJotted(void) {
    struct Jot *j = oldest;
    vx_buffer b = {calloc(1, j ? j->len + 1 : 1), 0};
    if (!j || !b.data) return b;
    memcpy(b.data, j->text, j->len);
    b.length = j->len;
    oldest = j->next;
    if (!oldest) newest = &oldest;
    free(j);
    return b;
}

// One line on standard output at once, for a program that waits for it.
uint64_t vx_ext_hostReply(const char *line) {
    fflush(stdout);
    size_t left = strlen(line);
    char *whole = malloc(left + 1), *at = whole;
    if (!whole) return 0;
    memcpy(whole, line, left);
    whole[left++] = '\n';
    while (left) {
        ssize_t n = write(1, at, left);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        at += n;
        left -= (size_t)n;
    }
    free(whole);
    return !left;
}

// What tells one state of a file from another: device, inode, size and the times
// of the last change. Zero for anything but a regular file.
uint64_t vx_ext_hostIdentity(const char *path, uint64_t *words, uint64_t n) {
    struct stat s;
    if (n < 7 || lstat(path, &s) || !S_ISREG(s.st_mode)) return 0;
    uint64_t now[7] = {(uint64_t)s.st_dev, s.st_ino, (uint64_t)s.st_size,
        (uint64_t)s.st_mtimespec.tv_sec, (uint64_t)s.st_mtimespec.tv_nsec,
        (uint64_t)s.st_ctimespec.tv_sec, (uint64_t)s.st_ctimespec.tv_nsec};
    memcpy(words, now, sizeof now);
    return 1;
}

// Decoded pictures that this process keeps, so that the taps of one frame do not
// decode a file again. At most SHELF of them and SHELF_WORDS in all, but always
// the last one.
enum { SHELF = 4, SHELF_WORDS = 1 << 25, KEY = 8 };
static struct { uint64_t key[KEY], *data, n, used; } shelf[SHELF];
static uint64_t shelfClock;

static int shelfFind(const uint64_t *key, uint64_t n) {
    for (int i = 0; n == KEY && i < SHELF; i++)
        if (shelf[i].data && !memcmp(shelf[i].key, key, sizeof shelf[i].key)) return i;
    return -1;
}

uint64_t vx_ext_hostShelfSize(const uint64_t *key, uint64_t n) {
    int i = shelfFind(key, n);
    return i < 0 ? 0 : shelf[i].n;
}

uint64_t vx_ext_hostShelfTake(const uint64_t *key, uint64_t n, uint64_t *data, uint64_t len) {
    int i = shelfFind(key, n);
    if (i < 0 || shelf[i].n != len) return 0;
    memcpy(data, shelf[i].data, len * 8);
    shelf[i].used = ++shelfClock;
    return 1;
}

void vx_ext_hostShelfKeep(const uint64_t *key, uint64_t n, const uint64_t *data, uint64_t len) {
    if (n != KEY || !len || shelfFind(key, n) >= 0) return;
    uint64_t *copy = malloc(len * 8);
    if (!copy) return;
    memcpy(copy, data, len * 8);
    for (;;) {
        int old = -1, empty = -1;
        uint64_t held = 0;
        for (int i = 0; i < SHELF; i++) {
            if (!shelf[i].data) { empty = i; continue; }
            held += shelf[i].n;
            if (old < 0 || shelf[i].used < shelf[old].used) old = i;
        }
        if (empty >= 0 && (old < 0 || held + len <= SHELF_WORDS)) {
            memcpy(shelf[empty].key, key, sizeof shelf[empty].key);
            shelf[empty].data = copy;
            shelf[empty].n = len;
            shelf[empty].used = ++shelfClock;
            return;
        }
        free(shelf[old].data);
        shelf[old].data = NULL;
    }
}

// The raw light of neighboring frames, which packages/tracewindow keeps from one call of
// the painter to the next. Nothing leaves on its own, because a window needs all of them.
enum { RAWS = 128 };
static struct { uint64_t key[KEY], *data, n; } raws[RAWS];

static int rawFind(const uint64_t *key, uint64_t n) {
    for (int i = 0; n == KEY && i < RAWS; i++)
        if (raws[i].data && !memcmp(raws[i].key, key, sizeof raws[i].key)) return i;
    return -1;
}

static void rawFree(int i) {
    free(raws[i].data);
    raws[i].data = NULL;
}

// Replaces what has the same key. Keeps nothing when the memory or the table is full.
void vx_ext_hostRawKeep(const uint64_t *key, uint64_t n, const uint64_t *data, uint64_t len) {
    if (n != KEY) return;
    int at = rawFind(key, n);
    if (at >= 0 && raws[at].n != len) rawFree(at);
    if (!len) return;
    for (int i = 0; at < 0 && i < RAWS; i++) if (!raws[i].data) at = i;
    if (at < 0) return;
    if (!raws[at].data && !(raws[at].data = len > SIZE_MAX / 8 ? NULL : malloc(len * 8))) return;
    memcpy(raws[at].key, key, sizeof raws[at].key);
    memcpy(raws[at].data, data, len * 8);
    raws[at].n = len;
}

uint64_t vx_ext_hostRawSize(const uint64_t *key, uint64_t n) {
    const int i = rawFind(key, n);
    return i < 0 ? 0 : raws[i].n;
}

uint64_t vx_ext_hostRawTake(const uint64_t *key, uint64_t n, uint64_t *data, uint64_t len) {
    const int i = rawFind(key, n);
    if (i < 0 || raws[i].n != len) return 0;
    memcpy(data, raws[i].data, len * 8);
    return 1;
}

// Free all whose first word of the key is not in `times`.
void vx_ext_hostRawDrop(const uint64_t *times, uint64_t n) {
    for (int i = 0; i < RAWS; i++) {
        if (!raws[i].data) continue;
        bool wanted = false;
        for (uint64_t k = 0; k < n && !wanted; k++) wanted = times[k] == raws[i].key[0];
        if (!wanted) rawFree(i);
    }
}

// One list of words that packages/film keeps for this process: the window of
// --temporal-merge.
static uint64_t *listed, listedCount;

void vx_ext_hostListKeep(const uint64_t *words, uint64_t n) {
    free(listed);
    listed = n ? malloc(n * 8) : NULL;
    listedCount = listed ? n : 0;
    if (listed) memcpy(listed, words, n * 8);
}

uint64_t vx_ext_hostListSize(void) { return listedCount; }

void vx_ext_hostListTake(uint64_t *words, uint64_t n) {
    if (n == listedCount && n) memcpy(words, listed, n * 8);
}

// The path without links, "." and "..", empty when something on the way is missing.
vx_buffer vx_ext_hostRealPath(const char *path) {
    char *real = realpath(path, NULL);
    return (vx_buffer){(uint8_t *)(real ? real : calloc(1, 1)), real ? strlen(real) : 0};
}

// Where a link leads, as it is written in the link. Empty for anything else.
vx_buffer vx_ext_hostReadLink(const char *path) {
    char *aim = malloc(PATH_MAX);
    ssize_t n = aim ? readlink(path, aim, PATH_MAX) : 0;
    return (vx_buffer){(uint8_t *)aim, n > 0 ? (uint64_t)n : 0};
}

// Four big-endian words from the end of a hash.
static void digested(CC_SHA256_CTX *state, uint64_t *words, uint64_t n) {
    uint8_t digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(digest, state);
    for (uint64_t i = 0; i < 4 && i < n; i++) {
        words[i] = 0;
        for (int k = 0; k < 8; k++) words[i] = words[i] << 8 | digest[i * 8 + (uint64_t)k];
    }
}

// SHA-256 of a regular file, read a megabyte at a time. Zero on failure.
uint64_t vx_ext_hostHashFile(const char *path, uint64_t *words, uint64_t n) {
    enum { PART = 1 << 20 };
    struct stat s;
    CC_SHA256_CTX state;
    int file = open(path, O_RDONLY | O_NONBLOCK | O_CLOEXEC), e = 0;
    if (file < 0) return 0;
    uint8_t *part = malloc(PART);
    if (!part) e = ENOMEM;
    else if (fstat(file, &s)) e = errno;
    else if (!S_ISREG(s.st_mode)) e = EISDIR;
    CC_SHA256_Init(&state);
    for (ssize_t got = 1; !e && got;) {
        got = read(file, part, PART);
        if (got > 0) CC_SHA256_Update(&state, part, (CC_LONG)got);
        else if (got < 0 && errno != EINTR) e = errno;
    }
    free(part);
    close(file);
    if (!e) digested(&state, words, n);
    return !e;
}

// SHA-256 as four big-endian words.
void vx_ext_hostSha256(const uint8_t *data, uint64_t len, uint64_t *words, uint64_t n) {
    CC_SHA256_CTX state;
    CC_SHA256_Init(&state);
    // The length of one update has 32 bits.
    for (uint64_t at = 0, part; at < len; at += part) {
        part = len - at < 1u << 30 ? len - at : 1u << 30;
        CC_SHA256_Update(&state, data + at, (CC_LONG)part);
    }
    digested(&state, words, n);
}

// ---- A socket in the file system: src/project_posix.h ----
// Only as a client of a program on this Mac that listens already. Every call takes the
// most milliseconds it may last. It gives -1 when they are over, and -1000 less the
// error number for anything else.

static uint64_t milliseconds(void) { return clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) / 1000000; }

static int64_t lost(int why) { return -1000 - (int64_t)why; }

static int64_t awaited(int line, short what, uint64_t end) {
    for (;;) {
        uint64_t now = milliseconds();
        struct pollfd p = {.fd = line, .events = what};
        int n = poll(&p, 1, now >= end ? 0 : end - now > INT_MAX ? INT_MAX : (int)(end - now));
        if (n > 0) return 0;
        if (n < 0 && errno != EINTR) return lost(errno);
        if (!n && milliseconds() >= end) return -1;
    }
}

int64_t vx_ext_hostLocalOpen(const char *path, uint64_t limit) {
    struct sockaddr_un to = {.sun_family = AF_UNIX};
    size_t n = strlen(path);
    if (!n || n >= sizeof to.sun_path) return lost(ENAMETOOLONG);
    memcpy(to.sun_path, path, n);
    int line = socket(AF_UNIX, SOCK_STREAM, 0), on = 1, why = 0;
    if (line < 0) return lost(errno);
    fcntl(line, F_SETFD, FD_CLOEXEC);
    fcntl(line, F_SETFL, O_NONBLOCK);
    setsockopt(line, SOL_SOCKET, SO_NOSIGPIPE, &on, sizeof on);
    if (!connect(line, (struct sockaddr *)&to, (socklen_t)(offsetof(struct sockaddr_un, sun_path) + n + 1))) return line;
    int64_t done = errno == EINPROGRESS || errno == EINTR ? awaited(line, POLLOUT, milliseconds() + limit) : lost(errno);
    socklen_t size = sizeof why;
    if (!done && getsockopt(line, SOL_SOCKET, SO_ERROR, &why, &size)) why = errno;
    if (!done && !why) return line;
    close(line);
    return done ? done : lost(why);
}

// All of `data`, or an error.
int64_t vx_ext_hostLocalSend(int64_t line, uint64_t limit, const uint8_t *data, uint64_t len) {
    uint64_t end = milliseconds() + limit;
    for (uint64_t at = 0; at < len;) {
        int64_t ready = awaited((int)line, POLLOUT, end);
        if (ready) return ready;
        ssize_t n = write((int)line, data + at, len - at);
        if (n > 0) at += (uint64_t)n;
        else if (!n || (errno != EINTR && errno != EAGAIN)) return lost(n ? errno : EIO);
    }
    return (int64_t)len;
}

// Whatever has come, into `out` from `at` on. Zero is the end.
int64_t vx_ext_hostLocalTake(int64_t line, uint64_t limit, uint8_t *out, uint64_t len, uint64_t at) {
    if (at >= len) return lost(EINVAL);
    uint64_t end = milliseconds() + limit;
    for (;;) {
        int64_t ready = awaited((int)line, POLLIN, end);
        if (ready) return ready;
        ssize_t n = read((int)line, out + at, len - at);
        if (n >= 0) return n;
        if (errno != EINTR && errno != EAGAIN) return lost(errno);
    }
}

void vx_ext_hostLocalClose(int64_t line) {
    if (line >= 0) close((int)line);
}

// The words of the system for an error number.
vx_buffer vx_ext_hostErrorText(uint64_t why) {
    char *words = strdup(strerror((int)why));
    return (vx_buffer){(uint8_t *)words, words ? strlen(words) : 0};
}

// ---- Stopping ----

// The first signal that asked this program to stop, or 0.
static volatile sig_atomic_t stopped;

static void stop(int signal) {
    if (!stopped) stopped = signal;
}

// From now on SIGINT, SIGTERM and SIGHUP leave only a note, each of them once. A second
// one of the same kind ends the program at once. Waiting calls go on after the signal.
void vx_ext_hostStopWatch(void) {
    struct sigaction a = {.sa_handler = stop, .sa_flags = SA_RESETHAND};
    sigemptyset(&a.sa_mask);
    sigaction(SIGINT, &a, NULL);
    sigaction(SIGTERM, &a, NULL);
    sigaction(SIGHUP, &a, NULL);
}

uint64_t vx_ext_hostStopped(void) { return (uint64_t)stopped; }
