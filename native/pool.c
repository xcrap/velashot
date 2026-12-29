// Worker processes that send frames back through pipes. The parent reads ahead
// a little on every pipe, so one slow frame does not stop the other workers and
// a full pipe holds a fast one back.
#include "vela.h"
#include <bsm/audit.h>
#include <bsm/audit_session.h>
#include <crt_externs.h>
#include <errno.h>
#include <fcntl.h>
#include <mach-o/dyld.h>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

enum { LANES = 64, AHEAD = 2, WORKER_FD = 3, ORDER_FD = 4 };

typedef struct {
    int fd, orders, count;
    vx_buffer ready[AHEAD];
    uint8_t head[8];
    uint8_t *body;
    uint64_t want, got;
} Lane;

static Lane lanes[LANES];
static int used, out = -1, orders = -1;

extern vx_buffer vx_ext_hostRead(const char *path);

// The running program's own file, or nothing. The C files that every program
// links return no vx_result: Vela defines vx_ok and vx_error only for programs
// that use results themselves.
vx_buffer vx_ext_hostProgramFile(void) {
    char path[4096];
    uint32_t size = sizeof path;
    if (_NSGetExecutablePath(path, &size)) return (vx_buffer){calloc(1, 1), 0};
    return vx_ext_hostRead(path);
}

// Vela gives "" for an empty argument and for one that is missing.
uint64_t vx_ext_hostArgs(void) { return (uint64_t)*_NSGetArgc(); }

// Two pipes: 0 and 1 carry frames to this process, 2 and 3 carry orders to the
// worker. All four numbers are clear of those that a started worker gets.
static bool pipes(int ends[4]) {
    int low[2];
    for (int k = 0; k < 4; k += 2) {
        if (pipe(low)) return false;
        for (int i = 0; i < 2; i++) {
            ends[k + i] = fcntl(low[i], F_DUPFD_CLOEXEC, 16);
            close(low[i]);
            if (ends[k + i] < 0) return false;
        }
    }
    return true;
}

// Take over a lane, and drop what a worker before it left there.
static void listen_to(uint64_t lane, int from, int to) {
    while ((int)lane >= used) lanes[used++] = (Lane){.fd = -1, .orders = -1};
    for (int i = 0; i < lanes[lane].count; i++) free(lanes[lane].ready[i].data);
    lanes[lane] = (Lane){.fd = from, .orders = to};
}

// Start worker `lane`. With an empty `share` this forks and returns 0 in the
// child. Otherwise the program starts again with "--worker SHARE" added, for
// work that Apple's frameworks do not allow after a fork. -1 on failure.
int64_t vx_ext_hostWorker(uint64_t lane, const char *share) {
    int ends[4];
    if (lane >= LANES || !pipes(ends)) return -1;
    pid_t pid = -1;
    if (!*share) {
        // Or the worker prints what is still in the buffers a second time.
        fflush(NULL);
        pid = fork();
        if (pid == 0) {
            close(ends[0]);
            close(ends[3]);
            for (int i = 0; i < used; i++) {
                if (lanes[i].fd >= 0) close(lanes[i].fd);
                if (lanes[i].orders >= 0) close(lanes[i].orders);
            }
            used = 0;
            out = ends[1];
            orders = ends[2];
            return 0;
        }
    } else {
        char path[4096], **old = *_NSGetArgv();
        uint32_t size = sizeof path;
        int n = *_NSGetArgc();
        char **argv = calloc((size_t)n + 3, sizeof *argv);
        if (!argv) abort();
        memcpy(argv, old, (size_t)n * sizeof *argv);
        argv[n] = "--worker";
        argv[n + 1] = (char *)share;
        posix_spawn_file_actions_t moves;
        posix_spawn_file_actions_init(&moves);
        posix_spawn_file_actions_adddup2(&moves, ends[1], WORKER_FD);
        posix_spawn_file_actions_adddup2(&moves, ends[2], ORDER_FD);
        if (_NSGetExecutablePath(path, &size) || posix_spawn(&pid, path, &moves, NULL, argv, *_NSGetEnviron())) pid = -1;
        posix_spawn_file_actions_destroy(&moves);
        free(argv);
    }
    close(ends[1]);
    close(ends[2]);
    if (pid < 0) {
        close(ends[0]);
        close(ends[3]);
        return -1;
    }
    listen_to(lane, ends[0], ends[3]);
    return pid;
}

// native/host.c: the lines of a command as a list of arguments.
char **host_arguments(const char *command, char **copy);

// Start another program as worker `lane`, with one argument per line, in a
// folder of its own unless that is empty. It leads a process group, so that
// hostWorkerStop also reaches the processes it starts. -1 on failure.
int64_t vx_ext_hostWorkerRun(uint64_t lane, const char *command, const char *folder) {
    int ends[4];
    if (lane >= LANES || !pipes(ends)) return -1;
    char *copy, **argv = host_arguments(command, &copy);
    if (!argv) abort();
    posix_spawn_file_actions_t moves;
    posix_spawn_file_actions_init(&moves);
    posix_spawn_file_actions_addopen(&moves, 0, "/dev/null", O_RDONLY, 0);
    posix_spawn_file_actions_adddup2(&moves, ends[1], WORKER_FD);
    posix_spawn_file_actions_adddup2(&moves, ends[2], ORDER_FD);
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    // The name without _np needs macOS 26.
    if (*folder) posix_spawn_file_actions_addchdir_np(&moves, folder);
#pragma clang diagnostic pop
    posix_spawnattr_t how;
    posix_spawnattr_init(&how);
    posix_spawnattr_setflags(&how, POSIX_SPAWN_SETPGROUP);
    posix_spawnattr_setpgroup(&how, 0);
    pid_t pid;
    if (posix_spawn(&pid, argv[0], &moves, &how, argv, *_NSGetEnviron())) pid = -1;
    posix_spawnattr_destroy(&how);
    posix_spawn_file_actions_destroy(&moves);
    free(argv);
    free(copy);
    close(ends[1]);
    close(ends[2]);
    if (pid < 0) {
        close(ends[0]);
        close(ends[3]);
        return -1;
    }
    listen_to(lane, ends[0], ends[3]);
    return pid;
}

// End a program from hostWorkerRun, with everything it started.
void vx_ext_hostWorkerStop(int64_t pid) {
    if (pid < 2) return;
    kill(-(pid_t)pid, SIGTERM);
    int status;
    while (waitpid((pid_t)pid, &status, 0) < 0 && errno == EINTR) {}
}

// In a started worker: use the pipe that the parent left open.
void vx_ext_hostWorkerJoin(void) {
    out = WORKER_FD;
    orders = ORDER_FD;
    fcntl(out, F_SETFD, FD_CLOEXEC);
    fcntl(orders, F_SETFD, FD_CLOEXEC);
}

static bool all(int to, const uint8_t *data, uint64_t len) {
    while (len) {
        ssize_t n = write(to, data, len);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        data += n;
        len -= (uint64_t)n;
    }
    return true;
}

// Send one message to the parent. A worker whose parent is gone just ends.
void vx_ext_hostWorkerSend(const uint8_t *data, uint64_t len) {
    if (!all(out, (const uint8_t *)&len, 8) || !all(out, data, len)) _exit(1);
}

// The pixels of a canvas can be on the GPU, on pages that are locked here: gpu_canvas.m. They
// come back when the program touches one, but a call of the system only fails. So whoever
// hands words of Vela to the system touches one first.
static void wake(const uint64_t *words, uint64_t n) {
    if (n > 8) (void)*(volatile const uint64_t *)(words + 8);
}

// The same for words, such as a sound track.
void vx_ext_hostWorkerSendWords(const uint64_t *words, uint64_t n) {
    wake(words, n);
    vx_ext_hostWorkerSend((const uint8_t *)words, n * 8);
}

// Give a worker an order of a few words. Zero when it is gone.
uint64_t vx_ext_hostWorkerOrder(uint64_t lane, const uint64_t *words, uint64_t n) {
    if (lane >= (uint64_t)used || lanes[lane].orders < 0) return 0;
    signal(SIGPIPE, SIG_IGN);
    wake(words, n);
    return all(lanes[lane].orders, (const uint8_t *)&n, 8) && all(lanes[lane].orders, (const uint8_t *)words, n * 8);
}

// In a worker: wait for an order. Zero words when the parent has no more.
uint64_t vx_ext_hostWorkerTold(uint64_t *words, uint64_t len) {
    uint64_t n = 0, got = 0;
    uint8_t *to = (uint8_t *)&n;
    for (int part = 0; part < 2; part++) {
        for (uint64_t want = part ? n * 8 : 8; got < want;) {
            ssize_t r = read(orders, to + got, want - got);
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) return 0;
            got += (uint64_t)r;
        }
        if (n > len) return 0;
        // Not only a look, because the system writes there.
        if (!part && n > 8) *(volatile uint64_t *)(words + 8) = 0;
        to = (uint8_t *)words;
        got = 0;
    }
    return n;
}

// Which line can stop a picture that is being drawn: 0 none, 1 standard input, 2 the
// orders of this worker.
static uint64_t caller;

// How much of standard input hostLine has read ahead.
uint64_t host_ahead;

void vx_ext_hostCallOn(uint64_t line) { caller = line; }

// Whether something waits on that line. The end of the line is not a call. A fork has the
// same line, so every process that draws a part of the picture sees the call by itself.
uint64_t vx_ext_hostCalled(void) {
    if (!caller) return 0;
    if (caller == 1 && host_ahead) return 1;
    int fd = caller == 1 ? 0 : orders, n = 0;
    return fd >= 0 && !ioctl(fd, FIONREAD, &n) && n > 0;
}

static void hang_up(Lane *l) {
    close(l->fd);
    if (l->orders >= 0) close(l->orders);
    l->fd = l->orders = -1;
    free(l->body);
    l->body = NULL;
}

// Read what one pipe has.
static void take(Lane *l) {
    bool heading = l->body == NULL;
    uint8_t *to = heading ? l->head : l->body;
    ssize_t n = read(l->fd, to + l->got, (heading ? 8 : l->want) - l->got);
    if (n < 0 && (errno == EINTR || errno == EAGAIN)) return;
    if (n <= 0) {
        hang_up(l);
        return;
    }
    l->got += (uint64_t)n;
    if (heading && l->got == 8) {
        memcpy(&l->want, l->head, 8);
        l->got = 0;
        l->body = l->want && l->want < 1ull << 34 ? malloc(l->want) : NULL;
        if (!l->body) hang_up(l);
    } else if (!heading && l->got == l->want) {
        l->ready[l->count++] = (vx_buffer){l->body, l->want};
        l->body = NULL;
        l->got = 0;
    }
}

// Read ahead on every pipe, waiting up to `wait` milliseconds for the first
// byte, or for ever below zero.
static void read_ahead(int wait) {
    struct pollfd set[LANES];
    int who[LANES], n = 0;
    for (int i = 0; i < used; i++) {
        if (lanes[i].fd < 0 || lanes[i].count == AHEAD) continue;
        who[n] = i;
        set[n++] = (struct pollfd){lanes[i].fd, POLLIN, 0};
    }
    if (poll(set, (nfds_t)n, wait) > 0)
        for (int i = 0; i < n; i++) if (set[i].revents) take(&lanes[who[i]]);
}

// 1 when a message of the worker waits, 2 when it ended and none is left.
uint64_t vx_ext_hostWorkerReady(uint64_t lane) {
    if (lane >= (uint64_t)used) return 2;
    Lane *l = &lanes[lane];
    // One read moves 64 KB, so go on while the pipe refills.
    for (int i = 0; i < 4096 && l->fd >= 0 && !l->count; i++) {
        struct pollfd one = {l->fd, POLLIN, 0};
        if (poll(&one, 1, l->body ? 2 : 0) <= 0) break;
        take(l);
    }
    return l->count ? 1 : l->fd < 0 ? 2 : 0;
}

// The next message of a worker. Empty when it ended without sending one.
vx_buffer vx_ext_hostWorkerNext(uint64_t lane) {
    Lane *mine = lane < (uint64_t)used ? &lanes[lane] : NULL;
    while (mine && !mine->count && mine->fd >= 0) read_ahead(-1);
    if (!mine || !mine->count) return (vx_buffer){calloc(1, 1), 0};
    vx_buffer first = mine->ready[0];
    mine->ready[0] = mine->ready[1];
    mine->count--;
    return first;
}

// Stop listening, which ends every worker that waits for an order or sends.
void vx_ext_hostWorkersEnd(void) {
    for (int i = 0; i < used; i++)
        if (lanes[i].fd >= 0) hang_up(&lanes[i]);
}

// A crew: forks that claim the rows of one picture and leave them in memory that
// all of them share. A lane above carries whole frames through a pipe instead.
typedef struct {
    _Atomic uint64_t next;
    uint64_t rows, block, span;
    uint8_t owner[];
} Board;

typedef struct {
    Board *board;
    uint64_t *results;
    size_t bytes;
    uint64_t first, stop, at, end;
    int own, count;
    pid_t pids[LANES];
} Crew;

// Rows from `first` up to `stop`, of which each process returns `span` words. Zero
// when there is no memory. One process alone needs no copy, so it gets no results.
uint64_t vx_ext_hostCrew(uint64_t jobs, uint64_t first, uint64_t stop, uint64_t span) {
    uint64_t rows = stop > first ? stop - first : 0;
    if (jobs > LANES) jobs = LANES;
    if (jobs > rows) jobs = rows;
    if (jobs < 1) jobs = 1;
    size_t page = (size_t)getpagesize(), top = (sizeof(Board) + rows + page - 1) / page * page;
    uint64_t size = 0;
    if (jobs > 1 && (__builtin_mul_overflow(rows, span, &size) || size > 1ull << 40)) return 0;
    Crew *c = calloc(1, sizeof *c);
    if (!c) return 0;
    *c = (Crew){.first = first, .stop = stop, .count = 1, .bytes = top + size * 8};
    c->board = mmap(NULL, c->bytes, PROT_READ | PROT_WRITE, MAP_ANON | MAP_SHARED, -1, 0);
    if (c->board == MAP_FAILED) {
        free(c);
        return 0;
    }
    // Small blocks share uneven work well. Neighboring rows also share pages.
    uint64_t block = rows / (jobs * 8);
    c->board->rows = rows;
    c->board->block = jobs == 1 ? rows + 1 : block ? block : 1;
    c->board->span = span;
    c->results = (uint64_t *)((uint8_t *)c->board + top);
    if (jobs > 1) fflush(NULL);
    for (int i = 1; i < (int)jobs; i++) {
        pid_t pid = fork();
        if (pid == 0) {
            c->own = i;
            return (uint64_t)(uintptr_t)c;
        }
        // Without another process the others do its rows.
        if (pid > 0) c->pids[c->count++] = pid;
    }
    return (uint64_t)(uintptr_t)c;
}

// The next row for this process, or `stop` when none is left.
uint64_t vx_ext_hostCrewRow(uint64_t id) {
    Crew *c = (Crew *)(uintptr_t)id;
    if (c->at == c->end) {
        Board *b = c->board;
        uint64_t k = atomic_fetch_add(&b->next, b->block);
        if (k >= b->rows) return c->stop;
        uint64_t n = b->rows - k < b->block ? b->rows - k : b->block;
        memset(b->owner + k, c->own, n);
        c->at = c->first + k;
        c->end = c->at + n;
    }
    return c->at++;
}

// Row y stands at base + y * stride of the data. Workers leave their rows and end
// here. The first process gets 1 with all rows in place, 0 when a worker failed and
// 2 when the rows do not fit in the data.
uint64_t vx_ext_hostCrewJoin(uint64_t id, uint64_t *data, uint64_t len, uint64_t base, uint64_t stride) {
    Crew *c = (Crew *)(uintptr_t)id;
    Board *b = c->board;
    uint64_t end = 0, result = 1;
    if (b->rows && (__builtin_mul_overflow(c->stop - 1, stride, &end) || __builtin_add_overflow(end, base, &end) ||
                    __builtin_add_overflow(end, b->span, &end) || end > len)) result = 2;
    if (c->own) {
        for (uint64_t k = 0; k < b->rows && result == 1; k++)
            if (b->owner[k] == c->own) memcpy(c->results + k * b->span, data + base + (c->first + k) * stride, b->span * 8);
        _exit(result == 1 ? 0 : 1);
    }
    bool good = true;
    for (int i = 1; i < c->count; i++) {
        int status = 1;
        while (waitpid(c->pids[i], &status, 0) < 0 && errno == EINTR) {}
        if (status) good = false;
    }
    if (result == 1 && !good) result = 0;
    for (uint64_t k = 0; k < b->rows && result == 1; k++)
        if (b->owner[k]) memcpy(data + base + (c->first + k) * stride, c->results + k * b->span, b->span * 8);
    munmap(b, c->bytes);
    free(c);
    return result;
}

// A few words that one part of this process leaves for another. See gpu.vel.
enum { NOTES = 192 };
static uint64_t notes[NOTES];
void vx_ext_hostNote(uint64_t i, uint64_t value) { if (i < NOTES) notes[i] = value; }
uint64_t vx_ext_hostNoted(uint64_t i) { return i < NOTES ? notes[i] : 0; }

// Whether two buffers hold the same words.
uint64_t vx_ext_hostSame(const uint64_t *a, uint64_t n, const uint64_t *b, uint64_t m) {
    return n == m && !memcmp(a, b, n * 8);
}

// Whether this login session has a screen. VideoToolbox can stall without one.
uint64_t vx_ext_hostHasScreen(void) {
    auditinfo_addr_t info;
    if (getaudit_addr(&info, sizeof info)) return 0;
    return (info.ai_flags & AU_SESSION_FLAG_HAS_GRAPHIC_ACCESS) != 0;
}
