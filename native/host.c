// File, process and binary I/O for Velashot. See packages/host/host.vel.
#include "vela.h"
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <spawn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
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

void vx_ext_hostExit(uint64_t code) {
    fflush(NULL);
    _exit((int)code);
}

// Start a program with one argument per line and `input` as its standard input,
// or this program's own when that is negative. Zero on failure.
static pid_t start(const char *command, int input) {
    char *copy = strdup(command), *argv[128];
    size_t n = 0;
    if (!copy) return 0;
    for (char *p = copy; p && n < 127;) {
        argv[n++] = p;
        p = strchr(p, '\n');
        if (p) *p++ = 0;
    }
    argv[n] = NULL;
    posix_spawn_file_actions_t moves;
    posix_spawn_file_actions_init(&moves);
    if (input >= 0) posix_spawn_file_actions_adddup2(&moves, input, 0);
    pid_t pid;
    int failed = posix_spawnp(&pid, argv[0], &moves, NULL, argv, environ);
    posix_spawn_file_actions_destroy(&moves);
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

uint64_t vx_ext_hostProcess(void) { return (uint64_t)getpid(); }
