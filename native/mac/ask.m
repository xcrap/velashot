// Other programs and standard input. packages/host/host.vel has the calls.
// Results need Vela's own string functions, which a program without results does
// not link, so these live here and not in native/host.c.
@import Foundation;
#include "vela.h"
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

extern char **environ;

// native/host.c: the lines of a command as a list of arguments.
char **host_arguments(const char *command, char **copy);

static vx_result words(NSData *data) {
    NSString *s = [[NSString alloc] initWithData:data encoding:NSUTF8StringEncoding];
    if (!s) return vx_error("expected UTF-8 text");
    return vx_ok(data.length ? data.bytes : "", data.length);
}

// Run a program with one argument per line and give what it prints, or the end
// of what it says about its failure.
vx_result vx_ext_hostAsk(const char *command) {
    @autoreleasepool {
        int ends[2][2];
        if (pipe(ends[0])) return vx_error("no pipe is left");
        if (pipe(ends[1])) { close(ends[0][0]); close(ends[0][1]); return vx_error("no pipe is left"); }
        char *copy, **argv = host_arguments(command, &copy);
        if (!argv) abort();
        posix_spawn_file_actions_t moves;
        posix_spawn_file_actions_init(&moves);
        posix_spawn_file_actions_addopen(&moves, 0, "/dev/null", O_RDONLY, 0);
        for (int k = 0; k < 2; k++) {
            fcntl(ends[k][0], F_SETFD, FD_CLOEXEC);
            fcntl(ends[k][1], F_SETFD, FD_CLOEXEC);
            posix_spawn_file_actions_adddup2(&moves, ends[k][1], k + 1);
        }
        pid_t pid;
        int failed = posix_spawnp(&pid, argv[0], &moves, NULL, argv, environ);
        posix_spawn_file_actions_destroy(&moves);
        close(ends[0][1]);
        close(ends[1][1]);
        NSString *name = @(argv[0]);
        free(argv);
        free(copy);
        NSMutableData *said[2] = {[NSMutableData data], [NSMutableData data]};
        struct pollfd wait[2] = {{ends[0][0], POLLIN, 0}, {ends[1][0], POLLIN, 0}};
        for (int open = failed ? 0 : 2; open;) {
            if (poll(wait, 2, -1) < 0) { if (errno == EINTR) continue; break; }
            for (int k = 0; k < 2; k++) {
                if (wait[k].fd < 0 || !wait[k].revents) continue;
                char part[65536];
                ssize_t got = read(wait[k].fd, part, sizeof part);
                if (got < 0 && errno == EINTR) continue;
                if (got > 0) [said[k] appendBytes:part length:(size_t)got];
                else { wait[k].fd = -1; open--; }
            }
        }
        close(ends[0][0]);
        close(ends[1][0]);
        if (failed == ENOENT) return vx_error([name stringByAppendingString:@" is not installed"].UTF8String);
        if (failed) return vx_error([NSString stringWithFormat:@"cannot start %@: %s", name, strerror(failed)].UTF8String);
        int status = 0;
        while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
        if (WIFEXITED(status) && !WEXITSTATUS(status)) return words(said[0]);
        NSUInteger keep = MIN(said[1].length, 600u);
        NSString *why = [[NSString alloc] initWithData:[said[1] subdataWithRange:NSMakeRange(said[1].length - keep, keep)] encoding:NSISOLatin1StringEncoding];
        why = [why stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceAndNewlineCharacterSet];
        return vx_error((why.length ? why : [name stringByAppendingString:@" failed"]).UTF8String);
    }
}

static bool lineCut;

// The next line of standard input without its line feed. Text after the last
// line feed is a line too. Fails with "end" after the last one. A line over
// `limit` fails once, and the next call goes on after it. The rules are those of
// read_line in src/project/host/project_preview.blood.
vx_result vx_ext_hostLine(uint64_t limit) {
    static NSMutableData *held;
    static NSUInteger from;
    @autoreleasepool {
        if (!held) held = [NSMutableData data];
        lineCut = false;
        // Where the search for the line feed goes on, and whether to skip to it.
        NSUInteger seen = from;
        bool skip = false;
        for (;;) {
            const char *bytes = held.bytes;
            const char *stop = held.length > seen ? memchr(bytes + seen, '\n', held.length - seen) : NULL;
            NSUInteger end = stop ? (NSUInteger)(stop - bytes) : held.length;
            if (end - from > limit) skip = true;
            if (stop) {
                NSData *line = skip ? nil : [NSData dataWithBytes:bytes + from length:end - from];
                from = end + 1;
                return skip ? vx_error("the line is too long") : words(line);
            }
            // Keep the part that has come, or nothing of a line that is too long.
            [held replaceBytesInRange:NSMakeRange(0, skip ? end : from) withBytes:NULL length:0];
            from = 0;
            seen = held.length;
            char part[65536];
            ssize_t got = read(0, part, sizeof part);
            if (got < 0 && errno == EINTR) continue;
            if (got < 0) return vx_error("cannot read standard input");
            if (got == 0) {
                if (skip) return vx_error("the line is too long");
                if (!held.length) return vx_error("end");
                NSData *line = [NSData dataWithData:held];
                held.length = 0;
                lineCut = true;
                return words(line);
            }
            [held appendBytes:part length:(size_t)got];
        }
    }
}

// Whether the input ended in the line that hostLine gave last.
uint64_t vx_ext_hostLineCut(void) { return lineCut; }
