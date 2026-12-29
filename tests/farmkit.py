"""What tests/farmrun.py, farmssh.py and farmfilm.py share: a film made of a few lines of
Python, a stand-in for ssh that never leaves this Mac, and small readers for their files."""
import json
import os
import struct
import subprocess
import sys
import time
import zlib
from concurrent.futures import ThreadPoolExecutor

SIGNATURE = b'\x89PNG\r\n\x1a\n'

# A film that draws nothing but a square, and writes what it was told into the file. It has
# the flags that the farm uses, and variables that make it slow or make it fail.
FILM = r'''#!%s -IB
import os, struct, sys, time, zlib
SIDE = int(os.environ.get('SIDE', '16'))
def chunk(kind, data):
    return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data))
def png(path, words, tone=0):
    rows = b''.join(b'\0' + bytes([tone & 255, 128, 255 - (tone & 255)]) * SIDE for y in range(SIDE))
    data = b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', SIDE, SIDE, 8, 2, 0, 0, 0))
    data += chunk(b'tEXt', words.encode() + b'\0') + chunk(b'IDAT', zlib.compress(rows)) + chunk(b'IEND', b'')
    with open(path, 'wb') as f: f.write(data)
def exr(path):
    data = struct.pack('<II', 0x01312f76, 2) + b'compression\0compression\0' + struct.pack('<IB', 1, 0)
    data += b'dataWindow\0box2i\0' + struct.pack('<I', 16) + bytes(17)
    data += struct.pack('<QII', len(data) + 8, 0, 8) + bytes(8)
    with open(path, 'wb') as f: f.write(data)
args, given, layers, i = sys.argv[1:], {}, [], 0
while i < len(args):
    if args[i] == '--aov': layers += args[i + 1].split(','); i += 1
    elif args[i] in ('--stills', '--still', '--crop', '--out', '--at', '--set', '--params-json', '--quality'):
        given[args[i]] = args[i + 1]; i += 1
    else: given[args[i]] = True
    i += 1
assert '--no-audio' in given
env = os.environ
if '--lint' in given:
    # The check before the start. BAD is what it finds, and BROKEN why it cannot start.
    assert '--no-pixels' in given and not layers, args
    if env.get('LINTS'):
        with open(env['LINTS'], 'a') as f: f.write(repr({'cwd': os.getcwd(), 'args': args, 'root': env['VELASHOT_ROOT'], 'temp': env['TMPDIR'], 'group': os.getpgid(0)}) + '\n')
    time.sleep(float(env.get('LINT_DELAY', '0')))
    if env.get('BROKEN'): sys.exit(env['BROKEN'])
    print('FAILED (4 frames)\nfirst: ' + env['BAD'] if env.get('BAD') else 'CLEAN (4 frames, 0 findings, 1 ms)')
    sys.exit(1 if env.get('BAD') else 0)
if env.get('LOG'):
    with open(env['LOG'], 'a') as f: f.write(repr({'cwd': os.getcwd(), 'args': args, 'who': env.get('WHO', ''), 'value': env.get('VALUE', ''), 'group': os.getpgid(0), 'settings': {k: v for k, v in env.items() if k.startswith('BLOODSHOT_')}}) + '\n')
if env.get('ASSET') and not os.path.isfile(env['ASSET']):
    sys.exit('missing staged asset: ' + env['ASSET'])
time.sleep(float(env.get('DELAY', '0')))
if env.get('FAILS'):
    # One line of this file is one failure.
    with open(env['FAILS']) as f: lines = f.readlines()
    if lines:
        with open(env['FAILS'], 'w') as f: f.writelines(lines[1:])
        sys.exit('simulated failure')
tag = given.get('--quality', '')
if '--still' in given:
    # A film writes a PNG here whatever the name of the file says.
    png(given['--still'], 'still=' + given['--at'])
elif '--crop' in given: png(given['--out'], 'crop=' + given['--crop'])
else:
    os.makedirs(given['--stills'], exist_ok=True)
    for word in given['--at'].split(','):
        n = int(word[1:]) if word[0] == 'f' else int(float(word[:-1]) * 24)
        if env.get('FAIL_FRAME') == str(n): sys.exit('boom %%d' %% n)
        if env.get('SKIP_FRAME') != str(n): png('%%s/f%%d.png' %% (given['--stills'], n), 'frame=%%d,quality=%%s;' %% (n, tag), n * 9)
        if '--negative' in given: exr('%%s/f%%d.exr' %% (given['--stills'], n))
        for name in layers:
            if env.get('SKIP_LAYER') != name: exr('%%s/f%%d_%%s.exr' %% (given['--stills'], n, name))
        time.sleep(float(env.get('PAUSE', '0')))
''' % os.path.realpath(sys.executable)

# ssh on another Mac: a shell of an account whose home folder and whose /tmp lie in the
# folder of the test. A Mac in the list DEAD does not answer, and STORE_KIB makes the store
# small enough to test its limit.
SSH = r'''#!/bin/sh
set -u
hosts='%s'
all="$*"
stop=
while [ "$#" -gt 0 ]; do
  case "$1" in
    --) shift; break ;;
    -o) case "$2" in BatchMode=*|ConnectTimeout=*|StrictHostKeyChecking=*|ServerAliveInterval=*|ServerAliveCountMax=*|LogLevel=*|Control*=*|UserKnownHostsFile=*|IdentitiesOnly=*) ;; *) echo "stand-in for ssh: option $2" >&2; exit 255 ;; esac; shift 2 ;;
    -p|-i) shift 2 ;;
    -O) stop=yes; shift 2 ;;
    *) echo "stand-in for ssh: argument $1" >&2; exit 255 ;;
  esac
done
name=${1##*@}
printf '%%s\n' "$all" | tr '\n' ' ' >> "$hosts/calls"
echo >> "$hosts/calls"
shift
[ -z "$stop" ] || exit 0
[ "$#" -eq 1 ] || { echo "stand-in for ssh: $# words" >&2; exit 255; }
case " ${DEAD:-} " in *" $name "*) echo "ssh: connect to host $name port 22: No route to host" >&2; exit 255 ;; esac
mkdir -p "$hosts/$name/tmp" "$hosts/$name/home"
cd "$hosts/$name/home" || exit 255
command=$(printf '%%s' "$1" | sed -e "s#/tmp/velashot#$hosts/$name/tmp/velashot#g" -e "s#^max_kib=.*#max_kib=${STORE_KIB:-0}#")
HOME=$hosts/$name/home exec "${LOGIN_SHELL:-/bin/zsh}" -c "$command"
'''


# Intel's denoiser as far as a film asks it for its version.
LIBRARY = '''#include <stddef.h>
static int thing;
void *oidnNewDevice(int kind) { return kind == 5 ? &thing : NULL; }
void *oidnNewMetalDevice(void *const *queues, int count) { return queues && count == 1 ? &thing : NULL; }
int oidnGetDeviceError(void *device, const char **said) { if (said) *said = NULL; return 0; }
int oidnGetDeviceInt(void *device, const char *name) { return VERSION; }
#define EMPTY(name) void *name(void) { return NULL; }
EMPTY(oidnReleaseDevice) EMPTY(oidnCommitDevice) EMPTY(oidnNewBuffer) EMPTY(oidnReleaseBuffer) EMPTY(oidnWriteBuffer)
EMPTY(oidnReadBuffer) EMPTY(oidnNewFilter) EMPTY(oidnReleaseFilter) EMPTY(oidnSetFilterImage) EMPTY(oidnSetFilterBool)
EMPTY(oidnCommitFilter) EMPTY(oidnExecuteFilter)
'''


def library(folder, version, *flags):
    """A stand-in for the library in a folder, such as 20401 for 2.4.1."""
    path = os.path.join(folder, 'libOpenImageDenoise.dylib')
    source = write(os.path.join(folder, 'oidn.c'), LIBRARY)
    subprocess.run(['/usr/bin/clang', '-dynamiclib', '-DVERSION=%d' % version, *flags, source, '-o', path], check=True)
    write(os.path.join(folder, 'libOpenImageDenoise_device_metal.dylib'), 'only its name counts')
    return path


def write(path, words, mode=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'wb' if isinstance(words, bytes) else 'w') as f:
        f.write(words)
    if mode:
        os.chmod(path, mode)
    return path


def read(path):
    with open(path, 'rb') as f:
        return f.read()


def pixels(path):
    """Width, height and rows of a PNG with 8 bits and three colors."""
    data, at, body = read(path), 8, b''
    assert data[:8] == SIGNATURE, path
    while at < len(data):
        size, kind = struct.unpack_from('>I4s', data, at)
        if kind == b'IHDR':
            wide, high = struct.unpack_from('>II', data, at + 8)
        if kind == b'IDAT':
            body += data[at + 8:at + 8 + size]
        at += size + 12
    return wide, high, zlib.decompress(body)


class Farm:
    def __init__(self, stage, name):
        self.stage = os.path.realpath(stage)
        self.run = os.path.join(self.stage, 'run')
        self.box = os.path.join(self.stage, name)
        self.temp = os.path.join(self.stage, 't-' + name.replace(' ', '-'))
        self.hosts = os.path.join(self.box, 'hosts')
        os.makedirs(self.temp, exist_ok=True)
        os.makedirs(self.hosts, exist_ok=True)
        self.film = write(self.path('film'), FILM, 0o755)
        write(self.path('bin/ssh'), SSH % self.hosts, 0o755)
        self.env = {k: v for k, v in os.environ.items() if not k.startswith(('BLOODSHOT_', 'VELASHOT_'))}
        self.env.update(TMPDIR=self.temp, PATH=self.path('bin') + ':' + self.env['PATH'])

    def path(self, *names):
        return os.path.join(self.box, *names)

    def words(self, args):
        return [self.run, 'farm', self.stage, '--min-disk-gib', '0', *map(str, args)]

    def start(self, *args, env=None, **more):
        return subprocess.Popen(self.words(args), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=self.box, env={**self.env, **(env or {})}, **more)

    def finish(self, job, code):
        out, err = job.communicate(timeout=60)
        assert job.returncode == code, (job.args, job.returncode, out[-1500:], err[-1500:])
        self.tidy()
        return (json.loads(out) if out.startswith('{') else out), err

    def go(self, *args, code=0, env=None):
        return self.finish(self.start(*args, env=env), code)

    def refuse(self, message, *args, env=None):
        out, err = self.go(*args, code=2, env=env)
        assert out == '' and err.startswith('farm: error: ') and message in err, (args, err)

    def tidy(self):
        left = os.listdir(self.temp)
        assert left == [], left

    def fleet(self, *workers, name='fleet.json'):
        return write(self.path(name), json.dumps(list(workers)))

    def worker(self, i):
        """The number of the process of worker `i`. Other tests may run a farm now, too."""
        found = until(lambda: processes(self.temp, '/w%d/run' % i))
        return [b for a, b in found if b not in [x for x, y in found]][0]

    def log(self, path):
        if not os.path.exists(path):
            return []
        with open(path) as f:
            return [eval(line) for line in f]


def frame(folder, n, ending='png'):
    return os.path.join(folder, 'frame_%06d.%s' % (n, ending))


def together(*parts):
    """Run the parts of a test at the same time. Each has a Farm of its own. A farm waits for
    shells most of the time, so this costs little and saves much."""
    with ThreadPoolExecutor(6) as pool:
        for job in [pool.submit(part) for part in parts]:
            job.result()


def until(what, limit=20):
    end = time.time() + limit
    while time.time() < end:
        found = what()
        if found:
            return found
        time.sleep(0.02)
    raise AssertionError('it did not happen in %d s' % limit)


def processes(*words):
    """The processes whose arguments have these words, as pairs of number and parent."""
    said = subprocess.run(['/bin/ps', '-axo', 'pid=,ppid=,command='], capture_output=True, text=True).stdout
    return [(int(a), int(b)) for a, b, c in (line.split(None, 2) for line in said.splitlines()) if all(x in c for x in words)]
