"""The render farm with other Macs, played by a stand-in for ssh in the folder of the test:
the store of files, its limits, the fetching of frames, cleaning up, and names that would
like to reach a shell."""
import json
import os
import shutil
import signal
import sys
import tempfile
import time

from farmkit import Farm, frame, library, processes, read, together, until, write

# A name of an asset that a shell would like.
ODD = "assets/tex/-it's; $(touch pwned) \"a\".bin"


class Macs(Farm):
    """A farm with a film, a folder of assets and Macs of its own."""

    def __init__(self, name):
        super().__init__(sys.argv[1], name)
        self.said = self.path('log')
        self.root = self.path('repo')
        self.calls = os.path.join(self.hosts, 'calls')
        self.films = ['--binary', self.film, '--root', self.root]
        write(os.path.join(self.root, ODD), 'odd')

    def mac(self, name, **env):
        return {'host': name, 'env': {'WHO': name, 'LOG': self.said, **env}}

    def called(self):
        """What the farm asked of ssh since the last time."""
        if not os.path.exists(self.calls):
            return []
        with open(self.calls) as g:
            lines = g.read().splitlines()
        os.remove(self.calls)
        return lines

    def at(self, name, *more):
        return os.path.join(self.hosts, name, *more)

    def left(self, name):
        """What still lies in /tmp of a Mac."""
        return os.listdir(self.at(name, 'tmp')) if os.path.exists(self.at(name, 'tmp')) else []

    def store(self, name):
        return sorted(os.listdir(self.at(name, 'home/.cache/velashot/cas')))


def storing():
    f = Macs('store')
    # ---- one Mac, without the store ----
    write(os.path.join(f.root, 'assets/tex/albedo.bin'), 'texdata')
    fleet = f.fleet({'host': 'render@mac-01.example', 'env': {'LOG': f.said}})
    plain = [*f.films, '--fleet', fleet, '--asset', 'assets/tex', '--env', 'ASSET=' + ODD, '--no-cas']
    # The name of a socket has at most 103 letters, so the shared connection needs a short
    # folder. The one of the test is as long as that of the checkout.
    short = tempfile.mkdtemp(prefix='vf-', dir='/tmp')
    try:
        done, err = f.go(*plain, '--frames', '0,3,5', '--out', f.path('plain'), env={'TMPDIR': short})
        assert os.listdir(short) == []
    finally:
        shutil.rmtree(short)
    assert done['ok'] and done['rendered_frames'] == 3 and done['failed_frames'] == 0
    for n in (0, 3, 5):
        assert b'frame=%d,' % n in read(frame(f.path('plain'), n))
    said = f.called()
    assert all(' -- render@mac-01.example ' in x for x in said), said
    words = '\n'.join(said)
    for part in ('uname -s', 'tar -xzf -', 'tar --no-xattrs -cf - f0.png f3.png f5.png', 'rm -rf --', 'ControlMaster=auto', 'ControlPersist=60s', 'ControlPath=%s/vs-' % short, '-O stop'):
        assert part in words, (part, words)
    assert f.left('mac-01.example') == [] and not os.path.exists(f.at('mac-01.example', 'home/.cache'))
    assert f.log(f.said)[0]['cwd'].startswith(f.at('mac-01.example', 'tmp/velashot-farm-'))
    os.remove(f.said)

    # ---- a temporary folder with a long name: each command has a connection of its own ----
    long = f.path('long', 'x' * 103)
    os.makedirs(long)
    done, err = f.go(*plain, '--frames', '1,2', '--out', f.path('long out'), env={'TMPDIR': long})
    said = f.called()
    assert done['ok'] and all(b'frame=%d,' % n in read(frame(f.path('long out'), n)) for n in (1, 2)), done
    assert len(said) > 3 and not [x for x in said if 'Control' in x or ' -O stop' in x], said
    assert os.listdir(long) == [] and f.left('mac-01.example') == []
    os.remove(f.said)

    # ---- the store: only what changed travels, and --exec-prefix wraps only the film ----
    write(os.path.join(f.root, 'assets/pics/a.png'), read(frame(f.path('plain'), 0)))
    write(os.path.join(f.root, 'assets/pics/b.png'), 'png-blob-v1')
    write(f.path('lease'), '#!/bin/sh\necho "$*" | tr "\\n" " " >> "$LEASE"\necho >> "$LEASE"\n[ "$1" = --gpu ] && [ "$2" = -- ] || exit 9\nshift 2\nexec "$@"\n', 0o755)
    lease = {'LEASE': f.path('lease.log')}
    base = [*f.films, '--fleet', f.fleet(f.mac('mac-01.example')), '--asset', 'assets/pics', '--env', 'ASSET=assets/pics/a.png', '--exec-prefix', "'%s' --gpu --" % f.path('lease')]
    done, _ = f.go(*base, '--frames', '0,1', '--negative', '--out', f.path('cas1'), env=lease)
    w = done['workers'][0]
    assert (w['cas_uploaded_blobs'], w['cas_reused_blobs']) == (3, 0) and w['os'] == 'Darwin' and w['staged'] and w['stage_s'] > 0
    assert read(frame(f.path('cas1'), 1, 'exr'))[:4] == b'\x76\x2f\x31\x01' and os.path.isfile(frame(f.path('cas1'), 0))
    held = read(f.path('lease.log')).decode().splitlines()
    assert len(held) == 1 and '--stills' in held[0] and ' ssh ' in held[0] and 'tar ' not in held[0] and 'rm -rf' not in held[0], held
    assert f.left('mac-01.example') == [] and len(f.store('mac-01.example')) == 3
    write(os.path.join(f.root, 'assets/pics/b.png'), 'png-blob-v2-changed')
    done, _ = f.go(*base, '--frames', '2', '--out', f.path('cas2'), env=lease)
    w = done['workers'][0]
    assert (w['cas_uploaded_blobs'], w['cas_reused_blobs']) == (1, 2) and w['cas_uploaded_bytes'] == 2048
    f.called()
    done, _ = f.go(*base, '--frames', '3', '--out', f.path('cas3'), env=lease)
    w = done['workers'][0]
    assert (w['cas_uploaded_blobs'], w['cas_reused_blobs'], w['cas_uploaded_bytes']) == (0, 3, 0)
    assert 'tar_flag' not in '\n'.join(f.called())

    # A file in the store that somebody damaged, with the same size, is found and sent again.
    folder = f.at('mac-01.example', 'home/.cache/velashot/cas')
    film = os.path.join(folder, done['binary_sha256'])
    os.chmod(film, 0o644)
    write(film, b'#' * os.path.getsize(film))
    done, err = f.go(*base, '--frames', '3', '--out', f.path('cas4'), env=lease)
    assert done['ok'] and done['workers'][0]['cas_uploaded_blobs'] == 1 and b'frame=3,' in read(frame(f.path('cas4'), 3)), done

    # The oldest files go when the store is larger than its limit, and no other file.
    for i in range(3):
        write(os.path.join(folder, ('%d' % i) * 64), os.urandom(1 << 19))
        os.utime(os.path.join(folder, ('%d' % i) * 64), (1, 1 + i))
    write(os.path.join(folder, 'notes.txt'), 'mine')
    os.utime(os.path.join(folder, 'notes.txt'), (1, 0))
    before = f.store('mac-01.example')
    f.go(*base, '--frames', '4', '--out', f.path('cas5'), env={**lease, 'STORE_KIB': '1100'})
    assert f.store('mac-01.example') == [x for x in before if x != '0' * 64], (before, f.store('mac-01.example'))
    f.go(*base, '--frames', '4', '--cas-max-gb', '0', '--out', f.path('cas5'), env=lease)
    assert '1' * 64 in f.store('mac-01.example')


def others():
    f = Macs('others')
    # ---- a run that was killed yesterday, and folders that are not the farm's ----
    tmp = f.at('mac-02.example', 'tmp')
    write(os.path.join(tmp, 'velashot-farm-old/.velashot-farm'), 'old-w0\n')
    write(os.path.join(tmp, 'velashot-farm-new/.velashot-farm'), 'new-w0\n')
    write(os.path.join(tmp, 'velashot-farm-mine/thesis.txt'), 'years of work')
    day = time.time() - 2 * 86400
    for name in ('velashot-farm-old/.velashot-farm', 'velashot-farm-old', 'velashot-farm-mine/thesis.txt', 'velashot-farm-mine'):
        os.utime(os.path.join(tmp, name), (day, day))
    base = [*f.films, '--fleet', f.fleet(f.mac('mac-02.example')), '--retries', '0']
    done, _ = f.go(*base, '--frames', '0', '--out', f.path('tidy'))
    assert done['ok'] and sorted(f.left('mac-02.example')) == ['velashot-farm-mine', 'velashot-farm-new'], f.left('mac-02.example')
    done, err = f.go(*base, '--frames', '1', '--remote-root', '/tmp/velashot-farm-mine', '--out', f.path('tidy'), code=1)
    assert 'remote root has files that the farm did not put there' in done['errors'][0]['error'], done['errors']
    assert done['errors'][0]['phase'] == 'setup' and read(os.path.join(tmp, 'velashot-farm-mine/thesis.txt')) == b'years of work'
    os.symlink(os.path.join(tmp, 'velashot-farm-mine'), os.path.join(tmp, 'velashot-farm-link'))
    done, err = f.go(*base, '--frames', '1', '--remote-root', '/tmp/velashot-farm-link', '--no-cas', '--out', f.path('tidy'), code=1)
    assert 'remote root is a symlink' in done['errors'][0]['error'] and os.path.isfile(os.path.join(tmp, 'velashot-farm-mine/thesis.txt'))
    # The same Mac under two names, with one folder for both.
    twice = f.fleet({'host': 'mac-02.example', 'env': {'DELAY': '1'}}, {'host': 'me@mac-02.example', 'env': {'DELAY': '1'}})
    done, err = f.go(*f.films, '--fleet', twice, '--frames', '0..3', '--remote-root', '/tmp/velashot-farm-two', '--out', f.path('two'))
    assert done['ok'] and sorted(w['status'] for w in done['workers']) == ['failed', 'ok'] and 'Is this Mac in the fleet twice?' in err, (done, err)

    # ---- a Mac that does not answer: the others take over, and it is no failed try ----
    f.called()
    three = f.fleet(f.mac('mac-01.example'), f.mac('mac-02.example'), f.mac('dead.example'))
    done, err = f.go(*f.films, '--fleet', three, '--frames', '0..8', '--batch-size', '1', '--retries', '0', '--out', f.path('dead'), env={'DEAD': 'dead.example'})
    w = done['workers'][2]
    assert done['ok'] and done['rendered_frames'] == 9 and done['retries'] == 0 and (w['status'], w['staged'], w['frames']) == ('failed', False, 0)
    assert '[dead.example] setup failed: SSH preflight failed (rc=255): ssh: connect to host dead.example port 22: No route to host' in err, err
    done, err = f.go(*f.films, '--fleet', f.fleet(f.mac('dead.example')), '--frames', '0', '--out', f.path('alldead'), env={'DEAD': 'dead.example'}, code=1)
    assert done['failed_frames'] == 1 and done['errors'][0]['phase'] == 'setup'


def stopping():
    f = Macs('stop')
    # ---- a film that is too slow, and a farm that is stopped: nothing goes on over there ----
    slow = f.fleet(f.mac('mac-01.example', DELAY='30'))
    start = time.time()
    done, _ = f.go(*f.films, '--fleet', slow, '--frames', '0', '--timeout-s', '1', '--retries', '0', '--out', f.path('slow'), code=1)
    assert done['errors'][0]['error'] == 'remote batch timed out after 1s' and time.time() - start < 15, done['errors']
    assert processes(f.at('mac-01.example', 'tmp')) == [] and f.left('mac-01.example') == []
    os.remove(f.said)
    job = f.start(*f.films, '--fleet', slow, '--frames', '0', '--out', f.path('slow'))
    until(lambda: f.log(f.said))
    os.kill(job.pid, signal.SIGTERM)
    done, err = f.finish(job, 1)
    assert done['errors'] == [{'phase': 'coordinator', 'error': 'interrupted by signal 15'}], done['errors']
    assert processes(f.at('mac-01.example', 'tmp')) == [] and f.left('mac-01.example') == []

    # ---- a farm that is killed: its workers end the films, clean up on both Macs and go ----
    os.remove(f.said)
    both = f.fleet(f.mac('mac-01.example', DELAY='30'), {'host': 'local', 'env': {'LOG': f.said, 'DELAY': '30'}})
    job = f.start(*f.films, '--fleet', both, '--frames', '0..3', '--batch-size', '1', '--out', f.path('killed'))
    until(lambda: len(f.log(f.said)) == 2)
    start = time.time()
    job.kill()
    err = job.communicate(timeout=25)[1]
    assert err.count('the farm is gone, so this worker cleans up and ends') == 2, err
    assert processes(f.at('mac-01.example', 'tmp')) == [] and f.left('mac-01.example') == [] and processes(f.temp) == []
    f.tidy()
    assert f.go(*f.films, '--worker', 'local', '--frames', '0..3', '--resume', '--out', f.path('killed'))[0]['rendered_frames'] == 4


def quoting():
    f = Macs('quote')
    # ---- values, a program and hosts that a shell would like ----
    value = "'; touch pwned; $(touch pwned) \"\\\n-x `id` $HOME !! %s"
    name = write(f.path("-film; $(touch pwned) 'x' \"y\""), read(f.film), 0o755)
    odd_fleet = f.fleet({**f.mac('mac-03.example', VALUE=value), 'name': "-n'; touch pwned", 'user': 'me', 'ssh_key': f.path("-key; touch 'pwned'")})
    write(f.path("-key; touch 'pwned'"), 'key')
    for shell in ('/bin/zsh', '/bin/bash', '/bin/sh'):
        if os.path.exists(f.said):
            os.remove(f.said)
        where = f.path("-out; touch 'pwned' $(id)" + os.path.basename(shell))
        done, _ = f.go('--binary', name, '--root', f.root, '--fleet', odd_fleet, '--asset', ODD, '--env', 'ASSET=' + ODD, '--set', 'T=' + value, '--frames', '0..1', '--out', where, env={'LOGIN_SHELL': shell})
        line = f.log(f.said)[0]
        assert done['ok'] and line['value'] == value and 'T=' + value in line['args'] and b'frame=1,' in read(frame(where, 1)), line
    for host in ('-oProxyCommand=touch pwned', "a'b", 'a;touch pwned', '$(touch pwned)', 'a b', '--', 'a\nb'):
        f.refuse('invalid', *f.films, '--worker', host, '--frames', '0', '--out', f.path('never'))
        f.refuse('host', *f.films, '--fleet', f.fleet({'host': host}, name='bad.json'), '--frames', '0', '--out', f.path('never'))
    f.refuse('--ssh-key not found', *f.films, '--worker', 'mac-01.example', '--ssh-key', f.path('nokey'), '--frames', '0', '--out', f.path('never'))
    f.refuse('remote cache', *f.films, '--worker', 'mac-01.example', '--remote-cache', '/tmp/a;id', '--frames', '0', '--out', f.path('never'))
    f.refuse('remote root', *f.films, '--worker', 'mac-01.example', '--remote-root', '/tmp/$(id)', '--frames', '0', '--out', f.path('never'))
    f.refuse('remote cache', *f.films, '--worker', 'mac-01.example', '--frames', '0', '--out', f.path('never'), env={'VELASHOT_FARM_CAS': '/tmp/a;id'})
    assert not os.path.exists(f.path('never'))


def denoising():
    f = Macs('noise')
    # ---- layers from another Mac ----
    f.go(*f.films, '--fleet', f.fleet(f.mac('mac-01.example')), '--frames', '0,1', '--aov', 'albedo,motion', '--out', f.path('layers'))
    assert sorted(x for x in os.listdir(f.path('layers')) if x.endswith('.exr')) == ['frame_%06d_%s.exr' % (n, x) for n in (0, 1) for x in ('albedo', 'motion')]

    # ---- Intel's denoiser: every Mac needs it, and in the same version ----
    place = 'home/.local/opt/oidn/lib'
    library(f.at('mac-05.example', place), 20401)
    shutil.copytree(f.at('mac-05.example', place), f.at('mac-06.example', place))
    library(f.at('mac-07.example', place), 20303)
    library(f.at('mac-08.example', place), 20401, '-O2', '-DEMPTY_MORE=1', '-Wl,-headerpad,0x4000')
    denoise = [*f.films, '--env', 'BLOODSHOT_DENOISE=oidn', '--frames', '0..3', '--batch-size', '1', '--retries', '0']

    def with_library(*names, code=0, env=None, out='noise'):
        return f.go(*denoise, '--fleet', f.fleet(*(f.mac('mac-%s.example' % x) for x in names)), '--out', f.path(out), code=code, env=env)

    done, err = with_library('05', '06')
    assert [w['oidn_version'] for w in done['workers']] == ['2.4.1', '2.4.1'] and 'warning' not in err and f.left('mac-05.example') == [], err
    os.remove(f.said)
    done, err = with_library('05', '07', out='two', code=1)
    said = "the Macs have different versions of Intel's denoiser, so their frames would not match: mac-05.example has 2.4.1 in " + f.at('mac-05.example', place)
    assert said in err and 'mac-07.example has 2.3.3 in ' in err and done['errors'][0]['phase'] == 'setup' and done['rendered_frames'] == 0, err
    assert f.log(f.said) == [] and f.left('mac-05.example') == f.left('mac-07.example') == [], done
    done, err = with_library('05', '08', out='makers')
    assert "the same version of Intel's denoiser from different makers" in err, err
    # A Mac without the library is left out. A path that is not there hides the Blender of this Mac.
    done, err = f.go(*denoise, '--fleet', f.fleet(f.mac('mac-05.example'), dict(f.mac('mac-09.example'), oidn_lib='/nowhere/x y.dylib')), '--out', f.path('one'))
    assert done['rendered_frames'] == 4 and done['workers'][1]['status'] == 'failed' and "cannot load BLOODSHOT_OIDN_LIB='/nowhere/x y.dylib'" in err, err
    # The switch in the environment of the farm counts for all, also without the preflight, and
    # so does the file of --oidn-lib.
    done, err = f.go(*f.films, '--fleet', f.fleet(f.mac('mac-05.example'), f.mac('mac-07.example')), '--no-preflight', '--frames', '0,1', '--out', f.path('two'), env={'BLOODSHOT_DENOISE': 'oidn'}, code=1)
    assert "different versions of Intel's denoiser" in done['errors'][0]['error'], done['errors']
    mine = library(f.path('mine'), 20599)
    done, err = f.go(*f.films, '--fleet', f.fleet(f.mac('mac-05.example'), {'host': 'local'}), '--frames', '0,1', '--oidn-lib', mine, '--out', f.path('noise'))
    assert [w['oidn_version'] for w in done['workers']] == ['2.5.99', '2.5.99'], done
    # Frames with another filter are not taken for finished ones.
    done, err = f.go(*f.films, '--worker', 'local', '--frames', '0,1', '--resume', '--oidn-lib', mine, '--out', f.path('noise'))
    assert done['skipped_frames'] == 2
    done, err = f.go(*f.films, '--worker', 'local', '--frames', '0,1', '--resume', '--out', f.path('noise'))
    assert done['skipped_frames'] == 0 and done['workers'][0]['oidn_version'] is None


def lying():
    f = Macs('lies')
    # ---- a Mac that answers with something else ----
    real = read(f.path('bin/ssh')).decode()

    def liar(when, then):
        write(f.path('bin/ssh'), real.replace('mkdir -p "$hosts/$name/tmp"', 'case "$1" in *"%s"*) %s ;; esac\nmkdir -p "$hosts/$name/tmp"' % (when, then)), 0o755)

    one = [*f.films, '--fleet', f.fleet(f.mac('mac-04.example')), '--retries', '0', '--frames', '0', '--out', f.path('lies')]
    liar('uname -s', "printf 'Linux\\narm64\\n\\n999999999\\n'; exit 0")
    done, _ = f.go(*one, code=1)
    assert done['errors'][0]['error'] == "remote worker is not macOS (uname -s='Linux')", done['errors']
    liar('uname -s', "printf 'Darwin\\narm64\\n27.9\\n999999999\\n$(touch pwned)\\033[2J\\n'; exit 0")
    done, _ = f.go(*one)
    assert done['ok'] and done['workers'][0]['macos_version'] == '27.9'
    liar('wc -c', "echo '$(touch pwned)'; exit 0")
    done, _ = f.go(*one, code=1)
    assert "remote CAS probe returned invalid hash: '$(touch pwned)'" in done['errors'][0]['error']
    liar('tar --no-xattrs', "cd /etc; tar -cf - hosts; exit 0")
    done, _ = f.go(*one, code=1)
    assert done['errors'][0]['error'] == "unexpected tar entry from worker: 'hosts'", done['errors']
    liar('tar --no-xattrs', "echo garbage; exit 0")
    done, _ = f.go(*one, code=1)
    assert done['errors'][0]['phase'] == 'render' and not done['ok']
    write(f.path('bin/ssh'), real, 0o755)
    # Letters that move the cursor do not reach the terminal of this Mac.
    liar('--stills', "printf 'no \\033[2J\\007luck' >&2; exit 3")
    done, err = f.go(*one, code=1)
    assert '\x1b' not in err and 'no ?[2J?luck' in err and done['errors'][0]['error'].startswith('remote binary failed (rc=3): no '), err


# The longest first.
together(denoising, storing, others, stopping, lying, quoting)
assert not [p for p, d, n in os.walk(sys.argv[1]) if 'pwned' in n]
print('farmssh ok')
