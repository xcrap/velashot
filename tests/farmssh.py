"""The render farm with other Macs, played by a stand-in for ssh in the folder of the test:
the store of files, its limits, the fetching of frames, cleaning up, and names that would
like to reach a shell."""
import json
import os
import signal
import sys
import time

from farmkit import Farm, frame, processes, read, until, write

f = Farm(sys.argv[1], 'farm')
log = f.path('log')
root = f.path('repo')
calls = os.path.join(f.hosts, 'calls')
RUN = ['--binary', f.film, '--root', root]


def mac(name, **env):
    return {'host': name, 'env': {'WHO': name, 'LOG': log, **env}}


def called():
    """What the farm asked of ssh since the last time."""
    if not os.path.exists(calls):
        return []
    with open(calls) as g:
        lines = g.read().splitlines()
    os.remove(calls)
    return lines


def at(name, *more):
    return os.path.join(f.hosts, name, *more)


def left(name):
    """What still lies in /tmp of a Mac."""
    return os.listdir(at(name, 'tmp')) if os.path.exists(at(name, 'tmp')) else []


def store(name):
    return sorted(os.listdir(at(name, 'home/.cache/velashot/cas')))


# ---- one Mac, without the store ----
odd = "assets/tex/-it's; $(touch pwned) \"a\".bin"
write(os.path.join(root, 'assets/tex/albedo.bin'), 'texdata')
write(os.path.join(root, odd), 'odd')
fleet = f.fleet({'host': 'render@mac-01.example', 'env': {'LOG': log}})
done, err = f.go(*RUN, '--fleet', fleet, '--asset', 'assets/tex', '--env', 'ASSET=' + odd, '--frames', '0,3,5', '--no-cas', '--out', f.path('plain'))
assert done['ok'] and done['rendered_frames'] == 3 and done['failed_frames'] == 0
for n in (0, 3, 5):
    assert b'frame=%d,' % n in read(frame(f.path('plain'), n))
said = called()
assert all(' -- render@mac-01.example ' in x for x in said), said
words = '\n'.join(said)
for part in ('uname -s', 'tar -xzf -', 'tar --no-xattrs -cf - f0.png f3.png f5.png', 'rm -rf --', 'ControlMaster=auto', 'ControlPersist=60s', '-O stop'):
    assert part in words, (part, words)
assert left('mac-01.example') == [] and not os.path.exists(at('mac-01.example', 'home/.cache'))
assert f.log(log)[0]['cwd'].startswith(at('mac-01.example', 'tmp/velashot-farm-'))
os.remove(log)

# ---- the store: only what changed travels, and --exec-prefix wraps only the film ----
write(os.path.join(root, 'assets/pics/a.png'), read(frame(f.path('plain'), 0)))
write(os.path.join(root, 'assets/pics/b.png'), 'png-blob-v1')
write(f.path('lease'), '#!/bin/sh\necho "$*" | tr "\\n" " " >> "$LEASE"\necho >> "$LEASE"\n[ "$1" = --gpu ] && [ "$2" = -- ] || exit 9\nshift 2\nexec "$@"\n', 0o755)
lease = {'LEASE': f.path('lease.log')}
base = [*RUN, '--fleet', f.fleet(mac('mac-01.example')), '--asset', 'assets/pics', '--env', 'ASSET=assets/pics/a.png', '--exec-prefix', "'%s' --gpu --" % f.path('lease')]
done, _ = f.go(*base, '--frames', '0,1', '--negative', '--out', f.path('cas1'), env=lease)
w = done['workers'][0]
assert (w['cas_uploaded_blobs'], w['cas_reused_blobs']) == (3, 0) and w['os'] == 'Darwin' and w['staged'] and w['stage_s'] > 0
assert read(frame(f.path('cas1'), 1, 'exr'))[:4] == b'\x76\x2f\x31\x01' and os.path.isfile(frame(f.path('cas1'), 0))
held = read(f.path('lease.log')).decode().splitlines()
assert len(held) == 1 and '--stills' in held[0] and ' ssh ' in held[0] and 'tar ' not in held[0] and 'rm -rf' not in held[0], held
assert left('mac-01.example') == [] and len(store('mac-01.example')) == 3
write(os.path.join(root, 'assets/pics/b.png'), 'png-blob-v2-changed')
done, _ = f.go(*base, '--frames', '2', '--out', f.path('cas2'), env=lease)
w = done['workers'][0]
assert (w['cas_uploaded_blobs'], w['cas_reused_blobs']) == (1, 2) and w['cas_uploaded_bytes'] == 2048
called()
done, _ = f.go(*base, '--frames', '3', '--out', f.path('cas3'), env=lease)
w = done['workers'][0]
assert (w['cas_uploaded_blobs'], w['cas_reused_blobs'], w['cas_uploaded_bytes']) == (0, 3, 0)
assert 'tar_flag' not in '\n'.join(called())

# A file in the store that somebody damaged, with the same size, is found and sent again.
folder = at('mac-01.example', 'home/.cache/velashot/cas')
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
before = store('mac-01.example')
f.go(*base, '--frames', '4', '--out', f.path('cas5'), env={**lease, 'STORE_KIB': '1100'})
assert store('mac-01.example') == [x for x in before if x != '0' * 64], (before, store('mac-01.example'))
f.go(*base, '--frames', '4', '--cas-max-gb', '0', '--out', f.path('cas5'), env=lease)
assert '1' * 64 in store('mac-01.example')

# ---- a run that was killed yesterday, and folders that are not the farm's ----
tmp = at('mac-02.example', 'tmp')
write(os.path.join(tmp, 'velashot-farm-old/.velashot-farm'), 'old-w0\n')
write(os.path.join(tmp, 'velashot-farm-new/.velashot-farm'), 'new-w0\n')
write(os.path.join(tmp, 'velashot-farm-mine/thesis.txt'), 'years of work')
day = time.time() - 2 * 86400
for name in ('velashot-farm-old/.velashot-farm', 'velashot-farm-old', 'velashot-farm-mine/thesis.txt', 'velashot-farm-mine'):
    os.utime(os.path.join(tmp, name), (day, day))
base = [*RUN, '--fleet', f.fleet(mac('mac-02.example')), '--retries', '0']
done, _ = f.go(*base, '--frames', '0', '--out', f.path('tidy'))
assert done['ok'] and sorted(left('mac-02.example')) == ['velashot-farm-mine', 'velashot-farm-new'], left('mac-02.example')
done, err = f.go(*base, '--frames', '1', '--remote-root', '/tmp/velashot-farm-mine', '--out', f.path('tidy'), code=1)
assert 'remote root has files that the farm did not put there' in done['errors'][0]['error'], done['errors']
assert done['errors'][0]['phase'] == 'setup' and read(os.path.join(tmp, 'velashot-farm-mine/thesis.txt')) == b'years of work'
os.symlink(os.path.join(tmp, 'velashot-farm-mine'), os.path.join(tmp, 'velashot-farm-link'))
done, err = f.go(*base, '--frames', '1', '--remote-root', '/tmp/velashot-farm-link', '--no-cas', '--out', f.path('tidy'), code=1)
assert 'remote root is a symlink' in done['errors'][0]['error'] and os.path.isfile(os.path.join(tmp, 'velashot-farm-mine/thesis.txt'))
# The same Mac under two names, with one folder for both.
twice = f.fleet({'host': 'mac-02.example', 'env': {'DELAY': '1'}}, {'host': 'me@mac-02.example', 'env': {'DELAY': '1'}})
done, err = f.go(*RUN, '--fleet', twice, '--frames', '0..3', '--remote-root', '/tmp/velashot-farm-two', '--out', f.path('two'))
assert done['ok'] and sorted(w['status'] for w in done['workers']) == ['failed', 'ok'] and 'Is this Mac in the fleet twice?' in err, (done, err)

# ---- a Mac that does not answer: the others take over, and it is no failed try ----
called()
three = f.fleet(mac('mac-01.example'), mac('mac-02.example'), mac('dead.example'))
done, err = f.go(*RUN, '--fleet', three, '--frames', '0..8', '--batch-size', '1', '--retries', '0', '--out', f.path('dead'), env={'DEAD': 'dead.example'})
w = done['workers'][2]
assert done['ok'] and done['rendered_frames'] == 9 and done['retries'] == 0 and (w['status'], w['staged'], w['frames']) == ('failed', False, 0)
assert '[dead.example] setup failed: SSH preflight failed (rc=255): ssh: connect to host dead.example port 22: No route to host' in err, err
done, err = f.go(*RUN, '--fleet', f.fleet(mac('dead.example')), '--frames', '0', '--out', f.path('alldead'), env={'DEAD': 'dead.example'}, code=1)
assert done['failed_frames'] == 1 and done['errors'][0]['phase'] == 'setup'

# ---- a film that is too slow, and a farm that is stopped: nothing goes on over there ----
slow = f.fleet(mac('mac-01.example', DELAY='30'))
start = time.time()
done, _ = f.go(*RUN, '--fleet', slow, '--frames', '0', '--timeout-s', '1', '--retries', '0', '--out', f.path('slow'), code=1)
assert done['errors'][0]['error'] == 'remote batch timed out after 1s' and time.time() - start < 15, done['errors']
assert processes(at('mac-01.example', 'tmp')) == [] and left('mac-01.example') == []
os.remove(log)
job = f.start(*RUN, '--fleet', slow, '--frames', '0', '--out', f.path('slow'))
until(lambda: f.log(log))
os.kill(job.pid, signal.SIGTERM)
done, err = f.finish(job, 1)
assert done['errors'] == [{'phase': 'coordinator', 'error': 'interrupted by signal 15'}], done['errors']
assert processes(at('mac-01.example', 'tmp')) == [] and left('mac-01.example') == []

# ---- a farm that is killed: its workers end the films, clean up on both Macs and go ----
os.remove(log)
both = f.fleet(mac('mac-01.example', DELAY='30'), {'host': 'local', 'env': {'LOG': log, 'DELAY': '30'}})
job = f.start(*RUN, '--fleet', both, '--frames', '0..3', '--batch-size', '1', '--out', f.path('killed'))
until(lambda: len(f.log(log)) == 2)
start = time.time()
job.kill()
err = job.communicate(timeout=25)[1]
assert err.count('the farm is gone, so this worker cleans up and ends') == 2, err
assert processes(at('mac-01.example', 'tmp')) == [] and left('mac-01.example') == [] and processes(f.temp) == []
f.tidy()
assert f.go(*RUN, '--worker', 'local', '--frames', '0..3', '--resume', '--out', f.path('killed'))[0]['rendered_frames'] == 4

# ---- values, a program and hosts that a shell would like ----
value = "'; touch pwned; $(touch pwned) \"\\\n-x `id` $HOME !! %s"
name = write(f.path("-film; $(touch pwned) 'x' \"y\""), read(f.film), 0o755)
odd_fleet = f.fleet({**mac('mac-03.example', VALUE=value), 'name': "-n'; touch pwned", 'user': 'me', 'ssh_key': f.path("-key; touch 'pwned'")})
write(f.path("-key; touch 'pwned'"), 'key')
for shell in ('/bin/zsh', '/bin/bash', '/bin/sh'):
    if os.path.exists(log):
        os.remove(log)
    where = f.path("-out; touch 'pwned' $(id)" + os.path.basename(shell))
    done, _ = f.go('--binary', name, '--root', root, '--fleet', odd_fleet, '--asset', odd, '--env', 'ASSET=' + odd, '--set', 'T=' + value, '--frames', '0..1', '--out', where, env={'LOGIN_SHELL': shell})
    line = f.log(log)[0]
    assert done['ok'] and line['value'] == value and 'T=' + value in line['args'] and b'frame=1,' in read(frame(where, 1)), line
for host in ('-oProxyCommand=touch pwned', "a'b", 'a;touch pwned', '$(touch pwned)', 'a b', '--', 'a\nb'):
    f.refuse('invalid', *RUN, '--worker', host, '--frames', '0', '--out', f.path('never'))
    f.refuse('host', *RUN, '--fleet', f.fleet({'host': host}, name='bad.json'), '--frames', '0', '--out', f.path('never'))
f.refuse('--ssh-key not found', *RUN, '--worker', 'mac-01.example', '--ssh-key', f.path('nokey'), '--frames', '0', '--out', f.path('never'))
f.refuse('remote cache', *RUN, '--worker', 'mac-01.example', '--remote-cache', '/tmp/a;id', '--frames', '0', '--out', f.path('never'))
f.refuse('remote root', *RUN, '--worker', 'mac-01.example', '--remote-root', '/tmp/$(id)', '--frames', '0', '--out', f.path('never'))
f.refuse('remote cache', *RUN, '--worker', 'mac-01.example', '--frames', '0', '--out', f.path('never'), env={'VELASHOT_FARM_CAS': '/tmp/a;id'})
assert not os.path.exists(f.path('never'))

# ---- a Mac that answers with something else ----
real = read(f.path('bin/ssh')).decode()


def liar(when, then):
    write(f.path('bin/ssh'), real.replace('mkdir -p "$hosts/$name/tmp"', 'case "$1" in *"%s"*) %s ;; esac\nmkdir -p "$hosts/$name/tmp"' % (when, then)), 0o755)


one = [*RUN, '--fleet', f.fleet(mac('mac-04.example')), '--retries', '0', '--frames', '0', '--out', f.path('lies')]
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

assert not [p for p, d, n in os.walk(f.stage) if 'pwned' in n]
print('farmssh ok')
