"""Whether the launcher builds a film exactly when it has to. Everything happens in a
small checkout in the stage of this test, with a compiler that counts its builds."""
import os
import re
import shutil
import subprocess
import sys

checkout = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
stage = os.path.abspath(sys.argv[1])
home = os.path.join(stage, 'home')
real = os.path.abspath(os.environ.get('VELA') or os.path.join(checkout, '../vela/vela'))
shutil.rmtree(home, ignore_errors=True)
shutil.rmtree(os.path.join(stage, 'compiler'), ignore_errors=True)
os.makedirs(os.path.join(home, 'packages/greeting'))
os.makedirs(os.path.join(home, 'packages/other'))
os.makedirs(os.path.join(stage, 'compiler/.build'))
shutil.copy2(os.path.join(checkout, 'velashot'), home)
shutil.copy2(os.path.join(checkout, 'host.link'), home)
shutil.copytree(os.path.join(checkout, 'native'), os.path.join(home, 'native'), copy_function=shutil.copy2)
at = lambda *p: os.path.join(home, *p)
log = os.path.join(stage, 'compiler/log')
after = os.path.join(stage, 'compiler/after')


def write(path, words, date=None):
    with open(path + '.new', 'w') as f:
        f.write(words)
    if date:
        os.utime(path + '.new', (date, date))
    if os.path.exists(path):
        shutil.copymode(path, path + '.new')
    os.replace(path + '.new', path)


# The header is where the launcher looks for it, and .build/vela stands for the program
# that the script of the compiler starts.
above = os.path.dirname(real)
os.symlink(os.path.join(above, 'packages') if os.path.isdir(os.path.join(above, 'packages/vela')) else os.path.join(above, '../packages'),
           os.path.join(stage, 'compiler/packages'))
write(os.path.join(stage, 'compiler/.build/vela'), 'one')
vela = os.path.join(stage, 'compiler/vela')
write(vela, f'''#!/bin/sh
"{real}" "$@" || exit
[ "$1" != build ] || {{ echo x >> "{log}"; [ ! -f "{after}" ] || . "{after}"; }}
''')
os.chmod(vela, 0o755)
env = {**os.environ, 'VELA': vela}


def built():
    return len(open(log).readlines()) if os.path.exists(log) else 0


def run(want, builds, what, *args):
    before = built()
    p = subprocess.run([at('velashot'), *(args or ('run', 'demo', 'a b'))], capture_output=True, text=True, timeout=60, env=env, cwd=stage)
    assert p.returncode == 0 and p.stdout == want, (what, p.returncode, p.stdout, p.stderr)
    assert built() - before == builds, (what, built() - before, 'builds')
    assert p.stderr == 'Built .build/demo\n' * builds, (what, p.stderr)


def ask(*args, **more):
    p = subprocess.run([at('velashot'), *args], capture_output=True, text=True, timeout=60, env={**env, **more}, cwd=stage)
    return p.returncode, p.stdout, p.stderr


# The help needs no compiler. It names each command of the launcher under a task.
nowhere = {'VELA': '/no/vela'}
code, listed, err = ask('help', **nowhere)
assert code == 0 and err == '' and ask(**nowhere) == ask('--help', **nowhere) == (code, listed, err), err
rows = re.findall(r'^  ([a-z_]+) ', listed, re.M)
assert len(rows) == len(set(rows)), rows
script = open(at('velashot')).read()
for word in re.findall(r'^    ([a-z]+)\) ', script[script.rindex('case "$command" in'):], re.M):
    assert word in rows or word in ('lint',), word + ' has no line in velashot help'
for block in listed.split('\n\n')[1:-1]:
    assert re.match(r'[A-Z][^\n]+\n  [a-z]', block), block
assert max(map(len, listed.split('\n'))) <= 92, 'a line is too long'
for word in ('films', 'build', 'run', 'render', 'check', 'test', 'golden'):
    code, out, err = ask(word, '--help', **nowhere)
    assert code == 0 and err == '' and out.startswith('usage: velashot ' + word) and ask('help', word, **nowhere) == (0, out, ''), (word, out, err)
    assert out.count('usage:') == 1 and '\n\n' not in out, out
for line in ('build', 'run', 'render', 'render demo', 'check'):
    code, out, err = ask(*line.split())
    assert code == 2 and out == '' and err.startswith('usage: velashot ' + line.split()[0] + ' '), (line, code, err)
code, out, err = ask('run', 'nobody')
assert code == 1 and err == "velashot: no film named 'nobody'. ./velashot list shows them\n", err
code, out, err = ask('list', **nowhere)
assert code == 1 and 'no Vela compiler at /no/vela' in err, err

greeting = 'fn word() -> string {\n    return "%s"\n}\n'
film = '// A film.\nimport greeting\n\nfn main() {\n    print(greeting.word() + " " + arg(1))\n}\n'
write(at('demo.vel'), film)
write(at('packages/greeting/greeting.vel'), greeting % 'one')
write(at('packages/other/other.vel'), greeting % 'other')
run('one a b\n', 1, 'the first time')
run('one a b\n', 0, 'nothing changed')
run(at('.build/demo') + '\n', 0, 'build prints the path', 'build', 'demo')

# A file that is moved into place with a date from before the film.
write(at('packages/greeting/greeting.vel'), greeting % 'two', 1_000_000_000)
run('two a b\n', 1, 'an old file')
os.utime(at('packages/greeting/greeting.vel'))
write(at('packages/other/other.vel'), greeting % 'changed')
run('two a b\n', 0, 'only a date, and a package of nobody')

# A new import, whose package counts from then on.
write(at('demo.vel'), film.replace('import greeting', 'import greeting\nimport other').replace('greeting.word() +', 'greeting.word() + other.word() +'))
run('twochanged a b\n', 1, 'another import')
write(at('packages/other/other.vel'), greeting % '!')
run('two! a b\n', 1, 'the new package')

# Films are made for an older macOS than that of this Mac, and again when somebody asks for
# another one.
def oldest():
    return re.search(r'minos ([0-9.]+)', subprocess.run(['/usr/bin/otool', '-l', at('.build/demo')], capture_output=True, text=True).stdout)[1]


assert 'MACOSX_DEPLOYMENT_TARGET' in os.environ or oldest() == '13.0', oldest()
env['MACOSX_DEPLOYMENT_TARGET'] = '14.0'
run('two! a b\n', 1, 'another macOS')
assert oldest() == '14.0', oldest()

with open(at('native/host.c'), 'a') as f:
    f.write('// More.\n')
run('two! a b\n', 1, 'the native half')
write(os.path.join(stage, 'compiler/.build/vela'), 'two')
run('two! a b\n', 1, 'another compiler')
write(at('.build/demo'), '#!/bin/sh\necho wrong\n')
run('two! a b\n', 1, 'a film that something else put there')

# A mistake is an error and not the film from before, which is right again afterwards.
write(at('packages/greeting/greeting.vel'), 'fn word() -> string {\n    return 5\n}\n')
p = subprocess.run([at('velashot'), 'run', 'demo'], capture_output=True, text=True, timeout=60, env=env)
assert p.returncode != 0 and p.stdout == '' and 'greeting.vel:2' in p.stderr, (p.returncode, p.stdout, p.stderr)
write(at('packages/greeting/greeting.vel'), greeting % 'two')
run('two! a b\n', 0, 'the mistake is gone')
os.rename(at('packages/other'), at('packages/away'))
p = subprocess.run([at('velashot'), 'run', 'demo'], capture_output=True, text=True, timeout=60, env=env)
assert p.returncode != 0 and p.stdout == '', (p.returncode, p.stdout, p.stderr)
os.rename(at('packages/away'), at('packages/other'))

# A change while the compiler works belongs to the next build.
write(at('packages/greeting/greeting.vel'), greeting % 'three')
write(after, 'printf \'fn word() -> string {\\n    return "four"\\n}\\n\' > "%s"\n' % at('packages/greeting/greeting.vel'))
run('three! a b\n', 1, 'a change during the build')
os.remove(after)
run('four! a b\n', 1, 'after that change')

# Two at once share one build.
write(at('packages/greeting/greeting.vel'), greeting % 'five')
before = built()
both = [subprocess.Popen([at('velashot'), 'run', 'demo'], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env, text=True) for _ in range(2)]
assert [p.communicate(timeout=60)[0] for p in both] == ['five! \n'] * 2 and built() - before == 1, built() - before

# --lint: a film without the stage checks itself, and for another one the tool `lint` gets
# the film, the arguments and a place for what the stage draws. Its status is the answer.
run('five! --lint\n', 0, 'no stage', 'run', 'demo', '--lint', '--json')
os.makedirs(at('packages/stage'))
os.makedirs(at('tools'))
write(at('packages/stage/stage.vel'), greeting % 'stage')
write(at('demo.vel'), film.replace('import greeting', 'import greeting\nimport stage').replace('greeting.word() +', 'stage.word() +'))
write(at('tools/run.sh'), '#!/bin/sh\necho "$@"\nprintf %s "$VELASHOT_SCENE" > "' + stage + '/scene"\ntouch "$VELASHOT_SCENE"\nexit 7\n')
os.chmod(at('tools/run.sh'), 0o755)
p = subprocess.run([at('velashot'), 'run', 'demo', '--size', '64x36', '--lint', '--set', 'a=b c'], capture_output=True, text=True, timeout=60, env=env)
assert (p.returncode, p.stdout) == (7, 'lint ' + at('.build/demo') + ' --size 64x36 --lint --set a=b c\n'), p
scene = open(os.path.join(stage, 'scene')).read()
assert scene.startswith(at('.build/pick/scene.')) and os.listdir(at('.build/pick')) == [], scene
run('stage a b\n', 0, 'the same film without --lint')
# render --timeout: other flags go to the film, a film that is quicker keeps its status, and
# a slower one ends with 124 without the half of its movie.
run('stage --render\n', 0, 'in time', 'render', 'demo', 'out.mp4', '--timeout', '60')


def render(*args, **more):
    return subprocess.run([at('velashot'), 'render', 'demo', *args], capture_output=True, text=True, timeout=60, env={**env, **more}, cwd=stage)


write(at('demo.vel'), '// Slow.\nfn main() {\n    print(arg(1) + arg(2) + arg(3) + arg(4))\n    while arg(3) == "--slow" { }\n    if arg(3) == "--bad" { fail("bad") }\n}\n')
p = render('out.mp4', '--timeout=60', '--bad', 'x')
assert (p.returncode, p.stdout) == (1, '--renderout.mp4--badx\n'), p
p = render('out.mp4', '--slow', '--timeout', '1', 'x')
assert p.returncode == 124 and p.stderr == 'velashot render: timed out after 1s rendering demo -> out.mp4\n', p
p = render('out.mp4', '--slow', VELASHOT_RENDER_TIMEOUT='1')
assert p.returncode == 124, p
for word in ('01', '008', '09'):
    p = render('out.mp4', '--timeout', word, '--bad', 'x')
    assert (p.returncode, p.stdout) == (1, '--renderout.mp4--badx\n'), p
for word in ('0.5', '-1', 'x', '00', '1234567890123456789'):
    p = render('out.mp4', '--timeout', word)
    assert p.returncode == 2 and p.stderr == f"velashot render: invalid --timeout '{word}' (expected integer seconds >= 1)\n", p
assert render('out.mp4', '--timeout').returncode == 2
assert subprocess.run(['pgrep', '-f', at('.build/demo')], capture_output=True).returncode == 1, 'a film goes on'
left = [f for f in os.listdir(at('.build')) if f.startswith('build.') or f.startswith('.late.')]
assert not left, left
print('the launcher builds when it has to')
