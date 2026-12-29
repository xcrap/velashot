"""How programs end and what they need when their canvases are on the GPU: tests/gpucanvas.vel."""
import os
import signal
import subprocess
import sys

program = os.path.join(sys.argv[1], 'run')
root = os.environ['VELASHOT_ROOT']


def run(*args, **more):
    return subprocess.run([program, root, *args], capture_output=True, text=True, timeout=20, env={**os.environ, **more})


if 'not checked' in run().stdout:
    print('not checked: this Mac has no GPU for it')
    sys.exit()

# A wild access is no page of ours. It must end the program at once, as without us.
wild = run('wild')
assert wild.returncode in (-signal.SIGSEGV, -signal.SIGBUS) and 'still here' not in wild.stdout, wild

# 400 frames with three new canvases each, 58 MB of doubles in a frame.
grow = subprocess.run(['/usr/bin/time', '-l', program, root, 'grow'], capture_output=True, text=True, timeout=20)
assert grow.returncode == 0, grow
words = grow.stdout.split()
assert int(words[1]) <= 6 and int(words[3]) < 100e6, grow.stdout
most = next(int(line.split()[0]) for line in grow.stderr.splitlines() if 'peak memory footprint' in line)
assert most < 600e6, f'{most / 1e6:.0f} MB for a few canvases'

# When the GPU fails, a picture that only it had is gone. That ends the program, unless the
# runner said that it can draw the frame again. A canvas from before the frame ends it too.
for mode in 'lost', 'older':
    lost = run(mode)
    assert lost.returncode == 1 and 'a picture was lost' in lost.stderr and 'pixel' not in lost.stdout, lost
again = run('again')
assert again.returncode == 0 and 'lost 1' in again.stdout, again

# Only --gpu puts the canvases of a film there.
assert run('chosen').stdout.split() == ['canvas', '0', 'plate', '0', '4'], run('chosen')
assert run('chosen', '--gpu').stdout.split() == ['canvas', '2', 'plate', '2', '4'], run('chosen', '--gpu')
assert run('chosen', '--gpu', VELASHOT_NO_GPU='1').stdout.split() == ['canvas', '0', 'plate', '0', '4']
