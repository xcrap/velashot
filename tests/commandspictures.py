"""`velashot pictures` with the real renderer, against the approved pictures in tests/pictures."""
import os
import subprocess

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
names = sorted(x[:-4] for x in os.listdir(os.path.join(root, 'tests/pictures')) if x.endswith('.png') and x != 'chart.png')
assert len(names) >= 15, names
p = subprocess.run([os.path.join(root, 'velashot'), 'pictures', *names], capture_output=True, text=True, timeout=300)
assert p.returncode == 0 and 'pictures: %d of %d ok' % (len(names), len(names)) in p.stdout, p.stdout + p.stderr
print('pictures ok')
