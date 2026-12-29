"""`velashot state_diff --film` on a film with a stage, which a script here stands in for."""
import json
import os
import subprocess
import sys
import tempfile

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FRAME = {'title': 'demo', 'frame': 0, 'time_ns': 0,
         'timeline': {'duration_ns': 1, 'total_frames': 1, 'fps': 1, 'tracks': [], 'beats': [], 'cuts': []},
         'camera': {'x': 0}, 'lens': {}, 'runs': [], 'boxes': [], 'layers': []}
STAND_IN = '''#!/bin/sh
[ "$1 $2" = "run demo" ] || { echo "unexpected: $*" >&2; exit 9; }
echo "Built .build/demo" >&2
last=0
for word in "$@"; do last=$word; done
case "$last" in A=bad) echo "no such value" >&2; exit 1 ;; A=*) ;; *) last=0 ;; esac
case "$*" in
    *--params*) echo '[{"name":"A","value":"'"$last"'"}]' ;;
    *"--dump-layout f0 --json"*) echo 'FRAME' ;;
    *) exit 8 ;;
esac
'''


def run(home, *args):
    tool = os.path.join(root, '.build/tools/state_diff')
    p = subprocess.run([tool, home, *args], capture_output=True, text=True, timeout=60)
    return p.returncode, p.stdout, p.stderr


subprocess.run([os.path.join(root, 'tools/run.sh'), 'state_diff', '--help'], check=True, capture_output=True, timeout=300)
with tempfile.TemporaryDirectory() as home:
    script = os.path.join(home, 'velashot')
    with open(script, 'w') as f:
        f.write(STAND_IN.replace('FRAME', json.dumps(FRAME)))
    os.chmod(script, 0o755)
    open(os.path.join(home, 'demo.vel'), 'w').close()
    for film in ('demo', 'demo.vel', './demo', os.path.join(home, 'demo.vel')):
        code, out, err = run(home, '--film', film, '--at', 'f0', '--set', 'A=1')
        assert code == 0 and err == '', (film, code, out, err)
        said = json.loads(out)
        assert said['params'] == {'A': ['0', 'A=1']} and not said['equal'] and said['camera'] == {}, said
    code, out, err = run(home, '--film', 'demo', '--at', 'f0', '--before-set', 'A=bad')
    said = json.loads(out)
    assert code == 2 and said['message'] == 'before (velashot run demo --params --json): no such value', (code, said)
    code, out, err = run(home, '--film', '/other/demo.vel', '--at', 'f0')
    assert code == 2 and 'unknown film path' in out, (code, out)
