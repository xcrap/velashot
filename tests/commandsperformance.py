"""Round-trip the offline page, real studio socket and independent GLB verifier."""
from base64 import b64decode
from http.client import HTTPConnection
from pathlib import Path
from urllib.parse import urlparse
import json
import os
import select
import subprocess
import sys

stage = Path(sys.argv[1]).resolve()
program = [str(stage / 'run'), os.environ['VELASHOT_ROOT']]
made, = stage.glob('made.*')
takes = made / 'takes'
page = (takes / 'index.html').read_text()
assert 'data-live="0"' in page and '<script src=' not in page
assert '__SCRIPT__' not in page and '__THREE_RUNTIME__' not in page
clips = json.loads(page.split('id="library">', 1)[1].split('</script>', 1)[0])
assert [clip['spec']['name'] for clip in clips] == ['light', 'heavy', 'oversized', 'mini', 'exhausted']
for clip in clips:
    name = clip['spec']['name']
    assert b64decode(clip.pop('glb'), validate=True) == (takes / (name + '.glb')).read_bytes()
    assert clip == json.loads((takes / (name + '.json')).read_text())

# Starting a pipe reader must not require a terminal to flush the URL.
studio = subprocess.Popen([*program, 'studio', takes, '--port', '0'], cwd=stage, stdout=subprocess.PIPE)
try:
    assert select.select([studio.stdout], [], [], 5)[0], 'studio did not report its URL'
    url = urlparse(studio.stdout.readline().decode().strip())
    assert url.hostname == '127.0.0.1' and url.port
    origin = url.geturl().rstrip('/')

    def request(method, path, expected, body=None, site=origin):
        conn = HTTPConnection(url.hostname, url.port, timeout=5)
        try:
            conn.request(method, path, body=body, headers={'Origin': site, 'Content-Type': 'application/json'})
            response = conn.getresponse()
            assert response.status == expected, response.status
            return response.read().decode()
        finally:
            conn.close()

    assert request('GET', '/', 200) == page.replace('data-live="0"', 'data-live="1"', 1)
    request('POST', '/direct', 403, '{}', 'https://example.test')
    request('POST', '/direct', 422, '{"mass_kg":31}')
    custom = json.loads(request('POST', '/direct', 200, '{"name":"custom","mass_kg":12}'))
    assert custom['spec']['mass_kg'] == 12
    assert b64decode(custom['glb'], validate=True)[:4] == b'glTF'
    assert not (takes / 'custom.glb').exists()
finally:
    studio.terminate()
    studio.wait(timeout=5)

def verify(expected, *args):
    result = subprocess.run([*program, 'verify', *args], cwd=stage, timeout=10, capture_output=True)
    assert result.returncode == expected, (result.stderr, result.stdout[:512])
    return json.loads(result.stdout)

# A valid GLB paired with a mismatched contact mask fails even though Khronos accepts it.
case = made / 'case with spaces'
case.mkdir()
(case / 'test.glb').write_bytes((takes / 'light.glb').read_bytes())
rows = (takes / 'light.motion').read_text().splitlines()
rows[1] = '0 ' + rows[1].split(' ', 1)[1]
(case / 'test.motion').write_text('\n'.join(rows) + '\n')
bad, good = verify(1, '--tol=0.006', case, takes / 'light.glb')['assets']
assert bad['validator']['errors'] == 0
assert any(f['code'] == 'contacts_motion' for f in bad['failures'])
assert good['ok'] and good['clips'][0]['metrics']['half_samples'] == len(rows) - 2
assert not verify(2, '--tol', 'nan', takes)['ok']

# A missing browser asset must leave no partially published library.
missing = made / 'missing-assets'
result = subprocess.run([program[0], made, 'compile', made / 'score.json', '--viewer', '-o', missing],
                        cwd=stage, timeout=5, capture_output=True)
assert result.returncode == 1 and not missing.exists()
assert 'viewer.html' in json.loads(result.stderr)['message']
print('embedded takes, studio socket, contact mismatch, atomic publication: ok')

# Upstream's split-footstep, split-grip and blended-skin regression assets.
subprocess.run(['node', '--test', Path(program[1]) / 'tools/performance/verify.test.mjs'],
               check=True, timeout=30)
