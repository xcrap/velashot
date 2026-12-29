"""Opens good and damaged files of every kind with tests/casesdamaged.vel."""
import json, os, struct, subprocess, sys

out = sys.argv[1]
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
report = '-v' in sys.argv


def path(name):
    return os.path.join(out, name)


def put(name, data):
    with open(path(name), 'wb') as f:
        f.write(data)


def get(name):
    with open(path(name), 'rb') as f:
        return f.read()


# The kinds that the Vela program does not make.
put('good.ttf', open(os.path.join(root, 'fonts', 'Anton.ttf'), 'rb').read())
subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'lavfi', '-i', 'testsrc2=size=320x180:rate=30:duration=2', '-c:v', 'libx264',
                '-pix_fmt', 'yuv420p', '-movflags', '+faststart', path('good.mp4')], check=True)
rows = b''.join(bytes([128 + x % 100, 90, 60 + y, 130]) for y in range(16) for x in range(32))
put('good.hdr', b'#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 16 +X 32\n' + rows)
angles = ' '.join(str(i * 10) for i in range(10))
put('good.ies', ('IESNA:LM-63-2002\r\nTILT=NONE\r\n1 1000 1 10 1 1 2 0.1 0.1 0\r\n1 1 50\r\n' + angles + '\r\n0\r\n'
                 + ' '.join(str(1000 - i * 90) for i in range(10)) + '\r\n').encode())
points = struct.pack('<9f3H', 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 2) + b'\0\0'
doc = json.dumps({'asset': {'version': '2.0'}, 'buffers': [{'byteLength': 42}], 'scenes': [{'nodes': [0]}], 'scene': 0,
                  'nodes': [{'mesh': 0}], 'meshes': [{'primitives': [{'attributes': {'POSITION': 0}, 'indices': 1}]}],
                  'bufferViews': [{'buffer': 0, 'byteOffset': 0, 'byteLength': 36}, {'buffer': 0, 'byteOffset': 36, 'byteLength': 6}],
                  'accessors': [{'bufferView': 0, 'componentType': 5126, 'count': 3, 'type': 'VEC3', 'min': [0, 0, 0], 'max': [1, 1, 0]},
                                {'bufferView': 1, 'componentType': 5123, 'count': 3, 'type': 'SCALAR'}]}).encode()
doc += b' ' * (-len(doc) % 4)
put('good.glb', struct.pack('<4sII', b'glTF', 2, 28 + len(doc) + len(points)) + struct.pack('<I4s', len(doc), b'JSON') + doc
    + struct.pack('<I4s', len(points), b'BIN\0') + points)
put('good.sfz', b'<region> sample=good.wav key=60\n')

kinds = {'picture': ('png', 'jpg'), 'exr': ('exr',), 'sound': ('wav',), 'font': ('ttf',), 'movie': ('mp4',),
         'light': ('hdr',), 'lamp': ('ies',), 'model': ('glb',), 'instrument': ('sfz',)}
junk = bytes((i * 7919 + 13) % 251 for i in range(5000))
wrong = []
for kind, endings in kinds.items():
    for end in endings:
        good = get('good.' + end)
        cases = {'good': good, 'missing': None, 'empty': b'', 'junk': junk, 'byte': good[:1], 'half': good[:len(good) // 2],
                 'most': good[:len(good) * 9 // 10], 'head': good[:40]}
        # The first half of the file, and noise in place of the rest.
        cases['noise'] = good[:len(good) // 2] + (junk * (len(good) // 5000 + 1))[:len(good) - len(good) // 2]
        for name, data in cases.items():
            file = name + '.' + end
            if name != 'good' and data is not None:
                put(file, data)
            r = subprocess.run([path('run'), root, kind, file], cwd=out, capture_output=True, timeout=30)
            said = (r.stdout + r.stderr).decode('utf-8', 'replace').strip().replace('\n', ' | ')
            if report:
                print(f'{end:4} {name:8} {r.returncode:4}  {said[:150]}')
            # Nothing in these files tells noise from sound or light, and a font keeps no
            # checksum that Vela reads. An instrument without a region is an empty one.
            if (name, end) in (('noise', 'wav'), ('noise', 'hdr'), ('noise', 'ttf')) or end == 'sfz' and name in ('empty', 'byte', 'half', 'head'):
                continue
            if name == 'good':
                ok = r.returncode == 0 and said.startswith('read')
            else:
                ok = r.returncode == 1 and (file in said or name == 'noise' or 'glTF' in said or kind == 'instrument')
            if not ok:
                wrong.append(f'{file}: exit {r.returncode}, {said[:200]!r}')
assert not wrong, '\n'.join(wrong)
print('casesdamaged ok')
