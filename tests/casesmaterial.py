"""A material with a value that no surface has is refused, and the message names the value.
The cases of "Scene3D material validator reports exact failing object and field" in Bloodshot's
src/host/tests/gpu_negative_tests.blood, and more of the ranges in src/verify/scene/
scene3d_material.blood. tests/casesmaterial.vel builds the materials."""
import os
import subprocess
import sys

os.chdir(sys.argv[1])
wrong = []


def tried(kind, *args):
    done = subprocess.run(['./run', '.', kind, *args], capture_output=True, text=True, timeout=20)
    return done.returncode, done.stdout + done.stderr


def good(kind, *args):
    status, said = tried(kind, *args)
    if status or 'one material: 1' not in said:
        wrong.append('%s %s is refused: %s' % (kind, ' '.join(args), said.strip()))


def bad(words, kind, *args):
    status, said = tried(kind, *args)
    if status == 0:
        wrong.append('%s %s is taken' % (kind, ' '.join(args)))
    elif not all(w.lower() in said.lower() for w in words):
        wrong.append('%s %s says "%s" without %s' % (kind, ' '.join(args), said.strip(), words))


# In upstream these are roughness 0.5, subsurface 0.04, and a leaf without an index.
good('wide', 'roughness', '0.5')
good('wide', 'subsurface', '0.04')
good('wide', 'diffuseTransmission', '0.4', 'ior', '1')
bad(['diffuseTransmission cannot combine'], 'wide', 'diffuseTransmission', '0.4', 'solid', '1.5')
bad(['roughness', '1.09'], 'wide', 'roughness', '1.09')
bad(['subsurface cannot combine with diffuseTransmission'], 'wide', 'subsurface', '0.04', 'diffuseTransmission', '0.3')
bad(['metallic', '1.5'], 'wide', 'metallic', '1.5')

names = ['metallic', 'roughness', 'ior', 'clearcoat', 'coatRoughness', 'coatIor']
for kind in ('wide', 'plain'):
    for name in names:
        index = name in ('ior', 'coatIor')
        good(kind, name, '1')
        good(kind, name, '1.5' if index else '0')
        for value in ('nan', 'inf', '-0.5', '0' if index else '1.09', '4.5'):
            bad([name], kind, name, value)
for kind in ('wide', 'plain'):
    good(kind, 'albedo', '0.5')
    for value in ('nan', 'inf', '-0.5'):
        bad(['albedo'], kind, 'albedo', value)

if wrong:
    print('%d cases fail:' % len(wrong))
    for line in wrong:
        print(' -', line)
    sys.exit(1)
print('all cases hold')
