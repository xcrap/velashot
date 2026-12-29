"""Options that cannot work must say so, end with a status above 0 and leave no file.
tests/casesoptions.vel is the film: 8 frames, 10 a second, no sound."""
import os
import subprocess
import sys

stage = sys.argv[1]
os.chdir(stage)
made = ['o.png', 'o.mp4', 'o.gif', 'o.wav', 'o.glb']
wrong = []


def film(*args):
    for name in made:
        if os.path.exists(name):
            os.remove(name)
    r = subprocess.run(['./run', *args], capture_output=True, text=True, timeout=20)
    left = [name for name in made if os.path.exists(name)]
    return r.returncode, (r.stdout + r.stderr).strip(), left


def refused(words, *args):
    code, said, left = film(*args)
    if code == 0 or code > 2 or left or words.lower() not in said.lower():
        wrong.append(f'{" ".join(repr(a) for a in args)}: status {code}, files {left}, {said[:160]!r} lacks {words!r}')


still = ['--still', 'o.png']
movie = ['--render', 'o.mp4', '--size', '64x64']
for text in ('99s', 'f99', 'f8'):
    refused('past the last frame', *still, '--at', text)
refused('expected a number', *still, '--at', 'abc')
refused('negative', *still, '--at', '-5')
for text in ('100x101', '0x0', '20000x20000'):
    refused('--size', *still, '--size', text)
refused('--size', *still, '--size', '100')
refused('--shutter-deg', *still, '--shutter-deg', '361')
refused('--shutter-kernel', *still, '--shutter-kernel', 'cube')
refused('--samples', *still, '--samples', '0')
refused('--samples', *still, '--samples', '65')
refused('--jobs', *still, '--jobs', '0')
refused('level', *still, '--set', 'level=1.5')
refused('expected a number', *still, '--set', 'level=nan')
refused('unknown parameter', *still, '--set', 'nope=1')
refused('name=value', *still, '--set', 'level')
refused('cannot read params JSON', *still, '--params-json', 'missing.json')
refused('--scale', '--crop', '0,0,20,20@0ms', '--out', 'o.png', '--scale', '5')
refused('--crop', '--crop', '0,0,0,20@0ms', '--out', 'o.png')
refused('--crop needs --out', '--crop', '0,0,20,20@0ms')
refused('--from and --to', *movie, '--from', 'f5', '--to', 'f5')
refused('--from and --to', *movie, '--from', 'f6', '--to', 'f2')
refused('unknown beat', *movie, '--beat', 'Nope')
refused('--chunk', *movie, '--chunk', '3/2')
refused('--chunk', *movie, '--chunk', '0/2')
refused('--backend', *movie, '--backend', 'tape')
refused('unknown format', *movie, '--format', 'tape')
refused('unknown preset', *movie, '--preset', 'tape')
refused('--crf', *movie, '--crf', '52')
refused('--film-grain', *movie, '--film-grain', '99')
refused('keep alpha', *movie, '--transparent')
refused('GIF', '--render', 'o.gif', '--audio-copy', 'nothing.mov')
refused('nothing.mov', *movie, '--audio-copy', 'nothing.mov')
refused('no sound', '--audio-out', 'o.wav')
refused('--pick-dist requires --pick', '--pick-dist', '3')
refused('unknown option', *still, '--nope')
refused('ends in', '--render', 'o.tape')
# Upstream refuses it before the first frame. x264 cannot do it.
refused('print requires --crf in 1..=51', *movie, '--preset', 'print', '--crf', '0')
# An empty word, as from a variable of a script that has no value, does not end the options.
empty = 'an empty word is no option'
refused(empty, *still, '', '--size', '32x33')
refused(empty, '--set', 'level=1', '', '--lint')
refused(empty, '', '--lint')
refused(empty, '')
# An option that needs a value, without one.
for name in ('--render', '--still', '--stills', '--audio-out', '--set', '--at', '--strip'):
    refused(name + ' needs a value', name)
    refused(name + ' needs a value', name, '')
    refused(name + ' needs a value', name, '', '--lint')
refused('--resume needs', '--resume')
# Options that make nothing.
refused('nothing to make', '--set', 'level=1')
refused('nothing to make', '--size', '64x64')
refused('--out names the picture of --crop', '--out', 'o.png')
# Without a fault the same film draws.
code, said, left = film(*still, '--size', '64x64')
if code != 0 or left != ['o.png']:
    wrong.append(f'a good still: status {code}, files {left}, {said[:160]!r}')
assert not wrong, '\n'.join(wrong)
print('casesoptions ok')
