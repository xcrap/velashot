"""`velashot review` on small real projects, drawn and mixed by the real `velashot project`."""
import json
import os
import subprocess
import tempfile

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def project(path, start, length):
    with open(path, 'w') as f:
        json.dump({'version': 1, 'rate': '30', 'size': [320, 180], 'markers': {'cut': 20}, 'media': {'m': 'clip.mov'}, 'clips': [
            {'id': 'a', 'src': 'm', 'track': 0, 'at': 0, 'in': 0, 'duration': 20},
            {'id': 'b', 'src': 'm', 'track': 0, 'at': 20, 'in': start, 'duration': length}]}, f)


with tempfile.TemporaryDirectory() as home:
    # Two seconds of a test picture. The second one is three times as loud.
    loud = 'if(lt(t\\,1)\\,0.25\\,0.75)*sin(2*PI*1000*t)'
    clip = os.path.join(home, 'clip.mov')
    subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-y', '-f', 'lavfi', '-i', 'testsrc2=s=320x180:r=30:d=2', '-f', 'lavfi',
                    '-i', 'aevalsrc=' + loud + '|' + loud + ':s=48000:d=2', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-c:a', 'pcm_s16le', clip], check=True)
    old, new, sheet = (os.path.join(home, x) for x in ('old.json', 'new.json', 'sheet.png'))
    project(old, 40, 15)
    project(new, 36, 18)

    def review(*args, code=0):
        p = subprocess.run([os.path.join(root, 'velashot'), 'review', *args, '--out', sheet, '--json'], capture_output=True, text=True, timeout=300)
        assert p.returncode == code, (args, p.returncode, p.stdout, p.stderr)
        return json.loads(p.stdout) if code == 0 else p.stderr

    def peaks(frames):
        return [round(f['peak'], 1) if f else None for f in frames]

    # The sound jumps with the picture, exactly at the cut.
    seen = review(old, '--around', '@cut', '--span', '2')
    assert [f['index'] for f in seen['frames']] == [18, 19, 20, 21, 22] and seen['marker'] == '@cut', seen
    assert [f['peak'] > 0.5 for f in seen['frames']] == [False, False, True, True, True], peaks(seen['frames'])
    # An edit changes f20 to f37, and the first cut ends at f34.
    seen = review(old, '--compare', new, '--changes')
    assert seen['dirty'] == [[20, 38]] and seen['sampled'][0] == 20 and seen['sampled'][-1] == 37, seen
    assert [f is None for f in seen['frames']] == [n >= 35 for n in seen['sampled']], seen
    assert all(seen['compare']['frames']), seen
    # A project against the movie that it is cut from: the same until the cut.
    seen = review(old, '--compare', clip, '--around', '0.5s', '--span', '6', '--step', '3')
    mine, movie = peaks(seen['frames']), peaks(seen['compare']['frames'])
    assert seen['around'] == seen['compare']['around'] == 15 and mine[:4] == movie[:4] and mine[4] != movie[4], (mine, movie)
    assert os.path.getsize(sheet) > 10000
    # Chosen frames, whole and cropped.
    seen = review(old, '--compare', new, '--frames', '19,20')
    assert seen['sampled'] == [19, 20] and seen['sheet_size'] == [1036, 668] and seen['compare']['total_frames'] == 38, seen
    seen = review(old, '--frames', '20,21', '--crop', '0,0,160,60')
    assert [f['tile'] for f in seen['frames']] == [[4, 4, 160, 60], [168, 4, 160, 60]] and seen['crop'] == [0, 0, 160, 60], seen
    # A see-through star that stands still and moves by 4 pixels in the middle and at the end.
    # The layers are drawn, so --around with a step takes single frames from a preview.
    loop = os.path.join(home, 'loop.json')
    star = [['M', 50, 5], ['L', 97, 38], ['L', 79, 93], ['L', 21, 93], ['L', 3, 38], ['Z']]
    with open(loop, 'w') as f:
        json.dump({'version': 1, 'rate': '30', 'size': [320, 180], 'media': {'s': {'type': 'path', 'viewbox': [100, 100], 'commands': star, 'fill': '#F2B34C'}}, 'clips': [
            {'id': 'a', 'src': 's', 'track': 0, 'at': 0, 'in': 0, 'duration': 10, 'rect': [40, 20, 120, 120], 'opacity': 0.6},
            {'id': 'b', 'src': 's', 'track': 0, 'at': 10, 'in': 0, 'duration': 10, 'rect': [44, 20, 120, 120], 'opacity': 0.6}]}, f)
    steps = review(loop, '--seam')['transitions']
    assert [(t['kind'], t['from'], t['to']) for t in steps] == [('before', 18, 19), ('seam', 19, 0), ('after', 0, 1)], steps
    assert [t[part]['identical'] for t in steps for part in ('rgb', 'alpha')] == [True, True, False, False, True, True], steps
    # 60 percent of 255 at most, inside the two places of the star.
    left, top, right, bottom = steps[1]['alpha']['bbox']
    assert steps[1]['alpha']['max_delta'] == 153 and left >= 40 and top >= 20 and right <= 164 and bottom <= 140, steps[1]
    assert [f['index'] for f in review(loop, '--around', 'f10', '--span', '6', '--step', '3')['frames']] == [4, 7, 10, 13, 16]
    # What the project command refuses is told with its file and field.
    with open(new, 'w') as f:
        f.write('{"version":1}')
    said = review(new, '--around', 'f1', code=1)
    assert said.startswith('velashot: ' + new + ': '), said
print('review of projects ok')
