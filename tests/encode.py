"""Check the movies of tests/encode.vel with ffprobe and ffmpeg, when installed."""
import json
import os
import shutil
import subprocess
import sys

stage = sys.argv[1]
if 'skipped' in open(os.path.join(stage, 'out.txt')).read():
    sys.exit(0)
if not shutil.which('ffprobe') or not shutil.which('ffmpeg'):
    print('skipped: ffmpeg is not installed')
    sys.exit(0)

W, H = 160, 96
want = {
    'h264.mp4': ('h264', 'yuv420p', 24, 'aac'),
    'rate.mp4': ('h264', 'yuv420p', 48, 'aac'),
    'hevc.mp4': ('hevc', 'yuv420p10le', 24, 'aac'),
    'prores422.mov': ('prores', 'yuv422p10le', 24, 'pcm_s24le'),
    'prores4444.mov': ('prores', 'yuva444p12le', 24, 'pcm_s24le'),
    'silent.mp4': ('h264', 'yuv420p', 30, None),
}


def code(x):
    return 255 * (12.92 * x if x <= 0.0031308 else 1.055 * x ** (1 / 2.4) - 0.055)


for name, (codec, pixels, fps, sound) in want.items():
    path = os.path.join(stage, name)
    info = json.loads(subprocess.check_output(
        ['ffprobe', '-v', 'error', '-count_frames', '-show_streams', '-of', 'json', path]))['streams']
    video = [s for s in info if s['codec_type'] == 'video'][0]
    audio = [s for s in info if s['codec_type'] == 'audio']
    got = (video['codec_name'], video['pix_fmt'], video['r_frame_rate'], int(video['nb_read_frames']))
    assert got == (codec, pixels, '%d/1' % fps, 24), (name, got)
    assert abs(float(video['duration']) - 24 / fps) < 1e-6, (name, video['duration'])
    for key in ('color_space', 'color_transfer', 'color_primaries'):
        assert video[key] == 'bt709', (name, key, video.get(key))
    assert video['color_range'] == 'tv', name
    assert [s['codec_name'] for s in audio] == ([sound] if sound else []), (name, audio)
    if sound:
        assert abs(float(audio[0]['duration']) - 24 / fps) < 0.03, (name, audio[0]['duration'])
    raw = subprocess.check_output([
        'ffmpeg', '-v', 'error', '-i', path, '-vf',
        'scale=in_color_matrix=bt709:in_range=tv:flags=accurate_rnd+full_chroma_int+full_chroma_inp',
        '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'])
    assert len(raw) == 24 * W * H * 3, name
    total = 0
    for f in (0, 11, 23):
        at = f * W * H * 3
        # The middle of the white square, and the picture away from it.
        spot = at + (48 * W + f * 4 + 8) * 3
        assert min(raw[spot:spot + 3]) > 240, (name, f, list(raw[spot:spot + 3]))
        count = error = 0
        for y in range(0, 36, 5):
            for x in range(0, W, 7):
                i = at + (y * W + x) * 3
                for k, light in enumerate((x / 159, y / 95, 0.25)):
                    error += abs(raw[i + k] - code(light))
                    count += 1
        total = max(total, error / count)
    limit = 1.0 if codec == 'prores' else 3.0
    assert total < limit, (name, total)
    print(name, 'mean error %.2f' % total)
    if sound:
        wave = subprocess.check_output(['ffmpeg', '-v', 'error', '-i', path, '-f', 'f32le', '-ac', '2', '-'])
        import array
        s = array.array('f', wave)
        left = s[8000:20000:2]
        power = sum(v * v for v in left) / len(left)
        assert abs(power - 0.03125) < 0.002, (name, power)
