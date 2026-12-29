"""The boxes of the movies of a project, after Bloodshot's canvas_film_tests.blood."""
import pathlib
import sys

folder = pathlib.Path(sys.argv[1]) / 'movies'
for name, tag in (('a.mp4', b'hvc1'), ('b.mp4', b'avc1'), ('c.mov', b'ap4h')):
    data = (folder / name).read_bytes()
    assert tag in data, (name, tag)
    if name == 'c.mov':
        continue
    # Players can start before the whole file arrives.
    moov, mdat, sync = data.find(b'moov'), data.find(b'mdat'), data.find(b'stss')
    assert 0 <= moov < mdat, (name, moov, mdat)
    assert sync >= 0 and 3 <= data[sync + 11] < 12, (name, data[sync:sync + 32])
    if name == 'a.mp4':
        config = data.find(b'hvcC')
        assert config >= 0 and data[config + 5] & 31 == 2, 'HEVC is not Main10'
print('the movies are as they should be')
