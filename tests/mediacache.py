"""Check the names and the files of tests/mediacache.vel with Python."""
import hashlib
import os
import struct
import sys

stage = sys.argv[1]
out = open(os.path.join(stage, 'out.txt')).read().split('\n')


def text(s):
    return struct.pack('<Q', len(s)) + s


head = b'bmas-k' + struct.pack('<H', 2)
key = (head + struct.pack('<I', 1) + text(b'salt') + b'\1' + text(b'coarse') + b'\2' + struct.pack('<Q', 7)
       + b'\3' + struct.pack('<d', 0.5) + b'\4' + text(b'xy'))
assert out[0] == hashlib.sha256(key).hexdigest(), out[0]
key = head + struct.pack('<I', 1) + text(b'grain') + b'\5' + struct.pack('<Q', 8) + hashlib.sha256(b'grain=12').digest()
assert out[1] == hashlib.sha256(key).hexdigest(), out[1]

data = open(os.path.join(stage, 'cache/deep/left.bmas'), 'rb').read()
body = b'hello-bmas-v1'
want = b'BMAS' + struct.pack('<HHIIIIQ', 2, 5, 0, 0, 0, 0, len(body)) + hashlib.sha256(body).digest() + body
assert data == want
assert not [f for f in os.listdir(os.path.join(stage, 'cache/deep')) if 'velashot-' in f]
print('names and files agree with Python')
