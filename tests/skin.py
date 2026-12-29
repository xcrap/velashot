"""Reads the GLB files of tests/skin.vel with Python's struct and json only.

Every file is played by the rules of glTF 2.0 and compared with the take that went in and with
the meshes of skin.pose. The rest ports character/mesh/skin_tests.blood.
"""

import json
import math
import struct
import sys
from pathlib import Path

NAMES = (
    "Hips Spine Chest Head LeftArm LeftForeArm LeftHand RightArm RightForeArm RightHand LeftUpLeg "
    "LeftLeg LeftFoot LeftToeBase RightUpLeg RightLeg RightFoot RightToeBase Root LeftClavicle RightClavicle Box"
).split()
WIDTH = {"SCALAR": 1, "VEC3": 3, "VEC4": 4, "MAT4": 16}
KIND = {5121: "B", 5123: "H", 5125: "I", 5126: "f"}
FRAMES = 4
stage = Path(sys.argv[1])


def words(name, kind="d"):
    data = (stage / name).read_bytes()
    return struct.unpack("<%d%s" % (len(data) // 8, kind), data)


def load(name):
    data = (stage / name).read_bytes()
    magic, version, length, size, tag = struct.unpack_from("<IIIII", data)
    assert (magic, version, length, tag) == (0x46546C67, 2, len(data), 0x4E4F534A)
    assert size % 4 == 0
    doc = json.loads(data[20 : 20 + size])
    count, tag = struct.unpack_from("<II", data, 20 + size)
    assert tag == 0x004E4942 and count % 4 == 0 and 28 + size + count == length
    assert doc["buffers"] == [{"byteLength": count}] and doc["asset"]["version"] == "2.0"
    return doc, data[28 + size :]


def read(glb, index):
    """The rows of an accessor, with its bounds checked."""
    doc, blob = glb
    a = doc["accessors"][index]
    v = doc["bufferViews"][a["bufferView"]]
    n, kind = WIDTH[a["type"]], KIND[a["componentType"]]
    assert v["byteOffset"] % 4 == 0 and v["byteOffset"] + v["byteLength"] <= len(blob)
    assert v["byteLength"] == a["count"] * n * struct.calcsize(kind)
    flat = struct.unpack_from("<%d%s" % (a["count"] * n, kind), blob, v["byteOffset"])
    rows = [flat[i : i + n] for i in range(0, len(flat), n)]
    if "min" in a:
        for c in range(n):
            single = lambda x: struct.unpack("<f", struct.pack("<f", x))[0]
            assert single(a["min"][c]) == min(r[c] for r in rows)
            assert single(a["max"][c]) == max(r[c] for r in rows)
    return rows


def matrix(q, t):
    x, y, z, w = q
    return (
        (1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y), t[0]),
        (2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x), t[1]),
        (2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y), t[2]),
    )


def times(a, b):
    b = b + ((0, 0, 0, 1),)
    return tuple(tuple(sum(a[r][k] * b[k][c] for k in range(4)) for c in range(4)) for r in range(3))


def play(name):
    """Plays a file. Gives its parts and the largest errors of points and normals."""
    glb = load(name + ".glb")
    doc = glb[0]
    mesh = doc["meshes"][0]
    assert len(doc["meshes"]) == 1 and mesh["name"] == "Kite_Skin"
    prim = mesh["primitives"][0]
    at = prim["attributes"]
    assert sorted(at) == ["COLOR_0", "JOINTS_0", "NORMAL", "POSITION", "WEIGHTS_0"]
    points, normals, colors, joints, weights = (
        read(glb, at[k]) for k in ("POSITION", "NORMAL", "COLOR_0", "JOINTS_0", "WEIGHTS_0")
    )
    corners = [r[0] for r in read(glb, prim["indices"])]
    assert max(corners) < len(points) and len(corners) % 3 == 0
    assert all(c[3] == 1 and 0 <= min(c) and max(c) <= 1 for c in colors)
    skin = doc["skins"][0]
    bones = skin["joints"]
    assert bones == list(range(len(bones))) and skin["skeleton"] == 18
    nodes = doc["nodes"]
    assert len(nodes) == len(bones) + 1 and nodes[-1] == {"name": "Kite_Skin", "mesh": 0, "skin": 0}
    body = min(len(bones), 22) if len(bones) != 51 else 21
    assert [n["name"] for n in nodes[:body]] == NAMES[:body]
    for j, w in zip(joints, weights):
        assert max(j) < len(bones) and abs(sum(w) - 1) <= 1e-6

    inverse = read(glb, skin["inverseBindMatrices"])
    inverse = [tuple(tuple(m[4 * c + r] for c in range(4)) for r in range(3)) for m in inverse]
    anim = doc["animations"][0]
    assert len(anim["channels"]) == 2 * len(bones)
    tracks = {}
    for ch in anim["channels"]:
        s = anim["samplers"][ch["sampler"]]
        assert s["interpolation"] == "LINEAR"
        clock = [r[0] for r in read(glb, s["input"])]
        assert len(clock) == FRAMES and all(abs(t - f / 30) <= 1e-7 for f, t in enumerate(clock))
        tracks[ch["target"]["node"], ch["target"]["path"]] = read(glb, s["output"])
    for b in bones:
        turns = tracks[b, "rotation"]
        assert all(abs(math.hypot(*q) - 1) < 1e-6 for q in turns)
        assert all(sum(x * y for x, y in zip(a, c)) >= 0 for a, c in zip(turns, turns[1:]))

    p, g, posed = words(name + ".points"), words(name + ".turns"), words(name + ".posed")
    n = len(points)
    assert len(posed) == FRAMES * 6 * n
    worst = [0.0, 0.0]
    for f in range(FRAMES):
        world = {}

        def visit(i, up):
            own = matrix(tracks[i, "rotation"][f], tracks[i, "translation"][f])
            world[i] = times(up, own) if up else own
            for c in nodes[i].get("children", []):
                visit(c, world[i])

        for i in doc["scenes"][0]["nodes"]:
            if i in bones:
                visit(i, None)
        assert len(world) == len(bones)
        # The bones of the rig are where the take had them.
        for j in range(body):
            k = f * 22 + j
            want = matrix(g[4 * k : 4 * k + 4], p[3 * k : 3 * k + 3])
            for r in range(3):
                assert abs(world[j][r][3] - want[r][3]) <= 1e-4
                assert all(abs(world[j][r][c] - want[r][c]) <= 1e-5 for c in range(3))
        moves = [times(world[b], inverse[b]) for b in bones]
        base = f * 6 * n
        for v in range(n):
            x, y, z = points[v]
            a, b, c = normals[v]
            q, m = [0.0] * 3, [0.0] * 3
            for j, w in zip(joints[v], weights[v]):
                if w:
                    for r, row in enumerate(moves[j]):
                        q[r] += w * (row[0] * x + row[1] * y + row[2] * z + row[3])
                        m[r] += w * (row[0] * a + row[1] * b + row[2] * c)
            size = math.hypot(*m)
            i, k = base + 3 * v, base + 3 * (n + v)
            worst[0] = max(worst[0], math.dist(q, posed[i : i + 3]))
            worst[1] = max(worst[1], math.dist([t / size for t in m], posed[k : k + 3]))
    assert worst[0] <= 2e-6 and worst[1] <= 2e-6, (name, worst)
    print("%s: %d vertices, %d bones, points within %.1e m, normals within %.1e" % (name, n, len(bones), *worst))
    return doc, points, joints, weights, corners, inverse


def carry():
    doc, points, joints, weights, corners, inverse = play("carry")
    bind = [[-inverse[j][r][3] for r in range(3)] for j in range(22)]
    # Bone lengths of the rig: each rest place is its parent's plus the node's own.
    parent = {c: i for i, n in enumerate(doc["nodes"]) for c in n.get("children", [])}
    for j in range(22):
        up = bind[parent[j]] if j in parent else [0, 0, 0]
        own = doc["nodes"][j]["translation"]
        assert all(abs(bind[j][r] - up[r] - own[r]) <= 1e-5 for r in range(3))
        assert all(abs(inverse[j][r][c] - (r == c)) <= 1e-6 for r in range(3) for c in range(3))
    blended = [p[1] for p, w in zip(points, weights) if w[1] > 0]
    assert blended and max(blended) < 1.30
    assert len(corners) // 3 < 22000
    material = doc["materials"][0]
    assert material["name"] == "Kite / kraft"
    assert material["pbrMetallicRoughness"]["metallicFactor"] == 0.08
    anim = doc["animations"][0]
    assert anim["name"] == "Carry_Test"
    assert anim["extras"] == {
        "fps": 30,
        "contacts": {"left": [[0, 2]], "right": [[3, 4]], "grip": [[0, 4]]},
        "spec": {
            "name": "Carry_Test", "mass_kg": 7.5, "box_size": [0.55, 0.42, 0.38], "scale": 1, "fatigue": 0.35,
            "distance": 2.5, "tempo": 1, "exaggeration": 1, "anticipation": 1,
        },
    }

    # The cargo is rigid and keeps its own size on a smaller body.
    _, small, joints2, weights2, _, inverse2 = play("small")
    box = [[p[r] - bind[21][r] for r in range(3)] for p, j in zip(points, joints) if j[0] == 21]
    assert len(box) > 400 and all(abs(w[0] - 1) <= 1e-6 for j, w in zip(joints, weights) if j[0] == 21)
    for r, size in enumerate((0.55, 0.42, 0.38)):
        assert abs(max(b[r] for b in box) - min(b[r] for b in box) - size) < 0.003
    assert abs(min(b[1] for b in box) + 0.21) < 1e-5
    box2 = [[p[r] + inverse2[21][r][3] for r in range(3)] for p, j in zip(small, joints2) if j[0] == 21]
    assert len(box) == len(box2)
    assert all(math.dist(a, b) <= 1e-6 for a, b in zip(box, box2))
    reach = [max(abs(x) for p, j in zip(q, k) if j[0] != 21 for x in p) for q, k in ((points, joints), (small, joints2))]
    assert abs(reach[0] / reach[1] - 1 / 0.85) < 1e-4


def captures():
    doc = play("capture")[0]
    assert len(doc["skins"][0]["joints"]) == 21
    anim = doc["animations"][0]
    assert anim["name"] == "Capture"
    assert anim["extras"]["contacts"] == {"left_pad": [[1, 3]]}
    assert anim["extras"]["spec"] == {"name": "Capture", "scale": 1, "mode": "direct", "retargeted": True}
    doc = play("mannequin")[0]
    assert [n["name"] for n in doc["nodes"][21:27]] == [
        "LeftHand" + d + str(i) for d in ("Thumb", "Index") for i in (1, 2, 3)
    ]
    assert doc["materials"][0]["name"] == "Mannequin / matte"
    extras = doc["animations"][0]["extras"]
    assert extras["contacts"] == {"left_pad": [], "right_pad": [[0, 1]]}
    assert extras["spec"] == {"name": "Capture", "scale": 1, "mode": "direct", "skin": "mannequin", "fingers": True}


def floats():
    """Rounds to 32 bits like C does: to nearest, and ties to even."""
    data = words("floats", "Q")
    ties = 0
    for bits, got in zip(data[::2], data[1::2]):
        x = struct.unpack("<d", struct.pack("<Q", bits))[0]
        try:
            want = struct.unpack("<I", struct.pack("<f", x))[0]
        except OverflowError:
            want = 0xFF800000 if x < 0 else 0x7F800000
        assert got == want, (x, hex(got), hex(want))
        near = struct.unpack("<f", struct.pack("<I", want))[0]
        ties += (bits & 0x1FFFFFFF) == 0x10000000 and 896 < (bits >> 52 & 0x7FF) < 1150 and near != x
    assert ties > 500, ties
    print("%d floats, %d of them ties" % (len(data) // 2, ties))


floats()
carry()
captures()
