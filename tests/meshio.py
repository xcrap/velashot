"""Read the files of tests/meshio.vel again with nothing but the standard library."""

import json
import math
import struct
import sys
import zipfile
import zlib
from xml.etree import ElementTree
from pathlib import Path

STAGE = Path(sys.argv[1])
SIZES = {5121: 1, 5123: 2, 5125: 4, 5126: 4}
CODES = {5121: "B", 5123: "H", 5125: "I", 5126: "f"}
WIDTHS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


def png(data):
    """Width, height and RGBA rows of an 8-bit PNG."""
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    at, packed, head = 8, b"", None
    while at < len(data):
        size, kind = struct.unpack(">I4s", data[at : at + 8])
        body = data[at + 8 : at + 8 + size]
        assert struct.unpack(">I", data[at + 8 + size : at + 12 + size])[0] == zlib.crc32(kind + body)
        if kind == b"IHDR":
            head = struct.unpack(">IIBBBBB", body)
        if kind == b"IDAT":
            packed += body
        at += 12 + size
    assert kind == b"IEND"
    width, height, depth, colour = head[:4]
    assert depth == 8 and colour in (2, 6) and head[4:] == (0, 0, 0)
    step = 4 if colour == 6 else 3
    raw = zlib.decompress(packed)
    assert len(raw) == height * (1 + width * step)
    above, out = bytearray(width * step), []
    for y in range(height):
        row = bytearray(raw[y * (1 + width * step) + 1 : (y + 1) * (1 + width * step)])
        rule = raw[y * (1 + width * step)]
        for i in range(len(row)):
            left = row[i - step] if i >= step else 0
            corner = above[i - step] if i >= step else 0
            guess = left + above[i] - corner
            near = min((left, above[i], corner), key=lambda v: abs(guess - v))
            row[i] = (row[i] + [0, left, above[i], (left + above[i]) // 2, near][rule]) & 255
        above = row
        out += [tuple(row[i : i + step]) + (() if step == 4 else (255,)) for i in range(0, len(row), step)]
    return width, height, out


def glb(name):
    """The document of a .glb file, its accessors as lists and its pictures."""
    data = (STAGE / name).read_bytes()
    magic, version, size = struct.unpack("<III", data[:12])
    assert (magic, version, size) == (0x46546C67, 2, len(data)), name
    at, chunks = 12, []
    while at < len(data):
        size, kind = struct.unpack("<II", data[at : at + 8])
        assert size % 4 == 0 and at + 8 + size <= len(data)
        chunks.append((kind, data[at + 8 : at + 8 + size]))
        at += 8 + size
    assert chunks[0][0] == 0x4E4F534A
    doc = json.loads(chunks[0][1].decode("utf-8"))
    assert doc["asset"]["version"] == "2.0"
    if len(chunks) == 1:
        return doc, [], []
    assert len(chunks) == 2 and chunks[1][0] == 0x004E4942
    data = chunks[1][1]
    assert 0 <= len(data) - doc["buffers"][0]["byteLength"] <= 3
    views = doc["bufferViews"]
    for view in views:
        assert view["buffer"] == 0 and view.get("byteOffset", 0) + view["byteLength"] <= len(data)
        assert view.get("byteOffset", 0) % 4 == 0
    streams = []
    for a in doc["accessors"]:
        view, width = views[a["bufferView"]], WIDTHS[a["type"]]
        size = SIZES[a["componentType"]] * width
        step = view.get("byteStride", size)
        start = a.get("byteOffset", 0)
        assert start + step * (a["count"] - 1) + size <= view["byteLength"]
        rows = [struct.unpack_from("<" + CODES[a["componentType"]] * width, data, view.get("byteOffset", 0) + start + step * i) for i in range(a["count"])]
        if "min" in a:
            assert [min(c) for c in zip(*rows)] == [struct.unpack("f", struct.pack("f", v))[0] for v in a["min"]]
            assert [max(c) for c in zip(*rows)] == [struct.unpack("f", struct.pack("f", v))[0] for v in a["max"]]
        streams.append(rows)
    pictures = []
    for image in doc.get("images", []):
        view = views[image["bufferView"]]
        body = data[view.get("byteOffset", 0) :][: view["byteLength"]]
        pictures.append(png(body) if image["mimeType"] == "image/png" else body)
    for m in doc["meshes"]:
        for part in m["primitives"]:
            at = part["attributes"]
            points, order = streams[at["POSITION"]], [row[0] for row in streams[part["indices"]]]
            assert "min" in doc["accessors"][at["POSITION"]] or name == "quad.glb"
            assert len(order) % 3 == 0 and max(order) < len(points)
            for normal in streams[at["NORMAL"]]:
                assert abs(math.hypot(*normal) - 1) < 1e-5
            assert len(streams[at["TEXCOORD_0"]]) == len(points)
            assert part["material"] < len(doc["materials"])
    for node in doc["nodes"]:
        assert node["mesh"] < len(doc["meshes"])
    for texture in doc.get("textures", []):
        assert texture["source"] < len(pictures) and texture.get("sampler", 0) < len(doc.get("samplers", [0]))
    named = set()
    for material in doc["materials"]:
        named |= set(material.get("extensions", {}))
    assert named == set(doc.get("extensionsUsed", []))
    return doc, streams, pictures


def picture(doc, pictures, reference):
    return pictures[doc["textures"][reference["index"]]["source"]]


def volume(points, order):
    total = 0
    for i in range(0, len(order), 3):
        a, b, c = (points[k] for k in order[i : i + 3])
        total += a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0])
    return total / 6


def scene():
    doc, streams, pictures = glb("scene.glb")
    assert len(doc["nodes"]) == 4 and len(doc["meshes"]) == 3 and len(doc["materials"]) == 3
    assert len(doc["textures"]) == 3 and len(doc["scenes"][0]["nodes"]) == 4
    slab = doc["meshes"][1]["primitives"][0]
    order = [row[0] for row in streams[slab["indices"]]]
    points = streams[slab["attributes"]["POSITION"]]
    assert len(order) == 36 and abs(volume(points, order) - 0.4 * 0.6 * 0.2) < 1e-7
    first = doc["materials"][0]
    assert first["normalTexture"]["scale"] == 0.75
    assert picture(doc, pictures, first["pbrMetallicRoughness"]["baseColorTexture"]) == (
        2, 2, [(200, 40, 20, 255), (50, 180, 90, 255), (30, 70, 220, 255), (240, 240, 10, 255)])
    width, height, rough = picture(doc, pictures, first["pbrMetallicRoughness"]["metallicRoughnessTexture"])
    assert [p[1] for p in rough] == [128, 255, 64, 192] and all(p[0] == p[2] == 255 for p in rough)
    # The slopes 0x8000 are flat, so the normal points straight up.
    width, height, bumps = picture(doc, pictures, first["normalTexture"])
    assert max(abs(a - b) for a, b in zip(bumps[0], (128, 128, 255, 255))) <= 1
    texture = doc["textures"][first["pbrMetallicRoughness"]["baseColorTexture"]["index"]]
    assert doc["samplers"][texture["sampler"]] == {"wrapS": 10497, "wrapT": 33071}
    glow, clear = doc["materials"][1], doc["materials"][2]
    strength = glow["extensions"]["KHR_materials_emissive_strength"]["emissiveStrength"]
    assert [v * strength for v in glow["emissiveFactor"]] == [4, 2, 1]
    body = clear["extensions"]["KHR_materials_volume"]
    sigma = [-math.log(c) / body["attenuationDistance"] for c in body["attenuationColor"]]
    assert max(abs(a - b) for a, b in zip(sigma, (0.5, 1, 2))) < 1e-6
    turn = doc["nodes"][0]["matrix"]
    assert turn[12:] == [1.25, -0.5, 0.75, 1] and abs(turn[0] - math.cos(0.35)) < 1e-7


def flips():
    doc, streams, pictures = glb("flips.glb")
    looks = doc["materials"]
    assert len(looks) == 7 and len(pictures) == 6
    normal = [picture(doc, pictures, m["normalTexture"])[2] if "normalTexture" in m else None for m in looks]
    coat = [picture(doc, pictures, m["extensions"]["KHR_materials_clearcoat"]["clearcoatNormalTexture"])[2]
            if "clearcoatNormalTexture" in m.get("extensions", {}).get("KHR_materials_clearcoat", {}) else None for m in looks]
    assert normal[0][0][:3] == (120, 200, 240) and normal[0][1][1] == 30
    assert normal[1][0][:3] == (120, 55, 240) and normal[1][1][1] == 225
    assert coat[0][0][:3] == (0x60, 0xC8, 0xF0) and coat[1][0][:3] == (0x60, 255 - 0xC8, 0xF0)
    assert normal[2][0][0] == normal[3][0][0] and normal[2][0][2] == normal[3][0][2]
    assert normal[2][0][1] + normal[3][0][1] == 255 and coat[3] == normal[3]


def packed():
    doc, streams, pictures = glb("packed.glb")
    look = doc["materials"][0]
    width, height, both = picture(doc, pictures, look["pbrMetallicRoughness"]["metallicRoughnessTexture"])
    mix = lambda a, b: (a * b + 127) // 255
    assert both == [(255, mix(100, 128), 50, 255), (255, mix(200, 128), 50, 255)]
    width, height, glow = picture(doc, pictures, look["emissiveTexture"])
    assert abs(glow[0][0] - 188) <= 1 and abs(glow[0][1] - 246) <= 1 and glow[0][2] == 0 and glow[0][3] == 255
    assert abs(glow[1][3] - 128) <= 1
    doc, streams, pictures = glb("tall.glb")
    both = picture(doc, pictures, doc["materials"][0]["pbrMetallicRoughness"]["metallicRoughnessTexture"])
    assert both == (2, 3, [(0, i * 32, 16 + i * 32, 255) for i in range(6)])


def rest():
    doc, streams, pictures = glb("empty.glb")
    assert "buffers" not in doc and "nodes" not in doc
    doc, streams, pictures = glb("names.glb")
    assert [n["name"] for n in doc["nodes"]] == ["oak_042", "oak_043", "part_2", 'oak "north"\\01\t\n\x01 chêne_木']
    doc, streams, pictures = glb("painted.glb")
    paint = streams[doc["meshes"][0]["primitives"][0]["attributes"]["COLOR_0"]]
    assert paint[1:] == [(0.25, 0.5, 0.75), (0, 1, 0.125), (1, 0, 0)]
    first, a, before = glb("quad.glb")
    second, b, after = glb("quad2.glb")
    assert len(after) == 4 and sorted(map(repr, before)) == sorted(map(repr, after))
    assert a[:3] == [[tuple(row) for row in rows] for rows in b[:3]]


def solid(corners, volume, box):
    """Check a list of triangles, each three points, for a closed surface."""
    points = sorted({p for t in corners for p in t})
    assert len(points) == 8 and len(corners) == 12
    edges = {}
    for t in corners:
        for k in range(3):
            edge = (t[k], t[(k + 1) % 3])
            edges[edge] = edges.get(edge, 0) + 1
    assert all(n == 1 and edges.get((b, a)) == 1 for (a, b), n in edges.items())
    total = 0
    for a, b, c in corners:
        total += a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0])
    assert abs(total / 6 / volume - 1) < 1e-6
    size = [min(p[k] for p in points) for k in range(3)] + [max(p[k] for p in points) for k in range(3)]
    assert max(abs(a - b) for a, b in zip(size, box)) < 1e-3, size


def prints():
    data = (STAGE / "cube.stl").read_bytes()
    assert not data.startswith(b"solid") and struct.unpack("<I", data[80:84])[0] == 12 and len(data) == 684
    corners = []
    for t in range(12):
        row = struct.unpack("<12fH", data[84 + t * 50 : 134 + t * 50])
        a, b, c = row[3:6], row[6:9], row[9:12]
        corners.append((a, b, c))
        u, v = [q - p for p, q in zip(a, b)], [q - p for p, q in zip(a, c)]
        n = (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])
        assert max(abs(x / math.hypot(*n) - y) for x, y in zip(n, row)) < 1e-6 and row[12] == 0
    solid(corners, 1.25e8, (-250, -400, 0, 250, 100, 500))

    rows = [line.split() for line in (STAGE / "cube.obj").read_text().splitlines()]
    points = [tuple(map(float, r[1:])) for r in rows if r[0] == "v"]
    normals = [tuple(map(float, r[1:])) for r in rows if r[0] == "vn"]
    faces = [[tuple(int(n) - 1 for n in c.split("/")) for c in r[1:]] for r in rows if r[0] == "f"]
    solid([tuple(points[c[0]] for c in f) for f in faces], 1e9, (0, -1000, 0, 1000, 0, 1000))
    assert all(math.hypot(*n) == 1 for n in normals) and max(c[2] for f in faces for c in f) == 5

    for name, unit, side in (("cube", "millimeter", 1000), ("meter", "meter", 1), ("inch", "inch", 1 / 0.0254)):
        with zipfile.ZipFile(STAGE / (name + ".3mf")) as pack:
            assert pack.testzip() is None
            assert pack.namelist() == ["[Content_Types].xml", "_rels/.rels", "3D/3dmodel.model"]
            assert all(i.date_time == (1980, 1, 1, 0, 0, 0) for i in pack.infolist())
            types, relations, model = (ElementTree.fromstring(pack.read(n)) for n in pack.namelist())
        assert relations[0].get("Target") == "/3D/3dmodel.model"
        assert "application/vnd.ms-package.3dmanufacturing-3dmodel+xml" in {t.get("ContentType") for t in types}
        space = "{http://schemas.microsoft.com/3dmanufacturing/core/2015/02}"
        assert model.tag == space + "model" and model.get("unit") == unit
        points = [tuple(float(v.get(k)) for k in "xyz") for v in model.iter(space + "vertex")]
        faces = [[int(t.get(k)) for k in ("v1", "v2", "v3")] for t in model.iter(space + "triangle")]
        assert [i.get("objectid") for i in model.iter(space + "item")] == ["1"]
        solid([tuple(points[i] for i in f) for f in faces], side ** 3, (0, -side, 0, side, 0, side))


scene()
flips()
packed()
rest()
prints()
