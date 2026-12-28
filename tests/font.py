"""Compare packages/font with Core Text: line widths, and pixels against Core Text's
glyph outlines and positions filled here by plain scanlines."""
import struct, sys
from math import ceil
from ctypes import CDLL, CFUNCTYPE, POINTER, Structure, byref, c_bool, c_char_p, c_double, c_int32, c_long, c_uint16, c_uint32, c_void_p

FW = "/System/Library/Frameworks/%s.framework/%s"
cf, ct, cg = (CDLL(FW % (n, n)) for n in ("CoreFoundation", "CoreText", "CoreGraphics"))
P, D, L = c_void_p, c_double, c_long


class Point(Structure):
    _fields_ = [("x", D), ("y", D)]


class Range(Structure):
    _fields_ = [("at", L), ("n", L)]


class Element(Structure):
    _fields_ = [("kind", c_int32), ("points", POINTER(Point))]


def fn(lib, name, result, *args):
    f = getattr(lib, name)
    f.restype, f.argtypes = result, args
    return f


string = fn(cf, "CFStringCreateWithCString", P, P, c_char_p, c_uint32)
dictionary = fn(cf, "CFDictionaryCreate", P, P, POINTER(P), POINTER(P), L, P, P)
number = fn(cf, "CFNumberCreate", P, P, L, P)
attributed = fn(cf, "CFAttributedStringCreate", P, P, P, P)
array_at = fn(cf, "CFArrayGetValueAtIndex", P, P, L)
array_len = fn(cf, "CFArrayGetCount", L, P)
file_url = fn(cf, "CFURLCreateFromFileSystemRepresentation", P, P, c_char_p, L, c_bool)
ui_font = fn(ct, "CTFontCreateUIFontForLanguage", P, c_uint32, D, P)
describe = fn(ct, "CTFontDescriptorCreateWithAttributes", P, P)
describe_more = fn(ct, "CTFontDescriptorCreateCopyWithAttributes", P, P, P)
description = fn(ct, "CTFontCopyFontDescriptor", P, P)
restyle = fn(ct, "CTFontCreateCopyWithAttributes", P, P, D, P, P)
from_descriptor = fn(ct, "CTFontCreateWithFontDescriptor", P, P, D, P)
from_file = fn(ct, "CTFontCreateWithGraphicsFont", P, P, D, P, P)
ascent = fn(ct, "CTFontGetAscent", D, P)
descent = fn(ct, "CTFontGetDescent", D, P)
make_line = fn(ct, "CTLineCreateWithAttributedString", P, P)
line_width = fn(ct, "CTLineGetTypographicBounds", D, P, P, P, P)
line_runs = fn(ct, "CTLineGetGlyphRuns", P, P)
run_count = fn(ct, "CTRunGetGlyphCount", L, P)
run_glyphs = fn(ct, "CTRunGetGlyphs", None, P, Range, POINTER(c_uint16))
run_points = fn(ct, "CTRunGetPositions", None, P, Range, POINTER(Point))
glyph_path = fn(ct, "CTFontCreatePathForGlyph", P, P, c_uint16, P)
provider = fn(cg, "CGDataProviderCreateWithURL", P, P)
graphics_font = fn(cg, "CGFontCreateWithDataProvider", P, P)
visit = CFUNCTYPE(None, P, POINTER(Element))
apply_path = fn(cg, "CGPathApply", None, P, P, visit)

key = lambda name: P.in_dll(ct, name)


def real(x):
    return number(None, 13, byref(D(x)))


def table(keys, values):
    n = len(keys)
    return dictionary(None, (P * n)(*keys), (P * n)(*values), n, byref(P.in_dll(cf, "kCFTypeDictionaryKeyCallBacks")),
                      byref(P.in_dll(cf, "kCFTypeDictionaryValueCallBacks")))


def attributes(**pairs):
    return table([key(k).value for k in pairs], list(pairs.values()))


def numbered(pairs):
    return table([number(None, 4, byref(c_long(k))) for k in pairs], [real(v) for v in pairs.values()])


def font(face, pt):
    """The system face is built the way upstream's metal_mac.m builds FACE_MEDIUM."""
    if face != "system":
        # A weight after an @ goes to the wght axis, whose number is its tag.
        path, _, weight = face.partition("@")
        url = file_url(None, path.encode(), len(path.encode()), False)
        style = None
        if weight:
            axes = numbered({0x77676874: float(weight)})
            style = describe(attributes(kCTFontVariationAttribute=axes))
        return from_file(graphics_font(provider(url)), pt, None, style)
    traits = attributes(kCTFontWeightTrait=real(0.23))
    medium = restyle(ui_font(2, pt, None), pt, None, describe(attributes(kCTFontTraitsAttribute=traits)))
    sized = describe_more(description(medium), attributes(kCTFontOpticalSizeAttribute=real(pt)))
    return from_descriptor(sized, pt, None)


def line(f, s):
    return make_line(attributed(None, string(None, s.encode(), 0x08000100), attributes(kCTFontAttributeName=f)))


def outline(f, glyph, chords=24):
    """Straight edges in points, y up."""
    edges, at, start = [], (0.0, 0.0), (0.0, 0.0)
    path = glyph_path(f, glyph, None)

    def step(_, element):
        nonlocal at, start
        e = element.contents
        p = [(e.points[i].x, e.points[i].y) for i in range((1, 1, 2, 3, 0)[e.kind])]
        assert e.kind != 3, "a TrueType outline has no cubic curves"
        if e.kind == 0:
            at = start = p[0]
        elif e.kind == 2:
            (x0, y0), (x1, y1), (x2, y2) = at, *p
            for i in range(1, chords + 1):
                t = i / chords
                a, b, c = (1 - t) ** 2, 2 * t * (1 - t), t * t
                to = (a * x0 + b * x1 + c * x2, a * y0 + b * y1 + c * y2)
                edges.append((at, to))
                at = to
        else:
            to = p[0] if p else start
            edges.append((at, to))
            at = to

    if path:
        apply_path(path, None, visit(step))
    return edges


def reference(f, s, w, h, x, y, pt, fine=128):
    """Coverage from 0 to 1 per pixel at two pixels per point. Each glyph is filled on
    its own from `fine` sample lines per row, with exact lengths along each line."""
    base = y + (pt * 16 / 13 + ascent(f) - descent(f)) / 2
    out = [0.0] * (w * h)
    runs = line_runs(line(f, s))
    for r in range(array_len(runs)):
        run = array_at(runs, r)
        n = run_count(run)
        glyphs, points = (c_uint16 * n)(), (Point * n)()
        run_glyphs(run, Range(0, 0), glyphs)
        run_points(run, Range(0, 0), points)
        for g, p in zip(glyphs, points):
            crossings = {}
            for (x0, y0), (x1, y1) in outline(f, g):
                x0, x1 = (2 * (x + p.x + v) for v in (x0, x1))
                y0, y1 = (2 * fine * (base - v) - 0.5 for v in (y0, y1))
                turn = 1 if y1 > y0 else -1
                if turn < 0:
                    x0, y0, x1, y1 = x1, y1, x0, y0
                for k in range(max(0, ceil(y0)), min(h * fine, ceil(y1))):
                    crossings.setdefault(k, []).append((x0 + (k - y0) * (x1 - x0) / (y1 - y0), turn))
            for k, cuts in crossings.items():
                wind, row = 0, k // fine * w
                for at, turn in sorted(cuts):
                    if wind == 0:
                        left = at
                    wind += turn
                    if wind == 0:
                        for c in range(max(0, int(left)), min(w, int(at) + 1)):
                            out[row + c] += max(0.0, min(at, c + 1) - max(left, c)) / fine
                assert wind == 0, "an outline is open"
    return [min(v, 1.0) for v in out]


real_of = lambda bits: struct.unpack("<d", struct.pack("<Q", int(bits)))[0]
stage = sys.argv[1]
drawn = measured = 0
for entry in open(stage + "/out.txt", encoding="utf-8"):
    kind, *rest = entry.rstrip("\n").split("\t")
    if kind == "width":
        face, pt, got, s = rest
        pt, got = real_of(pt), real_of(got)
        want = line_width(line(font(face, pt), s), None, None, None)
        print("width %-24s %6.1f pt %.9f %.9f" % (s, pt, got, want))
        # Core Text rounds the axis position its own way. The system face agrees at every
        # size here and New York can land one step of 1/16384 away.
        close = 1e-7 if face == "system" else 1e-4
        assert abs(got - want) < close * pt, "%r at %s pt is %s wide, Core Text says %s" % (s, pt, got, want)
        measured += 1
    if kind == "draw":
        name, face, w, h, x, y, pt, s = rest
        w, h, x, y, pt = int(w), int(h), real_of(x), real_of(y), real_of(pt)
        raw = open(stage + "/" + name, "rb").read()
        got = [v / 65535 for v in struct.unpack("<%dH" % (w * h), raw)]
        want = reference(font(face, pt), s, w, h, x, y, pt)
        errors = [abs(a - b) for a, b in zip(got, want)]
        ink = sum(want)
        print("draw %-14s %-40s ink %.2f %.2f worst %.4f mean %.6f" % (s, face, sum(got), ink, max(errors), sum(errors) / ink))
        assert ink > 100, "the reference drew nothing"
        assert max(errors) < 0.008, (s, "worst pixel", max(errors))
        assert abs(sum(got) - ink) < 0.002 * ink, (s, "ink", sum(got), ink)
        drawn += 1
assert (drawn, measured) == (14, 84), (drawn, measured)
