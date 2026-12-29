"""Compare packages/font with Core Text: line widths, and pixels against Core Text's
glyph outlines and positions filled here by plain scanlines."""
import struct, sys
from math import ceil
from unicodedata import bidirectional
from ctypes import CDLL, CFUNCTYPE, POINTER, Structure, byref, c_bool, c_char_p, c_double, c_int8, c_int32, c_long, c_size_t, c_uint8, c_uint16, c_uint32, c_void_p, pointer

FW = "/System/Library/Frameworks/%s.framework/%s"
cf, ct, cg = (CDLL(FW % (n, n)) for n in ("CoreFoundation", "CoreText", "CoreGraphics"))
P, D, L = c_void_p, c_double, c_long


class Point(Structure):
    _fields_ = [("x", D), ("y", D)]


class Range(Structure):
    _fields_ = [("at", L), ("n", L)]


class DirectionSetting(Structure):
    # CTParagraphStyleSetting with a CTWritingDirection value.
    _fields_ = [("spec", c_uint32), ("size", c_size_t), ("value", POINTER(c_int8))]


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
paragraph = fn(ct, "CTParagraphStyleCreate", P, POINTER(DirectionSetting), c_size_t)
line_width = fn(ct, "CTLineGetTypographicBounds", D, P, P, P, P)
line_runs = fn(ct, "CTLineGetGlyphRuns", P, P)
run_count = fn(ct, "CTRunGetGlyphCount", L, P)
run_glyphs = fn(ct, "CTRunGetGlyphs", None, P, Range, POINTER(c_uint16))
run_points = fn(ct, "CTRunGetPositions", None, P, Range, POINTER(Point))
glyph_path = fn(ct, "CTFontCreatePathForGlyph", P, P, c_uint16, P)
provider = fn(cg, "CGDataProviderCreateWithURL", P, P)
graphics_font = fn(cg, "CGFontCreateWithDataProvider", P, P)
visit = CFUNCTYPE(None, P, POINTER(Element))
with_traits = fn(ct, "CTFontCreateCopyWithSymbolicTraits", P, P, D, P, c_uint32, c_uint32)
cap_height = fn(ct, "CTFontGetCapHeight", D, P)
x_height = fn(ct, "CTFontGetXHeight", D, P)
leading = fn(ct, "CTFontGetLeading", D, P)
caret = fn(ct, "CTLineGetOffsetForStringIndex", D, P, L, P)
composed = fn(cf, "CFStringGetRangeOfComposedCharactersAtIndex", Range, P, L)
run_indices = fn(ct, "CTRunGetStringIndices", None, P, Range, POINTER(c_long))
run_attributes = fn(ct, "CTRunGetAttributes", P, P)
value = fn(cf, "CFDictionaryGetValue", P, P, P)
array = fn(cf, "CFArrayCreate", P, P, POINTER(P), L, P)
apply_path = fn(cg, "CGPathApply", None, P, P, visit)

key = lambda name: P.in_dll(ct, name)
objc = CDLL("/usr/lib/libobjc.A.dylib")
CDLL(FW % ("AppKit", "AppKit"))


class Rect(Structure):
    _fields_ = [("x", D), ("y", D), ("w", D), ("h", D)]


bounds = fn(ct, "CTLineGetBoundsWithOptions", Rect, P, c_long)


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
    if face.startswith("slot"):
        return slot(int(face[4:]), pt)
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


def slot(n, pt):
    """Upstream's built-in faces, as src/mac/text_font_cache_mac.m makes them."""
    if n == 4:
        cls = fn(objc, "objc_getClass", P, c_char_p)(b"NSFont")
        name = fn(objc, "sel_registerName", P, c_char_p)(b"monospacedSystemFontOfSize:weight:")
        return CFUNCTYPE(P, P, P, D, D)(("objc_msgSend", objc))(cls, name, pt, 0.0)
    f = ui_font(2, pt, None)
    if n == 6:
        pairs = ((6, 0), (33, 0))
        settings = [attributes(kCTFontFeatureTypeIdentifierKey=number(None, 9, byref(c_int32(a))),
                               kCTFontFeatureSelectorIdentifierKey=number(None, 9, byref(c_int32(b)))) for a, b in pairs]
        both = array(None, (P * 2)(*settings), 2, byref(P.in_dll(cf, "kCFTypeArrayCallBacks")))
        return restyle(f, pt, None, describe(attributes(kCTFontFeatureSettingsAttribute=both)))
    weight = {1: 0.23, 2: 0.30, 3: 0.40, 5: -0.40, 8: 0.40}.get(n)
    if weight:
        f = restyle(f, pt, None, describe(attributes(kCTFontTraitsAttribute=attributes(kCTFontWeightTrait=real(weight)))))
    return with_traits(f, pt, None, 1, 1) if n in (7, 8) else f


# Embeddings, overrides and isolates. They have no place of their own on a line.
CONTROLS = {chr(c) for c in (*range(0x202A, 0x202F), *range(0x2066, 0x206A))}


def base_direction(s):
    # UAX #9 P2 and P3 use the first strong letter outside isolates, before
    # overrides take effect. For example, the 'a' in RLO abc PDF is still L.
    depth = 0
    for c in s:
        kind = bidirectional(c)
        if kind in ("LRI", "RLI", "FSI"):
            depth += 1
        elif kind == "PDI":
            depth = max(0, depth - 1)
        elif not depth and kind in ("L", "R", "AL"):
            return 0 if kind == "L" else 1
    return 0


def line(f, s):
    attrs = dict(kCTFontAttributeName=f)
    if not CONTROLS.isdisjoint(s):
        # Core Text versions disagree on automatic direction for a leading
        # override. Pin just the paragraph base, leaving the controls intact.
        side = c_int8(base_direction(s))
        setting = DirectionSetting(13, 1, pointer(side))  # kCTParagraphStyleSpecifierBaseWritingDirection
        attrs["kCTParagraphStyleAttributeName"] = paragraph(byref(setting), 1)
    return make_line(attributed(None, string(None, s.encode(), 0x08000100), attributes(**attrs)))


def outline(f, glyph, chords=24):
    """Straight edges in points, y up."""
    edges, at, start = [], (0.0, 0.0), (0.0, 0.0)
    path = glyph_path(f, glyph, None)

    def step(_, element):
        nonlocal at, start
        e = element.contents
        p = [(e.points[i].x, e.points[i].y) for i in range((1, 1, 2, 3, 0)[e.kind])]
        if e.kind == 0:
            at = start = p[0]
        elif e.kind == 3:
            p = [at] + p
            for i in range(1, chords + 1):
                t = i / chords
                k = ((1 - t) ** 3, 3 * t * (1 - t) ** 2, 3 * t * t * (1 - t), t ** 3)
                to = tuple(sum(w * q[a] for w, q in zip(k, p)) for a in (0, 1))
                edges.append((at, to))
                at = to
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
        own = value(run_attributes(run), key("kCTFontAttributeName"))
        for g, p in zip(glyphs, points):
            crossings, own_ink = {}, {}
            for (x0, y0), (x1, y1) in outline(own, g) if g != 0xFFFF else ():
                x0, x1 = (2 * (x + p.x + v) for v in (x0, x1))
                y0, y1 = (2 * fine * (base - p.y - v) - 0.5 for v in (y0, y1))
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
                            own_ink[row + c] = own_ink.get(row + c, 0.0) + max(0.0, min(at, c + 1) - max(left, c)) / fine
                assert wind == 0, "an outline is open"
            # Neighbors that share a pixel go over each other.
            for i, a in own_ink.items():
                out[i] += (1 - out[i]) * min(a, 1.0)
    return [min(v, 1.0) for v in out]


def placed(l, s=""):
    """Glyph number, x and y (down) from left to right. Core Text gives a tab the glyph
    of a space, which draws nothing, so those are left out."""
    units = s.encode("utf-16-le")
    tabs = {i // 2 for i in range(0, len(units), 2) if units[i:i + 2] == b"\t\0"}
    out, runs = [], line_runs(l)
    for r in range(array_len(runs)):
        run = array_at(runs, r)
        n = run_count(run)
        glyphs, points = (c_uint16 * n)(), (Point * n)()
        run_glyphs(run, Range(0, 0), glyphs)
        run_points(run, Range(0, 0), points)
        spots = (c_long * n)()
        run_indices(run, Range(0, 0), spots)
        out += [(g, p.x, -p.y) for g, p, k in zip(glyphs, points, spots) if g != 0xFFFF and k not in tabs]
    return sorted(out, key=lambda g: (round(g[1], 2), g[0]))


def compare_shape(face, pt, s, width, glyphs, carets, ink, heights):
    f = font(face, pt)
    l = line(f, s)
    close = 5e-4 * pt
    where = "%r in %s at %s pt: " % (s, face.split("/")[-1], pt)
    want = line_width(l, None, None, None)
    assert abs(real_of(width) - want) < close, where + "width %s, Core Text %s" % (real_of(width), want)
    got = [g.split(",") for g in glyphs.split(";")[:-1]]
    got = sorted(((int(g), real_of(x), real_of(y)) for g, x, y in got), key=lambda g: (round(g[1], 2), g[0]))
    want = placed(l, s)
    assert [g[0] for g in got] == [g[0] for g in want], where + "glyphs %s, Core Text %s" % (got, want)
    for a, b in zip(got, want):
        assert abs(a[1] - b[1]) < close and abs(a[2] - b[2]) < close, where + "glyph %s, Core Text %s" % (a, b)
    raw = s.encode()
    for c in carets.split(";")[:-1]:
        at, x = c.split(",")
        before = raw[:int(at)].decode()
        if CONTROLS & set(s[max(0, len(before) - 1):len(before) + 1]):
            continue
        # As upstream's text_metrics_mac.m: a place inside what Core Text counts as one
        # character is the place before that character.
        index = composed(string(None, raw, 0x08000100), len(before.encode("utf-16-le")) // 2).at if before != s else len(s.encode("utf-16-le")) // 2
        want = caret(l, index, None)
        assert abs(real_of(x) - want) < close, where + "caret %s is at %s, Core Text %s" % (at, real_of(x), want)
    b = bounds(l, 1 << 3)
    want = (b.x, -b.y - b.h, b.w, b.h)
    for a, b in zip(map(real_of, ink.split(",")), want):
        assert abs(a - b) < 2e-3 * pt, where + "ink %s, Core Text %s" % ([real_of(v) for v in ink.split(",")], want)
    want = (ascent(f), descent(f), leading(f), cap_height(f), x_height(f))
    for a, b in zip(map(real_of, heights.split(",")), want):
        assert abs(a - b) < close, where + "heights %s, Core Text %s" % ([real_of(v) for v in heights.split(",")], want)


color_space = fn(cg, "CGColorSpaceCreateWithName", P, P)
bitmap = fn(cg, "CGBitmapContextCreate", P, P, c_size_t, c_size_t, c_size_t, c_size_t, P, c_uint32)
scale = fn(cg, "CGContextScaleCTM", None, P, D, D)
text_place = fn(cg, "CGContextSetTextPosition", None, P, D, D)
draw_line = fn(ct, "CTLineDraw", None, P, P)


def color_picture(f, s, w, h, x, line_y, fine):
    """A line at two pixels per point, as linear light times coverage and then coverage.
    Core Graphics draws it `fine` times as large, where it takes Apple's largest
    pictures, and the average is taken here."""
    wide, high = w * fine, h * fine
    data = (c_uint8 * (wide * high * 4))()
    space = color_space(P.in_dll(cg, "kCGColorSpaceSRGB"))
    c = bitmap(data, wide, high, 8, wide * 4, space, 1)
    scale(c, 2 * fine, 2 * fine)
    text_place(c, x, h / 2 - line_y)
    draw_line(line(f, s), c)
    linear = lambda v: v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4
    out = [0.0] * (w * h * 4)
    for i in range(0, len(data), 4):
        a = data[i + 3] / 255
        if a:
            to = (i // 4 // wide // fine * w + i // 4 % wide // fine) * 4
            for k in range(3):
                out[to + k] += linear(min(1, data[i + k] / 255 / a)) * a / fine ** 2
            out[to + 3] += a / fine ** 2
    return out


real_of = lambda bits: struct.unpack("<d", struct.pack("<Q", int(bits)))[0]
stage = sys.argv[1]
drawn = measured = shown = shaped = colored = 0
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
    if kind == "shape":
        face, pt, *rest = rest
        # The line itself may have tabs.
        compare_shape(face, real_of(pt), "\t".join(rest[:-5]), *rest[-5:])
        shaped += 1
    if kind == "emoji":
        name, w, h, line_y, pt, s = rest
        w, h, line_y, pt = int(w), int(h), real_of(line_y), real_of(pt)
        raw = open(stage + "/" + name, "rb").read()
        got = [v / 65535 for v in struct.unpack("<%dH" % (w * h * 4), raw)]
        want = color_picture(font("slot0", pt), s, w, h, 4.0, line_y, round(80 / pt))
        errors = [abs(a - b) for a, b in zip(got, want)]
        ink = sum(want)
        print("emoji %-12s %.0f pt ink %.1f %.1f worst %.4f mean %.6f" % (s, pt, sum(got), ink, max(errors), sum(errors) / ink))
        assert ink > 10000 and max(errors) < 0.06 and sum(errors) < 0.004 * ink, "a color glyph differs from Core Graphics"
        colored += 1
    if kind in ("draw", "show"):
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
        drawn += kind == "draw"
        shown += kind == "show"
assert (drawn, measured) == (14, 84), (drawn, measured)
# Upstream's own fonts, which are not always at hand, add eight lines.
assert (shown, colored) == (2, 2) and shaped >= 202, (shown, shaped, colored)
print("%d lines shaped like Core Text" % shaped)
