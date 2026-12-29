# The hashes, checked without Vela, and the list of fonts against Core Text itself, which
# this asks through ctypes and sorts by upstream's rules.
import ctypes, hashlib, json, sys

lines = open(sys.argv[1] + "/out.txt", encoding="utf-8").read().splitlines()
for line in lines[:2]:
    face = json.loads(line)
    assert hashlib.sha256(open(face["path"], "rb").read()).hexdigest() == face["sha256"], face

P = ctypes.c_void_p
SYSTEM = "/System/Library/Frameworks/%s.framework/%s"
CT = ctypes.CDLL(SYSTEM % ("CoreText", "CoreText"))
CF = ctypes.CDLL(SYSTEM % ("CoreFoundation", "CoreFoundation"))


def call(library, name, result, *kinds):
    f = getattr(library, name)
    f.restype, f.argtypes = result, kinds
    return f


def constant(library, name):
    return P.in_dll(library, name)


string = call(CF, "CFStringGetCString", ctypes.c_bool, P, ctypes.c_char_p, ctypes.c_long, ctypes.c_uint32)
attribute = call(CT, "CTFontDescriptorCopyAttribute", P, P, P)
file_path = call(CF, "CFURLCopyFileSystemPath", P, P, ctypes.c_long)


def text(s):
    if not s:
        return ""
    room = ctypes.create_string_buffer(8192)
    assert string(s, room, len(room), 0x08000100)
    return room.value.decode()


def core_text():
    key = (P * 1)(constant(CT, "kCTFontCollectionDisallowAutoActivationOption").value)
    value = (P * 1)(constant(CF, "kCFBooleanTrue").value)
    calls = [ctypes.addressof(ctypes.c_char.in_dll(CF, "kCFTypeDictionary%sCallBacks" % s)) for s in ("Key", "Value")]
    rules = call(CF, "CFDictionaryCreate", P, P, P, P, ctypes.c_long, P, P)(None, key, value, 1, *calls)
    every = call(CT, "CTFontCollectionCreateFromAvailableFonts", P, P)(rules)
    fonts = call(CT, "CTFontCollectionCreateMatchingFontDescriptors", P, P)(every)
    at = call(CF, "CFArrayGetValueAtIndex", P, P, ctypes.c_long)
    for i in range(call(CF, "CFArrayGetCount", ctypes.c_long, P)(fonts)):
        names = [text(attribute(at(fonts, i), constant(CT, "kCTFont%sAttribute" % s))) for s in ("Name", "FamilyName", "StyleName")]
        url = attribute(at(fonts, i), constant(CT, "kCTFontURLAttribute"))
        yield (*names, text(file_path(url, 0)) if url else "")


def low(s):
    return "".join(c.lower() if c.isascii() else c for c in s)


def ranked(rows, query):
    query = low(query.strip())
    hits = [r for r in dict.fromkeys(rows) if r[0] and all(w in low(" ".join(r[:3])) for w in query.split())]

    def rank(r):
        name, family, style = map(low, r[:3])
        return (name != query, family != query, family + " " + style != query, family.encode(), r[2] != "Regular",
                style.encode(), r[0].encode(), r[3].encode())

    return sorted(hits, key=rank)


rows = list(core_text())
mine = [tuple(line.split("\t")[1:]) for line in lines if line.startswith("face\t")]
assert len(rows) > 200 and mine == rows, (len(rows), len(mine), [p for p in zip(rows, mine) if p[0] != p[1]][:3])

searches = [line.split("\t")[1:] for line in lines if line.startswith("fonts\t")]
assert len(searches) == 6
for words, answer in searches:
    found = json.loads(answer)
    args = words.replace("--search=", "--search|").split("|")
    query = args[args.index("--search") + 1] if "--search" in args else ""
    limit = int(args[args.index("--limit") + 1]) if "--limit" in args else 8
    want = ranked(rows, query)
    shown = [(f["postscript"], f["family"], f["style"], f["path"] or "") for f in found["fonts"]]
    assert found["ok"] and found["matches"] == len(want), (words, found["matches"], len(want))
    assert all(f["available"] != ("reason" in f) for f in found["fonts"]), found
    if "--include-unavailable" in args:
        assert shown == want[:limit] and found.get("truncated", False) == (len(want) > limit), (words, shown, want[:limit])
    else:
        assert all(f["available"] for f in found["fonts"]) and shown == [r for r in want if r in shown], (words, shown)
first = json.loads(searches[0][1])
assert first["truncated"] and [f["postscript"] for f in first["fonts"]][0] == "HelveticaNeue" and len(first["fonts"]) == 3, first
assert json.loads(searches[-1][1]) == {"ok": True, "matches": 0, "fonts": []}

# The folders, which only answer when Core Text does not: the same names for the same faces.
known = {(r[0], r[3]): r for r in rows}
folders = [tuple(line.split("\t")[1:]) for line in lines if line.startswith("folder\t")]
both = [r for r in folders if (r[0], r[3]) in known]
assert len(both) > 200, len(both)
assert all(known[r[0], r[3]] == r for r in both), [(r, known[r[0], r[3]]) for r in both if known[r[0], r[3]] != r][:3]
