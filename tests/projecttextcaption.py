"""Counts the frames of 400 words with exact fractions and checks the phrases of a talk."""
import json
import re
import sys
from fractions import Fraction
from math import ceil

stage = sys.argv[1]
lines = open(stage + "/out.txt", encoding="utf-8").read().splitlines()
raw = open(stage + "/exact.json", encoding="utf-8").read()
want = []
for a, b in re.findall(r'"start":([0-9.]+),"end":([0-9.]+)', raw):
    for x in (a, b):
        want.append(ceil(Fraction(x) * Fraction(24000, 1001)))
row = next(l for l in lines if l.startswith("frames "))
got = [int(x) for x in row.split()[1:]]
assert len(got) == 800 and got == want, "a word starts on another frame"

plan = json.loads(lines[0])
texts = [op["source"]["text"] for op in plan["ops"] if op["op"] == "generate" and op["source"].get("color") == "#FFFFFF"]
print(texts)
assert [t.replace("\n", " ") for t in texts] == ["Night falls, the harbor wakes slowly.", "Boats leave", "before dawn."]
assert plan["cues"] == 3 and plan["words"] == 11 and plan["gaps"] == 2
accent = next(op["clip"] for op in plan["ops"] if op["op"] == "add" and op["clip"]["id"] == "cc.w0001.accent")
fade = [(k["at"], k["value"]) for k in accent["transform"]["opacity"]]
assert fade == [(0, 1), (39, 0), (42, 1), (156, 0)], fade
xs = [k["value"] for k in accent["effects"][0]["center_x"]]
assert len(xs) == 6 and all(k["ease"] == "hold" for k in accent["effects"][0]["center_x"])
print("captions match exact fractions")
