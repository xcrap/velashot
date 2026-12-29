"""Checks a frozen take: the reply, the files, their hashes and who may read them."""
import hashlib, json, os, stat, sys
stage = sys.argv[1]
root = os.path.realpath(os.path.join(stage, "shoot", "cut"))
reply = json.load(open(os.path.join(stage, "out.txt")))
assert list(reply) == ["ok", "out", "takes"] and reply["ok"] is True, reply
assert reply["out"] == root, reply["out"]
assert list(reply["takes"]) == ["hero", "back"], "in the order of --media"
assert sorted(os.listdir(root)) == ["back", "hero"], os.listdir(root)


def digest(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


for name, origin, passes in [("back", 7, {"plate": None}), ("hero", 1, {"beauty": "Hero", "shadow_mult": None})]:
    folder = os.path.join(root, name)
    said = reply["takes"][name]
    assert list(said) == "take frames available rendered cached sequence_digest manifest_sha256".split(), said
    assert said["take"] == os.path.join(folder, "take.json") and said["available"] == [origin, origin + 3]
    assert (said["frames"], said["rendered"], said["cached"], said["sequence_digest"]) == (3, 1, 2, "abc")
    assert sorted(os.listdir(folder)) == ["plates", "take.json"], os.listdir(folder)
    for part in (folder, os.path.join(folder, "plates")):
        assert stat.S_IMODE(os.stat(part).st_mode) == 0o700, part
    frames = ["frame_%04d.exr" % n for n in range(origin, origin + 3)]
    assert sorted(os.listdir(os.path.join(folder, "plates"))) == frames + ["manifest.json"]
    manifest = {"version": 1, "pattern": "frame_%04d.exr", "range": [origin, origin + 3], "frames": 3, "size": [32, 18], "rate": "24", "sha256": {}}
    for n, frame in enumerate(frames):
        path = os.path.join(folder, "plates", frame)
        assert open(path, "rb").read() == open(os.path.join(stage, "shoot", "cache_%d.exr" % (origin + n)), "rb").read(), frame
        manifest["sha256"][frame] = digest(path)
    text = open(os.path.join(folder, "plates", "manifest.json")).read()
    assert text == json.dumps(manifest, indent=2) + "\n", text
    whole = digest(os.path.join(folder, "plates", "manifest.json"))
    assert said["manifest_sha256"] == whole
    take = {"schema": "plate.take/1", "size": [32, 18], "rate": "24", "available": [origin, origin + 3], "frame_origin": origin, "passes": {}}
    for role, layer in passes.items():
        entry = {"pattern": "plates/frame_%04d.exr", "count": 3, "frame_origin": origin, "manifest": "plates/manifest.json", "sha256": whole}
        if layer:
            entry["layer"] = layer
        take["passes"][role] = {"sequence": entry}
    text = open(os.path.join(folder, "take.json")).read()
    assert text == json.dumps(take, indent=2) + "\n", text
print("ok")
