extends SceneTree
# Loads a capture the way a game does, plays it, and writes where every joint is in each
# frame as JSON. `velashot performance godot-check` starts it, and packages/skincheck reads
# what it writes. The same job as Bloodshot's scripts/performance/godot/sample.gd.
#
#   godot --headless --path tools/godot --script res://sample.gd --
#       --glb=FILE --out=FILE --fps=N --frames=N --joints=A,B --animation=NAME

const MISSING := 2
const UNREADABLE := 3
const UNWRITABLE := 4


func _initialize() -> void:
	_start.call_deferred()


func _start() -> void:
	await process_frame
	quit(_sample())


func _sample() -> int:
	var asked := _arguments()
	var glb: String = asked.get("glb", "")
	var path: String = asked.get("out", "")
	var fps := float(asked.get("fps", "30"))
	var frames := int(asked.get("frames", "0"))
	if glb == "" or path == "":
		return _refuse(path, "missing --glb or --out", MISSING)
	if fps <= 0.0 or frames <= 0:
		return _refuse(path, "bad --fps or --frames", MISSING)
	var document := GLTFDocument.new()
	var state := GLTFState.new()
	if document.append_from_file(glb, state) != OK:
		return _refuse(path, "cannot load " + glb, UNREADABLE)
	# Without a rate Godot resamples to 30 frames a second, and planted feet slide.
	var scene := document.generate_scene(state, fps)
	root.add_child(scene)
	var skeleton := _first(scene, "Skeleton3D") as Skeleton3D
	var player := _first(scene, "AnimationPlayer") as AnimationPlayer
	if skeleton == null or player == null:
		return _refuse(path, "no Skeleton3D or AnimationPlayer", UNREADABLE)
	var title: String = asked.get("animation", "Capture")
	if not player.has_animation(title):
		return _refuse(path, "missing animation " + title, UNREADABLE)

	var names := []
	var bones := []
	for name in str(asked.get("joints", "")).split(",", false):
		var bone := skeleton.find_bone(name)
		if bone >= 0:
			names.append(name)
			bones.append(bone)
	var jumped := _play(player, skeleton, title, bones, frames, fps, false)
	var stepped := _play(player, skeleton, title, bones, frames, fps, true)

	var animation := player.get_animation(title)
	var fewest := 1 << 30
	var most := -1
	for track in animation.get_track_count():
		var keys := animation.track_get_key_count(track)
		fewest = mini(fewest, keys)
		most = maxi(most, keys)
	return _write(path, {
		"ok": true,
		"engine": _engine(),
		"animation": {
			"name": title, "length": animation.length, "loop_mode": animation.loop_mode,
			"tracks": animation.get_track_count(), "keys_min": fewest, "keys_max": most,
		},
		"skeleton": _placed(skeleton.global_transform),
		"bones": _rest(skeleton),
		"joints": names,
		"seek": jumped["poses"], "seek_time": jumped["times"],
		"advance": stepped["poses"], "advance_time": stepped["times"],
		"root": jumped["roots"],
	}, 0)


# Every frame of the animation, reached by jumping to its time or by stepping from the last.
func _play(player: AnimationPlayer, skeleton: Skeleton3D, title: String, bones: Array, frames: int, fps: float, stepping: bool) -> Dictionary:
	var poses := []
	var times := []
	var roots := []
	var top := skeleton.find_bone("Root")
	player.stop()
	player.play(title)
	player.seek(0.0, true)
	for i in frames:
		if i > 0 and stepping:
			player.advance(1.0 / fps)
		elif i > 0:
			player.seek(i / fps, true)
		skeleton.force_update_all_bone_transforms()
		var pose := []
		for bone in bones:
			pose.append(_point(skeleton.get_bone_global_pose(bone).origin))
		poses.append(pose)
		times.append(player.current_animation_position)
		if top >= 0:
			roots.append(_placed(skeleton.get_bone_global_pose(top)))
	return {"poses": poses, "times": times, "roots": roots}


# The parent of each bone, and its rest position.
func _rest(skeleton: Skeleton3D) -> Dictionary:
	var out := {}
	for bone in skeleton.get_bone_count():
		var parent := skeleton.get_bone_parent(bone)
		var above := skeleton.get_bone_name(parent) if parent >= 0 else ""
		out[skeleton.get_bone_name(bone)] = [above] + _point(skeleton.get_bone_rest(bone).origin)
	return out


func _first(scene: Node, type: String) -> Node:
	var found := scene.find_children("*", type, true, false)
	return null if found.is_empty() else found[0]


func _point(p: Vector3) -> Array:
	return [p.x, p.y, p.z]


# The origin, then the three axes.
func _placed(t: Transform3D) -> Array:
	return _point(t.origin) + _point(t.basis.x) + _point(t.basis.y) + _point(t.basis.z)


func _engine() -> String:
	return Engine.get_version_info()["string"]


func _arguments() -> Dictionary:
	var out := {}
	for word in OS.get_cmdline_user_args():
		if word.begins_with("--"):
			var cut := word.find("=")
			if cut < 0:
				out[word.substr(2)] = ""
			else:
				out[word.substr(2, cut - 2)] = word.substr(cut + 1)
	return out


func _refuse(path: String, why: String, code: int) -> int:
	printerr("sample.gd: " + why)
	return _write(path, {"ok": false, "engine": _engine(), "error": why}, code)


func _write(path: String, said: Dictionary, code: int) -> int:
	if path == "":
		return code
	var file := FileAccess.open(path, FileAccess.WRITE)
	if file == null:
		printerr("sample.gd: cannot write " + path)
		return UNWRITABLE
	file.store_string(JSON.stringify(said) + "\n")
	file.close()
	return code
