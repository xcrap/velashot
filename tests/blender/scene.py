"""The scene of tests/platesblender.py, and small edits of it while it is served.

    Blender --background --factory-startup --python tests/blender/scene.py -- make FOLDER/set.blend
    Blender --background --factory-startup FOLDER/set.blend --python tests/blender/scene.py -- serve SESSION FOLDER

One unit of the scene is one pixel of a frame of 64 x 36. Everything glows, so the light of
every pixel is a number that is known: 0.0625, 0.125 and 0.25 for the sky, and 4, 0.5 and
0.25 for a square of 12 x 12. The middle of the square is 26 left of the centre in frame 1
and moves 2 to the right with every frame. `Low` is a camera that is 10 lower. The scene
`Shadow` has a floor that only catches the shadow of a square.

While it serves, a file FOLDER/edit-SESSION has one word to do. `blue` changes the light of the
square, `reload` loads the file again, `shadow` and `scene` switch the scene, and `tell` writes
the settings of the scene to FOLDER/told.
"""
import os
import sys

import bpy

SKY = (0.0625, 0.125, 0.25)
SQUARE = (4.0, 0.5, 0.25)


def glow(name, color):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nodes = m.node_tree.nodes
    nodes.clear()
    light, out = nodes.new("ShaderNodeEmission"), nodes.new("ShaderNodeOutputMaterial")
    light.inputs["Color"].default_value = (*color, 1.0)
    light.inputs["Strength"].default_value = 1.0
    m.node_tree.links.new(light.outputs[0], out.inputs["Surface"])
    return m


def flat(scene, name, half, z, material=None):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([(-half, -half, 0), (half, -half, 0), (half, half, 0), (-half, half, 0)], [], [(0, 1, 2, 3)])
    if material:
        mesh.materials.append(material)
    thing = bpy.data.objects.new(name, mesh)
    thing.location.z = z
    scene.collection.objects.link(thing)
    return thing


def camera(scene, name, y):
    data = bpy.data.cameras.new(name)
    data.type, data.ortho_scale = "ORTHO", 64.0
    thing = bpy.data.objects.new(name, data)
    thing.location = (0, y, 20)
    scene.collection.objects.link(thing)
    return thing


def sky(scene, color):
    world = bpy.data.worlds.new(scene.name)
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (*color, 1.0)
    scene.world = world


def settings(scene):
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 4
    scene.cycles.use_denoising = False
    scene.cycles.use_adaptive_sampling = False
    scene.render.resolution_x, scene.render.resolution_y = 64, 36
    scene.render.fps = 24
    scene.frame_start, scene.frame_end = 1, 24


def make(path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    settings(scene)
    sky(scene, SKY)
    square = flat(scene, "Square", 6, 0, glow("Glow", SQUARE))
    for frame in (1, 25):
        square.location.x = -28 + 2 * frame
        square.keyframe_insert("location", index=0, frame=frame)
    action = square.animation_data.action
    curves = action.layers[0].strips[0].channelbags[0].fcurves if hasattr(action, "layers") else action.fcurves
    for curve in curves:
        for key in curve.keyframe_points:
            key.interpolation = "LINEAR"
    scene.camera = camera(scene, "Main", 0)
    camera(scene, "Low", -10)
    scene.view_layers[0].use_pass_z = True

    other = bpy.data.scenes.new("Shadow")
    settings(other)
    other.cycles.samples = 16
    sky(other, (0, 0, 0))
    floor = flat(other, "Floor", 64, 0)
    floor.is_shadow_catcher = True
    # Straight above the floor, and out of the picture: only its shadow is seen.
    screen = flat(other, "Screen", 8, 10)
    screen.visible_camera = False
    sun = bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", "SUN"))
    sun.data.energy, sun.data.angle = 3.0, 0.0
    sun.location.z = 30
    other.collection.objects.link(sun)
    other.camera = camera(other, "Over", 0)
    other.view_layers[0].cycles.use_pass_shadow_catcher = True
    bpy.ops.wm.save_as_mainfile(filepath=path, compress=False)


def told():
    """Every setting that a render could change, a line each."""
    out = []
    for scene in bpy.data.scenes:
        image = scene.render.image_settings
        out.append("%s frame %s camera %s" % (scene.name, scene.frame_current_final, scene.camera.name))
        for thing in (scene.render, scene.cycles, scene.eevee, image):
            for p in thing.bl_rna.properties:
                if p.type in {"BOOLEAN", "INT", "FLOAT", "STRING", "ENUM"} and not getattr(p, "is_array", False):
                    out.append("%s %s %s" % (thing.bl_rna.identifier, p.identifier, getattr(thing, p.identifier)))
    return "\n".join(out) + "\n"


def edits(session, folder):
    place = os.path.join(folder, "edit-" + session)

    def between(server):
        if not os.path.exists(place):
            return
        with open(place) as f:
            word = f.read().strip()
        if word == "blue":
            light = bpy.data.materials["Glow"].node_tree.nodes["Emission"]
            light.inputs["Color"].default_value = (0.25, 0.5, 4.0, 1.0)
            bpy.context.view_layer.update()
        elif word == "reload":
            bpy.ops.wm.revert_mainfile()
        elif word == "shadow":
            bpy.context.window.scene = bpy.data.scenes["Shadow"]
        elif word == "scene":
            bpy.context.window.scene = bpy.data.scenes["Scene"]
        elif word == "tell":
            with open(os.path.join(folder, "told"), "w") as f:
                f.write(told())
        os.remove(place)

    return between


words = sys.argv[sys.argv.index("--") + 1 :]
if words[0] == "make":
    make(words[1])
else:
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "tools", "blender"))
    import plates

    plates.serve(words[1], between=edits(words[1], words[2]))
