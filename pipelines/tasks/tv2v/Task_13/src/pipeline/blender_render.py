"""Pinned Blender 4.3.2 GSO renderer: blender -b -P blender_render.py -- job.json."""

from __future__ import annotations

import json
import math
import os
import sys

import bpy
import mathutils
from bpy_extras.object_utils import world_to_camera_view


def fail(reason: str) -> None:
    print(f"T13_EXCLUSION {reason}", flush=True)
    raise RuntimeError(reason)


def world_bounds(objects):
    points = [obj.matrix_world @ mathutils.Vector(corner) for obj in objects for corner in obj.bound_box]
    if not points:
        fail("gso_no_mesh_bounds")
    if any(not all(math.isfinite(value) for value in point) for point in points):
        fail("gso_nonfinite_geometry")
    minimum = mathutils.Vector(tuple(min(point[axis] for point in points) for axis in range(3)))
    maximum = mathutils.Vector(tuple(max(point[axis] for point in points) for axis in range(3)))
    return minimum, maximum


job = json.load(open(sys.argv[sys.argv.index("--") + 1], encoding="utf-8"))
if bpy.app.version_string.split()[0] != "4.3.2":
    fail("gso_blender_version_mismatch")

bpy.ops.wm.read_factory_settings(use_empty=True)
object_dir = job["object_dir"]
obj_path = os.path.join(object_dir, "meshes", "model.obj")
bpy.ops.wm.obj_import(filepath=obj_path, forward_axis="Y", up_axis="Z")
objects = sorted((obj for obj in bpy.context.scene.objects if obj.type == "MESH"), key=lambda obj: obj.name)
if not objects or sum(len(obj.data.polygons) for obj in objects) == 0:
    fail("gso_missing_mesh_faces")
for obj in objects:
    if not obj.data.materials or any(polygon.material_index >= len(obj.data.materials) for polygon in obj.data.polygons):
        fail("gso_missing_face_material")
images = sorted({node.image.filepath for obj in objects for material in obj.data.materials if material
                 and material.use_nodes for node in material.node_tree.nodes
                 if node.type == "TEX_IMAGE" and node.image})
if not images or any(not os.path.isfile(bpy.path.abspath(path)) for path in images):
    fail("gso_missing_or_unreadable_texture")
for image in bpy.data.images:
    if image.source == "FILE":
        image.colorspace_settings.name = "sRGB"

minimum, maximum = world_bounds(objects)
extent = max(maximum - minimum)
if not math.isfinite(extent) or extent <= 0:
    fail("gso_zero_or_invalid_extent")
center = (minimum + maximum) / 2
scale = float(job["normalized_extent"]) / extent
for obj in objects:
    obj.location = (obj.location - center) * scale
    obj.scale = obj.scale * scale
bpy.context.view_layer.update()
minimum, maximum = world_bounds(objects)
normalized_center = (minimum + maximum) / 2
for obj in objects:
    obj.location -= normalized_center
bpy.context.view_layer.update()

scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.cycles.device = "CPU"
scene.cycles.samples = int(job["samples"])
scene.cycles.seed = 0
scene.cycles.use_animated_seed = False
scene.cycles.use_adaptive_sampling = False
scene.cycles.use_denoising = False
scene.render.threads_mode = "FIXED"
scene.render.threads = 1
scene.render.use_file_extension = True
scene.render.resolution_x = int(job["resolution"])
scene.render.resolution_y = int(job["resolution"])
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "PNG"
scene.render.film_transparent = bool(job.get("film_transparent", False))
scene.render.image_settings.color_mode = "RGBA" if scene.render.film_transparent else "RGB"
scene.view_settings.view_transform = "Standard"
scene.view_settings.look = "Medium High Contrast"
scene.view_settings.exposure = 0.0
scene.view_settings.gamma = 1.0
scene.display_settings.display_device = "sRGB"

world = bpy.data.worlds.new("Task13WhiteWorld")
world.use_nodes = True
world.node_tree.nodes["Background"].inputs[0].default_value = (1.0, 1.0, 1.0, 1.0)
world.node_tree.nodes["Background"].inputs[1].default_value = 1.0
scene.world = world
sun_data = bpy.data.lights.new("Task13Sun", "SUN")
sun_data.energy = 4.0
sun_data.angle = 0.009180
sun = bpy.data.objects.new("Task13Sun", sun_data)
scene.collection.objects.link(sun)
sun.rotation_euler = (0.8, 0.2, 0.5)

camera_data = bpy.data.cameras.new("Task13Camera")
camera_data.type = "PERSP"
camera_data.lens = float(job["camera_lens_mm"])
camera_data.sensor_width = float(job["camera_sensor_width_mm"])
camera_data.sensor_fit = "AUTO"
camera_data.clip_start = float(job["clip_start"])
camera_data.clip_end = float(job["clip_end"])
camera = bpy.data.objects.new("Task13Camera", camera_data)
scene.collection.objects.link(camera)
scene.camera = camera


def set_camera(azimuth_degrees: float) -> None:
    azimuth = math.radians(azimuth_degrees)
    camera.location = (
        float(job["camera_radius"]) * math.cos(azimuth),
        float(job["camera_radius"]) * math.sin(azimuth),
        float(job["camera_z"]),
    )
    camera.rotation_euler = (-camera.location).to_track_quat("-Z", "Y").to_euler()
    bpy.context.view_layer.update()


margin = float(job["frame_margin"])
minimum, maximum = world_bounds(objects)
corners = [mathutils.Vector((x, y, z)) for x in (minimum.x, maximum.x)
           for y in (minimum.y, maximum.y) for z in (minimum.z, maximum.z)]
for frame in job["frames"]:
    set_camera(float(frame["azimuth_degrees"]))
    for corner in corners:
        projected = world_to_camera_view(scene, camera, corner)
        if projected.z <= 0 or not (margin <= projected.x <= 1 - margin and margin <= projected.y <= 1 - margin):
            fail("gso_framing_margin_failed")

for frame in job["frames"]:
    set_camera(float(frame["azimuth_degrees"]))
    scene.render.filepath = os.path.join(job["output_dir"], frame["name"] + ".png")
    bpy.ops.render.render(write_still=True)

print(f"T13_BLENDER_DONE {len(job['frames'])}", flush=True)
