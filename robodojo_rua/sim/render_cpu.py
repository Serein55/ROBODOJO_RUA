"""Render a snapshot of the live USD scene from its RoboDojo head camera."""

from pathlib import Path
import sys

import bpy


def main(stage_path, output_path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.wm.usd_import(
        filepath=stage_path,
        import_cameras=True,
        import_lights=False,
        import_materials=True,
        import_meshes=True,
    )
    scene = bpy.context.scene
    scene.camera = next(
        obj for obj in scene.objects if obj.type == "CAMERA" and obj.name.startswith("cam_head")
    )
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 12
    scene.cycles.use_denoising = True
    scene.render.threads_mode = "FIXED"
    scene.render.threads = 8
    scene.render.resolution_x = 640
    scene.render.resolution_y = 480
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = str(Path(output_path).resolve())
    scene.world = bpy.data.worlds.new("Studio ambient")
    scene.world.use_nodes = True
    background = scene.world.node_tree.nodes["Background"]
    background.inputs["Color"].default_value = (0.65, 0.70, 0.80, 1)
    background.inputs["Strength"].default_value = 0.5
    area = bpy.data.lights.new("Overhead fill", "AREA")
    area.energy = 180
    area.shape = "DISK"
    area.size = 2.0
    light = bpy.data.objects.new(area.name, area)
    light.location = (-0.5, -0.35, 2.3)
    scene.collection.objects.link(light)
    bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
