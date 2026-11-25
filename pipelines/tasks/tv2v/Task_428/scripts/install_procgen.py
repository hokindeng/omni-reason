#!/usr/bin/env python3
"""Apply exact pinned source edits and build native Qt rendering on an authorized worker."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

REVISION = "37b521dbb530f0734fd82f72d921f5e0e715c0d1"
TASK_ROOT = Path(__file__).resolve().parents[1]

def edit(path, old, new):
    text = path.read_text()
    if text.count(old) != 1:
        raise RuntimeError(f"Pinned patch anchor drift: {path.name}: {old[:60]}")
    path.write_text(text.replace(old, new))

def apply(source):
    if subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip() != REVISION:
        raise RuntimeError("Wrong upstream revision")
    if subprocess.check_output(["git", "-C", str(source), "status", "--porcelain"], text=True).strip():
        raise RuntimeError("Refusing an already modified source root")
    env=source/"procgen/env.py"; game=source/"procgen/src/game.cpp"; header=source/"procgen/src/game.h"
    cpp=source/"procgen/src/basic-abstract-game.cpp"; hpp=source/"procgen/src/basic-abstract-game.h"
    edit(env,'        paint_vel_info=False,','        paint_vel_info=False,\n        render_domain=0,\n        entity_audit=False,')
    edit(env,'                "use_backgrounds": bool(use_backgrounds),','                "use_backgrounds": bool(use_backgrounds),\n                "render_domain": int(render_domain),\n                "entity_audit": bool(entity_audit),')
    edit(header,'struct GameOptions {','struct GameOptions {\n    // Render-only flags deliberately excluded from serialization.\n    int render_domain = 0;\n    bool entity_audit = false;')
    edit(game,'    opts.consume_bool("use_backgrounds", &options.use_backgrounds);','    opts.consume_bool("use_backgrounds", &options.use_backgrounds);\n    opts.consume_int("render_domain", &options.render_domain);\n    opts.consume_bool("entity_audit", &options.entity_audit);\n    fassert(options.render_domain >= 0 && options.render_domain <= 4);')
    edit(cpp,'#include "basic-abstract-game.h"','#include "basic-abstract-game.h"\n#include "task428_scenery.h"')
    signature='void BasicAbstractGame::draw_image(QPainter &p, QRectF &base_rect, float rotation, bool is_reflected, int base_type, int theme, float alpha, float tile_ratio) {'
    methods='''bool BasicAbstractGame::is_environment_grid_type(int type) {
    if (game_name == "caveflyer") return type == 8;
    if (game_name == "chaser") return type == 5;
    if (game_name == "climber") return type == 15 || type == 16 || type == 19;
    if (game_name == "coinrun") return type >= 15 && type <= 20;
    if (game_name == "dodgeball") return type == 1 || type == 10;
    if (game_name == "fruitbot") return type == 1 || type == 2;
    if (game_name == "heist" || game_name == "maze") return type == WALL_OBJ;
    if (game_name == "jumper") return type == 6 || type == 7;
    if (game_name == "leaper") return type == 2 || type == 3;
    if (game_name == "miner") return type == 9 || type == 10;
    if (game_name == "ninja") return type == 20;
    return false;
}
std::shared_ptr<QImage> BasicAbstractGame::scene_background(const std::shared_ptr<QImage> &source) {
    if (options.render_domain == 0) return source;
    return task428_plate(source.get(), options.render_domain, game_name);
}
'''
    edit(cpp,signature,methods+signature.replace('float tile_ratio)', 'float tile_ratio, bool environment_layer)')+'\n    if (environment_layer && options.entity_audit) return;')
    edit(hpp,'    int grid_size = 0;','    int grid_size = 0;\n    std::shared_ptr<QImage> scene_background(const std::shared_ptr<QImage> &source);')
    edit(hpp,'    void draw_image(QPainter &p, QRectF &rect, float rotation, bool is_reflected, int img_idx, int theme, float alpha, float tile_ratio);','    bool is_environment_grid_type(int type);\n    void draw_image(QPainter &p, QRectF &rect, float rotation, bool is_reflected, int img_idx, int theme, float alpha, float tile_ratio, bool environment_layer = false);')
    edit(cpp,'        auto asset_ptr = lookup_asset(img_idx, is_reflected);','        auto asset_ptr = lookup_asset(img_idx, is_reflected);\n        std::shared_ptr<QImage> scene_asset;\n        if (environment_layer && options.render_domain > 0) {\n            scene_asset = task428_surface(asset_ptr, options.render_domain);\n            asset_ptr = scene_asset.get();\n        }')
    edit(cpp,'            draw_image(p, r2, 0, false, type, theme, 1.0, 0.0);','            draw_image(p, r2, 0, false, type, theme, 1.0, 0.0, is_environment_grid_type(type));')
    edit(cpp,'    if (!options.use_backgrounds) {','    if (!options.use_backgrounds || options.entity_audit) {')
    edit(cpp,'    std::shared_ptr<QImage> background_image = main_bg_images_ptr->at(background_index);','    std::shared_ptr<QImage> background_image = scene_background(main_bg_images_ptr->at(background_index));')
    star=source/"procgen/src/games/starpilot.cpp"
    edit(star,'        if (options.use_backgrounds) {','        if (options.use_backgrounds && !options.entity_audit) {')
    edit(star,'            tile_image(p, main_bg_images_ptr->at(background_index).get(), r_bg, 1);','            tile_image(p, scene_background(main_bg_images_ptr->at(background_index)).get(), r_bg, 1);')
    for name in ('task428_desert_background.h','task428_scenery.h'):
        destination=source/'procgen/src'/name
        if destination.exists(): raise FileExistsError(destination)
        shutil.copyfile(TASK_ROOT/'assets'/name,destination)
    # No entity drawing, collision, step, physics, camera or serialization function was edited.
    return subprocess.check_output(['git','-C',str(source),'diff','--stat'],text=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root',type=Path,required=True)
    parser.add_argument('--apply-only',action='store_true')
    args=parser.parse_args()
    if sys.platform!='linux': raise RuntimeError('Native build is cloud-only')
    print(apply(args.source_root),flush=True)
    if not args.apply_only:
        subprocess.run([sys.executable,'-m','pip','install','--no-deps','--no-build-isolation',str(args.source_root)],check=True,env={**os.environ,'PROCGEN_CMAKE_PREFIX_PATH':'/usr/lib/x86_64-linux-gnu/cmake/Qt5'})
    print(json.dumps({'upstream':REVISION,'native_side':512,'resampling':False,'entity_renderer':'upstream unchanged'}))

if __name__=='__main__': main()
