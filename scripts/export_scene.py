"""Export generated MJCF with portable paths relative to assets/scenes."""

import os
import xml.etree.ElementTree as ET

from xlerobot_mahjong.scene import ROOT, build_scene

root, _ = build_scene()
folder = ROOT / "assets/scenes"
folder.mkdir(parents=True, exist_ok=True)
for texture in root.findall("asset/texture"):
    texture.set("file", os.path.relpath(texture.get("file"), folder))
ET.indent(root)
ET.ElementTree(root).write(folder / "mahjong.xml", encoding="unicode")
print(folder / "mahjong.xml")
