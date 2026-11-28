"""RGB preview fallback for displays where native GLFW/GLX window creation hangs."""

import os
import time

os.environ.setdefault("QT_QPA_FONTDIR", "/usr/share/fonts/truetype/dejavu")
import cv2

TITLE = "Mahjong RGB preview (1 overhead, 2 front, 3 player, space pause, q quit)"


def preview(scene, seconds=10):
    deadline = time.monotonic() + seconds
    camera = "overhead"
    cameras = {scene.model.camera(i).name for i in range(scene.model.ncam)}
    paused = False
    try:
        while time.monotonic() < deadline:
            start = time.monotonic()
            if not paused:
                scene.step(1 / 30)
            cv2.imshow(TITLE, cv2.cvtColor(scene.rgb(camera), cv2.COLOR_RGB2BGR))
            key = cv2.waitKey(1) & 255
            if key in (ord("q"), 27):
                break
            if key == ord("1"):
                camera = "overhead"
            if key == ord("2"):
                camera = "front"
            if key == ord("3") and "player" in cameras:
                camera = "player"
            if key == 32:
                paused = not paused
            time.sleep(max(0, 1 / 30 - (time.monotonic() - start)))
    finally:
        cv2.destroyAllWindows()
