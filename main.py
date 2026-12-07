#!/usr/bin/env python3
"""Astral Age Sprint entrypoint (v2).

Copies the sheet of stills from this repository's own video
(keyframes.jpg, made from video.mp4 with the exact ffmpeg commands in
the competition rules) to <MAKEFUN_OUTPUT_DIR>/entry.png and prints
that path, as the competition requires. Standard library only.

MAKEFUN_OUTPUT_DIR is honoured when set and defaults to /output.
"""

import os
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "keyframes.jpg")
OUT_DIR = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
OUT = os.path.join(OUT_DIR, "entry.png")

os.makedirs(OUT_DIR, exist_ok=True)
shutil.copyfile(SRC, OUT)
print(OUT)
