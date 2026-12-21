"""Independent continuation experiment on the frozen self-distilled print reader."""

from pathlib import Path

OCR = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
BASE = "print_marks6"
RECIPE = "f6f68cf637251e372b50d5a963c0a25334ec95c01f5428863acd790f05939342"
WARM_START = "f1e3d3b6d276fefa29f6aecb79aed65130f47ee932999504c7117779f6dbe908"
PROOF_FONTS = "f0a594d95d922e67cca8ce6241525ad067ca50ed118cd09e20f11305bf5aaf8f"
ARMS = ("repeat", "flat", "paper")
STEPS = 16000
LR = 0.00022
SEED = 16729133
SLOTS = 6
EXPOSURES = 24
