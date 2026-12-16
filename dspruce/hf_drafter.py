"""Load a public drafter that ships its own Hugging Face model code (z-lab DFlash: modeling_dflash.py; Domino:
dflash.py) from its checkpoint directory, as its authors' spec_generate expects it."""
from __future__ import annotations

import importlib.util
import os

import torch

CODE = {"domino": "dflash.py", "dflash": "modeling_dflash.py"}


def load_drafter(kind, d, device):
    spec = importlib.util.spec_from_file_location(f"hfdraft_{kind}", os.path.join(d, CODE[kind]))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    m = mod.DFlashDraftModel.from_pretrained(d, dtype=torch.bfloat16).to(device).eval()
    return m
