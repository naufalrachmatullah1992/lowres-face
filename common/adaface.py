"""Independent frozen recogniser for the identity analysis: AdaFace IR-101 trained on WebFace4M
(CVLFace release, https://huggingface.co/minchul/cvlface_adaface_ir101_webface4m). Input: RGB 112x112, (x-127.5)/127.5,
identical to the ArcFace preprocessing used elsewhere in this code."""
from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import torch

ADAFACE_DIR = Path(__file__).resolve().parent.parent / "models" / "adaface_ir101_webface4m"


def _backbone_cls():
    if "fvcore.nn" not in sys.modules:          # model.py imports fvcore only for FLOP counting
        fv = types.ModuleType("fvcore"); fvn = types.ModuleType("fvcore.nn"); fvn.flop_count = None
        sys.modules["fvcore"] = fv; sys.modules["fvcore.nn"] = fvn
    spec = importlib.util.spec_from_file_location("adaface_iresnet", ADAFACE_DIR / "models" / "iresnet" / "model.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m.Backbone


def adaface_ir101():
    return _backbone_cls()(input_size=(112, 112), num_layers=100, mode="ir")


def convert_safetensors(out_pth: Path | None = None) -> Path:
    """One-off: strip the 'model.net.' prefix of the CVLFace safetensors and save a plain state_dict."""
    from safetensors.torch import load_file
    sd = load_file(ADAFACE_DIR / "model.safetensors")
    sd = {k[len("model.net."):]: v for k, v in sd.items() if k.startswith("model.net.")}
    out_pth = out_pth or ADAFACE_DIR / "adaface_ir101_webface4m.pth"
    torch.save(sd, out_pth)
    return out_pth
