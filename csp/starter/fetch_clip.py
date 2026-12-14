"""Download the CLIP weights the baseline uses (ViT-L/14, and ViT-B/32 for the size comparison).

1. Official OpenAI URL through the clip library, which checks the SHA256 -> ~/.cache/clip/<name>.pt
2. If that fails: the same OpenAI weights as redistributed by OpenCLIP/timm on the Hugging Face hub,
   checked by building CSP's CLIP model from them -> ~/.cache/clip_fallback/<name>.pt
run_clip.sh uses the official file when present, otherwise the fallback.
Exit code 1 only if ViT-L/14 (the paper's model) could not be obtained at all.
"""
import os
import sys
import urllib.request

import torch

REPO = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
sys.path.insert(0, REPO)

from clip.clip import _MODELS, _download  # noqa: E402

ROOT = os.path.expanduser("~/.cache/clip")
FALLBACK = os.path.expanduser("~/.cache/clip_fallback")
HF = {
    "ViT-L/14": ["https://huggingface.co/timm/vit_large_patch14_clip_224.openai/resolve/main/open_clip_pytorch_model.bin"],
    "ViT-B/32": ["https://huggingface.co/timm/vit_base_patch32_clip_224.openai/resolve/main/open_clip_pytorch_model.bin"],
}


def official(name):
    try:
        path = _download(_MODELS[name], ROOT)
        print(f"{name}: official weights at {path}")
        return True
    except Exception as e:  # network or checksum problem
        print(f"{name}: official download failed ({e})")
        partial = os.path.join(ROOT, os.path.basename(_MODELS[name]))
        if os.path.exists(partial):  # don't leave a broken file that run_clip.sh would pick up
            os.remove(partial)
        return False


def fallback(name):
    from clip_modules.model_loader import build_model
    os.makedirs(FALLBACK, exist_ok=True)
    target = os.path.join(FALLBACK, name.replace("/", "-") + ".pt")
    if os.path.exists(target):
        print(f"{name}: fallback weights already at {target}")
        return True
    for url in HF[name]:
        tmp = target + ".download"
        try:
            print(f"{name}: trying {url}")
            urllib.request.urlretrieve(url, tmp)
            sd = torch.load(tmp, map_location="cpu", weights_only=False)
            if isinstance(sd, dict) and "state_dict" in sd:
                sd = sd["state_dict"]
            sd = {k[len("module."):] if k.startswith("module.") else k: v for k, v in sd.items()}
            build_model(dict(sd))  # raises if the keys don't match OpenAI CLIP
            torch.save(sd, target)
            os.remove(tmp)
            print(f"{name}: fallback weights saved at {target}")
            return True
        except Exception as e:
            print(f"{name}: fallback failed ({e})")
            if os.path.exists(tmp):
                os.remove(tmp)
    return False


ok = {}
for name in ["ViT-L/14", "ViT-B/32"]:
    ok[name] = official(name) or fallback(name)
print("CLIP weights:", ok)
sys.exit(0 if ok["ViT-L/14"] else 1)
