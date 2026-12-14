#!/bin/bash
# Slurm job: 2-minute check that PyTorch and CLIP ViT-L/14 run on the GPU.
cd "${SLURM_SUBMIT_DIR:-.}" || exit 1
echo "gpu test job ${SLURM_JOB_ID:-} on $(hostname), $(date)"
nvidia-smi -L 2>/dev/null
source starter/common.sh
python - <<'EOF'
import os, sys, torch, clip
ok = torch.cuda.is_available()
print("torch", torch.__version__, "| CUDA build", torch.version.cuda, "| GPU usable:", ok)
if not ok:
    print("TEST FAILED: no usable GPU")
    sys.exit(1)
print("GPU:", torch.cuda.get_device_name(0))
name = "ViT-L/14"
if not os.path.exists(os.path.expanduser("~/.cache/clip/ViT-L-14.pt")):
    name = os.path.expanduser("~/.cache/clip_fallback/ViT-L-14.pt")
model, preprocess = clip.load(name, device="cuda")
with torch.no_grad():
    t = model.encode_text(clip.tokenize(["a photo of a ripe banana"]).cuda())
print("CLIP ViT-L/14 runs on the GPU, text vector size", t.shape[-1])
print("TEST PASSED")
EOF
