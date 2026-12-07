#!/usr/bin/env python3
"""Offline numerical validation of the mtp_prefix_conditioner port.

Loads the REAL mtp_prefix_conditioner weights from the released
Qwen3.6-27B-DMTP artifact and checks that this repo's MTPT1Residual port
(specforge/modeling/draft/dmtp_residual.py) reproduces the artifact's
reference implementation (mtp_t1_residual.py shipped in the artifact dir)
bit-for-bit on random inputs.

Run (CPU only, no NPU/GPU needed):
  python3 tools/validate_dmtp_residual_port.py
"""
import importlib.util
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
ARTIFACT = Path("/mnt/cephfs/weight/Qwen3.6-27B-DMTP")


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    sys.path.insert(0, str(REPO))
    # reference implementation, shipped inside the artifact
    reference = load_module("mtp_t1_residual_ref", ARTIFACT / "mtp_t1_residual.py")
    # the port (import the module file directly to avoid package side effects)
    port = load_module("dmtp_residual_port", REPO / "specforge/modeling/draft/dmtp_residual.py")

    hidden, rank, eps = 5120, 256, 1e-6
    ref = reference.MTPT1Residual(hidden, rank=rank, eps=eps).to(torch.bfloat16)
    ours = port.MTPT1Residual(hidden, rank=rank, eps=eps).to(torch.bfloat16)

    # transplant the REAL trained weights from the artifact
    from safetensors.torch import load_file

    tensors = load_file(str(ARTIFACT / "model.safetensors"))
    down = tensors["mtp_prefix_conditioner.down.weight"]
    up = tensors["mtp_prefix_conditioner.up.weight"]
    print(f"artifact down {tuple(down.shape)} {down.dtype}, up {tuple(up.shape)} {up.dtype}")
    assert tuple(down.shape) == (rank, hidden) and tuple(up.shape) == (hidden, rank)
    ref.down.weight.data.copy_(down)
    ref.up.weight.data.copy_(up)
    ours.down.weight.data.copy_(down)
    ours.up.weight.data.copy_(up)

    torch.manual_seed(0)
    ok = True
    for trial in range(8):
        emb = torch.randn(3, 8, hidden, dtype=torch.bfloat16)
        mtp = torch.randn(3, hidden, dtype=torch.bfloat16) * 3.0
        out_ref = ref(emb, mtp)
        out_ours = ours(emb, mtp)
        same = torch.equal(out_ref, out_ours)
        maxdiff = (out_ref.float() - out_ours.float()).abs().max().item()
        print(f"trial {trial}: bitwise-equal={same} max|diff|={maxdiff:.3e}")
        ok = ok and same
        # also check the residual-only path used by fuse_mtp
        r_ref = ref.residual(mtp) if hasattr(ref, "residual") else None
        if r_ref is not None:
            r_ours = ours.residual(mtp)
            same_r = torch.equal(r_ref, r_ours)
            ok = ok and same_r
    print("VALIDATE-PASS" if ok else "VALIDATE-FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
