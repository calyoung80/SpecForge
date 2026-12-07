"""DFlash backbone with the artifact-matching mtp_prefix_conditioner (rank-r residual).

This replaces the public-branch ``DMTPDraftModel`` fusion (``mtp_fusion`` Linear,
``Linear(width + mtp_width -> width)``), which does NOT match the released
Piggy12/Qwen3.6-27B-DMTP artifact parameterization. The artifact (and
vllm-ascend PR #23262's MTPT1Residual) uses:

    RMSNorm(fp32, no learnable weight) -> down(H -> r) -> SiLU -> up(r -> H)

injected ADDITIVELY on the T1 input embedding. Parameter names in the exported
checkpoint: ``mtp_prefix_conditioner.down.weight [r, H]`` and
``mtp_prefix_conditioner.up.weight [H, r]``.

Reference implementation: /mnt/cephfs/weight/Qwen3.6-27B-DMTP/mtp_t1_residual.py
(validation: tools/validate_dmtp_residual_port.py).

Status: DRAFT PORT — numerically validated against the artifact weights, but not
yet end-to-end trained. Before GLM training, review the open points in
/mnt/cephfs/dmtp/patches/README-mtp-prefix-conditioner-port.md.
"""

import torch
import torch.nn.functional as F
from torch import nn

try:  # normal in-package use
    from .dflash import DFlashDraftModel
    from .registry import register_draft
except ImportError:  # standalone load for offline numerical validation
    DFlashDraftModel = object  # type: ignore[assignment,misc]

    def register_draft(cls):
        return cls


class MTPT1Residual(nn.Module):
    """Artifact-matching conditioner (reference: Qwen3.6-27B-DMTP/mtp_t1_residual.py)."""

    def __init__(self, hidden_size, rank=256, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.down = nn.Linear(hidden_size, rank, bias=False)
        self.up = nn.Linear(rank, hidden_size, bias=False)

    @staticmethod
    def _rms_norm(h, eps):
        h32 = h.float()
        normalized = h32 * h32.square().mean(-1, keepdim=True).add(eps).rsqrt()
        return normalized.to(h.dtype)

    def residual(self, mtp_hidden):
        h = mtp_hidden.detach()
        return self.up(F.silu(self.down(self._rms_norm(h, self.eps))))

    def forward(self, embeddings, mtp_hidden):
        """Runtime block layout [B, 8, H] = [A, T1, MASK*6]; inject at slot 1 (T1)."""
        if embeddings.ndim != 3 or embeddings.shape[1] != 8:
            raise ValueError("Expected [B,8,H]=[A,T1,MASK*6]")
        if mtp_hidden.shape != embeddings[:, 1].shape:
            raise ValueError("Expected the MTP hidden that predicted T1")
        residual = self.residual(mtp_hidden)
        return torch.cat(
            (
                embeddings[:, :1],
                embeddings[:, 1:2] + residual[:, None].to(embeddings.dtype),
                embeddings[:, 2:],
            ),
            dim=1,
        ).contiguous()


@register_draft
class DMTPResidualDraftModel(DFlashDraftModel):
    """DMTP draft with the artifact-matching rank-r T1 residual conditioner.

    dflash_config keys consumed:
      - ``mtp_prefix_rank``   (default 256)
      - ``mtp_prefix_eps``    (default 1e-6)

    ``fuse_mtp`` keeps the public branch's call signature
    (token_embedding [.., H], mtp_hidden [.., mtp_width]) so
    ``specforge.algorithms.dmtp.model.OnlineDMTPModel`` works unmodified;
    only the fusion semantics change (additive residual instead of a
    concatenated Linear projection).
    """

    def __init__(self, config, **kwargs):
        super().__init__(config, **kwargs)
        dflash = getattr(config, "dflash_config", None) or {}
        width = config.hidden_size
        mtp_width = int(getattr(config, "target_hidden_size", width))
        rank = int(dflash.get("mtp_prefix_rank", 256))
        eps = float(dflash.get("mtp_prefix_eps", 1e-6))
        self.mtp_prefix_conditioner = MTPT1Residual(mtp_width, rank=rank, eps=eps)
        # Zero-init the up projection: the residual starts at exactly zero, so
        # warm-starting from a plain DFlash2 checkpoint begins as identity.
        nn.init.zeros_(self.mtp_prefix_conditioner.up.weight)

    def fuse_mtp(self, token_embedding, mtp_hidden):
        residual = self.mtp_prefix_conditioner.residual(mtp_hidden)
        return token_embedding + residual.to(token_embedding.dtype)

    def spec_generate(self, *args, **kwargs):
        raise NotImplementedError(
            "DMTP inference requires native MTP prediction and fusion; "
            "the standard DFlash generation loop is not compatible"
        )
