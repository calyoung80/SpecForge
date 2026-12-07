"""DMTP2: the DFlash2-conv DMTP draft matching the serve artifact contract.

Consumer (vllm-ascend-dmtp ``qwen3_dmtp.py`` PR #23262, class
``Qwen3DMTPForCausalLM`` over ``DFlash2Qwen3ForCausalLM``) consumes an
83-key checkpoint with these properties, all verified during the Run D
P0/P5 probes:

* DFlash2 backbone — a grouped dynamic depthwise conv around every
  attention/MLP plus a rank-256 candidate selector re-ranking the shared
  target head's top-k.
* ``hidden_norm`` on the target-context projection is ZERO-CENTERED
  (Gemma-style: scale = 1 + gamma).  The reference export carries
  ``hidden_norm_zero_centered_gamma: true`` and its values sit near zero
  (mean -0.09), while the original GLM Dflash2 draft stores plain-RMSNorm
  values (mean 1.01).  Serving runs GemmaRMSNorm, so the trained artifact
  must store the zero-centered convention; the warm start converts
  ``gamma_zero_centered = gamma_plain - 1`` in the skeleton-prep script.
* ``mtp_prefix_conditioner`` = MTPT1Residual
  (RMSNorm fp32 -> down -> SiLU -> up), its residual added only to the
  T1 input embedding (slot 1 of the serve window [A, T1, MASK x 6]).

Freeze set (23 keys, matching the frozen spec dmtp83_spec.json):
20 conv params (10x base_kernel + 10x kernel_projection) + 3 selector
params (predecessor_codebook, successor_codebook, hidden_projection).
Trained set (60 keys): backbone q/attn/mlp/norms (55) + fc + hidden_norm +
norm + conditioner (down/up).  The reference recipe trains the selector as
well; Run D freezes it because our capture (24,936 windows) is ~10x smaller
than the reference dataset, so 80M-parameter codebooks would overfit.
Deviation recorded in dmtp83_spec.json.

Status: NEW for Run D — gated by G5 (key-for-key vs frozen spec), G6a
(cold-start gradient gate), G6 (double-forward vs reference weights).
"""

import torch
import torch.nn.functional as F
from torch import nn

from .dflash2 import DFlash2DraftModel, DFlashGroupedConv
from .dmtp_residual import MTPT1Residual
from .registry import register_draft


class ZeroCenteredRMSNorm(nn.Module):
    """Gemma-style RMSNorm matching vllm's GemmaRMSNorm numerics.

    y = x_fp32 * rsqrt(mean(x_fp32^2) + eps) * (1 + gamma), cast back.
    gamma=0 is the identity scale, the natural zero-init.
    """

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(hidden_size))

    def _norm(self, hidden_states: torch.Tensor) -> torch.Tensor:
        variance = hidden_states.float().pow(2).mean(-1, keepdim=True)
        return hidden_states.float() * torch.rsqrt(variance + self.eps)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        output = self._norm(hidden_states)
        output = output * (1.0 + self.weight.float())
        return output.type_as(hidden_states)


@register_draft
class DMTP2ResidualDraftModel(DFlash2DraftModel):
    """DMTP draft on the DFlash2 conv backbone (83-key serve artifact).

    dflash_config keys consumed (beyond the DFlash2 ones):
      - ``mtp_prefix_rank``   (default 256)
      - ``mtp_prefix_eps``    (default 1e-6)

    ``fuse_mtp`` keeps the call signature used by the dmtp-family
    training algorithms; OnlineDMTP2Model calls it on the T1 embedding
    of the serve-layout window [A, T1, MASK x 6].
    """

    def __init__(self, config, **kwargs):
        super().__init__(config, **kwargs)
        dflash = getattr(config, "dflash_config", None) or {}
        width = config.hidden_size
        mtp_width = int(getattr(config, "target_hidden_size", width))
        rank = int(dflash.get("mtp_prefix_rank", 256))
        eps = float(dflash.get("mtp_prefix_eps", 1e-6))
        self.mtp_prefix_conditioner = MTPT1Residual(mtp_width, rank=rank, eps=eps)
        # Zero-init the up projection: the residual starts at exactly zero,
        # so warm-starting from the original DFlash2 draft begins as the
        # identity (reference: "better suited to continued fine-tuning").
        nn.init.zeros_(self.mtp_prefix_conditioner.up.weight)

        # Serve-correct hidden_norm: the consumer class instantiates
        # GemmaRMSNorm for the context projection (zero-centered gamma).
        # Replace the plain RMSNorm built by the DFlash base so training
        # and the artifact agree with the serve-side function.
        self.hidden_norm = ZeroCenteredRMSNorm(width, eps=config.rms_norm_eps)

        self._freeze_dflash2_constants()

    def _freeze_dflash2_constants(self) -> None:
        """Freeze the 23 DFlash2-constant keys: 20 conv + 3 selector."""
        for module in self.modules():
            if isinstance(module, DFlashGroupedConv):
                for parameter in module.parameters():
                    parameter.requires_grad_(False)
        selector = getattr(self, "candidate_selector", None)
        if selector is not None:
            for parameter in selector.parameters():
                parameter.requires_grad_(False)

    def fuse_mtp(self, token_embedding, mtp_hidden):
        """Add the conditioner residual (used on the T1 slot embedding)."""
        residual = self.mtp_prefix_conditioner.residual(mtp_hidden)
        return token_embedding + residual.to(token_embedding.dtype)

    def spec_generate(self, *args, **kwargs):
        raise NotImplementedError(
            "DMTP inference requires native MTP prediction and fusion; "
            "the standard DFlash generation loop is not compatible"
        )
