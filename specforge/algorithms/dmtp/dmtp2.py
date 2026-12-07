"""Serve-layout DMTP training: [A, T1+delta, MASK x 6], anchor = A, loss T2..T7.

Run D P0/P5 finding: the public-branch ``OnlineDMTPModel`` trains the window
[T1+delta, MASK x 7] (anchor = T1, one known slot, loss over T2..T8), while
the serve consumer (vllm-ascend ``Qwen3DMTPForCausalLM``) and the reference
artifact contract draft on

    [A, T1 + delta, MASK, MASK, MASK, MASK, MASK, MASK]

with ``known_prefix_tokens: 2`` and ``dflash_proposal_token_count: 6``
(T1 from the native MTP head, T2..T7 from the draft's six MASK slots).
The blog (D-MTP section 4) states it explicitly: build [A, T1, MASK x 6],
supervise the six continuation positions, and give the known
first-candidate input slot no draft prediction loss.

Training on any other layout is a train/serve skew: the block-relative
slot index feeds the block attention masks and the block_size-8 grouped
convolution, so a draft trained on [T1+delta, M x 7] is evaluated at serve
time on a layout it has never seen.

This module keeps ``OnlineDMTPModel`` untouched (Run C stays reproducible)
and adds:

* ``OnlineDMTP2Model`` — anchor = A's position (the emitted, not yet
  processed token); slot 0 = E(A), slot 1 = E(T1) + conditioner(mtp_hidden
  at A's position — the MTP hidden that predicts T1, same absolute index
  the old algorithm gathered); target context ends strictly before A
  (``context_offset = 0``, the stock family semantics); loss supervision
  only on slots 2..7 via ``min_supervised_position = 1`` (the chain metrics
  keep slot 1 supervised through the family-forward metric mask).
* ``DMTP2TrainStrategy`` — the "dmtp2" training strategy, same feature
  contract as dmtp (input_ids, hidden_states, loss_mask, mtp_hidden).
"""

import torch

from specforge.algorithms.common.dflash_family_model import OnlineDFlashModel
from specforge.algorithms.dmtp.model import OnlineDMTPModel, DMTPTrainStrategy


class OnlineDMTP2Model(OnlineDMTPModel):
    """DMTP in the serve block layout; see the module docstring."""

    # Anchor is A (not T1): the family's stock context semantics already
    # end the target context strictly before the anchor, which is exactly
    # "features end at x_{a-1}" from the reference.  The old dmtp
    # algorithm needed -1 because its anchor pointed one position ahead.
    context_offset = 0

    # Slots 0 (A) and 1 (T1) are known inputs and carry no loss; the
    # family forward reads this attribute to build the loss weight mask
    # (and keeps the metric chains flowing through slot 1).
    min_supervised_position = 1

    def _sample_anchor_positions(
        self, seq_len, loss_mask, device, max_valid_anchors=None
    ):
        # A needs at least one preceding context token (the target context
        # is x_0..x_{a-1}); the base sampler then enforces that A's token
        # and its first target are supervised.
        eligible = loss_mask.clone()
        eligible[:, :1] = 0
        return OnlineDFlashModel._sample_anchor_positions(
            self, seq_len, eligible, device, max_valid_anchors=max_valid_anchors
        )

    def _create_noise_embed(
        self, input_ids, anchor_positions, block_keep_mask, *, mtp_hidden
    ):
        # Base layout: slot 0 = E(anchor token) = E(A); slots 1..7 = E(MASK).
        embeddings = OnlineDFlashModel._create_noise_embed(
            self, input_ids, anchor_positions, block_keep_mask
        )
        batch, blocks = anchor_positions.shape
        seq_len = input_ids.shape[1]

        # T1 = the ground-truth token at anchor+1 (training_T1_source:
        # ground_truth; inference switches to the native-MTP proposal).
        t1_indices = (anchor_positions + 1).clamp(max=seq_len - 1)
        t1_ids = torch.gather(input_ids, 1, t1_indices)
        t1_embeddings = self.embed_tokens(t1_ids)

        # The MTP hidden at A's position is the one that predicts T1 — the
        # same absolute index the old algorithm gathered (anchor_old - 1
        # with anchor_old = T1's position).  Capture alignment unchanged.
        predictors = mtp_hidden.gather(
            1, anchor_positions.unsqueeze(-1).expand(-1, -1, mtp_hidden.shape[-1])
        )
        fused = self.draft_model.fuse_mtp(t1_embeddings, predictors)

        embeddings = embeddings.reshape(batch, blocks, self.block_size, -1)
        slot1 = torch.where(block_keep_mask.unsqueeze(-1), fused, embeddings[:, :, 1])
        window = torch.cat(
            [embeddings[:, :, :1], slot1.unsqueeze(2), embeddings[:, :, 2:]], dim=2
        )
        return window.flatten(1, 2)


class DMTP2TrainStrategy(DMTPTrainStrategy):
    name = "dmtp2"
    required_features = DMTPTrainStrategy.required_features
