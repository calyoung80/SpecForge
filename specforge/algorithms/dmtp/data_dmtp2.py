"""DMTP2 data plane.

Tensors, normalization, collation, and the loss-mask prefilter are IDENTICAL
to the dmtp module — the serve-layout window is built at training time by
OnlineDMTP2Model, not by the reader.  Only the reader's strategy tag differs
(feature_dataloader._validate_refs requires refs tagged with the active
strategy), so dmtp2 refs are accepted and dmtp refs stay tagged for Run C
reproducibility.
"""

from specforge.algorithms.dmtp.data import (
    FEATURES,
    NORMALIZER_ID,
    build_collator,
    build_normalizer,
    loss_mask_filter,
)


def build_reader(hidden_states_path, *, run_id, ttt_length, max_len):
    from specforge.runtime.data_plane.offline_reader import OfflineManifestReader

    return OfflineManifestReader(
        hidden_states_path,
        run_id=run_id,
        strategy="dmtp2",
        feature_keys=(*FEATURES, "mtp_hidden_version"),
        target_repr=None,
        ttt_length=ttt_length,
        max_len=max_len,
    )
