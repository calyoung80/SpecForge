"""DMTP2 (serve-layout [A, T1+delta, MASK x 6]) algorithm registration.

Mirrors ``dmtp.providers`` (name "dmtp", proven by Run C) with the
dmtp2 model/strategy and the DMTP2ResidualDraftModel architecture.
The data contract is unchanged: input_ids, hidden_states, loss_mask,
mtp_hidden — the C-batch capture loads as-is.
"""

from dataclasses import replace

from specforge.algorithms.common.providers import make_registration
from specforge.algorithms.dmtp import data
from specforge.algorithms.dmtp import data_dmtp2 as data2
from specforge.algorithms.dflash import providers as dflash

ARCHITECTURE = "DMTP2ResidualDraftModel"


def build_step(wrapped_model, **_):
    from .dmtp2 import DMTP2TrainStrategy

    return DMTP2TrainStrategy(wrapped_model)


def build_training_model(config, draft_model, draft_config, target_config, tokenizer):
    from specforge.algorithms.model_providers import _build_dflash_family_model

    from .dmtp2 import OnlineDMTP2Model

    return _build_dflash_family_model(
        config,
        draft_model,
        tokenizer,
        lambda common: OnlineDMTP2Model(
            **common,
            loss_type=config.training.loss_type,
            dpace_alpha=config.training.dpace_alpha,
            lk_loss_type=config.training.lk_loss_type,
            kl_scale=config.training.kl_scale,
            kl_decay=config.training.kl_decay,
            teacher_metrics=config.training.dflash_teacher_metrics,
            fused_logits_loss=config.training.fused_logits_loss,
            selector_loss_alpha=config.training.dflash2_selector_loss_alpha,
        ),
    )


def select_layout(config):
    return replace(
        dflash.select_server_capture_layout(config), mtp_hidden_feature="mtp_hidden"
    )


def resume_contract(config, draft_model, training_model):
    contract = {
        key.replace("dflash_", "dmtp2_", 1): value
        for key, value in dflash.resume_contract(
            config, draft_model, training_model
        ).items()
    }
    contract.update(
        {
            "dmtp2_alignment": "serve_layout_a_t1_v1",
            "dmtp2_context_offset": 0,
            "dmtp2_anchor": "A",
            "dmtp2_window": "A_T1_MASK6",
        }
    )
    return contract


def create_registration():
    base = dflash.algorithm_spec()
    contracts = tuple(
        replace(
            contract,
            required_tensors=set(data.FEATURES),
            storage=(
                replace(
                    contract.storage,
                    required_tensors=set(data.FEATURES),
                    normalizer=data.NORMALIZER_ID,
                )
                if contract.storage
                else None
            ),
        )
        for contract in base.feature_contracts
    )
    spec = replace(
        base,
        name="dmtp2",
        feature_contracts=contracts,
        draft=replace(
            base.draft,
            compatible_architectures={ARCHITECTURE},
            default_architecture=ARCHITECTURE,
        ),
    )
    providers = dflash.algorithm_providers()
    providers = replace(
        providers,
        algorithm_name="dmtp2",
        step=replace(providers.step, build=build_step, resume_contract=resume_contract),
        model=replace(
            providers.model,
            build_training_model=build_training_model,
            loss_mask_filter=data.loss_mask_filter,
            draft_config=replace(
                providers.model.draft_config,
                architecture=ARCHITECTURE,
                compatible_architectures={ARCHITECTURE},
                # Kept identical to the proven dmtp registration (Run C):
                # this field describes the public-branch auto_map, which the
                # trainer does not enforce against the chosen architecture.
                expected_auto_map_model="dmtp.DMTPDraftModel",
            ),
        ),
        offline=tuple(
            replace(
                item,
                normalizer_id=data.NORMALIZER_ID,
                capture_layout=None,
                build_reader=data2.build_reader,
                build_normalizer=data2.build_normalizer,
                build_collator=data2.build_collator,
            )
            for item in providers.offline
        ),
        server_streaming=tuple(
            replace(
                item,
                layout=replace(item.layout, mtp_hidden_feature="mtp_hidden"),
                select_layout=select_layout,
                build_collator=data.build_collator,
            )
            for item in providers.server_streaming
        ),
    )
    return make_registration(spec, providers)
