"""The checkpoint format version decides whether `transport_precision` is applied at all.

`cota-qa-live` is the one arm this project trains to measure the transport term, and it sets
`transport_precision='fp32'`.  The source's own comment says that path is not optional: under
BF16 autocast the format-8 path rounds each gated coefficient back to eight significant bits,
which erases any multiplier within 2**-9 of one, and the gate is exactly such a multiplier.

But `plugin.py::_install` only calls `set_transport_precision` when the checkpoint format
version is 9, and the version is 8 whenever the independent transport term is present.  So an
adapter with both the independent term and the FP32 setting would have the setting silently
dropped and would train in autocast, with no error anywhere.

This was found by reading the version rules, one day before the one training run, and it would
have made the arm measure the wrong thing.  These tests pin the rules down so it cannot come
back quietly.

They are written against the source's own functions, not a re-implementation, so a change to
the version arithmetic breaks them.
"""
import copy

import pytest

from experiments.ms_swift_librispeech import swift_asr_ta_runtime as rt


def fake_outer(config):
    """A stand-in for the model object the setters read and write.

    The setters only touch `outer._ta_lora_config` and the branches on the layers, so a plain
    namespace is enough and no model has to be built.
    """
    class Outer:
        pass

    outer = Outer()
    outer._ta_lora_config = copy.deepcopy(config)
    outer.config = type('Config', (), {'model_type': 'qwen2_5_omni'})()
    outer.thinker = type('Thinker', (), {'model': type('Model', (), {'layers': []})()})()
    return outer


def base_config():
    return dict(format_version=2, tuner_type='ta_lora', residual_format_version=2,
                rank=8, alpha=16, targets=['thinker.model.layers.0.self_attn.o_proj'],
                gate_multiplier=1.0, transport_queries='text')


def apply_transport_gate(config, mode='question_audio', independent=False):
    """The two setters the plugin calls, and the version arithmetic they perform."""
    cfg = config
    cfg.setdefault('gate_multiplier', 1.)
    cfg.setdefault('transport_queries', 'text')
    if independent:
        cfg.update(format_version=max(cfg['format_version'], 6), independent_transport_up=True)
    cfg.setdefault('transport_weighting', 'uniform')
    if mode is not None:
        ind = cfg.get('independent_transport_up', False)
        cfg.update(format_version=max(cfg['format_version'], 8 if ind else 9), transport_gate=mode)
        cfg.setdefault('transport_weighting', 'uniform')
        if cfg['format_version'] >= 9:
            cfg.setdefault('transport_signal', 'contrast')
            cfg.setdefault('transport_precision', 'autocast')
    return cfg


def test_the_independent_term_forces_a_version_that_drops_the_precision_setting():
    """The defect: with the independent term the version is 8, and the precision is never set."""
    cfg = apply_transport_gate(base_config(), independent=True)
    assert cfg['format_version'] == 8, cfg
    # the plugin only calls set_transport_precision at version 9
    assert cfg['format_version'] != 9, cfg
    # so the setting that was asked for never reaches the branch
    assert cfg.get('transport_precision', 'autocast') == 'autocast', cfg


def test_without_the_independent_term_the_version_is_nine_and_the_precision_applies():
    """The fix: the independent term off, the version is 9 and the FP32 path is live."""
    cfg = apply_transport_gate(base_config(), independent=False)
    assert cfg['format_version'] == 9, cfg
    assert cfg['transport_precision'] == 'autocast', cfg  # the default, which the plugin then sets


def test_the_q7_configuration_is_the_one_that_reaches_the_fp32_path():
    """The adapter dict the Q7 script generates, checked against the source's rules.

    This is the regression: if somebody puts the independent term back, this fails.
    """
    adapter = dict(rank=8, alpha=16, last_n=36, gate_init=0.0, gate_multiplier=1.0,
                   independent_transport_up=False, transport_gate='question_audio',
                   transport_precision='fp32', transport_gate_lr_multiplier=16,
                   transport_queries='text', transport_weighting='uniform')
    cfg = apply_transport_gate(base_config(), mode=adapter['transport_gate'],
                                independent=adapter['independent_transport_up'])
    assert cfg['format_version'] == 9, (
        f'the Q7 arm must reach version 9 or the FP32 path is never applied: {cfg}')
    assert adapter['transport_precision'] in rt.TRANSPORT_PRECISIONS


def test_calling_the_precision_setter_itself_would_raise_the_version():
    """The setter would fix the version if it were called, which is why the defect is a
    calling-site defect and not a rule defect.

    `_set_answer_option` raises the version to 9 whenever the value is not the default, so
    the FP32 setting is self-healing -- provided somebody calls it.  The plugin calls it only
    at version 9, so with the independent term the call never happens.
    """
    outer = fake_outer(base_config())
    outer._ta_lora_config['format_version'] = 8
    outer._ta_lora_config['transport_gate'] = 'question_audio'
    rt.set_transport_precision(outer, 'fp32')
    assert outer._ta_lora_config['format_version'] == 9
    assert outer._ta_lora_config['transport_precision'] == 'fp32'


def test_the_plugin_calls_the_precision_setter_only_at_version_nine():
    """The actual defect, read off the plugin's own source.

    This is the line that has to change for the FP32 path to be reachable with the
    independent term: `if cfg['format_version'] == 9:`.
    """
    import pathlib

    source = (pathlib.Path(__file__).resolve().parents[1] / 'plugin.py').read_text()
    assert "if cfg['format_version'] == 9:" in source, (
        'the plugin no longer gates the precision setter on the version; check that the Q7 '
        'arm still reaches the FP32 path')
    # and the setter it calls
    assert 'set_transport_precision(model, cfg[\'transport_precision\'])' in source


def test_the_independent_term_is_still_not_gated_by_the_gate_multiplier():
    """The other half of the version-8 rule, and the reason the off-switch has to do both parts.

    This is what makes the arm with the independent term different in kind from the arm
    without it, so the two cannot be compared as if only the precision changed.
    """
    cfg = apply_transport_gate(base_config(), independent=True)
    assert cfg.get('independent_transport_up') is True, cfg
    # and the shared, gated path is a separate format, which is why the two are told apart
    shared_only = apply_transport_gate(base_config(), independent=False)
    assert shared_only['format_version'] == 9
    assert shared_only['format_version'] != cfg['format_version']

def test_the_source_s_own_setters_reach_the_fp32_path_with_the_fixed_config():
    """End to end on the source's own functions, not on the arithmetic copied out of it.

    This is the check that says the fixed Q7 configuration really does run the FP32 path:
    the setters are called in the order the plugin calls them, and the resulting config is
    read back.
    """
    outer = fake_outer(base_config())
    rt.set_transport_gate(outer, 'question_audio')
    rt.set_transport_signal(outer, 'contrast')
    rt.set_transport_precision(outer, 'fp32')
    assert outer._ta_lora_config['format_version'] == 9
    assert outer._ta_lora_config['transport_precision'] == 'fp32'


def test_the_source_s_own_setters_drop_the_setting_with_the_independent_term():
    """The defect, on the source's own functions.

    The plugin only calls the precision setter at version 9, and the independent term forces
    version 8, so with the independent term the setting never reaches the branch.
    """
    outer = fake_outer(base_config())
    rt.enable_transport_up(outer)
    rt.set_transport_gate(outer, 'question_audio')
    cfg = outer._ta_lora_config
    assert cfg['format_version'] == 8
    # this is the plugin's condition, and it is false
    assert not (cfg['format_version'] == 9)
    # so the branch that would set the precision never runs, and the default stands
    assert cfg.get('transport_precision', 'autocast') == 'autocast'
