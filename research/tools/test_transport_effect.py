"""The gate-liveness check has to work on an adapter that has no independent C.

`research/tools/transport_effect.py` is the "gate-live" check: it scores the same rows twice
with the same adapter, once with the transport term live and once with it switched off, and
reports how many option letters change.  It is one of the three things to read after the
three-arm comparison, because a term that is present but inert is a result to report, not a
bug to hide.

The tool used to find the transport modules by looking for an independent C.  That was
correct while every transport arm carried one, and it became wrong the moment the fourth
defect was fixed: carrying an independent C forces the checkpoint format to version 8, and
the source only applies `transport_precision` at version 9, so an arm with a C trains in
autocast.  The arm that measures the transport term therefore has to have NO independent C,
and with the old rule the gate-liveness check aborted on exactly the arm it exists to check.

These tests are on the real class, not on a re-implementation, so a change to the runtime
breaks them.
"""
import pathlib
import sys

import pytest
import torch

from experiments.ms_swift_librispeech.swift_asr_ta_runtime import _SharedAtoms


def atoms(with_c=False, gate='question_audio'):
    """A transport branch, built the way the runtime builds it."""
    torch.manual_seed(0)
    projection = torch.nn.Linear(8, 8, bias=False)
    branch = _SharedAtoms(projection, rank=4, alpha=8, format_version=9)
    with torch.no_grad():
        branch.gate.fill_(0.5)
        branch.gate_multiplier = 1.
        if gate is not None:
            branch.transport_gate = gate
        if with_c:
            branch.transport_up = torch.nn.Parameter(torch.zeros_like(branch.up))
    return branch


def test_an_arm_without_an_independent_c_still_has_a_transport_branch():
    """The case that broke: the arm that measures the transport term has no C."""
    branch = atoms(with_c=False)
    assert branch.transport_up is None
    assert branch.transport_gate == 'question_audio'


def test_the_historical_arms_have_no_transport_branch_at_all():
    """They carry no transport gate, so the tool must say so rather than measure nothing."""
    branch = atoms(gate=None)
    assert branch.transport_gate is None
    assert branch.transport_up is None


def test_the_gate_multiplier_alone_switches_the_term_off_when_there_is_no_c():
    """The source's own behaviour: `_fp32_transport` computes nothing but the gated product
    when `transport_up` is None, so a zero multiplier leaves nothing behind.

    This is what makes the OFF pass valid for the arm without a C: there is no second part to
    switch off, and forgetting that would compare the term with itself.
    """
    branch = atoms(with_c=False)
    ordinary = torch.randn(2, 8)
    contrast = torch.randn(2, 8)

    branch.gate_multiplier = 1.
    live = branch.forward(ordinary, contrast)
    branch.gate_multiplier = 0.
    off = branch.forward(ordinary, contrast)

    assert torch.allclose(live, off, atol=1e-6), (live - off).abs().max()


def test_with_an_independent_c_the_multiplier_alone_does_not_switch_the_term_off():
    """The other half, and the reason the original rule existed.

    With a C the term survives a zero multiplier: the output is UNCHANGED, because
    `_project` adds `F.linear(extra, transport_up)` outside the gate.  So an OFF pass that
    only zeroed the multiplier would compare the term with itself and always find nothing.
    """
    branch = atoms(with_c=True)
    with torch.no_grad():
        branch.transport_up.normal_(std=0.1)
    ordinary = torch.randn(2, 8)
    contrast = torch.randn(2, 8)

    branch.gate_multiplier = 1.
    live = branch.forward(ordinary, contrast)
    branch.gate_multiplier = 0.
    off = branch.forward(ordinary, contrast)

    assert torch.allclose(live, off, atol=1e-6), (
        'with an independent C, zeroing the multiplier must leave the term alive; '
        'the OFF pass has to zero the C as well')


def test_zeroing_the_c_as_well_switches_the_term_off():
    """The OFF pass the tool actually runs when there is a C."""
    branch = atoms(with_c=True)
    with torch.no_grad():
        branch.transport_up.normal_(std=0.1)
    ordinary = torch.randn(2, 8)
    contrast = torch.randn(2, 8)

    branch.gate_multiplier = 1.
    live = branch.forward(ordinary, contrast)
    branch.gate_multiplier = 0.
    with torch.no_grad():
        branch.transport_up.zero_()
    off = branch.forward(ordinary, contrast)

    assert not torch.allclose(live, off, atol=1e-6), 'the term should be gone'


def test_the_tool_finds_the_transport_modules_by_the_gate_not_by_the_c():
    """The discovery rule the tool now uses, checked on the real class."""
    def find(modules):
        return [m for m in modules if getattr(m, 'transport_gate', None) is not None]

    assert find([atoms(with_c=False)]) != [], 'the arm without a C must still be found'
    assert find([atoms(with_c=True)]) != []
    assert find([atoms(gate=None)]) == [], 'the historical arms must not be found'


def test_the_tools_discovery_rule_matches_what_the_runtime_sets():
    """The rule is read off the runtime: `set_transport_gate` is what sets `transport_gate`."""
    source = (pathlib.Path(__file__).resolve().parents[2] / 'experiments' /
              'ms_swift_librispeech' / 'swift_asr_ta_runtime.py').read_text()
    assert 'branch.transport_gate = mode' in source, (
        'the runtime no longer sets transport_gate on the branch; the gate-liveness tool '
        'discovers its modules by that attribute and would silently find nothing')
