"""The gate multiplier does NOT switch the whole transport term off.

The transport term has two independent parts, and only one of them is multiplied by the gate:

    gated:       up @ (gate * gate_multiplier * extra)
    independent: transport_up @ extra

`swift_asr_ta_runtime.py::_project` and `::_fp32_transport` both add the independent term
OUTSIDE the gate.  So an adapter with an independent C is still fully alive when the gate
multiplier is zero, and a measurement that compares "multiplier one" against "multiplier zero"
on such an adapter compares the transport term with itself.

That distinction is what makes `research/tools/transport_effect.py` able to measure anything at
all: its OFF pass has to switch off both parts.

These tests are at the level of the adapter, not the model: they call the shared-atoms forward
directly, which is where the two paths are written.
"""
import torch
import torch.nn.functional as F

from experiments.ms_swift_librispeech.swift_asr_ta_runtime import _SharedAtoms


def atoms(seed=0, rank=4, dim=8, with_c=True):
    torch.manual_seed(seed)
    projection = torch.nn.Linear(dim, dim, bias=False)
    shared = _SharedAtoms(projection, rank=rank, alpha=2 * rank, format_version=8)
    if with_c:
        shared.transport_up = torch.nn.Parameter(torch.randn_like(shared.up))
    # `up` starts at zero (the PEFT convention) and `gate` at zero, so both are given non-zero
    # values here: with them at zero the gated term is zero for every multiplier and the tests
    # would pass without measuring anything.
    with torch.no_grad():
        shared.up.normal_(0, 0.5)
        shared.gate.fill_(1.0)
    return shared


def test_the_gated_term_follows_the_multiplier():
    shared = atoms()
    ordinary = torch.randn(2, 8)
    contrast = torch.randn(2, 8)

    shared.gate_multiplier = 1.
    on = shared(ordinary, contrast)
    shared.gate_multiplier = 0.
    off = shared(ordinary, contrast)

    assert not torch.allclose(on, off), 'the multiplier must switch the gated term off'


def test_the_independent_term_survives_a_zero_multiplier():
    """This is the defect: with an independent C, multiplier zero does not switch the term off."""
    shared = atoms(with_c=True)
    ordinary = torch.randn(2, 8)
    contrast = torch.randn(2, 8)

    shared.gate_multiplier = 1.
    on = shared(ordinary, contrast)
    shared.gate_multiplier = 0.
    off = shared(ordinary, contrast)

    assert not torch.allclose(on, off), (
        'with an independent C the term is still alive at multiplier zero, so the multiplier '
        'alone is NOT an off switch')


def test_zeroing_the_independent_term_really_switches_everything_off():
    """What the transport-effect tool does: the multiplier AND the C are both zeroed."""
    shared = atoms(with_c=True)
    ordinary = torch.randn(2, 8)
    contrast = torch.randn(2, 8)

    shared.gate_multiplier = 1.
    live = shared(ordinary, contrast)

    saved = shared.transport_up.detach().clone()
    with torch.no_grad():
        shared.transport_up.zero_()
    shared.gate_multiplier = 0.
    off = shared(ordinary, contrast)

    # with the multiplier at zero and the C at zero, the adapter is the plain low-rank update:
    # the same thing the adapter computes when it is given no contrast at all
    plain = shared(ordinary, None)
    assert torch.allclose(off, plain, atol=1e-6), (
        'zeroing the multiplier AND the independent C must reproduce the plain low-rank update')
    assert not torch.allclose(live, off, atol=1e-6)

    # and the checkpoint is left exactly as it was
    with torch.no_grad():
        shared.transport_up.copy_(saved)
    shared.gate_multiplier = 1.
    assert torch.allclose(shared(ordinary, contrast), live, atol=1e-6)


def test_without_an_independent_term_the_multiplier_alone_is_enough():
    """The historical arms have no C, so for them the multiplier was always a full switch."""
    shared = atoms(with_c=False)
    ordinary = torch.randn(2, 8)
    contrast = torch.randn(2, 8)

    shared.gate_multiplier = 1.
    on = shared(ordinary, contrast)
    shared.gate_multiplier = 0.
    off = shared(ordinary, contrast)

    assert torch.allclose(off, F.linear(F.linear(ordinary.float(), shared.down), shared.up) * shared.scale,
                          atol=1e-5), 'at multiplier zero with no C the term is the plain low-rank update'
    assert not torch.allclose(on, off)
