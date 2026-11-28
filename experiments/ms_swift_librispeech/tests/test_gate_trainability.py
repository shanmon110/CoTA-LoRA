"""Can the transport gate train at all?

`cota-qa-live` is the one arm this project still trains, and it sets the gate
to zero.  The output matrix is zero initialised too, so on the first step the
gate's gradient is exactly zero, and it had to be checked whether that is a
permanent condition or only a first-step one.

The answer is that the gate only multiplies the contrast before the output
matrix, so its gradient is proportional to the output matrix.  While that
matrix is zero the gate gets nothing, and once it moves the gate is trainable.

These tests check that on the real class, not on a re-implementation.
"""
import pytest

torch = pytest.importorskip('torch')

from experiments.ms_swift_librispeech.swift_asr_ta_runtime import _SharedAtoms


def atoms(seed=0, rank=4, dim=8, with_c=True):
    torch.manual_seed(seed)
    projection = torch.nn.Linear(dim, dim, bias=False)
    shared = _SharedAtoms(projection, rank=rank, alpha=2 * rank, format_version=8)
    with torch.no_grad():
        shared.gate.fill_(0.0)
        if with_c:
            shared.transport_up = torch.nn.Parameter(torch.zeros_like(shared.up))
    return shared


def gradients(shared, ordinary, contrast):
    shared.zero_grad(set_to_none=True)
    shared(ordinary, contrast).sum().backward()
    return {name: (None if p.grad is None else float(p.grad.norm()))
            for name, p in shared.named_parameters()}


def test_the_gate_has_no_gradient_on_the_first_step():
    """With the gate at zero and the output matrix at zero, the gate gets nothing."""
    shared = atoms()
    ordinary, contrast = torch.randn(2, 8), torch.randn(2, 8)
    grads = gradients(shared, ordinary, contrast)
    assert grads['gate'] == 0.0, grads
    assert grads['down'] == 0.0, grads
    # but the output matrix and the independent term do move
    assert grads['up'] > 0, grads


def test_the_gate_becomes_trainable_once_the_output_matrix_moves():
    shared = atoms()
    ordinary, contrast = torch.randn(2, 8), torch.randn(2, 8)
    with torch.no_grad():
        shared.up.normal_(0, 0.1)
        shared.transport_up.normal_(0, 0.1)
    grads = gradients(shared, ordinary, contrast)
    assert grads['gate'] > 0, grads


def test_the_gate_gradient_scales_with_the_output_matrix():
    """The gate's gradient is proportional to the output matrix, which is why the
    zero gate learning rate would have made the gate untrainable rather than slow."""
    ordinary, contrast = torch.randn(2, 8), torch.randn(2, 8)
    magnitudes = []
    for size in (0.01, 0.1):
        shared = atoms()
        with torch.no_grad():
            shared.up.normal_(0, size)
            shared.transport_up.normal_(0, size)
        magnitudes.append(gradients(shared, ordinary, contrast)['gate'])
    assert magnitudes[1] > magnitudes[0], magnitudes


def test_a_zero_gate_multiplier_removes_the_gate_from_the_forward_entirely():
    """This is the other half of the explanation for the historical gates: with a zero
    multiplier the gate never enters the computation, so it never receives a
    gradient, so the optimizer never allocates state for it."""
    shared = atoms()
    shared.gate_multiplier = 0.0
    ordinary, contrast = torch.randn(2, 8), torch.randn(2, 8)
    grads = gradients(shared, ordinary, contrast)
    assert grads['gate'] is None or grads['gate'] == 0.0, grads
