import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

from model import Config, Connection, InfiLoop, rms_norm


def history(mode, steps=9, seed=0, clamp=8.0):
    torch.manual_seed(seed)
    connection = Connection(Config(hidden_size=16, num_heads=2, connection=mode), mode, clamp)
    with torch.no_grad():
        connection.weight.normal_(0, 3)
    candidates = [torch.randn(2, 5, 16) for _ in range(steps)]
    memory = connection.start(candidates[0])
    outputs = []
    for z in candidates[1:]:
        h, memory = connection(z, memory)
        outputs.append(h)
    return connection, candidates, outputs


def reference(connection, candidates, t, temperature, beta):
    stack = torch.stack(candidates[:t + 1], dim=1)
    logits = torch.einsum('hd,bntd->bnth', connection.weight, rms_norm(stack, 1e-6))
    if connection.clamp:
        logits = logits.clamp(-connection.clamp, connection.clamp)
    ages = torch.arange(t, -1, -1, dtype=torch.float32).view(1, -1, 1, 1)
    weights = torch.softmax(temperature * logits + ages * math.log(beta) if beta else temperature * logits, dim=1)
    return torch.einsum('bnth,bntd->btd', weights, stack)


def test_reference_formulas():
    for mode in ('decay', 'nodecay', 'logn'):
        connection, candidates, outputs = history(mode)
        for t, h in enumerate(outputs, start=1):
            temperature = math.log(t + 1) if mode == 'logn' else 1.0
            beta = connection.beta().item() if mode == 'decay' else 1.0
            torch.testing.assert_close(h, reference(connection, candidates, t, temperature, beta), rtol=1e-5, atol=1e-5)
    _, candidates, outputs = history('carry')
    for t, h in enumerate(outputs, start=1):
        torch.testing.assert_close(h, candidates[t])


def test_unclamped_logn_matches_reference_and_exceeds_clamp():
    connection, candidates, outputs = history('logn', clamp=0)
    raw = torch.einsum('hd,bntd->bnth', connection.weight, rms_norm(torch.stack(candidates, dim=1), 1e-6))
    assert raw.abs().max() > 8
    for t, h in enumerate(outputs, start=1):
        torch.testing.assert_close(h, reference(connection, candidates, t, math.log(t + 1), 1.0), rtol=1e-5, atol=1e-5)
    clamped, _, clamped_outputs = history('logn', clamp=8.0)
    assert not torch.allclose(outputs[-1], clamped_outputs[-1])


def test_decay_cannot_be_unclamped():
    try:
        Config(connection='decay', inner_clamp=0)
    except ValueError:
        return
    raise AssertionError('decay with no clamp should be rejected')


def test_mixed_axes():
    torch.manual_seed(0)
    config = Config(hidden_size=32, num_heads=4, h_cycles=2, l_cycles=3, connection='decay',
                    outer_connection='logn', outer_clamp=0)
    model = InfiLoop(config)
    assert (model.inner.mode, model.inner.clamp, model.outer.mode, model.outer.clamp) == ('decay', 8.0, 'logn', 0)
    assert not hasattr(model.inner, 'log_n_scale') and hasattr(model.outer, 'log_n_scale')
    inputs = torch.randint(1, 11, (3, 81))
    state = None
    for _ in range(3):
        logits, state = model(inputs, state)
    logits.sum().backward()
    assert torch.isfinite(logits).all()
    assert state[2].shape[1] == 1 + 3 * 2
    assert model.outer.log_n_scale.grad is not None and model.inner.beta_logit.grad is not None


def test_logn_sharpens_with_history():
    connection, candidates, _ = history('logn', steps=200)
    with torch.no_grad():
        connection.weight.zero_()
        connection.weight[0, 0] = 1.0
    best = torch.zeros(1, 1, 16)
    best[..., 0] = 4.0
    rest = torch.zeros(1, 1, 16)
    rest[..., 1] = 4.0
    memory = connection.start(best)
    for _ in range(199):
        h, memory = connection(rest, memory)
    assert h[0, 0, 0] / 4.0 > 0.9


def test_models_train_finite():
    for mode in ('decay', 'nodecay', 'carry', 'logn'):
        torch.manual_seed(0)
        model = InfiLoop(Config(hidden_size=32, num_heads=4, h_cycles=2, l_cycles=3, connection=mode))
        inputs = torch.randint(1, 11, (3, 81))
        state = None
        for _ in range(3):
            logits, state = model(inputs, state)
        logits.sum().backward()
        assert torch.isfinite(logits).all()
        assert model.inner.weight.grad is not None and model.outer.weight.grad is not None
        if mode == 'logn':
            assert model.outer.log_n_scale.grad is not None
            assert state[2].shape[1] == 1 + 3 * 2


def write_data(root):
    rng = np.random.default_rng(0)
    for split, count in (('train', 8 * 3), ('test', 8)):
        directory = root / split
        directory.mkdir(parents=True)
        labels = rng.integers(2, 11, (count, 81)).astype(np.uint8)
        inputs = np.where(rng.random((count, 81)) < 0.5, 1, labels).astype(np.uint8)
        np.save(directory / 'all__inputs.npy', inputs)
        np.save(directory / 'all__labels.npy', labels)
        if split == 'train':
            np.save(directory / 'all__group_indices.npy', np.arange(0, count + 1, 3))


def train(data, output, steps, extra=()):
    command = [sys.executable, 'run.py', 'train', '--data', str(data), '--output', str(output), '--device', 'cpu',
               '--hidden-size', '32', '--num-heads', '4', '--h-cycles', '2', '--l-cycles', '2', '--batch-size', '4',
               '--micro-batch-size', '2', '--segments', '2', '--steps', str(steps), '--warmup', '0',
               '--connection', 'logn', '--resume', '--resume-every', '2', '--save-every', '1000', *extra]
    subprocess.run(command, check=True, capture_output=True, cwd=Path(__file__).parent)


def test_resume_matches_uninterrupted():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        write_data(root / 'data')
        train(root / 'data', root / 'full', 8)
        train(root / 'data', root / 'split', 8, ['--stop-after', '4'])
        train(root / 'data', root / 'split', 8)
        full = torch.load(root / 'full/resume.pt', weights_only=False)
        split = torch.load(root / 'split/resume.pt', weights_only=False)
        assert full['step'] == split['step'] == 8
        for name, value in full['model'].items():
            torch.testing.assert_close(value, split['model'][name], rtol=0, atol=0)


def test_history_softmax_has_no_log_factor():
    connection, candidates, outputs = history('softmax', clamp=0)
    assert not hasattr(connection, 'log_n_scale')
    for t, h in enumerate(outputs, start=1):
        torch.testing.assert_close(h, reference(connection, candidates, t, 1.0, 1.0), rtol=1e-5, atol=1e-5)
    model = InfiLoop(Config(hidden_size=32, num_heads=4, h_cycles=2, l_cycles=2, connection='decay',
                            outer_connection='softmax', outer_clamp=0))
    logits, state = model(torch.randint(1, 11, (2, 81)))
    assert torch.isfinite(logits).all() and state[2].shape[1] == 3


def test_evaluate_random_sample_is_fixed_and_per_puzzle():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        write_data(root / 'data')
        train(root / 'data', root / 'run', 2)
        outputs = []
        for name in ('a', 'b'):
            command = [sys.executable, 'run.py', 'evaluate', '--data', str(root / 'data'), '--checkpoint',
                       str(root / 'run/model.pt'), '--device', 'cpu', '--batch-size', '3', '--segments', '1',
                       '--limit', '5', '--sample-seed', '0', '--output', str(root / f'{name}.json')]
            subprocess.run(command, check=True, capture_output=True, cwd=Path(__file__).parent)
            outputs.append(json.loads((root / f'{name}.json').read_text()))
        assert outputs[0]['puzzle_indices'] == outputs[1]['puzzle_indices']
        assert len(outputs[0]['solved']) == 5 and len(set(outputs[0]['puzzle_indices'])) == 5
        assert outputs[0]['puzzle_indices'] == sorted(outputs[0]['puzzle_indices'])
        assert max(outputs[0]['puzzle_indices']) < 8


def test_evaluate_resumes_after_interruption():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        write_data(root / 'data')
        train(root / 'data', root / 'run', 2)
        def evaluate(name, extra=()):
            command = [sys.executable, 'run.py', 'evaluate', '--data', str(root / 'data'), '--checkpoint',
                       str(root / 'run/model.pt'), '--device', 'cpu', '--batch-size', '2', '--segments', '1',
                       '--limit', '7', '--sample-seed', '0', '--output', str(root / f'{name}.json'), *extra]
            subprocess.run(command, check=True, capture_output=True, cwd=Path(__file__).parent)
        evaluate('whole')
        evaluate('split', ['--max-batches', '2'])
        assert (root / 'split.partial.json').exists() and not (root / 'split.json').exists()
        evaluate('split')
        assert not (root / 'split.partial.json').exists()
        whole, split = (json.loads((root / f'{n}.json').read_text()) for n in ('whole', 'split'))
        assert whole['solved'] == split['solved'] and whole['cell_accuracy'] == split['cell_accuracy']


if __name__ == '__main__':
    for name, function in list(globals().items()):
        if name.startswith('test_'):
            function()
            print(f'ok {name}', flush=True)
