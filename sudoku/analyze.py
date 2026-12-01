import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import torch
from torch.nn import functional as F

from data import load_split
from model import Config, InfiLoop
from run import environment, precision, tensors


def mixing_weights(connection, logits):
    stack = torch.stack(logits, dim=1).float()
    n = stack.shape[1]
    if connection.mode == 'logn':
        return torch.softmax((1 + connection.log_n_scale.float()) * math.log(n) * stack, dim=1)
    if connection.mode == 'softmax':
        return torch.softmax(stack, dim=1)
    if connection.mode == 'carry':
        weights = torch.zeros_like(stack)
        weights[:, -1] = 1
        return weights
    beta = 1.0 if connection.mode == 'nodecay' else connection.beta_logit.sigmoid().item()
    ages = torch.arange(n - 1, -1, -1, device=stack.device, dtype=torch.float32).view(1, -1, 1, 1)
    return torch.softmax(stack + ages * math.log(beta), dim=1)


class Recorder:
    def __init__(self):
        self.sums = defaultdict(lambda: defaultdict(float))
        self.counts = defaultdict(int)

    def add(self, axis, connection, logits, before, after):
        weights = mixing_weights(connection, logits)[:, :, 16:, 0]
        stack = torch.stack(logits, dim=1)[:, :, 16:, 0].float()
        n = weights.shape[1]
        top2 = stack.topk(min(2, n), dim=1).values
        change = (after - before).float()[:, 16:].norm(dim=-1) / before.float()[:, 16:].norm(dim=-1).clamp_min(1e-6)
        values = dict(newest=weights[:, -1].mean(), top=weights.max(1).values.mean(),
                      effective_n=(1 / weights.square().sum(1)).mean(),
                      top_age=(n - 1 - weights.argmax(1)).float().mean(),
                      score_gap=(top2[:, 0] - top2[:, -1]).mean(), score_std=stack.std(1).mean() if n > 1 else stack.new_zeros(()),
                      saturated=(stack.abs() >= connection.clamp - 1e-3).float().mean() if connection.clamp else stack.new_zeros(()),
                      state_change=change.mean())
        key = (axis, n)
        for name, value in values.items():
            self.sums[key][name] += value.item() * len(weights)
        self.counts[key] += len(weights)

    def table(self):
        return {f'{axis}/{n}': {name: value / self.counts[(axis, n)] for name, value in sums.items()}
                for (axis, n), sums in sorted(self.sums.items())}


@torch.no_grad()
def trace(model, inputs, labels, segments, recorder):
    config = model.config
    high, low, numerator, denominator = model.initial_state(len(inputs))
    memory = (numerator, denominator)
    outer_logits = [model.outer.logit(high)]
    embedding = F.embedding(inputs, model.embedding.to(model.dtype))
    prefix = F.pad(model.prefix.expand(len(inputs), -1).to(model.dtype), (0, 15 * config.hidden_size))
    embedding = math.sqrt(config.hidden_size) * torch.cat((prefix.reshape(len(inputs), 16, -1), embedding), dim=1)
    solved = []
    for _ in range(segments):
        for _ in range(config.h_cycles):
            inner_logits = [model.inner.logit(low)]
            inner_memory = model.inner.start(low)
            for _ in range(config.l_cycles):
                candidate = model.block(low, high + embedding)
                inner_logits.append(model.inner.logit(candidate))
                before, (low, inner_memory) = low, model.inner(candidate, inner_memory)
                recorder.add('inner', model.inner, inner_logits, before, low)
            candidate = model.block(high, low)
            outer_logits.append(model.outer.logit(candidate))
            before, (high, memory) = high, model.outer(candidate, memory)
            recorder.add('outer', model.outer, outer_logits, before, high)
            solved.append(model.head(high)[:, 16:].argmax(-1).eq(labels).all(-1))
    return torch.stack(solved, dim=1)


def parameters(model):
    result = {}
    for axis in ('inner', 'outer'):
        connection = getattr(model, axis)
        result[axis] = dict(mode=connection.mode, clamp=connection.clamp, query_norm=connection.weight.norm().item(),
                            beta=connection.beta_logit.sigmoid().item())
        if connection.mode == 'logn':
            result[axis]['kappa'] = 1 + connection.log_n_scale.item()
    return result


def trajectory(solved):
    solved = solved.float()
    ever = solved.cummax(1).values
    first = solved.argmax(1)
    lost = (ever[:, -1] > 0) & (solved[:, -1] == 0)
    return dict(exact_by_update=solved.mean(0).tolist(), ever_solved=ever[:, -1].mean().item(),
                final_exact=solved[:, -1].mean().item(), solved_then_lost=lost.float().mean().item(),
                mean_first_solve_update=first[ever[:, -1] > 0].float().mean().item() if (ever[:, -1] > 0).any() else None)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--h-cycles', type=int, required=True)
    parser.add_argument('--l-cycles', type=int, required=True)
    parser.add_argument('--segments', type=int, required=True)
    parser.add_argument('--limit', type=int, default=512)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--dtype', default='auto')
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    device, dtype = environment(args)
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    settings = {**checkpoint['config'], 'h_cycles': args.h_cycles, 'l_cycles': args.l_cycles}
    model = InfiLoop(Config(**settings), dtype).to(device).eval()
    model.load_state_dict(checkpoint['model'], strict=True)
    x, y = load_split(args.data, 'test')
    recorder = Recorder()
    solved = []
    for start in range(0, args.limit, args.batch_size):
        inputs, labels = tensors(x[start:start + args.batch_size], y[start:start + args.batch_size], device)
        with precision(device, dtype):
            solved.append(trace(model, inputs, labels, args.segments, recorder))
    result = dict(connection=model.config.connection, step=checkpoint['step'], h_cycles=args.h_cycles,
                  l_cycles=args.l_cycles, segments=args.segments, examples=args.limit,
                  parameters=parameters(model), trajectory=trajectory(torch.cat(solved)), routing=recorder.table())
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(dict(connection=result['connection'], parameters=result['parameters'],
                          final_exact=result['trajectory']['final_exact'],
                          solved_then_lost=result['trajectory']['solved_then_lost'])))


if __name__ == '__main__':
    main()
