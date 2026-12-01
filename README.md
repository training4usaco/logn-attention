# Log-n Scaled Attention for Long-Running Looped Transformers

Code, evaluation outputs, and paper sources for the preprint. The paper is at [paper/main.pdf](paper/main.pdf).

Log-n attention is an iterate attention for looped Transformers. It keeps the full history of loop iterates and multiplies their attention scores by `κ·log(n)`, where `n` is the number of iterates so far, so that the mixing does not dilute as the loop runs longer.

## Relation to InfiLoop

The experiments run on the Sudoku-Extreme reasoner released with [InfiLoop](https://github.com/pixeli99/InfiLoop). The first commit of this repository is an unmodified copy of its `sudoku/` code; later commits add the log-n connection and the evaluation tooling. InfiLoop is MIT-licensed; see [LICENSE](LICENSE) and [sudoku/LICENSE](sudoku/LICENSE).

## Layout

- `sudoku/`: data preparation, model, training, and evaluation. See [sudoku/README.md](sudoku/README.md) for setup.
- `paper/`: the paper, the evaluation outputs behind its numbers, and the scripts that build it.

## Configurations in the paper

All configurations use the default training recipe (`python run.py train --batch-size 768 --steps 78125 --seed 0`) and differ only in these flags:

| configuration | flags |
|---|---|
| decay (InfiLoop) | `--connection decay` |
| log-n (ours) | `--outer-connection logn --outer-clamp 0` |
| no-log control | `--outer-connection softmax --outer-clamp 0` |
| log-n on both axes | `--connection logn` |

Evaluation uses a fixed sample of 4,096 test puzzles:

```bash
python run.py evaluate --data data/sudoku --checkpoint runs/NAME/model.pt \
  --limit 4096 --sample-seed 0 --h-cycles 32 --l-cycles 6 --segments 48
```

`python analyze.py` records the routing diagnostics used in the Analysis section.

All results use one training seed per configuration.
