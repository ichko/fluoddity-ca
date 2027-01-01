# fluoddity-computation

An N-bit adder computed by Fluoddity-as-a-CA, after **NCPU: Towards Cell-Inspired Spatial Computing**
(Zhechev and Walas, [arXiv:2611.32750](https://arxiv.org/abs/2611.32750)). The paper trains a neural CA to add;
this trains Fluoddity's own step (the page's rule, `train/fluoddity_ca_gecko.py`) to do it, from a "crazy"
gallery preset so the flow stays turbulent while it computes.

## What the paper does
Bits are discs of radius 4 on a 2D grid (+1 / -1, read by the sign of the mean). Inputs on the left, the sum on
the right, operands in two adjacent columns, LSB at the bottom. A 16-channel NCA (Sobel perception, one hidden
layer of 128, fire rate 0.5), one model per task, trained by Adam (1e-4) on a masked MSE over the output discs only,
with random rollouts of 64-128 steps. 8-bit adder: 80x112 grid, converges in about 5,100 steps, 99.99% of all
65,536 sums correct. The carry travels as a wave, about 3.5 steps per bit. Correct only within the trained rollout.

## What is different here
- Mass is conserved and cannot be negative, so a bit is **dual rail**: two slots ("0", "1"), the mass sits in the
  slot that is the bit. Read as `r = (m1 - m0) / (m1 + m0 + eps)`; the answer is `sign(r)`.
- The computer is the page's step: a mass, a momentum and H carried numbers per cell, two eyes reading a velocity
  trail, the Fourier brain, a move. Trained: the brain, the ten physical parameters, spread, pressure, and a small
  velocity / hidden pattern every input blob is born with (the gecko's seed hint).
- A keep-it-flowing penalty holds mean speed above a share of the untrained preset's.

## Run
    python3 adder.py --bits 2 --grid 48 --iters 300 --tag smoke
    python3 adder.py --bits 8 --grid 96 --iters 6000 --tag add8

## Status
Scaffold works end to end (layout, encoding, rollout, readout, training, eval). It does not yet learn: see below.
The gradient through the chaotic "crazy" flow explodes (norms of 1e9 to 1e18 per step), the loss stays near
ln 2, and a 1-bit half adder only reaches about 75% of bits on 8 samples. Next: a calmer start that is heated up
as it learns, a closer sum column, gradient damping or an evolution strategy, and the GPU.
