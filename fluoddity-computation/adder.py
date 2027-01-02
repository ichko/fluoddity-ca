"""An N-bit adder computed by Fluoddity-as-a-CA, trained by gradient descent.

After "NCPU: Towards Cell-Inspired Spatial Computing" (Zhechev and Walas, arXiv:2611.32750), which trains a
neural CA to add. Here the computer is Fluoddity's own step (train/fluoddity_ca_gecko.py, the page's rule):
every cell holds a mass, a momentum and H carried numbers; it reads a velocity trail with two eyes, runs the
Fourier brain, accelerates, and pushes its mass where it lands. There is nothing else: no cell is a bit.

Mass is conserved and cannot be negative, so the paper's +1/-1 discs do not carry over. A bit is DUAL RAIL:
two small slots, a "0" slot and a "1" slot, and the bit is the slot that holds the mass.
  input  bit b of A (or B): a blob of mass in slot b of that bit's place. The other slot is empty.
  output bit i: read as r = (m1 - m0) / (m1 + m0 + eps) over the two slots; the answer is sign(r).
Operands sit in two adjacent columns (the paper's "cols2"), the sum in a column to the right, LSB at the bottom.
The trained part is the page's own knobs: the brain (frequencies, amplitudes, hidden-channel head), the ten
physical parameters, spread and pressure, and a small learned velocity and hidden pattern that every input
blob is born with (a cell at rest has no heading, so the brain cannot steer it: the gecko's seed hint).

The paper's rule (no supervision of the inside), plus one of ours, for the look: the flow must stay alive.
A blob is not allowed to settle into a quiet sum: mean speed is held above a floor measured on the untrained
preset (--turb). The settings start from a gallery preset ("crazy"), so the whole thing begins turbulent.

  python3 adder.py --bits 2 --grid 48 --iters 300 --tag smoke
  python3 adder.py --bits 8 --grid 96 --iters 6000 --tag add8
"""
import argparse, json, math, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "train"))
import fluoddity_ca_gecko as G


def load_gallery_preset(name):
    """A gallery preset (src/gallery_presets.js: S, rule, look) as the flat dict FCA wants, plus its look."""
    s = open(os.path.join(ROOT, "src", "gallery_presets.js")).read()
    arr = json.loads(s[s.index("["): s.rindex("]") + 1])
    p = next(x for x in arr if x["name"] == name)
    flat = dict(p["S"]); flat["rule"] = p["rule"]; flat["name"] = name
    return flat, p["look"]


class Layout:
    """Where every slot is. Input A, input B and the output are columns of bits, LSB at the bottom."""
    def __init__(self, bits, n, out_col=0.78):
        self.bits, self.n = bits, n
        self.pitch = n // (bits + 1)
        self.rd = min(2.2, self.pitch / 2 - 1.3)          # blob radius, cells
        self.dx = self.rd + 1.4                            # 0 slot at x - dx, 1 slot at x + dx
        self.R = int(math.ceil(self.rd)); self.K = 2 * self.R + 1
        self.cols = [round(0.16 * n), round(0.36 * n), round(out_col * n)]   # A, B, sum
        top = (n - self.pitch * (bits + 1)) / 2
        self.ys = [round(n - top - self.pitch * (i + 0.5)) for i in range(bits + 1)]   # bit i, LSB first
        dy, dxx = torch.meshgrid(torch.arange(-self.R, self.R + 1.0), torch.arange(-self.R, self.R + 1.0), indexing="ij")
        self.patch = (self.rd + 0.5 - torch.sqrt(dx_sq(dxx, dy))).clamp(0, 1)   # [K, K] disc
        self.ofs = (dy * n + dxx).long().reshape(-1)                              # flat offsets of the patch cells
        # flat index of every patch cell, per [operand][bit][slot]; and the output masks [bit+1, slot, n*n]
        def centre(col, i, slot): return self.ys[i] * n + round(col + (slot * 2 - 1) * self.dx)
        self.idx = [[[centre(self.cols[op], i, s) + self.ofs for s in (0, 1)] for i in range(bits)] for op in (0, 1)]
        om = torch.zeros(bits + 1, 2, n * n)
        for i in range(bits + 1):
            for s in (0, 1):
                om[i, s, centre(self.cols[2], i, s) + self.ofs] = self.patch.reshape(-1)
        self.out_mask = om
        self.blob_cells = float(self.patch.sum())


def dx_sq(a, b): return a * a + b * b


class Adder(nn.Module):
    def __init__(self, a, preset, look):
        super().__init__()
        self.a = a
        self.lay = Layout(a.bits, a.grid, a.out_col)
        self.fca = G.FCA(a, preset)
        for p in (self.fca.seed_v, *([self.fca.seed_h] if self.fca.Hd else [])): p.requires_grad_(False)
        K2 = self.lay.K ** 2; Hd = self.fca.Hd
        R = self.lay.R
        dy, dxx = torch.meshgrid(torch.arange(-R, R + 1.0), torch.arange(-R, R + 1.0), indexing="ij")
        rr = torch.sqrt(dxx ** 2 + dy ** 2).clamp_min(1e-3)
        rad = torch.stack([dxx / rr, dy / rr]).reshape(2, K2)
        g = torch.Generator().manual_seed(a.seed)
        # one velocity and hidden pattern per operand, in units of 0.01 world/step: what an input blob is born with
        self.bv = nn.Parameter(torch.stack([rad, rad]) * a.blob_speed + torch.randn(2, 2, K2, generator=g) * 0.02)
        self.bh = nn.Parameter(torch.randn(2, max(Hd, 1), K2, generator=g) * 0.3)
        self.density = a.density
        self.register_buffer("patch", self.lay.patch.reshape(-1).clone())
        self.register_buffer("out_mask", self.lay.out_mask.clone())
        self.turb_floor = 0.0

    # ---- a state holding the two operands
    def state(self, A, B):
        lay, n, Hd = self.lay, self.a.grid, self.fca.Hd
        idxs, ops = [], []
        for op, val in ((0, A), (1, B)):
            for i in range(lay.bits):
                idxs.append(lay.idx[op][i][(val >> i) & 1]); ops.append(op)
        idx = torch.as_tensor(np.concatenate(idxs))
        K2 = lay.K ** 2
        m_v = (self.patch * self.density).repeat(len(ops))
        v = torch.cat([0.01 * self.bv[o] for o in ops], -1)                     # [2, cells]
        C = 3 + Hd
        S = torch.zeros(C, n * n)
        vals = [m_v, m_v * v[0], m_v * v[1]]
        if Hd: h = torch.tanh(torch.cat([self.bh[o] for o in ops], -1)); vals += [m_v * h[k] for k in range(Hd)]
        S = S.index_add(1, idx, torch.stack(vals))
        return S, torch.zeros(2, n * n)

    def run(self, pairs, steps, keep, ckpt=True):
        """per pair: dict frame -> S [C, n*n]."""
        outs = []
        for A, B in pairs:
            st = self.state(A, B)
            o, _, _ = self.fca.run(0.0, steps, keep=keep, ckpt=ckpt, state=st, full=True, t0=0)
            outs.append(o)
        return outs

    # ---- reading the sum
    def readout(self, S):
        m = S[0]
        slot = torch.einsum("bsx,x->bs", self.out_mask, m)                      # [bits+1, 2]
        eps = 0.05 * self.density * self.lay.blob_cells
        return (slot[:, 1] - slot[:, 0]) / (slot[:, 1] + slot[:, 0] + eps)

    def speed(self, S):
        """mass-weighted mean speed in cells per step, and its spread."""
        m = S[0]; w = m / m.sum().clamp_min(1e-9)
        sp = torch.sqrt(S[1] ** 2 + S[2] ** 2 + 1e-30) / m.clamp_min(1e-9) * (self.a.grid / 2.0)
        mean = (w * sp).sum()
        return mean, torch.sqrt((w * (sp - mean) ** 2).sum())


TASKS = ("copy", "xor", "add")


def target_bits(A, B, bits, task="add"):
    """(y, mask) over the bits+1 output slots. copy: the sum column shows A; xor: A xor B (no carry); add: A + B."""
    v = {"copy": A, "xor": A ^ B, "add": A + B}[task]
    n = bits + 1 if task == "add" else bits
    y = torch.tensor([1.0 if (v >> i) & 1 else -1.0 for i in range(bits + 1)])
    m = torch.tensor([1.0 if i < n else 0.0 for i in range(bits + 1)])
    return y, m


def sample_pairs(k, bits, rng):
    mask = (1 << bits) - 1
    out = []
    for _ in range(k):
        u = rng.random()
        A, B = int(rng.integers(0, mask + 1)), int(rng.integers(0, mask + 1))
        if u < 0.25:    # a carry that ripples a random distance
            L = int(rng.integers(1, bits + 1)); A = (A | ((1 << L) - 1)) & mask; B = 1 << int(rng.integers(0, 2)) if rng.random() < .5 else 1
        elif u < 0.4:   # sums near the top
            B = (mask - A + int(rng.integers(-1, 2))) & mask
        out.append((A, B))
    return out


def bit_loss(r, y, m, s):
    return (F.softplus(-s * y * r) * m).sum() / m.sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="add")
    ap.add_argument("--bits", type=int, default=8)
    ap.add_argument("--grid", type=int, default=96)
    ap.add_argument("--preset", default="crazy")
    ap.add_argument("--out_col", type=float, default=0.78, help="x of the sum column, as a share of the grid")
    ap.add_argument("--hidden", type=int, default=6)
    ap.add_argument("--centres", type=int, default=48)
    ap.add_argument("--iters", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--t_min", type=int, default=48)
    ap.add_argument("--t_max", type=int, default=96)
    ap.add_argument("--score_n", type=int, default=8, help="the last this many frames of a rollout are scored")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lr_blob", type=float, default=1e-2)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--margin", type=float, default=4.0, help="logistic slope on r")
    ap.add_argument("--density", type=float, default=2.0, help="mass per cell of an input blob")
    ap.add_argument("--blob_speed", type=float, default=0.2, help="initial outward speed of a blob, units of 0.01 world/step")
    ap.add_argument("--turb", type=float, default=1.0, help="weight of the keep-it-flowing penalty")
    ap.add_argument("--turb_frac", type=float, default=0.5, help="mean speed must stay above this share of the untrained preset's")
    ap.add_argument("--turb_abs", type=float, default=0.0, help="absolute speed floor, cells/step (0: turb_frac of the untrained preset)")
    ap.add_argument("--turb_ramp", type=int, default=300, help="its over which the floor rises from 0 to full")
    ap.add_argument("--arrive", type=float, default=0.3, help="weight of the penalty for too little mass reaching the sum column")
    ap.add_argument("--curriculum", default="copy,xor,add", help="tasks in order; the next starts when eval pair accuracy passes --advance")
    ap.add_argument("--advance", type=float, default=0.95)
    ap.add_argument("--cosine", type=int, default=0, help="1: the learning rates fall to 5% along a cosine over the iterations")
    ap.add_argument("--eval_every", type=int, default=50)
    ap.add_argument("--eval_n", type=int, default=64)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", default="")
    ap.add_argument("--hours", type=float, default=0)
    args = ap.parse_args()

    preset, look = load_gallery_preset(args.preset)
    a = G.make_parser().parse_args([])
    a.grid, a.hidden, a.centres, a.see_mass, a.seed = args.grid, args.hidden, args.centres, True, args.seed
    a.spread, a.pressure, a.rest = look["spread"], look["pressure"], look["rest"]
    a.bits, a.density, a.blob_speed, a.out_col = args.bits, args.density, args.blob_speed, args.out_col
    torch.set_num_threads(args.threads); torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model = Adder(a, preset, look)
    os.makedirs(os.path.join(HERE, "runs"), exist_ok=True)
    logp = os.path.join(HERE, "runs", f"{args.tag}.log"); log = open(logp, "a")
    def say(*x):
        s = " ".join(str(v) for v in x); print(s, flush=True); log.write(s + "\n"); log.flush()
    say(f"== {args.tag} {vars(args)}")
    say(f"layout: grid {a.grid}, pitch {model.lay.pitch}, blob r {model.lay.rd:.2f}, slots +-{model.lay.dx:.2f}, cols {model.lay.cols}, ys {model.lay.ys}")

    # how fast does the untrained preset flow? the penalty holds the trained one to a share of that
    with torch.no_grad():
        ps = sample_pairs(3, args.bits, rng)
        sp = [model.speed(o[args.t_max])[0] for o in model.run(ps, args.t_max, {args.t_max}, ckpt=False)]
    base = float(torch.stack(sp).mean()); floor_full = args.turb_abs if args.turb_abs > 0 else args.turb_frac * base; model.turb_floor = floor_full
    say(f"untrained mean speed {base:.4f} cells/step; floor {floor_full:.4f}")

    params = [{"params": [p for n_, p in model.fca.named_parameters() if p.requires_grad], "lr": args.lr},
              {"params": [model.bv, model.bh], "lr": args.lr_blob}]
    opt = torch.optim.Adam(params)
    start = 0
    if args.resume:
        ck = torch.load(args.resume, weights_only=False); model.load_state_dict(ck["state"]); start = ck.get("it", 0)
        say(f"resumed {args.resume} at {start}")

    stages = args.curriculum.split(","); stage = min(ck.get("stage", 0), len(stages) - 1) if args.resume else 0
    lr0 = [g["lr"] for g in opt.param_groups]

    def evaluate(n_pairs, T, exhaustive=False):
        pairs = ([(A, B) for A in range(1 << args.bits) for B in range(1 << args.bits)] if exhaustive
                 else sample_pairs(n_pairs, args.bits, np.random.default_rng(1234)))
        ok_bits = tot_bits = ok_pairs = 0; spd = []
        with torch.no_grad():
            for (A, B) in pairs:
                S = model.run([(A, B)], T, {T}, ckpt=False)[0][T]
                r = model.readout(S); y, mk = target_bits(A, B, args.bits, stages[stage])
                hit = (torch.sign(r) == y) | (mk == 0)
                ok_bits += int((hit * mk).sum()); tot_bits += int(mk.sum()); ok_pairs += int(hit.all()); spd.append(float(model.speed(S)[0]))
        return ok_bits / tot_bits, ok_pairs / len(pairs), float(np.mean(spd))

    best = -1.0; t_start = time.time(); run_loss = None
    for it in range(start, args.iters):
        T = int(rng.integers(args.t_min, args.t_max + 1))
        keep = set(range(T - args.score_n + 1, T + 1))
        pairs = sample_pairs(args.batch, args.bits, rng)
        opt.zero_grad()
        outs = model.run(pairs, T, keep, ckpt=True)
        model.turb_floor = floor_full * min(1.0, it / max(args.turb_ramp, 1))
        if args.cosine:
            k = 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1.0, it / args.iters)))
            for g_, l0 in zip(opt.param_groups, lr0): g_['lr'] = l0 * k
        loss = 0.0; pen = 0.0; arr = 0.0
        mk_now = target_bits(0, 0, args.bits, stages[stage])[1]
        need = 0.5 * float(mk_now.sum()) * args.density * model.lay.blob_cells
        for (A, B), o in zip(pairs, outs):
            y, mk = target_bits(A, B, args.bits, stages[stage])
            for t in keep:
                loss = loss + bit_loss(model.readout(o[t]), y, mk, args.margin) / (len(keep) * len(pairs))
            u = model.speed(o[T])[0]
            arr = arr + F.relu(1 - torch.einsum('bsx,x->', model.out_mask * mk_now[:, None, None], o[T][0]) / need) ** 2 / len(pairs)
            pen = pen + F.relu(model.turb_floor - u) ** 2 / len(pairs) / max(model.turb_floor, 1e-6) ** 2
        total = loss + args.turb * pen + args.arrive * arr
        if not torch.isfinite(total): say(f"it {it}: non-finite loss, skipping"); opt.zero_grad(); continue
        total.backward()
        gn = torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], args.clip)
        opt.step()
        lv = float(loss.detach()); run_loss = lv if run_loss is None else 0.95 * run_loss + 0.05 * lv
        if it % 10 == 0: say(f"it {it:5d} T {T:3d} loss {lv:.4f} run {run_loss:.4f} pen {float(pen):.4f} arr {float(arr):.3f} gn {float(gn):.2f} {time.time() - t_start:.0f}s")
        if (it + 1) % args.eval_every == 0 or it + 1 == args.iters:
            bacc, pacc, spd = evaluate(args.eval_n, args.t_max)
            say(f"EVAL [{stages[stage]}] it {it + 1}: bits {bacc:.4f} pairs {pacc:.4f} speed {spd:.4f} (floor {model.turb_floor:.4f})")
            if pacc >= args.advance and stage + 1 < len(stages):
                stage += 1; best = -1.0; say(f"== stage passed, now {stages[stage]}")
            ck = {"state": model.state_dict(), "it": it + 1, "stage": stage, "args": vars(args), "bits_acc": bacc, "pair_acc": pacc}
            torch.save(ck, os.path.join(HERE, "runs", f"{args.tag}.pt"))
            if bacc + pacc > best: best = bacc + pacc; torch.save(ck, os.path.join(HERE, "runs", f"{args.tag}_best.pt"))
        if args.hours and time.time() - t_start > args.hours * 3600: say("time limit"); break
    say("done")


if __name__ == "__main__":
    main()
