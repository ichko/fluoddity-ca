"""A GIF of an adder rollout: mass lit by how fast it moves (hue = heading), the bit slots outlined.
green = the slot holding the answer, red = the wrong one.

  python3 render.py --bits 2 --grid 64 --preset smooth --A 3 --B 1 [--ckpt runs/add2_best.pt] --out add.gif
"""
import argparse, colorsys, os, sys
import numpy as np, torch
from PIL import Image, ImageDraw
sys.argv_backup = sys.argv
import adder as M
import fluoddity_ca_gecko as G


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bits", type=int, default=2); ap.add_argument("--grid", type=int, default=64)
    ap.add_argument("--out_col", type=float, default=0.78); ap.add_argument("--preset", default="smooth")
    ap.add_argument("--hidden", type=int, default=6); ap.add_argument("--centres", type=int, default=48)
    ap.add_argument("--A", type=int, default=3); ap.add_argument("--B", type=int, default=1)
    ap.add_argument("--steps", type=int, default=64); ap.add_argument("--scale", type=int, default=8)
    ap.add_argument("--ckpt", default=""); ap.add_argument("--out", default="add.gif")
    x = ap.parse_args()
    preset, look = M.load_gallery_preset(x.preset)
    a = G.make_parser().parse_args([])
    a.grid, a.hidden, a.centres, a.see_mass = x.grid, x.hidden, x.centres, True
    a.spread, a.pressure, a.rest = look["spread"], look["pressure"], look["rest"]
    a.bits, a.density, a.blob_speed, a.out_col = x.bits, 2.0, 0.2, x.out_col
    m = M.Adder(a, preset, look)
    if x.ckpt: m.load_state_dict(torch.load(x.ckpt, weights_only=False)["state"])
    n, sc, lay = x.grid, x.scale, m.lay
    with torch.no_grad():
        outs = m.run([(x.A, x.B)], x.steps, set(range(1, x.steps + 1)), ckpt=False)[0]
    want = x.A + x.B
    frames = []
    for t in range(1, x.steps + 1):
        S = outs[t]; mass = S[0].reshape(n, n).numpy()
        vx = (S[1] / S[0].clamp_min(1e-9)).reshape(n, n).numpy(); vy = (S[2] / S[0].clamp_min(1e-9)).reshape(n, n).numpy()
        ang = (np.arctan2(vy, vx) / (2 * np.pi)) % 1.0; spd = np.sqrt(vx ** 2 + vy ** 2) * (n / 2)
        br = np.clip(mass / 2.5, 0, 1) ** 0.6; sat = np.clip(0.4 + spd, 0, 1)
        rgb = np.zeros((n, n, 3))
        for j in range(n):
            for i in range(n):
                if br[j, i] > 0.01: rgb[j, i] = colorsys.hsv_to_rgb(ang[j, i], sat[j, i], br[j, i])
        im = Image.fromarray((rgb * 255).astype(np.uint8)).resize((n * sc, n * sc), Image.NEAREST)
        d = ImageDraw.Draw(im)
        r = m.readout(S)
        for i in range(x.bits + 1):
            for s in (0, 1):
                cx = lay.cols[2] + (s * 2 - 1) * lay.dx; cy = lay.ys[i]
                ok = (s == ((want >> i) & 1)); col = (60, 220, 90) if ok else (200, 70, 70)
                d.ellipse([(cx - lay.rd) * sc, (cy - lay.rd) * sc, (cx + lay.rd) * sc, (cy + lay.rd) * sc], outline=col)
        for op, val in ((0, x.A), (1, x.B)):
            for i in range(x.bits):
                for s in (0, 1):
                    cx = lay.cols[op] + (s * 2 - 1) * lay.dx; cy = lay.ys[i]
                    d.ellipse([(cx - lay.rd) * sc, (cy - lay.rd) * sc, (cx + lay.rd) * sc, (cy + lay.rd) * sc], outline=(120, 120, 120) if s != ((val >> i) & 1) else (255, 255, 255))
        d.text((4, 4), f"{x.A} + {x.B} = {want}   t={t}", fill=(255, 255, 255))
        d.text((4, 16), "read: " + "".join("1" if float(r[i]) > 0 else "0" for i in reversed(range(x.bits + 1))), fill=(255, 255, 255))
        frames.append(im)
    frames[0].save(x.out, save_all=True, append_images=frames[1:], duration=60, loop=0)
    print("wrote", x.out, len(frames))


if __name__ == "__main__":
    main()
