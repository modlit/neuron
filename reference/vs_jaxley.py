"""neuron against Jaxley on the same cell.

neuron and Jaxley 0.14.1 solve the same equations: the cable equation on a branching tree, with
Hodgkin and Huxley's 1952 channels, implicit in voltage, the gates stepped exponentially. They lay
out compartments differently. neuron puts one at every traced point; Jaxley cuts each branch into
cylinders. So the check runs both on the opening cell (seed 7) and on copies with 2, 4 and 8 times
as many points, and looks for the two to converge on the same answer.

- Passive dendrites: 1 nA for 1 ms at ten dendrite tips (every fourth), peak rise at the tip and at
  the cell body.
- Active cell: 3 nA for 2 ms at the cell body, and 1 nA for 1 ms at two tips with the dendrites'
  default channels; spike peak at the cell body and when the axon tip crosses 0 mV.

Run from apps/neuron, in an environment with jaxley 0.14.1 and numpy:
    python reference/vs_jaxley.py

The run quoted in the neuron write-up is saved in vs_jaxley.txt.
"""

import json
import os
import subprocess
import tempfile
import warnings

import jax
import jaxley as jx
import numpy as np
from jaxley.channels import HH

warnings.filterwarnings("ignore")  # Jaxley warns about the single-point soma; it is handled.
jax.config.update("jax_enable_x64", True)

CRATE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DT = 0.025
TIPS = [42, 110, 156, 193, 222, 276, 310, 351, 401, 437]
LEVELS = [1, 2, 4, 8]


def neuron(swc, nodes, **env):
    """Run neuron's engine (examples/export_check.rs) on an SWC file; returns one run per node."""
    env = dict(
        os.environ, NEURON_SWC=swc, **{f"NEURON_{k.upper()}": str(v) for k, v in env.items()}
    )
    with tempfile.NamedTemporaryFile(suffix=".swc") as out:
        cmd = ["cargo", "run", "--release", "-q", "--example", "export_check", "--", out.name]
        res = subprocess.run(
            cmd + [str(n) for n in nodes],
            cwd=CRATE,
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
    return json.loads(res.stdout)["runs"]


def opening_cell(path):
    """neuron's opening cell, written as SWC by the example."""
    env = {k: v for k, v in os.environ.items() if k != "NEURON_SWC"}
    cmd = ["cargo", "run", "--release", "-q", "--example", "export_check", "--", path, "0"]
    subprocess.run(cmd, cwd=CRATE, env=env, capture_output=True, check=True)
    return np.loadtxt(path)


def densify(swc, k, path):
    """The same tree with k - 1 points added evenly along every segment. Returns the new index of
    every original point and the positions of all points. A segment leaving the spherical soma is
    filled in from the soma's surface, as neuron measures it."""
    rows, new = [], []
    for r in swc:
        p = int(r[6]) - 1
        if p < 0:
            rows.append([1, *r[2:5], r[5], -1])
            new.append(0)
            continue
        a, ra, b, rb, prev = swc[p, 2:5], swc[p, 5], r[2:5], r[5], new[p]
        if swc[p, 1] == 1 and swc[p, 6] < 0:
            a, ra = a + ra * (b - a) / np.linalg.norm(b - a), rb
        for j in range(1, k):
            f = j / k
            rows.append([r[1], *(a + f * (b - a)), ra + f * (rb - ra), prev + 1])
            prev = len(rows) - 1
        rows.append([r[1], *b, rb, prev + 1])
        new.append(len(rows) - 1)
    with open(path, "w") as f:
        for i, r in enumerate(rows):
            f.write(
                f"{i + 1} {int(r[0])} {r[1]:.5f} {r[2]:.5f} {r[3]:.5f} {r[4]:.5f} {int(r[5])}\n"
            )
    return new, np.array([r[1:4] for r in rows])


def rates(v):
    def x(a, b):
        return b if abs(a) < 1e-7 else a / (1 - np.exp(-a / b))

    return [
        (0.1 * x(v + 40, 10), 4 * np.exp(-(v + 65) / 18)),
        (0.07 * np.exp(-(v + 65) / 20), 1 / (1 + np.exp(-(v + 35) / 10))),
        (0.01 * x(v + 55, 10), 0.125 * np.exp(-(v + 65) / 80)),
    ]


def e_leak(gna, gk):
    """neuron's leak reversal, which makes -65 mV the resting potential (mS/cm2 in)."""
    (am, bm), (ah, bh), (an, bn) = rates(-65.0)
    m, h, n = am / (am + bm), ah / (ah + bh), an / (an + bn)
    return -65 + (gna * m**3 * h * (-65 - 50) + gk * n**4 * (-65 + 77)) / 0.3


def jaxley_cell(swc, k, active):
    """The cell in Jaxley with neuron's settings, compartments about as long as neuron's."""
    c = jx.read_swc(swc, ncomp=1, max_branch_len=8.0 / k)
    c.set("axial_resistivity", 100.0)
    c.set("capacitance", 1.0)
    c.set("v", -65.0)
    c.insert(HH())
    c.set("HH_gLeak", 0.0003)
    gna, gk = (60, 18) if active else (0, 0)
    c.basal.set("HH_gNa", gna * 1e-3)
    c.basal.set("HH_gK", gk * 1e-3)
    c.basal.set("HH_eLeak", e_leak(gna, gk))
    for g in (c.soma, c.axon):
        g.set("HH_eLeak", e_leak(120, 36))
    c.init_states()
    return c, c.nodes[["x", "y", "z"]].to_numpy()


def jaxley(c, stim, amp, dur, probes):
    c.delete_stimuli()
    c.delete_recordings()
    c.select(nodes=stim).stimulate(jx.step_current(0.0, dur, amp, DT, 20.0), verbose=False)
    for p in probes:
        c.select(nodes=p).record("v", verbose=False)
    return np.asarray(jx.integrate(c, delta_t=DT))


def nearest(xyz, p):
    return int(np.argmin(np.linalg.norm(xyz - p, axis=1)))


def crossing(v):
    i = int(np.argmax(np.asarray(v) > 0.0))
    return i * DT if v[i] > 0.0 else float("nan")


def main():
    with tempfile.TemporaryDirectory() as tmp:
        swc = opening_cell(os.path.join(tmp, "cell.swc"))
        axon_tip = max(i for i in range(len(swc)) if swc[i, 1] == 2)
        print("Passive dendrites, 1 nA for 1 ms at ten tips: Jaxley against neuron")
        for k in LEVELS:
            path = os.path.join(tmp, f"cell_x{k}.swc")
            new, pos = densify(swc, k, path)
            runs = neuron(path, [new[t] for t in TIPS])
            c, xyz = jaxley_cell(path, k, active=False)
            tn, tj, sn, sj = [], [], [], []
            for t, r in zip(TIPS, runs):
                j = nearest(xyz, pos[new[t]])
                v = jaxley(c, j, 1.0, 1.0, [0, j])
                tn.append(max(r["stim"]) + 65)
                tj.append(v[1].max() + 65)
                sn.append(max(r["soma"]) + 65)
                sj.append(v[0].max() + 65)
            dt_, ds = np.array(tj) / tn - 1, np.array(sj) / sn - 1
            print(
                f"  x{k}: {len(pos)} and {len(xyz)} compartments | tip: neuron {np.median(tn):.2f} "
                f"mV, Jaxley {np.median(tj):.2f}, {100 * dt_.min():+.1f} to {100 * dt_.max():+.1f}% "
                f"| cell body: neuron {np.median(sn):.3f} mV, Jaxley {np.median(sj):.3f}, "
                f"{100 * ds.min():+.1f} to {100 * ds.max():+.1f}%",
                flush=True,
            )
        print("Active cell: spike peak at the cell body, and when the axon tip crosses 0 mV")
        cases = [
            ("cell body, 3 nA for 2 ms", 0, 3.0, 2.0),
            ("tip 437, 1 nA for 1 ms", 437, 1.0, 1.0),
            ("tip 110, 1 nA for 1 ms", 110, 1.0, 1.0),
        ]
        for k in (1, 4):
            path = os.path.join(tmp, f"cell_x{k}.swc")
            new, pos = densify(swc, k, path)
            c, xyz = jaxley_cell(path, k, active=True)
            ja = nearest(xyz, pos[new[axon_tip]])
            for name, node, amp, dur in cases:
                r = neuron(path, [new[node]], active=1, amp=amp, dur=dur, probe=new[axon_tip])[0]
                v = jaxley(c, nearest(xyz, pos[new[node]]), amp, dur, [0, ja])
                ns, js = np.array(r["soma"]), v[0]
                print(
                    f"  x{k} {name}: cell body peak neuron {ns.max():.1f} mV at "
                    f"{ns.argmax() * DT:.3f} ms, Jaxley {js.max():.1f} at {js.argmax() * DT:.3f} | "
                    f"axon tip neuron {crossing(r['probe']):.3f} ms, Jaxley {crossing(v[1]):.3f}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
