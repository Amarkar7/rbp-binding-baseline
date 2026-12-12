"""
Make small synthetic protein-RNA "complexes" (PDB format) to smoke-test the
pipeline without real data. The geometry is crude and NOT physically realistic;
residues facing the RNA are enriched in Lys/Arg so that a model has a signal
to find. Use real PDB entries for any reported result.

python tests/make_toy_data.py --out tests/toy_structures --n 30
"""

import argparse
from pathlib import Path

import numpy as np

AA3 = ["ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
       "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL"]
BINDER_AA = ["LYS", "ARG", "ARG", "ASN", "SER", "TYR", "GLN", "HIS"]


def atom_line(serial, name, resname, chain, resnum, xyz, element, het=False):
    rec = "HETATM" if het else "ATOM  "
    name_f = f" {name:<3}" if len(name) < 4 else name
    return (f"{rec}{serial:5d} {name_f} {resname:>3} {chain}{resnum:4d}    "
            f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00 20.00          {element:>2}\n")


def make_complex(rng, n_res):
    radius = 1.9 * n_res ** (1 / 3) + 3
    pos, tries = [np.zeros(3)], 0
    while len(pos) < n_res:
        step = rng.normal(size=3)
        step *= 3.8 / np.linalg.norm(step)
        cand = pos[-1] + step
        tries += 1
        clash = tries < 200 and any(np.linalg.norm(cand - q) < 3.6 for q in pos[-30:-1])
        if np.linalg.norm(cand) < radius and not clash:
            pos.append(cand)
            tries = 0
    pos = np.array(pos)
    direction = rng.normal(size=3)
    direction /= np.linalg.norm(direction)
    facing = pos @ direction > radius * 0.45

    lines, serial = [], 1
    for i, ca in enumerate(pos):
        res = rng.choice(BINDER_AA) if facing[i] and rng.random() < 0.6 else rng.choice(AA3)
        atoms = [("N", "N"), ("CA", "C"), ("C", "C"), ("O", "O")]
        if res != "GLY":
            atoms.append(("CB", "C"))
        for name, el in atoms:
            xyz = ca if name == "CA" else ca + rng.normal(scale=0.9, size=3)
            if name == "CB" and facing[i]:
                xyz = ca + 1.5 * direction
            lines.append(atom_line(serial, name, res, "A", i + 1, xyz, el))
            serial += 1
    lines.append("TER\n")

    # RNA strand lying just outside the protein surface on the chosen side
    surface = pos[facing].mean(axis=0) if facing.any() else direction * radius
    perp = np.cross(direction, rng.normal(size=3))
    perp /= np.linalg.norm(perp)
    for j in range(12):
        center = surface + direction * 5.5 + perp * (j - 6) * 5.9
        for name, el in [("P", "P"), ("C1'", "C"), ("O2'", "O"), ("N1", "N")]:
            xyz = center + rng.normal(scale=1.0, size=3)
            lines.append(atom_line(serial, name, rng.choice(list("AUGC")), "B", j + 1, xyz, el))
            serial += 1
    lines.append("TER\nEND\n")
    return "".join(lines)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("tests/toy_structures"))
    p.add_argument("--n", type=int, default=30)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    rng = np.random.default_rng(a.seed)
    a.out.mkdir(parents=True, exist_ok=True)
    for k in range(a.n):
        (a.out / f"toy{k:03d}.pdb").write_text(make_complex(rng, int(rng.integers(60, 160))))
    print(f"wrote {a.n} toy structures to {a.out}")


if __name__ == "__main__":
    main()
