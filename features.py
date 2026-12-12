"""
Per-residue RNA-contact labels and features for protein chains in
protein-nucleic-acid complexes (PDB / mmCIF, optionally gzipped).

Contact rules match the dataset manuscript exactly:
  * first model only
  * heavy atoms of polymer residues (no ligands, ions or water)
  * every altloc of an atom is considered
  * "RNA" means polyribonucleotide AND hybrid entities
  * a residue is labelled 1 if any of its heavy atoms lies within --cutoff Å
    (default 4.5) of any heavy atom of a partner nucleic-acid chain

Features, computed on the ISOLATED protein chain so that burial by the bound
RNA cannot leak the label:
  * relative solvent accessibility (Shrake-Rupley / Tien et al. 2013 max ASA)
  * contact number (CA atoms within 10 Å)
  * amino-acid one-hot, Kyte-Doolittle hydrophobicity, side-chain charge

Output: a residue table (CSV) and a FASTA of chain sequences for clustering.

Example
-------
python src/features.py --structures nr95_chains --chains data/reps.csv \
    --out data/residues.csv --fasta data/chains.fasta \
    --expected tables/chains_protein.tsv
"""

from __future__ import annotations

import argparse
import copy
import gzip
import logging
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from Bio.Data.PDBData import protein_letters_3to1_extended as _EXT
from Bio.PDB import MMCIFParser, PDBParser, is_aa
from scipy.spatial import cKDTree
from Bio.PDB.SASA import ShrakeRupley

log = logging.getLogger("features")

AA3 = ["ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
       "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL"]
AA1 = "ARNDCQEGHILKMFPSTWYV"
THREE_TO_ONE = dict(zip(AA3, AA1))

# Modified residues map to their parent amino acid (MSE -> M, SEP -> S, ...).
# Anything else that the curation pipeline counts as a polymer residue -- UNK
# above all -- becomes "X": it holds a row so that the counts match, but
# carries no amino-acid identity.
THREE_TO_ONE_EXT = {k: v for k, v in _EXT.items() if v in AA1}
THREE_TO_ONE_EXT.update(THREE_TO_ONE)
UNKNOWN_AA = {"UNK", "XAA", "UNL"}

WATER = {"HOH", "DOD", "WAT"}
MONATOMIC = {"MG", "ZN", "NA", "K", "CA", "CL", "MN", "FE", "FE2", "CD", "NI",
             "CO", "CU", "CU1", "SR", "BA", "CS", "RB", "LI", "AL", "HG", "PT",
             "AU", "AG", "PB", "F", "BR", "I", "IOD", "SO4", "PO4", "GOL",
             "EDO", "ACT", "MPD", "PEG", "TRS", "IPA", "DMS", "NH4", "SPD",
             "SPM", "PUT", "OHX"}

# Theoretical maximum ASA (Å^2), Tien et al. 2013, PLoS ONE 8:e80635
MAX_ASA = {"A": 129, "R": 274, "N": 195, "D": 193, "C": 167, "Q": 225, "E": 223,
           "G": 104, "H": 224, "I": 197, "L": 201, "K": 236, "M": 224, "F": 240,
           "P": 159, "S": 155, "T": 172, "W": 285, "Y": 263, "V": 174,
           "X": 200}

# Kyte & Doolittle 1982
HYDROPHOBICITY = {"A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5, "Q": -3.5,
                  "E": -3.5, "G": -0.4, "H": -3.2, "I": 4.5, "L": 3.8, "K": -3.9,
                  "M": 1.9, "F": 2.8, "P": -1.6, "S": -0.8, "T": -0.7, "W": -0.9,
                  "Y": -1.3, "V": 4.2, "X": 0.0}

CHARGE = {aa: 0.0 for aa in AA1}
CHARGE["X"] = 0.0
CHARGE.update({"K": 1.0, "R": 1.0, "D": -1.0, "E": -1.0, "H": 0.1})

NUCLEOTIDE_NAMES = {"A", "U", "G", "C", "I", "T", "DA", "DT", "DG", "DC", "DU", "DI"}
WATER = {"HOH", "DOD", "WAT"}
CONTACT_RADIUS = 10.0  # Å, for contact number
RESERVED = {"pdb_id", "protein_chain", "rna_chains", "file"}


# --------------------------------------------------------------------------- #
# Atoms and residues
# --------------------------------------------------------------------------- #
def heavy_atoms(res):
    """Every heavy atom of a residue, expanding all altlocs.

    Biopython's get_atoms() yields only the selected altloc of a disordered
    atom; the manuscript counts a residue if ANY altloc is within the cutoff."""
    for atom in res.get_unpacked_list():
        if (atom.element or "").upper() not in ("H", "D"):
            yield atom


def in_named_partner(res) -> bool:
    """Every residue of an explicitly named partner chain counts, except water,
    ions and common crystallisation additives.

    Partner chains come from the curation table, which already classified them
    as polyribonucleotide or hybrid entities. Testing each residue's chemistry
    again only loses modified nucleotides the test does not know -- G3A, for
    one -- and those contacts are real."""
    name = res.get_resname().strip()
    return name not in WATER and name not in MONATOMIC


def is_rna_like(res) -> bool:
    """Heuristic used only when partner chains were not named explicitly."""
    name = res.get_resname().strip()
    if name in WATER or name in MONATOMIC:
        return False
    if name in NUCLEOTIDE_NAMES:
        return True
    return "C1'" in res and "O2'" in res and not is_aa(res)


def residue_letter(res) -> str | None:
    """One-letter code for a polymer residue, or None if it is not one.

    Matches the curation pipeline, which counts every residue of the protein
    polymer: the standard twenty, modified residues such as MSE, and UNK."""
    name = res.get_resname().strip()
    if name in THREE_TO_ONE_EXT:
        return THREE_TO_ONE_EXT[name]
    if name in UNKNOWN_AA:
        return "X"
    if is_aa(res):
        return "X"
    return None


def standard_residues(chain):
    return [r for r in chain if residue_letter(r) is not None]


def structure_id(path: Path) -> str:
    name = path.name
    if name.lower().endswith(".gz"):
        name = name[:-3]
    return name.rsplit(".", 1)[0]


def load_structure(path: Path):
    is_gz = path.name.lower().endswith(".gz")
    base = path.name.lower()[:-3] if is_gz else path.name.lower()
    parser = (MMCIFParser(QUIET=True) if base.endswith((".cif", ".mmcif"))
              else PDBParser(QUIET=True))
    opener = gzip.open if is_gz else open
    with opener(path, "rt") as handle:
        return parser.get_structure(structure_id(path), handle)


def classify_chains(model, min_protein_len: int, min_rna_len: int):
    protein, rna = [], []
    for chain in model:
        if len(standard_residues(chain)) >= min_protein_len:
            protein.append(chain)
        elif sum(is_rna_like(r) for r in chain) >= min_rna_len:
            rna.append(chain)
    return protein, rna


def isolated_chain(chain):
    """Copy of the chain holding only standard amino acids and heavy atoms."""
    c = copy.deepcopy(chain)
    for res in list(c):
        if residue_letter(res) is None:
            c.detach_child(res.id)
            continue
        for atom in list(res):
            if (atom.element or "").upper() in ("H", "D"):
                res.detach_child(atom.id)
    return c


# --------------------------------------------------------------------------- #
# Feature extraction
# --------------------------------------------------------------------------- #
def chain_table(sample_id: str, pdb_id: str, chain, na_atoms, cutoff: float,
                meta: dict | None = None) -> pd.DataFrame:
    residues = standard_residues(chain)
    if not residues:
        return pd.DataFrame()

    iso = isolated_chain(chain)
    ShrakeRupley().compute(iso, level="R")
    sasa = {r.id: r.sasa for r in iso}

    # Contacts, vectorised. A residue is bound if ANY of its heavy atoms (any
    # altloc) has a nucleic-acid heavy atom within the cutoff, which is exactly
    # "nearest neighbour distance <= cutoff". One tree query for the whole
    # chain instead of one per atom -- the difference between minutes and hours
    # on ribosomal chains, whose partner is a whole rRNA.
    coords, owner = [], []
    for i, res in enumerate(residues):
        for atom in heavy_atoms(res):
            coords.append(atom.coord)
            owner.append(i)
    labels = np.zeros(len(residues), dtype=np.int8)
    if na_atoms and coords:
        na_coords = np.asarray([a.coord for a in na_atoms], dtype=np.float64)
        dist, _ = cKDTree(na_coords).query(np.asarray(coords, dtype=np.float64),
                                           k=1, distance_upper_bound=cutoff)
        hit = np.isfinite(dist)
        if hit.any():
            labels[np.unique(np.asarray(owner)[hit])] = 1

    anchors = np.asarray([(r["CA"] if "CA" in r else next(r.get_atoms())).coord
                          for r in residues], dtype=np.float64)
    ca_tree = cKDTree(anchors)
    contact_numbers = ca_tree.query_ball_point(anchors, r=CONTACT_RADIUS, return_length=True) - 1

    rows = []
    for i, res in enumerate(residues):
        aa = residue_letter(res)
        binding = int(labels[i])
        het, resnum, icode = res.id
        rows.append({
            "sample_id": sample_id,
            "pdb_id": pdb_id,
            "chain": chain.id,
            "order": i,
            "resnum": resnum,
            "icode": icode.strip(),
            "aa": aa,
            "label": binding,
            "rsa": min(sasa.get(res.id, 0.0) / MAX_ASA[aa], 1.5),
            "contact_number": int(contact_numbers[i]),
            "hydrophobicity": HYDROPHOBICITY[aa],
            "charge": CHARGE[aa],
        })
    df = pd.DataFrame(rows)
    for key, value in (meta or {}).items():
        df[key] = value
    df["rel_position"] = df["order"] / max(len(df) - 1, 1)
    for a in AA1 + "X":
        df[f"aa_{a}"] = (df["aa"] == a).astype(np.int8)
    return df


def read_any(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in (".xlsx", ".xlsm"):
        return pd.read_excel(path, dtype=str, keep_default_na=False)
    sep = "\t" if path.suffix.lower() in (".tsv", ".tab") else ","
    # keep_default_na=False: a chain genuinely named "NA" (common in ribosomes)
    # would otherwise be read as a missing value and silently dropped.
    return pd.read_csv(path, sep=sep, dtype=str, keep_default_na=False)


def load_chain_list(path: Path):
    """Chain list keyed by the structure file stem it should be read from.

    Columns: pdb_id, protein_chain, [rna_chains], [file]. `rna_chains` is
    comma- or semicolon-separated and each item may carry its type, as
    `A(RNA),a(HYBRID)`; the type is informational, every nucleotide of a named
    chain is used. Any further column is copied into the residue table."""
    table = read_any(path)
    for col in ("pdb_id", "protein_chain"):
        if col not in table.columns:
            raise SystemExit(f"chain list has no {col!r} column; has: {', '.join(table.columns)}")
    extra = [c for c in table.columns if c not in RESERVED]

    wanted: dict[str, list] = {}
    for _, row in table.iterrows():
        stem = row["file"] if "file" in table.columns and row["file"] else row["pdb_id"]
        stem = stem[:-3] if stem.lower().endswith(".gz") else stem
        stem = stem.rsplit(".", 1)[0] if stem.lower().endswith((".cif", ".pdb", ".ent")) else stem
        raw = row.get("rna_chains", "")
        partners = [p.strip() for p in raw.replace(";", ",").split(",") if p.strip()]
        partners = [p.split("(")[0].strip() for p in partners] or None
        meta = {c: row[c] for c in extra}
        wanted.setdefault(stem, []).append((row["protein_chain"], partners, meta))
    return wanted


def process_structure(path: Path, args, wanted) -> list[pd.DataFrame]:
    stem = structure_id(path)
    key = stem if wanted is None or stem in wanted else stem.upper()
    if wanted is not None and key not in wanted:
        return []
    model = next(iter(load_structure(path)))

    out = []
    if wanted is None:
        protein_chains, rna_chains = classify_chains(model, args.min_protein_len, args.min_rna_len)
        if not rna_chains:
            log.info("%s: no RNA chain found, skipped", stem)
            return []
        jobs = [(c, [r.id for r in rna_chains], {}) for c in protein_chains]
    else:
        chains_by_id = {c.id: c for c in model}
        jobs = []
        for prot_id, partners, meta in wanted[key]:
            if prot_id not in chains_by_id:
                log.warning("%s: protein chain %r not in file", stem, prot_id)
                continue
            if partners is None:
                _, rna_chains = classify_chains(model, args.min_protein_len, args.min_rna_len)
                partners = [r.id for r in rna_chains]
            missing = [p for p in partners if p not in chains_by_id]
            if missing:
                log.warning("%s: partner chain(s) %s not in file", stem, ",".join(missing))
            jobs.append((chains_by_id[prot_id], [p for p in partners if p in chains_by_id], meta))

    for chain, partner_ids, meta in jobs:
        explicit = wanted is not None and meta is not None
        na_atoms = []
        for cid in partner_ids:
            for res in model[cid]:
                if in_named_partner(res) if explicit else is_rna_like(res):
                    na_atoms.extend(heavy_atoms(res))
        sample_id = meta.get("chain_id") or f"{stem}_{chain.id}"
        df = chain_table(sample_id, stem, chain, na_atoms, args.cutoff, meta)
        if df.empty:
            continue
        if int(df["label"].sum()) < args.min_binding:
            log.info("%s: %d binding residues (< %d), skipped",
                     sample_id, int(df["label"].sum()), args.min_binding)
            continue
        out.append(df)
    return out


# Workers inherit these by fork, so the chain list is not pickled per task.
_SHARED: dict = {}


def _init_worker(args, wanted):
    _SHARED["args"] = args
    _SHARED["wanted"] = wanted
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")


def _run_one(path: Path):
    try:
        return process_structure(path, _SHARED["args"], _SHARED["wanted"])
    except Exception as exc:
        log.warning("%s: failed (%s)", path.name, exc)
        return []


def write_fasta(df: pd.DataFrame, path: Path) -> None:
    with open(path, "w") as fh:
        for sid, g in df.sort_values(["sample_id", "order"]).groupby("sample_id", sort=False):
            fh.write(f">{sid}\n{''.join(g['aa'])}\n")


def check_expected(df: pd.DataFrame, path: Path, column: str, key: str) -> None:
    """Compare computed binding counts with counts from the curation pipeline."""
    table = read_any(path)
    for col in (key, column):
        if col not in table.columns:
            log.error("--expected: no %r column in %s", col, path)
            return
    truth = {r[key]: r[column] for _, r in table.iterrows() if r[column] != ""}
    got = df.groupby("sample_id")["label"].sum().to_dict()
    checked = [(s, n, int(float(truth[s]))) for s, n in got.items() if s in truth]
    if not checked:
        log.error("--expected: no sample_id matched %r; computed look like %s, file has %s",
                  key, list(got)[:3], list(truth)[:3])
        return
    bad = [(s, n, t) for s, n, t in checked if n != t]
    log.info("--expected: %d/%d chains checked, %d match, %d differ",
             len(checked), df["sample_id"].nunique(), len(checked) - len(bad), len(bad))
    for s, n, t in bad[:10]:
        log.warning("  %s: computed %d, expected %d", s, n, t)
    if bad:
        log.warning("  labels do NOT match the curated counts -- fix before training")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--structures", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--fasta", type=Path)
    p.add_argument("--chains", type=Path, help="CSV/TSV: pdb_id,protein_chain[,rna_chains][,file]")
    p.add_argument("--cutoff", type=float, default=4.5, help="heavy-atom cutoff in Å (default 4.5)")
    p.add_argument("--min-protein-len", type=int, default=30)
    p.add_argument("--min-rna-len", type=int, default=3)
    p.add_argument("--min-binding", type=int, default=1, help="skip chains with fewer binding residues")
    p.add_argument("--expected", type=Path, help="table of curated per-chain counts to check against")
    p.add_argument("--expected-col", default="rna_contact_residues")
    p.add_argument("--expected-key", default="chain_id")
    p.add_argument("--limit", type=int, help="process at most this many structure files")
    p.add_argument("--workers", type=int, default=1,
                   help="parallel worker processes (default 1); mmCIF parsing dominates, "
                        "so this scales almost linearly with cores")
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    exts = (".pdb", ".ent", ".cif", ".mmcif")
    files = sorted(f for f in args.structures.iterdir()
                   if f.name.lower().removesuffix(".gz").endswith(exts))
    if not files:
        log.error("no structure files in %s", args.structures)
        return 1
    wanted = load_chain_list(args.chains) if args.chains else None
    if wanted is not None:
        present = {structure_id(f) for f in files}
        exact = [f for f in files if structure_id(f) in present and structure_id(f) in wanted]
        if exact:
            # Exact filenames only. Chain ids are case-sensitive (9Q87_e and
            # 9Q87_E are different chains), so a case-insensitive fallback
            # would read some chains from the wrong file.
            files = exact
            absent = [k for k in wanted if k not in present]
        else:
            log.warning("no exact filename matched the chain list; "
                        "falling back to case-insensitive matching")
            upper = {p.upper() for p in present}
            files = [f for f in files if structure_id(f).upper() in wanted]
            absent = [k for k in wanted if k.upper() not in upper]
        if absent:
            log.warning("%d chain-list entries have no structure file, e.g. %s",
                        len(absent), ", ".join(absent[:5]))
    if args.limit:
        files = files[:args.limit]
    log.info("processing %d structure files", len(files))

    tables = []
    if args.workers and args.workers > 1:
        log.info("using %d worker processes", args.workers)
        with Pool(args.workers, initializer=_init_worker, initargs=(args, wanted)) as pool:
            for i, part in enumerate(pool.imap_unordered(_run_one, files, chunksize=4), 1):
                tables.extend(part)
                if i % 200 == 0:
                    log.info("  %d/%d", i, len(files))
    else:
        _init_worker(args, wanted)
        for i, f in enumerate(files, 1):
            tables.extend(_run_one(f))
            if i % 200 == 0:
                log.info("  %d/%d", i, len(files))

    if not tables:
        log.error("no usable protein chains found")
        return 1
    df = pd.concat(tables, ignore_index=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    if args.fasta:
        write_fasta(df, args.fasta)
    log.info("wrote %s: %d chains, %d residues, %.1f%% binding",
             args.out, df["sample_id"].nunique(), len(df), 100 * df["label"].mean())
    if wanted is not None and not args.limit:
        asked = sum(len(v) for v in wanted.values())
        got = df["sample_id"].nunique()
        if got != asked:
            log.warning("%d of %d requested chains produced no rows "
                        "(missing file, chain absent, or no binding residues)", asked - got, asked)
    dup = df.duplicated(subset=["sample_id", "order"]).sum()
    if dup:
        log.error("%d duplicated residue rows -- two files wrote the same sample_id", dup)
    if args.expected:
        check_expected(df, args.expected, args.expected_col, args.expected_key)
    return 0


if __name__ == "__main__":
    sys.exit(main())
