"""
Turn the non-redundant representative table into the --chains list that
features.py reads.

Selection
---------
Keeps representatives whose `na_contact` includes RNA or HYBRID, because the
manuscript counts polyribonucleotide and hybrid entities together as RNA.
Chains touching only DNA, or nothing, are dropped: they carry no positive
labels. Only the RNA/hybrid partner chains are passed on, so a DNA partner of
a chain that also binds RNA is never treated as RNA.

Chain identifiers
-----------------
features.py reads chains through Biopython, which reports mmCIF chains by
**auth_asym_id**. `label_asym_id` can be a different chain entirely: in PDB
1A1T, label_asym A is the RNA and B the protein, while auth_asym A is the
protein and B the RNA. This script reads the auth columns and refuses a
--chain-col that looks like a label column.

Layout
------
--layout chain  (default) one file per representative, named <chain_id>.cif.gz,
                as written by `rbp_final_nr95.py export` into nr95_chains/.
                Much faster: no ribosome entry is parsed whole.
--layout entry  one file per PDB entry, named <PDBID>.cif.gz.

Example
-------
python src/prepare_chains.py --table representatives.tsv \
    --out data/reps.csv --exclude-ribosomal
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
from pathlib import Path

import pandas as pd

log = logging.getLogger("prepare_chains")

CHAIN_TYPE = re.compile(r"([^\s,;()]+)\s*\(([^)]*)\)")
RNA_TYPES = ("RNA", "HYBRID")
YES = {"yes", "y", "true", "1"}


def parse_na_chains(value: str, want=RNA_TYPES) -> list[str]:
    """`A(RNA),a(HYBRID)` -> ['A(RNA)', 'a(HYBRID)'], keeping only wanted types.

    Types are preserved so the residue table records what each partner was.
    A duplicated author chain name (two subchains sharing one name) collapses
    to one entry, which is what reading that chain from the file gives."""
    out = []
    for chain, kind in CHAIN_TYPE.findall(value or ""):
        if any(w in kind.upper() for w in want):
            item = f"{chain}({kind.upper()})"
            if item not in out:
                out.append(item)
    return out


def read_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in (".xlsx", ".xlsm"):
        return pd.read_excel(path, dtype=str, keep_default_na=False)
    sep = "\t" if path.suffix.lower() in (".tsv", ".tab") else ","
    return pd.read_csv(path, sep=sep, dtype=str, keep_default_na=False)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--table", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--layout", choices=("chain", "entry"), default="chain")
    p.add_argument("--exclude-ribosomal", action="store_true")
    p.add_argument("--pdb-col", default="pdb_id")
    p.add_argument("--chain-col", default="auth_chain", help="NOT label_asym")
    p.add_argument("--id-col", default="chain_id")
    p.add_argument("--na-chains-col", default="na_chains")
    p.add_argument("--na-contact-col", default="na_contact")
    p.add_argument("--ribosomal-col", default="ribosomal")
    p.add_argument("--keep", default="chain_id,cluster_id,rbp_class,method,resolution,completeness,uniprot",
                   help="comma-separated columns to carry into the residue table")
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if "label" in args.chain_col.lower():
        log.error("--chain-col %r looks like a label_asym column; features.py needs auth ids",
                  args.chain_col)
        return 1

    df = read_table(args.table)
    log.info("read %d rows from %s", len(df), args.table)
    for col in (args.pdb_col, args.chain_col):
        if col not in df.columns:
            log.error("no column %r; have: %s", col, ", ".join(df.columns))
            return 1

    if args.na_contact_col in df.columns:
        types = df[args.na_contact_col].str.upper()
        keep = types.apply(lambda v: any(t in v.split("+") for t in RNA_TYPES))
        log.info("na_contact values: %s", df[args.na_contact_col].value_counts().to_dict())
        df = df[keep]
        log.info("touching RNA or hybrid: %d rows", len(df))
    else:
        log.warning("no %r column; keeping every row", args.na_contact_col)

    if args.exclude_ribosomal:
        if args.ribosomal_col not in df.columns:
            log.error("no column %r to filter on", args.ribosomal_col)
            return 1
        n = len(df)
        df = df[~df[args.ribosomal_col].str.strip().str.lower().isin(YES)]
        log.info("excluding ribosomal: %d -> %d rows", n, len(df))

    use_id = args.id_col in df.columns
    if not use_id and args.layout == "chain":
        log.error("--layout chain needs the %r column to name each file", args.id_col)
        return 1

    rows, no_partner = [], []
    for _, r in df.iterrows():
        partners = parse_na_chains(r.get(args.na_chains_col, ""))
        ident = r[args.id_col] if use_id else f"{r[args.pdb_col]}_{r[args.chain_col]}"
        if not partners:
            no_partner.append(ident)
            continue
        out = {"pdb_id": r[args.pdb_col],
               "protein_chain": r[args.chain_col],
               "rna_chains": ",".join(partners),
               "file": f"{ident}.cif.gz" if args.layout == "chain" else f"{r[args.pdb_col]}.cif.gz"}
        if args.ribosomal_col in df.columns:
            out["is_ribosomal"] = int(str(r[args.ribosomal_col]).strip().lower() in YES)
        for col in (c.strip() for c in args.keep.split(",") if c.strip()):
            if col in df.columns:
                out[col] = r[col]
        rows.append(out)

    if no_partner:
        log.warning("%d rows had no RNA/hybrid partner in %r and were skipped: %s",
                    len(no_partner), args.na_chains_col, ", ".join(no_partner[:5]))
    if not rows:
        log.error("nothing left to write")
        return 1

    out = pd.DataFrame(rows)
    dup = out.duplicated(subset=["file", "protein_chain"], keep=False)
    if dup.any():
        log.warning("%d rows share a file and auth chain id (two subchains under one "
                    "author name); keeping the first of each: %s", int(dup.sum()),
                    ", ".join(out.loc[dup, "chain_id"].head(5)) if "chain_id" in out else "")
        out = out.drop_duplicates(subset=["file", "protein_chain"])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    log.info("wrote %s: %d chains across %d entries", args.out, len(out), out["pdb_id"].nunique())
    if "is_ribosomal" in out.columns:
        log.info("  ribosomal %d, non-ribosomal %d",
                 int(out["is_ribosomal"].sum()), int((out["is_ribosomal"] == 0).sum()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
