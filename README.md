# RNA-binding residue prediction

Given a protein structure, predict which of its residues touch RNA. Trained on a
curated set of protein-RNA complexes from the PDB.

This is a baseline. I wanted a number I could trust before trying anything bigger
on the same data.

The dataset is part of ongoing work at the Bioinformatics Centre, IIT Kharagpur,
so it is not in this repo. The code works on any folder of PDB or mmCIF files.

## Pipeline

1. `src/prepare_chains.py` picks the chains to use from the representative table
2. `src/features.py` reads the structures and writes one row per residue
3. MMseqs2 clusters the chains at 30% identity
4. `src/train.py` trains four models and scores them

## Labels

A residue binds if any heavy atom is within 4.5 A of a heavy atom in a partner
RNA or hybrid chain. First model only. Polymer residues only, no ligands or
water. All altlocs. Hybrids count as RNA.

These are the same rules the curation pipeline used, so the labels can be checked
against its per-chain contact counts. `--expected` does that and prints any chain
where the two disagree.

## Features

Each residue gets:

- amino acid identity, Kyte-Doolittle hydrophobicity, side chain charge
- relative solvent accessibility (Shrake-Rupley, max ASA from Tien et al. 2013)
- contact number, meaning CA atoms within 10 A
- relative position in the chain

All of it except position is then stacked over a window of 7 residues either side.

RSA and contact number are computed on the protein chain alone, after deleting the
RNA. Compute them on the complex and you leak the label.

## Models

| name | model | features |
|---|---|---|
| `lr_seq` | logistic regression | sequence window |
| `rf_seq` | random forest | sequence window |
| `rf_all` | random forest | sequence + structure |
| `mlp_all` | PyTorch MLP | sequence + structure |

`rf_all` against `rf_seq` is the comparison I care about. Same model, same data,
structure features on or off.

## Splitting

Residue-level random splits give nonsense here, because neighbouring residues of
one protein end up on both sides. Everything splits by protein instead.

`StratifiedGroupKFold` keeps a whole chain, or a whole cluster of homologues, in
one fold. Pass `--clusters` and anything above 30% identity stays together;
without it only identical sequences are grouped, and the script warns you.

Threshold selection and MLP early stopping use a validation split carved out of
the training proteins. The test fold is never touched.

Between 9% and 20% of residues bind depending on the subset, so accuracy is
useless. Scores are MCC, AUROC and AUPRC, with the prevalence printed so AUPRC
means something.

## Usage

```bash
pip install -r requirements.txt

python src/prepare_chains.py --table representatives.tsv --out data/reps.csv

python src/features.py --structures nr95_chains --chains data/reps.csv \
    --out data/residues.csv --fasta data/chains.fasta \
    --expected tables/chains_protein.tsv --workers 32

mmseqs easy-cluster data/chains.fasta data/clu30 tmp --min-seq-id 0.3 -c 0.8

python src/train.py --residues data/residues.csv \
    --clusters data/clu30_cluster.tsv --out results

python src/train.py --residues data/residues.csv \
    --clusters data/clu30_cluster.tsv --where is_ribosomal=0 \
    --out results_nonribosomal
```

`--chains` wants a CSV or TSV with `pdb_id` and `protein_chain`, plus optionally
`rna_chains` and `file`. Any other column gets copied into the residue table, so
`is_ribosomal` can be used later to subset and `chain_id` to join results back.
Structures can be `.pdb`, `.cif` or `.ent`, gzipped or not.

There are two layouts. The default, `--layout chain`, expects one file per chain
called `<chain_id>.cif.gz` holding the chain plus the nucleic acid it touches.
Much faster, since no whole ribosome ever gets parsed. `--layout entry` expects
one file per PDB entry. Labels come out the same either way.

## Two things that cost me time

Biopython reports mmCIF chains by `auth_asym_id`. If your pipeline recorded
`label_asym_id` instead, they are not interchangeable. In 1A1T, `label_asym` A is
the RNA and B the protein, while `auth_asym` A is the protein and B the RNA.
Use the auth column. `prepare_chains.py` refuses a `--chain-col` that looks like
a label column.

Redundancy reduction for a structural dataset and for ML splits are not the same
job. 95% identity gets rid of duplicate depositions but leaves close homologues,
and those end up on both sides of a split. Cluster again at 30% and use that for
the CV groups.

## Results

Five-fold cross-validation, proteins grouped at 30% identity. Run twice: once on
everything, once with ribosomal proteins removed.

**All RNA-contacting representatives.** 7,621 chains, 1,559,567 residues, 20.2%
binding, so random gives AUPRC 0.202.

| Model | MCC | AUROC | AUPRC |
|---|---|---|---|
| lr_seq | 0.401 +/- 0.017 | 0.798 +/- 0.007 | 0.547 +/- 0.028 |
| rf_seq | 0.428 +/- 0.020 | 0.813 +/- 0.007 | 0.573 +/- 0.029 |
| rf_all | **0.476 +/- 0.022** | **0.851 +/- 0.009** | **0.627 +/- 0.031** |
| mlp_all | 0.456 +/- 0.019 | 0.837 +/- 0.008 | 0.601 +/- 0.031 |

**Non-ribosomal only.** 2,550 chains, 832,918 residues, 8.6% binding, random
AUPRC 0.086.

| Model | MCC | AUROC | AUPRC |
|---|---|---|---|
| lr_seq | 0.228 +/- 0.009 | 0.739 +/- 0.009 | 0.255 +/- 0.012 |
| rf_seq | 0.256 +/- 0.010 | 0.758 +/- 0.008 | 0.302 +/- 0.018 |
| rf_all | **0.300 +/- 0.013** | **0.803 +/- 0.009** | **0.339 +/- 0.012** |
| mlp_all | 0.278 +/- 0.008 | 0.785 +/- 0.007 | 0.304 +/- 0.006 |

Structure adds about 0.045 MCC over sequence alone. The same gain shows up on
both sets, which differ a lot in composition and class balance, so I think it is
the features doing it and not one lucky split.

The random forest beats the MLP by roughly 0.02 MCC on identical features, in
both runs. Normal enough for tabular data this size.

Ribosomal proteins make the whole thing look easier than it is. Take them out and
MCC drops from 0.476 to 0.300. They are 5,072 of the 7,621 chains and they are
stuffed with lysine and arginine, so composition alone gets you a long way on
them. Quote the full-set number on its own and you are overselling.

Some of that drop is prevalence rather than the model, though. It falls from
20.2% to 8.6%, and MCC moves with prevalence. Measured against its own baseline
the non-ribosomal set actually does better: AUPRC 0.339 on a prevalence of 0.086
is 3.9x random, against 3.1x for the full set.

## Known problems

- Features come from the bound conformation. Expect worse on apo or predicted
  structures.
- One structure per chain. Nothing here knows that interfaces move.
- No evolutionary information, no embeddings, no 3D graph.
- Windows run over observed residues, so a window can jump across a gap in the
  model.
- 4.5 A is one choice among several. It does not separate hydrogen bonds from
  stacking or water-mediated contacts.
- 125 of the 7,621 chains disagree with the curation pipeline's own contact
  counts, all of them undercounts. Cause was modified amino acids such as MSE,
  UNK residues, and modified nucleotides such as G3A getting skipped.
  `features.py` handles all three now, but the tables above predate the fix.
  It is 1.6% of chains and a few residues each, so the numbers do not move.
  Re-run with `--expected` to confirm.

## Things to try next

- ESM-2 embeddings as residue features
- A graph network over the 3D neighbourhood instead of a sequence window
- MD ensembles instead of single structures
- Whether predicted binding shifts under disease-associated mutations

## Contact

Amar Prasad Kar, Bioinformatics Centre, IIT Kharagpur
