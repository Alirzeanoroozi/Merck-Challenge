#!/usr/bin/env python3
"""
Check whether a peptide binds to antibody non-Fv residues in an mmCIF structure.

The script computes heavy-atom contacts between a peptide chain and antibody chains,
then classifies each contact as Fv or non-Fv based on user-provided Fv residue ranges.

Example:
  python scripts/check_peptide_non_fv_binding.py \
    --cif workbench/adc_brentuximab_linker/final_ranked_designs/final_2_designs/rank1_brentuximab_linker_1.cif \
    --peptide-chain C \
    --antibody-chain A:1-117 \
    --antibody-chain B:1-111 \
    --cutoff 4.5
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass

import gemmi


@dataclass(frozen=True)
class AtomRecord:
    chain: str
    resseq: int
    atom_name: str
    x: float
    y: float
    z: float


def parse_chain_spec(spec: str) -> tuple[str, tuple[int, int]]:
    """
    Parse '<chain>:<start>-<end>' into ('chain', (start, end)).
    """
    if ":" not in spec or "-" not in spec:
        raise ValueError(f"Invalid --antibody-chain value '{spec}', expected CHAIN:START-END")
    chain_id, span = spec.split(":", 1)
    start_str, end_str = span.split("-", 1)
    return chain_id, (int(start_str), int(end_str))


def is_heavy_atom(atom: gemmi.Atom) -> bool:
    return atom.element.name != "H"


def residue_number(res: gemmi.Residue) -> int:
    # Works for standard integer numbering. (Insertion codes are ignored here.)
    return res.seqid.num


def collect_chain_atoms(chain: gemmi.Chain) -> list[AtomRecord]:
    atoms: list[AtomRecord] = []
    for res in chain:
        resseq = residue_number(res)
        for atom in res:
            if not is_heavy_atom(atom):
                continue
            pos = atom.pos
            atoms.append(
                AtomRecord(
                    chain=chain.name,
                    resseq=resseq,
                    atom_name=atom.name.strip(),
                    x=float(pos.x),
                    y=float(pos.y),
                    z=float(pos.z),
                )
            )
    return atoms


def sq_distance(a: AtomRecord, b: AtomRecord) -> float:
    dx = a.x - b.x
    dy = a.y - b.y
    dz = a.z - b.z
    return dx * dx + dy * dy + dz * dz


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cif", required=True, help="Input mmCIF file")
    parser.add_argument("--peptide-chain", required=True, help="Peptide chain ID (e.g. C)")
    parser.add_argument(
        "--antibody-chain",
        action="append",
        required=True,
        help="Antibody chain + Fv range as CHAIN:START-END (repeatable)",
    )
    parser.add_argument(
        "--cutoff",
        type=float,
        default=4.5,
        help="Heavy-atom contact distance cutoff in Angstrom (default: 4.5)",
    )
    args = parser.parse_args()

    st = gemmi.read_structure(args.cif)
    if len(st) == 0:
        print(f"ERROR: no model found in {args.cif}", file=sys.stderr)
        return 2
    model = st[0]

    antibody_specs = dict(parse_chain_spec(s) for s in args.antibody_chain)
    peptide_chain_id = args.peptide_chain

    chains = {chain.name: chain for chain in model}
    missing = [c for c in [peptide_chain_id, *antibody_specs.keys()] if c not in chains]
    if missing:
        print(f"ERROR: missing chain(s) in structure: {', '.join(missing)}", file=sys.stderr)
        return 2

    peptide_atoms = collect_chain_atoms(chains[peptide_chain_id])
    if not peptide_atoms:
        print("ERROR: peptide chain has no heavy atoms", file=sys.stderr)
        return 2

    cutoff_sq = args.cutoff * args.cutoff
    fv_contacts = 0
    non_fv_contacts = 0
    seen_fv_residues: set[tuple[str, int]] = set()
    seen_non_fv_residues: set[tuple[str, int]] = set()

    for chain_id, (fv_start, fv_end) in antibody_specs.items():
        chain_atoms = collect_chain_atoms(chains[chain_id])
        for ab_atom in chain_atoms:
            min_sq = math.inf
            for pep_atom in peptide_atoms:
                d2 = sq_distance(ab_atom, pep_atom)
                if d2 < min_sq:
                    min_sq = d2
            if min_sq > cutoff_sq:
                continue

            is_fv = fv_start <= ab_atom.resseq <= fv_end
            if is_fv:
                fv_contacts += 1
                seen_fv_residues.add((ab_atom.chain, ab_atom.resseq))
            else:
                non_fv_contacts += 1
                seen_non_fv_residues.add((ab_atom.chain, ab_atom.resseq))

    print(f"Structure: {args.cif}")
    print(f"Peptide chain: {peptide_chain_id}")
    print(f"Contact cutoff: {args.cutoff:.2f} A")
    print("Antibody Fv definitions:")
    for chain_id, (start, end) in antibody_specs.items():
        print(f"  - chain {chain_id}: Fv {start}-{end}")
    print()
    print(f"Heavy-atom contacts to Fv region: {fv_contacts}")
    print(f"Heavy-atom contacts to non-Fv region: {non_fv_contacts}")
    print(f"Unique Fv residues in contact: {len(seen_fv_residues)}")
    print(f"Unique non-Fv residues in contact: {len(seen_non_fv_residues)}")

    if non_fv_contacts > 0:
        print("\nPASS: peptide contacts non-Fv antibody residues.")
        return 0

    print("\nFAIL: no peptide contacts to non-Fv antibody residues were found.")
    print("      Contacts are only in Fv (or no antibody contact at all).")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
