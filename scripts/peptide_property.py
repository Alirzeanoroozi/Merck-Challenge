#!/usr/bin/env python3
"""Compute physicochemical properties for linker peptide sequences."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from Bio.SeqUtils.ProtParam import ProteinAnalysis


def peptide_properties(seq: str, source: str = "") -> dict:
    p = ProteinAnalysis(seq)
    return {
        "source": source,
        "sequence": seq,
        "length": len(seq),
        "pI": round(p.isoelectric_point(), 2),
        "charge_pH_7_4": round(p.charge_at_pH(7.4), 2),
        "charge_pH_6_0": round(p.charge_at_pH(6.0), 2),
        "charge_pH_5_0": round(p.charge_at_pH(5.0), 2),
        "mw_Da": round(p.molecular_weight(), 2),
        "aromaticity": round(p.aromaticity(), 3),
        "instability_index": round(p.instability_index(), 2),
        "gravy_hydrophobicity": round(p.gravy(), 3),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sequences",
        nargs="+",
        default=["AAA", "MLEEE", "GGG", "EPAEE", "VCIT"],
        help="Peptide sequences (space-separated)",
    )
    parser.add_argument(
        "--sources",
        nargs="+",
        default=[
            "boltzgen_rank1",
            "boltzgen_rank2",
            "adflip_rank1",
            "adflip_rank2",
            "adcetris_ValCit_ref",
        ],
    )
    parser.add_argument(
        "--out-csv",
        default="results/peptide_properties.csv",
        help="Output CSV path",
    )
    args = parser.parse_args()

    if len(args.sources) != len(args.sequences):
        raise SystemExit("--sources must match --sequences length")

    rows = [
        peptide_properties(seq, src)
        for seq, src in zip(args.sequences, args.sources, strict=True)
    ]

    out = Path(args.out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {out}")
    for row in rows:
        print(f"  {row['source']:20s} {row['sequence']:6s}  GRAVY={row['gravy_hydrophobicity']:+.3f}  II={row['instability_index']:.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
