#!/usr/bin/env python3
"""BoltzGen-ADC end-to-end pipeline orchestrator."""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import gemmi

REPO_ROOT = Path(__file__).resolve().parent
GITHUB_ROOT = REPO_ROOT.parent
ADFLIP_ROOT = GITHUB_ROOT / "ADFLIP"
BOLTZGEN_SPEC = REPO_ROOT / "adc_brentuximab_linker_boltzgen_results/brentuximab_linker.yaml"
BOLTZGEN_OUTPUT = REPO_ROOT / "adc_brentuximab_linker_boltzgen_results"
RESULTS_ROOT = REPO_ROOT / "results"
PROTEASE_DIR = REPO_ROOT / "protease"
PROTEASE_RUNS = PROTEASE_DIR / "boltz_runs"

CATHEPSIN_B_SEQUENCE = (
    "MRSRPSFHPLSDELVNYVNKRNTTWQAGHNFYNVDMSYLKRLCGTFLGGPKPPQRVMFTEDLKLPASFDAREQWPQCPTIKEIRDQGSCGSCWAFGAVEAISDRICIHTNAHVSVEVSAEDLLTCCGSMCGDGCNGGYPAEAWNFWTRKGLVSGGLYESHVGCRPYSIPPCEHHVNGSRPPCTGEGDTPKCSKICEPGYSPTYKQDKHYGYNSYSVSNSEKDIMAEIYKNGPVEGAFSVYSDFLLYKSGVYQHVTGEMMGGHAIRILGWGVENGTPYWLVANSWNTDWGDNGFFKILRGQDHCGIESEVVAGIPRTD"
)
POCKET_CONTACTS = [[110], [199], [219]]
PEPTIDE_CHAIN = "C"
ANTIBODY_FV = {"A": (1, 117), "B": (1, 111)}
ADCETRIS_REF = ("adcetris_ValCit_ref", "VCIT")


@dataclass(frozen=True)
class DesignRecord:
    rank: int
    sequence: str
    structure_name: str
    cif_path: Path
    iptm: float
    pae: float
    rmsd: float
    liability: str
    num_filters_passed: int


def run_cmd(cmd: list[str], *, cwd: Path | None = None, env: dict | None = None) -> None:
    print(f"\n>>> {' '.join(cmd)}")
    subprocess.run(cmd, cwd=cwd or REPO_ROOT, env=env, check=True)


def stage_boltzgen(num_designs: int, budget: int, skip: bool) -> None:
    if skip:
        print("[boltzgen] skipped")
        return
    run_cmd(
        [
            "boltzgen",
            "check",
            str(BOLTZGEN_SPEC),
        ]
    )
    run_cmd(
        [
            "boltzgen",
            "run",
            str(BOLTZGEN_SPEC),
            "--output",
            str(BOLTZGEN_OUTPUT),
            "--protocol",
            "peptide-anything",
            "--num_designs",
            str(num_designs),
            "--budget",
            str(budget),
        ]
    )


def _resolve_design_cif(designs_dir: Path, rank: int, file_name: str) -> Path:
    candidates = [
        designs_dir / file_name,
        designs_dir / f"rank{rank}_{file_name}",
        designs_dir / f"rank{rank:02d}_{file_name}",
    ]
    for path in candidates:
        if path.exists():
            return path
    matches = sorted(designs_dir.glob(f"*{file_name}"))
    if matches:
        return matches[0]
    return candidates[0]


def load_design_records(budget: int) -> list[DesignRecord]:
    metrics_path = BOLTZGEN_OUTPUT / f"final_ranked_designs/final_designs_metrics_{budget}.csv"
    if not metrics_path.exists():
        raise FileNotFoundError(f"Missing BoltzGen metrics: {metrics_path}")

    designs_dir = BOLTZGEN_OUTPUT / f"final_ranked_designs/final_{budget}_designs"
    records: list[DesignRecord] = []
    with metrics_path.open(newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            rank = int(float(row["final_rank"]))
            file_name = row["file_name"]
            src = _resolve_design_cif(designs_dir, rank, file_name)
            records.append(
                DesignRecord(
                    rank=rank,
                    sequence=row["designed_sequence"],
                    structure_name=file_name,
                    cif_path=src,
                    iptm=float(row["design_to_target_iptm"]),
                    pae=float(row["min_design_to_target_pae"]),
                    rmsd=float(row["filter_rmsd"]),
                    liability=row.get("liability_violations_summary", ""),
                    num_filters_passed=int(float(row.get("num_filters_passed", 0))),
                )
            )
    records.sort(key=lambda d: d.rank)
    return records


def stage_curate(budget: int) -> list[DesignRecord]:
    records = load_design_records(budget)
    structures_dir = RESULTS_ROOT / "boltzgen/structures"
    metrics_dir = RESULTS_ROOT / "boltzgen/metrics"
    structures_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    for old in structures_dir.glob("rank*.cif"):
        old.unlink()

    for rec in records:
        if not rec.cif_path.exists():
            raise FileNotFoundError(f"Missing structure for rank {rec.rank}: {rec.cif_path}")
        dest = structures_dir / f"rank{rec.rank}_{rec.structure_name}"
        shutil.copy2(rec.cif_path, dest)

    metrics_src = BOLTZGEN_OUTPUT / f"final_ranked_designs/final_designs_metrics_{budget}.csv"
    all_src = BOLTZGEN_OUTPUT / "final_ranked_designs/all_designs_metrics.csv"
    shutil.copy2(metrics_src, metrics_dir / metrics_src.name)
    if all_src.exists():
        shutil.copy2(all_src, metrics_dir / all_src.name)

    print(f"[curate] copied {len(records)} structures to {structures_dir}")
    return [
        DesignRecord(
            rank=rec.rank,
            sequence=rec.sequence,
            structure_name=rec.structure_name,
            cif_path=structures_dir / f"rank{rec.rank}_{rec.structure_name}",
            iptm=rec.iptm,
            pae=rec.pae,
            rmsd=rec.rmsd,
            liability=rec.liability,
            num_filters_passed=rec.num_filters_passed,
        )
        for rec in records
    ]


def _is_heavy(atom: gemmi.Atom) -> bool:
    return atom.element.name != "H"


def fc_contact_counts(cif_path: Path) -> tuple[int, int]:
    st = gemmi.read_structure(str(cif_path))
    model = st[0]
    chains = {chain.name: chain for chain in model}
    peptide_atoms = []
    for res in chains[PEPTIDE_CHAIN]:
        for atom in res:
            if _is_heavy(atom):
                pos = atom.pos
                peptide_atoms.append((float(pos.x), float(pos.y), float(pos.z)))

    cutoff_sq = 4.5 * 4.5
    fv_contacts = 0
    non_fv_contacts = 0
    for chain_id, (fv_start, fv_end) in ANTIBODY_FV.items():
        for res in chains[chain_id]:
            resseq = res.seqid.num
            for atom in res:
                if not _is_heavy(atom):
                    continue
                pos = atom.pos
                min_sq = math.inf
                for px, py, pz in peptide_atoms:
                    dx = px - pos.x
                    dy = py - pos.y
                    dz = pz - pos.z
                    min_sq = min(min_sq, dx * dx + dy * dy + dz * dz)
                if min_sq > cutoff_sq:
                    continue
                if fv_start <= resseq <= fv_end:
                    fv_contacts += 1
                else:
                    non_fv_contacts += 1
    return fv_contacts, non_fv_contacts


def stage_fc_filter(records: list[DesignRecord]) -> list[dict]:
    rows = []
    for rec in records:
        fv, non_fv = fc_contact_counts(rec.cif_path)
        passed = non_fv == 0
        rows.append(
            {
                "rank": rec.rank,
                "structure": rec.cif_path.name,
                "sequence": rec.sequence,
                "fv_contacts": fv,
                "non_fv_contacts": non_fv,
                "pass": passed,
            }
        )
        status = "PASS" if passed else "FAIL"
        print(f"[fc_filter] rank {rec.rank} {rec.sequence}: {status} (Fv={fv}, non-Fv={non_fv})")

    out = RESULTS_ROOT / "fc_filter_results.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"[fc_filter] wrote {out}")
    return rows


def stage_adflip(records: list[DesignRecord], skip: bool) -> list[dict]:
    out_csv = RESULTS_ROOT / "adflip/adflip_peptide_sequences.csv"
    if skip:
        print("[adflip] skipped")
        if out_csv.exists():
            with out_csv.open(newline="") as fh:
                return list(csv.DictReader(fh))
        return []

    inputs = [str(rec.cif_path) for rec in records]
    run_cmd(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/run_adflip_linker_peptides.py"),
            "--inputs",
            *inputs,
            "--out-csv",
            str(out_csv),
        ]
    )
    with out_csv.open(newline="") as fh:
        return list(csv.DictReader(fh))


def write_protease_yaml(peptide: str) -> Path:
    safe = peptide.replace("/", "_")
    yaml_path = PROTEASE_DIR / f"boltz_cathepsinB_{safe}.yaml"
    contacts = "\n".join(f"        - [A, {res}]" for group in POCKET_CONTACTS for res in group)
    yaml_path.write_text(
        f"""version: 1
sequences:
  - protein:
      id: A
      sequence: {CATHEPSIN_B_SEQUENCE}
      msa: empty
  - protein:
      id: B
      sequence: {peptide}
      msa: empty
constraints:
  - pocket:
      binder: B
      contacts:
{contacts}
      max_distance: 8.0
      force: true
"""
    )
    return yaml_path


def stage_boltz_protease(records: list[DesignRecord], skip: bool, boltz_bin: str) -> list[dict]:
    unique_sequences = sorted({rec.sequence for rec in records})
    rows: list[dict] = []
    if skip:
        print("[boltz_protease] skipped")
        metrics_path = RESULTS_ROOT / "protease/boltz_protease_metrics.csv"
        if metrics_path.exists():
            with metrics_path.open(newline="") as fh:
                return list(csv.DictReader(fh))
        return []

    PROTEASE_RUNS.mkdir(parents=True, exist_ok=True)
    for peptide in unique_sequences:
        yaml_path = write_protease_yaml(peptide)
        run_cmd(
            [
                boltz_bin,
                "predict",
                str(yaml_path),
                "--out_dir",
                str(PROTEASE_RUNS),
                "--model",
                "boltz2",
                "--use_msa_server",
                "--devices",
                "1",
                "--accelerator",
                "gpu",
            ]
        )

        stem = yaml_path.stem
        conf_path = (
            PROTEASE_RUNS
            / f"boltz_results_{stem}"
            / "predictions"
            / stem
            / f"confidence_{stem}_model_0.json"
        )
        if not conf_path.exists():
            candidates = list(PROTEASE_RUNS.rglob(f"confidence_{stem}_model_0.json"))
            if not candidates:
                raise FileNotFoundError(f"No Boltz confidence JSON for {peptide}")
            conf_path = candidates[0]

        with conf_path.open() as fh:
            conf = json.load(fh)
        cif_src = conf_path.parent / f"{stem}_model_0.cif"
        conf_dest = RESULTS_ROOT / "protease/confidence" / conf_path.name
        struct_dest = RESULTS_ROOT / "protease/structures" / cif_src.name
        conf_dest.parent.mkdir(parents=True, exist_ok=True)
        struct_dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(conf_path, conf_dest)
        if cif_src.exists():
            shutil.copy2(cif_src, struct_dest)

        rows.append(
            {
                "peptide": peptide,
                "confidence_score": round(conf["confidence_score"], 3),
                "ptm": round(conf["ptm"], 3),
                "iptm": round(conf["iptm"], 3),
                "complex_plddt": round(conf["complex_plddt"], 3),
            }
        )

    out = RESULTS_ROOT / "protease/boltz_protease_metrics.csv"
    with out.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"[boltz_protease] wrote {out}")
    return rows


def stage_peptide_properties(records: list[DesignRecord], adflip_rows: list[dict]) -> list[dict]:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    from peptide_property import peptide_properties  # noqa: E402

    sequences: list[str] = []
    sources: list[str] = []
    for rec in records:
        sequences.append(rec.sequence)
        sources.append(f"boltzgen_rank{rec.rank}")
    for row in adflip_rows:
        sequences.append(row["adflip_sequence"])
        sources.append(f"adflip_{row['structure'].replace('.cif', '')}")
    sequences.append(ADCETRIS_REF[1])
    sources.append(ADCETRIS_REF[0])

    rows = [peptide_properties(seq, src) for seq, src in zip(sequences, sources, strict=True)]
    out = RESULTS_ROOT / "peptide_properties.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"[peptide_properties] wrote {out}")
    return rows


def write_pipeline_summary(
    records: list[DesignRecord],
    fc_rows: list[dict],
    adflip_rows: list[dict],
    protease_rows: list[dict],
) -> None:
    adflip_by_structure = {row["structure"]: row for row in adflip_rows}
    protease_by_peptide = {row["peptide"]: row for row in protease_rows}
    fc_by_rank = {int(row["rank"]): row for row in fc_rows}

    out = RESULTS_ROOT / "pipeline_summary.csv"
    fieldnames = [
        "rank",
        "sequence",
        "structure",
        "iptm",
        "pae",
        "rmsd",
        "liability",
        "num_filters_passed",
        "fc_pass",
        "fv_contacts",
        "non_fv_contacts",
        "adflip_sequence",
        "adflip_recovery",
        "boltz_confidence",
        "boltz_ptm",
        "boltz_iptm",
        "boltz_plddt",
    ]
    rows = []
    for rec in records:
        struct_name = f"rank{rec.rank}_{rec.structure_name}"
        adflip = adflip_by_structure.get(struct_name, adflip_by_structure.get(rec.structure_name, {}))
        protease = protease_by_peptide.get(rec.sequence, {})
        fc = fc_by_rank.get(rec.rank, {})
        rows.append(
            {
                "rank": rec.rank,
                "sequence": rec.sequence,
                "structure": struct_name,
                "iptm": round(rec.iptm, 3),
                "pae": round(rec.pae, 2),
                "rmsd": round(rec.rmsd, 2),
                "liability": rec.liability,
                "num_filters_passed": rec.num_filters_passed,
                "fc_pass": fc.get("pass", ""),
                "fv_contacts": fc.get("fv_contacts", ""),
                "non_fv_contacts": fc.get("non_fv_contacts", ""),
                "adflip_sequence": adflip.get("adflip_sequence", ""),
                "adflip_recovery": adflip.get("recovery_overall", ""),
                "boltz_confidence": protease.get("confidence_score", ""),
                "boltz_ptm": protease.get("ptm", ""),
                "boltz_iptm": protease.get("iptm", ""),
                "boltz_plddt": protease.get("complex_plddt", ""),
            }
        )

    with out.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"[summary] wrote {out} ({len(rows)} designs)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-designs", type=int, default=50)
    parser.add_argument("--budget", type=int, default=10)
    parser.add_argument("--skip-boltzgen", action="store_true")
    parser.add_argument("--skip-adflip", action="store_true")
    parser.add_argument("--skip-boltz", action="store_true")
    parser.add_argument(
        "--boltz-bin",
        default="/home/anoroozi/miniconda3/envs/boltz312/bin/boltz",
        help="Path to boltz executable",
    )
    parser.add_argument(
        "--from-stage",
        choices=["boltzgen", "curate", "fc_filter", "adflip", "boltz_protease", "peptide_properties"],
        default="boltzgen",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    boltz_bin = args.boltz_bin
    if not Path(boltz_bin).exists():
        boltz_bin = shutil.which("boltz") or boltz_bin

    stages = ["boltzgen", "curate", "fc_filter", "adflip", "boltz_protease", "peptide_properties"]
    start_idx = stages.index(args.from_stage)

    records: list[DesignRecord] = []
    fc_rows: list[dict] = []
    adflip_rows: list[dict] = []
    protease_rows: list[dict] = []

    if start_idx <= stages.index("boltzgen"):
        stage_boltzgen(args.num_designs, args.budget, args.skip_boltzgen)
    if start_idx <= stages.index("curate"):
        records = stage_curate(args.budget)
    else:
        records = stage_curate(args.budget)

    if len(records) < args.budget:
        print(f"WARNING: expected {args.budget} designs, got {len(records)}")

    if start_idx <= stages.index("fc_filter"):
        fc_rows = stage_fc_filter(records)
    if start_idx <= stages.index("adflip"):
        adflip_rows = stage_adflip(records, args.skip_adflip)
    if start_idx <= stages.index("boltz_protease"):
        protease_rows = stage_boltz_protease(records, args.skip_boltz, boltz_bin)
    if start_idx <= stages.index("peptide_properties"):
        stage_peptide_properties(records, adflip_rows)

    write_pipeline_summary(records, fc_rows, adflip_rows, protease_rows)
    print(f"\nPipeline complete: {len(records)} ranked designs in {RESULTS_ROOT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
