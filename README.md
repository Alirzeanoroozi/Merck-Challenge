# Merck Challenge 3: BoltzGen-ADC

**Repository:** [github.com/Alirzeanoroozi/Merck-Challenge](https://github.com/Alirzeanoroozi/Merck-Challenge)

Structure-first computational pipeline for designing protease-cleavable peptide linkers between arbitrary antibodies and small-molecule payloads, using **BoltzGen**, **Boltz**, and **ADFLIP**.

## Challenge

Design a novel ADC linker chemistry with *in silico* proof points. See [manuscripts/main.tex](manuscripts/main.tex) for the full write-up.

## Prerequisites

Clone and install these repositories **alongside** this project (sibling directories recommended):

| Tool | Purpose | Install |
|------|---------|---------|
| [BoltzGen](https://github.com/HannesStark/boltzgen) | Generative linker peptide design | `pip install boltzgen` or clone + install |
| [Boltz](https://github.com/jwohlwend/boltz) | Structure prediction (protease validation) | `pip install boltz` |
| [ADFLIP](https://github.com/kyi2/ADFLIP) | All-atom inverse folding on final structures | clone + `pip install -r requirements.txt` |

Expected layout:

```
Github/
├── Merck/              # this repo
├── boltzgen/           # or pip-installed
├── boltz/              # or pip-installed
└── ADFLIP/             # clone required; place ADFLIP_v1.pt in results/weights/
```

**GPU** recommended for BoltzGen design. ADFLIP requires `pyg-lib` matching your PyTorch build:

```bash
pip install pyg-lib -f https://data.pyg.org/whl/torch-2.12.0+cu130.html
```

See [scripts/requirements-adflip.txt](scripts/requirements-adflip.txt) for ADFLIP runner dependencies.

## Quick start

Run the full pipeline (BoltzGen → curation → Fc filter → ADFLIP → Boltz protease validation → peptide properties):

```bash
# From Merck/ directory; requires GPU and sibling ADFLIP clone
python main.py --num-designs 50 --budget 10
```

Resume from a later stage (e.g., after BoltzGen finishes):

```bash
python main.py --skip-boltzgen --from-stage curate --budget 10
```

### Manual steps (individual tools)

#### 1. BoltzGen — design linker peptides

```bash
# From Merck/ directory; YAML spec is in adc_brentuximab_linker_boltzgen_results/
boltzgen check adc_brentuximab_linker_boltzgen_results/brentuximab_linker.yaml
boltzgen run adc_brentuximab_linker_boltzgen_results/brentuximab_linker.yaml \
  --output adc_brentuximab_linker_boltzgen_results \
  --protocol peptide-anything \
  --num_designs 10 \
  --budget 2
```

### 2. Fc filter — check linker does not contact constant region

```bash
python scripts/check_peptide_non_fv_binding.py \
  --cif results/boltzgen/structures/rank1_brentuximab_linker_1.cif \
  --peptide-chain C \
  --antibody-chain A:1-117 \
  --antibody-chain B:1-111
```

Pass = zero non-Fv contacts at 4.5 Å.

### 3. ADFLIP — inverse fold peptides in final structures

```bash
cd ../ADFLIP
PYTHONPATH=$PWD:$PYTHONPATH python ../Merck/scripts/run_adflip_linker_peptides.py \
  --inputs ../Merck/results/boltzgen/structures/rank1_brentuximab_linker_1.cif \
           ../Merck/results/boltzgen/structures/rank2_brentuximab_linker_0.cif \
  --out-csv ../Merck/results/adflip/adflip_peptide_sequences.csv
```

### 4. Boltz — validate peptide–cathepsin B complexes

```bash
boltz predict protease/boltz_cathepsinB_MLEEE.yaml --out_dir protease/boltz_runs
boltz predict protease/boltz_cathepsinB_AAA.yaml --out_dir protease/boltz_runs
```

### 5. Peptide physicochemical properties

```bash
python scripts/peptide_property.py --out-csv results/peptide_properties.csv
```

## Results

Curated outputs are in [`results/`](results/):

```
results/
├── peptide_properties.csv          # GRAVY, pI, charge, instability index
├── boltzgen/
│   ├── structures/                 # Final ranked conjugate mmCIF files
│   └── metrics/                    # BoltzGen filtering metrics (CSV)
├── adflip/
│   └── adflip_peptide_sequences.csv
└── protease/
    ├── structures/                 # Boltz-predicted cathepsin B + peptide CIFs
    ├── confidence/                 # Per-model confidence JSON
    └── boltz_protease_metrics.csv
```

Raw run artifacts remain in `adc_brentuximab_linker_boltzgen_results/` and `protease/boltz_runs/`.

## Scripts

| Script | Description |
|--------|-------------|
| `main.py` | End-to-end pipeline orchestrator |
| `scripts/check_peptide_non_fv_binding.py` | Fc / non-Fv contact filter |
| `scripts/run_adflip_linker_peptides.py` | ADFLIP inverse folding on linker peptides |
| `scripts/peptide_property.py` | Physicochemical property table (BioPython) |

## Manuscript

LaTeX source: [manuscripts/main.tex](manuscripts/main.tex)

## Challenge background

Antibody-drug conjugates (ADCs) combine monoclonal antibodies with potent payloads. The **linker** governs plasma stability, pharmacokinetics, and conditional payload release. Peptide-based cleavable triggers (e.g., Val–Cit in Adcetris) are the clinical standard for lysosomal release.

**Objectives:** circulation stability, tumor-specific release, Fc preservation, tunable cleavage, aqueous solubility, and broad payload compatibility.
