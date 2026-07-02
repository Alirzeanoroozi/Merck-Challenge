# Results

Curated *in silico* outputs for the brentuximab–MMAE exemplar. Raw BoltzGen run logs and intermediate structures are in `../adc_brentuximab_linker_boltzgen_results/`.

## Layout

| Path | Contents |
|------|----------|
| `peptide_properties.csv` | Physicochemical properties (GRAVY, pI, charge at pH 5–7.4, instability index) |
| `boltzgen/structures/` | Final ranked Fv–linker–payload conjugate mmCIF files |
| `boltzgen/metrics/` | BoltzGen design and filtering metrics |
| `adflip/adflip_peptide_sequences.csv` | ADFLIP inverse-folded sequences vs BoltzGen native |
| `protease/structures/` | Boltz-predicted cathepsin B + peptide complexes (model 0) |
| `protease/confidence/` | Boltz confidence JSON per complex |
| `protease/boltz_protease_metrics.csv` | Summary ptm / iptm / pLDDT table |

## Top designs

| Rank | BoltzGen | ADFLIP | Fc filter |
|------|----------|--------|-----------|
| 1 | AAA | GGG | pass |
| 2 | MLEEE | EPAEE | pass |

Regenerate peptide properties:

```bash
python scripts/peptide_property.py --out-csv results/peptide_properties.csv
```
