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

## Top designs (budget 10)

| Rank | BoltzGen | ADFLIP | Fc filter | Boltz conf. |
|------|----------|--------|-----------|-------------|
| 1 | MR | GG | pass | 0.667 |
| 2 | MHH | SDD | pass | 0.703 |
| 3 | MSPPA | LAPLL | pass | 0.686 |
| 4 | GSPP | GGPP | pass | 0.694 |
| 5 | MSPPT | MGPDD | pass | 0.676 |
| 6 | MSPIIV | GGPHHH | pass | 0.742 |
| 7 | MGPLS | GPPEV | pass | 0.697 |
| 8 | MRPE | GLPP | pass | 0.758 |
| 9 | ASPTFS | PPPPPF | pass | 0.744 |
| 10 | GSKAP | GGPPP | pass | 0.724 |

Full merged metrics: `pipeline_summary.csv`

Regenerate peptide properties:

```bash
python scripts/peptide_property.py --out-csv results/peptide_properties.csv
```
