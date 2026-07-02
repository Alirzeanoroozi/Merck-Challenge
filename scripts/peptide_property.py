from Bio.SeqUtils.ProtParam import ProteinAnalysis

def peptide_properties(seq):
    p = ProteinAnalysis(seq)
    return {
        "sequence": seq,
        "pI": round(p.isoelectric_point(), 2),
        "charge_pH_7_4": round(p.charge_at_pH(7.4), 2),
        "charge_pH_6_0": round(p.charge_at_pH(6.0), 2),
        "charge_pH_5_0": round(p.charge_at_pH(5.0), 2),
        "mw": round(p.molecular_weight(), 2),
        "aromaticity": round(p.aromaticity(), 3),
        "instability_index": round(p.instability_index(), 2),
        "gravy_hydrophobicity": round(p.gravy(), 3),
    }

print(peptide_properties("VCIT"))