#!/usr/bin/env python3
"""
Run ADFLIP all-atom inverse folding on linker peptides in final BoltzGen ADC structures.

Only the shortest protein chain (linker peptide) is re-sequenced; antibody Fv and payload
remain fixed as all-atom context. Uses ADFLIP's native corrupt/sampling loop with a
full-structure designable mask, updating peptide positions only.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ADFLIP_ROOT = Path(__file__).resolve().parents[2] / "ADFLIP"
sys.path.insert(0, str(ADFLIP_ROOT))
os.chdir(ADFLIP_ROOT)

from data import all_atom_parse as aap  # noqa: E402
from data.all_atom_parse import residue_tokens  # noqa: E402
from model.discrete_flow_aa import DiscreteFlow_AA  # noqa: E402
from model.zoidberg.zoidberg_GNN import Zoidberg_GNN  # noqa: E402
from data.residue_config import configure as configure_residues  # noqa: E402
from ema_pytorch import EMA  # noqa: E402


class Config:
    """Required for unpickling ADFLIP checkpoints."""

    def __init__(self, dictionary=None):
        if dictionary is None:
            return
        for key, value in dictionary.items():
            if isinstance(value, dict):
                value = Config(value)
            self.__dict__[key] = value


def interact_residue(data):
    pos = data.position
    is_p = data.is_protein
    idx = data.residue_index
    prot_pos = pos[is_p][:, None, :]
    others = {
        "non_protein": pos[~is_p][None, :, :],
        "ion": pos[data.is_ion][None, :, :],
        "nucleotide": pos[data.is_nucleotide][None, :, :],
        "molecule": pos[~is_p & ~data.is_ion & ~data.is_nucleotide][None, :, :],
    }
    for name, group_pos in others.items():
        dists = np.linalg.norm(prot_pos - group_pos, axis=-1)
        mask_atoms = np.any(dists < 5.0, axis=1)
        mask_t = torch.as_tensor(mask_atoms, dtype=torch.bool)
        idx_t = torch.as_tensor(idx[is_p], dtype=torch.long)
        unique_idx, inv_idx = torch.unique(idx_t, return_inverse=True)
        any_true = torch.zeros_like(unique_idx, dtype=torch.bool)
        any_true.scatter_reduce_(0, inv_idx, mask_t, reduce="amax")
        setattr(data, f"interact_{name}_res", any_true[inv_idx].numpy())
    return data


def build_denoiser(config, device: torch.device):
    cfg = config.zoidberg_denoiser
    return Zoidberg_GNN(
        hidden_dim=cfg.hidden_dim,
        encoder_hidden_dim=cfg.hidden_dim,
        num_blocks=cfg.num_layers,
        num_heads=cfg.num_heads,
        k=cfg.k_neighbors,
        num_positional_embeddings=cfg.num_positional_embeddings,
        num_rbf=cfg.num_rbf,
        augment_eps=cfg.augment_eps,
        backbone_diheral=cfg.backbone_diheral,
        dropout=cfg.dropout,
        update_atom=cfg.update_atom,
        num_decoder_blocks=cfg.num_decoder_blocks,
        num_tfmr_heads=cfg.num_tfmr_heads,
        num_tfmr_layers=cfg.num_tfmr_layers,
        number_ligand_atom=cfg.number_ligand_atom,
        mpnn_cutoff=cfg.mpnn_cutoff,
        output_dim=cfg.output_dim,
    ).to(device)


def load_flow_model(ckpt_path: str, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    config = ckpt["config"]
    configure_residues(
        include_nonstd_amino_acids=getattr(config.data, "include_nonstd_amino_acids", True)
    )
    denoiser = build_denoiser(config, device)
    flow = DiscreteFlow_AA(
        config,
        denoiser,
        min_t=0.0,
        sidechain_packing=False,
        sample_save_path="results/new_samples/",
    )
    flow.load_state_dict(ckpt["model"])
    ema_flow = EMA(
        flow,
        beta=config.training.ema_beta,
        update_every=config.training.ema_update_every,
    )
    ema_flow.load_state_dict(ckpt["ema"])
    return ema_flow.to(device), config


def peptide_internal_chain_id(struct_data) -> int:
    centers = struct_data.is_center & struct_data.is_protein
    chain_lengths: dict[int, int] = {}
    for i, is_c in enumerate(centers):
        if is_c:
            cid = int(struct_data.chain_id[i])
            chain_lengths[cid] = chain_lengths.get(cid, 0) + 1
    return min(chain_lengths, key=chain_lengths.get)


def full_designable_mask(data: dict) -> torch.Tensor:
    mask = data["is_center"].bool() & data["is_protein"].bool()
    if "backbone_mask" in data:
        mask = mask & data["backbone_mask"].bool()
    return mask


def peptide_designable_mask(data: dict, peptide_chain_id: int) -> torch.Tensor:
    return full_designable_mask(data) & (data["chain_id"] == peptide_chain_id)


def adaptive_sample_peptide_only(
    flow_wrapper,
    data: dict,
    peptide_chain_id: int,
    num_step: int = 8,
    threshold: float = 0.9,
    temp: float = 0.1,
    noise: float = 1.0,
    argmax_final: bool = True,
):
    """ADFLIP adaptive sampling; only peptide-chain positions are masked/updated."""
    flow_model = flow_wrapper.model
    device = next(flow_model.parameters()).device

    all_designable = full_designable_mask(data)
    peptide_designable = peptide_designable_mask(data, peptide_chain_id)
    peptide_idx = torch.where(peptide_designable[all_designable])[0]
    if peptide_idx.numel() == 0:
        raise ValueError("No designable peptide residues found")

    true_all = data["residue_token"][all_designable]
    true_peptide = data["residue_token"][peptide_designable]

    t = 0.0
    sample_times = 0
    samples = true_all.clone().unsqueeze(0)
    samples[0, peptide_idx] = residue_tokens["<MASK>"]
    bsz, tlen = samples.size()
    plen = peptide_idx.numel()

    while t <= 1.0:
        _, noisy_data = flow_wrapper.corrupt_data_by_sample(data, t, samples)
        logits, _ = flow_model(noisy_data, torch.tensor([[t]], device=device))
        if logits.dim() == 2:
            pep_logits = logits[peptide_idx, :].unsqueeze(0)
        else:
            pep_logits = logits[:, peptide_idx, :]

        if round(t, 3) >= 1.0 or sample_times >= num_step:
            if argmax_final:
                pep_samples = pep_logits.argmax(dim=-1)
                mask_pos = samples[0, peptide_idx] == residue_tokens["<MASK>"]
                samples[0, peptide_idx[mask_pos]] = pep_samples[0, mask_pos]
            return samples[0, peptide_idx], true_peptide

        pt_x1_probs = F.softmax(pep_logits / temp, dim=-1)
        conserve_mask = (pt_x1_probs.max(dim=-1)[0] > threshold)
        conserve_sample = pt_x1_probs.argmax(dim=-1)
        next_t = (conserve_mask.sum() / plen).item()
        dt = max(next_t - t, 1e-3)

        pep_samples = samples[0, peptide_idx].unsqueeze(0)
        sample_is_mask = (pep_samples == residue_tokens["<MASK>"]).unsqueeze(-1).float()
        step_probs = dt * pt_x1_probs * ((1 + noise * t) / max(1 - t, 1e-3))
        step_probs = step_probs * sample_is_mask

        mask_onehot = F.one_hot(
            torch.tensor(residue_tokens["<MASK>"]),
            num_classes=pep_logits.size(-1),
        ).view(1, 1, -1).to(device)
        step_probs += dt * (1 - sample_is_mask) * mask_onehot * noise
        step_probs = torch.clamp(step_probs, min=0.0, max=1.0)
        step_probs[
            torch.arange(1, device=device).repeat_interleave(plen),
            torch.arange(plen, device=device),
            pep_samples.flatten(),
        ] = 1.0 - torch.sum(step_probs, dim=-1).flatten()
        step_probs = torch.clamp(step_probs, min=0.0, max=1.0)

        no_mask_prob = step_probs.clone()
        no_mask_prob[0, :, residue_tokens["<MASK>"]] = 0
        if (no_mask_prob.sum(dim=-1) <= 0).any():
            bad = no_mask_prob.sum(dim=-1) != 1
            no_mask_prob[bad] = pt_x1_probs[bad].to(no_mask_prob.dtype)

        pep_samples = torch.multinomial(
            no_mask_prob.view(-1, pep_logits.size(-1)), num_samples=1
        ).view(1, plen)
        pep_samples = pep_samples * ~conserve_mask + conserve_sample * conserve_mask
        pep_samples[~conserve_mask] = residue_tokens["<MASK>"]

        samples[0, peptide_idx] = pep_samples[0]
        t += dt
        sample_times += 1

    return samples[0, peptide_idx], true_peptide


def struct_to_tensors(struct_data, device: torch.device) -> dict:
    tensor_data = {}
    for key, val in struct_data.__dict__.items():
        if isinstance(val, np.ndarray):
            tensor_data[key] = torch.from_numpy(val).to(device)
        else:
            tensor_data[key] = torch.tensor([val], device=device)
    tensor_data["batch_index"] = torch.zeros_like(tensor_data["residue_index"])
    for k, v in tensor_data.items():
        if v.dtype == torch.float64:
            tensor_data[k] = v.float()
    return tensor_data


def run_adflip_on_cif(
    cif_path: str,
    ckpt: str,
    device: torch.device,
    steps: int = 8,
    threshold: float = 0.9,
) -> dict:
    ema_flow, _ = load_flow_model(ckpt, device)
    struct_data = aap.parse_mmcif_to_structure_data(cif_path)
    peptide_id = peptide_internal_chain_id(struct_data)
    struct_data = interact_residue(struct_data)
    data = struct_to_tensors(struct_data, device)

    peptide_mask = peptide_designable_mask(data, peptide_id)
    true_peptide = data["residue_token"][peptide_mask]
    native_seq = "".join(
        aap.restype_3to1[aap.index_to_token[int(i)]] for i in true_peptide.cpu().numpy()
    )

    samples, true_tokens = adaptive_sample_peptide_only(
        ema_flow.ema_model,
        data,
        peptide_id,
        num_step=steps,
        threshold=threshold,
    )
    gen_seq = "".join(
        aap.restype_3to1[aap.index_to_token[int(i)]] for i in samples.cpu().numpy()
    )
    rr = (samples == true_tokens).float().mean().item()

    return {
        "structure": str(Path(cif_path).name),
        "native_sequence": native_seq,
        "adflip_sequence": gen_seq,
        "recovery_overall": f"{rr:.4f}",
        "num_peptide_residues": str(int(peptide_mask.sum().item())),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument(
        "--ckpt",
        default=str(ADFLIP_ROOT / "results/weights/ADFLIP_v1.pt"),
    )
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--threshold", type=float, default=0.9)
    parser.add_argument("--out-csv", required=True)
    args = parser.parse_args()

    device = torch.device(args.device)
    rows = []
    for cif in args.inputs:
        print(f"Running ADFLIP on {cif} ...")
        row = run_adflip_on_cif(cif, args.ckpt, device, steps=args.steps, threshold=args.threshold)
        rows.append(row)
        print(
            f"  native={row['native_sequence']}  adflip={row['adflip_sequence']}  "
            f"recovery={row['recovery_overall']}"
        )

    out = Path(args.out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
