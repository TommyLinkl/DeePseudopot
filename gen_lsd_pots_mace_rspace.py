#!/usr/bin/env python3
"""
gen_lsd_pots_mace_rspace.py
===========================

Real-space generator of the local-structure-dependent (LSD) potential correction
Delta v^loc(r, R) for every atom of a *nanocrystal*, using the MACE-descriptor LSD
nets that were trained DIRECTLY in real space (``init_LSD_train_space = rspace``,
see iodide/gen_lsd_dataset_rspace.py). Each net maps [descriptor N_alpha, r] ->
Delta v_alpha(r) and already carries a decayGaussian envelope in r, so its output
is the finished real-space correction: NO Fourier transform is applied here.

This is the real-space sibling of gen_lsd_pots_mace.py (the q-space version, which
evaluates NN([N, q]) and then FT's to r). Contract with the downstream code
(FilterBSE filter_mpi/init.c::read_LSD_pots):

    LSD/pot_LSD_<sym><idx>.dat   columns: r[Bohr]   Delta v(r)   (whitespace)

A file is written for EVERY atom, in the exact conf.par order (idx = jatom), because
Filter opens ``LSD/pot_LSD_<atyp><jatom>.dat`` for jatom = 0..natoms-1 and reads the
r grid + values, deriving dr from the first two rows. Surface atoms get an all-zero
file, i.e. the plain cubic pseudopotential (Delta v = 0).

Three things this real-space path gets right:

  1. Non-periodic descriptors. NC atoms are embedded with pbc=False, so MACE sees
     the real (open) environment. Deep-interior atoms reproduce the bulk periodic
     descriptor (the descriptor is local / receptive-field-converged); near-surface
     atoms do not.

  2. Reference subtraction is baked into the checkpoint. The trained net computes
     Delta v = NN([N, r]) - NN([N_ref, r]) inside forward(), and for these rspace
     checkpoints N_ref (the bulk cubic descriptor), gaussian_std, and the input
     standardization buffers in_mean/in_std are all SAVED in the .pth. So -- unlike
     the q-space script -- we do NOT reconstruct a cubic reference cell here; we
     just load the checkpoint and feed [N, r]. (Verified: feeding N == N_ref yields
     Delta v(r) == 0 exactly.)

  3. Surface exemption. The bulk-trained model is only valid where the NC
     descriptor matches a bulk environment, i.e. the interior. Surface atoms are
     given Delta v = 0 (the cubic pseudopotential). Use --no-surface-exempt to
     override.

Usage
-----
    python DeePseudopot/gen_lsd_pots_mace_rspace.py iodide/r_7x7x7/conf.par \
        --models iodide/results_lsd_train_mace_r/LSD --outdir iodide/r_7x7x7/LSD

    # pin a specific training epoch, tune surface depth / r grid
    python DeePseudopot/gen_lsd_pots_mace_rspace.py conf.par --models DIR --epoch 10000 \
        --coord-frac 0.95 --rmax 120 --nr 4096 --outdir LSD
"""
import os
import re
import sys
import glob
import argparse

import numpy as np
import torch
torch.set_default_dtype(torch.float64)

# allow running from anywhere: make the package importable
_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
for p in (_HERE, _REPO):
    if p not in sys.path:
        sys.path.insert(0, p)

from utils.constants import AUTOAA
from utils.nn_models import Net_celu_HeInit_decayGaussian_LSD
from utils.mace_descriptors import compute_mace_descriptors, load_mace_model
from utils.compute_nanocrystal_descriptors import read_conf_par, compute_surface_mask


def zero_monopole(rGrid, dv, r0=2.5, w=0.6):
    """Remove the long-range q=0 'monopole' of an LSD correction Delta v(r) while
    preserving its sharp near-core (bonding) feature, then project the residual
    monopole to EXACTLY zero.

    Why: band-structure fitting does not constrain v(q=0) (the G=0 component only
    shifts all periodic eigenvalues by a constant), so the per-atom q=0 content of
    Delta v = v(distorted) - v(cubic) is fit gauge-freedom, not physics. In a finite
    nanocrystal that ungauged monopole becomes a large, random per-atom on-site DC
    offset (Anderson-like disorder) that fills the gap. For these rspace nets the
    monopole is carried almost entirely by a smooth slowly-decaying tail beyond
    ~2 Bohr (>98% of INT Delta v * 4 pi r^2 dr), NOT by the sharp r<1.5 Bohr signal.

    (1) erfc window  W(r) = 1/2 erfc((r-r0)/w):  ~1 for r << r0 (core kept),
        -> 0 for r >> r0 (gauge tail removed). r0 ~ core/tail boundary [Bohr].
    (2) subtract a W-shaped bump carrying the residual integral so that
        INT Delta v * 4 pi r^2 dr == 0 exactly (strictly traceless correction).

    Pure function of Delta v(r) on its own grid -> identical whether applied here or
    to an already-written pot_LSD_*.dat. Returns (dv_fixed, q0_before, q0_after)."""
    r = rGrid.view(-1)
    dvv = dv.view(-1)
    w4 = 4.0 * np.pi * r * r
    q0_before = torch.trapezoid(dvv * w4, r)
    W = 0.5 * torch.erfc((r - r0) / w)
    dv_win = dvv * W
    Qw = torch.trapezoid(W * w4, r)
    dv_fixed = dv_win - (torch.trapezoid(dv_win * w4, r) / Qw) * W
    q0_after = torch.trapezoid(dv_fixed * w4, r)
    return dv_fixed.view(-1, 1), float(q0_before), float(q0_after)


def coordination_surface_mask(positions, symbols, r_cut, frac=0.95):
    """Shape-agnostic surface detector: an atom is 'interior' iff its neighbour
    count within r_cut (Bohr) is >= frac * bulk coordination *for its own element*,
    where that bulk coordination is the 95th percentile of counts among atoms of
    the same element (the interior value for that sublattice).

    Per-element is essential for multi-species crystals: in CsPbX3 the bulk
    coordination within a given r_cut differs by site (e.g. within 2 x r_max the
    cubic values are Cs~154, I~150, Pb~144). A single global threshold is set by the
    highest-coordinated species (Cs) and then flags EVERY I and Pb as surface --
    the exact failure mode that leaves only Cs 'interior'.

    r_cut should be the descriptor's true receptive field (num message-passing
    layers x r_max), NOT a single cutoff: the MACE invariant at an atom depends on
    its full multi-hop environment, so an atom is transferable only when that whole
    ball is intact. An atom is exempted (surface) when part of it is missing."""
    pos = np.asarray(positions, dtype=float)
    syms = np.asarray(symbols)
    n = pos.shape[0]
    try:
        from scipy.spatial import cKDTree
        tree = cKDTree(pos)
        counts = tree.query_ball_point(pos, r=r_cut, return_length=True) - 1   # exclude self
    except Exception:
        counts = np.empty(n, dtype=int)
        for i in range(n):                      # O(N^2) fallback, chunk-free
            counts[i] = int((np.linalg.norm(pos - pos[i], axis=1) <= r_cut).sum()) - 1
    surf = np.zeros(n, dtype=bool)
    for el in np.unique(syms):
        m = syms == el
        bulk_coord = np.percentile(counts[m], 95)       # bulk value for THIS element
        surf[m] = counts[m] < frac * bulk_coord
    return surf


# ---------------------------------------------------------------------------
# Model loading (architecture + buffers inferred from the checkpoint)
# ---------------------------------------------------------------------------

def load_lsd_model(ckpt_path):
    """Build a Net_celu_HeInit_decayGaussian_LSD whose layer widths and gaussian_std
    are inferred from the saved state_dict, then load ALL weights and buffers. For
    these real-space checkpoints N_ref / in_mean / in_std are present in the .pth,
    so the loaded model is inference-ready (no reference reconstruction needed).
    N_ref is registered as a None buffer, so it is assigned before load_state_dict."""
    sd = torch.load(ckpt_path, map_location="cpu")
    ws, i = [], 0
    while f"neural_network.hidden_l.{i}.weight" in sd:
        ws.append(sd[f"neural_network.hidden_l.{i}.weight"])
        i += 1
    if not ws:
        raise ValueError(f"{ckpt_path}: no 'neural_network.hidden_l.*.weight' found "
                         "-- is this a Net_celu_HeInit_decayGaussian_LSD checkpoint?")
    layers = [int(ws[0].shape[1])] + [int(w.shape[0]) for w in ws]   # [n_descr+1, ..., 1]
    gstd = float(sd["gaussian_std"]) if "gaussian_std" in sd else 1.0
    model = Net_celu_HeInit_decayGaussian_LSD(layers, gaussian_std=gstd)
    if sd.get("N_ref", None) is not None:
        model.N_ref = sd["N_ref"].detach().clone()            # fill the None buffer
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if model.N_ref is None:
        raise ValueError(f"{ckpt_path}: no N_ref buffer -- this checkpoint was not "
                         "saved with its reference descriptor; use the q-space "
                         "generator or retrain with rspace N_ref saved.")
    model.eval()
    return model, layers[0] - 1                               # (model, n_descr)


def find_ckpt(models_dir, el, epoch=None):
    """Locate the LSD checkpoint for element `el`. Prefers the real-space training
    naming initLSD_<el>_epoch_<N>_<el>_PPmodel.pth (largest N, or the pinned
    --epoch); falls back to the q-space names."""
    files = glob.glob(os.path.join(models_dir, f"*LSD_{el}_epoch_*_{el}_PPmodel.pth"))
    if files:
        epn = lambda p: int(re.search(rf"epoch_(\d+)_{re.escape(el)}_PPmodel", os.path.basename(p)).group(1))
        if epoch is not None:
            for p in files:
                if epn(p) == epoch:
                    return p
            raise FileNotFoundError(
                f"No epoch {epoch} checkpoint for '{el}' in {models_dir} "
                f"(have epochs {sorted(epn(p) for p in files)[-5:]} ...)")
        return max(files, key=epn)
    for name in (f"final_{el}_LSDmodel.pth", f"{el}_LSDmodel.pth", f"init_{el}_LSDmodel.pth"):
        p = os.path.join(models_dir, name)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(
        f"No LSD checkpoint for element '{el}' in {models_dir} "
        f"(looked for *LSD_{el}_epoch_*_{el}_PPmodel.pth and the q-space names)")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("conf", help="nanocrystal geometry: conf.par (N_atoms; then 'Sym x y z' in Bohr)")
    ap.add_argument("--models", default=os.path.join(_REPO, "iodide/results_lsd_train_mace_r/LSD"),
                    help="dir with the real-space LSD checkpoints (default: iodide/results_lsd_train_mace_r/LSD)")
    ap.add_argument("--epoch", type=int, default=None,
                    help="pin a training epoch (default: largest available)")
    ap.add_argument("--mace-model", default="medium", help="MACE-MP-0 size (default: medium)")
    ap.add_argument("--surface-method", choices=["coordination", "bbox"], default="coordination",
                    help="how to find surface atoms: 'coordination' (shape-agnostic, default) "
                         "or 'bbox' (bounding-box extrema; cuboidal NCs only)")
    ap.add_argument("--surface-threshold", type=float, default=None,
                    help="bbox method: exempt atoms within this many Bohr of the bounding box "
                         "(default: one MACE cutoff radius)")
    ap.add_argument("--coord-rcut", type=float, default=None,
                    help="coordination method: neighbour radius in Bohr (default: the MACE receptive "
                         "field = --rf-hops x r_max)")
    ap.add_argument("--rf-hops", type=int, default=2,
                    help="MACE message-passing layers = multiples of r_max that make up the receptive "
                         "field, used for the default coordination r_cut (MACE-MP-0 medium: 2)")
    ap.add_argument("--coord-frac", type=float, default=0.95,
                    help="coordination method: interior if neighbour count >= frac*bulk (default 0.95)")
    ap.add_argument("--no-surface-exempt", action="store_true",
                    help="apply the correction to ALL atoms (no surface exemption)")
    ap.add_argument("--zero-monopole", action="store_true",
                    help="remove the un-gauged q=0 monopole of each interior Delta v(r) "
                         "(kills the long-range DC tail that becomes on-site disorder in the NC; "
                         "keeps the sharp near-core signal). See zero_monopole().")
    ap.add_argument("--mono-r0", type=float, default=2.5,
                    help="--zero-monopole: erfc window centre [Bohr], the core/tail boundary (default 2.5)")
    ap.add_argument("--mono-w", type=float, default=0.6,
                    help="--zero-monopole: erfc window width [Bohr] (default 0.6)")
    ap.add_argument("--rmax", type=float, default=120.0, help="real-space grid max r [Bohr] (default 120)")
    ap.add_argument("--nr", type=int, default=4096, help="number of r grid points (default 4096)")
    ap.add_argument("--outdir", default="LSD")
    ap.add_argument("--plot", action="store_true", help="also write a per-atom PDF (slow for big NCs)")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    symbols, positions = read_conf_par(args.conf)     # positions in Bohr
    n_atoms = len(symbols)
    elems = sorted(set(symbols))
    print(f"Read {n_atoms} atoms from '{args.conf}'  (elements {elems})")

    # --- load per-element real-space LSD nets (N_ref/in_mean/in_std baked in) ----
    models, n_descr = {}, None
    for el in elems:
        ckpt = find_ckpt(args.models, el, epoch=args.epoch)
        models[el], nd = load_lsd_model(ckpt)
        n_descr = nd if n_descr is None else n_descr
        print(f"  loaded rspace LSD net for {el}: n_descr={nd}, gaussian_std="
              f"{float(models[el].gaussian_std):.3g}  <- {os.path.basename(ckpt)}")

    # --- MACE descriptors for the nanocrystal (non-periodic) ---------------------
    from ase import Atoms
    nc = Atoms(symbols=symbols, positions=positions * AUTOAA, pbc=False)
    print("Computing MACE descriptors for the nanocrystal (pbc=False) ...")
    desc = torch.as_tensor(compute_mace_descriptors(nc, model=args.mace_model))   # [n_atoms, D]
    if desc.shape[1] != n_descr:
        raise ValueError(f"MACE descriptor width {desc.shape[1]} != net input width {n_descr}")

    # --- surface exemption -------------------------------------------------------
    # MACE receptive field (Bohr): num message-passing layers x r_max. This is the
    # scale over which the bulk-trained descriptor must be intact for the correction
    # to be valid -- NOT a single r_max cutoff (the invariant is multi-hop).
    r_max_bohr = float(getattr(load_mace_model(model=args.mace_model), "r_max", 6.0)) / AUTOAA
    rf_bohr = args.rf_hops * r_max_bohr
    if args.no_surface_exempt:
        surf = np.zeros(n_atoms, dtype=bool)
        print("  surface exemption: OFF (correcting all atoms)")
    elif args.surface_method == "bbox":
        thr = args.surface_threshold if args.surface_threshold is not None else rf_bohr
        surf = compute_surface_mask(positions, threshold=thr)
        print(f"  surface exemption: bbox, threshold={thr:.2f} Bohr -> "
              f"{int(surf.sum())}/{n_atoms} exempted (Delta v = 0)")
    else:
        rc = args.coord_rcut if args.coord_rcut is not None else rf_bohr
        surf = coordination_surface_mask(positions, symbols, r_cut=rc, frac=args.coord_frac)
        n_ex = int(surf.sum())
        print(f"  surface exemption: coordination (per-element), r_cut={rc:.2f} Bohr "
              f"(= {args.rf_hops} x r_max), frac={args.coord_frac} -> "
              f"{n_ex}/{n_atoms} exempted (Delta v = 0), {n_atoms - n_ex} interior")

    # --- per-atom Delta v(r) -----------------------------------------------------
    rGrid = torch.linspace(0.0, args.rmax, args.nr).view(-1, 1)
    manifest = []
    if args.zero_monopole:
        print(f"  zero-monopole: ON (erfc r0={args.mono_r0} Bohr, w={args.mono_w} Bohr) "
              f"-> each interior Delta v(r) made strictly traceless")
    print(f"Writing per-atom real-space LSD potentials to '{args.outdir}/' ...")
    for a, sym in enumerate(symbols):
        q0b = q0a = 0.0
        if surf[a]:
            rSpacePot = torch.zeros_like(rGrid)
        else:
            N = desc[a:a+1].repeat(args.nr, 1)                 # [nr, D]
            x = torch.cat([N, rGrid], dim=1)                   # [nr, D+1] with r as last col
            with torch.no_grad():
                rSpacePot = models[sym](x)                     # [nr, 1] = Delta v(r), envelope applied
            if args.zero_monopole:
                rSpacePot, q0b, q0a = zero_monopole(rGrid, rSpacePot,
                                                    r0=args.mono_r0, w=args.mono_w)
        potr = torch.cat((rGrid, rSpacePot), dim=1).detach().numpy()
        np.savetxt(f"{args.outdir}/pot_LSD_{sym}{a}.dat", potr, delimiter='  ', fmt='%e')
        manifest.append((a, sym, int(surf[a]), float(rSpacePot.abs().max()), q0b, q0a))

        if args.plot:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(5, 4))
            ax.plot(potr[:, 0], potr[:, 1], lw=2, label=f"{sym}{a}{' (surf)' if surf[a] else ''}")
            ax.set_xlim(0, 12); ax.set_xlabel("r [Bohr]"); ax.set_ylabel(r"$\Delta v^{loc}(r)$ [a.u.]")
            ax.legend(frameon=False); fig.tight_layout()
            fig.savefig(f"{args.outdir}/pot_LSD_{sym}{a}.pdf"); plt.close(fig)

    # manifest: one line per atom -> easy to see which atoms were corrected.
    # cols 0-3 unchanged (idx symbol surface max|dv|); q0_before/q0_after appended
    # (both 0 when --zero-monopole is off) so analysis scripts keep reading cols 0-3.
    with open(f"{args.outdir}/lsd_manifest.dat", "w") as fh:
        fh.write("# idx  symbol  surface(1=exempt)  max|Delta v(r)|  q0_before  q0_after\n")
        for a, sym, s, mx, q0b, q0a in manifest:
            fh.write(f"{a:6d}  {sym:3s}  {s:d}  {mx:.6e}  {q0b:.6e}  {q0a:.6e}\n")
    n_corr = sum(1 for m in manifest if m[2] == 0)
    print(f"Done. Corrected {n_corr}/{n_atoms} (interior) atoms; "
          f"wrote {n_atoms} pot_LSD_*.dat files + lsd_manifest.dat to '{args.outdir}/'.")
    if args.zero_monopole:
        q0b = np.array([m[4] for m in manifest if m[2] == 0])
        q0a = np.array([m[5] for m in manifest if m[2] == 0])
        print(f"  monopole q0 over interior atoms: before |mean|={np.abs(q0b.mean()):.1f} "
              f"std={q0b.std():.1f} (net {q0b.sum():.0f})  ->  after std={q0a.std():.2e} "
              f"(net {q0a.sum():.2e})  [Ha*Bohr^3]")


if __name__ == "__main__":
    main()
