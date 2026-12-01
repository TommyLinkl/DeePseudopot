#!/usr/bin/env python3
"""
predict_bandstructures.py
=========================

Evaluation-only driver: predict the (distorted) band structures of a set of
periodic systems using a *trained* base pseudopotential (init_PPmodel.pth) plus
the real-space-trained LSD environment correction nets, WITHOUT retraining
anything.

This is the band-structure counterpart of gen_lsd_pots_mace_rspace.py (which
targets nanocrystals for FilterBSE). Here the systems are periodic supercells and
the LSD correction enters the plane-wave local potential in reciprocal space. The
LSD nets were trained in real space (init_LSD_train_space = rspace), so
ham.buildVlocMat forward-FTs each net's Delta v(r) to Delta v(q) on the fly
(see ham._lsd_qspace_formfactor); that path is selected automatically from the
NN_config key init_LSD_train_space = rspace.

Reuses the vetted evalBS_noGrad (band-structure MSE + writes <run>_BS_sys<i>.dat,
a VBM-relative copy when a reference band is set, and <run>_plotBS.pdf/png). It
does NOT touch the movie / FT-converge / training machinery in main.py, and it
does NOT call init_LSD_PP (which would retrain the LSD nets).

Usage
-----
    python DeePseudopot/predict_bandstructures.py <inputsFolder> <resultsFolder> \
        [--lsd-models DIR] [--lsd-epoch N] [--run-name NAME]

    # e.g. one chunk of <=5 systems:
    python DeePseudopot/predict_bandstructures.py iodide/pred_lsd_r/chunk_0/ \
        iodide/pred_lsd_r/chunk_0_results/ \
        --lsd-models iodide/results_lsd_train_mace_r/LSD
"""
import os
import sys
import argparse

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
for p in (_HERE, _REPO):
    if p not in sys.path:
        sys.path.insert(0, p)

from utils.read import read_NNConfigFile, setAllBulkSystems, setNN, setNN_LSD
from utils.init_NN_train import init_ZungerPP
from utils.ham import initAndCacheHams
from utils.NN_train import evalBS_noGrad
from utils.threads import available_cpus, plan_blas_threads, set_process_threads
# vetted real-space LSD checkpoint loader (N_ref / in_mean / in_std baked in)
from gen_lsd_pots_mace_rspace import load_lsd_model, find_ckpt


def load_lsd_model_qspace(ckpt_path, NNConfig, n_descr):
    """Rebuild a q-space LSD net via setNN_LSD from the run's NN_config, then load
    its saved weights + buffers. This is the q-space counterpart of
    gen_lsd_pots_mace_rspace.load_lsd_model (which builds the plain real-space
    Net_celu_HeInit_decayGaussian_LSD by shape inference).

    Needed because the q-space Fourier model
    (Net_celu_HeInit_FourierQ_decayGaussian_LSD) has an internal Fourier
    featurization: its first sub-network layer takes n_descr + 2*n_freq + 1 inputs,
    so shape inference alone would mis-reconstruct it. setNN_LSD reads LSDmodel +
    LSDmodel_n_freq/f_min/f_max/gaussian_std from the config and builds the exact
    class. The checkpoint bakes in N_ref, in_mean/in_std, gaussian_std and the
    log-spaced `freqs` buffer, so after load_state_dict the model is
    inference-ready and matches ham.buildVlocMat's qspace path (the net is
    evaluated directly on [descriptor, q] -- NO r->q FT)."""
    sd = torch.load(ckpt_path, map_location="cpu")
    layers = [n_descr + 1] + list(NNConfig['LSD_hiddenLayers']) + [1]
    model = setNN_LSD(NNConfig, layers=layers)
    # N_ref is registered as a None buffer -> assign before load_state_dict copies.
    if sd.get("N_ref", None) is not None:
        model.N_ref = sd["N_ref"].detach().clone()
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if getattr(model, "N_ref", None) is None:
        raise ValueError(f"{ckpt_path}: no N_ref buffer in checkpoint -- cannot "
                         "reconstruct the q-space reference subtraction.")
    model.eval()
    return model, n_descr


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputsFolder")
    ap.add_argument("resultsFolder")
    ap.add_argument("--lsd-models", default=os.path.join(_REPO, "iodide/results_lsd_train_mace_r/LSD"),
                    help="dir with the real-space LSD checkpoints "
                         "(default: iodide/results_lsd_train_mace_r/LSD)")
    ap.add_argument("--lsd-epoch", type=int, default=None,
                    help="pin an LSD training epoch (default: largest available)")
    ap.add_argument("--run-name", default="pred_LSD")
    ap.add_argument("--no-lsd", action="store_true",
                    help="turn the LSD correction OFF (base PP + long range only); for LSD-on vs "
                         "LSD-off comparisons. Overrides local_env_corr -> 0 and skips loading the nets.")
    args = ap.parse_args()

    torch.set_default_dtype(torch.float64)
    device = torch.device("cpu")

    inputsFolder = args.inputsFolder if args.inputsFolder.endswith("/") else args.inputsFolder + "/"
    resultsFolder = args.resultsFolder if args.resultsFolder.endswith("/") else args.resultsFolder + "/"
    os.makedirs(resultsFolder, exist_ok=True)

    NNConfig = read_NNConfigFile(inputsFolder + "NN_config.par", resultsFolder)
    NNConfig["inputsFolder"] = inputsFolder
    NNConfig["resultsFolder"] = resultsFolder
    # eval-only: never retrain (defensive, in case the config left it on)
    NNConfig["init_LSD_force_retrain"] = 0
    NNConfig["force_retrain"] = 0
    if args.no_lsd:
        NNConfig["local_env_corr"] = 0        # base PP + long range only
        print("[predict] LSD correction OFF (--no-lsd): base pseudopotential + long range only")
    train_space = str(NNConfig.get("init_LSD_train_space", "qspace")).lower()

    # --- CPU/thread budget (same tiling as main.py) -------------------------
    # Size the two parallelism layers to the PHYSICAL cores so they don't
    # oversubscribe the node's FP units on an SMT machine (available_cpus()
    # collapses the 2 logical siblings per core). Without this the eval path left
    # blas_threads_per_worker unset (-> 1) while each k-point worker's on-the-fly
    # SO/NL build grabbed all logical CPUs, so num_cores builds * that count
    # thrashed the node.
    avail = available_cpus()                       # physical cores
    avail_logical = available_cpus(logical=True)   # raw logical CPUs, for reporting
    blas_threads = plan_blas_threads(NNConfig["num_cores"], NNConfig.get("num_threads", 0), avail)
    NNConfig["blas_threads_per_worker"] = blas_threads
    # Cap the one-shot SO/NL init threads to the physical width too (uses
    # NNConfig['num_threads']; 0 -> all physical cores via init_thread_count).
    ncore_eff = max(1, NNConfig["num_cores"])
    smt_note = f" ({avail_logical} logical; SMT siblings share FP units)" if avail_logical != avail else ""
    print(f"[predict] [threads] {avail} physical cores{smt_note}  ->  "
          f"num_cores={NNConfig['num_cores']} x {blas_threads} lin.alg threads = "
          f"{ncore_eff * blas_threads} cores used")
    # Serial path (num_cores==0) runs the eigensolve in THIS process: give it the
    # planned threads directly (the pool path sets them via pool_worker_init).
    if NNConfig["num_cores"] == 0:
        set_process_threads(blas_threads)

    nSystem = NNConfig["nSystem"]
    print(f"[predict] {nSystem} system(s) from {inputsFolder}")
    print(f"[predict] LSD train space = {train_space}  (rspace -> on-the-fly r->q FT in ham.buildVlocMat)")

    # --- systems (+ MACE descriptors) --------------------------------------
    systems, atomPPOrder, nPseudopot, PPparams, totalParams, localPotParams = setAllBulkSystems(
        nSystem, inputsFolder, resultsFolder, NNConfig["local_env_corr"],
        descriptor_backend=NNConfig.get("descriptor_backend", "handcrafted"))

    # --- base pseudopotential net (load init_PPmodel.pth; no retrain) -------
    PPmodel = setNN(NNConfig, nPseudopot)
    PPmodel, _ = init_ZungerPP(inputsFolder, PPmodel, atomPPOrder, localPotParams,
                               nPseudopot, NNConfig, device, resultsFolder, force_retrain=False)
    PPmodel.eval()

    # --- LSD correction nets (load the trained rspace checkpoints) ----------
    LSDmodels = None
    if NNConfig["local_env_corr"]:
        os.makedirs(f"{resultsFolder}LSD/", exist_ok=True)
        LSDmodels = {}
        for el in atomPPOrder:
            ckpt = find_ckpt(args.lsd_models, el, epoch=args.lsd_epoch)
            if train_space == "rspace":
                LSDmodels[el], nd = load_lsd_model(ckpt)
            else:
                # q-space nets (incl. the Fourier model) are rebuilt from the
                # config via setNN_LSD; ham evaluates them directly on q (no FT).
                nd = systems[0].env_descriptors[el].shape[1]
                LSDmodels[el], nd = load_lsd_model_qspace(ckpt, NNConfig, nd)
            LSDmodels[el].eval()
            print(f"[predict] loaded LSD net {el}: n_descr={nd}, "
                  f"gaussian_std={float(LSDmodels[el].gaussian_std):.3g}  <- {os.path.basename(ckpt)}")
            # sanity: the checkpoint descriptor width must match the systems' descriptors
            if systems[0].env_descriptors[el].shape[1] != nd:
                raise ValueError(f"{el}: descriptor width {systems[0].env_descriptors[el].shape[1]} "
                                 f"!= net input width {nd}")

    # --- Hamiltonians (SO/NL cached), then eval-only band structures --------
    hams, cachedMats_info, shm_SO, shm_NL = initAndCacheHams(
        systems, NNConfig, PPparams, atomPPOrder, device)

    bs_pdf = f"{resultsFolder}{args.run_name}_plotBS.pdf"
    total = evalBS_noGrad(PPmodel, bs_pdf, args.run_name, NNConfig, hams, systems,
                          cachedMats_info=cachedMats_info, writeBS=True,
                          LSDmodels=LSDmodels, resultsFolder=resultsFolder)
    print(f"[predict] DONE. total loss (BS MSE + globals) = {float(total):.6g}")
    print(f"[predict] wrote {args.run_name}_BS_sys*.dat and {os.path.basename(bs_pdf)} to {resultsFolder}")

    # free SO/NL shared memory if any
    for shm_dict in (shm_SO, shm_NL):
        if shm_dict is not None:
            for shm in shm_dict.values():
                shm.close(); shm.unlink()


if __name__ == "__main__":
    main()
