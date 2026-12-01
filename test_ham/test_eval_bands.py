"""
Tests for the no-training band-structure evaluation feature (eval_bands_only).

The feature evaluates a band structure directly from a given local
pseudopotential -- a tabulated q-space table (init_qSpace_pot.par), a tabulated
real-space table (init_rSpace_pot.par, Fourier-transformed in-code), or a saved
NN -- with NO fitting. The core object is nn_models.TabulatedLocalPP, a drop-in
for PPmodel that interpolates the tabulated form factor, so it plugs straight
into ham.buildVlocMat's NN_locbool=True path.

Checks (CdSe zincblende, SObool on, a few k-points):
  1. Interpolation fidelity: TabulatedLocalPP sampled on a fine grid reproduces
     the reference NN's v(q) to interpolation error.
  2. q-space round trip through a FILE: dump the NN to init_qSpace_pot.par with
     write_PP_qSpace, read it back with eval_bands._load_table + TabulatedLocalPP,
     and confirm the BAND STRUCTURE matches the NN band structure (the whole point
     -- same bands with zero training). Exercises header->atom column matching.
  3. Real-space path: inverse-FT the NN v(q) to V(r) (pp_func.realSpacePot), write
     init_rSpace_pot.par, then let eval_bands FT it back to q
     (rSpace_table_to_qSpace) and evaluate bands. Confirms the in-code FT round
     trip reproduces the bands to real-space-grid truncation error.
  4. Spin split: a TabulatedLocalPP spin field b(q) produces the SAME spin-
     polarized bands as the equivalent NN spin field (V_up=V0+b, V_down=V0-b).

Run from the DeePseudopot repo root:  PYTHONPATH=. python test_ham/test_eval_bands.py
"""
import copy
import pathlib
import tempfile
import numpy as np
import torch

from utils.nn_models import Net_relu_xavier_decay2, TabulatedLocalPP, zero_init_final_layer
from utils.ham import Hamiltonian
from utils.read import BulkSystem, read_NNConfigFile
from utils.NN_train import write_PP_qSpace
from utils.pp_func import realSpacePot
from utils.eval_bands import _load_table, rSpace_table_to_qSpace, build_eval_only_models

torch.set_default_dtype(torch.float64)
device = torch.device("cpu")
pwd = pathlib.Path(__file__).parent.resolve()

# --- system + config + PPparams (padded to 8: SOC/NL indices present) --------
system = BulkSystem()
system.setSystem(f"{pwd}/inputs/system_0.par")
system.setInputs(f"{pwd}/inputs/input_0.par")
system.setKPointsAndWeights(f"{pwd}/inputs/kpoints_0.par")
system.setExpBS(f"{pwd}/inputs/expBandStruct_0.par")
atomPPorder = np.unique(system.atomTypes)

NKEEP = 4
system.kpts            = system.kpts[:NKEEP]
system.kptWeights      = system.kptWeights[:NKEEP]
system.bandOrderMatrix = system.bandOrderMatrix[:NKEEP]
system.expBandStruct   = system.expBandStruct[:NKEEP]

NNConfig = read_NNConfigFile(f"{pwd}/inputs/NN_config.par", f"{pwd}/")
NNConfig['separateKptGrad'] = False

PPparams = {}
for atomType in atomPPorder:
    with open(f"{pwd}/inputs/init_{atomType}Params.par", 'r') as f:
        a = torch.tensor([float(line.strip()) for line in f])
    if a.shape[0] < 8:
        a = torch.cat([a, torch.zeros(8 - a.shape[0], dtype=a.dtype)])
    PPparams[atomType] = a

nPP = len(atomPPorder)
refModel = Net_relu_xavier_decay2([1, 20, 20, 20, nPP])
refModel.load_state_dict(torch.load(f"{pwd}/epoch_199_PPmodel.pth", map_location=device))
refModel.eval()

SOBOOL = bool(NNConfig.get('SObool', True))


def build_ham(model, spinModel=None, NNcfg=None):
    cfg = NNConfig if NNcfg is None else NNcfg
    return Hamiltonian(system, PPparams, atomPPorder, device, NNConfig=cfg,
                       iSystem=0, SObool=SOBOOL, NN_locbool=True, model=model,
                       spinModel=spinModel)


results = {}

# ----------------------------------------------------------------------------
# Reference band structure from the trained NN
# ----------------------------------------------------------------------------
bands_nn = build_ham(refModel).calcBandStruct().detach()

# ----------------------------------------------------------------------------
# Test 1: TabulatedLocalPP reproduces the NN form factor by interpolation
# ----------------------------------------------------------------------------
qmax, nQ = 40.0, 4096
qgrid = torch.linspace(0.0, qmax, nQ).view(-1, 1)
with torch.no_grad():
    vtab = refModel(qgrid)                      # [nQ, nPP]
tabPP = TabulatedLocalPP(qgrid, vtab)
# Evaluate at off-grid points and compare to the NN directly.
qtest = torch.linspace(0.003, 8.0, 1500).view(-1, 1)
with torch.no_grad():
    v_interp = tabPP(qtest)
    v_exact = refModel(qtest)
# The CdSe local form factors are O(100) in magnitude, so judge interpolation
# fidelity on the RELATIVE error (linear interp of a smooth, large-magnitude
# function). The physically meaningful check is the band structure (test 2).
interp_err = (v_interp - v_exact).abs().max().item()
interp_rel = interp_err / v_exact.abs().max().item()
ok1 = interp_rel < 1e-3
results['1 interp fidelity'] = ok1
print(f"[1] TabulatedLocalPP vs NN form factor: max|diff|={interp_err:.2e} "
      f"(rel={interp_rel:.2e})  -> {'PASS' if ok1 else 'FAIL'}")

# ----------------------------------------------------------------------------
# Test 2: q-space round trip through a FILE -> identical bands, no training
# ----------------------------------------------------------------------------
with tempfile.TemporaryDirectory() as td:
    qfile = f"{td}/init_qSpace_pot.par"
    write_PP_qSpace(qfile, refModel, atomPPorder, qmax=qmax, nQGrid=nQ)
    qx, qtab = _load_table(qfile, atomPPorder, quantity='v')
    tabPP_file = TabulatedLocalPP(qx, qtab)
    bands_qtab = build_ham(tabPP_file).calcBandStruct().detach()
qband_err = (bands_qtab - bands_nn).abs().max().item()
ok2 = qband_err < 1e-3
results['2 q-space bands'] = ok2
print(f"[2] bands from init_qSpace_pot.par vs NN bands: max|diff|={qband_err:.2e} eV  -> {'PASS' if ok2 else 'FAIL'}")

# ----------------------------------------------------------------------------
# Test 3: real-space path (inverse-FT -> file -> in-code forward FT -> bands)
# ----------------------------------------------------------------------------
# Build V(r) for each atom type by inverse-transforming the NN v(q), on a well
# converged real-space grid, then let eval_bands forward-FT it back.
Rmax, nR = 100.0, 40000
r_cols = None
vr_cols = []
qline = qgrid.view(-1)
with torch.no_grad():
    for i in range(nPP):
        r_i, vr_i = realSpacePot(qline, vtab[:, i], nR, rmax=Rmax)
        r_cols = r_i.view(-1)
        vr_cols.append(vr_i.view(-1, 1))
vr_table = torch.cat(vr_cols, dim=1)
# Forward FT back to q on the Hamiltonian's q-grid and build the model.
vq_back = rSpace_table_to_qSpace(r_cols, vr_table, qgrid.view(-1))
tabPP_r = TabulatedLocalPP(qgrid.view(-1), vq_back)
bands_rtab = build_ham(tabPP_r).calcBandStruct().detach()
rband_err = (bands_rtab - bands_nn).abs().max().item()
# The real-space FT round trip is inherently looser than the q-space path: the
# residual lives at small |q| (the DC/monopole region), exactly the "high
# frequency / small-q features lost on a coarse r-grid" the docs warn about. It
# shrinks as the r-grid is converged; here (Rmax=100, nR=40000) it is a few
# 1e-2 eV. This test confirms the pathway reproduces the bands to that level.
ok3 = rband_err < 5e-2
results['3 r-space bands'] = ok3
print(f"[3] bands from real-space V(r) (FT in-code) vs NN bands: max|diff|={rband_err:.2e} eV  -> {'PASS' if ok3 else 'FAIL'}")

# ----------------------------------------------------------------------------
# Test 4: spin field as a TabulatedLocalPP matches the NN spin field
# ----------------------------------------------------------------------------
def make_spin_nn(bias_const):
    m = Net_relu_xavier_decay2([1, 20, 20, 20, nPP])
    zero_init_final_layer(m)
    with torch.no_grad():
        m.neural_network.hidden_l[-1].bias.fill_(bias_const)
    m.eval()
    return m

cfg_mag = copy.deepcopy(NNConfig)
cfg_mag['tot_magnetization'] = 1.0
spin_nn = make_spin_nn(0.05)
with torch.no_grad():
    btab = spin_nn(qgrid)
spin_tab = TabulatedLocalPP(qgrid, btab)

bands_spin_nn  = build_ham(refModel, spinModel=spin_nn,  NNcfg=cfg_mag).calcBandStruct().detach()
bands_spin_tab = build_ham(tabPP,    spinModel=spin_tab, NNcfg=cfg_mag).calcBandStruct().detach()
spin_err = (bands_spin_nn - bands_spin_tab).abs().max().item()
# also confirm the spin field actually split the bands (sanity)
bands_unpol = build_ham(refModel, spinModel=make_spin_nn(0.0), NNcfg=cfg_mag).calcBandStruct().detach()
split = (bands_spin_nn - bands_unpol).abs().max().item()
ok4 = (spin_err < 1e-3) and (split > 1e-4)
results['4 spin bands'] = ok4
print(f"[4] spin-polarized tabulated vs NN bands: max|diff|={spin_err:.2e} eV, split={split:.2e} eV  -> {'PASS' if ok4 else 'FAIL'}")

# ----------------------------------------------------------------------------
print()
allok = all(results.values())
for k, v in results.items():
    print(f"   {'PASS' if v else 'FAIL'}  {k}")
print(f"\nALL EVAL_BANDS TESTS PASSED: {allok}")
import sys
sys.exit(0 if allok else 1)
