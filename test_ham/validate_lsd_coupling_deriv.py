#!/usr/bin/env python3
"""Validate the MACE-descriptor contribution to dV_loc/dR (the e-ph coupling
chain-rule term) added to ham.buildCouplingMats().

We isolate the LSD (environment-dependent) part of the local potential:

    M_{ij}(R) = (1/Omega) sum_beta e^{i Q_ij . tau_beta} Delta v_beta(|Q_ij|, N_beta(R))
    Q_ij = G_i - G_j        (q = 0 / Gamma)

and compare its analytic derivative dM/dR_{alpha,gamma}, assembled with the SAME
formula the patched buildCouplingMats() uses --

    Term1 = i Q_gamma (1/Omega) e^{i Q.tau_alpha} Delta v_alpha            (struct-factor)
    Term2 = sum_beta (1/Omega) e^{i Q.tau_beta} [ dDeltav_beta/dN . dN_beta/dR_{alpha,gamma} ]

with dDeltav/dN from the REAL Hamiltonian.compute_dV_dn() and dN/dR from the REAL
BulkSystem.compute_descriptor_gradients() -- against a central finite difference of
M with the descriptors RECOMPUTED at each displaced geometry (ground truth).

Also shows that a descriptor-FROZEN finite difference reproduces Term1 alone, so
Term2 is exactly the new descriptor contribution.
"""
import os, sys
import numpy as np
import torch
torch.set_default_dtype(torch.float64)

REPO = "/pscratch/sd/d/dchabeda/filter_bse/perov_dynamics/fit_ortho/descriptor_training_claude"
DP   = os.path.join(REPO, "DeePseudopot")
sys.path.insert(0, DP)                      # edited utils live under DeePseudopot/
sys.path.insert(0, REPO)

from utils.read import BulkSystem
from utils.ham import Hamiltonian
from gen_lsd_pots_mace_rspace import load_lsd_model, find_ckpt

INP  = os.path.join(REPO, "iodide/inputs_lsd_train_mace_r")
MODS = os.path.join(REPO, "iodide/results_lsd_train_mace_r/LSD")
ELEMENTS = ["Cs", "I", "Pb"]

# ---- system + MACE descriptors ----
sysB = BulkSystem(); sysB.systemName = "CsPbI3"
sysB.setSystem(os.path.join(INP, "system_3.par"))   # distorted cell: N != N_ref so Delta v != 0
sysB.compute_descriptors(backend="mace")
natom = sysB.atomPos.shape[0]
Omega = float(sysB.getCellVolume())
print(f"system: {natom} atoms, Omega={Omega:.4f} Bohr^3, elements {sorted(set(map(str,sysB.atomTypes)))}")

# ---- real trained LSD nets (N_ref/in_mean/in_std baked in) ----
LSDmodels = {}
for el in ELEMENTS:
    LSDmodels[el], nd = load_lsd_model(find_ckpt(MODS, el))
    LSDmodels[el].eval()
print("loaded trained LSD nets:", {el: int(LSDmodels[el].N_ref.shape[1]) for el in ELEMENTS})

# stub carrying only what compute_dV_dn needs, to call the REAL method
stub = Hamiltonian.__new__(Hamiltonian)
stub.LSDmodels = LSDmodels

# ---- small plane-wave G set (values irrelevant to the derivative identity) ----
rng = np.random.default_rng(0)
nG  = 6
G   = torch.tensor(rng.normal(scale=1.2, size=(nG, 3)))

def type_of(a):   return str(sysB.atomTypes[a])
def local_idx(a):
    el = type_of(a)
    return int(torch.where(sysB.atom_indices[el] == a)[0])

def build_M(pos, descr):
    """LSD-only local potential matrix M_ij (nG,nG) at positions `pos` (natom,3)
    with per-atom descriptors `descr` (dict el->(N_el,nd))."""
    Q   = G[:, None, :] - G[None, :, :]                  # (nG,nG,3)
    qn  = torch.linalg.norm(Q, dim=2).reshape(-1, 1)     # (nG*nG,1)
    M = torch.zeros(nG, nG, dtype=torch.complex128)
    for b in range(natom):
        el = type_of(b); li = local_idx(b)
        N_b = descr[el][li:li+1]                          # (1,nd)
        dv  = LSDmodels[el](torch.cat([N_b.expand(qn.shape[0], -1), qn], 1)).view(nG, nG)
        phase = torch.sum(Q * pos[b], dim=2)              # Q . tau_b
        sfact = (1.0/Omega) * (torch.cos(phase) + 1j*torch.sin(phase))
        M = M + sfact * dv
    return M

Q    = G[:, None, :] - G[None, :, :]
qn   = torch.linalg.norm(Q, dim=2).reshape(-1, 1)
base_pos    = sysB.atomPos.detach().clone()
base_descr  = {el: sysB.env_descriptors[el].detach().clone() for el in ELEMENTS}

# ---- REAL descriptor Jacobian dN/dR (finite-difference MACE, our new method) ----
JAC_DELTA = float(os.environ.get("JAC_DELTA", "5e-3"))
FD_DPOS   = float(os.environ.get("FD_DPOS", "5e-4"))
print(f"MACE dN/dR FD step = {JAC_DELTA} Bohr;  outer M FD step = {FD_DPOS} Bohr")
dN_dR = sysB.compute_descriptor_gradients(backend="mace", delta=JAC_DELTA)
# translational invariance sanity: sum over displaced atom mu of dN/dR ~ 0
tinv = max(float(dN_dR[el].sum(dim=2).abs().max()) for el in ELEMENTS)
print(f"dN/dR translational-invariance residual  max|sum_mu dN/dR_mu| = {tinv:.2e}")

def analytic_dM(alpha, gamma):
    """Term1 + Term2, exactly as patched buildCouplingMats assembles them."""
    prefac = 1j * Q[:, :, gamma]                          # i Q_gamma  (nG,nG)
    # Term 1: structure-factor derivative of atom alpha's own Delta v
    el_a = type_of(alpha); li_a = local_idx(alpha)
    N_a  = base_descr[el_a][li_a:li_a+1]
    dv_a = LSDmodels[el_a](torch.cat([N_a.expand(qn.shape[0], -1), qn], 1)).view(nG, nG)
    phase_a = torch.sum(Q * base_pos[alpha], dim=2)
    sfact_a = (1.0/Omega) * (torch.cos(phase_a) + 1j*torch.sin(phase_a))
    dM = prefac * (sfact_a * dv_a)
    # Term 2: descriptor chain rule, summed over all beta (NO prefactor)
    for b in range(natom):
        el_b = type_of(b); li_b = local_idx(b)
        jac  = dN_dR[el_b][li_b, :, alpha, gamma]         # (nd,)
        if not torch.any(jac):
            continue
        dVdN = stub.compute_dV_dn(el_b, base_descr[el_b][li_b:li_b+1], qn)   # (nG*nG, nd) REAL method
        dvb  = (dVdN @ jac.to(dVdN.dtype)).view(nG, nG)
        phase_b = torch.sum(Q * base_pos[b], dim=2)
        sfact_b = (1.0/Omega) * (torch.cos(phase_b) + 1j*torch.sin(phase_b))
        dM = dM + sfact_b * dvb
    return dM

def fd_dM(alpha, gamma, dpos=FD_DPOS, recompute=True):
    """Central FD of M. recompute=True rebuilds N at the displaced geometry
    (full derivative); recompute=False freezes N (structure-factor term only)."""
    def descr_at(pos):
        if not recompute:
            return base_descr
        sysB.atomPos = pos
        sysB.compute_descriptors(backend="mace")
        d = {el: sysB.env_descriptors[el].detach().clone() for el in ELEMENTS}
        return d
    pp = base_pos.clone(); pp[alpha, gamma] += dpos
    pm = base_pos.clone(); pm[alpha, gamma] -= dpos
    Mp = build_M(pp, descr_at(pp))
    Mm = build_M(pm, descr_at(pm))
    sysB.atomPos = base_pos                                # restore
    return (Mp - Mm) / (2*dpos)

# ---- compare over a few (alpha, gamma) ----
print(f"\n{'atom':>10} {'g':>2}  {'|Term2|':>11}  {'err full FD':>12}  {'rel full':>9}  "
      f"{'err Term1(froz)':>15}")
tests = [(0,0),(0,2),(1,1),(2,0),(3,2),(4,1)]
worst = 0.0
for a, g in tests:
    an_full = analytic_dM(a, g)
    an_t1   = 1j*Q[:,:,g] * ( (1.0/Omega)*(torch.cos(torch.sum(Q*base_pos[a],2))
              + 1j*torch.sin(torch.sum(Q*base_pos[a],2)))
              * LSDmodels[type_of(a)](torch.cat([base_descr[type_of(a)][local_idx(a):local_idx(a)+1]
                    .expand(qn.shape[0],-1), qn],1)).view(nG,nG) )
    term2_mag = float((an_full - an_t1).abs().max())
    fd_full = fd_dM(a, g, recompute=True)
    fd_froz = fd_dM(a, g, recompute=False)
    e_full  = float((an_full - fd_full).abs().max())
    e_t1    = float((an_t1  - fd_froz).abs().max())
    denom   = float(an_full.abs().max()) + 1e-30
    rel     = e_full/denom
    worst   = max(worst, rel)
    print(f"{type_of(a)+str(a):>10} {g:>2}  {term2_mag:11.3e}  {e_full:12.3e}  {rel:9.2e}  {e_t1:15.3e}")

print(f"\nworst relative error (analytic Term1+Term2  vs  descriptor-recomputing FD): {worst:.2e}")
print("PASS" if worst < 1e-4 else "CHECK: error larger than expected")
