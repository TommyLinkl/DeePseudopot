#!/usr/bin/env python3
"""Is the descriptor contribution to the coupling (Term2) zero at the PERFECT
cubic geometry? Delta v = 0 there, but its derivative need not be. Measure:
  max|dN/dR|   (descriptor Jacobian)
  max|dDeltav/dN| at N (=N_ref at cubic)
  max|Term2 analytic|  and  max|Term2 from descriptor-recomputing FD|
for the cubic reference vs a distorted cell.
"""
import os, sys
import numpy as np
import torch
torch.set_default_dtype(torch.float64)
REPO = "/pscratch/sd/d/dchabeda/filter_bse/perov_dynamics/fit_ortho/descriptor_training_claude"
DP   = os.path.join(REPO, "DeePseudopot")
sys.path.insert(0, DP); sys.path.insert(0, REPO)
from utils.read import BulkSystem
from utils.ham import Hamiltonian
from gen_lsd_pots_mace_rspace import load_lsd_model, find_ckpt
INP  = os.path.join(REPO, "iodide/inputs_lsd_train_mace_r")
MODS = os.path.join(REPO, "iodide/results_lsd_train_mace_r/LSD")
ELEMENTS = ["Cs", "I", "Pb"]

LSDmodels = {el: load_lsd_model(find_ckpt(MODS, el))[0] for el in ELEMENTS}
for m in LSDmodels.values(): m.eval()
stub = Hamiltonian.__new__(Hamiltonian); stub.LSDmodels = LSDmodels
rng = np.random.default_rng(0); nG = 6
G  = torch.tensor(rng.normal(scale=1.2, size=(nG, 3)))
Q  = G[:, None, :] - G[None, :, :]
qn = torch.linalg.norm(Q, dim=2).reshape(-1, 1)

def probe(sysfile, label, jac_delta=5e-3, fd_dpos=5e-4):
    sysB = BulkSystem(); sysB.systemName = "CsPbI3"
    sysB.setSystem(os.path.join(INP, sysfile))
    sysB.compute_descriptors(backend="mace")
    natom = sysB.atomPos.shape[0]; Omega = float(sysB.getCellVolume())
    tof = lambda a: str(sysB.atomTypes[a])
    lidx= lambda a: int(torch.where(sysB.atom_indices[tof(a)] == a)[0])
    base_pos   = sysB.atomPos.detach().clone()
    base_descr = {el: sysB.env_descriptors[el].detach().clone() for el in ELEMENTS}

    # Delta v at this geometry (should be ~0 at cubic)
    dvmax = 0.0
    for a in range(natom):
        el=tof(a); N=base_descr[el][lidx(a):lidx(a)+1]
        dv=LSDmodels[el](torch.cat([N.expand(qn.shape[0],-1),qn],1))
        dvmax=max(dvmax,float(dv.abs().max()))

    # descriptor Jacobian
    dN_dR = sysB.compute_descriptor_gradients(backend="mace", delta=jac_delta)
    jmax = max(float(dN_dR[el].abs().max()) for el in ELEMENTS)

    # dDeltav/dN magnitude
    dvdnmax=0.0
    for a in range(natom):
        el=tof(a); N=base_descr[el][lidx(a):lidx(a)+1]
        dvdnmax=max(dvdnmax,float(stub.compute_dV_dn(el,N,qn).abs().max()))

    def build_M(pos, descr):
        M=torch.zeros(nG,nG,dtype=torch.complex128)
        for b in range(natom):
            el=tof(b); N=descr[el][lidx(b):lidx(b)+1]
            dv=LSDmodels[el](torch.cat([N.expand(qn.shape[0],-1),qn],1)).view(nG,nG)
            ph=torch.sum(Q*pos[b],2); sf=(1/Omega)*(torch.cos(ph)+1j*torch.sin(ph))
            M=M+sf*dv
        return M
    def term2_analytic(a,g):
        dM=torch.zeros(nG,nG,dtype=torch.complex128)
        for b in range(natom):
            el=tof(b); jac=dN_dR[el][lidx(b),:,a,g]
            if not torch.any(jac): continue
            dvdn=stub.compute_dV_dn(el,base_descr[el][lidx(b):lidx(b)+1],qn)
            dvb=(dvdn@jac.to(dvdn.dtype)).view(nG,nG)
            ph=torch.sum(Q*base_pos[b],2); sf=(1/Omega)*(torch.cos(ph)+1j*torch.sin(ph))
            dM=dM+sf*dvb
        return dM
    def term2_fd(a,g,dpos=fd_dpos):
        def d_at(pos,recompute):
            if not recompute: return base_descr
            sysB.atomPos=pos; sysB.compute_descriptors(backend="mace")
            return {el:sysB.env_descriptors[el].detach().clone() for el in ELEMENTS}
        pp=base_pos.clone(); pp[a,g]+=dpos; pm=base_pos.clone(); pm[a,g]-=dpos
        full=(build_M(pp,d_at(pp,True))-build_M(pm,d_at(pm,True)))/(2*dpos)
        froz=(build_M(pp,d_at(pp,False))-build_M(pm,d_at(pm,False)))/(2*dpos)
        sysB.atomPos=base_pos
        return full-froz
    # a couple of representative derivs
    t2a=max(float(term2_analytic(a,g).abs().max()) for a,g in [(0,0),(1,2),(2,1)])
    t2f=max(float(term2_fd(a,g).abs().max())       for a,g in [(0,0),(1,2),(2,1)])
    print(f"{label:22} natom={natom:2d}  max|Deltav|={dvmax:.2e}  max|dN/dR|={jmax:.2e}  "
          f"max|dDeltav/dN|={dvdnmax:.2e}  max|Term2 an|={t2a:.2e}  max|Term2 FD|={t2f:.2e}")

print(f"{'geometry':22} {'':2}  {'Deltav(=0 at cubic)':>19}  {'dN/dR':>9}  {'dDeltav/dN':>12}  "
      f"{'Term2 analytic':>14}  {'Term2 FD':>9}")
probe("system_0.par", "cubic reference")
probe("system_3.par", "distorted cell")
