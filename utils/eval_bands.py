"""
Direct band-structure evaluation from a given local pseudopotential, with NO
training of any kind.

The Hamiltonian can already produce a band structure from an initialized local
potential without fitting (NN_train.evalBS_noGrad; the NN_locbool=False branch of
ham.buildVlocMat even evaluates straight from the analytic Zunger PPparams). What
was missing was a way to drive that evaluation from a *tabulated* local potential:

  * a q-space table  V_local(q)   -> init_qSpace_pot.par
  * a real-space table V_local(r) -> init_rSpace_pot.par
        (Fourier-transformed to q-space here, in-code, via pp_func.qSpacePot_ft)

and to do so for spin-polarized potentials (V_up = V0 + b, V_down = V0 - b).

This module reads those tables and wraps them in nn_models.TabulatedLocalPP, a
drop-in for the trained PPmodel, so the rest of the pipeline (buildVlocMat ->
calcBandStruct_noGrad) is unchanged. It is activated by `eval_bands_only = 1` in
NN_config.par; see main.main() for the orchestration.

Convention note (long-range tail): buildVlocMat adds the analytic long-range
Coulomb tail from PPparams[atom][4] on top of the local form factor, so the
tables read here are the SHORT-RANGE form factor -- exactly what
NN_train.write_PP_qSpace writes (model(q) on a q-grid). If a supplied table is
already the full potential, set that atom type's 5th local parameter (lr_coeff,
index 4) to 0 so no analytic tail is added.
"""
import os
import numpy as np
import torch

from .pp_func import qSpacePot_ft
from .nn_models import TabulatedLocalPP

torch.set_default_dtype(torch.float64)


# ---------------------------------------------------------------------------
# Low-level table reading
# ---------------------------------------------------------------------------
def _read_header_tokens(filename):
    """Return the whitespace-split tokens of the first line of `filename`, with a
    leading '#' dropped. Returns [] if the first line is not a comment header."""
    with open(filename, 'r') as fh:
        first = fh.readline().strip()
    if not first.startswith('#'):
        return []
    return first.lstrip('#').split()


def _atom_of(token):
    """The atom label a column header token refers to, e.g. 'v(q)_Cs0' -> 'Cs0',
    'Vup(q)_I11' -> 'I11'. Convention: the atom label is the text after the last
    underscore."""
    return token.split('_')[-1]


def _quantity_of(token):
    """The physical quantity a column header token refers to, normalized by
    stripping the '(q)'/'(r)' tag and the trailing '_<atom>', e.g.
    'V0(q)_Cs0' -> 'V0', 'b(q)_I0' -> 'b', 'v(q)_Pb0' -> 'v'."""
    head = token.split('_')[0]
    return head.replace('(q)', '').replace('(r)', '')


def _columns_by_atom(header_tokens, atomPPOrder, quantity):
    """Map each atom type to the data column (0-based into the value columns,
    i.e. excluding the leading x column) that holds `quantity` for it, using the
    header labels. Returns None if the header cannot be matched (caller falls
    back to positional ordering)."""
    if not header_tokens:
        return None
    # header_tokens[0] is the x-axis label (q or r); value columns start at 1.
    value_tokens = header_tokens[1:]
    col_of = {}
    for j, tok in enumerate(value_tokens):
        if _quantity_of(tok) == quantity:
            col_of[_atom_of(tok)] = j
    try:
        return [col_of[a] for a in atomPPOrder]
    except KeyError:
        return None


def _load_table(filename, atomPPOrder, quantity='v'):
    """Read a tabulated potential file into (x, table).

    x     : (Nx,) torch tensor of the abscissa (|q| or r), column 0 of the file.
    table : (Nx, nType) torch tensor; column i is `quantity` for atomPPOrder[i].

    Columns are matched to atom types by header label when possible (robust to
    column reordering); otherwise the value columns are taken positionally in
    atomPPOrder order."""
    arr = np.loadtxt(filename)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    x = torch.from_numpy(arr[:, 0].copy()).to(torch.get_default_dtype())
    values = arr[:, 1:]

    header = _read_header_tokens(filename)
    cols = _columns_by_atom(header, atomPPOrder, quantity)
    if cols is None:
        nType = len(atomPPOrder)
        if values.shape[1] < nType:
            raise ValueError(
                f"{filename}: found {values.shape[1]} value column(s) but the "
                f"system has {nType} atom type(s) {list(atomPPOrder)}, and the "
                f"header could not be matched to atom labels. Provide one column "
                f"per atom type (quantity '{quantity}'), ordered as atomPPOrder.")
        print(f"\t[eval_bands] {os.path.basename(filename)}: header not matched to "
              f"atom labels for quantity '{quantity}'; taking the first {nType} "
              f"value columns positionally as {list(atomPPOrder)}.")
        cols = list(range(nType))
    else:
        print(f"\t[eval_bands] {os.path.basename(filename)}: matched columns to "
              f"atom types {list(atomPPOrder)} by header label (quantity '{quantity}').")

    table = torch.from_numpy(values[:, cols].copy()).to(torch.get_default_dtype())
    return x, table


def _assert_uniform_grid(x, filename):
    """qSpacePot_ft assumes an evenly spaced radial grid (it uses r[1]-r[0] as the
    quadrature step). Warn loudly if the supplied real-space grid is not uniform."""
    if x.shape[0] < 2:
        raise ValueError(f"{filename}: need at least 2 grid points.")
    d = x[1:] - x[:-1]
    dr = d.mean()
    rel = (d - dr).abs().max() / dr.abs().clamp_min(1e-30)
    if float(rel) > 1e-4:
        print(f"\tWARNING [eval_bands]: {os.path.basename(filename)} real-space grid "
              f"is not uniform (max relative step deviation {float(rel):.2e}). The "
              f"Fourier transform (qSpacePot_ft) assumes a uniform grid and will be "
              f"inaccurate. Supply V(r) on an evenly spaced r grid.")


# ---------------------------------------------------------------------------
# Real-space -> q-space form factor
# ---------------------------------------------------------------------------
def rSpace_table_to_qSpace(r, v_r_table, q_grid):
    """Fourier-transform each column of a real-space local-potential table to the
    q-space form factor on `q_grid`, using the same 3D radial transform
    (pp_func.qSpacePot_ft) the rest of the code uses.

        v(q) = 4*pi/q * integral_0^inf  V(r) sin(q r) r dr .

    r         : (Nr,) grid (uniform; see _assert_uniform_grid).
    v_r_table : (Nr, nType).
    q_grid    : (Nq,) target q grid.
    returns   : (Nq, nType) q-space form-factor table.
    """
    r = r.reshape(-1)
    q = q_grid.reshape(-1, 1)
    nType = v_r_table.shape[1]
    vq_cols = []
    for i in range(nType):
        vq = qSpacePot_ft(r, v_r_table[:, i], q)   # (Nq,)
        vq_cols.append(vq.reshape(-1, 1))
    return torch.cat(vq_cols, dim=1)


# ---------------------------------------------------------------------------
# Spin splitting helper
# ---------------------------------------------------------------------------
def _spin_V0_and_b(filename, atomPPOrder):
    """Read a spin-resolved table and return (V0_table, b_table) on the file's
    grid. Accepts either the native write_PP_qSpace_spin layout (V0 and b columns
    present) or a Vup/Vdn layout (V0 = (Vup+Vdn)/2, b = (Vup-Vdn)/2). Also accepts
    a plain 'b' table paired with a separately-loaded V0 by returning V0=None when
    only b is present. Returns (x, V0_or_None, b)."""
    header = _read_header_tokens(filename)
    have = {_quantity_of(t) for t in header[1:]} if header else set()

    if {'V0', 'b'} <= have:
        x, V0 = _load_table(filename, atomPPOrder, quantity='V0')
        _, b = _load_table(filename, atomPPOrder, quantity='b')
        return x, V0, b
    if {'Vup', 'Vdn'} <= have:
        x, Vup = _load_table(filename, atomPPOrder, quantity='Vup')
        _, Vdn = _load_table(filename, atomPPOrder, quantity='Vdn')
        return x, 0.5 * (Vup + Vdn), 0.5 * (Vup - Vdn)
    if 'b' in have:
        x, b = _load_table(filename, atomPPOrder, quantity='b')
        return x, None, b
    # Unlabeled header: assume a plain one-column-per-atom table holding b.
    x, b = _load_table(filename, atomPPOrder, quantity='b')
    return x, None, b


# ---------------------------------------------------------------------------
# Public: build the eval-only local-potential model(s)
# ---------------------------------------------------------------------------
# Input file names recognized in the inputs folder, in precedence order.
QSPACE_FILE       = 'init_qSpace_pot.par'
QSPACE_SPIN_FILE  = 'init_qSpace_pot_spin.par'
RSPACE_FILE       = 'init_rSpace_pot.par'
RSPACE_SPIN_FILE  = 'init_rSpace_pot_spin.par'


def _q_grid_from_config(NNConfig):
    qmax = float(NNConfig.get('qmax', 40.0))
    nQGrid = int(NNConfig.get('nQGrid', 4096))
    return torch.linspace(0.0, qmax, nQGrid)


def build_eval_only_models(inputsFolder, atomPPOrder, NNConfig,
                           default_PPmodel=None, default_spinModel=None):
    """Build the (PPmodel, spinModel) pair used for a no-training band-structure
    evaluation (`eval_bands_only = 1`).

    Source selection, by precedence of files present in `inputsFolder`:
      1. init_qSpace_pot.par  / init_qSpace_pot_spin.par  -> tabulated q-space PP.
      2. init_rSpace_pot.par  / init_rSpace_pot_spin.par  -> tabulated r-space PP,
         Fourier-transformed to q-space in-code.
      3. init_PPmodel.pth (+ init_spinModel.pth)          -> the default NN,
         loaded from file (returned via default_PPmodel/default_spinModel).
      4. nothing                                          -> (None, None): the
         caller then evaluates straight from the analytic Zunger PPparams
         (ham.buildVlocMat NN_locbool=False).

    `atomPPOrder` fixes the column order of the returned model output.
    `default_PPmodel`/`default_spinModel` are the NN modules created by setNN in
    main(); they are only loaded-from-file and returned for source 3.

    Returns (PPmodel, spinModel). spinModel is None unless the run is spin-
    polarized (tot_magnetization != 0) AND a spin field could be constructed.
    """
    magnetic = NNConfig.get('tot_magnetization', 0.0) != 0

    def p(name):
        return os.path.join(inputsFolder, name)

    # ---- source 1: q-space table -----------------------------------------
    if os.path.exists(p(QSPACE_SPIN_FILE)) or os.path.exists(p(QSPACE_FILE)):
        if magnetic and os.path.exists(p(QSPACE_SPIN_FILE)):
            print(f"\n[eval_bands] Reading SPIN-POLARIZED q-space potential "
                  f"{QSPACE_SPIN_FILE} (no training).")
            x, V0, b = _spin_V0_and_b(p(QSPACE_SPIN_FILE), atomPPOrder)
            if V0 is None:
                # spin file held only b; read V0 from the base q-space file.
                if not os.path.exists(p(QSPACE_FILE)):
                    raise ValueError(
                        f"{QSPACE_SPIN_FILE} provides only the spin field b(q); "
                        f"also provide {QSPACE_FILE} for the spin-independent V0(q).")
                x, V0 = _load_table(p(QSPACE_FILE), atomPPOrder, quantity='v')
            PPmodel = TabulatedLocalPP(x, V0)
            spinModel = TabulatedLocalPP(x, b)
            return PPmodel, spinModel

        print(f"\n[eval_bands] Reading q-space potential {QSPACE_FILE} (no training).")
        x, V0 = _load_table(p(QSPACE_FILE), atomPPOrder, quantity='v')
        PPmodel = TabulatedLocalPP(x, V0)
        if magnetic:
            print(f"\tWARNING [eval_bands]: tot_magnetization != 0 but no "
                  f"{QSPACE_SPIN_FILE} found; evaluating with zero spin field "
                  f"(V_up == V_down).")
        return PPmodel, None

    # ---- source 2: real-space table (FT to q-space) ----------------------
    if os.path.exists(p(RSPACE_SPIN_FILE)) or os.path.exists(p(RSPACE_FILE)):
        q_grid = _q_grid_from_config(NNConfig)
        if magnetic and os.path.exists(p(RSPACE_SPIN_FILE)):
            print(f"\n[eval_bands] Reading SPIN-POLARIZED real-space potential "
                  f"{RSPACE_SPIN_FILE} and Fourier-transforming to q-space (no training).")
            r, V0r, br = _spin_V0_and_b(p(RSPACE_SPIN_FILE), atomPPOrder)
            _assert_uniform_grid(r, p(RSPACE_SPIN_FILE))
            if V0r is None:
                if not os.path.exists(p(RSPACE_FILE)):
                    raise ValueError(
                        f"{RSPACE_SPIN_FILE} provides only the spin field b(r); "
                        f"also provide {RSPACE_FILE} for the spin-independent V0(r).")
                r, V0r = _load_table(p(RSPACE_FILE), atomPPOrder, quantity='v')
                _assert_uniform_grid(r, p(RSPACE_FILE))
            V0q = rSpace_table_to_qSpace(r, V0r, q_grid)
            bq = rSpace_table_to_qSpace(r, br, q_grid)
            return TabulatedLocalPP(q_grid, V0q), TabulatedLocalPP(q_grid, bq)

        print(f"\n[eval_bands] Reading real-space potential {RSPACE_FILE} and "
              f"Fourier-transforming to q-space (no training).")
        r, V0r = _load_table(p(RSPACE_FILE), atomPPOrder, quantity='v')
        _assert_uniform_grid(r, p(RSPACE_FILE))
        V0q = rSpace_table_to_qSpace(r, V0r, q_grid)
        if magnetic:
            print(f"\tWARNING [eval_bands]: tot_magnetization != 0 but no "
                  f"{RSPACE_SPIN_FILE} found; evaluating with zero spin field.")
        return TabulatedLocalPP(q_grid, V0q), None

    # ---- source 3: saved NN model ----------------------------------------
    if os.path.exists(p('init_PPmodel.pth')):
        if default_PPmodel is None:
            raise ValueError(
                "init_PPmodel.pth present but no NN module was provided to load it "
                "into (default_PPmodel is None).")
        print(f"\n[eval_bands] Loading saved NN model init_PPmodel.pth (no training).")
        default_PPmodel.load_state_dict(torch.load(p('init_PPmodel.pth')))
        default_PPmodel.eval()
        spinModel = None
        if magnetic and os.path.exists(p('init_spinModel.pth')) and default_spinModel is not None:
            print(f"[eval_bands] Loading saved spin field init_spinModel.pth.")
            default_spinModel.load_state_dict(torch.load(p('init_spinModel.pth')))
            default_spinModel.eval()
            spinModel = default_spinModel
        return default_PPmodel, spinModel

    # ---- source 4: nothing -> analytic Zunger PPparams -------------------
    print(f"\n[eval_bands] No tabulated potential or saved model found in "
          f"{inputsFolder}; evaluating directly from the analytic Zunger PPparams "
          f"(model=None path).")
    return None, None


def run_eval_bands_only(inputsFolder, resultsFolder, NNConfig, hams, systems,
                        cachedMats_info, atomPPOrder, default_PPmodel=None,
                        default_spinModel=None, PPparams=None):
    """Evaluate (and write) the band structure from the initialized local
    potential with NO training, then return the loss tensor.

    This is the orchestration behind `eval_bands_only = 1`: it builds the
    local-potential model(s) via build_eval_only_models, runs NN_train.evalBS_noGrad
    (which sets NN_locbool, diagonalizes with no grad, and writes the band
    structure + plot), and dumps the potential actually used. Output files
    are named evalBS_* (not the legacy initZunger_*):

        evalBS_qSpace_pot.dat        q-space V0(q) (spin-averaged local PP)
        evalBS_qSpace_pot_spin.dat   q-space V0/b/Vup/Vdn (spin-polarized only)
        evalBS_pot_<atom>.dat        real-space V0(r) per atom type
        evalBS_pot_up_<atom>.dat     real-space V_up(r) per atom (spin-polarized)
        evalBS_pot_down_<atom>.dat   real-space V_down(r) per atom (spin-polarized)
        evalBS_pot_spin.dat          bundled real-space V0/b/Vup/Vdn table

    The real-space files are what the filter code consumes. `PPparams` supplies
    the per-type long-range Coulomb coefficient (index 4) that buildVlocMat adds
    on top of the tabulated short-range form factor; it is required to write a
    real-space potential consistent with the one actually diagonalized.
    """
    # Imported here (not at module top) to keep utils.eval_bands importable from
    # lightweight contexts/tests without pulling in the full training stack.
    from .NN_train import evalBS_noGrad, write_PP_qSpace, write_PP_qSpace_spin
    from .pp_func import realSpacePot, write_PP_rSpace_spin
    import scipy.special as scp

    if NNConfig.get('local_env_corr', 0):
        raise ValueError(
            "eval_bands_only does not support local_env_corr (LSD) potentials: the "
            "tabulated/saved local potential is taken as the full per-type form "
            "factor. Set local_env_corr = 0, or fold the environment correction "
            "into the supplied potential.")

    PPmodel, spinModel = build_eval_only_models(
        inputsFolder, atomPPOrder, NNConfig,
        default_PPmodel=default_PPmodel, default_spinModel=default_spinModel)

    print("\n" + "#" * 40)
    print("EVAL-ONLY: evaluating band structure from the initialized local "
          "potential (no training).")
    BSplotFilename = f'{resultsFolder}evalBS_plotBS.pdf'
    totalMSE = evalBS_noGrad(PPmodel, BSplotFilename, 'Eval BS', NNConfig, hams,
                             systems, cachedMats_info, writeBS=True,
                             resultsFolder=resultsFolder, spinModel=spinModel)
    print(f"EVAL-ONLY: band structure(s) written to "
          f"{resultsFolder}evalBS_BS_sys*.dat and {BSplotFilename}.")

    # Dump the local potential actually used, for the record. When the model is
    # the analytic-Zunger path (PPmodel is None) there is no tabulated model to
    # serialize, so skip.
    if PPmodel is not None:
        qmax = float(NNConfig.get('qmax', 40.0))
        nQGrid = int(NNConfig.get('nQGrid', 4096))
        write_PP_qSpace(f'{resultsFolder}evalBS_qSpace_pot.dat', PPmodel,
                        atomPPOrder, qmax=qmax, nQGrid=nQGrid)

        # Real-space local potential(s) for the filter code. The tabulated/NN
        # model holds the SHORT-RANGE form factor; buildVlocMat adds the analytic
        # long-range Coulomb tail (lr_coeff * erf(0.2 r)/r, lr_coeff =
        # PPparams[atom][4]), so we add the identical tail here to reproduce the
        # potential that was actually diagonalized. If a supplied table was
        # already the full potential, its lr_coeff should be 0 (see module docs),
        # and then no tail is added -- consistent by construction.
        nRGrid = int(NNConfig.get('nRGrid', nQGrid))
        Rmax = float(NNConfig.get('Rmax', 300.0))
        LRgamma = 0.2
        if PPparams is None:
            print("\tWARNING [eval_bands]: PPparams not provided; writing the "
                  "real-space potential WITHOUT the long-range Coulomb tail. "
                  "This is correct only if every atom type's lr_coeff is 0.")
        qGrid = torch.linspace(0.0, qmax, nQGrid)
        V0_q = PPmodel(qGrid.view(-1, 1))
        for iAtom, atom in enumerate(atomPPOrder):
            (vr, V0_r) = realSpacePot(qGrid, V0_q[:, iAtom].view(-1), nRGrid, Rmax)
            lr_coeff = PPparams[atom][4] if PPparams is not None else 0.0
            V0_r = V0_r.clone()
            V0_r[1:] += lr_coeff * scp.erf(LRgamma * vr[1:]) / vr[1:]
            V0_r[0] += lr_coeff * scp.erf(LRgamma * 1e-10) / 1e-10
            pot = torch.cat((vr, V0_r), dim=1).detach().numpy()
            np.savetxt(f'{resultsFolder}evalBS_pot_{atom}.dat', pot,
                       delimiter='    ', fmt='%e')

        if spinModel is not None:
            write_PP_qSpace_spin(f'{resultsFolder}evalBS_qSpace_pot_spin.dat',
                                 PPmodel, spinModel, atomPPOrder,
                                 qmax=qmax, nQGrid=nQGrid)
            # Real-space V_up(r)/V_down(r), per-atom + bundled, same grid as
            # evalBS_pot_<atom>.dat above.
            pp = PPparams if PPparams is not None else {
                a: [0.0, 0.0, 0.0, 0.0, 0.0] for a in atomPPOrder}
            write_PP_rSpace_spin(atomPPOrder, PPmodel, spinModel, qmax, nQGrid,
                                 nRGrid, f'{resultsFolder}evalBS_pot', pp,
                                 Rmax=Rmax, LRgamma=LRgamma)
    return totalMSE
