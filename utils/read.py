import torch
import numpy as np
import os
import multiprocessing as mp

from .constants import *
from .nn_models import *
from .local_structure_correction import compute_Pb_descriptors, compute_Cs_descriptors, compute_halide_descriptors, retAllImageDist, cutoff_fc, cutoff_fc_prime

torch.set_default_dtype(torch.float64)

def read_NNConfigFile(filename, resultsFolder):
    """
    This read function is able to skip empty lines, 
    able to ignore comments after # sign, 
    and not all keys are required. 
    """

    # Set default values for required keywords
    config = init_critical_NNconfig()
    config['init_Zunger_num_epochs'] = 0
    config['init_LSD_num_epochs'] = 0
    config['init_LSD_force_retrain'] = 0
    config['mc_bool'] = False
    config['max_num_epochs'] = 0
    # Pseudopotential output grids (shared by write_PP_qSpace and
    # FT_converge_and_write_pp so qSpace_pot.dat and final_pot_q match).
    config['Rmax']   = 30.0     # real-space cutoff (Bohr) for realSpacePot
    config['qmax']   = 40.0     # q-space grid extent (a.u.^-1)
    config['nQGrid'] = 4096     # number of q-space grid points
    config['nRGrid'] = 4096     # number of real-space grid points
    # LSD pre-training device control
    config['init_LSD_device'] = 'auto'          # 'auto' | 'cpu' | 'cuda' | 'cuda:N'
    config['init_LSD_parallel_atoms'] = False   # train atom-type nets 1-per-GPU
    config['init_LSD_dtype'] = 'float32'        # training precision; net restored to float64 after
    config['init_LSD_scheduler'] = 'cosine'     # 'cosine' (anneal lr->floor) | 'exponential'
    config['init_LSD_eta_min_frac'] = 1e-3      # cosine lr floor as fraction of init_LSD_optimizer_lr
    config['init_LSD_normalize'] = True         # standardize LSD net inputs (descriptors, q)
    config['init_LSD_train_space'] = 'qspace'    # LSD pretraining target: 'qspace' (pot_q_*, Delta v(q)) | 'rspace' (pot_r_*, Delta v(r))
    config['descriptor_backend'] = 'mace'       # 'handcrafted' | 'mace' (MACE-MP-0 invariants)
    config['pool_initSO'] = 0
    config['pool_initNL'] = 0
    # SO/NL matrix initialization parallelism. When num_cores>0, the per-k-point
    # integrals are parallelized with OpenMP-style shared-memory threads (the
    # numpy/scipy integral kernels release the GIL). This is the default because
    # it needs no per-worker copy of the Hamiltonian and no pickling, so it is
    # both faster and far lower-memory than the legacy mp.Pool path. Set
    # init_threads = 0 to fall back to the process-pool path (pool_initSO/NL).
    config['init_threads'] = True
    config['force_retrain'] = 0
    # Evaluate the band structure directly from an initialized local potential and
    # STOP -- no band-structure fitting. The potential source is auto-detected in
    # the inputs folder (see utils.eval_bands.build_eval_only_models): a tabulated
    # q-space potential (init_qSpace_pot.par), a tabulated real-space potential
    # (init_rSpace_pot.par, Fourier-transformed in-code), a saved NN
    # (init_PPmodel.pth), or -- if none -- the analytic Zunger PPparams. Spin-
    # polarized tables (V_up=V0+b, V_down=V0-b) are supported via the *_spin files
    # when tot_magnetization != 0.
    config['eval_bands_only'] = 0
    # Gradient-based training of the spin-orbit / non-local prefactors stored in
    # PPparams (indices 5=SOC, 6=NL1, 7=NL2). When 'nonlocal_grad' is on, these
    # scalars are made autograd leaves and optimized alongside the local NN.
    config['nonlocal_grad'] = False
    # Low-memory mode. Type-grouping of the SO/NL cache (one matrix per atom type
    # rather than per atom; exactly equivalent, far less RAM when atoms share a
    # type) is now ALWAYS on. This flag now toggles the DISK cache: when on, the
    # per-k-point SO/NL matrices are written to .npy files under './mat_cache_dir/'
    # (labeled by the job tag) and loaded one k-point at a time, instead of being
    # held resident in shared memory for the whole run. Trades a disk read per
    # k-point for a large drop in peak cache RAM.
    config['low_mem'] = False
    # Stash the results folder so downstream consumers (e.g. the Hamiltonian's
    # mat_cache_dir default) can read it straight off NNConfig without the caller
    # having to set it separately.
    config['resultsFolder'] = resultsFolder
    # Directory (relative to the working directory) for the low_mem disk cache.
    config['mat_cache_dir'] = f'{resultsFolder}mat_cache'
    # Group the SO/NL cache by atom type (default, exact + low RAM). Set to 0 only
    # to fall back to the legacy one-matrix-per-atom storage (e.g. for the
    # equivalence regression test, or hypothetical site-resolved prefactors).
    config['group_by_type'] = True
    # Value-based SO/NL grouping. When on, atoms are grouped by their SO/NL
    # prefactors (PPparams indices 5=SOC, 6=NL1, 7=NL2) rather than by type label,
    # so atoms that carry DISTINCT labels (to learn different LOCAL potentials) but
    # share the same non-local/spin-orbit potential (e.g. Br0..Brn) collapse into a
    # single cached matrix. A group whose prefactors are all zero (e.g. Cs) is left
    # as a zero matrix and never integrated. Incompatible with nonlocal_grad (which
    # trains each label's prefactors independently). Off by default (preserves the
    # legacy per-label grouping).
    config['group_by_nonlocal'] = False
    # Tolerance for matching prefactor triples (value grouping) and for the
    # all-zero test (zero-matrix shortcut).
    config['nonlocal_group_tol'] = 1e-8

    with open(filename, 'r') as file:
        for line in file:
            stripped = line.split('#')[0].strip()   # drop inline AND full-line comments first
            if not stripped or '=' not in stripped: # skip blank and comment-only lines
                continue
            if '=' in stripped:
                key, value = stripped.split('=', 1) # split on first '=' only
                key = key.strip()
                value = value.strip()
                if key in ['SHOWPLOTS', 'separateKptGrad', 'checkpoint', 'SObool', 'NLbool', 'cacheSO', 'memory_flag', 'runtime_flag', 'init_Zunger_printGrad', 'init_LSD_force_retrain', 'printGrad', 'mc_bool', 'smooth_reorder', 'eigvec_reorder', 'local_env_corr', 'init_LSD_parallel_atoms', 'init_LSD_normalize', 'nonlocal_grad', 'low_mem', 'group_by_type', 'group_by_nonlocal', 'init_threads', 'partial_eig', 'irrep_loss', 'irrep_diagnostic', 'eval_bands_only']:
                    config[key] = bool(int(value))
                elif key in ['nSystem', 'num_cores', 'num_threads', 'pool_initSO', 'pool_initNL', 'init_Zunger_num_epochs', 'init_Zunger_plotEvery', 'init_LSD_num_epochs', 'init_LSD_plot_every', 'init_LSD_scheduler_step', 'max_num_epochs', 'plotEvery', 'schedulerStep', 'patience', 'perturbEvery', 'mc_iter', 'pre_adjust_moves', 'mc_perturb_mode', 'nQGrid', 'nRGrid', 'penalize_mag_nr', 'LSDmodel_n_freq']:
                    config[key] = int(value)
                elif key in ['PPmodel_decay_rate', 'PPmodel_decay_center', 'PPmodel_gaussian_std', 'LSDmodel_decay_rate', 'LSDmodel_decay_center', 'LSDmodel_gaussian_std', 'LSDmodel_osc_alpha', 'LSDmodel_f_min', 'LSDmodel_f_max', 'init_Zunger_optimizer_lr', 'init_LSD_optimizer_lr', 'optimizer_lr', 'LSD_optimizer_lr', 'init_Zunger_scheduler_gamma', 'init_LSD_scheduler_gamma', 'scheduler_gamma', 'LSD_scheduler_gamma', 'sgd_momentum', 'adam_beta1', 'adam_beta2', 'mc_percentage', 'mc_beta', 'pre_adjust_stepSize', 'pre_adjust_LSD_step_size', 'penalize_starting', 'penalize_lambda', 'penalize_mag_threshold', 'penalize_mag_lambda', 'penalize_mag_rmax', 'Rmax', 'qmax', 'init_LSD_eta_min_frac', 'tot_magnetization', 'nonlocal_grad_lr', 'nonlocal_grad_scheduler_gamma', 'nonlocal_group_tol', 'irrep_lambda', 'irrep_degen_tol']:
                    config[key] = float(value)
                elif key in ['hiddenLayers', 'LSD_hiddenLayers', 'LSD_N_hiddenLayers', 'nonlocal_grad_indices']:
                    config[key] = [int(x) for x in value.split()]
                elif key in ['PPmodel_scale']: 
                    config[key] = [float(x) for x in value.split()]
                else:
                    config[key] = value

    # The non-local potential (l=1 projector) can be evaluated independently of
    # the spin-orbit potential via 'NLbool'. For backward compatibility, if the
    # user does not specify 'NLbool', it defaults to the value of 'SObool' (the
    # legacy behavior, where the non-local potential was only ever built when
    # spin-orbit coupling was enabled).
    if 'NLbool' not in config:
        config['NLbool'] = config.get('SObool', False)

    # Warning messages to address 1) input conflicts, 2) missing inputs, before running into errors.
    print("All settings: ")

    if ('PPmodel' not in config) or ('nSystem' not in config) or ('hiddenLayers' not in config): 
        raise ValueError("One or more required parameters are missing: 'PPmodel', 'nSystem', 'hiddenLayers'.")
    
    if (config["checkpoint"]==1) and (config["separateKptGrad"]==1): 
        print("\tWARNING: Both checkpoint and separateKptGrad are turned on. \n")
    elif (config["checkpoint"]==1) and (config["separateKptGrad"]==0):
        print("\tWARNING: Using checkpointing! Please use this as a last resort, only for pseudopotential fitting where memory limit is a major issue. The code will run slower due to checkpointing. \n")
    elif (config["checkpoint"]==0) and (config["separateKptGrad"]==1): 
        print("\tUsing separateKptGrad. This can decrease the peak memory load during the fitting code.")

    _nthr_desc = "AUTO" if config['num_threads'] <= 0 else str(config['num_threads'])
    if (config['num_cores']==0):
        print(f"\tNo k-point multiprocessing (serial). Lin. alg. threads/process = {_nthr_desc}.")
    else:
        print(f"\tUsing num_cores = {config['num_cores']} k-point worker processes, lin. alg. threads/process = {_nthr_desc}.")
        print(f"\tThe num_cores x threads budget is tiled within the node (see [threads] line below); no oversubscription.")

    if config['memory_flag']: 
        print("\nWARNING: MEMORY_FLAG is ON. Please check to make sure that the script is run with:\n\tmprof run --output <mem_output_file> main.py <inputsFolder> <resultsFolder>\n\tmprof plot -o <mem_plot_file> <mem_output_file>\n")
    print("\nRUNTIME_FLAG is ON") if config['runtime_flag'] else None

    if ('penalize_mag_threshold' in config) and (config['penalize_mag_threshold'] > 100.0):
        print("\tWARNING: 'penalize_mag_threshold' is above 100. Extremely large values can cause numerical instability in the current mag_penalty implementation.\n")

    if config['init_Zunger_num_epochs']>0:
        if ('init_Zunger_plotEvery' not in config) or ('init_Zunger_optimizer_lr' not in config) or ('init_Zunger_scheduler_gamma' not in config): 
            raise ValueError("'init_Zunger_num_epochs'>0. But some required parameters for init_Zunger are missing.")

    if config['mc_bool']:
        if ('mc_iter' not in config) or ('mc_percentage' not in config) or ('mc_beta' not in config):
            raise ValueError("Input error: 'mc_iter', 'mc_percentage', and 'mc_beta' must be specified when 'mc_bool' is True.")

    if config.get('tot_magnetization', 0.0) != 0 and config['mc_bool']:
        raise NotImplementedError("Spin-polarized local potential (tot_magnetization != 0) "
                                  "is not wired through the Monte-Carlo path (mc_bool). Use gradient training.")

    if ('max_num_epochs' in config) and (config['max_num_epochs']>0): 
        if config['mc_bool']: 
            raise ValueError("Both doing Monte Carlo ('mc_bool') and doing NN training ('max_num_epochs'). This combination is invalid. Please use the 'perturbEvery' keyword if training + random perturbation is desired. ")
        config['mc_bool'] = False
        if ('plotEvery' not in config) or ('schedulerStep' not in config) or ('optimizer_lr' not in config) or ('scheduler_gamma' not in config): 
            raise ValueError("Missing required keys when 'max_num_epochs' > 0: 'plotEvery', 'schedulerStep', 'optimizer_lr', 'scheduler_gamma'")
        if ('patience' not in config): 
            config['patience'] = config['max_num_epochs']+1
        if ('perturbEvery' not in config): 
            config['perturbEvery'] = -1
            
    print_job_settings(config)

    print()
    return config


def print_job_settings(config):
    """
    Print a concise, human-readable summary of the job settings to stdout so that
    it is easy to see, for each run, which flags are on. Called at the end of
    read_NNConfigFile() once every input has been parsed (and defaults filled in).

    The Hamiltonian section reports the spin-orbit (SObool) and non-local (NLbool)
    switches independently, along with the derived `spinor` state: spinors are
    required only by spin-orbit coupling OR a finite total magnetization, NOT by
    the (block-diagonal) non-local potential. See Hamiltonian.__init__ in ham.py.
    """
    def onoff(x):
        return "ON " if x else "off"

    SObool = bool(config.get('SObool', False))
    NLbool = bool(config.get('NLbool', False))
    tot_mag = config.get('tot_magnetization', 0.0)
    magBool = (tot_mag != 0)
    spinor = SObool or magBool

    line = "=" * 60
    print(f"\n{line}")
    print("JOB SETTINGS")
    print(line)

    print("Hamiltonian / physics:")
    print(f"\tspin-orbit (SObool)           : {onoff(SObool)}")
    print(f"\tnon-local l=1 (NLbool)        : {onoff(NLbool)}")
    print(f"\ttot_magnetization             : {tot_mag}  ({onoff(magBool)})")
    print(f"\t-> spinor Hamiltonian (2*nbv) : {onoff(spinor)}"
          f"  [from SObool or tot_magnetization != 0]")
    print(f"\tlocal env. corr. (local_env_corr): {onoff(config.get('local_env_corr', False))}")
    print(f"\tcacheSO                       : {onoff(config.get('cacheSO', True))}")

    print("Run mode:")
    print(f"\tinit_Zunger_num_epochs        : {config.get('init_Zunger_num_epochs', 0)}")
    print(f"\tinit_LSD_num_epochs           : {config.get('init_LSD_num_epochs', 0)}")
    print(f"\tmax_num_epochs (NN training)  : {config.get('max_num_epochs', 0)}")
    print(f"\tmonte carlo (mc_bool)         : {onoff(config.get('mc_bool', False))}")
    print(f"\tperturbEvery                  : {config.get('perturbEvery', -1)}")

    print("Parallelization:")
    print(f"\tnum_cores                     : {config.get('num_cores', 0)}")
    print(f"\tnum_threads                   : {config.get('num_threads', 1)}")
    print(f"\tpool_initSO / pool_initNL     : {config.get('pool_initSO', 0)} / {config.get('pool_initNL', 0)}")

    print("Misc:")
    print(f"\tcheckpoint                    : {onoff(config.get('checkpoint', False))}")
    print(f"\tseparateKptGrad               : {onoff(config.get('separateKptGrad', False))}")
    print(f"\truntime_flag / memory_flag    : {onoff(config.get('runtime_flag', False))} / {onoff(config.get('memory_flag', False))}")
    if config.get('partial_eig', False):
        print(f"\tpartial_eig                   : ON (driver={config.get('partial_eig_driver', 'evr')})")
    else:
        print(f"\tpartial_eig                   : OFF (full eigvalsh)")
    print(line)


def init_critical_NNconfig():
    config = {}
    config['runtime_flag'] = False
    config['memory_flag'] = False
    config['checkpoint'] = False
    config['num_cores'] = 0
    # Linear-algebra threads per process (eigensolve/BLAS). 0 == AUTO: the thread
    # budget is split evenly across the num_cores k-point workers (capped at the
    # eigensolve's useful range) so num_cores*threads stays within the node. A
    # positive value pins it explicitly (still clamped to avoid oversubscription).
    # See utils/threads.py (plan_blas_threads).
    config['num_threads'] = 0
    config['init_threads'] = True   # OpenMP-style shared-memory threads for SO/NL init
    # Partial eigensolver for the band-structure loss (lowest ~nBands states only).
    # Off by default (full torch.linalg.eigvalsh). See utils/partial_eig.py.
    config['partial_eig'] = False
    config['partial_eig_driver'] = 'evr'
    config['SHOWPLOTS'] = False
    config['separateKptGrad'] = True
    config['SObool'] = False
    config['NLbool'] = False   # independent switch for the non-local (l=1) potential;
                               # defaults to SObool's value (here False) for legacy behavior
    config['cacheSO'] = True
    config['local_env_corr'] = False
    config['tot_magnetization'] = 0.0   # 0 -> spin-unpolarized; nonzero -> spin-polarized
                                        # local PP (up/down feel different learned potentials)

    config['smooth_reorder'] = False
    config['eigvec_reorder'] = False
    return config

def read_ParamSteps(atomPPOrder, paramStepsFilePath):
    paramSteps = {}
    anyFile = 0
    for atomType in atomPPOrder:
        file_path = f"{paramStepsFilePath}{atomType}ParamSteps.par"
        if os.path.isfile(file_path):
            anyFile += 1
            with open(file_path, 'r') as file:
                steps = [float(line.strip()) for line in file]
                assert len(steps) == 9 or len(steps) == 5
                paramSteps[atomType] = steps
    if anyFile == 0:
        paramSteps = None
    elif anyFile != len(atomPPOrder):
        raise ValueError("must supply a paramStep file for each atom type")
    
    return paramSteps

def read_PPparams(atomPPOrder, paramsFilePath): 
    PPparams = {}
    totalParams = torch.empty(0,9, dtype=torch.float64) # see the readme for definition of all 9 params.
                                   # They are not all used in this test. Only
                                   # params 0-3,5-7 are used (local pot, SOC,
                                   # and nonlocal, no long range or strain)
    for atomType in atomPPOrder:
        file_path = f"{paramsFilePath}{atomType}Params.par"
        if os.path.isfile(file_path):
            with open(file_path, 'r') as file:
                a = torch.tensor([float(line.strip()) for line in file], dtype=torch.float64)
            totalParams = torch.cat((totalParams, a.unsqueeze(0)), dim=0)
            PPparams[atomType] = a
        else:
            raise FileNotFoundError("Error: File " + file_path + " cannot be found. This atom cannot be initialized. ")
    return PPparams, totalParams


def read_LSDparams(atomPPOrder, nBasis, paramsFilePath): 
    # nBasis is the number of radial functions chosen for the local-structure dependent correction
    LSDparams = {}
    totalParams = torch.empty(0, nBasis, dtype=torch.float64)
    for atomType in atomPPOrder:
        file_path = f"{paramsFilePath}{atomType}LSDParams.par"
        if os.path.isfile(file_path):
            with open(file_path, 'r') as file:
                a = torch.tensor([float(line.strip()) for line in file], dtype=torch.float64)
            totalParams = torch.cat((totalParams, a.unsqueeze(0)), dim=0)
            LSDparams[atomType] = a
        else:
            raise FileNotFoundError("Error: File " + file_path + " cannot be found. This atom cannot be initialized. ")
    return LSDparams, totalParams

class BulkSystem:
    def __init__(self, scale=1.0, unitCellVectors_unscaled=None, atomTypes=None, atomPos_unscaled=None, kpts_recipLatVec=None, expBandStruct=None, nBands=16, maxKE=5, BS_plot_center=-5.0, BS_plot_CBVB_range=10.0, BS_plot_CBVB_range_zoom=5.0, systemName='No_Name'):
        if unitCellVectors_unscaled is None:
            unitCellVectors_unscaled = torch.zeros(3, 3)
        if atomTypes is None:
            atomTypes = np.array([])
        if atomPos_unscaled is None:
            atomPos_unscaled = torch.zeros(3)
        if kpts_recipLatVec is None:
            kpts_recipLatVec = torch.zeros(3)
        if expBandStruct is None:
            expBandStruct = torch.zeros(0)
            
        self.scale = scale
        self.unitCellVectors = unitCellVectors_unscaled * self.scale
        self.atomTypes = atomTypes
        self.atomPos = atomPos_unscaled @ self.unitCellVectors
        
        #self.kpts = kpts_recipLatVec @ self.getGVectors()
        self.expBandStruct = expBandStruct
        self.kptDistInputs = None
        self.nBands = nBands
        self.maxKE = maxKE
        self.expCouplingBands = None
        self.expCouplingWeights = None
        self.bandWeights = None
        self.expEffMasses = None 
        self.effMassWeights = None
        self.BS_plot_center = BS_plot_center
        self.BS_plot_CBVB_range = BS_plot_CBVB_range
        self.BS_plot_CBVB_range_zoom = BS_plot_CBVB_range_zoom
        self.systemName = systemName
        self.fit_defPot = False
        self.defPotSpin = None
        self.fit_eph = False
        self.fit_eff_masses = False
        self.relE_bIdx = -1

        self.G2 = None
        self.dG2_dR = None
        self.G4 = None
        self.dG4_dR = None
        
    def setInputs(self, inputFilename):
        attributes = {}
        with open(inputFilename, 'r') as file:
            for line in file:
                if '=' in line:
                    key, value = line.split('#')[0].strip().split('=')
                    key = key.strip()
                    value = value.strip()
                    if key in ['maxKE', 'BS_plot_center', 'BS_plot_CBVB_range', 'BS_plot_CBVB_range_zoom']:
                        attributes[key] = float(value)
                    elif key in ['nBands', 'idxVB', 'idxCB', 'idxGap', 'relE_bIdx']:            # nBands can be redundant
                        attributes[key] = int(float(value))
                    elif key in ['fit_defPot']: 
                        attributes[key] = bool(int(value))
                    elif key in ['fit_eph']:
                        attributes[key] = bool(int(value))
                    elif key in ['fit_eff_masses']:
                        attributes[key] = bool(int(value))
                    elif key in ['systemName']: 
                        attributes[key] = value
        vars(self).update(attributes)
        if "idxVB" in attributes:
            self.idx_vb = attributes["idxVB"]
        if "idxCB" in attributes:
            self.idx_cb = attributes["idxCB"]
        if "idxGap" in attributes:
            self.idx_gap = attributes["idxGap"]

        
    def setSystem(self, systemFilename):
        # scale, unitCellVectors_unscaled, atomTypes, atomPos
        scale = None
        cell = None
        atomTypes = []
        atomCoords = []
        with open(systemFilename, 'r') as file:
            section = None
            for line in file:
                parts = line.strip().split()
                if not parts:
                    continue  # Skip empty lines
                if parts[0] == 'scale':
                    scale = float(parts[2])
                elif parts[0] == 'cell':
                    section = 'cell'
                    cell = []
                    for _ in range(3):
                        cell_line = next(file).strip()
                        cell.append([float(x) for x in cell_line.split()])
                elif parts[0] == 'atoms':
                    section = 'atoms'
                    atomTypes = [] 
                    atomCoords = []
                elif section == 'atoms':
                    atomTypes.append([parts[0]])
                    atomCoords.append([float(parts[1]), float(parts[2]), float(parts[3])])
            
        self.scale = scale
        self.unitCellVectors = scale * torch.tensor(cell, dtype=torch.float64)
        self.atomTypes = np.array(atomTypes).flatten()
        self.atomPos = torch.tensor(atomCoords, dtype=torch.float64) @ self.unitCellVectors
        self.atomPos = self.atomPos.detach().requires_grad_(True)
        # self.systemName = ''.join(self.atomTypes)
        print("UnitCellVectors, scaled (in Bohr): ")
        print(self.unitCellVectors)
        print("atomTypes: ")
        print(self.atomTypes)
        print("AtomPos, scaled (in Bohr): ")
        print(self.atomPos)

    def set_LSDparams(self, atomPPOrder, inputsFolder):
        if self.nLSDBasis == None:
            return
        elif self.nLSDBasis:
            print("Reading in local structure dependent (LSD) corrections.\n")
            self.LSDparams, self.totalLSDParams = read_LSDparams(atomPPOrder, self.nLSDBasis, inputsFolder + "init_")
        return 
    
    def setKPointsAndWeights(self, kPointsFilename):
        with open(kPointsFilename, 'r') as file:
            data = np.loadtxt(file)
            data = np.atleast_2d(data)
            kpts = data[:, :3]
            kptWeights = data[:, 3]
            gVectors = self.getGVectors()
            
            self.kpts = torch.tensor(kpts, dtype=torch.float64) @ gVectors
            self.kptWeights = torch.tensor(kptWeights, dtype=torch.float64)
        
        # Define manual band ordering if the file "kpoints_0_orderMatrix.par" exist
        self.bandOrderMatrix = np.arange(self.nBands)[np.newaxis, :].repeat(self.getNKpts(), axis=0)
        bandOrderFilename = kPointsFilename.split(".")[0] + "_orderMatrix.par"
        if os.path.exists(bandOrderFilename):
            self.bandOrderMatrix = np.loadtxt(bandOrderFilename, dtype=int)
            print(f"NOTICE: We are reading and using the fixed order of bands from the file '{bandOrderFilename}'. ")
        else:
            print(f"Band order input file: xxx_orderMatrix.par not found... Not using manual band order input. ")
        # Ensure bandOrderMatrix is two-dimensional
        if self.bandOrderMatrix.ndim == 1:
            self.bandOrderMatrix = self.bandOrderMatrix[np.newaxis, :]

    

    def setQPointsAndWeights(self, qPointsFilename):
        with open(qPointsFilename, 'r') as file:
            data = np.loadtxt(file)
            if data.ndim == 1:
                data = data.reshape(1, -1)
            print(f"data.shape = {data.shape}")
            qpts = data[:, :3]
            qptWeights = data[:, 3]
            gVectors = self.getGVectors()
            
            self.qpts = torch.tensor(qpts, dtype=torch.float64) @ gVectors
            self.qptWeights = torch.tensor(qptWeights, dtype=torch.float64)
        

    def setExpBS(self, expBSFilename):
        with open(expBSFilename, 'r') as file:
            fileContent = np.atleast_2d(np.loadtxt(file))
            self.expBandStruct = torch.tensor(fileContent[:, 1:], dtype=torch.float64)
            self.kptDistInputs = torch.tensor(fileContent[:, 0], dtype=torch.float64)

    def setExpEffMasses(self, expEffMassesFilename):
        m_eff_dat = np.loadtxt(expEffMassesFilename)
        self.expEffMasses = [m_eff_dat[0], m_eff_dat[1]]
        self.effMassWeight = m_eff_dat[2]

    def setBandWeights(self, bandWeightsFilename): 
        try:
            with open(bandWeightsFilename, 'r') as file:
                bandWeights = np.loadtxt(file)
                self.bandWeights = torch.tensor(bandWeights, dtype=torch.float64)
                if len(bandWeights) != self.nBands:
                    raise ValueError(f"Invalid number of bands in {bandWeightsFilename}, not equal to nBands input: {self.nBands}")
        except FileNotFoundError:
            print(f"File not found: {bandWeightsFilename}")
        except Exception as e:
            print(f"An error occurred while processing the file: {e}")

    def setExpCouplings(self, expCplFilename):
        # Assume the units of the values are eV! See ham.calcCouplings comment for unit details. 
        print(f"Reading reference e-ph coupling data from file. Please make sure that your inputs are in the units of eV/Bohr. ")
        #with open(expCplFilename, 'r') as fread:
        #    self.expCouplingBands = torch.tensor(np.loadtxt(fread)[:, 1:], dtype=torch.float64)

        self.expCouplingBands = {}
        self.expCouplingWeights = {}
        n_qpts = self.qpts.shape[0] if hasattr(self, "qpts") and self.qpts is not None else None
        with open(expCplFilename, 'r') as fread:
            lines = fread.readlines()
            for lidx, line in enumerate(lines):
                if "Atom idx" in line:
                    sp = line.split()
                    atomidx = int(float(sp[3]))
                    begin_block = lidx
                elif "coupling elements" in line:
                    assert lidx == begin_block+1 or lidx == begin_block+8
                    sp = line.split()
                    bandid = sp[0].split("-")[0]
                    gamma = sp[-1]
                elif "polarization" in line:
                    assert lidx in [begin_block+3, begin_block+5, begin_block+10, begin_block+12]
                    gamma = line.split()[-1]

                else:
                    # numerical data read in this block

                    # first work out numerical value of gamma
                    if gamma == 'x' or gamma == 0:
                        gamma = 0
                    elif gamma == 'y' or gamma == 1:
                        gamma = 1
                    elif gamma == 'z' or gamma == 2:
                        gamma = 2
                    else:
                        raise ValueError("unexpected value of gamma")
                    
                    sp = line.split()
                    for qidx in range(len(sp)):
                        self.expCouplingBands[(atomidx, gamma, qidx, bandid)] = float(sp[qidx])
                        

    def setExpDefPot(self, expDefPotFilename, version='v2'):
        """Load the target (experimental) deformation-potential file for one system.

        The file lists, one row per fitted deformation potential, the pair of band
        extrema (a "VB" and a "CB" state) whose gap is tracked as the lattice is
        hydrostatically strained. The deformation potential is derived from how that
        gap changes between the relaxed cell and a uniformly scaled cell (see
        Hamiltonian.calcDefPots).

        version='v1' (legacy):
            A 2-line text file holding a single scalar per line:
                line 1 -> absolute VBM deformation potential
                line 2 -> absolute CBM deformation potential
            Parsed into self.expDefPots = [VBM, CBM]. No k-point/band/spin control.

        version='v2' (current): a whitespace-delimited table (np.loadtxt) with either
        7 or 9 columns. A single-row file is allowed. All k-point and band indices are
        0-based.

            7-column layout (spin-unpolarized):
                kidx_VB  bidx_VB  kidx_CB  bidx_CB  latConst_ratio  defPot_gap  weight

            9-column layout (spin-polarized): inserts a spin channel after each band
            index to say which spin sector the extremum lives in:
                kidx_VB  bidx_VB  spin_VB  kidx_CB  bidx_CB  spin_CB  latConst_ratio  defPot_gap  weight

            Columns:
                kidx_VB / kidx_CB  : index into the k-point list of the VB / CB state
                bidx_VB / bidx_CB  : 0-based band index of the VB / CB state
                spin_VB / spin_CB  : spin channel of that band, 0=up, 1=down
                                     (9-col only; ignored physically unless the run is
                                      spin-polarized without SOC, see below)
                latConst_ratio     : linear lattice-constant scale of the strained cell
                                     (a_def / a_org); the deformed Hamiltonian is built
                                     with this ratio.
                defPot_gap         : target deformation potential value for this pair
                weight             : per-entry weight applied in the fit loss

        The spin columns matter only for a spin-polarized (spin-unrestricted) run with
        no spin-orbit coupling. There the spectrum is spin-doubled and returned
        interleaved as [up0, dn0, up1, dn1, ...], so band n of spin s sits at index
        2*n + s; Hamiltonian.calcDefPots uses spin_VB/spin_CB to pick the right sector.
        In a spin-unpolarized run (or with SOC, where the spinor spectrum already
        carries spin), the spin columns are not applied and a 9-column file collapses
        to the same result as the equivalent 7-column file. self.defPotSpin stores the
        per-entry [spin_VB, spin_CB] integers (or None for a 7-column file).
        """
        if version == 'v1':
            with open(expDefPotFilename, 'r') as fread:
                lines = fread.readlines()
                assert len(lines) == 2
                self.expDefPots = np.array([0.0, 0.0])
                self.expDefPots[0] = float(lines[0]) # VBM
                self.expDefPots[1] = float(lines[1]) # CBM

        elif version == 'v2':
            data = np.loadtxt(expDefPotFilename)
            if data.ndim == 1:
                data = data.reshape(1, -1)

            # Two accepted layouts (all indices 0-based):
            #   7 cols: kidx_VB bidx_VB kidx_CB bidx_CB latConst_ratio defPot_gap weight
            #   9 cols: kidx_VB bidx_VB spin_VB kidx_CB bidx_CB spin_CB latConst_ratio defPot_gap weight
            # The spin columns (0=up, 1=down) select the spin channel of each band
            # extremum and are only meaningful in a spin-polarized run; they collapse
            # to the canonical 7-column layout used everywhere downstream.
            assert data.shape[1] in (7, 9), (
                "expDefPot must have 7 columns [kidx_VB bidx_VB kidx_CB bidx_CB "
                "latConst_ratio defPot_gap weight] or 9 columns with spin channels "
                "[kidx_VB bidx_VB spin_VB kidx_CB bidx_CB spin_CB latConst_ratio "
                "defPot_gap weight] (spin: 0=up, 1=down).")
            if data.shape[1] == 9:
                self.defPotSpin = data[:, [2, 5]].astype(int)
                data = data[:, [0, 1, 3, 4, 6, 7, 8]]
            else:
                self.defPotSpin = None

            assert np.all(data[:, :4] == data[:, :4].astype(int)), "First 4 columns (kidx_VB bidx_VB kidx_CB bidx_CB) must be integers."
            # Convert the first 4 columns to int to safely use them as indices later.
            data[:, :4] = data[:, :4].astype(int)

            self.defPotInfo = data
            # print(self.defPotInfo)


    def getCellVolume(self): 
        return float(torch.dot(self.unitCellVectors[0], torch.linalg.cross(self.unitCellVectors[1], self.unitCellVectors[2])))
    
    def getNAtoms(self):
        return len(self.atomTypes)
    
    def getNAtomTypes(self):
        # this could be generalized if we want the same element in different
        # chemical environments to have different potentials. This should
        # return the number of different potentials we have. This 
        # generalization could also be accomplished by using different labels
        # in the input files, e.g. "Cd1, Cd2".
        return len(np.unique(self.atomTypes))
    
    def getGVectors(self):
        cellVolume = self.getCellVolume()
        prefactor = 2 * np.pi / cellVolume
        # print(f'cellVolume = {cellVolume}')
        # print(f'prefactor = {prefactor}')
        gVector1 = prefactor * torch.linalg.cross(self.unitCellVectors[1], self.unitCellVectors[2])
        gVector2 = prefactor * torch.linalg.cross(self.unitCellVectors[2], self.unitCellVectors[0])
        gVector3 = prefactor * torch.linalg.cross(self.unitCellVectors[0], self.unitCellVectors[1])
        gVectors = torch.cat((gVector1.unsqueeze(0), gVector2.unsqueeze(0), gVector3.unsqueeze(0)), dim=0).to(torch.float64)
        return gVectors
    
    def getNKpts(self): 
        return self.kpts.shape[0]
    
    def getNQpts(self):
        return self.qpts.shape[0]

    def basis(self): 
        gVectors = self.getGVectors()
        minGMag = min(torch.norm(gVectors[0]), torch.norm(gVectors[1]), torch.norm(gVectors[2]))
        numMaxBasisVectors = int(np.sqrt(2*self.maxKE) / minGMag)
    
        k = torch.arange(-numMaxBasisVectors, numMaxBasisVectors+1, dtype=torch.float64).repeat((2*numMaxBasisVectors+1)**2)
        j = torch.arange(-numMaxBasisVectors, numMaxBasisVectors+1, dtype=torch.float64).repeat_interleave((2*numMaxBasisVectors+1)).repeat((2*numMaxBasisVectors+1))
        i = torch.arange(-numMaxBasisVectors, numMaxBasisVectors+1, dtype=torch.float64).repeat_interleave((2*numMaxBasisVectors+1)**2)
        allGrid = torch.vstack((i, j, k)).T
        # transform = gVectors.T
        allBasisSet = allGrid @ gVectors
    
        row_norms = torch.norm(allBasisSet, dim=1)
        condition = (HBAR*0.5*row_norms**2 / MASS < self.maxKE)
        indices = torch.where(condition)[0]
        basisSet = allBasisSet[indices]
        
        sorting_indices = torch.argsort(basisSet[:, 2], stable=True)
        basisSet = basisSet[sorting_indices]
        sorting_indices = torch.argsort(basisSet[:, 1], stable=True)
        basisSet = basisSet[sorting_indices]
        sorting_indices = torch.argsort(basisSet[:, 0], stable=True)
        basisSet = basisSet[sorting_indices]
        row_norms = torch.norm(basisSet, dim=1)
        sorting_indices = torch.argsort(row_norms[:], stable=True)
        sorted_basisSet = basisSet[sorting_indices]
        
        return sorted_basisSet
    
    def print_basisStates(self, basisStateFileName):
        sorted_basisSet = self.basis().numpy()
        norm_column = np.linalg.norm(sorted_basisSet, axis=1, keepdims=True)
        sorted_basisSet = np.hstack((sorted_basisSet, norm_column))
        
        first_column = np.arange(len(sorted_basisSet))[:, np.newaxis]
        sorted_basisSet = np.hstack((first_column, sorted_basisSet))

        np.savetxt(basisStateFileName, sorted_basisSet, fmt=['%d']+['%f']*(sorted_basisSet.shape[1]-1), delimiter='\t')
        return
    
    def compute_descriptors(self, backend='handcrafted'):
        """
        Compute per-atom structural descriptors for all atoms.
        Keeps atomPos as a torch tensor with requires_grad=True throughout
        so that gradients dNN/dR_mu can be computed via autograd.

        backend='handcrafted' (default): the analytic ORTHO_REF descriptors with
        a dN_dR autograd path (used by the band-structure stage).
        backend='mace': frozen MACE-MP-0 per-atom invariant descriptors (D=256);
        NO dN_dR (init_LSD pretraining only).

        Returns
        -------
        descriptors  : dict with keys 'Br'/'I', 'Pb', 'Cs'
                      Each value is an (N_species, n_descriptors) tensor with grad.
        atom_indices : dict with keys 'Br'/'I', 'Pb', 'Cs'
                      Each value is a (N_species,) integer tensor (no grad needed).
        """
        if str(backend).lower() == 'mace':
            from .mace_descriptors import mace_env_descriptors
            descriptors = mace_env_descriptors(self)
            self.env_descriptors = descriptors
            self.n_descr = {k: int(v.shape[1]) for k, v in descriptors.items()}
            atom_indices = {}
            for i, t in enumerate(self.atomTypes):
                atom_indices.setdefault(str(t), []).append(i)
            self.atom_indices = {k: torch.tensor(v, dtype=torch.long)
                                 for k, v in atom_indices.items()}
            # No analytic position-gradient is exposed for the frozen MACE-MP-0
            # invariants. dN_dR is left unset here (init_LSD pretraining doesn't
            # need it) and is built lazily, by finite differences, the first time
            # the e-ph coupling stage asks for it (compute_descriptor_gradients).
            self.dN_dR = None
            return descriptors, self.atom_indices

        atomPos   = self.atomPos   # already a torch tensor with requires_grad=True
        cell      = self.unitCellVectors
        nAtoms    = atomPos.shape[0]
        atomTypes = self.atomTypes
        material  = self.systemName

        # --- Precompute all image distances in torch ---
        # Build translation vectors T = n0*a + n1*b + n2*c
        ns = torch.arange(-2, 3, dtype=atomPos.dtype)
        n0, n1, n2    = torch.meshgrid(ns, ns, ns, indexing='ij')
        offsets        = torch.stack([n0.ravel(), n1.ravel(), n2.ravel()], dim=1)  # (M, 3)
        translations   = offsets @ cell                                             # (M, 3)

        # dR[i, j, m] = r_j + T_m - r_i,  shape (N, N, M, 3)
        dR_base = atomPos[None, :, :] - atomPos[:, None, :]                        # (N, N, 3)
        dR      = dR_base[:, :, None, :] + translations[None, None, :, :]         # (N, N, M, 3)
        dist    = torch.linalg.norm(dR, dim=-1)                                    # (N, N, M)

        # --- Self-interaction mask (integer indices, no grad needed) ---
        zero_image = torch.where((offsets == 0).all(dim=1))[0].item()

        self_mask = torch.zeros((nAtoms, nAtoms, dist.shape[2]), dtype=torch.bool)
        self_mask[torch.arange(nAtoms), torch.arange(nAtoms), zero_image] = True

        # --- Compute descriptors per species ---
        halide = [t for t in set(atomTypes) if t not in ('Cs', 'Pb')][0]

        descriptors  = {halide: [], 'Pb': [], 'Cs': []}
        atom_indices = {halide: [], 'Pb': [], 'Cs': []}

        for i, atype in enumerate(atomTypes):
            if atype == halide:
                d = compute_halide_descriptors (i, atomTypes, dist, dR, self_mask, material, halide)
                descriptors [halide].append(d)
                atom_indices[halide].append(i)
            elif atype == 'Pb':
                d = compute_Pb_descriptors(i, atomTypes, dist, dR, self_mask, material, halide)
                descriptors ['Pb'].append(d)
                atom_indices['Pb'].append(i)
            elif atype == 'Cs':
                d = compute_Cs_descriptors(i, atomTypes, dist, dR, self_mask, material, halide)
                descriptors ['Cs'].append(d)
                atom_indices['Cs'].append(i)
            
        # Stack into tensors — torch.stack preserves the computation graph
        descriptors  = {k: torch.stack(v)          for k, v in descriptors.items()  if len(v) > 0}
        atom_indices = {k: torch.tensor(v, dtype=torch.long) for k, v in atom_indices.items() if len(v) > 0}

        # for k, v in descriptors.items():
        #     print(f"{k}: {v.shape}  requires_grad={v.requires_grad}\n{v}")

        self.env_descriptors = descriptors
        self.atom_indices    = atom_indices
        self.n_descr         = {halide: 4, 'Pb': 5, 'Cs': 3}

        # Compute derivatives via autodifferentiation
        # dN_dR[k] shape: (N_species, n_descr, N_atoms, 3)
        # i.e. for species k, atom alpha, descriptor d: dN_dR[k][alpha, d, :, :]
        self.dN_dR = {}

        for k, v in descriptors.items():
            N_species, n_descr = v.shape
            dN_dR_k = torch.zeros(N_species, n_descr, nAtoms, 3, dtype=atomPos.dtype)

            for alpha in range(N_species):
                for d in range(n_descr):
                    grad = torch.autograd.grad(
                        outputs    = v[alpha, d],
                        inputs     = atomPos,
                        retain_graph = True,        # keep graph for next iteration
                        create_graph = False        # don't need higher order derivatives
                    )[0]                            # (N_atoms, 3)
                    dN_dR_k[alpha, d] = grad

            # print(f"{k} dN_dR: {dN_dR_k.shape}\n{dN_dR_k}")
            self.dN_dR[k] = dN_dR_k
        return descriptors, atom_indices

    def compute_descriptor_gradients(self, backend='mace', delta=1e-2, model='medium'):
        """Fill self.dN_dR, the per-atom descriptor Jacobian used by the e-ph
        coupling chain-rule term in ham.buildCouplingMats().

        Layout matches the handcrafted path built inside compute_descriptors():
            self.dN_dR[species]  shape (N_species, n_descr, N_atoms, 3)
            self.dN_dR[species][l, a, mu, gamma] = d N^{species}_{l,a} / d R_{mu,gamma}
        where l is the local index within `species` (same order as
        env_descriptors[species] / atom_indices[species]), a indexes the
        descriptor components, and (mu, gamma) is the displaced atom / direction.

        backend='handcrafted': the analytic autograd Jacobian is produced by
        compute_descriptors(); it is (re)built here if missing.

        backend='mace': the frozen MACE-MP-0 invariants expose no analytic
        position gradient, so the Jacobian is built by CENTRAL finite differences
        (delta in Bohr). This is cheap for the small bulk fit cells the couplings
        are evaluated on (2*N_atoms*3 MACE evaluations) and is exact to O(delta^2).
        MACE handles periodic images internally, so displacing an atom and
        recomputing gives the correct periodic derivative. Validate against
        calcCouplings_diag_fd(recompute_descriptors=True).
        """
        if str(backend).lower() != 'mace':
            if getattr(self, 'dN_dR', None) is None:
                self.compute_descriptors(backend='handcrafted')
            return self.dN_dR

        from .mace_descriptors import compute_mace_descriptors, bulk_to_ase
        if getattr(self, 'env_descriptors', None) is None or getattr(self, 'atom_indices', None) is None:
            self.compute_descriptors(backend='mace')

        nAtoms   = self.atomPos.shape[0]
        orig_pos = self.atomPos                       # restore this exact object at the end
        base_pos = orig_pos.detach().clone()

        def full_desc(pos):
            # descriptors for ALL atoms at geometry `pos` (Bohr); bulk_to_ase reads
            # self.atomPos and converts Bohr -> Angstrom for MACE.
            self.atomPos = pos
            return np.asarray(compute_mace_descriptors(bulk_to_ase(self), model=model),
                              dtype=np.float64)                          # (N_atoms, D)

        try:
            D = full_desc(base_pos).shape[1]
            # dN_full[nu, a, mu, gamma] = d N_{nu,a} / d R_{mu,gamma}, central FD
            dN_full = np.zeros((nAtoms, D, nAtoms, 3), dtype=np.float64)
            for mu in range(nAtoms):
                for gamma in range(3):
                    pp = base_pos.clone(); pp[mu, gamma] += delta
                    pm = base_pos.clone(); pm[mu, gamma] -= delta
                    dN_full[:, :, mu, gamma] = (full_desc(pp) - full_desc(pm)) / (2.0 * delta)
        finally:
            self.atomPos = orig_pos

        # slice into the per-species layout (local index -> global atom)
        self.dN_dR = {}
        for el, idxs in self.atom_indices.items():
            gidx = idxs.detach().cpu().numpy()
            self.dN_dR[el] = torch.tensor(dN_full[gidx], dtype=base_pos.dtype)  # (N_el, D, N_atoms, 3)
        return self.dN_dR

    # def compute_descriptors(self):
    #     """
    #     Compute per-atom structural descriptors for all atoms.

    #     Returns
    #     -------
    #     descriptors : dict with keys 'Br', 'I', 'Pb', 'Cs'
    #         Each value is an (N_species, n_descriptors) array.
    #     atom_indices : dict with keys 'Br', 'I', 'Pb', 'Cs'
    #         Each value is a list of atom indices for that species.
    #     """
    #     atomPos   = np.asarray(self.atomPos)
    #     cell      = np.asarray(self.unitCellVectors)
    #     nAtoms    = atomPos.shape[0]
    #     atomTypes = self.atomTypes
    #     material  = self.systemName

    #     # --- Precompute all image distances ---
    #     dR, dist = retAllImageDist(atomPos, cell, n_images=2)  # (N,N,M,3), (N,N,M)

    #     # --- Self-interaction mask ---
    #     ns = np.arange(-2, 3)
    #     n0, n1, n2 = np.meshgrid(ns, ns, ns, indexing='ij')
    #     offsets    = np.stack([n0.ravel(), n1.ravel(), n2.ravel()], axis=1)
    #     zero_image = np.where((offsets == 0).all(axis=1))[0][0]

    #     self_mask = np.zeros((nAtoms, nAtoms, dist.shape[2]), dtype=bool)
    #     self_mask[np.arange(nAtoms), np.arange(nAtoms), zero_image] = True

    #     # --- Compute descriptors per species ---
    #     descriptors  = {'Br': [], 'I': [], 'Pb': [], 'Cs': []}
    #     atom_indices = {'Br': [], 'I': [], 'Pb': [], 'Cs': []}

    #     halide = [t for t in set(atomTypes) if t not in ('Cs', 'Pb')][0]  # 'I', 'Br', or 'Cl'

    #     for i, atype in enumerate(atomTypes):
    #         if atype == halide:
    #             d = compute_halide_descriptors (i, atomTypes, dist, dR, self_mask, material, halide)
    #             descriptors [halide].append(d)
    #             atom_indices[halide].append(i)
    #         elif atype == 'Pb':
    #             d = compute_Pb_descriptors(i, atomTypes, dist, dR, self_mask, material, halide)
    #             descriptors ['Pb'].append(d)
    #             atom_indices['Pb'].append(i)
    #         elif atype == 'Cs':
    #             d = compute_Cs_descriptors (i, atomTypes, dist, dR, self_mask, material, halide)
    #             descriptors ['Cs'].append(d)
    #             atom_indices['Cs'].append(i)

    #     descriptors  = {k: torch.tensor(v) for k, v in descriptors.items()}
    #     atom_indices = {k: torch.tensor(v) for k, v in atom_indices.items()}

    #     for k, v in descriptors.items():
    #         print(f"{k}: {v.shape}\n{v}")

    #     self.env_descriptors = descriptors
    #     self.atom_indices = atom_indices
    #     self.n_descr = {"Cs": 3, "Pb": 5, "I": 2}
        
    #     return descriptors, atom_indices
    
    # def compute_G2_and_dG2_dR(self):
    #     """
    #     Computes:
    #       G2[alpha]                = scalar BP descriptor per atom (soft-normalized)
    #       dG2_dR[alpha, mu, gamma] = ∂G2_alpha / ∂R_{mu,gamma}

    #     All NumPy, analytic.
    #     """
    #     atomPos = np.asarray(self.atomPos)              # (N,3)
    #     cell = np.asarray(self.unitCellVectors)
    #     nAtoms = atomPos.shape[0]
    #     atomTypes = self.atomTypes
    #     material = self.systemName

    #     eta = 0.5
    #     Rs = computeEquilDist(atomTypes, material)
    #     # Per-species parameters
    #     Rc_map = {
    #         'CsPbI3':  {'Cs': 8.5, 'Pb': 7.0, 'I':  7.0},
    #         'CsPbBr3': {'Cs': 8.2, 'Pb': 6.5, 'Br': 6.5},
    #         'CsPbCl3': {'Cs': 7.8, 'Pb': 6.0, 'Cl': 6.0},
    #     }

    #     Z_map = {'Cs': 8, 'Pb': 6, 'I':  2, 'Br':  2, 'Cl':  2}
            

    #     Rc_per_atom = np.array([Rc_map[material][t] for t in atomTypes])   # (N,)
    #     Z_per_atom  = np.array([Z_map[t]  for t in atomTypes])    # (N,)

    #     # Minimum image distances (unchanged)
    #     dR, dist = retMinImageDist(atomPos, cell)                  # (N,N,3), (N,N)

    #     # Per-atom cutoff: fc[alpha, beta] uses Rc of alpha
    #     fc  = np.zeros((nAtoms, nAtoms))
    #     fcp = np.zeros((nAtoms, nAtoms))
    #     for alpha in range(nAtoms):
    #         fc [alpha] = cutoff_fc      (dist[alpha], Rc_per_atom[alpha])
    #         fcp[alpha] = cutoff_fc_prime(dist[alpha], Rc_per_atom[alpha])

    #     np.fill_diagonal(fc,  0.0)
    #     np.fill_diagonal(fcp, 0.0)
    #     np.fill_diagonal(Rs,  0.0)

    #     neighbor_mask = (fc > 0) & (dist > 1e-12)       # (N,N) bool
    #     N_neighbors = neighbor_mask.sum(axis=1)          # (N,)  int
    #     N_neighbors = np.maximum(N_neighbors, 1)         # guard against isolated atoms
    #     print(f"N_neighbors = {N_neighbors}")
    #     # Gaussian term
    #     exp_term = np.exp(-eta * (dist - Rs)**2)

    #     # G2
        
    #     S  = np.sum((exp_term - 1.0) * neighbor_mask, axis=1)               # (N,)
        
    #     G2 = S / Z_per_atom # - 1.0                                      # (N,)
        
    #     # gprime unchanged
    #     gprime = (exp_term - 1.0) * fcp - 2.0 * eta * (dist - Rs) * fc * exp_term

    #     # Unit vectors R_ab / |R_ab|
    #     with np.errstate(divide='ignore', invalid='ignore'):
    #         e_ab = np.zeros_like(dR)
    #         mask = dist > 1e-12
    #         e_ab[mask] = dR[mask] / dist[mask][:, None]

    #     # Accumulate Derivatives
    #     dG2_dR = np.zeros((nAtoms, nAtoms, 3), dtype=float)
    #     for alpha in range(nAtoms):
    #         for beta in range(nAtoms):
    #             if beta == alpha:
    #                 continue
    #             grad = gprime[alpha, beta] * e_ab[alpha, beta] / Z_per_atom[alpha]

    #             dG2_dR[alpha, alpha] += grad
    #             dG2_dR[alpha, beta]  -= grad

    #         assert np.allclose(np.sum(dG2_dR[alpha], axis=0), 0.0)

    #     self.G2     = torch.from_numpy(G2)
    #     self.dG2_dR = torch.from_numpy(dG2_dR)
    #     return

    def finite_difference_dG2(self, eps=1e-6):
        """
        Finite-difference check of dG2_dR.
        Central difference: (G2(R+eps) - G2(R-eps)) / (2 eps)
        """

        atomPos0 = np.asarray(self.atomPos, dtype=float)
        nAtoms = atomPos0.shape[0]

        # Reference G2
        self.atomPos = atomPos0.copy()
        self.compute_G2_and_dG2_dR()
        G2_ref = self.G2.copy()

        dG2_fd = np.zeros((nAtoms, nAtoms, 3), dtype=float)

        for mu in range(nAtoms):
            for gamma in range(3):
                # print(f"Positive eps dir {gamma}\n")
                # +eps displacement
                atomPos_p = atomPos0.copy()
                atomPos_p[mu, gamma] += eps
                self.atomPos = atomPos_p
                # print(f"atomPos_p = {atomPos_p}")
                self.compute_G2_and_dG2_dR()
                G2_p = self.G2.copy()

                # print(f"Negative eps dir {gamma}\n")
                # -eps displacement
                atomPos_m = atomPos0.copy()
                atomPos_m[mu, gamma] -= eps
                self.atomPos = atomPos_m
                # print(f"atomPos_m = {atomPos_m}")
                self.compute_G2_and_dG2_dR()
                G2_m = self.G2.copy()

                # Central difference
                dG2_fd[:, mu, gamma] = (G2_p - G2_m) / (2.0 * eps)
                

        # Restore original positions
        self.atomPos = atomPos0

        return dG2_fd

def setAllBulkSystems(nSystem, inputsFolder, resultsFolder, LSD_flag=False, descriptor_backend='handcrafted'):
    atomPPOrder = []
    systemsList = [BulkSystem() for _ in range(nSystem)]
    for iSys, sys in enumerate(systemsList):
        sys.setSystem(inputsFolder + "system_%d.par" % iSys)
        sys.setInputs(inputsFolder + "input_%d.par" % iSys)
        sys.setKPointsAndWeights(inputsFolder + "kpoints_%d.par" % iSys)
        if sys.fit_eph:
            sys.setQPointsAndWeights(inputsFolder + "qpoints_%d.par" % iSys)
            sys.setExpCouplings(inputsFolder + "expCoupling_%d.par" % iSys)
        sys.setExpBS(inputsFolder + "expBandStruct_%d.par" % iSys)
        sys.setBandWeights(inputsFolder + "bandWeights_%d.par" % iSys)
        sys.print_basisStates(resultsFolder + "basisStates_%d.dat" % iSys)
        if sys.fit_defPot:
            sys.setExpDefPot(inputsFolder + "expDefPot_%d.par" % iSys)
        if sys.fit_eph: 
            sys.setExpCouplings(inputsFolder + "expCoupling_%d.par" % iSys)
            sys.setQPointsAndWeights(inputsFolder + "qpoints_%d.par" % iSys)
        if sys.fit_eff_masses: 
            sys.setExpEffMasses(inputsFolder + "expEffMasses_%d.par" % iSys)
        
        # Check that number of kpoints in expBS matches kpoints from kpoints.par
        if sys.kpts.shape[0] == sys.expBandStruct.shape[0]:
            pass
        else:
            print(f"Mismatch between number of kpts in expBS ({sys.expBandStruct.shape[0]}) and kpoints.par ({sys.kpts.shape[0]})!")
            exit(0)
        
        atomPPOrder.append(sys.atomTypes)
        # Write POSCAR files
        # Get unique atom types in order of first appearance
        unique_atom_types = []
        for atom in sys.atomTypes:
            if atom not in unique_atom_types:
                unique_atom_types.append(atom)

        # Count occurrences of each atom type
        atom_counts = {atype: 0 for atype in unique_atom_types}
        for atom in sys.atomTypes:
            atom_counts[atom] += 1

        # Group atomic positions by type
        sorted_positions = {atype: [] for atype in unique_atom_types}
        for iAtom, atomType in enumerate(sys.atomTypes):
            sorted_positions[atomType].append(sys.atomPos[iAtom])

        # Write POSCAR file
        with open(f"{resultsFolder}{iSys}.POSCAR", "w") as f: 
            f.write(f"{sys.systemName}\n1.0000\n")
            
            # Write unit cell vectors
            for line in range(3): 
                f.write(f"{sys.unitCellVectors[line,0] * AUTOAA}  {sys.unitCellVectors[line,1] * AUTOAA}  {sys.unitCellVectors[line,2] * AUTOAA}\n")
            
            # Write element types and counts
            f.write(" ".join(unique_atom_types) + "\n")
            f.write(" ".join(str(atom_counts[atype]) for atype in unique_atom_types) + "\n")
            
            # Specify coordinate mode (Cartesian or Direct)
            f.write("Cartesian\n")
            
            # Write atomic positions in the correct order
            for atype in unique_atom_types:
                for pos in sorted_positions[atype]:
                    f.write(f"{pos[0] * AUTOAA}  {pos[1] * AUTOAA}  {pos[2] * AUTOAA}\n")
            

    atomPPOrder = np.unique(np.concatenate(atomPPOrder))
    nPseudopot = len(atomPPOrder)
    print(f"There are {nPseudopot} atomic pseudopotentials. They are in the order of: {atomPPOrder}")
    
    PPparams, totalParams = read_PPparams(atomPPOrder, inputsFolder + "init_")
    localPotParams = totalParams[:,:4]

    for iSys, sys in enumerate(systemsList):
        # Read in local structure dependent potential coefficients
        if LSD_flag is True:
            #sys.compute_G2_and_dG2_dR()
            sys.compute_descriptors(backend=descriptor_backend)
            if str(descriptor_backend).lower() != 'mace':
                # Temporarily add to atomPos tensor to detect in-place modification
                sys.atomPos.register_hook(lambda grad: print(f"atomPos grad computed"))
                old_grad_fn = sys.atomPos.grad_fn
                old_version = sys.atomPos._version   # increments on every in-place op
                print(f"atomPos._version before = {old_version}")
            #print(f"\n\nComputing G4!!\n\n")
            #sys.compute_G4_and_dG4_dR()
        else:
            sys.G2 = None
            sys.dG2_dR = None
      
    return systemsList, atomPPOrder, nPseudopot, PPparams, totalParams, localPotParams

def setNN(config, nPseudopot, layers=None):
    if not layers:
        layers = [1] + config['hiddenLayers'] + [nPseudopot]

    if config['PPmodel'] in globals() and callable(globals()[config['PPmodel']]):
        if config['PPmodel'] in ['Net_relu_xavier_decay', 'Net_celu_HeInit_decay']: 
            PPmodel = globals()[config['PPmodel']](layers, decay_rate=config['PPmodel_decay_rate'], decay_center=config['PPmodel_decay_center'])
        elif config['PPmodel'] in ['Net_relu_xavier_decayGaussian', 'Net_relu_xavier_decayGaussian_LSD', 'Net_relu_xavier_BN_decayGaussian', 'Net_relu_xavier_BN_dropout_decayGaussian', 'Net_relu_HeInit_decayGaussian', 'Net_sigmoid_xavier_decayGaussian', 'Net_celu_HeInit_decayGaussian', 'Net_celu_RandInit_decayGaussian']: 
            PPmodel = globals()[config['PPmodel']](layers, gaussian_std=config['PPmodel_gaussian_std'])
        elif config['PPmodel'] in ['Net_celu_HeInit_scale_decayGaussian']: 
            PPmodel = globals()[config['PPmodel']](layers, gaussian_std=config['PPmodel_gaussian_std'], scale=torch.tensor(config['PPmodel_scale']))
        else: 
            PPmodel = globals()[config['PPmodel']](layers)
    else:
        raise ValueError(f"Function {config['PPmodel']} does not exist.")
    return PPmodel

def setNN_LSD(config, layers=None):
    if not layers:
        layers = [3] + config['LSD_hiddenLayers'] + [1]

    if config['LSDmodel'] in globals() and callable(globals()[config['LSDmodel']]):
        if config['LSDmodel'] in ['Net_relu_xavier_decay', 'Net_celu_HeInit_decay_LSD']: 
            LSDmodel = globals()[config['LSDmodel']](layers, decay_rate=config['LSDmodel_decay_rate'], decay_center=config['LSDmodel_decay_center'])
        elif config['LSDmodel'] in ['Net_relu_xavier_decayGaussian', 'Net_relu_xavier_decayGaussian_LSD', 'Net_relu_xavier_BN_decayGaussian', 'Net_relu_xavier_BN_dropout_decayGaussian', 'Net_relu_HeInit_decayGaussian', 'Net_sigmoid_xavier_decayGaussian', 'Net_celu_HeInit_decayGaussian', 'Net_celu_HeInit_decayGaussian_LSD', 'Net_celu_RandInit_decayGaussian']: 
            LSDmodel = globals()[config['LSDmodel']](layers, gaussian_std=config['LSDmodel_gaussian_std'])
        elif config['LSDmodel'] in ['Net_celu_HeInit_FourierQ_decayGaussian_LSD']:
            # Fourier-feature q encoding (spectral-bias cure). n_freq/f_min/f_max
            # are optional; defaults bracket the target's sharpness (features
            # ~0.1-0.15 wide in q -> omega up to ~40 rad/unit-q).
            LSDmodel = globals()[config['LSDmodel']](
                layers, gaussian_std=config['LSDmodel_gaussian_std'],
                n_freq=int(config.get('LSDmodel_n_freq', 24)),
                f_min=float(config.get('LSDmodel_f_min', 0.3)),
                f_max=float(config.get('LSDmodel_f_max', 40.0)))
        elif config['LSDmodel'] in ['Net_celu_HeInit_scale_decayGaussian']:
            LSDmodel = globals()[config['LSDmodel']](layers, gaussian_std=config['LSDmodel_gaussian_std'], scale=torch.tensor(config['LSDmodel_scale']))
        elif config['LSDmodel'] in ['Net_osc_HeInit_decayGaussian_LSD']:
            LSDmodel = globals()[config['LSDmodel']](layers, gaussian_std=config['LSDmodel_gaussian_std'], alpha=config['LSDmodel_osc_alpha'])
        elif config['LSDmodel'] in ['Net_osc_HeInit_FiLM_LSD']:
            layers = [1] + config["LSD_hiddenLayers"] + [1]
            N_layers = [1] + config['LSD_N_hiddenLayers'] + [1]
            LSDmodel = globals()[config['LSDmodel']](layers, N_layers, gaussian_std=config['LSDmodel_gaussian_std'], alpha=config['LSDmodel_osc_alpha'])
        elif config['LSDmodel'] in ['Net_celu_HeInit_FiLM_LSD']:
            layers = [1] + config["LSD_hiddenLayers"] + [1]
            N_layers = [1] + config['LSD_N_hiddenLayers'] + [1]
            LSDmodel = globals()[config['LSDmodel']](layers, N_layers, gaussian_std=config['LSDmodel_gaussian_std'])        
        else: 
            LSDmodel = globals()[config['LSDmodel']](layers)
    else:
        raise ValueError(f"Function {config['LSDmodel']} does not exist.")
    return LSDmodel


def computeEquilDist(atomTypes, material):
    Rs_mat = []
    for atom1 in atomTypes:
        row = []
        for atom2 in atomTypes:
            equil_dist = retEquilDist(atom1, atom2, material)
            row.append(equil_dist)
        Rs_mat.append(row)

    return np.array(Rs_mat)
            

def retEquilDist(atom1, atom2, material):
    if ((atom1 == 'I') and (atom2 == 'I')):
        return 8.40493990176 # Bohr I-I distance in CsPbI3
    if ((atom1 == 'Br') and (atom2 == 'Br')):
        return 7.8437163206 # Bohr Br-Br distance in CsPbBr3
    if ((atom1 == 'Cl') and (atom2 == 'Cl')):
        return 7.48961492225 # Bohr Cl-Cl distance in CsPbCl3
    if ((atom1 == 'Pb') and (atom2 == 'I')) or ((atom2 == 'Pb') and (atom1 == 'I')):
        return 5.94319 # Bohr Pb-I distance
    if ((atom1 == 'Pb') and (atom2 == 'Br')) or ((atom2 == 'Pb') and (atom1 == 'Br')):
        return 5.546345 # Bohr Pb-Br distance
    if ((atom1 == 'Pb') and (atom2 == 'Cl')) or ((atom2 == 'Pb') and (atom1 == 'Cl')):
        return 5.2959575 # Bohr Pb-Cl distance
    if ((atom1 == 'I') and (atom2 == 'Cs')) or ((atom2 == 'I') and (atom1 == 'Cs')):
        return 8.40493990176 # Bohr I-Cs distance
    if ((atom1 == 'Br') and (atom2 == 'Cs')) or ((atom2 == 'Br') and (atom1 == 'Cs')):
        return 7.8437163206 # Bohr Br-Cs distance
    if ((atom1 == 'Cl') and (atom2 == 'Cs')) or ((atom2 == 'Cl') and (atom1 == 'Cs')):
        return 7.48961492225 # Bohr Cl-Cs distance
    if ((atom1 == 'Pb') and (atom2 == 'Cs')) or ((atom2 == 'Pb') and (atom1 == 'Cs')):
        if material == 'CsPbI3':
            return 10.293907039 # Bohr Pb-Cs distance in CsPbI3
        if material == 'CsPbBr3':
            return 9.60655133631 # Bohr Pb-Cs distance in CsPbI3
        if material == 'CsPbCl3':
            return 9.17286746472 # Bohr Pb-Cs distance in CsPbI3
    if ((atom1 == 'Pb') and (atom2 == 'Pb')):
        if material == 'CsPbI3':
            return 11.88638 # Bohr Pb-Pb distance in CsPbI3
        if material == 'CsPbBr3':
            return 11.09269 # Bohr Pb-Pb distance in CsPbI3
        if material == 'CsPbCl3':
            return 10.591915 # Bohr Pb-Pb distance in CsPbI3
    if ((atom1 == 'Cs') and (atom2 == 'Cs')):
        if material == 'CsPbI3':
            return 11.88638 # Bohr Cs-Cs distance in CsPbI3
        if material == 'CsPbBr3':
            return 11.09269 # Bohr Cs-Cs distance in CsPbI3
        if material == 'CsPbCl3':
            return 10.591915 # Bohr Cs-Cs distance in CsPbI3
    else:
        print(f"Undefined atom pair in retEquilDist {atom1} - {atom2}. read.py")
        exit()
