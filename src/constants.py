from pathlib import Path

MAX_ITERATIONS = 25
MAX_CHARACTERS_TO_LOG = 5000
SUMMARY_OUTPUT_TOKENS = 6000
MAX_CONTEXT_TOKENS = 32000
PAPER_DIR = Path(__file__).resolve().parent.parent / "my_papers"
MODEL_NAME = "openai/gpt-5.5"
TEMPERATURE = 0.1

# Ionic environment chosen by the PrepAgent -> NaCl concentration (M) given to gmx genion (-neutral is always applied)
IONIC_ENVIRONMENTS = {
    "physiological": 0.15,  # physiological salt, e.g. human/mammalian proteins in cells or blood
    "neutral": 0.0,         # counter-ions only, no added salt, e.g. environmental proteins
}
DEFAULT_IONIC_ENVIRONMENT = "physiological"

# Equilibration (NVT then NPT) and its checks
EQUIL_TIME_NVT_PS = 100                         # NVT and NPT length
EQUIL_TIME_NPT_PS = 500                         # NVT and NPT length
EQUIL_TEST_TIME_PS = 10                     # NVT and NPT length with --test (no extension)
EQUIL_EXTENSION_PS = 100                    # added to a stage that fails its check
MAX_NVT_EXTENSIONS = 1                      # 100 ps -> at most 200 ps
MAX_NPT_EXTENSIONS = 1
NVT_TEMP_TOLERANCE_K = 5.0                  # |mean T - ref T| over the second half of NVT
REF_PRESSURE_BAR = 1.0                      # passed if |mean P - ref P| <= std P over the second half of NPT
DENSITY_RANGE_KG_M3 = (900.0, 1100.0)       # mean density over the second half of NPT
DENSITY_MAX_DRIFT_KG_M3 = 10.0              # linear drift of the density over the second half of NPT

# Production convergence checks (check_production_convergence). The first half of the production run is treated
# as equilibration: statistics are computed over the second half, which pymbar must confirm has settled.
CONV_MIN_FRAMES = 20                        # below this, no convergence assessment is possible
CONV_N_BLOCKS = 4                           # block averages over the second half
CONV_MIN_EFFECTIVE_SAMPLES = 10             # N_eff = frames / statistical inefficiency over the second half
CONV_MAX_DRIFT_SD = 1.0                     # |linear drift over the second half| <= this many standard deviations ...
CONV_DRIFT_ABS_TOL_NM = {                   # ... or <= this absolute drift (some drift is normal; tiny fluctuations of rigid systems)
    "backbone_rmsd": 0.05,
    "radius_of_gyration": 0.02,
}
RMSF_MIN_CORRELATION = 0.7                  # Pearson r of C-alpha RMSF, third vs fourth quarter (and between replicas)
RMSF_MAX_MEAN_ABS_DIFF_NM = 0.05            # mean |RMSF Q3 - RMSF Q4| per residue
COSINE_CONTENT_MAX = 0.5                    # cosine content of PC1 (second half); close to 1 = random diffusion (Hess 2002)
COSINE_CONTENT_N_PCS = 3                    # principal components reported
CLUSTER_CUTOFF_NM = 0.1                     # gmx cluster, gromos method, backbone RMSD cutoff
CLUSTER_MAX_FRAMES = 1000                   # frames given to gmx cluster (-skip chosen to stay below)
CLUSTER_NEW_FRACTION_MAX = 0.1              # max fraction of last-quarter frames in clusters first visited in the last quarter
LIGAND_POCKET_CUTOFF_NM = 0.5               # pocket = protein residues within this distance of the ligand at the start of production
LIGAND_MAX_DISPLACEMENT_NM = 0.5            # ligand-pocket COM distance, last-quarter mean minus initial value (reported, not a criterion)
HBOND_MIN_OCCUPANCY = 0.1                   # protein-ligand H-bonds reported if present in at least 10% of the second half
REPLICA_RHAT_MAX = 1.1                      # Gelman-Rubin R-hat between replicas (second half)
MMPBSA_TARGET_FRAMES = 100                  # gmx_MMPBSA interval chosen so that about this many frames are analysed

# Engineered mutations (SEQADV): a reverted side chain closer than this to a ligand heavy atom is flagged as a clash
MUTATION_LIGAND_CLASH_A = 2.5

SCRIPTS_DIR = Path(__file__).resolve().parent / "scripts"
MDP_FILES = SCRIPTS_DIR / "mdp_files"

ENV_FILE = Path(__file__).resolve().parent.parent / ".env"
DATA_DIR = Path(__file__).resolve().parent.parent / "sandbox"

AGENT_LOGS = Path(__file__).resolve().parent.parent / "agent_logs"
JSON_LOG_FILE = AGENT_LOGS / "agent_runs.jsonl"

MMPBSA_ENV_DIR = Path("/path/to/miniconda3/envs/gmxMMPBSA/bin/gmx_MMPBSA")
