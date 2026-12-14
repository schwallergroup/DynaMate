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

# Amber protein force field (--protein-ff) -> leaprc sourced by tleap in run_tleap_protein, and the name reported.
# The water model is TIP3P for all (leaprc.water.tip3p), so the ions and the GROMACS water are unchanged.
# ff99SB is only in the old force fields (oldff/). ff03 is the revised Amber03 (leaprc.protein.ff03.r1, AmberTools'
# fixes over the original oldff/leaprc.ff03 = GROMACS amber03.ff). The NME templates of both name the methyl carbon
# CH3, not C as in ff14SB, so run_tleap_protein renames that atom (match_nme_cap_names) before loading the structure.
PROTEIN_FORCE_FIELDS = {
    "ff14sb": {"leaprc": "leaprc.protein.ff14SB", "name": "ff14SB", "nme_methyl": "C"},
    "ff99sb": {"leaprc": "oldff/leaprc.ff99SB", "name": "ff99SB", "nme_methyl": "CH3"},
    "ff03": {"leaprc": "leaprc.protein.ff03.r1", "name": "ff03.r1", "nme_methyl": "CH3"},
}
DEFAULT_PROTEIN_FF = "ff14sb"

# Ligand force field (--ligand-ff): antechamber atom types (param_ligand), parmchk2 parameter set and leaprc
# (run_tleap_ligand). They must be the same in both steps: the mol2 atom types are those of the parameter set.
LIGAND_FORCE_FIELDS = {
    "gaff2": {"atom_types": "gaff2", "leaprc": "leaprc.gaff2", "name": "GAFF2"},
    "gaff": {"atom_types": "gaff", "leaprc": "leaprc.gaff", "name": "GAFF"},
}
DEFAULT_LIGAND_FF = "gaff2"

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
# Disulfide bridges (find_disulfides, run_tleap_protein): tleap does not create them on its own, the SG-SG
# bonds are detected on the structure and written as explicit "bond" commands in the tleap input.
SS_BOND_MAX_DIST_A = 2.5                    # S-S distance below which two cysteines are treated as bridged (crystal: ~2.05)

# Metal ions (find_metal_sites): PDBFixer removes all heterogens, so metals are stripped from the structure.
# They are detected on the ORIGINAL PDB file before preparation and reported to the user.
METAL_ELEMENTS = {                          # element symbol (PDB columns 77-78) -> charge of the usual oxidation state
    "ZN": 2, "MG": 2, "CA": 2, "MN": 2, "FE": 2, "CU": 2, "NI": 2, "CO": 2, "CD": 2,
    "NA": 1, "K": 1, "LI": 1, "HG": 2, "SR": 2, "BA": 2, "MO": 6, "W": 6, "V": 3, "AL": 3,
}
METAL_COORDINATION_DIST_A = 2.8             # a protein atom closer than this to the metal is treated as coordinating
METAL_IGNORE_RESNAMES = {"HOH", "WAT", "DOD"}   # waters are reported separately from the protein ligands

# Metal ions that are kept in the simulation (classify_metal_sites). They are described by the non-bonded 12-6
# model of Li & Merz, which leaprc.water.tip3p loads by default: a point charge with a Lennard-Jones radius fitted
# to the hydration free energy and the ion-oxygen distance, with no bond to the protein. That model is only
# reliable for hard, closed-shell ions in oxygen-only sites, where the interaction is electrostatic. Transition
# metals (Zn, Fe, Cu, Ni, Co, Mn, Cd, Hg) and N/S-donor sites involve charge transfer and a directional geometry
# that a point charge cannot reproduce: the ion drifts out of the site, so those structures are refused instead.
METAL_NONBONDED_ELEMENTS = {"NA", "K", "LI", "MG", "CA", "SR", "BA"}
METAL_HARD_DONOR_ELEMENTS = {"O"}           # every coordinating protein/ligand atom must be an oxygen
# A monovalent ion is only kept when it sits in a real site (e.g. the Na+ site of thrombin). Loosely bound Na+/K+
# from the crystallisation buffer are left out: gmx genion adds the ionic strength of the solution anyway, and
# keeping them would put two different sodium models (Li/Merz from tleap, Joung-Cheatham from genion) in one box.
METAL_MONOVALENT_MIN_DONORS = 2

CLUSTER_CUTOFF_NM = 0.1                     # gmx cluster, gromos method, backbone RMSD cutoff
CLUSTER_MAX_FRAMES = 1000                   # frames given to gmx cluster (-skip chosen to stay below)
CLUSTER_NEW_FRACTION_MAX = 0.1              # max fraction of last-quarter frames in clusters first visited in the last quarter
LIGAND_POCKET_CUTOFF_NM = 0.5               # pocket = protein residues within this distance of the ligand at the start of production
LIGAND_MAX_DISPLACEMENT_NM = 0.5            # ligand-pocket COM distance, last-quarter mean minus initial value (reported, not a criterion)
HBOND_MIN_OCCUPANCY = 0.1                   # protein-ligand H-bonds reported if present in at least 10% of the second half
REPLICA_RHAT_MAX = 1.1                      # Gelman-Rubin R-hat between replicas (second half)
MMPBSA_TARGET_FRAMES = 100                  # gmx_MMPBSA interval chosen so that about this many frames are analysed

# Heterogens deleted by PDBFixer (classify_removed_heterogens). removeHeterogens deletes every heterogen except
# water, silently. A heterogen heavy atom closer than this to a protein heavy atom can only be covalently bonded
# to it (a C-N bond is ~1.45 A; the closest non-bonded heterogen contact in the test entries is 2.4 A), which
# makes the heterogen part of the molecule - an N-linked glycan, a lipid anchor - and not an additive. Deleting
# one changes what is being simulated, so it is reported as a warning rather than a note.
HETEROGEN_COVALENT_MAX_A = 1.9
# Longest C-N distance (A) between consecutive residues of a chain that is still a peptide bond. A peptide bond is
# ~1.33 A; anything longer means the residues are not bonded, because residues are missing (a disordered loop that
# was not rebuilt) or because one chain holds two molecules. tleap bonds consecutive residues of a unit whatever
# their distance, so an undetected break becomes a stretched bond that minimization closes, dragging the two sides
# together: add_caps therefore splits the chain at every break it finds and caps both new ends with NME/ACE.
MAX_PEPTIDE_BOND_A = 2.0
# Cryoprotectants, buffers, precipitants and their counter-ions. Removing these is correct and expected, so they
# are summarized as a short note; any other heterogen removed is named individually.
CRYSTALLISATION_ADDITIVES = {
    "GOL", "EDO", "PEG", "PG4", "PGE", "1PE", "2PE", "P6G", "MPD", "MRD", "DMS", "DMF", "IPA",
    "SO4", "PO4", "ACT", "ACY", "FMT", "CIT", "FLC", "TLA", "MLI", "OXL", "CAC", "BCT", "NO3",
    "TRS", "MES", "EPE", "IMD", "BME", "DTT", "SCN", "AZI", "NH4", "UNX", "UNL",
}

# Engineered mutations (SEQADV): a reverted side chain closer than this to a ligand heavy atom is flagged as a clash
MUTATION_LIGAND_CLASH_A = 2.5

SCRIPTS_DIR = Path(__file__).resolve().parent / "scripts"
MDP_FILES = SCRIPTS_DIR / "mdp_files"

ENV_FILE = Path(__file__).resolve().parent.parent / ".env"
DATA_DIR = Path(__file__).resolve().parent.parent / "sandbox"

AGENT_LOGS = Path(__file__).resolve().parent.parent / "agent_logs"
JSON_LOG_FILE = AGENT_LOGS / "agent_runs.jsonl"

MMPBSA_ENV_DIR = Path("/home/hackathon/miniforge3/envs/gmxMMPBSA/bin/gmx_MMPBSA")
