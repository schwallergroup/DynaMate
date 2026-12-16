<p align="center">
  <img src="assets/DynaMate.svg" alt="drawing" width="250"/>
</p>

DynaMate is your reliable ***mate*** that can run molecular ***dyna***mics simulations of protein-ligand and protein-only systems. It is built using LiteLLM and equipped with a collection of tools for the full GROMACS/AMBER workflow. Quality checks throughout the pipeline trigger retries when something goes wrong, allowing the agent to correct course and save you time on debugging. The agent communicates interactively, asking clarifying questions, validating parameters, and answering follow-up questions about results. You can find our preprint [here](https://arxiv.org/abs/2512.10034).

## Key features
* Autonomous protein-ligand MD simulations and binding affinity calculations
* Error analysis and automatic correction with retry logic
* Binding affinity calculations with MM/PB(GB)SA method
* Interactive agent chat: the agent asks clarifying questions and accepts follow-up queries after the pipeline completes
* Literature-informed parameters via PaperQA search over your own PDFs

## Software setup
The tools used by the agent require that you have a local installation of the following software. We provide a Docker image with all dependencies pre-installed (recommended), or you can install everything manually if you prefer

### Clone the repository
```bash
git clone https://github.com/schwallergroup/DynaMate.git
cd DynaMate
```

### Docker Setup (Recommended)

1. Build a docker image:
```bash
docker build -t dynamate -f ./docker/Dockerfile .
```
Building the Docker image takes approximately 2-3 minutes.

2. Create an `.env` file to store sensitive data like API keys:

```
OPENROUTER_API_KEY=your_key_here   # Required: used by the MD pipeline via LiteLLM
OPENAI_API_KEY=your_key_here       # Optional: used by PaperQA for literature search
```

3. Run the agent in interactive mode:
```bash
docker run -it --rm --env-file .env -v $(pwd)/sandbox:/app/sandbox -v $(pwd)/agent_logs:/app/agent_logs -v $(pwd)/my_papers:/app/my_papers dynamate --model <model_name> --pdb-id <pdb-id> --ligand <ligand-name (optional)> --temp <simulation temperature (K), default: chosen by the agent> --duration <simulation duration (ns), default: chosen by the agent>
```
For example:
```bash
docker run -it --rm --env-file .env -v $(pwd)/sandbox:/app/sandbox -v $(pwd)/agent_logs:/app/agent_logs -v $(pwd)/my_papers:/app/my_papers dynamate --model openrouter/openai/gpt-5.4-mini --pdb-id 3HTB --ligand JZ4 --duration 0.01
```
The expected files created by this run including binding free energy calculations can be found in `/assets/3HTB_JZ4`. The entire pipeline takes around 2 minutes on an NVIDIA RTX A6000 (48GB VRAM).

Happy molecular dynamics simulations!

### Manual Setup

We recommend that you use the provided Docker image, however, if you prefer to use your own system we recommend that you install dependencies in a separate `~/softwares` directory, **not inside the project**:

```bash
mkdir ~/softwares
cd ~/softwares
```

#### 1. CMake
You will need `cmake` locally if you don't have the module available to load directly. 
1. Download the pre-compiled binary from the official site
```bash
wget https://github.com/Kitware/CMake/releases/download/v3.27.8/cmake-3.27.8-linux-x86_64.sh
chmod +x cmake-3.27.8-linux-x86_64.sh
./cmake-3.27.8-linux-x86_64.sh --prefix=$HOME/cmake --skip-license
```
2. Add it to your PATH
```bash
echo 'export PATH=$HOME/cmake/bin:$PATH' >> ~/.bashrc
source ~/.bashrc
```

#### 2. GROMACS
1. Download the source code. You can use `wget` or `curl`:

```bash
wget https://ftp.gromacs.org/pub/gromacs/gromacs-2023.tar.gz
```
You can use a newer version if you want, but IMPORTANT to note:
* To run MM-PB(GB)SA calculations, you will need a GROMACS version inferior than 2023.4.
* The analysis script (/src/scripts/analysis_Gromacs.sh) has been written for GROMACS 2023. You will need to update the echo synthax if you use a different version of GROMACS.
  
2. Unpack the archive
```bash
tar -xvzf gromacs-2023.tar.gz
cd gromacs-2023
```
3. Create a build directory
```bash
mkdir build
cd build
```
4. Make sure `cmake` is in your PATH. If you installed it with `pip`, add it to your PATH
```bash
export PATH=$HOME/.local/bin:$PATH
```
5. Configure the build with GPU support (make sure you have the appropriate CUDA Toolkit for your system)
```bash
cmake .. -DGMX_GPU=on -DGMX_GPU=CUDA -DCMAKE_INSTALL_PREFIX=$HOME/softwares/gromacs-2023
```
6. Build and install
```bash
make -j 4
make install
```
7. Source GROMACS in the current session
```bash
source /usr/local/gromacs/bin/GMXRC
```
8. Verify
```bash
gmx --version
``` 
#### 3. PDBFixer
1. Download the source file
```bash
wget https://github.com/openmm/pdbfixer/archive/refs/tags/v1.11.tar.gz
```
2. Unpack and enter it
```bash
tar -xvzf v1.11.tar.gz
cd pdbfixer-1.11
```
4. Install in editable mode (optional) or normally
```bash
pip install -e .  
```

5. Verify
```bash
python -c "import pdbfixer; print(pdbfixer.__version__)"
```

#### 4. AmberTools25
Navigate [here](https://ambermd.org/GetAmber.php#ambertools) to obtain the source code in tar format. Copy this into the `~/softwares` directory.
1. Unpack the archive
```bash
tar -xvzf ambertools25.tar.bz2
cd ambertools25_src/build
```
2. Run the `cmake` script with MPI and CUDA enabled 
```bash
./run_cmake -DMPI=TRUE -DCUDA=TRUE
```
3. If the cmake build report looks OK, you should now do the following:
```bash
make -j 4
make install
source /home/softwares/ambertools25/amber.sh
```

#### 5. Conda
If you don't have conda, install it
You can use `wget` or `curl`:
```bash
wget "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-$(uname)-$(uname -m).sh"
```

#### 6. Environment setup
Setup the conda env
```bash
conda env create -f environment.yml
```

#### 7. gmx_MMPBSA environment setup
If you wish to perform some MM/PB(GB)SA binding affinity calculations on your MD trajectiries, you need to create another environment to run gmx_MMPBSA (if not using the docker image provided). Installation instructions are available on the [gmx_MMPBSA website](https://valdes-tresanco-ms.github.io/gmx_MMPBSA/dev/installation/).
If using conda, you can create a gmx_MMPBSA conda environment:
```bash 
conda env create -f path/to/DynaMate/gmx_MMPBSA/env.yml
```
Then, add the path to your gmx_MMPBSA environment in `src/constants.py`:
```bash 
MMPBSA_ENV_DIR = Path("/path/to/miniconda3/envs/gmxMMPBSA/bin/gmx_MMPBSA")
```

#### 8. Activate your environment
```bash
conda activate dynamate
```

#### 9. Run the setup script
After setting up your project environment, make sure to source the setup script to load your environment and gromacs.
```bash
source setup.sh
```
Now you are ready to use DynaMate!
## Usage
To launch the script specify the model name in the command line arguments. For example, to launch the agent with GPT-5.4 mini:
```bash
python main.py --model openrouter/openai/gpt-5.4-mini
```
or using docker
```bash
docker run -it --rm --env-file .env -v $(pwd)/sandbox:/app/sandbox -v $(pwd)/agent_logs:/app/agent_logs -v $(pwd)/my_papers:/app/my_papers dynamate --model openrouter/openai/gpt-5.4-mini
```
You can optionally specify:
```
--pdb-id <4-character PDB ID, default: agent asks interactively>
--ligand <3-letter ligand code; omit for protein-only simulation>
--temp <simulation temperature (K), default: chosen by the agent>
--duration <simulation duration (ns), default: chosen by the agent>
--replica <number of independent replicas, default: 1>
--test <test run: 10 ps NVT/NPT without extension, no gmx_MMPBSA, no production extension>
--mutation <revert engineered mutations of the crystal structure: you choose which ones (default: kept)>
--mmpbsa <compute MM/PBSA and MM/GBSA binding free energies after the analysis, even if some convergence criteria are not met>
--no-analysis-agent <the MDAgent interprets the results itself instead of the AnalysisAgent>
--no-prompt <unattended run (batch or cluster jobs): no question is asked; needs --pdb-id and the API key in .env; extensions are declined, gmx_MMPBSA only runs with --mmpbsa, with --mutation the mutations are reverted except those clashing with the ligand>
```

With `--replica N` (N > 1), the solvated and minimised system is shared and N independent replicas are run from NVT onwards, each starting from different random initial velocities, in `sandbox/<run>/replica_1` to `replica_N`. Every replica is equilibrated, run, analysed and (for protein-ligand systems) given its own gmx_MMPBSA calculation, and the replicas are compared. Replicas are run one after the other, so that each run uses the whole GPU. With a single replica (default), no sub-folder is created.

### Interactive workflow

When `--pdb-id` is omitted, the PrepAgent will interactively ask you for a PDB ID and (optionally) a ligand code, validate your input, and confirm before proceeding. The agent may also ask clarifying questions about simulation parameters.

After the MD pipeline completes, the AnalysisAgent enters a chat mode where you can ask follow-up questions about the results (e.g. interpreting the RMSD plot). Press Enter on an empty line to finish the session. With `--no-analysis-agent`, the MDAgent does this itself.

### Pipeline overview

1. **PrepAgent**: Fetches and prepares the PDB structure, identifies ligands, searches your literature (if `my_papers/` exists), and generates a simulation plan with parameters.
2. **MDAgent**: Executes the full GROMACS/AMBER workflow: PDB preparation, ligand parameterization (if applicable), topology building with tleap, energy minimization, NVT/NPT equilibration, production MD (default 0.1 ns), and trajectory analysis (RMSD, RMSF, radius of gyration, hydrogen bonds) followed by quantitative convergence checks. If any step fails, the agent analyzes the error and retries with corrected inputs. At the end, it writes a summary of the run including its scientific choices (e.g. protonation states of the protein and ligand).
3. **AnalysisAgent** (disable with `--no-analysis-agent`): interprets the results independently of the agent that ran the simulations. It starts from a fresh, compact digest of the result files (parameters, MDAgent summary and scientific choices, equilibration checks, stability indicators, convergence criteria, comparison between replicas, binding free energies) rather than the long execution history, writes `analysis.txt`, presents the results and answers your questions. It can only read result files, search the literature and write `analysis.txt`; it can suggest extending the production run or computing the binding free energy, which both require your confirmation. It adds no simulation time and only a few short LLM calls.

### Engineered mutations

Crystal structures often contain engineered mutations (`SEQADV ... ENGINEERED MUTATION` records), introduced for expression or crystallisation, but sometimes they are the system under study (e.g. a cavity mutant that creates the binding site). During PDB preparation, DynaMate lists them and, for each one, the distance between the reverted side chain and the ligand (a trial revert with PDBFixer), with warnings for clashes with the ligand (< 2.5 Å) and for cysteine, proline or glycine. By default, the crystal sequence is kept and the mutations are only reported. With `--mutation`, you choose which mutations to revert to the reference sequence (`all`, `none` or a selection); the side chains are rebuilt by PDBFixer and relaxed during energy minimisation. With `--mutation --test`, the mutations are reverted automatically without prompt, except those whose reverted side chain would clash with the ligand, which are kept. The decision is saved to `<pdb_id>_mutations.json` and reported in the final summary.

### Expression tags and other construct residues

The `SEQRES` records of a deposited structure describe the construct that was crystallised, not the protein: they also list the residues left over from expression and cloning, which `SEQADV` marks as absent from the reference sequence (`EXPRESSION TAG`, `CLONING ARTIFACT`, `INITIATING METHIONINE`, `LINKER`). PDBFixer knows nothing of this and rebuilds them like any missing residue, which puts invented coordinates and the formal charge of a terminus on a disordered, non-native tail (in 6QHP, a Gly-His strand and an Ala-Pro-Gly-Ser tail on each chain, while the real N-terminal ammonium of Met1 was absent from the system).

DynaMate therefore does not model a construct residue when it has **no coordinates** in the structure and lies at the **start or the end** of the chain (`src/tools/tags.py`): the simulated chains begin and end at the native termini of the protein, which are left uncapped and charged by tleap. The capping step compares the chain ends with the sequence *without* these residues, so the exposed native terminus is not mistaken for a truncation and capped with ACE/NME. Two kinds of construct residue are kept and simulated as deposited: one that is **resolved** (it was seen by the experiment — the initiating Met43 of 6JJ3, which precedes the UniProt segment, is the first residue of the file), and one **inside** a chain (an internal linker holds two parts of the construct together, and dropping it would split the chain). This is not optional and has no flag; what was left out and what was kept is reported in the final summary.

With `--pdb-file --sequence`, give the FASTA of the **protein**, not of the expression construct: the `SEQRES` records are written from it and every residue it holds that the structure does not is rebuilt, so a tag left in the FASTA is modelled as a non-native tail — a user file carries no `SEQADV` records, so nothing can tell that those residues are a tag.

To see what this does to a structure, without running the pipeline: `python -m src.tools.tags <copy of a pdb file>`.

### Stability indicators and convergence checks

RMSD, RMSF, radius of gyration and hydrogen-bond plots are reported as *stability indicators*: they do not establish convergence. After the production run, `gromacs_analysis` also runs the following checks (`src/tools/convergence.py`, thresholds in `src/constants.py`), treating the first half of the production run as equilibration, and writes them to `convergence_checks.json`:

* **Settling time** of the backbone RMSD and radius of gyration (`pymbar.timeseries.detect_equilibration`), which must fall before the halfway point; over the second half, the **statistical inefficiency and effective number of independent samples**, **block averages** and **linear drift** (at most 1 SD of the fluctuations, or a physically negligible absolute drift: 0.05 nm for the RMSD, 0.02 nm for the radius of gyration).
* **C-alpha RMSF of the third vs the fourth quarter** (correlation and mean difference).
* **Cosine content** of the first principal components of the C-alpha motion over the second half (values close to 1 indicate random diffusion; Hess, *Phys. Rev. E* 2002).
* **Cluster analysis** (`gmx cluster`, gromos, backbone): whether new clusters keep appearing in the last quarter.
* For protein-ligand systems, reported for information but not used as convergence criteria (a ligand can move to another pose than the docked one, or be flexible in the pocket): **ligand RMSD after fitting on the pocket backbone**, **ligand–pocket centre-of-mass distance** (settling, drift, displacement) and **occupancy of each protein–ligand hydrogen bond**. With replicas, the ligand RMSD and distance are also compared between replicas.

With several replicas, the replicas are compared (`replica_comparison.json`): per-replica means and spread, Gelman–Rubin R̂ for each observable (ligand observables for information only), and correlation of the RMSF profiles. The agent is instructed to state the simulated time, to say that a single trajectory cannot show convergence, and to comment on convergence only when these checks allow it. The criteria are indications, not failures of the run: when some are not met, the agent tells you which ones and can suggest extending the production run (`extend_production`); the run is only extended if you agree when prompted (never in `--test` runs). The convergence checks run inside the `gromacs_analysis` tool, which the pipeline always runs after the production run.

All GROMACS commands and their output (including the convergence checks and gmx_MMPBSA), as well as the messages of the tools, are also written to `run.log` in the run directory.

With `--mmpbsa`, gmx_MMPBSA is added as a pipeline step after the analysis and is run even if some convergence criteria are not met; the agent and you are then told that the binding energy may not be reliable (`--mmpbsa` is ignored with `--test` and for protein-only systems). gmx_MMPBSA is not run in `--test` runs. It averages the binding energy from the later of the halfway point and the detected settling time; if some convergence criteria are not met, you are asked whether to run it on the last 50% anyway. The reported error is the standard error using the effective number of independent frames (consecutive frames are correlated), together with block averages and, with replicas, the spread between replicas.

<p align="center">
  <img src="assets/MDAgent-Tools-workflow.png" alt="drawing" width="900"/>
</p>

### Paper search

If you have a `my_papers/` directory containing relevant PDFs, the PrepAgent can search them to inform simulation parameters. An `OPENAI_API_KEY` is required for this feature (used by PaperQA for embeddings and retrieval). Add it to your `.env` file:
```
OPENAI_API_KEY=your_key_here
```
The first run indexes all PDFs and caches them in `my_docs.pkl` for fast subsequent queries.

## Citation
If you found this code useful, please consider citing:
```bibtex
@article{guilbert2025dynamate,
  title={DynaMate: An Autonomous Agent for Protein-Ligand Molecular Dynamics Simulations},
  author={Guilbert, Salom{\'e} and Masschelein, Cassandra and Goumaz, Jeremy and Naida, Bohdan and Schwaller, Philippe},
  journal={arXiv preprint arXiv:2512.10034},
  year={2025}
}
```

## License
This work is licensed under the [MIT License](https://opensource.org/license/mit)
