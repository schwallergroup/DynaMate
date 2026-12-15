import os
import json
import time
import glob
from pathlib import Path
from dotenv import load_dotenv, set_key
import shutil
import tyro
from dataclasses import dataclass
from typing import Literal

from src.agents import MDAgent, PrepAgent, AnalysisAgent
from src.tools.pdb_tools import apply_sequence
from src import utils
from src import constants


if constants.ENV_FILE.exists():
    load_dotenv(dotenv_path=constants.ENV_FILE)


def _ensure_api_key(env_var: str, prompt_name: str) -> str | None:
    """Ensures a required API key is set, prompting the user if necessary."""
    key = os.environ.get(env_var)

    if not key and utils.is_non_interactive():
        raise ValueError(f"Missing API key {env_var}: set it in {constants.ENV_FILE} (--no-prompt, it cannot be asked).")
    if not key:
        print(f"Missing API Key: {prompt_name}")
        key = input(f"Please enter your {prompt_name} API key: ").strip()
        if key:
            os.environ[env_var] = key
            set_key(str(constants.ENV_FILE), env_var, key)

    return key


@dataclass
class CommandLineArgs:
    """
    Tyro automatically generates a command line interface from this class.
    """

    model: str
    "Model name to use for the MD pipeline."

    pdb_id: str | None = None
    "PDB ID (optional; agent will ask interactively if not provided)."

    pdb_file: Path | None = None
    "Local PDB file simulated instead of downloading --pdb-id from the RCSB, e.g. a prepared or docked protein-ligand complex. It is copied to the run directory as <pdb-id>.pdb; --pdb-id defaults to the file name (upper case). Without SEQRES records every chain end is capped with ACE/NME and missing residues cannot be rebuilt: give --sequence as well."

    sequence: Path | None = None
    "FASTA file with the full sequence of each protein chain of --pdb-file, one record per chain, named after it (>H, >L, ...) or given in the order of the chains. The residues are renumbered by their position in the sequence and SEQRES records are written, so that missing residues (an unmodelled loop) are rebuilt and the real chain termini are left charged instead of capped. Only needed for a file without SEQRES records."

    ligand: str | None = None
    "Ligand ID (optional; defaults to no ligand)."

    temp: float | None = None
    "Simulation temperature in Kelvin."

    duration: float | None = None
    "Simulation length in nanoseconds."

    ph: float | None = None
    "pH used to protonate the protein and ligand."

    ionic_environment: Literal["physiological", "neutral"] | None = None
    "Ionic environment: physiological (0.15 M NaCl) or neutral (counter-ions only). Chosen by the agent if not given."

    protein_ff: Literal["ff14sb", "ff99sb", "ff03"] = "ff14sb"
    "Amber protein force field used by tleap: ff14sb (default), ff99sb or ff03 (Amber03, revised ff03.r1). The water model is TIP3P in all cases."

    ligand_ff: Literal["gaff2", "gaff"] = "gaff2"
    "Ligand force field: gaff2 (default) or gaff. Sets the antechamber atom types, the parmchk2 parameter set and the tleap leaprc. Charges are AM1-BCC in both cases."

    test: bool = False
    "Test run: NVT and NPT equilibration kept at 10 ps each, without extension; no gmx_MMPBSA and no production extension."

    replica: int = 1
    "Number of independent replicas (different initial velocities), each in sandbox/replica_<i>. 1 = single run, no sub-folder."

    mutation: tyro.conf.FlagCreatePairsOff[bool] = False
    "Revert engineered mutations of the crystal structure (SEQADV records): you choose which ones (with --test: all except those clashing with the ligand). Default: kept."

    mmpbsa: tyro.conf.FlagCreatePairsOff[bool] = False
    "Compute MM/PBSA and MM/GBSA binding free energies (gmx_MMPBSA) after the analysis, even if some convergence criteria are not met (you are told). Protein-ligand systems only; ignored with --test."

    no_prompt: tyro.conf.FlagCreatePairsOff[bool] = False
    "Unattended run: no question is asked. Requires --pdb-id and the API key in .env. Extensions are declined, gmx_MMPBSA only runs with --mmpbsa, with --mutation the mutations are reverted except those clashing with the ligand, and the agents make their own decisions (reported in the log)."

    no_metals: tyro.conf.FlagCreatePairsOff[bool] = False
    "Remove every metal ion of the crystal structure, including those DynaMate would otherwise keep. Use it when several structures are simulated and compared: their crystals model different ions, so keeping each file's own would give the systems different compositions. Default: ions in sites the non-bonded model describes well are kept."

    assembly: tyro.conf.FlagCreatePairsOff[bool] = False
    "Simulate the biological assembly declared in REMARK 350 instead of the deposited asymmetric unit: the symmetry operators are applied, the chains renamed and the SEQRES/SEQADV records duplicated before preparation. Use it when the asymmetric unit is not the biological unit (1STP deposits one chain of a streptavidin tetramer whose biotin site is completed by Trp120 of the neighbouring subunit). Only the first copy keeps the ligand, the crystal ions and the waters, so one ligand is simulated and the other subunits are apo."

    no_analysis_agent: tyro.conf.FlagCreatePairsOff[bool] = False
    "Do not use the AnalysisAgent: the MDAgent interprets the results and chats with the user itself (previous behaviour)."

    model_supports_system_messages: bool = True


def main(config: CommandLineArgs):
    if config.replica < 1:
        raise SystemExit("--replica must be at least 1.")
    pdb_id = config.pdb_id
    if config.pdb_file is not None:
        if not config.pdb_file.is_file():
            raise SystemExit(f"--pdb-file {config.pdb_file} does not exist.")
        # the agents name every file after the upper-case PDB ID ({pdb_id}.pdb, {pdb_id}_prepared.pdb, ...)
        pdb_id = (pdb_id or config.pdb_file.stem).upper()
    if config.sequence is not None:
        if config.pdb_file is None:
            raise SystemExit("--sequence applies to the structure given with --pdb-file; a PDB entry fetched from "
                             "the RCSB already carries its SEQRES records.")
        if not config.sequence.is_file():
            raise SystemExit(f"--sequence {config.sequence} does not exist.")
    if config.no_prompt and not pdb_id:
        raise SystemExit("--no-prompt requires --pdb-id or --pdb-file (the system cannot be asked interactively).")
    utils.set_non_interactive(config.no_prompt)

    # create a run directory inside of sandbox
    run_name = f"run_{utils.time_now()}"
    sandbox_dir = constants.DATA_DIR / run_name
    sandbox_dir.mkdir(parents=True, exist_ok=True)
    # --pdb-file: the PrepAgent finds the structure in the run directory and does not download it
    if config.pdb_file is not None:
        shutil.copyfile(config.pdb_file, sandbox_dir / f"{pdb_id}.pdb")

    log_file = sandbox_dir / "run.log"
    root_logger = utils.get_class_logger("Main", log_file=log_file)

    agents = {}  
    status = "error in agentic run"
    start = time.perf_counter()
    try:
        status = _run_pipeline(config, sandbox_dir, root_logger, agents)
    finally:
        _log_run_summary(root_logger, status, time.perf_counter() - start, agents)


def _log_run_summary(root_logger, status: str, wall_time_s: float, agents: dict) -> None:
    """Writes one RUN_SUMMARY line (JSON) at the end of run.log: wall time, tokens and cost, in total and per agent."""
    per_agent = {name: agent.usage_summary() for name, agent in agents.items()}
    summary = {
        "status": status,
        "wall_time_s": round(wall_time_s, 1),
        "prompt_tokens": sum(a["prompt_tokens"] for a in per_agent.values()),
        "completion_tokens": sum(a["completion_tokens"] for a in per_agent.values()),
        "total_tokens": sum(a["total_tokens"] for a in per_agent.values()),
        "n_llm_calls": sum(a["n_llm_calls"] for a in per_agent.values()),
        "cost_usd": round(sum(a["cost_usd"] for a in per_agent.values()), 6),
        "per_agent": per_agent,
    }
    root_logger.info("RUN_SUMMARY " + json.dumps(summary))


def _run_pipeline(config: CommandLineArgs, sandbox_dir: Path, root_logger, agents: dict) -> str:
    """Runs the PrepAgent, MDAgent and AnalysisAgent; returns the run status. Each agent is added to agents when created."""
    root_logger.info("DynaMate - your assistant for running molecular dynamics")
    # --sequence: write the SEQRES records and the sequence numbering before any agent reads the structure
    if config.sequence is not None:
        try:
            root_logger.info(apply_sequence(str(sandbox_dir / f"{pdb_id}.pdb"), str(config.sequence)))
        except ValueError as e:
            raise SystemExit(f"--sequence could not be applied: {e}")
    if config.no_prompt:
        root_logger.info("--no-prompt: unattended run, every question receives its default answer (logged).")

    try:
        _ensure_api_key("OPENROUTER_API_KEY", "OPENROUTER_API_KEY")
    except ValueError as e:
        root_logger.error(str(e))
        return "missing_api_key"

    # --mmpbsa: gmx_MMPBSA is never run in test mode, and needs a ligand
    mmpbsa = config.mmpbsa and not config.test
    if config.mmpbsa and config.test:
        root_logger.warning("--mmpbsa is ignored with --test: gmx_MMPBSA is not run in test mode.")

    root_logger.info("\n=== Starting PrepAgent (Planning & Parameter Determination) ===")
    prep_agent = PrepAgent(
        model_name=config.model,
        temperature=constants.TEMPERATURE,
        sandbox_dir=sandbox_dir,
        pdb_id=Path(pdb_file_path).stem,
        ligand_name=config.ligand,
        md_temp=config.temp,
        md_duration=config.duration,
        ph=config.ph,
        model_supports_system_messages=config.model_supports_system_messages,
        ionic_environment=config.ionic_environment,
        mmpbsa=mmpbsa,
        protein_ff=config.protein_ff,
        ligand_ff=config.ligand_ff,
    )
    agents["PrepAgent"] = prep_agent
    prep_agent.setup_tools()
    pdb_file_path, ligand_name, plan, _ = prep_agent.run()
    if mmpbsa and not ligand_name:
        root_logger.warning("--mmpbsa is ignored: there is no ligand, so no binding free energy to compute.")
        mmpbsa = False
    root_logger.info("PrepAgent completed. Plan generated.")

    md_temp, md_duration, ph = plan["parameters"]["temperature_k"], plan["parameters"]["duration_ns"], plan["parameters"]["ph"]

    ionic_environment, ionic_conc = plan["parameters"]["ionic_environment"], plan["parameters"]["ionic_conc_m"]

    root_logger.info(f"Applying parameters: Temp={md_temp}K, Duration={md_duration}ns, pH={ph}, ions={ionic_environment} ({ionic_conc} M NaCl), "
                     f"protein force field={constants.PROTEIN_FORCE_FIELDS[config.protein_ff]['name']}, "
                     f"ligand force field={constants.LIGAND_FORCE_FIELDS[config.ligand_ff]['name']}")

    root_logger.info(f"\n=== Starting MDAgent (Execution & Tool Loop, {config.replica} replica(s)) ===")

    md_agent = MDAgent(
        model_name=config.model,
        temperature=constants.TEMPERATURE,
        sandbox_dir=sandbox_dir,
        structure_path=pdb_file_path,
        pdb_id=Path(pdb_file_path).stem,
        ligand_name=ligand_name,
        md_temp=md_temp,
        md_duration=md_duration,
        ph=ph,
        model_supports_system_messages=config.model_supports_system_messages,
        plan=plan,
        test_mode=config.test,
        ionic_conc=ionic_conc,
        n_replicas=config.replica,
        mutation=config.mutation,
        mmpbsa=mmpbsa,
        no_metals=config.no_metals,
        assembly=config.assembly,
        protein_ff=config.protein_ff,
        ligand_ff=config.ligand_ff,
        # with the AnalysisAgent, the MDAgent stops after the pipeline and the AnalysisAgent talks to the user
        post_pipeline_chat=config.no_analysis_agent,
    )
    agents["MDAgent"] = md_agent
    md_agent.setup_tools()

    # Run the MD pipeline (handles user input and retries internally)
    result = md_agent.run()

    if not result:
        root_logger.error("=== MD Pipeline failed or incomplete ===")
        return "md_failed"
    root_logger.info("=== MD Pipeline completed successfully ===")

    if config.no_analysis_agent:
        return "success"

    root_logger.info("\n=== Starting AnalysisAgent (Interpretation of the results) ===")
    analysis_agent = AnalysisAgent(
        model_name=config.model,
        temperature=constants.TEMPERATURE,
        sandbox_dir=sandbox_dir,
        pdb_id=Path(pdb_file_path).stem,
        ligand_name=ligand_name,
        md_temp=md_temp,
        md_duration=md_duration,
        ph=ph,
        model_supports_system_messages=config.model_supports_system_messages,
        plan=plan,
        md_summary=md_agent.final_summary,
        n_replicas=config.replica,
        test_mode=config.test,
        ionic_conc=ionic_conc,
        mmpbsa=mmpbsa,
    )
    agents["AnalysisAgent"] = analysis_agent
    analysis_agent.setup_tools()
    analysis_agent.run()
    root_logger.info("=== Analysis finished ===")
    return "success"


if __name__ == "__main__":
    config = tyro.cli(CommandLineArgs)
    main(config)
