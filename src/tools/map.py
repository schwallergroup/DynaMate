from src import constants
from src.tools.amber_tools import run_tleap_protein, run_tleap_ligand
from src.tools.gromacs_tools import (
    gromacs_equil, gromacs_production, gromacs_analysis, extend_production,
)
from src.tools.ligand_tools import param_ligand
from src.tools.ligand_protonation import set_ligand_protonation
from src.tools.geometry_tools import measure_geometry
from src.tools.pdb_tools import (
    prepare_pdb_file_ligand, add_caps, protonate_protein, rename_histidines, fetch_and_save_pdb,
)
from src.tools.coding_tools import (
    read_file,
    edit_file,
    list_files,
    find_input,
    grep_file,
)
from src.tools.RAG_tools import search_papers
from src.tools.MMPBSA import run_gmxMMPBSA


def truncate_file_output(full_content: str) -> str:
    """Truncate long file outputs to prevent LLM token overload."""
    if len(full_content) <= 2 * constants.MAX_CHARACTERS_TO_LOG:
        return full_content
    return f"{full_content[:constants.MAX_CHARACTERS_TO_LOG]}... truncated ... {full_content[-constants.MAX_CHARACTERS_TO_LOG:]}" if full_content else ""


TOOL_MAP = {
    # Basic File Operations
    "read_file": lambda _, i: read_file(i['path']),
    "grep_file": lambda _, i: grep_file(i['path'], i['pattern']),
    "list_files": lambda s, _: list_files(s.sandbox_dir),
    "find_input": lambda s, _: find_input(s.sandbox_dir),
    "edit_file": lambda s, i: edit_file(i["path"], i["old_text"], i["new_text"], ligand_name=s.ligand_name),
    # Protein prep
    "fetch_and_save_pdb": lambda s, i: fetch_and_save_pdb(s.sandbox_dir, i["pdb_id"], i["output_pdb"]),
    "prepare_pdb_file_ligand": lambda s, i: prepare_pdb_file_ligand(
        s.sandbox_dir, i["pdb_id"], i["ph"], i["ligand_name"],
        test=getattr(s, "test_mode", False), mutation=getattr(s, "mutation", False),
        # --no-metals: remove every crystal ion, so that the systems of a series all have the same composition
        no_metals=getattr(s, "no_metals", False),
        # --assembly: rebuild the REMARK 350 biological assembly first, so the rest of the pipeline is unchanged
        assembly=getattr(s, "assembly", False),
    ),
    "add_caps": lambda s, i: add_caps(s.sandbox_dir, i["input_pdb"], i["pdb_id"]),
    "protonate_protein": lambda s, i: protonate_protein(s.sandbox_dir, i["input_pdb"], i["pdb_id"], i["ph"]),
    "rename_histidines": lambda s, i: rename_histidines(s.sandbox_dir, i["input_pdb"], i["pdb_id"]),
    # Ligand handling
    "set_ligand_protonation": lambda s, i: set_ligand_protonation(
        s.sandbox_dir, i["ligand_file"], i["rationale"], candidate_id=i.get("candidate_id"), smiles=i.get("smiles"), reference=i.get("reference"),
        site_pka_estimates=i.get("site_pka_estimates"),
    ),
    # --ligand-ff: set by the user, never by the LLM (it is not a tool argument); the same for both steps
    "param_ligand": lambda s, i: param_ligand(s.sandbox_dir, i["ligand_files"] if isinstance(i["ligand_files"], list) else [i["ligand_files"]], i["ligand_name"],
                                              ligand_ff=getattr(s, "ligand_ff", constants.DEFAULT_LIGAND_FF)),
    # AMBER-related
    "run_tleap_ligand": lambda s, i: run_tleap_ligand(s.sandbox_dir, i["ligand_mol2_file"], i["ligand_name"],
                                                      ligand_ff=getattr(s, "ligand_ff", constants.DEFAULT_LIGAND_FF)),
    "run_tleap_protein": lambda s, i: run_tleap_protein(
        s.sandbox_dir, i["pdb_id"], ligand_name=i.get("ligand_name"),
        # --protein-ff: set by the user, never by the LLM (it is not a tool argument)
        protein_ff=getattr(s, "protein_ff", constants.DEFAULT_PROTEIN_FF),
    ),
    # GROMACS-related
    "gromacs_equil": lambda s, i: gromacs_equil(
        s.sandbox_dir, i["input_gro"], i["md_temp"], ligand_name=i.get("ligand_name"), ligand_files=i.get("ligand_files"),
        test=getattr(s, "test_mode", False), ionic_conc=getattr(s, "ionic_conc", 0.15), n_replicas=getattr(s, "n_replicas", 1),
    ),
    "gromacs_production": lambda s, i: gromacs_production(
        s.sandbox_dir, i["input_gro"], i["npt_cpt_file"], i["md_temp"], i["md_duration"], ligand_name=i.get("ligand_name"),
        n_replicas=getattr(s, "n_replicas", 1),
    ),
    "gromacs_analysis": lambda s, i: gromacs_analysis(
        s.sandbox_dir, i["pdb_id"], i["input_xtc"], ligand_name=i.get("ligand_name"), n_replicas=getattr(s, "n_replicas", 1),
    ),
    # the user is always prompted before extending (never in test mode)
    "extend_production": lambda s, i: extend_production(
        s.sandbox_dir, s.pdb_id, i["extension_ns"], i["reason"], ligand_name=s.ligand_name,
        n_replicas=getattr(s, "n_replicas", 1), test=getattr(s, "test_mode", False),
    ),
    # MMPBSA-related (not run in test mode; the user is prompted if the production run is not converged)
    "run_gmxMMPBSA": lambda s, i: run_gmxMMPBSA(
        s.sandbox_dir, i["pdb_id"], i["md_temp"], ionic_conc=getattr(s, "ionic_conc", 0.15),
        n_replicas=getattr(s, "n_replicas", 1), test=getattr(s, "test_mode", False),
        # --mmpbsa: run even if some convergence criteria are not met (the user and the agent are told); otherwise ask the user
        run_if_not_converged=True if getattr(s, "mmpbsa", False) else None,
    ),
    # Geometric measurements (MDAnalysis, md.tpr + md.xtc of each replica)
    "measure_geometry": lambda s, i: measure_geometry(
        s.sandbox_dir, i["measurements"], begin_ns=i.get("begin_ns"), end_ns=i.get("end_ns"), step=i.get("step", 1),
        threshold=i.get("threshold"), n_replicas=getattr(s, "n_replicas", 1),
        structure=i.get("structure"), trajectory=i.get("trajectory"),
    ),
    # # RAG tools
    "search_papers": lambda _, i: search_papers(i["query"]),
}
