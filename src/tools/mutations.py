"""
Engineered mutations of the crystal structure (SEQADV records 'ENGINEERED MUTATION' of the PDB file).

Crystal structures often carry mutations introduced for expression or crystallisation (e.g. cysteine-free or
thermostabilised constructs), but engineered mutations can also be the system under study (e.g. a cavity mutant that
creates the binding site). Reverting them to the reference (wild-type) sequence is therefore a scientific choice:
  - default: the crystal sequence is kept; the mutations are only reported (with the closest ligand distance of the
    reverted side chain and warnings);
  - --mutation: the user chooses which mutations to revert (all, none or a selection);
  - --mutation --test: the mutations are reverted automatically (no prompt), except those whose reverted side chain
    would clash with the ligand, which are kept.
The decision is saved to {pdb_id}_mutations.json and reused if preparation is run again (the user is not asked twice).
Side chains are rebuilt by PDBFixer (template geometry, no rotamer search) and relaxed by energy minimisation.
"""
import json
from pathlib import Path

import numpy as np
from openmm.app import PDBFile
from pdbfixer import PDBFixer

from src import constants
from src.utils import get_class_logger, is_non_interactive

logger = get_class_logger(__name__, log_to_file=False)  # also written to run.log (gmx_utils.attach_run_log)

STANDARD_RESIDUES = {"ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
                     "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL"}
SPECIAL_RESIDUES = {"CYS": "cysteine (possible disulfide bond)", "PRO": "proline (backbone conformation)", "GLY": "glycine (backbone flexibility)"}


def find_engineered_mutations(pdb_file: str | Path) -> list[dict]:
    """SEQADV records whose comment contains ENGINEERED (PDB format, columns as in the PDB v3.3 specification)."""
    mutations = []
    for line in Path(pdb_file).read_text().splitlines():
        if not line.startswith("SEQADV") or "ENGINEERED" not in line[49:70].upper():
            continue
        crystal, reference = line[12:15].strip(), line[39:42].strip()
        mutations.append({
            "chain": line[16].strip(), "resnum": line[18:22].strip(), "icode": line[22].strip(),
            "crystal": crystal, "reference": reference,
            "database": f"{line[24:28].strip()} {line[29:38].strip()}".strip(), "comment": line[49:70].strip(),
        })
    return mutations


def mutation_label(m: dict) -> str:
    return f"{m['chain']}:{m['crystal']}{m['resnum']}{m['icode']}->{m['reference']}"


def _ligand_heavy_atoms(pdb_file: Path, ligand_name: str | None) -> np.ndarray:
    """Coordinates (Å) of the heavy atoms of all copies of the ligand in the original PDB file (alternate location A)."""
    if not ligand_name:
        return np.empty((0, 3))
    xyz = []
    for line in pdb_file.read_text().splitlines():
        if (line.startswith("HETATM") and line[17:20].strip() == ligand_name and line[16] in (" ", "A")
                and line[76:78].strip().upper() != "H"):
            xyz.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
    return np.array(xyz).reshape(-1, 3)


def _revertible(m: dict, present: set[tuple[str, str]]) -> str | None:
    """Reason why a mutation cannot be reverted, or None."""
    if m["crystal"] not in STANDARD_RESIDUES or m["reference"] not in STANDARD_RESIDUES:
        return "not a substitution between standard amino acids"
    if m["icode"]:
        return "residue with an insertion code"
    if (m["chain"], m["resnum"]) not in present:
        return "residue not modelled in the crystal structure"
    return None


def apply_mutations(fixer: PDBFixer, mutations: list[dict]) -> None:
    """Reverts the given mutations in a PDBFixer object (call before findMissingResidues/findMissingAtoms)."""
    by_chain = {}
    for m in mutations:
        by_chain.setdefault(m["chain"], []).append(f"{m['crystal']}-{m['resnum']}-{m['reference']}")
    for chain, changes in by_chain.items():
        fixer.applyMutations(changes, chain)


def _assess(pdb_file: Path, mutations: list[dict], ligand_name: str | None) -> None:
    """Adds 'revertible', 'warnings' and the closest ligand distance of the reverted side chain (trial revert) to each mutation."""
    fixer = PDBFixer(filename=str(pdb_file))
    fixer.removeHeterogens(keepWater=False)
    present = {(r.chain.id, r.id) for r in fixer.topology.residues()}
    for m in mutations:
        reason = _revertible(m, present)
        m["revertible"] = reason is None
        m["warnings"] = [] if reason is None else [f"cannot be reverted: {reason}"]
        for residue in (m["crystal"], m["reference"]):
            if m["revertible"] and residue in SPECIAL_RESIDUES:
                m["warnings"].append(f"involves a {SPECIAL_RESIDUES[residue]}")
        m["closest_ligand_distance_A"] = None
        m["ligand_clash"] = False

    revertible = [m for m in mutations if m["revertible"]]
    ligand = _ligand_heavy_atoms(pdb_file, ligand_name)
    if not revertible or len(ligand) == 0:
        return
    apply_mutations(fixer, revertible)
    fixer.findMissingResidues()
    fixer.missingResidues = {}  # only rebuild the mutated side chains in this trial
    fixer.findMissingAtoms()
    fixer.addMissingAtoms()
    positions = np.array([[p.x, p.y, p.z] for p in fixer.positions]) * 10.0  # nm -> Å
    residues = {(r.chain.id, r.id): r for r in fixer.topology.residues()}
    for m in revertible:
        residue = residues[(m["chain"], m["resnum"])]
        xyz = positions[[a.index for a in residue.atoms() if a.element is None or a.element.symbol != "H"]]
        distance = float(np.min(np.linalg.norm(xyz[:, None] - ligand[None], axis=2)))
        m["closest_ligand_distance_A"] = round(distance, 2)
        if distance < constants.MUTATION_LIGAND_CLASH_A:
            m["ligand_clash"] = True
            m["warnings"].append(f"the reverted side chain would be {distance:.1f} Å from the ligand (clash; the mutation may "
                                 f"create the binding site being studied)")


def _describe(i: int, m: dict) -> str:
    distance = f"; closest ligand heavy atom after revert {m['closest_ligand_distance_A']:.1f} Å" if m["closest_ligand_distance_A"] is not None else ""
    warnings = f"  WARNING: {'; '.join(m['warnings'])}" if m["warnings"] else ""
    return f"  {i}. {mutation_label(m)} (reference {m['database']}){distance}{warnings}"


def _ask_user(pdb_id: str, mutations: list[dict]) -> set[int]:
    """Indices (1-based) of the mutations the user wants to revert."""
    revertible = {i for i, m in enumerate(mutations, start=1) if m["revertible"]}
    print(f"\n[Engineered mutations] {pdb_id}.pdb contains {len(mutations)} engineered mutation(s) (SEQADV records). They can be reverted "
          "to the reference (wild-type) sequence, or kept as in the crystal structure (e.g. when they create the binding site being studied).")
    for i, m in enumerate(mutations, start=1):
        print(_describe(i, m))
    if not revertible:
        print("None of them can be reverted: the crystal sequence is kept.")
        return set()
    while True:
        answer = input("Revert which mutations? Enter 'all', 'none', or numbers separated by commas (e.g. 1,4): ").strip().lower()
        if answer == "all":
            return revertible
        if answer == "none":
            return set()
        try:
            chosen = {int(x) for x in answer.replace(" ", "").split(",") if x}
        except ValueError:
            chosen = set()
        if chosen and chosen <= revertible:
            return chosen
        print(f"Please answer 'all', 'none' or numbers among {sorted(revertible)}.")


def decide_mutations(sandbox_dir: str | Path, pdb_id: str, ligand_name: str | None, test: bool = False,
                     mutation: bool = False) -> tuple[list[dict], str]:
    """
    Detects the engineered mutations of {pdb_id}.pdb and decides which ones to revert: none by default; with --mutation,
    the user chooses (in test mode, all except those clashing with the ligand, without prompt). A previous decision saved
    in {pdb_id}_mutations.json is reused. Returns the mutations to revert and a summary for the agent.
    """
    sandbox_dir = Path(sandbox_dir)
    pdb_file = sandbox_dir / f"{pdb_id}.pdb"
    record_file = sandbox_dir / f"{pdb_id}_mutations.json"
    mutations = find_engineered_mutations(pdb_file)
    if not mutations:
        return [], "No engineered mutation (SEQADV records) in the crystal structure."

    labels = [mutation_label(m) for m in mutations]
    previous = json.loads(record_file.read_text()) if record_file.exists() else None
    if previous and [mutation_label(m) for m in previous["mutations"]] == labels:
        mutations, decision = previous["mutations"], previous["decision"]
        logger.info(f"Engineered mutations: reusing the previous decision ({decision}) from {record_file.name}")
    else:
        _assess(pdb_file, mutations, ligand_name)
        if not mutation:
            chosen, decision = set(), "kept as in the crystal structure (default; --mutation to revert them)"
        elif test or is_non_interactive():
            # test mode or --no-prompt: revert automatically, except mutations whose reverted side chain would clash with the ligand
            chosen = {i for i, m in enumerate(mutations, start=1) if m["revertible"] and not m["ligand_clash"]}
            decision = (f"reverted automatically (--mutation {'--test' if test else '--no-prompt'}), except mutations clashing "
                        f"with the ligand, which are kept")
        else:
            chosen = _ask_user(pdb_id, mutations)
            decision = "chosen by the user (--mutation)"
        for i, m in enumerate(mutations, start=1):
            m["reverted"] = i in chosen
        record_file.write_text(json.dumps({"pdb_id": pdb_id, "decision": decision, "mutations": mutations}, indent=2))

    reverted = [m for m in mutations if m["reverted"]]
    kept = [m for m in mutations if not m["reverted"]]
    for m in reverted:
        if m["warnings"]:
            logger.warning(f"Reverting {mutation_label(m)} although: {'; '.join(m['warnings'])}")
    summary = (f"Engineered mutations ({len(mutations)}, decision: {decision}; details in {record_file.name}): "
               f"reverted to the reference sequence: {', '.join(mutation_label(m) for m in reverted) or 'none'}; "
               f"kept as in the crystal: {', '.join(mutation_label(m) for m in kept) or 'none'}.")
    warned = [f"{mutation_label(m)}: {'; '.join(m['warnings'])}" for m in reverted if m["warnings"]]
    if warned:
        summary += " WARNING for reverted mutations: " + " | ".join(warned) + ". Report this to the user."
    logger.info(summary)
    return reverted, summary
