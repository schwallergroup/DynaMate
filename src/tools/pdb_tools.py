import os
import shutil
from pathlib import Path
from pdbfixer import PDBFixer
from pdbfixer.pdbfixer import proteinResidues
from src.tools.mutations import apply_mutations, decide_mutations, mutation_label
from src.tools.tags import (CONSTRUCT_TAG, analyse_construct_tags, drop_tag_residues, summarize_construct_tags,
                            trim_sequence)
from openmm.app import PDBFile
from openmm import unit
from Bio.PDB import PDBList
import subprocess, shlex
import MDAnalysis as mda  # type: ignore
import numpy as np
from collections import defaultdict
from rdkit import Chem, rdBase
from rdkit.Chem import AllChem
import traceback
from pathlib import Path
from src import constants
from src.utils import get_class_logger
from src.tools.ligand_protonation import protonate_ligand, summarize_record, LigandProtonationError

logger = get_class_logger(__name__, log_to_file=False)


class NoLigand(Exception):
    def __init__(self, message):
        super().__init__(message)


def classify_removed_heterogens(topology, positions, removed, ligand_name: str = None) -> list[dict]:
    """
    Describes the heterogen residues PDBFixer is about to delete, so that none of them disappears silently.

    removeHeterogens() deletes every residue that is not a standard amino acid, nucleotide or water, and says
    nothing. Most of those are crystallisation additives and removing them is right, but a covalently attached
    group - an N-linked glycan on an ASN, a lipid anchor - is part of the molecule being simulated, and dropping
    it changes the system (1D3D is simulated deglycosylated). They are told apart geometrically rather than from
    the LINK records, which PDBFixer does not read and many entries do not have: a heterogen heavy atom within
    constants.HETEROGEN_COVALENT_MAX_A of a protein heavy atom is bonded to it.

    The simulated ligand and the metal ions are left out: both are extracted from the original PDB file and
    reported by their own machinery, so listing them here would report the same removal twice.

    Args:
        topology, positions: the PDBFixer topology and positions, BEFORE removeHeterogens is called.
        removed: the Residue objects removeHeterogens returns.
        ligand_name: residue name of the ligand being simulated, which is extracted separately, or None.
    Returns:
        One dict per heterogen, with its name, label, number of heavy atoms and the protein residue it is
        bonded to (None when it is not bonded to the protein).
    """
    coords = np.array(positions.value_in_unit(unit.angstrom))
    standard = set(proteinResidues)
    protein_atoms, protein_label = [], {}
    for residue in topology.residues():
        if residue.name not in standard:
            continue
        for atom in residue.atoms():
            if atom.element is not None and atom.element.symbol != "H":
                protein_atoms.append(atom.index)
                protein_label[atom.index] = f"{residue.name} {residue.chain.id}{residue.id}"
    if not protein_atoms:
        return []
    protein_coords = coords[protein_atoms]

    heterogens = []
    for residue in removed:
        heavy = [a.index for a in residue.atoms() if a.element is not None and a.element.symbol != "H"]
        if not heavy:
            continue
        # The ligand and the metals are reported by extract/find_metal_sites, not here
        if ligand_name is not None and residue.name == ligand_name:
            continue
        if len(heavy) == 1 and residue.name.strip() in constants.METAL_ELEMENTS:
            continue
        distances = np.linalg.norm(coords[heavy][:, None, :] - protein_coords[None, :, :], axis=2)
        nearest = int(np.unravel_index(distances.argmin(), distances.shape)[1])
        bonded = distances.min() < constants.HETEROGEN_COVALENT_MAX_A
        heterogens.append({
            "name": residue.name,
            "label": f"{residue.name} {residue.chain.id}{residue.id}",
            "n_heavy": len(heavy),
            "min_dist": float(distances.min()),
            "bonded_to": protein_label[protein_atoms[nearest]] if bonded else None,
        })
    return heterogens


CHAIN_ID_POOL = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"


def _biomolecules(lines: list[str]) -> list[dict]:
    """
    The biomolecules declared in REMARK 350: chains, symmetry operators and how they were determined.

    An entry usually declares several. The AUTHOR DETERMINED one is what a structural biologist would
    simulate; SOFTWARE DETERMINED entries are predictions that often include crystal-packing assemblies
    (4INS declares an author dimer and a PISA dodecamer), so they are used only as a fallback.
    """
    biomolecules, current = [], None
    for line in lines:
        if not line.startswith("REMARK 350"):
            continue
        body = line[11:].strip()
        if body.startswith("BIOMOLECULE:"):
            if current is not None:
                biomolecules.append(current)
            current = {"label": None, "author": False, "chains": [], "rows": []}
        elif current is None:
            continue
        elif "AUTHOR DETERMINED BIOLOGICAL UNIT:" in body:
            current["label"], current["author"] = body.split(":", 1)[1].strip(), True
        elif "SOFTWARE DETERMINED QUATERNARY STRUCTURE:" in body and not current["author"]:
            current["label"] = body.split(":", 1)[1].strip()
        elif body.startswith(("APPLY THE FOLLOWING TO CHAINS:", "AND CHAINS:")):
            current["chains"] += [c.strip() for c in body.split(":", 1)[1].split(",") if c.strip()]
        elif body.startswith("BIOMT"):
            try:
                current["rows"].append([float(x) for x in body.split()[2:6]])
            except ValueError:
                pass
    if current is not None:
        biomolecules.append(current)

    for b in biomolecules:                              # group the BIOMT rows into 3x4 operators
        b["operators"] = [np.array(b["rows"][i:i + 3]) for i in range(0, len(b["rows"]) - 2, 3)]
        b.pop("rows")
    return [b for b in biomolecules if b["chains"]]


def _chosen_biomolecule(lines: list[str]) -> dict | None:
    biomolecules = _biomolecules(lines)
    if not biomolecules:
        return None
    return next((b for b in biomolecules if b["author"]), biomolecules[0])


def find_biological_assembly(pdb_file: str) -> dict | None:
    """
    The biological assembly the depositor declares (REMARK 350), against what the coordinate file contains.

    The asymmetric unit is a crystallographic object, and simulating it as deposited is only right when the
    two coincide. Both ways of being wrong are silent: in 1STP the asymmetric unit is one chain but
    streptavidin is a tetramer whose biotin site is completed by Trp120 of the neighbouring subunit, so the
    deposited file alone has an incomplete pocket; 1BEB deposits two chains and declares two SEPARATE
    monomers, so simulating the file invents an interface that does not exist in solution.

    This only LOOKS: it runs on every preparation, so that a mismatch is reported even when the user did not
    ask for --assembly (build_biological_assembly is what rebuilds, and only on request). Reporting without
    rebuilding is the point - whether the deposited file is the right thing to simulate is the user's call,
    but it cannot be their call if nothing tells them the question exists.

    Returns None when the file has no REMARK 350, else {in_file, in_assembly, label, author_determined}.
    """
    try:
        with open(pdb_file) as f:
            lines = f.read().splitlines()
    except OSError as e:
        logger.warning(f"Biological assembly could not be read from {pdb_file}: {e}")
        return None
    chains_in_file = {line[21] for line in lines if line.startswith("ATOM")}
    chosen = _chosen_biomolecule(lines)
    if chosen is None or not chains_in_file:
        return None
    return {
        "in_file": len(chains_in_file),
        "in_assembly": len(chosen["chains"]) * max(len(chosen["operators"]), 1),
        "label": chosen["label"] or "unstated",
        "author_determined": chosen["author"],
    }


def summarize_assembly_mismatch(info: dict | None) -> str:
    """Report for the agent when the deposited file is not the biological unit and --assembly was not given."""
    if not info or info["in_file"] == info["in_assembly"]:
        return ""
    source = "the depositor" if info["author_determined"] else "structure-analysis software"
    if info["in_assembly"] > info["in_file"]:
        consequence = ("the simulated system is missing part of itself: a site completed by a neighbouring "
                       "subunit is incomplete here (in 1STP, Trp120 of the next subunit is 3.7 A from biotin), "
                       "so a pocket can be open to the solvent on the side where the real protein has a wall")
    else:
        consequence = ("the deposited file holds more copies than the biological unit, so simulating it as it "
                       "stands INVENTS an interface that does not exist in solution, and any contact or "
                       "stability measured across that interface is an artifact of the crystal")
    return (f"\n{ASSEMBLY_MISMATCH_TAG}: {source} declares the biological unit to be {info['label']} "
            f"({info['in_assembly']} chain(s)), but the deposited file contains {info['in_file']} chain(s), "
            f"and that is what is being simulated. Consequence: {consequence}. The run was NOT changed: "
            f"rebuilding the assembly happens only when the user asks for it with --assembly. You MUST say in "
            f"the final summary which oligomeric state was simulated, that it differs from the declared "
            f"biological unit, and that --assembly rebuilds the declared one. Do not rebuild it yourself.")


def build_biological_assembly(pdb_file: str, output_pdb: str) -> dict | None:
    """
    Writes the declared biological assembly: every chain of the chosen biomolecule, once per REMARK 350 BIOMT
    operator, with unique chain IDs and the SEQRES/SEQADV records duplicated to match.

    The asymmetric unit is a crystallographic object, and simulating it as deposited is only right when the
    two coincide. Both ways of being wrong are silent: in 1STP the asymmetric unit is one chain but
    streptavidin is a tetramer whose biotin site is completed by Trp120 of the neighbouring subunit (3.70 A
    away once the operators are applied), so the deposited file alone has a pocket missing a wall; 1BEB
    deposits two chains and declares two SEPARATE monomers, so simulating the file invents an interface that
    does not exist in solution. This runs only when the user asks for it with --assembly - DynaMate does not
    decide on its own that a deposited file is the wrong thing to simulate.

    Two deliberate simplifications, both documented in the returned summary:
      - ATOM records are copied for every operator, HETATM records only for the FIRST (identity) copy. Only
        one ligand is simulated, so the other subunits are apo; the crystal ions and waters follow the same
        rule rather than being multiplied into symmetry-related positions.
      - the first copy keeps the deposited chain IDs, so its SEQRES, SEQADV and ligand records are unchanged.

    The output is an ordinary multi-chain PDB file, which is the point: every later step (metal detection,
    PDBFixer, capping against SEQRES, mutation detection, tleap) reads it without knowing an expansion
    happened. Returns None when the file declares no assembly, or when it already matches the deposited file.
    """
    with open(pdb_file) as f:
        lines = f.read().splitlines()
    chosen = _chosen_biomolecule(lines)
    if chosen is None:
        return None
    operators = chosen["operators"] or [np.hstack([np.eye(3), np.zeros((3, 1))])]
    wanted = set(chosen["chains"])
    chains_in_file = sorted({line[21] for line in lines if line.startswith("ATOM")})
    if len(operators) == 1 and wanted == set(chains_in_file):
        return None                                     # the deposited file already is the assembly

    # chain of the deposited file + copy index -> chain ID of the assembly. Heterogen-only chains count as
    # taken even though they are never expanded: handing one of their identifiers to a protein copy would
    # merge the copy with the waters that already use it.
    taken = {line[21] for line in lines if line.startswith(("ATOM", "HETATM"))}
    free = [c for c in CHAIN_ID_POOL if c not in taken]
    mapping = {}
    for copy in range(len(operators)):
        for chain in chosen["chains"]:
            if copy == 0:
                mapping[(chain, copy)] = chain
            elif free:
                mapping[(chain, copy)] = free.pop(0)
    if len(mapping) < len(operators) * len(chosen["chains"]):
        logger.warning("Not enough free chain identifiers to build the biological assembly")
        return None

    header, serial = [], 0
    for line in lines:                                  # keep the header, minus what the expansion invalidates
        if line.startswith(("SEQRES", "SEQADV", "SSBOND", "CONECT", "MASTER", "END", "ATOM", "HETATM", "TER",
                            "ANISOU")):
            continue
        header.append(line)
    # One copy of SEQRES/SEQADV per new chain, so that capping against the sequence and SEQADV still work. The
    # records of one chain MUST stay contiguous: the PDB reader starts a new sequence whenever the chain
    # identifier changes, so interleaving the copies would split each sequence into unusable fragments.
    for record, column in (("SEQRES", 11), ("SEQADV", 16)):   # chain identifier column of each record type
        for (chain, _), new_chain in sorted(mapping.items(), key=lambda kv: (kv[0][1], kv[0][0])):
            for line in lines:
                if line.startswith(record) and line[column] == chain:
                    header.append(line[:column] + new_chain + line[column + 1:])

    def transformed(line, copy, rotation, translation):
        nonlocal serial
        xyz = rotation @ np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])]) + translation
        serial += 1
        return (f"{line[:6]}{serial:5d}{line[11:21]}{mapping[(line[21], copy)]}{line[22:30]}"
                f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}{line[54:]}")

    body = []
    for copy, operator in enumerate(operators):
        rotation, translation = operator[:, :3], operator[:, 3]
        # ATOM and HETATM are written in separate, chain-by-chain blocks, each closed by TER, so that the
        # protein of a chain is never read as one chain together with the heterogens that follow it
        for record in ("ATOM", "HETATM"):
            if record == "HETATM" and copy > 0:         # only the first copy carries the ligand, ions, waters
                continue
            for chain in chosen["chains"]:
                block = [transformed(line, copy, rotation, translation) for line in lines
                         if line.startswith(record) and line[21] == chain]
                if block:
                    body += block + ["TER"]
    # Heterogens on a chain that holds no polymer at all - entries that park every water on a chain of its own
    # - are kept once, untransformed: dropping them would silently lose the crystal waters, the kind of quiet
    # deletion --assembly exists to avoid. Heterogens on a polymer chain that the assembly DISCARDS (the 5 SO4
    # on chain B of 1BEB, the second Zn of 4INS) go with that chain: they belong to a subunit that is not part
    # of the biological unit.
    orphans = [line for line in lines
               if line.startswith("HETATM") and line[21] not in wanted and line[21] not in chains_in_file]
    if orphans:
        serial_offset = serial
        body += [f"{line[:6]}{serial_offset + i + 1:5d}{line[11:]}" for i, line in enumerate(orphans)] + ["TER"]
        serial += len(orphans)

    with open(output_pdb, "w") as out:
        out.write("\n".join(header + body + ["END"]) + "\n")

    summary = {
        "label": chosen["label"] or "unstated",
        "author_determined": chosen["author"],
        "n_operators": len(operators),
        "chains_in_file": len(chains_in_file),
        "chains_in_assembly": len(mapping),
        "chain_map": {f"{c}/copy{i}": n for (c, i), n in sorted(mapping.items(), key=lambda kv: kv[1])},
    }
    logger.info(f"Biological assembly ({summary['label']}) built from {pdb_file}: {summary['chains_in_file']} "
                f"chain(s) expanded to {summary['chains_in_assembly']} by {len(operators)} BIOMT operator(s), "
                f"written to {output_pdb}")
    return summary


def summarize_built_assembly(summary: dict | None) -> str:
    """Report for the agent of the assembly that was built (build_biological_assembly)."""
    if not summary:
        return ""
    source = "the depositor" if summary["author_determined"] else "structure-analysis software"
    return (f"\n{ASSEMBLY_TAG}: --assembly was given, so the biological assembly was rebuilt before preparation "
            f"instead of simulating the deposited file. {source} declares the biological unit to be "
            f"{summary['label']}: the {summary['chains_in_file']} deposited chain(s) were expanded to "
            f"{summary['chains_in_assembly']} by applying the {summary['n_operators']} REMARK 350 symmetry "
            f"operator(s) ({summary['chain_map']}). Only the first copy carries the ligand, the crystal ions "
            f"and the waters, so the other subunits are apo and the system has ONE ligand. Say in the final "
            f"summary that the simulated system is the {summary['label']} biological assembly and not the "
            f"deposited asymmetric unit, and that only one of the subunits is occupied.")


def summarize_removed_heterogens(heterogens: list[dict]) -> str:
    """Report for the agent of the heterogens deleted by fix_pdb_file (classify_removed_heterogens)."""
    if not heterogens:
        return ""
    covalent = [h for h in heterogens if h["bonded_to"]]
    free = [h for h in heterogens if not h["bonded_to"]]
    additives = [h for h in free if h["name"] in constants.CRYSTALLISATION_ADDITIVES]
    others = [h for h in free if h["name"] not in constants.CRYSTALLISATION_ADDITIVES]

    message = ""
    if covalent:
        attachments = ", ".join(f"{h['label']} bonded to {h['bonded_to']} ({h['min_dist']:.2f} A)"
                                for h in covalent)
        message += (f"\n{HETEROGEN_COVALENT_TAG}: {len(covalent)} residue(s) covalently bonded to the protein "
                    f"were deleted with the other heterogens: {attachments}. A covalently attached group is part "
                    f"of the molecule, not a crystallisation additive, so the simulated system is the unmodified "
                    f"protein (a glycan removed this way means it is simulated deglycosylated). DynaMate has no "
                    f"parameters for such a group and cannot keep it. Report this to the user in the final "
                    f"summary, naming each residue and the protein residue it was attached to, so that they can "
                    f"judge whether it matters for their question.")
    if others:
        message += (f"\n{HETEROGEN_REMOVED_TAG}: {', '.join(h['label'] for h in others)} removed from the "
                    f"structure: cofactors and other heterogens are not simulated. Mention them in the final "
                    f"summary.")
    if additives:
        counts = defaultdict(int)
        for h in additives:
            counts[h["name"]] += 1
        listed = ", ".join(f"{name} x{n}" if n > 1 else name for name, n in sorted(counts.items()))
        message += (f"\n{HETEROGEN_REMOVED_TAG}: {listed} removed as crystallisation additives "
                    f"(cryoprotectants, buffers, precipitants). This is expected and needs no action.")
    return message


def fix_pdb_file(input_pdb: str, fixed_pdb: str, mutations: list[dict] | None = None,
                 ligand_name: str = None) -> tuple[list[str], list[dict]]:
    """
    This is a publically available API that fixes a PDB file using PDBFixer and writes the output to a new file. This
    function should only be called when the input PDB file is known to have  issues, otherwise it may introduce new problems.
    Actions applied:
      - Substitutes the nonstandard residues PDBFixer knows (e.g. selenomethionine MSE -> MET), keeping the
        coordinates of the residue
      - Removes heterogens (ligands, ions), keeps waters
      - Finds missing residues (from the SEQRES records)
      - Finds missing atoms
      - Adds missing residues (including missing terminal residues) and missing heavy atoms (but no hydrogens)

      - Optionally reverts engineered mutations to the reference sequence (side chains rebuilt by PDBFixer)

    Args:
        input_pdb (str): The path where the faulty PDB file is located.
        fixed_pdb (str): The path where we save the fixed PDB file.
        mutations (list[dict]): Engineered mutations to revert (from mutations.decide_mutations), or None.
        ligand_name (str): Residue name of the ligand being simulated, which is extracted separately and so is
            left out of the removed-heterogen report, or None.
    Returns:
        (substitutions, removed_heterogens): labels of the nonstandard residues that were substituted, e.g.
        ["MSE A151 -> MET"], and the heterogens deleted (see classify_removed_heterogens).
    """
    # Load a PDB file
    fixer = PDBFixer(filename=input_pdb)

    # Substitute the nonstandard residues (selenomethionine MSE -> MET, ...) BEFORE removing the heterogens: they are
    # written as HETATM, so removeHeterogens would delete the whole residue, backbone included. With SEQRES records
    # the deleted residue is then rebuilt from scratch as a "missing residue", which throws away its crystal
    # coordinates (side chains several A away); without SEQRES it is not rebuilt at all and leaves a chain break that
    # nothing reports and that tleap turns into a stretched peptide bond. Substituting first keeps every coordinate:
    # only the selenium is replaced by a sulfur, at the shorter C-S bond length.
    fixer.findNonstandardResidues()
    # PDBFixer also lists residues whose standard name is their own (a glycosylated ASN, say): nothing is
    # substituted there, so reporting it would only add noise.
    substitutions = [f"{residue.name} {residue.chain.id}{residue.id} -> {new_name}"
                     for residue, new_name in fixer.nonstandardResidues if residue.name != new_name]
    rename = {residue.name: new_name for residue, new_name in fixer.nonstandardResidues}
    fixer.replaceNonstandardResidues()
    if substitutions:
        logger.info(f"Nonstandard residues substituted by PDBFixer: {', '.join(substitutions)}")
    # Keep SEQRES consistent with the substituted names, otherwise findMissingResidues
    # cannot match the chain to its sequence and silently adds nothing to it
    for seq in fixer.sequences:
        seq.residues = [rename.get(name, name) for name in seq.residues]
    
    # Remove heterogens (ligands, ions) but keep water molecules. The deleted residues are classified against the
    # positions as they are now, BEFORE the deletion: removeHeterogens returns the Residue objects it dropped, and
    # a covalently attached one (an N-linked glycan, say) silently changes the system that is simulated.
    pre_positions = fixer.positions
    pre_topology = fixer.topology
    dropped = fixer.removeHeterogens(keepWater=True)
    removed_heterogens = classify_removed_heterogens(pre_topology, pre_positions, dropped, ligand_name=ligand_name)
    for heterogen in removed_heterogens:
        if heterogen["bonded_to"]:
            logger.warning(f"{HETEROGEN_COVALENT_TAG}: {heterogen['label']} is covalently bonded to "
                           f"{heterogen['bonded_to']} ({heterogen['min_dist']:.2f} A) and was removed with the "
                           f"other heterogens")
    if removed_heterogens:
        logger.info(f"Heterogens removed by PDBFixer: "
                    f"{', '.join(h['label'] for h in removed_heterogens)}")

    # Identify missing residues on the crystal sequence (SEQRES): after a mutation the sequences would no longer match
    # and PDBFixer would silently skip the chain
    fixer.findMissingResidues()

    # The SEQRES sequence is that of the construct: the unresolved residues of the expression tag are in it and
    # would be rebuilt like any missing residue, which invents a non-native tail and moves the charged terminus
    # onto it. They are taken out of the rebuilding here (src/tools/tags.py), before the atoms are added.
    drop_tag_residues(fixer, analyse_construct_tags(input_pdb))

    # Revert the chosen engineered mutations (before looking for missing atoms, so that the side chains are rebuilt).
    # The number of residues does not change, so the missing residues found above stay valid.
    if mutations:
        apply_mutations(fixer, mutations)
        logger.info(f"Reverted engineered mutations: {', '.join(mutation_label(m) for m in mutations)}")

    # Identify missing atoms
    fixer.findMissingAtoms()

    if fixer.missingResidues:
        logger.warning(f"Missing residues detected, they are added by PDBFixer: {fixer.missingResidues}")

    # Apply fixes (adds missing residues and heavy atoms, no hydrogens)
    fixer.addMissingAtoms()

    # Save fixed PDB, keeping the original chain IDs: add_caps matches each chain with its SEQRES record by chain ID
    # to decide which chain ends are truncated (with renamed chains, e.g. L/H/I -> A/B/C, real termini were capped).
    # Residues are still renumbered sequentially per chain (as without keepIds): the original numbers can have insertion
    # codes and PDBFixer can give rebuilt loop residues numbers that already exist, which breaks later per-residue steps.
    for chain in fixer.topology.chains():
        for index, residue in enumerate(chain.residues(), start=1):
            residue.id = str(index)  # more than 4 digits: writeFile falls back to its own sequential numbering
            residue.insertionCode = ""
    with open(fixed_pdb, "w") as out:
        PDBFile.writeFile(fixer.topology, fixer.positions, out, keepIds=True)

    return substitutions, removed_heterogens


def fetch_and_save_pdb(sandbox_dir: str, pdb_id: str, output_pdb: str) -> str:
    """
    This is a publically available API that fetches a PDB file from the RCSB server and saves it locally.
    Then parses it with Bio.PDB.PDBParser to ensure it's valid. This function
    should only be called if you were not provided with a local PDB file.

    Args:
        pdb_id (str): The 4-character PDB ID (e.g., '1abc').
        output_pdb (str): The path to save the fetched PDB file. This file should end in ".pdb".
    """
    pdb_id = pdb_id.upper()

    # Download PDB file
    try:
        pdbl = PDBList()
        fetched_file = pdbl.retrieve_pdb_file(pdb_id, pdir=sandbox_dir, file_format="pdb")

        output_pdb = sandbox_dir / f"{pdb_id}.pdb"

        with open(fetched_file, "r") as infile, open(output_pdb, "w") as outfile:
            outfile.write(infile.read())

        return f"PDB {pdb_id} downloaded successfully to {output_pdb}"

    except Exception:
        return f"Error fetching PDB {pdb_id}: {traceback.format_exc()}"

def check_pdb_ligand(sandbox_dir: str, pdb_id: str, ligand_name: str = None) -> str:
    """
    This is a publically available API that checks if a PDB file is valid by attempting to parse it with Bio.PDB.PDBParser.

    Args:
        pdb_id (str): The 4-character PDB ID (e.g., '1abc').
        ligand_name (str): Optional: the name of the ligand if a protein-ligand complex should be simulated.
    """
    pdb_file = sandbox_dir / f"{pdb_id}.pdb"

    if ligand_name is not None and ligand_name not in ["XXX", "None", "None_h"]:
        # Check if ligand is present in the PDB file
        with open(pdb_file, "r") as f:
            lines = f.readlines()
            ligand_present = any(line.startswith("HETATM") and ligand_name in line for line in lines)

        if not ligand_present:
            logger.info(f"Ligand {ligand_name} not found in PDB file {pdb_file}.")
            raise NoLigand(f"Ligand {ligand_name} not found in PDB file {pdb_file}.")
            
        #Check if ligand is covalent
        with open(pdb_file, "r") as f:
            lines = f.readlines()
            ligand_covalent = any(line.startswith("LINK") and ligand_name in line for line in lines)
        
        if ligand_covalent:
            logger.info(f"Ligand {ligand_name} appears to be covalently bound in PDB file {pdb_file}. DynaMate doesn't support the parameterization of covalently bound ligands. This system cannot be processed.")
            raise NoLigand(f"Ligand {ligand_name} appears to be covalently bound in PDB file {pdb_file}. DynaMate doesn't support the parameterization of covalently bound ligands. This system cannot be processed.")

        # Count number of ligands
        with open(pdb_file, "r") as f:
            lines = f.readlines()
            ligand_count = sum(1 for line in lines if line.startswith("HET ") and ligand_name in line)
            logger.info(f"There is(are) {ligand_count} ligand(s) called {ligand_name} in {pdb_file}.")

    # Check for modified residues
    with open(pdb_file, "r") as f:
        lines = f.readlines()
        modified_residues = [line for line in lines if line.startswith("MODRES")]
        logger.info("There are ", len(modified_residues), "modified residues, which are", modified_residues, ". This should be checked and the corresponding residues modified to standard residues. If they can't be modified to standard residues, the system can't be processed.")

    return "PDB file check completed successfully."

def find_metal_sites(pdb_file: str, ligand_name: str | None = None) -> list[dict]:
    """
    Finds the metal ions of the ORIGINAL crystal structure and the protein residues that coordinate them.

    This must be called before fix_pdb_file: PDBFixer removes every heterogen except water, so the metals are
    gone from the prepared structure. classify_metal_sites then decides, from the element and from the elements
    of the coordinating atoms found here, which ions are put back into the structure given to tleap.

    Args:
        pdb_file (str): The original PDB file ({pdb_id}.pdb), with its HETATM records.
        ligand_name (str): The ligand being simulated, whose atoms count as coordinating atoms.
    Returns:
        One dict per metal ion: element, resname, chain, resseq, its HETATM line, the coordinating atoms
        (with their elements) and the number of coordinating waters.
    """
    metals, protein_atoms, waters = [], [], []
    with open(pdb_file) as f:
        for line in f:
            if not line.startswith(("ATOM", "HETATM")):
                continue
            altloc = line[16]
            if altloc not in (" ", "A"):                      # only the first alternate conformation
                continue
            resname = line[17:20].strip()
            element = (line[76:78].strip() or line[12:16].strip()[:2]).upper()
            try:
                xyz = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
            except ValueError:
                continue
            label = f"{resname} {line[21]}{line[22:26].strip()}"
            # A metal is a single-atom heterogen whose element is in the table (excludes e.g. the SE of MSE)
            if line.startswith("HETATM") and element in constants.METAL_ELEMENTS and resname == element:
                metals.append({"element": element, "resname": resname, "chain": line[21],
                               "resseq": line[22:26].strip(), "xyz": xyz, "label": label, "line": line})
            elif resname in constants.METAL_IGNORE_RESNAMES:
                waters.append(xyz)
            elif line.startswith("ATOM") or resname == ligand_name:
                protein_atoms.append({"xyz": xyz, "label": label, "atom": line[12:16].strip(), "element": element})

    for metal in metals:
        partners, donor_elements, n_water = [], set(), 0
        for atom in protein_atoms:
            d = sum((metal["xyz"][k] - atom["xyz"][k]) ** 2 for k in range(3)) ** 0.5
            if d <= constants.METAL_COORDINATION_DIST_A:
                partners.append(f"{atom['label']} {atom['atom']} ({d:.1f} A)")
                donor_elements.add(atom["element"])
        for xyz in waters:
            d = sum((metal["xyz"][k] - xyz[k]) ** 2 for k in range(3)) ** 0.5
            if d <= constants.METAL_COORDINATION_DIST_A:
                n_water += 1
        metal["partners"] = partners
        metal["donor_elements"] = donor_elements
        metal["n_water"] = n_water
    return metals


def classify_metal_sites(metals: list[dict], no_metals: bool = False) -> list[dict]:
    """
    Decides, for each metal ion found by find_metal_sites, whether it is kept in the simulation.

    An ion is kept when the non-bonded 12-6 model it would be given is able to describe its site: the ion must be
    a hard, closed-shell cation (constants.METAL_NONBONDED_ELEMENTS) and every protein or ligand atom coordinating
    it must be an oxygen (constants.METAL_HARD_DONOR_ELEMENTS). Those sites are held together by electrostatics
    and are reproduced well by a point charge with a fitted Lennard-Jones radius. Any other ion - a transition
    metal, or a hard ion with a nitrogen or sulfur donor - needs a bonded or a polarizable model to stay in place,
    so it is removed and the user is told rather than being given a site that quietly falls apart.

    With no_metals (--no-metals) every ion is removed whatever its site. That is wanted when several structures
    are simulated together and compared: the crystals of a series are rarely of the same date and quality, so the
    same ion is modelled in some entries and missing from others, and keeping each file's ions would give the
    systems different compositions. Removing all of them makes the series uniform, at the cost of simulating every
    structure as the apo protein.

    Args:
        metals (list[dict]): The output of find_metal_sites.
        no_metals (bool): --no-metals: remove every ion, including those the non-bonded model would describe well.
    Returns:
        The same dicts, each with "keep" (bool) and "reason" (str) added.
    """
    for m in metals:
        other = sorted(e for e in m["donor_elements"] if e not in constants.METAL_HARD_DONOR_ELEMENTS)
        if no_metals:
            m["keep"], m["reason"] = False, ("removed at the user's request (--no-metals), whatever its site: the "
                                             "ions of the structures being compared are left out so that every "
                                             "system has the same composition")
        elif m["element"] not in constants.METAL_NONBONDED_ELEMENTS:
            m["keep"], m["reason"] = False, (f"{m['element']} is a transition or soft metal: its bonds to the "
                                             f"protein are partly covalent and a non-bonded model cannot hold it "
                                             f"in the site")
        elif other:
            m["keep"], m["reason"] = False, (f"coordinated by {'/'.join(other)} as well as oxygen: a "
                                             f"{'/'.join(other)}-donor site needs a bonded model")
        elif (constants.METAL_ELEMENTS[m["element"]] == 1
              and len(m["partners"]) < constants.METAL_MONOVALENT_MIN_DONORS):
            m["keep"], m["reason"] = False, (f"monovalent ion held by {len(m['partners'])} protein atom(s), so it "
                                             f"comes from the crystallisation buffer rather than from a site: the "
                                             f"ionic strength of the solution is set by gmx genion instead")
        else:
            m["keep"], m["reason"] = True, ("hard closed-shell ion in an oxygen-only site: described by the "
                                            "non-bonded 12-6 model of Li & Merz")
    return metals


def summarize_metal_sites(metals: list[dict], no_metals: bool = False) -> str:
    """Message appended to the prepare_pdb_file_ligand output: which metal ions are kept and which are removed."""
    if not metals:
        return ""

    def describe(m):
        coord = ", ".join(m["partners"]) if m["partners"] else ("no protein atom within "
                                                                f"{constants.METAL_COORDINATION_DIST_A} A")
        water = f" and {m['n_water']} water molecule(s)" if m["n_water"] else ""
        return f"  - {m['label']}: coordinated by {coord}{water}; {m['reason']}"

    kept = [m for m in metals if m["keep"]]
    removed = [m for m in metals if not m["keep"]]
    message = ""

    if kept:
        message += (f"\n{METAL_KEPT_TAG}: {len(kept)} metal ion(s) of the crystal structure are kept in the "
                    f"simulation, with the Amber non-bonded 12-6 parameters for TIP3P water:\n"
                    + "\n".join(describe(m) for m in kept) +
                    "\nThey are saved to a separate file and are added back to the structure by "
                    "protonate_protein, after PDB2PQR has run. Do not try to add them yourself. Tell the user "
                    "which ions are kept and that they are described by a non-bonded model, so their "
                    "coordination geometry is not restrained.")

    if removed:
        buried = [m for m in removed if len(m["partners"]) >= 2]
        severity = (f"{len(buried)} of them {'is' if len(buried) == 1 else 'are'} coordinated by 2 or more protein "
                    f"atoms, so it is structural or catalytic: the simulation is of the apo protein and the site "
                    f"will distort. " if buried else "They are surface ions, so the effect is probably small. ")
        cause = ("at the user's request (--no-metals), so that every structure of a series is simulated with the "
                 "same composition" if no_metals else "because no reliable model for them is available in DynaMate")
        message += (f"\n{METAL_WARNING_TAG}: {len(removed)} metal ion(s) of the crystal structure were removed, "
                    f"{cause}:\n"
                    + "\n".join(describe(m) for m in removed) +
                    f"\n{severity}You MUST tell the user which metal ions were removed, which residues "
                    f"coordinated them, and that the simulation does not contain them.")
    return message


def summarize_nonstandard_residues(substitutions: list[str]) -> str:
    """Message appended to the prepare_pdb_file_ligand output: which nonstandard residues PDBFixer substituted."""
    if not substitutions:
        return ""
    return (f"\n{NONSTANDARD_TAG}: {len(substitutions)} nonstandard residue(s) of the crystal structure were "
            f"replaced by the standard residue they stand for, keeping their coordinates:\n"
            + "\n".join(f"  - {sub}" for sub in substitutions) +
            "\nSelenomethionine (MSE) is the usual case: the selenium is a crystallographic labelling of a "
            "methionine, the protein itself carries a sulfur, and the force field has no selenium parameters. "
            "Tell the user which residues were substituted.")


def write_metal_file(metals: list[dict], metal_pdb: str) -> int:
    """
    Writes the HETATM records of the kept metal ions to metal_pdb, so that protonate_protein can add them back to
    the structure after PDB2PQR has run (PDB2PQR drops them, and they must not be protonated). The lines are
    copied from the original PDB file, so the ions keep their crystal coordinates: nothing moves the protein
    between the original file and tleap, the box is only built afterwards by GROMACS.

    Args:
        metals (list[dict]): The output of classify_metal_sites.
        metal_pdb (str): File to write ({pdb_id}_metals.pdb). Removed if no ion is kept.
    Returns:
        Number of ions written.
    """
    kept = [m for m in metals if m["keep"]]
    if not kept:
        Path(metal_pdb).unlink(missing_ok=True)
        return 0
    with open(metal_pdb, "w") as f:
        for m in kept:
            f.write(m["line"] if m["line"].endswith("\n") else m["line"] + "\n")
        f.write("END\n")
    logger.info(f"{len(kept)} metal ion(s) written to {metal_pdb}: {', '.join(m['label'] for m in kept)}")
    return len(kept)


def add_metal_ions(metal_pdb: str, pdb_file: str) -> int:
    """
    Appends the kept metal ions of metal_pdb to pdb_file, after the protein chains and before the crystal waters,
    each followed by a TER record so tleap treats it as its own residue. The ions are renumbered after the last
    residue (and atom) of pdb_file, and their residue name is left unchanged: it is the element symbol, which is
    the name of the unit in the Amber atomic_ions.lib that leaprc.water.tip3p loads. The file is overwritten.

    Args:
        metal_pdb (str): File written by write_metal_file ({pdb_id}_metals.pdb).
        pdb_file (str): PDB file the ions are added to ({pdb_id}_pdb2pqr.pdb).
    Returns:
        Number of ions added.
    """
    if not Path(metal_pdb).exists():
        return 0
    with open(metal_pdb) as f:
        metal_lines = [line for line in f if line.startswith(("ATOM", "HETATM"))]
    if not metal_lines:
        return 0

    with open(pdb_file) as f:
        lines = f.readlines()
    atom_lines = [line for line in lines if line.startswith(("ATOM", "HETATM"))]
    serial = int(atom_lines[-1][6:11]) if atom_lines else 0
    resid = int(atom_lines[-1][22:26]) if atom_lines else 0

    new_lines = []
    for line in metal_lines:
        serial += 1
        resid += 1
        new_lines.append(f"HETATM{serial % 100000:5d}{line[11:22]}{resid % 10000:4d}{line[26:].rstrip()}\n")
        new_lines.append("TER\n")

    # Insert before END (or at the end of the file if there is no END record), i.e. before the crystal waters,
    # which protonate_protein adds afterwards: the order of [ molecules ] in the topology follows the file
    end_idx = next((i for i, line in enumerate(lines) if line.startswith(("END", "ENDMDL"))), len(lines))
    if end_idx > 0 and not lines[end_idx - 1].endswith("\n"):
        lines[end_idx - 1] += "\n"
    with open(pdb_file, "w") as f:
        f.writelines(lines[:end_idx] + new_lines + lines[end_idx:])

    logger.info(f"{len(metal_lines)} metal ion(s) from {metal_pdb} added to {pdb_file}")
    return len(metal_lines)


def apply_biological_assembly(sandbox_dir: str, pdb_id: str) -> str:
    """
    --assembly: replaces the downloaded coordinate file with its declared biological assembly, in place.

    The deposited file is kept as {pdb_id}_deposited.pdb and the expansion is also written to
    {pdb_id}_assembly.pdb, so the provenance stays on disk and the scorer can tell that a rebuild happened.
    {pdb_id}.pdb then IS the assembly, which is what keeps the change contained: every later step reads it as
    an ordinary multi-chain structure and needs no flag of its own. Re-running is safe - the deposited file,
    once saved, is always the source of the expansion.
    """
    deposited = Path(sandbox_dir) / f"{pdb_id}_deposited.pdb"
    working = Path(sandbox_dir) / f"{pdb_id}.pdb"
    source = deposited if deposited.exists() else working
    try:
        summary = build_biological_assembly(str(source), f"{sandbox_dir}/{pdb_id}_assembly.pdb")
    except (OSError, ValueError, IndexError) as e:
        logger.warning(f"Biological assembly could not be built for {pdb_id}: {e}")
        return (f"\nNOTE: --assembly was given but the biological assembly of {pdb_id} could not be built ({e}), "
                f"so the deposited file is simulated as it is. Say so in the final summary.")
    if summary is None:
        return (f"\nNOTE: --assembly was given, but the deposited file of {pdb_id} already IS the declared "
                f"biological assembly (or the entry declares none), so nothing was expanded.")
    if not deposited.exists():
        shutil.copyfile(working, deposited)
    shutil.copyfile(f"{sandbox_dir}/{pdb_id}_assembly.pdb", working)
    return summarize_built_assembly(summary)


def prepare_pdb_file_ligand(sandbox_dir: str, pdb_id: str, ph: float, ligand_name: str = None, test: bool = False,
                            mutation: bool = False, no_metals: bool = False, assembly: bool = False) -> str:
    """
    Takes input PDB file. Fixes it with PDBFixer, removes HETATM, CONECT and MASTER lines and saves the protein to {pdb_id}_prepared.pdb.
    The protein is protonated later, after capping, by protonate_protein.
    If there is one ligand, extract it from the original PDB file to ligand_name.pdb. If there are multiple ligands, extract each to a separate file named ligand_name_{index}.pdb.
    Protonates ligand at the given pH and saves to ligand_name_h.pdb (or ligand_name_{index}_h.pdb if there are multiple ligands).
    Args:
        sandbox_dir (str): Directory where the input PDB file is located and where output files will be saved.
        pdb_id (str): The 4-character PDB ID (e.g., '1abc').
        ph (float): pH at which the protonation state is chosen.
        ligand_name (str): Optional: the name of the ligand if a protein-ligand complex should be simulated.
        test (bool): test run: with mutation, engineered mutations are reverted without prompt, except those clashing with the ligand.
        mutation (bool): --mutation: the user chooses which engineered mutations to revert (default: kept, only reported).
        assembly (bool): --assembly: rebuild the REMARK 350 biological assembly before preparing, instead of
            simulating the deposited asymmetric unit. Only the first copy keeps the ligand.
    """
    # --assembly rewrites {pdb_id}.pdb itself, so it has to run before anything else reads that file. Without
    # the flag the deposited file is simulated as it stands, and the only thing DynaMate owes the user is to
    # say so when that is not the biological unit: the run finishes either way and the numbers look plausible,
    # which is what makes an unnoticed mismatch expensive.
    assembly_summary = (apply_biological_assembly(sandbox_dir, pdb_id) if assembly else
                        summarize_assembly_mismatch(find_biological_assembly(f"{sandbox_dir}/{pdb_id}.pdb")))

    # Engineered mutations (SEQADV): kept by default; with --mutation the user chooses which ones to revert
    lig = ligand_name if ligand_name not in (None, "XXX", "None", "None_h") else None
    mutations_to_revert, mutation_summary = decide_mutations(sandbox_dir, pdb_id, lig, test=test, mutation=mutation)

    # Metal ions must be found before fix_pdb_file, which removes every heterogen except water
    try:
        metals = find_metal_sites(f"{sandbox_dir}/{pdb_id}.pdb", ligand_name=lig)
    except OSError as e:
        logger.warning(f"Metal ions could not be checked in {pdb_id}.pdb: {e}")
        metals = []
    classify_metal_sites(metals, no_metals=no_metals)
    metal_summary = summarize_metal_sites(metals, no_metals=no_metals)
    n_kept = write_metal_file(metals, f"{sandbox_dir}/{pdb_id}_metals.pdb")
    removed = [m for m in metals if not m["keep"]]
    if removed:
        logger.warning(f"{METAL_WARNING_TAG}: {', '.join(m['label'] for m in removed)} removed from {pdb_id}.pdb "
                       f"({'; '.join(m['reason'] for m in removed)})")
    if n_kept:
        logger.info(f"{METAL_KEPT_TAG}: {n_kept} ion(s) kept with the Amber non-bonded 12-6 model")

    # Fix PDB file if necessary
    substitutions, removed_heterogens = fix_pdb_file(
        f"{sandbox_dir}/{pdb_id}.pdb", f"{sandbox_dir}/{pdb_id}_fixed.pdb",
        mutations=mutations_to_revert, ligand_name=lig)
    nonstandard_summary = summarize_nonstandard_residues(substitutions)
    heterogen_summary = summarize_removed_heterogens(removed_heterogens)
    # Construct residues (SEQADV expression tags, cloning artifacts, initiating methionines, linkers): the
    # unresolved ones were left out of the rebuilding by fix_pdb_file, the others are reported as kept
    tag_summary = summarize_construct_tags(analyse_construct_tags(f"{sandbox_dir}/{pdb_id}.pdb"))

    # Prepare PDB
    with (
        open(f"{sandbox_dir}/{pdb_id}_fixed.pdb", "r") as infile,
        open(f"{sandbox_dir}/{pdb_id}_prepared.pdb", "w") as outfile,
    ):
        for line in infile:
            if not (line.startswith("HETATM") or line.startswith("CONECT") or line.startswith("MASTER")):
                outfile.write(line)
    logger.info(f"Prepared PDB file saved to {sandbox_dir}/{pdb_id}_prepared.pdb")

    # Extract ligand from the original PDB file (fix_pdb_file removes all heterogens)
    if (ligand_name is not None) and (ligand_name != "XXX") and (ligand_name != "None") and (ligand_name != "None_h"):
        # Count number of ligands
        ligand_keys = set()
        with open(f"{sandbox_dir}/{pdb_id}.pdb") as f:
            for line in f:
                if line.startswith("HETATM") and line[17:20].strip() == ligand_name and line[16] in (" ", "A"):
                    chain = line[21]
                    resnum = int(line[22:26])
                    ligand_keys.add((chain, resnum))
        num_ligands = len(ligand_keys)
        logger.info(f"IMPORTANT: Number of ligands {ligand_name} found: {num_ligands}")

        if num_ligands == 0:
            logger.info(f"Ligand {ligand_name} not found in PDB file {sandbox_dir}/{pdb_id}.pdb. You can either proceed without a ligand, check the ligand name provided or check the PDB file.")
            return f"Ligand {ligand_name} not found in PDB file {sandbox_dir}/{pdb_id}.pdb. You can either proceed without a ligand, check the ligand name provided or check the PDB file.\n{assembly_summary}{mutation_summary}{metal_summary}{heterogen_summary}{tag_summary}"

        # CASE 1: only one ligand
        if num_ligands == 1:
            ligand_pdb_file = f"{sandbox_dir}/{ligand_name}.pdb"
            ligand_pdb_files_list = [ligand_pdb_file]
            with open(f"{sandbox_dir}/{pdb_id}.pdb", "r") as infile, open(ligand_pdb_file, "w") as outfile:
                for line in infile:
                    if line.startswith("HETATM") and line[17:20].strip() == ligand_name and line[16] in (" ", "A"):
                        outfile.write(line)
            logger.info(f"Extracted ligand {ligand_name} to {ligand_pdb_file}")
        
        # CASE 2: multiple ligands (split by residue number)
        else:
            ligand_pdb_files_list = []
            ligands = defaultdict(list)

            # Collect HETATM lines by residue number
            with open(f"{sandbox_dir}/{pdb_id}.pdb", "r") as infile:
                for line in infile:
                    if line.startswith("HETATM") and line[17:20].strip() == ligand_name and line[16] in (" ", "A"):
                        chain = line[21].strip() or "_"
                        resnum = int(line[22:26])
                        ligands[(chain, resnum)].append(line)

            # Write one file per ligand
            for i, ((chain, resnum), atom_lines) in enumerate(ligands.items(), start=1):
                ligand_pdb_file = f"{sandbox_dir}/{ligand_name}_{i}.pdb"
                ligand_pdb_files_list.append(ligand_pdb_file)
                with open(ligand_pdb_file, "w") as outfile:
                    outfile.writelines(atom_lines)
                logger.info(f"Extracted ligand {ligand_name} residue {resnum} to {ligand_pdb_file}")

    # Protonate ligand
    list_protonated_files = []
    records = []
    if (ligand_name is not None) and (ligand_name != "XXX") and (ligand_name != "None") and (ligand_name != "None_h"):
        for ligand_pdb_file in ligand_pdb_files_list: # loop over all extracted ligands
            if num_ligands == 1:
                protonated_prefix = f"{ligand_name}_h"
            else:
                index = Path(ligand_pdb_file).stem.split("_")[-1]  # get index from filename
                protonated_prefix = f"{ligand_name}_{index}_h"

            list_protonated_files.append(f"{protonated_prefix}.pdb")
            # protonate_ligand works with file names relative to sandbox_dir
            try:
                records.append(protonate_ligand(sandbox_dir, Path(ligand_pdb_file).name, protonated_prefix, ligand_name, ph=ph))
            except (LigandProtonationError, RuntimeError) as e:
                logger.error(f"Ligand protonation failed with error: {e}")
                return f"Ligand protonation failed with error: {e}"

        # Only the first ligand is simulated: report its protonation (candidates, agreement between predictors)
        protonation_report = summarize_record(records[0])

        if num_ligands == 1:
            message = f"Successfully Prepared PDB structure with a ligand and saved the extracted protein PDB file to {sandbox_dir}/{pdb_id}_prepared.pdb and the protonated ligand to {sandbox_dir}/{ligand_name}_h.sdf and {sandbox_dir}/{ligand_name}_h.pdb. Ligand was protonated at pH={ph} and atom names were cleaned (renumbered). The protonation decision is logged in {ligand_name}_h_protonation.json.\n{protonation_report}"
        else:
            message = f"Successfully Prepared PDB structure with {num_ligands} ligands and saved the extracted protein PDB file to {sandbox_dir}/{pdb_id}_prepared.pdb and the {num_ligands} protonated ligand PDB files to {sandbox_dir}/{list_protonated_files}. This list of {num_ligands} protonated files: {list_protonated_files} is IMPORTANT and should be the input parameter for future functions. Ligands were protonated at pH={ph} (.sdf and .pdb files) and atom names were cleaned (renumbered). Only the first ligand is simulated, its protonation decision is logged in {Path(list_protonated_files[0]).stem}_protonation.json.\n{protonation_report}"
        message += f"\n{assembly_summary}{mutation_summary}{metal_summary}{nonstandard_summary}{heterogen_summary}{tag_summary}"
        logger.info(message)
        return message


    return f"Successfully Prepared PDB structure without a ligand and saved the extracted PDB file to {sandbox_dir}/{pdb_id}_prepared.pdb. The protein is not protonated yet: run add_caps and then protonate_protein.\n{assembly_summary}{mutation_summary}{metal_summary}{nonstandard_summary}{heterogen_summary}{tag_summary}"

# Residue names that differ from the SEQRES name after preparation/protonation
SEQRES_EQUIVALENT_RESNAMES = {"HID": "HIS", "HIE": "HIS", "HIP": "HIS", "HSD": "HIS", "HSE": "HIS", "HSP": "HIS",
                              "CYX": "CYS", "CYM": "CYS", "ASH": "ASP", "GLH": "GLU", "LYN": "LYS", "MSE": "MET"}


def find_truncated_termini(pdb_file: str, chains: dict[str, list[str]], n_compare: int = 3) -> dict[str, tuple[bool, bool]]:
    """
    Finds which chain ends of a structure are truncated, by comparing the residues of each chain with the SEQRES
    records of the original PDB file. A chain end is a real terminus if its first (last) n_compare residues are the
    first (last) residues of the SEQRES sequence, e.g. when PDBFixer has rebuilt the missing terminal residues.
    Chains without SEQRES records (e.g. AlphaFold or modelled structures) are treated as truncated at both ends.

    The sequence compared against is the sequence of the PROTEIN, not of the construct: the residues of the
    expression tag that fix_pdb_file did not rebuild (src/tools/tags.py) are taken off the ends of SEQRES first.
    Otherwise the native terminus they hid would differ from the SEQRES start (MET-PRO-ASP against GLY-HIS-MET
    in 6QHP) and be capped with ACE, which is as wrong as the tag that was just left out.

    Args:
        pdb_file (str): Path of the original PDB file (with SEQRES records).
        chains (dict): {chain_id: residue names of the chain in the structure to cap}.
        n_compare (int): Number of terminal residues compared with the SEQRES sequence.
    Returns:
        {chain_id: (n_terminus_truncated, c_terminus_truncated)}
    """
    tags = analyse_construct_tags(pdb_file)
    seqres = {sequence.chainId: sequence.residues for sequence in PDBFixer(filename=pdb_file).sequences}

    truncated = {}
    for chain_id, resnames in chains.items():
        if chain_id not in seqres:
            logger.warning(f"Chain {chain_id}: no SEQRES record in {pdb_file}, the chain ends are treated as truncated and capped with ACE/NME")
            truncated[chain_id] = (True, True)
            continue
        observed = [SEQRES_EQUIVALENT_RESNAMES.get(name, name) for name in resnames]
        # The chain is compared with the sequence of the protein (SEQRES without the construct tag, which
        # fix_pdb_file does not rebuild) AND with the deposited SEQRES: an end that matches either one is a real
        # end. Keeping both means the two steps cannot contradict each other - should a tag be modelled after all
        # (drop_tag_residues refuses a record it cannot place and says so), its terminus is still recognised.
        references = {tuple(seqres[chain_id]), tuple(trim_sequence(seqres[chain_id], tags.get(chain_id)))}
        protein = trim_sequence(seqres[chain_id], tags.get(chain_id))
        n_truncated, c_truncated, n = True, True, min(n_compare, len(observed), len(protein))
        for candidate in references:
            reference = [SEQRES_EQUIVALENT_RESNAMES.get(name, name) for name in candidate]
            length = min(n_compare, len(observed), len(reference))
            if not length:
                continue
            n_truncated &= observed[:length] != reference[:length]
            c_truncated &= observed[-length:] != reference[-length:]
        if n_truncated:
            logger.info(f"Chain {chain_id}: N-terminus {'-'.join(resnames[:n])} differs from the start of the protein sequence {'-'.join(protein[:n])} (SEQRES without the construct tag), it will be capped with ACE")
        if c_truncated:
            logger.info(f"Chain {chain_id}: C-terminus {'-'.join(resnames[-n:])} differs from the end of the protein sequence {'-'.join(protein[-n:])} (SEQRES without the construct tag), it will be capped with NME")
        truncated[chain_id] = (n_truncated, c_truncated)

    return truncated


def insert_ter_after_chain_ends(pdb_file: str) -> int:
    """
    Makes sure there is one TER record after the end of each chain, so that tleap treats each chain end as a
    terminus (charged or capped) and does not bond consecutive chains.
    A chain end is detected when the chain ID changes, after an NME cap, or after a residue containing an OXT atom.
    Existing TER records are kept, duplicated ones are removed. The file is overwritten.

    Args:
        pdb_file (str): Path of the PDB file to edit.
    Returns:
        Number of TER records in the written file.
    """
    with open(pdb_file, "r") as f:
        lines = f.readlines()

    output_lines = []
    prev_chain = None
    prev_residue = None
    prev_is_chain_end = False  # previous residue is an NME cap or contains an OXT atom
    has_end_record = False

    def add_ter():
        if output_lines and not output_lines[-1].startswith("TER"):
            output_lines.append("TER\n")

    for line in lines:
        record = line[:6].strip()

        if record in ("ATOM", "HETATM"):
            chain_id = line[21]
            residue = line[17:27]  # residue name, chain ID, residue number, insertion code

            # New residue: insert TER if the previous residue ended a chain
            if prev_residue is not None and residue != prev_residue:
                if chain_id != prev_chain or prev_is_chain_end:
                    add_ter()
                prev_is_chain_end = False

            if line[17:20].strip() == "NME" or line[12:16].strip() == "OXT":
                prev_is_chain_end = True

            output_lines.append(line)
            prev_chain, prev_residue = chain_id, residue

        elif record == "TER":
            add_ter()

        elif record in ("END", "ENDMDL"):
            add_ter()
            output_lines.append(line)
            has_end_record = True

        else:
            output_lines.append(line)

    if not has_end_record:
        add_ter()

    with open(pdb_file, "w") as f:
        f.writelines(output_lines)

    n_ter = sum(1 for line in output_lines if line.startswith("TER"))
    logger.info(f"{n_ter} TER records written in {pdb_file}")
    return n_ter


def add_crystal_waters(water_source_pdb: str, pdb_file: str) -> int:
    """
    Appends the crystal waters (HOH oxygens) of water_source_pdb to the end of pdb_file, after the protein chains and
    followed by a TER record. Waters are renumbered after the last residue (and atom) of pdb_file. Hydrogens are not
    needed: tleap adds them from the TIP3P template. The file is overwritten.

    Args:
        water_source_pdb (str): PDB file containing the crystal waters (e.g. {pdb_id}_fixed.pdb, alternate locations resolved by PDBFixer).
        pdb_file (str): PDB file to which the waters are added (e.g. {pdb_id}_pdb2pqr.pdb).
    Returns:
        Number of waters added.
    """
    with open(water_source_pdb, "r") as f:
        water_lines = [line for line in f if line.startswith(("ATOM", "HETATM")) and line[17:20] == "HOH" and line[12:16].strip() == "O"]
    if not water_lines:
        return 0

    with open(pdb_file, "r") as f:
        lines = f.readlines()

    atom_lines = [line for line in lines if line.startswith(("ATOM", "HETATM"))]
    serial = int(atom_lines[-1][6:11]) if atom_lines else 0
    resid = int(atom_lines[-1][22:26]) if atom_lines else 0

    new_lines = []
    for line in water_lines:
        serial += 1
        resid += 1
        new_lines.append(f"HETATM{serial % 100000:5d}{line[11:22]}{resid % 10000:4d}{line[26:].rstrip()}\n")
    new_lines.append("TER\n")

    # Insert the waters before END (or at the end of the file if there is no END record)
    end_idx = next((i for i, line in enumerate(lines) if line.startswith(("END", "ENDMDL"))), len(lines))
    if end_idx > 0 and not lines[end_idx - 1].endswith("\n"):
        lines[end_idx - 1] += "\n"
    lines = lines[:end_idx] + new_lines + lines[end_idx:]

    with open(pdb_file, "w") as f:
        f.writelines(lines)

    logger.info(f"{len(water_lines)} crystal waters from {water_source_pdb} added to {pdb_file}")
    return len(water_lines)


UNCAPPED_WARNING_TAG = "WARNING: PROTEIN NOT CAPPED"
METAL_WARNING_TAG = "WARNING: METAL IONS REMOVED"
BREAK_WARNING_TAG = "WARNING: CHAIN BREAKS CAPPED"


def _seqres_lines(chain_id: str, residues: list[str]) -> list[str]:
    """SEQRES records of one chain, 13 residue names per line."""
    return [f"SEQRES {serial:3d} {chain_id} {len(residues):4d} "
            + "".join(f"{name:>4}" for name in residues[start:start + 13]) + "\n"
            for serial, start in enumerate(range(0, len(residues), 13), start=1)]


def apply_sequence(pdb_file: str, fasta_file: str) -> str:
    """
    Writes SEQRES records into a PDB file from the full sequence of its chains (--sequence), and renumbers the
    residues to their position in that sequence.

    A PDB file that is not a deposited crystal structure (a modelled, docked or externally prepared complex) has no
    SEQRES records, and without them nothing knows which residues are missing: the chain ends are all treated as
    truncated and capped, and a disordered loop that was not modelled stays a hole that add_caps can only cap.
    Given the real sequence, both are solved: PDBFixer rebuilds the missing residues and the real chain termini are
    recognised and left charged.

    The renumbering is what makes the rebuilding work: PDBFixer looks for missing residues by comparing the SEQRES
    record with the residue NUMBERING (one slot per number between the first and the last residue of a chain), so
    the residues must be numbered by their position in the full sequence for the gaps to have the right size.
    Each chain is aligned to its sequence, so point differences and insertion codes do not matter.

    Args:
        pdb_file (str): PDB file to rewrite in place.
        fasta_file (str): FASTA file with one record per protein chain. A record is matched to a chain by its
            identifier (">H", ">A sequence of chain A", ...) and otherwise to the chains in order.
    Returns:
        A summary of what was matched and renumbered, per chain.
    """
    from Bio import SeqIO
    from Bio.Align import PairwiseAligner
    from Bio.SeqUtils import seq1, seq3

    records = list(SeqIO.parse(fasta_file, "fasta"))
    if not records:
        raise ValueError(f"No sequence found in {fasta_file}")

    lines = Path(pdb_file).read_text().splitlines(keepends=True)
    # observed residues per chain, in order: [(residue key, residue name)]
    chains: dict[str, list[tuple[str, str]]] = {}
    for line in lines:
        if line.startswith(("ATOM", "HETATM")):
            chain, key, name = line[21], line[22:27], line[17:20].strip()
            residues = chains.setdefault(chain, [])
            if not residues or residues[-1][0] != key:
                residues.append((key, name))
    protein_chains = [c for c, residues in chains.items()
                      if any(name in proteinResidues for _, name in residues)]
    if not protein_chains:
        raise ValueError(f"No protein chain found in {pdb_file}")

    # match each record to a chain by identifier, the rest to the remaining chains in order
    by_chain, unmatched_records = {}, []
    for record in records:
        if record.id in protein_chains and record.id not in by_chain:
            by_chain[record.id] = record
        else:
            unmatched_records.append(record)
    for chain in protein_chains:
        if chain not in by_chain and unmatched_records:
            by_chain[chain] = unmatched_records.pop(0)
    if unmatched_records:
        raise ValueError(f"{fasta_file} has {len(records)} sequences but {pdb_file} has {len(protein_chains)} "
                         f"protein chain(s) ({', '.join(protein_chains)}): name each record after its chain.")

    aligner = PairwiseAligner(mode="global", match_score=2, mismatch_score=-1,
                              open_gap_score=-10, extend_gap_score=-0.5)
    # The structure may start and end inside the sequence, without penalty: a crystal structure rarely resolves the
    # whole construct. Biopython 1.86 renamed the attribute, so whichever name the installed version has is used.
    # (reading one of these raises when the gap scores differ, so the new name is simply set and the old one tried
    # only if this Biopython does not know it yet)
    for attribute in ("end_insertion_score", "target_end_gap_score"):
        try:
            setattr(aligner, attribute, 0.0)
            break
        except AttributeError:
            continue

    new_number: dict[tuple[str, str], int] = {}
    seqres, report = [], []
    for chain, record in by_chain.items():
        full = str(record.seq).upper()
        residues = chains[chain]
        protein = [(key, name) for key, name in residues if name in proteinResidues]
        observed = "".join(seq1(name, custom_map={"UNK": "X"}) for _, name in protein)
        alignment = aligner.align(full, observed)[0]

        placed = 0
        for (target_start, target_end), (query_start, query_end) in zip(*alignment.aligned):
            for offset in range(target_end - target_start):
                new_number[(chain, protein[query_start + offset][0])] = target_start + offset + 1
                placed += 1
        if placed < len(protein):
            raise ValueError(f"Chain {chain} of {pdb_file}: only {placed} of its {len(protein)} residues could be "
                             f"placed in the sequence of record '{record.id}'. Check that they correspond.")

        # residues of the chain that are not part of the protein (crystal waters, ions) are numbered after it
        extra = len(full)
        for key, name in residues:
            if name not in proteinResidues:
                extra += 1
                new_number[(chain, key)] = extra

        seqres.extend(_seqres_lines(chain, [seq3(letter).upper() for letter in full]))
        missing = len(full) - len(protein)
        report.append(f"chain {chain}: {len(protein)} residues of the structure placed in the {len(full)}-residue "
                      f"sequence of '{record.id}'" + (f", {missing} missing residue(s) to rebuild" if missing else ""))

    body = []
    for line in lines:
        if line.startswith(("ATOM", "HETATM")):
            number = new_number.get((line[21], line[22:27]))
            body.append(line if number is None else f"{line[:22]}{number:4d} {line[27:]}")
        elif not line.startswith(("SEQRES", "END")):
            body.append(line)
    Path(pdb_file).write_text("".join(seqres + body + ["END\n"]))

    message = f"Sequence of {fasta_file} applied to {pdb_file} ({'; '.join(report)})."
    without_sequence = [c for c in protein_chains if c not in by_chain]
    if without_sequence:
        # no SEQRES record for these: they keep the behaviour of a file without a sequence
        message += (f" No sequence was given for chain(s) {', '.join(without_sequence)}: their ends are all capped "
                    f"with ACE/NME and residues missing from them are not rebuilt.")
    logger.info(message)
    return message


def split_residues_at_breaks(residues, max_bond: float = constants.MAX_PEPTIDE_BOND_A) -> list[list]:
    """
    Splits the residues of one chain into the fragments that are actually bonded to each other, by measuring the
    C-N distance between consecutive residues. Residues missing from the structure (a disordered loop PDBFixer could
    not rebuild, because the file has no SEQRES records) leave a gap that nothing else detects: tleap would bond the
    two sides into one stretched peptide bond.

    Args:
        residues: MDAnalysis ResidueGroup of a single chain, in sequence order.
        max_bond (float): Longest C-N distance (A) still treated as a peptide bond.
    Returns:
        List of fragments, each a list of consecutive bonded residues (one fragment if the chain is continuous).
    """
    fragments = [[residues[0]]]
    for previous, residue in zip(residues[:-1], residues[1:]):
        try:
            carbon = previous.atoms.select_atoms("name C").positions[0]
            nitrogen = residue.atoms.select_atoms("name N").positions[0]
            bonded = float(np.linalg.norm(nitrogen - carbon)) <= max_bond
        except IndexError:
            # a residue without a backbone C or N (a lone ion or water left in the chain) ends the fragment
            bonded = False
        if bonded:
            fragments[-1].append(residue)
        else:
            fragments.append([residue])
    return fragments
METAL_KEPT_TAG = "NOTE: METAL IONS KEPT"
NONSTANDARD_TAG = "NOTE: NONSTANDARD RESIDUES SUBSTITUTED"
ASSEMBLY_TAG = "NOTE: BIOLOGICAL ASSEMBLY REBUILT"
ASSEMBLY_MISMATCH_TAG = "WARNING: ASYMMETRIC UNIT IS NOT THE BIOLOGICAL UNIT"
HETEROGEN_COVALENT_TAG = "WARNING: COVALENT HETEROGENS REMOVED"
HETEROGEN_REMOVED_TAG = "NOTE: HETEROGENS REMOVED"


def add_caps(sandbox_dir: str, input_pdb: str, pdb_id: str) -> str:
    """
    Adds ACE/NME caps to the truncated chain ends (see _add_caps). If capping fails, no capped file is left in the
    sandbox and the returned message tells the agent to protonate the uncapped {pdb_id}_prepared.pdb instead.
    """
    try:
        return _add_caps(sandbox_dir, input_pdb, pdb_id)
    except Exception as e:
        # Do not leave a partial or stale capped file that could be protonated by mistake
        Path(f"{sandbox_dir}/{pdb_id}_prepared_capped.pdb").unlink(missing_ok=True)
        logger.error(f"add_caps failed: {type(e).__name__}: {e}\n{traceback.format_exc()}")
        return (
            f"add_caps failed: {type(e).__name__}: {e}. No capped file was written. "
            f"Do NOT retry add_caps and do NOT write or edit protein PDB files yourself: continue the pipeline by running "
            f"protonate_protein with input_pdb={pdb_id}_prepared.pdb (the uncapped protein). "
            f"The truncated chain ends will then be treated as charged termini by tleap instead of being capped with ACE/NME. "
            f"You MUST tell the user in your final summary that the protein was NOT capped with ACE and NME and why."
        )


def _add_caps(sandbox_dir: str, input_pdb: str, pdb_id: str) -> str:
    """
    Adds ACE and NME caps to the N- and C-termini of the protein chains in the input PDB file, only where the chain
    end is truncated (chain end differs from the SEQRES records of the original {pdb_id}.pdb).
    Real chain ends are left uncapped so that tleap treats them as charged termini.
    Chains without SEQRES records (e.g. AlphaFold structures) are capped at both ends.
    Saves the modified structure to {sandbox_dir}/{pdb_id}_prepared_capped.pdb (also written if no cap is added).

    Args:
        input_pdb (str): The path where the input PDB file is located.
        pdb_id (str): The PDB ID.
        sandbox_dir (str): the directory where we add and modify files.
    """
    with open(f"{sandbox_dir}/{input_pdb}") as pdbfile:
        for line in pdbfile:
            if line.startswith("HETATM") or line.startswith("CONECT") or line.startswith("MASTER"):
                pdbfile.close()
                logger.warning("Input PDB file contains HETATM, CONECT or MASTER lines. Please prepare the PDB file first to remove these lines. If the PDB file has already been prepared with the prepare_pdb_file_ligand function, use the correct parameters when calling this tool or check that it has been prepared correctly.")
                return "Error: Input PDB file contains HETATM, CONECT or MASTER lines. Please prepare the PDB file first to remove these lines. If the PDB file has already been prepared with the prepare_pdb_file_ligand function, use the correct parameters when calling this tool or check that it has been prepared correctly."    

    def create_universe(n_atoms, name, resname, positions, resids, segid):
        u_new = mda.Universe.empty(
            n_atoms=n_atoms,
            n_residues=n_atoms,
            atom_resindex=np.arange(n_atoms),
            residue_segindex=np.arange(n_atoms),
            n_segments=n_atoms,
            trajectory=True,
        )  # necessary for adding coordinate

        u_new.add_TopologyAttr("name", name)
        u_new.add_TopologyAttr("resid", resids)
        u_new.add_TopologyAttr("resname", resname)
        u_new.atoms.positions = positions
        u_new.add_TopologyAttr("segid", n_atoms * [segid])
        u_new.add_TopologyAttr("chainID", n_atoms * [segid])

        return u_new

    def get_nme_pos(end_residue):
        if "OXT" in end_residue.names:
            index = np.where(end_residue.names == "OXT")[0][0]
            N_position = end_residue.positions[index]
            index_c = np.where(end_residue.names == "C")[0][0]
            carbon_position = end_residue.positions[index_c]
            vector = N_position - carbon_position
            vector /= np.sqrt(sum(vector**2))

            C_position = N_position + vector * 1.36

            return N_position, C_position

        else:
            # find midpoint of O and CA
            index_o = np.where(end_residue.names == "O")[0][0]
            index_ca = np.where(end_residue.names == "CA")[0][0]

            mid_point = (end_residue.positions[index_o] + end_residue.positions[index_ca]) / 2

            # find vector connecting mid_point and C
            index_c = np.where(end_residue.names == "C")[0][0]
            vector = end_residue.positions[index_c] - mid_point
            vector /= np.sqrt(sum(vector**2))
            N_position = end_residue.positions[index_c] + 1.36 * vector
            ##
            C_position = N_position + 1.36 * vector

        return N_position, C_position

    def get_ace_pos(end_residue):
        index_ca = np.where(end_residue.names == "CA")[0][0]
        index_n = np.where(end_residue.names == "N")[0][0]
        vector = end_residue.positions[index_n] - end_residue.positions[index_ca]
        vector /= np.sqrt(sum(vector**2))

        C1_position = end_residue.positions[index_n] + 1.36 * vector

        xa, ya, za = end_residue.positions[index_ca]
        xg, yg, zg = C1_position

        # arbritray unit vector
        # create an arbritray orientaiton for the ACE residue
        # does not really matter
        orientation = np.array([2 * np.random.rand() - 1, 2 * np.random.rand() - 1, 2 * np.random.rand() - 1])
        nx, ny, nz = orientation / np.sqrt(sum(orientation**2))

        ## The carbon and oxygen are placed on the vertices of an equilatrel triangle
        # with another vertex as the Nitrogen atom and the C as the centroid
        # The plane of the triangle is placed in an arbritrary orientation as defined before
        # The orientation does not matter
        ######################################
        x1 = xg - (xa - xg) / 2 + np.sqrt(3) * (ny * (za - zg) - nz * (ya - yg)) / 2
        y1 = yg - (ya - yg) / 2 + np.sqrt(3) * (nz * (xa - xg) - nx * (za - zg)) / 2
        z1 = zg - (za - zg) / 2 + np.sqrt(3) * (nx * (ya - yg) - ny * (xa - xg)) / 2

        ## second coordinate
        x2 = xg - (xa - xg) / 2 - np.sqrt(3) * (ny * (za - zg) - nz * (ya - yg)) / 2
        y2 = yg - (ya - yg) / 2 - np.sqrt(3) * (nz * (xa - xg) - nx * (za - zg)) / 2
        z2 = zg - (za - zg) / 2 - np.sqrt(3) * (nx * (ya - yg) - ny * (xa - xg)) / 2

        C2_position = np.array([x1, y1, z1])
        O_position = np.array([x2, y2, z2])

        ### rescale distances, the above points may be a bit far apart like 2.1 angstrom but usual bonds are 1.4 or so
        ## Therefore we shrink it
        #  C positinos

        vector = C2_position - C1_position
        vector /= np.sqrt(sum(vector**2))

        C2_position = C1_position + 1.36 * vector

        # O positions
        vector = O_position - C1_position
        vector /= np.sqrt(sum(vector**2))

        O_position = C1_position + 1.36 * vector

        return C1_position, C2_position, O_position

    # Load pdb file
    u = mda.Universe(f"{sandbox_dir}/{input_pdb}")

    # Find which chain ends are truncated by comparing the chains with the SEQRES records of the original PDB file
    chain_resnames = {}
    for seg in u.segments:
        chain = u.select_atoms(f"segid {seg.segid}")
        chain_id = chain.chainIDs[0] if hasattr(chain, "chainIDs") else seg.segid
        chain_resnames[chain_id] = list(chain.residues.resnames)
    truncated = find_truncated_termini(f"{sandbox_dir}/{pdb_id}.pdb", chain_resnames)

    # Split each chain into the fragments that are really bonded: a chain break (missing residues that were not
    # rebuilt) is an end like any other and is capped, instead of being bonded by tleap across the gap. The ends
    # of the chain itself keep the decision taken from the SEQRES records; every end created by a break is capped.
    fragments = []
    breaks = []
    for seg in u.segments:
        chain = u.select_atoms(f"segid {seg.segid}")
        chain_id = chain.chainIDs[0] if hasattr(chain, "chainIDs") else seg.segid
        truncated_n, truncated_c = truncated[chain_id]
        pieces = split_residues_at_breaks(chain.residues)
        for index, residues in enumerate(pieces):
            atoms = u.atoms[np.concatenate([r.atoms.indices for r in residues])]
            first, last = residues[0], residues[-1]
            if index > 0:
                breaks.append(f"chain {chain_id} between {pieces[index - 1][-1].resname}{pieces[index - 1][-1].resid} "
                              f"and {first.resname}{first.resid}")
            fragments.append({
                "chain_id": chain_id,
                "atoms": atoms,
                "cap_n": truncated_n if index == 0 else True,
                "cap_c": truncated_c if index == len(pieces) - 1 else True,
                "label": f"chain {chain_id}" if len(pieces) == 1 else
                         f"chain {chain_id} fragment {index + 1}/{len(pieces)} ({first.resname}{first.resid}-{last.resname}{last.resid})",
            })

    # Access each fragment separately
    res_start = 0
    segment_universes = []
    report = []

    for fragment in fragments:
        chain = fragment["atoms"]
        cap_n, cap_c = fragment["cap_n"], fragment["cap_c"]
        report.append(f"{fragment['label']}: N-terminus {'capped with ACE' if cap_n else 'left uncapped'}, C-terminus {'capped with NME' if cap_c else 'left uncapped'}")

        # Terminal residues are taken by position in the chain, not selected by "resid N": with insertion codes
        # (e.g. chymotrypsin numbering 1C, 1B, 1A, 1, ...) "resid N" may match no residue or several residues.
        first_residue = chain.residues[0].atoms
        last_residue = chain.residues[-1].atoms

        # Add ACE
        if cap_n:
            end_residue = first_residue
            ace_positions = get_ace_pos(end_residue)
            ace_names = ["C", "CH3", "O"]
            resid = chain.residues.resids[0]
            kwargs = dict(
                n_atoms=len(ace_positions),
                name=ace_names,
                resname=len(ace_names) * ["ACE"],
                positions=ace_positions,
                resids=resid * np.ones(len(ace_names)),
                segid=chain.segids[0],
            )

            ace_universe = create_universe(**kwargs)

        # Add NME (methyl carbon named C as in ff14SB)
        end_residue = last_residue
        if cap_c:
            nme_positions = get_nme_pos(end_residue)
            nme_names = ["N", "C"]

            resid = chain.residues.resids[-1] + 2

            kwargs = dict(
                n_atoms=len(nme_names),
                name=nme_names,
                resname=len(nme_names) * ["NME"],
                positions=nme_positions,
                resids=resid * np.ones(len(nme_names)),
                segid=chain.segids[0],
            )

            nme_universe = create_universe(**kwargs)

        ## Merge Universe: the OXT of a capped C-terminus is replaced by the NME nitrogen
        if cap_c and "OXT" in end_residue.names:
            index = np.where(end_residue.names == "OXT")[0][0]
            OXT = end_residue[index]

            Chain = chain.select_atoms(f"not index {OXT.index}")

        else:
            Chain = chain

        ### Merge ACE, Protein and NME
        parts = ([ace_universe.atoms] if cap_n else []) + [Chain] + ([nme_universe.atoms] if cap_c else [])
        u_all = mda.Merge(*parts)

        # to renumber residues
        first_resid = res_start + 1
        resids_ace = [first_resid] * 3 if cap_n else []
        first_pro = first_resid + 1 if cap_n else first_resid
        resids_pro = np.arange(first_pro, first_pro + Chain.residues.n_residues)
        resids_nme = [resids_pro[-1] + 1] * 2 if cap_c else []

        u_all.atoms.residues.resids = np.concatenate(
            [resids_ace, resids_pro, resids_nme]
        )
        # Residues are renumbered sequentially, so the insertion codes are dropped (otherwise e.g. "5C" would be written)
        if hasattr(u_all.residues, "icodes"):
            u_all.residues.icodes = np.full(u_all.residues.n_residues, "", dtype=object)
        res_start = u_all.atoms.residues.resids[-1]
        segment_universes.append(u_all)

    ## Join all the universes
    all_uni = mda.Merge(*(seg.atoms for seg in segment_universes))
    all_uni.atoms.write(f"{sandbox_dir}/{pdb_id}_prepared_capped.pdb")

    insert_ter_after_chain_ends(f"{sandbox_dir}/{pdb_id}_prepared_capped.pdb")

    logger.info("Capping: " + "; ".join(report))
    message = (f"Capping done ({'; '.join(report)}). Only truncated chain ends (or chains without SEQRES records) were "
               f"capped with ACE/NME, real chain ends were left uncapped so that they are charged by tleap. "
               f"Saved to {sandbox_dir}/{pdb_id}_prepared_capped.pdb")
    if breaks:
        logger.warning(f"{BREAK_WARNING_TAG}: {len(breaks)} chain break(s): {'; '.join(breaks)}")
        message += (f"\n{BREAK_WARNING_TAG}: the structure has {len(breaks)} backbone break(s) ({'; '.join(breaks)}), "
                    f"where consecutive residues of a chain are too far apart to be bonded. Residues are missing "
                    f"there and were not rebuilt, because the file has no SEQRES records listing them. Each break was "
                    f"capped with NME/ACE and the chain is simulated in separate fragments, so that tleap does not "
                    f"bond the two sides across the gap. Tell the user where the breaks are and that the missing "
                    f"residues are absent from the simulation; if the full sequence is available, rerunning with "
                    f"--sequence lets the missing residues be rebuilt instead of capped.")
    return message


def protonate_protein(sandbox_dir: str, input_pdb: str, pdb_id: str, ph: float) -> str:
    """
    Protonates the protein at the given pH with PDB2PQR (pKa prediction with PROPKA, AMBER residue and atom names,
    e.g. HID/HIE/HIP for histidines). Should be run after add_caps.
    If add_caps failed, the uncapped {pdb_id}_prepared.pdb can be protonated instead: the output then contains a
    warning (UNCAPPED_WARNING_TAG) that the protein was not capped with ACE/NME.
    Writes {input_pdb stem}.pqr and {pdb_id}_pdb2pqr.pdb, the input of run_tleap_protein.

    Args:
        sandbox_dir (str): Directory where the input PDB file is located and where output files will be saved.
        input_pdb (str): The capped protein PDB file, relative to sandbox_dir (e.g. {pdb_id}_prepared_capped.pdb),
            or {pdb_id}_prepared.pdb if add_caps failed.
        pdb_id (str): The PDB ID.
        ph (float): pH at which the protonation states are chosen.
    """
    # PDB2PQR treats a missing local file as a PDB ID and tries to download it from the RCSB: check the input first
    if not Path(f"{sandbox_dir}/{input_pdb}").is_file():
        capped, uncapped = f"{pdb_id}_prepared_capped.pdb", f"{pdb_id}_prepared.pdb"
        hint = (f" If add_caps failed, run protonate_protein with input_pdb={uncapped} (uncapped protein) instead."
                if Path(input_pdb).name == capped and Path(f"{sandbox_dir}/{uncapped}").is_file() else "")
        message = f"PDB2PQR failed with error: input file {sandbox_dir}/{input_pdb} not found.{hint}"
        logger.error(message)
        return message

    uncapped_input = Path(input_pdb).name.lower() != f"{pdb_id}_prepared_capped.pdb".lower()
    if uncapped_input:
        logger.warning(f"{UNCAPPED_WARNING_TAG}: {input_pdb} is protonated without ACE/NME caps (add_caps output {pdb_id}_prepared_capped.pdb not used)")

    pqr_file = f"{Path(input_pdb).stem}.pqr"
    pdb_output = f"{pdb_id}_pdb2pqr.pdb"
    cmd = f"pdb2pqr30 -ff=AMBER --titration-state-method=propka --with-ph={ph} --ffout=AMBER --keep-chain --pdb-output={pdb_output} {input_pdb} {pqr_file}"
    run_1 = subprocess.run(shlex.split(cmd), cwd=sandbox_dir, capture_output=True, text=True)
    if run_1.returncode != 0 or not Path(f"{sandbox_dir}/{pdb_output}").exists():
        error_text = "\n".join(filter(None, [run_1.stderr, run_1.stdout]))
        logger.error(f"PDB2PQR failed with error: {error_text}")
        return f"PDB2PQR failed with error: {error_text}"

    logger.info(f"PDB2PQR output saved to {sandbox_dir}/{pqr_file} and {sandbox_dir}/{pdb_output}")

    # Make sure each chain end is followed by a TER record for tleap
    n_ter = insert_ter_after_chain_ends(f"{sandbox_dir}/{pdb_output}")

    # Add back the metal ions kept by classify_metal_sites. They must come after PDB2PQR (which drops them and
    # would have nothing to protonate) and before the crystal waters, so that the protein, the ions and the
    # waters appear in the topology in the order GROMACS expects
    n_metals = add_metal_ions(f"{sandbox_dir}/{pdb_id}_metals.pdb", f"{sandbox_dir}/{pdb_output}")

    # Add back the crystal waters (removed by prepare_pdb_file_ligand), they are not protonated by PDB2PQR: tleap builds their hydrogens
    n_waters = 0
    fixed_pdb = f"{sandbox_dir}/{pdb_id}_fixed.pdb"
    if Path(fixed_pdb).exists():
        n_waters = add_crystal_waters(fixed_pdb, f"{sandbox_dir}/{pdb_output}")
    else:
        logger.warning(f"{fixed_pdb} not found: no crystal waters added to {pdb_output}")

    message = f"Protein protonated at pH={ph} with PDB2PQR (PROPKA). Saved to {sandbox_dir}/{pdb_output} (input for run_tleap_protein, {n_ter} TER records, one per chain end) and {sandbox_dir}/{pqr_file}. {n_waters} crystal waters from {pdb_id}_fixed.pdb were added at the end of {pdb_output}."
    if n_metals:
        message += (f" {n_metals} metal ion(s) from {pdb_id}_metals.pdb were added back to {pdb_output} before the "
                    f"waters; tleap parameterizes them from atomic_ions.lib.")
    if uncapped_input:
        message += (
            f"\n{UNCAPPED_WARNING_TAG}: the protonated protein comes from {input_pdb}, not from the add_caps output "
            f"{pdb_id}_prepared_capped.pdb, so NO chain end was capped with ACE/NME: truncated chain ends are simulated as "
            f"charged termini (NH3+/COO-), which adds artificial charges where the chain is cut. "
            f"You MUST tell the user in your final summary that the protein was NOT capped with ACE and NME."
        )
    return message


def rename_histidines(sandbox_dir: str, input_pdb: str, pdb_id: str) -> str:
    """
    Renames histidines HIS to account for their correct protonation.
    This tool should be ran after the protein has been capped with the add_caps function for both protein-only and protein-ligand systems.
    HIS will be renamed to HID if it contains HD1 and not HE2.
    HIS will be renamed to HIE if it contains HE2 and not HD1.
    HIS will be renamed to HIP if it contains both HD1 and HE2.

    Args:
        input_pdb (str): The path where the input PDB file is located.
        pdb_id (str): pdb id of the protein.
    """

    # Read all lines
    with open(f"{sandbox_dir}/{input_pdb}", "r") as f:
        pdb_lines = f.readlines()

    # Collect atom names per residue (keyed by resname, chain, resnum)
    residues = defaultdict(list)
    for i, line in enumerate(pdb_lines):
        if line.startswith(("ATOM", "HETATM")):
            res_name = line[17:20]
            chain_id = line[21]
            res_num = line[22:26]
            key = (chain_id, res_num)
            residues[key].append((i, line))

    # Determine new residue names for HIS residues
    his_renames = {}
    for key, atom_list in residues.items():
        # get residue name (all atoms share it)
        res_name = atom_list[0][1][17:20].strip()
        if res_name == "HIS":
            atom_names = {l[12:16].strip() for _, l in atom_list}
            if "HD1" in atom_names and "HE2" not in atom_names:
                new_name = "HID"
            elif "HD1" in atom_names and "HE2" in atom_names:
                new_name = "HIP"
            elif "HD1" not in atom_names and "HE2" in atom_names:
                new_name = "HIE"
            else:
                new_name = "HIS"
            his_renames[key] = new_name

    # Modify the lines in place
    for key, new_name in his_renames.items():
        for i, line in residues[key]:
            pdb_lines[i] = line[:17] + new_name.ljust(3) + line[20:]

    # Write output file
    output_path = os.path.join(sandbox_dir, f"{pdb_id}_prepared_capped_his.pdb")
    with open(output_path, "w") as f:
        f.writelines(pdb_lines)

    return f"Successfully renamed histidines HIS to account for their correct protonation in the PDB files and saved to {output_path}"
