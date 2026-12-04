import hashlib
import json
import re
import shlex
import shutil
import subprocess
import urllib.request
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import dimorphite_dl
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

from src.utils import get_class_logger

logger = get_class_logger(__name__, log_to_file=False)

# Pseudo-codes that are not real CCD entries for a specific molecule
GENERIC_LIGAND_CODES = {"UNL", "UNK", "LIG", "MOL", "XXX", "DRG", "INH"}
# Max number of Dimorphite-DL alternative states kept as candidates
MAX_NEARBY_STATES = 10
# Max correction (e) accepted when making the ligand total charge an integer
MAX_CHARGE_CORRECTION = 0.01
# Atoms whose hydrogens/charge differ between candidates and are at most this many bonds apart form one site
# (2 groups the atoms of a carboxylate O-C-O, amidine N-C-N, imidazole N-C-N, phosphate O-P-O, tetrazole)
SITE_MAX_BOND_DISTANCE = 2
# |pKa - pH| below which a site is reported as a mixed population
MIXED_POPULATION_PKA_WINDOW = 1.0
# A literature reference must look like a DOI or a citation with a year; placeholders are not references
LITERATURE_REFERENCE_PATTERN = re.compile(r"10\.\d{4,9}/\S+|\b(19|20)\d{2}\b")

# Ionisable groups, as SMARTS of the NEUTRAL form, with typical pKa values shown to the agent as starting points.
# The first group whose match contains an atom of a site labels the site (order: most specific first).
IONISABLE_GROUPS = [
    ("phosphate/phosphonate OH", "[PX4](=O)[OX2H1]", "~1-2 (1st), ~6-7 (2nd)"),
    ("sulfonic acid", "[SX4](=O)(=O)[OX2H1]", "< 1"),
    ("carboxylic acid", "[CX3](=O)[OX2H1]", "~4-5"),
    ("acyl sulfonamide NH", "[CX3](=O)[NX3H1][SX4](=O)=O", "~4-5"),
    ("tetrazole", "c1nnnn1", "~4.5-5"),
    ("hydroxamic acid", "[CX3](=O)[NX3][OX2H1]", "~9"),
    ("imide NH", "[CX3](=O)[NX3H1][CX3](=O)", "~9-10"),
    ("sulfonamide NH", "[NX3;H1,H2][SX4](=O)=O", "~10 (~6-8 for N-aryl/N-heteroaryl)"),
    ("phenol", "[OX2H1]c", "~10 (~7-9 with electron-withdrawing ring substituents)"),
    ("thiol", "[SX2H1]", "~8-10"),
    ("guanidine", "[NX3][CX3](=[NX2])[NX3]", "~12-13 (of the protonated form)"),
    ("amidine", "[NX3][CX3]=[NX2]", "~11-12 (of the protonated form)"),
    ("imidazole N", "[nX2;r5]:c:[nX3;r5]", "~6-7 (of the protonated form)"),
    ("pyridine-like aromatic N", "[nX2;r6]", "~5 (higher with amino substituents, e.g. 2-aminopyridine ~7)"),
    ("aniline N", "[NX3;!$(N-C=[O,N,S]);!$(N-S=O);!$(N-[#7,#8])]-c", "~4-5 (of the protonated form)"),
    ("aliphatic amine N", "[NX3;!$(N-a);!$(N-C=[O,N,S]);!$(N-S=O);!$(N-[#7,#8]);!$(N-C#N)]",
     "~10-11 (of the protonated form; ~9-9.5 benzylic, ~7.5-8.5 with an oxygen 2 bonds away e.g. morpholine, lower with fluorines)"),
]


class LigandProtonationError(ValueError):
    pass


# ---------------------------------------------------------------- helpers

def record_path(sandbox_dir: str, output_prefix: str) -> Path:
    """Provenance record of the ligand protonation, e.g. LIG_h_protonation.json."""
    return Path(sandbox_dir) / f"{output_prefix}_protonation.json"


def load_record(sandbox_dir: str, output_prefix: str) -> dict | None:
    path = record_path(sandbox_dir, output_prefix)
    if not path.exists():
        return None
    return json.loads(path.read_text())


def save_record(sandbox_dir: str, output_prefix: str, record: dict) -> None:
    record_path(sandbox_dir, output_prefix).write_text(json.dumps(record, indent=2))


def file_hash(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical_smiles(smiles: str) -> str | None:
    """Canonical SMILES without stereochemistry: protonation states are compared on connectivity, charges and hydrogens only."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, isomericSmiles=False)


def smiles_charge(smiles: str) -> int:
    return Chem.GetFormalCharge(Chem.MolFromSmiles(smiles))


def neutralize_smiles(smiles: str) -> str:
    """Neutral form of the molecule (where possible), so that the predictors start from the same reference state."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return smiles
    return Chem.MolToSmiles(rdMolStandardize.Uncharger().uncharge(mol))


# ---------------------------------------------------------------- bond orders

def get_ccd_smiles(ligand_name: str) -> str | None:
    """
    SMILES of the ligand from the PDB Chemical Component Dictionary (RCSB), used as bond-order template.
    Returns None for generic codes or if the entry cannot be fetched.
    """
    if ligand_name.upper() in GENERIC_LIGAND_CODES:
        return None
    url = f"https://data.rcsb.org/rest/v1/core/chemcomp/{ligand_name.upper()}"
    try:
        with urllib.request.urlopen(url, timeout=15) as response:
            data = json.loads(response.read().decode())
    except Exception as e:
        logger.warning(f"Could not fetch CCD entry {ligand_name} from {url}: {e}")
        return None

    # The RCSB keys are capitalised (SMILES_stereo, SMILES); the lower-case spellings are kept as a fallback in
    # case the API changes again. Getting this wrong is not harmless: the pdbx fallback below lists the plain
    # "SMILES" descriptors first, and those carry NO stereochemistry (ATP comes back with its 6 stereocentres
    # unassigned), so a silent miss here leaves the pipeline with no stereochemical reference at all.
    descriptor = data.get("rcsb_chem_comp_descriptor", {})
    smiles = (descriptor.get("SMILES_stereo") or descriptor.get("smiles_stereo")
              or descriptor.get("SMILES") or descriptor.get("smiles"))
    if not smiles:
        # SMILES_CANONICAL (CACTVS, OpenEye) carries stereochemistry; the bare SMILES entries do not, so they
        # are only taken if nothing better is on offer.
        entries = data.get("pdbx_chem_comp_descriptor", [])
        for wanted in ("SMILES_CANONICAL", "SMILES"):
            for entry in entries:
                if entry.get("type", "").upper() == wanted:
                    smiles = entry.get("descriptor")
                    break
            if smiles:
                break
    if smiles:
        logger.info(f"CCD SMILES of {ligand_name}: {smiles}")
    return smiles


def perceive_smiles_openbabel(sandbox_dir: str, ligand_pdb_file: str, output_prefix: str) -> str:
    """Bond orders perceived by Open Babel from the 3D pose (fallback when no CCD template is available)."""
    smi_file = f"{output_prefix}_input.smi"
    cmd = f"obabel {ligand_pdb_file} -O {smi_file}"
    run_1 = subprocess.run(shlex.split(cmd), cwd=sandbox_dir, capture_output=True, text=True)
    if run_1.returncode != 0:
        error_text = "\n".join(filter(None, [run_1.stderr, run_1.stdout]))
        logger.error(f"Error perceiving SMILES from Open Babel: {error_text}")
        raise RuntimeError(f"Open Babel could not perceive a SMILES from {ligand_pdb_file}: {error_text}")
    smiles = Path(f"{sandbox_dir}/{smi_file}").read_text().split()[0]
    logger.info(f"SMILES perceived by Open Babel from {ligand_pdb_file}: {smiles}")
    return smiles


# ---------------------------------------------------------------- protonation predictors

def dimorphite_states(smiles: str, ph: float) -> tuple[str, list[str]]:
    """Most probable state at pH (precision=0) and states within 1 pKa unit of pH (precision=1)."""
    states = dimorphite_dl.protonate_smiles(smiles, ph_min=ph, ph_max=ph, precision=0.0)
    if not states:
        logger.error(f"Dimorphite-DL returned no protonation state for {smiles}")
        raise RuntimeError(f"Dimorphite-DL returned no protonation state for {smiles}")
    if len(states) > 1:
        logger.warning(f"Dimorphite-DL returned several states at pH {ph}: {states}. Using the first one.")
    nearby_states = dimorphite_dl.protonate_smiles(smiles, ph_min=ph, ph_max=ph, precision=1.0)
    logger.info(f"Dimorphite-DL: state at pH {ph}: {states[0]}; states within 1 pKa unit: {nearby_states}")
    return states[0], list(nearby_states)[:MAX_NEARBY_STATES]


def _openbabel_at_ph(smiles: str, ph: float) -> str:
    run = subprocess.run(["obabel", f"-:{smiles}", "-osmi", "-p", f"{ph:g}"], capture_output=True, text=True, timeout=60)
    output = run.stdout.split()
    if run.returncode != 0 or not output:
        raise RuntimeError(f"obabel -p {ph:g} failed: {run.stderr.strip() or run.stdout.strip()}")
    return output[0]


def openbabel_state(smiles: str, ph: float) -> dict:
    """
    State at pH predicted by Open Babel (obabel -p): rule-based, each ionisable group is (de)protonated according to the
    pKa of its SMARTS pattern in Open Babel's phmodel.txt, independently of the rest of the molecule (a crude but
    independent second opinion). The states at pH - 1 and pH + 1 are also computed:
    if they differ from the state at pH, a group has a tabulated pKa within 1 unit of the pH.
    Returns {"available", "smiles", "states_ph_minus_1_plus_1", "ambiguous", "error"}; never stops the pipeline.
    """
    if shutil.which("obabel") is None:
        logger.warning("Open Babel (obabel) is not available for the protonation comparison")
        return {"available": False, "smiles": None, "states_ph_minus_1_plus_1": [], "ambiguous": False, "error": "obabel not found"}
    try:
        state = _openbabel_at_ph(smiles, ph)
        around = [_openbabel_at_ph(smiles, ph - 1.0), _openbabel_at_ph(smiles, ph + 1.0)]
        ambiguous = any(canonical_smiles(s) != canonical_smiles(state) for s in around)
        logger.info(f"Open Babel: state at pH {ph}: {state}; states at pH {ph - 1:g} and {ph + 1:g}: {around}")
        return {"available": True, "smiles": state, "states_ph_minus_1_plus_1": around, "ambiguous": ambiguous, "error": None}
    except Exception as e:
        logger.warning(f"Open Babel protonation failed for {smiles}: {type(e).__name__}: {e}")
        return {"available": True, "smiles": None, "states_ph_minus_1_plus_1": [], "ambiguous": False, "error": f"{type(e).__name__}: {e}"}


# ---------------------------------------------------------------- build ligand files from a state

def build_ligand_from_smiles(sandbox_dir: str, ligand_pdb_file: str, prot_smiles: str, output_prefix: str, ligand_name: str) -> Chem.Mol:
    """
    Puts the protonation state prot_smiles on the crystal pose: the heavy atoms and connectivity of the pose are kept,
    bond orders, formal charges and hydrogens come from prot_smiles (RDKit AssignBondOrdersFromTemplate),
    hydrogens get coordinates (Chem.AddHs(addCoords=True)).
    Writes {output_prefix}.sdf (bond orders + formal charges) and {output_prefix}.pdb (atom names C1, C2, ..., H1, ...).
    Raises LigandProtonationError if the state does not match the pose or is not chemically valid.
    """
    pose = Chem.MolFromPDBFile(f"{sandbox_dir}/{ligand_pdb_file}", removeHs=True)
    if pose is None:
        raise LigandProtonationError(f"RDKit could not read {ligand_pdb_file}")
    template = Chem.MolFromSmiles(prot_smiles)
    if template is None:
        raise LigandProtonationError(f"Invalid SMILES: {prot_smiles}")
    # AssignBondOrdersFromTemplate also accepts a template matching only part of the pose: check the whole molecule
    if template.GetNumAtoms() != pose.GetNumAtoms():
        raise LigandProtonationError(f"SMILES {prot_smiles} has {template.GetNumAtoms()} heavy atoms but {ligand_pdb_file} has {pose.GetNumAtoms()}")
    try:
        mol = AllChem.AssignBondOrdersFromTemplate(template, pose)
    except ValueError as e:
        raise LigandProtonationError(f"SMILES {prot_smiles} does not match the heavy atoms of {ligand_pdb_file}: {e}")
    if Chem.MolToSmiles(Chem.RemoveHs(mol), isomericSmiles=False) != Chem.MolToSmiles(template, isomericSmiles=False):
        raise LigandProtonationError(f"SMILES {prot_smiles} does not match the connectivity of {ligand_pdb_file}")
    try:
        Chem.SanitizeMol(mol)
    except Exception as e:
        raise LigandProtonationError(f"State {prot_smiles} is not chemically valid on the pose: {e}")
    if Descriptors.NumRadicalElectrons(mol) != 0:
        raise LigandProtonationError(f"State {prot_smiles} has radical electrons: hydrogens are missing")

    mol = Chem.AddHs(mol, addCoords=True)
    Chem.AssignStereochemistryFrom3D(mol)
    mol.SetProp("_Name", ligand_name)

    # Atom names element+counter (C1, C2, ..., H1, ...), right format for antechamber/GROMACS
    counters = defaultdict(int)
    for atom in mol.GetAtoms():
        element = atom.GetSymbol()
        counters[element] += 1
        name = f"{element}{counters[element]}"
        info = Chem.AtomPDBResidueInfo()
        info.SetName(f" {name:<3}" if len(element) == 1 and len(name) < 4 else f"{name:<4}")
        info.SetResidueName(ligand_name)
        info.SetResidueNumber(1)
        info.SetIsHeteroAtom(True)
        atom.SetMonomerInfo(info)

    Chem.MolToMolFile(mol, f"{sandbox_dir}/{output_prefix}.sdf")
    Chem.MolToPDBFile(mol, f"{sandbox_dir}/{output_prefix}.pdb")
    logger.info(f"Protonated ligand ({mol.GetNumAtoms()} atoms, net formal charge {Chem.GetFormalCharge(mol)}) "
                f"written to {sandbox_dir}/{output_prefix}.sdf and {sandbox_dir}/{output_prefix}.pdb")
    return mol


def _selection(candidate: dict, source: str, rationale: str, reference: str | None) -> dict:
    return {
        "id": candidate["id"],
        "smiles": candidate["smiles"],
        "net_charge": candidate["net_charge"],
        "source": source,
        "matches_predictor": bool(candidate["sources"]),
        "rationale": rationale,
        "reference": reference,
        "time": datetime.now().isoformat(timespec="seconds"),
    }


def _store_file_hashes(sandbox_dir: str, output_prefix: str, record: dict) -> None:
    record["files"] = {
        f"{output_prefix}.sdf": file_hash(Path(sandbox_dir) / f"{output_prefix}.sdf"),
        f"{output_prefix}.pdb": file_hash(Path(sandbox_dir) / f"{output_prefix}.pdb"),
    }


# ---------------------------------------------------------------- protonation sites

def _map_to_reference(reference: Chem.Mol, smiles: str) -> tuple[Chem.Mol, tuple[int, ...]] | None:
    """
    Maps the heavy atoms of a candidate state onto the neutral reference molecule. Charges, hydrogens and bond orders are
    ignored (generic bonds), so that all protonation states/tautomers of the same molecule match.
    Returns (candidate mol, match) with match[reference atom index] = candidate atom index, or None.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() != reference.GetNumAtoms():
        return None
    query = Chem.RWMol(reference)
    for atom in query.GetAtoms():
        atom.SetFormalCharge(0)
    params = Chem.AdjustQueryParameters.NoAdjustments()
    params.makeBondsGeneric = True
    match = mol.GetSubstructMatch(Chem.AdjustQueryProperties(query.GetMol(), params))
    if len(match) != reference.GetNumAtoms():
        return None
    return mol, match


def _label_site(reference: Chem.Mol, atoms: list[int]) -> tuple[str, str]:
    """Functional group (label, typical pKa) of a site, from the first IONISABLE_GROUPS pattern matching one of its atoms."""
    for label, smarts, typical_pka in IONISABLE_GROUPS:
        for match in reference.GetSubstructMatches(Chem.MolFromSmarts(smarts)):
            if set(match) & set(atoms):
                return label, typical_pka
    elements = "/".join(sorted({reference.GetAtomWithIdx(i).GetSymbol() for i in atoms}))
    return f"ionisable {elements} (group not recognised)", "unknown: estimate from chemical knowledge"


def compute_protonation_sites(neutral_smiles: str, candidates: list[dict]) -> list[dict] | None:
    """
    Sites where the candidate states differ: heavy atoms whose number of hydrogens or formal charge is not the same in all
    candidates, grouped when at most SITE_MAX_BOND_DISTANCE bonds apart (e.g. the two O of a carboxylate).
    For each site and candidate the total number of hydrogens and the charge on the site atoms are given; a site with
    several hydrogen counts ("h_levels") is a (de)protonation site, a site with a single hydrogen count is a tautomer site.
    Site ids are the element and 1-based index (in neutral_smiles) of the first atom of the site, e.g. "O24", "N12".
    Returns None if a candidate cannot be mapped onto the neutral molecule.
    """
    reference = Chem.MolFromSmiles(neutral_smiles)
    if reference is None or len(candidates) < 2:
        return [] if reference is not None else None

    mapped = {}
    for candidate in candidates:
        result = _map_to_reference(reference, candidate["smiles"])
        if result is None:
            logger.warning(f"Candidate {candidate['id']} could not be mapped onto {neutral_smiles}: no protonation site analysis")
            return None
        mapped[candidate["id"]] = result

    def atom_state(cid: str, ref_idx: int) -> tuple[int, int]:
        mol, match = mapped[cid]
        atom = mol.GetAtomWithIdx(match[ref_idx])
        return atom.GetTotalNumHs(), atom.GetFormalCharge()

    varying = [i for i in range(reference.GetNumAtoms()) if len({atom_state(cid, i) for cid in mapped}) > 1]

    # group the varying atoms that are close to each other (union-find)
    distances = Chem.GetDistanceMatrix(reference)
    parent = {i: i for i in varying}

    def find(i):
        while parent[i] != i:
            i = parent[i]
        return i

    for a in varying:
        for b in varying:
            if a < b and distances[a][b] <= SITE_MAX_BOND_DISTANCE:
                parent[find(b)] = find(a)
    groups = defaultdict(list)
    for i in varying:
        groups[find(i)].append(i)

    sites = []
    for atoms in sorted(groups.values(), key=min):
        h_by_candidate = {cid: sum(atom_state(cid, i)[0] for i in atoms) for cid in mapped}
        charge_by_candidate = {cid: sum(atom_state(cid, i)[1] for i in atoms) for cid in mapped}
        label, typical_pka = _label_site(reference, atoms)
        environment = {j for i in atoms for j in range(reference.GetNumAtoms()) if distances[i][j] <= 2}
        first = reference.GetAtomWithIdx(min(atoms))
        sites.append({
            "id": f"{first.GetSymbol()}{first.GetIdx() + 1}",
            "atoms": atoms,
            "label": label,
            "typical_pka": typical_pka,
            "environment": Chem.MolFragmentToSmiles(reference, atomsToUse=sorted(environment)),
            "h_levels": sorted(set(h_by_candidate.values())),
            "h_by_candidate": h_by_candidate,
            "charge_by_candidate": charge_by_candidate,
        })
    return sites


def _format_sites(sites: list[dict] | None, candidate_ids: list[str]) -> list[str]:
    if sites is None:
        return ["Protonation sites: the candidates could not be compared atom by atom; compare their SMILES."]
    if not sites:
        return []
    lines = ["Sites where the candidate states differ (site id: group, typical pKa, local structure | per candidate: H on the site atoms, charge):"]
    for site in sites:
        kind = "" if len(site["h_levels"]) > 1 else " [same number of H in all candidates: tautomers, no pKa needed]"
        per_candidate = ", ".join(
            f"{cid}: {site['h_by_candidate'][cid]}H {site['charge_by_candidate'][cid]:+d}" for cid in candidate_ids if cid in site["h_by_candidate"]
        )
        lines.append(f"  {site['id']}: {site['label']}, typical pKa {site['typical_pka']}, local structure {site['environment']}{kind} | {per_candidate}")
    return lines


def _evaluate_pka_estimates(sites: list[dict], estimates: list[dict] | None, ph: float) -> tuple[dict, list[dict], list[str]]:
    """
    Checks the agent's pKa estimates (one value per (de)protonation step of each protonation site, i.e. len(h_levels) - 1 values)
    and predicts the number of hydrogens of each site at the pH: lowest level + number of pKa values above the pH.
    Returns ({site id: predicted H}, evaluated estimates, errors).
    """
    protonation_sites = {s["id"]: s for s in sites if len(s["h_levels"]) > 1}
    given = {}
    errors = []
    for estimate in estimates or []:
        site_id = str(estimate.get("site", "")).strip()
        if site_id not in protonation_sites:
            errors.append(f"unknown site {site_id!r} (protonation sites: {sorted(protonation_sites)})")
            continue
        given[site_id] = estimate

    predicted, evaluated = {}, []
    for site_id, site in protonation_sites.items():
        n_steps = len(site["h_levels"]) - 1
        estimate = given.get(site_id)
        if estimate is None:
            errors.append(f"missing pKa estimate for site {site_id} ({site['label']}, {n_steps} value(s) needed)")
            continue
        try:
            pkas = sorted(float(v) for v in estimate.get("pka_values", []))
        except (TypeError, ValueError):
            errors.append(f"site {site_id}: pka_values must be numbers")
            continue
        if len(pkas) != n_steps:
            errors.append(f"site {site_id}: {len(pkas)} pKa value(s) given, {n_steps} needed (H levels {site['h_levels']})")
            continue
        if not str(estimate.get("justification", "")).strip():
            errors.append(f"site {site_id}: a justification of the pKa estimate is required")
            continue
        predicted[site_id] = site["h_levels"][0] + sum(1 for pka in pkas if pka > ph)
        evaluated.append({
            "site": site_id,
            "label": site["label"],
            "pka_values": pkas,
            "justification": str(estimate["justification"]).strip(),
            # Henderson-Hasselbalch: fraction protonated for each step
            "fraction_protonated": [round(1.0 / (1.0 + 10 ** (ph - pka)), 4) for pka in pkas],
            "mixed_population": any(abs(pka - ph) < MIXED_POPULATION_PKA_WINDOW for pka in pkas),
            "predicted_h": predicted[site_id],
        })
    return predicted, evaluated, errors


def is_literature_reference(reference: str | None) -> bool:
    """True if the reference looks like a DOI or a citation with a publication year."""
    return bool(reference and LITERATURE_REFERENCE_PATTERN.search(reference))


def agreed_state(record: dict) -> str | None:
    """Candidate id predicted by both Dimorphite-DL and Open Babel, or None if they disagree (or only one was available)."""
    return record["dimorphite"]["state"] if record.get("comparison") == "agree" else None


def pending_decision_message(record: dict | None) -> str | None:
    """Message if the protonation state still has to be decided by the agent (set_ligand_protonation), otherwise None."""
    if record is None or not record.get("decision_required") or record.get("decision"):
        return None
    sites = [s["id"] for s in record.get("sites") or [] if len(s["h_levels"]) > 1]
    return (
        f"the protonation state of ligand {record['ligand_name']} has not been decided: Dimorphite-DL and Open Babel disagree or the state "
        f"is ambiguous (comparison: {record['comparison']}, ambiguous: {record['ambiguous']}), and {record['selected']['id']} is only the "
        "provisional Dimorphite-DL state. Call set_ligand_protonation with the candidate_id you choose (also to keep the provisional state), "
        + (f"a pKa estimate for each protonation site ({', '.join(sites)}) " if sites else "")
        + "and a rationale. "
        + (f"Dimorphite-DL and Open Babel AGREE on {agreed_state(record)}: another state is only accepted with a literature reference "
           "(DOI or citation with year) supporting it."
           if agreed_state(record) else
           "A missing literature reference is not a reason to keep the provisional state: decide from chemical knowledge.")
    )


def summarize_record(record: dict) -> str:
    """Short text for the agent: chosen state, agreement between predictors, alternatives, sites where they differ."""
    selected = record["selected"]
    pending = pending_decision_message(record) is not None
    candidate_ids = [c["id"] for c in record["candidates"]]
    lines = [
        f"Ligand {record['ligand_name']} protonation at pH {record['ph']} (bond orders from {record['bond_order_source']}): "
        + ("PROVISIONAL (not decided yet) " if pending else "selected ")
        + f"state {selected['id']} {selected['smiles']} (net charge {selected['net_charge']:+d}, source: {selected['source']}).",
        f"Comparison Dimorphite-DL vs Open Babel: {record['comparison'].upper()}."
        + (" Ambiguous: several states are within 1 pKa unit of the pH." if record["ambiguous"] else ""),
        "Candidate states: " + "; ".join(
            f"{c['id']} {c['smiles']} (charge {c['net_charge']:+d}, from {', '.join(c['sources']) or 'agent'})" for c in record["candidates"]
        ),
    ]
    if record.get("openbabel", {}).get("error"):
        lines.append(f"Open Babel: {record['openbabel']['error']}")
    lines += _format_sites(record.get("sites"), candidate_ids)
    if pending:
        lines.append(
            "ACTION REQUIRED (param_ligand refuses to run until this is done): Dimorphite-DL and Open Babel both use tabulated pKa values per "
            "functional group (Open Babel ignores the effect of neighbouring groups; it does not deprotonate free phosphoric acid, but "
            "does deprotonate phosphate esters), so neither is a reference and the provisional state may be wrong. "
            "1) Look for literature evidence on the protonation state of this ligand (search_papers); if there is none, use chemical knowledge. "
            "2) For each protonation site listed above, estimate the pKa of each (de)protonation step: start from the typical value and correct for "
            "the neighbouring groups (electron-withdrawing groups, conjugation, nearby charges, intramolecular hydrogen bonds). "
            "3) Choose the candidate whose sites are in the state that dominates at the pH (site protonated if its pKa > pH). "
            "4) Call set_ligand_protonation with this candidate_id (even if it is the provisional state), the site_pka_estimates and a rationale; "
            "the tool refuses a candidate that is inconsistent with your pKa estimates. Do NOT edit the ligand files directly."
        )
        if agreed_state(record):
            lines.append(
                f"Dimorphite-DL and Open Babel AGREE on state {agreed_state(record)}; the ambiguity only comes from states within 1 pKa unit. "
                f"Overriding two agreeing predictors requires literature evidence: set_ligand_protonation refuses any state other than "
                f"{agreed_state(record)} unless 'reference' gives a DOI or a citation (with year) reporting the protonation state or the pKa "
                f"of this ligand or a close analogue. Without such a reference, confirm {agreed_state(record)}."
            )
    if record.get("decision"):
        decision = record["decision"]
        lines.append(f"Decision: state {decision['candidate_id']} chosen by the agent ({decision['rationale']}).")
    return "\n".join(lines)


# ---------------------------------------------------------------- main entry points

def protonate_ligand(sandbox_dir: str, ligand_pdb_file: str, output_prefix: str, ligand_name: str, ph: float = 7.0) -> dict:
    """
    Protonates a ligand at the given pH while keeping its heavy-atom coordinates.
      1. Bond orders: from the PDB Chemical Component Dictionary entry of ligand_name, otherwise perceived by Open Babel from the pose.
      2. Protonation state: Dimorphite-DL state at `ph` (applied by default) compared with the Open Babel (obabel -p) state at `ph`.
      3. All distinct states (Dimorphite-DL state and states within 1 pKa unit, Open Babel state) are stored as candidates
         in {output_prefix}_protonation.json, with the agreement between predictors.
      4. The selected state is put on the pose (build_ligand_from_smiles): writes {output_prefix}.sdf and {output_prefix}.pdb.

    Args:
        sandbox_dir (str): Directory where the ligand PDB file is located and where output files will be saved.
        ligand_pdb_file (str): Extracted ligand pose (heavy atoms, hydrogens are ignored), relative to sandbox_dir.
        output_prefix (str): Name of the output files without extension, relative to sandbox_dir (e.g. UNL_h).
        ligand_name (str): Residue name written in the output PDB.
        ph (float): pH at which the protonation state is chosen.
    Returns:
        The provenance record (dict).
    """
    # 1. Bond orders: CCD template if it matches the pose, otherwise Open Babel
    input_smiles, bond_order_source = None, None
    ccd_smiles = get_ccd_smiles(ligand_name)
    if ccd_smiles:
        try:
            build_ligand_from_smiles(sandbox_dir, ligand_pdb_file, ccd_smiles, output_prefix, ligand_name)
            input_smiles, bond_order_source = ccd_smiles, "ccd"
        except LigandProtonationError as e:
            logger.warning(f"CCD SMILES of {ligand_name} does not match the pose in {ligand_pdb_file} ({e}), using Open Babel bond orders")
    if input_smiles is None:
        input_smiles, bond_order_source = perceive_smiles_openbabel(sandbox_dir, ligand_pdb_file, output_prefix), "openbabel"

    # 2. Predictors, both starting from the neutral form
    neutral_smiles = neutralize_smiles(input_smiles)
    dimorphite_smiles, nearby_states = dimorphite_states(neutral_smiles, ph)
    openbabel_result = openbabel_state(neutral_smiles, ph)

    # 3. Candidates (deduplicated on canonical SMILES)
    candidates: list[dict] = []

    def add_candidate(smiles: str, source: str) -> str | None:
        canonical = canonical_smiles(smiles)
        if canonical is None:
            return None
        for candidate in candidates:
            if candidate["canonical"] == canonical:
                if source not in candidate["sources"]:
                    candidate["sources"].append(source)
                return candidate["id"]
        candidate_id = f"C{len(candidates) + 1}"
        candidates.append({"id": candidate_id, "smiles": smiles, "canonical": canonical,
                           "net_charge": smiles_charge(smiles), "sources": [source]})
        return candidate_id

    dimorphite_id = add_candidate(dimorphite_smiles, "dimorphite")
    openbabel_id = add_candidate(openbabel_result["smiles"], "openbabel") if openbabel_result["smiles"] else None
    nearby_ids = [add_candidate(s, "dimorphite_nearby") for s in nearby_states]

    # comparison Dimorphite-DL vs Open Babel (minor: same net charge, e.g. tautomer; major: different net charge)
    dimorphite_candidate = next(c for c in candidates if c["id"] == dimorphite_id)
    if openbabel_id is None:
        comparison = "single_predictor"
    elif openbabel_id == dimorphite_id:
        comparison = "agree"
    else:
        openbabel_candidate = next(c for c in candidates if c["id"] == openbabel_id)
        same_charge = openbabel_candidate["net_charge"] == dimorphite_candidate["net_charge"]
        comparison = "minor_disagreement" if same_charge else "major_disagreement"

    ambiguous = len({i for i in nearby_ids if i}) > 1 or openbabel_result["ambiguous"]

    # 4. Apply the Dimorphite-DL state by default (raises LigandProtonationError if it does not fit the pose)
    build_ligand_from_smiles(sandbox_dir, ligand_pdb_file, dimorphite_smiles, output_prefix, ligand_name)

    record = {
        "ligand_name": ligand_name,
        "pose_file": ligand_pdb_file,
        "output_prefix": output_prefix,
        "ph": ph,
        "bond_order_source": bond_order_source,
        "input_smiles": input_smiles,
        "neutral_smiles": neutral_smiles,
        "candidates": candidates,
        "dimorphite": {"state": dimorphite_id, "nearby_states": [i for i in nearby_ids if i]},
        "openbabel": {**openbabel_result, "state": openbabel_id},
        "comparison": comparison,
        "ambiguous": ambiguous,
        "sites": compute_protonation_sites(neutral_smiles, candidates),
        # the agent must confirm or change the state (set_ligand_protonation) before param_ligand when the predictors
        # disagree or the state is ambiguous
        "decision_required": comparison in ("minor_disagreement", "major_disagreement") or ambiguous,
        "decision": None,
        "selected": _selection(dimorphite_candidate, "dimorphite (default)", "Default: most probable Dimorphite-DL state at the simulation pH", None),
        "history": [],
        "manual_override": False,
    }
    _store_file_hashes(sandbox_dir, output_prefix, record)
    save_record(sandbox_dir, output_prefix, record)
    logger.info(summarize_record(record))
    return record


def set_ligand_protonation(sandbox_dir: str, ligand_file: str, rationale: str, candidate_id: str | None = None,
                           smiles: str | None = None, reference: str | None = None,
                           site_pka_estimates: list[dict] | None = None) -> str:
    """
    The only way for the agent to confirm or change the protonation state of a ligand. The state is either one of the
    candidate states of {prefix}_protonation.json (candidate_id) or a SMILES (e.g. from the literature, reference required
    if it is not a candidate).
    If the candidates differ at protonation sites, site_pka_estimates ([{"site", "pka_values", "justification"}]) must give
    the pKa of each (de)protonation step of each site; the state predicted from these pKa values at the pH must be the
    chosen state, otherwise the call is refused.
    Choosing the current state records the decision (required by param_ligand when the predictors disagree or the state is
    ambiguous). Choosing another state rebuilds the ligand .sdf/.pdb, logs the decision in the provenance record and moves
    all files derived from the previous state to a stale_protonation_* folder.
    """
    prefix = Path(ligand_file).stem
    record = load_record(sandbox_dir, prefix)
    if record is None:
        return f"Ligand protonation change refused: no protonation record {record_path(sandbox_dir, prefix).name} found. Run prepare_pdb_file_ligand first."
    if not rationale or not rationale.strip():
        return "Ligand protonation change refused: a rationale is required."

    candidates = record["candidates"]
    if candidate_id:
        candidate = next((c for c in candidates if c["id"] == candidate_id), None)
        if candidate is None:
            return f"Ligand protonation change refused: unknown candidate_id {candidate_id}. Candidates: {[c['id'] for c in candidates]}"
    elif smiles:
        canonical = canonical_smiles(smiles)
        if canonical is None:
            return f"Ligand protonation change refused: invalid SMILES {smiles}"
        candidate = next((c for c in candidates if c["canonical"] == canonical), None)
        if candidate is None:
            if not reference or not reference.strip():
                return ("Ligand protonation change refused: this state was not predicted by Dimorphite-DL or Open Babel, "
                        "a literature reference (DOI or citation) is required.")
            candidate = {"id": f"C{len(candidates) + 1}", "smiles": smiles, "canonical": canonical,
                         "net_charge": smiles_charge(smiles), "sources": []}
    else:
        return "Ligand protonation change refused: provide a candidate_id or a SMILES."

    # Two agreeing predictors can only be overridden with literature support
    agreed_id = agreed_state(record)
    if agreed_id and candidate["id"] != agreed_id and not is_literature_reference(reference):
        agreed = next(c for c in candidates if c["id"] == agreed_id)
        logger.warning(f"Override of the agreeing predictors ({agreed_id}) by {candidate['id']} refused: no literature reference ({reference!r})")
        return (
            f"Ligand protonation change refused: Dimorphite-DL and Open Babel both predict state {agreed_id} {agreed['smiles']} "
            f"(net charge {agreed['net_charge']:+d}) at pH {record['ph']}. Choosing another state ({candidate['id']}) requires a literature "
            "reference (DOI or citation with year, given in 'reference') reporting the protonation state or the pKa of this ligand or a "
            f"close analogue; chemical knowledge alone is not enough. Without such a reference, confirm {agreed_id} "
            "(with site_pka_estimates consistent with it)."
        )

    # The chosen state must be the one predicted by the agent's pKa estimates at each protonation site
    all_candidates = candidates + ([candidate] if candidate not in candidates else [])
    sites = compute_protonation_sites(record["neutral_smiles"], all_candidates)
    evaluated = []
    if sites is None:
        logger.warning("Protonation sites could not be computed, the pKa estimates are not checked")
    else:
        predicted, evaluated, errors = _evaluate_pka_estimates(sites, site_pka_estimates, record["ph"])
        if errors:
            return (
                "Ligand protonation change refused: " + "; ".join(errors) + ". Give site_pka_estimates for every protonation site:\n"
                + "\n".join(_format_sites(sites, [c["id"] for c in all_candidates]))
            )
        mismatches = [
            f"site {site_id}: your pKa values {e['pka_values']} at pH {record['ph']} give {predicted[site_id]}H, "
            f"{candidate['id']} has {next(s for s in sites if s['id'] == site_id)['h_by_candidate'][candidate['id']]}H"
            for e in evaluated for site_id in [e["site"]]
            if next(s for s in sites if s["id"] == site_id)["h_by_candidate"][candidate["id"]] != predicted[site_id]
        ]
        if mismatches:
            consistent = [c["id"] for c in all_candidates
                          if all(s["h_by_candidate"][c["id"]] == predicted[s["id"]] for s in sites if s["id"] in predicted)]
            return (
                f"Ligand protonation change refused: state {candidate['id']} is inconsistent with your pKa estimates ("
                + "; ".join(mismatches) + "). "
                + (f"Candidate(s) consistent with your estimates: {consistent}. " if consistent else
                   "No candidate is consistent with your estimates: check them, or give the SMILES of the predicted state with a literature reference. ")
                + "Either choose a consistent candidate or revise the pKa estimates."
            )

    decision = {
        "candidate_id": candidate["id"],
        "rationale": rationale.strip(),
        "reference": reference,
        "site_pka_estimates": evaluated,
        "time": datetime.now().isoformat(timespec="seconds"),
    }
    mixed = [e["site"] for e in evaluated if e["mixed_population"]]
    mixed_note = (f" Note: site(s) {', '.join(mixed)} have a pKa within {MIXED_POPULATION_PKA_WINDOW:g} unit of the pH, so the other "
                  "state is also populated; report this uncertainty in your summary.") if mixed else ""

    if candidate["id"] == record["selected"]["id"]:
        if record.get("decision") and record["decision"]["candidate_id"] == candidate["id"]:
            return f"State {candidate['id']} is already the selected and confirmed state, nothing changed."
        record["decision"] = decision
        record["selected"]["rationale"] = rationale.strip()
        record["selected"]["reference"] = reference
        save_record(sandbox_dir, prefix, record)
        logger.info(f"Ligand protonation state {candidate['id']} confirmed by the agent: {rationale} (pKa estimates: {evaluated})")
        return (
            f"Ligand protonation state {candidate['id']} {candidate['smiles']} (net charge {candidate['net_charge']:+d}) confirmed; "
            f"the decision was logged in {record_path(sandbox_dir, prefix).name}. The ligand files are unchanged, you can run param_ligand."
            + mixed_note
        )

    try:
        build_ligand_from_smiles(sandbox_dir, record["pose_file"], candidate["smiles"], prefix, record["ligand_name"])
    except LigandProtonationError as e:
        return f"Ligand protonation change refused: {e}"

    if candidate not in candidates:
        candidates.append(candidate)
    if sites is not None:
        record["sites"] = sites
    source = "literature" if not candidate["sources"] else ", ".join(candidate["sources"])
    record["history"].append(record["selected"])
    record["selected"] = _selection(candidate, f"agent: {source}", rationale.strip(), reference)
    record["decision"] = decision
    record["manual_override"] = record["manual_override"] or not candidate["sources"]
    _store_file_hashes(sandbox_dir, prefix, record)
    moved = _move_stale_files(sandbox_dir, prefix, record["ligand_name"])
    save_record(sandbox_dir, prefix, record)

    logger.info(f"Ligand protonation changed to {candidate['id']} {candidate['smiles']} by the agent: {rationale} (reference: {reference}, pKa estimates: {evaluated})")
    return (
        f"Ligand protonation changed to {candidate['id']} {candidate['smiles']} (net charge {candidate['net_charge']:+d}). "
        f"{prefix}.sdf and {prefix}.pdb were rebuilt and the decision was logged in {record_path(sandbox_dir, prefix).name}. "
        + (f"Files derived from the previous state were moved to {moved}. " if moved else "")
        + "You must now run param_ligand, run_tleap_ligand and run_tleap_protein again, then the GROMACS steps."
        + mixed_note
    )


def _move_stale_files(sandbox_dir: str, prefix: str, ligand_name: str) -> str | None:
    """Moves files built from the previous ligand state (parameters, topology, MD outputs) to a stale_protonation_* folder."""
    sandbox = Path(sandbox_dir)
    patterns = [
        f"{prefix}.mol2", f"{ligand_name}.frcmod", f"{ligand_name}.lib", f"{ligand_name}.prmtop", f"{ligand_name}.inpcrd",
        f"{ligand_name}.itp", f"{ligand_name}_backup.itp", f"{ligand_name}.prm", f"{ligand_name}.gro",
        f"posre_{ligand_name}.itp", f"index_{ligand_name}.ndx",
        "complex.gro", "complex_backup.gro", "topol.top", "topol_without_posre.top",
        "em.*", "nvt.*", "npt.*", "md.*", "*.xvg",
    ]
    stale = sorted({p for pattern in patterns for p in sandbox.glob(pattern) if p.is_file() and p.suffix != ".mdp"})
    if not stale:
        return None
    stale_dir = sandbox / f"stale_protonation_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    stale_dir.mkdir()
    for path in stale:
        shutil.move(str(path), stale_dir / path.name)
    logger.info(f"Moved {len(stale)} files built from the previous ligand state to {stale_dir}")
    return str(stale_dir)


def check_ligand_consistency(sandbox_dir: str, prefix: str, mol2_file: str | None = None) -> list[str]:
    """
    Checks that the ligand files all describe the selected protonation state of {prefix}_protonation.json:
      - {prefix}.sdf and {prefix}.pdb were not modified outside protonate_ligand/set_ligand_protonation (file hashes)
      - net charge of the .sdf equals the selected state, same elements in the same order in .sdf, .pdb and .mol2
      - sum of the partial charges of the .mol2 equals the net charge
    Returns the list of problems (empty if consistent).
    """
    sandbox = Path(sandbox_dir)
    record = load_record(sandbox_dir, prefix)
    if record is None:
        return [f"No protonation record {record_path(sandbox_dir, prefix).name}: the ligand was not protonated with prepare_pdb_file_ligand."]

    problems = []
    for name, expected_hash in record.get("files", {}).items():
        path = sandbox / name
        if not path.exists():
            problems.append(f"{name} is missing")
        elif file_hash(path) != expected_hash:
            problems.append(f"{name} was modified outside prepare_pdb_file_ligand/set_ligand_protonation")

    sdf = Chem.MolFromMolFile(str(sandbox / f"{prefix}.sdf"), removeHs=False)
    if sdf is None:
        return problems + [f"RDKit could not read {prefix}.sdf"]
    net_charge = record["selected"]["net_charge"]
    if Chem.GetFormalCharge(sdf) != net_charge:
        problems.append(f"{prefix}.sdf has net charge {Chem.GetFormalCharge(sdf)}, selected state has {net_charge}")
    sdf_elements = [a.GetSymbol() for a in sdf.GetAtoms()]

    pdb = Chem.MolFromPDBFile(str(sandbox / f"{prefix}.pdb"), removeHs=False, sanitize=False)
    if pdb is None:
        problems.append(f"RDKit could not read {prefix}.pdb")
    elif [a.GetSymbol() for a in pdb.GetAtoms()] != sdf_elements:
        problems.append(f"{prefix}.pdb and {prefix}.sdf do not contain the same atoms ({pdb.GetNumAtoms()} vs {len(sdf_elements)} atoms)")

    if mol2_file is not None:
        mol2_path = sandbox / mol2_file
        if not mol2_path.exists():
            problems.append(f"{mol2_file} is missing")
        else:
            atom_block = mol2_path.read_text().split("@<TRIPOS>ATOM")[1].split("@<TRIPOS>")[0]
            atom_lines = [l.split() for l in atom_block.strip().splitlines() if l.strip()]
            # GAFF/GAFF2 hydrogen atom types all start with "h" (ha, hc, hn, ho, h1...), heavy-atom types never do
            mol2_n_h = sum(1 for fields in atom_lines if fields[5].lower().startswith("h"))
            sdf_n_h = sdf_elements.count("H")
            if len(atom_lines) != len(sdf_elements):
                problems.append(f"{mol2_file} has {len(atom_lines)} atoms, {prefix}.sdf has {len(sdf_elements)}")
            if mol2_n_h != sdf_n_h:
                problems.append(f"{mol2_file} has {mol2_n_h} hydrogens, {prefix}.sdf has {sdf_n_h}")
            total_charge = sum(float(fields[8]) for fields in atom_lines)
            if abs(total_charge - net_charge) > MAX_CHARGE_CORRECTION:
                problems.append(f"Sum of partial charges in {mol2_file} is {total_charge:.4f}, selected state has net charge {net_charge}")

    for problem in problems:
        logger.error(f"Ligand consistency check: {problem}")
    return problems
