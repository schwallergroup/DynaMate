"""
Construct residues of the crystal structure (SEQADV records 'EXPRESSION TAG', 'CLONING ARTIFACT',
'INITIATING METHIONINE', 'LINKER').

A deposited SEQRES record describes the CONSTRUCT that was crystallised, not the protein: it also lists the
residues left over from expression and cloning (a His-tag remnant, a GS linker, the methionine of the start
codon). SEQADV marks them, by saying that they are absent from the reference database sequence the entry is
aligned to (DBREF).

PDBFixer knows nothing of this. It compares SEQRES with the residue numbering and rebuilds whatever is
missing, so an unresolved tag is invented from template geometry and simulated: in 6QHP that is a GLY-HIS
strand and an ALA-PRO-GLY-SER tail on each of the two chains, carrying the formal charges of the termini,
while the real N-terminal ammonium of Met1 is nowhere in the system. Coordinates for a disordered, non-native
tail are a guess about a part of the molecule that the experiment did not see and that the protein does not
have, so they are not built: the tag is dropped and the native terminus underneath becomes the chain end.

A residue is dropped only when all three hold:
  1. its SEQADV conflict comment is one of TAG_CONFLICTS;
  2. it lies in the leading or trailing run of such residues of the chain (a tag is terminal by definition;
     an INTERNAL linker joins two parts of the construct that are both present, and dropping it would break
     the chain into two fragments that add_caps would then cap and tleap would simulate separately);
  3. it has no coordinates in the structure. A resolved tag residue was seen by the experiment and is kept,
     charged terminus included: that is 6JJ3, whose initiating MET43 precedes the UNP segment 44-167 and is
     the first residue of the file.

This is not optional and has no flag: there is no case for inventing a tail the construct's own density does
not show. Whatever is dropped, and whatever is kept because of rules 2 and 3, is reported to the user.

Used in two places, which MUST agree (see summarize_construct_tags):
  - fix_pdb_file, through drop_tag_residues: the tag is removed from the residues PDBFixer rebuilds;
  - find_truncated_termini: the same residues are removed from the reference SEQRES before the chain ends are
    compared with it. Without this the exposed native terminus (MET-PRO-ASP against a SEQRES starting
    GLY-HIS-MET) would read as truncated and be capped with ACE, trading an invented tag for an invented cap.
"""
from pathlib import Path

from pdbfixer import PDBFixer
from pdbfixer.pdbfixer import proteinResidues

from src.utils import get_class_logger

logger = get_class_logger(__name__, log_to_file=False)  # also written to run.log (gmx_utils.attach_run_log)

# SEQADV conflict comments (columns 50-70) that mark a residue of the construct rather than of the protein.
# 'SEE REMARK 999' describes the difference in free text and is deliberately not matched: it is not machine
# readable, so those residues are left to PDBFixer and only reported.
TAG_CONFLICTS = ("EXPRESSION TAG", "CLONING ARTIFACT", "INITIATING METHIONINE", "LINKER")

CONSTRUCT_TAG = "NOTE: CONSTRUCT TAG NOT MODELLED"       # residues of the construct that were left out
CONSTRUCT_KEPT_TAG = "NOTE: CONSTRUCT RESIDUES KEPT"     # residues of the construct that are simulated


def tag_label(tag: dict) -> str:
    return f"{tag['chain']}:{tag['resname']}{tag['resnum']}{tag['icode']} ({tag['comment'].lower()})"


def find_construct_tags(pdb_file: str | Path) -> list[dict]:
    """SEQADV records whose conflict comment is one of TAG_CONFLICTS (PDB v3.3 columns, as in mutations.py)."""
    tags = []
    for line in Path(pdb_file).read_text().splitlines():
        if not line.startswith("SEQADV"):
            continue
        comment = line[49:70].strip().upper()
        if not any(conflict in comment for conflict in TAG_CONFLICTS):
            continue
        try:
            resnum = int(line[18:22])
        except ValueError:                              # a SEQADV without a residue number of its own
            continue
        tags.append({"chain": line[16].strip(), "resnum": resnum, "icode": line[22].strip(),
                     "resname": line[12:15].strip(), "comment": comment})
    return tags


def _seqres(lines: list[str]) -> dict[str, list[str]]:
    """{chain: residue names of the SEQRES records}."""
    sequences: dict[str, list[str]] = {}
    for line in lines:
        if line.startswith("SEQRES"):
            sequences.setdefault(line[11], []).extend(line[19:70].split())
    return sequences


def _reference_ranges(lines: list[str]) -> dict[str, tuple[int, int]]:
    """{chain: (first, last) residue number of the DBREF reference segment}. DBREF1/DBREF2 are not read."""
    ranges = {}
    for line in lines:
        if line.startswith("DBREF ") and line[12] not in ranges:
            try:
                ranges[line[12]] = (int(line[14:18]), int(line[20:24]))
            except ValueError:
                continue
    return ranges


def _observed(lines: list[str]) -> dict[str, set[tuple[int, str]]]:
    """{chain: (residue number, insertion code) of the residues that have coordinates}."""
    observed: dict[str, set[tuple[int, str]]] = {}
    for line in lines:
        if not line.startswith(("ATOM", "HETATM")):
            continue
        try:
            observed.setdefault(line[21], set()).add((int(line[22:26]), line[26].strip()))
        except ValueError:
            continue
    return observed


def _side(tag: dict, reference: tuple[int, int] | None, observed: set[tuple[int, str]]) -> str:
    """Where the tag sits on the chain: before it ('lead'), after it ('trail'), or inside it ('internal')."""
    if reference is not None:                           # outside the DBREF segment = outside the protein
        first, last = reference
        return "lead" if tag["resnum"] < first else "trail" if tag["resnum"] > last else "internal"
    if not observed:                                    # no DBREF (rare): fall back on the observed numbering
        return "internal"
    numbers = [resnum for resnum, _ in observed]
    return ("lead" if tag["resnum"] < min(numbers) else
            "trail" if tag["resnum"] > max(numbers) else "internal")


def _run_length(candidates: list[dict], sequence: list[str], observed: set[tuple[int, str]], from_end: bool) -> int:
    """
    Length of the run of tag residues to drop at one end of a chain: how many of candidates (ordered outwards
    to inwards) occupy the successive SEQRES positions from that end AND are missing from the structure. The
    run stops at the first residue that breaks either condition, so a resolved tag keeps everything inside it
    (a tag between two residues that are present is internal, whatever its comment says).
    """
    length = 0
    for index, tag in enumerate(candidates):
        if index >= len(sequence):
            break
        position = sequence[-1 - index] if from_end else sequence[index]
        if position != tag["resname"] or (tag["resnum"], tag["icode"]) in observed:
            break
        length = index + 1
    return length


def analyse_construct_tags(pdb_file: str | Path) -> dict[str, dict]:
    """
    Decides, per chain, how many SEQRES residues at each end are construct tags that must not be modelled.

    Returns {chain: {"lead": int, "trail": int, "dropped": [labels], "kept": [(label, reason)]}}, with an entry
    only for the chains that carry a tag. "dropped" are the residues of the lead/trail runs, "kept" the tag
    residues left to PDBFixer, each with the rule that spared it.
    """
    tags = find_construct_tags(pdb_file)
    if not tags:
        return {}
    lines = Path(pdb_file).read_text().splitlines()
    sequences, ranges, observed = _seqres(lines), _reference_ranges(lines), _observed(lines)

    result = {}
    for chain in sorted({tag["chain"] for tag in tags}):
        sequence = sequences.get(chain, [])
        seen = observed.get(chain, set())
        chain_tags = sorted((t for t in tags if t["chain"] == chain), key=lambda t: (t["resnum"], t["icode"]))
        sides = {id(tag): _side(tag, ranges.get(chain), seen) for tag in chain_tags}

        lead_candidates = [t for t in chain_tags if sides[id(t)] == "lead"]
        trail_candidates = [t for t in chain_tags if sides[id(t)] == "trail"][::-1]   # outermost first
        lead = _run_length(lead_candidates, sequence, seen, from_end=False)
        trail = _run_length(trail_candidates, sequence, seen, from_end=True)
        if lead + trail >= len(sequence):               # nothing of the protein would be left: trim nothing
            logger.warning(f"Chain {chain}: the SEQADV construct residues cover the whole SEQRES sequence of "
                           f"{pdb_file}, they are kept and modelled as deposited")
            lead = trail = 0

        # the dropped residues, in SEQRES order: the lead run from the start, the trail run back to front
        dropped_tags = lead_candidates[:lead] + trail_candidates[:trail][::-1]
        dropped = [tag_label(t) for t in dropped_tags]
        kept = []
        for tag in chain_tags:
            if tag_label(tag) in dropped:
                continue
            if (tag["resnum"], tag["icode"]) in seen:
                kept.append((tag_label(tag), "resolved in the structure"))
            elif sides[id(tag)] == "internal":
                kept.append((tag_label(tag), "inside the chain, not at an end"))
            else:
                # the run stopped before it: a resolved tag closer to the end, or a name that is not the one
                # the SEQRES sequence has at that position (a record that cannot be trusted to place the tag)
                kept.append((tag_label(tag), "not part of the unresolved run of construct residues at that end"))
        result[chain] = {"lead": lead, "trail": trail, "dropped": dropped, "kept": kept,
                         "names": [t["resname"] for t in dropped_tags]}
    return result


def trim_sequence(sequence: list[str], info: dict | None) -> list[str]:
    """The SEQRES sequence of a chain without its construct tags: the sequence of the protein that is simulated."""
    if not info:
        return sequence
    return sequence[info["lead"]:len(sequence) - info["trail"]]


def drop_tag_residues(fixer, tags: dict[str, dict]) -> list[str]:
    """
    Removes the construct tags from the residues PDBFixer is about to rebuild. Call directly after
    findMissingResidues() and before findMissingAtoms()/addMissingAtoms().

    findMissingResidues keys its result by (chain index, position in the chain at which to insert) and lists
    the names in SEQRES order, so the residues missing before the first observed one are the list at
    (index, 0) and those missing after the last one the list at (index, number of residues of the chain). The
    tag is the start of the first list and the end of the last one; the names are checked before anything is
    deleted, and a chain whose lists do not match is left untouched with a warning.

    Returns the labels of the residues that were not rebuilt.
    """
    dropped = []
    for chain in fixer.topology.chains():
        info = tags.get(chain.id)
        residues = list(chain.residues())
        # waters and other heterogens can carry the chain ID of a polymer chain: only the polymer is concerned
        if not info or not any(residue.name in proteinResidues for residue in residues):
            continue
        lead, trail, names, labels = info["lead"], info["trail"], info["names"], info["dropped"]
        for key, count, expected, end, done in (
                ((chain.index, 0), lead, names[:lead], "N", labels[:lead]),
                ((chain.index, len(residues)), trail, names[len(names) - trail:], "C", labels[len(labels) - trail:])):
            if not count:
                continue
            missing = fixer.missingResidues.get(key)
            found = None if missing is None else (missing[:count] if end == "N" else missing[len(missing) - count:])
            if found != expected:
                logger.warning(f"Chain {chain.id}: the {end}-terminal construct tag ({'-'.join(expected)}) is not "
                               f"at the end of the residues PDBFixer rebuilds ({missing}), it is left in place")
                continue
            if end == "N":
                del missing[:count]
            else:
                del missing[len(missing) - count:]
            if not missing:
                del fixer.missingResidues[key]
            dropped += done
    if dropped:
        logger.info(f"Construct tags not modelled (SEQADV {'/'.join(TAG_CONFLICTS)}): {', '.join(dropped)}")
    return dropped


def summarize_construct_tags(tags: dict[str, dict]) -> str:
    """Message appended to the prepare_pdb_file_ligand output: which construct residues were left out, and why."""
    dropped = [label for info in tags.values() for label in info["dropped"]]
    kept = [f"{label} ({reason})" for info in tags.values() for label, reason in info["kept"]]
    if not dropped and not kept:
        return ""
    message = ""
    if dropped:
        message += (f"\n{CONSTRUCT_TAG}: {len(dropped)} residue(s) of the expression construct (SEQADV records: "
                    f"expression tags, cloning artifacts, initiating methionines, linkers) are in the SEQRES "
                    f"sequence but have no coordinates, and were NOT rebuilt: {', '.join(dropped)}. "
                    f"They are not part of the protein, and modelling a disordered non-native tail would put "
                    f"invented coordinates and the formal charge of a terminus on it. The simulated chains "
                    f"therefore start and end at the native termini of the protein, which are left uncapped and "
                    f"charged by tleap. Say this in the final summary.")
    if kept:
        message += (f"\n{CONSTRUCT_KEPT_TAG}: {len(kept)} residue(s) of the expression construct are simulated as "
                    f"deposited: {', '.join(kept)}. A resolved residue was seen by the experiment and its "
                    f"coordinates are kept, and a residue inside the chain holds two parts of the construct "
                    f"together. Mention them in the final summary.")
    return message


def check_construct_tags(pdb_file: str | Path, workdir: str | Path | None = None) -> None:
    """
    Prints what this module does to one PDB file: the tags it finds, the residues it takes out of the
    rebuilding, the chain ends that come out of PDBFixer and whether they are capped. Nothing is written
    except {workdir}/{name}_tagcheck.pdb (the fixed structure, a temporary file of the check).

        python -m src.tools.tags 6QHP.pdb [workdir]

    Use it on a COPY of a structure, not inside a run directory: fix_pdb_file writes next to the input and
    would overwrite the files of a run.
    """
    # imported here: pdb_tools imports this module, so importing it at the top would be circular
    from src.tools.pdb_tools import find_truncated_termini, fix_pdb_file

    pdb_file = Path(pdb_file)
    workdir = Path(workdir) if workdir else pdb_file.parent
    print(f"\n{'=' * 70}\n{pdb_file}\n{'=' * 70}")

    tags = analyse_construct_tags(pdb_file)
    if not tags:
        print("No SEQADV construct record (expression tag, cloning artifact, initiating methionine, linker).")
    for chain, info in tags.items():
        print(f"chain {chain}: {info['lead']} residue(s) dropped at the N-end, {info['trail']} at the C-end")
        for label in info["dropped"]:
            print(f"  not modelled: {label}")
        for label, reason in info["kept"]:
            print(f"  kept        : {label} - {reason}")

    fixer = PDBFixer(filename=str(pdb_file))
    fixer.findMissingResidues()
    before = {key: list(names) for key, names in fixer.missingResidues.items()}
    drop_tag_residues(fixer, tags)
    print(f"\nmissing residues PDBFixer would rebuild: {before}")
    print(f"missing residues it rebuilds now       : {fixer.missingResidues}")

    fixed = workdir / f"{pdb_file.stem}_tagcheck.pdb"
    fix_pdb_file(str(pdb_file), str(fixed))
    chains: dict[str, list[tuple[str, str]]] = {}
    for line in fixed.read_text().splitlines():
        if line.startswith("ATOM"):
            residue = (line[22:27], line[17:20].strip())
            seen = chains.setdefault(line[21], [])
            if not seen or seen[-1][0] != residue[0]:
                seen.append(residue)
    resnames = {chain: [name for _, name in residues] for chain, residues in chains.items()}
    print()
    for chain, names in resnames.items():
        print(f"chain {chain}: {len(names)} residues, {'-'.join(names[:4])} ... {'-'.join(names[-4:])}")
    for chain, (cap_n, cap_c) in find_truncated_termini(str(pdb_file), resnames).items():
        print(f"chain {chain}: N-terminus {'ACE' if cap_n else 'uncapped (charged)'}, "
              f"C-terminus {'NME' if cap_c else 'uncapped (charged)'}")
    print(summarize_construct_tags(tags) or "\n(nothing to report)")


if __name__ == "__main__":
    import sys

    check_construct_tags(*sys.argv[1:3])
