"""
Geometric measurements on the production trajectory with MDAnalysis: distances (between atoms or group centers),
minimum distances between groups, angles and dihedrals.

The raw trajectory (md.xtc) is read with the run input file (md.tpr), as gmx distance / gmx gangle do: md_noPBC.xtc is
never needed. Periodic boundary conditions are handled explicitly:
- the molecules containing the selected atoms are made whole on every frame from the bonds of md.tpr (on-the-fly unwrap),
  so that group centers are correct even if a molecule is split across the box;
- every distance, angle and dihedral uses minimum-image vectors (box of each frame).
If md.tpr cannot be read, md.gro is used as topology (no bonds): each group is then made whole around its first atom
(minimum image), which is correct as long as the group is smaller than half the box.
"""
import re
import traceback
import warnings
from pathlib import Path

import numpy as np

from src.tools.replicas import replica_dirs, replica_name
from src.utils import get_class_logger

logger = get_class_logger(__name__, log_to_file=False)  # also written to run.log (gmx_utils.attach_run_log)

KINDS = {"distance": 2, "min_distance": 2, "angle": 3, "dihedral": 4}
UNITS = {"distance": "Å", "min_distance": "Å", "angle": "deg", "dihedral": "deg"}
MAX_PAIRS_MIN_DISTANCE = 20_000_000  # atom pairs per frame for min_distance (protein vs whole solvent is refused)
MAX_MEASUREMENTS = 20


class GeometryInputError(ValueError):
    """Invalid measurement definition or selection: returned to the LLM as an explanation, not a traceback."""


# ---------------------------------------------------------------------------------------------------------------------
# input validation and selections
# ---------------------------------------------------------------------------------------------------------------------

def _safe_label(label: str, i: int) -> str:
    label = re.sub(r"[^A-Za-z0-9_.+-]+", "_", str(label or "").strip()).strip("_")
    return label or f"measurement_{i + 1}"


def _parse_measurements(measurements) -> list[dict]:
    if isinstance(measurements, dict):
        measurements = [measurements]
    if not isinstance(measurements, list) or not measurements:
        raise GeometryInputError("measurements must be a non-empty list of {label, kind, selections} objects.")
    if len(measurements) > MAX_MEASUREMENTS:
        raise GeometryInputError(f"At most {MAX_MEASUREMENTS} measurements per call (got {len(measurements)}).")

    parsed, labels = [], set()
    for i, m in enumerate(measurements):
        if not isinstance(m, dict):
            raise GeometryInputError(f"Measurement {i + 1} is not an object: {m!r}")
        kind = str(m.get("kind", "")).strip().lower()
        if kind not in KINDS:
            raise GeometryInputError(f"Measurement {i + 1}: kind must be one of {sorted(KINDS)}, got {m.get('kind')!r}.")
        selections = m.get("selections")
        if isinstance(selections, str):
            selections = [selections]
        if not isinstance(selections, list) or len(selections) != KINDS[kind] or not all(isinstance(s, str) and s.strip() for s in selections):
            raise GeometryInputError(f"Measurement {i + 1} ({kind}): selections must be a list of exactly {KINDS[kind]} non-empty "
                                     f"MDAnalysis selection strings, in order, got {selections!r}.")
        center = str(m.get("center", "mass")).strip().lower()
        if center not in ("mass", "geometry"):
            raise GeometryInputError(f"Measurement {i + 1}: center must be 'mass' or 'geometry', got {m.get('center')!r}.")
        label = _safe_label(m.get("label"), i)
        if label in labels:
            label = f"{label}_{i + 1}"
        labels.add(label)
        parsed.append({"label": label, "kind": kind, "selections": [s.strip() for s in selections], "center": center})
    return parsed


def _selection_hint(u, selection: str) -> str:
    """Help for a selection that matched no atom: residues around the requested residue numbers, non-protein residue names."""
    hints = []
    for resid in sorted({int(x) for x in re.findall(r"\bresi[dx]\s+(\d+)", selection)})[:3]:
        near = u.residues[(u.residues.resids >= resid - 3) & (u.residues.resids <= resid + 3)]
        if len(near):
            hints.append(f"residues {resid - 3}-{resid + 3} in the topology: " + ", ".join(_res(r.resname, r.resid) for r in near))
        exact = u.residues[u.residues.resids == resid]
        for r in exact[:1]:
            hints.append(f"atom names of {_res(r.resname, r.resid)}: {' '.join(r.atoms.names)}")
    other = u.select_atoms("not protein and not resname SOL WAT HOH TIP3 NA CL Na+ Cl- K K+ NA+ CL- ACE NME")
    if len(other):
        names = sorted(set(other.residues.resnames))[:15]
        hints.append(f"non-protein residue names: {', '.join(names)}")
    protein = u.select_atoms("protein or resname ACE NME").residues
    if len(protein):
        hints.append(f"protein residue numbers in the topology run from {protein.resids.min()} to {protein.resids.max()} "
                     "(renumbered from 1 by tleap, ACE/NME caps included: they can differ from the PDB numbering)")
    return "; ".join(hints)


def _res(resname: str, resid: int) -> str:
    """THR70, or 745_246 when the residue name ends with a digit (numeric ligand names)."""
    return f"{resname}_{resid}" if resname[-1:].isdigit() else f"{resname}{resid}"


def _describe(ag) -> str:
    if len(ag) <= 4:
        return ", ".join(f"{_res(a.resname, a.resid)}:{a.name} (atom {a.index + 1})" for a in ag)
    res = ag.residues
    span = _res(res[0].resname, res[0].resid) + (f" ... {_res(res[-1].resname, res[-1].resid)}" if len(res) > 1 else "")
    return f"{len(ag)} atoms in {len(res)} residue(s) ({span})"


def _select(u, selection: str, label: str):
    try:
        ag = u.select_atoms(selection)
    except Exception as e:
        raise GeometryInputError(f"{label}: invalid selection {selection!r} ({type(e).__name__}: {e}). Use the MDAnalysis selection "
                                 "language, e.g. 'resname LIG', 'resid 70 and name OD1 OD2', 'protein and name CA'.")
    if len(ag) == 0:
        raise GeometryInputError(f"{label}: selection {selection!r} matched no atom. {_selection_hint(u, selection)}")
    return ag


# ---------------------------------------------------------------------------------------------------------------------
# computation
# ---------------------------------------------------------------------------------------------------------------------

def _load_production(run_dir: Path):
    """md.tpr + md.xtc (bonds available) or, if md.tpr cannot be read, md.gro + md.xtc (no bonds)."""
    import MDAnalysis as mda  # imported here: slow import, only needed when the tool is called

    xtc = run_dir / "md.xtc"
    if not xtc.exists():
        raise GeometryInputError(f"{xtc} not found: run gromacs_production first, or measure a single structure with the structure "
                                 "argument (e.g. em.gro, nvt.gro).")
    tpr_error = None
    if (run_dir / "md.tpr").exists():
        try:
            u = mda.Universe(str(run_dir / "md.tpr"), str(xtc))
            return u, "md.tpr + md.xtc", True, True
        except Exception as e:
            tpr_error = f"{type(e).__name__}: {e}"
            logger.warning(f"MDAnalysis could not read {run_dir / 'md.tpr'} ({tpr_error}), falling back to md.gro.")
    for top in ("md.gro", "em.gro"):
        if (run_dir / top).exists():
            u = mda.Universe(str(run_dir / top), str(xtc))
            return u, f"{top} + md.xtc (md.tpr not readable: {tpr_error or 'missing'})", False, True
    raise GeometryInputError(f"No readable topology in {run_dir} (md.tpr: {tpr_error or 'missing'}; md.gro/em.gro missing).")


def _resolve_in_sandbox(sandbox_dir: Path, name: str, what: str) -> Path:
    path = Path(str(name).strip())
    path = (path if path.is_absolute() else sandbox_dir / path).resolve()
    if sandbox_dir.resolve() not in (path, *path.parents):
        raise GeometryInputError(f"{what} {name!r} is outside the sandbox directory {sandbox_dir}.")
    if not path.is_file():
        raise GeometryInputError(f"{what} {path} not found.")
    return path


def _load_structure(sandbox_dir: Path, structure: str, trajectory: str | None):
    """
    A structure file (.gro, .pdb, .tpr, ...) of the sandbox, optionally with a trajectory (e.g. nvt.xtc).
    For a .gro, the .tpr with the same name (em.gro -> em.tpr, nvt.gro -> nvt.tpr) provides the bonds if it has the same atoms.
    Periodic boundaries are used for trajectories and for solvated .gro/.tpr structures (simulation box), not for a .pdb
    alone (no box, or a crystal cell whose periodic images are not simulated) nor for an unsolvated structure (box not
    yet meaningful, e.g. complex.gro before solvation).
    """
    import MDAnalysis as mda

    top = _resolve_in_sandbox(sandbox_dir, structure, "structure")
    coords = [str(_resolve_in_sandbox(sandbox_dir, trajectory, "trajectory"))] if trajectory else []
    rel = lambda f: str(Path(f).relative_to(sandbox_dir.resolve())) if sandbox_dir.resolve() in Path(f).parents else str(f)  # noqa: E731
    source = rel(top) + (f" + {rel(coords[0])}" if coords else "")

    u, has_bonds = None, False
    if top.suffix.lower() == ".gro" and top.with_suffix(".tpr").exists():
        try:
            u_tpr = mda.Universe(str(top.with_suffix(".tpr")), str(top), *coords)
            if hasattr(u_tpr, "bonds") and len(u_tpr.bonds):
                u, has_bonds = u_tpr, True
                source = f"{rel(top.with_suffix('.tpr'))} (bonds) + {source}"
        except Exception as e:  # different atoms or unreadable tpr: the .gro alone is used
            logger.info(f"{top.with_suffix('.tpr')} not used as topology for {top.name}: {type(e).__name__}: {e}")
    if u is None:
        try:
            u = mda.Universe(str(top), *coords)
        except Exception as e:
            raise GeometryInputError(f"MDAnalysis could not read {source}: {type(e).__name__}: {e}")
        has_bonds = top.suffix.lower() == ".tpr" or (hasattr(u, "bonds") and len(u.bonds) > 0 and top.suffix.lower() != ".pdb")

    dims = u.trajectory.ts.dimensions
    box_ok = dims is not None and np.all(np.asarray(dims[:3]) > 10.0)
    solvated = len(u.select_atoms("resname SOL WAT HOH TIP3 TIP4 SPC")) > 0
    use_pbc = box_ok and (bool(coords) or (top.suffix.lower() in (".gro", ".tpr") and solvated))
    return u, source, has_bonds, use_pbc


def _whole_around_first_atom(positions: np.ndarray, box) -> np.ndarray:
    """Group made whole by minimum image around its first atom (fallback when no bonds are available)."""
    from MDAnalysis.lib.distances import minimize_vectors
    if len(positions) == 1:
        return positions
    return positions[0] + minimize_vectors(positions - positions[0], box)


def _center(ag, center: str, box, has_bonds: bool) -> np.ndarray:
    if len(ag) == 1:
        return ag.positions[0]
    if has_bonds or box is None:  # molecules already whole (unwrap transformation), or no periodic boundaries
        pos = ag.positions
    else:
        pos = _whole_around_first_atom(ag.positions, box)
    if center == "mass":
        return np.average(pos, axis=0, weights=ag.masses)
    return pos.mean(axis=0)


def _compute(loaded, measurements: list[dict], begin_ns, end_ns, step: int) -> dict:
    from MDAnalysis import transformations
    from MDAnalysis.lib.distances import calc_angles, calc_bonds, calc_dihedrals, distance_array

    u, source, has_bonds, use_pbc = loaded

    groups, resolved, sizes = [], [], []
    for m in measurements:
        ags = [_select(u, s, f"{m['label']} selection {j + 1}") for j, s in enumerate(m["selections"])]
        if m["kind"] == "min_distance" and len(ags[0]) * len(ags[1]) > MAX_PAIRS_MIN_DISTANCE:
            raise GeometryInputError(f"{m['label']}: min_distance between {len(ags[0])} and {len(ags[1])} atoms is too expensive; "
                                     "restrict the selections (e.g. 'around 10 resname LIG' or one residue).")
        groups.append(ags)
        resolved.append([_describe(ag) for ag in ags])
        sizes.append([len(ag) for ag in ags])

    if not use_pbc:
        pbc = "none (no simulation box: plain coordinates)"
    elif has_bonds:
        # make whole only the molecules (fragments) containing selected atoms: cheap, and group centers are correct
        selected = sum((ag for ags in groups for ag in ags), u.atoms[[]])
        fragments = selected.fragments
        if fragments:
            whole = sum(fragments[1:], fragments[0])
            u.trajectory.add_transformations(transformations.unwrap(whole))
        pbc = "molecules made whole from the topology bonds (unwrap) + minimum-image vectors"
    else:
        pbc = "groups made whole around their first atom (no bonds) + minimum-image vectors"

    if len(u.trajectory) == 1:  # single structure: begin_ns, end_ns and step do not apply
        frames = u.trajectory[:]
    else:
        dt_ps = u.trajectory.dt
        start = 0 if begin_ns is None else max(0, int(np.ceil(float(begin_ns) * 1000 / dt_ps - 1e-6)))
        stop = None if end_ns is None else int(np.floor(float(end_ns) * 1000 / dt_ps + 1e-6)) + 1
        frames = u.trajectory[start:stop:max(1, int(step))]
    times, values, max_box_ratio = [], [[] for _ in measurements], 0.0
    for ts in frames:
        box = ts.dimensions if use_pbc else None
        times.append(ts.time / 1000.0)
        for k, (m, ags) in enumerate(zip(measurements, groups)):
            if m["kind"] == "min_distance":
                d = distance_array(ags[0].positions, ags[1].positions, box=box).min()
                values[k].append(float(d))
                continue
            pts = [_center(ag, m["center"], box, has_bonds)[None, :] for ag in ags]
            if m["kind"] == "distance":
                d = float(calc_bonds(pts[0], pts[1], box=box)[0])
                if box is not None:
                    max_box_ratio = max(max_box_ratio, d / float(min(box[:3])))
                values[k].append(d)
            elif m["kind"] == "angle":
                values[k].append(float(np.degrees(calc_angles(pts[0], pts[1], pts[2], box=box)[0])))
            else:
                values[k].append(float(np.degrees(calc_dihedrals(pts[0], pts[1], pts[2], pts[3], box=box)[0])))

    if not times:
        raise GeometryInputError(f"No frame between begin_ns={begin_ns} and end_ns={end_ns} "
                                 f"(trajectory: 0 to {u.trajectory[-1].time / 1000:.3f} ns, {len(u.trajectory)} frames).")
    return {"source": source, "pbc": pbc, "times": np.array(times), "values": [np.array(v) for v in values],
            "resolved": resolved, "sizes": sizes, "max_box_ratio": max_box_ratio}


# ---------------------------------------------------------------------------------------------------------------------
# statistics and output
# ---------------------------------------------------------------------------------------------------------------------

def _circ_mean_std(deg: np.ndarray) -> tuple[float, float]:
    rad = np.radians(deg)
    s, c = np.sin(rad).mean(), np.cos(rad).mean()
    r = min(1.0, float(np.hypot(s, c)))
    std = float(np.degrees(np.sqrt(-2 * np.log(r)))) if r > 1e-12 else float("inf")
    return float(np.degrees(np.arctan2(s, c))), std


def _stats(kind: str, v: np.ndarray, threshold) -> dict:
    half = len(v) // 2
    if kind == "dihedral":
        mean, std = _circ_mean_std(v)
        first, _ = _circ_mean_std(v[:half]) if half else (mean, 0)
        second, _ = _circ_mean_std(v[half:])
        wrapped = np.mod(v, 360.0)  # rotamer wells: g+ (60 ± 60), trans (180 ± 60), g- (300 = -60 ± 60)
        pops = {"g+ (60)": float(np.mean(wrapped < 120)), "trans (180)": float(np.mean((wrapped >= 120) & (wrapped < 240))),
                "g- (-60)": float(np.mean(wrapped >= 240))}
        return {"mean": mean, "std": std, "first_half": first, "second_half": second, "populations": pops, "n": len(v)}
    st = {"mean": float(v.mean()), "std": float(v.std()), "min": float(v.min()), "max": float(v.max()),
          "first_half": float(v[:half].mean()) if half else float(v.mean()), "second_half": float(v[half:].mean()), "n": len(v)}
    if threshold is not None and kind in ("distance", "min_distance"):
        st["fraction_below_threshold"] = float(np.mean(v < float(threshold)))
    return st


def _write_xvg(path: Path, m: dict, times: np.ndarray, values: np.ndarray, resolved: list[str]) -> None:
    lines = [f"# {m['kind']} computed with MDAnalysis (measure_geometry), selections in order:"]
    lines += [f"#   {j + 1}: {s}  ->  {r}" for j, (s, r) in enumerate(zip(m["selections"], resolved))]
    lines += [f'@    title "{m["label"]}"', '@    xaxis  label "Time (ns)"', f'@    yaxis  label "{m["kind"]} ({UNITS[m["kind"]]})"',
              "@TYPE xy"]
    lines += [f"{t:12.4f} {x:12.4f}" for t, x in zip(times, values)]
    path.write_text("\n".join(lines) + "\n")


def _fmt_stats(kind: str, st: dict) -> str:
    unit = UNITS[kind]
    if kind == "dihedral":
        pops = ", ".join(f"{k} {100 * p:.0f}%" for k, p in st["populations"].items())
        return (f"circular mean {st['mean']:.1f} ± {st['std']:.1f} {unit}; first half {st['first_half']:.1f}, "
                f"second half {st['second_half']:.1f}; populations: {pops} ({st['n']} frames)")
    text = (f"mean {st['mean']:.2f} ± {st['std']:.2f} {unit} (min {st['min']:.2f}, max {st['max']:.2f}); "
            f"first half {st['first_half']:.2f}, second half {st['second_half']:.2f}")
    if "fraction_below_threshold" in st:
        text += f"; below threshold: {100 * st['fraction_below_threshold']:.0f}% of frames"
    return text + f" ({st['n']} frames)"


def measure_geometry(sandbox_dir: str, measurements, begin_ns=None, end_ns=None, step: int = 1, threshold=None,
                     n_replicas: int = 1, structure: str | None = None, trajectory: str | None = None) -> str:
    """
    Computes distances, minimum distances, angles and dihedrals and returns a compact summary (statistics, resolved
    atoms, PBC handling).
    - Default: production trajectory of each replica (md.tpr + md.xtc, see the module docstring for the PBC handling),
      one geometry_<label>.xvg per measurement in each replica folder.
    - structure (optionally with trajectory): a single structure file of the sandbox (e.g. em.gro, nvt.gro,
      {pdb_id}_tleap.pdb) or a trajectory on that structure (e.g. nvt.gro + nvt.xtc), e.g. to debug a failed step;
      the .xvg files (trajectory only) are written next to the trajectory as geometry_<trajectory name>_<label>.xvg.
    """
    try:
        parsed = _parse_measurements(measurements)
        begin_ns = None if begin_ns in (None, "") else float(begin_ns)
        end_ns = None if end_ns in (None, "") else float(end_ns)
        threshold = None if threshold in (None, "") else float(threshold)
        step = max(1, int(step or 1))
    except GeometryInputError as e:
        return f"measure_geometry failed: {e}"
    except (TypeError, ValueError) as e:
        return f"measure_geometry failed: begin_ns, end_ns, threshold and step must be numbers ({e})."

    sandbox = Path(sandbox_dir)
    structure = str(structure).strip() if structure not in (None, "") else None
    trajectory = str(trajectory).strip() if trajectory not in (None, "") else None
    if trajectory and not structure:
        return ("measure_geometry failed: a trajectory needs its structure file (e.g. structure 'nvt.gro' or 'nvt.tpr' with "
                "trajectory 'nvt.xtc'); without both, the production trajectory (md.tpr + md.xtc) is used.")
    if structure:
        jobs = [(Path(structure).name, lambda: _load_structure(sandbox, structure, trajectory))]
    else:
        jobs = [(replica_name(d, sandbox), lambda d=d: _load_production(d)) for d in replica_dirs(sandbox, n_replicas)]

    per_replica = []
    for name, load in jobs:
        try:
            with warnings.catch_warnings():  # e.g. missing time/dt of single structures: not relevant here
                warnings.simplefilter("ignore")
                res = _compute(load(), parsed, begin_ns, end_ns, step)
        except GeometryInputError as e:
            return f"measure_geometry failed ({name}): {e}"
        except Exception as e:
            logger.error(f"measure_geometry failed ({name}): {type(e).__name__}: {e}\n{traceback.format_exc()}")
            return f"measure_geometry failed ({name}) with an unexpected error: {type(e).__name__}: {e}"
        if structure:
            traj_path = _resolve_in_sandbox(sandbox, trajectory, "trajectory") if trajectory else None
            res["xvg"] = (lambda label, t=traj_path: t.parent / f"geometry_{t.stem}_{label}.xvg") if traj_path else None
        else:
            run_dir = sandbox if name == "single run" else sandbox / name
            res["xvg"] = lambda label, d=run_dir: d / f"geometry_{label}.xvg"
        res["name"] = name
        per_replica.append(res)

    first = per_replica[0]
    single_frame = len(first["times"]) == 1
    out = [f"Geometry measurements (MDAnalysis) on {first['source']}; PBC: {first['pbc']}."]
    out.append("Single structure (one frame). Distances in Å, angles in degrees." if single_frame else
               f"Frames: {first['times'][0]:.3f} to {first['times'][-1]:.3f} ns, every {step} frame(s). Distances in Å, angles in degrees.")
    if threshold is not None:
        out.append(f"Threshold for distances: {threshold} Å.")
    if any(r["source"] != first["source"] for r in per_replica[1:]):
        out.append("Topologies differ between replicas: " + "; ".join(f"{r['name']}: {r['source']}" for r in per_replica))

    for k, m in enumerate(parsed):
        groups_used = m["kind"] != "min_distance" and any(n > 1 for n in first["sizes"][k])
        out.append(f"\n[{m['label']}] {m['kind']}" + (f" (center of {m['center']} of each selection)" if groups_used else ""))
        for j, (sel, desc) in enumerate(zip(m["selections"], first["resolved"][k])):
            out.append(f"  {j + 1}. {sel!r} -> {desc}")
        if m["kind"] in ("angle", "dihedral") and groups_used:
            out.append("  note: some selections contain several atoms, their centers are used as the angle vertices.")
        means = []
        for r in per_replica:
            v = r["values"][k]
            if len(v) == 1:
                below = (" (below threshold)" if v[0] < threshold else " (above threshold)") \
                    if threshold is not None and m["kind"] in ("distance", "min_distance") else ""
                out.append(f"  {r['name']}: {v[0]:.2f} {UNITS[m['kind']]}{below}")
                means.append(float(v[0]))
                continue
            st = _stats(m["kind"], v, threshold)
            means.append(st["mean"])
            xvg = r["xvg"](m["label"]) if r["xvg"] else None
            if xvg:
                _write_xvg(xvg, m, r["times"], v, r["resolved"][k])
            out.append(f"  {r['name']}: {_fmt_stats(m['kind'], st)}" + (f" -> {xvg}" if xvg else ""))
        if len(per_replica) > 1:
            if m["kind"] == "dihedral":
                mm, spread = _circ_mean_std(np.array(means))
            else:
                mm, spread = float(np.mean(means)), float(np.std(means, ddof=1))
            out.append(f"  across replicas: mean {mm:.2f} {UNITS[m['kind']]}, spread of the replica means {spread:.2f}")
    if max(r["max_box_ratio"] for r in per_replica) > 0.45:
        out.append("\nWARNING: some distances exceed 45% of the box length: minimum-image distances are only meaningful below half "
                   "the box (e.g. a ligand that left the binding site may be measured to a periodic image).")

    text = "\n".join(out)
    logger.info(f"measure_geometry: {len(parsed)} measurement(s) on {len(per_replica)} run(s) ({first['source']}).")
    return text
