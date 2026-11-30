"""
Quantitative convergence checks of the production run.

The checks are indications for the user and the agent, not failures of the run: when some criteria are not met, the
agent reports which ones and may suggest extending the production run (the user decides).

RMSD, RMSF, radius of gyration and hydrogen-bond plots are stability indicators: they do not establish convergence.
The checks below quantify (i) whether the observables have settled and stopped drifting, (ii) whether the
fluctuations and the explored conformations are still changing, and (iii) for a protein-ligand complex, whether
the ligand stays in its pocket. The first half of the production run is treated as equilibration; pymbar is used
to confirm that each observable settles before the halfway point. Agreement between independent replicas
(compare_replicas) is the strongest evidence of convergence that this pipeline can provide.
"""
import contextlib
import io
import json
import math
from pathlib import Path

import numpy as np

from src import constants
from src.tools.gmx_utils import read_xvg_ns, run_gmx
from src.utils import get_class_logger

logger = get_class_logger(__name__, log_to_file=False)  # also written to run.log (gmx_utils.attach_run_log)

_trapezoid = getattr(np, "trapezoid", None) or np.trapz

# observables whose time series are checked, and the file/column they are read from
OBSERVABLES = {
    "backbone_rmsd": ("Backbone RMSD (to start of production)", "nm", "rmsd.xvg"),
    "radius_of_gyration": ("Radius of gyration", "nm", "gyrate.xvg"),
    "ligand_rmsd": ("Ligand RMSD (fitted on pocket backbone)", "nm", "conv_ligand_rmsd.xvg"),
    "ligand_pocket_distance": ("Ligand-pocket COM distance", "nm", "conv_ligand_pocket_dist.xvg"),
}
# reported to the user but not convergence criteria: a ligand may legitimately leave the docked pose for another pose,
# or stay flexible in the pocket, without the run being unconverged
INFORMATIVE_OBSERVABLES = {"ligand_rmsd", "ligand_pocket_distance"}


def _timeseries():
    """pymbar.timeseries, imported quietly (pymbar prints a banner when JAX is not installed)."""
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            from pymbar import timeseries
    except ImportError as e:
        raise RuntimeError("pymbar (>= 4) is required for the convergence checks: conda install -c conda-forge pymbar") from e
    return timeseries


# -------------- Statistics --------------

def correlated_statistics(values: np.ndarray, n_blocks: int = constants.CONV_N_BLOCKS) -> dict:
    """
    Mean, standard deviation and standard error of the mean of a correlated time series. The SEM uses the effective
    number of independent samples N_eff = N / g, where g is the statistical inefficiency (pymbar), instead of N.
    Block means (consecutive blocks) show whether the average is still changing.
    """
    values = np.asarray(values, dtype=float)
    n = len(values)
    mean = float(np.mean(values))
    sd = float(np.std(values, ddof=1)) if n > 1 else 0.0
    g = float(_timeseries().statistical_inefficiency(values)) if sd > 0 and n > 2 else 1.0
    n_eff = n / g
    blocks = [b for b in np.array_split(values, n_blocks) if len(b)] if n >= n_blocks else [values]
    block_means = [float(np.mean(b)) for b in blocks]
    block_sem = float(np.std(block_means, ddof=1) / math.sqrt(len(block_means))) if len(block_means) > 1 else float("nan")
    return {
        "n": n, "mean": mean, "sd": sd, "statistical_inefficiency": g, "n_eff": n_eff,
        "sem": sd / math.sqrt(n_eff) if n_eff > 0 else float("nan"),
        "sem_assuming_independent_frames": sd / math.sqrt(n) if n > 0 else float("nan"),
        "block_means": block_means, "block_sem": block_sem,
    }


def series_check(label: str, unit: str, time_ns: np.ndarray, values: np.ndarray, half_ns: float,
                 abs_tol: float | None = None, informative: bool = False) -> dict:
    """
    Settling time (pymbar.timeseries.detect_equilibration over the whole production run), then over the second
    half: mean, SEM from N_eff, block averages and linear drift. Passes if N_eff >= CONV_MIN_EFFECTIVE_SAMPLES and the
    drift over the second half is <= CONV_MAX_DRIFT_SD standard deviations OR <= abs_tol (some drift is normal: a
    physically negligible trend should not fail a very rigid system whose fluctuations are tiny), and if the observable
    settles before the halfway point (a later settling time is tolerated when it only reflects such a negligible drift).
    informative=True: reported but not a convergence criterion (required = False).
    """
    values = np.asarray(values, dtype=float)
    if len(values) < constants.CONV_MIN_FRAMES:
        return {"label": label, "passed": informative, "required": not informative,
                "detail": f"{label}: only {len(values)} frames, too few to assess convergence"}

    if np.std(values) > 0:
        t0, _, _ = _timeseries().detect_equilibration(values)
    else:
        t0 = 0
    settle_ns = float(time_ns[int(t0)])
    settled = settle_ns <= half_ns + 1e-9

    mask = time_ns >= half_ns
    window_t, window = time_ns[mask], values[mask]
    stats = correlated_statistics(window)
    drift = float(np.polyfit(window_t, window, 1)[0] * (window_t[-1] - window_t[0])) if len(window) > 1 else 0.0
    drift_sd = abs(drift) / stats["sd"] if stats["sd"] > 0 else 0.0
    negligible = abs_tol is not None and abs(drift) <= abs_tol

    reasons = []
    if not settled and not negligible:
        reasons.append(f"settles only at {settle_ns:.2f} ns, after the halfway point")
    if stats["n_eff"] < constants.CONV_MIN_EFFECTIVE_SAMPLES:
        reasons.append(f"only {stats['n_eff']:.1f} independent samples in the second half (< {constants.CONV_MIN_EFFECTIVE_SAMPLES})")
    if drift_sd > constants.CONV_MAX_DRIFT_SD and not negligible:
        reasons.append(f"still drifting ({drift_sd:.1f} SD over the second half)")
    ok = not reasons

    tolerance = f" or |drift| <= {abs_tol} {unit}" if abs_tol is not None else ""
    blocks = ", ".join(f"{b:.3f}" for b in stats["block_means"])
    detail = (f"{label}: settles at {settle_ns:.2f} ns (halfway point {half_ns:.2f} ns); second half {stats['mean']:.3f} ± {stats['sem']:.3f} {unit} "
              f"(SEM with N_eff = {stats['n_eff']:.0f}, SD {stats['sd']:.3f}), block means [{blocks}], drift {drift:+.3f} {unit} ({drift_sd:.1f} SD; "
              f"criterion <= {constants.CONV_MAX_DRIFT_SD} SD{tolerance}): ")
    if informative:
        detail += ("informative only, not a convergence criterion: "
                   + ("stable over the second half" if ok else "still changing (" + "; ".join(reasons) + ")"))
    else:
        detail += ("criterion met" + (" (negligible drift)" if negligible and (drift_sd > constants.CONV_MAX_DRIFT_SD or not settled) else "")
                   if ok else "criterion not met: " + "; ".join(reasons))
    # settling time used downstream (MMPBSA start): a late settling time caused by a negligible drift is not meaningful
    effective_settle_ns = settle_ns if settled or not negligible else half_ns
    return {"label": label, "unit": unit, "passed": ok or informative, "required": not informative, "stable": ok,
            "settle_ns": settle_ns, "effective_settle_ns": effective_settle_ns, "settled_before_half": settled,
            "drift": drift, "drift_sd": drift_sd, "drift_abs_tolerance": abs_tol, **stats, "detail": detail}


def cosine_content(projection: np.ndarray, time: np.ndarray, pc_index: int) -> float:
    """Cosine content of the projection on principal component pc_index (1-based) (Hess, Phys. Rev. E 2002)."""
    t = time - time[0]
    T = t[-1]
    p = projection - np.mean(projection)
    denominator = _trapezoid(p ** 2, t)
    if T <= 0 or denominator <= 0:
        return float("nan")
    return float((2.0 / T) * _trapezoid(np.cos(pc_index * np.pi * t / T) * p, t) ** 2 / denominator)


def _fit_to_mean(coords: np.ndarray, n_iter: int = 3) -> np.ndarray:
    """Least-squares superposition (Kabsch) of every frame on the iteratively refined mean structure. coords: frames x atoms x 3."""
    coords = coords - coords.mean(axis=1, keepdims=True)
    reference = coords[0]
    for _ in range(n_iter):
        h = np.einsum("fai,aj->fij", coords, reference)
        u, _, vt = np.linalg.svd(h)
        d = np.sign(np.linalg.det(np.einsum("fij,fjk->fik", u, vt)))
        u[:, :, -1] *= d[:, None]
        rotations = np.einsum("fij,fjk->fik", u, vt)
        coords = np.einsum("fai,fij->faj", coords, rotations)
        reference = coords.mean(axis=0)
    return coords


def gelman_rubin(chains: list[np.ndarray]) -> float:
    """Potential scale reduction factor R-hat between replicas (chains truncated to the shortest one)."""
    n = min(len(c) for c in chains)
    data = np.array([np.asarray(c[:n], dtype=float) for c in chains])
    within = float(np.mean(np.var(data, axis=1, ddof=1)))
    between = float(n * np.var(data.mean(axis=1), ddof=1))
    if within <= 0:
        return float("nan")
    return float(math.sqrt(((n - 1) / n * within + between / n) / within))


# -------------- Individual checks --------------

def _gmx_or_raise(run_dir: Path, args: list[str], log: Path, stdin: str | None = None, output: str | None = None) -> None:
    rc = run_gmx(run_dir, args, log, stdin=stdin)
    if rc != 0 or (output and not (run_dir / output).exists()):
        raise RuntimeError(f"'gmx {args[0]}' failed (return code {rc}), see {log.name}")


def _rmsf_quarters(run_dir: Path, log: Path, traj: dict) -> dict:
    """C-alpha RMSF over the third and the fourth quarter of the production run (the first half is equilibration)."""
    half_ps, q3_ps, end_ps = traj["half_ns"] * 1000, traj["q3_ns"] * 1000, traj["end_ns"] * 1000
    windows = {"conv_rmsf_q3.xvg": (half_ps, q3_ps), "conv_rmsf_q4.xvg": (q3_ps, end_ps), "conv_rmsf_second_half.xvg": (half_ps, end_ps)}
    for out, (b, e) in windows.items():
        _gmx_or_raise(run_dir, ["rmsf", "-s", "md.tpr", "-f", "md_noPBC.xtc", "-b", f"{b:.3f}", "-e", f"{e:.3f}", "-o", out, "-res"],
                      log, stdin="C-alpha\n", output=out)
    _, q3 = read_xvg_ns(run_dir / "conv_rmsf_q3.xvg")
    _, q4 = read_xvg_ns(run_dir / "conv_rmsf_q4.xvg")
    q3, q4 = q3[:, 0], q4[:, 0]
    r = float(np.corrcoef(q3, q4)[0, 1])
    mad = float(np.mean(np.abs(q3 - q4)))
    reasons = []
    if not r >= constants.RMSF_MIN_CORRELATION:
        reasons.append(f"correlation {r:.2f} < {constants.RMSF_MIN_CORRELATION}")
    if mad > constants.RMSF_MAX_MEAN_ABS_DIFF_NM:
        reasons.append(f"mean difference {mad:.3f} nm > {constants.RMSF_MAX_MEAN_ABS_DIFF_NM}")
    passed = not reasons
    detail = (f"C-alpha RMSF, third vs fourth quarter: Pearson r = {r:.2f}, mean |difference| = {mad:.3f} nm per residue "
              f"(mean RMSF {np.mean(q3):.3f} vs {np.mean(q4):.3f} nm): " + ("criterion met" if passed else "criterion not met: " + "; ".join(reasons)))
    return {"passed": passed, "pearson_r": r, "mean_abs_diff_nm": mad, "detail": detail}


def _cosine_content_check(run_dir: Path, log: Path, traj: dict) -> dict:
    """PCA of the C-alpha coordinates over the second half and cosine content of the first principal components."""
    out = "conv_ca_coords.xvg"
    _gmx_or_raise(run_dir, ["traj", "-s", "md.tpr", "-f", "md_noPBC.xtc", "-b", f"{traj['half_ns'] * 1000:.3f}", "-ox", out, "-fp"],
                  log, stdin="C-alpha\n", output=out)
    time, data = read_xvg_ns(run_dir / out)
    (run_dir / out).unlink()  # large and not needed afterwards
    if len(time) < constants.CONV_MIN_FRAMES:
        return {"passed": False, "detail": f"Cosine content: only {len(time)} frames in the second half, too few for PCA"}
    coords = _fit_to_mean(data.reshape(len(time), -1, 3))
    flat = coords.reshape(len(time), -1)
    flat = flat - flat.mean(axis=0)
    u, s, _ = np.linalg.svd(flat, full_matrices=False)
    n_pcs = min(constants.COSINE_CONTENT_N_PCS, len(s))
    variance = s ** 2 / np.sum(s ** 2)
    contents = [cosine_content(u[:, k] * s[k], time, k + 1) for k in range(n_pcs)]
    passed = contents[0] <= constants.COSINE_CONTENT_MAX
    values = ", ".join(f"PC{k + 1} {c:.2f} ({100 * variance[k]:.0f}% of variance)" for k, c in enumerate(contents))
    detail = (f"Cosine content over the second half: {values}; PC1 must be <= {constants.COSINE_CONTENT_MAX} "
              f"(values close to 1 indicate random diffusion, i.e. sampling not converged): " + ("criterion met" if passed else "criterion not met: motion still diffusive"))
    return {"passed": passed, "cosine_content": contents, "variance_fraction": [float(v) for v in variance[:n_pcs]], "detail": detail}


def _cluster_check(run_dir: Path, log: Path, traj: dict) -> dict:
    """gmx cluster (gromos, backbone) over the whole production run, then: do new clusters keep appearing in the last quarter?"""
    skip = max(1, math.ceil(traj["n_frames"] / constants.CLUSTER_MAX_FRAMES))
    out = "conv_cluster_id.xvg"
    _gmx_or_raise(run_dir, ["cluster", "-s", "md.tpr", "-f", "md_noPBC.xtc", "-method", "gromos", "-cutoff", str(constants.CLUSTER_CUTOFF_NM),
                            "-skip", str(skip), "-tu", "ns", "-g", "conv_cluster.log", "-o", "conv_cluster.xpm",
                            "-dist", "conv_cluster_dist.xvg", "-sz", "conv_cluster_size.xvg", "-clid", out],
                  log, stdin="Backbone\nBackbone\n", output=out)
    time, ids = read_xvg_ns(run_dir / out)
    ids = ids[:, 0].astype(int)
    first_seen = {}
    for t, c in zip(time, ids):
        first_seen.setdefault(c, t)
    last_quarter = time >= traj["q3_ns"]
    new_in_last = {c for c, t in first_seen.items() if t >= traj["q3_ns"]}
    fraction_new = float(np.mean([c in new_in_last for c in ids[last_quarter]])) if last_quarter.any() else 0.0
    discovered = {q: sum(1 for t in first_seen.values() if t <= traj["start_ns"] + q * traj["length_ns"]) for q in (0.25, 0.5, 0.75, 1.0)}
    passed = fraction_new <= constants.CLUSTER_NEW_FRACTION_MAX
    detail = (f"Clusters (gromos, backbone, cutoff {constants.CLUSTER_CUTOFF_NM} nm): {len(first_seen)} clusters; cumulative number found after "
              f"25/50/75/100% of the run: {discovered[0.25]}/{discovered[0.5]}/{discovered[0.75]}/{discovered[1.0]}; "
              f"{len(new_in_last)} new cluster(s) in the last quarter, holding {100 * fraction_new:.0f}% of its frames "
              f"(max {100 * constants.CLUSTER_NEW_FRACTION_MAX:.0f}%): " + ("criterion met" if passed else "criterion not met: new conformations still appearing"))
    return {"passed": passed, "n_clusters": len(first_seen), "cumulative_clusters": {str(k): v for k, v in discovered.items()},
            "new_clusters_last_quarter": len(new_in_last), "fraction_last_quarter_in_new_clusters": fraction_new, "detail": detail}


def _index_groups(path: Path) -> dict[str, list[int]]:
    groups, current = {}, None
    for line in path.read_text().splitlines():
        line = line.strip()
        if line.startswith("["):
            current = line.strip("[] ")
            groups[current] = []
        elif line and current is not None:
            groups[current].extend(int(x) for x in line.split())
    return groups


def _gro_atom_labels(gro: Path) -> dict[int, str]:
    lines = gro.read_text().splitlines()
    labels = {}
    for i, line in enumerate(lines[2:-1], start=1):
        labels[i] = f"{line[5:10].strip()}{line[0:5].strip()}:{line[10:15].strip()}"
    return labels


def _hbond_occupancy(run_dir: Path, time: np.ndarray, half_ns: float) -> list[dict]:
    """Occupancy over the second half of each protein-ligand H-bond, from the gmx hbond existence map and index."""
    xpm, ndx = run_dir / "conv_ligand_hbmap.xpm", run_dir / "conv_ligand_hbond.ndx"
    if not xpm.exists() or not ndx.exists():
        return []
    strings = [line.strip().rstrip(",").strip('"') for line in xpm.read_text().splitlines() if line.strip().startswith('"')]
    width, height, n_colors, cpp = (int(x) for x in strings[0].split()[:4])
    present = [s[:cpp] for s in strings[1:1 + n_colors] if "Present" in s or "#FF0000" in s]
    rows = strings[1 + n_colors:1 + n_colors + height][::-1]  # xpm rows are written from the top (last H-bond) down
    triplets = next((v for k, v in _index_groups(ndx).items() if k.startswith("hbonds_")), [])
    triplets = [triplets[i:i + 3] for i in range(0, len(triplets), 3)]
    labels = _gro_atom_labels(run_dir / "md.gro") if (run_dir / "md.gro").exists() else {}
    frame_time = time if len(time) == width else np.linspace(time[0], time[-1], width)
    window = frame_time >= half_ns
    occupancy = []
    for row, triplet in zip(rows, triplets):
        exists = np.array([row[i * cpp:(i + 1) * cpp] in present for i in range(width)])
        occ = float(exists[window].mean()) if window.any() else 0.0
        donor, acceptor = triplet[0], triplet[2]
        occupancy.append({"donor": labels.get(donor, str(donor)), "acceptor": labels.get(acceptor, str(acceptor)), "occupancy": occ})
    return sorted(occupancy, key=lambda h: -h["occupancy"])


def _ligand_checks(run_dir: Path, log: Path, ligand_name: str, traj: dict, time: np.ndarray) -> tuple[dict, dict]:
    """
    Ligand-specific checks. Returns (time-series observables, other checks): ligand RMSD after fitting on the pocket
    backbone, ligand-pocket centre-of-mass distance, and occupancy of each protein-ligand H-bond.
    Pocket = backbone of the residues within LIGAND_POCKET_CUTOFF_NM of the ligand at the start of production (md.tpr).
    """
    selection = (f'pocket = group "Backbone" and same residue as within {constants.LIGAND_POCKET_CUTOFF_NM} of resname {ligand_name}; '
                 f'pocket; resname {ligand_name} and not name "H*"; group "Protein"; resname {ligand_name}')
    _gmx_or_raise(run_dir, ["select", "-s", "md.tpr", "-select", selection, "-on", "conv_ligand.ndx"], log, output="conv_ligand.ndx")
    sizes = [len(v) for v in _index_groups(run_dir / "conv_ligand.ndx").values()]
    if len(sizes) < 4 or sizes[0] == 0 or sizes[1] == 0:
        raise RuntimeError(f"no pocket or no ligand heavy atoms found for resname {ligand_name}")

    _gmx_or_raise(run_dir, ["rms", "-s", "md.tpr", "-f", "md_noPBC.xtc", "-n", "conv_ligand.ndx", "-o", "conv_ligand_rmsd.xvg", "-tu", "ns"],
                  log, stdin="0\n1\n", output="conv_ligand_rmsd.xvg")
    _gmx_or_raise(run_dir, ["distance", "-s", "md.tpr", "-f", "md_noPBC.xtc", "-n", "conv_ligand.ndx", "-select", "com of group 0 plus com of group 1",
                            "-oall", "conv_ligand_pocket_dist.xvg", "-tu", "ns"], log, output="conv_ligand_pocket_dist.xvg")
    run_gmx(run_dir, ["hbond", "-s", "md.tpr", "-f", "md_noPBC.xtc", "-n", "conv_ligand.ndx", "-hbm", "conv_ligand_hbmap.xpm",
                      "-hbn", "conv_ligand_hbond.ndx", "-num", "conv_ligand_hbnum.xvg", "-tu", "ns"], log, stdin="2\n3\n")

    observables = {}
    for key in ("ligand_rmsd", "ligand_pocket_distance"):
        label, unit, file = OBSERVABLES[key]
        t, v = read_xvg_ns(run_dir / file)
        observables[key] = series_check(label, unit, t, v[:, 0], traj["half_ns"], informative=True)

    t, distance = read_xvg_ns(run_dir / "conv_ligand_pocket_dist.xvg")
    distance = distance[:, 0]
    displacement = float(np.mean(distance[t >= traj["q3_ns"]]) - distance[0])
    bound = displacement <= constants.LIGAND_MAX_DISPLACEMENT_NM
    checks = {"ligand_in_pocket": {
        "passed": True, "required": False, "moved": not bound, "displacement_nm": displacement, "initial_distance_nm": float(distance[0]),
        "detail": (f"Ligand position: pocket COM distance {distance[0]:.2f} nm at the start, {np.mean(distance[t >= traj['q3_ns']]):.2f} nm "
                   f"over the last quarter (displacement {displacement:+.2f} nm, max {constants.LIGAND_MAX_DISPLACEMENT_NM}): "
                   + ("ligand stays close to its initial position" if bound else
                      "ligand moved away from its initial position; this is informative, not a convergence failure "
                      "(the ligand may have found another pose or be flexible in the pocket): report it to the user"))}}

    occupancy = _hbond_occupancy(run_dir, time, traj["half_ns"])
    kept = [h for h in occupancy if h["occupancy"] >= constants.HBOND_MIN_OCCUPANCY]
    listing = "; ".join(f"{h['donor']} -> {h['acceptor']} {100 * h['occupancy']:.0f}%" for h in kept[:10]) or "none"
    checks["ligand_hbond_occupancy"] = {
        "passed": True, "required": False, "hbonds": occupancy,
        "detail": f"Protein-ligand H-bond occupancy over the second half (>= {100 * constants.HBOND_MIN_OCCUPANCY:.0f}%, informative only): {listing}"}
    return observables, checks


# -------------- Production convergence report --------------

def _not_assessable(run_dir: Path, report: dict, reason: str) -> dict:
    logger.info(f"Convergence not assessable ({run_dir}): {reason}")
    report.update({"converged": False, "assessable": False, "detail": reason})
    (run_dir / "convergence_checks.json").write_text(json.dumps(report, indent=2))
    return report


def check_production_convergence(run_dir: str | Path, ligand_name: str | None = None, log_file: str | Path | None = None) -> dict:
    """
    Runs the convergence checks on the production run of run_dir (md.tpr, md_noPBC.xtc, rmsd.xvg, gyrate.xvg from
    gromacs_analysis) and writes convergence_checks.json. The report contains one entry per check with 'passed'
    and a one-line 'detail', and 'converged' = all required checks passed. A check that cannot be computed fails.
    """
    run_dir = Path(run_dir)
    log = Path(log_file) if log_file else run_dir / "gromacs_convergence.log"
    report = {"run_dir": str(run_dir), "ligand": ligand_name, "observables": {}, "checks": {}}
    logger.info(f"Convergence checks of the production run in {run_dir} (GROMACS output: {log.name} and run.log)")

    if not (run_dir / "rmsd.xvg").exists():
        return _not_assessable(run_dir, report, "rmsd.xvg was not produced: the convergence of the production run cannot be checked.")
    time, rmsd = read_xvg_ns(run_dir / "rmsd.xvg")
    if len(time) < 2:
        return _not_assessable(run_dir, report, "The production trajectory has fewer than 2 frames: convergence cannot be checked.")
    start, end = float(time[0]), float(time[-1])
    length = end - start
    traj = {"n_frames": int(len(time)), "dt_ns": float(np.median(np.diff(time))), "start_ns": start, "end_ns": end,
            "length_ns": length, "half_ns": start + 0.5 * length, "q3_ns": start + 0.75 * length}
    report["trajectory"] = traj
    if len(time) < constants.CONV_MIN_FRAMES:
        return _not_assessable(run_dir, report, f"The production run has only {len(time)} frames ({length:.3f} ns): too short to assess convergence "
                                                f"(at least {constants.CONV_MIN_FRAMES} frames are needed).")

    observables, checks = report["observables"], report["checks"]
    observables["backbone_rmsd"] = series_check(*OBSERVABLES["backbone_rmsd"][:2], time, rmsd[:, 0], traj["half_ns"],
                                                abs_tol=constants.CONV_DRIFT_ABS_TOL_NM["backbone_rmsd"])
    if (run_dir / "gyrate.xvg").exists():
        t, rg = read_xvg_ns(run_dir / "gyrate.xvg")
        observables["radius_of_gyration"] = series_check(*OBSERVABLES["radius_of_gyration"][:2], t, rg[:, 0], traj["half_ns"],
                                                         abs_tol=constants.CONV_DRIFT_ABS_TOL_NM["radius_of_gyration"])
    else:
        observables["radius_of_gyration"] = {"passed": False, "detail": "Radius of gyration: gyrate.xvg was not produced"}

    for key, label, func in (("rmsf_q3_vs_q4", "RMSF third vs fourth quarter", _rmsf_quarters),
                             ("cosine_content", "Cosine content", _cosine_content_check),
                             ("clusters", "Cluster analysis", _cluster_check)):
        try:
            checks[key] = func(run_dir, log, traj)
        except Exception as e:
            logger.error(f"{label} could not be computed ({run_dir}): {type(e).__name__}: {e}")
            checks[key] = {"passed": False, "detail": f"{label} could not be computed: {e}"}

    if ligand_name:
        try:
            ligand_observables, ligand_checks = _ligand_checks(run_dir, log, ligand_name, traj, time)
            observables.update(ligand_observables)
            checks.update(ligand_checks)
        except Exception as e:
            logger.error(f"Ligand checks could not be computed ({run_dir}): {type(e).__name__}: {e}")
            checks["ligand"] = {"passed": True, "required": False, "detail": f"Ligand checks (informative) could not be computed: {e}"}

    required = [c for c in [*observables.values(), *checks.values()] if c.get("required", True)]
    report["converged"] = all(c["passed"] for c in required)
    report["assessable"] = True
    settle_times = [o["effective_settle_ns"] for o in observables.values() if "effective_settle_ns" in o and o.get("required", True)]
    report["settle_ns"] = max(settle_times) if settle_times else None
    report["failed_checks"] = [c["detail"] for c in required if not c["passed"]]
    (run_dir / "convergence_checks.json").write_text(json.dumps(report, indent=2))
    logger.info(format_convergence_report(report, str(run_dir)))
    return report


def format_convergence_report(report: dict, name: str) -> str:
    if not report.get("assessable", False):
        return f"[{name}] Convergence could not be assessed: {report.get('detail', '')}"
    lines = [f"[{name}] {report['trajectory']['length_ns']:.3f} ns, {report['trajectory']['n_frames']} frames; "
             f"statistics over the second half (from {report['trajectory']['half_ns']:.3f} ns)."]
    lines += [f"  - {o['detail']}" for o in report["observables"].values()]
    lines += [f"  - {c['detail']}" for c in report["checks"].values()]
    lines.append(f"  => {name}: " + ("all convergence criteria met." if report["converged"] else
                                     "some convergence criteria are not met: indication that the run may not be converged yet "
                                     "(not a failure of the run; a longer production run may help)."))
    return "\n".join(lines)


# -------------- Comparison between replicas --------------

def compare_replicas(run_dirs: list[Path], reports: list[dict], output_json: str | Path) -> dict:
    """
    Compares independent replicas over their second halves: per-replica means, spread between replicas, Gelman-Rubin
    R-hat for each observable, and pairwise correlation of the C-alpha RMSF profiles. Writes output_json.
    """
    names = [Path(d).name for d in run_dirs]
    comparison = {"replicas": names, "observables": {}, "rmsf": {}}
    lines = []
    usable = [(d, r) for d, r in zip(run_dirs, reports) if r.get("assessable")]
    if len(usable) < 2:
        comparison.update({"agreement": False, "converged": False,
                           "detail": "Fewer than two replicas could be assessed: the replicas cannot be compared."})
        Path(output_json).write_text(json.dumps(comparison, indent=2))
        return comparison

    agreement = True
    for key, (label, unit, file) in OBSERVABLES.items():
        chains = []
        for d, r in usable:
            if not (Path(d) / file).exists():
                break
            t, v = read_xvg_ns(Path(d) / file)
            chains.append(v[:, 0][t >= r["trajectory"]["half_ns"]])
        else:
            if min(len(c) for c in chains) < 2:
                continue
            means = [float(np.mean(c)) for c in chains]
            within_sem = [r["observables"].get(key, {}).get("sem", float("nan")) for _, r in usable]
            spread = float(np.std(means, ddof=1))
            rhat = gelman_rubin(chains)
            passed = bool(rhat <= constants.REPLICA_RHAT_MAX)
            informative = key in INFORMATIVE_OBSERVABLES
            if not informative:
                agreement &= passed
            per_replica = ", ".join(f"{m:.3f}" for m in means)
            detail = (f"{label}: replica means [{per_replica}] {unit}; mean {np.mean(means):.3f} ± {spread / math.sqrt(len(means)):.3f} {unit} "
                      f"(SD between replicas {spread:.3f}, mean within-replica SEM {np.nanmean(within_sem):.3f}); "
                      f"R-hat = {rhat:.2f} (max {constants.REPLICA_RHAT_MAX}): " + ("replicas agree" if passed else "replicas DISAGREE")
                      + (" (informative only, not a convergence criterion: the ligand may sample different poses in different replicas)" if informative else ""))
            comparison["observables"][key] = {"informative": informative, "replica_means": means, "mean": float(np.mean(means)), "sd_between_replicas": spread,
                                              "sem_between_replicas": spread / math.sqrt(len(means)), "within_replica_sem": within_sem,
                                              "rhat": rhat, "passed": passed, "detail": detail}
            lines.append(detail)

    profiles = []
    for d, _ in usable:
        f = Path(d) / "conv_rmsf_second_half.xvg"
        if f.exists():
            profiles.append(read_xvg_ns(f)[1][:, 0])
    if len(profiles) == len(usable) and len({len(p) for p in profiles}) == 1:
        rs = [float(np.corrcoef(profiles[i], profiles[j])[0, 1]) for i in range(len(profiles)) for j in range(i + 1, len(profiles))]
        passed = min(rs) >= constants.RMSF_MIN_CORRELATION
        agreement &= passed
        detail = (f"C-alpha RMSF profiles (second half) between replicas: pairwise Pearson r from {min(rs):.2f} to {max(rs):.2f} "
                  f"(min {constants.RMSF_MIN_CORRELATION}): " + ("replicas agree" if passed else "replicas DISAGREE"))
        comparison["rmsf"] = {"pairwise_pearson_r": rs, "passed": passed, "detail": detail}
        lines.append(detail)

    all_converged = all(r.get("converged") for r in reports)
    comparison["agreement"] = bool(agreement)
    comparison["all_replicas_passed_individual_checks"] = all_converged
    comparison["converged"] = bool(agreement and all_converged and len(usable) == len(reports))
    comparison["detail"] = "\n".join(f"  - {line}" for line in lines)
    Path(output_json).write_text(json.dumps(comparison, indent=2))
    logger.info(f"Comparison of the replicas ({output_json}):\n{comparison['detail']}")
    return comparison
