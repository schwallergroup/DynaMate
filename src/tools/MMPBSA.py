import subprocess
from pathlib import Path
import subprocess, shlex
import parmed as pmd # type: ignore
import sys
import re
import os
import json
import math
import numpy as np
from src import constants, utils
from src.tools.convergence import correlated_statistics
from src.tools.replicas import replica_dirs, replica_name
from src.tools.gmx_utils import log_gmx_output

_METHODS = {"GENERALIZED BORN:": "GB", "POISSON BOLTZMANN:": "PB"}


def read_delta_total(csv_file: str | Path) -> dict[str, np.ndarray]:
    """Per-frame ΔTOTAL (kcal/mol) of each solvent model (GB, PB) from the gmx_MMPBSA -eo csv file."""
    series, method, in_delta, header = {}, None, False, None
    for line in Path(csv_file).read_text().splitlines():
        line = line.strip()
        if line in _METHODS:
            method, in_delta, header = _METHODS[line], False, None
        elif line == "Delta Energy Terms":
            in_delta, header = True, None
        elif not line:
            in_delta = False if header is not None else in_delta
        elif in_delta and method:
            fields = line.split(",")
            if header is None:
                header = fields
            else:
                series.setdefault(method, []).append(float(fields[header.index("TOTAL")]))
    return {m: np.array(v) for m, v in series.items()}


def _energy_detail(method: str, stats: dict) -> str:
    blocks = ", ".join(f"{b:.2f}" for b in stats["block_means"])
    return (f"ΔG({method}) = {stats['mean']:.2f} ± {stats['sem']:.2f} kcal/mol (SEM from N_eff = {stats['n_eff']:.1f} of {stats['n']} frames; "
            f"SD {stats['sd']:.2f}; the SEM would be {stats['sem_assuming_independent_frames']:.2f} if the frames were independent), "
            f"block means [{blocks}]")


def run_gmxMMPBSA(sandbox_dir: str, pdb_id: str, md_temp: str, ionic_conc: float = 0.15, n_replicas: int = 1, test: bool = False,
                  run_if_not_converged: bool | None = None) -> str:
    """
    Runs gmx_MMPBSA on the production run of each replica. Frames are taken from the later of the halfway point and the
    settling time detected by the convergence checks (convergence_checks.json, written by gromacs_analysis). If the
    production run is not converged, the user is asked whether to run on the last 50% anyway (run_if_not_converged=None),
    or, for unattended batch runs, it is run on the last 50% (True) or skipped (False) without asking. Not run in test mode.
    """
    if test:
        return ("gmx_MMPBSA is not run in test mode (--test): test trajectories are too short for a meaningful binding free energy. "
                "Tell the user that the MMPBSA step was skipped.")

    run_dirs = replica_dirs(sandbox_dir, n_replicas)
    reports = []
    for run_dir in run_dirs:
        report_file = run_dir / "convergence_checks.json"
        if not report_file.exists():
            return (f"gmx_MMPBSA failed with return code 1: {report_file} not found. "
                    "Run gromacs_analysis first: the MMPBSA frames are chosen from its convergence checks.")
        report = json.loads(report_file.read_text())
        if "trajectory" not in report:
            return f"gmx_MMPBSA failed with return code 1: the production trajectory of {run_dir} could not be read ({report.get('detail', '')})."
        reports.append(report)

    not_converged = [(replica_name(d, sandbox_dir), r) for d, r in zip(run_dirs, reports) if not r.get("converged")]
    if not_converged:
        print("\n[gmx_MMPBSA] Some convergence criteria of the production run are not met:")
        for name, r in not_converged:
            reasons = r.get("failed_checks") or [r.get("detail", "")]
            print(f"  {name}:\n    - " + "\n    - ".join(reasons))
        if run_if_not_converged is None:
            answer = utils.ask_user("The run may not be converged. Run gmx_MMPBSA on the last 50% of the trajectory anyway (the binding energy may not be reliable)? (yes/no): ", default="no").strip().lower()
            reason = "at the user's request"
        else:
            answer = "yes" if run_if_not_converged else "no"
            reason = "because --mmpbsa was set"
            print("gmx_MMPBSA is run anyway on the last 50% of the trajectory (--mmpbsa): the binding energy may not be reliable."
                  if run_if_not_converged else "gmx_MMPBSA is skipped.")
        if answer not in ("yes", "y") and utils.is_non_interactive():
            return ("gmx_MMPBSA was NOT run: some convergence criteria are not met and this is an unattended run (--no-prompt) "
                    "without --mmpbsa. Report it to the user; do not run it again.")
        if answer not in ("yes", "y"):
            return ("The user chose not to run gmx_MMPBSA because some convergence criteria of the production run are not met. gmx_MMPBSA was NOT run. "
                    "Do not run it again unless the user asks for it.")

    MMPBSA_ENV_DIR = os.environ.get("MMPBSA_ENV_DIR", str(constants.MMPBSA_ENV_DIR))
    outputs, per_replica = [], {}

    for run_dir, report in zip(run_dirs, reports):
        name = replica_name(run_dir, sandbox_dir)
        traj = report["trajectory"]

        # first frame: later of the halfway point and the detected settling time if converged, otherwise the last 50% (user agreed)
        if report.get("converged"):
            start_ns = max(traj["half_ns"], report.get("settle_ns") or traj["half_ns"])
            window = "later of the halfway point and the detected settling time"
        else:
            start_ns = traj["half_ns"]
            window = f"last 50%, convergence criteria not met, run {reason}"
        start_frame = int(round((start_ns - traj["start_ns"]) / traj["dt_ns"])) + 1  # gmx_MMPBSA frames are 1-based
        end_frame = traj["n_frames"]
        interval = max(1, math.ceil((end_frame - start_frame + 1) / constants.MMPBSA_TARGET_FRAMES))

        MMPBSA_dir = run_dir / "gmx_MMPBSA"
        os.makedirs(MMPBSA_dir, exist_ok=True)
        (MMPBSA_dir / "mmpbsa.in").write_text(f'''&general
sys_name={pdb_id}
startframe={start_frame}
endframe={end_frame}
interval={interval}
temperature={int(float(md_temp))}
verbose=2
/
&gb
igb=5
saltcon={ionic_conc}
/
&pb
istrng={ionic_conc}
fillratio=4.0
inp=1
/
''')

        cmd = [
            MMPBSA_ENV_DIR,
            "-O",
            "-i", "mmpbsa.in",
            "-cs", str(run_dir / "md.tpr"),
            "-ct", str(run_dir / "md_noPBC.xtc"),
            "-ci", str(run_dir / "index.ndx"),
            "-cg", "1", "13",
            "-cp", str(run_dir / "topol.top"),
            "-o", "FINAL_RESULTS_MMPBSA.dat",
            "-eo", "FINAL_RESULTS_MMPBSA.csv",
            "-nogui"
        ]

        result = subprocess.run(cmd, cwd=MMPBSA_dir, stdout=sys.stdout, stderr=sys.stderr, text=True)

        log_file_path = MMPBSA_dir / "gmx_MMPBSA.log"
        MMPBSA_output = ""
        if log_file_path.exists():
            log_gmx_output(f"gmx_MMPBSA ({name}, return code {result.returncode}), {log_file_path}",
                           log_file_path.read_text(encoding="utf-8", errors="replace"))
            try:
                MMPBSA_output = log_file_path.read_text(encoding="utf-8")
            except Exception as e:
                MMPBSA_output = f"Could not read gmx_MMPBSA log file: {e}"

        if result.returncode != 0:
            return (f"gmx_MMPBSA failed with return code {result.returncode} ({name}).\n"
                    f"--- Full gmx_MMPBSA Log ---\n"
                    f"{MMPBSA_output}\n"
                    f"--- Shell Script Stderr ---\n"
                    f"{result.stderr or 'None captured directly'}")

        # -------------- statistics of the per-frame binding energies --------------
        frame_window = (f"frames {start_frame}-{end_frame} every {interval} "
                        f"({start_ns:.2f}-{traj['end_ns']:.2f} ns, {window}; {interval * traj['dt_ns']:.3f} ns between analysed frames)")
        energies = read_delta_total(MMPBSA_dir / "FINAL_RESULTS_MMPBSA.csv")
        stats = {method: correlated_statistics(values) for method, values in energies.items() if len(values) > 1}
        (MMPBSA_dir / "mmpbsa_statistics.json").write_text(json.dumps(
            {"start_frame": start_frame, "end_frame": end_frame, "interval": interval, "start_ns": start_ns, "converged": bool(report.get("converged")),
             "statistics": stats}, indent=2))
        per_replica[name] = stats
        lines = [f"[{name}] {frame_window}. Files: {MMPBSA_dir}/FINAL_RESULTS_MMPBSA.dat and FINAL_RESULTS_MMPBSA.csv."]
        lines += [f"  - {_energy_detail(method, s)}" for method, s in stats.items()]
        outputs.append("\n".join(lines))

    summary = ["gmx_MMPBSA complete. Errors are standard errors of the mean using the effective number of independent frames "
               "(statistical inefficiency, pymbar); consecutive frames are correlated, so the SEM reported by gmx_MMPBSA itself is too small."]
    if not_converged:
        summary.append(f"WARNING: gmx_MMPBSA was run on the last 50% of a production run whose convergence criteria are not met, {reason}: tell the user that "
                       "the binding energy may not be reliable.")
    summary += outputs

    if len(run_dirs) > 1:
        comparison = {}
        for method in sorted({m for s in per_replica.values() for m in s}):
            means = [s[method]["mean"] for s in per_replica.values() if method in s]
            if len(means) < 2:
                continue
            sd = float(np.std(means, ddof=1))
            comparison[method] = {"replica_means": means, "mean": float(np.mean(means)), "sd_between_replicas": sd,
                                  "sem_between_replicas": sd / math.sqrt(len(means))}
            summary.append(f"Across the {len(means)} replicas: ΔG({method}) = {np.mean(means):.2f} ± {sd / math.sqrt(len(means)):.2f} kcal/mol "
                           f"(mean ± SD/√n of the replica means [{', '.join(f'{m:.2f}' for m in means)}]; SD between replicas {sd:.2f}). "
                           "This spread between independent replicas is the most reliable error estimate.")
        Path(sandbox_dir, "mmpbsa_replica_comparison.json").write_text(json.dumps(comparison, indent=2))

    return "\n\n".join(summary)
