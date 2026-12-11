import os
import subprocess
from pathlib import Path
import re
import random
import traceback
import shutil
import sys
import json
import numpy as np
from src import constants, utils
from src.utils import get_class_logger
from src.tools.gmx_utils import gmx_executable as _gmx_executable, run_gmx as _run_gmx, read_xvg, log_gmx_output
from src.tools.replicas import prepare_replica_dirs, replica_dirs, replica_name
from src.tools.convergence import check_production_convergence, compare_replicas, format_convergence_report
from collections import defaultdict, Counter

logger = get_class_logger(__name__, log_to_file=False)


def _filter_mdrun_output(output: str) -> str:
    """Remove verbose mdrun simulation output from GROMACS log."""
    output = re.sub(
        r"Steepest Descents:.*?writing lowest energy coordinates\.\n?",
        "", output, flags=re.DOTALL
    )
    output = re.sub(
        r"starting mdrun 'Generic title'.*?Writing final coordinates\.\n?",
        "", output, flags=re.DOTALL
    )
    output = re.sub(r"^GROMACS reminds you:.*$\n?", "", output, flags=re.MULTILINE)
    output = re.sub(r"^Back Off! I just backed up.*$\n?", "", output, flags=re.MULTILINE)
    
    return output


# -------------- Equilibration checks --------------

def _second_half(path: str | Path, quantity: str) -> dict:
    """Values of the second half of the run (the first half is still relaxing), or an error if the file is missing or too short."""
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        return {"produced": False, "passed": False, "detail": f"{path.name} was not produced: the {quantity} cannot be checked."}
    time, values = read_xvg(path)
    if len(time) < 4:
        return {"produced": True, "passed": False, "detail": f"{path.name} has only {len(time)} points: the {quantity} cannot be checked."}
    mask = time >= time[0] + (time[-1] - time[0]) / 2
    return {"produced": True, "time": time[mask], "values": values[mask], "window_ps": [float(time[mask][0]), float(time[-1])]}


def check_nvt_temperature(xvg: str | Path, ref_t: float) -> dict:
    """NVT passes if the mean temperature over the second half is within NVT_TEMP_TOLERANCE_K of the reference."""
    half = _second_half(xvg, "temperature")
    if "values" not in half:
        return half
    mean, std = float(np.mean(half["values"])), float(np.std(half["values"]))
    passed = abs(mean - ref_t) <= constants.NVT_TEMP_TOLERANCE_K
    return {"produced": True, "passed": passed, "mean": round(mean, 2), "std": round(std, 2), "window_ps": half["window_ps"],
            "detail": f"T = {mean:.1f} ± {std:.1f} K over {half['window_ps'][0]:.0f}-{half['window_ps'][1]:.0f} ps, reference {ref_t:.1f} K "
                      f"(tolerance ±{constants.NVT_TEMP_TOLERANCE_K} K): {'passed' if passed else 'not reached'}"}


def check_npt_pressure(xvg: str | Path, ref_p: float = constants.REF_PRESSURE_BAR) -> dict:
    """NPT pressure passes if the reference pressure is within one standard deviation of the mean over the second half."""
    half = _second_half(xvg, "pressure")
    if "values" not in half:
        return half
    mean, std = float(np.mean(half["values"])), float(np.std(half["values"]))
    passed = abs(mean - ref_p) <= std
    return {"produced": True, "passed": passed, "mean": round(mean, 2), "std": round(std, 2), "window_ps": half["window_ps"],
            "detail": f"P = {mean:.1f} ± {std:.1f} bar over {half['window_ps'][0]:.0f}-{half['window_ps'][1]:.0f} ps, reference {ref_p:.1f} bar "
                      f"(reference within one standard deviation): {'passed' if passed else 'not reached'}"}


def check_npt_density(xvg: str | Path) -> dict:
    """
    NPT density passes if it has stabilized: mean over the second half within DENSITY_RANGE_KG_M3 (protein + ions + water,
    so no exact match with pure water is expected) and linear drift over that window below DENSITY_MAX_DRIFT_KG_M3.
    """
    half = _second_half(xvg, "density")
    if "values" not in half:
        return half
    mean, std = float(np.mean(half["values"])), float(np.std(half["values"]))
    slope = float(np.polyfit(half["time"], half["values"], 1)[0])
    drift = slope * (half["window_ps"][1] - half["window_ps"][0])
    low, high = constants.DENSITY_RANGE_KG_M3
    in_range = low <= mean <= high
    stable = abs(drift) <= constants.DENSITY_MAX_DRIFT_KG_M3
    passed = in_range and stable
    reasons = [] if passed else [r for r, ok in ((f"outside {low:.0f}-{high:.0f} kg/m3", in_range), ("still drifting", stable)) if not ok]
    return {"produced": True, "passed": passed, "mean": round(mean, 2), "std": round(std, 2), "drift": round(drift, 2), "window_ps": half["window_ps"],
            "detail": f"density = {mean:.1f} ± {std:.1f} kg/m3, drift {drift:+.1f} kg/m3 over {half['window_ps'][0]:.0f}-{half['window_ps'][1]:.0f} ps "
                      f"(range {low:.0f}-{high:.0f}, max drift ±{constants.DENSITY_MAX_DRIFT_KG_M3:.0f}): {'stabilized' if passed else ', '.join(reasons)}"}


def _extend_stage(sandbox_dir: str, stage: str, log_file: Path) -> bool:
    """Extends a finished stage (nvt or npt) by EQUIL_EXTENSION_PS, continuing from its checkpoint (appends to its .edr/.xtc/.log)."""
    logger.info(f"Extending {stage} by {constants.EQUIL_EXTENSION_PS} ps")
    if _run_gmx(sandbox_dir, ["convert-tpr", "-s", f"{stage}.tpr", "-extend", str(constants.EQUIL_EXTENSION_PS), "-o", f"{stage}.tpr"], log_file) != 0:
        return False
    return _run_gmx(sandbox_dir, ["mdrun", "-v", "-deffnm", stage, "-cpi", f"{stage}.cpt"], log_file) == 0


def _write_energy(sandbox_dir: str, edr: str, term: str, xvg: str, log_file: Path) -> None:
    _run_gmx(sandbox_dir, ["energy", "-f", edr, "-o", xvg], log_file, stdin=f"{term}\n0\n")


def gromacs_equil(sandbox_dir: str, input_gro: str, md_temp: str, ligand_name=None, ligand_files=None, test: bool = False, ionic_conc: float = 0.15,
                  n_replicas: int = 1) -> str:
    # sometimes llm passes ligands as empty strings or the string "None"
    if not ligand_name or str(ligand_name).strip().lower() == "none":
        ligand_name = None
    if not ligand_files:
        ligand_file = None
    else:
        ligand_file=ligand_files[0]

    if ligand_name is not None and ligand_name not in ["XXX", "None", "None_h"]:
        protein_tcoupling = f"Protein_{ligand_name}"
    else:
        protein_tcoupling = "Protein"

    # NVT and NPT length: 100 ps, or 10 ps in test mode (no extension)
    equil_nvt_ps = constants.EQUIL_TEST_TIME_PS if test else constants.EQUIL_TIME_NVT_PS
    equil_npt_ps = constants.EQUIL_TEST_TIME_PS if test else constants.EQUIL_TIME_NPT_PS
    equil_nvt_nsteps = int(equil_nvt_ps / 0.002)  # 2 fs per step
    equil_npt_nsteps = int(equil_npt_ps / 0.002)  # 2 fs per step

    # -------------- Create ions.mdp, em.mdp, nvt.mdp, npt.mdp files --------------

    ions_mdp_infile = open(f'{sandbox_dir}/ions.mdp', 'w')
    ions_mdp_infile.write(f'''; LINES STARTING WITH ';' ARE COMMENTS
title		    = Minimization	; Title of run

; Parameters describing what to do, when to stop and what to save
integrator	    = steep		; Algorithm (steep = steepest descent minimization)
emtol		    = 1000.0  	; Stop minimization when the maximum force < 10.0 kJ/mol
emstep          = 0.01      ; Energy step size
nsteps		    = 50000	  	; Maximum number of (minimization) steps to perform

; Parameters describing how to find the neighbors of each atom and how to calculate the interactions
nstlist		    = 1		    ; Frequency to update the neighbor list and long range forces
cutoff-scheme   = Verlet
ns_type		    = grid		; Method to determine neighbor list (simple, grid)
rlist		    = 1.0		; Cut-off for making neighbor list (short range forces)
coulombtype	    = cutoff	; Treatment of long range electrostatic interactions
rcoulomb	    = 1.0		; long range electrostatic cut-off
rvdw		    = 1.0		; long range Van der Waals cut-off
pbc             = xyz 		; Periodic Boundary Conditions
''')
    ions_mdp_infile.close()

    em_mdp_infile = open(f'{sandbox_dir}/em.mdp', 'w' )
    em_mdp_infile.write(f'''; LINES STARTING WITH ';' ARE COMMENTS
title		    = Minimization	; Title of run

; Parameters describing what to do, when to stop and what to save
integrator	    = steep		; Algorithm (steep = steepest descent minimization)
emtol		    = 1000.0  	; Stop minimization when the maximum force < 10.0 kJ/mol
emstep          = 0.01      ; Energy step size
nsteps		    = 50000	  	; Maximum number of (minimization) steps to perform

; Parameters describing how to find the neighbors of each atom and how to calculate the interactions
nstlist		    = 1		        ; Frequency to update the neighbor list and long range forces
cutoff-scheme   = Verlet
ns_type		    = grid		    ; Method to determine neighbor list (simple, grid)
rlist		    = 1.2		    ; Cut-off for making neighbor list (short range forces)
coulombtype	    = PME		    ; Treatment of long range electrostatic interactions
rcoulomb	    = 1.2		    ; long range electrostatic cut-off
vdwtype         = cutoff
vdw-modifier    = force-switch
rvdw-switch     = 1.0
rvdw		    = 1.2		    ; long range Van der Waals cut-off
pbc             = xyz 		    ; Periodic Boundary Conditions
DispCorr        = no
''')
    em_mdp_infile.close()

    nvt_mdp_infile = open(f'{sandbox_dir}/nvt.mdp', 'w' )
    nvt_mdp_infile.write(f'''title                   = Protein-ligand complex NPT equilibration 
define                  = -DPOSRES  ; position restrain the protein and ligand
; Run parameters
integrator              = md        ; leap-frog integrator
nsteps                  = {equil_nvt_nsteps}     ; 2 fs * {equil_nvt_nsteps} = {equil_nvt_ps} ps
dt                      = 0.002     ; 2 fs
; Output control
nstenergy               = 500       ; save energies every 1.0 ps
nstlog                  = 500       ; update log file every 1.0 ps
nstxout-compressed      = 500       ; save coordinates every 1.0 ps
; Bond parameters
continuation            = no       ; continuing from NVT 
constraint_algorithm    = lincs     ; holonomic constraints 
constraints             = h-bonds   ; bonds to H are constrained 
lincs_iter              = 1         ; accuracy of LINCS
lincs_order             = 4         ; also related to accuracy
; Neighbor searching and vdW
cutoff-scheme           = Verlet
ns_type                 = grid      ; search neighboring grid cells
nstlist                 = 20        ; largely irrelevant with Verlet
rlist                   = 1.2
vdwtype                 = cutoff
vdw-modifier            = force-switch
rvdw-switch             = 1.0
rvdw                    = 1.2       ; short-range van der Waals cutoff (in nm)
; Electrostatics
coulombtype             = PME       ; Particle Mesh Ewald for long-range electrostatics
rcoulomb                = 1.2
pme_order               = 4         ; cubic interpolation
fourierspacing          = 0.16      ; grid spacing for FFT
; Temperature coupling
tcoupl                  = V-rescale                     ; modified Berendsen thermostat
tc-grps                 = {protein_tcoupling} Water_and_ions    ; two coupling groups - more accurate
tau_t                   = 0.1   0.1                     ; time constant, in ps
ref_t                   = {float(md_temp)}   {float(md_temp)}                     ; reference temperature, one for each group, in K
; Pressure coupling
pcoupl                  = no
; Periodic boundary conditions
pbc                     = xyz       ; 3-D PBC
; Dispersion correction is not used for proteins with the C36 additive FF
DispCorr                = no 
; Velocity generation
gen_vel                 = yes       ; assign velocities from Maxwell distribution
gen_temp                = {float(md_temp)}       ; temperature for Maxwell distribution
gen_seed                = -1        ; generate a random seed
''')
    nvt_mdp_infile.close()

    npt_mdp_infile = open(f'{sandbox_dir}/npt.mdp', 'w' )
    npt_mdp_infile.write(f'''title                   = Protein-ligand complex NPT equilibration 
define                  = -DPOSRES  ; position restrain the protein and ligand
; Run parameters
integrator              = md        ; leap-frog integrator
nsteps                  = {equil_npt_nsteps}     ; 2 fs * {equil_npt_nsteps} = {equil_npt_ps} ps
dt                      = 0.002     ; 2 fs
; Output control
nstenergy               = 500       ; save energies every 1.0 ps
nstlog                  = 500       ; update log file every 1.0 ps
nstxout-compressed      = 500       ; save coordinates every 1.0 ps
; Bond parameters
continuation            = yes       ; continuing from NVT 
constraint_algorithm    = lincs     ; holonomic constraints 
constraints             = h-bonds   ; bonds to H are constrained 
lincs_iter              = 1         ; accuracy of LINCS
lincs_order             = 4         ; also related to accuracy
; Neighbor searching and vdW
cutoff-scheme           = Verlet
ns_type                 = grid      ; search neighboring grid cells
nstlist                 = 20        ; largely irrelevant with Verlet
rlist                   = 1.2
vdwtype                 = cutoff
vdw-modifier            = force-switch
rvdw-switch             = 1.0
rvdw                    = 1.2       ; short-range van der Waals cutoff (in nm)
; Electrostatics
coulombtype             = PME       ; Particle Mesh Ewald for long-range electrostatics
rcoulomb                = 1.2
pme_order               = 4         ; cubic interpolation
fourierspacing          = 0.16      ; grid spacing for FFT
; Temperature coupling
tcoupl                  = V-rescale                     ; modified Berendsen thermostat
tc-grps                 = {protein_tcoupling} Water_and_ions    ; two coupling groups - more accurate
tau_t                   = 0.1   0.1                     ; time constant, in ps
ref_t                   = {float(md_temp)}   {float(md_temp)}                     ; reference temperature, one for each group, in K
; Pressure coupling
pcoupl                  = C-rescale                     ; pressure coupling is on for NPT
pcoupltype              = isotropic                     ; uniform scaling of box vectors
tau_p                   = 2.0                           ; time constant, in ps
ref_p                   = 1.0                           ; reference pressure, in bar
compressibility         = 4.5e-5                        ; isothermal compressibility of water, bar^-1
refcoord_scaling        = com
; Periodic boundary conditions
pbc                     = xyz       ; 3-D PBC
; Dispersion correction is not used for proteins with the C36 additive FF
DispCorr                = no 
; Velocity generation
gen_vel                 = no        ; velocity generation off after NVT 
''')
    npt_mdp_infile.close()

    # if there are backups copy them to the original file
    
    if os.path.exists(f"{sandbox_dir}/topol_before_equil.top"):
        shutil.copy(f"{sandbox_dir}/topol_before_equil.top", f"{sandbox_dir}/topol.top")
    if os.path.exists(f"{sandbox_dir}/index_before_equil.ndx"):
        shutil.copy(f"{sandbox_dir}/index_before_equil.ndx", f"{sandbox_dir}/index.ndx")

    # -------------- Run equil_Gromacs.sh script --------------
    # equil_Gromacs.sh: solvation, ions (counter-ions + ionic_conc M NaCl), energy minimization, position restraints
    # and index groups. NVT and NPT are run below in each run directory (one per replica), so that each replica
    # starts from its own random initial velocities.

    script = constants.SCRIPTS_DIR / "equil_Gromacs.sh"
    log_file_path = Path(f"{sandbox_dir}/gromacs_equil.log")

    cmd = [str(script), sandbox_dir, input_gro, str(ionic_conc), log_file_path]

    if ligand_name is not None and ligand_name not in ["XXX", "None", "None_h"]:
        obabel_cmd = f"obabel {ligand_file} -O {sandbox_dir}/{ligand_name}.gro"
        obabel_result = subprocess.run(obabel_cmd, cwd=sandbox_dir, capture_output=True, text=True, shell=True)
        if obabel_result.returncode != 0:
            error_text = "\n".join(filter(None, [obabel_result.stderr, obabel_result.stdout]))
            return f"Equilibration failed with error: {error_text}"
        ligand_gro = f"{ligand_name}.gro"
        cmd.append(ligand_name)
        cmd.append(ligand_file)
        cmd.append(ligand_gro)
        print(cmd)

    result = subprocess.run(cmd, cwd=sandbox_dir, stdout=sys.stdout, stderr=sys.stderr, text=True)
    if log_file_path.exists():
        log_gmx_output(f"equil_Gromacs.sh: solvation, ions, minimization (return code {result.returncode}), {log_file_path}",
                       log_file_path.read_text(encoding="utf-8", errors="replace"))

    def read_log(path: Path = log_file_path) -> str:
        if not path.exists():
            return ""
        try:
            return _filter_mdrun_output(path.read_text(encoding="utf-8"))
        except Exception as e:
            return f"Could not read GROMACS log file: {e}"

    if result.returncode != 0:
        return (f"Equilibration script failed with return code {result.returncode}.\n"
                f"--- Full GROMACS Log ---\n"
                f"{read_log()}\n"
                f"--- Shell Script Stderr ---\n"
                f"{result.stderr or 'None captured directly'}")
    if not Path(f"{sandbox_dir}/em.gro").exists():
        return f"Equilibration failed: energy minimization did not produce em.gro.\n--- Full GROMACS Log ---\n{read_log()}"

    # -------------- NVT and NPT in each run directory (sandbox_dir, or replica_1, replica_2, ...) --------------
    run_dirs = prepare_replica_dirs(sandbox_dir, n_replicas)
    reports, summaries = [], []
    for run_dir in run_dirs:
        name = replica_name(run_dir, sandbox_dir)
        run_log = log_file_path if run_dir == Path(sandbox_dir) else run_dir / "gromacs_equil.log"
        report, error = _equilibrate_run(run_dir, run_log, float(md_temp), test, equil_nvt_ps, equil_npt_ps, ionic_conc)
        if error:
            return f"Equilibration failed ({name}): {error}\n--- Full GROMACS Log ---\n{read_log(run_log)}"
        logger.info(f"Equilibration checks ({name}): {report['nvt']['detail']}; {report['npt']['pressure']['detail']}; {report['npt']['density']['detail']}")
        reports.append(report)
        summaries.append(
            f"[{name}] initial velocities from gen_seed {report['gen_seed']}\n"
            f"  NVT ({report['nvt']['length_ps']} ps, {report['nvt']['extensions']} extension(s)): {report['nvt']['detail']}\n"
            f"  NPT ({report['npt']['length_ps']} ps, {report['npt']['extensions']} extension(s)): "
            f"{report['npt']['pressure']['detail']}; {report['npt']['density']['detail']}\n"
            f"  Details saved to {run_dir}/equilibration_checks.json."
        )

    ions = (f"Ions: {float(ionic_conc)} M NaCl added to have a neutral system.\n" if float(ionic_conc) > 0
            else "Ions: Na or Cl ions added to have a neutral system.\n")
    replicas = (f"{len(run_dirs)} independent replicas (folders {', '.join(d.name for d in run_dirs)}) share the minimised system "
                "and start NVT from different random velocities.\n" if len(run_dirs) > 1 else "")
    failed = [replica_name(d, sandbox_dir) for d, r in zip(run_dirs, reports) if not r["passed"]]
    if test:
        header = (f"Equilibration ran in TEST mode: NVT and NPT kept at {equil_nvt_ps} ps without extension. "
                  "The checks below are reported for information only and do not demonstrate equilibration.")
    elif not failed:
        header = "Equilibration ran successfully and passed the temperature, pressure and density checks."
    else:
        header = (f"WARNING: equilibration ran but did NOT pass all checks after the maximum number of extensions ({', '.join(failed)}). "
                  "Report this to the user before relying on the production run; a longer equilibration may be needed.")
    return f"{header}\n{ions}{replicas}" + "\n".join(summaries) + f"\nFull GROMACS output:\n{read_log()}"


def _equilibrate_run(run_dir: Path, log_file: Path, md_temp: float, test: bool, equil_nvt_ps: int, equil_npt_ps: int,
                     ionic_conc: float) -> tuple[dict | None, str | None]:
    """
    NVT (new random velocities) then NPT in run_dir, each checked and extended if needed, starting from em.gro.
    Returns (report, None), or (None, error message) if a GROMACS step did not run. Writes equilibration_checks.json.
    """
    # explicit random seed, recorded for reproducibility, so that every replica starts from different velocities
    seed = random.SystemRandom().randint(1, 2**31 - 1)
    nvt_mdp = run_dir / "nvt.mdp"
    nvt_mdp.write_text(re.sub(r"^gen_seed\s*=.*$", f"gen_seed                = {seed}        ; random seed of this run (initial velocities)",
                              nvt_mdp.read_text(), flags=re.MULTILINE))
    report = {"test": test, "ionic_conc_m": float(ionic_conc), "equil_nvt_ps": equil_nvt_ps, "equil_npt_ps": equil_npt_ps,
              "md_temp": md_temp, "gen_seed": seed}

    # -------------- NVT --------------
    nvt_cmds = [
        ["grompp", "-f", "nvt.mdp", "-c", "em.gro", "-r", "em.gro", "-p", "topol.top", "-o", "nvt.tpr", "-n", "index.ndx", "-maxwarn", "2"],
        ["mdrun", "-v", "-deffnm", "nvt"],
    ]
    for args in nvt_cmds:
        if _run_gmx(run_dir, args, log_file) != 0 or (args[0] == "mdrun" and not (run_dir / "nvt.gro").exists()):
            return None, f"NVT step 'gmx {args[0]}' did not complete."
    _write_energy(run_dir, "nvt.edr", "Temperature", "temperature.xvg", log_file)

    # -------------- NVT check: temperature reached, otherwise extend NVT --------------
    nvt = check_nvt_temperature(run_dir / "temperature.xvg", md_temp)
    nvt_extensions = 0
    while nvt["produced"] and not nvt["passed"] and not test and nvt_extensions < constants.MAX_NVT_EXTENSIONS:
        if not _extend_stage(run_dir, "nvt", log_file):
            return None, "the NVT extension did not run."
        nvt_extensions += 1
        _write_energy(run_dir, "nvt.edr", "Temperature", "temperature.xvg", log_file)
        nvt = check_nvt_temperature(run_dir / "temperature.xvg", md_temp)
    if not nvt["produced"]:
        return None, nvt["detail"]
    report["nvt"] = {**nvt, "extensions": nvt_extensions, "length_ps": equil_nvt_ps + nvt_extensions * constants.EQUIL_EXTENSION_PS}

    # -------------- NPT --------------
    npt_cmds = [
        ["grompp", "-f", "npt.mdp", "-c", "nvt.gro", "-t", "nvt.cpt", "-r", "nvt.gro", "-p", "topol.top", "-o", "npt.tpr", "-n", "index.ndx", "-maxwarn", "2"],
        ["mdrun", "-v", "-deffnm", "npt"],
    ]
    for args in npt_cmds:
        if _run_gmx(run_dir, args, log_file) != 0 or (args[0] == "mdrun" and not (run_dir / "npt.gro").exists()):
            return None, f"NPT step 'gmx {args[0]}' did not complete."

    # -------------- NPT checks: pressure around 1 bar and stabilized density, otherwise extend NPT --------------
    def check_npt():
        _write_energy(run_dir, "npt.edr", "Pressure", "pressure.xvg", log_file)
        _write_energy(run_dir, "npt.edr", "Density", "density.xvg", log_file)
        return check_npt_pressure(run_dir / "pressure.xvg"), check_npt_density(run_dir / "density.xvg")

    pressure, density = check_npt()
    npt_extensions = 0
    while (pressure["produced"] and density["produced"] and not (pressure["passed"] and density["passed"])
           and not test and npt_extensions < constants.MAX_NPT_EXTENSIONS):
        if not _extend_stage(run_dir, "npt", log_file):
            return None, "the NPT extension did not run."
        npt_extensions += 1
        pressure, density = check_npt()
    if not (pressure["produced"] and density["produced"]):
        return None, pressure["detail"] if not pressure["produced"] else density["detail"]
    report["npt"] = {"pressure": pressure, "density": density, "extensions": npt_extensions,
                     "length_ps": equil_npt_ps + npt_extensions * constants.EQUIL_EXTENSION_PS}

    report["passed"] = nvt["passed"] and pressure["passed"] and density["passed"]
    (run_dir / "equilibration_checks.json").write_text(json.dumps(report, indent=2))
    return report, None


def gromacs_production(sandbox_dir: str, input_gro: str, npt_cpt_file: str, md_temp: str, md_duration: str, ligand_name=None,
                       n_replicas: int = 1) -> str:
    """
    Run production MD with GROMACS using prod_Gromacs.sh, in each run directory (one per replica).
    """
    if not ligand_name or str(ligand_name).strip().lower() == "none":
        ligand_name = None

    if ligand_name is not None and ligand_name not in ["XXX", "None", "None_h"]:
        protein_tcoupling = f"Protein_{ligand_name}"
    else:
        protein_tcoupling = "Protein"

    # files are looked up in each run directory
    input_gro, npt_cpt_file = Path(input_gro).name, Path(npt_cpt_file).name

    # ---------- md.mdp file --------------
    nsteps = int(((float(md_duration)) * 1000000) / 2)  # Convert ns to number of steps (2 fs per step)
    duration_ps = int(nsteps)*2/1000
    duration_ns = int(duration_ps)/1000
    md_mdp = f'''title                   = Protein-ligand complex MD simulation
; Run parameters
integrator              = md        ; leap-frog integrator
nsteps                  = {nsteps}   ; 2 * {nsteps} = {duration_ps} ps ({duration_ns} ns)
dt                      = 0.002     ; 2 fs
; Output control
nstenergy               = 50000     ; save energies every 100.0 ps
nstlog                  = 50000     ; update log file every 100.0 ps
nstxout-compressed      = 50000     ; save coordinates every 100.0 ps
; Bond parameters
continuation            = yes       ; continuing from NPT
constraint_algorithm    = lincs     ; holonomic constraints
constraints             = h-bonds   ; bonds to H are constrained
lincs_iter              = 1         ; accuracy of LINCS
lincs_order             = 4         ; also related to accuracy
; Neighbor searching and vdW
cutoff-scheme           = Verlet
ns_type                 = grid      ; search neighboring grid cells
nstlist                 = 20        ; largely irrelevant with Verlet
rlist                   = 1.2
vdwtype                 = cutoff
vdw-modifier            = force-switch
rvdw-switch             = 1.0
rvdw                    = 1.2       ; short-range van der Waals cutoff (in nm)
; Electrostatics
coulombtype             = PME       ; Particle Mesh Ewald for long-range electrostatics
rcoulomb                = 1.2
pme_order               = 4         ; cubic interpolation
fourierspacing          = 0.16      ; grid spacing for FFT
; Temperature coupling
tcoupl                  = V-rescale                     ; modified Berendsen thermostat
tc-grps                 = {protein_tcoupling} Water_and_ions        ; two coupling groups - more accurate
tau_t                   = 0.1   0.1                     ; time constant, in ps
ref_t                   = {float(md_temp)}   {float(md_temp)}                     ; reference temperature, one for each group, in K
; Pressure coupling
pcoupl                  = Parrinello-Rahman             ; pressure coupling is on for NPT
pcoupltype              = isotropic                     ; uniform scaling of box vectors
tau_p                   = 2.0                           ; time constant, in ps
ref_p                   = 1.0                           ; reference pressure, in bar
compressibility         = 4.5e-5                        ; isothermal compressibility of water, bar^-1
; Periodic boundary conditions
pbc                     = xyz       ; 3-D PBC
; Dispersion correction is not used for proteins with the C36 additive FF
DispCorr                = no
; Velocity generation
gen_vel                 = no        ; continuing from NPT equilibration
'''

    # ---------- Run prod_Gromacs.sh script in each run directory --------------
    script = constants.SCRIPTS_DIR / "prod_Gromacs.sh"
    run_dirs = replica_dirs(sandbox_dir, n_replicas)
    outputs = []

    for run_dir in run_dirs:
        name = replica_name(run_dir, sandbox_dir)
        if not (run_dir / input_gro).exists() or not (run_dir / npt_cpt_file).exists():
            return (f"Production script failed with return code 1 ({name}): {input_gro} or {npt_cpt_file} not found in {run_dir}. "
                    "Run gromacs_equil first.")
        (run_dir / "md.mdp").write_text(md_mdp)
        log_file_path = run_dir / "gromacs_production.log"

        cmd = [str(script), input_gro, npt_cpt_file, str(log_file_path)]
        if ligand_name is not None and ligand_name not in ["XXX", "None", "None_h"]:
            cmd.append(ligand_name)
            cmd.append(f"{sandbox_dir}/{ligand_name}.gro")

        result = subprocess.run(cmd, cwd=run_dir, stdout=sys.stdout, stderr=sys.stderr, text=True)

        gromacs_output = ""
        if log_file_path.exists():
            log_gmx_output(f"prod_Gromacs.sh ({name}, return code {result.returncode}), {log_file_path}",
                           log_file_path.read_text(encoding="utf-8", errors="replace"))
            try:
                gromacs_output = _filter_mdrun_output(log_file_path.read_text(encoding="utf-8"))
            except Exception as e:
                gromacs_output = f"Could not read GROMACS log file: {e}"

        if result.returncode != 0 or not (run_dir / "md.gro").exists():
            return (f"Production script failed with return code {result.returncode} ({name}).\n"
                    f"--- Full GROMACS Log ---\n"
                    f"{gromacs_output}\n"
                    f"--- Shell Script Stderr ---\n"
                    f"{result.stderr or 'None captured directly'}")
        outputs.append(f"[{name}]\n{gromacs_output}")

    # stated at the start and at the end: long tool outputs are truncated in the middle
    next_step = ("NEXT STEP: run gromacs_analysis on md.xtc. It computes the stability indicators (RMSD, RMSF, radius of gyration, "
                 "H-bonds) and runs the convergence checks" + (" for every replica" if len(run_dirs) > 1 else "") + ".")
    return (f"Production ran successfully ({duration_ns} ns per replica, {len(run_dirs)} replica(s)).\n{next_step}\n"
            f"Full GROMACS output:\n" + "\n".join(outputs) + f"\n\n{next_step}")


def _check_ligand_integrity(sandbox_dir: str, run_dir: Path, pdb_id: str, ligand_name: str) -> None:
    """Logs whether heavy atoms of the ligand were added or removed during setup (input PDB vs md.gro of run_dir)."""
    logger.info("Checking if the ligand was modified during setup by comparing the original PDB of the ligand (from the input PDB) and final coordinates of the ligand (from md.gro). This is done to ensure that heavy atoms were not removed or added, which would modify the ligand.")

    ligands = defaultdict(list)
    ligands_gro = defaultdict(list)
    ligands_pdb_check = Counter()
    ligands_gro_check = Counter()

    with open(f"{sandbox_dir}/{pdb_id}.pdb", "r") as infile:
        for line in infile:
            if line.startswith("HETATM") and line[17:20].strip() == ligand_name:
                chain = line[21].strip() or "_"
                resnum = int(line[22:26])
                ligands[(chain, resnum)].append(line)

    ligand_pdb_file = f"{run_dir}/{ligand_name}_check.pdb"
    with open(ligand_pdb_file, "w") as outfile:
        first_key = next(iter(ligands))
        outfile.writelines(ligands[first_key])
    logger.info(f"Extracted first occurence of ligand {ligand_name} to {ligand_pdb_file} to check if the ligand was modified during setup.")

    with open(f"{run_dir}/md.gro", "r") as infile:
        ligand_gro_file = f"{run_dir}/{ligand_name}_check.gro"
        for line in infile:
            if line[5:8] == ligand_name and "H" not in line[11:15]:
                resnum = int(line[:5])
                ligands_gro[(resnum)].append(line)
    with open(ligand_gro_file, "w") as outfile:
        first_key = next(iter(ligands_gro))
        atom_lines = ligands_gro[first_key]
        outfile.write("Ligand GRO file\n")
        outfile.write(f"{len(atom_lines)}\n")
        outfile.writelines(atom_lines)
        outfile.write("0.0 0.0 0.0\n")
        outfile.write("Ligand GRO file\n")
    logger.info(f"Extracted ligand {ligand_name} from md.gro to {ligand_gro_file} to check if the ligand was modified during setup.")
    subprocess.run(f"obabel {ligand_gro_file} -O {run_dir}/{ligand_name}_gro_check.pdb", shell=True, check=False)

    #check if the 2 PDB are the same
    with open(f"{run_dir}/{ligand_name}_check.pdb", "r") as pdb_file, open(f"{run_dir}/{ligand_name}_gro_check.pdb", "r") as gro_pdb_file:
        pdb_lines = [line for line in pdb_file if line.startswith("HETATM") or line.startswith("ATOM")]
        gro_pdb_lines = [line for line in gro_pdb_file if line.startswith("HETATM") or line.startswith("ATOM")]

    if len(pdb_lines) != len(gro_pdb_lines):
        logger.info(f"Number of atoms differ between original PDB of the ligand (from {pdb_id}.pdb) and final coordinates of the ligand (from md.gro): {len(pdb_lines)} vs {len(gro_pdb_lines)}")
    else:
        logger.info(f"Number of atoms match between original PDB of the ligand (from {pdb_id}.pdb) and final coordinates of the ligand (from md.gro): {len(pdb_lines)}")

    for line in pdb_lines:
        if line[17:20].strip() == ligand_name:
            atom = line[75:80].strip()
            ligands_pdb_check[atom] += 1

    for line in gro_pdb_lines:
        if line[17:20].strip() == ligand_name:
            atom = line[75:80].strip()
            ligands_gro_check[atom] += 1

    # Compare the counts of each atom type
    if ligands_pdb_check == ligands_gro_check:
        logger.info(f"Atom counts (except hydrogens) match between original PDB of the ligand (from {pdb_id}.pdb) and final coordinates of the ligand (from md.gro).")
    else:
        logger.info(f"Atom counts (except hydrogens) differ between original PDB of the ligand (from {pdb_id}.pdb) and final coordinates of the ligand (from md.gro).")
        logger.info(f"The atoms that the original PDB of the ligand (from {pdb_id}.pdb) and final coordinates of the ligand (from md.gro) have in common are: {ligands_pdb_check & ligands_gro_check}")
        logger.info(f"The difference between the original PDB of the ligand (from {pdb_id}.pdb) and final coordinates of the ligand (from md.gro) is: {ligands_pdb_check - ligands_gro_check}")


def format_analysis_output(sandbox_dir: str, run_dirs: list[Path], reports: list[dict], comparison: dict | None) -> str:
    n = len(run_dirs)
    lengths = [r["trajectory"]["length_ns"] for r in reports if "trajectory" in r]
    length = f"{max(lengths):.3f} ns" if lengths else "unknown length"
    total = f" ({n} x {max(lengths):.3f} = {n * max(lengths):.3f} ns in total)" if lengths and n > 1 else ""
    parts = [
        f"Analysis finished for {n} replica(s). Simulated production time: {length} per replica{total}.",
        "The RMSD (rmsd.xvg, rmsd_xtal.xvg), RMSF (rmsf.xvg), radius of gyration (gyrate.xvg) and hydrogen-bond (hbnum_*.xvg) plots are "
        "STABILITY INDICATORS ONLY: they show whether the structure stays stable, they do NOT establish convergence.",
    ]
    if n == 1:
        parts.append(f"Only one trajectory ({length}) was run. A single short trajectory cannot show convergence: the criteria below can only "
                     "reveal signs of NON-convergence within this trajectory. Independent replicas (--replica) are needed to support a convergence claim.")
    parts.append("Convergence indicators (first half of each run treated as equilibration; convergence_checks.json in each run directory). "
                 "They are indications for the user, not failures of the run:")
    parts += [format_convergence_report(r, replica_name(d, sandbox_dir)) for d, r in zip(run_dirs, reports)]

    if comparison is not None:
        parts.append(f"Comparison of the {n} independent replicas (replica_comparison.json):\n{comparison['detail']}")

    suggest = ("Tell the user which criteria are not met and, if you think a longer run would help, suggest extending the production run "
               "with extend_production (the user will be asked to agree).")
    if n == 1 and reports[0].get("converged"):
        assessment = ("All convergence criteria are met in this single trajectory, but a single trajectory does not demonstrate convergence. "
                      "Do not describe the run as converged; say that the tested observables show no sign of non-convergence within this trajectory.")
    elif n == 1 and not reports[0].get("assessable"):
        assessment = ("Convergence could not be assessed (see above). Do not describe the run as converged. "
                      "If the run is too short, you may suggest extending the production run with extend_production (the user will be asked to agree).")
    elif n == 1:
        assessment = ("Some convergence criteria are not met (see above): this indicates that the production run may not be converged yet. "
                      "This is not a failure of the run. Do not describe it as converged. " + suggest)
    elif comparison and comparison["converged"]:
        assessment = (f"All {n} replicas meet their individual criteria and agree with each other. You may state that the tested observables are "
                      f"converged across {n} independent replicas of {length} (within the criteria above), not that the full conformational ensemble is converged.")
    else:
        if not all(r.get("assessable") for r in reports):
            reason = "at least one replica could not be assessed (see above)"
        elif comparison and not comparison["agreement"]:
            reason = "the replicas do not agree with each other"
        else:
            reason = "some criteria are not met in at least one replica"
        assessment = (f"Convergence is not shown across the {n} replicas: {reason}. This indicates that the simulations may not be converged yet; "
                      "it is not a failure of the runs. Do not describe the simulations as converged. " + suggest)
    parts.append(f"CONVERGENCE ASSESSMENT: {assessment}")
    parts.append("GROMACS output of the analysis: gromacs_analysis.log and gromacs_convergence.log in each run directory.")
    return "\n\n".join(parts)


def gromacs_analysis(sandbox_dir: str,  pdb_id: str, input_xtc: str, ligand_name=None, n_replicas: int = 1) -> str:
    """
    Analyse the production run of each replica with analysis_Gromacs.sh (stability indicators: RMSD, RMSF, radius of
    gyration, H-bonds), then run the convergence checks and, with several replicas, compare the replicas.
    """
    if not ligand_name or str(ligand_name).strip().lower() == "none":
        ligand_name = None
    has_ligand = ligand_name is not None and ligand_name not in ["XXX", "None", "None_h", ""]

    script = constants.SCRIPTS_DIR / "analysis_Gromacs.sh"
    run_dirs = replica_dirs(sandbox_dir, n_replicas)
    reports = []

    for run_dir in run_dirs:
        name = replica_name(run_dir, sandbox_dir)
        log_file_path = run_dir / "gromacs_analysis.log"
        cmd = [str(script), Path(input_xtc).name, str(log_file_path)]
        if has_ligand:
            cmd.append(ligand_name)
            cmd.append(f"{sandbox_dir}/{ligand_name}.gro")

        result = subprocess.run(cmd, cwd=run_dir, stdout=sys.stdout, stderr=sys.stderr, text=True)
        if log_file_path.exists():
            log_gmx_output(f"analysis_Gromacs.sh ({name}, return code {result.returncode}), {log_file_path}",
                           log_file_path.read_text(encoding="utf-8", errors="replace"))

        if result.returncode != 0:
            gromacs_output = log_file_path.read_text(encoding="utf-8") if log_file_path.exists() else ""
            return (f"Analysis script failed with return code {result.returncode} ({name}).\n"
                    f"--- Full GROMACS Log ---\n"
                    f"{gromacs_output}\n"
                    f"--- Shell Script Stderr ---\n"
                    f"{result.stderr or 'None captured directly'}")

        # Check if ligand was not edited during the setup of simulations
        if has_ligand:
            try:
                _check_ligand_integrity(sandbox_dir, run_dir, pdb_id, ligand_name)
            except Exception as e:
                logger.info(f"Ligand integrity check could not be run ({name}): {e}")

        try:
            reports.append(check_production_convergence(run_dir, ligand_name if has_ligand else None, run_dir / "gromacs_convergence.log"))
        except Exception as e:
            # the convergence indicators are informative: an error here is reported, it does not stop the pipeline
            logger.error(f"Convergence checks could not be computed ({name}): {type(e).__name__}: {e}\n{traceback.format_exc()}")
            report = {"run_dir": str(run_dir), "converged": False, "assessable": False,
                      "detail": f"the convergence checks could not be computed ({type(e).__name__}: {e}); see run.log"}
            (run_dir / "convergence_checks.json").write_text(json.dumps(report, indent=2))
            reports.append(report)

    comparison = compare_replicas(run_dirs, reports, Path(sandbox_dir) / "replica_comparison.json") if len(run_dirs) > 1 else None
    return format_analysis_output(sandbox_dir, run_dirs, reports, comparison)


def extend_production(sandbox_dir: str, pdb_id: str, extension_ns: str, reason: str, ligand_name=None, n_replicas: int = 1,
                      test: bool = False) -> str:
    """
    Extends the production run of every replica by extension_ns, ONLY if the user agrees when prompted, then reruns
    gromacs_analysis (stability indicators + convergence checks). Never prompts and never extends in test mode.
    """
    if test:
        return ("Extension refused: this is a test run (--test). The user is not prompted in test mode, so the production run "
                "cannot be extended. Report the convergence checks as they are.")
    try:
        extension_ps = float(extension_ns) * 1000
    except (TypeError, ValueError):
        return f"Extension refused: extension_ns must be a number of nanoseconds, got {extension_ns!r}."
    if extension_ps <= 0:
        return f"Extension refused: extension_ns must be positive, got {extension_ns}."

    run_dirs = replica_dirs(sandbox_dir, n_replicas)
    missing = [str(d) for d in run_dirs if not (d / "md.tpr").exists() or not (d / "md.cpt").exists()]
    if missing:
        return f"Extension failed with return code 1: md.tpr or md.cpt not found in {', '.join(missing)}. Run gromacs_production first."

    print(f"\n[Extension request] The agent suggests extending the production run by {float(extension_ns)} ns "
          f"for each of the {len(run_dirs)} replica(s).\nReason given by the agent: {reason}")
    answer = utils.ask_user("Do you want to extend the production run? (yes/no): ", default="no").strip().lower()
    if answer not in ("yes", "y"):
        logger.info("User declined the production extension.")
        if utils.is_non_interactive():
            return ("Extension not run: this is an unattended run (--no-prompt), nobody can agree to it. Recommend the extension "
                    "in your summary instead and do not call extend_production again.")
        return ("The user declined the extension: the production run was NOT extended. "
                "Do not call extend_production again unless the user explicitly asks for it.")

    for run_dir in run_dirs:
        name = replica_name(run_dir, sandbox_dir)
        log_file = run_dir / "gromacs_production.log"
        for args in (["convert-tpr", "-s", "md.tpr", "-extend", f"{extension_ps:.3f}", "-o", "md.tpr"],
                     ["mdrun", "-v", "-deffnm", "md", "-cpi", "md.cpt"]):
            rc = _run_gmx(run_dir, args, log_file)
            if rc != 0:
                return (f"Extension failed with return code {rc} ({name}, 'gmx {args[0]}').\n"
                        f"--- GROMACS Log ---\n{_filter_mdrun_output(log_file.read_text(encoding='utf-8'))[-5000:]}")
        logger.info(f"Production extended by {extension_ps} ps ({name}).")

    analysis = gromacs_analysis(sandbox_dir, pdb_id, "md.xtc", ligand_name=ligand_name, n_replicas=n_replicas)
    return (f"The user agreed: the production run was extended by {float(extension_ns)} ns for each replica, and the analysis was rerun.\n\n"
            f"{analysis}\n\nIf gmx_MMPBSA was already run, run it again on the extended trajectory.")
