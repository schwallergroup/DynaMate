"""Small GROMACS helpers shared by the equilibration, production, analysis and convergence tools."""
import logging
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np

# Every tool module logs under "src.tools.*". attach_run_log() adds the run.log file handler to "src.tools", so all
# tool messages reach run.log. GROMACS outputs go to "src.tools.gmx_output", which has no console handler of its own:
# they are written to run.log (for debugging) without flooding the terminal.
TOOLS_LOGGER = "src.tools"
gmx_output_logger = logging.getLogger(f"{TOOLS_LOGGER}.gmx_output")
gmx_output_logger.setLevel(logging.INFO)


def attach_run_log(run_log: str | Path) -> None:
    """Writes the messages of all tool modules (and all GROMACS outputs) to run_log as well. Safe to call several times."""
    run_log = Path(run_log).resolve()
    tools_logger = logging.getLogger(TOOLS_LOGGER)
    tools_logger.setLevel(logging.INFO)
    for handler in list(tools_logger.handlers):
        if isinstance(handler, logging.FileHandler):
            if Path(handler.baseFilename) == run_log:
                return
            tools_logger.removeHandler(handler)  # run.log of a previous run in the same process
            handler.close()
    run_log.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(run_log)
    handler.setFormatter(logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s"))
    tools_logger.addHandler(handler)


def compact_gmx_output(text: str) -> str:
    """GROMACS output without the mdrun progress lines (carriage returns) and the quotes."""
    lines = []
    for line in text.splitlines():
        line = line.rsplit("\r", 1)[-1]
        if re.match(r"^\s*(step \d+|imb F|GROMACS reminds you|Back Off! I just backed up)", line):
            continue
        lines.append(line)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines))


def log_gmx_output(title: str, text: str) -> None:
    """Writes a GROMACS output (command or script log) to run.log."""
    gmx_output_logger.info(f"{title}\n{compact_gmx_output(text)}")


def gmx_executable() -> str:
    for exe in ("gmx", "gmx_mpi", "gmx_d"):
        if shutil.which(exe):
            return exe
    return "gmx"


def run_gmx(run_dir: str | Path, args: list[str], log_file: Path, stdin: str | None = None) -> int:
    """
    Runs a GROMACS command in run_dir, appending its output to log_file (and to run.log, see attach_run_log).
    Returns the return code.
    """
    result = subprocess.run([gmx_executable(), *args], cwd=run_dir, input=stdin, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    with open(log_file, "a") as log:
        log.write(result.stdout)
    log_gmx_output(f"gmx {' '.join(args)} (in {run_dir}, return code {result.returncode})", result.stdout)
    return result.returncode


def read_xvg(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Time (ps) and first data column of a GROMACS .xvg file."""
    rows = []
    for line in Path(path).read_text().splitlines():
        if line.strip() and not line.startswith(("#", "@")):
            rows.append([float(x) for x in line.split()[:2]])
    data = np.array(rows).reshape(-1, 2)
    return data[:, 0], data[:, 1]


def read_xvg_ns(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """
    First column (converted to ns when the x axis is a time in ps) and all other columns of a GROMACS .xvg file.
    Only the first data set is read (data after a '&' line is ignored).
    """
    rows, to_ns = [], 1.0
    for line in Path(path).read_text().splitlines():
        if line.startswith("@") and "xaxis" in line and "label" in line and "(ps)" in line:
            to_ns = 1e-3
        if line.startswith("&"):
            break
        if line.strip() and not line.startswith(("#", "@")):
            rows.append([float(x) for x in line.split()])
    if not rows:
        return np.array([]), np.empty((0, 0))
    data = np.array(rows)
    return data[:, 0] * to_ns, data[:, 1:]
