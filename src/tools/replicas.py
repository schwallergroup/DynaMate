"""
Independent replicas: one folder per replica (replica_1, replica_2, ...) inside the sandbox directory.

All replicas share the solvated, ionised and minimised system (em.gro) and differ from NVT onwards by the random
seed used to generate the initial velocities. With a single replica no sub-folder is created: the sandbox
directory itself is the run directory.

Replicas are run one after the other (never in parallel), so that each mdrun has the GPU and all CPU threads to itself.
"""
import shutil
from pathlib import Path

REPLICA_PREFIX = "replica_"

# files of the minimised system copied to each replica folder (topology, includes, index and parameter files)
_SHARED_SUFFIXES = (".top", ".itp", ".prm", ".ndx", ".mdp")
_SHARED_FILES = ("em.gro", "em.tpr")


def replica_dirs(sandbox_dir: str | Path, n_replicas: int) -> list[Path]:
    """Run directory of each replica: the sandbox directory itself for a single replica, replica_<i> otherwise."""
    sandbox_dir = Path(sandbox_dir)
    if int(n_replicas) <= 1:
        return [sandbox_dir]
    return [sandbox_dir / f"{REPLICA_PREFIX}{i}" for i in range(1, int(n_replicas) + 1)]


def replica_name(run_dir: Path, sandbox_dir: str | Path) -> str:
    return "single run" if Path(run_dir) == Path(sandbox_dir) else Path(run_dir).name


def prepare_replica_dirs(sandbox_dir: str | Path, n_replicas: int) -> list[Path]:
    """
    Creates (or recreates) the replica folders and copies the minimised system into each of them.
    Returns the run directories (only the sandbox directory for a single replica).
    """
    sandbox_dir = Path(sandbox_dir)
    run_dirs = replica_dirs(sandbox_dir, n_replicas)
    if run_dirs == [sandbox_dir]:
        return run_dirs

    shared = [f for f in sandbox_dir.iterdir()
              if f.is_file() and not f.name.startswith("#") and (f.suffix in _SHARED_SUFFIXES or f.name in _SHARED_FILES)]
    for run_dir in run_dirs:
        if run_dir.exists():
            shutil.rmtree(run_dir)  # leftovers of a previous equilibration attempt of this run
        run_dir.mkdir(parents=True)
        for f in shared:
            shutil.copy2(f, run_dir / f.name)
    return run_dirs
