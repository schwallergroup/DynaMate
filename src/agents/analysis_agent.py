"""
AnalysisAgent: interprets the results of the MD pipeline after the MDAgent has run it.

It starts from a fresh, compact context (a digest of the result files and the MDAgent's final summary, which includes
its scientific choices such as protonation states) instead of the MDAgent's long execution history, and only has
read-only tools, write access to analysis.txt, and the user-gated extend_production and run_gmxMMPBSA tools.
The convergence verdict itself is computed in Python (src/tools/convergence.py); this agent interprets and communicates it.
"""
import json
import logging
from pathlib import Path
from typing import Any, Dict

from src.agents.agent import BaseAgent, _TrackedMessageList
from src import utils
from src.prompts import ANALYSIS_SYSTEM_PROMPT
from src.tools import tool_schema
from src.tools.gromacs_tools import format_analysis_output
from src.tools.replicas import replica_dirs, replica_name

# file-only logger (under "src.tools", whose handler writes to run.log): the digest is logged without flooding the terminal
digest_logger = logging.getLogger("src.tools.analysis_digest")
digest_logger.setLevel(logging.INFO)

MAX_DIGEST_CHARACTERS = 30000       # about 7-8k tokens; the digest is normally much shorter
MAX_CONSECUTIVE_TOOL_ROUNDS = 15    # tool rounds without answering the user before the agent is asked to answer

RESULT_FILES = ["equilibration_checks.json", "convergence_checks.json", "rmsd.xvg", "rmsd_xtal.xvg", "rmsf.xvg", "gyrate.xvg",
                "hbnum_mainchain.xvg", "hbnum_sidechain.xvg", "hbnum_prot_wat.xvg", "hbnum_prot_lig.xvg", "conv_ligand_rmsd.xvg",
                "conv_ligand_pocket_dist.xvg", "conv_cluster_size.xvg", "gmx_MMPBSA/FINAL_RESULTS_MMPBSA.dat"]


def _read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def build_results_digest(sandbox_dir: str | Path, n_replicas: int, plan: dict | None, md_summary: str, test_mode: bool) -> str:
    """Compact text digest of the results, built from the files written by the pipeline (no LLM involved)."""
    sandbox_dir = Path(sandbox_dir)
    run_dirs = replica_dirs(sandbox_dir, n_replicas)
    sections = []

    parameters = (plan or {}).get("parameters", {})
    sections.append("## Simulation parameters\n" + json.dumps(parameters, indent=2)
                    + f"\nIndependent replicas: {len(run_dirs)}" + (" (folders " + ", ".join(d.name for d in run_dirs) + ")" if len(run_dirs) > 1 else "")
                    + ("\nTEST RUN (--test): shortened equilibration, no gmx_MMPBSA, no extension." if test_mode else ""))

    sections.append("## Summary of the agent that ran the pipeline (including its scientific choices)\n" + (md_summary or "(not available)"))

    equilibration = []
    for run_dir in run_dirs:
        report = _read_json(run_dir / "equilibration_checks.json")
        name = replica_name(run_dir, sandbox_dir)
        if not report:
            equilibration.append(f"[{name}] equilibration_checks.json not found")
            continue
        equilibration.append(
            f"[{name}] gen_seed {report.get('gen_seed')}; checks {'passed' if report.get('passed') else 'NOT all passed'}"
            + (" (test mode: informative only)" if report.get("test") else "") + "\n"
            f"  NVT ({report['nvt']['length_ps']} ps): {report['nvt']['detail']}\n"
            f"  NPT ({report['npt']['length_ps']} ps): {report['npt']['pressure']['detail']}; {report['npt']['density']['detail']}")
    sections.append("## Equilibration (NVT/NPT)\n" + "\n".join(equilibration))

    reports = [_read_json(d / "convergence_checks.json") or {"assessable": False, "detail": "convergence_checks.json not found"} for d in run_dirs]
    comparison = _read_json(sandbox_dir / "replica_comparison.json") if len(run_dirs) > 1 else None
    if len(run_dirs) > 1 and comparison is None:
        comparison = {"detail": "replica_comparison.json not found", "converged": False, "agreement": False}
    sections.append("## Production run: stability indicators and convergence\n" + format_analysis_output(str(sandbox_dir), run_dirs, reports, comparison))

    mmpbsa = []
    for run_dir in run_dirs:
        stats = _read_json(run_dir / "gmx_MMPBSA" / "mmpbsa_statistics.json")
        if not stats:
            continue
        from src.tools.MMPBSA import _energy_detail  # imported here: MMPBSA imports parmed
        lines = [f"[{replica_name(run_dir, sandbox_dir)}] frames {stats['start_frame']}-{stats['end_frame']} every {stats['interval']} "
                 f"(from {stats['start_ns']:.2f} ns; convergence criteria {'met' if stats.get('converged') else 'NOT met'})"]
        lines += [f"  - {_energy_detail(method, s)}" for method, s in stats["statistics"].items()]
        mmpbsa.append("\n".join(lines))
    between = _read_json(sandbox_dir / "mmpbsa_replica_comparison.json")
    if between:
        mmpbsa += [f"Across replicas: ΔG({m}) = {c['mean']:.2f} ± {c['sem_between_replicas']:.2f} kcal/mol (replica means "
                   f"{', '.join(f'{x:.2f}' for x in c['replica_means'])})" for m, c in between.items()]
    sections.append("## Binding free energy (gmx_MMPBSA)\n" + ("\n".join(mmpbsa) if mmpbsa else "Not computed."))

    files = []
    for run_dir in run_dirs:
        present = [f for f in RESULT_FILES if (run_dir / f).exists()]
        files.append(f"[{replica_name(run_dir, sandbox_dir)}] {run_dir}: " + ", ".join(present))
    sections.append("## Result files\n" + "\n".join(files))

    digest = "\n\n".join(sections)
    if len(digest) > MAX_DIGEST_CHARACTERS:
        half = MAX_DIGEST_CHARACTERS // 2
        digest = f"{digest[:half]}\n... (digest truncated: read the result files for details) ...\n{digest[-half:]}"
    return digest


class AnalysisAgent(BaseAgent):
    READ_ONLY_TOOLS = {"read_file", "grep_file", "list_files", "search_papers", "measure_geometry"}

    def __init__(
        self,
        model_name,
        temperature,
        sandbox_dir,
        pdb_id=None,
        ligand_name=None,
        md_temp=None,
        md_duration=None,
        ph=None,
        model_supports_system_messages=True,
        plan: Dict[str, Any] | None = None,
        md_summary: str = "",
        n_replicas: int = 1,
        test_mode: bool = False,
        ionic_conc: float = 0.15,
        mmpbsa: bool = False,
    ):
        super().__init__(model_name, temperature, sandbox_dir, pdb_id, ligand_name, md_temp, md_duration, ph, model_supports_system_messages)
        self.plan = plan
        self.md_summary = md_summary
        # attributes read by the tools (src/tools/map.py)
        self.n_replicas = max(1, int(n_replicas))
        self.test_mode = test_mode
        self.ionic_conc = ionic_conc
        self.mmpbsa = mmpbsa

        # analysis.txt only; extension and MMPBSA ask the user (never available in test mode, MMPBSA only with a ligand)
        self.allowed_tools = self.READ_ONLY_TOOLS | {"edit_file"}
        # --no-prompt: nobody can agree to an extension or to gmx_MMPBSA (it is run by the MDAgent with --mmpbsa)
        if not test_mode and not utils.is_non_interactive():
            self.allowed_tools.add("extend_production")
            if ligand_name:
                self.allowed_tools.add("run_gmxMMPBSA")

        self.logger.info(f"AnalysisAgent initialized ({self.n_replicas} replica(s), tools: {sorted(self.allowed_tools)}).")

    def setup_tools(self):
        schemas = tool_schema.create_tool_schema_md(self.sandbox_dir, self.ligand_name, self.pdb_id, self.ph)
        self.tool_schemas = [t for t in schemas if t["function"]["name"] in self.allowed_tools]

    def _additional_check_for_errors_tool_output(self, tool_name, tool_call) -> bool:
        return " failed with return code " not in str(tool_call)

    def _reset_pipeline(self) -> None:
        self.messages = _TrackedMessageList()

    def _safe_execute_tool(self, tool_name: str, tool_input: Dict[str, Any]) -> dict:
        if tool_name not in self.allowed_tools:
            return {"ok": False, "output": f"The tool {tool_name} is not available to the analysis agent."}
        if tool_name == "edit_file":
            if not isinstance(tool_input, dict):
                try:
                    tool_input = json.loads(tool_input)
                except Exception:
                    return {"ok": False, "output": f"Invalid tool input format (not a dict): {tool_input}"}
            path = Path(str(tool_input.get("path", "")))
            if path.name != "analysis.txt" or not path.is_absolute() or path.resolve().parent != self.sandbox_dir.resolve():
                return {"ok": False, "output": f"The analysis agent can only write {self.sandbox_dir / 'analysis.txt'} (absolute path)."}
        return super()._safe_execute_tool(tool_name, tool_input)

    def run(self) -> bool:
        if not self.tool_schemas:
            raise NameError("Tool schema is not defined, call setup_tools() first.")
        self._reset_pipeline()

        digest = build_results_digest(self.sandbox_dir, self.n_replicas, self.plan, self.md_summary, self.test_mode)
        self.logger.info(f"AnalysisAgent: results digest built ({len(digest)} characters, written to run.log).")
        digest_logger.info(f"Results digest given to the AnalysisAgent:\n{digest}")
        self.messages.append({"role": "system", "content": ANALYSIS_SYSTEM_PROMPT.format(sandbox_dir=self.sandbox_dir)})
        self.messages.append({
            "role": "user",
            "content": (
                f"Here is the digest of the results of the MD pipeline:\n\n{digest}\n\n"
                f"Write {self.sandbox_dir / 'analysis.txt'}, then present the results to the user"
                + (". This is an UNATTENDED run (--no-prompt): nobody can answer, so do not ask questions; if a longer production run "
                   "would help, recommend it in analysis.txt and in your answer (it cannot be run now)." if utils.is_non_interactive() else
                   ("" if self.test_mode else ", suggesting an extension (extend_production) if some convergence criteria are not met and you think it would help")
                   + ". Then ask if they have questions.")
            ),
        })

        tool_rounds = 0
        while True:
            try:
                response = self._call_llm(self.messages)
            except Exception as e:
                self.logger.error(str(e))
                raise

            if response.tool_calls and tool_rounds < MAX_CONSECUTIVE_TOOL_ROUNDS:
                tool_rounds += 1
                self.logger.info(f"AnalysisAgent: {len(response.tool_calls)} tool call(s)")
                self.messages.append(response)
                for tool_call in response.tool_calls:
                    self._process_tool_call(tool_call)
                continue
            if response.tool_calls:
                # too many tool rounds in a row: ask for an answer (the pending tool calls are not executed)
                self.logger.warning("AnalysisAgent: too many consecutive tool calls, asking it to answer the user.")
                self.messages.append({"role": "user", "content": "Stop calling tools now and answer the user with what you have."})
                tool_rounds = 0
                continue

            tool_rounds = 0
            self.messages.append({"role": "assistant", "content": response.content})
            if response.content:
                print(f"\nAnalysis agent: {response.content}")
            user_input = utils.ask_user("You (press Enter to exit): ").strip()
            if not user_input:
                self.logger.info("User exited the analysis conversation.")
                break
            self.messages.append({"role": "user", "content": user_input})

        self._create_logs()
        self._final_log(self.llm_cost)
        return True
