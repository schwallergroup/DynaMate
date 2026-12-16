from pathlib import Path
from typing import Dict, Any
import json
import litellm
from openai import OpenAI

from src.agents.agent import BaseAgent, ToolOutputError
from src import utils
from src import constants
from src.prompts import MD_SYSTEM_PROMPT
from src.tools import tool_schema
from src.constants import MAX_ITERATIONS
from src.tools.replicas import replica_dirs
from src.tools.pdb_tools import (UNCAPPED_WARNING_TAG, METAL_WARNING_TAG, METAL_KEPT_TAG, NONSTANDARD_TAG,
                                 HETEROGEN_COVALENT_TAG, ASSEMBLY_MISMATCH_TAG)
from src.tools.tags import CONSTRUCT_TAG

litellm.drop_params = True 


class MDAgent(BaseAgent):
    ESSENTIAL_STEPS = {
        "prepare_pdb_file_ligand",
        "add_caps",
        "protonate_protein",
        "run_tleap_protein",
        "gromacs_equil",
        "gromacs_production",
        "gromacs_analysis",
    }

    def __init__(
        self,
        model_name,
        temperature,
        sandbox_dir,
        structure_path,
        pdb_id=None,
        ligand_name=None,
        md_temp=None,
        md_duration=None,
        ph=None,
        model_supports_system_messages=True,
        plan: Dict[str, Any] = None,
        post_pipeline_chat: bool = True,
        test_mode: bool = False,
        ionic_conc: float = 0.15,
        n_replicas: int = 1,
        mutation: bool = False,
        mmpbsa: bool = False,
        no_metals: bool = False,
        assembly: bool = False,
        protein_ff: str = constants.DEFAULT_PROTEIN_FF,
        ligand_ff: str = constants.DEFAULT_LIGAND_FF,
    ):
        super().__init__(
            model_name,
            temperature,
            sandbox_dir,
            pdb_id,
            ligand_name,
            md_temp,
            md_duration,
            ph,
            model_supports_system_messages
        )

        self.structure_path = Path(structure_path)
        self.plan = plan
        self.post_pipeline_chat = post_pipeline_chat
        # Test run: NVT and NPT equilibration kept at 10 ps, without extension
        self.test_mode = test_mode
        # NaCl concentration (M) of the ionic environment chosen by the PrepAgent
        self.ionic_conc = ionic_conc
        # Independent replicas (--replica): 1 = single run in the sandbox, otherwise sandbox/replica_<i>
        self.n_replicas = max(1, int(n_replicas))
        # --mutation: the user chooses which engineered mutations of the crystal structure to revert (default: kept)
        self.mutation = mutation
        # --no-metals: every crystal ion is removed, even one the non-bonded model describes well (uniform series)
        self.no_metals = no_metals
        # --assembly: simulate the REMARK 350 biological assembly, not the deposited asymmetric unit
        self.assembly = assembly
        # --protein-ff: Amber protein force field loaded by tleap in run_tleap_protein (read by src/tools/map.py)
        self.protein_ff = protein_ff
        # --ligand-ff: GAFF2 (default) or GAFF, used by param_ligand and run_tleap_ligand (read by src/tools/map.py)
        self.ligand_ff = ligand_ff
        # --mmpbsa: run_gmxMMPBSA is a required step (protein-ligand systems, not in test mode)
        self.mmpbsa = mmpbsa

        self.completed_steps = []
        self.completed_summary = ""
        # set when the protein was protonated without ACE/NME caps (add_caps failed): always reported to the user
        self.capping_warning = None
        self.metal_warning = None
        self.metal_note = None
        self.nonstandard_note = None
        self.construct_tag_note = None
        self.assembly_warning = None
        self.heterogen_warning = None
        # final summary of the run (incl. scientific choices such as protonation states), passed to the AnalysisAgent
        self.final_summary = ""
        self.EXPECTED_FILES_PROTEIN_TEMPLATE = [
            "{pdb_id}.pdb",
            "{pdb_id}_prepared.pdb",
            # add_caps output; if capping failed, the uncapped protein is protonated instead (warning to the user)
            ["{pdb_id}_prepared_capped.pdb", "{pdb_id}_prepared.pdb"],
            ["{pdb_id}_prepared_capped.pqr", "{pdb_id}_prepared.pqr"],
            "{pdb_id}_pdb2pqr.pdb",
            "{pdb_id}.prmtop",
            "{pdb_id}.inpcrd",
            "{pdb_id}_tleap.pdb",
            "topol.top",
            "{pdb_id}_tleap.gro",
            "topol_without_posre.top",
            "em.gro",
            "nvt.gro",
            "nvt.xtc",
            "npt.gro",
            "npt.xtc",
            "temperature.xvg",
            "pressure.xvg",
            "density.xvg",
            "equilibration_checks.json",
            "potential.xvg",
            "md.gro",
            "md.xtc",
            "rmsd.xvg",
            "rmsd_xtal.xvg",
            "rmsf.xvg",
            "gyrate.xvg",
            "hbnum_prot_wat.xvg",
            "hbnum_sidechain.xvg",
            "convergence_checks.json",
        ]
        self.EXPECTED_FILES_TEMPLATE = [
            "{pdb_id}.pdb",
            "{pdb_id}_prepared.pdb",
            ["{ligand_name}.pdb", "{ligand_name}_1.pdb"],
            ["{ligand_name}_h.pdb", "{ligand_name}_1_h.pdb"],
            ["{ligand_name}_h.sdf", "{ligand_name}_1_h.sdf"],
            ["{ligand_name}_h_protonation.json", "{ligand_name}_1_h_protonation.json"],
            # add_caps output; if capping failed, the uncapped protein is protonated instead (warning to the user)
            ["{pdb_id}_prepared_capped.pdb", "{pdb_id}_prepared.pdb"],
            ["{pdb_id}_prepared_capped.pqr", "{pdb_id}_prepared.pqr"],
            "{pdb_id}_pdb2pqr.pdb",
            ["{ligand_name}_h.mol2", "{ligand_name}_1_h.mol2"],
            "{ligand_name}.frcmod",
            "{ligand_name}.prmtop",
            "{ligand_name}.inpcrd",
            "{ligand_name}.lib",
            "{ligand_name}.itp",
            "{ligand_name}.prm",
            "{ligand_name}.gro",
            "{pdb_id}.prmtop",
            "{pdb_id}.inpcrd",
            "{pdb_id}_tleap.pdb",
            "{pdb_id}_tleap.gro",
            "topol.top",
            "topol_without_posre.top",
            "complex.gro",
            "em.gro",
            "nvt.gro",
            "nvt.xtc",
            "npt.gro",
            "npt.xtc",
            "temperature.xvg",
            "pressure.xvg",
            "density.xvg",
            "equilibration_checks.json",
            "potential.xvg",
            "md.gro",
            "md.xtc",
            "rmsd.xvg",
            "rmsd_xtal.xvg",
            "rmsf.xvg",
            "gyrate.xvg",
            "hbnum_prot_lig.xvg",
            "hbnum_prot_wat.xvg",
            "hbnum_sidechain.xvg",
            "convergence_checks.json",
        ]

        # files written in each run directory (sandbox_dir, or sandbox_dir/replica_<i> with several replicas)
        self.RUN_DIR_FILES = {
            "nvt.gro", "nvt.xtc", "npt.gro", "npt.xtc", "temperature.xvg", "pressure.xvg", "density.xvg",
            "equilibration_checks.json", "md.gro", "md.xtc", "rmsd.xvg", "rmsd_xtal.xvg", "rmsf.xvg", "gyrate.xvg",
            "hbnum_prot_lig.xvg", "hbnum_prot_wat.xvg", "hbnum_sidechain.xvg", "convergence_checks.json",
        }

        self.logger.info(f"MDAgent initialized ({self.n_replicas} replica(s)).")

    def _additional_check_for_errors_tool_output(self, tool_name, tool_call):
        if (tool_name in ("gromacs_production", "gromacs_equil", "gromacs_analysis", "extend_production", "run_gmxMMPBSA")) and (
            " failed with return code " in tool_call
        ):
            self.logger.error(f"{tool_call}")
            return False

        if tool_name == "gromacs_equil" and tool_call.startswith("Equilibration failed"):
            self.logger.error(f"{tool_call}")
            return False

        if tool_name in ("run_tleap_protein", "run_tleap_ligand", "param_ligand"):
            if "tleap run failed with error:" in tool_call:
                self.logger.error(f"{tool_call}")
                return False
            
            if "Ligand parameterization failed with error:" in tool_call:
                self.logger.error(f"{tool_call}")
                return False

            if "ParmEd failed:" in tool_call:
                self.logger.error(f"{tool_call}")
                return False

        if tool_name == "prepare_pdb_file_ligand" and "Ligand protonation failed with error:" in tool_call:
            self.logger.error(f"{tool_call}")
            return False

        if tool_name == "set_ligand_protonation" and "Ligand protonation change refused:" in tool_call:
            self.logger.error(f"{tool_call}")
            return False

        if tool_name == "add_caps" and "add_caps failed:" in tool_call:
            self.logger.error(f"{tool_call}")
            return False

        if tool_name == "protonate_protein" and "PDB2PQR failed with error:" in tool_call:
            self.logger.error(f"{tool_call}")
            return False

        return True

    def _reset_pipeline(self):
        from src.agents.agent import _TrackedMessageList
        self.completed_steps = []
        self.messages = _TrackedMessageList()
        self.completed_summary = ""
        self.capping_warning = None
        self.metal_warning = None
        self.metal_note = None
        self.nonstandard_note = None
        self.construct_tag_note = None
        self.assembly_warning = None
        self.heterogen_warning = None

    def _validate_and_setup(self) -> bool:
        if not self.tool_schemas:
            raise NameError("Tool schema is not defined, call setup_tools() first.")

        self._reset_pipeline()

        if not self.structure_path.exists():
            self.logger.error(f"PDB file not found at {self.structure_path}")
            return False

        self.logger.info("=== Starting Molecular Dynamics Workflow ===")

        return True

    def _setup_system_prompt(self) -> None:
        plan_text = json.dumps(self.plan, indent=2) if self.plan else "No plan provided."
        system_prompt_text = MD_SYSTEM_PROMPT.format(
            pdb_path=self.structure_path,
            sandbox_dir=self.sandbox_dir,
            protein_ff=constants.PROTEIN_FORCE_FIELDS[self.protein_ff]["name"],
            ligand_ff=constants.LIGAND_FORCE_FIELDS[self.ligand_ff]["name"],
        )

        system_context = (
            f"{system_prompt_text}\n\n"
            f"Here is the structured preparation plan generated by a specialized scientist:\n"
            f"{plan_text}\n\n"
            f"Use this plan to guide the molecular dynamics workflow. "
            f"Ensure the same parameters (temperature, duration) are respected.\n\n"
            f"Number of independent replicas requested by the user: {self.n_replicas}. "
            + (f"The GROMACS tools handle the replicas automatically (folders replica_1 to replica_{self.n_replicas} in the sandbox): "
               f"call each tool only once.\n" if self.n_replicas > 1 else "A single trajectory is run.\n")
            + ("This is a TEST run (--test): equilibration is shortened, with --mutation engineered mutations are reverted automatically except those clashing with the ligand, gmx_MMPBSA is not run "
               "and the production run cannot be extended.\n" if self.test_mode else "")
            + ("The user requested binding free energies (--mmpbsa): after gromacs_analysis, run run_gmxMMPBSA. It is run even if some "
               "convergence criteria are not met; in that case, tell the user that the binding energy may not be reliable.\n" if self.mmpbsa else "")
            + ("Engineered mutations of the crystal structure: the user chooses which ones to revert (--mutation).\n" if self.mutation
               else "Engineered mutations of the crystal structure are kept (default; they are only reported).\n")
            + ("Metal ions of the crystal structure are ALL removed (--no-metals), including any that DynaMate would "
               "normally keep: the user is comparing several structures and wants them to have the same composition. "
               "Report which ions were removed and that this was asked for, not a limitation.\n" if self.no_metals else "")
            + ("The user asked for the BIOLOGICAL ASSEMBLY (--assembly): prepare_pdb_file_ligand rebuilds the "
               "assembly declared in REMARK 350 before preparing anything, so the structure it hands on has more "
               "(or fewer) chains than the deposited file. This is intended, not an error: do not try to undo it, "
               "and do not treat the extra chains as duplicates to remove. Only the first copy carries the ligand, "
               "so the system has ONE ligand and the other subunits are apo. State in your final summary which "
               "biological assembly was simulated and that only one subunit is occupied.\n" if self.assembly else "")
            + ("UNATTENDED RUN (--no-prompt): nobody can answer questions. Never ask the user anything: make the decisions yourself "
               "following the plan, and justify them in your final summary. Tools that need the user's agreement (extend_production) "
               "are declined automatically.\n" if utils.is_non_interactive() else "")
        )

        system_prompt = {
            "role": "system",
            "content": system_context,
        }

        self.messages.append(system_prompt)
        self.logger.info(f"Completed steps summary:\n{self.completed_summary}")

    @property
    def pipeline_warnings(self) -> list[str]:
        """Warnings that must reach the user whatever the agent writes in its summary."""
        return [w for w in (self.capping_warning, self.metal_warning, self.metal_note, self.nonstandard_note,
                            self.construct_tag_note, self.assembly_warning, self.heterogen_warning) if w]

    def _process_tool_results(self, name, exec_result, remaining_steps):
        # The last successful protonation decides whether the simulated protein is capped
        if name == "protonate_protein" and exec_result["ok"]:
            self.capping_warning = (
                "The protein was NOT capped with ACE and NME (add_caps failed or its output was not used): "
                "truncated chain ends are simulated as charged termini (NH3+/COO-)."
                if UNCAPPED_WARNING_TAG in exec_result["output"] else None
            )
            if self.capping_warning:
                print(f"\n[Warning] {self.capping_warning}")

        # Metal ions of the crystal structure are removed with the other heterogens: never silently
        if name == "prepare_pdb_file_ligand" and exec_result["ok"] and METAL_WARNING_TAG in exec_result["output"]:
            detail = exec_result["output"].split(METAL_WARNING_TAG, 1)[1].split("You MUST tell the user", 1)[0]
            self.metal_warning = ("Metal ions of the crystal structure are NOT part of the simulation: "
                                  + " ".join(detail.split()).lstrip(": "))
            print(f"\n[Warning] {self.metal_warning}")

        if name == "prepare_pdb_file_ligand" and exec_result["ok"] and METAL_KEPT_TAG in exec_result["output"]:
            detail = exec_result["output"].split(METAL_KEPT_TAG, 1)[1].split("They are saved to", 1)[0]
            self.metal_note = ("Metal ions of the crystal structure ARE part of the simulation, with the Amber "
                               "non-bonded 12-6 model (point charge, no bond to the protein): "
                               + " ".join(detail.split()).lstrip(": "))
            print(f"\n[Note] {self.metal_note}")

        # Nonstandard residues (selenomethionine, ...) are replaced by the standard residue they stand for
        if name == "prepare_pdb_file_ligand" and exec_result["ok"] and NONSTANDARD_TAG in exec_result["output"]:
            detail = exec_result["output"].split(NONSTANDARD_TAG, 1)[1].split("Tell the user", 1)[0]
            self.nonstandard_note = ("Nonstandard residues of the crystal structure were substituted, keeping their "
                                     "coordinates: " + " ".join(detail.split()).lstrip(": "))
            print(f"\n[Note] {self.nonstandard_note}")

        # Residues of the expression construct (SEQADV tags) that have no coordinates are not rebuilt: the chains
        # start and end at the native termini instead of at an invented tag
        if name == "prepare_pdb_file_ligand" and exec_result["ok"] and CONSTRUCT_TAG in exec_result["output"]:
            detail = exec_result["output"].split(CONSTRUCT_TAG, 1)[1].split("They are not part of", 1)[0]
            self.construct_tag_note = ("Residues of the expression construct were not modelled, so the chains start "
                                       "and end at the native termini of the protein: "
                                       + " ".join(detail.split()).lstrip(": "))
            print(f"\n[Note] {self.construct_tag_note}")

        # The deposited file is not the biological unit declared in REMARK 350, and --assembly was not given:
        # the oligomeric state that was simulated is not the one the depositor says the protein has
        if name == "prepare_pdb_file_ligand" and exec_result["ok"] and ASSEMBLY_MISMATCH_TAG in exec_result["output"]:
            detail = exec_result["output"].split(ASSEMBLY_MISMATCH_TAG, 1)[1].split("The run was NOT changed", 1)[0]
            self.assembly_warning = ("The simulated oligomeric state is NOT the declared biological unit "
                                     "(--assembly rebuilds it): " + " ".join(detail.split()).lstrip(": "))
            print(f"\n[Warning] {self.assembly_warning}")

        # A heterogen covalently bonded to the protein (an N-linked glycan, a lipid anchor) was deleted with the
        # crystallisation additives: the simulated molecule is not the one in the crystal
        if name == "prepare_pdb_file_ligand" and exec_result["ok"] and HETEROGEN_COVALENT_TAG in exec_result["output"]:
            detail = exec_result["output"].split(HETEROGEN_COVALENT_TAG, 1)[1].split("A covalently attached", 1)[0]
            self.heterogen_warning = ("Groups covalently bonded to the protein are NOT part of the simulation: "
                                      + " ".join(detail.split()).lstrip(": "))
            print(f"\n[Warning] {self.heterogen_warning}")

        if exec_result["ok"]:
            self.completed_steps.append(name)
            self.completed_summary += f"{name} succeeded;\n"

            if name in remaining_steps:
                remaining_steps.remove(name)
        else:
            self.completed_summary += f"{name} failed;\n"

    def _process_tool_results_bfe(self, name, exec_result):
        if exec_result["ok"]:
            self.completed_steps.append(name)
            self.completed_summary += f"{name} succeeded;\n"
        else:
            self.completed_summary += f"{name} failed;\n"

    def _run_agent(self, remaining_steps: list[str]):
        # Inject the task prompt once before the loop
        remaining_steps_string = "\n".join(remaining_steps)
        self.messages.append({
            "role": "user",
            "content": (
                "Execute the molecular dynamics pipeline. The required steps are:\n"
                f"{remaining_steps_string}\n\n"
                "Work through each step in order using the available tools. "
            ),
        })

        # Phase 1: run until the pipeline is successful
        iteration = 0
        while not self._pipeline_successful():
            iteration += 1

            if iteration == MAX_ITERATIONS:
                print(f"\n[Warning] Pipeline has reached {MAX_ITERATIONS} iterations without completing.")
                answer = utils.ask_user("Would you like to quit and get a summary of what went wrong? (yes/no): ", default="yes").strip().lower()
                if answer in ("yes", "y"):
                    self.logger.info(f"User chose to quit after {iteration} iterations.")
                    return

            try:
                response = self._call_llm(self.messages)
                tool_calls = response.tool_calls

                if tool_calls:
                    self.logger.info(f"Iteration {iteration}: {len(tool_calls)} tool call(s)")
                    self.messages.append(response)
                    for tool_call in tool_calls:
                        exec_result = self._process_tool_call(tool_call)
                        self._process_tool_results(tool_call.function.name, exec_result, remaining_steps)
                else:
                    self.messages.append({"role": "assistant", "content": response.content})
                    if response.content:
                        print(f"\nAgent: {response.content}")
                    else:
                        print("\nAgent: I need your input to continue.")
                    user_input = utils.ask_user("You: ", default=utils.NO_USER_MESSAGE).strip()
                    self.messages.append({"role": "user", "content": user_input})

            except Exception as e:
                self.logger.error(str(e))
                self.messages.append({"role": "user", "content": f"An error occurred: {e}"})

        if not self.post_pipeline_chat:
            return

        # Phase 2: pipeline complete — open conversation until user presses Enter to exit
        self.logger.info("Pipeline successful. Entering post-pipeline conversation.")
        self.messages.append({
            "role": "user",
            "content": (
                "The pipeline has completed successfully. Let the user know and report the CONVERGENCE ASSESSMENT of gromacs_analysis. "
                "RMSD, RMSF, radius of gyration and H-bond plots are stability indicators only: never describe the run as converged "
                "unless the assessment allows it. Convergence criteria that are not met are indications, not failures of the run. "
                + ("This was a test run: the production run cannot be extended. " if self.test_mode else
                   "If some convergence criteria are not met and you think a longer production run would help, suggest an extension and "
                   "call extend_production (the user will be asked to agree; never assume the user agreed). ")
                + "Then ask if there is anything else you can help with (e.g. further analysis, binding free energy calculation)."
            ),
        })

        while True:
            try:
                response = self._call_llm(self.messages)
                tool_calls = response.tool_calls

                if tool_calls:
                    self.logger.info(f"Post-pipeline: {len(tool_calls)} tool call(s)")
                    self.messages.append(response)
                    for tool_call in tool_calls:
                        exec_result = self._process_tool_call(tool_call)
                        self._process_tool_results_bfe(tool_call.function.name, exec_result)
                else:
                    self.messages.append({"role": "assistant", "content": response.content})
                    if response.content:
                        print(f"\nAgent: {response.content}")
                    user_input = utils.ask_user("You (press Enter to exit): ").strip()
                    if not user_input:
                        self.logger.info("User exited post-pipeline conversation.")
                        break
                    self.messages.append({"role": "user", "content": user_input})

            except Exception as e:
                self.logger.error(str(e))
                raise


    def _get_initial_steps(self) -> list[str]:
        if self.plan and "plan" in self.plan:
            return [step["step"] for step in self.plan["plan"]]

        return list(self.ESSENTIAL_STEPS)
    
    def _format_expected_files(self, templates):
        values = {
            "pdb_id": self.pdb_id.upper(),
            "ligand_name": self.ligand_name.upper() if self.ligand_name else "",
        }

        formatted = []

        for item in templates:
            if isinstance(item, (list, tuple)):
                formatted.append(
                    [s.format(**values) for s in item]
                )
            else:
                formatted.append(
                    item.format(**values)
                )

        return formatted

    def _resolve_file(self, f):
        if isinstance(f, (list, tuple)):
            for candidate in f:
                path = self.sandbox_dir / candidate
                if path.exists():
                    return candidate
            return f[0]
        return f

    def _pipeline_successful(self) -> bool:
        """Check whether the full MD pipeline completed successfully."""
        expected_files = (
            self._format_expected_files(self.EXPECTED_FILES_TEMPLATE)
            if self.ligand_name
            else self._format_expected_files(self.EXPECTED_FILES_PROTEIN_TEMPLATE)
        )

        missing_or_empty = []

        run_dirs = replica_dirs(self.sandbox_dir, self.n_replicas)

        for f in expected_files:
            resolved = self._resolve_file(f)
            dirs = run_dirs if resolved in self.RUN_DIR_FILES else [self.sandbox_dir]

            for d in dirs:
                path = d / resolved
                if not path.exists() or path.stat().st_size == 0:
                    missing_or_empty.append(str(path.relative_to(self.sandbox_dir)))

        if self.mmpbsa:
            for d in run_dirs:
                path = d / "gmx_MMPBSA" / "FINAL_RESULTS_MMPBSA.dat"
                if not path.exists() or path.stat().st_size == 0:
                    missing_or_empty.append(str(path.relative_to(self.sandbox_dir)))

        if self.n_replicas > 1:
            comparison = self.sandbox_dir / "replica_comparison.json"
            if not comparison.exists() or comparison.stat().st_size == 0:
                missing_or_empty.append(comparison.name)

        if missing_or_empty:
            return False

        return True

    def _generate_and_log_summary(self, success: bool):
        if success:
            self.logger.info("=== MD Pipeline completed successfully ===")
            summary_prompt = (
                "All tools succeeded. Summarize what was accomplished and key output files that can be used for human evaluation of the production run. "
                "Include every scientific choice made during the pipeline and its rationale, because this summary is passed to the agent that interprets "
                "the results: protonation states of the protein (e.g. histidines, active-site residues) and of the ligand (and whether Dimorphite-DL and Open Babel "
                "agreed, or the state was changed with set_ligand_protonation and why), engineered mutations of the crystal structure reverted or kept "
                "(and any warning), ligand parameterisation, capping, ionic environment, "
                "simulation temperature, pH and duration, any deviation from the plan, and any warning (e.g. equilibration checks). "
                "Do not write this summary to any files, just respond with language. Do not call any tool. "
                "If errors occured during the pipeline, explain what the error was and how you fixed it."
            )
            if self.pipeline_warnings:
                summary_prompt += (" IMPORTANT: start the summary with these warnings to the user: "
                                   + " ".join(self.pipeline_warnings))
        else:
            self.logger.error("=== MD Pipeline failed or incomplete ===")
            summary_prompt = "The MD pipeline failed or is incomplete. Summarize what went wrong and what should be investigated further. Do not write this summary to any files, just respond with language. If errors occured during the pipeline, explain what the error was and how you tried to fix it."

        self.messages.append(
            {
                "role": "user",
                "content": summary_prompt,
            }
        )

        try:
            # the model may call a tool first: process it and ask again (at most 3 attempts)
            for _ in range(3):
                summary_response = self._call_llm(self.messages)
                if not summary_response.tool_calls:
                    break
                self.messages.append(summary_response)
                for tool_call in summary_response.tool_calls:
                    self._process_tool_call(tool_call)

            if not summary_response.tool_calls and summary_response.content:
                assistant_message = {"role": "assistant", "content": summary_response.content}
                self.messages.append(assistant_message)
                self.final_summary = summary_response.content
                self.logger.info(f"Final summary for task:\n{summary_response.content}")
            else:
                self.final_summary = f"(No final summary was produced by the MDAgent.) Steps:\n{self.completed_summary}"

            # The capping and metal warnings are always reported, whatever the agent wrote
            for warning in self.pipeline_warnings:
                self.final_summary = f"WARNING: {warning}\n\n{self.final_summary}"
                self.logger.warning(warning)
                print(f"\n[Warning] {warning}")

        except Exception as e:
            self.logger.error(str(e))
            raise

    def setup_tools(self):
        self.tool_schemas = tool_schema.create_tool_schema_md(self.sandbox_dir, self.ligand_name, self.pdb_id, self.ph,
                                                             protein_ff=self.protein_ff, ligand_ff=self.ligand_ff)

    def run(self):
        self._reset_pipeline()

        if not self._validate_and_setup():
            return False

        self._setup_system_prompt()

        remaining_steps = self._get_initial_steps()
        self._run_agent(remaining_steps)

        # _run_agent only returns after the user exits — pipeline is guaranteed successful here
        success = self._pipeline_successful()

        self._generate_and_log_summary(success)
        self._create_logs()
        self._final_log(self.llm_cost)

        return success
