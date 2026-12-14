import re
import json
import sys
from typing import Dict, Any, List
from pydantic import BaseModel
import litellm
from openai import OpenAI
from src.tools import tool_schema
from src import constants, utils
from src.agents.agent import BaseAgent
from src.prompts import PREP_SYSTEM_PROMPT, PREP_UNATTENDED_NOTE

litellm.drop_params = True


class Tool(BaseModel):
    name: str
    description: str
    parameters: Dict[str, Any]


class PrepAgent(BaseAgent):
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
        ionic_environment=None,
        mmpbsa: bool = False,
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

        self.ionic_environment = ionic_environment
        # --mmpbsa: run_gmxMMPBSA is added as a plan step after gromacs_analysis (protein-ligand systems only)
        self.mmpbsa = mmpbsa
        # --protein-ff: Amber protein force field written in the plan (run_tleap_protein step and parameters)
        self.protein_ff = protein_ff
        # --ligand-ff: GAFF2 (default) or GAFF, written in the plan (param_ligand / run_tleap_ligand steps and parameters)
        self.ligand_ff = ligand_ff
        self.pdb_file_path = None
        self.user_temp = None
        self.agent_plan = ""

        self.logger.info(f"PrepAgent initialized.")

    def setup_tools(self):
        self.tool_schemas = tool_schema.create_tool_schema_prep(self.sandbox_dir)

    def _additional_check_for_errors_tool_output(self, tool_name, tool_call) -> bool:
        # No additional domain-specific checks needed for PrepAgent's tools based on output string
        return True

    def _reset_pipeline(self):
        self.agent_plan = ""

    def _setup_system_prompt(self) -> None:
        system_prompt_text = PREP_SYSTEM_PROMPT.format(
            sandbox_dir=self.sandbox_dir,
        )
        if utils.is_non_interactive():
            system_prompt_text += PREP_UNATTENDED_NOTE

        system_prompt = {
            "role": "system",
            "content": system_prompt_text,
        }

        self.messages.append(system_prompt)

    def _ask_for_system(self):
        """Have the LLM ask the user for the PDB ID and optional ligand, parse via LLM, then confirm."""
        self.messages.append({
            "role": "user",
            "content": "Ask the user what molecular system they would like to simulate (PDB ID or file upload) and whether they have a ligand to include (3-letter code).",
        })
        response = self._call_llm(self.messages)
        self.messages.append({"role": "assistant", "content": response.content})
        print(f"\nAgent: {response.content}")

        while True:
            user_input = input("You: ").strip()
            self.messages.append({"role": "user", "content": user_input})

            parse_messages = [
                {
                    "role": "user",
                    "content": (
                        f"Extract the PDB ID (4-character alphanumeric code) and ligand ID "
                        f"(3-character alphanumeric code, if present) from this user response:\n\n"
                        f"\"{user_input}\"\n\n"
                        f"Reply with only valid JSON in this exact format: "
                        f'{{\"pdb_id\": \"XXXX\", \"ligand\": \"XXX\"}} or '
                        f'{{\"pdb_id\": \"XXXX\", \"ligand\": null}} if no ligand was mentioned.'
                    ),
                }
            ]
            parse_response = self._call_llm(parse_messages)

            try:
                raw = parse_response.content.strip()
                raw = re.sub(r'^```(?:json)?\s*|\s*```$', '', raw, flags=re.MULTILINE).strip()
                extracted = json.loads(raw)
                pdb_id = (extracted.get("pdb_id") or "").strip().upper() or None
                ligand = (extracted.get("ligand") or "").strip().upper() or None
            except (json.JSONDecodeError, AttributeError):
                pdb_id, ligand = None, None

            confirm_parts = [f"PDB ID: {pdb_id or 'not found'}"]
            confirm_parts.append(f"Ligand: {ligand}" if ligand else "Ligand: none")
            print(f"\nAgent: I understood the following — {', '.join(confirm_parts)}. Is that correct? (yes/no)")

            confirmation = input("You: ").strip().lower()
            if confirmation in ("yes", "y"):
                break

            print("Agent: No problem, please provide the PDB ID and ligand again.")

        self.pdb_id = pdb_id
        if self.ligand_name is None:
            self.ligand_name = ligand

    def _get_pdb_file_path(self, prompt):
        # Inject the task prompt once before the loop
        self.messages.append({"role": "user", "content": prompt})

        for _ in range(5):
            response = self._call_llm(self.messages)
            self.logger.info(f"Response: {response.content}")

            tool_calls = response.tool_calls
            if tool_calls:
                self.logger.info(f"Length of tool calls: {len(tool_calls)}")
                self.messages.append(response)
                for tool_call in tool_calls:
                    self._process_tool_call(tool_call)
            else:
                self.messages.append({"role": "assistant", "content": response.content})
                if response.content:
                    print(f"\nAgent: {response.content}")
                user_input = utils.ask_user("You: ", default=utils.NO_USER_MESSAGE).strip()
                if user_input:
                    self.messages.append({"role": "user", "content": user_input})

            pdb_files = list(self.sandbox_dir.glob("*.pdb"))
            if pdb_files:
                return str(pdb_files[0])

        return None

    def _find_ligand(self):
        while True:
            user_input = self.ligand_name

            if not user_input:
                self.logger.info("Defining system without a ligand")
                return

            lig_name = re.search(r"^[A-Z0-9]{3}$", user_input)
            if not lig_name:
                self.logger.error(
                    f"'{user_input}' is not a valid 3-character ligand code. Continuing without a ligand."
                )
                self.ligand_name = None
                return

            self.ligand_name = lig_name.group()
            self.logger.info(f"User requested ligand: {self.ligand_name}")

            lig_found = False
            with open(self.pdb_file_path, "r") as infile:
                for line in infile:
                    if line.startswith("HETATM") and self.ligand_name in line:
                        lig_found = True
                        break

            if lig_found:
                return

            self.logger.error(
                f"Ligand '{self.ligand_name}' not found in {self.pdb_file_path}."
            )
            self.ligand_name = None

    def _find_simulation_temperature(self):
        temperature = self.md_temp

        while temperature is None:
            user_input = "Please pick a suitable temperature (in Kelvins) for running the molecular dynamics simulation. Also provide a rational for why you selected this temperature."
            response = self._prompt_llm(user_input)
            tool_calls = response.tool_calls

            if tool_calls:
                self.logger.info(f"Length of tool calls: {len(tool_calls)}")
                self.messages.append(response)

                for tool_call in tool_calls:
                    self._process_tool_call(tool_call)

            else:
                assistant_message = {"role": "assistant", "content": response.content}
                self.messages.append(assistant_message)
                match = re.search(r"(\d+\.?\d*)\s+K", response.content)
                temperature = float(match.group(1)) if match else 310.0
                self.logger.info(f"Rational for picking simulation temperature {temperature}: {response.content}")

        return temperature

    def _calculate_duration(self):
        duration = self.md_duration

        while duration is None:
            user_input = "Please pick a suitable simulation duration (in nanoseconds) for running a short molecular dynamics of this system. Also provide a rational for why you selected this duration. Note that dynamics simulations of 10 ns take 1 hour to complete, so keep the experiment brief (less than 1 ns duration)."
            response = self._prompt_llm(user_input)
            tool_calls = response.tool_calls

            if tool_calls:
                self.logger.info(f"Length of tool calls: {len(tool_calls)}")
                self.messages.append(response)
                for tool_call in tool_calls:
                    self._process_tool_call(tool_call)
            else:
                assistant_message = {"role": "assistant", "content": response.content}
                self.messages.append(assistant_message)
                matches = re.findall(r"(\d+\.?\d*)\s+ns", response.content)
                duration = float(matches[-1]) if matches else 0.01
                self.logger.info(f"Rational for picking simulation duration {duration}: {response.content}")

        return duration

    def _find_ph(self):
        ph = self.ph

        while ph is None:
            user_input = "Please pick a suitable pH for running the molecular dynamics simulation. Also provide a rational for why you selected this pH. Write the selected value as 'pH X' (e.g. pH 7.4)."
            response = self._prompt_llm(user_input)
            tool_calls = response.tool_calls

            if tool_calls:
                self.logger.info(f"Length of tool calls: {len(tool_calls)}")
                self.messages.append(response)

                for tool_call in tool_calls:
                    self._process_tool_call(tool_call)

            else:
                assistant_message = {"role": "assistant", "content": response.content}
                self.messages.append(assistant_message)
                match = re.search(r"pH\s*(?:of|=|:|is)?\s*(\d+(?:\.\d+)?)", response.content or "")
                ph = float(match.group(1)) if match else 7.0
                self.logger.info(f"Rational for picking simulation pH {ph}: {response.content}")

        return ph

    def _find_ionic_environment(self):
        ionic_environment = self.ionic_environment
        options = ", ".join(f"'{name}' ({conc} M NaCl)" for name, conc in constants.IONIC_ENVIRONMENTS.items())

        while ionic_environment is None:
            user_input = (
                "Please choose the ionic environment of the simulation box. The system is always neutralized with Na+/Cl- counter-ions; "
                f"the options are {options}. Choose 'physiological' for a protein that works at physiological salt (e.g. a human or "
                "mammalian protein in cells or blood), or 'neutral' for a protein from a low-salt environment (e.g. an environmental "
                "protein) where only counter-ions should be added. Also provide a rational for why you selected this environment. "
                "Write the selected option as 'Ionic environment: physiological' or 'Ionic environment: neutral'."
            )
            response = self._prompt_llm(user_input)
            tool_calls = response.tool_calls

            if tool_calls:
                self.logger.info(f"Length of tool calls: {len(tool_calls)}")
                self.messages.append(response)

                for tool_call in tool_calls:
                    self._process_tool_call(tool_call)

            else:
                assistant_message = {"role": "assistant", "content": response.content}
                self.messages.append(assistant_message)
                match = re.search(r"ionic environment\s*:?\s*\**\s*(physiological|neutral)", response.content or "", re.I)
                ionic_environment = match.group(1).lower() if match else constants.DEFAULT_IONIC_ENVIRONMENT
                self.logger.info(f"Rational for picking the ionic environment {ionic_environment}: {response.content}")

        return ionic_environment

    def _generate_plan(self, temperature, duration):
        ff_name = constants.PROTEIN_FORCE_FIELDS[self.protein_ff]["name"]
        lig_ff_name = constants.LIGAND_FORCE_FIELDS[self.ligand_ff]["name"]
        if self.ligand_name:
            steps = [
                {"step": "prepare_pdb_file_ligand", "description": "Clean and preprocess PDB file for protein-ligand system"},
                {"step": "set_ligand_protonation", "description": "Only if prepare_pdb_file_ligand reports a disagreement or an ambiguous ligand protonation state: "
                 "estimate the pKa of each site where the candidate states differ and confirm or change the state (required before param_ligand)."},
                {"step": "add_caps", "description": "Cap truncated chain ends with ACE/NME, leave real termini uncapped."},
                {"step": "protonate_protein", "description": "Protonate the protein at the simulation pH with PDB2PQR (PROPKA)."},
                {"step": "param_ligand", "description": f"Assign ligand partial charges (AM1-BCC) and {lig_ff_name} atom types with antechamber and write the ligand mol2 file."},
                {"step": "run_tleap_ligand", "description": f"Parameterize the ligand with {lig_ff_name} using parmchk2 and tleap, and convert it to GROMACS format (.itp, .prm, .gro)."},
                {"step": "run_tleap_protein", "description": f"Parameterize the protein with {ff_name} using tleap, build topol.top including the ligand and create complex.gro."},
                {"step": "gromacs_equil", "description": "Perform energy minimization and equilibration."},
                {"step": "gromacs_production", "description": "Run production MD simulation."},
                {"step": "gromacs_analysis", "description": "Analyse production MD simulation (stability indicators) and run the convergence checks."},
            ]
            if self.mmpbsa:
                steps.append({"step": "run_gmxMMPBSA", "description": "Compute the MM/PBSA and MM/GBSA binding free energies with gmx_MMPBSA "
                                                                      "(--mmpbsa: run even if some convergence criteria are not met)."})
        else:
            steps = [
                {"step": "prepare_pdb_file_ligand","description": "Clean and preprocess PDB file for protein-only system."},
                {"step": "add_caps", "description": "Cap truncated chain ends with ACE/NME, leave real termini uncapped."},
                {"step": "protonate_protein", "description": "Protonate the protein at the simulation pH with PDB2PQR (PROPKA)."},
                {"step": "run_tleap_protein", "description": f"Parameterize the protein with {ff_name} using tleap and build topol.top."},
                {"step": "gromacs_equil", "description": "Perform energy minimization and equilibration."},
                {"step": "gromacs_production", "description": "Run production MD simulation."},
                {"step": "gromacs_analysis", "description": "Analyse production MD simulation (stability indicators) and run the convergence checks."},
            ]

        plan = {
            "sandbox_dir": str(self.sandbox_dir),
            "pdb_file_path": self.pdb_file_path,
            "ligand": self.ligand_name,
            "plan": steps,
            "parameters": {
                "temperature_k": float(temperature), "duration_ns": float(duration), "ph": float(self.ph),
                "ionic_environment": self.ionic_environment,
                "ionic_conc_m": constants.IONIC_ENVIRONMENTS[self.ionic_environment],
                "protein_force_field": ff_name,
                "water_model": "TIP3P",
                "ligand_force_field": lig_ff_name if self.ligand_name else None,
            },
        }

        return plan

    def run(self):
        self._reset_pipeline()

        if not self.tool_schemas:
            raise NameError("Tool schema is not defined, call setup_tools() first.")

        self._setup_system_prompt()

        interactive = self.pdb_id is None
        if interactive:
            self._ask_for_system()

        if interactive:
            prompt = "Please proceed to fetch and prepare the PDB file for the system we just discussed."
        else:
            prompt = f"Fetch and prepare the PDB file for {self.pdb_id}."

        self.logger.info(f"Starting prep for PDB: {self.pdb_id}, Ligand: {self.ligand_name or 'none'}")
        # --pdb-file: main.py has already copied the local structure into the run directory, nothing to download
        local_pdb = self.sandbox_dir / f"{self.pdb_id}.pdb" if self.pdb_id else None
        if local_pdb is not None and local_pdb.is_file():
            self.logger.info(f"Using the local structure {local_pdb} (--pdb-file), not downloaded from the RCSB")
            self.pdb_file_path = str(local_pdb)
        else:
            self.pdb_file_path = self._get_pdb_file_path(prompt)
        self.logger.info(f"Structure ready: {self.pdb_file_path}")

        self._find_ligand()

        if self.md_temp is None:
            self.md_temp = self._find_simulation_temperature()
        self.logger.info(f"Using simulation temperature: {self.md_temp} K")

        if self.md_duration is None:
            self.md_duration = self._calculate_duration()
        self.logger.info(f"Using simulation duration: {self.md_duration} ns")

        if self.ph is None:
            self.ph = self._find_ph()
        self.logger.info(f"Using simulation pH: {self.ph}")

        if self.ionic_environment is None:
            self.ionic_environment = self._find_ionic_environment()
        self.logger.info(f"Using ionic environment: {self.ionic_environment} ({constants.IONIC_ENVIRONMENTS[self.ionic_environment]} M NaCl)")

        # Build plan steps depending on ligand
        plan = self._generate_plan(self.md_temp, self.md_duration)
        self.agent_plan = json.dumps(plan, indent=2)
        self.logger.info(f"Generated plan: {self.agent_plan}")

        self._create_logs()
        return self.pdb_file_path, self.ligand_name, plan, self.llm_cost
