from __future__ import annotations

import csv
import io
import json
import uuid
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from .features import pki_from_ki_nm
from .persistence import SCHEMA_VERSION, _excel_safe, connection, init_database, query_frame, utc_now


def _json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


class ProgramService:
    """Persistent linked pharmaceutical-program registry with strict foreign keys."""

    def __init__(self, database: str | Path):
        self.database = Path(database)
        init_database(self.database)

    def _event(self, conn, program_id: str, action: str, payload: dict, actor: str = "user") -> None:
        conn.execute(
            "INSERT INTO campaign_events(program_id,actor,action,payload_json,event_time) VALUES (?,?,?,?,?)",
            (program_id, actor, action, _json(payload), utc_now()),
        )

    def create_program(
        self,
        name: str,
        *,
        target: str = "",
        indication: str = "",
        mechanism_goal: str = "",
        route: str = "",
        objectives: dict | None = None,
        thresholds: dict | None = None,
        budgets: dict | None = None,
    ) -> str:
        if not name.strip():
            raise ValueError("Program name is required.")
        program_id = str(uuid.uuid4())
        now = utc_now()
        with connection(self.database) as conn:
            conn.execute(
                """INSERT INTO programs(
                    program_id,name,target,indication,mechanism_goal,route,
                    objectives_json,thresholds_json,budgets_json,created_at,updated_at
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    program_id,
                    name.strip(),
                    target.strip(),
                    indication.strip(),
                    mechanism_goal.strip(),
                    route.strip(),
                    _json(objectives or {}),
                    _json(thresholds or {}),
                    _json(budgets or {}),
                    now,
                    now,
                ),
            )
            self._event(conn, program_id, "program_created", {"name": name, "target": target, "route": route})
        return program_id

    def list_programs(self) -> pd.DataFrame:
        return query_frame(
            self.database,
            "SELECT program_id,name,target,indication,mechanism_goal,route,created_at,updated_at FROM programs ORDER BY created_at DESC",
        )

    def get_program(self, program_id: str) -> dict:
        with connection(self.database) as conn:
            row = conn.execute("SELECT * FROM programs WHERE program_id=?", (program_id,)).fetchone()
        if row is None:
            raise KeyError(f"Unknown program {program_id}")
        result = dict(row)
        for field in ("objectives_json", "thresholds_json", "budgets_json"):
            result[field.removesuffix("_json")] = json.loads(result.pop(field))
        return result

    def add_compound(
        self,
        program_id: str,
        compound_id: str,
        *,
        standardized_structure: str = "",
        structure_version: str = "",
        aliases: list[str] | None = None,
        provenance: dict | None = None,
        status: str = "active",
    ) -> None:
        compound_id = compound_id.strip()
        if not compound_id:
            raise ValueError("Compound ID is required.")
        with connection(self.database) as conn:
            program = conn.execute("SELECT 1 FROM programs WHERE program_id=?", (program_id,)).fetchone()
            if program is None:
                raise KeyError(f"Unknown program {program_id}")
            existing = conn.execute("SELECT * FROM compounds WHERE compound_id=?", (compound_id,)).fetchone()
            if existing is None:
                conn.execute(
                    """INSERT INTO compounds(
                        compound_id,standardized_structure,structure_version,aliases_json,provenance_json,created_at
                    ) VALUES (?,?,?,?,?,?)""",
                    (
                        compound_id,
                        standardized_structure or None,
                        structure_version or None,
                        _json(aliases or []),
                        _json(provenance or {}),
                        utc_now(),
                    ),
                )
            elif standardized_structure and existing["standardized_structure"] not in (None, standardized_structure):
                raise ValueError(
                    "Compound ID already exists with a different structure; salts/stereoisomers are not merged automatically."
                )
            conn.execute(
                "INSERT INTO program_compounds(program_id,compound_id,status) VALUES (?,?,?)",
                (program_id, compound_id, status),
            )
            self._event(conn, program_id, "compound_linked", {"compound_id": compound_id, "status": status})

    def compounds(self, program_id: str) -> pd.DataFrame:
        frame = query_frame(
            self.database,
            """SELECT pc.program_id,c.compound_id,c.standardized_structure,c.structure_version,
                      c.aliases_json,c.provenance_json,pc.status,pc.expert_decision,pc.decision_reason
               FROM program_compounds pc JOIN compounds c ON c.compound_id=pc.compound_id
               WHERE pc.program_id=? ORDER BY c.compound_id""",
            (program_id,),
        )
        if frame.empty:
            return frame
        assays = self.assays(program_id)
        for endpoint in ("Ki", "functional"):
            frame[f"{endpoint}_state"] = "unknown"
        frame["pKi_measured"] = np.nan
        for index, compound in frame.iterrows():
            current = assays.loc[assays["compound_id"] == compound["compound_id"]]
            valid_ki = current.loc[
                current["endpoint"].astype(str).str.casefold().eq("ki")
                & current["relation"].eq("=")
                & current["units"].astype(str).str.casefold().eq("nm")
                & current["value"].notna()
                & current["value"].gt(0)
            ]
            if not valid_ki.empty:
                frame.loc[index, "Ki_state"] = "measured"
                frame.loc[index, "pKi_measured"] = float(
                    np.median([pki_from_ki_nm(value) for value in valid_ki["value"]])
                )
            functional = current.loc[
                ~current["endpoint"].astype(str).str.casefold().isin({"ki", "pki"})
                & current["value"].notna()
            ]
            if not functional.empty:
                frame.loc[index, "functional_state"] = "measured"
        return frame

    def add_assay(
        self,
        program_id: str,
        compound_id: str,
        assay_id: str,
        endpoint: str,
        units: str,
        relation: str,
        *,
        value: float | None = None,
        target: str = "",
        protocol: str = "",
        source: str = "",
        measured_at: str = "",
    ) -> None:
        if value is not None and not np.isfinite(float(value)):
            raise ValueError("Assay value must be finite when supplied.")
        with connection(self.database) as conn:
            linked = conn.execute(
                "SELECT 1 FROM program_compounds WHERE program_id=? AND compound_id=?",
                (program_id, compound_id),
            ).fetchone()
            if linked is None:
                raise ValueError("The assay compound is not linked to this program.")
            conn.execute(
                """INSERT INTO assays(
                    assay_id,compound_id,endpoint,target,protocol,units,relation,value,source,measured_at,created_at
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    assay_id,
                    compound_id,
                    endpoint,
                    target or None,
                    protocol or None,
                    units,
                    relation,
                    value,
                    source or None,
                    measured_at or None,
                    utc_now(),
                ),
            )
            self._event(
                conn,
                program_id,
                "assay_added",
                {"assay_id": assay_id, "compound_id": compound_id, "endpoint": endpoint, "measured": value is not None},
            )

    def assays(self, program_id: str) -> pd.DataFrame:
        return query_frame(
            self.database,
            """SELECT a.* FROM assays a JOIN program_compounds pc ON pc.compound_id=a.compound_id
               WHERE pc.program_id=? ORDER BY a.created_at""",
            (program_id,),
        )

    def add_formulation(
        self,
        program_id: str,
        formulation_id: str,
        compound_id: str,
        *,
        composition: dict,
        process: dict,
        route: str = "",
        feasibility: str = "unknown",
        provenance: dict | None = None,
    ) -> None:
        with connection(self.database) as conn:
            linked = conn.execute(
                "SELECT 1 FROM program_compounds WHERE program_id=? AND compound_id=?",
                (program_id, compound_id),
            ).fetchone()
            if linked is None:
                raise ValueError("A formulation cannot point to a missing or different compound.")
            conn.execute(
                """INSERT INTO formulations(
                    formulation_id,compound_id,composition_json,process_json,route,feasibility,provenance_json,created_at
                ) VALUES (?,?,?,?,?,?,?,?)""",
                (
                    formulation_id,
                    compound_id,
                    _json(composition),
                    _json(process),
                    route or None,
                    feasibility,
                    _json(provenance or {}),
                    utc_now(),
                ),
            )
            self._event(
                conn,
                program_id,
                "formulation_added",
                {"formulation_id": formulation_id, "compound_id": compound_id, "feasibility": feasibility},
            )

    def formulations(self, program_id: str) -> pd.DataFrame:
        frame = query_frame(
            self.database,
            """SELECT f.* FROM formulations f JOIN program_compounds pc ON pc.compound_id=f.compound_id
               WHERE pc.program_id=? ORDER BY f.formulation_id""",
            (program_id,),
        )
        if frame.empty:
            return frame
        results = self.formulation_results(program_id)
        frame["EE_state"] = "unknown"
        frame["release_state"] = "unknown"
        frame["EE_measured"] = np.nan
        for index, formulation in frame.iterrows():
            current = results.loc[results["formulation_id"] == formulation["formulation_id"]]
            ee = current.loc[current["endpoint"].astype(str).str.casefold().isin({"ee", "encapsulation efficiency"})]
            if not ee.empty:
                frame.loc[index, "EE_state"] = "measured"
                frame.loc[index, "EE_measured"] = float(ee["value"].median())
            release = current.loc[current["endpoint"].astype(str).str.contains("release", case=False, na=False)]
            if not release.empty:
                frame.loc[index, "release_state"] = "measured"
        return frame

    def add_formulation_result(
        self,
        program_id: str,
        formulation_id: str,
        result_id: str,
        endpoint: str,
        units: str,
        value: float,
        *,
        protocol: str = "",
        replicate: str = "",
        source: str = "",
        measured_at: str = "",
    ) -> None:
        numeric = float(value)
        if not np.isfinite(numeric):
            raise ValueError("Formulation result must be finite.")
        if endpoint.strip().casefold() in {"ee", "encapsulation efficiency"} and not 0 <= numeric <= 100:
            raise ValueError("EE must be in the range 0–100%.")
        with connection(self.database) as conn:
            valid = conn.execute(
                """SELECT 1 FROM formulations f JOIN program_compounds pc ON pc.compound_id=f.compound_id
                   WHERE f.formulation_id=? AND pc.program_id=?""",
                (formulation_id, program_id),
            ).fetchone()
            if valid is None:
                raise ValueError("Unknown formulation for this program.")
            conn.execute(
                """INSERT INTO formulation_results(
                    result_id,formulation_id,endpoint,units,value,protocol,replicate,source,measured_at,created_at
                ) VALUES (?,?,?,?,?,?,?,?,?,?)""",
                (
                    result_id,
                    formulation_id,
                    endpoint,
                    units,
                    numeric,
                    protocol or None,
                    replicate or None,
                    source or None,
                    measured_at or None,
                    utc_now(),
                ),
            )
            self._event(
                conn,
                program_id,
                "formulation_result_added",
                {"result_id": result_id, "formulation_id": formulation_id, "endpoint": endpoint, "units": units},
            )

    def formulation_results(self, program_id: str) -> pd.DataFrame:
        return query_frame(
            self.database,
            """SELECT r.* FROM formulation_results r
               JOIN formulations f ON f.formulation_id=r.formulation_id
               JOIN program_compounds pc ON pc.compound_id=f.compound_id
               WHERE pc.program_id=? ORDER BY r.created_at""",
            (program_id,),
        )

    def next_experiments(self, program_id: str) -> tuple[pd.DataFrame, pd.DataFrame]:
        compounds = self.compounds(program_id)
        molecular: list[dict[str, object]] = []
        for row in compounds.to_dict("records"):
            if row["Ki_state"] != "measured":
                molecular.append(
                    {
                        "object_id": row["compound_id"],
                        "experiment": "Ki binding assay",
                        "state": "affinity requires measurement",
                        "rationale": "Potency is missing or predicted only; verify it experimentally.",
                    }
                )
            elif row["functional_state"] != "measured":
                molecular.append(
                    {
                        "object_id": row["compound_id"],
                        "experiment": "functional activity assay",
                        "state": "measured affinity; mechanism requires verification",
                        "rationale": "Measured binding does not establish agonism, antagonism, or efficacy.",
                    }
                )
        formulations = self.formulations(program_id)
        formulation_queue: list[dict[str, object]] = []
        for row in formulations.to_dict("records"):
            if row["EE_state"] != "measured":
                formulation_queue.append(
                    {
                        "object_id": row["formulation_id"],
                        "compound_id": row["compound_id"],
                        "experiment": "prepare and measure EE",
                        "state": "EE unknown",
                        "rationale": "The formulation identity is verified, but EE has not been measured.",
                    }
                )
            elif row["release_state"] != "measured":
                formulation_queue.append(
                    {
                        "object_id": row["formulation_id"],
                        "compound_id": row["compound_id"],
                        "experiment": "release study",
                        "state": "EE measured; overall quality still requires evaluation",
                        "rationale": "High EE does not demonstrate release, stability, safety, or efficacy.",
                    }
                )
        return pd.DataFrame(molecular), pd.DataFrame(formulation_queue)

    def events(self, program_id: str) -> pd.DataFrame:
        return query_frame(
            self.database,
            "SELECT event_id,event_time,actor,action,payload_json FROM campaign_events WHERE program_id=? ORDER BY event_id",
            (program_id,),
        )

    def export_zip(self, program_id: str) -> bytes:
        program = self.get_program(program_id)
        tables = {
            "compounds.csv": self.compounds(program_id),
            "assays.csv": self.assays(program_id),
            "formulations.csv": self.formulations(program_id),
            "formulation_results.csv": self.formulation_results(program_id),
            "events.csv": self.events(program_id),
        }
        output = io.BytesIO()
        with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr(
                "manifest.json",
                _json(
                    {
                        "format": "ActiveLearn-ED linked pharmaceutical program",
                        "schema_version": SCHEMA_VERSION,
                        "program_id": program_id,
                        "exported_at": utc_now(),
                    }
                ),
            )
            archive.writestr("program.json", json.dumps(program, indent=2, ensure_ascii=False))
            for name, frame in tables.items():
                archive.writestr(
                    name,
                    _excel_safe(frame).to_csv(index=False, quoting=csv.QUOTE_MINIMAL),
                )
        return output.getvalue()
