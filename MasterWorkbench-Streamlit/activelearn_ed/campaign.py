from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from .acquisition import greedy_acquisition
from .distance import GowerSpec
from .features import validate_generic_frame
from .models import fit_forest_ensemble
from .persistence import append_audit, connection, init_database, query_frame, utc_now
from .schemas import AcquisitionWeights, BatchStatus, CampaignMode, EnsembleConfig, GenericSchema, Objective


class CampaignService:
    def __init__(self, database: str | Path, storage_root: str | Path):
        self.database = Path(database)
        self.storage_root = Path(storage_root)
        self.storage_root.mkdir(parents=True, exist_ok=True)
        init_database(self.database)

    def create(
        self,
        frame: pd.DataFrame,
        schema: GenericSchema,
        name: str,
        weights: AcquisitionWeights,
        mode: CampaignMode = CampaignMode.PROSPECTIVE,
        ensemble: EnsembleConfig | None = None,
    ) -> str:
        errors = validate_generic_frame(frame, schema)
        if errors:
            raise ValueError(" ".join(errors))
        campaign_uuid = str(uuid.uuid4())
        campaign_dir = self.storage_root / campaign_uuid
        campaign_dir.mkdir(parents=True, exist_ok=False)
        dataset_path = campaign_dir / "dataset.csv"
        frame.to_csv(dataset_path, index=False)
        dataset_hash = hashlib.sha256(dataset_path.read_bytes()).hexdigest()
        now = utc_now()
        ensemble = ensemble or EnsembleConfig()
        with connection(self.database) as conn:
            conn.execute(
                """INSERT INTO campaigns(
                    campaign_uuid,name,mode,created_at,updated_at,dataset_hash,dataset_path,
                    schema_json,weights_json,config_json
                ) VALUES (?,?,?,?,?,?,?,?,?,?)""",
                (
                    campaign_uuid,
                    name.strip(),
                    mode.value,
                    now,
                    now,
                    dataset_hash,
                    str(dataset_path),
                    json.dumps(asdict(schema)),
                    json.dumps(weights.as_dict()),
                    json.dumps(asdict(ensemble)),
                ),
            )
            append_audit(
                conn,
                campaign_uuid,
                "campaign_created",
                {
                    "dataset_hash": dataset_hash,
                    "rows": len(frame),
                    "measured": int(pd.to_numeric(frame[schema.endpoint_column], errors="coerce").notna().sum()),
                    "mode": mode.value,
                },
            )
        return campaign_uuid

    def list_campaigns(self) -> pd.DataFrame:
        return query_frame(
            self.database,
            "SELECT campaign_uuid,name,mode,created_at,updated_at,dataset_hash FROM campaigns ORDER BY created_at DESC",
        )

    def get_campaign(self, campaign_uuid: str) -> dict:
        with connection(self.database) as conn:
            row = conn.execute(
                "SELECT * FROM campaigns WHERE campaign_uuid=?", (campaign_uuid,)
            ).fetchone()
        if row is None:
            raise KeyError(f"Unknown campaign {campaign_uuid}")
        result = dict(row)
        result["schema"] = json.loads(result.pop("schema_json"))
        result["weights"] = json.loads(result.pop("weights_json"))
        result["config"] = json.loads(result.pop("config_json"))
        return result

    def schema_for(self, campaign_uuid: str) -> GenericSchema:
        """Return the validated domain schema stored with a campaign."""
        return self._schema(self.get_campaign(campaign_uuid))

    def batches(self, campaign_uuid: str) -> pd.DataFrame:
        return query_frame(
            self.database,
            """SELECT batch_uuid,iteration,status,created_at,updated_at
               FROM batches WHERE campaign_uuid=? ORDER BY iteration""",
            (campaign_uuid,),
        )

    def batch_items(self, campaign_uuid: str) -> pd.DataFrame:
        return query_frame(
            self.database,
            """SELECT b.iteration,b.status AS batch_status,i.*
               FROM batches b JOIN batch_items i ON i.batch_uuid=b.batch_uuid
               WHERE b.campaign_uuid=? ORDER BY b.iteration,i.reservation_order""",
            (campaign_uuid,),
        )

    def _schema(self, campaign: dict) -> GenericSchema:
        raw = campaign["schema"]
        return GenericSchema(
            id_column=raw["id_column"],
            endpoint_column=raw["endpoint_column"],
            numeric_features=tuple(raw.get("numeric_features", [])),
            categorical_features=tuple(raw.get("categorical_features", [])),
            objective=Objective(raw.get("objective", Objective.MAXIMIZE.value)),
            endpoint_unit=raw.get("endpoint_unit", ""),
            group_column=raw.get("group_column"),
        )

    def load_dataset(self, campaign_uuid: str) -> pd.DataFrame:
        campaign = self.get_campaign(campaign_uuid)
        schema = self._schema(campaign)
        frame = pd.read_csv(campaign["dataset_path"])
        measurements = query_frame(
            self.database,
            """SELECT i.object_id,i.measurement FROM batch_items i
               JOIN batches b ON b.batch_uuid=i.batch_uuid
               WHERE b.campaign_uuid=? AND i.measurement IS NOT NULL""",
            (campaign_uuid,),
        )
        if not measurements.empty:
            mapping = dict(zip(measurements["object_id"].astype(str), measurements["measurement"]))
            object_ids = frame[schema.id_column].astype(str)
            frame.loc[object_ids.isin(mapping), schema.endpoint_column] = object_ids.map(mapping)
        return frame

    def open_batch(self, campaign_uuid: str) -> pd.DataFrame:
        return query_frame(
            self.database,
            """SELECT b.batch_uuid,b.iteration,b.status,b.created_at,
                      i.object_id,i.reservation_order,i.mu,i.u,i.diversity,
                      i.norm_u,i.norm_d,i.norm_p,i.score,i.status AS item_status,
                      i.measurement,i.measured_at,i.feature_json
               FROM batches b JOIN batch_items i ON i.batch_uuid=b.batch_uuid
               WHERE b.campaign_uuid=? AND b.status IN ('proposed','booked')
               ORDER BY b.iteration DESC,i.reservation_order""",
            (campaign_uuid,),
        )

    def propose(self, campaign_uuid: str, batch_size: int = 5) -> pd.DataFrame:
        if not self.open_batch(campaign_uuid).empty:
            raise ValueError("Close or cancel the current batch before creating another proposal.")
        campaign = self.get_campaign(campaign_uuid)
        schema = self._schema(campaign)
        weights = AcquisitionWeights(
            campaign["weights"]["uncertainty"],
            campaign["weights"]["diversity"],
            campaign["weights"]["predicted"],
        )
        config = EnsembleConfig(**campaign["config"])
        frame = self.load_dataset(campaign_uuid)
        endpoint = pd.to_numeric(frame[schema.endpoint_column], errors="coerce")
        labelled = frame.loc[np.isfinite(endpoint)].copy().reset_index(drop=True)
        previously_batched = query_frame(
            self.database,
            """SELECT DISTINCT i.object_id FROM batch_items i JOIN batches b ON b.batch_uuid=i.batch_uuid
               WHERE b.campaign_uuid=? AND b.status!='cancelled'""",
            (campaign_uuid,),
        )
        excluded = set(previously_batched.get("object_id", pd.Series(dtype=str)).astype(str))
        candidate_mask = ~np.isfinite(endpoint) & ~frame[schema.id_column].astype(str).isin(excluded)
        candidates = frame.loc[candidate_mask].copy().reset_index(drop=True)
        if candidates.empty:
            raise ValueError("No eligible unmeasured candidates remain.")
        ensemble = fit_forest_ensemble(labelled, schema, config)
        mean, uncertainty = ensemble.predict(candidates)
        distance_spec = GowerSpec.fit(
            frame.loc[:, schema.feature_columns],
            schema.numeric_features,
            schema.categorical_features,
        )
        proposal = greedy_acquisition(
            candidates[schema.id_column],
            candidates.loc[:, schema.feature_columns],
            labelled.loc[:, schema.feature_columns],
            mean,
            uncertainty,
            distance_spec,
            weights,
            batch_size=batch_size,
            objective=schema.objective,
            iteration=self._next_iteration(campaign_uuid),
        )
        if proposal.empty:
            raise ValueError("No candidate has a defined diversity distance to the labelled set.")
        batch_uuid = str(uuid.uuid4())
        now = utc_now()
        candidate_index = candidates.set_index(candidates[schema.id_column].astype(str), drop=False)
        with connection(self.database) as conn:
            conn.execute(
                "INSERT INTO batches(batch_uuid,campaign_uuid,iteration,status,created_at,updated_at) VALUES (?,?,?,?,?,?)",
                (batch_uuid, campaign_uuid, int(proposal["iteration"].iloc[0]), BatchStatus.PROPOSED.value, now, now),
            )
            for row in proposal.to_dict("records"):
                feature_payload = candidate_index.loc[str(row["object_id"]), list(schema.feature_columns)].to_dict()
                conn.execute(
                    """INSERT INTO batch_items(
                        batch_uuid,object_id,reservation_order,mu,u,diversity,norm_u,norm_d,norm_p,score,
                        status,feature_json
                    ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (
                        batch_uuid,
                        str(row["object_id"]),
                        int(row["reservation_order"]),
                        row["mu"], row["u"], row["diversity"], row["norm_u"], row["norm_d"], row["norm_p"], row["score"],
                        BatchStatus.PROPOSED.value,
                        json.dumps(feature_payload, default=str),
                    ),
                )
            append_audit(conn, campaign_uuid, "batch_proposed", {"batch_uuid": batch_uuid, "items": proposal.to_dict("records")})
            conn.execute(
                "UPDATE campaigns SET updated_at=? WHERE campaign_uuid=?",
                (now, campaign_uuid),
            )
        proposal.insert(0, "batch_uuid", batch_uuid)
        return proposal

    def _next_iteration(self, campaign_uuid: str) -> int:
        with connection(self.database) as conn:
            row = conn.execute(
                "SELECT COALESCE(MAX(iteration),0)+1 AS next_iteration FROM batches WHERE campaign_uuid=?",
                (campaign_uuid,),
            ).fetchone()
        return int(row["next_iteration"])

    def book(self, batch_uuid: str) -> None:
        now = utc_now()
        with connection(self.database) as conn:
            batch = conn.execute("SELECT * FROM batches WHERE batch_uuid=?", (batch_uuid,)).fetchone()
            if batch is None or batch["status"] != BatchStatus.PROPOSED.value:
                raise ValueError("Only a proposed batch can be booked.")
            conn.execute("UPDATE batches SET status=?,updated_at=? WHERE batch_uuid=?", (BatchStatus.BOOKED.value, now, batch_uuid))
            conn.execute("UPDATE batch_items SET status=? WHERE batch_uuid=?", (BatchStatus.BOOKED.value, batch_uuid))
            append_audit(conn, batch["campaign_uuid"], "batch_booked", {"batch_uuid": batch_uuid})
            conn.execute(
                "UPDATE campaigns SET updated_at=? WHERE campaign_uuid=?",
                (now, batch["campaign_uuid"]),
            )

    def cancel(self, batch_uuid: str) -> None:
        """Cancel a proposal before it is booked, preserving it in the audit."""
        now = utc_now()
        with connection(self.database) as conn:
            batch = conn.execute("SELECT * FROM batches WHERE batch_uuid=?", (batch_uuid,)).fetchone()
            if batch is None or batch["status"] != BatchStatus.PROPOSED.value:
                raise ValueError("Only an unbooked proposal can be cancelled.")
            conn.execute(
                "UPDATE batches SET status=?,updated_at=? WHERE batch_uuid=?",
                (BatchStatus.CANCELLED.value, now, batch_uuid),
            )
            conn.execute(
                "UPDATE batch_items SET status=? WHERE batch_uuid=?",
                (BatchStatus.CANCELLED.value, batch_uuid),
            )
            append_audit(conn, batch["campaign_uuid"], "batch_cancelled", {"batch_uuid": batch_uuid})
            conn.execute(
                "UPDATE campaigns SET updated_at=? WHERE campaign_uuid=?",
                (now, batch["campaign_uuid"]),
            )

    def add_measurements(self, batch_uuid: str, measurements: pd.DataFrame) -> None:
        required = {"object_id", "measurement"}
        if not required.issubset(measurements.columns):
            raise ValueError("Measurements require object_id and measurement columns.")
        now = utc_now()
        with connection(self.database) as conn:
            batch = conn.execute("SELECT * FROM batches WHERE batch_uuid=?", (batch_uuid,)).fetchone()
            if batch is None or batch["status"] != BatchStatus.BOOKED.value:
                raise ValueError("Measurements are accepted only for a booked batch.")
            campaign_row = conn.execute(
                "SELECT schema_json FROM campaigns WHERE campaign_uuid=?", (batch["campaign_uuid"],)
            ).fetchone()
            schema_payload = json.loads(campaign_row["schema_json"])
            is_ee = str(schema_payload.get("endpoint_column", "")).strip().casefold() in {
                "ee",
                "encapsulation efficiency",
            }
            allowed = {
                row["object_id"]: row["measurement"]
                for row in conn.execute(
                    "SELECT object_id,measurement FROM batch_items WHERE batch_uuid=?", (batch_uuid,)
                )
            }
            payload: list[dict[str, float | str]] = []
            for row in measurements.to_dict("records"):
                object_id = str(row["object_id"])
                if object_id not in allowed:
                    raise ValueError(f"Unknown or unbooked object ID: {object_id}")
                value = float(row["measurement"])
                if not np.isfinite(value):
                    raise ValueError(f"Measurement for {object_id} is not finite.")
                if is_ee and not 0 <= value <= 100:
                    raise ValueError(f"EE measurement for {object_id} must be between 0 and 100%.")
                previous = allowed[object_id]
                if previous is not None and not np.isclose(float(previous), value):
                    raise ValueError(f"Conflicting duplicate measurement for {object_id}.")
                if previous is not None:
                    continue
                conn.execute(
                    "UPDATE batch_items SET measurement=?,measured_at=?,status=? WHERE batch_uuid=? AND object_id=?",
                    (value, now, BatchStatus.MEASURED.value, batch_uuid, object_id),
                )
                payload.append({"object_id": object_id, "measurement": value})
            remaining = conn.execute(
                "SELECT COUNT(*) AS n FROM batch_items WHERE batch_uuid=? AND measurement IS NULL", (batch_uuid,)
            ).fetchone()["n"]
            if int(remaining) == 0:
                conn.execute(
                    "UPDATE batches SET status=?,updated_at=? WHERE batch_uuid=?",
                    (BatchStatus.MEASURED.value, now, batch_uuid),
                )
            append_audit(conn, batch["campaign_uuid"], "measurements_imported", {"batch_uuid": batch_uuid, "values": payload, "remaining": int(remaining)})
            conn.execute(
                "UPDATE campaigns SET updated_at=? WHERE campaign_uuid=?",
                (now, batch["campaign_uuid"]),
            )

    def close_partial(self, batch_uuid: str) -> None:
        now = utc_now()
        with connection(self.database) as conn:
            batch = conn.execute("SELECT * FROM batches WHERE batch_uuid=?", (batch_uuid,)).fetchone()
            if batch is None or batch["status"] != BatchStatus.BOOKED.value:
                raise ValueError("Only a booked batch can be closed partially.")
            conn.execute(
                "UPDATE batches SET status=?,updated_at=? WHERE batch_uuid=?",
                (BatchStatus.CLOSED_PARTIAL.value, now, batch_uuid),
            )
            append_audit(conn, batch["campaign_uuid"], "batch_closed_partial", {"batch_uuid": batch_uuid})
            conn.execute(
                "UPDATE campaigns SET updated_at=? WHERE campaign_uuid=?",
                (now, batch["campaign_uuid"]),
            )

    def audit(self, campaign_uuid: str) -> pd.DataFrame:
        return query_frame(
            self.database,
            "SELECT event_id,event_time,event_type,payload_json FROM audit WHERE campaign_uuid=? ORDER BY event_id",
            (campaign_uuid,),
        )

    def delete_campaign(self, campaign_uuid: str) -> Path | None:
        """Delete database records and move campaign files to a recoverable local trash folder."""
        campaign = self.get_campaign(campaign_uuid)
        storage_root = self.storage_root.resolve()
        campaign_directory = (self.storage_root / campaign_uuid).resolve()
        if campaign_directory.parent != storage_root or campaign_directory.name != campaign_uuid:
            raise ValueError("Refusing to delete a campaign outside the configured storage root.")
        recovery_root = (self.storage_root.parent / "trash").resolve()
        recovery_root.mkdir(parents=True, exist_ok=True)
        suffix = utc_now().replace(":", "-").replace("+", "_")
        recovery_path = recovery_root / f"{campaign_uuid}-{suffix}"
        moved = False
        try:
            with connection(self.database) as conn:
                conn.execute(
                    """INSERT INTO deleted_campaigns(
                        campaign_uuid,campaign_json,recovery_path,deleted_at
                    ) VALUES (?,?,?,?)""",
                    (
                        campaign_uuid,
                        json.dumps(campaign, ensure_ascii=False, sort_keys=True),
                        str(recovery_path) if campaign_directory.exists() else None,
                        utc_now(),
                    ),
                )
                conn.execute(
                    "DELETE FROM batch_items WHERE batch_uuid IN (SELECT batch_uuid FROM batches WHERE campaign_uuid=?)",
                    (campaign_uuid,),
                )
                conn.execute("DELETE FROM batches WHERE campaign_uuid=?", (campaign_uuid,))
                conn.execute("DELETE FROM audit WHERE campaign_uuid=?", (campaign_uuid,))
                conn.execute("DELETE FROM campaigns WHERE campaign_uuid=?", (campaign_uuid,))
                if campaign_directory.exists():
                    campaign_directory.replace(recovery_path)
                    moved = True
        except Exception:
            if moved and recovery_path.exists() and not campaign_directory.exists():
                recovery_path.replace(campaign_directory)
            raise
        return recovery_path if moved else None

