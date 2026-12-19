from __future__ import annotations

import csv
import hashlib
import io
import json
import sqlite3
import zipfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

import pandas as pd


SCHEMA_VERSION = 3


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def connection(path: str | Path) -> Iterator[sqlite3.Connection]:
    database = Path(path)
    database.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(database, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA journal_mode=WAL")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_database(path: str | Path) -> None:
    with connection(path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS schema_meta (
                version INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS campaigns (
                campaign_uuid TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                mode TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                dataset_hash TEXT NOT NULL,
                dataset_path TEXT NOT NULL,
                schema_json TEXT NOT NULL,
                weights_json TEXT NOT NULL,
                config_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS batches (
                batch_uuid TEXT PRIMARY KEY,
                campaign_uuid TEXT NOT NULL REFERENCES campaigns(campaign_uuid),
                iteration INTEGER NOT NULL,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                UNIQUE(campaign_uuid, iteration)
            );
            CREATE TABLE IF NOT EXISTS batch_items (
                batch_uuid TEXT NOT NULL REFERENCES batches(batch_uuid),
                object_id TEXT NOT NULL,
                reservation_order INTEGER NOT NULL,
                mu REAL,
                u REAL,
                diversity REAL,
                norm_u REAL,
                norm_d REAL,
                norm_p REAL,
                score REAL,
                status TEXT NOT NULL,
                measurement REAL,
                measured_at TEXT,
                feature_json TEXT NOT NULL,
                PRIMARY KEY(batch_uuid, object_id)
            );
            CREATE TABLE IF NOT EXISTS audit (
                event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                campaign_uuid TEXT NOT NULL REFERENCES campaigns(campaign_uuid),
                event_time TEXT NOT NULL,
                event_type TEXT NOT NULL,
                payload_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS programs (
                program_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                target TEXT,
                indication TEXT,
                mechanism_goal TEXT,
                route TEXT,
                objectives_json TEXT NOT NULL,
                thresholds_json TEXT NOT NULL,
                budgets_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS compounds (
                compound_id TEXT PRIMARY KEY,
                standardized_structure TEXT,
                structure_version TEXT,
                aliases_json TEXT NOT NULL,
                provenance_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS program_compounds (
                program_id TEXT NOT NULL REFERENCES programs(program_id),
                compound_id TEXT NOT NULL REFERENCES compounds(compound_id),
                status TEXT NOT NULL,
                expert_decision TEXT,
                decision_reason TEXT,
                PRIMARY KEY(program_id,compound_id)
            );
            CREATE TABLE IF NOT EXISTS assays (
                assay_id TEXT PRIMARY KEY,
                compound_id TEXT NOT NULL REFERENCES compounds(compound_id),
                endpoint TEXT NOT NULL,
                target TEXT,
                protocol TEXT,
                units TEXT NOT NULL,
                relation TEXT NOT NULL,
                value REAL,
                source TEXT,
                measured_at TEXT,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS formulations (
                formulation_id TEXT PRIMARY KEY,
                compound_id TEXT NOT NULL REFERENCES compounds(compound_id),
                composition_json TEXT NOT NULL,
                process_json TEXT NOT NULL,
                route TEXT,
                feasibility TEXT,
                provenance_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS formulation_results (
                result_id TEXT PRIMARY KEY,
                formulation_id TEXT NOT NULL REFERENCES formulations(formulation_id),
                endpoint TEXT NOT NULL,
                units TEXT NOT NULL,
                value REAL NOT NULL,
                protocol TEXT,
                replicate TEXT,
                source TEXT,
                measured_at TEXT,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS proposals (
                proposal_id TEXT PRIMARY KEY,
                program_id TEXT NOT NULL REFERENCES programs(program_id),
                object_id TEXT NOT NULL,
                experiment_type TEXT NOT NULL,
                rationale TEXT NOT NULL,
                estimate_json TEXT,
                cost REAL,
                cost_unit TEXT,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS campaign_events (
                event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                program_id TEXT NOT NULL REFERENCES programs(program_id),
                actor TEXT NOT NULL,
                action TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                event_time TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS deleted_campaigns (
                deletion_id INTEGER PRIMARY KEY AUTOINCREMENT,
                campaign_uuid TEXT NOT NULL,
                campaign_json TEXT NOT NULL,
                recovery_path TEXT,
                deleted_at TEXT NOT NULL
            );
            """
        )
        current = conn.execute("SELECT version FROM schema_meta LIMIT 1").fetchone()
        if current is None:
            conn.execute("INSERT INTO schema_meta(version) VALUES (?)", (SCHEMA_VERSION,))
        elif int(current["version"]) < SCHEMA_VERSION:
            conn.execute("UPDATE schema_meta SET version=?", (SCHEMA_VERSION,))
        elif int(current["version"]) > SCHEMA_VERSION:
            raise RuntimeError(f"Unsupported ActiveLearn-ED database schema {current['version']}.")


def append_audit(conn: sqlite3.Connection, campaign_uuid: str, event_type: str, payload: dict) -> None:
    conn.execute(
        "INSERT INTO audit(campaign_uuid,event_time,event_type,payload_json) VALUES (?,?,?,?)",
        (campaign_uuid, utc_now(), event_type, json.dumps(payload, ensure_ascii=False, sort_keys=True)),
    )


def query_frame(path: str | Path, sql: str, parameters: tuple = ()) -> pd.DataFrame:
    with connection(path) as conn:
        return pd.read_sql_query(sql, conn, params=parameters)


def _excel_safe(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    dangerous = ("=", "+", "-", "@")
    for column in result.select_dtypes(include=["object", "string"]).columns:
        result[column] = result[column].map(
            lambda value: f"'{value}" if isinstance(value, str) and value.startswith(dangerous) else value
        )
    return result


def export_campaign_zip(database: str | Path, campaign_uuid: str) -> bytes:
    with connection(database) as conn:
        campaign = conn.execute(
            "SELECT * FROM campaigns WHERE campaign_uuid=?", (campaign_uuid,)
        ).fetchone()
        if campaign is None:
            raise KeyError(f"Unknown campaign {campaign_uuid}")
        batches = pd.read_sql_query(
            "SELECT * FROM batches WHERE campaign_uuid=? ORDER BY iteration", conn, params=(campaign_uuid,)
        )
        items = pd.read_sql_query(
            """SELECT i.* FROM batch_items i JOIN batches b ON b.batch_uuid=i.batch_uuid
               WHERE b.campaign_uuid=? ORDER BY b.iteration,i.reservation_order""",
            conn,
            params=(campaign_uuid,),
        )
        audit = pd.read_sql_query(
            "SELECT * FROM audit WHERE campaign_uuid=? ORDER BY event_id", conn, params=(campaign_uuid,)
        )
    dataset_path = Path(campaign["dataset_path"])
    manifest = {
        "format": "ActiveLearn-ED campaign archive",
        "schema_version": SCHEMA_VERSION,
        "exported_at": utc_now(),
        "campaign_uuid": campaign_uuid,
        "dataset_hash": campaign["dataset_hash"],
    }
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("manifest.json", json.dumps(manifest, indent=2))
        archive.writestr("campaign.json", json.dumps(dict(campaign), indent=2))
        archive.writestr(
            "state.json",
            json.dumps(
                {
                    "batches": json.loads(batches.to_json(orient="records")),
                    "batch_items": json.loads(items.to_json(orient="records")),
                    "audit": json.loads(audit.to_json(orient="records")),
                },
                ensure_ascii=False,
            ),
        )
        archive.writestr("batches.csv", _excel_safe(batches).to_csv(index=False, quoting=csv.QUOTE_MINIMAL))
        archive.writestr("batch_items.csv", _excel_safe(items).to_csv(index=False, quoting=csv.QUOTE_MINIMAL))
        archive.writestr("audit.csv", _excel_safe(audit).to_csv(index=False, quoting=csv.QUOTE_MINIMAL))
        archive.writestr("dataset.csv", dataset_path.read_bytes())
    return output.getvalue()


def _nullable(value):
    return None if pd.isna(value) else value


def import_campaign_zip(
    database: str | Path,
    storage_root: str | Path,
    archive_bytes: bytes,
) -> str:
    """Restore a portable campaign archive without extracting untrusted paths."""
    try:
        archive = zipfile.ZipFile(io.BytesIO(archive_bytes), "r")
    except zipfile.BadZipFile as exc:
        raise ValueError("The uploaded file is not a valid ZIP archive.") from exc
    required = {
        "manifest.json",
        "campaign.json",
        "batches.csv",
        "batch_items.csv",
        "audit.csv",
        "dataset.csv",
    }
    if not required.issubset(archive.namelist()):
        missing = ", ".join(sorted(required.difference(archive.namelist())))
        raise ValueError(f"Campaign archive is incomplete; missing: {missing}")
    manifest = json.loads(archive.read("manifest.json"))
    if int(manifest.get("schema_version", -1)) not in (1, 2, SCHEMA_VERSION):
        raise ValueError("The campaign archive uses an unsupported schema version.")
    campaign = json.loads(archive.read("campaign.json"))
    campaign_uuid = str(campaign.get("campaign_uuid", "")).strip()
    if not campaign_uuid:
        raise ValueError("The campaign archive has no UUID.")
    dataset_bytes = archive.read("dataset.csv")
    dataset_hash = hashlib.sha256(dataset_bytes).hexdigest()
    if dataset_hash != campaign.get("dataset_hash") or dataset_hash != manifest.get("dataset_hash"):
        raise ValueError("Dataset checksum mismatch: the archive may be corrupted.")
    if "state.json" in archive.namelist():
        state = json.loads(archive.read("state.json"))
        batches = pd.DataFrame(state.get("batches", []))
        items = pd.DataFrame(state.get("batch_items", []))
        audit = pd.DataFrame(state.get("audit", []))
    else:  # compatibility with the first portable archive format
        batches = pd.read_csv(io.BytesIO(archive.read("batches.csv")))
        items = pd.read_csv(io.BytesIO(archive.read("batch_items.csv")))
        audit = pd.read_csv(io.BytesIO(archive.read("audit.csv")))

    init_database(database)
    destination = Path(storage_root) / campaign_uuid
    with connection(database) as conn:
        exists = conn.execute(
            "SELECT 1 FROM campaigns WHERE campaign_uuid=?", (campaign_uuid,)
        ).fetchone()
        if exists is not None:
            raise ValueError(f"Campaign {campaign_uuid} already exists in this database.")
        if destination.exists():
            raise ValueError(f"Campaign storage already exists for {campaign_uuid}.")
        destination.mkdir(parents=True, exist_ok=False)
        dataset_path = destination / "dataset.csv"
        dataset_path.write_bytes(dataset_bytes)
        conn.execute(
            """INSERT INTO campaigns(
                campaign_uuid,name,mode,created_at,updated_at,dataset_hash,dataset_path,
                schema_json,weights_json,config_json
            ) VALUES (?,?,?,?,?,?,?,?,?,?)""",
            (
                campaign_uuid,
                campaign["name"],
                campaign["mode"],
                campaign["created_at"],
                campaign["updated_at"],
                dataset_hash,
                str(dataset_path),
                campaign["schema_json"],
                campaign["weights_json"],
                campaign["config_json"],
            ),
        )
        for row in batches.to_dict("records"):
            conn.execute(
                """INSERT INTO batches(
                    batch_uuid,campaign_uuid,iteration,status,created_at,updated_at
                ) VALUES (?,?,?,?,?,?)""",
                tuple(
                    _nullable(row[column])
                    for column in (
                        "batch_uuid",
                        "campaign_uuid",
                        "iteration",
                        "status",
                        "created_at",
                        "updated_at",
                    )
                ),
            )
        item_columns = (
            "batch_uuid",
            "object_id",
            "reservation_order",
            "mu",
            "u",
            "diversity",
            "norm_u",
            "norm_d",
            "norm_p",
            "score",
            "status",
            "measurement",
            "measured_at",
            "feature_json",
        )
        for row in items.to_dict("records"):
            conn.execute(
                f"INSERT INTO batch_items({','.join(item_columns)}) VALUES ({','.join('?' for _ in item_columns)})",
                tuple(_nullable(row[column]) for column in item_columns),
            )
        for row in audit.to_dict("records"):
            conn.execute(
                "INSERT INTO audit(campaign_uuid,event_time,event_type,payload_json) VALUES (?,?,?,?)",
                tuple(
                    _nullable(row[column])
                    for column in ("campaign_uuid", "event_time", "event_type", "payload_json")
                ),
            )
    return campaign_uuid

