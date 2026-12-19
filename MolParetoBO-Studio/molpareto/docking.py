"""Local AutoDock Vina integration and persistent receptor registry."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence
from uuid import uuid4

from rdkit import Chem
from rdkit.Chem import AllChem


RECEPTOR_EXTENSIONS = {".pdb", ".pdbqt"}
DEFAULT_CENTER = (0.0, 0.0, 0.0)
DEFAULT_SIZE = (20.0, 20.0, 20.0)


def _slug(value: str) -> str:
    normalized = re.sub(r"[^A-Za-z0-9._-]+", "-", value.strip()).strip("-._")
    return normalized[:64] or "target"


def _triplet(values: Sequence[float], *, positive: bool = False) -> list[float]:
    if len(values) != 3:
        raise ValueError("Expected exactly three coordinates.")
    result = [float(value) for value in values]
    if positive and any(value <= 0 for value in result):
        raise ValueError("Every search-box dimension must be greater than zero.")
    return result


def _looks_like_structure(content: bytes) -> bool:
    head = content[:2_000_000].decode("utf-8", errors="ignore")
    return any(line.startswith(("ATOM  ", "HETATM")) for line in head.splitlines())


def _write_manifest(
    manifest_path: Path,
    *,
    target_id: str,
    name: str,
    receptor_file: str,
    center: Sequence[float],
    size: Sequence[float],
    notes: str = "",
) -> None:
    manifest = {
        "id": target_id,
        "name": name.strip() or target_id,
        "receptor_file": receptor_file,
        "center": _triplet(center),
        "size": _triplet(size, positive=True),
        "notes": notes.strip(),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def save_target_upload(
    target_root: Path,
    *,
    original_filename: str,
    content: bytes,
    display_name: str = "",
    center: Sequence[float] = DEFAULT_CENTER,
    size: Sequence[float] = DEFAULT_SIZE,
    notes: str = "",
) -> dict[str, Any]:
    """Persist one uploaded receptor and add it to the local target registry."""

    suffix = Path(original_filename).suffix.lower()
    if suffix not in RECEPTOR_EXTENSIONS:
        raise ValueError("Only PDB and PDBQT receptor files are supported.")
    if not content:
        raise ValueError("The uploaded receptor is empty.")
    if not _looks_like_structure(content):
        raise ValueError("The file does not contain recognizable ATOM/HETATM records.")

    name = display_name.strip() or Path(original_filename).stem
    digest = hashlib.sha256(content).hexdigest()[:10]
    target_id = f"{_slug(name)}-{digest}"
    target_dir = target_root / target_id
    target_dir.mkdir(parents=True, exist_ok=True)
    receptor_path = target_dir / f"receptor{suffix}"
    receptor_path.write_bytes(content)
    _write_manifest(
        target_dir / "target.json",
        target_id=target_id,
        name=name,
        receptor_file=receptor_path.name,
        center=center,
        size=size,
        notes=notes,
    )
    return next(target for target in discover_targets(target_root) if target["id"] == target_id)


def _target_from_manifest(manifest_path: Path) -> dict[str, Any] | None:
    try:
        metadata = json.loads(manifest_path.read_text(encoding="utf-8"))
        receptor_path = (manifest_path.parent / str(metadata["receptor_file"])).resolve()
        receptor_path.relative_to(manifest_path.parent.resolve())
        if not receptor_path.is_file() or receptor_path.suffix.lower() not in RECEPTOR_EXTENSIONS:
            return None
        center = _triplet(metadata.get("center", DEFAULT_CENTER))
        size = _triplet(metadata.get("size", DEFAULT_SIZE), positive=True)
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
        return None
    return {
        "id": str(metadata.get("id") or _slug(receptor_path.stem)),
        "name": str(metadata.get("name") or receptor_path.stem),
        "path": str(receptor_path),
        "format": receptor_path.suffix.lower().lstrip(".").upper(),
        "ready": receptor_path.suffix.lower() == ".pdbqt",
        "center": center,
        "size": size,
        "notes": str(metadata.get("notes") or ""),
        "manifest_path": str(manifest_path.resolve()),
        "source": "registry",
    }


def discover_targets(target_root: Path) -> list[dict[str, Any]]:
    """Return registry targets plus receptor files copied directly into the folder."""

    target_root.mkdir(parents=True, exist_ok=True)
    targets: list[dict[str, Any]] = []
    registered_paths: set[Path] = set()
    registered_ids: set[str] = set()

    for manifest_path in sorted(target_root.rglob("*.json")):
        target = _target_from_manifest(manifest_path)
        if target is None:
            continue
        resolved = Path(target["path"]).resolve()
        if resolved in registered_paths:
            continue
        registered_paths.add(resolved)
        registered_ids.add(str(target["id"]))
        targets.append(target)

    for receptor_path in sorted(target_root.rglob("*")):
        if not receptor_path.is_file() or receptor_path.suffix.lower() not in RECEPTOR_EXTENSIONS:
            continue
        resolved = receptor_path.resolve()
        if resolved in registered_paths:
            continue
        relative = receptor_path.relative_to(target_root).as_posix()
        digest = hashlib.sha1(relative.encode("utf-8")).hexdigest()[:8]
        target_id = f"{_slug(receptor_path.stem)}-{digest}"
        while target_id in registered_ids:
            target_id = f"{target_id}-local"
        registered_ids.add(target_id)
        targets.append(
            {
                "id": target_id,
                "name": receptor_path.stem.replace("_", " "),
                "path": str(resolved),
                "format": receptor_path.suffix.lower().lstrip(".").upper(),
                "ready": receptor_path.suffix.lower() == ".pdbqt",
                "center": list(DEFAULT_CENTER),
                "size": list(DEFAULT_SIZE),
                "notes": "Discovered from the local targets folder.",
                "manifest_path": "",
                "source": "filesystem",
            }
        )

    return sorted(targets, key=lambda item: (not bool(item["ready"]), str(item["name"]).lower()))


def update_target_box(target: dict[str, Any], center: Sequence[float], size: Sequence[float]) -> None:
    """Persist search-box coordinates for a registered or discovered target."""

    receptor_path = Path(str(target["path"])).resolve()
    manifest_value = str(target.get("manifest_path") or "")
    manifest_path = Path(manifest_value) if manifest_value else receptor_path.with_suffix(receptor_path.suffix + ".target.json")
    _write_manifest(
        manifest_path,
        target_id=str(target["id"]),
        name=str(target["name"]),
        receptor_file=receptor_path.name,
        center=center,
        size=size,
        notes=str(target.get("notes") or ""),
    )


def find_vina_executable(configured: str | None = None, *, project_root: Path | None = None) -> str | None:
    """Find a local AutoDock Vina command without invoking a shell."""

    candidates: list[str] = []
    if configured and configured.strip():
        candidates.append(configured.strip().strip('"'))
    environment_path = os.environ.get("VINA_EXECUTABLE", "").strip()
    if environment_path:
        candidates.append(environment_path)
    for command in ("vina", "vina.exe"):
        resolved = shutil.which(command)
        if resolved:
            candidates.append(resolved)
    if project_root is not None:
        local_path_file = project_root / ".vina_path"
        if local_path_file.is_file():
            try:
                configured_local_path = local_path_file.read_text(encoding="utf-8").strip()
            except OSError:
                configured_local_path = ""
            if configured_local_path:
                candidates.append(configured_local_path)
        candidates.extend(
            str(project_root / relative)
            for relative in ("tools/vina.exe", "bin/vina.exe", "vina.exe")
        )

    for candidate in candidates:
        path = Path(candidate).expanduser()
        if path.is_file():
            return str(path.resolve())
        resolved = shutil.which(candidate)
        if resolved:
            return str(Path(resolved).resolve())
    return None


def vina_version(executable: str) -> str:
    try:
        completed = subprocess.run(
            [executable, "--version"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(f"Vina could not be started: {exc}") from exc
    output = (completed.stdout or completed.stderr).strip()
    if completed.returncode != 0:
        raise RuntimeError(output or f"Vina exited with code {completed.returncode}.")
    return output.splitlines()[0] if output else "AutoDock Vina"


def meeko_available() -> tuple[bool, str]:
    try:
        import gemmi  # noqa: F401
        import meeko

        return True, getattr(meeko, "__version__", "installed")
    except Exception as exc:  # optional dependency; expose the actionable reason in the UI
        return False, str(exc)


def prepare_ligand_pdbqt(smiles: str, output_path: Path, *, random_seed: int = 2026) -> Path:
    """Build a reproducible 3D conformer and parameterize it with Meeko."""

    try:
        from meeko import MoleculePreparation, PDBQTWriterLegacy
    except Exception as exc:
        raise RuntimeError("Meeko and Gemmi are required to prepare ligand PDBQT files.") from exc

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError("The ligand SMILES is invalid.")
    mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = int(random_seed)
    if AllChem.EmbedMolecule(mol, params) != 0:
        params.useRandomCoords = True
        if AllChem.EmbedMolecule(mol, params) != 0:
            raise RuntimeError("RDKit could not generate a 3D ligand conformer.")
    if AllChem.MMFFHasAllMoleculeParams(mol):
        AllChem.MMFFOptimizeMolecule(mol, maxIters=500)
    else:
        AllChem.UFFOptimizeMolecule(mol, maxIters=500)

    setups = MoleculePreparation().prepare(mol)
    if not setups:
        raise RuntimeError("Meeko did not produce a ligand setup.")
    pdbqt_string, is_ok, error_message = PDBQTWriterLegacy.write_string(setups[0])
    if not is_ok:
        raise RuntimeError(error_message or "Meeko could not write the ligand PDBQT.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(pdbqt_string, encoding="utf-8")
    return output_path


def find_receptor_preparer() -> str | None:
    candidates = [
        shutil.which("mk_prepare_receptor"),
        shutil.which("mk_prepare_receptor.exe"),
        str(Path(sys.executable).resolve().parent / "mk_prepare_receptor.exe"),
        str(Path(sys.executable).resolve().parent / "mk_prepare_receptor"),
    ]
    return next((str(Path(value).resolve()) for value in candidates if value and Path(value).is_file()), None)


def prepare_receptor_pdbqt(
    target: dict[str, Any],
    *,
    center: Sequence[float],
    size: Sequence[float],
    preparer: str | None = None,
) -> dict[str, Any]:
    """Prepare an uploaded PDB with Meeko and register the resulting PDBQT."""

    receptor_path = Path(str(target["path"])).resolve()
    if receptor_path.suffix.lower() != ".pdb":
        raise ValueError("Receptor preparation is only available for PDB inputs.")
    preparer = preparer or find_receptor_preparer()
    if not preparer:
        raise RuntimeError("mk_prepare_receptor is not available in the current environment.")
    center_values = _triplet(center)
    size_values = _triplet(size, positive=True)
    output_path = receptor_path.with_name("receptor_prepared.pdbqt")
    output_base = output_path.with_suffix("")
    command = [
        preparer,
        "--read_pdb",
        str(receptor_path),
        "-o",
        str(output_base),
        "-p",
        str(output_path),
        "--box_center",
        *(str(value) for value in center_values),
        "--box_size",
        *(str(value) for value in size_values),
    ]
    completed = subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    (receptor_path.parent / "receptor_preparation.log").write_text(
        f"STDOUT\n{completed.stdout}\n\nSTDERR\n{completed.stderr}", encoding="utf-8"
    )
    if completed.returncode != 0 or not output_path.is_file():
        detail = (completed.stderr or completed.stdout).strip()
        raise RuntimeError(detail or f"Receptor preparation exited with code {completed.returncode}.")
    target_id = f"{_slug(str(target['name']))}-prepared"
    manifest_path = output_path.with_suffix(output_path.suffix + ".target.json")
    _write_manifest(
        manifest_path,
        target_id=target_id,
        name=f"{target['name']} (prepared)",
        receptor_file=output_path.name,
        center=center_values,
        size=size_values,
        notes="Prepared locally with Meeko; inspect protonation, cofactors, waters, and residue assignments before production use.",
    )
    prepared = _target_from_manifest(manifest_path)
    if prepared is None:
        raise RuntimeError("The prepared receptor could not be registered.")
    return prepared


def parse_vina_scores(output: str) -> list[dict[str, float | int]]:
    scores: list[dict[str, float | int]] = []
    pattern = re.compile(
        r"^\s*(\d+)\s+(-?\d+(?:\.\d+)?)\s+(\d+(?:\.\d+)?)\s+(\d+(?:\.\d+)?)\s*$"
    )
    for line in output.splitlines():
        match = pattern.match(line)
        if match:
            scores.append(
                {
                    "mode": int(match.group(1)),
                    "affinity_kcal_mol": float(match.group(2)),
                    "rmsd_lb": float(match.group(3)),
                    "rmsd_ub": float(match.group(4)),
                }
            )
    return scores


def run_vina(
    *,
    executable: str,
    receptor_pdbqt: Path,
    ligand_smiles: str,
    target_name: str,
    center: Sequence[float],
    size: Sequence[float],
    output_root: Path,
    exhaustiveness: int = 8,
    num_modes: int = 9,
    cpu: int = 1,
    seed: int = 2026,
    timeout: int = 1800,
) -> dict[str, Any]:
    """Prepare one ligand, execute local Vina, and persist the complete run."""

    executable_path = Path(executable).resolve()
    receptor_path = receptor_pdbqt.resolve()
    if not executable_path.is_file():
        raise ValueError("The configured Vina executable does not exist.")
    if not receptor_path.is_file() or receptor_path.suffix.lower() != ".pdbqt":
        raise ValueError("AutoDock Vina requires a prepared receptor in PDBQT format.")
    center_values = _triplet(center)
    size_values = _triplet(size, positive=True)
    exhaustiveness = max(1, min(int(exhaustiveness), 256))
    num_modes = max(1, min(int(num_modes), 100))
    cpu = max(1, min(int(cpu), os.cpu_count() or 1))

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_id = f"{stamp}_{_slug(target_name)}_{uuid4().hex[:6]}"
    run_dir = output_root / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    ligand_path = prepare_ligand_pdbqt(ligand_smiles, run_dir / "ligand.pdbqt", random_seed=seed)
    pose_path = run_dir / "poses.pdbqt"
    command = [
        str(executable_path),
        "--receptor",
        str(receptor_path),
        "--ligand",
        str(ligand_path),
        "--center_x",
        str(center_values[0]),
        "--center_y",
        str(center_values[1]),
        "--center_z",
        str(center_values[2]),
        "--size_x",
        str(size_values[0]),
        "--size_y",
        str(size_values[1]),
        "--size_z",
        str(size_values[2]),
        "--exhaustiveness",
        str(exhaustiveness),
        "--num_modes",
        str(num_modes),
        "--cpu",
        str(cpu),
        "--seed",
        str(int(seed)),
        "--out",
        str(pose_path),
    ]
    try:
        completed = subprocess.run(
            command,
            cwd=run_dir,
            capture_output=True,
            text=True,
            timeout=max(30, int(timeout)),
            check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"Vina exceeded the {timeout}-second timeout.") from exc
    except OSError as exc:
        raise RuntimeError(f"Vina could not be started: {exc}") from exc

    stdout_path = run_dir / "vina.stdout.log"
    stderr_path = run_dir / "vina.stderr.log"
    stdout_path.write_text(completed.stdout, encoding="utf-8")
    stderr_path.write_text(completed.stderr, encoding="utf-8")
    metadata = {
        "run_id": run_id,
        "target": target_name,
        "receptor": str(receptor_path),
        "ligand_smiles": ligand_smiles,
        "center": center_values,
        "size": size_values,
        "exhaustiveness": exhaustiveness,
        "num_modes": num_modes,
        "cpu": cpu,
        "seed": int(seed),
        "returncode": completed.returncode,
        "command": command,
    }
    (run_dir / "run.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout).strip()
        raise RuntimeError(detail or f"Vina exited with code {completed.returncode}.")
    if not pose_path.is_file():
        raise RuntimeError("Vina completed without creating the expected pose file.")
    scores = parse_vina_scores(completed.stdout)
    return {
        **metadata,
        "run_dir": str(run_dir.resolve()),
        "ligand_path": str(ligand_path.resolve()),
        "pose_path": str(pose_path.resolve()),
        "stdout_path": str(stdout_path.resolve()),
        "stderr_path": str(stderr_path.resolve()),
        "scores": scores,
    }
