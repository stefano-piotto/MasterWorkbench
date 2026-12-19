from pathlib import Path
from types import SimpleNamespace

from molpareto.core import SEED_SMILES
from molpareto import docking
from molpareto.docking import (
    discover_targets,
    parse_vina_scores,
    prepare_ligand_pdbqt,
    save_target_upload,
    update_target_box,
)


PDBQT_RECEPTOR = b"""REMARK prepared receptor
ATOM      1  N   GLY A   1      10.000  10.000  10.000  1.00  0.00    -0.300 N
END
"""


def test_target_registry_persists_ready_receptor_and_box(tmp_path: Path):
    target = save_target_upload(
        tmp_path,
        original_filename="kinase.pdbqt",
        content=PDBQT_RECEPTOR,
        display_name="Kinase A",
        center=(1.0, 2.0, 3.0),
        size=(18.0, 20.0, 22.0),
    )

    assert target["ready"] is True
    assert target["format"] == "PDBQT"
    assert target["center"] == [1.0, 2.0, 3.0]

    update_target_box(target, (-4.0, 5.0, 6.0), (24.0, 25.0, 26.0))
    refreshed = discover_targets(tmp_path)
    assert len(refreshed) == 1
    assert refreshed[0]["center"] == [-4.0, 5.0, 6.0]
    assert refreshed[0]["size"] == [24.0, 25.0, 26.0]


def test_meeko_prepares_candidate_ligand(tmp_path: Path):
    output = prepare_ligand_pdbqt(SEED_SMILES, tmp_path / "ligand.pdbqt")
    pdbqt = output.read_text(encoding="utf-8")
    assert "ROOT" in pdbqt
    assert "ATOM" in pdbqt
    assert "TORSDOF" in pdbqt


def test_vina_affinity_table_is_parsed():
    stdout = """
-----+------------+----------+----------
   1       -8.341      0.000      0.000
   2       -7.912      1.114      2.306
"""
    scores = parse_vina_scores(stdout)
    assert scores == [
        {"mode": 1, "affinity_kcal_mol": -8.341, "rmsd_lb": 0.0, "rmsd_ub": 0.0},
        {"mode": 2, "affinity_kcal_mol": -7.912, "rmsd_lb": 1.114, "rmsd_ub": 2.306},
    ]


def test_vina_run_persists_command_scores_and_pose(tmp_path: Path, monkeypatch):
    executable = tmp_path / "vina.exe"
    executable.write_bytes(b"placeholder")
    receptor = tmp_path / "receptor.pdbqt"
    receptor.write_bytes(PDBQT_RECEPTOR)

    def fake_prepare(smiles: str, output_path: Path, *, random_seed: int):
        assert smiles == SEED_SMILES
        assert random_seed == 77
        output_path.write_text("ROOT\nENDROOT\nTORSDOF 0\n", encoding="utf-8")
        return output_path

    def fake_run(command, **kwargs):
        pose_path = Path(command[command.index("--out") + 1])
        pose_path.write_text("MODEL 1\nENDMDL\n", encoding="utf-8")
        return SimpleNamespace(
            returncode=0,
            stdout="   1       -8.500      0.000      0.000\n",
            stderr="",
        )

    monkeypatch.setattr(docking, "prepare_ligand_pdbqt", fake_prepare)
    monkeypatch.setattr(docking.subprocess, "run", fake_run)

    result = docking.run_vina(
        executable=str(executable),
        receptor_pdbqt=receptor,
        ligand_smiles=SEED_SMILES,
        target_name="Kinase A",
        center=(1, 2, 3),
        size=(20, 21, 22),
        output_root=tmp_path / "runs",
        exhaustiveness=16,
        num_modes=5,
        cpu=2,
        seed=77,
    )

    assert result["scores"][0]["affinity_kcal_mol"] == -8.5
    assert Path(result["pose_path"]).is_file()
    assert (Path(result["run_dir"]) / "run.json").is_file()
