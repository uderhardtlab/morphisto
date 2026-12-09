"""scripts/migrate_step_letters.py: results made before the step letters
moved (2026-12-09) go to the new folder names and stage codes, once."""
import json
import sys
from pathlib import Path

_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_root / "scripts"))

import migrate_step_letters as msl  # noqa: E402


def _old_data_folder(tmp_path):
    data = tmp_path / "2026-12-08_NA13.2"
    seg = data / "D_nuclear_segmentation"
    seg.mkdir(parents=True)
    (data / "C_image_restoration").mkdir()
    (data / "C_image_restoration" / "s1_restored.ims").write_bytes(b"\x89HDF D_nuclear")
    (seg / "s1_flows_checkpoint.npz").write_bytes(b"PK D-auto")
    labels = seg / "s1_segmentation_20261209_110622.tif"
    labels.write_bytes(b"II*\x00")
    (seg / "s1_segmentation_20261209_110622_lineage.json").write_text(json.dumps({
        "format": 1, "stage": "D-auto",
        "labels": str(labels)}, indent=1), encoding="utf-8")
    ledger = data / "label_ledger"
    ledger.mkdir()
    (ledger / "s1_D-auto_ab12cd.tif").write_bytes(b"II*\x00")
    (ledger / "s1_chain.json").write_text(json.dumps({"files": [
        {"path": str(seg / "x.tif"), "stage": "D-auto"},
        {"path": str(seg / "y.tif"), "stage": "D-repair"},
        {"path": str(data / "E_nuclear_classification" / "z.tif"), "stage": "E"},
        {"path": str(data / "F_cell_segmentation" / "w.tif"), "stage": "F"}]},
        indent=1), encoding="utf-8")
    (ledger / "s1_ledger.csv").write_text(
        "step,stage,kind\n1,D-repair,split\n2,E,deleted\n3,F,merge\n", encoding="utf-8")
    (data / "pipeline_audit.jsonl").write_text(
        '{"notebook": "C_image_restoration", "event": "notebook_start"}\n'
        '{"notebook": "D+_repair_labels", "event": "inputs"}\n', encoding="utf-8")
    (data / "unrelated.csv").write_text("stage,x\nE,1\n", encoding="utf-8")
    return data


def test_a_data_folder_moves_to_the_new_names_and_codes(tmp_path):
    data = _old_data_folder(tmp_path)
    run = msl.Migration()
    run.data_folder(data)

    assert not (data / "D_nuclear_segmentation").exists()
    assert not (data / "C_image_restoration").exists()
    seg = data / "E_nuclear_segmentation"
    assert (data / "D_image_restoration" / "s1_restored.ims").read_bytes() == b"\x89HDF D_nuclear"
    assert (seg / "s1_flows_checkpoint.npz").read_bytes() == b"PK D-auto"   # data untouched
    lineage = json.loads((seg / "s1_segmentation_20261209_110622_lineage.json")
                         .read_text(encoding="utf-8"))
    assert lineage["stage"] == "E-auto"
    assert Path(lineage["labels"]) == seg / "s1_segmentation_20261209_110622.tif"
    ledger = data / "label_ledger"
    assert (ledger / "s1_E-auto_ab12cd.tif").exists()
    chain = json.loads((ledger / "s1_chain.json").read_text(encoding="utf-8"))
    assert [f["stage"] for f in chain["files"]] == ["E-auto", "E-repair", "F", "G"]
    assert [Path(f["path"]).parent.name for f in chain["files"]] == [
        "E_nuclear_segmentation", "E_nuclear_segmentation",
        "F_nuclear_classification", "G_cell_segmentation"]
    assert (ledger / "s1_ledger.csv").read_text(encoding="utf-8") == (
        "step,stage,kind\n1,E-repair,split\n2,F,deleted\n3,G,merge\n")
    audit = (data / "pipeline_audit.jsonl").read_text(encoding="utf-8")
    assert '"D_image_restoration"' in audit and '"E+_repair_labels"' in audit
    # stages are rewritten only where stages are recorded
    assert (data / "unrelated.csv").read_text(encoding="utf-8") == "stage,x\nE,1\n"
    assert (data / msl.MARKER).exists()
    assert not run.conflicts


def test_a_second_run_changes_nothing(tmp_path):
    data = _old_data_folder(tmp_path)
    msl.Migration().data_folder(data)
    before = {p: p.read_bytes() for p in data.rglob("*") if p.is_file()}
    msl.Migration().data_folder(data)
    after = {p: p.read_bytes() for p in data.rglob("*") if p.is_file()}
    assert before == after


def test_a_dry_run_only_lists(tmp_path):
    data = _old_data_folder(tmp_path)
    before = {p: p.read_bytes() for p in data.rglob("*") if p.is_file()}
    run = msl.Migration(dry_run=True)
    run.data_folder(data)
    assert {p: p.read_bytes() for p in data.rglob("*") if p.is_file()} == before
    text = "\n".join(run.lines)
    assert "E_nuclear_segmentation" in text and "s1_ledger.csv" in text


def test_files_of_a_new_folder_made_before_the_migration_are_kept(tmp_path):
    data = _old_data_folder(tmp_path)
    new = data / "E_nuclear_segmentation"
    new.mkdir()
    (new / "s1_flows_checkpoint.npz").write_bytes(b"new")
    run = msl.Migration()
    run.data_folder(data)
    assert (new / "s1_flows_checkpoint.npz").read_bytes() == b"new"
    assert (new / "s1_segmentation_20261209_110622.tif").exists()      # moved over
    assert (data / "D_nuclear_segmentation" / "s1_flows_checkpoint.npz").exists()
    assert run.conflicts == [data / "D_nuclear_segmentation" / "s1_flows_checkpoint.npz"]


def test_the_repository_moves_its_remembered_loads_and_crops_ledger(tmp_path):
    root = tmp_path / "repo"
    (root / "src").mkdir(parents=True)
    (root / "results" / "label_suspects").mkdir(parents=True)
    (root / "src" / "D_nuclear_segmentation_inputs.json").write_text(
        '{"image": "D:/x/D_nuclear_segmentation/s1.tif"}', encoding="utf-8")
    (root / "src" / "D_training_defaults.json").write_text('{"epochs": 5}', encoding="utf-8")
    (root / "results" / "label_suspects" / "crops_ledger.csv").write_text(
        "crop,sample,stage\nc1,s1,D-crop\n", encoding="utf-8")
    msl.Migration().repo(root)
    assert not (root / "src" / "D_nuclear_segmentation_inputs.json").exists()
    assert (root / "src" / "E_nuclear_segmentation_inputs.json").read_text(
        encoding="utf-8") == '{"image": "D:/x/E_nuclear_segmentation/s1.tif"}'
    assert (root / "src" / "D_training_defaults.json").read_text(encoding="utf-8") == '{"epochs": 5}'
    assert (root / "results" / "label_suspects" / "crops_ledger.csv").read_text(
        encoding="utf-8") == "crop,sample,stage\nc1,s1,E-crop\n"
    assert (root / "results" / msl.MARKER).exists()
