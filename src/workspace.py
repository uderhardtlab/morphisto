"""
src/workspace.py
Shared workspace directory management across pipeline notebooks.

The working directory is the folder holding the input file the user picks
(notebook A sets it first; later notebooks inherit it, or re-set it from
their own file selection).  Every notebook writes its results into

    {working_dir}/{notebook_name}/

next to the input files.  A results folder is only created once a file has
been picked or the notebook first writes, so opening a notebook never leaves
empty folders in the last workspace.  Results of earlier versions under
``{working_dir}/morphisto/{notebook_name}/`` stay usable as inputs.

The workspace path persists in a JSON file so it survives kernel restarts
and carries across notebooks.
"""

from __future__ import annotations
import builtins
import json
import logging
from pathlib import Path

log = logging.getLogger(__name__)

_CONFIG_PATH = Path(__file__).parent / "workspace.json"
_SRC_DIR = Path(__file__).parent

# Results folders of earlier versions lived under this folder.  Training
# material for model fine-tuning (repair crops, fine-tuned Cellpose models)
# is not in any results folder: the notebooks keep it pooled across datasets
# in the repository's ``results/`` tree.
LEGACY_RESULTS_DIR = "morphisto"
_NOTEBOOKS_DIR = Path(__file__).resolve().parent.parent / "notebooks"
# A transfer package ships a few of the notebooks; its builder lists the names
# of all of the repository's notebooks here (one per line), so that their
# results folders are still recognised.  Absent in the repository itself.
_NOTEBOOK_NAMES_PATH = Path(__file__).parent / "notebook_names.txt"


def notebook_names() -> set:
    """Names a results folder can have: the repository's notebooks, plus the
    generic ``<step>_notebook`` names ``morphisto_init.init`` registers."""
    names = {f"{s}_notebook" for s in "ABCDEFGHIJX"}
    if _NOTEBOOKS_DIR.is_dir():           # notebooks/ and its sub-folders (morphisto/)
        names |= {p.stem for p in _NOTEBOOKS_DIR.rglob("*.ipynb")
                  if ".ipynb_checkpoints" not in p.parts}
    if _NOTEBOOK_NAMES_PATH.is_file():
        names |= set(_NOTEBOOK_NAMES_PATH.read_text(encoding="utf-8").split())
    return names


def _load() -> dict:
    if _CONFIG_PATH.exists():
        with open(_CONFIG_PATH) as f:
            return json.load(f)
    return {}


def _save(cfg: dict) -> None:
    with open(_CONFIG_PATH, "w") as f:
        json.dump(cfg, f, indent=2)


def data_folder_of(path: Path | str) -> Path:
    """The data folder a file or directory belongs to.

    Results of one notebook are routinely the input of the next (E's
    labels feed F), so a selected file often sits inside a notebook results
    folder.  Those folders must not become workspaces themselves: the walk
    climbs out of any ``<notebook>/`` results folder -- recognised by the
    names of the repository's notebooks, not by a pattern that could match a
    data folder -- and out of a legacy ``morphisto/`` folder (including
    deeper sub-folders such as ``plots/``) until the data folder is reached.
    """
    p = Path(path).resolve()
    if p.is_file():
        p = p.parent
    names = notebook_names()
    for ancestor in (p, *p.parents):
        if ancestor.name in names or ancestor.name == LEGACY_RESULTS_DIR:
            parent = ancestor.parent
            return parent.parent if parent.name == LEGACY_RESULTS_DIR else parent
    return p


def output_dir_for(working_dir: Path | str, notebook_name: str) -> Path:
    """Results folder of *notebook_name* inside *working_dir* (not created)."""
    return Path(working_dir) / notebook_name


def _activate(working_dir: Path, notebook_name: str, create: bool) -> Path:
    """Point the notebook globals at the results folder; optionally create it."""
    output_dir = output_dir_for(working_dir, notebook_name)
    plots_dir = output_dir / "plots"
    if create:
        plots_dir.mkdir(parents=True, exist_ok=True)
    builtins.MORPHISTO_OUTPUT_DIR = str(plots_dir)
    builtins.OUTPUT_DIR = output_dir
    print(f"Workspace  : {working_dir}")
    print(f"Results    : {output_dir}" + ("" if create else "  (created on first use)"))
    return output_dir


def _install_audit(notebook_name: str, output_dir: Path) -> None:
    try:
        from morphisto_audit import Audit
        audit = Audit.create(notebook_name, output_dir)
        audit.install_hooks()
        builtins.MORPHISTO_AUDIT_DIR = str(output_dir)
    except Exception as e:
        log.warning("Audit init failed: %s", e)


def set_working_directory(path: Path | str) -> Path:
    """
    Set the root working directory (the folder containing the input file).

    Parameters
    ----------
    path : Path or str
        Directory path. If a file is passed, its parent is used.

    Returns
    -------
    Path
        The resolved working directory.
    """
    p = data_folder_of(path)
    cfg = _load()
    cfg["working_directory"] = str(p)
    _save(cfg)
    log.info("Workspace set to %s", p)

    # If a notebook already registered itself via setup_notebook(), wire its
    # output directory now that the workspace exists.
    nb_name = getattr(builtins, "MORPHISTO_NOTEBOOK_NAME", None)
    if nb_name:
        output_dir = _activate(p, nb_name, create=True)
        _install_audit(nb_name, output_dir)
    return p


def get_working_directory() -> Path | None:
    """Return the saved working directory, or None if not set."""
    cfg = _load()
    wd = cfg.get("working_directory")
    if wd and Path(wd).exists():
        return Path(wd)
    return None


def setup_notebook(notebook_name: str, input_path: Path | str | None = None) -> Path | None:
    """
    Configure the output directory for a pipeline notebook.

    Call this early in each notebook, and again with *input_path* once the
    user has picked a file.  It:
    1. Optionally sets the working directory from *input_path*.
    2. Resolves the results folder (see module docstring) and its ``plots/``.
    3. Sets ``builtins.OUTPUT_DIR`` / ``builtins.MORPHISTO_OUTPUT_DIR`` so
       all cells and ``save_and_show()`` use it.

    Parameters
    ----------
    notebook_name : str
        Short name for this notebook, e.g. ``"B_spectral_unmixing"``.
    input_path : Path or str, optional
        Sets the working directory to this file's folder (or this folder).

    Returns
    -------
    Path or None
        The notebook output directory when *input_path* is given.  Without
        it the folder is resolved from the saved workspace but not created,
        and None is returned so the audit recorder waits for the real file
        (:func:`notebook_output_dir` creates the folder on first use).
    """
    builtins.MORPHISTO_NOTEBOOK_NAME = notebook_name

    if input_path is not None:
        if not str(input_path).strip():
            raise ValueError(
                "No input file selected -- pick a file in the FILE SELECTION "
                "section first.")
        set_working_directory(input_path)   # activates + installs the audit
        return Path(builtins.OUTPUT_DIR)

    wd = get_working_directory()
    if wd is None:
        print(f"Notebook {notebook_name}: workspace not set yet "
              "(will activate when you pick an input file).")
        return None

    _activate(wd, notebook_name, create=False)
    return None


def notebook_output_dir() -> Path:
    """The current notebook's results folder, created on demand.

    Raises
    ------
    RuntimeError
        If no input file has been selected in this session and no workspace
        is saved from an earlier one.
    """
    out = getattr(builtins, "OUTPUT_DIR", None)
    if out is None:
        raise RuntimeError(
            "No output directory yet -- select an input file in the FILE "
            "SELECTION section first.")
    out = Path(out)
    (out / "plots").mkdir(parents=True, exist_ok=True)
    name = getattr(builtins, "MORPHISTO_NOTEBOOK_NAME", None)
    if name and getattr(builtins, "MORPHISTO_AUDIT_DIR", None) != str(out):
        _install_audit(name, out)          # deferred until the folder exists
    return out
