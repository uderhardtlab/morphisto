"""
src/fusion_session.py
Workflow state behind ``notebooks/X_dataset_fusion.ipynb``.

The notebook registers one *moving* dataset (a channel of an ``.ims`` file)
onto one *reference* dataset (a channel of the same or another file), keeps
the result as a named transform, and finally fuses any selection of channels
from any of the involved files into one multi-channel ``.ims`` on the
reference grid.  Everything that is not widget wiring lives here so it can
be tested without a notebook or napari:

- :func:`load_dataset` reads one channel at a working resolution and applies
  the voxel-metadata corrections the transform's frame depends on.
- :class:`FusionSession` holds the two datasets and the *current transform
  chain*: every step (landmark fit, refinement round, global registration,
  local wiggle) composes onto the current transform, is logged, and can be
  undone.  Saving stores the chain's result under a name; loading brings a
  stored transform back as the starting point for further steps.
- :meth:`FusionSession.fusion_plan` lists every channel of every file the
  session knows about, with the transform each would use by default, for
  the fusion table.

napari helpers at the bottom keep layer naming in one place.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import SimpleITK as sitk

import fusion_pipeline as fp
from ims_writer import read_geometry

IDENTITY = "identity"
CURRENT = "current (unsaved)"
NOTEBOOK = "X_dataset_fusion"


# ----------------------------------------------------------------------------
# Workspace layout
# ----------------------------------------------------------------------------
#
# The reference file's folder is the workspace; everything this notebook
# writes -- stored transforms and fused files -- goes to
# ``<workspace>/X_dataset_fusion/`` (the project's flat results layout, see
# ``workspace.py``).  A fused file picked later as a reference resolves to
# the same workspace, not to a nested results folder.

def output_dir_for(ref_path: str | Path) -> Path:
    """Results folder for a reference file (not created)."""
    import workspace

    return workspace.output_dir_for(workspace.data_folder_of(ref_path), NOTEBOOK)


def registry_for(ref_path: str | Path) -> Path:
    """Transform registry folder for a reference file (not created)."""
    return fp.registry_dir(ref_path, root=output_dir_for(ref_path))


def stored_transforms(ref_path: str | Path) -> list[dict]:
    """Stored transforms of a reference file, oldest first."""
    return fp.list_transforms(ref_path, root=output_dir_for(ref_path))


def default_output_path(ref_path: str | Path) -> Path:
    """``<workspace>/X_dataset_fusion/<reference stem>_fused.ims``."""
    ref_path = Path(ref_path)
    return output_dir_for(ref_path) / f"{ref_path.stem}_fused.ims"


# ----------------------------------------------------------------------------
# Landmark sets (independent of any transform)
# ----------------------------------------------------------------------------
#
# ``<workspace>/X_dataset_fusion/<reference stem>_landmarks_<label>.npz``:
# the clicked pairs as they sit in the napari layers, so a click session can
# be kept before a fit exists and reference-side clicks can be reused for
# the next moving channel.

def landmark_set_path(ref_path: str | Path, label: str) -> Path:
    ref_path = Path(ref_path)
    return (output_dir_for(ref_path)
            / f"{ref_path.stem}_landmarks_{fp.safe_name(label)}.npz")


def save_landmarks(
    ref_path: str | Path, label: str,
    pts_ref: np.ndarray, pts_mov: np.ndarray, meta: dict | None = None,
) -> Path:
    """Write a landmark set; returns the file written."""
    pts_ref = np.asarray(pts_ref, float).reshape(-1, 3)
    pts_mov = np.asarray(pts_mov, float).reshape(-1, 3)
    if not len(pts_ref) and not len(pts_mov):
        raise ValueError("no landmarks to save -- both layers are empty")
    path = landmark_set_path(ref_path, label)
    path.parent.mkdir(parents=True, exist_ok=True)
    extras = {f"meta_{k}": np.asarray(v)
              for k, v in fp._json_safe(meta or {}).items()}
    np.savez(path, pts_ref=pts_ref, pts_mov=pts_mov, **extras)
    return path


def list_landmark_sets(ref_path: str | Path) -> list[tuple[str, Path]]:
    """``[(label, path), ...]`` of the reference file's landmark sets."""
    ref_path = Path(ref_path)
    folder = output_dir_for(ref_path)
    prefix = f"{ref_path.stem}_landmarks_"
    if not folder.is_dir():
        return []
    out = []
    for f in sorted(folder.glob(f"{prefix}*.npz"), key=lambda f: f.stat().st_mtime):
        out.append((f.stem[len(prefix):], f))
    return out


def load_landmarks(path: str | Path) -> tuple[np.ndarray, np.ndarray, dict]:
    """Inverse of :func:`save_landmarks`: ``(pts_ref, pts_mov, meta)``."""
    d = np.load(path, allow_pickle=False)
    meta = {k[5:]: (d[k].item() if d[k].ndim == 0 else d[k].tolist())
            for k in d.files if k.startswith("meta_")}
    return d["pts_ref"], d["pts_mov"], meta


# ----------------------------------------------------------------------------
# Datasets
# ----------------------------------------------------------------------------

@dataclass
class Dataset:
    """One channel of an ``.ims`` file, loaded at a working resolution.

    ``voxel`` / ``origin`` are the corrected values at the loaded level;
    ``voxel_ratio`` is the per-axis correction (override / file level-0
    voxel, times the pre-scale) that the registration frame depends on and
    that must accompany any transform fitted on this dataset.
    """

    path: Path
    channel: int
    level: int
    vol: np.ndarray
    voxel: tuple[float, float, float]
    origin: tuple[float, float, float]
    voxel0: tuple[float, float, float]
    voxel_ratio: tuple[float, float, float]
    prescale: float
    value_offset: int
    channel_names: list[str]
    levels: list[dict] = field(default_factory=list)
    img: sitk.Image = field(default=None, repr=False)
    # Full-Z view for clicking: every Z slice of level 0, XY binned to the
    # working resolution.  Display only -- registration runs on ``vol``.
    view: np.ndarray | None = field(default=None, repr=False)
    view_voxel: tuple[float, float, float] | None = None
    view_origin: tuple[float, float, float] | None = None
    view_level: int | None = None

    @property
    def display(self) -> tuple[np.ndarray, tuple, tuple]:
        """``(volume, voxel, origin)`` napari shows: the full-Z view when
        there is one, the working volume otherwise."""
        if self.view is not None:
            return self.view, self.view_voxel, self.view_origin
        return self.vol, self.voxel, self.origin

    @property
    def channel_name(self) -> str:
        return self.channel_names[self.channel]

    @property
    def label(self) -> str:
        return f"{self.path.stem} ch{self.channel} {self.channel_name}"

    @property
    def extent_mm(self) -> tuple[float, float, float]:
        return tuple(n * v / 1000.0 for n, v in zip(self.vol.shape, self.voxel))

    @property
    def effective_voxel0(self) -> tuple[float, float, float]:
        """Level-0 voxel with the override applied but the pre-scale excluded --
        what the override box should show so a re-load repeats the numbers."""
        return tuple(v * r / self.prescale
                     for v, r in zip(self.voxel0, self.voxel_ratio))

    def describe(self, target_um: float | None = None) -> str:
        ext = self.extent_mm
        want = f" (asked {target_um:g})" if target_um is not None else ""
        return (f"{self.label}: level {self.level}, {self.vol.shape[0]} x "
                f"{self.vol.shape[1]} x {self.vol.shape[2]}, voxel "
                f"{self.voxel[0]:.3f} x {self.voxel[1]:.3f} x "
                f"{self.voxel[2]:.3f} um{want}, extent {ext[0]:.2f} x "
                f"{ext[1]:.2f} x {ext[2]:.2f} mm, "
                f"{self.vol.size * 4 / 1024 ** 3:.2f} GB as float32"
                + ("" if self.view is None else
                   f"\n    full-Z view (level {self.view_level}, XY binned): "
                   f"{self.view.shape[0]} x {self.view.shape[1]} x "
                   f"{self.view.shape[2]}, voxel {self.view_voxel[0]:.3f} x "
                   f"{self.view_voxel[1]:.3f} x {self.view_voxel[2]:.3f} um, "
                   f"{self.view.nbytes / 1024 ** 3:.2f} GB"))


def parse_voxel(text: str) -> tuple[float, float, float] | None:
    """``"z,y,x"`` -> floats, or ``None`` when blank."""
    if not text or not text.strip():
        return None
    parts = [float(p) for p in text.replace(";", ",").split(",")]
    if len(parts) != 3 or any(p <= 0 for p in parts):
        raise ValueError(f'voxel override needs three positive numbers '
                         f'"z,y,x", got {text!r}')
    return tuple(parts)


def load_dataset(
    path: str | Path,
    channel: int,
    target_um: float,
    voxel_override: Sequence[float] | None = None,
    prescale: float = 1.0,
    value_offset: int | None = None,
    full_z: bool = False,
    cache_dir: str | Path | None = None,
    log: Callable[[str], None] | None = None,
) -> Dataset:
    """Read one channel at the pyramid level closest to *target_um*.

    Parameters
    ----------
    voxel_override : (z, y, x) um, optional
        The true level-0 voxel size when the file metadata is wrong.  It is
        turned into a per-axis ratio against the file's level-0 value, so it
        applies unchanged to whatever pyramid level is loaded here and to
        the full-resolution fusion later.
    prescale : float
        Isotropic factor on the geometry, e.g. to pre-match a known global
        size difference before landmark clicking.  Baked into
        ``voxel_ratio`` so every downstream step sees one consistent frame.
    value_offset : int, optional
        Subtracted from the stored values; ``None`` reads the
        ``.dicom.json`` sidecar (0 when there is none).
    full_z : bool
        Also build the full-Z view for landmark clicking when the working
        level has fewer Z slices than level 0: the coarsest level that
        keeps every slice, XY block-averaged to the working level's XY
        voxel.  Cached as ``.npz`` in *cache_dir* (none: not cached).
    """
    path = Path(path)
    geom = read_geometry(path)
    if channel >= len(geom.channel_names):
        raise ValueError(f"{path.name} has no channel {channel}")
    info = fp.pick_level(path, float(target_um), channel=channel)
    vol, voxel, origin = fp.load_level(path, info["level"], channel)
    voxel0 = tuple(float(v) for v in geom.voxel_um)
    prescale = float(prescale) or 1.0
    ov = tuple(voxel_override) if voxel_override else None
    ratio = tuple(((o / v) if ov else 1.0) * prescale
                  for o, v in zip(ov or voxel0, voxel0))
    voxel = tuple(v * r for v, r in zip(voxel, ratio))
    origin = tuple(v * r for v, r in zip(origin, ratio))
    if value_offset is None:
        value_offset = fp.value_offset(path, default=0)
    vol = vol.astype(np.float32)
    if value_offset:
        vol -= float(value_offset)
    ds = Dataset(path=path, channel=int(channel), level=int(info["level"]),
                 vol=vol, voxel=voxel, origin=origin, voxel0=voxel0,
                 voxel_ratio=ratio, prescale=prescale,
                 value_offset=int(value_offset),
                 channel_names=list(geom.channel_names),
                 levels=fp.list_levels(path, channel))
    ds.img = fp.to_sitk(vol, voxel, origin)
    if full_z:
        src = fp.full_z_level(path, channel)
        if src["shape_zyx"][0] > vol.shape[0]:
            # XY as sharp as the working level -- not the asked resolution,
            # which the pyramid may not reach
            xy_um = (info["voxel_um"][1] + info["voxel_um"][2]) / 2.0
            view, v_vox, v_org = _full_z_view(path, channel, src["level"],
                                              xy_um, cache_dir, log)
            if value_offset:
                view -= float(value_offset)
            ds.view = view
            ds.view_voxel = tuple(v * r for v, r in zip(v_vox, ratio))
            ds.view_origin = tuple(v * r for v, r in zip(v_org, ratio))
            ds.view_level = int(src["level"])
    return ds


def _full_z_view(path: Path, channel: int, level: int, target_um: float,
                 cache_dir: str | Path | None,
                 log: Callable[[str], None] | None):
    """:func:`fusion_pipeline.load_binned_xy`, cached per source file state
    (size and modification time are in the name, so an edited file misses)."""
    cache = None
    if cache_dir is not None:
        st = path.stat()
        key = (f"{path.stem}_ch{channel}_L{level}_xy{target_um:g}um_"
               f"{st.st_size}_{int(st.st_mtime)}")
        cache = Path(cache_dir) / f"{key}.npz"
        if cache.is_file():
            with np.load(cache) as z:
                return (z["view"], tuple(z["voxel"].tolist()),
                        tuple(z["origin"].tolist()))
    if log:
        log(f"building full-Z view of {path.name} ch{channel} from level {level}"
            + (" (cached for next time)" if cache else ""))
    view, voxel, origin = fp.load_binned_xy(path, level, channel, target_um,
                                            log=log)
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        for old in cache.parent.glob(f"{path.stem}_ch{channel}_L{level}_*.npz"):
            old.unlink()                       # stale versions of this view
        np.savez(cache, view=view, voxel=np.array(voxel), origin=np.array(origin))
    return view, voxel, origin


def channel_options(path: str | Path) -> list[tuple[str, int]]:
    """``[("0: DAPI", 0), ...]`` for a channel dropdown, or ``[]`` if unreadable."""
    try:
        geom = read_geometry(path)
    except Exception:
        return []
    return [(f"{i}: {n}", i) for i, n in enumerate(geom.channel_names)]


# ----------------------------------------------------------------------------
# Session
# ----------------------------------------------------------------------------

class FusionSession:
    """Reference + moving dataset and the current transform chain."""

    def __init__(self) -> None:
        self.ref: Dataset | None = None
        self.mov: Dataset | None = None
        self.tx: sitk.Transform | None = None
        self.pts_ref = np.empty((0, 3))
        self.pts_mov = np.empty((0, 3))
        self.log: list[str] = []
        self.steps: list[dict] = []          # kind + state after each step
        self.masks: dict = {}
        self.checks: list[dict] = []         # full-resolution check results
        self.checks_tx = None                # the transform they belong to
        self.viewer = None
        self._undo: list[tuple] = []

    # ------------------------------------------------------------------ setup
    def load(self, ref: Dataset, mov: Dataset) -> None:
        """Install a dataset pair; the transform chain starts empty."""
        self.ref, self.mov = ref, mov
        self.reset()
        self.masks = {}

    def reset(self) -> None:
        self.tx = None
        self.pts_ref = np.empty((0, 3))
        self.pts_mov = np.empty((0, 3))
        self.log = []
        self.steps = []
        self._undo = []

    def require_loaded(self) -> None:
        if self.ref is None or self.mov is None:
            raise RuntimeError("load the datasets first (section 1)")

    @property
    def output_dir(self) -> Path:
        self.require_loaded()
        return output_dir_for(self.ref.path)

    @property
    def registry(self) -> Path:
        self.require_loaded()
        return registry_for(self.ref.path)

    @property
    def same_file(self) -> bool:
        return (self.ref is not None and self.mov is not None
                and self.ref.path.resolve() == self.mov.path.resolve())

    # -------------------------------------------------------------- the chain
    @property
    def has_transform(self) -> bool:
        return self.tx is not None

    @property
    def linear(self) -> sitk.AffineTransform | None:
        """Current transform as one affine, or ``None`` if non-linear / unset."""
        return None if self.tx is None else fp.flatten_affine(self.tx)

    def start_transform(self) -> sitk.Transform:
        """Current transform, or identity when nothing has been fitted yet."""
        return self.tx if self.tx is not None else sitk.AffineTransform(3)

    def _require_linear(self, what: str) -> sitk.AffineTransform:
        if self.tx is None:
            raise RuntimeError(f"{what} needs a transform to refine -- fit "
                               "landmarks or run a global registration first")
        lin = self.linear
        if lin is None:
            raise RuntimeError(f"{what} needs a linear transform, but the "
                               "current chain ends in a B-spline stage -- "
                               "undo that step first")
        return lin

    def _push(self) -> None:
        self._undo.append((self.tx, self.pts_ref.copy(), self.pts_mov.copy(),
                           list(self.log), list(self.steps)))

    def commit(self, tx: sitk.Transform, line: str,
               pts_ref: np.ndarray | None = None,
               pts_mov: np.ndarray | None = None,
               kind: str = "other") -> None:
        """Make *tx* the current transform, remembering the previous state.

        *kind* labels the step (``"landmark"``, ``"global"``, ``"wiggle"``,
        ``"loaded"``) so a save can pick the landmark result alone.
        """
        self._push()
        self.tx = tx
        if pts_ref is not None:
            self.pts_ref, self.pts_mov = (np.asarray(pts_ref, float),
                                          np.asarray(pts_mov, float))
        self.log.append(f"step {len(self.log) + 1}: {line}")
        self.steps.append({"kind": kind, "tx": tx, "pts_ref": self.pts_ref,
                           "pts_mov": self.pts_mov})

    def reset_landmarks(self) -> bool:
        """Start over: no landmark pairs, no transform chain.

        Undoable like any step (``undo`` brings pairs and chain back).
        Returns False when there was nothing to reset.
        """
        if self.tx is None and not len(self.pts_ref) and not len(self.pts_mov):
            return False
        self._push()
        self.tx = None
        self.pts_ref, self.pts_mov = np.empty((0, 3)), np.empty((0, 3))
        self.log, self.steps = [], []
        return True

    def undo(self) -> str | None:
        """Revert the last step; returns the dropped log line."""
        if not self._undo:
            return None
        dropped = self.log[-1] if self.log else "landmark reset"
        (self.tx, self.pts_ref, self.pts_mov, self.log,
         self.steps) = self._undo.pop()
        return dropped

    LANDMARK_KINDS = ("landmark", "loaded")

    @property
    def has_refinement_steps(self) -> bool:
        """True when the chain holds global or wiggle steps."""
        return any(s["kind"] not in self.LANDMARK_KINDS for s in self.steps)

    def landmark_state(self) -> tuple[sitk.Transform, np.ndarray, np.ndarray, int] | None:
        """State after the last landmark (or loaded) step, or ``None``.

        Returns ``(transform, pts_ref, pts_mov, n_steps)`` where *n_steps*
        is how many log lines lead up to it.  A landmark round clicked
        against a wiggled overlay composes onto that wiggle, so "landmark
        result" means the chain up to the last landmark step, not the first
        fit alone.
        """
        for i in range(len(self.steps) - 1, -1, -1):
            s = self.steps[i]
            if s["kind"] in self.LANDMARK_KINDS:
                return s["tx"], s["pts_ref"], s["pts_mov"], i + 1
        return None

    # ------------------------------------------------------------ landmarks
    def fit_landmarks(self, pts_ref: np.ndarray, pts_mov: np.ndarray) -> dict:
        """Similarity fit from paired landmarks; starts a new chain.

        A mirrored (reflecting) fit is used automatically when it halves
        the RMS of the proper-rotation fit -- the signature of one axis
        being flipped between the two acquisitions.
        """
        pts_ref = np.asarray(pts_ref, float)
        pts_mov = np.asarray(pts_mov, float)
        if len(pts_ref) != len(pts_mov) or len(pts_ref) < 4:
            raise ValueError(f"need >= 4 pairs, same count in both layers "
                             f"(got {len(pts_ref)} reference / "
                             f"{len(pts_mov)} moving)")
        tx, rms_proper, scale = fp.landmark_transform(pts_ref, pts_mov)
        tx_m, rms_m, scale_m = fp.landmark_transform(pts_ref, pts_mov,
                                                     allow_reflection=True)
        mirrored = (np.linalg.det(np.array(tx_m.GetMatrix()).reshape(3, 3)) < 0
                    and rms_m < 0.5 * rms_proper)
        rms = rms_proper
        if mirrored:
            tx, rms, scale = tx_m, rms_m, scale_m
        errs = fp.landmark_error_um(tx, pts_ref, pts_mov)
        self.reset()
        self.commit(tx, f"landmark fit, {len(pts_ref)} pairs, RMS {rms:.1f} um, "
                        f"scale {scale:.4f}" + (" (mirrored)" if mirrored else ""),
                    pts_ref, pts_mov, kind="landmark")
        outlier = (int(errs.argmax()) + 1
                   if errs.max() > 3 * max(np.median(errs), 1.0) else None)
        return {"rms": rms, "rms_proper": rms_proper, "scale": scale,
                "mirrored": mirrored, "errors": errs, "outlier": outlier,
                "thin_axes": self.thin_landmark_axes(pts_ref)}

    def thin_landmark_axes(self, pts_ref: np.ndarray,
                           fraction: float = 0.15) -> list[str]:
        """Axes along which the landmarks span less than *fraction* of the
        reference extent.

        A similarity fit from landmarks confined to one plane leaves the
        rotation about the in-plane axes unconstrained: the fit looks
        perfect at the landmarks and tilts away from them.  Measured on a
        900 um stack with all landmarks within 26 um in Z: 30-44 um error
        at the far corners against a whole-volume intensity fit.
        """
        if self.ref is None or not len(pts_ref):
            return []
        extent = np.array(self.ref.vol.shape) * np.array(self.ref.voxel)
        span = np.ptp(np.asarray(pts_ref, float), axis=0)
        return [ax for ax, sp, ex in zip("zyx", span, extent)
                if sp < fraction * ex]

    def refit_round(self, new_ref: np.ndarray, new_aligned: np.ndarray,
                    pool: bool = False) -> dict:
        """Refinement round from pairs clicked on the *aligned* overlay.

        Both clicks are in the reference frame: the overlay shows a feature
        at ``p_al`` where it belongs at ``p_ref``.  The correction
        ``C: p_ref -> p_al`` is fitted from this round alone and composed
        onto the current transform; with *pool* every pair collected so far
        is refit from scratch instead (this round's aligned clicks mapped
        into the moving frame through the transform they were clicked
        against).
        """
        tx_old = self._require_linear("a refinement round")
        new_ref = np.asarray(new_ref, float)
        new_al = np.asarray(new_aligned, float)
        if len(new_ref) != len(new_al) or len(new_ref) < 4:
            raise ValueError(f"each round needs >= 4 pairs, same count in both "
                             f"layers (got {len(new_ref)} reference / "
                             f"{len(new_al)} aligned)")
        residual = float(np.mean(np.linalg.norm(new_al - new_ref, axis=1)))
        new_mov = np.array([np.asarray(
            tx_old.TransformPoint(tuple(float(v) for v in p[::-1])))[::-1]
            for p in new_al])
        if pool:
            all_ref = np.vstack([self.pts_ref, new_ref])
            all_mov = np.vstack([self.pts_mov, new_mov])
            tx, rms, _ = fp.landmark_transform(all_ref, all_mov)
            line = (f"landmark round, {len(new_ref)} new pairs (residual "
                    f"{residual:.1f} um), refit on all {len(all_ref)} pairs, "
                    f"RMS {rms:.1f} um")
            self.commit(tx, line, all_ref, all_mov, kind="landmark")
        else:
            corr, rms, _ = fp.landmark_transform(new_ref, new_al)
            tx = fp.compose_affine(tx_old, corr)
            line = (f"landmark round, {len(new_ref)} pairs (residual "
                    f"{residual:.1f} um), correction RMS {rms:.1f} um")
            self.commit(tx, line, new_ref, new_mov, kind="landmark")
        return {"residual": residual, "rms": rms,
                "scale": fp.transform_summary(tx)["scale"]}

    def landmark_rms(self, tx: sitk.Transform | None = None
                     ) -> tuple[float, float] | None:
        """(RMS, max) landmark error in um for *tx* (default: current)."""
        tx = self.tx if tx is None else tx
        if tx is None or not len(self.pts_ref):
            return None
        errs = fp.landmark_error_um(tx, self.pts_ref, self.pts_mov)
        return float(np.sqrt((errs ** 2).mean())), float(errs.max())

    # ------------------------------------------------- global registration
    def register_global(
        self,
        metric: str = "mi",
        model: str = "affine",
        iterations: int = 300,
        sampling: float = 0.10,
        bspline: bool = False,
        grid_um: float = 500.0,
        bspline_iterations: int = 80,
        ref_mask: np.ndarray | None = None,
        mov_mask: np.ndarray | None = None,
        log: Callable[[str], None] = print,
    ) -> dict:
        """Intensity registration of the whole volume (affine, optional
        B-spline) starting from the current transform or identity.

        *metric*: ``"mi"`` across modalities, ``"correlation"`` within one.
        The result is flattened to a single affine when it has no B-spline
        stage, so landmark rounds and wiggles can continue from it.
        """
        self.require_loaded()
        initial = self.start_transform()
        tx, info = fp.register(
            self.ref.img, self.mov.img, initial,
            fixed_mask=ref_mask, moving_mask=mov_mask,
            do_bspline=bool(bspline), grid_um=float(grid_um),
            affine_iterations=int(iterations),
            bspline_iterations=int(bspline_iterations),
            sampling=float(sampling), metric=metric,
            affine_model=model, log=log)
        flat = fp.flatten_affine(tx)
        line = (f"global {model} on intensities ({metric}"
                f"{', + B-spline ' + format(grid_um, 'g') + ' um' if bspline else ''})"
                f"; stop: {info['affine_stop']}")
        self.commit(flat if flat is not None else tx, line, kind="global")
        info["linear"] = flat is not None
        return info

    def register_shape(
        self,
        ref_mask: np.ndarray,
        mov_mask: np.ndarray,
        model: str = "similarity",
        iterations: int = 300,
        bspline: bool = False,
        grid_um: float = 500.0,
        restrict_to: np.ndarray | None = None,
        log: Callable[[str], None] = print,
    ) -> dict:
        """Least-squares registration of two masks via signed distance fields:
        put the moving shape where the reference shape is.

        *restrict_to* (reference frame) drops moving-mask voxels that land
        outside it under the current transform -- structure with no
        counterpart in the reference would otherwise drag the fit.
        """
        self.require_loaded()
        initial = self.start_transform()
        mov_mask = np.asarray(mov_mask, bool)
        kept = 1.0
        if restrict_to is not None:
            before = max(int(mov_mask.sum()), 1)
            mov_mask = fp.restrict_mask_to_region(
                mov_mask, self.mov.img, np.asarray(restrict_to, bool),
                self.ref.img, initial)
            kept = mov_mask.sum() / before
        fixed_d = fp.distance_map(np.asarray(ref_mask, bool), self.ref.img)
        moving_d = fp.distance_map(mov_mask, self.mov.img)
        tx, info = fp.register(
            fixed_d, moving_d, initial,
            fixed_mask=(np.asarray(restrict_to, bool)
                        if restrict_to is not None else None),
            do_bspline=bool(bspline), grid_um=float(grid_um),
            affine_iterations=int(iterations), metric="meansquares",
            affine_model=model, log=log)
        flat = fp.flatten_affine(tx)
        line = (f"global {model} on shape (distance fields"
                f"{', + B-spline' if bspline else ''}); stop: "
                f"{info['affine_stop']}")
        self.commit(flat if flat is not None else tx, line, kind="global")
        info["linear"] = flat is not None
        info["moving_kept"] = kept
        return info

    # -------------------------------------------------------- local wiggle
    def wiggle(
        self,
        roi: np.ndarray,
        model: str = "rigid",
        metric: str = "correlation",
        use_moving_mask: bool = False,
        mask_threshold: float | None = None,
        log: Callable[[str], None] = print,
        **kwargs,
    ) -> dict:
        """ROI-confined intensity correction composed onto the current
        transform (:func:`fusion_pipeline.refine_local`, or the masked
        :func:`fusion_pipeline.refine_local_bone` when *use_moving_mask*).

        *kwargs* pass through: iterations, max_step_um, min_step_um,
        relaxation, gamma, weight, bright_percentile, bright_level,
        affine_stiffness.
        """
        self.require_loaded()
        tx0 = (sitk.AffineTransform(3) if self.tx is None
               else self._require_linear("a wiggle"))
        roi = np.asarray(roi, bool)
        if use_moving_mask:
            _, mask, thr = fp.aligned_bone_mask(self.ref.img, self.mov.img,
                                                tx0, threshold=mask_threshold)
            self.masks["moving aligned"] = mask
            tx, info = fp.refine_local_bone(
                self.ref.img, self.mov.img, tx0, roi, mask, model=model,
                log=log, **kwargs)
            info["mask_threshold"] = thr
            how = f"{model}/masked collision"
        else:
            tx, info = fp.refine_local(
                self.ref.img, self.mov.img, tx0, roi, model=model,
                metric=metric, log=log, **kwargs)
            how = f"{model}/{metric}"
        self.commit(tx, f"wiggle {how}: {info['rotation_deg']:.3f} deg, "
                        f"{info['shift_um']:.1f} um, scale {info['scale']:.4f}",
                    kind="wiggle")
        return info

    def revert_wiggles(self) -> list[str]:
        """Undo back to the state before the chain's first wiggle.

        Every step from that wiggle on is dropped -- landmark rounds or
        global steps made after it included, since they composed onto it.
        Returns the dropped log lines, oldest first (empty: no wiggle).
        """
        dropped: list[str] = []
        while self._undo and any(s["kind"] == "wiggle" for s in self.steps):
            dropped.insert(0, self.undo())
        if dropped:
            self.masks.pop("moving aligned", None)
        return dropped

    def roi_from(self, pts: np.ndarray | None, margin_um: float
                 ) -> np.ndarray | None:
        """Box ROI on the reference grid around *pts* (default: landmarks)."""
        self.require_loaded()
        if pts is None or not len(pts):
            pts = self.pts_ref if len(self.pts_ref) else None
        if pts is None:
            return None
        return fp.roi_box_mask(self.ref.img, np.asarray(pts, float),
                               margin_um=float(margin_um))

    # ------------------------------------------------- full-resolution check
    def overlap_box(self) -> tuple[np.ndarray, np.ndarray] | None:
        """Reference-frame bounding box (lo, hi in um) of the region where the
        moving volume lands under the current transform, clipped to the
        reference extent; ``None`` when there is no overlap."""
        self.require_loaded()
        tx = self.start_transform()
        lin = fp.flatten_affine(tx)
        inv = (lin.GetInverse() if lin is not None else tx.GetInverse())
        # voxel-centre extents, less one voxel of margin: interpolation is
        # only defined up to the last centre, and a check box must not be
        # zero-padded on its moving side
        mov_vox = np.array(self.mov.voxel)
        mov_org = np.array(self.mov.origin) + mov_vox
        mov_size = (np.array(self.mov.vol.shape) - 3) * mov_vox
        corners = [mov_org + np.array(c) * mov_size
                   for c in np.array(np.meshgrid([0, 1], [0, 1], [0, 1])).reshape(3, -1).T]
        mapped = np.array([np.array(inv.TransformPoint(tuple(p[::-1])))[::-1]
                           for p in corners])
        ref_vox = np.array(self.ref.voxel)
        ref_lo = np.array(self.ref.origin) + ref_vox
        ref_hi = ref_lo + (np.array(self.ref.vol.shape) - 3) * ref_vox
        lo = np.maximum(mapped.min(0), ref_lo)
        hi = np.minimum(mapped.max(0), ref_hi)
        if (hi <= lo).any():
            return None
        return lo, hi

    def default_check_centres(self, size_um: Sequence[float]) -> np.ndarray:
        """Centre plus the eight corners of the overlap region, each inset by
        half a box so the boxes lie inside it (fewer when the overlap is
        smaller than three boxes along an axis)."""
        box = self.overlap_box()
        if box is None:
            return np.empty((0, 3))
        lo, hi = box
        half = np.asarray(size_um, float) / 2.0
        lo_c, hi_c = lo + half, hi - half
        if (hi_c < lo_c).any():
            return np.array([(lo + hi) / 2.0])
        mid = (lo + hi) / 2.0
        centres = [mid]
        for c in np.array(np.meshgrid([0, 1], [0, 1], [0, 1])).reshape(3, -1).T:
            corner = lo_c + c * (hi_c - lo_c)
            # the overlap box is the bounding box of a rotated region, so a
            # corner box can still leave the moving data: pull it towards
            # the centre until it does not
            for f in np.linspace(1.0, 0.0, 21):
                cand = mid + f * (corner - mid)
                if not self._box_partial(cand, half):
                    break
            centres.append(cand)
        return np.unique(np.round(np.array(centres), 3), axis=0)

    def suggest_check_centre(self, size_um: Sequence[float]) -> np.ndarray | None:
        """Centre of the one check box most worth looking at.

        A fit's error grows with the distance from where it was anchored, so
        this is the overlap corner (see :meth:`default_check_centres`)
        farthest from the landmark centroid -- or from the overlap centre
        when there are no landmarks.  ``None`` when the volumes do not
        overlap.
        """
        box = self.overlap_box()
        if box is None:
            return None
        anchor = (self.pts_ref.mean(0) if len(self.pts_ref)
                  else (box[0] + box[1]) / 2.0)
        centres = self.default_check_centres(size_um)
        return centres[np.linalg.norm(centres - anchor, axis=1).argmax()]

    def _box_partial(self, centre: np.ndarray, half: np.ndarray) -> bool:
        """True when a box's corners map outside the moving data (voxel
        centres, one working-level voxel of margin) under the current
        transform."""
        tx = self.start_transform()
        vox = np.array(self.mov.voxel)
        lo = np.array(self.mov.origin) + vox
        hi = lo + (np.array(self.mov.vol.shape) - 3) * vox
        for c in np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).reshape(3, -1).T:
            p = centre + c * half
            m = np.array(tx.TransformPoint(tuple(p[::-1])))[::-1]
            if (m < lo).any() or (m > hi).any():
                return True
        return False

    def check_full_res(
        self,
        centres_um: Sequence[Sequence[float]],
        size_um: Sequence[float],
        mov_level: int = 0,
        residual: bool = True,
        metric: str = "mi",
        log: Callable[[str], None] | None = None,
    ) -> list[dict]:
        """Full-resolution patches through the current transform, with the
        residual translation per box (see :func:`fusion_pipeline.residual_shift`).

        Results are kept on the session (``checks``) together with the
        transform they were computed for, so a later save can record them.
        """
        self.require_loaded()
        tx = self.start_transform()
        lm_centroid = self.pts_ref.mean(0) if len(self.pts_ref) else None
        out = []
        for k, centre in enumerate(np.asarray(centres_um, float).reshape(-1, 3)):
            patch = fp.full_res_patch(
                self.ref.path, self.ref.channel, self.mov.path, self.mov.channel,
                tx, centre, size_um, ref_voxel_scale=self.ref.voxel_ratio,
                mov_voxel_scale=self.mov.voxel_ratio, mov_level=mov_level,
                mov_value_offset=self.mov.value_offset)
            if patch is None:
                if log:
                    log(f"box {k + 1} at {np.round(centre).astype(int)}: outside "
                        "the data, skipped")
                continue
            patch["index"] = k + 1
            patch["distance_to_landmarks"] = (
                float(np.linalg.norm(centre - lm_centroid))
                if lm_centroid is not None else None)
            patch["residual"] = None
            if residual:
                flat = [tag for tag, blk in (("reference", patch["ref"]),
                                             ("moving", patch["mov"]))
                        if blk.std() < 0.02 * max(abs(float(blk.mean())), 1e-6)]
                if patch["partial"]:
                    patch["skipped"] = "partial: box leaves the moving data"
                elif flat:
                    patch["skipped"] = f"flat: no structure in the {flat[0]} box"
                else:
                    patch["residual"] = fp.residual_shift(
                        patch["ref"], patch["mov"], patch["voxel"], metric=metric)
            out.append(patch)
        self.checks, self.checks_tx = out, tx
        return out

    def checks_summary(self) -> list[dict]:
        """JSON-ready summary of the last check, if it belongs to the current
        transform (empty otherwise)."""
        if not self.checks or self.checks_tx is not self.tx:
            return []
        return [{"centre_um": c["centre"],
                 "distance_to_landmarks_um": c.get("distance_to_landmarks"),
                 "residual_um": (c["residual"]["shift_um"] if c.get("residual") else None),
                 "residual_magnitude_um": (c["residual"]["magnitude_um"]
                                           if c.get("residual") else None),
                 "reliable": (c["residual"]["reliable"] if c.get("residual") else None),
                 "skipped": c.get("skipped")}
                for c in self.checks]

    # ------------------------------------------------------------ preview
    def preview(self, tx: sitk.Transform | None = None) -> np.ndarray:
        """Moving volume resampled onto the reference grid through *tx*."""
        self.require_loaded()
        return fp.resample_np(self.mov.img, self.ref.img,
                              self.start_transform() if tx is None else tx)

    def summary_line(self) -> str:
        if self.tx is None:
            return "no transform yet"
        s = fp.transform_summary(self.tx)
        if not s["linear"]:
            return f"{s['kind']} (non-linear), {len(self.log)} step(s)"
        return (f"{s['rotation_deg']:.2f} deg, {s['shift_um']:.1f} um, "
                f"scale {s['scale']:.4f}"
                + (", mirrored" if s["mirrored"] else "")
                + (f", anisotropy {s['anisotropy']:.2%}"
                   if s["anisotropy"] > 1e-4 else "")
                + f"; {len(self.log)} step(s)")

    # ------------------------------------------------------------ registry
    def default_name(self) -> str:
        self.require_loaded()
        return fp.default_transform_name(
            self.mov.path, self.mov.channel, self.mov.channel_name,
            self.ref.channel, self.ref.channel_name)

    def save(self, name: str | None = None, what: str = "chain") -> dict:
        """Store a transform in the reference file's registry.

        *what*: ``"chain"`` saves the current transform (every step);
        ``"landmarks"`` saves the state after the last landmark step,
        leaving later global / wiggle refinements out.
        """
        self.require_loaded()
        if self.tx is None:
            raise RuntimeError("nothing to save -- no transform yet")
        if what == "chain":
            tx, pts_ref, pts_mov, log = (self.tx, self.pts_ref, self.pts_mov,
                                         list(self.log))
        elif what == "landmarks":
            state = self.landmark_state()
            if state is None:
                raise RuntimeError("no landmark step in the chain -- fit "
                                   "landmarks first, or save the full chain")
            tx, pts_ref, pts_mov, n = state
            log = list(self.log[:n])
        else:
            raise ValueError(f"what must be 'chain' or 'landmarks', got {what!r}")
        meta = {
            "ref_path": self.ref.path, "ref_channel": self.ref.channel,
            "ref_channel_name": self.ref.channel_name,
            "ref_voxel_ratio": self.ref.voxel_ratio,
            "moving_path": self.mov.path, "moving_channel": self.mov.channel,
            "moving_channel_name": self.mov.channel_name,
            "moving_voxel_ratio": self.mov.voxel_ratio,
            "moving_prescale": self.mov.prescale,
            "moving_value_offset": self.mov.value_offset,
            "saved": ("full chain" if what == "chain"
                      else "up to the last landmark step"),
            "log": log,
        }
        if what == "chain" and self.checks_summary():
            meta["full_res_check"] = self.checks_summary()
        return fp.save_transform(self.ref.path, name or self.default_name(),
                                 tx, meta, pts_ref, pts_mov,
                                 root=self.output_dir)

    def stored(self) -> list[dict]:
        if self.ref is None:
            return []
        return stored_transforms(self.ref.path)

    def delete_stored(self, name: str) -> None:
        self.require_loaded()
        fp.delete_transform(self.ref.path, name, root=self.output_dir)

    def load_stored(self, name: str) -> tuple[dict, list[str]]:
        """Make a stored transform the current one (a fresh chain).

        Returns the record and a list of warnings: a voxel-ratio mismatch
        between the stored fit and the current load means the transform
        would land in the wrong frame; a different moving file is legal
        (that is how a transform initialises another channel) but noted.
        """
        self.require_loaded()
        tx, pts_ref, pts_mov, meta = fp.load_transform(self.ref.path, name,
                                                       root=self.output_dir)
        warnings = []
        for key, ds in (("ref_voxel_ratio", self.ref),
                        ("moving_voxel_ratio", self.mov)):
            if key in meta and not np.allclose(np.asarray(meta[key], float),
                                               np.asarray(ds.voxel_ratio),
                                               rtol=1e-4):
                warnings.append(
                    f"stored {key} {np.round(meta[key], 4).tolist()} differs "
                    f"from the current load {np.round(ds.voxel_ratio, 4).tolist()}"
                    " -- reload section 1 with matching voxel / pre-scale "
                    "settings or the transform lands in the wrong frame")
        stored_mov = meta.get("moving_path")
        if stored_mov and Path(stored_mov).resolve() != self.mov.path.resolve():
            warnings.append(f"stored transform was fitted on "
                            f"{Path(stored_mov).name}, the current moving "
                            f"file is {self.mov.path.name}")
        elif stored_mov and meta.get("moving_channel") != self.mov.channel:
            warnings.append(f"stored transform was fitted on channel "
                            f"{meta.get('moving_channel')}, now refining "
                            f"channel {self.mov.channel} with it as start")
        self.reset()
        self.commit(tx, f"loaded '{meta.get('name', name)}' "
                        f"({len(meta.get('log', []))} stored steps folded in)",
                    np.asarray(pts_ref, float), np.asarray(pts_mov, float),
                    kind="loaded")
        self._undo = []                       # a loaded chain starts here
        return meta, warnings

    # -------------------------------------------------------------- fusion
    def fusion_plan(self) -> list[dict]:
        """One row per channel of every file the session knows about.

        Files: the reference, the current moving file and every moving file
        a stored transform was fitted on.  Each row carries the transform
        choices that apply to its file (``identity`` for the reference
        grid, the current unsaved transform for the current moving file,
        and every stored transform fitted on that file) and a default.
        """
        self.require_loaded()
        stored = self.stored()
        files: dict[Path, list[str]] = {}

        def _add(path: Path) -> None:
            path = Path(path)
            if path.resolve() not in {p.resolve() for p in files}:
                try:
                    files[path] = list(read_geometry(path).channel_names)
                except Exception:
                    pass

        _add(self.ref.path)
        _add(self.mov.path)
        for rec in stored:
            if rec.get("moving_path"):
                _add(Path(rec["moving_path"]))

        rows = []
        for path, names in files.items():
            is_ref = path.resolve() == self.ref.path.resolve()
            is_mov = path.resolve() == self.mov.path.resolve()
            choices = [IDENTITY] if is_ref else []
            if is_mov and self.tx is not None:
                choices.append(CURRENT)
            mine = [r for r in stored
                    if r.get("moving_path")
                    and Path(r["moving_path"]).resolve() == path.resolve()]
            mine = mine[::-1]                     # newest first
            choices += [r["name"] for r in mine]
            if not choices:
                choices = [IDENTITY]
            for c, cname in enumerate(names):
                # A channel that was itself registered defaults to what was
                # fitted on it: the current chain while it is being worked
                # on, else its newest stored transform.  Other channels of
                # a moving file take the file's newest transform; reference
                # channels are copied through.
                fitted = next((r["name"] for r in mine
                               if r.get("moving_channel") == c), None)
                if is_mov and c == self.mov.channel and self.tx is not None:
                    default = CURRENT
                elif fitted is not None:
                    default = fitted
                else:
                    default = IDENTITY if is_ref else choices[0]
                rows.append({
                    "path": path, "channel": c, "channel_name": cname,
                    "name": cname if is_ref else f"{path.stem}: {cname}",
                    "choices": choices, "default": default,
                    "include": (is_ref or (is_mov and c == self.mov.channel)
                                or fitted is not None),
                })
        return rows

    def deviation_um(self, tx_a: sitk.Transform, tx_b: sitk.Transform) -> float:
        """Largest disagreement of two transforms over the reference volume
        (checked at its eight corners and centre), in micrometres."""
        self.require_loaded()
        size = np.array(self.ref.img.GetSize(), float)
        pts = [self.ref.img.TransformContinuousIndexToPhysicalPoint(
                   [float(v) for v in idx])
               for idx in np.array(np.meshgrid([0, 1], [0, 1], [0, 1])).reshape(3, -1).T
               * (size - 1)]
        pts.append(self.ref.img.TransformContinuousIndexToPhysicalPoint(
            [float(v) for v in (size - 1) / 2]))
        return float(max(np.linalg.norm(np.array(tx_a.TransformPoint(q))
                                        - np.array(tx_b.TransformPoint(q)))
                         for q in pts))

    def resolve_transform(self, choice: str
                          ) -> tuple[sitk.Transform | None, tuple | None]:
        """(transform, moving voxel ratio) for a fusion-table choice."""
        if choice == IDENTITY:
            return None, None
        if choice == CURRENT:
            if self.tx is None:
                raise RuntimeError("no current transform")
            return self.tx, self.mov.voxel_ratio
        tx, _, _, meta = fp.load_transform(self.ref.path, choice,
                                           root=self.output_dir)
        return tx, tuple(meta.get("moving_voxel_ratio", (1.0, 1.0, 1.0)))

    def fuse(
        self,
        rows: Sequence[dict],
        out_path: str | Path,
        progress: Callable[[int, int], None] | None = None,
    ) -> Path:
        """Write the fused file from table rows ``{path, channel, transform
        (choice), name, level}``."""
        self.require_loaded()
        specs = []
        for row in rows:
            tx, ratio = self.resolve_transform(row["transform"])
            specs.append(fp.FusionChannel(
                row["path"], row["channel"], transform=tx,
                level=int(row.get("level", 0)), name=row.get("name") or None,
                voxel_scale=ratio))
        return fp.fuse_channels_to_ims(
            self.ref.path, specs, out_path,
            ref_voxel_scale=self.ref.voxel_ratio, progress=progress)


# ----------------------------------------------------------------------------
# napari helpers
# ----------------------------------------------------------------------------

LAYER_REF = "reference"
LAYER_MOV = "moving"
LAYER_ALIGNED = "moving aligned"
PTS_REF, PTS_MOV = "pts_ref", "pts_mov"
PTS_REF_NEW, PTS_MOV_NEW = "pts_ref_new", "pts_mov_new"
PTS_ROI = "pts_ROI"
PTS_CHECK = "pts_check"
LAYER_CHECK_ROI = "check ROI"
POINT_SIZE_UM = 5.0     # points layers are unscaled: size is in micrometres


def _limits(vol: np.ndarray) -> list[float]:
    step = max(1, int(round((vol.size / 2e7) ** (1 / 3))))   # ~20 M samples
    sample = vol[::step, ::step, ::step]
    return [float(v) for v in np.percentile(sample, [1, 99.8])]


def replace_image(viewer, name: str, data: np.ndarray, voxel, origin,
                  colormap: str, visible: bool = True) -> None:
    if name in viewer.layers:
        viewer.layers.remove(name)
    viewer.add_image(data, name=name, scale=voxel, translate=origin,
                     colormap=colormap, blending="additive",
                     contrast_limits=_limits(data), visible=visible)


def replace_labels(viewer, name: str, mask: np.ndarray, voxel, origin,
                   color: str, opacity: float = 0.4) -> None:
    if name in viewer.layers:
        viewer.layers.remove(name)
    viewer.add_labels(np.asarray(mask).astype(np.uint8), name=name,
                      scale=voxel, translate=origin, opacity=opacity,
                      colormap={1: color, None: "transparent"})


def ensure_points(viewer, name: str, color: str):
    if name not in viewer.layers:
        viewer.add_points(ndim=3, name=name, size=POINT_SIZE_UM,
                          face_color=color, out_of_slice_display=True)
    return viewer.layers[name]


def points(viewer, name: str) -> np.ndarray:
    if viewer is None or name not in viewer.layers:
        return np.empty((0, 3))
    return np.asarray(viewer.layers[name].data, float).reshape(-1, 3)


def open_viewer(session: FusionSession, title: str = "Dataset fusion"):
    """napari viewer with both datasets and the landmark layers."""
    import napari

    session.require_loaded()
    viewer = napari.Viewer(title=title)
    session.viewer = viewer
    replace_image(viewer, LAYER_REF, *session.ref.display, "green")
    replace_image(viewer, LAYER_MOV, *session.mov.display, "gray")
    ensure_points(viewer, PTS_REF, "red")
    ensure_points(viewer, PTS_MOV, "cyan")
    return viewer


def show_aligned(session: FusionSession) -> None:
    """Refresh the aligned-overlay layer from the current transform.

    Without a transform the overlay is removed and the raw moving layer
    shown again, so the viewer always reflects the chain's state.
    """
    viewer = session.viewer
    if viewer is None:
        return
    if not session.has_transform:
        if LAYER_ALIGNED in viewer.layers:
            viewer.layers.remove(LAYER_ALIGNED)
        if LAYER_MOV in viewer.layers:
            viewer.layers[LAYER_MOV].visible = True
        return
    ref = session.ref
    replace_image(viewer, LAYER_ALIGNED, session.preview(), ref.voxel,
                  ref.origin, "magenta")
    if LAYER_MOV in viewer.layers:
        viewer.layers[LAYER_MOV].visible = False


ALIGNED_COLORS = ("magenta", "yellow", "cyan", "red", "blue", "bop orange",
                  "bop purple")


def add_aligned(session: FusionSession, label: str = "") -> str | None:
    """Add the current transform's preview as a *new* layer.

    Unlike :func:`show_aligned`, earlier overlays are left in place (each
    with its own colour), so the effect of a registration step can be
    judged against the overlay it started from.  Returns the layer name.
    """
    viewer = session.viewer
    if viewer is None or not session.has_transform:
        return None
    ref = session.ref
    name = f"aligned step {len(session.log)}" + (f": {label}" if label else "")
    n_before = sum(1 for lyr in viewer.layers if lyr.name.startswith("aligned step"))
    color = ALIGNED_COLORS[n_before % len(ALIGNED_COLORS)]
    replace_image(viewer, name, session.preview(), ref.voxel, ref.origin, color)
    if LAYER_MOV in viewer.layers:
        viewer.layers[LAYER_MOV].visible = False
    return name


def refresh_viewer(session: FusionSession) -> None:
    """Point an open viewer at a newly loaded dataset pair.

    The reference and moving image layers are replaced, every overlay of
    the previous pair (aligned previews, masks, ROI) is removed and the
    landmark layers are emptied, so the next registration starts from a
    clean view without closing the window.
    """
    viewer = session.viewer
    if viewer is None:
        return
    keep = {LAYER_REF, LAYER_MOV, PTS_REF, PTS_MOV}
    session.checks, session.checks_tx = [], None
    for name in [lyr.name for lyr in viewer.layers]:
        if name not in keep:
            viewer.layers.remove(name)
    replace_image(viewer, LAYER_REF, *session.ref.display, "green")
    replace_image(viewer, LAYER_MOV, *session.mov.display, "gray")
    restore_landmarks(session)


def remove_stale_overlays(session: FusionSession,
                          extra: Sequence[str] = ()) -> list[str]:
    """Remove ``aligned step N`` layers of steps no longer in the chain,
    plus the layers named in *extra*; returns the removed names."""
    viewer = session.viewer
    if viewer is None:
        return []
    removed = []
    for name in [lyr.name for lyr in viewer.layers]:
        head = name.split(":")[0]
        stale = (head.startswith("aligned step ")
                 and head[len("aligned step "):].isdigit()
                 and int(head[len("aligned step "):]) > len(session.log))
        if stale or name in extra:
            viewer.layers.remove(name)
            removed.append(name)
    return removed


def box_from_points(pts_um: np.ndarray, size_um: Sequence[float]
                    ) -> tuple[np.ndarray, np.ndarray]:
    """Check box ``(centre, size)`` in um from clicked points.

    One point is the centre of a *size_um* box; more points span their
    bounding box, with *size_um* filling any axis they do not span (points
    clicked in one Z slice give a box of the default depth).
    """
    pts = np.asarray(pts_um, float).reshape(-1, 3)
    if not len(pts):
        raise ValueError("box_from_points needs at least one point")
    lo, hi = pts.min(0), pts.max(0)
    size = np.where(hi - lo > 0, hi - lo, np.asarray(size_um, float))
    return (lo + hi) / 2.0, size


CHECK_PREFIX = "check "


def clear_insets(session: FusionSession) -> None:
    viewer = session.viewer
    if viewer is None:
        return
    for name in [lyr.name for lyr in viewer.layers]:
        if name.startswith(CHECK_PREFIX) and name != LAYER_CHECK_ROI:
            viewer.layers.remove(name)


def add_insets(session: FusionSession, checks: Sequence[dict]) -> list[str]:
    """Full-resolution check boxes as image layers at their world position:
    ``check N ref`` (green) and ``check N mov`` (magenta) over the coarse
    overview.  Earlier check layers are removed first."""
    viewer = session.viewer
    if viewer is None:
        return []
    clear_insets(session)
    names = []
    for c in checks:
        for tag, data, color in (("ref", c["ref"], "green"),
                                 ("mov", c["mov"], "magenta")):
            name = f"{CHECK_PREFIX}{c['index']} {tag}"
            replace_image(viewer, name, data, c["voxel"], c["origin"], color)
            names.append(name)
    return names


def restore_landmarks(session: FusionSession) -> None:
    viewer = session.viewer
    if viewer is None:
        return
    ensure_points(viewer, PTS_REF, "red").data = session.pts_ref
    ensure_points(viewer, PTS_MOV, "cyan").data = session.pts_mov
    for name in (PTS_REF_NEW, PTS_MOV_NEW):
        if name in viewer.layers:
            viewer.layers[name].data = np.empty((0, 3))
