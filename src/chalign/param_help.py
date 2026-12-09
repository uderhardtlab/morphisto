"""
src/chalign/param_help.py
What every parameter of ``notebooks/X_channel_alignment.ipynb`` does, and
what raising or lowering it costs or buys.

One dict per notebook section, keyed like the section's widget map (the keys
of its saved defaults, plus the widgets that are not saved).  The notebook
renders each entry twice from this one text: as the widget's hover tooltip
(``morphisto_widgets.set_tooltips``) and as a row of the section's collapsed
parameter guide (``morphisto_widgets.param_guide``).

A numeric parameter has ``higher`` / ``lower``; a choice, a switch or a list
has ``options`` instead.  Plain ASCII: the text is shown in tooltips.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Param:
    """Help for one parameter.

    Attributes
    ----------
    label : str
        Name as the widget shows it.
    what : str
        What it does.
    higher, lower : str
        Consequence of raising / lowering a numeric parameter.
    options : str
        For a choice, switch or list: what each option means.
    """

    label: str
    what: str
    higher: str = ""
    lower: str = ""
    options: str = ""


_REPRESENTATION = (
    "gradient: edges (gradient magnitude of the log intensity) -- for channels "
    "that share boundaries but not intensity patterns, e.g. autofluorescence vs. "
    "an antibody stain. log: log intensity -- for channels showing the same "
    "structures; bright structures do not dominate. linear: raw intensity -- "
    "dominated by the brightest structures, rarely better.")

_GRADIENT = dict(
    what="Scale (Gaussian sigma) at which edges are computed; used by the gradient "
         "representation only.",
    higher="Only large boundaries count (tissue outline, large vessels): robust on "
           "dissimilar channels, less precise.",
    lower="Fine edges count: more precise but noisier. Below half a voxel of the "
          "chosen level it has no further effect.")


DATASET = {
    "file": Param(
        "Lightsheet .ims",
        "The multi-channel Imaris file to align. It is only read.",
        options="Browse, then Load. Results go to "
                "<workspace>/X_channel_alignment/<file stem>/."),
    "line": Param(
        "Lightsheet line",
        "Excitation laser and emission band of the channel, recorded with the results.",
        options="as inferred: what the file, the LuxControl name (chan:N) or a dye name "
                "gave. 488 / 561 / 642 / 785: the MuVi line with the centre of its "
                "emission band. Changes no measurement."),
    "ref": Param(
        "Reference",
        "Channel every moving channel is measured against; copied unchanged on export.",
        options="Pick the channel with the most structure shared with the others "
                "(usually the autofluorescence-rich short-wavelength channel). A weakly "
                "structured reference lowers the NCC and costs inliers in every channel."),
    "mov": Param(
        "Moving",
        "Channels whose displacement is measured and corrected (Ctrl/Shift-click for "
        "several).",
        options="Each channel adds matching time. Leave derived channels (masks, "
                "probabilities) out: at export they take the field of the channel they "
                "were computed from."),
    "det_axis": Param(
        "Detection axis",
        "File axis the detection objective looks along (usually z).",
        options="Defines the depth below the surface used by the profiles (D4) "
                "and the depth model (D5). A wrong axis makes those terms "
                "meaningless; the matching itself is unaffected."),
    "det_side": Param(
        "Depth from",
        "Surface the depth is measured from.",
        options="both: fused dual view, depth to the nearer surface (MuVi). start / end: "
                "single view from index 0 / from the last index."),
    "ill_axis": Param(
        "Illumination axis",
        "File axis the light sheet propagates along.",
        options="Defines the sheet path coordinate of the profiles and the depth model. "
                "A wrong axis makes the sheet-path terms meaningless."),
    "ill_side": Param(
        "Sheet from",
        "Side the sheet enters from.",
        options="both: dual-sided illumination, path to the nearer entry side. "
                "start / end: single side."),
    "tile": Param(
        "Tile pitch y, x (um)",
        "Camera field of view minus overlap in a tiled acquisition; blank = one field "
        "of view.",
        options="Set it for a mosaic: field-of-view terms (magnification, curvature) are "
                "then fitted per tile (D5) and D8 can fit per-tile "
                "offsets. A wrong pitch puts tile borders in the wrong place, and those "
                "terms then fit noise."),
    "tile_off": Param(
        "Tile offset y, x (um)",
        "Position of the first tile's corner in the volume.",
        options="Only used with a tile pitch. Shifts where the tile borders fall; get it "
                "wrong and per-tile terms straddle two tiles."),
    "mask_um": Param(
        "Mask level (um)",
        "Voxel size of the pyramid level the specimen mask is built on (nearest level; "
        "it is loaded whole for every selected channel).",
        higher="Faster, little memory; coarser outline and depth map, thin tissue can "
               "drop out of the mask and lose its blocks.",
        lower="Finer outline and depth; each halving loads ~8x more data -- slow and "
              "memory-heavy on large volumes."),
    "mask_smooth": Param(
        "Mask smooth (um)",
        "Gaussian blur of the mean channel before the (log-scale Otsu) threshold.",
        higher="Smoother envelope that follows tissue density rather than single "
               "structures; may take in background next to bright tissue.",
        lower="Follows the stain more closely; sparse labelling leaves holes and "
              "ragged edges."),
    "mask_close": Param(
        "Mask closing (um)",
        "Radius of the morphological closing after the threshold (then the largest "
        "piece is kept and holes are filled).",
        higher="Bridges larger gaps and clefts; the mask grows into concavities between "
               "tissue lobes.",
        lower="Keeps concavities; a gap can split the specimen, and only the largest "
              "piece survives."),
}


RUN = {
    "psf_mode": Param(
        "PSF matching",
        "How Run alignment equalises the resolution of each channel pair before the "
        "final map.",
        options="automatic: tune the blur per channel when the first map has at least 150 "
                "inlier blocks, else skip it and say so. known: apply the z, xy blur "
                "entered (positive blurs the reference). none: match the channels as "
                "they are."),
    "psf_known": Param(
        "z, xy (um)",
        "Known signed blur used with 'known': positive blurs the reference, negative the "
        "moving channel (knee 561 / 642: 4, -1).",
        higher="Larger magnitude: stronger blur of that channel; equalises larger PSF "
               "differences, but over-blurring costs precision.",
        lower="Toward 0: less blur; 0, 0 = none."),
}


CHECK = {
    "fl_level": Param(
        "Preview level",
        "Pyramid level resampled through the field by Review whole image.",
        higher="Coarser: quick.",
        lower="Finer: detailed, but the whole level is resampled -- slow and "
              "memory-heavy."),
    "fl_box": Param(
        "Box (um)",
        "Edge of the full-resolution box resampled by Review ROI.",
        higher="More context; slower, more memory.",
        lower="Quick; too small a box gives a meaningless correlation."),
}


PRIOR = {
    "lvl_coarse": Param(
        "Level",
        "Pyramid level of the coarse pass (pre-set to ~3.5 um voxels on Load).",
        higher="Coarser: faster and reaches large offsets cheaply; less precise prior, "
               "small blocks get too few voxels.",
        lower="Finer: more precise prior, slower; the same Max shift costs more voxels "
              "of search."),
    "c_block": Param(
        "Block (um)",
        "Edge of each coarse block (one value, or z, y, x); about 5x Max shift "
        "(300 um for 60 um, 200 um for 40 um).",
        higher="More shared structure per block, room for a larger Max shift; fewer "
               "blocks fit along a thin axis.",
        lower="More local; below 4x Max shift the search cannot reach the full shift "
              "(it covers at most a quarter of the block), and much smaller stops "
              "Estimate prior with 'block too small'."),
    "c_spacing": Param(
        "Spacing (um)",
        "auto (default): spaced to hold about Max blocks blocks inside the specimen, at "
        "least Block / 3 apart; or a number (distance between block centres).",
        higher="A number above auto: fewer blocks; on a crop too few for the fit (an "
               "affine prior needs 12 inliers, about 3x as many blocks).",
        lower="A number below auto: more blocks, overlapping below Block (fine for the "
              "prior); Max blocks then takes an even random subset."),
    "c_shift": Param(
        "Max shift (um)",
        "Search half-width of the coarse pass around zero: the largest offset to find "
        "(about 24 um in z between 561 and 642 nm on the knee data, plus its variation "
        "across the specimen).",
        higher="Reaches larger channel offsets; needs a larger Block (about 5x), more "
               "chance of a wrong peak.",
        lower="Faster, fewer false peaks; offsets beyond 90% of it are rejected as "
              "'bound' and the prior misses them."),
    "c_rep": Param(
        "Representation",
        "What is correlated in the coarse pass.",
        options=_REPRESENTATION),
    "c_smooth": Param(
        "Low-pass (um)",
        "Gaussian low-pass of the coarse correlation; the high-pass is set to 15x this "
        "value.",
        higher="Suppresses noise and fine detail: robust on dissimilar channels, broader "
               "peak, less precise.",
        lower="Sharper, more precise peak; noise and channel-specific detail can create "
              "false peaks."),
    "c_grad": Param("Gradient sigma (um)", **_GRADIENT),
    "c_max": Param(
        "Max blocks",
        "Blocks in the coarse map: with Spacing auto the grid is sized to hold about "
        "this many; with a number, a random subset beyond it.",
        higher="More blocks for the fit, slower.",
        lower="Faster; with few inliers the affine fit gets unreliable (12 minimum)."),
    "c_model": Param(
        "Prior model",
        "Model fitted to the coarse map; it becomes the search centre of the fine pass.",
        options="affine: offset plus gradients (magnification, tilt, axial scale); needs "
                "12 inlier blocks -- the default. translation: one offset per axis; for "
                "few or noisy coarse blocks (needs 4). When an affine fit has too few "
                "inliers, a translation prior is used instead and the report says so."),
    "use_prior": Param(
        "Use prior for the fine pass",
        "Centre the fine searches (D2, D6 and D7) on the prior.",
        options="on: the fine Max shift only has to cover the deviation from the prior. "
                "off: searches start at zero shift -- only for channels already aligned "
                "to within the fine Max shift."),
}


MEASURE = {
    "lvl_fine": Param(
        "Level",
        "Pyramid level of the displacement map; also used by fiducials (D6) and "
        "PSF tuning (D7).",
        higher="Coarser: much less data, faster; larger voxels limit the precision and "
               "fine shared structure is lost.",
        lower="Level 0 gives full-resolution precision; slowest."),
    "f_block": Param(
        "Block (um)",
        "Edge of each block (one value, or z, y, x); 80-150 um is typical.",
        higher="More shared structure, fewer failed matches; averages over local "
               "variation, slower per block.",
        lower="Resolves local variation; more blocks fail the confidence test, and the "
              "block must leave a core after taper and search (Plan warns)."),
    "f_spacing": Param(
        "Spacing (um)",
        "auto (default): spaced to hold about Max blocks blocks inside the specimen, at "
        "least Block / 3 apart; or a number. Also sets the automatic neighbour radius "
        "(D3).",
        higher="A number above auto: fewer blocks, faster, coarser map; on a crop too "
               "few inliers for a field.",
        lower="Denser map (below Block the blocks overlap), slower; with a number, "
              "capped by Max blocks."),
    "f_shift": Param(
        "Max shift (um)",
        "Search half-width around the prior (or around zero without one).",
        higher="Tolerates a poor prior; more false peaks, more data read, needs larger "
               "blocks.",
        lower="Faster and unambiguous; true deviations beyond 90% of it are rejected as "
              "'bound'. ~8 um after a coarse prior, ~4 um in a refinement pass."),
    "f_rep": Param(
        "Representation",
        "What is correlated in the fine pass.",
        options=_REPRESENTATION),
    "f_white": Param(
        "Whitening p",
        "Normalisation of the cross-spectrum, 0 to 1: 1 = phase correlation, 0 = plain "
        "cross-correlation.",
        higher="Sharp peak, all spatial frequencies count equally; sensitive to noise.",
        lower="Smoother, robust to noise; the brightest structures dominate, which "
              "biases pairs whose bright structures differ."),
    "f_smooth": Param(
        "Low-pass (um)",
        "Gaussian low-pass of the correlation (at least half a voxel).",
        higher="Suppresses shot noise and PSF differences; broader peak, less precise.",
        lower="Sharper, more precise peak; noise-driven false peaks."),
    "f_high": Param(
        "High-pass (um)",
        "Gaussian high-pass: intensity variation larger than this is ignored (0 = off).",
        higher="Keeps larger structures, but also illumination gradients, which differ "
               "per wavelength and bias the match.",
        lower="Removes more large-scale signal; near the structure size only fine "
              "texture is left and the NCC drops. Keep it well above Low-pass."),
    "f_grad": Param("Gradient sigma (um)", **_GRADIENT),
    "f_zero": Param(
        "Max zero fraction",
        "Blocks with a larger fraction of voxels zero in both channels (padding) are "
        "skipped: a shared zero edge pulls the match to zero shift. Zeros in one "
        "channel only (background subtracted to zero) do not count.",
        higher="Keeps blocks at data borders and pre-zeroed background; they are biased "
               "toward zero shift.",
        lower="Stricter; fewer blocks near borders of cropped or masked data."),
    "f_max": Param(
        "Max blocks",
        "Blocks in the map: with Spacing auto the grid is sized to hold about this "
        "many; with a number, a random subset beyond it.",
        higher="Denser map, better field fit; time grows linearly (~25-45 blocks/s). "
               "Raise it for a refinement pass.",
        lower="Quick look; below ~300 blocks a pair sharing little structure (a quarter "
              "of the blocks pass) has too few inliers for a field."),
    "workers": Param(
        "Workers",
        "Parallel workers for every block step (prior, map, fiducials, PSF tuning) and "
        "the export threads.",
        higher="Faster up to the core count and disk throughput; each worker process "
               "takes ~0.5 GB of RAM.",
        lower="Less RAM and disk load; slower."),
    "backend": Param(
        "Parallel",
        "How block matching runs in parallel.",
        options="auto: processes from 100 blocks on, threads below (and as fallback). "
                "processes: ~2x faster, start once (~4 s), ~0.5 GB each. threads: no "
                "extra processes, capped near 25 blocks/s."),
    "use_psf": Param(
        "Apply PSF matching (D7)",
        "Blur the sharper channel by the D7 value before matching.",
        options="on: equalises the resolution of the pair (takes effect at the next "
                "Measure). off: matches the channels as they are."),
}


CLEAN = {
    "min_ratio": Param(
        "Min peak ratio",
        "Main correlation peak over the next highest one; ~1 means no clear peak.",
        higher="Only unambiguous matches; fewer inliers, gaps in weakly structured "
               "regions.",
        lower="Keeps more blocks; ambiguous ones (repetitive or flat structure) pass and "
              "rely on the neighbour test."),
    "min_ncc": Param(
        "Min NCC after",
        "Correlation of the band-passed blocks after the shift. Blocks whose NCC the "
        "shift lowered (by more than 0.02) are always rejected.",
        higher="Only well-shared structure; fewer inliers, especially between "
               "dissimilar stains.",
        lower="More blocks; poorly shared blocks pass with noisy displacements."),
    "radius": Param(
        "Neighbour radius (um)",
        "Neighbourhood of the consistency test; 0 = 1.75 grid spacings.",
        higher="Median over more neighbours, robust; true field variation within the "
               "radius counts as deviation, so blocks in regions of strong local change "
               "are rejected.",
        lower="More local; blocks with fewer than 3 neighbours are not tested at all."),
    "mad_k": Param(
        "Neighbour k",
        "Rejection limit in robust SDs of the neighbour deviations.",
        higher="Lenient: outliers survive.",
        lower="Strict: real local variation is rejected."),
    "floor": Param(
        "Neighbour floor (um)",
        "Deviation always tolerated, whatever k gives.",
        higher="Small outliers survive even on a very consistent map.",
        lower="Tighter on a quiet map; normal scatter can be rejected."),
}


EXPLORE = {
    "ch_plot": Param(
        "Channel",
        "Moving channel shown by Plot and Vectors in napari.",
        options="Lists the moving channels of the measured map."),
    "exag": Param(
        "Arrow exaggeration",
        "Factor by which displacement arrows are lengthened (field views, napari "
        "vectors, fiducial shifts). Display only.",
        higher="Small displacements become visible; large ones overlap.",
        lower="Closer to true length (1 = true); sub-um shifts become invisible."),
}


DIAGNOSE = {
    "fold": Param(
        "Fold size (um)",
        "Edge of the cubes held out together in the cross-validation of the model "
        "ladder.",
        higher="Stricter test of extrapolation; on a small volume few cubes make the "
               "scores noisy.",
        lower="Held-out blocks sit next to training blocks, so flexible models "
              "interpolate and look better than they are; keep it above ~2 block "
              "spacings."),
    "tol": Param(
        "Tolerance",
        "The recommended model is the simplest within (1 + tolerance) x the best "
        "cross-validated error (0.05 = 5%).",
        higher="Favours simpler models.",
        lower="Picks more flexible models for small gains."),
}


FIDUCIALS = {
    "fd_block": Param(
        "Block (um)",
        "Edge of the blocks searched for spots (at the D2 level).",
        higher="More spots per block, more data read per block.",
        lower="Faster; fewer spots, and spots near block faces are not fitted."),
    "fd_spacing": Param(
        "Spacing (um)",
        "Distance between those blocks.",
        higher="Sparser sampling: fewer pairs, faster.",
        lower="More blocks and pairs, slower (overlaps are de-duplicated)."),
    "fd_max": Param(
        "Max blocks",
        "Upper limit on the number of blocks; a random subset beyond it.",
        higher="More pairs, slower.",
        lower="Faster; fewer pairs, noisier held-out statistics."),
    "sp_sigma": Param(
        "Spot sigma z,y,x (um)",
        "Expected apparent spot size (object blurred by the PSF); tunes the detector "
        "and the +-2 sigma fit patch. Set it to the median sigma the log reports.",
        higher="Finds larger blobs, misses small granules; larger patches catch "
               "neighbours, so fewer spots count as isolated.",
        lower="Finds small granules and more noise; objects wider than 3x the expected "
              "sigma are rejected."),
    "sp_thr": Param(
        "Threshold (SD)",
        "Detection limit in robust SDs of the difference-of-Gaussians response.",
        higher="Fewer, brighter, better-localised spots; lower chance count, possibly "
               "too few pairs.",
        lower="More spots including noise; the chance count rises (the 400 strongest "
              "per block are kept)."),
    "fd_radius": Param(
        "Match radius (um)",
        "Largest distance between a moving spot and where the prior predicts it.",
        higher="Tolerates a poorer prior; accidental matches grow steeply (about with "
               "the cube of the radius).",
        lower="Fewer false matches; true pairs are lost when the prior is off by more. "
              "The refinement step shrinks it automatically afterwards."),
    "fd_ratio": Param(
        "Ratio",
        "The second-nearest candidate must be this many times farther than the "
        "nearest.",
        higher="Only isolated, unambiguous pairs; fewer pairs.",
        lower="More pairs in dense regions, more mismatches."),
    "fd_hold": Param(
        "Hold out",
        "Fraction of pairs (in whole cubes) set aside to score the transforms; they "
        "stay out of the D8 fit too.",
        higher="More reliable precision check, less data to fit.",
        lower="More data to fit; 0 = no independent check."),
    "fd_fold": Param(
        "Fold size (um)",
        "Cube size of the hold-out and of this section's Diagnose.",
        higher="Held-out pairs lie farther from training ones (tests extrapolation); "
               "few cubes on a small volume make the hold-out lumpy.",
        lower="Held-out pairs sit next to training pairs; scores are optimistic."),
}


PSF = {
    "psf_z": Param(
        "z steps (um)",
        "Candidate z blurs (sigma) tried in both directions -- reference and moving -- "
        "plus no blur.",
        options="Larger values test stronger blurs (pairs with very different sheet "
                "thickness). Every value costs two block-matching runs on Max blocks; "
                "the optimum is broad, so two steps usually suffice."),
    "psf_xy": Param(
        "xy steps (um)",
        "Candidate lateral blurs, tried in both directions at the best z.",
        options="As for z steps; lateral PSF differences are smaller, so smaller steps."),
    "psf_max": Param(
        "Max blocks",
        "Grid blocks matched for every candidate blur.",
        higher="More reliable choice; slower (one run per candidate).",
        lower="Faster; below ~150 inliers the choice is noise -- set the blur manually "
              "from a large volume instead."),
    "psf_manual": Param(
        "Manual z, xy (um)",
        "Signed blur applied by Set manually: positive blurs the reference, negative the "
        "moving channel.",
        higher="Larger magnitude: stronger blur of that channel; equalises larger PSF "
               "differences, but over-blurring costs precision.",
        lower="Toward 0: less blur; 0, 0 = none."),
}


FIELD = {
    "fl_spacing": Param(
        "Control spacing (um)",
        "Distance between B-spline control points; D5 suggests ~2x its best "
        "smoothing bandwidth.",
        higher="Smoother field, only large-scale local structure; robust where "
               "measurements are sparse.",
        lower="Follows finer structure; needs measurements denser than the spacing, "
              "otherwise it leans on lambda and can fit noise."),
    "fl_lambdas": Param(
        "Lambdas",
        "Candidate bending penalties; cross-validation picks the best.",
        options="Larger values allow stiffer, smaller values wigglier fields. Every value "
                "costs one cross-validation round. If the chosen lambda is the first or "
                "last of the list, extend the list in that direction."),
    "fl_hold": Param(
        "Hold out",
        "Fraction of blocks (whole 300 um cubes) kept out of the fit and the lambda "
        "choice, used to score the field.",
        higher="More reliable score; less data, and the fit has gaps where cubes are "
               "held out.",
        lower="More data to fit; 0 = no block test (held-out fiducials still score)."),
    "fl_fid": Param(
        "Use fiducials (D6)",
        "Let the fiducial inliers enter the fit, weighted by their own precision.",
        options="on: blocks and fiducials together; held-out fiducials still score. "
                "off: blocks only -- when the fiducial pairs were near chance."),
    "fl_tiles": Param(
        "Per-tile offsets",
        "Give every mosaic tile its own constant offset (needs the tile pitch, "
        "step 1).",
        options="on: when D5 shows tile-periodic structure. off: one smooth "
                "field."),
}


EXPORT = {
    "ex_add": Param(
        "Add to file name",
        "Appended to the input file name: <stem>_<addition>.ims in "
        "<workspace>/X_channel_alignment/.",
        options="Letters, digits and _ + - (others become -); blank = aligned. An "
                "existing file is never overwritten."),
    "ex_level": Param(
        "Level",
        "Pyramid level written.",
        higher="Coarser: a quick, small file for checking.",
        lower="Level 0 = full resolution for the final export (~175 Mvoxel/s with "
              "numba)."),
    "ex_roi": Param(
        "ROI",
        "Region written.",
        options="whole volume, or the bounding box of a napari points layer named "
                "'export roi' (two or more points)."),
    "ex_order": Param(
        "Interpolation",
        "Resampling of the moving channels.",
        options="linear: trilinear, fast (numba kernel), no overshoot. cubic: slightly "
                "sharper, much slower (no numba kernel), can ring next to bright edges "
                "(clipped to the data type)."),
    "ex_use": Param(
        "use",
        "Include this channel in the output file.",
        options="Untick channels you do not need; each adds a full channel to read, "
                "resample and write."),
    "ex_field": Param(
        "field",
        "Transform that carries the channel onto the reference grid.",
        options="identity: copy through (the reference). field of chN: the fitted field "
                "of channel N -- a derived channel (probability map, mask) takes the "
                "field of the channel it was computed from."),
    "ex_name": Param(
        "output name",
        "Channel name in the output file.",
        options="Blank keeps the source name."),
}


SAVE = {
    "save_figs": Param(
        "Save figures",
        "Also write the figures as PNG to plots/ on Save.",
        options="on: tables, JSON and figures (slower). off: tables and JSON only."),
}


SECTIONS = {                                  # notebook order: Part 1, then Part 2
    "dataset": DATASET, "run": RUN, "check": CHECK, "export": EXPORT, "save": SAVE,
    "prior": PRIOR, "measure": MEASURE, "clean": CLEAN, "explore": EXPLORE,
    "diagnose": DIAGNOSE, "fiducials": FIDUCIALS, "psf": PSF, "field": FIELD,
}
