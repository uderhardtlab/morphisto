"""What every parameter of ``notebooks/X_confocal_restoration.ipynb`` does, and
what raising or lowering it costs or buys.

One dict per notebook step, keyed like the step's widget map (the keys of its
saved defaults, plus the widgets that are not saved; the keys of TRAIN are the
fields of ``careiso.train.TrainSettings``, the threshold keys of RESTORE those
of ``careiso.quality.Thresholds``).  The notebook renders each entry twice from
this one text: as the widget's hover tooltip (``morphisto_widgets.set_tooltips``)
and as a row of the step's collapsed parameter guide
(``morphisto_widgets.param_guide``).

A numeric parameter has ``higher`` / ``lower``; a choice, a switch, a text or a
value of the acquisition has ``options`` instead.  Plain ASCII: the text is
shown in tooltips.  The numbers stated agree with the library
(tests/test_careiso_notebook.py checks them).
"""

from __future__ import annotations

from chalign.param_help import Param

__all__ = [
    "Param",
    "LOAD",
    "BLUR",
    "TRAIN",
    "PREVIEW",
    "RESTORE",
    "VALIDATE",
    "SECTIONS",
]

_VOXEL = (
    "Microscope block: enter the acquisition's value once and save it with "
    "Set as default. Used as entered for a TIFF (it states no voxel size; 0 = "
    "not entered: Load refuses it) and for an .ims with Voxel size 'as "
    "entered'; with 'from the file' Load compares it with the file's. Y and x "
    "must agree within 1 % (square XY voxels)."
)

_MICROSCOPE = (
    " Microscope block of 1. LOAD: saved as default with the voxel size; read "
    "by the theoretical source of 2. BLUR MODEL."
)

_PROVISIONAL = (
    " Provisional until a fine-Z validation (6. VALIDATE (FINE-Z)): Accept "
    "thresholds there writes its proposal here and saves it as the default."
)


LOAD = {
    "path": Param(
        "Stack",
        "The confocal stack to restore: an Imaris .ims (voxel size, channel "
        "names and colours from the file) or a TIFF (z, y, x or with a channel "
        "axis) with the voxel size entered below. It is only read.",
        options="Browse, then Load. Results go to <input folder>/"
        "X_confocal_restoration/. Supported: uint8, uint16, float32, one time "
        "point, square XY voxels; anything else is refused in one line. Load "
        "analyses every channel (foreground, tissue range p1 / p99.8, noise "
        "model) and drops every result of steps 2-5.",
    ),
    "name": Param(
        "Output name",
        "Names the results: <name>_iso.ims, <name>_iso_qc.ims, "
        "<name>.careiso.json and models/<name>_ch<k>_<stain>.pt.",
        options="Blank: the file name (shown after Load). Letters, digits and "
        "_ + - . only. Read by Load: type it, then Load; picking another file "
        "clears it.",
    ),
    "target_step": Param(
        "Target Z step (um)",
        "Z step of the output grid. The first and last plane centres stay: "
        "n_out = round((n_z - 1) dz / s) + 1 planes, the step then set to "
        "(n_z - 1) dz / (n_out - 1).",
        options="Blank (default): the XY voxel -- isotropic voxels. A step "
        "whose grid is more than 2 % off the XY voxel is refused in one line: "
        "the network learns at the XY pixel spacing. Applied by Load and when "
        "changed (Enter); the models stay valid.",
    ),
    "restore": Param(
        "Restore",
        "Channel restored by CARE-iso (one model per channel), else Z-upsampled "
        "by linear interpolation only. The one place the channels are picked: "
        "Estimate, Train and Preview act on exactly the ticked channels.",
        options="Ticked (default): steps 2-4 serve this channel and their "
        "channel lists offer it. Unticked: interpolated only, no blur model or "
        "training needed. An empty or constant channel cannot be ticked. A "
        "change after a run marks the record's run as stale until 5. RESTORE "
        "runs again.",
    ),
    "voxel_z": Param(
        "Voxel z (um)",
        "Z step of the stack in um, the distance between its planes (default "
        "2 um).",
        options=_VOXEL,
    ),
    "voxel_y": Param(
        "Voxel y (um)",
        "Y pixel size of the stack in um (default 0.461 um).",
        options=_VOXEL,
    ),
    "voxel_x": Param(
        "Voxel x (um)",
        "X pixel size of the stack in um (default 0.461 um).",
        options=_VOXEL,
    ),
    "voxel_from": Param(
        "Voxel size",
        "Which voxel size Load opens the stack with: the one the file states "
        "or the one entered in Voxel z / y / x.",
        options="from the file (every .ims picked starts here): its header; "
        "Load adds one line naming both when the entered size differs by more "
        "than 1 % on any axis. as entered: the entered size replaces the "
        "header's (a wrong header) -- always for a TIFF, which states none (the "
        "switch is then locked). Not saved as a default, so a saved choice "
        "never overrides the header of the next file; Load saved sets it as "
        "the record's stack was opened.",
    ),
    "na": Param(
        "NA",
        "Numerical aperture of the objective." + _MICROSCOPE,
        options="The objective's value; default 1.3. A lower NA gives a longer "
        "axial PSF: a larger sigma_extra.",
    ),
    "immersion_ri": Param(
        "Immersion RI",
        "Refractive index of the immersion medium." + _MICROSCOPE,
        options="The objective's immersion; default 1.518 (oil). Glycerol "
        "about 1.47, water 1.333.",
    ),
    "sample_ri": Param(
        "Sample RI",
        "Refractive index of the sample and its mounting or clearing medium."
        + _MICROSCOPE,
        options="The medium's value; default 1.45. ECi about 1.56, glycerol "
        "about 1.47, water 1.333. A mismatch to the immersion stretches the "
        "axial PSF.",
    ),
    "pinhole_au": Param(
        "Pinhole (AU)",
        "Pinhole diameter in Airy units." + _MICROSCOPE,
        options="The acquisition's value; default 1. A larger pinhole gives a "
        "longer axial PSF: a larger sigma_extra.",
    ),
}


BLUR = {
    "source": Param(
        "Source",
        "Where the extra axial blur sigma_extra of each channel comes from: "
        "the part of the axial PSF the lateral PSF does not contain. CARE-iso "
        "learns to undo exactly this blur and the Z sampling, so it decides "
        "what is learned: too weak under-restores, too strong teaches the "
        "network to invent edges along Z.",
        options="data (default; raw and deconvolved input): the axial power "
        "spectrum P_z of the tissue is fitted by its XY rows degraded with the "
        "training forward model (blur, sampling at dz, noise); fit band from "
        "1/50 um^-1 up to where P_z stays above 2x its noise floor, at least 5 "
        "bins, else refused; sigma searched in [0, 6 dz]. It assumes tissue "
        "that is statistically isotropic at these scales and warns when the x "
        "and y spectra differ by more than 0.25 (RMS log, layered or oriented "
        "tissue), at the search bound, or when sigma is weakly determined. "
        "theoretical: the confocal PSF from NA, refractive indices and pinhole "
        "(the Microscope block of 1. LOAD) and the wavelengths below -- for "
        "raw data only (a deconvolved file is marked beside the value). bead: "
        "a measured bead TIFF, reduced the same way. Every channel set to "
        "restore in 1. LOAD is estimated.",
    ),
    "ex_nm": Param(
        "Excitation (nm)",
        "Excitation wavelength of the channel (theoretical source).",
        options="Prefilled from the file (0 = not stated). The theoretical "
        "source needs excitation and emission of every channel to restore and "
        "refuses in one line, naming the channel, without them.",
    ),
    "em_nm": Param(
        "Emission (nm)",
        "Emission wavelength of the channel (theoretical source).",
        options="Prefilled from the file (0 = not stated); see Excitation.",
    ),
    "bead_path": Param(
        "Bead TIFF",
        "A 3D TIFF (z, y, x) of one sub-resolution bead imaged with the same "
        "optics (bead source).",
        options="The bead is background-subtracted, centred on its brightest "
        "voxel and reduced to sigma_extra like the theoretical PSF; one value "
        "for every channel. Refused in one line when it does not fall to half "
        "maximum inside the stack.",
    ),
    "bead_voxel": Param(
        "Bead voxel (um)",
        "Voxel size of the bead TIFF (bead source).",
        options="Blank: the stack's voxel size. Else z, y, x in um.",
    ),
    "channel": Param(
        "Channel",
        "The channel Use for training applies to (Advanced: blur source per "
        "channel).",
        options="Lists the channels set to restore in 1. LOAD. Use for "
        "training makes the estimate of the chosen Source the one this channel "
        "is trained for (the first estimate of a channel is its default). A "
        "model made for another sigma_extra is then stale: 3. TRAIN again "
        "(preview and run refuse it until then).",
    ),
}


TRAIN = {
    "patch_threshold": Param(
        "Patch threshold",
        "A training patch is used when its 99th percentile, normalised to the "
        "channel's tissue range (p1 to p99.8), reaches this (default 0.2): "
        "patches of background are skipped.",
        higher="Only bright, structure-rich patches; too high and too few "
        "patches qualify (refused in one line).",
        lower="Dim and empty patches too: the network also learns background "
        "and dim tissue.",
    ),
    "noise_matching": Param(
        "Noise matching",
        "Training inputs get back the noise the blur removed, so a degraded "
        "XY plane is as noisy as a real XZ plane.",
        options="On (default): the channel's noise model (step 1); a channel "
        "whose noise the model cannot identify (deconvolved data) takes the "
        "Z-floor estimate of the data blur fit (2. BLUR MODEL, source data) -- "
        "the noise of a real Z sample beyond what the blur model predicts; "
        "without either it trains without noise. The train line says which. "
        "Off: trains on smoother inputs than it meets at prediction -- the "
        "network may sharpen per-plane noise into axial structure.",
    ),
    "held_out": Param(
        "Held-out band",
        "Contiguous band of XY planes, as fractions of the depth (default "
        "0.45-0.55), never used for training: validation loss, early stop and "
        "the held-out test (PSNR / SSIM of CARE-iso and of linear "
        "interpolation against the untouched planes, and the gain).",
        options="Place it in tissue typical of the stack. A wider band tests "
        "more planes and trains on fewer.",
    ),
    "max_epochs": Param(
        "Max epochs",
        "Upper limit of training epochs (default 100); early stop usually "
        "ends training sooner, and the progress bar then jumps to done.",
        higher="Room for a longer training on a large stack.",
        lower="A quicker, possibly unconverged model (the loss curves show "
        "it).",
    ),
    "patience": Param(
        "Early-stop patience",
        "Training stops after this many epochs without a lower validation "
        "loss (default 10); the best weights are kept. The learning rate "
        "halves after 5 epochs without improvement.",
        higher="Trains on through a plateau; slower.",
        lower="Stops sooner, possibly before the network has converged.",
    ),
    "steps_per_epoch": Param(
        "Steps per epoch",
        "Optimiser steps per epoch (default 200), each on a fresh batch of "
        "degraded patches.",
        higher="Longer epochs: fewer validations per patch seen.",
        lower="Shorter epochs: early stop and learning-rate drops react "
        "sooner.",
    ),
    "batch": Param(
        "Batch",
        "Patches per optimiser step (default 16).",
        higher="Smoother gradients; more GPU memory and time per step.",
        lower="Less memory; noisier gradients.",
    ),
    "patch": Param(
        "Patch (px)",
        "Side of a square training patch in pixels (default 128), a multiple "
        "of 4 (the network's pooling).",
        higher="More context per patch; more memory per step.",
        lower="Faster steps; patches smaller than the network's receptive "
        "field teach less.",
    ),
    "model_channel": Param(
        "Channel",
        "The channel Load model gives a saved model to (Advanced: reuse a "
        "saved model).",
        options="Lists the channels set to restore in 1. LOAD.",
    ),
    "model_path": Param(
        "Model .pt",
        "A saved model (models/<name>_ch<k>_<stain>.pt of an earlier run, or "
        "of another stack of the same optics), used instead of training.",
        options="Refused in one line when its XY voxel or input Z step differ "
        "by more than 2 % or its sigma_extra by more than 15 % from this "
        "stack's (the channel's chosen blur). Normalisation and noise model "
        "always come from the current file. Train keeps a loaded model while "
        "it is current.",
    ),
}


PREVIEW = {
    "centre": Param(
        "Crop centre (um)",
        "Centre of the preview crop: y, x in um from the centre of the first "
        "voxel -- the coordinates napari shows on the layers of Show in "
        "napari.",
        options="Blank: the centre of the channel's tissue. Centre from napari "
        "copies the last point of the napari layer crop centre.",
    ),
    "size": Param(
        "Crop size (um)",
        "Edge of the crop in x and y in um (default 100); all of Z.",
        higher="More tissue to judge and a better throughput estimate for the "
        "size line; slower.",
        lower="Quicker.",
    ),
    "channel": Param(
        "Channel",
        "The channel previewed.",
        options="Shown only while several channels are set to restore in 1. "
        "LOAD, listing them (the first by default); with one the preview takes "
        "it and the choice is hidden. The previewed channel needs steps 2 and "
        "3.",
    ),
}


RESTORE = {
    "qc": Param(
        "QC file",
        "Also write <name>_iso_qc.ims: per restored channel its Laplace scale "
        "(the network's own spread -- not an error bar: it does not react to "
        "input the network was not trained for) and its XZ / YZ disagreement, "
        "in input units.",
        options="Off (default). On: float32 temporaries and a second output -- "
        "much more disk; the size line shows how much.",
    ),
    "min_gain_db": Param(
        "Min gain (dB)",
        "The verdict ok needs a held-out gain of CARE-iso over linear "
        "interpolation (PSNR) above this (default 0.5 dB)." + _PROVISIONAL,
        higher="Stricter: only a clear gain counts as ok.",
        lower="Accepts a smaller gain.",
    ),
    "max_excess": Param(
        "Max excess",
        "The verdict ok allows a maximum axial spectral excess -- the restored "
        "axial power over the lateral power above the input Z Nyquist "
        "frequency, on the tissue's Z extent, read on the bins where linear "
        "interpolation of the input stays at or below 1 -- up to this (default "
        "1.1). Above 1 the network added axial power the lateral planes do not "
        "have: invented structure." + _PROVISIONAL,
        higher="Tolerates more added axial power.",
        lower="Stricter on invented structure.",
    ),
    "max_disagreement": Param(
        "Max disagreement",
        "The verdict ok allows this share of the foreground voxels (default "
        "0.05 = 5 %) with an XZ / YZ disagreement above 0.1 x the tissue "
        "range." + _PROVISIONAL,
        higher="Tolerates more places where the two rotations disagree.",
        lower="Stricter.",
    ),
    "saved": Param(
        "Saved record",
        "A <name>.careiso.json written by Run and by Save.",
        options="Load saved opens its stack again and restores the channel "
        "choices, the output grid, the blur estimates, the models (while their "
        "files are the recorded ones) and the verdict limits; normalisation "
        "and noise come from the file as it is now, and one line names each "
        "difference.",
    ),
}


VALIDATE = {
    "fine_path": Param(
        "Fine-Z stack",
        "A stack of the same optics and stains acquired at a fine Z step s_f "
        "that divides the production step: the truth on the planes a "
        "production stack skips.",
        options="Recommended: 0.5 or 0.4 um for a 2.0 um production step, "
        "about 500 x 500 um x 40-80 um, a nuclear stain and a process marker. "
        "The record goes to <fine name>.careiso.json in its results folder; "
        "the stack of steps 1-5 is not touched.",
    ),
    "fine_voxel": Param(
        "Voxel (um)",
        "Voxel size of a fine-Z TIFF: z, y, x in um.",
        options="Enabled for .tif / .tiff only: an .ims file states its own.",
    ),
    "dz_production": Param(
        "Production step (um)",
        "Z step of the production stacks (default 2). Its planes 0, k, 2k, ... "
        "(k = round(step / s_f)) form the coarse stack; refused in one line "
        "when k s_f is more than 1 % off the step (the line names the step "
        "k s_f to enter instead).",
        options="The Z step of the stacks this validation stands for.",
    ),
    "channels": Param(
        "Channels",
        "Channel indices of the fine stack to validate (default 0).",
        options="Each goes through the production path on the coarse stack "
        "-- blur from the data, training with the settings of 3. TRAIN, "
        "restoration onto the fine grid -- and is scored on the planes in "
        "between: PSNR, SSIM, NRMSE of CARE-iso and of interpolation, the "
        "axial spectral excess against the fine stack, and the blur estimated "
        "on the coarse and on the fine stack. Thresholds are proposed only "
        "when every channel beats interpolation without added axial power.",
    ),
}


SECTIONS = {  # notebook order: steps 1-6
    "load": LOAD,
    "blur": BLUR,
    "train": TRAIN,
    "preview": PREVIEW,
    "restore": RESTORE,
    "validate": VALIDATE,
}
