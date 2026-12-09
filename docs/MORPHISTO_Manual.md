<p align="center"><img src="MORPHISTO.png" width="360"></p>

# MORPHISTO user manual

**Morphologies In Situ Ontology**: from the raw volume to every cell's shape, class and place in the tissue.

This manual covers the pipeline notebooks A to J as they stand on 9 December 2026. On that day image restoration became its own step, D, and every step after it moved one letter on (see [Upgrading from the old letters](#upgrading)). Each notebook also explains itself: its first cells say what it reads and writes, and the text under every part heading says what to do there. This manual gathers that in one place and adds what all the notebooks share.

---

## Contents

1. [What MORPHISTO does](#what)
2. [Getting started](#getting-started)
   - [Starting MORPHISTO](#launcher)
   - [The landing page](#landing)
   - [Data folder and results folders](#folders)
   - [Environments and GPU](#environments)
   - [Upgrading from the old letters](#upgrading)
3. [How every notebook works](#common)
   - [Layout of a notebook](#layout)
   - [LOAD: choosing the inputs](#load)
   - [Channel fields](#channel-fields)
   - [EXPORT: the export panel](#export)
   - [The run record](#run-record)
   - [Saved settings](#settings)
   - [The notebook lock](#lock)
   - [FINISH, free memory and the Next buttons](#finish)
4. [The notebooks](#notebooks)
   - [A · Alignment](#step-a)
   - [B · Spectral unmixing](#step-b)
   - [C · Deconvolution](#step-c)
   - [D · Image restoration](#step-d)
   - [E · Nuclear segmentation](#step-e)
   - [E+ · Review and repair labels](#step-e-plus)
   - [F · Nuclear classification](#step-f)
   - [G · Cell segmentation](#step-g)
   - [H · Morphology analysis](#step-h)
   - [I · Cytometry analysis](#step-i)
   - [J · Comparative analysis](#step-j)
5. [Training data and models](#training)
   - [Repair crops](#repair-crops)
   - [iPad batches](#ipad)
   - [Fine-tuning Cellpose in E](#fine-tuning)
   - [Label ledger and suspect ranker](#ledger)
6. [Files reference](#files)
7. [Troubleshooting](#troubleshooting)

---

<a id="what"></a>
## 1. What MORPHISTO does

MORPHISTO is a set of Jupyter notebooks for 3D fluorescence volumes of tissue, typically Imaris `.ims` files. It cleans up the image, finds every nucleus and the cell around it, decides which nuclei are positive for a marker, and then measures each cell's shape, its marker levels and where it sits in the tissue. Each step is one notebook, named by a letter. The steps fall into three stages.

| Stage | Step | Notebook | What it does | Reads | Writes |
|:--|:--|:--|:--|:--|:--|
| **Prepare the image** (A–D) | A | `A_alignment` | Brings the rounds and tiles of an IBEX stack into register, channel by channel. | IBEX rounds (`.ims`) | aligned stack |
| | B | `B_spectral_unmixing` | Takes bleed-through out: separates fluorophores from overlapping channels. | `.ims` | unmixed OME-TIFF |
| | C | `C_deconvolution` | Puts out-of-focus light back where it came from, with a measured or computed PSF. | `.ims` / `.tif` | deconvolved `.ims` |
| | D | `D_image_restoration` | Channel arithmetic, then denoise, flatten, sharpen: a recipe per channel, previewed, then streamed over the whole volume. | `.ims` | restored `.ims` + report |
| **Find the objects** (E–G) | E | `E_nuclear_segmentation` | Finds every nucleus with Cellpose, and trains the model on your repairs. | image | nuclei labels |
| | E+ | `E+_repair_labels` | Refine, check, rank the suspects, repair by hand (whole image or crops, desktop or iPad), and export the labels to keep. | image + labels | nuclei labels + crops |
| | F | `F_nuclear_classification` | Click examples, train, predict: every nucleus positive or negative, with a blind test. | E labels + markers | classes + repaired nuclei |
| | G | `G_cell_segmentation` | Grows whole cells from their nuclei, reviews them, finds protrusion dots. | F export + `.ims` | cell labels + features |
| **Read the biology** (H–J) | H | `H_morphology_analysis_v2` | Shape space, archetypes and each cell's tissue context. | G export | archetypes + `.h5ad` |
| | I | `I_cytometry_analysis` | FlowJo-style gating on every nucleus and cell; populations light up in the tissue. | F / G / H results | populations + gates |
| | J | `J_comparative_analysis` | Reference against condition: a shape classifier and the statistics between samples. | H analysis | comparison tables |

**Which steps you need.** The image steps are used only when your data need them. A is for IBEX experiments with several staining rounds; B for panels whose fluorophores bleed into each other's channels; C for confocal stacks that benefit from deconvolution; D for denoising, background, contrast and channel arithmetic. Nuclear segmentation (E) needs only a nuclei image, so you can start there. A typical route through one sample is E → E+ → F → G → H → I, with J to compare samples.

**Why this order.** Spectral unmixing (B) and deconvolution (C) need the raw intensities of the image; denoising, background and contrast steps change them. That is why restoration (D) comes after both.

**Under construction.** B and J carry an *UNDER CONSTRUCTION* tag on the landing page and in the Next buttons: they are still being built.

**Morphology v1.** An older morphology notebook, `H_morphology_analysis`, is still in the folder but no longer on the landing page; the landing page and G's Next button lead to `H_morphology_analysis_v2`. See [H](#step-h).

**The X_ tools.** Notebooks whose names start with `X_` (for example `X_label_feedback`, used in [Training data and models](#training)) are separate tools. They live one folder up, in `notebooks/`, and are not part of the A–J sequence.

---

<a id="getting-started"></a>
## 2. Getting started

<a id="launcher"></a>
### Starting MORPHISTO

Double-click **MORPHISTO** on the Desktop. The shortcut activates the conda environment `danuser`, starts JupyterLab in the folder `notebooks\morphisto` of the repository and opens the landing page, `00_MORPHISTO.ipynb`.

Work in JupyterLab in the browser, as the shortcut opens it. The widgets work best there; some plots drawn from a button do not appear in other notebook front ends (PyCharm, for example).

<a id="landing"></a>
### The landing page

The landing page is a notebook with a single page in it. At the top are the MORPHISTO emblem and the step letters in their colours. Below that, the three stages each have a row of cards, one card per notebook, showing:

- an icon with the step letter in the step's colour (E+ has its own badge),
- the notebook's name and a sentence on what it does,
- what it reads and what it writes (`reads → writes`).

**Click a card to open the notebook in a new JupyterLab tab.** The footer of the page reminds you of the notebook lock, the environment (`danuser`) and where the X_ tools are.

The page sums up the rules every notebook follows. Each notebook takes the previous step's newest results from the data folder, writes into its own `<data folder>/<notebook>/`, asks before replacing a file and keeps a run record.

<a id="folders"></a>
### Data folder and results folders

**Data folder.** This is the folder that holds your image. When you choose the main input in LOAD, its folder becomes the *workspace*. If the file you choose lies inside a results folder (for example a label file exported into `E_nuclear_segmentation/`), MORPHISTO climbs out of the results folder and takes the data folder above it. In alignment (A), the data folder is the reference round's folder. For tiles it is the folder that holds the round folders, and for EXPORT it is the stitched file's folder.

**Results folders.** Everything a notebook writes goes into a folder named after the notebook, inside the data folder: `<data folder>/<notebook>/`. Plots go into its `plots/` sub-folder. At LOAD each notebook prints two lines, so you can always see where you are:

```
Workspace  : D:\data\sample1
Results    : D:\data\sample1\E_nuclear_segmentation
```

After a few steps a data folder looks like this:

```
D:\data\sample1\                      the data folder
    sample1.ims                       your image
    pipeline_audit.jsonl              run records of all notebooks together
    cellpose_network\                 Cellpose cache of F and G (next to the image)
    label_ledger\                     label history and suspect scores (E+, X_label_feedback)
    C_deconvolution\
    D_image_restoration\
    E_nuclear_segmentation\           labels exported by E and by E+
    E+_repair_labels\                 E+'s run record
    F_nuclear_classification\
    G_cell_segmentation\
    H_morphology_analysis_v2\
    I_cytometry_analysis\
    J_comparative_analysis\
```

A notebook can pre-fill its inputs only from results inside the same data folder, so keep one sample's steps together in one data folder.

**What is kept elsewhere, on purpose:**

- Training material for Cellpose (the repair crops, the fine-tuned models, the training runs) and the suspect ranker are kept in the repository's `results/` folder. They are pooled across datasets. See [Training data and models](#training).
- The batches for repair on the iPad go to the Google Drive folder `G:/My Drive/MORPHISTO repair`.
- E+ exports its labels into E's results folder, `E_nuclear_segmentation/`, because that is where F looks for them.
- F and G keep the output of their Cellpose network pass in `cellpose_network/` next to the image.

<a id="environments"></a>
### Environments and GPU

- **`danuser`** runs every pipeline notebook (the kernel is called "Python 3"). The Desktop shortcut activates it for you.
- **`micro-sam2`** is used only by the SAM2 tools of the label repair in E+. They start their own worker in that environment, on the GPU; you do nothing.

These steps use the GPU:

| Step | What runs on the GPU |
|:--|:--|
| B | NNLS unmixing (through CuPy; without it the notebook runs on the CPU and says "CPU-vectorized") |
| C | Deconvolution, with *Use GPU* ticked |
| E | Cellpose inference and Cellpose fine-tuning |
| E+ | SAM2 repair tools (in the `micro-sam2` worker) |
| F, G | The optional Cellpose network pass |
| H | The 3D autoencoder (*Use GPU (CUDA)*) |
| J | The shape classifier (on the GPU when one is available, else on the CPU) |

A notebook's kernel keeps its main memory and GPU memory until the kernel ends. End each notebook's kernel before you start the next heavy step (see [FINISH](#finish)).

<a id="upgrading"></a>
### Upgrading from the old letters

On 9 December 2026 image restoration became step D, and the later steps moved one letter on:

| Old | New | Notebook |
|:--|:--|:--|
| A, B, C (deconvolution) | unchanged | `A_alignment`, `B_spectral_unmixing`, `C_deconvolution` |
| C (image restoration) | **D** | `D_image_restoration` |
| D | **E** | `E_nuclear_segmentation` |
| D+ | **E+** | `E+_repair_labels` |
| E | **F** | `F_nuclear_classification` |
| F | **G** | `G_cell_segmentation` |
| G, G v2 | **H**, H v2 | `H_morphology_analysis`, `H_morphology_analysis_v2` |
| H | **I** | `I_cytometry_analysis` |
| I | **J** | `J_comparative_analysis` |

Results made before the change sit in folders with the old names, for example `D_nuclear_segmentation/`, where the renamed notebooks no longer look. Move them once per data folder, and once per machine for the repository. In a terminal with `danuser` active, in the repository folder, run:

```
python scripts/migrate_step_letters.py --dry-run "D:\data\sample1"    (only lists the changes)
python scripts/migrate_step_letters.py "D:\data\sample1"              (once per data folder; several folders allowed)
python scripts/migrate_step_letters.py --repo                         (once per machine)
```

In a data folder the script renames the results folders. If the new folder already exists, the old folder's files move into it; a name that exists in both is left in the old folder and listed. The script also renames label files that carry a stage code (`<sample>_D-auto_<hash>.tif` becomes `<sample>_E-auto_<hash>.tif`), rewrites the old names and codes in run records, lineage files and ledgers, and leaves a marker file (`.morphisto_step_letters`), so a second run changes nothing. Images are renamed, never rewritten.

`--repo` does the same for the repository: the remembered loads in `src/` (`D_nuclear_segmentation_inputs.json` becomes `E_nuclear_segmentation_inputs.json`, and so on), the crops ledger, the ranker folder and the sidecar files of the training crops.

Saved settings files in `src/` keep their old names (see [Saved settings](#settings)).

---

<a id="common"></a>
## 3. How every notebook works

All the pipeline notebooks follow one house standard. Once you know one of them, you can find your way in the others.

<a id="layout"></a>
### Layout of a notebook

1. **Banner.** The title in the step's colour, with a paragraph on what the notebook does.
2. **About.** Reads (what, from which step, where it is pre-filled from), Writes (the results folder and what goes into it), Environment, and the notebook's own workflow notes.
3. **Setup.** The first code cell. Run it first. It shows the *pipeline bar* (the step letters A … J: the current step in its colour, earlier steps green, later steps grey, the optional A and B in italics; hover over a letter for its name) and the *notebook lock* next to it.
4. **Parts.** These are numbered: `1. LOAD DATA`, `2. …`, up to `n. EXPORT`, then `FINISH`. The steps inside a part carry badges: `1`, `2`, `3` for the main line, and `OPTION` for steps you may skip. B also has a `HELP` badge.
5. **Next.** The last cell holds buttons to the next notebook.

Run the cells from the top down. An `OPTION` cell that you do not need can be skipped. Most panels show their own buttons; long runs show a progress bar, and messages appear as aligned status lines (`Results    : …`, `Next       : …`).

<a id="load"></a>
### LOAD: choosing the inputs

- Every input has a file row with **Browse**. No notebook asks you to type a path into code.
- **Pre-filled from the previous step.** Where a notebook reads an earlier step's output, its fields are filled with that step's *newest* output in the workspace. For example, F fills in the newest label file in `E_nuclear_segmentation/`, and G fills in the newest nuclei and classification of G's own and F's exports.
- **Remembered loads.** Fields that are still blank get the files of the last successful load of that notebook. Files that have disappeared are skipped. The notebook stores these in `src/<notebook>_inputs.json` after every successful load.
- **The load sets the results folder.** The LOAD cell or button makes `<data folder>/<notebook>/` the results folder, creates it, starts the run record there and prints the `Workspace` and `Results` lines.

Always check the pre-filled paths before you load. *Newest* means the most recent file of the expected kind in that folder, which is not necessarily the one you meant.

<a id="channel-fields"></a>
### Channel fields

F, G and H take markers through a channel field (`Ch:`, or the intensity field). Each comma-separated entry becomes one marker:

- a channel index: `1, 3`;
- an expression over channels written `c<N>`: `c0+c1+c7` (a composite), `0.5*c2 - c4`, `max(c0,c1)`, `mean(c0,c1,c7)`.

Masks enter as 0/1, and the result of an expression on masks is thresholded at > 0. So `c0+c1` is the union, `c0*c1` the overlap, and `c0-c1` is c0 without c1. For example, `c0+c2+c3, 0, 2, 3` gives four markers: the composite and each of its channels.

<a id="export"></a>
### EXPORT: the export panel

Every notebook ends its work with one `EXPORT` part. Its panel works the same way everywhere:

- It **lists every file** the export will write and marks each one as *new* or *exists*. Ticking options (what to export) updates the list.
- **Add to names** puts a word of your own into every file name.
- **Nothing is replaced without asking.** If a file exists, you choose: write with an addition to the name (a free one is suggested), overwrite, or cancel.
- After writing, it lists what it wrote, with sizes, and records it in the run record.

The file names follow fixed patterns, because the next steps find their inputs by those patterns (for example `_mac-labels.tif`, `_repaired_nuclei.tif`, `_classification.csv`, or the date and time at the end of E's label files). Where that matters, *Add to names* puts your word before the ending the next step looks for, so the file is still found.

Other buttons that save a result ask the same question before they replace a file. The exceptions are caches, which are rewritten by design whenever their inputs or settings change: E's flow checkpoint and grid-search network output, F's review checkpoints, the `cellpose_network/` cache of F and G, I's measures, and the best-epoch weights during J's training. Deleting files you made always asks first (E+ *Delete all crops*). The one exception is E's *Clear Training Slices*, which deletes only scratch files.

<a id="run-record"></a>
### The run record

Every notebook keeps a record of what was done, with no cell to run for it. The record starts when LOAD sets the results folder:

- `audit.jsonl` in the results folder holds every event, one line each: inputs, settings, button clicks, exports, errors.
- `report.html` in the results folder is the readable version. Open it in a browser. It starts with *At a glance* (the key facts) and the *Steps* of each run, in plain sentences, such as "Input: stack.ims" or "Wrote 2 files: stack_deconv.ims (1.2 GB), stack_deconv.json". A new run starts each time LOAD opens the record. The report shows the last 20 runs; older ones stay in `audit.jsonl`.
- The report rewrites itself shortly after every step, and at once after an export or an error. Button clicks are recorded as steps, and an error in a cell is recorded too.
- `pipeline_audit.jsonl` in the data folder collects the events of all notebooks of that sample.

If you want the latest run's steps printed in the notebook, call `mio.run_record()` in a cell.

Some exports also write provenance next to their files, for example C's `.json` beside the deconvolved image and the `_lineage.json` beside E's and E+'s label files.

<a id="settings"></a>
### Saved settings

- **Set as default / Save as Defaults** in a panel stores its settings for the next session, in `src/<name>_defaults.json`. Panels start from them.
- Some settings files keep the step letters they had before 9 December 2026: `D_training_defaults.json`, `D_slice_prep_defaults.json` and `D_augmentation_defaults.json` hold E's Cellpose-training settings, and `E_cellpose_defaults.json`, `E_tissue_mask_defaults.json` and `E_training_defaults.json` hold F's. This is intended; do not rename them.
- C keeps named presets of optics and deconvolution settings in `notebooks/deconv_presets.json`.
- D keeps its saved recipes in `recipes/` in its results folder.

<a id="lock"></a>
### The notebook lock

The button next to the pipeline bar locks the notebook. It makes the `.ipynb` file read-only on disk, so no save can overwrite it: not a save by hand, not autosave, not a script. The button reads **Locked (read-only)** or **Unlocked**; click it to switch.

- Save your work before you lock. While a notebook is locked, every save fails. That is the point: you can run a locked notebook as usual, and your results still go to the results folder.
- Unlock it only to keep changes to the notebook itself.

<a id="finish"></a>
### FINISH, free memory and the Next buttons

Every notebook ends with **FINISH → FREE MEMORY: End the kernel**. That cell ends the notebook's kernel and frees its memory (main and GPU) before the next notebook. **Export first: everything not written is lost.** JupyterLab may then report that the kernel died and start a fresh one. That is expected.

Below FINISH, the **Next** panel says *"Done here? Export, end the kernel above, then move on"*. It shows a large button to the next notebook and, below it, smaller buttons to the alternatives and to *All notebooks* (the landing page):

| From | Next | Alternatives |
|:--|:--|:--|
| A | B | C, D, E |
| B | C | D, E |
| C | D | E |
| D | E | – |
| E | E+ | F |
| E+ | F | E |
| F | G | – |
| G | H (v2) | I |
| H (v1 and v2) | I | J |
| I | J | – |
| J | back to the overview: *"The end of the pipeline … then start the next sample"* | – |

---

<a id="notebooks"></a>
## 4. The notebooks

Each chapter gives what the notebook does, what it reads and writes, and its parts in order with the essential how-to. The notebook's own text under each heading has the details.

---

<a id="step-a"></a>
### A · Alignment

`A_alignment`. Brings the staining rounds of an IBEX experiment, one `.ims` per round, into register on their nuclear channel. It does a rigid registration on nuclei near the tissue surface, refines it by optical flow, block matching or a per-slice affine, and then applies it to every channel. It works on whole volumes, or tile by tile for stitching in Imaris. A stitched `.ims` can then be exported as one TIFF per channel.

**Reads.** The rounds as `.ims`, either as whole volumes (a reference round and the moving rounds) or as one folder of tiles per round (`… Image N.ims`). For EXPORT, the stitched `.ims`.

**Writes.** `<data folder>/A_alignment/`, with three sub-folders:
- `ibex_aligned/` for whole volumes: one TIFF per round and channel, the merged rounds, and the log `ibex_alignment.log`;
- `ibex_tile_aligned/` for tiles: one TIFF per tile with all rounds, for stitching in Imaris;
- `ims_channels/` from EXPORT: one 16-bit TIFF per channel.

Every TIFF carries the voxel size.

**Workflow.** Use part 1 *or* part 2, then part 3.

**1. WHOLE-VOLUME ALIGNMENT**
1. *Files and settings.* Choose the reference and the moving rounds. With *Sequential alignment* each round is aligned to the one before it; put them in order with *Up* / *Dn*. Then choose the method and its settings. *Set as default* keeps the settings in `src/A_alignment_defaults.json`; the whole-volume and tile panels share this file.
2. *Load.* Reads the shape, voxel size, channels and pyramid levels of every round, and sets the results folder.
3. OPTION *Preview in napari.* Shows each round's nuclear channel at the registration level, raw and after the surface-masked CLAHE that the registration sees, with the detected tissue surface as layers.
4. *Run.* Registers each moving round on the nuclear channel and applies the transform to all channels. If `ibex_aligned/` already holds results, you choose a new folder (an addition to its name), overwrite, or cancel.
5. *Summary.* For each round: the time of each stage, the landmarks and inliers of the rigid registration, and the Pearson correlation of the nuclear channels before and after.
6. *Check in napari.* The reference's nuclear channel in blue, each registered round in a colour, and each round's original (hidden).

**2. TILE ALIGNMENT.** For datasets acquired as overlapping tiles. Each tile is registered on its own, which catches local drift that a single global correction misses. Tiles are matched across rounds by their *Image N* index.
1. *Folders and settings.* Choose the reference round's folder and the moving rounds' folders (*Browse* under *Add folder*; select one and *Remove* drops it).
2. *Match tiles.* Shows each round's tiles as *ok* or *MISSING*, the channels of each round to rename (expand a round), and the tile the previews will show. Sets the results folder.
3. OPTION *Preview CLAHE* and OPTION *Check one tile.* The second aligns the preview tile of every round with the current settings and shows it in napari, without writing anything.
4. *Run all tiles.* Writes into `ibex_tile_aligned/`, asking first if the folder already holds results.
5. *Summary.* For each tile and round: the Pearson correlation before, after the rigid registration and after the refinement (`*` means the refinement was rejected), plus landmarks, inliers, rotation, Z offset and time.

Then stitch the tiles in Imaris.

**3. EXPORT.** This part needs no alignment in the same session: run the setup cell, then this part. Choose the stitched `.ims` and click *Load metadata*, which sets the results folder to `<its data folder>/A_alignment/`. Then pick the channels. The files are `<stem>_ch<N>_<channel>.tif` in `ims_channels/`.

---

<a id="step-b"></a>
### B · Spectral unmixing

`B_spectral_unmixing` (*under construction*). Unmixes fluorophore contributions in multiplex confocal images with a mixing matrix, built either from empirical ROI spectra or from theoretical FPbase curves.

**Reads.** The `.ims` image. Optionally, the pipeline config and mixing matrix of an earlier export, which replace drawing ROIs and building the matrix.

**Writes.** `<data folder>/B_spectral_unmixing/`: the unmixed volumes (OME-TIFF, one per method), the channel-separated volume, the mixing matrix, the pipeline config, a copy of the QC plots, the full-volume batch output and `runs.log`. Each step's plots go to `plots/`.

**Two paths through part 3, run one of them:**

| Path | When to use |
|:--|:--|
| **3A Empirical** | You have single-stain reference slides, or can draw ROIs on single-positive regions. |
| **3B Theoretical** | You know the fluorophores and the detector bandpasses but have no single-stain data. |

**1. LOAD DATA**
1. *Input.* The IMS file and its pyramid level. The voxel size comes from the file; edit it if the file has none or it is wrong.
2. *Load.* Loads the volume lazily and sets the results folder.
3. OPTION *Previous pipeline.* Pre-filled with the newest config and matrix in the results folder. Leave it blank and skip the cell to start fresh.

**2. CHANNEL NAMES.** Edit the names and confirm them. They must be unique.

**3. MIXING MATRIX**
- *3A Empirical.* napari opens with the channels. Draw ROIs on single-positive regions, one shapes layer per fluorophore (autofluorescence can be drawn as its own component). Then extract the spectra, build the matrix and assign each fluorophore to an excitation track; entries across tracks are set to zero.
- *3B Theoretical.* Enter the FPbase names and the detector bandpasses.
- *3C Common.* Resume here after 3A or 3B. Staining groups (which dyes can be stained together for the reference acquisition) and panel QC.

**4. UNMIXING**
1. *Mixing matrix and fluorophores.* The matrix source, and the inclusion toggle to leave a fluorophore out without acquiring again.
2. *Panel QC.* Two numbers per fluorophore: *collection efficiency* (the share of the dye's photons its assigned detector captures) and *pairwise crosstalk* (how much of dye B's signal lands in dye A's channel). How to read them:
   - all efficiencies above 50 % and all crosstalk below 15 %: the panel is clean;
   - an efficiency below 30 %: that dye is under-detected; look for a better-matched detector bandpass or a dedicated channel;
   - one crosstalk value above 30 %: strong bleed-through from that pair;
   - a worst-pair value close to the target's efficiency: the two dyes are nearly indistinguishable. Replace one in the matrix review, or exclude it with the inclusion toggle.
3. OPTION *Intensity adjustment.* A global slider and a ±20 % fine-tune per marker rescale the channels before unmixing, without touching the matrix. Use it when your sample's channel balance has drifted from the reference acquisition (another antibody batch, bleaching, laser drift).
4. *Unmix.* Choose the methods and run them:
   - NNLS: non-negative and GPU-accelerated;
   - wNNLS: with an offset;
   - LstSq: the fastest, but can give negative abundances;
   - Tikhonov: L2 regularisation for ill-conditioned matrices;
   - NMF: seeded from the matrix.

   The **first** method chosen is the one the batch and the export use.

**5. UNMIXING RESULTS.** MIP comparison; OPTION *Channel separation* (splits two overlapping channels by ratio or SAM, with a threshold to tune); phasor plot and mixing matrix; check in napari.

**6. BATCH: FULL VOLUME.** Runs the tuned pipeline (matrix, method, wNNLS offset or Tikhonov alpha, channel separation) on a whole IMS file, by default the loaded one at full resolution. The files are named as in the export.

**7. EXPORT.** The unmixed volumes, the channel-separated volume, the mixing matrix, the pipeline config (with this run's settings, which a later run or the batch reuses) and the QC plots, all named after the IMS file. OPTION *Run summary* appends the run to `runs.log`.

**HELP.** The notebook's own troubleshooting table:

| Symptom | Likely cause | Fix |
|:--|:--|:--|
| Condition number > 100 | ROIs contain bleed-through | Move the ROIs to purer regions, or use Tikhonov |
| Condition number > 50 | Moderate spectral overlap | Try Tikhonov with alpha 0.01–0.1 |
| Voxel size 1.0 µm (fallback) | The file's metadata could not be read | Enter the voxel size in *Input* |
| NNLS reports "CPU-vectorized" | CuPy is not installed | It still runs, on the CPU |

For quick tests, load a coarser pyramid level.

---

<a id="step-c"></a>
### C · Deconvolution

`C_deconvolution`. Deconvolves one channel of a confocal stack (IMS or TIFF) by accelerated Richardson-Lucy with Butterworth regularisation. The PSF is either theoretical (Gibson-Lanni, confocal, optionally depth-dependent) or measured. The background is taken from the histogram, and SNR, quality and acuity are set as in Huygens. You try the settings on a crop first, then run them on the whole image.

**Reads.** An IMS or TIFF stack, one channel at a time. Optionally a CZI file for the optics, a measured bead PSF (TIFF), and, for the Huygens comparison, an original crop and Huygens' result of it.

**Writes.** `<data folder>/C_deconvolution/`:
- `<image>_deconv.ims`: every channel of the image, with each deconvolved channel in its place. Alternatively, the deconvolved channel alone as TIFF.
- A provenance `.json` next to each file.
- The comparison and convergence plots of each run, in `plots/`.

**1. LOAD DATA.**
- Choose the file and click *Load metadata*. Pick the channel and pyramid level, and check the voxel size (Z, XY) and the optics: numerical aperture, emission wavelength (per channel), immersion medium (oil, water, glycerol, air), sample refractive index and pinhole in Airy units. *Load CZI metadata* fills the optics in from the microscope's CZI file.
- *Presets* store optics and settings by name; *Save preset* and *Delete* manage them.
- *Load channel* loads the image.
- *Test on crop first* with Z / Y / X ranges, then *Load crop into state*, lets you iterate quickly on a small region. *Restore full image* brings the whole image back.

**2. MICROSCOPE PARAMETERS & PSF.**
- Set the PSF box size and the PSF source: *Theoretical (Gibson-Lanni)*, or *Load from TIFF* for a measured bead PSF (blank: the bead PSF of the last run).
- *Confocal mode* needs the excitation wavelength.
- *Depth-dependent PSF* corrects spherical aberration in depth zones (number of zones, uniform or adaptive spacing, slab overlap).
- Click *Compute PSF*.

**3. BACKGROUND ESTIMATION.** *Show histogram* shows the histogram of the volume and a line profile through the middle slice; the background is estimated at the 5th percentile to start with. Adjust it and click *Set background*. This value is subtracted before deconvolution.

**4. DECONVOLUTION.**
- Settings: *SNR*, *Quality* (Fast 25, Standard 50, High 100 or Brave 200 iterations), *Acuity* and *Min iterations*.
- Options: *Correct Z-bleaching* (exponential or linear fit), *BG reduction only* (skips the RL iterations), *Use GPU*.
- *Run deconvolution* starts the run and *Cancel* stops it. *Save to preset* keeps the settings.
- OPTION *Huygens comparison* compares the original, Huygens Professional's result and this result: MIPs, radial power spectrum, difference map, line profiles and intensity histograms.

**5. EXPORT.**
- **.ims** (default): `<image>_deconv.ims` holds every channel of the image, with the deconvolved one in its place (same name, colour and number, so the next notebooks find it).
  - To deconvolve another channel, run it and export again: it goes into the same file, and the channels deconvolved before stay. *Overwrite* updates the file; an addition to the name writes the updated file as a new one; another *Filename* starts again from the input.
  - Intensities are kept as deconvolved. 16-bit rounds them and clips above 65535 (the number of clipped voxels is printed); 32-bit keeps them.
  - Only the whole image is exported, not a crop.
- **TIFF**: the deconvolved channel alone, `<image>_<channel>_deconv.tif`, stretched to the full 16-bit range.

**Tip.** Settle the settings on a crop, then restore the full image and run again before you export.

---

<a id="step-d"></a>
### D · Image restoration

`D_image_restoration` (banner: IMAGE RESTORATION AND PROCESSING). Builds a recipe of restoration steps per channel (denoising, background, contrast, geometry, data type), tries it on a preview, then streams it over the whole volume into a new `.ims` with a report. New channels can first be made from two existing ones. D comes after unmixing (B) and deconvolution (C), which need the raw intensities.

**Reads.** An Imaris `.ims`: C's `<image>_deconv.ims`, or any `.ims`. The last file chosen is filled in.

**Writes.** `<data folder>/D_image_restoration/`: `<name>_restored.ims` with its `.recipe.json` and an HTML report, and saved recipes in `recipes/`.

**1. LOAD DATA.** Pick the file as **INPUT**, click **LIST** to see what it contains, then click **LOAD**.

**2. CHANNEL ARITHMETIC.** Builds a **NEW CHANNEL** from two channels.
- Pick **CHANNEL A** and **CHANNEL B**, each with a factor, and the **OPERATION** between them: subtract, add, multiply, ratio, max, min, mean, or A alone × factor.
- **PREVIEW** it on its own full-resolution crop (the default) or on the downsampled level. **SET CROP** shows channel A of the whole image, downsampled, in napari: click the crop centre into the *arithmetic crop centre* layer and the orange box follows. The preview shows the channel as the file will hold it (values below 0 become 0), and the value range under it tells you what writing will do.
- Give it a **NAME** and **COMMIT** it, or **DISCARD** the preview.

A committed channel is a channel of the file from then on: choose it under *Channel* in part 3 to give it a recipe, and the export lists it. Committed channels can be combined again. Nothing is computed ahead: a committed channel is made from its source channels whenever it is read, and it travels with the recipe.

**3. RECIPE AND PREVIEW**
1. *Channel and preview.* Select the **CHANNEL** to process first; come back for the next one when you are done. The preview runs on the downsampled full image or on a full-resolution crop (the default), which you place in napari by putting a spot at its centre.
2. *Recipe.* Define the operations that run in sequence on that channel, including bit-depth conversion and flips or rotations. **LOAD** and **SAVE** recipes at the bottom. **PREVIEW** shows what each step does, with a gain/loss pixel map. Each step works on the output of the step before.

**4. EXPORT.**
- **PLANNED OPERATIONS**: all steps in order, with their parameters, the output name, the data type and the geometry.
- **CHANNELS IN THE OUTPUT**: for every channel choose *Restored*, *Restored + original*, *Original only* or *Leave out*.
- **WRITE**: an existing file is never replaced without asking; add to its name or overwrite.

---

<a id="step-e"></a>
### E · Nuclear segmentation

`E_nuclear_segmentation` (banner: NUCLEI SEGMENTATION). Segments the nuclei of a 3D image with Cellpose (Cellpose-SAM, or a model fine-tuned here) and exports them. Refining, reviewing and repairing the labels is done in [E+](#step-e-plus), which exports the version the next steps start from. The crops repaired in E+ train Cellpose further here.

**Reads.** The nuclei image (`.ims`, `.tif` or `.h5`) and its nuclei channel. If the image is a crop, also the original it was cut from: its tissue range normalizes every crop the same way. The voxel size is read from an `.ims` and gives the anisotropy.

**Writes.** `<data folder>/E_nuclear_segmentation/`:
- the exported labels, `<image>_segmentation_<YYYYMMDD_HHMMSS>.tif`, with `…_centroids.csv` (label id, centroid in voxels and µm, volume; if ticked) and `…_lineage.json`;
- the flow checkpoint `<image>_flows_checkpoint.npz` and the grid search's network output (caches, reused while the model and settings stay the same);
- the model-comparison plots.

The flow checkpoint also serves E+: its cell probability is used to refine the labels, and its Cellpose features to rank suspects. Training material is kept in the repository's `results/` (see [Training data and models](#training)).

**1. LOAD DATA.** In the first cell, choose the image and its nuclei channel (and, for a crop, the original and its channel). Then run the load cell. The image's data folder becomes the workspace and the results folder is set. The image itself is read in part 2.

**2. CELLPOSE**
1. *Cellpose configuration.* Set the model (*Model*: a pretrained Cellpose-SAM or Cellpose-DINO variant, or a custom model by path), the diameter and the mask settings: *Flow Thresh*, *CellProb*, *Min Size*, *Max Iter*, *Flow3D Smooth* and *Batch Size*. *Save as Defaults* keeps them.
2. *Normalize and preview.* Loads the image and shows what Cellpose will see.
   - *Normalization.* By default a volume is normalized by its tissue range (the 1st–99th percentile of the voxels above the tissue threshold). A fine-tuned model offers its saved normalization (its `_norm.json`), selected by default.
   - *Seed cap.* For large volumes, the seed cap prevents running out of GPU memory. It is switched on above 200 million voxels and shows the memory it allows.
   - *Run mode.* *Full pipeline*, or *Resume from checkpoint*. Resume is offered only when the checkpoint was made with the same model and settings.
3. *Run inference.* Runs in two phases.
   - Phase 1 runs the network and saves the flow checkpoint.
   - Phase 2 computes the masks from the flows. You can repeat phase 2 with other mask settings without running the network again.
   - The result opens in napari: image, labels, outlines, centroids, and, when available, cell probability and flows.
   - If the kernel crashes, choose *Resume from checkpoint* and run the cell again.

**3. MODEL COMPARISON** (optional). Tick the pretrained models and the fine-tuned models found in the models folder (Cellpose saves them without a file extension), or add paths. The next cell runs the same crop through each and shows the label maps side by side.

**4. HYPERPARAMETER OPTIMIZATION** (optional). A grid over `flow_threshold` (0.2, 0.4, 0.6), `cellprob_threshold` (−1, 0, 1) and `flow3d_smooth` (0, 1, which smooths the 3D flows and helps with anisotropic data). *Reuse network output* runs the network once and varies only the mask step (3D). The result is a grid of label maps with the best one highlighted and added to napari, and the score of every combination.

**5. EXPORT.** Writes the Cellpose *Segmentation* as `<image>_segmentation_<date>_<time>.tif`; later steps rely on this name. It also writes the centroid CSV if ticked, and the lineage. *Add to names* puts your word after the version: `<image>_segmentation-<word>_<date>_<time>.tif`. Then go on to E+.

**6. CELLPOSE TRAINING.** Fine-tunes Cellpose on the crops repaired in E+. The steps are slice preparation, data augmentation, setting up training, the *Train* button, and the training documentation. See [Fine-tuning Cellpose in E](#fine-tuning).

**Getting a good segmentation.** Some guidelines for the Cellpose settings:

| What you see | What to try |
|:--|:--|
| Nuclei missing | Lower *CellProb* (for example −1 or −2) |
| Many small fragments | Raise *Min Size*, or raise *CellProb* |
| The mask step is slow | Lower *Max Iter* |
| Out of GPU memory | Turn on the seed cap; lower *Batch Size* |
| Not sure which thresholds suit your data | Run the grid (part 4) and compare on the same crop |
| Boundary errors whatever the thresholds | Repair crops in E+ and fine-tune (part 6), then segment again with the new model |

The kinds of boundary error worth repairing are:
- *under-segmentation*: two nuclei share one label;
- *over-segmentation*: one nucleus has several labels;
- *boundary offset*: the label's outline does not follow the nucleus.

When adjusting thresholds stops helping, fine-tuning is the remedy.

---

<a id="step-e-plus"></a>
### E+ · Review and repair labels

`E+_repair_labels` (banner: LABEL REPAIR). Reviews and repairs a nuclei segmentation, on any machine. You refine it, find the labels worth a look, and repair them, in the whole image or crop by crop, here or on the iPad. Then you export the version the next steps start from. The repaired crops train Cellpose in E.

**Reads.**
- The raw image (`.ims` / `.tif` / `.h5`) and its segmentation (`.tif` / `.h5`), usually E's export.
- E's Cellpose flows of the image (`<image>_flows_checkpoint.npz` in `<data folder>/E_nuclear_segmentation/`), when they exist.
- The rankers saved in `X_label_feedback`, the iPad batches in the Drive folder, and the crops folder of another machine.

**Writes.**
- `<data folder>/E+_repair_labels/` holds the run record only: the load, checks, repair starts, every committed crop, exports, iPad batches, merges and deletions.
- The exported labels go to `<data folder>/E_nuclear_segmentation/` (where F looks for them) as `<image>_<version>_<date>_<time>.tif`, with centroids and lineage.
- A repaired version saves the labels it was repaired from, once, in `<data folder>/label_ledger/`. The ranker's scores go there too (`<sample>_suspects.csv`).
- Committed crops go to the crops folder shown, by default the repository's `results/repair_training_crops` (pooled across datasets).
- iPad batches go to the Drive folder `G:/My Drive/MORPHISTO repair` (Google Drive for Desktop).

Each committed crop records its source file, its position in the volume, the machine it was committed on and the dataset's tissue range (the normalization inference applies).

**Environment.** `danuser`; the SAM2 tools start their own `micro-sam2` worker on the GPU.

**1. LOAD.** Pick the raw image and its channel, and the segmentation, usually E's export. The voxel size is read from the raw image when it has one. **Load** opens both in napari (*Nuclei*, *Segmentation*) and finds E's Cellpose flows of the image. Commits go to the crops folder shown.

**2. REFINE** (optional). Joins labels that Cellpose split into pieces, then grows every label out to its nucleus, by cell probability (E's flows), nuclear stain or both, and never into another label. The result is a new layer, *Refined (…)*, next to *Segmentation*; the later parts pick it. Orange rings in the *Bridges* layer mark the connections that were made. The refine panel is set up again at every load.

**3. REVIEW.** There are two ways to find the labels worth a look. Each puts its list into the *Suspects* dock in napari:
- **Previous** / **Next** walk the list. The label under review is outlined in yellow, and the status line says why it is listed.
- *Kind* orders the list by one kind of error: *split*, *merge*, *deleted* or *reshaped*.
- Every tenth place is a label drawn at random, so a stretch of the list also tells you how many labels are wrong whatever the list prefers.
- Once the crop repair runs (part 4), **Add to crop selection** puts the label under review into its selection.

The labels are only read in this part.

1. *Checks.* Plots every label's volume on a histogram and lists three kinds of label:
   - labels below *Small*: fragments or debris; delete them or merge them into their nucleus (kind *deleted*);
   - labels above *Large*: two or more nuclei as one; split them (kind *split*);
   - touching labels whose centres are closer than *Duplicates*: one nucleus divided between ids; merge them (kind *merge*).

   The cut-offs start at a quarter and two and a half times the median volume; move them along the histogram. **List** fills the dock.
2. OPTION *Suspects.* Uses a ranker trained in `X_label_feedback` on the corrections of earlier samples. It learned which labels tend to be split, merged, deleted or reshaped. Pick the labels layer (the refined version by default) and a saved model, then click **Score**. The labels are saved as `<sample>_E-auto_<hash>.tif` in `label_ledger`, their features are measured (cached, so a second run is quick) and `<sample>_suspects.csv` is written beside them. A file with the same labels opens with its suspects at the next load.

**4. REPAIR.** Pick the labels layer to repair (the newest is picked: *Refined (…)* when made, else *Segmentation*) and the mode, then click **Start repair**.

- **Crops (training data)**, the *Training Data Generator*:
  1. **Select Mode**: click the masks to repair (click again to deselect), or use **Add to crop selection** from the review dock.
  2. **Generate Crops**: one 224 × 224 crop per selected mask, with a Z range that includes the touching masks.
  3. **Open Next Crop**: the crop opens in its own viewer. Repair it with the standard tools, click **Commit**, close the viewer, and repeat.
- **Whole image**, the *Label Repair* tools (reslice, merge, segment, delete, re-label, paint, SAM2): these work in the whole volume, and the edits go into the layer *Repaired Segmentation*, which you export in part 5. **Preview** + **Commit** also saves a repaired region as a training crop.

Starting again (another layer or mode) replaces the repair dock.

Repairing crops for training:
- **Correct every nucleus in the crop**, not only the one you selected. Training learns from all masks in the crop, so whatever is left wrong is learned as right.
- Collect crops from several images and regions rather than many from one place.

**5. EXPORT.** The labels version to keep: *Segmentation*, *Refined (…)* or *Repaired Segmentation* (the newest is picked). It is written as `<image>_<version>_<date>_<time>.tif` into `<data folder>/E_nuclear_segmentation/`, where F and the later steps look. The export also writes the centroid CSV if ticked, and the lineage. A repaired version saves the labels it was repaired from once in `label_ledger`. Crop repairs need no export: each **Commit** is saved.

**6. EXPORT FOR iPAD.** Start the crop repair first (part 4, *Crops*). Under *Fill from*, choose what fills the batch: the masks selected in napari, the top suspects of these labels, or the corrections of the label ledger. **Export batch** writes their crop windows, sized and placed as **Generate Crops** would, into a new batch in the Drive folder, with the dataset's provenance and tissue range. On the iPad, open the **Nuclei Repair** app. The batch appears in its list; repair with the Pencil, then **Commit** or **Skip** each crop. Commits are written back into the batch's `repaired/` folder.

**7. IMPORT FROM iPAD.** Lists every batch with its progress on the iPad. **Preview** shows what would be added, and **Import** adds the committed crops to the training crops. Importing only adds, so it is safe to repeat. The exception is a crop committed again on the iPad, which replaces its earlier import; *Preview* lists such crops.

**8. MERGE CROPS FROM ANOTHER MACHINE.** Run this on the workstation. Copy the crops folder of the other machine over (USB drive or network share, for example to `results/incoming/<machine>`), choose it under **Merge from**, click **Preview**, then **Merge**:
- crops not yet here are added, with their sidecar files;
- identical crops are skipped, so merging a full copy, or merging twice, is harmless;
- a crop with a known name but different content is reported and left alone;
- crops unticked on the other machine arrive unticked. The train/test split is not touched; new crops get their side at the next slice preparation in E.

**9. TRAINING CROPS.** **Delete all crops** asks first, then deletes each crop's image, masks, sidecar (`_meta.json`) and its masks from before the repair. The crop list and the train/test split stay. The notebook warns: the crops are collected over several rounds, so **do not delete them** unless you are completely sure.

---

<a id="step-f"></a>
### F · Nuclear classification

`F_nuclear_classification` (banner: LABEL CLASSIFICATION). Classifies nuclei by the staining of other channels, overlapping the nucleus and/or surrounding it. You annotate examples interactively in napari. The banner links to a page that defines all features (built by `scripts/build_classifier_feature_map.py`).

**Reads.**
- The nuclei labels, pre-filled with E's newest export in `E_nuclear_segmentation/` (this includes E+'s exports).
- The marker images (TIFF or IMS): a binary cell mask, cell intensities, and the nucleus channel for inspection. Fields left blank get the files and channels of the last load. The voxel size comes from an `.ims` (editable).
- *Load saved session* reads an export's `_classifier.joblib` or `_classification.csv`.

**Writes.** `<data folder>/F_nuclear_classification/`. Every exported name starts with the sample and the time, `<sample>_<YYYYMMDD_HHMM>`:
- `_classification.csv`: the classification table;
- `_classifier.joblib`: the session (model, annotations, predictions, blind test set);
- `_training_pool.json`: the training pool for later samples, when nuclei were classified by hand;
- `_tissue_mask.json`: the tissue-mask settings, when a mask was applied;
- `_classified_labels.tif`: positives 1..N, negatives N+1..M;
- positive and negative label stacks with the original ids and as centroid spheres, when ticked;
- `_repaired_nuclei.tif` with its lineage. G and I take the newest `_repaired_nuclei.tif` + `_classification.csv` pair by name.

Also written: review checkpoints (`_checkpoint_*`, a cache rewritten by every review cell), and the Cellpose network output of the OPTION in `cellpose_network/` next to the image (shared with G).

**Workflow.** Load → (Cellpose, tissue mask) → initialize → annotate → train → predict → blind test → iterate → review labels → export.

**1. LOAD DATA**
- Fill the `Ch:` fields (see [Channel fields](#channel-fields)). Mask and intensity inputs can be combined. A session saved with fewer markers still loads: annotations, predictions and the blind test set carry over, and the next training uses every marker.
- **Show cells as** sets what a cell is while you annotate and review: its *label* mask, or a *centroid sphere* of a given size (easier to judge). Results belong to the label ids either way. The export writes classified labels and, if ticked, classified spheres. What is measured is set in *Set up training*.
- OPTION *Cellpose cell probability.* One Cellpose network pass (cpsam by default) over up to three channels. It adds two markers that the classifier measures like any other:
  - `cp2d_prob[…]`: the cell probability, 0–1;
  - `cp2d_flow[…]`: the flow convergence, which is high for a nucleus at the centre of a cell, near 0 for one beside a cell, and negative on cell borders.

  *2D slices* runs the network per Z slice; *3D* runs Cellpose 3D (markers `cp3d_…`) in tiles sized to the RAM available. Run it before *Initialize classifier*. Check on the blind test set whether it gains anything: with few annotations, extra features can cost accuracy.
- OPTION *Tissue mask.* Classifies only the nuclei of the upper tissue layer. In every XY column the tissue top is where the signal (`Ch:`, by default the nucleus channel) first exceeds the threshold, counted from the *Top* side.
  - The mask reaches *Depth* µm down from the top and *Safety* µm up.
  - *Signal blur* and *Gap bridging* keep the top from dropping into dim gaps.
  - *Keep*: *Depth band*; *Surface rows* (the first rows of nuclei from the surface, counted in 3D, into folds and under overhangs); or *Both*.
  - *Preview* shows a 20 µm XZ slice; *Show in napari* shows the whole mask.
  - *Apply* keeps the nuclei whose centroid lies in the mask, and *Remove* undoes it. Re-run *Initialize classifier* after either.

  The export writes each nucleus's `surface_row` and flags nuclei at gap columns (`at_gap`) for analyses to leave out.

**2. ANNOTATION, TRAINING, PREDICTION**
1. *Initialize classifier.* Opens napari with the markers, the nucleus channel, the nuclei and the point layers.
2. OPTION *Load saved session.* Skip it when starting fresh. Option A: a model (`.joblib`), which restores the classifier for re-prediction. Option B: a classification CSV, which restores the classes only. The newest file of the results folder is filled in; *Found* lists the others (including sessions of the old notebook version in `results/cell_classification`).
3. *Annotate.* Select the `positive_points` layer and click on positive cells; select `negative_points` and click on negative cells. **Q/W** scroll through the Z slices.
4. *Set up training.* Run it after placing points; the points become annotations. Choose the region (mask + ring, sphere, or both), the radii and a checkbox per feature and marker. *Set as default* keeps them. *Earlier samples* adds the training pools (`*_training_pool.json`) of other samples, put on this sample's scale.
5. *Run classifier.* Trains on the annotations.
6. *Predict and manually correct.* Predicts every cell and lists the uncertain ones to check.
7. *Blind test set.* Draws random nuclei that the classifier never trains on. Call each one on the marker alone; predictions, points and class layers are hidden meanwhile. Every training then prints balanced accuracy, sensitivity and specificity on these calls, and *Show errors* steps through the cells the model gets wrong. The calls also count as annotations and are saved with the session.
8. *Iterate.* Add corrections and re-run *Set up training*, *Run classifier* and *Predict*.

**3. LABEL REVIEW**
1. *Duplicate labels.* Touching labels whose centroids are closer than `max_distance_um` form a group. A group of one class (or all unclassified) is merged into its largest label. Mixed groups go to the *Duplicate Label Review* panel: merge as positive or negative, keep separate with classes, or delete.
2. *Touching labels.* Review of touching labels.
3. *Shape review.* Labels below a sphericity threshold, one by one: keep, delete, or split (by watershed from eroded seeds) when nuclei are fused.
4. *Size filter.* Measures the volumes; set *Min vol* / *Max vol* (µm³) per class, preview, then delete.
5. *"Last round…".* Positive (red) and negative (grey) in separate layers. Pick a label with napari's picker, then click *To Negative* or *To Positive*. This moves the point too, so *Set up training* keeps the new class.

**4. EXPORT.** Tick the options, then click *Export*. *Add to names* puts your word before the suffix, so G and I still find the pair.

> **Note.** The export first deletes the nuclei left unclassified, in place, from the napari `nuclei` layer too. The classifier forgets them and the lineage records their ids. Export once the review is done.

---

<a id="step-g"></a>
### G · Cell segmentation

`G_cell_segmentation` (banner: WHOLE CELL SEGMENTATION). Finds the whole cell around each classified nucleus. A watershed floods from the nuclei (or from spheres at their centres) through the cell mask, on a signal you choose and preview on a crop: Cellpose flows, membrane, cytoplasm, edges, or the distance alone. You then review the cells (small and large labels; nuclei re-classified, split or added in the *Seeds* box), find their protrusion dots, and export everything for H and I.

**Reads.**
- The nuclei labels and classification: the newest of G's own and F's exports in the workspace (pre-filled), else those of the last load.
- The `.ims` with the intensity, cell-mask and nuclei channels.
- *Resume or reload* reads G's exported cells (`…_mac-labels.tif`) back in.

**Writes.** `<data folder>/G_cell_segmentation/`: the export (cells and their features, the nuclei with their classes and edits, the protrusion dots) and the *Dots* box's decisions (`<image>_dot_labels.csv`, saved as you go). The Cellpose output is a cache next to the image (`cellpose_network/`, shared with F), replaced when its settings change.

**1. LOAD DATA**
- Inputs:
  - the latest repaired nuclei labels (`.tif`) and the classification (`.csv`);
  - the `.ims` file, with the intensity (a channel, or an expression such as `c0+c2+c3`) and the cell mask (a mask channel as it is, or channels or an expression thresholded by Otsu, Li, triangle, Yen or a manual value);
  - *Seeds*: the classified nuclei masks, or spheres at their centroids (size in µm).
- Run *Load Data* and *Visualize*. Then choose the cell mask by eye in napari's *Cell mask* panel, which shows every threshold method with its level and share of the volume; click one to draw it. Run the next cell to use it, and run it again after choosing another.
- *Seeds and nuclei.* napari's `seeds` layer holds a point per nucleus: red positive, grey negative, blue unclassified. Select points (or click a nucleus or its cell), then use the *Seeds* box:
  - **Positive**, **Negative**, **Delete**, **Split** (place the centres, give each a class, *Apply split*) and **Undo**;
  - drag points to move seeds;
  - add points for seeds without a nucleus (yellow), then *Apply seeds*; *Reset* drops those.

  The nuclei and their classes change with these edits, and the export writes them. Re-running *Load Data* drops the edits.
- OPTION *Tissue mask.* F's tissue mask, starting from the settings of F's run when F recorded them next to the classification (`<stem>_tissue_mask.json`), else from F's defaults. *Set as default* in either notebook sets both. *Apply* hands the mask to the watershed, which then floods only inside it, so cells are cut sharply where it ends. *Remove* lifts it.

**2. CELL SEGMENTATION**
1. *Signals and preview on crop.*
   - Set a crop in napari, tick the signals to compute and click *Calculate for crop*. Each signal becomes a `crop: …` layer to compare. Computed signals are kept: tick more and calculate again.
   - In the watershed settings, choose the signal and its weights; the `crop: landscape` layer follows them.
   - *Preview on crop* floods the crop from the seeds (`crop: preview`) and lists the result. Come back and change the signal or the weights as often as you like.
   - Re-running the settings cell resets the settings to the saved defaults.
2. *Full volume segmentation.*
   - *Run Cellpose on full volume*, only for the *Cellpose flow* signal.
   - Save its output for reuse.
   - *Compute distance transform & watershed landscape* (run once).
   - *Run watershed*. Re-run it freely with other settings; with *No loops*, no cell closes a loop around an obstacle.

**3. REVIEW**
1. *Resume or reload.* Run this before the review steps. If the segmentation is still in memory, it does nothing. Otherwise it loads one from disk; the newest cells and nuclei are pre-filled.
2. *Small labels.* Merge fragments into their neighbours, or re-segment the boundary.
3. *Large labels.* Labels above a volume percentile, often fused cells or artefacts: split or delete them, create a nucleus, or rescue a negative nucleus.

The review cells free the memory of finished segmentation stages. If one freed the Cellpose output, re-run the Cellpose cell before you segment the full volume again.

**4. PROTRUSION DOTS.** The 3–4 µm peaks of a channel (LYVE1) at the tips of protrusions, decided by you in the **Dots** box that docks on the right of napari:
1. **Find candidates**.
2. Zoom to a field and click **Label this view**. Mark each orange ring *Dot* or *Not a dot*. Tick *blind test* for one view, so the classifier is scored honestly.
3. **Train**.
4. **Most uncertain**, then **Train** again, until the blind score holds.

Decisions are saved as you go and come back next time. The dots are assigned to the cells at export.

**5. EXTRACT BASIC FEATURES.** A look at the cells' features before the export, which measures them again as it writes.

**6. EXPORT.** Everything is written into the results folder as it is at the click:
- the cells, `<image>_mac-labels.tif` (read by H, I and J), and their features, `<image>_mac-features.csv`;
- the nuclei with their classes as edited here, plus a log of the edits: `<image>_<time>_repaired_nuclei.tif`, `_classification.csv` and `_review_log.csv`. They are in F's format, and *Load data* offers them next time;
- if ticked, the protrusion dots: `_dots.csv`, `_cell_dots.csv` (read by I) and `_dot_pool.json`.

*Add to names* puts your word before those endings.

---

<a id="step-h"></a>
### H · Morphology analysis

`H_morphology_analysis_v2` (banner: MORPHOLOGY ANALYSIS v2) is the morphology notebook on the landing page. It finds shape phenotypes of the cells G segmented. Shape features and a 3D autoencoder give every cell a profile. The profiles form a continuum, whose axes (*shape modes*) and corners (*archetypes*) are mapped back into the tissue and compared with the markers of the image.

**Reads.**
- G's newest cell labels (`G_cell_segmentation/<image>_mac-labels.tif`) and its per-cell table (`_mac-features.csv`: cell and nuclear volume, N/C ratio, joined by label id).
- The image the cells were segmented on (`<image>.ims`), which gives the voxel size (the labels carry none) and the markers. These are pre-filled from the workspace.
- On demand: a saved v2 analysis (`.h5ad`, *Resume*), a saved autoencoder (*Frozen model*), a shape space (`.pt`: *Frozen archetypes*, *Number corners after*), and structure masks.

**Writes.** `<data folder>/H_morphology_analysis_v2/`:
- plots (`plots/`, time-stamped);
- the shape space of every archetype fit, `shape_space_<date>_<time>.pt`;
- the rotating gallery (a time-stamped GIF);
- the export: `cell_morphology_results.csv` and `morphology_analysis.h5ad`, feature tables, models, and the archetype test and enrichment tables, archetype, cluster and hotspot volumes.

**What v2 does differently**, in short:
- The shape embedding holds shape only. *Form* (elongation, flatness, sphericity, solidity) replaces the orientation and polarity groups. Pose (how the long axis lies) and tissue polarity are kept as separate variables.
- Curvature, SPHARM and 3D Zernike invariants do not depend on position, rotation or size. The SPHARM misfit flags cells that are not star-shaped.
- Apico-basal polarity is read along each cell's local tissue normal (volume balance, base and apex breadth, taper, tilt, nucleus height). It stays out of the shape embedding.
- The autoencoder sees each cell turned into its own principal axes, reports the loss of held-out cells, and can be saved and applied frozen to other datasets.
- The shapes form a continuum, not types. Inference runs on continuous coordinates: shape modes, archetypes, tissue coordinates, correlation length. Clusters are kept as exploratory bins only.

**1. LOAD DATA**
- *Cells* and *Image*: see *Reads*. *Voxel (µm)* fills in from the image and says where its values come from; type them only for an image without a voxel size.
- *Several datasets* (Options): the cells of several label files analysed together, their ids prefixed with the dataset names.
- OPTION *Resume a saved analysis*: reload the features, embeddings and clusters of an earlier run (`.h5ad`) instead of computing them, then continue with any step after SHAPE FEATURES.

**2. SHAPE FEATURES**
1. *Preprocessing.* Resamples every cell mask to cubic voxels of *Target Spacing* µm (an image may step 2 µm in Z but about 0.46 µm in XY), so shapes are measured in µm, not in voxels. *Smoothing Sigma* smooths the masks before surface meshes are made. A re-run starts again from the masks as loaded.
2. *Morphology features.* Tick the groups:
   - spectral (Laplace-Beltrami eigenvalues, the "shape DNA"; *N Eigenvalues*, *Normalization*);
   - curvature;
   - Zernike moments (*Zernike Order*);
   - form, pose and polarity (*Tissue surface at*, *Layer fit*, *Nuclei labels*);
   - SPHARM (*SPHARM degree*);
   - optionally fractal dimension and processes (thickness spectrum, skeleton).

   *Nuclei labels* (polarity, and later the packing territories and nucleus offsets): left blank, it takes the nuclei G exported with the cell labels (the newest `<image>_<time>_repaired_nuclei.tif` beside them). Browse only to use other nuclei.
3. *3D autoencoder.* Either trains on the cells turned into their principal axes, or applies a saved model frozen (*Frozen model*). During training a share of the cells is held out, and the weights of the epoch with the lowest held-out loss are kept. A reshuffle cell shows example reconstructions.

**3. EMBEDDING, SHAPE MODES, CLUSTERS AND ARCHETYPES**
1. *Dimensionality reduction.* PCA and UMAP of the shape groups ticked. Each group is standardised, reduced to 10 PCs and scaled, so every group weighs alike whatever its number of columns. Seeds are fixed, so the same data and parameters give the same embedding.
2. *Shape modes.* The main axes of the embedding: how much variance each carries, what it means (its Spearman r with the named descriptors), and what it looks like (real cells along it, face on and side on). Set *Shape modes* and *Cells per mode*.
3. *Clusters (exploratory).* Cluster discovery (multi-seed stability, silhouette), views by autoencoder, explicit features or combined, concordant cells, and feature importance. The clusters bin the continuum for display. They are not cell types, and tests between them are tests between arbitrary cuts.
4. *Overview.* Every view of the clusters and the main shape measures on the UMAP.
5. *Archetypes.* Pareto task inference (Hart et al. 2015; Adler et al. 2019).
   - For m archetypes a polytope is fitted in the first m − 1 shape modes and tested against the same cells shuffled mode by mode. The fewest archetypes that beat the shuffles (p ≤ 0.05) are used, unless *Use* names a number.
   - The *Specialists* share of cells nearest each corner are its **specialists**; the rest are **mixed**. Every cell's mixture of the corners (weights summing to 1) goes into the results.
   - **Frozen archetypes** compare animals: fit once on cells pooled from all animals (load several datasets together), then give the saved `shape_space_….pt` for each animal. Its cells are placed in the reference's shape modes and read against the same corners.

**4. ARCHETYPES AND CLUSTERS IN NAPARI**
1. *Active view.* Sets the groups every later step uses: the archetype specialists (the default; C1..Cm are the cells nearest A1..Am, C0 the mixed cells), or a clustering (combined, autoencoder only, explicit only).
2. *UMAP selector.* Lasso cells on the UMAP to see them in the tissue; *Save* turns a selection into a subpopulation.
3. *Subpopulation.* Restricts the tissue steps to a saved subpopulation.

**5. TISSUE ORGANISATION**
1. *Neighbourhood enrichment* (exploratory): a z-score heatmap of whether cells of one group neighbour cells of another more (red) or less (blue) than chance.
2. *Spatial gradients*: how fast the shape features change from a cell to its neighbours.
3. *Morphology hotspots* (method *local_clustering* is best here). Then *Archetype hotspots* (Getis-Ord Gi* of each archetype weight, with false discovery rate), and *Unusual for where they sit*: every cell against the median shape of its 30 nearest cells. Clustered anomalies are candidate local events; isolated ones are candidate segmentation errors to check in napari. A bias check then asks whether the UMAP follows the tissue axes or the cells' pose. Check depth (Z) before reading such a link as biology.
4. *Anatomical proximity*: binary masks of structures (vessels, nerves; a `.tif` mask or an `.ims` channel or expression with a threshold, 0 = Otsu), tested by distance transform and permutation.
5. *Tissue coordinates*: depth below the local tissue surface, nearest-neighbour distance and gap, local density (*Density radius*), and image coordinates (which describe the acquisition, not the tissue). *Shape and position* tells how much of each shape axis position predicts.
6. *Contacts and coverage*: contact fraction, partners, and the exposure of the apical, lateral and basal surface. Read these with care: watershed lines count as contact, Z faces are coarse at 2 µm planes, and touching cells share marker signal at their contact.
7. *Packing*: each layer cell's territory (a Voronoi region seeded with the nuclei, clipped to the tissue footprint) against the cell's own footprint, by area, orientation and elongation. This gives each shape value a *packed* and an *intrinsic* part.
8. *Shape and position*: random forests from tissue coordinates to shape axes, in spatial-block folds.
9. *Correlation length*: over what distance cells resemble each other in each shape axis. A few cell diameters points to local signals; hundreds of µm to a tissue-scale gradient.
10. *Layers in napari*: active view, concordance, hotspots, one weight layer per archetype, distances and gradients over the cell labels.

**6. MARKER INTENSITY**
1. *Intensity per cell*: one entry of the channel field per marker (`0, 3, c0+c2`); the image loaded above and all its channels are pre-filled.
2. *Marker position in the cell*: where each marker sits along the tissue normal and sideways, and its shell against its core, with controls for depth and chromatic offset.
3. *Intensity gating*: negative, low and high per channel.
4. *Intensity and shape*: Spearman correlations (Bonferroni).
5. *Intensity per group* (exploratory): Kruskal-Wallis with Dunn's post-hoc test, plus violin plots.
6. *Shape → marker prediction*: does shape predict a marker beyond where the cell sits and how large it is? Random forests in spatial tiles (*block_um*), against a size + depth baseline, with a *beyond position* table. *Packed or intrinsic* asks which part of shape carries the marker.

**7. WHAT SETS THE ARCHETYPES APART.** Each archetype's specialists against all other cells, cell by cell and within spatial tiles. The difference is given as the difference of medians in IQR. The notebook says replication across animals decides.

**8. REPRESENTATIVE CELLS.** The most typical cell of every group, drawn on the UMAP, and a rotating 3D gallery (a GIF in the results folder).

**9. EXPORT.**
- Always: the results table (`cell_morphology_results.csv`) and the analysis (`morphology_analysis.h5ad`, used by *Resume* and by J).
- As ticked: the feature tables, PCA and UMAP coordinates and models (the autoencoder with its grid size and alignment, for *Frozen model* use on other datasets).
- From the steps that ran: the archetype test and enrichment tables, and the archetype, cluster, concordance and hotspot volumes (`.tif`; cluster labels C0 = 1, C1 = 2, …; grey-value versions C0 = 5, C1 = 10, …) and the tissue tables.

**Choosing the settings.** These hold for both versions of H:

| Setting | Raising it | Lowering it |
|:--|:--|:--|
| Target Spacing (µm) | coarser, faster | finer, slower |
| Smoothing Sigma | rounder shapes, less noise | more surface detail and noise (0 = none) |
| N Eigenvalues | finer surface detail, slower, may include noise | gross shape only, faster |
| Zernike Order | more coefficients, finer detail | fewer, coarser |
| SPHARM degree | finer features, may fit noise | smoother approximation |
| Latent Dim | more detail, risk of overfitting | stronger compression, coarser groupings |
| Epochs | better fit while the loss still falls | faster, may underfit |
| Batch Size | smoother training, more GPU memory | less memory, noisier |
| Learning Rate | faster, may become unstable | slower, more stable |
| PCA Components | keeps more variance (and noise) | more compression |
| UMAP Neighbors | global structure, may merge groups | local structure, may fragment |
| UMAP Min Dist | spread-out, continuous embedding | tight clumps |
| Resolution (Leiden) | more, smaller clusters | fewer, larger clusters |

Notes on the settings:
- Spectral *Normalization* by area makes the eigenvalues independent of cell size; *None* keeps size in them.
- Autoencoder training: if the loss oscillates wildly, lower the learning rate. If it falls very slowly, raise it. If the held-out loss rises while the training loss falls, the model is overfitting: use fewer epochs or a smaller latent dimension.
- Clustering methods: Leiden (default), HDBSCAN, k-means, Louvain, hierarchical and GMM. HDBSCAN labels cells that fit no cluster −1 (noise).

**H v1** (`H_morphology_analysis`, off the landing page). It follows the same steps up to the clusters: preprocessing; spectral, curvature, Zernike, SPHARM and orientation features; the 3D autoencoder; PCA, UMAP and Leiden clusters (autoencoder, explicit and combined views); tissue organisation; marker intensity, with a cross-modal prediction in random 5-fold cross-validation. It has no archetypes, and its clusters are the groups of every later step. Its results go to `<data folder>/H_morphology_analysis/`. I pre-fills its morphology results from this folder (see [I](#step-i)); J pre-fills the newest `.h5ad` of either version.

---

<a id="step-i"></a>
### I · Cytometry analysis

`I_cytometry_analysis`. Puts every classified nucleus of a sample in one table: shape, position, the intensities of every channel in nucleus, cytoplasm and cell, F's classification and H's results. You explore it as in FlowJo. Gates on dot plots make named, nested populations that light up in the tissue, and regions drawn or cells picked in the tissue make populations too.

**Reads.**
- The IMS image.
- The newest nuclei + classification of G (or F), with G's cells and dots and H's results. These are pre-filled from the workspace, else the files of the last load.
- Optionally a saved session (`…_session.json`), which fills in the rest.

**Writes.** `<data folder>/I_cytometry_analysis/`: the measures (reused while the inputs stay the same) and the export.

**1. LOAD DATA.**
- Inputs:
  - *Session* (optional);
  - *IMS file*;
  - *Nuclei labels* (`…_repaired_nuclei.tif`) and *Nuclei label classification* (`…_classification.csv`);
  - *Cell labels* (`…_mac-labels.tif`, from G);
  - the morphology results (`cell_morphology_results.csv`, from H, optional);
  - *Dots* (`…_cell_dots.csv`, from G's Dots box, optional).
- The load reads the channel names and voxel size from the IMS file. Nuclei and cells must come from the same export: if cells have ids that no nucleus has, the load stops.
- The next cell shows the channels at full resolution in napari; the measures read them from there.

The morphology field is pre-filled with the newest `cell_morphology_results.csv` of H or H v2 in the workspace.

**2. COMPILE**
1. *Nucleus mask.* The nuclear channel (Hoechst or DAPI, found by name) above a threshold, combined with the nuclei labels. It shows where nuclei are even where a label has a defect. Choose the threshold by eye in the *Nucleus mask* box, which shows every method with its level and share of the volume; *Manual value* takes your own. If no channel is named Hoechst or DAPI, type the nuclear channel in the box.
2. *Measure.* Nuclei are first repaired from the mask (a dropped plane between two planes of a nucleus; mask voxels within 1 µm in the plane). Then, for each nucleus and its cell, it measures shape, position and 15 intensity measures of every channel, in the nucleus, the cytoplasm (cell minus every nucleus) and the cell. The measures are saved and reused while labels, IMS file, voxel size and mask stay the same.
3. *Table.* One row per nucleus: class, position, shape, intensities, F's classifier columns and H's results.

**3. GATING.** The gating box docks on the right of napari, in place of the *Nucleus mask* box.
- *The population tree.* *All nuclei* and, below it, *Has cell*, where both plots start. The tick decides whether a population is shown in the tissue. *Rename*, *Colour*, *Delete* and *Combine* edit populations.
- *Two plots.* Each has a population, a dot plot or histogram, X / Y columns, scale, dot size, opacity, density and square axes.
- *Gates.* Polygon, Rectangle, Ellipse and Quadrant on dot plots; Range on histograms.
- *Tissue tools.* Populations are shown on the labels or on a sphere per nucleus. *Region* and *Pick* make populations from the tissue. Gates and images can be saved from the box.
- Click a dot, or a cell in the tissue: the cell is outlined in the tissue and its dot is ringed in both plots. *Unselect*, or a click on empty tissue, clears it. *Reset view* undoes a zoom.

Re-running the gating cell starts without gates; *Load gates* brings them back.

**Coming back later.** *Save session* in the gating box (the export writes one too) keeps the inputs, nucleus mask, populations, plots, tissue view and napari's display. Choose it under *Session* in LOAD DATA and run the cells: the measures are reused, and the rest comes back as it was.

**4. EXPORT.** Written with the image name and time as prefix:
- the table with a column per population (`pop_<name>`);
- the gates;
- a summary per population;
- the session.

---

<a id="step-j"></a>
### J · Comparative analysis

`J_comparative_analysis` (*under construction*). Compares morphology phenotypes across experimental conditions. It trains a classifier on a reference sample's morphology groups, classifies the cells of a test condition with it, and compares the two.

**Reads.**
- The reference: H's analysis (the newest `morphology_analysis.h5ad` of H v1 or v2 in the workspace) and the 3D cell labels it was made from (G's newest `…_mac-labels.tif`). These are pre-filled, else the files of the last load.
- The test condition's label volume(s).
- Optionally, a classifier saved earlier and further reference samples.

**Writes.** `<data folder>/J_comparative_analysis/`: the classifier after training, the export, and the plots of every step (`plots/`, time-stamped).

**1. LOAD DATA.** Loads the reference analysis (features, embeddings, clusters) and the 3D labels the classifier learns from.

**2. CLASSIFIER TRAINING.** Trains a conditional autoencoder to recognize the reference's morphology groups.
1. *Labels and training parameters.*
   - *Label source*: *clustering* (the reference's clusters), *metadata* (a column of its table, *Metadata column*) or *file* (a CSV with `label_id` and class columns).
   - *Training epochs*, *Batch size*, *Learning rate* and *Anomaly threshold* (percentile: lower flags more cells as anomalies, 99 only the extremes).

   Or tick *Load existing classifier* (the newest `classifier_checkpoint*.pt` of the results folder is pre-filled) to load one instead of training.
2. *Train.* Every run trains a new classifier on a 70 / 15 / 15 % split. It classifies every reference cell (training curve, confusion matrix, confidence, anomalies) and saves `classifier_checkpoint.pt` (complete: load it in step 1 next time), `classifier_model.pth` and `class_mapping.pkl`, asking before it replaces saved ones. During training, the best epoch's weights are kept in `conditional_autoencoder_best.pth` (rewritten by every training).
3. OPTION *Expand reference.* Adds more reference samples (their label TIFs) to make the classifier more robust. Each is classified with the first classifier, pooled, and the classifier is retrained and saved as `classifier_model_pooled.pth`. Skip this with one reference sample.
4. OPTION *Save the classifier.* A complete checkpoint of the classifier as it is now; after *Expand reference*, the pooled one.

**3. CONDITION COMPARISON**
1. *Test data.* The test condition's 3D label volume(s) (`.tif`; `.npy` and `.ims` work too): *Add Files*. Several files are stacked into one test set.
2. *Classify.* Each reference and test cell is cut out, resized to 64³ as in training, embedded and classified. The result is the share of every class in both conditions.

**4. ANALYSIS.** Run these steps in order; each one skips if its data are missing.
1. *Comparison data*: counts and shares per class, a chi-square test over all classes, and a Fisher exact test per class.
2. *Phenotype distribution*.
3. *UMAP embedding comparison*: both conditions together.
4. *Cluster overlap diagnostics*: whether each test cell's nearest reference neighbours belong to the same cluster. High overlap means the classifier places test cells among similar reference cells.
5. *De novo re-clustering*: pools reference and test and clusters from scratch, to see whether the test condition brings genuinely new phenotypes.
6. *Statistical tests*: per-class detail.
7. *Enrichment analysis*: which phenotypes are enriched or depleted in the test condition.
8. *3D shape gallery*: rotating shapes, reference against test. Its settings start from J's own defaults, else from H's rotating gallery.
9. *Shape diversity panel* (static thumbnails).
10. *Summary plots*.

**5. EXPORT.** Tick what to write:
- `classification_results.csv`;
- `reference_with_classification.h5ad`;
- `comparison_summary.csv` and `comparison_detailed.csv`;
- `comparison_shapes_rotating.gif`;
- the summary figures (PNG, 300 dpi).

The classifier itself is saved in part 2.

---

<a id="training"></a>
## 5. Training data and models

Cellpose gets better on your tissue when it is fine-tuned on nuclei you repaired. Your corrections also teach a ranker which labels to look at first. This material is pooled across datasets and kept in the repository's `results/` folder, not in a data folder.

<a id="repair-crops"></a>
### Repair crops

- **Where they come from.** E+ produces them in three ways:
  - committing a crop in *Crops (training data)* mode;
  - *Preview* + *Commit* in *Whole image* mode;
  - importing crops committed on the iPad.

  Crops from other machines arrive through *Merge*.
- **Where they go.** `results/repair_training_crops` (the crops folder shown in E+). Each crop has a `_meta.json` sidecar with its source file, position in the volume, machine and the dataset's tissue range.
- **Kept next to the crops.** `excluded_crops.json` (crops you unticked in E's slice preparation), `crop_split.json` (the fixed train/test split) and `cellpose_training/` (scratch slices, made again by every training run).
- **Do not delete them** unless you are sure (E+ part 9). They are collected over several rounds.

<a id="ipad"></a>
### iPad batches

1. In E+, start the crop repair (*Crops*), choose what fills the batch (*Fill from*: masks selected in napari, the top suspects, or the corrections in the label ledger) and click **Export batch**. The batch goes to `G:/My Drive/MORPHISTO repair` (Google Drive for Desktop).
2. On the iPad, open **Nuclei Repair**. The batch appears in its list. Repair each crop with the Apple Pencil, then **Commit** or **Skip** it. Commits are written into the batch's `repaired/` folder.
3. Back in E+, *IMPORT FROM iPAD* lists each batch with its progress. **Preview**, then **Import**. Importing only adds crops (safe to repeat), except that a crop committed again on the iPad replaces its earlier import.

<a id="fine-tuning"></a>
### Fine-tuning Cellpose in E

Cellpose-SAM is a 2D network; it segments 3D volumes plane by plane and stitches the planes. Training therefore uses 2D slices prepared from the 3D repair crops. In E, part 6:

1. **Slice preparation.**
   - Well-spaced XY planes are taken from each crop, from the centre outwards, spaced by *Z spacing*.
   - Slices with fewer than *Min masks* objects are skipped, and labels smaller than 16 px are dropped.
   - The crop list groups the crops by source, with their intensity, and flags suspicious ones. Untick bad data to keep it out of training. *view* shows every Z plane of a crop as Cellpose will see it, framed green where the plane is used.
   - *Test split* sets the share held out for testing. The split is made per crop, before slicing, and saved in `crop_split.json`: a crop keeps its side from run to run, so test scores of different runs are measured on the same held-out crops. Crops showing the same tissue stay on one side.
   - *Clear Training Slices* deletes the scratch slices without asking; the crops stay.
2. **Data augmentation** (optional). Elastic augmentation (*Alpha*, *Sigma*, *Preview Augmentation*) adds the planes that *Z spacing* skips, elastically deformed. Test crops are never augmented. Each epoch Cellpose also rotates, scales, flips and crops every sample on the fly.
3. **Set up training.**
   - *Epochs*, *Learn rate* (1e-5 recommended), *Images/epoch*, *Checkpoint every* (keeps the checkpoint with the best test F1; 0 keeps the final model), *Weight decay* (0.1), *Batch size* and *Auto-scale LR with batch size*.
   - *Base model*: a pretrained Cellpose-SAM or Cellpose-DINO variant, or *Custom model* to continue training one of yours.
   - *Normalization*: *Per-source range* (the default; each crop is normalized with the tissue range of the volume it came from, so a nucleus looks the same in training as in the volume being segmented), per-slice, or one fixed range.
4. **Run training.** Running the cell only shows the **Train** button; training starts on the click, so *Run All* never starts one by accident. Afterwards it prints the held-out test scores, baseline against fine-tuned (precision, recall, F1, IoU), and whether fine-tuning improved F1.
5. **Training documentation.** Every *Train* click is recorded in `results/repair_model/runs/<model>/`:
   - `log.txt`: everything the run printed, plus Cellpose's epoch log;
   - `run.json`: configuration, crop split, losses, learning rates, checkpoint scores, test metrics in total and per source;
   - `test_metrics.csv`, `training_curve.png` and `summary.txt`.

   `runs/overview.html` puts every model on one page.

**Using the new model.** The fine-tuned models are saved under `results/repair_model/`. In E, part 2, set *Model* to *Custom Model* with the new model, or compare it with others in *MODEL COMPARISON*. The model's `_norm.json` sidecar tells inference to compute each volume's own tissue range.

**The defaults and the guardrail.** The defaults follow the Cellpose fine-tuning recommendations: learning rate 1e-5, weight decay 0.1, AdamW, batch size 1 (the most updates per epoch and the least GPU memory, but slower). Small repair sets risk overfitting, and the held-out test F1 is the check: if it drops instead of rising, reduce the epochs, add data or lower the learning rate. Lower *Min masks* if your repairs are sparse.

<a id="ledger"></a>
### Label ledger and suspect ranker (X_label_feedback)

`X_label_feedback` (in `notebooks/`, environment `danuser`) keeps every manual correction of a sample's labels in one ledger and learns from these ledgers which labels of a fresh segmentation a correction is likely to touch.

**Lineage.** Every label export records its stage in a `_lineage.json` next to it:

| Stage code | Written by |
|:--|:--|
| `E-auto` | E's Cellpose export |
| `E-repair` | E+ export of a repaired version |
| `F` | F's `_repaired_nuclei.tif` |
| `G` | G's nuclei |

**Part 1, Ledgers.** There is one ledger per sample, in the `label_ledger` folder of the sample's data folder.
1. Browse for the *last* label file of the sample (usually the newest G or F export).
2. **Find chain** lists the files behind it (E automatic → E repair → F → G). Remove a wrong file, move one up, or add one.
3. Choose the nuclei image with its channel and, if wanted, E's flow checkpoint.
4. **Build** saves the ledger (`<sample>_ledger.csv`) and rewrites `overview.html` beside it.

Each change is recorded with the root labels it goes back to and, for deletions, why the label went (review, size filter, tissue mask, unclassified).

**Part 2, Crop ledgers.** Every training crop is paired with its masks from before the repair (from the crop itself or the Drive batch) and the two are compared. The result is `results/label_suspects/crops_ledger.csv`.

**Part 3, Ranker.**
1. **Add** each sample's `<sample>_ledger.csv`. The crops ledger is filled in; clear it to train on samples only.
2. **Train** measures every root label (cached as `<sample>_features.parquet`; the first run of a sample takes about a minute). It then holds out one group at a time (each sample, or with a single sample its 4 × 4 spatial blocks, and each crop source volume) and ranks it with a model trained on the rest. The table shows, per group, the share of its errors among its top 10 % of labels (random would be 10 %).
3. **Gate.** The pooled top 10 % must hold at least half of 20 or more split and merge errors.
4. **Save** writes the model and its record to `results/label_suspects/models/<name>/`. A name already in use is refused.

The saved ranker is what E+ uses under *Suspects*.

---

<a id="files"></a>
## 6. Files reference

**In the data folder** (`<data folder>` is the folder of your image):

| Location | What | Written by | Used by |
|:--|:--|:--|:--|
| `<notebook>/audit.jsonl`, `<notebook>/report.html` | run record of that notebook | every notebook | you |
| `pipeline_audit.jsonl` | events of all notebooks of the sample | every notebook | you |
| `<notebook>/plots/` | plots | the notebooks that plot | you |
| `A_alignment/ibex_aligned/` | one TIFF per round and channel, merged rounds, `ibex_alignment.log` | A | Imaris |
| `A_alignment/ibex_tile_aligned/` | one TIFF per tile with all rounds | A | stitching in Imaris |
| `A_alignment/ims_channels/` | `<stem>_ch<N>_<channel>.tif` | A (EXPORT) | |
| `B_spectral_unmixing/` | unmixed OME-TIFFs (one per method), channel-separated volume, mixing matrix, pipeline config, QC plots, `runs.log` | B | B (*Previous pipeline*, batch) |
| `C_deconvolution/<image>_deconv.ims` + `.json` | the image with deconvolved channels in place | C | D, E |
| `C_deconvolution/<image>_<channel>_deconv.tif` | one deconvolved channel (TIFF option) | C | |
| `D_image_restoration/<name>_restored.ims`, `.recipe.json`, report, `recipes/` | restored image and its recipe | D | E |
| `E_nuclear_segmentation/<image>_flows_checkpoint.npz` | Cellpose network output (cache) | E | E (*Resume*), E+ (refine, suspects), X_label_feedback |
| `E_nuclear_segmentation/<image>_<version>_<YYYYMMDD_HHMMSS>.tif` + `_centroids.csv` + `_lineage.json` | nuclei labels | E, E+ | E+, F |
| `E+_repair_labels/` | run record only | E+ | you |
| `label_ledger/` | root labels of repaired versions, `<sample>_E-auto_<hash>.tif`, `<sample>_suspects.csv`, `<sample>_ledger.csv`, `overview.html` | E+, X_label_feedback | E+, X_label_feedback |
| `F_nuclear_classification/<sample>_<YYYYMMDD_HHMM>_…` | `_classification.csv`, `_classifier.joblib`, `_training_pool.json`, `_tissue_mask.json`, `_classified_labels.tif`, `_repaired_nuclei.tif` (+ lineage), positive / negative stacks | F | F (*Load saved session*, *Earlier samples*), G, I |
| `F_nuclear_classification/…_checkpoint_*` | review checkpoints (cache) | F | F |
| `cellpose_network/` (next to the image) | Cellpose network output (cache) | F, G | F, G |
| `G_cell_segmentation/<image>_mac-labels.tif`, `_mac-features.csv` | cells and their features | G | H, I, J |
| `G_cell_segmentation/<image>_<time>_repaired_nuclei.tif`, `_classification.csv`, `_review_log.csv` | nuclei and classes as edited in G | G | G (next load), I |
| `G_cell_segmentation/…_dots.csv`, `…_cell_dots.csv`, `…_dot_pool.json`, `<image>_dot_labels.csv` | protrusion dots and the Dots box's decisions | G | G, I |
| `H_morphology_analysis_v2/` | `cell_morphology_results.csv`, `morphology_analysis.h5ad`, feature tables, models, `shape_space_<date>_<time>.pt`, archetype / cluster / hotspot TIFs, GIF | H v2 | H v2 (*Resume*, *Frozen …*), I (Browse), J |
| `H_morphology_analysis/` | the same for v1 (no archetypes) | H v1 | I (pre-filled), J |
| `I_cytometry_analysis/` | measures (reused), table with `pop_<name>` columns, gates, population summary, session | I | I (*Session*) |
| `J_comparative_analysis/` | `classifier_checkpoint.pt`, `classifier_model.pth`, `class_mapping.pkl`, `classifier_model_pooled.pth`, `conditional_autoencoder_best.pth`, comparison tables, `reference_with_classification.h5ad`, GIF, figures | J | J |

**In the repository** (on this workstation `D:\claude\RTMsegmentation`):

| Location | What | Written by | Used by |
|:--|:--|:--|:--|
| `results/repair_training_crops/` | repair crops with `_meta.json`; `excluded_crops.json`, `crop_split.json`, `cellpose_training/` (scratch) | E+ (commit, iPad import, merge), E (slice preparation) | E (training), X_label_feedback |
| `results/repair_model/` | fine-tuned Cellpose models; `runs/<model>/` and `runs/overview.html` | E (training) | E (*Custom Model*, model comparison) |
| `results/label_suspects/` | `crops_ledger.csv`, ranker models in `models/<name>/` | X_label_feedback | E+ (*Suspects*) |
| `results/incoming/<machine>/` | copies of other machines' crops | you | E+ (*Merge*) |
| `src/<notebook>_inputs.json` | remembered loads | every notebook | every notebook |
| `src/*_defaults.json` | saved panel settings (some keep their pre-2026-12-09 letters) | *Set as default* | the panels |
| `notebooks/deconv_presets.json` | C's presets | C | C |
| `notebooks/morphisto/` | the pipeline notebooks and the landing page (`00_MORPHISTO.ipynb`, icons in `landing/`) | | JupyterLab |

**Elsewhere:**

| Location | What | Written by | Used by |
|:--|:--|:--|:--|
| `G:/My Drive/MORPHISTO repair/` (Google Drive for Desktop) | iPad batches, with `repaired/` per batch | E+ (*Export batch*), the Nuclei Repair app | the iPad app, E+ (*Import*), X_label_feedback |

---

<a id="troubleshooting"></a>
## 7. Troubleshooting

### JupyterLab and the notebooks

**JupyterLab says the notebook file has changed on disk.** The notebooks are sometimes updated while one is open. Choose **Revert** (or *File → Reload Notebook from Disk*) to load the updated version. *Overwrite* would write your open copy back over the update.

**Saving fails ("permission denied", or the save is refused).** The notebook is locked. That is intended: your results still go to the results folder. To keep changes to the notebook itself, click the lock button next to the pipeline bar to unlock it.

**After an update of the code in `src/`, the notebook still behaves as before.** Restart the kernel. The notebooks do not reload modules in a running kernel.

**A plot or panel does not appear.** Use JupyterLab in the browser, as the Desktop shortcut opens it; some plots drawn from a button do not show in other front ends.

**The kernel died after FREE MEMORY.** That is what the cell does. Export before you run it.

**Old step letters in a text, a file name or a run record.** Run records and file names made before 9 December 2026 use the old letters. Run the migration once per data folder (see [Upgrading from the old letters](#upgrading)).

### Inputs and files

**The wrong file is pre-filled.** Pre-filled means the previous step's *newest* output in the workspace, or the files of the last load. Browse for the one you want. For F, the newest file in `E_nuclear_segmentation/` is whichever you exported last, from E or from E+.

**A step does not find the previous step's results.** Check the `Workspace` line printed at LOAD. Pre-filling works only within one data folder. Results made before the letter change sit in old-named folders until you migrate them.

**Results ended up in an unexpected folder.** The results folder follows the main input's data folder. Choose an input in the intended data folder.

**The export asks about existing files.** Choose an addition to the names (a free one is suggested), overwrite, or cancel. Nothing was written yet.

**A later step no longer finds an exported file.** Do not rename exported files by hand; the next steps find them by their endings (`_mac-labels.tif`, `_repaired_nuclei.tif`, `_classification.csv`, the date and time of E's labels). Use *Add to names* instead, which keeps those endings.

**I stops with "cells have no nucleus of their id".** The cell labels and the nuclei labels come from different exports. Take both from the same G export.

**I has no morphology results although H v2 ran.** I pre-fills from H v1's folder only. Browse to `H_morphology_analysis_v2/cell_morphology_results.csv`.

### Memory and GPU

**Out of memory (GPU or RAM), or a very slow machine.** End the kernels of the notebooks you finished (FINISH → FREE MEMORY). Each open kernel keeps its memory, GPU memory included, until it ends.

**E runs out of GPU memory.** Turn on the seed cap in *Normalize and preview* (it is on by default above 200 million voxels), and lower *Batch Size*. The mask step moves to the CPU by itself when the flows do not fit on the GPU.

**E crashed during inference.** The network output is in the flow checkpoint. Choose *Resume from checkpoint* and run the inference cell again. Keep the checkpoint until E+ is done, because E+ uses it to refine and to rank suspects.

**F's Cellpose 3D is slow.** It runs in full-Z tiles sized to the RAM available when it starts; close other kernels first.

**G's full-volume watershed needs the Cellpose output again.** The review cells free the memory of finished stages. Re-run the Cellpose cell, the landscape cell and the watershed cell.

**H's autoencoder runs out of GPU memory.** Lower the *Batch Size*, or untick *Use GPU (CUDA)* to train on the CPU (slower).

**B's NNLS says "CPU-vectorized".** CuPy (GPU) is not available; the unmixing still runs, on the CPU. For quick tests, load a coarser pyramid level.

### Particular steps

**A: a tile is MISSING in *Match tiles*.** The rounds' tiles are matched by their *Image N* index. Check that every round folder holds a tile with that index.

**B: the condition number is high.** Above 100, the ROIs contain bleed-through: move them to purer regions, or use Tikhonov. Above 50, try Tikhonov with alpha 0.01–0.1.

**C: clipped intensities in the 16-bit `.ims`.** The export prints how many voxels were clipped above 65535. Export as 32-bit to keep them.

**E: segmentation errors remain whatever the thresholds.** Repair crops in E+ and fine-tune Cellpose in E (see [Training data and models](#training)).

**E: the fine-tuned model is worse on the test crops.** Reduce the epochs, add crops (from several images), or lower the learning rate. Check that the crops were corrected completely.

**E+: the Suspects option has no model.** A ranker must first be trained and saved in `X_label_feedback` (part 3).

**F: nuclei disappeared after the export.** The export deletes the nuclei left unclassified, in place, and the lineage records their ids. Export once the review is done.

**F: extra Cellpose markers made the classifier worse.** With few annotations, extra features can cost accuracy. Compare on the blind test set, and drop them if they do not help.

**G: seed edits are gone.** Re-running *Load Data* drops the edits made in the *Seeds* box. Export first.

**G: the watershed settings went back to an earlier state.** Re-running the watershed-settings cell resets them to the saved defaults.

**I: the gates are gone after re-running the gating cell.** Use *Load gates*, or reload a saved session.

**J: the classifier changes from run to run.** *Train* always trains a new classifier. To reuse one, tick *Load existing classifier*.
