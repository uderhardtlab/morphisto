<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/logo/morphisto-dark.png">
    <img src="docs/logo/morphisto-light.png" alt="MORPHISTO: Morphologies In Situ Ontology" width="600">
  </picture>
</p>

**MORPHISTO** is a JupyterLab pipeline for 3D fluorescence images
(Imaris `.ims`, TIFF, HDF5): from aligning the acquisition rounds to the nuclei
and cells of every sample, their morphology, cytometry, and the comparison
between conditions. Each step is a notebook with napari viewers and simple
panels; the landing page `notebooks/morphisto/00_MORPHISTO.ipynb` leads through
them.

| Step | Notebook | What it does |
|---|---|---|
| **Image** | | |
| A | `A_alignment` | Rounds and tiles of an IBEX stack brought into register, channel by channel. |
| B | `B_spectral_unmixing` | Bleed-through out: fluorophores separated from overlapping channels. |
| C | `C_deconvolution` | Out-of-focus light put back where it came from, with a measured or computed PSF. |
| D | `D_image_restoration` | Channel arithmetic, then denoise, flatten, sharpen: a recipe per channel, previewed, then streamed over the whole volume. |
| **Objects** | | |
| E | `E_nuclear_segmentation` | Every nucleus found with Cellpose, and the model trained on your repairs. |
| E+ | `E+_repair_labels` | Refine, check, rank the suspects, repair by hand (SAM2 prompts included) -- whole image or crops, desktop or iPad -- and export the labels to keep. |
| F | `F_nuclear_classification` | Click examples, train, predict: every nucleus positive or negative, with a blind test. |
| G | `G_cell_segmentation` | Whole cells grown from their nuclei, reviewed, with protrusion dots. |
| **Analysis** | | |
| H | `H_morphology_analysis_v2` | Shape space, archetypes and each cell's tissue context. |
| I | `I_cytometry_analysis` | Gating on every nucleus and cell; populations light up in the tissue. |
| J | `J_comparative_analysis` | Reference against condition: a shape classifier and the statistics between samples. |

The manual: [docs/MORPHISTO_Manual.md](docs/MORPHISTO_Manual.md) (also on the
landing page's **Manual** button).

## Requirements

- Windows 10 or 11 (developed and tested there; the launcher is a `.bat`)
- an NVIDIA GPU with a CUDA 12 driver (Cellpose, deconvolution and SAM2 run on
  it; most steps also run on the CPU, slowly)
- [Miniconda](https://docs.conda.io/projects/miniconda/) or Anaconda
- 32 GB RAM or more for whole tissue volumes

## Install

```bat
git clone <this repository> MORPHISTO
cd MORPHISTO
conda env create -f environment.yml
```

Optional, for the SAM2 prompts of `E+_repair_labels` (micro-sam; a second
environment, started by E+ in the background -- it must be named `micro-sam2`
and sit next to the `morphisto` environment):

```bat
conda env create -f environment-micro-sam2.yml
```

## Start

Double-click `launchers\morphisto.bat` (or put a shortcut to it on the
desktop). It activates the `morphisto` environment and opens JupyterLab on the
landing page; set `MORPHISTO_ENV` to use an environment of another name, and
`CONDA_ROOT` when conda is not in `%USERPROFILE%\miniconda3` or `anaconda3`.

By hand:

```bat
conda activate morphisto
cd notebooks\morphisto
jupyter lab --LabApp.custom_css=True 00_MORPHISTO.ipynb
```

(`--LabApp.custom_css=True` with `landing\morphisto.css` copied to
`%USERPROFILE%\.jupyter\custom\custom.css` gives the notebooks' text, code and
results their colours; the launcher does both.)

## Where things go

- **Results** of a notebook go next to the data:
  `<data folder>/<notebook>/` (for example `<data folder>/E_nuclear_segmentation/`).
  Nothing is written into the image files.
- **Training material** is pooled in the repository's `results/` (not in git):
  the repaired crops (`results/repair_training_crops`), the fine-tuned Cellpose
  models and their training runs (`results/repair_model`).
- **Models**: the pretrained Cellpose-SAM and micro-sam models download on first
  use. Fine-tuned models are not in the repository; put one into
  `results/repair_model/models/` to use it (E picks the newest).
- **Settings** a panel saves (`Save as Defaults`) and the files a notebook
  remembers are written to `src/*_defaults.json` and `src/*_inputs.json` --
  per machine, not in git.

## The iPad

`E+_repair_labels` can send crops to an iPad: `ipad_repair/` is a web app
(Pyodide, Apple Pencil) that repairs them in the browser and writes them back
through a Google Drive folder. Setup: [ipad_repair/README.md](ipad_repair/README.md).

## Tests

```bat
conda activate morphisto
python -m pytest tests -q
```

Some tests open napari (Qt) and need a desktop session; GPU tests skip without
a GPU.

## Contributing

Notebooks are committed **without outputs** (they hold data paths and sample
names). Before committing a notebook you ran, clear its outputs, or install the
filter once: `pip install nbstripout` and `nbstripout --install` in the
repository.

## License

MIT -- see [LICENSE](LICENSE). Third-party tools it builds on keep their own
licenses (Cellpose, napari, micro-sam, PyTorch, ... -- installed from their
own packages, not included here).
