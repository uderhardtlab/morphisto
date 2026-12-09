"""
IBEX Aligner -- Command Line Interface
======================================

Usage examples:

  # Basic: align 2 rounds, auto-detect nuclear channel, B-spline deformable
  python cli.py align round1.ims round2.ims round3.ims --output ./aligned

  # Fast mode: rigid + affine only (no deformable)
  python cli.py align round1.ims round2.ims --method rigid --output ./aligned

  # Highest quality: SyN deformable, full GPU preprocessing
  python cli.py align round1.ims round2.ims \
      --deformable syn --nuclear-channel 0 --napari-qc

  # Inspect IMS file metadata
  python cli.py inspect round1.ims
"""

import logging
import sys
from pathlib import Path

try:
    import click
except ImportError:
    print("Click not installed. Run: pip install click")
    sys.exit(1)

from ibex_aligner.pipeline import IBEXAligner, PipelineConfig


@click.group()
@click.option("--verbose", "-v", is_flag=True, help="Enable debug logging.")
def main(verbose):
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )


@main.command()
@click.argument("reference", type=click.Path(exists=True))
@click.argument(
    "moving", type=click.Path(exists=True), nargs=-1, required=True
)
@click.option(
    "--output", "-o", default="./ibex_aligned", show_default=True,
    help="Output directory for registered volumes.",
)
@click.option(
    "--method",
    type=click.Choice(["rigid", "affine", "deformable"]),
    default="deformable", show_default=True,
    help=(
        "Registration method: rigid=coarse only, affine=rigid+affine, "
        "deformable=full pipeline."
    ),
)
@click.option(
    "--deformable",
    type=click.Choice(["demons", "bspline", "syn"]),
    default="bspline", show_default=True,
    help="Deformable registration backend.",
)
@click.option(
    "--nuclear-channel", "-n", type=int, default=None,
    help="Nuclear channel index (0-based). Auto-detected if not set.",
)
@click.option(
    "--no-cpd", is_flag=True,
    help="Skip CPD centroid alignment (use phase correlation only for coarse).",
)
@click.option(
    "--bspline-spacing", type=float, default=50.0, show_default=True,
    help="B-spline control point spacing in um.",
)
@click.option(
    "--affine-metric",
    type=click.Choice([
        "MattesMutualInformation", "MeanSquares", "Correlation",
    ]),
    default="MattesMutualInformation", show_default=True,
)
@click.option(
    "--affine-iterations", type=int, default=200, show_default=True,
)
@click.option(
    "--output-format",
    type=click.Choice(["tif", "npy"]),
    default="tif", show_default=True,
)
@click.option(
    "--save-fields/--no-save-fields", default=True, show_default=True,
    help="Save displacement fields to disk.",
)
@click.option(
    "--napari-qc", is_flag=True,
    help="Open napari after alignment for QC.",
)
def align(
    reference, moving, output, method, deformable, nuclear_channel,
    no_cpd, bspline_spacing, affine_metric, affine_iterations,
    output_format, save_fields, napari_qc,
):
    """
    Align 3D IBEX staining rounds to a REFERENCE .IMS file.

    REFERENCE is the fixed round (e.g. round1.ims).
    MOVING are one or more moving rounds to align (e.g. round2.ims round3.ims).
    """
    config = PipelineConfig(
        # Stages
        use_coarse=True,
        use_affine=(method in ("affine", "deformable")),
        use_deformable=(method == "deformable"),
        # Coarse
        coarse_use_cpd=not no_cpd,
        # Affine
        affine_metric=affine_metric,
        affine_n_iterations=affine_iterations,
        # Deformable
        deformable_method=deformable,
        bspline_control_point_spacing_um=bspline_spacing,
        # I/O
        nuclear_channel_index=nuclear_channel,
        output_dir=output,
        output_format=output_format,
        save_displacement_fields=save_fields,
        # QC
        launch_napari_qc=napari_qc,
    )

    aligner = IBEXAligner(
        reference_ims=reference,
        moving_ims=list(moving),
        config=config,
    )

    results = aligner.run()

    click.echo(f"\nDone! Registered volumes saved to: {output}")
    for r in results:
        total = sum(r.timing.values())
        click.echo(
            f"  Round {r.round_index}: {total:.1f}s total | "
            + " | ".join(f"{k}={v:.1f}s" for k, v in r.timing.items())
        )


@main.command()
@click.argument("ims_file", type=click.Path(exists=True))
def inspect(ims_file):
    """Print metadata from an IMS file (channels, voxel size, resolution levels)."""
    from ibex_aligner.io.ims_reader import IMSReader

    with IMSReader(ims_file) as reader:
        md = reader.metadata
        click.echo(f"\n{'='*50}")
        click.echo(f"File: {Path(ims_file).name}")
        click.echo(f"{'='*50}")
        click.echo(f"  Full resolution shape:  {md.shape_level0}  (Z, Y, X)")
        click.echo(
            f"  Voxel size:             Z={md.voxel_size.z:.4f}  "
            f"Y={md.voxel_size.y:.4f}  X={md.voxel_size.x:.4f}  um"
        )
        click.echo(f"  Channels ({md.n_channels}):")
        for i, (name, color) in enumerate(
            zip(md.channel_names, md.channel_colors)
        ):
            click.echo(f"    [{i}] {name:20s}  color={color}")
        click.echo(f"  Timepoints:             {md.n_timepoints}")
        click.echo(f"  Pyramid levels:         {md.n_resolution_levels}")
        for level in range(md.n_resolution_levels):
            shape = reader.shape_at_level(level)
            vs = md.voxel_size.at_level(level)
            click.echo(
                f"    Level {level}: {str(shape):30s}  "
                f"voxel={vs.z:.3f}x{vs.y:.3f}x{vs.x:.3f}um"
            )
        click.echo()


@main.command()
def check_deps():
    """Check which dependencies are installed and available."""
    deps = {
        "h5py": "IMS file reading (required)",
        "numpy": "Core array operations (required)",
        "scipy": "Registration utilities (required)",
        "SimpleITK": "Affine + Demons registration (recommended)",
        "cupy": "GPU acceleration (recommended)",
        "cucim": "GPU image processing (optional)",
        "pycpd": "Coherent Point Drift centroid alignment (recommended)",
        "dipy": "SyN diffeomorphic registration (optional)",
        "tifffile": "TIF output (recommended)",
        "skimage": "CLAHE + local maxima (recommended)",
        "napari": "QC visualization (optional)",
        "click": "CLI interface (required)",
    }

    click.echo("\nDependency check:")
    click.echo("-" * 50)
    for pkg, desc in deps.items():
        try:
            mod = __import__(pkg)
            ver = getattr(mod, "__version__", "?")
            click.echo(f"  + {pkg:<15} {ver:<12}  {desc}")
        except ImportError:
            status = (
                "MISSING (required)" if "required" in desc
                else "not installed"
            )
            click.echo(f"  - {pkg:<15} {'':12}  {desc} -- {status}")
    click.echo()


if __name__ == "__main__":
    main()
