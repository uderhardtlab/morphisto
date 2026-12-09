"""Standard notebook initialization for the MORPHISTO pipeline.

Call ``init(step)`` as the first cell in every notebook::

    from morphisto_init import init
    init('F')  # sets up sys.path, theme, warnings, displays header
"""

import os
import sys
import warnings
import logging
from pathlib import Path


_NOTEBOOK_NAMES = {
    'A': 'A_alignment',
    'B': 'B_spectral_unmixing',
    'C': 'C_deconvolution',
    'D': 'D_image_restoration',
    'E': 'E_nuclear_segmentation',
    'F': 'F_nuclear_classification',
    'G': 'G_cell_segmentation',
    'H': 'H_morphology_analysis',
    'I': 'I_cytometry_analysis',
    'J': 'J_comparative_analysis',
}


def init(step: str = '', title: str = None, theme: str = 'light',
         quiet: bool = True, header: bool = True, notebook: str = None):
    """Initialize a MORPHISTO pipeline notebook.

    Parameters
    ----------
    step : str
        Pipeline step letter (A-J). Shown in the status bar.
    title : str or None
        A title above the bar, for notebooks without a title banner (the
        pipeline notebooks have one in their first cell).
    theme : str
        'light' or 'dark'.
    quiet : bool
        Suppress informational messages emitted during setup (default: only
        the workspace and results lines are printed).
    header : bool
        Show the pipeline step bar (A ... J) and the notebook lock.
    notebook : str or None
        The notebook's name (results folder ``<data folder>/<notebook>/``)
        when it is not the step's own, e.g. ``D_image_restoration``.
    """
    # Ensure src/ is on the path
    src_path = Path(__file__).parent
    if str(src_path) not in sys.path:
        sys.path.insert(0, str(src_path))

    # Also add parent (project root) for imports like 'ibex_aligner'
    project_root = src_path.parent
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    # Suppress common warnings
    warnings.filterwarnings('ignore', message='A NumPy version')
    warnings.filterwarnings('ignore', category=UserWarning, module='matplotlib')
    warnings.filterwarnings('ignore', category=FutureWarning)
    logging.getLogger('matplotlib.font_manager').setLevel(logging.ERROR)
    logging.getLogger('vispy').setLevel(logging.ERROR)
    logging.getLogger('napari').setLevel(logging.WARNING)

    # Suppress Qt C++ warnings (DirectWrite font noise) by redirecting stderr briefly
    os.environ['QT_LOGGING_RULES'] = '*.warning=false'

    # CuPy: put the env's bin folder on PATH so NVRTC finds its builtins DLL
    # (kernels launched by an IDE are not conda-activated)
    import cuda_env
    cuda_env.prepare_cuda_dlls()

    # napari: the kernel waits in Qt's event loop between cells and can miss
    # the wake-up for the next cell -- a timer checks for waiting requests
    import kernel_wakeup
    kernel_wakeup.install()

    # Set plot theme
    import plot_style
    plot_style.set_theme(theme, verbose=not quiet)

    # Set up workspace output directory for this notebook
    import builtins
    if step:
        import workspace
        nb_name = notebook or _NOTEBOOK_NAMES.get(step, f"{step}_notebook")
        output_dir = workspace.setup_notebook(nb_name)
        builtins.MORPHISTO_NOTEBOOK_OUTPUT = str(output_dir)

        # Initialise the audit recorder + install function-level hooks
        # (only if workspace is set; otherwise it's deferred to the first
        # set_working_directory call -- see workspace.py)
        if output_dir is not None:
            try:
                from morphisto_audit import Audit
                audit = Audit.create(nb_name, output_dir)
                audit.install_hooks()
            except Exception as e:
                logging.getLogger(__name__).warning(
                    "Audit initialisation failed: %s", e)

    # Display pipeline header (step bar + notebook lock)
    if step and header:
        import morphisto_widgets as mw
        mw.notebook_header(step, title, notebook=nb_name)
