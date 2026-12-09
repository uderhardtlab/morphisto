"""nuclei_segmentation.cellpose_output: Cellpose's progress log reaches the
running cell's output whatever state the 'cellpose' logger was left in."""
import io
import logging
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import nuclei_segmentation as ns  # noqa: E402


@pytest.fixture
def cellpose_log():
    """The 'cellpose' logger, restored afterwards (the test's output: capsys)."""
    log = logging.getLogger('cellpose')
    saved = (list(log.handlers), log.level, log.propagate)
    yield log
    log.handlers[:] = saved[0]
    log.setLevel(saved[1])
    log.propagate = saved[2]


def test_progress_reaches_stdout_when_setup_failed(cellpose_log, capsys):
    log = cellpose_log
    log.handlers[:] = [logging.NullHandler(), logging.StreamHandler(io.StringIO())]
    log.setLevel(logging.NOTSET)
    ns.cellpose_output()
    logging.getLogger('cellpose.core').info('running YX: 24 planes')
    assert 'running YX: 24 planes' in capsys.readouterr().out


def test_no_second_handler(cellpose_log, capsys):
    log = cellpose_log
    log.handlers[:] = []
    ns.cellpose_output()
    ns.cellpose_output()
    logging.getLogger('cellpose.models').info('once')
    assert capsys.readouterr().out.count('once') == 1


def test_keeps_a_file_handler_and_a_chosen_level(cellpose_log, capsys, tmp_path):
    log = cellpose_log
    file_handler = logging.FileHandler(tmp_path / 'run.log')
    log.handlers[:] = [file_handler]
    log.setLevel(logging.WARNING)                 # a quiet grid search
    try:
        ns.cellpose_output()
        assert file_handler in log.handlers
        assert log.level == logging.WARNING
        logging.getLogger('cellpose.core').info('hidden')
        assert 'hidden' not in capsys.readouterr().out
    finally:
        file_handler.close()
