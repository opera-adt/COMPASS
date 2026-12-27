import sys
from pathlib import Path

import pytest

from compass import s1_geocode_stack


def test_geocode_slc_run(geocode_slc_params, tmpdir):
    """
    Run s1_geocode_slc to ensure it does not crash

    Parameters
    ----------
    geocode_slc_params: SimpleNamespace
        SimpleNamespace containing geocode SLC unit test parameters
    """
    data_dir = Path(geocode_slc_params.gslc_cfg_path).parent

    with tmpdir.as_cwd():
        s1_geocode_stack.run(
            slc_dir=data_dir,
            dem_file=data_dir / "test_dem.tiff",
            orbit_dir=data_dir / "orbits",
            burst_db_file=data_dir / "test_burst_map.sqlite3",
        )


@pytest.mark.parametrize("options, expected", [
    ([], "co-pol"),
    (["-p", "co-pol"], "co-pol"),
    (["--pol", "cross-pol"], "cross-pol"),
    (["-p", "dual-pol"], "dual-pol"),
])
def test_stack_polarization(monkeypatch, options, expected):
    """The runconfig schema expects a single polarization mode."""
    argv = ["s1_geocode_stack.py", "-s", "slc", "-d", "dem.tif", *options]
    monkeypatch.setattr(sys, "argv", argv)
    assert s1_geocode_stack.create_parser().pol == expected


@pytest.mark.parametrize("values", [["co-pol", "cross-pol"], ["invalid"]])
def test_stack_rejects_invalid_polarization(monkeypatch, values):
    """Reject invalid or multiple modes before generating runconfigs."""
    argv = ["s1_geocode_stack.py", "-s", "slc", "-d", "dem.tif", "-p", *values]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as exc:
        s1_geocode_stack.create_parser()
    assert exc.value.code == 2
