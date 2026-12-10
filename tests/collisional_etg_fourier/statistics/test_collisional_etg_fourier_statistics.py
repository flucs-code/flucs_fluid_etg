"""
Physical-time means of heat flux and free energy in steady ETG turbulence.
"""

import pathlib as pl
import shutil

import numpy as np
import numpy.testing as npt
import pytest
from flucs.postprocessing import FlucsPostProcessing
from flucs.testing import create_test_system
from flucs.utilities.log_handler import FlucsLogHandler
from netCDF4 import Dataset

RTOL = 0.12
ATOL = 0.001

################################################################################
# Helpers
################################################################################


def _sampling_window(output, duration):
    """
    Return the selection mask and selected elapsed times for either clock.
    """
    time = np.asarray(np.ma.filled(output["time"][:], np.nan))
    assert time.ndim == 1 and time.size >= 2
    assert np.all(np.isfinite(time))
    assert np.all(np.diff(time) > 0)
    elapsed_time = time - time[0]
    assert elapsed_time[-1] >= duration, (
        f"Output does not cover the complete {duration}-unit sampling period."
    )
    mask = (elapsed_time >= 0.0) & (elapsed_time <= duration)
    assert np.count_nonzero(mask) >= 2
    return mask, elapsed_time[mask]


################################################################################
# Tests
################################################################################


@pytest.mark.gpu
@pytest.mark.slow
def test_mean_heatflux_and_free_energy(tmp_path):
    """
    Reproduce physical-time means over the selected continuation samples.
    """
    reference_dir = pl.Path(__file__).parent / "adkins2023_baseline"

    # Copy the saturated initial state; reference files remain read-only.
    shutil.copy2(
        reference_dir / "restart.initial.nc",
        tmp_path / "restart.initial.nc",
    )

    with (
        (tmp_path / "output.log").open("x", encoding="utf-8") as log_file,
        FlucsLogHandler(log_file, keep_stdout=True),
    ):
        with create_test_system(reference_dir / "input.toml", tmp_path) as (
            flucs_input,
            solver,
            _,
        ):
            duration = flucs_input["time.tfinal"]
            solver.run()

    # Weight each run by its own saved time intervals within the chosen window.
    with (
        Dataset(tmp_path / "output.0d.nc") as actual,
        Dataset(reference_dir / "output.0d.nc") as expected,
    ):
        actual_output = actual.groups["0"]
        # Exclude earlier groups if the reference contains appended restarts.
        expected_output = expected.groups[max(expected.groups, key=int)]
        actual_mask, actual_time = _sampling_window(actual_output, duration)
        expected_mask, expected_time = _sampling_window(
            expected_output, duration
        )

        for diagnostic, name in (
            ("heatflux", "heatflux"),
            ("free_energy", "W"),
        ):
            # Treat missing samples as NaNs so the comparison fails.
            actual_values = np.ma.filled(
                actual_output.groups[diagnostic][name][:], np.nan
            )
            expected_values = np.ma.filled(
                expected_output.groups[diagnostic][name][:], np.nan
            )
            assert np.all(np.isfinite(actual_values[actual_mask]))
            assert np.all(np.isfinite(expected_values[expected_mask]))
            actual_mean = FlucsPostProcessing.avg(
                actual_values[actual_mask], actual_time
            )
            expected_mean = FlucsPostProcessing.avg(
                expected_values[expected_mask], expected_time
            )

            npt.assert_allclose(
                actual_mean,
                expected_mean,
                rtol=RTOL,
                atol=ATOL,
                equal_nan=False,
                err_msg=f"Mean {diagnostic}/{name}",
            )
