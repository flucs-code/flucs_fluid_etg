"""
Short ETG evolution from saved single- and double-precision restarts.
"""

import pathlib as pl
import shutil

import numpy as np
import numpy.testing as npt
import pytest
from flucs.testing import create_test_system
from flucs.utilities.log_handler import FlucsLogHandler
from netCDF4 import Dataset

################################################################################
# Tests
################################################################################


@pytest.mark.gpu
@pytest.mark.parametrize("precision", ("single", "double"))
def test_restart_fields_and_diagnostics(tmp_path, precision, tolerances):
    """
    Reproduce the final fields and diagnostic histories of a short ETG run.
    """
    reference_dir = pl.Path(__file__).parent / precision

    # Copy the initial restart; reference files remain read-only.
    shutil.copy2(
        reference_dir / "restart.initial.nc",
        tmp_path / "restart.initial.nc",
    )

    # Use the saved input over a time interval of 1.0
    # Diagnostics are enabled at every step, including the initial state.
    with (
        (tmp_path / "output.log").open("x", encoding="utf-8") as log_file,
        FlucsLogHandler(log_file, keep_stdout=True),
    ):
        with create_test_system(reference_dir / "input.toml", tmp_path) as (
            _,
            solver,
            _,
        ):
            solver.run()

    # Unpack tolerances
    rtol, atol = tolerances

    # Keep the fixed timestep and final physical time exact.
    with (
        Dataset(tmp_path / "restart.nc") as actual,
        Dataset(reference_dir / "restart.final.nc") as expected,
    ):
        for name in ("current_time", "current_dt"):
            npt.assert_array_equal(
                actual[name][...],
                expected[name][...],
                err_msg=name,
            )

        # Compare each complex field separately, accumulating norms in double.
        actual_fields = np.array(actual["fields_real"][:], dtype=np.complex128)
        actual_fields += 1j * actual["fields_imag"][:]
        expected_fields = np.array(
            expected["fields_real"][:], dtype=np.complex128
        )
        expected_fields += 1j * expected["fields_imag"][:]

        assert actual_fields.shape == expected_fields.shape
        for field in range(len(expected_fields)):
            difference = actual_fields[field] - expected_fields[field]
            difference_norm = np.linalg.norm(difference.ravel())
            reference_norm = np.linalg.norm(expected_fields[field].ravel())
            relative_error = difference_norm / reference_norm
            assert relative_error < rtol, (
                f"Field {field}: relative L2 error {relative_error:.3e} "
                f"exceeds {rtol:.3e}"
            )

    # Compare every saved heat-flux and free-energy quantity at matching times.
    with (
        Dataset(tmp_path / "output.0d.nc") as actual,
        Dataset(reference_dir / "output.0d.nc") as expected,
    ):
        actual_output = actual.groups["0"]
        expected_output = expected.groups["0"]

        for name in ("time", "dt"):
            npt.assert_array_equal(
                actual_output[name][:],
                expected_output[name][:],
                err_msg=name,
            )

        for diagnostic in ("heatflux", "free_energy"):
            actual_diag = actual_output.groups[diagnostic]
            expected_diag = expected_output.groups[diagnostic]
            for name in expected_diag.variables:
                # Time differences in W amplify roundoff by a factor of 1/dt.
                diagnostic_atol = atol
                if name in ("dWdt", "dWdt_error"):
                    diagnostic_atol /= np.min(expected_output["dt"][:])

                npt.assert_allclose(
                    actual_diag[name][:],
                    expected_diag[name][:],
                    rtol=rtol,
                    atol=diagnostic_atol,
                    equal_nan=False,
                    err_msg=f"{diagnostic}/{name}",
                )

    # Include the step count and CFL recorded by the text output.
    actual_time = np.loadtxt(tmp_path / "output.time.txt", skiprows=1)
    expected_time = np.loadtxt(reference_dir / "output.time.txt", skiprows=1)
    npt.assert_array_equal(actual_time[:, :3], expected_time[:, :3])
