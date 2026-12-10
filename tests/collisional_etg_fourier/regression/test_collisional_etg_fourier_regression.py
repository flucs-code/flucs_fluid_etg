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
def test_restart_fields_and_diagnostics(tmp_path, precision, tolerance):
    """
    Reproduce the final fields and diagnostic histories of a short ETG run.
    """
    reference_dir = pl.Path(__file__).parent / "adkins2023_baseline" / precision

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

    # Diagnostic-specific tolerances
    eps = tolerance
    field_rtol = 20 * eps
    scalar_tol = 20 * eps

    # Keep the fixed timestep and final physical time exact.
    with (
        Dataset(tmp_path / "restart.nc") as actual,
        Dataset(reference_dir / "restart.final.nc") as expected,
    ):
        for name in ("current_time", "current_dt"):
            npt.assert_array_equal(
                np.ma.filled(actual[name][...], np.nan),
                np.ma.filled(expected[name][...], np.nan),
                err_msg=name,
            )

        # Compare each complex field separately, accumulating norms in double.
        # Missing values must propagate as NaNs rather than being ignored.
        actual_fields = np.array(
            np.ma.filled(actual["fields_real"][:], np.nan),
            dtype=np.complex128,
        )
        actual_fields += 1j * np.ma.filled(actual["fields_imag"][:], np.nan)
        expected_fields = np.array(
            np.ma.filled(expected["fields_real"][:], np.nan),
            dtype=np.complex128,
        )
        expected_fields += 1j * np.ma.filled(expected["fields_imag"][:], np.nan)

        assert actual_fields.shape == expected_fields.shape
        for field in range(len(expected_fields)):
            difference = actual_fields[field] - expected_fields[field]
            difference_norm = np.linalg.norm(difference.ravel())
            reference_norm = np.linalg.norm(expected_fields[field].ravel())
            relative_error = difference_norm / reference_norm
            assert relative_error < field_rtol, (
                f"Field {field}: relative L2 error {relative_error:.3e} "
                f"exceeds {field_rtol:.3e}"
            )

    # Scale finite-difference roundoff by the corresponding invariant.
    time_derivatives = {
        "dWdt": "free_energy/W",
    }
    with Dataset(reference_dir / "output.0d.nc") as expected:
        time_derivative_scales = {
            rate: np.max(
                np.abs(np.ma.filled(expected.groups["0"][path][:], np.nan))
            )
            for rate, path in time_derivatives.items()
        }

    # Compare every saved heat-flux and free-energy quantity at matching times.
    with (
        Dataset(tmp_path / "output.0d.nc") as actual,
        Dataset(reference_dir / "output.0d.nc") as expected,
    ):
        # Get generated and expected output
        actual_output = actual.groups["0"]
        expected_output = expected.groups["0"]

        # Check that the time and timestep arrays are the same
        for name in ("time", "dt"):
            npt.assert_array_equal(
                np.ma.filled(actual_output[name][:], np.nan),
                np.ma.filled(expected_output[name][:], np.nan),
                err_msg=name,
            )

        dt = np.min(expected_output["dt"][:])
        for diagnostic in ("heatflux", "free_energy"):
            actual_diag = actual_output.groups[diagnostic]
            expected_diag = expected_output.groups[diagnostic]
            for name in expected_diag.variables:
                # Get values
                variable = expected_diag[name]
                expected_values = np.ma.filled(variable[:], np.nan)

                # Define absolute tolerances
                diagnostic_atol = scalar_tol * np.max(np.abs(expected_values))
                rate = variable.name.removesuffix("_error")
                if rate in time_derivative_scales:
                    # Finite differences amplify invariant roundoff by 1/dt.
                    diagnostic_atol = (
                        scalar_tol * time_derivative_scales[rate] / dt
                    )

                # Check that the values match within tolerances
                npt.assert_allclose(
                    np.ma.filled(actual_diag[name][:], np.nan),
                    expected_values,
                    rtol=scalar_tol,
                    atol=diagnostic_atol,
                    equal_nan=False,
                    err_msg=f"{diagnostic}/{name}",
                )

    # Include the step count and CFL recorded by the text output.
    actual_time = np.loadtxt(tmp_path / "output.time.txt", skiprows=1)
    expected_time = np.loadtxt(reference_dir / "output.time.txt", skiprows=1)
    npt.assert_array_equal(actual_time[:, :3], expected_time[:, :3])
