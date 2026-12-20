"""Instrumental response: computation from a reference star, storage and application.

Principle: response(λ) = measured star spectrum / known reference spectrum (MILES, CALSPEC…),
the reference first being smoothed to the instrument's resolution. The ratio is fitted with a
low-degree polynomial (ignoring the Balmer lines and the telluric bands) so that the response
is smooth and injects no line of the reference star into the other spectra.
Each extracted spectrum is then divided by this response.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import gaussian_filter1d

from spectrum_io import FITS_EXTENSIONS, TEXT_EXTENSIONS, read_spectrum, write_spectrum

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

BALMER_LINES_A = (3835.4, 3889.1, 3970.1, 4101.7, 4340.5, 4861.3, 6562.8)
# Telluric bands (O2 B, H2O, O2 A), excluded from the fit: (λ min, λ max) in Å.
TELLURIC_BANDS_A = ((6860.0, 6930.0), (7160.0, 7340.0), (7590.0, 7700.0))
MIN_RESPONSE_FRACTION = 0.05  # below this, the response is deemed unusable (unstable division)
# The DAT we write comes first; the other formats are accepted if they exist.
RESPONSE_EXTENSIONS = TEXT_EXTENSIONS + FITS_EXTENSIONS

Response = tuple[NDArray[np.float64], NDArray[np.float64]]


@dataclass(frozen=True)
class ResponseFit:
    """Computed response and fit quality indicators."""

    wavelengths: NDArray[np.float64]
    response: NDArray[np.float64]  # normalized to a median of 1
    points_used: int
    rms_percent: float  # scatter of the measured/reference ratio around the polynomial


def smooth_reference(
    wavelengths: NDArray[np.float64], flux: NDArray[np.float64], fwhm_angstrom: float
) -> NDArray[np.float64]:
    """Degrade the reference to the instrument's resolution (Gaussian of given full width at half maximum).

    Zero or negative values (areas without data) are ignored; the output is 0 there.
    """
    step = float(np.median(np.diff(wavelengths)))
    valid = flux > 0
    sigma_px = fwhm_angstrom / 2.3548 / step
    if sigma_px < 0.3:
        return np.where(valid, flux, 0.0)
    weight = gaussian_filter1d(valid.astype(np.float64), sigma_px, mode="constant")
    smooth = gaussian_filter1d(np.where(valid, flux, 0.0), sigma_px, mode="constant")
    return np.where(weight > 0.5, smooth / np.maximum(weight, 1e-12), 0.0)


def _excluded(wavelengths: NDArray[np.float64], line_half_width: float) -> NDArray[np.bool_]:
    """Wavelengths to ignore: Balmer lines (± half-width) and telluric bands."""
    excluded = np.zeros(wavelengths.shape, dtype=bool)
    for line in BALMER_LINES_A:
        excluded |= np.abs(wavelengths - line) <= line_half_width
    for low, high in TELLURIC_BANDS_A:
        excluded |= (wavelengths >= low) & (wavelengths <= high)
    return excluded


def _longest_run(mask: NDArray[np.bool_]) -> slice:
    """Longest run of consecutive true values."""
    best = (0, 0)
    start = None
    for index, value in enumerate(np.append(mask, False)):
        if value and start is None:
            start = index
        elif not value and start is not None:
            if index - start > best[1] - best[0]:
                best = (start, index)
            start = None
    return slice(*best)


def compute_response(
    measured_wavelengths: NDArray[np.float64],
    measured_flux: NDArray[np.float64],
    reference_wavelengths: NDArray[np.float64],
    reference_flux: NDArray[np.float64],
    *,
    degree: int,
    smooth_px: float,
    line_half_width: float,
    lambda_min: float,
    lambda_max: float,
) -> ResponseFit:
    """Compute the instrumental response (measured flux / reference) fitted with a polynomial.

    Args:
        measured_wavelengths: Wavelengths (Å) of the spectrum extracted from the reference star.
        measured_flux: Flux of that spectrum (uncorrected).
        reference_wavelengths: Wavelengths (Å) of the known reference spectrum.
        reference_flux: Reference flux.
        degree: Polynomial degree.
        smooth_px: Instrument resolution in pixels of the measured spectrum (full width at half
            maximum of the Gaussian applied to the reference).
        line_half_width: Half-width (Å) masked around each Balmer line.
        lambda_min: Start of the useful window (Å).
        lambda_max: End of the useful window (Å).

    Raises:
        ValueError: If the overlap of the two spectra is insufficient for the fit.
    """
    wl = np.asarray(measured_wavelengths, dtype=np.float64)
    flux = np.asarray(measured_flux, dtype=np.float64)
    window = (wl >= lambda_min) & (wl <= lambda_max) & np.isfinite(flux) & (flux > 0)
    if window.sum() < degree + 5:
        raise ValueError("Measured spectrum too short (or empty) within the wavelength window.")

    dispersion = float(np.median(np.abs(np.diff(wl[window]))))
    fwhm = smooth_px * dispersion
    logger.info(
        "Response: dispersion %.2f Å/px, reference smoothed to %.1f px = %.1f Å (FWHM), degree %d, "
        "mask ±%.0f Å around the Balmer lines",
        dispersion, smooth_px, fwhm, degree, line_half_width,
    )
    smooth_ref = smooth_reference(
        np.asarray(reference_wavelengths, dtype=np.float64),
        np.asarray(reference_flux, dtype=np.float64),
        fwhm,
    )
    ref_on_grid = np.interp(wl, reference_wavelengths, smooth_ref, left=0.0, right=0.0)
    ref_ok = ref_on_grid > 1e-3 * ref_on_grid.max()

    good = window & ref_ok & ~_excluded(wl, line_half_width)
    if good.sum() < degree + 5:
        raise ValueError(
            f"Insufficient overlap with the reference ({int(good.sum())} usable points, "
            f"{degree + 5} needed)."
        )
    ratio = flux[good] / ref_on_grid[good]
    poly = np.polynomial.Polynomial.fit(wl[good], ratio, degree)
    rms = float(np.std(ratio / poly(wl[good]) - 1.0) * 100.0)

    covered = window & ref_ok
    low, high = wl[good].min(), wl[good].max()
    inside = covered & (wl >= low) & (wl <= high)
    out_wl, response = wl[inside], poly(wl[inside])
    usable = response > MIN_RESPONSE_FRACTION * response.max()
    run = _longest_run(usable)
    out_wl, response = out_wl[run], response[run]
    if out_wl.size < 10:
        raise ValueError("The fitted response is negative or zero almost everywhere: lower the degree.")
    if run.stop - run.start < usable.size:
        logger.warning(
            "Response truncated to %.0f–%.0f Å (beyond that, it falls below %d %% of its maximum)",
            out_wl[0], out_wl[-1], int(MIN_RESPONSE_FRACTION * 100),
        )
    response = response / np.median(response)
    logger.info(
        "Response computed: %d fit points, λ %.0f–%.0f Å, scatter of the ratio "
        "around the polynomial %.1f %%",
        int(good.sum()), out_wl[0], out_wl[-1], rms,
    )
    if rms > 10:
        logger.warning(
            "The measured/reference ratio deviates by %.0f %% from the polynomial: reference star "
            "poorly chosen, misidentified, or degree too low?", rms,
        )
    return ResponseFit(out_wl, response, int(good.sum()), rms)


def save_response(directory: Path, name: str, fit: ResponseFit) -> Path:
    """Save the response to ``<directory>/<name>.dat`` (two columns: λ in Å, response)."""
    path = directory / f"{name}.dat"
    write_spectrum(
        path, fit.wavelengths, fit.response,
        comment=f"QuickSpec master_response (measured flux / reference, median = 1)\n"
        f"fit points: {fit.points_used}; scatter around the polynomial: {fit.rms_percent:.1f} %",
    )
    return path


def load_response(directory: Path, name: str) -> Response | None:
    """Load the response ``name`` (with or without extension); ``None`` if missing or unreadable."""
    candidates = [directory / name] + [directory / f"{name}{ext}" for ext in RESPONSE_EXTENSIONS]
    path = next((c for c in candidates if c.suffix.lower() in RESPONSE_EXTENSIONS and c.is_file()), None)
    if path is None:
        logger.info("No instrumental response (%s missing from %s): spectrum not corrected", name, directory)
        return None
    try:
        wavelengths, response = read_spectrum(path)
    except ValueError as exc:
        logger.warning("Unreadable instrumental response (%s): %s", path.name, exc)
        return None
    if not np.all(response > 0):
        logger.warning("Invalid instrumental response %s (values ≤ 0): ignored", path.name)
        return None
    return wavelengths, response


def apply_response(
    wavelengths: NDArray[np.float64], flux: NDArray[np.float64], response: Response
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Divide the flux by the response; points outside the response's range are removed."""
    response_wl, response_values = response
    inside = (wavelengths >= response_wl[0]) & (wavelengths <= response_wl[-1])
    if not inside.any():
        raise ValueError("No spectrum wavelength within the instrumental response range.")
    dropped = int((~inside).sum())
    if dropped:
        logger.warning(
            "%d point(s) outside the response range (%.0f–%.0f Å) removed from the spectrum",
            dropped, response_wl[0], response_wl[-1],
        )
    values = np.interp(wavelengths[inside], response_wl, response_values)
    logger.info("Spectrum divided by the instrumental response (%d points)", int(inside.sum()))
    return wavelengths[inside], flux[inside] / values
