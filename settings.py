"""QuickSpec SA100 user parameters and their persistence (no Flet dependency)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import logging
import math
from pathlib import Path

from plotting import VALID_LINE_TYPES

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


@dataclass(frozen=True)
class ParamSpec:
    """Description of a parameter: used to build the form and to validate inputs."""

    name: str  # AppParameters field
    label: str  # form label
    kind: type  # int, float or str
    widget: str  # name of the control's attribute in the application
    error_name: str  # name used in error messages
    section: str = ""  # title shown above the field when the section changes
    strip: bool = True  # strip whitespace around a text input


# To add a parameter: a field in AppParameters + a line here (+ its rule in __post_init__).
PARAM_SPECS: tuple[ParamSpec, ...] = (
    ParamSpec("star_analyser", "Star Analyser", int, "star_analyser_radio", "Star Analyser",
              section="Grating and optics"),
    ParamSpec("focal_mm", "Focal (mm)", int, "focal_field", "Focal"),
    ParamSpec("pixel_size_um", "Pixel_size native sensor (µm)", float, "pixel_size_field", "Pixel_size"),
    ParamSpec("lambda_min", "lambda_min (Å)", int, "lambda_min_field", "lambda_min",
              section="Wavelength window"),
    ParamSpec("lambda_max", "lambda_max (Å)", int, "lambda_max_field", "lambda_max"),
    ParamSpec("centroid_radius", "Zero-order refinement: radius (px, 0 = disabled)", int,
              "centroid_radius_field", "centroid_radius", section="Spectrum extraction"),
    ParamSpec("spectrum_height", "Spectrum band thickness (px)", int,
              "spectrum_height_field", "spectrum_height"),
    ParamSpec("sky_height", "Sky background band thickness (px)", int,
              "sky_height_field", "sky_height"),
    ParamSpec("calibration_dir", "Masters directory (empty = image folder)", str,
              "calibration_dir_field", "Masters directory",
              section="Corrections offset / dark / flat"),
    ParamSpec("offset_name", "Master offset (name, without extension)", str,
              "offset_name_field", "Master offset"),
    ParamSpec("dark_name", "Master dark (name, without extension)", str,
              "dark_name_field", "Master dark"),
    ParamSpec("flat_name", "Master flat (name, without extension)", str,
              "flat_name_field", "Master flat"),
    ParamSpec("response_name", "Instrumental response (name, without extension; empty = disabled)", str,
              "response_name_field", "Instrumental response", section="Instrumental response"),
    ParamSpec("response_degree", "Fit polynomial degree", int,
              "response_degree_field", "Polynomial degree"),
    ParamSpec("response_smooth_px", "Instrument resolution (px, to smooth the reference)", float,
              "response_smooth_px_field", "Instrument resolution"),
    ParamSpec("response_line_mask", "Half-width masked around the Balmer lines (Å)", int,
              "response_line_mask_field", "Line half-width"),
    ParamSpec("line_size", "line_size", int, "line_size_field", "line_size",
              section="Spectrum display"),
    ParamSpec("line_type", "line_type (ls=...)", str, "line_type_field", "line_type", strip=False),
)

# Parameters whose change requires reloading the images (corrections applied at load time).
CALIBRATION_FIELDS = ("calibration_dir", "offset_name", "dark_name", "flat_name")


def _has_type(value: object, kind: type) -> bool:
    """True if ``value`` has the expected type (a boolean is never a number)."""
    if isinstance(value, bool):
        return False
    if kind is float:
        return isinstance(value, (int, float))
    return isinstance(value, kind)


@dataclass(frozen=True)
class AppParameters:
    """Optical, wavelength and display parameters, validated on creation."""

    star_analyser: int = 200
    focal_mm: int = 50
    pixel_size_um: float = 6.54  # Canon 6D
    lambda_min: int = 3500
    lambda_max: int = 7500
    line_size: int = 1
    line_type: str = "-"
    centroid_radius: int = 8
    spectrum_height: int = 10
    sky_height: int = 20
    calibration_dir: str = ""
    offset_name: str = "master_offset"
    dark_name: str = "master_dark"
    flat_name: str = "master_flat"
    response_name: str = "master_response"
    response_degree: int = 6
    response_smooth_px: float = 3.0
    response_line_mask: int = 60

    def __post_init__(self) -> None:
        """Reject invalid types and values."""
        for spec in PARAM_SPECS:
            if not _has_type(getattr(self, spec.name), spec.kind):
                kind = {int: "an integer", float: "a number", str: "text"}[spec.kind]
                raise ValueError(f"{spec.error_name} must be {kind}.")
        if self.star_analyser not in (100, 200):
            raise ValueError("Star Analyser must be 100 or 200 lines/mm.")
        if self.focal_mm <= 0:
            raise ValueError("Focal must be an integer greater than zero.")
        if not math.isfinite(self.pixel_size_um) or self.pixel_size_um <= 0:
            raise ValueError("Pixel_size must be a finite number greater than zero.")
        if self.lambda_min <= 0 or self.lambda_max <= 0:
            raise ValueError("lambda_min and lambda_max must be greater than zero.")
        if self.lambda_max <= self.lambda_min:
            raise ValueError("lambda_max must be greater than lambda_min.")
        if self.line_size <= 0:
            raise ValueError("line_size must be an integer greater than zero.")
        if self.centroid_radius < 0:
            raise ValueError("centroid_radius must be an integer greater than or equal to zero.")
        if self.spectrum_height <= 0 or self.sky_height <= 0:
            raise ValueError("spectrum_height and sky_height must be integers greater than zero.")
        if not 1 <= self.response_degree <= 12:
            raise ValueError("Polynomial degree must be an integer between 1 and 12.")
        if not math.isfinite(self.response_smooth_px) or self.response_smooth_px < 0:
            raise ValueError("Instrument resolution must be a finite number, zero or greater.")
        if self.response_line_mask < 0:
            raise ValueError("Line half-width must be an integer, zero or greater.")
        if self.line_type not in VALID_LINE_TYPES:
            raise ValueError("line_type must be a supported Matplotlib line style.")

    @classmethod
    def from_mapping(cls, values: object) -> AppParameters:
        """Create the parameters from decoded JSON; missing keys take their default.

        Raises:
            ValueError: If ``values`` is not a JSON object or contains an invalid value.
        """
        if not isinstance(values, dict):
            raise ValueError("The saved parameters must be a JSON object.")
        defaults = cls()
        kwargs = {}
        for spec in PARAM_SPECS:
            if spec.name not in values:
                logger.info("Parameter '%s' missing from file: default value", spec.name)
                kwargs[spec.name] = getattr(defaults, spec.name)
            elif _has_type(values[spec.name], spec.kind):
                kwargs[spec.name] = values[spec.name]
            else:
                raise ValueError(f"Saved {spec.name} has an invalid JSON type.")
        return cls(**kwargs)

    @classmethod
    def from_form(cls, raw: dict[str, str]) -> AppParameters:
        """Create the parameters from the texts entered in the form.

        Raises:
            ValueError: If a field is empty, malformed or out of range.
        """
        kwargs = {}
        for spec in PARAM_SPECS:
            text = raw.get(spec.name) or ""
            if spec.strip:
                text = text.strip()
            try:
                kwargs[spec.name] = spec.kind(text)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"{spec.error_name}: invalid value '{text}'") from exc
        return cls(**kwargs)


def load_parameters(path: Path) -> tuple[AppParameters, str | None]:
    """Load the saved parameters.

    Returns:
        The parameters (defaults if the file is missing or invalid) and an
        error message for the user, or ``None``.
    """
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        logger.info("No parameters file (%s): default values", path)
        return AppParameters(), None
    except (OSError, json.JSONDecodeError) as exc:
        logger.exception("Cannot read parameters: %s", path)
        return AppParameters(), f"Cannot read the saved parameters: {exc}"
    try:
        parameters = AppParameters.from_mapping(raw)
    except ValueError as exc:
        logger.exception("Invalid saved parameters: %s", path)
        return AppParameters(), f"Invalid saved parameters: {exc}"
    logger.info("Parameters loaded from %s: %s", path, parameters)
    return parameters, None


def save_parameters(path: Path, parameters: AppParameters) -> None:
    """Write the parameters as JSON atomically.

    Raises:
        OSError: If the file cannot be written.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp")
    temporary.write_text(
        json.dumps(asdict(parameters), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)
    logger.info("Parameters saved to %s", path)
