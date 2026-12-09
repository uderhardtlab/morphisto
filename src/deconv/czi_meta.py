"""
deconv/czi_meta.py

Metadata-only reader for Zeiss CZI files (LSM 880 / ZEN Black).
Extracts all parameters needed for PSF computation without reading pixel data.

LSM 880 specifics (from SVI Backprojected Pinhole Calculator):
  - Pinhole shape: SQUARE -> shape factor = 1/sqrt(pi) ~ 0.5642
  - System magnification: 1.9048 (relay optics between objective and pinhole)
  - Pinhole size reported in ZEN as: side length in um
  - One physical pinhole shared across all channels
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from xml.etree import ElementTree as ET
from typing import Optional
import logging

logger = logging.getLogger(__name__)

try:
    import czifile

    HAS_CZIFILE = True
except ImportError:
    HAS_CZIFILE = False

# -- Constants ---------------------------------------------------------------

LSM880_SYSTEM_MAG = 1.9048

# Square pinhole: area(s^2) = area(pi*r^2) -> r = s/sqrt(pi)
LSM880_PINHOLE_SHAPE_FACTOR = 1.0 / math.sqrt(math.pi)  # ~0.5642

IMMERSION_RI: dict[str, float] = {
    "oil": 1.515,
    "water": 1.333,
    "glycerol": 1.474,
    "air": 1.000,
    "silicone": 1.406,
    "multi": 1.515,
}

# CZI stores spatial values in METERS
CZI_SCALE_TO_UM = 1e6


# -- Data classes ------------------------------------------------------------

@dataclass
class CziChannelMeta:
    """Metadata for a single acquisition channel."""

    index: int
    name: str
    emission_wavelength_nm: Optional[float]
    excitation_wavelength_nm: Optional[float]
    dye_name: Optional[str]
    pinhole_airy: Optional[float] = None   # ZEN PinholeSizeAiry (diameter, AU)


@dataclass
class CziPSFParams:
    """All parameters needed to compute a theoretical PSF from a CZI file."""

    numerical_aperture: Optional[float]
    objective_magnification: Optional[float]
    objective_name: Optional[str]
    immersion: Optional[str]
    immersion_ri: Optional[float]

    channels: list[CziChannelMeta]

    pinhole_physical_um: Optional[float]
    backprojected_pinhole_nm: Optional[float]

    xy_pixel_um: Optional[float]
    z_step_um: Optional[float]

    czi_path: Path

    parse_warnings: list[str] = field(default_factory=list)
    acquisition_mode: Optional[str] = None   # e.g. LaserScanningConfocalMicroscopy
    microscope_system: Optional[str] = None  # e.g. "LSM 880 IndiMo, Axio Examiner"

    def completeness_report(self) -> dict[str, bool]:
        required = {
            "numerical_aperture": self.numerical_aperture is not None,
            "objective_magnification": self.objective_magnification is not None,
            "immersion_ri": self.immersion_ri is not None,
            "pinhole_backprojected_nm": self.backprojected_pinhole_nm is not None,
            "xy_pixel_um": self.xy_pixel_um is not None,
            "z_step_um": self.z_step_um is not None,
        }
        channel_em = {
            f"ch{ch.index}_emission_nm": ch.emission_wavelength_nm is not None
            for ch in self.channels
        }
        return {**required, **channel_em}

    def missing_fields(self) -> list[str]:
        return [k for k, v in self.completeness_report().items() if not v]


# -- XML helpers -------------------------------------------------------------

def _find_text(root: ET.Element, xpath: str, default=None) -> Optional[str]:
    el = root.find(xpath)
    if el is None or el.text is None:
        return default
    return el.text.strip()


def _find_float(root: ET.Element, xpath: str, default=None) -> Optional[float]:
    text = _find_text(root, xpath)
    if text is None:
        return default
    try:
        return float(text)
    except (ValueError, TypeError):
        return default


def _parse_scaling(root: ET.Element) -> tuple[Optional[float], Optional[float]]:
    def _axis(axis_id: str) -> Optional[float]:
        el = root.find(f".//Scaling/Items/Distance[@Id='{axis_id}']/Value")
        if el is None or el.text is None:
            return None
        try:
            return float(el.text) * CZI_SCALE_TO_UM
        except (ValueError, TypeError):
            return None

    return _axis("X"), _axis("Z")


def _parse_objective(root: ET.Element, warn: list[str]) -> dict:
    # ZEN Blue exports NumericalAperture / ObjectiveName; ZEN Black (LSM 880)
    # writes LensNA, keeps the name only in the experiment block and stores
    # the immersion index actually used under ObjectiveSettings.
    obj = root.find(".//Objectives/Objective")
    if obj is None:
        obj = root.find(".//Objective")
    if obj is None:
        warn.append("No Objective element found in CZI metadata.")
        return {}

    na = _find_float(obj, "NumericalAperture")
    if na is None:
        na = _find_float(obj, "LensNA")
    mag = _find_float(obj, "NominalMagnification")
    name = (_find_text(obj, "ObjectiveName") or _find_text(obj, "Name")
            or obj.get("Name")
            or _find_text(root, ".//AcquisitionModeSetup/Objective"))
    immersion_raw = (_find_text(obj, "Immersion") or "Oil").lower().strip()

    immersion_ri = IMMERSION_RI.get(immersion_raw)
    if immersion_ri is None:
        warn.append(
            f"Unknown immersion medium '{immersion_raw}'. "
            f"Supported: {list(IMMERSION_RI.keys())}. Defaulting to Oil (1.515)."
        )
        immersion_raw = "oil"
        immersion_ri = 1.515
    configured_ri = _find_float(root, ".//ObjectiveSettings/RefractiveIndex")
    if configured_ri is not None and configured_ri > 1.0:
        immersion_ri = configured_ri

    return {
        "na": na,
        "mag": mag,
        "name": name,
        "immersion": immersion_raw,
        "immersion_ri": immersion_ri,
    }


def _parse_channels(
    root: ET.Element, warn: list[str],
) -> list[CziChannelMeta]:
    channels = []
    # The image dimension channels; the DisplaySetting block repeats the
    # channel list without optics and must not be counted.
    ch_els = root.findall(".//Information/Image/Dimensions/Channels/Channel")
    if not ch_els:
        ch_els = root.findall(".//Channels/Channel")
    for i, ch_el in enumerate(ch_els):
        name = (
            ch_el.get("Name") or _find_text(ch_el, "Name") or f"Channel{i}"
        )
        em = _find_float(ch_el, "EmissionWavelength")
        ex = _find_float(ch_el, "ExcitationWavelength")
        dye = _find_text(ch_el, "Fluor") or _find_text(ch_el, "DyeName")
        airy = _find_float(ch_el, "PinholeSizeAiry")

        if em is None:
            warn.append(
                f"Channel {i} ('{name}'): EmissionWavelength not found."
            )

        channels.append(
            CziChannelMeta(
                index=i,
                name=name,
                emission_wavelength_nm=em,
                excitation_wavelength_nm=ex,
                dye_name=dye,
                pinhole_airy=airy,
            )
        )

    if not channels:
        warn.append("No Channel elements found in CZI metadata.")
    return channels


def _parse_pinhole(
    root: ET.Element,
    objective_mag: Optional[float],
    warn: list[str],
) -> tuple[Optional[float], Optional[float]]:
    pinhole_el = None
    for xpath in (".//Detectors/Detector/PinholeSize",
                  ".//LaserScanInfo/PinholeSize",
                  ".//Pinhole/Size",
                  ".//PinholeSize"):
        pinhole_el = root.find(xpath)
        if pinhole_el is not None:
            break

    physical_um: Optional[float] = None
    if pinhole_el is not None and pinhole_el.text is not None:
        try:
            physical_um = float(pinhole_el.text)
        except (ValueError, TypeError):
            warn.append(
                f"Could not parse PinholeSize value: '{pinhole_el.text}'")
            return None, None
    else:
        # ZEN Black: one PinholeDiameter per detector track, in metres.
        diameters = []
        for el in root.findall(".//Detectors/Detector/PinholeDiameter"):
            try:
                v = float(el.text)
            except (ValueError, TypeError):
                continue
            if v > 0:
                diameters.append(v * 1e6 if v < 1e-2 else v)
        if diameters:
            physical_um = sum(diameters) / len(diameters)
            if max(diameters) - min(diameters) > 0.05 * physical_um:
                warn.append(
                    "Pinhole differs between tracks "
                    f"({', '.join(f'{d:.1f}' for d in diameters)} um); "
                    "the mean is used.")

    if physical_um is None:
        warn.append(
            "PinholeSize not found in CZI metadata. "
            "Enter the pinhole value from ZEN manually."
        )
        return None, None

    if physical_um <= 0:
        warn.append("PinholeSize is 0 -- treating as missing.")
        return None, None

    if objective_mag is None or objective_mag == 0:
        warn.append(
            "Objective magnification unknown -- cannot compute "
            "backprojected pinhole."
        )
        return physical_um, None

    total_mag = objective_mag * LSM880_SYSTEM_MAG
    bp_nm = physical_um * 1000.0 * LSM880_PINHOLE_SHAPE_FACTOR / total_mag

    return physical_um, bp_nm


# -- Public API --------------------------------------------------------------

def read_czi_psf_params(czi_path: str | Path) -> CziPSFParams:
    """Extract all PSF-relevant parameters from a Zeiss CZI file.

    Reads ONLY the metadata XML -- no pixel data is loaded.

    Parameters
    ----------
    czi_path : str or Path

    Returns
    -------
    CziPSFParams
    """
    if not HAS_CZIFILE:
        raise ImportError(
            "The 'czifile' package is required. Install with: "
            "pip install czifile"
        )

    czi_path = Path(czi_path)
    if not czi_path.exists():
        raise FileNotFoundError(f"CZI file not found: {czi_path}")

    warn: list[str] = []

    try:
        with czifile.CziFile(str(czi_path)) as czi:
            xml_str = czi.metadata()
    except Exception as e:
        raise RuntimeError(
            f"Failed to open CZI file '{czi_path}': {e}"
        ) from e

    try:
        root = ET.fromstring(xml_str)
    except ET.ParseError as e:
        raise RuntimeError(f"Failed to parse CZI metadata XML: {e}") from e

    obj_data = _parse_objective(root, warn)
    channels = _parse_channels(root, warn)
    xy_um, z_um = _parse_scaling(root)
    pinhole_um, bp_nm = _parse_pinhole(root, obj_data.get("mag"), warn)

    if xy_um is None:
        warn.append("XY pixel size not found in scaling metadata.")
    if z_um is None:
        warn.append("Z step size not found in scaling metadata.")
    acquisition_mode = _find_text(root, ".//Channels/Channel/AcquisitionMode")
    microscope_system = _find_text(root, ".//Microscopes/Microscope/System")

    return CziPSFParams(
        numerical_aperture=obj_data.get("na"),
        objective_magnification=obj_data.get("mag"),
        objective_name=obj_data.get("name"),
        immersion=obj_data.get("immersion"),
        immersion_ri=obj_data.get("immersion_ri"),
        channels=channels,
        pinhole_physical_um=pinhole_um,
        backprojected_pinhole_nm=bp_nm,
        xy_pixel_um=xy_um,
        z_step_um=z_um,
        czi_path=czi_path,
        parse_warnings=warn,
        acquisition_mode=acquisition_mode,
        microscope_system=microscope_system,
    )


def pinhole_radius_from_airy_nm(
    airy_units: float, excitation_nm: float, numerical_aperture: float,
) -> float:
    """Back-projected pinhole radius (nm) from a ZEN Airy-unit pinhole.

    ZEN defines 1 AU as the Airy disk diameter ``1.22 * lambda_ex / NA`` in
    the sample plane, so the pinhole diameter is ``AU * 1.22 * lambda / NA``
    and the radius half of that.  Independent of the tube / relay
    magnification, which the physical-diameter route has to assume.
    """
    return 0.61 * airy_units * excitation_nm / numerical_aperture


def backprojected_pinhole_nm(
    pinhole_side_um: float,
    objective_magnification: float,
    system_magnification: float = LSM880_SYSTEM_MAG,
) -> float:
    """Compute backprojected pinhole radius (nm) for LSM 880 square pinhole."""
    total_mag = objective_magnification * system_magnification
    return pinhole_side_um * 1000.0 * LSM880_PINHOLE_SHAPE_FACTOR / total_mag
