"""Tests for deconv.czi_meta."""
from __future__ import annotations

import math
from xml.etree import ElementTree as ET

from deconv.czi_meta import (
    _parse_objective,
    _parse_channels,
    _parse_scaling,
    _parse_pinhole,
    backprojected_pinhole_nm,
    pinhole_radius_from_airy_nm,
    LSM880_SYSTEM_MAG,
)

MINIMAL_XML = """\
<ImageDocument>
  <Metadata>
    <Objectives>
      <Objective>
        <NumericalAperture>1.3</NumericalAperture>
        <NominalMagnification>40.0</NominalMagnification>
        <Immersion>Oil</Immersion>
        <ObjectiveName>Plan-Apochromat 40x/1.3 Oil</ObjectiveName>
      </Objective>
    </Objectives>
    <Channels>
      <Channel Name="DAPI">
        <EmissionWavelength>461.0</EmissionWavelength>
        <ExcitationWavelength>405.0</ExcitationWavelength>
      </Channel>
      <Channel Name="EGFP">
        <EmissionWavelength>516.0</EmissionWavelength>
        <ExcitationWavelength>488.0</ExcitationWavelength>
      </Channel>
    </Channels>
    <Scaling>
      <Items>
        <Distance Id="X"><Value>6.5e-8</Value></Distance>
        <Distance Id="Y"><Value>6.5e-8</Value></Distance>
        <Distance Id="Z"><Value>3.0e-7</Value></Distance>
      </Items>
    </Scaling>
    <Detectors>
      <Detector>
        <PinholeSize>57.0</PinholeSize>
      </Detector>
    </Detectors>
  </Metadata>
</ImageDocument>
"""


def test_backprojected_pinhole_40x():
    result = backprojected_pinhole_nm(57.0, 40.0)
    assert abs(result - 424) < 5, f"Expected ~424 nm, got {result:.1f} nm"


def test_backprojected_pinhole_25x():
    result_40x = backprojected_pinhole_nm(57.0, 40.0)
    result_25x = backprojected_pinhole_nm(57.0, 25.0)
    assert result_25x > result_40x


def test_parse_objective():
    root = ET.fromstring(MINIMAL_XML)
    warn = []
    result = _parse_objective(root, warn)
    assert result["na"] == 1.3
    assert result["mag"] == 40.0
    assert result["immersion"] == "oil"
    assert result["immersion_ri"] == 1.515
    assert len(warn) == 0


def test_parse_channels():
    root = ET.fromstring(MINIMAL_XML)
    warn = []
    channels = _parse_channels(root, warn)
    assert len(channels) == 2
    assert channels[0].name == "DAPI"
    assert channels[0].emission_wavelength_nm == 461.0
    assert channels[1].name == "EGFP"
    assert channels[1].emission_wavelength_nm == 516.0
    assert len(warn) == 0


def test_parse_scaling():
    root = ET.fromstring(MINIMAL_XML)
    xy, z = _parse_scaling(root)
    assert abs(xy - 0.065) < 1e-6, f"Expected 0.065, got {xy}"
    assert abs(z - 0.300) < 1e-6, f"Expected 0.300, got {z}"


def test_parse_pinhole():
    root = ET.fromstring(MINIMAL_XML)
    warn = []
    phys, bp = _parse_pinhole(root, 40.0, warn)
    assert phys == 57.0
    assert abs(bp - 424) < 5
    assert len(warn) == 0


def test_missing_pinhole_warns():
    xml = MINIMAL_XML.replace("<PinholeSize>57.0</PinholeSize>", "")
    root = ET.fromstring(xml)
    warn = []
    phys, bp = _parse_pinhole(root, 40.0, warn)
    assert phys is None
    assert bp is None
    assert len(warn) == 1
    assert "PinholeSize" in warn[0]


def test_zero_pinhole_warns():
    xml = MINIMAL_XML.replace(
        "<PinholeSize>57.0</PinholeSize>",
        "<PinholeSize>0</PinholeSize>",
    )
    root = ET.fromstring(xml)
    warn = []
    phys, bp = _parse_pinhole(root, 40.0, warn)
    assert phys is None
    assert bp is None
    assert len(warn) == 1


ZEN_BLACK_XML = """\
<ImageDocument>
  <Metadata>
    <Experiment>
      <ExperimentBlocks>
        <AcquisitionBlock>
          <AcquisitionModeSetup>
            <Objective>W Plan-Apochromat 20x/1.0 DIC</Objective>
          </AcquisitionModeSetup>
          <MultiTrackSetup>
            <TrackSetup><Detectors>
              <Detector><PinholeDiameter>9.92e-005</PinholeDiameter></Detector>
              <Detector><PinholeDiameter>9.80e-005</PinholeDiameter></Detector>
            </Detectors></TrackSetup>
          </MultiTrackSetup>
        </AcquisitionBlock>
      </ExperimentBlocks>
    </Experiment>
    <Information>
      <Instrument>
        <Microscopes><Microscope Id="Microscope:0">
          <System>LSM 880 IndiMo, Axio Examiner</System>
        </Microscope></Microscopes>
        <Objectives>
          <Objective Id="Objective:0">
            <Immersion>Water</Immersion>
            <LensNA>1</LensNA>
            <NominalMagnification>20</NominalMagnification>
          </Objective>
        </Objectives>
      </Instrument>
      <Image>
        <ObjectiveSettings>
          <ObjectiveRef Id="Objective:0"/>
          <RefractiveIndex>1.333</RefractiveIndex>
        </ObjectiveSettings>
        <Dimensions>
          <Channels>
            <Channel Name="Ch1-T1">
              <AcquisitionMode>LaserScanningConfocalMicroscopy</AcquisitionMode>
              <PinholeSizeAiry>2.0</PinholeSizeAiry>
              <ExcitationWavelength>561</ExcitationWavelength>
              <EmissionWavelength>571.51</EmissionWavelength>
            </Channel>
            <Channel Name="Ch1-T3">
              <AcquisitionMode>LaserScanningConfocalMicroscopy</AcquisitionMode>
              <ExcitationWavelength>405</ExcitationWavelength>
              <EmissionWavelength>525.885</EmissionWavelength>
            </Channel>
          </Channels>
        </Dimensions>
      </Image>
    </Information>
    <DisplaySetting>
      <Channels>
        <Channel Name="Ch1-T1"/>
        <Channel Name="Ch1-T3"/>
      </Channels>
    </DisplaySetting>
  </Metadata>
</ImageDocument>
"""


def test_zen_black_objective():
    root = ET.fromstring(ZEN_BLACK_XML)
    warn: list[str] = []
    result = _parse_objective(root, warn)
    assert result["na"] == 1.0                      # LensNA fallback
    assert result["mag"] == 20.0
    assert result["immersion"] == "water"
    assert result["immersion_ri"] == 1.333          # ObjectiveSettings value
    assert result["name"] == "W Plan-Apochromat 20x/1.0 DIC"
    assert warn == []


def test_zen_black_channels_ignore_display_settings():
    root = ET.fromstring(ZEN_BLACK_XML)
    warn: list[str] = []
    channels = _parse_channels(root, warn)
    assert [c.name for c in channels] == ["Ch1-T1", "Ch1-T3"]
    assert channels[1].excitation_wavelength_nm == 405.0
    assert channels[0].pinhole_airy == 2.0
    assert channels[1].pinhole_airy is None
    assert warn == []


def test_pinhole_radius_from_airy():
    # 2 AU at 561 nm / NA 1.0: diameter 2 * 1.22 * 561 = 1368.8 nm -> r 684.4
    assert math.isclose(pinhole_radius_from_airy_nm(2.0, 561.0, 1.0), 684.42,
                        abs_tol=0.01)


def test_zen_black_pinhole_diameter_metres():
    root = ET.fromstring(ZEN_BLACK_XML)
    warn: list[str] = []
    phys, bp = _parse_pinhole(root, 20.0, warn)
    assert math.isclose(phys, 98.6, abs_tol=1e-6)   # mean of 99.2 / 98.0 um
    assert math.isclose(bp, backprojected_pinhole_nm(98.6, 20.0), rel_tol=1e-9)
    assert warn == []                                # 1.2 percent spread: no warning
