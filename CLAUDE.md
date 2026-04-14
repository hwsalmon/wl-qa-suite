# Winston-Lutz & kV-QA Analysis Suite

## Project Overview

Medical physics QA (Quality Assurance) desktop applications for analyzing radiation therapy machine alignment using DICOM RTIMAGE files. Built with Python, PySide6 (Qt), matplotlib, and scipy.

### Applications

1. **Winston-Lutz Analyzer** (`wl_analyzer.py`) — Main application for measuring BB-to-radiation-field offset across gantry/collimator/table angles. Determines isocenter accuracy.
2. **WL Correction Module** (`wl_correction.py`) — Least-squares 3D BB position solver using IEC 61217 coordinate system. Separates static BB offset from true isocenter walk.
3. **kV-QA Phantom Analyzer** (`kv_qa_analyzer.py`) — Analyzes Sun Nuclear Model 1250 kV imaging phantom for geometric scaling, SNR, uniformity, and CNR per AAPM TG-142.

## Architecture

```
wl_analyzer.py          # Main WL GUI (QMainWindow) + analysis engine (WLAnalyzer)
├── wl_correction.py    # BB position optimization (imported by wl_analyzer)
kv_qa_analyzer.py       # Standalone kV-QA GUI + analysis engine
```

- **WLAnalyzer** class: Loads DICOM, finds radiation field center via edge detection (handles rotated collimator), finds BB via weighted centroid of brightest region, computes 2D offsets in mm.
- **WLCorrectionResult**: 3D BB position via `scipy.optimize.least_squares` (Levenberg-Marquardt). Projects BB onto each gantry view to compute residuals = true isocenter error.
- **KVQAAnalyzer** class: Detects phantom rectangle via edge-based optimization, measures 8 ROIs (line pairs + transmission), computes geometric scaling accuracy.

## Data Format

- Input: DICOM RTIMAGE files (`.dcm`) in subdirectories named with DICOM UIDs (e.g., `1.2.840.113854...`)
- Angles parsed from `SeriesDescription` field as `G###-C###-T###` pattern, falling back to DICOM angle tags
- Each UID subfolder contains a single `1.dcm` file

## Key Configuration Defaults

| Parameter | WL Default | Notes |
|-----------|-----------|-------|
| SAD | 1000 mm | Source-Axis Distance |
| SID | 1600 mm | Source-Imager Distance (from DICOM) |
| Field threshold | 45000 | Intensity threshold for field detection |
| BB search radius | 10 mm | Search area around field center |
| Field size | 40 mm | Expected radiation field size |
| Pixel spacing | From DICOM | Calculated as detector_spacing × SAD/SID |

## Environment Setup

```bash
# Virtual environment (Python 3.12, managed with uv)
source .venv/bin/activate

# Dependencies
# numpy, scipy, pydicom, PySide6, matplotlib, reportlab
```

## Running

```bash
source .venv/bin/activate
python wl_analyzer.py       # Winston-Lutz analyzer
python kv_qa_analyzer.py    # kV-QA phantom analyzer
python wl_correction.py     # Run correction module standalone test
```

## Pass/Fail Criteria

- **Winston-Lutz**: Max 2D offset (or isocenter walk after BB correction) ≤ 1.0 mm = PASS
- **kV-QA Scaling**: Geometric accuracy within ±2% per TG-142 = PASS

## PDF Reports

Both applications can export PDF reports via `reportlab`. Reports include settings, summary statistics, individual results tables, image visualizations, and PASS/FAIL status.

## Coordinate Systems

- **Image plane**: u (column direction), v (row direction) in mm at isocenter
- **IEC 61217**: X (lateral, +left), Y (longitudinal, +superior), Z (vertical, +up)
- BB projection: `u = X·cos(G) + Z·sin(G)`, `v = Y` (gantry rotation in XZ plane)
