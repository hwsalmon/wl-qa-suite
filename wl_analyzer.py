#!/usr/bin/env python3
"""
Winston-Lutz Analysis Application

Analyzes RTIMAGE DICOM files to measure the offset between the radiation
field center and the BB position.
"""

import sys
import re
import json
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional
from datetime import datetime
import numpy as np
from scipy import ndimage
from scipy.optimize import curve_fit
import pydicom
from pydicom.uid import ImplicitVRLittleEndian
from io import BytesIO

from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QTableWidget, QTableWidgetItem, QPushButton, QLabel, QFileDialog,
    QGroupBox, QSplitter, QHeaderView, QMessageBox, QProgressDialog,
    QComboBox, QSpinBox, QDoubleSpinBox, QFormLayout, QDialog, QDialogButtonBox,
    QMenuBar, QMenu, QCheckBox, QLineEdit,
)
from PySide6.QtCore import Qt
from PySide6.QtGui import QAction
import matplotlib
matplotlib.use('Qt5Agg')
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 — registers 3D projection

from wl_correction import WLMeasurement, find_bb_position, WLCorrectionResult

# PDF generation imports
try:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.platypus import (
        SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak,
        KeepTogether
    )
    REPORTLAB_AVAILABLE = True
except ImportError:
    REPORTLAB_AVAILABLE = False


@dataclass
class WLResult:
    """Result of Winston-Lutz analysis for a single image."""
    file_path: Path
    gantry_angle: float
    collimator_angle: float
    table_angle: float
    bb_center: tuple[float, float]  # (row, col) in pixels
    field_center: tuple[float, float]  # (row, col) in pixels
    offset_u: float  # mm (image column direction)
    offset_v: float  # mm (image row direction)
    offset_2d: float  # mm (total 2D offset in image plane)
    pixel_spacing: float  # mm at isocenter
    image_array: np.ndarray
    # Field corners for rotated rectangle display [(row, col), ...]
    field_corners: list = field(default_factory=list)
    # Temporal drift-corrected u offset (set by DriftCorrectionManager)
    drift_corrected_u: Optional[float] = None
    # Acquisition sequence number parsed from SeriesDescription (e.g. "01 + G000...")
    seq_num: int = 0
    # Bending-fine-corrected offsets (set by _apply_bending_fine_to_table)
    bending_fine_u: Optional[float] = None
    bending_fine_v: Optional[float] = None
    bending_fine_2d: Optional[float] = None


class WLAnalyzer:
    """Analyzes Winston-Lutz test images."""

    DEFAULT_SAD_MM = 1000.0
    DEFAULT_SID_MM = 1600.0
    DEFAULT_FIELD_THRESHOLD = 45000
    DEFAULT_BB_SEARCH_RADIUS_MM = 10.0
    DEFAULT_FIELD_SIZE_MM = 20.0
    DEFAULT_PIXEL_SPACING_MM = 0.25  # At isocenter

    def __init__(self, sad_mm: float = None, field_size_mm: float = None,
                 field_width_mm: float = None, field_height_mm: float = None,
                 pixel_spacing_override: float = None, field_threshold: int = None,
                 bb_search_radius_mm: float = None):
        self.results: list[WLResult] = []
        self.sad_mm = sad_mm if sad_mm is not None else self.DEFAULT_SAD_MM
        default = field_size_mm if field_size_mm is not None else self.DEFAULT_FIELD_SIZE_MM
        self.field_width_mm = field_width_mm if field_width_mm is not None else default
        self.field_height_mm = field_height_mm if field_height_mm is not None else default
        self.field_size_mm = self.field_width_mm  # legacy reference
        self.pixel_spacing_override = pixel_spacing_override  # None = use DICOM value
        self.field_threshold = field_threshold if field_threshold is not None else self.DEFAULT_FIELD_THRESHOLD
        self.bb_search_radius_mm = bb_search_radius_mm if bb_search_radius_mm is not None else self.DEFAULT_BB_SEARCH_RADIUS_MM

    def load_dicom(self, file_path: Path) -> tuple[pydicom.Dataset, np.ndarray]:
        """Load a DICOM file and return the dataset and pixel array."""
        ds = pydicom.dcmread(file_path, force=True)
        if not hasattr(ds, 'file_meta') or ds.file_meta is None:
            ds.file_meta = pydicom.dataset.FileMetaDataset()
        if 'TransferSyntaxUID' not in ds.file_meta:
            ds.file_meta.TransferSyntaxUID = ImplicitVRLittleEndian
        return ds, ds.pixel_array

    @staticmethod
    def _fit_sigmoid_edge(profile: np.ndarray) -> float:
        """
        Fit a sigmoid to a 1D edge profile and return the sub-pixel edge
        position (inflection point). Auto-detects rising vs falling edge.
        Falls back to 50% threshold crossing if the fit fails.
        """
        n = len(profile)
        x = np.arange(n, dtype=float)
        lo = float(np.percentile(profile, 10))
        hi = float(np.percentile(profile, 90))
        amp = hi - lo
        if amp < 500:
            return n / 2.0
        is_rising = float(profile[-1]) > float(profile[0])
        A_init = amp if is_rising else -amp
        k_init = 0.4 if is_rising else -0.4
        B_init = lo if is_rising else hi
        try:
            popt, _ = curve_fit(
                lambda x, x0, k, A, B: A / (1.0 + np.exp(-k * (x - x0))) + B,
                x, profile.astype(float),
                p0=[n / 2.0, k_init, A_init, B_init],
                bounds=([2, -20, -np.inf, -np.inf], [n - 2, 20, np.inf, np.inf]),
                maxfev=1000,
            )
            pos = float(popt[0])
            return pos if 2.0 < pos < n - 2.0 else n / 2.0
        except Exception:
            thresh = (lo + hi) / 2.0
            idx = np.where(np.diff(np.sign(profile.astype(float) - thresh)))[0]
            return float(idx[0]) + 0.5 if len(idx) else n / 2.0

    def find_field_center(self, image: np.ndarray, pixel_spacing_iso: float,
                          collimator_angle: float = 0.0) -> dict:
        """
        Find the radiation field center using sub-pixel sigmoid edge fitting.

        The image is rotated to align the field with the pixel axes (accounting
        for collimator angle), then 1D profiles perpendicular to each of the
        four edges are extracted and fitted with a sigmoid function. The
        inflection points give sub-pixel edge positions. This is especially
        important for Elekta Versa HD, where the X-direction edges are defined
        solely by the MLC and are more susceptible to leaf-position noise.
        """
        img_rows, img_cols = image.shape
        img_center_row = img_rows / 2.0
        img_center_col = img_cols / 2.0

        # Rotate image CCW by collimator_angle to align field with pixel axes.
        # A CW collimator angle tilts the field CW in the image; rotating the
        # image CCW by the same amount undoes this.
        rot_img = ndimage.rotate(
            image, collimator_angle, reshape=False, order=1, mode='nearest'
        )

        # Rough field boundary from threshold (used to seed sigmoid fits)
        field_mask = rot_img < self.field_threshold
        field_mask = ndimage.binary_fill_holes(field_mask)
        field_mask = ndimage.binary_opening(field_mask, iterations=2)

        if field_mask.sum() == 0:
            return {
                'center_row': img_center_row,
                'center_col': img_center_col,
                'corners': [],
            }

        mask_rows, mask_cols = np.where(field_mask)
        rough_row = float(np.mean(mask_rows))
        rough_col = float(np.mean(mask_cols))

        # Expected half-sizes in pixels from configured field size
        hw = self.field_width_mm / pixel_spacing_iso / 2.0
        hh = self.field_height_mm / pixel_spacing_iso / 2.0
        # Half-width of extraction window around each edge
        edge_half = max(30, int(min(hw, hh) * 0.7))
        n_profiles = 20

        left_pos, right_pos, top_pos, bottom_pos = [], [], [], []

        row_offsets = np.linspace(-hh * 0.4, hh * 0.4, n_profiles)
        col_offsets = np.linspace(-hw * 0.4, hw * 0.4, n_profiles)

        for offset in row_offsets:
            r = int(round(rough_row + offset))
            if not (0 <= r < img_rows):
                continue
            row_profile = rot_img[r, :]

            # Left edge: profile from (rough_col - hw - edge_half) to (rough_col - hw + edge_half)
            left_est = int(round(rough_col - hw))
            c1 = max(0, left_est - edge_half)
            c2 = min(img_cols, left_est + edge_half)
            if c2 - c1 > 12:
                pos = self._fit_sigmoid_edge(row_profile[c1:c2])
                left_pos.append(c1 + pos)

            # Right edge
            right_est = int(round(rough_col + hw))
            c1 = max(0, right_est - edge_half)
            c2 = min(img_cols, right_est + edge_half)
            if c2 - c1 > 12:
                pos = self._fit_sigmoid_edge(row_profile[c1:c2])
                right_pos.append(c1 + pos)

        for offset in col_offsets:
            c = int(round(rough_col + offset))
            if not (0 <= c < img_cols):
                continue
            col_profile = rot_img[:, c]

            # Top edge
            top_est = int(round(rough_row - hh))
            r1 = max(0, top_est - edge_half)
            r2 = min(img_rows, top_est + edge_half)
            if r2 - r1 > 12:
                pos = self._fit_sigmoid_edge(col_profile[r1:r2])
                top_pos.append(r1 + pos)

            # Bottom edge
            bottom_est = int(round(rough_row + hh))
            r1 = max(0, bottom_est - edge_half)
            r2 = min(img_rows, bottom_est + edge_half)
            if r2 - r1 > 12:
                pos = self._fit_sigmoid_edge(col_profile[r1:r2])
                bottom_pos.append(r1 + pos)

        # Robust median of all fitted edge positions in rotated image space
        left_edge = float(np.median(left_pos)) if left_pos else rough_col - hw
        right_edge = float(np.median(right_pos)) if right_pos else rough_col + hw
        top_edge = float(np.median(top_pos)) if top_pos else rough_row - hh
        bottom_edge = float(np.median(bottom_pos)) if bottom_pos else rough_row + hh

        # Field center in rotated image space
        center_col_rot = (left_edge + right_edge) / 2.0
        center_row_rot = (top_edge + bottom_edge) / 2.0

        # Transform center back to original image coordinates.
        # ndimage.rotate rotated the image CCW by collimator_angle; the inverse
        # is a CW rotation (i.e., apply the transpose of the rotation matrix).
        coll_rad = np.radians(collimator_angle)
        cos_c = np.cos(coll_rad)
        sin_c = np.sin(coll_rad)
        dr_rot = center_row_rot - img_center_row
        dc_rot = center_col_rot - img_center_col
        # Inverse of CCW-by-θ rotation: [cos θ, sin θ; -sin θ, cos θ]
        dr_orig = dr_rot * cos_c + dc_rot * sin_c
        dc_orig = -dr_rot * sin_c + dc_rot * cos_c
        center_row = img_center_row + dr_orig
        center_col = img_center_col + dc_orig

        # Transform corners back for display overlay
        corners_rot_coords = [
            (top_edge, left_edge),
            (top_edge, right_edge),
            (bottom_edge, right_edge),
            (bottom_edge, left_edge),
        ]
        corners_img = []
        for r_r, c_r in corners_rot_coords:
            dr = r_r - img_center_row
            dc = c_r - img_center_col
            r_o = img_center_row + dr * cos_c + dc * sin_c
            c_o = img_center_col + (-dr * sin_c + dc * cos_c)
            corners_img.append((r_o, c_o))

        return {
            'center_row': float(center_row),
            'center_col': float(center_col),
            'corners': corners_img,
        }

    def find_bb_center(self, image: np.ndarray, field: dict,
                       pixel_spacing_iso: float) -> tuple[float, float]:
        """Find the BB center (brightest in-field spot within search radius of field center)."""
        fc_row = field['center_row']
        fc_col = field['center_col']
        search_radius_px = int(self.bb_search_radius_mm / pixel_spacing_iso)

        r_min = max(0, int(fc_row - search_radius_px))
        r_max = min(image.shape[0], int(fc_row + search_radius_px))
        c_min = max(0, int(fc_col - search_radius_px))
        c_max = min(image.shape[1], int(fc_col + search_radius_px))

        roi = image[r_min:r_max, c_min:c_max].astype(float)

        # Zero out background pixels (above threshold) so smoothing doesn't
        # pull the peak towards the bright region outside the radiation field
        roi_in_field = roi.copy()
        roi_in_field[roi >= self.field_threshold] = 0

        # If masking wiped everything, fall back to unmasked ROI
        if roi_in_field.max() == 0:
            roi_in_field = roi

        roi_smooth = ndimage.gaussian_filter(roi_in_field, sigma=3)

        max_idx = np.unravel_index(np.argmax(roi_smooth), roi_smooth.shape)

        # Refine with weighted centroid
        refine_size = 10
        lr1 = max(0, max_idx[0] - refine_size)
        lr2 = min(roi.shape[0], max_idx[0] + refine_size)
        lc1 = max(0, max_idx[1] - refine_size)
        lc2 = min(roi.shape[1], max_idx[1] + refine_size)

        local_roi = roi_smooth[lr1:lr2, lc1:lc2]
        weights = local_roi - local_roi.min()
        if weights.max() > 0:
            weights = weights / weights.max()
            weights[weights < 0.5] = 0
            if weights.sum() > 0:
                rows, cols = np.mgrid[0:local_roi.shape[0], 0:local_roi.shape[1]]
                total = weights.sum()
                return (r_min + lr1 + (rows * weights).sum() / total,
                        c_min + lc1 + (cols * weights).sum() / total)

        return (r_min + max_idx[0], c_min + max_idx[1])

    def _parse_angles_from_description(self, description: str) -> tuple[float, float, float]:
        """Parse G###-C###-T### from SeriesDescription or StudyDescription."""
        gantry, collimator, table = 0.0, 0.0, 0.0
        if description:
            # Match pattern like G000-C045-T045 or G180-C000-T000
            match = re.search(r'G(\d{3})-C(\d{3})-T(\d{3})', description)
            if match:
                gantry = float(match.group(1))
                collimator = float(match.group(2))
                table = float(match.group(3))
        return gantry, collimator, table

    def analyze_image(self, file_path: Path) -> Optional[WLResult]:
        """Analyze a single Winston-Lutz image."""
        try:
            ds, image = self.load_dicom(file_path)

            # Try to get angles from SeriesDescription first (more reliable)
            series_desc = getattr(ds, 'SeriesDescription', '')
            study_desc = getattr(ds, 'StudyDescription', '')

            # Parse acquisition sequence number from leading digits in SeriesDescription
            seq_num = 0
            seq_match = re.match(r'^(\d+)', series_desc.strip())
            if seq_match:
                seq_num = int(seq_match.group(1))

            gantry, collimator, table = self._parse_angles_from_description(series_desc)
            if gantry == 0 and collimator == 0 and table == 0:
                gantry, collimator, table = self._parse_angles_from_description(study_desc)

            # Fall back to DICOM angles if parsing failed
            if gantry == 0 and collimator == 0 and table == 0:
                gantry = float(getattr(ds, 'GantryAngle', 0) or 0)
                collimator = float(getattr(ds, 'BeamLimitingDeviceAngle', 0) or 0)
                table = float(getattr(ds, 'PatientSupportAngle', 0) or 0)

            sid = float(ds.RTImageSID)
            sad = self.sad_mm

            # Use override pixel spacing if set, otherwise calculate from DICOM
            if self.pixel_spacing_override is not None:
                pixel_spacing_iso = self.pixel_spacing_override
            else:
                pixel_spacing_det = float(ds.ImagePlanePixelSpacing[0])
                pixel_spacing_iso = pixel_spacing_det * sad / sid

            field = self.find_field_center(image, pixel_spacing_iso, collimator)
            bb_center = self.find_bb_center(image, field, pixel_spacing_iso)

            offset_row = (bb_center[0] - field['center_row']) * pixel_spacing_iso
            offset_col = (bb_center[1] - field['center_col']) * pixel_spacing_iso

            offset_u = offset_col
            offset_v = offset_row
            offset_2d = np.sqrt(offset_u**2 + offset_v**2)

            field_corners = field.get('corners', [])

            return WLResult(
                file_path=file_path,
                gantry_angle=gantry,
                collimator_angle=collimator,
                table_angle=table,
                bb_center=bb_center,
                field_center=(field['center_row'], field['center_col']),
                offset_u=offset_u,
                offset_v=offset_v,
                offset_2d=offset_2d,
                pixel_spacing=pixel_spacing_iso,
                image_array=image,
                field_corners=field_corners,
                seq_num=seq_num,
            )
        except Exception as e:
            print(f"Error analyzing {file_path}: {e}")
            import traceback
            traceback.print_exc()
            return None

    def analyze_folder(self, folder_path: Path, progress_callback=None) -> list[WLResult]:
        """Analyze all DICOM files in a folder."""
        self.results = []
        dcm_files = list(folder_path.rglob("*.dcm"))

        for i, dcm_file in enumerate(dcm_files):
            if progress_callback:
                progress_callback(i + 1, len(dcm_files), dcm_file.name)
            result = self.analyze_image(dcm_file)
            if result:
                self.results.append(result)

        self.results.sort(key=lambda r: (r.gantry_angle, r.collimator_angle, r.table_angle))
        return self.results

    def get_summary(self) -> dict:
        """Get summary statistics of the analysis."""
        if not self.results:
            return {}

        offsets_2d = [r.offset_2d for r in self.results]

        return {
            "num_images": len(self.results),
            "mean_offset_2d": np.mean(offsets_2d),
            "max_offset_2d": np.max(offsets_2d),
            "std_offset_2d": np.std(offsets_2d),
        }


class DriftCorrectionManager:
    """
    Corrects linear temporal drift in the u (cross-plane / MLC-edge) direction.

    On an Elekta Versa HD, the X-direction field edges are defined entirely by
    the MLC.  Small, non-constant leaf-position shifts during a multi-angle
    acquisition cause the apparent field centre to drift monotonically over
    time.  By repeating the reference field (G0 C0 T0) at the start and end of
    the sequence, the total u-drift can be measured and removed via linear
    interpolation.

    The correction assumes drift is zero at the first image and grows linearly
    to (u_final − u_initial) at the last image.  Each intermediate image is
    corrected proportionally to its sequential position.
    """

    def __init__(self, u_initial: float, u_final: float):
        self.u_initial = u_initial
        self.u_final = u_final
        self.drift_total = u_final - u_initial  # total drift over the sequence

    def correction_at(self, index: int, total: int) -> float:
        """Drift to subtract from the raw u reading at sequence position index."""
        if total <= 1:
            return 0.0
        return self.drift_total * index / (total - 1)

    def apply(self, u_raw: float, index: int, total: int) -> float:
        """Return drift-corrected u offset for image at position index."""
        return u_raw - self.correction_at(index, total)

    def apply_to_results(self, results: list) -> None:
        """Set drift_corrected_u on each WLResult in-place."""
        n = len(results)
        for i, r in enumerate(results):
            r.drift_corrected_u = self.apply(r.offset_u, i, n)


class AngleEditDialog(QDialog):
    """Dialog for manually editing angles for a result."""

    def __init__(self, result: WLResult, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Edit Angles")
        self.result = result

        layout = QFormLayout(self)

        self.gantry_spin = QDoubleSpinBox()
        self.gantry_spin.setRange(0, 360)
        self.gantry_spin.setDecimals(1)
        self.gantry_spin.setValue(result.gantry_angle)
        layout.addRow("Gantry:", self.gantry_spin)

        self.coll_spin = QDoubleSpinBox()
        self.coll_spin.setRange(0, 360)
        self.coll_spin.setDecimals(1)
        self.coll_spin.setValue(result.collimator_angle)
        layout.addRow("Collimator:", self.coll_spin)

        self.table_spin = QDoubleSpinBox()
        self.table_spin.setRange(0, 360)
        self.table_spin.setDecimals(1)
        self.table_spin.setValue(result.table_angle)
        layout.addRow("Table:", self.table_spin)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addRow(buttons)

    def get_angles(self) -> tuple[float, float, float]:
        return (self.gantry_spin.value(), self.coll_spin.value(), self.table_spin.value())


class SettingsDialog(QDialog):
    """Dialog for configuring analysis settings."""

    def __init__(self, settings: dict, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Settings")
        self.settings = settings.copy()

        layout = QFormLayout(self)

        # Field size (width x height)
        self.field_width_spin = QDoubleSpinBox()
        self.field_width_spin.setRange(5, 200)
        self.field_width_spin.setDecimals(1)
        self.field_width_spin.setSuffix(" mm")
        self.field_width_spin.setValue(settings.get('field_width_mm', settings.get('field_size_mm', 20.0)))
        layout.addRow("Radiation Field Width (X):", self.field_width_spin)

        self.field_height_spin = QDoubleSpinBox()
        self.field_height_spin.setRange(5, 200)
        self.field_height_spin.setDecimals(1)
        self.field_height_spin.setSuffix(" mm")
        self.field_height_spin.setValue(settings.get('field_height_mm', settings.get('field_size_mm', 20.0)))
        layout.addRow("Radiation Field Height (Y):", self.field_height_spin)

        # Pixel spacing override
        self.pixel_override_check = QCheckBox("Override DICOM pixel spacing")
        self.pixel_override_check.setChecked(settings.get('pixel_spacing_override') is not None)
        self.pixel_override_check.stateChanged.connect(self._on_pixel_override_changed)
        layout.addRow(self.pixel_override_check)

        self.pixel_spacing_spin = QDoubleSpinBox()
        self.pixel_spacing_spin.setRange(0.01, 5.0)
        self.pixel_spacing_spin.setDecimals(3)
        self.pixel_spacing_spin.setSuffix(" mm/pixel")
        self.pixel_spacing_spin.setValue(settings.get('pixel_spacing_override') or 0.25)
        self.pixel_spacing_spin.setEnabled(self.pixel_override_check.isChecked())
        layout.addRow("Pixel Spacing (at isocenter):", self.pixel_spacing_spin)

        # SAD
        self.sad_spin = QSpinBox()
        self.sad_spin.setRange(500, 2000)
        self.sad_spin.setSuffix(" mm")
        self.sad_spin.setValue(int(settings.get('sad_mm', 1000)))
        layout.addRow("SAD (Source-Axis Distance):", self.sad_spin)

        # SID info label
        sid_label = QLabel("Note: SID is read from DICOM (typically 1600mm for Elekta)")
        sid_label.setStyleSheet("color: gray; font-size: 10px;")
        layout.addRow(sid_label)

        # Field threshold
        self.threshold_spin = QSpinBox()
        self.threshold_spin.setRange(10000, 60000)
        self.threshold_spin.setValue(settings.get('field_threshold', 45000))
        layout.addRow("Field Detection Threshold:", self.threshold_spin)

        # BB search radius
        self.bb_radius_spin = QDoubleSpinBox()
        self.bb_radius_spin.setRange(1, 50)
        self.bb_radius_spin.setDecimals(1)
        self.bb_radius_spin.setSuffix(" mm")
        self.bb_radius_spin.setValue(settings.get('bb_search_radius_mm', 10.0))
        layout.addRow("BB Search Radius:", self.bb_radius_spin)

        # Buttons
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addRow(buttons)

    def _on_pixel_override_changed(self, state):
        self.pixel_spacing_spin.setEnabled(self.pixel_override_check.isChecked())

    def get_settings(self) -> dict:
        return {
            'field_width_mm': self.field_width_spin.value(),
            'field_height_mm': self.field_height_spin.value(),
            'pixel_spacing_override': self.pixel_spacing_spin.value() if self.pixel_override_check.isChecked() else None,
            'sad_mm': self.sad_spin.value(),
            'field_threshold': self.threshold_spin.value(),
            'bb_search_radius_mm': self.bb_radius_spin.value(),
        }


class ImageCanvas(FigureCanvas):
    """Matplotlib canvas for displaying DICOM images with overlays."""

    def __init__(self, parent=None):
        self.fig = Figure(figsize=(6, 6), dpi=100)
        self.ax = self.fig.add_subplot(111)
        super().__init__(self.fig)
        self.setParent(parent)

    def clear(self):
        """Blank the canvas (e.g. when a folder load yields no results)."""
        self.ax.clear()
        self.ax.axis('off')
        self.draw()

    def display_result(self, result: WLResult, field_width_mm: float = 40.0,
                       field_height_mm: float = None,
                       excursion_radius_mm: float = None):
        """Display an image with analysis overlays, zoomed to radiation field."""
        if field_height_mm is None:
            field_height_mm = field_width_mm
        self.ax.clear()
        self.ax.imshow(result.image_array, cmap='gray')

        # Draw detected field edges as rotated polygon
        if result.field_corners and len(result.field_corners) == 4:
            from matplotlib.patches import Polygon
            corners_xy = [(c[1], c[0]) for c in result.field_corners]
            poly = Polygon(corners_xy, fill=False, color='cyan', linewidth=1.5,
                          linestyle='--', label='Field Edges')
            self.ax.add_patch(poly)

        self.ax.plot(result.field_center[1], result.field_center[0],
                     'g+', markersize=20, markeredgewidth=2, label='Field Center')
        self.ax.plot(result.bb_center[1], result.bb_center[0],
                     'r+', markersize=20, markeredgewidth=2, label='BB Center')
        self.ax.plot([result.field_center[1], result.bb_center[1]],
                     [result.field_center[0], result.bb_center[0]], 'y-', linewidth=2)

        circle_field = plt.Circle((result.field_center[1], result.field_center[0]),
                                   20, fill=False, color='green', linewidth=2)
        circle_bb = plt.Circle((result.bb_center[1], result.bb_center[0]),
                               15, fill=False, color='red', linewidth=2)
        self.ax.add_patch(circle_field)
        self.ax.add_patch(circle_bb)

        if excursion_radius_mm is not None and excursion_radius_mm > 0:
            excursion_radius_px = excursion_radius_mm / result.pixel_spacing
            excursion_circle = plt.Circle(
                (result.field_center[1], result.field_center[0]),
                excursion_radius_px,
                fill=False, color='orange', linewidth=1.5, linestyle='-',
                label=f'BB excursion ({excursion_radius_mm:.2f} mm)',
            )
            self.ax.add_patch(excursion_circle)

        self.ax.set_title(
            f"G{result.gantry_angle:.0f} C{result.collimator_angle:.0f} T{result.table_angle:.0f}\n"
            f"Offset: {result.offset_2d:.2f} mm")
        self.ax.legend(loc='upper right', fontsize=8)
        self.fig.tight_layout()

        # Set zoom AFTER tight_layout so it isn't overridden
        field_half_w_px = field_width_mm / result.pixel_spacing / 2 * 1.2
        field_half_h_px = field_height_mm / result.pixel_spacing / 2 * 1.2
        fc_row, fc_col = result.field_center
        self.ax.set_xlim(fc_col - field_half_w_px, fc_col + field_half_w_px)
        self.ax.set_ylim(fc_row + field_half_h_px, fc_row - field_half_h_px)
        self.draw()


class WLAnalyzerWindow(QMainWindow):
    """Main window for Winston-Lutz analysis application."""

    CONFIG_PATH = Path(__file__).parent / '.wl_analyzer_config.json'

    def __init__(self):
        super().__init__()
        self.analyzer = WLAnalyzer()
        self.current_results: list[WLResult] = []
        self.excluded_indices: set[int] = set()
        self.correction_result: Optional[WLCorrectionResult] = None
        # Bending fine correction state
        self.bending_fine_error_u: float = 0.0
        self.bending_fine_error_v: float = 0.0
        self.bending_fine_active: bool = False
        # Default settings
        self.settings = {
            'field_width_mm': 20.0,
            'field_height_mm': 20.0,
            'pixel_spacing_override': None,
            'sad_mm': 1000,
            'field_threshold': 45000,
            'bb_search_radius_mm': 10.0,
            'last_folder': '',
        }
        self._load_settings()
        self._setup_ui()
        self._setup_menu()

    def _load_settings(self):
        """Load persisted settings from config file, merging over defaults."""
        try:
            if self.CONFIG_PATH.exists():
                saved = json.loads(self.CONFIG_PATH.read_text())
                self.settings.update({k: v for k, v in saved.items() if k in self.settings})
        except Exception:
            pass  # ignore corrupt config

    def _save_settings(self):
        """Persist current settings to config file."""
        try:
            self.CONFIG_PATH.write_text(json.dumps(self.settings, indent=2))
        except Exception:
            pass

    def _active_results(self) -> list:
        """Return results that are not excluded."""
        return [r for i, r in enumerate(self.current_results)
                if i not in self.excluded_indices]

    def _update_summary_and_status(self):
        """Recompute summary labels and status bar from active (non-excluded) results."""
        active = self._active_results()
        if not active:
            for key in self.summary_labels:
                self.summary_labels[key].setText(f"{key}: --")
            self.status_label.setText("")
            return

        if self.bending_fine_active:
            offsets_2d = [
                float(np.sqrt((r.offset_u - self.bending_fine_error_u)**2 +
                              (r.offset_v - self.bending_fine_error_v)**2))
                for r in active
            ]
        else:
            offsets_2d = [r.offset_2d for r in active]
        n = len(active)
        mean_2d = float(np.mean(offsets_2d))
        max_2d = float(np.max(offsets_2d))

        self.summary_labels["Images Analyzed"].setText(f"Images Analyzed: {n}")
        self.summary_labels["Mean Offset (2D)"].setText(f"Mean Offset (2D): {mean_2d:.2f} mm")
        self.summary_labels["Max Offset (2D)"].setText(f"Max Offset (2D): {max_2d:.2f} mm")

        if max_2d <= 1.0:
            self.status_label.setText(f"Max offset: {max_2d:.2f} mm")
            self.status_label.setStyleSheet(
                "font-size: 14pt; font-weight: bold; padding: 10px; "
                "background-color: #90EE90; color: #006400;")
        else:
            self.status_label.setText(f"Max offset: {max_2d:.2f} mm")
            self.status_label.setStyleSheet(
                "font-size: 14pt; font-weight: bold; padding: 10px; "
                "background-color: #FFB6C1; color: #8B0000;")

    def _setup_menu(self):
        """Create the menu bar."""
        menubar = self.menuBar()

        # File menu
        file_menu = menubar.addMenu("File")

        load_action = QAction("Load Folder...", self)
        load_action.setShortcut("Ctrl+O")
        load_action.triggered.connect(self._load_folder)
        file_menu.addAction(load_action)

        file_menu.addSeparator()

        self.export_pdf_action = QAction("Export PDF Report...", self)
        self.export_pdf_action.setShortcut("Ctrl+P")
        self.export_pdf_action.triggered.connect(self._export_pdf_report)
        self.export_pdf_action.setEnabled(False)
        file_menu.addAction(self.export_pdf_action)

        file_menu.addSeparator()

        quit_action = QAction("Quit", self)
        quit_action.setShortcut("Ctrl+Q")
        quit_action.triggered.connect(self.close)
        file_menu.addAction(quit_action)

        # Setup menu
        setup_menu = menubar.addMenu("Setup")

        settings_action = QAction("Settings...", self)
        settings_action.setShortcut("Ctrl+,")
        settings_action.triggered.connect(self._show_settings)
        setup_menu.addAction(settings_action)

    def _show_settings(self):
        """Show the settings dialog."""
        dialog = SettingsDialog(self.settings, self)
        if dialog.exec() == QDialog.Accepted:
            self.settings = dialog.get_settings()
            self._save_settings()
            # Sync front-page spinboxes (block signals to avoid double-refresh)
            self.field_width_spinbox.blockSignals(True)
            self.field_height_spinbox.blockSignals(True)
            self.field_width_spinbox.setValue(self.settings['field_width_mm'])
            self.field_height_spinbox.setValue(self.settings['field_height_mm'])
            self.field_width_spinbox.blockSignals(False)
            self.field_height_spinbox.blockSignals(False)
            # If data is loaded, offer to recalculate
            if self.current_results:
                reply = QMessageBox.question(
                    self, "Recalculate",
                    "Settings changed. Reload and recalculate all images?",
                    QMessageBox.Yes | QMessageBox.No
                )
                if reply == QMessageBox.Yes:
                    self._reload_current_folder()
                else:
                    self._on_field_size_changed()

    def _reload_current_folder(self):
        """Reload the current folder with new settings."""
        if self.current_results:
            folder_path = self.current_results[0].file_path.parent
            # Walk up to find the root folder (in case of nested structure)
            while folder_path.name.startswith('1.2.840'):
                folder_path = folder_path.parent
            self._analyze_folder(folder_path)

    def _setup_ui(self):
        self.setWindowTitle("Winston-Lutz Analyzer")
        self.setMinimumSize(1200, 800)

        central = QWidget()
        self.setCentralWidget(central)
        layout = QHBoxLayout(central)

        # Left panel - Image display
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        self.canvas = ImageCanvas(self)
        left_layout.addWidget(self.canvas)

        self.excursion_check = QCheckBox("Show BB excursion circle")
        self.excursion_check.setChecked(False)
        self.excursion_check.stateChanged.connect(self._refresh_canvas)
        left_layout.addWidget(self.excursion_check)

        # Right panel - Controls and results
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)

        # Machine configuration
        config_group = QGroupBox("Machine Configuration")
        config_layout = QFormLayout(config_group)

        self.machine_combo = QComboBox()
        self.machine_combo.addItem("Elekta Versa HD (SAD=1000mm)", 1000)
        self.machine_combo.addItem("Varian TrueBeam (SAD=1000mm)", 1000)
        self.machine_combo.addItem("Custom...", 0)
        self.machine_combo.currentIndexChanged.connect(self._on_machine_changed)
        config_layout.addRow("Machine:", self.machine_combo)

        self.sad_spinbox = QSpinBox()
        self.sad_spinbox.setRange(500, 2000)
        self.sad_spinbox.setValue(1000)
        self.sad_spinbox.setSuffix(" mm")
        self.sad_spinbox.setEnabled(False)
        config_layout.addRow("SAD:", self.sad_spinbox)

        # Field size controls
        field_size_row = QHBoxLayout()
        self.field_width_spinbox = QDoubleSpinBox()
        self.field_width_spinbox.setRange(5, 200)
        self.field_width_spinbox.setDecimals(1)
        self.field_width_spinbox.setSuffix(" mm")
        self.field_width_spinbox.setValue(self.settings['field_width_mm'])
        self.field_width_spinbox.valueChanged.connect(self._on_field_size_changed)
        field_size_row.addWidget(self.field_width_spinbox)
        field_size_row.addWidget(QLabel("x"))
        self.field_height_spinbox = QDoubleSpinBox()
        self.field_height_spinbox.setRange(5, 200)
        self.field_height_spinbox.setDecimals(1)
        self.field_height_spinbox.setSuffix(" mm")
        self.field_height_spinbox.setValue(self.settings['field_height_mm'])
        self.field_height_spinbox.valueChanged.connect(self._on_field_size_changed)
        field_size_row.addWidget(self.field_height_spinbox)
        config_layout.addRow("Field Size (W x H):", field_size_row)

        right_layout.addWidget(config_group)

        # Load button
        btn_layout = QHBoxLayout()
        self.load_btn = QPushButton("Load DICOM Folder")
        self.load_btn.clicked.connect(self._load_folder)
        btn_layout.addWidget(self.load_btn)
        right_layout.addLayout(btn_layout)

        # Summary group
        self.summary_group = QGroupBox("Summary (Raw Offsets)")
        summary_group = self.summary_group
        summary_layout = QVBoxLayout(summary_group)
        self.summary_labels = {}
        for key in ["Images Analyzed", "Mean Offset (2D)", "Max Offset (2D)"]:
            lbl = QLabel(f"{key}: --")
            summary_layout.addWidget(lbl)
            self.summary_labels[key] = lbl
        right_layout.addWidget(summary_group)

        # Bending Fine Correction group
        bf_group = QGroupBox("Bending Fine Correction (Focal Spot / Beam Steering)")
        bf_layout = QVBoxLayout(bf_group)

        bf_info = QLabel(
            "Baseline G0/C0/T0 offset ≈ static focal spot displacement. "
            "Subtracting it removes beam-steering error from all images."
        )
        bf_info.setWordWrap(True)
        bf_info.setStyleSheet("color: gray; font-size: 9px;")
        bf_layout.addWidget(bf_info)

        bf_error_row = QHBoxLayout()
        self.bf_lr_label = QLabel("L-R (u): --")
        self.bf_gt_label = QLabel("G-T (v): --")
        bf_error_row.addWidget(QLabel("Calculated BF Error:"))
        bf_error_row.addWidget(self.bf_lr_label)
        bf_error_row.addWidget(self.bf_gt_label)
        bf_layout.addLayout(bf_error_row)

        bf_btn_row = QHBoxLayout()
        self.apply_bf_btn = QPushButton("Apply Bending Fine Correction")
        self.apply_bf_btn.setCheckable(True)
        self.apply_bf_btn.setEnabled(False)
        self.apply_bf_btn.toggled.connect(self._on_bending_fine_toggled)
        bf_btn_row.addWidget(self.apply_bf_btn)
        bf_layout.addLayout(bf_btn_row)

        self.bf_mode_label = QLabel("RAW DATA")
        self.bf_mode_label.setAlignment(Qt.AlignCenter)
        self.bf_mode_label.setStyleSheet("font-weight: bold; color: gray; padding: 2px;")
        bf_layout.addWidget(self.bf_mode_label)

        right_layout.addWidget(bf_group)

        # BB Correction group
        bb_group = QGroupBox("BB Position Correction (IEC 61217)")
        bb_layout = QVBoxLayout(bb_group)

        self.calc_bb_btn = QPushButton("Calculate BB Correction")
        self.calc_bb_btn.clicked.connect(self._calculate_bb_correction)
        self.calc_bb_btn.setEnabled(False)
        bb_layout.addWidget(self.calc_bb_btn)

        self.view_3d_btn = QPushButton("3D Isocenter View...")
        self.view_3d_btn.clicked.connect(self._open_3d_view)
        self.view_3d_btn.setEnabled(False)
        bb_layout.addWidget(self.view_3d_btn)

        self.bb_labels = {}
        for key in ["BB X (Lateral)", "BB Y (Longitudinal)", "BB Z (Vertical)",
                    "BB 3D Magnitude", "Mean Residual", "Isocenter Walk"]:
            lbl = QLabel(f"{key}: --")
            bb_layout.addWidget(lbl)
            self.bb_labels[key] = lbl
        right_layout.addWidget(bb_group)

        # Temporal drift correction group
        drift_group = QGroupBox("Temporal Drift Correction (u direction)")
        drift_layout = QFormLayout(drift_group)

        drift_info = QLabel(
            "Repeat G0/C0/T0 at start and end of sequence to measure MLC drift."
        )
        drift_info.setWordWrap(True)
        drift_info.setStyleSheet("color: gray; font-size: 9px;")
        drift_layout.addRow(drift_info)

        self.drift_u_initial_spin = QDoubleSpinBox()
        self.drift_u_initial_spin.setRange(-10.0, 10.0)
        self.drift_u_initial_spin.setDecimals(3)
        self.drift_u_initial_spin.setSuffix(" mm")
        drift_layout.addRow("u (first ref):", self.drift_u_initial_spin)

        self.drift_u_final_spin = QDoubleSpinBox()
        self.drift_u_final_spin.setRange(-10.0, 10.0)
        self.drift_u_final_spin.setDecimals(3)
        self.drift_u_final_spin.setSuffix(" mm")
        drift_layout.addRow("u (last ref):", self.drift_u_final_spin)

        drift_btn_row = QHBoxLayout()
        self.apply_drift_btn = QPushButton("Apply Drift Correction")
        self.apply_drift_btn.clicked.connect(self._apply_drift_correction)
        self.apply_drift_btn.setEnabled(False)
        drift_btn_row.addWidget(self.apply_drift_btn)
        self.clear_drift_btn = QPushButton("Clear")
        self.clear_drift_btn.clicked.connect(self._clear_drift_correction)
        self.clear_drift_btn.setEnabled(False)
        drift_btn_row.addWidget(self.clear_drift_btn)
        drift_layout.addRow(drift_btn_row)

        self.drift_status_label = QLabel("")
        self.drift_status_label.setStyleSheet("color: gray; font-size: 9px;")
        drift_layout.addRow(self.drift_status_label)

        right_layout.addWidget(drift_group)

        # Results table
        results_group = QGroupBox("Individual Results")
        results_layout = QVBoxLayout(results_group)

        self.results_table = QTableWidget()
        self.results_table.setColumnCount(13)
        self.results_table.setHorizontalHeaderLabels([
            "Use", "Gantry", "Coll", "Table", "u (mm)", "v (mm)", "2D (mm)",
            "Type", "Dir (°)", "Drift u", "Corr u", "Corr v", "Corr 2D"
        ])
        self.results_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.results_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Fixed)
        self.results_table.setColumnWidth(0, 36)
        self.results_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.results_table.setSelectionMode(QTableWidget.SingleSelection)
        self.results_table.itemSelectionChanged.connect(self._on_selection_changed)
        self.results_table.cellDoubleClicked.connect(self._on_cell_double_clicked)
        self.results_table.itemChanged.connect(self._on_table_item_changed)
        results_layout.addWidget(self.results_table)

        # Edit and recalculate buttons
        edit_btn_layout = QHBoxLayout()
        self.edit_angles_btn = QPushButton("Edit Angles")
        self.edit_angles_btn.clicked.connect(self._edit_selected_angles)
        self.edit_angles_btn.setEnabled(False)
        edit_btn_layout.addWidget(self.edit_angles_btn)

        self.recalc_btn = QPushButton("Recalculate")
        self.recalc_btn.clicked.connect(self._recalculate_selected)
        self.recalc_btn.setEnabled(False)
        edit_btn_layout.addWidget(self.recalc_btn)
        results_layout.addLayout(edit_btn_layout)

        right_layout.addWidget(results_group)

        # Status label
        self.status_label = QLabel("")
        self.status_label.setAlignment(Qt.AlignCenter)
        self.status_label.setStyleSheet("font-size: 14pt; font-weight: bold; padding: 10px;")
        right_layout.addWidget(self.status_label)

        # Add panels to splitter
        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(left_panel)
        splitter.addWidget(right_panel)
        splitter.setSizes([600, 400])
        layout.addWidget(splitter)

    def _get_excursion_radius_mm(self) -> Optional[float]:
        """Return max 2D offset across active results, or None if unavailable."""
        active = self._active_results()
        if not active:
            return None
        return float(np.max([r.offset_2d for r in active]))

    def _display_current_image(self):
        """Refresh the canvas for the currently selected row."""
        row = self.results_table.currentRow()
        if row < 0:
            row = 0
        if not (0 <= row < len(self.current_results)):
            return
        excursion = self._get_excursion_radius_mm() if self.excursion_check.isChecked() else None
        self.canvas.display_result(
            self.current_results[row],
            self.settings['field_width_mm'],
            self.settings['field_height_mm'],
            excursion_radius_mm=excursion,
        )

    def _refresh_canvas(self):
        """Re-render current image when excursion toggle changes."""
        if self.current_results:
            self._display_current_image()

    def _on_machine_changed(self, index):
        sad = self.machine_combo.currentData()
        if sad == 0:
            self.sad_spinbox.setEnabled(True)
        else:
            self.sad_spinbox.setEnabled(False)
            self.sad_spinbox.setValue(sad)

    def _on_field_size_changed(self):
        """Update settings and refresh display when field size spinboxes change."""
        self.settings['field_width_mm'] = self.field_width_spinbox.value()
        self.settings['field_height_mm'] = self.field_height_spinbox.value()
        self._save_settings()
        if self.current_results:
            self._display_current_image()

    def _get_sad(self) -> float:
        sad = self.machine_combo.currentData()
        if sad == 0:
            return float(self.sad_spinbox.value())
        return float(sad)

    def _load_folder(self):
        start_dir = self.settings.get('last_folder') or str(Path.home())
        folder = QFileDialog.getExistingDirectory(self, "Select DICOM Folder", start_dir)
        if not folder:
            return
        self.settings['last_folder'] = folder
        self._save_settings()
        self._analyze_folder(Path(folder))

    def _analyze_folder(self, folder_path: Path):
        """Analyze a folder using current settings."""
        # Create analyzer with current settings
        self.analyzer = WLAnalyzer(
            sad_mm=self.settings['sad_mm'],
            field_width_mm=self.settings['field_width_mm'],
            field_height_mm=self.settings['field_height_mm'],
            pixel_spacing_override=self.settings['pixel_spacing_override'],
            field_threshold=self.settings['field_threshold'],
            bb_search_radius_mm=self.settings['bb_search_radius_mm'],
        )

        progress = QProgressDialog("Analyzing images...", "Cancel", 0, 100, self)
        progress.setWindowModality(Qt.WindowModal)
        progress.setMinimumDuration(0)

        def progress_callback(current, total, name):
            progress.setValue(int(current / total * 100))
            progress.setLabelText(f"Analyzing: {name}")
            QApplication.processEvents()

        self.current_results = self.analyzer.analyze_folder(folder_path, progress_callback)
        progress.close()

        if not self.current_results:
            self._clear_display()
            QMessageBox.warning(self, "No Results", "No valid DICOM images found.")
            return

        self._update_display()

    def _clear_display(self):
        """Reset the results table, image canvas, and summary to an empty state.

        Called when a folder load yields no valid WL images, so stale data
        from a previously loaded folder (e.g. a mis-selected kV-QA phantom
        folder) doesn't linger on screen and get mistaken for the new folder.
        """
        self.excluded_indices.clear()
        self.results_table.setRowCount(0)
        self.canvas.clear()
        self.correction_result = None
        self.view_3d_btn.setEnabled(False)
        for key in self.bb_labels:
            self.bb_labels[key].setText(f"{key}: --")
        self.edit_angles_btn.setEnabled(False)
        self.recalc_btn.setEnabled(False)
        self.calc_bb_btn.setEnabled(False)
        self.export_pdf_action.setEnabled(False)
        self.apply_drift_btn.setEnabled(False)
        self.clear_drift_btn.setEnabled(False)
        self.drift_status_label.setText("")
        self._update_summary_and_status()

    def _update_display(self):
        # Reset exclusions when loading fresh data
        self.excluded_indices.clear()

        # Block signals while populating to avoid spurious itemChanged callbacks
        self.results_table.blockSignals(True)
        self.results_table.setRowCount(len(self.current_results))
        for i, result in enumerate(self.current_results):
            # Col 0: checkbox
            chk = QTableWidgetItem()
            chk.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled)
            chk.setCheckState(Qt.Checked)
            self.results_table.setItem(i, 0, chk)

            self.results_table.setItem(i, 1, QTableWidgetItem(f"{result.gantry_angle:.0f}"))
            self.results_table.setItem(i, 2, QTableWidgetItem(f"{result.collimator_angle:.0f}"))
            self.results_table.setItem(i, 3, QTableWidgetItem(f"{result.table_angle:.0f}"))
            self.results_table.setItem(i, 4, QTableWidgetItem(f"{result.offset_u:.2f}"))
            self.results_table.setItem(i, 5, QTableWidgetItem(f"{result.offset_v:.2f}"))
            self.results_table.setItem(i, 6, QTableWidgetItem(f"{result.offset_2d:.2f}"))
            # Type (col 7) and direction angle (col 8)
            self.results_table.setItem(i, 7, QTableWidgetItem(self._classify_result(result)))
            self.results_table.setItem(i, 8, QTableWidgetItem(
                f"{self._displacement_direction(result.offset_u, result.offset_v):.0f}°"))
            # Drift u (col 9) and BB corrected (cols 10-12)
            self.results_table.setItem(i, 9, QTableWidgetItem("--"))
            self.results_table.setItem(i, 10, QTableWidgetItem("--"))
            self.results_table.setItem(i, 11, QTableWidgetItem("--"))
            self.results_table.setItem(i, 12, QTableWidgetItem("--"))
        self.results_table.blockSignals(False)

        self._update_summary_and_status()

        # Enable edit and drift buttons; reset drift state
        self.edit_angles_btn.setEnabled(True)
        self.recalc_btn.setEnabled(True)
        self.calc_bb_btn.setEnabled(True)
        self.export_pdf_action.setEnabled(True)
        self.apply_drift_btn.setEnabled(True)
        self.clear_drift_btn.setEnabled(False)
        self.drift_status_label.setText("")

        # Auto-detect drift references and duplicate images
        self._auto_detect_drift_and_duplicates()

        # Reset BB correction display
        self.correction_result = None
        self.view_3d_btn.setEnabled(False)
        for key in self.bb_labels:
            self.bb_labels[key].setText(f"{key}: --")

        # Reset bending fine correction state
        self.bending_fine_active = False
        self.apply_bf_btn.blockSignals(True)
        self.apply_bf_btn.setChecked(False)
        self.apply_bf_btn.setText("Apply Bending Fine Correction")
        self.apply_bf_btn.blockSignals(False)
        self.bf_mode_label.setText("RAW DATA")
        self.bf_mode_label.setStyleSheet("font-weight: bold; color: gray; padding: 2px;")
        self.summary_group.setTitle("Summary (Raw Offsets)")

        # Auto-detect bending fine error from baseline image
        self._detect_bending_fine_error()

        if self.current_results:
            self.results_table.selectRow(0)

    def _auto_detect_drift_and_duplicates(self):
        """
        Auto-detect temporal drift references and duplicate/couch images.

        Finds repeated (G, C, T) angle groups — the pair that appears most
        likely represents the pre/post-test reference field.  The one with
        the lower sequence number (earlier in the acquisition) is used as
        u_initial; the higher sequence number as u_final.

        Images that are exact duplicates (identical u, v, and angles) beyond
        the first occurrence are auto-excluded.  A note is shown in the drift
        status label so the user knows what was detected.
        """
        if not self.current_results:
            return

        from collections import defaultdict

        # Group results by rounded angle triple
        angle_groups = defaultdict(list)
        for i, r in enumerate(self.current_results):
            key = (round(r.gantry_angle), round(r.collimator_angle), round(r.table_angle))
            angle_groups[key].append((i, r))

        notes = []

        # --- Drift reference detection ---
        # Find the angle group with the most repeated images (likely the reference field).
        # Prefer G=0/C=0/T=0 if present and has 2+ members.
        ref_group = None
        ref_key = (0, 0, 0)
        if ref_key in angle_groups and len(angle_groups[ref_key]) >= 2:
            ref_group = angle_groups[ref_key]
        else:
            # Fall back to whichever group has the most repeats
            for key, group in angle_groups.items():
                if len(group) >= 2:
                    if ref_group is None or len(group) > len(ref_group):
                        ref_group = group

        if ref_group and len(ref_group) >= 2:
            # Sort by seq_num (acquisition order) if available, else by index
            ref_group_sorted = sorted(ref_group, key=lambda x: (x[1].seq_num or 0, x[0]))
            first_ref = ref_group_sorted[0][1]
            last_ref = ref_group_sorted[-1][1]
            self.drift_u_initial_spin.setValue(first_ref.offset_u)
            self.drift_u_final_spin.setValue(last_ref.offset_u)
            drift = last_ref.offset_u - first_ref.offset_u
            if abs(drift) > 0.005:
                notes.append(f"Drift refs: seq{first_ref.seq_num:02d}→seq{last_ref.seq_num:02d}, "
                              f"u drift={drift:+.3f} mm")
        else:
            # No drift pair found — both spinboxes stay at first result u
            first_u = self.current_results[0].offset_u
            self.drift_u_initial_spin.setValue(first_u)
            self.drift_u_final_spin.setValue(first_u)

        # --- Duplicate detection ---
        # Within each angle group, exclude images whose (u, v) match a previously
        # seen image to within 0.005 mm (same data in two directories).
        self.results_table.blockSignals(True)
        n_dupes = 0
        for key, group in angle_groups.items():
            seen_uv: list[tuple[float, float]] = []
            for idx, r in group:
                uv = (round(r.offset_u, 2), round(r.offset_v, 2))
                if uv in seen_uv:
                    # Duplicate — auto-uncheck
                    self.excluded_indices.add(idx)
                    chk = self.results_table.item(idx, 0)
                    if chk:
                        chk.setCheckState(Qt.Unchecked)
                    for col in range(1, self.results_table.columnCount()):
                        cell = self.results_table.item(idx, col)
                        if cell:
                            cell.setForeground(Qt.gray)
                    n_dupes += 1
                else:
                    seen_uv.append(uv)
        self.results_table.blockSignals(False)

        if n_dupes:
            notes.append(f"{n_dupes} duplicate(s) auto-excluded")

        if notes:
            self.drift_status_label.setText("Auto-detected: " + " | ".join(notes))
            self.drift_status_label.setStyleSheet("color: #004488; font-size: 9px;")

    def _on_table_item_changed(self, item):
        """Handle checkbox toggle in the Use column."""
        if item.column() != 0:
            return
        row = item.row()
        if row < 0 or row >= len(self.current_results):
            return

        checked = item.checkState() == Qt.Checked
        if checked:
            self.excluded_indices.discard(row)
        else:
            self.excluded_indices.add(row)

        # Grey out the row to make exclusion visible
        grey = Qt.gray if not checked else None
        for col in range(1, self.results_table.columnCount()):
            cell = self.results_table.item(row, col)
            if cell:
                if grey:
                    cell.setForeground(Qt.gray)
                else:
                    cell.setForeground(self.results_table.palette().text())

        self._update_summary_and_status()

    def _on_selection_changed(self):
        if self.current_results:
            self._display_current_image()

    def _on_cell_double_clicked(self, row, col):
        """Double-click on a row to edit angles."""
        if col != 0 and 0 <= row < len(self.current_results):
            self._edit_angles_for_row(row)

    def _edit_selected_angles(self):
        """Edit angles for currently selected row."""
        row = self.results_table.currentRow()
        if 0 <= row < len(self.current_results):
            self._edit_angles_for_row(row)

    def _edit_angles_for_row(self, row: int):
        """Show dialog to edit angles for a specific row."""
        result = self.current_results[row]
        dialog = AngleEditDialog(result, self)
        if dialog.exec() == QDialog.Accepted:
            gantry, coll, table = dialog.get_angles()
            result.gantry_angle = gantry
            result.collimator_angle = coll
            result.table_angle = table

            # Update table display (col 0 = checkbox, angles start at col 1)
            self.results_table.item(row, 1).setText(f"{gantry:.0f}")
            self.results_table.item(row, 2).setText(f"{coll:.0f}")
            self.results_table.item(row, 3).setText(f"{table:.0f}")

            # Update image display
            self._display_current_image()

    def _recalculate_selected(self):
        """Recalculate the selected result with updated collimator angle."""
        row = self.results_table.currentRow()
        if 0 <= row < len(self.current_results):
            result = self.current_results[row]

            # Re-find field center with new collimator angle
            field = self.analyzer.find_field_center(
                result.image_array, result.pixel_spacing, result.collimator_angle)
            bb_center = self.analyzer.find_bb_center(
                result.image_array, field, result.pixel_spacing)

            # Update result
            result.field_center = (field['center_row'], field['center_col'])
            result.bb_center = bb_center
            result.field_corners = field.get('corners', [])

            offset_row = (bb_center[0] - field['center_row']) * result.pixel_spacing
            offset_col = (bb_center[1] - field['center_col']) * result.pixel_spacing
            result.offset_u = offset_col
            result.offset_v = offset_row
            result.offset_2d = np.sqrt(result.offset_u**2 + result.offset_v**2)

            # Update display (col 0 = checkbox, offsets start at col 4)
            if self.bending_fine_active:
                bf_u = result.offset_u - self.bending_fine_error_u
                bf_v = result.offset_v - self.bending_fine_error_v
                bf_2d = float(np.sqrt(bf_u**2 + bf_v**2))
                result.bending_fine_u = bf_u
                result.bending_fine_v = bf_v
                result.bending_fine_2d = bf_2d
                self.results_table.item(row, 4).setText(f"{bf_u:.2f}")
                self.results_table.item(row, 5).setText(f"{bf_v:.2f}")
                self.results_table.item(row, 6).setText(f"{bf_2d:.2f}")
                disp_u, disp_v = bf_u, bf_v
            else:
                self.results_table.item(row, 4).setText(f"{result.offset_u:.2f}")
                self.results_table.item(row, 5).setText(f"{result.offset_v:.2f}")
                self.results_table.item(row, 6).setText(f"{result.offset_2d:.2f}")
                disp_u, disp_v = result.offset_u, result.offset_v
            # Update Type and Dir columns
            self.results_table.item(row, 7).setText(self._classify_result(result))
            self.results_table.item(row, 8).setText(
                f"{self._displacement_direction(disp_u, disp_v):.0f}°")

            self._update_summary_and_status()

            # Update image
            self._display_current_image()

    @staticmethod
    def _classify_result(result) -> str:
        """Return 'G', 'C', 'T', 'Ref', or 'Mix' based on non-zero angles."""
        g = round(result.gantry_angle) % 360 != 0
        c = round(result.collimator_angle) % 360 != 0
        t = round(result.table_angle) % 360 != 0
        if not g and not c and not t:
            return "Ref"
        if g and not c and not t:
            return "G"
        if not g and c and not t:
            return "C"
        if not g and not c and t:
            return "T"
        return "Mix"

    @staticmethod
    def _displacement_direction(u: float, v: float) -> float:
        """Return the compass bearing (0-360°) of the (u,v) displacement vector.
        0° = pure +u (left on EPID at G0), 90° = pure +v (inferior)."""
        angle = float(np.degrees(np.arctan2(v, u)))
        return angle % 360.0

    def _open_3d_view(self):
        """Open the 3D isocenter analysis dialog."""
        if not self.correction_result:
            QMessageBox.information(self, "BB Correction Required",
                                    "Run BB correction first to populate the 3D view.")
            return
        active_indices = [i for i in range(len(self.current_results))
                          if i not in self.excluded_indices]
        active = [self.current_results[i] for i in active_indices]
        dlg = Isocenter3DViewDialog(
            results=active,
            correction_result=self.correction_result,
            bending_fine_active=self.bending_fine_active,
            bending_fine_error_u=self.bending_fine_error_u,
            bending_fine_error_v=self.bending_fine_error_v,
            parent=self,
        )
        dlg.show()

    def _detect_bending_fine_error(self):
        """Find earliest G=0, C=0, T=0 image and store its offsets as BF error."""
        candidates = [
            r for r in self.current_results
            if round(r.gantry_angle) == 0
            and round(r.collimator_angle) == 0
            and round(r.table_angle) == 0
        ]
        if not candidates:
            self.bf_lr_label.setText("L-R (u): -- (no G0/C0/T0 found)")
            self.bf_gt_label.setText("G-T (v): --")
            self.bending_fine_error_u = 0.0
            self.bending_fine_error_v = 0.0
            self.apply_bf_btn.setEnabled(False)
            return

        baseline = min(candidates, key=lambda r: (r.seq_num, 0))
        self.bending_fine_error_u = baseline.offset_u
        self.bending_fine_error_v = baseline.offset_v
        self.bf_lr_label.setText(f"L-R (u): {self.bending_fine_error_u:+.3f} mm")
        self.bf_gt_label.setText(f"G-T (v): {self.bending_fine_error_v:+.3f} mm")
        self.apply_bf_btn.setEnabled(True)

    def _on_bending_fine_toggled(self, checked: bool):
        """Apply or remove the bending fine correction across all results."""
        self.bending_fine_active = checked
        if checked:
            self._apply_bending_fine_to_table()
            self.bf_mode_label.setText("BENDING FINE CORRECTED")
            self.bf_mode_label.setStyleSheet(
                "font-weight: bold; color: white; background-color: #2060A0; "
                "padding: 3px; border-radius: 3px;")
            self.summary_group.setTitle("Summary (Bending Fine Corrected)")
            self.apply_bf_btn.setText("Clear Bending Fine Correction")
        else:
            self._restore_raw_to_table()
            self.bf_mode_label.setText("RAW DATA")
            self.bf_mode_label.setStyleSheet(
                "font-weight: bold; color: gray; padding: 2px;")
            self.summary_group.setTitle("Summary (Raw Offsets)")
            self.apply_bf_btn.setText("Apply Bending Fine Correction")

        self._update_summary_and_status()

        # Invalidate BB correction — inputs have changed
        self.correction_result = None
        self.view_3d_btn.setEnabled(False)
        for key in self.bb_labels:
            self.bb_labels[key].setText(f"{key}: --")
        self.results_table.blockSignals(True)
        for i in range(len(self.current_results)):
            for col in range(10, 13):
                item = self.results_table.item(i, col)
                if item:
                    item.setText("--")
                    item.setBackground(self.results_table.palette().base())
        self.results_table.blockSignals(False)

    def _apply_bending_fine_to_table(self):
        """Write BF-corrected u/v/2D into table columns 4-6 and update Dir (col 8)."""
        self.results_table.blockSignals(True)
        for i, result in enumerate(self.current_results):
            bf_u = result.offset_u - self.bending_fine_error_u
            bf_v = result.offset_v - self.bending_fine_error_v
            bf_2d = float(np.sqrt(bf_u**2 + bf_v**2))
            result.bending_fine_u = bf_u
            result.bending_fine_v = bf_v
            result.bending_fine_2d = bf_2d
            for col, val in [(4, bf_u), (5, bf_v), (6, bf_2d)]:
                item = self.results_table.item(i, col)
                if item:
                    item.setText(f"{val:.2f}")
            item_dir = self.results_table.item(i, 8)
            if item_dir:
                item_dir.setText(f"{self._displacement_direction(bf_u, bf_v):.0f}°")
        self.results_table.blockSignals(False)

    def _restore_raw_to_table(self):
        """Restore table columns 4-6 to raw offsets and clear BF attributes."""
        self.results_table.blockSignals(True)
        for i, result in enumerate(self.current_results):
            result.bending_fine_u = None
            result.bending_fine_v = None
            result.bending_fine_2d = None
            for col, val in [(4, result.offset_u), (5, result.offset_v), (6, result.offset_2d)]:
                item = self.results_table.item(i, col)
                if item:
                    item.setText(f"{val:.2f}")
            item_dir = self.results_table.item(i, 8)
            if item_dir:
                item_dir.setText(f"{self._displacement_direction(result.offset_u, result.offset_v):.0f}°")
        self.results_table.blockSignals(False)

    def _apply_drift_correction(self):
        """Apply linear temporal drift correction to the u offset of all results."""
        if not self.current_results:
            return
        u_initial = self.drift_u_initial_spin.value()
        u_final = self.drift_u_final_spin.value()
        manager = DriftCorrectionManager(u_initial, u_final)
        manager.apply_to_results(self.current_results)

        # Update Drift u column (col 9) in the table
        self.results_table.blockSignals(True)
        for i, result in enumerate(self.current_results):
            item = self.results_table.item(i, 9)
            if item:
                item.setText(f"{result.drift_corrected_u:.2f}")
        self.results_table.blockSignals(False)

        drift = u_final - u_initial
        self.drift_status_label.setText(
            f"Applied: total drift = {drift:+.3f} mm  "
            f"(BB correction will use Drift u)"
        )
        self.drift_status_label.setStyleSheet(
            "color: #005500; font-size: 9px; font-weight: bold;"
        )
        self.clear_drift_btn.setEnabled(True)

    def _clear_drift_correction(self):
        """Remove drift correction from all results."""
        for result in self.current_results:
            result.drift_corrected_u = None
        self.results_table.blockSignals(True)
        for i in range(len(self.current_results)):
            item = self.results_table.item(i, 9)
            if item:
                item.setText("--")
        self.results_table.blockSignals(False)
        self.drift_status_label.setText("")
        self.drift_status_label.setStyleSheet("color: gray; font-size: 9px;")
        self.clear_drift_btn.setEnabled(False)

    def _calculate_bb_correction(self):
        """Calculate BB position using least squares optimization."""
        if not self.current_results:
            return

        # Use only active (non-excluded) results
        active_indices = [i for i in range(len(self.current_results))
                          if i not in self.excluded_indices]
        active = [self.current_results[i] for i in active_indices]

        if not active:
            QMessageBox.warning(self, "No Data", "All images are excluded.")
            return

        # Auto-apply drift correction if it has not been applied yet and the
        # spinbox values indicate a non-zero drift.
        drift_already_applied = any(r.drift_corrected_u is not None
                                    for r in self.current_results)
        if not drift_already_applied:
            u_initial = self.drift_u_initial_spin.value()
            u_final = self.drift_u_final_spin.value()
            if abs(u_final - u_initial) > 0.005:
                manager = DriftCorrectionManager(u_initial, u_final)
                manager.apply_to_results(self.current_results)
                drift = u_final - u_initial
                self.results_table.blockSignals(True)
                for i, result in enumerate(self.current_results):
                    item = self.results_table.item(i, 9)
                    if item:
                        item.setText(f"{result.drift_corrected_u:.2f}")
                self.results_table.blockSignals(False)
                self.drift_status_label.setText(
                    f"Auto-applied drift = {drift:+.3f} mm before BB correction"
                )
                self.drift_status_label.setStyleSheet(
                    "color: #005500; font-size: 9px; font-weight: bold;"
                )
                self.clear_drift_btn.setEnabled(True)

        # Refresh active list (drift_corrected_u may now be set)
        active = [self.current_results[i] for i in active_indices]

        # Use drift-corrected u if available, otherwise raw u.
        # Subtract bending fine error if that correction is active.
        drift_active = any(r.drift_corrected_u is not None for r in active)
        measurements = []
        for r in active:
            du_raw = r.drift_corrected_u if r.drift_corrected_u is not None else r.offset_u
            dv_raw = r.offset_v
            if self.bending_fine_active:
                du = du_raw - self.bending_fine_error_u
                dv = dv_raw - self.bending_fine_error_v
            else:
                du = du_raw
                dv = dv_raw
            measurements.append(WLMeasurement(
                gantry_deg=r.gantry_angle,
                collimator_deg=r.collimator_angle,
                couch_deg=r.table_angle,
                du=du,
                dv=dv,
            ))

        try:
            self.correction_result = find_bb_position(measurements)

            u_src = " (drift-corrected u)" if drift_active else ""
            self.bb_labels["BB X (Lateral)"].setText(
                f"BB X (Lateral): {self.correction_result.bb_x:.3f} mm{u_src}")
            self.bb_labels["BB Y (Longitudinal)"].setText(
                f"BB Y (Longitudinal): {self.correction_result.bb_y:.3f} mm")
            self.bb_labels["BB Z (Vertical)"].setText(
                f"BB Z (Vertical): {self.correction_result.bb_z:.3f} mm")
            self.bb_labels["BB 3D Magnitude"].setText(
                f"BB 3D Magnitude: {self.correction_result.bb_3d:.3f} mm")
            self.bb_labels["Mean Residual"].setText(
                f"Mean Residual: {self.correction_result.mean_residual_2d:.3f} mm")
            self.bb_labels["Isocenter Walk"].setText(
                f"Isocenter Walk: {self.correction_result.max_residual_2d:.3f} mm")

            # Clear all BB-corrected columns (cols 10-12) first
            for i in range(len(self.current_results)):
                for col in range(10, 13):
                    item = self.results_table.item(i, col)
                    if item:
                        item.setText("--")
                        item.setBackground(self.results_table.palette().base())

            # Fill in corrected values for active rows only
            for j, table_row in enumerate(active_indices):
                res_u = self.correction_result.residuals_u[j]
                res_v = self.correction_result.residuals_v[j]
                res_2d = self.correction_result.residuals_2d[j]

                self.results_table.item(table_row, 10).setText(f"{res_u:.2f}")
                self.results_table.item(table_row, 11).setText(f"{res_v:.2f}")
                self.results_table.item(table_row, 12).setText(f"{res_2d:.2f}")

                # Color code corrected columns based on residual
                if res_2d > 1.0:
                    for col in range(10, 13):
                        self.results_table.item(table_row, col).setBackground(Qt.red)
                elif res_2d > 0.5:
                    for col in range(10, 13):
                        self.results_table.item(table_row, col).setBackground(Qt.yellow)
                else:
                    for col in range(10, 13):
                        self.results_table.item(table_row, col).setBackground(Qt.green)

            self.view_3d_btn.setEnabled(True)

            # Update status based on corrected isocenter radius
            iso_radius = self.correction_result.max_residual_2d
            if iso_radius <= 1.0:
                self.status_label.setText(f"Isocenter Walk: {iso_radius:.2f} mm (BB corrected)")
                self.status_label.setStyleSheet(
                    "font-size: 14pt; font-weight: bold; padding: 10px; "
                    "background-color: #90EE90; color: #006400;")
            else:
                self.status_label.setText(f"Isocenter Walk: {iso_radius:.2f} mm (BB corrected)")
                self.status_label.setStyleSheet(
                    "font-size: 14pt; font-weight: bold; padding: 10px; "
                    "background-color: #FFB6C1; color: #8B0000;")

        except Exception as e:
            QMessageBox.warning(self, "Calculation Error", f"Failed to calculate BB position: {e}")

    def _export_pdf_report(self):
        """Export analysis results to a PDF report."""
        if not self.current_results:
            QMessageBox.warning(self, "No Data", "No analysis results to export.")
            return

        if not REPORTLAB_AVAILABLE:
            QMessageBox.warning(
                self, "Missing Dependency",
                "PDF export requires the reportlab library.\n\n"
                "Install it with: pip install reportlab"
            )
            return

        # Ask for physicist name and machine name
        physicist_dialog = QDialog(self)
        physicist_dialog.setWindowTitle("Report Sign-off")
        physicist_dialog.setMinimumWidth(420)
        dlg_layout = QFormLayout(physicist_dialog)
        physicist_edit = QLineEdit(self.settings.get('last_physicist', 'Howard W Salmon, PhD, AUD, DABR, RSO'))
        dlg_layout.addRow("Physicist:", physicist_edit)
        machine_edit = QLineEdit(self.settings.get('last_machine', ''))
        machine_edit.setPlaceholderText("e.g. Elekta Versa HD #1")
        dlg_layout.addRow("Machine:", machine_edit)
        dlg_btns = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        dlg_btns.accepted.connect(physicist_dialog.accept)
        dlg_btns.rejected.connect(physicist_dialog.reject)
        dlg_layout.addRow(dlg_btns)
        if physicist_dialog.exec() != QDialog.Accepted:
            return
        physicist_name = physicist_edit.text().strip() or "Howard W Salmon, PhD, AUD, DABR, RSO"
        machine_name = machine_edit.text().strip()
        self.settings['last_physicist'] = physicist_name
        self.settings['last_machine'] = machine_name
        self._save_settings()

        # Get save file name
        default_name = f"WL_Report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
        start_dir = self.settings.get('last_folder') or str(Path.home())
        file_path, _ = QFileDialog.getSaveFileName(
            self, "Save PDF Report",
            str(Path(start_dir) / default_name),
            "PDF Files (*.pdf)"
        )
        if not file_path:
            return

        try:
            self._generate_pdf_report(file_path, physicist_name, machine_name)
            QMessageBox.information(
                self, "Export Complete",
                f"PDF report saved to:\n{file_path}"
            )
        except Exception as e:
            QMessageBox.warning(self, "Export Error", f"Failed to export PDF: {e}")

    def _generate_pdf_report(self, file_path: str, physicist_name: str = "Howard W Salmon, PhD, AUD, DABR, RSO",
                             machine_name: str = ""):
        """Generate the PDF report document."""
        doc = SimpleDocTemplate(
            file_path,
            pagesize=letter,
            rightMargin=0.5*inch,
            leftMargin=0.5*inch,
            topMargin=0.5*inch,
            bottomMargin=0.5*inch
        )

        styles = getSampleStyleSheet()
        title_style = ParagraphStyle(
            'CustomTitle',
            parent=styles['Heading1'],
            fontSize=16,
            spaceAfter=4,
            alignment=1
        )
        heading_style = ParagraphStyle(
            'CustomHeading',
            parent=styles['Heading2'],
            fontSize=11,
            spaceBefore=8,
            spaceAfter=4
        )
        normal_style = ParagraphStyle(
            'Normal2', parent=styles['Normal'], fontSize=9, leading=13
        )
        small_style = ParagraphStyle(
            'Small',
            parent=styles['Normal'],
            fontSize=7.5,
            leading=10,
            textColor=colors.HexColor('#444444')
        )
        italic_style = ParagraphStyle(
            'Italic',
            parent=styles['Normal'],
            fontSize=9,
            leading=11,
            fontName='Helvetica-Oblique'
        )

        elements = []
        active_results = self._active_results()
        active_offsets = [r.offset_2d for r in active_results]
        report_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        n_active = len(active_results)

        # ── Title ────────────────────────────────────────────────────────────
        elements.append(Paragraph("Winston-Lutz Analysis Report", title_style))
        elements.append(Paragraph("Radiation Isocenter Verification — AAPM TG-142", italic_style))
        elements.append(Spacer(1, 5))

        # Report metadata
        meta_data = [
            ["Date:", report_time, "Physicist:", physicist_name],
            ["Machine:", machine_name or "—", "Images Used:", str(n_active)],
        ]
        meta_table = Table(meta_data, colWidths=[1*inch, 2.8*inch, 1*inch, 2.7*inch])
        meta_table.setStyle(TableStyle([
            ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
            ('FONTNAME', (2, 0), (2, -1), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 9),
            ('VALIGN', (0, 0), (-1, -1), 'TOP'),
            ('TOPPADDING', (0, 0), (-1, -1), 3),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
            ('LINEBELOW', (0, -1), (-1, -1), 0.5, colors.grey),
        ]))
        elements.append(meta_table)
        elements.append(Spacer(1, 6))

        # ── Method Description ───────────────────────────────────────────────
        elements.append(Paragraph("Method", heading_style))
        method_text = (
            "The Winston-Lutz test verifies coincidence of the radiation field isocenter with the "
            "mechanical isocenter (ball-bearing phantom). DICOM RTIMAGE portal images were acquired "
            "at multiple gantry, collimator, and couch angles. For each image the radiation field "
            "center was located by edge detection and the BB center by peak signal intensity. "
            "The 2D offset (u: cross-plane, v: in-plane) was computed at isocenter. A 3D BB "
            "position was then estimated by least-squares optimization (IEC 61217) to separate "
            "a static BB displacement from true isocenter walk (residual after BB correction). "
            "Pass criterion: isocenter walk ≤ 1.0 mm (AAPM TG-142)."
        )
        elements.append(Paragraph(method_text, normal_style))
        elements.append(Spacer(1, 4))

        ref_text = (
            "<b>References:</b> (1) Ezzell et al., <i>AAPM TG-142</i>, Med. Phys. 36(9):4197, 2009. "
            "(2) Winston &amp; Lutz, <i>Int. J. Radiat. Oncol. Biol. Phys.</i> 14(2):373, 1988. "
            "(3) Winkler et al., <i>Strahlenther. Onkol.</i> 179(5):316, 2003. "
            "(4) Du et al., <i>J. Appl. Clin. Med. Phys.</i> 11(4):3420, 2010."
        )
        elements.append(Paragraph(ref_text, small_style))
        elements.append(Spacer(1, 6))

        # ── Analysis Settings ────────────────────────────────────────────────
        elements.append(Paragraph("Analysis Settings", heading_style))
        settings_data = [
            ["Parameter", "Value"],
            ["Field Size", f"{self.settings['field_width_mm']:.1f} \u00d7 {self.settings['field_height_mm']:.1f} mm"],
            ["SAD", f"{self.settings['sad_mm']} mm"],
            ["BB Search Radius", f"{self.settings['bb_search_radius_mm']:.1f} mm"],
            ["Pixel Spacing", f"{self.settings['pixel_spacing_override']:.3f} mm/px (override)"
             if self.settings['pixel_spacing_override']
             else f"{active_results[0].pixel_spacing:.3f} mm/px (from DICOM)"],
        ]
        settings_table = Table(settings_data, colWidths=[2.5*inch, 2*inch])
        settings_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#404040')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 8),
            ('TOPPADDING', (0, 0), (-1, -1), 3),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
            ('BACKGROUND', (0, 1), (-1, -1), colors.HexColor('#F5F5F5')),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
        ]))
        elements.append(settings_table)
        elements.append(Spacer(1, 6))

        # ── Bending Fine Correction ───────────────────────────────────────────
        if self.bending_fine_active:
            elements.append(Paragraph("Bending Fine Correction Applied", heading_style))
            bf_text = (
                f"A static focal spot displacement was identified from the baseline "
                f"(G=0°, C=0°, T=0°) image and subtracted from all measurements prior "
                f"to analysis. Calculated error — L-R (u): "
                f"<b>{self.bending_fine_error_u:+.3f} mm</b>, "
                f"G-T (v): <b>{self.bending_fine_error_v:+.3f} mm</b>. "
                f"All offsets and isocenter calculations below reflect bending-fine-corrected values."
            )
            elements.append(Paragraph(bf_text, normal_style))
            elements.append(Spacer(1, 6))

        # ── BB Correction Results ─────────────────────────────────────────────
        if self.correction_result:
            elements.append(Paragraph("BB Position Correction (IEC 61217)", heading_style))
            iso_radius = self.correction_result.max_residual_2d
            iso_color = colors.HexColor('#C8F0C8') if iso_radius <= 1.0 else colors.HexColor('#F0C8C8')
            bb_data = [
                ["Metric", "Value"],
                ["BB X — Lateral (IEC)", f"{self.correction_result.bb_x:.3f} mm"],
                ["BB Y — Longitudinal (IEC)", f"{self.correction_result.bb_y:.3f} mm"],
                ["BB Z — Vertical (IEC)", f"{self.correction_result.bb_z:.3f} mm"],
                ["BB 3D Displacement", f"{self.correction_result.bb_3d:.3f} mm"],
                ["Mean Residual (Corrected)", f"{self.correction_result.mean_residual_2d:.3f} mm"],
                ["Isocenter Walk (Max Residual)", f"{self.correction_result.max_residual_2d:.3f} mm"],
            ]
            bb_table = Table(bb_data, colWidths=[2.8*inch, 2*inch])
            bb_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#404040')),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, -1), 8),
                ('TOPPADDING', (0, 0), (-1, -1), 3),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
                ('BACKGROUND', (0, 1), (-1, -2), colors.HexColor('#F5F5F5')),
                ('BACKGROUND', (0, -1), (-1, -1), iso_color),
                ('FONTNAME', (0, -1), (-1, -1), 'Helvetica-Bold'),
                ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
            ]))
            elements.append(bb_table)
            elements.append(Spacer(1, 6))

        # Page break — individual results table and images go on page 2
        elements.append(PageBreak())

        # Individual results table — active images only
        elements.append(Paragraph("Individual Image Results", heading_style))

        drift_active_pdf = any(r.drift_corrected_u is not None for r in active_results)

        if self.correction_result and drift_active_pdf:
            results_header = ["G", "C", "T", "Type", "u (mm)", "v (mm)", "2D (mm)",
                               "Drift u", "Corr u", "Corr v", "Corr 2D"]
            col_widths = [0.38*inch, 0.38*inch, 0.38*inch, 0.38*inch,
                          0.55*inch, 0.55*inch, 0.55*inch,
                          0.55*inch, 0.55*inch, 0.55*inch, 0.55*inch]
        elif self.correction_result:
            results_header = ["G", "C", "T", "Type", "u (mm)", "v (mm)", "2D (mm)",
                               "Corr u", "Corr v", "Corr 2D"]
            col_widths = [0.42*inch, 0.42*inch, 0.42*inch, 0.42*inch,
                          0.62*inch, 0.62*inch, 0.62*inch,
                          0.62*inch, 0.62*inch, 0.62*inch]
        elif drift_active_pdf:
            results_header = ["G", "C", "T", "Type", "u (mm)", "v (mm)", "2D (mm)", "Drift u"]
            col_widths = [0.45*inch, 0.45*inch, 0.45*inch, 0.45*inch,
                          0.7*inch, 0.7*inch, 0.7*inch, 0.7*inch]
        else:
            results_header = ["G", "C", "T", "Type", "u (mm)", "v (mm)", "2D (mm)"]
            col_widths = [0.5*inch, 0.5*inch, 0.5*inch, 0.5*inch,
                          0.85*inch, 0.85*inch, 0.85*inch]

        results_data = [results_header]
        row_colors = []

        for j, result in enumerate(active_results):
            if self.bending_fine_active and result.bending_fine_u is not None:
                disp_u = result.bending_fine_u
                disp_v = result.bending_fine_v
                disp_2d = result.bending_fine_2d
            else:
                disp_u = result.offset_u
                disp_v = result.offset_v
                disp_2d = result.offset_2d
            row = [
                f"{result.gantry_angle:.0f}",
                f"{result.collimator_angle:.0f}",
                f"{result.table_angle:.0f}",
                self._classify_result(result),
                f"{disp_u:.2f}",
                f"{disp_v:.2f}",
                f"{disp_2d:.2f}",
            ]
            if drift_active_pdf:
                du_corr = result.drift_corrected_u
                row.append(f"{du_corr:.2f}" if du_corr is not None else "--")

            if self.correction_result:
                res_2d = self.correction_result.residuals_2d[j]
                row.extend([
                    f"{self.correction_result.residuals_u[j]:.2f}",
                    f"{self.correction_result.residuals_v[j]:.2f}",
                    f"{res_2d:.2f}",
                ])
                if res_2d > 1.0:
                    row_colors.append(colors.lightcoral)
                elif res_2d > 0.5:
                    row_colors.append(colors.lightyellow)
                else:
                    row_colors.append(colors.lightgreen)
            else:
                row_colors.append(None)

            results_data.append(row)

        results_table = Table(results_data, colWidths=col_widths)

        # BB-corrected columns start at PDF col 8 (with drift) or 7 (without drift)
        # (G, C, T, Type, u, v, 2D = 7 cols; Drift u shifts correction start by 1)
        bb_col_start = 8 if drift_active_pdf else 7
        table_style = [
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#404040')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 8),
            ('TOPPADDING', (0, 0), (-1, -1), 3),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1),
             [colors.HexColor('#FFFFFF'), colors.HexColor('#F0F0F0')]),
        ]

        if self.correction_result:
            for j, row_color in enumerate(row_colors):
                if row_color:
                    table_style.append(
                        ('BACKGROUND', (bb_col_start, j+1), (-1, j+1), row_color)
                    )
        else:
            for j, row_color in enumerate(row_colors):
                if row_color:
                    table_style.append(('BACKGROUND', (5, j+1), (5, j+1), row_color))

        results_table.setStyle(TableStyle(table_style))
        elements.append(results_table)
        elements.append(Spacer(1, 8))

        # ── Pass / Fail verdict ───────────────────────────────────────────────
        if self.correction_result:
            iso_radius = self.correction_result.max_residual_2d
            verdict_metric = f"Isocenter Walk (BB Corrected): {iso_radius:.2f} mm"
        else:
            iso_radius = float(np.max(active_offsets))
            verdict_metric = f"Max 2D Offset: {iso_radius:.2f} mm"

        verdict_color = colors.HexColor('#1a7a1a') if iso_radius <= 1.0 else colors.HexColor('#a00000')
        verdict_bg = colors.HexColor('#C8F0C8') if iso_radius <= 1.0 else colors.HexColor('#F0C8C8')
        verdict_word = "PASS" if iso_radius <= 1.0 else "FAIL"
        verdict_style = ParagraphStyle(
            'Verdict', parent=styles['Normal'],
            fontSize=14, fontName='Helvetica-Bold',
            textColor=verdict_color, alignment=1
        )
        verdict_table = Table(
            [[Paragraph(f"{verdict_word} — {verdict_metric}", verdict_style)]],
            colWidths=[7.5*inch]
        )
        verdict_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, -1), verdict_bg),
            ('BOX', (0, 0), (-1, -1), 1, verdict_color),
            ('TOPPADDING', (0, 0), (-1, -1), 6),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
        ]))
        elements.append(verdict_table)
        elements.append(Spacer(1, 6))

        # ── Image Visualization — images flow across pages as needed ──────────
        elements.append(PageBreak())
        elements.append(Paragraph("Image Analysis Visualization", heading_style))
        if self.correction_result:
            corr_note = " * = BB-corrected residual."
        elif self.bending_fine_active:
            corr_note = " † = Bending-fine-corrected offset."
        else:
            corr_note = ""
        if self.bending_fine_active and all(r.bending_fine_2d is not None for r in active_results):
            pdf_excursion_mm = float(np.max([r.bending_fine_2d for r in active_results]))
        else:
            pdf_excursion_mm = float(np.max([r.offset_2d for r in active_results]))
        elements.append(Paragraph(
            "Green cross = radiation field center | Red cross = BB center | "
            f"Orange circle = BB excursion range ({pdf_excursion_mm:.2f} mm). "
            f"Images zoomed to field size with 20% margin.{corr_note}",
            small_style))
        elements.append(Spacer(1, 4))

        n_images = len(active_results)
        n_cols = min(4, n_images)
        # Render all images in one figure; rows flow naturally across pages
        n_rows = (n_images + n_cols - 1) // n_cols
        row_h = 2.0  # inches per row

        fig = Figure(figsize=(7.5, row_h * n_rows), dpi=100)

        for i, result in enumerate(active_results):
            ax = fig.add_subplot(n_rows, n_cols, i + 1)
            ax.imshow(result.image_array, cmap='gray')
            ax.plot(result.field_center[1], result.field_center[0],
                    'g+', markersize=8, markeredgewidth=1.5)
            ax.plot(result.bb_center[1], result.bb_center[0],
                    'r+', markersize=8, markeredgewidth=1.5)
            excursion_px = pdf_excursion_mm / result.pixel_spacing
            ax.add_patch(plt.Circle(
                (result.field_center[1], result.field_center[0]),
                excursion_px,
                fill=False, color='orange', linewidth=0.8, linestyle='-',
            ))
            field_half_w_px = self.settings['field_width_mm'] / result.pixel_spacing / 2 * 1.2
            field_half_h_px = self.settings['field_height_mm'] / result.pixel_spacing / 2 * 1.2
            fc_row, fc_col = result.field_center
            ax.set_xlim(fc_col - field_half_w_px, fc_col + field_half_w_px)
            ax.set_ylim(fc_row + field_half_h_px, fc_row - field_half_h_px)
            if self.correction_result:
                disp = self.correction_result.residuals_2d[i]
                disp_label = f"{disp:.2f} mm*"
            elif self.bending_fine_active and result.bending_fine_2d is not None:
                disp_label = f"{result.bending_fine_2d:.2f} mm†"
            else:
                disp_label = f"{result.offset_2d:.2f} mm"
            offset_label = (f"G{result.gantry_angle:.0f} C{result.collimator_angle:.0f} "
                            f"T{result.table_angle:.0f}\n{disp_label}")
            ax.set_title(offset_label, fontsize=6.5)
            ax.axis('off')

        fig.tight_layout(pad=0.4)
        buf = BytesIO()
        fig.savefig(buf, format='png', bbox_inches='tight', dpi=150)
        buf.seek(0)
        plt.close(fig)

        elements.append(Image(buf, width=7.5*inch, height=row_h * n_rows * inch))
        elements.append(Spacer(1, 10))

        # ── Electronic Signature ──────────────────────────────────────────────
        sig_style = ParagraphStyle(
            'Sig', parent=styles['Normal'], fontSize=9, leading=14
        )
        sig_line = Table(
            [[Paragraph(
                f"Electronically reviewed and approved by: <b>{physicist_name}</b><br/>"
                f"Date/Time: {report_time}<br/>"
                "This report was generated by the Winston-Lutz Analysis Suite and reviewed "
                "by the physicist named above in accordance with institutional QA procedures.",
                sig_style
            )]],
            colWidths=[7.5*inch]
        )
        sig_line.setStyle(TableStyle([
            ('BOX', (0, 0), (-1, -1), 0.5, colors.grey),
            ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor('#F8F8F8')),
            ('TOPPADDING', (0, 0), (-1, -1), 8),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
            ('LEFTPADDING', (0, 0), (-1, -1), 10),
        ]))
        elements.append(sig_line)

        # Build PDF
        doc.build(elements)


class Isocenter3DViewDialog(QDialog):
    """3D isometric view of WL analysis results with component breakdown."""

    _TYPE_COLORS = {
        "G":   "#2060D0",
        "C":   "#20A040",
        "T":   "#E06020",
        "Ref": "#909090",
        "Mix": "#A020A0",
    }
    _TYPE_LABELS = {
        "G":   "Gantry rotation",
        "C":   "Collimator rotation",
        "T":   "Table rotation",
        "Ref": "Baseline G0/C0/T0",
        "Mix": "Mixed angles",
    }

    def __init__(self, results, correction_result, bending_fine_active,
                 bending_fine_error_u, bending_fine_error_v, parent=None):
        super().__init__(parent)
        self.setWindowTitle("3D Isocenter Analysis")
        self.setMinimumSize(1150, 700)
        self.results = results
        self.correction_result = correction_result
        self.bending_fine_active = bending_fine_active
        self.bending_fine_error_u = bending_fine_error_u
        self.bending_fine_error_v = bending_fine_error_v
        self._setup_ui()
        self._render()

    # ── helpers ──────────────────────────────────────────────────────────────

    @staticmethod
    def _classify(result) -> str:
        g = round(result.gantry_angle) % 360 != 0
        c = round(result.collimator_angle) % 360 != 0
        t = round(result.table_angle) % 360 != 0
        if not g and not c and not t:
            return "Ref"
        if g and not c and not t:
            return "G"
        if not g and c and not t:
            return "C"
        if not g and not c and t:
            return "T"
        return "Mix"

    def _effective_offsets(self, result):
        """Return (u, v) after drift and optional BF correction."""
        u = result.drift_corrected_u if result.drift_corrected_u is not None else result.offset_u
        v = result.offset_v
        if self.bending_fine_active:
            u -= self.bending_fine_error_u
            v -= self.bending_fine_error_v
        return float(u), float(v)

    @staticmethod
    def _back_project(u: float, v: float, gantry_deg: float) -> tuple:
        """Approximate back-projection of EPID (u,v) to IEC 3D room coordinates.
        At gantry G: u-axis maps to (cos G, 0, sin G) in XYZ, v-axis maps to Y."""
        G = np.radians(gantry_deg)
        return float(u * np.cos(G)), float(v), float(u * np.sin(G))

    _TYPE_FULL = {
        "G":   "Gantry Sag/Flex",
        "C":   "Collimator Walk",
        "T":   "Table Eccentricity",
        "Ref": "Baseline",
        "Mix": "Mixed",
    }

    # ── UI setup ─────────────────────────────────────────────────────────────

    def _setup_ui(self):
        layout = QHBoxLayout(self)

        # ── Left: 3D canvas + toolbar ──────────────────────────────────────
        plot_panel = QWidget()
        plot_layout = QVBoxLayout(plot_panel)
        self.fig3d = Figure(figsize=(7, 6), dpi=100)
        self.canvas3d = FigureCanvas(self.fig3d)
        toolbar = NavigationToolbar(self.canvas3d, self)
        plot_layout.addWidget(toolbar)
        plot_layout.addWidget(self.canvas3d)
        layout.addWidget(plot_panel, stretch=3)

        # ── Right: analysis panel ──────────────────────────────────────────
        right = QWidget()
        right_layout = QVBoxLayout(right)

        # Walk contribution bar chart
        contrib_group = QGroupBox("Isocenter Walk Contribution by Motion Axis")
        contrib_layout = QVBoxLayout(contrib_group)
        self.fig_contrib = Figure(figsize=(4, 2.2), dpi=90)
        self.canvas_contrib = FigureCanvas(self.fig_contrib)
        self.canvas_contrib.setMaximumHeight(200)
        contrib_layout.addWidget(self.canvas_contrib)
        right_layout.addWidget(contrib_group)

        # Component displacement table
        comp_group = QGroupBox("Residuals by Component")
        comp_layout = QVBoxLayout(comp_group)
        self.comp_table = QTableWidget()
        self.comp_table.setColumnCount(6)
        self.comp_table.setHorizontalHeaderLabels(
            ["Type", "N", "Mean u (mm)", "Mean v (mm)", "Max 2D (mm)", "Dir (°)"]
        )
        self.comp_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.comp_table.setEditTriggers(QTableWidget.NoEditTriggers)
        comp_layout.addWidget(self.comp_table)
        right_layout.addWidget(comp_group)

        # Projected improvement table
        proj_group = QGroupBox("Projected Improvement if Corrected")
        proj_layout = QVBoxLayout(proj_group)
        proj_note = QLabel(
            "Isocenter walk re-computed after excluding each motion type — "
            "approximates the gain from mechanical correction."
        )
        proj_note.setWordWrap(True)
        proj_note.setStyleSheet("color: gray; font-size: 9px;")
        proj_layout.addWidget(proj_note)
        self.proj_table = QTableWidget()
        self.proj_table.setColumnCount(4)
        self.proj_table.setHorizontalHeaderLabels(
            ["If Corrected", "Current Walk", "Projected Walk", "Gain"]
        )
        self.proj_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.proj_table.setEditTriggers(QTableWidget.NoEditTriggers)
        proj_layout.addWidget(self.proj_table)
        right_layout.addWidget(proj_group)

        # Legend
        legend = QLabel(
            "<b>Plot:</b> Dots = BB-corrected residuals (back-projected to IEC 3D). "
            "Arrows = mean walk vector per motion axis. ★ = BB position. "
            "Blue sphere = isocenter walk radius.<br>"
            "<font color='#2060D0'>●→ Gantry</font> &nbsp;"
            "<font color='#20A040'>●→ Coll</font> &nbsp;"
            "<font color='#E06020'>●→ Table</font> &nbsp;"
            "<font color='#909090'>●</font> Ref &nbsp;"
            "<font color='#A020A0'>●</font> Mix"
        )
        legend.setWordWrap(True)
        legend.setStyleSheet("font-size: 9px;")
        right_layout.addWidget(legend)

        layout.addWidget(right, stretch=2)

    # ── rendering ─────────────────────────────────────────────────────────────

    def _render(self):
        self.fig3d.clear()
        ax = self.fig3d.add_subplot(111, projection='3d')

        cr = self.correction_result
        # Collect back-projected 3D points and group by type
        type_xyz: dict[str, list] = {k: [] for k in self._TYPE_COLORS}
        plotted: dict[str, bool] = {}

        for idx, result in enumerate(self.results):
            typ = self._classify(result)
            color = self._TYPE_COLORS[typ]
            label = self._TYPE_LABELS[typ] if typ not in plotted else "_nolegend_"
            plotted[typ] = True

            res_u = float(cr.residuals_u[idx])
            res_v = float(cr.residuals_v[idx])
            x, y, z = self._back_project(res_u, res_v, result.gantry_angle)
            type_xyz[typ].append((x, y, z))

            ax.scatter([x], [y], [z], c=color, s=70, alpha=0.85,
                       label=label, zorder=5, edgecolors='white', linewidths=0.3)
            ax.plot([0, x], [0, y], [0, z], color=color, alpha=0.12, linewidth=0.6)

            if typ == "G":
                ax.text(x, y, z, f" G{result.gantry_angle:.0f}°", fontsize=5.5,
                        color=color, alpha=0.7)

        # ── Mean contribution arrows per motion axis ───────────────────────
        # Draw one quiver arrow from origin to the mean back-projected position
        # for each component type — length = RMS walk contribution in 3D
        for typ in ["G", "C", "T"]:
            pts = type_xyz[typ]
            if not pts:
                continue
            mx = float(np.mean([p[0] for p in pts]))
            my = float(np.mean([p[1] for p in pts]))
            mz = float(np.mean([p[2] for p in pts]))
            mag = float(np.sqrt(mx**2 + my**2 + mz**2))
            if mag < 1e-4:
                continue
            color = self._TYPE_COLORS[typ]
            full = self._TYPE_FULL[typ]
            ax.quiver(0, 0, 0, mx, my, mz,
                      color=color, linewidth=2.5, alpha=0.92,
                      arrow_length_ratio=0.28, zorder=8,
                      label=f"{full}: {mag:.3f} mm")
            # Label at arrow tip
            ax.text(mx * 1.05, my * 1.05, mz * 1.05,
                    f"{full[:4]}\n{mag:.3f} mm",
                    fontsize=6.5, color=color, fontweight='bold', alpha=0.9)

        # BB position
        ax.scatter([cr.bb_x], [cr.bb_y], [cr.bb_z], c='orange', s=220,
                   marker='*', zorder=10,
                   label=f"BB ({cr.bb_3d:.2f} mm from iso)")

        # Isocenter walk sphere
        r_iso = cr.max_residual_2d
        if r_iso > 0:
            u_s = np.linspace(0, 2 * np.pi, 24)
            v_s = np.linspace(0, np.pi, 16)
            xs = r_iso * np.outer(np.cos(u_s), np.sin(v_s))
            ys = r_iso * np.outer(np.sin(u_s), np.sin(v_s))
            zs = r_iso * np.outer(np.ones(24), np.cos(v_s))
            ax.plot_wireframe(xs, ys, zs, alpha=0.07, color='royalblue', linewidth=0.3,
                              label=f"Iso walk sphere ({r_iso:.2f} mm)")

        ax.scatter([0], [0], [0], c='black', s=60, marker='+', zorder=10)

        ax.set_xlabel('X  Lateral (mm)', fontsize=8, labelpad=2)
        ax.set_ylabel('Y  Longitudinal (mm)', fontsize=8, labelpad=2)
        ax.set_zlabel('Z  Vertical (mm)', fontsize=8, labelpad=2)
        ax.tick_params(labelsize=7)

        title_parts = ["3D Isocenter — BB-corrected residuals"]
        if self.bending_fine_active:
            title_parts.append("[BF corrected]")
        title_parts.append(f"Walk = {r_iso:.3f} mm")
        ax.set_title("  ".join(title_parts), fontsize=9)

        ax.legend(loc='upper left', fontsize=7, framealpha=0.6)
        ax.set_box_aspect([1, 1, 1])
        ax.view_init(elev=22, azim=40)
        self.fig3d.tight_layout()
        self.canvas3d.draw()

        self._populate_tables(type_xyz)

    # ── analysis tables ───────────────────────────────────────────────────────

    def _populate_tables(self, type_xyz: dict):
        """Fill contribution chart, component table, and improvement table."""
        cr = self.correction_result

        # Group (u,v) residuals by component type
        groups: dict[str, list] = {k: [] for k in self._TYPE_COLORS}
        for idx, result in enumerate(self.results):
            typ = self._classify(result)
            ru = float(cr.residuals_u[idx])
            rv = float(cr.residuals_v[idx])
            groups[typ].append((ru, rv, result))

        # Build per-type summary rows
        comp_rows = []
        for typ in ["G", "C", "T", "Ref", "Mix"]:
            pts = groups[typ]
            if not pts:
                continue
            us = [p[0] for p in pts]
            vs = [p[1] for p in pts]
            twods = [float(np.sqrt(u**2 + v**2)) for u, v in zip(us, vs)]
            mean_u = float(np.mean(us))
            mean_v = float(np.mean(vs))
            max_2d = float(np.max(twods))
            direction = float(np.degrees(np.arctan2(mean_v, mean_u))) % 360.0
            comp_rows.append((typ, len(pts), mean_u, mean_v, max_2d, direction))

        current_walk = cr.max_residual_2d

        # ── Contribution bar chart ─────────────────────────────────────────
        self.fig_contrib.clear()
        ax_bar = self.fig_contrib.add_subplot(111)
        if comp_rows:
            # Only show primary motion types first (G, C, T), then others
            ordered = sorted(comp_rows,
                             key=lambda r: ["G", "C", "T", "Mix", "Ref"].index(r[0])
                             if r[0] in ["G", "C", "T", "Mix", "Ref"] else 99)
            bar_labels = [self._TYPE_FULL.get(r[0], r[0]) for r in ordered]
            bar_vals   = [r[4] for r in ordered]
            bar_colors = [self._TYPE_COLORS.get(r[0], '#808080') for r in ordered]

            bars = ax_bar.barh(bar_labels, bar_vals, color=bar_colors,
                               alpha=0.82, edgecolor='white', height=0.55)
            ax_bar.axvline(current_walk, color='#CC0000', linestyle='--',
                           linewidth=1.4, label=f'Total: {current_walk:.3f} mm')
            for bar, val in zip(bars, bar_vals):
                ax_bar.text(val + 0.01 * max(bar_vals + [current_walk], default=1),
                            bar.get_y() + bar.get_height() / 2,
                            f'{val:.3f}', va='center', ha='left',
                            fontsize=8, fontweight='bold')
            xlim = max(max(bar_vals, default=0), current_walk) * 1.35 or 1.0
            ax_bar.set_xlim(0, xlim)
            ax_bar.set_xlabel('Max 2D Residual (mm)', fontsize=8)
            ax_bar.legend(fontsize=8, loc='lower right')
        ax_bar.tick_params(labelsize=8)
        ax_bar.set_title('Walk Contribution per Motion Axis', fontsize=8.5,
                         fontweight='bold')
        self.fig_contrib.tight_layout(pad=0.4)
        self.canvas_contrib.draw()

        # ── Component table ────────────────────────────────────────────────
        self.comp_table.setRowCount(len(comp_rows))
        for row_i, (typ, n, mu, mv, max2, direc) in enumerate(comp_rows):
            for col_i, text in enumerate(
                [typ, str(n), f"{mu:+.3f}", f"{mv:+.3f}", f"{max2:.3f}", f"{direc:.0f}°"]
            ):
                item = QTableWidgetItem(text)
                item.setTextAlignment(Qt.AlignCenter)
                self.comp_table.setItem(row_i, col_i, item)
            item_2d = self.comp_table.item(row_i, 4)
            if max2 > 1.0:
                item_2d.setBackground(Qt.red)
            elif max2 > 0.5:
                item_2d.setBackground(Qt.yellow)
            else:
                item_2d.setBackground(Qt.green)

        # ── Projected improvement table ────────────────────────────────────
        from wl_correction import WLMeasurement, find_bb_position as _find_bb

        proj_rows = []
        for excl_typ, label in [
            ("G",   "Fix gantry sag/flex"),
            ("C",   "Fix collimator walk"),
            ("T",   "Fix table eccentricity"),
        ]:
            remaining = [(i, r) for i, r in enumerate(self.results)
                         if self._classify(r) != excl_typ]
            if len(remaining) < 3:
                proj_rows.append((label, current_walk, None, "Need ≥3 images"))
                continue
            meas = [
                WLMeasurement(
                    gantry_deg=r.gantry_angle,
                    collimator_deg=r.collimator_angle,
                    couch_deg=r.table_angle,
                    du=self._effective_offsets(r)[0],
                    dv=self._effective_offsets(r)[1],
                )
                for _, r in remaining
            ]
            try:
                res = _find_bb(meas)
                proj_rows.append((label, current_walk, res.max_residual_2d, ""))
            except Exception:
                proj_rows.append((label, current_walk, None, "Error"))

        self.proj_table.setRowCount(len(proj_rows))
        for row_i, (label, curr, proj, note) in enumerate(proj_rows):
            self.proj_table.setItem(row_i, 0, QTableWidgetItem(label))
            self.proj_table.setItem(row_i, 1, QTableWidgetItem(f"{curr:.3f} mm"))
            if proj is not None:
                gain = curr - proj
                proj_item = QTableWidgetItem(f"{proj:.3f} mm")
                proj_item.setTextAlignment(Qt.AlignCenter)
                if proj < curr - 0.01:
                    proj_item.setBackground(Qt.green)
                elif proj > curr + 0.01:
                    proj_item.setBackground(Qt.red)
                self.proj_table.setItem(row_i, 2, proj_item)
                gain_item = QTableWidgetItem(f"{gain:+.3f} mm")
                gain_item.setTextAlignment(Qt.AlignCenter)
                self.proj_table.setItem(row_i, 3, gain_item)
            else:
                self.proj_table.setItem(row_i, 2, QTableWidgetItem(note))
                self.proj_table.setItem(row_i, 3, QTableWidgetItem("--"))


def main():
    app = QApplication(sys.argv)
    window = WLAnalyzerWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
