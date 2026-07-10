#!/usr/bin/env python3
"""
kV-QA Phantom Analysis Application

Analyzes Sun Nuclear Model 1250 kV-QA phantom images for:
- Geometric scaling accuracy
- Spatial resolution (line pairs)
- Contrast and CNR
- Uniformity and SNR

Based on AAPM TG-142 requirements for kV imaging QA.

Geometry:
- Phantom at SAD = 1000mm (isocenter)
- Image at SID = 1600mm (detector)
- Pixel spacing at isocenter = detector_spacing × (SAD/SID)
"""

import sys
import re
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional, Tuple, List, Dict
from datetime import datetime
import numpy as np
from scipy import ndimage
from scipy.optimize import minimize
import pydicom
from pydicom.uid import ImplicitVRLittleEndian
from io import BytesIO

from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QTableWidget, QTableWidgetItem, QPushButton, QLabel, QFileDialog,
    QGroupBox, QSplitter, QHeaderView, QMessageBox, QProgressDialog,
    QComboBox, QSpinBox, QDoubleSpinBox, QFormLayout, QDialog, QDialogButtonBox,
    QMenuBar, QMenu, QCheckBox, QTabWidget,
)
from PySide6.QtCore import Qt
from PySide6.QtGui import QAction
import matplotlib
matplotlib.use('Qt5Agg')
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle, Polygon

# PDF generation imports
try:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.platypus import (
        SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak
    )
    REPORTLAB_AVAILABLE = True
except ImportError:
    REPORTLAB_AVAILABLE = False


# kV-QA Phantom specifications from documentation (all in mm)
KV_QA_SPECS = {
    # Banded area dimensions (the steel frame boundary)
    'banded_length_mm': 111.4,
    'banded_width_mm': 81.5,

    # Individual ROI block size
    'roi_size_mm': 22.86,

    # Line pair specifications (ROI number -> lp/mm)
    'line_pairs': {
        8: 0.60,
        6: 1.20,
        4: 1.80,
        2: 2.40,
    },

    # Transmission rate specifications (ROI number -> % at 80kV)
    'transmission_rate': {
        7: 60,
        5: 67,
        1: 75,
        3: 83,
    },

    # ROI layout relative to phantom center in phantom coordinates (X, Y)
    # X = right (towards ROIs 5,6,7), Y = up (towards ROIs 3,4,5)
    # Looking at the phantom face-on:
    #   [ 3 ] [ 4 ] [ 5 ]    <- Y = +1 (top row)
    #   [ 2 ] [ X ] [ 6 ]    <- Y =  0 (middle row)
    #   [ 1 ] [ 8 ] [ 7 ]    <- Y = -1 (bottom row)
    #     ^     ^     ^
    #   X=-1   X=0   X=+1
    'roi_positions': {
        # (X, Y) offset from center, in units of roi_size
        1: (-1, -1),   # Bottom-left (75% transmission)
        2: (-1,  0),   # Middle-left (2.4 lp/mm line pairs)
        3: (-1, +1),   # Top-left (83% transmission)
        4: ( 0, +1),   # Top-center (1.8 lp/mm line pairs)
        5: (+1, +1),   # Top-right (67% transmission)
        6: (+1,  0),   # Middle-right (1.2 lp/mm line pairs)
        7: (+1, -1),   # Bottom-right (60% transmission)
        8: ( 0, -1),   # Bottom-center (0.6 lp/mm line pairs)
    },
}


@dataclass
class PhantomGeometry:
    """Detected phantom geometry."""
    center_row: float
    center_col: float
    angle_deg: float  # Rotation angle
    corners: List[Tuple[float, float]]  # 4 corners [(row, col), ...]
    length_px: float  # Length in pixels (along longer axis)
    width_px: float   # Width in pixels (along shorter axis)
    pixel_spacing_iso: float  # mm/pixel at isocenter


@dataclass
class ROIMeasurement:
    """Measurement from a single ROI."""
    roi_num: int
    center_row: float
    center_col: float
    mean: float
    std: float
    min_val: float
    max_val: float


@dataclass
class KVQAResult:
    """Result of kV-QA phantom analysis."""
    file_path: Path
    image_array: np.ndarray
    pixel_spacing_iso: float  # mm/pixel at isocenter

    # Phantom geometry
    geometry: PhantomGeometry

    # Scaling results
    measured_length_mm: float
    measured_width_mm: float
    length_error_pct: float
    width_error_pct: float
    scaling_pass: bool

    # ROI measurements
    roi_measurements: Dict[int, ROIMeasurement]

    # Background/uniformity
    background_mean: float
    background_std: float

    # Derived metrics
    snr: float
    uniformity_pct: float
    cnr_values: Dict[int, float]  # ROI number -> CNR


class KVQAAnalyzer:
    """Analyzes kV-QA phantom images."""

    # kV imager parameters
    DEFAULT_SAD_MM = 1000.0
    DEFAULT_SID_MM = 1536.0  # kV imager SID
    DEFAULT_PIXEL_SPACING_DETECTOR = 0.796  # mm/pixel at detector
    DEFAULT_SCALING_TOLERANCE = 2.0  # % per TG-142

    # Intensity levels for phantom detection (typical values)
    INTENSITY_FIELD = 40000       # Radiation field (lowest)
    INTENSITY_PHANTOM_BORDER = 48000  # Phantom border
    INTENSITY_STAND = 54000       # Stand
    INTENSITY_INNER_PHANTOM = 58000   # Inside phantom (highest)

    def __init__(self, sad_mm: float = None, sid_mm: float = None,
                 pixel_spacing_detector: float = None):
        self.sad_mm = sad_mm or self.DEFAULT_SAD_MM
        self.sid_mm = sid_mm or self.DEFAULT_SID_MM
        self.pixel_spacing_detector = pixel_spacing_detector or self.DEFAULT_PIXEL_SPACING_DETECTOR
        self.scaling_tolerance = self.DEFAULT_SCALING_TOLERANCE
        self.results: List[KVQAResult] = []

    def load_dicom(self, file_path: Path) -> Tuple[pydicom.Dataset, np.ndarray]:
        """Load a DICOM file and return the dataset and pixel array."""
        ds = pydicom.dcmread(file_path, force=True)
        if not hasattr(ds, 'file_meta') or ds.file_meta is None:
            ds.file_meta = pydicom.dataset.FileMetaDataset()
        if 'TransferSyntaxUID' not in ds.file_meta:
            ds.file_meta.TransferSyntaxUID = ImplicitVRLittleEndian
        return ds, ds.pixel_array.astype(np.float64)

    def get_pixel_spacing_at_isocenter(self, ds: pydicom.Dataset) -> float:
        """Calculate pixel spacing at isocenter (SAD) from detector spacing."""
        # Use configured detector pixel spacing (0.796 mm for kV imager)
        detector_spacing = self.pixel_spacing_detector

        # Get SID from DICOM if available, otherwise use default
        sid = float(getattr(ds, 'RTImageSID', self.sid_mm))

        # Scale to isocenter: pixel_spacing_iso = detector_spacing * (SAD / SID)
        pixel_spacing_iso = detector_spacing * (self.sad_mm / sid)
        return pixel_spacing_iso

    def detect_phantom_rectangle(self, image: np.ndarray,
                                  pixel_spacing_iso: float) -> PhantomGeometry:
        """
        Detect the rectangular boundary of the kV-QA phantom.

        Uses intensity-based thresholding to find phantom border region,
        then optimizes rectangle fit using edge detection.

        Phantom is typically at ~45 degree angle on a stand.
        Intensity levels: field ~40000, border ~48000, stand ~54000, inner ~58000
        """
        from scipy.optimize import minimize

        h, w = image.shape

        # Expected dimensions in pixels at isocenter
        expected_length_px = KV_QA_SPECS['banded_length_mm'] / pixel_spacing_iso
        expected_width_px = KV_QA_SPECS['banded_width_mm'] / pixel_spacing_iso

        # Find phantom border region using intensity thresholding
        # Phantom border is between field intensity and inner phantom intensity
        border_low = (self.INTENSITY_FIELD + self.INTENSITY_PHANTOM_BORDER) / 2
        border_high = (self.INTENSITY_STAND + self.INTENSITY_INNER_PHANTOM) / 2
        phantom_mask = (image > border_low) & (image < border_high)

        # Clean up mask
        phantom_mask = ndimage.binary_closing(phantom_mask, iterations=3)
        phantom_mask = ndimage.binary_opening(phantom_mask, iterations=2)

        # Find largest connected component (phantom border)
        labeled, num_features = ndimage.label(phantom_mask)
        if num_features > 0:
            sizes = ndimage.sum(phantom_mask, labeled, range(1, num_features + 1))
            largest = np.argmax(sizes) + 1
            phantom_mask = labeled == largest

        # Force center to image center (crosshair location)
        init_center_r = h / 2
        init_center_c = w / 2

        # Edge detection focused on phantom region
        smoothed = ndimage.gaussian_filter(image, sigma=2)
        sobel_x = ndimage.sobel(smoothed, axis=1)
        sobel_y = ndimage.sobel(smoothed, axis=0)
        edge_mag = np.sqrt(sobel_x**2 + sobel_y**2)

        # Focus edges around phantom mask
        dilated_mask = ndimage.binary_dilation(phantom_mask, iterations=20)
        edge_mag_focused = edge_mag * dilated_mask

        def rectangle_edge_score(params):
            """Score how well a rectangle aligns with image edges."""
            center_r, center_c, angle_deg, scale = params
            length = expected_length_px * scale
            width = expected_width_px * scale
            angle_rad = np.radians(angle_deg)
            cos_a, sin_a = np.cos(angle_rad), np.sin(angle_rad)

            n_points = 40
            half_l, half_w = length / 2, width / 2
            score = 0
            count = 0

            # Sample along all 4 edges
            for t in np.linspace(-half_l, half_l, n_points):
                for edge_w in [-half_w, half_w]:
                    img_r = t * sin_a + edge_w * cos_a + center_r
                    img_c = t * cos_a - edge_w * sin_a + center_c
                    r_idx, c_idx = int(round(img_r)), int(round(img_c))
                    if 0 <= r_idx < h and 0 <= c_idx < w:
                        score += edge_mag_focused[r_idx, c_idx]
                        count += 1

            for t in np.linspace(-half_w, half_w, n_points):
                for edge_l in [-half_l, half_l]:
                    img_r = edge_l * sin_a + t * cos_a + center_r
                    img_c = edge_l * cos_a - t * sin_a + center_c
                    r_idx, c_idx = int(round(img_r)), int(round(img_c))
                    if 0 <= r_idx < h and 0 <= c_idx < w:
                        score += edge_mag_focused[r_idx, c_idx]
                        count += 1

            return -score / count if count > 0 else 0

        # Try multiple starting angles (phantom typically at ~45 degrees)
        # Center is fixed at image center, only optimize angle and scale
        best_result = None
        best_score = float('inf')

        for angle_try in [45, -45, 135, -135]:
            init_params = [init_center_r, init_center_c, angle_try, 1.0]
            bounds = [
                (init_center_r - 5, init_center_r + 5),  # Keep center nearly fixed
                (init_center_c - 5, init_center_c + 5),
                (angle_try - 25, angle_try + 25),
                (0.8, 1.2),
            ]

            result = minimize(
                rectangle_edge_score,
                init_params,
                method='L-BFGS-B',
                bounds=bounds,
            )

            if result.fun < best_score:
                best_score = result.fun
                best_result = result

        opt_center_r, opt_center_c, opt_angle, opt_scale = best_result.x
        # Force center to exact image center
        opt_center_r = h / 2
        opt_center_c = w / 2
        opt_length = expected_length_px * opt_scale
        opt_width = expected_width_px * opt_scale

        # Calculate corners
        half_l = opt_length / 2
        half_w = opt_width / 2
        angle_rad = np.radians(opt_angle)
        cos_a, sin_a = np.cos(angle_rad), np.sin(angle_rad)

        corners_local = [
            (-half_l, -half_w),
            (half_l, -half_w),
            (half_l, half_w),
            (-half_l, half_w),
        ]

        corners = []
        for pr, pc in corners_local:
            img_r = pr * sin_a + pc * cos_a + opt_center_r
            img_c = pr * cos_a - pc * sin_a + opt_center_c
            corners.append((img_r, img_c))

        return PhantomGeometry(
            center_row=opt_center_r,
            center_col=opt_center_c,
            angle_deg=opt_angle,
            corners=corners,
            length_px=opt_length,
            width_px=opt_width,
            pixel_spacing_iso=pixel_spacing_iso,
        )

    def _default_geometry(self, image: np.ndarray,
                          pixel_spacing_iso: float) -> PhantomGeometry:
        """Return default geometry when detection fails."""
        h, w = image.shape
        return PhantomGeometry(
            center_row=h / 2,
            center_col=w / 2,
            angle_deg=0,
            corners=[],
            length_px=0,
            width_px=0,
            pixel_spacing_iso=pixel_spacing_iso,
        )

    def get_roi_position(self, geometry: PhantomGeometry,
                         roi_num: int) -> Tuple[float, float]:
        """
        Calculate the center position of an ROI in image coordinates.

        Uses the detected phantom geometry and known ROI layout to
        calculate where each ROI should be located.

        ROI layout in phantom coordinates (X=right, Y=up looking at phantom):
            [ 3 ] [ 4 ] [ 5 ]    (top row)
            [ 2 ] [ X ] [ 6 ]    (middle row, X=center)
            [ 1 ] [ 8 ] [ 7 ]    (bottom row)
        """
        if roi_num not in KV_QA_SPECS['roi_positions']:
            return (geometry.center_row, geometry.center_col)

        # Get ROI offset in phantom coordinates (X, Y)
        phantom_x, phantom_y = KV_QA_SPECS['roi_positions'][roi_num]

        # Convert to pixels
        roi_size_px = KV_QA_SPECS['roi_size_mm'] / geometry.pixel_spacing_iso
        phantom_x_px = phantom_x * roi_size_px
        phantom_y_px = phantom_y * roi_size_px

        # Transform from phantom coordinates to image coordinates
        # The detected angle represents the phantom's orientation in the image
        # We need to rotate and account for image Y being inverted (row increases down)
        angle_rad = np.radians(geometry.angle_deg)
        cos_a = np.cos(angle_rad)
        sin_a = np.sin(angle_rad)

        # Rotate phantom coordinates to image coordinates
        # Image col offset = phantom_x * cos - phantom_y * sin
        # Image row offset = -(phantom_x * sin + phantom_y * cos)  [negative for Y inversion]
        img_dc = phantom_x_px * cos_a - phantom_y_px * sin_a
        img_dr = -(phantom_x_px * sin_a + phantom_y_px * cos_a)

        roi_row = geometry.center_row + img_dr
        roi_col = geometry.center_col + img_dc

        return (roi_row, roi_col)

    def measure_roi(self, image: np.ndarray, geometry: PhantomGeometry,
                    roi_num: int, sample_fraction: float = 0.6) -> ROIMeasurement:
        """
        Measure pixel statistics within an ROI.

        Parameters
        ----------
        image : np.ndarray
            The image array
        geometry : PhantomGeometry
            Detected phantom geometry
        roi_num : int
            ROI number (1-8)
        sample_fraction : float
            Fraction of ROI size to sample (0.6 = central 60%)
        """
        center_row, center_col = self.get_roi_position(geometry, roi_num)

        # Calculate sample region size
        roi_size_px = KV_QA_SPECS['roi_size_mm'] / geometry.pixel_spacing_iso
        sample_size = int(roi_size_px * sample_fraction / 2)

        # Get bounding box
        r1 = max(0, int(center_row - sample_size))
        r2 = min(image.shape[0], int(center_row + sample_size))
        c1 = max(0, int(center_col - sample_size))
        c2 = min(image.shape[1], int(center_col + sample_size))

        # Extract ROI
        roi = image[r1:r2, c1:c2]

        if roi.size == 0:
            return ROIMeasurement(
                roi_num=roi_num,
                center_row=center_row,
                center_col=center_col,
                mean=0, std=0, min_val=0, max_val=0
            )

        return ROIMeasurement(
            roi_num=roi_num,
            center_row=center_row,
            center_col=center_col,
            mean=float(np.mean(roi)),
            std=float(np.std(roi)),
            min_val=float(np.min(roi)),
            max_val=float(np.max(roi)),
        )

    def measure_background(self, image: np.ndarray,
                           geometry: PhantomGeometry) -> Tuple[float, float]:
        """Measure background (uniform region) statistics."""
        # Sample from the center of the phantom (cross-hair region)
        # This should be a relatively uniform area
        center_row = int(geometry.center_row)
        center_col = int(geometry.center_col)

        sample_size = 20  # pixels
        r1 = max(0, center_row - sample_size)
        r2 = min(image.shape[0], center_row + sample_size)
        c1 = max(0, center_col - sample_size)
        c2 = min(image.shape[1], center_col + sample_size)

        roi = image[r1:r2, c1:c2]

        if roi.size == 0:
            return 0.0, 1.0

        return float(np.mean(roi)), float(np.std(roi))

    def analyze_image(self, file_path: Path) -> Optional[KVQAResult]:
        """Analyze a single kV-QA phantom image."""
        try:
            ds, image = self.load_dicom(file_path)

            # Get pixel spacing at isocenter
            pixel_spacing_iso = self.get_pixel_spacing_at_isocenter(ds)

            # Detect phantom rectangle
            geometry = self.detect_phantom_rectangle(image, pixel_spacing_iso)

            # Calculate measured dimensions in mm
            measured_length_mm = geometry.length_px * pixel_spacing_iso
            measured_width_mm = geometry.width_px * pixel_spacing_iso

            # Calculate scaling errors
            nominal_length = KV_QA_SPECS['banded_length_mm']
            nominal_width = KV_QA_SPECS['banded_width_mm']

            length_error = 100 * (measured_length_mm - nominal_length) / nominal_length
            width_error = 100 * (measured_width_mm - nominal_width) / nominal_width

            scaling_pass = (abs(length_error) <= self.scaling_tolerance and
                           abs(width_error) <= self.scaling_tolerance)

            # Measure all ROIs
            roi_measurements = {}
            for roi_num in range(1, 9):
                roi_measurements[roi_num] = self.measure_roi(image, geometry, roi_num)

            # Measure background
            bg_mean, bg_std = self.measure_background(image, geometry)

            # Calculate SNR and uniformity
            snr = bg_mean / bg_std if bg_std > 0 else 0
            uniformity = 100 * (1 - bg_std / bg_mean) if bg_mean > 0 else 0

            # Calculate CNR for transmission ROIs
            cnr_values = {}
            for roi_num in KV_QA_SPECS['transmission_rate'].keys():
                if roi_num in roi_measurements:
                    roi = roi_measurements[roi_num]
                    # CNR = |signal - background| / background_noise
                    cnr = abs(roi.mean - bg_mean) / bg_std if bg_std > 0 else 0
                    cnr_values[roi_num] = cnr

            return KVQAResult(
                file_path=file_path,
                image_array=image,
                pixel_spacing_iso=pixel_spacing_iso,
                geometry=geometry,
                measured_length_mm=measured_length_mm,
                measured_width_mm=measured_width_mm,
                length_error_pct=length_error,
                width_error_pct=width_error,
                scaling_pass=scaling_pass,
                roi_measurements=roi_measurements,
                background_mean=bg_mean,
                background_std=bg_std,
                snr=snr,
                uniformity_pct=uniformity,
                cnr_values=cnr_values,
            )

        except Exception as e:
            print(f"Error analyzing {file_path}: {e}")
            import traceback
            traceback.print_exc()
            return None

    def analyze_folder(self, folder_path: Path,
                       progress_callback=None) -> List[KVQAResult]:
        """Analyze all DICOM files in a folder."""
        self.results = []
        dcm_files = list(folder_path.rglob("*.dcm"))

        for i, dcm_file in enumerate(dcm_files):
            if progress_callback:
                progress_callback(i + 1, len(dcm_files), dcm_file.name)
            result = self.analyze_image(dcm_file)
            if result:
                self.results.append(result)

        return self.results


class ImageCanvas(FigureCanvas):
    """Matplotlib canvas for displaying images with overlays."""

    def __init__(self, parent=None):
        self.fig = Figure(figsize=(8, 8), dpi=100)
        self.ax = self.fig.add_subplot(111)
        super().__init__(self.fig)
        self.setParent(parent)

    def display_result(self, result: KVQAResult):
        """Display the analyzed image with phantom boundary and ROI overlays."""
        self.ax.clear()

        # Display image
        self.ax.imshow(result.image_array, cmap='gray')

        # Draw detected phantom rectangle
        if result.geometry.corners:
            corners = result.geometry.corners + [result.geometry.corners[0]]
            xs = [c[1] for c in corners]
            ys = [c[0] for c in corners]
            self.ax.plot(xs, ys, 'c-', linewidth=2, label='Phantom boundary')

        # Mark phantom center
        self.ax.plot(result.geometry.center_col, result.geometry.center_row,
                    'c+', markersize=15, markeredgewidth=2, label='Center')

        # Draw ROI positions as rotated rectangles matching phantom angle
        roi_size_px = KV_QA_SPECS['roi_size_mm'] / result.pixel_spacing_iso
        sample_size = roi_size_px * 0.6 / 2  # Half of sample region size
        angle_rad = np.radians(result.geometry.angle_deg)
        cos_a, sin_a = np.cos(angle_rad), np.sin(angle_rad)

        for roi_num, measurement in result.roi_measurements.items():
            row, col = measurement.center_row, measurement.center_col

            # Create rotated rectangle corners
            # Local corners of square centered at origin
            local_corners = [
                (-sample_size, -sample_size),
                (sample_size, -sample_size),
                (sample_size, sample_size),
                (-sample_size, sample_size),
            ]

            # Rotate and translate to image coordinates
            roi_corners = []
            for lc, lr in local_corners:
                # Rotate (note: image row increases down, so we handle Y carefully)
                rc = lc * cos_a - lr * sin_a + col
                rr = lc * sin_a + lr * cos_a + row
                roi_corners.append((rc, rr))

            # Draw as polygon
            poly = Polygon(roi_corners, fill=False, edgecolor='yellow', linewidth=1.5)
            self.ax.add_patch(poly)

            # Label ROI (offset in direction perpendicular to phantom)
            label_offset = sample_size + 8
            label_col = col - label_offset * sin_a
            label_row = row - label_offset * cos_a
            self.ax.text(label_col, label_row, str(roi_num),
                        color='yellow', fontsize=10, ha='center', va='center',
                        fontweight='bold')

        # Title with metrics
        title = (f"kV-QA Analysis\n"
                f"Scaling: {result.measured_length_mm:.1f}×{result.measured_width_mm:.1f}mm "
                f"(L: {result.length_error_pct:+.1f}%, W: {result.width_error_pct:+.1f}%)\n"
                f"SNR: {result.snr:.1f}, Uniformity: {result.uniformity_pct:.1f}%")
        self.ax.set_title(title, fontsize=10)
        self.ax.legend(loc='upper right', fontsize=8)

        self.fig.tight_layout()
        self.draw()


class KVQAAnalyzerWindow(QMainWindow):
    """Main window for kV-QA phantom analysis application."""

    def __init__(self):
        super().__init__()
        self.analyzer = KVQAAnalyzer()
        self.current_results: List[KVQAResult] = []
        self._setup_ui()
        self._setup_menu()

    def _setup_menu(self):
        """Create the menu bar."""
        menubar = self.menuBar()

        # File menu
        file_menu = menubar.addMenu("File")

        load_action = QAction("Load Image/Folder...", self)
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
        """Show settings dialog."""
        # TODO: Implement settings dialog for SAD, SID, tolerance
        pass

    def _setup_ui(self):
        """Set up the user interface."""
        self.setWindowTitle("kV-QA Phantom Analyzer (Sun Nuclear Model 1250)")
        self.setMinimumSize(1200, 800)

        central = QWidget()
        self.setCentralWidget(central)
        layout = QHBoxLayout(central)

        # Left panel - Image display
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        self.canvas = ImageCanvas(self)
        left_layout.addWidget(self.canvas)

        # Right panel - Results
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)

        # Load button
        self.load_btn = QPushButton("Load DICOM Image/Folder")
        self.load_btn.clicked.connect(self._load_folder)
        right_layout.addWidget(self.load_btn)

        # Geometry info
        geom_group = QGroupBox("Geometry")
        geom_layout = QFormLayout(geom_group)

        self.sad_label = QLabel("1000 mm")
        geom_layout.addRow("SAD:", self.sad_label)

        self.sid_label = QLabel("1536 mm")
        geom_layout.addRow("SID:", self.sid_label)

        self.det_spacing_label = QLabel("0.796 mm/px")
        geom_layout.addRow("Detector Spacing:", self.det_spacing_label)

        self.pixel_spacing_label = QLabel("--")
        geom_layout.addRow("Pixel Spacing (ISO):", self.pixel_spacing_label)

        right_layout.addWidget(geom_group)

        # Scaling results
        scaling_group = QGroupBox("Geometric Scaling (TG-142: ±2%)")
        scaling_layout = QFormLayout(scaling_group)

        self.length_label = QLabel("--")
        scaling_layout.addRow("Length (111.4mm):", self.length_label)

        self.width_label = QLabel("--")
        scaling_layout.addRow("Width (81.5mm):", self.width_label)

        self.scaling_status = QLabel("--")
        self.scaling_status.setStyleSheet("font-weight: bold;")
        scaling_layout.addRow("Status:", self.scaling_status)

        right_layout.addWidget(scaling_group)

        # Image quality results
        quality_group = QGroupBox("Image Quality")
        quality_layout = QFormLayout(quality_group)

        self.snr_label = QLabel("--")
        quality_layout.addRow("SNR:", self.snr_label)

        self.uniformity_label = QLabel("--")
        quality_layout.addRow("Uniformity:", self.uniformity_label)

        right_layout.addWidget(quality_group)

        # ROI measurements table
        roi_group = QGroupBox("ROI Measurements")
        roi_layout = QVBoxLayout(roi_group)

        self.roi_table = QTableWidget()
        self.roi_table.setColumnCount(5)
        self.roi_table.setHorizontalHeaderLabels(["ROI", "Type", "Mean", "Std", "CNR"])
        self.roi_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.roi_table.setMaximumHeight(200)
        roi_layout.addWidget(self.roi_table)

        right_layout.addWidget(roi_group)

        # Results table for multiple images
        table_group = QGroupBox("Analysis Results")
        table_layout = QVBoxLayout(table_group)

        self.results_table = QTableWidget()
        self.results_table.setColumnCount(6)
        self.results_table.setHorizontalHeaderLabels([
            "File", "Length", "Width", "SNR", "Uniformity", "Status"
        ])
        self.results_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.results_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.results_table.itemSelectionChanged.connect(self._on_selection_changed)
        table_layout.addWidget(self.results_table)

        right_layout.addWidget(table_group)

        # Status
        self.status_label = QLabel("")
        self.status_label.setAlignment(Qt.AlignCenter)
        self.status_label.setStyleSheet("font-size: 14pt; font-weight: bold; padding: 10px;")
        right_layout.addWidget(self.status_label)

        # Splitter
        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(left_panel)
        splitter.addWidget(right_panel)
        splitter.setSizes([600, 400])
        layout.addWidget(splitter)

    def _load_folder(self):
        """Load DICOM files from folder or single file."""
        path = QFileDialog.getExistingDirectory(
            self, "Select DICOM Folder", str(Path.home()))
        if not path:
            return
        self._analyze_folder(Path(path))

    def _analyze_folder(self, folder_path: Path):
        """Analyze all DICOM files in folder."""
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
            QMessageBox.warning(self, "No Results", "No valid DICOM images found.")
            return

        self._update_display()

    def _update_display(self):
        """Update the display with results."""
        # Update results table
        self.results_table.setRowCount(len(self.current_results))

        for i, result in enumerate(self.current_results):
            self.results_table.setItem(i, 0, QTableWidgetItem(result.file_path.name))
            self.results_table.setItem(i, 1,
                QTableWidgetItem(f"{result.measured_length_mm:.1f} ({result.length_error_pct:+.1f}%)"))
            self.results_table.setItem(i, 2,
                QTableWidgetItem(f"{result.measured_width_mm:.1f} ({result.width_error_pct:+.1f}%)"))
            self.results_table.setItem(i, 3, QTableWidgetItem(f"{result.snr:.1f}"))
            self.results_table.setItem(i, 4, QTableWidgetItem(f"{result.uniformity_pct:.1f}%"))

            status = "PASS" if result.scaling_pass else "FAIL"
            status_item = QTableWidgetItem(status)
            if result.scaling_pass:
                status_item.setBackground(Qt.green)
            else:
                status_item.setBackground(Qt.red)
            self.results_table.setItem(i, 5, status_item)

        self.export_pdf_action.setEnabled(True)

        # Select first row
        if self.current_results:
            self.results_table.selectRow(0)

    def _on_selection_changed(self):
        """Handle table selection change."""
        row = self.results_table.currentRow()
        if 0 <= row < len(self.current_results):
            result = self.current_results[row]
            self._display_result(result)

    def _display_result(self, result: KVQAResult):
        """Display a single result."""
        # Update canvas
        self.canvas.display_result(result)

        # Update geometry labels
        self.pixel_spacing_label.setText(f"{result.pixel_spacing_iso:.3f} mm/px")

        # Update scaling labels
        self.length_label.setText(
            f"{result.measured_length_mm:.1f} mm ({result.length_error_pct:+.1f}%)")
        self.width_label.setText(
            f"{result.measured_width_mm:.1f} mm ({result.width_error_pct:+.1f}%)")

        if result.scaling_pass:
            self.scaling_status.setText("PASS")
            self.scaling_status.setStyleSheet("font-weight: bold; color: green;")
        else:
            self.scaling_status.setText("FAIL")
            self.scaling_status.setStyleSheet("font-weight: bold; color: red;")

        # Update quality labels
        self.snr_label.setText(f"{result.snr:.1f}")
        self.uniformity_label.setText(f"{result.uniformity_pct:.1f}%")

        # Update ROI table
        self.roi_table.setRowCount(8)
        for i, roi_num in enumerate(range(1, 9)):
            measurement = result.roi_measurements.get(roi_num)
            if measurement:
                self.roi_table.setItem(i, 0, QTableWidgetItem(str(roi_num)))

                # Determine type
                if roi_num in KV_QA_SPECS['line_pairs']:
                    roi_type = f"{KV_QA_SPECS['line_pairs'][roi_num]} lp/mm"
                elif roi_num in KV_QA_SPECS['transmission_rate']:
                    roi_type = f"{KV_QA_SPECS['transmission_rate'][roi_num]}% trans"
                else:
                    roi_type = "Unknown"

                self.roi_table.setItem(i, 1, QTableWidgetItem(roi_type))
                self.roi_table.setItem(i, 2, QTableWidgetItem(f"{measurement.mean:.0f}"))
                self.roi_table.setItem(i, 3, QTableWidgetItem(f"{measurement.std:.1f}"))

                cnr = result.cnr_values.get(roi_num, 0)
                self.roi_table.setItem(i, 4, QTableWidgetItem(f"{cnr:.1f}"))

        # Overall status
        if result.scaling_pass:
            self.status_label.setText("Geometric Scaling: PASS")
            self.status_label.setStyleSheet(
                "font-size: 14pt; font-weight: bold; padding: 10px; "
                "background-color: #90EE90; color: #006400;")
        else:
            self.status_label.setText("Geometric Scaling: FAIL")
            self.status_label.setStyleSheet(
                "font-size: 14pt; font-weight: bold; padding: 10px; "
                "background-color: #FFB6C1; color: #8B0000;")

    def _export_pdf_report(self):
        """Export analysis results to PDF."""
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

        default_name = f"kVQA_Report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
        file_path, _ = QFileDialog.getSaveFileName(
            self, "Save PDF Report", default_name, "PDF Files (*.pdf)"
        )
        if not file_path:
            return

        try:
            self._generate_pdf_report(file_path)
            QMessageBox.information(
                self, "Export Complete",
                f"PDF report saved to:\n{file_path}"
            )
        except Exception as e:
            QMessageBox.warning(self, "Export Error", f"Failed to export PDF: {e}")

    def _generate_pdf_report(self, file_path: str):
        """Generate PDF report document."""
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
            fontSize=18,
            spaceAfter=20,
            alignment=1
        )
        heading_style = ParagraphStyle(
            'CustomHeading',
            parent=styles['Heading2'],
            fontSize=14,
            spaceBefore=15,
            spaceAfter=10
        )
        normal_style = styles['Normal']

        elements = []

        # Title
        elements.append(Paragraph("kV-QA Phantom Analysis Report", title_style))
        elements.append(Paragraph("Sun Nuclear Model 1250", title_style))
        elements.append(Spacer(1, 10))

        # Report info
        report_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        elements.append(Paragraph(f"<b>Date:</b> {report_time}", normal_style))
        elements.append(Paragraph(f"<b>Images Analyzed:</b> {len(self.current_results)}", normal_style))
        elements.append(Spacer(1, 15))

        # TG-142 requirements
        elements.append(Paragraph("TG-142 Requirements", heading_style))
        elements.append(Paragraph("Geometric scaling: ±2% tolerance", normal_style))
        elements.append(Paragraph(f"Nominal dimensions: {KV_QA_SPECS['banded_length_mm']} × {KV_QA_SPECS['banded_width_mm']} mm", normal_style))
        elements.append(Spacer(1, 15))

        # Results table
        elements.append(Paragraph("Analysis Results", heading_style))

        results_data = [["File", "Length (mm)", "Width (mm)", "SNR", "Status"]]
        row_colors = []

        for result in self.current_results:
            row = [
                result.file_path.name[:25],
                f"{result.measured_length_mm:.1f} ({result.length_error_pct:+.1f}%)",
                f"{result.measured_width_mm:.1f} ({result.width_error_pct:+.1f}%)",
                f"{result.snr:.1f}",
                "PASS" if result.scaling_pass else "FAIL",
            ]
            results_data.append(row)
            row_colors.append(colors.lightgreen if result.scaling_pass else colors.lightcoral)

        results_table = Table(results_data, colWidths=[1.8*inch, 1.5*inch, 1.5*inch, 0.8*inch, 0.8*inch])

        table_style = [
            ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 9),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 8),
            ('GRID', (0, 0), (-1, -1), 1, colors.black),
        ]

        for i, color in enumerate(row_colors):
            table_style.append(('BACKGROUND', (-1, i+1), (-1, i+1), color))

        results_table.setStyle(TableStyle(table_style))
        elements.append(results_table)

        # Build PDF
        doc.build(elements)


def main():
    app = QApplication(sys.argv)
    app.setDesktopFileName("kv-qa-analyzer")
    window = KVQAAnalyzerWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
