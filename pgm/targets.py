"""Printable targets (ChArUco calibration board, ArUco turntable mat) and their detection.

Geometry of each target is stored in a JSON file next to the printable PDF. Detection
uses OpenCV's ArUco module; everything geometric afterwards is our own code.

Marker mat world frame (millimetres): origin at the page centre, X to the right,
Y towards the top edge of the page, Z = X x Y pointing up out of the paper. With the
mat lying on the turntable, Z is up and the camera is at Z > 0.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

PAPER_MM = {"A4": (210.0, 297.0), "A3": (297.0, 420.0), "LETTER": (215.9, 279.4)}
MM_PER_INCH = 25.4


def aruco_dictionary(name: str):
    return cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, name))


def _marker_bits(dictionary: str, marker_id: int) -> np.ndarray:
    """Marker as a cell grid (1 px per cell, including the black border)."""
    d = aruco_dictionary(dictionary)
    cells = d.markerSize + 2
    return cv2.aruco.generateImageMarker(d, marker_id, cells, borderBits=1)


# ---------------------------------------------------------------- ChArUco board

@dataclass
class CharucoSpec:
    squares_x: int
    squares_y: int
    square_mm: float
    marker_mm: float
    origin_mm: tuple[float, float]  # board top-left on the page / screen
    paper_mm: tuple[float, float]  # page or visible screen area
    dictionary: str = "DICT_5X5_250"
    kind: str = "charuco_board"

    def board(self, square_mm: float | None = None):
        """OpenCV board; corner coordinates in mm (x right, y down from the board's top-left)."""
        s = square_mm or self.square_mm
        m = self.marker_mm * s / self.square_mm
        return cv2.aruco.CharucoBoard((self.squares_x, self.squares_y), s, m, aruco_dictionary(self.dictionary))

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2))

    @staticmethod
    def load(path: str | Path) -> "CharucoSpec":
        d = json.loads(Path(path).read_text())
        if d.get("kind") != "charuco_board":
            raise ValueError(f"{path} is not a ChArUco board spec")
        d["paper_mm"] = tuple(d["paper_mm"])
        d["origin_mm"] = tuple(d["origin_mm"])
        return CharucoSpec(**d)


def make_charuco_spec(paper: tuple[float, float], squares_x: int, squares_y: int, px_per_mm: float,
                      margins_mm: tuple[float, float, float] = (12.0, 12.0, 28.0), marker_ratio: float = 0.75,
                      dictionary: str = "DICT_5X5_250") -> CharucoSpec:
    """Largest board with the given square count that fits the page; sizes snapped to whole pixels.

    margins_mm = (sides, top, bottom); the print version keeps room for the caption at the bottom.
    """
    side, top, bottom = margins_mm
    square = min((paper[0] - 2 * side) / squares_x, (paper[1] - top - bottom) / squares_y)
    square_px = int(np.floor(square * px_per_mm))
    square_mm = square_px / px_per_mm
    ox = round((paper[0] - squares_x * square_mm) / 2 * px_per_mm) / px_per_mm
    oy = round((top + (paper[1] - top - bottom - squares_y * square_mm) / 2) * px_per_mm) / px_per_mm
    return CharucoSpec(squares_x, squares_y, square_mm, square_mm * marker_ratio, (ox, oy), paper, dictionary)


def render_charuco_page(spec: CharucoSpec, px_per_mm: float, caption: bool = True) -> np.ndarray:
    W, H = (round(v * px_per_mm) for v in spec.paper_mm)
    page = np.full((H, W), 255, np.uint8)
    sq = round(spec.square_mm * px_per_mm)
    bw, bh = spec.squares_x * sq, spec.squares_y * sq
    board_img = spec.board().generateImage((bw, bh), marginSize=0, borderBits=1)
    ox, oy = (round(v * px_per_mm) for v in spec.origin_mm)
    page[oy:oy + bh, ox:ox + bw] = board_img
    if caption:
        _annotate(page, px_per_mm, [
            f"ChArUco {spec.squares_x}x{spec.squares_y}, {spec.dictionary}, square {spec.square_mm:.2f} mm, "
            f"marker {spec.marker_mm:.2f} mm",
            "Print at 100% / actual size. Measure the square size and pass it to calibrate --square-mm.",
        ], top_mm=oy / px_per_mm + bh / px_per_mm + 3)
    return page


def detect_charuco(gray: np.ndarray, spec: CharucoSpec, square_mm: float | None = None):
    """Returns (board points (N,3) mm, pixels (N,2), corner ids (N,)); N may be 0."""
    board = spec.board(square_mm)
    corners, ids, _, _ = cv2.aruco.CharucoDetector(board).detectBoard(gray)
    if ids is None or len(ids) == 0:
        return np.zeros((0, 3)), np.zeros((0, 2)), np.zeros(0, int)
    ids = np.asarray(ids).ravel().astype(int)
    obj = np.asarray(board.getChessboardCorners(), dtype=float)[ids]
    return obj, np.asarray(corners, dtype=float).reshape(-1, 2), ids


# ---------------------------------------------------------------- marker mat

@dataclass
class MarkerMat:
    marker_mm: float
    centers_mm: dict[int, tuple[float, float]]  # marker id -> (X, Y) in the mat frame
    dictionary: str = "DICT_5X5_250"
    paper_mm: tuple[float, float] = PAPER_MM["A3"]
    kind: str = "marker_mat"

    def corners_world(self, scale: float = 1.0) -> dict[int, np.ndarray]:
        """id -> (4,3) corners in OpenCV detection order (TL, TR, BR, BL as printed), mm.

        scale multiplies all coordinates (measured / designed size, if the print is off).
        """
        h = self.marker_mm / 2
        offs = np.array([[-h, h], [h, h], [h, -h], [-h, -h]])
        return {i: np.column_stack([(np.array(c) + offs) * scale, np.zeros(4)])
                for i, c in self.centers_mm.items()}

    def save(self, path: str | Path) -> None:
        d = asdict(self)
        d["centers_mm"] = {str(k): list(v) for k, v in self.centers_mm.items()}
        Path(path).write_text(json.dumps(d, indent=2))

    @staticmethod
    def load(path: str | Path) -> "MarkerMat":
        d = json.loads(Path(path).read_text())
        if d.get("kind") != "marker_mat":
            raise ValueError(f"{path} is not a marker mat spec")
        d["centers_mm"] = {int(k): tuple(v) for k, v in d["centers_mm"].items()}
        d["paper_mm"] = tuple(d["paper_mm"])
        return MarkerMat(**d)


def make_ring_mat(paper: tuple[float, float], n_markers: int, marker_mm: float, px_per_mm: float,
                  first_id: int = 100, margin_mm: float = 10.0,
                  dictionary: str = "DICT_5X5_250") -> MarkerMat:
    """n markers on a circle around the page centre, as far out as the page allows.

    Marker cells and marker corners are snapped to whole pixels so the rendered page matches the JSON.
    """
    cells = aruco_dictionary(dictionary).markerSize + 2
    cell_px = round(marker_mm / cells * px_per_mm)
    marker_mm = cells * cell_px / px_per_mm
    radius = min(paper) / 2 - margin_mm - marker_mm / np.sqrt(2)
    if radius <= marker_mm:
        raise ValueError("markers too large for this paper")
    if 2 * radius * np.sin(np.pi / n_markers) < marker_mm * np.sqrt(2) + 5:
        raise ValueError("markers would overlap; use fewer or smaller markers")
    side_px = cells * cell_px
    centers = {}
    for k in range(n_markers):
        a = np.pi / 2 + 2 * np.pi * k / n_markers
        # Top-left marker pixel on the page grid, then back to the mat frame (Y up, origin at centre).
        x0 = round(paper[0] / 2 * px_per_mm + radius * np.cos(a) * px_per_mm - side_px / 2)
        y0 = round(paper[1] / 2 * px_per_mm - radius * np.sin(a) * px_per_mm - side_px / 2)
        centers[first_id + k] = ((x0 + side_px / 2) / px_per_mm - paper[0] / 2,
                                 paper[1] / 2 - (y0 + side_px / 2) / px_per_mm)
    return MarkerMat(marker_mm, centers, dictionary, paper)


def mat_to_page_mm(mat: MarkerMat, X: np.ndarray, Y: np.ndarray):
    """Mat frame (Y up, origin at centre) -> page frame (y down, origin top-left)."""
    return mat.paper_mm[0] / 2 + X, mat.paper_mm[1] / 2 - Y


def render_mat_page(mat: MarkerMat, px_per_mm: float, caption: bool = True) -> np.ndarray:
    W, H = (round(v * px_per_mm) for v in mat.paper_mm)
    page = np.full((H, W), 255, np.uint8)
    side = round(mat.marker_mm * px_per_mm)
    for mid, (X, Y) in mat.centers_mm.items():
        bits = _marker_bits(mat.dictionary, mid)
        img = cv2.resize(bits, (side, side), interpolation=cv2.INTER_NEAREST)
        px, py = mat_to_page_mm(mat, X - mat.marker_mm / 2, Y + mat.marker_mm / 2)
        x0, y0 = round(px * px_per_mm), round(py * px_per_mm)
        page[y0:y0 + side, x0:x0 + side] = img
        cv2.putText(page, str(mid), (x0, y0 + side + round(4 * px_per_mm)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.09 * px_per_mm, 128, max(1, round(0.3 * px_per_mm)), cv2.LINE_AA)
    # Centre cross for placing the object.
    c = (W // 2, H // 2)
    arm = round(8 * px_per_mm)
    cv2.line(page, (c[0] - arm, c[1]), (c[0] + arm, c[1]), 160, max(1, round(0.3 * px_per_mm)))
    cv2.line(page, (c[0], c[1] - arm), (c[0], c[1] + arm), 160, max(1, round(0.3 * px_per_mm)))
    if caption:
        ring_bottom = mat.paper_mm[1] / 2 + max(np.hypot(*c_) for c_ in mat.centers_mm.values()) + mat.marker_mm
        _annotate(page, px_per_mm, [
            f"Turntable mat: {len(mat.centers_mm)} markers, {mat.dictionary}, marker {mat.marker_mm:.2f} mm "
            f"(ids {min(mat.centers_mm)}-{max(mat.centers_mm)})",
            "Print at 100% / actual size, glue flat on card. Measure a marker, pass it to estimate_poses --marker-mm.",
        ], top_mm=min(ring_bottom + 2, mat.paper_mm[1] - 25))
    return page


def detect_markers(gray: np.ndarray, dictionary: str, ids: set[int] | None = None) -> dict[int, np.ndarray]:
    """id -> (4,2) sub-pixel corners. Markers seen twice (impossible on our mat) are dropped."""
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    corners, found, _ = cv2.aruco.ArucoDetector(aruco_dictionary(dictionary), params).detectMarkers(gray)
    if found is None:
        return {}
    found = np.asarray(found).ravel().astype(int)
    out, dup = {}, set()
    for c, i in zip(corners, found):
        if ids is not None and i not in ids:
            continue
        if i in out:
            dup.add(i)
        out[i] = np.asarray(c, dtype=float).reshape(4, 2)
    for i in dup:
        del out[i]
    return out


# ---------------------------------------------------------------- page helpers

def _annotate(page: np.ndarray, px_per_mm: float, lines: list[str], top_mm: float) -> None:
    """Small caption plus a 100 mm scale bar, starting top_mm from the top of the page."""
    x0 = round(12 * px_per_mm)
    y = round(top_mm * px_per_mm)
    th = max(1, round(0.25 * px_per_mm))
    scale = 0.09 * px_per_mm
    for line in lines:
        y += round(4.5 * px_per_mm)
        cv2.putText(page, line, (x0, y), cv2.FONT_HERSHEY_SIMPLEX, scale, 0, th, cv2.LINE_AA)
    y += round(4 * px_per_mm)
    x1 = x0 + round(100 * px_per_mm)
    cv2.line(page, (x0, y), (x1, y), 0, th)
    for k in range(11):
        xk = x0 + round(10 * k * px_per_mm)
        cv2.line(page, (xk, y - round((2 if k % 5 == 0 else 1) * px_per_mm)), (xk, y), 0, th)
    cv2.putText(page, "100 mm", (x1 + round(2 * px_per_mm), y), cv2.FONT_HERSHEY_SIMPLEX, scale, 0, th, cv2.LINE_AA)


def save_page(page: np.ndarray, stem: str | Path, px_per_mm: float, pdf: bool = True) -> None:
    """Write <stem>.png and, for printing, <stem>.pdf at exact physical size."""
    from PIL import Image

    dpi = px_per_mm * MM_PER_INCH
    img = Image.fromarray(page)
    img.save(f"{stem}.png", dpi=(dpi, dpi))
    if pdf:
        img.save(f"{stem}.pdf", resolution=dpi)
