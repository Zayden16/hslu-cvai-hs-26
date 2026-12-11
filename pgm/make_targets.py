"""Generate the ChArUco calibration board and the ArUco turntable mat, for printing or for a screen.

    python -m pgm.make_targets --out targets                                   # A4 board + A3 mat PDFs
    python -m pgm.make_targets --out targets --board-screen 3024 1964 302.1    # board for a monitor/laptop
    python -m pgm.make_targets --out targets --mat-screen 2360 1640 247.6      # mat for a tablet

Screen sizes are W_PX H_PX WIDTH_MM: the display's native resolution and the measured width of its
visible area. Show the PNG full-screen; it has exactly the screen's resolution.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from .targets import (MM_PER_INCH, PAPER_MM, make_charuco_spec, make_ring_mat, render_charuco_page,
                      render_mat_page, save_page)

SCREEN_BOARD_MARGINS_MM = (8.0, 8.0, 8.0)  # no caption on screens
SCREEN_MAT_MARGIN_MM = 6.0


def paper_size(name: str, landscape: bool) -> tuple[float, float]:
    w, h = PAPER_MM[name.upper()]
    return (h, w) if landscape else (w, h)


def screen(values: list[float]) -> tuple[tuple[float, float], float]:
    """(W_PX, H_PX, WIDTH_MM) -> (visible area in mm, px per mm), assuming square pixels."""
    w_px, h_px, width_mm = values
    px_per_mm = w_px / width_mm
    return (width_mm, h_px / px_per_mm), px_per_mm


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("targets"))
    ap.add_argument("--dpi", type=int, default=600, help="print resolution")
    ap.add_argument("--dictionary", default="DICT_5X5_250")
    ap.add_argument("--board-paper", default="A4", choices=sorted(PAPER_MM))
    ap.add_argument("--board-screen", type=float, nargs=3, metavar=("W_PX", "H_PX", "WIDTH_MM"),
                    help="make the board for this screen instead of paper")
    ap.add_argument("--squares", type=int, nargs=2, default=(9, 6), metavar=("X", "Y"))
    ap.add_argument("--mat-paper", default="A3", choices=sorted(PAPER_MM))
    ap.add_argument("--mat-screen", type=float, nargs=3, metavar=("W_PX", "H_PX", "WIDTH_MM"),
                    help="make the mat for this screen (tablet on the turntable) instead of paper")
    ap.add_argument("--markers", type=int, default=8, help="number of markers on the mat")
    ap.add_argument("--marker-mm", type=float, help="mat marker side length (default 40 printed, 25 on a screen)")
    ap.add_argument("--first-id", type=int, default=100,
                    help="first mat marker id (board uses 0..n, keep them disjoint)")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    print_ppm = a.dpi / MM_PER_INCH

    n_board_markers = a.squares[0] * a.squares[1] // 2
    if a.first_id < n_board_markers:
        ap.error(f"--first-id must be >= {n_board_markers} so mat and board markers differ")

    if a.board_screen:
        paper, ppm = screen(a.board_screen)
        spec = make_charuco_spec(paper, *a.squares, ppm, margins_mm=SCREEN_BOARD_MARGINS_MM, dictionary=a.dictionary)
        stem, page = a.out / "charuco_screen", render_charuco_page(spec, ppm, caption=False)
        save_page(page, stem, ppm, pdf=False)
        print(f"board: {page.shape[1]}x{page.shape[0]} px, squares {spec.square_mm:.2f} mm on screen -> {stem}.png")
    else:
        spec = make_charuco_spec(paper_size(a.board_paper, landscape=True), *a.squares, print_ppm,
                                 dictionary=a.dictionary)
        stem = a.out / "charuco_board"
        save_page(render_charuco_page(spec, print_ppm), stem, print_ppm)
        print(f"board: {a.squares[0]}x{a.squares[1]} squares of {spec.square_mm:.2f} mm, "
              f"markers {spec.marker_mm:.2f} mm -> {stem}.pdf")
    spec.save(f"{stem}.json")

    if a.mat_screen:
        paper, ppm = screen(a.mat_screen)
        mat = make_ring_mat(paper, a.markers, a.marker_mm or 25.0, ppm, first_id=a.first_id,
                            margin_mm=SCREEN_MAT_MARGIN_MM, dictionary=a.dictionary)
        stem, page = a.out / "marker_mat_screen", render_mat_page(mat, ppm, caption=False)
        save_page(page, stem, ppm, pdf=False)
        dest = f"{stem}.png ({page.shape[1]}x{page.shape[0]} px)"
    else:
        mat = make_ring_mat(paper_size(a.mat_paper, landscape=False), a.markers, a.marker_mm or 40.0, print_ppm,
                            first_id=a.first_id, dictionary=a.dictionary)
        stem = a.out / "marker_mat"
        save_page(render_mat_page(mat, print_ppm), stem, print_ppm)
        dest = f"{stem}.pdf"
    mat.save(f"{stem}.json")
    radius = max((x * x + y * y) ** 0.5 for x, y in mat.centers_mm.values())
    print(f"mat: {a.markers} markers of {mat.marker_mm:.2f} mm on a {radius:.1f} mm radius ring, "
          f"ids {min(mat.centers_mm)}-{max(mat.centers_mm)}, free centre "
          f"{2 * (radius - mat.marker_mm / 2 ** 0.5):.0f} mm across -> {dest}")


if __name__ == "__main__":
    main()
