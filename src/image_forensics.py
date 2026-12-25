"""Error Level Analysis (ELA) screenshot forensics for KavachLens.

Provides lightweight, explainable ELA-based tampering cues for payment
screenshots and other JPEG images.

Important:
    The risk score returned by this module is an UNCALIBRATED HEURISTIC
    score (0-100) intended only as a preliminary screening signal. It is
    NOT a calibrated probability of forgery and must NOT be treated as
    definitive proof of authenticity or tampering.
"""

from __future__ import annotations

import argparse
import io
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFont, ImageOps


DISCLAIMER = (
    "Uncalibrated heuristic ELA risk score (0-100) for screening only. "
    "Not a probability of forgery or definitive forensic proof."
)


@dataclass
class ELAReport:
    """Structured result from Error Level Analysis."""

    image_path: str
    image_format: str | None
    width: int
    height: int
    jpeg_quality: int
    block_size: int
    num_blocks: int
    hotspot_blocks: int
    hotspot_ratio: float
    mean_error: float
    max_error: float
    std_error: float
    hotspot_threshold: float
    ela_risk_score: float
    score_calibrated: bool = False
    disclaimer: str = DISCLAIMER
    warnings: list[str] = field(default_factory=list)
    hotspot_coords: list[list[int]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_image_as_rgb(image_path: str | Path) -> tuple[Image.Image, str | None]:
    """Load an image safely as RGB, compositing transparent images onto white.

    Applies EXIF orientation correction when present.

    Returns:
        A tuple of (rgb_image, original_format).
    """
    path = Path(image_path)
    with Image.open(path) as img:
        original_format = img.format
        img = ImageOps.exif_transpose(img)

        if img.mode in ("RGBA", "LA") or (
            img.mode == "P" and "transparency" in img.info
        ):
            rgba = img.convert("RGBA")
            background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            composited = Image.alpha_composite(background, rgba)
            rgb = composited.convert("RGB")
        else:
            rgb = img.convert("RGB")

        return rgb.copy(), original_format


def compute_ela_image(
    rgb_image: Image.Image,
    jpeg_quality: int = 90,
    scale: float | None = None,
) -> tuple[Image.Image, np.ndarray]:
    """Re-save an RGB image as JPEG in memory and compute enhanced ELA diff.

    Args:
        rgb_image: Input PIL image in RGB mode.
        jpeg_quality: JPEG recompression quality (default 90).
        scale: Optional manual multiplier for visual enhancement. If None,
            automatically scales so the maximum residual maps to 255.

    Returns:
        A tuple of (enhanced_ela_pil_image, raw_diff_array_float32).
    """
    if rgb_image.mode != "RGB":
        rgb_image = rgb_image.convert("RGB")

    buffer = io.BytesIO()
    rgb_image.save(buffer, format="JPEG", quality=jpeg_quality)
    buffer.seek(0)

    with Image.open(buffer) as resaved:
        resaved_rgb = resaved.convert("RGB")
        raw_diff_img = ImageChops.difference(rgb_image, resaved_rgb)
        raw_diff = np.asarray(raw_diff_img, dtype=np.float32)

    max_val = float(raw_diff.max()) if raw_diff.size else 0.0
    if scale is None:
        eff_scale = 255.0 / max_val if max_val > 0 else 1.0
    else:
        eff_scale = float(scale)

    enhanced = np.clip(raw_diff * eff_scale, 0, 255).astype(np.uint8)
    ela_image = Image.fromarray(enhanced, mode="RGB")
    return ela_image, raw_diff


def find_block_hotspots(
    raw_diff: np.ndarray,
    block_size: int = 16,
    z_threshold: float = 2.5,
    min_block_error: float = 1.5,
) -> tuple[list[tuple[int, int, int, int]], dict[str, float]]:
    """Split the ELA error map into block_size x block_size blocks to find hotspots.

    A block is flagged as a hotspot when its mean error exceeds both:
        max(mean_error + z_threshold * std_error, min_block_error)

    Returns:
        A tuple of (list of (x1, y1, x2, y2) hotspot boxes, summary stats dict).
    """
    height, width = raw_diff.shape[:2]
    gray_error = raw_diff.mean(axis=2) if raw_diff.ndim == 3 else raw_diff

    block_means: list[float] = []
    block_boxes: list[tuple[int, int, int, int]] = []

    for y in range(0, height, block_size):
        for x in range(0, width, block_size):
            y2 = min(y + block_size, height)
            x2 = min(x + block_size, width)
            block = gray_error[y:y2, x:x2]
            if block.size == 0:
                continue
            block_means.append(float(block.mean()))
            block_boxes.append((x, y, x2, y2))

    if not block_means:
        return [], {
            "num_blocks": 0,
            "mean_error": 0.0,
            "max_error": 0.0,
            "std_error": 0.0,
            "hotspot_threshold": 0.0,
            "hotspot_ratio": 0.0,
        }

    means_arr = np.asarray(block_means, dtype=np.float32)
    mean_err = float(means_arr.mean())
    std_err = float(means_arr.std())
    max_err = float(means_arr.max())
    threshold = max(mean_err + z_threshold * std_err, min_block_error)

    hotspots = [
        box for box, b_mean in zip(block_boxes, block_means) if b_mean > threshold
    ]
    hotspot_ratio = float(len(hotspots) / len(block_boxes))

    stats = {
        "num_blocks": len(block_boxes),
        "mean_error": mean_err,
        "max_error": max_err,
        "std_error": std_err,
        "hotspot_threshold": float(threshold),
        "hotspot_ratio": hotspot_ratio,
    }
    return hotspots, stats


def compute_heuristic_risk_score(
    hotspot_ratio: float,
    mean_error: float,
    max_error: float,
    std_error: float,
) -> float:
    """Compute an uncalibrated heuristic ELA risk score in [0, 100].

    Combines localized hotspot concentration and block error contrast
    (peak-to-mean spike) into a simple screening score.
    """
    if mean_error <= 0.0 and max_error <= 0.0:
        return 0.0

    # Peak-to-mean spike indicates localized regions with much higher residual.
    spike_ratio = max_error / max(mean_error, 0.25)
    spike_component = min(max((spike_ratio - 1.5) / 5.0, 0.0), 1.0)

    # Localized edits typically flag a small-to-moderate fraction of blocks.
    hotspot_component = min(hotspot_ratio / 0.12, 1.0)

    # Variance relative to mean captures uneven compression history.
    cv = std_error / max(mean_error, 0.25)
    variance_component = min(max((cv - 0.35) / 1.5, 0.0), 1.0)

    raw_score = 100.0 * (
        0.45 * hotspot_component
        + 0.35 * spike_component
        + 0.20 * variance_component
    )
    return round(float(np.clip(raw_score, 0.0, 100.0)), 2)


def draw_hotspot_overlay(
    image: Image.Image,
    hotspots: list[tuple[int, int, int, int]],
    outline_color: tuple[int, int, int] = (255, 0, 0),
    line_width: int = 2,
) -> Image.Image:
    """Draw red rectangles over suspicious ELA hotspot blocks."""
    overlay = image.convert("RGB").copy()
    draw = ImageDraw.Draw(overlay)
    for x1, y1, x2, y2 in hotspots:
        draw.rectangle(
            [x1, y1, max(x1, x2 - 1), max(y1, y2 - 1)],
            outline=outline_color,
            width=line_width,
        )
    return overlay


def analyze_image(
    image_path: str | Path,
    jpeg_quality: int = 90,
    block_size: int = 16,
    z_threshold: float = 2.5,
    min_block_error: float = 1.5,
    ela_scale: float | None = None,
) -> tuple[ELAReport, Image.Image, Image.Image]:
    """Run full ELA analysis on an image file.

    Returns:
        (report, enhanced_ela_image, overlay_image)
    """
    path = Path(image_path)
    rgb_image, original_format = load_image_as_rgb(path)
    width, height = rgb_image.size

    warnings: list[str] = []
    if original_format and original_format.upper() not in ("JPEG", "JPG"):
        warnings.append(
            f"Input format is {original_format} (non-JPEG). ELA is designed for "
            "lossy JPEG compression histories and may produce false positives on "
            "PNG/WebP/lossless screenshots."
        )
    elif not original_format:
        warnings.append(
            "Could not detect original image format. ELA results may be unreliable."
        )

    if width < 256 or height < 256:
        warnings.append(
            f"Tiny image ({width}x{height}px). Low resolution limits block-level "
            "ELA reliability."
        )

    ela_image, raw_diff = compute_ela_image(
        rgb_image, jpeg_quality=jpeg_quality, scale=ela_scale
    )
    hotspots, stats = find_block_hotspots(
        raw_diff,
        block_size=block_size,
        z_threshold=z_threshold,
        min_block_error=min_block_error,
    )

    if stats["mean_error"] < 0.8 and stats["max_error"] < 3.0:
        warnings.append(
            "Very low ELA residuals detected. The image may have been heavily "
            "recompressed (e.g., via WhatsApp/messaging apps), saved uniformly, "
            "or stripped of prior editing traces."
        )

    risk_score = compute_heuristic_risk_score(
        hotspot_ratio=stats["hotspot_ratio"],
        mean_error=stats["mean_error"],
        max_error=stats["max_error"],
        std_error=stats["std_error"],
    )

    overlay_image = draw_hotspot_overlay(rgb_image, hotspots)

    report = ELAReport(
        image_path=str(path),
        image_format=original_format,
        width=width,
        height=height,
        jpeg_quality=jpeg_quality,
        block_size=block_size,
        num_blocks=int(stats["num_blocks"]),
        hotspot_blocks=len(hotspots),
        hotspot_ratio=round(stats["hotspot_ratio"], 6),
        mean_error=round(stats["mean_error"], 4),
        max_error=round(stats["max_error"], 4),
        std_error=round(stats["std_error"], 4),
        hotspot_threshold=round(stats["hotspot_threshold"], 4),
        ela_risk_score=risk_score,
        warnings=warnings,
        hotspot_coords=[[x1, y1, x2, y2] for x1, y1, x2, y2 in hotspots],
    )
    return report, ela_image, overlay_image


def _load_demo_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Try loading a crisp TrueType font, falling back to Pillow's default."""
    for candidate in ("DejaVuSans-Bold.ttf", "arial.ttf", "arialbd.ttf"):
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _create_base_receipt(amount_text: str) -> Image.Image:
    """Render a simple synthetic UPI-style payment receipt."""
    width, height = 640, 820
    img = Image.new("RGB", (width, height), (245, 247, 250))
    draw = ImageDraw.Draw(img)

    # Outer card
    draw.rounded_rectangle(
        [36, 36, width - 36, height - 36],
        radius=24,
        fill=(255, 255, 255),
        outline=(210, 218, 226),
        width=2,
    )
    # Header banner
    draw.rounded_rectangle(
        [36, 36, width - 36, 170],
        radius=24,
        fill=(22, 130, 92),
    )
    draw.rectangle([36, 140, width - 36, 170], fill=(22, 130, 92))

    font_title = _load_demo_font(34)
    font_amt = _load_demo_font(56)
    font_body = _load_demo_font(24)
    font_small = _load_demo_font(20)

    draw.text((72, 74), "PAYMENT SUCCESSFUL", fill=(255, 255, 255), font=font_title)
    draw.text((72, 122), "KavachLens Synthetic Demo Receipt", fill=(215, 245, 232), font=font_small)

    # Amount block
    draw.text((72, 220), "Amount Paid", fill=(100, 110, 125), font=font_body)
    draw.text((72, 260), amount_text, fill=(20, 28, 38), font=font_amt)

    draw.line([72, 355, width - 72, 355], fill=(225, 230, 236), width=2)

    rows = [
        ("Paid To", "Demo Merchant Pvt Ltd"),
        ("UPI ID", "merchant.demo@okaxis"),
        ("Txn ID", "KL202612250098412"),
        ("Date", "25 Dec 2026, 21:00 IST"),
        ("Status", "Completed"),
        ("Bank Ref", "635912884017"),
    ]
    y = 395
    for label, value in rows:
        draw.text((72, y), label, fill=(110, 120, 132), font=font_body)
        draw.text((240, y), value, fill=(30, 38, 48), font=font_body)
        y += 58

    return img


def run_demo(
    output_dir: str | Path = "outputs",
    jpeg_quality: int = 90,
    block_size: int = 16,
) -> dict[str, dict[str, Any]]:
    """Generate authentic vs. spliced synthetic receipts and run ELA on both."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    authentic_path = out_dir / "demo_receipt_authentic.jpg"
    tampered_path = out_dir / "demo_receipt_tampered.jpg"

    # 1. Authentic receipt saved uniformly at JPEG quality 60.
    base_receipt = _create_base_receipt("INR 450.00")
    base_receipt.save(authentic_path, format="JPEG", quality=60)

    # 2. Tampered receipt: reload the Q60 base, splice an edited amount region
    #    rendered freshly, and save the composite at higher quality (Q92) so the
    #    edited region exhibits a stronger ELA residual mismatch.
    with Image.open(authentic_path) as reloaded:
        tampered = reloaded.convert("RGB").copy()

    # Save an edited amount patch at Q98 then paste over the Q60 background.
    patch_box = (64, 250, 460, 336)
    edited_canvas = _create_base_receipt("INR 45,000.00")
    patch = edited_canvas.crop(patch_box)
    patch_buf = io.BytesIO()
    patch.save(patch_buf, format="JPEG", quality=98)
    patch_buf.seek(0)
    with Image.open(patch_buf) as patch_q98:
        tampered.paste(patch_q98.convert("RGB"), patch_box[:2])

    tampered.save(tampered_path, format="JPEG", quality=92)

    results: dict[str, dict[str, Any]] = {}
    for label, img_path in (
        ("authentic", authentic_path),
        ("tampered", tampered_path),
    ):
        report, ela_img, overlay_img = analyze_image(
            img_path, jpeg_quality=jpeg_quality, block_size=block_size
        )
        ela_out = out_dir / f"demo_receipt_{label}_ela.png"
        overlay_out = out_dir / f"demo_receipt_{label}_overlay.png"
        ela_img.save(ela_out, format="PNG")
        overlay_img.save(overlay_out, format="PNG")

        report_dict = report.to_dict()
        report_dict["ela_image_path"] = str(ela_out)
        report_dict["overlay_image_path"] = str(overlay_out)
        results[label] = report_dict

    return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="KavachLens Error Level Analysis (ELA) screenshot forensics."
    )
    parser.add_argument(
        "image",
        nargs="?",
        help="Path to an image file to analyze.",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help=(
            "Generate authentic (Q60) and edited (Q92) synthetic receipts in "
            "outputs/, save ELA and overlay PNGs, and print JSON reports."
        ),
    )
    parser.add_argument(
        "--output-dir",
        default="outputs",
        help="Directory to write demo or output artifacts (default: outputs).",
    )
    parser.add_argument(
        "--quality",
        type=int,
        default=90,
        help="JPEG re-save quality for ELA (default: 90).",
    )
    parser.add_argument(
        "--block-size",
        type=int,
        default=16,
        help="Block size in pixels for hotspot detection (default: 16).",
    )
    parser.add_argument(
        "--z-threshold",
        type=float,
        default=2.5,
        help="Standard-deviation multiplier for hotspot threshold (default: 2.5).",
    )
    parser.add_argument(
        "--save-ela",
        default=None,
        help="Optional path to save the enhanced ELA PNG.",
    )
    parser.add_argument(
        "--save-overlay",
        default=None,
        help="Optional path to save the hotspot overlay PNG.",
    )
    parser.add_argument(
        "--include-coords",
        action="store_true",
        help="Include full list of hotspot block coordinates in JSON output.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.demo:
        results = run_demo(
            output_dir=args.output_dir,
            jpeg_quality=args.quality,
            block_size=args.block_size,
        )
        if not args.include_coords:
            for item in results.values():
                item.pop("hotspot_coords", None)
        print(json.dumps(results, indent=2))
        return 0

    if not args.image:
        parser.error("Provide an image path or use --demo.")

    report, ela_img, overlay_img = analyze_image(
        args.image,
        jpeg_quality=args.quality,
        block_size=args.block_size,
        z_threshold=args.z_threshold,
    )

    if args.save_ela:
        Path(args.save_ela).parent.mkdir(parents=True, exist_ok=True)
        ela_img.save(args.save_ela, format="PNG")
    if args.save_overlay:
        Path(args.save_overlay).parent.mkdir(parents=True, exist_ok=True)
        overlay_img.save(args.save_overlay, format="PNG")

    payload = report.to_dict()
    if not args.include_coords:
        payload.pop("hotspot_coords", None)
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
