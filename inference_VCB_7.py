# -*- coding: utf-8 -*-
"""
VCB inference pipeline (with manual class override):
- Classify an image with an ONNX model (compartment/class).
- If predicted class is "irrelevant", return an "awaiting_class" status and a list
  of non-irrelevant classes for the user to select (override).
- If an override class is provided (and valid, non-irrelevant), continue the pipeline
  using that class as if it were predicted by the model.
- Detect regions with LandingAI "agentic" detection using class-specific prompts.
- Optionally rotate input for BUSBAR TOP, and upsample radiometric data to RGB size.
- Run SAM to get segmentation masks per detection box.
- SPECIAL FLOW for selected classes:
    * Build a global color scale (vmin/vmax from percentiles; discrete bands).
    * Show ALL bands for aesthetics (quantized overlay) but compute metrics
      (min/max/delta) on cleaned per-region overlays.
    * Merge overlapping detection boxes (IoU/IoA) and optionally NMS.
- DEFAULT FLOW for other classes:
    * Union mask, percentiles, automatic band count from colorbar ticks,
      clean small bands/islands, overlay, and annotate min/max.

Output dict (same schema as RMU version):
{
  "status": "ok" | "awaiting_class" | "error",
  "image": [base64_png, ...],
  "max_temp": [float, ...],
  "min_temp": [float, ...],
  "compartment_type": [str, ...],    # normalized labels
  "message": str | None,
  "options": [str, ...],             # when awaiting_class
  "predicted_class": str | None,
  "selected_class": str | None
}
"""

# ========= Imports =========
import os
import io
import base64
import requests
import numpy as np
import cv2
import torch
import onnxruntime as ort

from PIL import Image
from torchvision import transforms

import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, BoundaryNorm

from scipy.ndimage import zoom, rotate, gaussian_filter, label

import supervision as sv
from segment_anything import sam_model_registry, SamPredictor


# ============ CONFIG (EDIT PATHS) ============
ONNX_PATH = "daniel_vcb_classification_model_2.onnx"

SAM_MODEL_TYPE = "vit_h"
SAM_CHECKPOINT = "sam_vit_h_4b8939.pth"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

API_URL = "https://api.va.landing.ai/v1/tools/agentic-object-detection"
API_TOKEN_B64 = os.getenv(
    "LANDINGAI_TOKEN",
    # Demo key placeholder (replace with your own via env var in production)
    "cG5od3NtN3p4bjltb21tNzh2dWdyOlRQT29ZT09MTVhrWjRONFdiR0JqT3laRklHZlowT09Y"
)

GAUSS_SIGMA = 1.0        # Gaussian smoothing sigma for overlays
ROTATE_DEG = 10          # Rotation adjustment (used for BUSBAR TOP)
P_LOW, P_HIGH = 2, 98    # Percentiles for color scaling

# ====== Class Catalog (used for classifier output + UI options) ======
ALL_CLASSES = [
    # --- VCB primary classes (non-irrelevant) ---
    "1 CORE CABLE",
    "3 CORE CABLE",
    "BUSBAR SIDE",
    "BUSBAR TOP",
    "CABLE",
    "CB CLOSE DOOR",
    "CB OPEN DOOR",
    "PT",

    # --- Irrelevant buckets (will early-exit) ---
    "x_Irrelevant-case_FEEDER PILLAR",
    "x_Irrelevant-case_RMU-1 CORE CABLE",
    "x_Irrelevant-case_RMU-3 CORE CABLE",
    "x_Irrelevant-case_RMU-TOP RED (T2)",
    "x_Irrelevant-case_RMU-TOP SILVER (T2)",
    "x_Irrelevant-case_RMU_(T1)CABLE BODY",
    "x_Irrelevant-case_RMU_(T1)WHOLE IMAGE",
    "x_Irrelevant-case_RMU_(T1)CABLE FEEDER",
    "x_Irrelevant-case_RMU_(T2)FRONT RED",
    "x_Irrelevant-case_RMU_(T2)FRONT SILVER",
    "x_Irrelevant-case_THERMAL IMAGE",
    "x_Irrelevant-case_TRANSFORMER",
    "x_Irrelevant-case_TRANSFORMER- PT",
    "x_Irrelevant-case_TRANSFORMER-1 CORE CABLE",
    "x_Irrelevant-case_TRANSFORMER-3 CORE CABLE",
]
NON_IRRELEVANT_CLASSES = [c for c in ALL_CLASSES if not c.startswith("x_Irrelevant-case_")]

# Class-specific cleaning thresholds (as % of FULL IMAGE area)
MIN_AREA_PCT = {
    "CB OPEN DOOR": 1.0,
    "BUSBAR SIDE": 0.5,
    "BUSBAR TOP": 1.0,
    "default": 0.5,
}
MIN_ISLAND_PCT = {
    "CB OPEN DOOR": 0.5,
    "BUSBAR SIDE": 0.5,
    "BUSBAR TOP": 1.0,
    "default": 0.5,
}

# Optional: permissive thresholds for some irrelevant small-mask classes (kept for completeness)
MIN_AREA_PCT["x_Irrelevant-case_TRANSFORMER-1 CORE CABLE"] = 0.1
MIN_ISLAND_PCT["x_Irrelevant-case_TRANSFORMER-1 CORE CABLE"] = 0.05
MIN_AREA_PCT["x_Irrelevant-case_TRANSFORMER-3 CORE CABLE"] = 0.1
MIN_ISLAND_PCT["x_Irrelevant-case_TRANSFORMER-3 CORE CABLE"] = 0.05

# SPECIAL FLOW applies only to these (non-irrelevant) classes
SPECIAL_FLOW_CLASSES = {
    "1 CORE CABLE",
    "3 CORE CABLE",
    "CB CLOSE DOOR",
}

# --- Per-region outputs for SPECIAL FLOW (optional local saving) ---
SAVE_PER_REGION = False
PER_REGION_OUTDIR = None    # None => same folder as IMAGE_PATH
REGION_FILENAME_PATTERN = "{base}_region{idx}.png"


# ---------- Helpers -------------

def normalize_class_name(class_name: str) -> str:
    if 'Irrelevant' in class_name:
        return "irrelevant"
    if class_name == '1 CORE CABLE':
        return "1_core_cable_entry"
    if class_name == '3 CORE CABLE':
        return "3_core_cable_entry"
    return class_name.lower().replace(" ", "_").replace("(", "").replace(")", "").replace("-", "_")


def classify(session, img_path):
    """Run ONNX classifier and return the predicted class label."""
    classes = ALL_CLASSES
    prep = transforms.Compose([
        transforms.Resize(256), transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])
    x = prep(Image.open(img_path).convert("RGB")).unsqueeze(0).numpy()
    out = session.run(None, {session.get_inputs()[0].name: x})
    return classes[int(np.argmax(out[0], 1)[0])]


def det_prompts():
    """Return class-specific prompts for the LandingAI detection API."""
    return {
        # -------- VCB (non-irrelevant) --------
        "1 CORE CABLE": "pipe and cable",
        "3 CORE CABLE": "pipe and cable",
        "BUSBAR SIDE": "metallic protruding rectangular panel",
        "BUSBAR TOP": "top flat metallic surface of the electrical cabinet, located above the doors and below any components or fuse blocks",
        "CABLE": "door",
        "CB CLOSE DOOR": "door",
        "CB OPEN DOOR": "breaker box",
        "PT": (
            "Detect and localize only the rectangular metallic box mounted horizontally at "
            "the top of the equipment. This box has flat surfaces, a uniform grey color, and "
            "is elevated by vertical support rods. Exclude all surrounding components."
        ),

        # -------- Irrelevant buckets --------
        "x_Irrelevant-case_FEEDER PILLAR":
            "Detect and segment the entire electrical fuse panel as a single unit, covering all fuse modules inside",
        "x_Irrelevant-case_RMU-1 CORE CABLE":
            "Detect and segment only the thick black cylindrical body of the power cables, excluding any colored tape, bands, labels, or markings wrapped around them.",
        "x_Irrelevant-case_RMU-3 CORE CABLE":
            "At the center of the image, detect the large vertical black object and ignore all objects attached to it",
        "x_Irrelevant-case_RMU-TOP RED (T2)":
            "Top flat metallic surface of the electrical cabinet, located above the doors and below any components or fuse blocks",
        "x_Irrelevant-case_RMU-TOP SILVER (T2)":
            "Top flat metallic surface of the electrical cabinet, located above the doors and below any components or fuse blocks",
        "x_Irrelevant-case_RMU_(T1)CABLE BODY":
            "Detect and segment only the thick black cylindrical cable body; exclude labels/tape/markings and surrounding hardware.",
        "x_Irrelevant-case_RMU_(T1)WHOLE IMAGE":
            "Detect and segment the entire RMU assembly visible in the image as a single object; ignore the surrounding environment.",
        "x_Irrelevant-case_RMU_(T1)CABLE FEEDER": "mounted electrical box",
        "x_Irrelevant-case_RMU_(T2)FRONT RED":
            "Segment only front-facing cabinet doors with a clearly visible handle or pull. Exclude flat panels without a handle.",
        "x_Irrelevant-case_RMU_(T2)FRONT SILVER":
            "Segment only front-facing cabinet doors with a clearly visible handle or pull. Exclude flat panels without a handle.",
        "x_Irrelevant-case_THERMAL IMAGE": "THERMAL",
        "x_Irrelevant-case_TRANSFORMER":
            "Detect only the radiator fins area of the transformer: the grill of narrow vertical metallic slats.",
        "x_Irrelevant-case_TRANSFORMER- PT": (
            "Detect and localize only the rectangular metallic box mounted horizontally at the top; "
            "exclude pipes/filters/rods/base platform."
        ),
        "x_Irrelevant-case_TRANSFORMER-1 CORE CABLE": (
            "Detect and localize only the three connector heads at the very top; exclude insulators/cables/base."
        ),
        "x_Irrelevant-case_TRANSFORMER-3 CORE CABLE":
            "Detect the group of thick red power cables entering the panel, not the metallic fence or background",
    }


def call_det(img_path, prompt, rot=False):
    """
    Call LandingAI detection API with the given prompt.
    If rot=True, rotate a temporary copy before upload.
    Returns Nx4 array of [x0,y0,x1,y1] boxes or None on failure.
    """
    if not API_TOKEN_B64:
        return None
    try:
        if rot:
            img = cv2.imread(img_path)
            h, w = img.shape[:2]
            M = cv2.getRotationMatrix2D((w // 2, h // 2), ROTATE_DEG, 1)
            img = cv2.warpAffine(
                img, M, (w, h),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(0, 0, 0),
            )
            ok, buf = cv2.imencode(".png", img)
            files = {"image": ("rot.png", io.BytesIO(buf.tobytes()), "image/png")}
            res = requests.post(
                API_URL,
                headers={"Authorization": f"Basic {API_TOKEN_B64}"},
                files=files,
                data={"prompts": prompt, "model": "agentic"},
                timeout=30,
            )
        else:
            with open(img_path, "rb") as fh:
                files = {"image": fh}
                res = requests.post(
                    API_URL,
                    headers={"Authorization": f"Basic {API_TOKEN_B64}"},
                    files=files,
                    data={"prompts": prompt, "model": "agentic"},
                    timeout=30,
                )

        res.raise_for_status()
        js = res.json()
        raw = js.get("data") or js.get("predictions") or []
        items = raw[0] if raw and isinstance(raw[0], list) else raw
        if not items:
            return None
        return np.array([d["bounding_box"] for d in items], np.int32)
    except Exception:
        return None


def ensure_boxes(shape, boxes, centered=False):
    """
    If centered=True, keep only the box closest to the image center.
    If boxes is empty, return the full-image box.
    """
    h, w = shape[:2]
    if boxes is None or len(boxes) == 0:
        return np.array([[0, 0, w - 1, h - 1]], np.int32)
    if centered:
        c = np.array([w / 2, h / 2])
        bcent = np.vstack([[(x0 + x1) / 2, (y0 + y1) / 2]
                           for x0, y0, x1, y1 in boxes])
        return boxes[[int(np.argmin(np.linalg.norm(bcent - c, 1)))]]
    return boxes


def upsample(temp, target_h, target_w, rotate_it):
    """
    Nearest-neighbor upsample of the radiometric array to match RGB size.
    Optionally apply rotation (for BUSBAR TOP).
    """
    tmp = zoom(temp, (target_h / temp.shape[0], target_w / temp.shape[1]), order=0)
    if rotate_it:
        tmp = rotate(tmp, ROTATE_DEG, reshape=False, order=0, mode='constant', cval=np.nan)
    return tmp


def sam_masks(img_bgr, boxes):
    """
    Run SAM with the provided detection boxes; keep the largest mask per box.
    Returns (masks_list, rgb_image).
    """
    predictor = SamPredictor(
        sam_model_registry[SAM_MODEL_TYPE](checkpoint=SAM_CHECKPOINT).to(device=DEVICE)
    )
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    predictor.set_image(rgb)
    masks = []
    for b in boxes:
        m, _, _ = predictor.predict(box=b, multimask_output=True)
        det = sv.Detections(xyxy=sv.mask_to_xyxy(m), mask=m, class_id=np.zeros(len(m), int))
        if len(det):
            # keep largest per box
            masks.extend(det[det.area == det.area.max()].mask.astype(bool))
    if not masks:
        masks = [np.ones(rgb.shape[:2], bool)]
    return masks, rgb


def combine(masks, H, W):
    """Union of boolean masks to a single combined mask."""
    comb = np.zeros((H, W), bool)
    for m in masks:
        if m.shape != (H, W):
            m = cv2.resize(m.astype(np.uint8), (W, H), cv2.INTER_NEAREST).astype(bool)
        comb |= m
    return comb


def auto_bands_from_ticks(data_for_ticks, vmin, vmax):
    """
    Create an invisible figure to let Matplotlib choose colorbar ticks
    and derive the number of bands from tick count.
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.axis('off')
    im = ax.imshow(data_for_ticks, cmap='jet',
                   norm=Normalize(vmin=vmin, vmax=vmax), alpha=0.6)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    used_ticks = cbar.get_ticks()
    plt.close(fig)
    num_ticks = len(used_ticks)
    num_bands = max(num_ticks - 1, 3)  # at least 3 bands
    return num_bands


def clean(masked, vals, min_pct, is_pct):
    """
    Remove small bands and small islands inside bands based on absolute pixel counts
    derived from percentages of the FULL IMAGE area.
    """
    H, W = masked.shape
    area = H * W
    min_band = (min_pct / 100) * area
    min_is = (is_pct / 100) * area
    out = np.zeros_like(masked)
    for i in range(len(vals) - 1):
        lo, hi = vals[i], vals[i + 1]
        band = (masked >= lo) & (masked < hi)
        if band.sum() < min_band:
            continue
        lab, n = label(band)
        for cid in range(1, n + 1):
            comp = (lab == cid)
            if comp.sum() >= min_is:
                out[comp] = (lo + hi) / 2
    return out


def minmax(arr):
    """Return (min, max, delta) for non-NaN values; NaNs if no valid data."""
    v = arr[~np.isnan(arr)]
    if v.size == 0:
        return np.nan, np.nan, np.nan
    return float(v.min()), float(v.max()), float(v.max() - v.min())


# ---------- Box merging / NMS helpers ----------

def _iou_xyxy(a, b):
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    iw, ih = max(0, ix1 - ix0), max(0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = (ax1 - ax0) * (ay1 - ay0)
    area_b = (bx1 - bx0) * (by1 - by0)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def merge_overlapping_boxes(boxes, iou_thresh=0.5, ioa_thresh=0.8):
    """Merge boxes when they are heavily overlapping (IoU) or nested (IoA)."""
    if boxes is None or len(boxes) <= 1:
        return boxes
    boxes = boxes.astype(np.int32)

    merged = True
    while merged:
        merged = False
        n = len(boxes)
        used = np.zeros(n, dtype=bool)
        out = []
        for i in range(n):
            if used[i]:
                continue
            ax0, ay0, ax1, ay1 = boxes[i]
            a = np.array([ax0, ay0, ax1, ay1], dtype=np.int32)
            area_a = (ax1 - ax0) * (ay1 - ay0)

            for j in range(i + 1, n):
                if used[j]:
                    continue
                bx0, by0, bx1, by1 = boxes[j]
                area_b = (bx1 - bx0) * (by1 - by0)

                ix0, iy0 = max(ax0, bx0), max(ay0, by0)
                ix1, iy1 = min(ax1, bx1), min(ay1, by1)
                iw, ih = max(0, ix1 - ix0), max(0, iy1 - iy0)
                inter = iw * ih
                if inter <= 0:
                    continue

                union = area_a + area_b - inter
                iou = inter / union if union > 0 else 0.0
                ioa = inter / max(1, min(area_a, area_b))

                if (iou >= iou_thresh) or (ioa >= ioa_thresh):
                    ax0, ay0 = min(ax0, bx0), min(ay0, by0)
                    ax1, ay1 = max(ax1, bx1), max(ay1, by1)
                    a = np.array([ax0, ay0, ax1, ay1], dtype=np.int32)
                    area_a = (ax1 - ax0) * (ay1 - ay0)
                    used[j] = True
                    merged = True

            used[i] = True
            out.append(a)

        boxes = np.unique(np.array(out, dtype=np.int32), axis=0)
    return boxes


def nms_greedy_no_score(boxes, iou_thresh=0.65, prefer="area"):
    """Simple NMS without scores."""
    if boxes is None or len(boxes) <= 1:
        return boxes
    boxes = boxes.astype(np.int32)

    if prefer == "center":
        cx = (boxes[:, 0] + boxes[:, 2]) / 2.0
        cy = (boxes[:, 1] + boxes[:, 3]) / 2.0
        order = np.argsort(np.abs(cx) + np.abs(cy))  # most centered first
    else:
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        order = np.argsort(-areas)  # largest first

    keep = []
    suppressed = np.zeros(len(boxes), dtype=bool)
    for i in order:
        if suppressed[i]:
            continue
        keep.append(i)
        for j in order:
            if j <= i or suppressed[j]:
                continue
            if _iou_xyxy(boxes[i], boxes[j]) >= iou_thresh:
                suppressed[j] = True
    return boxes[keep]


# ============ MAIN ============

def infer(IMAGE_PATH: str, RADIOMETRIC: np.ndarray, override_class: str = None) -> dict:
    """Run inference on the input image and return the results (VCB).

    Parameters
    ----------
    IMAGE_PATH : str
        Path to the RGB image.
    RADIOMETRIC : np.ndarray
        2D array of radiometric/temperature values.
    override_class : str, optional
        If provided and valid (exists in ALL_CLASSES and is not irrelevant),
        the pipeline will continue using this class instead of the model prediction.

    Returns
    -------
    dict
        See module docstring for schema.
    """
    # 1) Classify (unless a valid override is provided)
    sess_options = ort.SessionOptions()
    sess_options.intra_op_num_threads = 1
    sess_options.inter_op_num_threads = 1
    ort_sess = ort.InferenceSession(ONNX_PATH, sess_options)

    used_override = False
    if override_class:
        if override_class not in ALL_CLASSES:
            return {
                "status": "error",
                "message": f"Invalid class '{override_class}'.",
                "image": [], "max_temp": [], "min_temp": [],
                "compartment_type": [],
                "valid_classes": NON_IRRELEVANT_CLASSES,
                "predicted_class": None,
                "selected_class": None,
            }
        if override_class.startswith("x_Irrelevant-case_"):
            return {
                "status": "awaiting_class",
                "message": f"'{override_class}' is marked as irrelevant. Please select a non-irrelevant class.",
                "image": [], "max_temp": [], "min_temp": [],
                "compartment_type": [],
                "options": NON_IRRELEVANT_CLASSES,
                "predicted_class": None,
                "selected_class": None,
            }
        pred = override_class
        used_override = True
        predicted_class = None
    else:
        pred = classify(ort_sess, IMAGE_PATH)
        predicted_class = pred

    # --- EARLY EXIT IF CLASS IS IRRELEVANT (no override) ---
    if (not used_override) and pred.startswith("x_Irrelevant-case_"):
        msg = (
            f"⛔ Class '{pred}' is categorized as irrelevant. Processing has been stopped. "
            f"Select a class to continue."
        )
        return {
            "status": "awaiting_class",
            "message": msg,
            "image": [], "max_temp": [], "min_temp": [],
            "compartment_type": [normalize_class_name(pred)],
            "options": NON_IRRELEVANT_CLASSES,
            "predicted_class": predicted_class,
            "selected_class": None,
        }

    # 2) Read image; optional rotation view for BUSBAR TOP
    bgr = cv2.imread(IMAGE_PATH)
    H, W = bgr.shape[:2]
    rot_busbar = pred in {"BUSBAR TOP"}  # rotate visualization for busbar top

    if rot_busbar:
        M = cv2.getRotationMatrix2D((W // 2, H // 2), ROTATE_DEG, 1.0)
        bgr_vis = cv2.warpAffine(
            bgr, M, (W, H),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )
    else:
        bgr_vis = bgr

    # 3) Detection (retry once)
    prompt = det_prompts().get(pred, "")
    boxes = call_det(IMAGE_PATH, prompt, rot=rot_busbar)

    if boxes is None or len(boxes) == 0:
        print("⚠️  No detection found for class:", pred)
        print("🔁 Retrying detection one more time...")
        boxes = call_det(IMAGE_PATH, prompt, rot=rot_busbar)
        if boxes is None or len(boxes) == 0:
            print("⚠️  Detection failed again — using full-image box as fallback.")
            boxes = np.array([[0, 0, W - 1, H - 1]], dtype=np.int32)

    # 4) Keep only centered box for specific classes
    boxes = ensure_boxes(
        bgr_vis.shape, boxes,
        pred in {
            "CB OPEN DOOR",
            "BUSBAR SIDE",
            "BUSBAR TOP",
            "PT",
        }
    )

    # (Kept for completeness; won't run due to early-exit on irrelevant)
    if pred == "x_Irrelevant-case_TRANSFORMER":
        boxes = ensure_boxes(bgr_vis.shape, boxes, centered=True)

    # 5) For SPECIAL FLOW classes, merge overlapping boxes and (optionally) NMS
    if pred in SPECIAL_FLOW_CLASSES:
        boxes = merge_overlapping_boxes(boxes, iou_thresh=0.5, ioa_thresh=0.8)
        boxes = nms_greedy_no_score(boxes, iou_thresh=0.6, prefer="area")

    # 6) SAM masks from (possibly merged) boxes
    masks, rgb = sam_masks(bgr_vis, boxes)

    # (Optional) merge near-duplicate masks for SPECIAL FLOW classes
    if pred in SPECIAL_FLOW_CLASSES:
        masks = merge_masks_iou(masks, iou_thresh=0.7)

    # 7) Upsample radiometric to RGB size (and rotate if needed)
    temp_up = upsample(RADIOMETRIC, H, W, rotate_it=rot_busbar)

    selected_class = pred

    # ======== SPECIAL FLOW (per-region analysis with global bands) ========
    if pred in SPECIAL_FLOW_CLASSES:
        # Combined mask → masked_all (used for global color scale and display)
        comb_all = combine(masks, H, W)
        masked_all = np.where(comb_all, temp_up, np.nan)

        # Global vmin/vmax from percentiles
        valid_all = masked_all[~np.isnan(masked_all)]
        if valid_all.size == 0:
            raise RuntimeError("No valid temperature values found.")
        vmin_g, vmax_g = np.percentile(valid_all, [P_LOW, P_HIGH])

        # Decide #bands using tick-based heuristic (on smoothed data)
        smoothed_all = gaussian_filter(masked_all, GAUSS_SIGMA)
        num_bands_g = auto_bands_from_ticks(smoothed_all, vmin_g, vmax_g)

        # Global discrete band spec
        band_edges_g = np.linspace(vmin_g, vmax_g, num_bands_g + 1)
        cmap_g = plt.get_cmap("jet", num_bands_g)
        norm_g = BoundaryNorm(band_edges_g, cmap_g.N)

        # Display overlay: show ALL bands (aesthetic only; no cleaning)
        display_src = gaussian_filter(masked_all, GAUSS_SIGMA)
        centers = 0.5 * (band_edges_g[:-1] + band_edges_g[1:])
        display_overlay_all = np.full_like(display_src, np.nan, dtype=float)
        valid_disp = ~np.isnan(display_src)
        idx = np.digitize(display_src[valid_disp], band_edges_g) - 1
        idx = np.clip(idx, 0, len(centers) - 1)
        display_overlay_all[valid_disp] = centers[idx]

        # Analysis overlay accumulation (cleaned per region)
        overlay_all = np.zeros((H, W)) * np.nan
        min_list, max_list, image_list = [], [], []

        # Class-specific cleaning thresholds
        min_area = MIN_AREA_PCT.get(pred, MIN_AREA_PCT["default"])
        min_is = MIN_ISLAND_PCT.get(pred, MIN_ISLAND_PCT["default"])

        # Per-mask analysis
        for ridx, m in enumerate(masks):
            masked_temp = np.where(m, temp_up, np.nan)
            valid = masked_temp[~np.isnan(masked_temp)]
            if valid.size == 0:
                print(f"⚠️  Skipping region {ridx + 1}: no valid temperature values.")
                continue

            # Smooth region; then clean to discrete bands using global band_edges_g
            smoothed = gaussian_filter(masked_temp, GAUSS_SIGMA)
            cleaned = clean(smoothed, band_edges_g, min_area, min_is)
            if cleaned.any():
                cleaned_overlay = np.where(cleaned > 0, cleaned, np.nan)
            else:
                cleaned_overlay = np.where(~np.isnan(smoothed), smoothed, np.nan)

            # Merge analysis overlays (visual union via max)
            overlay_all = np.where(np.isnan(overlay_all), cleaned_overlay, np.fmax(overlay_all, cleaned_overlay))

            # --- Region stats & coordinates using cleaned_overlay ---
            tmin, tmax, _ = minmax(cleaned_overlay)
            try:
                yM, xM = np.unravel_index(np.nanargmax(cleaned_overlay), cleaned_overlay.shape)
                ym, xm = np.unravel_index(np.nanargmin(cleaned_overlay), cleaned_overlay.shape)
            except ValueError:
                yM = xM = ym = xm = None

            max_list.append(round(tmax, 1) if tmax is not None and not np.isnan(tmax) else None)
            min_list.append(round(tmin, 1) if tmin is not None and not np.isnan(tmin) else None)

            # Region-only aesthetic overlay
            region_display = np.where(m, display_overlay_all, np.nan)

            fig_r, ax_r = plt.subplots(figsize=(12, 8), dpi=150)
            ax_r.imshow(rgb)
            im_r = ax_r.imshow(region_display, cmap=cmap_g, norm=norm_g, alpha=0.6)

            # >>> bar color
            cbar_r = fig_r.colorbar(im_r, ax=ax_r, fraction=0.046, pad=0.04)
            cbar_r.set_label("Temperature (°C)", fontsize=16)
            cbar_r.ax.tick_params(labelsize=13)



            if (xM is not None) and (yM is not None):
                ax_r.scatter([xM], [yM], s=70, c="lime", edgecolors="black", linewidths=1.0)
                ax_r.text(
                    xM + 5, yM - 5, f"R{ridx + 1} Max {tmax:.1f}°C",
                    fontsize=12, color="black", weight="bold",
                    bbox=dict(facecolor="white", edgecolor="none", boxstyle="round,pad=0.3", alpha=0.8)
                )
            if (xm is not None) and (ym is not None):
                ax_r.scatter([xm], [ym], s=70, c="cyan", edgecolors="black", linewidths=1.0)
                ax_r.text(
                    xm + 5, ym - 5, f"R{ridx + 1} Min {tmin:.1f}°C",
                    fontsize=12, color="black", weight="bold",
                    bbox=dict(facecolor="white", edgecolor="none", boxstyle="round,pad=0.3", alpha=0.8)
                )

            ax_r.axis("off")
            plt.tight_layout(pad=0)
            buf = io.BytesIO()
            fig_r.savefig(buf, format='png', bbox_inches="tight")
            buf.seek(0)
            fig_base64 = base64.b64encode(buf.read()).decode()
            plt.close(fig_r)
            image_list.append(fig_base64)

        # Normalized compartment list (same label for each region)
        comp_list = [normalize_class_name(pred)] * len(image_list)

        return {
            "status": "ok",
            "image": image_list,
            "max_temp": max_list,
            "min_temp": min_list,
            "compartment_type": comp_list,
            "message": "SPECIAL FLOW",
            "predicted_class": predicted_class,
            "selected_class": selected_class,
        }

    # ======== DEFAULT FLOW (all other classes; union mask) ========
    comb = combine(masks, H, W)
    masked = np.where(comb, temp_up, np.nan)

    # Percentile-based scale
    valid = masked[~np.isnan(masked)]
    if valid.size == 0:
        raise RuntimeError("No valid temperature values found.")
    vmin, vmax = np.percentile(valid, [P_LOW, P_HIGH])

    # Number of bands from ticks (on smoothed data)
    smoothed_for_ticks = gaussian_filter(masked, GAUSS_SIGMA)
    num_bands = auto_bands_from_ticks(smoothed_for_ticks, vmin, vmax)

    # Discrete band spec
    band_edges = np.linspace(vmin, vmax, num_bands + 1)
    cmap = plt.get_cmap("jet", num_bands)
    norm = BoundaryNorm(band_edges, cmap.N)

    # Clean small bands/islands (still using full-image percentage thresholds)
    smoothed = smoothed_for_ticks
    if smoothed.shape != (H, W):
        smoothed = cv2.resize(smoothed, (W, H), cv2.INTER_NEAREST)
    min_area = MIN_AREA_PCT.get(pred, MIN_AREA_PCT["default"])
    min_is = MIN_ISLAND_PCT.get(pred, MIN_ISLAND_PCT["default"])
    cleaned = clean(smoothed, band_edges, min_area, min_is)
    cleaned_overlay = np.where(cleaned > 0, cleaned, np.nan) if cleaned.any() else \
        np.where(~np.isnan(smoothed), smoothed, np.nan)

    # Stats & coordinates
    tmin, tmax, _ = minmax(cleaned_overlay)
    try:
        yM, xM = np.unravel_index(np.nanargmax(cleaned_overlay), cleaned_overlay.shape)
        ym, xm = np.unravel_index(np.nanargmin(cleaned_overlay), cleaned_overlay.shape)
    except ValueError:
        yM = xM = ym = xm = None

    # Compose one image (quantized aesthetic overlay)
    fig, ax = plt.subplots(figsize=(12, 8), dpi=150)
    ax.imshow(rgb)

    display_src = gaussian_filter(smoothed, GAUSS_SIGMA)
    centers = 0.5 * (band_edges[:-1] + band_edges[1:])
    display_overlay = np.full_like(smoothed, np.nan, dtype=float)
    valid_mask = ~np.isnan(display_src)
    idx = np.digitize(display_src[valid_mask], band_edges) - 1
    idx = np.clip(idx, 0, len(centers) - 1)
    display_overlay[valid_mask] = centers[idx]

    im = ax.imshow(display_overlay, cmap=cmap, norm=norm, alpha=0.6)

    # >>> bar color
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Temperature (°C)", fontsize=16)
    cbar.ax.tick_params(labelsize=13)


    if (xM is not None) and (yM is not None):
        ax.scatter([xM], [yM], s=70, c="lime", edgecolors="black", linewidths=1.0)
        ax.text(
            xM + 5, yM - 5, f"Max {tmax:.1f}°C",
            fontsize=12, color="black", weight="bold",
            bbox=dict(facecolor="white", edgecolor="none", boxstyle="round,pad=0.3", alpha=0.8)
        )
    if (xm is not None) and (ym is not None):
        ax.scatter([xm], [ym], s=70, c="cyan", edgecolors="black", linewidths=1.0)
        ax.text(
            xm + 5, ym - 5, f"Min {tmin:.1f}°C",
            fontsize=12, color="black", weight="bold",
            bbox=dict(facecolor="white", edgecolor="none", boxstyle="round,pad=0.3", alpha=0.8)
        )

    ax.axis("off")
    plt.tight_layout(pad=0)

    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches="tight")
    buf.seek(0)
    fig_base64 = base64.b64encode(buf.read()).decode()
    plt.close(fig)

    pred_norm = normalize_class_name(pred)

    return {
        "status": "ok",
        "image": [fig_base64],
        "max_temp": [round(tmax, 1) if tmax is not None and not np.isnan(tmax) else None],
        "min_temp": [round(tmin, 1) if tmin is not None and not np.isnan(tmin) else None],
        "compartment_type": [pred_norm],
        "message": "DEFAULT FLOW",
        "predicted_class": predicted_class,
        "selected_class": selected_class,
    }
