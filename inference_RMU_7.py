# -*- coding: utf-8 -*-
"""
RMU inference pipeline (with manual class override):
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
    * Show ALL bands for aesthetics (quantized overlay) but
      compute metrics (min/max/delta) on cleaned per-region overlays.
    * Merge overlapping detection boxes (IoU/IoA) and optionally NMS.
- DEFAULT FLOW for other classes:
    * Union mask, percentiles, automatic band count from colorbar ticks,
      clean small bands/islands, overlay, and annotate min/max.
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
from matplotlib import patheffects

from scipy.ndimage import zoom, rotate, gaussian_filter, label

import supervision as sv
from segment_anything import sam_model_registry, SamPredictor


# ============ CONFIG (EDIT PATHS) ============
ONNX_PATH = "daniel_rmu_classification_model_2.onnx"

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
    "(T1 & T2) 1 CORE CABLE ENTRY",
    "(T1 & T2) 3 CORE CABLE ENTRY",
    "(T1) CABLE FEEDER",
    "(T1) WHOLE IMAGE",
    "(T2) FRONT ORANGE",
    "(T2) FRONT SILVER",
    "(T2) TOP ORANGE",
    "(T2) TOP SILVER",
    "x_Irrelevant-case_FEEDER PILLAR",
    "x_Irrelevant-case_RMU BODY",
    "x_Irrelevant-case_THERMAL IMAGE",
    "x_Irrelevant-case_TRANSFORMER",
    "x_Irrelevant-case_TRANSFORMER- PT",
    "x_Irrelevant-case_TRANSFORMER-1 CORE CABLE",
    "x_Irrelevant-case_TRANSFORMER-3 CORE CABLE",
    "x_Irrelevant-case_VCB_1 CORE CABLE",
    "x_Irrelevant-case_VCB_3 CORE CABLE",
    "x_Irrelevant-case_VCB_BUSBAR SIDE",
    "x_Irrelevant-case_VCB_BUSBAR TOP",
    "x_Irrelevant-case_VCB_CABLE",
    "x_Irrelevant-case_VCB_CB CLOSE DOOR",
    "x_Irrelevant-case_VCB_CB OPEN DOOR",
    "x_Irrelevant-case_VCB_PT",
]
NON_IRRELEVANT_CLASSES = [c for c in ALL_CLASSES if not c.startswith("x_Irrelevant-case_")]

# Class-specific cleaning thresholds (as % of FULL IMAGE area)
# Note: for small masks, you might want to make these per-region (optional).
MIN_AREA_PCT = {"x_Irrelevant-case_VCB_CB OPEN DOOR": 1.0,
                "x_Irrelevant-case_VCB_BUSBAR SIDE": 0.5,
                "x_Irrelevant-case_VCB_BUSBAR TOP": 1.0,
                "default": 0.5, }

MIN_ISLAND_PCT = {"x_Irrelevant-case_VCB_CB OPEN DOOR": 0.5,
                  "x_Irrelevant-case_VCB_BUSBAR SIDE": 0.5,
                  "x_Irrelevant-case_VCB_BUSBAR TOP": 1.0,
                  "default": 0.5, }

# Optional: more permissive thresholds for small-mask special classes
MIN_AREA_PCT["x_Irrelevant-case_TRANSFORMER-1 CORE CABLE"] = 0.1
MIN_ISLAND_PCT["x_Irrelevant-case_TRANSFORMER-1 CORE CABLE"] = 0.05
MIN_AREA_PCT["x_Irrelevant-case_TRANSFORMER-3 CORE CABLE"] = 0.1
MIN_ISLAND_PCT["x_Irrelevant-case_TRANSFORMER-3 CORE CABLE"] = 0.05

# SPECIAL FLOW applies to these classes
SPECIAL_FLOW_CLASSES = {
    "(T1 & T2) 1 CORE CABLE ENTRY",
    "(T2) FRONT ORANGE",
    "(T2) FRONT SILVER",
}

# --- Per-region outputs for SPECIAL FLOW ---
SAVE_PER_REGION = False                 # enable/disable saving per-region images
PER_REGION_OUTDIR = None               # None => same folder as IMAGE_PATH
REGION_FILENAME_PATTERN = "{base}_region{idx}.png"

# Subclassing only for these RMU T2 classes
RMU_T2_CLASSES = {
    "(T2) FRONT ORANGE",
    "(T2) FRONT SILVER",
}

# ---------- Helpers -------------

def normalize_class_name(class_name):
    if 'Irrelevant' in class_name:
        return "irrelevant"
    elif 'CABLE ENTRY' in class_name:
        return "cable_entry"
    else:
        return class_name.lower().replace(" ", "_")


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
        # ---- T1 & T2 ----
        "(T1 & T2) 1 CORE CABLE ENTRY":
            "Detect and segment only the thick black cylindrical body of the power cables, excluding any colored tape, bands, labels, or markings wrapped around them.",

        "(T1 & T2) 3 CORE CABLE ENTRY":
            "At the center of the image, detect the large vertical black object and ignore all objects attached to it",

        # ---- T1 ----
        "(T1) CABLE FEEDER":
            "mounted electrical box",

        "(T1) WHOLE IMAGE": (
            "Detect exactly two objects: (1) the rectangular metallic enclosure at the bottom-left corner of the panel; "
            "(2) the rectangular metallic enclosure at the bottom-right corner of the panel; ignore legs and black cables"
        ),

        # ---- T2 ----
        "(T2) FRONT ORANGE":
            "Segment only front-facing cabinet doors with a clearly visible handle or pull. Exclude any flat panels or doors without a handle.",

        "(T2) FRONT SILVER":
            "Segment only front-facing cabinet doors with a clearly visible handle or pull. Exclude any flat panels or doors without a handle.",

        "(T2) TOP ORANGE":
            "Top flat metallic surface of the electrical cabinet, located above the doors and below any components or fuse blocks",

        "(T2) TOP SILVER":
            "Top flat metallic surface of the electrical cabinet, located above the doors and below any components or fuse blocks",

        # ---- Irrelevant ----
        "x_Irrelevant-case_FEEDER PILLAR":
            "Detect and segment the entire electrical fuse panel as a single unit, covering all fuse modules inside",

        "x_Irrelevant-case_RMU BODY":
            "Detect the entire rectangular metallic enclosure body of the RMU cabinet. Exclude surrounding cables, doors, and environment.",

        "x_Irrelevant-case_THERMAL IMAGE":
            "THERMAL",

        "x_Irrelevant-case_TRANSFORMER":
            "Detect only the radiator fins area of the transformer: the grill of narrow vertical metallic slats.",

        "x_Irrelevant-case_TRANSFORMER- PT": (
            "Detect and localize only the rectangular metallic box mounted horizontally at "
            "the top of the equipment. This box has flat surfaces, a uniform grey color, and "
            "is elevated by vertical support rods. Exclude all surrounding components such as "
            "pipes, filters, rods, or the base platform—only the metallic box itself should be detected."
        ),

        "x_Irrelevant-case_TRANSFORMER-1 CORE CABLE": (
            "Detect and localize only the three connector heads in the image. "
            "These are the light plastic components at the very top of the connectors, "
            "where the cables are inserted. Include only the visible head portion above "
            "the brown or black insulator—do not include the insulator, the dark base, "
            "or any part below the plastic housing. Strictly exclude cables, insulators, "
            "and surrounding structures."
        ),

        "x_Irrelevant-case_TRANSFORMER-3 CORE CABLE":
            "Detect the group of thick red power cables entering the panel, not the metallic fence or background",

        "x_Irrelevant-case_VCB_1 CORE CABLE":
            "pipe and cable",

        "x_Irrelevant-case_VCB_3 CORE CABLE":
            "pipe and cable",

        "x_Irrelevant-case_VCB_BUSBAR SIDE":
            "metallic protruding rectangular panel",

        "x_Irrelevant-case_VCB_BUSBAR TOP":
            "top flat metallic surface of the electrical cabinet, located above the doors and below any components or fuse blocks",

        "x_Irrelevant-case_VCB_CABLE":
            "door",

        "x_Irrelevant-case_VCB_CB CLOSE DOOR":
            "door",

        "x_Irrelevant-case_VCB_CB OPEN DOOR":
            "breaker box",

        "x_Irrelevant-case_VCB_PT": (
            "Detect and localize only the rectangular metallic box mounted horizontally at "
            "the top of the equipment. This box has flat surfaces, a uniform grey color, and "
            "is elevated by vertical support rods. Exclude all surrounding components such as "
            "pipes, filters, rods, or the base platform—only the metallic box itself should be detected."
        ),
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
            img = cv2.warpAffine(img, M, (w, h),
                                 flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT,
                                 borderValue=(0, 0, 0))
            ok, buf = cv2.imencode(".png", img)
            files = {"image": ("rot.png", io.BytesIO(buf.tobytes()), "image/png")}
        else:
            files = {"image": open(img_path, "rb")}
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


def filter_center_similar_width_boxes(
    boxes: np.ndarray,
    shape,
    center_w_frac: float = 0.5,
    width_tol: float = 0.25,
    area_max_frac: float = 0.25,
    min_keep: int = 1
) -> np.ndarray:
    """
    Keep boxes whose centers are within a central horizontal band and whose widths are
    close to the median width among those central boxes. Discard overly large boxes.
    Falls back to the most centered box if nothing remains.
    """
    if boxes is None or len(boxes) == 0:
        return boxes

    H, W = shape[:2]
    cx_img = W / 2.0
    # Define central horizontal band [x_left, x_right]
    half_band = (center_w_frac * W) / 2.0
    x_left, x_right = cx_img - half_band, cx_img + half_band

    # Compute centers, widths, areas
    xs0, ys0, xs1, ys1 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    bx_center_x = (xs0 + xs1) / 2.0
    widths = (xs1 - xs0).astype(float)
    areas = (xs1 - xs0) * (ys1 - ys0)

    # 1) keep boxes whose center-x is inside the central band
    central_mask = (bx_center_x >= x_left) & (bx_center_x <= x_right)
    central_idx = np.where(central_mask)[0]

    # Also discard obviously huge boxes (often peripheral)
    area_thresh = area_max_frac * (H * W)
    not_huge_mask = areas <= area_thresh

    # Candidate indices: central & not huge
    cand_idx = [i for i in central_idx if not_huge_mask[i]]
    if len(cand_idx) == 0:
        # Fallback: pick the single most centered non-huge box; if none, the most centered anyway
        center_dist = np.abs(bx_center_x - cx_img)
        valid_idxs = np.where(not_huge_mask)[0]
        if len(valid_idxs) == 0:
            best = int(np.argmin(center_dist))
            return boxes[[best]].astype(np.int32)
        best_valid = valid_idxs[int(np.argmin(center_dist[valid_idxs]))]
        return boxes[[best_valid]].astype(np.int32)

    cand_idx = np.array(cand_idx, dtype=int)
    cand_widths = widths[cand_idx]
    w_med = float(np.median(cand_widths))
    if w_med <= 0:
        # Degenerate widths; just return the central candidates
        return boxes[cand_idx].astype(np.int32)

    # 2) keep central boxes whose width is within ±width_tol*median
    lower, upper = w_med * (1.0 - width_tol), w_med * (1.0 + width_tol)
    similar_mask = (cand_widths >= lower) & (cand_widths <= upper)
    keep_idx = cand_idx[similar_mask]

    if len(keep_idx) == 0:
        # If filtering is too strict, keep the central boxes closest to the image center
        center_dist_cand = np.abs(bx_center_x[cand_idx] - cx_img)
        order = np.argsort(center_dist_cand)
        keep_idx = cand_idx[order[:max(min_keep, 1)]]

    return boxes[keep_idx].astype(np.int32)


# ---------- Box and mask deduplication/merging helpers ----------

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
    """
    Merge boxes when they are heavily overlapping (IoU) or one is mostly inside the other (IoA).
    IoA = intersection / min(area_a, area_b). Good for nested boxes.
    Repeats until no more merges (transitive grouping).
    """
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
                # intersection over smaller area
                ioa = inter / max(1, min(area_a, area_b))

                if (iou >= iou_thresh) or (ioa >= ioa_thresh):
                    # Replace 'a' by the bounding union box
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
    """
    Simple NMS without scores:
    - prefer="area": keep the largest box and suppress others with IoU >= iou_thresh.
    - prefer="center": keep the most centered box first.
    """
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


def merge_masks_iou(masks, iou_thresh=0.7):
    """
    Optionally merge SAM masks that are near-duplicates by IoU,
    replacing them with their logical OR.
    """
    if not masks:
        return masks
    out = []
    for m in masks:
        merged = False
        for k in range(len(out)):
            inter = np.logical_and(out[k], m).sum()
            union = np.logical_or(out[k], m).sum()
            iou = inter / union if union > 0 else 0.0
            if iou >= iou_thresh:
                out[k] = np.logical_or(out[k], m)
                merged = True
                break
        if not merged:
            out.append(m)
    return out


def rmu_t2_subclass_labels_from_boxes(boxes: np.ndarray, wide_ratio: float = 0.90):
    """
    Compute subclass labels for RMU (T2) detections based on width:
      - Sort boxes left->right (by x0)
      - Any box with width >= wide_ratio * max_width gets label "Fuse Feeder"
      - Others get "Cable Feeder"

    Returns:
      labels: list[str] of length N, aligned to the ORIGINAL index of `boxes`
      order: np.ndarray of indices sorted by x0 (left->right) for reference (optional)
    """
    if boxes is None or len(boxes) == 0:
        return [], np.array([], dtype=int)

    order = np.argsort(boxes[:, 0].astype(float))
    widths = (boxes[:, 2] - boxes[:, 0]).astype(float)
    wmax = float(widths.max()) if len(widths) else 0.0

    labels = []
    for i in range(len(boxes)):
        if wmax > 0 and widths[i] >= wide_ratio * wmax:
            labels.append("Fuse Feeder")
        else:
            labels.append("Cable Feeder")

    return labels, order


def sort_regions_left_to_right(masks, boxes=None, sub_labels=None):
    """
    Sort region masks from left to right using each mask's bounding box center-x.
    Optionally reorders 'boxes' and 'sub_labels' in the same way if their lengths match.

    Returns:
      masks_sorted, boxes_sorted_or_boxes, sub_labels_sorted_or_sub_labels, order (np.ndarray)
    """
    if not masks:
        return masks, boxes, sub_labels, np.array([], dtype=int)

    centers_x = []
    for m in masks:
        cols = np.where(m.any(axis=0))[0]
        if cols.size == 0:
            centers_x.append(np.inf)  # push empty masks to the end
        else:
            x0, x1 = cols.min(), cols.max()
            centers_x.append((x0 + x1) / 2.0)

    order = np.argsort(np.array(centers_x))
    masks_sorted = [masks[i] for i in order]

    if boxes is not None and len(boxes) == len(masks):
        boxes = boxes[order]

    if sub_labels is not None and len(sub_labels) == len(masks):
        sub_labels = [sub_labels[i] for i in order]

    return masks_sorted, boxes, sub_labels, order


def top_half_box_mask(shape, box):
    """
    Return a boolean mask with True on the top half of the given box (x0,y0,x1,y1).
    The mask has the same HxW shape as the image.
    """
    H, W = shape[:2]
    x0, y0, x1, y1 = map(int, box)
    # Clamp to image bounds
    x0 = max(0, min(W - 1, x0))
    x1 = max(0, min(W, x1))
    y0 = max(0, min(H - 1, y0))
    y1 = max(0, min(H, y1))

    # Compute midline and build mask
    y_mid = y0 + (y1 - y0) // 2
    y_mid = max(0, min(H, y_mid))

    m = np.zeros((H, W), dtype=bool)
    if x1 > x0 and y_mid > y0:
        m[y0:y_mid, x0:x1] = True
    return m


# ============ MAIN ============

def infer(IMAGE_PATH: str, RADIOMETRIC: np.ndarray, override_class: str = None) -> dict:
    """Run inference on the input image and return the results.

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
        A JSON-like dictionary with fields:
          - status: "ok" | "awaiting_class" | "error"
          - image: list[str] (base64 images; may be empty if awaiting_class or on error)
          - max_temp: list[float] (per region or single)
          - min_temp: list[float]
          - compartment_type: list[str] (normalized class labels per region or single)
          - message: str (optional human-readable message)
          - options: list[str] (when awaiting a user-selected class)
          - predicted_class: str (original model prediction, when relevant)
          - selected_class: str (the class actually used for processing)
    """
    # 1) Classify (unless a valid override is provided)
    sess_options = ort.SessionOptions()
    sess_options.intra_op_num_threads = 1
    sess_options.inter_op_num_threads = 1
    ort_sess = ort.InferenceSession(ONNX_PATH, sess_options)

    used_override = False
    if override_class:
        # Validate override
        if override_class not in ALL_CLASSES:
            msg = f"Invalid class '{override_class}'."
            return {
                "status": "error",
                "message": msg,
                "image": [],
                "max_temp": [],
                "min_temp": [],
                "compartment_type": [],
                "valid_classes": NON_IRRELEVANT_CLASSES,
            }
        if override_class.startswith("x_Irrelevant-case_"):
            msg = f"'{override_class}' is marked as irrelevant. Please select a non-irrelevant class."
            return {
                "status": "awaiting_class",
                "message": msg,
                "image": [],
                "max_temp": [],
                "min_temp": [],
                "compartment_type": [],
                "options": NON_IRRELEVANT_CLASSES,
            }
        pred = override_class
        used_override = True
        predicted_class = None
    else:
        pred = classify(ort_sess, IMAGE_PATH)
        predicted_class = pred

    # --- EARLY EXIT IF CLASS IS IRRELEVANT (no override) ---
    if (not used_override) and pred.startswith("x_Irrelevant-case_"):
        msg = f"⛔ Class '{pred}' is categorized as irrelevant. Processing has been stopped. Select a class to continue."
        return {
            "status": "awaiting_class",
            "message": msg,
            "image": [],
            "max_temp": [],
            "min_temp": [],
            "compartment_type": [normalize_class_name(pred)],
            "options": NON_IRRELEVANT_CLASSES,
            "predicted_class": predicted_class,
        }
    # --------------------------------------------------------

    # 2) Read image; optional rotation view for BUSBAR TOP
    bgr = cv2.imread(IMAGE_PATH)
    H, W = bgr.shape[:2]
    rot_busbar = pred in {
        "x_Irrelevant-case_VCB_BUSBAR TOP",
        "(T2) TOP SILVER",
        "(T2) TOP ORANGE",
    }

    if rot_busbar:
        M = cv2.getRotationMatrix2D((W // 2, H // 2), ROTATE_DEG, 1.0)
        bgr_vis = cv2.warpAffine(
            bgr, M, (W, H),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0)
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
            # Optional: do not stop the pipeline—fallback to full image box
            print("⚠️  Detection failed again — using full-image box as fallback.")
            boxes = np.array([[0, 0, W - 1, H - 1]], dtype=np.int32)

    # 4) Keep only centered box for specific classes
    boxes = ensure_boxes(
        bgr_vis.shape, boxes,
        pred in {
            "x_Irrelevant-case_VCB_CB OPEN DOOR",
            "x_Irrelevant-case_VCB_BUSBAR SIDE",
            "x_Irrelevant-case_VCB_BUSBAR TOP",
            "x_Irrelevant-case_VCB_PT",
            "x_Irrelevant-case_TRANSFORMER- PT",
            "(T2) TOP ORANGE",
            "(T2) TOP SILVER",
            "(T1) CABLE FEEDER",
            "(T1 & T2) 3 CORE CABLE ENTRY",
        }
    )

    # Center+similar-width filter ONLY for x_Irrelevant-case_TRANSFORMER
    if pred == "x_Irrelevant-case_TRANSFORMER":
        boxes = filter_center_similar_width_boxes(
            boxes,
            bgr_vis.shape,
            center_w_frac=0.5,
            width_tol=0.25,
            area_max_frac=0.25,
            min_keep=1
        )

    # 5) For SPECIAL FLOW classes, merge overlapping boxes and (optionally) NMS
    if pred in SPECIAL_FLOW_CLASSES:
        boxes = merge_overlapping_boxes(boxes, iou_thresh=0.5, ioa_thresh=0.8)
        boxes = nms_greedy_no_score(boxes, iou_thresh=0.6, prefer="area")
    
    # only one box
    if pred in RMU_T2_CLASSES:
        boxes = ensure_boxes(bgr_vis.shape, boxes, centered=True)


    # RMU T2 subclass labels (only printed/used in outputs; image unchanged)
    sub_labels = None
    if pred in RMU_T2_CLASSES:
        sub_labels, _ = rmu_t2_subclass_labels_from_boxes(boxes, wide_ratio=0.90)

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
        minmax_points = []

        # Class-specific cleaning thresholds
        min_area = MIN_AREA_PCT.get(pred, MIN_AREA_PCT["default"])
        min_is = MIN_ISLAND_PCT.get(pred, MIN_ISLAND_PCT["default"])

        # Order from left to right
        masks, boxes, sub_labels, order_lr = sort_regions_left_to_right(masks, boxes, sub_labels)

        # Accumulators for a single JSON print at the end (SPECIAL FLOW)
        image_list, max_list, min_list = [], [], []
        sub_list = []  # only RMU_T2 uses subclassing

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
                # Fallback to smoothed (continuous) if nothing survives cleaning
                cleaned_overlay = np.where(~np.isnan(smoothed), smoothed, np.nan)

            # Merge analysis overlays (use max so higher band wins visually if overlapped)
            overlay_all = np.where(np.isnan(overlay_all), cleaned_overlay,
                                   np.fmax(overlay_all, cleaned_overlay))

            # --- Default metrics source (full cleaned overlay) ---
            metrics_overlay = cleaned_overlay

            # --- For RMU_T2 classes, restrict metrics to the TOP HALF of each box ---
            if pred in RMU_T2_CLASSES and boxes is not None and ridx < len(boxes):
                half_mask = top_half_box_mask((H, W), boxes[ridx])
                m_metrics = np.logical_and(m, half_mask)
                masked_temp_metrics = np.where(m_metrics, temp_up, np.nan)
                if np.isfinite(masked_temp_metrics).any():
                    smoothed_met = gaussian_filter(masked_temp_metrics, GAUSS_SIGMA)
                    cleaned_met = clean(smoothed_met, band_edges_g, min_area, min_is)
                    metrics_overlay = np.where(
                        cleaned_met > 0, cleaned_met,
                        np.where(~np.isnan(smoothed_met), smoothed_met, np.nan)
                    )
                # else: fallback = full region cleaned_overlay

            # --- Region stats & coordinates using metrics_overlay ---
            tmin, tmax, delta = minmax(metrics_overlay)
            try:
                yM, xM = np.unravel_index(np.nanargmax(metrics_overlay), metrics_overlay.shape)
                ym, xm = np.unravel_index(np.nanargmin(metrics_overlay), metrics_overlay.shape)
            except ValueError:
                yM = xM = ym = xm = None

            minmax_points.append({
                "region": ridx + 1,
                "tmin": tmin, "tmax": tmax, "delta": delta,
                "xM": xM, "yM": yM, "xm": xm, "ym": ym
            })

            # Accumulate for final JSON (SPECIAL FLOW)
            max_list.append(round(tmax, 1) if tmax is not None and not np.isnan(tmax) else None)
            min_list.append(round(tmin, 1) if tmin is not None and not np.isnan(tmin) else None)

            # Subclass labels for RMU_T2; otherwise use normalized main class
            if pred in RMU_T2_CLASSES and sub_labels is not None and ridx < len(sub_labels):
                sub_list.append(normalize_class_name(sub_labels[ridx]))
            else:
                sub_list.append(normalize_class_name(pred))

            # Use the aesthetic ALL-bands overlay, but masked to this region only
            region_display = np.where(m, display_overlay_all, np.nan)

            fig_r, ax_r = plt.subplots(figsize=(12, 8), dpi=150)
            ax_r.imshow(rgb)
            im_r = ax_r.imshow(region_display, cmap=cmap_g, norm=norm_g, alpha=0.6)
            #bar color (leyend)
            cbar_r = fig_r.colorbar(im_r, ax=ax_r, fraction=0.046, pad=0.04)
            cbar_r.set_label("Temperature (°C)", fontsize=16)
            cbar_r.ax.tick_params(labelsize=13)
            

            # annotate this region only
            if (xM is not None) and (yM is not None):
                ax_r.scatter([xM], [yM], s=70, c="lime", edgecolors="black", linewidths=1.0)
                                
              
               #change the color here (special flow)
                ax_r.text(
                    xM + 5, yM - 5, f"R{ridx + 1} Max {tmax:.1f}°C",
                    fontsize=12, color="black", weight="bold",
                    bbox=dict(facecolor="white", edgecolor="none", boxstyle="round,pad=0.3", alpha=0.8)
                )
                
            if (xm is not None) and (ym is not None):
                ax_r.scatter([xm], [ym], s=70, c="cyan", edgecolors="black", linewidths=1.0)
                
                
              
                #change the color here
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

        result_json = {
            "status": "ok",
            "image": image_list,
            "max_temp": max_list,
            "min_temp": min_list,
            "compartment_type": sub_list,
            "message": "SPECIAL FLOW",
            "predicted_class": predicted_class,
            "selected_class": selected_class,
        }
        return result_json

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
    tmin, tmax, delta = minmax(cleaned_overlay)
    try:
        yM, xM = np.unravel_index(np.nanargmax(cleaned_overlay), cleaned_overlay.shape)
        ym, xm = np.unravel_index(np.nanargmin(cleaned_overlay), cleaned_overlay.shape)
    except ValueError:
        yM = xM = ym = xm = None

    # Compose one image
    fig, ax = plt.subplots(figsize=(12, 8), dpi=150)
    ax.imshow(rgb)

    # Quantized display overlay (aesthetic) using centers
    display_src = gaussian_filter(smoothed, GAUSS_SIGMA)
    centers = 0.5 * (band_edges[:-1] + band_edges[1:])
    display_overlay = np.full_like(smoothed, np.nan, dtype=float)
    valid_mask = ~np.isnan(display_src)
    idx = np.digitize(display_src[valid_mask], band_edges) - 1
    idx = np.clip(idx, 0, len(centers) - 1)
    display_overlay[valid_mask] = centers[idx]

    im = ax.imshow(display_overlay, cmap=cmap, norm=norm, alpha=0.6)
    # bar color (legend)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Temperature (°C)", fontsize=16)
    cbar.ax.tick_params(labelsize=13)


    if (xM is not None) and (yM is not None):
        ax.scatter([xM], [yM], s=70, c="lime", edgecolors="black", linewidths=1.0)
        
       
        #change the color here
        
        ax.text(
            xM + 5, yM - 5, f"Max {tmax:.1f}°C",
            fontsize=12, color="black", weight="bold",
            bbox=dict(facecolor="white", edgecolor="none", boxstyle="round,pad=0.3", alpha=0.8)
        )

    if (xm is not None) and (ym is not None):
        ax.scatter([xm], [ym], s=70, c="cyan", edgecolors="black", linewidths=1.0)
        
        
        #change the color here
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

    result_json = {
        "status": "ok",
        "image": [fig_base64],
        "max_temp": [round(tmax, 1) if tmax is not None and not np.isnan(tmax) else None],
        "min_temp": [round(tmin, 1) if tmin is not None and not np.isnan(tmin) else None],
        "compartment_type": [pred_norm],
        "message": "DEFAULT FLOW",
        "predicted_class": predicted_class,
        "selected_class": selected_class,
    }

    return result_json
