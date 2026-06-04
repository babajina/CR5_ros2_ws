#!/usr/bin/env python3
"""Select one Grounded-SAM2 instance mask for FoundationPose."""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
from typing import Any

import cv2
import numpy as np


def load_mask(path: str) -> np.ndarray:
    mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise RuntimeError(f"cannot read mask: {path}")
    return mask


def normalize_binary(mask: np.ndarray) -> np.ndarray:
    return np.where(mask > 0, 255, 0).astype(np.uint8)


def parse_bbox(annotation: dict[str, Any], index: int) -> list[float]:
    bbox = annotation.get("bbox")
    if not isinstance(bbox, list) or len(bbox) != 4:
        raise RuntimeError(f"annotation {index} has invalid bbox: {bbox!r}")
    return [float(value) for value in bbox]


def erode_mask(path: str, kernel_size: int, iterations: int) -> None:
    if kernel_size < 1 or iterations < 1:
        return
    if kernel_size % 2 == 0:
        kernel_size += 1

    mask = normalize_binary(load_mask(path))
    kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
    eroded = cv2.erode(mask, kernel, iterations=iterations)
    cv2.imwrite(path, eroded)


def select_center(args: argparse.Namespace, data: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    annotations = data.get("annotations", [])
    if not annotations:
        raise RuntimeError("no GSAM2 annotations found")

    width = float(data.get("img_width") or 0)
    height = float(data.get("img_height") or 0)
    if width <= 0 or height <= 0:
        first_mask = load_mask(os.path.join(args.output_dir, "mask_000.png"))
        height, width = first_mask.shape[:2]

    target_x = float(args.center_x) * width
    target_y = float(args.center_y) * height
    candidates = []

    for index, annotation in enumerate(annotations):
        mask_path = os.path.join(args.output_dir, f"mask_{index:03d}.png")
        if not os.path.exists(mask_path):
            raise RuntimeError(f"missing instance mask: {mask_path}")

        mask = load_mask(mask_path)
        area = int(np.count_nonzero(mask > 0))
        if area < args.min_area:
            continue

        x1, y1, x2, y2 = parse_bbox(annotation, index)
        bbox_cx = 0.5 * (x1 + x2)
        bbox_cy = 0.5 * (y1 + y2)
        center_distance = math.hypot(bbox_cx - target_x, bbox_cy - target_y)
        candidates.append(
            {
                "mask_index": index,
                "mask_path": mask_path,
                "bbox": [x1, y1, x2, y2],
                "bbox_center": [bbox_cx, bbox_cy],
                "target_center": [target_x, target_y],
                "center_distance": center_distance,
                "mask_area": area,
                "score": annotation.get("score"),
                "class_name": annotation.get("class_name"),
            }
        )

    if not candidates:
        raise RuntimeError(f"no valid instance masks after min_area={args.min_area}")

    candidates.sort(key=lambda item: (item["center_distance"], -item["mask_area"]))
    return candidates[0], candidates


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Select a single GSAM2 mask for FoundationPose.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--result-json", required=True)
    parser.add_argument("--selected-mask", required=True)
    parser.add_argument("--mode", default="center", choices=["center"])
    parser.add_argument("--center-x", type=float, default=0.5)
    parser.add_argument("--center-y", type=float, default=0.5)
    parser.add_argument("--min-area", type=int, default=50)
    parser.add_argument("--erode-kernel", type=int, default=1)
    parser.add_argument("--erode-iterations", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not os.path.exists(args.result_json):
        raise RuntimeError(f"missing result json: {args.result_json}")

    with open(args.result_json) as f:
        data = json.load(f)

    if args.mode == "center":
        selected, candidates = select_center(args, data)
    else:
        raise RuntimeError(f"unsupported mode: {args.mode}")

    os.makedirs(os.path.dirname(args.selected_mask) or ".", exist_ok=True)
    shutil.copyfile(selected["mask_path"], args.selected_mask)
    if args.erode_kernel >= 1 and args.erode_iterations >= 1:
        print(f"[gsam2] erode selected mask: kernel={args.erode_kernel}, iterations={args.erode_iterations}")
        erode_mask(args.selected_mask, args.erode_kernel, args.erode_iterations)

    info_path = os.path.join(args.output_dir, "selected_mask_info.json")
    with open(info_path, "w") as f:
        json.dump(
            {
                "mode": args.mode,
                "selected": selected,
                "candidate_count": len(candidates),
                "all_candidates": candidates,
                "erode_kernel": args.erode_kernel,
                "erode_iterations": args.erode_iterations,
            },
            f,
            indent=2,
        )

    print(
        "[gsam2] selected "
        f"mask_index={selected['mask_index']} "
        f"bbox={np.array2string(np.asarray(selected['bbox']), precision=1)} "
        f"score={selected['score']} "
        f"center_distance={selected['center_distance']:.2f}px "
        f"mask_area={selected['mask_area']}"
    )
    print(f"[gsam2] selected_mask -> {args.selected_mask}")
    print(f"[gsam2] selected_info -> {info_path}")


if __name__ == "__main__":
    main()
