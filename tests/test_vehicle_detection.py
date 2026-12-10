"""
tests/test_vehicle_detection.py
───────────────────────────────
Unit tests for YOLO + OpenCV Real-Time Vehicle Detection, Counting,
Density Estimation, and Movement Tracking.
"""

import pathlib
import cv2
import numpy as np
import pytest

from src.vehicle_detection import (
    TARGET_CLASSES,
    VehicleTracker,
    YOLOVehicleAnalyzer,
    _classify_auto_heuristic,
    _map_class_name,
    estimate_vehicle_density,
    generate_coimbatore_cctv_video,
)


def test_class_mapping_supports_five_vehicle_types():
    assert _map_class_name("car", 2) == "car"
    assert _map_class_name("motorcycle", 3) == "motorcycle"
    assert _map_class_name("bus", 5) == "bus"
    assert _map_class_name("truck", 7) == "truck"
    assert _map_class_name("auto-rickshaw", 99) == "auto"
    assert set(TARGET_CLASSES) == {"car", "motorcycle", "bus", "truck", "auto"}


def test_auto_rickshaw_hsv_heuristic():
    frame = np.zeros((200, 200, 3), dtype=np.uint8)
    # Paint a yellow-amber canopy rectangle in BGR (OpenCV HSV H~30)
    cv2.rectangle(frame, (50, 40), (110, 110), (0, 215, 255), -1)
    assert _classify_auto_heuristic(frame, (50, 40, 110, 110), "car") == "auto"


def test_vehicle_tracker_movement_and_line_counting():
    tracker = VehicleTracker(fps=15.0)
    line_y = 100

    # Frame 1: vehicle above line
    t1 = tracker.update(
        [{"class_name": "car", "conf": 0.9, "bbox": (40, 70, 80, 110), "centroid": (60, 90)}],
        counting_line_y=line_y,
    )
    assert len(t1) == 1
    tid = t1[0]["track_id"]

    # Frame 2: vehicle crosses downward past line_y=100
    t2 = tracker.update(
        [{"class_name": "car", "conf": 0.9, "bbox": (40, 90, 80, 130), "centroid": (60, 110)}],
        counting_line_y=line_y,
    )
    assert t2[0]["track_id"] == tid
    assert t2[0]["direction"] == "Inbound"
    assert t2[0]["speed_kmh"] > 0.0
    assert tracker.counts_by_class["car"] == 1
    assert tracker.direction_counts["Inbound"] == 1

    # Frame 3: continues moving; must NOT double-count same track_id
    tracker.update(
        [{"class_name": "car", "conf": 0.9, "bbox": (40, 110, 80, 150), "centroid": (60, 130)}],
        counting_line_y=line_y,
    )
    assert tracker.counts_by_class["car"] == 1


def test_estimate_vehicle_density_levels():
    dets = [
        {"class_name": "bus", "bbox": (10, 10, 160, 210)},
        {"class_name": "truck", "bbox": (180, 10, 340, 220)},
        {"class_name": "car", "bbox": (360, 40, 450, 150)},
        {"class_name": "auto", "bbox": (460, 50, 520, 140)},
        {"class_name": "motorcycle", "bbox": (530, 60, 560, 130)},
    ]
    d = estimate_vehicle_density(dets, (450, 800, 3))
    assert d["in_frame_total"] == 5
    assert d["pcu_equivalent"] == 7.3
    assert d["density_score"] > 30.0
    assert d["road_occupancy_pct"] > 0.0


def test_yolov8_real_photo_detection():
    import ultralytics
    bus_img = pathlib.Path(ultralytics.__file__).parent / "assets" / "bus.jpg"
    img = cv2.imread(str(bus_img))
    assert img is not None

    analyzer = YOLOVehicleAnalyzer(conf_threshold=0.25)
    annotated, metrics = analyzer.analyze_frame(img, engine="yolo")
    assert annotated.shape == img.shape
    assert metrics["class_counts"]["bus"] >= 1
    assert metrics["in_frame_total"] >= 1


def test_cctv_video_counting_density_and_tracking(tmp_path):
    vid_path = tmp_path / "cbe_cctv_test.mp4"
    generate_coimbatore_cctv_video(str(vid_path), num_frames=95)

    analyzer = YOLOVehicleAnalyzer(conf_threshold=0.25)
    res = analyzer.analyze_video(str(vid_path), engine="opencv_mog2", max_frames=95, frame_stride=1)
    assert res["frames_processed"] == 95
    assert res["unique_total_counted"] == 8
    for cls in TARGET_CLASSES:
        assert res["unique_counts_by_class"][cls] >= 1, f"Expected >=1 {cls}, got {res['unique_counts_by_class']}"
    assert res["avg_density_score"] > 0.0
    assert res["avg_speed_kmh"] > 0.0
    assert not res["timeline_df"].empty
