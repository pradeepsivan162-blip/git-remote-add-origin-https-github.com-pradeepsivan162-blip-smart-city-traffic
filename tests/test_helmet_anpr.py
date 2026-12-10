"""
tests/test_helmet_anpr.py
─────────────────────────
Unit tests for No-Helmet Rider Detection, ANPR Number Plate Capture,
and Automated E-Challan Fine Generation.
"""

import cv2
import numpy as np
import pandas as pd

from src.helmet_anpr import (
    HELMET_FINE_INR,
    REPEAT_OFFENDER_FINE_INR,
    analyze_helmet_violations_frame,
    classify_helmet_in_head_roi,
    generate_helmet_violation_demo_frame,
    locate_number_plate,
    save_challans_to_ledger,
)


def test_classify_helmet_vs_no_helmet():
    # Exposed face skin-tone patch -> NOT wearing helmet
    face_roi = np.full((60, 60, 3), (120, 158, 212), dtype=np.uint8)
    wearing, conf, _ = classify_helmet_in_head_roi(face_roi)
    assert wearing is False
    assert conf >= 0.70

    # Bright blue helmet dome -> wearing helmet
    helmet_roi = np.full((60, 60, 3), (235, 145, 20), dtype=np.uint8)
    wearing2, conf2, _ = classify_helmet_in_head_roi(helmet_roi)
    assert wearing2 is True
    assert conf2 >= 0.70


def test_locate_number_plate_extracts_crop():
    frame, _ = generate_helmet_violation_demo_frame(variant=0)
    # Rider 1 bike region around cx=435, top_y=115
    box, crop = locate_number_plate(frame, (395, 210, 475, 325))
    assert len(box) == 4
    assert crop is not None and crop.size > 0
    assert crop.shape[1] >= 100


def test_analyze_helmet_violations_captures_plates_and_fines(tmp_path):
    frame, hints = generate_helmet_violation_demo_frame(variant=1)
    ann, res = analyze_helmet_violations_frame(
        frame,
        camera_location="CAM-01 Gandhipuram Flyover",
        engine="opencv",
        plate_hints=hints,
    )
    assert ann.shape == frame.shape
    assert res["riders_detected"] == 3
    assert res["helmet_compliant"] == 1
    assert res["violations_count"] == 2
    assert res["total_fines_inr"] == 2 * HELMET_FINE_INR

    for v in res["violations"]:
        assert v["plate_number"].startswith("TN ")
        assert v["rider_rgb"] is not None
        assert v["plate_rgb"] is not None

    # Repeat offender escalation test
    repeat_plate = res["violations"][0]["plate_number"]
    _, res2 = analyze_helmet_violations_frame(
        frame,
        engine="opencv",
        existing_plates=[repeat_plate],
        plate_hints=hints,
    )
    repeat_fines = [v["fine_inr"] for v in res2["violations"] if v["plate_number"] == repeat_plate]
    assert REPEAT_OFFENDER_FINE_INR in repeat_fines

    # Persistent CSV ledger save test
    csv_out = tmp_path / "echallan_test.csv"
    save_challans_to_ledger(res["violations"], csv_path=csv_out)
    assert csv_out.exists()
    df = pd.read_csv(csv_out)
    assert len(df) == 2
    assert set(df["fine_inr"]) == {HELMET_FINE_INR}
