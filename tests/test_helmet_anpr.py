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
    _pair_persons_with_bikes,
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

    # White helmet with peach/terracotta street wall edges -> wearing helmet
    white_helmet = np.full((60, 60, 3), (120, 158, 212), dtype=np.uint8)
    white_helmet[:, 10:50] = (235, 235, 235)
    assert classify_helmet_in_head_roi(white_helmet)[0] is True

    # Black full-face helmet with warm wall edges -> wearing helmet
    black_helmet = np.full((60, 60, 3), (120, 158, 212), dtype=np.uint8)
    black_helmet[:, 10:50] = (24, 24, 28)
    assert classify_helmet_in_head_roi(black_helmet)[0] is True

    # Open-face silver helmet (crown=silver, lower chin=skin) -> wearing helmet
    open_face = np.full((60, 60, 3), (120, 158, 212), dtype=np.uint8)
    open_face[:34, 10:50] = (210, 210, 210)
    assert classify_helmet_in_head_roi(open_face)[0] is True

    # Low-resolution distant head -> never falsely fined
    tiny = np.full((12, 12, 3), (120, 158, 212), dtype=np.uint8)
    assert classify_helmet_in_head_roi(tiny)[0] is True


def test_pair_persons_with_bikes_ignores_side_pedestrians():
    bikes = [(100, 150, 150, 230)]
    persons = [(185, 130, 220, 225)]  # Sidewalk pedestrian beside parked bike
    assert _pair_persons_with_bikes(persons, bikes) == []
    rider = [(108, 105, 145, 210)]
    assert len(_pair_persons_with_bikes(rider, bikes)) == 1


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
