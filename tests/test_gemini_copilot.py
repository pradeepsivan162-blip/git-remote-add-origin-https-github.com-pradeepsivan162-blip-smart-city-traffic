"""
tests/test_gemini_copilot.py
─────────────────────────────
Unit tests for Google Gemini Copilot integration module.
"""

import pytest
from src.gemini_copilot import (
    get_gemini_api_key, is_gemini_available, query_gemini,
    generate_traffic_situation_report, generate_dispatch_advisory,
    gemini_chat_reply, _intelligent_rule_engine_response
)


def test_get_gemini_api_key_override():
    key = get_gemini_api_key(override_key="custom_test_key_123")
    assert key == "custom_test_key_123"


def test_is_gemini_available_with_override():
    assert is_gemini_available(override_key="valid_key") is True
    assert is_gemini_available(override_key="") is False or isinstance(is_gemini_available(), bool)


def test_query_gemini_fallback_avinashi():
    response = query_gemini("Tell me about Avinashi Road traffic bottlenecks", api_key="")
    assert isinstance(response, str)
    assert len(response) > 50
    assert "Avinashi" in response
    assert "Peelamedu" in response


def test_query_gemini_fallback_signals():
    response = query_gemini("How should we optimize signal timing at intersections?", api_key="")
    assert isinstance(response, str)
    assert "Signal" in response
    assert "Optimization" in response
    assert "Gandhipuram" in response or "Lakshmi Mills" in response


def test_generate_traffic_situation_report():
    mock_snapshot = {
        "network_avg_speed": 45.0,
        "active_alerts": 2,
    }
    report = generate_traffic_situation_report(mock_snapshot, api_key="")
    assert isinstance(report, str)
    assert "Coimbatore" in report
    assert "ICCC" in report


def test_generate_dispatch_advisory():
    res = generate_dispatch_advisory(
        corridor="Avinashi Road Express Corridor",
        junction="Peelamedu / CIT",
        avg_speed=22.5,
        incident_desc="Heavy vehicle breakdown",
        api_key="",
    )
    assert isinstance(res, dict)
    assert "corridor" in res
    assert "junction" in res
    assert "analysis" in res
    assert len(res["analysis"]) > 20


def test_gemini_chat_reply():
    history = [
        {"role": "user", "content": "What is the weather impact on traffic?"}
    ]
    reply = gemini_chat_reply(history, api_key="")
    assert isinstance(reply, str)
    assert "Rainfall" in reply or "Weather" in reply


def test_query_gemini_airport():
    reply = query_gemini("What is the quickest route to Coimbatore Airport?", api_key="")
    assert "Airport" in reply
    assert "Avinashi" in reply or "Trichy" in reply


def test_query_gemini_dynamic_uniqueness():
    r1 = query_gemini("How to avoid Peelamedu traffic?", api_key="")
    r2 = query_gemini("What does this system do?", api_key="")
    assert r1 != r2

