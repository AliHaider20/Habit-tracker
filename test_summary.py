import os
import csv
import pytest
from unittest.mock import patch

import summary


# --- behavior_color ---

def test_behavior_color_nose():
    assert summary.behavior_color("Nose Touch / Mucus", 0) == "#0284c7"

def test_behavior_color_nail():
    assert summary.behavior_color("Nail Biting / Mouth Touch", 1) == "#d97706"

def test_behavior_color_eye():
    assert summary.behavior_color("Eye Rubbing", 2) == "#7c3aed"

def test_behavior_color_unknown_fallback():
    color = summary.behavior_color("Unknown Behavior", 0)
    # tab10(0) returns an RGBA tuple, not a hex string
    assert color is not None
    assert color != "#0284c7"


# --- analyze_habit_log ---

def _write_csv(path, rows):
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(["Timestamp", "Behavior_Detected"])
        w.writerows(rows)

def test_analyze_missing_file(capsys):
    summary.analyze_habit_log("nonexistent_file_xyz.csv")
    assert "not found" in capsys.readouterr().out

def test_analyze_empty_file(tmp_path, capsys):
    log = str(tmp_path / "habit_log.csv")
    _write_csv(log, [])
    summary.analyze_habit_log(log)
    assert "empty" in capsys.readouterr().out

def test_analyze_prints_summary(tmp_path, capsys):
    log = str(tmp_path / "habit_log.csv")
    _write_csv(log, [
        ["2024-01-01 10:00:00", "Nose Touch / Mucus"],
        ["2024-01-01 11:00:00", "Eye Rubbing"],
        ["2024-01-01 11:30:00", "Nose Touch / Mucus"],
    ])
    with patch('matplotlib.pyplot.show'), patch('matplotlib.pyplot.savefig'):
        summary.analyze_habit_log(log)
    out = capsys.readouterr().out
    assert "Total Logged Episodes : 3" in out
    assert "Nose Touch / Mucus" in out

def test_analyze_saves_image(tmp_path, capsys):
    log = str(tmp_path / "habit_log.csv")
    _write_csv(log, [["2024-01-01 09:00:00", "Nail Biting / Mouth Touch"]])
    with patch('matplotlib.pyplot.show'), \
         patch('matplotlib.pyplot.savefig') as mock_save:
        summary.analyze_habit_log(log)
        mock_save.assert_called_once()

def test_analyze_three_behavior_types(tmp_path):
    """Color list must not crash with 3 behavior types."""
    log = str(tmp_path / "habit_log.csv")
    _write_csv(log, [
        ["2024-01-01 10:00:00", "Nose Touch / Mucus"],
        ["2024-01-01 11:00:00", "Eye Rubbing"],
        ["2024-01-01 12:00:00", "Nail Biting / Mouth Touch"],
    ])
    with patch('matplotlib.pyplot.show'), patch('matplotlib.pyplot.savefig'):
        summary.analyze_habit_log(log)  # must not raise IndexError
