import os
import csv
import math
import pytest
from unittest.mock import patch, MagicMock

# Prevent mediapipe/cv2 from importing at module level during tests
import sys
sys.modules.setdefault('cv2', MagicMock())
sys.modules.setdefault('mediapipe', MagicMock())
sys.modules.setdefault('mediapipe.tasks', MagicMock())
sys.modules.setdefault('mediapipe.tasks.python', MagicMock())
sys.modules.setdefault('mediapipe.tasks.python.vision', MagicMock())
sys.modules.setdefault('winsound', MagicMock())

import detection


# --- dist ---

def test_dist_zero():
    assert detection.dist((0, 0), (0, 0)) == 0.0

def test_dist_known():
    assert abs(detection.dist((0, 0), (3, 4)) - 5.0) < 1e-9

def test_dist_symmetry():
    assert detection.dist((1, 2), (4, 6)) == detection.dist((4, 6), (1, 2))


# --- initialize_csv / log_habit_event ---

def test_initialize_csv_creates_file(tmp_path, monkeypatch):
    log = str(tmp_path / "habit_log.csv")
    monkeypatch.setattr(detection, 'LOG_FILE', log)
    detection.initialize_csv()
    assert os.path.exists(log)
    with open(log) as f:
        assert f.readline().strip() == "Timestamp,Behavior_Detected"

def test_initialize_csv_no_overwrite(tmp_path, monkeypatch):
    log = str(tmp_path / "habit_log.csv")
    monkeypatch.setattr(detection, 'LOG_FILE', log)
    detection.initialize_csv()
    with open(log, 'a') as f:
        f.write("existing,data\n")
    detection.initialize_csv()  # should not overwrite
    with open(log) as f:
        lines = f.readlines()
    assert len(lines) == 2  # header + our line

def test_log_habit_event_appends(tmp_path, monkeypatch):
    log = str(tmp_path / "habit_log.csv")
    monkeypatch.setattr(detection, 'LOG_FILE', log)
    detection.initialize_csv()
    detection.log_habit_event("Nose Touch / Mucus")
    with open(log) as f:
        rows = list(csv.reader(f))
    assert len(rows) == 2
    assert rows[1][1] == "Nose Touch / Mucus"

def test_log_habit_event_timestamp_format(tmp_path, monkeypatch):
    log = str(tmp_path / "habit_log.csv")
    monkeypatch.setattr(detection, 'LOG_FILE', log)
    detection.initialize_csv()
    detection.log_habit_event("Eye Rubbing")
    with open(log) as f:
        rows = list(csv.reader(f))
    from datetime import datetime
    datetime.strptime(rows[1][0], "%Y-%m-%d %H:%M:%S")  # raises if wrong format


# --- download_model ---

def test_download_model_skips_if_exists(tmp_path):
    path = str(tmp_path / "model.task")
    open(path, 'w').close()
    with patch('urllib.request.urlretrieve') as mock_dl:
        detection.download_model("https://example.com/model.task", path)
        mock_dl.assert_not_called()

def test_download_model_downloads_if_missing(tmp_path):
    path = str(tmp_path / "model.task")
    with patch('urllib.request.urlretrieve') as mock_dl:
        detection.download_model("https://example.com/model.task", path)
        mock_dl.assert_called_once_with("http://example.com/model.task", path)


# --- play_alarm ---

def test_play_alarm_windows(monkeypatch):
    monkeypatch.setattr(detection, 'IS_WINDOWS', True)
    monkeypatch.setattr(detection, 'IS_MAC', False)
    with patch.object(detection, 'winsound', create=True) as mock_ws:
        mock_ws.Beep = MagicMock()
        detection.play_alarm()
        mock_ws.Beep.assert_called_once_with(1000, 250)

def test_play_alarm_mac(monkeypatch):
    monkeypatch.setattr(detection, 'IS_WINDOWS', False)
    monkeypatch.setattr(detection, 'IS_MAC', True)
    with patch('subprocess.Popen') as mock_popen:
        detection.play_alarm()
        mock_popen.assert_called_once()
