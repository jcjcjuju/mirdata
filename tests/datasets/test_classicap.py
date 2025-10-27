"""Tests for Classicap dataset loader"""

import os
import numpy as np
from mirdata.datasets import classicap
from tests.test_utils import run_track_tests


def test_track():
    """Test Classicap track loading and attributes"""
    default_trackid = "000b4cd1_part01"
    data_home = "tests/resources/mir_datasets/classicap"
    dataset = classicap.Dataset(data_home, version="test")
    track = dataset.track(default_trackid)

    expected_attributes = {
        "track_id": "000b4cd1_part01",
        "audio_path": os.path.join(data_home, "audio/000b4cd1_part01.wav"),
        "audio_caption_path": os.path.join(
            data_home, "annotation_audio_caption/000b4cd1_part01.caption.txt"
        ),
        "theoretical_analysis_path": os.path.join(
            data_home, "annotation_theoretical_analysis/000b4cd1_part01.caption.txt"
        ),
    }

    expected_property_types = {
        "audio": tuple,
        "audio_caption": (type(None), str),
        "theoretical_analysis": (type(None), str),
        "piece_metadata": (type(None), dict),
    }

    run_track_tests(track, expected_attributes, expected_property_types)


def test_load_audio_caption():
    """Test loading audio caption"""
    path = "tests/resources/mir_datasets/classicap/annotation_audio_caption/test.caption.txt"
    caption = classicap.load_audio_caption(path)
    if caption is not None:
        assert isinstance(caption, str)
    assert classicap.load_audio_caption(None) is None


def test_load_theoretical_analysis():
    """Test loading theoretical analysis"""
    path = "tests/resources/mir_datasets/classicap/annotation_theoretical_analysis/test.caption.txt"
    analysis = classicap.load_theoretical_analysis(path)
    if analysis is not None:
        assert isinstance(analysis, str)
    assert classicap.load_theoretical_analysis(None) is None


def test_load_audio():
    """Test audio loading"""
    path = "tests/resources/mir_datasets/classicap/audio/test.wav"
    audio = classicap.load_audio(path)
    if audio is not None:
        y, sr = audio
        assert isinstance(y, np.ndarray)
        assert isinstance(sr, (int, float))
    assert classicap.load_audio(None) is None


def test_dataset():
    """Smoke test for dataset"""
    data_home = "tests/resources/mir_datasets/classicap"
    dataset = classicap.Dataset(data_home, version="test")

    assert dataset is not None
    assert hasattr(dataset, "track_ids")
    assert isinstance(dataset.track_ids, list)