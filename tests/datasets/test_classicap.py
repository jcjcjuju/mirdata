"""Tests for Classicap dataset loader"""

import os
import numpy as np

from mirdata.datasets import classicap
from tests.test_utils import run_track_tests


def test_track():
    """Test Classicap track loading and attributes"""
    default_trackid = "000b4cd1_part01"
    data_home = os.path.normpath("tests/resources/mir_datasets/classicap")
    dataset = classicap.Dataset(data_home, version="test")
    track = dataset.track(default_trackid)

    expected_attributes = {
        "audio_path": os.path.join(
            os.path.normpath("tests/resources/mir_datasets/classicap/"),
            "audio/000b4cd1_part01.wav",
        ),
        "audio_caption_path": os.path.join(
            os.path.normpath("tests/resources/mir_datasets/classicap/"),
            "annotation_audio_caption/000b4cd1_part01.caption.txt",
        ),
        "theoretical_analysis_path": os.path.join(
            os.path.normpath("tests/resources/mir_datasets/classicap/"),
            "annotation_theoretical_analysis/000b4cd1_part01.caption.txt",
        ),
        "track_id": "000b4cd1_part01",
    }

    expected_property_types = {
        "audio": tuple,
        "audio_caption": str,
        "theoretical_analysis": str,
        "piece_metadata": dict,
    }

    run_track_tests(track, expected_attributes, expected_property_types)

    # Test audio properties
    audio, sr = track.audio
    assert sr == 22050, f"sample rate {sr} is not 22050"
    assert isinstance(audio, np.ndarray), "audio should be a numpy array"
    assert audio.shape[0] > 0, "audio should not be empty"


def test_load_audio_caption():
    """Test loading audio caption annotations"""
    caption_path = "tests/resources/mir_datasets/classicap/annotation_audio_caption/000b4cd1_part01.caption.txt"
    caption = classicap.load_audio_caption(caption_path)

    assert isinstance(caption, str), "caption should be a string"
    assert len(caption) > 0, "caption should not be empty"
    assert (
        "bold" in caption.lower() and "lyrical" in caption.lower()
    ), "caption content check"

    # Test None handling
    assert classicap.load_audio_caption(None) is None


def test_load_theoretical_analysis():
    """Test loading theoretical analysis annotations"""
    analysis_path = "tests/resources/mir_datasets/classicap/annotation_theoretical_analysis/000b4cd1_part01.caption.txt"
    analysis = classicap.load_theoretical_analysis(analysis_path)

    assert isinstance(analysis, str), "analysis should be a string"
    assert len(analysis) > 0, "analysis should not be empty"
    assert "exposition" in analysis.lower(), "analysis content check"

    # Test None handling
    assert classicap.load_theoretical_analysis(None) is None


def test_load_audio():
    """Test loading audio files"""
    audio_path = "tests/resources/mir_datasets/classicap/audio/000b4cd1_part01.wav"
    audio, sr = classicap.load_audio(audio_path)

    assert isinstance(audio, np.ndarray), "audio should be numpy array"
    assert isinstance(sr, (int, float)), "sample rate should be numeric"
    assert audio.shape[0] > 0, "audio should not be empty"

    # Test None handling
    assert classicap.load_audio(None) is None


def test_metadata():
    """Test metadata loading"""
    data_home = os.path.normpath("tests/resources/mir_datasets/classicap")
    dataset = classicap.Dataset(data_home, version="test")

    metadata = dataset._metadata
    assert metadata is not None, "metadata should be loaded"
    assert isinstance(metadata, dict), "metadata should be a dictionary"

    # Check if test tracks are in metadata
    assert "000b4cd1_part01" in metadata, "test track should be in metadata"

    track_meta = metadata["000b4cd1_part01"]
    assert "movement" in track_meta, "movement should be in track metadata"
    assert "pianist" in track_meta, "pianist should be in track metadata"
    assert track_meta["pianist"] == "Glenn Gould", "pianist name check"


def test_dataset():
    """Test basic dataset functionality"""
    data_home = os.path.normpath("tests/resources/mir_datasets/classicap")
    dataset = classicap.Dataset(data_home, version="test")

    # Test dataset has tracks
    assert len(dataset.track_ids) == 3, "should have 3 test tracks"

    # Test getting a track
    track = dataset.track("000b4cd1_part01")
    assert track is not None, "track should be loaded"
    assert track.track_id == "000b4cd1_part01", "track id should match"

    # Test all track IDs are valid
    for track_id in dataset.track_ids:
        track = dataset.track(track_id)
        assert track is not None, f"track {track_id} should load"


def test_track_properties():
    """Test all track properties load correctly"""
    data_home = os.path.normpath("tests/resources/mir_datasets/classicap")
    dataset = classicap.Dataset(data_home, version="test")
    track = dataset.track("000b4cd1_part01")

    # Test audio caption
    caption = track.audio_caption
    assert caption is not None, "audio caption should load"
    assert isinstance(caption, str), "audio caption should be string"

    # Test theoretical analysis
    analysis = track.theoretical_analysis
    assert analysis is not None, "theoretical analysis should load"
    assert isinstance(analysis, str), "theoretical analysis should be string"

    # Test piece metadata
    metadata = track.piece_metadata
    assert metadata is not None, "piece metadata should load"
    assert isinstance(metadata, dict), "piece metadata should be dict"
    assert "movement" in metadata, "should have movement field"
    assert "pianist" in metadata, "should have pianist field"

    # Test audio
    audio_data = track.audio
    assert audio_data is not None, "audio should load"
    assert isinstance(audio_data, tuple), "audio should be tuple"
    assert len(audio_data) == 2, "audio should be (signal, sr)"


def test_multiple_tracks():
    """Test loading multiple tracks"""
    data_home = os.path.normpath("tests/resources/mir_datasets/classicap")
    dataset = classicap.Dataset(data_home, version="test")

    track_ids = ["000b4cd1_part01", "00d1011d_part01", "0427ce5d_part01"]

    for track_id in track_ids:
        track = dataset.track(track_id)
        assert track is not None, f"track {track_id} should load"
        assert track.track_id == track_id, "track id should match"

        # Verify files exist
        assert track.audio_path is not None, f"{track_id} should have audio path"
        assert (
            track.audio_caption_path is not None
        ), f"{track_id} should have caption path"
        assert (
            track.theoretical_analysis_path is not None
        ), f"{track_id} should have analysis path"
