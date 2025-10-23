#!/usr/bin/env python
"""
Script to create the Classicap dataset index.

Run this script with:
    python scripts/make_classicap_index.py "/Volumes/T7 Shield/SepThesisWork/Classicap_mini/Classicap_mini_v1"
"""

import argparse
import glob
import json
import os
from mirdata.validate import md5


def make_classicap_index(dataset_data_path):
    """
    Create index file for Classicap dataset.

    Args:
        dataset_data_path: Path to the Classicap_mini_v1 folder
    """

    # Get all audio files to determine track IDs
    audio_dir = os.path.join(dataset_data_path, "audio")
    audio_files = sorted(glob.glob(os.path.join(audio_dir, "*.wav")))

    # Extract track IDs from audio filenames (e.g., "000b4cd1_part01.wav" -> "000b4cd1_part01")
    track_ids = [os.path.basename(f).replace(".wav", "") for f in audio_files]

    print(f"Found {len(track_ids)} tracks")

    # Create metadata entries
    metadata_files = {
        "piece_metadata": "metadata/piece_metadata.csv",
        "piece_metadata_admin": "metadata/piece_metadata_admin.csv",
        "piece_metadata_user": "metadata/piece_metadata_user.csv",
        "readme": "metadata/README.md",
    }

    index_metadata = {}
    for key, rel_path in metadata_files.items():
        full_path = os.path.join(dataset_data_path, rel_path)
        if os.path.exists(full_path):
            checksum = md5(full_path)
            index_metadata[key] = (rel_path, checksum)
            print(f"Added metadata: {key}")
        else:
            print(f"Warning: metadata file not found: {rel_path}")

    # Create track entries
    index_tracks = {}
    for track_id in track_ids:
        # Audio file
        audio_rel_path = f"audio/{track_id}.wav"
        audio_full_path = os.path.join(dataset_data_path, audio_rel_path)
        audio_checksum = md5(audio_full_path)

        # Audio caption
        caption_rel_path = f"annotation_audio_caption/{track_id}.caption.txt"
        caption_full_path = os.path.join(dataset_data_path, caption_rel_path)
        caption_checksum = (
            md5(caption_full_path) if os.path.exists(caption_full_path) else None
        )

        # Theoretical analysis
        analysis_rel_path = f"annotation_theoretical_analysis/{track_id}.caption.txt"
        analysis_full_path = os.path.join(dataset_data_path, analysis_rel_path)
        analysis_checksum = (
            md5(analysis_full_path) if os.path.exists(analysis_full_path) else None
        )

        index_tracks[track_id] = {
            "audio": (audio_rel_path, audio_checksum),
        }

        if caption_checksum:
            index_tracks[track_id]["audio_caption"] = (
                caption_rel_path,
                caption_checksum,
            )

        if analysis_checksum:
            index_tracks[track_id]["theoretical_analysis"] = (
                analysis_rel_path,
                analysis_checksum,
            )

        if len(index_tracks) % 50 == 0:
            print(f"Processed {len(index_tracks)} tracks...")

    print(f"Successfully created index for {len(index_tracks)} tracks")

    # Create the final index structure
    dataset_index = {
        "version": "1.0",
        "metadata": index_metadata,
        "tracks": index_tracks,
    }

    # Write to file
    output_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "mirdata",
        "datasets",
        "indexes",
        "classicap_index_1.0.json",
    )

    with open(output_path, "w") as fhandle:
        json.dump(dataset_index, fhandle, indent=2)

    print(f"\nIndex file created at: {output_path}")
    print(f"Total tracks: {len(track_ids)}")
    print(f"Metadata files: {len(index_metadata)}")


def main(args):
    make_classicap_index(args.dataset_data_path)


if __name__ == "__main__":
    PARSER = argparse.ArgumentParser(description="Make Classicap index file.")
    PARSER.add_argument(
        "dataset_data_path",
        type=str,
        help='Path to Classicap dataset folder (e.g., "/Volumes/T7 Shield/.../Classicap_mini_v1")',
    )

    main(PARSER.parse_args())
