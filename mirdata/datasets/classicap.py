"""Classicap Dataset Loader

.. admonition:: Dataset Info
    :class: dropdown

    The Classicap dataset contains classical piano performances with detailed musical annotations.
    It includes 549 audio excerpts from classical piano pieces, each accompanied by two types of
    text annotations:
    
    1. **Audio Captions**: Descriptive narratives of the musical content, including melody, harmony,
       texture, and expressive elements.
    2. **Theoretical Analysis**: Formal music theory analysis including structure (e.g., fugue exposition),
       key areas, modulations, and compositional techniques.
    
    Each track represents a part (segment) of a larger classical piano work, performed by professional
    pianists. The dataset is particularly useful for music captioning, music information retrieval,
    and bridging audio analysis with music theory education.
    
    **Dataset Statistics:**
    
    - Total tracks: 549 audio segments
    - Audio format: WAV (48 kHz, 24-bit)
    - Annotations: Text-based (audio captions and theoretical analysis)
    - Musical content: Classical piano repertoire (Bach, Beethoven, Mozart, etc.)
    - Performers: Professional classical pianists
    
    **Metadata includes:**
    
    - Movement/piece name
    - Composer
    - Pianist/performer
    - Part number within piece
    - Source audio filename
    
    The dataset is designed for research in music understanding, automatic music captioning,
    and educational applications linking audio to music theory concepts.

"""

import csv
import os
from typing import Optional, TextIO

from deprecated.sphinx import deprecated  # type: ignore
from smart_open import open

from mirdata import annotations, core, download_utils, io


BIBTEX = """
@dataset{cui2025classicap,
  title={Classicap: Classical Piano Music with Audio Captions and Theoretical Analysis},
  author={Junhan Cui},
  year={2025},
  publisher={Zenodo},
  doi={10.5281/zenodo.17394078},
  url={https://doi.org/10.5281/zenodo.17394078},
  license={CC BY 4.0},
  note={A dataset of 549 classical piano excerpts with musical captions and theoretical analysis for music understanding research}
}
"""

INDEXES = {
    "default": "1.0",
    "test": "sample",
    "1.0": core.Index(
        filename="classicap_index_1.0.json",
        # TODO: Uncomment and update after uploading to Zenodo
        # url="https://zenodo.org/records/XXXXXXX/files/classicap_index_1.0.json?download=1",
        # checksum="MD5_CHECKSUM_HERE"  # Get this from Zenodo after upload
    ),
    "sample": core.Index(filename="classicap_index_1.0_sample.json"),
}

# TODO: Uncomment and update after uploading dataset to Zenodo
REMOTES = {}
# REMOTES = {
#     "all": download_utils.RemoteFileMetadata(
#         filename="Classicap_mini_v1.zip",
#         url="https://zenodo.org/records/XXXXXXX/files/Classicap_mini_v1.zip?download=1",  # TODO: Replace XXXXXXX
#         checksum="MD5_CHECKSUM_HERE",  # TODO: Get from Zenodo after upload
#         destination_dir=".",
#     )
# }

DOWNLOAD_INFO = """
    The Classicap dataset is available for download from Zenodo:
    https://doi.org/10.5281/zenodo.XXXXXXX  # TODO: Replace XXXXXXX with actual DOI
    
    The dataset is released under Creative Commons Attribution 4.0 International (CC BY 4.0) license.
    After downloading, the dataset will be automatically extracted to the data home directory.
    
    If you use this dataset, please cite:
    Junhan Cui. (2025). Classicap: Classical Piano Music with Audio Captions and Theoretical Analysis. 
    Zenodo. https://doi.org/10.5281/zenodo.XXXXXXX  # TODO: Replace XXXXXXX with actual DOI
"""

LICENSE_INFO = "Creative Commons Attribution 4.0 International (CC BY 4.0)"


class Track(core.Track):
    """Classicap Track class

    Args:
        track_id (str): track id of the track
        data_home (str): path to the mirdata home directory
        dataset_name (str): name of the dataset
        index (core.Index): the dataset's index
        metadata (dict or None): metadata for the track

    Attributes:
        track_id (str): track id
        audio_path (str): path to the audio file
        audio_caption_path (str): path to the audio caption annotation file
        theoretical_analysis_path (str): path to the theoretical analysis annotation file

    Cached Properties:
        audio_caption (str): descriptive text caption of the musical content
        theoretical_analysis (str): formal music theory analysis text
        piece_metadata (dict): metadata about the piece (movement, pianist, etc.)

    """

    def __init__(
        self,
        track_id,
        data_home,
        dataset_name,
        index,
        metadata,
    ):
        super().__init__(
            track_id,
            data_home,
            dataset_name,
            index,
            metadata,
        )

        self.audio_path = self.get_path("audio")
        self.audio_caption_path = self.get_path("audio_caption")
        self.theoretical_analysis_path = self.get_path("theoretical_analysis")

    @property
    def audio(self) -> Optional[tuple]:
        """Load the track's audio

        Returns:
            * np.ndarray - the audio signal
            * float - the sample rate

        """
        return load_audio(self.audio_path)

    @core.cached_property
    def audio_caption(self) -> Optional[str]:
        """Load the audio caption (descriptive musical narrative)

        Returns:
            str: descriptive text caption of the musical content, or None if not available

        """
        return load_audio_caption(self.audio_caption_path)

    @core.cached_property
    def theoretical_analysis(self) -> Optional[str]:
        """Load the theoretical analysis (music theory analysis)

        Returns:
            str: formal music theory analysis text, or None if not available

        """
        return load_theoretical_analysis(self.theoretical_analysis_path)

    @core.cached_property
    def piece_metadata(self) -> Optional[dict]:
        """Load metadata for this track from the metadata CSV

        Returns:
            dict: metadata including movement, pianist, part info, or None if not available

        """
        if self._track_metadata:
            return self._track_metadata
        return None

    def to_jams(self):
        """Convert the track to JAMS format

        Returns:
            jams.JAMS: the track in JAMS format

        """
        raise NotImplementedError("to_jams is not implemented for Classicap")


@io.coerce_to_bytes_io
def load_audio(fhandle: str) -> tuple:
    """Load a Classicap audio file

    Args:
        fhandle (str or file-like): path to audio file

    Returns:
        * np.ndarray - the audio signal
        * float - the sample rate

    """
    import librosa
    import numpy as np

    audio, sr = librosa.load(fhandle, sr=None, mono=True)
    return audio, sr


@io.coerce_to_string_io
def load_audio_caption(fhandle: TextIO) -> str:
    """Load an audio caption annotation

    Args:
        fhandle (str or file-like): path or file-like object pointing to an audio caption file

    Returns:
        str: the full text of the audio caption

    """
    return fhandle.read().strip()


@io.coerce_to_string_io
def load_theoretical_analysis(fhandle: TextIO) -> str:
    """Load a theoretical analysis annotation

    Args:
        fhandle (str or file-like): path or file-like object pointing to a theoretical analysis file

    Returns:
        str: the full text of the theoretical analysis

    """
    return fhandle.read().strip()


@core.docstring_inherit(core.Dataset)
class Dataset(core.Dataset):
    """The Classicap dataset"""

    def __init__(self, data_home=None, version="default"):
        super().__init__(
            data_home,
            version,
            name="classicap",
            track_class=Track,
            bibtex=BIBTEX,
            indexes=INDEXES,
            download_info=DOWNLOAD_INFO,
            license_info=LICENSE_INFO,
        )

    @core.cached_property
    def _metadata(self):
        """Load and parse the piece_metadata.csv file

        Returns:
            dict: dictionary mapping track_id to metadata dict

        """
        metadata_path = os.path.join(self.data_home, "metadata", "piece_metadata.csv")

        if not os.path.exists(metadata_path):
            return None

        metadata = {}
        with open(metadata_path, "r", encoding="utf-8") as fhandle:
            reader = csv.DictReader(fhandle)
            for row in reader:
                # Use the audio_filename (without .wav) as the track_id to match index
                track_id = row.get("audio_filename", "").replace(".wav", "")
                if track_id:
                    metadata[track_id] = {
                        "piece_id": track_id.split("_part")[0],  # Extract base piece ID
                        "movement": row.get("movement"),
                        "part_number": row.get("part_number"),
                        "total_parts": row.get("total_parts"),
                        "source_part": row.get("source_part"),
                        "pianist": row.get("pianist"),
                        "audio_filename": row.get("audio_filename"),
                        "original_audio_filename": row.get("original_audio_filename"),
                        "has_audio_caption": row.get("has_audio_caption") == "True",
                        "has_theoretical_analysis": row.get("has_theoretical_analysis")
                        == "True",
                    }

        return metadata
