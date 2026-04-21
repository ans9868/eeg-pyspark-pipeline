"""Helpers for loading EEG raw files across supported formats."""

from __future__ import annotations

from pathlib import Path

import mne


def load_raw_eeg(file_path: str, preload: bool = True, verbose: bool = False):
    """Load an EEG recording using the appropriate MNE reader for its suffix."""
    suffix = Path(file_path).suffix.lower()

    if suffix == ".set":
        return mne.io.read_raw_eeglab(file_path, preload=preload, verbose=verbose)
    if suffix == ".edf":
        return mne.io.read_raw_edf(file_path, preload=preload, verbose=verbose)
    if suffix == ".fif":
        return mne.io.read_raw_fif(file_path, preload=preload, verbose=verbose)

    raise ValueError(f"Unsupported EEG file extension '{suffix}' for file: {file_path}")
