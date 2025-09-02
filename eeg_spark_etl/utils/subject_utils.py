"""
Utility functions for subject-related operations in the EEG PySpark pipeline.
"""

import os
from typing import Optional

# TODO: do this with mne.bids (I didn't know this existed until recently, it will automate this process with a few lines of code)
def extract_subject_id(file_path: str) -> str:
    """
    Extract subject ID from a file path using a two-step approach:
    1. Look for directory names starting with 'sub-' (e.g., 'sub-001')
    2. Fallback to using the filename (without extension)
    
    Args:
        file_path: Path to the EEG data file
        
    Returns:
        str: Extracted subject ID
        
    Examples:
        >>> extract_subject_id("/path/to/sub-001/eeg/data.set")
        "sub-001"
        >>> extract_subject_id("/path/to/data/patient_001.set")
        "patient_001"
    """
    # Extract subject ID from path (e.g., "sub-001" from "/path/to/sub-001/eeg/...")
    path_parts = file_path.split('/')
    subject_id = None
    
    # Look for subject ID in path parts
    for part in path_parts:
        if part.startswith('sub-'):
            subject_id = part
            break
    
    # Fallback: use filename as subject ID (after last '/' or '\')
    if subject_id is None:
        filename = os.path.basename(file_path)
        # Remove file extension if present
        subject_id = os.path.splitext(filename)[0]
    
    return subject_id
