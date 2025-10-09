"""
Utility functions for subject-related operations in the EEG PySpark pipeline.
"""

import os
from typing import Optional

# TODO: do this with mne.bids (I didn't know this existed until recently, it will automate this process with a few lines of code)
def extract_subject_id(file_path: str) -> int:
    """
    Extract subject ID from a file path and return as integer.
    1. Look for directory names starting with 'sub-' (e.g., 'sub-001')
    2. Extract the 3 digits after 'sub-' and convert to integer
    3. Fallback to using the filename (without extension) if no 'sub-' found
    
    Args:
        file_path: Path to the EEG data file
        
    Returns:
        int: Extracted subject ID as integer
        
    Examples:
        >>> extract_subject_id("/path/to/sub-001/eeg/data.set")
        1
        >>> extract_subject_id("/path/to/sub-038/eeg/data.set")
        38
        >>> extract_subject_id("/path/to/data/patient_001.set")
        1  
        >>> fallback case is hash(filename) % 1000
    """
    import re
    
    # Extract subject ID from path (e.g., "sub-001" from "/path/to/sub-001/eeg/...")
    path_parts = file_path.split('/')
    subject_id = None
    
    # Look for subject ID in path parts
    for part in path_parts:
        if part.startswith('sub-'):
            # Extract the 3 digits after 'sub-'
            match = re.match(r'sub-(\d{3})', part)
            if match:
                subject_id = int(match.group(1))
                break
    
    # Fallback: use filename as subject ID (after last '/' or '\')
    if subject_id is None:
        filename = os.path.basename(file_path)
        # Remove file extension if present
        filename_no_ext = os.path.splitext(filename)[0]
        # Try to extract digits from filename
        digits = re.findall(r'\d+', filename_no_ext)
        if digits:
            subject_id = int(digits[0])  # Use first number found
        else:
            # If no digits found, use hash of filename as fallback
            subject_id = abs(hash(filename_no_ext)) % 1000
    
    return subject_id
