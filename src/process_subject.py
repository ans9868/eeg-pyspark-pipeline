
from .process_epoch import process_epoch

def process_subject(subject_id: str):
    """
    Processes a single subject by iterating through their epochs,
    calling process_epoch for each, and returning a list of rows.
    """
    # In a real scenario, you would determine the number of epochs for the subject.
    # For this dummy version, we'll assume a fixed number of epochs.
    num_epochs = 5 
    
    subject_data = []
    for epoch_id in range(1, num_epochs + 1):
        epoch_data = process_epoch(epoch_id)
        
        row = {
            'subject': subject_id,
            'epoch': epoch_id,
            **epoch_data
        }
        subject_data.append(row)
        
    return subject_data
