import random
import string


def process_epoch(epoch_id: int):
    """
    Processes a single epoch and returns dummy data.
    """
    # In a real scenario, this would involve reading EEG data for the epoch
    # and extracting features.
    # For this dummy version, we just generate some random data.

    dummy_data = {
        "dummy_data_1": "".join(
            random.choices(string.ascii_uppercase + string.digits, k=10)
        ),
        "dummy_data_2": random.randint(1, 100),
        "dummy_data_3": random.uniform(1, 100),
    }

    return dummy_data
