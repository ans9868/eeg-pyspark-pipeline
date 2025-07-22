import yaml
from typing import Any, Dict, Union


def load_config(path: str) -> Union[Dict[str, Any], Any]:
    with open(path, "r") as f:
        return yaml.safe_load(f)
