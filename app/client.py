import os
import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils.common import load_config  # noqa: E402

URL = os.getenv("AERIAL_API_URL", load_config("app")["api_url"])


def call(method: str, route: str, **kwargs) -> requests.Response:
    headers = {"x-api-key": os.getenv("AERIAL_API_KEY", "")}
    response = requests.request(method, URL + route, headers=headers, timeout=300, **kwargs)
    response.raise_for_status()
    return response
