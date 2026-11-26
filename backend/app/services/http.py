"""Shared HTTP session with a proper User-Agent (required by OSM services)."""
from __future__ import annotations

import requests

from ..config import USER_AGENT

session = requests.Session()
session.headers.update({"User-Agent": USER_AGENT})
