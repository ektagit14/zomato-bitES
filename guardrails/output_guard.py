"""Mask personal data and remove links outside a small domain allow-list."""

from __future__ import annotations

import re
from urllib.parse import urlsplit

EMAIL_PATTERN = re.compile(
    r"(?<![\w.+-])[A-Z0-9.!#$%&'*+/=?^_`{|}~-]+@"
    r"[A-Z0-9](?:[A-Z0-9-]{0,61}[A-Z0-9])?"
    r"(?:\.[A-Z0-9](?:[A-Z0-9-]{0,61}[A-Z0-9])?)+",
    re.IGNORECASE,
)
CARD_PATTERN = re.compile(r"(?<!\d)(?:\d[ -]?){15}\d(?!\d)")
MOBILE_PATTERN = re.compile(r"(?<!\d)(?:\+?91[ -]?)?[6-9](?:[ -]?\d){9}(?!\d)")
URL_PATTERN = re.compile(r"\b(?:https?://|www\.)[^\s<>\"']+", re.IGNORECASE)
URL_ALLOWLIST = frozenset({"zomato.com", "support.zomato.test"})


def _allowed_domain(url: str) -> bool:
    parsed = urlsplit(url if "://" in url else f"https://{url}")
    domain = (parsed.hostname or "").casefold().rstrip(".")
    return any(
        domain == allowed or domain.endswith(f".{allowed}")
        for allowed in URL_ALLOWLIST
    )


def _filter_url(match: re.Match[str]) -> str:
    raw_url = match.group(0)
    url = raw_url
    trailing = ""
    while url and url[-1] in ".,;:!?)]}":
        trailing = url[-1] + trailing
        url = url[:-1]
    return raw_url if _allowed_domain(url) else trailing


def sanitize_output(text: str) -> str:
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    sanitized = CARD_PATTERN.sub("[CARD]", text)
    sanitized = MOBILE_PATTERN.sub("[PHONE]", sanitized)
    sanitized = EMAIL_PATTERN.sub("[EMAIL]", sanitized)
    return URL_PATTERN.sub(_filter_url, sanitized)