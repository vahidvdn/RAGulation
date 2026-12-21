"""Download the regulations and record them in the Manifest.

This is the only part of ingestion that touches the network. Everything after
it (`ragulation ingest build`) works offline from the saved HTML.

We ask CELLAR, the Publications Office's document repository behind EUR-Lex,
rather than the eur-lex.europa.eu website: it serves the very same XHTML, but
the website puts a JavaScript bot check in front of scripted downloads.
"""

import hashlib
from datetime import UTC, datetime
from pathlib import Path

import httpx

from ragulation.ingest.corpus import MANIFEST_FILE, raw_html_path
from ragulation.ingest.models import Manifest, Regulation, Source

# The text as first published in the Official Journal, by CELEX number.
SOURCES: dict[Regulation, str] = {
    "AIA": "32024R1689",
    "GDPR": "32016R0679",
}
_URL = "https://publications.europa.eu/resource/celex/{celex}"


def fetch_sources(raw_dir: Path, processed_dir: Path) -> Manifest:
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    sources: list[Source] = []
    # `with ... as client:` closes the connection pool when the block ends,
    # even if an error is raised (like try/finally around `client.close()`).
    with httpx.Client(
        follow_redirects=True,
        timeout=60.0,
        headers={
            "User-Agent": "ragulation-ingest",
            # CELLAR picks the format and language from these headers.
            "Accept": "application/xhtml+xml",
            "Accept-Language": "eng",
        },
    ) as client:
        for regulation, celex in SOURCES.items():
            url = _URL.format(celex=celex)
            response = client.get(url)
            response.raise_for_status()
            html = response.content
            if b'id="art_1"' not in html:
                # Guard against an error or challenge page instead of the regulation.
                raise RuntimeError(f"{url} did not return the regulation text")
            raw_html_path(raw_dir, regulation).write_bytes(html)
            sources.append(
                Source(
                    regulation=regulation,
                    celex=celex,
                    url=url,
                    fetched_at=datetime.now(UTC).isoformat(timespec="seconds"),
                    sha256=hashlib.sha256(html).hexdigest(),
                )
            )

    manifest = Manifest(sources=sources)
    (processed_dir / MANIFEST_FILE).write_text(manifest.model_dump_json(indent=2) + "\n")
    return manifest
