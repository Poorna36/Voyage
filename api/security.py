"""
api/security.py
===============
Input validation and access helpers shared by the route modules.

- ``PairId`` / ``SceneId``: path-parameter types that reject anything that
  could escape ``data/processed`` (slashes, backslashes, ``..``).
- ``safe_child``: joins a validated name onto a base directory and proves
  the result is still inside it.
- ``require_api_key``: dependency for endpoints that change server config.
- ``safe_extract_zip``: zip extraction with member-count, size and
  path-escape checks (zip bombs, zip-slip).
"""
from __future__ import annotations

import hmac
import zipfile
from pathlib import Path
from typing import Annotated

from fastapi import Header, HTTPException, status
from fastapi import Path as PathParam
from pydantic import AfterValidator, Field

from api.settings import get_settings

# Letters, digits, space and a small set of punctuation used in crater and
# mission names ("Shackleton Crater", "boguslawsky-site", "custom_x_1234").
# The pattern has no slash or backslash; ``_reject_parent_refs`` forbids "..",
# so no value can walk up a directory.
ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9 _\-.,()']{0,127}$"


def _reject_parent_refs(value: str) -> str:
    if ".." in value:
        raise ValueError("identifier must not contain '..'")
    return value


PairId = Annotated[str, PathParam(pattern=ID_PATTERN, max_length=128), AfterValidator(_reject_parent_refs)]
# Same rules for identifiers sent in a JSON body.
BodyId = Annotated[str, Field(pattern=ID_PATTERN, max_length=128), AfterValidator(_reject_parent_refs)]


def safe_child(base: Path, name: str) -> Path:
    """Return ``base / name`` after proving it stays inside ``base``.

    Raises HTTP 400 when ``name`` would resolve outside ``base``.
    """
    base_resolved = base.resolve()
    candidate = (base / name).resolve()
    if candidate != base_resolved and base_resolved not in candidate.parents:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid identifier")
    return candidate


def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
    """Allow the request only when it carries the configured ``X-API-Key``.

    When no key is configured the protected endpoints are disabled, so a
    fresh deployment never exposes unauthenticated writes.
    """
    expected = get_settings().api_key
    if not expected:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="This endpoint is disabled. Set VOYAGE_API_KEY on the server to enable it.",
        )
    if not x_api_key or not hmac.compare_digest(x_api_key, expected):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Missing or invalid X-API-Key")


class UnsafeArchiveError(ValueError):
    """Raised when a zip archive breaks one of the extraction limits."""


def safe_extract_zip(
    archive: Path,
    dest: Path,
    max_members: int,
    max_total_bytes: int,
) -> list[Path]:
    """Extract ``archive`` into ``dest`` and return the extracted file paths.

    Refuses archives with too many members, a total uncompressed size over
    the limit, or any member whose path would land outside ``dest``.
    Nothing is written unless every check passes.
    """
    dest.mkdir(parents=True, exist_ok=True)
    dest_resolved = dest.resolve()
    with zipfile.ZipFile(archive, "r") as zf:
        members = zf.infolist()
        if len(members) > max_members:
            raise UnsafeArchiveError(f"Archive has {len(members)} entries; the limit is {max_members}")
        total = sum(m.file_size for m in members)
        if total > max_total_bytes:
            raise UnsafeArchiveError(
                f"Archive expands to {total / 1e6:.0f} MB; the limit is {max_total_bytes / 1e6:.0f} MB"
            )
        for m in members:
            target = (dest / m.filename).resolve()
            if target != dest_resolved and dest_resolved not in target.parents:
                raise UnsafeArchiveError(f"Archive entry escapes the upload folder: {m.filename!r}")
        zf.extractall(dest)
    return [p for p in dest.rglob("*") if p.is_file()]


def ratio_test(knn_matches, ratio: float) -> list:
    """Lowe ratio test that tolerates k-NN results with fewer than two neighbours.

    ``cv2.DescriptorMatcher.knnMatch`` returns a single neighbour when the
    train set has only one descriptor near the query, and unpacking such a
    pair as ``for m, n in knn`` raises ValueError.
    """
    good = []
    for pair in knn_matches:
        if len(pair) < 2:
            continue
        m, n = pair[0], pair[1]
        if m.distance < ratio * n.distance:
            good.append(m)
    return good
