"""
Recursive folder scanner.

Walks SOURCE_FOLDER, collects every file whose extension is in
SUPPORTED_EXTENSIONS, and returns Path objects.
"""

from pathlib import Path
from typing import List

from app.config import SOURCE_FOLDER, SUPPORTED_EXTENSIONS
from app.logger import logger


def scan_folder(root: str = SOURCE_FOLDER) -> List[Path]:
    """Return all supported files under *root* (recursive)."""

    root_path = Path(root)
    if not root_path.exists():
        logger.warning(f"Source folder does not exist: {root_path}")
        return []

    files: List[Path] = []
    for p in root_path.rglob("*"):
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS:
            files.append(p)

    logger.info(f"Scanner found {len(files)} file(s) under {root_path}")
    for f in files:
        logger.debug(f"  → {f.name}")
    return files
