"""
Abstract base for all document parsers.

Every parser returns a list of (text, extra_metadata_dict) tuples.
The extra_metadata_dict is merged with the file-level ChunkMetadata later.
"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, List, Tuple


class BaseParser(ABC):
    """Parse a single file and return page/sheet–level text segments."""

    @abstractmethod
    def parse(self, file_path: Path) -> List[Tuple[str, Dict]]:
        """
        Return a list of (text, metadata_overrides) pairs.

        metadata_overrides may contain keys like:
            page_number, sheet_name, section
        These are merged into ChunkMetadata later during chunking.
        """
        ...
