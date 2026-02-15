"""Persistent attachment workspace.

Slaat attachments op naar disk zodat ze herbruikbaar zijn
voor tools (read_file, shell_exec) en latere berichten.
"""

from __future__ import annotations

import base64
import re
import time
from pathlib import Path

from loguru import logger

from cortexbot.models.types import Attachment

# Alleen veilige karakters in de originele filename-suffix
_SAFE_FILENAME_RE = re.compile(r"[^a-zA-Z0-9._-]")
_MAX_FILE_SIZE = 50 * 1024 * 1024  # 50 MB hard limit


class AttachmentManager:
    """Beheert opslag en cleanup van attachment bestanden."""

    def __init__(self, base_dir: Path) -> None:
        self._base_dir = base_dir

    async def save(self, attachment: Attachment, session_id: str) -> str:
        """Decodeer base64 data en schrijf naar disk.

        Bestandsnaam: {attachment.id}_{sanitized_filename}
        Pad: {base_dir}/{session_id}/{bestandsnaam}

        Returns het relatieve pad vanaf workspace root (data/attachments/...).
        Geeft base64 data vrij tenzij het een afbeelding is (nodig voor Vision).
        """
        if not attachment.data:
            return ""

        try:
            raw = base64.b64decode(attachment.data)
        except Exception as e:
            logger.warning("Base64 decode mislukt voor {}: {}", attachment.id, e)
            return ""

        if len(raw) > _MAX_FILE_SIZE:
            logger.warning(
                "Attachment {} te groot: {} bytes (max {})",
                attachment.id, len(raw), _MAX_FILE_SIZE,
            )
            return ""

        # Veilige bestandsnaam: UUID prefix + gesanitiseerde originele naam
        safe_name = _SAFE_FILENAME_RE.sub("_", attachment.filename) if attachment.filename else "file"
        safe_name = safe_name[:100]  # Beperk lengte
        filename = f"{attachment.id}_{safe_name}"

        session_dir = self._base_dir / session_id
        session_dir.mkdir(parents=True, exist_ok=True)

        file_path = session_dir / filename
        file_path.write_bytes(raw)

        is_image = attachment.content_type.startswith("image/") if attachment.content_type else False

        # Tekst extractie voor ondersteunde document-formaten
        if not is_image:
            from cortexbot.brain.extractors import extract_text

            extracted = extract_text(file_path, attachment.content_type)
            if extracted:
                attachment.extracted_text = extracted
                logger.info(
                    "Tekst geëxtraheerd uit {}: {} tekens",
                    attachment.filename or attachment.id,
                    len(extracted),
                )

        # Relatief pad voor tools
        rel_path = str(file_path.relative_to(self._base_dir.parent.parent))
        attachment.file_path = rel_path

        # Geef base64 data vrij tenzij het een image is (nodig voor Vision)
        if not is_image:
            attachment.data = ""

        logger.info(
            "Attachment opgeslagen: {} -> {} ({} bytes)",
            attachment.id, rel_path, len(raw),
        )
        return rel_path

    async def cleanup_session(self, session_id: str) -> int:
        """Verwijder alle bestanden van een sessie. Returns aantal verwijderde bestanden."""
        session_dir = self._base_dir / session_id
        if not session_dir.exists():
            return 0

        count = 0
        for f in session_dir.iterdir():
            if f.is_file():
                f.unlink()
                count += 1
        # Verwijder lege directory
        try:
            session_dir.rmdir()
        except OSError:
            pass

        if count > 0:
            logger.info("Attachment cleanup sessie {}: {} bestanden verwijderd", session_id, count)
        return count

    async def cleanup_old(self, max_age_days: int = 7) -> int:
        """Verwijder bestanden ouder dan max_age_days. Returns aantal verwijderde bestanden."""
        if not self._base_dir.exists():
            return 0

        cutoff = time.time() - (max_age_days * 86400)
        count = 0

        for session_dir in self._base_dir.iterdir():
            if not session_dir.is_dir():
                continue

            # Check mtime van de directory zelf
            try:
                if session_dir.stat().st_mtime > cutoff:
                    continue
            except OSError:
                continue

            # Verwijder alle bestanden in de sessie-directory
            for f in session_dir.iterdir():
                if f.is_file():
                    try:
                        f.unlink()
                        count += 1
                    except OSError:
                        pass
            # Probeer directory te verwijderen
            try:
                session_dir.rmdir()
            except OSError:
                pass

        if count > 0:
            logger.info("Attachment cleanup: {} oude bestanden verwijderd (>{} dagen)", count, max_age_days)
        return count
