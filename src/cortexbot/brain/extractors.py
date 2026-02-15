"""Tekst extractie uit document-bijlagen.

Ondersteunt .docx, .pdf en .xlsx. Faalveilig: bij ontbrekende
dependencies of parse-fouten wordt een lege string teruggegeven.
"""

from __future__ import annotations

from pathlib import Path

from loguru import logger

# Maximale bestandsgrootte voor extractie (10 MB)
_MAX_EXTRACT_SIZE = 10 * 1024 * 1024
# Maximale output lengte (100K tekens)
_MAX_TEXT_LENGTH = 100_000

# Content-type mapping naar extractie-functie
_EXTRACTABLE_TYPES: dict[str, str] = {
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": "docx",
    "application/pdf": "pdf",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": "xlsx",
    "audio/ogg": "audio",
    "audio/mpeg": "audio",
    "audio/mp4": "audio",
    "audio/wav": "audio",
    "audio/webm": "audio",
    "audio/x-wav": "audio",
    "audio/flac": "audio",
    "video/mp4": "audio",  # video's bevatten ook audio
}

# Extensie fallback
_EXTENSION_MAP: dict[str, str] = {
    ".docx": "docx",
    ".pdf": "pdf",
    ".xlsx": "xlsx",
    ".ogg": "audio",
    ".mp3": "audio",
    ".m4a": "audio",
    ".wav": "audio",
    ".webm": "audio",
    ".flac": "audio",
    ".mp4": "audio",
}


def extract_text(file_path: Path, content_type: str | None = None) -> str:
    """Extraheer platte tekst uit een document.

    Returns lege string bij fouten of niet-ondersteunde formaten.
    """
    # Bepaal formaat
    fmt = None
    if content_type:
        fmt = _EXTRACTABLE_TYPES.get(content_type)
    if not fmt:
        fmt = _EXTENSION_MAP.get(file_path.suffix.lower())
    if not fmt:
        return ""

    # Bestandsgrootte check
    try:
        size = file_path.stat().st_size
    except OSError:
        return ""

    if size > _MAX_EXTRACT_SIZE:
        logger.warning(
            "Extractie overgeslagen voor {} ({:.1f}MB > {:.1f}MB limiet)",
            file_path.name,
            size / 1024 / 1024,
            _MAX_EXTRACT_SIZE / 1024 / 1024,
        )
        return ""

    try:
        if fmt == "docx":
            text = _extract_docx(file_path)
        elif fmt == "pdf":
            text = _extract_pdf(file_path)
        elif fmt == "xlsx":
            text = _extract_xlsx(file_path)
        elif fmt == "audio":
            text = _transcribe_audio(file_path)
        else:
            return ""
    except ImportError as e:
        logger.debug("Extractie dependency niet beschikbaar voor {}: {}", fmt, e)
        return ""
    except Exception as e:
        logger.warning("Extractie mislukt voor {} ({}): {}", file_path.name, fmt, e)
        return ""

    # Trunceer tot maximale lengte
    if len(text) > _MAX_TEXT_LENGTH:
        text = text[:_MAX_TEXT_LENGTH] + "\n\n[... tekst afgekapt na 100K tekens]"

    return text


def _extract_docx(file_path: Path) -> str:
    from docx import Document

    doc = Document(str(file_path))
    paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
    return "\n\n".join(paragraphs)


def _extract_pdf(file_path: Path) -> str:
    import pdfplumber

    parts: list[str] = []
    with pdfplumber.open(file_path) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if text:
                parts.append(text)
    return "\n\n".join(parts)


def _transcribe_audio(file_path: Path) -> str:
    """Transcribeer audio naar tekst via OpenAI Whisper CLI.

    Vereist: whisper (pip install openai-whisper) of ffmpeg.
    Probeert eerst whisper CLI, dan ffmpeg-gebaseerde alternatieven.
    """
    import shutil
    import subprocess

    whisper_bin = shutil.which("whisper")
    if not whisper_bin:
        logger.debug("Whisper niet gevonden, audio transcriptie niet beschikbaar")
        return ""

    try:
        result = subprocess.run(
            [
                whisper_bin,
                str(file_path),
                "--model", "base",
                "--output_format", "txt",
                "--output_dir", str(file_path.parent),
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )

        # Whisper schrijft een .txt bestand naast het audiobestand
        txt_path = file_path.with_suffix(".txt")
        if txt_path.exists():
            text = txt_path.read_text(encoding="utf-8").strip()
            txt_path.unlink()  # Cleanup
            if text:
                logger.info(
                    "Audio getranscribeerd: {} -> {} tekens",
                    file_path.name, len(text),
                )
                return f"[Transcriptie van spraakbericht]\n{text}"

        # Fallback: check stdout
        if result.stdout and result.stdout.strip():
            return f"[Transcriptie van spraakbericht]\n{result.stdout.strip()}"

        logger.warning("Whisper gaf geen output voor {}", file_path.name)
        return ""

    except subprocess.TimeoutExpired:
        logger.warning("Whisper timeout voor {}", file_path.name)
        return ""
    except Exception as e:
        logger.warning("Audio transcriptie mislukt voor {}: {}", file_path.name, e)
        return ""


def _extract_xlsx(file_path: Path) -> str:
    from openpyxl import load_workbook

    wb = load_workbook(str(file_path), read_only=True, data_only=True)
    parts: list[str] = []
    for sheet in wb.worksheets:
        rows: list[str] = []
        for row in sheet.iter_rows(values_only=True):
            cells = [str(c) if c is not None else "" for c in row]
            if any(cells):
                rows.append("\t".join(cells))
        if rows:
            header = f"[Sheet: {sheet.title}]"
            parts.append(f"{header}\n{chr(10).join(rows)}")
    wb.close()
    return "\n\n".join(parts)
