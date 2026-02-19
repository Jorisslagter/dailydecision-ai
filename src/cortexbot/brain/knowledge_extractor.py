"""Knowledge Extractor -- automatische kennisextractie na elke taak.

Extraheert feiten, contacten, voorkeuren en patronen uit conversaties
via een licht LLM model. Slaat ze op in hippocampus zonder dat de
hoofd-LLM expliciet manage_memory hoeft aan te roepen.
"""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING

from loguru import logger

if TYPE_CHECKING:
    from cortexbot.brain.hippocampus import Hippocampus
    from cortexbot.brain.llm import LLMClient


def _repair_json(raw: str) -> dict | list | None:
    """Probeer afgekapte of licht ongeldige JSON te repareren.

    Veelvoorkomende problemen bij goedkope modellen met max_tokens:
    - Afgekapte string: {"items": [{"content": "bla bla
    - Ontbrekende sluitende brackets: {"items": [{"content": "x"}
    - Trailing comma: [{"a": 1},]
    """
    # Verwijder trailing comma's voor ] of }
    cleaned = re.sub(r",\s*([}\]])", r"\1", raw)

    # Probeer direct
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # Probeer sluitende brackets toe te voegen
    # Tel open/close brackets
    for closing in (']}', '"}]}', '"}]}'  , '"]}'  ):
        try:
            return json.loads(cleaned + closing)
        except json.JSONDecodeError:
            continue

    # Laatste poging: knip af tot laatste complete item in een array
    # Zoek het laatste volledige JSON object in een items array
    match = re.search(r'\{"items"\s*:\s*\[(.+)', cleaned, re.DOTALL)
    if match:
        array_content = match.group(1)
        # Vind alle complete JSON objecten
        objects = re.findall(r'\{[^{}]+\}', array_content)
        if objects:
            try:
                repaired = '{"items": [' + ', '.join(objects) + ']}'
                return json.loads(repaired)
            except json.JSONDecodeError:
                pass

    return None


EXTRACT_SYSTEM = (
    "Je bent een kennisextractie-module. Je analyseert conversaties en "
    "extraheert feiten die de moeite waard zijn om te onthouden. "
    "Antwoord ALTIJD met valide JSON."
)

EXTRACT_PROMPT = """Analyseer deze interactie en extraheer ALLE waardevolle kennis die onthouden moet worden.

TAAK: {task_description}
ANTWOORD: {response_preview}
TOOL OUTPUT (samenvatting): {tool_summary}

Extraheer kennis in deze categorieen:
- contact: namen, emails, rollen, relaties (bijv. "Yvonne Hamelink is accountant bij YCM")
- preference: voorkeuren en instructies van de gebruiker (bijv. "wil niet steeds om bevestiging gevraagd worden")
- fact: zakelijke/technische feiten (bijv. "5 email accounts: x, y, z")
- tool_pattern: hoe tools werken of fouten die optraden (bijv. "gog_exec gebruikt subcommands, geen --flags")
- project: project-gerelateerde info (bijv. "Nestr workspace ID is ChN6Pp8ZTfA9npx46")

Regels:
- Extraheer ALLEEN concrete, herbruikbare feiten. Geen vage observaties.
- Sla NIETS op dat al in de "BESTAANDE KENNIS" staat.
- Elk item moet op zichzelf leesbaar zijn (zonder context van dit gesprek).
- Importance: 0.6 (standaard feit), 0.7 (zakelijk relevant), 0.8 (persoonlijke voorkeur/instructie), 0.9 (kritiek contact/credential).
- Als er niets nieuws te leren valt, retourneer een lege array.

BESTAANDE KENNIS (niet herhalen):
{existing_knowledge}

Antwoord met ALLEEN deze JSON, niets anders:
{{"items": [{{"content": "het feit", "category": "contact|preference|fact|tool_pattern|project", "importance": 0.7}}]}}"""


class KnowledgeExtractor:
    """Extraheert en slaat kennis op na elke taak."""

    def __init__(
        self,
        hippocampus: Hippocampus,
        llm: LLMClient,
        model: str,
    ) -> None:
        self._hippocampus = hippocampus
        self._llm = llm
        self._model = model

    async def extract(
        self,
        task_description: str,
        response: str,
        tool_outputs: list[str] | None = None,
    ) -> int:
        """Extraheer kennis uit een taak en sla op in long-term memory.

        Returns het aantal opgeslagen items.
        """
        if not task_description or not response:
            return 0

        # Skip triviale interacties
        if len(task_description) < 10 and len(response) < 50:
            return 0

        # Bouw tool summary (compact)
        tool_summary = "geen"
        if tool_outputs:
            # Neem eerste 500 chars van elke output, max 5 outputs
            parts = []
            for out in tool_outputs[:5]:
                if out and len(out) > 20:
                    parts.append(out[:500])
            if parts:
                tool_summary = "\n---\n".join(parts)

        # Haal bestaande kennis op voor deduplicatie
        existing = await self._get_existing_knowledge(task_description)

        prompt = EXTRACT_PROMPT.format(
            task_description=task_description[:300],
            response_preview=response[:500],
            tool_summary=tool_summary[:2000],
            existing_knowledge=existing,
        )

        try:
            llm_response = await self._llm.chat(
                messages=[
                    {"role": "system", "content": EXTRACT_SYSTEM},
                    {"role": "user", "content": prompt},
                ],
                model=self._model,
                temperature=0.2,
                max_tokens=1024,
                caller="knowledge_extractor",
            )

            raw = llm_response.content.strip()
            if not raw:
                return 0

            # Strip markdown code fences
            if raw.startswith("```"):
                raw = raw.split("\n", 1)[-1].rsplit("```", 1)[0].strip()

            # Reasoning modellen sturen preamble tekst voor de JSON — extraheer JSON-block
            json_start = raw.find("{")
            if json_start > 0:
                raw = raw[json_start:]

            try:
                data = json.loads(raw)
            except json.JSONDecodeError:
                # Probeer JSON te repareren (afgekapt door max_tokens, etc.)
                data = _repair_json(raw)
                if data is None:
                    logger.warning("Knowledge extractie: JSON niet te repareren: {}", raw[:120])
                    return 0
                logger.debug("Knowledge extractie: JSON gerepareerd")
            # LLM kan een bare array retourneren i.p.v. {"items": [...]}
            if isinstance(data, list):
                items = data
            else:
                items = data.get("items", [])

            if not items:
                return 0

            stored = 0
            for item in items[:10]:  # Max 10 items per taak
                content = item.get("content", "").strip()
                category = item.get("category", "fact")
                importance = min(0.9, max(0.5, float(item.get("importance", 0.6))))

                if not content or len(content) < 5:
                    continue

                # Check of dit niet al bestaat (semantic dedup via hippocampus)
                existing_memories = await self._hippocampus.recall(content, limit=3)
                if any(self._is_duplicate(content, m.content) for m in existing_memories):
                    logger.debug("Knowledge dedup: '{}' al bekend", content[:60])
                    continue

                await self._hippocampus.store_long_term(
                    content=content,
                    importance=importance,
                    metadata={"category": category, "source": "auto_extract"},
                )
                stored += 1
                logger.info(
                    "Knowledge extracted: [{}] {} (imp={:.1f})",
                    category, content[:80], importance,
                )

            return stored

        except (KeyError, TypeError, ValueError) as e:
            logger.warning("Knowledge extractie parse fout: {}", e)
            return 0
        except Exception as e:
            logger.error("Knowledge extractie fout: {}", e)
            return 0

    def _is_duplicate(self, new: str, existing: str) -> bool:
        """Simpele overlap-check: als 60%+ van de woorden overlapt, is het een duplicaat."""
        new_words = set(new.lower().split())
        existing_words = set(existing.lower().split())
        if not new_words or not existing_words:
            return False
        overlap = len(new_words & existing_words)
        smaller = min(len(new_words), len(existing_words))
        return overlap / smaller > 0.6 if smaller > 0 else False

    async def _get_existing_knowledge(self, task_description: str) -> str:
        """Haal relevante bestaande kennis op voor deduplicatie."""
        memories = await self._hippocampus.recall(task_description, limit=5)
        if not memories:
            return "(geen bestaande kennis)"
        lines = []
        for m in memories:
            lines.append(f"- {m.content[:200]}")
        return "\n".join(lines)
