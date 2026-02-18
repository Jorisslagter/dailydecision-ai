"""Tekst-patronen voor short-reply detectie en referentieherkenning."""

import re

# Patronen die wijzen op een referentieel kort antwoord
SHORT_REPLY_PATTERNS = re.compile(
    r"^(?:ja|nee|ok(?:e|ay)?|(?:ja )?doe (?:maar|het)|voeg (?:toe|maar toe)|"
    r"plan (?:het|maar)|stuur (?:maar|het)|prima|goed|klopt|exact|precies|"
    r"dat (?:is|klopt|bedoel ik)|dit|het|nee[, ].*|ja (?:dat|die|dit|graag|is goed)|"
    r"yes|no|sure|do it|go ahead|sounds good|perfect|correct)$",
    re.IGNORECASE,
)

SHORT_REPLY_MAX_LEN = 80

# Patronen voor keuze-antwoorden (woorden die verwijzen naar een eerder menu)
CHOICE_REPLY_PATTERN = re.compile(
    r"^(?:(?:optie\s*)?\d|verhoog\w*|uitzett\w*|eenmalig\w*|stop\w*|"
    r"annule\w*|bewaar\w*|verwijder\w*|blokkeer\w*|"
    r"de (?:eerste|tweede|derde|laatste)|nummer \d)\.?!?$",
    re.IGNORECASE,
)

# Verwijswoorden die duiden op referentie naar eerder bericht/context
# Gericht op commando-achtige zinnen met deiktische referenties, niet op relatieve bijzinnen
REFERENCE_WORDS = re.compile(
    r"(?:^|\s)(?:deze afzender|die afzender|dat bericht|dit bericht|"
    r"hierboven|bovenstaande|vorige bericht|die persoon|die groep|"
    r"blokkeer (?:hem|haar|ze|dit|dat|die)|"
    r"van (?:deze|die|dat) (?:afzender|persoon|groep|bericht))\b",
    re.IGNORECASE,
)


def is_short_reply(text: str) -> bool:
    """Detecteer of een bericht een kort referentieel antwoord is."""
    stripped = text.strip()
    if not stripped or len(stripped) > SHORT_REPLY_MAX_LEN:
        return False
    cleaned = stripped.rstrip(".!?,;: \t")
    return bool(
        SHORT_REPLY_PATTERNS.match(cleaned)
        or CHOICE_REPLY_PATTERN.match(cleaned)
        or (len(stripped) < 60 and REFERENCE_WORDS.search(stripped))
    )
