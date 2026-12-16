"""Rule-based extraction of furniture requirements from a search query.

Maps free text onto the same controlled vocabulary the vision model writes into
Neo4j (app/vision.py), so "olive couch" becomes category=sofa, colour=green.
"""

import re

# Order matters: specific phrases first. Matched text is removed so that the
# generic "chair"/"table" rules do not also fire for "dining chair".
CATEGORY_RULES = [
    (r"\bdining chairs?\b", {"dining chair"}),
    (r"\b(?:arm ?chairs?|accent chairs?|lounge chairs?)\b", {"armchair"}),
    (r"\bdining tables?\b", {"dining table"}),
    (r"\b(?:coffee|centre|center|tea) tables?\b", {"coffee table"}),
    (r"\b(?:side|end) tables?\b", {"side table"}),
    (r"\bconsole tables?\b", {"console table"}),
    (r"\btv (?:units?|stands?|cabinets?)\b", {"tv unit"}),
    (r"\b(?:sofas?|couch(?:es)?|sectionals?|loveseats?|settees?)\b", {"sofa"}),
    (r"\b(?:office |study )?chairs?\b", {"chair", "armchair", "dining chair"}),
    (r"\b(?:tables?)\b", {"coffee table", "side table", "dining table", "console table", "desk"}),
    (r"\b(?:desks?)\b", {"desk"}),
    (r"\b(?:beds?)\b", {"bed"}),
    (r"\b(?:cabinets?|sideboards?)\b", {"cabinet"}),
    (r"\b(?:shelf|shelves|bookcases?|bookshelf|bookshelves)\b", {"shelf"}),
    (r"\b(?:ottomans?|poufs?|footstools?)\b", {"ottoman"}),
    (r"\bstools?\b", {"stool"}),
    (r"\bbenches\b|\bbench\b", {"bench"}),
    (r"\b(?:lamps?|chandeliers?)\b", {"lamp"}),
    (r"\b(?:rugs?|carpets?)\b", {"rug"}),
    (r"\bcurtains?\b", {"curtain"}),
    (r"\bmirrors?\b", {"mirror"}),
    (r"\bwardrobes?\b", {"wardrobe"}),
    (r"\b(?:nightstands?|bedside tables?)\b", {"nightstand"}),
    (r"\b(?:dressers?|chests? of drawers)\b", {"dresser"}),
]

COLOUR_WORDS = {
    "green": ["green", "olive", "sage", "emerald", "mint", "moss", "forest"],
    "blue": ["blue", "cobalt", "azure", "sky"],
    "navy": ["navy"],
    "teal": ["teal", "turquoise", "aqua"],
    "grey": ["grey", "gray"],
    "charcoal": ["charcoal"],
    "cream": ["cream", "ivory", "off-white", "offwhite"],
    "beige": ["beige", "sand", "taupe", "khaki"],
    "tan": ["tan", "camel", "caramel"],
    "brown": ["brown", "chocolate", "walnut", "coffee-colou?red"],
    "white": ["white"],
    "black": ["black"],
    "red": ["red", "burgundy", "maroon", "wine"],
    "orange": ["orange", "rust", "terracotta"],
    "yellow": ["yellow", "mustard"],
    "purple": ["purple", "violet", "lavender", "plum"],
    "pink": ["pink", "blush", "rose"],
    "gold": ["gold", "golden", "brass"],
    "silver": ["silver"],
}
STYLE_WORDS = {
    "modern": ["modern"], "minimalist": ["minimalist", "minimal"], "japandi": ["japandi"],
    "scandinavian": ["scandinavian", "scandi", "nordic"], "mid-century": ["mid-century", "midcentury", "mid century"],
    "contemporary": ["contemporary"], "luxury": ["luxury", "luxurious", "premium"], "italian": ["italian"],
    "classic": ["classic", "classical"], "industrial": ["industrial"], "bohemian": ["bohemian", "boho"],
    "traditional": ["traditional"], "rustic": ["rustic"],
}
MATERIAL_WORDS = {
    "velvet": ["velvet"], "leather": ["leather"], "boucle": ["boucle", "bouclé"], "fabric": ["fabric", "linen", "upholstered"],
    "wood": ["wood", "wooden"], "metal": ["metal", "steel", "iron"], "glass": ["glass"],
    "marble": ["marble"], "stone": ["stone"], "rattan": ["rattan", "wicker", "cane"],
}
ROOM_WORDS = {
    "living room": ["living room", "lounge", "sitting room"], "bedroom": ["bedroom"],
    "dining room": ["dining room"], "office": ["office", "study room", "home office"],
    "kitchen": ["kitchen"], "bathroom": ["bathroom"],
}
# A "modern" request also accepts these near-synonyms from the vision model.
STYLE_EQUIVALENTS = {"modern": {"modern", "contemporary", "minimalist", "japandi", "scandinavian"}}


def _find(words: dict[str, list[str]], text: str) -> list[str]:
    return [name for name, variants in words.items()
            if any(re.search(rf"\b{v}\b", text) for v in variants)]


def extract(query: str) -> dict:
    text = query.lower()
    categories: set[str] = set()
    remaining = text
    for pattern, group in CATEGORY_RULES:
        if re.search(pattern, remaining):
            categories |= group
            remaining = re.sub(pattern, " ", remaining)
    return {
        "categories": sorted(categories),
        "colours": _find(COLOUR_WORDS, text),
        "styles": _find(STYLE_WORDS, text),
        "materials": _find(MATERIAL_WORDS, text),
        "room_type": next(iter(_find(ROOM_WORDS, text)), None),
    }
