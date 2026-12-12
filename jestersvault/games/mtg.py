"""Magic: The Gathering via Scryfall (free public API + bulk data, built for this use)."""
import json
import time
from typing import Iterator

import httpx

from .base import FinishSpec, GameProfile

PROFILE = GameProfile(
    id="mtg",
    name="Magic: The Gathering",
    art_box=(0.078, 0.115, 0.922, 0.553),
    finishes=("nonfoil", "foil", "etched"),
    finish_specs=(
        FinishSpec("nonfoil", "Non-foil", printed_mark="dot"),
        FinishSpec("foil", "Foil", ("*",), "rainbow sheen over the whole card face", printed_mark="star"),
        FinishSpec("etched", "Etched foil", ("*",), "textured metallic foil; no rainbow, a flat sheen"),
    ),
    title_box=(0.04, 0.03, 0.80, 0.085),
    footer_box=(0.03, 0.91, 0.98, 0.99),
    # Right end of the type line. Its height differs by frame era, so this is a search band
    # (matched by template), not an exact box. Alpha/Beta-era cards have no symbol at all.
    symbol_band=(0.78, 0.525, 0.95, 0.625),
    # "ECC • EN" on non-foils, "ECC ★ EN" on foils
    finish_mark_box=(0.03, 0.915, 0.45, 0.995),
)

API = "https://api.scryfall.com"
# Scryfall requires a descriptive User-Agent and Accept header, and asks for <=10 req/s.
HEADERS = {"User-Agent": "JestersVault/0.1 (prototype)", "Accept": "application/json;q=0.9,*/*;q=0.8"}


def normalize(card: dict) -> dict | None:
    """Scryfall card object -> the generic printing dict used everywhere else."""
    faces = card.get("card_faces") or []
    imgs = card.get("image_uris") or (faces[0].get("image_uris") if faces else None) or {}
    url = imgs.get("normal")
    if not url:
        return None
    oracle = card.get("oracle_id") or (faces[0].get("oracle_id") if faces else None)
    return {
        "external_id": card["id"],
        "card_key": oracle,
        "name": card["name"],
        "set_code": card.get("set"),
        "set_name": card.get("set_name"),
        "collector_number": card.get("collector_number"),
        "lang": card.get("lang", "en"),
        "rarity": card.get("rarity"),
        "finishes": card.get("finishes") or ["nonfoil"],
        "image_url": url,
        "prices": card.get("prices") or {},
        "data": {
            "layout": card.get("layout"),
            "type_line": card.get("type_line"),
            "mana_cost": card.get("mana_cost"),
            "frame": card.get("frame"),
            "border_color": card.get("border_color"),
            "released_at": card.get("released_at"),
            "promo_types": card.get("promo_types"),
            "full_art": card.get("full_art"),
            "tcgplayer_id": card.get("tcgplayer_id"),
            "cardmarket_id": card.get("cardmarket_id"),
        },
    }


class MTG:
    profile = PROFILE

    def iter_printings(self, query: str | None = None) -> Iterator[dict]:
        """query=None streams Scryfall's full 'default_cards' bulk file (every printing,
        one per card, a few hundred MB). Otherwise runs a Scryfall search, e.g. 'set:m21'."""
        if query is None:
            yield from self._bulk()
        else:
            yield from self._search(query)

    def iter_set_info(self) -> Iterator[dict]:
        with httpx.Client(headers=HEADERS, timeout=60) as c:
            for st in c.get(f"{API}/sets").json()["data"]:
                yield {"set_code": st["code"], "printed_size": st.get("printed_size"),
                       "card_count": st.get("card_count")}

    def _search(self, query: str) -> Iterator[dict]:
        url = f"{API}/cards/search"
        params = {"q": query, "unique": "prints", "order": "set"}
        with httpx.Client(headers=HEADERS, timeout=30) as c:
            while url:
                r = c.get(url, params=params)
                if r.status_code == 404:  # Scryfall's "no results"
                    return
                r.raise_for_status()
                page = r.json()
                for card in page["data"]:
                    p = normalize(card)
                    if p:
                        yield p
                url, params = page.get("next_page"), None
                time.sleep(0.1)

    def _bulk(self) -> Iterator[dict]:
        with httpx.Client(headers=HEADERS, timeout=None, follow_redirects=True) as c:
            meta = c.get(f"{API}/bulk-data/default-cards").json()
            data = json.loads(c.get(meta["download_uri"]).content)
        for card in data:
            p = normalize(card)
            if p:
                yield p
