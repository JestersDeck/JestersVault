"""What a game plugin has to provide. Adding Pokémon / Yu-Gi-Oh / Lorcana later means writing
one adapter (where card data comes from + how its cards are laid out), not touching the
vision engine, the server, or the apps."""
from dataclasses import dataclass, field
from typing import Iterable, Iterator, Protocol


@dataclass(frozen=True)
class FinishSpec:
    """One finish a game's cards can have. Games differ a lot here, so it is data, not code.
    foil_regions says WHERE the foil effect appears on the card face, which is what lets the
    finish check (and the learning step) reason about it: e.g. Pokemon 'holo' = foil only in the
    art window, 'reverse_holo' = foil everywhere except the art window, MTG 'foil' = everywhere.
    Names refer to entries in the game's regions; "*" = whole card; a leading "!" = everything but."""
    id: str
    label: str
    foil_regions: tuple[str, ...] = ()
    note: str = ""
    printed_mark: str = ""   # "star" / "dot" if the card itself prints which finish it is (see vision/mark.py)


@dataclass(frozen=True)
class GameProfile:
    id: str
    name: str
    # Normalised box (x0, y0, x1, y1) of the artwork on the card face. The art is the most
    # distinctive and the most photo-robust part of a card, so recognition leans on it.
    art_box: tuple[float, float, float, float]
    # Finishes the game can have (a printing lists the subset that exists for it).
    finishes: tuple[str, ...] = ("nonfoil", "foil")
    finish_specs: tuple[FinishSpec, ...] = ()
    text_parser: str = "mtg"   # which printed-text parser reads this game's number/set code (see vision/ocr.py)
    conditions: tuple[str, ...] = ("NM", "LP", "MP", "HP", "DMG")
    card_aspect: float = 63 / 88  # width / height
    # Regions for the second, independent signal (printed text). Normalised (x0, y0, x1, y1).
    title_box: tuple[float, float, float, float] | None = None
    footer_box: tuple[float, float, float, float] | None = None   # collector number / set code / copyright
    symbol_band: tuple[float, float, float, float] | None = None  # search band for the set symbol
    finish_mark_box: tuple[float, float, float, float] | None = None  # line holding the printed finish mark


class GameAdapter(Protocol):
    profile: GameProfile

    def iter_printings(self, query: str | None = None) -> Iterator[dict]:
        """Yield normalised printing dicts (see games.mtg.normalize for the shape)."""
        ...

    def iter_set_info(self) -> Iterator[dict]:
        """Optional: yield {'set_code', 'printed_size', 'card_count'} so printed "219/350" can be checked."""
        ...
