from .base import FinishSpec, GameAdapter, GameProfile
from .mtg import MTG

# Register new games here. Everything else discovers them through this table.
ADAPTERS: dict[str, GameAdapter] = {"mtg": MTG()}


def get_adapter(game_id: str) -> GameAdapter:
    try:
        return ADAPTERS[game_id]
    except KeyError:
        raise ValueError(f"Unknown game {game_id!r}. Known: {sorted(ADAPTERS)}")


def get_profile(game_id: str) -> GameProfile:
    return get_adapter(game_id).profile
