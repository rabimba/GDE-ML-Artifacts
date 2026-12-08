"""Menu loading, schema validation, and embedding text formatting."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from barista_stack.config import PROJECT_ROOT

DEFAULT_MENU_PATH = PROJECT_ROOT / "menu.json"


class MenuItem(BaseModel):
    """Schema for a single coffee shop menu item."""

    id: str
    name: str
    category: str
    temperature: str
    description: str
    price: float
    tags: list[str] = Field(default_factory=list)
    allergens: list[str] = Field(default_factory=list)


def _resolve_menu_path(filename: str | Path) -> Path:
    """Resolve menu path directly or relative to PROJECT_ROOT if relative and missing in CWD."""
    path = Path(filename)
    if not path.is_absolute() and not path.exists():
        candidate = PROJECT_ROOT / path
        if candidate.exists():
            return candidate
    return path


def load_json(filename: str | Path = DEFAULT_MENU_PATH) -> list[dict[str, Any]]:
    """Load the menu JSON file as a list of item dictionaries."""
    path = _resolve_menu_path(filename)
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON list in {path}, got {type(data).__name__}")
    return data


def load_menu_items(filename: str | Path = DEFAULT_MENU_PATH) -> list[MenuItem]:
    """Load and validate menu items from JSON into MenuItem models."""
    raw_items = load_json(filename)
    return [MenuItem.model_validate(item) for item in raw_items]


def format_item_for_embedding(item: dict[str, Any] | MenuItem) -> str:
    """Format a menu item into rich searchable text for vector embedding."""
    data = item.model_dump() if isinstance(item, MenuItem) else dict(item)
    name = str(data.get("name", ""))
    category = str(data.get("category", ""))
    temperature = str(data.get("temperature", ""))
    description = str(data.get("description", ""))
    price = float(data.get("price", 0.0))
    tags = [str(t) for t in data.get("tags", [])]
    allergens = [str(a) for a in data.get("allergens", [])]

    allergens_lower = {a.strip().lower() for a in allergens}
    tags_lower = {t.strip().lower() for t in tags}

    temp_phrase = "hot and warm" if temperature.lower() == "hot" else temperature
    parts = [
        f"{name} ({category}, served {temp_phrase}, ${price:.2f}).",
        description,
    ]
    if tags:
        parts.append(f"Profile: {', '.join(tags)}.")
    if allergens:
        parts.append(f"Contains allergens: {', '.join(allergens)}.")
    else:
        parts.append("Allergen-free.")
    if "dairy" not in allergens_lower and "dairy-free" in tags_lower:
        parts.append("dairy-free lactose-free.")
    return " ".join(parts)
