"""Canonical Pydantic v2 schema for Hinglish textile WhatsApp extraction."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

CanonicalUnit = Literal["meters", "kg", "pieces", "rolls", "thaan"]
UrgencyLevel = Literal["urgent", "standard"]
MessageIntent = Literal["order", "price_check", "stock_check", "other"]

UNIT_ALIASES: dict[str, CanonicalUnit] = {
    "m": "meters",
    "mtr": "meters",
    "mtrs": "meters",
    "meter": "meters",
    "meters": "meters",
    "kg": "kg",
    "kgs": "kg",
    "kilo": "kg",
    "kilos": "kg",
    "pc": "pieces",
    "pcs": "pieces",
    "piece": "pieces",
    "pieces": "pieces",
    "roll": "rolls",
    "rolls": "rolls",
    "than": "thaan",
    "thaan": "thaan",
    "thaans": "thaan",
}

_SHORTHAND_QTY_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*k\s*$", re.IGNORECASE)

DEFAULT_SCHEMA_PATH = Path(__file__).resolve().parent.parent / "data" / "schema.json"


class TextileExtraction(BaseModel):
    """Strict 6-key schema for extracted textile distributor WhatsApp messages."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    item: str | None = Field(
        default=None,
        description="Lowercase normalized textile/fabric name, or null if omitted.",
    )
    quantity: int | float | None = Field(
        default=None,
        description="Numeric quantity without units (e.g., 1.5k -> 1500), or null if omitted.",
    )
    unit: CanonicalUnit | None = Field(
        default=None,
        description="Canonical unit ('meters', 'kg', 'pieces', 'rolls', 'thaan'), or null.",
    )
    color: str | None = Field(
        default=None,
        description="Lowercase color name, or null if omitted.",
    )
    urgency: UrgencyLevel = Field(
        default="standard",
        description="'urgent' for immediate/same-day/next-day rush; otherwise 'standard'.",
    )
    intent: MessageIntent = Field(
        description="Message intent: 'order', 'price_check', 'stock_check', or 'other'.",
    )

    @field_validator("item", "color", mode="before")
    @classmethod
    def _normalize_optional_text(cls, value: Any) -> str | None:
        if value is None:
            return None
        text = str(value).strip().lower()
        return text if text else None

    @field_validator("quantity", mode="before")
    @classmethod
    def _normalize_quantity(cls, value: Any) -> int | float | None:
        if value is None or value == "":
            return None
        if isinstance(value, bool):
            raise ValueError("quantity cannot be a boolean")
        if isinstance(value, str):
            match = _SHORTHAND_QTY_RE.match(value)
            if match:
                scaled = float(match.group(1)) * 1000
                return int(scaled) if scaled.is_integer() else scaled
            parsed = float(value.strip())
            return int(parsed) if parsed.is_integer() else parsed
        if isinstance(value, (int, float)):
            if value <= 0:
                raise ValueError("quantity must be positive when provided")
            if isinstance(value, float) and value.is_integer():
                return int(value)
            return value
        raise ValueError(f"Unsupported quantity type: {type(value).__name__}")

    @field_validator("unit", mode="before")
    @classmethod
    def _normalize_unit(cls, value: Any) -> CanonicalUnit | None:
        if value is None or value == "":
            return None
        key = str(value).strip().lower()
        if key not in UNIT_ALIASES:
            raise ValueError(f"Unsupported unit: {value!r}")
        return UNIT_ALIASES[key]

    @model_validator(mode="after")
    def _enforce_quantity_unit_invariant(self) -> TextileExtraction:
        if self.quantity is None and self.unit is not None:
            raise ValueError("unit must be null when quantity is null")
        if self.quantity is not None and self.quantity <= 0:
            raise ValueError("quantity must be positive when provided")
        return self


def export_json_schema(output_path: Path = DEFAULT_SCHEMA_PATH) -> Path:
    """Export the canonical JSON Schema to disk."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    schema = TextileExtraction.model_json_schema()
    output_path.write_text(json.dumps(schema, indent=2) + "\n", encoding="utf-8")
    return output_path


if __name__ == "__main__":
    written_path = export_json_schema()
    print(f"Exported canonical JSON schema to {written_path}")
