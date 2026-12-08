"""Deterministic synthetic Hinglish textile WhatsApp dataset generator (seed=42)."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from schema import DEFAULT_SCHEMA_PATH, TextileExtraction, export_json_schema

SEED = 42
OUTPUT_PATH = Path(__file__).resolve().parent.parent / "data" / "raw" / "all_200.jsonl"

# Canonical items with realistic noisy surface variants
ITEMS: list[tuple[str, list[str]]] = [
    ("poly cotton", ["poly cotton", "Poly Cotton", "poly-cotton", "polycotton"]),
    ("rayon", ["rayon", "Rayon", "rayon fabric"]),
    ("viscose cambric", ["viscose cambric", "Viscose Cambric", "viscose cambrics"]),
    ("cotton poplin", ["cotton poplin", "Cotton Poplin", "poplin cotton"]),
    ("greige fabric", ["greige fabric", "Greige Fabric", "greige", "grey fabric"]),
    ("georgette", ["georgette", "Georgette", "jorjet"]),
    ("linen blend", ["linen blend", "Linen Blend", "linen-blend"]),
    ("muslin", ["muslin", "Muslin", "malmal"]),
    ("satin", ["satin", "Satin", "satin cloth"]),
    ("chanderi silk", ["chanderi silk", "Chanderi Silk", "chanderi"]),
]

COLORS: list[tuple[str, list[str]]] = [
    ("blue", ["blue", "Blue"]),
    ("navy blue", ["navy blue", "Navy Blue", "navy-blue"]),
    ("off white", ["off white", "off-white", "Off White"]),
    ("maroon", ["maroon", "Maroon", "meroon"]),
    ("black", ["black", "Black", "kala"]),
    ("ivory", ["ivory", "Ivory"]),
    ("olive green", ["olive green", "Olive Green", "olive"]),
    ("mustard", ["mustard", "Mustard", "mustard yellow"]),
    ("sky blue", ["sky blue", "Sky Blue", "sky-blue"]),
    ("crimson", ["crimson", "Crimson", "dark red"]),
]

# (raw_text, canonical_numeric_value)
QUANTITIES: list[tuple[str, int | float]] = [
    ("50", 50),
    ("100", 100),
    ("150", 150),
    ("200", 200),
    ("300", 300),
    ("500", 500),
    ("750", 750),
    ("12.5", 12.5),
    ("25.5", 25.5),
    ("1k", 1000),
    ("1.5k", 1500),
    ("2k", 2000),
    ("2.5k", 2500),
]

# (raw_unit, canonical_unit)
GENERAL_UNITS: list[tuple[str, str]] = [
    ("m", "meters"),
    ("mtr", "meters"),
    ("mtrs", "meters"),
    ("meter", "meters"),
    ("meters", "meters"),
    ("kg", "kg"),
    ("kgs", "kg"),
    ("kilo", "kg"),
    ("pc", "pieces"),
    ("pcs", "pieces"),
    ("pieces", "pieces"),
]

BULK_UNITS: list[tuple[str, str]] = [
    ("roll", "rolls"),
    ("rolls", "rolls"),
    ("than", "thaan"),
    ("thaan", "thaan"),
    ("thaans", "thaan"),
]

SALUTATIONS = ["bhai", "bhaiya", "sir", "ji", "sethji", "boss"]
NEED_WORDS = ["chahiye", "chahye", "chaiye", "lagta hai"]
RATE_ASKS = [
    "rate kya hai?",
    "rate kya chal raha hai?",
    "kitne ka padega?",
    "best rate btao",
    "quote bhejo",
    "bhav kya hai?",
]
URGENT_TIMES = ["kal tak", "kl tk", "aaj hi", "urgent", "jaldi", "asap", "turant"]
STANDARD_TIMES = ["is week", "next week", "monday tak", "aram se", ""]

CHATTER_MESSAGES: list[tuple[str, str]] = [
    ("bhai kal wala bill bhej dena whatsapp pe", "standard"),
    ("payment transfer kar diya hai check karo", "standard"),
    ("sir ji ledger statement share kar dijiye", "standard"),
    ("transport ki bilty abhi tak nahi aayi, urgent bhejo", "urgent"),
    ("good morning bhaiya, aaj shop khuli hai kya?", "standard"),
    ("kal ka sample quality bohot badhiya tha", "standard"),
    ("neft kar diya hai 45000 ka, confirm kar lo", "standard"),
    ("lr copy turant whatsapp karo gaadi nikal gayi kya", "urgent"),
    ("diwali ki hardik shubhkamnaye sethji", "standard"),
    ("pichle hafte ka balance clear karwa do pls", "standard"),
    ("bhai gst invoice mein address galat hai thik karwa do", "standard"),
    ("aaj hi payment release kar rahe hain shaam tak", "urgent"),
    ("parcel kahan tak pahuncha track karke batao", "standard"),
    ("damages wale 2 piece wapas bhej diye hain", "standard"),
    ("meeting ke liye kal office aaun kya?", "standard"),
    ("khata tally karna hai, closing balance bhejna", "standard"),
    ("jaldi se bank details bhejo rtgs karna hai", "urgent"),
    ("namaste sir, naya catalogue aaya ho toh share karo", "standard"),
    ("cheque bounce ho gaya tha, dubara deposit kar diya", "standard"),
    ("godown band hone se pehle phone kar lena", "standard"),
    ("bhai aaj delivery mat bhejna dukaan band hai", "urgent"),
    ("rate list pdf bhej dena jab free ho", "standard"),
]

FAMILY_SPECS: list[tuple[str, str, int]] = [
    ("fam_01", "train", 23),
    ("fam_02", "train", 23),
    ("fam_03", "train", 23),
    ("fam_04", "train", 23),
    ("fam_05", "train", 22),
    ("fam_06", "train", 22),
    ("fam_07", "train", 22),
    ("fam_08", "train", 22),
    ("fam_09", "test", 10),
    ("fam_10", "test", 10),
]


def _pick_item(rng: random.Random) -> tuple[str, str]:
    canonical, variants = rng.choice(ITEMS)
    return canonical, rng.choice(variants)


def _pick_color(rng: random.Random) -> tuple[str, str]:
    canonical, variants = rng.choice(COLORS)
    return canonical, rng.choice(variants)


def _pick_qty_unit(
    rng: random.Random, unit_pool: list[tuple[str, str]]
) -> tuple[str, int | float, str, str]:
    qty_raw, qty_val = rng.choice(QUANTITIES)
    unit_raw, unit_canon = rng.choice(unit_pool)
    return qty_raw, qty_val, unit_raw, unit_canon


def _clean_spaces(text: str) -> str:
    return " ".join(text.split()).replace(" ,", ",")


def _generate_family_record(
    rng: random.Random, family_id: str, idx_in_family: int
) -> tuple[str, dict[str, Any]]:
    sal = rng.choice(SALUTATIONS)
    item_canon, item_raw = _pick_item(rng)
    color_canon, color_raw = _pick_color(rng)
    qty_raw, qty_val, unit_raw, unit_canon = _pick_qty_unit(rng, GENERAL_UNITS)

    if family_id == "fam_01":
        time_phrase = rng.choice(URGENT_TIMES + STANDARD_TIMES)
        urgency = "urgent" if time_phrase in URGENT_TIMES else "standard"
        sep = rng.choice(["", " "])
        need = rng.choice(NEED_WORDS)
        rate = rng.choice(RATE_ASKS)
        text = f"{sal} {qty_raw}{sep}{unit_raw} {item_raw} {color_raw} {need} {time_phrase}, {rate}"
        target = {
            "item": item_canon,
            "quantity": qty_val,
            "unit": unit_canon,
            "color": color_canon,
            "urgency": urgency,
            "intent": "price_check",
        }
        return _clean_spaces(text), target

    if family_id == "fam_02":
        lead = rng.choice(["urgent hai", "jaldi karo", "turant chahiye", "asap"])
        urgent_time = rng.choice(["aaj hi", "kl tk", "abhi", "turant"])
        send = rng.choice(["bhej dena", "bhej do", "dispatch kar do", "bhijwa do"])
        text = f"{lead} {sal}, {qty_raw} {unit_raw} {color_raw} {item_raw} {urgent_time} {send}"
        target = {
            "item": item_canon,
            "quantity": qty_val,
            "unit": unit_canon,
            "color": color_canon,
            "urgency": "urgent",
            "intent": "order",
        }
        return _clean_spaces(text), target

    if family_id == "fam_03":
        stock_ask = rng.choice(
            [
                "stock mein milega kya?",
                "available hai kya?",
                "avl h kya?",
                "ready stock mein hai?",
                "milega kya abhi?",
            ]
        )
        time_opt = rng.choice(["", "", "aaj hi", "kl tk"])
        urgency = "urgent" if time_opt in {"aaj hi", "kl tk"} else "standard"
        text = f"{sal} {item_raw} {color_raw} mein {qty_raw} {unit_raw} {time_opt} {stock_ask}"
        target = {
            "item": item_canon,
            "quantity": qty_val,
            "unit": unit_canon,
            "color": color_canon,
            "urgency": urgency,
            "intent": "stock_check",
        }
        return _clean_spaces(text), target

    if family_id == "fam_04":
        time_phrase = rng.choice(["kl tk", "aaj hi", "turant", "is week", "monday tk"])
        urgency = "urgent" if time_phrase in {"kl tk", "aaj hi", "turant"} else "standard"
        need_typo = rng.choice(["chahye", "chaiye", "chahiye"])
        rate_typo = rng.choice(["rate btao pls", "rate btao", "kitne ka h", "bhav btao pls"])
        text = f"{sal} {qty_raw}{unit_raw} {item_raw} ({color_raw}) {time_phrase} {need_typo} {rate_typo}"
        target = {
            "item": item_canon,
            "quantity": qty_val,
            "unit": unit_canon,
            "color": color_canon,
            "urgency": urgency,
            "intent": "price_check",
        }
        return _clean_spaces(text), target

    if family_id == "fam_05":
        qty_raw, qty_val, unit_raw, unit_canon = _pick_qty_unit(rng, BULK_UNITS)
        pack = rng.choice(["pack kar do", "pack krdo", "ready rakhna", "dispatch kar do"])
        dispatch_time = rng.choice(
            [
                ("kal morning dispatch ke liye", "urgent"),
                ("aaj shaam ke liye", "urgent"),
                ("turant bhejne ke liye", "urgent"),
                ("next week dispatch ke liye", "standard"),
                ("regular gaadi se", "standard"),
            ]
        )
        text = f"{qty_raw} {unit_raw} {item_raw} {pack} {dispatch_time[0]}"
        target = {
            "item": item_canon,
            "quantity": qty_val,
            "unit": unit_canon,
            "color": None,
            "urgency": dispatch_time[1],
            "intent": "order",
        }
        return _clean_spaces(text), target

    if family_id == "fam_06":
        rate_phrase = rng.choice(
            [
                "latest bhav kya chal raha hai abhi?",
                "aaj ka rate kya hai?",
                "wholesale rate btao",
                "kitne ka chal raha hai?",
            ]
        )
        time_opt = rng.choice(["", "", "urgent btao", "aaj hi chahiye"])
        urgency = "urgent" if time_opt else "standard"
        text = f"{item_raw} {color_raw} ka {rate_phrase} {time_opt}"
        target = {
            "item": item_canon,
            "quantity": None,
            "unit": None,
            "color": color_canon,
            "urgency": urgency,
            "intent": "price_check",
        }
        return _clean_spaces(text), target

    if family_id == "fam_07":
        lead = rng.choice(["ek kaam karo", "suno", "bhaiji", "dekho"])
        send = rng.choice(["bhijwa do", "bhej do", "nikalwa do", "lagwa do"])
        time_phrase = rng.choice(["turant", "aaj hi", "jaldi", "aram se", "friday tak"])
        urgency = "urgent" if time_phrase in {"turant", "aaj hi", "jaldi"} else "standard"
        text = f"{lead} {qty_raw} {unit_raw} {color_raw} {item_raw} {send} {time_phrase}"
        target = {
            "item": item_canon,
            "quantity": qty_val,
            "unit": unit_canon,
            "color": color_canon,
            "urgency": urgency,
            "intent": "order",
        }
        return _clean_spaces(text), target

    if family_id == "fam_08":
        text, urgency = CHATTER_MESSAGES[idx_in_family % len(CHATTER_MESSAGES)]
        target = {
            "item": None,
            "quantity": None,
            "unit": None,
            "color": None,
            "urgency": urgency,
            "intent": "other",
        }
        return text, target

    if family_id == "fam_09":
        rate_lead = rng.choice(["rate batao", "bhav btao", "kitna lagega"])
        time_phrase = rng.choice(["kal tak", "kl tk", "aaj hi", "next week", "is mahine"])
        urgency = "urgent" if time_phrase in {"kal tak", "kl tk", "aaj hi"} else "standard"
        text = f"{rate_lead} {color_raw} wale {item_raw} ka, approx {qty_raw} {unit_raw} lena hai {time_phrase}"
        target = {
            "item": item_canon,
            "quantity": qty_val,
            "unit": unit_canon,
            "color": color_canon,
            "urgency": urgency,
            "intent": "price_check",
        }
        return _clean_spaces(text), target

    if family_id == "fam_10":
        ready = rng.choice(["ready hai", "stock mein hai", "avl hai"])
        order_phrase = rng.choice(["nikalwa do", "pack kar do", "bhej dena"])
        time_phrase = rng.choice(["asap", "aaj hi", "turant", "monday tak", ""])
        urgency = "urgent" if time_phrase in {"asap", "aaj hi", "turant"} else "standard"
        text = f"agar {color_raw} {item_raw} {ready} toh {qty_raw} {unit_raw} {order_phrase} {time_phrase}"
        target = {
            "item": item_canon,
            "quantity": qty_val,
            "unit": unit_canon,
            "color": color_canon,
            "urgency": urgency,
            "intent": "order",
        }
        return _clean_spaces(text), target

    raise ValueError(f"Unknown family_id: {family_id}")


def generate_dataset(seed: int = SEED, output_path: Path = OUTPUT_PATH) -> list[dict[str, Any]]:
    """Generate 200 validated synthetic records and write to JSONL."""
    rng = random.Random(seed)
    records: list[dict[str, Any]] = []
    msg_counter = 1

    for family_id, split_pool, count in FAMILY_SPECS:
        for idx_in_family in range(count):
            input_text, raw_target = _generate_family_record(rng, family_id, idx_in_family)
            validated_target = TextileExtraction(**raw_target).model_dump()
            record = {
                "id": f"msg_{msg_counter:03d}",
                "family_id": family_id,
                "split_pool": split_pool,
                "label_source": "synthetic",
                "input_text": input_text,
                "target": validated_target,
            }
            records.append(record)
            msg_counter += 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    return records


def main() -> None:
    schema_path = export_json_schema(DEFAULT_SCHEMA_PATH)
    records = generate_dataset()
    print(f"Exported schema: {schema_path}")
    print(f"Generated {len(records)} validated records -> {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
