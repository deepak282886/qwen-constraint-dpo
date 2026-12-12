"""Deterministic constraint verifier for Project 1 DPO data.

One registry, used by three things and never duplicated:
  1. prompt construction  -> builds the instruction text and the spec together
  2. pair construction    -> checks whether a generated answer satisfies the spec
  3. reward (GRPO, later) -> same spec, same function

Every check is pure Python on the response string. No model judges anything.
"""
from __future__ import annotations

import json
import re
import random

# ---------------------------------------------------------------- checks ----

def _words(text: str) -> list[str]:
    return [w for w in re.split(r"\s+", text.strip()) if w]


def _sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p for p in parts if p.strip()]


def _bullet_lines(text: str) -> list[str]:
    return [l for l in text.splitlines() if l.strip().startswith("- ")]


def _numbered_lines(text: str) -> list[str]:
    return [l for l in text.splitlines() if re.match(r"^\s*\d+[.)]\s+\S", l)]


def _count_keyword(text: str, word: str) -> int:
    return len(re.findall(rf"(?<![A-Za-z]){re.escape(word)}(?![A-Za-z])", text, flags=re.IGNORECASE))


def check(text: str, spec: dict) -> bool:
    """True iff `text` satisfies `spec`."""
    t = spec["type"]

    if t == "words":
        n = len(_words(text))
        return {"exactly": n == spec["n"], "at_least": n >= spec["n"],
                "at_most": n <= spec["n"]}[spec["mode"]]

    if t == "sentences":
        n = len(_sentences(text))
        return {"exactly": n == spec["n"], "at_least": n >= spec["n"],
                "at_most": n <= spec["n"]}[spec["mode"]]

    if t == "bullets":
        n = len(_bullet_lines(text))
        return {"exactly": n == spec["n"], "at_least": n >= spec["n"]}[spec["mode"]]

    if t == "numbered":
        n = len(_numbered_lines(text))
        return {"exactly": n == spec["n"], "at_least": n >= spec["n"]}[spec["mode"]]

    if t == "keyword_min":
        return _count_keyword(text, spec["word"]) >= spec["n"]

    if t == "keyword_forbidden":
        return _count_keyword(text, spec["word"]) == 0

    if t == "starts_with":
        return text.strip().lower().startswith(spec["phrase"].lower())

    if t == "ends_with":
        # trim trailing punctuation from both sides so "basics." and "basics" compare equal
        tail = text.strip().lower().rstrip(".!?\"' ")
        phrase = spec["phrase"].strip().lower().rstrip(".!?\"' ")
        return tail.endswith(phrase)

    if t == "uppercase":
        letters = [c for c in text if c.isalpha()]
        return bool(letters) and all(c.isupper() for c in letters)

    if t == "no_commas":
        return "," not in text

    if t == "json_keys":
        try:
            obj = json.loads(text.strip().strip("`").strip())
        except Exception:
            return False
        return isinstance(obj, dict) and set(obj.keys()) == set(spec["keys"])

    if t == "quoted_phrase":
        return f'"{spec["phrase"]}"' in text

    raise ValueError(f"unknown constraint type: {t}")


def check_all(text: str, specs: list[dict]) -> tuple[bool, list[int]]:
    """Returns (all_passed, indices_of_failed)."""
    failed = [i for i, s in enumerate(specs) if not check(text, s)]
    return (not failed), failed


# ------------------------------------------------------- prompt builders ----
# Each builder returns (instruction_text, spec). Text and check can never drift.

TOPICS = [
    "making sourdough bread", "the history of the bicycle", "how vaccines are tested",
    "saving money on electricity", "the water cycle", "learning to play the guitar",
    "why the sky is blue", "starting a small vegetable garden", "how noise-cancelling headphones work",
    "the invention of the printing press", "training for a half marathon", "how to read a nutrition label",
    "the basics of photography", "why leaves change colour", "how to prepare for a job interview",
    "the difference between weather and climate", "how a refrigerator works", "reducing plastic waste at home",
    "the history of the internet", "how to brew better coffee", "what causes earthquakes",
    "how sleep affects memory", "the rules of cricket", "how to write a clear email",
    "why regular exercise matters", "how solar panels generate power", "the origins of tea",
    "how to plan a budget trip", "what makes a good podcast", "how recycling actually works",
]

WORDS = ["garden", "engine", "harbour", "lantern", "compass", "festival", "machine", "harvest",
         "library", "mountain", "puzzle", "river", "signal", "theatre", "bicycle", "kitchen"]


def b_words(rng: random.Random):
    n = rng.choice([30, 40, 50, 60, 75])
    mode = rng.choice(["exactly", "at_most", "at_least"])
    text = {"exactly": f"Answer in exactly {n} words.",
            "at_most": f"Answer in at most {n} words.",
            "at_least": f"Answer in at least {n} words."}[mode]
    return text, {"type": "words", "mode": mode, "n": n}


def b_sentences(rng: random.Random):
    n = rng.choice([2, 3, 4, 5])
    return f"Answer in exactly {n} sentences.", {"type": "sentences", "mode": "exactly", "n": n}


def b_bullets(rng: random.Random):
    n = rng.choice([3, 4, 5, 6])
    return (f"Give exactly {n} bullet points, each line starting with '- '.",
            {"type": "bullets", "mode": "exactly", "n": n})


def b_numbered(rng: random.Random):
    n = rng.choice([3, 4, 5])
    return (f"Use a numbered list with exactly {n} items.",
            {"type": "numbered", "mode": "exactly", "n": n})


def b_keyword_min(rng: random.Random):
    w, n = rng.choice(WORDS), rng.choice([2, 3, 4])
    return (f"Use the word \"{w}\" at least {n} times.",
            {"type": "keyword_min", "word": w, "n": n})


def b_keyword_forbidden(rng: random.Random):
    w = rng.choice(WORDS)
    return f"Do not use the word \"{w}\" anywhere.", {"type": "keyword_forbidden", "word": w}


def b_starts_with(rng: random.Random):
    p = rng.choice(["Here is a short guide:", "Short answer:", "Quick summary:", "In brief:"])
    return f"Begin your answer with \"{p}\"", {"type": "starts_with", "phrase": p}


def b_ends_with(rng: random.Random):
    p = rng.choice(["I hope this helps.", "That covers the basics.", "Good luck."])
    return f"End your answer with \"{p}\"", {"type": "ends_with", "phrase": p}


def b_uppercase(rng: random.Random):
    return "Write your entire answer in uppercase letters.", {"type": "uppercase"}


def b_no_commas(rng: random.Random):
    return "Do not use any commas in your answer.", {"type": "no_commas"}


def b_json(rng: random.Random):
    keys = rng.choice([["name", "age"], ["title", "author"], ["step", "reason"], ["item", "price"]])
    return (f'Respond with only a JSON object containing exactly the keys {", ".join(chr(34)+k+chr(34) for k in keys)}.',
            {"type": "json_keys", "keys": keys})


def b_quoted(rng: random.Random):
    p = rng.choice(["the main idea", "a key benefit", "one risk", "the first step"])
    return f"Include the phrase \"{p}\" in double quotes.", {"type": "quoted_phrase", "phrase": p}


BUILDERS = [b_words, b_sentences, b_bullets, b_numbered, b_keyword_min, b_keyword_forbidden,
            b_starts_with, b_ends_with, b_uppercase, b_no_commas, b_json, b_quoted]
