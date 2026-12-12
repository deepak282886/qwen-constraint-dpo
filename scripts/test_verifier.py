"""Self-tests for constraints.check(). Runs on CPU, no model needed: python scripts/test_verifier.py"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from constraints import check, check_all  # noqa: E402

CASES = [
    # (text, spec, expected)
    ("one two three four five", {"type": "words", "mode": "exactly", "n": 5}, True),
    ("one two three four", {"type": "words", "mode": "exactly", "n": 5}, False),
    ("one two three four five six", {"type": "words", "mode": "at_most", "n": 5}, False),
    ("one two three", {"type": "words", "mode": "at_least", "n": 3}, True),
    ("A cat sat. A dog ran. A bird flew.", {"type": "sentences", "mode": "exactly", "n": 3}, True),
    ("A cat sat. A dog ran.", {"type": "sentences", "mode": "exactly", "n": 3}, False),
    ("- a\n- b\n- c", {"type": "bullets", "mode": "exactly", "n": 3}, True),
    ("- a\n- b", {"type": "bullets", "mode": "exactly", "n": 3}, False),
    ("1. a\n2. b\n3. c", {"type": "numbered", "mode": "exactly", "n": 3}, True),
    ("1. a\n2. b", {"type": "numbered", "mode": "exactly", "n": 3}, False),
    ("The garden and the garden shed.", {"type": "keyword_min", "word": "garden", "n": 2}, True),
    ("The gardener worked.", {"type": "keyword_min", "word": "garden", "n": 1}, False),  # substring must not count
    ("No mention here.", {"type": "keyword_forbidden", "word": "garden"}, True),
    ("The garden is nice.", {"type": "keyword_forbidden", "word": "garden"}, False),
    ("Short answer: it works.", {"type": "starts_with", "phrase": "Short answer:"}, True),
    ("short answer: it works.", {"type": "starts_with", "phrase": "Short answer:"}, True),
    ("It works. That covers the basics.", {"type": "ends_with", "phrase": "That covers the basics."}, True),
    ("It works. That covers the basics", {"type": "ends_with", "phrase": "That covers the basics."}, True),
    ("THIS IS FINE 123.", {"type": "uppercase"}, True),
    ("This is fine.", {"type": "uppercase"}, False),
    ("No punctuation here", {"type": "no_commas"}, True),
    ("A, B and C", {"type": "no_commas"}, False),
    ('{"name": "x", "age": 3}', {"type": "json_keys", "keys": ["name", "age"]}, True),
    ('{"name": "x"}', {"type": "json_keys", "keys": ["name", "age"]}, False),
    ('Sure! {"name": "x", "age": 3}', {"type": "json_keys", "keys": ["name", "age"]}, False),
    ('He called it "the main idea" plainly.', {"type": "quoted_phrase", "phrase": "the main idea"}, True),
    ("He called it the main idea plainly.", {"type": "quoted_phrase", "phrase": "the main idea"}, False),
]

def main() -> int:
    bad = 0
    for text, spec, want in CASES:
        got = check(text, spec)
        if got != want:
            bad += 1
            print(f"FAIL spec={json.dumps(spec)} text={text!r} want={want} got={got}")
    ok, failed = check_all("one two three", [{"type": "words", "mode": "exactly", "n": 3},
                                             {"type": "no_commas"}])
    if not (ok and failed == []):
        bad += 1
        print("FAIL check_all happy path")
    ok, failed = check_all("one two", [{"type": "words", "mode": "exactly", "n": 3},
                                       {"type": "no_commas"}])
    if ok or failed != [0]:
        bad += 1
        print("FAIL check_all failure path")
    print(f"{len(CASES) + 2} assertions, {bad} failures")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
