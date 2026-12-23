"""Run the worked code in the 400 research dossiers and 80 derivations.

Run: python scripts/verify_research.py
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "research"


def main() -> None:
    dossiers = [
        item
        for path in sorted((ROOT / "topic_dossiers").glob("*_dossiers.json"))
        for item in json.loads(path.read_text(encoding="utf-8"))
    ]
    derivations = json.loads((ROOT / "mathematical_derivations/derivations_80.json").read_text(encoding="utf-8"))["derivations"]
    assert (len(dossiers), len(derivations)) == (400, 80)
    for item in dossiers:
        assert all(source.get("locator") for source in item["12_authoritative_references"])
        exec(item["10_numerical_or_code_verification_example"], {})
    for item in derivations:
        exec(item["verification_script"], {})
    print("All 400 dossier examples and 80 derivation checks passed.")


if __name__ == "__main__":
    main()
