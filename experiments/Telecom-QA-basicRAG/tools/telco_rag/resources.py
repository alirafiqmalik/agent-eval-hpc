"""Extract the offline resources from the pinned Telco-RAG checkout."""

import argparse
import json
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

DEFAULT_RESOURCES = Path("experiments/private/telecom-qa/resources")
WORD = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def read_glossary(path: Path) -> dict[str, dict[str, str]]:
    with ZipFile(path) as archive:
        document = ElementTree.fromstring(archive.read("word/document.xml"))
    terms: dict[str, str] = {}
    abbreviations: dict[str, str] = {}
    references = 0
    section = None
    special = {WORD + "tab": "\t", WORD + "br": "\n", WORD + "cr": "\n"}
    for paragraph in document.findall(f"{WORD}body/{WORD}p"):
        text = "".join(
            node.text or "" if node.tag == WORD + "t" else special.get(node.tag, "")
            for node in paragraph.iter()
        ).strip()
        references += "References" in text
        if references < 2:
            continue
        if "Terms and definitions" in text:
            section = "terms"
        elif "Abbreviations" in text:
            section = "abbreviations"
        elif section == "terms" and ":" in text:
            term, definition = text.split(":", 1)
            terms[term.strip()] = definition.strip().rstrip(".")
        elif section == "abbreviations" and "\t" in text:
            abbreviation, definition = text.split("\t", 1)
            if len(abbreviation) > 1:
                abbreviations[abbreviation.strip()] = definition.strip()
    return {"terms": terms, "abbreviations": abbreviations}


def build_resources(checkout: Path, output: Path) -> None:
    source = checkout / "Telco-RAG_api/src/resources"
    glossary = read_glossary(source / "3GPP_vocabulary.docx")
    descriptions = json.loads((source / "series_description.json").read_text())
    series = {key.split()[0]: value["description"] for key, value in descriptions.items()}
    output.mkdir(parents=True, exist_ok=True)
    for name, data in [("glossary", glossary), ("series", series)]:
        path = output / f"{name}.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
        temporary.replace(path)
    print(f"{len(glossary['terms'])} terms, {len(glossary['abbreviations'])} abbreviations")
    print(f"{len(series)} series descriptions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("--output", type=Path, default=DEFAULT_RESOURCES)
    args = parser.parse_args()
    build_resources(args.checkout, args.output)
