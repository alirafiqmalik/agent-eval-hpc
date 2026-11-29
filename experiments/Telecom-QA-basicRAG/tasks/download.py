"""Normalize staged benchmark releases and mirror DeepSpecs references."""

import argparse
import hashlib
import json
import re
import subprocess
import time
from datetime import UTC, datetime
from html.parser import HTMLParser
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import unquote, urlsplit, urlunsplit
from urllib.request import Request, urlopen

DEFAULT_PRIVATE = Path(__file__).resolve().parents[3] / "experiments/private/telecom-qa"
URL = re.compile(r"https?://[^\s<>()\"\]]+")
USER_AGENT = "Telecom-QA-Offline-Mirror/1.0"


def write_changed(path, data):
    if path.is_file() and path.read_bytes() == data:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(data)
    temporary.replace(path)


def write_jsonl(path, rows):
    write_changed(
        path, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode()
    )


def read_jsonl(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source]


def item(benchmark, index, width, category, kind, question, **fields):
    return {
        "id": f"{benchmark}-{index:0{width}d}",
        "benchmark": benchmark,
        "category": category,
        "kind": kind,
        "question": question,
        "options": None,
        "answer_id": None,
        "reference": None,
        "explanation": None,
        "source_paths": [],
        "extra": {},
        **fields,
    }


def normalize_teleqna(records):
    for label, row in records.items():
        options = [
            {"id": int(match[1]), "text": value}
            for field, value in row.items()
            if (match := re.fullmatch(r"option (\d+)", field))
        ]
        options.sort(key=lambda option: option["id"])
        answer_id = int(re.match(r"option (\d+)\b", row["answer"])[1])
        if answer_id not in {option["id"] for option in options}:
            raise ValueError(f"{label} has an unknown answer option")
        yield item(
            "teleqna",
            int(label.removeprefix("question ")),
            5,
            row["category"],
            "mcq",
            row["question"],
            options=options,
            answer_id=answer_id,
            explanation=row["explanation"],
        )


def source_path(url, kind, extension):
    parts = urlsplit(url)
    domain = parts.hostname
    if not domain or not re.fullmatch(r"[a-z0-9.-]+", domain) or domain in {".", ".."}:
        raise ValueError(f"Invalid source domain in {url!r}")
    slug = unquote(parts.path).strip("/").removesuffix(".html").replace("/", "__")
    slug = re.sub(r"[^\w.-]", "-", slug, flags=re.ASCII)[:140] or "index"
    digest = hashlib.sha256(url.encode()).hexdigest()[:12]
    return f"sources/{kind}/{domain}/{digest}__{slug}.{extension}"


def topic_json_url(url):
    parts = urlsplit(url)
    if parts.hostname != "www.telecomhall.net":
        return None
    path = parts.path.rstrip("/")
    path = re.sub(r"(/\d+)/\d+$", r"\1", path)
    return urlunsplit((parts.scheme, parts.netloc, path + ".json", "", ""))


def row_urls(row):
    return list(
        dict.fromkeys(
            [
                row["source"].strip(),
                *URL.findall(row["question"]),
                *URL.findall(row["ground_truth"]),
            ]
        )
    )


def normalize_deepspecs(records):
    for index, row in enumerate(records):
        paths = {url: source_path(url, "text", "txt") for url in row_urls(row)}
        yield item(
            "deepspecs",
            index,
            3,
            "real_world",
            "open",
            URL.sub(lambda match, paths=paths: paths[match[0]], row["question"]),
            reference=URL.sub(lambda match, paths=paths: paths[match[0]], row["ground_truth"]),
            source_paths=list(paths.values()),
        )


class PageText(HTMLParser):
    hidden = {"head", "script", "style", "noscript", "template", "nav", "footer"}
    blocks = {"article", "section", "p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4"}

    def __init__(self):
        super().__init__()
        self.suppressed = []
        self.fragments = []

    def handle_starttag(self, tag, attrs):
        if tag in self.hidden:
            self.suppressed.append(tag)
        elif not self.suppressed:
            if tag in self.blocks:
                self.fragments.append("\n")
            elif tag in {"td", "th"}:
                self.fragments.append(" ")
            elif tag == "img" and (alt := dict(attrs).get("alt")):
                self.fragments.append(f" [{alt}] ")

    def handle_endtag(self, tag):
        if self.suppressed and tag == self.suppressed[-1]:
            self.suppressed.pop()
        elif not self.suppressed and tag in self.blocks:
            self.fragments.append("\n")

    def handle_data(self, data):
        if not self.suppressed:
            self.fragments.append(re.sub(r"\s+", " ", data))


def clean_html(html):
    parser = PageText()
    parser.feed(html)
    parser.close()
    lines = URL.sub("[external link]", "".join(parser.fragments)).splitlines()
    return "\n".join(line.strip() for line in lines if line.strip())


def discourse_text(data):
    topic = json.loads(data)
    return "\n\n".join(
        f"Post {post['post_number']}\n{clean_html(post['cooked'])}"
        for post in topic["post_stream"]["posts"]
    )


class Fetcher:
    def __init__(self):
        self.next_request = 0.0

    def fetch(self, url):
        for attempt in range(3):
            time.sleep(max(0, self.next_request - time.monotonic()))
            self.next_request = time.monotonic() + 0.65
            try:
                response = urlopen(Request(url, headers={"User-Agent": USER_AGENT}), timeout=15)
            except HTTPError as error:
                response = error
            except (URLError, OSError) as error:
                if attempt == 2:
                    raise RuntimeError(f"Could not fetch {url}") from error
                self.next_request = max(self.next_request, time.monotonic() + 2**attempt)
                continue
            with response:
                status = response.status
                if attempt < 2 and (status == 429 or 500 <= status <= 599):
                    delay = response.headers.get("Retry-After", "")
                    seconds = int(delay) if delay.isdigit() else 2**attempt
                    self.next_request = max(self.next_request, time.monotonic() + seconds)
                    continue
                return response.read(), {
                    "final_url": response.geturl(),
                    "status": status,
                    "content_type": response.headers.get("Content-Type"),
                    "fetched_at": datetime.now(UTC).isoformat(),
                }


def mirror(offline, urls):
    manifest = offline / "sources/manifest.jsonl"
    rows = {row["url"]: row for row in read_jsonl(manifest)} if manifest.exists() else {}
    fetcher = Fetcher()
    for url in urls:
        existing = rows.get(url)
        raw_path = source_path(url, "raw", "html")
        text_path = source_path(url, "text", "txt")
        topic_url = topic_json_url(url)
        topic_file = offline / source_path(topic_url, "raw", "json") if topic_url else None
        if existing and (offline / raw_path).is_file():
            cached = (offline / raw_path).read_bytes()
            if hashlib.sha256(cached).hexdigest() != existing["sha256"]:
                existing = None
        else:
            existing = None

        if (
            existing
            and (offline / text_path).is_file()
            and (topic_file is None or topic_file.is_file())
        ):
            continue
        if existing:
            data, metadata = cached, existing
        else:
            data, metadata = fetcher.fetch(url)
            write_changed(offline / raw_path, data)
        charset = re.search(r"charset=([\w.-]+)", metadata.get("content_type") or "", re.I)
        try:
            html = data.decode(charset[1] if charset else "utf-8", errors="replace")
        except LookupError:
            html = data.decode("utf-8", errors="replace")
        extracted = clean_html(html)
        if topic_file:
            if topic_file.is_file():
                topic_data = topic_file.read_bytes()
            else:
                topic_data, topic_metadata = fetcher.fetch(topic_url)
                if topic_metadata["status"] != 200:
                    print(
                        f"Discourse JSON returned {topic_metadata['status']} for {topic_url}",
                        flush=True,
                    )
                else:
                    discourse_text(topic_data)
                    write_changed(topic_file, topic_data)
            if topic_file.is_file():
                extracted = discourse_text(topic_data)

        write_changed(offline / text_path, (extracted + "\n").encode())
        rows[url] = {
            **metadata,
            "url": url,
            "raw_path": raw_path,
            "text_path": text_path,
            "sha256": hashlib.sha256(data).hexdigest(),
            "bytes": len(data),
        }
        write_jsonl(manifest, (rows[key] for key in sorted(rows)))
        print(f"{len(rows)}/{len(urls)} {metadata['status']} {raw_path}", flush=True)

    write_jsonl(manifest, (rows[url] for url in urls))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private-dir", type=Path, default=DEFAULT_PRIVATE)
    private = parser.parse_args().private_dir
    offline = private / "offline"
    archive = private / "raw/TeleQnA/TeleQnA.zip"
    # The authors publish this archive passphrase in the TeleQnA README.
    plaintext = subprocess.check_output(["7z", "x", "-so", "-pteleqnadataset", str(archive)])
    write_jsonl(offline / "teleqna.jsonl", normalize_teleqna(json.loads(plaintext)))

    records = json.loads((private / "raw/deepspecs-qa/real_world_qas.json").read_bytes())
    urls = sorted({url for row in records for url in row_urls(row)})
    mirror(offline, urls)
    write_jsonl(offline / "deepspecs.jsonl", normalize_deepspecs(records))


if __name__ == "__main__":
    main()
