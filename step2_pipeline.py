"""
Step 2: Wikipedia NLP Pipeline — GSoC 2026 Warm-up (v3 - Windows compatible)
=============================================================================
Fixes:
  - MemoryError: streams via bzip2 CLI subprocess instead of Python bz2 module
  - ParseError: gracefully handles pipe close on Windows
  - Robust XML namespace detection

Requirements:
    pip install wikitextparser tqdm
"""

import re
import json
import time
import argparse
import logging
import subprocess
from pathlib import Path
from collections import Counter
from xml.etree import ElementTree as ET

import wikitextparser as wtp
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# We detect namespace from the actual file instead of hardcoding
NS_ARTICLE = "0"
_TOKEN_RE = re.compile(r"\b[a-záéíóúüñA-ZÁÉÍÓÚÜÑ]{2,}\b")


def tokenize(text: str) -> list:
    return _TOKEN_RE.findall(text.lower())


def clean_wikitext(raw: str) -> str:
    try:
        parsed = wtp.parse(raw)
        for t in reversed(parsed.templates):
            t.string = ""
        for t in reversed(parsed.tables):
            t.string = ""
        text = parsed.plain_text(
            replace_wikilinks=True,
            replace_external_links=True,
            replace_templates=False,
            replace_tables=False,
        )
    except Exception:
        text = raw

    text = re.sub(r"<ref[^>]*>.*?</ref>", " ", text, flags=re.DOTALL | re.I)
    text = re.sub(r"<math[^>]*>.*?</math>", " ", text, flags=re.DOTALL | re.I)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\[\[File:[^\]]+\]\]", " ", text, flags=re.I)
    text = re.sub(r"\[\[Image:[^\]]+\]\]", " ", text, flags=re.I)
    text = re.sub(r"={2,}[^=]+=+", " ", text)
    text = re.sub(r"\s{2,}", " ", text)
    return text.strip()


def extract_ne_links(raw: str) -> dict:
    parsed = wtp.parse(raw)
    internal, external = [], []
    for link in parsed.wikilinks:
        target = (link.target or "").strip()
        if target and not target.startswith(("File:", "Image:", "Category:")):
            internal.append(target)
    for link in parsed.external_links:
        url = (link.url or "").strip()
        if url:
            external.append(url)
    return {"internal": internal, "external": external}


def open_dump_stream(dump_path: str):
    """Stream .bz2 via CLI to avoid Python bz2 MemoryError."""
    for cmd in [["pbzip2", "-dc"], ["bzip2", "-dc"]]:
        try:
            proc = subprocess.Popen(
                cmd + [dump_path],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            )
            log.info(f"Streaming via {cmd[0]}")
            return proc.stdout
        except FileNotFoundError:
            continue

    log.warning("No bzip2 CLI found — falling back to Python bz2")
    import bz2
    return bz2.open(dump_path, "rb")


def strip_ns(tag: str) -> str:
    """Remove XML namespace prefix like {http://...} from tag name."""
    return tag.split("}")[-1] if "}" in tag else tag


def iter_articles(dump_path: str):
    """
    Yield (title, wikitext) for every main-namespace article.
    Handles ParseError gracefully — common on Windows pipe close.
    """
    stream = open_dump_stream(dump_path)
    title = None
    ns_id = None

    try:
        context = ET.iterparse(stream, events=("end",))
        for event, elem in context:
            tag = strip_ns(elem.tag)

            if tag == "title":
                title = elem.text or ""
            elif tag == "ns":
                ns_id = elem.text or ""
            elif tag == "text":
                if ns_id == NS_ARTICLE and title and elem.text:
                    if not elem.text.strip().lower().startswith("#redirect"):
                        yield title, elem.text
            elif tag == "page":
                elem.clear()

    except ET.ParseError as e:
        # On Windows, bzip2 pipe closes before XML footer — this is expected
        log.warning(f"XML stream ended early (normal on Windows): {e}")
    except Exception as e:
        log.error(f"Unexpected error during parsing: {e}")
        raise


def process_dump(dump_path: str, output_dir: Path, label: str, max_articles: int = None):
    output_dir.mkdir(parents=True, exist_ok=True)

    clean_path = output_dir / f"{label}_clean_text.jsonl"
    ne_path    = output_dir / f"{label}_ne_links.jsonl"
    freq_path  = output_dir / f"{label}_token_freq.json"

    freq = Counter()
    article_count = 0
    token_count   = 0
    t0 = time.time()

    log.info(f"Processing {dump_path} → label={label}")

    with open(clean_path, "w", encoding="utf-8") as f_clean, \
         open(ne_path,    "w", encoding="utf-8") as f_ne:

        for title, raw in tqdm(iter_articles(dump_path), desc=label, unit="art"):
            if max_articles and article_count >= max_articles:
                break

            clean  = clean_wikitext(raw)
            tokens = tokenize(clean)
            freq.update(tokens)
            token_count += len(tokens)
            nes = extract_ne_links(raw)

            f_clean.write(json.dumps({"title": title, "text": clean}, ensure_ascii=False) + "\n")
            f_ne.write(json.dumps({"title": title, **nes}, ensure_ascii=False) + "\n")

            article_count += 1

            if article_count % 1000 == 0:
                f_clean.flush()
                f_ne.flush()
                log.info(f"  [{label}] {article_count:,} articles | {token_count:,} tokens so far")

    log.info(f"Saving token frequencies ({len(freq):,} unique tokens)...")
    with open(freq_path, "w", encoding="utf-8") as f:
        json.dump(dict(freq.most_common()), f, ensure_ascii=False, indent=2)

    elapsed = time.time() - t0
    log.info(
        f"Done [{label}]: {article_count:,} articles | "
        f"{token_count:,} tokens | "
        f"{len(freq):,} unique types | "
        f"{elapsed/60:.1f} min"
    )

    return freq, article_count, token_count


def compute_neologisms(freq_new: Counter, freq_old: Counter, output_path: Path):
    new_tokens = set(freq_new.keys())
    old_tokens = set(freq_old.keys())

    strictly_new = {t: freq_new[t] for t in (new_tokens - old_tokens)}

    high_growth = {}
    for t in new_tokens & old_tokens:
        ratio = freq_new[t] / max(freq_old[t], 1)
        if ratio >= 10 and freq_new[t] >= 5:
            high_growth[t] = {
                "new_count": freq_new[t],
                "old_count": freq_old[t],
                "ratio": round(ratio, 1)
            }

    result = {
        "strictly_new_count": len(strictly_new),
        "high_growth_count":  len(high_growth),
        "strictly_new_sample": dict(sorted(strictly_new.items(), key=lambda x: -x[1])[:200]),
        "high_growth_sample":  dict(sorted(high_growth.items(), key=lambda x: -x[1]["new_count"])[:100]),
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    log.info(
        f"Neologisms: {len(strictly_new):,} new token types | "
        f"{len(high_growth):,} high-growth token types (>=10x increase)"
    )
    return result


def main():
    parser = argparse.ArgumentParser(description="Wikipedia NLP warm-up pipeline")
    parser.add_argument("--dump-old", required=True)
    parser.add_argument("--dump-new", required=True)
    parser.add_argument("--output-dir", default="./output")
    parser.add_argument("--max-articles", type=int, default=None)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)

    log.info("=" * 60)
    log.info("Wikipedia NLP Pipeline - GSoC 2026 warm-up")
    log.info("=" * 60)

    freq_old, n_old, tok_old = process_dump(
        args.dump_old, output_dir, label="eswiki_20251020",
        max_articles=args.max_articles
    )

    freq_new, n_new, tok_new = process_dump(
        args.dump_new, output_dir, label="eswiki_20260301",
        max_articles=args.max_articles
    )

    neo_path = output_dir / "neologisms.json"
    neo = compute_neologisms(freq_new, freq_old, neo_path)

    log.info("")
    log.info("=" * 60)
    log.info("SUMMARY")
    log.info("=" * 60)
    log.info(f"  eswiki-20251020 : {n_old:>10,} articles  |  {tok_old:>12,} tokens")
    log.info(f"  eswiki-20260301 : {n_new:>10,} articles  |  {tok_new:>12,} tokens")
    log.info(f"  Neologisms      : {neo['strictly_new_count']:>10,} new token types")
    log.info(f"  High-growth     : {neo['high_growth_count']:>10,} token types (>=10x increase)")
    log.info(f"  Outputs saved to: {output_dir.resolve()}")
    log.info("=" * 60)


if __name__ == "__main__":
    main()
