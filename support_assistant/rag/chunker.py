"""Turn markdown knowledge-base files into section-aware chunks."""
import re
from dataclasses import dataclass
from pathlib import Path

MAX_CHARS = 900


@dataclass
class Chunk:
    id: str
    text: str
    source: str
    title: str
    section: str


def _split_long(body: str, max_chars: int = MAX_CHARS) -> list[str]:
    """Split an oversized section on paragraph boundaries, repeating the last paragraph as overlap."""
    paras = [p.strip() for p in body.split("\n\n") if p.strip()]
    pieces: list[str] = []
    current: list[str] = []
    size = 0
    for p in paras:
        if current and size + len(p) > max_chars:
            pieces.append("\n\n".join(current))
            current = [current[-1]] if len(current[-1]) < 300 else []
            size = sum(len(x) for x in current)
        current.append(p)
        size += len(p)
    if current:
        pieces.append("\n\n".join(current))
    return pieces


def chunk_markdown(path: Path) -> list[Chunk]:
    raw = path.read_text(encoding="utf-8")
    title_match = re.search(r"^#\s+(.+)$", raw, flags=re.M)
    title = title_match.group(1).strip() if title_match else path.stem.replace("_", " ").title()

    # Split on "## " headings; text before the first heading is the overview.
    parts = re.split(r"^##\s+(.+)$", raw, flags=re.M)
    sections = [("Overview", re.sub(r"^#\s+.+$", "", parts[0], flags=re.M).strip())]
    for i in range(1, len(parts), 2):
        sections.append((parts[i].strip(), parts[i + 1].strip()))

    chunks: list[Chunk] = []
    for section, body in sections:
        if not body:
            continue
        for piece in _split_long(body):
            chunks.append(
                Chunk(
                    id=f"{path.stem}-{len(chunks)}",
                    # Title + section are embedded with the text so the vector knows its context.
                    text=f"{title} - {section}\n{piece}",
                    source=path.name,
                    title=title,
                    section=section,
                )
            )
    return chunks


def load_chunks(kb_dir: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(kb_dir.glob("*.md")):
        chunks.extend(chunk_markdown(path))
    return chunks
