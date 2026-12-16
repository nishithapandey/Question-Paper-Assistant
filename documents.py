"""Local document extraction and source-preserving segmentation."""

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unicodedata

from docx import Document
import numpy as np
from PIL import Image
from pypdf import PdfReader
import pypdfium2 as pdfium


@dataclass(frozen=True)
class Input:
    name: str
    data: bytes
    pages: str = ""
    ocr: str = "auto"
    spread: bool = False
    combined: bool = False

    @property
    def digest(self):
        return sha256(self.data).hexdigest()


@dataclass(frozen=True)
class Excerpt:
    name: str
    location: str
    text: str
    kind: str
    unit: str = ""
    paper: str = ""

    @property
    def citation(self):
        return f"{self.name} · {self.location}"


def normalize(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(re.findall(r"\w+|\*", text))


def page_selection(spec, count):
    if not spec.strip():
        return range(1, count + 1)
    selected = set()
    for item in spec.split(","):
        match = re.fullmatch(r"\s*(\d+)\s*(?:-\s*(\d+)\s*)?", item)
        if not match:
            raise ValueError("Use PDF page ranges such as 12-13 or 1,3-5.")
        first, last = int(match[1]), int(match[2] or match[1])
        if not 1 <= first <= last <= count:
            raise ValueError(f"Page range {item.strip()} is outside pages 1–{count}.")
        selected.update(range(first, last + 1))
    return sorted(selected)


def _ocr(image, executable, language, mode="3"):
    with tempfile.TemporaryDirectory(prefix="question-ocr-") as folder:
        path = Path(folder) / "page.png"
        image.save(path)
        output = subprocess.run(
            [executable, str(path), "stdout", "-l", language, "--psm", mode],
            capture_output=True, timeout=120, check=False,
        )
    if output.returncode:
        raise ValueError(output.stderr.decode("utf-8", errors="replace").strip())
    return output.stdout.decode("utf-8", errors="replace")


def _usable(text):
    words = re.findall(r"[a-zA-Z]{3,}", text)
    return (
        len(words) >= 12 and len(set(word.casefold() for word in words)) >= 10
        and sum(map(len, words)) / len(words) < 11
    )


def _clean_grid(image):
    """Remove long ruled lines while retaining letters and diagrams in the OCR input."""
    pixels = np.asarray(image).copy()
    dark = pixels < 135
    for mask, target in ((dark, pixels), (dark.T, pixels.T)):
        min_run = int(mask.shape[1] * 0.30)
        for index, row in enumerate(mask):
            edges = np.flatnonzero(np.diff(np.r_[False, row, False]))
            for start, end in zip(edges[::2], edges[1::2]):
                if end - start >= min_run:
                    target[index, start:end] = 255
    return Image.fromarray(pixels)


def _read_image(image, executable, language, kind):
    versions = [_ocr(image, executable, language, mode) for mode in ("3", "6")]
    if kind == "Syllabus":
        small = image.resize((round(image.width * 0.53), round(image.height * 0.53)), Image.Resampling.LANCZOS)
        versions.append(_ocr(small, executable, language))

        def score(text):
            return len({unit_name(match[1]) for line in text.splitlines() if (match := UNIT.match(line))})
    else:
        versions.append(_ocr(_clean_grid(image), executable, language, "6"))

        def score(text):
            excerpt = Excerpt("", "", text, "PYQ")
            return len(paper_questions([excerpt], "ocr"))
    return max(versions, key=score)


def extract(source, kind, language="eng"):
    """Return ordered excerpts and page-level extraction warnings."""
    suffix = Path(source.name).suffix.casefold()
    notes = []
    if suffix == ".pdf":
        reader = PdfReader(BytesIO(source.data))
        renderer = None
        pages = []
        try:
            for number in page_selection(source.pages, len(reader.pages)):
                page = reader.pages[number - 1]
                try:
                    mode = "layout" if kind == "Syllabus" else "plain"
                    original = page.extract_text(extraction_mode=mode) or ""
                    if not _usable(original):
                        fallback = "plain" if mode == "layout" else "layout"
                        original = page.extract_text(extraction_mode=fallback) or original
                except Exception:
                    original = ""
                regions = [(f"p. {number}", original if _usable(original) else "")]
                if source.ocr == "force" or (source.ocr == "auto" and not regions[0][1]):
                    executable = shutil.which("tesseract")
                    if executable:
                        try:
                            if renderer is None:
                                renderer = pdfium.PdfDocument(source.data)
                            rendered = renderer[number - 1]
                            try:
                                bitmap = rendered.render(scale=3)
                                try:
                                    image = bitmap.to_pil().convert("L")
                                finally:
                                    bitmap.close()
                            finally:
                                rendered.close()
                            width, height = image.size
                            if source.spread and width > height:
                                regions = [
                                    (f"p. {number} (left)", _read_image(image.crop((0, 0, width // 2, height)), executable, language, kind)),
                                    (f"p. {number} (right)", _read_image(image.crop((width // 2, 0, width, height)), executable, language, kind)),
                                ]
                            else:
                                regions = [(f"p. {number}", _read_image(image, executable, language, kind))]
                        except (ValueError, OSError, subprocess.SubprocessError, pdfium.PdfiumError) as error:
                            notes.append(f"{source.name}, p. {number}: OCR failed ({error}).")
                    else:
                        notes.append(f"{source.name}, p. {number}: install Tesseract and add it to PATH for OCR.")
                for location, contents in regions:
                    if _usable(contents):
                        pages.append(Excerpt(source.name, location, contents.strip(), kind))
                    else:
                        notes.append(f"{source.name}, {location}: no usable text extracted.")
        finally:
            if renderer is not None:
                renderer.close()
        return pages, notes
    if source.pages:
        raise ValueError("Page ranges apply to PDFs only.")
    if suffix == ".docx":
        document = Document(BytesIO(source.data))
        lines = []
        for block in document.iter_inner_content():
            if hasattr(block, "text"):
                lines.append(block.text)
            else:
                lines.extend("  ".join(cell.text for cell in row.cells) for row in block.rows)
        contents = "\n".join(lines)
        location = "DOCX text (no fixed pages)"
    elif suffix in {".txt", ".md"}:
        contents = source.data.decode("utf-8-sig")
        location = "text file (no fixed pages)"
    else:
        raise ValueError(f"Unsupported file type for {source.name}.")
    if not contents.strip():
        return [], [f"{source.name}: empty text."]
    return [Excerpt(source.name, location, contents.strip(), kind)], notes


UNIT = re.compile(r"^\s*[|\[]?\s*(?:unit|module)\s*[-–—−:=�\s]*([0-9]+(?![IVXL])|[IVXL1]+)\b\s*[:.\-–—]?\s*", re.I)
END_SYLLABUS = re.compile(r"^\s*(?:course\s*outcomes?|text\s*books?\s*:|references\s*:|web\s*links|(?:laboratory|practical)\s+components?)", re.I)
BOOK_NOTE = re.compile(r"^\s*(?:text\s*book\s*(?:\d|:)|\(?\s*\d+\s*(?:hours?|hrs)\b)", re.I)
ROMAN = dict(zip(("I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"), range(1, 11)))


def unit_name(value):
    value = value.upper()
    if not value.isdigit():
        value = str(ROMAN.get(value.replace("1", "I"), value))
    return f"Unit {value}"


def syllabus_sections(pages, allowed=None):
    preamble, sections = [], []
    unit = ""
    found_unit = False
    stopped = False
    for page in pages:
        lines = []
        for line in page.text.splitlines():
            match = UNIT.match(line)
            if match:
                if lines and unit:
                    sections.append(Excerpt(page.name, page.location, "\n".join(lines), "Syllabus", unit))
                lines.clear()
                unit = unit_name(match[1])
                found_unit = True
                stopped = False
                line = line[match.end():]
            elif END_SYLLABUS.match(line) and found_unit and not BOOK_NOTE.match(line):
                stopped = True
            if unit and not stopped and line.strip() and not BOOK_NOTE.match(line):
                lines.append(line.strip())
            elif not found_unit and line.strip():
                preamble.append(Excerpt(page.name, page.location, line.strip(), "Syllabus"))
        if lines and unit:
            sections.append(Excerpt(page.name, page.location, "\n".join(lines), "Syllabus", unit))
    if not found_unit:
        return [], [Excerpt(p.name, p.location, p.text, "Syllabus", "Unassigned") for p in pages]
    sections = [section for section in sections if allowed is None or section.unit in allowed]
    # Join the preamble by source location for retrieval.
    intro = []
    for page in pages:
        lines = [entry.text for entry in preamble if entry.location == page.location]
        if lines:
            intro.append(Excerpt(page.name, page.location, "\n".join(lines), "Syllabus"))
    return intro, sections


QUESTION = re.compile(
    r"^[\s|\[‘'\x22_]*(?:Q\s*[.,:_-]?\s*(?P<q>[0-9iIlLoO]{1,3})(?=[\s|.,):_\[a-hA-H]|$)"
    r"|(?P<number>\d{1,2})\s*[.)](?=\s+))\s*[\s|.,):_\[]*", re.I,
)
PART = re.compile(r"^[\s|\[‘'\x22_]*\(?(?P<part>[a-hA-H3])\s*[.):|]\s*[\s|]*")
MARKS = re.compile(r"\s*\|?\s*\d{1,3}\s*[|/\[ ]*\s*[Ll1][1-6]\s*[|/\[ ]*\s*C[O0](?:\s*\d|[lISs])\s*\|?\s*$", re.I)
FOOTER = re.compile(r"^\s*(?:[\W_]+|\d+\s*(?:of|/)\s*\d+|[A-Z]{2,6}\d{2,5}[A-Z]?)\s*$")
ADMIN = re.compile(r"^(?:note\s*:|(?:\d+\s*\.\s*)?(?:M\s*:\s*Marks|Answer any\b)|Time\s*:)", re.I)


@dataclass(frozen=True)
class Question:
    id: str
    label: str
    text: str
    sources: tuple
    exam_unit: str
    paper: str
    session: str


def exam_session(pages):
    match = re.search(r"\bexamination\s*[,.:–-]?\s*([^\n]{0,45}?\b20\d{2}(?:\s*/\s*[A-Za-z.]+\s*20\d{2})?)", pages[0].text, re.I)
    return " ".join(match[1].split()) if match else "Session not detected"


def paper_questions(pages, paper):
    questions = []
    lines = []
    label = number = part = unit = ""
    session = exam_session(pages) if pages else "Session not detected"

    def flush():
        if not lines:
            return
        sources = []
        for page, line in lines:
            if sources and sources[-1].location == page.location:
                last = sources.pop()
                line = f"{last.text}\n{line}"
            sources.append(Excerpt(page.name, page.location, line, "PYQ", unit, paper))
        content = "\n".join(source.text for source in sources)
        if len(normalize(content).split()) >= 2:
            questions.append(Question(
                f"{paper}:{len(questions) + 1}", label, content, tuple(sources), unit, paper, session
            ))
        lines.clear()

    for page in pages:
        for raw in page.text.splitlines():
            line = raw.strip()
            if not line:
                continue
            if ADMIN.match(line):
                continue
            heading = UNIT.match(line)
            if heading:
                flush()
                unit, number, part, label = unit_name(heading[1]), "", "", ""
                continue
            if re.fullmatch(r"[\W_]*OR[\W_]*", line, re.I):
                flush()
                number = part = label = ""
                continue
            first = QUESTION.match(line)
            if first:
                flush()
                number = (first["q"] or first["number"]).upper().translate(str.maketrans("ILO", "110"))
                part = ""
                line = line[first.end():]
                label = f"Q{number}"
            sub = PART.match(line) if number else None
            if sub:
                candidate = sub["part"].lower().replace("3", "a")
                if not part or ord(candidate) == ord(part) + 1:
                    flush()
                    part = candidate
                    label = f"Q{number}({part})"
                    line = line[sub.end():]
            line = MARKS.sub("", line).strip(" |")
            if label and line and not FOOTER.fullmatch(line):
                lines.append((page, line))
    flush()
    return questions
