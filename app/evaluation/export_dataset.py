"""CLI: ``uv run --group export python -m app.evaluation.export_dataset`` (see docs/training.md).

Builds a YOLO detection dataset (one ``panel`` class) for fine-tuning a panel detector, from the
reader database (``BookPagePanels`` joined to ``ComicBooks``) and the CBZ files it points to.

* ``Source = 0`` pages (panels produced by this service) are the train/val pool. They are
  pseudo-labels: a model trained on them imitates the pipeline that made them.
* ``Source = 1`` pages (corrected by a person) and the committed fixtures are the test set. A
  volume that holds any test page is kept out of train and val entirely.
* Train and val are split by volume (series key plus volume year), never by page, because pages of
  one volume share art style and layout and a page split would leak them across the sets.

The database is only read. Nothing here is meant to be committed: the output folder defaults to
``samples/dataset``, which is git-ignored.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import shutil
import sys
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.evaluation.labels import IMAGE_SUFFIXES, image_files, labels_path

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

Split = Literal["train", "val", "test"]

QUERY = """
SELECT p."ComicBookId"::text, p."Page", p."PanelsJson", p."WholePageFallback",
       p."ServiceVersion", p."PageCount", p."Source",
       c."FileName", c."FileIsMissing", c."SeriesKey", c."VolumeYear"
FROM "BookPagePanels" p
JOIN "ComicBooks" c ON c."Id" = p."ComicBookId"
WHERE p."Source" = 1
   OR (p."Source" = 0 AND (%(version)s::text IS NULL OR p."ServiceVersion" = %(version)s::text))
"""

_NUMBER = re.compile(r"(\d+)")


class ExportSettings(BaseSettings):
    """``PANELS_EXPORT_*`` environment variables (also read from ``.env``)."""

    model_config = SettingsConfigDict(env_prefix="PANELS_EXPORT_", env_file=".env", extra="ignore")

    db_url: SecretStr = SecretStr("")
    books_root: Path | None = None
    output_dir: Path = Path("samples/dataset")
    service_version: str | None = None
    val_fraction: float = Field(default=0.1, gt=0, lt=0.5)
    seed: int = 42
    min_panels: int = Field(default=1, ge=1)
    max_overlap: float = Field(default=0.15, ge=0, le=1)
    max_group_share: float = Field(default=0.25, gt=0, le=1)
    # Abort when more than this share of the pages sit in books that do not match the database
    # (a wrong PAGE_BASE or a moved library shows up as a large share, a few edited books do not).
    max_archive_drop_share: float = Field(default=0.10, ge=0, le=1)
    max_pages: int | None = Field(default=None, gt=0)
    # Deliberately without a default: a wrong value silently pairs every label with the wrong page.
    page_base: Literal[0, 1] | None = None
    fixtures_dir: Path | None = Path("tests/fixtures")

    @field_validator(
        "books_root", "service_version", "max_pages", "fixtures_dir", "page_base", mode="before"
    )
    @classmethod
    def _empty_means_unset(cls, value: object) -> object:
        return None if isinstance(value, str) and not value.strip() else value

    @field_validator("page_base", mode="before")
    @classmethod
    def _page_base_from_text(cls, value: object) -> object:
        """Environment values are strings, and a Literal[0, 1] does not accept "0"."""
        return int(value) if isinstance(value, str) and value.strip().isdigit() else value


class Box(BaseModel):
    model_config = ConfigDict(frozen=True)

    x: float
    y: float
    width: float
    height: float


@dataclass(frozen=True)
class PageRow:
    book_id: str
    page: int
    panels_json: str
    whole_page_fallback: bool
    service_version: str
    page_count: int | None
    source: int
    file_name: str
    file_is_missing: bool
    series_key: str | None
    volume_year: str | None

    @property
    def group(self) -> str:
        """Volume the page belongs to: the unit that is never split across train and val."""
        if self.series_key and self.volume_year:
            return f"{self.series_key}|{self.volume_year}"
        if self.series_key:
            return self.series_key
        return f"book:{self.book_id}"

    @property
    def group_level(self) -> str:
        if self.series_key and self.volume_year:
            return "series+volume"
        return "series" if self.series_key else "book"


@dataclass(frozen=True)
class Sample:
    """One page that will be written to the dataset."""

    sample_id: str
    split: Split
    row: PageRow | None  # None for fixtures
    boxes: tuple[Box, ...]
    fixture_image: Path | None = None


def parse_panels(panels_json: str) -> list[Box]:
    """Boxes of a ``PanelsJson`` value (``[{"order", "box": {x, y, width, height}, ...}]``)."""
    boxes: list[Box] = []
    for item in json.loads(panels_json):
        box = Box.model_validate(item["box"])
        if box.width > 0 and box.height > 0:
            boxes.append(box)
    return boxes


CONTAINED = 0.9  # a panel with this share of its area inside another is an inset, not a clash


def partial_overlap(boxes: Sequence[Box]) -> float:
    """Largest share of the smaller panel's area that another panel covers, insets excluded.

    A panel lying (almost) entirely inside another is a legitimate inset and is ignored. What is
    left, two panels crossing each other's edges, is what a bad pseudo-label looks like.
    """
    worst = 0.0
    for i, a in enumerate(boxes):
        for b in boxes[i + 1 :]:
            w = min(a.x + a.width, b.x + b.width) - max(a.x, b.x)
            h = min(a.y + a.height, b.y + b.height) - max(a.y, b.y)
            if w > 0 and h > 0:
                share = w * h / min(a.width * a.height, b.width * b.height)
                if share < CONTAINED:
                    worst = max(worst, share)
    return worst


def clamped(box: Box) -> Box:
    x0, y0 = max(0.0, box.x), max(0.0, box.y)
    x1, y1 = min(1.0, box.x + box.width), min(1.0, box.y + box.height)
    return Box(x=x0, y=y0, width=x1 - x0, height=y1 - y0)


def to_yolo_line(box: Box) -> str:
    """``class x_center y_center width height``, normalized and clamped to the page."""
    c = clamped(box)
    return f"0 {c.x + c.width / 2:.6f} {c.y + c.height / 2:.6f} {c.width:.6f} {c.height:.6f}"


def harness_labels(boxes: Sequence[Box]) -> str:
    """The evaluation harness's ``.labels.json`` (see labels.py), for the test pages."""
    document = {
        "version": 1,
        "reading_direction": "ltr",
        "verified": True,
        "tags": ["exported"],
        "notes": "",
        "panels": [clamped(b).model_dump() for b in boxes],
    }
    return json.dumps(document, indent=2) + "\n"


def natural_key(name: str) -> list[object]:
    return [int(t) if t.isdigit() else t.lower() for t in _NUMBER.split(name)]


def cbz_pages(archive: zipfile.ZipFile) -> list[str]:
    """Image entries of a CBZ in reading order (natural sort of the path)."""
    names = [
        i.filename
        for i in archive.infolist()
        if not i.is_dir()
        and PurePosixPath(i.filename).suffix.lower() in IMAGE_SUFFIXES
        and not PurePosixPath(i.filename).name.startswith(".")
        and "__MACOSX" not in i.filename
    ]
    return sorted(names, key=natural_key)


def resolve_book(file_name: str, root: Path | None) -> Path:
    path = Path(file_name)
    return path if path.is_absolute() or root is None else root / path


def reject_reason(row: PageRow, settings: ExportSettings, boxes: Sequence[Box]) -> str | None:
    if row.file_is_missing:
        return "file-missing"
    if row.whole_page_fallback:
        return "whole-page-fallback"
    if len(boxes) < settings.min_panels:
        return "too-few-panels"
    if partial_overlap(boxes) > settings.max_overlap:
        return "partially-overlapping-panels"
    return None


def split_groups(
    pool: Sequence[PageRow], *, val_fraction: float, seed: int, max_group_share: float
) -> dict[str, Split]:
    """Assign whole volumes to train or val, so about ``val_fraction`` of the pages are val."""
    sizes = Counter(r.group for r in pool)
    total = sum(sizes.values())
    if total == 0:
        return {}
    biggest, count = sizes.most_common(1)[0]
    if count / total > max_group_share:
        msg = (
            f"volume {biggest!r} holds {count} of {total} pages ({count / total:.0%}), above "
            f"PANELS_EXPORT_MAX_GROUP_SHARE={max_group_share:.0%}: the split would be lopsided"
        )
        raise ValueError(msg)
    order = sorted(sizes)
    random.Random(seed).shuffle(order)  # noqa: S311  (reproducible split, not security)
    assignment: dict[str, Split] = {}
    val_pages = 0
    for group in order:
        if val_pages < val_fraction * total:
            assignment[group] = "val"
            val_pages += sizes[group]
        else:
            assignment[group] = "train"
    return assignment


def build_samples(
    rows: Iterable[PageRow], settings: ExportSettings
) -> tuple[list[Sample], Counter[str]]:
    """Filter the rows and decide every sample's split. The Counter reports what was dropped."""
    dropped: Counter[str] = Counter()
    accepted: list[tuple[PageRow, tuple[Box, ...]]] = []
    for row in rows:
        try:
            boxes = parse_panels(row.panels_json)
        except (ValueError, KeyError, TypeError, ValidationError):
            dropped["unreadable-panels-json"] += 1
            continue
        reason = reject_reason(row, settings, boxes)
        if reason:
            dropped[reason] += 1
        else:
            accepted.append((row, tuple(boxes)))

    test = [(r, b) for r, b in accepted if r.source == 1]
    test_groups = {r.group for r, _ in test}
    pool_all = [(r, b) for r, b in accepted if r.source == 0]
    pool = [(r, b) for r, b in pool_all if r.group not in test_groups]
    dropped["shares-volume-with-test"] += len(pool_all) - len(pool)

    assignment = split_groups(
        [r for r, _ in pool],
        val_fraction=settings.val_fraction,
        seed=settings.seed,
        max_group_share=settings.max_group_share,
    )
    pool.sort(key=lambda rb: (rb[0].book_id, rb[0].page))
    if settings.max_pages is not None and len(pool) > settings.max_pages:
        random.Random(settings.seed).shuffle(pool)  # noqa: S311
        dropped["over-max-pages"] += len(pool) - settings.max_pages
        pool = pool[: settings.max_pages]

    def sample(row: PageRow, boxes: tuple[Box, ...], split: Split) -> Sample:
        return Sample(f"{row.book_id}-p{row.page:04d}", split, row, boxes)

    samples = [sample(r, b, assignment[r.group]) for r, b in pool]
    samples += [sample(r, b, "test") for r, b in test]
    return samples, dropped


def fixture_samples(fixtures_dir: Path) -> list[Sample]:
    """Verified, hand-labelled fixture pages, which always go to the test split."""
    samples: list[Sample] = []
    for image in image_files(fixtures_dir) if fixtures_dir.is_dir() else []:
        labels = labels_path(image)
        if not labels.is_file():
            continue
        data = json.loads(labels.read_text())
        if not data.get("verified", False):
            continue
        boxes = tuple(Box.model_validate(p) for p in data["panels"])
        samples.append(Sample(f"fixture-{image.stem}", "test", None, boxes, image))
    return samples


def screen_archives(
    samples: Sequence[Sample], settings: ExportSettings
) -> tuple[list[Sample], Counter[str], dict[str, str]]:
    """Drop the pages of books whose CBZ no longer matches the database.

    A CBZ with a different page count than the analysis recorded may have gained or lost a page
    anywhere, which would put every later label on the wrong image, so its pages are not used.
    Returns the usable samples, the dropped count per reason and the reason per book.
    """
    inspected: dict[Path, tuple[str | None, int]] = {}
    problems: dict[str, str] = {}
    dropped: Counter[str] = Counter()
    kept: list[Sample] = []
    for sample in samples:
        row = sample.row
        if row is None:
            kept.append(sample)
            continue
        book = resolve_book(row.file_name, settings.books_root)
        if book not in inspected:
            inspected[book] = _inspect_archive(book, row.page_count)
        reason, count = inspected[book]
        if reason is None and not 0 <= row.page - (settings.page_base or 0) < count:
            reason = "page-outside-archive"
        if reason is None:
            kept.append(sample)
        else:
            dropped[reason] += 1
            problems[book.name] = reason
    return kept, dropped, problems


def _inspect_archive(book: Path, expected: int | None) -> tuple[str | None, int]:
    """The reason a book cannot be used (None when it can) and its image count."""
    if not book.is_file():
        return "cbz-missing", 0
    try:
        with zipfile.ZipFile(book) as archive:
            count = len(cbz_pages(archive))
    except (zipfile.BadZipFile, OSError):
        return "cbz-unreadable", 0
    if expected is not None and expected != count:
        return "page-count-mismatch", count
    return None, count


class ExportError(Exception):
    """A problem that makes the dataset untrustworthy: stop instead of skipping it."""


def _page_bytes(
    archives: dict[Path, tuple[zipfile.ZipFile, list[str]]], row: PageRow, settings: ExportSettings
) -> tuple[bytes, str]:
    book = resolve_book(row.file_name, settings.books_root)
    if book not in archives:
        if not book.is_file():
            msg = f"{book} does not exist (ComicBooks.FileName {row.file_name!r})"
            raise ExportError(msg)
        archive = zipfile.ZipFile(book)
        archives[book] = (archive, cbz_pages(archive))
    archive, names = archives[book]
    if row.page_count is not None and row.page_count != len(names):
        msg = f"{book.name}: database says {row.page_count} pages, the CBZ has {len(names)}"
        raise ExportError(msg)
    index = row.page - (settings.page_base or 0)
    if not 0 <= index < len(names):
        msg = f"{book.name}: page {row.page} is outside its {len(names)} pages"
        raise ExportError(msg)
    name = names[index]
    return archive.read(name), PurePosixPath(name).suffix.lower()


def write_dataset(samples: Sequence[Sample], settings: ExportSettings, *, force: bool) -> None:
    out = settings.output_dir
    if (out / "images").exists():
        if not force:
            msg = f"{out} already holds a dataset; use --force to replace it"
            raise ExportError(msg)
        shutil.rmtree(out / "images")
        shutil.rmtree(out / "labels", ignore_errors=True)
    for split in ("train", "val", "test"):
        (out / "images" / split).mkdir(parents=True)
        (out / "labels" / split).mkdir(parents=True)

    archives: dict[Path, tuple[zipfile.ZipFile, list[str]]] = {}
    manifest: list[dict[str, object]] = []
    try:
        for s in sorted(samples, key=lambda s: (s.split, s.sample_id)):
            if s.row is not None:
                data, suffix = _page_bytes(archives, s.row, settings)
            else:
                assert s.fixture_image is not None  # noqa: S101
                data, suffix = s.fixture_image.read_bytes(), s.fixture_image.suffix.lower()
            (out / "images" / s.split / f"{s.sample_id}{suffix}").write_bytes(data)
            lines = "\n".join(to_yolo_line(b) for b in s.boxes)
            (out / "labels" / s.split / f"{s.sample_id}.txt").write_text(lines + "\n")
            if s.split == "test":  # lets `python -m app.evaluation --corpus` score this folder
                (out / "images" / "test" / f"{s.sample_id}.labels.json").write_text(
                    harness_labels(s.boxes)
                )
            manifest.append(
                {
                    "id": s.sample_id,
                    "split": s.split,
                    "source": s.row.source if s.row else "fixture",
                    "book_id": s.row.book_id if s.row else "",
                    "page": s.row.page if s.row else "",
                    "group": s.row.group if s.row else "fixture",
                    "group_level": s.row.group_level if s.row else "fixture",
                    "service_version": s.row.service_version if s.row else "",
                    "panels": len(s.boxes),
                }
            )
    finally:
        for archive, _ in archives.values():
            archive.close()

    with (out / "manifest.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest[0]) if manifest else ["id"])
        writer.writeheader()
        writer.writerows(manifest)
    (out / "data.yaml").write_text(
        f"path: {out.resolve()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        "names:\n  0: panel\n"
    )


def fetch_rows(db_url: str, service_version: str | None) -> list[PageRow]:
    import psycopg  # noqa: PLC0415  (optional `export` group)

    with psycopg.connect(db_url) as conn:
        conn.read_only = True
        cursor = conn.execute(QUERY, {"version": service_version})
        return [
            PageRow(
                book_id=str(r[0]),
                page=int(r[1]),
                panels_json=str(r[2]),
                whole_page_fallback=bool(r[3]),
                service_version=str(r[4]),
                page_count=None if r[5] is None else int(r[5]),
                source=int(r[6]),
                file_name=str(r[7]),
                file_is_missing=bool(r[8]),
                series_key=r[9] or None,
                volume_year=r[10] or None,
            )
            for r in cursor.fetchall()
        ]


def summary(samples: Sequence[Sample], dropped: Counter[str]) -> str:
    per_split = Counter(s.split for s in samples)
    panels: defaultdict[str, int] = defaultdict(int)
    for s in samples:
        panels[s.split] += len(s.boxes)
    lines = [
        f"{split}: {per_split[split]} pages, {panels[split]} panels"
        for split in ("train", "val", "test")
    ]
    levels = Counter(s.row.group_level for s in samples if s.row and s.split != "test")
    lines.append(f"grouping of train/val pages: {dict(levels)}")
    lines += [f"dropped {n} ({why})" for why, n in dropped.most_common()]
    return "\n".join(lines)


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m app.evaluation.export_dataset",
        description="Export a YOLO panel-detection dataset from the reader database and CBZ files.",
    )
    p.add_argument("--dry-run", action="store_true", help="report the split, write nothing")
    p.add_argument("--force", action="store_true", help="replace an existing dataset folder")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        settings = ExportSettings()
    except ValidationError as error:
        print(f"Invalid PANELS_EXPORT_* settings:\n{error}", file=sys.stderr)
        return 2
    url = settings.db_url.get_secret_value()
    if not url:
        print("Set PANELS_EXPORT_DB_URL (a postgresql:// URL).", file=sys.stderr)
        return 2
    if settings.page_base is None:
        print(
            "Set PANELS_EXPORT_PAGE_BASE to 0 or 1: whether BookPagePanels.Page counts from the "
            "first image of the CBZ as 0 or as 1. Check one page by hand first.",
            file=sys.stderr,
        )
        return 2

    try:
        samples, dropped = build_samples(fetch_rows(url, settings.service_version), settings)
        total = sum(1 for s in samples if s.row)
        samples, archive_dropped, problems = screen_archives(samples, settings)
        dropped += archive_dropped
        lost = sum(archive_dropped.values())
        if total and lost / total > settings.max_archive_drop_share:
            msg = (
                f"{lost} of {total} pages ({lost / total:.0%}) are in books that do not match the "
                f"database ({dict(archive_dropped)}); check PANELS_EXPORT_PAGE_BASE and "
                "PANELS_EXPORT_BOOKS_ROOT before raising PANELS_EXPORT_MAX_ARCHIVE_DROP_SHARE"
            )
            raise ExportError(msg)
        if settings.fixtures_dir is not None:
            samples += fixture_samples(settings.fixtures_dir)
        print(summary(samples, dropped))
        for name, reason in sorted(problems.items())[:10]:
            print(f"  skipped book: {name} ({reason})")
        if len(problems) > 10:
            print(f"  ... and {len(problems) - 10} more books")
        if not args.dry_run:
            write_dataset(samples, settings, force=args.force)
            print(f"\nWrote {settings.output_dir} (data.yaml, manifest.csv)")
    except (ExportError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
