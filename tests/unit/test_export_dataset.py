import io
import json
import zipfile
from pathlib import Path

import pytest
from app.evaluation import export_dataset as ed
from app.evaluation.export_dataset import (
    Box,
    ExportError,
    ExportSettings,
    PageRow,
    build_samples,
    cbz_pages,
    fixture_samples,
    natural_key,
    parse_panels,
    partial_overlap,
    screen_archives,
    split_groups,
    to_yolo_line,
    write_dataset,
)
from app.evaluation.labels import discover

from tests.conftest import make_page


def panels(*boxes: tuple[float, float, float, float]) -> str:
    return json.dumps(
        [
            {"order": i, "box": {"x": x, "y": y, "width": w, "height": h}, "confidence": 0.9}
            for i, (x, y, w, h) in enumerate(boxes, 1)
        ]
    )


TWO = panels((0.05, 0.05, 0.4, 0.4), (0.5, 0.05, 0.45, 0.4))


def row(
    book: str = "b1",
    page: int = 1,
    *,
    source: int = 0,
    series: str | None = "S",
    year: str | None = "1950",
    pj: str = TWO,
    **kw: object,
) -> PageRow:
    values: dict[str, object] = {
        "book_id": book,
        "page": page,
        "panels_json": pj,
        "whole_page_fallback": False,
        "service_version": "v1",
        "page_count": None,
        "source": source,
        "file_name": f"{book}.cbz",
        "file_is_missing": False,
        "series_key": series,
        "volume_year": year,
    }
    values.update(kw)
    return PageRow(**values)  # type: ignore[arg-type]


def settings(tmp_path: Path, **kw: object) -> ExportSettings:
    values: dict[str, object] = {
        "output_dir": tmp_path / "ds",
        "books_root": tmp_path,
        "page_base": 0,
        "fixtures_dir": None,
        "max_group_share": 1.0,
    }
    values.update(kw)
    return ExportSettings(_env_file=None, **values)  # type: ignore[arg-type]


def make_cbz(path: Path, count: int) -> None:
    with zipfile.ZipFile(path, "w") as z:
        for i in range(count, 0, -1):  # written out of order on purpose
            z.writestr(f"pages/{i}.png", make_page([(40, 40, 300, 300)]))
        z.writestr("pages/notes.txt", "x")
        z.writestr("__MACOSX/1.png", "x")


def test_parse_and_yolo_conversion() -> None:
    [a, b] = parse_panels(TWO)
    assert to_yolo_line(a) == "0 0.250000 0.250000 0.400000 0.400000"
    assert b.width == pytest.approx(0.45)
    # a box poking out of the page is clamped
    assert (
        to_yolo_line(Box(x=0.8, y=0, width=0.4, height=1))
        == "0 0.900000 0.500000 0.200000 1.000000"
    )


def test_insets_are_not_overlaps() -> None:
    inset = parse_panels(panels((0, 0, 1, 0.5), (0.1, 0.1, 0.3, 0.2)))  # fully inside the first
    assert partial_overlap(inset) == 0
    nearly = parse_panels(panels((0, 0, 1, 0.5), (0.1, 0.46, 0.3, 0.2)))  # edge crossing, 20% in
    assert partial_overlap(nearly) == pytest.approx(0.2)


def test_overlap_measures_share_of_the_smaller_panel() -> None:
    assert partial_overlap(parse_panels(TWO)) == 0
    stacked = parse_panels(panels((0, 0, 1, 0.5), (0, 0.4, 1, 0.5)))
    assert partial_overlap(stacked) == pytest.approx(0.2)


def test_natural_page_order_and_junk_is_ignored(tmp_path: Path) -> None:
    make_cbz(tmp_path / "a.cbz", 11)
    with zipfile.ZipFile(tmp_path / "a.cbz") as z:
        names = cbz_pages(z)
    assert names[:3] == ["pages/1.png", "pages/2.png", "pages/3.png"]
    assert names[-1] == "pages/11.png"
    assert len(names) == 11
    assert natural_key("p10") > natural_key("p9")


def test_group_falls_back_from_volume_to_series_to_book() -> None:
    assert row().group == "S|1950"
    assert row(year=None).group == "S"
    assert row(series=None, year=None).group == "book:b1"
    assert row(series=None, year=None).group_level == "book"


def test_rows_are_filtered(tmp_path: Path) -> None:
    rows = [
        row("a", 1),
        row("a", 2, whole_page_fallback=True),
        row("a", 3, file_is_missing=True),
        row("a", 4, pj="[]"),
        row("a", 5, pj=panels((0, 0, 1, 0.5), (0, 0.2, 1, 0.5))),
        row("a", 6, pj="not json"),
    ]
    samples, dropped = build_samples(rows, settings(tmp_path))
    assert [s.sample_id for s in samples] == ["a-p0001"]
    assert dict(dropped) == {
        "whole-page-fallback": 1,
        "file-missing": 1,
        "too-few-panels": 1,
        "partially-overlapping-panels": 1,
        "unreadable-panels-json": 1,
        "shares-volume-with-test": 0,
    }


def test_volumes_with_test_pages_stay_out_of_train_and_val(tmp_path: Path) -> None:
    rows = [row("a", 1, year="1950"), row("b", 1, year="1950", source=1), row("c", 1, year="1960")]
    samples, dropped = build_samples(rows, settings(tmp_path))
    by_id = {s.sample_id: s.split for s in samples}
    assert by_id["b-p0001"] == "test"
    assert "a-p0001" not in by_id  # same volume as a test page
    assert by_id["c-p0001"] in {"train", "val"}
    assert dropped["shares-volume-with-test"] == 1


def test_split_keeps_volumes_whole_and_is_reproducible() -> None:
    pool = [row(f"b{i}", p, year=str(1940 + i)) for i in range(10) for p in range(3)]
    first = split_groups(pool, val_fraction=0.2, seed=1, max_group_share=1.0)
    assert first == split_groups(pool, val_fraction=0.2, seed=1, max_group_share=1.0)
    assert sorted(first.values()).count("val") == 2  # 2 of 10 volumes, 6 of 30 pages
    assert first != split_groups(pool, val_fraction=0.2, seed=2, max_group_share=1.0)


def test_lopsided_volume_is_refused() -> None:
    pool = [row("a", p) for p in range(8)] + [row("b", 1, year="1960")]
    with pytest.raises(ValueError, match="lopsided"):
        split_groups(pool, val_fraction=0.1, seed=1, max_group_share=0.5)
    assert split_groups([], val_fraction=0.1, seed=1, max_group_share=0.5) == {}


def test_max_pages_caps_the_pool(tmp_path: Path) -> None:
    rows = [row(f"b{i}", 1, year=str(1940 + i)) for i in range(10)]
    samples, dropped = build_samples(rows, settings(tmp_path, max_pages=4))
    assert len(samples) == 4
    assert dropped["over-max-pages"] == 6


def test_writes_dataset_with_the_right_page(tmp_path: Path) -> None:
    make_cbz(tmp_path / "a.cbz", 3)
    make_cbz(tmp_path / "t.cbz", 3)
    s = settings(tmp_path)
    samples, _ = build_samples(
        [row("a", 2, page_count=3), row("t", 0, source=1, year="1960", page_count=3)], s
    )
    write_dataset(samples, s, force=False)
    out = s.output_dir
    test_image = next((out / "images" / "test").glob("*.png"))
    assert test_image.name == "t-p0000.png"
    assert test_image.read_bytes().startswith(b"\x89PNG")
    label = (out / "labels" / "test" / "t-p0000.txt").read_text().splitlines()
    assert label == [
        "0 0.250000 0.250000 0.400000 0.400000",
        "0 0.725000 0.250000 0.450000 0.400000",
    ]
    assert "names:\n  0: panel" in (out / "data.yaml").read_text()
    assert (out / "manifest.csv").read_text().splitlines()[0].startswith("id,split,source")
    with pytest.raises(ExportError, match="already holds"):
        write_dataset(samples, s, force=False)
    write_dataset(samples, s, force=True)


def test_page_base_one_shifts_the_index(tmp_path: Path) -> None:
    make_cbz(tmp_path / "a.cbz", 3)
    s1 = settings(tmp_path, page_base=1)
    samples, _ = build_samples([row("a", 3)], s1)
    write_dataset(samples, s1, force=False)  # page 3 of 3 is valid only when counting from 1
    s0 = settings(tmp_path, output_dir=tmp_path / "other")
    with pytest.raises(ExportError, match="outside"):
        write_dataset(samples, s0, force=False)


@pytest.mark.parametrize(
    ("page", "kw", "message"),
    [
        (1, {"file_name": "missing.cbz"}, "does not exist"),
        (1, {"page_count": 7}, "database says 7 pages"),
        (9, {}, "outside"),
    ],
)
def test_inconsistent_data_stops_the_export(
    tmp_path: Path, page: int, kw: dict[str, object], message: str
) -> None:
    make_cbz(tmp_path / "a.cbz", 3)
    s = settings(tmp_path)
    samples, _ = build_samples([row("a", page, **kw)], s)  # type: ignore[arg-type]
    with pytest.raises(ExportError, match=message):
        write_dataset(samples, s, force=False)


def test_fixtures_go_to_test_when_verified(tmp_path: Path) -> None:
    fx = tmp_path / "fx"
    fx.mkdir()
    for stem, verified in (("good", True), ("draft", False)):
        (fx / f"{stem}.png").write_bytes(make_page([(40, 40, 300, 300)]))
        (fx / f"{stem}.labels.json").write_text(
            json.dumps(
                {
                    "version": 1,
                    "verified": verified,
                    "panels": [{"x": 0.1, "y": 0.1, "width": 0.5, "height": 0.5}],
                }
            )
        )
    (fx / "nolabels.png").write_bytes(io.BytesIO(b"x").getvalue())
    [only] = fixture_samples(fx)
    assert (only.sample_id, only.split) == ("fixture-good", "test")
    s = settings(tmp_path)
    write_dataset([only], s, force=False)
    assert (s.output_dir / "images" / "test" / "fixture-good.png").is_file()
    assert fixture_samples(tmp_path / "nowhere") == []


def test_test_pages_also_get_harness_labels(tmp_path: Path) -> None:
    make_cbz(tmp_path / "t.cbz", 3)
    s = settings(tmp_path)
    samples, _ = build_samples([row("t", 0, source=1, year="1960")], s)
    write_dataset(samples, s, force=False)
    [page] = discover([s.output_dir / "images" / "test"])
    assert len(page.panels) == 2


def test_page_base_is_read_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PANELS_EXPORT_PAGE_BASE", "1")
    assert ExportSettings(_env_file=None).page_base == 1
    monkeypatch.setenv("PANELS_EXPORT_PAGE_BASE", "")
    assert ExportSettings(_env_file=None).page_base is None
    monkeypatch.setenv("PANELS_EXPORT_PAGE_BASE", "2")
    with pytest.raises(ValueError, match="page_base"):
        ExportSettings(_env_file=None)


def test_books_that_do_not_match_the_database_are_skipped(tmp_path: Path) -> None:
    make_cbz(tmp_path / "ok.cbz", 3)
    make_cbz(tmp_path / "grew.cbz", 4)  # the database recorded 3 pages
    (tmp_path / "bad.cbz").write_bytes(b"not a zip")
    rows = [
        row("ok", 1, page_count=3),
        row("ok", 7, page_count=3),  # outside the archive
        row("grew", 1, page_count=3),
        row("gone", 1, page_count=3),
        row("bad", 1, page_count=3),
    ]
    s = settings(tmp_path)
    samples, _ = build_samples(rows, s)
    kept, dropped, problems = screen_archives(samples, s)
    assert [x.sample_id for x in kept] == ["ok-p0001"]
    assert dict(dropped) == {
        "page-outside-archive": 1,
        "page-count-mismatch": 1,
        "cbz-missing": 1,
        "cbz-unreadable": 1,
    }
    assert problems["grew.cbz"] == "page-count-mismatch"
    write_dataset(kept, s, force=False)  # nothing left that can fail


def test_main_aborts_when_too_many_pages_are_lost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    make_cbz(tmp_path / "ok.cbz", 3)
    rows = [row("ok", 1, page_count=3), row("gone", 1, page_count=3), row("gone", 2, page_count=3)]
    monkeypatch.setattr(ed, "fetch_rows", lambda *_: rows)
    for key, value in {
        "DB_URL": "postgresql://x",
        "PAGE_BASE": "0",
        "BOOKS_ROOT": str(tmp_path),
        "OUTPUT_DIR": str(tmp_path / "ds"),
        "FIXTURES_DIR": "",
        "MAX_GROUP_SHARE": "1",
    }.items():
        monkeypatch.setenv(f"PANELS_EXPORT_{key}", value)
    assert ed.main(["--dry-run"]) == 1
    assert "do not match the database" in capsys.readouterr().err
    monkeypatch.setenv("PANELS_EXPORT_MAX_ARCHIVE_DROP_SHARE", "0.9")
    assert ed.main(["--dry-run"]) == 0
    assert "skipped book: gone.cbz (cbz-missing)" in capsys.readouterr().out
