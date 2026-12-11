# Training a panel detector on your own library

This is for a **personal** model: the reader's pages and the weights stay on your machine. The
repository is public, so none of the output below is ever committed (`samples/` is git-ignored).
If the weights are ever shared or served to others, revisit the licences in ADR 0002 first.

## What the export builds

`python -m app.evaluation.export_dataset` reads the reader's Postgres database (`BookPagePanels`
joined to `ComicBooks`), takes each page image out of its CBZ, and writes a YOLO dataset with one
class, `panel`:

```
samples/dataset/
  data.yaml  manifest.csv
  images/{train,val,test}/<book id>-p<page>.<ext>
  labels/{train,val,test}/<book id>-p<page>.txt     # class x_center y_center width height, 0-1
```

| Split | Pages |
|---|---|
| `test` | `Source = 1` (corrected by a person) and the verified pages in `tests/fixtures` |
| `train`, `val` | `Source = 0` (panels produced by this service): **pseudo-labels** |

* A model trained on `Source = 0` imitates the pipeline that labelled it. It only goes beyond it
  once corrected pages (`Source = 1`) are added to training, so grow that set before retraining and
  keep a part of it as the test set.
* Train and val are split **by volume** (`SeriesKey` plus `VolumeYear`; the series, then the book,
  when those are empty), never by page. A volume that holds a test page is excluded from train and
  val. `manifest.csv` records which grouping level each page used.
* Pages are dropped when the file is missing, the detector fell back to the whole page, fewer
  than `PANELS_EXPORT_MIN_PANELS` panels were found, panels overlap each other by more than
  `PANELS_EXPORT_MAX_OVERLAP`, or the JSON cannot be read. The summary lists each reason.
* The export stops with an error, instead of skipping, when the CBZ is missing, its page count
  differs from the database, or a page lies outside the archive.

## Running it

1. Copy the `PANELS_EXPORT_*` block of `.env.example` into `.env`. `PANELS_EXPORT_PAGE_BASE` has
   no default: open one page of a book by hand and decide whether `Page` counts from 0 or 1.
2. `uv run --group export python -m app.evaluation.export_dataset --dry-run` prints the split and
   what was dropped. Run it without `--dry-run` to write the dataset (`--force` replaces one).
3. Look at a few images beside their labels before training.

The database connection is read-only.
