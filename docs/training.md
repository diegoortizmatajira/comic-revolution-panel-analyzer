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
  than `PANELS_EXPORT_MIN_PANELS` panels were found, panels partially overlap each other (more than
  `PANELS_EXPORT_MAX_OVERLAP` of the smaller one, but not an inset lying inside another panel), or the JSON cannot be read. The summary lists each reason.
* Books are skipped, and listed in the summary, when the CBZ is missing or unreadable, its page
  count differs from the database (a page may have been added or removed, which would shift every
  label after it) or a page lies outside the archive. The export aborts instead when more than
  `PANELS_EXPORT_MAX_ARCHIVE_DROP_SHARE` of the pages are lost: that points to a wrong
  `PANELS_EXPORT_PAGE_BASE` or `PANELS_EXPORT_BOOKS_ROOT`, not to a few edited books.

## Running it

1. Copy the `PANELS_EXPORT_*` block of `.env.example` into `.env`. `PANELS_EXPORT_PAGE_BASE` has
   no default: open one page of a book by hand and decide whether `Page` counts from 0 or 1.
2. `uv run --group export python -m app.evaluation.export_dataset --dry-run` prints the split and
   what was dropped. Run it without `--dry-run` to write the dataset (`--force` replaces one).
3. Look at a few images beside their labels before training.

The database connection is read-only.

## Training

Folders (all git-ignored):

| What | Where |
|---|---|
| Exported dataset | `samples/dataset/` |
| Training runs: logs, curves, checkpoints | `samples/training/<run>/` |
| Pretrained starting weights | `models/pretrained/yolov8n.pt` (you put it there) |
| Finished model | `models/<run>.onnx` |

1. Get the starting weights once: `uv run --group train python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')"`
   downloads `yolov8n.pt` into the current folder; move it to `models/pretrained/`.
2. `uv run --group train python -m app.evaluation.train_detector --dry-run` checks the inputs and
   prints the settings. Without `--dry-run` it trains, exports the best checkpoint to ONNX
   (`imgsz` square, static shape, the layout `PANELS_ML_OUTPUT_FORMAT=yolov8` reads) and copies it
   to `PANELS_TRAIN_OUTPUT_DIR`. Defaults fit an 8 GB GPU: `PANELS_TRAIN_BATCH=32`, 640 px.
3. Score it against the held-out pages. The export also writes `.labels.json` files next to the
   test images, so the harness reads that folder directly:

   ```
   uv run --group ml python -m app.evaluation --corpus samples/dataset/images/test \
     --ml-model models/<run>.onnx --detector ml --detector hybrid
   ```

   Run the same command with the Inkwell model to compare. Treat differences of a few points as
   noise: the test set is small.

Only the `train` and `export` groups need PyTorch and psycopg; the service never imports them.
