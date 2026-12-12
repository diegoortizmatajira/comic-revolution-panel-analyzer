# Performance

Where the time of an analysis goes, and how to measure it. Tracked in
[#16](https://github.com/diegoortizmatajira/comic-revolution-panel-analyzer/issues/16).

## Measuring

Set `PANELS_PROFILING=true` (README, "Profiling"). Every analyze request then logs an
`analysis_profile` event and answers with a `Server-Timing` header: the milliseconds of each
stage, with nested stages named by path (`detect.projection.frame_lines.hough`). A parent includes
its children. The stages are marked in the code with `with stage("name"):`
(`app/core/profiling.py`); outside a profiled request that is a no-op.

To profile without a server, run the analyzer on a set of pages inside `profiled(True)` and add up
`profile.stages_ms`:

```python
from app.core.profiling import profiled

with profiled(True) as profile:
    container.analyzer.analyze(image, ReadingDirection.LTR)
print(profile.stages_ms, profile.total_ms)
```

Warm the model up first (`detect.ml.load` is paid by the first request only), and measure on real
pages: the fixtures are smaller than a scanned page, and most stages grow with the pixel count.

## Findings (2026-12-11)

Hybrid detector (`panels-full.onnx`), edge snapping and caption claiming on, 16 real pages
(4.3 Mpx on average, 1.4 to 5.9), mean 1498 ms per page:

| Stage | mean ms | share |
|---|---|---|
| `cv2.HoughLinesP` in projection's `FrameLines.find` | 311 | 20% |
| `cv2.HoughLinesP` in edge-snap `_slanted_lines` | ~410 | 27% |
| `cv2.HoughLinesP` in edge-snap `normalize_unframed` (a second `FrameLines.find`) | 313 | 21% |
| projection `content_mask` | 175 | 12% |
| projection `cuts` | 85 | 6% |
| edge-snap `contrast_mask` | 65 | 4% |
| `caption-claim` | 60 | 4% |
| ML inference | 14 | 1% |

- The Hough line search is about 68% of a request. Canny (1.7 ms) and the edge `grow` loop
  (under 1 ms) cost nothing.
- `FrameLines.find(page)` runs twice per analysis with the same parameters, so one of the two
  runs (about 20% of the request) is redundant.
- The ML model is not the bottleneck: the weights load in about 28 ms on the first request and
  inference takes about 14 ms.

## Done

- **Frame lines are found once per analysis (#16, step 1).** `PanelAnalyzer.analyze` opens
  `shared_frame_lines()` (`app/services/detection/frames.py`), so `FrameLines.find` answers the
  edge-snap refiner from what the projection detector already found. The cache lives only inside
  that block, is keyed by search parameters, and answers only for the same page object, so a
  caller that does not open the block behaves as before. The output is identical (tests compare
  it with and without sharing); mean time on the same 16 pages went from 1498 ms to 1102 ms,
  `normalize_unframed` from 313 ms to about 0.

- **Slanted lines are searched on a downscaled page (#16, step 2).** Sharing one Hough pass
  between `FrameLines.find` and `EdgeSnapRefiner._slanted_lines` is not possible: they use other
  thresholds, minimum lengths and gaps, and OpenCV's probabilistic Hough removes pixels as it
  extracts lines, so none of 16 real pages gave the same segments from one pass. Instead the
  slanted search now runs on the page scaled to `slant_search_width` (640 px; 0 = full size), with
  votes and gap scaled with it; the lines come back in page pixels. `edge-snap` is version 6.
  - Cost: the search went from about 404 ms to 81 ms per page (16 real pages, 4.3 Mpx on
    average); the whole request from 1102 ms to 776 ms (1498 ms before step 1).
  - Results: the evaluation corpus (`--refine-edges --claim-captions`, hybrid, 37 pages) gives
    the same output with and without it. On 90 pages sampled from a personal library, 11 pages
    (12%) get a different top or bottom edge on at least one panel (largest shifts 89, 77, 41
    px; 4 of the 11 above 30 px). The largest ones are on slanted or overlapping layouts and
    neither answer is clearly better when viewed. The refiner can move an edge by at most 4% of
    the page height, which bounds the difference.
- **`content_mask` looks the squared colour distance up per channel (#16).** The distance to the
  page colour is a sum of per-channel terms, so each one comes from a 256-entry table and the sum
  is compared with the squared tolerance: no float copy of the page and no square root. The mask is
  bit-for-bit identical to the old `np.linalg.norm` one (1050 page, tolerance and border
  combinations checked, and a regression test). The stage went from about 175 ms to 26 ms per
  page; the whole request from 776 ms to about 702 ms.

## Ideas, in order of risk

1. ~~Compute `FrameLines` once per analysis and reuse it in edge snapping.~~ Done.
2. ~~Serve `_slanted_lines` from the same Hough pass.~~ Not possible with identical results; done
   with a downscaled search instead (see above).
3. Run the projection detector's `FrameLines.find` on a downscaled page too (about 300 ms per
   page, now the largest single cost). Same kind of trade: check it with `python -m
   app.evaluation` against `docs/evaluation/baseline.json`, and look at the pages that change.
