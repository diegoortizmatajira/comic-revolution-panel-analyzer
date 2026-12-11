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

## Ideas, in order of risk

1. ~~Compute `FrameLines` once per analysis and reuse it in edge snapping.~~ Done, see above.
2. Serve `_slanted_lines` from the same Hough pass, if the results stay identical.
3. Run Hough on a downscaled page or with a coarser angle step. This can change detections: check
   it with `python -m app.evaluation` against `docs/evaluation/baseline.json` first.
