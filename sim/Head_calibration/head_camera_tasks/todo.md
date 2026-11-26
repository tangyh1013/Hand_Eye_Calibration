# Right-arm head-camera calibration

- [x] Nominal fixed-camera scene and actual fisheye preview verified.
- [x] Right-arm candidate search and coverage-driven selection completed.
- [x] Start, transitions and return sampled for collisions and joint bounds.
- [x] More than 30 fitting images plus independent hold-out images detected.
- [x] Actual coverage masks, corner coverage, report and replay generated.
- [x] Only right-arm joints move; waist/head/left arm remain fixed.
- [x] Documentation and runtime checks complete.

Result: 160 fitting stops and 12 hold-outs, 774.57 s. Reopened-scene verification
checked 4,681 path samples and all 344 native images (88 corners each). Board
union is 87.55% / 87.73%; corner-hull union is 52.59% / 50.25%. The live viewer
displays both and switches heatmaps with C. Sixteen regression tests pass.

## J6 +22-degree constrained replanning (2026-11-26)

- [x] Enforce the limit in search, refinement, paths and capped replay manifests.
- [x] Generate new candidates, capture selection and routes with two-second dwells.
- [x] Verify native images/path/coverage and activate the new local default.
- [x] Verify the corresponding real conversion offline; no remote sync or hardware run.

Current result: 105 fitting + 12 held-out stops, 641.08 s in simulation. J6
maximum 21.569216 degrees under the 22-degree cap; negative bound unchanged.
Reopened-scene verification passed 3,800 path samples and 234 native images.
Board union: 88.0058% / 88.1519%; corner hull: 48.7254% / 47.0148%.
Default XML pose rounding moved one marginal capture across the 8 px boundary;
body/camera poses now serialize with 17 significant digits, protected by a
regression. Preserve the earlier XML and manifest in serialization_evidence.
Real offline replay wrote all 117 two-second stable windows; nominal half-speed
duration 1,048.07 s. Nothing was executed on hardware or synchronized remotely.
