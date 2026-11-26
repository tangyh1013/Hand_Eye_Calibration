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
- [ ] Generate new candidates, capture selection and routes with two-second dwells.
- [ ] Verify native images/path/coverage and activate the new local default.
- [ ] Verify the corresponding real conversion offline; no remote sync or hardware run.
