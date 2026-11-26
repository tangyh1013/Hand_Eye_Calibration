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
