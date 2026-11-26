# Right-arm target trajectory for fixed head cameras

User request: move only the right arm with the photographed Q12-100-6 palm-side
holder, maximizing cumulative image coverage for fixed head-camera calibration.
Use the supplied 161/129/197 degree H/V/D FOV. Preserve the left arm, waist and
head at SDK pose2. Produce actual MuJoCo images and a replay, not robot commands.

## Assumptions to record in outputs

- Start with both front CMOS frames already in the SDK URDF. Optical forward is
  housing +X; image right is -Y and image down is -Z. Neither camera tracks the board.
- Ray/mesh diagnosis: both CMOS origins are 19.99 mm inside the unperforated head
  visual mesh. The nominal entrance pupil is shifted 22 mm along housing +X,
  2 mm outside that surface, with unchanged rigid orientation. This fixed offset
  is explicitly unmeasured; body/hand/fixture occlusion checks remain enabled.
- Resolution is 1632x1264, confirmed by the user. The three FOVs
  define a nominal radial fisheye approximation, not measured intrinsic parameters.
- Target/holder geometry comes from photo_palm_holder_v2. Its mounting transform
  remains an estimate. Head-camera geometry likewise needs real calibration.
- Board 100x100 mm, 12x9 squares, 6 mm pitch; all 88 inner corners required.
- Coverage is the union of visible white-board and pattern pixels across fitting
  images, excluding the grey holder. Corner-hull coverage is reported separately.
  Hold-out images do not contribute. Maximize coverage without asserting a global optimum.

## Implementation order and acceptance

1. Build head-camera scene and renderer on the photographed assembly. Freeze the
   left arm structurally; only seven right-arm joints remain. Verify rigid camera
   axes and fisheye projection at H/V/D image boundaries; render initial image.
2. Search collision-free right-arm poses with adequate projected corner spacing,
   front-facing target, full image boundary and unobstructed corners. Select more
   than 30 images by marginal coverage and pose diversity, and additional held-out
   views. Keep hands and both holders present for all geometry checks.
   After global Sobol sampling, perturb verified capture poses at multiple joint
   scales to recover gaps in the finite global search. Rank candidates against
   the accumulated approximate footprints, not the rendered masks: mixing those
   two representations repeatedly favors unfillable holder/rounding slivers.
   Only native rendered masks contribute to displayed coverage statistics.
3. Connect poses from and back to pose2 with bounded quintic interpolation and
   collision-sampled transitions. Visibility is required at capture stops; transit
   is allowed outside the camera view. Export right-arm-only joint names/values.
4. Render/detect every capture and measure actual segmentation union. Recheck all
   path samples and fixed bodies, save coverage heatmaps, contact assumptions,
   source hashes and a validation report. Display a replay with live head images
   and pixel-count coverage heatmaps (grey unobserved, red/yellow/green increasing
   observations), updated only at completed fitting capture stops.
   Save each capture's pose, images and hashes immediately so a long render job
   can resume by verifying its completed observations instead of starting over.

The scene and planner live in sim/Head_calibration. The matching right-arm
adapter now lives in real/Head_calibration; this workflow only validates its
conversion offline and does not execute hardware commands.
Root tasks files have pre-existing user deletions, so planning notes live here.

## 2026-11-26: replan with J6 capped during search

The requested link6 is `arm_link6_r`, driven by `arm_j6_r` about its local Y
axis. Cap its positive planning angle at 22 degrees (0.3839724354 rad), retaining
the existing negative bound and the other joint/collision/visibility constraints.
Work locally only; no robot execution or remote synchronization.

1. Apply the cap in the shared scene checker before candidate sampling, cache
   reuse, local refinement, RRT connection and final path validation. Regression
   tests must reject a formerly valid 23.1-degree capture and a capped manifest
   that includes out-of-envelope targets. Preserve two-second capture dwells.
2. Build a constrained candidate pool, rerun coverage-driven selection and route
   generation, and render fresh native images into a new artifact directory.
   Keep the previous 158-point filtered plan for comparison.
3. Verify every connection and image, compare per-camera board/corner coverage,
   select the verified new default, and check the real adapter offline. Update
   the viewer preview, commands and measured results. No hardware validation is
   implied by the geometry checks.
