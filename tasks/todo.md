# Migration checklist

- [x] Inspect source workflow, SDK branch and local changes.
- [x] Switch local SDK to latest feature/odom_estimator and apply EEPROM commit.
- [x] Verify SDK camera and odometry tests; document unrelated missing friction asset in full gate.
- [x] Migrate calibration application with explicit sibling dependencies.
- [x] Add hardware EEPROM evidence and preserve source intrinsics per camera.
- [x] Generate local MuJoCo preview models and prepare native dependencies outside output.
- [x] Verify both optical plans, complete front physics, HTTP preview/cancellation and real read-only preflight.
- [x] Review changes and document commands, outcomes and limitations in docs/LOCAL_VALIDATION.md.
