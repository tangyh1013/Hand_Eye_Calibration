# Standalone joint camera calibration

## Authorized scope

Move the camera calibration application from the local `eno-navigation-cpp`
snapshot into this project, retaining its front/rear four-camera workflow,
12 stations and 96 measured waist poses. Reuse navigation motion, data service,
camera transport and MuJoCo adapters from the sibling project. Use the sibling
SDK on `feature/odom_estimator` with the original EEPROM reader commit applied.
Only local files and local simulation are in scope; no connection or changes to
10.46.106.107 and no real robot motion during development.

## Ownership and layout

- `joint_calibration/`: application, configs, solver, SDK/simulation integration,
  web interface, deterministic source assets and focused tests.
- `real/Head_Chassis_calibration/run.sh`: hardware preflight and interactive UI.
- `sim/Head_Chassis_calibration/run.sh`: simulation UI and explicit batch mode.
- `output/joint_calibration/`: generated scenes, sessions, images, telemetry,
  calibration results, build reports and validation artifacts.
- Sibling `eno-navigation-cpp`: shared native MoveToPose, localization, runtime,
  SDK adapter and simulation camera transport; no copied motion algorithms.
- Sibling `stark_sdk_py`: controller lifecycle, wheel odometry, robot model,
  camera catalog and CRC-validated factory intrinsics.

Default dependencies are siblings; `ENO_NAVIGATION_ROOT`, `SDK_ROOT` and
`SDK_PYTHON` are explicit overrides. Startup does not install, rebuild, or execute
real motion automatically. Hardware capture starts only through the existing
UI readiness/start path. Outputs never go in `real/` or `sim/`.

## Invariants

Preserve reference safety limits, Hold gates, cancellation/shutdown, exposure
timestamps and stationarity gates. All four physical channels must be distinct
and explicitly mapped. Unbound front chassis cameras block real calibration.
Hardware uses per-camera EEPROM intrinsics and records their provenance; the
common rectified canvas is retained for the existing solver. Generated simulation
models are identified as generated models, not the unavailable frozen archive.

## Acceptance

1. SDK EEPROM parser/catalog tests pass on the odometry branch; odometry changes
   remain intact and user untracked SDK projects are preserved.
2. Migrated imports resolve locally; shared functions resolve in the sibling nav
   project; paths work without the old navigation camera_calibration directory.
3. Hardware read-only preflight reports real missing hardware and mapping issues.
   Mock-backed tests cover capture, controller lifecycle, cancellation and clocks.
4. Simulation produces actual MuJoCo images, detected checkerboard corners,
   measured-state records and fit/validation reports. Physical SDK simulation is
   tested where this workstation supports its native dependencies; limitations
   are reported without substituting truth for observations.
5. Run commands, calibration scope, dependency versions and validation evidence
   are documented. Raw generated results remain ignored under output.

## Implementation order

SDK merge and tests; package migration and sibling path wiring; EEPROM evidence
and rectification; generated preview scenes and native dependency build; focused
regressions, real preflight and simulation; final review and run documentation.
