#!/usr/bin/env bash
# Explicit preparation only; normal real/sim startup never invokes this build.
set -euo pipefail
project="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
nav="${ENO_NAVIGATION_ROOT:-$(dirname -- "$project")/eno-navigation-cpp}"
test -f "$nav/CMakeLists.txt"
cmake -S "$nav" -B "$nav/build" \
  -DENO_BUILD_PLANNER_WORKERS=OFF -DENO_BUILD_GLOBAL_MAP=OFF \
  -DENO_BUILD_CAMERA_PERCEPTION=ON -DENO_BUILD_DATA_SERVICE_TESTS=ON \
  -DENO_BUILD_SDKPY_ADAPTER=ON -DENO_BUILD_NAVIGATION_ADAPTER=OFF \
  -DCMAKE_SHARED_LINKER_FLAGS=-Wl,--disable-new-dtags \
  -DENO_SDKPY_OUTPUT_DIR="$nav/adapters/sdkpy/build" "$@"
cmake --build "$nav/build" --parallel 4 --target \
  autodocking_api eno_native_config eno_data_services eno_data_service_test calibration_station_api perception_api
ctest --test-dir "$nav/build" -R data_service --output-on-failure
