import os
from pathlib import Path
import sys
from eno_calibration.application import main
mode=sys.argv.pop(1)
try:
    main(Path(os.environ['ENO_CALIBRATION_ROOT']),mode)
except KeyboardInterrupt:
    pass
