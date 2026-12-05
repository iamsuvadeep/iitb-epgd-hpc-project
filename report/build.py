"""Build the report (SPEC 9.4, P8-AC3): ``python report/build.py`` == ``make report``.

report.md -> report.html (self-contained, figures embedded) and report.pdf (headless Chrome, if installed), with the
main-text page and word counts in build-info.json. The logic lives in ``llmserve.report_build`` (tested there).
"""

import sys
from pathlib import Path

from llmserve.report_build import main

if __name__ == "__main__":
    sys.exit(main([str(Path(__file__).resolve().parent), *sys.argv[1:]]))
