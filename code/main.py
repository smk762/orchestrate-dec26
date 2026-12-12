"""Entry point: ``python3 code/main.py --help`` (see ``campaign_agent/run.py``)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from campaign_agent.run import main

if __name__ == "__main__":
    sys.exit(main())
