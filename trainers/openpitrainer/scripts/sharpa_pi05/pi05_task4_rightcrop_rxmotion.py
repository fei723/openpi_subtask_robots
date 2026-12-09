"""Run task4 with head/full-right inputs; the server derives the right crop."""

import sys

from pi05_washcrop_rxmotion import main


if __name__ == "__main__":
    sys.argv[1:] = [
        "--task",
        "Aspirate sample liquid and dispense it into the extraction tray",
        *sys.argv[1:],
    ]
    main()
