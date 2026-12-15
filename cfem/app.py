"""Entry point: python -m cfem.app [file.step | project.cfem.json] [--batch] [--screenshot out.png]"""
import sys

from cfem.ui.main import main

if __name__ == "__main__":
    sys.exit(main())
