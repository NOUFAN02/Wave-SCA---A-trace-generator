"""
Launches the Phase 1 Stage-by-Stage Presentation Dashboard in the default web browser.
"""

import os
import sys
import webbrowser

PHASE1_ROOT = os.path.dirname(os.path.abspath(__file__))
DASHBOARD_PATH = os.path.join(PHASE1_ROOT, "index.html")

def main():
    print("=" * 70)
    print("Launching Phase 1 Presentation Dashboard (Clean White Edition)...")
    print(f"Target: {DASHBOARD_PATH}")
    print("=" * 70)

    if not os.path.exists(DASHBOARD_PATH):
        print(f"Error: Dashboard file not found at {DASHBOARD_PATH}")
        sys.exit(1)

    url = f"file:///{DASHBOARD_PATH.replace(os.sep, '/')}"
    print(f"Opening browser at: {url}")
    webbrowser.open(url)
    print("Dashboard launched successfully.")

if __name__ == "__main__":
    main()
