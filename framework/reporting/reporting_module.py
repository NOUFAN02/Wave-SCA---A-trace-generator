import os
import csv
import json
from typing import Dict, Any, List

class ReportingModule:
    """
    Reporting and Artifact Generation Module.
    Exports CSV datasets, formatted Markdown tables, and structured summaries.
    """
    def __init__(self, output_dir: str = "results"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    def export_csv(self, filename: str, fieldnames: List[str], rows: List[Dict[str, Any]]):
        """Export list of dictionaries to a standard CSV file."""
        path = os.path.join(self.output_dir, filename)
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for r in rows:
                filtered_row = {k: r.get(k, "") for k in fieldnames}
                writer.writerow(filtered_row)
        return path

    def export_json(self, filename: str, data: Any):
        """Export data structure to JSON."""
        path = os.path.join(self.output_dir, filename)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        return path

