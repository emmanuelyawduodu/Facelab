"""Export detection results as JSON or CSV."""
import csv
import io
import json
from datetime import datetime, timezone


def to_json(result, filename="image"):
    return json.dumps(dict(
        file=filename, created=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        image=dict(width=result.width, height=result.height), faces_found=result.count,
        elapsed_ms=round(result.elapsed_ms, 1), parameters=result.params,
        faces=[f.to_dict() for f in result.faces]), indent=2)


def to_csv(result):
    buf = io.StringIO()
    wr = csv.DictWriter(buf, fieldnames=["id", "x", "y", "w", "h", "score", "eyes_found"])
    wr.writeheader()
    for f in result.faces:
        wr.writerow(f.to_dict())
    return buf.getvalue()
