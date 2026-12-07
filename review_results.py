"""Validate saved forecasts and capture generated figure for visual review."""
from pathlib import Path
import base64,json
from io import BytesIO
import pandas as pd
import numpy as np
from PIL import Image
from forecast import HORIZONS
root=Path("results")
report=json.loads((root/"metrics.json").read_text())
for h in HORIZONS:
    frame=pd.read_csv(root/f"predictions_{h}h.csv")
    assert len(frame)==report["horizons"][str(h)]["test"]["n"]
    assert (pd.to_datetime(frame.target_time)-pd.to_datetime(frame.issue_time)).eq(pd.Timedelta(hours=h)).all()
    assert np.isfinite(frame[["observed","predicted"]]).all().all()
    assert frame.issue_time.is_unique
with Image.open(root/"forecast_examples.png") as img:
    img.thumbnail((1100,800))
    b=BytesIO();img.convert("RGB").save(b,format="JPEG",quality=80)
    s=base64.b64encode(b.getvalue()).decode()
    for i in range(0,len(s),6000):print(f"CHART_{i//6000} "+s[i:i+6000])
print("All persisted forecast rows verified.")
