import numpy as np
import pandas as pd
import json
import geometry as G

# Load tracked video landmarks
data = np.load("takes/face_take.landmarks.npz")

landmarks = data["landmarks"]
found = data["found"]
timestamps = data["t_ms"]

width = int(data["width"])
height = int(data["height"])

# Convert to canonical coordinates
C = G.mp_to_canonical(landmarks, width, height)

# Load named landmark configuration
with open("points.json", "r") as f:
    spec = json.load(f)["points"]

# Select eyebrow landmarks
brows = {
    name: point["mediapipe"]
    for name, point in spec.items()
    if name.startswith("brow_R_") or name.startswith("brow_L_")
}

# Build CSV data
output = {
    "frame": np.arange(len(C)),
    "t_ms": timestamps,
    "found": found
}

for name, idx in brows.items():
    output[f"{name}_x"] = C[:, idx, 0]
    output[f"{name}_y"] = C[:, idx, 1]
    output[f"{name}_z"] = C[:, idx, 2]

# Mark missing-face frames as NaN
df = pd.DataFrame(output)
df.loc[~found, df.columns[3:]] = np.nan

df.to_csv("takes/brow_positionsRef.csv", index=False)

print("Saved takes/brow_positions.csv")
