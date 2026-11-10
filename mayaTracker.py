# commandPort -name "localhost:7001" -sourceType "mel";

import maya.cmds as cmds
import csv
import os

def track_objects(objects, output_file):

    # Get animation range
    start_frame = int(cmds.playbackOptions(
        query=True, minTime=True
    ))

    end_frame = int(cmds.playbackOptions(
        query=True, maxTime=True
    ))

    # Get Maya frame rate
    fps = cmds.currentUnit(query=True, time=True)

    # Convert Maya time unit to FPS
    fps_mapping = {
        "game": 15,
        "film": 24,
        "pal": 25,
        "ntsc": 30,
        "show": 48,
        "palf": 50,
        "ntscf": 60
    }

    fps = fps_mapping.get(fps, 24)

    # Prepare CSV headers
    headers = ["frame", "t_ms", "found"]

    for obj in objects:
        name = obj.split("|")[-1]

        headers.extend([
            f"{name}_X",
            f"{name}_Y",
            f"{name}_Z"
        ])

    results = []

    original_frame = cmds.currentTime(query=True)

    try:
        # Iterate through animation
        for frame in range(start_frame, end_frame + 1):

            cmds.currentTime(frame, edit=True)

            # Timestamp relative to first frame
            t_ms = (frame - start_frame) * (1000.0 / fps)

            row = [frame, t_ms, 1]

            for obj in objects:

                position = cmds.xform(
                    obj,
                    query=True,
                    worldSpace=True,
                    translation=True
                )

                row.extend(position)

            results.append(row)

    finally:
        cmds.currentTime(original_frame, edit=True)

    # Create output directory
    os.makedirs(os.path.dirname(output_file), exist_ok=True)

    # Export CSV
    with open(output_file, "w", newline="") as file:
        writer = csv.writer(file)

        writer.writerow(headers)
        writer.writerows(results)

    print("Tracking complete:", output_file)


# Get selected objects
objects = cmds.ls(selection=True, long=True)

output_file = "C:/LearnCode/Python/object_tracking.csv"

track_objects(objects, output_file)
