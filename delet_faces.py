import os
import glob

files = glob.glob("face_*.jpg")

for f in files:
    os.remove(f)

print("All face images deleted.")
