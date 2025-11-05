import zipfile, pathlib

zip_path = pathlib.Path("data/raw/JHMDB.zip")
extract_to = pathlib.Path("data/raw")

if not zip_path.exists():
    print("❌ JHMDB.zip not found. Please download it into data/raw first.")
else:
    with zipfile.ZipFile(zip_path, 'r') as zf:
        zf.extractall(extract_to)
    print("✅ Unzipped JHMDB dataset into data/raw")
