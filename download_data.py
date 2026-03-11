"""Download Avazu CTR dataset from Kaggle API.

Reads the KAGGLE_API_TOKEN from a .env file in the project root.
"""
import requests
import sys
import os

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# Load token from .env file
def _load_env():
    env_path = os.path.join(PROJECT_ROOT, ".env")
    if os.path.exists(env_path):
        with open(env_path) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, value = line.split("=", 1)
                    os.environ.setdefault(key.strip(), value.strip())

_load_env()

TOKEN = os.environ.get("KAGGLE_API_TOKEN", "")
if not TOKEN:
    sys.exit("Error: KAGGLE_API_TOKEN not set. Add it to .env or export it.")

HEADERS = {"Authorization": f"Bearer {TOKEN}"}
BASE = "https://www.kaggle.com/api/v1/competitions/data/download/avazu-ctr-prediction"
OUT_DIR = os.path.join(PROJECT_ROOT, "data", "raw")
os.makedirs(OUT_DIR, exist_ok=True)

def download(filename):
    url = f"{BASE}/{filename}"
    dest = os.path.join(OUT_DIR, filename)
    print(f"Downloading {filename}...")
    r = requests.get(url, headers=HEADERS, stream=True)
    print(f"  Status: {r.status_code}")
    if r.status_code != 200:
        print(f"  Error: {r.text[:300]}")
        return False
    total = int(r.headers.get("content-length", 0))
    downloaded = 0
    with open(dest, "wb") as f:
        for chunk in r.iter_content(chunk_size=1024 * 1024):
            f.write(chunk)
            downloaded += len(chunk)
            mb = downloaded / (1024 ** 2)
            if total:
                pct = downloaded * 100 / total
                print(f"\r  {pct:.1f}% - {mb:.0f} MB / {total/(1024**2):.0f} MB", end="", flush=True)
            else:
                print(f"\r  {mb:.0f} MB", end="", flush=True)
    print(f"\n  Saved to {dest}")
    return True

if __name__ == "__main__":
    download("train.gz")
