import os
import urllib.request
import zipfile

URL      = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
DEST_DIR = "data"

def download():
    os.makedirs(DEST_DIR, exist_ok=True)
    zip_path = os.path.join(DEST_DIR, "ml-latest-small.zip")

    if os.path.exists(os.path.join(DEST_DIR, "ml-latest-small", "ratings.csv")):
        print("Dataset already present at data/ml-latest-small/. Skipping download.")
        return

    print(f"Downloading MovieLens-Latest-Small from:\n  {URL}")
    urllib.request.urlretrieve(URL, zip_path,
        reporthook=lambda b, bs, total:
            print(f"  {min(b*bs, total):,} / {total:,} bytes", end="\r") if total > 0 else None
    )
    print(f"\nExtracting to {DEST_DIR}/")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(DEST_DIR)
    os.remove(zip_path)
    print("Done. Dataset ready at data/ml-latest-small/")

if __name__ == "__main__":
    download()
