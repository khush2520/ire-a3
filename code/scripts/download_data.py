"""Download ann-benchmarks SIFT and GloVe-100 HDF5 files if missing."""

import os
import tempfile
import urllib.request


DATA_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "data")
)
URLS = {
    "sift-128-euclidean.hdf5": "https://ann-benchmarks.com/sift-128-euclidean.hdf5",
    "glove-100-angular.hdf5": "https://ann-benchmarks.com/glove-100-angular.hdf5",
}


def download(url, destination):
    os.makedirs(os.path.dirname(destination), exist_ok=True)
    fd, temporary_path = tempfile.mkstemp(
        prefix=".download-", dir=os.path.dirname(destination)
    )
    os.close(fd)
    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            with open(temporary_path, "wb") as output:
                while chunk := response.read(1024 * 1024):
                    output.write(chunk)
        if os.path.getsize(temporary_path) == 0:
            raise OSError(f"Downloaded an empty file from {url}")
        os.replace(temporary_path, destination)
    except Exception:
        if os.path.exists(temporary_path):
            os.remove(temporary_path)
        raise


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    for filename, url in URLS.items():
        destination = os.path.join(DATA_DIR, filename)
        if os.path.isfile(destination) and os.path.getsize(destination) > 0:
            print(f"Already present: {destination}")
            continue
        print(f"Downloading {filename}...")
        download(url, destination)
        print(f"Saved {destination}")


if __name__ == "__main__":
    main()
