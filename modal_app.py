#!/usr/bin/env python3
"""
Modal app for ecofire autoresearch.
Runs train.py on GPU, stores data on persistent volume.

Usage:
    modal volume create ecofire-data          # One-time
    python modal_app.py upload                # Upload data to volume
    modal run modal_app.py::train             # Run training on GPU
    modal run -d modal_app.py::sweep          # Run overnight sweep (detached)
    modal run modal_app.py::baselines         # Run baselines on GPU
"""

import os
import sys
import modal

app = modal.App("ecofire")

# Persistent volume for data
volume = modal.Volume.from_name("ecofire-data", create_if_missing=True)
VOLUME_PATH = "/data"

# GPU image with PyTorch + dependencies
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.1",
        "numpy>=1.24",
        "pandas>=2.0",
        "pyarrow>=14.0",
        "scipy>=1.11",
        "scikit-learn>=1.3",
        "xgboost>=2.0",
        "lightgbm>=4.0",
        "boto3>=1.36",
    )
)

# S3 data lake config (optional — only used by sync_s3_to_volume and train)
S3_BUCKET = "en-geodata-lake-01"
S3_TRAINING_PREFIX = "fire/processed/training"
try:
    aws_secret = modal.Secret.from_name("aws-credentials")
except Exception:
    aws_secret = None


def upload_data():
    """Upload local data files to Modal volume using CLI."""
    import subprocess
    from pathlib import Path

    files_to_upload = [
        ("data/train.parquet", "data/"),
        ("data/val.parquet", "data/"),
        ("data/test.parquet", "data/"),
        ("data/feature_stats.json", "data/"),
        ("prepare.py", ""),
        ("train.py", ""),
    ]

    for local_file, remote_dir in files_to_upload:
        local_path = Path(local_file)
        if not local_path.exists():
            print(f"  SKIP {local_file} (not found)")
            continue

        remote_path = f"{remote_dir}" if remote_dir else ""
        cmd = ["modal", "volume", "put", "ecofire-data", local_file, remote_path]
        print(f"  {local_file} ({local_path.stat().st_size / 1024 / 1024:.1f} MB)...", end=" ", flush=True)
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode == 0:
            print("done")
        else:
            print(f"FAILED: {result.stderr.strip()}")

    print("Upload complete.")


def _sync_s3_to_volume():
    """Download training data from S3 data lake to Modal volume. Call inside a Modal function."""
    import boto3

    s3 = boto3.client("s3", region_name="us-east-1")
    paginator = s3.get_paginator("list_objects_v2")

    synced = 0
    for page in paginator.paginate(Bucket=S3_BUCKET, Prefix=S3_TRAINING_PREFIX):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            fname = key.split("/")[-1]
            if not fname:
                continue
            local_path = os.path.join(VOLUME_PATH, "data", fname)

            # Skip if already exists with same size
            if os.path.exists(local_path) and os.path.getsize(local_path) == obj["Size"]:
                continue

            os.makedirs(os.path.dirname(local_path), exist_ok=True)
            print(f"  Downloading {key} → {local_path}")
            s3.download_file(S3_BUCKET, key, local_path)
            synced += 1

    volume.commit()
    print(f"S3 sync complete: {synced} files updated")
    return synced


@app.function(
    image=image,
    timeout=120,
    volumes={VOLUME_PATH: volume},
)
def sync_s3_to_volume():
    """Standalone sync: download training data from S3 to Modal volume."""
    return _sync_s3_to_volume()


@app.function(
    image=image,
    gpu="T4",
    timeout=600,
    volumes={VOLUME_PATH: volume},
)
def train():
    """Run train.py on GPU. Syncs from S3 first."""
    import subprocess

    _sync_s3_to_volume()

    os.chdir(VOLUME_PATH)
    sys.path.insert(0, VOLUME_PATH)

    result = subprocess.run(
        ["python", "train.py"],
        capture_output=True, text=True, timeout=550,
        cwd=VOLUME_PATH,
    )

    print(result.stdout)
    if result.stderr:
        print("STDERR:", result.stderr[-2000:])

    # Extract metrics
    for line in result.stdout.split("\n"):
        if line.startswith("precision_at_50:") or line.startswith("recall_at_50:"):
            print(f">>> {line.strip()}")

    return result.stdout


@app.function(
    image=image,
    gpu="A10G",
    timeout=14400,   # 4 hours for sweep
    volumes={VOLUME_PATH: volume},
)
def sweep():
    """Run overnight experiment sweep on GPU."""
    import subprocess

    os.chdir(VOLUME_PATH)
    sys.path.insert(0, VOLUME_PATH)

    result = subprocess.run(
        ["python", "-u", "train.py"],
        capture_output=True, text=True, timeout=14000,
        cwd=VOLUME_PATH,
    )

    print(result.stdout)
    if result.stderr:
        print("STDERR:", result.stderr[-3000:])

    # Save results to volume
    with open("/data/sweep_results.txt", "w") as f:
        f.write(result.stdout)

    volume.commit()

    return result.stdout


@app.function(
    image=image,
    gpu="T4",
    timeout=600,
    volumes={VOLUME_PATH: volume},
)
def baselines():
    """Run baselines on GPU."""
    import subprocess

    os.chdir(VOLUME_PATH)
    result = subprocess.run(
        ["python", "-c", "from prepare import run_baselines; run_baselines()"],
        capture_output=True, text=True, timeout=550,
        cwd=VOLUME_PATH,
    )

    print(result.stdout)
    if result.stderr:
        print("STDERR:", result.stderr[-2000:])

    return result.stdout


@app.local_entrypoint()
def main():
    """Upload data and run training."""
    if len(sys.argv) > 1 and sys.argv[1] == "upload":
        upload_data()
    else:
        print("Uploading data...")
        upload_data()
        print("\nRunning training on GPU...")
        result = train.remote()
        print(result)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "upload":
        upload_data()
    else:
        print("Usage:")
        print("  python modal_app.py upload          # Upload data")
        print("  modal run modal_app.py              # Upload + train")
        print("  modal run -d modal_app.py::sweep    # Overnight sweep (detached)")
