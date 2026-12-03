"""Keep model files as assets of one draft GitHub release, so any Colab account can reach them.

A draft release is visible only to collaborators with push access, creates no Git tag, and sends no
notifications. Every call reads the token from the GH_TOKEN environment variable.
"""

import os
import tarfile
import time
from pathlib import Path

import requests

REPO = "yanzhen4/small-lm-math-skills"
RELEASE_NAME = "ablation-models"
API = f"https://api.github.com/repos/{REPO}"
UPLOADS = f"https://uploads.github.com/repos/{REPO}"
TIMEOUT = (60, 1800)


def headers(accept: str = "application/vnd.github+json") -> dict[str, str]:
    """Return authenticated API headers."""
    return {
        "Authorization": f"Bearer {os.environ['GH_TOKEN']}",
        "Accept": accept,
        "X-GitHub-Api-Version": "2022-11-28",
    }


def find_release(create: bool = False) -> dict | None:
    """Return the draft release that holds model files, creating it when asked."""
    response = requests.get(
        f"{API}/releases", headers=headers(), params={"per_page": 100}, timeout=TIMEOUT
    )
    response.raise_for_status()
    for release in response.json():
        if release["name"] == RELEASE_NAME:
            return release
    if not create:
        return None
    response = requests.post(
        f"{API}/releases",
        headers=headers(),
        json={
            "tag_name": RELEASE_NAME,
            "name": RELEASE_NAME,
            "draft": True,
            "body": "LoRA adapters and resumable GRPO checkpoints for the transfer ablations.",
        },
        timeout=TIMEOUT,
    )
    response.raise_for_status()
    return response.json()


def list_assets(release: dict) -> dict[str, dict]:
    """Return the release's assets by name."""
    response = requests.get(
        f"{API}/releases/{release['id']}/assets",
        headers=headers(),
        params={"per_page": 100},
        timeout=TIMEOUT,
    )
    response.raise_for_status()
    return {asset["name"]: asset for asset in response.json()}


def delete_asset(asset: dict) -> None:
    """Delete one asset."""
    response = requests.delete(
        f"{API}/releases/assets/{asset['id']}", headers=headers(), timeout=TIMEOUT
    )
    response.raise_for_status()


def upload_file(path: Path, name: str) -> None:
    """Upload a file as an asset, replacing any asset with the same name."""
    release = find_release(create=True)
    existing = list_assets(release).get(name)
    if existing is not None:
        delete_asset(existing)
    with path.open("rb") as file:
        response = requests.post(
            f"{UPLOADS}/releases/{release['id']}/assets",
            headers={**headers(), "Content-Type": "application/octet-stream"},
            params={"name": name},
            data=file,
            timeout=TIMEOUT,
        )
    response.raise_for_status()
    if response.json()["size"] != path.stat().st_size:
        raise RuntimeError(f"Uploaded size of {name} does not match {path}")


def download_asset(name: str, destination: Path) -> bool:
    """Download an asset if it exists and return whether it did."""
    release = find_release()
    asset = list_assets(release).get(name) if release else None
    if asset is None:
        return False
    destination.parent.mkdir(parents=True, exist_ok=True)
    # requests drops the Authorization header when GitHub redirects to its storage host.
    with requests.get(
        f"{API}/releases/assets/{asset['id']}",
        headers=headers("application/octet-stream"),
        stream=True,
        timeout=TIMEOUT,
    ) as response:
        response.raise_for_status()
        with destination.open("wb") as file:
            for chunk in response.iter_content(chunk_size=1 << 20):
                file.write(chunk)
    if destination.stat().st_size != asset["size"]:
        raise RuntimeError(f"Downloaded size of {name} does not match the asset")
    return True


def pack_directory(directory: Path, archive: Path) -> None:
    """Write a directory to an uncompressed tar archive whose top level is the directory name."""
    with tarfile.open(archive, "w") as tar:
        tar.add(directory, arcname=directory.name)


def unpack_archive(archive: Path, parent: Path) -> None:
    """Extract a tar archive written by pack_directory into parent."""
    parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as tar:
        tar.extractall(parent, filter="data")


def upload_directory(directory: Path, name: str, scratch: Path, attempts: int = 3) -> None:
    """Pack a directory and upload it as one asset, retrying network failures.

    Retries keep one network blip from stopping a training run that uploads its checkpoints.
    """
    archive = scratch / name
    pack_directory(directory, archive)
    try:
        for attempt in range(1, attempts + 1):
            try:
                upload_file(archive, name)
                return
            except requests.RequestException as error:
                if attempt == attempts:
                    raise
                print(f"Upload of {name} failed ({error}); retrying in 30 s", flush=True)
                time.sleep(30)
    finally:
        archive.unlink()


def download_directory(name: str, parent: Path, scratch: Path) -> bool:
    """Download and unpack an asset written by upload_directory, returning whether it existed."""
    archive = scratch / name
    if not download_asset(name, archive):
        return False
    try:
        unpack_archive(archive, parent)
    finally:
        archive.unlink()
    return True
