#!/usr/bin/env python3
"""
Danbooru Subset Scraper for Anime CBIR Project
Fetches a reference gallery + distractor set with tag metadata.

Auth: HTTP Basic (login + api_key), plus a real User-Agent header.
Danbooru returns 403 to requests with no/blank User-Agent, which is why
curl worked but the default `requests` UA did not.
"""

import os
import json
import time
from pathlib import Path

import requests
from dotenv import load_dotenv

load_dotenv()

# Danbooru asks API clients to send a descriptive User-Agent identifying
# the app + your username. This is what fixes the 403.
USER_AGENT = "anime-cbir-project/1.0 (by {login} on danbooru)"

API_BASE = "https://danbooru.donmai.us/posts.json"


def get_session():
    """
    Build a requests.Session with auth + User-Agent baked in.

    Returns:
        (session, login) tuple. login is None if unauthenticated.
    """
    login = os.getenv("DANBOORU_LOGIN")
    api_key = os.getenv("DANBOORU_API_KEY")

    session = requests.Session()
    session.headers.update({
        "User-Agent": USER_AGENT.format(login=login or "anonymous")
    })

    if login and api_key:
        session.auth = (login, api_key)  # HTTP Basic; requests encodes it
        print(f"✓ Using authenticated requests as '{login}'")
    else:
        print("⚠ No auth in .env; using unauthenticated (lower rate limit)")

    return session, login


def fetch_page(session, tags, page, limit=200):
    """
    Fetch one page of post metadata from Danbooru.

    Args:
        session: requests.Session with auth + UA
        tags (str): Danbooru tag query (max 2 tags for non-Gold accounts)
        page (int): page number (1-indexed)
        limit (int): posts per page (max 200)

    Returns:
        list of post dicts (may be empty at end of results)
    """
    resp = session.get(
        API_BASE,
        params={"tags": tags, "limit": limit, "page": page},
        timeout=15,
    )
    resp.raise_for_status()
    return resp.json()


def download_image(session, url, dest_path):
    """
    Download a single image to dest_path.

    Returns:
        True on success, False on failure.
    """
    try:
        r = session.get(url, timeout=20)
        r.raise_for_status()
        Path(dest_path).write_bytes(r.content)
        return True
    except requests.exceptions.RequestException:
        return False


def harvest(session, tags, target_count, save_dir, rel_prefix,
            label_phase="images"):
    """
    Pull `target_count` images matching `tags` into `save_dir`.

    Args:
        session: requests.Session
        tags (str): tag query
        target_count (int): how many images to download
        save_dir (Path): directory to write image files into
        rel_prefix (str): path prefix stored in metadata (e.g. "gallery")
        label_phase (str): label for console logging

    Returns:
        list of metadata dicts: {id, path, tags, rating, source_url}
    """
    metadata = []
    downloaded = 0
    page = 1
    failed = 0

    print(f"\n{'='*70}")
    print(f"Downloading {target_count} {label_phase} (tags='{tags}')")
    print(f"{'='*70}")

    while downloaded < target_count:
        try:
            posts = fetch_page(session, tags, page)
        except requests.exceptions.RequestException as e:
            print(f"  ✗ API error on page {page}: {str(e)[:80]}")
            time.sleep(5)
            page += 1
            continue

        if not posts:
            print("  ⚠ No more results from API; stopping early.")
            break

        for post in posts:
            if downloaded >= target_count:
                break

            img_url = post.get("large_file_url") or post.get("file_url")
            if not img_url:
                continue

            file_id = post["id"]
            dest = Path(save_dir) / f"{file_id}.jpg"

            if download_image(session, img_url, dest):
                tags_list = (post.get("tag_string", "").split()
                             if post.get("tag_string") else [])
                metadata.append({
                    "id": file_id,
                    "path": f"{rel_prefix}/{file_id}.jpg",
                    "tags": tags_list,
                    "rating": post.get("rating"),
                    "source_url": post.get("source"),
                })
                downloaded += 1
                if downloaded % 50 == 0:
                    print(f"  ✓ [{downloaded}/{target_count}] ID {file_id}")
            else:
                failed += 1
                if failed <= 5:
                    print(f"    ✗ Failed to download image {file_id}")

            time.sleep(0.2)  # polite rate limiting

        page += 1
        print(f"  Page {page-1} done. Total: {downloaded}/{target_count}")

    print(f"✓ Phase complete: {downloaded} {label_phase} ({failed} failed)")
    return metadata


def download_danbooru_subset(output_dir="data",
                             ref_count=5000,
                             dist_count=2000,
                             ref_tags="rating:safe",
                             dist_tags="rating:safe 3d"):
    """
    Download a reference gallery + distractor set with metadata.

    Args:
        output_dir (str): root output directory
        ref_count (int): number of reference (source) images
        dist_count (int): number of distractor images
        ref_tags (str): tag query for references (max 2 tags non-Gold)
        dist_tags (str): tag query for distractors (max 2 tags non-Gold)
    """
    out = Path(output_dir)
    (out / "gallery").mkdir(parents=True, exist_ok=True)
    (out / "distractors").mkdir(parents=True, exist_ok=True)
    (out / "annotations").mkdir(parents=True, exist_ok=True)

    session, login = get_session()

    # Phase 1: reference gallery
    ref_meta = harvest(
        session, ref_tags, ref_count,
        out / "gallery", "gallery", label_phase="reference images"
    )

    # Phase 2: distractors
    dist_meta = harvest(
        session, dist_tags, dist_count,
        out / "distractors", "distractors", label_phase="distractor images"
    )

    # Save metadata
    print(f"\n{'='*70}\nSaving metadata...")
    with open(out / "annotations" / "reference_metadata.json", "w") as f:
        json.dump(ref_meta, f, indent=2)
    print(f"  ✓ {len(ref_meta)} references → reference_metadata.json")

    with open(out / "annotations" / "distractor_metadata.json", "w") as f:
        json.dump(dist_meta, f, indent=2)
    print(f"  ✓ {len(dist_meta)} distractors → distractor_metadata.json")

    # Summary
    total = len(ref_meta) + len(dist_meta)
    est_mb = total * 100 / 1024  # rough ~100KB/image
    print(f"\n{'='*70}\n✓ DOWNLOAD COMPLETE\n{'='*70}")
    print(f"Reference images : {len(ref_meta)} / {ref_count}")
    print(f"Distractor images: {len(dist_meta)} / {dist_count}")
    print(f"Total            : {total}  (~{est_mb:.0f} MB estimate)")
    print(f"\nStructure:")
    print(f"  {output_dir}/")
    print(f"  ├── gallery/        ({len(ref_meta)} images)")
    print(f"  ├── distractors/    ({len(dist_meta)} images)")
    print(f"  └── annotations/")
    print(f"      ├── reference_metadata.json")
    print(f"      └── distractor_metadata.json")
    print(f"\nNext: run data_pipeline.py to generate query transforms + mapping CSV")


if __name__ == "__main__":
    download_danbooru_subset()