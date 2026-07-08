#!/usr/bin/env python3
from __future__ import annotations

import argparse
import time
from pathlib import Path

from yt_dlp import YoutubeDL

from pitt_video_ads_common import VIDEO_DIR, find_video, split_video_ids


def download_one(
    video_id: str,
    out_dir: Path,
    socket_timeout: int,
    extractor_retries: int,
    retries: int,
    fragment_retries: int,
    download_attempts: int,
    retry_sleep: int,
    proxy_url: str,
) -> bool:
    if find_video(video_id):
        return True
    out_dir.mkdir(parents=True, exist_ok=True)
    opts = {
        "format": "bv*[height<=360][vcodec^=avc1]+ba[acodec^=mp4a]/b[height<=360][vcodec^=avc1]/best[height<=360]/best",
        "outtmpl": str(out_dir / "%(id)s.%(ext)s"),
        "merge_output_format": "mp4",
        "noplaylist": True,
        "quiet": False,
        "retries": retries,
        "fragment_retries": fragment_retries,
        "extractor_retries": extractor_retries,
        "socket_timeout": socket_timeout,
        "ignoreerrors": True,
        "sleep_interval": 1,
        "max_sleep_interval": 3,
    }
    if proxy_url:
        opts["proxy"] = proxy_url
    url = f"https://www.youtube.com/watch?v={video_id}"
    for attempt in range(1, download_attempts + 1):
        try:
            with YoutubeDL(opts) as ydl:
                ydl.download([url])
        except Exception as exc:
            print(f"[fail] {video_id} attempt={attempt}/{download_attempts}: {exc}", flush=True)
        if find_video(video_id) is not None:
            return True
        if attempt < download_attempts:
            print(f"[retry] {video_id} attempt={attempt}/{download_attempts} sleep={retry_sleep}s", flush=True)
            time.sleep(retry_sleep)
    return False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["train", "test"], required=True)
    parser.add_argument("--target", type=int, default=100)
    parser.add_argument("--max-candidates", type=int, default=500)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--socket-timeout", type=int, default=8)
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--download-attempts", type=int, default=1)
    parser.add_argument("--retry-sleep", type=int, default=5)
    parser.add_argument("--extractor-retries", type=int, default=1)
    parser.add_argument("--retries", type=int, default=1)
    parser.add_argument("--fragment-retries", type=int, default=1)
    parser.add_argument("--proxy-url", default="")
    args = parser.parse_args()

    train_ids, test_ids = split_video_ids(args.seed)
    ids = train_ids if args.split == "train" else test_ids
    have = 0
    tried = 0
    candidates = ids[args.start_index : args.max_candidates]
    for round_id in range(1, args.rounds + 1):
        have = sum(1 for video_id in ids if find_video(video_id))
        print(
            f"[{args.split}] round={round_id}/{args.rounds} existing={have}/{args.target} "
            f"candidates={len(candidates)} start_index={args.start_index} max_candidates={args.max_candidates}",
            flush=True,
        )
        if have >= args.target:
            break
        for video_id in candidates:
            if find_video(video_id):
                continue
            tried += 1
            ok = download_one(
                video_id=video_id,
                out_dir=VIDEO_DIR,
                socket_timeout=args.socket_timeout,
                extractor_retries=args.extractor_retries,
                retries=args.retries,
                fragment_retries=args.fragment_retries,
                download_attempts=args.download_attempts,
                retry_sleep=args.retry_sleep,
                proxy_url=args.proxy_url,
            )
            have = sum(1 for candidate in ids if find_video(candidate))
            print(
                f"[{args.split}] round={round_id}/{args.rounds} have={have}/{args.target} "
                f"tried_download={tried} latest={video_id} ok={ok}",
                flush=True,
            )
            if have >= args.target:
                break
    print(f"done split={args.split} have={have}/{args.target}", flush=True)
    if have < args.target:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
