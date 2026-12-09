import argparse
from pathlib import Path

from utils.config import parse_args_with_config


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, default=Path("data/virat/raw/ground/videos_original"))
    parser.add_argument("--output-root", type=Path, default=Path("data/virat"))
    parser.add_argument("--video-pattern", type=str, default="*.mp4")
    parser.add_argument("--frame-step", type=int, default=1)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--overwrite", action="store_true")
    return parse_args_with_config(parser)


def collect_videos(source_root, video_pattern):
    scene_to_videos = {}
    for video_path in sorted(source_root.rglob(video_pattern)):
        scene_dir = video_path.parent.relative_to(source_root)
        scene_to_videos.setdefault(scene_dir, []).append(video_path)
    return scene_to_videos


def iter_split_videos(scene_to_videos, val_ratio):
    for scene_dir in sorted(scene_to_videos):
        videos = sorted(scene_to_videos[scene_dir])

        if len(videos) <= 1 or val_ratio <= 0:
            num_val = 0
        else:
            num_val = max(1, int(len(videos) * val_ratio))
            num_val = min(num_val, len(videos) - 1)

        split_point = len(videos) - num_val

        for index, video_path in enumerate(videos):
            split = "val" if index >= split_point else "train"
            yield split, scene_dir, video_path


def extract_video_frames(video_path, save_dir, frame_step, overwrite=False):
    import cv2
    save_dir = Path(save_dir)

    if save_dir.is_dir() and not overwrite:
        existing = list(save_dir.glob("*.jpg"))
        if existing:
            print(f"[SKIP] {video_path} -> {save_dir}")
            return 0

    save_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"[WARN] unable to open video: {video_path}")
        return 0

    frame_idx = 0
    saved_count = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        if frame_idx % frame_step == 0:
            output_path = save_dir / f"{saved_count:06d}.jpg"
            cv2.imwrite(str(output_path), frame)
            saved_count += 1

        frame_idx += 1

    cap.release()
    print(f"[DONE] {video_path} -> {save_dir} ({saved_count} frames)")
    return saved_count


def main():
    args = parse_args()
    scene_to_videos = collect_videos(args.source_root, args.video_pattern)
    if not scene_to_videos:
        raise RuntimeError(f"No videos found under: {args.source_root}")

    total_videos = 0
    total_frames = 0

    for split, scene_dir, video_path in iter_split_videos(scene_to_videos, args.val_ratio):
        save_dir = args.output_root / split / scene_dir / video_path.stem
        saved = extract_video_frames(
            video_path=video_path,
            save_dir=save_dir,
            frame_step=args.frame_step,
            overwrite=args.overwrite,
        )
        total_videos += 1
        total_frames += saved

    print(f"[SUMMARY] processed {total_videos} videos, saved {total_frames} frames")


if __name__ == "__main__":
    main()
