from __future__ import annotations

import argparse
from pathlib import Path

from src.core.config import load_crew_profile, load_settings
from src.pipeline.orchestrator import run_full_video_pipeline
from src.pipeline.stage0_segment import run_stage0_segment


def main() -> None:
    parser = argparse.ArgumentParser(description="Among Us AI 智能切片剪辑师 CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_seg = sub.add_parser("segment", help="仅运行 Stage 0：扫描长录屏并拆局")
    p_seg.add_argument("video", help="本地录屏文件路径")
    p_seg.add_argument("--force", action="store_true", help="忽略缓存强制重新扫描")

    p_run = sub.add_parser("run", help="运行完整流水线（拆局 -> 感知 -> 编导 -> FFmpeg 直出）")
    p_run.add_argument("video", help="本地录屏文件路径")
    p_run.add_argument("--matches", nargs="*", help="指定要处理的 match_id，如 match_01 match_03")

    args = parser.parse_args()
    settings = load_settings()

    def _log(msg: str, pct: float) -> None:
        print(f"[{pct * 100:5.1f}%] {msg}")

    if args.cmd == "segment":
        idx = run_stage0_segment(Path(args.video), settings, force=args.force, progress_cb=_log)
        print(f"\n✅ 拆局完成（video_id={idx.video.video_id}），共 {len(idx.matches)} 局：")
        for m in idx.matches:
            print(f"  - {m.match_id}: {m.start_sec:.1f}s ~ {m.end_sec:.1f}s ({m.duration_sec:.1f}s)")
    elif args.cmd == "run":
        crew = load_crew_profile(settings)
        res = run_full_video_pipeline(
            args.video,
            settings=settings,
            crew=crew,
            match_ids=args.matches,
            progress_cb=_log,
        )
        print("\n🎬 全流程完成！输出成片：")
        for mid, payload in res["results"].items():
            render_res = payload["render"]
            for clip in render_res.clips:
                print(f"  - [{mid}] {clip.clip_type} | {clip.title} -> {clip.output_path}")


if __name__ == "__main__":
    main()
