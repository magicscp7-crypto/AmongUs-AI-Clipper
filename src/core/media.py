from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

from src.core.cache import compute_video_id
from src.core.config import AppSettings
from src.core.models import VideoInfo


def save_image_unicode(out_path: str | Path, image: np.ndarray, quality: int = 85) -> Path:
    """Unicode-safe image writer for Windows paths containing Chinese characters."""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    ext = p.suffix.lower() or ".jpg"
    params = [int(cv2.IMWRITE_JPEG_QUALITY), quality] if ext in (".jpg", ".jpeg") else []
    ok, buf = cv2.imencode(ext, image, params)
    if not ok:
        raise RuntimeError(f"图像编码失败: {p}")
    p.write_bytes(buf.tobytes())
    return p


def resolve_ffmpeg_bin(settings: Optional[AppSettings] = None) -> str:
    if settings and settings.paths.ffmpeg_bin:
        return settings.paths.ffmpeg_bin
    sys_ffmpeg = shutil.which("ffmpeg")
    if sys_ffmpeg:
        return sys_ffmpeg
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:
        raise RuntimeError(
            "未找到 ffmpeg。请安装 ffmpeg 并加入 PATH，或在 config/settings.yaml 中配置 paths.ffmpeg_bin，"
            "或运行 `pip install imageio-ffmpeg`。"
        ) from exc


def resolve_ffprobe_bin(settings: Optional[AppSettings] = None) -> Optional[str]:
    if settings and settings.paths.ffprobe_bin:
        return settings.paths.ffprobe_bin
    return shutil.which("ffprobe")


def probe_video(video_path: str | Path, settings: Optional[AppSettings] = None) -> VideoInfo:
    p = Path(video_path).resolve()
    if not p.exists():
        raise FileNotFoundError(f"视频文件不存在: {p}")

    video_id = compute_video_id(p)
    file_size_mb = round(p.stat().st_size / (1024 * 1024), 2)

    ffprobe = resolve_ffprobe_bin(settings)
    if ffprobe:
        cmd = [
            ffprobe,
            "-v",
            "quiet",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(p),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if proc.returncode == 0 and proc.stdout.strip():
            data = json.loads(proc.stdout)
            streams = data.get("streams", [])
            v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
            a_streams = [s for s in streams if s.get("codec_type") == "audio"]
            duration = float(data.get("format", {}).get("duration", 0.0) or 0.0)
            width = int(v_stream.get("width", 1920)) if v_stream else 1920
            height = int(v_stream.get("height", 1080)) if v_stream else 1080
            fps = 30.0
            if v_stream and v_stream.get("r_frame_rate"):
                num, _, den = v_stream["r_frame_rate"].partition("/")
                if den and float(den) > 0:
                    fps = float(num) / float(den)
            return VideoInfo(
                path=str(p),
                video_id=video_id,
                duration_sec=duration,
                width=width,
                height=height,
                fps=round(fps, 3),
                audio_tracks=len(a_streams),
                file_size_mb=file_size_mb,
            )

    # Fallback: OpenCV + ffmpeg stderr audio track detection
    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频文件: {p}")
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1920)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 1080)
        duration = frame_count / fps if fps > 0 else 0.0
    finally:
        cap.release()

    audio_tracks = _count_audio_tracks_via_ffmpeg(p, settings)
    return VideoInfo(
        path=str(p),
        video_id=video_id,
        duration_sec=round(duration, 3),
        width=width,
        height=height,
        fps=round(fps, 3),
        audio_tracks=audio_tracks,
        file_size_mb=file_size_mb,
    )


def _count_audio_tracks_via_ffmpeg(video_path: Path, settings: Optional[AppSettings]) -> int:
    try:
        ffmpeg = resolve_ffmpeg_bin(settings)
        proc = subprocess.run(
            [ffmpeg, "-i", str(video_path)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        return sum(1 for line in proc.stderr.splitlines() if "Audio:" in line)
    except Exception:
        return 1


def extract_audio_wav(
    video_path: str | Path,
    out_wav: str | Path,
    start_sec: float,
    end_sec: float,
    track_index: int = 0,
    sample_rate: int = 16000,
    settings: Optional[AppSettings] = None,
) -> Path:
    ffmpeg = resolve_ffmpeg_bin(settings)
    out = Path(out_wav)
    out.parent.mkdir(parents=True, exist_ok=True)
    duration = max(0.1, end_sec - start_sec)
    cmd: List[str] = [
        ffmpeg,
        "-y",
        "-ss",
        f"{start_sec:.3f}",
        "-t",
        f"{duration:.3f}",
        "-i",
        str(video_path),
        "-map",
        f"0:a:{track_index}?",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-vn",
        str(out),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise RuntimeError(f"提取音频失败: {proc.stderr[-500:]}")
    return out
