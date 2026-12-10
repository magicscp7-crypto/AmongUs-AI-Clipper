from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Optional, Type, TypeVar

from pydantic import BaseModel

from src.core.config import AppSettings

T = TypeVar("T", bound=BaseModel)


def compute_video_id(video_path: str | Path) -> str:
    p = Path(video_path).resolve()
    stat = p.stat()
    raw = f"{p.name}|{stat.st_size}|{int(stat.st_mtime)}".encode("utf-8")
    digest = hashlib.sha1(raw).hexdigest()[:10]
    safe_stem = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in p.stem)[:32]
    return f"{safe_stem}_{digest}"


class CacheManager:
    def __init__(self, settings: AppSettings, video_id: str):
        self.settings = settings
        self.video_id = video_id
        self.root = settings.paths.resolve(settings.paths.cache_dir) / video_id
        self.output_root = settings.paths.resolve(settings.paths.output_dir) / video_id
        self.root.mkdir(parents=True, exist_ok=True)
        self.output_root.mkdir(parents=True, exist_ok=True)

    def match_dir(self, match_id: str) -> Path:
        d = self.root / match_id
        d.mkdir(parents=True, exist_ok=True)
        return d

    def match_output_dir(self, match_id: str) -> Path:
        d = self.output_root / match_id
        d.mkdir(parents=True, exist_ok=True)
        return d

    def frames_dir(self, match_id: str) -> Path:
        d = self.match_dir(match_id) / "frames"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def thumbnails_dir(self) -> Path:
        d = self.root / "thumbnails"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def save_model(self, rel_path: str | Path, model: BaseModel) -> Path:
        target = self.root / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(model.model_dump_json(indent=2), encoding="utf-8")
        return target

    def load_model(self, rel_path: str | Path, cls: Type[T]) -> Optional[T]:
        target = self.root / rel_path
        if not target.exists():
            return None
        return cls.model_validate_json(target.read_text(encoding="utf-8"))

    def save_text(self, rel_path: str | Path, content: str) -> Path:
        target = self.root / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return target

    def load_text(self, rel_path: str | Path) -> Optional[str]:
        target = self.root / rel_path
        if not target.exists():
            return None
        return target.read_text(encoding="utf-8")

    def stage_status(self, match_id: str) -> dict:
        m = self.match_dir(match_id)
        return {
            "stage1_vision": (m / "vision_events.json").exists(),
            "stage2_audio": (m / "transcript.json").exists(),
            "stage3_story": (m / "story_graph.json").exists(),
            "stage3_edl": (m / "edl.json").exists(),
            "stage4_render": (m / "render_result.json").exists(),
        }

    def list_cached_videos(self) -> list[dict]:
        base = self.settings.paths.resolve(self.settings.paths.cache_dir)
        if not base.exists():
            return []
        items = []
        for sub in sorted(base.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            idx = sub / "matches.json"
            if idx.exists():
                try:
                    data = json.loads(idx.read_text(encoding="utf-8"))
                    items.append({
                        "video_id": sub.name,
                        "video": data.get("video", {}),
                        "match_count": len(data.get("matches", [])),
                    })
                except Exception:
                    continue
        return items
