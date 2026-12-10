from __future__ import annotations

from typing import Callable, Dict, Optional

from src.core.cache import CacheManager
from src.core.config import AppSettings, CrewProfile, load_crew_profile, load_settings
from src.core.models import (
    MatchAudioResult,
    MatchEDL,
    MatchIndexFile,
    MatchRenderResult,
    MatchSegment,
    MatchVisionResult,
    StoryGraph,
)
from src.pipeline.stage0_segment import run_stage0_segment
from src.pipeline.stage1_vision import run_stage1_vision
from src.pipeline.stage2_audio import auto_register_new_players, run_stage2_audio
from src.pipeline.stage3_director import run_stage3_director
from src.pipeline.stage4_render import run_stage4_render

ProgressCallback = Optional[Callable[[str, float], None]]


def _invalidate_downstream_cache(cache: CacheManager, match_id: str, from_stage: int) -> None:
    """Remove stale cache files for `from_stage` and all downstream stages before a forced rerun,
    so a mid-run failure never causes a subsequent resume to silently load outdated EDL/videos!
    """
    stage_files = {
        1: [f"{match_id}/vision_events.json"],
        2: [f"{match_id}/transcript.json"],
        3: [f"{match_id}/story_graph.json", f"{match_id}/story_graph.md", f"{match_id}/edl.json"],
        4: [f"{match_id}/render_result.json"],
    }
    for st in range(max(1, from_stage), 5):
        for rel in stage_files.get(st, []):
            p = cache.root / rel
            if p.exists():
                try:
                    p.unlink()
                except OSError:
                    pass


def run_match_pipeline(
    index_file: MatchIndexFile,
    match: MatchSegment,
    settings: Optional[AppSettings] = None,
    crew: Optional[CrewProfile] = None,
    from_stage: int = 1,
    force_from_stage: bool = False,
    progress_cb: ProgressCallback = None,
    editing_style_override: Optional[str] = None,
) -> Dict[str, object]:
    """Run Stages 1..4 for a single match with automatic disk caching."""
    s = settings or load_settings()
    c = crew or load_crew_profile(s)
    cache = CacheManager(s, index_file.video.video_id)

    if force_from_stage:
        _invalidate_downstream_cache(cache, match.match_id, from_stage)

    def _sub_cb(stage_idx: int, weight_start: float, weight_span: float):
        def _inner(msg: str, pct: float) -> None:
            if progress_cb:
                progress_cb(msg, min(1.0, weight_start + pct * weight_span))
        return _inner

    vision: MatchVisionResult = run_stage1_vision(
        video_path=index_file.video.path,
        match=match,
        cache=cache,
        settings=s,
        force=(force_from_stage and from_stage <= 1),
        progress_cb=_sub_cb(1, 0.0, 0.25),
    )

    # Silently append any newly discovered players from this match into crew_profile.yaml
    auto_register_new_players(vision, c, settings=s, persist=True)

    audio: MatchAudioResult = run_stage2_audio(
        video_info=index_file.video,
        match=match,
        vision=vision,
        cache=cache,
        settings=s,
        crew=c,
        force=(force_from_stage and from_stage <= 2),
        progress_cb=_sub_cb(2, 0.25, 0.25),
    )

    story: StoryGraph
    edl: MatchEDL
    story, edl = run_stage3_director(
        match=match,
        vision=vision,
        audio=audio,
        cache=cache,
        settings=s,
        crew=c,
        force=(force_from_stage and from_stage <= 3),
        progress_cb=_sub_cb(3, 0.50, 0.20),
        editing_style_override=editing_style_override,
    )

    render_res: MatchRenderResult = run_stage4_render(
        video_path=index_file.video.path,
        has_audio=(index_file.video.audio_tracks > 0),
        match=match,
        audio=audio,
        edl=edl,
        cache=cache,
        settings=s,
        crew=c,
        force=(force_from_stage and from_stage <= 4),
        progress_cb=_sub_cb(4, 0.70, 0.30),
        vision=vision,
    )

    # Update detected role back into matches.json index for UI convenience
    if vision.pov_role and vision.pov_role != "未知职业":
        match.detected_role = vision.pov_role
        match.detected_faction = vision.pov_faction
        cache.save_model("matches.json", index_file)

    return {
        "vision": vision,
        "audio": audio,
        "story": story,
        "edl": edl,
        "render": render_res,
    }


def run_full_video_pipeline(
    video_path: str,
    settings: Optional[AppSettings] = None,
    crew: Optional[CrewProfile] = None,
    match_ids: Optional[list[str]] = None,
    progress_cb: ProgressCallback = None,
) -> Dict[str, object]:
    """Run Stage 0 segmentation and then Stages 1..4 for selected (or all) matches."""
    s = settings or load_settings()
    c = crew or load_crew_profile(s)
    index_file = run_stage0_segment(video_path, s, progress_cb=progress_cb)

    targets = [
        m for m in index_file.matches if (match_ids is None or m.match_id in match_ids)
    ]
    results = {}
    for m in targets:
        results[m.match_id] = run_match_pipeline(
            index_file, m, settings=s, crew=c, progress_cb=progress_cb
        )
    return {"index": index_file, "results": results}
