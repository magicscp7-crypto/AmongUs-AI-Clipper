from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Optional, Tuple

import cv2
import numpy as np

from src.core.cache import CacheManager
from src.core.config import AppSettings
from src.core.media import probe_video, resolve_ffmpeg_bin, save_image_unicode
from src.core.models import MatchIndexFile, MatchSegment

ProgressCallback = Optional[Callable[[str, float], None]]


def _iter_lowres_frames_ffmpeg(
    video_path: str | Path, scan_fps: float, settings: AppSettings, width: int = 320, height: int = 180
) -> Iterator[Tuple[float, np.ndarray]]:
    """Stream downscaled BGR frames sequentially via FFmpeg pipe (10x+ faster than OpenCV seeking on 4GB+ MP4s)."""
    ffmpeg = resolve_ffmpeg_bin(settings)
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(video_path),
        "-vf",
        f"fps={scan_fps},scale={width}:{height}",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "pipe:1",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    frame_bytes = width * height * 3
    idx = 0
    try:
        assert proc.stdout is not None
        while True:
            buf = proc.stdout.read(frame_bytes)
            if len(buf) < frame_bytes:
                break
            frame = np.frombuffer(buf, dtype=np.uint8).reshape((height, width, 3))
            yield idx / scan_fps, frame
            idx += 1
    finally:
        if proc.stdout:
            proc.stdout.close()
        proc.wait()


def _classify_au_screen(frame: np.ndarray, luma_thresh: float) -> Tuple[str, float]:
    """Classify dark-background AU key screens:
    - 'opening': Opening faction/role reveal ('您的职业是...' / '未知阵营' / '伪装者阵营')
                 -> pure black bottom-left & bottom-right corners!
    - 'summary': End-of-match Victory/Defeat summary ('游戏总结 / 胜利 / 失败')
                 -> bright '退出' (bottom-left) & '再次游玩' (bottom-right) buttons!
    - 'none': anything else (gameplay, Airship spawn screen, room code, ejection sky)
    """
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    h, w = hsv.shape[:2]
    v = hsv[:, :, 2]
    s = hsv[:, :, 1]

    top_v = float(np.mean(v[: int(h * 0.10), : int(w * 0.80)]))
    if top_v > max(18.0, luma_thresh * 0.85):
        return "none", 0.0

    dark_bg = float(np.mean(v < 30))
    if not (0.38 <= dark_bg <= 0.91):
        return "none", 0.0

    # Check bottom-left ('退出') and bottom-right ('再次游玩') corners
    bl_v = float(np.mean(v[int(h * 0.72) : int(h * 0.96), int(w * 0.04) : int(w * 0.20)]))
    br_v = float(np.mean(v[int(h * 0.72) : int(h * 0.96), int(w * 0.80) : int(w * 0.96)]))
    # Far-left player roster table ('游戏总结' lists players at x: 5%~22%, y: 10%~55%; opening screen is pure black there)
    far_left_table = v[int(h * 0.10) : int(h * 0.55), int(w * 0.05) : int(w * 0.22)]
    left_text_ratio = float(np.mean(far_left_table > 125))

    # Upper-center colored title banner
    s_top = s[int(h * 0.08) : int(h * 0.38), int(w * 0.18) : int(w * 0.82)]
    v_top = v[int(h * 0.08) : int(h * 0.38), int(w * 0.18) : int(w * 0.82)]
    sat_top = float(np.mean((s_top > 105) & (v_top > 90)))

    # Lower-center colorful crewmates
    s_mid = s[int(h * 0.38) : int(h * 0.78), int(w * 0.12) : int(w * 0.88)]
    v_mid = v[int(h * 0.38) : int(h * 0.78), int(w * 0.12) : int(w * 0.88)]
    sat_mid = float(np.mean((s_mid > 95) & (v_mid > 75)))

    score = round(sat_top * 2.0 + sat_mid, 4)

    # Summary screen ('游戏总结' / 胜利 / 失败): has either Exit+PlayAgain buttons OR far-left roster table text.
    # Check this BEFORE 'opening' so a summary frame can NEVER be misclassified as an opening!
    if sat_top >= 0.038 and ((bl_v > 20.0 and br_v > 20.0) or left_text_ratio >= 0.015):
        return "summary", score

    if sat_top >= 0.042 and sat_mid >= 0.022:
        # Opening role reveal screen has pure black bottom corners, dark left edge, AND no far-left roster table
        left_v = float(np.mean(v[int(h * 0.15) : int(h * 0.85), : int(w * 0.08)]))
        if bl_v < 14.0 and br_v < 14.0 and left_v < 18.0 and left_text_ratio < 0.012:
            return "opening", score
    return "none", 0.0


def _is_role_draft_frame(frame: np.ndarray) -> bool:
    """Detect TheOtherUs-Edited Role Draft (轮抽选身份) overlay screen right before opening role reveal.

    Characterized by a dimmed/darkened backdrop (especially outer borders) with centered role-choice UI cards.
    """
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    h, w = hsv.shape[:2]
    v = hsv[:, :, 2]
    s = hsv[:, :, 1]

    # Dimmed outer top/bottom frame (distinct from bright Dropship lobby)
    top_v = float(np.mean(v[: int(h * 0.12), :]))
    bot_v = float(np.mean(v[int(h * 0.88) :, :]))
    if max(top_v, bot_v) > 88.0:
        return False

    dark_ratio = float(np.mean(v < 95))
    if not (0.42 <= dark_ratio <= 0.94):
        return False

    # Center area contains UI elements/role cards (not a pure solid black fade)
    center_v = v[int(h * 0.18) : int(h * 0.82), int(w * 0.15) : int(w * 0.85)]
    center_s = s[int(h * 0.18) : int(h * 0.82), int(w * 0.15) : int(w * 0.85)]
    ui_pixels = float(np.mean((center_v > 95) | ((center_s > 75) & (center_v > 65))))
    return ui_pixels >= 0.06


def _filter_false_openings_near_summaries(
    reveal_clusters: List[Tuple[float, float, float]],
    summary_clusters: List[Tuple[float, float]],
    pre_summary_window_sec: float = 35.0,
    post_summary_window_sec: float = 15.0,
) -> Tuple[List[Tuple[float, float, float]], List[Tuple[float, float]]]:
    """Remove false 'opening' clusters that are actually Victory/Defeat pre-summary flashes
    or post-summary ('正在等待主持人') transitions, and fold them into summary_clusters.
    """
    if not reveal_clusters or not summary_clusters:
        return reveal_clusters, summary_clusters

    updated_summaries = list(summary_clusters)
    clean_reveals: List[Tuple[float, float, float]] = []

    for r_start, r_peak, r_score in reveal_clusters:
        matched_sum_idx: Optional[int] = None
        for idx, (s_start, s_end) in enumerate(updated_summaries):
            # False opening occurs immediately before, overlapping, or right after a summary cluster
            if (s_start - pre_summary_window_sec) <= r_start <= (s_end + post_summary_window_sec):
                matched_sum_idx = idx
                break
        if matched_sum_idx is not None:
            s_start, s_end = updated_summaries[matched_sum_idx]
            updated_summaries[matched_sum_idx] = (min(s_start, r_start), max(s_end, r_peak + 3.0))
        else:
            clean_reveals.append((r_start, r_peak, r_score))

    return clean_reveals, updated_summaries


def _pair_matches_and_drop_disconnects(
    reveal_clusters: List[Tuple[float, float, float]],
    summary_clusters: List[Tuple[float, float]],
    draft_hits: List[float],
    duration_sec: float,
    min_match_sec: float,
) -> Tuple[List[Tuple[float, float]], Dict[int, float], Dict[int, float], int]:
    """Pair each opening reveal with its end-of-match summary screen and snap start to Role Draft (轮抽).

    When `summary_clusters` is non-empty (normal AU recording), any match whose POV player disconnected
    mid-game (i.e. has NO paired end-of-match summary screen before the next match's reveal) is dropped.
    Returns `(match_starts, match_end_hints, match_summary_thumbs, dropped_disconnect_count)`.
    """
    match_starts: List[Tuple[float, float]] = []
    match_end_hints: Dict[int, float] = {}
    match_summary_thumbs: Dict[int, float] = {}
    dropped_count = 0

    if not reveal_clusters:
        return match_starts, match_end_hints, match_summary_thumbs, dropped_count

    # Use a tighter 25s dedup gap when summary_clusters exist so a quick disconnect + remake
    # does not swallow the subsequent real match's opening reveal.
    dedup_gap = min(25.0, min_match_sec) if summary_clusters else min_match_sec
    dedup_reveals: List[Tuple[float, float]] = []
    for c_start, c_peak, _ in reveal_clusters:
        if not dedup_reveals or (c_start - dedup_reveals[-1][0]) >= dedup_gap:
            dedup_reveals.append((c_start, c_peak))

    prev_match_end = 0.0
    for idx, (c_start, c_peak) in enumerate(dedup_reveals):
        next_reveal = dedup_reveals[idx + 1][0] if idx + 1 < len(dedup_reveals) else duration_sec

        # Find the end summary cluster belonging to this match (strictly after reveal and before next reveal)
        hit = next(
            (
                pair
                for pair in summary_clusters
                if pair[0] >= max(c_start + 30.0, prev_match_end - 2.0) and pair[0] <= next_reveal
            ),
            None,
        )

        # If this recording has real summary screens, a reveal with NO paired summary means the POV
        # player disconnected or the match was aborted before settlement -> drop this match!
        if summary_clusters and hit is None:
            dropped_count += 1
            prev_match_end = max(prev_match_end, c_start + 15.0)
            continue

        out_idx = len(match_starts)
        draft_start = _find_role_draft_start_sec(
            reveal_start_sec=c_start,
            min_bound_sec=prev_match_end,
            draft_hits=draft_hits,
            max_lookback_sec=120.0,
        )
        match_starts.append((draft_start, c_peak))

        if hit is not None:
            match_summary_thumbs[out_idx] = hit[0]
            end_hint = min(duration_sec, hit[1])
            if idx + 1 < len(dedup_reveals):
                end_hint = min(end_hint, max(hit[0] + 4.0, next_reveal - 2.0))
            match_end_hints[out_idx] = end_hint
            prev_match_end = end_hint
        else:
            prev_match_end = next_reveal

    return match_starts, match_end_hints, match_summary_thumbs, dropped_count


def _find_role_draft_start_sec(
    reveal_start_sec: float,
    min_bound_sec: float,
    draft_hits: List[float],
    max_lookback_sec: float = 90.0,
) -> float:
    """Walk backward from `reveal_start_sec` to snap match start to the beginning of the Role Draft (轮抽) UI."""
    lo = max(min_bound_sec, reveal_start_sec - max_lookback_sec)
    hi = reveal_start_sec - 1.5
    if hi <= lo or not draft_hits:
        return max(min_bound_sec, reveal_start_sec - 2.0)

    cands = [t for t in draft_hits if lo <= t <= hi]
    if not cands:
        return max(min_bound_sec, reveal_start_sec - 2.0)

    # Require the draft run to reach within 16s of the role reveal
    if (reveal_start_sec - cands[-1]) > 16.0:
        return max(min_bound_sec, reveal_start_sec - 2.0)

    # Walk backward across contiguous draft hits (allow up to 6s brief transition gaps)
    run_start = cands[-1]
    run_end = cands[-1]
    for t in reversed(cands[:-1]):
        if (run_start - t) <= 6.0:
            run_start = t
        else:
            break

    # Require at least 6s of draft screen so brief dark flashes aren't mistaken for Role Draft
    if (run_end - run_start) >= 6.0:
        return round(max(min_bound_sec, run_start - 1.5), 2)
    return round(max(min_bound_sec, reveal_start_sec - 2.0), 2)


def _is_dark_opening_frame(frame: np.ndarray, luma_thresh: float) -> bool:
    """Fallback coarse dark transition detector (used only when no real AU role reveal frames exist)."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    top_band = float(np.mean(gray[: int(h * 0.14), :]))
    bot_band = float(np.mean(gray[int(h * 0.86) :, :]))
    border_luma = (top_band + bot_band) * 0.5
    overall_luma = float(np.mean(gray))
    return border_luma < luma_thresh and overall_luma < (luma_thresh * 2.2)


def run_stage0_segment(
    video_path: str | Path,
    settings: AppSettings,
    force: bool = False,
    progress_cb: ProgressCallback = None,
) -> MatchIndexFile:
    """Stage 0: Scan a multi-hour recording and accurately segment true AU matches."""
    video_info = probe_video(video_path, settings)
    cache = CacheManager(settings, video_info.video_id)

    if not force:
        cached = cache.load_model("matches.json", MatchIndexFile)
        if cached is not None:
            if progress_cb:
                progress_cb("已命中 Stage 0 拆局缓存", 1.0)
            return cached

    fps = video_info.fps or 30.0
    # Use at least 1.0 fps so 3-second opening role reveal screens are never missed
    scan_fps = max(1.0, settings.vision.segment_scan_fps)
    luma_thresh = settings.vision.thresholds.dark_frame_luma
    min_match_sec = settings.vision.min_match_duration_sec

    opening_hits: List[Tuple[float, float]] = []  # (ts, score)
    summary_hits: List[float] = []
    draft_hits: List[float] = []
    dark_runs: List[Tuple[float, float]] = []
    in_dark = False
    run_start = 0.0
    last_ts = 0.0

    for i, (ts, small) in enumerate(_iter_lowres_frames_ffmpeg(video_info.path, scan_fps, settings)):
        last_ts = ts
        kind, score = _classify_au_screen(small, luma_thresh)
        if kind == "opening":
            opening_hits.append((ts, score))
        elif kind == "summary":
            summary_hits.append(ts)
        elif _is_role_draft_frame(small):
            draft_hits.append(ts)

        is_dark = _is_dark_opening_frame(small, luma_thresh)
        if is_dark and not in_dark:
            in_dark = True
            run_start = ts
        elif not is_dark and in_dark:
            in_dark = False
            if ts - run_start >= 1.5:
                dark_runs.append((run_start, ts))

        if progress_cb and video_info.duration_sec > 0 and i % 30 == 0:
            progress_cb(
                f"正在扫描长录屏识别真开局与结算页 ({ts / 60:.1f} / {video_info.duration_sec / 60:.1f} 分钟)",
                min(0.92, ts / max(1.0, video_info.duration_sec)),
            )

    if in_dark:
        end_ts = min(video_info.duration_sec, last_ts)
        if end_ts - run_start >= 1.5:
            dark_runs.append((run_start, end_ts))

    # Group opening_hits into distinct match openings (consecutive hits within 15s belong to one reveal)
    reveal_clusters: List[Tuple[float, float, float]] = []  # (start_ts, peak_ts, peak_score)
    cur_cluster: List[Tuple[float, float]] = []
    for ts, sc in opening_hits:
        if not cur_cluster or (ts - cur_cluster[-1][0]) <= 15.0:
            cur_cluster.append((ts, sc))
        else:
            if len(cur_cluster) >= 2:
                peak_ts, peak_sc = max(cur_cluster, key=lambda x: x[1])
                reveal_clusters.append((cur_cluster[0][0], peak_ts, peak_sc))
            cur_cluster = [(ts, sc)]
    if len(cur_cluster) >= 2:
        peak_ts, peak_sc = max(cur_cluster, key=lambda x: x[1])
        reveal_clusters.append((cur_cluster[0][0], peak_ts, peak_sc))

    # Group summary_hits (Victory/Defeat) into end-of-match (first_hit_ts, end_ts) pairs
    # Picking first_hit_ts captures the clean table BEFORE "正在等待主持人" modal pops up,
    # while end_ts extends +5s so the full end summary is always preserved inside the match!
    summary_clusters: List[Tuple[float, float]] = []
    cur_sum: List[float] = []
    for ts in summary_hits:
        if not cur_sum or (ts - cur_sum[-1]) <= 15.0:
            cur_sum.append(ts)
        else:
            if len(cur_sum) >= 2:
                summary_clusters.append((cur_sum[0], min(video_info.duration_sec, cur_sum[-1] + 5.0)))
            cur_sum = [ts]
    if len(cur_sum) >= 2:
        summary_clusters.append((cur_sum[0], min(video_info.duration_sec, cur_sum[-1] + 5.0)))

    # CRITICAL: Filter out false 'opening' clusters that are actually Victory/Defeat flashes
    # right before/after the Exit/Play-Again summary screen!
    reveal_clusters, summary_clusters = _filter_false_openings_near_summaries(
        reveal_clusters, summary_clusters, pre_summary_window_sec=35.0, post_summary_window_sec=15.0
    )

    match_starts: List[Tuple[float, float]] = []  # (start_sec, thumb_sec)
    match_end_hints: Dict[int, float] = {}
    match_summary_thumbs: Dict[int, float] = {}
    dropped_disconnects = 0

    if reveal_clusters:
        match_starts, match_end_hints, match_summary_thumbs, dropped_disconnects = (
            _pair_matches_and_drop_disconnects(
                reveal_clusters=reveal_clusters,
                summary_clusters=summary_clusters,
                draft_hits=draft_hits,
                duration_sec=video_info.duration_sec,
                min_match_sec=min_match_sec,
            )
        )
    else:
        # Fallback for non-AU / synthetic test videos
        for r_start, _ in dark_runs:
            if not match_starts or (r_start - match_starts[-1][0]) >= min_match_sec:
                match_starts.append((r_start, r_start + 2.0))
        if not match_starts:
            match_starts = [(0.0, min(2.0, video_info.duration_sec * 0.2))]

    cap = cv2.VideoCapture(str(video_info.path))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频: {video_info.path}")

    try:
        matches: List[MatchSegment] = []
        thumb_dir = cache.thumbnails_dir()
        # Clean old thumbnails on rescan
        for old_jpg in thumb_dir.glob("*.jpg"):
            try:
                old_jpg.unlink()
            except OSError:
                pass

        for idx, (start_sec, thumb_ts) in enumerate(match_starts):
            default_end = (
                match_starts[idx + 1][0]
                if idx + 1 < len(match_starts)
                else video_info.duration_sec
            )
            end_sec = min(default_end, match_end_hints.get(idx, default_end))
            dur = end_sec - start_sec
            if dur < min(30.0, video_info.duration_sec * 0.5) and len(match_starts) > 1:
                continue

            match_num = len(matches) + 1
            match_id = f"match_{match_num:02d}"

            thumb_ts = max(start_sec, min(end_sec - 0.5, thumb_ts))
            thumb_frame = None
            for offset in (0.0, -1.5, 1.5, -3.0):
                cand_ts = max(start_sec, min(end_sec - 0.5, thumb_ts + offset))
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(cand_ts * fps))
                ok, cand_frame = cap.read()
                if not ok or cand_frame is None:
                    continue
                if _classify_au_screen(cv2.resize(cand_frame, (320, 180)), luma_thresh)[0] != "summary":
                    thumb_frame = cand_frame
                    break
                if thumb_frame is None:
                    thumb_frame = cand_frame
            thumb_path = None
            if thumb_frame is not None:
                thumb_resized = cv2.resize(thumb_frame, (640, 360))
                tp = thumb_dir / f"{match_id}_open.jpg"
                save_image_unicode(tp, thumb_resized, quality=85)
                thumb_path = str(tp)

            sum_thumb_path = None
            sum_ts = match_summary_thumbs.get(idx)
            if sum_ts is not None:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(sum_ts * fps))
                ok_s, sum_frame = cap.read()
                if ok_s and sum_frame is not None:
                    stp = thumb_dir / f"{match_id}_summary.jpg"
                    save_image_unicode(stp, cv2.resize(sum_frame, (1280, 720)), quality=88)
                    sum_thumb_path = str(stp)

            matches.append(
                MatchSegment(
                    match_id=match_id,
                    index=match_num,
                    start_sec=round(start_sec, 2),
                    end_sec=round(end_sec, 2),
                    duration_sec=round(dur, 2),
                    thumbnail_path=thumb_path,
                    summary_thumbnail_path=sum_thumb_path,
                    confidence=0.95 if reveal_clusters else 0.65,
                    selected=True,
                )
            )
    finally:
        cap.release()

    index_file = MatchIndexFile(video=video_info, matches=matches)
    cache.save_model("matches.json", index_file)
    if progress_cb:
        drop_note = f"（已自动过滤 {dropped_disconnects} 局主视角掉线/未结算对局）" if dropped_disconnects else ""
        progress_cb(f"拆局完成：共精准识别 {len(matches)} 局完整对局{drop_note}", 1.0)
    return index_file


def run_quick_preview_matches(
    index_file: MatchIndexFile,
    match_ids: List[str],
    settings: AppSettings,
    progress_cb: ProgressCallback = None,
) -> MatchIndexFile:
    """Fast 2-frame VLM preview per match (opening role + end-of-match '游戏总结' roster & fates)."""
    from src.core.config import load_crew_profile
    from src.llm.client import MultiRoleLLMClient
    from src.pipeline.stage1_vision import (
        _inspect_end_summary_with_vlm,
        _inspect_opening_with_vlm,
        _is_end_summary_frame,
    )

    cache = CacheManager(settings, index_file.video.video_id)
    crew = load_crew_profile(settings)
    llm = MultiRoleLLMClient(settings)
    if not llm.is_configured("vlm"):
        raise RuntimeError("快速预览需要配置 VLM 模型 API Key，请先在「模型与渲染设置」中配置。")

    targets = [m for m in index_file.matches if m.match_id in match_ids]
    video_exists = Path(index_file.video.path).exists()
    cap = cv2.VideoCapture(str(index_file.video.path)) if video_exists else None
    fps = index_file.video.fps or 30.0
    thumb_dir = cache.thumbnails_dir()

    try:
        for i, m in enumerate(targets):
            if progress_cb:
                progress_cb(f"正在快速预览 {m.match_id}（{i + 1}/{len(targets)}）...", i / max(1, len(targets)))

            open_path = Path(m.thumbnail_path) if m.thumbnail_path and Path(m.thumbnail_path).exists() else None
            open_is_summary = False
            if open_path is not None:
                img_open = cv2.imdecode(np.fromfile(str(open_path), dtype=np.uint8), cv2.IMREAD_COLOR)
                if img_open is not None:
                    open_is_summary = _is_end_summary_frame(
                        cv2.resize(img_open, (320, 180)), settings.vision.thresholds.dark_frame_luma
                    )

            # 1. Inspect opening thumbnail only if it is NOT already a summary screen
            pov_names = set()
            if open_path is not None and not open_is_summary:
                pov_player, role, faction, mods, map_name = _inspect_opening_with_vlm(llm, open_path)
                if pov_player:
                    pov_names.add(pov_player.strip().lower())
                    for p in crew.players:
                        if p.game_id.lower() == pov_player.strip().lower() or any(
                            a.lower() == pov_player.strip().lower() for a in p.aliases
                        ):
                            pov_names.add(p.game_id.lower())
                            pov_names.update(a.lower() for a in p.aliases if len(a) >= 2)
                            break
                if role and role not in ("未知", "未知职业"):
                    m.detected_role = role
                    m.detected_faction = faction

            # 2. Locate or capture end-of-match summary frame if not already saved
            sum_path = (
                Path(m.summary_thumbnail_path)
                if m.summary_thumbnail_path and Path(m.summary_thumbnail_path).exists()
                else None
            )
            if sum_path is None and open_is_summary and open_path is not None:
                sum_path = open_path
            if sum_path is None and cap is not None and cap.isOpened():
                probe_start = max(m.start_sec + 30.0, m.end_sec - 90.0)
                probe_end = min(index_file.video.duration_sec - 0.5, m.end_sec + 15.0)
                t = probe_start
                while t <= probe_end:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
                    ok, fr = cap.read()
                    if ok and fr is not None and _is_end_summary_frame(cv2.resize(fr, (320, 180)), settings.vision.thresholds.dark_frame_luma):
                        stp = thumb_dir / f"{m.match_id}_summary.jpg"
                        save_image_unicode(stp, cv2.resize(fr, (1280, 720)), quality=88)
                        m.summary_thumbnail_path = str(stp)
                        sum_path = stp
                        break
                    t += 2.5

            # 3. Run VLM on end-of-match summary to extract full roster & outcome text
            if sum_path is not None:
                summary = _inspect_end_summary_with_vlm(llm, sum_path)
                if summary is not None:
                    m.detected_outcome = " · ".join(
                        x for x in (summary.winner_banner, summary.winner_reason) if x
                    ) or "已识别结算"
                    lines = []
                    if m.detected_outcome:
                        lines.append(f"结局：{m.detected_outcome}")
                    for ep in summary.players:
                        mod_s = f"({ep.modifier})" if ep.modifier else ""
                        fate_s = f" - {ep.fate}" if ep.fate else ""
                        lines.append(f"{ep.name}: {ep.role}{mod_s}{fate_s}")
                        # Auto-fill POV player's role from end summary if opening frame missed it!
                        if (not m.detected_role or m.detected_role in ("未知", "未知职业")) and ep.name.lower() in pov_names and ep.role:
                            m.detected_role = ep.role
                    m.quick_preview_text = "\n".join(lines)
            elif not m.quick_preview_text:
                m.quick_preview_text = f"开局身份：{m.detected_role or '未知'}（未检出末尾结算页，可点击运行完整分析）"

            cache.save_model("matches.json", index_file)
    finally:
        if cap is not None:
            cap.release()

    if progress_cb:
        progress_cb(f"快速预览完成：已生成 {len(targets)} 局身份与结局简报", 1.0)
    return index_file
