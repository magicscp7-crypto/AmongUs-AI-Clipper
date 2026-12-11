from __future__ import annotations

import re
import subprocess
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from src.core.cache import CacheManager
from src.core.config import AppSettings, CrewProfile
from src.core.media import resolve_ffmpeg_bin
from src.core.models import (
    ClipPlan,
    ClipSegment,
    MatchAudioResult,
    MatchEDL,
    MatchRenderResult,
    MatchSegment,
    MatchVisionResult,
    RenderedClip,
    Utterance,
)

ProgressCallback = Optional[Callable[[str, float], None]]

_AUDIO_EXTS = {".mp3", ".wav", ".ogg", ".flac", ".m4a", ".aac"}
_BGM_MOODS = ("fastforward", "suspense", "comedy", "climax")
_SFX_TYPES = ("whoosh", "ding", "slap", "clown", "boom")

_DEFAULT_PALETTE = [
    "&H00FFFFFF",
    "&H0055CCFF",
    "&H0088FF88",
    "&H00FFAA66",
    "&H00FF88EE",
    "&H0066FFFF",
]


def scan_audio_assets(settings: AppSettings) -> Dict[str, Dict[str, List[str]]]:
    """Scan assets/bgm/<mood>/ and assets/sfx/<type>/ for available user audio files."""
    assets_root = settings.paths.resolve(settings.paths.assets_dir)
    bgm: Dict[str, List[str]] = {}
    for mood in _BGM_MOODS:
        d = assets_root / "bgm" / mood
        files = sorted(
            str(p) for p in d.iterdir() if p.is_file() and p.suffix.lower() in _AUDIO_EXTS
        ) if d.exists() else []
        bgm[mood] = files

    sfx: Dict[str, List[str]] = {}
    sfx_root = assets_root / "sfx"
    for stype in _SFX_TYPES:
        found: List[str] = []
        sub = sfx_root / stype
        if sub.exists() and sub.is_dir():
            found.extend(
                str(p) for p in sorted(sub.iterdir()) if p.is_file() and p.suffix.lower() in _AUDIO_EXTS
            )
        if sfx_root.exists():
            for p in sorted(sfx_root.iterdir()):
                if p.is_file() and p.suffix.lower() in _AUDIO_EXTS and p.stem.lower().startswith(stype):
                    if str(p) not in found:
                        found.append(str(p))
        sfx[stype] = found

    return {"bgm": bgm, "sfx": sfx}


def _wrap_center_quote(text: str, max_line_chars: int = 16) -> str:
    """Wrap a punchy center quote cleanly into at most 2 balanced lines for ASS rendering."""
    txt = text.strip()
    if len(txt) <= max_line_chars:
        return txt
    # Prefer splitting near midpoint on punctuation
    mid = len(txt) // 2
    best_split = -1
    best_dist = 999
    for idx, ch in enumerate(txt):
        if ch in "，,。！？!?；;、 " and 3 <= idx <= len(txt) - 3:
            dist = abs(idx - mid)
            if dist < best_dist:
                best_dist = dist
                best_split = idx
    if best_split != -1:
        left = txt[: best_split + 1].strip()
        right = txt[best_split + 1 :].strip()
        if left and right:
            return f"{left}\n{right}"
    return f"{txt[:mid]}\n{txt[mid:]}"


def _smooth_bgm_moods(timeline_map: List[Tuple[ClipSegment, float, float]]) -> List[str]:
    """Phase-continuous BGM smoothing:
    1. Short fast-forwards (<6.0s output) inside a meeting/phase keep the current phase's BGM track
       (only bumping volume slightly +4dB) instead of chopping to a different fastforward track every few seconds!
    2. Short (<5.0s) mood blips sandwiched between identical moods inherit the surrounding mood.
    """
    moods = [seg.bgm_mood for seg, _, _ in timeline_map]
    if len(moods) < 2:
        return moods
    smoothed = list(moods)

    # Pass 1: Keep phase BGM continuous across short (<6.0s) mid-meeting fast-forwards
    for i, (seg, out_s, out_e) in enumerate(timeline_map):
        if seg.mute and smoothed[i] == "fastforward" and (out_e - out_s) < 6.0:
            prev_m = smoothed[i - 1] if i > 0 else "none"
            next_m = moods[i + 1] if i + 1 < len(moods) else "none"
            if prev_m not in ("none", "fastforward"):
                smoothed[i] = prev_m
            elif next_m not in ("none", "fastforward"):
                smoothed[i] = next_m

    # Pass 2: Absorb tiny (<5.0s) mood blips sandwiched between identical moods
    for i in range(1, len(smoothed) - 1):
        _, out_s, out_e = timeline_map[i]
        if (out_e - out_s) < 5.0 and smoothed[i - 1] == smoothed[i + 1] and smoothed[i] != smoothed[i - 1]:
            smoothed[i] = smoothed[i - 1]
    return smoothed


def _select_rotated_asset(candidates: List[str], seed_key: str, slot_idx: int) -> str:
    """Deterministically rotate through all available BGM/SFX variants instead of repeating candidates[0]."""
    if len(candidates) <= 1:
        return candidates[0]
    base = sum(ord(ch) for ch in seed_key)
    return candidates[(base + slot_idx) % len(candidates)]


def _ass_time(sec: float) -> str:
    sec = max(0.0, sec)
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = sec % 60.0
    cs = int(round((s - int(s)) * 100))
    si = int(s)
    if cs >= 100:
        cs = 0
        si += 1
    return f"{h}:{m:02d}:{si:02d}.{cs:02d}"


def _smooth_utterances_for_display(utterances: List[Utterance]) -> List[Utterance]:
    """Merge tiny same-speaker orphan fragments (<=3 chars, gap <0.35s) and enforce minimum 0.55s display time."""
    if not utterances:
        return []
    merged: List[Utterance] = []
    for u in utterances:
        txt = (u.text or "").strip()
        if not txt or txt.startswith("[离线占位"):
            continue
        if merged:
            prev = merged[-1]
            gap = u.start_sec - prev.end_sec
            same_spk = (prev.speaker_name == u.speaker_name)
            if same_spk and 0.0 <= gap <= 0.35 and len(txt) <= 3 and len(prev.text) <= 26:
                sep = "" if prev.text.endswith(("，", ",", "。", "！", "!", "？", "?")) else "，"
                merged[-1] = prev.model_copy(
                    update={
                        "end_sec": max(prev.end_sec, u.end_sec),
                        "abs_end_sec": max(prev.abs_end_sec, u.abs_end_sec),
                        "text": f"{prev.text}{sep}{txt}",
                    }
                )
                continue
        merged.append(u.model_copy(update={"text": txt}))

    # Enforce minimum 0.55s display duration without overlapping the next utterance
    for i, u in enumerate(merged):
        dur = u.end_sec - u.start_sec
        if dur < 0.55:
            cap_end = merged[i + 1].start_sec - 0.04 if (i + 1 < len(merged)) else (u.start_sec + 0.65)
            new_e = min(cap_end, u.start_sec + 0.6)
            if new_e > u.end_sec:
                merged[i] = u.model_copy(update={"end_sec": round(new_e, 2)})
    return merged


def _find_safe_split_pos(text: str, target: int, protected_terms: Optional[List[str]] = None) -> int:
    """Find a split index near `target` that never slices through a protected player/room/role name."""
    if not protected_terms:
        return target
    spans: List[Tuple[int, int]] = []
    for term in protected_terms:
        if not term or len(term) < 2:
            continue
        start = 0
        while True:
            pos = text.find(term, start)
            if pos == -1:
                break
            spans.append((pos, pos + len(term)))
            start = pos + len(term)
    if not spans:
        return target
    for s, e in spans:
        if s < target < e:
            # Prefer snapping to whichever edge is closer (and >= 2 chars from start)
            if s >= 2 and (target - s) <= (e - target):
                return s
            if e <= len(text) - 1:
                return e
            if s >= 2:
                return s
    return target


def _split_subtitle_chunks(
    text: str,
    max_chars: int = 24,
    protected_terms: Optional[List[str]] = None,
) -> List[str]:
    """Split long utterance text by punctuation into balanced, token-safe single-line subtitle cues."""
    clean_text = (text or "").strip()
    if not clean_text:
        return [text]
    parts = [p.strip() for p in re.split(r"(?<=[。！？!?，,；;])", clean_text) if p.strip()]
    chunks: List[str] = []
    buf = ""
    for p in parts:
        if len(buf) + len(p) <= max_chars:
            buf += p
        else:
            if buf:
                chunks.append(buf)
            while len(p) > max_chars:
                # Balanced split if remaining length <= 2 * max_chars, else split near max_chars
                target = (len(p) // 2) if len(p) <= max_chars * 2 else max_chars
                cut = _find_safe_split_pos(p, target, protected_terms)
                cut = max(2, min(len(p) - 1, cut))
                chunks.append(p[:cut].strip())
                p = p[cut:].strip()
            buf = p
    if buf:
        chunks.append(buf)

    # Rebalance trailing orphan fragment (<=3 chars) into the previous chunk if combined length is reasonable
    if len(chunks) >= 2 and len(chunks[-1].rstrip("。，,.！!？?")) <= 3:
        combined = chunks[-2] + chunks[-1]
        if len(combined) <= max_chars + 4:
            chunks[-2] = combined
            chunks.pop()
        else:
            mid = _find_safe_split_pos(combined, len(combined) // 2, protected_terms)
            if 3 <= mid <= len(combined) - 3:
                chunks[-2] = combined[:mid].strip()
                chunks[-1] = combined[mid:].strip()

    # Clean dangling trailing commas on intermediate chunks for cleaner broadcast captions
    cleaned_chunks: List[str] = []
    for idx, ch in enumerate(chunks):
        c = ch.strip()
        if idx < len(chunks) - 1 and c.endswith(("，", ",")):
            c = c[:-1].strip()
        if c:
            cleaned_chunks.append(c)
    return cleaned_chunks or [clean_text]


def _escape_ass_text(text: str) -> str:
    return text.replace("\\", "\\\\").replace("{", "\\{").replace("}", "\\}").replace("\n", "\\N")


def _escape_ffmpeg_filter_path(path: Path) -> str:
    """Escape path for FFmpeg libass filter on Windows (e.g., D:/foo -> D\\:/foo)."""
    s = str(path.resolve()).replace("\\", "/")
    s = s.replace(":", "\\:")
    s = s.replace("'", "\\'")
    return s


def _build_atempo_chain(speed: float) -> str:
    """Chain FFmpeg atempo filters cleanly for speeds outside [0.5, 2.0]."""
    if abs(speed - 1.0) < 0.01:
        return "anull"
    parts: List[str] = []
    rem = speed
    while rem > 2.0:
        parts.append("atempo=2.0")
        rem /= 2.0
    while rem < 0.5:
        parts.append("atempo=0.5")
        rem /= 0.5
    parts.append(f"atempo={rem:.4f}")
    return ",".join(parts)


def _build_render_blocks(
    plan: ClipPlan,
    enable_freeze_frame: bool = True,
    enable_zoom_effect: bool = True,
) -> List[Tuple[ClipSegment, float, float, Optional[Dict[str, object]]]]:
    """Build final ordered render blocks: (seg, out_start, out_end, fx_info).

    - Freeze-frame (`BwEffectWindow.freeze_sec > 0.05`): splits a normal/payoff segment into [pre, FREEZE, post].
    - Zoom-in (`ZoomEffectWindow`): splits a normal/payoff segment into [pre, ZOOM, post] so zoom is applied
      linearly on ONLY that 1.5~3s block (ZERO split/overlay RAM buffering, completely immune to FFmpeg OOM!).
    """
    ordered: List[ClipSegment] = []
    if plan.hook_segment is not None:
        ordered.append(plan.hook_segment)
    ordered.extend(plan.segments)

    freeze_points: List[Tuple[float, float, bool]] = []
    if enable_freeze_frame and plan.bw_windows:
        for bw in plan.bw_windows:
            if bw.freeze_sec > 0.05:
                freeze_points.append((bw.start_sec, bw.freeze_sec, bool(bw.vignette)))
        freeze_points.sort(key=lambda x: x[0])

    # Pass 1: Insert freeze-frame blocks
    used_freeze_idx = set()
    after_freeze: List[Tuple[ClipSegment, Optional[Dict[str, object]]]] = []
    for seg in ordered:
        if seg.role in ("hook", "flashback", "speedup") or seg.mute or not freeze_points:
            after_freeze.append((seg, None))
            continue

        cur_seg = seg
        for f_idx, (f_ts, f_dur, f_vig) in enumerate(freeze_points):
            if f_idx in used_freeze_idx:
                continue
            if cur_seg.start_sec + 0.15 < f_ts < cur_seg.end_sec - 0.15:
                used_freeze_idx.add(f_idx)
                left_seg = cur_seg.model_copy(update={"end_sec": round(f_ts, 2)})
                freeze_seg = cur_seg.model_copy(
                    update={
                        "start_sec": round(f_ts, 2),
                        "end_sec": round(f_ts, 2),
                        "speed": 1.0,
                        "mute": True,
                        "bgm_mood": "none",
                        "badge_text": "",
                    }
                )
                right_seg = cur_seg.model_copy(update={"start_sec": round(f_ts, 2)})
                after_freeze.append((left_seg, None))
                after_freeze.append(
                    (
                        freeze_seg,
                        {
                            "kind": "freeze",
                            "freeze_ts": round(f_ts, 2),
                            "freeze_sec": round(f_dur, 2),
                            "vignette": f_vig,
                        },
                    )
                )
                cur_seg = right_seg
        after_freeze.append((cur_seg, None))

    # Pass 2: Split normal/payoff/slowmo segments cleanly around zoom_windows (linear zero-RAM zoom!)
    zoom_list = sorted(plan.zoom_windows, key=lambda z: z.start_sec) if (enable_zoom_effect and plan.zoom_windows) else []
    expanded: List[Tuple[ClipSegment, Optional[Dict[str, object]]]] = []
    for seg, fx in after_freeze:
        if fx is not None or seg.role in ("hook", "flashback", "speedup") or seg.mute or not zoom_list:
            expanded.append((seg, fx))
            continue
        cur_seg = seg
        for zw in zoom_list:
            ov_s = max(cur_seg.start_sec, zw.start_sec)
            ov_e = min(cur_seg.end_sec, zw.end_sec)
            if ov_e - ov_s < 0.25:
                continue
            if ov_s - cur_seg.start_sec >= 0.15:
                expanded.append((cur_seg.model_copy(update={"end_sec": round(ov_s, 2)}), None))
            else:
                ov_s = cur_seg.start_sec
            has_right = (cur_seg.end_sec - ov_e) >= 0.15
            mid_e = round(ov_e, 2) if has_right else cur_seg.end_sec
            expanded.append(
                (
                    cur_seg.model_copy(update={"start_sec": round(ov_s, 2), "end_sec": mid_e}),
                    {"kind": "zoom", "scale": float(zw.scale)},
                )
            )
            if has_right:
                cur_seg = cur_seg.model_copy(update={"start_sec": mid_e})
            else:
                cur_seg = None  # type: ignore[assignment]
                break
        if cur_seg is not None and (cur_seg.end_sec - cur_seg.start_sec) >= 0.1:
            expanded.append((cur_seg, None))

    mapped: List[Tuple[ClipSegment, float, float, Optional[Dict[str, object]]]] = []
    cursor = 0.0
    for seg, fx_info in expanded:
        if fx_info is not None and fx_info.get("kind") == "freeze":
            dur = float(fx_info["freeze_sec"])
        else:
            dur = (seg.end_sec - seg.start_sec) / seg.speed
        mapped.append((seg, cursor, cursor + dur, fx_info))
        cursor += dur
    return mapped


def _build_output_timeline_map(
    plan: ClipPlan,
    enable_freeze_frame: bool = False,
) -> List[Tuple[ClipSegment, float, float]]:
    """Return list of (seg, out_start_sec, out_end_sec) in final rendered order."""
    blocks = _build_render_blocks(plan, enable_freeze_frame=enable_freeze_frame)
    return [(seg, out_s, out_e) for seg, out_s, out_e, _ in blocks]


def _map_match_ts_to_output(
    match_ts: float,
    timeline_map: List[Tuple[ClipSegment, float, float]],
    skip_hook: bool = True,
) -> Optional[float]:
    """Map a match-relative timestamp onto the rendered output timeline (skipping hook/flashback/freeze inserts)."""
    for seg, out_s, out_e in timeline_map:
        if skip_hook and seg.role in ("hook", "flashback"):
            continue
        if seg.end_sec <= seg.start_sec + 1e-4:
            # Zero-source-span freeze block: skip for normal timestamp mapping
            continue
        if seg.start_sec <= match_ts <= seg.end_sec:
            return out_s + (match_ts - seg.start_sec) / seg.speed
    return None


def generate_ass_subtitles(
    plan: ClipPlan,
    audio: MatchAudioResult,
    crew: CrewProfile,
    settings: AppSettings,
    out_ass: Path,
    vision: Optional[MatchVisionResult] = None,
) -> Path:
    """Generate color-coded ASS subtitles + fast-forward badges/summaries + dynamic punchline callouts + chapter cards."""
    rc = settings.render
    color_map: Dict[str, str] = {}
    protected_terms: List[str] = []
    for p in crew.players:
        color_map[p.game_id] = p.subtitle_hex
        if len(p.game_id) >= 2:
            protected_terms.append(p.game_id)
        for a in p.aliases:
            color_map[a] = p.subtitle_hex
    for mp in crew.custom_maps:
        for rm in mp.rooms:
            if len(rm) >= 2:
                protected_terms.append(rm)
    for r in crew.custom_roles:
        if len(r.name) >= 2:
            protected_terms.append(r.name)
    protected_terms = sorted(set(protected_terms), key=len, reverse=True)

    display_utterances = _smooth_utterances_for_display(audio.utterances)

    speakers: Dict[str, str] = {"Default": "&H00FFFFFF"}
    for idx, u in enumerate(display_utterances):
        if u.speaker_name not in speakers:
            speakers[u.speaker_name] = color_map.get(
                u.speaker_name, _DEFAULT_PALETTE[idx % len(_DEFAULT_PALETTE)]
            )

    style_lines = [
        f"Style: Default,{rc.subtitle_font},{rc.subtitle_font_size},&H00FFFFFF,&H000000FF,&H00101010,&H80000000,-1,0,0,0,100,100,0,0,1,3,1,2,40,40,42,1",
        f"Style: Badge,{rc.subtitle_font},48,&H0022D3FF,&H000000FF,&HE60B0F18,&HE60B0F18,-1,0,0,0,100,100,0,0,3,14,2,9,40,210,30,1",
        f"Style: HookBanner,{rc.subtitle_font},56,&H0033DDFF,&H000000FF,&H00000000,&H90000000,-1,0,0,0,100,100,0,0,1,4,2,8,40,40,34,1",
        f"Style: MeetingSummary,{rc.subtitle_font},42,&H0066EEFF,&H000000FF,&H00101010,&HB0000000,-1,0,0,0,100,100,0,0,3,6,0,2,50,50,48,1",
        # V5 饭堂时刻规范：左上角高对比发言人铭牌（避开顶部绿色任务条 y=106）+ 右上角高对比事件角标（避开聊天/设置图标）
        f"Style: SpeakerSpotlight,{rc.subtitle_font},48,&H00FFFFFF,&H000000FF,&HE60B0F18,&HE60B0F18,-1,0,0,0,100,100,0,0,3,14,2,7,36,48,106,1",
        f"Style: CenterQuote,{rc.subtitle_font},88,&H0000D4FF,&H000000FF,&H000D0D0D,&HA0000000,-1,0,0,0,100,100,0,0,1,8,3,2,80,80,340,1",
        f"Style: CenterPunchline,{rc.subtitle_font},100,&H000091FF,&H000000FF,&H000D0D0D,&HA0000000,-1,0,0,0,100,100,0,0,1,8,3,2,80,80,340,1",
        f"Style: CenterAccuse,{rc.subtitle_font},96,&H00303BFF,&H000000FF,&H00FFFFFF,&HA0000000,-1,0,0,0,100,100,0,0,1,7,3,2,80,80,340,1",
        f"Style: CenterReveal,{rc.subtitle_font},98,&H00FFE500,&H000000FF,&H000D0D0D,&HA0000000,-1,0,0,0,100,100,0,0,1,8,3,2,80,80,340,1",
        # V2/V3 饭堂风吐槽花字样式（中上方弹出）
        f"Style: CalloutFlag,{rc.subtitle_font},56,&H0033EEFF,&H000000FF,&H00101010,&H90000000,-1,0,0,0,100,100,0,0,1,5,2,8,40,40,92,1",
        f"Style: CalloutClown,{rc.subtitle_font},58,&H006666FF,&H000000FF,&H00101010,&H90000000,-1,0,0,0,100,100,0,0,1,5,2,8,40,40,92,1",
        f"Style: CalloutTwist,{rc.subtitle_font},58,&H00FF88EE,&H000000FF,&H00101010,&H90000000,-1,0,0,0,100,100,0,0,1,5,2,8,40,40,92,1",
        f"Style: CalloutRoast,{rc.subtitle_font},54,&H0066FFAA,&H000000FF,&H00101010,&H90000000,-1,0,0,0,100,100,0,0,1,5,2,8,40,40,92,1",
        # V5 上帝视角复盘批注卡（深蓝底金字框）+ 闪回徽章 + 滑入式章节条
        f"Style: CalloutInfoGap,{rc.subtitle_font},42,&H0055DDFF,&H000000FF,&HD030180A,&HD030180A,-1,0,0,0,100,100,0,0,3,12,0,8,50,50,82,1",
        f"Style: FlashbackBanner,{rc.subtitle_font},48,&H0088DDFF,&H000000FF,&H00181818,&HA0000000,-1,0,0,0,100,100,0,0,3,10,0,8,40,40,36,1",
        f"Style: ChapterBanner,{rc.subtitle_font},40,&H00FFFFFF,&H000000FF,&HC8181008,&HC8181008,-1,0,0,0,100,100,0,0,3,12,0,7,48,48,112,1",
    ]
    for spk, hex_color in speakers.items():
        if spk == "Default":
            continue
        safe_style = f"SPK_{abs(hash(spk)) % 100000}"
        style_lines.append(
            f"Style: {safe_style},{rc.subtitle_font},{rc.subtitle_font_size},{hex_color},&H000000FF,&H00101010,&H80000000,-1,0,0,0,100,100,0,0,1,3,1,2,40,40,42,1"
        )

    header = "\n".join(
        [
            "[Script Info]",
            f"Title: {plan.title}",
            "ScriptType: v4.00+",
            f"PlayResX: {rc.width}",
            f"PlayResY: {rc.height}",
            "WrapStyle: 0",
            "",
            "[V4+ Styles]",
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
            *style_lines,
            "",
            "[Events]",
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
        ]
    )

    render_blocks = _build_render_blocks(
        plan,
        enable_freeze_frame=rc.enable_freeze_frame,
        enable_zoom_effect=rc.enable_zoom_effect,
    )
    timeline_map = [(seg, out_s, out_e) for seg, out_s, out_e, _ in render_blocks]
    dialogues: List[str] = []

    for seg, out_cursor, out_end, fx_info in render_blocks:
        if fx_info is not None and fx_info.get("kind") == "freeze":
            # Freeze-frame block: keep screen clean for callout impact
            continue
        if seg.role == "hook":
            badge = _escape_ass_text(seg.badge_text or "🔥 高能预警")
            dialogues.append(
                f"Dialogue: 2,{_ass_time(out_cursor)},{_ass_time(out_end)},HookBanner,,0,0,0,,{badge}"
            )
        elif seg.role == "flashback":
            badge = _escape_ass_text(seg.badge_text or "⏪ 几分钟前 · 经典回顾")
            dialogues.append(
                f"Dialogue: 2,{_ass_time(out_cursor)},{_ass_time(out_end)},FlashbackBanner,,0,0,0,,{{\\fad(120,160)}}{badge}"
            )
        elif seg.role == "slowmo":
            badge = _escape_ass_text(seg.badge_text or f"⚡ {seg.speed:.1f}x 高光慢放")
            dialogues.append(
                f"Dialogue: 2,{_ass_time(out_cursor)},{_ass_time(out_end)},Badge,,0,0,0,,{{\\fad(100,120)}}{badge}"
            )
        elif seg.speed > 1.05 or seg.badge_text:
            badge = _escape_ass_text(seg.badge_text or f"⏩ {seg.speed:.0f}x")
            dialogues.append(
                f"Dialogue: 2,{_ass_time(out_cursor)},{_ass_time(out_end)},Badge,,0,0,0,,{badge}"
            )

        # During muted fast-forward: respect fastforward_summary_mode ('smart' | 'minimal' | 'off' | 'rolling')
        if seg.mute:
            if rc.fastforward_summary_mode == "off":
                continue
            rendered_beats = False
            if rc.fastforward_summary_mode in ("rolling", "smart") and seg.summary_beats:
                for beat in seg.summary_beats:
                    bs = max(seg.start_sec, beat.start_sec)
                    be = min(seg.end_sec, beat.end_sec)
                    if be - bs < 0.2 or not beat.text or not beat.text.strip():
                        continue
                    b_out_s = out_cursor + (bs - seg.start_sec) / seg.speed
                    b_out_e = out_cursor + (be - seg.start_sec) / seg.speed
                    if b_out_e - b_out_s < 0.15:
                        continue
                    if rc.fastforward_summary_mode == "rolling":
                        spk_tag = f"｜{beat.speaker.strip()}" if beat.speaker and beat.speaker.strip() else ""
                        label_txt = f"【快进总结{spk_tag}】{beat.text.strip()}"
                    else:
                        spk_tag = f"{beat.speaker.strip()}：" if beat.speaker and beat.speaker.strip() else ""
                        label_txt = f"⏩ {spk_tag}{beat.text.strip()}"
                    summary_escaped = _escape_ass_text(label_txt)
                    dialogues.append(
                        f"Dialogue: 2,{_ass_time(b_out_s)},{_ass_time(b_out_e)},MeetingSummary,,0,0,0,,{{\\fad(100,100)}}{summary_escaped}"
                    )
                    rendered_beats = True
            if (not rendered_beats) and seg.summary_text and seg.summary_text.strip():
                prefix_lbl = "【快进总结】" if rc.fastforward_summary_mode == "rolling" else "⏩ "
                summary_escaped = _escape_ass_text(f"{prefix_lbl}{seg.summary_text.strip()}")
                dialogues.append(
                    f"Dialogue: 2,{_ass_time(out_cursor)},{_ass_time(out_end)},MeetingSummary,,0,0,0,,{{\\fad(100,100)}}{summary_escaped}"
                )
            continue

        # V3: Speaker Spotlight nameplate (高光谁在发言)
        if rc.show_speaker_spotlight and seg.role not in ("hook", "flashback"):
            spot_spk = seg.focus_speaker.strip()
            if not spot_spk:
                for u in display_utterances:
                    if min(seg.end_sec, u.end_sec) - max(seg.start_sec, u.start_sec) >= 0.3:
                        if u.speaker_name and u.speaker_name != "未知玩家":
                            spot_spk = u.speaker_name
                            break
            if spot_spk and spot_spk != "未知玩家":
                spk_hex = speakers.get(spot_spk, color_map.get(spot_spk, "&H0055EEFF"))
                spot_txt = _escape_ass_text(f"● {spot_spk} 发言中")
                dialogues.append(
                    f"Dialogue: 2,{_ass_time(out_cursor)},{_ass_time(out_end)},SpeakerSpotlight,{spot_spk},0,0,0,,{{\\c{spk_hex}\\fad(100,100)}}{spot_txt}"
                )

        # V3/V3.1: Key-Quotes-Only OR Smart-Dual (strictly non-overlapping: center big quote on punchlines,
        # clean bottom white subtitle on surrounding 1.0x speech so no 5s speaking gaps exist!)
        if rc.subtitle_mode in ("key_quotes_only", "smart_dual"):
            # Spec pop-in: 1.35 -> 1.0 in 0.18s + 0.12s fade-out
            quote_pop = r"{\fscx135\fscy135\t(0,180,\fscx100\fscy100)\fad(0,120)}"
            emph_style_map = {
                "normal": "CenterQuote",         # 普通金句 · 黄 #FFD400
                "punchline": "CenterPunchline",  # 立Flag/爆笑 · 橙 #FF9100
                "accuse": "CenterAccuse",        # 指控/危险 · 红 #FF3B30
                "reveal": "CenterReveal",        # 反转/打脸 · 青 #00E5FF
            }
            quote_out_windows: List[Tuple[float, float]] = []
            for q in seg.highlight_quotes:
                qs = max(seg.start_sec, q.start_sec)
                qe = min(seg.end_sec, q.end_sec)
                if qe - qs < 0.2 or not q.text or not q.text.strip():
                    continue
                q_out_s = out_cursor + (qs - seg.start_sec) / seg.speed
                q_out_e = out_cursor + (qe - seg.start_sec) / seg.speed
                if q_out_e - q_out_s < 0.25:
                    continue
                q_spk = q.speaker.strip() or seg.focus_speaker.strip()
                st_name = emph_style_map.get(q.emphasis, "CenterQuote")
                wrapped = _escape_ass_text(_wrap_center_quote(q.text.strip(), max_line_chars=12))
                dialogues.append(
                    f"Dialogue: 2,{_ass_time(q_out_s)},{_ass_time(q_out_e)},{st_name},{q_spk},0,0,0,,{quote_pop}{wrapped}"
                )
                quote_out_windows.append((q_out_s, q_out_e))

            if rc.subtitle_mode == "key_quotes_only":
                if quote_out_windows:
                    continue
                # Fallback if segment has no highlight_quotes yet: render at most 2 concise utterances in CenterQuote style
                fallback_utts = [
                    u for u in display_utterances
                    if min(seg.end_sec, u.end_sec) - max(seg.start_sec, u.start_sec) >= 0.25
                    and u.text
                    and not u.text.startswith("[离线占位")
                ][:2]
                for u in fallback_utts:
                    vis_s = max(seg.start_sec, u.start_sec)
                    vis_e = min(seg.end_sec, u.end_sec)
                    out_s = out_cursor + (vis_s - seg.start_sec) / seg.speed
                    out_e = out_cursor + (vis_e - seg.start_sec) / seg.speed
                    short_txt = _escape_ass_text(_wrap_center_quote(u.text.strip()[:18], max_line_chars=12))
                    dialogues.append(
                        f"Dialogue: 2,{_ass_time(out_s)},{_ass_time(out_e)},CenterQuote,{u.speaker_name},0,0,0,,{quote_pop}{short_txt}"
                    )
                continue

            # smart_dual: fill non-quote 1.0x speaking moments with clean bottom Default white subtitles (NO overlap!)
            for u in display_utterances:
                ov_s = max(seg.start_sec, u.start_sec)
                ov_e = min(seg.end_sec, u.end_sec)
                if ov_e - ov_s < 0.15 or not u.text or u.text.startswith("[离线占位"):
                    continue
                sub_chunks = _split_subtitle_chunks(u.text, max_chars=20, protected_terms=protected_terms)
                total_chars = max(1, sum(len(c) for c in sub_chunks))
                full_span = max(0.2, u.end_sec - u.start_sec)
                src_cursor = u.start_sec
                for c_idx, chunk_txt in enumerate(sub_chunks):
                    chunk_dur = full_span * (len(chunk_txt) / total_chars)
                    c_src_s = src_cursor
                    c_src_e = u.end_sec if c_idx == len(sub_chunks) - 1 else (src_cursor + chunk_dur)
                    src_cursor = c_src_e
                    vis_s = max(seg.start_sec, c_src_s)
                    vis_e = min(seg.end_sec, c_src_e)
                    if vis_e - vis_s < 0.15:
                        continue
                    out_s = out_cursor + (vis_s - seg.start_sec) / seg.speed
                    out_e = out_cursor + (vis_e - seg.start_sec) / seg.speed
                    if any(min(out_e, qe) - max(out_s, qs) > 0.15 for qs, qe in quote_out_windows):
                        continue
                    text = _escape_ass_text(chunk_txt)
                    dialogues.append(
                        f"Dialogue: 1,{_ass_time(out_s)},{_ass_time(out_e)},Default,{u.speaker_name},0,0,0,,{text}"
                    )
            continue

        for u in display_utterances:
            ov_s = max(seg.start_sec, u.start_sec)
            ov_e = min(seg.end_sec, u.end_sec)
            if ov_e - ov_s < 0.15:
                continue
            style_name = (
                f"SPK_{abs(hash(u.speaker_name)) % 100000}"
                if u.speaker_name in speakers and u.speaker_name != "Default"
                else "Default"
            )
            prefix = f"【{u.speaker_name}】" if u.speaker_name and u.speaker_name != "未知玩家" else ""
            sub_chunks = _split_subtitle_chunks(u.text, max_chars=24, protected_terms=protected_terms)
            total_chars = max(1, sum(len(c) for c in sub_chunks))

            # CRITICAL: Distribute chunks across the utterance's TRUE full duration [u.start_sec, u.end_sec]
            # (never squeeze a 12s utterance into a 6s trimmed segment!), then clip to [seg.start_sec, seg.end_sec].
            full_span = max(0.2, u.end_sec - u.start_sec)
            src_cursor = u.start_sec
            first_visible = True
            for c_idx, chunk_txt in enumerate(sub_chunks):
                chunk_dur = full_span * (len(chunk_txt) / total_chars)
                c_src_s = src_cursor
                c_src_e = u.end_sec if c_idx == len(sub_chunks) - 1 else (src_cursor + chunk_dur)
                src_cursor = c_src_e

                # Clip this sub-chunk to the current EDL segment window
                vis_s = max(seg.start_sec, c_src_s)
                vis_e = min(seg.end_sec, c_src_e)
                if vis_e - vis_s < 0.12:
                    continue
                out_s = out_cursor + (vis_s - seg.start_sec) / seg.speed
                out_e = out_cursor + (vis_e - seg.start_sec) / seg.speed
                label = prefix if first_visible else ""
                first_visible = False
                text = _escape_ass_text(f"{label}{chunk_txt}")
                dialogues.append(
                    f"Dialogue: 1,{_ass_time(out_s)},{_ass_time(out_e)},{style_name},{u.speaker_name},0,0,0,,{text}"
                )

    # V2/V5: Render animated punchline callouts + God-mode info_gap cards
    total_out = timeline_map[-1][2] if timeline_map else 0.0
    if rc.enable_callouts and plan.callouts:
        style_lookup = {
            "flag": "CalloutFlag",
            "clown": "CalloutClown",
            "twist": "CalloutTwist",
            "roast": "CalloutRoast",
            "info_gap": "CalloutInfoGap",
        }
        pop_anim = r"{\fscx60\fscy60\t(0,160,\fscx112\fscy112)\t(160,260,\fscx100\fscy100)}"
        info_anim = r"{\fad(160,220)}"
        for co in plan.callouts:
            out_ts = _map_match_ts_to_output(co.start_sec, timeline_map, skip_hook=True)
            if out_ts is None:
                continue
            co_end = min(total_out, out_ts + co.duration_sec)
            if co_end - out_ts < 0.5:
                continue
            st = style_lookup.get(co.style, "CalloutRoast")
            anim = info_anim if co.style == "info_gap" else pop_anim
            txt = _escape_ass_text(co.text)
            dialogues.append(
                f"Dialogue: 3,{_ass_time(out_ts)},{_ass_time(co_end)},{st},,0,0,0,,{anim}{txt}"
            )

    # V5: Slide-in Chapter / Meeting Banners (e.g. "📢 第 1 轮会议 · 陆语报告尸体", "🏁 全员底牌揭晓")
    if rc.enable_chapter_banners and vision is not None and plan.clip_type == "full_recap":
        slide_anim = r"{\move(-280,115,52,115,0,260)\fad(120,260)}"
        for m in vision.meetings:
            m_out = _map_match_ts_to_output(m.start_sec, timeline_map, skip_hook=True)
            if m_out is None or m_out >= total_out - 0.8:
                continue
            rep_str = f" · {m.reporter}报告" if m.reporter else ""
            ch_txt = _escape_ass_text(f"📢 第 {m.meeting_index} 轮会议{rep_str}")
            dialogues.append(
                f"Dialogue: 3,{_ass_time(m_out)},{_ass_time(min(total_out, m_out + 2.6))},ChapterBanner,,0,0,0,,{slide_anim}{ch_txt}"
            )
        for ev in vision.events:
            if ev.event_type == "match_end_summary":
                e_out = _map_match_ts_to_output(ev.timestamp_sec, timeline_map, skip_hook=True)
                if e_out is not None and e_out < total_out - 0.8:
                    ch_txt = _escape_ass_text("🏁 全员底牌揭晓 · 游戏总结")
                    dialogues.append(
                        f"Dialogue: 3,{_ass_time(e_out)},{_ass_time(min(total_out, e_out + 2.8))},ChapterBanner,,0,0,0,,{slide_anim}{ch_txt}"
                    )
                break

    out_ass.parent.mkdir(parents=True, exist_ok=True)
    out_ass.write_text(header + "\n" + "\n".join(dialogues) + "\n", encoding="utf-8")
    return out_ass


def _render_single_clip(
    video_path: str | Path,
    match: MatchSegment,
    plan: ClipPlan,
    ass_path: Path,
    out_mp4: Path,
    settings: AppSettings,
    has_audio: bool = True,
) -> Tuple[Path, float]:
    ffmpeg = resolve_ffmpeg_bin(settings)
    rc = settings.render
    assets = scan_audio_assets(settings)

    render_blocks = _build_render_blocks(
        plan,
        enable_freeze_frame=rc.enable_freeze_frame,
        enable_zoom_effect=rc.enable_zoom_effect,
    )
    timeline_map = [(seg, out_s, out_e) for seg, out_s, out_e, _ in render_blocks]
    total_dur = timeline_map[-1][2] if timeline_map else 0.0

    # Extra inputs list for FFmpeg (input 0 is always the source video)
    extra_input_args: List[str] = []
    next_input_idx = 1

    # V3: Smooth BGM moods (anti-chopping) and rotate across ALL tracks per mood (never stuck on candidates[0]!)
    smoothed_moods = _smooth_bgm_moods(timeline_map)
    seg_bgm_file: List[Optional[str]] = [None] * len(timeline_map)
    seg_bgm_offset: List[float] = [0.0] * len(timeline_map)
    bgm_file_to_input_idx: Dict[str, int] = {}
    if has_audio and rc.enable_bgm:
        mood_block_counter: Dict[str, int] = {}
        prev_mood: Optional[str] = None
        cur_track: Optional[str] = None
        cur_block_idx = 0
        for i_m, mood in enumerate(smoothed_moods):
            if mood == "none":
                prev_mood = mood
                cur_track = None
                continue
            candidates = assets["bgm"].get(mood) or []
            if not candidates:
                prev_mood = mood
                cur_track = None
                continue
            if mood != prev_mood:
                b_idx = mood_block_counter.get(mood, 0)
                mood_block_counter[mood] = b_idx + 1
                cur_block_idx = b_idx
                cur_track = _select_rotated_asset(candidates, f"{match.match_id}:{plan.clip_id}:{mood}", b_idx)
                if cur_track not in bgm_file_to_input_idx:
                    extra_input_args.extend(["-stream_loop", "-1", "-i", cur_track])
                    bgm_file_to_input_idx[cur_track] = next_input_idx
                    next_input_idx += 1
            seg_bgm_file[i_m] = cur_track
            # Advance start offset per block so tracks don't always replay from 0:00
            seg_bgm_offset[i_m] = (cur_block_idx * 23.0) % 60.0
            prev_mood = mood

    # V3: Rotate SFX variants per type + per-type calibrated volume (never stuck on candidates[0]!)
    active_sfx_inputs: List[Tuple[int, int, float]] = []  # (input_idx, delay_ms, vol_db)
    sfx_type_counter: Dict[str, int] = {}
    if has_audio and rc.enable_sfx and plan.sfx_cues:
        vol_offsets = {"whoosh": -4.0, "ding": -3.0, "slap": 0.0, "clown": 0.0, "boom": 0.0}
        for cue in plan.sfx_cues:
            candidates = assets["sfx"].get(cue.sfx_type) or []
            if not candidates:
                continue
            out_ts = _map_match_ts_to_output(cue.timestamp_sec, timeline_map, skip_hook=True)
            if out_ts is None or out_ts < 0.0 or out_ts >= total_dur:
                continue
            c_idx = sfx_type_counter.get(cue.sfx_type, 0)
            sfx_type_counter[cue.sfx_type] = c_idx + 1
            chosen_sfx = _select_rotated_asset(candidates, f"{match.match_id}:{cue.sfx_type}", c_idx)
            extra_input_args.extend(["-i", chosen_sfx])
            vol_db = rc.sfx_volume_db + vol_offsets.get(cue.sfx_type, 0.0)
            # Spec: hard-impact SFX leads visual event by 1-2 frames (~50ms)
            lead_ms = 50 if cue.sfx_type in ("slap", "clown", "boom", "ding") else 0
            active_sfx_inputs.append((next_input_idx, max(0, int(round(out_ts * 1000)) - lead_ms), vol_db))
            next_input_idx += 1

    filter_parts: List[str] = []
    concat_inputs: List[str] = []

    for idx, (seg, out_s, out_e, fx_info) in enumerate(render_blocks):
        out_dur = max(0.05, out_e - out_s)
        if fx_info is not None and fx_info.get("kind") == "freeze":
            # V5: Dramatic Freeze-Frame + B&W + Vignette block (100% A/V synced!)
            abs_f = match.start_sec + float(fx_info["freeze_ts"])
            f_dur = float(fx_info["freeze_sec"])
            vig_fx = ",vignette=PI/4" if fx_info.get("vignette", True) else ""
            v_chain = (
                f"[0:v]trim=start={abs_f:.3f}:end={abs_f + 0.08:.3f},setpts=PTS-STARTPTS,"
                f"scale={rc.width}:{rc.height}:force_original_aspect_ratio=decrease,"
                f"pad={rc.width}:{rc.height}:(ow-iw)/2:(oh-ih)/2,fps={rc.fps},"
                f"tpad=stop_mode=clone:stop_duration={f_dur:.3f},trim=duration={f_dur:.3f},"
                f"hue=s=0{vig_fx},setsar=1,format=yuv420p[v{idx}]"
            )
            filter_parts.append(v_chain)
            if has_audio:
                a_chain = f"anullsrc=r=48000:cl=stereo,atrim=duration={f_dur:.4f},asetpts=PTS-STARTPTS[a{idx}]"
                filter_parts.append(a_chain)
                concat_inputs.append(f"[v{idx}][a{idx}]")
            else:
                concat_inputs.append(f"[v{idx}]")
            continue

        abs_s = match.start_sec + seg.start_sec
        abs_e = match.start_sec + seg.end_sec
        spd = seg.speed

        # V5: Vintage sepia + vignette for Flashback, OR zero-RAM linear Zoom-In on zoom blocks
        extra_vfx = ""
        if seg.role == "flashback":
            extra_vfx = ",colorchannelmixer=.393:.769:.189:0:.349:.686:.168:0:.272:.534:.131,vignette=PI/4"
        elif fx_info is not None and fx_info.get("kind") == "zoom":
            z_scale = max(1.06, min(1.25, float(fx_info.get("scale", 1.15))))
            z_w = max(rc.width + 2, int(round(rc.width * z_scale)) // 2 * 2)
            z_h = max(rc.height + 2, int(round(rc.height * z_scale)) // 2 * 2)
            extra_vfx = f",scale={z_w}:{z_h},crop={rc.width}:{rc.height}"

        # Put fps BEFORE scale on speedup segments so FFmpeg drops skipped frames before scaling (16x faster & lower RAM!)
        if spd > 1.2:
            v_chain = (
                f"[0:v]trim=start={abs_s:.3f}:end={abs_e:.3f},setpts=(PTS-STARTPTS)/{spd:.4f},"
                f"fps={rc.fps},scale={rc.width}:{rc.height}:force_original_aspect_ratio=decrease,"
                f"pad={rc.width}:{rc.height}:(ow-iw)/2:(oh-ih)/2{extra_vfx},setsar=1,format=yuv420p[v{idx}]"
            )
        else:
            v_chain = (
                f"[0:v]trim=start={abs_s:.3f}:end={abs_e:.3f},setpts=(PTS-STARTPTS)/{spd:.4f},"
                f"scale={rc.width}:{rc.height}:force_original_aspect_ratio=decrease,"
                f"pad={rc.width}:{rc.height}:(ow-iw)/2:(oh-ih)/2{extra_vfx},fps={rc.fps},setsar=1,format=yuv420p[v{idx}]"
            )
        filter_parts.append(v_chain)

        if has_audio:
            if seg.mute:
                # V3: Exact-length silence via anullsrc -> glitch-free at 12x / 16x / 20x!
                a_chain = f"anullsrc=r=48000:cl=stereo,atrim=duration={out_dur:.4f},asetpts=PTS-STARTPTS[a{idx}]"
            else:
                atempo = _build_atempo_chain(spd)
                # V5: 40ms micro-fade in/out to eliminate hard-cut audio click/pop artifacts
                fade_d = min(0.04, out_dur * 0.2)
                fade_out_st = max(0.0, out_dur - fade_d)
                a_chain = (
                    f"[0:a]atrim=start={abs_s:.3f}:end={abs_e:.3f},asetpts=PTS-STARTPTS,"
                    f"{atempo},aresample=48000,aformat=channel_layouts=stereo,"
                    f"afade=t=in:d={fade_d:.3f},afade=t=out:st={fade_out_st:.3f}:d={fade_d:.3f}[a{idx}]"
                )
            filter_parts.append(a_chain)
            concat_inputs.append(f"[v{idx}][a{idx}]")
        else:
            concat_inputs.append(f"[v{idx}]")

    n = len(render_blocks)
    if has_audio:
        filter_parts.append(f"{''.join(concat_inputs)}concat=n={n}:v=1:a=1[vcat][acat]")
    else:
        filter_parts.append(f"{''.join(concat_inputs)}concat=n={n}:v=1:a=0[vcat]")

    # V2/V5: Dramatic B&W + optional Vignette effect on blunder/crash windows
    v_stage = "vcat"
    if rc.enable_bw_effect and plan.bw_windows:
        bw_exprs: List[str] = []
        any_vig = False
        for bw in plan.bw_windows:
            os_t = _map_match_ts_to_output(bw.start_sec, timeline_map, skip_hook=True)
            oe_t = _map_match_ts_to_output(bw.end_sec, timeline_map, skip_hook=True)
            if os_t is not None and oe_t is not None and oe_t > os_t + 0.15:
                bw_exprs.append(f"between(t,{os_t:.2f},{oe_t:.2f})")
                if bw.vignette:
                    any_vig = True
        if bw_exprs:
            enable_cond = "+".join(bw_exprs)
            filter_parts.append(f"[{v_stage}]hue=s=0:enable='{enable_cond}'[vbw]")
            v_stage = "vbw"
            if any_vig:
                filter_parts.append(f"[{v_stage}]vignette=PI/4:enable='{enable_cond}'[vvig]")
                v_stage = "vvig"

    ass_escaped = _escape_ffmpeg_filter_path(ass_path)
    filter_parts.append(f"[{v_stage}]ass='{ass_escaped}'[vout]")

    # V2: Mix Voice + Multi-Mood BGM (with auto-ducking) + Precise SFX
    if has_audio:
        mix_labels: List[str] = ["[acat]"]

        # Build continuous phase-level BGM track: only fade at actual track switches (no pumping between same-track segments!)
        if bgm_file_to_input_idx:
            bgm_seg_labels: List[str] = []
            for idx, (seg, out_s, out_e) in enumerate(timeline_map):
                seg_dur = max(0.05, out_e - out_s)
                track_path = seg_bgm_file[idx]
                in_idx = bgm_file_to_input_idx.get(track_path) if track_path else None
                if in_idx is not None:
                    vol_db = rc.bgm_fastforward_db if seg.mute else rc.bgm_normal_db
                    prev_same = idx > 0 and seg_bgm_file[idx - 1] == track_path
                    next_same = (idx + 1 < len(timeline_map)) and seg_bgm_file[idx + 1] == track_path
                    fade_d = min(0.35, seg_dur * 0.25)
                    fades: List[str] = []
                    if not prev_same:
                        fades.append(f"afade=t=in:d={fade_d:.2f}")
                    if not next_same:
                        fade_out_st = max(0.0, seg_dur - fade_d)
                        fades.append(f"afade=t=out:st={fade_out_st:.2f}:d={fade_d:.2f}")
                    fade_chain = ("," + ",".join(fades)) if fades else ""
                    trim_st = out_s + seg_bgm_offset[idx]
                    filter_parts.append(
                        f"[{in_idx}:a]atrim=start={trim_st:.3f}:duration={seg_dur:.3f},asetpts=PTS-STARTPTS,"
                        f"aresample=48000,aformat=channel_layouts=stereo,"
                        f"volume={vol_db:.1f}dB{fade_chain}[bgm{idx}]"
                    )
                else:
                    filter_parts.append(
                        f"anullsrc=r=48000:cl=stereo,atrim=duration={seg_dur:.3f}[bgm{idx}]"
                    )
                bgm_seg_labels.append(f"[bgm{idx}]")
            filter_parts.append(
                f"{''.join(bgm_seg_labels)}concat=n={len(bgm_seg_labels)}:v=0:a=1[bgm_cat]"
            )
            # Spec: BGM Beat Drop (0.8s silence on top 2 clown/boom/slap punchlines) + 1.2s ending fade-out
            bgm_stage = "bgm_cat"
            drop_exprs: List[str] = []
            for cue in plan.sfx_cues:
                if cue.sfx_type in ("clown", "boom", "slap") and len(drop_exprs) < 2:
                    d_out = _map_match_ts_to_output(cue.timestamp_sec, timeline_map, skip_hook=True)
                    if d_out is not None and 1.0 <= d_out <= max(1.0, total_dur - 1.5):
                        drop_exprs.append(f"between(t,{max(0.0, d_out - 0.12):.2f},{min(total_dur, d_out + 0.78):.2f})")
            if drop_exprs:
                filter_parts.append(f"[{bgm_stage}]volume=0:enable='{'+'.join(drop_exprs)}'[bgm_drop]")
                bgm_stage = "bgm_drop"
            if total_dur >= 3.0:
                end_fade_d = min(1.2, total_dur * 0.2)
                filter_parts.append(
                    f"[{bgm_stage}]afade=t=out:st={max(0.0, total_dur - end_fade_d):.2f}:d={end_fade_d:.2f}[bgm_full]"
                )
            else:
                filter_parts.append(f"[{bgm_stage}]anull[bgm_full]")
            mix_labels.append("[bgm_full]")

        # Add delayed calibrated SFX cues
        for s_i, (in_idx, delay_ms, sfx_vol_db) in enumerate(active_sfx_inputs):
            filter_parts.append(
                f"[{in_idx}:a]aresample=48000,aformat=channel_layouts=stereo,"
                f"volume={sfx_vol_db:.1f}dB,adelay={delay_ms}|{delay_ms}[sfx{s_i}]"
            )
            mix_labels.append(f"[sfx{s_i}]")

        if len(mix_labels) > 1:
            filter_parts.append(
                f"{''.join(mix_labels)}amix=inputs={len(mix_labels)}:duration=first:dropout_transition=0:normalize=0,"
                f"alimiter=limit=0.95[amixed]"
            )
            a_stage = "amixed"
        else:
            a_stage = "acat"

        if rc.normalize_loudness:
            # Spec: -14 LUFS integrated loudness, true peak <= -1.0 dBFS
            filter_parts.append(f"[{a_stage}]loudnorm=I=-14:TP=-1.0:LRA=11[aout]")
        else:
            filter_parts.append(f"[{a_stage}]anull[aout]")

    filter_complex = ";".join(filter_parts)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(video_path),
        *extra_input_args,
        "-filter_complex",
        filter_complex,
        "-map",
        "[vout]",
    ]
    if has_audio:
        cmd.extend(["-map", "[aout]", "-c:a", "aac", "-b:a", rc.audio_bitrate])
    cmd.extend(
        [
            "-c:v",
            rc.video_codec,
            "-preset",
            rc.preset,
            "-crf",
            str(rc.crf),
            "-movflags",
            "+faststart",
            str(out_mp4),
        ]
    )

    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        err_lines = [
            ln for ln in proc.stderr.splitlines()
            if any(k in ln for k in ("Error", "error", "Cannot", "Invalid", "failed", "Failed", "No such"))
        ]
        summary = "\n".join(err_lines[-12:]) if err_lines else proc.stderr[-800:]
        raise RuntimeError(f"FFmpeg 渲染失败 ({plan.clip_id}):\n{summary}")
    return out_mp4, round(total_dur, 2)


def _build_safe_bilibili_filename(
    plan: ClipPlan,
    short_index: int = 0,
    used_names: Optional[set] = None,
) -> str:
    """Convert a Bilibili-style ClipPlan.title into a cross-platform safe MP4 filename.

    - Converts ASCII `?`/`!`/`:` into full-width equivalents and strips illegal path chars.
    - Keeps Chinese punctuation like `【】！？` for authentic Bilibili readability.
    - Prefixes `整局_` for full_recap and `切片01_` for short_clips.
    - Falls back to `{plan.clip_id}.mp4` if title is empty after sanitization.
    """
    raw_title = (plan.title or "").strip()
    raw_title = raw_title.replace("?", "？").replace("!", "！").replace(":", "：")
    cleaned = re.sub(r'[\\/:*?"<>|\r\n\t\x00-\x1f]+', " ", raw_title)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .-_")
    max_len = 48
    if len(cleaned) > max_len:
        cleaned = cleaned[:max_len].rstrip(" .-_，。！？：；、")

    if not cleaned:
        base = plan.clip_id
    elif plan.clip_type == "full_recap":
        base = f"整局_{cleaned}"
    else:
        idx_num = short_index if short_index > 0 else 1
        base = f"切片{idx_num:02d}_{cleaned}"

    candidate = f"{base}.mp4"
    if used_names is not None:
        if candidate.lower() in used_names:
            suffix = 2
            while f"{base}_{suffix}.mp4".lower() in used_names:
                suffix += 1
            candidate = f"{base}_{suffix}.mp4"
        used_names.add(candidate.lower())
    return candidate


def run_stage4_render(
    video_path: str | Path,
    has_audio: bool,
    match: MatchSegment,
    audio: MatchAudioResult,
    edl: MatchEDL,
    cache: CacheManager,
    settings: AppSettings,
    crew: CrewProfile,
    force: bool = False,
    progress_cb: ProgressCallback = None,
    vision: Optional[MatchVisionResult] = None,
) -> MatchRenderResult:
    """Stage 4: Auto-render full_recap + short_clips directly via FFmpeg with V5 FX/Flashback/Freeze/Zoom/SlowMo."""
    rel_cache = f"{match.match_id}/render_result.json"
    if not force:
        cached = cache.load_model(rel_cache, MatchRenderResult)
        if cached is not None and all(Path(c.output_path).exists() for c in cached.clips):
            if progress_cb:
                progress_cb(f"[{match.match_id}] 已命中 Stage 4 成片缓存", 1.0)
            return cached

    out_dir = cache.match_output_dir(match.match_id)
    plans: List[ClipPlan] = [edl.full_recap] + list(edl.short_clips)
    rendered: List[RenderedClip] = []
    used_filenames: set = set()
    short_counter = 0

    for idx, plan in enumerate(plans):
        if progress_cb:
            progress_cb(
                f"[{match.match_id}] Stage 4 正在渲染 ({idx + 1}/{len(plans)}): {plan.title}...",
                idx / max(1, len(plans)),
            )
        if plan.clip_type != "full_recap":
            short_counter += 1
        # Keep intermediate ASS subtitle filename pure ASCII to prevent FFmpeg filter escaping bugs on Windows
        ass_path = out_dir / f"{plan.clip_id}.ass"
        mp4_filename = _build_safe_bilibili_filename(
            plan,
            short_index=short_counter,
            used_names=used_filenames,
        )
        mp4_path = out_dir / mp4_filename
        generate_ass_subtitles(plan, audio, crew, settings, ass_path, vision=vision)
        _, actual_dur = _render_single_clip(
            video_path=video_path,
            match=match,
            plan=plan,
            ass_path=ass_path,
            out_mp4=mp4_path,
            settings=settings,
            has_audio=has_audio,
        )
        rendered.append(
            RenderedClip(
                clip_id=plan.clip_id,
                clip_type=plan.clip_type,
                title=plan.title,
                output_path=str(mp4_path),
                subtitle_path=str(ass_path),
                duration_sec=actual_dur,
            )
        )

    result = MatchRenderResult(match_id=match.match_id, clips=rendered)
    cache.save_model(rel_cache, result)
    if progress_cb:
        progress_cb(f"[{match.match_id}] Stage 4 渲染完成：共输出 {len(rendered)} 条成片", 1.0)
    return result
