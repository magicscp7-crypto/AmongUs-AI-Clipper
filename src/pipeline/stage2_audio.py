from __future__ import annotations

import difflib
import re
import wave
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from src.core.cache import CacheManager
from src.core.config import AppSettings, CrewProfile, PlayerProfile, RoleCard, save_crew_profile
from src.core.media import extract_audio_wav
from src.core.models import (
    AudioPeak,
    MatchAudioResult,
    MatchSegment,
    MatchVisionResult,
    MeetingWindow,
    Utterance,
    VideoInfo,
)
from src.llm.client import MultiRoleLLMClient
from src.llm.skill_loader import SkillLoader

ProgressCallback = Optional[Callable[[str, float], None]]

_EMOTION_TAG_RE = re.compile(r"<\|(HAPPY|SAD|ANGRY|NEUTRAL|FEARFUL|DISGUSTED|SURPRISED|LAUGHTER|APPLAUSE|CRY|COUGH|SNEEZE|BGM|SPEECH|EMO_UNKNOWN)\|>")


def _read_wav_mono_float(wav_path: Path) -> Tuple[np.ndarray, int]:
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)
    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    return samples, sr


def _analyze_energy_curve(
    samples: np.ndarray,
    sr: int,
    meetings: List[MeetingWindow],
    peak_multiplier: float,
    window_sec: float = 0.5,
) -> Tuple[List[AudioPeak], List[List[float]]]:
    """Compute RMS energy curve to detect action-phase screams/laughs and boring silent runs."""
    win = max(1, int(sr * window_sec))
    n_bins = len(samples) // win
    if n_bins == 0:
        return [], []
    trimmed = samples[: n_bins * win].reshape(n_bins, win)
    rms = np.sqrt(np.mean(trimmed ** 2, axis=1) + 1e-10)
    mean_rms = float(np.mean(rms)) + 1e-6

    def _in_meeting(t: float) -> bool:
        return any(m.start_sec <= t <= m.end_sec for m in meetings)

    peaks: List[AudioPeak] = []
    boring_windows: List[List[float]] = []

    in_peak = False
    p_start = 0.0
    p_max = 0.0

    in_quiet = False
    q_start = 0.0

    for idx, val in enumerate(rms):
        t = idx * window_sec
        ratio = float(val / mean_rms)
        is_m = _in_meeting(t)

        # Peak detection
        if ratio >= peak_multiplier:
            if not in_peak:
                in_peak = True
                p_start = t
                p_max = ratio
            else:
                p_max = max(p_max, ratio)
        else:
            if in_peak:
                in_peak = False
                peaks.append(
                    AudioPeak(
                        start_sec=round(max(0.0, p_start - 0.5), 2),
                        end_sec=round(t + 0.8, 2),
                        rms_ratio=round(p_max, 2),
                        phase="meeting" if is_m else "action",
                        label="爆笑/尖叫高能" if p_max >= peak_multiplier * 1.4 else "情绪波动",
                    )
                )

        # Boring quiet action window detection (only outside meetings)
        if (not is_m) and ratio < 0.45:
            if not in_quiet:
                in_quiet = True
                q_start = t
        else:
            if in_quiet:
                in_quiet = False
                if t - q_start >= 8.0:
                    boring_windows.append([round(q_start, 2), round(t, 2)])

    if in_quiet:
        end_t = n_bins * window_sec
        if end_t - q_start >= 8.0:
            boring_windows.append([round(q_start, 2), round(end_t, 2)])

    return peaks, boring_windows


def _parse_sensevoice_text(raw_text: str) -> Tuple[str, List[str]]:
    tags = _EMOTION_TAG_RE.findall(raw_text)
    emotions = [t for t in tags if t not in ("SPEECH", "NEUTRAL", "EMO_UNKNOWN")]
    clean = re.sub(r"<\|[^|]+\|>", "", raw_text).strip()
    return clean, emotions


def _resolve_asr_device(configured_device: str) -> str:
    """Resolve ASR compute device: 'auto' or 'cuda:*' safely falls back to 'cpu' if no CUDA GPU is available."""
    dev = (configured_device or "auto").strip().lower()
    if dev == "cpu":
        return "cpu"
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            return "cuda:0" if dev == "auto" else configured_device.strip()
    except Exception:
        pass
    return "cpu"


def _split_long_segment_at_pause(
    samples: np.ndarray,
    sr: int,
    start_ms: int,
    end_ms: int,
    target_ms: int = 7500,
    max_ms: int = 10500,
    search_half_window_ms: int = 1800,
    pad_ms: int = 80,
) -> List[Tuple[int, int]]:
    """Split an overly long VAD speech segment at the lowest-energy pause valley instead of hard-chopping mid-word."""
    if end_ms - start_ms <= max_ms:
        return [(start_ms, end_ms)]

    frame_ms = 50
    frame_len = max(1, int(sr * frame_ms / 1000))
    out: List[Tuple[int, int]] = []
    cur = start_ms

    while end_ms - cur > max_ms:
        ideal = cur + target_ms
        win_s = max(cur + 2500, ideal - search_half_window_ms)
        win_e = min(end_ms - 1500, ideal + search_half_window_ms)
        if win_e <= win_s:
            split_ms = ideal
        else:
            best_ms = ideal
            best_rms = float("inf")
            for ms in range(win_s, win_e, frame_ms):
                i0 = max(0, int(ms * sr / 1000))
                i1 = min(len(samples), i0 + frame_len)
                if i1 <= i0:
                    continue
                val = float(np.sqrt(np.mean(samples[i0:i1] ** 2) + 1e-12))
                # Slight preference for staying closer to ideal length on ties
                dist_bias = 1.0 + 0.08 * (abs(ms - ideal) / max(1, search_half_window_ms))
                score = val * dist_bias
                if score < best_rms:
                    best_rms = score
                    best_ms = ms
            split_ms = best_ms

        seg_end = min(end_ms, split_ms + pad_ms)
        if seg_end - cur >= 180:
            out.append((cur, seg_end))
        cur = max(cur + 1000, split_ms - pad_ms)

    if end_ms - cur >= 180:
        out.append((cur, end_ms))
    return out


def _transcribe_with_funasr(
    wav_path: Path,
    settings: AppSettings,
    hotwords: List[str],
    match_start_sec: float,
    source_track: str,
) -> List[Utterance]:
    """Run local FunASR: fsmn-vad for natural speech timestamps + SenseVoice-Small per speech segment (auto GPU/CPU)."""
    from funasr import AutoModel  # type: ignore

    samples, sr = _read_wav_mono_float(wav_path)
    device = _resolve_asr_device(settings.audio.device)

    # Step 1: Run FSMN-VAD with generous 15s max segment so continuous sentences are NOT chopped every 5s
    vad_model = AutoModel(
        model="fsmn-vad",
        model_revision="v2.0.4",
        device=device,
        disable_update=True,
    )
    vad_res = vad_model.generate(
        input=str(wav_path),
        max_single_segment_time=15000,
    )
    raw_segments: List[Tuple[int, int]] = []
    if vad_res and isinstance(vad_res[0], dict):
        for seg in vad_res[0].get("value") or []:
            if len(seg) >= 2 and seg[1] > seg[0] + 180:
                raw_segments.append((int(seg[0]), int(seg[1])))

    # Fallback: if VAD returned nothing, chunk into 8s windows
    if not raw_segments:
        total_ms = int(len(samples) / sr * 1000)
        raw_segments = [(ms, min(total_ms, ms + 8000)) for ms in range(0, total_ms, 8000)]

    # Split only genuinely long segments (> 10.5s) at the lowest-energy pause valley (never mid-syllable!)
    segments_ms: List[Tuple[int, int]] = []
    for s_ms, e_ms in raw_segments:
        segments_ms.extend(_split_long_segment_at_pause(samples, sr, s_ms, e_ms))

    # Step 2: Run SenseVoice-Small on each VAD speech slice for exact text + emotion tags
    asr_model = AutoModel(
        model=settings.audio.sensevoice_model,
        device=device,
        disable_update=True,
    )

    utterances: List[Utterance] = []
    for idx, (s_ms, e_ms) in enumerate(segments_ms):
        s_idx = max(0, int(s_ms * sr / 1000))
        e_idx = min(len(samples), int(e_ms * sr / 1000))
        chunk = samples[s_idx:e_idx]
        if len(chunk) < int(sr * 0.15):
            continue
        res = asr_model.generate(
            input=chunk,
            cache={},
            language="zh",
            use_itn=True,
            batch_size_s=30,
        )
        if not res:
            continue
        raw_text = str(res[0].get("text", ""))
        clean, emos = _parse_sensevoice_text(raw_text)
        # Skip punctuation-only noise
        if not clean or not re.search(r"[\u4e00-\u9fffA-Za-z0-9]", clean):
            continue
        s_sec = round(s_ms / 1000.0, 2)
        e_sec = round(e_ms / 1000.0, 2)
        utterances.append(
            Utterance(
                start_sec=s_sec,
                end_sec=e_sec,
                abs_start_sec=round(match_start_sec + s_sec, 2),
                abs_end_sec=round(match_start_sec + e_sec, 2),
                speaker_cluster="",
                text=clean,
                emotions=emos,
                source_track=source_track,
            )
        )
    return utterances


def _transcribe_with_openai_whisper(
    wav_path: Path,
    settings: AppSettings,
    hotwords: List[str],
    match_start_sec: float,
    source_track: str,
) -> List[Utterance]:
    from openai import OpenAI

    base_url, api_key, _, _ = settings.llm.resolve_role("analyst")
    if not api_key:
        raise RuntimeError("openai_whisper 模式需要配置 LLM API Key")
    client = OpenAI(base_url=base_url, api_key=api_key, timeout=settings.llm.timeout_seconds)
    prompt = "Among Us TheOtherUs-Edited 中文开黑：" + "、".join(hotwords[:60])
    with wav_path.open("rb") as audio_file:
        resp = client.audio.transcriptions.create(
            model="whisper-1",
            file=audio_file,
            language="zh",
            prompt=prompt,
            response_format="verbose_json",
        )
    utterances: List[Utterance] = []
    for idx, seg in enumerate(getattr(resp, "segments", []) or []):
        s_sec = float(seg.get("start", 0.0) if isinstance(seg, dict) else seg.start)
        e_sec = float(seg.get("end", s_sec + 1.0) if isinstance(seg, dict) else seg.end)
        text = str(seg.get("text", "") if isinstance(seg, dict) else seg.text).strip()
        if not text:
            continue
        utterances.append(
            Utterance(
                start_sec=round(s_sec, 2),
                end_sec=round(e_sec, 2),
                abs_start_sec=round(match_start_sec + s_sec, 2),
                abs_end_sec=round(match_start_sec + e_sec, 2),
                speaker_cluster=f"SPK_{idx % 4}",
                text=text,
                source_track=source_track,
            )
        )
    return utterances


def _energy_placeholder_utterances(
    samples: np.ndarray, sr: int, match_start_sec: float, source_track: str
) -> List[Utterance]:
    """Offline fallback when FunASR is not installed yet: segments active speech intervals by energy."""
    win = max(1, int(sr * 0.5))
    n_bins = len(samples) // win
    if n_bins == 0:
        return []
    rms = np.sqrt(np.mean(samples[: n_bins * win].reshape(n_bins, win) ** 2, axis=1) + 1e-10)
    thresh = max(0.015, float(np.mean(rms)) * 0.85)
    utterances: List[Utterance] = []
    in_seg = False
    seg_start = 0.0
    for i, val in enumerate(rms):
        t = i * 0.5
        if val >= thresh and not in_seg:
            in_seg = True
            seg_start = t
        elif val < thresh and in_seg:
            in_seg = False
            if t - seg_start >= 0.8:
                utterances.append(
                    Utterance(
                        start_sec=round(seg_start, 2),
                        end_sec=round(t, 2),
                        abs_start_sec=round(match_start_sec + seg_start, 2),
                        abs_end_sec=round(match_start_sec + t, 2),
                        speaker_cluster=f"SPK_{len(utterances) % 4}",
                        text="[离线占位：检测到人声片段，安装 FunASR 后自动转写中文]",
                        source_track=source_track,
                    )
                )
    return utterances


_SKIP_TEXT_REPLACE_ALIASES = {"我", "主播", "说法", "网线", "光片", "事情", "power", "实行", "试行"}

_COMMON_AU_ASR_FIXES: List[Tuple[str, str]] = [
    # 职业与词条
    ("失意者", "失忆者"),
    ("赌图", "赌徒"),
    ("桶心饼", "通讯兵"),
    ("同讯病", "通讯兵"),
    ("同讯兵", "通讯兵"),
    ("武道中练", "无刀中立"),
    ("不到中力", "无刀中立"),
    ("猴狼", "红狼"),
    ("钟立", "中立"),
    ("执牛人", "执钮人"),
    ("执纽人", "执钮人"),
    ("纵火光", "纵火狂"),
    ("送藏者", "送葬者"),
    ("秃就", "秃鹫"),
    ("神预者", "神谕者"),
    ("射梦人", "摄梦人"),
    ("抹出者", "抹除者"),
    # 动作与黑话
    ("拍景", "拍警"),
    ("拍紧", "拍警"),
    ("拍进", "拍警"),
    ("字棒", "自爆"),
    ("自暴", "自爆"),
    ("气腿", "鸡腿"),
    ("修店", "修电"),
    ("叨了", "刀了"),
    ("脚绳", "脚程"),
    ("超宝石", "擦宝石"),
    ("插宝石", "擦宝石"),
    ("摆走摆手箱", "摆手枪"),
    ("钻官", "钻管"),
    ("鬼票", "归票"),
    ("规票", "归票"),
    ("狼肯", "狼坑"),
    ("郎坑", "狼坑"),
    ("茶杀", "查杀"),
    ("铁脸", "贴脸"),
    ("视频的位置", "尸体的位置"),
    ("他的视频", "他的尸体"),
    ("报一下位置", "报一下位置"),
    ("抱一下", "报一下"),
    # 地图与房间名
    ("配件室", "配电室"),
    ("配电视", "配电室"),
    ("副电室", "配电室"),
    ("郭律师", "锅炉室"),
    ("过虑室", "过滤室"),
    ("过滤器房", "过滤室"),
    ("蒸馏器防", "镇流器房"),
    ("蒸馏气房", "镇流器房"),
    ("蒸馏器房", "镇流器房"),
    ("阳气面罩", "氧气面罩"),
    ("养气罩", "氧气面罩"),
    ("氧皮面罩", "氧气面罩"),
    ("氧气照", "氧气面罩"),
    ("防毒灭罩", "防毒面罩"),
    ("下中途", "下层中庭"),
    ("下山中庭", "下层中庭"),
    ("上城中庭", "上层中庭"),
    ("下层中情", "下层中庭"),
    ("上层中情", "上层中庭"),
    ("下层钟情", "下层中庭"),
    ("上层钟情", "上层中庭"),
    ("隐形室", "引擎室"),
    ("引形室", "引擎室"),
    ("隐情室", "引擎室"),
    ("隐擎室", "引擎室"),
    ("大案市", "档案室"),
    ("办案室", "档案室"),
    ("保暗室", "保安室"),
    ("表本室", "标本室"),
    ("经源库", "军械库"),
    ("机械库", "军械库"),
    ("金贴库", "军械库"),
    ("军线库", "军械库"),
    ("巨蟹库", "军械库"),
    ("军业库", "军械库"),
    ("据乐库", "军械库"),
    ("进血库", "军械库"),
    ("量用台", "瞭望台"),
    ("晾用台", "瞭望台"),
    ("瞭号台", "瞭望台"),
    ("晾望台", "瞭望台"),
    ("监歇室", "间歇室"),
    ("通训室", "通讯室"),
    ("通讯知", "通讯室"),
    ("临淋浴室", "淋浴室"),
    ("00室", "淋浴室"),
]

# Trailing "过了" homophone misrecognitions in meeting speech
_TRAILING_PASS_TYPO_RE = re.compile(
    r"(?P<prefix>先|我|那我|就先|我就)?(?P<typo>过来|锅了|国了|果了|够了|购了|裹了|括了|个了|过啦|过啊|过了)"
    r"(?P<punct>[。，,.！!？?~～啊呀吧呢嘛嗯哈\s]*)$"
)
_MOTION_BEFORE_GUOLAI_RE = re.compile(r"[走跑跳飞飘滑爬拿拉带搬抬转回看听冲滚游漂掉放搬伸递凑靠传过不没刚正要能会]$")
_VERB_BEFORE_GOULE_RE = re.compile(r"[不没吃喝玩睡看听受给买用做说去经]$")
_GLUED_PASS_TAIL_RE = re.compile(
    r"(?P<before>[\u4e00-\u9fffA-Za-z0-9]{2,})(?P<pass>先过了|先过吧|我过了|我过吧|先过|过吧|过了)"
    r"(?P<punct>[。！!？?~～\s]*)$"
)
_NOT_PASS_VERB_BEFORE_GUO_RE = re.compile(r"[去看看听说到给走拉出拍路经穿钻刀报查保投踩打过]$")


def normalize_trailing_pass_phrases(
    utterances: List[Utterance],
    meetings: List[MeetingWindow],
) -> List[Utterance]:
    """Normalize misrecognized trailing turn-pass cues (e.g. 过来/锅了/够了 -> ，过了。) in meeting speech
    and insert clean comma segmentation before glued pass cues (e.g. 位置过吧 -> 位置，过吧。).
    """
    if not utterances:
        return utterances

    def _in_meeting(t: float) -> bool:
        if not meetings:
            return True
        return any(m.start_sec <= t <= m.end_sec for m in meetings)

    n = len(utterances)
    for idx, u in enumerate(utterances):
        txt = u.text.strip()
        if not txt or txt.startswith("[离线占位") or not _in_meeting(u.start_sec):
            continue

        next_gap = (utterances[idx + 1].start_sec - u.end_sec) if (idx + 1 < n) else 2.0
        m = _TRAILING_PASS_TYPO_RE.search(txt)
        if m:
            prefix = m.group("prefix") or ""
            typo = m.group("typo")
            before_text = txt[: m.start()].rstrip()
            before_core = before_text.rstrip("，,。！!？?、；; ")
            is_standalone = len(before_core) == 0
            is_explicit_pass = typo in ("过了", "过啦", "过啊")

            should_fix = False
            if is_explicit_pass:
                if not (before_core and _NOT_PASS_VERB_BEFORE_GUO_RE.search(before_core) and not prefix):
                    should_fix = True
            else:
                # Guard valid Chinese phrases like "走过来", "跑过来", "不够了", "吃够了"
                blocked = False
                if typo == "过来" and before_core and _MOTION_BEFORE_GUOLAI_RE.search(before_core):
                    blocked = True
                elif typo in ("够了", "果了") and before_core and _VERB_BEFORE_GOULE_RE.search(before_core):
                    blocked = True
                if not blocked:
                    has_close_cue = bool(
                        prefix
                        or is_standalone
                        or next_gap >= 0.45
                        or re.search(r"(?:这些|这么多|没了|没什么|信息|位置|好吧|行|嗯|吧|了|，|。)$", before_text)
                    )
                    if has_close_cue:
                        should_fix = True

            if should_fix:
                replacement_pass = f"{prefix}过了。"
                if is_standalone:
                    u.text = replacement_pass
                else:
                    sep = "" if before_text.endswith(("，", ",", "。", "！", "!", "？", "?")) else "，"
                    u.text = f"{before_text}{sep}{replacement_pass}"
                continue

        # Also cleanly segment glued pass phrase like "右下角偏中间的位置过吧。" -> "右下角偏中间的位置，过吧。"
        mg = _GLUED_PASS_TAIL_RE.search(txt)
        if mg:
            before_part = mg.group("before")
            pass_part = mg.group("pass")
            punct = mg.group("punct").strip() or "。"
            if pass_part in ("过了", "过吧") and _NOT_PASS_VERB_BEFORE_GUO_RE.search(before_part):
                continue
            head_prefix = txt[: mg.start()]
            u.text = f"{head_prefix}{before_part}，{pass_part}{punct}"

    return utterances


def _compact_name(name: str) -> str:
    return re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]", "", name or "").strip().lower()


def canonicalize_player_name(raw_name: str, crew: CrewProfile) -> str:
    """Normalize VLM/ASR player name strictly to a canonical crew game_id when possible."""
    cleaned = (raw_name or "").strip()
    if not cleaned:
        return cleaned

    alias_exact: Dict[str, str] = {}
    alias_compact: Dict[str, str] = {}
    canon_ids: List[str] = []
    for p in crew.players:
        canon_ids.append(p.game_id)
        alias_exact[p.game_id.lower()] = p.game_id
        alias_compact[_compact_name(p.game_id)] = p.game_id
        for a in p.aliases:
            a_s = a.strip()
            if a_s and a_s not in ("我", "主播"):
                alias_exact[a_s.lower()] = p.game_id
                alias_compact[_compact_name(a_s)] = p.game_id

    low = cleaned.lower()
    if low in alias_exact:
        return alias_exact[low]
    comp = _compact_name(cleaned)
    if comp in alias_compact:
        return alias_compact[comp]

    # Prefix/suffix OCR noise guard (e.g. "雪降Bushi S" -> "雪降Bushi")
    for cid in canon_ids:
        c_comp = _compact_name(cid)
        if len(c_comp) >= 2 and (comp.startswith(c_comp) or c_comp.startswith(comp)) and abs(len(comp) - len(c_comp)) <= 2:
            return cid

    # Fuzzy similarity against canonical IDs (handles 1-char VLM OCR misreads like 蒋行 -> 释行 if close)
    best_cid = cleaned
    best_score = 0.0
    for cid in canon_ids:
        c_comp = _compact_name(cid)
        if not c_comp:
            continue
        score = difflib.SequenceMatcher(None, comp, c_comp).ratio()
        if score > best_score:
            best_score = score
            best_cid = cid
    if best_score >= 0.72:
        return best_cid
    return cleaned


_AUTO_PLAYER_PALETTE = [
    "&H0066FFFF",
    "&H0088FF88",
    "&H00FFAA66",
    "&H00FF88EE",
    "&H0055EEFF",
    "&H0099CCFF",
    "&H00AAFFCC",
    "&H00DDA0FF",
    "&H0077DDFF",
    "&H0066CCFF",
]
_INVALID_PLAYER_NAMES = {"未知", "未知玩家", "待识别", "系统", "报告人", "房主", "主视角", "示例"}


def _is_valid_new_player_name(name: str) -> bool:
    s = (name or "").strip()
    if not s or len(s) < 2 or len(s) > 16:
        return False
    if s in _INVALID_PLAYER_NAMES or re.match(r"^玩家\d+$", s):
        return False
    if re.fullmatch(r"[\d\W_]+", s):
        return False
    return bool(re.search(r"[\u4e00-\u9fffA-Za-z]", s))


def auto_register_new_players(
    vision: MatchVisionResult,
    crew: CrewProfile,
    settings: Optional[AppSettings] = None,
    persist: bool = True,
) -> List[str]:
    """Silently append newly discovered players from Stage 1 (end_summary / meetings) into CrewProfile.

    Guards against OCR garbage by requiring canonicalization non-match, valid name format,
    and presence in end_summary or confirmed meeting grid slots.
    """
    existing_ids = {p.game_id for p in crew.players}
    existing_compact = {_compact_name(p.game_id) for p in crew.players}

    candidates: Dict[str, Dict[str, object]] = {}

    def _record(raw_name: str, color: str = "", from_summary: bool = False) -> None:
        cleaned = (raw_name or "").strip()
        if not cleaned:
            return
        canon = canonicalize_player_name(cleaned, crew)
        if canon in existing_ids or _compact_name(canon) in existing_compact:
            return
        if not _is_valid_new_player_name(canon):
            return
        entry = candidates.setdefault(canon, {"count": 0, "from_summary": False, "color": ""})
        entry["count"] = int(entry["count"]) + 1
        if from_summary:
            entry["from_summary"] = True
        if color and not entry["color"]:
            entry["color"] = color.strip()

    if vision.end_summary and vision.end_summary.players:
        for ep in vision.end_summary.players:
            _record(ep.name, from_summary=True)

    for m in vision.meetings:
        for slot in m.players:
            _record(slot.name, color=slot.color, from_summary=False)

    if not candidates:
        return []

    has_summary = bool(vision.end_summary and vision.end_summary.players)
    multi_meetings = len(vision.meetings) >= 2
    added: List[str] = []

    for name, info in candidates.items():
        # High-confidence gate: confirmed in end_summary, OR seen across >=2 grids, OR clean single-meeting grid with color
        confirmed = bool(info["from_summary"]) or int(info["count"]) >= 2 or (
            not has_summary and not multi_meetings and bool(info["color"])
        )
        if not confirmed:
            continue
        hex_color = _AUTO_PLAYER_PALETTE[len(crew.players) % len(_AUTO_PLAYER_PALETTE)]
        crew.players.append(
            PlayerProfile(
                game_id=name,
                aliases=[],
                color=str(info["color"] or ""),
                subtitle_hex=hex_color,
                notes="自动发现成员",
            )
        )
        existing_ids.add(name)
        existing_compact.add(_compact_name(name))
        added.append(name)

    if added and persist and settings is not None:
        try:
            save_crew_profile(crew, settings)
        except Exception:
            pass
    return added


def correct_transcript_names_from_meetings(
    utterances: List[Utterance],
    meetings: List[MeetingWindow],
    crew: CrewProfile,
    vision: Optional[MatchVisionResult] = None,
) -> List[Utterance]:
    """Correct ASR homophone typos in subtitle text using the actual players present in this match."""
    # 1. Normalize VLM-recognized meeting, POV & end_summary player names into canonical IDs
    active_players = set()
    if vision is not None and vision.pov_player:
        vision.pov_player = canonicalize_player_name(vision.pov_player, crew)
        if vision.pov_player:
            active_players.add(vision.pov_player)
    if vision is not None and vision.end_summary is not None:
        for ep in vision.end_summary.players:
            ep.name = canonicalize_player_name(ep.name, crew)
            if ep.name:
                active_players.add(ep.name)

    for m in meetings:
        if m.reporter:
            m.reporter = canonicalize_player_name(m.reporter, crew)
            active_players.add(m.reporter)
        for slot in m.players:
            slot.name = canonicalize_player_name(slot.name, crew)
            active_players.add(slot.name)
        m.speaking_order = [canonicalize_player_name(n, crew) for n in m.speaking_order]
        active_players.update(m.speaking_order)
        for snap in m.order_snapshots:
            if isinstance(snap.get("speaking_order"), list):
                snap["speaking_order"] = [canonicalize_player_name(str(n), crew) for n in snap["speaking_order"]]
                active_players.update(snap["speaking_order"])
            if isinstance(snap.get("newly_dead"), list):
                snap["newly_dead"] = [canonicalize_player_name(str(n), crew) for n in snap["newly_dead"]]
        for death in m.mid_meeting_deaths:
            if isinstance(death.get("victim"), str) and death["victim"].strip():
                parts = [canonicalize_player_name(v.strip(), crew) for v in death["victim"].split("、") if v.strip()]
                death["victim"] = "、".join(parts)

    # 2. Build single-pass regex replacement table ONLY for players present in this match
    #    Include canonical names mapping to themselves so e.g. "志猛叔叔" is never re-matched by "志猛"
    replace_map: Dict[str, str] = {}
    for wrong, right in _COMMON_AU_ASR_FIXES:
        replace_map[wrong] = right

    for p in crew.players:
        if active_players and p.game_id not in active_players:
            continue
        replace_map[p.game_id] = p.game_id
        for a in p.aliases:
            a_clean = a.strip()
            if len(a_clean) < 2 or a_clean in _SKIP_TEXT_REPLACE_ALIASES:
                continue
            replace_map[a_clean] = p.game_id

    if not replace_map:
        return utterances

    # Longest key first in a single-pass regex prevents double-replacement (e.g. 志猛叔叔叔叔)
    ordered_keys = sorted(replace_map.keys(), key=len, reverse=True)
    pattern = re.compile("|".join(re.escape(k) for k in ordered_keys))

    for u in utterances:
        u.text = pattern.sub(lambda m: replace_map[m.group(0)], u.text)
    return utterances


def proofread_utterances_with_llm(
    utterances: List[Utterance],
    vision: MatchVisionResult,
    crew: CrewProfile,
    all_roles: List[RoleCard],
    llm: MultiRoleLLMClient,
    batch_size: int = 40,
    progress_cb: ProgressCallback = None,
) -> List[Utterance]:
    """Layer 3: Strict context-aware LLM proofreading for AU game terms, map rooms, roles, and player names."""
    if not utterances or not llm.is_configured("analyst"):
        return utterances

    # Collect match-active canonical players
    active_names: List[str] = []
    if vision.end_summary and vision.end_summary.players:
        for ep in vision.end_summary.players:
            if ep.name and ep.name not in active_names:
                active_names.append(ep.name)
    for m in vision.meetings:
        for n in m.speaking_order:
            if n and n not in active_names:
                active_names.append(n)
    if not active_names:
        active_names = [p.game_id for p in crew.players]

    crew_by_id = {p.game_id: p for p in crew.players}
    player_lines = []
    for name in active_names:
        p = crew_by_id.get(name)
        if p and p.aliases:
            aliases = [a for a in p.aliases if a not in ("我", "主播")]
            player_lines.append(f"- {name}（常见误识别/外号：{'、'.join(aliases[:10])}）")
        else:
            player_lines.append(f"- {name}")

    # Collect map rooms (prioritize detected map, include all configured maps as fallback)
    room_lines = []
    for mp in crew.custom_maps:
        if mp.rooms:
            room_lines.append(f"- {mp.name}：{'、'.join(mp.rooms)}")

    # Collect Mod roles & slang
    role_names = sorted({r.name for r in all_roles if r.name})
    if vision.end_summary and vision.end_summary.players:
        for ep in vision.end_summary.players:
            if ep.role and ep.role not in role_names:
                role_names.append(ep.role)
            if ep.modifier and ep.modifier not in role_names:
                role_names.append(ep.modifier)
    slang_names = list(crew.slang_glossary.keys())

    sys_prompt = (
        "你是《Among Us》（TheOtherUs-Edited 中文版）专业语音字幕校对员。\n"
        "你的任务：结合上下句完整语境，严格修正语音识别（ASR）导致的【玩家名字错误】、【游戏术语/黑话/职业名错误】、【地图房间与任务名错误】、【发言结束的「过了」误识别】以及【断句与标点错乱】。\n\n"
        "【硬性校对铁律】\n"
        "1. 玩家名字必须严格统一为下方【本局出场玩家标准ID】（例如把同音错词 节生里/杰森里/节省礼 统一改为 结城 理；把 阿丽丽/阿凡力 改为 阿力力；把 世刑/试行/事情(指人名时) 改为 释行；把 录影/路语(指人名时) 改为 陆语；把 雪将/血匠/水账(指人名时) 改为 雪降Bushi）。\n"
        "2. 游戏术语、房间名、任务名必须严格还原（例如 郭律师→锅炉室、副电室→配电室、隐形室→引擎室、金贴库/军业库/巨蟹库→军械库、晾望台/量用台→瞭望台、大案市/办案室→档案室、下中途/下层中情→下层中庭、蒸馏器房→镇流器房、视频的位置→尸体的位置、桶心饼→通讯兵、武道中练→无刀中立、拍进→拍警、修店→修电、叨了→刀了、气腿/机退→鸡腿、天演→天眼、教程/脚绳→脚程、抱一下→报一下）。\n"
        "3. **顺序麦「过了」专项还原**：会议中每位玩家发言结束时常说「过了 / 先过了 / 我过了 / 过吧」，ASR 极易误识别为「过来 / 锅了 / 国了 / 果了 / 够了 / 挂了 / 个了」并与前文粘连；请结合语境统一还原为「，过了。」或「，先过了。」（注意区分真正的动作词如「走过来」「去过配电室」不要误改）。\n"
        "4. **断句与连贯性优化**：补齐缺失的逗号/句号/问号、修正明显的断句错位与同音残词，使每条字幕通顺自然；但严禁删减实词、严禁改写原意或大幅增减字数（否则会导致字幕与人声不同步）。\n"
        "5. `[CTX]` 开头的是前后相邻上下文参考句，**不要输出 `[CTX]` 条目**；仅返回需要修改的编号条目。\n"
        '6. 严格返回 JSON 格式：{"fixes": {"条目编号": "修正后的完整单句文本"}}。\n\n'
        f"### 本局出场玩家标准ID（仅限这些玩家）\n" + "\n".join(player_lines) + "\n\n"
        f"### 地图与房间标准名（当前地图：{vision.map_name}）\n" + ("\n".join(room_lines) or "常规地图") + "\n\n"
        f"### Mod 职业与词条参考\n{'、'.join(role_names[:80])}\n\n"
        f"### 游戏高频黑话\n{'、'.join(slang_names)}、无刀中立、带刀中立、通讯兵、心跳仪、天眼、望远镜、通行日志、滑索、盘逻辑、排坑、顺出、归票、点票、冲票、分票、绑票、狼坑、铁狼、红狼、蓝狼、白板、脚程、动线、养猪、倒钩、贴贴、互证、叠刀、双刀、连刀、空刀、秒报、赌穿、盲赌、明赌、自爆、修电、修灯、修通讯、关灯、擦宝石、摆手枪、通马桶、上传数据、下载数据、报位置、过了、先过了"
    )

    step = max(10, batch_size)
    total = len(utterances)
    for start in range(0, total, step):
        end = min(total, start + step)
        if progress_cb:
            progress_cb(f"LLM 正在严格校对字幕术语与玩家名 ({end}/{total})...", 0.72 + 0.22 * (end / max(1, total)))
        batch_lines = []
        # Prepend up to 2 preceding context lines (read-only) for cross-batch coherence
        for ctx_i in range(max(0, start - 2), start):
            c_txt = utterances[ctx_i].text.strip()
            if c_txt and not c_txt.startswith("[离线占位"):
                batch_lines.append(f"[CTX] {c_txt}")
        target_count = 0
        for idx in range(start, end):
            txt = utterances[idx].text.strip()
            if not txt or txt.startswith("[离线占位"):
                continue
            batch_lines.append(f"[{idx}] {txt}")
            target_count += 1
        # Append up to 2 following context lines (read-only)
        for ctx_i in range(end, min(total, end + 2)):
            c_txt = utterances[ctx_i].text.strip()
            if c_txt and not c_txt.startswith("[离线占位"):
                batch_lines.append(f"[CTX] {c_txt}")
        if target_count == 0:
            continue
        user_prompt = (
            "请结合前后上下文逐行检查带数字编号 `[idx]` 的语音识别字幕，修正所有玩家名字、地图房间、Mod职业、游戏术语、句尾「过了」及断句标点错误。\n"
            "只返回有改动的编号条目 JSON（不要输出 `[CTX]` 行）：\n" + "\n".join(batch_lines)
        )
        try:
            resp = llm.chat_json("analyst", sys_prompt, user_prompt, temperature=0.1)
            fixes = resp.get("fixes") if isinstance(resp, dict) else None
            if not isinstance(fixes, dict):
                continue
            for k, new_txt in fixes.items():
                try:
                    idx = int(str(k).strip().strip("[]"))
                except ValueError:
                    continue
                if not (start <= idx < end) or not isinstance(new_txt, str):
                    continue
                cleaned_new = new_txt.strip()
                orig = utterances[idx].text.strip()
                if not cleaned_new or not orig:
                    continue
                # Safety guard against hallucinated expansion/truncation breaking subtitle sync
                min_len = max(1, int(len(orig) * 0.45))
                max_len = max(len(orig) + 6, int(len(orig) * 1.75))
                if min_len <= len(cleaned_new) <= max_len:
                    utterances[idx].text = cleaned_new
        except Exception:
            # Never fail Stage 2 if one proofread batch errors; keep deterministic fixes
            continue

    return utterances


def _detect_self_intro_speaker(text: str, speaking_order: List[str]) -> Optional[int]:
    """If an utterance opens with self-introduction (e.g., '陆语发言', '这里是肖恩'), snap directly to that player."""
    head = text[:16]
    for idx, name in enumerate(speaking_order):
        if not name or len(name) < 2:
            continue
        if (
            f"{name}发言" in head
            or f"这里是{name}" in head
            or f"我是{name}" in head
            or f"{name}过" in head
        ):
            return idx
    return None


_TURN_PASS_END_RE = re.compile(
    r"(?:先过|过吧|过了|过啦|过啊|过来|交麦|下一个|下一位|到你了|轮到|我说完了|说完了|没什么了|没什么|我过|然后过|过)"
    r"[。，,.！!？?~～啊呀吧呢嘛嗯哈\s]*$"
)


def _is_turn_pass_utterance(text: str, pass_keywords: List[str]) -> bool:
    """Match turn-pass cue strictly at the END of an utterance (avoids '去过配电室' false positives)."""
    tail = text.strip()[-14:]
    if _TURN_PASS_END_RE.search(tail):
        # Guard against phrases like "去过。" or "看过。" at the very end
        if re.search(r"[去看看听说到给走拉出拍]过[。，,.！!？?~～啊呀吧呢嘛嗯哈\s]*$", tail):
            return False
        return True
    for kw in pass_keywords:
        if len(kw) >= 2 and tail.rstrip("。，,.！!？?~～啊呀吧呢嘛嗯哈 ").endswith(kw):
            return True
    return False


def _resolve_active_speaking_order(m: MeetingWindow, ts: float) -> List[str]:
    """Return the active alive speaking_order at timestamp `ts`, accounting for mid-meeting deaths & UI refreshes."""
    order = list(m.speaking_order)
    if m.order_snapshots:
        valid_snaps = [
            s for s in m.order_snapshots
            if isinstance(s.get("speaking_order"), list)
            and len(s["speaking_order"]) > 0
            and float(s.get("timestamp_sec", 0.0)) <= ts
        ]
        if valid_snaps:
            valid_snaps.sort(key=lambda s: float(s.get("timestamp_sec", 0.0)))
            order = [str(n) for n in valid_snaps[-1]["speaking_order"]]

    # Also filter out any player recorded as dead in mid_meeting_deaths at or before `ts`
    dead_by_ts = set()
    for d in m.mid_meeting_deaths:
        if float(d.get("timestamp_sec", 1e9)) <= ts:
            v_str = str(d.get("victim") or "").strip()
            for part in v_str.split("、"):
                if part.strip():
                    dead_by_ts.add(part.strip())
    if dead_by_ts:
        filtered = [n for n in order if n not in dead_by_ts]
        if filtered:
            order = filtered
    return order


def _next_in_row_major_order(
    prev_speaker: str,
    active_order: List[str],
    old_order: Optional[List[str]] = None,
) -> str:
    """Strictly advance +1 in row-major order (left-to-right, top-to-bottom), wrapping from last row last player to row 0 col 0."""
    if not active_order:
        return prev_speaker
    if prev_speaker in active_order:
        idx = active_order.index(prev_speaker)
        return active_order[(idx + 1) % len(active_order)]
    # If prev_speaker died mid-meeting and is no longer in active_order, locate them in old_order and advance to next alive
    if old_order and prev_speaker in old_order:
        old_pos = old_order.index(prev_speaker)
        for offset in range(1, len(old_order)):
            cand = old_order[(old_pos + offset) % len(old_order)]
            if cand in active_order:
                return cand
    return active_order[0]


_INTERJECTION_END_RE = re.compile(
    r"(?:不好意思|抱歉|sorry|补充一句|说错了|打断一下)[。，,.！!？?~～啊呀吧呢嘛嗯哈\s]*$",
    re.IGNORECASE,
)


def _segment_meeting_into_turns(
    m_utts: List[Utterance],
    m: MeetingWindow,
    pass_keywords: List[str],
) -> List[List[Utterance]]:
    """Group meeting utterances into continuous Speaker Turn Blocks so one speaker's sentence is never split mid-stream."""
    if not m_utts:
        return []
    turns: List[List[Utterance]] = []
    cur_turn: List[Utterance] = []
    prev_end = m.start_sec
    prev_passed = False

    for u in m_utts:
        if u.source_track == "mic":
            continue
        active_order = _resolve_active_speaking_order(m, u.start_sec)
        intro_idx = _detect_self_intro_speaker(u.text, active_order)
        gap = u.start_sec - prev_end if cur_turn else 0.0

        # Start a new turn ONLY on:
        # 1. Previous utterance explicitly passed the mic ('过了/过吧/下一个/交麦/说完了') or finished an interjection, OR
        # 2. Current utterance opens with explicit self-intro ('陆语发言/这里是肖恩/我是雪降Bushi') of a DIFFERENT speaker, OR
        # 3. Long silence gap (>= 5.5s) between turns (never split continuous speech with small pauses!)
        start_new = False
        if not cur_turn:
            start_new = True
        elif prev_passed:
            start_new = True
        elif intro_idx is not None:
            # Avoid splitting if the same speaker repeats their own intro ("小羊发言。" -> "小羊发言，哦哦我刚熄屏")
            first_intro = _detect_self_intro_speaker(cur_turn[0].text, active_order)
            if first_intro != intro_idx or len(cur_turn) >= 2:
                start_new = True
        elif gap >= 5.5:
            start_new = True

        if start_new and cur_turn:
            turns.append(cur_turn)
            cur_turn = []

        cur_turn.append(u)
        prev_end = u.end_sec
        is_short_interj_end = (
            len(cur_turn) == 1
            and _detect_self_intro_speaker(u.text, active_order) is not None
            and bool(_INTERJECTION_END_RE.search(u.text.strip()[-16:]))
        )
        prev_passed = _is_turn_pass_utterance(u.text, pass_keywords) or is_short_interj_end

    if cur_turn:
        turns.append(cur_turn)
    return turns


def bind_sequential_mic_speakers(
    utterances: List[Utterance],
    meetings: List[MeetingWindow],
    crew: CrewProfile,
    pass_keywords: List[str],
    pov_player: str = "",
) -> List[Utterance]:
    """Bind speakers to in-game players strictly following row-major sequential mic order by Turn Blocks:
    - Segments each meeting into continuous Speaker Turn Blocks (never splits a sentence mid-turn).
    - At every turn transition, re-anchors from the confirmed previous speaker (`prev_main_speaker`) and
      advances strictly left-to-right, top-to-bottom, wrapping from the last row's last player back to row 0 col 0.
    - Dynamically switches to refreshed order_snapshots & skips dead players after mid-meeting deaths.
    """
    color_by_name: Dict[str, str] = {}
    for p in crew.players:
        color_by_name[p.game_id] = p.color
        for a in p.aliases:
            color_by_name[a] = p.color

    for u in utterances:
        matched_meeting = next(
            (m for m in meetings if m.start_sec <= u.start_sec <= m.end_sec),
            None,
        )
        u.phase = "meeting" if matched_meeting else "action"
        if u.source_track == "mic":
            mic_name = pov_player or "主视角"
            u.speaker_name = mic_name
            u.speaker_color = color_by_name.get(mic_name, "")

    for m in meetings:
        if not m.speaking_order:
            continue
        m_utts = [u for u in utterances if m.start_sec <= u.start_sec <= m.end_sec and u.source_track != "mic"]
        # Free-mic mode: do NOT force sequential row-major rotation; bind only explicit self-intros
        if crew.speaking_mode == "free_mic":
            for u in m_utts:
                active_order = _resolve_active_speaking_order(m, u.start_sec)
                intro_idx = _detect_self_intro_speaker(u.text, active_order)
                if intro_idx is not None:
                    chosen = active_order[intro_idx]
                    u.speaker_name = chosen
                    u.speaker_color = color_by_name.get(chosen, "")
            continue
        turns = _segment_meeting_into_turns(m_utts, m, pass_keywords)
        if not turns:
            continue

        prev_main_speaker: Optional[str] = None
        prev_active_order: List[str] = _resolve_active_speaking_order(m, m.start_sec)

        for t_idx, turn_utts in enumerate(turns):
            t_start = turn_utts[0].start_sec
            t_dur = turn_utts[-1].end_sec - t_start
            active_order = _resolve_active_speaking_order(m, t_start)
            if not active_order:
                continue

            intro_idx = _detect_self_intro_speaker(turn_utts[0].text, active_order)
            is_short_interjection = False

            if intro_idx is not None:
                chosen = active_order[intro_idx]
                # If this is a brief 1-line out-of-order interjection (e.g. "不对，我是雪降Bushi，不好意思"),
                # label only this line without derailing the main sequential mic cursor!
                if (
                    prev_main_speaker is not None
                    and len(turn_utts) == 1
                    and t_dur <= 6.5
                    and chosen != _next_in_row_major_order(prev_main_speaker, active_order, prev_active_order)
                    and not _is_turn_pass_utterance(turn_utts[0].text, pass_keywords)
                ):
                    is_short_interjection = True
            elif prev_main_speaker is None:
                chosen = active_order[0]
            else:
                chosen = _next_in_row_major_order(prev_main_speaker, active_order, prev_active_order)

            for u in turn_utts:
                u.speaker_name = chosen
                u.speaker_color = color_by_name.get(chosen, "")

            if not is_short_interjection:
                prev_main_speaker = chosen
                prev_active_order = active_order

    return utterances


def refine_meeting_speakers_with_llm(
    utterances: List[Utterance],
    vision: MatchVisionResult,
    crew: CrewProfile,
    llm: MultiRoleLLMClient,
    pass_keywords: Optional[List[str]] = None,
    progress_cb: ProgressCallback = None,
) -> List[Utterance]:
    """Turn-block contextual LLM speaker alignment:
    - Evaluates each meeting at the Turn Block level (never splits a continuous sentence mid-turn).
    - Re-determines who the previous turn's speaker was on every switch, then strictly enforces
      left-to-right, top-to-bottom row-major order wrapping from last row last player back to row 0 col 0.
    """
    if not utterances or not vision.meetings or not llm.is_configured("analyst"):
        return utterances

    color_by_name: Dict[str, str] = {}
    for p in crew.players:
        color_by_name[p.game_id] = p.color
        for a in p.aliases:
            color_by_name[a] = p.color

    role_hints: List[str] = []
    if vision.end_summary and vision.end_summary.players:
        for ep in vision.end_summary.players:
            mod = f"（{ep.modifier}）" if ep.modifier else ""
            role_hints.append(f"- {ep.name}：{ep.role}{mod} [{ep.fate}]")

    kw_list = pass_keywords or ["过", "过了", "下一个", "交麦", "到你了", "轮到", "我说完了"]

    for m_i, m in enumerate(vision.meetings, start=1):
        m_utts = [
            u for u in utterances
            if m.start_sec <= u.start_sec <= m.end_sec
            and u.source_track != "mic"
            and u.text
            and not u.text.startswith("[离线占位")
        ]
        if len(m_utts) < 2 or not m.speaking_order:
            continue

        valid_players = set(m.speaking_order)
        for snap in m.order_snapshots:
            if isinstance(snap.get("speaking_order"), list):
                valid_players.update(str(n) for n in snap["speaking_order"])
        if len(valid_players) < 2:
            continue

        turns = _segment_meeting_into_turns(m_utts, m, kw_list)
        if not turns:
            continue

        if progress_cb:
            progress_cb(
                f"LLM 正在按发言轮次对齐第 {m_i}/{len(vision.meetings)} 轮会议发言人...",
                0.94 + 0.05 * (m_i / max(1, len(vision.meetings))),
            )

        snap_lines = [f"- 开场顺序麦队列（严格从左到右、从上往下，末位播完跳回首位）：{' -> '.join(m.speaking_order)}"]
        for snap in m.order_snapshots:
            if snap.get("reason") == "post_mid_death_refresh" and isinstance(snap.get("speaking_order"), list):
                ts_s = float(snap.get("timestamp_sec", 0.0))
                dead_s = "、".join(str(x) for x in (snap.get("newly_dead") or [])) or "未知"
                snap_lines.append(
                    f"- [{ts_s:.1f}s 会议死人界面刷新] 新增死者：{dead_s} | 更新后顺序麦：{' -> '.join(str(x) for x in snap['speaking_order'])}"
                )
        for d in m.mid_meeting_deaths:
            ts_d = float(d.get("timestamp_sec", 0.0))
            vic = str(d.get("victim") or "未知")
            snap_lines.append(f"- [{ts_d:.1f}s 会议中途红叉暴毙] 死者：{vic}（此人之后不可能再发言）")

        turn_lines = []
        for t_idx, t_utts in enumerate(turns):
            t_s = t_utts[0].start_sec
            t_e = t_utts[-1].end_sec
            init_spk = t_utts[0].speaker_name
            joined = " ".join(u.text.strip() for u in t_utts)
            if len(joined) > 360:
                joined = joined[:200] + " ... " + joined[-140:]
            turn_lines.append(f"[Turn {t_idx}] [{t_s:.1f}~{t_e:.1f}s] (初标:{init_spk}) {joined}")

        sys_prompt = (
            "你是《Among Us》顺序麦会议发言人精准对齐专家。\n"
            "下方已将会议切分为连续的【发言轮次块（Turn 0, Turn 1, ...）】。\n\n"
            "【核心顺位推演铁律】\n"
            "1. **每次切换发言人时，先重新判定上一段（Turn k-1）到底是谁**，再严格按照当前存活网格的【从左到右、从上往下】顺位推算下一位；如果已经到最后一排最后一个人还没结束，则**循环跳回第一排第一个人**！\n"
            "2. **内容反推上一位与当前位**：\n"
            "   - 自报名字（如「小羊发言」「陆语发言」「这里是肖恩」）直接锁定该轮次；\n"
            "   - 下一位引用上一位（如 Turn k 说「根据刚才鱼洞东所说...」）强证明 Turn k-1 就是鱼洞东，进而 Turn k 是鱼洞东在队列里的下一位；\n"
            "   - 第三人称排他：如果某轮次说「我觉得陆语是狼」「TS还没发言」，说话人绝不是被点名的对象。\n"
            "3. **短暂插嘴不打乱主顺位**：如果某轮次仅是 1 句简短插嘴/补充（如「不对，我是雪降Bushi，不好意思」「你过了说一下」），标记 `is_interjection: true`，下一轮继续接主顺位。\n"
            "4. **会议中途死人**：死者立刻从队列移除，绝不可能在死亡后发言。\n"
            "5. 每个轮次的 `speaker` 必须严格取自本轮有效玩家标准ID。\n"
            '6. 严格返回 JSON：{"turns": [{"turn": 0, "speaker": "标准玩家ID", "is_interjection": false}]}。'
        )
        user_prompt = (
            f"### 第 {m.meeting_index} 轮会议顺序麦与死亡刷新信息\n"
            + "\n".join(snap_lines)
            + (f"\n\n### 本局全员真实身份参考\n" + "\n".join(role_hints) if role_hints else "")
            + f"\n\n### 本轮有效玩家标准ID\n{'、'.join(sorted(valid_players))}"
            + "\n\n### 会议发言轮次块\n"
            + "\n".join(turn_lines)
        )
        try:
            resp = llm.chat_json("analyst", sys_prompt, user_prompt, temperature=0.1)
            turn_items = resp.get("turns") if isinstance(resp, dict) else None
            if not isinstance(turn_items, list):
                continue

            llm_by_turn: Dict[int, Tuple[str, bool]] = {}
            for item in turn_items:
                if not isinstance(item, dict):
                    continue
                try:
                    t_idx = int(item.get("turn", -1))
                except (TypeError, ValueError):
                    continue
                if not (0 <= t_idx < len(turns)):
                    continue
                canon = canonicalize_player_name(str(item.get("speaker") or "").strip(), crew)
                if canon in valid_players:
                    llm_by_turn[t_idx] = (canon, bool(item.get("is_interjection", False)))

            # Apply Turn-level speaker labels with deterministic previous-speaker row-major propagation
            prev_main_speaker: Optional[str] = None
            prev_active_order: List[str] = _resolve_active_speaking_order(m, m.start_sec)
            for t_idx, t_utts in enumerate(turns):
                active_order = _resolve_active_speaking_order(m, t_utts[0].start_sec)
                if t_idx in llm_by_turn:
                    chosen, is_interj = llm_by_turn[t_idx]
                elif prev_main_speaker is not None:
                    chosen = _next_in_row_major_order(prev_main_speaker, active_order, prev_active_order)
                    is_interj = False
                else:
                    chosen = t_utts[0].speaker_name
                    is_interj = False

                for u in t_utts:
                    u.speaker_name = chosen
                    u.speaker_color = color_by_name.get(chosen, "")
                if not is_interj and chosen in valid_players:
                    prev_main_speaker = chosen
                    prev_active_order = active_order
        except Exception:
            continue

    return utterances


def run_stage2_audio(
    video_info: VideoInfo,
    match: MatchSegment,
    vision: MatchVisionResult,
    cache: CacheManager,
    settings: AppSettings,
    crew: CrewProfile,
    force: bool = False,
    progress_cb: ProgressCallback = None,
) -> MatchAudioResult:
    """Stage 2: Auto single/multi-track audio extraction, local Chinese ASR + emotion, sequential mic binding."""
    rel_cache = f"{match.match_id}/transcript.json"
    if not force:
        cached = cache.load_model(rel_cache, MatchAudioResult)
        if cached is not None:
            # Auto-invalidate old offline fallback cache if user now wants real ASR and it's available
            if cached.asr_backend in ("energy_fallback", "mock") and settings.audio.asr_backend == "funasr":
                try:
                    import funasr  # noqa: F401
                    cached = None
                except ImportError:
                    pass
        if cached is not None:
            if progress_cb:
                progress_cb(f"[{match.match_id}] 已命中 Stage 2 语音缓存", 1.0)
            return cached

    m_dir = cache.match_dir(match.match_id)
    use_multitrack = (
        settings.audio.multitrack.auto_detect and video_info.audio_tracks >= 2
    )
    audio_mode = "multitrack" if use_multitrack else "single_track"

    loader = SkillLoader(settings, crew)
    hotwords = crew.build_hotwords(extra_roles=loader.load_all_roles())

    if progress_cb:
        progress_cb(f"[{match.match_id}] 正在提取音频轨道（模式：{audio_mode}）...", 0.15)

    tracks_to_process: List[Tuple[int, str]] = []
    if use_multitrack:
        mt = settings.audio.multitrack
        if mt.mic_track_index < video_info.audio_tracks:
            tracks_to_process.append((mt.mic_track_index, "mic"))
        if mt.voice_track_index < video_info.audio_tracks:
            tracks_to_process.append((mt.voice_track_index, "voice"))
        if not tracks_to_process:
            tracks_to_process.append((0, "mixed"))
    else:
        tracks_to_process.append((0, "mixed"))

    all_utterances: List[Utterance] = []
    all_peaks: List[AudioPeak] = []
    boring_windows: List[List[float]] = []
    actual_backend = settings.audio.asr_backend

    for t_idx, t_label in tracks_to_process:
        wav_path = m_dir / f"audio_{t_label}.wav"
        if not wav_path.exists() or (force and Path(video_info.path).exists()):
            extract_audio_wav(
                video_info.path,
                wav_path,
                start_sec=match.start_sec,
                end_sec=match.end_sec,
                track_index=t_idx,
                settings=settings,
            )
        samples, sr = _read_wav_mono_float(wav_path)
        peaks, boring = _analyze_energy_curve(
            samples, sr, vision.meetings, settings.audio.action_peak_rms_multiplier
        )
        all_peaks.extend(peaks)
        if not boring_windows:
            boring_windows = boring

        if progress_cb:
            progress_cb(f"[{match.match_id}] 正在运行语音转写 ({t_label} / {actual_backend})...", 0.45)

        utts: List[Utterance] = []
        if settings.audio.asr_backend == "funasr":
            try:
                utts = _transcribe_with_funasr(wav_path, settings, hotwords, match.start_sec, t_label)
            except ImportError:
                actual_backend = "energy_fallback"
                utts = _energy_placeholder_utterances(samples, sr, match.start_sec, t_label)
        elif settings.audio.asr_backend == "openai_whisper":
            utts = _transcribe_with_openai_whisper(wav_path, settings, hotwords, match.start_sec, t_label)
        else:
            actual_backend = "mock"
            utts = _energy_placeholder_utterances(samples, sr, match.start_sec, t_label)

        all_utterances.extend(utts)

    all_utterances.sort(key=lambda u: u.start_sec)
    all_utterances = correct_transcript_names_from_meetings(
        all_utterances, vision.meetings, crew, vision=vision
    )
    all_utterances = normalize_trailing_pass_phrases(all_utterances, vision.meetings)
    if settings.audio.enable_llm_proofread and actual_backend not in ("energy_fallback", "mock"):
        llm = MultiRoleLLMClient(settings)
        if llm.is_configured("analyst"):
            all_utterances = proofread_utterances_with_llm(
                all_utterances,
                vision=vision,
                crew=crew,
                all_roles=loader.load_all_roles(),
                llm=llm,
                batch_size=settings.audio.proofread_batch_size,
                progress_cb=progress_cb,
            )
            all_utterances = normalize_trailing_pass_phrases(all_utterances, vision.meetings)
    all_utterances = bind_sequential_mic_speakers(
        all_utterances, vision.meetings, crew, settings.audio.turn_pass_keywords, pov_player=vision.pov_player
    )
    if settings.audio.enable_llm_proofread and actual_backend not in ("energy_fallback", "mock"):
        llm = MultiRoleLLMClient(settings)
        if llm.is_configured("analyst"):
            all_utterances = refine_meeting_speakers_with_llm(
                all_utterances,
                vision=vision,
                crew=crew,
                llm=llm,
                pass_keywords=settings.audio.turn_pass_keywords,
                progress_cb=progress_cb,
            )

    result = MatchAudioResult(
        match_id=match.match_id,
        audio_mode=audio_mode,
        asr_backend=actual_backend,
        utterances=all_utterances,
        action_peaks=all_peaks,
        boring_action_windows=boring_windows,
    )
    cache.save_model(rel_cache, result)
    if progress_cb:
        progress_cb(
            f"[{match.match_id}] Stage 2 完成：{len(all_utterances)} 条语音，{len(all_peaks)} 个情绪峰值",
            1.0,
        )
    return result
