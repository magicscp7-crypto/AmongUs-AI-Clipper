from __future__ import annotations

from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class VideoInfo(BaseModel):
    path: str
    video_id: str
    duration_sec: float
    width: int
    height: int
    fps: float
    audio_tracks: int = 1
    file_size_mb: float = 0.0


class MatchSegment(BaseModel):
    match_id: str  # e.g. "match_01"
    index: int
    start_sec: float
    end_sec: float
    duration_sec: float
    thumbnail_path: Optional[str] = None
    summary_thumbnail_path: Optional[str] = None
    detected_role: Optional[str] = None
    detected_faction: Optional[str] = None
    detected_outcome: Optional[str] = None
    quick_preview_text: str = ""
    confidence: float = 0.8
    selected: bool = True
    notes: str = ""


class MatchIndexFile(BaseModel):
    video: VideoInfo
    matches: List[MatchSegment] = Field(default_factory=list)


class MeetingPlayerSlot(BaseModel):
    grid_index: int  # 0-based, strictly row-major: left-to-right, top-to-bottom
    row: int = 0
    col: int = 0
    name: str
    color: str = ""
    alive: bool = True
    is_reporter: bool = False


class MeetingWindow(BaseModel):
    meeting_index: int
    start_sec: float
    end_sec: float
    trigger_type: Literal["body_report", "emergency", "unknown"] = "unknown"
    reporter: Optional[str] = None
    players: List[MeetingPlayerSlot] = Field(default_factory=list)
    speaking_order: List[str] = Field(default_factory=list)
    order_snapshots: List[Dict[str, object]] = Field(default_factory=list)  # [{timestamp_sec, speaking_order, reason}]
    mid_meeting_deaths: List[Dict[str, object]] = Field(default_factory=list)


class VisionEvent(BaseModel):
    timestamp_sec: float  # relative to match start_sec
    abs_timestamp_sec: float  # absolute in original video
    phase: Literal["opening", "action", "meeting", "ending"]
    event_type: str  # e.g. skill_trigger, report_lit, sabotage_alert, meeting_start, mid_meeting_death, match_end
    priority: Literal["low", "medium", "high", "critical"] = "medium"
    description: str = ""
    frame_path: Optional[str] = None
    metadata: Dict[str, object] = Field(default_factory=dict)


class EndSummaryPlayer(BaseModel):
    name: str
    role: str = ""
    modifier: str = ""
    fate: str = ""  # e.g. 存活 / 被击杀于 陆语 / 警长走火 / 被猜测于 鱼洞东 / 被驱逐


class MatchEndSummary(BaseModel):
    winner_banner: str = ""  # e.g. 胜利 / 失败
    winner_reason: str = ""  # e.g. 律师代替客户胜利 / 用火焰净化一切
    players: List[EndSummaryPlayer] = Field(default_factory=list)
    frame_path: Optional[str] = None


class MatchVisionResult(BaseModel):
    match_id: str
    start_sec: float
    end_sec: float
    pov_player: str = ""  # 自动从录屏画面正中央角色头顶ID或结算底牌反推的主视角玩家ID（不写死特定人）
    pov_role: str = "未知职业"
    pov_faction: str = "未知阵营"
    pov_modifiers: List[str] = Field(default_factory=list)
    map_name: str = "未知地图"
    outcome: str = "未知结果"
    end_summary: Optional[MatchEndSummary] = None
    meetings: List[MeetingWindow] = Field(default_factory=list)
    events: List[VisionEvent] = Field(default_factory=list)


class Utterance(BaseModel):
    start_sec: float  # relative to match start_sec
    end_sec: float
    abs_start_sec: float
    abs_end_sec: float
    phase: Literal["action", "meeting", "unknown"] = "unknown"
    speaker_cluster: str = "SPK_0"
    speaker_name: str = "未知玩家"
    speaker_color: str = ""
    text: str
    emotions: List[str] = Field(default_factory=list)  # e.g. ["LAUGHTER", "SHOUT"]
    rms_energy: float = 0.0
    source_track: str = "mixed"  # mixed | mic | voice


class AudioPeak(BaseModel):
    start_sec: float
    end_sec: float
    rms_ratio: float
    phase: Literal["action", "meeting"] = "action"
    label: str = "情绪波动"


class MatchAudioResult(BaseModel):
    match_id: str
    audio_mode: Literal["single_track", "multitrack"] = "single_track"
    asr_backend: str = "funasr"
    utterances: List[Utterance] = Field(default_factory=list)
    action_peaks: List[AudioPeak] = Field(default_factory=list)
    boring_action_windows: List[List[float]] = Field(default_factory=list)


class CausalHighlight(BaseModel):
    highlight_id: str
    title: str
    archetype: str  # 明牌撒谎 / 离谱保狼 / 立Flag打脸 / 赌怪自爆 / 小丑骗票 / 村规违宪 ...
    score: int = Field(ge=1, le=10, default=8)
    setup_range: List[float] = Field(default_factory=list)  # [start, end] rel to match
    conflict_range: List[float] = Field(default_factory=list)
    payoff_range: List[float] = Field(default_factory=list)
    summary: str
    involved_players: List[str] = Field(default_factory=list)


class StoryGraph(BaseModel):
    match_id: str
    pov_role: str
    pov_faction: str
    map_name: str
    match_rating: int = Field(ge=1, le=10, default=7)
    one_line_hook: str = ""
    narrative_summary: str = ""
    key_deceptions_and_twists: List[str] = Field(default_factory=list)
    house_rule_violations: List[str] = Field(default_factory=list)
    highlights: List[CausalHighlight] = Field(default_factory=list)


class SfxCue(BaseModel):
    timestamp_sec: float  # relative to match start_sec
    sfx_type: Literal["whoosh", "ding", "slap", "clown", "boom"]
    source: Literal["ai", "rule"] = "ai"
    anchor_text: str = ""  # 触发音效的台词关键词（用于精确吸附到真实 ASR 句尾）
    reason: str = ""


class PunchlineCallout(BaseModel):
    start_sec: float  # relative to match start_sec
    duration_sec: float = 3.0
    text: str  # e.g. "🚩 经典毒奶：用生命保真凶"
    style: Literal["flag", "clown", "twist", "roast", "info_gap"] = "roast"


class BwEffectWindow(BaseModel):
    start_sec: float  # relative to match start_sec
    end_sec: float
    freeze_sec: float = 0.0  # >0 时在窗口起始处定格该秒数（戏剧定格黑白）
    vignette: bool = True
    reason: str = ""


class ZoomEffectWindow(BaseModel):
    start_sec: float  # relative to match start_sec
    end_sec: float
    scale: float = 1.15  # 1.08 ~ 1.25 放大倍率
    mode: Literal["smooth_in", "punch"] = "smooth_in"
    reason: str = ""


class SummaryBeat(BaseModel):
    start_sec: float  # relative to match start_sec
    end_sec: float
    speaker: str = ""  # speaker name or short phase tag
    text: str  # 12~28 chars concise rolling summary


class HighlightQuote(BaseModel):
    start_sec: float  # relative to match start_sec
    end_sec: float
    speaker: str = ""
    text: str  # 6~22 chars punchy key quote displayed in center visual focus
    emphasis: Literal["normal", "punchline", "accuse", "reveal"] = "normal"


class ClipSegment(BaseModel):
    start_sec: float  # relative to match start_sec
    end_sec: float
    speed: float = 1.0
    mute: bool = False
    role: Literal["hook", "normal", "speedup", "payoff", "flashback", "slowmo"] = "normal"
    bgm_mood: Literal["none", "fastforward", "suspense", "comedy", "climax"] = "suspense"
    badge_text: str = ""  # e.g. "⏩ 12x"
    focus_speaker: str = ""  # 当前高光发言人（用于画面发言人高光铭牌）
    summary_text: str = ""  # 可选极简快进标签
    summary_beats: List[SummaryBeat] = Field(default_factory=list)  # 仅在 rolling 模式下使用
    highlight_quotes: List[HighlightQuote] = Field(default_factory=list)  # 视觉中心醒目金句字幕
    reason: str = ""


class ClipPlan(BaseModel):
    clip_id: str
    clip_type: Literal["full_recap", "short_clip"]
    title: str
    hook_segment: Optional[ClipSegment] = None
    segments: List[ClipSegment] = Field(default_factory=list)
    sfx_cues: List[SfxCue] = Field(default_factory=list)
    callouts: List[PunchlineCallout] = Field(default_factory=list)
    bw_windows: List[BwEffectWindow] = Field(default_factory=list)
    zoom_windows: List[ZoomEffectWindow] = Field(default_factory=list)
    editing_style: str = "auto"
    estimated_duration_sec: float = 0.0


class MatchEDL(BaseModel):
    match_id: str
    full_recap: ClipPlan
    short_clips: List[ClipPlan] = Field(default_factory=list)


class RenderedClip(BaseModel):
    clip_id: str
    clip_type: Literal["full_recap", "short_clip"]
    title: str
    output_path: str
    subtitle_path: str
    duration_sec: float


class MatchRenderResult(BaseModel):
    match_id: str
    clips: List[RenderedClip] = Field(default_factory=list)
