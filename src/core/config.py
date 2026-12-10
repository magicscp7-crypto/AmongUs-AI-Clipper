from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import yaml
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SETTINGS_PATH = PROJECT_ROOT / "config" / "settings.yaml"


class PathsConfig(BaseModel):
    cache_dir: str = "cache"
    output_dir: str = "outputs"
    skills_dir: str = "skills"
    assets_dir: str = "assets"
    crew_profile: str = "config/crew_profile.yaml"
    ffmpeg_bin: str = ""
    ffprobe_bin: str = ""

    def resolve(self, rel_or_abs: str) -> Path:
        p = Path(rel_or_abs)
        return p if p.is_absolute() else (PROJECT_ROOT / p)


class RoleModelConfig(BaseModel):
    base_url: str = ""
    api_key: str = ""
    model: str = "deepseek-chat"
    temperature: float = 0.2


class LLMConfig(BaseModel):
    default_base_url: str = "https://api.openai.com/v1"
    default_api_key: str = ""
    timeout_seconds: int = 120
    max_retries: int = 2
    vlm: RoleModelConfig = Field(default_factory=lambda: RoleModelConfig(model="qwen-vl-plus", temperature=0.1))
    analyst: RoleModelConfig = Field(default_factory=lambda: RoleModelConfig(model="deepseek-chat", temperature=0.2))
    director: RoleModelConfig = Field(default_factory=lambda: RoleModelConfig(model="deepseek-chat", temperature=0.4))

    def resolve_role(self, role: str) -> Tuple[str, str, str, float]:
        cfg: RoleModelConfig = getattr(self, role)
        base_url = cfg.base_url or os.getenv("AU_LLM_BASE_URL") or self.default_base_url
        api_key = (
            cfg.api_key
            or os.getenv(f"AU_{role.upper()}_API_KEY")
            or os.getenv("AU_LLM_API_KEY")
            or os.getenv("OPENAI_API_KEY")
            or self.default_api_key
        )
        return base_url, api_key, cfg.model, cfg.temperature


class VisionROIs(BaseModel):
    bottom_right_buttons: List[float] = Field(default_factory=lambda: [0.74, 0.68, 0.99, 0.98])
    bottom_left_buttons: List[float] = Field(default_factory=lambda: [0.01, 0.68, 0.24, 0.98])
    center_banner: List[float] = Field(default_factory=lambda: [0.18, 0.34, 0.82, 0.66])
    meeting_grid: List[float] = Field(default_factory=lambda: [0.09, 0.16, 0.91, 0.80])
    top_edge_alert: List[float] = Field(default_factory=lambda: [0.05, 0.0, 0.95, 0.08])


class VisionThresholds(BaseModel):
    dark_frame_luma: float = 22.0
    button_change_diff: float = 28.0
    alert_red_ratio: float = 0.38
    meeting_grid_death_diff: float = 24.0


class VisionConfig(BaseModel):
    segment_scan_fps: float = 0.5
    min_match_duration_sec: float = 90.0
    action_scan_fps: float = 2.0
    meeting_scan_fps: float = 1.0
    enable_kill_detection: bool = True
    kill_pre_pad_sec: float = 5.0
    kill_post_pad_sec: float = 6.0
    max_kill_vlm_checks_per_match: int = 12
    rois: VisionROIs = Field(default_factory=VisionROIs)
    thresholds: VisionThresholds = Field(default_factory=VisionThresholds)


class MultitrackConfig(BaseModel):
    auto_detect: bool = True
    game_track_index: int = 0
    mic_track_index: int = 1
    voice_track_index: int = 2


class AudioConfig(BaseModel):
    asr_backend: str = "funasr"
    device: str = "cuda:0"
    sensevoice_model: str = "iic/SenseVoiceSmall"
    enable_diarization: bool = True
    campp_model: str = "iic/speech_campplus_sv_zh-cn_16k-common"
    multitrack: MultitrackConfig = Field(default_factory=MultitrackConfig)
    action_peak_rms_multiplier: float = 2.4
    enable_llm_proofread: bool = True
    proofread_batch_size: int = 40
    turn_pass_keywords: List[str] = Field(
        default_factory=lambda: ["过", "过了", "下一个", "交麦", "到你了", "轮到", "我说完了"]
    )


class RenderConfig(BaseModel):
    width: int = 1920
    height: int = 1080
    fps: int = 30
    video_codec: str = "libx264"
    crf: int = 20
    preset: str = "fast"
    audio_bitrate: str = "192k"
    normalize_loudness: bool = True
    speedup_factor: float = 2.0
    subtitle_font: str = "Microsoft YaHei"
    subtitle_font_size: int = 46
    full_recap_target_sec: List[int] = Field(default_factory=lambda: [300, 480])
    short_clip_target_sec: List[int] = Field(default_factory=lambda: [30, 60])
    max_short_clips_per_match: int = 3
    # V2/V3/V4 饭堂风混音与特效参数
    enable_bgm: bool = True
    bgm_normal_db: float = -22.0
    bgm_fastforward_db: float = -18.0
    enable_sfx: bool = True
    sfx_volume_db: float = -7.0
    sfx_cooldown_sec: float = 15.0
    max_sfx_per_full_recap: int = 6
    enable_auto_fastforward_whoosh: bool = False
    enable_callouts: bool = True
    enable_bw_effect: bool = True
    # V3/V3.1 精简视觉中心金句 + 互斥双轨字幕 + 极限高倍速精炼总结
    subtitle_mode: str = "smart_dual"  # "smart_dual" | "key_quotes_only" | "full"
    show_speaker_spotlight: bool = True
    fastforward_summary_mode: str = "smart"  # "smart" | "minimal" | "off" | "rolling"
    max_speedup_factor: float = 16.0
    max_fastforward_beat_out_sec: float = 4.5
    enable_action_fastforward_summary: bool = True
    # V5 玩家视角剪辑风格预设与高级特效开关
    # "auto" | "review_commentary" | "detective_logic" | "impostor_mastermind" | "comedy_canteen" | "fast_highlight"
    editing_style: str = "auto"
    enable_zoom_effect: bool = True
    enable_freeze_frame: bool = True
    enable_chapter_banners: bool = True


class WebConfig(BaseModel):
    host: str = "127.0.0.1"
    port: int = 8765
    job_auto_retry: bool = True
    job_retry_interval_sec: int = 180  # 失败后自动重试间隔（默认 180 秒 = 3 分钟）
    job_max_retries: int = 3           # 最大自动重试次数（0 表示不重试）
    github_repo: str = ""              # GitHub 仓库（如 "owner/repo"，留空则继承 version.DEFAULT_GITHUB_REPO）
    github_mirror: str = ""            # 可选 GitHub 下载加速镜像前缀（如 "https://gh-proxy.com/"）


class AppSettings(BaseModel):
    paths: PathsConfig = Field(default_factory=PathsConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    vision: VisionConfig = Field(default_factory=VisionConfig)
    audio: AudioConfig = Field(default_factory=AudioConfig)
    render: RenderConfig = Field(default_factory=RenderConfig)
    web: WebConfig = Field(default_factory=WebConfig)


class PlayerProfile(BaseModel):
    game_id: str
    aliases: List[str] = Field(default_factory=list)
    color: str = ""
    subtitle_hex: str = "&H00FFFFFF"
    notes: str = ""


class HouseRule(BaseModel):
    name: str
    description: str
    highlight_boost: str = "中"


class RoleCard(BaseModel):
    name: str
    aliases: List[str] = Field(default_factory=list)
    faction: str = "未知"
    archetype: str = "其他"
    mechanics: str = ""
    highlight_triggers: List[str] = Field(default_factory=list)


class MapProfile(BaseModel):
    name: str
    rooms: List[str] = Field(default_factory=list)


class CrewProfile(BaseModel):
    mod_base: str = "TheOtherUs-Edited"
    speaking_mode: str = "sequential_mic"
    players: List[PlayerProfile] = Field(default_factory=list)
    house_rules: List[HouseRule] = Field(default_factory=list)
    slang_glossary: Dict[str, str] = Field(default_factory=dict)
    custom_roles: List[RoleCard] = Field(default_factory=list)
    custom_maps: List[MapProfile] = Field(default_factory=list)

    def build_hotwords(self, extra_roles: Optional[List[RoleCard]] = None) -> List[str]:
        words: List[str] = []
        for p in self.players:
            words.append(p.game_id)
            words.extend(p.aliases)
        words.extend(self.slang_glossary.keys())
        for r in self.custom_roles:
            words.append(r.name)
            words.extend(r.aliases)
        if extra_roles:
            for r in extra_roles:
                words.append(r.name)
        for m in self.custom_maps:
            words.append(m.name)
            words.extend(m.rooms)
        # Deduplicate while preserving order
        seen = set()
        result = []
        for w in words:
            w = w.strip()
            if w and w not in seen:
                seen.add(w)
                result.append(w)
        return result


def _ensure_from_example(target: Path, example_name: str) -> None:
    """If a user config file does not exist yet on first launch, initialize it from its *.example.yaml template."""
    if target.exists():
        return
    example = target.parent / example_name
    if example.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(example.read_text(encoding="utf-8"), encoding="utf-8")


def load_settings(path: Optional[Path] = None) -> AppSettings:
    target = path or DEFAULT_SETTINGS_PATH
    if path is None:
        _ensure_from_example(target, "settings.example.yaml")
    if not target.exists():
        return AppSettings()
    with target.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return AppSettings.model_validate(data)


def save_settings(settings: AppSettings, path: Optional[Path] = None) -> None:
    target = path or DEFAULT_SETTINGS_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as f:
        yaml.safe_dump(settings.model_dump(), f, allow_unicode=True, sort_keys=False)


def load_crew_profile(settings: Optional[AppSettings] = None) -> CrewProfile:
    s = settings or load_settings()
    path = s.paths.resolve(s.paths.crew_profile)
    _ensure_from_example(path, "crew_profile.example.yaml")
    if not path.exists():
        return CrewProfile()
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return CrewProfile.model_validate(data)


def save_crew_profile(profile: CrewProfile, settings: Optional[AppSettings] = None) -> None:
    s = settings or load_settings()
    path = s.paths.resolve(s.paths.crew_profile)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(profile.model_dump(), f, allow_unicode=True, sort_keys=False)
