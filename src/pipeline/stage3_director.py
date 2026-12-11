from __future__ import annotations

import json
import re
from typing import Callable, Dict, List, Optional, Tuple

from src.core.cache import CacheManager
from src.core.config import AppSettings, CrewProfile
from src.core.models import (
    BwEffectWindow,
    CausalHighlight,
    ClipPlan,
    ClipSegment,
    HighlightQuote,
    MatchAudioResult,
    MatchEDL,
    MatchSegment,
    MatchVisionResult,
    PunchlineCallout,
    SfxCue,
    StoryGraph,
    SummaryBeat,
    ZoomEffectWindow,
)
from src.llm.client import MultiRoleLLMClient
from src.llm.skill_loader import SkillLoader

ProgressCallback = Optional[Callable[[str, float], None]]

# --- 6 套玩家视角剪辑风格预设 ---
EDITING_STYLE_PRESETS: Dict[str, Dict[str, object]] = {
    "auto": {
        "name": "智能自适应视角",
        "spoiler_mode": "auto",
        "target_sec": [300, 480],
        "desc": "根据本局主视角阵营、职业与剧情高光自动匹配最合适的玩家视角风格。",
    },
    "review_commentary": {
        "name": "复盘解说视角（纯视觉上帝视角）",
        "spoiler_mode": "god_mode",
        "target_sec": [330, 510],
        "desc": "保留原声 + 上帝视角信息差图文批注卡 + 身份底牌揭晓 + 打脸闪回对比，适合深度复盘。",
    },
    "detective_logic": {
        "name": "硬核逻辑推理视角",
        "spoiler_mode": "suspense",
        "target_sec": [340, 520],
        "desc": "高完整度保留会议逻辑链、动线核验与归票博弈，克制特效、保持悬念直到真相揭晓。",
    },
    "impostor_mastermind": {
        "name": "内鬼/带刀老六视角",
        "spoiler_mode": "god_mode",
        "target_sec": [280, 450],
        "desc": "重点保留行动期刀人/钻管/关灯偷袭（配0.5x慢放与推镜），会议期突出明牌撒谎与好人互撕。",
    },
    "comedy_canteen": {
        "name": "饭堂整活娱乐视角",
        "spoiler_mode": "suspense",
        "target_sec": [270, 420],
        "desc": "放大立Flag打脸、离谱保狼、走火自爆与违宪名场面，拉满打脸闪回、黑白定格推镜与BGM骤停。",
    },
    "fast_highlight": {
        "name": "高能快节奏爽片视角",
        "spoiler_mode": "suspense",
        "target_sec": [180, 300],
        "desc": "紧凑3~5分钟高密度节奏，full_recap自动前置3~4s无剧透强Hook，砍掉冗长铺垫直奔爽点。",
    },
}


def resolve_editing_style(
    requested_style: str,
    vision: Optional[MatchVisionResult] = None,
    story: Optional[StoryGraph] = None,
) -> str:
    """Resolve 'auto' to one of the 5 concrete player-perspective presets based on match role & story."""
    st = (requested_style or "auto").strip().lower()
    if st in EDITING_STYLE_PRESETS and st != "auto":
        return st

    faction = (vision.pov_faction if vision else "") or (story.pov_faction if story else "")
    role = (vision.pov_role if vision else "") or (story.pov_role if story else "")

    # 1. Impostor or killing neutral/sheriff POV -> impostor_mastermind
    if any(k in faction for k in ("内鬼", "伪装者", "狼")) or any(
        k in role for k in ("豺狼", "纵火狂", "连环杀手", "吸血鬼", "狂战士", "送葬者", "抹除者", "变色龙")
    ):
        return "impostor_mastermind"

    # 2. Comedy/chaos roles or comedy-heavy story archetypes -> comedy_canteen
    if any(k in role for k in ("小丑", "失忆者", "执钮人")):
        return "comedy_canteen"
    if story and story.highlights:
        comedy_hits = sum(
            1
            for h in story.highlights
            if any(k in (h.archetype + h.title + h.summary) for k in ("打脸", "违宪", "保狼", "下饭", "失忆", "走火", "爆笑", "小丑"))
        )
        if comedy_hits >= 2 or len(story.house_rule_violations) >= 1:
            return "comedy_canteen"

    # 3. Information/detective crew roles -> detective_logic
    if any(k in role for k in ("侦探", "神谕者", "通讯兵", "黑客", "保安", "验尸官", "追踪者", "先知", "警长")):
        return "detective_logic"

    return "comedy_canteen"


def build_style_director_prompt(style_id: str, vision: Optional[MatchVisionResult] = None) -> str:
    """Build perspective-specific director prompt block including spoiler policy, pacing, and VFX directives."""
    preset = EDITING_STYLE_PRESETS.get(style_id, EDITING_STYLE_PRESETS["comedy_canteen"])
    name = str(preset["name"])
    min_s, max_s = preset["target_sec"]  # type: ignore[misc]
    spoiler_mode = str(preset["spoiler_mode"])

    spoiler_rule = (
        "【剧透策略：开启上帝视角】本风格允许结合末尾「游戏总结」底牌，在关键撒谎、保狼、栽赃瞬间用 `callouts`（优先 `style: \"info_gap\"`）直接点破真相与信息差，制造强烈上帝视角爽感。"
        if spoiler_mode == "god_mode"
        else "【剧透策略：保持悬念】严禁在前半段提前剧透真凶身份或最终胜负！花字和金句只暗示情绪张力（如「🚩 经典毒奶」「🔥 局势突变」），把底牌反转留到揭晓或末尾结算瞬间。"
    )

    detail_map = {
        "review_commentary": (
            "- **剪辑重心**：以纯视觉「上帝视角复盘」呈现整局因果。优先保留关键证词、逻辑漏洞、信息差对撞与赛后复盘原声。\n"
            "- **必用手法**：\n"
            "  1. 在关键撒谎/冤杀/反转处插入 2~4 条 `style: \"info_gap\"` 上帝视角批注卡（10~22字，如「🔍 上帝视角：真狼陆语正借面罩倒计时反咬」）；\n"
            "  2. 在反转揭晓或复盘时插入 **1~2 处 `role: \"flashback\"` 打脸闪回**（1.8~3.0s 回放前面立 Flag 或撒谎原话）；\n"
            "  3. 会议快进段写清楚每段动线要点，结尾结算页 1.0x 完整保留。"
        ),
        "detective_logic": (
            "- **剪辑重心**：硬核逻辑推理视角。关键会议的盘逻辑、时空脚程核验、多方证词交锋与归票发言完整保留（核心位 20~40s 1.0x 原声）；行动期重点保留查监控/管理室/心电图/路线伏笔。\n"
            "- **节奏与特效**：快进克制（8x~12x）；BGM 以 `suspense` 为主，少用 `clown` 搞笑音效；`zoom_windows` 用于关键证据/灵魂指控（2~3处）；花字克制，突出线索矛盾而非玩梗。"
        ),
        "impostor_mastermind": (
            "- **剪辑重心**：内鬼/带刀老六爽片视角。行动期刀人、钻管、关灯偷袭、极限逃离全程 1.0x 重点保留；会议期重点切出「明牌撒谎装好人」「嫁祸路人」「看着好人互撕偷笑」的高能片段。\n"
            "- **必用手法**：\n"
            "  1. 在最精彩的主视角出刀或极限反杀瞬间使用 **1~2 处 `role: \"slowmo\"`（`speed: 0.5`，源时长 1.5~2.8s）** 高光慢放；\n"
            "  2. 在出刀/关灯/撒谎得逞瞬间叠加 `zoom_windows`（1.12~1.18x 推镜）与 `style: \"info_gap\"` 上帝视角批注。"
        ),
        "comedy_canteen": (
            "- **剪辑重心**：饭堂整活娱乐视角。放大立 Flag 现场打脸、离谱保狼、警长走火、赌怪自爆、违宪起哄与赛后清算爆笑；无聊水麦用 12x~16x 高倍速压缩。\n"
            "- **必用手法**：\n"
            "  1. 在最强立 Flag 翻车瞬间插入 **1~2 处 `role: \"flashback\"` 打脸闪回**（1.5~2.8s）；\n"
            "  2. 在最强社死/走火/离谱保狼瞬间安排 **1~2 处戏剧定格黑白**（`bw_windows` 设 `freeze_sec: 0.9`, `vignette: true`）并搭配 `zoom_windows` + `clown/slap` 音效 + 饭堂吐槽花字。"
        ),
        "fast_highlight": (
            "- **剪辑重心**：高能快节奏爽片视角（目标成片 **3~5 分钟**）。大刀阔斧压缩铺垫与水麦，只保留最高能的冲突、出刀、对线金句与反转。\n"
            "- **必用手法**：\n"
            "  1. `full_recap` **必须配置 `hook_segment`**（3~4s 无剧透最强冲突前置 Hook）；\n"
            "  2. 灵活运用 `flashback`（1处）、`slowmo`（1处）和 `zoom_windows`（3~4处）保持全程高密视觉刺激。"
        ),
    }

    return (
        f"## 当前激活的玩家视角剪辑风格：【{name}（`{style_id}`）】\n"
        f"- 整局浓缩目标时长：**{min_s}~{max_s} 秒**\n"
        f"- {spoiler_rule}\n"
        f"{detail_map.get(style_id, detail_map['comedy_canteen'])}"
    )


def _fmt_ts(sec: float) -> str:
    m, s = divmod(max(0.0, sec), 60.0)
    return f"{int(m):02d}:{s:05.2f}"


def _resolve_pov_identity(
    vision: MatchVisionResult,
    crew: Optional[CrewProfile] = None,
) -> Tuple[str, str, str]:
    """Auto-detect POV player & role strictly from video content (NEVER hardcoded to crew.players[0]):
    1. Use `vision.pov_player` read from the center character in the video; backfill `pov_role` from `end_summary` if needed.
    2. If `vision.pov_player` is empty but `vision.pov_role` uniquely matches 1 player in `end_summary`, infer `pov_player` automatically!
    """
    pov_name = (vision.pov_player or "").strip()
    pov_role = (vision.pov_role or "未知职业").strip()
    pov_faction = (vision.pov_faction or "未知阵营").strip()

    end_players = vision.end_summary.players if (vision.end_summary and vision.end_summary.players) else []

    # Case A: We know pov_player visually -> backfill missing pov_role from end_summary
    if pov_name and end_players:
        for ep in end_players:
            if ep.name == pov_name and ep.role:
                if pov_role in ("", "未知", "未知职业"):
                    pov_role = ep.role
                if pov_faction in ("", "未知", "未知阵营"):
                    pov_faction = "见结算职业"
                break

    # Case B: pov_player not read visually, but opening pov_role uniquely identifies 1 player in end_summary
    if not pov_name and pov_role not in ("", "未知", "未知职业") and end_players:
        role_matches = [ep for ep in end_players if ep.role and (ep.role == pov_role or pov_role in ep.role or ep.role in pov_role)]
        if len(role_matches) == 1:
            pov_name = role_matches[0].name

    return pov_name, pov_role, pov_faction


def build_unified_timeline_log(
    match: MatchSegment,
    vision: MatchVisionResult,
    audio: MatchAudioResult,
    crew: Optional[CrewProfile] = None,
) -> str:
    """Fuse Stage 1 vision events and Stage 2 utterances into a compact chronological log."""
    pov_name, pov_role, pov_faction = _resolve_pov_identity(vision, crew)
    pov_header = (
        f"{pov_name}（由录屏画面自动识别的主视角，行动期屏幕正中央角色） — "
        if pov_name
        else "录屏第一人称主视角（行动期画面正中央持续移动角色） — "
    )
    lines = [
        f"# 单局事件与语音融合日志（{match.match_id}）",
        f"- 对局总时长：{match.duration_sec:.1f}s",
        f"- 主播视角身份：{pov_header}{pov_role}（{pov_faction}），附加词条：{', '.join(vision.pov_modifiers) or '无'}",
        f"- 地图：{vision.map_name}",
        f"- 最终结局：{vision.outcome}",
        f"- 会议轮数：{len(vision.meetings)} 轮（顺序麦模式）",
        "",
    ]

    if vision.end_summary and (vision.end_summary.players or vision.end_summary.winner_banner):
        lines.append("## 最终结局与全员底牌真相（上帝视角，用于以终为始倒推剪辑重点）")
        lines.append(
            f"- 胜负横幅：{vision.end_summary.winner_banner or '未知'} | 获胜原因：{vision.end_summary.winner_reason or '未知'}"
        )
        for ep in vision.end_summary.players:
            mod_str = f"（{ep.modifier}）" if ep.modifier else ""
            lines.append(f"- **{ep.name}**：{ep.role or '未知职业'}{mod_str} — {ep.fate or '未知状态'}")
        lines.append("")

    if vision.meetings:
        lines.append("## 会议顺序麦队列总览")
        for m in vision.meetings:
            order_str = " -> ".join(m.speaking_order) if m.speaking_order else "未识别"
            lines.append(
                f"- 第 {m.meeting_index} 轮 [{_fmt_ts(m.start_sec)} ~ {_fmt_ts(m.end_sec)}] "
                f"报告人：{m.reporter or '未知'} | 发言顺序：{order_str}"
            )
        lines.append("")

    timeline: List[Tuple[float, str]] = []
    for ev in vision.events:
        tag = f"[视觉|{ev.priority.upper()}|{ev.event_type}]"
        timeline.append((ev.timestamp_sec, f"[{_fmt_ts(ev.timestamp_sec)}] {tag} {ev.description}"))

    for pk in audio.action_peaks:
        if pk.phase == "action":
            timeline.append(
                (
                    pk.start_sec,
                    f"[{_fmt_ts(pk.start_sec)}~{_fmt_ts(pk.end_sec)}] [音频峰值|{pk.label}] 能量倍率={pk.rms_ratio}x",
                )
            )

    for u in audio.utterances:
        emo = f" ({','.join(u.emotions)})" if u.emotions else ""
        spk = f"{u.speaker_name}({u.speaker_color})" if u.speaker_color else u.speaker_name
        timeline.append(
            (
                u.start_sec,
                f"[{_fmt_ts(u.start_sec)}~{_fmt_ts(u.end_sec)}] [{u.phase}|{spk}]{emo}: {u.text}",
            )
        )

    timeline.sort(key=lambda x: x[0])
    lines.append("## 时间轴明细")
    lines.extend(item[1] for item in timeline)

    if audio.boring_action_windows:
        lines.append("\n## 无聊纯跑图静音区间（建议丢弃或 2x 加速）")
        for w in audio.boring_action_windows:
            lines.append(f"- [{w[0]:.1f}s ~ {w[1]:.1f}s]")

    return "\n".join(lines)


def render_story_graph_markdown(story: StoryGraph) -> str:
    lines = [
        f"# 对局剧情与逻辑图谱 — {story.match_id}",
        f"- **视角身份**：{story.pov_role}（{story.pov_faction}） | **地图**：{story.map_name} | **推荐指数**：{story.match_rating}/10",
        f"- **一句话爆点 Hook**：{story.one_line_hook}",
        "",
        "## 整局剧情脉络",
        story.narrative_summary,
        "",
    ]
    if story.key_deceptions_and_twists:
        lines.append("## 信息差、谎言与反转")
        for item in story.key_deceptions_and_twists:
            lines.append(f"- {item}")
        lines.append("")
    if story.house_rule_violations:
        lines.append("## 车队村规踩线 / 整活名场面")
        for item in story.house_rule_violations:
            lines.append(f"- {item}")
        lines.append("")
    lines.append("## 因果链高光清单")
    for h in story.highlights:
        lines.append(f"### [{h.highlight_id}] {h.title}（{h.archetype} | 评分 {h.score}/10）")
        lines.append(f"- 伏笔（因）：`{h.setup_range}` | 爆发（果）：`{h.conflict_range}` | 收尾（包袱）：`{h.payoff_range}`")
        lines.append(f"- 涉及玩家：{', '.join(h.involved_players) or '多人'}")
        lines.append(f"- 剧情拆解：{h.summary}\n")
    return "\n".join(lines)


def _fallback_story_graph(
    match: MatchSegment, vision: MatchVisionResult, audio: MatchAudioResult
) -> StoryGraph:
    """Deterministic fallback when LLM API key is not configured yet."""
    dur = match.duration_sec
    highlights: List[CausalHighlight] = []

    # Prioritize critical mid-meeting deaths or high-priority vision events
    key_events = [e for e in vision.events if e.priority in ("critical", "high") and e.phase != "opening"]
    if not key_events and audio.action_peaks:
        for idx, pk in enumerate(audio.action_peaks[:3], start=1):
            highlights.append(
                CausalHighlight(
                    highlight_id=f"H{idx}",
                    title=f"高能情绪爆发 #{idx}",
                    archetype="情绪高能",
                    score=8,
                    setup_range=[max(0.0, round(pk.start_sec - 8.0, 2)), round(pk.start_sec, 2)],
                    conflict_range=[round(pk.start_sec, 2), round(pk.end_sec, 2)],
                    payoff_range=[round(pk.end_sec, 2), min(dur, round(pk.end_sec + 6.0, 2))],
                    summary=f"检测到 {pk.rms_ratio}x 音量峰值（离线规则兜底生成，配置 LLM API 后将启用完整剧情推理）。",
                )
            )
    else:
        for idx, ev in enumerate(key_events[:3], start=1):
            t = ev.timestamp_sec
            highlights.append(
                CausalHighlight(
                    highlight_id=f"H{idx}",
                    title=ev.description[:24] or f"关键事件 #{idx}",
                    archetype=ev.event_type,
                    score=9 if ev.priority == "critical" else 7,
                    setup_range=[max(0.0, round(t - 10.0, 2)), round(t, 2)],
                    conflict_range=[round(t, 2), min(dur, round(t + 12.0, 2))],
                    payoff_range=[min(dur, round(t + 12.0, 2)), min(dur, round(t + 20.0, 2))],
                    summary=ev.description,
                )
            )

    if not highlights:
        mid = dur * 0.5
        highlights.append(
            CausalHighlight(
                highlight_id="H1",
                title="核心对局片段",
                archetype="常规高光",
                score=7,
                setup_range=[0.0, min(dur, 10.0)],
                conflict_range=[max(0.0, round(mid - 10.0, 2)), min(dur, round(mid + 10.0, 2))],
                payoff_range=[max(0.0, round(dur - 12.0, 2)), round(dur, 2)],
                summary="离线占位高光（配置云端 API Key 后自动启用 AI 深度推理）。",
            )
        )

    return StoryGraph(
        match_id=match.match_id,
        pov_role=vision.pov_role,
        pov_faction=vision.pov_faction,
        map_name=vision.map_name,
        match_rating=7,
        one_line_hook=f"{vision.pov_role}视角的精彩 Mod 对局",
        narrative_summary="（离线规则兜底生成）请在 Web UI 设置页填写 OpenAI 兼容 API Key 以开启完整 AU 谎言与信息差推理。",
        highlights=highlights,
    )


def _auto_fastforward_speed(gap_sec: float, max_speedup: float = 16.0) -> float:
    """Ultra-high-speed fast-forward curve ('倍速要多高有多高') for skipped stretches."""
    if gap_sec < 12.0:
        return min(max_speedup, 8.0)
    if gap_sec < 45.0:
        return min(max_speedup, 12.0)
    return min(max_speedup, 16.0)


def _build_meeting_fastforward_summary(
    start_sec: float,
    end_sec: float,
    vision: Optional[MatchVisionResult],
    audio: Optional[MatchAudioResult],
) -> str:
    """If a muted fast-forward segment overlaps a meeting, synthesize a fallback 1-line speaker summary."""
    if vision is None or not vision.meetings:
        return ""
    overlaps_meeting = any(
        min(end_sec, m.end_sec) - max(start_sec, m.start_sec) >= 2.0
        for m in vision.meetings
    )
    if not overlaps_meeting:
        return ""

    speakers: List[str] = []
    if audio is not None:
        for u in audio.utterances:
            if u.end_sec >= start_sec and u.start_sec <= end_sec:
                name = u.speaker_name
                if name and name != "未知玩家" and name not in speakers:
                    speakers.append(name)
    if speakers:
        shown = "、".join(speakers[:4])
        suffix = "等" if len(speakers) > 4 else ""
        return f"{shown}{suffix}常规报位置/过麦"
    return "会议常规讨论与投票过渡"


def _extract_protected_kill_windows(
    vision: Optional[MatchVisionResult],
    match_duration: float,
    pre_pad: float = 5.0,
    post_pad: float = 6.0,
) -> List[Tuple[float, float, str]]:
    """Extract merged [start_sec, end_sec, kind] windows for POV kills and witnessed kills."""
    if vision is None or not vision.events:
        return []
    raw: List[Tuple[float, float, str]] = []
    for ev in vision.events:
        if ev.event_type not in ("pov_kill", "witness_kill"):
            continue
        meta = ev.metadata or {}
        p_s = float(meta.get("protect_start_sec", ev.timestamp_sec - pre_pad))
        p_e = float(meta.get("protect_end_sec", ev.timestamp_sec + post_pad))
        p_s = round(max(0.0, min(match_duration - 0.5, p_s)), 2)
        p_e = round(max(p_s + 0.5, min(match_duration, p_e)), 2)
        raw.append((p_s, p_e, ev.event_type))

    if not raw:
        return []
    raw.sort(key=lambda x: (x[0], x[1]))
    merged: List[Tuple[float, float, str]] = [raw[0]]
    for s, e, kind in raw[1:]:
        ps, pe, pkind = merged[-1]
        if s <= pe + 1.0:
            merged[-1] = (ps, max(pe, e), "pov_kill" if "pov_kill" in (pkind, kind) else kind)
        else:
            merged.append((s, e, kind))
    return merged


def _clip_beats(beats: List[SummaryBeat], start_sec: float, end_sec: float) -> List[SummaryBeat]:
    clipped: List[SummaryBeat] = []
    for b in beats:
        bs = max(start_sec, b.start_sec)
        be = min(end_sec, b.end_sec)
        if be - bs >= 0.4 and b.text and b.text.strip():
            clipped.append(
                SummaryBeat(
                    start_sec=round(bs, 2),
                    end_sec=round(be, 2),
                    speaker=b.speaker.strip(),
                    text=b.text.strip(),
                )
            )
    clipped.sort(key=lambda x: x.start_sec)
    return clipped


def _apply_protected_normal_windows(
    segments: List[ClipSegment],
    protected_windows: List[Tuple[float, float, str]],
) -> List[ClipSegment]:
    """Guarantee that POV kill & witness-kill windows are NEVER fast-forwarded or muted."""
    if not protected_windows or not segments:
        return segments

    current = list(segments)
    for p_s, p_e, kind in protected_windows:
        badge_default = "🔪 主视角出刀" if kind == "pov_kill" else "👀 目击刀人"
        reason_default = "主视角刀人（硬性禁止快进）" if kind == "pov_kill" else "目击刀人（硬性禁止快进）"
        updated: List[ClipSegment] = []
        for seg in current:
            # No overlap
            if seg.end_sec <= p_s or seg.start_sec >= p_e:
                updated.append(seg)
                continue
            ov_s = max(seg.start_sec, p_s)
            ov_e = min(seg.end_sec, p_e)
            if ov_e - ov_s < 0.2:
                updated.append(seg)
                continue

            # Left non-protected slice
            if ov_s - seg.start_sec >= 0.4:
                updated.append(
                    seg.model_copy(
                        update={
                            "end_sec": round(ov_s, 2),
                            "summary_beats": _clip_beats(seg.summary_beats, seg.start_sec, ov_s),
                        }
                    )
                )
            else:
                ov_s = seg.start_sec

            # Right non-protected slice check (absorb tiny <0.4s sliver into protected normal segment)
            has_right = (seg.end_sec - ov_e) >= 0.4
            mid_end = round(ov_e, 2) if has_right else seg.end_sec

            # Protected middle slice -> strictly 1.0x unmuted!
            mid_mood = seg.bgm_mood if (not seg.mute and seg.bgm_mood != "fastforward") else "climax"
            updated.append(
                ClipSegment(
                    start_sec=round(ov_s, 2),
                    end_sec=mid_end,
                    speed=1.0,
                    mute=False,
                    role="normal",
                    bgm_mood=mid_mood,
                    badge_text=badge_default,
                    summary_text="",
                    summary_beats=[],
                    reason=reason_default,
                )
            )

            if has_right:
                updated.append(
                    seg.model_copy(
                        update={
                            "start_sec": round(ov_e, 2),
                            "summary_beats": _clip_beats(seg.summary_beats, ov_e, seg.end_sec),
                        }
                    )
                )
        current = updated
    return current


def _needs_dense_beats(seg: ClipSegment, max_beat_out_sec: float) -> bool:
    if not seg.mute:
        return False
    out_dur = (seg.end_sec - seg.start_sec) / max(0.5, seg.speed)
    if out_dur < 2.2:
        return False
    if not seg.summary_beats:
        return True
    beats = _clip_beats(seg.summary_beats, seg.start_sec, seg.end_sec)
    if not beats:
        return True
    # Check if any beat stays static too long on screen or if there are large uncovered gaps
    cursor = seg.start_sec
    for b in beats:
        if (b.start_sec - cursor) / seg.speed >= max_beat_out_sec * 0.75:
            return True
        if (b.end_sec - b.start_sec) / seg.speed > max_beat_out_sec + 1.2:
            return True
        cursor = max(cursor, b.end_sec)
    if (seg.end_sec - cursor) / seg.speed >= max_beat_out_sec * 0.75:
        return True
    return False


def _partition_fastforward_windows(
    seg: ClipSegment,
    audio: Optional[MatchAudioResult],
    max_beat_out_sec: float,
) -> List[Tuple[float, float, str, List[str]]]:
    """Partition a fast-forward segment into seamless rolling beat windows targeting ~3.5-4.5s output each."""
    target_src = max(6.0, seg.speed * max(2.5, max_beat_out_sec))
    seg_utts = (
        [u for u in audio.utterances if u.end_sec > seg.start_sec and u.start_sec < seg.end_sec]
        if audio is not None
        else []
    )
    if not seg_utts:
        # Pure silent/action fast-forward: split evenly if very long
        n_chunks = max(1, int(round((seg.end_sec - seg.start_sec) / target_src)))
        step = (seg.end_sec - seg.start_sec) / n_chunks
        return [
            (
                round(seg.start_sec + i * step, 2),
                round(seg.end_sec if i == n_chunks - 1 else seg.start_sec + (i + 1) * step, 2),
                "",
                [],
            )
            for i in range(n_chunks)
        ]

    # Group utterances into speaker-aligned / duration-capped buckets
    buckets: List[List] = []
    cur_bucket: List = []
    cur_start = seg.start_sec
    cur_spk = ""

    for u in seg_utts:
        u_spk = u.speaker_name if (u.speaker_name and u.speaker_name != "未知玩家") else ""
        if not cur_bucket:
            cur_bucket = [u]
            cur_start = max(seg.start_sec, u.start_sec)
            cur_spk = u_spk
            continue
        span = min(seg.end_sec, u.end_sec) - cur_start
        spk_changed = bool(u_spk and cur_spk and u_spk != cur_spk)
        if (spk_changed and span >= target_src * 0.45) or span >= target_src:
            buckets.append(cur_bucket)
            cur_bucket = [u]
            cur_start = max(seg.start_sec, u.start_sec)
            cur_spk = u_spk
        else:
            cur_bucket.append(u)
            if not cur_spk and u_spk:
                cur_spk = u_spk
    if cur_bucket:
        buckets.append(cur_bucket)

    # Convert buckets into seamless [start, end] windows covering [seg.start_sec, seg.end_sec]
    windows: List[Tuple[float, float, str, List[str]]] = []
    for idx, b_utts in enumerate(buckets):
        w_start = seg.start_sec if idx == 0 else windows[-1][1]
        if idx == len(buckets) - 1:
            w_end = seg.end_sec
        else:
            next_start = max(seg.start_sec, buckets[idx + 1][0].start_sec)
            this_end = min(seg.end_sec, b_utts[-1].end_sec)
            w_end = round(max(w_start + 0.5, min(seg.end_sec, (this_end + next_start) * 0.5)), 2)

        # Pick dominant speaker for this bucket
        spk_counts: Dict[str, int] = {}
        texts: List[str] = []
        for u in b_utts:
            if u.speaker_name and u.speaker_name != "未知玩家":
                spk_counts[u.speaker_name] = spk_counts.get(u.speaker_name, 0) + 1
            if u.text and not u.text.startswith("[离线占位"):
                texts.append(u.text.strip())
        dom_spk = max(spk_counts.items(), key=lambda kv: kv[1])[0] if spk_counts else ""
        windows.append((round(w_start, 2), round(w_end, 2), dom_spk, texts))

    return windows


def _fallback_beat_text(speaker: str, texts: List[str], in_meeting: bool) -> str:
    if texts:
        joined = " ".join(texts)
        joined = re.sub(r"[嗯呃啊哦唉那个就是然后吧呢嘛哈，,。.！!？?]+", " ", joined).strip()
        snippet = joined[:22] + ("…" if len(joined) > 22 else "")
        if snippet:
            return snippet
    if in_meeting:
        return f"{speaker}常规报动线/过麦" if speaker else "会议常规讨论与过麦"
    return "众人分头跑图做任务"


def _ensure_dense_fastforward_summaries(
    plan: ClipPlan,
    vision: Optional[MatchVisionResult],
    audio: Optional[MatchAudioResult],
    llm: Optional[MultiRoleLLMClient],
    settings: AppSettings,
) -> ClipPlan:
    """Guarantee every long muted fast-forward segment has dense rolling summary_beats (no long BGM-only gaps)."""
    max_beat_out = max(2.5, settings.render.max_fastforward_beat_out_sec)
    allow_action_summary = settings.render.enable_action_fastforward_summary

    def _overlaps_meeting(s: float, e: float) -> bool:
        if vision is None or not vision.meetings:
            return False
        return any(min(e, m.end_sec) - max(s, m.start_sec) >= 1.5 for m in vision.meetings)

    pending_jobs: List[Dict[str, object]] = []
    seg_windows_map: Dict[int, List[Tuple[float, float, str, List[str], bool]]] = {}

    for seg_idx, seg in enumerate(plan.segments):
        if not _needs_dense_beats(seg, max_beat_out):
            continue
        in_m = _overlaps_meeting(seg.start_sec, seg.end_sec)
        has_utts = bool(
            audio
            and any(u.end_sec > seg.start_sec and u.start_sec < seg.end_sec for u in audio.utterances)
        )
        if (not in_m) and (not has_utts) and (not allow_action_summary):
            continue

        parts = _partition_fastforward_windows(seg, audio, max_beat_out)
        enriched_parts: List[Tuple[float, float, str, List[str], bool]] = []
        for b_idx, (ws, we, spk, texts) in enumerate(parts):
            enriched_parts.append((ws, we, spk, texts, in_m))
            if texts:
                job_id = f"{seg_idx}_{b_idx}"
                pending_jobs.append(
                    {
                        "id": job_id,
                        "phase": "会议" if in_m else "行动期",
                        "speaker": spk or "多名玩家",
                        "transcript": " / ".join(texts)[:280],
                    }
                )
        seg_windows_map[seg_idx] = enriched_parts

    # Single batched LLM call to summarize all fast-forward dialogue beats crisply
    llm_summaries: Dict[str, str] = {}
    if pending_jobs and llm is not None and llm.is_configured("director"):
        sys_p = (
            "你是《Among Us》爆款切片编导，负责为【消音快进片段】编写底部滚动总结卡片。\n"
            "要求：\n"
            "1. 每条总结控制在 **12~26 个汉字**，信息密度高、直接说核心（报了什么房间动线、保了谁、踩了谁、做了什么任务或吐槽了什么）。\n"
            "2. 不要加“【快进总结】”前缀，不要复述废话语气词。\n"
            '3. 严格返回 JSON：{"summaries": {"id": "12~26字精炼总结"}}。'
        )
        user_p = "请为以下快进片段逐条生成精炼滚动总结：\n" + json.dumps(
            pending_jobs, ensure_ascii=False, indent=1
        )
        try:
            resp = llm.chat_json("director", sys_p, user_p, temperature=0.2)
            raw_map = resp.get("summaries") if isinstance(resp, dict) else None
            if isinstance(raw_map, dict):
                for k, v in raw_map.items():
                    if isinstance(v, str) and v.strip():
                        llm_summaries[str(k)] = v.strip()[:34]
        except Exception:
            pass

    # Write generated beats back onto segments
    for seg_idx, parts in seg_windows_map.items():
        seg = plan.segments[seg_idx]
        beats: List[SummaryBeat] = []
        for b_idx, (ws, we, spk, texts, in_m) in enumerate(parts):
            job_id = f"{seg_idx}_{b_idx}"
            txt = llm_summaries.get(job_id) or _fallback_beat_text(spk, texts, in_m)
            beats.append(
                SummaryBeat(
                    start_sec=ws,
                    end_sec=we,
                    speaker=spk if in_m else "",
                    text=txt,
                )
            )
        seg.summary_beats = beats
        if beats and not seg.summary_text.strip():
            seg.summary_text = beats[0].text

    return plan


def _text_overlap_score(needle: str, haystack: str) -> float:
    n_clean = re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]", "", needle or "").lower()
    h_clean = re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]", "", haystack or "").lower()
    if not n_clean or not h_clean:
        return 0.0
    if n_clean in h_clean:
        return 1.0
    matched = sum(1 for ch in n_clean if ch in h_clean)
    return matched / len(n_clean)


def _snap_highlight_quote_to_asr(
    q: HighlightQuote,
    seg_s: float,
    seg_e: float,
    audio: Optional[MatchAudioResult],
) -> HighlightQuote:
    """Snap a highlight_quote's [start_sec, end_sec] strictly onto the matching real ASR utterance."""
    if audio is None or not audio.utterances:
        return q
    cands = [
        u for u in audio.utterances
        if u.end_sec >= (seg_s - 1.5) and u.start_sec <= (seg_e + 1.5)
        and u.text and not u.text.startswith("[离线占位")
    ]
    if not cands:
        return q
    best_u = None
    best_score = 0.0
    for u in cands:
        ov = _text_overlap_score(q.text, u.text)
        # Prefer closer timestamp as tie-breaker
        dist_penalty = min(0.25, abs(u.start_sec - q.start_sec) * 0.015)
        sc = ov - dist_penalty
        if ov >= 0.35 and sc > best_score:
            best_score = sc
            best_u = u
    if best_u is not None:
        snapped_s = round(max(seg_s, best_u.start_sec), 2)
        snapped_e = round(min(seg_e, max(snapped_s + 0.6, best_u.end_sec)), 2)
        if snapped_e - snapped_s >= 0.4:
            return q.model_copy(update={"start_sec": snapped_s, "end_sec": snapped_e})
    return q


def _snap_sfx_to_asr_end(
    cue: SfxCue,
    audio: Optional[MatchAudioResult],
    match_duration: float,
) -> SfxCue:
    """Snap AI dialogue SFX (ding/slap/clown) to the exact end of the matching ASR punchline sentence."""
    if (
        audio is None
        or not audio.utterances
        or cue.source != "ai"
        or cue.sfx_type not in ("ding", "slap", "clown")
    ):
        return cue
    cands = [
        u for u in audio.utterances
        if abs(((u.start_sec + u.end_sec) * 0.5) - cue.timestamp_sec) <= 7.0
        and u.text and not u.text.startswith("[离线占位")
    ]
    if not cands:
        return cue
    best_u = None
    if cue.anchor_text and cue.anchor_text.strip():
        best_sc = 0.0
        for u in cands:
            sc = _text_overlap_score(cue.anchor_text, u.text)
            if sc >= 0.35 and sc > best_sc:
                best_sc = sc
                best_u = u
    if best_u is None:
        # Fallback: pick the utterance containing cue.timestamp_sec, or closest utterance ending near it
        containing = [u for u in cands if u.start_sec <= cue.timestamp_sec <= u.end_sec]
        if containing:
            best_u = containing[0]
        else:
            best_u = min(cands, key=lambda u: abs(u.end_sec - cue.timestamp_sec))
    snapped_ts = round(max(0.0, min(match_duration, best_u.end_sec - 0.1)), 2)
    return cue.model_copy(update={"timestamp_sec": snapped_ts})


def _extract_fallback_highlight_quotes(
    start_sec: float,
    end_sec: float,
    audio: Optional[MatchAudioResult],
    max_quotes: int = 2,
) -> Tuple[str, List[HighlightQuote]]:
    """Infer dominant speaker and 1-2 concise key quotes for a 1.0x speaking segment when LLM omitted them."""
    if audio is None or not audio.utterances:
        return "", []
    utts = [
        u for u in audio.utterances
        if min(end_sec, u.end_sec) - max(start_sec, u.start_sec) >= 0.4
        and u.text
        and not u.text.startswith("[离线占位")
    ]
    if not utts:
        return "", []

    spk_counts: Dict[str, int] = {}
    for u in utts:
        if u.speaker_name and u.speaker_name != "未知玩家":
            spk_counts[u.speaker_name] = spk_counts.get(u.speaker_name, 0) + 1
    dom_spk = max(spk_counts.items(), key=lambda kv: kv[1])[0] if spk_counts else ""

    # Score utterances: prefer emotional tags, accusing/claiming keywords, and punchy length
    key_re = re.compile(r"(刀|狼|保|铁|自爆|警长|赌|通讯兵|小丑|尸体|鸡腿|投|出|骗|怀疑|看到|目击|修电|拍警|违宪|养猪|排坑|叠刀|倒钩|绑票|赌穿|天眼|心电图|我靠|卧槽)")
    scored: List[Tuple[float, object]] = []
    for u in utts:
        sc = float(len(u.emotions)) * 2.5 + len(key_re.findall(u.text)) * 1.8
        if 6 <= len(u.text.strip()) <= 28:
            sc += 1.0
        scored.append((sc, u))
    scored.sort(key=lambda x: x[0], reverse=True)

    picked = sorted([item[1] for item in scored[:max_quotes]], key=lambda u: u.start_sec)
    quotes: List[HighlightQuote] = []
    for u in picked:
        txt = u.text.strip()
        if len(txt) > 22:
            # Trim to crisp punchy clause
            clauses = [c.strip() for c in re.split(r"[，,。！？!?；;]", txt) if len(c.strip()) >= 4]
            best_c = max(clauses, key=lambda c: len(key_re.findall(c)) * 3 + (1 if len(c) <= 18 else 0)) if clauses else txt[:20]
            txt = best_c[:22]
        qs = round(max(start_sec, u.start_sec), 2)
        qe = round(min(end_sec, max(qs + 0.8, u.end_sec)), 2)
        quotes.append(
            HighlightQuote(
                start_sec=qs,
                end_sec=qe,
                speaker=u.speaker_name if (u.speaker_name and u.speaker_name != "未知玩家") else dom_spk,
                text=txt,
                emphasis="punchline" if u.emotions else "normal",
            )
        )
    return dom_spk, quotes


def _snap_segment_boundaries_to_asr(
    segments: List[ClipSegment],
    audio: Optional[MatchAudioResult],
    match_duration: float,
    pad_sec: float = 0.2,
    max_expand_sec: float = 1.6,
) -> List[ClipSegment]:
    """Gently expand 1.0x normal speaking segment edges to complete ASR utterance boundaries so sentences are never chopped mid-word."""
    if not segments or audio is None or not audio.utterances:
        return segments
    utts = [u for u in audio.utterances if u.text and not u.text.startswith("[离线占位")]
    if not utts:
        return segments

    snapped: List[ClipSegment] = []
    for seg in segments:
        if seg.mute or seg.role not in ("normal", "payoff"):
            snapped.append(seg)
            continue
        new_s = seg.start_sec
        new_e = seg.end_sec
        for u in utts:
            # Start boundary lands inside an utterance -> snap back to utterance start
            if u.start_sec < new_s < u.end_sec and (new_s - u.start_sec) <= max_expand_sec:
                new_s = max(0.0, round(u.start_sec - pad_sec, 2))
            # End boundary lands inside an utterance -> snap forward to utterance end
            if u.start_sec < new_e < u.end_sec and (u.end_sec - new_e) <= max_expand_sec:
                new_e = min(match_duration, round(u.end_sec + pad_sec, 2))
        if new_e > new_s + 0.4:
            snapped.append(seg.model_copy(update={"start_sec": new_s, "end_sec": new_e}))
        else:
            snapped.append(seg)
    return snapped


def _merge_adjacent_muted_speedups(segments: List[ClipSegment]) -> List[ClipSegment]:
    """Merge consecutive back-to-back muted speedup segments into a single clean block
    so fast-forward duration & summary coverage are evaluated on the true uninterrupted fast-forward span.
    """
    if len(segments) <= 1:
        return segments
    merged: List[ClipSegment] = [segments[0]]
    for seg in segments[1:]:
        prev = merged[-1]
        if prev.mute and seg.mute and prev.role == "speedup" and seg.role == "speedup" and abs(seg.start_sec - prev.end_sec) <= 0.1:
            # Weighted effective speed or keep higher speed
            spd = max(prev.speed, seg.speed)
            combined_beats = list(prev.summary_beats) + list(seg.summary_beats)
            combined_sum = prev.summary_text.strip() or seg.summary_text.strip()
            merged[-1] = prev.model_copy(
                update={
                    "end_sec": seg.end_sec,
                    "speed": spd,
                    "badge_text": f"⏩ {spd:.0f}x",
                    "summary_text": combined_sum,
                    "summary_beats": combined_beats,
                }
            )
        else:
            merged.append(seg)
    return merged


def _clamp_clip_plan(
    plan: ClipPlan,
    match_duration: float,
    vision: Optional[MatchVisionResult] = None,
    audio: Optional[MatchAudioResult] = None,
    sfx_cooldown_sec: float = 15.0,
    kill_pre_pad_sec: float = 5.0,
    kill_post_pad_sec: float = 6.0,
    max_speedup: float = 16.0,
    enable_auto_whoosh: bool = False,
    max_sfx_count: int = 6,
    fastforward_summary_mode: str = "smart",
) -> ClipPlan:
    def _fix_seg(seg: ClipSegment) -> Optional[ClipSegment]:
        s = max(0.0, min(match_duration - 0.5, seg.start_sec))
        e = max(s + 0.5, min(match_duration, seg.end_sec))
        if e - s < 0.4:
            return None
        if seg.role == "flashback":
            # Keep flashback crisp (1.2 ~ 3.5s) at 1.0x unmuted
            e = min(e, s + 3.5)
            return ClipSegment(
                start_sec=round(s, 2),
                end_sec=round(e, 2),
                speed=1.0,
                mute=False,
                role="flashback",
                bgm_mood="none",
                badge_text=seg.badge_text.strip() or "⏪ 几分钟前 · 经典回顾",
                focus_speaker=seg.focus_speaker.strip(),
                summary_text="",
                summary_beats=[],
                highlight_quotes=[],
                reason=seg.reason or "打脸闪回回顾",
            )
        if seg.role == "slowmo":
            # Keep slow-motion highlight crisp (1.0 ~ 3.5s source -> 2.0 ~ 7.0s output at 0.5x)
            e = min(e, s + 3.5)
            spd = max(0.45, min(0.75, seg.speed if seg.speed < 0.9 else 0.5))
            return ClipSegment(
                start_sec=round(s, 2),
                end_sec=round(e, 2),
                speed=round(spd, 2),
                mute=False,
                role="slowmo",
                bgm_mood=seg.bgm_mood if seg.bgm_mood != "fastforward" else "climax",
                badge_text=seg.badge_text.strip() or f"⚡ {spd:.1f}x 高光慢放",
                focus_speaker=seg.focus_speaker.strip(),
                summary_text="",
                summary_beats=[],
                highlight_quotes=[],
                reason=seg.reason or "高光慢动作特写",
            )
        spd = max(0.5, min(max_speedup, seg.speed))
        is_mute = seg.mute or (seg.role == "speedup" and spd >= 1.8)
        mood = "fastforward" if is_mute else seg.bgm_mood
        badge = seg.badge_text or (f"⏩ {spd:.0f}x" if is_mute else "")
        beats = (
            _clip_beats(seg.summary_beats, s, e)
            if (is_mute and fastforward_summary_mode in ("rolling", "smart"))
            else []
        )
        summary = ""
        if is_mute:
            if fastforward_summary_mode in ("rolling", "smart"):
                summary = seg.summary_text.strip() or (
                    beats[0].text if beats else _build_meeting_fastforward_summary(s, e, vision, audio)
                )
            elif fastforward_summary_mode == "minimal":
                # Keep only ultra-short explicit labels if LLM provided one; never spam auto-generated walls
                raw_sum = seg.summary_text.strip()
                summary = raw_sum[:14] if (raw_sum and len(raw_sum) <= 14) else ""

        # Clamp highlight_quotes and infer focus_speaker for 1.0x speaking segments
        quotes: List[HighlightQuote] = []
        focus_spk = seg.focus_speaker.strip()
        if not is_mute:
            for q in seg.highlight_quotes:
                qs = max(s, q.start_sec)
                qe = min(e, q.end_sec)
                if qe - qs >= 0.3 and q.text and q.text.strip():
                    raw_q = HighlightQuote(
                        start_sec=round(qs, 2),
                        end_sec=round(qe, 2),
                        speaker=q.speaker.strip() or focus_spk,
                        text=q.text.strip()[:26],
                        emphasis=q.emphasis,
                    )
                    quotes.append(_snap_highlight_quote_to_asr(raw_q, s, e, audio))
            quotes.sort(key=lambda x: x.start_sec)
            if not focus_spk:
                inferred_spk, _ = _extract_fallback_highlight_quotes(s, e, audio, max_quotes=1)
                focus_spk = inferred_spk

        return ClipSegment(
            start_sec=round(s, 2),
            end_sec=round(e, 2),
            speed=round(spd, 2),
            mute=is_mute,
            role=seg.role,
            bgm_mood=mood,
            badge_text=badge,
            focus_speaker=focus_spk,
            summary_text=summary,
            summary_beats=beats,
            highlight_quotes=quotes,
            reason=seg.reason,
        )

    if plan.hook_segment is not None:
        plan.hook_segment = _fix_seg(plan.hook_segment)

    # Separate non-chronological flashback inserts (remembering their preceding timeline timestamp anchor)
    # so chronological sorting of the main timeline does NOT displace flashbacks away from their payoff!
    valid_segs: List[ClipSegment] = []
    anchored_flashbacks: List[Tuple[float, ClipSegment]] = []
    last_main_end = 0.0
    for seg in plan.segments:
        fixed = _fix_seg(seg)
        if fixed is None:
            continue
        if fixed.role == "flashback":
            if len(anchored_flashbacks) < 2:
                anchored_flashbacks.append((last_main_end, fixed))
        else:
            valid_segs.append(fixed)
            last_main_end = fixed.end_sec

    if not valid_segs:
        valid_segs.append(
            ClipSegment(
                start_sec=0.0,
                end_sec=round(min(match_duration, 30.0), 2),
                speed=1.0,
                mute=False,
                role="normal",
                reason="保底区间",
            )
        )

    # Gently snap 1.0x speaking segment edges to complete ASR utterance boundaries
    valid_segs = _snap_segment_boundaries_to_asr(valid_segs, audio, match_duration)

    # Sort chronologically and resolve overlaps
    valid_segs.sort(key=lambda x: (x.start_sec, x.end_sec))
    non_overlap: List[ClipSegment] = []
    for seg in valid_segs:
        if not non_overlap:
            non_overlap.append(seg)
            continue
        prev = non_overlap[-1]
        if seg.start_sec < prev.end_sec:
            if seg.end_sec <= prev.end_sec:
                continue
            seg = seg.model_copy(update={"start_sec": prev.end_sec})
            if seg.end_sec - seg.start_sec < 0.4:
                continue
        non_overlap.append(seg)

    # Continuous timeline guarantee (NO jump-cuts!):
    # - full_recap: cover 0.0 -> match_duration continuously by filling every gap with muted fast-forward
    # - short_clip: cover first_seg.start_sec -> last_seg.end_sec continuously (no internal jump-cuts)
    continuous: List[ClipSegment] = []
    cursor = 0.0 if plan.clip_type == "full_recap" else non_overlap[0].start_sec

    for seg in non_overlap:
        gap = seg.start_sec - cursor
        if gap >= 0.8:
            spd = _auto_fastforward_speed(gap, max_speedup=max_speedup)
            summary = (
                _build_meeting_fastforward_summary(cursor, seg.start_sec, vision, audio)
                if fastforward_summary_mode == "rolling"
                else ""
            )
            continuous.append(
                ClipSegment(
                    start_sec=round(cursor, 2),
                    end_sec=round(seg.start_sec, 2),
                    speed=spd,
                    mute=True,
                    role="speedup",
                    bgm_mood="fastforward",
                    badge_text=f"⏩ {spd:.0f}x",
                    summary_text=summary,
                    reason="非重点过渡（极限高倍速快进，保持画面连续）",
                )
            )
        elif gap > 0.0:
            seg = seg.model_copy(update={"start_sec": round(cursor, 2)})
        continuous.append(seg)
        cursor = seg.end_sec

    if plan.clip_type == "full_recap" and (match_duration - cursor) >= 0.8:
        tail_gap = match_duration - cursor
        spd = _auto_fastforward_speed(tail_gap, max_speedup=max_speedup)
        summary = (
            _build_meeting_fastforward_summary(cursor, match_duration, vision, audio)
            if fastforward_summary_mode == "rolling"
            else ""
        )
        continuous.append(
            ClipSegment(
                start_sec=round(cursor, 2),
                end_sec=round(match_duration, 2),
                speed=spd,
                mute=True,
                role="speedup",
                bgm_mood="fastforward",
                badge_text=f"⏩ {spd:.0f}x",
                summary_text=summary,
                reason="结尾过渡（极限高倍速快进）",
            )
        )

    if plan.clip_type == "full_recap":
        protected = _extract_protected_kill_windows(
            vision, match_duration, pre_pad=kill_pre_pad_sec, post_pad=kill_post_pad_sec
        )
        if protected:
            continuous = _apply_protected_normal_windows(continuous, protected)

    continuous = _merge_adjacent_muted_speedups(continuous)

    # Re-insert flashback segments right after their payoff anchor timestamp
    if anchored_flashbacks:
        for anchor_ts, fb_seg in anchored_flashbacks:
            insert_idx = len(continuous)
            for idx_c, cseg in enumerate(continuous):
                if cseg.end_sec >= anchor_ts - 0.5:
                    insert_idx = idx_c + 1
                    break
            continuous.insert(insert_idx, fb_seg)

    plan.segments = continuous

    # --- Restrained SFX engine (NO fast-forward whoosh spam, NO story SFX inside muted speedups) ---
    def _is_in_muted_speedup(ts: float) -> bool:
        for seg in continuous:
            if seg.start_sec <= ts <= seg.end_sec:
                return seg.mute
        return False

    raw_sfx: List[SfxCue] = []
    for c in plan.sfx_cues:
        if not (0.0 <= c.timestamp_sec <= match_duration):
            continue
        snapped_c = _snap_sfx_to_asr_end(c, audio, match_duration)
        if snapped_c.sfx_type == "whoosh" or not _is_in_muted_speedup(snapped_c.timestamp_sec):
            raw_sfx.append(snapped_c)
    # Rule 1: Only add auto 'whoosh' if explicitly enabled (disabled by default to avoid noisy spam)
    if enable_auto_whoosh:
        for idx_s, seg in enumerate(continuous):
            if seg.mute and (idx_s == 0 or not continuous[idx_s - 1].mute):
                raw_sfx.append(
                    SfxCue(
                        timestamp_sec=seg.start_sec,
                        sfx_type="whoosh",
                        source="rule",
                        reason="进入消音快进转场",
                    )
                )
    # Rule 2: Auto 'boom' on verified mid-meeting red-X deaths (only when played at normal speed)
    if vision is not None:
        for ev in vision.events:
            if (
                ev.event_type == "mid_meeting_death"
                and 0.0 <= ev.timestamp_sec <= match_duration
                and not _is_in_muted_speedup(ev.timestamp_sec)
            ):
                raw_sfx.append(
                    SfxCue(
                        timestamp_sec=ev.timestamp_sec,
                        sfx_type="boom",
                        source="rule",
                        reason="会议中途红叉暴毙",
                    )
                )

    raw_sfx.sort(key=lambda c: (c.timestamp_sec, 0 if c.source == "ai" else 1))
    filtered_sfx: List[SfxCue] = []
    last_ai_ts = -999.0
    last_whoosh_ts = -999.0
    type_counts: Dict[str, int] = {}
    sfx_cap = max_sfx_count if plan.clip_type == "full_recap" else min(3, max_sfx_count)
    for cue in raw_sfx:
        if len(filtered_sfx) >= sfx_cap:
            break
        # Spec redline: max 3 occurrences of the same SFX type per clip
        if type_counts.get(cue.sfx_type, 0) >= 3:
            continue
        if cue.sfx_type == "whoosh":
            if cue.timestamp_sec - last_whoosh_ts >= 12.0:
                filtered_sfx.append(cue)
                last_whoosh_ts = cue.timestamp_sec
                type_counts[cue.sfx_type] = type_counts.get(cue.sfx_type, 0) + 1
        else:
            if cue.timestamp_sec - last_ai_ts >= max(4.0, sfx_cooldown_sec):
                filtered_sfx.append(cue)
                last_ai_ts = cue.timestamp_sec
                type_counts[cue.sfx_type] = type_counts.get(cue.sfx_type, 0) + 1
    plan.sfx_cues = filtered_sfx

    # Clamp punchline callouts, B&W crash/freeze windows, and dynamic zoom windows
    plan.callouts = [
        PunchlineCallout(
            start_sec=round(max(0.0, min(match_duration - 0.5, c.start_sec)), 2),
            duration_sec=round(max(1.2, min(5.0, c.duration_sec)), 2),
            text=c.text.strip()[:30],
            style=c.style,
        )
        for c in plan.callouts
        if c.text and c.text.strip() and 0.0 <= c.start_sec <= match_duration
    ]
    plan.bw_windows = [
        BwEffectWindow(
            start_sec=round(max(0.0, min(match_duration - 0.3, w.start_sec)), 2),
            end_sec=round(max(w.start_sec + 0.4, min(match_duration, w.end_sec)), 2),
            freeze_sec=round(max(0.0, min(1.5, w.freeze_sec)), 2),
            vignette=bool(w.vignette),
            reason=w.reason,
        )
        for w in plan.bw_windows[:2]
        if w.end_sec > w.start_sec and 0.0 <= w.start_sec <= match_duration
    ]
    plan.zoom_windows = [
        ZoomEffectWindow(
            start_sec=round(max(0.0, min(match_duration - 0.4, z.start_sec)), 2),
            end_sec=round(max(z.start_sec + 0.6, min(match_duration, z.end_sec)), 2),
            scale=round(max(1.06, min(1.25, z.scale)), 3),
            mode=z.mode,
            reason=z.reason,
        )
        for z in plan.zoom_windows[:4]
        if z.end_sec > z.start_sec and 0.0 <= z.start_sec <= match_duration
    ]

    est = sum((s.end_sec - s.start_sec) / s.speed for s in continuous)
    est += sum(w.freeze_sec for w in plan.bw_windows if w.freeze_sec > 0.05)
    if plan.hook_segment:
        est += (plan.hook_segment.end_sec - plan.hook_segment.start_sec) / plan.hook_segment.speed
    plan.estimated_duration_sec = round(est, 2)
    return plan


def _fallback_edl(match: MatchSegment, story: StoryGraph, settings: AppSettings) -> MatchEDL:
    dur = match.duration_sec
    recap_segs: List[ClipSegment] = [
        ClipSegment(start_sec=0.0, end_sec=min(dur, 6.0), speed=1.0, role="normal", reason="开局身份展示")
    ]
    for h in story.highlights:
        for rng, role in ((h.setup_range, "speedup"), (h.conflict_range, "normal"), (h.payoff_range, "payoff")):
            if len(rng) == 2 and rng[1] > rng[0] + 0.6:
                spd = settings.render.speedup_factor if role == "speedup" else 1.0
                badge = f"⚡ {spd:.1f}x 伏笔铺垫" if spd > 1.0 else ""
                recap_segs.append(
                    ClipSegment(
                        start_sec=rng[0],
                        end_sec=rng[1],
                        speed=spd,
                        role=role,  # type: ignore[arg-type]
                        badge_text=badge,
                        reason=h.title,
                    )
                )

    hook_title = (story.one_line_hook or "").strip()
    if not hook_title:
        hook_title = f"【AU高能】{vision.map_name or '太空狼人杀'}神仙打架名场面"
    elif not hook_title.startswith("【"):
        hook_title = f"【AU整活】{hook_title}"

    full_recap = _clamp_clip_plan(
        ClipPlan(
            clip_id="full_recap",
            clip_type="full_recap",
            title=hook_title,
            segments=recap_segs,
        ),
        dur,
    )

    short_clips: List[ClipPlan] = []
    for idx, h in enumerate(story.highlights[: settings.render.max_short_clips_per_match], start=1):
        hook_src = h.payoff_range if len(h.payoff_range) == 2 else h.conflict_range
        hook_seg = None
        if len(hook_src) == 2 and hook_src[1] > hook_src[0] + 1.0:
            hook_seg = ClipSegment(
                start_sec=hook_src[0],
                end_sec=min(hook_src[1], hook_src[0] + 3.2),
                speed=1.0,
                role="hook",
                badge_text="🔥 高能预警",
                reason="3秒高能前置 Hook",
            )
        segs: List[ClipSegment] = []
        for rng, role in ((h.setup_range, "normal"), (h.conflict_range, "normal"), (h.payoff_range, "payoff")):
            if len(rng) == 2 and rng[1] > rng[0] + 0.5:
                segs.append(
                    ClipSegment(start_sec=rng[0], end_sec=rng[1], speed=1.0, role=role, reason=h.title)  # type: ignore[arg-type]
                )
        short_clips.append(
            _clamp_clip_plan(
                ClipPlan(
                    clip_id=f"short_{idx:02d}",
                    clip_type="short_clip",
                    title=h.title,
                    hook_segment=hook_seg,
                    segments=segs,
                ),
                dur,
            )
        )

    return MatchEDL(match_id=match.match_id, full_recap=full_recap, short_clips=short_clips)


def _sanitize_raw_story(raw: object, match_id: str) -> Dict[str, object]:
    """Sanitize LLM StoryGraph JSON against nulls, out-of-range ratings, or minor schema drift."""
    d: Dict[str, object] = dict(raw) if isinstance(raw, dict) else {}
    d["match_id"] = match_id
    for k, default in (
        ("pov_role", "未知职业"),
        ("pov_faction", "未知阵营"),
        ("map_name", "未知地图"),
        ("one_line_hook", ""),
        ("narrative_summary", ""),
    ):
        if d.get(k) is None:
            d[k] = default
    try:
        d["match_rating"] = max(1, min(10, int(d.get("match_rating") or 7)))
    except (TypeError, ValueError):
        d["match_rating"] = 7
    for lk in ("key_deceptions_and_twists", "house_rule_violations"):
        val = d.get(lk)
        d[lk] = [str(x) for x in val if x is not None] if isinstance(val, list) else []
    clean_hl = []
    for idx, h in enumerate(d.get("highlights") or [], start=1):
        if not isinstance(h, dict):
            continue
        hd = dict(h)
        hd["highlight_id"] = str(hd.get("highlight_id") or f"H{idx}")
        hd["title"] = str(hd.get("title") or f"高光 #{idx}")
        hd["archetype"] = str(hd.get("archetype") or "高光")
        hd["summary"] = str(hd.get("summary") or "")
        try:
            hd["score"] = max(1, min(10, int(hd.get("score") or 8)))
        except (TypeError, ValueError):
            hd["score"] = 8
        for rk in ("setup_range", "conflict_range", "payoff_range"):
            rv = hd.get(rk)
            hd[rk] = [float(x) for x in rv[:2]] if isinstance(rv, list) and len(rv) >= 2 else []
        inv = hd.get("involved_players")
        hd["involved_players"] = [str(x) for x in inv if x is not None] if isinstance(inv, list) else []
        clean_hl.append(hd)
    d["highlights"] = clean_hl
    return d


def _sanitize_raw_edl(raw: object, match_id: str) -> Dict[str, object]:
    """Sanitize LLM MatchEDL JSON against nulls, out-of-enum literals (e.g. emphasis='flag'), or minor drift."""
    valid_roles = {"hook", "normal", "speedup", "payoff", "flashback", "slowmo"}
    valid_moods = {"none", "fastforward", "suspense", "comedy", "climax"}
    mood_aliases = {"tension": "suspense", "resolution": "comedy", "funny": "comedy", "warm": "comedy"}
    valid_emph = {"normal", "punchline", "accuse", "reveal"}
    emph_aliases = {"flag": "punchline", "funny": "punchline", "comedy": "punchline", "danger": "accuse", "blame": "accuse", "twist": "reveal", "slap": "reveal"}
    valid_sfx = {"whoosh", "ding", "slap", "clown", "boom"}
    valid_styles = {"flag", "clown", "twist", "roast", "info_gap"}
    valid_zoom_modes = {"smooth_in", "punch"}

    def _clean_seg(seg: object, default_role: str = "normal") -> Optional[Dict[str, object]]:
        if not isinstance(seg, dict):
            return None
        try:
            s = float(seg.get("start_sec", 0.0))
            e = float(seg.get("end_sec", s + 1.0))
        except (TypeError, ValueError):
            return None
        role = str(seg.get("role") or default_role).strip().lower()
        if role not in valid_roles:
            role = default_role
        mood = str(seg.get("bgm_mood") or "suspense").strip().lower()
        mood = mood_aliases.get(mood, mood)
        if mood not in valid_moods:
            mood = "suspense"
        try:
            spd = float(seg.get("speed") if seg.get("speed") is not None else 1.0)
        except (TypeError, ValueError):
            spd = 1.0

        clean_beats = []
        for b in seg.get("summary_beats") or []:
            if isinstance(b, dict) and b.get("text"):
                try:
                    clean_beats.append(
                        {
                            "start_sec": float(b.get("start_sec", s)),
                            "end_sec": float(b.get("end_sec", e)),
                            "speaker": str(b.get("speaker") or ""),
                            "text": str(b.get("text") or ""),
                        }
                    )
                except (TypeError, ValueError):
                    continue

        clean_quotes = []
        for q in seg.get("highlight_quotes") or []:
            if isinstance(q, dict) and q.get("text"):
                em = str(q.get("emphasis") or "normal").strip().lower()
                em = emph_aliases.get(em, em)
                if em not in valid_emph:
                    em = "normal"
                try:
                    clean_quotes.append(
                        {
                            "start_sec": float(q.get("start_sec", s)),
                            "end_sec": float(q.get("end_sec", e)),
                            "speaker": str(q.get("speaker") or ""),
                            "text": str(q.get("text") or ""),
                            "emphasis": em,
                        }
                    )
                except (TypeError, ValueError):
                    continue

        return {
            "start_sec": s,
            "end_sec": e,
            "speed": spd,
            "mute": bool(seg.get("mute", False)),
            "role": role,
            "bgm_mood": mood,
            "badge_text": str(seg.get("badge_text") or ""),
            "focus_speaker": str(seg.get("focus_speaker") or ""),
            "summary_text": str(seg.get("summary_text") or ""),
            "summary_beats": clean_beats,
            "highlight_quotes": clean_quotes,
            "reason": str(seg.get("reason") or ""),
        }

    def _clean_plan(p: object, clip_type: str, default_id: str) -> Dict[str, object]:
        pd: Dict[str, object] = dict(p) if isinstance(p, dict) else {}
        segs = []
        for sg in pd.get("segments") or []:
            cs = _clean_seg(sg)
            if cs is not None:
                segs.append(cs)
        hook = _clean_seg(pd.get("hook_segment"), default_role="hook") if pd.get("hook_segment") else None
        sfx = []
        for c in pd.get("sfx_cues") or []:
            if not isinstance(c, dict):
                continue
            st = str(c.get("sfx_type") or "").strip().lower()
            if st not in valid_sfx:
                continue
            src = str(c.get("source") or "ai").strip().lower()
            if src not in ("ai", "rule"):
                src = "ai"
            try:
                sfx.append(
                    {
                        "timestamp_sec": float(c.get("timestamp_sec", 0.0)),
                        "sfx_type": st,
                        "source": src,
                        "anchor_text": str(c.get("anchor_text") or ""),
                        "reason": str(c.get("reason") or ""),
                    }
                )
            except (TypeError, ValueError):
                continue
        callouts = []
        for co in pd.get("callouts") or []:
            if not isinstance(co, dict) or not co.get("text"):
                continue
            st = str(co.get("style") or "roast").strip().lower()
            if st not in valid_styles:
                st = "roast"
            try:
                callouts.append(
                    {
                        "start_sec": float(co.get("start_sec", 0.0)),
                        "duration_sec": float(co.get("duration_sec") or 2.5),
                        "text": str(co.get("text") or ""),
                        "style": st,
                    }
                )
            except (TypeError, ValueError):
                continue
        bw = []
        for w in pd.get("bw_windows") or []:
            if not isinstance(w, dict):
                continue
            try:
                bw.append(
                    {
                        "start_sec": float(w.get("start_sec", 0.0)),
                        "end_sec": float(w.get("end_sec", 0.0)),
                        "freeze_sec": float(w.get("freeze_sec") or 0.0),
                        "vignette": bool(w.get("vignette", True)),
                        "reason": str(w.get("reason") or ""),
                    }
                )
            except (TypeError, ValueError):
                continue
        zooms = []
        for z in pd.get("zoom_windows") or []:
            if not isinstance(z, dict):
                continue
            zm = str(z.get("mode") or "smooth_in").strip().lower()
            if zm not in valid_zoom_modes:
                zm = "smooth_in"
            try:
                zooms.append(
                    {
                        "start_sec": float(z.get("start_sec", 0.0)),
                        "end_sec": float(z.get("end_sec", 0.0)),
                        "scale": float(z.get("scale") or 1.15),
                        "mode": zm,
                        "reason": str(z.get("reason") or ""),
                    }
                )
            except (TypeError, ValueError):
                continue
        return {
            "clip_id": str(pd.get("clip_id") or default_id),
            "clip_type": clip_type,
            "title": str(pd.get("title") or default_id),
            "hook_segment": hook,
            "segments": segs,
            "sfx_cues": sfx,
            "callouts": callouts,
            "bw_windows": bw,
            "zoom_windows": zooms,
            "editing_style": str(pd.get("editing_style") or "auto"),
            "estimated_duration_sec": float(pd.get("estimated_duration_sec") or 0.0),
        }

    d: Dict[str, object] = dict(raw) if isinstance(raw, dict) else {}
    full_recap = _clean_plan(d.get("full_recap"), "full_recap", f"{match_id}_full_recap")
    shorts = [
        _clean_plan(sc, "short_clip", f"{match_id}_short_{i:02d}")
        for i, sc in enumerate(d.get("short_clips") or [], start=1)
        if isinstance(sc, dict)
    ]
    return {"match_id": match_id, "full_recap": full_recap, "short_clips": shorts}


def run_stage3_director(
    match: MatchSegment,
    vision: MatchVisionResult,
    audio: MatchAudioResult,
    cache: CacheManager,
    settings: AppSettings,
    crew: CrewProfile,
    force: bool = False,
    progress_cb: ProgressCallback = None,
    editing_style_override: Optional[str] = None,
) -> Tuple[StoryGraph, MatchEDL]:
    """Stage 3: Two-stage decoupled LLM reasoning (Stage A StoryGraph + Stage B Dual-Mode EDL)."""
    story_cache = f"{match.match_id}/story_graph.json"
    edl_cache = f"{match.match_id}/edl.json"

    if force:
        for rel in (story_cache, edl_cache, f"{match.match_id}/render_result.json"):
            p = cache.root / rel
            if p.exists():
                try:
                    p.unlink()
                except OSError:
                    pass

    c_story = None if force else cache.load_model(story_cache, StoryGraph)
    c_edl = None if force else cache.load_model(edl_cache, MatchEDL)
    if c_story is not None and c_edl is not None:
        if progress_cb:
            progress_cb(f"[{match.match_id}] 已命中 Stage 3 编导缓存", 1.0)
        return c_story, c_edl

    pov_name, resolved_pov_role, resolved_pov_faction = _resolve_pov_identity(vision, crew)
    if pov_name and not vision.pov_player:
        vision.pov_player = pov_name
    if resolved_pov_role not in ("", "未知", "未知职业") and vision.pov_role in ("", "未知", "未知职业"):
        vision.pov_role = resolved_pov_role
    if resolved_pov_faction not in ("", "未知", "未知阵营") and vision.pov_faction in ("", "未知", "未知阵营"):
        vision.pov_faction = resolved_pov_faction

    timeline_log = build_unified_timeline_log(match, vision, audio, crew=crew)
    cache.save_text(f"{match.match_id}/timeline_log.md", timeline_log)

    llm = MultiRoleLLMClient(settings)
    loader = SkillLoader(settings, crew)

    # --- Stage A: Fact & Logic Analysis (individually resumable) ---
    if c_story is not None:
        story = c_story
        if progress_cb:
            progress_cb(f"[{match.match_id}] 已命中 Stage 3A 剧情缓存，从 Stage 3B 断点续跑...", 0.55)
    else:
        if progress_cb:
            progress_cb(f"[{match.match_id}] Stage 3A：正在分析对局谎言、信息差与因果链...", 0.25)

        if llm.is_configured("analyst"):
            transcript_plain = "\n".join(u.text for u in audio.utterances)
            if vision.end_summary and vision.end_summary.players:
                summary_roles_txt = " ".join(
                    f"{p.role} {p.modifier}" for p in vision.end_summary.players
                )
                transcript_plain = f"{summary_roles_txt}\n{transcript_plain}"
            sys_a = loader.assemble_analyst_system_prompt(
                vision.pov_role, transcript_plain, map_name=vision.map_name
            )
            user_a = (
                f"请阅读以下单局融合日志，产出《对局剧情与逻辑图谱》。\n"
                f"所有时间戳必须是相对于本局开头的秒数（0.0 ~ {match.duration_sec:.2f}）。\n\n"
                f"严格按以下 JSON Schema 返回：\n"
                f"{json.dumps(StoryGraph.model_json_schema(), ensure_ascii=False)}\n\n"
                f"=== 单局融合日志 ===\n{timeline_log}"
            )
            raw_story = llm.chat_json("analyst", sys_a, user_a)
            story = StoryGraph.model_validate(_sanitize_raw_story(raw_story, match.match_id))
        else:
            story = _fallback_story_graph(match, vision, audio)

        cache.save_model(story_cache, story)
        cache.save_text(f"{match.match_id}/story_graph.md", render_story_graph_markdown(story))

    # --- Stage B: Dual-Mode Clip Director ---
    requested_style = (editing_style_override or settings.render.editing_style or "auto").strip().lower()
    active_style = resolve_editing_style(requested_style, vision=vision, story=story)
    style_name = str(EDITING_STYLE_PRESETS.get(active_style, {}).get("name", active_style))
    if progress_cb:
        progress_cb(f"[{match.match_id}] Stage 3B：正在按【{style_name}】生成剪辑方案 EDL...", 0.65)

    if llm.is_configured("director"):
        style_block = build_style_director_prompt(active_style, vision=vision)
        sys_b = loader.assemble_director_system_prompt(style_prompt_block=style_block)
        preset_target = EDITING_STYLE_PRESETS.get(active_style, {}).get("target_sec")
        if isinstance(preset_target, list) and len(preset_target) == 2:
            min_full, max_full = int(preset_target[0]), int(preset_target[1])
        else:
            min_full, max_full = settings.render.full_recap_target_sec
        min_short, max_short = settings.render.short_clip_target_sec
        user_b = (
            f"请根据以下《对局剧情与逻辑图谱》和融合日志，按【{style_name}（`{active_style}`）】输出本局的双形态剪辑决策表（EDL）：\n"
            f"1. `full_recap`：整局浓缩版（目标 {min_full}~{max_full} 秒），主时间轴连续不跳剪（允许在打脸反转处插入 1~2 处 `role: \"flashback\"` 闪回片段，以及 1~2 处 `role: \"slowmo\"` 高光慢放）！\n"
            f"   - **让观众听清会议逻辑**：关键淘汰/反转轮尽量完整保留原声；核心人物（报告人、真凶、焦点对线、归票位）保留 **15~35 秒** 完整 1.0x 原声；普通水麦留 **3~6 秒** 结论句，其余水麦/跑图用 **10x~16x 快进** 并写 10~20 字精炼 `summary_text`；\n"
            f"   - 日志中的 `pov_kill`（主视角刀人）、`witness_kill`（目击刀人）及末尾 `match_end_summary`（结算页）必须 1.0x 原声完整放出；\n"
            f"   - 合理规划 `zoom_windows`（2~4 处关键推进变焦）、`bw_windows`（1~2 处，高潮社死可配 `freeze_sec: 0.9` 戏剧定格）、`callouts`（上帝视角风格善用 `style: \"info_gap\"` 批注）；\n"
            f"   - 每个 1.0x 发言段填入 `focus_speaker`，仅在真正炸裂的 1~2 句填入 `highlight_quotes`（≤14字，尽量保留原话关键词以便精确对齐 ASR 时间戳）；\n"
            f"   - BGM 按大阶段连贯铺曲（会议内不要频繁切歌）；音效全片严控 3~6 个，台词类音效（ding/slap/clown）务必填 `anchor_text` 关键词，严禁在快进段打音效。\n"
            f"2. `short_clips`：1~{settings.render.max_short_clips_per_match} 个独立高能短切片（每个目标 {min_short}~{max_short} 秒），"
            f"每个短切片必须包含 2.5~4 秒的 `hook_segment` 高能前置。\n"
            f"3. **B 站爆款切片命名要求（直接用于导出文件名）**：\n"
            f"   - `full_recap.title`（18~34 字）：必须采用 B 站高点击 AU 切片标题风格（带【AU整活】/【AmongUs】/【AU名场面】/【AU高能】等标签，突出养猪/走火/聊爆/违宪/反转等核心节目效果，严禁写「整局浓缩：match_01」等流水账）；\n"
            f"   - 每个 `short_clips[i].title`（14~28 字）：单点暴击、有趣吸睛、带情绪反差与悬念。\n"
            f"所有时间戳范围必须在 [0.0, {match.duration_sec:.2f}] 内。\n\n"
            f"严格按以下 JSON Schema 返回：\n"
            f"{json.dumps(MatchEDL.model_json_schema(), ensure_ascii=False)}\n\n"
            f"=== Stage A 剧情图谱 ===\n{story.model_dump_json(indent=2)}\n\n"
            f"=== 单局融合日志 ===\n{timeline_log}"
        )
        try:
            raw_edl = llm.chat_json("director", sys_b, user_b)
        except ValueError:
            # Retry once if the model returned slightly malformed JSON
            raw_edl = llm.chat_json("director", sys_b, user_b, temperature=0.2)
        edl = MatchEDL.model_validate(_sanitize_raw_edl(raw_edl, match.match_id))
        edl.full_recap.editing_style = active_style
        for sc in edl.short_clips:
            sc.editing_style = active_style
        rc = settings.render
        edl.full_recap = _clamp_clip_plan(
            edl.full_recap,
            match.duration_sec,
            vision,
            audio,
            rc.sfx_cooldown_sec,
            kill_pre_pad_sec=settings.vision.kill_pre_pad_sec,
            kill_post_pad_sec=settings.vision.kill_post_pad_sec,
            max_speedup=rc.max_speedup_factor,
            enable_auto_whoosh=rc.enable_auto_fastforward_whoosh,
            max_sfx_count=rc.max_sfx_per_full_recap,
            fastforward_summary_mode=rc.fastforward_summary_mode,
        )
        if rc.fastforward_summary_mode in ("rolling", "smart"):
            edl.full_recap = _ensure_dense_fastforward_summaries(
                edl.full_recap, vision, audio, llm, settings
            )
        clamped_shorts: List[ClipPlan] = []
        for sc in edl.short_clips[: rc.max_short_clips_per_match]:
            c_sc = _clamp_clip_plan(
                sc,
                match.duration_sec,
                vision,
                audio,
                rc.sfx_cooldown_sec,
                kill_pre_pad_sec=settings.vision.kill_pre_pad_sec,
                kill_post_pad_sec=settings.vision.kill_post_pad_sec,
                max_speedup=rc.max_speedup_factor,
                enable_auto_whoosh=rc.enable_auto_fastforward_whoosh,
                max_sfx_count=min(3, rc.max_sfx_per_full_recap),
                fastforward_summary_mode=rc.fastforward_summary_mode,
            )
            if rc.fastforward_summary_mode in ("rolling", "smart"):
                c_sc = _ensure_dense_fastforward_summaries(c_sc, vision, audio, llm, settings)
            clamped_shorts.append(c_sc)
        edl.short_clips = clamped_shorts
    else:
        edl = _fallback_edl(match, story, settings)
        rc = settings.render
        edl.full_recap = _clamp_clip_plan(
            edl.full_recap,
            match.duration_sec,
            vision,
            audio,
            rc.sfx_cooldown_sec,
            kill_pre_pad_sec=settings.vision.kill_pre_pad_sec,
            kill_post_pad_sec=settings.vision.kill_post_pad_sec,
            max_speedup=rc.max_speedup_factor,
            enable_auto_whoosh=rc.enable_auto_fastforward_whoosh,
            max_sfx_count=rc.max_sfx_per_full_recap,
            fastforward_summary_mode=rc.fastforward_summary_mode,
        )
        if rc.fastforward_summary_mode in ("rolling", "smart"):
            edl.full_recap = _ensure_dense_fastforward_summaries(
                edl.full_recap, vision, audio, None, settings
            )

    cache.save_model(edl_cache, edl)
    if progress_cb:
        progress_cb(
            f"[{match.match_id}] Stage 3 完成：1 个整局浓缩 + {len(edl.short_clips)} 个高能短切片方案",
            1.0,
        )
    return story, edl
