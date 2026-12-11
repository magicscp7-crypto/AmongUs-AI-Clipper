from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Optional, Tuple

import cv2
import numpy as np

from src.core.cache import CacheManager
from src.core.config import AppSettings
from src.core.media import resolve_ffmpeg_bin, save_image_unicode
from src.core.models import (
    EndSummaryPlayer,
    MatchEndSummary,
    MatchSegment,
    MatchVisionResult,
    MeetingPlayerSlot,
    MeetingWindow,
    VisionEvent,
)
from src.llm.client import MultiRoleLLMClient

ProgressCallback = Optional[Callable[[str, float], None]]


def _iter_match_frames_ffmpeg(
    video_path: str | Path,
    start_sec: float,
    duration_sec: float,
    scan_fps: float,
    settings: AppSettings,
    width: int = 640,
    height: int = 360,
) -> Iterator[Tuple[float, np.ndarray]]:
    """Stream match frames sequentially via FFmpeg pipe (20x faster than OpenCV random seeking)."""
    ffmpeg = resolve_ffmpeg_bin(settings)
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{start_sec:.3f}",
        "-t",
        f"{max(0.5, duration_sec):.3f}",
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


def _crop_roi(frame: np.ndarray, roi: List[float]) -> np.ndarray:
    h, w = frame.shape[:2]
    x1 = max(0, min(w - 1, int(roi[0] * w)))
    y1 = max(0, min(h - 1, int(roi[1] * h)))
    x2 = max(x1 + 1, min(w, int(roi[2] * w)))
    y2 = max(y1 + 1, min(h, int(roi[3] * h)))
    return frame[y1:y2, x1:x2]


def _red_alert_ratio(roi_bgr: np.ndarray) -> float:
    b, g, r = cv2.split(roi_bgr)
    red_mask = (r.astype(np.int16) - np.maximum(g, b).astype(np.int16)) > 55
    return float(np.mean(red_mask))


def _is_meeting_tablet_frame(frame: np.ndarray, meeting_roi: List[float]) -> bool:
    """Detect AU meeting tablet via its steel-blue metallic outer bezel (immune to Chat Overlay).

    Calibrated on real 1080p TheOtherUs-Edited footage:
    - Left bezel (x: 6%~10.5%, y: 16%~84%) and bottom bezel (x: 15%~85%, y: 89.5%~93.5%)
      have consistent steel-blue hue (H in [88, 116]), medium-low saturation (S in [28, 95]),
      and medium value (V in [55, 165]) with high pixel coverage.
    """
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    h, w = hsv.shape[:2]

    left_bezel = hsv[int(h * 0.16) : int(h * 0.84), int(w * 0.06) : int(w * 0.105)]
    bot_bezel = hsv[int(h * 0.895) : int(h * 0.935), int(w * 0.15) : int(w * 0.85)]

    def _is_steel_blue_bezel(patch: np.ndarray) -> bool:
        mask = (
            (patch[:, :, 0] >= 86)
            & (patch[:, :, 0] <= 118)
            & (patch[:, :, 1] >= 22)
            & (patch[:, :, 1] <= 105)
            & (patch[:, :, 2] >= 48)
            & (patch[:, :, 2] <= 175)
        )
        return float(np.mean(mask)) > 0.55

    return _is_steel_blue_bezel(left_bezel) and _is_steel_blue_bezel(bot_bezel)


def _is_chat_overlay_open(frame: np.ndarray) -> bool:
    """Detect whether the in-game chat box is open over the meeting grid (works both alive & dead)."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    h, w = hsv.shape[:2]
    # 1. Top-right chat button turns bright neon green when chat is open (x: 81%~87%, y: 2%~9%)
    chat_btn = hsv[int(h * 0.02) : int(h * 0.095), int(w * 0.81) : int(w * 0.87)]
    green_btn = float(
        np.mean((chat_btn[:, :, 0] >= 40) & (chat_btn[:, :, 0] <= 85) & (chat_btn[:, :, 1] > 120) & (chat_btn[:, :, 2] > 120))
    )
    if green_btn > 0.12:
        return True
    # 2. Fallback: wide white chat bubble area in center-top (x: 26%~74%, y: 12%~66%)
    center_chat = hsv[int(h * 0.12) : int(h * 0.66), int(w * 0.26) : int(w * 0.74)]
    white_bubbles = float(np.mean((center_chat[:, :, 1] < 18) & (center_chat[:, :, 2] > 235)))
    return white_bubbles > 0.42


def _is_meeting_death_splash_frame(frame: np.ndarray) -> bool:
    """Detect the meeting-opening '死亡' splash screen (shows reporter + round's dead body cards before 3x5 grid).

    On the full 3x5 meeting discussion grid, upper-left (col 0, rows 0-1) and upper-right (col 2, rows 0-1)
    are filled with bright light-gray/white player nameplates. On the opening '死亡' splash screen (and fade-in),
    those regions are uniform dark slate-gray background with virtually no bright nameplate pixels.
    """
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    h, w = hsv.shape[:2]
    upper_left = hsv[int(h * 0.24) : int(h * 0.42), int(w * 0.13) : int(w * 0.34)]
    upper_right = hsv[int(h * 0.24) : int(h * 0.42), int(w * 0.66) : int(w * 0.87)]

    def _bright_card_ratio(patch: np.ndarray) -> float:
        return float(np.mean((patch[:, :, 1] < 45) & (patch[:, :, 2] > 155)))

    return _bright_card_ratio(upper_left) < 0.12 and _bright_card_ratio(upper_right) < 0.12


def _inspect_meeting_death_splash_with_vlm(
    llm: MultiRoleLLMClient, frame_path: Path
) -> Tuple[Optional[str], List[str]]:
    """Extract the reporter (bottom-left) and newly dead players (center red-X cards) from the opening '死亡' splash."""
    prompt = (
        "这是《Among Us》（TheOtherUs-Edited）刚进入会议时的「开场死者播报」画面（不是会议中途暴毙！）。\n"
        "- 画面中央「死亡」下方打红叉的名片，是上一轮行动期新倒地的尸体（死者）。\n"
        "- 画面左下角带喇叭图标的名片，是本轮会议的报告人。\n"
        "请准确提取报告人和本轮新增死者名单，严格返回 JSON：\n"
        '{"reporter": "报告人玩家ID（没有则空字符串）", "newly_dead": ["死者1玩家ID", "死者2玩家ID"]}'
    )
    try:
        data = llm.vision_json(frame_path, prompt)
        rep = str(data.get("reporter") or "").strip() or None
        dead = [str(x).strip() for x in (data.get("newly_dead") or []) if str(x).strip()]
        return rep, dead
    except Exception:
        return None, []


def _is_end_summary_frame(frame: np.ndarray, luma_thresh: float) -> bool:
    """Detect TheOtherUs-Edited end-of-match '游戏总结 / 胜利 / 失败' summary screen."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    h, w = hsv.shape[:2]
    v = hsv[:, :, 2]
    s = hsv[:, :, 1]

    top_v = float(np.mean(v[: int(h * 0.10), : int(w * 0.80)]))
    if top_v > max(18.0, luma_thresh * 0.85):
        return False

    dark_bg = float(np.mean(v < 30))
    if not (0.35 <= dark_bg <= 0.91):
        return False

    # Upper-center colored Victory/Defeat banner + lower-center characters
    s_top = s[int(h * 0.08) : int(h * 0.40), int(w * 0.18) : int(w * 0.82)]
    v_top = v[int(h * 0.08) : int(h * 0.40), int(w * 0.18) : int(w * 0.82)]
    sat_top = float(np.mean((s_top > 100) & (v_top > 90)))

    # Bottom-left '退出' & bottom-right '再次游玩' buttons OR far-left player roster table text
    # (Opening role screens & SHHHH! are pure black in far-left x: 5%~22%)
    bl_v = float(np.mean(v[int(h * 0.72) : int(h * 0.96), int(w * 0.04) : int(w * 0.20)]))
    br_v = float(np.mean(v[int(h * 0.72) : int(h * 0.96), int(w * 0.80) : int(w * 0.96)]))
    far_left_table = v[int(h * 0.10) : int(h * 0.55), int(w * 0.05) : int(w * 0.22)]
    left_text_ratio = float(np.mean(far_left_table > 125))

    return sat_top >= 0.038 and ((bl_v > 20.0 and br_v > 20.0) or left_text_ratio >= 0.015)


def _inspect_end_summary_with_vlm(
    llm: MultiRoleLLMClient, frame_path: Path
) -> Optional[MatchEndSummary]:
    """Read the complete god-mode ground truth from the end-of-match '游戏总结' screen."""
    prompt = (
        "这是《Among Us》（TheOtherUs-Edited 中文版）对局结束时的「游戏总结」结算画面。\n"
        "画面中央显示最终胜负（胜利/失败及原因），左上角列表印着每一位玩家的真实职业、附加词条以及最终命运。\n"
        "常见官方死因标签参考：存活 / 被驱逐 / 断开连接 / 被击杀于 XXX / 被猜测于 XXX / 猜测错误 / 出警 XXX / 警长走火 / 被误杀于 XXX / "
        "被吞食于 XXX / 被烧死于 XXX / 被恐袭于 XXX / 自爆 / 被咒杀于 XXX / 被处决于 XXX / 裁决错误 / 殉情 / 爱人被夺 / 精力衰竭 / "
        "辩护失败 / 穷死 / 交换 XXX 失败 / 招募失败 / 复仇失败 / 被 XXX 梦碎击杀 / 被 XXX 拖入梦渊 / 自杀。\n"
        "请尽可能完整准确地提取并返回 JSON：\n"
        '{"winner_banner": "胜利或失败", "winner_reason": "获胜方或获胜原因（如 律师代替客户胜利 / 纵火狂胜利 / 船员胜利 / 伪装者胜利 / 小丑胜利 / 小孩被投全员失败）", '
        '"players": [{"name": "玩家ID", "role": "主职业中文名", "modifier": "附加词条如赌怪/掘墓人/余波/迷乱旋涡/恋人/小孩，无则空字符串", "fate": "如实抄录最终命运/死因"}]}'
    )
    try:
        data = llm.vision_json(frame_path, prompt)
        players: List[EndSummaryPlayer] = []
        for item in data.get("players") or []:
            name = str(item.get("name") or "").strip()
            if not name:
                continue
            players.append(
                EndSummaryPlayer(
                    name=name,
                    role=str(item.get("role") or "").strip(),
                    modifier=str(item.get("modifier") or "").strip(),
                    fate=str(item.get("fate") or "").strip(),
                )
            )
        return MatchEndSummary(
            winner_banner=str(data.get("winner_banner") or "").strip(),
            winner_reason=str(data.get("winner_reason") or "").strip(),
            players=players,
            frame_path=str(frame_path),
        )
    except Exception:
        return None


def _inspect_chat_role_info_with_vlm(llm: MultiRoleLLMClient, frame_path: Path) -> str:
    """Extract Mod role system messages AND player text chat banter from an open in-game chat box."""
    prompt = (
        "这是《Among Us》（TheOtherUs-Edited）会议中的文字对话框截图。\n"
        "里面既有系统发给主播的职业技能提示，也有队友之间的文字聊天、吐槽和整活对话。请特别留意并完整保留以下高价值系统提示：\n"
        "- 法医/侦探尸检报告（凶手名字/职业/阵营/深浅色、死亡秒数）\n"
        "- 神谕者坦白（三人中至少一位邪恶 / 阵营一致或不一致 / 邪恶势力过于强大无法获取信息）\n"
        "- 炼金术师亡灵低语（死者职业/凶手深浅色/特殊死因如警长自杀/尸体被清理或吃了/内鬼死于队友）\n"
        "- 星门使用日志（X秒前谁使用了星门）、设陷师陷阱、末日预言家洞察职业列表、情报师阵营结果\n"
        "- 污点证人公开标记（谁疑似为本案凶手）、赌怪猜测记录与失败原因（被狱卒关押/不屈者/被保护）、典狱长监禁私聊、乐队主唱/魅魔号召提示\n"
        "请按「发言人/系统：内容」的格式简洁提取对话框里的有效信息（职业提示和有意思的玩家文字聊天都保留，仅跳过纯指令说明和系统投票倒计时）。\n"
        '严格返回 JSON：{"chat_summary": "提取到的职业提示与玩家文字对话，没有则空字符串"}'
    )
    try:
        data = llm.vision_json(frame_path, prompt)
        return str(data.get("chat_summary") or data.get("role_info") or "").strip()
    except Exception:
        return ""


def _inspect_action_kill_with_vlm(
    llm: MultiRoleLLMClient, strip_path: Path, pov_role: str = "未知职业"
) -> Tuple[str, float, str]:
    """Verify whether a 3-frame temporal filmstrip [T-1.5s | T | T+1.5s] shows a POV kill or witnessed kill."""
    prompt = (
        f"这是《Among Us》（TheOtherUs-Edited）行动期连续 3 帧横向拼图（左：T-1.5秒，中：T时刻，右：T+1.5秒），主播当前视角职业为「{pov_role}」。\n"
        "请仔细对比三帧的变化，判断是否发生了【主视角刀人】或【主视角目击他人刀人】：\n"
        "1. `pov_kill`（主视角刀人）：主播自己发动击杀/技能杀人（常见特征：右下角击杀/技能按钮从亮起进入冷却倒计时、主播角色瞬间瞬移贴脸目标、画面出现刀人特效或主播脚下新出现一具倒地尸体）。\n"
        "2. `witness_kill`（目击刀人）：主播在视野内亲眼看到其他玩家正在刀人，或画面中刚发生击杀/新倒下一具尸体（注意：单纯路过早就躺在地上的旧尸体、或单纯开会/做任务弹窗不算目击刀人）。\n"
        "3. `none`：普通跑图、做任务弹窗、开关门、钻管道、修破坏、单纯路过旧尸体或画面无击杀事件。\n"
        "请严格返回 JSON：\n"
        '{"kill_type": "pov_kill 或 witness_kill 或 none", "confidence": 0.0到1.0之间的小数, "detail": "一句话说明画面依据（15字以内）"}'
    )
    try:
        data = llm.vision_json(strip_path, prompt)
        ktype = str(data.get("kill_type") or "none").strip().lower()
        if ktype not in ("pov_kill", "witness_kill", "none"):
            ktype = "none"
        conf = float(data.get("confidence", 0.0) or 0.0)
        detail = str(data.get("detail") or "").strip()
        return ktype, conf, detail
    except Exception:
        return "none", 0.0, ""


def _build_temporal_strip(
    cap: cv2.VideoCapture,
    fps: float,
    match_start_sec: float,
    match_duration_sec: float,
    rel_ts: float,
    out_path: Path,
) -> bool:
    """Extract [T-1.5s, T, T+1.5s] frames and stitch into a 1920x360 horizontal filmstrip."""
    offsets = (-1.5, 0.0, 1.5)
    labels = ("T-1.5s", "T", "T+1.5s")
    tiles: List[np.ndarray] = []
    for off, lbl in zip(offsets, labels):
        t_rel = max(0.0, min(match_duration_sec - 0.05, rel_ts + off))
        cap.set(cv2.CAP_PROP_POS_FRAMES, int((match_start_sec + t_rel) * fps))
        ok, frm = cap.read()
        if not ok or frm is None:
            return False
        tile = cv2.resize(frm, (640, 360))
        cv2.rectangle(tile, (6, 6), (112, 34), (16, 16, 16), -1)
        cv2.putText(tile, lbl, (12, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 230, 255), 2, cv2.LINE_AA)
        tiles.append(tile)
    strip = np.hstack(tiles)
    save_image_unicode(out_path, strip)
    return True


def _dedupe_kill_candidates(
    candidates: List[Dict[str, object]], min_gap_sec: float = 6.0, max_count: int = 12
) -> List[Dict[str, object]]:
    """Deduplicate nearby kill candidates keeping the strongest signal in each window."""
    if not candidates:
        return []
    ordered = sorted(candidates, key=lambda c: float(c.get("score", 0.0)), reverse=True)
    selected: List[Dict[str, object]] = []
    for cand in ordered:
        ts = float(cand["rel_ts"])
        if any(abs(ts - float(s["rel_ts"])) < min_gap_sec for s in selected):
            continue
        selected.append(cand)
        if len(selected) >= max_count:
            break
    selected.sort(key=lambda c: float(c["rel_ts"]))
    return selected


def _build_sequential_speaking_order(players: List[MeetingPlayerSlot]) -> List[str]:
    """Build exact sequential mic order:
    1. Filter out dead players (alive == False).
    2. Sort strictly row-major: top-to-bottom (row), then left-to-right (col).
    3. Start from the reporter (top-right red-ring megaphone icon), wrap around to row 0 col 0 after the bottom-most player.
    """
    ordered = sorted(players, key=lambda p: (p.row, p.col, p.grid_index))
    alive_players = [p for p in ordered if p.alive]
    if not alive_players:
        return []
    rep_pos = next((i for i, p in enumerate(alive_players) if p.is_reporter), 0)
    rotated = alive_players[rep_pos:] + alive_players[:rep_pos]
    return [p.name for p in rotated]


def _inspect_opening_with_vlm(
    llm: MultiRoleLLMClient, frame_path: Path
) -> Tuple[str, str, str, List[str], str]:
    prompt = (
        "这是《Among Us》（TheOtherUs-Edited 中文版）开局身份展示画面。"
        "请识别并返回 JSON，字段如下：\n"
        '{"pov_player": "画面正中央主角头顶的玩家ID（看不清或未显示则空字符串）", '
        '"pov_role": "玩家职业中文名", "pov_faction": "船员/内鬼/中立/未知", '
        '"pov_modifiers": ["附加词条如恋人/诱饵，没有则空数组"], "map_name": "地图名或未知地图"}'
    )
    try:
        data = llm.vision_json(frame_path, prompt)
        return (
            str(data.get("pov_player") or "").strip(),
            str(data.get("pov_role") or "未知职业"),
            str(data.get("pov_faction") or "未知阵营"),
            [str(x) for x in (data.get("pov_modifiers") or [])],
            str(data.get("map_name") or "未知地图"),
        )
    except Exception:
        return "", "未知职业", "未知阵营", [], "未知地图"


def _inspect_action_center_pov_with_vlm(
    llm: MultiRoleLLMClient, frame_path: Path
) -> str:
    """Identify the POV streamer's in-game ID from the character standing at the exact center of the action screen."""
    prompt = (
        "这是《Among Us》行动期第一人称录屏画面。游戏摄像机始终锁定在主视角玩家身上，"
        "因此**画面最正中央（屏幕中心点附近）的角色**就是本局录屏的主视角玩家。\n"
        "请读取画面正中央那个角色头顶显示的玩家 ID（不要读屏幕边缘路人的名字，看不清则返回空字符串），严格返回 JSON：\n"
        '{"pov_player": "正中央角色头顶的玩家ID"}'
    )
    try:
        data = llm.vision_json(frame_path, prompt)
        return str(data.get("pov_player") or "").strip()
    except Exception:
        return ""


def _inspect_meeting_grid_with_vlm(
    llm: MultiRoleLLMClient, frame_path: Path
) -> Tuple[str, Optional[str], List[MeetingPlayerSlot]]:
    prompt = (
        "这是《Among Us》（TheOtherUs-Edited）会议讨论界面，玩家名片排成 3 列×最多 5 行的网格。\n"
        "请严格按【从左到右、从上往下】逐行扫描每一张名片（第 0 行左/中/右 -> 第 1 行左/中/右 -> ...）：\n"
        "1. 报告人特征：名片【右上角】有一个红圈灰白喇叭图标（is_reporter: true），全场只有 1 位报告人。\n"
        "2. 死亡特征：名片整体变灰暗、头像打红叉或沉在最底部暗色区（alive: false）。\n"
        "3. 请务必准确填写每张名片的 row（0-based 行号，从上到下 0,1,2,3,4）和 col（0-based 列号，从左到右 0,1,2）。\n"
        "严格返回 JSON：\n"
        '{"trigger_type": "body_report 或 emergency 或 unknown", '
        '"players": [{"row": 0, "col": 0, "name": "玩家ID", "color": "颜色中文", "alive": true, "is_reporter": false}]}'
    )
    try:
        data = llm.vision_json(frame_path, prompt)
        trigger = str(data.get("trigger_type") or "unknown")
        if trigger not in ("body_report", "emergency", "unknown"):
            trigger = "unknown"
        slots: List[MeetingPlayerSlot] = []
        reporter: Optional[str] = None
        for idx, item in enumerate(data.get("players") or []):
            r_val = int(item.get("row", idx // 3))
            c_val = int(item.get("col", idx % 3))
            slot = MeetingPlayerSlot(
                grid_index=r_val * 3 + c_val,
                row=r_val,
                col=c_val,
                name=str(item.get("name") or f"玩家{idx + 1}").strip(),
                color=str(item.get("color") or ""),
                alive=bool(item.get("alive", True)),
                is_reporter=bool(item.get("is_reporter", False)),
            )
            if slot.is_reporter:
                reporter = slot.name
            slots.append(slot)
        return trigger, reporter, slots
    except Exception:
        return "unknown", None, []


def _find_alive_red_x_jump(
    grid_bgr: np.ndarray,
    prev_grid_bgr: np.ndarray,
    players: List[MeetingPlayerSlot],
    whole_diff_limit: float = 18.0,
    red_delta_thresh: float = 0.08,
) -> Optional[Tuple[int, int, float]]:
    """Detect a sharp red-X increase ONLY inside a currently ALIVE player's 3x5 grid cell.

    Players who already have `alive == False` (already dead with a red-X) and empty slots
    are strictly skipped so dead players can never trigger false mid-meeting death events.
    """
    whole_grid_diff = float(np.mean(cv2.absdiff(grid_bgr, prev_grid_bgr)))
    if whole_grid_diff >= whole_diff_limit:
        return None

    gh, gw = grid_bgr.shape[:2]
    cur_red = (
        grid_bgr[:, :, 2].astype(np.int16)
        - np.maximum(grid_bgr[:, :, 1], grid_bgr[:, :, 0]).astype(np.int16)
    ) > 70
    prv_red = (
        prev_grid_bgr[:, :, 2].astype(np.int16)
        - np.maximum(prev_grid_bgr[:, :, 1], prev_grid_bgr[:, :, 0]).astype(np.int16)
    ) > 70

    alive_cells = {(sl.row, sl.col) for sl in players if sl.alive}
    dead_cells = {(sl.row, sl.col) for sl in players if not sl.alive}

    max_red_delta = 0.0
    hit_cell: Optional[Tuple[int, int]] = None
    for r_i in range(5):
        for c_i in range(3):
            if (r_i, c_i) in dead_cells:
                continue
            if alive_cells and (r_i, c_i) not in alive_cells:
                continue
            cy1, cy2 = int(r_i * gh / 5), int((r_i + 1) * gh / 5)
            cx1, cx2 = int(c_i * gw / 3), int((c_i + 1) * gw / 3)
            delta = float(np.mean(cur_red[cy1:cy2, cx1:cx2])) - float(np.mean(prv_red[cy1:cy2, cx1:cx2]))
            if delta > max_red_delta:
                max_red_delta = delta
                hit_cell = (r_i, c_i)

    if hit_cell is not None and max_red_delta > red_delta_thresh:
        return hit_cell[0], hit_cell[1], max_red_delta
    return None


def _merge_split_meetings(meetings: List[MeetingWindow]) -> List[MeetingWindow]:
    """Merge consecutive meeting windows that belong to the SAME meeting
    (e.g. interrupted briefly when the player opens the TAB map or F1 role help overlay).
    """
    if len(meetings) <= 1:
        return meetings

    def _norm_set(names: List[str]) -> set[str]:
        import re as _re
        out = set()
        for n in names:
            s = _re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]", "", n or "").lower()
            if s:
                out.add(s)
        return out

    merged: List[MeetingWindow] = [meetings[0]]
    for nxt in meetings[1:]:
        prev = merged[-1]
        gap = nxt.start_sec - prev.end_sec
        same_reporter = bool(prev.reporter and nxt.reporter and prev.reporter == nxt.reporter)
        p_set = _norm_set(prev.speaking_order)
        n_set = _norm_set(nxt.speaking_order)
        union_len = len(p_set | n_set)
        overlap_ratio = (len(p_set & n_set) / union_len) if union_len > 0 else 0.0
        same_alive = bool(p_set and n_set and overlap_ratio >= 0.6)
        # Merge if: (a) same reporter & >=60% alive roster overlap within 90s,
        # OR (b) prev had incomplete grid (<4 players) within 75s
        prev_incomplete = len(prev.speaking_order) < 4
        if (gap < 90.0 and same_reporter and same_alive) or (gap < 75.0 and prev_incomplete and len(nxt.speaking_order) >= 4):
            prev.end_sec = max(prev.end_sec, nxt.end_sec)
            prev.mid_meeting_deaths.extend(nxt.mid_meeting_deaths)
            prev.order_snapshots.extend(nxt.order_snapshots)
            if len(nxt.speaking_order) > len(prev.speaking_order) or (not prev.reporter and nxt.reporter):
                prev.reporter = nxt.reporter
                prev.trigger_type = nxt.trigger_type
                prev.players = nxt.players
                prev.speaking_order = nxt.speaking_order
        else:
            merged.append(nxt)

    for idx, m in enumerate(merged, start=1):
        m.meeting_index = idx
    return merged


def run_stage1_vision(
    video_path: str | Path,
    match: MatchSegment,
    cache: CacheManager,
    settings: AppSettings,
    force: bool = False,
    progress_cb: ProgressCallback = None,
) -> MatchVisionResult:
    """Stage 1: Generalized state-jump vision state machine + keyframe VLM inspection."""
    rel_cache = f"{match.match_id}/vision_events.json"
    if not force:
        cached = cache.load_model(rel_cache, MatchVisionResult)
        if cached is not None:
            if progress_cb:
                progress_cb(f"[{match.match_id}] 已命中 Stage 1 视觉缓存", 1.0)
            return cached

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    scan_fps = max(0.5, settings.vision.action_scan_fps)
    step_frames = max(1, int(round(fps / scan_fps)))
    start_frame = int(match.start_sec * fps)
    end_frame = int(match.end_sec * fps)
    frames_dir = cache.frames_dir(match.match_id)

    rois = settings.vision.rois
    th = settings.vision.thresholds
    llm = MultiRoleLLMClient(settings)
    use_vlm = llm.is_configured("vlm")

    events: List[VisionEvent] = []
    meetings: List[MeetingWindow] = []

    # 1. Opening role reveal frame
    open_rel = min(4.5, max(0.5, match.duration_sec * 0.12))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int((match.start_sec + open_rel) * fps))
    ok, open_frame = cap.read()
    pov_player, pov_role, pov_faction, pov_modifiers, map_name = (
        "",
        match.detected_role or "未知职业",
        match.detected_faction or "未知阵营",
        [],
        "未知地图",
    )
    if ok and open_frame is not None:
        open_path = frames_dir / "opening_role.jpg"
        save_image_unicode(open_path, cv2.resize(open_frame, (1280, 720)))
        if use_vlm:
            if progress_cb:
                progress_cb(f"[{match.match_id}] VLM 正在识别开局身份帧...", 0.08)
            pov_player, pov_role, pov_faction, pov_modifiers, map_name = _inspect_opening_with_vlm(llm, open_path)
        events.append(
            VisionEvent(
                timestamp_sec=round(open_rel, 2),
                abs_timestamp_sec=round(match.start_sec + open_rel, 2),
                phase="opening",
                event_type="opening_role_reveal",
                priority="high",
                description=f"开局身份：{f'{pov_player} · ' if pov_player else ''}{pov_role}（{pov_faction}），地图：{map_name}",
                frame_path=str(open_path),
            )
        )

    # 1b. If opening frame didn't show the POV player's ID, read the character at screen center in early action phase
    if use_vlm and not pov_player and match.duration_sec >= 14.0:
        center_rel = min(14.0, match.duration_sec * 0.25)
        cap.set(cv2.CAP_PROP_POS_FRAMES, int((match.start_sec + center_rel) * fps))
        ok_c, center_frm = cap.read()
        if ok_c and center_frm is not None and not _is_meeting_tablet_frame(cv2.resize(center_frm, (640, 360)), rois.meeting_grid):
            center_path = frames_dir / "pov_center.jpg"
            save_image_unicode(center_path, cv2.resize(center_frm, (1280, 720)))
            pov_player = _inspect_action_center_pov_with_vlm(llm, center_path)

    # 2. Scan match frames for action/meeting transitions, skill jumps, alerts, mid-meeting deaths
    prev_br: Optional[np.ndarray] = None
    prev_bl: Optional[np.ndarray] = None
    prev_center_gray: Optional[np.ndarray] = None
    prev_playfield_red: float = 0.0
    prev_report_red: float = 0.0
    prev_grid_bgr: Optional[np.ndarray] = None
    in_meeting = False
    meeting_confirm_count = 0
    action_confirm_count = 0
    current_meeting: Optional[MeetingWindow] = None
    current_meeting_grid_captured = False
    current_meeting_chat_captured = False
    current_meeting_splash_captured = False
    pending_post_death_refresh_ts: Optional[float] = None
    pending_death_candidate: Optional[Dict[str, object]] = None
    grid_stable_frames = 0
    last_skill_ts = -10.0
    last_alert_ts = -15.0
    last_mid_death_ts = -10.0
    end_summary_candidate_ts: Optional[float] = None
    end_summary_candidate_small: Optional[np.ndarray] = None
    kill_candidates: List[Dict[str, object]] = []

    def _save_hd_frame(abs_ts: float, out_path: Path, fallback_small: np.ndarray) -> None:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(abs_ts * fps))
        ok_hd, hd = cap.read()
        img = cv2.resize(hd, (1280, 720)) if (ok_hd and hd is not None) else fallback_small
        save_image_unicode(out_path, img)

    try:
        for step_idx, (rel_ts, small) in enumerate(
            _iter_match_frames_ffmpeg(
                video_path, match.start_sec, match.duration_sec, scan_fps, settings, 640, 360
            )
        ):
            abs_ts = match.start_sec + rel_ts
            meeting_like = _is_meeting_tablet_frame(small, rois.meeting_grid)
            chat_open = _is_chat_overlay_open(small) if meeting_like else False
            splash_open = _is_meeting_death_splash_frame(small) if (meeting_like and not chat_open) else False

            # Capture earliest clean end-of-match '游戏总结' screen in the latter part of the match
            # (taking the earliest hit avoids the later "正在等待主持人" modal covering the table)
            if (
                not meeting_like
                and rel_ts >= max(35.0, match.duration_sec * 0.55)
                and end_summary_candidate_ts is None
                and _is_end_summary_frame(small, th.dark_frame_luma)
            ):
                end_summary_candidate_ts = abs_ts
                end_summary_candidate_small = small.copy()

            if not in_meeting:
                if meeting_like:
                    meeting_confirm_count += 1
                    if meeting_confirm_count >= 3:
                        in_meeting = True
                        meeting_confirm_count = 0
                        action_confirm_count = 0
                        m_idx = len(meetings) + 1
                        current_meeting = MeetingWindow(
                            meeting_index=m_idx,
                            start_sec=round(rel_ts, 2),
                            end_sec=round(rel_ts, 2),
                            trigger_type="unknown",
                        )
                        current_meeting_grid_captured = False
                        current_meeting_chat_captured = False
                        current_meeting_splash_captured = False
                        pending_post_death_refresh_ts = None
                        pending_death_candidate = None
                        grid_stable_frames = 0
                        last_grid_try_ts = -10.0
                        prev_grid_bgr = None
                        if splash_open:
                            current_meeting_splash_captured = True
                            if use_vlm:
                                splash_path = frames_dir / f"meeting_{m_idx:02d}_splash.jpg"
                                _save_hd_frame(abs_ts, splash_path, small)
                                sp_rep, newly_dead = _inspect_meeting_death_splash_with_vlm(llm, splash_path)
                                if sp_rep:
                                    current_meeting.reporter = sp_rep
                                if newly_dead:
                                    current_meeting.trigger_type = "body_report"
                                dead_str = "、".join(newly_dead) if newly_dead else "无新增尸体"
                                events.append(
                                    VisionEvent(
                                        timestamp_sec=round(rel_ts, 2),
                                        abs_timestamp_sec=round(abs_ts, 2),
                                        phase="meeting",
                                        event_type="meeting_death_announcement",
                                        priority="high",
                                        description=f"第 {m_idx} 轮会议开场死者播报（报告人：{sp_rep or '待识别'}，本轮新增尸体：{dead_str}）",
                                        frame_path=str(splash_path),
                                        metadata={"meeting_index": m_idx, "reporter": sp_rep, "newly_dead": newly_dead},
                                    )
                                )
                        elif not chat_open:
                            last_grid_try_ts = rel_ts
                            grid_path = frames_dir / f"meeting_{m_idx:02d}_grid.jpg"
                            _save_hd_frame(abs_ts, grid_path, small)
                            trigger, reporter, slots = ("unknown", None, [])
                            if use_vlm:
                                trigger, reporter, slots = _inspect_meeting_grid_with_vlm(llm, grid_path)
                            speaking_order = _build_sequential_speaking_order(slots)
                            current_meeting.trigger_type = trigger
                            current_meeting.reporter = reporter
                            current_meeting.players = slots
                            current_meeting.speaking_order = speaking_order
                            # Only lock grid capture if we got a complete grid (or VLM is disabled)
                            if (not use_vlm) or (len(speaking_order) >= 4 and reporter is not None):
                                current_meeting_grid_captured = True
                                if speaking_order:
                                    current_meeting.order_snapshots.append(
                                        {
                                            "timestamp_sec": round(current_meeting.start_sec, 2),
                                            "speaking_order": list(speaking_order),
                                            "reason": "meeting_start",
                                        }
                                    )
                            prev_grid_bgr = _crop_roi(small, rois.meeting_grid).copy()
                            grid_stable_frames = 1
                            events.append(
                                VisionEvent(
                                    timestamp_sec=round(rel_ts, 2),
                                    abs_timestamp_sec=round(abs_ts, 2),
                                    phase="meeting",
                                    event_type="meeting_start",
                                    priority="high",
                                    description=f"第 {m_idx} 轮会议开始（报告人：{reporter or '待识别'}，顺序麦队列：{' -> '.join(speaking_order) if speaking_order else '待语音绑定'}）",
                                    frame_path=str(grid_path),
                                    metadata={"meeting_index": m_idx, "speaking_order": speaking_order},
                                )
                            )
                else:
                    meeting_confirm_count = 0
                    br_bgr = _crop_roi(small, rois.bottom_right_buttons)
                    bl_bgr = _crop_roi(small, rois.bottom_left_buttons)
                    br = cv2.cvtColor(br_bgr, cv2.COLOR_BGR2GRAY)
                    bl = cv2.cvtColor(bl_bgr, cv2.COLOR_BGR2GRAY)
                    playfield = _crop_roi(small, [0.15, 0.12, 0.85, 0.82])
                    center_gray = cv2.cvtColor(playfield, cv2.COLOR_BGR2GRAY)
                    center_diff = (
                        float(np.mean(cv2.absdiff(center_gray, prev_center_gray)))
                        if prev_center_gray is not None
                        else 0.0
                    )
                    playfield_red = _red_alert_ratio(playfield)
                    report_red = _red_alert_ratio(br_bgr)

                    alert_roi = _crop_roi(small, rois.top_edge_alert)
                    red_ratio = _red_alert_ratio(alert_roi)

                    if prev_br is not None and (rel_ts - last_skill_ts) >= 4.0:
                        diff_br = float(np.mean(cv2.absdiff(br, prev_br)))
                        diff_bl = float(np.mean(cv2.absdiff(bl, prev_bl))) if prev_bl is not None else 0.0
                        if diff_br > th.button_change_diff or diff_bl > th.button_change_diff:
                            last_skill_ts = rel_ts
                            side = "右下主技能/REPORT区" if diff_br >= diff_bl else "左下附加技能区"
                            events.append(
                                VisionEvent(
                                    timestamp_sec=round(rel_ts, 2),
                                    abs_timestamp_sec=round(abs_ts, 2),
                                    phase="action",
                                    event_type="skill_or_button_jump",
                                    priority="medium",
                                    description=f"行动期按钮状态跳变（{side}，diff={max(diff_br, diff_bl):.1f}）",
                                )
                            )
                            # Candidate for POV kill / witness kill (ignore very early opening frames)
                            if settings.vision.enable_kill_detection and rel_ts >= 8.0 and diff_br > th.button_change_diff:
                                score = diff_br * 0.6 + center_diff * 1.2 + max(0.0, (report_red - prev_report_red) * 200.0)
                                kill_candidates.append(
                                    {
                                        "rel_ts": round(rel_ts, 2),
                                        "abs_ts": round(abs_ts, 2),
                                        "score": round(score, 2),
                                        "reason": "右下按钮跳变+画面瞬变",
                                    }
                                )

                    # Separate trigger: sudden REPORT button red flash or playfield blood burst (even without huge gray diff)
                    if (
                        settings.vision.enable_kill_detection
                        and rel_ts >= 8.0
                        and prev_center_gray is not None
                        and red_ratio <= th.alert_red_ratio
                    ):
                        rep_delta = report_red - prev_report_red
                        pf_red_delta = playfield_red - prev_playfield_red
                        if rep_delta > 0.065 or (pf_red_delta > 0.03 and center_diff > 14.0):
                            kill_candidates.append(
                                {
                                    "rel_ts": round(rel_ts, 2),
                                    "abs_ts": round(abs_ts, 2),
                                    "score": round(55.0 + rep_delta * 260.0 + pf_red_delta * 300.0, 2),
                                    "reason": "REPORT亮起或视野突发红色击杀特效",
                                }
                            )

                    prev_br, prev_bl = br, bl
                    prev_center_gray = center_gray
                    prev_playfield_red = playfield_red
                    prev_report_red = report_red

                    if red_ratio > th.alert_red_ratio and (rel_ts - last_alert_ts) >= 12.0:
                        last_alert_ts = rel_ts
                        events.append(
                            VisionEvent(
                                timestamp_sec=round(rel_ts, 2),
                                abs_timestamp_sec=round(abs_ts, 2),
                                phase="action",
                                event_type="sabotage_alert",
                                priority="high",
                                description=f"触发全屏红色破坏警报（red_ratio={red_ratio:.2f}）",
                            )
                        )
            else:
                grid_bgr = _crop_roi(small, rois.meeting_grid)
                if not meeting_like:
                    action_confirm_count += 1
                    if action_confirm_count >= 4:
                        in_meeting = False
                        action_confirm_count = 0
                        if current_meeting is not None:
                            current_meeting.end_sec = round(rel_ts, 2)
                            if (current_meeting.end_sec - current_meeting.start_sec) >= 12.0:
                                if meetings and (current_meeting.start_sec - meetings[-1].end_sec) < 20.0:
                                    meetings[-1].end_sec = current_meeting.end_sec
                                    meetings[-1].mid_meeting_deaths.extend(current_meeting.mid_meeting_deaths)
                                else:
                                    current_meeting.meeting_index = len(meetings) + 1
                                    meetings.append(current_meeting)
                                    events.append(
                                        VisionEvent(
                                            timestamp_sec=round(rel_ts, 2),
                                            abs_timestamp_sec=round(abs_ts, 2),
                                            phase="meeting",
                                            event_type="meeting_end",
                                            priority="medium",
                                            description=f"第 {current_meeting.meeting_index} 轮会议结束（放逐/结算）",
                                        )
                                    )
                            current_meeting = None
                        prev_grid_bgr = None
                        prev_br = None
                        prev_bl = None
                        prev_center_gray = None
                        prev_playfield_red = 0.0
                        prev_report_red = 0.0
                else:
                    action_confirm_count = 0
                    if chat_open:
                        prev_grid_bgr = None
                        grid_stable_frames = 0
                        # Extract Mod role system info from chat box once per meeting (if VLM enabled)
                        if current_meeting is not None and not current_meeting_chat_captured:
                            current_meeting_chat_captured = True
                            if use_vlm:
                                chat_path = frames_dir / f"meeting_{current_meeting.meeting_index:02d}_chat.jpg"
                                _save_hd_frame(abs_ts, chat_path, small)
                                role_info = _inspect_chat_role_info_with_vlm(llm, chat_path)
                                if role_info:
                                    events.append(
                                        VisionEvent(
                                            timestamp_sec=round(rel_ts, 2),
                                            abs_timestamp_sec=round(abs_ts, 2),
                                            phase="meeting",
                                            event_type="chat_box_content",
                                            priority="high",
                                            description=f"游戏内文字对话框内容：{role_info}",
                                            frame_path=str(chat_path),
                                        )
                                    )
                    elif splash_open:
                        # Opening '死亡' splash screen: NEVER treat as mid_meeting_death or 3x5 grid!
                        prev_grid_bgr = None
                        grid_stable_frames = 0
                        if current_meeting is not None and not current_meeting_splash_captured:
                            current_meeting_splash_captured = True
                            if use_vlm:
                                m_idx = current_meeting.meeting_index
                                splash_path = frames_dir / f"meeting_{m_idx:02d}_splash.jpg"
                                _save_hd_frame(abs_ts, splash_path, small)
                                sp_rep, newly_dead = _inspect_meeting_death_splash_with_vlm(llm, splash_path)
                                if sp_rep and not current_meeting.reporter:
                                    current_meeting.reporter = sp_rep
                                if newly_dead:
                                    current_meeting.trigger_type = "body_report"
                                dead_str = "、".join(newly_dead) if newly_dead else "无新增尸体"
                                events.append(
                                    VisionEvent(
                                        timestamp_sec=round(rel_ts, 2),
                                        abs_timestamp_sec=round(abs_ts, 2),
                                        phase="meeting",
                                        event_type="meeting_death_announcement",
                                        priority="high",
                                        description=f"第 {m_idx} 轮会议开场死者播报（报告人：{sp_rep or '待识别'}，本轮新增尸体：{dead_str}）",
                                        frame_path=str(splash_path),
                                        metadata={"meeting_index": m_idx, "reporter": sp_rep, "newly_dead": newly_dead},
                                    )
                                )
                    else:
                        grid_stable_frames += 1
                        if current_meeting is not None and not current_meeting_grid_captured and grid_stable_frames >= 2 and (rel_ts - last_grid_try_ts) >= 4.0:
                            last_grid_try_ts = rel_ts
                            m_idx = current_meeting.meeting_index
                            grid_path = frames_dir / f"meeting_{m_idx:02d}_grid.jpg"
                            _save_hd_frame(abs_ts, grid_path, small)
                            trigger, reporter, slots = ("unknown", None, [])
                            if use_vlm:
                                trigger, reporter, slots = _inspect_meeting_grid_with_vlm(llm, grid_path)
                            speaking_order = _build_sequential_speaking_order(slots)
                            if len(speaking_order) >= len(current_meeting.speaking_order):
                                current_meeting.trigger_type = trigger
                                current_meeting.reporter = reporter or current_meeting.reporter
                                current_meeting.players = slots
                                current_meeting.speaking_order = speaking_order
                            if (not use_vlm) or (len(speaking_order) >= 4 and reporter is not None):
                                current_meeting_grid_captured = True
                                if speaking_order:
                                    current_meeting.order_snapshots.append(
                                        {
                                            "timestamp_sec": round(current_meeting.start_sec, 2),
                                            "speaking_order": list(speaking_order),
                                            "reason": "meeting_start",
                                        }
                                    )
                                events.append(
                                    VisionEvent(
                                        timestamp_sec=round(current_meeting.start_sec, 2),
                                        abs_timestamp_sec=round(match.start_sec + current_meeting.start_sec, 2),
                                        phase="meeting",
                                        event_type="meeting_start",
                                        priority="high",
                                        description=f"第 {m_idx} 轮会议开始（报告人：{current_meeting.reporter or '待识别'}，顺序麦队列：{' -> '.join(current_meeting.speaking_order) if current_meeting.speaking_order else '待语音绑定'}）",
                                        frame_path=str(grid_path),
                                        metadata={"meeting_index": m_idx, "speaking_order": current_meeting.speaking_order},
                                    )
                                )
                        elif (
                            current_meeting is not None
                            and pending_post_death_refresh_ts is not None
                            and rel_ts >= pending_post_death_refresh_ts
                            and grid_stable_frames >= 2
                        ):
                            # Verify candidate mid-meeting death via VLM BEFORE emitting any event!
                            pending_post_death_refresh_ts = None
                            cand_info = pending_death_candidate
                            pending_death_candidate = None
                            if use_vlm:
                                m_idx = current_meeting.meeting_index
                                ref_path = frames_dir / f"meeting_{m_idx:02d}_refresh_{int(round(rel_ts))}s.jpg"
                                _save_hd_frame(abs_ts, ref_path, small)
                                _, ref_rep, ref_slots = _inspect_meeting_grid_with_vlm(llm, ref_path)
                                ref_order = _build_sequential_speaking_order(ref_slots)
                                if len(ref_order) >= 2:
                                    prev_alive = set(
                                        current_meeting.order_snapshots[-1]["speaking_order"]
                                        if current_meeting.order_snapshots
                                        else current_meeting.speaking_order
                                    )
                                    newly_dead = [p for p in prev_alive if p not in set(ref_order)]
                                    if newly_dead:
                                        ev_rel_ts = float(cand_info["rel_ts"]) if cand_info else round(rel_ts, 2)
                                        ev_abs_ts = float(cand_info["abs_ts"]) if cand_info else round(abs_ts, 2)
                                        ev_cell = list(cand_info["grid_cell"]) if cand_info else [0, 0]
                                        ev_frame = str(cand_info["frame_path"]) if cand_info else str(ref_path)
                                        dead_str = "、".join(newly_dead)
                                        current_meeting.players = ref_slots
                                        current_meeting.mid_meeting_deaths.append(
                                            {"timestamp_sec": round(ev_rel_ts, 2), "grid_cell": ev_cell, "victim": dead_str}
                                        )
                                        current_meeting.order_snapshots.append(
                                            {
                                                "timestamp_sec": round(rel_ts, 2),
                                                "speaking_order": ref_order,
                                                "newly_dead": newly_dead,
                                                "reason": "post_mid_death_refresh",
                                            }
                                        )
                                        events.append(
                                            VisionEvent(
                                                timestamp_sec=round(ev_rel_ts, 2),
                                                abs_timestamp_sec=round(ev_abs_ts, 2),
                                                phase="meeting",
                                                event_type="mid_meeting_death",
                                                priority="critical",
                                                description=f"会议讨论中途新增死者：{dead_str}（此前存活，讨论期间变为红叉；具体死因以语音或末尾结算页为准）",
                                                frame_path=ev_frame,
                                                metadata={"meeting_index": m_idx, "newly_dead": newly_dead},
                                            )
                                        )
                                        events.append(
                                            VisionEvent(
                                                timestamp_sec=round(rel_ts, 2),
                                                abs_timestamp_sec=round(abs_ts, 2),
                                                phase="meeting",
                                                event_type="meeting_order_refreshed",
                                                priority="high",
                                                description=(
                                                    f"会议死人后界面刷新（新增死者：{dead_str}，"
                                                    f"更新后顺序麦队列：{' -> '.join(ref_order)}）"
                                                ),
                                                frame_path=str(ref_path),
                                                metadata={"meeting_index": m_idx, "speaking_order": ref_order, "newly_dead": newly_dead},
                                            )
                                        )
                        elif (
                            prev_grid_bgr is not None
                            and grid_stable_frames >= 4
                            and (current_meeting_grid_captured or not use_vlm)
                            and (rel_ts - last_mid_death_ts) >= 12.0
                            and pending_post_death_refresh_ts is None
                        ):
                            # Strictly check ONLY currently ALIVE cells for a sharp red-X jump
                            hit = _find_alive_red_x_jump(
                                grid_bgr,
                                prev_grid_bgr,
                                current_meeting.players if current_meeting is not None else [],
                            )
                            if hit is not None:
                                hit_cell = (hit[0], hit[1])
                                last_mid_death_ts = rel_ts
                                death_path = frames_dir / f"mid_death_{int(rel_ts)}s.jpg"
                                _save_hd_frame(abs_ts, death_path, small)
                                if use_vlm:
                                    # Defer emitting until VLM verifies an alive -> dead transition!
                                    pending_post_death_refresh_ts = rel_ts + 2.0
                                    pending_death_candidate = {
                                        "rel_ts": round(rel_ts, 2),
                                        "abs_ts": round(abs_ts, 2),
                                        "grid_cell": list(hit_cell),
                                        "frame_path": str(death_path),
                                    }
                                else:
                                    victim_name = ""
                                    if current_meeting is not None:
                                        for sl in current_meeting.players:
                                            if sl.row == hit_cell[0] and sl.col == hit_cell[1] and sl.alive:
                                                victim_name = sl.name
                                                sl.alive = False
                                                break
                                        current_meeting.mid_meeting_deaths.append(
                                            {"timestamp_sec": round(rel_ts, 2), "grid_cell": list(hit_cell), "victim": victim_name}
                                        )
                                    victim_str = f"：{victim_name}" if victim_name else ""
                                    events.append(
                                        VisionEvent(
                                            timestamp_sec=round(rel_ts, 2),
                                            abs_timestamp_sec=round(abs_ts, 2),
                                            phase="meeting",
                                            event_type="mid_meeting_death",
                                            priority="critical",
                                            description=f"会议讨论中途新增死者{victim_str}（此前存活，讨论期间变为红叉；具体死因以语音或末尾结算页为准）",
                                            frame_path=str(death_path),
                                        )
                                    )
                        prev_grid_bgr = grid_bgr.copy()

            if progress_cb and match.duration_sec > 0 and step_idx % 20 == 0:
                pct = 0.1 + 0.85 * (rel_ts / max(1.0, match.duration_sec))
                progress_cb(f"[{match.match_id}] Stage 1 视觉状态机扫描中 ({rel_ts:.0f}s)...", min(0.95, pct))

        if current_meeting is not None:
            current_meeting.end_sec = round(match.duration_sec, 2)
            meetings.append(current_meeting)

        # Merge split windows belonging to the same meeting (e.g. map/help overlay opened mid-meeting)
        meetings = _merge_split_meetings(meetings)

        # Add high-priority kill/witness candidates right before every body_report (or unknown) meeting start
        if settings.vision.enable_kill_detection:
            for m in meetings:
                if m.trigger_type in ("body_report", "unknown") and m.start_sec >= 12.0:
                    pre_ts = round(max(2.0, m.start_sec - 3.5), 2)
                    kill_candidates.append(
                        {
                            "rel_ts": pre_ts,
                            "abs_ts": round(match.start_sec + pre_ts, 2),
                            "score": 115.0 if m.trigger_type == "body_report" else 90.0,
                            "reason": f"第 {m.meeting_index} 轮尸体报告前瞬间",
                        }
                    )

        # Inspect captured end-of-match summary screen with VLM (1 frame -> full god-mode truth!)
        end_summary: Optional[MatchEndSummary] = None
        outcome_str = "未知结果"
        if end_summary_candidate_ts is not None and end_summary_candidate_small is not None:
            summary_path = frames_dir / "end_summary.jpg"
            _save_hd_frame(end_summary_candidate_ts, summary_path, end_summary_candidate_small)
            if use_vlm:
                if progress_cb:
                    progress_cb(f"[{match.match_id}] VLM 正在读取末尾「游戏总结」全员底牌...", 0.94)
                end_summary = _inspect_end_summary_with_vlm(llm, summary_path)
            if end_summary is not None:
                outcome_str = " · ".join(
                    x for x in (end_summary.winner_banner, end_summary.winner_reason) if x
                ) or "已识别结算页"
                events.append(
                    VisionEvent(
                        timestamp_sec=round(max(0.0, end_summary_candidate_ts - match.start_sec), 2),
                        abs_timestamp_sec=round(end_summary_candidate_ts, 2),
                        phase="ending",
                        event_type="match_end_summary",
                        priority="critical",
                        description=f"游戏总结：{outcome_str}（已提取 {len(end_summary.players)} 名玩家真实职业与结局）",
                        frame_path=str(summary_path),
                    )
                )

        # Verify top action-phase kill / witness-kill candidates via 3-frame temporal filmstrip VLM
        if settings.vision.enable_kill_detection and use_vlm and kill_candidates:
            # Exclude candidates that fall inside a confirmed meeting window
            action_cands = [
                c
                for c in kill_candidates
                if not any(m.start_sec <= float(c["rel_ts"]) <= m.end_sec for m in meetings)
            ]
            top_cands = _dedupe_kill_candidates(
                action_cands,
                min_gap_sec=6.0,
                max_count=max(1, settings.vision.max_kill_vlm_checks_per_match),
            )
            if top_cands and progress_cb:
                progress_cb(
                    f"[{match.match_id}] VLM 正在核验 {len(top_cands)} 处行动期刀人/目击候选画面...",
                    0.96,
                )
            for cand in top_cands:
                c_rel = float(cand["rel_ts"])
                c_abs = float(cand["abs_ts"])
                strip_path = frames_dir / f"kill_check_{int(round(c_rel))}s.jpg"
                if not _build_temporal_strip(cap, fps, match.start_sec, match.duration_sec, c_rel, strip_path):
                    continue
                ktype, conf, detail = _inspect_action_kill_with_vlm(llm, strip_path, pov_role)
                if ktype in ("pov_kill", "witness_kill") and conf >= 0.65:
                    p_start = round(max(0.0, c_rel - settings.vision.kill_pre_pad_sec), 2)
                    p_end = round(min(match.duration_sec, c_rel + settings.vision.kill_post_pad_sec), 2)
                    label = "主视角刀人" if ktype == "pov_kill" else "主视角目击刀人"
                    events.append(
                        VisionEvent(
                            timestamp_sec=round(c_rel, 2),
                            abs_timestamp_sec=round(c_abs, 2),
                            phase="action",
                            event_type=ktype,
                            priority="critical",
                            description=f"【{label}｜禁止快进】{detail or cand.get('reason', '')}（置信度 {conf:.2f}）",
                            frame_path=str(strip_path),
                            metadata={
                                "protect_start_sec": p_start,
                                "protect_end_sec": p_end,
                                "confidence": round(conf, 3),
                                "detail": detail,
                            },
                        )
                    )

        events.sort(key=lambda e: e.timestamp_sec)
    finally:
        cap.release()

    result = MatchVisionResult(
        match_id=match.match_id,
        start_sec=match.start_sec,
        end_sec=match.end_sec,
        pov_player=pov_player,
        pov_role=pov_role,
        pov_faction=pov_faction,
        pov_modifiers=pov_modifiers,
        map_name=map_name,
        outcome=outcome_str,
        end_summary=end_summary,
        meetings=meetings,
        events=events,
    )
    cache.save_model(rel_cache, result)
    if progress_cb:
        progress_cb(f"[{match.match_id}] Stage 1 完成：识别 {len(meetings)} 轮会议，{len(events)} 个视觉事件", 1.0)
    return result
