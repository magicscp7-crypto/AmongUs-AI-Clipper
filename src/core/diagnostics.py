from __future__ import annotations

import re
from typing import Any, Dict, List


def diagnose_exception(exc: Exception | str, stage_hint: str = "") -> Dict[str, Any]:
    """Translate raw Python/HTTP/FFmpeg/CUDA exceptions into structured Chinese diagnostics with actionable fixes."""
    raw = str(exc or "").strip()
    low = raw.lower()

    def _pack(
        code: str,
        title: str,
        reason: str,
        suggestions: List[str],
        action_tab: str = "",
    ) -> Dict[str, Any]:
        return {
            "code": code,
            "title": title,
            "reason": reason,
            "suggestions": suggestions,
            "action_tab": action_tab,
            "raw_detail": raw[:1200],
        }

    # 1. API Authentication (401 / 403)
    if any(k in low for k in ("401", "invalid_api_key", "incorrect api key", "unauthorized", "authentication")) or (
        "api key" in low and ("配置" in raw or "missing" in low or "empty" in low)
    ):
        return _pack(
            "API_AUTH_ERROR",
            "模型 API Key 无效或未配置 (401)",
            "模型接口拒绝了当前的身份凭证，通常是 API Key 未填写、复制时带了多余空格、Key 已失效或与 Base URL 不匹配。",
            [
                "前往「模型与渲染设置」，核对全局默认或对应角色（VLM / Analyst / Director）的 API Key。",
                "点击对应角色右上角的「测试连通」确认返回成功。",
                "保存设置后，系统会自动在下一轮重试或点击「从失败处断点续跑」直接接着跑。",
            ],
            action_tab="settings",
        )

    # 2. API Quota / Rate Limit (402 / 429)
    if any(k in low for k in ("429", "402", "rate limit", "too many requests", "insufficient_quota", "insufficient balance", "余额不足")):
        return _pack(
            "API_RATE_OR_QUOTA",
            "API 余额不足或触发限流 (429/402)",
            "当前模型网关返回限流或额度不足错误，请求被服务商暂时拦截。",
            [
                "检查对应模型平台账号的剩余额度是否充足。",
                "如果只是短时并发超频，无需操作——系统已开启失败自动断点重试，稍等几分钟会自动接着跑。",
                "也可以在「模型与渲染设置」临时换用其他可用网关或模型后保存。",
            ],
            action_tab="settings",
        )

    # 3. Model Not Found (404)
    if any(k in low for k in ("404", "model_not_found", "does not exist", "not found")) and any(
        k in low for k in ("model", "openai", "api", "chat", "completions", "v1")
    ):
        return _pack(
            "MODEL_NOT_FOUND",
            "模型名称不存在或接口地址错误 (404)",
            "当前 API 网关不识别填写的模型 ID，或者 Base URL 路径不正确（例如末尾漏了 /v1）。",
            [
                "前往「模型与渲染设置」，检查 Base URL 是否以 /v1 结尾（如 https://api.deepseek.com/v1）。",
                "核对 VLM / Analyst / Director 三个框里的模型 ID 是否与你的中转站/官方完全一致。",
                "逐个点「测试连通」确认无误后保存。",
            ],
            action_tab="settings",
        )

    # 4. Network / Timeout / Proxy / SSL
    if any(k in low for k in ("timed out", "timeout", "connection error", "connecterror", "apiconnectionerror", "ssl", "proxy", "winerror 100", "getaddrinfo failed")):
        return _pack(
            "NETWORK_TIMEOUT",
            "网络连接超时或代理异常",
            "无法稳定连接到模型 API 服务器，常见于网络波动、代理端口未开启或单次长文本推理耗时过长。",
            [
                "检查本地网络或代理软件是否正常运行，并确认 Base URL 可访问。",
                "如果是偶发网络波动，保持页面打开，等待倒计时结束后系统会自动从断点续跑。",
                "若某局语音特别长导致超时，可尝试换用响应更快的模型。",
            ],
            action_tab="settings",
        )

    # 5. Missing FunASR / PyTorch dependency
    if any(k in low for k in ("no module named 'funasr'", "no module named 'torch'", "no module named 'modelscope'")):
        return _pack(
            "MISSING_FUNASR",
            "未安装本地 FunASR 语音识别依赖",
            "当前配置选择了本地 FunASR 语音转写，但你安装的是「极速轻量版」，尚未下载 PyTorch 与 FunASR。",
            [
                "方案 A（推荐无独显）：前往「模型与渲染设置」，将语音转写后端改为 openai_whisper 走云端转写。",
                "方案 B（免费离线）：双击项目目录中的「配置环境.bat」，选择「本地 CPU 版」或「NVIDIA GPU 满血版」一键补装。",
            ],
            action_tab="settings",
        )

    # 6. CUDA Out of Memory
    if "cuda out of memory" in low or ("cuda" in low and "out of memory" in low):
        return _pack(
            "CUDA_OOM",
            "显卡显存不足 (CUDA OOM)",
            "本地 GPU 语音识别时显存被其他程序（如游戏、录屏软件或浏览器）占满。",
            [
                "关闭正在运行的游戏或其他占用显存的程序后重试。",
                "或者前往「模型与渲染设置」，将「本地设备」从 cuda:0 改为 cpu（会稍慢但不占显存）。",
            ],
            action_tab="settings",
        )

    # 7. FFmpeg OOM / Filter / Render Failure
    if "ffmpeg" in low or "conversion failed" in low or "cannot allocate memory" in low:
        if "cannot allocate memory" in low or "-12" in low:
            return _pack(
                "FFMPEG_OOM",
                "FFmpeg 渲染时系统内存不足",
                "高分辨率（1080p）长片段拼接与特效处理占用了过多系统内存。",
                [
                    "关闭占内存较大的后台程序（如多个浏览器标签/游戏）后重试。",
                    "或者在「模型与渲染设置」中暂时关闭部分特效后，选择「仅 Stage 4」重新渲染。",
                ],
                action_tab="settings",
            )
        return _pack(
            "FFMPEG_RENDER_ERROR",
            "FFmpeg 视频渲染失败",
            "FFmpeg 在拼接片段、烧录字幕或混音时遇到异常参数或文件占用问题。",
            [
                "确认原始录屏文件未被移动、删除，且输出目录（outputs/）中的旧 MP4 未被播放器占用锁定。",
                "展开下方「查看日志」复制完整报错，若持续复现可附带 cache/_job_logs/ 里的日志文件提交 GitHub Issue。",
            ],
            action_tab="",
        )

    # 8. Missing Video / File Access
    if any(k in low for k in ("无法打开视频", "找不到本地视频", "filenotfounderror", "permission denied", "no such file")):
        return _pack(
            "FILE_ACCESS_ERROR",
            "找不到视频或文件无访问权限",
            "指定的本地录屏路径不存在、已被移动/重命名，或目标输出文件正被其他程序占用。",
            [
                "核对录屏路径是否完整正确（可在资源管理器选中视频按 Ctrl+Shift+C 复制路径）。",
                "确保没有用剪辑软件/播放器正打开着 outputs/ 里的同名成片文件。",
            ],
            action_tab="workspace",
        )

    # 9. LLM JSON / Schema Drift
    if any(k in low for k in ("jsondecodeerror", "validationerror", "未返回合法 json", "expecting value")):
        return _pack(
            "LLM_JSON_ERROR",
            "大模型返回格式不符合 JSON 规范",
            "所选模型在本次推理中输出了残缺或带有多余解释文字的 JSON，导致编导/剧情图谱解析失败。",
            [
                "直接等待自动重试或点「从失败处断点续跑」（偶发格式抖动重试一次通常即可通过）。",
                "若频繁出现，建议在「模型与渲染设置」将 Analyst / Director 换用指令遵循更稳的模型（如 DeepSeek-Chat / GPT-4o / Gemini）。",
            ],
            action_tab="settings",
        )

    # Default fallback
    brief = re.sub(r"\s+", " ", raw)[:160] or "发生未知运行异常"
    return _pack(
        "UNKNOWN_ERROR",
        f"运行异常：{brief[:48]}",
        brief,
        [
            "点击顶部「查看日志」查看出错前的具体阶段与上下文信息。",
            "检查网络与「模型与渲染设置」后，可点击「从失败处断点续跑」跳过已完成阶段继续运行。",
        ],
        action_tab="",
    )
