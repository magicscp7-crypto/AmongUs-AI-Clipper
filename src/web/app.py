from __future__ import annotations

import re
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.core.assets_pack import (
    ALLOWED_BGM_SUBDIRS,
    ALLOWED_SFX_SUBDIRS,
    AUDIO_EXTS,
    count_local_audio_files,
    download_official_audio_pack,
    ensure_asset_subdirs,
)
from src.core.cache import CacheManager
from src.core.config import (
    AppSettings,
    CrewProfile,
    load_crew_profile,
    load_settings,
    save_crew_profile,
    save_settings,
)
from src.core.diagnostics import diagnose_exception
from src.core.updater import apply_update, check_for_updates
from src.core.version import APP_VERSION
from src.core.models import (
    MatchAudioResult,
    MatchEDL,
    MatchIndexFile,
    MatchRenderResult,
    MatchVisionResult,
    StoryGraph,
)
from src.llm.skill_loader import SkillLoader
from src.pipeline.orchestrator import run_match_pipeline
from src.pipeline.stage0_segment import run_quick_preview_matches, run_stage0_segment
from src.pipeline.stage4_render import scan_audio_assets

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(title="Among Us AI 智能切片剪辑师", version="1.0.0")
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# In-memory background job registry
_JOBS: Dict[str, Dict[str, Any]] = {}
_JOB_CANCEL_EVENTS: Dict[str, threading.Event] = {}
_JOBS_LOCK = threading.Lock()


class JobCancelledError(Exception):
    """Raised when the user cancels a running background job."""


def _create_job(title: str) -> tuple[str, threading.Event]:
    job_id = uuid.uuid4().hex[:10]
    cancel_evt = threading.Event()
    ts = datetime.now().strftime("%H:%M:%S")
    with _JOBS_LOCK:
        _JOBS[job_id] = {
            "job_id": job_id,
            "title": title,
            "status": "running",
            "progress": 0.0,
            "message": "任务已启动...",
            "logs": [f"[{ts}] {title} — 任务已启动"],
            "created_at": time.time(),
            "result": None,
            "error": None,
        }
        _JOB_CANCEL_EVENTS[job_id] = cancel_evt
    return job_id, cancel_evt


def _append_job_log_disk(job_id: str, line: str) -> None:
    try:
        s = load_settings()
        log_dir = s.paths.resolve(s.paths.cache_dir) / "_job_logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        with (log_dir / f"{job_id}.log").open("a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:
        pass


def _update_job(job_id: str, **kwargs: Any) -> None:
    log_line: Optional[str] = None
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if not job:
            return
        msg = kwargs.get("message")
        if isinstance(msg, str) and msg.strip():
            prev_msg = job.get("message", "")
            # Avoid flooding logs with every 1-second retry countdown tick (log every 15s or on distinct messages)
            is_countdown = "后自动断点重试" in msg
            should_log = (msg != prev_msg) and (
                (not is_countdown) or (":00 后自动断点重试" in msg) or (":30 后自动断点重试" in msg) or ("将在 00:05" in msg)
            )
            if should_log:
                ts = datetime.now().strftime("%H:%M:%S")
                pct = kwargs.get("progress", job.get("progress", 0.0))
                log_line = f"[{ts}] [{int(round(float(pct) * 100)):3d}%] {msg}"
                logs = job.setdefault("logs", [])
                logs.append(log_line)
                if len(logs) > 500:
                    del logs[: len(logs) - 500]
        job.update(kwargs)
    if log_line:
        _append_job_log_disk(job_id, log_line)


class SegmentRequest(BaseModel):
    video_path: str
    force: bool = False


class RunMatchesRequest(BaseModel):
    match_ids: List[str]
    from_stage: int = 1
    force: bool = False
    editing_styles: Dict[str, str] = {}


class RawYamlPayload(BaseModel):
    content: str


class SkillUpdatePayload(BaseModel):
    content: str


class TestLLMRequest(BaseModel):
    base_url: str
    api_key: str
    model: str


@app.get("/", response_class=HTMLResponse)
def index_page() -> HTMLResponse:
    html_path = STATIC_DIR / "index.html"
    if not html_path.exists():
        return HTMLResponse("<h1>Web UI static/index.html missing</h1>", status_code=500)
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.get("/api/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.get("/api/videos")
def list_videos() -> List[Dict[str, Any]]:
    settings = load_settings()
    dummy_cache = CacheManager(settings, "_tmp")
    return dummy_cache.list_cached_videos()


@app.post("/api/segment")
def start_segment(req: SegmentRequest) -> Dict[str, str]:
    p = Path(req.video_path.strip().strip('"'))
    if not p.exists():
        raise HTTPException(status_code=400, detail=f"找不到本地视频文件：{p}")

    job_id, cancel_evt = _create_job(f"拆局扫描：{p.name}")

    def _worker() -> None:
        try:
            settings = load_settings()

            def _cb(msg: str, pct: float) -> None:
                if cancel_evt.is_set():
                    raise JobCancelledError("用户手动停止了拆局扫描")
                _update_job(job_id, message=msg, progress=round(pct, 3))

            idx = run_stage0_segment(
                p,
                settings,
                force=req.force,
                progress_cb=_cb,
            )
            _update_job(
                job_id,
                status="done",
                progress=1.0,
                message=f"拆局完成，共 {len(idx.matches)} 局",
                result={"video_id": idx.video.video_id, "match_count": len(idx.matches)},
            )
        except JobCancelledError as exc:
            _update_job(job_id, status="cancelled", message=str(exc))
        except Exception as exc:
            diag = diagnose_exception(exc, stage_hint="stage0_segment")
            _update_job(job_id, status="error", error=str(exc), diagnosis=diag, message=f"拆局失败：{diag['title']}")

    threading.Thread(target=_worker, daemon=True).start()
    return {"job_id": job_id}


@app.get("/api/videos/{video_id}/matches")
def get_video_matches(video_id: str) -> Dict[str, Any]:
    settings = load_settings()
    cache = CacheManager(settings, video_id)
    idx = cache.load_model("matches.json", MatchIndexFile)
    if idx is None:
        raise HTTPException(status_code=404, detail="未找到该视频的拆局缓存")

    matches_out = []
    for m in idx.matches:
        d = m.model_dump()
        d["stage_status"] = cache.stage_status(m.match_id)
        if m.thumbnail_path and Path(m.thumbnail_path).exists():
            d["thumbnail_url"] = f"/api/media/thumbnail/{video_id}/{Path(m.thumbnail_path).name}"
        else:
            d["thumbnail_url"] = None
        if m.summary_thumbnail_path and Path(m.summary_thumbnail_path).exists():
            d["summary_thumbnail_url"] = f"/api/media/thumbnail/{video_id}/{Path(m.summary_thumbnail_path).name}"
        else:
            d["summary_thumbnail_url"] = None
        matches_out.append(d)

    return {"video": idx.video.model_dump(), "matches": matches_out}


class PreviewMatchesRequest(BaseModel):
    match_ids: List[str]


@app.post("/api/videos/{video_id}/matches/preview")
def preview_matches(video_id: str, req: PreviewMatchesRequest) -> Dict[str, str]:
    settings = load_settings()
    cache = CacheManager(settings, video_id)
    idx = cache.load_model("matches.json", MatchIndexFile)
    if idx is None:
        raise HTTPException(status_code=404, detail="未找到拆局索引")
    if not req.match_ids:
        raise HTTPException(status_code=400, detail="请至少勾选一局对局")

    job_id, cancel_evt = _create_job(f"快速预览身份与结局（{len(req.match_ids)} 局）")

    def _worker() -> None:
        try:
            s = load_settings()

            def _cb(msg: str, pct: float) -> None:
                if cancel_evt.is_set():
                    raise JobCancelledError("已停止快速预览")
                _update_job(job_id, message=msg, progress=round(pct, 3))

            run_quick_preview_matches(idx, req.match_ids, s, progress_cb=_cb)
            _update_job(
                job_id,
                status="done",
                progress=1.0,
                message=f"已完成 {len(req.match_ids)} 局快速预览！",
                result={"video_id": video_id},
            )
        except JobCancelledError as exc:
            _update_job(job_id, status="cancelled", message=str(exc))
        except Exception as exc:
            diag = diagnose_exception(exc, stage_hint="quick_preview")
            _update_job(job_id, status="error", error=str(exc), diagnosis=diag, message=f"快速预览失败：{diag['title']}")

    threading.Thread(target=_worker, daemon=True).start()
    return {"job_id": job_id}


@app.post("/api/videos/{video_id}/matches/run")
def run_matches(video_id: str, req: RunMatchesRequest) -> Dict[str, str]:
    settings = load_settings()
    cache = CacheManager(settings, video_id)
    idx = cache.load_model("matches.json", MatchIndexFile)
    if idx is None:
        raise HTTPException(status_code=404, detail="未找到拆局索引")

    targets = [m for m in idx.matches if m.match_id in req.match_ids]
    if not targets:
        raise HTTPException(status_code=400, detail="请至少勾选一局对局")

    job_id, cancel_evt = _create_job(f"剪辑流水线（{len(targets)} 局，从 Stage {req.from_stage} 起）")
    _update_job(job_id, retry_payload={"video_id": video_id, "match_ids": req.match_ids})

    def _worker() -> None:
        attempt = 0
        while True:
            s = load_settings()
            crew = load_crew_profile(s)
            max_retries = max(0, int(s.web.job_max_retries)) if s.web.job_auto_retry else 0
            retry_interval = max(1, int(s.web.job_retry_interval_sec))
            try:
                total = len(targets)
                done_ids = []
                # On automatic retries, resume from cache (from_stage=1, force=False) to skip already-completed stages!
                cur_from_stage = req.from_stage if attempt == 0 else 1
                cur_force = req.force if attempt == 0 else False

                for i, match in enumerate(targets):
                    if cancel_evt.is_set():
                        raise JobCancelledError(f"已手动停止（已完成 {len(done_ids)}/{total} 局，已跑阶段已保留缓存）")

                    def _cb(msg: str, pct: float, _i: int = i) -> None:
                        if cancel_evt.is_set():
                            raise JobCancelledError(f"已手动停止（已完成 {len(done_ids)}/{total} 局，已跑阶段已保留缓存）")
                        overall = (_i + pct) / max(1, total)
                        retry_tag = f"（第 {attempt}/{max_retries} 次自动重试）" if attempt > 0 else ""
                        _update_job(job_id, message=f"{msg}{retry_tag}", progress=round(overall, 3))

                    override_style = (req.editing_styles.get(match.match_id) or "").strip() or None
                    run_match_pipeline(
                        index_file=idx,
                        match=match,
                        settings=s,
                        crew=crew,
                        from_stage=cur_from_stage,
                        force_from_stage=cur_force,
                        progress_cb=_cb,
                        editing_style_override=override_style,
                    )
                    done_ids.append(match.match_id)

                _update_job(
                    job_id,
                    status="done",
                    progress=1.0,
                    message=f"全部 {len(done_ids)} 局处理并渲染完成！",
                    result={"video_id": video_id, "match_ids": done_ids, "attempts": attempt + 1},
                )
                return
            except JobCancelledError as exc:
                _update_job(job_id, status="cancelled", message=str(exc))
                return
            except Exception as exc:
                diag = diagnose_exception(exc, stage_hint="match_pipeline")
                if attempt < max_retries:
                    attempt += 1
                    err_brief = diag["title"]
                    for rem in range(retry_interval, 0, -1):
                        if cancel_evt.is_set():
                            _update_job(job_id, status="cancelled", message="已在自动重试倒计时期间手动停止任务")
                            return
                        mm, ss = divmod(rem, 60)
                        _update_job(
                            job_id,
                            status="running",
                            error=str(exc),
                            diagnosis=diag,
                            message=f"任务失败（{err_brief}），将在 {mm:02d}:{ss:02d} 后自动断点重试（第 {attempt}/{max_retries} 次）...",
                        )
                        cancel_evt.wait(1.0)
                    _update_job(job_id, diagnosis=None, message=f"正在执行第 {attempt}/{max_retries} 次自动断点重试...")
                    continue
                _update_job(
                    job_id,
                    status="error",
                    error=str(exc),
                    diagnosis=diag,
                    message=f"处理失败（已自动重试 {attempt} 次仍失败）：{diag['title']}" if attempt > 0 else f"处理失败：{diag['title']}",
                )
                return

    threading.Thread(target=_worker, daemon=True).start()
    return {"job_id": job_id}


@app.get("/api/videos/{video_id}/matches/{match_id}/detail")
def get_match_detail(video_id: str, match_id: str) -> Dict[str, Any]:
    settings = load_settings()
    cache = CacheManager(settings, video_id)
    vision = cache.load_model(f"{match_id}/vision_events.json", MatchVisionResult)
    audio = cache.load_model(f"{match_id}/transcript.json", MatchAudioResult)
    story = cache.load_model(f"{match_id}/story_graph.json", StoryGraph)
    story_md = cache.load_text(f"{match_id}/story_graph.md")
    edl = cache.load_model(f"{match_id}/edl.json", MatchEDL)
    render = cache.load_model(f"{match_id}/render_result.json", MatchRenderResult)

    clips_out = []
    if render:
        for c in render.clips:
            cd = c.model_dump()
            cd["video_url"] = f"/api/media/output/{video_id}/{match_id}/{Path(c.output_path).name}"
            cd["subtitle_url"] = f"/api/media/output/{video_id}/{match_id}/{Path(c.subtitle_path).name}"
            clips_out.append(cd)

    return {
        "match_id": match_id,
        "stage_status": cache.stage_status(match_id),
        "vision": vision.model_dump() if vision else None,
        "audio": audio.model_dump() if audio else None,
        "story": story.model_dump() if story else None,
        "story_md": story_md,
        "edl": edl.model_dump() if edl else None,
        "clips": clips_out,
    }


@app.get("/api/jobs")
def list_jobs() -> List[Dict[str, Any]]:
    with _JOBS_LOCK:
        items = sorted(_JOBS.values(), key=lambda x: float(x.get("created_at", 0.0)), reverse=True)
        return [
            {
                "job_id": j["job_id"],
                "title": j["title"],
                "status": j["status"],
                "progress": j["progress"],
                "message": j["message"],
                "log_count": len(j.get("logs") or []),
            }
            for j in items[:20]
        ]


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> Dict[str, Any]:
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="任务不存在")
        out = dict(job)
        out["logs"] = list(job.get("logs") or [])
        return out


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str) -> Dict[str, str]:
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        evt = _JOB_CANCEL_EVENTS.get(job_id)
        if not job or not evt:
            raise HTTPException(status_code=404, detail="任务不存在")
        if job["status"] == "running":
            evt.set()
            job["status"] = "cancelling"
            job["message"] = "正在停止当前任务，等待当前子步骤安全退出..."
    return {"status": "cancelling"}


@app.get("/api/media/thumbnail/{video_id}/{filename}")
def serve_thumbnail(video_id: str, filename: str) -> FileResponse:
    settings = load_settings()
    cache = CacheManager(settings, video_id)
    target = (cache.thumbnails_dir() / filename).resolve()
    if not target.exists() or target.parent != cache.thumbnails_dir().resolve():
        raise HTTPException(status_code=404, detail="缩略图不存在")
    return FileResponse(target, media_type="image/jpeg")


@app.get("/api/media/output/{video_id}/{match_id}/{filename}")
def serve_output_media(video_id: str, match_id: str, filename: str) -> FileResponse:
    settings = load_settings()
    cache = CacheManager(settings, video_id)
    out_dir = cache.match_output_dir(match_id).resolve()
    target = (out_dir / filename).resolve()
    if not target.exists() or target.parent != out_dir:
        raise HTTPException(status_code=404, detail="文件不存在")
    media_type = "video/mp4" if target.suffix.lower() == ".mp4" else "text/plain; charset=utf-8"
    return FileResponse(target, media_type=media_type)


@app.get("/api/settings")
def api_get_settings() -> Dict[str, Any]:
    s = load_settings()
    return s.model_dump()


@app.put("/api/settings")
def api_put_settings(payload: Dict[str, Any]) -> Dict[str, str]:
    try:
        new_s = AppSettings.model_validate(payload)
        save_settings(new_s)
        return {"status": "saved"}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"配置校验失败：{exc}")


@app.post("/api/llm/test")
def api_test_llm(req: TestLLMRequest) -> Dict[str, Any]:
    from openai import OpenAI

    if not req.api_key.strip():
        raise HTTPException(status_code=400, detail="请先填写 API Key")
    try:
        client = OpenAI(base_url=req.base_url.strip(), api_key=req.api_key.strip(), timeout=20)
        resp = client.chat.completions.create(
            model=req.model.strip(),
            messages=[{"role": "user", "content": "回复OK"}],
            max_tokens=16,
        )
        reply = (resp.choices[0].message.content or "").strip()
        return {"ok": True, "reply": reply or "OK"}
    except Exception as exc:
        diag = diagnose_exception(exc, stage_hint="llm_test")
        raise HTTPException(status_code=400, detail=f"{diag['title']} — {diag['reason']}")


@app.get("/api/crew")
def api_get_crew() -> Dict[str, Any]:
    s = load_settings()
    path = s.paths.resolve(s.paths.crew_profile)
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    parsed: Optional[Dict[str, Any]] = None
    try:
        parsed = load_crew_profile(s).model_dump()
    except Exception:
        parsed = None
    return {"path": str(path), "content": text, "parsed": parsed}


@app.put("/api/crew")
def api_put_crew(payload: RawYamlPayload) -> Dict[str, str]:
    try:
        data = yaml.safe_load(payload.content) or {}
        profile = CrewProfile.model_validate(data)
        save_crew_profile(profile)
        return {"status": "saved"}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"车队配置 YAML 校验失败：{exc}")


@app.get("/api/skills")
def api_list_skills() -> List[Dict[str, str]]:
    s = load_settings()
    loader = SkillLoader(s, load_crew_profile(s))
    return loader.list_skills()


@app.put("/api/skills/{skill_name}")
def api_save_skill(skill_name: str, payload: SkillUpdatePayload) -> Dict[str, str]:
    s = load_settings()
    loader = SkillLoader(s, load_crew_profile(s))
    loader.save_skill_md(skill_name, payload.content)
    return {"status": "saved"}


@app.get("/api/assets")
def api_list_assets() -> Dict[str, Any]:
    s = load_settings()
    root = s.paths.resolve(s.paths.assets_dir)
    ensure_asset_subdirs(root)
    data = scan_audio_assets(s)
    bgm_n, sfx_n = count_local_audio_files(root)
    return {
        "assets_dir": str(root),
        "bgm": data["bgm"],
        "sfx": data["sfx"],
        "bgm_count": bgm_n,
        "sfx_count": sfx_n,
    }


@app.post("/api/assets/upload")
async def api_upload_assets(
    kind: str = Form(...),
    subdir: str = Form(...),
    files: List[UploadFile] = File(...),
) -> Dict[str, Any]:
    """Allow users to upload custom BGM or SFX audio files into any category."""
    if kind not in ("bgm", "sfx"):
        raise HTTPException(status_code=400, detail="无效的素材类别（仅支持 bgm 或 sfx）")
    allowed_subs = ALLOWED_BGM_SUBDIRS if kind == "bgm" else ALLOWED_SFX_SUBDIRS
    if subdir not in allowed_subs:
        raise HTTPException(status_code=400, detail=f"无效的子分类：{subdir}")

    s = load_settings()
    assets_root = s.paths.resolve(s.paths.assets_dir).resolve()
    target_dir = (assets_root / kind / subdir).resolve()
    try:
        target_dir.relative_to(assets_root)
    except ValueError:
        raise HTTPException(status_code=403, detail="禁止访问素材目录外的路径")
    target_dir.mkdir(parents=True, exist_ok=True)

    saved: List[str] = []
    skipped: List[str] = []
    for uf in files:
        orig_name = Path(uf.filename or "").name
        ext = Path(orig_name).suffix.lower()
        if ext not in AUDIO_EXTS:
            skipped.append(orig_name or "未知文件")
            continue
        stem = re.sub(r'[\\/:*?"<>|\r\n\t\x00-\x1f]+', "_", Path(orig_name).stem).strip(" .-_")
        if not stem:
            stem = f"custom_{uuid.uuid4().hex[:6]}"
        safe_name = f"{stem[:64]}{ext}"
        dest = (target_dir / safe_name).resolve()
        try:
            dest.relative_to(target_dir)
        except ValueError:
            skipped.append(orig_name)
            continue
        content = await uf.read()
        if not content:
            skipped.append(orig_name)
            continue
        dest.write_bytes(content)
        saved.append(safe_name)

    if not saved and skipped:
        raise HTTPException(
            status_code=400,
            detail=f"未上传成功，仅支持 {', '.join(sorted(AUDIO_EXTS))} 格式音频文件",
        )
    return {"ok": True, "saved": saved, "skipped": skipped}


@app.delete("/api/assets/file/{kind}/{subdir}/{filename}")
def api_delete_asset_audio(kind: str, subdir: str, filename: str) -> Dict[str, Any]:
    if kind not in ("bgm", "sfx"):
        raise HTTPException(status_code=400, detail="无效的素材类别")
    s = load_settings()
    assets_root = s.paths.resolve(s.paths.assets_dir).resolve()
    target = (assets_root / kind / subdir / filename).resolve()
    try:
        target.relative_to(assets_root)
    except ValueError:
        raise HTTPException(status_code=403, detail="禁止访问素材目录外的路径")
    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail="音频素材不存在")
    target.unlink()
    return {"ok": True, "deleted": filename}


@app.post("/api/assets/download-pack")
def api_download_audio_pack() -> Dict[str, str]:
    """Opt-in download of the official royalty-free BGM & SFX pack from GitHub Releases."""
    s = load_settings()
    job_id = _create_job("下载官方免费 BGM 与音效素材包")

    def worker() -> None:
        try:
            _update_job(job_id, status="running", progress=0.05, message="正在连接 GitHub Releases...")
            res = download_official_audio_pack(
                s,
                progress_cb=lambda msg, p: _update_job(job_id, progress=p, message=msg),
            )
            if not res.get("ok"):
                raise RuntimeError(str(res.get("error") or "下载官方音频包失败"))
            _update_job(
                job_id,
                status="done",
                progress=1.0,
                message=f"官方音频包已就绪：{res.get('bgm_count', 0)} 首 BGM + {res.get('sfx_count', 0)} 个音效",
                result=res,
            )
        except Exception as exc:
            _update_job(
                job_id,
                status="error",
                message=f"下载官方音频包失败：{exc}",
                error=str(exc),
            )

    threading.Thread(target=worker, daemon=True).start()
    return {"job_id": job_id}


@app.get("/api/assets/file/{kind}/{subdir}/{filename}")
def serve_asset_audio(kind: str, subdir: str, filename: str) -> FileResponse:
    if kind not in ("bgm", "sfx"):
        raise HTTPException(status_code=400, detail="无效的素材类别")
    s = load_settings()
    assets_root = s.paths.resolve(s.paths.assets_dir).resolve()
    target = (assets_root / kind / subdir / filename).resolve()
    try:
        target.relative_to(assets_root)
    except ValueError:
        raise HTTPException(status_code=403, detail="禁止访问素材目录外的路径")
    if not target.exists() or not target.is_file():
        # Fallback: direct file under assets/sfx/<filename>
        alt = (assets_root / kind / filename).resolve()
        if alt.exists() and alt.is_file():
            try:
                alt.relative_to(assets_root)
                target = alt
            except ValueError:
                raise HTTPException(status_code=403, detail="禁止访问素材目录外的路径")
        else:
            raise HTTPException(status_code=404, detail="音频素材不存在")
    ext = target.suffix.lower()
    mime_map = {
        ".mp3": "audio/mpeg",
        ".wav": "audio/wav",
        ".ogg": "audio/ogg",
        ".flac": "audio/flac",
        ".m4a": "audio/mp4",
        ".aac": "audio/aac",
    }
    return FileResponse(target, media_type=mime_map.get(ext, "application/octet-stream"))


@app.get("/api/update/check")
def api_check_update() -> Dict[str, Any]:
    s = load_settings()
    return check_for_updates(s)


@app.post("/api/update/apply")
def api_apply_update() -> Dict[str, str]:
    job_id, _ = _create_job(f"在线更新 AU Studio（当前 v{APP_VERSION}）")

    def _worker() -> None:
        try:
            s = load_settings()

            def _cb(msg: str, pct: float) -> None:
                _update_job(job_id, message=msg, progress=round(pct, 3))

            res = apply_update(s, progress_cb=_cb)
            _update_job(
                job_id,
                status="done",
                progress=1.0,
                message=str(res.get("message") or "更新完成，请重启剪辑师生效！"),
                result=res,
            )
        except Exception as exc:
            diag = diagnose_exception(exc, stage_hint="update")
            _update_job(job_id, status="error", error=str(exc), diagnosis=diag, message=f"更新失败：{diag['title']}")

    threading.Thread(target=_worker, daemon=True).start()
    return {"job_id": job_id}
