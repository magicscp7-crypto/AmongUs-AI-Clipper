from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

from src.core.config import AppSettings, PROJECT_ROOT
from src.core.version import APP_VERSION, DEFAULT_GITHUB_REPO

ProgressCallback = Optional[Callable[[str, float], None]]

# Paths strictly preserved during ZIP in-place update (never overwritten!)
_PRESERVE_REL_PATHS = {
    "config/settings.yaml",
    "config/crew_profile.yaml",
}
_PRESERVE_TOP_DIRS = {
    ".venv",
    "venv",
    "cache",
    "outputs",
    "dist",
    ".git",
    "assets",
}


def parse_semver(ver: str) -> Tuple[int, ...]:
    cleaned = (ver or "").strip().lstrip("vV")
    nums = [int(x) for x in re.findall(r"\d+", cleaned)]
    return tuple(nums[:4]) if nums else (0, 0, 0)


def is_newer_version(latest: str, current: str) -> bool:
    a = parse_semver(latest)
    b = parse_semver(current)
    max_len = max(len(a), len(b))
    a_pad = a + (0,) * (max_len - len(a))
    b_pad = b + (0,) * (max_len - len(b))
    return a_pad > b_pad


def resolve_github_repo(settings: AppSettings) -> str:
    raw = (settings.web.github_repo or DEFAULT_GITHUB_REPO or "").strip()
    raw = re.sub(r"^https?://github\.com/", "", raw, flags=re.IGNORECASE)
    raw = re.sub(r"\.git$", "", raw, flags=re.IGNORECASE)
    return raw.strip("/")


def detect_install_mode(root: Path = PROJECT_ROOT) -> str:
    return "git" if (root / ".git").exists() else "zip"


def check_for_updates(settings: AppSettings, timeout: float = 6.0) -> Dict[str, Any]:
    """Query GitHub Releases API for newer versions without blocking or throwing on offline environments."""
    repo = resolve_github_repo(settings)
    install_mode = detect_install_mode()
    base_info: Dict[str, Any] = {
        "configured": bool(repo),
        "repo": repo,
        "current_version": APP_VERSION,
        "latest_version": APP_VERSION,
        "has_update": False,
        "release_url": f"https://github.com/{repo}/releases" if repo else "",
        "release_notes": "",
        "download_url": "",
        "install_mode": install_mode,
        "error": "",
    }
    if not repo:
        return base_info

    api_url = f"https://api.github.com/repos/{repo}/releases/latest"
    req = urllib.request.Request(
        api_url,
        headers={
            "User-Agent": f"AU-Studio/{APP_VERSION}",
            "Accept": "application/vnd.github+json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        base_info["error"] = f"无法连接 GitHub 检查更新：{exc}"
        return base_info

    tag = str(data.get("tag_name") or data.get("name") or "").strip()
    latest = tag.lstrip("vV") or APP_VERSION
    release_url = str(data.get("html_url") or base_info["release_url"])
    notes = str(data.get("body") or "").strip()

    # Prefer attached lite .zip asset if present, else fallback to GitHub zipball_url
    download_url = ""
    for asset in data.get("assets") or []:
        aname = str(asset.get("name") or "").lower()
        if aname.endswith(".zip") and "portable" not in aname:
            download_url = str(asset.get("browser_download_url") or "")
            break
    if not download_url:
        download_url = str(data.get("zipball_url") or "")

    base_info.update(
        {
            "latest_version": latest,
            "has_update": is_newer_version(latest, APP_VERSION),
            "release_url": release_url,
            "release_notes": notes[:2000],
            "download_url": download_url,
        }
    )
    return base_info


def apply_zip_update_from_archive(
    zip_path: Path,
    target_root: Path,
    progress_cb: ProgressCallback = None,
) -> int:
    """Safely extract updated code/skills/scripts from a release ZIP into target_root,
    strictly preserving user configs (settings.yaml, crew_profile.yaml), .venv, cache, outputs, and assets.
    """
    updated_count = 0
    with tempfile.TemporaryDirectory(prefix="au_update_") as tmp_str:
        tmp_dir = Path(tmp_str)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(tmp_dir)

        # Unwrap single top-level folder (standard for GitHub zipball & build_release.py)
        entries = [p for p in tmp_dir.iterdir()]
        src_root = entries[0] if (len(entries) == 1 and entries[0].is_dir()) else tmp_dir

        files = [p for p in src_root.rglob("*") if p.is_file()]
        total = max(1, len(files))
        for idx, src_file in enumerate(files, start=1):
            rel = src_file.relative_to(src_root).as_posix()
            top = rel.split("/", 1)[0]
            if top in _PRESERVE_TOP_DIRS or rel in _PRESERVE_REL_PATHS:
                continue
            dst_file = target_root / rel
            dst_file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_file, dst_file)
            updated_count += 1
            if progress_cb and idx % 20 == 0:
                progress_cb(f"正在更新文件 ({idx}/{total})...", 0.55 + 0.4 * (idx / total))

    return updated_count


def apply_update(
    settings: AppSettings,
    target_root: Path = PROJECT_ROOT,
    progress_cb: ProgressCallback = None,
) -> Dict[str, Any]:
    """Perform safe in-place update via git pull (for git clones) or release ZIP overlay (for ZIP users)."""
    mode = detect_install_mode(target_root)
    if mode == "git":
        if progress_cb:
            progress_cb("检测到 Git 仓库，正在执行 git pull --ff-only 拉取最新代码...", 0.35)
        proc = subprocess.run(
            ["git", "pull", "--ff-only"],
            cwd=str(target_root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if proc.returncode != 0:
            raise RuntimeError(f"git pull 失败（可能存在本地未提交修改）：{proc.stderr.strip() or proc.stdout.strip()}")
        if progress_cb:
            progress_cb("Git 代码已更新完成，请重启剪辑师生效！", 1.0)
        return {"mode": "git", "message": proc.stdout.strip() or "已通过 Git 更新到最新版本，请重启服务生效。"}

    info = check_for_updates(settings)
    if not info.get("configured"):
        raise RuntimeError("尚未配置 GitHub 更新仓库地址（github_repo）")
    if info.get("error"):
        raise RuntimeError(str(info["error"]))
    dl_url = str(info.get("download_url") or "")
    if not dl_url:
        raise RuntimeError("最新 Release 未提供可下载的 ZIP 更新包")

    mirror = (settings.web.github_mirror or "").strip()
    if mirror and dl_url.startswith("https://"):
        if not mirror.endswith("/"):
            mirror += "/"
        dl_url = mirror + dl_url

    if progress_cb:
        progress_cb(f"正在下载新版本 v{info['latest_version']} 更新包...", 0.2)

    with tempfile.TemporaryDirectory(prefix="au_dl_") as dl_dir:
        zip_path = Path(dl_dir) / "update.zip"
        req = urllib.request.Request(dl_url, headers={"User-Agent": f"AU-Studio/{APP_VERSION}"})
        with urllib.request.urlopen(req, timeout=90) as resp:
            zip_path.write_bytes(resp.read())

        if progress_cb:
            progress_cb("下载完成，正在安全覆盖代码（自动保留你的配置、缓存与成片）...", 0.55)
        count = apply_zip_update_from_archive(zip_path, target_root, progress_cb=progress_cb)

    if progress_cb:
        progress_cb(f"已更新 {count} 个文件至 v{info['latest_version']}，请重启剪辑师生效！", 1.0)
    return {
        "mode": "zip",
        "latest_version": info["latest_version"],
        "updated_files": count,
        "message": f"已安全更新 {count} 个文件至 v{info['latest_version']}（个人配置与成片已完整保留），请重启服务生效！",
    }
