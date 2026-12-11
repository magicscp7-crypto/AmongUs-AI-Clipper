from __future__ import annotations

import shutil
import tempfile
import zipfile
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import httpx

from src.core.config import AppSettings
from src.core.version import DEFAULT_GITHUB_REPO

AUDIO_EXTS = {".mp3", ".wav", ".ogg", ".flac", ".m4a", ".aac"}
ALLOWED_BGM_SUBDIRS = ("fastforward", "suspense", "comedy", "climax")
ALLOWED_SFX_SUBDIRS = ("whoosh", "boom", "ding", "slap", "clown")

# Public GitHub download proxy prefixes for Mainland China fallback
GITHUB_MIRROR_PREFIXES = (
    "",
    "https://gh-proxy.com/",
    "https://mirror.ghproxy.com/",
)


def count_local_audio_files(assets_root: Path) -> Tuple[int, int]:
    """Return (bgm_count, sfx_count) currently present under assets/."""
    bgm_count = 0
    sfx_count = 0
    bgm_dir = assets_root / "bgm"
    sfx_dir = assets_root / "sfx"
    if bgm_dir.exists():
        bgm_count = sum(1 for p in bgm_dir.rglob("*") if p.is_file() and p.suffix.lower() in AUDIO_EXTS)
    if sfx_dir.exists():
        sfx_count = sum(1 for p in sfx_dir.rglob("*") if p.is_file() and p.suffix.lower() in AUDIO_EXTS)
    return bgm_count, sfx_count


def ensure_asset_subdirs(assets_root: Path) -> None:
    """Ensure all standard bgm/ and sfx/ subdirectories exist."""
    for sub in ALLOWED_BGM_SUBDIRS:
        (assets_root / "bgm" / sub).mkdir(parents=True, exist_ok=True)
    for sub in ALLOWED_SFX_SUBDIRS:
        (assets_root / "sfx" / sub).mkdir(parents=True, exist_ok=True)


def resolve_audio_pack_url(repo: str = DEFAULT_GITHUB_REPO, timeout: float = 12.0) -> Tuple[Optional[str], str]:
    """Query GitHub latest release API to find the AU-Studio-Audio-Pack-*.zip asset URL."""
    api_url = f"https://api.github.com/repos/{repo}/releases/latest"
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "AU-Studio-Assets-Downloader"}
    try:
        with httpx.Client(timeout=timeout, follow_redirects=True) as client:
            resp = client.get(api_url, headers=headers)
            if resp.status_code != 200:
                return None, f"GitHub API 返回 HTTP {resp.status_code}"
            data = resp.json()
            for asset in data.get("assets") or []:
                name = str(asset.get("name") or "")
                url = str(asset.get("browser_download_url") or "")
                if name.lower().startswith("au-studio-audio-pack") and name.lower().endswith(".zip") and url:
                    return url, str(data.get("tag_name") or "")
            return None, "最新 Release 中未找到 AU-Studio-Audio-Pack-*.zip"
    except Exception as exc:
        return None, f"查询 GitHub Release 失败：{exc}"


def extract_audio_pack_zip(zip_path: Path, assets_root: Path) -> int:
    """Safely extract only bgm/*, sfx/*, CREDITS.md, README.md from an audio pack ZIP into assets_root."""
    ensure_asset_subdirs(assets_root)
    resolved_root = assets_root.resolve()
    extracted = 0
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            parts = [p for p in Path(info.filename).parts if p not in ("", ".")]
            if not parts or ".." in parts:
                continue
            # Strip optional leading "assets/" prefix
            if parts[0].lower() == "assets":
                parts = parts[1:]
            if not parts:
                continue
            # Only allow bgm/<sub|file>, sfx/<sub|file>, CREDITS.md, README.md
            top = parts[0].lower()
            if top in ("bgm", "sfx"):
                if Path(parts[-1]).suffix.lower() not in AUDIO_EXTS:
                    continue
            elif len(parts) == 1 and parts[0] in ("CREDITS.md", "README.md"):
                pass
            else:
                continue

            target = (resolved_root / Path(*parts)).resolve()
            try:
                target.relative_to(resolved_root)
            except ValueError:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            extracted += 1
    return extracted


def download_official_audio_pack(
    settings: AppSettings,
    progress_cb: Optional[Callable[[str, float], None]] = None,
) -> Dict[str, object]:
    """Download and extract the optional official royalty-free BGM & SFX pack from GitHub Releases."""
    repo = (settings.update.github_repo or DEFAULT_GITHUB_REPO).strip() or DEFAULT_GITHUB_REPO
    assets_root = settings.paths.resolve(settings.paths.assets_dir)
    ensure_asset_subdirs(assets_root)

    if progress_cb:
        progress_cb("正在查询最新官方免版权音频素材包...", 0.05)

    dl_url, tag_or_err = resolve_audio_pack_url(repo)
    if not dl_url:
        return {"ok": False, "error": tag_or_err, "extracted": 0}

    tmp_dir = Path(tempfile.mkdtemp(prefix="au_audio_pack_"))
    zip_path = tmp_dir / "audio_pack.zip"
    last_err = ""

    try:
        downloaded = False
        for idx, prefix in enumerate(GITHUB_MIRROR_PREFIXES):
            url = f"{prefix}{dl_url}" if prefix else dl_url
            label = "GitHub 直连" if not prefix else f"加速镜像 #{idx}"
            if progress_cb:
                progress_cb(f"正在通过 {label} 下载官方音频素材包 ({tag_or_err})...", 0.12)
            try:
                with httpx.Client(timeout=180.0, follow_redirects=True) as client:
                    with client.stream("GET", url, headers={"User-Agent": "AU-Studio-Assets-Downloader"}) as resp:
                        if resp.status_code != 200:
                            last_err = f"{label} 返回 HTTP {resp.status_code}"
                            continue
                        total = int(resp.headers.get("content-length") or 0)
                        got = 0
                        with zip_path.open("wb") as fh:
                            for chunk in resp.iter_bytes(chunk_size=131072):
                                fh.write(chunk)
                                got += len(chunk)
                                if progress_cb and total > 0:
                                    pct = 0.12 + 0.73 * min(1.0, got / total)
                                    mb_got = got / (1024 * 1024)
                                    mb_tot = total / (1024 * 1024)
                                    progress_cb(f"正在下载官方音频包：{mb_got:.1f} / {mb_tot:.1f} MB", pct)
                if zip_path.exists() and zip_path.stat().st_size > 1024:
                    downloaded = True
                    break
            except Exception as exc:
                last_err = f"{label} 下载失败：{exc}"

        if not downloaded:
            return {"ok": False, "error": last_err or "下载失败，请检查网络连接", "extracted": 0}

        if progress_cb:
            progress_cb("正在解压 BGM 与 SFX 到 assets 目录...", 0.88)
        extracted = extract_audio_pack_zip(zip_path, assets_root)
        bgm_n, sfx_n = count_local_audio_files(assets_root)
        if progress_cb:
            progress_cb(f"官方音频包安装完成：共 {bgm_n} 首 BGM + {sfx_n} 个音效！", 1.0)
        return {
            "ok": True,
            "tag": tag_or_err,
            "extracted": extracted,
            "bgm_count": bgm_n,
            "sfx_count": sfx_n,
        }
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
