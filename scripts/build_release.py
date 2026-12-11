from __future__ import annotations

import argparse
import re
import shutil
import sys
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Iterable, List, Optional, Set

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Top-level files & directories always included in a clean release package
INCLUDE_FILES = [
    "启动剪辑师.bat",
    "配置环境.bat",
    "start.sh",
    "run_web.py",
    "cli.py",
    "requirements.txt",
    "README.md",
    "使用说明书.md",
    "LICENSE",
    ".gitignore",
    "scripts/setup_wizard.py",
]

INCLUDE_DIRS = [
    "src",
    "skills",
    "docs/screenshots",
]

AUDIO_ASSET_EXTS: Set[str] = {".mp3", ".wav", ".ogg", ".flac", ".m4a", ".aac"}

EXCLUDE_DIR_NAMES: Set[str] = {
    "__pycache__",
    ".pytest_cache",
    ".git",
    "cache",
    "outputs",
    "dist",
    "node_modules",
}

EXCLUDE_EXTS: Set[str] = {".pyc", ".pyo", ".pyd", ".log"}

_SECRET_PATTERNS = [
    re.compile(r"sk-[A-Za-z0-9._-]{16,}"),
]


def _iter_dir_files(base_dir: Path) -> Iterable[Path]:
    for p in sorted(base_dir.rglob("*")):
        if not p.is_file():
            continue
        if any(part in EXCLUDE_DIR_NAMES for part in p.parts):
            continue
        if p.suffix.lower() in EXCLUDE_EXTS:
            continue
        yield p


def _assert_no_leaked_secrets(text: str, arcname: str) -> None:
    for pat in _SECRET_PATTERNS:
        if pat.search(text):
            raise RuntimeError(f"安全拦截：检测到疑似明文 API Key，已中止打包 ({arcname})")


def build_audio_pack_zip(out_dir: Path, version: str = "v1.0") -> Optional[Path]:
    """Build a standalone optional audio pack ZIP (assets/bgm + assets/sfx + CREDITS.md)."""
    assets_dir = PROJECT_ROOT / "assets"
    if not assets_dir.exists():
        return None
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = out_dir / f"AU-Studio-Audio-Pack-{version}.zip"
    written = 0
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for f in _iter_dir_files(assets_dir):
            rel = f.relative_to(PROJECT_ROOT).as_posix()
            zf.write(f, rel)
            written += 1
    if written == 0:
        zip_path.unlink(missing_ok=True)
        return None
    print(f"[OK] 已生成独立可选音频包：{zip_path}（共 {written} 个文件，{zip_path.stat().st_size / (1024 * 1024):.2f} MB）")
    return zip_path


def build_release_zip(
    out_dir: Path,
    version: str = "v1.0",
    keep_crew: bool = False,
    include_venv: bool = False,
    include_assets: bool = False,
) -> Path:
    """Build a sanitized, ready-to-share ZIP archive of Among Us AI Clipper."""
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d")
    flavor = "portable" if include_venv else ("crew" if keep_crew else "lite")
    zip_name = f"AmongUs-AI-Clipper-{version}-{flavor}-{stamp}.zip"
    zip_path = out_dir / zip_name

    settings_example = PROJECT_ROOT / "config" / "settings.example.yaml"
    crew_example = PROJECT_ROOT / "config" / "crew_profile.example.yaml"
    crew_real = PROJECT_ROOT / "config" / "crew_profile.yaml"

    if not settings_example.exists():
        raise FileNotFoundError(f"缺少脱敏模板文件: {settings_example}")
    if not crew_example.exists():
        raise FileNotFoundError(f"缺少车队模板文件: {crew_example}")

    root_prefix = f"AmongUs-AI-Clipper-{version}"
    written_files: List[str] = []

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        # 1. Always write sanitized settings.example.yaml -> config/settings.yaml AND config/settings.example.yaml
        settings_txt = settings_example.read_text(encoding="utf-8")
        _assert_no_leaked_secrets(settings_txt, "config/settings.yaml")
        zf.writestr(f"{root_prefix}/config/settings.example.yaml", settings_txt)
        zf.writestr(f"{root_prefix}/config/settings.yaml", settings_txt)
        written_files.extend(["config/settings.example.yaml", "config/settings.yaml"])

        # 2. Write crew_profile.yaml (example template by default, or real crew roster if --keep-crew)
        crew_ex_txt = crew_example.read_text(encoding="utf-8")
        zf.writestr(f"{root_prefix}/config/crew_profile.example.yaml", crew_ex_txt)
        crew_target_txt = (crew_real.read_text(encoding="utf-8") if (keep_crew and crew_real.exists()) else crew_ex_txt)
        _assert_no_leaked_secrets(crew_target_txt, "config/crew_profile.yaml")
        zf.writestr(f"{root_prefix}/config/crew_profile.yaml", crew_target_txt)
        written_files.extend(["config/crew_profile.example.yaml", "config/crew_profile.yaml"])

        # 3. Root files
        for rel in INCLUDE_FILES:
            src_f = PROJECT_ROOT / rel
            if src_f.exists():
                if src_f.suffix.lower() in (".py", ".yaml", ".yml", ".md", ".bat", ".txt", ".json"):
                    raw_txt = src_f.read_text(encoding="utf-8", errors="ignore")
                    _assert_no_leaked_secrets(raw_txt, rel)
                    if src_f.suffix.lower() == ".bat":
                        # Always enforce Windows CRLF on .bat files so cmd.exe never flash-exits!
                        crlf_bytes = raw_txt.replace("\r\n", "\n").replace("\n", "\r\n").encode("utf-8")
                        zf.writestr(f"{root_prefix}/{rel}", crlf_bytes)
                        written_files.append(rel)
                        continue
                zf.write(src_f, f"{root_prefix}/{rel}")
                written_files.append(rel)

        # 4. Source, skills, docs directories
        for dname in INCLUDE_DIRS:
            dpath = PROJECT_ROOT / dname
            if not dpath.exists():
                continue
            for f in _iter_dir_files(dpath):
                rel = f.relative_to(PROJECT_ROOT).as_posix()
                if f.suffix.lower() in (".py", ".yaml", ".yml", ".md", ".html", ".json"):
                    _assert_no_leaked_secrets(f.read_text(encoding="utf-8", errors="ignore"), rel)
                zf.write(f, f"{root_prefix}/{rel}")
                written_files.append(rel)

        # 4b. Assets directory: include docs/README always; bundle audio binaries ONLY if --include-assets
        assets_dir = PROJECT_ROOT / "assets"
        if assets_dir.exists():
            for f in _iter_dir_files(assets_dir):
                if (not include_assets) and f.suffix.lower() in AUDIO_ASSET_EXTS:
                    continue
                rel = f.relative_to(PROJECT_ROOT).as_posix()
                zf.write(f, f"{root_prefix}/{rel}")
                written_files.append(rel)

        # 5. Optional: bundle .venv for zero-setup portable distribution
        if include_venv:
            venv_dir = PROJECT_ROOT / ".venv"
            if not venv_dir.exists():
                raise FileNotFoundError("开启 --include-venv 需要当前目录存在 .venv 虚拟环境")
            for f in _iter_dir_files(venv_dir):
                rel = f.relative_to(PROJECT_ROOT).as_posix()
                zf.write(f, f"{root_prefix}/{rel}")
                written_files.append(rel)

    print(f"[OK] 已生成脱敏分发包：{zip_path}（共 {len(written_files)} 个文件，{zip_path.stat().st_size / (1024 * 1024):.2f} MB）")
    return zip_path


def stage_release_dir(
    stage_dir: Path,
    keep_crew: bool = False,
    include_assets: bool = False,
) -> List[str]:
    """Populate a clean, secret-checked staging directory (used by Inno Setup to compile Setup.exe)."""
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)

    settings_example = PROJECT_ROOT / "config" / "settings.example.yaml"
    crew_example = PROJECT_ROOT / "config" / "crew_profile.example.yaml"
    crew_real = PROJECT_ROOT / "config" / "crew_profile.yaml"

    written: List[str] = []
    (stage_dir / "config").mkdir(parents=True, exist_ok=True)

    settings_txt = settings_example.read_text(encoding="utf-8")
    _assert_no_leaked_secrets(settings_txt, "config/settings.yaml")
    (stage_dir / "config" / "settings.example.yaml").write_text(settings_txt, encoding="utf-8")
    (stage_dir / "config" / "settings.yaml").write_text(settings_txt, encoding="utf-8")
    written.extend(["config/settings.example.yaml", "config/settings.yaml"])

    crew_ex_txt = crew_example.read_text(encoding="utf-8")
    (stage_dir / "config" / "crew_profile.example.yaml").write_text(crew_ex_txt, encoding="utf-8")
    crew_target_txt = crew_real.read_text(encoding="utf-8") if (keep_crew and crew_real.exists()) else crew_ex_txt
    _assert_no_leaked_secrets(crew_target_txt, "config/crew_profile.yaml")
    (stage_dir / "config" / "crew_profile.yaml").write_text(crew_target_txt, encoding="utf-8")
    written.extend(["config/crew_profile.example.yaml", "config/crew_profile.yaml"])

    for rel in INCLUDE_FILES:
        src_f = PROJECT_ROOT / rel
        if src_f.exists():
            dst = stage_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            if src_f.suffix.lower() in (".py", ".yaml", ".yml", ".md", ".bat", ".txt", ".json"):
                raw_txt = src_f.read_text(encoding="utf-8", errors="ignore")
                _assert_no_leaked_secrets(raw_txt, rel)
                if src_f.suffix.lower() == ".bat":
                    dst.write_bytes(raw_txt.replace("\r\n", "\n").replace("\n", "\r\n").encode("utf-8"))
                    written.append(rel)
                    continue
            shutil.copy2(src_f, dst)
            written.append(rel)

    for dname in INCLUDE_DIRS:
        dpath = PROJECT_ROOT / dname
        if not dpath.exists():
            continue
        for f in _iter_dir_files(dpath):
            rel = f.relative_to(PROJECT_ROOT).as_posix()
            if f.suffix.lower() in (".py", ".yaml", ".yml", ".md", ".html", ".json"):
                _assert_no_leaked_secrets(f.read_text(encoding="utf-8", errors="ignore"), rel)
            dst = stage_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dst)
            written.append(rel)

    # Create clean empty bgm/sfx directories & copy README/CREDITS (bundle audio files only if --include-assets)
    for sub in ("bgm/fastforward", "bgm/suspense", "bgm/comedy", "bgm/climax", "sfx/whoosh", "sfx/boom", "sfx/ding", "sfx/slap", "sfx/clown"):
        (stage_dir / "assets" / sub).mkdir(parents=True, exist_ok=True)
    assets_dir = PROJECT_ROOT / "assets"
    if assets_dir.exists():
        for f in _iter_dir_files(assets_dir):
            if (not include_assets) and f.suffix.lower() in AUDIO_ASSET_EXTS:
                continue
            rel = f.relative_to(PROJECT_ROOT).as_posix()
            dst = stage_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dst)
            written.append(rel)

    print(f"[OK] 已生成脱敏暂存目录：{stage_dir}（共 {len(written)} 个文件）")
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="打包 Among Us AI 智能切片剪辑师脱敏分发包")
    parser.add_argument("--version", default="v1.0", help="发布版本号，如 v1.0")
    parser.add_argument("--out-dir", default=str(PROJECT_ROOT / "dist"), help="输出目录，默认 dist/")
    parser.add_argument("--keep-crew", action="store_true", help="保留当前车队花名册（仍会 100% 清空 API Key）")
    parser.add_argument("--include-venv", action="store_true", help="将本地 .venv 一并打包为免环境便携版")
    parser.add_argument("--include-assets", action="store_true", help="将 42MB 音频素材一并打入主包（默认分离为独立可选音频包）")
    parser.add_argument("--stage-dir", default="", help="可选：额外导出脱敏目录供 Inno Setup 构建 Setup.exe")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    build_release_zip(
        out_dir=out_dir,
        version=args.version,
        keep_crew=args.keep_crew,
        include_venv=args.include_venv,
        include_assets=args.include_assets,
    )
    build_audio_pack_zip(out_dir=out_dir, version=args.version)
    if args.stage_dir:
        stage_release_dir(Path(args.stage_dir), keep_crew=args.keep_crew, include_assets=args.include_assets)


if __name__ == "__main__":
    main()
