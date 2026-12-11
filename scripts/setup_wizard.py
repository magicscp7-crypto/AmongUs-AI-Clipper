from __future__ import annotations

import argparse
import os
import platform
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PYPI_MIRRORS = {
    "cn": ("国内高速镜像（清华 PyPI）", "https://pypi.tuna.tsinghua.edu.cn/simple"),
    "aliyun": ("国内高速镜像（阿里云）", "https://mirrors.aliyun.com/pypi/simple/"),
    "official": ("PyPI 官方源（海外推荐）", "https://pypi.org/simple"),
}

PYTORCH_CUDA_INDEX = "https://download.pytorch.org/whl/cu121"
PYTORCH_CPU_INDEX = "https://download.pytorch.org/whl/cpu"


@dataclass
class HardwareProfile:
    os_name: str
    arch: str
    cpu_cores: int
    ram_gb: float
    free_disk_gb: float
    has_nvidia_gpu: bool
    gpu_name: str
    gpu_vram_gb: float
    has_uv: bool
    has_funasr: bool
    has_torch_cuda: bool


def _detect_nvidia_gpu() -> Tuple[bool, str, float]:
    """Query nvidia-smi for NVIDIA GPU model and total VRAM (GB)."""
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            first_line = proc.stdout.strip().splitlines()[0]
            parts = [p.strip() for p in first_line.split(",")]
            name = parts[0] if parts else "NVIDIA GPU"
            vram_mb = float(parts[1]) if len(parts) > 1 and re.match(r"^\d+(\.\d+)?$", parts[1]) else 0.0
            return True, name, round(vram_mb / 1024.0, 1)
    except Exception:
        pass
    return False, "", 0.0


def _detect_ram_gb() -> float:
    try:
        if platform.system() == "Windows":
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return round(stat.ullTotalPhys / (1024 ** 3), 1)
        elif hasattr(os, "sysconf"):
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            return round((pages * page_size) / (1024 ** 3), 1)
    except Exception:
        pass
    return 0.0


def detect_hardware(target_dir: Optional[Path] = None) -> HardwareProfile:
    """Inspect local OS, CPU, RAM, disk space, NVIDIA GPU, and currently installed ASR packages."""
    check_path = target_dir or PROJECT_ROOT
    try:
        free_gb = round(shutil.disk_usage(check_path).free / (1024 ** 3), 1)
    except Exception:
        free_gb = 0.0

    has_gpu, gpu_name, gpu_vram = _detect_nvidia_gpu()
    has_funasr = False
    has_torch_cuda = False
    try:
        import funasr  # noqa: F401
        has_funasr = True
    except Exception:
        pass
    try:
        import torch  # type: ignore
        has_torch_cuda = bool(torch.cuda.is_available())
    except Exception:
        pass

    return HardwareProfile(
        os_name=platform.system(),
        arch=platform.machine(),
        cpu_cores=os.cpu_count() or 4,
        ram_gb=_detect_ram_gb(),
        free_disk_gb=free_gb,
        has_nvidia_gpu=has_gpu,
        gpu_name=gpu_name,
        gpu_vram_gb=gpu_vram,
        has_uv=bool(shutil.which("uv")),
        has_funasr=has_funasr,
        has_torch_cuda=has_torch_cuda,
    )


def recommend_profile(hw: HardwareProfile) -> Tuple[str, str]:
    """Recommend 'gpu' | 'cpu' | 'lite' based on hardware & available disk space."""
    if hw.has_nvidia_gpu and hw.gpu_vram_gb >= 4.0 and hw.free_disk_gb >= 8.0:
        return (
            "gpu",
            f"检测到独立显卡 {hw.gpu_name}（{hw.gpu_vram_gb:.1f} GB 显存）且磁盘剩余 {hw.free_disk_gb:.1f} GB，强烈推荐本地 GPU 满血版（语音转写极快且免费）。",
        )
    if hw.has_nvidia_gpu and hw.free_disk_gb < 8.0:
        return (
            "lite",
            f"检测到显卡 {hw.gpu_name}，但当前磁盘仅剩 {hw.free_disk_gb:.1f} GB（GPU 版需预留 ≥8 GB），推荐先装极速轻量版（~80 MB）。",
        )
    if hw.cpu_cores >= 6 and hw.ram_gb >= 12.0 and hw.free_disk_gb >= 3.0:
        return (
            "cpu",
            f"未检测到 NVIDIA 独显，但 CPU（{hw.cpu_cores} 核）/ 内存（{hw.ram_gb:.0f} GB）充裕，推荐本地免费 CPU 语音版（~650 MB，零语音 API 费用）。",
        )
    return (
        "lite",
        "未检测到 NVIDIA 独显或资源偏紧凑，推荐极速轻量版（~80 MB，1 分钟装完，配合云端 Whisper 接口使用）。",
    )


def _run_pip_install(
    python_exe: str,
    packages: List[str],
    index_url: str,
    extra_index_url: Optional[str] = None,
    use_uv: bool = False,
) -> None:
    if use_uv and shutil.which("uv"):
        cmd = ["uv", "pip", "install", "--python", python_exe, "-i", index_url]
        if extra_index_url:
            cmd.extend(["--extra-index-url", extra_index_url])
        cmd.extend(packages)
    else:
        cmd = [python_exe, "-m", "pip", "install", "-i", index_url]
        if extra_index_url:
            cmd.extend(["--extra-index-url", extra_index_url])
        cmd.extend(packages)

    print(f"\n[执行] {' '.join(cmd)}\n")
    proc = subprocess.run(cmd)
    if proc.returncode != 0:
        raise RuntimeError(f"依赖安装命令失败（退出码 {proc.returncode}）")


def _update_settings_for_profile(profile: str) -> None:
    """Update config/settings.yaml audio.asr_backend and audio.device to match chosen profile."""
    sys.path.insert(0, str(PROJECT_ROOT))
    from src.core.config import load_settings, save_settings

    s = load_settings()
    if profile == "lite":
        s.audio.asr_backend = "openai_whisper"
        s.audio.device = "cpu"
    elif profile == "cpu":
        s.audio.asr_backend = "funasr"
        s.audio.device = "cpu"
    elif profile == "gpu":
        s.audio.asr_backend = "funasr"
        s.audio.device = "auto"
    save_settings(s)
    print(f"[配置已同步] asr_backend={s.audio.asr_backend}, device={s.audio.device} -> config/settings.yaml")


def install_profile(profile: str, mirror_key: str = "cn", python_exe: Optional[str] = None) -> None:
    py = python_exe or sys.executable
    _, index_url = PYPI_MIRRORS.get(mirror_key, PYPI_MIRRORS["cn"])
    use_uv = bool(shutil.which("uv"))

    # 1. Always ensure base requirements.txt are installed
    req_file = PROJECT_ROOT / "requirements.txt"
    print("\n[步骤 1/2] 安装基础核心依赖（Web 工作台 / FFmpeg / OpenCV / FastAPI）...")
    _run_pip_install(py, ["-r", str(req_file)], index_url=index_url, use_uv=use_uv)

    # 2. Optional local ASR stack
    if profile == "lite":
        print("\n[步骤 2/2] 极速轻量版：跳过 PyTorch / FunASR 大模型依赖下载。")
    elif profile == "cpu":
        print("\n[步骤 2/2] 正在安装本地免费 CPU 语音栈（PyTorch CPU + FunASR + ModelScope，约 650 MB）...")
        _run_pip_install(
            py,
            ["torch", "torchaudio"],
            index_url=PYTORCH_CPU_INDEX,
            extra_index_url=index_url,
            use_uv=use_uv,
        )
        _run_pip_install(py, ["funasr", "modelscope"], index_url=index_url, use_uv=use_uv)
    elif profile == "gpu":
        print("\n[步骤 2/2] 正在安装本地 NVIDIA GPU 满血语音栈（PyTorch CUDA 12.1 + FunASR + ModelScope，约 3.5~5 GB）...")
        _run_pip_install(
            py,
            ["torch", "torchaudio"],
            index_url=PYTORCH_CUDA_INDEX,
            extra_index_url=index_url,
            use_uv=use_uv,
        )
        _run_pip_install(py, ["funasr", "modelscope"], index_url=index_url, use_uv=use_uv)
    else:
        raise ValueError(f"未知安装方案: {profile}")

    _update_settings_for_profile(profile)
    # Write setup marker so 启动剪辑师.bat knows wizard completed
    marker = PROJECT_ROOT / ".venv" / ".au_setup_profile"
    try:
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(profile, encoding="utf-8")
    except Exception:
        pass
    print("\n============================================================")
    print(f"  安装完成！当前方案：{profile.upper()}（日后随时可双击「配置环境.bat」切换）")
    print("============================================================\n")


def print_hardware_report(hw: HardwareProfile, rec_profile: str, rec_reason: str) -> None:
    print("============================================================")
    print("  AU Studio — 智能环境体检与可选依赖安装向导")
    print("============================================================")
    print(f"  操作系统   : {hw.os_name} ({hw.arch})")
    print(f"  CPU / 内存 : {hw.cpu_cores} 核 / {hw.ram_gb:.1f} GB RAM")
    print(f"  磁盘剩余   : {hw.free_disk_gb:.1f} GB")
    if hw.has_nvidia_gpu:
        print(f"  独立显卡   : {hw.gpu_name} ({hw.gpu_vram_gb:.1f} GB 显存)")
    else:
        print("  独立显卡   : 未检测到 NVIDIA 显卡")
    print(f"  包管理器   : {'uv (极速模式)' if hw.has_uv else 'pip'}")
    print(f"  FunASR状态 : {'已安装' if hw.has_funasr else '未安装'}")
    print("------------------------------------------------------------")
    print(f"  [智能推荐] : {rec_profile.upper()} — {rec_reason}")
    print("============================================================\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="AU Studio 硬件检测与可选依赖安装向导")
    parser.add_argument("--check-only", action="store_true", help="仅检测硬件并打印推荐方案，不执行安装")
    parser.add_argument("--non-interactive", action="store_true", help="非交互静默安装")
    parser.add_argument("--profile", choices=["lite", "cpu", "gpu"], default="", help="直接指定方案（lite / cpu / gpu）")
    parser.add_argument("--mirror", choices=list(PYPI_MIRRORS.keys()), default="cn", help="镜像源（cn / aliyun / official）")
    args = parser.parse_args()

    hw = detect_hardware()
    rec_profile, rec_reason = recommend_profile(hw)
    print_hardware_report(hw, rec_profile, rec_reason)

    if args.check_only:
        return

    chosen_profile = args.profile
    chosen_mirror = args.mirror

    if not args.non_interactive and not chosen_profile:
        tag = lambda p: "  <-- [推荐]" if p == rec_profile else ""
        print("请选择适合你设备的安装方案（直接按回车采用推荐方案）：")
        print(f"  [1] 极速轻量版 (~80 MB, 约1分钟)   — 不下大模型，走云端 Whisper 语音转写{tag('lite')}")
        print(f"  [2] 本地免费 CPU 版 (~650 MB)      — 装 CPU 版 FunASR/SenseVoice，免费离线转写{tag('cpu')}")
        print(f"  [3] 本地 NVIDIA GPU 满血版 (~4 GB) — 装 CUDA 版 FunASR/SenseVoice，极速免费离线转写{tag('gpu')}")
        print()
        default_num = {"lite": "1", "cpu": "2", "gpu": "3"}[rec_profile]
        ans = input(f"请输入选项 [1/2/3]（默认 {default_num}）: ").strip() or default_num
        chosen_profile = {"1": "lite", "2": "cpu", "3": "gpu"}.get(ans, rec_profile)

        print("\n请选择下载源（国内用户建议直接回车选 1）：")
        print("  [1] 清华大学 PyPI 镜像（国内高速推荐）")
        print("  [2] 阿里云 PyPI 镜像（国内备用）")
        print("  [3] 官方 PyPI 源（海外网络）")
        m_ans = input("请输入选项 [1/2/3]（默认 1）: ").strip() or "1"
        chosen_mirror = {"1": "cn", "2": "aliyun", "3": "official"}.get(m_ans, "cn")
    elif not chosen_profile:
        chosen_profile = rec_profile

    install_profile(chosen_profile, mirror_key=chosen_mirror)

    # Optional: prompt user whether to download the official royalty-free BGM & SFX pack if assets/ is empty
    if not args.non_interactive:
        try:
            sys.path.insert(0, str(PROJECT_ROOT))
            from src.core.assets_pack import count_local_audio_files, download_official_audio_pack
            from src.core.config import load_settings

            settings = load_settings()
            assets_root = settings.paths.resolve(settings.paths.assets_dir)
            bgm_n, sfx_n = count_local_audio_files(assets_root)
            if bgm_n == 0 and sfx_n == 0:
                print("\n------------------------------------------------------------")
                print("  [可选] 官方免版权 BGM & 音效素材包 (~138 MB)")
                print("  包含 25 首分场景情绪 BGM + 31 个饭堂/反转音效，不下载也可稍后在网页「BGM与音效库」自行上传。")
                print("------------------------------------------------------------")
                dl_ans = input("是否现在下载官方免版权 BGM 与音效包？ [Y/n]（默认 Y）: ").strip().lower()
                if dl_ans in ("", "y", "yes"):
                    res = download_official_audio_pack(
                        settings,
                        progress_cb=lambda msg, _p: print(f"  -> {msg}"),
                    )
                    if res.get("ok"):
                        print(f"[OK] 音频素材包已就绪：{res.get('bgm_count')} 首 BGM + {res.get('sfx_count')} 个音效！")
                    else:
                        print(f"[提示] 官方音频包下载未成功：{res.get('error')}（可在网页「BGM与音效库」随时重试或自行上传）")
                else:
                    print("[跳过] 已跳过官方音频包下载，你可以稍后在网页「BGM与音效库」自行上传或一键补下。")
        except Exception as exc:
            print(f"[提示] 检测可选音频包时出错（不影响主程序使用）：{exc}")


if __name__ == "__main__":
    main()
