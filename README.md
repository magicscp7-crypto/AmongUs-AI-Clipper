# AU Studio — Among Us AI 智能切片剪辑师

[![Python](https://img.shields.io/badge/Python-3.10%20~%203.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-F59E0B.svg)](LICENSE)
[![Mod](https://img.shields.io/badge/Mod-TheOtherUs--Edited-10B981.svg)](https://github.com/mxyx-club/TheOtherUs-Edited)

面向《Among Us》（支持 `TheOtherUs-Edited` 中文超多职业模组 & 潜水艇/飞艇等地图）多小时开黑长录屏的**全自动 AI 切片剪辑工作台**。

输入一段数小时的原始录屏（零拷贝直读），自动完成 **拆局 → 视觉与主视角识别 → 高精度术语字幕与顺序麦绑定 → AU 逻辑推理图谱 → 多视角风格编导 → FFmpeg 全自动特效直出**（每局输出 1 条整局浓缩 + 1~3 条带前置 Hook 的高能短切片）。

![AU Studio Pro NLE Web 工作台](docs/screenshots/au_studio_workbench.png)

---

## 核心亮点

- **全自动硬件体检 & 三档可选安装**：首次启动自动检测显卡/显存/内存/磁盘空间，按设备推荐 **极速轻量版（~80 MB）** / **本地免费 CPU 语音版（~650 MB）** / **本地 NVIDIA GPU 满血版（~4 GB）**，内置国内高速镜像源，日后可随时一键升级切换。
- **任意玩家零配置开箱即用**：
  - **画面自动识别主视角**：通过开局帧 + 行动期屏幕正中央角色 ID + 结算页唯一职业交叉反推，不绑定任何特定主播，车队里任何人拿去剪自己的录屏都能直接用；
  - **新玩家自动入库花名册**：后续录屏出现新队友时自动分配高对比字幕色并静默追加进 `crew_profile.yaml`。
- **真懂 AU 的推理大脑**：
  - 内置 `TheOtherUs-Edited` 官方 **116 个职业与附加词条完整机制库**（狼之主、赌徒、牧师、摄梦人、神谕者、纵火狂、律师、打工仔等）；
  - 内置 **Submerged 潜水艇（上下层/电梯/垂直管道/镇流器房）与 Airship 飞艇（单向管道/设备点）地图拓扑库**，精准盘脚程与村规违宪；
  - 红叉已死格过滤 + VLM 核验，杜绝把死者误判为“会议自爆”。
- **高精度字幕与「过了」专项还原**：停顿谷底自然切分（告别 5 秒硬切残词）+ AU 术语词典 + 会议句尾「过了」同音还原 + 跨批上下文 LLM 标点润色 + 词组保护均衡断行。
- **6 套玩家视角风格预设 + 高节目效果特效**：
  - 支持 `智能自适应`、`复盘解说（纯视觉上帝视角）`、`硬核逻辑推理`、`内鬼/带刀老六`、`饭堂整活娱乐`、`高能快节奏爽片`，支持全局默认 + 单局独立覆盖；
  - 内置 **打脸闪回（复古泛黄）**、**戏剧定格黑白 + 暗角 + BGM 骤停**、**0.5x 高光慢放**、**零内存积压分段推镜**、**滑入式章节条** 与 **高对比度防遮挡边角角标**。
- **Pro NLE 桌面级 Web 工作台**：左右分栏零滚屏剪辑、可视化 EDL 时间轴、结构化因果高光卡、可搜索字幕对话流、BGM/SFX 一键在线试听、实时阶段日志面板与**失败自动断点重试**。

---

## 3 分钟快速上手（零基础推荐看 [傻瓜式使用说明书](使用说明书.md)）

### 1. 获取项目
- **纯小白推荐（免装 Python）**：前往 [GitHub Releases](https://github.com/magicscp7-crypto/AmongUs-AI-Clipper/releases) 下载 **`AU-Studio-Setup-*.exe`**，一路下一步安装即可（内置 `uv.exe` 自动配好 Python 环境 + 桌面快捷方式 + 硬件体检向导）；
- **绿色便携版**：同页下载 `AmongUs-AI-Clipper-*-lite-*.zip` 解压到任意目录双击 `启动剪辑师.bat`；
- **开发者用户**：
  ```bash
  git clone https://github.com/magicscp7-crypto/AmongUs-AI-Clipper.git
  cd AmongUs-AI-Clipper
  ```

### 2. 一键启动 & 硬件自适应安装
- **Windows**：直接双击 **`启动剪辑师.bat`**
- **macOS / Linux**：终端运行 `chmod +x start.sh && ./start.sh`

首次启动会自动体检你的设备并弹出三档安装选项（直接按回车即可采用推荐方案）：

| 安装档位 | 下载体积 | 适用人群与硬件 | 语音识别方式 |
| :--- | :---: | :--- | :--- |
| **[1] 极速轻量版** | **~80 MB** | 无独显 / 笔记本 / 想 1 分钟快速体验 | 云端 Whisper API（免下大模型） |
| **[2] 本地免费 CPU 版** | **~650 MB** | 无 N 卡、CPU/内存充裕、想零语音费用 | 本地 FunASR `SenseVoiceSmall` (CPU) |
| **[3] 本地 NVIDIA GPU 满血版** | **~3.5~5 GB** | 有 RTX/GTX 独显（≥4GB 显存）且磁盘 ≥8GB | 本地 FunASR `SenseVoiceSmall` (CUDA 极速免费) |

> 日后随时可以双击 **`配置环境.bat`**（或运行 `python scripts/setup_wizard.py`）重新切换档位或补装 GPU 语音依赖。

### 3. 浏览器打开工作台出片
安装完成后会自动打开 `http://127.0.0.1:8765`：
1. 在左侧 **「模型与渲染设置」** 填入 OpenAI 兼容 API Key（支持 DeepSeek / 阿里百炼 / Gemini 代理等，可分角色混搭）并点击「测试连通」→ 保存。
2. 回到 **「剪辑工作台」**，点击顶栏 **「+ 导入新录屏」** 粘贴本地 MP4 路径，点击 **「开始 Stage 0 自动拆局」**。
3. 勾选精彩对局，按需为单局挑选视角风格，点击 **「运行选中」** 即可全自动渲染出片（成片保存在 `outputs/`）。

---

## 流水线架构

```mermaid
flowchart LR
  S0["Stage 0 自动拆局<br/>零拷贝扫描轮抽与结算"] --> S1["Stage 1 视觉感知<br/>主视角/会议网格/刀人/红叉核验"]
  S1 --> S2["Stage 2 语音字幕<br/>谷底切分 + 术语/'过了'还原 + 顺序麦"]
  S2 --> S3["Stage 3 推理编导<br/>116职业+地图拓扑 + 6视角EDL规划"]
  S3 --> S4["Stage 4 FFmpeg 直出<br/>闪回/定格/慢放/推镜/双轨字幕/BGM"]
```

---

## 命令行与打包分发

```powershell
# 仅检测硬件并查看推荐安装方案
.venv\Scripts\python.exe scripts\setup_wizard.py --check-only

# 命令行批量拆局 / 出片
.venv\Scripts\python.exe cli.py segment "D:\Videos\AU_3hours.mp4"
.venv\Scripts\python.exe cli.py run "D:\Videos\AU_3hours.mp4" --matches match_01 match_02

# 打包干净脱敏的分享 ZIP（自动剥离 .venv / cache / outputs，严格拦截 API Key）
.venv\Scripts\python.exe scripts\build_release.py --version v1.0
```

---

## 鸣谢与开源协议

- 职业与机制数据参考开源模组 [mxyx-club/TheOtherUs-Edited](https://github.com/mxyx-club/TheOtherUs-Edited)。
- 内置免版权 BGM/SFX 署名详见 [assets/CREDITS.md](assets/CREDITS.md)。
- 本项目基于 [MIT License](LICENSE) 开源，欢迎 Star、提 Issue 与 PR！
