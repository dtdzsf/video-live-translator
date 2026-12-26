<div align="center">

# Video Live Translator

**Windows 系统级实时视频翻译 · 桌面主控台 & 透明悬浮字幕 · 跨屏 Web 伴看台 · Antigravity MCP**

![Platform](https://img.shields.io/badge/Platform-Windows%2010%2F11-0078D6?logo=windows)
![Python](https://img.shields.io/badge/Python-3.10%20~%203.12-3776AB?logo=python&logoColor=white)
![UI](https://img.shields.io/badge/UI-PySide6%20Desktop%20%2B%20Web%20SSE-41CD52)
![ASR](https://img.shields.io/badge/ASR-faster--whisper%20CUDA%2FCPU-76B900?logo=nvidia&logoColor=white)
![MCP](https://img.shields.io/badge/MCP-Streamable%20HTTP%20%26%20Stdio-0EA5E9)
![License](https://img.shields.io/badge/License-MIT-green)

不挑播放器、不挑网站、不挑有无字幕：网页视频、本地电影、海外直播、网课客户端、会议与游戏画面通通实时翻译。

</div>

---

## 核心架构：双层混合设计

```mermaid
flowchart LR
    A["任意播放器 / 浏览器 / 直播 / 游戏"] --> B["WASAPI 系统回环录音\n(pyaudiowpatch)"]
    A --> C["屏幕区域监控 / 单次截图\n(mss + 帧差检测)"]
    B --> D["16kHz 归一化 + VAD 断句\n+ faster-whisper 离线转写"]
    C --> E["rapidocr-onnxruntime\n离线文字识别"]
    D --> F["清洗 + 术语表 + 翻译引擎\n(免费 / Gemini / OpenAI / DeepSeek / Ollama)"]
    E --> F
    F --> G["PySide6 桌面主控台\n+ 透明置顶悬浮字幕窗"]
    F --> H["Web 实时伴看台\n(:8765/dashboard · SSE)"]
    F --> I["本地持久化\n(.jsonl / 生词本 / 高光)"]
    I <-->|"Streamable HTTP :8765/mcp\n(26 Tools · 6 Resources · 4 Prompts)"| J["Antigravity AI 伴看助手"]
```

- **快路径（本地实时同传，0.5~1.5s 出字）**：完全在本地抓音/抓屏并离线识别，不经过 AI 对话轮次，低延迟、不卡顿、省成本。
- **智能路径（Antigravity MCP 伴看层）**：随时向 AI 提问「刚才 3 分钟讲了什么」「解释画面上的图表」「把专有名词加入术语表」，AI 直接读写字幕上下文、截屏看图并反向把结论推回悬浮窗。

---

## 核心特性

### 1. 桌面主控台 + 无黑框启动 + 透明悬浮字幕窗
- **现代暗黑桌面主控台**：集中管理语音/画面/剪贴板/朗读/穿透开关、实时音频输入电平条、场景预设与主题切换、实时双语字幕流筛选与一键导出；关闭主控台自动隐藏到系统托盘，双击托盘随时唤回。
- **零 CMD 黑框启动**：提供 `launch_windows.vbs`（`pythonw.exe` 静默启动）与桌面快捷方式，运行日志自动写入 `data/app.log`。
- **沉浸式悬浮字幕窗**：支持 **鼠标穿透锁定（`Ctrl+Alt+T`）**、4 套视觉主题（极夜玻璃 / 影院黑底金字 / 极简通透 / 护眼柔暗）、1~3 行滚动字幕与 4 大场景预设（通用 / 技术教程 / 动漫电影 / 播客直播）。

### 2. 双路实时采集（系统声音 + 屏幕画面）
- **免虚拟声卡系统回环**：基于 `pyaudiowpatch` 直接监听任意 Windows WASAPI 播放设备；针对 7.1 多声道虚拟声卡（如 **SteelSeries Sonar**）做了**活跃声道自动识别**与**低音量自动增益归一化**，低耳机音量下也能稳定触发识别。
- **离线 GPU / CPU 转写**：内置 `faster-whisper`，模型自动缓存到项目内 `data/models`（不污染 C 盘），支持自动注册 Windows CUDA 12 `cuBLAS`/`cuDNN` DLL 在 NVIDIA 显卡（含 RTX 40/50 系）上启用 `float16` 加速。
- **屏幕持续 OCR & 截图快译**：`Ctrl+Alt+S` 框选硬字幕区域持续追踪；`Ctrl+Alt+Q` 随时框选 PPT / 代码 / 弹窗瞬时翻译并置顶 8 秒；自动清洗时间码与分辨率水印，目标语言自动跳过免重复翻译。

### 3. 跨屏 Web 伴看台 & 学习资产沉淀
- 浏览器访问 `http://127.0.0.1:8765/dashboard`（开启 `--lan` 后，同一 Wi-Fi 下的**手机 / iPad / 副屏**也可访问）。
- SSE 实时双语流、点击英文单词自动查 IPA 音标与语境释义并入生词本、互动生词闪卡自测、原句跟读朗读（`🔊` / `0.8x`）、4 套行业专业术语包一键导入（AI 大模型 / 软件架构 / 金融经济 / 游戏动漫）、跨视频历史全局检索。
- 一键导出双语 `.srt`、Markdown `.md`、交互式暗黑 `.html` 报告、Anki `.tsv` 词卡；支持离线批量翻译 `.srt`/`.vtt` 或直接转写本地音视频。

### 4. Antigravity MCP 深度联动
- 内置 **Streamable HTTP**（`http://127.0.0.1:8765/mcp`）与 `--stdio` 双传输模式，兼容 Python `mcp` 2.x 与 1.x。
- 暴露 **26 个 Tools** + **6 个 Resources** + **4 个 Prompts**，附带可安装的伴看 Skill（`antigravity-skill/video-companion/SKILL.md`）。

---

## 快速开始（Windows 10/11）

### 1. 安装与首次启动
1. 确保已安装 **Python 3.10 ~ 3.12**（或 `uv`）。
2. 克隆仓库并双击 **`start_windows.bat`**（首次运行会自动创建 `.venv`、安装依赖并无黑框拉起桌面主控台与悬浮窗）：
   ```powershell
   git clone https://github.com/dtdzsf/video-live-translator.git
   cd video-live-translator
   .\start_windows.bat
   ```
3. 之后直接双击 **`launch_windows.vbs`** 或桌面快捷方式，即可**完全无黑框**启动。

### 2. 可选：启用 NVIDIA GPU（CUDA 12）加速
若本机有 NVIDIA 显卡但未全局安装 CUDA Toolkit 12，只需在 `.venv` 中补装 CUDA 运行库（软件启动时会自动注册 DLL 路径）：
```powershell
.\.venv\Scripts\pip.exe install nvidia-cublas-cu12 nvidia-cudnn-cu12
```

### 3. 连接 Antigravity MCP
- **CLI 一键添加（推荐）**：
  ```powershell
  agy mcp add video-translator http://127.0.0.1:8765/mcp
  ```
- **或自动合并配置并安装 Skill**：双击 `setup_antigravity_windows.bat` 或运行 `python -m video_translator --install-mcp`。
- 在 Antigravity 权限规则中放行 `mcp(video-translator/*)` 即可免弹窗无缝伴看。

---

## 全局快捷键

| 快捷键 | 功能 |
| :--- | :--- |
| `Ctrl + Alt + S` | 框选屏幕硬字幕区域，开启持续实时 OCR |
| `Ctrl + Alt + Q` | 一键单次截图快译（框选 PPT / 代码 / 弹窗立即翻译并置顶 8 秒） |
| `Ctrl + Alt + P` | 暂停 / 继续全部采集与翻译 |
| `Ctrl + Alt + H` | 隐藏 / 显示桌面悬浮字幕窗 |
| `Ctrl + Alt + T` | 开启 / 关闭鼠标穿透锁定（全屏视频 / 游戏防误触） |
| `Ctrl + Alt + M` | 收藏当前高光时刻（自动保留上下文） |
| `Ctrl + Alt + L` | 打开历史字幕 / 生词本 / 高光摘要 / 多格式导出中心 |

---

## 常用命令行参数

```powershell
python -m video_translator                            # 桌面主控台 + 悬浮窗 + MCP + Web 伴看台
python -m video_translator --no-control-center        # 仅显示悬浮字幕窗（主控台隐藏在托盘）
python -m video_translator --lan                      # 开放局域网手机 / 平板访问 Web 伴看台
python -m video_translator --preset tech              # 指定启动场景预设 (general/tech/anime/podcast)
python -m video_translator --doctor                   # 环境 / GPU / WASAPI 设备 / MCP 一键体检
python -m video_translator --list-audio-devices       # 列出本机所有 WASAPI 回环设备编号
python -m video_translator --create-shortcut          # 创建无黑框桌面快捷方式
python -m video_translator --headless                 # 无界面后台模式（仅采集 + MCP + Web 伴看台）
python -m video_translator --translate-subtitle a.srt # 离线批量翻译 .srt/.vtt 为双语 .srt
python -m video_translator --transcribe-video v.mp4   # 本地视频离线直转双语 .srt
```

---

## 常见问题排查（Windows 实测经验）

- **使用了赛睿 GG（SteelSeries Sonar）/ 虚拟声卡但没抓到声音？**
  - 运行 `python -m video_translator --list-audio-devices` 查看所有回环设备，在「设置」或 `config.json` 中将 `audio_device_index` 指向你实际发声的**物理耳机/音箱汇总设备**（而非空白的虚拟通道）。
  - 若系统/耳机音量开得较低，可适当将 `config.json` 中的 `vad_rms_threshold` 从 `0.012` 调低至 `0.0012 ~ 0.003`。
- **提示 `Library cublas64_12.dll is not found`？**
  - 在 `.venv` 中安装 `nvidia-cublas-cu12` 与 `nvidia-cudnn-cu12`，重启软件即可自动启用 GPU 加速（或在设置中将 `whisper_device` 设为 `cpu` 使用 `int8` 推理）。
- **无黑框启动后如何查看日志？**
  - 运行日志自动滚动写入 `data/app.log`。

---

## 项目结构

```text
video-live-translator/
├── launch_windows.vbs            # Windows 无黑框静默启动器 (pythonw.exe)
├── start_windows.bat             # 首次自动建 .venv、装依赖并启动
├── setup_antigravity_windows.bat # 一键配置 MCP、创建快捷方式与环境体检
├── antigravity-skill/            # Antigravity 伴看 Skill (SKILL.md)
├── src/video_translator/
│   ├── control_center.py         # PySide6 暗黑桌面主控台
│   ├── overlay_ui.py             # 透明置顶悬浮字幕窗 / 框选器 / 学习中心 / 系统托盘
│   ├── audio_asr.py              # WASAPI 回环录音 / 活跃声道混音 / VAD / faster-whisper
│   ├── screen_ocr.py             # mss 区域抓屏 / 帧差检测 / rapidocr 离线 OCR
│   ├── translator.py             # 免费 / Gemini / OpenAI 兼容多引擎翻译与术语表注入
│   ├── mcp_server.py             # Streamable HTTP & Stdio MCP Server (26 Tools)
│   ├── web_dashboard.py          # SSE 实时跨屏 Web 伴看台 / 闪卡 / 跨场检索
│   ├── vocab.py / exporter.py / summarizer.py / tts_speaker.py / ...
└── tests/                        # 单元测试与端到端 MCP/SSE 联调测试 (20 tests)
```

## License

[MIT](LICENSE)
