# 4-Badminton：本地 AI 羽毛球视频分析

<div align="center">

[![GitHub stars](https://img.shields.io/github/stars/skljfi/4-Badminton?style=social)](https://github.com/skljfi/4-Badminton/stargazers)
[![GitHub license](https://img.shields.io/github/license/skljfi/4-Badminton)](https://github.com/skljfi/4-Badminton/blob/main/LICENSE)

**上传比赛视频，在本机生成球员追踪、羽毛球轨迹、回合剪辑、位置图表和同步战术回放。**

</div>

> 本项目基于 [yo-WASSUP/Good-Badminton](https://github.com/yo-WASSUP/Good-Badminton) 继续开发。原始代码遵循 Apache-2.0；本仓库新增和修改部分遵循 CC BY-NC 4.0，仅限非商业用途。

## 当前功能

### PC 动态战术回放

分析结果在浏览器中与视频同步展示：

- 自动识别 1、2 或 4 个球员焦点，并以 `P1–P4` 保持身份。
- 双打搭档组合切换。
- 自动分队错误时可选择三种合法分队组合，校正结果按视频保存，并同步用于战术面板、热力图选择和复盘导出。
- 当前回合“前后站 / 左右站”判定。
- 两种站位在当前回合内的累计比例。
- 四名球员同时显示的俯视小球场；当前分析组合高亮并显示连接线。
- 两名搭档的跑动距离、覆盖面积和网前时间对比。
- 估算击球次数、站位切换次数和球速；数据不足时不显示误导值。
- 每个回合独立统计，切换回合自动清零。
- 回合站位时间轴：紫色为前后站、橙色为左右站、白线为估算击球时刻。
- 点击时间轴跳转视频；非比赛画面不会沿用上一回合数据。

### 视频与目标检测

- YOLO Pose / RTMPose 球员姿态识别。
- 自动判断单人训练、单打或双打。
- 运动预测与米制球场坐标辅助的焦点跟踪。
- 低机位身份分配结合ByteTrack持久Track ID、虚拟球场轨迹、网线半场约束和球衣颜色，降低同队交叉及网前抖动造成的P编号切换。
- 原始分辨率球场裁剪上的羽毛球检测和轨迹绘制。
- 球员骨架、`P1–P4` 高对比标签和羽毛球拖尾。
- 自动回合分割和逐回合时间戳。

### 智能分析模式

WebUI 默认采用混合分析：

1. 后台生成 720p 人物分析副本。
2. 人物姿态在副本上运行。
3. 羽毛球在原画球场裁剪上独立运行。
4. 两个阶段并行执行，并按原始帧号合并。
5. 标注回放输出为浏览器兼容 H.264。
6. 回合剪辑默认使用原始高清视频。

用户不会在前台看到码率、转码和中间文件；这些步骤由后台自动完成。高级设置中仍可切换到原画完整分析。

### 球场标定

- 系统先给出一个可编辑的默认梯形框。
- 自动检测可靠时使用检测结果，不可靠时使用转播机位比例建议框。
- 侧后方、低机位或轻微摇摄视频会自动生成中值背景模板，并降低球场画面匹配阈值。
- 自适应低机位模式会将人物姿态输入提高到 960，并配合较低置信度和严格球场过滤改善远端小人物检出。
- 固定机位剪辑优先使用硬切镜头划分回合；连续无切镜且带现场音频时，可用击球瞬态自动估算回合边界。
- 四个角点可以任意顺序点击，系统自动整理为左上、右上、右下、左下。
- 无法看清完整场地时，可沿可见边界标记2或3个角点形成开放折线；系统利用建议球场的透视关系补全缺失角，再由用户确认。
- 支持拖动角点微调。
- 用户确认后才保存并允许开始分析。

### 图表与剪辑

- 1、2 或 4 个焦点的独立热力图。
- 用户勾选任意焦点，实时生成叠加热力图。
- P1–P4 独立散点图和移动距离图例。
- 自动生成全部回合集锦或逐回合视频。
- 支持三种互相独立的导出风格：原始高清、横屏 AI 标注、9:16 竖屏战术复盘。
- 每次导出可选择覆盖该风格固定文件，或保留旧文件并生成带时间戳的新版本；不同风格永不互相覆盖。
- 原始、AI标注和战术复盘复用按源文件版本隔离的回合切片缓存，避免每种风格重复扫描和裁切整段视频。
- 提供实验性 `yolo-topdown` 人物模式：通用人物检测、单框姿态估计、ByteTrack 与衣着直方图 ReID；默认仍使用验证更稳定的 `yolo-pose`。
- 分析结果支持暂停画面后依次点击绑定 P1–P4，以及绘制裁判/场务/观众人物排除区域；校正会重建位置图、用于后续重跑，并可一键恢复首次校正前的数据。
- 竖屏战术复盘按所选同队共同可见率筛选回合，低质量回合自动跳过，避免强行输出错误数据。
- AI 成片包含骨架、短轨迹、逐回合统计和四人小球场；竖屏复盘另含标题区、数据卡和站位时间轴。

## 页面流程

WebUI 使用四步流程：

1. **选择比赛**：左侧为待处理视频，右侧为已处理视频。
2. **标定球场**：检查默认框，拖动不准确的角点并确认。
3. **AI 分析**：查看后台任务进度。
4. **查看结果**：战术回放、时间轴、热力图、散点图和回合剪辑。

默认地址：<http://127.0.0.1:5050/>

## 一键安装

### Windows

1. 克隆或下载本仓库。
2. 双击 `install.bat`。
3. 安装器会显示计算模式、预计空间和所选磁盘剩余空间。
4. 选择安装位置并等待完成。
5. 双击安装目录中的 `start.bat`。

安装器会自动：

- 检测 NVIDIA GPU；不可用时安装 CPU 版本。
- 为 CUDA 设备安装 PyTorch 2.7.1 + CUDA 12.8。
- 测速 NJU、阿里云、清华和官方源，并分别选择最快的 PyPI / PyTorch 源。
- 创建 Python 3.11 虚拟环境。
- 下载并校验球员姿态和羽毛球模型。
- 将环境、缓存、模型和临时文件保存在用户选择的安装目录。

### Linux

先安装 Python venv 和 FFmpeg。Ubuntu / Debian 示例：

```bash
sudo apt update
sudo apt install -y python3 python3-venv ffmpeg
```

然后执行：

```bash
git clone https://github.com/skljfi/4-Badminton.git
cd 4-Badminton
chmod +x install.sh
./install.sh
```

安装器会提示输入安装位置、显示空间需求、检测 GPU/CPU 并自动选择最快软件源。安装完成后：

```bash
/你的安装目录/Good-Badminton/start.sh
```

### 开发环境安装

如果不需要复制到独立目录：

```powershell
# Windows
powershell -ExecutionPolicy Bypass -File scripts/setup_windows.ps1
powershell -ExecutionPolicy Bypass -File scripts/run_windows.ps1
```

```bash
# Linux
bash scripts/setup_linux.sh
bash scripts/run_linux.sh
```

## 前置条件与空间

### 必需软件

- Windows 10/11 或常见 x86-64 Linux 发行版。
- Python 3.10/3.11；一键脚本优先使用 Python 3.11。
- FFmpeg 和 FFprobe，且能从 `PATH` 找到。
- 现代浏览器。

### 推荐硬件

- NVIDIA GPU，显存 6GB 以上。
- 内存 16GB 以上。
- CPU 模式可运行，但长视频明显更慢。

### 安装空间

| 模式 | 实测/预计占用 | 安装器最低要求 | 建议可用空间 |
|---|---:|---:|---:|
| NVIDIA CUDA | 约 10GB | 12GB | 20GB 以上 |
| CPU | 约 3–4GB | 4GB | 10GB 以上 |

视频、代理文件、标注视频和剪辑需要额外空间。WebUI 会根据安装盘剩余空间自动计算上传上限：预留至少 20GB 或 5% 磁盘，并按分析文件可能膨胀至输入 8 倍进行估算；默认推荐上限不超过 10GB。可通过 `GOOD_BADMINTON_MAX_UPLOAD_GB` 手动设置，但不会突破安全磁盘上限。

## GPU / CPU 自动选择

- PyTorch 可用 CUDA 时，人物和羽毛球模型自动使用 GPU。
- FFmpeg 支持 NVENC 时自动使用 `h264_nvenc`。
- GPU、CUDA 或 NVENC 不可用时自动回退 CPU / `libx264`。
- WebUI 顶部显示当前设备、FFmpeg、模型和上传策略。

无需在界面中手动选择 GPU。

## 实测性能

测试主机：RTX 5060 Ti 16GB、1080p/30fps 视频。

| 测试 | 结果 |
|---|---:|
| 2 分钟多回合并行推理 | 124 秒 |
| 5 分钟端到端智能分析 | 约 7 分 06 秒 |
| 5 分钟有效回合 | 8 个 |
| 5 分钟有效分析帧 | 2622 帧 |
| 羽毛球有效检出 | 1136 帧（43.3%） |
| 侧后方 3 分 38 秒 / 60fps | 约 11 分 56 秒 |
| 侧后方有效分析帧 | 13034 帧 |
| 侧后方羽毛球检出 | 2468 帧（18.9%） |
| 侧后方场景剪辑回合 | 13 个 |
| 专业混双 5 分 25 秒 / 30fps | 约 8 分 24 秒 |
| 专业混双有效分析帧 | 9675 帧 |
| 专业混双羽毛球检出 | 2340 帧（24.2%） |
| 专业混双音频估算回合 | 16 个 |

WebUI 对智能分析采用源视频时长的 **1.2–1.5 倍**作为预计区间；原画完整分析采用 **1.8–2.4 倍**。编码、分辨率、机位、切镜和球场视图比例都会影响实际耗时。

## 输出目录

```text
outputs/<视频名>/
├── detect_<视频名>.mp4            # 浏览器可播放的 AI 标注视频
├── detections.jsonl               # 合并后的逐帧人物/羽毛球数据
├── metadata.json                  # 视频、模型、球场和运行模式信息
├── rally_segments.json            # 回合起止帧与时间戳
├── court_annotations.txt          # 用户确认的球场四角
├── analysis.log                   # 后台分析日志
├── hybrid_status.json             # 智能分析阶段与进度
├── exports/
│   ├── 01_original/                # 原始高清画面
│   │   ├── highlights/             # 合并集锦
│   │   └── rallies/                # 单回合文件
│   ├── 02_ai_annotated/            # 横屏 AI 标注
│   │   ├── highlights/
│   │   └── rallies/
│   └── 03_tactical_review_vertical/ # 9:16 竖屏战术复盘
│       ├── highlights/
│       │   ├── highlights.mp4
│       │   └── highlights_时间戳.mp4 # 选择“不覆盖”时新增
│       └── rallies/
├── position_visualizations/
│   ├── heatmaps/                  # 独立/叠加热力图
│   └── scatter_plots/             # 焦点散点图
├── _players/                      # 人物阶段内部数据
└── _shuttle/                      # 羽毛球阶段内部数据
```

`_hybrid_proxy.mp4`、`_players/` 和 `_shuttle/` 属于后台中间文件，普通用户无需操作。

## 命令行

### 完整分析

```bash
python main.py \
  --video-path videos/match.mp4 \
  --template-path templates/match.png \
  --output-dir outputs/match \
  --display false
```

### 只分析人物

```bash
python main.py \
  --video-path videos/match_720p.mp4 \
  --template-path templates/match_720p.png \
  --output-dir outputs/match_players \
  --analysis-mode players \
  --detections-name players.jsonl \
  --write-video false
```

### 只分析羽毛球

```bash
python main.py \
  --video-path videos/match.mp4 \
  --template-path templates/match.png \
  --output-dir outputs/match_shuttle \
  --analysis-mode shuttle \
  --detections-name shuttle.jsonl \
  --write-video false
```

### 智能混合分析

```bash
python scripts/hybrid_pipeline.py \
  --video-path videos/match.mp4 \
  --template-path templates/match.png \
  --output-dir outputs/match \
  --ball-model weights/yolo11s-ball.pt \
  --pose-model weights/yolo11n-pose.pt
```

## 项目结构

```text
app.py                                  # Flask API 与任务调度
web_ui.html                             # PC WebUI 与同步战术面板
main.py                                 # 单阶段分析入口
court_detect.py                         # 模板提取与球场建议框
clip_video.py                           # 回合剪辑
install.bat / start.bat                 # Windows 一键安装/启动
install.sh / start.sh                   # Linux 一键安装/启动
badminton_analysis/
├── court/                              # 透视映射与球场检测
├── data/                               # JSON/JSONL 写入
├── detection/                          # 姿态与羽毛球检测
├── media/                              # 视频/音频处理
├── tracking/                           # 1/2/4 焦点跟踪
└── visualization/                      # 视频叠加、热力图、散点图
scripts/
├── hybrid_pipeline.py                  # 智能混合分析编排
├── merge_analysis.py                   # 人物/羽毛球帧合并
├── compose_heatmap.py                  # 自选焦点热力图叠加
├── select_mirrors.py                   # 软件源测速
├── download_models.py                  # 模型下载与校验
├── install_launcher.ps1                # Windows 安装位置选择器
├── setup_windows.ps1 / setup_linux.sh  # 环境安装
└── verify_install.py                   # 安装验证
tests/
└── test_player_tracker.py              # 人数识别与焦点跟踪测试
```

## 当前限制

- 固定机位或稳定转播主视角效果最好；频繁切镜会降低有效分析帧比例。
- 低机位侧后方视角中，近端球员互相遮挡或贴近画面边缘时，四人同时检出率会明显低于正后方机位。
- 自动球场检测可能受广告、地板颜色和多场地白线干扰，开始分析前应检查建议框。
- 高速、模糊、被人体遮挡或飞出画面的羽毛球可能漏检。
- 焦点跟踪使用球场位置和运动预测；长时间遮挡、换边或服装高度相似时仍可能发生身份切换。
- 击球次数、站位类型和球速属于视觉估算，不作为裁判结果；低可信球速会显示“数据不足”。
- 当前没有完整的自动比分识别、击球技术分类和三维球路重建。
- Flask 内置服务器适合本机使用，不建议直接暴露到公网。

## 隐私

- 默认仅监听 `127.0.0.1`。
- 视频、模型、中间数据和结果均保存在本机。
- 当前项目不要求账号，也不会自动上传视频到云端。

## 致谢

- [yo-WASSUP/Good-Badminton](https://github.com/yo-WASSUP/Good-Badminton)
- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)
- [RTMPose / RTMO / OpenMMLab](https://github.com/open-mmlab)
- [Tau-J/rtmlib](https://github.com/Tau-J/rtmlib)
- [yastrebksv/TrackNet](https://github.com/yastrebksv/TrackNet)

## 许可证

- 原始上游代码：Apache License 2.0。
- 本仓库新增和修改部分：CC BY-NC 4.0。
- **禁止商业使用。** 详见 [LICENSE](LICENSE)。
