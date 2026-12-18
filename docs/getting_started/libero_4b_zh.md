# 单卡运行 Fast-RUA-4B-SFT 与 LIBERO

本机已配置好环境。在仓库根目录运行以下命令可以复跑一个回合。

```bash
bash examples/eval/eval_libero_4b.sh
```

默认任务是 `libero_spatial_t0`，种子为 `0`。机械臂需要把盘子和小烤盅之间的黑碗放到盘子上。修改任务和初始状态可用 `TASK=libero_spatial_t1 SEED=1 bash examples/eval/eval_libero_4b.sh`。

启动脚本调用仓库的 `examples/eval/eval_libero.sh`，在 GPU 0 上共用 vLLM、SAM3 和 MuJoCo EGL。单卡配置为 `TP_SIZE=1`、`MAX_NUM_SEQS=1`、`GPU_MEM_UTIL=0.50`、`SPEC_METHOD=none`、`ENABLE_THINKING=false`。首轮 vLLM 编译和预热需要几分钟。端口 18080 和 48710 供 vLLM 和网关使用，18300 供 SAM3 使用。

为方便复跑，4B 脚本默认用贪心解码（`TEMPERATURE=0 TOP_P=1`）。要使用上游单回合脚本的采样参数，运行 `TEMPERATURE=1 TOP_P=0.95 bash examples/eval/eval_libero_4b.sh`。环境种子固定了任务的初始状态，采样输出仍可能变化。

本机在代码版本 `6dac724` 上使用同一初始状态完成以下三个回合。耗时取自回合的 `seconds` 字段，不含 vLLM 和 SAM3 启动时间。单任务结果不能用于估计整个 LIBERO 的成功率。

| 解码方式 | 任务完成 | 模型轮数 | 控制步数 | 回合耗时 |
| --- | --- | ---: | ---: | ---: |
| 上游默认采样 | 否 | 17 | 220 / 220 | 31.9 秒 |
| 贪心解码 | 是 | 8 | 120 / 220 | 21.6 秒 |
| 贪心解码，重新启动全部服务 | 是 | 6 | 129 / 220 | 18.9 秒 |

两次贪心解码的轮数和步数有差异，复跑时请检查仿真器的成功判定。本机的 `runs/libero-4b/REPORT.md` 收录了各回合的结果、抓取画面和可用的回放视频，`work/versions/` 保存了各环境的依赖版本。另一次验证在服务启动期间被终止，未进入仿真回合。

## 查看结果

每次启动都会打印输出目录，默认为 `runs/libero-4b/<任务>_s<种子>_<时间>/`。查看终端最后一行的 `record` 路径，读取其中的 `result.json`。以 `success` 判断是否完成任务，用 `end`、`errors`、`turns` 和 `step` 排查失败原因。LIBERO 启动脚本正常退出也可能出现任务失败。网关目录 `server_logs/gateway_records/` 中另有逐次请求的同名文件，只用于检查 HTTP 状态和用时。

vLLM 和网关随评测脚本退出。SAM3 是可复用的服务，结束实验后可用以下命令查看状态和释放显存。

```bash
bash harness/scripts/sam3_service.sh status 18300
bash harness/scripts/sam3_service.sh stop 18300
```

## 查看带标注的回放

在 `dev` 分支上，照常执行 `bash examples/eval/eval_libero_4b.sh` 即可。通过本地 `rua_harness.benches.run --bench libero` 完成的回合默认录制，包括任务失败的回合。等终端最后一行出现 `replay` 路径，即可打开与 `result.json` 同目录的 `replay.mp4`。本机已安装支持 `libx264` 的 FFmpeg。若更换机器，需确保 `ffmpeg` 在 PATH 中可用。

视频按 LIBERO 的 20 Hz 播放动作，工具调用会短暂停留。底部的 `SIM TIME` 是仿真时间。外部相机和腕部相机显示当前控制步。右侧会按调用显示原始 `robot.look()` 图片、掩码或伪彩色深度图。保留上一张 `look` 图片时，标题标出它的采集步。裁剪框、放大图、网格、像素与三维位置、夹爪参考点（TCP）和运动目标随相关调用显示。

顶部的 `WALL TIME` 显示当前画面对应的回合墙钟时间和 `result.json` 记录的回合总耗时。计时从仿真环境初始化开始，包含模型请求、工具和动作执行以及回合收尾。模型服务启动和视频导出另计。标注版会跳过等待，在工具画面停留时暂停计时。旧回合没有逐帧时间戳时，用动作调用的起止时间插值，以 `~` 标出。时间轴中的 `wall_source` 记录每个时间值的来源。

底部的蓝色表示初始化，黄色表示客户端等待模型请求的时间，绿色表示实际推进了仿真步数的动作调用，灰色涵盖其他工具与开销。模型请求包括通信时间，动作调用包括仿真、录制和数据传输。需要按实际速度观察等待和动作时，用下面的命令另存为 `replay_realtime.mp4`。原速版以 20 fps 采样，极短的工具调用可能在两帧之间完成。

```bash
# RECORD 指向包含 result.json 的回合目录。
PYTHONPATH=harness/src .venvs/harness/bin/python -m rua_harness.benches.libero.replay \
    "$RECORD" --realtime
```

| 视频标记 | 含义 |
| --- | --- |
| `SAM3 / TOOL` | 模型实际调用工具时返回或引用的掩码，编号对应 `replay/masks/` 中的 PNG。 |
| `SAM3 / REPLAY` | 在保存评测结果后，沿用截至该步已出现的最近三个不同文本提示，逐步对两路原图重新运行 SAM3。结果仅用于回放，不传给模型。 |

模型仅用点或框提示时，按调用时的原图显示相应掩码。不会把这些像素坐标套到后续画面。补分割可能漏检或误检，未检出时不沿用旧掩码。若 SAM3 服务中断，仍保留实际工具标注。帧号、步数与工具的对应关系见 `replay/timeline.json`，原始调用见 `replay/tools.jsonl`。

录制、传输和写盘会增加回合耗时。补分割与视频编码发生在 `result.json` 写入后，不计入其耗时。可用 `RUA_HARNESS_REPLAY_SAM=0` 跳过补分割，或用 `RUA_HARNESS_REPLAY=0` 关闭整套录制做计时对照。导出异常会在终端报告 `replay_error`，已保存的评测结果保持不变。

每回合保留 `replay/frames/` 中的无损双视角 PNG，约每 100 步 50 MB，批量运行时请预留磁盘空间。以下命令可用现有素材重新导出，省略 `--sam-url` 时只使用已有的分割缓存和工具记录。旧回合若只保存了每轮结束时的图片，就缺少导出逐步视频所需的素材。

```bash
# 将 RECORD 设为终端输出的 record 目录，里面应有 result.json 和 replay/。
PYTHONPATH=harness/src .venvs/harness/bin/python -m rua_harness.benches.libero.replay \
    "$RECORD" --sam-url http://127.0.0.1:18300
```

## 重建环境时使用

以下命令针对 Linux x86_64、Python 3.11、A100 80 GB。宿主环境已能运行 PyTorch 2.7.1+cu128 和 torchvision 0.22.1+cu128。使用中科大 PyPI 镜像，PyTorch 的 CPU 专用索引和模型下载地址单独配置。若使用代理，确保能够直接访问本机服务。

```bash
export PIP_INDEX=https://mirrors.ustc.edu.cn/pypi/simple
export PIP_INDEX_URL="$PIP_INDEX" UV_DEFAULT_INDEX="$PIP_INDEX"
export NO_PROXY="localhost,127.0.0.1,mirrors.ustc.edu.cn,download.pytorch.org,download-r2.pytorch.org,modelscope.cn,${NO_PROXY:-}"
mkdir -p work .venvs
python3.11 -m venv .venvs/tools
.venvs/tools/bin/python -m pip install uv==0.13.17 modelscope==1.40.3
UV="$PWD/.venvs/tools/bin/uv"

# 感知与控制环境复用宿主的 CUDA 版 PyTorch
python3.11 -m venv --system-site-packages .venvs/harness
.venvs/harness/bin/python -m pip install -r harness/requirements.txt \
  'setuptools==80.9.0' 'timm==1.0.22' 'huggingface-hub==0.36.2' \
  decord einops pycocotools scikit-image \
  'sam3 @ https://github.com/facebookresearch/sam3/archive/2d08d7312050b6f65b28f1b458cd91f8cd57814a.tar.gz'

# vLLM 使用单独的 CUDA 13 环境
"$UV" venv --python python3.11 .venvs/vllm
"$UV" pip install --python .venvs/vllm/bin/python \
  'vllm==0.28.0' 'transformers==5.10.4' ninja

# 仿真使用仓库固定版本的 LIBERO-PRO、MuJoCo 与 CPU 版 PyTorch
export VENV="$PWD/.venvs/bench-libero" DATA_DIR="$PWD/work/libero"
export EGL_LIB_DIR="$PWD/work/egl/usr/lib/x86_64-linux-gnu"
bash harness/scripts/setup/setup_libero.sh
```

容器需要 NVIDIA EGL 驱动。如果系统缺少 `libEGL.so.1`，先将发行版匹配的 `libegl1` 包解压到 `work/egl`，再执行上面的仿真安装脚本。该脚本会把库目录写入 `work/libero/env.sh`。本机使用 `libegl1_1.7.0-1build1_amd64.deb`。

## 权重

使用 ModelScope 的 `haodong123/Fast-RUA-4B-SFT` 和 `facebook/sam3`。检查文件的 SHA-256 可以判断下载的权重是否与本轮相同。

```bash
.venvs/tools/bin/modelscope download haodong123/Fast-RUA-4B-SFT --local-dir "$PWD/models/Fast-RUA-4B-SFT"
.venvs/tools/bin/modelscope download facebook/sam3 sam3.pt --local-dir "$PWD/models/SAM3"
sha256sum -c <<'SHA256'
9df2b14eab3608b60ad6dbdf07471ec4c2b64304561edd988aeeeb713123aab2  models/Fast-RUA-4B-SFT/model.safetensors
9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e  models/SAM3/sam3.pt
SHA256
```
