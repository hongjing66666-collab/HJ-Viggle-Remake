# HJ Viggle Remake

让 Viggle Remake 视频换人支持长视频（15～20 秒以上）的 ComfyUI 节点包。可以和官方 Viggle 节点包同时安装，也可以单独使用。
A ComfyUI node pack that lets Viggle Remake swap people in long videos (15–20 s and more). Works next to the official Viggle pack or on its own.

## 节点 / Nodes

| 节点 / Node | 功能 / What it does |
|---|---|
| **HJ Viggle Remake Conditioning** | 把源视频、参考图、提示词和原音频编码成条件，`frames` 最多 10000 帧（官方是 345），长视频可以直接用；可接两套提示词，第 1 套给第 1 个窗口，第 2 套给其余窗口。 / Encodes the source video, reference images, prompt and soundtrack; `frames` up to 10000 (official: 345). Takes a second prompt for the windows after the first. |
| **HJ Viggle Remake Noise** | 按官方参考脚本的顺序生成初始噪声，同一个 seed 出同样的视频。 / Draws the starting noise in the reference script's order, so a seed gives the same video. |
| **HJ Viggle Remake Long Video** | 关键帧撤除 + H3 上下文窗口 + 按窗口切源视频，一个节点完成长视频分窗口生成。 / Keyframe Until + H3 context windows + per-window source slicing in one node. |

### Long Video 节点做什么 / What the Long Video node does

1. **Keyframe until**：sigma 低于 `keyframe_until` 后撤掉关键帧，和官方节点逻辑一样。
   Drops the keyframes below `keyframe_until`, same as the official node.
2. **Context windows**：直接调用 ComfyUI 自带的 `MiniMax H3 Context Windows`，把长视频分窗口生成。
   Calls ComfyUI's own `MiniMax H3 Context Windows` to render the video window by window.
3. **Slice source**：官方窗口只切目标画面，不切源视频，后面的窗口会重复开头的动作。这一步让每个窗口只看到自己那一段源视频。用的是 ComfyUI 窗口的官方回调接口，不改 ComfyUI 的任何文件。
   The official windows slice only the target, not the source clip, so later windows repeat the opening. This step gives each window only its own part of the source, through the context handler's official callbacks. Nothing in ComfyUI is patched.
4. **Extra refs, first window only**：`extra_refs_first_window_only` 打开时（默认），第 1 个窗口带全部参考图，第 2 个窗口起只保留图1。回调里把多余的 image 参考块从 `minimax_refs` 里去掉，并按同样的顺序重建 `cond_video_latents`；`layout` 一并丢掉，由模型前向按新的 refs 重建，所以段数和行数始终对得上。
   With `extra_refs_first_window_only` on (default) window 1 carries every reference image and every later window keeps only picture 1. The callback drops the extra image blocks from `minimax_refs` and rebuilds `cond_video_latents` in the same order; `layout` is dropped too so the model rebuilds it from the trimmed refs, keeping segments and rows consistent.
5. **Second prompt**：Conditioning 的 `prompt_rest` 一填，第 2 个窗口起就改用这套文本，第 1 个窗口仍用 `prompt`。实现上是按窗口替换 `c_crossattn`（文本嵌入），文本只在第一次用到时跑一次 `condition_proj + token_refiner`，之后缓存，不会每步重算。`prompt_rest` 留空 = 全部窗口都用 `prompt`，行为和以前完全一样。
   With `prompt_rest` filled in, every window after the first uses that text and window 1 keeps `prompt`. Implemented by replacing `c_crossattn` (the text embedding) per window; the text goes through `condition_proj + token_refiner` once and is cached, not recomputed every step. Leaving `prompt_rest` empty means every window uses `prompt`, exactly as before.

### 两套提示词 / Two prompts (Conditioning)

| 输入 / Input | 默认 / Default | 说明 / Notes |
|---|---|---|
| prompt | — | 第 1 个窗口（视频只有一窗时就是全部）用的提示词 / text for the first window (the whole video when it fits in one) |
| prompt_rest | 空 | 第 2 个窗口起用的提示词；留空则全部用 `prompt` / text for the windows after the first; empty = all windows use `prompt` |
| rest_drops_extra_pictures | true | `prompt_rest` 里不带 `<Picture 2>` 及以后的标记，与"后续窗口只给图1"的默认一致；若你在 Long Video 里保留了全部参考图，就把它关掉 / leaves the `<Picture 2>...` labels out of the second text, matching the default reference trimming; turn it off if you keep every reference image in every window |

注意 / Note：`prompt_rest` 的文本里同样包含 `<Video 1>` 和按 2 fps 切分的整段时间标签，两套文本只有正文不同，前缀完全一致。
The second text carries the same `<Video 1>` and whole-clip 2 fps time labels; only the prompt body differs.

## 安装 / Install

1. 需要 **ComfyUI 0.44.0 或更新**（带 MiniMax H3 上下文窗口）。版本低了三个节点会**全部**不出现，原因见下面的"找不到节点"一节。 / Needs **ComfyUI 0.44.0+** (MiniMax H3 context windows).
2. 下载本仓库：页面右上角 **Code → Download ZIP**，解压后把整个文件夹放进 `ComfyUI/custom_nodes/`，重启 ComfyUI（不是刷新页面）。
   或者用 ComfyUI Manager：**Manager → Install via Git URL**，填本页地址。
   Download: **Code → Download ZIP**, unzip into `ComfyUI/custom_nodes/`, restart ComfyUI (restart the process, not just the browser).
   Or ComfyUI Manager: **Manager → Install via Git URL** with this page's URL.
3. 模型按官方说明下载：H3 fl2va 底模 + Viggle swap LoRA（用 `LoraLoaderBypassModelOnly` 加载）、qwen3vl 文本编码器、视频和音频 VAE，见 [Viggle/Viggle-Remake](https://huggingface.co/Viggle/Viggle-Remake) 的 `COMFYUI.md`。
   Models as in the official `COMFYUI.md`.
4. 节点 ID 是 `HJViggleRemakeConditioning` / `HJViggleRemakeNoise` / `HJViggleRemakeLongVideo`，分类 `HJ Viggle Remake`。**从旧版升级的工作流**里这三个节点会显示成"未知节点"，重新添加一次即可；其余 ComfyUI 节点不受影响。
   Node ids are `HJViggleRemake*`, category `HJ Viggle Remake`. Workflows saved with the old ids show those three nodes as missing — add them again; nothing else is affected.

## 用法 / Usage

```
模型 + LoRA → HJ Viggle Remake Long Video → BasicGuider ─┐
HJ Viggle Remake Conditioning → positive → BasicGuider     ├→ SamplerCustomAdvanced
                                  → positive → HJ Viggle Remake Noise
                                  → latent ─────────────────────┘
```

| 参数 / Input | 默认 / Default | 说明 / Notes |
|---|---|---|---|
| keyframe_until | 0.9 | 保持 0.9 / keep 0.9 |
| context_length | 124 | 窗口帧数，17n+5（124 ≈ 5.2 秒） / window frames, 17n+5 |
| context_overlap | 39 | 重叠帧数，17n+5 / overlap, 17n+5 |
| fuse_method | pyramid | 窗口融合方式 / blending |
| freenoise | true | 改善窗口衔接 / better blending |
| split_conds_to_windows | false | Viggle 用不到，保持关闭 / leave off |
| slice_source | true | 每个窗口只看自己那段源视频；关掉 = 官方原样行为 / off = plain official behaviour |
| extra_refs_first_window_only | true | 第 1 个窗口用全部参考图（图1+图2…），之后每个窗口只用图1；关掉 = 每个窗口都用全部参考图 / window 1 gets every reference image, later windows keep only picture 1; off = every window gets all references |

`frames` 必须是 17n+5；接长视频时用数学节点把总帧数向下取成 17n+5 再送进 `frames`。
`frames` must be 17n+5; for long clips round the total frame count down to 17n+5 with a math node.

## 找不到节点？ / Nodes missing?

装完后菜单里没有 `HJ Viggle Remake` 分类，按顺序查：

1. **ComfyUI 版本**：`comfyui_version.py` 里的版本必须 ≥ 0.44.0。低于这个版本时 `nodes.py` 第 31 行的 `import comfy.context_windows` 会失败，**三个节点会一起消失**（不是只少一个）。
2. **目录层级**：必须是 `custom_nodes/HJ-Viggle-Remake/__init__.py`（文件夹名字随便，但 `__init__.py` 要在第一层），不能套两层、也不能把 `.py` 直接丢进 `custom_nodes/`。
3. **重启进程**：改自定义节点后必须重启 ComfyUI，刷新浏览器无效。
4. **看控制台**：找 `Cannot import ... custom_nodes ... module for custom nodes` 或 `IMPORT FAILED` 那几行。
5. **看版本号**：`python -c "import comfy.context_windows"` 能通过才说明版本够新。

Node ids live in `HJViggleRemake*` under the `HJ Viggle Remake` category. If they are missing, check the ComfyUI version first (≥ 0.44.0), then the folder layout, then restart the process.

## 许可 / License

Apache-2.0，见 `LICENSE` 和 `NOTICE`。包含源自 Viggle Remake 官方 ComfyUI 节点包的代码（Apache-2.0，© 2026 Viggle AI）。模型权重不在本仓库内，按 MiniMax H3 Community License 分发。
Apache-2.0, see `LICENSE` and `NOTICE`. Contains code derived from the official Viggle Remake ComfyUI pack (Apache-2.0, © 2026 Viggle AI). Model weights are not included.

Powered by [Viggle Remake](https://huggingface.co/Viggle/Viggle-Remake)
