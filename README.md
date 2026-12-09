# yah!lite labeling pipeline

本地照片库自动标注流水线。它扫描一个输入目录，做内容哈希与感知哈希去重，提取人脸并把同一人聚成人物组，用场景向量识别同场景连拍的套图，最后提供一个纯标准库的浏览器复核工作台，把机器分组结果交给人工确认、合并、拆分与命名。

## 1. 项目简介

当前代码已实现的边界如下。

已实现：

- 阶段一，扫描、blake2b 内容哈希、pHash 近重复标记、EXIF 解析、缩略图与质量分。
- 阶段二，InsightFace antelopev2 批量人脸检测、对齐、512 维归一化向量、年龄与性别。
- 阶段三，两遍聚类（DBSCAN 加平均链接质心合并），噪声吸附，套图证据吸附，静态复核页与命名表。
- 场景向量，SigLIP2 图像向量写入数据库，可选零样本人像与非人像打分。
- 复核工作台，按池浏览、框选、移动、新建组、随机组编码、机器分拣建议、组内细分、组核查状态、人工分组导出与导入。

已实现的标签能力分两层。L0 为确定性像素统计，覆盖饱和度、对比度、亮度、色温、主色调、灰度与截图判定。L1 为零样本语义标签，词表 93 条，覆盖内容、风格、构图、主观四组。界面已支持标签展示与单标签筛选。

尚未实现：

- 多标签组合检索与模糊匹配。按既定决策延后，接口与数据结构已留扩展位。
- 服装、姿态与动作、全局频繁人脸统计、NSFW 评级。这些需要专用模型。
- OCR 文本与 VLM 图像描述。

需要说明的是，L1 标签的命中率等于词表的先验设计值，不是实测准确率。原因与判断方法见 `docs/handover.md` 第七节第 4 条。

对应到 `photos` 表，原先预留的 `tags`、`objects`、`ocr_text`、`ocr_done`、`vlm_desc`、`embedding` 六列因从无写入者已被移除，`init_db()` 会把历史库中的这六列一并删除。标签数据改存于独立的两张表 `tags` 与 `photo_tags`。人脸向量写在 `faces.embedding`，与 `photos` 表无关。

## 2. 环境准备

依赖清单见仓库根目录的 `requirements.txt`，全部条目精确固定，版本表导出自已验证的冻结环境（CPython 3.10.21，win-64）。

- Python 下限为 3.10。源码中的类型联合使用 `X | Y` 形式（PEP 604），该语法自 3.10 起有运行时定义。
- 安装命令见 `requirements.txt` 顶部注释。torch 与 torchvision 是 CUDA 12 构建，带 `+cu121` 本地版本标签，官方 PyPI 没有这两个变体，必须额外使用 `https://download.pytorch.org/whl/cu121` 索引。
- 运行环境假定为单机、单块 NVIDIA GPU、驱动可支持 CUDA 12。`scene_embed.py` 把模型与输入无条件搬到 `cuda` 与 `float16`，没有 CPU 回退路径，因此该阶段必须有可用 GPU；其余阶段在 CUDA 提供者缺失时会由 onnxruntime 回退到 CPU，但速度显著下降。
- Windows 专属注意事项：`onnxruntime-gpu` 1.19.2 会按文件名加载 `cudart64_12.dll`、`cublas64_12.dll`、`cudnn64_9.dll`，这些 DLL 只随 torch 分发在 `torch\lib` 下，不在系统 PATH 上。`config.py` 的 `ensure_cuda_dlls()` 用 `os.add_dll_directory()` 追加 `torch\lib` 并把该目录前置到 PATH，因此它必须在本进程第一次 import `onnxruntime` 或 `insightface` 之前调用。`face_extract.py` 与 `verify_face.py` 已在模块顶部调用；新增入口脚本时须照此顺序，否则会退化为 CPU 或直接报 DLL 缺失。
- 数据库为 SQLite，连接启用 WAL、`foreign_keys=ON`、`synchronous=NORMAL`。备份数据库前应执行一次 `python webui.py --checkpoint`，把 WAL 合并回主库文件。

## 3. 模型准备

流水线用到两个模型，都不在版本控制内。

InsightFace antelopev2（人脸检测、识别、年龄性别）：

- 首次使用由 insightface 自动下载约 280 MB 到用户主目录的 `.insightface\models\antelopev2`，路径由 `config.INSIGHTFACE_ROOT = Path.home() / ".insightface"` 决定。
- 已知坑（`config.py` 注释中记录）：该 zip 解压后带嵌套目录，需要把 `*.onnx` 文件上移一层到 `antelopev2` 目录内部，否则 `FaceAnalysis` 加载失败。
- 只加载 `detection`、`recognition`、`genderage` 三个模块（`FACE_ALLOWED_MODULES`）。
- 旧基线 `buffalo_l` 保留为回退：把 `config.py` 的 `FACE_MODEL_NAME` 改回注释里给出的值即可，但相似度阈值是按 antelopev2 标定的，切回后需要重新校准。

SigLIP2 场景向量：

- 需手工下载 `google/siglip2-so400m-patch14-384` 并放到项目根目录的 `models\siglip2-so400m-patch14-384`。
- `scene_embed.py` 启动时检查该本地目录是否存在，存在则优先使用该路径；缺失时回退到在线标识 `google/siglip2-so400m-patch14-384`，由 `transformers` 从 Hugging Face 拉取。
- 输出为 1152 维向量，转为 `float16` 后以 BLOB 存入 `photos.scene_emb`，每张约 2.3 KB。

## 4. 目录结构

源代码目录 `src`，9 个模块：

- `config.py`：全部常量与路径。`PROJECT_ROOT` 由 `__file__` 的两级父目录推出；`INPUT_DIR` 可用环境变量 `YAHLITE_INPUT` 覆盖；提供 `ensure_cuda_dlls()`、`create_dirs()`、`is_image()`。
- `db.py`：SQLite 连接与 schema。`SCHEMA` 是建表脚本，`init_db()` 幂等，负责对旧库补列（`scene_emb`、`image_uid`、`person_id`、`person_score`、`has_person`、`persons.reviewed`）、回填 `image_uid`、建索引；另提供 `table_counts()`、`stage_counts()`。以 `__main__` 运行时初始化数据库并打印表行数。
- `preprocess.py`：阶段一。扫描、blake2b 文件哈希、PIL 解码与 EXIF 转正、pHash、EXIF 解析、缩略图、质量分、精确与近重复标记。
- `face_extract.py`：阶段二。批量人脸检测与特征写入，流式提交，可断点续跑，支持 `--force`。
- `cluster_faces.py`：阶段三。聚类、噪声吸附、套图证据、复核页与命名表、组名应用、人工收编、阈值扫描、GT 评估。
- `scene.py`：场景工具。`build_tight_sets()` 算紧套图连通分量，结果在模块内按数据库标识、向量行数、最大 id 与阈值四元组缓存，并提供 `clear_cache()` 供写入方在数据变更后清空；`scene_attach()` 用套图证据吸附单脸照片的噪声脸；`scene_pair()` 在同套图内做噪声与噪声配对成新组。
- `scene_embed.py`：SigLIP2 场景向量写入，以及 `--person-score` 零样本人像打分。
- `verify_face.py`：冒烟测试。对 `input/` 全部图片或指定图片跑一次检测，打印活跃 provider、耗时、人脸尺寸与向量范数；GPU 未启用或未检出人脸时返回非零。
- `webui.py`：传输层。命令行入口、静态资源服务与 SPA 回退、请求解析与分发，不含任何业务逻辑，也不内嵌 HTML、CSS 或 JavaScript。
- `webapi.py`：领域层。全部端点处理函数与 `dispatch()` 路由表，纯逻辑，不含 HTTP 对象，可被测试直接调用。
- `metrics.py`：L0 确定性像素统计。十七项统计量的纯函数、`photo_metrics` 写入与历史回填，全部脱离数据库也可调用。
- `maintenance.py`：运维命令。损坏记录清单、孤儿缩略图清理、真值候选表导出、库体检。
- `tagging.py`：L1 零样本语义标签。词表入库、批量打分、两遍制阈值标定与标签报告。打分只做文本编码与矩阵乘，图像向量取自 `photos.scene_emb`，因此改词表无需重跑图像编码。

词表目录 `tags`：

- `taxonomy.json`：标签词表，顶层含 `version` 与 `items`。每条含英文提示词、中文显示名、分组、数据类型、兜底分位、父子关系与实验标记。英文提示词与中文显示名分离，是为了绕开 SigLIP2 文本编码器对中文支持程度未经实证这一问题。

前端工程 `frontend`（Vue 3 加 Vite 加 TypeScript）：

- `src/views/`：`WorkbenchView.vue` 复核工作台，`SortView.vue` 机械分拣。
- `src/components/`：照片网格与卡片、组列表、操作条、灯箱、右键菜单、确认框、提示。
- `src/composables/`：分组、分页池、选择集、提示四类可复用状态。
- `src/styles/tokens.css`：设计令牌的唯一来源，组件内不得出现字面颜色值。
- `src/api/`：请求封装与契约类型，口径与 `docs/api-contract.md` 一致。

文档 `docs`：

- `handover.md`：工作交接。当前状态、环境前置、数据资产、已知问题、关键决策依据、健康检查清单与接手建议。接手开发者应先读这一份。
- `roadmap.md`：阶段划分与实施状态，以及标签标定的方法论与实测结论。
- `api-contract.md`：全部端点的字段与语义，是后端与前端之间的唯一约定。
- `refactor-assessment.md`：WebUI 重构的保留、重构、精简三份清单与实施风险。
- `tags-research.md`：标签词表的来源调研，含各来源的可用性评估与失败来源记录。

运行时目录（均在 `.gitignore` 内，不随仓库分发）：

- `input/`：待处理照片。可被环境变量 `YAHLITE_INPUT` 指向别处。
- `data/`：`photos.db`、`thumbnails/`、`faces/`、`review.html`、`person_map.csv`、备份与人工分组快照。
- `logs/`：各脚本重定向输出（如 `preprocess.log`、`webui.log`）。
- `models/`：SigLIP2 权重。可指向外部目录，本机即以目录联接方式挂到 `H:\yah\model\siglip2-so400m-patch14-384`，避免在开发盘占用 4.3 GB。

前端构建产物 `frontend/dist` 与 `frontend/node_modules` 同样在 `.gitignore` 内，克隆后须自行构建，命令见第 6 节。

## 5. 流水线阶段

所有脚本都是平铺 import（例如 `import config as cfg`、`import db`），因此标准写法是先切换到 `src` 目录再执行：

```
cd src
python preprocess.py
```

在仓库根目录执行 `python src/preprocess.py` 也能解析到这些模块，因为 Python 会把脚本所在目录放进 `sys.path`；两种写法的效果相同，路径常量都从 `config.PROJECT_ROOT` 推出，与当前工作目录无关。下文命令一律按切换到 `src` 后的形式给出。

阶段一，扫描与去重：

```
cd src
python preprocess.py
```

递归扫描输入目录下所有图片扩展名（jpg、jpeg、png、webp、bmp、tif、tiff），对每个文件计算 blake2b-32 内容哈希，按 EXIF 方向转正后解码，写 `photos` 行并把 `processed_stage` 置 1。缩略图长边不超过 512、JPEG 质量 85，文件名取内容哈希前 32 位。质量分是拉普拉斯方差取对数后乘以曝光健康度，只用于挑封面。扫描结束后做两遍去重：先按 `file_hash` 精确分组，保留像素数最大的行并把其余行标记 `is_dup=1`、`dup_of` 指向保留行；再对未标记的行按 pHash 海明距离不超过 8 做近重复标记，同样保留像素数大的。去重每次先清空全表的 `is_dup` 与 `dup_of` 再全量重算，因此结果不依赖历史调用顺序。可断点续跑：若同一路径的行内容哈希相同且 `processed_stage >= 1` 则跳过；同一路径内容变化时原地更新该行，保留 id 与人工归属字段（`person_id`、`person_score`），删除该照片的 `faces` 行，清空 `scene_emb`，按新内容重算 `image_uid`，并把 `processed_stage` 置回 1，不删行也不重建。解码失败的路径会写入一行 `processed_stage=0` 且带 `error` 文本的记录。

输入目录可用环境变量覆盖，例如：

```
$env:YAHLITE_INPUT = "H:\GLs-Ultra24\AIRSILK"
python preprocess.py
```

阶段二，人脸提取：

```
python face_extract.py
python face_extract.py --force
```

取 `processed_stage=1` 且 `is_dup=0` 的照片（`--force` 时取 `processed_stage>=1`），逐张检测，写入 `faces` 行并把人脸裁图坐标、关键点、检测分、尺寸、512 维归一化向量、年龄、性别落库，随后把该照片的 `processed_stage` 置 2。单张照片的删除旧行、插入新行与推进阶段在同一个事务内完成，异常时整体回滚，因此重复执行不会累积，失败的照片保持原状可重试。每 100 张提交一次并打印进度与速率。单张失败写入 `photos.error` 并继续。进程结束前调用 `torch.cuda.empty_cache()`。

阶段三，聚类：

```
python cluster_faces.py
```

取 `det_score >= DET_SCORE_MIN` 且 `face_size >= FACE_MIN_PX` 的全部人脸（不区分是否已聚类），做两遍聚类：第一遍在 L2 归一化向量上跑 DBSCAN，余弦相似度阈值 `sim` 经 `eps = sqrt(2 - 2 * sim)` 换算为欧氏半径；第二遍用平均链接把平均相似度达到 `MERGE_SIM` 的簇并起来，修复过分裂。随后依次执行噪声吸附、套图证据吸附、套图内配对，最后把标签重编号为从 1 开始的连续整数，清空 `faces.cluster_id` 与整张 `persons` 表，按簇写回 `faces.cluster_id`，并为每个簇写一行 `persons`（质心、代表脸、成员数）。簇内最小成对相似度低于 `WEAK_LINK_SIM` 时会打印疑似混合簇告警。

场景向量（可选，但套图证据与场景相关命令依赖它，因此建议在聚类之前执行）：

```
python scene_embed.py
```

对 `scene_emb IS NULL` 的照片按批（16 张）编码，优先读缩略图，读不到再读原图，写入 `photos.scene_emb`。中断后重跑只处理仍为空的照片。

复核，两条并行路径：

```
python cluster_faces.py --review
python webui.py
```

`--review` 从数据库现有状态重建静态产物：`data/faces/<face_id>.jpg` 人脸裁图、`data/review.html` 复核页、`data/person_map.csv` 命名表。`webui.py` 启动浏览器工作台（见下一节），适合逐池分拣。

## 6. 常用命令

`cluster_faces.py` 的六种运行模式，按命令行优先级从高到低为 `--apply`、`--claim`、`--review`、`--eval`、`--scan`、默认：

- 默认（无上述开关）：全量重聚类并写库，不生成任何产物文件。可用 `--sim` 覆盖聚类阈值、`--attach` 覆盖噪声吸附阈值（`<= 0` 关闭吸附）、`--pair` 覆盖套图内配对阈值（`<= 0` 关闭配对）。
- `--review`：只读数据库并重建裁图、复核页与命名表，不改动聚类结果。
- `--scan`：阈值扫描，只读。对 `SCAN_SIMS`（0.60 到 0.80）逐个聚类并打印簇数、噪声比例与各簇规模；`--sims 0.5,0.6,0.7` 可自定义扫描列表。
- `--apply <csv>`：读取 `cluster_id,name` 两列的命名表，把名字写进 `persons`；表头行会自动跳过，无法解析的行忽略。通常直接使用 `--review` 生成的 `data/person_map.csv`。
- `--claim <NAME> <FACE_IDS>`：人工收编。把逗号分隔的 `face_id` 归入同名人物，该人物不存在则新建 `cluster_id`（取 `faces` 与 `persons` 两侧最大编号加一），并同步刷新被迁入簇与被迁出簇的 `persons` 行（成员数、质心、代表脸）。
- `--eval <gt_csv>`：对照人工标注评估。GT 表列为 `gt_person,filename,det_score,face_size`，按文件名相同且检测分相差不超过 0.02、人脸尺寸相差不超过 3 像素做最近邻配对，打印匹配数、未匹配项、成对精确率、召回率、F1 与分裂度（每个 GT 人物平均横跨的簇数）。评估会跑完整聚类链路，但只打印指标，不写库。

`scene_embed.py`：

- `python scene_embed.py`：写入场景向量。
- `python scene_embed.py --person-score`：对已有场景向量的照片做零样本文像分流打分，用 6 条正向提示与 7 条反向提示分别取最大相似度，把正向得分写入 `person_score`，把 `pos > neg` 写入 `has_person`（1 或 0），并打印最像与最不像人像的若干张。该模式需要先完成嵌入。

`webui.py`：

- `python webui.py`：在 `127.0.0.1:8766` 启动工作台（端口来自 `config.WEBUI_PORT`），Ctrl+C 停止。8765 已被本机另一服务占用，故默认端口取 8766。
- `python webui.py --export <csv>`：导出人工分组快照，列为 `image_uid,filename,group_id,group_name,source`；`source` 为 `manual` 表示人工指定，`machine` 表示仅有机器聚类来源，`unassigned` 表示未归属。
- `python webui.py --import-assignments <csv>`：按 `image_uid` 恢复人工分组，只处理 `source == manual` 的行；组按 `group_name` 复用或重建，因此与组编号重排无关，适合重聚类或换库之后使用。
- `python webui.py --checkpoint`：执行 `PRAGMA wal_checkpoint(TRUNCATE)`，备份前使用。
- `python webui.py --assign-codes`：为历史遗留的未命名组一次性分配组编码。组编码的分配已从读取路径移出，现在只发生在聚类重建之后、新建组接口与该维护命令中。

工作台内部要点：组编码格式为 `G-EE-` 加五位数字（`GROUP_BATCH` 为 `EE`，`GROUP_DIGITS` 为 5），`name` 为空的组界面上以 `#<id>` 兜底显示；旧的四位编号 `G-1703` 会在启动时幂等地升位成 `G-EE-01703`。照片池分五类：已归组聚合池 `grouped`（跨组浏览，口径与统计中的已归组数一致）、噪声池 `noise`（未归组但有人脸或 `has_person=1`）、独立组 `solo`（`person_id = -2`）、非人像池 `nonperson`（未归组且无人脸、非人像），以及按组号取单个组。左栏另有标签面板，按内容、风格、构图、主观四组折叠展示 93 条标签及其命中数，点击任一标签切换为主区的标签筛选模式，该模式按照片在该标签上的原始分数降序排列，因此靠前的是最像的照片而不是按先验比例抽出的一批。冒烟主动效标签在面板上有视觉标记。标签筛选当前只支持单标签。全部接口的字段与语义见 `docs/api-contract.md`。

前端开发与构建：

```
cd frontend
npm install
npm run build        # 产出 frontend/dist，由 webui.py 直接托管
npm run typecheck    # vue-tsc 类型检查
npm run dev          # 开发期热更新，代理 /api、/thumbs、/image 到 127.0.0.1:8766
```

后端只认 `frontend/dist`。若该目录不存在，`python webui.py` 仍可启动，但访问根路径会返回一段提示构建命令的纯文本。

`metrics.py`：

- `python metrics.py`：为尚无指标行的照片回填像素统计，优先读缩略图，读不到再读原图。支持 `--limit N` 与 `--dry-run`。重复执行只处理仍缺失的行，因此可随时补跑。
- `python metrics.py --dry-run`：只统计待回填数量，不写库。

`maintenance.py`：

- `python maintenance.py db-stats`：库体检。打印三表行数、阶段分布、指标覆盖率、已命名与已核查组数，并做缩略图一致性检查，输出 `thumb_path` 非空行数、去重后引用数、缺失数与孤儿数。只读。
- `python maintenance.py report-errors`：列出 `processed_stage=0` 的损坏记录与源文件是否存在。只读。
- `python maintenance.py prune-thumbs [--apply]`：找出未被任何 `thumb_path` 引用的孤儿缩略图。默认只打印数量与体积，加 `--apply` 才删除，删除前把清单写入 `logs/prune-thumbs-<时间戳>.txt`。孤儿数等于目录文件数减去去重后的 `thumb_path` 非空路径数，不能用照片总数相减，因为照片总数含空 `thumb_path` 的行与共用缩略图的重复行。
- `python maintenance.py export-gt [--out PATH] [--per-person N] [--noise N]`：导出真值候选表，列与 `--eval` 期望的格式一致。`gt_person` 预填机器分组名，噪声样本用唯一标识 `noise_001` 起编号且每张照片至多一条。该文件是候选表，须人工改正后才可用于评测，直接用预填值评测属循环验证。

`tagging.py`：

- `python tagging.py sync`：把 `tags/taxonomy.json` 同步进 `tags` 表。以 `key` 为唯一键 UPSERT，保留已有阈值与标定参数；词表中已删除的条目会从库中删除并级联清理其分数。词表条目集合变化后必须重新打分。
- `python tagging.py score`：对全部有场景向量的照片计算与全部标签的余弦相似度，只写原始分数，不设阈值。若检测到词表键集与库中上次打分不一致，会拒跑并要求显式加 `--force`。
- `python tagging.py calibrate`：逐标签标定阈值。先尝试一维两成分高斯混合，分离度与较小成分权重同时达标时取两成分交点；否则退回该标签 `fallback_quantile` 对应的分位值。随后回填 `hit`，人工置为 1 的行不被覆盖。阈值相对上一轮变动超过 0.01 或取阈值方式改变时会告警。
- `python tagging.py report`：标签报告。打印分组分布、覆盖率、各标签命中数与阈值、需复核清单，以及与确定性统计的一致性对照（含基线与提升倍数）。

需要如实理解的一点：本库 93 个标签的两成分分离度中位 1.33、最大 2.98，均未达到 3.0 的门槛，因此混合模型分支实测未被触发，全部标签走兜底分位。这意味着命中率严格等于词表的先验设计值，它是先验而非实测准确率，不得作为标注精度汇报。要判断某个标签是否可信，应看 `report` 中与确定性统计的一致性提升倍数，提升接近 1.0 表示该标签在该维度上没有信息量。

运行单元测试（标准库 unittest，不需要 pytest）：

```
cd ..
python -m unittest discover -s tests -v
```

## 7. 数据模型

三张表，建表语句与迁移逻辑都在 `db.py`。

`photos`：一张照片一行，`path` 唯一。除文件元信息（`filename`、`ext`、`file_hash`、`file_size`、`mtime`、`width`、`height`）外，还有去重状态（`is_dup`、`dup_of`）、EXIF 派生的 `shot_time`、`gps_lat`、`gps_lon`、`camera`、`orientation`、`quality_score` 与 `thumb_path`，以及流程字段 `processed_stage`、`error`、`created_at`、`updated_at`。人脸与场景两类派生数据分别落在 `faces` 表和 `scene_emb`、`person_score`、`has_person` 列。

`faces`：一张人脸一行，`photo_id` 外键指向 `photos`，删除照片时级联删除。存 `bbox`（四元组 JSON）、`kps`（五点 JSON）、`det_score`、`face_size`（边框面积开方，单位为像素）、`embedding`（512 维 float32 原始字节，已 L2 归一化）、`age`、`gender`、`cluster_id`。

`persons`：一个人物组一行，主键 `cluster_id`，另有 `name`、`rep_face_id`、`face_count`、`centroid`（float32 字节）、`updated_at`，以及迁移补上的 `reviewed`（人工是否已核查）。

`processed_stage` 是阶段游标：0 表示该行只有错误占位信息（解码失败等），1 表示阶段一完成，2 表示阶段二人脸提取完成。阶段二按 `processed_stage=1` 取待处理照片，阶段三不读该列，而是直接按检测分与人脸尺寸筛选。解码失败时走 UPSERT：新路径插入一行 `processed_stage=0` 并带 `error` 文本，已有路径只刷新 `error` 与 `updated_at`，不改动 `processed_stage`、人脸与人工归属。此处不能用 `INSERT OR REPLACE`，因为 `path` 有 UNIQUE 约束，替换会先删行，`faces` 随外键级联删除，`person_id` 与 `quality_score` 也会一并归零。

`image_uid` 是内容寻址标识，规则为字符 `i` 拼接 `file_hash` 的前 24 个十六进制字符。`preprocess.py` 在插入新行时即写入该列，同一算式也用于内容变化时的原地更新；`db.init_db()` 负责对历史上 `file_hash` 非空而 `image_uid` 为空的行回填。之所以在插入时立即写入，是因为工作台的 `/image/<uid>` 与 `/api/move` 都以 uid 为主键，若留待下次迁移才补齐，两次运行之间新增的照片将无法预览也无法移动。因为取自内容哈希，换数据库或移动文件目录都不会失效，这是工作台以 uid 作为移动、导出、导入主键的原因。同一个文件内容存在精确重复时，多行会共用同一 uid，这属于预期语义，去重由 `is_dup` 机制负责，不靠 uid 唯一性。

组归属同时存在于两处，二者并不自动同步：

- `photos.person_id`：照片级归属，工作台的移动、导出、导入只改这一列，取值为 `persons.cluster_id` 或特殊值 `-2`（独立组）。
- `faces.cluster_id`：人脸级归属，聚类脚本与 `--claim` 写这一列，工作台的新建组、拆分、接受子组、删组也会改它。

工作台展示照片时用 `COALESCE(p.person_id, 多数人脸簇)` 计算有效组号，即人工归属优先，没有人工归属时回退到该照片内出现次数最多的人脸簇。因此人工移动过的照片与聚类结果可以并存，但也意味着同一张照片的两个字段可能指向不同的组。

`photo_metrics`：一张照片一行，主键与外键都是 `photo_id`，删除照片时级联清理。存十七项确定性像素统计，包括饱和度与明度的均值标准差、亮度均值标准差、曝光健康度、灰度比例与裁剪比例、色相圆均值与集中度、暖色比例、色温代理、主色集中度、长宽比，以及灰度与截图两个布尔判定。统计量单独成表而非并入 `photos`，因为主表刚由 34 列精简至 28 列，十七个统计量混进去会让主表既不合适整行扫描也不合适逐列筛选。灰度判定要求灰度比例不低于 0.98 且裁剪比例不高于 0.30，后者用于排除过曝欠曝导致饱和度塌陷的彩色照片。截图判定只依据文件名，因为本库照片多为转存或重编码所得，尺寸已被改写。

`tags`：标签字典，一行一个标签。存英文提示词 `key`、中文显示名 `label`、分组 `grp`（列名避开 SQL 保留字 `group`）、数据类型 `kind`、父标签 `parent_key`、实验标记 `experimental`、兜底分位 `fallback_quantile`、标定后的 `threshold`、标定统计 `stats_json` 与词表 `version`。`stats_json` 保存两成分均值权重标准差、分离度、是否采用混合模型，以及标定超参与上一轮阈值，使历史标定可复现、漂移可追溯。

`photo_tags`：照片与标签的多对多表，主键为 `(photo_id, tag_id)`，两列都是外键且级联删除。存原始分数 `score`、命中标记 `hit`、人工标记 `manual` 与打分时的词表版本。打分与标定分两遍：`score` 只写分数，`calibrate` 才写 `hit`，因此改阈值不需要重新打分，改词表才需要。

## 8. 关键阈值

以下阈值均定义在 `config.py`，除标注者外都由实验标定，改动需要重新评估。

| 常量 | 值 | 含义 |
| --- | --- | --- |
| `CLUSTER_SIM` | 0.65 | 聚类相似度阈值，DBSCAN 的余弦门槛，换算为 `eps = sqrt(2 - 2 * sim)`。注释记录的平均链接下 P=1.0 平台为 0.64 到 0.68，取中点 |
| `ATTACH_SIM` | 0.58 | 噪声吸附阈值，噪声脸与簇内成员平均相似度达标即归入；`<= 0` 关闭 |
| `SET_SIM_TIGHT` | 0.90 | 紧套图判定，照片场景向量余弦达到此值视为同一套图，取连通分量 |
| `SET_PAIR_SIM` | 0.55 | 同套图内噪声与噪声配对成新组的人脸相似度门槛；`<= 0` 关闭 |
| `FACE_FLOOR` | 0.45 | 套图归簇的人脸相似度下限，低于此值即使同套图也不吸附，防止跨人误吸。该阈值在套图证据缺陷修正后才真正生效，取值未经实证校验，见已知限制第 11 条 |
| `MERGE_SIM` | 0.50 | 第二遍质心合并阈值，比聚类阈值宽松，用于修复过分裂 |
| `DBSCAN_MIN_SAMPLES` | 3 | DBSCAN 邻域最小样本数。注释记录 ms=3 时 P=1.000、R=0.935，ms=2 时 P=0.924 存在误并 |
| `FACE_MIN_PX` | 64.0 | 人脸最小可用尺寸，按边框面积开方计，小于该值不参与聚类与复核产物 |
| `DET_SCORE_MIN` | 0.5 | 参与聚类与复核的最低检测分，与检测阈值同源但语义独立，便于分开调整 |
| `DET_THRESH` | 0.5 | 检测器置信度阈值 |
| `DET_SIZE` | (640, 640) | 检测器输入尺寸 |
| `EMBED_DIM` | 512 | 人脸向量维度 |
| `WEAK_LINK_SIM` | 0.50 | 簇内最小成对相似度低于此值告警，疑似混合簇 |
| `SCAN_SIMS` | 0.60 到 0.80 | `--scan` 默认扫描集，步长 0.05 |
| `BATCH_COMMIT` | 100 | 阶段一与阶段二的数据库提交粒度，单位张 |

不在 `config.py` 但同样影响结果的常量：`preprocess.py` 的 `THUMB_MAX_SIDE = 512`、`THUMB_JPEG_Q = 85`、`PHASH_DUP_HAMMING = 8`（近重复海明距离上限），`cluster_faces.py` 的 `RECLAIM_SIM = 0.80`（重聚后按质心认领旧命名的门槛），`scene_embed.py` 的批大小 `BATCH = 16`，`webui.py` 的 `SOLO_GID = -2` 与每页 80 张的分页大小。

## 9. 已知限制

1. 聚类是全量内存计算。`load_qualifying()` 一次性取出所有合格人脸的向量并堆叠为矩阵，DBSCAN 在稠密矩阵上计算邻域，第二遍合并还要对簇两两求平均相似度。现有实现无法扩展到十万级人脸，量级上升需要改为近似最近邻或分批方案。
2. 重新聚类仍会清空 `persons` 表与 `faces.cluster_id`，但在破坏之前已做两件事：一是用 `VACUUM INTO` 把整库备份到 `data/backup_recluster_YYYYmmdd_HHMMSS.db`；二是快照所有有名簇，重聚后按质心余弦做贪心一对一认领（`RECLAIM_SIM = 0.80`），只回写 `name` 与 `reviewed`，不改簇号。因此一个新簇最多认领一个旧名，当新簇数少于旧有名簇数时必然有名字无法回收，认领与丢失的数目会打印在 `name reclaim` 一行。用真实库实测（166 个有名簇、重聚后 115 个新簇）认领 109 个，达到可认领上限 115 的 94.8%。仍需注意：组号会重排，`photos.person_id` 上的人工归属不在保护范围内，重聚前仍建议执行 `python webui.py --export <csv>`。
3. 重聚类只清 `faces.cluster_id` 与 `persons`，不清 `photos.person_id`。人工归属会残留为指向已删除组号的悬空引用，展示层仍会优先采用它，因此重聚后建议立即导入备份或人工清理。
4. 前端产物不入版本库。克隆后必须先在 `frontend` 下执行 `npm install` 与 `npm run build`，否则访问根路径只会看到提示构建的纯文本。
5. 没有任何 CI。测试共三份，`tests/test_pure.py` 覆盖纯函数，`tests/test_db_flow.py` 覆盖插入、原地更新、去重与解码失败四条写路径，`tests/test_cluster_scene.py` 覆盖命名认领、整库备份、套图缓存与场景吸附，合计 83 项，使用合成数据与内存 SQLite。仍不覆盖 GPU 推理与 HTTP 路由，前端也没有任何测试。
6. 阈值标定于特定域（美颜与亚洲人脸，基于 antelopev2）。换模型、换数据域或换相似度度量后，0.65 这类数值不再成立。
7. `scene_embed.py` 假定 GPU 可用且为 CUDA 12 构建，代码中没有 CPU 回退，也没有显存不足的批大小自适应。
8. `scene_pair()` 为新组取 `labels.max() + 1` 作为组号。重聚类后标签重编号为 1 到 N，但 `persons` 表里可能存在更大的历史编号（`--claim` 与工作台新建组都取两侧最大编号加一），因此新组号可能与既有组号重复，该路径没有冲突检查。
9. `scene.build_tight_sets()` 的结果在进程内缓存，键为数据库标识、向量行数、最大 id 与阈值。若在同一进程内改写 `scene_emb` 而行数与最大 id 都不变，缓存不会失效，写入方应调用 `scene.clear_cache()`。现有写入方 `scene_embed.py` 没有调用，因为聚类在独立进程中读取，缓存天然是最新的。
10. 数据库为单文件 SQLite，未做多进程写并发保护；同时运行两个写库脚本（例如聚类与工作台）存在锁竞争风险。
11. `scene_attach()` 的套图证据此前把噪声标签 `-1` 一并计入。由于单脸噪声照片的 `photo_lab` 取值为 `-1` 而非 `None`，候选脸自身所在的套图必然把 `-1` 写进证据集，于是当套图内恰有一个真实簇时，证据集恒为二元，被 `len(ev) != 1` 拦下，设计意图中的吸附从未发生；而纯噪声套图的证据集恰为 `{-1}`，会把标签 `-1` 写回 `-1`，只抬高计数。该缺陷已修正为构造证据时剔除 `-1`。此前 `FACE_FLOOR = 0.45` 附着于死代码，从未被实证校验；修正后首次生效，真实库上吸附 48 张、噪声率由 54.6% 降至 52.0%，代价是弱链簇由 11 增至 20。按 0.45 到 0.65 扫描可得吸附量 48、40、33、22、0 与弱链簇 20、17、15、14、11，建议据此重新确定该阈值。
12. `data/ground_truth.csv` 与当前库已不对应：用 `--eval` 实测 27 条真值匹配 0 条，因此现阶段无法用 GT 定量比较聚类改动，任何阈值调整只能依赖噪声率、弱链簇数与人工抽检。
