# 工作交接

本文件用于交接开发状态。读这一份应当足以在一天内接手。

日期基准: 2026-12-09。

## 一、一句话状态

人脸分组这条主干已具备生产级稳健性并有测试覆盖；像素统计与零样本语义标签已落地并在真实库上跑通；界面已改为 Vue 单页应用并接入了标签展示与单标签筛选。多标签组合检索、专用模型层与规模扩展尚未开始。

## 二、仓库与分支

仓库位于 `Q:\Dev\Projects\yahlite-labeling-pipeline`，远端 `git@github.com:Syerain/yahlite-pipeline`。

`main` 停在 `193aeb2`，全部开发工作在 `dev` 上。当前 `dev` 领先 `main` 十四笔提交，已推送至 `origin/dev`。按既定决策，不合并到 `main`。

```
4e8178b feat: 标签展示与单标签筛选
6c736ee docs: 路线图状态表更新至阶段 2 完成
0ef9f1d feat: L1 零样本语义标签与两遍制标定
e79610b docs: README 补充像素统计层与运维命令
b482f43 docs: 词表 v1 与标签资源调研
9b2b2fa feat: L0 确定性像素统计层与运维命令
e6400ed docs: 记录下一阶段路线与六项决策
fc17b74 docs: 补记 WebUI 重构的实施状态
db624ef refactor: WebUI 改为 Vue 前端并拆分传输层与领域层
5d5aa93 docs: 冻结 WebUI API 契约与前端重构评估
1df7272 tests: 新增数据库层回归测试 25 项
f230f78 tests: 新增聚类与场景模块回归测试 26 项
85e57be preprocess: 修复三处数据丢失路径
e197b99 dev: 数据安全、性能与可复现性改造
```

## 三、运行环境

三条前置条件缺一不可，换机或重启后先核这三条。

### 1. Python 环境

`Q:\CONDA\envs\yah`，Python 3.10.21。关键版本：torch 2.5.1+cu121 且 CUDA 可用、onnxruntime-gpu 1.19.2、transformers 5.17.0、scikit-learn 1.7.2、opencv 4.11.0、insightface 0.7.3、imagehash 4.3.2。

该环境由 `J:\BACKUP\bak_CONDA\bak-261206+conda-env+YAH.tar` 经 conda-pack 还原，已验证导入与 CUDA 均正常。若环境损毁，按归档内 README 还原，最后一步必须执行 `Scripts\conda-unpack.exe` 修正前缀。

依赖清单以 `requirements.txt` 为准，其中 torch 与 torchvision 是 CUDA 12 构建，需从 PyTorch 索引安装。

### 2. 模型

SigLIP2 权重实际存放于 `H:\yah\model\siglip2-so400m-patch14-384`，共 6 个文件 4370.5 MB。项目内 `models\siglip2-so400m-patch14-384` 是指向它的目录联接，因此 `scene_embed.py` 的本地优先逻辑可直接命中，不必联网。

InsightFace 的两个模型已在 `%USERPROFILE%\.insightface\models` 下，`antelopev2` 为在用，`buffalo_l` 为回退。

### 3. 图库路径联接

数据库内 3321 条照片路径记录为 `H:\GLs-Ultra24\AIRSILK\...`，而实际目录名是 `H:\GLs Ultra 24\AIRSILK`（空格与连字符之差）。已在 `H:\GLs-Ultra24` 建立目录联接指向实际目录，全量路径解析率因此为 3321/3321。

若该联接丢失，原图预览会全部 404，而缩略图仍正常，表现为界面能浏览但点开无图。

### 4. 其他环境事实

显卡 RTX 3060 12 GB。功耗上限曾被设为 100 W，但重启后已回到 170 W，说明该设置不持久。需要时以管理员权限执行 `nvidia-smi -pl 100`，本机 UAC 策略为管理员静默提权，可用已安装的 `gsudo` 完成。

WebUI 默认端口 8766。原先 8765 被 `semi-paperless-note` 服务占用，现该服务已停、8765 空闲，但默认值仍保持 8766，未回改。

Node 24.17.0，npm 11.19.0，registry 已指向国内镜像，装依赖无需代理。

## 四、架构与模块

五段结构：输入、预处理、特征提取与分析、管理、输出。

`src` 下十二个模块：

| 模块 | 职责 |
| --- | --- |
| `config.py` | 全部常量、路径、阈值、CUDA DLL 注入 |
| `db.py` | 五张表的 schema 与迁移、连接 |
| `preprocess.py` | 阶段一：扫描、哈希、pHash 去重、EXIF、缩略图、质量分、像素统计 |
| `face_extract.py` | 阶段二：人脸检测与 512 维嵌入 |
| `cluster_faces.py` | 阶段三：聚类、吸附、命名认领、整库备份、复核页 |
| `scene.py` | 套图连通分量、场景证据吸附与配对、缓存 |
| `scene_embed.py` | SigLIP2 场景向量与人像零样本打分 |
| `metrics.py` | L0 十七项确定性像素统计与回填 |
| `tagging.py` | L1 词表入库、批量打分、两遍制标定、标签报告 |
| `maintenance.py` | 运维：报错清单、孤儿缩略图清理、真值候选导出、库体检 |
| `webapi.py` | 领域层，十七个端点与路由表 |
| `webui.py` | 传输层，命令行、静态服务与 SPA 回退 |

`webui.py` 与 `webapi.py` 的分离是硬约束：`webapi.py` 内不得出现任何 HTTP 符号，否则传输层与领域层又会耦回去。

前端在 `frontend`，Vue 3 加 Vite 加 TypeScript，两个视图：`WorkbenchView` 复核工作台、`SortView` 机械分拣。设计令牌集中在 `tokens.css`，组件内不得出现字面颜色值。

文档在 `docs`：`api-contract.md` 接口契约、`refactor-assessment.md` 重构评估、`roadmap.md` 路线与实施状态、`tags-research.md` 词表来源调研、本文件。

## 五、数据资产

`data\photos.db` 为唯一状态载体，46.3 MB。五张表：

| 表 | 行数 | 说明 |
| --- | --- | --- |
| `photos` | 3321 | 28 列，含 `is_dup` 标记 166 行 |
| `faces` | 2726 | 512 维嵌入，其中 1899 张满足聚类质量门槛 |
| `persons` | 166 | 全部已命名，165 个已核查 |
| `photo_metrics` | 3307 | 十七项像素统计，缺的 14 张即历史损坏图片 |
| `tags` | 93 | 词表 v2，全部已标定阈值 |
| `photo_tags` | 307551 | 3307 乘 93，命中标记 36974 条 |

四份备份，均为整库快照，按时间顺序：`backup_schema_*`（精简死列前）、`backup_premetrics_*`（像素统计回填前）、`backup_pretags_*`（标签打分前）、`backup_prededup_*`（去重重算前，44.8 MB，与当时含 WAL 有关）。回退时按需选用。

`data\thumbnails` 3277 个文件 104.45 MB，与引用数一致，孤儿已清零。`data\faces` 1970 个裁剪图，只对满足质量门槛的脸生成。

`input\` 82 个测试用图，非真实图库。真实图库为 `H:\GLs Ultra 24\AIRSILK`，3540 个文件。

## 六、已完成能力

| 阶段 | 状态 | 关键数字 |
| --- | --- | --- |
| 数据安全与可复现 | 完成 | 三条丢数据路径修复；83 项测试；依赖与文档齐备 |
| WebUI 重构 | 完成 | `webui.py` 1543 行降至 250 行；Vue 前端；`GET` 只读化 |
| 阶段 0 基线收口 | 完成 | 孤儿缩略图清理 81 个；真值候选表 363 行；`--eval` 恢复 |
| 阶段 1 像素统计 | 完成 | 十七项统计；回填 3307/3321；灰度 25 例、截图 1253 例 |
| 阶段 2 语义标签 | 完成 | 词表 93 条；3307 张打分 2.1 秒；93 条全部标定 |
| 阶段 3 标签界面 | 完成 | 标签面板、标签筛选模式、卡片标签行；typecheck 与 build 通过 |

测试共 110 项，全部通过。分三份：`test_pure.py` 纯函数、`test_db_flow.py` 写路径与异常分支、`test_cluster_scene.py` 聚类与场景、`test_tagging.py` 词表与标定。验证强度另经变异测试：六个变异体全部被捕获。

## 七、未完成与已知问题

按优先级排列。前三条是明确缺陷，其余是能力缺口。

### 1. `/api/tag_photos` 的标签分字段命名与既有字段冲突

该接口返回的照片对象用 `score` 表示标签分，而 `Photo.score` 原本表示零样本人像分，两者在同名情况下后者被覆盖。后端、契约、前端三层实现一致，前端类型里也加了注释说明覆盖关系，因此当前不会出错，但任何后续在同一对象上同时需要两个分数的地方都会踩坑。

修法：三层同时改名为 `tag_score`，涉及 `src/webapi.py` 的 `tag_photos` 组装、`docs/api-contract.md` 两处、`frontend/src/api/types.ts` 的 `TagPhoto` 与 `WorkbenchView`、`PhotoCard` 的读取处。`top_tags` 数组内的 `score` 因嵌套无歧义，可保留原名。

### 2. `pHash` 近重复的实际判定未与确定性去重核对

近重复判据为 64 位 pHash 汉明距离不超过 8，本库标记 166 行占 5.0%。此前人工核对的样例均为同一幅画的不同版本，属正确判定。但阈值本身未经真值检验，若某类内容（例如同一场景连拍）出现系统性误判，当前没有机制发现。

建议：从 166 行中抽样 30 对人工复核，再决定阈值取 6、8 还是 10。阈值敏感性已测：4 时 165 对，6 时 239 对，8 时 331 对，10 时 513 对，12 时 773 对。

### 3. 真值表仍待人工修正

`data\gt_candidates.csv` 是候选表，363 行 129 个标识，`gt_person` 预填机器分组名。直接用预填值跑 `--eval` 属循环验证，结果无判别力。须人工把错分改正后方可用于阈值标定，`FACE_FLOOR` 的最终取值依赖于此。

### 4. 标签命中率是先验而非精度

本库 93 个标签的两成分分离度中位 1.33、最大 2.98，均未达到 3.0 的门槛，故混合模型分支实测未触发，全部走兜底分位。这意味着命中率严格等于词表 `fallback_quantile` 的先验设计值，不得作为标注精度汇报。

判断单个标签是否可信，应看 `tagging.py report` 中与确定性统计的一致性提升倍数。已测：黑白 7.59 倍可作候选生成、城市夜景 2.02 倍可用、高饱和 1.57 倍信号微弱、低饱和 0.99 倍无信号已被删除。

### 5. 能力缺口

多标签组合检索未做（按决策延后，接口与数据结构已留扩展位）。专用模型层未做：NSFW、姿态、服装、OCR。VLM 描述未做。近似最近邻未做，DBSCAN 仍为 O(n²)，十万级人脸是硬上限。前端无测试，无 CI。归属双写（`photos.person_id` 与 `faces.cluster_id`）未收敛，`SOLO_GID = -2` 哨兵值未清理。

## 八、关键决策与理由

这些决定都有实测依据，改之前请先读依据，不要凭直觉推翻。

标定门槛用相对判据而非绝对判据。初版用绝对均值差 0.02，实测各标签分数标准差仅约 0.018，单峰从中位数劈半即得 0.029，导致 78 个标签误入混合分支。改为分离度即均值差除合并标准差不低于 3.0，依据是劈半高斯的理论值约 2.65、真双峰通常在 4 以上。

语义词条不重复承担确定性维度。凡阶段一已能精确计算的饱和度、对比度、亮度、灰度、截图，一律由 `photo_metrics` 定论，语义词条只作候选生成与交叉校验。这是删除低饱和的依据。

标签筛选按分数降序而非按 id。命中集合只是先验的切点，真正的判别力在分数排序，故 `/api/tag_photos` 按分数降序返回，使用户看到的是最像的若干张。

英文提示词与中文显示名分离。SigLIP2 文本塔对中文支持程度未实证，英文提示是更稳的输入形态。

破坏性操作前必留退路。重聚类前 `VACUUM INTO` 整库备份并按质心认领旧命名；schema 迁移前备份；内容变化从删行改为原地更新；解码失败从 `INSERT OR REPLACE` 改为 UPSERT。

读不写。全部 GET 接口无副作用，组编码分配已从读取路径移出。

## 九、常用命令

均需先 `cd Q:\Dev\Projects\yahlite-labeling-pipeline`。

```
# 服务
Q:\CONDA\envs\yah\python.exe src\webui.py                 # http://127.0.0.1:8766
Q:\CONDA\envs\yah\python.exe src\webui.py --assign-codes   # 为未命名组补编码

# 流水线
Q:\CONDA\envs\yah\python.exe src\preprocess.py            # 阶段一
Q:\CONDA\envs\yah\python.exe src\face_extract.py          # 阶段二
Q:\CONDA\envs\yah\python.exe src\scene_embed.py           # 场景向量
Q:\CONDA\envs\yah\python.exe src\cluster_faces.py         # 阶段三，会备份并认领命名

# 特征层
Q:\CONDA\envs\yah\python.exe src\metrics.py               # 像素统计回填
Q:\CONDA\envs\yah\python.exe src\tagging.py sync          # 词表入库
Q:\CONDA\envs\yah\python.exe src\tagging.py score         # 打分
Q:\CONDA\envs\yah\python.exe src\tagging.py calibrate     # 标定阈值
Q:\CONDA\envs\yah\python.exe src\tagging.py report        # 标签报告，含一致性对照

# 运维
Q:\CONDA\envs\yah\python.exe src\maintenance.py db-stats
Q:\CONDA\envs\yah\python.exe src\maintenance.py prune-thumbs [--apply]
Q:\CONDA\envs\yah\python.exe src\maintenance.py export-gt
Q:\CONDA\envs\yah\python.exe src\maintenance.py report-errors

# 测试与前端
Q:\CONDA\envs\yah\python.exe -m unittest discover -s tests
cd frontend && npm install && npm run build && npm run typecheck
```

## 十、健康检查清单

接手后按此顺序确认系统正常，五步约两分钟。

1. `python -m unittest discover -s tests`，应为 110 项 OK。
2. `python src/maintenance.py db-stats`，看四张表行数、阶段分布、指标覆盖率、缩略图孤儿数。正常值：孤儿 0、缺失 0、指标覆盖 3307、`tags` 93。
3. `python src/tagging.py report`，看标签总数 93、有标签照片 2956、命中合计 36974、四组一致性数字。
4. 启动 `src\webui.py`，打开 `http://127.0.0.1:8766`，确认工作台能出图、左栏标签面板能出数、点标签能筛出照片。
5. `nvidia-smi`，确认 CUDA 可用；若要做场景向量或人脸提取，另确认功耗上限是否符合预期。

## 十一、风险与陷阱

数据库写入前无自动备份。`preprocess`、`face_extract`、`cluster_faces` 都会直接写库。重聚类有内置备份，其余没有。动这三个脚本前请自行备份。

`pHash` 去重会排除照片的后续处理。`is_dup = 1` 的照片不再参与人脸提取。若某类内容被系统性误判，会静默少处理一批照片。

标定阈值随库内构成漂移。阈值是分位值，库内增删数百张照片后两成分位置会移动，同一标签可能从混合分支跳到分位分支。`calibrate` 有漂移告警，阈值变动超过 0.01 即提示，留意该输出。

词表键集变化必须重新打分。`score` 会检测键集哈希不一致并拒跑，须加 `--force`。仅改中文名或说明不影响分数。

WAL 边车文件存在时备份不完整。备份前建议先 `python src\webui.py --checkpoint`。

## 十二、接手建议

第一步先跑第十节的健康检查，确认五步全绿再动代码。第二步读 `docs/roadmap.md` 与 `docs/refactor-assessment.md`，理解已做的取舍。第三步若要继续开发，建议顺序是：先修第七节第 1 条的字段命名缺陷（小且明确），再人工复核真值表以恢复阈值标定能力（这决定后续所有算法改动能否被量化评估），然后才考虑多标签检索或专用模型层。

不建议先做规模扩展。当前 1899 张合格人脸全量聚类 0.4 秒，换近似最近邻没有收益，只会引入新依赖与新的调参面。
