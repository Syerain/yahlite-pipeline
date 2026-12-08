# 标签词表资源调研与草案说明

本文件对应 `docs/roadmap.md` 中阶段 2 的第一项工作，即标签词表的资源调研。交付物为 `tags/taxonomy.json`，版本 `"1"`，共 94 条词条。本文件说明来源、可用性、推荐组合、词表结构、阈值标定方案、与阶段 1 的分工、不确定项与已知风险。所有结论均标注了可访问的 URL；凡未能取得原文的，如实记为未核实，不作推断性补全。

## 一、调研目标与判据

目标是为已存于 `photos.scene_emb` 的 1152 维 SigLIP2 图像向量准备文本侧词表，以便零样本打分。由此得出四条筛选判据：

1. 机器可读。清单能以文本或表格形式批量获取，而非只能人工抄录的网页。
2. 可转英文提示词。条目本身是名词短语或可自然嵌入 `a photo of ...` 的短语，而不是抽象编码或纯中文概念。
3. 与四分组结构相容。能落到内容、风格、构图、主观之一，且不强行跨组。
4. 许可与来源可追溯。便于后续在仓库内注明出处。

按上述判据，词表类资源（数据集类别表、属性清单）优先级最高；元数据标准类资源（IPTC、各类照片管理软件）只提供字段定义或用户自建标签机制，不能直接产出词表，仅作结构参照。

## 二、逐来源可用性评估

### 2.1 通用图像分类数据集

Open Images V7，条目 600 类（boxable）。可用性高。

- 下载页：https://storage.googleapis.com/openimages/web/download_v7.html
- 类别表 CSV：https://storage.googleapis.com/openimages/v7/oidv7-class-descriptions-boxable.csv
- 本次实际抓取的是同结构的 V5 版本：https://storage.googleapis.com/openimages/v5/class-descriptions-boxable.csv
- 粒度：物体级名词，含内衣、餐具、乐器、交通工具等细类；另有 600 类层级 JSON 可用于构造上下位关系。
- 许可：下载页提供逐图 `License` 字段（多数来自 Flickr，例如 CC BY 2.0），标注数据本身未在下载页给出统一许可条款。本项目仅引用类别名称，不复制图像，风险可忽略。
- 可否直接转为英文提示词：可以，但需包装为 `a photo of a ...`，且括号补充语（如 `Organ (Musical Instrument)`）需清洗。
- 与四分组的关系：只覆盖内容组的主体与物品，不提供风格、构图、主观维度。

Places365，条目 365 类场景。可用性高。

- 类别表：https://raw.githubusercontent.com/CSAILVision/places365/master/categories_places365.txt （本次直连超时）
- 可用镜像：https://cdn.jsdelivr.net/gh/CSAILVision/places365@master/categories_places365.txt
- 粒度：场景与场所，含 `indoor` 与 `outdoor` 后缀变体，编号 0 至 364。
- 许可：类别名称为事实性短清单，仓库代码为 MIT；数据集图像许可需另行确认，本项目不使用图像。
- 可否直接转为英文提示词：可以，下划线需还原为空格（`beach`、`forest/broadleaf`、`train_station/platform`）。
- 与四分组的关系：内容组场景类型的最佳来源，对风格、构图、主观无贡献。

COCO，80 类（论文标签表 91 行）。

- 标签表：https://cdn.jsdelivr.net/gh/amikelive/coco-labels@master/coco-labels-paper.txt
- 粒度：日常物件与人物，偏室内小物件，`street sign`、`hat`、`shoe` 等 11 类在 COCO 2017 中无实例标注，实际使用 80 类。
- 许可：标注通常记为 CC BY 4.0，本次未取得官方条款原文，记为未核实。
- 可否直接转为英文提示词：可以。
- 与四分组的关系：内容组补充，覆盖度小于 Open Images，但类名更口语化，更适合作为提示词。

### 2.2 图像美学与属性数据集

AVA 的 14 个摄影属性。可用性中高，原始论文页面抓取失败，但清单已从同行评议论文正文完整复核。

- 原始论文 PDF（抓取失败）：https://www.cs.ccu.edu.tw/~wtchu/courses/2013f_VQA/Lectures/AVA%20A%20large-scale%20database%20for%20aesthetic%20visual%20analysis.pdf
- 复核来源（抓取成功）：https://ar5iv.labs.arxiv.org/html/1412.4940 ，Marchesotti、Murray、Perronnin 的 IJCV 论文，正文明确列出 AVA 的 14 个摄影风格及其图像数：Complementary Colors 949、Duotones 1301、High Dynamic Range 396、Image Grain 840、Light on White 1199、Long Exposure 845、Macro 1698、Motion Blur 609、Negative Image 959、Rule of Thirds 1031、Shallow DOF 710、Silhouettes 1389、Soft Focus 1479、Vanishing Point 674。
- 粒度：摄影技法与画面效果，正对本项目的风格组与构图组。
- 许可：AVA 面向研究用途，本次未核实商业使用条款；本项目仅借用术语名，不复制图像与标注。
- 可否直接转为英文提示词：可以，需补成短语，例如把 `Soft Focus` 写成 `a photograph with soft focus and low sharpness`。
- 与四分组的关系：直接覆盖风格组 10 条与构图组 3 条，是本次草案中引用密度最高的单一来源。
- 注意：AVA 把 `Black & White` 合并进了 `Duotones`，因此要单独得到黑白词条必须自行归纳，不能声称引自 AVA。本表把两条并列存放，且不设父子关系，理由写在该条 note 中。

CLIP-IQA 质量维度。可用性高。

- 文档：https://lightning.ai/docs/torchmetrics/stable/multimodal/clip_iqa
- 内容：16 组正负提示词对，包括 quality（Good photo 与 Bad photo）、brightness、noisiness、colorfullness、sharpness、contrast、complexity、natural、happy、scary、new、warm、real、beautiful、lonely、relaxing。
- 粒度：图像质量与观感的粗维度，每维给出成对提示词，可直接照抄句式。
- 许可：文档对应 Apache-2.0 代码库，提示词随论文公开。
- 可否直接转为英文提示词：可以，且是本草案最直接的句式范本。
- 与四分组的关系：提供 score 型条目的判定方式（正负对比而非单句相似度），并对主观组给出可借用的语义对。

### 2.3 个人照片管理与元数据标准

IPTC Photo Metadata。可用性中，只提供字段定义，不提供词表。

- 标准页：https://iptc.org/standards/photo-metadata/
- 结论：该标准定义 Keywords、Caption、Creator 等属性，Keywords 为自由文本，行业并没有统一受控关键词表；IPTC 另有一套主题词表 Media Topics，面向新闻主题分类，粒度偏新闻事件，不适合个人照片的画面描述。因此第三条方向无法直接产出提示词，只能确认必须自建词表这一事实。

Immich。可用性高，但同样无固定词表。

- 标签文档：https://docs.immich.app/features/tags/
- 检索文档：https://docs.immich.app/features/searching/
- 结论：Immich 的标签是用户自建的层级标签，可读写 XMP `TagsList` 与 IPTC `Keywords`；语义检索是自由文本 CLIP 查询，官方给出的是模型选型表（含 SigLIP2 系列），并未内置受控标签集。这从反面印证了本项目的做法：若要得到稳定的中文标签体系，必须在应用层自建词表与阈值。其层级标签的设计也与本表新增的 `parent` 字段方向一致。

PhotoPrism。可用性低，页面可访问但正文未取得。

- 用户文档：https://docs.photoprism.app/user-guide/organize/labels/
- 开发文档：https://docs.photoprism.app/developer-guide/vision/label-models/
- 情况说明：两页均返回 200，但内容为站点导航，正文段落未进入可抓取范围。从目录结构可知其标签由可替换的分类模型产生，并支持自定义模型与标签规则，但未能取得其默认标签名单，因此本表不引用 PhotoPrism 的任何具体词条。

Lightroom。可用性低。

- 帮助页：https://helpx.adobe.com/lightroom-classic/help/keywords.html （重定向至 organize-photos-in-lightroom-classic/keywords.html）
- 情况说明：页面可访问，正文未能取得；从产品机制看，Lightroom 的关键词以用户自定义为主，配合关键词集与同义词，并未随软件提供固定词表。本次未发现可直接复用的官方清单，记为未取得。

Google Photos。不可用。

- 帮助页：https://support.google.com/photos/answer/6128838
- 情况说明：抓取失败，未取得任何类别名。Google Photos 的照片分类属于产品内部实现，未公开机器可读清单，本条方向记为失败。

### 2.4 零样本多标签研究中的词表构造方法

CLIP 提示词模板与类名改写。可用性高。

- Notebook：https://cdn.jsdelivr.net/gh/openai/CLIP@main/notebooks/Prompt_Engineering_for_ImageNet.ipynb
- 内容：80 条模板（`a photo of a {}`、`a close-up photo of a {}`、`itap of a {}` 等），论文报告模板集成可提升零样本精度；同一页面还记录了类名歧义的处理经验，例如 `nail` 被理解为指甲，故改写为 `metal nail`，`kite` 指定为猛禽并写作 `kite (bird of prey)`。
- 对本项目的直接含义：词条应是完整短语而非裸词；同一概念最好准备 3 至 5 个模板取平均；歧义概念要在 key 里加限定语。

零样本多标签的词表粒度分层。可用性中，仅取得题名与检索线索。

- 目标论文的补充材料（抓取失败）：https://openaccess.thecvf.com/content/ICCV2025/supplemental/Wang_Language-Driven_Multi-Label_Zero-Shot_ICCV_2025_supplemental.pdf
- 检索到的论文页（返回 202，正文为空）：https://www.semanticscholar.org/paper/Language-Driven-Multi-Label-Zero-Shot-Learning-with-Wang-Wan/fdc2585b244263fb231cb48f0d8e49b508034890
- 情况说明：题名 Language-Driven Multi-Label Zero-Shot Learning with Semantic Granularity 可确认存在，但正文未取得，故本文件不引用其任何具体方法细节或指标。可记录的只有方向性判断：多标签零样本普遍需要处理同义扩展与粗细粒度共存的问题。本表用两件事部分应对，一是给 key 加限定语以压缩歧义，二是引入 `parent` 字段表达粗细粒度。两者均为自行设计，不是引用。

补充确认的一手依据是 AVA 论文自身对属性来源的说明：72 个摄影挑战被合并为 14 个风格类，说明把细碎原始标签合并为中等粒度属性是可查证的既有做法。

### 2.5 起点中未能使用的部分

Zenodo 记录 3601610（个人照片集主题标签本体）。不可用。

- https://zenodo.org/records/3601610
- https://zenodo.org/api/records/3601610
- 两次访问均返回域名解析失败（getaddrinfo ENOENT），本次环境无法连通该域名，未取得标题、许可与词表内容。因此本表不包含任何声称来自该本体的条目。

## 三、推荐组合方案

词表 94 条的来源归属如下。计数按主要依据归一次，不重复计入。

| 来源 | 条数 | 落在哪些组 | 说明 |
| --- | --- | --- | --- |
| AVA 14 摄影属性 | 13 | 风格 10，构图 3 | 术语与图像数均经论文正文复核，key 由术语改写为短语 |
| CLIP-IQA 维度与提示词对 | 10 | 风格 6，主观 4 | 借用成对比较语义与 warm、colorful 等表述 |
| Places365 场景类 | 12 | 内容 12 | beach、forest、street、sky、desert、mountain、park、kitchen、office、车站等 |
| Open Images 600 类与 COCO 80 类 | 16 | 内容 16 | 主体与物品，类名清洗后加 `a photo of` |
| 自行归纳 | 43 | 内容 22，风格 2，构图 11，主观 8 | 无外部清单可依，见第七节 |

分组的内部构成：

- 内容组 50 条：场景与地点 16 条，主体与物品 23 条，活动与人物状态 11 条。场景类型、主体、活动三类覆盖了 `doc.md` 中内容维度的要求，海滩、雪山、城市夜景、室内、街道、森林、天空、沙漠八项齐备。
- 风格组 18 条：黑白、高饱和、低饱和、暖色调、冷色调、逆光、剪影、极简、繁复、胶片感、夜景长曝、双色调、高动态范围、微距、动态模糊、柔焦、负片、白底亮调。
- 构图组 14 条：特写、全身、远景、俯拍、仰拍、平视、对称构图、中心构图、留白、浅景深、三分法、消失点、引导线、层次。
- 主观组 12 条：温馨、孤独、热闹、宁静、肃穆、活力、怀旧、压抑、浪漫、欢快、忧郁、神秘，全部为 score。

与 `doc.md` 的关系：`doc.md` 提到文件系统一组，其内容是元数据而非语义，不适合零样本文本比对，本次未纳入四分组，仍由既有元数据通道处理。

## 四、词表结构

顶层为对象，含两个键：`version` 为字符串 `"1"`，`items` 为词条数组。设置版本位的原因是后续标定结果、提示词模板数量与算法参数都需要与词表版本对应，便于追溯。字段定义如下：

| 字段 | 取值 | 说明 |
| --- | --- | --- |
| key | 英文短语 | 文本编码器的输入，完整短语而非裸词 |
| label | 中文，不超过 6 个汉字 | 仅作显示名，不参与编码 |
| group | 内容、风格、构图、主观 | 四选一 |
| kind | boolean、score | 前者通常呈有或无，后者只能给强弱 |
| fallback_quantile | 0.05 至 0.30，或 null | 兜底比例，含义见第五节，不是阈值本身 |
| parent | 同表内另一条 key，或 null | 上位概念，用于抑制同义堆叠与层级筛选 |
| experimental | true、false | 展示层默认不进入照片卡片前三位，但仍可筛选 |
| note | 字符串，可省略 | 判定依据、歧义与边界说明 |

`parent` 的用途有两处。展示层输出前三个标签时，若父标签已出现则抑制其子标签，避免同一概念重复占位。后续做层级筛选时，该字段直接构成树结构。当前共 14 条非空，跨组从属 1 条（微距归入特写），最长链为两级（微距、特写、人像），无环。

需要说明的两处空缺：俯拍、仰拍、平视三条在表内没有统一的构图上位条，按裁决置 null 并在 note 写明，抑制关系留待引入层级节点后再定；车站因站台多为半室外，不纳入室内。

`experimental` 标为 true 的 5 条为肃穆、浪漫、神秘、怀旧、全身。前四条是第八节第 2 条所述可靠性最低的主观标签，全身则因仅对含人照片有意义而标注。展示层若把 experimental 标签直接丢弃会造成漏标，正确做法是保留在筛选与详情中，只在前三位卡片上避让。

## 五、阈值标定方案：两遍制

固定分位等于固定命中率，与标签在库内是否可分无关，一个根本分不开的标签会硬凑出预设比例的噪声命中。因此分位数不再作为阈值本身，降级为兜底上限，标定改为两遍制。

第一遍，只存分数，不设阈值。

- 对全部 94 条 key 编码文本向量，与 `photos.scene_emb` 做矩阵乘，得到 3307 乘 94 的余弦分数矩阵。
- 分数原样落库，不做截断、不做二值化、不写 `photo_tags` 的启用位。
- 这一遍的产物是分布，不是标签。改词表或换模型时只需重跑本遍，全库在秒级完成。

第二遍，定阈值，再出标签。

- 对每个标签取出全库 3307 个分数，做一维两成分高斯混合拟合，得到两个成分的均值与权重，以及两成分的交叉点。
- 判据一：两成分均值差不小于 0.02 余弦。
- 判据二：较小成分的权重不低于 3%。
- 两条同时满足，取交叉点作为该标签阈值。
- 任一条不满足，判为不可分，退回 `fallback_quantile` 对应的分位值，并把它当作上限。
- 阈值写入数据库，不写入 JSON。JSON 只保留兜底意图与词表本身，避免把一次标定的偶然结果固化进版本化文件。

命名为兜底上限的原因：当高斯混合给出的交叉点比兜底分位更严格时以交叉点为准，因此实际命中数不会超过兜底比例。兜底分位只在标签不可分时兜住最坏情况。

本次据此下调 8 条兜底比例。肃穆、浪漫、神秘由 0.10 降至 0.06，忧郁由 0.10 降至 0.06，压抑由 0.10 降至 0.07，怀旧由 0.12 降至 0.08，孤独由 0.12 降至 0.08，全身由 0.12 降至 0.08。前七条的分数分布预期不出现清晰的两成分结构，兜底一旦被触发就会成为事实阈值，因此取 0.05 至 0.08 的下限区间。全身的合格样本只占含人照片，分母远小于全库，按全库分位取值会高估其命中比例。其余条目维持原值，作为上限使用是安全的。

## 六、与阶段 1 的分工

阶段 1 的确定性像素统计与阶段 2 的语义标签都能给出某些维度的判断，必须明确分工，避免同一维度被两套机制重复判定，也避免两套结果互相矛盾时无人裁决。

| 维度 | 负责方 | 依据 | 说明 |
| --- | --- | --- | --- |
| 饱和度、对比度、亮度、主色调、色温 | 阶段 1 | 缩略图像素统计 | 有物理定义，可复现，数值连续，适合区间筛选 |
| 黑白 | 阶段 1 主判，语义标签校验 | 像素统计 | 语义侧保留黑白条用于交叉校验，不进入前三位 |
| 截图 | 阶段 1 | 文件名规则 | 确定性判定，语义侧不再设条目 |
| 画面内容（有什么） | 阶段 2 | 文本图像对比 | 像素统计无法得到，只能靠语义 |
| 摄影技法与画面处理 | 阶段 2 | 文本图像对比 | 胶片感、长曝、双色调等属成像与后期特征 |
| 机位与构图关系 | 阶段 2 | 文本图像对比 | 需视觉关系理解，可靠性见第八节 |
| 观者感受 | 阶段 2 | 文本图像对比 | 可靠性最低，全部 score 且部分标 experimental |

三条边界规则：

1. 确定性优先。凡是阶段 1 能算出的量，筛选与排序以阶段 1 为准，语义标签只作校验与补充。典型是黑白与饱和、色温三组，两组都会给出结果，若不一致以像素统计为准，并把差异记入日志。
2. 语义侧不重复判定文件来源。原草案中的界面截图条已删除，因为阶段 1 已按文件名规则确定性判定截图，语义再判一次属重复且可靠性更低。保留的屏幕文字条描述的是画面内容（屏幕上有字），与文件是否为截图无关，两者不冲突。
3. 展示层按来源分层。卡片前三位优先取阶段 1 的确定性结论加内容组标签，风格与构图只作补充，experimental 标签一律不进前三位。

## 七、明确标注的不确定项

以下条目属于推断而非引用，需人工确认后再转正：

| 范围 | 状态 | 说明 |
| --- | --- | --- |
| 全部 94 条 key | 改写 | 即使类别名有出处，提示词句式均为本次构造，未经检索验证 |
| fallback_quantile 全部取值 | 先验猜测 | 未在真实分布上标定，仅表达该标签预期命中比例的上限 |
| parent 与 experimental 的取值 | 裁决给定 | 由项目方裁决指定，非外部依据，语义边界仍需人工确认 |
| 城市夜景、室内、日出日落、星空 | 自行归纳 | Places365 无对应类目或语义不匹配，`downtown` 与城市夜景不等价 |
| 屏幕文字、文档、商品、图表、手写笔记、霓虹招牌、群像 | 自行归纳 | Open Images 600 类与 COCO 无对应类目 |
| 活动组 11 条 | 自行归纳 | 数据集的活动类偏体育项目，与日常照片的活动语义不同 |
| 极简、繁复、黑白、逆光 | 派生或自拟 | 前两者与 CLIP-IQA 的 complex 与 simple 相关，后两者无对应清单 |
| 构图组 11 条 | 自行归纳 | 摄影教材通用概念，无机器可读清单可引 |
| 主观组 12 条 | 自行归纳 | 仅有 CLIP-IQA 的 4 组语义对可参照，中文名与英文短语的对应无外部依据 |
| 负片的 fallback_quantile | 置空 | 预期分布退化，先确认库内是否存在负片再定兜底与阈值 |

## 八、已知风险

1. 构图组的零样本可靠性偏低。机位（俯拍、仰拍、平视）与构图法则（三分法、消失点）都是关系型属性，需要模型理解主体在画面中的位置关系，而图像级对比学习向量只编码整体语义，不显式保留坐标。AVA 用分类器在专项数据集上训练这些属性，与用余弦相似度直接打分不是同一难度。建议本组只做粗排，阈值放宽并在展示层抽样复核。

2. 主观组可靠性最低。情绪是观看者的反应，不是画面属性；同一张照片在不同语境下既温馨也可怀旧。CLIP-IQA 之所以用正负提示词对，正是因为单向相似度无法定向。本组全部标为 score，其中四条标 experimental，并在 note 中注明仅供参考，不建议进入硬筛选。

3. 分数跨标签不可比，这一点不会因为改用两遍制而消失。余弦相似度的绝对值受提示词长度、词频、语义宽窄影响，`a photo of the sky with clouds` 天然对多数照片给出较高分，`a photo of a desert with sand dunes` 则整体偏低。两遍制解决的是每个标签自己的阈值定在哪，并没有让 0.28 与 0.21 变成可比的大小。因此任何跨标签的排序、加权或取并集操作都必须在标签内部先做归一，不能直接比较原始余弦值。

4. 两遍制的失效情形需要预先接受。高斯混合对单峰或长尾分布会拟合失败，此时阈值退化为兜底分位，实际效果仍是固定命中率，只是这次是显式的兜底而非默认行为。0.02 余弦与 3% 权重两个判据是全局超参，未在库内验证；期望最大化对初始化敏感，建议固定随机种子并按分数排序后取分位点初始化。

5. 尾部标签的统计不稳定。全库 3307 张时，0.05 分位对应约 165 张，0.30 分位对应约 992 张。尾部标签（沙漠、烟花、婚礼、负片）在库内可能不足几十张，分位点落在极稀疏区间，阈值对分布形状敏感，重复标定会漂移。

6. 概念包含只被部分解决。`parent` 目前覆盖 14 条，室内与办公室、水面与海滩与船只、植物与花卉、文档与手写笔记、天空与星空与飞机、人像与特写与全身、动物与宠物这些主要包含关系已表达。仍靠 note 处理的包括聚会与热闹（跨组相关）、食物与用餐（对象与活动）、压抑与忧郁（同向情绪），这三对不宜用父子表达，抑制会丢失信息。

7. 提示词敏感性未经实测。同一概念换一种说法，分数与阈值都会变。CLIP 论文的做法是同概念多模板取平均，本表每条只给一个 key，实施阶段建议在打分脚本里对同一 key 展开 3 至 5 个模板后再跑第一遍，否则阈值不可迁移。

8. 中文只作显示名，不参与编码。按 `docs/roadmap.md` 的约定，中文不进文本编码器，因此本表不评估 SigLIP2 的中文能力。若将来要用中文做检索，需要单独验证，不能沿用本表的分数与阈值。

9. 阈值写库带来 schema 变更。两遍制要求第一遍的分数与第二遍的阈值都落库，`tags` 表需要承载阈值与标定参数，`photo_tags` 需要承载分数。这与阶段 2 已计划的表结构相比可能多出若干列，属实施前需确认的事项。

## 九、交付与校验

- 文件：`tags/taxonomy.json`，UTF-8 无 BOM，2 空格缩进，顶层为对象，含 `version` 与 `items`。原 `tags/taxonomy.draft.json` 已删除，避免两份词表并存。
- 规模：94 条，内容 50，风格 18，构图 14，主观 12；boolean 63，score 31；experimental 为 true 的 5 条；parent 非空的 14 条；fallback_quantile 为 null 的 1 条。
- 校验：以 `python -c` 读取原始字节后确认无 BOM，用 `json.load` 成功解析，检查 label 长度均不超过 6 个汉字、key 与 label 均无重复、parent 均为 null 或同表内其他 key、父子链最长两级且可终止、fallback_quantile 全部落在 0.05 至 0.30 或为 null、文本中不含 U+2014 与全角方括号。

## 十、参考链接汇总

- https://storage.googleapis.com/openimages/web/download_v7.html
- https://storage.googleapis.com/openimages/v7/oidv7-class-descriptions-boxable.csv
- https://cdn.jsdelivr.net/gh/CSAILVision/places365@master/categories_places365.txt
- https://cdn.jsdelivr.net/gh/amikelive/coco-labels@master/coco-labels-paper.txt
- https://ar5iv.labs.arxiv.org/html/1412.4940
- https://lightning.ai/docs/torchmetrics/stable/multimodal/clip_iqa
- https://cdn.jsdelivr.net/gh/openai/CLIP@main/notebooks/Prompt_Engineering_for_ImageNet.ipynb
- https://iptc.org/standards/photo-metadata/
- https://docs.immich.app/features/tags/
- https://docs.immich.app/features/searching/
- https://docs.photoprism.app/developer-guide/vision/label-models/
- https://helpx.adobe.com/lightroom-classic/help/keywords.html
