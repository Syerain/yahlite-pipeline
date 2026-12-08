"""阶段二: L1 零样本语义标签的词表同步、全库打分与逐标签阈值标定。

四个子命令与本模块的职责一一对应:

    sync       校验 tags/taxonomy.json 并同步进 tags 表, 保留已标定的阈值
    score      用 SigLIP2 文本塔对 photos.scene_emb 中已有的图像向量做余弦打分
    calibrate  逐标签做一维两成分高斯混合标定, 写入阈值并回填命中位
    report     只读汇总, 供标定后核对

约定见 docs/roadmap.md 第四节: 词表是仓库内可版本化的文件, 英文提示词与中文
显示名分离; 打分只做文本编码与矩阵乘, 因为图像向量已存于 photos.scene_emb;
阈值逐标签独立确定, 因为零样本余弦相似度跨标签不可比, 全局固定值会让命中数
严重失衡。

纯函数与副作用严格分离: 词表校验、分位计算、两成分标定与命中判定都不接触
数据库, 也不加载模型, 可脱离重依赖单独测试。重型依赖按需惰性导入: sync 与
report 只需 numpy, calibrate 额外需要 scikit-learn, 只有 score 需要 torch 与
transformers。

有两条关于读数的结论写在这里, 以免被反复误解。

一, 两峰交点切分目前是备用路径。在本库 3307 张照片上实测, 94 个标签的两成分
分离度中位数 1.33、最大 2.98, 无一条达到 CAL_MIN_SEPARATION, 说明这批零样本
分数在本库内普遍单峰, 不存在可用的两峰结构。这是负向结论而非缺陷, 因此现阶段
所有标签都走兜底分位, 命中率严格等于词表 fallback_quantile 的先验设计值。该数字
是先验, 不是实测准确率: 它由词表设计者指定, 与模型好坏无关, 汇报时不得把它当作
标注精度使用。

二, 阈值的绝对值随库内构成漂移。既然命中率恒等于设计值, 库内增删照片时阈值就会
跟着移动, 于是跨时间的两批分数不可直接比较绝对大小。stats_json 同时存有
threshold 与 calibrated_at, 单次标定本身可复现; 需要跨期比较时应当比较命中集合
而非分数或阈值。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np

import config as cfg
import db

# 词表文件的缺省位置。sync 每次运行都重新读这个文件, 不在模块级缓存解析结果:
# 词表是与代码分开演进的资源, 缓存会让库内条目与磁盘内容悄悄分叉。
TAXONOMY_PATH = cfg.PROJECT_ROOT / "tags" / "taxonomy.json"

# 分组与数据类型的允许取值, 与词表的四个分组一一对应。字符串直接写中文而不
# 用常量映射, 是因为它们同时是库内取值与界面上的显示名, 中间再套一层代号只会
# 让校验失败时的报错难以对照原文件。
GROUPS = ("内容", "风格", "构图", "主观")
KINDS = ("boolean", "score")

# 词条必须带的字段。note 是可选的说明, 只存在于词表文件里, 不入库。
REQUIRED_FIELDS = ("key", "label", "group", "kind", "fallback_quantile",
                   "parent", "experimental")

# label 的长度上限按字符数而非字节数计: 显示名要排进照片卡片的一行小字, 8 个
# 汉字已是该行的极限, 超过就会被截断。
LABEL_MAX_CHARS = 8

# key 里允许出现的 ASCII 标点: 空格、句点、逗号、撇号、连字符。提示词是自然
# 短语, 出现中文或全角标点说明作者把显示名误当成了提示词, 那样编码出来的向量
# 与中文能力无关, 分数也就没有意义。
KEY_PUNCTUATION = " .,'-"

# 标定超参。刻意不放进 config.py: config.py 装的是可调的业务阈值 (聚类相似度、
# 人脸下限之类), 而这一组是算法本身的超参, 应当与代码版本一同冻结。放进配置
# 会让同一条词表在不同机器、不同时间标定出不同的阈值, 事后无法归因差异来自
# 代码、配置还是数据。每次标定的实际取值会随结果写进 tags.stats_json。
#
# 为什么用相对判据而不是绝对均值差: 绝对量 (例如 "均值差 0.02 以上") 不随分数
# 尺度归一化, 而余弦相似度的分布宽度因模型、因标签而异。本库实测各标签分数的
# 标准差在 0.017 至 0.020 之间, 单一高斯被从中位数劈成两半时两成分均值差约
# 1.6 倍总体标准差, 恰好越过 0.02, 于是 94 条里有 78 条被误判为双峰, 命中率
# 被抬到 40% 至 70%, 与词表设计的 5% 至 30% 系统性偏离。改用均值差除以合并
# 标准差 (separation) 之后, 单峰劈半的理论值约 2.65 (两成分均值在正负 0.798
# 倍总体标准差处, 各成分标准差为 0.603 倍总体标准差, 故 separation 约为
# 1.596 除以 0.603), 真正的双峰通常在 4 以上。3.0 恰好落在两者之间, 且与库容量、
# 分数尺度都无关, 不必随数据量重调; 若取 1.0 或 2.0, 被劈半的高斯依然通过,
# 这条判据就等于没有约束。
CAL_MIN_SEPARATION = 3.0   # 两成分分离度下限, 即均值差除以合并标准差
CAL_MIN_WEIGHT = 0.03      # 较小成分权重的接受下限, 低于此值视为离群点而非成分
CAL_RANDOM_STATE = 0       # 固定初始划分, 同一份分数重复标定得到同一结果
CAL_BISECT_EPS = 1e-6      # 二分法的区间收敛容差, 与分数入库保留的 6 位小数同量级
CAL_BISECT_MAX_ITER = 200  # 二分法迭代上限, 正常情况下二十余次即收敛
CAL_DRIFT_LIMIT = 0.01     # 相邻两轮阈值之差超过此值即判为漂移并告警

# 打分与回填的提交粒度, 与 config.BATCH_COMMIT 的语义一致: 每批一次提交,
# 中断后重跑只需补未完成的批次。
DEFAULT_BATCH = 100

# report 的两条告警线。命中率高于 60% 说明词条过于宽泛, 低于 0.1% 说明词条在
# 本库几乎不存在或分数整体偏低, 两者都需要人工复核词条本身。
WIDE_HIT_RATE = 0.60
TAIL_HIT_RATE = 0.001


class TaxonomyError(ValueError):
    """词表读取或校验失败。消息里逐条列出不合规的条目, 便于直接对照 JSON 修正。"""


# ---------------------------------------------------------------- 词表读取与校验

def load_taxonomy(path=None) -> dict:
    """读取词表文件, 返回解析后的字典, 不做结构校验。

    读盘与解析失败分别给不同的消息: 前者通常是路径写错, 后者是文件正在被编辑
    或落盘不完整, 两者的处置方式不同, 混为一谈会让排查多走弯路。
    """
    path = Path(path) if path is not None else TAXONOMY_PATH
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise TaxonomyError("无法读取词表 {}: {}".format(path, exc)) from exc
    try:
        doc = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise TaxonomyError("词表 {} 不是合法 JSON: {}".format(path, exc)) from exc
    if not isinstance(doc, dict):
        raise TaxonomyError("词表顶层应为含 version 与 items 的对象, 实际为 {}".format(
            type(doc).__name__))
    return doc


def _is_ascii_key(text) -> bool:
    """判断 key 是否为非空、首尾无空白、只含 ASCII 英文字母与规定标点的短语。

    除字符集之外还要求至少含一个字母: 纯数字的 key 能通过字符集检查, 但它在
    文本编码器里没有语义, 与 "提示词必须是自然短语" 的约定相悖。
    """
    if not isinstance(text, str) or text != text.strip() or not text:
        return False
    if not any(ch.isascii() and ch.isalpha() for ch in text):
        return False
    for ch in text:
        if ch.isascii() and (ch.isalnum() or ch in KEY_PUNCTUATION):
            continue
        return False
    return True


def _find_parent_cycle(parents: dict):
    """在 子键 到 父键 的映射里找出一个环, 返回环上的键序列, 无环返回 None。

    当前词表最长两级从属 (微距 到 特写 到 人像), 但校验不能依赖这个当前事实:
    层级随词表修订而变, 而环会让任何按父键上溯的展示逻辑陷入无限循环。每个键
    只有一条出边, 因此顺着父键走一遍并记录走过的节点即可判定。
    """
    settled = set()
    for start in parents:
        path = []
        node = start
        while node is not None and node not in settled:
            if node in path:
                return path[path.index(node):] + [node]
            path.append(node)
            node = parents.get(node)
        settled.update(path)
    return None


def validate_taxonomy(doc):
    """校验词表, 返回 (版本号, 规范化条目列表)。

    规范化把 JSON 的字段名换成列名 (group 改 grp, parent 改 parent_key), 并把
    experimental 折成 0 或 1, 于是写库那一侧不必再猜字段名。任一条不合规即抛出
    TaxonomyError, 且消息一次列全: 逐条报错会让人改一轮跑一轮, 而词表修订通常
    是一次改多处。

    校验只判断词表自身的完整性, 不推断也不补全层级: parent 为 null 的条目保持
    null。层级是设计者对词义关系的判断, 由代码自动补一个上位条, 等于凭空造出
    一批没人审阅过的从属关系, 而展示层会照着它做包含与抑制。
    """
    if not isinstance(doc, dict):
        raise TaxonomyError("词表顶层应为含 version 与 items 的对象")

    errors = []
    version = doc.get("version")
    if not isinstance(version, str) or not version.strip():
        errors.append("version 必须是非空字符串")
        version = ""
    items = doc.get("items")
    if not isinstance(items, list) or not items:
        raise TaxonomyError("items 必须是非空数组")

    seen_key = {}
    seen_label = {}
    normalized = []
    for index, item in enumerate(items):
        where = "第 {} 条".format(index + 1)
        if not isinstance(item, dict):
            errors.append("{} 应为对象".format(where))
            continue
        missing = [name for name in REQUIRED_FIELDS if name not in item]
        if missing:
            errors.append("{} 缺字段 {}".format(where, ", ".join(missing)))
            continue

        key = item["key"]
        label = item["label"]
        if isinstance(key, str) and key:
            where = "{} (key={})".format(where, key)

        if not _is_ascii_key(key):
            errors.append("{} 的 key 必须是非空 ASCII 英文短语, 首尾不得有空白".format(where))
        elif key in seen_key:
            errors.append("{} 的 key 与第 {} 条重复".format(where, seen_key[key] + 1))
        else:
            seen_key[key] = index

        if not isinstance(label, str) or not label.strip():
            errors.append("{} 的 label 必须是非空字符串".format(where))
        elif len(label) > LABEL_MAX_CHARS:
            errors.append("{} 的 label 长度 {} 超过上限 {}".format(
                where, len(label), LABEL_MAX_CHARS))
        elif label in seen_label:
            errors.append("{} 的 label 与第 {} 条重复".format(where, seen_label[label] + 1))
        else:
            seen_label[label] = index

        group = item["group"]
        if group not in GROUPS:
            errors.append("{} 的 group 为 {}, 只能是 {}".format(
                where, group, "、".join(GROUPS)))

        kind = item["kind"]
        if kind not in KINDS:
            errors.append("{} 的 kind 为 {}, 只能是 {}".format(
                where, kind, "、".join(KINDS)))

        quantile = item["fallback_quantile"]
        if quantile is not None:
            # bool 是 int 的子类, 必须先排除, 否则 true 会被当成 1.0 通过。
            if isinstance(quantile, bool) or not isinstance(quantile, (int, float)):
                errors.append("{} 的 fallback_quantile 必须是 0 至 1 之间的数或 null".format(
                    where))
            elif not 0.0 < float(quantile) < 1.0:
                errors.append("{} 的 fallback_quantile 为 {}, 应落在开区间 (0, 1)".format(
                    where, quantile))

        experimental = item["experimental"]
        if not isinstance(experimental, bool):
            errors.append("{} 的 experimental 必须是布尔值".format(where))

        parent = item["parent"]
        if parent is not None and not isinstance(parent, str):
            errors.append("{} 的 parent 必须是字符串或 null".format(where))

        normalized.append({
            "key": key,
            "label": label,
            "grp": group,
            "kind": kind,
            "parent_key": parent if isinstance(parent, str) and parent else None,
            "experimental": int(bool(experimental)),
            "fallback_quantile": None if quantile is None else float(quantile),
        })

    # 父键的第二遍检查要等全部 key 收齐: 词表里父条可以出现在子条之后 (海滩在
    # 水面之前, 微距在特写之前), 逐条检查会误报。
    keys = {item["key"] for item in normalized}
    parents = {}
    for item in normalized:
        parent = item["parent_key"]
        if parent is None:
            continue
        if parent == item["key"]:
            errors.append("{} 的 parent 指向自身".format(item["key"]))
            continue
        if parent not in keys:
            errors.append("{} 的 parent {} 不在词表内".format(item["key"], parent))
            continue
        parents[item["key"]] = parent

    cycle = _find_parent_cycle(parents) if parents else None
    if cycle:
        errors.append("parent 形成环: {}".format(" 到 ".join(cycle)))

    if errors:
        raise TaxonomyError("词表校验未通过, 共 {} 处问题:\n  {}".format(
            len(errors), "\n  ".join(errors)))
    return version, normalized


# -------------------------------------------------------------- 分位数与阈值标定

def _as_scores(scores) -> np.ndarray:
    """把分数序列统一成 float64 一维数组, 并滤掉非有限值。

    分数从库里取出时是 REAL, 正常不会出现 nan 或 inf; 这里仍过滤一遍, 是因为
    分位与混合拟合碰到 nan 时会静默给出 nan 结果, 既不报错也无法察觉。
    """
    if isinstance(scores, np.ndarray):
        arr = scores.astype(np.float64, copy=False).ravel()
    else:
        arr = np.asarray(list(scores), dtype=np.float64).ravel()
    if arr.size:
        arr = arr[np.isfinite(arr)]
    return arr


def quantile_threshold(scores, fallback_quantile):
    """取兜底分位阈值, 分数为空或兜底分位缺失时返回 None。

    fallback_quantile 的语义是预期命中率, 不是分位位置: 词表里写 0.15, 意为
    设计者希望该标签命中约 15% 的照片, 因此阈值取分数的 1-q 分位, 于是 score
    不低于阈值的那部分照片正好约占 q。若直接取 q 分位, 0.30 的天空会命中七成
    的库, 与词表的设计意图相反。docs/tags-research.md 第五节的换算可以印证:
    0.05 分位在 3307 张上对应约 165 张, 即 5% 而非 95%。
    """
    if fallback_quantile is None:
        return None
    arr = _as_scores(scores)
    if arr.size == 0:
        return None
    return float(np.quantile(arr, 1.0 - float(fallback_quantile)))


def fit_two_components(scores):
    """用一维两成分高斯混合拟合分数, 返回按均值升序排好的成分参数。

    返回字典含 means、weights、stds、mean_diff、minor_weight、pooled_sigma 与
    separation; 样本不足或拟合失败 (分数全同、协方差退化) 时返回 None, 由调用方
    退回分位阈值。成分编号由 GaussianMixture 内部决定, 没有语义, 这里按均值升序
    重排, 使下游的二分法与报告都按同一方向解释 "较小成分" 与 "较大成分"。

    separation 是均值差除以两成分标准差的合并值, 即均值差以多少倍合并标准差计。
    用相对量而不是绝对均值差, 理由见 CAL_MIN_SEPARATION 上方的注释: 余弦分数的
    分布宽度随标签而变, 绝对量会让窄分布的标签一路通过、宽分布的标签一路退回。
    """
    arr = _as_scores(scores)
    if arr.size < 2 or float(arr.max() - arr.min()) <= 0.0:
        return None
    from sklearn.mixture import GaussianMixture

    try:
        model = GaussianMixture(n_components=2, random_state=CAL_RANDOM_STATE)
        model.fit(arr.reshape(-1, 1))
    except Exception:
        # 协方差奇异、样本退化等情况交给兜底分位处理, 不在标定里中断整轮。
        return None

    means = np.asarray(model.means_, dtype=np.float64).ravel()
    weights = np.asarray(model.weights_, dtype=np.float64).ravel()
    covariances = np.asarray(model.covariances_, dtype=np.float64)
    stds = np.sqrt(covariances.reshape(means.size, -1)[:, 0])
    order = np.argsort(means)
    means, weights, stds = means[order], weights[order], stds[order]
    pooled_sigma = float(np.sqrt((stds[0] ** 2 + stds[1] ** 2) / 2.0))
    # 合并标准差为零意味着两成分都退化成点, 此时分离度没有定义, 记 0 让它必然
    # 通不过下限, 而不是抛异常或给出无穷大。
    separation = (float(abs(means[1] - means[0])) / pooled_sigma
                  if pooled_sigma > 0.0 else 0.0)
    return {
        "means": means,
        "weights": weights,
        "stds": stds,
        "mean_diff": float(means[1] - means[0]),
        "minor_weight": float(weights.min()),
        "pooled_sigma": pooled_sigma,
        "separation": separation,
        "n": int(arr.size),
    }


def _log_gauss(x, mean, std) -> float:
    """一元正态密度的对数; 标准差非正时返回负无穷, 即该处密度为 0。"""
    if std <= 0.0:
        return -math.inf
    z = (x - mean) / std
    return -0.5 * z * z - math.log(std) - 0.5 * math.log(2.0 * math.pi)


def density_crossing(means, stds, weights):
    """在两成分均值之间用二分法求两成分密度相等处的横坐标, 无解返回 None。

    两成分的密度分别为 w0*N(x;m0,s0) 与 w1*N(x;m1,s1), 求相等即求
    log(w0) + logN0(x) 与 log(w1) + logN1(x) 的差为零。比较放在对数域而不是
    直接相减: 标准差很小时密度可到几十, 均值拉开后又可小到双精度下溢, 对数
    差值在两种量级下都稳定。

    区间取两个均值之间, 因为只有这一段两条密度曲线的走向相反。若端点处的差
    并不跨零 (两个成分的标准差相差过于悬殊时可能发生), 返回 None, 由调用方
    退回分位阈值, 而不是硬给一个可能落在两峰之外的值。
    """
    low, high = float(means[0]), float(means[1])
    if high <= low:
        return None
    if float(min(weights)) <= 0.0:
        return None

    def gap(x):
        lower = _log_gauss(x, means[0], stds[0]) + math.log(float(weights[0]))
        upper = _log_gauss(x, means[1], stds[1]) + math.log(float(weights[1]))
        return lower - upper

    if not (gap(low) > 0.0 and gap(high) < 0.0):
        return None
    for _ in range(CAL_BISECT_MAX_ITER):
        if high - low <= CAL_BISECT_EPS:
            break
        mid = 0.5 * (low + high)
        if gap(mid) > 0.0:
            low = mid
        else:
            high = mid
    return 0.5 * (low + high)


def decide_threshold(scores, fallback_quantile) -> dict:
    """为一个标签选择阈值, 返回可直接写进 tags.stats_json 的完整结果。

    规则: 先做两成分高斯混合拟合, 两成分的分离度 (均值差除以合并标准差) 不低于
    CAL_MIN_SEPARATION 且较小成分的权重不低于 CAL_MIN_WEIGHT 时, 采用两成分密度
    曲线的交点; 否则退回 fallback_quantile 指定的分位阈值。

    两条判据都要求 "两峰分得开且小峰不是零星离群点": 只看均值差会把任何一个从
    中间劈开的高斯判成双峰, 只看权重则任何样本都会被切成两半, 两峰之间的距离
    与两侧的样本量必须同时成立, 才谈得上 "可以按交点切分"。

    两者都不可得 (兜底分位为 null) 时阈值置为 None, 不给默认值: 该字段缺省意味
    着词条设计者认为这条标签不适合按固定命中率切分 (词表里只有负片一条如此),
    此时随手补一个分位值, 等于把一个未经确认的命中率冒充成设计决定, 制造的是
    噪声而不是标签。这类标签的阈值需要人工指定。
    """
    arr = _as_scores(scores)
    quantile_value = quantile_threshold(arr, fallback_quantile)
    result = {
        "n": int(arr.size),
        "means": None,
        "weights": None,
        "stds": None,
        "mean_diff": None,
        "minor_weight": None,
        "pooled_sigma": None,
        "separation": None,
        "used_mixture": False,
        "fallback_quantile": None if fallback_quantile is None else float(fallback_quantile),
        "quantile_value": quantile_value,
        "threshold": None,
        "method": "none",
        "reason": "",
    }
    if arr.size == 0:
        result["method"] = "no_samples"
        result["reason"] = "该标签尚无分数, 先运行 score"
        return result

    fit = fit_two_components(arr)
    crossing = None
    accepted = False
    if fit is not None:
        result["means"] = [float(value) for value in fit["means"]]
        result["weights"] = [float(value) for value in fit["weights"]]
        result["stds"] = [float(value) for value in fit["stds"]]
        result["mean_diff"] = fit["mean_diff"]
        result["minor_weight"] = fit["minor_weight"]
        result["pooled_sigma"] = fit["pooled_sigma"]
        result["separation"] = fit["separation"]
        accepted = (fit["separation"] >= CAL_MIN_SEPARATION
                    and fit["minor_weight"] >= CAL_MIN_WEIGHT)
        if accepted:
            crossing = density_crossing(fit["means"], fit["stds"], fit["weights"])

    if crossing is not None:
        result["threshold"] = float(crossing)
        result["used_mixture"] = True
        result["method"] = "mixture"
        result["reason"] = "两成分可分 (分离度 {:.2f}), 取密度交点".format(
            result["separation"])
        return result

    if fit is None:
        result["reason"] = "混合拟合不可用"
    elif accepted:
        result["reason"] = "两成分达标但交点不在两均值之间"
    else:
        result["reason"] = "两成分未达可分标准 (分离度 {:.2f}, 小峰权重 {:.3f})".format(
            result["separation"], result["minor_weight"])

    if quantile_value is not None:
        result["threshold"] = float(quantile_value)
        result["method"] = "quantile"
        result["reason"] = "{}; 退回兜底分位".format(result["reason"])
    else:
        result["method"] = "unset"
        result["reason"] = "{}; 兜底分位为 null, 阈值置空, 需人工指定".format(
            result["reason"])
    return result


def detect_drift(prev_threshold, prev_method, threshold, method):
    """比较本轮标定与上一轮的结果, 返回 (是否漂移, 说明文字)。

    分数被压缩在很窄的区间里时 (本库全库分数域约 -0.18 至 0.14), 阈值与两峰只差
    千分之几, 库内增删数百张照片就足以让两成分的位置移动, 同一标签可能从混合
    分支跳到分位分支。这类跳变不会报错, 却会让界面上的命中集合整批换掉, 因此必
    须在覆盖 stats_json 之前对照上一轮留下记录。

    两种情形都算漂移: 阈值变动超过 CAL_DRIFT_LIMIT, 或取阈值的方式变了。后者的
    危害更大, 因为方法一变, 阈值往往同时跨过一个数量级的含义 (从 "两峰之间" 变成
    "命中前 q 成"), 但数值上可能只差一点点。
    """
    if prev_threshold is None and prev_method is None:
        return False, "首次标定, 无上一轮结果"

    reasons = []
    if prev_method is not None and prev_method != method:
        reasons.append("方式由 {} 变为 {}".format(prev_method, method))
    if prev_threshold is None and threshold is not None:
        reasons.append("由无阈值变为 {}".format(threshold))
    elif prev_threshold is not None and threshold is None:
        reasons.append("由 {} 变为无阈值".format(prev_threshold))
    elif prev_threshold is not None and threshold is not None:
        delta = abs(float(threshold) - float(prev_threshold))
        if delta > CAL_DRIFT_LIMIT:
            reasons.append("阈值变动 {:.4f}, 超过 {:.2f}".format(delta, CAL_DRIFT_LIMIT))
    return bool(reasons), "; ".join(reasons)


def build_stats(result: dict, version, prev_threshold=None, prev_method=None) -> str:
    """把标定结果与超参取值打包成 tags.stats_json 的内容。

    超参必须随结果一并落盘: 阈值是 "在这组超参下" 的结论, 只存阈值会让日后
    复核无法判断差异来自数据、代码还是别的机器上的配置。词表 version 也一并
    写入, 因为同一条 key 在不同版本里可能换了提示词, 分数分布随之改变, 阈值
    也就不可直接比较。

    pooled_sigma、separation 与 minor_weight 是判据的实测值: 只写 "采用了混合
    模型" 无法解释为什么采用, 事后想复核门槛是否合理, 需要看到当时的分离度。
    上一轮的 threshold 与 method 也留下一份, 使漂移可追溯, 不必另建历史表。
    """
    def _round(values):
        return None if values is None else [round(float(v), 6) for v in values]

    stats = {
        "version": str(version),
        "n": result["n"],
        "means": _round(result["means"]),
        "weights": _round(result["weights"]),
        "stds": _round(result["stds"]),
        "mean_diff": None if result["mean_diff"] is None else round(result["mean_diff"], 6),
        "minor_weight": None if result["minor_weight"] is None
                        else round(result["minor_weight"], 6),
        "pooled_sigma": None if result["pooled_sigma"] is None
                        else round(result["pooled_sigma"], 6),
        "separation": None if result["separation"] is None
                      else round(result["separation"], 4),
        "used_mixture": bool(result["used_mixture"]),
        "fallback_quantile": result["fallback_quantile"],
        "quantile_value": None if result["quantile_value"] is None
                          else round(float(result["quantile_value"]), 6),
        "threshold": None if result["threshold"] is None else round(result["threshold"], 6),
        "method": result["method"],
        "reason": result["reason"],
        "prev_threshold": None if prev_threshold is None else round(float(prev_threshold), 6),
        "prev_method": prev_method,
        "hyper": {
            "min_separation": CAL_MIN_SEPARATION,
            "min_weight": CAL_MIN_WEIGHT,
            "random_state": CAL_RANDOM_STATE,
            "bisect_eps": CAL_BISECT_EPS,
            "bisect_max_iter": CAL_BISECT_MAX_ITER,
            "drift_limit": CAL_DRIFT_LIMIT,
        },
        "calibrated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    return json.dumps(stats, ensure_ascii=False, sort_keys=True)


def is_hit(score, threshold) -> int:
    """命中判定: score 不低于 threshold 即命中, 阈值缺失时一律不命中。

    边界取闭区间: 阈值本身取自分数分布 (分位值或两成分交点), 分数以 REAL 存储
    且有舍入, 恰好等于阈值的情况并不罕见, 取开区间会把它们整批排除, 使实际命中
    率与设计值产生系统性偏差。
    """
    if threshold is None or score is None:
        return 0
    try:
        value = float(score)
    except (TypeError, ValueError):
        return 0
    if value != value:       # nan 与任何数比较都为假, 这里显式排除以便阅读
        return 0
    return 1 if value >= float(threshold) else 0


# ------------------------------------------------------------------ 库与命令封装

_UPSERT_TAG = """
INSERT INTO tags(key, label, grp, kind, parent_key, experimental,
                 fallback_quantile, version, updated_at)
VALUES(?, ?, ?, ?, ?, ?, ?, ?, datetime('now'))
ON CONFLICT(key) DO UPDATE SET
    label             = excluded.label,
    grp               = excluded.grp,
    kind              = excluded.kind,
    parent_key        = excluded.parent_key,
    experimental      = excluded.experimental,
    fallback_quantile = excluded.fallback_quantile,
    version           = excluded.version,
    updated_at        = excluded.updated_at
"""

# 只写 score 与 version: hit 由 calibrate 回填, manual 属于人工复核, 打分不该
# 改动其中任何一个。ON CONFLICT 而不是 INSERT OR REPLACE, 因为后者会先删整行
# 再插入, 把 hit 与 manual 一并清零。
_UPSERT_SCORE = """
INSERT INTO photo_tags(photo_id, tag_id, score, version)
VALUES(?, ?, ?, ?)
ON CONFLICT(photo_id, tag_id) DO UPDATE SET
    score   = excluded.score,
    version = excluded.version
"""

# photo_tags.version 的写法: 词表版本 + "@" + 键集哈希。分数与词表条目一一对应,
# 只记版本号不足以判断 "这批分数是不是按当前词表算的", 因为同版本号下词表仍可
# 增删条目。键集哈希随分数一起落盘, 让下一次 score 能自己发现不一致, 不必依赖
# 外部记录, 也不需要为它单开一张表。
_VERSION_SEPARATOR = "@"
KEYSET_DIGEST_CHARS = 16


def keyset_digest(keys) -> str:
    """对排序后的 key 用换行拼接, 取 sha256 的前 16 位十六进制。

    先排序消除词表顺序的影响, 用换行拼接消除歧义: key 由校验保证不含换行, 因此
    两个不同的键集不会拼出同一个字符串。16 位十六进制已足够区分个人库这种规模
    的词表修订, 同时短到能直接印在报表里。

    label 与 note 刻意不参与哈希: key 本身就是送进文本编码器的提示词, 换掉提示词
    必然改变分数, 也就必然改变哈希; 而显示名与说明只影响界面与文档, 不影响任何
    一个分数。把它们纳入只会让 "改了个中文名" 触发一轮无谓的全库重打分。
    """
    joined = "\n".join(sorted(str(key) for key in keys))
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()[:KEYSET_DIGEST_CHARS]


def score_version_token(version, keys) -> str:
    """拼出写进 photo_tags.version 的标记: 词表版本@键集哈希。"""
    return "{}{}{}".format(version, _VERSION_SEPARATOR, keyset_digest(keys))


def split_version_token(token):
    """拆分 photo_tags.version, 返回 (词表版本, 键集哈希)。

    不含分隔符的旧标记 (只有版本号) 其哈希记为 None, 表示 "无从判断", 调用方应
    按不一致处理: 宁可多要求一次 --force, 也不要拿一批来路不明的分数继续用。
    """
    if not isinstance(token, str) or _VERSION_SEPARATOR not in token:
        return token, None
    version, _, digest = token.partition(_VERSION_SEPARATOR)
    return version, digest or None


def _table_exists(conn, name) -> bool:
    """判断当前库中是否已有某张表, 供 dry-run 在只读路径上分支。"""
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)).fetchone()
    return row is not None


def _prepare(conn, dry_run) -> bool:
    """准备写库所需的表, 返回库内是否已具备 tags 与 photo_tags。

    非 dry-run 由 init_db 幂等建表并执行既有迁移; dry-run 只检查不建, 否则一个
    宣称 "不写库" 的运行仍会改到库结构, 与参数承诺不符。
    """
    if dry_run:
        return _table_exists(conn, "tags") and _table_exists(conn, "photo_tags")
    db.init_db(conn)
    return True


def _count_by_group(rows) -> dict:
    """按分组统计条目数, 四个分组全部列出, 缺的记 0。"""
    counts = {group: 0 for group in GROUPS}
    for row in rows:
        group = row["grp"] if not isinstance(row, str) else row
        counts[group] = counts.get(group, 0) + 1
    return counts


def _display_width(text) -> int:
    """按终端显示宽度计算字符串长度, 全角字符记 2。"""
    return sum(2 if unicodedata.east_asian_width(ch) in ("F", "W") else 1
               for ch in str(text))


def _pad(text, width) -> str:
    """按显示宽度右侧补空格, 使中文标签与全角字符也能对齐。"""
    text = str(text)
    return text + " " * max(0, width - _display_width(text))


def sync(db_path=None, taxonomy_path=None, dry_run=False) -> dict:
    """校验词表并同步进 tags 表, 返回运行摘要。

    同步以 key 为唯一键做 UPSERT: 词表新增的条目插入, 已有的条目更新显示名、
    分组、kind、父键、兜底分位与版本。threshold 与 stats_json 不在更新列里,
    因此重跑 sync 不会清掉已标定好的阈值。

    词表里已删除的条目从 tags 表删除, photo_tags 中对应的分数行由外键级联清理。
    删除前打印涉及的条目数与将被级联删除的行数: 删词条会连带丢掉已算好的分数,
    这一步不该在没有预告的情况下发生。

    词表校验在连接数据库之前完成, 任一条不合规即抛 TaxonomyError, 此时库内
    一个字节都没写过。
    """
    started = time.perf_counter()
    version, items = validate_taxonomy(load_taxonomy(taxonomy_path))

    conn = db.connect(db_path)
    try:
        if not dry_run:
            db.init_db(conn)          # 幂等建表与既有迁移

        has_tags = _table_exists(conn, "tags")
        existing = {}
        if has_tags:
            existing = {row["key"]: row for row in conn.execute(
                "SELECT key, fallback_quantile, threshold FROM tags")}

        incoming = {item["key"] for item in items}
        removed = sorted(set(existing) - incoming)
        added = [item["key"] for item in items if item["key"] not in existing]

        # 兜底分位改动后, 旧阈值是按旧的设计命中率标出来的, 需要重标定。这里只
        # 提示不自动清空: 清空会让界面上的标签在重标定之前全部消失。
        stale = [item["key"] for item in items
                 if item["key"] in existing
                 and existing[item["key"]]["threshold"] is not None
                 and existing[item["key"]]["fallback_quantile"] != item["fallback_quantile"]]

        cascade = 0
        if removed and _table_exists(conn, "photo_tags"):
            marks = ", ".join("?" * len(removed))
            cascade = conn.execute(
                "SELECT COUNT(*) FROM photo_tags WHERE tag_id IN "
                "(SELECT id FROM tags WHERE key IN ({}))".format(marks),
                removed).fetchone()[0]

        counts = _count_by_group(items)
        print("sync: 词表版本 {} 共 {} 条{}".format(
            version, len(items), " (dry-run, 不写库)" if dry_run else ""))
        print("  分组分布: " + " / ".join(
            "{} {}".format(group, counts[group]) for group in GROUPS))
        print("  库内已有 {} 条, 本次新增 {} 条, 更新 {} 条".format(
            len(existing), len(added), len(items) - len(added)))
        if added:
            print("  新增: {}".format(", ".join(added[:8])
                                    + (" ..." if len(added) > 8 else "")))
        if removed:
            print("  删除 {} 条, 级联删除 {} 行 photo_tags: {}".format(
                len(removed), cascade, ", ".join(removed[:8])
                + (" ..." if len(removed) > 8 else "")))
        if stale:
            print("  提示: {} 条标签的兜底分位已变而阈值未变, 建议重跑 calibrate".format(
                len(stale)))

        if not dry_run:
            conn.executemany(_UPSERT_TAG, [
                (item["key"], item["label"], item["grp"], item["kind"],
                 item["parent_key"], item["experimental"],
                 item["fallback_quantile"], version)
                for item in items])
            if removed:
                conn.executemany("DELETE FROM tags WHERE key = ?",
                                 [(key,) for key in removed])
            conn.commit()
            total = conn.execute("SELECT COUNT(*) FROM tags").fetchone()[0]
            db_counts = _count_by_group(conn.execute("SELECT grp FROM tags").fetchall())
        else:
            conn.rollback()
            total = len(items)
            db_counts = counts

        elapsed = time.perf_counter() - started
        print("  tags 表现有 {} 条: {}".format(total, " / ".join(
            "{} {}".format(group, db_counts[group]) for group in GROUPS)))
        print("done in {:.2f}s{}".format(
            elapsed, " (dry-run, 未写入)" if dry_run else ""))
        return {
            "version": version, "items": len(items), "added": len(added),
            "removed": len(removed), "cascade": cascade, "total": total,
            "groups": db_counts, "elapsed_s": round(elapsed, 2),
            "dry_run": bool(dry_run), "ok": True,
        }
    finally:
        conn.close()


def _load_text_encoder(device=None):
    """加载 SigLIP2 文本塔, 返回 (model, processor, torch, device)。

    模型路径的解析刻意复用 scene_embed.MODEL_ID: 那里已经实现了 "优先用手动
    下载的官方权重目录 models/siglip2-so400m-patch14-384, 缺失才回落到仓库名"
    这条规则。在这里重写一遍, 两处判断会逐渐分叉, 最终导致文本向量与库内图像
    向量来自不同的模型, 而分数不会报错, 只会整体失真。

    设备按可用性选择: 有 CUDA 时用 float16 与前缀一致, 否则退回 CPU 与 float32,
    保证没有显卡的机器也能完成打分, 只是慢一些。
    """
    import scene_embed                      # 惰性导入: 该模块导入即拉起 torch
    import torch
    from transformers import AutoModel, AutoProcessor

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    processor = AutoProcessor.from_pretrained(scene_embed.MODEL_ID)
    model = (AutoModel.from_pretrained(scene_embed.MODEL_ID, torch_dtype=dtype)
             .eval().to(device))
    return model, processor, torch, device


def _encode_texts(model, processor, torch, keys, device) -> np.ndarray:
    """把全部 key 一次编码成 L2 归一化的 float32 文本矩阵。

    一次编码整份词表而不是逐条: SigLIP2 的文本塔对批内的填充不敏感, 一批算完
    与逐条算的结果在数值上等价, 但省掉了九十多次前向的开销。

    padding 取 max_length 且 truncation 为 True, 与 scene_embed.py 的文本侧保持
    一致。transformers 5.x 的 get_text_features 可能返回输出对象而非张量, 因此
    取不到张量时按 text_embeds、pooler_output 的顺序取字段; 这里不用 or 连接
    两个候选, 因为张量的真值判断会抛歧义错误。
    """
    with torch.no_grad():
        inputs = processor(text=list(keys), return_tensors="pt",
                           padding="max_length", truncation=True)
        inputs = {name: (value.to(device, dtype=torch.float16)
                         if value.is_floating_point() else value.to(device))
                  for name, value in inputs.items()}
        outputs = model.get_text_features(**inputs)
        if not torch.is_tensor(outputs):
            for name in ("text_embeds", "pooler_output"):
                candidate = getattr(outputs, name, None)
                if candidate is not None:
                    outputs = candidate
                    break
        if not torch.is_tensor(outputs):
            raise RuntimeError("文本塔返回的对象里既没有 text_embeds 也没有 "
                              "pooler_output, 无法取到文本向量")
        outputs = torch.nn.functional.normalize(outputs.float(), dim=-1)
    return outputs.cpu().numpy().astype(np.float32)


def score(db_path=None, limit=None, batch=DEFAULT_BATCH, dry_run=False,
          force=False) -> dict:
    """对全部有 scene_emb 的照片计算与全部标签的余弦相似度, 写入 photo_tags。

    只编码文本, 不碰图像: 图像向量已由 scene_embed.py 写入 photos.scene_emb,
    因此改词表后重算全库只需一次文本前向加一遍矩阵乘, 秒级完成, 可纯 CPU 跑。
    这是把标签体系排在阶段 2 首位的主要理由 (docs/roadmap.md 第四节)。

    只写 score 与 version, 不动 hit 与 manual: 命中由 calibrate 按阈值回填,
    人工复核位属于人工。打分先把全部标签一次算完再交给标定, 两件事分开, 才可能
    在不重算分数的情况下重定阈值。

    开跑前先核对键集: photo_tags.version 里记着上一轮打分时的词表版本与键集
    哈希, 与当前词表不符即说明分数是按另一份词表算的, 此时直接覆盖会留下半新
    半旧的分数, 而分数本身看不出这一点, 因此必须先由 --force 明确确认。
    """
    conn = db.connect(db_path)
    try:
        if not _prepare(conn, dry_run):
            print("score: 库内缺少 tags 或 photo_tags 表, 请先运行 sync")
            return {"ok": False, "photos": 0, "tags": 0}
        tag_rows = conn.execute("SELECT id, key, version FROM tags ORDER BY id").fetchall()
        if not tag_rows:
            print("score: tags 表为空, 请先运行 sync")
            return {"ok": False, "photos": 0, "tags": 0}

        version = tag_rows[0]["version"]
        keys = [row["key"] for row in tag_rows]
        token = score_version_token(version, keys)
        digest = keyset_digest(keys)

        # 键集一致性: 库内若已有一批分数, 它们的 version 标记必须与当前词表一致。
        # 否则说明上一次 score 之后词表又同步过, 旧分数的标签集合与现在不同,
        # 直接覆盖会留下半新半旧的行, 而分数本身看不出这一点。
        previous = sorted({row[0] for row in conn.execute(
            "SELECT DISTINCT version FROM photo_tags")})
        stale = [value for value in previous if value != token]
        if stale:
            print("告警: 库内已有分数的版本标记与当前词表不一致, 需要重新打分")
            print("  当前: {} (键集哈希 {})".format(token, digest))
            for value in stale:
                old_version, old_digest = split_version_token(value)
                print("  上一轮: {} (版本 {}, 键集哈希 {})".format(
                    value, old_version, old_digest or "未记录"))
            if not force:
                print("score: 键集或词表版本已变化, 未做任何写入; "
                      "确认要按当前词表覆盖全部分数后加 --force")
                return {"ok": False, "photos": 0, "tags": len(tag_rows),
                        "stale": stale, "digest": digest}
            print("  --force 已指定, 继续按当前词表重新打分")

        sql = "SELECT id, scene_emb FROM photos WHERE scene_emb IS NOT NULL ORDER BY id"
        params: tuple = ()
        if limit is not None and limit > 0:
            sql += " LIMIT ?"
            params = (int(limit),)
        photo_rows = conn.execute(sql, params).fetchall()
        total_photos = conn.execute("SELECT COUNT(*) FROM photos").fetchone()[0]

        print("score: 词表 {} 条 (版本 {}), 键集哈希 {}, 待打分照片 {}/{} 张{}".format(
            len(tag_rows), version, digest, len(photo_rows), total_photos,
            " (dry-run, 不写库)" if dry_run else ""))
        if limit is not None and limit > 0 and previous:
            # 增量打分不会清理未覆盖到的旧行: 被覆盖的行换成新标记, 其余仍是旧
            # 标记, 库里因此同时存在两批版本, 下一次 score 依然要求 --force。该
            # 行为保持原样 (增量本身是合法用法), 但必须让人看见后果。
            print("告警: --limit {} 与库内已有的分数并存, 本次只覆盖 {} 张, "
                  "其余行保留旧版本标记, 库里会同时存在两批标记, 下次仍需 --force; "
                  "建议在空库上增量试跑, 或与 --force 一起使用".format(
                      int(limit), len(photo_rows)))
        if not photo_rows:
            print("score: 没有可用的图像向量, 请先运行 scene_embed.py")
            return {"ok": False, "photos": 0, "tags": len(tag_rows),
                    "version": version}

        keys = [row["key"] for row in tag_rows]
        tag_ids = np.asarray([row["id"] for row in tag_rows], dtype=np.int64)
        started = time.perf_counter()
        model, processor, torch, device = _load_text_encoder()
        text = _encode_texts(model, processor, torch, keys, device)
        encoded_s = time.perf_counter() - started
        print("  文本编码 {}x{} 完成, 耗时 {:.1f}s ({})".format(
            text.shape[0], text.shape[1], encoded_s, device))

        dim = text.shape[1]
        try:
            first = np.frombuffer(photo_rows[0]["scene_emb"], dtype=np.float16)
        except (TypeError, ValueError) as exc:
            raise RuntimeError("第一条图像向量无法按 float16 解析: {}".format(exc)) from exc
        if first.size != dim:
            raise RuntimeError(
                "图像向量维度 {} 与文本向量维度 {} 不一致, 库内向量与当前模型"
                "不是同一个, 请先用同一模型重跑 scene_embed.py".format(
                    first.size, dim))

        started = time.perf_counter()
        done = skipped = 0
        for start in range(0, len(photo_rows), batch):
            chunk = photo_rows[start:start + batch]
            pairs = []
            for row in chunk:
                try:
                    vector = np.frombuffer(row["scene_emb"], dtype=np.float16).astype(np.float32)
                except (TypeError, ValueError):
                    skipped += 1
                    continue
                if vector.size != dim:
                    skipped += 1
                    continue
                sims = text @ vector
                pairs.extend((row["id"], int(tag_id), round(float(value), 6), token)
                             for tag_id, value in zip(tag_ids, sims))
                done += 1
            if pairs and not dry_run:
                conn.executemany(_UPSERT_SCORE, pairs)
                conn.commit()
            elapsed = time.perf_counter() - started
            rate = done / elapsed if elapsed > 0 else 0.0
            print("  ...{}/{} 张 ({:.0f} 张/秒, {:.1f}s)".format(
                done, len(photo_rows), rate, elapsed))

        elapsed = time.perf_counter() - started
        if dry_run:
            conn.rollback()
            covered = done
        else:
            covered = conn.execute(
                "SELECT COUNT(DISTINCT photo_id) FROM photo_tags").fetchone()[0]
        print("done in {:.1f}s | 本次打分 {} 张, 跳过 {} 张, 覆盖照片 {} 张{}".format(
            elapsed, done, skipped, covered,
            " (dry-run, 预计覆盖)" if dry_run else ""))
        return {"ok": True, "photos": done, "skipped": skipped,
                "covered": covered, "tags": len(tag_rows), "dim": dim,
                "version": version, "digest": digest,
                "elapsed_s": round(elapsed, 1),
                "encode_s": round(encoded_s, 1), "dry_run": bool(dry_run)}
    finally:
        conn.close()


def calibrate(db_path=None, dry_run=False) -> dict:
    """逐标签标定阈值并回填命中位, 返回运行摘要。

    每个标签独立标定: 零样本余弦相似度跨标签不可比, 天空这类宽泛词条的分数整体
    偏高, 沙漠这类窄词条整体偏低, 用全局固定阈值会让前者命中大半库、后者几乎
    为零 (docs/roadmap.md 第四节)。

    回填只改 hit, 且跳过 manual 为 1 的行: 人工复核是标定的上游输入, 机器标定
    不该覆盖人的判断。阈值置空的标签其 hit 全部归零, 因为 "没有阈值" 与 "阈值
    很高" 都不产生命中。

    覆盖 stats_json 之前先把上一轮的 threshold 与 method 读出来做漂移比对: 本库
    的分数被压在很窄的区间里, 库内增删几百张就足以让两成分移动, 阈值可以在不报
    错的情况下整批换掉。漂移只告警不阻断, 因为重新标定本身就是 "接受新结果" 的
    动作; 需要的是让人看见跳变, 而不是让重标定无法进行。
    """
    conn = db.connect(db_path)
    try:
        if not _prepare(conn, dry_run):
            print("calibrate: 库内缺少 tags 或 photo_tags 表, 请先运行 sync 与 score")
            return {"ok": False, "tags": 0}
        tags = conn.execute(
            "SELECT id, key, label, grp, fallback_quantile, threshold, stats_json, "
            "version FROM tags ORDER BY id").fetchall()
        if not tags:
            print("calibrate: tags 表为空, 请先运行 sync 与 score")
            return {"ok": False, "tags": 0}

        scored_photos = conn.execute(
            "SELECT COUNT(DISTINCT photo_id) FROM photo_tags").fetchone()[0]
        if scored_photos == 0:
            # 没有分数时每个标签都会退化成 "样本为空, 阈值置空", 一轮下来会把已有
            # 的阈值全部清成 null、命中全部归零。标定是覆盖式写入, 这种误操作没有
            # 撤销手段, 所以宁可直接拒绝。
            print("calibrate: photo_tags 还没有任何分数, 请先运行 score; "
                  "本次不做任何修改")
            return {"ok": False, "tags": len(tags), "scored_photos": 0}
        print("calibrate: {} 个标签, 已打分照片 {} 张{}".format(
            len(tags), scored_photos, " (dry-run, 不写库)" if dry_run else ""))

        started = time.perf_counter()
        mixture = fallback = unset = 0
        zero_hits, wide_hits, pending, drifted = [], [], [], []
        for tag in tags:
            scores = [row["score"] for row in conn.execute(
                "SELECT score FROM photo_tags WHERE tag_id = ? AND score IS NOT NULL "
                "ORDER BY photo_id", (tag["id"],))]
            result = decide_threshold(scores, tag["fallback_quantile"])
            threshold = result["threshold"]

            # 上一轮结果: 阈值取 tags.threshold, 方式取自上一轮 stats_json。旧库
            # 可能没有 stats_json 或里面没有 method, 这两种情况都按 "无上一轮"
            # 处理, 不产生噪声告警。
            prev_threshold = tag["threshold"]
            prev_method = None
            if tag["stats_json"]:
                try:
                    previous_stats = json.loads(tag["stats_json"])
                except (TypeError, ValueError):
                    previous_stats = None
                if isinstance(previous_stats, dict):
                    prev_method = previous_stats.get("method")
            has_previous = tag["stats_json"] is not None
            moved, why = detect_drift(prev_threshold, prev_method,
                                      threshold, result["method"])
            stats = build_stats(result, tag["version"],
                                prev_threshold if has_previous else None,
                                prev_method if has_previous else None)
            predicted = sum(is_hit(value, threshold) for value in scores)

            if moved:
                drifted.append((tag["key"], tag["label"], prev_threshold, threshold,
                                prev_method, result["method"], why))
                print("  告警 漂移 [{}] {}: 旧阈值={} 新阈值={} 旧方式={} 新方式={} "
                      "({})".format(
                          tag["grp"], tag["label"],
                          "null" if prev_threshold is None else "{:.6f}".format(prev_threshold),
                          "null" if threshold is None else "{:.6f}".format(threshold),
                          prev_method or "无记录", result["method"], why))

            if not dry_run:
                conn.execute(
                    "UPDATE tags SET threshold = ?, stats_json = ?, "
                    "updated_at = datetime('now') WHERE id = ?",
                    (threshold, stats, tag["id"]))
                if threshold is None:
                    conn.execute(
                        "UPDATE photo_tags SET hit = 0 WHERE tag_id = ? AND manual = 0",
                        (tag["id"],))
                else:
                    conn.execute(
                        "UPDATE photo_tags SET hit = CASE WHEN score >= ? THEN 1 ELSE 0 END "
                        "WHERE tag_id = ? AND manual = 0", (threshold, tag["id"]))
                hits = conn.execute(
                    "SELECT COUNT(*) FROM photo_tags WHERE tag_id = ? AND hit = 1",
                    (tag["id"],)).fetchone()[0]
            else:
                hits = predicted

            total = result["n"]
            rate = (hits / total) if total else 0.0
            if result["used_mixture"]:
                mixture += 1
                method = "混合"
            elif threshold is None:
                unset += 1
                method = "置空"
            else:
                fallback += 1
                method = "兜底"

            shown = "null" if threshold is None else "{:.6f}".format(threshold)
            separation = ("无" if result["separation"] is None
                          else "{:.2f}".format(result["separation"]))
            print("  [{}] {} 阈值={} 方式={} 分离度={} 命中={}/{}={:.2%}".format(
                tag["grp"], tag["label"], shown, method, separation, hits, total, rate))

            entry = (tag["label"], hits, total, rate)
            if total and hits == 0:
                zero_hits.append(entry)
            if total and rate > WIDE_HIT_RATE:
                wide_hits.append(entry)
            if threshold is None:
                pending.append(tag["label"])

        if not dry_run:
            conn.commit()
        else:
            conn.rollback()

        elapsed = time.perf_counter() - started
        print("calibrate: 采用混合模型 {} 个, 退回兜底分位 {} 个, "
              "兜底分位缺失而置空 {} 个".format(mixture, fallback, unset))
        print("done in {:.1f}s{}".format(
            elapsed, " (dry-run, 未写入)" if dry_run else ""))

        if zero_hits:
            print("告警: 命中率为 0 的标签 {} 个 (通常说明该标签在本库不可分, "
                  "或分数整体低于阈值):".format(len(zero_hits)))
            for label, hits, total, rate in zero_hits:
                print("  {} 0/{}".format(label, total))
        if wide_hits:
            print("告警: 命中率高于 {:.0%} 的标签 {} 个 (通常说明词条过于宽泛, "
                  "阈值未把它与其余照片分开):".format(WIDE_HIT_RATE, len(wide_hits)))
            for label, hits, total, rate in wide_hits:
                print("  {} {}/{}={:.2%}".format(label, hits, total, rate))
        if pending:
            print("需人工指定阈值 (兜底分位为 null, 已置空且命中置 0): {}".format(
                ", ".join(pending)))
        if drifted:
            print("告警: 相对上一轮发生漂移的标签 {} 个 (阈值变动超过 {:.2f} 或"
                  "取阈值方式改变), 已在各标签行前标出, 上一轮取值留在 stats_json "
                  "的 prev_threshold 与 prev_method 中".format(
                      len(drifted), CAL_DRIFT_LIMIT))
        return {
            "ok": True, "tags": len(tags), "mixture": mixture,
            "fallback": fallback, "unset": unset,
            "zero_hits": [item[0] for item in zero_hits],
            "wide_hits": [item[0] for item in wide_hits],
            "pending": pending, "scored_photos": scored_photos,
            "drifted": [item[1] for item in drifted],
            "drift_detail": drifted,
            "elapsed_s": round(elapsed, 1), "dry_run": bool(dry_run),
        }
    finally:
        conn.close()


# report 里与确定性统计对照的四组。labels 是候选显示名, 按顺序取词表里第一个存在
# 的那个: 排在前面的就是约定的名字, 排在后面的是同义补充 (当前词表里夜景类词条叫
# 城市夜景 与 夜景长曝, 没有直接叫 夜景 或 暗调 的), 实际用到的名字会打印出来,
# 因此读数不会因为补充词而含糊。每组只做只读对照, 不写库。
CONSISTENCY_GROUPS = (
    {"name": "黑白", "labels": ("黑白",), "metric": "is_grayscale",
     "rule": "eq1", "desc": "is_grayscale = 1"},
    {"name": "高饱和", "labels": ("高饱和",), "metric": "sat_mean",
     "rule": "top", "desc": "sat_mean 位于全库前 20%"},
    # 低饱和一词条已从词表删除: 其命中相对饱和度后 20% 基线仅提升 0.99 倍, 等于没有
    # 信号, 饱和度维度由 photo_metrics.sat_mean 精确覆盖。保留一个恒跳过的对照项只会
    # 制造噪声, 故整组移除; 该结论记录在 docs/roadmap.md 第四节。
    {"name": "夜景/暗调", "labels": ("夜景", "暗调", "城市夜景", "夜景长曝"),
     "metric": "luma_mean", "rule": "bottom", "desc": "luma_mean 位于全库后 20%"},
)

# 对照用的尾部比例, 前后各取两成。
CONSISTENCY_TAIL = 0.20


def _metric_cut(conn, metric, rule) -> float | None:
    """算出某列的确定性判定门槛: eq1 恒为 1, top 取 80% 分位, bottom 取 20% 分位。

    分位在同一列的全库样本上算, 与标签自身的命中率无关: 要问的是 "语义标签说命中
    的这些照片, 是否真的落在像素事实的那一侧", 分母必须是像素列自己的分布。
    """
    if rule == "eq1":
        return 1.0
    column = metric
    values = [row[0] for row in conn.execute(
        "SELECT {column} FROM photo_metrics WHERE {column} IS NOT NULL".format(
            column=column))]
    if not values:
        return None
    quantile = 1.0 - CONSISTENCY_TAIL if rule == "top" else CONSISTENCY_TAIL
    return float(np.quantile(np.asarray(values, dtype=np.float64), quantile))


def _consistency_rows(conn):
    """逐组统计语义标签命中与确定性判定的一致情况, 返回 (行列表, 跳过说明列表)。

    一致率的分母是语义标签的命中数, 分子是其中确定性判定也成立的照片数。若部分
    命中照片缺 photo_metrics 行, 一致率只会偏低, 因此调用方要把覆盖数一并打印,
    免得把 "缺指标" 误读成 "语义标签判错"。

    基线是同一确定性判定在全库有指标照片中的占比, 即 "随便挑一张照片, 它自己就
    满足这个判定" 的概率。只有一致率没有基线无法判断信息量: 黑白 的一致率 5.74%
    看着很低, 但全库灰度照片只占 0.76%, 提升 7.5 倍说明标签确实在抓灰度; 反过来
    低饱和 的 19.79% 对 20% 的基线只有 0.99 倍, 等于随机。提升倍数因此是本节的
    主判据, 一致率只是它的分子。

    黑白 这条的价值不在精度而在召回: 全库 25 张灰度照片里有 19 张被它命中, 即
    76%, 命中集合里其余三百余张是彩色照片。故它的定位是候选生成与交叉校验, 精确
    灰度判定仍应用 photo_metrics.is_grayscale。
    """
    if not _table_exists(conn, "photo_metrics"):
        return [], ["库内没有 photo_metrics 表, 无法与确定性统计对照"]

    total_metrics = conn.execute("SELECT COUNT(*) FROM photo_metrics").fetchone()[0]
    label_to_id = {row["label"]: row["id"] for row in
                   conn.execute("SELECT id, label FROM tags")}
    rows, skipped = [], []
    for group in CONSISTENCY_GROUPS:
        label = next((name for name in group["labels"] if name in label_to_id), None)
        if label is None:
            skipped.append("{}: 词表内无此标签 (候选 {}), 跳过".format(
                group["name"], "、".join(group["labels"])))
            continue
        cut = _metric_cut(conn, group["metric"], group["rule"])
        if cut is None:
            skipped.append("{}: photo_metrics 的 {} 全为空, 跳过".format(
                group["name"], group["metric"]))
            continue

        tag_id = label_to_id[label]
        hits = conn.execute(
            "SELECT COUNT(*) FROM photo_tags WHERE tag_id = ? AND hit = 1",
            (tag_id,)).fetchone()[0]
        if group["rule"] == "eq1":
            condition, args = "m.{} = 1".format(group["metric"]), ()
        elif group["rule"] == "top":
            condition, args = "m.{} >= ?".format(group["metric"]), (cut,)
        else:
            condition, args = "m.{} <= ?".format(group["metric"]), (cut,)
        covered = conn.execute(
            "SELECT COUNT(*) FROM photo_tags AS pt JOIN photo_metrics AS m "
            "ON m.photo_id = pt.photo_id WHERE pt.tag_id = ? AND pt.hit = 1",
            (tag_id,)).fetchone()[0]
        matched = conn.execute(
            "SELECT COUNT(*) FROM photo_tags AS pt JOIN photo_metrics AS m "
            "ON m.photo_id = pt.photo_id WHERE pt.tag_id = ? AND pt.hit = 1 AND "
            + condition, (tag_id,) + args).fetchone()[0]
        # 基线的分子用同一条件、同一张表统计, 分母取全库有指标的照片数, 与一致率
        # 的分母口径一致: 两边都是 "在 photo_metrics 覆盖面内" 的比例。
        baseline_count = conn.execute(
            "SELECT COUNT(*) FROM photo_metrics AS m WHERE " + condition,
            args).fetchone()[0]
        baseline = (baseline_count / total_metrics) if total_metrics else 0.0
        rate = (matched / hits) if hits else 0.0
        rows.append({
            "name": group["name"], "label": label, "desc": group["desc"],
            "hits": hits, "covered": covered, "matched": matched,
            "rate": rate, "cut": cut,
            "baseline": baseline, "baseline_count": baseline_count,
            "total_metrics": total_metrics,
            "lift": (rate / baseline) if baseline > 0.0 else None,
        })
    return rows, skipped


def report(db_path=None) -> dict:
    """只读打印标签体系与打标覆盖的统计, 返回同一份数据的字典。

    全部查询都是只读, 连 init_db 都不调用: 报表可能对着旧库或库副本运行, 让它
    顺手改结构既无必要也会掩盖 "这个库还没同步过词表" 这个事实。
    """
    conn = db.connect(db_path)
    try:
        if not _table_exists(conn, "tags"):
            print("report: 库内没有 tags 表, 请先运行 sync")
            return {"ok": False}

        tags = conn.execute(
            "SELECT id, key, label, grp, kind, experimental, threshold, stats_json "
            "FROM tags ORDER BY id").fetchall()
        group_counts = _count_by_group(tags)
        experimental = sum(1 for tag in tags if tag["experimental"])

        total_photos = conn.execute("SELECT COUNT(*) FROM photos").fetchone()[0]
        has_emb = conn.execute(
            "SELECT COUNT(*) FROM photos WHERE scene_emb IS NOT NULL").fetchone()[0]
        scored = conn.execute(
            "SELECT COUNT(*) FROM photo_tags").fetchone()[0]
        scored_photos = conn.execute(
            "SELECT COUNT(DISTINCT photo_id) FROM photo_tags").fetchone()[0]
        hit_photos = conn.execute(
            "SELECT COUNT(DISTINCT photo_id) FROM photo_tags WHERE hit = 1").fetchone()[0]

        print("=== 标签体系 ===")
        print("标签总数: {}".format(len(tags)))
        print("分组分布: " + " / ".join(
            "{} {}".format(group, group_counts[group]) for group in GROUPS))
        print("experimental: {} 条 (仅作粗排参考)".format(experimental))
        print("=== 覆盖 ===")
        print("照片 {} 张, 有图像向量 {} 张, 有标签分数 {} 张, 有命中 {} 张".format(
            total_photos, has_emb, scored_photos, hit_photos))
        print("photo_tags 行数: {}".format(scored))
        tokens = sorted({row[0] for row in conn.execute(
            "SELECT DISTINCT version FROM photo_tags")})
        print("当前词表键集哈希: {} | photo_tags 版本标记: {}".format(
            keyset_digest([tag["key"] for tag in tags]),
            ", ".join(str(value) for value in tokens) or "无"))

        rows = conn.execute(
            "SELECT t.id, t.label, t.grp, t.experimental, t.threshold, "
            "       COUNT(pt.photo_id) AS scored, "
            "       SUM(CASE WHEN pt.hit = 1 THEN 1 ELSE 0 END) AS hits "
            "FROM tags AS t LEFT JOIN photo_tags AS pt ON pt.tag_id = t.id "
            "GROUP BY t.id ORDER BY hits DESC, t.id").fetchall()

        print("=== 各标签命中数 (降序) ===")
        label_width = max([_display_width("标签")] + [_display_width(row["label"]) for row in rows])
        print("  {} {} {} {} {}".format(
            _pad("标签", label_width), _pad("分组", 4), _pad("命中", 6),
            _pad("命中率", 8), "阈值"))
        wide, tail = [], []
        pending = []
        for row in rows:
            scored_n = row["scored"] or 0
            hits = row["hits"] or 0
            rate = (hits / scored_n) if scored_n else 0.0
            threshold = row["threshold"]
            shown = "待定" if threshold is None else "{:.6f}".format(threshold)
            print("  {} {} {} {} {}".format(
                _pad(row["label"], label_width), _pad(row["grp"], 4),
                _pad(str(hits), 6), _pad("{:.2%}".format(rate), 8), shown))
            item = (row["label"], hits, scored_n, rate)
            if threshold is None:
                pending.append(item)
            elif scored_n and rate > WIDE_HIT_RATE:
                wide.append(item)
            elif scored_n and rate < TAIL_HIT_RATE:
                tail.append(item)

        print("=== 需复核的清单 ===")
        print("阈值待人工指定 (兜底分位为 null): {}".format(
            ", ".join(item[0] for item in pending) or "无"))
        print("命中率高于 {:.0%}: {}".format(
            WIDE_HIT_RATE,
            ", ".join("{} {:.2%}".format(item[0], item[3]) for item in wide) or "无"))
        print("命中率低于 {:.1%}: {}".format(
            TAIL_HIT_RATE,
            ", ".join("{} {:.2%}".format(item[0], item[3]) for item in tail) or "无"))

        print("=== 与确定性统计的一致性 ===")
        consistency, skipped = _consistency_rows(conn)
        if consistency:
            name_width = max(_display_width(row["name"]) for row in consistency)
            for row in consistency:
                extra = ("" if row["covered"] == row["hits"]
                         else " (其中缺指标的 {} 张)".format(row["hits"] - row["covered"]))
                lift = "无基线" if row["lift"] is None else "{:.2f} 倍".format(row["lift"])
                print("  {} 标签={} 语义命中={} 其中 {} 的={} 一致率={:.2%} "
                      "基线={:.2%} 提升={}{}".format(
                          _pad(row["name"], name_width), row["label"], row["hits"],
                          row["desc"], row["matched"], row["rate"],
                          row["baseline"], lift, extra))
            print("  一致率的分母是语义标签的命中数, 基线是同一确定性判定在全库 "
                  "{} 张有指标照片中的占比, 提升倍数 = 一致率 / 基线".format(
                      consistency[0]["total_metrics"]))
            print("  提升倍数接近 1.0 表示语义标签在该维度上没有信息量")
        for line in skipped:
            print("  " + line)
        if not consistency and not skipped:
            print("  无可对照的组")

        return {
            "ok": True, "tags": len(tags), "groups": group_counts,
            "experimental": experimental, "photos": total_photos,
            "has_emb": has_emb, "scored_photos": scored_photos,
            "hit_photos": hit_photos, "rows": scored,
            "unset": [item[0] for item in pending],
            "wide": [item[0] for item in wide],
            "tail": [item[0] for item in tail],
            "consistency": consistency,
        }
    finally:
        conn.close()


# ------------------------------------------------------------------------ 入口

def _add_common(parser):
    """给子命令补上两个每个子命令都接受的参数。

    --dry-run 对 report 没有实际作用 (它本来就只读), 仍然保留: 四个子命令的参数
    面一致, 才能把 "先 dry-run 看一眼" 当成固定动作, 而不必记哪个子命令不能用。
    """
    parser.add_argument("--db", default=None,
                        help="数据库路径, 缺省为 config.DB_PATH; 验证时指向库副本")
    parser.add_argument("--dry-run", action="store_true",
                        help="只计算不写库, 用于正式执行前核对结果")


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="L1 零样本语义标签: 词表同步、全库打分、逐标签阈值标定与只读报表。")
    sub = parser.add_subparsers(dest="command", required=True)

    p_sync = sub.add_parser("sync", help="校验词表并同步进 tags 表")
    _add_common(p_sync)
    p_sync.add_argument("--taxonomy", default=None,
                        help="词表文件, 缺省为仓库内 tags/taxonomy.json")

    p_score = sub.add_parser("score", help="计算全部标签与全部照片的余弦分数")
    _add_common(p_score)
    p_score.add_argument("--limit", type=int, default=None,
                         help="本次最多处理多少张照片, 缺省为全部有图像向量的照片")
    p_score.add_argument("--batch", type=int, default=DEFAULT_BATCH,
                         help="每批照片数与提交粒度, 缺省 {}".format(DEFAULT_BATCH))
    p_score.add_argument("--force", action="store_true",
                         help="库内分数的键集与当前词表不一致时仍然覆盖打分")

    p_cal = sub.add_parser("calibrate", help="逐标签标定阈值并回填命中位")
    _add_common(p_cal)

    p_rep = sub.add_parser("report", help="只读打印标签体系与打标覆盖")
    _add_common(p_rep)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = _parse_args(argv)

    if args.command == "sync":
        try:
            summary = sync(args.db, args.taxonomy, args.dry_run)
        except TaxonomyError as exc:
            print("sync 失败, 未写库:\n{}".format(exc), file=sys.stderr)
            return 2
    elif args.command == "score":
        batch = args.batch if args.batch and args.batch > 0 else DEFAULT_BATCH
        summary = score(args.db, args.limit, batch, args.dry_run, args.force)
    elif args.command == "calibrate":
        summary = calibrate(args.db, args.dry_run)
    else:
        summary = report(args.db)
    return 0 if summary.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
