"""tagging 纯函数层的单元测试, 只用标准库 unittest 与 numpy。

运行方式 (在仓库根目录):
    python -m unittest discover -s tests -v

覆盖范围:
    validate_taxonomy 的词表校验 (合法词表、重复 key、非法 group、父键不存在、
    parent 自指、父键成环);
    decide_threshold 的两条分支 (双峰分数采用混合模型、窄带均匀分数退回兜底
    分位、兜底分位为 null 时阈值置空);
    quantile_threshold 的分位口径与 is_hit 的闭区间边界。

约定:
    只测纯函数, 不建库、不写库、不加载模型、不读 data/ 下的任何真实文件;
    双峰与单峰分数现场构造, 随机数统一固定种子, 结果可重复。
"""
from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path

import numpy as np

# 项目模块之间是平铺 import (import config as cfg / import db), 因此需要把 src
# 放进 sys.path。这里按本文件自身位置相对定位到仓库根再拼 src, 不写死绝对路径。
_HERE = Path(__file__).resolve().parent
_SRC = _HERE.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import tagging  # noqa: E402

# 构造用的固定种子: 分数由随机数生成, 固定种子才能让 "阈值应落在两峰之间" 这类
# 断言稳定成立, 而不是偶发失败。
SEED = 20261208

# 一份最小的合法词表。刻意写得小而不是复制 tags/taxonomy.json: 用例要断言的是
# 校验规则本身, 用真实词表会让断言随词表修订而失效, 且真实文件的每条 note 与
# 用例无关。
ITEM_TEMPLATE = {
    "key": "a photo of a sandy beach",
    "label": "海滩",
    "group": "内容",
    "kind": "boolean",
    "fallback_quantile": 0.18,
    "parent": None,
    "experimental": False,
}


def make_item(**overrides) -> dict:
    """由模板造一条词条, overrides 覆盖模板中的字段。"""
    item = copy.deepcopy(ITEM_TEMPLATE)
    item.update(overrides)
    return item


def make_doc(items, version="1") -> dict:
    """把若干词条包成词表文档。"""
    return {"version": version, "items": list(items)}


def two_peak_items() -> list:
    """两条互不相干的合法词条, 用于构造合法词表与各类改坏后的词表。"""
    return [
        make_item(key="a photo of calm water", label="水面", parent=None),
        make_item(key="a photo of a beach", label="海滩", parent="a photo of calm water"),
    ]


def bimodal_scores(n_low=600, n_high=400) -> np.ndarray:
    """两团分离得很开的高斯分数, 用于断言采用混合模型。

    低峰均值 0.10、高峰均值 0.26, 均值差 0.16, 而两团标准差各 0.008, 分离度约
    20, 远高于 CAL_MIN_SEPARATION; 两团占比 0.6 与 0.4, 也都远高于 CAL_MIN_WEIGHT。
    两峰之间留出的空白保证交点落在 (0.10, 0.26) 内部而不是贴着某一峰。
    """
    rng = np.random.default_rng(SEED)
    low = rng.normal(0.10, 0.008, n_low)
    high = rng.normal(0.26, 0.008, n_high)
    return np.concatenate([low, high])


def narrow_band_scores(n=400) -> np.ndarray:
    """窄带均匀分布, 用于断言退回兜底分位。

    带宽只有 0.005: 两成分拟合只能把它切成左右两半, 两团均值差约 0.0025 而各团
    标准差约 0.0014, 分离度约 1.7, 远低于 CAL_MIN_SEPARATION, 因此无论拟合是否
    收敛都必须走兜底分位。
    """
    rng = np.random.default_rng(SEED + 1)
    return rng.uniform(0.500, 0.505, n)


def single_gaussian_scores(n=1200) -> np.ndarray:
    """单个高斯, 用于验证相对判据把 "从中间劈开的高斯" 挡在门外。

    均值 0.0、标准差 0.02, 与真实库各标签分数的分布宽度同一量级。这类分布被两
    成分模型切成两半后, 两团均值约在正负 0.8 倍总体标准差处, 分离度只有 2.65
    上下, 正是绝对均值差判据会误判、而分离度判据不会误判的典型形状。
    """
    rng = np.random.default_rng(SEED + 2)
    return rng.normal(0.0, 0.02, n)


class TestTaxonomyValidation(unittest.TestCase):
    """validate_taxonomy 的校验规则与规范化结果。"""

    def test_valid_taxonomy_passes_and_normalizes(self):
        """合法词表通过校验, 字段名换成列名, experimental 折成整数。"""
        version, items = tagging.validate_taxonomy(make_doc(two_peak_items()))

        self.assertEqual(version, "1", msg="版本号应原样返回")
        self.assertEqual(len(items), 2, msg="两条合法词条应全部保留")
        first = items[0]
        self.assertEqual(first["grp"], "内容", msg="JSON 的 group 应改名为 grp")
        self.assertEqual(first["parent_key"], None, msg="parent 为 null 应保持 null")
        self.assertIsInstance(first["experimental"], int,
                              msg="experimental 应折成 0 或 1 的整数")
        self.assertEqual(items[1]["parent_key"], "a photo of calm water",
                         msg="父键应改名为 parent_key 并保留原值")

    def test_duplicate_key_is_rejected(self):
        """重复 key 报错, 且报错落在 key 而非 label 上。"""
        items = [make_item(key="a photo of a beach", label="海滩"),
                 make_item(key="a photo of a beach", label="水面")]
        with self.assertRaises(tagging.TaxonomyError) as ctx:
            tagging.validate_taxonomy(make_doc(items))
        self.assertIn("key", str(ctx.exception), msg="报错应指明是 key 重复")
        self.assertIn("重复", str(ctx.exception), msg="报错应说明重复")

    def test_invalid_group_is_rejected(self):
        """group 只能是四个分组之一, 写成别的值即报错。"""
        with self.assertRaises(tagging.TaxonomyError) as ctx:
            tagging.validate_taxonomy(make_doc([make_item(group="场景")]))
        self.assertIn("group", str(ctx.exception), msg="报错应指明是 group 出错")

    def test_parent_must_exist_in_taxonomy(self):
        """parent 指向词表内不存在的 key 即报错。"""
        with self.assertRaises(tagging.TaxonomyError) as ctx:
            tagging.validate_taxonomy(
                make_doc([make_item(parent="a photo of nothing here")]))
        self.assertIn("不在词表内", str(ctx.exception),
                      msg="报错应说明父键不在词表内")

    def test_self_parent_is_rejected(self):
        """parent 指向自身即报错。"""
        key = "a photo of a beach"
        with self.assertRaises(tagging.TaxonomyError) as ctx:
            tagging.validate_taxonomy(make_doc([make_item(key=key, parent=key)]))
        self.assertIn("自身", str(ctx.exception), msg="报错应说明父键指向自身")

    def test_parent_cycle_is_rejected(self):
        """父键成环即报错, 不论环上有几条。"""
        items = [make_item(key="a photo of alpha", label="甲", parent="a photo of beta"),
                 make_item(key="a photo of beta", label="乙", parent="a photo of alpha")]
        with self.assertRaises(tagging.TaxonomyError) as ctx:
            tagging.validate_taxonomy(make_doc(items))
        self.assertIn("环", str(ctx.exception), msg="报错应说明父键成环")


class TestThresholdSelection(unittest.TestCase):
    """decide_threshold 在双峰与单峰两种分布上的选择。"""

    def test_bimodal_uses_mixture_and_threshold_between_peaks(self):
        """明显双峰时采用混合模型, 分离度达标, 阈值落在两峰之间。"""
        scores = bimodal_scores()
        result = tagging.decide_threshold(scores, 0.2)

        self.assertTrue(result["used_mixture"], msg="双峰分数应判为可采用混合模型")
        self.assertEqual(result["method"], "mixture", msg="方式标记应为 mixture")
        self.assertGreaterEqual(result["separation"], tagging.CAL_MIN_SEPARATION,
                                msg="两成分分离度应达到接受下限")
        self.assertGreaterEqual(result["minor_weight"], tagging.CAL_MIN_WEIGHT,
                                msg="较小成分权重应达到接受下限")
        self.assertGreater(result["separation"], 4.0,
                           msg="两峰相距 0.16、各成分标准差 0.008, 分离度应在 4 以上")
        means = result["means"]
        threshold = result["threshold"]
        self.assertTrue(means[0] < threshold < means[1],
                        msg="阈值应严格落在两峰均值之间, 实际 {} 不在 ({}, {}) 内".format(
                            threshold, means[0], means[1]))
        # 交点应靠近两峰之间偏孤立的一侧: 高峰更密, 交点因此更靠低峰, 这里只断言
        # 它不是简单的中点, 以免把实现细节写死成分位口径。
        self.assertGreater(threshold, 0.10, msg="交点不应低于低峰均值")
        self.assertLess(threshold, 0.26, msg="交点不应高于高峰均值")

    def test_single_gaussian_is_split_but_rejected(self):
        """单个高斯会被劈成两半, 但分离度只有 2.65 上下, 必须退回兜底分位。

        这一条是相对判据的存在理由: 用旧的绝对均值差 0.02 时, 该分布的均值差约
        0.032, 会被误判为双峰, 阈值落到分布中部, 命中率被抬到五成以上。
        """
        scores = single_gaussian_scores()
        result = tagging.decide_threshold(scores, 0.2)

        self.assertFalse(result["used_mixture"], msg="单个高斯不应判为可分")
        self.assertEqual(result["method"], "quantile", msg="方式标记应为 quantile")
        # 均值差本身足以越过旧的 0.02 绝对门槛, 说明问题确实出在判据而非拟合。
        self.assertGreater(result["mean_diff"], 0.02,
                           msg="该分布的均值差本应越过旧的绝对门槛")
        self.assertLess(result["separation"], tagging.CAL_MIN_SEPARATION,
                        msg="分离度应低于 3.0, 实际 {:.2f}".format(result["separation"]))
        self.assertLess(result["separation"], 3.0,
                        msg="单峰劈半的理论分离度约 2.65, 不应达到 3.0")
        expected = float(np.quantile(scores, 1.0 - 0.2))
        self.assertAlmostEqual(result["threshold"], expected, places=9,
                               msg="被拒绝后应退回 1-q 分位")

    def test_unimodal_falls_back_to_quantile(self):
        """单峰窄带分布退回兜底分位; 兜底分位为 null 时阈值置空。

        兜底分位的语义是预期命中率, 因此阈值取 1-q 分位, 命中率应约等于 q。这一
        条同时锁住两件事: 分位分支被走到, 以及 q 被解释成命中率而非分位位置。
        """
        scores = narrow_band_scores()
        result = tagging.decide_threshold(scores, 0.2)

        self.assertFalse(result["used_mixture"], msg="窄带单峰分布不应判为可分")
        self.assertEqual(result["method"], "quantile", msg="方式标记应为 quantile")
        self.assertLess(result["separation"], tagging.CAL_MIN_SEPARATION,
                        msg="两成分分离度应低于接受下限")
        expected = float(np.quantile(scores, 1.0 - 0.2))
        self.assertAlmostEqual(result["threshold"], expected, places=9,
                               msg="退回的阈值应等于 1-q 分位")
        hit_rate = float((scores >= result["threshold"]).mean())
        self.assertAlmostEqual(hit_rate, 0.2, delta=0.02,
                               msg="命中率应约等于兜底分位 0.2, 实际 {:.3f}".format(hit_rate))

        # 兜底分位为 null 时不得猜默认值: 阈值置空, 由人工指定。
        blank = tagging.decide_threshold(scores, None)
        self.assertFalse(blank["used_mixture"], msg="无兜底分位时也不应采用混合模型")
        self.assertEqual(blank["method"], "unset", msg="方式标记应为 unset")
        self.assertIsNone(blank["threshold"], msg="兜底分位为 null 时阈值应为 None")
        self.assertIn("人工指定", blank["reason"], msg="原因应提示需人工指定阈值")


class TestQuantileAndHitBoundary(unittest.TestCase):
    """分位口径与命中判定的边界。"""

    def test_quantile_threshold_and_hit_boundary(self):
        """分位阈值取 1-q, 命中含等号, 阈值缺失时一律不命中。"""
        scores = np.array([0.0, 0.1, 0.2, 0.3, 0.4])

        # q = 0.2 预期命中 20%, 即分数不低于 0.32 的那一条。
        self.assertAlmostEqual(tagging.quantile_threshold(scores, 0.2), 0.32, places=9,
                               msg="q 应解释为命中率, 阈值取 1-q 分位")
        # 端点: q 趋近 0 时阈值趋近最大值, q 趋近 1 时阈值趋近最小值。
        self.assertAlmostEqual(tagging.quantile_threshold(scores, 0.0), 0.4, places=9,
                               msg="q 为 0 时阈值应等于最大值")
        self.assertAlmostEqual(tagging.quantile_threshold(scores, 1.0), 0.0, places=9,
                               msg="q 为 1 时阈值应等于最小值")
        # 退化输入: 空分数与缺失兜底分位都返回 None, 不抛异常。
        self.assertIsNone(tagging.quantile_threshold([], 0.2),
                          msg="空分数应返回 None")
        self.assertIsNone(tagging.quantile_threshold(scores, None),
                          msg="兜底分位为 null 应返回 None")

        # 命中判定: 等于阈值算命中, 低一个最小步长即不命中, 阈值缺失不命中。
        threshold = 0.2
        self.assertEqual(tagging.is_hit(0.2, threshold), 1, msg="等于阈值应命中")
        self.assertEqual(tagging.is_hit(np.nextafter(0.2, 0.0), threshold), 0,
                         msg="略低于阈值不应命中")
        self.assertEqual(tagging.is_hit(0.21, threshold), 1, msg="高于阈值应命中")
        self.assertEqual(tagging.is_hit(0.9, None), 0, msg="阈值缺失时一律不命中")
        self.assertEqual(tagging.is_hit(None, threshold), 0, msg="分数缺失时不应命中")
        self.assertEqual(tagging.is_hit(float("nan"), threshold), 0,
                         msg="nan 不应命中")


class TestKeysetDigest(unittest.TestCase):
    """键集哈希与版本标记的构造与拆解。"""

    def test_digest_is_order_independent_and_sensitive(self):
        """同一键集换顺序得到同一哈希, 增删一个键即改变哈希。"""
        keys = ["a photo of a beach", "a photo of calm water"]
        digest = tagging.keyset_digest(keys)

        self.assertEqual(digest, tagging.keyset_digest(list(reversed(keys))),
                         msg="哈希不应受词表顺序影响")
        self.assertEqual(len(digest), tagging.KEYSET_DIGEST_CHARS,
                         msg="哈希长度应为 {} 位十六进制".format(
                             tagging.KEYSET_DIGEST_CHARS))
        self.assertNotEqual(digest, tagging.keyset_digest(keys + ["a photo of snow"]),
                            msg="增加一个键即应改变哈希")
        self.assertNotEqual(digest, tagging.keyset_digest(keys[:1]),
                            msg="删掉一个键即应改变哈希")

    def test_version_token_round_trip(self):
        """标记含词表版本与键集哈希, 拆解后两者都能取回; 旧格式的哈希为 None。"""
        keys = ["a photo of a beach"]
        token = tagging.score_version_token("1", keys)
        version, digest = tagging.split_version_token(token)

        self.assertEqual(version, "1", msg="应能取回词表版本")
        self.assertEqual(digest, tagging.keyset_digest(keys), msg="应能取回键集哈希")

        old_version, old_digest = tagging.split_version_token("1")
        self.assertEqual(old_version, "1", msg="旧格式的版本号应原样返回")
        self.assertIsNone(old_digest, msg="旧格式没有哈希, 应记为 None 表示无从判断")


class TestDriftDetection(unittest.TestCase):
    """detect_drift 的判定口径。"""

    def test_first_calibration_is_not_drift(self):
        """没有上一轮结果时不报漂移。"""
        moved, why = tagging.detect_drift(None, None, -0.03, "mixture")
        self.assertFalse(moved, msg="首次标定不应判为漂移")
        self.assertIn("首次", why, msg="说明应指出是首次标定")

    def test_small_change_is_not_drift(self):
        """阈值变动在容差内且方式未变时不报漂移。"""
        moved, _ = tagging.detect_drift(-0.0300, "mixture", -0.0305, "mixture")
        self.assertFalse(moved, msg="变动 0.0005 在 {} 容差内, 不应告警".format(
            tagging.CAL_DRIFT_LIMIT))

    def test_large_change_or_method_switch_is_drift(self):
        """阈值变动超过容差, 或取阈值的方式改变, 都算漂移。"""
        moved, why = tagging.detect_drift(-0.0300, "mixture", -0.0500, "mixture")
        self.assertTrue(moved, msg="变动 0.02 超过容差, 应判为漂移")
        self.assertIn("阈值变动", why, msg="说明应指出阈值变动")

        moved, why = tagging.detect_drift(-0.0300, "mixture", -0.0302, "quantile")
        self.assertTrue(moved, msg="方式由混合改为分位, 即使阈值几乎不变也应告警")
        self.assertIn("方式", why, msg="说明应指出方式变化")

        moved, why = tagging.detect_drift(None, "quantile", -0.0300, "quantile")
        self.assertTrue(moved, msg="由无阈值变为有阈值应告警")
        self.assertIn("无阈值", why, msg="说明应指出阈值从无到有")


if __name__ == "__main__":
    unittest.main()
