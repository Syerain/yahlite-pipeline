"""L0 确定性像素统计的纯函数单元测试, 只用标准库 unittest。

运行方式（在仓库根目录）:
    python -m unittest discover -s tests -v

覆盖范围:
    metrics.compute_pixel_metrics 的灰度判定、饱和度、亮度离散度、曝光健康度、
    宽高比与跨 0 度边界的色相圆均值;
    metrics.looks_like_screenshot 的文件名判据;
    metrics.metrics_for 的键集合与值类型。

约定:
    全部图像现场构造, 不读取 data/ 与 input/ 下的任何真实文件;
    只测试纯函数, 不建库、不写库、不调用 preprocess 的主流程;
    随机像素统一使用固定种子, 结果可重复。
"""
from __future__ import annotations

import colorsys
import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

# 项目模块之间是平铺 import (import config as cfg / import db), 因此需要把 src
# 放进 sys.path。这里按本文件自身位置相对定位到仓库根再拼 src, 不写死任何绝对
# 路径。
_HERE = Path(__file__).resolve().parent
_SRC = _HERE.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import metrics  # noqa: E402

# metrics_for 的契约键, 按类型分两组。这里显式写出而不从 metrics.METRIC_FIELDS
# 推导, 目的是让本用例独立于实现内部的常量表: 列名一旦增删, 断言才会真正报出
# 差异。
FLOAT_KEYS = (
    "sat_mean", "sat_std", "val_mean", "val_std",
    "luma_mean", "luma_std", "exposure",
    "gray_ratio", "clipped_ratio", "hue_mean", "hue_spread",
    "warm_ratio", "color_temp",
    "palette_conc", "aspect",
)
INT_KEYS = ("is_grayscale", "is_screenshot", "width", "height")

# 取值范围必须落在单位区间的键 (含两端)。
UNIT_KEYS = ("sat_mean", "val_mean", "exposure", "gray_ratio", "clipped_ratio",
             "hue_spread", "warm_ratio", "palette_conc")


def solid_image(color, size=(48, 48)) -> Image.Image:
    """生成一张纯色 RGB 图, color 为 (R, G, B) 三元组。"""
    width, height = size
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    arr[:, :] = color
    return Image.fromarray(arr, "RGB")


def hsv_rgb(hue_deg: float, sat: float = 1.0, val: float = 1.0) -> tuple:
    """把 HSV 折算成 0 至 255 的 RGB 三元组。

    用标准库 colorsys 而不是自己写分支, 是为了让构造侧与被测侧不共用同一套
    公式: 若两边犯了同一个错, 用例仍然能暴露出来。折算会带来最多 1 度的量化
    误差, 故断言一律留出相应余量。
    """
    r, g, b = colorsys.hsv_to_rgb(hue_deg / 360.0, sat, val)
    return (int(round(r * 255)), int(round(g * 255)), int(round(b * 255)))


def hue_solid_image(hue_deg: float, size=(48, 48)) -> Image.Image:
    """生成一张该色相、满饱和满明度的纯色图。"""
    return solid_image(hsv_rgb(hue_deg), size)


class TestPixelMetrics(unittest.TestCase):
    """compute_pixel_metrics 的像素统计口径。"""

    def test_pure_gray_image_is_grayscale(self):
        """纯灰图的灰度占比为 1, is_grayscale 取 1, 且饱和度为 0。"""
        m = metrics.compute_pixel_metrics(solid_image((128, 128, 128)))

        self.assertEqual(m["is_grayscale"], 1, msg="纯灰图应判为灰度")
        self.assertEqual(m["gray_ratio"], 1.0, msg="纯灰图的灰度占比应为 1")
        self.assertEqual(m["sat_mean"], 0.0, msg="纯灰图的饱和度均值应为 0")

    def test_saturated_solid_is_not_grayscale(self):
        """满饱和纯色图的灰度占比为 0, is_grayscale 取 0。"""
        m = metrics.compute_pixel_metrics(solid_image((255, 0, 0)))

        self.assertEqual(m["is_grayscale"], 0, msg="纯饱和色不应判为灰度")
        self.assertEqual(m["gray_ratio"], 0.0, msg="纯饱和色的灰度占比应为 0")
        self.assertEqual(m["sat_mean"], 1.0, msg="纯红图的饱和度均值应为 1")

    def test_clipped_ratio_near_one_for_black_and_white(self):
        """纯黑图与纯白图的 clipped_ratio 都接近 1。

        两端都是编码区间之外: 纯黑图的亮度 0 低于 8, 纯白图的亮度 255 高于 247,
        整幅像素都被计入裁剪。这类空帧同时被灰度判据排除, 因为它们既没有色彩也
        没有细节, 不属于可用的灰度照片。
        """
        black = metrics.compute_pixel_metrics(solid_image((0, 0, 0)))
        white = metrics.compute_pixel_metrics(solid_image((255, 255, 255)))

        self.assertGreater(black["clipped_ratio"], 0.95,
                           msg="纯黑图的裁剪比例应接近 1, 实际 {}".format(
                               black["clipped_ratio"]))
        self.assertGreater(white["clipped_ratio"], 0.95,
                           msg="纯白图的裁剪比例应接近 1, 实际 {}".format(
                               white["clipped_ratio"]))
        self.assertEqual(black["is_grayscale"], 0,
                         msg="整幅裁剪的空帧不应判为灰度")
        self.assertEqual(white["is_grayscale"], 0,
                         msg="整幅裁剪的空帧不应判为灰度")

    def test_overexposed_color_is_not_grayscale(self):
        """高饱和且未裁剪的彩色图与严重过曝的彩色图都不判灰度。

        过曝一侧的三通道一起撞到上限, 颜色差被编码区间截断, 饱和度塌陷到阈值
        以下, 因此 gray_ratio 达到 1; 若只看饱和度就会把它判成灰度。裁剪比例
        上限把这类照片拦在外面。
        """
        colorful = metrics.compute_pixel_metrics(solid_image((200, 60, 60)))
        blown = metrics.compute_pixel_metrics(solid_image((255, 244, 244)))

        self.assertEqual(colorful["is_grayscale"], 0,
                         msg="高饱和彩色图不应判为灰度")
        self.assertEqual(colorful["clipped_ratio"], 0.0,
                         msg="未裁剪的彩色图 clipped_ratio 应为 0, 实际 {}".format(
                             colorful["clipped_ratio"]))
        self.assertEqual(blown["gray_ratio"], 1.0,
                         msg="过曝彩色图的饱和度已塌陷, gray_ratio 应为 1")
        self.assertGreater(blown["clipped_ratio"], 0.30,
                           msg="过曝彩色图的裁剪比例应超过上限, 实际 {}".format(
                               blown["clipped_ratio"]))
        self.assertEqual(blown["is_grayscale"], 0,
                         msg="裁剪比例超限的过曝彩色图不应判为灰度")

    def test_high_saturation_mean_exceeds_low(self):
        """高饱和图的 sat_mean 明显高于低饱和图, 两者差距大于 0.5。"""
        high = metrics.compute_pixel_metrics(solid_image((255, 0, 0)))
        low = metrics.compute_pixel_metrics(solid_image((130, 128, 128)))

        self.assertGreater(high["sat_mean"], low["sat_mean"] + 0.5,
                           msg="高饱和 {} 应明显高于低饱和 {}".format(
                               high["sat_mean"], low["sat_mean"]))
        self.assertLess(low["sat_mean"], 0.1,
                        msg="低饱和图的 sat_mean 应接近 0, 实际 {}".format(low["sat_mean"]))

    def test_noise_luma_std_exceeds_solid(self):
        """高频噪声图的 luma_std 明显高于纯色图, 纯色图应接近 0。"""
        rng = np.random.default_rng(20260102)
        noise = rng.integers(0, 256, (96, 96), dtype=np.uint8)
        arr = np.repeat(noise[:, :, None], 3, axis=2)
        noisy = metrics.compute_pixel_metrics(Image.fromarray(arr, "RGB"))
        flat = metrics.compute_pixel_metrics(solid_image((128, 128, 128)))

        self.assertGreater(noisy["luma_std"], 20.0,
                           msg="均匀噪声的 luma_std 应明显大于 0, 实际 {}".format(
                               noisy["luma_std"]))
        self.assertLess(flat["luma_std"], 0.5,
                        msg="纯色图的 luma_std 应接近 0, 实际 {}".format(flat["luma_std"]))
        self.assertGreater(noisy["luma_std"], flat["luma_std"] + 20.0,
                           msg="噪声图的亮度离散度应显著高于纯色图")

    def test_black_exposure_below_mid_gray(self):
        """全黑图的 exposure 明显低于中灰图, 后者接近 1。"""
        black = metrics.compute_pixel_metrics(solid_image((0, 0, 0)))
        gray = metrics.compute_pixel_metrics(solid_image((128, 128, 128)))

        self.assertLess(black["exposure"], 0.1,
                        msg="全黑图的曝光健康度应接近 0, 实际 {}".format(black["exposure"]))
        self.assertGreater(gray["exposure"], 0.95,
                           msg="中灰图的曝光健康度应接近 1, 实际 {}".format(gray["exposure"]))
        self.assertGreater(gray["exposure"], black["exposure"] + 0.8,
                           msg="中灰图的 exposure 应显著高于全黑图")

    def test_aspect_matches_width_over_height(self):
        """横图与竖图的 aspect 分别等于宽除以高。"""
        landscape = metrics.compute_pixel_metrics(solid_image((10, 20, 30), (400, 200)))
        portrait = metrics.compute_pixel_metrics(solid_image((10, 20, 30), (200, 400)))

        self.assertEqual(landscape["aspect"], 2.0,
                         msg="400x200 的 aspect 应为 2.0, 实际 {}".format(landscape["aspect"]))
        self.assertEqual(portrait["aspect"], 0.5,
                         msg="200x400 的 aspect 应为 0.5, 实际 {}".format(portrait["aspect"]))

    def test_hue_mean_wraps_across_zero_degrees(self):
        """一半 350 度、一半 10 度的图, 色相圆均值应接近 0 或 360 而非 180。

        算术平均会给出 180 度, 这是色相统计最典型的错误; 圆均值把两个角度视为
        单位向量相加, 合向量落在 0 度方向。同时核对色相集中度: 两个角度相差仅
        20 度, 合向量长度应接近 1。
        """
        width, height = 64, 32
        arr = np.zeros((height, width, 3), dtype=np.uint8)
        arr[:, : width // 2] = hsv_rgb(350.0)
        arr[:, width // 2:] = hsv_rgb(10.0)
        m = metrics.compute_pixel_metrics(Image.fromarray(arr, "RGB"))

        offset = min(abs(m["hue_mean"]), abs(m["hue_mean"] - 360.0))
        self.assertLess(offset, 1.0,
                        msg="跨 0 度的色相均值应落在 0 附近, 实际 {} 度".format(m["hue_mean"]))
        self.assertGreater(m["hue_spread"], 0.9,
                           msg="相差 20 度的两簇色相应高度集中, 实际 {}".format(
                               m["hue_spread"]))


class TestLooksLikeScreenshot(unittest.TestCase):
    """looks_like_screenshot 的文件名判据。"""

    def test_screenshot_filename_flagged(self):
        """文件名含 screenshot 片段时返回 1, 与尺寸无关。"""
        flag = metrics.looks_like_screenshot("Screenshot_20260102_134746.jpg", 3000, 2000)

        self.assertEqual(flag, 1,
                         msg="Screenshot_20260102_134746.jpg 应判为截图, 实际 {}".format(flag))

    def test_camera_filename_not_flagged(self):
        """相机原片的常规命名与非屏幕尺寸返回 0。"""
        flag = metrics.looks_like_screenshot("IMG_20260211_225901.jpg", 4032, 3024)

        self.assertEqual(flag, 0,
                         msg="IMG_20260211_225901.jpg 不应判为截图, 实际 {}".format(flag))


class TestMetricsFor(unittest.TestCase):
    """metrics_for 的键集合与值类型契约。"""

    def test_returns_all_contract_keys_with_expected_types(self):
        """返回字典含全部约定键, 浮点键为 float, 整型键为 int, 且取值范围正确。"""
        m = metrics.metrics_for(hue_solid_image(200.0), "IMG_20260211_225901.jpg")

        for key in FLOAT_KEYS + INT_KEYS:
            self.assertIn(key, m, msg="metrics_for 缺少键 {}".format(key))

        for key in FLOAT_KEYS:
            value = m[key]
            self.assertIsInstance(value, float,
                                  msg="键 {} 应为 float, 实际 {}".format(
                                      key, type(value).__name__))
            self.assertNotIsInstance(value, bool,
                                     msg="键 {} 不应是布尔值".format(key))
        for key in INT_KEYS:
            value = m[key]
            self.assertIsInstance(value, int,
                                  msg="键 {} 应为 int, 实际 {}".format(
                                      key, type(value).__name__))
            self.assertNotIsInstance(value, bool,
                                     msg="键 {} 不应是布尔值".format(key))

        self.assertIn(m["is_grayscale"], (0, 1), msg="is_grayscale 只能取 0 或 1")
        self.assertIn(m["is_screenshot"], (0, 1), msg="is_screenshot 只能取 0 或 1")
        self.assertEqual((m["width"], m["height"]), (48, 48),
                         msg="宽高应等于输入图像的尺寸")
        self.assertGreaterEqual(m["luma_mean"], 0.0, msg="luma_mean 不应为负")
        self.assertLessEqual(m["luma_mean"], 255.0, msg="luma_mean 不应超过 255")
        self.assertGreaterEqual(m["hue_mean"], 0.0, msg="hue_mean 不应为负")
        self.assertLessEqual(m["hue_mean"], 360.0, msg="hue_mean 不应超过 360")
        self.assertGreaterEqual(m["color_temp"], -1.0, msg="color_temp 不应小于 -1")
        self.assertLessEqual(m["color_temp"], 1.0, msg="color_temp 不应大于 1")
        for key in UNIT_KEYS:
            self.assertGreaterEqual(m[key], 0.0, msg="{} 不应为负".format(key))
            self.assertLessEqual(m[key], 1.0, msg="{} 不应大于 1".format(key))


if __name__ == "__main__":
    unittest.main(verbosity=2)
