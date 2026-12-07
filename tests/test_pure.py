"""纯函数单元测试, 只用标准库 unittest。

运行方式（在仓库根目录）:
    python -m unittest discover -s tests -v

约定:
- 全部用例使用合成数据, 不读取 data/ 与 input/ 下的任何真实文件;
- 不 import torch 与 insightface, 因此不会触发 CUDA 初始化;
- 每个用例自带数据构造, 不共享可变全局状态;
- 随机数统一使用固定种子, 结果可重复。

被覆盖的函数:
    preprocess.dms_to_deg, preprocess.read_exif, preprocess.quality_score,
    cluster_faces.renumber, cluster_faces.cluster_once,
    cluster_faces.attach_noise, cluster_faces.match_gt,
    scene.build_tight_sets
"""
from __future__ import annotations

import io
import os
import sqlite3
import sys
import unittest

import numpy as np

# 项目模块之间是平铺 import (import config as cfg / import db), 因此需要把 src
# 放进 sys.path. 这里按 test_pure.py 自身位置相对定位到仓库根再拼 src,
# 不写死任何绝对路径.
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
_SRC = os.path.join(_ROOT, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from PIL import Image  # noqa: E402  (preprocess 的依赖, 也是构造 EXIF 的工具)

try:
    import preprocess  # noqa: E402
    _PREPROCESS_ERR = None
except Exception as exc:                    # 缺少第三方依赖时优雅跳过
    preprocess = None
    sys.modules.pop("preprocess", None)
    _PREPROCESS_ERR = "{}: {}".format(type(exc).__name__, exc)

try:
    import cluster_faces  # noqa: E402
    _CLUSTER_ERR = None
except Exception as exc:
    cluster_faces = None
    sys.modules.pop("cluster_faces", None)
    _CLUSTER_ERR = "{}: {}".format(type(exc).__name__, exc)

try:
    import scene  # noqa: E402
    _SCENE_ERR = None
except Exception as exc:
    scene = None
    sys.modules.pop("scene", None)
    _SCENE_ERR = "{}: {}".format(type(exc).__name__, exc)


SKIP_PREPROCESS = "preprocess 无法导入: {}".format(_PREPROCESS_ERR)
SKIP_CLUSTER = "cluster_faces 无法导入: {}".format(_CLUSTER_ERR)
SKIP_SCENE = "scene 无法导入: {}".format(_SCENE_ERR)


def _unit(v: np.ndarray) -> np.ndarray:
    """L2 归一化, 与流水线对 embeddding 的口径一致。"""
    return v / (np.linalg.norm(v) + 1e-12)


def _axis_vector(dim: int, index: int) -> np.ndarray:
    """dim 维单位基向量 e_index。"""
    v = np.zeros(dim, dtype=np.float32)
    v[index] = 1.0
    return v


def _near(rng, base: np.ndarray, scale: float = 0.005) -> np.ndarray:
    """在 base 方向附近的单位向量。scale 越小, 与 base 的余弦越接近 1。"""
    dim = base.shape[0]
    return _unit(base + scale * rng.standard_normal(dim)).astype(np.float32)


def _jpeg_bytes(exif=None) -> bytes:
    """在内存里生成一张 JPEG, 可选写入 EXIF。"""
    img = Image.new("RGB", (32, 24), (10, 20, 30))
    buf = io.BytesIO()
    if exif is None:
        img.save(buf, format="JPEG")
    else:
        img.save(buf, format="JPEG", exif=exif.tobytes())
    return buf.getvalue()


def _open_jpeg(data: bytes) -> Image.Image:
    return Image.open(io.BytesIO(data))


@unittest.skipIf(preprocess is None, SKIP_PREPROCESS)
class TestDmsToDeg(unittest.TestCase):
    """度分秒转十进制度。"""

    def test_basic_conversion(self):
        # 116 度 23 分 30 秒
        self.assertAlmostEqual(
            preprocess.dms_to_deg((116, 23, 30)),
            116.0 + 23.0 / 60.0 + 30.0 / 3600.0,
            places=9)

    def test_accepts_float_and_string_components(self):
        expected = 116.0 + 23.0 / 60.0 + 30.5 / 3600.0
        self.assertAlmostEqual(preprocess.dms_to_deg((116.0, 23.0, 30.5)),
                               expected, places=9)
        self.assertAlmostEqual(preprocess.dms_to_deg(("116", "23", "30.5")),
                               expected, places=9)

    def test_zero(self):
        self.assertEqual(preprocess.dms_to_deg((0, 0, 0)), 0.0)

    def test_returns_positive_magnitude_only(self):
        """函数只做数值转换, 南纬与西经的负号由调用方补。"""
        value = preprocess.dms_to_deg((33, 51, 54))
        self.assertAlmostEqual(value, 33.865, places=6)
        self.assertGreater(value, 0.0)


@unittest.skipIf(preprocess is None, SKIP_PREPROCESS)
class TestReadExif(unittest.TestCase):
    """EXIF 解析。"""

    def _exif(self):
        ex = Image.Exif()
        ex[274] = 6                     # Orientation
        ex[271] = "TESTMAKE"            # Make
        ex[272] = "TESTMODEL"           # Model
        ex[36867] = "2021:05:04 12:34:56"   # DateTimeOriginal
        return ex

    def test_parses_orientation_camera_and_shot_time(self):
        img = _open_jpeg(_jpeg_bytes(self._exif()))
        out = preprocess.read_exif(img)
        self.assertEqual(out["orientation"], 6)
        self.assertEqual(out["camera"], "TESTMAKE TESTMODEL")
        self.assertEqual(out["shot_time"], "2021-05-04T12:34:56")

    def test_missing_exif_returns_all_expected_keys_with_none(self):
        out = preprocess.read_exif(_open_jpeg(_jpeg_bytes()))
        expected = {"orientation", "camera", "shot_time", "gps_lat", "gps_lon"}
        self.assertEqual(set(out), expected)
        for key in sorted(expected):
            self.assertIsNone(out[key], msg="{} 应为 None".format(key))

    def test_incomplete_datetime_is_ignored(self):
        """长度不足或分隔符位置不对的时间串不写入 shot_time。"""
        ex = Image.Exif()
        ex[36867] = "2021:05:04"
        out = preprocess.read_exif(_open_jpeg(_jpeg_bytes(ex)))
        self.assertIsNone(out["shot_time"])

    def test_datetime_falls_back_to_datetime_tag(self):
        """DateTimeOriginal 缺失时回退到 306 (DateTime)。"""
        ex = Image.Exif()
        ex[306] = "1999:12:31 23:59:59"
        out = preprocess.read_exif(_open_jpeg(_jpeg_bytes(ex)))
        self.assertEqual(out["shot_time"], "1999-12-31T23:59:59")


@unittest.skipIf(preprocess is None, SKIP_PREPROCESS)
class TestQualityScore(unittest.TestCase):
    """质量分: 清晰度项主导。"""

    def test_noise_scores_far_above_flat_color(self):
        flat = Image.new("RGB", (256, 256), (128, 128, 128))
        rng = np.random.default_rng(20240502)
        arr = np.clip(128.0 + rng.normal(0.0, 40.0, (256, 256, 3)), 0, 255)
        noisy = Image.fromarray(arr.astype(np.uint8), mode="RGB")

        flat_score = preprocess.quality_score(flat)
        noisy_score = preprocess.quality_score(noisy)

        self.assertLess(flat_score, 0.1)
        self.assertGreater(noisy_score, flat_score + 1.0)

    def test_score_is_rounded_float(self):
        rng = np.random.default_rng(20240503)
        arr = np.clip(128.0 + rng.normal(0.0, 25.0, (120, 90, 3)), 0, 255)
        img = Image.fromarray(arr.astype(np.uint8), mode="RGB")
        score = preprocess.quality_score(img)
        self.assertIsInstance(score, float)
        self.assertEqual(score, round(score, 3))

    def test_flat_color_is_neutral_and_finite(self):
        """纯色图清晰度为零, 曝光项无法单独抬高总分。"""
        for level in (0, 128, 255):
            img = Image.new("RGB", (64, 64), (level, level, level))
            score = preprocess.quality_score(img)
            self.assertTrue(np.isfinite(score))
            self.assertLess(score, 0.1)


@unittest.skipIf(cluster_faces is None, SKIP_CLUSTER)
class TestRenumber(unittest.TestCase):
    """簇标签重编号。"""

    def test_gaps_closed_and_noise_preserved(self):
        labels = np.array([-1, 5, 5, 9, -1, 9, 12], dtype=int)
        out = cluster_faces.renumber(labels)
        self.assertEqual(out.tolist(), [-1, 1, 1, 2, -1, 2, 3])

    def test_numbers_start_at_one_and_are_contiguous(self):
        labels = np.array([7, 7, 3, 7, 42, 3], dtype=int)
        out = cluster_faces.renumber(labels)
        ids = sorted(set(int(x) for x in out) - {-1})
        self.assertEqual(ids, list(range(1, len(ids) + 1)))
        self.assertNotIn(0, ids)

    def test_all_noise_stays_noise(self):
        out = cluster_faces.renumber(np.array([-1, -1, -1], dtype=int))
        self.assertEqual(out.tolist(), [-1, -1, -1])

    def test_already_contiguous_is_unchanged(self):
        labels = np.array([1, 1, 2, 3, 3], dtype=int)
        out = cluster_faces.renumber(labels)
        self.assertEqual(out.tolist(), labels.tolist())

    def test_empty_input(self):
        out = cluster_faces.renumber(np.array([], dtype=int))
        self.assertEqual(len(out), 0)


@unittest.skipIf(cluster_faces is None, SKIP_CLUSTER)
class TestClusterOnce(unittest.TestCase):
    """两遍聚类: DBSCAN 加平均链接合并。"""

    DIM = 512

    def _two_blobs(self, seed: int, per_cluster: int = 8):
        rng = np.random.default_rng(seed)
        e1 = _axis_vector(self.DIM, 0)
        e2 = _axis_vector(self.DIM, 1)      # 与 e1 正交
        block_a = [_near(rng, e1) for _ in range(per_cluster)]
        block_b = [_near(rng, e2) for _ in range(per_cluster)]
        embs = np.vstack(block_a + block_b).astype(np.float32)
        return embs, per_cluster

    def test_two_orthogonal_blobs_stay_apart(self):
        embs, per_cluster = self._two_blobs(seed=20240504)
        labels = cluster_faces.cluster_once(
            embs, sim=0.65, min_samples=3, merge_sim=0.50)

        clusters = sorted({int(x) for x in labels} - {-1})
        self.assertGreaterEqual(len(clusters), 2)

        first = labels[:per_cluster].tolist()
        second = labels[per_cluster:].tolist()
        self.assertEqual(len(set(first)), 1, msg="第一簇被拆开: {}".format(first))
        self.assertEqual(len(set(second)), 1, msg="第二簇被拆开: {}".format(second))
        self.assertNotEqual(first[0], second[0])
        self.assertNotIn(-1, labels.tolist())

    def test_isolated_face_stays_noise(self):
        rng = np.random.default_rng(20240505)
        e1 = _axis_vector(self.DIM, 0)
        e2 = _axis_vector(self.DIM, 1)
        block = [_near(rng, e1) for _ in range(4)]
        lonely = _near(rng, e2)
        embs = np.vstack(block + [lonely]).astype(np.float32)

        labels = cluster_faces.cluster_once(
            embs, sim=0.65, min_samples=3, merge_sim=0.50)

        self.assertEqual(int(labels[-1]), -1)
        self.assertEqual(len(set(int(x) for x in labels[:4])), 1)


@unittest.skipIf(cluster_faces is None, SKIP_CLUSTER)
class TestAttachNoise(unittest.TestCase):
    """噪声吸附。"""

    DIM = 512

    def _fixture(self, seed: int = 20240506, noise_scale: float = 0.01):
        """4 张同簇脸 + 1 张待判定噪声脸。"""
        rng = np.random.default_rng(seed)
        e1 = _axis_vector(self.DIM, 0)
        members = [_near(rng, e1) for _ in range(4)]
        noise = _near(rng, e1, scale=noise_scale)
        embs = np.vstack(members + [noise]).astype(np.float32)
        return embs, np.array([1, 1, 1, 1, -1], dtype=int)

    def test_high_similarity_noise_is_attached(self):
        embs, labels = self._fixture()
        n = cluster_faces.attach_noise(embs, labels, attach_sim=0.55)
        self.assertEqual(n, 1)
        self.assertEqual(int(labels[-1]), 1)

    def test_disabled_attach_returns_zero_and_keeps_labels(self):
        for attach_sim in (0.0, -0.5):
            embs, labels = self._fixture()
            before = labels.tolist()
            n = cluster_faces.attach_noise(embs, labels, attach_sim=attach_sim)
            self.assertEqual(n, 0)
            self.assertEqual(labels.tolist(), before)

    def test_dissimilar_noise_is_not_attached(self):
        rng = np.random.default_rng(20240507)
        e1 = _axis_vector(self.DIM, 0)
        e2 = _axis_vector(self.DIM, 1)
        members = [_near(rng, e1) for _ in range(4)]
        noise = _near(rng, e2)
        embs = np.vstack(members + [noise]).astype(np.float32)
        labels = np.array([1, 1, 1, 1, -1], dtype=int)

        n = cluster_faces.attach_noise(embs, labels, attach_sim=0.55)
        self.assertEqual(n, 0)
        self.assertEqual(int(labels[-1]), -1)

    def test_gender_conflict_blocks_attach(self):
        embs, labels = self._fixture()
        genders = ["M", "M", "M", "M", "F"]
        n = cluster_faces.attach_noise(embs, labels, attach_sim=0.55,
                                       genders=genders)
        self.assertEqual(n, 0)
        self.assertEqual(int(labels[-1]), -1)

    def test_unknown_gender_does_not_block_attach(self):
        embs, labels = self._fixture()
        genders = ["M", "M", "M", "M", None]
        n = cluster_faces.attach_noise(embs, labels, attach_sim=0.55,
                                       genders=genders)
        self.assertEqual(n, 1)
        self.assertEqual(int(labels[-1]), 1)


@unittest.skipIf(cluster_faces is None, SKIP_CLUSTER)
class TestMatchGt(unittest.TestCase):
    """GT 行到 faces 行的容差匹配。"""

    def _rows(self):
        return [
            {"filename": "a.jpg", "det_score": 0.90, "face_size": 120.0},
            {"filename": "a.jpg", "det_score": 0.80, "face_size": 90.0},
            {"filename": "b.jpg", "det_score": 0.70, "face_size": 70.0},
        ]

    def test_all_within_tolerance_are_paired(self):
        gt = [("p1", "a.jpg", 0.90, 120.0),
              ("p2", "a.jpg", 0.80, 90.0),
              ("p3", "b.jpg", 0.70, 70.0)]
        m, unmatched = cluster_faces.match_gt(self._rows(), gt)
        self.assertEqual(m, {0: "p1", 1: "p2", 2: "p3"})
        self.assertEqual(unmatched, [])

    def test_unmatched_rows_are_reported(self):
        gt = [("p1", "a.jpg", 0.90, 120.0),
              ("p2", "a.jpg", 0.80, 90.0),
              ("p3", "b.jpg", 0.70, 70.0),
              ("p4", "c.jpg", 0.60, 60.0),
              ("p5", "b.jpg", 0.95, 70.0)]
        m, unmatched = cluster_faces.match_gt(self._rows(), gt)
        self.assertEqual(m, {0: "p1", 1: "p2", 2: "p3"})
        self.assertEqual(unmatched, [("p4", "c.jpg", 0.60, 60.0),
                                     ("p5", "b.jpg", 0.95, 70.0)])

    def test_tolerance_is_inclusive(self):
        rows = [{"filename": "x.jpg", "det_score": 0.50, "face_size": 50.0}]
        gt = [("q1", "x.jpg", 0.515, 52.5)]
        m, unmatched = cluster_faces.match_gt(rows, gt)
        self.assertEqual(m, {0: "q1"})
        self.assertEqual(unmatched, [])

    def test_pairs_beyond_tolerance_are_rejected(self):
        rows = [{"filename": "x.jpg", "det_score": 0.50, "face_size": 50.0}]
        cases = [
            ("q2", "x.jpg", 0.53, 50.0),    # 检测分差 0.03 > 0.02
            ("q3", "x.jpg", 0.50, 54.0),    # 尺寸差 4.0 > 3.0
            ("q4", "y.jpg", 0.50, 50.0),    # 文件名不同
        ]
        for gt_row in cases:
            m, unmatched = cluster_faces.match_gt(rows, [gt_row])
            self.assertEqual(m, {}, msg="不应匹配: {}".format(gt_row))
            self.assertEqual(unmatched, [gt_row])

    def test_same_filename_takes_closest_row(self):
        rows = self._rows()
        gt = [("p1", "a.jpg", 0.79, 89.0)]
        m, _ = cluster_faces.match_gt(rows, gt)
        self.assertEqual(m, {1: "p1"})


@unittest.skipIf(scene is None, SKIP_SCENE)
class TestBuildTightSets(unittest.TestCase):
    """紧套图连通分量。"""

    DIM = 512

    def _conn(self, vectors):
        conn = sqlite3.connect(":memory:")
        conn.row_factory = sqlite3.Row
        conn.execute("CREATE TABLE photos (id INTEGER PRIMARY KEY, "
                     "scene_emb BLOB)")
        for pid, vec in vectors:
            conn.execute("INSERT INTO photos (id, scene_emb) VALUES (?, ?)",
                         (pid, vec.astype(np.float16).tobytes()))
        conn.commit()
        return conn

    def test_similar_pair_forms_one_set_and_outlier_stays_alone(self):
        rng = np.random.default_rng(20240508)
        e1 = _axis_vector(self.DIM, 0)
        e2 = _axis_vector(self.DIM, 300)
        v1 = _near(rng, e1)
        v2 = _near(rng, e1)
        v3 = _near(rng, e2)
        # 先确认构造本身满足前提: v1 与 v2 强相似, 与 v3 不相似
        self.assertGreaterEqual(float(v1 @ v2), 0.90)
        self.assertLess(float(v1 @ v3), 0.90)

        conn = self._conn([(1, v1), (2, v2), (3, v3)])
        try:
            mapping, count = scene.build_tight_sets(conn)
        finally:
            conn.close()

        self.assertEqual(set(mapping), {1, 2, 3})
        self.assertEqual(mapping[1], mapping[2])
        self.assertNotEqual(mapping[1], mapping[3])
        self.assertGreaterEqual(count, 2)
        self.assertEqual(count, len(set(mapping.values())))

    def test_orthogonal_photos_are_all_separate(self):
        rng = np.random.default_rng(20240509)
        vectors = [(i + 1, _near(rng, _axis_vector(self.DIM, i)))
                   for i in range(3)]
        conn = self._conn(vectors)
        try:
            mapping, count = scene.build_tight_sets(conn)
        finally:
            conn.close()

        self.assertEqual(set(mapping), {1, 2, 3})
        self.assertEqual(len(set(mapping.values())), 3)
        self.assertEqual(count, 3)

    def test_photos_without_vector_are_not_in_mapping(self):
        rng = np.random.default_rng(20240510)
        conn = self._conn([(1, _near(rng, _axis_vector(self.DIM, 0)))])
        try:
            conn.execute("INSERT INTO photos (id, scene_emb) VALUES (2, NULL)")
            conn.commit()
            mapping, count = scene.build_tight_sets(conn)
        finally:
            conn.close()

        self.assertEqual(set(mapping), {1})
        self.assertEqual(count, 1)

    def test_empty_table(self):
        conn = self._conn([])
        try:
            mapping, count = scene.build_tight_sets(conn)
        finally:
            conn.close()
        self.assertEqual(mapping, {})
        self.assertEqual(count, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
