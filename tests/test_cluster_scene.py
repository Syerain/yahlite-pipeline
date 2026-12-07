"""聚类与场景模块的回归测试, 全部数据现场构造。

运行方式（在仓库根目录）:
    python -m unittest discover -s tests -v

覆盖范围:
    cluster_faces.reclaim_names              命名认领（余弦匹配、贪心一对一、幂等）
    cluster_faces.snapshot_named_persons     破坏性重建之前的命名快照
    cluster_faces.backup_before_recluster    整库备份与同名文件跳过
    cluster_faces.attach_noise               噪声吸附的性别否证、零质心簇与关闭开关
    scene.build_tight_sets                   紧套图连通分量与模块级缓存
    scene.scene_attach                       套图证据吸附与噪声标签剔除

约定:
- 用 db.init_db 在临时目录建库, 用 numpy 生成合成向量; 不读取 data/ 与 input/
  下的任何真实文件, 也不运行任何工序的主流程;
- 人脸嵌入与人物质心统一为 512 维 float32 的 L2 归一化向量, 点积即余弦, 与
  源码口径一致;
- 随机数使用固定种子; 每个用例自带临时目录, 不共享可变状态, 不依赖执行顺序;
- 断言只针对分组关系与返回值, 不断言具体簇编号;
- 依赖缺失（例如系统解释器没有 sklearn 与 cv2）时整类跳过并在原因中保留原始
  异常信息, 不阻断同目录其它测试模块的收集.
"""
from __future__ import annotations

import contextlib
import datetime
import io
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

# 项目模块之间是平铺 import (import config as cfg / import db / import scene),
# 因此需要把 src 放进 sys.path. 这里从本文件位置向上推两层到仓库根, 再拼 src,
# 不写死任何绝对路径.
_HERE = Path(__file__).resolve()
_ROOT = _HERE.parent.parent
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

# 逐个模块做导入保护: 系统解释器上可能缺少 sklearn 与 cv2, 此时 cluster_faces
# 无法导入, 若在模块级无保护地 import 会让整个测试模块变成 _FailedTest, 连带
# 同目录其它用例也无法被收集. 失败时把模块名置为 None 并记录 "类型: 消息",
# 由各 TestCase 上的 skipIf 统一跳过, 收集阶段保持可用.
try:
    import config as cfg  # noqa: E402
    _CONFIG_ERR = None
except Exception as exc:                    # 缺少第三方依赖时优雅跳过
    cfg = None
    sys.modules.pop("config", None)
    _CONFIG_ERR = "{}: {}".format(type(exc).__name__, exc)

try:
    import db  # noqa: E402
    _DB_ERR = None
except Exception as exc:
    db = None
    sys.modules.pop("db", None)
    _DB_ERR = "{}: {}".format(type(exc).__name__, exc)

try:
    import scene  # noqa: E402
    _SCENE_ERR = None
except Exception as exc:
    scene = None
    sys.modules.pop("scene", None)
    _SCENE_ERR = "{}: {}".format(type(exc).__name__, exc)

try:
    import cluster_faces  # noqa: E402
    _CLUSTER_ERR = None
except Exception as exc:
    cluster_faces = None
    sys.modules.pop("cluster_faces", None)
    _CLUSTER_ERR = "{}: {}".format(type(exc).__name__, exc)

SKIP_CONFIG = "config 无法导入: {}".format(_CONFIG_ERR)
SKIP_DB = "db 无法导入: {}".format(_DB_ERR)
SKIP_SCENE = "scene 无法导入: {}".format(_SCENE_ERR)
SKIP_CLUSTER = "cluster_faces 无法导入: {}".format(_CLUSTER_ERR)

# 嵌入维度取自配置, 与流水线的 512 维口径保持同源; config 缺失时回退到 512,
# 避免模块顶层就抛 AttributeError 而破坏测试收集.
if cfg is not None:
    DIM = getattr(cfg, "EMBED_DIM", 512)
else:
    DIM = 512

# 读取标准输出用到的两个标准库工具, 用于核对函数打印的认领与丢失计数.
_stdout = contextlib.redirect_stdout
_StringIO = io.StringIO


def _unit(vec: np.ndarray) -> np.ndarray:
    """L2 归一化, 与流水线对嵌入与质心的口径一致。"""
    return vec / (np.linalg.norm(vec) + 1e-12)


def _axis(index: int, dim: int = DIM) -> np.ndarray:
    """dim 维单位基向量 e_index。"""
    vec = np.zeros(dim, dtype=np.float32)
    vec[index] = 1.0
    return vec


def _near(rng, base: np.ndarray, scale: float = 0.005) -> np.ndarray:
    """在 base 方向附近的单位向量; scale 越小, 与 base 的余弦越接近 1。"""
    noisy = base + scale * rng.standard_normal(base.shape[0])
    return _unit(noisy).astype(np.float32)


def _blob(vec) -> bytes:
    """把向量写成 float32 字节串, 与 centroid / embedding 的存储形式一致。"""
    return np.asarray(vec, dtype=np.float32).tobytes()


# 基类自身依赖 db 与 scene: setUp 会清空 scene 的紧套图缓存, make_conn 会调用
# db.connect 与 db.init_db. 这两个模块缺失时, 所有子类同样无法运行, 因此在这里
# 一并判定; 子类再各自追加自己直接依赖的模块判据.
@unittest.skipIf(db is None, SKIP_DB)
@unittest.skipIf(scene is None, SKIP_SCENE)
class _TempDbCase(unittest.TestCase):
    """提供临时目录, 以及按需建立的临时数据库连接与行构造工具。"""

    def setUp(self) -> None:
        # 临时目录的生命周期与用例绑定: 连接在 tearDown 关闭, 目录在 doCleanups
        # 阶段删除 (tearDown 先于 cleanup 执行), 因此不会遗留 -wal 文件句柄.
        self._tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmpdir.cleanup)
        self.tmpdir = Path(self._tmpdir.name)
        self._conns = []
        # 紧套图结果是 scene 模块内的全局缓存, 每个用例先清空, 保证互不干扰.
        scene.clear_cache()

    def tearDown(self) -> None:
        for conn in self._conns:
            conn.close()
        self._conns = []

    def make_conn(self, name: str = "photos.db"):
        """在临时目录建库, 建好表结构后返回连接。"""
        conn = db.connect(self.tmpdir / name)
        self._conns.append(conn)
        db.init_db(conn)
        return conn

    def insert_person(self, conn, cluster_id: int, name: str = "",
                      reviewed: int = 0, centroid=None) -> None:
        """写入一行 persons; centroid 传字节串或 None。"""
        conn.execute(
            "INSERT INTO persons (cluster_id, name, reviewed, centroid) "
            "VALUES (?,?,?,?)", (cluster_id, name, int(reviewed), centroid))

    def insert_photo(self, conn, photo_id: int, scene_vec=None) -> None:
        """写入一行合成照片; scene_vec 为 None 表示该照片没有场景向量。"""
        blob = None if scene_vec is None else np.asarray(
            scene_vec, dtype=np.float16).tobytes()
        conn.execute(
            "INSERT INTO photos (id, path, scene_emb) VALUES (?,?,?)",
            (photo_id, "synth/{}.jpg".format(photo_id), blob))

    def person_rows(self, conn) -> list:
        """按簇号升序读出 persons 的关键列, 便于整表比对。"""
        rows = conn.execute(
            "SELECT cluster_id, name, reviewed FROM persons "
            "ORDER BY cluster_id").fetchall()
        return [(int(r["cluster_id"]), str(r["name"]), int(r["reviewed"]))
                for r in rows]


@unittest.skipIf(cluster_faces is None, SKIP_CLUSTER)
class TestReclaimNames(_TempDbCase):
    """重聚类后的命名认领: 按质心余弦贪心一对一写回 name 与 reviewed。"""

    def _named_old(self, cluster_id: int, name: str, reviewed: int, vec):
        """构造 snapshot_named_persons 返回的四元组元素。"""
        return (cluster_id, name, int(reviewed), _blob(vec))

    def test_claims_name_for_similar_centroid(self):
        """新簇质心与旧簇质心余弦高于门槛时, name 与 reviewed 写回新簇。"""
        rng = np.random.default_rng(20240601)
        anchor = _axis(0)
        old_vec = _near(rng, anchor)
        new_vec = _near(rng, anchor)
        cosine = float(old_vec @ new_vec)
        self.assertGreaterEqual(
            cosine, cluster_faces.RECLAIM_SIM,
            msg="构造前提不成立: 旧新质心余弦应不低于认领门槛")

        conn = self.make_conn()
        self.insert_person(conn, 7, "", 0, _blob(new_vec))
        conn.commit()

        cluster_faces.reclaim_names(
            conn, [self._named_old(1, "张三", 1, old_vec)])

        rows = self.person_rows(conn)
        self.assertEqual(rows, [(7, "张三", 1)],
                         msg="新簇应取回旧命名与复核标记")

    def test_greedy_claim_is_one_to_one(self):
        """两个新簇都与同一旧簇高度相似时只认领一次。"""
        rng = np.random.default_rng(20240602)
        anchor = _axis(0)
        old_vec = _near(rng, anchor)
        new_a = _near(rng, anchor, scale=0.01)
        new_b = _near(rng, anchor, scale=0.02)
        for vec in (new_a, new_b):
            self.assertGreaterEqual(
                float(old_vec @ vec), cluster_faces.RECLAIM_SIM,
                msg="构造前提不成立: 两个新簇都应高于认领门槛")

        conn = self.make_conn()
        self.insert_person(conn, 11, "", 0, _blob(new_a))
        self.insert_person(conn, 12, "", 0, _blob(new_b))
        conn.commit()

        buf = _StringIO()
        with _stdout(buf):
            cluster_faces.reclaim_names(
                conn, [self._named_old(1, "李四", 1, old_vec)])
        out = buf.getvalue()

        rows = self.person_rows(conn)
        named = [row for row in rows if row[1]]
        self.assertEqual(len(named), 1,
                         msg="一个旧命名只能被一个新簇认领, 实际命名行数为 {}".format(
                             len(named)))
        self.assertEqual(named[0][1], "李四", msg="认领到的新簇应带上旧名字")
        self.assertIn("成功认领 1", out, msg="打印的认领计数应为 1")

    def test_repeated_claim_is_idempotent(self):
        """连续调用两次, 第二次结果与第一次相同且不报错。"""
        rng = np.random.default_rng(20240603)
        anchor = _axis(0)
        old_vec = _near(rng, anchor)
        new_vec = _near(rng, anchor)

        conn = self.make_conn()
        self.insert_person(conn, 3, "", 0, _blob(new_vec))
        conn.commit()
        old = [self._named_old(1, "王五", 1, old_vec)]

        buf_first = _StringIO()
        with _stdout(buf_first):
            cluster_faces.reclaim_names(conn, old)
        first_state = self.person_rows(conn)

        buf_second = _StringIO()
        with _stdout(buf_second):
            cluster_faces.reclaim_names(conn, old)
        second_state = self.person_rows(conn)

        self.assertEqual(second_state, first_state,
                         msg="第二次调用不应改变 persons 的命名与复核标记")
        self.assertIn("成功认领 1", buf_first.getvalue())
        self.assertIn("成功认领 1", buf_second.getvalue(),
                      msg="重复调用应得到同样的认领映射, 而不是累加")

    def test_empty_old_snapshot_reports_zero(self):
        """旧表没有有名簇时打印认领 0 且不抛异常。"""
        rng = np.random.default_rng(20240604)
        conn = self.make_conn()
        self.insert_person(conn, 5, "", 0, _blob(_near(rng, _axis(0))))
        conn.commit()

        buf = _StringIO()
        with _stdout(buf):
            cluster_faces.reclaim_names(conn, [])
        out = buf.getvalue()

        self.assertIn("认领 0", out, msg="无旧命名时应打印认领 0")
        self.assertEqual(self.person_rows(conn), [(5, "", 0)],
                         msg="没有可比旧簇时不应改动新表")

    def test_empty_new_table_does_not_raise(self):
        """新表为空时不抛异常。"""
        rng = np.random.default_rng(20240605)
        old = [self._named_old(1, "赵六", 0, _near(rng, _axis(0)))]

        conn = self.make_conn()          # persons 表此时为空
        buf = _StringIO()
        with _stdout(buf):
            cluster_faces.reclaim_names(conn, old)
        out = buf.getvalue()

        self.assertIn("认领 0", out, msg="无候选新簇时应打印认领 0")
        self.assertEqual(self.person_rows(conn), [],
                         msg="新表为空时不应凭空插入行")

    def test_wrong_length_centroid_counts_as_lost(self):
        """旧质心字节长度不符时该旧簇计为丢失, 且不参与相似度比较。"""
        rng = np.random.default_rng(20240606)
        anchor = _axis(0)
        other = _axis(200)
        good_old = _near(rng, anchor)
        new_vec = _near(rng, anchor)
        # 32 个 float32 恰为 128 字节, 只够 512 维质心的四分之一.
        bad_blob = np.zeros(32, dtype=np.float32).tobytes()
        self.assertEqual(len(bad_blob), 128, msg="构造前提不成立: 应恰为 128 字节")

        conn = self.make_conn()
        self.insert_person(conn, 21, "", 0, _blob(new_vec))
        self.insert_person(conn, 22, "", 0, _blob(_near(rng, other)))
        conn.commit()

        old = [(1, "甲", 1, _blob(good_old)), (2, "乙", 0, bad_blob)]
        buf = _StringIO()
        with _stdout(buf):
            cluster_faces.reclaim_names(conn, old)
        out = buf.getvalue()

        rows = self.person_rows(conn)
        names = [row[1] for row in rows]
        self.assertIn("甲", names, msg="维度正确的旧簇仍应被认领")
        self.assertNotIn("乙", names, msg="维度不符的旧簇不应被认领")
        self.assertEqual(len([n for n in names if n]), 1,
                         msg="只应有一个新簇获得命名")
        self.assertIn("丢失 1", out,
                      msg="维度不符的旧簇应被计为丢失: {}".format(out))

    def test_all_similarities_below_threshold_claim_nothing(self):
        """全部相似度低于门槛时认领 0, 各新簇 name 保持空字符串。"""
        rng = np.random.default_rng(20240607)
        old_vec = _near(rng, _axis(0))
        new_a = _near(rng, _axis(300))
        new_b = _near(rng, _axis(400))
        for vec in (new_a, new_b):
            self.assertLess(float(old_vec @ vec), cluster_faces.RECLAIM_SIM,
                            msg="构造前提不成立: 余弦应低于认领门槛")

        conn = self.make_conn()
        self.insert_person(conn, 31, "", 0, _blob(new_a))
        self.insert_person(conn, 32, "", 1, _blob(new_b))
        conn.commit()

        buf = _StringIO()
        with _stdout(buf):
            cluster_faces.reclaim_names(
                conn, [self._named_old(1, "钱七", 1, old_vec)])
        out = buf.getvalue()

        rows = self.person_rows(conn)
        self.assertEqual([row[1] for row in rows], ["", ""],
                         msg="低于门槛时新簇的 name 应保持空字符串")
        self.assertEqual([row[2] for row in rows], [0, 1],
                         msg="低于门槛时不应改动 reviewed")
        self.assertIn("认领 0", out, msg="应打印认领 0")


@unittest.skipIf(cluster_faces is None, SKIP_CLUSTER)
class TestSnapshotNamedPersons(_TempDbCase):
    """破坏性重建之前的命名快照: 只收录人工命名过的行。"""

    def test_only_named_rows_and_tuple_order(self):
        """快照只收录 name 非空的行, 四元组顺序为 cluster_id、name、
        reviewed、centroid_blob。"""
        rng = np.random.default_rng(20240611)
        centroid = _blob(_near(rng, _axis(0)))

        conn = self.make_conn()
        self.insert_person(conn, 1, "张三", 1, centroid)
        self.insert_person(conn, 2, "李四", 0, None)
        self.insert_person(conn, 3, "", 0, centroid)     # 未命名, 应排除
        self.insert_person(conn, 4, "   ", 1, centroid)  # 纯空白, 应排除
        conn.commit()

        snap = cluster_faces.snapshot_named_persons(conn)

        self.assertEqual(len(snap), 2, msg="只应有两条有名行入快照")
        for item in snap:
            self.assertEqual(len(item), 4, msg="快照元素应为四元组")
        by_cid = {item[0]: item for item in snap}
        self.assertEqual(set(by_cid), {1, 2}, msg="快照应只包含有名行")
        # 逐位核对四元组顺序, 不能把 centroid 与 name 的位置搞混.
        self.assertEqual(by_cid[1][:3], (1, "张三", 1),
                         msg="四元组前三项应为 cluster_id、name、reviewed")
        self.assertEqual(by_cid[1][3], centroid,
                         msg="四元组第四项应为 centroid 字节串")
        self.assertEqual(by_cid[2][:3], (2, "李四", 0),
                         msg="reviewed 应转成整数")
        self.assertIsNone(by_cid[2][3], msg="NULL 质心应保持 None")

    def test_named_row_with_null_centroid_is_kept(self):
        """centroid 为 NULL 的有名行仍进入快照, 只是没有可比质心。"""
        conn = self.make_conn()
        self.insert_person(conn, 9, "孙八", 1, None)
        conn.commit()

        snap = cluster_faces.snapshot_named_persons(conn)

        self.assertEqual(len(snap), 1, msg="缺质心的有名行不应被丢掉")
        self.assertEqual(snap[0][:3], (9, "孙八", 1),
                         msg="缺质心的有名行应保留命名与复核标记")
        self.assertIsNone(snap[0][3], msg="缺质心的行第四项应为 None")


@unittest.skipIf(cfg is None, SKIP_CONFIG)
@unittest.skipIf(cluster_faces is None, SKIP_CLUSTER)
class TestBackupBeforeRecluster(_TempDbCase):
    """重聚类前的整库备份: VACUUM INTO 产物与同名文件跳过。"""

    def setUp(self) -> None:
        super().setUp()
        # 备份写入 cfg.DATA_DIR, 这里把它临时改指向用例的临时目录. cluster_faces
        # 与测试拿到的是同一个 config 模块对象, 因此改写模块属性即可生效.
        self._real_data_dir = cfg.DATA_DIR
        cfg.DATA_DIR = self.tmpdir / "data"
        self.addCleanup(self._restore_data_dir)

    def _restore_data_dir(self) -> None:
        cfg.DATA_DIR = self._real_data_dir

    def test_backup_is_openable_and_keeps_row_counts(self):
        """备份产物是可打开的 SQLite 库, 且三张表行数与源库一致。"""
        conn = self.make_conn()
        conn.execute(
            "INSERT INTO photos (id, path, filename) "
            "VALUES (1, 'synth/a.jpg', 'a.jpg')")
        conn.execute(
            "INSERT INTO faces (id, photo_id, embedding, gender) "
            "VALUES (1, 1, ?, 'M')", (_blob(_axis(0)),))
        conn.execute(
            "INSERT INTO persons (cluster_id, name, face_count, centroid) "
            "VALUES (1, '张三', 1, ?)", (_blob(_axis(0)),))
        conn.commit()
        counts_before = db.table_counts(conn)

        out = cluster_faces.backup_before_recluster(conn)

        self.assertIsNotNone(out, msg="备份成功时应返回目标路径")
        self.assertTrue(out.exists(), msg="备份文件应落在磁盘上")
        self.assertEqual(out.parent, cfg.DATA_DIR,
                         msg="备份应写入 cfg.DATA_DIR")
        self.assertEqual(out.suffix, ".db", msg="备份文件后缀应为 .db")

        bak = sqlite3.connect(str(out))
        bak.row_factory = sqlite3.Row
        self.addCleanup(bak.close)
        tables = {r["name"] for r in bak.execute(
            "SELECT name FROM sqlite_master WHERE type='table'")}
        for table in ("photos", "faces", "persons"):
            self.assertIn(table, tables, msg="备份库应含 {} 表".format(table))
            got = int(bak.execute(
                "SELECT COUNT(*) FROM {}".format(table)).fetchone()[0])
            self.assertEqual(got, counts_before[table],
                             msg="{} 表行数应与源库一致".format(table))

    def test_existing_backup_file_is_not_overwritten(self):
        """同名备份已存在时跳过备份并返回 None, 不覆盖既有文件。

        时间戳固定用 monkeypatch 替换 cluster_faces 模块内的 datetime 实现,
        而不是依赖真实时钟在同一秒内连调两次; 后者与执行速度耦合, 跨秒即失效.
        """
        conn = self.make_conn()
        conn.execute(
            "INSERT INTO photos (id, path, filename) "
            "VALUES (1, 'synth/b.jpg', 'b.jpg')")
        conn.commit()

        pinned = datetime.datetime(2024, 1, 2, 3, 4, 5)

        class _FixedDatetime:
            """把 now() 钉在固定时刻, 使时间戳文件名可复现。"""

            @classmethod
            def now(cls):
                return pinned

        real_datetime = cluster_faces.datetime
        cluster_faces.datetime = _FixedDatetime
        self.addCleanup(setattr, cluster_faces, "datetime", real_datetime)

        occupied = cfg.DATA_DIR / "backup_recluster_20240102_030405.db"
        cfg.DATA_DIR.mkdir(parents=True, exist_ok=True)
        sentinel = b"sentinel: existing backup, must not be touched"
        occupied.write_bytes(sentinel)

        buf = _StringIO()
        with _stdout(buf):
            result = cluster_faces.backup_before_recluster(conn)

        self.assertIsNone(result, msg="同名文件已存在时应返回 None")
        self.assertEqual(occupied.read_bytes(), sentinel,
                         msg="既有同名文件不应被覆盖")
        self.assertIn("跳过", buf.getvalue(), msg="应提示已跳过备份")


@unittest.skipIf(cfg is None, SKIP_CONFIG)
class TestBuildTightSets(_TempDbCase):
    """紧套图: 场景向量余弦的连通分量与模块级缓存。"""

    def test_similar_pair_shares_set_and_outlier_is_separate(self):
        """前两张余弦高于 SET_SIM_TIGHT, 第三张与它们都低。"""
        rng = np.random.default_rng(20240701)
        anchor = _axis(0)
        other = _axis(300)
        v1 = _near(rng, anchor)
        v2 = _near(rng, anchor)
        v3 = _near(rng, other)
        self.assertGreaterEqual(float(v1 @ v2), cfg.SET_SIM_TIGHT,
                                msg="构造前提不成立: 前两张应高于紧套图门槛")
        self.assertLess(float(v1 @ v3), cfg.SET_SIM_TIGHT,
                        msg="构造前提不成立: 第三张应与前两张都低")

        conn = self.make_conn()
        for pid, vec in ((1, v1), (2, v2), (3, v3)):
            self.insert_photo(conn, pid, vec)
        conn.commit()

        mapping, count = scene.build_tight_sets(conn)

        self.assertEqual(set(mapping), {1, 2, 3})
        self.assertEqual(mapping[1], mapping[2],
                         msg="前两张应属同一套图, 实际 {}, {}".format(
                             mapping[1], mapping[2]))
        self.assertNotEqual(mapping[1], mapping[3],
                            msg="与二者都低的照片应单独成套图")
        self.assertEqual(count, len(set(mapping.values())),
                         msg="套图个数应与映射中不同序号的数目一致")

    def test_two_dissimilar_photos_form_two_sets(self):
        """仅两张照片且余弦低于门槛时, 各自单独成套图, 套图个数为 2。"""
        rng = np.random.default_rng(20240702)
        v1 = _near(rng, _axis(0))
        v2 = _near(rng, _axis(256))
        self.assertLess(float(v1 @ v2), cfg.SET_SIM_TIGHT,
                        msg="构造前提不成立: 两照片余弦应低于门槛")

        conn = self.make_conn()
        self.insert_photo(conn, 1, v1)
        self.insert_photo(conn, 2, v2)
        conn.commit()

        mapping, count = scene.build_tight_sets(conn)

        self.assertEqual(set(mapping), {1, 2})
        self.assertNotEqual(mapping[1], mapping[2],
                            msg="低相似的两张照片不应共享套图序号")
        self.assertEqual(count, 2, msg="两张互不相似的应各自成套图")

    def test_photos_without_scene_vector_are_excluded(self):
        """无场景向量的照片不出现在映射内。"""
        rng = np.random.default_rng(20240703)
        conn = self.make_conn()
        self.insert_photo(conn, 1, _near(rng, _axis(0)))
        self.insert_photo(conn, 2, None)
        conn.commit()

        mapping, count = scene.build_tight_sets(conn)

        self.assertEqual(set(mapping), {1}, msg="无场景向量的照片不应入映射")
        self.assertNotIn(2, mapping, msg="id 2 没有场景向量, 不应出现")
        self.assertEqual(count, 1, msg="只应有一个套图")

    def test_second_call_reuses_cached_result(self):
        """同一连接连续调用两次, 第二次直接复用缓存对象。"""
        rng = np.random.default_rng(20240704)
        conn = self.make_conn()
        for pid in (1, 2, 3):
            self.insert_photo(conn, pid, _near(rng, _axis(0)))
        conn.commit()

        first = scene.build_tight_sets(conn)
        second = scene.build_tight_sets(conn)

        self.assertIs(first, second, msg="第二次调用应命中缓存, 返回同一元组")
        self.assertIs(first[0], second[0],
                      msg="缓存命中时映射字典应是同一对象, 说明未重建")
        self.assertEqual(first[0], second[0], msg="缓存内容不应改变")

    def test_clear_cache_forces_rebuild(self):
        """clear_cache 之后再次调用会重建, 返回新的字典对象。"""
        rng = np.random.default_rng(20240705)
        conn = self.make_conn()
        for pid in (1, 2):
            self.insert_photo(conn, pid, _near(rng, _axis(0)))
        conn.commit()

        first = scene.build_tight_sets(conn)
        scene.clear_cache()
        rebuilt = scene.build_tight_sets(conn)

        self.assertIsNot(first, rebuilt, msg="清空缓存后应重新计算")
        self.assertIsNot(first[0], rebuilt[0],
                         msg="重建应产生新的映射字典对象")
        self.assertEqual(first[0], rebuilt[0], msg="重建结果内容应与之前一致")
        self.assertEqual(first[1], rebuilt[1], msg="套图个数应保持一致")


@unittest.skipIf(cfg is None, SKIP_CONFIG)
class TestSceneAttach(_TempDbCase):
    """套图证据吸附: 剔除噪声标签后的唯一簇证据规则。"""

    def build_case(self, photos):
        """按 (photo_id, scene_vec, [(label, emb), ...]) 构造库与 rows。

        返回 (conn, labels, rows); rows 的顺序就是 faces 的展开顺序, 与 labels
        一一对应。
        """
        conn = self.make_conn()
        labels = []
        rows = []
        for pid, scene_vec, faces in photos:
            self.insert_photo(conn, pid, scene_vec)
            for label, emb in faces:
                labels.append(int(label))
                rows.append({"photo_id": pid,
                             "embedding": _blob(emb),
                             "gender": "M"})
        conn.commit()
        return conn, np.array(labels, dtype=int), rows

    def assert_same_set(self, conn, photo_ids) -> None:
        """断言给定照片落在同一套图内, 以确认用例前提成立。"""
        mapping, _count = scene.build_tight_sets(conn)
        seqs = {mapping.get(pid) for pid in photo_ids}
        self.assertEqual(len(seqs), 1,
                         msg="构造前提不成立: {} 应属同一套图".format(
                             tuple(photo_ids)))
        self.assertNotIn(None, seqs, msg="构造前提不成立: 照片应有场景向量")

    def test_noise_face_attaches_to_unique_cluster(self):
        """关键回归: 套图内已有真实簇时, 高相似的噪声脸必须被吸附。

        修复前的实现把单脸噪声照片自身的 -1 也计入套图证据, 导致证据集大小
        不为 1, 吸附分支不可达; 本用例锁死修复后的行为。
        """
        rng = np.random.default_rng(20240801)
        anchor = _axis(0)
        scene_vec = _near(rng, anchor)
        member_a = _near(rng, anchor)
        member_b = _near(rng, anchor)
        noise = _near(rng, anchor, scale=0.02)
        self.assertGreaterEqual(float(noise @ member_a), cfg.FACE_FLOOR,
                                msg="构造前提不成立: 噪声脸与簇成员应高于人脸下限")

        conn, labels, rows = self.build_case([
            (101, scene_vec, [(1, member_a)]),
            (102, scene_vec, [(1, member_b)]),
            (103, scene_vec, [(-1, noise)]),
        ])
        self.assert_same_set(conn, (101, 102, 103))

        n = scene.scene_attach(conn, labels, rows)

        self.assertEqual(n, 1, msg="同套图唯一簇证据应吸附该噪声脸")
        self.assertEqual(int(labels[0]), 1, msg="已归簇的脸不应被改动")
        self.assertEqual(int(labels[1]), 1, msg="已归簇的脸不应被改动")
        self.assertEqual(int(labels[2]), 1, msg="该噪声脸标签应改为簇号")

    def test_low_face_similarity_blocks_attach(self):
        """同套图相似度低于 FACE_FLOOR 时不吸附, 返回 0, 标签保持 -1。"""
        rng = np.random.default_rng(20240802)
        anchor = _axis(0)
        other = _axis(120)
        scene_vec = _near(rng, anchor)
        member_a = _near(rng, anchor)
        member_b = _near(rng, anchor)
        noise = _near(rng, other)
        cosine = float(noise @ member_a)
        self.assertLess(cosine, cfg.FACE_FLOOR,
                        msg="构造前提不成立: 人脸相似度应低于下限")

        conn, labels, rows = self.build_case([
            (111, scene_vec, [(1, member_a)]),
            (112, scene_vec, [(1, member_b)]),
            (113, scene_vec, [(-1, noise)]),
        ])
        self.assert_same_set(conn, (111, 112, 113))

        n = scene.scene_attach(conn, labels, rows)

        self.assertEqual(n, 0, msg="人脸相似度低于下限时不应吸附")
        self.assertEqual(int(labels[2]), -1, msg="噪声标签应保持 -1")

    def test_pure_noise_set_returns_zero(self):
        """纯噪声套图返回 0, 且不产生把 -1 写回 -1 的计数。

        修复前的实现把 -1 当作套图证据, 会对纯噪声套图的候选脸走一遍写入并
        计数, 看起来"吸附成功"实际标签仍是 -1; 本用例锁死该空转行为不再出现。
        """
        rng = np.random.default_rng(20240803)
        anchor = _axis(0)
        scene_vec = _near(rng, anchor)
        noise_a = _near(rng, anchor)
        noise_b = _near(rng, anchor)
        self.assertGreaterEqual(float(noise_a @ noise_b), cfg.FACE_FLOOR,
                                msg="构造前提不成立: 两张噪声脸彼此应足够相似")

        conn, labels, rows = self.build_case([
            (121, scene_vec, [(-1, noise_a)]),
            (122, scene_vec, [(-1, noise_b)]),
        ])
        self.assert_same_set(conn, (121, 122))
        before = labels.tolist()

        n = scene.scene_attach(conn, labels, rows)

        self.assertEqual(n, 0, msg="纯噪声套图不应产生任何吸附计数")
        self.assertEqual(labels.tolist(), before, msg="标签不应被改写")
        self.assertEqual(set(labels.tolist()), {-1},
                         msg="两张脸都应是噪声")

    def test_multi_face_photo_is_not_evidence(self):
        """套图内唯一的多脸照片两张脸分属不同簇, 不构成单一证据。"""
        rng = np.random.default_rng(20240804)
        anchor = _axis(0)
        scene_vec = _near(rng, anchor)
        member_a = _near(rng, anchor)
        member_b = _near(rng, anchor)
        noise = _near(rng, anchor, scale=0.02)
        self.assertGreaterEqual(float(noise @ member_a), cfg.FACE_FLOOR,
                                msg="构造前提不成立: 人脸相似度应高于下限")

        conn, labels, rows = self.build_case([
            (131, scene_vec, [(1, member_a), (2, member_b)]),
            (132, scene_vec, [(-1, noise)]),
        ])
        self.assert_same_set(conn, (131, 132))

        n = scene.scene_attach(conn, labels, rows)

        self.assertEqual(n, 0, msg="多脸照片分属两簇时不构成证据, 不应吸附")
        self.assertEqual(int(labels[2]), -1, msg="噪声标签应保持 -1")

    def test_two_cluster_evidence_blocks_attach(self):
        """套图内有两个不同真实簇时证据集大小不为 1, 不吸附。"""
        rng = np.random.default_rng(20240805)
        anchor = _axis(0)
        scene_vec = _near(rng, anchor)
        member_a = _near(rng, anchor)
        member_b = _near(rng, _axis(200))
        noise = _near(rng, anchor, scale=0.02)
        self.assertGreaterEqual(float(noise @ member_a), cfg.FACE_FLOOR,
                                msg="构造前提不成立: 人脸相似度应高于下限")

        conn, labels, rows = self.build_case([
            (141, scene_vec, [(1, member_a)]),
            (142, scene_vec, [(2, member_b)]),
            (143, scene_vec, [(-1, noise)]),
        ])
        self.assert_same_set(conn, (141, 142, 143))

        n = scene.scene_attach(conn, labels, rows)

        self.assertEqual(n, 0, msg="证据集大小为 2 时不应吸附")
        self.assertEqual(int(labels[2]), -1, msg="噪声标签应保持 -1")

    def test_face_floor_guard_blocks_attach(self):
        """安全阀: 把 FACE_FLOOR 抬到人脸相似度之上后不再吸附。"""
        rng = np.random.default_rng(20240806)
        anchor = _axis(0)
        scene_vec = _near(rng, anchor)
        member_a = _near(rng, anchor)
        member_b = _near(rng, anchor)
        noise = _near(rng, anchor, scale=0.02)
        cosine = float(noise @ member_a)
        self.assertGreaterEqual(cosine, cfg.FACE_FLOOR,
                                msg="构造前提不成立: 原始下限下应可吸附")
        self.assertLess(cosine, 0.99,
                        msg="构造前提不成立: 相似度应低于抬高后的下限")

        real_floor = cfg.FACE_FLOOR
        cfg.FACE_FLOOR = 0.99
        self.addCleanup(setattr, cfg, "FACE_FLOOR", real_floor)

        conn, labels, rows = self.build_case([
            (151, scene_vec, [(1, member_a)]),
            (152, scene_vec, [(1, member_b)]),
            (153, scene_vec, [(-1, noise)]),
        ])

        n = scene.scene_attach(conn, labels, rows)

        self.assertEqual(n, 0, msg="人脸下限抬高后不应吸附")
        self.assertEqual(int(labels[2]), -1, msg="噪声标签应保持 -1")


@unittest.skipIf(cfg is None, SKIP_CONFIG)
@unittest.skipIf(cluster_faces is None, SKIP_CLUSTER)
class TestAttachNoiseBoundaries(unittest.TestCase):
    """噪声吸附的性别否证、零质心簇与关闭开关等边界。"""

    def _fixture(self, seed: int = 20240901, noise_scale: float = 0.005):
        """4 张同簇脸加 1 张待判定的噪声脸, 全部为 512 维归一化 float32。"""
        rng = np.random.default_rng(seed)
        anchor = _axis(0)
        members = [_near(rng, anchor) for _ in range(4)]
        noise = _near(rng, anchor, scale=noise_scale)
        embs = np.vstack(members + [noise]).astype(np.float32)
        labels = np.array([1, 1, 1, 1, -1], dtype=int)
        return embs, labels

    def test_gender_conflict_blocks_attach(self):
        """性别与目标簇多数性别不同时不得吸附, 即使相似度达标。"""
        embs, labels = self._fixture()
        self.assertGreaterEqual(
            float(embs[4] @ embs[0]), cfg.ATTACH_SIM,
            msg="构造前提不成立: 噪声脸与簇成员相似度应达标")
        self.assertGreater(cfg.ATTACH_SIM, 0.0, msg="构造前提不成立: 阈值应为正")

        n = cluster_faces.attach_noise(
            embs, labels, attach_sim=cfg.ATTACH_SIM,
            genders=["M", "M", "M", "M", "F"])

        self.assertEqual(n, 0, msg="性别否证成立时不应吸附")
        self.assertEqual(int(labels[4]), -1, msg="噪声标签应保持 -1")

    def test_none_genders_attach_by_similarity(self):
        """genders 传 None 时不做性别判定, 仅按相似度吸附。"""
        embs, labels = self._fixture()
        self.assertGreaterEqual(
            float(embs[4] @ embs[0]), cfg.ATTACH_SIM,
            msg="构造前提不成立: 噪声脸与簇成员相似度应达标")

        n = cluster_faces.attach_noise(embs, labels,
                                       attach_sim=cfg.ATTACH_SIM, genders=None)

        self.assertEqual(n, 1, msg="不传性别时相似度达标即应吸附")
        self.assertEqual(int(labels[4]), 1, msg="噪声脸应被写入目标簇号")

    def test_zero_centroid_cluster_never_attaches(self):
        """簇内向量互为相反数时均值接近零, 相似度恒为 0, 不会被吸附。"""
        anchor = _axis(0)
        embs = np.vstack([anchor, -anchor, anchor]).astype(np.float32)
        labels = np.array([1, 1, -1], dtype=int)
        self.assertGreater(cfg.ATTACH_SIM, 0.0,
                           msg="构造前提不成立: 吸附阈值应为正")
        frozen_mean = (embs[0] + embs[1]) / 2.0
        self.assertLess(float(np.linalg.norm(frozen_mean)), 1e-6,
                        msg="构造前提不成立: 该簇的均值应接近零向量")

        n = cluster_faces.attach_noise(embs, labels, attach_sim=cfg.ATTACH_SIM)

        self.assertEqual(n, 0, msg="零质心簇的相似度恒为 0, 不应吸附")
        self.assertEqual(int(labels[2]), -1, msg="噪声标签应保持 -1")

    def test_non_positive_attach_sim_disables_attach(self):
        """attach_sim 小于等于 0 时返回 0 且不修改 labels。"""
        for attach_sim in (0.0, -0.5):
            embs, labels = self._fixture()
            before = labels.tolist()

            n = cluster_faces.attach_noise(embs, labels, attach_sim)

            self.assertEqual(n, 0,
                             msg="attach_sim={} 时应关闭吸附".format(attach_sim))
            self.assertEqual(labels.tolist(), before,
                             msg="关闭吸附时 labels 不应被改动")


if __name__ == "__main__":
    unittest.main(verbosity=2)
