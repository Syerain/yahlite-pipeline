"""数据库层与阶段一入库路径的回归测试。

运行方式（在仓库根目录）：
    python -m unittest discover -s tests -v

覆盖范围：
    A. preprocess.process_one 的首次插入路径（ok 返回值、image_uid 算式、缩略图
       落盘位置、同内容重复处理的 skip 语义）；
    B. preprocess.process_one 的原地更新路径（行 id 保留、人工归属保留、
       scene_emb 归零、faces 级联清理、stage 与内容字段刷新、不产生重复行）；
    C. preprocess.mark_duplicates 的精确重复与 pHash 近重复判据（真汉明距离、
       像素面积裁决、并列取小 id、幂等性、删保留者后标记可回退）；
    D. db.init_db 的迁移幂等性与核心表结构、db.connect 的路径入参兼容性；
    E. preprocess.main() 在解码失败分支上的行为（保留行 id 与人工归属、保留人脸、
       不新增行、重新写入 error，以及从未入库路径新建 stage 为 0 的占位行）。

安全约定：
    全部数据现场构造。图片用 PIL 生成在临时目录，数据库用 db.init_db 建在临时
    路径。setUp 把 config.DATA_DIR、THUMBS_DIR、INPUT_DIR、LOGS_DIR 连同 DB_PATH
    改指向该用例独有的临时目录，并在 mkdtemp 的下一行就注册 cleanup 负责删除它
    与还原路径，因此 setUp 失败、断言失败或被跳过时都不会残留目录。本文件既不
    读取也不写入 data/ 与 input/ 下的任何真实文件。

    关于 preprocess.main()：只有 E 类会调用它，且调用前 INPUT_DIR 已被改指向一个
    只含目标伪图片的临时目录，DB_PATH、THUMBS_DIR、LOGS_DIR 同样在临时目录内，
    所以 main 内部的 create_dirs、connect、init_db、process_one 与 mark_duplicates
    全部落在临时路径上。face_extract、cluster_faces、scene_embed、webui 的主流程
    一律不调用。

依赖约定：
    只用标准库与 PIL、numpy。preprocess 依赖的 cv2 与 imagehash 若缺失，相关
    用例整体跳过（与 test_pure.py 的处理口径一致），db 层用例仍然执行。
"""
from __future__ import annotations

import contextlib
import io
import shutil
import sqlite3
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

# 项目模块之间是平铺 import（import config as cfg、import db），因此需要把 src 放进
# sys.path。这里按本文件自身位置相对定位：文件所在目录的上一级为仓库根，再拼 src，
# 不写死任何绝对路径。
_HERE = Path(__file__).resolve().parent
_SRC = _HERE.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import config as cfg                       # noqa: E402
import db                                 # noqa: E402

try:
    import preprocess                     # noqa: E402
    _PREPROCESS_ERR = None
except Exception as exc:                   # 缺少 cv2 或 imagehash 时整体跳过相关用例
    preprocess = None
    sys.modules.pop("preprocess", None)
    _PREPROCESS_ERR = "{}: {}".format(type(exc).__name__, exc)

SKIP_PREPROCESS = "preprocess 无法导入: {}".format(_PREPROCESS_ERR)

# photos 表的稳定列数（db.SCHEMA 的列加 init_db 的迁移列）。它是表结构的回归基线，
# 若未来增删列，此断言会明确报出差异，提示同步修订本用例。
# 28 = 原 34 列减去 6 个无写入者的死列（objects、tags、embedding、ocr_text、
# ocr_done、vlm_desc），它们已由 init_db 的迁移删除。
PHOTOS_COLUMN_COUNT = 28


def _hamming(a: int, b: int) -> int:
    """两个整数的真汉明距离，即二进制表示中相异位的个数。"""
    return bin(a ^ b).count("1")


def _popcount(value: int) -> int:
    """整数二进制表示中 1 的个数。"""
    return bin(value).count("1")


def _bit_mask(positions) -> int:
    """把若干位序号转成一个置位掩码，用于构造指定位差的 pHash。"""
    mask = 0
    for pos in positions:
        mask |= 1 << pos
    return mask


def _hex64(value: int) -> str:
    """把 64 位整数写成 16 位小写十六进制，即 photos.phash 的存储形式。"""
    return format(value, "016x")


class _TempWorkspaceTestCase(unittest.TestCase):
    """公共基类：每个用例一套独立临时目录，并把 config 的路径指向其中。

    改写 config 用保存后还原的方式，而不是 patch.object 上下文管理器，原因是改写
    需要覆盖整个用例生命周期，保存与还原两个动作也更容易逐项核对。

    清理一律通过 addCleanup 注册，不放在 tearDown 里：tearDown 只在 setUp 成功
    之后才会被调用，一旦 setUp 中途失败、用例被 skipTest 跳过或断言直接中断，
    写在 tearDown 里的删除语句就被整段跳过，目录会残留在系统临时目录中。注册在
    setUp 里的 cleanup 则由解释器保证在用例结束时执行（setUp 抛错时同样执行），
    因此顺序也更可控：后注册者先执行，连接关闭必然早于目录删除。
    """

    # LOGS_DIR 也一并改写：preprocess.main() 入口会调用 cfg.create_dirs()，它会创建
    # DATA_DIR、THUMBS_DIR、LOGS_DIR 与 INPUT_DIR 四个目录，任何一条落在真实仓库里
    # 都会留下副作用。
    _PATCHED = ("DATA_DIR", "THUMBS_DIR", "INPUT_DIR", "LOGS_DIR", "DB_PATH")

    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="yahlite_db_flow_"))
        # 紧跟 mkdtemp 的下一行注册：此后任何一步失败都不会把目录留在磁盘上。
        self.addCleanup(self._remove_root)

        self.data_dir = self.root / "data"
        self.thumbs_dir = self.data_dir / "thumbnails"
        self.input_dir = self.root / "input"
        self.logs_dir = self.root / "logs"
        for directory in (self.data_dir, self.thumbs_dir, self.input_dir, self.logs_dir):
            directory.mkdir(parents=True, exist_ok=True)

        self._originals = {name: getattr(cfg, name) for name in self._PATCHED}
        cfg.DATA_DIR = self.data_dir
        cfg.THUMBS_DIR = self.thumbs_dir
        cfg.INPUT_DIR = self.input_dir
        cfg.LOGS_DIR = self.logs_dir
        cfg.DB_PATH = self.data_dir / "photos.db"

        # 还原 config 与删除目录同为 cleanup，先注册目录删除、后注册路径还原，
        # 于是路径还原先执行、目录删除最后执行，互不依赖对方的中间状态。
        self.addCleanup(self._restore_config)

    # ------------------------------------------------------------------ 工具

    def _remove_root(self):
        """删除本用例的临时目录。

        cleanup 阶段已先关闭所有登记过的连接，这里仍重试几次：Windows 上杀毒软件
        或索引服务可能短暂持有刚关闭的文件句柄，单次 rmtree 会删掉一部分文件却
        留下目录，即上一次残留的来源。重试至目录消失或次数用尽为止。
        """
        for _ in range(5):
            shutil.rmtree(str(self.root), ignore_errors=True)
            if not self.root.exists():
                return
            time.sleep(0.05)

    def _restore_config(self):
        """把 config 的四条路径还原为 setUp 时保存的原值（可重复调用）。"""
        for name, value in self._originals.items():
            setattr(cfg, name, value)

    def track(self, conn):
        """登记连接，cleanup 阶段关闭；关闭动作晚注册先执行，早于目录删除。"""
        self.addCleanup(conn.close)
        return conn

    def open_db(self, filename="photos.db"):
        """在临时目录内建库并初始化 schema，返回已登记的连接。"""
        conn = self.track(db.connect(self.data_dir / filename))
        db.init_db(conn)
        return conn

    def write_png(self, name="photo.png", size=(240, 180), block=(20, 20, 60, 40)):
        """在临时输入目录生成一张结构化 PNG。

        图像内容为列方向与行方向各一条渐变，再叠一个白色矩形。结构化的内容使
        pHash 稳定可复现；矩形的位置与尺寸随参数变化，因此改图必然换掉文件
        哈希，可用于验证内容变更触发的更新路径。
        """
        width, height = size
        arr = np.empty((height, width, 3), dtype=np.uint8)
        arr[:, :, 0] = np.linspace(0, 255, width, dtype=np.uint8)[None, :]
        arr[:, :, 1] = np.linspace(0, 255, height, dtype=np.uint8)[:, None]
        arr[:, :, 2] = 128
        x0, y0, bw, bh = block
        arr[y0:min(y0 + bh, height), x0:min(x0 + bw, width)] = 255
        path = self.input_dir / name
        Image.fromarray(arr).save(str(path), "PNG")
        return path

    def add_photo_row(self, conn, tag, file_hash, phash, size):
        """直接写入一行 photos 记录，返回新行 id。

        mark_duplicates 用 width * height 比较像素面积，因此这里必须同时写入宽高；
        phash 直接存 16 位十六进制串，不经过 imagehash 生成，避免把 pHash 算法
        本身的实现细节带入判据测试。
        """
        width, height = size
        cur = conn.execute(
            "INSERT INTO photos(path, filename, ext, file_hash, width, height,"
            " phash, processed_stage) VALUES(?,?,?,?,?,?,?,?)",
            (str(self.root / "synthetic" / (tag + ".png")), tag + ".png", ".png",
             file_hash, width, height, phash, 1))
        conn.commit()
        return int(cur.lastrowid)

    @staticmethod
    def flags(conn):
        """返回 {行 id: (is_dup, dup_of)} 快照，便于整体比对标记结果。"""
        return {row["id"]: (row["is_dup"], row["dup_of"])
                for row in conn.execute("SELECT id, is_dup, dup_of FROM photos")}


@unittest.skipIf(preprocess is None, SKIP_PREPROCESS)
class TestProcessOneInsert(_TempWorkspaceTestCase):
    """A. process_one 的首次入库路径。"""

    def setUp(self):
        super().setUp()
        self.conn = self.open_db()
        self.path = self.write_png()

    def _rows(self):
        return self.conn.execute("SELECT * FROM photos ORDER BY id").fetchall()

    def _count(self):
        return self.conn.execute("SELECT COUNT(*) FROM photos").fetchone()[0]

    def test_first_process_returns_ok_and_sets_stage_one(self):
        """首次处理一张生成图返回 ok，并写入 processed_stage 为 1 的行。"""
        result = preprocess.process_one(self.conn, self.path)
        self.assertEqual(result, "ok", msg="首次处理应返回 ok，实际为 {!r}".format(result))

        rows = self._rows()
        self.assertEqual(len(rows), 1, msg="首次处理应恰好插入一行，实际 {} 行".format(len(rows)))
        self.assertEqual(rows[0]["path"], str(self.path), msg="记录的路径应与传入路径一致")
        self.assertEqual(rows[0]["processed_stage"], 1, msg="processed_stage 应为 1")

    def test_image_uid_is_content_addressed(self):
        """image_uid 非空、长度 25、以 i 开头，且等于 i 加 file_hash 前 24 个字符。"""
        preprocess.process_one(self.conn, self.path)
        row = self._rows()[0]
        uid = row["image_uid"]

        self.assertIsNotNone(uid, msg="首次插入即应写入 image_uid，不应留待 init_db 回填")
        self.assertEqual(len(row["file_hash"]), 64, msg="blake2b 十六进制摘要应为 64 个字符")
        self.assertEqual(len(uid), 25, msg="image_uid 长度应为 25，实际 {}".format(len(uid)))
        self.assertTrue(uid.startswith("i"),
                        msg="image_uid 应以字符 i 开头，实际 {!r}".format(uid[:1]))
        self.assertEqual(uid, "i" + row["file_hash"][:24],
                         msg="image_uid 应等于 i 加 file_hash 前 24 个字符")

    def test_image_uid_matches_init_db_backfill(self):
        """同一 file_hash 上，process_one 写入的 uid 与 init_db 回填的 uid 相同。"""
        preprocess.process_one(self.conn, self.path)
        row = self._rows()[0]
        file_hash = row["file_hash"]

        # 在另一个全新临时库上模拟旧库迁移：先插入 image_uid 为空的行，再让
        # init_db 的回填语句补齐，最后与 process_one 的结果比对。
        other = self.open_db("backfill.db")
        other.execute(
            "INSERT INTO photos(path, file_hash, image_uid, processed_stage)"
            " VALUES(?,?,NULL,1)", ("synthetic/backfill.png", file_hash))
        other.commit()
        db.init_db(other)

        backfilled = other.execute(
            "SELECT image_uid FROM photos WHERE file_hash=?", (file_hash,)).fetchone()
        self.assertIsNotNone(backfilled, msg="回填库中应能按 file_hash 找回该行")
        self.assertEqual(row["image_uid"], backfilled["image_uid"],
                         msg="插入路径与 init_db 回填路径必须给出同一个 image_uid")

    def test_thumbnail_written_under_temp_thumbs_dir(self):
        """缩略图确实生成在临时 THUMBS_DIR 下，且文件名取 file_hash 前缀。"""
        preprocess.process_one(self.conn, self.path)
        row = self._rows()[0]
        thumb = Path(row["thumb_path"])

        self.assertEqual(thumb.parent, self.thumbs_dir,
                         msg="缩略图父目录应为临时 THUMBS_DIR，实际 {}".format(thumb.parent))
        self.assertTrue(thumb.is_file(), msg="缩略图文件应已生成: {}".format(thumb))
        self.assertEqual(thumb.suffix.lower(), ".jpg", msg="缩略图应为 JPEG")
        self.assertEqual(thumb.name, row["file_hash"][:32] + ".jpg",
                         msg="缩略图文件名应为 file_hash 前 32 位加 .jpg")
        self.assertTrue(str(thumb).startswith(str(self.root)),
                        msg="缩略图必须落在本用例的临时目录内，实际 {}".format(thumb))

    def test_repeat_same_content_returns_skip_and_keeps_row_count(self):
        """同一路径同一内容重复处理返回 skip，且库中行数不变。"""
        first = preprocess.process_one(self.conn, self.path)
        self.conn.commit()
        self.assertEqual(first, "ok", msg="前置条件：首次处理应返回 ok")
        before = self._count()

        second = preprocess.process_one(self.conn, self.path)
        self.assertEqual(second, "skip", msg="内容未变时应跳过，实际为 {!r}".format(second))
        self.assertEqual(self._count(), before,
                         msg="跳过路径不应新增行，处理前 {} 行、处理后 {} 行".format(
                             before, self._count()))


@unittest.skipIf(preprocess is None, SKIP_PREPROCESS)
class TestProcessOneInPlaceUpdate(_TempWorkspaceTestCase):
    """B. 同一路径内容变化后的原地更新路径。

    每个用例都在 setUp 里先完成一次正常入库，再按需写入人工归属、场景向量与
    人脸行，最后改图触发更新，因此断言针对的始终是同一条 photos 行。
    """

    PERSON_ID = 7
    PERSON_SCORE = 0.75

    def setUp(self):
        super().setUp()
        self.conn = self.open_db()
        self.path = self.write_png()
        result = preprocess.process_one(self.conn, self.path)
        self.assertEqual(result, "ok", msg="前置条件：首次处理应返回 ok")
        self.conn.commit()
        self.first = self._rows()[0]

    # ------------------------------------------------------------------ 工具

    def _rows(self):
        return self.conn.execute("SELECT * FROM photos ORDER BY id").fetchall()

    def _count(self):
        return self.conn.execute("SELECT COUNT(*) FROM photos").fetchone()[0]

    def _face_count(self):
        return self.conn.execute(
            "SELECT COUNT(*) FROM faces WHERE photo_id=?", (self.first["id"],)).fetchone()[0]

    def _mark_stale(self):
        """写入人工归属、场景向量与人脸行，并把阶段推进到 2。

        这些字段代表流水线后续阶段的产物。更新路径既不能把它们一并清空
        （person_id 与 person_score），也不能把它们留住（scene_emb 与 faces）。
        """
        self.conn.execute(
            "UPDATE photos SET person_id=?, person_score=?, scene_emb=?, processed_stage=2"
            " WHERE id=?",
            (self.PERSON_ID, self.PERSON_SCORE, b"\x01\x02\x03\x04", self.first["id"]))
        self.conn.execute(
            "INSERT INTO faces(photo_id, bbox, det_score) VALUES(?,?,?)",
            (self.first["id"], "[]", 0.93))
        self.conn.commit()
        self.assertEqual(self._face_count(), 1, msg="前置条件：应已写入一行 faces")

    def _rewrite_and_process(self):
        """改写图片内容（尺寸与像素同时变化）后再次处理，返回处理结果。"""
        self.path = self.write_png(size=(320, 240), block=(100, 80, 90, 70))
        result = preprocess.process_one(self.conn, self.path)
        self.conn.commit()
        return result

    # ------------------------------------------------------------------ 用例

    def test_content_change_returns_ok_and_keeps_row_id(self):
        """内容变化后返回 ok，photos 行 id 保持不变，说明是更新而非删除重建。"""
        result = self._rewrite_and_process()

        self.assertEqual(result, "ok", msg="内容变化应返回 ok，实际为 {!r}".format(result))
        rows = self._rows()
        self.assertEqual(len(rows), 1, msg="更新路径不应产生新行，实际 {} 行".format(len(rows)))
        self.assertEqual(rows[0]["id"], self.first["id"],
                         msg="photos.id 应保持不变，原 {} 现 {}".format(
                             self.first["id"], rows[0]["id"]))

    def test_person_fields_survive_content_change(self):
        """更新后人工归属 person_id 与 person_score 原样保留。"""
        self._mark_stale()
        self._rewrite_and_process()

        row = self._rows()[0]
        self.assertEqual(row["person_id"], self.PERSON_ID, msg="person_id 应被保留")
        self.assertEqual(row["person_score"], self.PERSON_SCORE, msg="person_score 应被保留")

    def test_scene_emb_reset_to_null(self):
        """更新后 scene_emb 为 NULL，旧内容的场景向量不再可信。"""
        self._mark_stale()
        self._rewrite_and_process()

        row = self._rows()[0]
        self.assertIsNone(row["scene_emb"],
                          msg="scene_emb 应被清空，实际 {!r}".format(row["scene_emb"]))

    def test_faces_rows_removed_on_content_change(self):
        """更新后该照片的 faces 行被清空，旧人脸不应挂在新内容上。"""
        self._mark_stale()
        self._rewrite_and_process()

        self.assertEqual(self._face_count(), 0,
                         msg="内容变更后残留 {} 行 faces".format(self._face_count()))

    def test_stage_and_content_fields_refreshed(self):
        """更新后 processed_stage 回到 1，file_hash 与 image_uid 随内容刷新。"""
        self._mark_stale()
        old_hash = self.first["file_hash"]
        old_uid = self.first["image_uid"]
        self._rewrite_and_process()

        row = self._rows()[0]
        self.assertEqual(row["processed_stage"], 1, msg="processed_stage 应回到 1")
        self.assertNotEqual(row["file_hash"], old_hash, msg="file_hash 应随内容变化")
        self.assertNotEqual(row["image_uid"], old_uid, msg="image_uid 应随内容变化")
        self.assertEqual(row["image_uid"], "i" + row["file_hash"][:24],
                         msg="刷新后的 image_uid 仍应满足内容寻址算式")
        self.assertEqual((row["width"], row["height"]), (320, 240),
                         msg="宽高应刷新为新图的尺寸")

    def test_update_path_adds_no_extra_row(self):
        """两次处理合计只新增一行，同一路径不产生重复行。"""
        self._rewrite_and_process()

        self.assertEqual(self._count(), 1,
                         msg="两次处理合计应只有一行，实际 {} 行".format(self._count()))
        same_path = self.conn.execute(
            "SELECT COUNT(*) FROM photos WHERE path=?", (str(self.path),)).fetchone()[0]
        self.assertEqual(same_path, 1, msg="同一路径应只有一行记录，实际 {}".format(same_path))


@unittest.skipIf(preprocess is None, SKIP_PREPROCESS)
class TestMarkDuplicates(_TempWorkspaceTestCase):
    """C. mark_duplicates 的精确重复与 pHash 近重复判据。

    全部 pHash 都由一个 64 位整数按指定位序号翻转得到，因此位差是构造时给定的
    整数，不依赖 imagehash 的实际输出；面积通过写库的 width 与 height 控制。
    判据结论一律通过 is_dup 与 dup_of 间接断言，不调用任何内部算式。
    """

    BASE = 0xF0F0F0F0F0F0F0F0
    SIX_BITS = (1, 3, 9, 17, 33, 47)
    NINE_BITS = (0, 2, 8, 16, 32, 46, 55, 56, 63)

    def test_phash_threshold_uses_true_hamming_distance(self):
        """相对基准差 6 位与完全相同的行被标记，差 9 位的行不被标记。"""
        conn = self.open_db()
        six = self.BASE ^ _bit_mask(self.SIX_BITS)
        nine = self.BASE ^ _bit_mask(self.NINE_BITS)

        # 先核对构造本身：位差为 6、9、0，且 6 位行与 9 位行相距 15 位，
        # 保证 9 位行不会经由 6 位行被间接标记。
        self.assertEqual(_hamming(self.BASE, six), 6, msg="构造错误：应为 6 位差")
        self.assertEqual(_hamming(self.BASE, nine), 9, msg="构造错误：应为 9 位差")
        self.assertEqual(_hamming(six, nine), 15, msg="构造错误：两者应相距 15 位")

        id_base = self.add_photo_row(conn, "base", "hash-base", _hex64(self.BASE), (400, 300))
        id_six = self.add_photo_row(conn, "six", "hash-six", _hex64(six), (100, 100))
        id_nine = self.add_photo_row(conn, "nine", "hash-nine", _hex64(nine), (70, 70))
        id_same = self.add_photo_row(conn, "same", "hash-same", _hex64(self.BASE), (20, 20))

        marked = preprocess.mark_duplicates(conn)
        self.assertEqual(marked, 2, msg="应标记 2 行（6 位差与完全相同），实际 {}".format(marked))

        flags = self.flags(conn)
        self.assertEqual(flags[id_six], (1, id_base),
                         msg="6 位差应被标记且 dup_of 指向基准，实际 {}".format(flags[id_six]))
        self.assertEqual(flags[id_same], (1, id_base),
                         msg="完全相同应被标记且 dup_of 指向基准，实际 {}".format(flags[id_same]))
        self.assertEqual(flags[id_nine], (0, None),
                         msg="9 位差超过阈值 8，不应被标记，实际 {}".format(flags[id_nine]))
        self.assertEqual(flags[id_base], (0, None), msg="基准面积最大，应保留为未标记")

    def test_unequal_popcount_and_known_intersection_not_marked(self):
        """popcount 40 与 24、交集 10 的两行相距 44 位，均不应被标记。

        该构造专门针对等 popcount 假设：若判据误用 64 减点积（只数共同的 1 位），
        这两个 popcount 的取值组合会给出与真距离无关的结论。本用例只用是否被标记
        间接断言；末尾追加一个 1 位差的对照行，用来证明判据确实在工作，而不是
        因为整体失效才没有标记。
        """
        conn = self.open_db()
        shared = range(0, 10)
        only_a = range(10, 40)
        only_b = range(40, 54)
        a = _bit_mask(shared) | _bit_mask(only_a)
        b = _bit_mask(shared) | _bit_mask(only_b)

        # 构造核对：popcount 分别为 40 与 24，交集 10 位，真距离 44 位。
        self.assertEqual(_popcount(a), 40, msg="构造错误：A 的 popcount 应为 40")
        self.assertEqual(_popcount(b), 24, msg="构造错误：B 的 popcount 应为 24")
        self.assertEqual(_popcount(a & b), 10, msg="构造错误：交集应为 10 位")
        self.assertEqual(_hamming(a, b), 44, msg="构造错误：真距离应为 44 位")

        id_a = self.add_photo_row(conn, "pop40", "hash-pop40", _hex64(a), (300, 300))
        id_b = self.add_photo_row(conn, "pop24", "hash-pop24", _hex64(b), (300, 300))

        marked = preprocess.mark_duplicates(conn)
        self.assertEqual(marked, 0, msg="相距 44 位不应标记任何行，实际 {}".format(marked))
        flags = self.flags(conn)
        self.assertEqual(flags[id_a], (0, None), msg="popcount 40 的行不应被标记")
        self.assertEqual(flags[id_b], (0, None), msg="popcount 24 的行不应被标记")

        # 对照组：与 B 差 1 位且面积更小，应被标记为 B 的重复。
        neighbor = b ^ (1 << 60)
        self.assertEqual(_hamming(b, neighbor), 1, msg="构造错误：对照行应与 B 差 1 位")
        self.assertEqual(_hamming(a, neighbor), 45, msg="构造错误：对照行应与 A 相距 45 位")
        id_neighbor = self.add_photo_row(conn, "neighbor", "hash-near",
                                        _hex64(neighbor), (100, 100))

        marked = preprocess.mark_duplicates(conn)
        self.assertEqual(marked, 1, msg="对照行应被标记，实际标记 {} 行".format(marked))
        flags = self.flags(conn)
        self.assertEqual(flags[id_neighbor], (1, id_b),
                         msg="1 位差的对照行应被标记且 dup_of 指向 B，实际 {}".format(
                             flags[id_neighbor]))
        self.assertEqual(flags[id_a], (0, None), msg="加入对照行后 A 仍不应被标记")

    def test_exact_duplicate_keeps_largest_area_then_smallest_id(self):
        """同 file_hash 保留像素面积最大者，面积并列时保留 id 较小者。"""
        conn = self.open_db()
        same = "hash-identical"
        id_small = self.add_photo_row(conn, "small", same, _hex64(self.BASE), (100, 100))
        id_big = self.add_photo_row(conn, "big", same,
                                    _hex64(self.BASE ^ _bit_mask((5,))), (300, 300))
        id_tie = self.add_photo_row(conn, "tie", same,
                                    _hex64(self.BASE ^ _bit_mask((6,))), (300, 300))

        marked = preprocess.mark_duplicates(conn)
        self.assertEqual(marked, 2, msg="三行同哈希应标记 2 行，实际 {}".format(marked))

        flags = self.flags(conn)
        self.assertEqual(flags[id_big], (0, None),
                         msg="面积最大者应保留，但 id {} 未被保留".format(id_big))
        self.assertEqual(flags[id_tie], (1, id_big),
                         msg="面积并列时应保留 id 较小者 {}，实际 {}".format(
                             id_big, flags[id_tie]))
        self.assertEqual(flags[id_small], (1, id_big),
                         msg="面积最小者应被标记为 {} 的重复，实际 {}".format(
                             id_big, flags[id_small]))

    def test_repeated_run_reports_identical_marks(self):
        """连续执行两次，返回的标记数与 dup_of 映射完全一致（幂等）。"""
        conn = self.open_db()
        exact = "hash-exact"
        id_keep = self.add_photo_row(conn, "e1", exact, _hex64(self.BASE), (200, 200))
        id_exact_copy = self.add_photo_row(conn, "e2", exact, _hex64(self.BASE), (100, 100))
        id_near = self.add_photo_row(conn, "p1", "hash-p1",
                                     _hex64(self.BASE ^ _bit_mask((11, 12))), (50, 50))

        first_count = preprocess.mark_duplicates(conn)
        first_flags = self.flags(conn)
        second_count = preprocess.mark_duplicates(conn)
        second_flags = self.flags(conn)

        self.assertEqual(first_count, 2,
                         msg="应标记精确副本与近重复各一行，实际 {}".format(first_count))
        self.assertEqual(second_count, first_count,
                         msg="第二次标记数应等于第一次，{} 与 {}".format(
                             second_count, first_count))
        self.assertEqual(second_flags, first_flags,
                         msg="两次执行的 is_dup 与 dup_of 映射应完全一致")
        self.assertEqual(first_flags[id_exact_copy], (1, id_keep), msg="精确副本应指向保留者")
        self.assertEqual(first_flags[id_near], (1, id_keep), msg="近重复应指向保留者")

    def test_deleting_keeper_promotes_the_copy(self):
        """删掉保留者后再次执行，原被标记的副本重新成为保留者。"""
        conn = self.open_db()
        same = "hash-same"
        id_keeper = self.add_photo_row(conn, "keeper", same, _hex64(self.BASE), (300, 300))
        id_copy = self.add_photo_row(conn, "copy", same, _hex64(self.BASE), (100, 100))

        preprocess.mark_duplicates(conn)
        self.assertEqual(self.flags(conn)[id_copy], (1, id_keeper),
                         msg="前置条件：副本案应被标记并指向保留者")

        conn.execute("DELETE FROM photos WHERE id=?", (id_keeper,))
        conn.commit()

        marked = preprocess.mark_duplicates(conn)
        self.assertEqual(marked, 0,
                         msg="唯一剩余行不构成重复，应标记 0 行，实际 {}".format(marked))
        self.assertEqual(self.flags(conn)[id_copy], (0, None),
                         msg="保留者被删除后，原副本应回退为未标记状态")

    def test_exact_and_phash_duplicate_counted_once(self):
        """同 file_hash 且 phash 相同的两行只计一次重复，不被两遍扫描重复计数。"""
        conn = self.open_db()
        same = "hash-both"
        id_keep = self.add_photo_row(conn, "b1", same, _hex64(self.BASE), (200, 200))
        id_copy = self.add_photo_row(conn, "b2", same, _hex64(self.BASE), (100, 100))

        marked = preprocess.mark_duplicates(conn)
        self.assertEqual(marked, 1,
                         msg="同哈希同 phash 的副本应只计一次，实际计 {}".format(marked))
        self.assertEqual(self.flags(conn)[id_copy], (1, id_keep),
                         msg="副本应指向保留者 {}".format(id_keep))

    def test_no_candidates_returns_zero(self):
        """空表与单行表都不产生标记。"""
        conn = self.open_db()
        self.assertEqual(preprocess.mark_duplicates(conn), 0, msg="空表应返回 0")

        id_solo = self.add_photo_row(conn, "solo", "hash-solo", _hex64(self.BASE), (100, 100))
        self.assertEqual(preprocess.mark_duplicates(conn), 0, msg="单行表应返回 0")
        self.assertEqual(self.flags(conn)[id_solo], (0, None), msg="单行不应被标记")


class TestDbLayer(_TempWorkspaceTestCase):
    """D. db.init_db 的迁移幂等性与 db.connect 的路径入参。"""

    def test_init_db_twice_is_idempotent_and_schema_is_stable(self):
        """同一临时库连续两次 init_db 不报错，photos 列数稳定，persons 含 reviewed。"""
        conn = self.track(db.connect(self.data_dir / "photos.db"))

        db.init_db(conn)
        db.init_db(conn)

        photo_cols = [row["name"] for row in conn.execute("PRAGMA table_info(photos)")]
        self.assertEqual(len(photo_cols), PHOTOS_COLUMN_COUNT,
                         msg="photos 列数应为 {}，实际 {}".format(
                             PHOTOS_COLUMN_COUNT, len(photo_cols)))
        self.assertEqual(len(set(photo_cols)), len(photo_cols),
                         msg="重复调用 init_db 不应产生同名列")
        for column in ("image_uid", "scene_emb", "person_id", "person_score", "has_person"):
            self.assertIn(column, photo_cols, msg="迁移列 {} 应存在于 photos".format(column))

        person_cols = [row["name"] for row in conn.execute("PRAGMA table_info(persons)")]
        self.assertIn("reviewed", person_cols, msg="persons 应包含 reviewed 列")

        indexes = {row["name"] for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='index'")}
        self.assertIn("idx_photos_uid", indexes,
                      msg="init_db 应建立 image_uid 索引，现有索引 {}".format(sorted(indexes)))

    def test_connect_accepts_str_and_path(self):
        """connect 接受字符串与 Path 两种入参，均返回可用连接；无参时用 cfg.DB_PATH。"""
        path_form = self.data_dir / "path_form.db"
        conn_path = self.track(db.connect(path_form))
        conn_str = self.track(db.connect(str(self.data_dir / "str_form.db")))

        for label, conn in (("Path", conn_path), ("str", conn_str)):
            db.init_db(conn)
            self.assertEqual(conn.execute("SELECT 1").fetchone()[0], 1,
                             msg="{} 形式建立的连接应能执行查询".format(label))
            self.assertIs(conn.row_factory, sqlite3.Row,
                          msg="{} 形式建立的连接应把 row_factory 设为 sqlite3.Row".format(label))

        self.assertTrue(path_form.is_file(),
                        msg="connect 应真实创建数据库文件: {}".format(path_form))

        conn_default = self.track(db.connect())
        actual = Path(conn_default.execute("PRAGMA database_list").fetchone()[2])
        self.assertEqual(actual, cfg.DB_PATH,
                         msg="无参 connect 应使用已改指向临时目录的 cfg.DB_PATH，实际 {}".format(
                             actual))
        self.assertTrue(str(actual).startswith(str(self.root)),
                        msg="无参 connect 的库文件必须落在临时目录内，实际 {}".format(actual))


@unittest.skipIf(preprocess is None, SKIP_PREPROCESS)
class TestProcessOneFailurePath(_TempWorkspaceTestCase):
    """E. preprocess.main() 在解码失败分支上的行为。

    修复前该分支用 INSERT OR REPLACE：path 的唯一约束会让它在冲突时先删除整行再
    插入，于是该照片的 faces 随外键级联删除、person_id 与 quality_score 一并归零、
    id 也换成一个新值。改写成 UPSERT 之后，已存在的行只刷新 error 与 updated_at。
    本类用一张先成功入库、随后被改写成不可解码字节的图片来锁定这些差异。

    main() 会自行 connect 并 close，因此断言阶段一律另开连接读取。调用前
    INPUT_DIR 已被改指向只含目标文件的临时目录，避免遍历到无关图片。
    """

    PERSON_ID = 11
    PERSON_SCORE = 0.875
    QUALITY_SCORE = 9.75        # 明显区别于 process_one 算出的质量分，便于发现被归零

    def setUp(self):
        super().setUp()
        # 本类要求 main 与断言共用同一个临时库，因此先用默认文件名建好它。
        self.conn = self.open_db()
        self.assertEqual(cfg.DB_PATH, self.data_dir / "photos.db",
                         msg="前置条件：临时库路径应与 cfg.DB_PATH 一致")

    # ------------------------------------------------------------------ 工具

    def _ingest(self, name="broken.png"):
        """生成一张正常 PNG 并入库，返回 (路径, 入库行)。"""
        path = self.write_png(name=name)
        result = preprocess.process_one(self.conn, path)
        self.assertEqual(result, "ok",
                         msg="前置条件：首次入库应返回 ok，实际 {!r}".format(result))
        self.conn.commit()
        row = self.conn.execute(
            "SELECT * FROM photos WHERE path=?", (str(path),)).fetchone()
        self.assertIsNotNone(row, msg="前置条件：库中应存在该路径的行")
        return path, row

    def _set_manual_state(self, photo_id):
        """写入人工归属、非默认质量分与一行人脸。"""
        self.conn.execute(
            "UPDATE photos SET person_id=?, person_score=?, quality_score=? WHERE id=?",
            (self.PERSON_ID, self.PERSON_SCORE, self.QUALITY_SCORE, photo_id))
        self.conn.execute(
            "INSERT INTO faces(photo_id, bbox, det_score) VALUES(?,?,?)",
            (photo_id, "[]", 0.91))
        self.conn.commit()

    def _corrupt(self, path):
        """把图片内容改写成没有有效图像头的字节，扩展名保持不变。"""
        path.write_bytes(b"not an image" * 64)

    def _prepare_corrupt_existing(self):
        """正常入库、写入人工状态，再把同一个文件改写为不可解码字节。"""
        path, row = self._ingest()
        self._set_manual_state(row["id"])
        self._corrupt(path)
        return path, row

    def _run_main(self):
        """调用 preprocess.main() 并吞掉进度输出，返回退出码。"""
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            return preprocess.main()

    def _reopen(self):
        """另开一条连接用于断言（main 自己的连接已关闭）。"""
        return self.track(db.connect(cfg.DB_PATH))

    def _row(self, path):
        return self._reopen().execute(
            "SELECT * FROM photos WHERE path=?", (str(path),)).fetchone()

    def _rows(self):
        return self._reopen().execute("SELECT * FROM photos ORDER BY id").fetchall()

    def _face_count(self, photo_id):
        return self._reopen().execute(
            "SELECT COUNT(*) FROM faces WHERE photo_id=?", (photo_id,)).fetchone()[0]

    def _total(self):
        return self._reopen().execute("SELECT COUNT(*) FROM photos").fetchone()[0]

    # ------------------------------------------------------------------ 用例

    def test_main_returns_nonzero_and_keeps_row_identity(self):
        """解码失败时 main 返回非零，行 id、person_id、person_score 与 quality_score 均保留。"""
        path, row = self._prepare_corrupt_existing()

        rc = self._run_main()
        self.assertNotEqual(rc, 0, msg="存在解码失败时 main 应返回非零，实际 {}".format(rc))

        after = self._row(path)
        self.assertIsNotNone(after, msg="异常分支不应删除该行")
        self.assertEqual(after["id"], row["id"],
                         msg="异常分支不应重建行，id 应保持 {}，实际 {}".format(
                             row["id"], after["id"]))
        self.assertEqual(after["person_id"], self.PERSON_ID, msg="person_id 应保留")
        self.assertAlmostEqual(after["person_score"], self.PERSON_SCORE, places=6,
                               msg="person_score 应保留")
        self.assertAlmostEqual(
            after["quality_score"], self.QUALITY_SCORE, places=6,
            msg="quality_score 应保留，实际 {!r}".format(after["quality_score"]))

    def test_main_preserves_faces_and_row_count(self):
        """解码失败后该照片仍有人脸行，且 photos 总行数不变。"""
        path, row = self._prepare_corrupt_existing()
        self.assertEqual(self._face_count(row["id"]), 1,
                         msg="前置条件：应已写入一行 faces")
        before_total = self._total()

        self._run_main()

        self.assertEqual(self._face_count(row["id"]), 1,
                         msg="异常分支不得删除人脸，faces 应仍为 1 行")
        self.assertEqual(self._total(), before_total,
                         msg="异常分支不应增删 photos 行，处理前 {} 行、处理后 {} 行".format(
                             before_total, self._total()))

    def test_main_writes_error_message(self):
        """解码失败会把非空的异常文本写入 error 列。"""
        path, row = self._prepare_corrupt_existing()
        self.assertIsNone(row["error"], msg="前置条件：正常入库的 error 应为 NULL")

        self._run_main()

        after = self._row(path)
        error = after["error"]
        self.assertIsNotNone(error, msg="解码失败应把异常文本写入 error 列")
        self.assertIsInstance(error, str,
                              msg="error 应为文本，实际 {}".format(type(error).__name__))
        self.assertTrue(error.strip(),
                        msg="error 不应为空字符串或纯空白，实际 {!r}".format(error))

    def test_repeated_failure_updates_error_without_new_rows(self):
        """连续两次解码失败：行数不变，且第二次仍会真正写入 error。

        第二次调用前先把 error 手工清空。若冲突分支退化成 DO NOTHING，这一列会
        停在空串上，因此该断言能区分只在冲突时刷新 error 的实现与完全不动行的实现。
        """
        path, row = self._prepare_corrupt_existing()

        first = self._run_main()
        self.assertNotEqual(first, 0, msg="首次失败调用应返回非零")
        after_first = self._row(path)
        total_after_first = self._total()
        self.assertTrue(str(after_first["error"] or "").strip(),
                        msg="首次调用应写入 error，实际 {!r}".format(after_first["error"]))

        conn = self._reopen()
        conn.execute("UPDATE photos SET error='' WHERE id=?", (row["id"],))
        conn.commit()

        second = self._run_main()
        self.assertNotEqual(second, 0, msg="第二次失败调用也应返回非零")

        again = self._row(path)
        self.assertEqual(self._total(), total_after_first,
                         msg="第二次调用不应新增行，第一次后 {} 行、第二次后 {} 行".format(
                             total_after_first, self._total()))
        self.assertEqual(again["id"], row["id"], msg="第二次调用不应改变行 id")
        self.assertTrue(str(again["error"] or "").strip(),
                        msg="第二次调用应重新写入 error，不应停在手工清空的状态")

    def test_undecodable_new_path_inserts_placeholder_row(self):
        """从未入库的坏图会新建一行占位记录，processed_stage 为 0 且 error 非空。"""
        bad = self.input_dir / "fresh.png"
        bad.write_bytes(b"not an image" * 64)

        rc = self._run_main()
        self.assertNotEqual(rc, 0, msg="解码失败应使 main 返回非零，实际 {}".format(rc))

        rows = self._rows()
        self.assertEqual(len(rows), 1,
                         msg="从未入库的坏图应新建一行占位记录，实际 {} 行".format(len(rows)))
        row = rows[0]
        self.assertEqual(row["path"], str(bad), msg="占位行的路径应为该坏图")
        self.assertEqual(row["processed_stage"], 0,
                         msg="占位行 processed_stage 应为 0，实际 {}".format(
                             row["processed_stage"]))
        self.assertTrue(str(row["error"] or "").strip(),
                        msg="占位行应带 error 文本，实际 {!r}".format(row["error"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
