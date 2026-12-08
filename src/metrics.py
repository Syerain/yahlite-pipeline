"""阶段一补充层: L0 确定性像素统计。

本模块只用 numpy 与标准库完成全局色彩与曝光的数值统计, 不加载任何模型权重,
因此同一张图在任何机器上都会给出同一组数值, 可作为筛选条件与回归比对的稳定
依据。统计口径与取舍见 docs/roadmap.md 第三节: 一律从缩略图计算, 缩略图长边
512 对这类全局统计足够。

三个入口互相独立, 均可脱离数据库单独调用:
    compute_pixel_metrics(img)           纯图像统计
    looks_like_screenshot(name, w, h)    截图判定, 只依据文件名
    metrics_for(img, filename)           合并前两者并补上宽高, 直接给出可入库字典

本模块作为脚本运行时是历史照片的回填命令, 只处理 photo_metrics 中尚无行的
照片, 因此可重复执行。
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

# 统计前把图像缩到长边不超过此值。取 256 而非缩略图的 512: 全局统计对分辨率
# 不敏感, 256 已经把回填 3300 张的总耗时压到秒级, 又保住了直方图的桶密度。
MAX_STAT_SIDE = 256

# 灰度判定: 饱和度低于阈值的像素计入 gray_ratio, 占比达到上限即认为整图色彩
# 已经耗尽。阈值留出 0.10 的余量, 是为了让轻微偏色的扫描件与老照片仍能被认作
# 灰度。仅凭饱和度会误判严重过曝或欠曝的彩色照片: 此时各通道被压到同一个端点,
# 饱和度整体塌陷, 而色彩信息其实是被裁剪掉的, 不是原本就没有, 所以再叠加一条
# 裁剪比例的上限: 允许一定量的高光与暗部溢出, 超过上限则一律不判灰度。
GRAY_SAT_THRESHOLD = 0.10
GRAY_RATIO_THRESHOLD = 0.98
GRAY_CLIP_MAX = 0.30

# 裁剪的亮度端点, 取 0 至 255 区间的两端各留 8 个色阶: 低于下限或高于上限的
# 像素视为已落到编码区间之外, 即细节不可恢复。
CLIP_LOW = 8.0
CLIP_HIGH = 247.0

# 色相统计只取饱和度不低于此值的像素: 近中性像素的色相由舍入噪声决定,
# 参与平均会把色相均值拉向随机方向。
HUE_SAT_THRESHOLD = 0.15

# 主色集中度的直方图口径: 每通道保留 4 位, 共 16^3 个桶, 取像素占比最高的
# 前三个桶求和。
PALETTE_BITS = 4
PALETTE_BINS = 1 << PALETTE_BITS
PALETTE_TOP = 3

# 亮度权重, 即 ITU-R BT.601 的系数, 与 OpenCV 的 COLOR_RGB2GRAY 同源。
LUMA_WEIGHTS = (0.299, 0.587, 0.114)

# photo_metrics 的列顺序, 不含主键 photo_id 与 computed_at。
# 三个纯函数与写库语句共用这一份清单, 避免两处手写列名而错位。
METRIC_FIELDS = (
    "sat_mean", "sat_std", "val_mean", "val_std",
    "luma_mean", "luma_std", "exposure",
    "gray_ratio", "clipped_ratio", "is_grayscale",
    "hue_mean", "hue_spread",
    "warm_ratio", "color_temp",
    "palette_conc", "aspect", "is_screenshot",
)

# 文件名判定用的片段。统一小写, 且不含分隔符: 匹配前会先把文件名里的分隔符
# 去掉, 于是 "screen shot"、"screen_shot" 与 "Screenshot" 落在同一个片段上。
SCREENSHOT_NAME_TOKENS = (
    "screenshot",
    "screencap",
    "screencapture",
    "screengrab",
    "clipboard",
    "videoframe",
    "截图",
    "截屏",
    "屏幕快照",
    "屏幕截图",
)

# 匹配前从文件名中剔除的分隔符, 含全角空格。
SCREENSHOT_NAME_SEPARATORS = (" ", "_", "-", ".", "\u3000")

# 回填的提交粒度与进度打印粒度, 与 config.BATCH_COMMIT 的语义一致。
BACKFILL_COMMIT = 100
BACKFILL_PROGRESS_EVERY = 100
BACKFILL_MAX_REPORTED = 10


def _round4(value) -> float:
    """把统计量舍入到 4 位小数, 并统一返回 Python 的 float。

    numpy 标量直接 round 的结果仍是 numpy 标量, 写库与断言会因此出现类型差异,
    所以先经 float() 转换再舍入。
    """
    return round(float(value), 4)


def _clamp01(value) -> float:
    """把可能越界的比值夹到 0 至 1。"""
    return min(max(float(value), 0.0), 1.0)


def _downscale_for_stats(img: Image.Image) -> Image.Image:
    """把图像缩到长边不超过 MAX_STAT_SIDE, 用于固定统计耗时。

    缩放只在长边超过上限时发生, 且用 BOX 重采样: 它取每个目标像素覆盖区域的
    均值, 不像双三次那样在明暗交界处引入过冲, 因此亮度极值与饱和度分布不会被
    重采样算法本身改变。图像原本不超过上限时原样返回。
    """
    width, height = img.size
    longest = max(width, height)
    if longest <= MAX_STAT_SIDE:
        return img
    scale = MAX_STAT_SIDE / float(longest)
    size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
    return img.resize(size, Image.Resampling.BOX)


def _hsv_components(rgb: np.ndarray):
    """由 0 至 255 的 RGB 数组算出 (色相度数, 饱和度, 明度), 后两者在 0 至 1。

    口径与 OpenCV 的 COLOR_RGB2HSV 一致, 区别只在色相单位: OpenCV 的 H 通道取值
    0 至 180, 是度数的二分之一, 直接拿来做圆均值会让结果整体偏小一半, 所以这里
    直接按度数计算, 不经过 OpenCV 的通道。饱和度为 delta 除以最大值, 明度为
    最大值除以 255; 全黑像素的最大值为零, 饱和度按零处理。
    """
    r = rgb[..., 0].astype(np.float64)
    g = rgb[..., 1].astype(np.float64)
    b = rgb[..., 2].astype(np.float64)
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    delta = mx - mn

    val = mx / 255.0
    sat = np.zeros_like(mx)
    has_color = mx > 0.0
    sat[has_color] = delta[has_color] / mx[has_color]

    # 三支公式按最大通道分派, 分支之间用互斥掩码隔开, 避免某像素被写两次。
    hue = np.zeros_like(mx)
    chroma = delta > 0.0
    r_max = chroma & (mx == r)
    g_max = chroma & (mx == g) & ~r_max
    b_max = chroma & ~r_max & ~g_max
    hue[r_max] = (60.0 * ((g[r_max] - b[r_max]) / delta[r_max])) % 360.0
    hue[g_max] = 60.0 * ((b[g_max] - r[g_max]) / delta[g_max]) + 120.0
    hue[b_max] = 60.0 * ((r[b_max] - g[b_max]) / delta[b_max]) + 240.0
    return hue, sat, val


def compute_pixel_metrics(img: Image.Image) -> dict:
    """计算一张 RGB 图像的确定性像素统计, 返回可直接入库的字典。

    输入为 PIL 图像, 非 RGB 模式会先转换。全部浮点键保留 4 位小数, is_grayscale
    取 0 或 1。标准差按总体口径 (ddof=0) 计算, 因为这里的像素集合本身就是被
    统计的全体, 不存在抽样推断问题。

    宽高与 aspect 取自缩放前的原始尺寸: aspect 是图像自身的几何属性, 不应随
    统计分辨率的舍入而变化。
    """
    if not isinstance(img, Image.Image):
        raise TypeError("compute_pixel_metrics 需要 PIL.Image, 实际为 {}".format(
            type(img).__name__))
    if img.mode != "RGB":
        img = img.convert("RGB")
    width, height = img.size

    rgb = np.asarray(_downscale_for_stats(img), dtype=np.uint8)
    hue, sat, val = _hsv_components(rgb)

    r = rgb[..., 0].astype(np.float64)
    g = rgb[..., 1].astype(np.float64)
    b = rgb[..., 2].astype(np.float64)
    luma = LUMA_WEIGHTS[0] * r + LUMA_WEIGHTS[1] * g + LUMA_WEIGHTS[2] * b
    luma_mean = float(luma.mean())

    # 曝光健康度: 亮度均值离中灰 128 越远越差, 全黑与全白都趋近 0。
    exposure = _clamp01(1.0 - abs(luma_mean - 128.0) / 128.0)

    # 裁剪比例与灰度判定。仅看饱和度会误判两类照片: 严重过曝的彩色照片三通道
    # 一起撞到上限, 欠曝的撞到下限, 两端的颜色差被编码区间截断, 饱和度因此整体
    # 塌陷, 但色彩信息是被裁掉的而非原本不存在。所以灰度判定在饱和度条件之外再
    # 加一条裁剪比例上限: 正常照片允许少量高光与暗部溢出, 超过 GRAY_CLIP_MAX 则
    # 说明这张照片的明暗已经失控, 不再判为灰度。
    gray_ratio = float((sat < GRAY_SAT_THRESHOLD).mean())
    clipped_ratio = float(((luma < CLIP_LOW) | (luma > CLIP_HIGH)).mean())
    is_grayscale = 1 if (gray_ratio >= GRAY_RATIO_THRESHOLD
                         and clipped_ratio <= GRAY_CLIP_MAX) else 0

    # 色相用圆统计: 直接把角度算术平均会在 0 度与 360 度附近出错, 例如 350 度与
    # 10 度的均值应为 0 度而非 180 度。圆方差 V = 1 - R, R 为平均合向量长度,
    # 故其补值 R 就是色相集中度, 取值 0 至 1, 越接近 1 越集中。
    valid_hue = sat >= HUE_SAT_THRESHOLD
    if bool(valid_hue.any()):
        rad = np.deg2rad(hue[valid_hue])
        cos_mean = float(np.cos(rad).mean())
        sin_mean = float(np.sin(rad).mean())
        hue_mean = math.degrees(math.atan2(sin_mean, cos_mean)) % 360.0
        hue_spread = _clamp01(math.hypot(cos_mean, sin_mean))
    else:
        # 无有效像素 (整图近中性) 时两个色相量都没有定义, 置 0 表示不可用。
        hue_mean = 0.0
        hue_spread = 0.0

    # 暖色占比与色温代理。色温代理是归一化的红蓝差, 抵消整体亮度的影响,
    # 因此同一光照下的明暗两张照片给出接近的数值。
    warm_ratio = float((r > b).mean())
    r_mean = float(r.mean())
    b_mean = float(b.mean())
    rb_sum = r_mean + b_mean
    color_temp = (r_mean - b_mean) / rb_sum if rb_sum > 0.0 else 0.0

    # 主色集中度: 量化到 4 位每通道后取像素占比最高的三个桶。
    quant = (rgb >> (8 - PALETTE_BITS)).astype(np.int32)
    codes = (quant[..., 0] * PALETTE_BINS + quant[..., 1]) * PALETTE_BINS + quant[..., 2]
    counts = np.bincount(codes.ravel(), minlength=PALETTE_BINS ** 3)
    top = counts[np.argsort(counts)[-PALETTE_TOP:]].sum()
    palette_conc = float(top) / float(counts.sum())

    aspect = _round4(width / height) if height else 0.0

    return {
        "sat_mean": _round4(sat.mean()),
        "sat_std": _round4(sat.std()),
        "val_mean": _round4(val.mean()),
        "val_std": _round4(val.std()),
        "luma_mean": _round4(luma_mean),
        "luma_std": _round4(luma.std()),
        "exposure": _round4(exposure),
        "gray_ratio": _round4(gray_ratio),
        "clipped_ratio": _round4(clipped_ratio),
        "is_grayscale": int(is_grayscale),
        "hue_mean": _round4(hue_mean),
        "hue_spread": _round4(hue_spread),
        "warm_ratio": _round4(warm_ratio),
        "color_temp": _round4(color_temp),
        "palette_conc": _round4(palette_conc),
        "aspect": aspect,
    }


def looks_like_screenshot(filename, width, height) -> int:
    """依据文件名判定是否为截图, 返回 0 或 1。

    只保留文件名判据: 归一化后含 SCREENSHOT_NAME_TOKENS 中任一即判 1。原先的
    尺寸精确匹配已移除, 因为本库的照片多经转存或重编码, 尺寸已被改写,
    1080x1920 一类命中既分不出手机截图与缩放后的竖拍照片, 又有大量真截图尺寸
    不合表, 误判多于收益; 尺寸信息已由 aspect 列保留, 供后续规则演进时取用。

    width 与 height 不参与判定, 仍保留在签名里是为了接口稳定: 调用方无需因为
    判据调整而改代码, 将来若引入按尺寸加权的判据也能直接使用。
    """
    name = str(filename or "").lower()
    for sep in SCREENSHOT_NAME_SEPARATORS:
        name = name.replace(sep, "")
    return 1 if any(token in name for token in SCREENSHOT_NAME_TOKENS) else 0


def metrics_for(img: Image.Image, filename) -> dict:
    """合并像素统计与截图判定, 补上 width 与 height, 返回可直接入库的字典。

    键的集合等于 METRIC_FIELDS 加 width、height、is_screenshot, 与
    photo_metrics 的列名一一对应。
    """
    values = compute_pixel_metrics(img)
    width, height = img.size
    values["width"] = int(width)
    values["height"] = int(height)
    values["is_screenshot"] = looks_like_screenshot(filename, width, height)
    return values


def write_metrics(conn, photo_id, values: dict) -> None:
    """把一组统计量写入 photo_metrics, 主键为 photo_id。

    用 INSERT OR REPLACE: 同一照片重复处理时整行覆盖, computed_at 随之刷新为
    默认值, 不留下上一轮内容的残留列。本函数不自建事务, 由调用方决定提交粒度,
    因此在 process_one 的 SAVEPOINT 内调用时, 失败会随该事务一并回滚。
    """
    columns = ", ".join(METRIC_FIELDS)
    marks = ", ".join("?" * len(METRIC_FIELDS))
    conn.execute(
        "INSERT OR REPLACE INTO photo_metrics(photo_id, {}) VALUES(?, {})".format(
            columns, marks),
        (int(photo_id), *[values[name] for name in METRIC_FIELDS]))


def decode_for_metrics(path) -> Image.Image:
    """解码图片并按 EXIF 方向转正, 返回 RGB 图。

    与 preprocess.decode_pil 的三步完全一致, 这里单独实现是为了让回填命令只依赖
    PIL, 不必为了读图而加载 cv2 与 imagehash。
    """
    from PIL import ImageOps

    img = Image.open(str(path))
    img = ImageOps.exif_transpose(img)
    return img.convert("RGB")


def backfill(db_path=None, limit=None, dry_run=False) -> dict:
    """为 photo_metrics 中尚无行的照片补算统计量, 返回运行摘要。

    只处理没有指标行的照片, 已算过的跳过, 因此命令可重复执行。读图优先用
    thumb_path (缩略图长边 512, 与 preprocess 阶段写入的是同一份像素), 文件缺失
    或解码失败时改用原图 path; 两者都不可用则记为失败并继续, 不中断整体回填。

    dry_run 只计算不写库, 用于在正式回填前核对耗时与失败率。
    """
    import config as cfg
    import db as dbmod

    started = time.perf_counter()
    conn = dbmod.connect(db_path)
    try:
        dbmod.init_db(conn)
        total = conn.execute("SELECT COUNT(*) FROM photos").fetchone()[0]
        covered = conn.execute("SELECT COUNT(*) FROM photo_metrics").fetchone()[0]

        sql = (
            "SELECT p.id, p.filename, p.thumb_path, p.path FROM photos AS p "
            "WHERE NOT EXISTS (SELECT 1 FROM photo_metrics AS m "
            "                  WHERE m.photo_id = p.id) ORDER BY p.id")
        params: tuple = ()
        if limit is not None:
            sql += " LIMIT ?"
            params = (int(limit),)
        rows = conn.execute(sql, params).fetchall()

        print("backfill: 照片 {:,} 张, 已有指标 {:,} 张, 本次待补 {:,} 张{}".format(
            total, covered, len(rows), " (dry-run, 不写库)" if dry_run else ""))

        done = failed = 0
        failures = []
        for i, row in enumerate(rows, 1):
            source = None
            try:
                source = _pick_source(row)
                if source is None:
                    raise FileNotFoundError("thumb_path 与 path 均不可用")
                img = decode_for_metrics(source)
                values = metrics_for(img, row["filename"] or Path(str(source)).name)
                if not dry_run:
                    write_metrics(conn, row["id"], values)
                    if i % BACKFILL_COMMIT == 0:
                        conn.commit()
                done += 1
            except Exception as exc:
                failed += 1
                if len(failures) < BACKFILL_MAX_REPORTED:
                    failures.append((row["id"], str(source or row["path"] or "?"),
                                     "{}: {}".format(type(exc).__name__, exc)))
            if i % BACKFILL_PROGRESS_EVERY == 0:
                print("  ...{:,}/{:,} ok={:,} failed={:,}".format(i, len(rows), done, failed))

        if not dry_run:
            conn.commit()

        now_covered = conn.execute("SELECT COUNT(*) FROM photo_metrics").fetchone()[0]
        elapsed = time.perf_counter() - started
        rate = now_covered / total if total else 0.0
        print("done in {:.1f}s | computed={:,} failed={:,}".format(elapsed, done, failed))
        if dry_run:
            would = covered + done
            print("coverage (预计, 未写库): {:,}/{:,} = {:.2%}".format(
                would, total, would / total if total else 0.0))
        else:
            print("coverage: {:,}/{:,} = {:.2%}".format(now_covered, total, rate))
        if failures:
            print("读图失败 {:,} 张, 以下列出前 {} 张:".format(failed, len(failures)))
            for photo_id, source, message in failures:
                print("  id={:,} {}: {}".format(photo_id, source, message))

        return {
            "total": total, "covered_before": covered, "pending": len(rows),
            "computed": done, "failed": failed, "covered_after": now_covered,
            "coverage": rate, "elapsed_s": round(elapsed, 1), "dry_run": bool(dry_run),
        }
    finally:
        conn.close()


def _pick_source(row):
    """取该行可用的读图路径, 优先缩略图, 其次原图, 都不可用返回 None。"""
    for key in ("thumb_path", "path"):
        value = row[key]
        if value and Path(str(value)).is_file():
            return str(value)
    return None


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="为 photo_metrics 中尚无指标行的照片补算 L0 确定性像素统计。")
    parser.add_argument("--limit", type=int, default=None,
                        help="本次最多处理多少张, 缺省为全部待补照片")
    parser.add_argument("--dry-run", action="store_true",
                        help="只计算不写库, 用于核对耗时与失败率")
    parser.add_argument("--db", default=None,
                        help="数据库路径, 缺省为 config.DB_PATH; 验证时指向库副本")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = _parse_args(argv)
    limit = args.limit if args.limit is None or args.limit > 0 else None
    summary = backfill(db_path=args.db, limit=limit, dry_run=args.dry_run)
    return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
