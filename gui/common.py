# -*- coding: utf-8 -*-
"""通用工具、常量、缩略图加载、网格控件与图片查看器。"""

import os
import re
import shutil
import hashlib
from collections import OrderedDict

from PyQt6.QtWidgets import (
    QApplication, QListWidget, QListWidgetItem, QLabel, QVBoxLayout, QDialog,
    QScrollArea, QMessageBox, QGraphicsView, QGraphicsScene,
    QStyledItemDelegate, QStyle, QStyleOptionViewItem,
    QHBoxLayout, QPushButton, QMenu, QGraphicsRectItem,
    QGraphicsTextItem, QGraphicsItem, QInputDialog, QWidget,
)
from PyQt6.QtGui import (
    QPixmap, QIcon, QImage, QImageReader, QImageIOHandler, QPainter,
    QBrush, QColor, QDrag, QPen, QPalette, QKeySequence, QFont, QFontMetrics,
    QShortcut,
)
from PyQt6.QtCore import Qt, QThread, pyqtSignal, QSize, QMimeData, QPoint, QPointF, QRect, QRectF, QTimer, QEvent

from doris_dataset import ASPECT_LABELS
from .photo_buffer import viewer_buffer
IMG_EXTS = (".jpg", ".jpeg", ".png")
THUMB_SIZE = 256
# Dolphin 配对鳍格高度: 与格宽保持 18:10, 上下两鳍图无缝相叠不留缝
FIN_CELL_H = int(THUMB_SIZE * 10 / 18)
MIME_PATHS = "application/x-doris-paths"


BOX_COLORS = {"DL": QColor(0, 200, 0), "DR": QColor(255, 140, 0),
              "MISC": QColor(220, 0, 0), "ND": QColor(128, 128, 128)}

def _paint_boxes(p, target, boxes, orig_w, orig_h, brief=False):
    """把鳍框画进 painter 上的 target 矩形 (target 对应 orig_w x orig_h 的图像区域)。
    boxes: [(x0, y0, x1, y1, cls[, extra]), ...] 图像像素坐标;
    extra (如 FinID) 非空时追加在类别文字后。
    cls 以 '_' 开头时只用它取框颜色, 不叠加类别文字 (社会结构页用)。
    brief=True (缩略图) 时省略 extra 里的 p=/c= 数值, 只留 FinID/DolphinID。"""
    tx, ty = target.x(), target.y()
    sx = target.width() / orig_w
    sy = target.height() / orig_h
    pen_w = max(2, int(target.width()) // 300)
    f = p.font()
    f.setPixelSize(max(12, int(target.width()) // 40))
    f.setBold(True)
    p.setFont(f)
    placed = []  # 已放置文字的矩形, 避免多个标注互相重叠
    box_rects = [QRect(int(tx + b[0] * sx), int(ty + b[1] * sy),
                       int((b[2] - b[0]) * sx), int((b[3] - b[1]) * sy))
                 for b in boxes]
    for box, rect in zip(boxes, box_rects):
        cls = box[4]
        hide_cls = cls.startswith("_")  # '_' 前缀: 只用类别取颜色, 不叠加类别文字
        if hide_cls:
            cls = cls[1:]
        color = BOX_COLORS.get(cls, Qt.GlobalColor.yellow)
        p.setPen(QPen(color, pen_w))
        p.drawRect(rect)
        text = "" if hide_cls else cls
        if len(box) > 5 and box[5]:
            extra = str(box[5])
            if brief:  # 缩略图: 省略 p=/c= 数值
                extra = " ".join(t for t in extra.split()
                                 if not t.startswith(("p=", "c=")))
            if extra:
                text = "%s %s" % (text, extra) if text else extra
        if not text:
            continue
        fm = p.fontMetrics()
        tw = fm.horizontalAdvance(text)
        th = fm.height()
        # 候选位置 (文字包围盒 top-left): 只放框外, 左对齐优先 (框上方 -> 框下方),
        # 左对齐全部失败再试右对齐
        above = rect.top() - 2 - th
        below = rect.bottom() + 2
        xs = (rect.left() + 2, rect.right() - 2 - tw)  # 左对齐 -> 右对齐
        label_rect = None
        left_lim = int(tx) + 2
        right_lim = int(tx + target.width()) - 2
        top_lim = int(ty)
        bot_lim = int(ty + target.height())
        for cx0 in xs:
            cx = min(max(left_lim, cx0), max(left_lim, right_lim - tw))
            for cy in (above, below):
                r = QRect(cx, cy, tw, th)
                if r.top() < top_lim or r.bottom() > bot_lim:
                    continue  # 上下越界的位置不可用
                if any(r.intersects(b) for b in box_rects):
                    continue  # 不压任何鳍框
                if any(r.intersects(o) for o in placed):
                    continue  # 与已有标注重叠
                label_rect = r
                break
            if label_rect is not None:
                break
        if label_rect is None:
            # 全部冲突时退回框上/下方, 钳制到图像内且仍不压鳍框
            for cx0 in xs:
                cx = min(max(left_lim, cx0), max(left_lim, right_lim - tw))
                for cy0 in (above, below):
                    cy = min(max(top_lim, cy0), max(top_lim, bot_lim - th))
                    r = QRect(cx, cy, tw, th)
                    if (not any(r.intersects(b) for b in box_rects)
                            and not any(r.intersects(o) for o in placed)):
                        label_rect = r
                        break
                if label_rect is not None:
                    break
        if label_rect is None:
            # 框外无空位: 允许压鳍框 (框上方 -> 框下方 -> 自己框内顶部),
            # 仍避开已放置的标注
            for cx0 in xs:
                cx = min(max(left_lim, cx0), max(left_lim, right_lim - tw))
                for cy0 in (above, below, rect.top() + 2):
                    cy = min(max(top_lim, cy0), max(top_lim, bot_lim - th))
                    r = QRect(cx, cy, tw, th)
                    if not any(r.intersects(o) for o in placed):
                        label_rect = r
                        break
                if label_rect is not None:
                    break
        forced = False
        if label_rect is None:
            # 极端情况 (鳍框占满全图等): 压框压标注也画, 放自己框左上角,
            # 加半透明底色保证可读 —— 所有鳍框标注都必须显示
            cx = min(max(left_lim, rect.left() + 2),
                     max(left_lim, right_lim - tw))
            cy = min(max(top_lim, rect.top() + 2), max(top_lim, bot_lim - th))
            label_rect = QRect(cx, cy, tw, th)
            forced = True
        placed.append(label_rect)
        if forced:
            p.fillRect(label_rect, QColor(0, 0, 0, 140))
        p.drawText(label_rect.left(),
                   label_rect.top() + fm.ascent(), text)


def _paint_label(p, target, text):
    """在 target 矩形 (图像区域) 的左下角叠加半透明底文字标签 (shot_id 等)。"""
    f = p.font()
    f.setPixelSize(max(12, min(56, int(target.width()) // 14)))
    f.setBold(True)
    p.setFont(f)
    fm = p.fontMetrics()
    w, h = fm.horizontalAdvance(text) + 12, fm.height() + 6
    rect = QRect(int(target.x()) + 2,
                 int(target.y() + target.height()) - h - 2, w, h)
    p.fillRect(rect, QColor(0, 0, 0, 140))
    p.setPen(Qt.GlobalColor.white)
    p.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)


def make_top_bar():
    """统一的数据页顶栏: 固定 26px 高, 左右 4px 边距, 控件从左到右,
    末尾自行 addStretch(1)。返回 (bar_widget, hbox)。"""
    bar = QWidget()
    bar.setFixedHeight(26)  # 顶栏限高, 默认会被按钮撑得很高
    top = QHBoxLayout(bar)
    top.setContentsMargins(4, 0, 4, 0)
    return bar, top


def add_status_label(top):
    """顶栏灰色状态文字标签 (FinID 总数 / 海豚总数 / shot 信息等)。"""
    lbl = QLabel()
    lbl.setStyleSheet("color: #666666;")
    top.addWidget(lbl)
    return lbl

# ---------------------------------------------------------------------------
# 缩略图后台加载 (多线程分片 + 磁盘缓存)
# ---------------------------------------------------------------------------
class ThumbLoader(QThread):
    """加载干净缩略图 (不带框/标签); 框/标签由 delegate 在绘制时叠加。"""
    loaded = pyqtSignal(str, QImage, int, int)  # path, 图, 原图宽, 原图高

    def __init__(self, paths, cache_dir=None, thumb_size=THUMB_SIZE, dpr=1.0):
        super().__init__()
        self._paths = list(paths)
        self._cache_dir = cache_dir
        # 缩略图目标尺寸按设备像素比放大: HiDPI (如 200%) 下网格图标占
        # THUMB_SIZE×dpr 物理像素, 源图须等比例更大才能 1:1 显示不糊
        self._thumb_size = max(1, int(round(thumb_size * dpr)))
        self._stop = False

    def stop(self):
        self._stop = True

    @staticmethod
    def _is_fin_image(p):
        """路径是否在 FIN/ 目录下 (鳍图裁剪文件)。"""
        parts = re.split(r"[\\/]", os.path.normpath(p))
        return "FIN" in parts

    def _cache_path(self, p, w=None, h=None):
        key = hashlib.md5(p.encode()).hexdigest()[:10]
        if w is None:  # 查找已有缓存
            prefix = key + "_"
            try:
                for fn in os.listdir(self._cache_dir):
                    if fn.startswith(prefix):
                        m = re.match(r"[0-9a-f]+_(\d+)x(\d+)_", fn)
                        if m:
                            return os.path.join(self._cache_dir, fn), \
                                int(m.group(1)), int(m.group(2))
            except OSError:
                pass
            return None, None, None
        return os.path.join(self._cache_dir,
                            "%s_%dx%d_%s.jpg" % (key, w, h, os.path.basename(p))), w, h

    def _load_clean(self, p):
        """读干净缩略图(不带框/标签), 优先磁盘缓存。返回 (img, orig_w, orig_h)。
        FIN/ 下的鳍图裁剪文件不读写磁盘缓存, 直接在内存中处理。"""
        use_cache = self._cache_dir and not self._is_fin_image(p)
        if use_cache:
            cp, ow, oh = self._cache_path(p)
            try:
                if cp and os.path.getmtime(cp) >= os.path.getmtime(p):
                    img = QImage(cp)
                    # 缓存图太小 (如 256px 缩略图) 不满足大尺寸请求时重读原图
                    if not img.isNull() \
                            and max(img.width(), img.height()) \
                            >= self._thumb_size * 0.9:
                        return img, ow, oh
            except OSError:
                pass
        reader = QImageReader(p)
        trans = reader.transformation()
        stored_w, stored_h = reader.size().width(), reader.size().height()
        sz = QSize(reader.size())
        if trans & (QImageIOHandler.Transformation.TransformationRotate90 |
                    QImageIOHandler.Transformation.TransformationRotate270 |
                    QImageIOHandler.Transformation.TransformationFlipAndRotate90 |
                    QImageIOHandler.Transformation.TransformationMirrorAndRotate90):
            sz.transpose()
        if self._is_fin_image(p):
            # 鳍图裁剪: 只全分辨率解码, 不做 QImage.scaled 预缩 (其平滑滤波会丢
            # 高频细节); 由 delegate 直接从全分辨率 QImage 单次平滑绘制。
            img = reader.read()
            return img, stored_w, stored_h
        # 原图 (可能 8K+): 走 setScaledSize 快速 DCT 缩放解码;
        # setScaledSize 不保持宽高比, 需按原始尺寸(含 EXIF 旋转)手动算目标尺寸
        sz.scale(self._thumb_size, self._thumb_size, Qt.AspectRatioMode.KeepAspectRatio)
        reader.setScaledSize(sz)
        img = reader.read()
        if not img.isNull() and use_cache:
            try:
                os.makedirs(self._cache_dir, exist_ok=True)
                cp, _, _ = self._cache_path(p, stored_w, stored_h)
                img.save(cp, quality=85)
            except OSError:
                pass
        return img, stored_w, stored_h

    def run(self):
        for p in self._paths:
            if self._stop:
                break
            try:
                img, ow, oh = self._load_clean(p)
            except Exception:
                continue  # 单个文件失败不中断整个加载
            if img is None or img.isNull():
                continue
            self.loaded.emit(p, img, ow, oh)


class DolphinLoader(ThumbLoader):
    """海豚配对页加载器: 每个条目两张鳍图 (上 DL / 下 DR) 合成一张缩略图。
    每张鳍图先居中裁剪到鳍格宽高比再缩放填满, 拉伸变形由裁剪避免。
    self._paths 的元素为 (key, dl_fid, dr_fid, dl_path, dr_path, social_label);
    复用 _load_clean 的磁盘缓存。合成图只含两张鳍图, FinID/名称/社交标签
    由 ThumbOverlayDelegate 在绘制时叠加。"""

    loaded = pyqtSignal(str, QImage)  # 合成图无原图坐标, 不带原图尺寸

    def run(self):
        for key, dl_fid, dr_fid, dl, dr, social in self._paths:
            if self._stop:
                break
            try:
                img = self._compose(dl, dr)
            except Exception:
                continue  # 单只失败不中断整个加载
            if img is not None and not img.isNull():
                self.loaded.emit(key, img)

    @staticmethod
    def _crop_ratio(img, rw=18, rh=10):
        """居中裁剪 img 到 rw:rh 宽高比 (裁中间, 不旋转不拉伸)。"""
        w, h = img.width(), img.height()
        if w * rh > h * rw:  # 图比目标更宽: 裁宽度
            cw = h * rw // rh
            return img.copy((w - cw) // 2, 0, cw, h)
        ch = w * rh // rw  # 图比目标更高: 裁高度
        return img.copy(0, (h - ch) // 2, w, ch)

    _SOCIAL_COLORS = [
        QColor(255, 99, 71), QColor(30, 144, 255), QColor(255, 215, 0),
        QColor(50, 205, 50), QColor(255, 105, 180), QColor(0, 206, 209),
        QColor(255, 165, 0), QColor(148, 0, 211), QColor(0, 255, 127),
        QColor(255, 69, 0), QColor(100, 149, 237), QColor(220, 20, 60),
        QColor(0, 191, 255), QColor(255, 20, 147), QColor(124, 252, 0),
        QColor(255, 218, 185),
    ]

    @staticmethod
    def _social_color(label):
        """为每个 SocialStructure 标签生成稳定、可区分的颜色。"""
        if not label:
            return QColor(255, 255, 255)
        idx = int(hashlib.md5(label.encode("utf-8")).hexdigest(), 16)
        return DolphinLoader._SOCIAL_COLORS[idx % len(DolphinLoader._SOCIAL_COLORS)]

    def _compose(self, dl, dr):
        # 合成图尺寸跟随 dpr (self._thumb_size 已按 dpr 放大): HiDPI 下网格
        # 图标占 THUMB_SIZE×dpr 物理像素, 合成源图等比例放大才能 1:1 显示。
        # 鳍格保持 18:10 宽高比 (与 FIN_CELL_H 同一比例规则)
        w = self._thumb_size
        cell = int(w * 10 / 18)
        out = QImage(w, cell * 2, QImage.Format.Format_RGB32)
        out.fill(QColor(100, 100, 100))
        p = QPainter(out)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        for i, path in enumerate((dl, dr)):
            y0 = i * cell
            if path:
                img, _, _ = self._load_clean(path)
                if img is not None and not img.isNull():
                    # 居中裁到鳍格宽高比再精确填满, 上下两鳍无缝相叠
                    img = self._crop_ratio(img, w, cell)
                    t = img.scaled(w, cell, Qt.AspectRatioMode.IgnoreAspectRatio,
                                   Qt.TransformationMode.SmoothTransformation)
                    p.drawImage(0, y0, t)
        p.end()
        return out


def aspect_fit_rect(rect, w, h):
    """w×h 图像等比放进 rect 并居中的绘制矩形 (QRectF)。"""
    if w <= 0 or h <= 0 or rect.width() <= 0 or rect.height() <= 0:
        return QRectF(rect)
    s = min(rect.width() / w, rect.height() / h)
    tw, th = w * s, h * s
    return QRectF(rect.x() + (rect.width() - tw) / 2,
                  rect.y() + (rect.height() - th) / 2, tw, th)


def source_crop_rect(img, target_w, target_h):
    """img 中匹配 target_w/target_h 宽高比的居中源裁剪矩形 (不缩放、不拉伸)。"""
    w, h = img.width(), img.height()
    if w <= 0 or h <= 0 or target_w <= 0 or target_h <= 0:
        return QRectF()
    tr = target_w / target_h
    if w / h > tr:
        cw = h * tr
        return QRectF((w - cw) / 2.0, 0.0, cw, float(h))
    ch = w / tr
    return QRectF(0.0, (h - ch) / 2.0, float(w), ch)


def draw_cropped_image(painter, target_rect, img):
    """居中裁到目标宽高比并单次平滑绘制 img 到 target_rect (全分辨率源)。"""
    if img is None or img.isNull():
        return
    src = source_crop_rect(img, target_rect.width(), target_rect.height())
    if src.isNull():
        return
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
    painter.drawImage(target_rect, img, src)
    painter.restore()


def draw_pair_images(painter, icon_rect, dl_img, dr_img):
    """把 DL/DR 鳍图全分辨率源分别居中裁剪绘制进 icon_rect 的上下半格。"""
    half_h = icon_rect.height() / 2.0
    for i, img in enumerate((dl_img, dr_img)):
        dst = QRectF(icon_rect.x(), icon_rect.y() + i * half_h,
                     icon_rect.width(), half_h)
        draw_cropped_image(painter, dst, img)


def make_placeholder_icon(icon_size, dpr):
    """生成逻辑尺寸等于 icon_size 的透明占位 QIcon (像素尺寸为 icon_size×dpr)。"""
    dpr = max(dpr or 1.0, 0.01)
    pm = QPixmap(QSize(max(1, int(round(icon_size.width() * dpr))),
                       max(1, int(round(icon_size.height() * dpr)))))
    pm.fill(Qt.GlobalColor.transparent)
    pm.setDevicePixelRatio(dpr)
    return QIcon(pm)


def get_placeholder_icon(widget):
    """widget 共享的透明占位图标; iconSize 或 dpr 变化时自动重建。"""
    dpr = widget.devicePixelRatio() or 1.0
    key = (widget.iconSize(), round(dpr, 4))
    if getattr(widget, "_placeholder_key", None) != key:
        widget._placeholder_icon = make_placeholder_icon(widget.iconSize(), dpr)
        widget._placeholder_key = key
    return widget._placeholder_icon


class ThumbOverlayDelegate(QStyledItemDelegate):
    """文件名叠加在缩略图顶部(半透明底条), 而不是默认的图标下方。
    若控件在 _full_images 提供全分辨率 QImage (鳍图) 或在 _full_pairs 提供
    (DL, DR) 全分辨率图对 (海豚配对格), 直接单次平滑绘制, 不经 QIcon 二次缩放。"""

    BAR_COLOR = QColor(0, 0, 0, 140)

    def paint(self, painter, option, index):
        opt = QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)
        text = opt.text
        opt.text = ""  # 文本由我们叠加绘制 
        selected = bool(opt.state & QStyle.StateFlag.State_Selected)
        # 选中/焦点态由我们在图标上绘制; 交给默认样式会在空文本区留下一小截高亮条
        opt.state &= ~QStyle.StateFlag.State_Selected
        opt.state &= ~QStyle.StateFlag.State_HasFocus
        style = opt.widget.style() if opt.widget else QApplication.style()
        style.drawControl(QStyle.ControlElement.CE_ItemViewItem, opt, painter, opt.widget)
        icon_rect = style.subElementRect(
            QStyle.SubElement.SE_ItemViewItemDecoration, opt, opt.widget)
        if not icon_rect.isValid() or icon_rect.isNull():
            dsize = opt.decorationSize
            if not dsize.isValid() or dsize.isNull():
                dsize = opt.widget.iconSize() if hasattr(opt.widget, "iconSize") \
                    else QSize(opt.rect.width(), opt.rect.height())
            icon_rect = aspect_fit_rect(QRectF(opt.rect),
                                        dsize.width(), dsize.height()).toRect()
        data = index.data(Qt.ItemDataRole.UserRole)
        if isinstance(data, tuple) and hasattr(opt.widget, "_full_pairs"):
            # 海豚配对格: 灰底 + 全分辨率 DL/DR 单次绘制进上下半格
            pair = opt.widget._full_pairs.get(data[0])
            painter.save()
            painter.fillRect(icon_rect, QColor(100, 100, 100))
            painter.restore()
            if pair is not None:
                draw_pair_images(painter, icon_rect, pair[0], pair[1])
            self._finish_item_paint(painter, opt, index, icon_rect, text, selected)
            return
        full_images = getattr(opt.widget, "_full_images", None)
        full_img = full_images.get(data) if full_images else None
        image_target = None
        if full_img is not None and not full_img.isNull():
            image_target = aspect_fit_rect(QRectF(icon_rect),
                                           full_img.width(), full_img.height())
            painter.save()
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            painter.drawImage(image_target, full_img, QRectF(full_img.rect()))
            painter.restore()
        self._finish_item_paint(painter, opt, index, icon_rect, text, selected,
                                image_target)

    def _finish_item_paint(self, painter, opt, index, icon_rect, text, selected,
                           image_target=None):
        painter.save()
        if selected:  # 选中: 图标描边 + 轻微染色
            hl = opt.palette.color(QPalette.ColorRole.Highlight)
            painter.setPen(QPen(hl, 4))
            painter.drawRect(icon_rect.adjusted(1, 1, -2, -2))
            painter.fillRect(icon_rect, QColor(hl.red(), hl.green(),
                                               hl.blue(), 40))
        # BestInFin 标记: 红色内边框
        best_set = getattr(opt.widget, "_best_in_fin", None)
        if best_set and index.data(Qt.ItemDataRole.UserRole) in best_set:
            painter.setPen(QPen(QColor(255, 0, 0), 3))
            painter.drawRect(icon_rect.adjusted(3, 3, -3, -3))
        self._paint_overlays(painter, opt, index, icon_rect, image_target)
        if text:
            painter.setFont(opt.font)
            bar_h = opt.fontMetrics.height() + 6
            bar = QRect(icon_rect.left(), icon_rect.top(),
                        icon_rect.width(), min(bar_h, icon_rect.height()))
            painter.fillRect(bar, self.BAR_COLOR)
            painter.setPen(Qt.GlobalColor.white)
            elided = opt.fontMetrics.elidedText(text, Qt.TextElideMode.ElideMiddle,
                                                bar.width() - 8)
            painter.drawText(bar.adjusted(4, 0, -4, 0),
                             Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, elided)
        painter.restore()

    def _paint_overlays(self, painter, opt, index, icon_rect, image_target=None):
        """在图标上实时叠加鳍框/标签 (缩略图本身保持干净)。
        普通网格: 按 _orig_dims (或直接给定的 image_target) 映射进等比缩放后的图像区域;
        海豚页: 画名称/DL/DR FinID/彩色社交标签 (数据在条目和 _social)。"""
        grid = opt.widget
        if grid is None:
            return
        data = index.data(Qt.ItemDataRole.UserRole)
        if isinstance(data, tuple) and hasattr(grid, "_dolphin_data"):
            self._paint_dolphin(painter, icon_rect, grid, data)
        elif isinstance(data, str):
            dims = getattr(grid, "_orig_dims", {}).get(data)
            if image_target is not None:
                target = QRectF(image_target)
                ow, oh = dims if dims else (int(round(target.width())),
                                            int(round(target.height())))
            elif dims:
                ow, oh = dims
                target = aspect_fit_rect(QRectF(icon_rect), ow, oh)
            else:
                return
            boxes = getattr(grid, "_boxes", {}).get(data)
            if boxes:
                _paint_boxes(painter, target, boxes, ow, oh, brief=True)
            labels = getattr(grid, "_labels", {})
            label = labels.get(data) or labels.get(os.path.basename(data))
            if label:
                _paint_label(painter, target, label)

    @staticmethod
    def _paint_dolphin(painter, icon_rect, grid, data):
        """海豚格覆盖层: 编号居中叠在上下格之间, FinID 在每格左下角,
        SocialStructure 标签在左上角 (每个组自己的颜色)。"""
        name, dl_fid, dr_fid, _, _ = data
        cell = icon_rect.height() // 2
        x0, y0 = icon_rect.left(), icon_rect.top()
        f = painter.font()
        f.setBold(True)
        # DL/DR FinID: 每格左下角
        f.setPixelSize(14)
        painter.setFont(f)
        painter.setPen(Qt.GlobalColor.white)
        for i, fid in enumerate((dl_fid, dr_fid)):
            if fid is not None:
                painter.drawText(x0 + 6, y0 + i * cell + cell - 8, str(fid))
        # SocialStructure 标签: 左上角, 每个组用自己的颜色;
        # 标签过多时在格宽内换行, 超过行数上限时末行追加 "+K" (完整列表在 tooltip)
        social = getattr(grid, "_social", {}).get(name, "")
        if social:
            f.setPixelSize(13)
            painter.setFont(f)
            fm = painter.fontMetrics()
            parts = [s.strip() for s in social.split(",") if s.strip()]
            max_w = icon_rect.width() - 12  # 左右各留 6px 边距
            line_h = fm.height() + 2
            sep_w = fm.horizontalAdvance(", ")
            # 行数上限: 标签块不越过格中央的海豚编号
            f16 = QFont(f)
            f16.setPixelSize(16)
            max_lines = max(1, (cell - 18 - QFontMetrics(f16).height()) // line_h)
            # 先按格宽折行, 再截断到 max_lines 行, 统计被隐藏的标签数
            lines, widths = [[]], [0]
            for part in parts:
                w = fm.horizontalAdvance(part)
                if w > max_w:  # 单个标签超宽: 截断省略, 不溢出格
                    part = fm.elidedText(part, Qt.TextElideMode.ElideMiddle, max_w)
                    w = fm.horizontalAdvance(part)
                sep = sep_w if widths[-1] else 0
                if widths[-1] and widths[-1] + sep + w > max_w:
                    lines.append([part])
                    widths.append(w)
                else:
                    lines[-1].append(part)
                    widths[-1] += sep + w
            hidden = 0
            if len(lines) > max_lines:
                hidden = sum(len(line) for line in lines[max_lines:])
                lines = lines[:max_lines]
            for li, line in enumerate(lines):
                y = y0 + 18 + li * line_h
                x = x0 + 6
                for i, part in enumerate(line):
                    painter.setPen(DolphinLoader._social_color(part))
                    painter.drawText(x, y, part)
                    x += fm.horizontalAdvance(part)
                    if i < len(line) - 1:
                        painter.setPen(QColor(255, 255, 255))
                        painter.drawText(x, y, ", ")
                        x += sep_w
                if li == len(lines) - 1 and hidden:
                    painter.setPen(QColor(255, 255, 255))
                    painter.drawText(x + sep_w, y, "+%d" % hidden)
        # 海豚编号: 居中叠在上下背鳍之间
        f.setPixelSize(16)
        painter.setFont(f)
        fm = painter.fontMetrics()
        tw, th = fm.horizontalAdvance(name), fm.height()
        rect = QRect(x0 + (icon_rect.width() - tw) // 2 - 8,
                     y0 + cell - th // 2 - 2, tw + 16, th + 4)
        painter.setPen(Qt.GlobalColor.white)
        painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, name)


class ImageGrid(QListWidget):
    """缩略图网格;双击弹窗查看大图。"""

    middle_clicked = pyqtSignal(str)  # 中键点击图片 (携带文件路径)
    right_clicked = pyqtSignal(QPoint)  # 右键点击 (携带全局坐标, 供上下文菜单)
    exclude_requested = pyqtSignal(list)  # Delete/Backspace 键请求排除选中图片
    paths_dropped = pyqtSignal(list)  # 拖入图片路径 (set_accept_drops(True) 后生效)
    paths_dropped_on = pyqtSignal(list, str)  # 拖放到某张图上 (额外携带目标图路径)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setViewMode(QListWidget.ViewMode.IconMode)
        self.setResizeMode(QListWidget.ResizeMode.Adjust)
        self.setIconSize(QSize(THUMB_SIZE, int(0.67*THUMB_SIZE)))
        # 文件名叠加在图上(delegate 绘制), 单元格不再为文字预留高度
        self.setGridSize(QSize(THUMB_SIZE + 16, int(0.67*THUMB_SIZE + 16)))
        #self.setSpacing(8)
        self.setUniformItemSizes(True)
        # 滚轮按像素平滑滚动, 而不是整行跳动
        self.setVerticalScrollMode(QListWidget.ScrollMode.ScrollPerPixel)
        self.setHorizontalScrollMode(QListWidget.ScrollMode.ScrollPerPixel)
        self.verticalScrollBar().setSingleStep(24)
        self.horizontalScrollBar().setSingleStep(24)
        self.setMovement(QListWidget.Movement.Static)
        self.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)  # 多选
        self.setDragEnabled(True)                             # 可拖出
        self.setDragDropMode(QListWidget.DragDropMode.DragOnly)            # 不允许放回自身
        self.setItemDelegate(ThumbOverlayDelegate(self))
        self._loaders = []
        self._items = {}
        self._boxes = {}
        self._labels = {}
        self._loaded = set()    # 已加载缩略图的路径
        self._pending = set()   # 已派发给加载线程、尚未完成的路径
        self._full_images = OrderedDict()  # 鳍图 path -> 全分辨率 QImage (只缓存可视窗口)
        self._orig_dims = {}    # path -> (原图宽, 原图高), delegate 画框用
        self._cache_dir = None
        self._full_open_exclude = None
        self._full_open_best = None
        self._full_open_misc = None
        self._box_editor = None
        self._best_in_fin = set()
        # 懒加载: 滚动/缩放后延迟 120ms 只加载可视区域的缩略图
        self._lazy_timer = QTimer(self)
        self._lazy_timer.setSingleShot(True)
        self._lazy_timer.setInterval(120)
        self._lazy_timer.timeout.connect(self._load_visible)
        # valueChanged(int) 的参数会传给 QTimer.start(msec), 必须吞掉
        self.verticalScrollBar().valueChanged.connect(
            lambda *_: self._lazy_timer.start())
        self.horizontalScrollBar().valueChanged.connect(
            lambda *_: self._lazy_timer.start())
        self.itemDoubleClicked.connect(self._open_full)
        self._accept_drops = False  # 默认不接受拖入 (DragOnly)
        self._accept_self_drops = False  # 默认同网格内也不接受拖放 (防误触)

    def set_accept_drops(self, on):
        """允许/禁止从其它网格拖入图片路径 (自身拖出的不算)。"""
        self._accept_drops = on
        self.setDragDropMode(QListWidget.DragDropMode.DragDrop if on
                             else QListWidget.DragDropMode.DragOnly)

    def set_accept_self_drops(self, on):
        """允许/禁止在同网格内拖放到另一张图上 (Overview 模式合并用)。"""
        self._accept_self_drops = on

    def set_full_open_callbacks(self, exclude=None, best=None, misc=None):
        """设置大图查看窗口回调: 鳍裁剪图网格用 exclude/best,
        原图网格用 misc (MISC 标记)。"""
        self._full_open_exclude = exclude
        self._full_open_best = best
        self._full_open_misc = misc

    def set_box_editor(self, box_editor):
        """设置全图查看窗口的鳍框编辑回调。"""
        self._box_editor = box_editor

    def refresh_path(self, path):
        """强制重新加载指定路径的缩略图 (框坐标更新后调用)。"""
        self._loaded.discard(path)
        self._pending.discard(path)
        self._full_images.pop(path, None)
        item = self._items.get(path)
        if item is not None:
            if ThumbLoader._is_fin_image(path):
                item.setIcon(get_placeholder_icon(self))
            else:
                item.setIcon(QIcon())
        self._load_visible()

    def repaint_path(self, path):
        """框/标签数据变了但图像文件没变: 只重绘, 不重新解码。"""
        self.viewport().update()

    def _drop_ok(self, event):
        if not event.mimeData().hasFormat(MIME_PATHS):
            return False
        from_self = event.source() is self
        if from_self:
            return self._accept_self_drops
        return self._accept_drops

    def dragEnterEvent(self, event):
        if self._drop_ok(event):
            event.setDropAction(Qt.DropAction.MoveAction)
            event.accept()
        else:
            event.ignore()

    def dragMoveEvent(self, event):
        if self._drop_ok(event):
            event.setDropAction(Qt.DropAction.MoveAction)
            event.accept()
        else:
            event.ignore()

    def dropEvent(self, event):
        if not self._drop_ok(event):
            event.ignore()
            return
        paths = bytes(event.mimeData().data(MIME_PATHS)).decode("utf-8").splitlines()
        paths = [p for p in paths if p]
        if paths:
            self.paths_dropped.emit(paths)
            item = self.itemAt(event.position().toPoint())
            if item is not None:
                self.paths_dropped_on.emit(paths, item.data(Qt.ItemDataRole.UserRole))
            event.setDropAction(Qt.DropAction.MoveAction)
            event.accept()

    def mimeData(self, items):
        """拖拽时携带选中项的文件路径。"""
        md = QMimeData()
        md.setData(MIME_PATHS, "\n".join(
            it.data(Qt.ItemDataRole.UserRole) for it in items).encode("utf-8"))
        return md

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.MiddleButton:
            item = self.itemAt(event.position().toPoint())
            if item is not None:
                self.middle_clicked.emit(item.data(Qt.ItemDataRole.UserRole))
                event.accept()
                return
        super().mousePressEvent(event)

    def contextMenuEvent(self, event):
        """右键: 光标下的图未选中时先单独选中它, 再弹出菜单 (全局坐标)。"""
        item = self.itemAt(event.pos())
        if item is not None and not item.isSelected():
            self.clearSelection()
            item.setSelected(True)
        self.right_clicked.emit(event.globalPos())

    def keyPressEvent(self, event):
        """Delete/Backspace: 把选中的图片路径发出排除请求, 由上层处理。"""
        if event.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            items = self.selectedItems()
            if items:
                self.exclude_requested.emit(
                    [it.data(Qt.ItemDataRole.UserRole) for it in items])
                event.accept()
                return
        super().keyPressEvent(event)

    def startDrag(self, actions):
        """自定义拖拽图像: 第一张缩略图 + 数量角标, MoveAction 光标。"""
        items = self.selectedItems()
        if not items:
            return
        drag = QDrag(self)
        drag.setMimeData(self.mimeData(items))
        pm = self._drag_pixmap(items)
        drag.setPixmap(pm)
        drag.setHotSpot(QPoint(pm.width() // 2, pm.height() // 2))  # 光标位于图像中心
        drag.exec(Qt.DropAction.MoveAction)

    def _drag_pixmap(self, items):
        path = items[0].data(Qt.ItemDataRole.UserRole)
        full_img = self._full_images.get(path)
        if full_img is not None and not full_img.isNull():
            base = QPixmap.fromImage(full_img.scaled(
                96, 96, Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation))
        else:
            base = items[0].icon().pixmap(96, 96)
        if base.isNull():
            # 缩略图尚未加载时直接从文件读一张小的
            reader = QImageReader(items[0].data(Qt.ItemDataRole.UserRole))
            reader.setAutoTransform(True)
            sz = QSize(reader.size())
            sz.scale(96, 96, Qt.AspectRatioMode.KeepAspectRatio)  # setScaledSize 不保宽高比
            reader.setScaledSize(sz)
            img = reader.read()
            base = QPixmap.fromImage(img) if not img.isNull() else QPixmap()
        if base.isNull():
            base = QPixmap(96, 96)
            base.fill(Qt.GlobalColor.lightGray)
        n = len(items)
        if n == 1:
            return base
        # 右上角画数量角标
        pm = base.copy()
        p = QPainter(pm)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        badge = QRect(pm.width() - 34, 2, 32, 32)
        p.setBrush(QColor(30, 144, 255, 220))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawEllipse(badge)
        p.setPen(Qt.GlobalColor.white)
        f = p.font()
        f.setBold(True)
        f.setPixelSize(18)
        p.setFont(f)
        p.drawText(badge, Qt.AlignmentFlag.AlignCenter, str(n))
        p.end()
        return pm

    def show_images(self, paths, boxes=None, labels=None):
        paths = list(paths)  # 调用方可能传 pandas Series
        self._stop_loaders()
        self._boxes = boxes or {}
        self._labels = labels or {}
        self.clear()
        self._items = {}
        self._loaded = set()
        self._pending = set()
        self._full_images.clear()
        ph_icon = get_placeholder_icon(self)
        for p in paths:
            # 文件名由 delegate 叠加在缩略图顶部(过长时中间省略), 无需换行处理
            item = QListWidgetItem(os.path.basename(p))
            item.setData(Qt.ItemDataRole.UserRole, p)
            item.setToolTip(p)
            if ThumbLoader._is_fin_image(p):
                item.setIcon(ph_icon)
            # 必须在创建时给定尺寸, 否则视图按纯文字布局后图标加载不重排, 图像被裁
            item.setSizeHint(QSize(THUMB_SIZE + 16, THUMB_SIZE + 16))
            self.addItem(item)
            self._items[p] = item
        if not paths:
            return
        self._orig_dims = {}
        # 磁盘缓存目录: 图片公共路径下的 .doris_thumbs (跨 tab 共享)
        try:
            self._cache_dir = os.path.join(os.path.commonpath(paths),
                                           ".doris_thumbs")
        except ValueError:
            self._cache_dir = None
        # 懒加载: 不立即全量加载, 等布局完成后只加载可视区域
        QTimer.singleShot(0, self._load_visible)

    def _stop_loaders(self):
        for loader in self._loaders:
            try:
                loader.loaded.disconnect(self._set_thumb)
            except TypeError:
                pass
            loader.stop()
        for loader in self._loaders:
            loader.wait()
        self._loaders = []

    def _visible_paths(self):
        """当前可视区域(上下各预取一屏)内、尚未加载的图片路径。"""
        rect = self.viewport().rect()
        rect.adjust(0, -rect.height(), 0, rect.height())
        out = []
        for i in range(self.count()):
            item = self.item(i)
            if self.visualItemRect(item).intersects(rect):
                p = item.data(Qt.ItemDataRole.UserRole)
                if p not in self._loaded:
                    out.append(p)
        return out

    def _prefetch_keys(self):
        """当前可视区域(上下各预取一屏)覆盖的路径集合。"""
        rect = self.viewport().rect()
        rect.adjust(0, -rect.height(), 0, rect.height())
        keep = set()
        for i in range(self.count()):
            item = self.item(i)
            if self.visualItemRect(item).intersects(rect):
                keep.add(item.data(Qt.ItemDataRole.UserRole))
        return keep

    def _prune_full_images(self):
        """淘汰预取窗口外的全分辨率鳍图 (不可见的淘汰项滚回时由懒加载重新加载)。"""
        if not self._full_images:
            return
        keep = self._prefetch_keys()
        for p in list(self._full_images.keys()):
            if p in keep:
                self._full_images.move_to_end(p)
        ph_icon = get_placeholder_icon(self)
        for p in [p for p in self._full_images if p not in keep]:
            self._full_images.pop(p, None)
            self._loaded.discard(p)
            item = self._items.get(p)
            if item is not None:
                item.setIcon(ph_icon)

    def _load_visible(self):
        if not self.isVisible():
            return  # 未显示的 tab 不加载, showEvent 时再触发
        self._prune_full_images()
        need = set(self._visible_paths())
        if not need:
            return
        if need <= self._pending and any(l.isRunning() for l in self._loaders):
            return  # 当前加载队列已覆盖所有可见项
        # 可见集合变了: 停掉旧队列, 只加载现在可见的
        self._stop_loaders()
        self._pending = set()
        paths = [p for p in self._visible_paths()]
        if not paths:
            return
        self._pending = set(paths)
        # 多线程分片加载 (大 JPEG 解码是瓶颈, 并行数倍提速)
        n_workers = min(8, (os.cpu_count() or 4), len(paths))
        for k in range(n_workers):
            loader = ThumbLoader(paths[k::n_workers], cache_dir=self._cache_dir,
                                 dpr=self.devicePixelRatio())
            loader.loaded.connect(self._set_thumb)
            loader.finished.connect(
                lambda l=loader: self._on_loader_done(l))
            loader.start()
            self._loaders.append(loader)

    def _on_loader_done(self, loader):
        if loader not in self._loaders:
            return  # 已被替换的旧加载器, 忽略
        for p in loader._paths:
            self._pending.discard(p)  # 含加载失败的, 下次滚动可重试

    def showEvent(self, event):
        super().showEvent(event)
        self._lazy_timer.start(0)  # tab 切到前台时补载可视区域

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._lazy_timer.start()

    def _set_thumb(self, path, img, ow, oh):
        self._pending.discard(path)
        self._loaded.add(path)
        item = self._items.get(path)
        if ThumbLoader._is_fin_image(path):
            self._full_images[path] = img
            self._full_images.move_to_end(path)
            self._orig_dims[path] = (img.width(), img.height())
            if item is not None:
                item.setIcon(get_placeholder_icon(self))
        else:
            self._orig_dims[path] = (ow, oh)
            if item is not None:
                item.setIcon(QIcon(QPixmap.fromImage(img)))

    def _open_full(self, item):
        paths = [self.item(i).data(Qt.ItemDataRole.UserRole) for i in range(self.count())]
        index = self.row(item)
        if paths and ThumbLoader._is_fin_image(paths[index]):
            # 鳍裁剪图: 标签 + 排除/标记最佳
            open_image_viewer(open_fin_viewer(
                paths, index, self, labels=self._labels,
                on_exclude=self._full_open_exclude,
                on_best=self._full_open_best,
                labels_provider=lambda: self._labels))
        else:
            # 原始照片: 鳍框/标签 + 框编辑/添加鳍/MISC
            open_image_viewer(open_orig_viewer(
                paths, index, self, boxes=self._boxes,
                labels=self._labels,
                box_editor=self._box_editor,
                on_misc=self._full_open_misc,
                boxes_provider=lambda: self._boxes,
                labels_provider=lambda: self._labels))
class _HandleItem(QGraphicsRectItem):
    """ResizableBoxItem 的 8 个拖拽把手 (角 + 边中点)。"""

    HSIZE = 6

    def __init__(self, role, parent):
        super().__init__(parent)
        self.role = role
        self.setAcceptHoverEvents(True)
        self.setCursor(self._cursor_for(role))
        self.setBrush(QColor(255, 255, 255))
        self.setPen(QPen(QColor(0, 0, 0), 1))
        self.setRect(-self.HSIZE, -self.HSIZE,
                     self.HSIZE * 2, self.HSIZE * 2)

    def _cursor_for(self, role):
        if role in ("tl", "br"):
            return Qt.CursorShape.SizeFDiagCursor
        if role in ("tr", "bl"):
            return Qt.CursorShape.SizeBDiagCursor
        if role in ("t", "b"):
            return Qt.CursorShape.SizeVerCursor
        return Qt.CursorShape.SizeHorCursor

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            parent = self.parentItem()
            if isinstance(parent, ResizableBoxItem):
                parent._start_handle_drag(self.role, event.scenePos())
            event.accept()
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        parent = self.parentItem()
        if isinstance(parent, ResizableBoxItem):
            parent._do_handle_drag(self.role, event.scenePos())
        event.accept()

    def mouseReleaseEvent(self, event):
        parent = self.parentItem()
        if isinstance(parent, ResizableBoxItem):
            parent._end_drag()
        event.accept()


class ResizableBoxItem(QGraphicsRectItem):
    """可拖拽移动/缩放的鳍框项, 带 8 个把手和类别标签。"""

    MIN_SIZE = 10

    def __init__(self, box, image_w, image_h, parent=None):
        super().__init__(parent)
        x0, y0, x1, y1, cls, extra = box[:6]
        self._box = box
        self._box = box
        self._image_w = image_w
        self._image_h = image_h
        self._cls = cls.lstrip("_") if isinstance(cls, str) else cls
        self._extra = extra
        self.setRect(QRectF(float(x0), float(y0),
                            max(1, float(x1) - float(x0)),
                            max(1, float(y1) - float(y0))))
        color = BOX_COLORS.get(self._cls, Qt.GlobalColor.yellow)
        self.setPen(QPen(color, max(2, min(image_w, image_h) // 400)))
        self.setAcceptHoverEvents(True)
        self._handles = {}
        for role in ("tl", "t", "tr", "r", "br", "b", "bl", "l"):
            self._handles[role] = _HandleItem(role, self)
        self._label = QGraphicsTextItem(self)
        self._label.setDefaultTextColor(color)
        font = self._label.font()
        font.setPixelSize(max(12, min(image_w, image_h) // 40))
        font.setBold(True)
        self._label.setFont(font)
        self._label.setPlainText(self._label_text())
        self._update_handles()
        self._update_label()
        self._handle_drag_role = None
        self._body_drag = False
        self._drag_start_mouse = None
        self._drag_start_rect = None

    def _label_text(self):
        text = self._cls if self._cls else ""
        if self._extra:
            text = "%s %s" % (text, self._extra) if text else self._extra
        return text

    def _update_handles(self):
        r = self.rect()
        self._handles["tl"].setPos(r.left(), r.top())
        self._handles["t"].setPos(r.left() + r.width() / 2, r.top())
        self._handles["tr"].setPos(r.right(), r.top())
        self._handles["r"].setPos(r.right(), r.top() + r.height() / 2)
        self._handles["br"].setPos(r.right(), r.bottom())
        self._handles["b"].setPos(r.left() + r.width() / 2, r.bottom())
        self._handles["bl"].setPos(r.left(), r.bottom())
        self._handles["l"].setPos(r.left(), r.top() + r.height() / 2)

    def _update_label(self):
        r = self.rect()
        h = self._label.boundingRect().height()
        self._label.setPos(r.left(), max(0, r.top() - h - 2))

    def _clamp(self, x, y):
        return (max(0, min(self._image_w, x)),
                max(0, min(self._image_h, y)))

    def _start_handle_drag(self, role, pos):
        self._handle_drag_role = role
        self._drag_start_rect = self.rect()
        self._do_handle_drag(role, pos)

    def _do_handle_drag(self, role, pos):
        x, y = self._clamp(pos.x(), pos.y())
        r = self._drag_start_rect
        left, top, right, bottom = r.left(), r.top(), r.right(), r.bottom()
        if "l" in role:
            left = min(x, right - self.MIN_SIZE)
        if "r" in role:
            right = max(x, left + self.MIN_SIZE)
        if "t" in role:
            top = min(y, bottom - self.MIN_SIZE)
        if "b" in role:
            bottom = max(y, top + self.MIN_SIZE)
        new_rect = QRectF(left, top, right - left, bottom - top)
        self.setRect(new_rect)
        self._update_handles()
        self._update_label()

    def _start_body_drag(self, pos):
        self._body_drag = True
        self._drag_start_mouse = pos
        self._drag_start_rect = self.rect()

    def _do_body_drag(self, pos):
        delta = pos - self._drag_start_mouse
        r = self._drag_start_rect
        new_x = r.x() + delta.x()
        new_y = r.y() + delta.y()
        new_x = max(0, min(self._image_w - r.width(), new_x))
        new_y = max(0, min(self._image_h - r.height(), new_y))
        self.setRect(new_x, new_y, r.width(), r.height())
        self._update_handles()
        self._update_label()

    def _end_drag(self):
        self._handle_drag_role = None
        self._body_drag = False

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._start_body_drag(event.scenePos())
            event.accept()
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._body_drag:
            self._do_body_drag(event.scenePos())
            event.accept()
        else:
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self._body_drag:
            self._end_drag()
            event.accept()
        else:
            super().mouseReleaseEvent(event)


class ZoomableView(QGraphicsView):
    """滚轮缩放(以光标为中心), 左键拖拽平移, 双击适应窗口。"""

    def __init__(self, scene, parent=None):
        super().__init__(scene, parent)
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)               # 拖拽平移
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)  # 以光标为中心缩放
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)

    def wheelEvent(self, event):
        factor = 1.25 if event.angleDelta().y() > 0 else 0.8
        self.scale(factor, factor)

    def zoom(self, factor):
        """以视图中心为锚点缩放 (键盘快捷键用; 滚轮仍以光标为中心)。"""
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.scale(factor, factor)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)

    def mouseDoubleClickEvent(self, event):
        self.fitInView(self.scene().itemsBoundingRect(), Qt.AspectRatioMode.KeepAspectRatio)

    def keyPressEvent(self, event):
        # ←/→ 交给对话框做翻页, 不做滚动
        if event.key() in (Qt.Key.Key_Left, Qt.Key.Key_Right):
            event.ignore()
        else:
            super().keyPressEvent(event)


class BoxesOverlayItem(QGraphicsItem):
    """大图查看窗口的覆盖层: 鳍框 + 左下角标签, 画在干净原图之上。
    纯装饰, 不接收鼠标事件; 编辑模式由 ResizableBoxItem 负责。"""

    def __init__(self, boxes, label, image_w, image_h, parent=None):
        super().__init__(parent)
        self._boxes = boxes
        self._label = label
        self._w = image_w
        self._h = image_h

    def boundingRect(self):
        m = 4  # 框线宽留出一点边
        return QRectF(-m, -m, self._w + 2 * m, self._h + 2 * m)

    def paint(self, painter, option, widget=None):
        target = QRect(0, 0, self._w, self._h)
        if self._boxes:
            _paint_boxes(painter, target, self._boxes, self._w, self._h)
        if self._label:
            _paint_label(painter, target, self._label)


_OPEN_VIEWERS = set()   # 保持 modeless 大图窗口的 Python 引用, 防 GC
_LAST_VIEWER_SIZE = None   # 最近使用的大图窗口尺寸, 新窗口复用


def notify_data_changed():
    """FIN_METAINFO 变化 (FinID/DolphinID 改组等) 后由主窗口调用:
    通知所有打开中的大图窗口刷新鳍框/标签标注 (带 provider 的窗口
    会重取最新数据; 静态快照窗口保持打开时的数据)。"""
    for dlg in list(_OPEN_VIEWERS):
        try:
            dlg.refresh_data()
        except RuntimeError:
            _OPEN_VIEWERS.discard(dlg)  # C++ 对象已销毁


def open_image_viewer(dlg):
    """Modeless 打开大图窗口: 不阻塞主窗口, 可同时开多个; 关闭后自动释放。"""
    _OPEN_VIEWERS.add(dlg)
    dlg.finished.connect(dlg.deleteLater)
    dlg.finished.connect(lambda: _OPEN_VIEWERS.discard(dlg))
    # 父控件销毁等路径不会发 finished, destroyed 兜底清出集合,
    # 避免集合里留存 C++ 对象已删除的僵尸 wrapper
    dlg.destroyed.connect(lambda: _OPEN_VIEWERS.discard(dlg))
    dlg.show()


def open_fin_viewer(paths, index, parent=None, labels=None,
                    on_exclude=None, on_best=None, labels_provider=None):
    """鳍裁剪图查看器 (固定行为): 组内翻页 + 标签叠加, 回调仅排除/标记最佳。"""
    return ImageViewerDialog(paths, index, parent, labels=labels,
                             on_exclude=on_exclude, on_best=on_best,
                             allow_add_fin=False,
                             labels_provider=labels_provider)


def open_orig_viewer(paths, index, parent=None, boxes=None, labels=None,
                     box_editor=None, on_misc=None,
                     boxes_provider=None, labels_provider=None):
    """原图查看器 (固定行为): 组内翻页 + 鳍框叠加,
    回调为框编辑/添加鳍 (A)/MISC 标记。
    不叠加 shot id 文字 (已在窗口标题); 鳍框上的 FinID 标注保留。"""
    return ImageViewerDialog(paths, index, parent, boxes=boxes, labels=labels,
                             box_editor=box_editor, on_misc=on_misc,
                             allow_add_fin=True, show_label=False,
                             boxes_provider=boxes_provider,
                             labels_provider=labels_provider)


class ImageViewerDialog(QDialog):
    """大图查看窗口。←/→ 切换组内上一张/下一张, =/- 放大/缩小, Ctrl+W 关闭。
    两种固定形态见 open_fin_viewer / open_orig_viewer:
    鳍裁剪图 = 标签叠加 + Delete/B 排除/标记最佳;
    原图 = 鳍框/标签叠加 + 右键框编辑, A 添加鳍, M 标记 MISC。
    boxes_provider/labels_provider: 无参回调, 返回最新的 鳍框/标签 字典;
    给定后数据集变化 (notify_data_changed) 时本窗口自动刷新 FinID/Dph 标注。"""

    def __init__(self, paths, index, parent=None, boxes=None, labels=None,
                 on_exclude=None, on_best=None, on_misc=None,
                 box_editor=None, allow_add_fin=True, show_label=True,
                 boxes_provider=None, labels_provider=None):
        super().__init__(parent)
        # 独立顶层窗口: 不带此 flag 时父化的 QDialog 会被窗口管理器当作
        # 主窗口的瞬态窗口, 永远压在 Doris 主窗口之上
        self.setWindowFlags(Qt.WindowType.Window)
        self._paths = paths
        self._index = index
        self._boxes = boxes or {}
        self._labels = labels or {}
        self._boxes_provider = boxes_provider
        self._labels_provider = labels_provider
        self._show_label = show_label  # 原图查看器关: shot id 已在标题栏
        self._on_exclude = on_exclude
        self._on_best = on_best
        self._on_misc = on_misc
        self._box_editor = box_editor
        self._allow_add_fin = allow_add_fin
        self._edit_mode = False
        self._edit_items = []
        self._edit_original_rects = []
        self._add_mode = False
        self._add_start = None
        self._add_rect_item = None
        self._overlay_item = None
        self.resize(_LAST_VIEWER_SIZE or QSize(1200, 800))

        self._scene = QGraphicsScene(self)
        self._item = None
        self.view = ZoomableView(self._scene)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.view)

        self._show(index)

    def resizeEvent(self, event):
        # 记录最近使用的尺寸, 作为下一个新开大图的初始尺寸;
        # 已打开的各窗口尺寸互相独立, 不再同步
        global _LAST_VIEWER_SIZE
        _LAST_VIEWER_SIZE = event.size()
        super().resizeEvent(event)

    def _show(self, index):
        index = max(0, min(index, len(self._paths) - 1))
        self._index = index
        path = self._paths[index]
        # 共享缓存: 命中即零解码; 未命中解码一次并入缓存
        img = viewer_buffer().get(path)
        if img is None:
            img = QImageReader(path).read()
            if not img.isNull():
                viewer_buffer().put(path, img)
        pm = QPixmap.fromImage(img)
        if self._item is None:
            self._item = self._scene.addPixmap(pm)
        else:
            self._item.setPixmap(pm)
        if not pm.isNull():
            # 场景范围只按原图算, 避免覆盖层/编辑框撑大 fitInView
            self._scene.setSceneRect(QRectF(pm.rect()))
        self._refresh_overlay()
        self._update_title()
        if self.isActiveWindow():
            # 焦点窗口上报: 后台线程预加载窗口偏移内的照片
            viewer_buffer().set_window(self._paths, index)
        if not pm.isNull():
            self.view.fitInView(self._scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

    def focusInEvent(self, event):
        viewer_buffer().set_window(self._paths, self._index)
        super().focusInEvent(event)

    def _update_title(self):
        """窗口标题: 标签首 token (shot id) + 文件名 + 页码。"""
        path = self._paths[self._index]
        label = self._labels.get(path) or self._labels.get(
            os.path.basename(path))
        # 标题最前显示 shot id (标签首 token; 鳍图标签为 'shot_x clr=.. conf=..')
        shot_id = label.split()[0] if label else None
        title = "%s  (%d/%d)" % (os.path.basename(path),
                                 self._index + 1, len(self._paths))
        if shot_id:
            title = "%s  %s" % (shot_id, title)
        self.setWindowTitle(title)

    def refresh_data(self):
        """数据集变化后由 notify_data_changed() 调用: 重取鳍框/标签并重建
        当前图覆盖层, 使打开中的窗口实时反映 FinID/DolphinID 改动。
        无 provider 的查看器 (静态快照) 不受影响。"""
        if self._boxes_provider is not None:
            self._boxes = self._boxes_provider()
        if self._labels_provider is not None:
            self._labels = self._labels_provider()
        if self._boxes_provider is None and self._labels_provider is None:
            return
        self._update_title()
        if not self._edit_mode and not self._add_mode:
            self._refresh_overlay()

    def _refresh_overlay(self):
        """按当前图片重建鳍框/标签覆盖层 (干净 pixmap 之上的纯装饰项)。"""
        if self._overlay_item is not None:
            self._scene.removeItem(self._overlay_item)
            self._overlay_item = None
        path = self._paths[self._index]
        pm = self._item.pixmap() if self._item is not None else None
        if pm is None or pm.isNull():
            return
        label = None
        if self._show_label:
            label = self._labels.get(path) or self._labels.get(
                os.path.basename(path))
        overlay = BoxesOverlayItem(self._boxes.get(path), label,
                                   pm.width(), pm.height())
        overlay.setZValue(1)
        self._scene.addItem(overlay)
        self._overlay_item = overlay

    def _enter_edit_mode(self):
        """进入框编辑模式: 隐藏覆盖层, 在干净原图上放置可交互框。"""
        self._edit_mode = True
        if self._overlay_item is not None:
            self._overlay_item.setVisible(False)
        self.view.setDragMode(QGraphicsView.DragMode.NoDrag)
        path = self._paths[self._index]
        pm = self._item.pixmap() if self._item is not None else None
        boxes = self._boxes.get(path, [])
        self._edit_original_rects = []
        self._edit_items = []
        w = pm.width() if pm is not None and not pm.isNull() else 0
        h = pm.height() if pm is not None and not pm.isNull() else 0
        for box in boxes:
            rb = ResizableBoxItem(box, w, h)
            self._scene.addItem(rb)
            self._edit_items.append(rb)
            self._edit_original_rects.append(rb.rect())
        self._scene.setSceneRect(self._scene.itemsBoundingRect())

    def _exit_edit_mode(self, save=False):
        """退出编辑模式; save=True 时将改动写回数据集。"""
        path = self._paths[self._index]
        if save and self._box_editor is not None:
            boxes = self._boxes.get(path, [])
            for i, rb in enumerate(self._edit_items):
                if i >= len(boxes):
                    continue
                r = rb.rect()
                orig = self._edit_original_rects[i]
                if r == orig:
                    continue
                old_box = boxes[i]
                new_box = (int(r.left()), int(r.top()),
                           int(r.right()), int(r.bottom()),
                           old_box[4], old_box[5],
                           old_box[6] if len(old_box) > 6 else None)
                updated = self._box_editor(
                    path, "update", i, new_box,
                    image=self._item.pixmap().toImage()
                    if self._item is not None else None)
                if updated is not None:
                    self._boxes[path] = updated
        for item in self._edit_items:
            self._scene.removeItem(item)
        self._edit_items = []
        self._edit_original_rects = []
        self._edit_mode = False
        self.view.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        # 覆盖层读的是最新的 self._boxes, 直接重建即可, 不必重新解码原图
        self._refresh_overlay()
        pm = self._item.pixmap() if self._item is not None else None
        if pm is not None and not pm.isNull():
            self._scene.setSceneRect(QRectF(pm.rect()))

    def _enter_add_mode(self):
        """进入画新鳍框模式: 左键拖拽画框。"""
        if self._box_editor is None:
            return
        self._add_mode = True
        self._add_start = None
        self._add_rect_item = None
        self.view.setDragMode(QGraphicsView.DragMode.NoDrag)
        self.view.viewport().installEventFilter(self)

    def _cancel_add_mode(self):
        """取消画框模式。"""
        self._add_mode = False
        self._add_start = None
        if self._add_rect_item is not None:
            self._scene.removeItem(self._add_rect_item)
            self._add_rect_item = None
        self.view.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.view.viewport().removeEventFilter(self)

    def _finish_add_box(self, rect):
        """拖拽完成后询问 Aspect 并回调 box_editor(action='add')。"""
        path = self._paths[self._index]
        pm = self._item.pixmap() if self._item is not None else None
        if pm is None or pm.isNull():
            return
        x0 = max(0, int(rect.left()))
        y0 = max(0, int(rect.top()))
        x1 = min(pm.width(), int(rect.right()))
        y1 = min(pm.height(), int(rect.bottom()))
        if x1 - x0 < 5 or y1 - y0 < 5:
            return
        aspect, ok = QInputDialog.getItem(
            self, "Add Fin", "Aspect:", ["DL", "DR", "MISC"], 0, False)
        if not ok:
            return
        box = (x0, y0, x1, y1, str(aspect), None)
        updated = self._box_editor(
            path, "add", None, box,
            image=self._item.pixmap().toImage()
            if self._item is not None else None)
        if updated is not None:
            self._boxes[path] = updated
        self._refresh_overlay()  # 覆盖层重读 self._boxes, 不必重新解码

    def eventFilter(self, obj, event):
        if not self._add_mode or obj is not self.view.viewport():
            return super().eventFilter(obj, event)
        if event.type() == QEvent.Type.MouseButtonPress and event.button() == Qt.MouseButton.LeftButton:
            self._add_start = self.view.mapToScene(event.pos())
            self._add_rect_item = self._scene.addRect(
                QRectF(self._add_start, self._add_start),
                QPen(QColor(0, 160, 255), 2))
            return True
        if event.type() == QEvent.Type.MouseMove and self._add_rect_item is not None:
            end = self.view.mapToScene(event.pos())
            self._add_rect_item.setRect(QRectF(self._add_start, end).normalized())
            return True
        if event.type() == QEvent.Type.MouseButtonRelease and event.button() == Qt.MouseButton.LeftButton \
                and self._add_rect_item is not None:
            end = self.view.mapToScene(event.pos())
            rect = QRectF(self._add_start, end).normalized()
            self._scene.removeItem(self._add_rect_item)
            self._add_rect_item = None
            self._add_mode = False
            self.view.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
            self.view.viewport().removeEventFilter(self)
            self._finish_add_box(rect)
            return True
        return super().eventFilter(obj, event)

    def keyPressEvent(self, event):
        if self._add_mode:
            if event.key() == Qt.Key.Key_Escape:
                self._cancel_add_mode()
                event.accept()
                return
            event.accept()
            return
        if self._edit_mode:
            if event.key() == Qt.Key.Key_Escape:
                self._exit_edit_mode(save=False)
                event.accept()
                return
            if event.key() in (Qt.Key.Key_Left, Qt.Key.Key_Right):
                # 编辑时禁止翻页
                event.accept()
                return
            if event.key() in (Qt.Key.Key_Equal, Qt.Key.Key_Plus):
                self.view.zoom(1.25)
                event.accept()
                return
            if event.key() in (Qt.Key.Key_Minus, Qt.Key.Key_Underscore):
                self.view.zoom(0.8)
                event.accept()
                return
            if event.key() == Qt.Key.Key_W and \
                    event.modifiers() & Qt.KeyboardModifier.ControlModifier:
                self.close()
                event.accept()
                return
            super().keyPressEvent(event)
            return
        if event.key() == Qt.Key.Key_Left:
            self._show(self._index - 1)   # 上一张
        elif event.key() == Qt.Key.Key_Right:
            self._show(self._index + 1)   # 下一张
        elif event.key() in (Qt.Key.Key_Equal, Qt.Key.Key_Plus):
            self.view.zoom(1.25)          # =/+ 放大
        elif event.key() in (Qt.Key.Key_Minus, Qt.Key.Key_Underscore):
            self.view.zoom(0.8)           # - 缩小
        elif event.key() == Qt.Key.Key_A and self._box_editor is not None \
                and self._allow_add_fin:
            self._enter_add_mode()
            event.accept()
        elif event.key() == Qt.Key.Key_W and \
                event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self.close()                  # Ctrl+W 关闭
        elif event.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace) \
                and self._on_exclude is not None:
            self._on_exclude([self._paths[self._index]])
            self.close()
            event.accept()
        elif event.key() == Qt.Key.Key_B and self._on_best is not None:
            self._on_best([self._paths[self._index]])
            event.accept()
        elif event.key() == Qt.Key.Key_M and self._on_misc is not None:
            self._on_misc([self._paths[self._index]])
            event.accept()
        else:
            super().keyPressEvent(event)

    def _box_at(self, pos):
        """右键位置命中的鳍框 (图像像素坐标系); 嵌套时取最小框, 未命中返回 None。"""
        path = self._paths[self._index]
        boxes = self._boxes.get(path) or []
        vp = self.view.viewport().mapFrom(self, pos)
        sp = self.view.mapToScene(vp)
        hits = [b for b in boxes
                if b[0] <= sp.x() <= b[2] and b[1] <= sp.y() <= b[3]]
        if not hits:
            return None
        return min(hits, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))

    def _edit_box_action(self, action, box, payload=None):
        """经 box_editor 回调执行鳍框动作 (assign_finid/change_aspect) 并重绘覆盖层。"""
        path = self._paths[self._index]
        updated = self._box_editor(path, action, box[6], new_box=payload)
        if updated is not None:
            self._boxes[path] = updated
            self._refresh_overlay()  # 覆盖层重读 self._boxes, 不必重新解码

    def contextMenuEvent(self, event):
        """右键菜单: 指定 FinID / 编辑框 / 添加鳍 / 排除 / 标记最佳;
        编辑/添加模式下显示保存/取消。"""
        menu = QMenu(self)
        if self._edit_mode:
            act = menu.addAction("Save changes")
            act.triggered.connect(lambda: self._exit_edit_mode(save=True))
            act = menu.addAction("Cancel")
            act.triggered.connect(lambda: self._exit_edit_mode(save=False))
        elif self._add_mode:
            act = menu.addAction("Cancel add")
            act.triggered.connect(self._cancel_add_mode)
        else:
            path = self._paths[self._index]
            boxes = self._boxes.get(path)
            if self._box_editor is not None:
                hit = self._box_at(event.pos())
                if hit is not None and len(hit) > 6 and hit[6] is not None:
                    act = menu.addAction("Assign FinID...")
                    act.triggered.connect(
                        lambda: self._edit_box_action("assign_finid", hit))
                    sub = menu.addMenu("Change Aspect")
                    cur_label = ASPECT_LABELS.get(str(hit[4]).lstrip("_"))
                    for label in ASPECT_LABELS.values():
                        act = sub.addAction(label)
                        act.setEnabled(label != cur_label)
                        act.triggered.connect(
                            lambda _=False, l=label:
                            self._edit_box_action("change_aspect", hit, l))
                if boxes:
                    act = menu.addAction("Edit boxes")
                    act.triggered.connect(self._enter_edit_mode)
                if self._allow_add_fin:
                    act = menu.addAction("Add fin (A)")
                    act.triggered.connect(self._enter_add_mode)
            if self._on_exclude is not None:
                act = menu.addAction("Split to New FinID(Del)")
                act.triggered.connect(
                    lambda: self._on_exclude([self._paths[self._index]])
                    or self.close())
            if self._on_best is not None:
                act = menu.addAction("Mark Best Fin (B)")
                act.triggered.connect(
                    lambda: self._on_best([self._paths[self._index]]))
            if self._on_misc is not None:
                act = menu.addAction("Mark MISC (M)")
                act.triggered.connect(
                    lambda: self._on_misc([self._paths[self._index]]))
        if not menu.isEmpty():
            menu.exec(event.globalPos())
