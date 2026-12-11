#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
export_pptx — 把海豚配对总览导出为 PowerPoint (单页)

export_dolphin_pptx(dolphins, out_path): 全部海豚放在同一页 16:9 幻灯片的
网格里, 每格上 DL 下 DR 代表鳍图 (先居中裁成 16:9), 两图无缝相接,
DolphinID 直接叠加在接缝处 (数据来自 ds.dolphins(), 与 Dolphin 页
Overview 模式同一份)。
"""

import io
import os

from PIL import Image
from pptx import Presentation
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
import hashlib

RATIO = 16 / 9  # 背鳍图统一裁成的宽高比
GRID_COLS = 5   # 固定网格列数，行数随海豚数量自动增加

_SOCIAL_COLORS = [
    (255, 99, 71), (30, 144, 255), (255, 215, 0),
    (50, 205, 50), (255, 105, 180), (0, 206, 209),
    (255, 165, 0), (148, 0, 211), (0, 255, 127),
    (255, 69, 0), (100, 149, 237), (220, 20, 60),
    (0, 191, 255), (255, 20, 147), (124, 252, 0),
    (255, 218, 185),
]


def _social_color(label):
    """为每个 SocialStructure 标签生成稳定、可区分的 RGB 颜色。"""
    if not label:
        return (255, 255, 255)
    idx = int(hashlib.md5(label.encode("utf-8")).hexdigest(), 16)
    return _SOCIAL_COLORS[idx % len(_SOCIAL_COLORS)]

def export_dolphin_pptx(dolphins, out_path, social=None, cols=GRID_COLS):
    """dolphins: [(name, dl_fid, dr_fid, dl_path, dr_path)] (Dataset.dolphins());
    social: {DolphinID: SocialStructure 标签}; 显示在每个海豚格左上角。
    所有海豚排在同一页, 每格叠加标注 DolphinID 与 SocialStructure, 返回写入的海豚数。
    cols: 固定列数, 行数随海豚数量自动计算。"""
    prs = Presentation()
    prs.slide_width = Inches(13.333)   # 16:9
    prs.slide_height = Inches(7.5)
    slide = prs.slides.add_slide(prs.slide_layouts[6])  # 空白版式
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    n = len(dolphins)
    if n == 0:
        prs.save(out_path)
        return 0
    cols = max(1, int(cols))
    rows = (n + cols - 1) // cols
    W, H = 13.333, 7.5
    #cw, ch = W / cols, H / rows
    cw = W / cols
    ch = cw/16*18
    social = social or {}
    for k, (name, dl_fid, dr_fid, dl, dr) in enumerate(dolphins):
        r, c = divmod(k, cols)
        x, y = c * cw, r * ch
        # 上 DL 下 DR 无缝相接 (各占比一半), 编号叠加在接缝处, 不占空间
        half = ch / 2
        _add_pic(slide, dl, x, y, cw, half)
        _add_pic(slide, dr, x, y + half, cw, half)
        tb = slide.shapes.add_textbox(Inches(x), Inches(y + half - 0.3),
                                      Inches(cw), Inches(0.3))
        tf = tb.text_frame
        tf.text = str(name)
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        p.runs[0].font.size = Pt(min(24, max(9, ch * 7)))
        p.runs[0].font.bold = True
        # FinID: 各自鳍图左下角 (DL 在接缝处, DR 在格子底部)
        _add_finid_label(slide, x, y + half - 0.22, dl_fid)
        _add_finid_label(slide, x, y + ch - 0.22, dr_fid)
        # SocialStructure 标签: 左上角, 每个组用自己的颜色
        label = social.get(str(name), "")
        if label:
            _add_social_label(slide, x, y, label, cw)
    prs.save(out_path)
    return n


def _add_finid_label(slide, x, y, fid):
    """在鳍图左下角叠加 FinID (白色小字)。"""
    if fid in (None, ""):
        return
    tb = slide.shapes.add_textbox(Inches(x + 0.03), Inches(y),
                                  Inches(1.5), Inches(0.2))
    tf = tb.text_frame
    tf.word_wrap = False
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.LEFT
    p.text = str(fid)
    p.runs[0].font.size = Pt(8)
    p.runs[0].font.bold = True
    p.runs[0].font.color.rgb = RGBColor(255, 255, 255)


def _add_social_label(slide, x, y, label, cw):
    """在格子左上角添加 SocialStructure 标签, 多组时各自着色;
    标签过多时在格宽内换行 (每行一个段落, 紧密排列, 不溢出到邻格)。"""
    parts = [s.strip() for s in label.split(",") if s.strip()]
    if not parts:
        return
    font_size = Pt(min(12, max(8, cw * 4)))
    font_pt = font_size.pt
    # 文本框宽度贴合格子 (左右各 0.03 边距); 默认左右内边距各 0.1"
    box_w = cw - 0.06
    text_w = box_w - 0.2
    # 估算每行可容纳的字符数: 平均字宽 ≈ 0.55em; word_wrap 兜底, 估不准
    # 也只会提前换行, 不会横向溢出
    char_w = 0.55 * font_pt / 72.0
    per_line = max(1, int(text_w / char_w))
    # 按估算宽度把标签打包成行; 单个超宽标签截断省略, 行尾不留逗号
    lines = []
    cur = []
    cur_chars = 0
    for part in parts:
        if len(part) > per_line:
            part = part[:per_line - 1] + "…"
        need = len(part) + (2 if cur else 0)
        if cur and cur_chars + need > per_line:
            lines.append(cur)
            cur = []
            cur_chars = 0
            need = len(part)
        cur.append(part)
        cur_chars += need
    if cur:
        lines.append(cur)
    line_h = font_pt * 1.2 / 72.0  # 行高 (英寸)
    tb = slide.shapes.add_textbox(Inches(x + 0.03), Inches(y + 0.03),
                                  Inches(box_w), Inches(len(lines) * line_h + 0.1))
    tf = tb.text_frame
    tf.word_wrap = True
    for li, line in enumerate(lines):
        p = tf.paragraphs[0] if li == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.LEFT
        p.line_spacing = 1.0
        p.space_before = Pt(0)
        p.space_after = Pt(0)
        for i, part in enumerate(line):
            run = p.add_run()
            run.text = part
            run.font.size = font_size
            run.font.bold = True
            run.font.color.rgb = RGBColor(*_social_color(part))
            if i < len(line) - 1:
                run = p.add_run()
                run.text = ", "
                run.font.size = font_size
                run.font.bold = True
                run.font.color.rgb = RGBColor(255, 255, 255)


def _crop_to_ratio(path, ratio):
    """按图中心裁成指定宽高比, 返回 JPEG 字节流 (供 add_picture 使用)。"""
    im = Image.open(path).convert("RGB")
    w, h = im.size
    if w / h > ratio:            # 太宽 -> 左右各裁掉一部分
        nw = int(h * ratio)
        box = ((w - nw) // 2, 0, (w - nw) // 2 + nw, h)
    else:                        # 太高 -> 上下各裁掉一部分
        nh = int(w / ratio)
        box = (0, (h - nh) // 2, w, (h - nh) // 2 + nh)
    im = im.crop(box)
    buf = io.BytesIO()
    im.save(buf, "JPEG")
    buf.seek(0)
    return buf


def _add_pic(slide, path, cell_x, cell_y, cell_w, cell_h):
    """按目标格子宽高比居中裁切后填满格子; 缺图留空。"""
    if not (path and os.path.isfile(path)):
        return
    ratio = cell_w / cell_h if cell_h else RATIO
    slide.shapes.add_picture(_crop_to_ratio(path, ratio),
                             Inches(cell_x), Inches(cell_y),
                             width=Inches(cell_w), height=Inches(cell_h))


if __name__ == "__main__":
    import sys
    from doris_dataset import Dataset
    root = sys.argv[1] if len(sys.argv) > 1 else "."
    out = sys.argv[2] if len(sys.argv) > 2 \
        else os.path.join(root, "EXPORT", "dolphin_overview.pptx")
    cols = int(sys.argv[3]) if len(sys.argv) > 3 else GRID_COLS
    ds = Dataset(root)
    ds.dolphins()
    ds.social()
    n = export_dolphin_pptx(ds.dolphins(), out,
                            social=ds.dolphin_social_map(), cols=cols)
    print("exported %d dolphins (one slide, %d cols) -> %s" % (n, cols, out))
