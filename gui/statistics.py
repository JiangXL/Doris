# -*- coding: utf-8 -*-
"""统计页: FinID 鳍图数 / FinID shot 数 / Clearness 分布 /
部位占比饼图 / DolphinID shot 数 (DL/DR/MISC 分组)。"""

import os
import warnings

import numpy as np
import networkx as nx

from PyQt6.QtCore import QEvent, QObject, QTimer
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QMessageBox,
)

from .common import make_top_bar


def _safe_tight_layout(fig):
    """tight_layout 在画布过小时会放弃并打 UserWarning; 边距由调用方
    (_fit / _fit_aspect_margin 等) 自行兜底, 这里静默掉避免刷屏。"""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        fig.tight_layout()


class _TightLayoutOnResize(QObject):
    """事件过滤器: 画布被布局压缩时重算 tight_layout。

    tight_layout 的边距是 figure 比例; 控件被压得比 figure 默认尺寸
    小时, 标题/坐标轴标签会被裁在控件边缘 (PDF 导出不受影响)。
    """

    def __init__(self, fig, on_resize=None):
        super().__init__()
        self._fig = fig
        self._size = (0, 0)
        self._on_resize = on_resize

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Type.Resize:
            # 延迟到下一轮事件循环: 此时画布 resize 已同步 figure 尺寸,
            # tight_layout 才能按真实尺寸算边距
            QTimer.singleShot(0, self._fit)
        return super().eventFilter(obj, event)

    def _fit(self):
        size = (self._fig.canvas.width(), self._fig.canvas.height())
        if size != self._size:
            self._size = size
            # 画布过小时 tight_layout 会放弃并警告; 边距由 _fit_aspect_margin
            # 等自行兜底, 这里静默掉该警告避免刷屏
            _safe_tight_layout(self._fig)
            self._fig.canvas.draw_idle()
            if self._on_resize is not None:
                self._on_resize()


class StatisticsTab(QWidget):
    """统计页: FinID 鳍图数 / FinID shot 数 / Clearness 分布 /
    部位占比饼图 / DolphinID shot 数 (DL/DR/MISC 分组)。
    数据经 show_stats(...) 传入; 可点击按钮保存整页概览图到 METAINFO。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        from matplotlib.figure import Figure
        self._root = None
        self._fin_counts = None
        self._shot_counts = None
        self._aspect_counts = None
        self._clear_values = None
        self._dolphin_shot_counts = None
        self._needs_refresh = False

        self.fig_hist = Figure()
        self.fig_shot = Figure()
        self.fig_clear = Figure()
        self.fig_aspect = Figure()
        self.fig_dolphin = Figure()
        self.fig_social = Figure()
        self.fig_traffic = Figure()
        self.fig_timeline = Figure()
        self._social_data = (None, None, None)
        self._traffic_data = ([], [], [])
        self._timeline_data = ([], {})

        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)

        # 顶部保存按钮
        bar, top = make_top_bar()
        self._save_statistics_btn = QPushButton("Save Statistics")
        self._save_statistics_btn.setToolTip("将整个统计页保存为一张图")
        self._save_statistics_btn.clicked.connect(self._save_statistics)
        top.addWidget(self._save_statistics_btn)

        top.addStretch(1)
        main_layout.addWidget(bar)

        plots = QHBoxLayout()
        left = QVBoxLayout()
        right = QVBoxLayout()
        self._resize_filters = []
        self._aspect_leg_spec = None  # (handles, kw): 图例自适应换列用
        left.addWidget(self._canvas(self.fig_hist))
        left.addWidget(self._canvas(self.fig_shot))
        left.addWidget(self._canvas(self.fig_social))
        right.addWidget(self._canvas(self.fig_aspect,
                                     on_resize=self._fit_aspect_margin), 1)  # 占比小些
        right.addWidget(self._canvas(self.fig_dolphin), 2)
        #right.addWidget(self._canvas(self.fig_clear))
        right.addWidget(self._canvas(self.fig_traffic), 2)
        right.addWidget(self._canvas(self.fig_timeline), 2)
        plots.addLayout(left, 2)
        plots.addLayout(right, 1)
        main_layout.addLayout(plots)

    def set_root(self, root):
        """设置项目根目录, 用于决定保存路径。"""
        self._root = root

    def _canvas(self, fig, on_resize=None):
        """带 resize 监听的 FigureCanvasQTAgg (保留过滤器引用防 GC)。"""
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
        canvas = FigureCanvasQTAgg(fig)
        filt = _TightLayoutOnResize(fig, on_resize=on_resize)
        canvas.installEventFilter(filt)
        self._resize_filters.append(filt)
        return canvas


    def _save_statistics(self):
        """把整个统计页保存为一张 PNG/PDF 到 METAINFO/。"""
        if not self._root:
            QMessageBox.warning(self, "Doris", "未设置根目录, 无法保存")
            return
        out_dir = os.path.join(self._root, "METAINFO")
        os.makedirs(out_dir, exist_ok=True)
        path = os.path.join(out_dir, "Statistics.pdf")
        try:
            from matplotlib.figure import Figure
            fig = Figure(figsize=(20, 14))
            self._render_overview(fig)
            fig.savefig(path, dpi=150, bbox_inches="tight")
            QMessageBox.information(
                self, "Doris", "已保存整页概览图到:\n%s" % path)
        except Exception as e:
            QMessageBox.warning(self, "保存失败", str(e))

    def _render_overview(self, fig):
        """在传入的 Figure 上绘制整页统计图 (5 行 x 2 列布局)。"""
        from matplotlib.gridspec import GridSpec
        gs = GridSpec(5, 2, figure=fig, width_ratios=[2, 1])
        ax1 = fig.add_subplot(gs[0, 0])
        ax2 = fig.add_subplot(gs[1, 0])
        ax3 = fig.add_subplot(gs[2:5, 0])
        ax4 = fig.add_subplot(gs[0, 1])
        ax5 = fig.add_subplot(gs[1, 1])
        ax6 = fig.add_subplot(gs[2, 1])
        ax7 = fig.add_subplot(gs[3, 1])
        ax8 = fig.add_subplot(gs[4, 1])

        self._draw_stacked_bar(
            ax1, self._fin_counts, "Fin images per FinID", fontsize=10,
            series_labels=("Clear", "Blurred"),
            series_colors=("#4C72B0", "#DD8452"))
        self._draw_stacked_bar(ax2, self._shot_counts,
                               "Shots per FinID", fontsize=8,
                               ylabel="shots")
        self._draw_social_network(ax3, self._social_data,
                                  title="Dolphin social network")
        self._draw_barh(ax4, self._aspect_counts, "Fin aspect distribution",
                        fontsize=10)
        self._draw_stacked_bar(ax5, self._dolphin_shot_counts,
                               "Shots per DolphinID", fontsize=8,
                               ylabel="shots")
        self._draw_hist(ax6, self._clear_values, "Clearness distribution",
                        fontsize=8)
        self._draw_traffic(ax7, self._traffic_data, fontsize=8)
        self._draw_timeline(ax8, self._timeline_data, fontsize=8)
        _safe_tight_layout(fig)

    def _draw_bar(self, ax, counts, title, fontsize=5):
        if counts:
            labels = [k for k, _ in counts]
            values = [v for _, v in counts]
            ax.bar(range(len(values)), values, color="#4C72B0")
            ax.set_xticks(range(len(labels)))
            ax.set_xticklabels(labels, rotation=90, fontsize=fontsize)
            for i, v in enumerate(values):
                ax.text(i, v, str(v), ha="center", va="bottom",
                        fontsize=fontsize)
        ax.set_title(title)
        ax.set_ylabel("count")
        ax.margins(y=0.15)

    def _bar(self, fig, counts, title):
        fig.clear()
        ax = fig.add_subplot(111)
        if counts and len(counts[0]) >= 3:
            if title == "Fin images per FinID":
                self._draw_stacked_bar(
                    ax, counts, title,
                    series_labels=("Clear", "Blurred"),
                    series_colors=("#4C72B0", "#DD8452"))
            else:
                self._draw_stacked_bar(ax, counts, title, ylabel="shots")
        else:
            self._draw_bar(ax, counts, title)
        _safe_tight_layout(fig)
        fig.canvas.draw_idle()

    def _draw_hist(self, ax, values, title, bins=30, fontsize=7):
        if values:
            ax.hist(values, bins=bins, color="#55A868", edgecolor="white")
            ax.axvline(np.mean(values), color="#C44E52", linestyle="--",
                       linewidth=1.5, label="mean=%.2f" % np.mean(values))
            ax.legend(loc="best", fontsize=fontsize)
        ax.set_title(title)
        ax.set_xlabel("Clearness")
        ax.set_ylabel("count")
        ax.margins(y=0.15)

    def _hist(self, fig, values, title, bins=30):
        fig.clear()
        ax = fig.add_subplot(111)
        self._draw_hist(ax, values, title, bins)
        _safe_tight_layout(fig)
        fig.canvas.draw_idle()

    def _draw_stacked_bar(self, ax, counts, title, fontsize=5,
                          series_labels=("DL", "DR", "MISC"),
                          series_colors=("#4C72B0", "#DD8452", "#C44E52"),
                          ylabel="count"):
        """counts: [(label, v1, v2, ...), ...]; 按系列顺序自下而上堆叠。
        系列数由数据行长度决定, 标签/颜色取自参数 (缺省 DL/DR/MISC)。"""
        if counts:
            labels = [row[0] for row in counts]
            n_series = len(counts[0]) - 1
            x = np.arange(len(labels))
            width = 0.6
            bottom = np.zeros(len(labels))
            for j in range(n_series):
                vals = [row[j + 1] for row in counts]
                lab = series_labels[j] if j < len(series_labels) \
                    else "series %d" % (j + 1)
                col = series_colors[j] if j < len(series_colors) else None
                ax.bar(x, vals, width, bottom=bottom, label=lab, color=col)
                for i, v in enumerate(vals):
                    if v:
                        ax.text(i, bottom[i] + v / 2, str(v), ha="center",
                                va="center", fontsize=max(4, fontsize - 1),
                                color="white")
                bottom = bottom + np.asarray(vals, dtype=float)
            ax.set_xticks(x)
            ax.set_xticklabels(labels, rotation=90, fontsize=fontsize)
            ax.legend(loc="upper right", fontsize=max(6, fontsize - 1))
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.margins(y=0.15)

    def _stacked_bar(self, fig, counts, title):
        fig.clear()
        ax = fig.add_subplot(111)
        self._draw_stacked_bar(ax, counts, title)
        _safe_tight_layout(fig)
        fig.canvas.draw_idle()

    def _draw_social_network(self, ax, social_data, title="Dolphin social network",
                             min_edge_label_weight=2):
        """用 networkx 绘制海豚社会网络图。

        social_data: (nodes, edges, node_counts)
            nodes: list[str] — DolphinID
            edges: list[(u, v, weight)] — 共同出现的不同 ShotID 数
            node_counts: dict[DolphinID, int] — 每只海豚出现的 shot 数
        min_edge_label_weight: 仅对 weight >= 该值的边绘制权重标签,
            默认隐藏大量 weight=1 标签以减少重叠。
        """
        nodes, edges, node_counts = social_data
        ax.clear()
        if not nodes or not edges:
            ax.set_title(title)
            ax.text(0.5, 0.5, "No co-occurrence data",
                    ha="center", va="center", transform=ax.transAxes)
            ax.axis("off")
            return
        connected = set()
        for u, v, _ in edges:
            connected.add(u)
            connected.add(v)
        nodes = [n for n in nodes if n in connected]
        G = nx.Graph()
        for n in nodes:
            G.add_node(n)
        for u, v, w in edges:
            G.add_edge(u, v, weight=w)
        # k 用 networkx 默认值 (≈√(1/n)): 斥力不再压过按权重缩放的引力,
        # 连接越多的节点对靠得越近
        pos = nx.spring_layout(G, weight="weight", seed=42,
                               iterations=200, threshold=1e-4)
        weights = [d["weight"] for _, _, d in G.edges(data=True)]
        max_w = max(weights) if weights else 1
        widths = [1.5 + 4 * w / max_w for w in weights]
        nx.draw_networkx_edges(
            G, pos, ax=ax, width=widths, alpha=1.0,
            edge_color="#377eb8", connectionstyle="arc3,rad=0.1",
            arrows=True, arrowstyle="-")
        # 不画节点标记, 只保留文本标签; 细白描边 (path effects) 保证
        # 可读性, 且不像色块 bbox 那样截断边线
        from matplotlib.patheffects import withStroke
        texts = nx.draw_networkx_labels(
            G, pos, ax=ax, labels={n: n for n in nodes}, font_size=8,
            font_color="#333333")
        for txt in texts.values():
            txt.set_path_effects([withStroke(linewidth=2.0, foreground="white")])
        edge_labels = {(u, v): "%d" % int(d["weight"])
                       for u, v, d in G.edges(data=True)
                       if d["weight"] >= min_edge_label_weight}
        nx.draw_networkx_edge_labels(
            G, pos, ax=ax, edge_labels=edge_labels, font_size=7,
            font_color="#377eb8", bbox=dict(boxstyle="round,pad=0.12",
                                            facecolor="white",
                                            edgecolor="none", alpha=0.85))
        ax.set_title("%s (%d connected dolphin)" % (title, len(nodes)))
        ax.axis("off")

    def _social_network(self, fig, social_data, title="Dolphin social network"):
        fig.clear()
        ax = fig.add_subplot(111)
        self._draw_social_network(ax, social_data, title)
        _safe_tight_layout(fig)
        fig.canvas.draw_idle()

    def _draw_traffic(self, ax, traffic_data, fontsize=7):
        """Traffic 图: x=shot 时间 
        """
        from matplotlib.dates import DateFormatter
        datetimes, dph_counts, distances = traffic_data
        if not datetimes:
            ax.set_title("Traffic (no data)")
            ax.axis("off")
            return
        # 过滤掉 None/NaN 的距离点
        dist_x = [d for d, dist in zip(datetimes, distances) if dist is not None]
        dist_y = [dist for dist in distances if dist is not None]
        if dist_y:
            ax.plot(dist_x, dist_y, color="black", marker="o",
                     linestyle="None", markerfacecolor="None",
                     markeredgecolor="black", alpha=1, label="Distance")
            ax.set_ylabel("Distance (m)")
            ax.tick_params(axis="y")
        ax.set_title("Traffic")
        ax.set_xlabel("Shot Time")
        ax.xaxis.set_major_formatter(DateFormatter("%H:%M"))
        for label in ax.get_xticklabels():
            label.set_rotation(30)
            label.set_horizontalalignment("right")

    def _traffic(self, fig, traffic_data):
        fig.clear()
        ax = fig.add_subplot(111)
        self._draw_traffic(ax, traffic_data)
        _safe_tight_layout(fig)
        fig.canvas.draw_idle()

    def _draw_timeline(self, ax, timeline_data, fontsize=7):
        """Time Line 图: x=时间, y=DphID, 每条水平棒为一只海豚在某 shot 的出现时段。"""
        from matplotlib.dates import DateFormatter
        dph_ids, intervals = timeline_data
        ax.clear()
        if not dph_ids:
            ax.set_title("Time Line (no data)")
            ax.axis("off")
            return
        for y, dph in enumerate(dph_ids):
            for start, end in intervals.get(dph, []):
                width = end - start
                ax.barh(y, width, left=start, height=0.6,
                        color="black", alpha=1)
        ax.set_yticks(range(len(dph_ids)))
        ax.set_yticklabels(dph_ids, fontsize=fontsize)
        ax.set_title("Time Line")
        ax.set_xlabel("Time")
        ax.xaxis.set_major_formatter(DateFormatter("%H:%M"))
        for label in ax.get_xticklabels():
            label.set_rotation(30)
            label.set_horizontalalignment("right")
        ax.set_ylim(-0.5, len(dph_ids) - 0.5)
        ax.margins(x=0.02)

    def _timeline(self, fig, timeline_data):
        fig.clear()
        ax = fig.add_subplot(111)
        self._draw_timeline(ax, timeline_data)
        _safe_tight_layout(fig)
        fig.canvas.draw_idle()

    def _draw_barh(self, ax, aspect_counts, title, fontsize=9):
        """单条水平分段条形图: 部位占比。段按数量降序; 名称+数量+百分比
        全部放进横排图例 (段内不写字); 不画坐标轴。"""
        if aspect_counts:
            pairs = sorted(aspect_counts, key=lambda kv: kv[1], reverse=True)
            values = [v for _, v in pairs]
            total = float(sum(values))
            colors = ["#4C72B0", "#DD8452", "#C44E52", "#55A868"]
            left = 0.0
            seg_colors = []
            for i, (lab, v) in enumerate(pairs):
                color = colors[i % len(colors)]
                seg_colors.append(color)
                ax.barh([0], [v], left=left, color=color,
                        edgecolor="white", height=0.5)
                left += v
            ax.set_xlim(0, total)
            ax.set_ylim(-0.5, 0.5)
            from matplotlib.patches import Patch
            handles = [Patch(facecolor=c,
                             label="%s %d (%.1f%%)"
                             % (lab, v, 100 * v / total if total else 0))
                      for (lab, v), c in zip(pairs, seg_colors)]
            leg_kw = dict(fontsize=max(6, fontsize - 2), loc="upper right",
                          bbox_to_anchor=(1.0, 0.0), frameon=False)
            if ax.figure is self.fig_aspect:
                # 存下图例规格, 供 resize 时自适应换列 (_fit_aspect_margin)
                self._aspect_leg_spec = (handles, leg_kw)
            ax.legend(handles=handles, ncol=len(pairs), **leg_kw)
        ax.set_title(title)
        ax.axis("off")
        self._fit_aspect_margin()

    def _fit_aspect_margin(self):
        """为 axes 下方的横排图例预留 figure 底部边距。

        图例画在 axes 外 (bbox_to_anchor 挂到 axes 底边), 位置固定不压条;
        画布窄到一行放不下时自动减列换行; tight_layout 每次 resize 会重算
        边距, 这里再兜底保证够高。
        """
        fig = self.fig_aspect
        if not fig.axes:
            return
        ax = fig.axes[0]
        r = fig.canvas.get_renderer()
        if r is None:
            return
        fig_w = fig.canvas.width()
        fig_h = fig.canvas.height()
        spec = self._aspect_leg_spec
        if spec is not None and fig_w > 0 and ax.get_legend() is not None:
            handles, leg_kw = spec
            n = len(handles)
            if n > 1:
                # 从单行横排起逐列递减, 直到图例不越出画布 (x0>=0) 且不过高;
                # 极小画布下单列也放不下时保持最后的横排布局, 好让竖排
                # 图例不会把条形挤没
                k = n
                while k > 1:
                    ax.legend(handles=handles, ncol=k, **leg_kw)
                    ext = ax.get_legend().get_window_extent(r)
                    if ext.x0 >= 0 and (fig_h <= 0
                                        or ext.height <= fig_h * 0.75):
                        break
                    k -= 1
        leg = ax.get_legend()
        if leg is None:
            return
        h_lg = leg.get_window_extent(r).height
        # bottom 必须严格小于 top, 否则 gridspec 抛 ValueError; 画布过矮时
        # 图例放不下只能放弃预留 (被裁), 不能把 top 顶穿
        top = fig.subplotpars.top
        needed = (min((h_lg + 4.0) / fig_h, max(top - 0.02, 0.0))
                  if fig_h else 0.0)
        if fig.subplotpars.bottom < needed:
            fig.subplots_adjust(bottom=needed)
            fig.canvas.draw_idle()

    def _barh(self, fig, aspect_counts, title):
        fig.clear()
        ax = fig.add_subplot(111)
        self._draw_barh(ax, aspect_counts, title)
        _safe_tight_layout(fig)
        fig.canvas.draw_idle()

    def show_stats(self, fin_counts, shot_counts, aspect_counts, clear_values,
                   dolphin_shot_counts, social_network_data,
                   traffic_data=([], [], []), timeline_data=([], {})):
        self._fin_counts = fin_counts
        self._shot_counts = shot_counts
        self._aspect_counts = aspect_counts
        self._clear_values = clear_values
        self._dolphin_shot_counts = dolphin_shot_counts
        self._social_data = social_network_data
        self._traffic_data = traffic_data
        self._timeline_data = timeline_data

        self._bar(self.fig_hist, fin_counts, "Fin images per FinID")
        self._bar(self.fig_shot, shot_counts, "Shots per FinID")
        self._stacked_bar(self.fig_dolphin, dolphin_shot_counts,
                          "Shots per DolphinID")
        self._hist(self.fig_clear, clear_values, "Clearness distribution")
        self._barh(self.fig_aspect, aspect_counts, "Fin aspect distribution")
        self._social_network(self.fig_social, social_network_data,
                             "Subgroup Network")
        self._traffic(self.fig_traffic, traffic_data)
        self._timeline(self.fig_timeline, timeline_data)

