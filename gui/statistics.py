# -*- coding: utf-8 -*-
"""统计页: FinID 鳍图数 / FinID shot 数 / Clearness 分布 /
部位占比饼图 / DolphinID shot 数 (DL/DR 分组)。"""

import os

import numpy as np
import networkx as nx

from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QMessageBox,
)

from .common import make_top_bar


class StatisticsTab(QWidget):
    """统计页: FinID 鳍图数 / FinID shot 数 / Clearness 分布 /
    部位占比饼图 / DolphinID shot 数 (DL/DR 分组)。
    数据经 show_stats(...) 传入; 可点击按钮保存整页概览图到 METAINFO。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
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
        self.fig_pie = Figure()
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
        left.addWidget(FigureCanvasQTAgg(self.fig_hist))
        left.addWidget(FigureCanvasQTAgg(self.fig_shot))
        left.addWidget(FigureCanvasQTAgg(self.fig_social))
        right.addWidget(FigureCanvasQTAgg(self.fig_pie))
        right.addWidget(FigureCanvasQTAgg(self.fig_dolphin))
        #right.addWidget(FigureCanvasQTAgg(self.fig_clear))
        right.addWidget(FigureCanvasQTAgg(self.fig_traffic))
        right.addWidget(FigureCanvasQTAgg(self.fig_timeline))
        plots.addLayout(left, 2)
        plots.addLayout(right, 1)
        main_layout.addLayout(plots)

    def set_root(self, root):
        """设置项目根目录, 用于决定保存路径。"""
        self._root = root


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
        self._draw_pie(ax4, self._aspect_counts, "Fin aspect distribution",
                        fontsize=10)
        self._draw_stacked_bar(ax5, self._dolphin_shot_counts,
                               "Shots per DolphinID", fontsize=8,
                               ylabel="shots")
        self._draw_hist(ax6, self._clear_values, "Clearness distribution",
                        fontsize=8)
        self._draw_traffic(ax7, self._traffic_data, fontsize=8)
        self._draw_timeline(ax8, self._timeline_data, fontsize=8)
        fig.tight_layout()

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
        if counts and len(counts[0]) == 3:
            if title == "Fin images per FinID":
                self._draw_stacked_bar(
                    ax, counts, title,
                    series_labels=("Clear", "Blurred"),
                    series_colors=("#4C72B0", "#DD8452"))
            else:
                self._draw_stacked_bar(ax, counts, title, ylabel="shots")
        else:
            self._draw_bar(ax, counts, title)
        fig.tight_layout()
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
        fig.tight_layout()
        fig.canvas.draw_idle()

    def _draw_stacked_bar(self, ax, counts, title, fontsize=5,
                          series_labels=("DL", "DR"),
                          series_colors=("#4C72B0", "#DD8452"),
                          ylabel="count"):
        """counts: [(label, val1, val2), ...]; 系列1 在下, 系列2 在上堆叠。"""
        if counts:
            labels = [k for k, _, _ in counts]
            vals1 = [v1 for _, v1, _ in counts]
            vals2 = [v2 for _, _, v2 in counts]
            x = np.arange(len(labels))
            width = 0.6
            ax.bar(x, vals1, width, label=series_labels[0],
                   color=series_colors[0])
            ax.bar(x, vals2, width, bottom=vals1, label=series_labels[1],
                   color=series_colors[1])
            ax.set_xticks(x)
            ax.set_xticklabels(labels, rotation=90, fontsize=fontsize)
            ax.legend(loc="upper right", fontsize=max(6, fontsize - 1))
            for i, (v1, v2) in enumerate(zip(vals1, vals2)):
                if v1:
                    ax.text(i, v1 / 2, str(v1), ha="center", va="center",
                            fontsize=max(4, fontsize - 1), color="white")
                if v2:
                    ax.text(i, v1 + v2 / 2, str(v2), ha="center",
                            va="center", fontsize=max(4, fontsize - 1),
                            color="white")
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.margins(y=0.15)

    def _stacked_bar(self, fig, counts, title):
        fig.clear()
        ax = fig.add_subplot(111)
        self._draw_stacked_bar(ax, counts, title)
        fig.tight_layout()
        fig.canvas.draw_idle()

    def _draw_social_network(self, ax, social_data, title="Dolphin social network"):
        """用 networkx 绘制海豚社会网络图。

        social_data: (nodes, edges, node_counts)
            nodes: list[str] — DolphinID
            edges: list[(u, v, weight)] — 共同出现的不同 ShotID 数
            node_counts: dict[DolphinID, int] — 每只海豚出现的 shot 数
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
        counts = np.array([node_counts.get(n, 1) for n in nodes], dtype=float)
        min_c, max_c = counts.min(), counts.max()
        if max_c > min_c:
            norm = (np.sqrt(counts) - np.sqrt(min_c)) / (
                np.sqrt(max_c) - np.sqrt(min_c))
        else:
            norm = np.zeros_like(counts)
        node_sizes = (200 + norm * 1000).tolist()
        # 增大斥力常数 k 并增加迭代次数, 让节点/标签尽量不重叠
        k = max(20.0, 10.0 / np.sqrt(len(nodes)))
        pos = nx.spring_layout(G, weight="weight", seed=42, k=k,
                               iterations=200, threshold=1e-4)
        weights = [d["weight"] for _, _, d in G.edges(data=True)]
        max_w = max(weights) if weights else 1
        widths = [1.5 + 4 * w / max_w for w in weights]
        nx.draw_networkx_edges(
            G, pos, ax=ax, width=widths, alpha=0.7,
            edge_color="#377eb8", connectionstyle="arc3,rad=0.1",
            arrows=True, arrowstyle="-")
        nx.draw_networkx_nodes(
            G, pos, ax=ax, node_size=1,
            #G, pos, ax=ax, node_size=node_sizes,
            node_color="skyblue", edgecolors="white")
        nx.draw_networkx_labels(
            G, pos, ax=ax, labels={n: n for n in nodes}, font_size=8,
            font_color="#333333")
        edge_labels = {(u, v): "%d" % int(d["weight"])
                       for u, v, d in G.edges(data=True)}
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
        fig.tight_layout()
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
        fig.tight_layout()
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
        fig.tight_layout()
        fig.canvas.draw_idle()

    def _draw_pie(self, ax, aspect_counts, title, fontsize=9):
        if aspect_counts:
            labels = [k for k, _ in aspect_counts]
            values = [v for _, v in aspect_counts]
            ax.pie(values, labels=labels, autopct="%1.1f%%", startangle=90,
                   textprops={"fontsize": fontsize})
        ax.set_title(title)

    def _pie(self, fig, aspect_counts, title):
        fig.clear()
        ax = fig.add_subplot(111)
        self._draw_pie(ax, aspect_counts, title)
        fig.tight_layout()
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
        self._pie(self.fig_pie, aspect_counts, "Fin aspect distribution")
        self._social_network(self.fig_social, social_network_data,
                             "Subgroup Network")
        self._traffic(self.fig_traffic, traffic_data)
        self._timeline(self.fig_timeline, timeline_data)

