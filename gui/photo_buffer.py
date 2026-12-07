# -*- coding: utf-8 -*-
"""
photo_buffer — 大图查看器专用的已解码原图缓存 (QImage)。

所有 ImageViewerDialog 共享同一个 ViewerBuffer 单例 (viewer_buffer()):
焦点窗口通过 set_window() 上报 (照片列表, 当前下标), 后台线程按
VIEWER_WINDOW_OFFSETS 把窗口内尚未缓存的照片解码入缓存 (已在缓存中的
跳过); 任何窗口展示时按路径查缓存, 命中即零解码。缓存为条数上限 LRU,
超限时淘汰最旧条目。内存 ≈ 上限 × 单图解码大小 (RGB32, 50MP ≈ 199 MB),
上限由 VIEWER_BUFFER_MAX 调整。
"""

import threading
from collections import OrderedDict

from PyQt6.QtGui import QImageReader

# 焦点窗口预加载的相对下标偏移 (上一张/当前/下一张/下一张两张)
VIEWER_WINDOW_OFFSETS = (-1, 0, 1, 2)
# 预加载顺序: 当前优先, 再按距离
VIEWER_PRELOAD_ORDER = tuple(sorted(VIEWER_WINDOW_OFFSETS, key=abs))
# 缓存条数上限 (LRU 淘汰最旧); 内存 ≈ 该值 × 单图解码大小
VIEWER_BUFFER_MAX = 6


class ViewerBuffer:
    """路径 -> 已解码 QImage 的 LRU 缓存 + 焦点窗口后台预加载线程。"""

    def __init__(self, max_entries=VIEWER_BUFFER_MAX):
        self._od = OrderedDict()
        self._lock = threading.Lock()
        self._max = max(1, int(max_entries))
        self._wake = threading.Event()
        self._generation = 0
        self._window = None      # (paths, index), 最近焦点窗口上报
        self._thread = None

    # -- 缓存 ------------------------------------------------------------
    def get(self, path):
        """命中返回已解码 QImage 并刷新 LRU 顺序; 未命中返回 None。"""
        with self._lock:
            img = self._od.get(path)
            if img is not None:
                self._od.move_to_end(path)
            return img

    def put(self, path, img):
        """插入/更新一条; 超条数上限时淘汰最旧 (LRU)。"""
        with self._lock:
            self._od[path] = img
            self._od.move_to_end(path)
            while len(self._od) > self._max:
                self._od.popitem(last=False)

    def contains(self, path):
        with self._lock:
            return path in self._od

    def count(self):
        with self._lock:
            return len(self._od)

    # -- 焦点窗口预加载 ----------------------------------------------------
    def set_window(self, paths, index):
        """焦点窗口上报当前 (列表, 下标): 后台线程解码窗口内未缓存照片。"""
        with self._lock:
            self._window = (list(paths), int(index))
            self._generation += 1
        self._wake.set()
        t = self._thread
        if t is None or not t.is_alive():
            self._thread = threading.Thread(target=self._preload_loop,
                                            daemon=True)
            self._thread.start()

    def _preload_loop(self):
        while True:
            self._wake.wait(timeout=0.3)
            self._wake.clear()
            with self._lock:
                gen = self._generation
                window = self._window
            if window is None:
                continue
            paths, index = window
            for off in VIEWER_PRELOAD_ORDER:
                idx = index + off
                if idx < 0 or idx >= len(paths):
                    continue
                with self._lock:
                    if self._generation != gen or paths[idx] in self._od:
                        continue
                # 解码在后台线程 (QImage 无线程亲和; QPixmap 才要求 GUI 线程)
                img = QImageReader(paths[idx]).read()
                if img.isNull():
                    continue
                with self._lock:
                    if self._generation == gen and paths[idx] not in self._od:
                        self._od[paths[idx]] = img
                        self._od.move_to_end(paths[idx])
                        while len(self._od) > self._max:
                            self._od.popitem(last=False)


_singleton = None


def viewer_buffer():
    """进程内共享的 ViewerBuffer 单例。"""
    global _singleton
    if _singleton is None:
        _singleton = ViewerBuffer()
    return _singleton