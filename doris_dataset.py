# -*- coding: utf-8 -*-
"""
doris_dataset — Doris 的数据层 (pandas / numpy)

从 root 目录的 METAINFO 子目录加载元数据 (PHOTO_METAINFO.csv / FIN_METAINFO.csv),
计算各类分组 (全图 / 连拍 / 部位 / 模糊 / 个体 / 社会结构 / FinID 总览 / 海豚配对),
并在拖拽改组时把改动写回 CSV (自动备份) 或 FIN_SIMILARITY.npy。

纯数据层, 不含任何 PyQt 依赖, 供 DorisGUI.py 使用。
"""

import os
import re
import shutil
import threading
from datetime import datetime
from PIL import Image

import pandas as pd
import numpy as np

ASPECT_LABELS = {"DL": "LEFT", "DR": "RIGHT", "MISC": "MISC", "ND":"Not Dolphin"}

# 子组 (SocialStructure) 命名按 ShotType 的前缀优先级: 组内混有
# 多种类型时取优先级最高者; 无有效 ShotType 回退 NN 前缀
SHOT_TYPE_PRIORITY = {"MCP": 0, "SYNC": 1, "NN": 2}


def _sid_key(sid):
    """ShotID 规范成字符串: 整数值 (含被读成浮点的 1.0) 变 '1', 用于跨表匹配。"""
    try:
        f = float(sid)
    except (TypeError, ValueError):
        return str(sid)
    return str(int(f)) if f.is_integer() else str(f)


def _shorten_id(s):
    """叠加文字用的 ID 缩写: Fin026 -> F26, Dph001 -> D1 (去前缀和前置零)。
    其它格式 (含未分类 '0') 原样返回。"""
    s = str(s)
    m = re.fullmatch(r"Fin(\d+)", s)
    if m:
        return "F%d" % int(m.group(1))
    m = re.fullmatch(r"Dph(\d+)", s)
    if m:
        return "D%d" % int(m.group(1))
    return s

# SIMILARITY/CONNECTION 矩阵的常驻与落盘 dtype: float16 (值域 [0,1],
# 0/1 精确, 舍入 ~1e-3); 特征矩阵 FIN_DEEPFEATURES 保持 float32
SIM_DT = np.float16

class Dataset:
    """从 root 目录加载全部元数据。"""

    def __init__(self, root):
        self.root = root
        self.meta_dir = os.path.join(self.root, "METAINFO")
        self.photo_df = self._load_meta("PHOTO_METAINFO.csv")
        self.fin_df = self._load_meta("FIN_METAINFO.csv")
        if not self.fin_df.empty:
            if "identity" in self.fin_df.columns:
                self.fin_df = self.fin_df.sort_values(by="identity") 
            self.fin_df["fullpath"] = self.root + "/" + self.fin_df["Path"]
            if "Clear" not in self.fin_df.columns:
                # True=Clear, False=Blur, 空=Mid(未判定)
                self.fin_df["Clear"] = pd.NA
            if "FinID" in self.fin_df.columns:
                self.fin_df["FinID"] = self.fin_df["FinID"].map(
                    self._fid_key)
            if "Aspect" in self.fin_df.columns:
                self.fin_df.replace({"Aspect":"Others"}, "MISC", inplace=True)
        # 标签列强制 object 类型: 全空的 CSV 列读出为 float64,
        # 之后赋字符串 ("Dph001") / pd.NA 会报 TypeError
        for col in ("FinID", "Aspect", "DolphinID", "SocialStructure"):
            if col in self.fin_df.columns \
                    and self.fin_df[col].dtype != object:
                self.fin_df[col] = self.fin_df[col].astype(object)
        if "SocialStructure" in self.photo_df.columns \
                and self.photo_df["SocialStructure"].dtype != object:
            self.photo_df["SocialStructure"] = \
                self.photo_df["SocialStructure"].astype(object)
        if "PhotoName" in self.photo_df.columns:
            self.photo_df = self.photo_df.sort_values(by="PhotoName")
        self._cache = {}
        # 相似度基线 (FIN_SIMILARITY.npy) 与可编辑关联矩阵
        # (FIN_CONNECTION.npy), 由 _ensure_matrices() 惰性加载一次后常驻
        self.similarity_matrix = None
        self.connection_matrix = None
        self._mat_loaded = False
        # 常驻矩阵 (带容量余量): 内存为唯一事实来源,
        # add-fin 只做 O(N) 行/列追加, 磁盘写回由后台线程延迟完成;
        # SIMILARITY/CONNECTION 用 SIM_DT (float16), 特征用 float32
        self._feat_lock = threading.RLock()
        self._feat_res = None    # (cap, d) float32
        self._sim_res = None     # (cap, cap) SIM_DT
        self._conn_res = None    # (cap, cap) SIM_DT
        self._mat_cap = 0
        self._mat_n = 0          # 常驻矩阵有效行数
        self._mat_dirty = False
        self._flush_thread = None
        self._flush_wake = threading.Event()

    def _invalidate_cache(self, keys=None):
        """清空只读视图缓存; keys=None 时全部清空。"""
        if keys is None:
            self._cache.clear()
        else:
            for k in keys:
                self._cache.pop(k, None)

    def _load_meta(self, fname):
        p = os.path.join(self.meta_dir, fname)
        df = pd.read_csv(p) if os.path.isfile(p) else pd.DataFrame()
        # CSV 空列读入为 float64; 向其写字符串会抛 TypeError
        # (Invalid value 'X' for dtype 'float64'), 载入时统一转为 object
        for col in df.columns:
            if df[col].dtype.kind == "f" and df[col].isna().all():
                df[col] = df[col].astype(object)
        return df

    def orig_of_fin(self, fin_path):
        """鳍图路径 -> 原始全图路径 (找不到返回 None)。"""
        if self.fin_df.empty or "PhotoName" not in self.fin_df.columns:
            return None
        rows = self.fin_df[self.fin_df["fullpath"] == fin_path]
        if rows.empty:
            return None
        p = os.path.join(self.root, str(rows["PhotoName"].iloc[0]))
        return p if os.path.isfile(p) else None

    #  连拍分组
    def shots(self):
        if self.photo_df.empty or "PhotoName" not in self.photo_df.columns:
            return {}  # 无元数据时返回空组
        groups = {}
        for sid, g in self.photo_df.groupby("ShotID", sort=True):
            groups["shot_%s" % sid] = [os.path.join(self.root, n)
                                       for n in g["PhotoName"]]
        return groups

    def set_shot_type(self, shot_id, shot_type):
        """把指定 ShotID 的全部照片设置为 shot_type, 写回 PHOTO_METAINFO.csv。"""
        if self.photo_df.empty or "ShotID" not in self.photo_df.columns:
            return
        if "ShotType" not in self.photo_df.columns:
            self.photo_df["ShotType"] = ""
        mask = self.photo_df["ShotID"].map(_sid_key) == _sid_key(shot_id)
        if not mask.any():
            return
        self.photo_df.loc[mask, "ShotType"] = str(shot_type)
        self._save_csv(self.photo_df, "PHOTO_METAINFO.csv")

    def set_group_shot_type(self, group_name, shot_type):
        """把子组 (SocialStructure 组名) 全部 shot 的 ShotType 设为 shot_type,
        写回 PHOTO_METAINFO.csv; 子组名随后由 social() 按新类型重命名并重新编号。
        按整 shot 生效 (子组前缀由 shot 的全部照片聚合), 而非只改组内照片。"""
        self.social()  # 确保 FIN_METAINFO 的 SocialStructure 列与当前分组同步
        df = self.fin_df
        if df.empty or "SocialStructure" not in df.columns \
                or "ShotID" not in df.columns:
            return
        mask = df["SocialStructure"].astype(str).str.strip() == str(group_name)
        if not mask.any():
            return
        sids = set(df.loc[mask, "ShotID"].map(_sid_key))
        if self.photo_df.empty or "ShotID" not in self.photo_df.columns:
            return
        shot_mask = self.photo_df["ShotID"].map(_sid_key).isin(sids)
        if not shot_mask.any():
            return
        if "ShotType" not in self.photo_df.columns:
            self.photo_df["ShotType"] = ""
        self.photo_df.loc[shot_mask, "ShotType"] = str(shot_type)
        self._save_csv(self.photo_df, "PHOTO_METAINFO.csv")

    def set_photo_type(self, paths, photo_type):
        """把指定原始照片路径的 PhotoType 列设置为 photo_type, 写回 PHOTO_METAINFO.csv。"""
        if self.photo_df.empty or "PhotoName" not in self.photo_df.columns:
            return
        if "PhotoType" not in self.photo_df.columns:
            self.photo_df["PhotoType"] = ""
        if "ShotType" not in self.photo_df.columns:
            self.photo_df["ShotType"] = ""
        names = {os.path.basename(p) for p in paths if p}
        mask = self.photo_df["PhotoName"].isin(names)
        if not mask.any():
            return
        self.photo_df.loc[mask, "PhotoType"] = str(photo_type)
        self.photo_df.loc[mask, "ShotType"] = str(photo_type)
        self._save_csv(self.photo_df, "PHOTO_METAINFO.csv")

    def shot_info(self, shot_id):
        """返回指定 ShotID 第一张图的信息字典:
        datetime, focus_length, distance, shot_type。"""
        info = {"datetime": None, "focus_length": None,
                "distance": None, "shot_type": ""}
        if self.photo_df.empty or "ShotID" not in self.photo_df.columns:
            return info
        sub = self.photo_df[self.photo_df["ShotID"].map(_sid_key)
                            == _sid_key(shot_id)]
        if sub.empty:
            return info
        first = sub.iloc[0]
        if "Datetimesec" in first and not pd.isna(first["Datetimesec"]):
            info["datetime"] = str(first["Datetimesec"])
        if "FocusLength35mm" in first and not pd.isna(first["FocusLength35mm"]):
            info["focus_length"] = first["FocusLength35mm"]
        if "FocusPosition2" in first and not pd.isna(first["FocusPosition2"]) \
                and "FocusLength35mm" in first \
                and not pd.isna(first["FocusLength35mm"]):
            fp2 = float(first["FocusPosition2"])
            fl = float(first["FocusLength35mm"])
            info["distance"] = (2 ** ((fp2 / 16 - 5) + 1)) * (fl / 1000)
        if "ShotType" in first and not pd.isna(first["ShotType"]):
            info["shot_type"] = str(first["ShotType"])
        return info

    def fin_boxes(self, dolphin_id=False):
        """全图绝对路径 -> [(x0, y0, x1, y1, cls, extra, identity), ...] (stored 像素坐标)
        extra 为叠加文字 (FinID 缩写 'F1' / DolphinID 缩写 'D1' / p=CropConf /
        c=Clearness, 空格拼接), 都没有时为 None。
        identity 为 FIN_METAINFO 行的唯一编号 (框编辑时直接定位行, 无则为 None)。
        dolphin_id=True 时只标注 DolphinID ('D1', 仅 DL/DR 鳍有),
        且不再标注 p=/c= 和部位文字 (cls 加 '_' 前缀, 只保留框颜色)。"""
        key = ("fin_boxes", dolphin_id)
        if key in self._cache:
            return self._cache[key]
        boxes = {}
        if self.fin_df.empty or "PhotoName" not in self.fin_df.columns:
            self._cache[key] = boxes
            return boxes
        need = ["XMin", "YMin", "XMax", "YMax"]
        if not all(c in self.fin_df.columns for c in need):
            self._cache[key] = boxes
            return boxes
        has_fid = "FinID" in self.fin_df.columns
        has_asp = "Aspect" in self.fin_df.columns
        has_cle = "Clearness" in self.fin_df.columns
        has_conf = "CropConf" in self.fin_df.columns
        has_dph_col = "DolphinID" in self.fin_df.columns
        has_dph = dolphin_id and has_dph_col
        has_ident = "identity" in self.fin_df.columns

        # itertuples 单次遍历代替 groupby + Series zip (数千行时快约一个数量级)
        use = ["PhotoName", "XMin", "YMin", "XMax", "YMax"]
        for c, ok in (("FinID", has_fid), ("Aspect", has_asp),
                      ("Clearness", has_cle), ("CropConf", has_conf),
                      ("DolphinID", has_dph_col), ("identity", has_ident)):
            if ok:
                use.append(c)
        for t in self.fin_df[use].itertuples(index=False):
            if pd.isna(t.PhotoName):
                continue  # groupby 原本也会跳过 NaN 键
            p = os.path.join(self.root, str(t.PhotoName))
            # 不做逐文件 isfile 检查 (大数据集每次重算要 stat 数千文件, 卡顿秒级);
            # 磁盘缺失的照片不会出现在任何分组网格里, 多出的键无害
            cls = str(t.Aspect) if has_asp else ""  # Analyse 前无 Aspect, 画无色别框
            if has_dph:  # dolphin_id 模式只标 DolphinID, 不标 FinID
                cls = "_" + cls
                dph = t.DolphinID
                extra_s = (_shorten_id(dph)
                           if dph is not None and not pd.isna(dph) else None)
            else:
                parts = []
                fid = t.FinID if has_fid else None
                if fid is not None and not pd.isna(fid):
                    parts.append(_shorten_id(fid))
                dph = t.DolphinID if has_dph_col else None
                if dph is not None and not pd.isna(dph):
                    parts.append(_shorten_id(dph))
                #conf = t.CropConf if has_conf else None
                #if conf is not None and not pd.isna(conf):
                #    parts.append("p=%.2f" % float(conf))
                #cle = t.Clearness if has_cle else None
                #if cle is not None and not pd.isna(cle):
                #    parts.append("c=%.2f" % float(cle))
                extra_s = " ".join(parts) or None
            ident = t.identity if has_ident else None
            boxes.setdefault(p, []).append(
                (int(t.XMin), int(t.YMin), int(t.XMax), int(t.YMax),
                 cls, extra_s,
                 int(ident) if ident is not None and not pd.isna(ident)
                 else None))
        self._cache[key] = boxes
        return boxes

    def fin_shot_labels(self, conf_col="CropConf"):
        """鳍图 -> 'shot_<id> clr=<Clearness> conf=<conf_col>' 叠加标签。
        conf 值取 conf_col 列, 不存在时回退 CropConf, 都没有则不标 conf
        (Fin Aspect 页传 "Aspect_Conf", 用部位分类置信度)。
        同时按绝对路径和文件名两种键收录, 以覆盖 FIN/FinIDxxx 里的副本。"""
        key = ("fin_shot_labels", conf_col)
        if key in self._cache:
            return self._cache[key]
        labels = {}
        if self.fin_df.empty or "ShotID" not in self.fin_df.columns:
            self._cache[key] = labels
            return labels
        has_cle = "Clearness" in self.fin_df.columns
        use_conf = conf_col if conf_col in self.fin_df.columns else "CropConf"
        has_conf = use_conf in self.fin_df.columns
        cles = self.fin_df["Clearness"] if has_cle else [float("nan")] * len(self.fin_df)
        confs = self.fin_df[use_conf] if has_conf else [float("nan")] * len(self.fin_df)
        for p, sid, cle, conf in zip(self.fin_df["fullpath"],
                                     self.fin_df["ShotID"], cles, confs):
            if pd.isna(sid):
                continue
            try:  # ShotID 常被读成浮点, 显示为整数
                sid = int(float(sid))
            except (ValueError, TypeError):
                pass
            text = "shot_%s" % sid
            if not pd.isna(cle):
                text += " clr=%.2f" % float(cle)
            if not pd.isna(conf):
                text += " conf=%.2f" % float(conf)
            if isinstance(p, str):
                labels[p] = text
                labels[os.path.basename(p)] = text
        self._cache[key] = labels
        return labels

    def photo_shot_labels(self):
        """原图路径 -> 'shot_<id>' 叠加标签。

        用于原图缩略图/大图查看 (Continuous Shots / Social Structure / Low Quality
        等页), 标签只来自 PHOTO_METAINFO.csv 的 ShotID 列。
        同时按绝对路径和文件名两种键收录, 以覆盖不同来源的路径形式。
        """
        key = "photo_shot_labels"
        if key in self._cache:
            return self._cache[key]
        labels = {}
        if self.photo_df.empty or "PhotoName" not in self.photo_df.columns \
                or "ShotID" not in self.photo_df.columns:
            self._cache[key] = labels
            return labels
        for name, sid in zip(self.photo_df["PhotoName"], self.photo_df["ShotID"]):
            if pd.isna(sid) or not isinstance(name, str):
                continue
            try:
                sid = int(float(sid))
            except (ValueError, TypeError):
                pass
            text = "shot_%s" % sid
            p = os.path.join(self.root, name)
            labels[p] = text
            labels[name] = text
        self._cache[key] = labels
        return labels

    def fin_best_marks(self):
        """BestInShot=True 的鳍图路径集合 (FIN_METAINFO.csv 的现成标记)。"""
        key = "fin_best_marks"
        if key in self._cache:
            return self._cache[key]
        if self.fin_df.empty or "BestInShot" not in self.fin_df.columns:
            self._cache[key] = set()
            return set()
        df = self.fin_df
        marks = df["BestInShot"].astype(str).str.lower().isin(("true", "1"))
        out = set(df.loc[marks, "fullpath"].dropna())
        self._cache[key] = out
        return out

    def mark_best_fins(self, paths):
        """把给定鳍图标记为 BestInFin=True (同一 FinID 的其它鳍自动置 False),
        写回 FIN_METAINFO.csv (自动备份); 有改动返回 True。"""
        df = self.fin_df
        mask = df["fullpath"].isin(paths) if "fullpath" in df.columns \
            else pd.Series(False, index=df.index)
        if not mask.any() and "Path" in df.columns:
            names = {os.path.basename(p) for p in paths}
            mask = df["Path"].map(lambda p: os.path.basename(str(p)) in names)
        if not mask.any():
            return False
        if "BestInFin" not in df.columns:
            df["BestInFin"] = False
        # 每个 FinID 只保留一个最佳: 先清掉被标记鳍同 FinID 其它鳍的标记
        fids = set(df.loc[mask, "FinID"].dropna())
        same = df["FinID"].isin(fids)
        df.loc[same, "BestInFin"] = False
        df.loc[mask, "BestInFin"] = True
        self._save_csv(df, "FIN_METAINFO.csv")
        return True

    def fin_best_in_fin_marks(self):
        """BestInFin=True 的鳍图路径集合 (每个 FinID 的最佳鳍)。"""
        key = "fin_best_in_fin_marks"
        if key in self._cache:
            return self._cache[key]
        if self.fin_df.empty or "BestInFin" not in self.fin_df.columns:
            self._cache[key] = set()
            return set()
        df = self.fin_df
        marks = df["BestInFin"].astype(str).str.lower().isin(("true", "1"))
        out = set(df.loc[marks, "fullpath"].dropna())
        self._cache[key] = out
        return out

    def fin_clear_marks(self):
        """Clear==1 (Clear) 的鳍图路径集合; 供 Review 页 "Clear" 筛选复选框。"""
        key = "fin_clear_marks"
        if key in self._cache:
            return self._cache[key]
        if self.fin_df.empty or "Clear" not in self.fin_df.columns:
            self._cache[key] = set()
            return set()
        df = self.fin_df
        marks = df["Clear"].astype(str).str.lower().isin(("true", "1"))
        out = set(df.loc[marks, "fullpath"].dropna())
        self._cache[key] = out
        return out

    #  Fin Aspect 鳍侧分组
    def aspects(self):
        groups = {label: [] for label in ASPECT_LABELS.values()}  # 空组也列出, 作为拖放目标
        if self.fin_df.empty or "fullpath" not in self.fin_df.columns \
                or "Aspect" not in self.fin_df.columns:
            # Analyse Fin 之前没有 Aspect 列, 只保留空组作为拖放目标
            return groups
        df = self.fin_df.dropna(subset=["fullpath"])
        for cls, g in df.groupby("Aspect"):
            label = ASPECT_LABELS.get(cls, str(cls))
            sorted_g = g.sort_values(by="PhotoName")
            groups.setdefault(label, []).extend(sorted_g["fullpath"])
        return groups

    # FID 模糊分组: 依据 fin_df["clear"] 列 (True=Clear, False=Blurd)
    def blur(self):
        groups = {"Blur": [], "Clear": []}
        if self.fin_df.empty or "fullpath" not in self.fin_df.columns:
            return groups
        for val, g in self.fin_df.groupby("Clear", dropna=False):
            key = "Clear" if val else "Blur"
            sorted_g = g.sort_values(by="ShotID")
            groups[key].extend(sorted_g["fullpath"])
        return groups

    #  FinID 分组
    def fin_ids(self):
        groups = {}
        if self.fin_df.empty or "FinID" not in self.fin_df.columns:
            return groups
        for fid, g in self.fin_df.dropna(subset=["FinID"]).groupby("FinID", sort=True):
            sorted_g = g.sort_values(by="Path")
            groups[fid] = list(sorted_g["fullpath"])
        return groups

    def rename_fin_ids(self):
        """把所有 FinID 重新编号为 Fin001..FinNNN (N=非空 FinID 数量),
        保持原排序顺序; 写回 FIN_METAINFO.csv 并返回 old->new 映射。"""
        df = self.fin_df
        if df.empty or "FinID" not in df.columns:
            return {}
        old_ids = [v for v in df["FinID"].dropna().unique() if v != "0"]
        if not old_ids:
            return {}
        # 统一按数值排序, 混合字符串/浮点时尽量按数值
        def num_key(x):
            try:
                return float(x[3:]) if isinstance(x, str) and x.startswith("Fin") \
                    else float(x)
            except (TypeError, ValueError):
                return float("inf")
        old_ids_sorted = sorted(old_ids, key=num_key)
        mapping = {old: "Fin%03d" % (i + 1)
                   for i, old in enumerate(old_ids_sorted)}
        df["FinID"] = df["FinID"].map(
            lambda x: mapping.get(x, x))
        self._save_csv(df, "FIN_METAINFO.csv")
        return mapping

    def rename_dolphin_ids(self):
        """把所有 DolphinID 重新编号为 Dph001..DphN (N=当前 DolphinID 数量),
        保持原排序顺序; 写回 FIN_METAINFO.csv 并返回映射。"""
        df = self.fin_df
        if df.empty or "DolphinID" not in df.columns:
            return {}
        old_names = [str(v) for v in df["DolphinID"].dropna().unique()]
        if not old_names:
            return {}

        def num_key(n):
            m = re.match(r"Dph(\d+)$", n)
            return int(m.group(1)) if m else float("inf")

        old_names_sorted = sorted(old_names, key=num_key)
        mapping = {old: "Dph%03d" % (i + 1)
                   for i, old in enumerate(old_names_sorted)}
        df["DolphinID"] = df["DolphinID"].map(
            lambda x: mapping.get(str(x), x))
        self._save_csv(df, "FIN_METAINFO.csv")
        return mapping

    def apply_dolphin_order(self, order):
        """按给定顺序把所有 DolphinID 重新编号为 Dph001..DphN。

        order: DolphinID 列表 (通常来自 Overview 网格的显示顺序)。
        新编号按列表顺序分配。order 以数据实际存在的名字为准净化:
        列表里已不存在于数据的名字 (如旧网格的过期条目) 直接丢弃
        (否则白占编号造成断号); 数据中缺少的新名字按
        self.dolphins() 顺序补到末尾。最终映射覆盖数据中全部名字,
        结果必为连续 Dph001..DphN。写回 FIN_METAINFO.csv 并清空
        相关缓存。
        """
        if not order:
            return {}
        df = self.fin_df
        if df.empty or "DolphinID" not in df.columns:
            return {}
        # 先落实 dolphins(): 未配对鳍可能在此自动获得新 DolphinID
        # (并写回), 之后数据中的名字集合才是完整且最终的
        canonical = [name for name, *_ in self.dolphins()]
        data_names = set(str(v) for v in df["DolphinID"].dropna().unique())

        def _num(n):
            m = re.match(r"Dph(\d+)$", n)
            return (0, int(m.group(1))) if m else (1, n)

        # 权威名字表: dolphins() 顺序优先, 数据里其余名字按编号补在末尾
        canonical = list(dict.fromkeys(canonical + sorted(data_names, key=_num)))
        # 只保留 order 中真实存在的名字 (去重, 保持相对顺序)
        kept, seen = [], set()
        for n in order:
            n = str(n)
            if n in data_names and n not in seen:
                kept.append(n)
                seen.add(n)
        kept += [n for n in canonical if n not in seen]
        mapping = {old: "Dph%03d" % (i + 1) for i, old in enumerate(kept)}
        df["DolphinID"] = df["DolphinID"].map(
            lambda x: mapping.get(str(x), x))
        self._save_csv(df, "FIN_METAINFO.csv")
        self._invalidate_cache()
        return mapping

    # 社会结构: 整组连拍 (按 ShotID) 内出现多于一个 DolphinID 的 shot, 若多个
    #    shot 出现同一组 DolphinID (集合完全相同) 则并入同一组;
    #    组名 <前缀>001, 前缀取组内 shot 的 ShotType (MCP>SYNC>NN 优先级,
    #    无有效 ShotType 回退 NN); 组内只收同一张原图含多个 DolphinID 鳍的图;
    #    组名写回 PHOTO_METAINFO.csv & FIN_METAINFO.csv 的 SocialStructure 列
    #    (须在 ds.dolphins() 分配 DolphinID 列之后调用)
    def social(self):
        key = "social"
        if key in self._cache:
            return self._cache[key]
        df = self.fin_df
        if df.empty or "DolphinID" not in df.columns \
                or "PhotoName" not in df.columns \
                or "ShotID" not in df.columns:
            self._save_social({})  # 无海豚配对时清空已保存的 SocialStructure 列
            self._cache[key] = {}
            return {}
        sub = df.dropna(subset=["DolphinID", "PhotoName", "ShotID"])

        def shot_num(sid):
            try:
                return float(sid)
            except (TypeError, ValueError):
                return float("inf")

        # ShotID -> 该连拍照片中出现的有效 ShotType 集合 (组命名用)
        shot_types = {}
        if "ShotType" in self.photo_df.columns:
            for sid, t in zip(self.photo_df["ShotID"],
                              self.photo_df["ShotType"]):
                t = "" if pd.isna(t) else str(t).strip()
                if t in SHOT_TYPE_PRIORITY:
                    shot_types.setdefault(_sid_key(sid), set()).add(t)

        # ShotID -> 整组连拍内出现的 DolphinID 集合 (只留多海豚的连拍)
        members = {}  # ShotID -> set(DolphinID)
        for sid, g in sub.groupby("ShotID"):
            ids = set(g["DolphinID"].astype(str))
            if len(ids) >= 2:
                members[sid] = ids
        if not members:
            self._save_social({})
            self._cache[key] = {}
            return {}
        # 同一 DolphinID 集合的多个连拍并入同一组
        by_ids = {}  # frozenset(DolphinID) -> [ShotID]
        for sid, ids in members.items():
            by_ids.setdefault(frozenset(ids), []).append(sid)
        # 组排序: DolphinID 数降序, 同数按最小 ShotID 升序
        def group_key(item):
            ids, sids = item
            return (-len(ids), min(shot_num(s) for s in sids))

        groups = {}
        self.social_tooltips = {}
        img_group = {}  # PhotoName -> NN 组名
        formed = []  # (DolphinID 集合, shot 列表, 组内原图, ShotType 前缀)
        for ids, sids in sorted(by_ids.items(), key=group_key):
            # 组内仍只收同一张原图里含多个海豚 (>=2 个 DolphinID) 鳍的图
            multi = []
            for sid in sorted(sids, key=shot_num):
                g = sub[sub["ShotID"] == sid]
                per_img = g.groupby("PhotoName")["DolphinID"].nunique()
                multi.extend(per_img[per_img >= 2].index)
            if multi:
                types = set()
                for sid in sids:
                    types |= shot_types.get(_sid_key(sid), set())
                # 前缀取组内优先级最高的有效 ShotType (MCP>SYNC>NN), 无则 NN
                prefix = min(types, key=lambda t: SHOT_TYPE_PRIORITY[t]) \
                    if types else "NN"
                formed.append((ids, sids, multi, prefix))
        # 排序: ShotType 优先级 (MCP>SYNC>NN), 同类型内 DolphinID 数降序、
        # 最小 ShotID 升序
        formed.sort(key=lambda t: (SHOT_TYPE_PRIORITY[t[3]], -len(t[0]),
                                   min(shot_num(s) for s in t[1])))
        counters = {}  # prefix -> 已命名组数 (各前缀从 001 起编号)
        for ids, sids, multi, prefix in formed:
            n = counters[prefix] = counters.get(prefix, 0) + 1
            name = "%s%03d" % (prefix, n)
            sid_disp = []
            for s in sorted(sids, key=shot_num):  # ShotID 常读成浮点, 显示整数
                try:
                    sid_disp.append(str(int(float(s))))
                except (ValueError, TypeError):
                    sid_disp.append(str(s))
            self.social_tooltips[name] = "shots %s 海豚: %s" % (
                ",".join(sid_disp), ",".join(sorted(ids)))
            img_group.update({o: name for o in multi})
            groups[name] = [os.path.join(self.root, o) for o in multi
                            if os.path.isfile(os.path.join(self.root, o))]
        self._save_social(img_group)
        self._cache[key] = groups
        return groups

    def _save_social(self, img_group):
        """把 NN 组名写回 PHOTO_METAINFO.csv 和 FIN_METAINFO.csv 的
        SocialStructure 列 (鳍图按所属原图取组名; 不在任何组的为空);
        内容不变时不写盘。"""
        if not self.photo_df.empty and "PhotoName" in self.photo_df.columns:
            col = self.photo_df["PhotoName"].map(img_group)
            old = self.photo_df["SocialStructure"] \
                if "SocialStructure" in self.photo_df.columns else None
            if old is None or not old.fillna("").astype(str) \
                    .equals(col.fillna("").astype(str)):
                self.photo_df["SocialStructure"] = col
                self._save_csv(self.photo_df, "PHOTO_METAINFO.csv")
        if not self.fin_df.empty and "PhotoName" in self.fin_df.columns:
            col = self.fin_df["PhotoName"].map(img_group)
            old = self.fin_df["SocialStructure"] \
                if "SocialStructure" in self.fin_df.columns else None
            if old is None or not old.fillna("").astype(str) \
                    .equals(col.fillna("").astype(str)):
                self.fin_df["SocialStructure"] = col
                self._save_csv(self.fin_df, "FIN_METAINFO.csv")

    def dolphin_social_map(self):
        """返回 {DolphinID: SocialStructure 标签}。
        对每只海豚取 FIN_METAINFO 中该海豚所有鳍图的非空 SocialStructure 唯一值;
        单一值直接返回, 多个值用逗号拼接, 无值返回空字符串。
        """
        df = self.fin_df
        if df.empty or "DolphinID" not in df.columns \
                or "SocialStructure" not in df.columns:
            return {}
        sub = df.dropna(subset=["DolphinID"])
        out = {}
        for dph, g in sub.groupby("DolphinID"):
            vals = [str(v).strip() for v in g["SocialStructure"].dropna().unique()
                    if str(v).strip()]
            out[str(dph)] = ", ".join(sorted(vals)) if vals else ""
        return out

    def _ensure_matrices(self):
        """惰性加载 (只一次) FIN_SIMILARITY.npy / FIN_CONNECTION.npy 为实例成员,
        与 fin_df 行对齐。首次只有 FIN_SIMILARITY 时, 复制 baseline 作为可编辑的
        CONNECTION。shape 与 fin_df 行数不符 (或文件缺失) 时对应成员为 None。
        返回 self.connection_matrix (各读取方的消费对象)。"""
        if self._mat_loaded:
            return self.connection_matrix
        self._mat_loaded = True
        conn_file = os.path.join(self.meta_dir, "FIN_CONNECTION.npy")
        sim_file = os.path.join(self.meta_dir, "FIN_SIMILARITY.npy")
        feat_file = os.path.join(self.meta_dir, "FIN_DEEPFEATURES.npy")
        if not os.path.isfile(conn_file) and os.path.isfile(sim_file):
            # 首次使用: 复制 baseline 作为可编辑的 CONNECTION
            shutil.copy2(sim_file, conn_file)
        n = len(self.fin_df)
        sim = self._load_matrix(sim_file, n)
        conn = self._load_matrix(conn_file, n)
        if sim is None and conn is None:
            return None
        feats = None
        if os.path.isfile(feat_file):
            try:
                f = np.load(feat_file, mmap_mode="r")
                if f.shape[0] == n:
                    feats = np.asarray(f, dtype=np.float32)
            except Exception:
                feats = None
        self._mat_cap = max(64, n + max(64, n // 4))
        self._mat_n = n
        self._sim_res = self._padded(sim, self._mat_cap)
        self._conn_res = self._padded(conn, self._mat_cap) \
            if conn is not None else None
        if feats is not None:
            self._feat_res = np.zeros(
                (self._mat_cap, feats.shape[1]), dtype=np.float32)
            self._feat_res[:n] = feats
        else:
            self._feat_res = None
        self.similarity_matrix = self._sim_res
        self.connection_matrix = self._conn_res
        return self.connection_matrix

    @staticmethod
    def _load_matrix(path, n):
        """读 SIMILARITY/CONNECTION npy 并校验行数 == n, 返回 SIM_DT
        (float16) 数组; 缺失/失步返回 None。旧 dtype 文件在载入时转换。"""
        if not os.path.isfile(path):
            return None
        try:
            m = np.load(path, mmap_mode="r")
            if m.shape[0] != n:
                return None
            return np.asarray(m, dtype=SIM_DT)
        except Exception:
            return None

    @staticmethod
    def _padded(m, cap):
        """把 (n, n) 矩阵拷入 (cap, cap) 零填充 SIM_DT 常驻数组。"""
        out = np.zeros((cap, cap), dtype=SIM_DT)
        n = m.shape[0]
        out[:n, :n] = m
        return out

    def _load_feat_row(self, cap, feat_file, i):
        """读特征文件为 (cap, d) float32 常驻数组 (前 i 行有效);
        行数失步或读失败返回 None。"""
        try:
            f = np.load(feat_file, mmap_mode="r")
            if f.shape[0] != i:
                return None
            out = np.zeros((cap, f.shape[1]), dtype=np.float32)
            out[:i] = f
            return out
        except Exception:
            return None

    def similar_fins(self, group, threshold=0.2):
        """与当前 FinID 两两相似度 > threshold 的其它个体鳍图 (同 aspect)。
        只比较、只返回 BestInShot 标记的鳍图。
        返回 (paths, labels): 按相似度降序, labels = 'Fin001 sim=0.83'。"""
        key = ("similar_fins", group, threshold)
        if key in self._cache:
            return self._cache[key]
        df = self.fin_df
        m = re.match(r"^(Fin\d+)$", group or "")
        sim = self._ensure_matrices()
        if not m or df.empty or "FinID" not in df.columns or sim is None:
            self._cache[key] = ([], {})
            return [], {}
        fid = m.group(1)
        if "BestInShot" in df.columns:
            marked = df["BestInShot"].astype(str).str.lower() \
                .isin(("true", "1")).to_numpy()
        else:
            marked = np.ones(len(df), dtype=bool)  # 无标记列时不过滤
        fids = df["FinID"].to_numpy()
        cur = np.where((fids == fid) & marked)[0]
        if not len(cur):
            self._cache[key] = ([], {})
            return [], {}
        # 常驻矩阵是零填充的 (cap,cap), cap = n + max(64, n//4) > n;
        # 取有效 (n,n) 区, 否则整行读取长度 cap 会与 (n,) 数组广播失败
        sim = sim[:len(df), :len(df)]
        # 每个鳍与当前组最佳鳍的最大相似度 (只比较同 aspect 的行)
        best = np.full(len(df), -1.0)
        cls = df["Aspect"].to_numpy() if "Aspect" in df.columns else None
        for i in cur:
            row = sim[i]
            if cls is not None:
                row = np.where(cls == cls[i], row, -1.0)
            best = np.maximum(best, row)
        paths, labels = [], {}
        for j in np.argsort(-best):
            if best[j] <= threshold:
                break
            if not marked[j]:  # 只显示 BestInShot 标记的鳍图
                continue
            ofid = fids[j]
            if ofid == fid or pd.isna(ofid) or ofid == "0":
                continue
            p = df["fullpath"].iloc[j]
            if not isinstance(p, str):
                continue
            paths.append(p)
            labels[p] = "%s sim=%.2f" % (ofid, best[j])
        self._cache[key] = (paths, labels)
        return paths, labels

    #  代表图选择: BestInFin > BestInShot > 最清晰 (Overview/海豚页/候选栏共用)
    @staticmethod
    def _rep_fin_row(g):
        """从一组鳍行 (fin_df 子集, 非空) 中选代表图行:
        BestInFin 标记优先, 其次 BestInShot 标记, 再取 Clearness 最高,
        最后回退首行。"""
        if "BestInFin" in g.columns:
            m = g["BestInFin"].astype(str).str.lower().isin(("true", "1"))
            if m.any():
                g = g[m]
            elif "BestInShot" in g.columns:
                m = g["BestInShot"].astype(str).str.lower().isin(("true", "1"))
                if m.any():
                    g = g[m]
        elif "BestInShot" in g.columns:
            m = g["BestInShot"].astype(str).str.lower().isin(("true", "1"))
            if m.any():
                g = g[m]
        if "Clearness" in g.columns and g["Clearness"].notna().any():
            return g.loc[g["Clearness"].idxmax()]  # 最清晰的一张
        return g.iloc[0]

    def _rep_pos(self, mask):
        """布尔 mask (对齐 fin_df 行) 内代表鳍的行位置 (位置对齐相似度矩阵)。
        代表鳍按 _rep_fin_row 规则选; mask 为空返回 None。"""
        g = self.fin_df[mask]
        if g.empty:
            return None
        row = self._rep_fin_row(g)
        i = g.index.get_loc(row.name)
        return int(np.flatnonzero(mask)[i])

    #  FinID 总览: 每个个体一张代表鳍图
    def fin_id_previews(self):
        """返回 (paths, labels): 每个 FinID 一张代表图 + 'Fin001 (n)' 角标。
        代表图按 _rep_fin_row 规则选 (BestInFin > BestInShot > 最清晰)。"""
        df = self.fin_df
        if df.empty or "FinID" not in df.columns \
                or "fullpath" not in df.columns:
            return [], {}
        paths, labels = [], {}
        for fid, g in df.dropna(subset=["FinID"]).groupby("FinID", sort=True):
            if fid == "0":
                continue  # 0 = 未分类
            n = len(g)  # 角标数量按全部鳍图计, 不受标记筛选影响
            rep = self._rep_fin_row(g)
            p = rep["fullpath"]
            paths.append(p)
            labels[p] = "%s (%d)" % (fid, n)
        return paths, labels

    def fin_id_representatives(self):
        """FinID -> (代表鳍图 fullpath, DolphinID 或 None, 鳍数)。
        代表图按 _rep_fin_row 规则选 (BestInFin > BestInShot > 最清晰);
        排除 "0" 未分类。供 Fin ID 页 Match 模式 "0" 组的拖放目标网格
        (读一次缓存, 任何写回 CSV 的操作会清空缓存)。"""
        key = "fin_id_representatives"
        if key in self._cache:
            return self._cache[key]
        out = {}
        df = self.fin_df
        if not df.empty and "FinID" in df.columns \
                and "fullpath" in df.columns:
            keys = df["FinID"].map(self._fid_key)
            sub = df[keys.notna() & (keys != "0")].copy()
            sub["_fid"] = keys[sub.index]
            for fid, g in sub.groupby("_fid", sort=True):
                rep = self._rep_fin_row(g)
                p = rep["fullpath"]
                if not isinstance(p, str):
                    continue
                dph = rep["DolphinID"] if "DolphinID" in g.columns else None
                out[fid] = (p, None if pd.isna(dph) else str(dph), len(g))
        self._cache[key] = out
        return out

    #  统计: FinID 鳍图数分布 / 部位占比
    def fin_id_counts(self):
        """[(label, clear_count, blur_count)]: 每个 FinID 的鳍图数,
        按总数降序 (同数按编号升序); 不含未分类 FinID。
        Clear=True 在下, Clear=False 在上。"""
        if self.fin_df.empty or "FinID" not in self.fin_df.columns:
            return []
        df = self.fin_df.dropna(subset=["FinID"]).copy()
        df = df[df["FinID"] != "0"]
        if "Clear" not in df.columns:
            df["Clear"] = False
        clear_mask = df["Clear"].astype(str).str.lower().isin(("true", "1"))
        df["_is_clear"] = clear_mask
        counts = df.groupby("FinID").agg(
            clear=("_is_clear", "sum"),
            total=("FinID", "size")
        ).astype(int)
        counts["blur"] = counts["total"] - counts["clear"]

        def num(fid):
            try:
                return int(fid[3:]) if isinstance(fid, str) and fid.startswith("Fin") \
                    else float(fid)
            except (TypeError, ValueError):
                return float("inf")
        return [(fid, int(row["clear"]), int(row["blur"]))
                for fid, row in sorted(
                    counts.iterrows(),
                    key=lambda item: (-(item[1]["clear"] + item[1]["blur"]),
                                      num(item[0])))]

    def fin_id_shot_counts(self):
        """[(label, dl_shots, dr_shots, misc_shots)]: 每个 FinID 在
        DL/DR/MISC 上出现的不同 shot 数, 按总数降序; 不含未分类 FinID。"""
        if self.fin_df.empty or "FinID" not in self.fin_df.columns \
                or "ShotID" not in self.fin_df.columns \
                or "Aspect" not in self.fin_df.columns:
            return []
        df = self.fin_df.dropna(subset=["FinID", "ShotID", "Aspect"])
        df = df[df["FinID"] != "0"]
        counts = df.groupby(["FinID", "Aspect"])["ShotID"].nunique().unstack(
            fill_value=0)
        counts = counts.reindex(columns=["DL", "DR", "MISC"], fill_value=0)
        counts["total"] = counts["DL"] + counts["DR"] + counts["MISC"]
        counts = counts.sort_values("total", ascending=False).drop(
            columns="total")
        def num(fid):
            try:
                return int(fid[3:]) if isinstance(fid, str) and fid.startswith("Fin") \
                    else float(fid)
            except (TypeError, ValueError):
                return float("inf")
        return [(fid, int(row["DL"]), int(row["DR"]), int(row["MISC"]))
                for fid, row in sorted(counts.iterrows(),
                                       key=lambda item: (-item[1].sum(),
                                                         num(item[0])))]

    def aspect_counts(self):
        """[(label, count)]: 各部位类别的鳍图数。"""
        if self.fin_df.empty or "Aspect" not in self.fin_df.columns:
            return []
        return [(ASPECT_LABELS.get(c, str(c)), int(n))
                for c, n in self.fin_df.groupby("Aspect").size().items()]

    def clearness_values(self):
        """返回所有非空 Clearness 数值列表 (供统计页绘制直方图)。"""
        if self.fin_df.empty or "Clearness" not in self.fin_df.columns:
            return []
        return self.fin_df["Clearness"].dropna().astype(float).tolist()

    def dolphin_shot_counts(self):
        """[(DolphinID, dl_shots, dr_shots, misc_shots)]: 每只海豚在
        DL/DR/MISC 上出现的不同 shot 数, 按 DL+DR+MISC 总数降序; 不含空海豚。"""
        if self.fin_df.empty or "DolphinID" not in self.fin_df.columns \
                or "ShotID" not in self.fin_df.columns \
                or "Aspect" not in self.fin_df.columns:
            return []
        df = self.fin_df.dropna(subset=["DolphinID", "ShotID", "Aspect"])
        df = df[df["Aspect"].isin(["DL", "DR", "MISC"])]
        counts = df.groupby(["DolphinID", "Aspect"])["ShotID"].nunique().unstack(
            fill_value=0)
        counts = counts.reindex(columns=["DL", "DR", "MISC"], fill_value=0)
        counts["total"] = counts["DL"] + counts["DR"] + counts["MISC"]
        counts = counts.sort_values("total", ascending=False).drop(
            columns="total")
        return [(str(name), int(row["DL"]), int(row["DR"]), int(row["MISC"]))
                for name, row in counts.iterrows()]

    def social_network_data(self):
        """返回社会结构网络图数据。

        Returns
        -------
        (nodes, edges, node_counts) :
            nodes   : list[str] — DolphinID 列表（按出现 shot 数降序）
            edges   : list[(u, v, weight)] — 两海豚共同出现的不同 ShotID 数量
            node_counts : dict[DolphinID, int] — 每只海豚出现的不同 ShotID 数
        """
        if self.fin_df.empty or "DolphinID" not in self.fin_df.columns \
                or "ShotID" not in self.fin_df.columns:
            return [], [], {}
        df = self.fin_df.dropna(subset=["DolphinID", "ShotID"])
        # 每 ShotID 出现的 DolphinID 集合
        shot_dphs = df.groupby("ShotID")["DolphinID"].apply(
            lambda s: set(s.astype(str)))
        # 节点出现次数
        node_counts = df.groupby("DolphinID")["ShotID"].nunique().to_dict()
        node_counts = {str(k): int(v) for k, v in node_counts.items()}
        # 共同出现计数
        pair_counts = {}
        for dphs in shot_dphs:
            dphs = sorted(dphs)
            if len(dphs) < 2:
                continue
            for i in range(len(dphs)):
                for j in range(i + 1, len(dphs)):
                    pair_counts[(dphs[i], dphs[j])] = \
                        pair_counts.get((dphs[i], dphs[j]), 0) + 1
        edges = [(u, v, w) for (u, v), w in pair_counts.items()]
        nodes = sorted(node_counts.keys(),
                       key=lambda d: (-node_counts[d], d))
        return nodes, edges, node_counts

    def relationship_order(self):
        """Return DolphinIDs ordered by a heavy Hamiltonian path in the
        social network: vertices are dolphins, edge weight = number of
        co-occurring shots. Isolated dolphins (degree 0) are not part of
        the path and are appended at the end in their original order.
        For m <= 12 connected dolphins the optimal path is found by DP;
        for larger m a greedy insertion + 2-opt heuristic is used.
        """
        nodes, edges, _ = self.social_network_data()
        if not nodes:
            return [d[0] for d in self.dolphins()]
        idx = {n: i for i, n in enumerate(nodes)}
        n = len(nodes)
        W = np.zeros((n, n), dtype=float)
        degree = [0] * n
        for u, v, w in edges:
            iu, iv = idx.get(u), idx.get(v)
            if iu is not None and iv is not None:
                W[iu, iv] = W[iv, iu] = float(w)
                degree[iu] += 1
                degree[iv] += 1
        connected_nodes = [nodes[i] for i in range(n) if degree[i] > 0]
        isolated_nodes = [nodes[i] for i in range(n) if degree[i] == 0]
        if not connected_nodes:
            return [d[0] for d in self.dolphins()]
        sub_idx = {name: k for k, name in enumerate(connected_nodes)}
        m = len(connected_nodes)
        W_sub = np.zeros((m, m), dtype=float)
        for u, v, w in edges:
            iu, iv = sub_idx.get(u), sub_idx.get(v)
            if iu is not None and iv is not None:
                W_sub[iu, iv] = W_sub[iv, iu] = float(w)
        if m <= 12:
            order_idx = self._max_hamiltonian_path_exact(W_sub)
        else:
            order_idx = self._max_hamiltonian_path_heuristic(W_sub)
        connected_ordered = [connected_nodes[i] for i in order_idx]
        ordered = connected_ordered + isolated_nodes
        # Append any empty/hand-created dolphins not present in the network
        seen = set(ordered)
        for name, *_ in self.dolphins():
            if name not in seen:
                ordered.append(name)
        return ordered

    @staticmethod
    def _max_hamiltonian_path_exact(W):
        """Held-Karp DP for the maximum-weight Hamiltonian path."""
        n = W.shape[0]
        if n == 0:
            return []
        if n == 1:
            return [0]
        N = 1 << n
        neg = -np.inf
        dp = np.full((N, n), neg)
        for i in range(n):
            dp[1 << i, i] = 0.0
        for mask in range(N):
            if not (mask & (mask - 1)):
                continue
            for j in range(n):
                if not (mask & (1 << j)):
                    continue
                prev = mask ^ (1 << j)
                best = neg
                for i in range(n):
                    if i == j or not (prev & (1 << i)):
                        continue
                    val = dp[prev, i]
                    if val == neg:
                        continue
                    cand = val + W[i, j]
                    if cand > best:
                        best = cand
                dp[mask, j] = best
        full = N - 1
        end = int(np.argmax(dp[full]))
        order = [end]
        mask = full
        while mask & (mask - 1):
            j = order[-1]
            prev = mask ^ (1 << j)
            best_i, best_val = -1, neg
            for i in range(n):
                if not (prev & (1 << i)):
                    continue
                val = dp[prev, i]
                if val == neg:
                    continue
                cand = val + W[i, j]
                if cand > best_val:
                    best_val, best_i = cand, i
            if best_i < 0:
                break
            order.append(best_i)
            mask = prev
        order.reverse()
        return order

    @staticmethod
    def _max_hamiltonian_path_heuristic(W):
        """Greedy insertion followed by 2-opt local search."""
        n = W.shape[0]
        if n <= 2:
            return list(range(n))
        # Start from the heaviest edge
        best = (-1, 0, 1)
        for i in range(n):
            for j in range(i + 1, n):
                if W[i, j] > best[0]:
                    best = (W[i, j], i, j)
        path = [best[1], best[2]]
        visited = set(path)
        while len(path) < n:
            best_insert = (-1, None, 0)  # (gain, node, pos)
            for x in range(n):
                if x in visited:
                    continue
                # prepend
                gain = W[x, path[0]]
                best_pos = 0
                # insert between path[k] and path[k+1]
                for k in range(len(path) - 1):
                    g = W[path[k], x] + W[x, path[k + 1]] - W[path[k], path[k + 1]]
                    if g > gain:
                        gain = g
                        best_pos = k + 1
                # append
                g = W[path[-1], x]
                if g > gain:
                    gain = g
                    best_pos = len(path)
                if gain > best_insert[0]:
                    best_insert = (gain, x, best_pos)
            _, x, pos = best_insert
            path.insert(pos, x)
            visited.add(x)
        # 2-opt improvement
        def _delta(a, b):
            if a == 0 and b == n - 1:
                return 0.0
            if a == 0:
                return W[path[0], path[b + 1]] - W[path[b], path[b + 1]]
            if b == n - 1:
                return W[path[a - 1], path[b]] - W[path[a - 1], path[a]]
            return (W[path[a - 1], path[b]] + W[path[a], path[b + 1]]
                    - W[path[a - 1], path[a]] - W[path[b], path[b + 1]])
        improved = True
        while improved:
            improved = False
            for a in range(n - 1):
                for b in range(a + 1, n):
                    d = _delta(a, b)
                    if d > 1e-9:
                        path[a:b + 1] = reversed(path[a:b + 1])
                        improved = True
                        break
                if improved:
                    break
        return path

    def traffic_data(self):
        """返回 Traffic 图数据: (datetimes, dph_counts, distances)。

        按 ShotID 聚合:
        - datetimes: 该 shot 第一张照片的 Datetimesec 解析为 datetime。
        - dph_counts: 该 shot 在 FIN_METAINFO 中出现的不重复 DolphinID 数。
        - distances:  该 shot 第一张照片的估算距离
                      (2^((FocusPosition2/16-5)+1) * FocusLength35mm/1000)。
        三个列表均已按 datetimes 升序排列。
        """
        if self.photo_df.empty or "ShotID" not in self.photo_df.columns \
                or "Datetimesec" not in self.photo_df.columns:
            return [], [], []
        photo = self.photo_df.copy()
        photo["ShotID"] = photo["ShotID"].astype(str)
        # 每 shot 取第一张照片的 Datetimesec / 焦距信息
        first = photo.groupby("ShotID", sort=False).first().reset_index()
        first["datetime"] = pd.to_datetime(
            first["Datetimesec"], format="%Y:%m:%d %H:%M:%S.%f", errors="coerce")
        # 计算距离
        def _dist(row):
            if "FocusPosition2" not in row or "FocusLength35mm" not in row:
                return None
            fp2, fl = row["FocusPosition2"], row["FocusLength35mm"]
            if pd.isna(fp2) or pd.isna(fl):
                return None
            try:
                return (2 ** ((float(fp2) / 16 - 5) + 1)) * (float(fl) / 1000)
            except Exception:
                return None
        first["distance"] = first.apply(_dist, axis=1)

        # 每 shot 的 DolphinID 数
        dph_counts = {}
        if not self.fin_df.empty and "ShotID" in self.fin_df.columns \
                and "DolphinID" in self.fin_df.columns:
            df = self.fin_df.dropna(subset=["ShotID", "DolphinID"])
            df["ShotID"] = df["ShotID"].astype(str)
            dph_counts = df.groupby("ShotID")["DolphinID"].nunique().to_dict()

        first["dph_count"] = first["ShotID"].map(dph_counts).fillna(0).astype(int)
        first = first.dropna(subset=["datetime"]).sort_values("datetime")
        return (
            first["datetime"].tolist(),
            first["dph_count"].tolist(),
            first["distance"].tolist(),
        )

    def timeline_data(self):
        """返回 Time Line 图数据: (dph_ids, intervals)。

        对每只海豚, 收集它出现的所有 ShotID, 并取每 shot 的时间区间
        (min Datetimesec -> max Datetimesec)。
        dph_ids 按每只海豚的最早出现时间排序;
        intervals: dict[DolphinID, list[(start_datetime, end_datetime)]]。
        """
        if self.photo_df.empty or "ShotID" not in self.photo_df.columns \
                or "Datetimesec" not in self.photo_df.columns \
                or self.fin_df.empty or "DolphinID" not in self.fin_df.columns \
                or "ShotID" not in self.fin_df.columns:
            return [], {}
        photo = self.photo_df.copy()
        photo["ShotID"] = photo["ShotID"].astype(str)
        photo["datetime"] = pd.to_datetime(
            photo["Datetimesec"], format="%Y:%m:%d %H:%M:%S.%f",
            errors="coerce")
        photo = photo.dropna(subset=["datetime"])
        if photo.empty:
            return [], {}
        # 每 shot 的时间区间, 最短保留 0.02 分钟以便在图上可见
        min_dur = pd.Timedelta(minutes=0.02)
        shot_times = photo.groupby("ShotID")["datetime"].agg(["min", "max"])
        shot_times.columns = ["start", "end"]
        too_short = (shot_times["end"] - shot_times["start"]) < min_dur
        shot_times.loc[too_short, "end"] = \
            shot_times.loc[too_short, "start"] + min_dur

        df = self.fin_df.dropna(subset=["DolphinID", "ShotID"])
        df["ShotID"] = df["ShotID"].astype(str)
        intervals = {}
        first_time = {}
        for dph, g in df.groupby("DolphinID"):
            dph = str(dph)
            shots = set(g["ShotID"].astype(str))
            ivs = []
            for sid in shots:
                if sid not in shot_times.index:
                    continue
                start = shot_times.at[sid, "start"]
                end = shot_times.at[sid, "end"]
                ivs.append((start, end))
            if ivs:
                ivs.sort()
                intervals[dph] = ivs
                first_time[dph] = min(s for s, _ in ivs)
        dph_ids = sorted(intervals.keys(), key=lambda d: (first_time[d], d))
        return dph_ids, intervals

    def low_quality_photos(self):
        """返回所有属于 "Low Quality" 的原始照片绝对路径。

        逻辑与 Step6a_export_database.export_low_quality_images 一致:
        - PHOTO_METAINFO 中有、但 FIN_METAINFO 中没有任何鳍框的照片;
        - 或有鳍框, 但没有任何一条鳍同时满足 DolphinID 非空且 Clear==True 的照片。
        返回路径按文件名排序, 只返回磁盘上存在的文件。
        """
        low = set()
        note_photos = set()
        misc_photos = set()
        bird_photos = set()
        if self.photo_df is not None and not self.photo_df.empty:
            all_photos = set(self.photo_df["PhotoName"])
            if "ShotType" in self.photo_df.columns:
                note_photos = set(self.photo_df.query("ShotType=='NOTE'")['PhotoName'])
                misc_photos = set(self.photo_df.query("ShotType=='MISC'")['PhotoName'])
                bird_photos = set(self.photo_df.query("ShotType=='SEABIRD'")['PhotoName'])
        else:
            print("Miss valid PHOTO_METAINFO.csv")
        if not self.fin_df.empty and "PhotoName" in self.fin_df.columns:
            all_orig = set(self.fin_df["PhotoName"].dropna())
            # 没有任何鳍框
            low |= all_photos - all_orig - note_photos - misc_photos - bird_photos
            # 有鳍但无 DolphinID 的鳍
            if "DolphinID" in self.fin_df.columns:
                with_dph = self.fin_df.dropna(subset=["DolphinID"])
                with_dph= set(with_dph["PhotoName"].dropna())
            else:
                with_dph = set()
            low |= all_orig - with_dph - note_photos - misc_photos - bird_photos
            # remove note/misc/bird photos with "ND"/"MISC" fin detection
        out = []
        for name in sorted(low):
            p = os.path.join(self.root, str(name))
            if os.path.isfile(p):
                out.append(p)
        return out

    # 9. 海豚配对: DL/DR 鳍配对
    def new_dolphin(self):
        """分配下一个未使用的 DolphinID (Dph%03d, 顺延编号), 返回名字。

        空海豚不落盘: 只有被分配了鳍图才成为真实记录 (FIN_METAINFO.csv 的
        DolphinID 列是唯一事实来源); 未分配的名字重载后消失, 不留账本文件。
        """
        df = self.fin_df
        nums = []
        if not df.empty and "DolphinID" in df.columns:
            for v in df["DolphinID"].dropna().unique():
                m = re.match(r"Dph(\d+)$", str(v).strip())
                if m:
                    nums.append(int(m.group(1)))
        return "Dph%03d" % (max(nums) + 1 if nums else 1)

    def dolphins(self, match_threshold=0.5):
        """[(name, dl_fid, dr_fid, dl_path, dr_path)]。
        配对关系存于 fin_df 的 DolphinID 列并写回 CSV:
        每个 DL FinID 一只海豚 (Dph001...); DR FinID 按与 DL 的最高
        相似度贪心配对 (FIN_SIMILARITY.npy, 每只 DR 最多配一只海豚),
        低于阈值的 DR FinID 也单独成海豚 (上格 DL 留空), 不丢任何 DR;
        鳍图取该 FinID 该侧代表图 (_rep_fin_row: BestInFin > BestInShot >
        最清晰)。"""
        key = ("dolphins", match_threshold)
        if key in self._cache:
            return self._cache[key]
        df = self.fin_df
        if df.empty or "FinID" not in df.columns \
                or "Aspect" not in df.columns:
            self._cache[key] = []
            return []
        changed = False
        if "DolphinID" not in df.columns:
            df["DolphinID"] = pd.NA
            changed = True
        elif df["DolphinID"].dtype != object:
            # CSV 中空列读出为 float64, 赋字符串 ("Dph001") 会报 TypeError
            df["DolphinID"] = df["DolphinID"].astype(object)
            changed = True
        sub = df.dropna(subset=["FinID"])
        sub = sub[sub["FinID"] != "0"]  # 0 = 未分类

        def dph_of(fid, cls):
            v = sub[(sub["FinID"] == fid) & (sub["Aspect"] == cls)][
                "DolphinID"].dropna().unique()
            return str(v[0]) if len(v) else None

        pairs = {}  # name -> {"dl": fid|None, "dr": fid|None}
        for fid in sub[sub["Aspect"] == "DL"]["FinID"].unique():
            n = dph_of(fid, "DL")
            if n:
                pairs.setdefault(n, {})["dl"] = fid
        for fid in sub[sub["Aspect"] == "DR"]["FinID"].unique():
            n = dph_of(fid, "DR")
            if n:
                pairs.setdefault(n, {})["dr"] = fid
        # 新名字顺延编号
        nums = [int(m.group(1)) for n in pairs
                for m in [re.match(r"Dph(\d+)$", n)] if m]
        nxt = max(nums) + 1 if nums else 1
        for fid in sorted(sub[sub["Aspect"] == "DL"]["FinID"].unique()):
            if dph_of(fid, "DL") is None:
                name = "Dph%03d" % nxt
                nxt += 1
                df.loc[(df["FinID"] == fid) & (df["Aspect"] == "DL"),
                       "DolphinID"] = name
                pairs[name] = {"dl": fid, "dr": None}
                changed = True
        # 未配对的 DR FinID: 按与 DL 代表鳍的相似度贪心配对 (双方各只取代表鳍)
        unmatched_dr = [f for f in sub[sub["Aspect"] == "DR"]["FinID"].unique()
                        if dph_of(f, "DR") is None]
        mismatch = self._mismatch_pairs()  # 用户确认过的不匹配对, 不再自动重配
        self._ensure_matrices()
        sim = self.similarity_matrix 
        used_dr = set()
        if sim is not None and unmatched_dr:
            fids = df["FinID"].to_numpy()
            clss = df["Aspect"].to_numpy()

            cands = []
            for name, d in pairs.items():
                if d.get("dl") is None or d.get("dr") is not None:
                    continue
                ia = self._rep_pos((fids == d["dl"]) & (clss == "DL"))
                if ia is None:
                    continue
                dl_key = self._fid_key(d["dl"])
                for dr in unmatched_dr:
                    if (dl_key, self._fid_key(dr)) in mismatch:
                        continue
                    ib = self._rep_pos((fids == dr) & (clss == "DR"))
                    if ib is not None:
                        cands.append((float(sim[ia, ib]),
                                      name, dr))
            cands.sort(key=lambda c: -c[0])
            used_dl = set()
            for s, name, dr in cands:
                if s <= match_threshold or dr in used_dr or name in used_dl:
                    continue
                df.loc[(df["FinID"] == dr) & (df["Aspect"] == "DR"),
                       "DolphinID"] = name
                pairs[name]["dr"] = dr
                used_dr.add(dr)
                used_dl.add(name)
                changed = True
        # 剩下的 DR FinID (低于阈值/无 DL 可配): 各自单独成海豚, DL 留空
        for dr in unmatched_dr:
            if dr in used_dr:
                continue
            name = "Dph%03d" % nxt
            nxt += 1
            df.loc[(df["FinID"] == dr) & (df["Aspect"] == "DR"),
                   "DolphinID"] = name
            pairs[name] = {"dl": None, "dr": dr}
            changed = True
        if changed:
            self._save_csv(df, "FIN_METAINFO.csv")

        def best(fid, cls):
            g = df[(df["FinID"] == fid) & (df["Aspect"] == cls)] \
                .dropna(subset=["fullpath"])
            if g.empty:
                return None
            return self._rep_fin_row(g)["fullpath"]

        out = [(name, d.get("dl"), d.get("dr"),
                best(d["dl"], "DL") if d.get("dl") is not None else None,
                best(d["dr"], "DR") if d.get("dr") is not None else None)
               for name, d in sorted(pairs.items())]
        self._cache[key] = out
        return out

    def dolphin_groups(self):
        """DolphinID -> 该海豚全部鳍图路径 (按 DolphinID 排序)。

        只包含 FIN_METAINFO.csv 中有鳍图的海豚; 空海豚不落盘, 不出现。
        """
        key = "dolphin_groups"
        if key in self._cache:
            return self._cache[key]
        groups = {}
        df = self.fin_df
        if not df.empty and "DolphinID" in df.columns \
                and "fullpath" in df.columns:
            sub = df.dropna(subset=["DolphinID", "fullpath"])
            for name, g in sub.groupby("DolphinID", sort=True):
                sorted_g = g.sort_values(by=["Aspect", "Path"])
                groups[str(name)] = [p for p in sorted_g["fullpath"]
                                     if isinstance(p, str)]
        self._cache[key] = groups
        return groups

    def dolphin_fins(self, name, cls):
        """DolphinID + Aspect (DL/DR) -> 有序鳍图 fullpath 列表 (大图查看器
        浏览用); 无记录返回 []。"""
        key = ("dolphin_fins", name, cls)
        if key in self._cache:
            return self._cache[key]
        df = self.fin_df
        out = []
        if not df.empty and "DolphinID" in df.columns \
                and "Aspect" in df.columns and "fullpath" in df.columns:
            sub = df[(df["DolphinID"].astype(str) == str(name))
                     & (df["Aspect"].astype(str) == str(cls))]
            sub = sub.dropna(subset=["fullpath"]).sort_values(by="Path")
            out = [p for p in sub["fullpath"] if isinstance(p, str)]
        self._cache[key] = out
        return out

    def dolphin_fin_labels(self):
        """鳍图路径 -> 'DL F1' / 'DR F5' 标注 (Dolphin Review Mode 用)。"""
        key = "dolphin_fin_labels"
        if key in self._cache:
            return self._cache[key]
        labels = {}
        df = self.fin_df
        if df.empty or "fullpath" not in df.columns:
            self._cache[key] = labels
            return labels
        for _, r in df.iterrows():
            p = r["fullpath"]
            if not isinstance(p, str):
                continue
            parts = []
            if isinstance(r.get("Aspect"), str):
                parts.append(r["Aspect"])
            fid = r.get("FinID")
            if fid is not None and not pd.isna(fid) and fid != "0":
                parts.append(str(fid))
            if parts:
                labels[p] = " ".join(parts)
        self._cache[key] = labels
        return labels

    def swap_dolphin_dr(self, src_name, dst_name):
        """交换两只海豚的 DR FinID (目标无 DR 时为移动), 写回 CSV。"""
        df = self.fin_df
        if df.empty or "DolphinID" not in df.columns \
                or src_name == dst_name:
            return

        def dr_of(name):
            v = df[(df["DolphinID"] == name) & (df["Aspect"] == "DR")][
                "FinID"].dropna().unique()
            return v[0] if len(v) else None

        s, d = dr_of(src_name), dr_of(dst_name)
        if s is None:
            return  # 源海豚没有 DR 可交换
        df.loc[(df["FinID"] == s) & (df["Aspect"] == "DR"),
               "DolphinID"] = dst_name
        if d is not None:
            df.loc[(df["FinID"] == d) & (df["Aspect"] == "DR"),
                   "DolphinID"] = src_name
        self._save_csv(df, "FIN_METAINFO.csv")

    # ------------------------------------------------------------------
    # Match Mode: 手工确认配对/不匹配
    # ------------------------------------------------------------------
    @staticmethod
    def _fid_key(fid):
        """FinID 归一化键: 统一为 FinNNN 字符串格式。
        支持数值、数值字符串、FinNNN 字符串、纯数字字符串。
        0 / '0' / 'Fin000' / NaN 保持为未分类 '0'。
        """
        if fid is None:
            return "0"
        if isinstance(fid, str):
            s = fid.strip()
            if s.lower() in ("nan", "", "none"):
                return "0"
            if s.startswith("Fin"):
                try:
                    n = int(s[3:])
                    return "Fin%03d" % n
                except ValueError:
                    return s
            try:
                n = int(float(s))
                return "Fin%03d" % n if n != 0 else "0"
            except ValueError:
                return s
        try:
            n = int(float(fid))
            return "Fin%03d" % n if n != 0 else "0"
        except (TypeError, ValueError):
            return str(fid)

    def _mismatch_path(self):
        return os.path.join(self.meta_dir, "DOLPHIN_MISMATCH.csv")

    def _mismatch_pairs(self):
        """用户在 Match Mode 确认不匹配的 (dl_fid, dr_fid) 键集合。"""
        key = "_mismatch_pairs"
        if key in self._cache:
            return self._cache[key]
        pairs = set()
        p = self._mismatch_path()
        if os.path.isfile(p):
            try:
                for _, r in pd.read_csv(p).iterrows():
                    pairs.add((self._fid_key(r["dl_fid"]),
                               self._fid_key(r["dr_fid"])))
            except Exception:
                pass
        self._cache[key] = pairs
        return pairs

    def _save_mismatch(self, pairs):
        pd.DataFrame(sorted(pairs), columns=["dl_fid", "dr_fid"]).to_csv(
            self._mismatch_path(), index=False)
        self._invalidate_cache(["_mismatch_pairs"])

    def assign_dolphin_fin(self, name, fid, cls):
        """确认匹配: 把 FinID 划入 DphID, 写回 CSV;
        同时清除涉及该鳍的不匹配记录。"""
        df = self.fin_df
        if df.empty or "DolphinID" not in df.columns:
            return
        fidk = self._fid_key(fid)
        mask = (df["FinID"].map(self._fid_key) == fidk) \
            & (df["Aspect"] == cls)
        if not mask.any():
            return
        df.loc[mask, "DolphinID"] = name
        pairs = self._mismatch_pairs()
        side = 1 if cls == "DR" else 0
        kept = {p for p in pairs if p[side] != fidk}
        if kept != pairs:
            self._save_mismatch(kept)
        self._save_csv(df, "FIN_METAINFO.csv")

    def unassign_dolphin_fin(self, fid, cls):
        """确认不匹配: 把某 FinID 的某侧鳍移出当前海豚, 并记录 (dl, dr)
        不匹配对 (DOLPHIN_MISMATCH.csv), 防止 dolphins() 的贪心配对再把
        它们配回去。被移出的鳍下次 dolphins() 单独成豚。"""
        df = self.fin_df
        if df.empty or "DolphinID" not in df.columns:
            return
        fidk = self._fid_key(fid)
        mask = (df["FinID"].map(self._fid_key) == fidk) \
            & (df["Aspect"] == cls)
        if not mask.any():
            return
        names = df.loc[mask, "DolphinID"].dropna().unique()
        if not len(names):
            return
        name = str(names[0])
        other = "DL" if cls == "DR" else "DR"
        ofids = df[(df["DolphinID"] == name) & (df["Aspect"] == other)][
            "FinID"].dropna().unique()
        if len(ofids):  # 有对侧鳍才构成一对不匹配
            ofidk = self._fid_key(ofids[0])
            pairs = self._mismatch_pairs()
            pairs.add((ofidk, fidk) if cls == "DR" else (fidk, ofidk))
            self._save_mismatch(pairs)
        df.loc[mask, "DolphinID"] = pd.NA
        self._save_csv(df, "FIN_METAINFO.csv")

    def assign_dolphin_to_fin_id(self, fid, dph_id):
        """把指定 FinID 的所有鳍行划入某个 DolphinID, 写回 CSV。

        与 assign_dolphin_fin 不同: 不区分 Aspect, 整个 FinID 归属同一只海豚。
        返回被修改的行数。
        """
        df = self.fin_df
        if df.empty or "FinID" not in df.columns \
                or "DolphinID" not in df.columns:
            return 0
        fidk = self._fid_key(fid)
        mask = df["FinID"].map(self._fid_key) == fidk
        if not mask.any():
            return 0
        df.loc[mask, "DolphinID"] = str(dph_id)
        self._save_csv(df, "FIN_METAINFO.csv")
        return int(mask.sum())

    def dolphin_candidates(self, fid, cls, threshold=0.1, limit=30):
        """与 (fid, cls) 鳍最相似的异侧候选鳍 (Match Mode 候选栏)。
        每个 FinID 只由唯一代表鳍 (_rep_fin_row: BestInFin > BestInShot >
        最清晰) 参与比较与展示, 同 FinID 其余鳍不参与。
        返回 (fids, paths, labels): 每个候选 FinID 的代表图 (fin 裁剪图),
        labels = 'FinIDx sim=0.83' (path 为键), 按代表鳍间相似度降序。
        候选图已是 fin 裁剪, 不叠加鳍框。"""
        df = self.fin_df
        sim = self.similarity_matrix 
        if df.empty or sim is None or "FinID" not in df.columns \
                or "Aspect" not in df.columns:
            return [], [], {}
        other = "DR" if cls == "DL" else "DL"
        fidk = self._fid_key(fid)
        fids = df["FinID"].to_numpy()
        clss = df["Aspect"].to_numpy()
        keys = pd.Series(fids).map(self._fid_key).to_numpy()
        # 当前 FinID 该侧的代表鳍 (唯一参与比较的行)
        i_rep = self._rep_pos((keys == fidk) & (clss == cls))
        if i_rep is None:
            return [], [], {}
        # 每个异侧 FinID 的代表鳍与 i_rep 的单点相似度
        scores = {}  # 候选 FinID 键 -> 代表鳍间相似度
        reps = {}    # 候选 FinID 键 -> 代表图路径
        o_mask = (clss == other) & pd.notna(fids) \
            & df["fullpath"].notna().to_numpy()
        for k, g in df[o_mask].groupby(keys[o_mask], sort=False):
            if k == "0" or k == fidk:
                continue
            j_rep = self._rep_pos(o_mask & (keys == k))
            if j_rep is None:
                continue
            s = float(sim[i_rep, j_rep])
            if s > threshold:
                scores[k] = s
                reps[k] = self._rep_fin_row(g)["fullpath"]
            if len(scores) >= limit:
                break
        out_fids, paths, labels = [], [], {}
        for k, s in sorted(scores.items(), key=lambda kv: -kv[1]):
            p = reps[k]
            out_fids.append(k)
            paths.append(p)
            labels[p] = "%s sim=%.2f" % (k, s)
        return out_fids, paths, labels

    # ------------------------------------------------------------------
    # 鳍框编辑: 在全图查看器中调整框坐标并同步裁剪图
    # ------------------------------------------------------------------
    def _find_fin_row(self, path, box):
        """按 identity (box[6], 有则优先) 或 PhotoName+框坐标定位 FIN_METAINFO 行。
        返回行 index, 找不到返回 None。"""
        if self.fin_df.empty or "PhotoName" not in self.fin_df.columns:
            return None
        need = ["XMin", "YMin", "XMax", "YMax"]
        if not all(c in self.fin_df.columns for c in need):
            return None
        ident = box[6] if len(box) > 6 else None
        if ident is not None and "identity" in self.fin_df.columns:
            idxs = np.flatnonzero(
                self.fin_df["identity"].to_numpy() == ident)
            return int(idxs[0]) if len(idxs) else None
        name = os.path.basename(path)
        x0, y0, x1, y1, cls, _ = box[:6]
        cls = cls.lstrip("_") if isinstance(cls, str) else cls
        mask = self.fin_df["PhotoName"] == name
        for col, val in zip(need, [x0, y0, x1, y1]):
            mask = mask & (
                self.fin_df[col].astype(float).round().astype(int)
                == int(val))
        if "Aspect" in self.fin_df.columns and cls is not None:
            mask = mask & (self.fin_df["Aspect"] == cls)
        if not mask.any():
            return None
        return int(self.fin_df[mask].index[0])

    def update_fin_box(self, path, old_box, new_box, save=True):
        """更新 FIN_METAINFO.csv 中指定原图的单个鳍框坐标。

        path: 原图绝对路径; old_box/new_box: (x0, y0, x1, y1, cls, extra[, identity])。
        优先按 identity 定位行 (old_box[6]), 否则按 PhotoName + 原坐标。
        写入新坐标; save=True 时保存 CSV (edit_fin_box 传入 save=False
        以免重复保存)。返回该图更新后的鳍框列表 (来自 fin_boxes())。
        """
        idx = self._find_fin_row(path, old_box)
        if idx is None:
            return []
        nx0, ny0, nx1, ny1 = (int(v) for v in new_box[:4])
        self.fin_df.loc[idx, "XMin"] = nx0
        self.fin_df.loc[idx, "YMin"] = ny0
        self.fin_df.loc[idx, "XMax"] = nx1
        self.fin_df.loc[idx, "YMax"] = ny1
        if save:
            self._save_csv(self.fin_df, "FIN_METAINFO.csv")
        return self.fin_boxes().get(path, [])

    def regenerate_fin_crop(self, path, box, crop=None, update_meta=True):
        """按新框坐标重新生成并覆盖 FIN/ 下的裁剪鳍图。

        返回保存的裁剪图绝对路径; 若 FIN_METAINFO 中无对应行则返回 None。
        优先保留现有 Path/fullpath, 避免框编辑后 grid 中存储的 fin 路径失效。
        crop: 已裁好的 PIL 鳍图 (由大图查看器传入, 避免重复解码整张照片);
              None 时自行读原图按 box 裁剪 (box 坐标须已被调用方钳制)。
        update_meta=False 时只做纯文件操作, 不写 fin_df/CSV
        (后台任务用; 被编辑的鳍必有 Path/fullpath)。
        """
        if self.fin_df.empty or "PhotoName" not in self.fin_df.columns:
            return None
        name = os.path.basename(path)
        idx = self._find_fin_row(path, box)
        if idx is None:
            return None
        row = self.fin_df.loc[idx]
        x0, y0, x1, y1, cls, _ = box[:6]

        if crop is None:
            try:
                img = Image.open(path)
            except Exception:
                import cv2
                img = cv2.imread(path)
                if img is None:
                    return None
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(img)
            w, h = img.size
            x0 = max(0, min(w, int(x0)))
            y0 = max(0, min(h, int(y0)))
            x1 = max(x0 + 1, min(w, int(x1)))
            y1 = max(y0 + 1, min(h, int(y1)))
            crop = img.crop((x0, y0, x1, y1))

        rel_path = row.get("Path") if "Path" in row.index else None
        full_path = row.get("fullpath") if "fullpath" in row.index else None
        if isinstance(rel_path, str) and rel_path:
            out_rel = rel_path
        elif isinstance(full_path, str) and full_path:
            # Path 缺失但 fullpath 还在: 从 fullpath 推相对路径, 保证 grid 路径不变
            out_rel = os.path.relpath(full_path, self.root)
            if update_meta:
                self.fin_df.loc[idx, "Path"] = out_rel
        else:
            ext = os.path.splitext(name)[1].lower()
            if ext not in (".jpg", ".jpeg", ".png"):
                ext = ".jpg"
            sub = self.fin_df[self.fin_df["PhotoName"] == name]
            pos = sub.index.get_loc(idx)
            try:
                pos = int(pos)
            except Exception:
                pos = 0
            out_rel = "FIN/%s_FIN%02d%s" % (
                os.path.splitext(name)[0], pos, ext)
            if update_meta:
                self.fin_df.loc[idx, "Path"] = out_rel
        out_abs = os.path.join(self.root, out_rel)
        os.makedirs(os.path.dirname(out_abs), exist_ok=True)
        crop.save(out_abs)
        if not update_meta:
            return out_abs
        self.fin_df.loc[idx, "fullpath"] = out_abs
        self._save_csv(self.fin_df, "FIN_METAINFO.csv")
        return out_abs

    def edit_fin_box(self, path, old_box, new_box, crop=None):
        """更新鳍框坐标并重新生成对应裁剪图。返回该图更新后的框列表。
        crop 为已裁好的 PIL 鳍图 (避免重复解码); 整次编辑只保存一次 CSV。"""
        self.update_fin_box(path, old_box, new_box, save=False)
        self.regenerate_fin_crop(path, new_box, crop=crop)
        return self.fin_boxes().get(path, [])

    @staticmethod
    def _calculate_iou(box1, box2):
        """计算两个 (x0, y0, x1, y1) 框的 IOU。"""
        x1_min, y1_min, x1_max, y1_max = box1
        x2_min, y2_min, x2_max, y2_max = box2
        inter_x_min = max(x1_min, x2_min)
        inter_y_min = max(y1_min, y2_min)
        inter_x_max = min(x1_max, x2_max)
        inter_y_max = min(y1_max, y2_max)
        if inter_x_max <= inter_x_min or inter_y_max <= inter_y_min:
            return 0.0
        inter_area = (inter_x_max - inter_x_min) * (inter_y_max - inter_y_min)
        box1_area = (x1_max - x1_min) * (y1_max - y1_min)
        box2_area = (x2_max - x2_min) * (y2_max - y2_min)
        union_area = box1_area + box2_area - inter_area
        return inter_area / union_area if union_area > 0 else 0.0

    def add_fin_box(self, path, box, clearness=None, crop_conf=None,
                    crop=None):
        """在原始照片上手动添加一个鳍框, 插入 FIN_METAINFO.csv 并生成裁剪图。

        box: (x0, y0, x1, y1, cls, extra[, identity]); cls 为 Aspect (DL/DR/MISC)。
        crop: 已裁好的 PIL 鳍图 (由大图查看器传入, 避免重复解码整张照片),
              传入时 box 坐标须已按图像尺寸钳制; None 时自行读原图裁剪。
        返回新增行的 index, 失败返回 None。新行的 FinID 初始为 "0" (未分类),
        DolphinID 为空, TrackIDInShot 为空; FinID/DolphinID 列不存在时
        (Cluster Fin 未跑) 不创建该列, 新行也不含这些字段。
        """
        if self.fin_df.empty or "PhotoName" not in self.fin_df.columns:
            return None
        name = os.path.basename(path)
        if not os.path.isfile(path):
            return None
        x0, y0, x1, y1, cls, _ = box[:6]
        cls = cls.lstrip("_") if isinstance(cls, str) else cls
        need = ["XMin", "YMin", "XMax", "YMax", "Aspect"]
        for c in need:
            if c not in self.fin_df.columns:
                self.fin_df[c] = pd.NA
        if "PhotoName" not in self.fin_df.columns:
            self.fin_df["PhotoName"] = pd.NA
        if "Path" not in self.fin_df.columns:
            self.fin_df["Path"] = pd.NA
        if "identity" not in self.fin_df.columns:
            self.fin_df["identity"] = range(1, len(self.fin_df) + 1)
        if "TrackIDInShot" not in self.fin_df.columns:
            self.fin_df["TrackIDInShot"] = pd.NA
        if "BestInShot" not in self.fin_df.columns:
            self.fin_df["BestInShot"] = False
        if "BestInFin" not in self.fin_df.columns:
            self.fin_df["BestInFin"] = False
        if "Clear" not in self.fin_df.columns:
            self.fin_df["Clear"] = pd.NA
        if "ShotID" not in self.fin_df.columns:
            self.fin_df["ShotID"] = pd.NA

        shot_id = None
        if not self.photo_df.empty and "ShotID" in self.photo_df.columns:
            rows = self.photo_df[self.photo_df["PhotoName"] == name]
            if not rows.empty:
                shot_id = rows["ShotID"].iloc[0]

        next_identity = 1
        if "identity" in self.fin_df.columns and not self.fin_df["identity"].empty:
            try:
                next_identity = int(self.fin_df["identity"].max()) + 1
            except Exception:
                next_identity = len(self.fin_df) + 1

        if crop is None:
            try:
                img = Image.open(path)
            except Exception:
                import cv2
                img = cv2.imread(path)
                if img is None:
                    return None
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(img)
            w, h = img.size
            x0 = max(0, min(w, int(x0)))
            y0 = max(0, min(h, int(y0)))
            x1 = max(x0 + 1, min(w, int(x1)))
            y1 = max(y0 + 1, min(h, int(y1)))
            crop = img.crop((x0, y0, x1, y1))

        ext = os.path.splitext(name)[1].lower()
        if ext not in (".jpg", ".jpeg", ".png"):
            ext = ".jpg"
        base_name = "FIN/%s_FIN%02d%s" % (
            os.path.splitext(name)[0], next_identity, ext)
        out_abs = os.path.join(self.root, base_name)
        os.makedirs(os.path.dirname(out_abs), exist_ok=True)
        crop.save(out_abs)

        if clearness is None:
            clearness = 0.5
        if crop_conf is None:
            crop_conf = 1 

        row = {c: pd.NA for c in self.fin_df.columns if c != "fullpath"}
        row.update({
            "PhotoName": name,
            "Path": base_name,
            "identity": next_identity,
            "FinID": "0",
            "Aspect": cls,
            "ShotID": shot_id,
            "XMin": int(x0),
            "YMin": int(y0),
            "XMax": int(x1),
            "YMax": int(y1),
            "Clearness": float(clearness),
            "CropConf": float(crop_conf),
            "BestInShot": False,
            "BestInFin": False,
            "Clear": True,
            "DolphinID": pd.NA,
            "TrackIDInShot": pd.NA,
        })
        new_row = pd.DataFrame([row], columns=self.fin_df.columns)
        self.fin_df = pd.concat([self.fin_df, new_row], ignore_index=True)
        self.fin_df["fullpath"] = self.root + "/" + self.fin_df["Path"]
        self._save_csv(self.fin_df, "FIN_METAINFO.csv")
        return self.fin_df.index[-1]

    def assign_track_ids_by_iou(self, shot_id, iou_threshold=0.5):
        """对指定 shot 内的所有鳍按帧间 IOU (带 offset 补偿) 分配 TrackIDInShot。

        读取 PHOTO_METAINFO 的 ecc_dx/dy 或 pc_dx/dy 偏移, 将框统一到首帧坐标系,
        然后在相邻帧之间贪婪匹配同 Aspect 框, IOU>=阈值则归为同一 track。
        """
        if self.fin_df.empty or "ShotID" not in self.fin_df.columns \
                or "TrackIDInShot" not in self.fin_df.columns \
                or "Aspect" not in self.fin_df.columns:
            return
        shot_id_str = str(shot_id)
        sub = self.fin_df[self.fin_df["ShotID"].astype(str) == shot_id_str].copy()
        if sub.empty:
            return

        photo = self.photo_df.copy() if not self.photo_df.empty else pd.DataFrame()
        if photo.empty or "ShotID" not in photo.columns \
                or "Datetimesec" not in photo.columns:
            return
        photo["ShotID"] = photo["ShotID"].astype(str)
        shot_photos = photo[photo["ShotID"] == shot_id_str].copy()
        shot_photos["datetime"] = pd.to_datetime(
            shot_photos["Datetimesec"], format="%Y:%m:%d %H:%M:%S.%f",
            errors="coerce")
        shot_photos = shot_photos.dropna(subset=["datetime"]).sort_values("datetime")
        if shot_photos.empty:
            return

        offsets = {}
        if "ecc_dx" in shot_photos.columns or "pc_dx" in shot_photos.columns:
            dx = shot_photos["ecc_dx"] if "ecc_dx" in shot_photos.columns \
                else pd.Series(0.0, index=shot_photos.index)
            if "pc_dx" in shot_photos.columns:
                dx = dx.fillna(shot_photos["pc_dx"])
            dy = shot_photos["ecc_dy"] if "ecc_dy" in shot_photos.columns \
                else pd.Series(0.0, index=shot_photos.index)
            if "pc_dy" in shot_photos.columns:
                dy = dy.fillna(shot_photos["pc_dy"])
            shot_photos["_dx"] = dx.fillna(0.0)
            shot_photos["_dy"] = dy.fillna(0.0)
            cum = shot_photos[["_dx", "_dy"]].cumsum()
            for name, cx, cy in zip(shot_photos["PhotoName"], cum["_dx"], cum["_dy"]):
                offsets[name] = (float(cx), float(cy))

        track_of = {}
        next_track = 1
        active = []  # [(track_id, box, aspect)]
        for photo_name in shot_photos["PhotoName"]:
            rows = sub[sub["PhotoName"] == photo_name]
            if rows.empty:
                continue
            ox, oy = offsets.get(photo_name, (0.0, 0.0))
            dets = []
            for idx, row in rows.iterrows():
                box = (float(row["XMin"]) - ox, float(row["YMin"]) - oy,
                       float(row["XMax"]) - ox, float(row["YMax"]) - oy)
                cls = row.get("Aspect")
                dets.append((idx, box, cls))

            used_dets = set()
            used_tracks = set()
            pairs = []
            for di, (idx_i, box_i, cls_i) in enumerate(dets):
                best_iou, best_ai = -1.0, None
                for ai, (tid, box_t, cls_t) in enumerate(active):
                    if tid in used_tracks:
                        continue
                    if cls_i != cls_t:
                        continue
                    iou = self._calculate_iou(box_i, box_t)
                    if iou > best_iou:
                        best_iou, best_ai = iou, ai
                if best_ai is not None and best_iou >= iou_threshold:
                    pairs.append((best_iou, di, best_ai))
            pairs.sort(reverse=True)
            for _, di, ai in pairs:
                if di in used_dets or active[ai][0] in used_tracks:
                    continue
                tid = active[ai][0]
                track_of[dets[di][0]] = tid
                used_dets.add(di)
                used_tracks.add(tid)

            for di, det in enumerate(dets):
                if di in used_dets:
                    continue
                tid = next_track
                next_track += 1
                track_of[det[0]] = tid
                used_dets.add(di)

            active = []
            for di, det in enumerate(dets):
                idx, box, cls = det
                tid = track_of[idx]
                active.append((tid, box, cls))

        if track_of:
            self.fin_df.loc[list(track_of.keys()), "TrackIDInShot"] = \
                [track_of[k] for k in track_of.keys()]
            self._save_csv(self.fin_df, "FIN_METAINFO.csv")

    def _expand_similarity_for_new_fin(self, new_feature):
        """新增一个鳍后, 同步扩展 FIN_DEEPFEATURES / FIN_SIMILARITY / FIN_CONNECTION。

        调用前必须保证 FIN_METAINFO.csv 已经包含新行 (最后一行),
        FIN_DEEPFEATURES.npy 尚未扩展。加锁防止与编辑重算并发写文件。
        返回 False 表示磁盘矩阵与 FIN_METAINFO 行数已失步, 未做任何扩展
        (调用方应提示用户重跑 Analyse Fin); 其余情况返回 True。
        """
        if not hasattr(self, "_feat_lock"):
            self._feat_lock = threading.RLock()
        with self._feat_lock:
            return self._expand_similarity_for_new_fin_impl(new_feature)

    def _reset_matrices(self):
        """丢弃惰性加载的矩阵, 下次 _ensure_matrices 重新从磁盘加载。"""
        self._mat_loaded = False
        self.similarity_matrix = None
        self.connection_matrix = None
        self._invalidate_cache()

    def _grow_capacity(self):
        """翻倍常驻矩阵容量余量 (持锁调用)。"""
        cap = max(self._mat_cap * 2, 64)
        n = self._mat_n
        if self._feat_res is not None:
            nf = np.zeros((cap, self._feat_res.shape[1]), np.float32)
            nf[:n] = self._feat_res[:n]
            self._feat_res = nf
        if self._sim_res is not None:
            ns = np.zeros((cap, cap), SIM_DT)
            ns[:n, :n] = self._sim_res[:n, :n]
            self._sim_res = ns
        if self._conn_res is not None:
            nc = np.zeros((cap, cap), SIM_DT)
            nc[:n, :n] = self._conn_res[:n, :n]
            self._conn_res = nc
        self._mat_cap = cap
        self.similarity_matrix = self._sim_res
        self.connection_matrix = self._conn_res

    def _mark_dirty(self):
        """标记矩阵脏并唤醒后台写回线程 (连续多次 add 合并成一次落盘)。"""
        self._mat_dirty = True
        self._flush_wake.set()
        t = self._flush_thread
        if t is None or not t.is_alive():
            self._flush_thread = threading.Thread(
                target=self._flush_loop, daemon=True)
            self._flush_thread.start()

    def _flush_loop(self):
        while True:
            self._flush_wake.wait(timeout=0.3)
            self._flush_wake.clear()
            with self._feat_lock:
                if not self._mat_dirty:
                    continue
                self._mat_dirty = False
                snaps = self._snapshot_matrices()
            self._write_matrices_atomic(snaps)

    def _snapshot_matrices(self):
        """拷贝常驻矩阵的有效部分 (持锁调用)。"""
        n = self._mat_n
        snaps = []
        if self._feat_res is not None:
            snaps.append((os.path.join(self.meta_dir, "FIN_DEEPFEATURES.npy"),
                          np.array(self._feat_res[:n], dtype=np.float32,
                                   copy=True)))
        if self._sim_res is not None:
            snaps.append((os.path.join(self.meta_dir, "FIN_SIMILARITY.npy"),
                          np.array(self._sim_res[:n, :n], dtype=SIM_DT,
                                   copy=True)))
        if self._conn_res is not None:
            snaps.append((os.path.join(self.meta_dir, "FIN_CONNECTION.npy"),
                          np.array(self._conn_res[:n, :n], dtype=SIM_DT,
                                   copy=True)))
        return snaps

    @staticmethod
    def _write_matrices_atomic(snaps):
        """temp + os.replace 原子落盘, 读方永远看不到半截文件。"""
        for path, arr in snaps:
            tmp = path + ".tmp%d.npy" % os.getpid()
            with open(tmp, "wb") as f:
                np.save(f, arr)
            os.replace(tmp, path)

    def flush_matrices_sync(self):
        """同步写回脏矩阵 (应用退出等); 无脏数据时不做任何事。"""
        with self._feat_lock:
            if not self._mat_dirty:
                return
            self._mat_dirty = False
            snaps = self._snapshot_matrices()
        self._write_matrices_atomic(snaps)

    def _expand_similarity_for_new_fin_impl(self, new_feature):
        if new_feature is None:
            return True
        feat_file = os.path.join(self.meta_dir, "FIN_DEEPFEATURES.npy")
        sim_file = os.path.join(self.meta_dir, "FIN_SIMILARITY.npy")
        conn_file = os.path.join(self.meta_dir, "FIN_CONNECTION.npy")
        if not os.path.isfile(feat_file):
            return True
        with self._feat_lock:
            n = len(self.fin_df)      # 含新行
            i = n - 1                # 新行在常驻矩阵中的下标
            self._ensure_matrices()   # 幂等; 失步时成员为 None
            if self._mat_n != i:
                # 常驻未对齐 fin_df (首次加载/被重置): 用磁盘旧矩阵重建;
                # 磁盘矩阵行数 != i 即失步, 拒绝追加
                old_sim = self._load_matrix(sim_file, i)
                old_conn = self._load_matrix(conn_file, i)
                if (old_sim is None and os.path.isfile(sim_file)) or \
                        (old_conn is None and os.path.isfile(conn_file)):
                    return False      # 失步: 调用方提示重跑 Analyse Fin
                cap = max(self._mat_cap, i + max(64, i // 4), 64)
                self._mat_cap = cap
                self._mat_n = i
                self._sim_res = self._padded(old_sim, cap) \
                    if old_sim is not None else None
                self._conn_res = self._padded(old_conn, cap) \
                    if old_conn is not None else None
                self._feat_res = self._load_feat_row(cap, feat_file, i)
                self.similarity_matrix = self._sim_res
                self.connection_matrix = self._conn_res
            if self._feat_res is None:
                return False          # 特征文件失步
            if self._mat_cap < n:
                self._grow_capacity()
            f_new = np.asarray(new_feature, dtype=np.float32).reshape(1, -1)
            self._feat_res[i] = f_new[0]
            csv_path = os.path.join(self.meta_dir, "FIN_DEEPFEATURES.csv")
            new_row = self.fin_df.iloc[[-1]][["PhotoName", "Path"]]
            if os.path.isfile(csv_path):
                new_row.to_csv(csv_path, mode="a", header=False, index=False)
            else:
                new_row.to_csv(csv_path, index=False)
            if self._sim_res is None:
                # Cluster Fin 未跑过: 相似度矩阵由它现算, 这里只同步特征
                self._mat_loaded = True
                self._mat_n = n
                self._mark_dirty()
                return True
            # 新鳍与所有旧鳍的余弦相似度 (BLAS, O(i*d))
            norms_old = np.linalg.norm(
                self._feat_res[:i], axis=1, keepdims=True)
            norms_old[norms_old == 0] = 1.0
            norm_new = float(np.linalg.norm(f_new))
            if norm_new == 0:
                norm_new = 1.0
            cross = np.dot(f_new / norm_new,
                          (self._feat_res[:i] / norms_old).T
                          ).reshape(-1).astype(np.float32)
            s, c = self._sim_res, self._conn_res
            s[i, :i] = cross
            s[:i, i] = cross
            s[i, i] = 1.0
            c[i, :i] = cross
            c[:i, i] = cross
            c[i, i] = 1.0
            # same-photo 置 0 (新鳍与同一原图的其它鳍)
            new_name = str(self.fin_df["PhotoName"].iloc[-1])
            same = np.flatnonzero(
                self.fin_df["PhotoName"].to_numpy() == new_name)
            if len(same) > 1:
                s[i, same[:-1]] = 0.0
                s[same[:-1], i] = 0.0
                c[i, same[:-1]] = 0.0
                c[same[:-1], i] = 0.0
            # CONNECTION: same-track 置 1
            if "TrackIDInShot" in self.fin_df.columns:
                new_track = self.fin_df["TrackIDInShot"].iloc[-1]
                new_shot = str(self.fin_df["ShotID"].iloc[-1])
                if not pd.isna(new_track):
                    mask = ((self.fin_df["ShotID"].astype(str) == new_shot) &
                            (self.fin_df["TrackIDInShot"] == new_track)
                            ).to_numpy().copy()
                    mask[-1] = False
                    idx = np.flatnonzero(mask)
                    if len(idx):
                        c[i, idx] = 1.0
                        c[idx, i] = 1.0
            self._mat_n = n
            self._mat_loaded = True
            self._mark_dirty()
            return True

    # ------------------------------------------------------------------
    # 拖拽改组: 只更新 dataframe 并写回 CSV, 不移动/重命名任何文件
    # ------------------------------------------------------------------
    def _save_csv(self, df, fname):
        path = os.path.join(self.meta_dir, fname)
        #if os.path.isfile(path):
        #    bdir = os.path.join(self.meta_dir, "backup")
        #    os.makedirs(bdir, exist_ok=True)
        #    shutil.copy2(path, os.path.join(
        #        bdir, fname + "." +
        #        datetime.now().strftime("%Y%m%d-%H%M%S") + ".bak"))
        df.drop(columns=["fullpath"], errors="ignore") \
            .to_csv(path, index=False)
        self._invalidate_cache()

    def move_shot(self, paths, group):
        """改连拍分组: 更新 photo_df 和 fin_df 的 ShotID。"""
        m = re.match(r"shot_(\d+)$", group)
        if not m:
            return {}
        sid = int(m.group(1))
        names = {os.path.basename(p) for p in paths}
        moved = {p: p for p in paths}
        if not self.photo_df.empty:
            mask = self.photo_df["PhotoName"].isin(names)
            if mask.any():
                self.photo_df.loc[mask, "ShotID"] = sid
                self._save_csv(self.photo_df, "PHOTO_METAINFO.csv")
        if not self.fin_df.empty and "PhotoName" in self.fin_df.columns:
            mask = self.fin_df["PhotoName"].isin(names)
            if mask.any():
                self.fin_df.loc[mask, "ShotID"] = sid
                self._save_csv(self.fin_df, "FIN_METAINFO.csv")
        return moved

    def move_aspect(self, paths, group, use_track=False):
        """改部位类别: 只更新 fin_df 的 Aspect 列 (分类修正, 不动 FinID/
        DolphinID/SocialStructure)。use_track=True 时同 ShotID+TrackIDInShot
        的鳍一起改; 已是目标部位的鳍完全不动。返回实际改动的 {path: path}。"""
        cls = {v: k for k, v in ASPECT_LABELS.items()}.get(group, group)
        mask = self.fin_df["fullpath"].isin(paths)
        if not mask.any():
            return {}
        if use_track:
            mask = self._extend_mask_to_tracks(mask)
        changed = mask & (self.fin_df["Aspect"].astype(str) != str(cls))
        if not changed.any():
            return {}
        self.fin_df.loc[changed, "Aspect"] = cls
        self._save_csv(self.fin_df, "FIN_METAINFO.csv")
        return {p: p for p in self.fin_df.loc[changed, "fullpath"].dropna()}

    def move_blur(self, paths, group):
        """改质量分组: 更新 Clear / clear 列 (True=Clear, False=Blur, 空=Mid)。"""
        val = {"Clear": True, "Blur": False}.get(group, pd.NA)
        mask = self.fin_df["fullpath"].isin(paths)
        if not mask.any():
            return {}
        self.fin_df.loc[mask, "Clear"] = val
        self._save_csv(self.fin_df, "FIN_METAINFO.csv")
        return {p: p for p in paths}

    def move_to_fin_id(self, paths, group):
        """改个体分组: 更新 fin_df 的 FinID 列, 同时统一该 FinID 的 DolphinID。
        被拖鳍所属 FinID 的全部鳍一起移动 (即整个个体并入目标组)。"""
        m = re.match(r"^(Fin\d+)$", group)
        if not m:
            return {}
        fid = m.group(1)
        if "FinID" not in self.fin_df.columns:
            self.fin_df["FinID"] = pd.NA
        if "DolphinID" not in self.fin_df.columns:
            self.fin_df["DolphinID"] = pd.NA
        mask = self.fin_df["fullpath"].isin(paths)
        if not mask.any():
            return {}
        # 扩展到与被拖鳍同 FinID 的所有鳍 (忽略未分类)
        src_ids = [v for v in self.fin_df.loc[mask, "FinID"].dropna().unique()
                   if v != "0"]
        if src_ids:
            mask = mask | self.fin_df["FinID"].isin(src_ids)
        self.fin_df.loc[mask, "FinID"] = fid

        # 统一该 FinID 的 DolphinID: 优先用目标组已有的 DolphinID,
        # 否则保留源组的 DolphinID, 并把它传播给该 FinID 的全部行
        fin_mask = self.fin_df["FinID"] == fid
        dph_values = self.fin_df.loc[fin_mask, "DolphinID"].dropna().unique()
        if len(dph_values) > 0:
            # 目标行 (非被拖入的行) 的 DolphinID 优先
            target_mask = fin_mask & ~mask
            target_dph = self.fin_df.loc[target_mask, "DolphinID"].dropna().unique()
            chosen = str(target_dph[0]) if len(target_dph) else str(dph_values[0])
            self.fin_df.loc[fin_mask, "DolphinID"] = chosen

        self._save_csv(self.fin_df, "FIN_METAINFO.csv")
        # 返回所有实际被移动的鳍, 让界面把它们一起换组
        moved_paths = self.fin_df.loc[mask, "fullpath"].dropna()
        return {p: p for p in moved_paths}

    def merge_fin_paths(self, src_paths, target_path):
        """总览模式拖放合并: 被拖鳍所在 FinID 并入目标鳍所在 FinID
        (对应 DolphinID 一并合并)。返回被合并的源 FinID 键列表。"""
        df = self.fin_df
        if df.empty or "FinID" not in df.columns \
                or "fullpath" not in df.columns:
            return []
        keys = df["FinID"].map(self._fid_key).to_numpy()
        paths = df["fullpath"].to_numpy()

        def fid_of(p):
            hit = np.where(paths == p)[0]
            return keys[hit[0]] if len(hit) else None

        dst = fid_of(target_path)
        if dst is None or dst == "0":
            return []
        merged = []
        for p in src_paths:
            src = fid_of(p)
            if src and src != dst and src != "0":
                self.merge_fin_ids(src, dst)
                merged.append(src)
        return merged

    def merge_fin_ids(self, src_key, dst_key):
        """把 FinID=src_key 的所有鳍并入 dst_key, 对应 DolphinID 一并合并
        (目标已有 DolphinID 时用目标名, 否则沿用源名; 源 DolphinID 名下的
        其它鳍如对侧 DR 也归入目标海豚), 写回 CSV。"""
        df = self.fin_df
        if df.empty or "FinID" not in df.columns:
            return
        keys = df["FinID"].map(self._fid_key)
        src_mask = (keys == src_key).to_numpy()
        dst_mask = (keys == dst_key).to_numpy()
        if not src_mask.any() or not dst_mask.any():
            return
        if "DolphinID" not in df.columns:
            df["DolphinID"] = pd.NA
        dph_dst = df.loc[dst_mask, "DolphinID"].dropna().unique()
        dph_src = df.loc[src_mask, "DolphinID"].dropna().unique()
        df.loc[src_mask, "FinID"] = df.loc[dst_mask, "FinID"].iloc[0]  # 保持目标列类型
        name = str(dph_dst[0]) if len(dph_dst) else \
            (str(dph_src[0]) if len(dph_src) else None)
        if name is not None:
            if len(dph_src) and str(dph_src[0]) != name:
                df.loc[df["DolphinID"] == dph_src[0], "DolphinID"] = name
            df.loc[df["FinID"].map(self._fid_key) == dst_key,
                   "DolphinID"] = name
        self._save_csv(df, "FIN_METAINFO.csv")

    def _assign_fin_id_to_mask(self, mask, fid, sync_dolphin=True):
        """把 mask 选中的行设为 fid; sync_dolphin=True 时按目标 FinID
        同步/清除 DolphinID。fid 为 "0" (未分类) 时同时清除 DolphinID 和
        SocialStructure。写回 CSV。返回 {path: path} 的被移动映射。"""
        self.fin_df.loc[mask, "FinID"] = fid
        if fid == "0":
            if "DolphinID" in self.fin_df.columns:
                self.fin_df.loc[mask, "DolphinID"] = pd.NA
            if "SocialStructure" in self.fin_df.columns:
                self.fin_df.loc[mask, "SocialStructure"] = pd.NA
        elif sync_dolphin and "DolphinID" in self.fin_df.columns:
            fin_mask = self.fin_df["FinID"] == fid
            target_mask = fin_mask & ~mask
            target_dph = self.fin_df.loc[
                target_mask, "DolphinID"].dropna().unique()
            if len(target_dph):
                self.fin_df.loc[mask, "DolphinID"] = str(target_dph[0])
            else:
                self.fin_df.loc[mask, "DolphinID"] = pd.NA
        self._save_csv(self.fin_df, "FIN_METAINFO.csv")
        moved_paths = self.fin_df.loc[mask, "fullpath"].dropna()
        return {p: p for p in moved_paths}

    def _extend_mask_to_tracks(self, mask):
        """把 fin_df 的布尔 mask 扩展到同 track (ShotID + TrackIDInShot)
        的所有行 (TrackIDInShot 只在 shot 内唯一, 需带 ShotID)。"""
        df = self.fin_df
        if "TrackIDInShot" not in df.columns \
                or "ShotID" not in df.columns:
            return mask
        key_rows = df.loc[mask, ["ShotID", "TrackIDInShot"]].dropna()
        pairs = set(zip(key_rows["ShotID"], key_rows["TrackIDInShot"]))
        if not pairs:
            return mask
        row_keys = pd.Series(
            list(zip(df["ShotID"], df["TrackIDInShot"])), index=df.index)
        return mask | row_keys.isin(pairs)

    def move_track_to_fin_id(self, paths, group):
        """改个体分组 (勾选最佳鳍图时的侧边拖放): 只更新同 track
        (ShotID + TrackIDInShot) 的鳍的 FinID, 不动整个个体。
        group 为 FinNNN 字符串 (如 Fin001); "0" 表示移入未分类
        (清除 FinID/DolphinID/SocialStructure)。"""
        fid = self._fid_key(group)
        if "FinID" not in self.fin_df.columns:
            return {}
        mask = self.fin_df["fullpath"].isin(paths)
        if not mask.any():
            return {}
        mask = self._extend_mask_to_tracks(mask)
        return self._assign_fin_id_to_mask(mask, fid)

    def move_selected_to_fin_id(self, paths, group):
        """只把被选中的鳍图移到目标 FinID, 不扩展同 track;
        DolphinID 按目标 FinID 同步/清除。
        group 为 FinNNN 字符串 (如 Fin001); "0" 表示移入未分类
        (清除 FinID/DolphinID/SocialStructure)。"""
        fid = self._fid_key(group)
        if "FinID" not in self.fin_df.columns:
            return {}
        mask = self.fin_df["fullpath"].isin(paths)
        if not mask.any():
            return {}
        return self._assign_fin_id_to_mask(mask, fid, sync_dolphin=True)

    def split_to_new_fin_id(self, paths, use_track=False):
        """把选中的鳍图拆分到全新的 FinID (现有最大 +1), 并清除原
        DolphinID / SocialStructure; 新 FinID 与各来源 FinID 的相似度/关联置 0。

        用于 Fin ID 页: Review 模式侧边栏空白区域拖放 / 右键 Split to New FinID,
        以及 Match 模式排除区 (被拖鳍图可能来自一个或多个现有 FinID, 统一归入
        新 FinID)。use_track=True 时扩展到同 track (ShotID+TrackIDInShot)。
        返回 {old_path: old_path} 映射, 供界面从旧组中移除。
        """
        df = self.fin_df
        if df.empty or "FinID" not in df.columns:
            return {}
        mask = df["fullpath"].isin(paths)
        if not mask.any():
            return {}
        if use_track:
            mask = self._extend_mask_to_tracks(mask)
        src_fids = set(df.loc[mask, "FinID"].map(self._fid_key)) - {"0"}
        keys = df["FinID"].map(self._fid_key)
        nums = [int(m.group(1)) for k in keys if k != "0"
                for m in [re.match(r"^Fin(\d+)$", k)] if m]
        new_fid = "Fin%03d" % (max(nums) + 1 if nums else 1)
        df.loc[mask, "FinID"] = new_fid
        if "DolphinID" in df.columns:
            df.loc[mask, "DolphinID"] = pd.NA
        if "SocialStructure" in df.columns:
            df.loc[mask, "SocialStructure"] = pd.NA
        self._save_csv(df, "FIN_METAINFO.csv")
        if src_fids:
            self._zero_sim_between({new_fid}, src_fids)
        moved_paths = df.loc[mask, "fullpath"].dropna()
        return {p: p for p in moved_paths}

    def remove_fin_id(self, paths, use_track=False):
        """移除选中鳍图的 FinID/DolphinID/SocialStructure (移入未分类 "0"),
        并把这些行与各来源 FinID 其余鳍之间的相似度/关联置 0 ("0" 是共享
        未分类桶, 不能用 _zero_sim_between 的 FinID 键表达, 故按行置 0)。

        用于 Fin ID 页右键 Remove FinID / 侧边栏拖入 "0" 组。
        use_track=True 时扩展到同 track。返回 {old_path: old_path} 映射。
        """
        df = self.fin_df
        if df.empty or "FinID" not in df.columns:
            return {}
        mask = df["fullpath"].isin(paths)
        if not mask.any():
            return {}
        if use_track:
            mask = self._extend_mask_to_tracks(mask)
        mask_arr = mask.to_numpy()
        src_keys = df["FinID"].map(self._fid_key).to_numpy()
        idx_removed = np.flatnonzero(mask_arr)
        # 先按行置 0 (置 0 前鳍还挂着来源 FinID, 之后行变为 "0" 无法按 FinID 定位)
        if not hasattr(self, "_feat_lock"):
            self._feat_lock = threading.RLock()
        with self._feat_lock:
            conn = self._ensure_matrices()
            if conn is not None:
                for k in set(src_keys[mask_arr]) - {"0"}:
                    idx_src = np.flatnonzero((src_keys == k) & ~mask_arr)
                    if len(idx_src):
                        conn[np.ix_(idx_removed, idx_src)] = 0
                        conn[np.ix_(idx_src, idx_removed)] = 0
                self._mark_dirty()
        df.loc[mask, "FinID"] = "0"
        if "DolphinID" in df.columns:
            df.loc[mask, "DolphinID"] = pd.NA
        if "SocialStructure" in df.columns:
            df.loc[mask, "SocialStructure"] = pd.NA
        self._save_csv(df, "FIN_METAINFO.csv")
        moved_paths = df.loc[mask, "fullpath"].dropna()
        return {p: p for p in moved_paths}

    # ------------------------------------------------------------------
    # 三栏模式排除区: 相似度置 0 并持久化到 FIN_CONNECTION.npy
    # ------------------------------------------------------------------
    def _zero_sim_between(self, ids_a, ids_b):
        """把两组 FinID 之间的两两相似度置 0, 写回 FIN_CONNECTION.npy。
        ids_a/ids_b 为 FinNNN 字符串集合 (或列表); 未分类 "0" 会被忽略。
        """
        sim = self._ensure_matrices()
        if sim is None or "FinID" not in self.fin_df.columns:
            return
        keys = self.fin_df["FinID"].map(self._fid_key).to_numpy()
        target_a = {self._fid_key(i) for i in ids_a} - {"0"}
        target_b = {self._fid_key(i) for i in ids_b} - {"0"}
        ia = np.where(np.isin(keys, list(target_a)))[0]
        ib = np.where(np.isin(keys, list(target_b)))[0]
        if not len(ia) or not len(ib):
            return
        sim[np.ix_(ia, ib)] = 0
        sim[np.ix_(ib, ia)] = 0
        self._mark_dirty()
        self._invalidate_cache()

    def exclude_fin_id_pair(self, paths, cur_group):
        """左下相似鳍拖入排除区: 被拖鳍的 FinID 与当前 FinID 的
        两两相似度置 0 (不改 FinID), 写回 npy。
        FinID 统一使用 FinNNN 字符串格式; 未分类 sentinel 为 "0"。
        """
        cur_fid = self._fid_key(cur_group or "")
        if cur_fid == "0":
            return
        mask = self.fin_df["fullpath"].isin(paths)
        src = [self._fid_key(v) for v in
               self.fin_df.loc[mask, "FinID"].dropna().unique()
               if self._fid_key(v) != "0"]
        if src:
            self._zero_sim_between(src, {cur_fid})
