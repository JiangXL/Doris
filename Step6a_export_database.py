# -*- coding: utf-8 -*-
"""
DatabaseExporter 接受 FIN_METAINFO.csv / PHOTO_METAINFO.csv 的文件路径
或已加载的 pandas DataFrame 作为源元数据:
  export_dolphin_images:     按 DolphinID 分组 (丢弃缺失行), 把 clear==1 的鳍
                             所在的原始全图 制到 EXPORT/Dphxxx/
  export_low_quality_images: 无鳍 (fin_count==0) 或没有任何 DolphinID 的原图
                             复制到 EXPORT/Quality below 60/
  export_best_images:        每只海豚 DL/DR 各选最佳鳍 (优先 BestInShot 标记中
                             clearness 最高的一张), 其所在原图复制到 EXPORT/
  export_social_structure:   按 SocialStructure 列 (NNxxx 组) 把原图复制到
                             EXPORT/NNxxx/
"""

import os
import shutil
import pandas as pd
from pathlib import Path


class DatabaseExporter:
    """基于 FIN/PHOTO_METAINFO 元数据把原图导出到 root_dir/EXPORT/ 下。

    用法:
        ex = DatabaseExporter(root_dir, fin_meta, photo_meta)
        ex.export()

    fin_meta / photo_meta 可以是 CSV 文件路径 (str) 或 pandas DataFrame;
    """

    def __init__(self, root_dir, fin_meta, photo_meta=None):
        self.root_dir = root_dir
        self.fin_df = self._load(fin_meta, "FIN_METAINFO")
        self.photo_df = self._load(photo_meta, "PHOTO_METAINFO") \
            if photo_meta is not None else None
        self.out_dir = os.path.join(self.root_dir, "EXPORT")

    @staticmethod
    def _load(src, name):
        """CSV 文件路径或 pandas DataFrame -> DataFrame。"""
        if isinstance(src, pd.DataFrame):
            return src.copy()
        if isinstance(src, str) and os.path.isfile(src):
            return pd.read_csv(src)
        raise ValueError("%s 必须是 CSV 文件路径或 pandas DataFrame: %r"
                         % (name, src))

    def _create_empty_folder(self):
        """Create an empty folder, removing existing contents if necessary."""
        folder_path = Path(self.out_dir)
        if folder_path.exists():
            shutil.rmtree(folder_path)
        os.mkdir(self.out_dir)

    def _copy_orig(self, orig_name, folder):
        """把 root_dir 下的原图复制到 folder (按文件名落盘);
        源文件不存在返回 False, 否则返回 True。"""
        src = os.path.join(self.root_dir, str(orig_name))
        if not os.path.isfile(src):
            print("Invild file:", src)
            return False
        os.makedirs(folder, exist_ok=True)
        shutil.copy2(src, os.path.join(folder, os.path.basename(str(orig_name))))
        return True

    def export_dolphin_images(self):
        """按 DphID 分组导出True 的照片
        out_dir 默认为 root_dir/EXPORT; 已存在的目标文件直接覆盖。
        返回 {DolphinID: {"copied": n, "missing": [原图名...]}}。"""
        out_dir = self.out_dir
        df = self.fin_df
        # 忽略无 DolphinID 的行
        sub = df.dropna(subset=["DolphinID"])
        #sub = sub.query("Clear==True")
        for dph, g in sub.groupby("DolphinID", sort=True):
            folder = os.path.join(out_dir, str(dph))
            for name in g["PhotoName"]:
                self._copy_orig(name, folder)
        print("Export Photos for each DphID with clear fin, done")

    def export_low_quality_images(self):
        """
        photo(without any DphID, exepct NOTE marked) in FIN_METAINFO
        will copy to "EXPORT/Quality below 60" folder
        """
        folder = os.path.join(self.root_dir, "EXPORT", "Quality below 60")
        low = set()
        photo = self.photo_df
        if photo is not None and not photo.empty:
            all_photos = set(photo["PhotoName"])
            note_photos = set(photo.query("ShotType=='NOTE'")['PhotoName'])
            misc_photos = set(photo.query("ShotType=='MISC'")['PhotoName'])
            bird_photos = set(photo.query("ShotType=='SEABIRD'")['PhotoName'])
        else:
            print("Miss valid PHOTO_METAINFO.csv")
        fin = self.fin_df
        if not fin.empty and "PhotoName" in fin.columns:
            all_orig = set(fin["PhotoName"].dropna())
            # 无鳍的原图 
            low |= all_photos - all_orig - note_photos - misc_photos - bird_photos 
            # 有鳍但没有 DolphinID 的照片
            if "DolphinID" in fin.columns:
                with_dph = fin.dropna(subset=["DolphinID"])
                #with_dph_and_clear = with_dph.query('Clear == True')
                with_dph = set(with_dph["PhotoName"].dropna())
            else:
                with_dph = set()
            low |= all_orig - with_dph - note_photos - misc_photos - bird_photos 
            # remove note/misc/bird photos with "ND"/"MISC" detection
        for name in sorted(low):
            self._copy_orig(name, folder)
        print("Export Low Quality Photos, done")

    def export_best_images(self):
        """
        export each dolphin's original image with best left and right fin image to EXPORT if it exists.
        For each aspect, select the one with highest clearness among fin image marked by BestInShot.
        """
        #TODO: 排查重复出现的原图
        out_dir = self.out_dir
        df = self.fin_df
        sub = df.dropna(subset=["DolphinID", "Aspect"])
        for dph, g in sub.groupby("DolphinID", sort=True):
            for aspect in ("DL", "DR"):  # 每侧各选一张最佳鳍
                ga = g[g["Aspect"] == aspect]
                if ga.empty:
                    continue
                if "BestInFin" in ga.columns:  # 优先在 BestInFin 标记里选
                    m = ga["BestInFin"].astype(str).str.lower() \
                        .isin(("true", "1"))
                    if m.any():
                        ga = ga[m]
                    else:
                        if "BestInShot" in ga.columns:  # 其次在 BestInShot 标记里选
                            m = ga["BestInShot"].astype(str).str.lower() \
                                .isin(("true", "1"))
                            if m.any():
                                ga = ga[m]
                elif "BestInShot" in ga.columns:  # 其次在 BestInShot 标记里选
                    m = ga["BestInShot"].astype(str).str.lower() \
                        .isin(("true", "1"))
                    if m.any():
                        ga = ga[m]
                if "Clearness" in ga.columns and ga["Clearness"].notna().any():
                    best = ga.loc[ga["Clearness"].idxmax()]  # 最清晰的一张
                else:
                    best = ga.iloc[0]
                self._copy_orig(best["PhotoName"], out_dir)
        print("Export Best Photos for Each Dolphin, done")

    def export_social_structure(self):
        """
        export images based on SocialStructure, included photos with fin marked by 
        Clear=False
        """
        #TODO: 存在没分配 FinID/DphID 的背鳍划入 Social Structure
        out_dir = self.out_dir
        # SocialStructure 列按原图写回 (NNxxx 组名); 优先用 PHOTO_METAINFO
        # (一张原图一行), 缺失时退回 FIN_METAINFO
        df = self.fin_df
        if df is None or df.empty or "SocialStructure" not in df.columns :
            print("Miss valid SocialStructure meta info")
            return
        sub = df.dropna(subset=["SocialStructure"])
        for name, g in sub.groupby("SocialStructure", sort=True):
            dphid = g["DolphinID"].dropna().unique()
            suffix = "_".join(dphid)
            folder = os.path.join(out_dir, str(name+"-"+suffix))
            for o in g["PhotoName"]:
                self._copy_orig(o, folder)
        print("Export Photos Grouped by Social Structure, done")

    def export_NOTE_MISC_OTHERS(self, valid_types=None):
        """把 PHOTO_METAINFO 中 ShotType 属于 valid_types 的照片按类型导出到
        EXPORT/<ShotType>/ 子文件夹。默认导出 NOTE / SEABIRD / MISC。"""
        if valid_types is None:
            valid_types = ["NOTE", "SEABIRD", "MISC"]
        valid_types = [str(t).strip() for t in valid_types if str(t).strip()]
        if not valid_types:
            return
        photo = self.photo_df
        #TODO: export MISC in "PhotoType"
        if photo is None or photo.empty or "ShotType" not in photo.columns:
            print("Miss valid ShotType meta info")
            return
        sub = photo[photo["ShotType"].astype(str).isin(valid_types)]
        for stype, g in sub.groupby("ShotType", sort=True):
            folder = os.path.join(self.out_dir, str(stype))
            for name in g["PhotoName"].dropna().unique():
                self._copy_orig(name, folder)
        print("Export Photos by ShotType, done")

    def export(self):
        self._create_empty_folder()
        self.export_best_images()
        self.export_dolphin_images()
        self.export_low_quality_images()
        self.export_social_structure()
        self.export_NOTE_MISC_OTHERS()

if __name__ == "__main__":
    import sys
    root = sys.argv[1] if len(sys.argv) > 1 else "."
    meta_dir = os.path.join(root, "METAINFO")
    ex = DatabaseExporter(
        root,
        os.path.join(meta_dir, "FIN_METAINFO.csv"),
        os.path.join(meta_dir, "PHOTO_METAINFO.csv"))
    ex.export()
