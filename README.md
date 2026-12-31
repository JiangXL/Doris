# Doris
Dolphin ReIdentify Scripts for [iDolphin Project](https://www.idolphin.org.cn/).


## 群匹配算法策略 (Group Matching)
有别于其它野生动物照片数据，iDolphin 的中华白海豚照片采自船基调查，意味相机随着船运动，船被
浪涌推动。同时还有海豚自身的运动，和同一镜头下不同距离的海豚，都影响海豚的清晰度和信息度。

### 提取背鳍
广西钦州三娘湾多年数据集([PICWD](https://github.com/PICWD/PICWD))为人工神经网络的训练集,
训练四个神经网络用于：

1. 从原始照片定位背鳍的位置。
2. 推测背鳍图片的体侧( Aspect )。训练时取消图像镜像增强。
3. 评估背鳍图片的清晰度/信息度。训练时取消图像模糊增强。
4. 提取背鳍的深度特征( embeded features )。 

### 聚类
上一步得到的几种特征是高维空间里的点，每张背鳍图片抽象成一个点，群匹配的过程抽象为连接
同一背鳍的所有点成为一条线。针对船基照片的特点，先根据去抖动后的连拍镜头里的背鳍位置
和速度连续性（以抵抗失焦背鳍污染相似度匹配），连接连拍镜头的同一背鳍，然后选中其中清晰度/信息度最高的一张，对比其他连拍
镜头里同一体侧的背鳍的深度特征的相似度，高于阈值，则连接该两镜头内的两段线段。遍历所有
镜头，完成自动聚类，每条线赋予唯一的 FinID 标记。如果某连拍镜头内，无一背鳍图片高于信息度
阈值，则不参与自动聚类，FinID 标记置空。 自动聚类优先信息度高的图片，设计上能确保找到的是有的，
但不能排除没找的。

相机没有在照片 EXIF 标记连拍镜头(brust shot/ continue shot)，所以反向从照片拍摄间隔分割
区分不同的照片。对于同一镜头照片(ShotID)，用 cv2.phaseCorrelate 或 cv2.findTransformECC
估算机身的整体画面抖动，用于补偿船只运动和手持抖动。补偿机身相对海平面运动后，海豚背鳍相对
画面的运动，估算为海豚背鳍相对海平面的移动。同一背鳍的连续移动被 Kalman filtering 和 Hungarian
algorithm 识别后标记，即便单一镜头里的多个背鳍。这一步利用空间信息连接同一镜头里的背鳍，即便
背鳍失焦。可否依据相机画面晃动计算浪涌？背鳍占照片画面的比例如何影响抖动估计？因为期望估计的
是背景的抖动。

深度特征算得两两背鳍图像的相似度。这步很直接。相似度阈值是经验值，低于阈值需要用户界面手动
合并两背鳍。

也许在一个更好的数学表示里，可以构造关联矩阵后，用优化的方法求解。
1. 图像相似度
2. 连拍序列
3. 时间距离
4. 图像距离 IOU

## 用户界面
There following planes:
1. Group of Continue shot
2. Group of Fin Aspect: dorsal left, dorsal right, others, not dolphin
3. Group of Fin Quality: clear or blur 
4. Group of Fin ID:  Review mode, Match mode, Overview mode
5. Group of Dolphin 
6. Group of Social Structure
7. Statistics

动作:
1. 合并
2. 找不同
3. 找相同

## 数据结构

如何定义一个最小的 Subgroup? 同一个连拍还是同一张照片？



## 计算需求
The GPUs(Maxwell/Pascal/Volta frameworks) without support by CUDA 13 don't accelate inference,


## 协议
源代码协议为 GNU General Public License, 欢迎任意复制和修改。
作者不担保此程序的使用。
