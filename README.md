# Picture Merge Project

这是一个简易的图像拼接项目。按照下面的步骤运行即可，不需要理解内部原理。  
请确保已经安装依赖：

```bash
pip install -r requirements.txt

1. 基础拼接

运行 combine.py
会读取 left.jpg 和 right.jpg，生成：
	•	combine.jpg：左右并列的拼接图
	•	huidu.jpg：拼接图的灰度版

2. 特征匹配

运行 single-matrix.py
会提取 SIFT 特征并估计单应矩阵，生成：
	•	sift_matches.jpg：特征匹配连线图
	•	H.txt：估计的单应矩阵
	•	inlier_mask.npy：内点掩码

3. 图像配准

运行 touying.py
会将 right.jpg 透视到 left.jpg 的坐标系，生成：
	•	warped_right.png：右图映射结果
	•	panorama_bbox_preview.png：初步拼接的预览图

4. 动态规划拼接线

运行 merge.py
会在重叠区域寻找最优拼接线，生成：
	•	pano_dp.png：动态规划拼接图
	•	seam_visual.png：拼接线可视化结果

最终优化融合

5.运行 final.py
会在参考 panorama_bbox_preview.jpg 的画布上重新融合，生成：
	•	pano_feather.png：快速的“距离羽化”版
	•	pano_seamless.png：拉普拉斯金字塔融合版（推荐看这个）
	•	alpha_vis.png：权重可视化（白=偏左图，黑=偏右图）
	•	其他辅助输出：
	•	preview_vs_final_diff.png（与预览差异可视）
	•	panorama_final.png（与 pano_seamless.png 相同，作为备份）
	•	pano_feather_from_preview_size.png（另一份羽化对照）

推荐使用：pano_feather.png
