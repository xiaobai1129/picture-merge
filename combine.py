import cv2
import numpy as np

# 读取图像
left = cv2.imread("left.jpg")
right = cv2.imread("right.jpg")

# 确保两张图高度一致
if left.shape[0] != right.shape[0]:
    right = cv2.resize(right, (int(right.shape[1] * left.shape[0] / right.shape[0]), left.shape[0]))

# 拼接图像
combine = np.hstack((left, right))
cv2.imwrite("combine.jpg", combine)

# 转灰度
huidu = cv2.cvtColor(combine, cv2.COLOR_BGR2GRAY)
cv2.imwrite("huidu.jpg", huidu)

print("已保存 combine.jpg 和 huidu.jpg")

# ----------------- SIFT 特征提取与匹配 -----------------

# 转灰度图用于特征提取
gray1 = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
gray2 = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)

# 初始化 SIFT
sift = cv2.SIFT_create()

# 提取关键点和描述子
kp1, des1 = sift.detectAndCompute(gray1, None)
kp2, des2 = sift.detectAndCompute(gray2, None)

# 使用 BFMatcher 进行匹配
bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=True)
matches = bf.match(des1, des2)

# 按距离排序
matches = sorted(matches, key=lambda x: x.distance)

# 绘制前 50 个匹配
match_img = cv2.drawMatches(left, kp1, right, kp2, matches[:50], None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)

# 保存结果
cv2.imwrite("sift_matches.jpg", match_img)
print("已保存 sift_matches.jpg")