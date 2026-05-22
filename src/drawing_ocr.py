import os
import sys
import json
import cv2
import numpy as np
from paddleocr import PaddleOCR


class ProjectionSplitter:
    """
    图纸投影分割器

    功能:
        通过 X/Y 投影分析，
        自动将大图切分为多个 OCR Patch。

    作用:
        解决:
            - A0 大图 OCR 内存问题
            - 超高分辨率图纸
            - OCR 漏检问题

    特点:
        - 自动切图
        - 自动加 margin
        - 支持调试可视化
    """    
    def __init__(self, image, min_patch_size=300, margin=25):
        self.image = image
        self.gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        self.min_patch_size = min_patch_size
        self.margin = margin
        self.binary = None

    def preprocess(self):
        """
        图像预处理

        功能:
          1. 灰度化
          2. 高斯降噪
          3. 自适应二值化
          4. 形态学去噪

        输出:
          self.binary

        说明:
            OCR 准确率极度依赖预处理质量。
        """    
        blur = cv2.GaussianBlur(self.gray, (3, 3), 0)

        self.binary = cv2.adaptiveThreshold(
            blur,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            35,
            15
        )

        kernel = np.ones((2, 2), np.uint8)
        self.binary = cv2.morphologyEx(self.binary, cv2.MORPH_OPEN, kernel)

    def split_by_projection(self):
        """
        基于投影进行自动切图

        返回:
        [
            (x1,y1,x2,y2),
            ...
        ]

        逻辑:
        1. 计算 X 投影
        2. 计算 Y 投影
        3. 找非空白区域
        4. 生成 Patch

        用途:
        提高 OCR 识别稳定性。
        """
        if self.binary is None:
            self.preprocess()

        h, w = self.binary.shape

        x_proj = np.sum(self.binary > 0, axis=0)
        y_proj = np.sum(self.binary > 0, axis=1)

        x_ranges = self._find_ranges(x_proj, w)
        y_ranges = self._find_ranges(y_proj, h)

        patches = []

        for y1, y2 in y_ranges:
            for x1, x2 in x_ranges:
                if x2 - x1 < self.min_patch_size or y2 - y1 < self.min_patch_size:
                    continue

                px1 = max(0, x1 - self.margin)
                py1 = max(0, y1 - self.margin)
                px2 = min(w, x2 + self.margin)
                py2 = min(h, y2 + self.margin)

                patch_bin = self.binary[py1:py2, px1:px2]
                if np.sum(patch_bin > 0) < 50:
                    continue

                patches.append((px1, py1, px2, py2))

        # 递归拆分超大 patch（避免 PaddleOCR 溢出）
        patches = self._split_oversized(patches, max_side=2000)

        if not patches:
            patches = [(0, 0, w, h)]

        return patches

    def _find_ranges(self, projection, max_len):
        """
        从投影数组中提取有效区域

        参数:
            projection: X 或 Y 投影数组
            max_len: 图像边界

        返回:
            [(start, end), ...]

        策略:
            1. 先找完全空白的行列做切割点（理想情况）
            2. 如果空白区域不足，检测投影曲线的"显著低谷"作为切割点
            3. 合并过近的切割点，过滤不满足 min_patch_size 的区间
        """
        blank = projection == 0

        ranges = []
        start = None

        for i, is_blank in enumerate(blank):
            if not is_blank and start is None:
                start = i
            elif is_blank and start is not None:
                if i - start >= self.min_patch_size:
                    ranges.append((start, i))
                start = None

        if start is not None:
            ranges.append((start, max_len))

        if not ranges:
            ranges = [(0, max_len)]

        if len(ranges) > 1:
            return ranges

        # 内容密集：检测投影低谷作为切割点
        return self._split_by_projection_dips(projection, max_len)

    def _split_by_projection_dips(self, projection, max_len):
        """
        通过检测投影曲线的显著低谷来分割区域

        电气图纸内容密集，投影几乎不为零，
        但在不同功能区之间存在"低密度带"。
        """
        proj = projection.astype(float)
        window = max(5, self.min_patch_size // 5)

        if window % 2 == 0:
            window += 1

        # 平滑投影曲线
        kernel = np.ones(window) / window
        smoothed = np.convolve(proj, kernel, mode="same")

        max_val = smoothed.max()

        if max_val == 0:
            return [(0, max_len)]

        # 基线：取中位数，用于判断"低"
        nonzero = smoothed[smoothed > 0]

        if len(nonzero) == 0:
            return [(0, max_len)]

        baseline = np.median(nonzero)
        threshold = baseline * 0.15  # 低于基线 15% 的视为低谷

        # 找连续低谷区域
        gaps = []
        gap_start = None

        for i in range(len(smoothed)):
            if smoothed[i] <= threshold:
                if gap_start is None:
                    gap_start = i
            else:
                if gap_start is not None:
                    if i - gap_start >= 3:
                        gaps.append((gap_start, i))
                    gap_start = None

        if gap_start is not None and max_len - gap_start >= 3:
            gaps.append((gap_start, max_len))

        if not gaps:
            return [(0, max_len)]

        # 合并过近的低谷
        merged = [gaps[0]]

        for gap in gaps[1:]:
            if gap[0] - merged[-1][1] < self.min_patch_size // 2:
                merged[-1] = (merged[-1][0], gap[1])
            else:
                merged.append(gap)

        # 用低谷中点作为切割点
        cut_points = [(g[0] + g[1]) // 2 for g in merged]

        result = []
        prev = 0

        for cp in cut_points:
            if cp - prev >= self.min_patch_size:
                result.append((prev, cp))
            prev = cp

        if max_len - prev >= self.min_patch_size:
            result.append((prev, max_len))

        return result if result else [(0, max_len)]

    def _split_oversized(self, patches, max_side=2000):
        """
        递归拆分任一边超过 max_side 的 patch

        PaddleOCR 的 max_side_limit 为 4000，
        拆到 2000 以下留出余量。
        """
        result = []

        for x1, y1, x2, y2 in patches:
            pw = x2 - x1
            ph = y2 - y1

            if pw <= max_side and ph <= max_side:
                result.append((x1, y1, x2, y2))
                continue

            # 从较长边居中切一刀
            if pw >= ph:
                mid = (x1 + x2) // 2
                left = (x1, y1, mid, y2)
                right = (mid, y1, x2, y2)
            else:
                mid = (y1 + y2) // 2
                left = (x1, y1, x2, mid)
                right = (x1, mid, x2, y2)

            result.extend(self._split_oversized([left], max_side))
            result.extend(self._split_oversized([right], max_side))

        return result

    def visualize_splits(self, patches, output_path):
        """
        绘制 Patch 切图结果

        参数:
        patches:
            Patch 坐标列表

        output_path:
            输出图片路径

        功能:
        将每个 Patch 绘制为红框。

        用途:
        调试:
            - Patch 是否过碎
            - 是否切断文字
            - margin 是否合理
        """
        vis = self.image.copy()
        for x1, y1, x2, y2 in patches:
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.imwrite(output_path, vis)


def iou(b1, b2):
    """
    计算两个 bbox 的 IOU（交并比）

    参数:
        b1: [x1, y1, x2, y2]
        b2: [x1, y1, x2, y2]

    返回:
        float: IOU 值，范围 0~1

    用途:
        用于判断两个 OCR 文本框是否为重复框，
        常用于 Patch 重叠后的 OCR 去重。
    """
    x1 = max(b1[0], b2[0])
    y1 = max(b1[1], b2[1])
    x2 = min(b1[2], b2[2])
    y2 = min(b1[3], b2[3])

    inter = max(0, x2 - x1) * max(0, y2 - y1)

    area1 = max(0, b1[2] - b1[0]) * max(0, b1[3] - b1[1])
    area2 = max(0, b2[2] - b2[0]) * max(0, b2[3] - b2[1])

    union = area1 + area2 - inter
    return inter / union if union > 0 else 0


def deduplicate_items(items, iou_threshold=0.65):
    """
    OCR 文本框去重

    参数:
        items:
            OCR 结果列表，每项包含:
            {
                "text": 文本,
                "bbox": [x1,y1,x2,y2],
                "conf": 置信度
            }

        iou_threshold:
            IOU 超过该阈值则认为是重复框

    返回:
        去重后的 OCR 文本列表

    说明:
        Patch 切图时通常会增加 margin，
        导致同一文字可能被 OCR 两次。

        此函数保留:
            - 置信度更高
            - 位置更优
        的文本框。
    """
    items = sorted(items, key=lambda x: x["conf"], reverse=True)
    kept = []

    for item in items:
        duplicated = False

        for old in kept:
            if item["text"] == old["text"] and iou(item["bbox"], old["bbox"]) > iou_threshold:
                duplicated = True
                break

        if not duplicated:
            kept.append(item)

    return kept


def estimate_line_threshold(items, ratio=0.45, min_value=4, max_value=18):
    """
    动态估算“同行判定阈值”

    参数:
        items:
            OCR 文本框列表

        ratio:
            阈值 = 中位文字高度 * ratio

        min_value:
            最小阈值

        max_value:
            最大阈值

    返回:
        float:
            同一行允许的 Y 方向偏移

    说明:
        不同图纸 DPI 差异巨大，
        不能写死 y_threshold=8。

        本函数通过 OCR 文字高度，
        动态推导合理行距。
    """
    heights = [
        it["bbox"][3] - it["bbox"][1]
        for it in items
        if it["bbox"][3] > it["bbox"][1]
    ]

    if not heights:
        return 8

    heights.sort()
    median_h = heights[len(heights) // 2]

    return max(min_value, min(max_value, median_h * ratio))


def vertical_overlap_ratio(b1, b2):
    """
    计算两个 bbox 在 Y 方向的重叠比例

    参数:
        b1: bbox1
        b2: bbox2

    返回:
        float:
            垂直方向重叠率

    用途:
        判断两个文本框是否属于同一行。

    说明:
        单纯使用中心点判断同行不稳定，
        特别是:
            - 大标题
            - 上下标
            - 回路编号
            - 多尺寸字体

        使用垂直重叠率更加稳定。
    """
    top = max(b1[1], b2[1])
    bottom = min(b1[3], b2[3])

    overlap = max(0, bottom - top)

    h1 = b1[3] - b1[1]
    h2 = b2[3] - b2[1]

    return overlap / max(1, min(h1, h2))


def get_line_bbox(line):
    """
    获取一整行文本的外接 bbox

    参数:
        line:
            同一行中的 OCR 文本项列表

    返回:
        [x1, y1, x2, y2]

    用途:
        用于:
            - 行级坐标保存
            - PDF 重绘
            - 行聚类
            - 区域布局分析
    """    
    return [
        min(it["bbox"][0] for it in line),
        min(it["bbox"][1] for it in line),
        max(it["bbox"][2] for it in line),
        max(it["bbox"][3] for it in line)
    ]


def reconstruct_lines(items, min_conf=0.55):
    """
    获取一整行文本的外接 bbox

    参数:
        line:
            同一行中的 OCR 文本项列表

    返回:
        [x1, y1, x2, y2]

    用途:
        用于:
            - 行级坐标保存
            - PDF 重绘
            - 行聚类
            - 区域布局分析
    """
def reconstruct_lines(items, min_conf=0.55):
    """
    OCR 文本行重建（核心算法）

    参数:
        items:
            OCR 文本框列表

        min_conf:
            最低 OCR 置信度

    返回:
        List[List[item]]:
            二维列表:
            [
                [同行文本1, 同行文本2],
                [同行文本1, 同行文本2]
            ]

    算法:
        1. 按 Y 坐标排序
        2. 判断是否属于同一行
            - 中心点距离
            - 垂直重叠率
        3. 同行后按 X 排序

    说明:
        这是版面恢复核心步骤，
        负责将碎片化 OCR 结果恢复为真实阅读顺序。
    """  
    items = [it for it in items if it["conf"] >= min_conf]

    if not items:
        return []

    y_threshold = estimate_line_threshold(items)

    items = sorted(items, key=lambda it: (it["bbox"][1], it["bbox"][0]))

    lines = []

    for item in items:
        placed = False
        cy = (item["bbox"][1] + item["bbox"][3]) / 2

        for line in lines:
            line_bbox = get_line_bbox(line)
            line_cy = (line_bbox[1] + line_bbox[3]) / 2

            same_by_center = abs(cy - line_cy) <= y_threshold
            same_by_overlap = vertical_overlap_ratio(item["bbox"], line_bbox) >= 0.45

            if same_by_center or same_by_overlap:
                line.append(item)
                placed = True
                break

        if not placed:
            lines.append([item])

    for line in lines:
        line.sort(key=lambda it: it["bbox"][0])

    lines.sort(key=lambda line: min(it["bbox"][1] for it in line))

    return lines


def contains_english_or_number(text):
    """
    判断文本中是否包含英文或数字

    参数:
        text: OCR 文本

    返回:
        bool

    用途:
        用于判断:
            - 是否需要补空格
            - 是否属于型号
            - 是否为英文参数

    示例:
        'WDZB-BYJ-3x2.5' -> True
        '消防报警系统' -> False
    """
    return any(
        c.isalnum() and not '\u4e00' <= c <= '\u9fff'
        for c in text
    )


def merge_line_items(line):
    """
    将一行 OCR 文本拼接为最终字符串

    参数:
        line:
            同一行 OCR 元素

    返回:
        str:
            合并后的文本行

    功能:
        自动根据 X 间距:
            - 无间隔拼接
            - 插入空格
            - 插入 TAB

    说明:
        中文通常无空格，
        英文型号通常需要空格。
    """
    line = sorted(line, key=lambda it: it["bbox"][0])

    if not line:
        return ""

    heights = [it["bbox"][3] - it["bbox"][1] for it in line]
    avg_h = sum(heights) / len(heights)

    small_gap = avg_h * 0.6
    large_gap = avg_h * 3.0

    parts = []

    for i, it in enumerate(line):
        parts.append(it["text"])

        if i < len(line) - 1:
            curr_x2 = it["bbox"][2]
            next_x1 = line[i + 1]["bbox"][0]
            gap = next_x1 - curr_x2

            if gap <= small_gap:
                continue
            elif gap <= large_gap:
                if contains_english_or_number(it["text"] + line[i + 1]["text"]):
                    parts.append(" ")
            else:
                parts.append("\t")

    return "".join(parts).strip()


def merge_lines_to_text(lines):
    """
    将多行 OCR 结果合并为完整文本

    参数:
        lines:
            reconstruct_lines 的结果

    返回:
        str:
            最终版面恢复文本

    说明:
        每一行之间使用换行符连接，
        保留原始阅读顺序。
    """    
    result = []

    for line in lines:
        text = merge_line_items(line)
        if text:
            result.append(text)

    return "\n".join(result)


def normalize_electrical_text(text):
    """
    消防电气图纸 OCR 后处理

    参数:
        text:
            OCR 原始文本

    返回:
        str:
            修复后的文本

    功能:
        修复常见 OCR 错误:
            × -> x
            X -> x
            － -> -
            WDZB BYJ 型号规范化

    说明:
        电气图纸包含大量行业符号，
        OCR 容易误识别，
        必须增加行业规则修复。
    """    
    import re

    text = text.replace("＊", "*")
    text = text.replace("×", "x")
    text = text.replace("X", "x")
    text = text.replace("—", "-")
    text = text.replace("－", "-")

    text = re.sub(r'(\d+)\s*[*x]\s*(\d+(\.\d+)?)', r'\1x\2', text)

    text = re.sub(
        r'(WDZB|WDZBN|NH|ZR)\s*[-]?\s*BYJ\s*[-]?\s*(\d+x\d+(\.\d+)?)',
        r'\1-BYJ-\2',
        text,
        flags=re.IGNORECASE
    )

    text = re.sub(
        r'\b(BV|BVR|KVV|KVVP|RVV|RVS)\s*[-]?\s*(\d+x\d+(\.\d+)?)',
        r'\1-\2',
        text,
        flags=re.IGNORECASE
    )

    text = re.sub(r'\bN\s*(\d+)\b', r'N\1', text)
    text = re.sub(r'\bPE\s*线\b', r'PE线', text)

    return text


def split_regions_by_x_projection(items, image_width, image_height):
    """
    基于 X 投影进行版面区域切分

    参数:
        items:
            OCR 文本框列表

        image_width:
            原图宽度

        image_height:
            原图高度

    返回:
        区域列表:
        [
            {
                "region_index": 0,
                "bbox": [],
                "items": []
            }
        ]

    说明:
        用于解决:
            - 多栏布局
            - 左右设备表
            - 图例区
            - 标题栏

        避免:
            不同区域中同一 Y 坐标的文本
            被错误拼成一行。
    """    
    if not items:
        return []

    projection = np.zeros(image_width, dtype=np.uint8)

    for it in items:
        x1, y1, x2, y2 = map(int, it["bbox"])
        x1 = max(0, min(image_width - 1, x1))
        x2 = max(0, min(image_width - 1, x2))

        if x2 > x1:
            projection[x1:x2] = 1

    blank_ranges = []
    start = None
    min_blank_width = max(40, int(image_width * 0.015))

    for i, v in enumerate(projection):
        if v == 0 and start is None:
            start = i
        elif v == 1 and start is not None:
            if i - start >= min_blank_width:
                blank_ranges.append((start, i))
            start = None

    cuts = [0]

    for a, b in blank_ranges:
        mid = (a + b) // 2
        if mid - cuts[-1] > 100:
            cuts.append(mid)

    cuts.append(image_width)

    regions = []

    for i in range(len(cuts) - 1):
        rx1, rx2 = cuts[i], cuts[i + 1]

        region_items = []
        for it in items:
            x1, y1, x2, y2 = it["bbox"]
            cx = (x1 + x2) / 2
            if rx1 <= cx <= rx2:
                region_items.append(it)

        if region_items:
            regions.append({
                "region_index": len(regions),
                "region_type": "text",
                "bbox": [rx1, 0, rx2, image_height],
                "items": region_items
            })

    return regions


class ElectricalDrawingOCR:
    """
    消防电气图纸 OCR 主流程类

    功能:
        整合:
            - 投影切图
            - OCR
            - 坐标映射
            - 去重
            - 行重建
            - 区域恢复
            - 文本导出

    输出:
        JSON + TXT + 调试图
    """    
    def __init__(self, image_path, output_dir="ocr_output"):
        self.image_path = image_path
        self.output_dir = output_dir

        os.makedirs(output_dir, exist_ok=True)

        self.image = cv2.imread(image_path)

        if self.image is None:
            raise RuntimeError(f"无法读取图片：{image_path}")

        self.ocr = PaddleOCR(
            use_textline_orientation=True,
            lang="ch"
        )

    def run(self):
        """
        执行完整 OCR 流程

        流程:
        1. 图像预处理
        2. Patch 分割
        3. OCR
        4. 全局坐标映射
        5. 去重
        6. 区域划分
        7. 行恢复
        8. 文本后处理
        9. 输出 JSON/TXT

        返回:
        最终结构化结果 dict
        """        
        splitter = ProjectionSplitter(self.image, min_patch_size=300, margin=30)
        splitter.preprocess()

        patches = splitter.split_by_projection()

        split_vis_path = os.path.join(self.output_dir, "01_splits.jpg")
        splitter.visualize_splits(patches, split_vis_path)

        print(f"Patch 数量：{len(patches)}")
        print(f"分割调试图：{split_vis_path}")

        items = self.ocr_patches(patches)
        print(f"OCR 原始文本框数量：{len(items)}")

        items = self.clean_items(items)
        print(f"清洗后文本框数量：{len(items)}")

        h, w = self.image.shape[:2]

        regions = split_regions_by_x_projection(items, w, h)

        output_regions = []

        for region in regions:
            lines = reconstruct_lines(region["items"])
            text = merge_lines_to_text(lines)
            text = normalize_electrical_text(text)

            output_regions.append({
                "region_index": region["region_index"],
                "region_type": region["region_type"],
                "bbox": region["bbox"],
                "text": text,
                "lines": [
                    {
                        "line_index": i,
                        "text": normalize_electrical_text(merge_line_items(line)),
                        "bbox": get_line_bbox(line),
                        "elements": [
                            {
                                "text": it["text"],
                                "bbox": it["bbox"],
                                "conf": it["conf"],
                                "patch_id": it["patch_id"]
                            }
                            for it in line
                        ]
                    }
                    for i, line in enumerate(lines)
                ]
            })

        result = {
            "image_path": self.image_path,
            "width": w,
            "height": h,
            "patch_count": len(patches),
            "item_count": len(items),
            "regions": output_regions
        }

        self.export_result(result)
        self.visualize_ocr(items)

        return result

    def ocr_patches(self, patches):
        global_items = []

        for patch_id, (gx1, gy1, gx2, gy2) in enumerate(patches):
            patch_img = self.image[gy1:gy2, gx1:gx2]

            result = self.ocr.ocr(patch_img)

            if not result or not result[0]:
                continue

            ocr_result = result[0]

            # 新版 PaddleOCR 返回 dict-like OCRResult
            if hasattr(ocr_result, "keys"):
                rec_polys = ocr_result["rec_polys"]
                rec_texts = ocr_result["rec_texts"]
                rec_scores = ocr_result["rec_scores"]

                for i in range(len(rec_texts)):
                    text = rec_texts[i]

                    if not text or not text.strip():
                        continue

                    conf = float(rec_scores[i])
                    pts = np.array(rec_polys[i])
                    xmin, ymin = pts.min(axis=0)
                    xmax, ymax = pts.max(axis=0)

                    global_bbox = [
                        float(gx1 + xmin),
                        float(gy1 + ymin),
                        float(gx1 + xmax),
                        float(gy1 + ymax)
                    ]

                    global_items.append({
                        "text": text.strip(),
                        "bbox": global_bbox,
                        "conf": conf,
                        "patch_id": patch_id
                    })
            else:
                # 旧版 API 兼容
                for line in ocr_result:
                    bbox_local, text_info = line
                    text, conf = text_info

                    if not text or not text.strip():
                        continue

                    pts = np.array(bbox_local)
                    xmin, ymin = pts.min(axis=0)
                    xmax, ymax = pts.max(axis=0)

                    global_bbox = [
                        float(gx1 + xmin),
                        float(gy1 + ymin),
                        float(gx1 + xmax),
                        float(gy1 + ymax)
                    ]

                    global_items.append({
                        "text": text.strip(),
                        "bbox": global_bbox,
                        "conf": conf,
                        "patch_id": patch_id
                    })

        return global_items

    def clean_items(self, items):
        items = [
            it for it in items
            if it["conf"] >= 0.45 and len(it["text"].strip()) > 0
        ]

        return deduplicate_items(items, iou_threshold=0.65)

    def export_result(self, result):
        json_path = os.path.join(self.output_dir, "layout.json")
        txt_path = os.path.join(self.output_dir, "layout.txt")

        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)

        all_text = []

        for region in result["regions"]:
            if region["text"].strip():
                all_text.append(region["text"])

        with open(txt_path, "w", encoding="utf-8") as f:
            f.write("\n\n".join(all_text))

        print(f"JSON 输出：{json_path}")
        print(f"文本输出：{txt_path}")

    def visualize_ocr(self, items):
        vis = self.image.copy()

        for it in items:
            x1, y1, x2, y2 = map(int, it["bbox"])
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)

            label = it["text"][:10]
            cv2.putText(
                vis,
                label,
                (x1, max(0, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 255),
                1,
                cv2.LINE_AA
            )

        output_path = os.path.join(self.output_dir, "02_ocr_boxes.jpg")
        cv2.imwrite(output_path, vis)

        print(f"OCR 框调试图：{output_path}")


def main():
    if len(sys.argv) < 2:
        print("用法：python drawing_ocr.py ../input/page_5.png")
        return

    image_path = sys.argv[1]

    runner = ElectricalDrawingOCR(
        image_path=image_path,
        output_dir="ocr_output"
    )

    runner.run()


if __name__ == "__main__":
    main()