import cv2
import numpy as np
import multiprocessing
import os
from paddleocr import PaddleOCR, PPStructureV3

# 全局实例复用
_ocr_instance = None
_layout_instance = None

# 模型根目录
MODEL_ROOT = os.path.join(os.path.expanduser("~"), ".paddlex", "official_models")


def _model_dir(name):
    """构造本地模型绝对路径"""
    return os.path.join(MODEL_ROOT, name)


# 区域类型中文映射
LABEL_MAP = {
    "title": "标题",
    "doc_title": "文档标题",
    "text": "正文",
    "table": "表格",
    "figure": "图片",
    "header": "页眉",
    "footer": "页脚",
    "reference": "引用",
    "equation": "公式",
    "chart": "图表",
    "image": "图片",
    "list": "列表",
    "index": "索引",
}


def _get_ocr(lang="ch"):
    global _ocr_instance
    if _ocr_instance is None:
        _ocr_instance = PaddleOCR(
            lang=lang,
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            text_detection_model_dir=_model_dir("PP-OCRv5_server_det"),
            text_recognition_model_dir=_model_dir("PP-OCRv5_server_rec"),
            textline_orientation_model_dir=_model_dir("PP-LCNet_x1_0_textline_ori"),
        )
    return _ocr_instance


def _get_layout(lang="ch"):
    global _layout_instance
    if _layout_instance is None:
        _layout_instance = PPStructureV3(
            lang=lang,
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_table_recognition=False,
            use_formula_recognition=False,
            use_seal_recognition=False,
            use_chart_recognition=False,
            layout_detection_model_dir=_model_dir("PP-DocLayout_plus-L"),
            region_detection_model_dir=_model_dir("PP-DocBlockLayout"),
            text_detection_model_dir=_model_dir("PP-OCRv5_server_det"),
            text_recognition_model_dir=_model_dir("PP-OCRv5_server_rec"),
            textline_orientation_model_dir=_model_dir("PP-LCNet_x1_0_textline_ori"),
        )
    return _layout_instance


def _resize_if_large(image_path, max_side=4000):
    """图片超过 max_side 时缩放，返回 (图片数据, 缩放比例)"""
    with open(image_path, 'rb') as f:
        img_array = np.frombuffer(f.read(), dtype=np.uint8)
    img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
    h, w = img.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return img, 1.0
    scale = max_side / longest
    new_w, new_h = int(w * scale), int(h * scale)
    img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
    print(f"  图片缩放: {w}x{h} -> {new_w}x{new_h} (比例 {scale:.3f})")
    return img, scale


def _bbox_center(bbox):
    """从 [x1, y1, x2, y2] 或 4点多边形计算中心"""
    if len(bbox) == 4 and not isinstance(bbox[0], (list, np.ndarray)):
        # [x1, y1, x2, y2] 格式
        return (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2
    # 4点坐标 [[x,y], [x,y], [x,y], [x,y]]
    pts = np.array(bbox)
    return pts[:, 0].mean(), pts[:, 1].mean()


def _point_in_bbox(px, py, bbox):
    """判断点是否在 bbox [x1,y1,x2,y2] 内"""
    return bbox[0] <= px <= bbox[2] and bbox[1] <= py <= bbox[3]


def _get_layout_regions(img, scale):
    """用 PPStructureV3 做版面分析，返回布局区域列表"""
    layout = _get_layout()
    result = layout.predict(img)

    regions = []
    for res in result:
        if "parsing_res_list" not in res:
            continue
        for block in res["parsing_res_list"]:
            bbox = list(block.bbox)
            if scale != 1.0:
                bbox = [int(v / scale) for v in bbox]
            regions.append({
                "label": block.label,
                "bbox": bbox,
            })
    return regions


def _get_ocr_texts(img, scale):
    """用 PaddleOCR 做全图文字检测，返回所有文字列表"""
    ocr = _get_ocr()
    result = ocr.predict(img)

    texts = []
    for res in result:
        if "rec_texts" not in res:
            continue
        rec_texts = res["rec_texts"]
        rec_scores = res.get("rec_scores", [0] * len(rec_texts))
        rec_polys = res.get("rec_polys", [None] * len(rec_texts))
        for i, text in enumerate(rec_texts):
            text = text.strip()
            if not text:
                continue
            poly = rec_polys[i]
            bbox = None
            if poly is not None:
                pts = np.array(poly)
                if scale != 1.0:
                    pts = pts / scale
                # 转为 [x1, y1, x2, y2]
                bbox = [int(pts[:, 0].min()), int(pts[:, 1].min()),
                        int(pts[:, 0].max()), int(pts[:, 1].max())]
            texts.append({
                "text": text,
                "confidence": round(float(rec_scores[i]), 3),
                "bbox": bbox,
            })
    return texts


def _ocr_worker(img_bytes, shape, scale, queue):
    """子进程：PaddleOCR，隔离避免与 PPStructureV3 冲突"""
    img = np.frombuffer(img_bytes, dtype=np.uint8).reshape(shape)
    result = _get_ocr_texts(img, scale)
    queue.put(result)


def _layout_worker(img_bytes, shape, scale, queue):
    """子进程：PPStructureV3，隔离避免与 PaddleOCR 冲突"""
    img = np.frombuffer(img_bytes, dtype=np.uint8).reshape(shape)
    result = _get_layout_regions(img, scale)
    queue.put(result)


def _run_in_subprocess(target, img, scale, timeout=300):
    """在子进程执行目标函数，返回结果，崩溃返回空列表"""
    img_bytes = img.tobytes()
    shape = img.shape
    q = multiprocessing.Queue()
    p = multiprocessing.Process(target=target, args=(img_bytes, shape, scale, q))
    p.start()
    p.join(timeout=timeout)
    if p.is_alive():
        p.terminate()
        p.join()
        print(f"  ⚠ 子进程超时，已终止")
        return []
    if p.exitcode != 0:
        print(f"  ⚠ 子进程异常退出 (exitcode={p.exitcode})")
        return []
    if not q.empty():
        return q.get()
    return []


def _assign_label_to_text(text_item, layout_regions):
    """根据文字位置，归属到最近的版面区域"""
    if text_item["bbox"] is None or not layout_regions:
        return "其他"

    cx, cy = _bbox_center(text_item["bbox"])

    # 1. 优先找完全包含文字中心的区域
    for region in layout_regions:
        if _point_in_bbox(cx, cy, region["bbox"]):
            return LABEL_MAP.get(region["label"], region["label"])

    # 2. 找最近的区域（按中心距离）
    min_dist = float("inf")
    best_label = "其他"
    for region in layout_regions:
        rcx, rcy = _bbox_center(region["bbox"])
        dist = ((cx - rcx) ** 2 + (cy - rcy) ** 2) ** 0.5
        if dist < min_dist:
            min_dist = dist
            best_label = LABEL_MAP.get(region["label"], region["label"])

    return best_label


def _sort_by_reading_order(items):
    """按从上到下、从左到右排序"""
    if not items:
        return items

    scored = []
    for r in items:
        bbox = r["bbox"]
        if bbox:
            cy = (bbox[1] + bbox[3]) / 2
            cx = (bbox[0] + bbox[2]) / 2
            h = bbox[3] - bbox[1]
        else:
            cy, cx, h = 0, 0, 20
        scored.append((cy, cx, h, r))

    scored.sort(key=lambda x: x[0])

    avg_height = np.mean([h for _, _, h, _ in scored]) if scored else 50
    threshold = avg_height * 0.5

    lines = []
    current = [scored[0]]
    for item in scored[1:]:
        if abs(item[0] - current[-1][0]) <= threshold:
            current.append(item)
        else:
            lines.append(current)
            current = [item]
    lines.append(current)

    sorted_items = []
    for line in lines:
        line.sort(key=lambda x: x[1])
        sorted_items.extend(line)

    return [item[3] for item in sorted_items]


def process_ocr(image_path, lang="ch"):
    """
    双引擎 OCR：PaddleOCR 全图检测 + PPStructureV3 版面标注

    Returns:
        list: 按阅读顺序排列的结果，每项包含 label、bbox、content
    """
    img, scale = _resize_if_large(image_path)

    # 1. PaddleOCR 全图文字检测（子进程隔离）
    ocr_texts = _run_in_subprocess(_ocr_worker, img, scale)
    print(f"  PaddleOCR 检测到 {len(ocr_texts)} 条文字")

    # 2. PPStructureV3 版面分析（子进程隔离）
    layout_regions = _run_in_subprocess(_layout_worker, img, scale)
    print(f"  PPStructureV3 检测到 {len(layout_regions)} 个版面区域")

    # 3. 合并：给每条文字归属版面区域
    results = []
    for item in ocr_texts:
        label = _assign_label_to_text(item, layout_regions)
        results.append({
            "label": label,
            "bbox": item["bbox"],
            "content": item["text"],
            "confidence": item["confidence"],
        })

    # 4. 按阅读顺序排序
    results = _sort_by_reading_order(results)
    return results


def save_as_markdown(results, output_path):
    """
    将 OCR 识别结果保存为 Markdown 文档

    Args:
        results: process_ocr() 返回的结果列表
        output_path: 输出 .md 文件路径
    """
    lines = []
    prev_label = None

    for item in results:
        label = item["label"]
        content = item["content"]

        if label == "文档标题":
            lines.append(f"# {content}")
        elif label == "标题":
            # 标题前加空行（与上文分隔）
            if lines and lines[-1] != "":
                lines.append("")
            lines.append(f"## {content}")
        elif label == "表格":
            if lines and lines[-1] != "":
                lines.append("")
            lines.append(content)
        else:
            # 正文、其他：连续同类合并为段落
            if prev_label in ("文档标题", "标题", "表格") and lines and lines[-1] != "":
                lines.append("")
            lines.append(content)

        prev_label = label

    # 写入文件
    import os
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(f"  Markdown 已保存: {output_path}")
