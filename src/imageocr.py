import paddle
import cv2
import numpy as np
from paddleocr import PaddleOCR

# 修复 PaddlePaddle 3.x 的 PIR 属性转换 bug
paddle.set_flags({'FLAGS_enable_pir_in_executor': False})

# OCR 实例（全局复用，避免重复加载模型）
_ocr_instance = None


def _get_ocr(lang="ch"):
    global _ocr_instance
    if _ocr_instance is None:
        _ocr_instance = PaddleOCR(
            lang=lang,
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
        )
    return _ocr_instance


def _resize_if_large(image_path, max_side=4000):
    """
    图片超过 max_side 时缩放，返回 (图片数据, 缩放比例)
    比例为 1.0 表示未缩放
    """
    img = cv2.imread(image_path)
    h, w = img.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return img, 1.0
    scale = max_side / longest
    new_w, new_h = int(w * scale), int(h * scale)
    img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    print(f"  图片缩放: {w}x{h} -> {new_w}x{new_h} (比例 {scale:.3f})")
    return img, scale


def process_ocr(image_path, lang="ch"):
    """
    对图片进行OCR文字识别

    Args:
        image_path: 图片路径
        lang: 语言，默认中文(ch)

    Returns:
        list: 识别结果列表，每项包含 text(文本)、confidence(置信度)、bbox(坐标)
    """
    ocr = _get_ocr(lang)

    img, scale = _resize_if_large(image_path)
    result = ocr.predict(img)

    ocr_results = []
    for res in result:
        if hasattr(res, 'rec_texts'):
            texts = res.rec_texts
            scores = getattr(res, 'rec_scores', [0] * len(texts))
            polys = getattr(res, 'rec_polys', [None] * len(texts))
            for i, text in enumerate(texts):
                bbox = polys[i]
                if bbox is not None and scale != 1.0:
                    bbox = np.array(bbox) / scale
                ocr_results.append({
                    "text": text,
                    "confidence": round(float(scores[i]), 3),
                    "bbox": bbox.tolist() if hasattr(bbox, 'tolist') else bbox
                })

    return ocr_results
