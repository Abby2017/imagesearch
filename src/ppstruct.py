from pathlib import Path
from paddleocr import PPStructureV3, PaddleOCR
import cv2
import numpy as np
import os


# 模型根目录
MODEL_ROOT = os.path.join(os.path.expanduser("~"), ".paddlex", "official_models")

def _model_dir(name):
    """构造本地模型绝对路径"""
    return os.path.join(MODEL_ROOT, name)


output_path = Path("output")

pipeline = PPStructureV3(use_seal_recognition=True)

# 低阈值 PaddleOCR 实例（用于检测低对比度文字）
_low_thresh_ocr = None

def _get_low_thresh_ocr():
    global _low_thresh_ocr
    if _low_thresh_ocr is None:
        _low_thresh_ocr = PaddleOCR(
            lang="ch",
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            text_detection_model_dir=_model_dir("PP-OCRv5_server_det"),
            text_recognition_model_dir=_model_dir("PP-OCRv5_server_rec"),
            det_db_box_thresh=0.3,
        )
    return _low_thresh_ocr


def enhance_grayscale(img_bgr):
    """灰度 + CLAHE 对比度增强"""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)


def pipeline_v3(input_file):

    output = pipeline.predict(input=input_file)
    markdown_list = []
    markdown_images = []

    for res in output:
        md_info = res.markdown
        markdown_list.append(md_info)
        markdown_images.append(md_info.get("markdown_images", {}))

    markdown_texts = pipeline.concatenate_markdown_pages(markdown_list)

    mkd_file_path = output_path / f"{Path(input_file).stem}.md"
    mkd_file_path.parent.mkdir(parents=True, exist_ok=True)

    with open(mkd_file_path, "w", encoding="utf-8") as f:
        f.write(str(markdown_texts))

    for item in markdown_images:
        if item:
            for path, image in item.items():
                file_path = output_path / path
                file_path.parent.mkdir(parents=True, exist_ok=True)
                image.save(file_path)
    return mkd_file_path


def pipeline_v5(input_file):

    output = pipeline.predict(input=input_file)
    low_ocr = _get_low_thresh_ocr()
    markdown_texts = []
    markdown_images = {}

    for i, res in enumerate(output):
        md_info = res.markdown
        page_text = md_info["markdown_texts"]
        markdown_images.update(md_info.get("markdown_images", {}))

        # 灰度 + CLAHE 增强 + 低阈值 OCR（仅前2页）
        if i < 2:
            doc_img = res["doc_preprocessor_res"]["output_img"]
            enhanced = enhance_grayscale(doc_img)
            result = low_ocr.predict(enhanced)

            # 收集 PPStructureV3 已有文字，用于去重
            existing = set(page_text.replace("\n", "").replace(" ", ""))

            new_texts = []
            all_texts = []
            for r in result:
                for text, score in zip(r.get("rec_texts", []), r.get("rec_scores", [0])):
                    text = text.strip()
                    if not text:
                        continue
                    all_texts.append(f"{text}({score:.2f})")
                    if score > 0.3 and text not in existing:
                        new_texts.append(text)

            print(f"  [增强OCR] 第{i+1}页全部: {all_texts}")
            if new_texts:
                print(f"  [增强OCR] 第{i+1}页新增: {new_texts}")
                page_text += "\n\n" + "\n".join(new_texts)

        markdown_texts.append(page_text)

    mkd_file_path = output_path / f"{Path(input_file).stem}.md"
    mkd_file_path.parent.mkdir(parents=True, exist_ok=True)

    with open(mkd_file_path, "w", encoding="utf-8") as f:
        f.write("\n\n".join(markdown_texts))

    for path, image in markdown_images.items():
        file_path = output_path / path
        file_path.parent.mkdir(parents=True, exist_ok=True)
        image.save(file_path)


if __name__ == "__main__":
    #pipeline_v5("pdf/saomiao.pdf")
    pipeline_v5("output/saomiao/page_1.png")
    print("\n✅ 全部完成！")