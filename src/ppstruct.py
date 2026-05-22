from pathlib import Path
from paddleocr import PPStructureV3, PaddleOCR
import cv2
import numpy as np
import os
import re
import json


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

#合同识别测试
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


def _parse_id_card(text):
    """从身份证OCR文本提取结构化信息"""
    text = re.sub(r'<[^>]+>', '', text)
    result = {}
    m = re.search(r'姓\s*名\s*(\S+)', text)
    if m: result['name'] = m.group(1)
    m = re.search(r'性\s*别\s*([男女])', text)
    if m: result['gender'] = m.group(1)
    m = re.search(r'民\s*族\s*(\S+)', text)
    if m: result['ethnicity'] = m.group(1)
    m = re.search(r'出\s*生\s*(\d{4}年\d{1,2}月\d{1,2}日)', text)
    if m: result['birth'] = m.group(1)
    m = re.search(r'住\s*址\s*([\s\S]*?)(?=公民身份|\Z)', text)
    if m:
        addr = m.group(1).strip()
        addr = '\n'.join(line for line in addr.split('\n') if not re.match(r'^[A-Z\s\d]+$', line.strip()))
        result['address'] = re.sub(r'\s+', '', addr)
    m = re.search(r'公民身份号码\s*(\d{17}[\dXx])', text)
    if m: result['id_number'] = m.group(1)
    return result


# 身份证识别
def pipeline_v6(input_file):
    output = pipeline.predict(input=input_file)
    markdown_texts = []

    for res in output:
        md_info = res.markdown
        markdown_texts.append(md_info["markdown_texts"])

    raw_text = "\n\n".join(markdown_texts)
    return _parse_id_card(raw_text)
        
#合同识别
def pipeline_v7(input_file):
    output = pipeline.predict(input=input_file)
    low_ocr = _get_low_thresh_ocr()
    markdown_texts = []

    for i, res in enumerate(output):
        md_info = res.markdown
        page_text = md_info["markdown_texts"]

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

    return "\n\n".join(markdown_texts)


if __name__ == "__main__":
    resultstr=pipeline_v7("pdf/合同/26F-008邝德金天地项目.pdf")
    print(resultstr)
    # result = pipeline_v6("output/ces/12.jpg")
    # print(json.dumps(result, ensure_ascii=False, indent=2))
    print("\n✅ 全部完成！")