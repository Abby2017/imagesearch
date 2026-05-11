from pdf2image import convert_from_path
import cv2
import numpy as np
from imageocr import process_ocr, save_as_markdown

def pdf_to_drawing_images(pdf_path, output_dir="output", dpi=300):
    """
    扫描图纸专用：高分辨率 + 灰度优化 + 自动裁剪白边
    """
    import os
    filename = os.path.splitext(os.path.basename(pdf_path))[0]
    save_dir = os.path.join(output_dir, filename)
    os.makedirs(save_dir, exist_ok=True)

    # 转换：高dpi保证线条清晰，grayscale减少内存占用
    images = convert_from_path(
        pdf_path=pdf_path,
        dpi=dpi,              # 图纸建议300~400，默认200会模糊
        fmt="png",            # PNG无损，避免JPEG压缩伪影
        grayscale=True,       # 图纸多为黑白，灰度图提速50%+
        thread_count=2,       # CPU环境避免多线程争抢
        poppler_path=r"D:\pgf\poppler26\Library\bin"  # Windows需指定
    )
    
    saved_paths = []
    for i, img in enumerate(images):
        # OpenCV格式便于后续处理
        img_cv = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        
        # 【关键】自动裁剪白边（扫描图纸常有大量空白）
        gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)
        coords = cv2.findNonZero(gray)
        if coords is not None:
            x, y, w, h = cv2.boundingRect(coords)
            img_cv = img_cv[y:y+h, x:x+w]  # 裁剪有效区域
        
        save_path = f"{save_dir}/page_{i+1}.png"
        ok, buf = cv2.imencode('.png', img_cv)
        with open(save_path, 'wb') as f:
            f.write(buf)
        saved_paths.append(save_path)
        print(f"✓ 保存: {save_path} | 尺寸: {img_cv.shape}")
    
    return saved_paths

def preprocess_drawing(img, target_size=640):
    """
    工程图纸预处理流水线
    """
    # 1. 去噪：双边滤波保边缘
    img = cv2.bilateralFilter(img, d=9, sigmaColor=75, sigmaSpace=75)
    
    # 2. 对比度增强：CLAHE（避免过曝/欠曝）
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    l = clahe.apply(l)
    img = cv2.merge([l, a, b])
    img = cv2.cvtColor(img, cv2.COLOR_LAB2BGR)
    
    # 3. 二值化辅助（可选）：提取线条区域做ROI
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_OTSU + cv2.THRESH_BINARY_INV)
    
    # 4. 尺寸调整：YOLO输入尺寸（保持长宽比+padding）
    h, w = img.shape[:2]
    scale = target_size / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)
    img_resized = cv2.resize(img, (new_w, new_h))
    
    # padding到正方形（YOLO要求）
    canvas = np.zeros((target_size, target_size, 3), dtype=np.uint8) + 114  # YOLO默认灰底
    dx = (target_size - new_w) // 2
    dy = (target_size - new_h) // 2
    canvas[dy:dy+new_h, dx:dx+new_w] = img_resized
    
    return canvas, scale, (dx, dy)  # 返回缩放参数用于结果还原




def process_pdf(pdf_path, output_dir="output", dpi=300):
    """
    PDF全流程：转图 → OCR → 合并为一个Markdown文件

    Args:
        pdf_path: PDF文件路径
        output_dir: 输出根目录
        dpi: 转图分辨率

    Returns:
        str: 合并后的Markdown文件路径
    """
    import os

    # 1. PDF转图片
    page_paths = pdf_to_drawing_images(pdf_path, output_dir, dpi)
    print(f"共 {len(page_paths)} 页")

    # 2. 逐页OCR
    all_results = []
    for i, img_path in enumerate(page_paths):
        print(f"\n--- OCR 第 {i+1}/{len(page_paths)} 页 ---")
        results = process_ocr(img_path)
        all_results.extend(results)

    # 3. 合并输出为一个Markdown
    filename = os.path.splitext(os.path.basename(pdf_path))[0]
    md_path = os.path.join(output_dir, filename, f"{filename}.md")
    save_as_markdown(all_results, md_path)

    print(f"\n✅ 完成！共识别 {len(all_results)} 条文字，结果: {md_path}")
    return md_path


if __name__ == "__main__":
    #1. PDF转图片
    #pages = pdf_to_drawing_images("pdf/2025sjht.pdf", dpi=300)

    # # 2. 版面分析 + OCR识别
    # results = process_ocr("./output/2025sjht/page_4.png")
    # print(f"\n识别到 {len(results)} 个版面区域（按阅读顺序）:")
    # for item in results:
    #     bbox = item["bbox"]
    #     print(f"  [{item['label']}] {item['content']}")
    #     print(f"         位置: ({bbox[0]}, {bbox[1]}) - ({bbox[2]}, {bbox[3]})")

    # 3. 导出为 Markdown
    # save_as_markdown(results, "./output/2025sjht/page_4.md")
    process_pdf('pdf/saomiao.pdf')

    print("\n✅ 全部完成！")
