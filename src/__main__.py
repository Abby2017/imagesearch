from pdf2image import convert_from_path
import cv2
import numpy as np
from imageocr import process_ocr

def pdf_to_drawing_images(pdf_path, output_dir="output", dpi=300):
    """
    扫描图纸专用：高分辨率 + 灰度优化 + 自动裁剪白边
    """
    import os
    os.makedirs(output_dir, exist_ok=True)
    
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
        
        save_path = f"{output_dir}/page_{i+1}.png"
        cv2.imwrite(save_path, img_cv)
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




if __name__ == "__main__":
    # 1. PDF转图片
    # pages = pdf_to_drawing_images("pdf/1_建筑电气工程竣工图.pdf", dpi=300)
    results = process_ocr("./output/page_2.png")
    print(f"\n识别到 {len(results)} 个文本区域:")
    for item in results:
        print(f"  文本: {item['text']}  |  置信度: {item['confidence']}") 

# 2. 对第一张图片进行OCR识别
    # if pages:
    #     first_page = pages[0]
    #     print(f"\n开始OCR识别: {first_page}")
    #     results = process_ocr(first_page)
    #     print(f"\n识别到 {len(results)} 个文本区域:")
    #     for item in results:
    #         print(f"  文本: {item['text']}  |  置信度: {item['confidence']}") 
            
    print("\n✅ 全部完成！")
