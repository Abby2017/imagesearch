from pathlib import Path
from paddleocr import PPStructureV3
import os


# 模型根目录
MODEL_ROOT = os.path.join(os.path.expanduser("~"), ".paddlex", "official_models")

def _model_dir(name):
    """构造本地模型绝对路径"""
    return os.path.join(MODEL_ROOT, name)


output_path = Path("output")

pipeline = PPStructureV3()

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
    markdown_texts = []
    markdown_images = {}

    for res in output:
        md_info = res.markdown
        markdown_texts.append(md_info["markdown_texts"])
        markdown_images.update(md_info.get("markdown_images", {}))

    mkd_file_path = output_path / f"{Path(input_file).stem}.md"
    mkd_file_path.parent.mkdir(parents=True, exist_ok=True)

    with open(mkd_file_path, "w", encoding="utf-8") as f:
        f.write("\n\n".join(markdown_texts))

    for path, image in markdown_images.items():
        file_path = output_path / path
        file_path.parent.mkdir(parents=True, exist_ok=True)
        image.save(file_path)


if __name__ == "__main__":
    pipeline_v5("pdf/saomiao.pdf")
    print("\n✅ 全部完成！")

