import os
from typing import List

# ===== 工程根目录 =====
PROJECT_DIR = r"D:/project"

# ===== 数据根目录 =====
DATA_DIR = os.path.join(PROJECT_DIR, "data")

# 支持的图片后缀
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tif", ".tiff")


def List_images(dataset_name: str) -> List[str]:
    """
    工具：List_images
    输入：dataset_name (例如 'dataset_A' 或 'datatest_A')
    输出：一个包含图片路径的列表
    """
    # 数据集目录直接构建在data目录下
    dataset_dir = os.path.join(DATA_DIR, dataset_name)
    
    if not os.path.isdir(dataset_dir):
        raise ValueError(f"数据集文件夹不存在: {dataset_dir}")
    
    image_paths: List[str] = []
    
    for root, _, files in os.walk(dataset_dir):
        for fname in files:
            if fname.lower().endswith(IMAGE_EXTS):
                full_path = os.path.join(root, fname)
                image_paths.append(full_path)
    
    image_paths.sort()
    
    # ===== 这里按数据集分别限制张数 =====
    max_per_dataset = {
        "dataset_A": 21,
        "datatest_A": 21,
        "dataset_B": 20,
        "datatest_B": 20,
        "dataset_C": 20,
        "datatest_C": 20,
    }
    
    # 使用数据集名称作为key
    max_n = max_per_dataset.get(dataset_name, len(image_paths))
    
    return image_paths[:max_n]


if __name__ == "__main__":
    # 自测：看一下每个数据集实际返回多少张
    for ds in ["dataset_A", "datatest_A", "dataset_B", "datatest_B", "dataset_C", "datatest_C"]:
        try:
            paths = List_images(ds)
            print(f"{ds} 共返回 {len(paths)} 张图片：")
            for p in paths[:3]:  # 只显示前3个
                print("  ", p)
            if len(paths) > 3:
                print(f"  ... 还有 {len(paths)-3} 张")
            print("-" * 40)
        except ValueError as e:
            print(e)