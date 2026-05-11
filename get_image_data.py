# get_image_data.py
import os

# ===================== 基础路径配置 =====================

# 工程根目录
BASE_DIR = r"D:/project"
# 数据根目录（包含训练集和测试集）
DATA_ROOT = os.path.join(BASE_DIR, "data")

# 允许的图片后缀
ALLOWED_EXT = [".png", ".jpg", ".jpeg", ".bmp"]


def _resolve_image_path(image_path: str) -> str:
    """
    把传入的 image_path 统一转换成绝对路径。
    
    image_path 可以是：
    1. 相对 data 目录的路径，例如：'dataset_C/4.png' 或 'datatest_C/4.png'
    2. 绝对路径
    """
    if not image_path:
        raise ValueError("image_path 不能为空")
    
    # 如果已经是绝对路径，直接使用
    if os.path.isabs(image_path):
        full_path = image_path
    else:
        # 在data目录下查找
        full_path = os.path.join(DATA_ROOT, image_path)
    
    full_path = os.path.normpath(full_path)
    
    # 检查文件是否存在
    if not os.path.isfile(full_path):
        raise FileNotFoundError(f"图片不存在: {full_path}")
    
    return full_path


def get_image_data(image_path: str) -> str:
    """
    获取指定路径的图片，用于最终向用户展示。

    参数：
        image_path: 图片路径，可以是相对 data 目录的路径，
                    也可以是已经带盘符的绝对路径。

    返回：
        一个**可供显示的图片绝对路径**（字符串）。
        前端或其它代码可以直接用这个路径加载 / 显示图片。
    """
    full_path = _resolve_image_path(image_path)

    # 检查后缀
    ext = os.path.splitext(full_path)[1].lower()
    if ext not in ALLOWED_EXT:
        raise ValueError(f"不支持的图片格式: {ext}，文件：{full_path}")

    return full_path


# ===================== 简单自测 =====================
if __name__ == "__main__":
    # 测试训练集路径
    test_rel_path = os.path.join("dataset_C", "4.png")
    result_path = get_image_data(test_rel_path)
    print(f"训练集图片绝对路径：{result_path}")
    
    # 测试测试集路径
    test_test_path = os.path.join("datatest_C", "4.png")
    try:
        result_path = get_image_data(test_test_path)
        print(f"测试集图片绝对路径：{result_path}")
    except FileNotFoundError as e:
        print(f"测试集文件不存在，请确认路径：{test_test_path}")