# classify_image.py
import argparse
from pathlib import Path

import torch
from torchvision import transforms
from PIL import Image

# 直接复用 image_tool 里定义的内容，保证结构 & 路径一模一样
from image_tool import (
    BASE_DIR,
    DATA_ROOT,
    MODELS_DIR,
    DEVICE,
    MnistCNN,
    CifarCNN,
    SketchCNN,
)

# ====================== 每个数据集的配置 ======================

DATASET_CONFIG = {
    "A": {
        "subdir": "dataset_A",
        "model_file": "model_A.pth",
        "model_type": "mnist",
        "max_images": 60000,
        "transform": transforms.Compose([
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize((28, 28)),
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ]),
    },
    "B": {
        "subdir": "dataset_B",
        "model_file": "model_B.pth",
        "model_type": "cifar",
        "max_images": 50000,
        "transform": transforms.Compose([
            transforms.Resize((32, 32)),
            transforms.ToTensor(),
        ]),
    },
    "C": {
        "subdir": "dataset_C",
        "model_file": "model_C.pth",
        "model_type": "sketch",
        "max_images": 800,
        "transform": transforms.Compose([
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize((32, 32)),
            transforms.ToTensor(),
        ]),
    },
}

# 缓存，避免重复加载
_MODEL_CACHE = {}
_CLASS_CACHE = {}
_TRANSFORM_CACHE = {}


# ====================== 路径相关 ======================

def _resolve_image_path(image_path: str) -> Path:
    """
    尝试几种常见写法，把字符串路径变成真实存在的 Path：
      1) 原样
      2) BASE_DIR 下
      3) DATA_ROOT 下
    """
    p = Path(image_path)
    if p.is_file():
        return p

    candidates = [
        Path(BASE_DIR) / image_path,
        Path(DATA_ROOT) / image_path,
    ]
    for c in candidates:
        if c.is_file():
            return c

    raise FileNotFoundError(f"找不到图片文件：{image_path}")


def _detect_dataset_key(img_path: Path) -> str:
    """
    从路径中识别是 A/B/C 哪个数据集：
    """
    # 将路径字符串转换为小写，统一处理
    path_str = str(img_path).lower().replace('\\', '/')
    
    # 检查路径中的关键词
    if 'datatest_a' in path_str or 'dataset_a' in path_str:
        return "A"
    elif 'datatest_b' in path_str or 'dataset_b' in path_str:
        return "B"
    elif 'datatest_c' in path_str or 'dataset_c' in path_str:
        return "C"
    
    raise ValueError(f"无法从路径 {img_path} 中识别出 dataset_A/B/C 或 datatest_A/B/C")


def _get_dataset_root(img_path: Path) -> Path:
    """返回 dataset_X 或 datatest_X 那一层目录本身。"""
    # 查找路径中是否包含数据集目录
    for parent in [img_path] + list(img_path.parents):
        parent_name = parent.name
        if parent_name in ("dataset_A", "dataset_B", "dataset_C", 
                          "datatest_A", "datatest_B", "datatest_C"):
            return parent
    raise ValueError(f"无法在路径 {img_path} 中找到数据集根目录。")


# ====================== 根据数据集创建对应模型 ======================

def _create_model(dataset_key: str, num_classes: int):
    if dataset_key == "A":
        return MnistCNN(num_classes)
    elif dataset_key == "B":
        return CifarCNN(num_classes)
    elif dataset_key == "C":
        return SketchCNN(num_classes)
    else:
        raise ValueError(f"未知数据集 key: {dataset_key}")


def _load_model_and_classes(dataset_key: str, dataset_root: Path):
    """
    加载对应数据集的模型和类别名：
      - 从 MODELS_DIR/model_X.pth 读取 checkpoint
      - 结构用 image_tool 里的 CNN
      - class_names 用 checkpoint 里的 'class_names'
    """
    if dataset_key in _MODEL_CACHE:
        return (
            _MODEL_CACHE[dataset_key],
            _CLASS_CACHE[dataset_key],
            _TRANSFORM_CACHE[dataset_key],
        )

    cfg = DATASET_CONFIG[dataset_key]
    model_path = Path(MODELS_DIR) / cfg["model_file"]

    if not model_path.exists():
        raise FileNotFoundError(f"找不到模型文件：{model_path}")

    ckpt = torch.load(model_path, map_location=DEVICE)

    if not isinstance(ckpt, dict) or "model_state_dict" not in ckpt:
        raise RuntimeError(f"{model_path} 不是预期的 checkpoint 格式。")

    state_dict = ckpt["model_state_dict"]
    class_names = ckpt.get("class_names", None)

    if class_names is None:
        raise RuntimeError(f"{model_path} 中没有保存 class_names 字段。")

    num_classes = len(class_names)
    model = _create_model(dataset_key, num_classes)

    # 严格加载，结构不一致就直接报错，方便你发现问题
    model.load_state_dict(state_dict)

    model.to(DEVICE)
    model.eval()

    _MODEL_CACHE[dataset_key] = model
    _CLASS_CACHE[dataset_key] = class_names
    _TRANSFORM_CACHE[dataset_key] = cfg["transform"]

    return model, class_names, cfg["transform"]


# ====================== 对外主函数 ======================

def classify_image(image_path: str) -> str:
    """
    输入：
        任意一张图片所在路径，例如：
            data/dataset_A/9.png
            D:/project/data/dataset_B/6.png
    功能：
        自动识别属于 A/B/C 哪个数据集，
        加载对应的模型，输出预测类别字符串
        （数字 / 动物名称等，与 image_tool.predict 一致）。
    """
    img_path = _resolve_image_path(image_path)
    dataset_key = _detect_dataset_key(img_path)
    dataset_root = _get_dataset_root(img_path)

    model, class_names, transform = _load_model_and_classes(dataset_key, dataset_root)

    # 和 image_tool.predict 完全一致：先 RGB，再做各自 transform
    img = Image.open(str(img_path)).convert("RGB")
    x = transform(img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = model(x)
        pred_idx = int(torch.argmax(logits, dim=1).item())

    # 根据数据集类型返回对应的标签
    if dataset_key == "A":
        # 数据集A：MNIST数字，直接返回数字
        if 0 <= pred_idx < len(class_names):
            return str(class_names[pred_idx])
        else:
            return str(pred_idx)
    
    elif dataset_key == "B":
        # 数据集B：CIFAR-10类别，需要将数字映射到类别名称
        # CIFAR-10标准映射（数字0-9到类别）
        cifar10_mapping = {
            0: "airplane",
            1: "automobile", 
            2: "bird",
            3: "cat",
            4: "deer",
            5: "dog",
            6: "frog",
            7: "horse",
            8: "ship",
            9: "truck"
        }
        
        # 将pred_idx映射到类别名称
        if pred_idx in cifar10_mapping:
            label = cifar10_mapping[pred_idx]
            # 根据datatest_B的标签文件，调整标签名称以匹配
            # datatest_B的label.txt中使用的是"plane"而不是"airplane"
            # 使用"car"而不是"automobile"
            if label == "airplane":
                return "plane"
            elif label == "automobile":
                return "car"
            else:
                return label
        else:
            # 如果pred_idx不在0-9范围内，返回数字字符串
            return str(pred_idx)
    
    elif dataset_key == "C":
        # 数据集C：草图类别，直接返回class_names中的类别名称
        if 0 <= pred_idx < len(class_names):
            return str(class_names[pred_idx])
        else:
            return str(pred_idx)
    
    else:
        return str(pred_idx)


def main():
    parser = argparse.ArgumentParser(
        description="classify_image: 对单张图片进行分类，自动选择 A/B/C 模型"
    )
    parser.add_argument(
        "image_path",
        type=str,
        help="图片路径，例如 data/dataset_A/0.png 或 D:/project/data/dataset_B/6.png",
    )
    args = parser.parse_args()

    pred = classify_image(args.image_path)
    print(pred)


if __name__ == "__main__":
    main()