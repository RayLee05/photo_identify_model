import os
from typing import Dict, List, Tuple

import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

# ===================== 基础路径配置 =====================
BASE_DIR = r"D:/project"
DATA_ROOT = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ALLOWED_EXT = [".png", ".jpg", ".jpeg", ".bmp"]

# ===================== 读取 index -> label 映射 =====================
def read_index_label_map(label_path: str) -> Dict[int, str]:
    labels: Dict[int, str] = {}
    with open(label_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            toks = line.split()
            idx = int(toks[0])
            lab = toks[-1]
            labels[idx] = lab
    return labels

# ===================== 自定义数据集 =====================
class SimpleImageDataset(Dataset):
    def __init__(self, root_dir: str, transform, max_images: int):
        self.root_dir = root_dir
        self.transform = transform

        # 找所有图片文件
        files = []
        for name in os.listdir(root_dir):
            path = os.path.join(root_dir, name)
            if not os.path.isfile(path):
                continue
            ext = os.path.splitext(name)[1].lower()
            if ext in ALLOWED_EXT:
                files.append(name)

        if not files:
            raise RuntimeError(f"No image files found in {root_dir}")

        def sort_key(fn: str):
            stem = os.path.splitext(fn)[0]
            return int(stem) if stem.isdigit() else stem

        files.sort(key=sort_key)
        self.image_files = files[:max_images]  # 用极大值实现无限制

        # 找 label 文件
        label_file = None
        for cand in ["label.txt", "labels.txt", "label"]:
            cand_path = os.path.join(root_dir, cand)
            if os.path.exists(cand_path):
                label_file = cand_path
                break
        if label_file is None:
            raise RuntimeError(f"{root_dir} 中没有找到 label/label.txt")

        # 读取编号 -> 标签
        idx2lab_all = read_index_label_map(label_file)

        self.indices: List[int] = []
        self.raw_labels: List[str] = []
        for fname in self.image_files:
            stem = os.path.splitext(fname)[0]
            if not stem.isdigit():
                raise RuntimeError(f"文件名不是纯数字: {fname}")
            idx = int(stem)
            if idx not in idx2lab_all:
                raise RuntimeError(f"{label_file} 中缺少图片编号 {idx} 的标签")
            self.indices.append(idx)
            self.raw_labels.append(idx2lab_all[idx])

        # 类别编码
        uniq = sorted(set(self.raw_labels))
        self.label2idx = {lb: i for i, lb in enumerate(uniq)}
        self.idx2label = {i: lb for lb, i in self.label2idx.items()}
        self.class_names = [self.idx2label[i] for i in range(len(self.idx2label))]
        self.labels = [self.label2idx[lb] for lb in self.raw_labels]

        # 每张图的「编号 -> 标签」映射
        self.index_to_label: Dict[int, str] = {
            idx: lb for idx, lb in zip(self.indices, self.raw_labels)
        }

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        fname = self.image_files[idx]
        path = os.path.join(self.root_dir, fname)
        img = Image.open(path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        label = self.labels[idx]
        return img, label

def build_loader(
    data_dir: str,
    transform,
    max_images: int,
    batch_size: int = 4,
) -> Tuple[DataLoader, SimpleImageDataset]:
    dataset = SimpleImageDataset(data_dir, transform, max_images=max_images)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    return loader, dataset

# ===================== 三个 CNN 模型（保留重构后的 SketchCNN） =====================
class MnistCNN(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))

class CifarCNN(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 8 * 8, 256),
            nn.ReLU(),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))

class SketchCNN(nn.Module):
    """重构后的深度模型，适配大量草图数据"""
    def __init__(self, num_classes: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.25),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.25),

            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.25),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))

# ===================== 训练函数（保留优化策略） =====================
def train_one_model(
    model: nn.Module,
    train_loader: DataLoader,
    device: torch.device,
    num_epochs: int = 30,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    is_sketch_model: bool = False,
):
    crit = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(
        model.parameters(),
        lr=lr if not is_sketch_model else 5e-4,
        weight_decay=weight_decay
    )
    scheduler = torch.optim.lr_scheduler.StepLR(
        opt,
        step_size=10 if is_sketch_model else 15,
        gamma=0.5
    )

    model.to(device)
    best_acc = 0.0
    for epoch in range(num_epochs):
        total = 0
        correct = 0
        loss_sum = 0.0

        model.train()
        for imgs, labels in train_loader:
            imgs = imgs.to(device)
            labels = labels.to(device)

            opt.zero_grad()
            out = model(imgs)
            loss = crit(out, labels)
            loss.backward()
            opt.step()

            loss_sum += loss.item() * imgs.size(0)
            _, preds = torch.max(out, 1)
            total += labels.size(0)
            correct += (preds == labels).sum().item()

        scheduler.step()
        avg_loss = loss_sum / total
        acc = correct / total
        if is_sketch_model and acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), os.path.join(MODELS_DIR, "best_model_C.pth"))

        if is_sketch_model:
            current_lr = opt.param_groups[0]['lr']
            print(f"[Epoch {epoch+1}/{num_epochs}] Loss={avg_loss:.4f}, Acc={acc:.4f}, Best_Acc={best_acc:.4f}, LR={current_lr:.6f}")
        else:
            print(f"[Epoch {epoch+1}/{num_epochs}] Loss={avg_loss:.4f}, Acc={acc:.4f}")

    model.eval()
    return model

# ===================== 主工具类（核心修改：C模型无图片限制） =====================
class ImageClassifierTool:
    def __init__(self, base_dir: str = BASE_DIR, force_retrain_C: bool = True):
        self.base_dir = base_dir
        self.data_root = DATA_ROOT
        self.models_dir = MODELS_DIR
        self.force_retrain_C = force_retrain_C

        self.dataset_configs = {
            "A": {
                "data_subdir": "dataset_A",
                "model_filename": "model_A.pth",
                "model_type": "mnist",
                "max_images": 60000,
                "epochs": 10,
                "transform": transforms.Compose([
                    transforms.Grayscale(num_output_channels=1),
                    transforms.Resize((28, 28)),
                    transforms.ToTensor(),
                    transforms.Normalize((0.1307,), (0.3081,))
                ]),
            },
            "B": {
                "data_subdir": "dataset_B",
                "model_filename": "model_B.pth",
                "model_type": "cifar",
                "max_images": 50000,
                "epochs": 40,
                "transform": transforms.Compose([
                    transforms.Resize((32, 32)),
                    transforms.ToTensor(),
                    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
                ]),
            },
            "C": {
                "data_subdir": "dataset_C",
                "model_filename": "model_C.pth",
                "model_type": "sketch",
                "max_images": 1000000,  # 极大值，实现无图片数量限制
                "epochs": 40,  # 优化后的训练轮次
                "batch_size": 16,  # 批量调整为16（适配大量数据，提升训练效率）
                "transform": transforms.Compose([
                    transforms.Grayscale(num_output_channels=1),
                    transforms.Resize((32, 32)),
                    transforms.RandomHorizontalFlip(p=0.5),
                    transforms.RandomRotation(15),
                    transforms.RandomResizedCrop(32, scale=(0.8, 1.0)),
                    transforms.ToTensor(),
                    transforms.Normalize((0.5,), (0.5,)),
                ]),
            },
        }

        self.models: Dict[str, nn.Module] = {}
        self.class_names: Dict[str, List[str]] = {}
        self.transforms: Dict[str, transforms.Compose] = {}
        self.index_to_label: Dict[str, Dict[int, str]] = {}

        self._prepare_all_models()

    def _create_model(self, model_type: str, num_classes: int) -> nn.Module:
        if model_type == "mnist":
            return MnistCNN(num_classes)
        elif model_type == "cifar":
            return CifarCNN(num_classes)
        elif model_type == "sketch":
            return SketchCNN(num_classes)
        else:
            raise ValueError(f"Unknown model type: {model_type}")

    def _prepare_all_models(self):
        for key, cfg in self.dataset_configs.items():
            data_dir = os.path.join(self.data_root, cfg["data_subdir"])
            model_path = os.path.join(self.models_dir, cfg["model_filename"])
            transform = cfg["transform"]
            max_images = cfg["max_images"]
            epochs = cfg["epochs"]
            batch_size = cfg.get("batch_size", 4)

            print(f"\n=== Preparing model for dataset_{key} ===")
            print(f"Data dir:   {data_dir}")
            print(f"Model path: {model_path}")
            print(f"Epochs:     {epochs}")
            print(f"Batch size: {batch_size}")
            print(f"Max images: {max_images}（实际使用所有可用图片）")

            loader, dataset = build_loader(
                data_dir=data_dir,
                transform=transform,
                max_images=max_images,
                batch_size=batch_size,
            )
            cur_class_names = dataset.class_names
            num_classes = len(cur_class_names)
            print(f"Used {len(dataset)} images (全部可用图片), num_classes = {num_classes}")
            print(f"Labels from current data: {cur_class_names[:10]}...")

            need_retrain = True
            index_to_label = dataset.index_to_label

            if key != "C" and os.path.exists(model_path):
                print("Existing model found, checking compatibility...")
                ckpt = torch.load(model_path, map_location=DEVICE)
                saved_classes = ckpt.get("class_names", None)
                saved_index_to_label = ckpt.get("index_to_label", None)

                if (
                    saved_classes is not None
                    and set(saved_classes) == set(cur_class_names)
                    and saved_index_to_label is not None
                ):
                    print("Checkpoint compatible, loading weights.")
                    model = self._create_model(cfg["model_type"], len(saved_classes))
                    model.load_state_dict(ckpt["model_state_dict"])
                    cur_class_names = list(saved_classes)
                    index_to_label = dict(saved_index_to_label)
                    need_retrain = False
                else:
                    print("Checkpoint outdated or label mismatch, will retrain.")
            else:
                if key == "C":
                    print("⚠️  Force retrain SketchCNN (C model) enabled!")

            if need_retrain:
                print("Start training from scratch...")
                model = self._create_model(cfg["model_type"], num_classes)
                model = train_one_model(
                    model=model,
                    train_loader=loader,
                    device=DEVICE,
                    num_epochs=epochs,
                    is_sketch_model=(key == "C"),
                )
                ckpt = {
                    "model_state_dict": model.state_dict(),
                    "class_names": cur_class_names,
                    "index_to_label": index_to_label,
                }
                torch.save(ckpt, model_path)
                print(f"Model saved to {model_path}")
                if key == "C":
                    print(f"Best C model saved to {os.path.join(MODELS_DIR, 'best_model_C.pth')}")
            else:
                model.eval()

            self.models[key] = model.to(DEVICE)
            self.class_names[key] = cur_class_names
            self.transforms[key] = transform
            self.index_to_label[key] = index_to_label

    @staticmethod
    def _normalize_dataset_name(name: str) -> str:
        n = name.strip().lower()
        if n in ["a", "dataset_a", "mnist"]:
            return "A"
        if n in ["b", "dataset_b", "cifar"]:
            return "B"
        if n in ["c", "dataset_c", "sketch"]:
            return "C"
        raise ValueError(f"Unsupported dataset_name: {name}")

    def predict(self, dataset_name: str, image_path: str) -> Dict:
        key = self._normalize_dataset_name(dataset_name)
        if key not in self.models:
            raise ValueError(f"Model for dataset {key} not prepared.")

        model = self.models[key]
        transform = self.transforms[key]
        class_names = self.class_names[key]

        img = Image.open(image_path).convert("RGB")
        x = transform(img).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            logits = model(x)
            probs = torch.softmax(logits, 1)
            pred_idx = int(torch.argmax(probs, 1).item())
            pred_prob = float(probs[0, pred_idx].item())

        return {
            "dataset": key,
            "image_path": image_path,
            "pred_class": class_names[pred_idx],
            "pred_index": pred_idx,
            "confidence": pred_prob,
        }

    def get_index_to_label(self, dataset_name: str) -> Dict[int, str]:
        key = self._normalize_dataset_name(dataset_name)
        if key not in self.index_to_label:
            raise ValueError(f"Labels for dataset {key} not prepared.")
        return self.index_to_label[key]

# ===================== 模块级统一接口 =====================
_global_tool: ImageClassifierTool = None

def get_tool() -> ImageClassifierTool:
    global _global_tool
    if _global_tool is None:
        _global_tool = ImageClassifierTool(force_retrain_C=True)
    return _global_tool

def predict(dataset_name: str, image_path: str) -> Dict:
    tool = get_tool()
    return tool.predict(dataset_name, image_path)

def get_labels(dataset_name: str) -> Dict[int, str]:
    tool = get_tool()
    return tool.get_index_to_label(dataset_name)

# ===================== 自测入口 =====================
if __name__ == "__main__":
    paths = [
        r"D:/project/data/dataset_A/0.png",
        r"D:/project/data/dataset_B/1.png",
        r"D:/project/data/dataset_C/1.png",
    ]
    for p in paths:
        if os.path.exists(p):
            if "dataset_A" in p:
                ds = "A"
            elif "dataset_B" in p:
                ds = "B"
            else:
                ds = "C"
            res = predict(ds, p)
            print(f"{p} -> 预测类别: {res['pred_class']}, 置信度: {res['confidence']:.4f}")

    print("\n所有模型训练/加载完成！")