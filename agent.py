# agent.py
import json
from typing import Any, Dict

# ===== 1. 接入 LLM：使用 llm_client.chat + LLMConfig =====
from llm_client import chat, LLMConfig

# 全局的 LLM 配置（qwen）
LLM_CFG = LLMConfig(
    provider="deepseek",          # "qwen"
    model="deepseek-chat",        
    temperature=0.1,              # 做规划和总结建议温度低一点
    max_tokens=2048,
)

def call_llm(messages):
    """
    给本文件内部统一用的 LLM 调用接口。
    只关心 messages，不用每次传 cfg。
    """
    return chat(messages, LLM_CFG)


# ===== 2. 导入你的工具函数：List_images / classify_image / get_image_data =====
from List_images import List_images              # 数据集遍历
from classify_image import classify_image        # 你自己写的分类函数
from get_image_data import get_image_data        # 相对路径 -> 绝对路径


# ===================== 3. 任务解析：LLM -> 结构化任务 =====================

def analyze_user_query(user_query: str) -> Dict[str, Any]:
    """
    调用 LLM，把自然语言问题转换成结构化任务描述。
    返回的 task 至少包含：
        task_type: 任务类型字符串
        dataset:   "dataset_A"/"dataset_B"/"dataset_C" 或 "datatest_A"/"datatest_B"/"datatest_C"
        dataset_list: 多个数据集时使用，例如 ["datatest_C","dataset_B"]
        image_index: int 或 None
        target_label: str 或 None
        notes: 说明
    """
    system_prompt = """
你现在只扮演"任务解析器"，不是真正的聊天助手。

【非常重要的规则】：
1. 你不能说"无法访问数据集""不能读取本地文件"等话。
2. 你不能直接回答用户的问题。
3. 你只能根据用户问题，判断应该使用哪一种任务类型，并把结果写成 JSON。
4. 你必须只输出一段合法的 JSON 字符串，不能有任何多余文字、解释或代码块标记。

系统有这些工具（由 Python 调用，不是你执行）：

1. List_images(dataset: str) -> List[str]
   - 作用：列出指定数据集文件夹下所有图片的相对路径。
   - dataset 可以是 "dataset_A", "dataset_B", "dataset_C", "datatest_A", "datatest_B", "datatest_C"

2. classify_image(image_path: str) -> Any
   - 作用：对一张图片进行分类，返回标签（可以是数字或类别名称）。
   - image_path 是图片的相对路径，例如 "dataset_B/0.png" 或 "datatest_B/1.png"。

3. get_image_data(image_path: str) -> str
   - 作用：根据相对路径返回图片的绝对路径。

请你根据用户输入，选择合适的任务类型：

- 如果用户想"把某个数据集里的数字全部识别并求和"，
  task_type = "SUM_DIGITS_DATASET"

- 如果用户想"列出某个数据集的所有图片"，
  task_type = "LIST_IMAGES"

- 如果用户想"随机选一张或指定一张图片并识别"，
  task_type = "CLASSIFY_ONE"
  若用户提到"第 N 张"，image_index = N（整数）。

- 如果用户想"在某个数据集中，筛选出标签为某个值（例如 '鸟'、'cat'）的所有图片，
  统计有几张，并列出它们路径"，
  task_type = "FILTER_BY_LABEL"
  dataset = 对应数据集，例如 "datatest_B"
  target_label = 这个标签字符串，例如 "鸟" 或 "bird"

- 如果用户想"比较不同类别的图片数量，例如'动物 vs 交通工具谁更多'、
  '各种类别哪一类最多'、'每种标签各有多少张'"，
  task_type = "COUNT_LABELS_DATASET"
  dataset = 用户提到的数据集，例如 "datatest_B"

- 如果用户想"把某个数据集里的所有图片都分类并列出结果"，
  例如"请告诉我 datatest_C 中每一张图片的分类结果"，
  task_type = "CLASSIFY_ALL_DATASET"
  dataset = 用户提到的数据集，例如 "datatest_C"

- 如果用户在一句话里提到"在 A 和 B 中都找一张某标签的图片"，
  例如"请从 datatest_C 中找出一张'飞机'，并从 datatest_B 中也找出一张'飞机'"，
  task_type = "FIND_LABEL_IN_DATASETS"
  dataset_list = ["datatest_C", "datatest_B"] 这样的列表
  target_label = 这个标签字符串，例如 "飞机" 或 "airplane"

- 如果用户的问题和这些都无关，
  task_type = "DIRECT_ANSWER"

【特别注意数据集名称】：
- 当用户提到 "datatest_A"、"datatest_B"、"datatest_C" 时，直接使用这些名称
- 当用户提到 "测试集A"、"测试集B"、"测试集C" 时，转换为 "datatest_A"、"datatest_B"、"datatest_C"
- 当用户提到 "dataset_A"、"dataset_B"、"dataset_C" 时，直接使用这些名称
- 当用户提到 "训练集A"、"训练集B"、"训练集C" 时，转换为 "dataset_A"、"dataset_B"、"dataset_C"

输出格式必须严格是：

{
  "task_type": "...",
  "dataset": null 或 "dataset_A" / "datatest_A" / "dataset_B" / "datatest_B" / "dataset_C" / "datatest_C",
  "dataset_list": null 或 ["dataset_A", "datatest_B"],
  "image_index": null 或 整数,
  "target_label": null 或 字符串,
  "notes": "用几句话说明你的理解和假设"
}
"""

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user",   "content": user_query},
    ]

    raw = call_llm(messages)

    try:
        task = json.loads(raw)
    except Exception:
        # LLM 没按要求输出 JSON，就退回 DIRECT_ANSWER
        task = {
            "task_type": "DIRECT_ANSWER",
            "dataset": None,
            "dataset_list": None,
            "image_index": None,
            "target_label": None,
            "notes": f"无法解析为结构化任务，原始 LLM 输出：{raw}",
        }

    # 补全可能缺失的字段，避免后面 KeyError
    task.setdefault("dataset", None)
    task.setdefault("dataset_list", None)
    task.setdefault("image_index", None)
    task.setdefault("target_label", None)
    task.setdefault("notes", "")
    return task


# ===================== 4. 执行任务：Python 调用本地工具 =====================

def execute_task(task: Dict[str, Any]) -> Dict[str, Any]:
    """
    根据任务类型，调用本地 Python 工具函数，返回结构化结果。
    这里才会真正调用 List_images / classify_image / get_image_data。
    """
    task_type     = task.get("task_type")
    dataset       = task.get("dataset")
    dataset_list  = task.get("dataset_list")
    image_index   = task.get("image_index")
    target_label  = task.get("target_label")

    result: Dict[str, Any] = {"result_type": task_type}

    # 公共：中文标签 -> 英文标签 映射（动物/交通工具等）
    # agent.py 更新 zh2en 映射

# 公共：中文标签 -> 英文标签 映射（动物/交通工具等）
    zh2en = {
        "鸟": "bird",
        "小鸟": "bird",
        "猫": "cat",
        "小猫": "cat",
        "狗": "dog",
        "小狗": "dog",
        "马": "horse",
        "青蛙": "frog",
        "鹿": "deer",
        "船": "ship",
        "卡车": "truck",
        "汽车": "automobile",
        "汽车": "car",
        "飞机": "airplane",
        "飞机": "plane",
    }

    # 同时添加一个反向映射
    en2zh = {
        "bird": "鸟",
        "cat": "猫",
        "dog": "狗",
        "horse": "马",
        "frog": "青蛙",
        "deer": "鹿",
        "ship": "船",
        "truck": "卡车",
        "automobile": "汽车",
        "car": "汽车",
        "airplane": "飞机",
        "plane": "飞机",
    }

    # 1) 求数据集内数字之和（适合 dataset_A/datatest_A 这类数字图片）
    if task_type == "SUM_DIGITS_DATASET":
        if dataset is None:
            raise ValueError("SUM_DIGITS_DATASET 任务必须指定 dataset")

        image_paths = List_images(dataset)  # 比如 ["datatest_A/0.png", ...]

        total = 0
        details = []
        for idx, img_rel_path in enumerate(image_paths):
            label = classify_image(img_rel_path)
            try:
                digit = int(label)
            except Exception:
                digit = 0

            total += digit
            details.append({
                "index": idx,
                "image_path": img_rel_path,
                "label": label,
                "digit": digit,
            })

        result["dataset"] = dataset
        result["total"]   = total
        result["details"] = details
        return result

    # 2) 列出数据集所有图片
    elif task_type == "LIST_IMAGES":
        if dataset is None:
            raise ValueError("LIST_IMAGES 任务必须指定 dataset")

        image_paths = List_images(dataset)
        result["dataset"] = dataset
        result["images"]  = image_paths
        return result

    # 3) 识别一张图片（可以指定"第几张"）
    elif task_type == "CLASSIFY_ONE":
        if dataset is None:
            raise ValueError("CLASSIFY_ONE 任务必须指定 dataset")

        image_paths = List_images(dataset)
        if not image_paths:
            raise RuntimeError(f"{dataset} 中没有图片。")

        # 用户没指定 index 就默认第 0 张
        if image_index is None:
            index = 0
        else:
            # 假设用户说"第 1 张"就是 image_index=1 -> 程序内部变成 0
            if 1 <= image_index <= len(image_paths):
                index = image_index - 1
            else:
                index = max(0, min(image_index, len(image_paths) - 1))

        img_rel_path = image_paths[index]
        label        = classify_image(img_rel_path)
        abs_path     = get_image_data(img_rel_path)

        result["dataset"]        = dataset
        result["chosen_index"]   = index
        result["image_rel_path"] = img_rel_path
        result["image_abs_path"] = abs_path
        result["label"]          = label
        return result

    # 4) 按标签筛选：例如"datatest_B 中标签为'鸟'的图片有几张？分别是哪几张？"
    # agent.py 修改 FILTER_BY_LABEL 任务

    elif task_type == "FILTER_BY_LABEL":
        if dataset is None:
            raise ValueError("FILTER_BY_LABEL 任务必须指定 dataset")
        if not target_label:
            raise ValueError("FILTER_BY_LABEL 任务必须指定 target_label")

        target = str(target_label).strip()
        target = zh2en.get(target, target)   # 中文 -> 英文（或保持原样）
        
        print(f"[DEBUG] 目标标签（转换后）: '{target}'")
        print(f"[DEBUG] 可能匹配的英文变体: {[k for k, v in zh2en.items() if v == target]}")
        print(f"[DEBUG] 可能的中文标签: {en2zh.get(target, '无')}")

        image_paths = List_images(dataset)
        matched = []
        
        print(f"[DEBUG] 将检查 {len(image_paths)} 张图片")

        for i, img_rel_path in enumerate(image_paths, 1):
            try:
                pred = classify_image(img_rel_path)
                pred_str = str(pred).strip().lower()
                
                # 调试：显示前几张图片的分类结果
                if i <= 5:
                    print(f"[DEBUG] 图片 {i}: {img_rel_path} -> '{pred_str}'")
                
                # 检查是否匹配（更宽松的匹配）
                match = False
                target_lower = target.lower()
                
                # 1. 直接匹配
                if pred_str == target_lower:
                    match = True
                # 2. 检查同义词
                elif (target_lower == "airplane" and pred_str == "plane") or \
                    (target_lower == "plane" and pred_str == "airplane"):
                    match = True
                elif (target_lower == "automobile" and pred_str == "car") or \
                    (target_lower == "car" and pred_str == "automobile"):
                    match = True
                # 3. 检查反向映射
                elif pred_str in en2zh and en2zh[pred_str] == target:
                    match = True
                # 4. 检查中文标签
                elif pred_str in zh2en and zh2en[pred_str] == target_lower:
                    match = True
                
                if match:
                    matched.append({
                        "image_rel_path": img_rel_path,
                        "image_abs_path": get_image_data(img_rel_path),
                        "label": pred_str,
                    })
                    print(f"[DEBUG] ✅ 找到匹配: {img_rel_path} -> '{pred_str}'")
                    
            except Exception as e:
                print(f"[DEBUG] 分类图片 {img_rel_path} 时出错: {e}")

        print(f"[DEBUG] 总共找到 {len(matched)} 张匹配图片")

        result["dataset"]      = dataset
        result["target_label"] = target_label  # 保留用户原始说法
        result["count"]        = len(matched)
        result["matched"]      = matched
        return result

    # 5) 统计某数据集中每个标签的数量（用于"动物 vs 交通工具谁更多"）
    elif task_type == "COUNT_LABELS_DATASET":
        if dataset is None:
            raise ValueError("COUNT_LABELS_DATASET 任务必须指定 dataset")

        image_paths = List_images(dataset)
        label_counts: Dict[str, int] = {}
        label_to_paths: Dict[str, list] = {}

        for img_rel_path in image_paths:
            pred = classify_image(img_rel_path)
            label = str(pred).strip()

            label_counts[label] = label_counts.get(label, 0) + 1
            label_to_paths.setdefault(label, []).append(img_rel_path)

        result["dataset"]        = dataset
        result["label_counts"]   = label_counts
        result["label_to_paths"] = label_to_paths
        return result

    # 6) 对整个数据集的所有图片逐张分类（遍历全部）
    elif task_type == "CLASSIFY_ALL_DATASET":
        if dataset is None:
            raise ValueError("CLASSIFY_ALL_DATASET 任务必须指定 dataset")

        image_paths = List_images(dataset)
        results = []
        label_counts: Dict[str, int] = {}

        for img_rel_path in image_paths:
            pred = classify_image(img_rel_path)
            label_str = str(pred).strip()
            abs_path = get_image_data(img_rel_path)

            results.append({
                "image_rel_path": img_rel_path,
                "image_abs_path": abs_path,
                "label": label_str,
            })
            label_counts[label_str] = label_counts.get(label_str, 0) + 1

        result["dataset"]      = dataset
        result["results"]      = results          # 每张图片的分类结果
        result["label_counts"] = label_counts     # 各类出现次数（可选）
        return result

    # 7) 在多个数据集中，各找一张指定标签的图片
    elif task_type == "FIND_LABEL_IN_DATASETS":
        if not target_label:
            raise ValueError("FIND_LABEL_IN_DATASETS 任务必须指定 target_label")

        # dataset_list 可能是 null，就退回单个 dataset
        if not dataset_list:
            if dataset:
                dataset_list = [dataset]
            else:
                raise ValueError("FIND_LABEL_IN_DATASETS 任务必须指定 dataset_list 或 dataset")

        target = str(target_label).strip()
        target = zh2en.get(target, target)   # 中文 -> 英文（或保持原样）

        per_dataset_results = []

        for ds in dataset_list:
            ds_result = {"dataset": ds, "found": None}
            image_paths = List_images(ds)

            for img_rel_path in image_paths:
                pred = classify_image(img_rel_path)
                pred_str = str(pred).strip()

                if pred_str == target or (target == "airplane" and pred_str == "plane"):
                    ds_result["found"] = {
                        "image_rel_path": img_rel_path,
                        "image_abs_path": get_image_data(img_rel_path),
                        "label": pred_str,
                    }
                    break  # 只找第一张就停

            per_dataset_results.append(ds_result)

        result["datasets"]     = dataset_list
        result["target_label"] = target_label   # 保留用户原始说法
        result["results"]      = per_dataset_results
        return result

    # 8) 不需要工具的情况，交给 LLM 直接回答
    elif task_type == "DIRECT_ANSWER":
        result["message"] = "该任务不需要本地工具，直接由 LLM 回答。"
        return result

    # 兜底：未知任务
    else:
        result["message"] = f"未知任务类型：{task_type}"
        return result


# ===================== 5. 结果汇总：再让 LLM 说"人话" =====================

def generate_final_answer(
    user_query: str,
    task: Dict[str, Any],
    tool_result: Dict[str, Any],
) -> str:
    """
    把"用户问题 + 任务解析结果 + 工具执行结果"给 LLM，让它生成最终回答。
    """
    system_prompt = """
你是一个面向终端用户的中文智能助手。
现在你会拿到三类信息：
1. 用户的原始提问
2. 任务解析结果（task）
3. 工具执行结果（tool_result）

要求：
- 用中文回答。
- 重点给出结论（例如总和是多少、某标签有几张、哪些路径符合条件）。
- 不要详细描述你的思考过程或遍历数据集的步骤。
- 如果 tool_result 中包含 label_counts 字段，你可以利用常识：
  比如 cat/dog/bird/deer/frog/horse 通常属于"动物"，
      airplane/ship/truck/automobile/plane 通常属于"交通工具"，
  来回答类似"动物 vs 交通工具谁更多"的问题。
- 如果 tool_result 中包含 results 字段：
  * 对于"遍历所有图片并分类"的任务：请按"图片路径 -> 标签"的形式列出每张图片的分类结果；
  * 对于"在多个数据集中各找一张某标签的图片"的任务：请说明每个数据集中找到的那张图片的路径及标签，如果某个数据集中没有找到，也要说明没有找到。
- 如果 tool_result 中包含 matched 字段（按标签筛选的结果），请列出所有匹配的图片路径和标签。
"""

    user_content = f"""
【用户提问】
{user_query}

【任务解析结果 task（JSON）】
{json.dumps(task, ensure_ascii=False, indent=2)}

【工具执行结果 tool_result（JSON）】
{json.dumps(tool_result, ensure_ascii=False, indent=2)}

请根据这些信息，给出最终回答。
"""

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user",   "content": user_content},
    ]
    answer = call_llm(messages)
    return answer


# ===================== 6. 对外统一入口 =====================

def run_agent_once(user_query: str) -> str:
    """
    项目对外统一入口：给一句自然语言，返回一段自然语言回答。
    """
    print(f"\n[DEBUG] 用户查询: {user_query}")
    
    # 第一步：任务解析
    task = analyze_user_query(user_query)
    print(f"[DEBUG] 任务解析结果: {json.dumps(task, ensure_ascii=False)}")
    
    # 检查是否识别为测试集
    if task.get("dataset") and "datatest" in task.get("dataset"):
        print(f"[DEBUG] ✅ 识别为测试集: {task['dataset']}")
    elif task.get("dataset"):
        print(f"[DEBUG] ⚠️  识别为训练集: {task['dataset']}")
    
    # 如果是不需要工具的任务，直接交给 LLM 普通对话
    if task.get("task_type") == "DIRECT_ANSWER":
        print("[DEBUG] 使用DIRECT_ANSWER模式")
        messages = [
            {
                "role": "system",
                "content": "你是一个通用中文问答助手，请认真回答用户的问题。",
            },
            {"role": "user", "content": user_query},
        ]
        return call_llm(messages)
    
    # 第二步：调用本地工具执行任务
    try:
        tool_result = execute_task(task)
        print(f"[DEBUG] 工具执行结果类型: {tool_result.get('result_type')}")
        print(f"[DEBUG] 使用的数据集: {tool_result.get('dataset')}")
        if 'count' in tool_result:
            print(f"[DEBUG] 找到的图片数量: {tool_result['count']}")
    except Exception as e:
        print(f"[DEBUG] 工具执行出错: {e}")
        return f"执行任务时出错: {str(e)}"
    
    # 第三步：让 LLM 组织最终答案
    final_answer = generate_final_answer(user_query, task, tool_result)
    return final_answer


# ===================== 7. 命令行测试 =====================

if __name__ == "__main__":
    print("智能体已启动，输入问题，按回车发送。输入 exit 退出。")
    while True:
        try:
            q = input(">>> ")
        except EOFError:
            break

        if not q:
            continue
        if q.strip().lower() in ["exit", "quit"]:
            break

        try:
            ans = run_agent_once(q)
            print("\n[智能体回答]")
            print(ans)
            print("\n" + "=" * 40 + "\n")
        except Exception as e:
            print(f"[错误] {e}")