# check_device.py
import torch
import sys

def print_separator(title):
    print("\n" + "="*60)
    print(f" {title}")
    print("="*60)

print_separator("PyTorch GPU 环境全面诊断")

# 1. 基础PyTorch信息
print("1. PyTorch 版本:")
print(f"   {torch.__version__}")
print(f"   对应的CUDA编译版本: {torch.version.cuda}")

# 2. CUDA可用性检查 (最关键的指标)
print_separator("CUDA 与 GPU 检查")
cuda_available = torch.cuda.is_available()
print(f"2. CUDA 是否可用: {cuda_available}")

if not cuda_available:
    print("   ❌ CUDA不可用。可能原因:")
    print("   a) NVIDIA显卡驱动未安装或太旧")
    print("   b) 安装的PyTorch是CPU版本 (不包含'+cu'后缀)")
    print("   c) CUDA工具包未正确安装或环境变量未设置")
else:
    # 3. GPU详细信息
    device_count = torch.cuda.device_count()
    print(f"3. 可用的 GPU 数量: {device_count}")
    
    for i in range(device_count):
        print(f"\n   GPU {i} 详细信息:")
        print(f"   名称: {torch.cuda.get_device_name(i)}")
        print(f"   计算能力: {torch.cuda.get_device_capability(i)}")
        
        # 显存信息
        if torch.cuda.is_initialized():
            print(f"   总显存: {torch.cuda.get_device_properties(i).total_memory / 1e9:.2f} GB")
            print(f"   当前可用显存: {torch.cuda.memory_allocated(i) / 1e9:.2f} GB / {torch.cuda.memory_reserved(i) / 1e9:.2f} GB (已分配/保留)")
    
    # 4. 当前活动设备
    current_device = torch.cuda.current_device()
    print(f"\n4. 当前活动GPU设备索引: {current_device}")
    print(f"   PyTorch默认设备: {torch.device('cuda' if cuda_available else 'cpu')}")

# 5. Python与系统信息
print_separator("环境信息")
print(f"5. Python 版本: {sys.version}")
print(f"6. 操作系统平台: {sys.platform}")

# 6. 性能测试 (简单的张量运算)
print_separator("快速性能测试")
try:
    # 在CPU上运行
    cpu_tensor = torch.randn(5000, 5000)
    cpu_start = torch.cuda.Event(enable_timing=True) if cuda_available else None
    cpu_end = torch.cuda.Event(enable_timing=True) if cuda_available else None
    
    if cuda_available:
        cpu_start.record()
        cpu_result = cpu_tensor @ cpu_tensor.T
        cpu_end.record()
        torch.cuda.synchronize()
        cpu_time = cpu_start.elapsed_time(cpu_end)
    else:
        import time
        start = time.time()
        cpu_result = cpu_tensor @ cpu_tensor.T
        cpu_time = (time.time() - start) * 1000  # 转换为毫秒
    
    print(f"CPU矩阵乘法 (5000x5000): {cpu_time:.2f} ms")
    
    # 在GPU上运行 (如果可用)
    if cuda_available:
        gpu_tensor = cpu_tensor.cuda()
        torch.cuda.synchronize()
        
        gpu_start = torch.cuda.Event(enable_timing=True)
        gpu_end = torch.cuda.Event(enable_timing=True)
        
        gpu_start.record()
        gpu_result = gpu_tensor @ gpu_tensor.T
        gpu_end.record()
        torch.cuda.synchronize()
        
        gpu_time = gpu_start.elapsed_time(gpu_end)
        print(f"GPU矩阵乘法 (5000x5000): {gpu_time:.2f} ms")
        print(f"加速比: {cpu_time/gpu_time:.1f}x")
        
        # 验证结果一致性
        gpu_cpu_diff = torch.abs(cpu_result - gpu_result.cpu()).max()
        print(f"CPU/GPU计算结果最大差异: {gpu_cpu_diff:.6f} (应接近0)")
        
except Exception as e:
    print(f"性能测试失败: {e}")

print_separator("诊断建议")
if cuda_available:
    print("✅ 恭喜！PyTorch已成功识别你的GPU。")
    print("   接下来可以运行训练，速度将大幅提升。")
    print("   建议运行: python image_tool.py")
else:
    print("❌ PyTorch无法使用GPU加速。")
    print("   请按以下步骤排查:")
    print("   1. 确保已安装NVIDIA显卡驱动 (最新版)")
    print("   2. 重新安装支持CUDA的PyTorch: pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118")
    print("   3. 如果安装了CUDA 13.1，PyTorch的CUDA编译版本应显示为 'cu118' 或类似")
    print("   4. 重启电脑并重试")