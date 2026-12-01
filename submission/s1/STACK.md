# S1 · STACK: từ phần cứng đến framework trên máy của tôi

Nguồn số: [`results/env.json`](../../results/env.json), `nvidia-smi`, `torch.cuda.get_device_properties(0)`.
Môi trường: GPU local trên laptop, chạy trong **WSL2** (Ubuntu 22.04) trên Windows 10.

## 1. Chuỗi stack

```
┌──────────────────────────────────────────────────────────────────────────────┐
│ Ứng dụng       lab/s1/pipeline.py  (ResNet-18, ảnh 64×64, AMP fp16)          │
├──────────────────────────────────────────────────────────────────────────────┤
│ Framework      PyTorch 2.11.0+cu128 · torchvision 0.26.0+cu128 · triton 3.6  │
│                Python 3.11.15 (venv .venv, uv)                                │
├──────────────────────────────────────────────────────────────────────────────┤
│ Thư viện GPU   cuDNN 9.19 (91900) · cuBLAS · NCCL 2.28.9                     │
│                → đóng gói trong wheel pip (nvidia-*-cu12), KHÔNG cài hệ thống │
├──────────────────────────────────────────────────────────────────────────────┤
│ CUDA runtime   12.8  (torch.version.cuda) — đi kèm wheel                     │
│                Kernel đã biên dịch cho: sm_75 sm_80 sm_86 sm_90 sm_100 sm_120 │
├──────────────────────────────────────────────────────────────────────────────┤
│ Driver user    libcuda.so (CUDA UMD 13.3, libs 610.59)                        │
│ mode (UMD)     nằm ở /usr/lib/wsl/lib/, do Windows mount vào WSL             │
├──────────────────────────────────────────────────────────────────────────────┤
│ Ảo hóa GPU     WSL2 kernel 6.18.58.1-microsoft · thiết bị /dev/dxg (dxgkrnl)  │
│                → chuyển lời gọi GPU từ Linux sang Windows (GPU-PV)            │
├──────────────────────────────────────────────────────────────────────────────┤
│ Driver kernel  NVIDIA Windows driver 610.91 (KMD) — cài trên Windows,         │
│ mode (KMD)     hỗ trợ CUDA tối đa 13.3                                         │
├──────────────────────────────────────────────────────────────────────────────┤
│ Phần cứng      NVIDIA GeForce RTX 3050 Laptop GPU · Ampere · compute 8.6      │
│                (sm_86) · 16 SM · 4 GB VRAM · TGP 60 W · tensor core fp16/bf16 │
│                CPU: Ryzen 5 5600H (WSL được cấp 6 vCPU, 5.8 GB RAM)           │
└──────────────────────────────────────────────────────────────────────────────┘
```

Điểm khác với Linux thường hoặc Colab:
- Trong WSL **không cài driver NVIDIA cho Linux**. Phần kernel-mode là driver Windows; WSL chỉ nhận thư viện user-mode (`libcuda.so`) qua `/usr/lib/wsl/lib/`. `dpkg -l` không có gói nvidia/cuda nào.
- CUDA runtime, cuDNN và cuBLAS đến từ **wheel PyTorch**, không phải CUDA Toolkit cài trên máy. Vì vậy không cần `nvcc`.

## 2. Quy tắc tương thích giữa các tầng

| Cặp tầng | Điều kiện | Trên máy tôi |
|---|---|---|
| Driver ↔ CUDA runtime | Driver phải tương thích với runtime; CUDA 12.x có minor-version compatibility trên driver đủ mới, nhưng tính năng mới/JIT có thể cần driver mới hơn | Driver 610.91 báo hỗ trợ CUDA 13.3, mới hơn runtime 12.8 |
| CUDA runtime ↔ GPU | Wheel phải chứa kernel (SASS) cho đúng kiến trúc GPU, hoặc PTX để JIT | arch list có `sm_86`|
| cuDNN ↔ CUDA runtime | cuDNN build cho cùng major CUDA | cuDNN 9.19 cho CUDA 12 (cùng wheel) |

## 3. Câu hỏi 1 · Wheel PyTorch build cho CUDA mới hơn mức driver hỗ trợ

Ví dụ: cài wheel `cu128` trên máy có driver cũ hơn mức driver được khuyến nghị cho CUDA 12.8.

- Không thể kết luận chỉ từ chuỗi “driver báo CUDA 12.2”: nhờ CUDA 12.x minor-version compatibility, runtime 12.8 vẫn có thể chạy trên một số driver 12.x đủ mới, nhưng tính năng mới/JIT PTX có thể không dùng được. Phải đối chiếu phiên bản driver thực tế với bảng tương thích NVIDIA.
- Nếu driver thấp hơn ngưỡng tương thích, PyTorch có thể báo *"The NVIDIA driver on your system is too old"*; khi gọi CUDA có thể gặp `CUDA driver version is insufficient for CUDA runtime version` (`cudaErrorInsufficientDriver`).
- **Tầng hỏng:** ranh giới giữa **CUDA runtime** (trong wheel) và **driver** (`libcuda` / KMD). Code và GPU có thể đúng; driver không cung cấp đủ API/tính năng cho runtime.
- **Cách sửa:** nâng driver (trên WSL là nâng driver **Windows**), hoặc cài wheel build cho CUDA phù hợp với driver cũ.
- Trên máy tôi, driver 610.91 báo hỗ trợ đến CUDA 13.3 nên runtime 12.8 chạy được. Không nên suy rộng kết quả này cho driver cũ hơn.

## 4. Câu hỏi 2 · Image chỉ build cho `sm_90` chạy trên GPU của tôi (sm_86)

- PyTorch cảnh báo: *"NVIDIA GeForce RTX 3050 Laptop GPU with CUDA capability sm_86 is not compatible with the current PyTorch installation. The current PyTorch install supports CUDA capabilities sm_90."*
- Lệnh GPU đầu tiên lỗi: `CUDA error: no kernel image is available for execution on the device` (`cudaErrorNoKernelImageForDevice`).
- **Lý do:** mã máy SASS build cho `sm_90` (Hopper) không chạy được trên Ampere 8.6. PTX của `compute_90` cũng không JIT ngược về kiến trúc cũ hơn, vì PTX chỉ JIT lên kiến trúc **mới hơn hoặc bằng**.
- **Tầng hỏng:** giữa **binary CUDA đã biên dịch** (framework/kernel trong image) và **phần cứng**. Driver và runtime vẫn có thể hoạt động bình thường; chỉ kernel không có mã phù hợp với sm_86.
- **Cách sửa:** dùng image hoặc wheel có `sm_86` trong `TORCH_CUDA_ARCH_LIST`. Kiểm tra bằng `torch.cuda.get_arch_list()`; trên máy tôi danh sách này có `sm_86`.

## 5. Verification ladder: tự cài stack trên GPU local

Kiểm từ dưới lên, mỗi bậc chỉ đạt khi bậc dưới đã đạt.

| Bậc | Lệnh | Kết quả trên máy tôi |
|---|---|---|
| 1. Phần cứng + driver Windows | `nvidia-smi` (trong WSL) | RTX 3050 Laptop, 4096 MiB, driver 610.91, CUDA UMD 13.3 |
| 2. Cầu nối WSL | `ls /dev/dxg /usr/lib/wsl/lib/libcuda.so` | cả hai tồn tại |
| 3. Python đúng phiên bản | `python --version` (trong `.venv`) | 3.11.15 |
| 4. Wheel có CUDA | `torch.__version__`, `torch.version.cuda` | `2.11.0+cu128`, `12.8` |
| 5. Runtime ↔ driver | `torch.cuda.is_available()` | `True` |
| 6. Kiến trúc khớp | `torch.cuda.get_device_capability(0)`, `torch.cuda.get_arch_list()` | `(8, 6)`, có `sm_86` |
| 7. cuDNN | `torch.backends.cudnn.version()` | `91900` |
| 8. Chạy kernel thật | `a = torch.randn(2048, 2048, device="cuda"); a @ a; torch.cuda.synchronize()` | OK |
| 9. Checker của lab | `python run.py check env` | ✓ GPU visible to PyTorch, ghi `results/env.json` |

Các bước cài: dùng driver NVIDIA có sẵn trên Windows → tạo `uv venv --python 3.11 .venv` → `uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128`. Không cài driver hay CUDA Toolkit bên trong WSL.
