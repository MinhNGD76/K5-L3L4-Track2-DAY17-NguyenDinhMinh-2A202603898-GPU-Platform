# S1 · OPTIMISE: thời gian thực sự đi đâu?

Máy: RTX 3050 Laptop 4 GB (sm_86, 16 SM) · WSL2 6 vCPU · torch 2.11.0+cu128. Chi tiết stack ở [STACK.md](STACK.md).
Nguồn số: [`results/s1/bench_<tag>.json`](../../results/s1/), [`profile_baseline_summary.json`](../../results/s1/profile_baseline_summary.json), [`profile_workers4_summary.json`](../../results/s1/profile_workers4_summary.json). Báo cáo tổng: `python run.py s1 report`.
Lượt export: **`compile`** → [`results/s1.json`](../../results/s1.json).

Các lượt trong bảng là số đo trên cùng máy, không phải bảo đảm hiệu năng cho GPU khác. Những tag tích lũy thay đổi từ tag trước; `pin-memory` được thử rồi hoàn tác. Các lần chạy chỉ có một epoch nên loss_tail là guard/điểm so sánh của bài lab, không phải đánh giá chất lượng mô hình tổng quát.

## Tóm tắt

| # | tag | thay đổi | train img/s | loss_tail | infer img/s | p50 ms | p95 ms | cold s | agree |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | baseline | — | 1009 | 1.926 | 2153 | 3.11 | 4.86 | 0.13 | 1.000 |
| 1 | workers4 | NUM_WORKERS 0→4 | 1001 | 1.877 | 2465 | 3.16 | 4.88 | 0.22 | 1.000 |
| 2 | gpu-preproc | uint8 32×32 → resize + normalize trên GPU | 1056 | 1.875 | 2852 | 3.11 | 3.53 | 0.20 | 0.9965 |
| 3 | infer-batch256 | INFER_BATCH 16→256 | 1055 | 1.910 | 6492 | 24.08 | 26.07 | 0.34 | 0.9950 |
| 4 | train-batch64 | BATCH_SIZE 16→64 | 2181 | 1.643 | 6631 | 24.32 | 24.54 | 0.30 | 0.9985 |
| 5 | amp | autocast fp16 + GradScaler | 2373 | 1.622 | 7902 | 16.98 | 17.60 | 0.24 | 0.9945 |
| 6 | channels-last | model + input NHWC | 2771 | 1.611 | 9425 | 12.09 | 12.93 | 0.23 | 0.9980 |
| 7 | pin-memory ✗ | pin_memory + non_blocking (đã hoàn tác) | 2755 | 1.611 | 9294 | 12.23 | 14.40 | 0.28 | 0.9980 |
| 8 | no-item-sync | bỏ `loss.item()` mỗi bước | 2920 | 1.611 | 8908 | 11.92 | 13.31 | 0.26 | 0.9980 |
| 9 | workers0 | NUM_WORKERS 4→0 | 3233 | 1.611 | 16957 | 12.41 | 14.79 | 0.15 | 0.9980 |
| 10 | compile | `torch.compile` cho inference | 3112 | 1.611 | 17849 | 9.53 | 9.94 | 11.25 | 0.9980 |

- Tốt nhất so với baseline: inference **8.29×** (`compile`), train **3.20×** (`workers0`).
- Guard loss: loss_tail ≤ 1.15 × 1.926 = 2.215. Mọi lượt đạt.
- Agreement thấp nhất 0.9945 (`amp`), vẫn ≥ 0.98.
- Các tag cộng dồn, trừ `pin-memory`: tag này đã hoàn tác trước `no-item-sync`.
- **Nhiễu đo:** infer của `channels-last` → `no-item-sync` đổi 9425 → 8908 img/s dù code inference không đổi (−5.5%). Đây là bằng chứng phép đo đầu-cuối có dao động; không nên kết luận một thay đổi nhỏ hơn cỡ này là thắng/thua nếu chưa chạy lặp và so median. Với tag batch 256 chỉ có 8 batch inference, p95 trong report thực chất là batch chậm nhất trong 8 mẫu, không phải ước lượng tail ổn định.

## Baseline: đo trước khi sửa

Profile (median mỗi bước train, batch 16): **chờ dữ liệu 5.9 ms**, **move+compute 15.0 ms**.
Inference: p50 3.11 ms cho `infer_step` với batch 16, tương đương khoảng 5,140 ảnh/s theo phép chia `16 / 0.00311`. Bộ đếm này chỉ bấm quanh `infer_step`; nó không tính lấy batch từ DataLoader, chuyển input lên GPU hay phần điều phối. Throughput đầu-cuối là 2,153 ảnh/s, thấp hơn khoảng 58% so với con số suy ra từ p50, nên chi phí ngoài đoạn được bấm giờ đáng kể.

**Nút thắt tôi thấy ở baseline:** profile train cho median chờ batch 5.9 ms so với 15.0 ms move+compute: GPU/compute là phần lớn thời gian mỗi bước, nhưng data loader vẫn để hở khoảng 28% tổng hai khoảng đo. Inference có lát `infer_step` ngắn, nhưng benchmark đầu-cuối còn tính nạp batch, truyền dữ liệu và Python/loader; vì vậy không thể dùng riêng p50 để dự báo throughput thực. Với tensor ảnh đầu vào fp32 đã resize, riêng batch 16 chiếm khoảng 16 × 3 × 64 × 64 × 4 = 786,432 byte = 0.75 MiB, tức khoảng 0.018% của 4 GiB; đây chỉ là input, không phải tổng VRAM (activation, weights, gradient và workspace mới chiếm thêm đáng kể). Trong starter baseline, lấy `loss.item()` để lưu loss ở mỗi batch đồng bộ CPU với GPU một lần mỗi bước; đây là một nguồn chờ khác ngoài compute.

---

## 1 · workers4

- **Nút thắt trước khi sửa:** profile baseline ghi chờ dữ liệu 5.9 ms/bước; đó là khoảng có thể thử giảm bằng worker, dù nhỏ hơn 15.0 ms move+compute.
- **Thay đổi:** `NUM_WORKERS = 0 → 4`.
- **Trước → sau:**
  - chờ dữ liệu 5.9 → **1.4 ms**/bước (profile);
  - train 1009 → 1001 img/s;
  - infer 2153 → 2465 img/s (+14%);
  - cold 0.13 → 0.22 s.
- **Vì sao:** chờ dữ liệu giảm 4.5 ms nhưng compute vẫn khoảng 16 ms/bước và là phần dài hơn. Bench tổng hợp không tách profile do đó việc rút ngắn đoạn chờ không tự động rút ngắn thời gian compute đang chi phối. Số train 1009→1001 img/s cũng không cho thấy cải thiện có ý nghĩa. Bốn worker cần khởi tạo process và DataLoader, làm cold start tăng 0.13→0.22s dẫn đến chi phí khởi động không được bù bởi một epoch ngắn.

## 2 · gpu-preproc

- **Nút thắt trước khi sửa:** Dataset/transform trên CPU dùng PIL để resize 32×32 lên 64×64 và chuyển sang float trước khi copy lên GPU. Vì vậy CPU làm resize và PCIe mang tensor float đã phóng lớn. Một ảnh float32 3×64×64 là 48 KiB; thay đổi chuyển tensor uint8 3×32×32 chỉ 3 KiB/ảnh, giảm 16 lần (batch 16: 768 KiB xuống 48 KiB), rồi resize/normalize trên GPU.
- **Thay đổi:** Dataset trả tensor uint8 (3,32,32), không dùng PIL. Hàm `gpu_preprocess` trên GPU làm `/255` → `F.interpolate(bilinear, align_corners=False)` lên 64×64 → normalize.
- **Trước → sau:**
  - infer 2465 → **2852** img/s;
  - p95 4.88 → **3.53** ms;
  - train 1001 → 1056;
  - agreement 1.000 → 0.9965.
- **Vì sao:** PIL resize rồi lượng tử hóa kết quả về uint8 trước khi `ToTensor`; `F.interpolate` GPU thực hiện nội suy trên float và giữ giá trị phân số đến bước normalize. Hai pipeline gần nhau nhưng không bit-identical, nên một số ảnh đổi lớp argmax. Agreement 0.9965 nghĩa là 99.65% dự đoán vẫn khớp, cao hơn ngưỡng 0.98.

## 3 · infer-batch256

- **Nút thắt trước khi sửa:** batch nhỏ chỉ đưa 16 ảnh qua mỗi lần gọi model; chi phí mỗi lần gọi/điều phối chiếm phần đáng kể so với lượng tính toán hữu ích. p50 là thời gian `infer_step`, không phải toàn bộ thời gian nạp và truyền batch.
- **Thay đổi:** `INFER_BATCH = 16 → 256`.
- **Trước → sau:**
  - infer 2852 → **6492** img/s (3.02× so với baseline);
  - p50 3.11 → **24.08** ms;
  - p95 3.53 → 26.07 ms.
- **Vì sao:** batch lớn amortize chi phí gọi model trên nhiều ảnh nên throughput tăng 3.02× so với baseline, trong khi thời gian xử lý một batch tăng gần tỷ lệ với số ảnh. Với SLO 200 ms, batch 256 có p95 quan sát 26.07 ms nên là điểm khởi đầu hợp lý nếu ưu tiên throughput; tuy nhiên số đo này chưa gồm thời gian chờ gom batch ở hàng đợi và chỉ có 8 batch mẫu. Nếu SLO là latency đầu-cuối cho từng request, phải cộng queueing/batch-formation delay hoặc dùng batch nhỏ/dynamic batching.

## 4 · train-batch64

- **Nút thắt trước khi sửa:** baseline batch 16 tạo 625 optimizer step/epoch và chỉ train khoảng 1,009 ảnh/s. Sau khi xử lý input, tăng batch là thử nghiệm để tăng lượng công việc hữu ích mỗi lần launch, nhưng cần giữ loss trong giới hạn.
- **Thay đổi:** `BATCH_SIZE = 16 → 64`, giữ `lr=0.05`.
- **Thử trước khi bench** (đo ngoài bench, không tạo file kết quả):

  | BATCH_SIZE | img/s | steps | loss_tail |
  |---:|---:|---:|---:|
  | 32 | 1756 | 313 | 1.767 |
  | 64 | 2460 | 157 | 1.642 |
  | 128 | 2912 | 79 | 1.822 |

- **Trước → sau:**
  - train 1055 → **2181** img/s;
  - epoch 9.48 → 4.58 s;
  - loss_tail 1.910 → **1.643**.
- **Vì sao:** batch 64 là điểm cân bằng quan sát được: thử trước cho 2,460 ảnh/s với loss_tail 1.642, còn batch 128 đạt 2,912 ảnh/s nhưng loss_tail xấu hơn, 1.822. Tôi giữ 64 vì loss thấp hơn trong lúc throughput đã tăng mạnh; 128 vẫn qua guard nhưng phần tốc độ thêm đổi lấy loss kém hơn. Batch lớn gom nhiều mẫu để ước lượng gradient ổn định hơn, nhưng có ít lần cập nhật optimizer hơn (625→157); loss sau một epoch phụ thuộc thứ tự/shuffle và lịch cập nhật, nên kết quả 1.643 tốt hơn không chứng minh batch lớn luôn hội tụ tốt hơn.

## 5 · amp

- **Nút thắt trước khi sửa:** phép tích chập/ma trận của ResNet chạy fp32, chưa tận dụng Tensor Cores fp16 trên Ampere sm_86.
- **Thay đổi:**
  - train: `torch.autocast(float16)` + `torch.amp.GradScaler`;
  - inference: `autocast(float16)`.
- **Trước → sau:**
  - infer 6631 → **7902** img/s;
  - p50 24.32 → **16.98** ms;
  - train 2181 → 2373;
  - agreement 0.9945.
- **Vì sao:** inference chủ yếu là forward convolution/matrix multiply nên được lợi rõ từ Tensor Cores (6,631→7,902 ảnh/s, khoảng +19%; p50 giảm 30%). Train còn backward, optimizer, input pipeline và đồng bộ; các phần đó không tăng tốc cùng tỷ lệ, nên tổng train chỉ tăng khoảng 9%. fp16 có exponent hẹp nên gradient nhỏ có thể underflow; GradScaler phóng đại loss/gradient rồi unscale trước khi update và bỏ step nếu phát hiện inf/NaN. Inference không backprop/gradient nên không cần scaler. Ampere có hỗ trợ bf16 với exponent rộng hơn (thường không cần scaler) nhưng mantissa ngắn hơn; lượt này không benchmark bf16 nên không kết luận nó nhanh/chính xác hơn từ số liệu hiện có.

## 6 · channels-last

- **Nút thắt trước khi sửa:** sau AMP, forward convolution vẫn có thể mất hiệu quả do layout NCHW mặc định không khớp tối ưu convolution channels-last của cuDNN/Tensor Cores.
- **Thay đổi:**
  - `build_model()` trả model dạng `channels_last`;
  - `gpu_preprocess` trả input dạng `channels_last`.
- **Trước → sau:**
  - infer 7902 → **9425** img/s;
  - p50 16.98 → **12.09** ms;
  - train 2373 → **2771**.
- **Vì sao:** `channels_last` lưu tensor theo thứ tự NHWC mà không đổi hình dạng logic; cuDNN có thể chọn đường convolution phù hợp hơn và giảm chi phí chuyển layout. Hiệu quả dễ thấy khi AMP dùng fp16/Tensor Cores; ở fp32, kernel hoặc chuyển đổi layout có thể triệt tiêu lợi ích. Đây là kết quả của cấu hình/máy này, không phải quy tắc rằng channels-last luôn nhanh hơn.

## 7 · pin-memory: thay đổi KHÔNG giúp gì

- **Nút thắt tôi giả định:** tôi kỳ vọng copy host→GPU đang chặn bước train; pinned host memory cùng `non_blocking=True` có thể cho CUDA DMA và chồng lấp copy với compute.
- **Thay đổi:** `pin_memory=True` cho hai loader, `non_blocking=True` khi train.
- **Trước → sau:**
  - train 2771 → 2755;
  - infer 9425 → 9294;
  - p95 12.93 → **14.40** ms;
  - cold 0.23 → 0.28 s.
- **Quyết định:** hoàn tác, không giữ trong các tag sau.
- **Vì sao không giúp:** sau `gpu-preproc`, batch train 64 chỉ chuyển 64 × 3 × 32 × 32 = 196,608 byte = 192 KiB uint8 (batch inference 256 là 768 KiB), nhỏ so với khoảng 12 ms cho một batch xử lý. Pinned memory không làm payload nhỏ hơn; việc pin/copy sang vùng host page-locked cũng có overhead, và `non_blocking` chỉ giúp khi có thể overlap transfer với công việc khác. Trên WSL đường GPU-PV vẫn qua ranh giới host/guest; pinned memory không bỏ được tầng đó. Số đo này không chứng minh WSL áp một giới hạn cụ thể nào: train giảm 0.6% (nhiễu), infer giảm 1.4% throughput, còn p95 quan sát tăng 11.4% nhưng chỉ có tám batch nên không ổn định. Không có bằng chứng đủ chắc rằng pin-memory giúp; tôi hoàn tác.

## 8 · no-item-sync

- **Nút thắt trước khi sửa:** train gọi `loss.item()` để lấy scalar về CPU mỗi step; thao tác này buộc CPU chờ GPU hoàn tất. Profile baseline cho thấy compute dài hơn data wait, nên giảm đồng bộ là tối ưu phần overhead còn lại chứ không phải tăng tốc kernel.
- **Thay đổi:** lưu `loss.detach()` trên GPU. Chỉ `.item()` khi in log (mỗi 100 bước), chuyển list loss về CPU một lần ở cuối.
- **Trước → sau:**
  - train 2771 → **2920** img/s (+5%);
  - loss_tail không đổi (1.611);
  - infer 9425 → 8908 (code inference không đổi → nhiễu).
- **Vì sao chỉ +5%:** `.item()` cho loss đã được dời ra khỏi mỗi step, nhưng với AMP, `GradScaler.step()` vẫn cần kiểm tra found-inf để quyết định có update optimizer không; đường kiểm tra này có thể đồng bộ CPU/GPU. Cứ mỗi 100 step còn có log `.item()`, và cuối epoch phải copy loss về CPU một lần. Phần compute/optimizer không biến mất nên mức tăng tổng chỉ 5%. Inference giảm 5.5% dù code inference không đổi, củng cố rằng chênh lệch nhỏ giữa lượt đo có nhiễu.

## 9 · workers0

- **Nút thắt trước khi sửa:** trong tag `channels-last`, throughput đầu-cuối tương ứng khoảng 0.21 s cho 2,000 ảnh trong khi 8 batch × p50 12.09 ms chỉ khoảng 0.097 s ở đoạn `infer_step`; phần chênh gồm DataLoader, transfer, sync và điều phối. Sau GPU preprocessing, worker chỉ lấy lát tensor uint8 từ RAM, collate batch và gửi đi; không còn resize/normalize PIL nặng trên CPU.
- **Thay đổi:** `NUM_WORKERS = 4 → 0`.
- **Trước → sau:**
  - infer 8908 → **16957** img/s (7.88× baseline);
  - train 2920 → **3233** (3.20×);
  - cold 0.26 → **0.15** s.
- **Vì sao:** ở tag 1, CPU còn làm tiền xử lý PIL nên bốn worker giảm data-wait trong profile (5.9→1.4 ms), dù compute vẫn giới hạn train. Đến tag 9, tiền xử lý đã chuyển lên GPU; worker process chủ yếu thêm khởi tạo, IPC/collate và tranh CPU với benchmark trên máy 6 vCPU. Bỏ worker giảm overhead đầu-cuối, train tăng 2,920→3,233 ảnh/s và cold giảm 0.26→0.15 s. Inference cũng tăng throughput trong khi p50 `infer_step` không tốt hơn (12.41 ms so với 11.92 ms); vì thế đây là cải thiện loader/điều phối và phép đo end-to-end, không phải kernel model nhanh lên.

## 10 · compile

- **Nút thắt trước khi sửa:** sau `workers0`, p50/p95 của `infer_step` lần lượt 12.41/14.79 ms; thử compile để giảm chi phí Python/dispatch và hợp thành/chọn kernel hiệu quả hơn cho forward inference.
- **Thay đổi:** `prepare_for_inference` trả `torch.compile(model)`; train giữ nguyên.
  Có cảnh báo *"Not enough SMs to use max_autotune_gemm mode"* vì GPU có 16 SM.
- **Trước → sau:**
  - p50 12.41 → **9.53** ms;
  - p95 14.79 → **9.94** ms;
  - infer 16957 → 17849 img/s (+5%, trong biên nhiễu);
  - **cold 0.15 → 11.25 s**.
- **Vì sao:** `torch.compile` trace/compile graph rồi tạo đường thực thi tối ưu hơn (có thể fusion một số phép toán và giảm launch/dispatch overhead); nó không biến đổi thuật toán hay bảo đảm mọi kernel đều nhanh hơn. p50 giảm 23% (12.41→9.53 ms), p95 quan sát giảm 33% (14.79→9.94 ms), nhưng throughput đầu-cuối chỉ tăng 5% (17,849 so với 16,957 ảnh/s), nằm trong nhiễu đã thấy giữa lượt chạy. Timer throughput còn gồm loader/transfer/điều phối; phần này không được compile tăng tốc. Chỉ có tám batch nên p95 ở đây là max mẫu, cần benchmark lặp khi muốn khẳng định tail. Cold tăng mạnh do compile/autotune ở lần dùng đầu; cảnh báo “Not enough SMs…” cũng cho biết GPU 16 SM không dùng được chế độ max-autotune GEMM mong muốn.

---

## Cold start và lựa chọn export

Cold start của lượt export `compile` là **11.25 s**, so với **0.15 s** của `workers0`. Theo `bench.py`, đồng hồ cold bắt đầu trước khi tạo model và load state dict; nó bao gồm dựng model, nạp weights, `prepare_for_inference` (có compile), tạo iterator/lấy batch đầu, chuyển batch lên GPU, chạy `infer_step` đầu tiên và synchronize. Vì vậy không thể quy toàn bộ 11.25 s cho riêng kernel inference; compile lần đầu là khác biệt chính của lượt này.

Tôi export `compile` vì chọn latency steady-state thấp hơn: p50/p95 quan sát giảm rõ, trong khi throughput chỉ nhích 5% và chưa vượt chắc chắn nhiễu. Đánh đổi là cold start thêm khoảng 11.1 s. Với autoscaling, trong khoảng khởi động `T_cold`, worker mới chưa phục vụ được request; ở arrival rate `λ`, lượng việc có thể đến thêm xấp xỉ `λ·T_cold`, cần headroom/replica sẵn hoặc queue đủ sức chứa. Vì vậy compile hợp với worker sống lâu, có warm-up và đủ tải để lợi ích steady-state bù chi phí ban đầu; chọn `workers0`/không compile phù hợp hơn cho scale-to-zero, worker ngắn hạn, tải thưa hoặc SLO nhạy với request đầu tiên. Cache compile có thể thay đổi cold ở triển khai khác, nhưng số liệu hiện tại không đo trường hợp đó.

## Tự kiểm

- Nếu chỉ được sửa **một** thứ để tăng train throughput, tôi chọn `BATCH_SIZE=64`: benchmark tăng 1009→2181 ảnh/s ở tag đó, loss_tail vẫn trong guard; nếu ưu tiên inference throughput thì `INFER_BATCH=256` nâng 2852→6492 ảnh/s. Profile baseline cho thấy compute 15.0 ms lớn hơn data wait 5.9 ms, nên batch size/compute là hướng có cơ sở hơn việc chỉ thêm worker.
- Throughput tăng không đồng nghĩa p95 latency giảm: batch 256 tăng ảnh/giây nhưng p95 mỗi batch tăng 3.53→26.07 ms. Theo số đo xử lý batch và SLO 200 ms, tôi chọn batch 256 để tăng throughput vì p95 đo được còn thấp hơn SLO; trước khi áp dụng cần cộng queueing/batch-formation latency và đo p95 đầu-cuối với nhiều mẫu.
