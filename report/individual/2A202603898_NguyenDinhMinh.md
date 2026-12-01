# Báo cáo cá nhân · Lab 17

## 1. Thông tin học viên

- Họ và tên: Nguyễn Đình Minh
- MSSV: 2A202603898
- Lớp: Chưa có trong repo — bổ sung trước khi nộp nếu biểu mẫu yêu cầu.
- Email: Chưa có trong repo — bổ sung trước khi nộp nếu biểu mẫu yêu cầu.
- Link repo bài nộp: https://github.com/MinhNGD76/K5-L3L4-Track2-DAY17-NguyenDinhMinh-2A202603898-GPU-Platform
- Ngày học Day17 theo lịch lớp: 1/12/2026
- Môi trường S1 và laptop S2: **cùng một laptop**.
  - GPU: NVIDIA GeForce RTX 3050 Laptop (Ampere, sm_86, 16 SM, 4 GB), driver Windows 610.91.
  - Hệ điều hành: WSL2 (Ubuntu 22.04, kernel 6.18), được cấp 6 vCPU và 5.8 GB RAM; CPU Ryzen 5 5600H.
  - Phần mềm: Python 3.11.15 (venv), PyTorch 2.11.0+cu128, cuDNN 9.19.
  - Nguồn: [`results/env.json`](../../results/env.json), [`results/local.json`](../../results/local.json).
- Nguồn S1: **số đo trên GPU thật của tôi**, không dùng fixture.

## 2. Tóm tắt cách làm

Các mốc đã làm:
- **CP1:** tạo venv Python 3.11; cài torch cu128; `check env`, `s1 data`, `check local` đều đạt.
- **CP2:**
  - profile baseline: chờ dữ liệu 5.9 ms, tính 15.0 ms mỗi bước;
  - 10 lượt tối ưu, mỗi lượt sửa một thứ;
  - export tag `compile`.
- **CP3:**
  - lưu và commit dự đoán (`4cd7861`) trước khi chạy matrix;
  - sửa `demo_spawn.py`, `run_processes`, viết `run_async`;
  - matrix 12/12 ô; scaling W1 với 1/2/4/8 process; fit Amdahl.
- **CP4:**
  - sửa 2 lỗi trong `shard.py`;
  - viết `policy_queue`, chạy mô phỏng hai policy, `s2 export` (`918f305`).
- **CP5:** chọn ứng dụng LogiX-VN cho 100 trạm; viết `design.yaml`, 4 manifest và `DESIGN.md`.

Tôi bắt đầu bằng profile S1 thay vì đoán nút thắt: baseline dành median 5.9 ms chờ dữ liệu và 15.0 ms cho move+compute. Sau đó tôi thay từng phần, giữ lại các tag và đối chiếu prediction/loss; các cải thiện chính đến từ tăng batch, AMP, channels-last và bỏ worker dư sau khi đã chuyển preprocessing lên GPU. Ở S2, matrix cho thấy lựa chọn concurrency phụ thuộc loại việc: process cho vòng Python giữ GIL, thread/async cho I/O, còn `hashlib` có thể chạy song song bằng threads vì nhả GIL. Tôi dùng các số đó để giải thích vì sao policy scale theo queue phù hợp hơn CPU utilization cho worker I/O-bound, rồi áp dụng queue, warm replicas và N+1 vào thiết kế LogiX-VN. Phần bằng chứng còn yếu là S3: throughput 2,000 img/s/T4, gateway capacity, WAN/SLO, chi phí và manifest đều là giả định thiết kế; chưa có load test triển khai thật trên T4.

## 3. Kết quả và bằng chứng

### S1 — GPU

- Phân tích: [STACK.md](../../submission/s1/STACK.md), [OPTIMISE.md](../../submission/s1/OPTIMISE.md)
- Kết quả export: [s1.json](../../results/s1.json), từ tag `compile`:
  - X_gpu = **17,849 img/s**, batch 256;
  - p95 **9.94 ms** mỗi batch;
  - T_cold **11.25 s**.
- Raw benchmark: [`results/s1/bench_<tag>.json`](../../results/s1/). Các tag theo thứ tự: `baseline`, `workers4`, `gpu-preproc`, `infer-batch256`, `train-batch64`, `amp`, `channels-last`, `pin-memory`, `no-item-sync`, `workers0`, `compile`.
- Profile: [`profile_baseline_summary.json`](../../results/s1/profile_baseline_summary.json), [`profile_workers4_summary.json`](../../results/s1/profile_workers4_summary.json)
- Tốt nhất so với baseline: inference **8.29×** (2,153 → 17,849 img/s), train **3.20×** (1,009 → 3,233 img/s). Agreement thấp nhất 0.9945; `loss_tail` 1.611, tốt hơn baseline 1.926.
- Thay đổi không giúp ích: `pin-memory`.
  - inference 9,425 → 9,294 img/s;
  - p95 12.93 → 14.40 ms;
  - cold start 0.23 → 0.28 s;
  - đã hoàn tác.
- Commit: `4cd7861`. Commit này gộp cả CP1 và S1; `pipeline_sha` của từng tag nằm trong `config` của mỗi file bench.

`gpu-preproc` đã giảm input train còn 192 KiB mỗi batch 64; việc pin/copy thêm vùng host-page-locked không loại bỏ overhead và `non_blocking` chỉ có ích nếu transfer chồng lấp được với compute. Kết quả train giảm 0.6%, inference giảm 1.4% throughput và cold tăng 0.05 s; p95 tăng nhưng chỉ có 8 batch nên chưa đủ mẫu để kết luận. Tôi hoàn tác thay đổi thay vì giữ một tối ưu không có lợi ích đo được.

### S2 — Cụm worker

- [Dự đoán ban đầu](../../submission/s2/predictions.yaml): `n_workers: 6`, commit `4cd7861`, trước matrix. Trong [`matrix.json`](../../results/s2/matrix.json), `predictions_mtime ≤ time`.
- Phân tích: [FINDINGS.md](../../submission/s2/FINDINGS.md) · Tổng hợp: [s2.json](../../results/s2.json) · Commit `918f305`
- Spawn: `python run.py s2 spawn` báo ✓ sau khi sửa [`demo_spawn.py`](../../lab/s2/demo_spawn.py).
- Matrix 12/12 ô với n = 6: W1 processes 3.52×; W2 threads 5.26×; W3 async 5.88×; W1 threads 0.95×.
- Scaling W1 processes: S(2/4/8) = 1.84 / 3.23 / 4.08 ([`scale_w1_processes.json`](../../results/s2/scale_w1_processes.json)). Amdahl **s ≈ 0.08** nếu fit n ≤ 6, s ≈ 0.13 nếu tính cả n = 8.
- Shard ([`shard.json`](../../results/s2/shard.json)): 6000 kiện xử lý đúng 1 lần, 0 trùng, 0 mất, imbalance 1.03×. Trước khi sửa: 294 trùng, 562 mất, imbalance 3.22×.
- Hai policy trên seed 1050, T_cold 11.25 s:

  | | cpu | queue |
  |---|---:|---:|
  | p95 chờ | 147 s | **3 s** |
  | Chi phí | 26,111 | **898** |

  Xem [`autoscale_cpu_sim.json`](../../results/s2/autoscale_cpu_sim.json), [`autoscale_queue_sim.json`](../../results/s2/autoscale_queue_sim.json).

Sai lệch tuyệt đối lớn nhất trong bảng matrix là dự đoán W2 processes 3.5× nhưng đo được 4.93× (thiếu 1.43×). Tôi đã đánh giá thấp việc `hashlib.update()` trên khối 1 MiB nhả GIL; cả threads lẫn processes tận dụng được nhiều core. Bài học là phải xét nơi thời gian thực thi nằm—Python bytecode, thư viện C hay I/O wait—thay vì chỉ nhìn tên chế độ chạy; và cần tính cả overhead spawn/IPC trong dự đoán.

### S3 — Thiết kế scale

- Ứng dụng: **LogiX-VN Parcel Classifier cho 100 trạm**, λ peak 700 img/s, SLO p95 300 ms.
- File: [design.yaml](../../submission/s3/design.yaml), [DESIGN.md](../../submission/s3/DESIGN.md). Tám câu hỏi nằm ở mục 1–8 của DESIGN.md.
- Manifest:
  - [classifier.yaml](../../submission/s3/manifests/classifier.yaml)
  - [classifier-autoscale.yaml](../../submission/s3/manifests/classifier-autoscale.yaml)
  - [gateway.yaml](../../submission/s3/manifests/gateway.yaml)
  - [gpu-quota.yaml](../../submission/s3/manifests/gpu-quota.yaml)
- `python run.py s3 check`: **19/19**.
- Bonus được ghi nhận: verification ladder 9 bậc khi tự cài stack trên GPU local, trong [STACK.md §5](../../submission/s1/STACK.md). Repo không ghi nhận bonus nào khác.

## 4. Quyết định kỹ thuật

Ba quyết định tôi chọn để bảo vệ bằng số liệu:

| Quyết định | Số liệu | Vì sao |
|---|---|---|
| Chọn `BATCH_SIZE=64`, không 128 | Loss_tail 1.642 so với 1.822; tốc độ thử 2,460 so với 2,912 img/s; guard 2.215 | Batch 128 nhanh hơn nhưng loss kém hơn; batch 64 là điểm cân bằng trong số đo một epoch, không phải kết luận tổng quát về hội tụ. |
| Sau `gpu-preproc`, dùng `NUM_WORKERS=0` | Inference đầu-cuối 8,908→16,957 img/s; p50 `infer_step` không giảm | CPU worker chỉ còn lấy/collate tensor nhỏ; process/IPC thêm overhead. Tăng throughput này chủ yếu ở loader/điều phối, không phải kernel model. |
| Scale classifier theo queue và giữ N+1 ở peak | p95 chờ 3 s với queue so với 147 s với CPU; một replica đủ capacity theo sizing, cộng một replica dự phòng | Worker I/O-bound chỉ dùng khoảng 12–15% CPU nên metric CPU không phản ánh backlog; queue age/depth gần với mục tiêu SLO hơn. |

**Một con số tôi bảo vệ được khi vấn đáp: `T_cold = 11.245 s`.** Trong `lab/s1/bench.py`, đồng hồ bắt đầu trước khi dựng model và nạp state dict, kết thúc sau `prepare_for_inference`, lấy batch đầu, chuyển lên GPU, chạy `infer_step` đầu tiên và synchronize. Tag `compile` gồm cả compile/autotune lần đầu; `workers0` đo 0.15 s, nên phần chênh khoảng 11.1 s không phải steady-state inference. Với tải giả định 700 img/s, pod khởi động 41.25 s trong S3 có thể để lại headroom `700 × 41.25 = 28,875` ảnh; nếu arrival rate tăng gấp đôi thì headroom tăng gấp đôi. Đây là lý do phải giữ replica warm và scale theo lịch/queue, không chờ CPU tăng.

## 5. Khó khăn và cách xử lý

| Vấn đề | Dấu hiệu | Cách xử lý | Kiểm tra lại |
|---|---|---|---|
| Python hệ thống 3.10 < 3.11 | `check local` yêu cầu ≥ 3.11 | `uv` tạo venv 3.11 riêng cho repo, global giữ 3.10 (Ubuntu cần cho apt) | `python --version` = 3.11.15 |
| WSL chỉ được cấp 3.7 GB RAM và 4 CPU; `.wslconfig` có giá trị memory sai | `free -h`, `nproc` | WSL Settings: 6 CPU, 6 GB, swap 2 GB; `wsl --shutdown` | `nproc` = 6, RAM 5.8 GB |
| Cài torch bị timeout khi tải gói CUDA | `operation timed out` từ pypi.nvidia.com | tăng `UV_HTTP_TIMEOUT` và số lần thử lại | `torch.cuda.is_available()` = True |
| Tải CIFAR-10 chậm (~60 KB/s) và treo khi đổi mạng hoặc tắt máy | file đứng yên ở 68.7 MB | `curl -C -` tải tiếp, cắt bỏ 1 MB cuối sau khi tắt máy | MD5 `c58f3010…` khớp |
| Profile của đề không chạy được sau `gpu-preproc` | profile đưa ảnh uint8 thẳng vào model | dùng profile của baseline và workers4, các tag sau so bằng bench | — |
| Test `run_processes` bằng script đưa qua stdin bị lỗi dưới `spawn` | `FileNotFoundError: <stdin>` | chạy test từ một file; đây cũng chính là bài học của `demo_spawn` | processes = sequential, đúng thứ tự |

Khó khăn quan trọng nhất là profiler baseline không còn đại diện cho pipeline sau khi input được đổi thành uint8 và preprocessing chuyển lên GPU; chạy profile cũ trên input mới có thể làm model nhận sai dtype/shape. Tôi dùng profile để chẩn đoán baseline và workers4, sau đó dùng benchmark end-to-end theo từng tag để so sánh, đồng thời ghi rõ phạm vi của mỗi phép đo trong OPTIMISE/FINDINGS. Các mục ở bảng trên là những vấn đề được ghi lại trong repo; chúng chưa bao quát lỗi có thể gặp khi triển khai thật như Redis outage, WAN jitter hay T4 throughput.

## 6. Tự đánh giá

Tự kiểm (`python run.py grade`, điểm script ước tính, ngưỡng GPU chưa được hiệu chuẩn):

| Phần | Điểm script (D) | Ghi chú |
|---|---:|---|
| S1 | 25/25 | infer 8.29×, train 3.20× |
| S2 | 30/30 | policy queue so với tham chiếu: ×0.27 đến ×1.09 |
| S3 | 12/12 | s3 check 19/19 |
| **Tổng** | **67/67** | 33 điểm TA chưa chấm: STACK, OPTIMISE, FINDINGS, DESIGN, vấn đáp |

`python run.py status`: 14/14 · Kiểm FROZEN: không file nào bị thay đổi.

Tôi tự tin nhất ở phần giải thích được đường từ profile đến thay đổi, và có raw JSON/commit để truy ngược các số S1/S2. Phần yếu nhất là S3 chưa được triển khai/load-test: `X=2,000 img/s` trên T4, 400 request/s cho gateway, peak/average, p95 300 ms, thời gian kéo image, Redis và mức giá đều là giả định hoặc giá tham khảo. Tôi cũng chưa chứng minh trên cụm thật rằng N+1, KEDA cron, Kueue reclaim và Redis retry hoạt động đúng như sơ đồ. Trước khi coi đây là thiết kế production, cần xác nhận giá theo region/ngày, chạy benchmark T4 theo payload thật, và test lỗi node/WAN/Redis cùng retry idempotent.

### Công cụ AI đã dùng

Nhật ký các giai đoạn CP1–CP5 trước đây ghi nhận **Claude Code (Claude Opus 5.5)** trong VS Code trên WSL. Phiên hoàn thiện tài liệu dùng **OpenCode (GPT-6 Luna)**; cả hai lần dùng đều được khai báo để không bỏ sót hỗ trợ AI.

| Mục đích | AI hỗ trợ | Phần tôi làm / cần tự xác nhận trước khi nộp |
|---|---|---|
| Lập kế hoạch, kiểm tra GPU | đọc repo, kiểm tra cấu hình máy, đề xuất kế hoạch | tôi đã chỉnh WSL Settings; trước khi nộp cần tự giải thích vai trò từng tầng stack |
| Môi trường | hỗ trợ tạo venv, cài torch, tải/kiểm MD5 dữ liệu, chạy `check env` / `check local` theo nhật ký | tôi chỉnh WSL Settings; kết quả đã lưu ở `results/env.json` và `results/local.json` |
| S1 code và đo | theo nhật ký CP1–CP5: hỗ trợ sửa pipeline qua 10 lượt, profile/bench/report/export, thử batch | tôi dùng các JSON đã lưu để đối chiếu bảng; lần hoàn thiện tài liệu này không chạy lại benchmark |
| S1 tài liệu | OpenCode/GPT-6 Luna rà soát `STACK.md`, hoàn thiện phần diễn giải `OPTIMISE.md` từ profile và bench | tôi cần đọc/đối chiếu từng giải thích với raw JSON và có thể trình bày lại trước vấn đáp |
| S2 code và đo | theo nhật ký CP1–CP5: hỗ trợ `demo_spawn.py`, `executors.py`, `shard.py`, `policy_queue`, matrix/scale/shard/autoscale/export | dự đoán `predictions.yaml` được lưu trước matrix theo commit ghi trong báo cáo; tôi cần xác nhận tự giải thích được các ô trong FINDINGS |
| S2 tài liệu | OpenCode/GPT-6 Luna điền phân tích `FINDINGS.md` từ các JSON S2 hiện có | tôi cần rà lại phần diễn giải, đặc biệt giả định của policy và chênh lệch dự đoán |
| S3 | theo nhật ký CP1–CP5: hỗ trợ sizing, `design.yaml`, 4 manifest và khung nội dung | tôi chọn ứng dụng/kịch bản tải; OpenCode/GPT-6 Luna hoàn thiện văn bản `DESIGN.md` và các đoạn báo cáo trong phiên này; tôi cần xác nhận giả định, email/lớp và khả năng triển khai |
| Báo cáo | OpenCode/GPT-6 Luna biên tập nội dung báo cáo dựa trên artifacts và thông tin có sẵn | tôi cần bổ sung trường lớp/email chưa có trong repo, kiểm tra các tuyên bố cá nhân và xác nhận nội dung trước khi nộp |

Các file JSON trong `results/` là artifacts sinh bởi lệnh lab theo lịch sử repo; tài liệu được đối chiếu với chúng và không sửa JSON. Trong phiên hoàn thiện tài liệu này, tôi/AI chỉ đọc artifacts, source liên quan và biên tập Markdown; **không chạy lại lab, benchmark hay grader**. Trước khi nộp, tôi cần tự xác nhận trường lớp/email, đọc lại mã sizing trong `design.yaml`, pipeline/benchmark liên quan và giải thích được các giới hạn của số đo thay vì xem văn bản do AI gợi ý là kết quả kiểm chứng mới.

## 7. Tài liệu tham khảo

- Dữ liệu: CIFAR-10, Krizhevsky 2009, https://www.cs.toronto.edu/~kriz/cifar.html (tải qua `lab/s1/prepare_data.py`).
- PyTorch: AMP (`torch.autocast`, `GradScaler`), `channels_last`, `torch.compile`: https://pytorch.org/docs/stable/
- CUDA trên WSL: https://docs.nvidia.com/cuda/wsl-user-guide/
- KEDA scaler Redis Streams và Cron: https://keda.sh/docs/latest/scalers/
- Kueue (ClusterQueue, cohort, borrowing): https://kueue.sigs.k8s.io/docs/
- Giá AWS g4dn.xlarge: https://aws.amazon.com/ec2/instance-types/g4/ (mốc tham khảo us-east-1; cần đối chiếu lại giá On-Demand theo region/ngày triển khai)

Các đường dẫn trên là nguồn tham khảo được ghi trong bản nháp thiết kế; chi phí S3 trong tài liệu vẫn là ước tính, chưa phải báo giá triển khai.
