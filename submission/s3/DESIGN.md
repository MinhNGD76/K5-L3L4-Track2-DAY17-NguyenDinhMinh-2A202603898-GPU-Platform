# LogiX-VN Parcel Classifier: từ 1 trạm lên 100 trạm

Phần máy đọc: [`design.yaml`](design.yaml) · Manifest: [`manifests/`](manifests/) · Bằng chứng: [`results/s1.json`](../../results/s1.json), [`results/s2.json`](../../results/s2.json), [OPTIMISE](../s1/OPTIMISE.md), [FINDINGS](../s2/FINDINGS.md).

## 1. Ứng dụng và tải

**Đường đi của một request:**
camera trạm chụp → crop 32×32 tại edge → HTTP tới gateway → Redis Stream → classifier GPU (gom batch) → nhãn → gateway trả về trạm → cửa gạt đẩy kiện vào làn.

| Giả định | Giá trị | Cách ra con số |
|---|---:|---|
| Số trạm | 1 → **100** | yêu cầu 100× |
| Kiện/s mỗi trạm lúc peak | 3.5 | ~12,600 kiện/giờ/băng chuyền cross-belt |
| Ảnh/kiện | 2 | camera trên + cạnh |
| **λ peak** | **700 img/s** | 100 × 3.5 × 2 |
| peak / trung bình | 3 | trung bình ≈ 233 img/s ≈ 20.2 triệu ảnh/ngày |
| **SLO p95 end-to-end** | **300 ms** | băng 2 m/s, camera cách cửa gạt 1 m → 500 ms; giữ 200 ms cho WAN + cơ cấu gạt |

Các số tải là **giả định thiết kế**, chưa phải telemetry của 100 trạm. Mức 12,600 kiện/giờ tương đương 3.5 kiện/s, dùng làm kịch bản peak của một băng chuyền cross-belt; cần thay bằng log PLC/camera theo từng site trước khi mua capacity. Hai ảnh (trên và cạnh) giúp giảm ảnh bị che/khuất do cách đặt kiện; nếu thử nghiệm hiện trường cho thấy một ảnh đủ tin cậy, λ giảm một nửa. Peak/average 3 là giả định theo ca tối và ngày bán hàng; gateway phải cập nhật capacity khi có histogram thực tế.

Nếu peak thực là **2,100 img/s** (3×), classifier cần `ceil(2100 / (2000 × 0.5)) = 3` replica đang phục vụ, cộng một replica N+1 thì cần 4 GPU; đó cũng là giới hạn max trong manifest. Nếu end-to-end SLO bị siết còn **150 ms**, ưu tiên bỏ thời gian chờ hàng đợi/ghép batch, đặt inference gần trạm hoặc giữ đủ replica warm; không trông chờ autoscale cold-start 41 s đáp ứng request tức thời. Phải đo lại p95 end-to-end với camera, WAN và cơ cấu gạt trước khi xác nhận SLO.

## 2. Nút thắt nằm ở đâu, và bạn biết bằng cách nào

| Bước | Loại | Bằng chứng từ bài của tôi |
|---|---|---|
| Nhận ảnh, giữ kết nối, chờ kết quả | IO-bound | S2 W3: threads 5.85×, async 5.88× với 6 worker; processes không cần thiết |
| Tiền xử lý (resize 32→64, normalize) | đưa lên GPU | S1 `gpu-preproc` + `workers0`: bỏ PIL trên CPU → infer 2,153 → 16,957 img/s |
| Suy luận ResNet-18 | GPU-bound, nhưng còn dư rất nhiều | S1 `compile`: **X_gpu = 17,849 img/s** (batch 256, p95 9.94 ms/batch) |
| Nếu phải giữ tiền xử lý Python trên CPU | CPU-bound, GIL | S2 W1: threads 0.95×; processes S(4) = 3.23×, Amdahl **s ≈ 0.08** |

Ở 700 img/s, tải bằng khoảng `700 / 17,849 = 3.9%` của throughput đo được trên RTX 3050; đây là **tỉ lệ so với benchmark S1**, không phải GPU utilization telemetry và không thể suy thẳng sang T4. Với giả định bảo thủ 2,000 img/s/T4 và target 50%, một replica có capacity kế hoạch 1,000 img/s, nên peak cần một replica active. Availability và cold start mới là lý do vận hành có hai GPU (một active theo sizing + một N+1), không phải cần throughput thứ hai. Cần benchmark T4 trên batch động và cùng preprocessing trước khi coi 2,000 là capacity đã xác nhận.

Nếu giữ preprocessing Python thuần, S2 đo threads W1 chỉ 0.95×; processes đạt 3.23× ở 4 worker và fit Amdahl cho `s ≈ 0.08`, tương ứng trần lý thuyết `1/s ≈ 12.6×` trên mô hình đó, không phải mức đạt được bảo đảm. Không nhét 6 process vào pod 1 vCPU chỉ vì laptop có 6 vCPU: nên chuyển resize/normalize sang GPU hoặc thư viện native trước; nếu vẫn CPU-bound, tách thành CPU worker và giới hạn pool theo CPU thật sự được cấp, rồi benchmark theo kích thước task.

## 3. Sizing

`replicas = ⌈λ·share / (X·ρ)⌉` · Little `L = λ·W` · headroom `λ·T_cold`

| Tầng | λ (img/s) | X / replica | ρ | replicas peak | min | W (s) | L = λW | T_cold (s) | λ·T_cold |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| gateway (io) | 700 | 400 | 0.6 | ⌈2.92⌉ = **3** | 2 | 0.03 | **21** | 5 | 3,500 |
| classifier (gpu) | 700 | 2,000 | 0.5 | ⌈0.70⌉ = **1** (+1 N+1 → triển khai 2) | 1 | 0.02 | **14** | 41.25 | **28,875** |

- `X` của classifier = 2,000 img/s, khoảng 11% của X_gpu đo ở S1. Serving gom batch nhỏ (≤ 64, chờ ≤ 10 ms) chứ không phải batch 256, cộng thêm chi phí giải mã và serialize request.
- `T_cold` của classifier = 11.25 s đo ở S1 (load + compile + batch đầu) + khoảng 30 s kéo image và lên lịch pod (giả định).
  Chỉ riêng phần đo được: λ·T_cold = 700 × 11.25 ≈ **7,875 ảnh** tồn đọng.

`X = 2,000` là capacity kế hoạch bảo thủ, chỉ khoảng 11.2% của 17,849 img/s từ RTX 3050, để chừa chỗ cho batch động ≤64, decode/serialize và khác biệt phần cứng; **chưa đo trực tiếp trên T4**. Target `ρ = 0.5` giữ khoảng trống cho burst và tránh vận hành sát capacity. Trước production, chạy load test T4 với đúng payload, batcher, Redis và các percentile; lấy throughput tại p95 end-to-end 300 ms làm X thực dụng, không lấy peak kernel throughput.

`λ·T_cold = 28,875` là số ảnh có thể đến trong 41.25 s khởi động ở peak (khoảng 41.25 s tải ở 700 img/s), không phải cam kết toàn bộ sẽ nằm chờ nếu replica hiện hữu vẫn phục vụ. Chỉ số này cho biết autoscale phản ứng sau khi queue tăng là quá muộn: cần hai replica warm trong giờ peak, pre-scale theo lịch trước 17:30 và một hàng đợi đủ bền để hấp thụ sự cố ngắn. Nếu chỉ dùng 11.25 s cold đo ở S1, lượng đến thêm là 7,875 ảnh. Min 2 trong manifest là sizing một replica + một N+1 trong cửa sổ peak; ngoài peak có thể hạ về 1 nếu rủi ro chấp nhận được, nhưng khi đó không còn dự phòng tức thời.

## 4. Kiến trúc

```mermaid
flowchart LR
  subgraph Edge["100 trạm phân loại"]
    CAM[camera ×2] --> CROP[crop 32×32]
  end
  CROP -->|HTTP| GW["gateway · Deployment<br/>2–8 pod · scale theo concurrency"]
  GW -->|XADD| Q[(Redis Stream<br/>parcels)]
  Q -->|XREADGROUP batch ≤64| CL["classifier · Deployment GPU<br/>2–4 pod T4 · scale theo queue_depth (KEDA)"]
  CL -->|nhãn| GW
  GW -->|làn| SORT[cửa gạt]
  CL -.ảnh độ tin cậy thấp.-> S3[(object store)]
  S3 -.ban đêm.-> TR["retrain · Job<br/>Kueue mượn GPU"]
```

| Tầng | Loại | Tín hiệu scale | Vì sao không dùng CPU |
|---|---|---|---|
| gateway | Deployment + HPA | `http_requests_in_flight` (concurrency) | IO-bound: chờ mạng gần như không tốn CPU |
| classifier | Deployment + KEDA | độ dài Redis Stream + cron trước cao điểm | S2: policy CPU **p95 chờ 147 s**, policy queue **3 s** |
| retrain | Job (Kueue) | không (hàng đợi job) | chạy ban đêm trên GPU đang trống |

Redis Stream nằm giữa để hấp thụ burst, giữ request có ID cho đến khi classifier xử lý, gom batch tối đa 64 và tách scale gateway khỏi GPU. Consumer group cho phép consumer khác nhận lại message pending sau lỗi; cần idempotency theo request ID để retry không làm cửa gạt xử lý kiện hai lần, cùng dead-letter/alert cho message lỗi kéo dài. Gateway giữ kết nối chờ result, nhưng quá 250 ms trả chỉ dẫn recirculate thay vì để kiện đi qua cửa gạt mà chưa có nhãn.

Classifier là Deployment để giữ replica warm, quản lý rollout/Service/PDB và readiness theo trạng thái model. InferenceService có ích nếu nhóm cần model-serving control plane/rollout tích hợp; serverless hoặc scale-to-zero không phù hợp với cold 41 s và SLO 300 ms nếu không có warm pool. Deployment/KEDA là lựa chọn đơn giản cho một model ổn định và queue-depth scaling; đây là đề xuất, chưa phải benchmark so sánh các controller.

## 5. GPU: loại nào, bao nhiêu, chia sẻ thế nào

- Loại: **NVIDIA T4** (16 GB, tensor core fp16, 40 SM). S1 đo trên RTX 3050 Laptop (16 SM, 4 GB).
- Số lượng: 2 thường trực (1 theo sizing + 1 N+1), tối đa 4 (manifest `classifier-autoscale.yaml`).
- Chia sẻ: **dedicated** cho serving; team ML mượn GPU trống qua Kueue (`gpu-quota.yaml`, quota serving 4, ML 0 + mượn 2, serving đòi lại khi cần).

Tỉ lệ 3.9% ở trên chỉ so peak λ với throughput S1, không phải GPU utilization được đo; không nên vì vậy chia sẻ T4 rồi giả định p95 vẫn giữ nguyên. Serving giữ GPU riêng để tránh job huấn luyện làm nhiễu latency/VRAM; Kueue chỉ cho ML mượn quota đang rảnh và phải reclaim/preempt job có checkpoint khi serving cần. Time-slicing/MPS tăng utilization nhưng không tạo memory/performance isolation chặt; T4 không hỗ trợ MIG partitioning. RTX 3050 Laptop (4 GB, 16 SM) và T4 (16 GB, 40 SM) khác thermal/power/memory bandwidth/driver, nên S1 chứng minh pipeline và cung cấp baseline, không bảo đảm T4 throughput. Đo trên T4 là điều kiện trước khi mở quota hoặc giảm replicas.

## 6. Manifest

| File | Nội dung | Điểm chính |
|---|---|---|
| [`classifier.yaml`](manifests/classifier.yaml) | Deployment GPU + Service + PDB | `nvidia.com/gpu: 1`; **readinessProbe `/ready` chỉ đạt sau khi load model và chạy xong batch warmup (compile)**; startupProbe tối đa 90 s; trải 2 zone; `maxUnavailable: 0` |
| [`classifier-autoscale.yaml`](manifests/classifier-autoscale.yaml) | KEDA ScaledObject | trigger Redis Stream (200 ảnh chờ/replica) + cron 17:30–23:00; scale down chậm (300 s) |
| [`gateway.yaml`](manifests/gateway.yaml) | Deployment + Service + HPA | scale theo `http_requests_in_flight`; `RESULT_TIMEOUT_MS` 250 → recirculate |
| [`gpu-quota.yaml`](manifests/gpu-quota.yaml) | PriorityClass + Kueue | serving ưu tiên, ML chỉ mượn GPU trống |

Readiness chỉ thành công sau khi weights được nạp, `torch.compile`/warmup hoàn tất và model thực sự nhận được batch; nếu báo Ready ngay khi process vừa chạy, Service có thể gửi request đầu vào lúc compile và làm request đó mất khoảng 11.25 s chỉ ở phía model, vượt xa SLO 300 ms. `startupProbe` cho phép image kéo/model load hoàn thành trong tối đa 90 s mà không bị liveness restart vòng lặp; readiness giữ pod khỏi traffic, còn liveness chỉ kiểm tra tiến trình khỏe. Trong production nên ghi nhận thời gian Ready thực tế và alert nếu quá ngưỡng 41.25 s dự kiến.

## 7. Khi nó hỏng

| # | Tình huống (riêng của ứng dụng này) | Phát hiện | Phản ứng |
|---|---|---|---|
| 1 | Ánh sáng/camera bẩn/bao bì mới → đoán sai mà vẫn trả kết quả | tỉ lệ softmax max < 0.6 theo trạm > 3× nền; tỉ lệ nhân viên sửa làn | kiện đi làn thủ công; cảnh báo trạm; lưu ảnh để huấn luyện lại |
| 2 | Mất node GPU lúc cao điểm; pod mới cần ~41 s, tồn đọng ~28,900 ảnh | replica Ready < 2; tuổi message cũ nhất > 300 ms | N+1 nhận tải; PDB; trạm cho kiện đi vòng tuần hoàn |
| 3 | Đầu ca 18h ngày sale tải tăng 3×, nhanh hơn một lần cold start | queue_depth, p95 latency; lịch sale | cron scale trước 17:30; scale theo queue |
| 4 | Mất WAN giữa một trạm và cụm | rps từ trạm về 0 trong khi heartbeat edge còn | đọc mã vạch, đưa kiện vào làn chờ, replay sau |

Các tình huống trên gắn với hành vi của dây chuyền: confidence thấp hoặc tỷ lệ nhân viên sửa lane tăng dẫn đến chuyển kiện sang manual lane và giữ ảnh để kiểm tra drift; GPU/zone mất được phát hiện bằng replica Ready, queue age và health của node, sau đó N+1 nhận tải còn kiện chưa xử lý được recirculate; burst theo lịch được xử lý bằng cron scale trước peak và queue-depth khi tải thực khác dự báo; WAN mất thì edge giữ mã kiện/ảnh và dùng barcode/holding lane, replay có idempotency khi mạng trở lại.

Một failure mode bổ sung là **model rollout làm giảm chất lượng nhưng health endpoint vẫn xanh**. Theo dõi agreement/canary metrics theo phiên bản và confusion/override rate theo trạm; chạy shadow trên một phần traffic hoặc canary nhỏ trước, tự động dừng rollout/rollback nếu confidence hoặc override vượt ngưỡng. Không dùng `/healthz` làm đại diện cho chất lượng dự đoán.

## 8. Chi phí và một phương án rẻ hơn

Giá tham khảo: T4 = **$0.526/GPU-giờ** (AWS g4dn.xlarge on-demand, us-east-1). Chưa tính gateway CPU, Redis và mạng.

| Kịch bản | GPU-giờ/ngày | $/ngày | Ảnh/ngày | $/1,000 ảnh |
|---|---:|---:|---:|---:|
| Tối thiểu (1 GPU cả ngày) | 24 | 12.62 | 20.16 triệu | 0.00063 |
| Ngày thường (2 GPU 12 h + 1 GPU 12 h) | 36 | 18.94 | 20.16 triệu | **0.00094** |
| Peak (2 GPU cả ngày) | 48 | 25.25 | 20.16 triệu | 0.00125 |

Phương án rẻ hơn là bỏ GPU N+1 ngoài giờ cao điểm và chạy một T4 warm: từ 36 xuống 24 GPU-giờ/ngày, tiết kiệm `12 × $0.526 = $6.31/ngày` (khoảng $2.30 nghìn/năm nếu duy trì mỗi ngày), nhưng mất dự phòng nếu node lỗi; chỉ chấp nhận khi tải thấp, trạm có recirculate/manual fallback và có cảnh báo. Với ngày sale, giữ hai GPU suốt ngày (48 GPU-giờ, $25.25) để N+1 sẵn sàng. Một phương án khác là Spot hoặc cho ML mượn GPU rảnh; rẻ hơn nhưng phải chấp nhận eviction/retrain và không được để job chiếm capacity serving.

Theo giả định giá $0.526/GPU-giờ, ngày thường 36 GPU-giờ tốn khoảng $18.94 cho 20.16 triệu ảnh, tương đương **$0.00094/1,000 ảnh-request**; đây chỉ là GPU compute, chưa gồm gateway, Redis, egress, lưu ảnh và phí vận hành. Chưa có benchmark/giá CPU inference nên không thể khẳng định một điểm hòa vốn GPU–CPU bằng số. Công thức để quyết định là so `λ × cost_cpu_per_request` với `GPU-hours × $/GPU-hour` ở cùng p95/SLO; đo CPU X và giá thực tế trước khi chọn. Giá g4dn là mốc tham khảo us-east-1, cần kiểm tra lại theo vùng/ngày triển khai.
