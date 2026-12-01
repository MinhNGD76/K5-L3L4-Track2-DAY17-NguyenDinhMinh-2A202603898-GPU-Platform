# S2 · FINDINGS: thêm "người làm" có nhanh hơn không?

Máy: WSL2 · 6 vCPU (Ryzen 5 5600H) · Python 3.11.15 · start method `spawn`.
Nguồn:
- [`predictions.yaml`](predictions.yaml): commit `4cd7861`, trước khi đo;
- [`results/s2/matrix.json`](../../results/s2/matrix.json): `predictions_mtime ≤ time` ✓;
- [`scale_w1_processes.json`](../../results/s2/scale_w1_processes.json), [`shard.json`](../../results/s2/shard.json), [`autoscale_cpu_sim.json`](../../results/s2/autoscale_cpu_sim.json), [`autoscale_queue_sim.json`](../../results/s2/autoscale_queue_sim.json), [`results/s2.json`](../../results/s2.json).

## 1 · Dự đoán và số đo (n_workers = 6)

Số task: W1 = 16, W2 = 16, W3 = 96. Thời gian tuần tự: W1 1.50 s, W2 1.33 s, W3 5.83 s.

| Workload | Chế độ | Dự đoán | Đo được | Chênh | Nhận xét |
|---|---|---:|---:|---:|---|
| W1 route cost (Python thuần) | threads | 1.0× | 0.95× | −0.05 | Gần dự đoán; không song song đáng kể |
| | processes | 4.0× | 3.52× | −0.48 | Dự đoán hơi cao |
| | async | 1.0× | 0.98× | −0.02 | Gần dự đoán; tuần tự |
| W2 checksum (sha256, C) | threads | 4.0× | **5.26×** | **+1.26** | Thấp hơn thực tế |
| | processes | 3.5× | **4.93×** | **+1.43** | Thấp hơn thực tế |
| | async | 1.0× | 1.03× | +0.03 | Gần dự đoán; tuần tự |
| W3 remote call (IO 60 ms) | threads | 5.5× | 5.85× | +0.35 | Gần giới hạn lý tưởng 6× |
| | processes | 4.5× | **5.83×** | **+1.33** | Đã đánh giá thấp khả năng chồng lấp I/O |
| | async | 5.8× | 5.88× | +0.08 | Gần dự đoán |

**Giải thích các ô đoán lệch nhiều:**
- **W2 threads/processes:** tôi dự đoán thấp hơn vì lo overhead và chưa đánh giá đúng việc thư viện C nhả GIL. `hashlib.update()` nhận khối 1 MiB, lớn hơn ngưỡng 2047 byte để CPython nhả GIL; do đó các thread thực sự chạy phần SHA-256 đồng thời trên nhiều core. Processes cũng đạt gần 5×. Pool/process overhead có trong số đo nhưng nhỏ so với 1.33 s chạy tuần tự và 16 tác vụ nặng; chênh giữa threads (0.253 s) và processes (0.270 s) chỉ khoảng 17 ms, nên threads thắng nhẹ nhờ tránh IPC/khởi tạo process.
- **W3 processes:** mỗi tác vụ chủ yếu chờ server 60 ms, không giữ CPU. Với 96 tác vụ và concurrency 6, giới hạn lý tưởng xấp xỉ 6×; thời gian tuần tự 5.83 s so với processes 1.00 s cho 5.83×. Chi phí khởi tạo process được amortize trên 96 request và nhỏ so với tổng thời gian chờ; vì vậy processes gần bằng threads và async ở workload I/O này.
- **W1 processes:** 16 tác vụ chia cho 6 worker tạo ba đợt (6+6+4). Nếu mọi tác vụ bằng nhau và không có overhead, trần từ số đợt là `16 / ceil(16/6) = 5.33×`, không phải 6×. Thực tế là 3.52× vì benchmark tính cả spawn pool, gửi/nhận task/result và điều phối; chỉ có 16 tác vụ nên chi phí cố định chưa được amortize hoàn toàn.
- **Async W1/W2:** coroutine gọi hàm CPU đồng bộ mà không có `await` ở giữa. Event loop không thể chuyển sang coroutine khác trong lúc hàm đó chạy, nên async vẫn gần tuần tự; async chỉ hữu ích ở đây khi công việc thực sự nhường quyền trong lúc chờ I/O như W3.

## 2 · Amdahl cho W1 + processes

| n | thời gian (s) | S(n) | hiệu suất S/n |
|---:|---:|---:|---:|
| 1 | 1.556 | 1.00 | 100% |
| 2 | 0.848 | 1.84 | 92% |
| 4 | 0.481 | 3.23 | 81% |
| 8 | 0.381 | 4.08 | 51% |

Fit `S(n) = 1 / (s + (1−s)/n)` (bình phương tối thiểu, quét s từ 0 đến 0.5):

| Dữ liệu fit | s | S(∞) = 1/s | Sai số (SSE) |
|---|---:|---:|---:|
| n = 1, 2, 4 (≤ 6 vCPU) | **0.080** | 12.6× | 0.0003 |
| n = 1, 2, 4, 8 | 0.128 | 7.8× | 0.140 |

Tính `s` riêng cho từng điểm: n=2 → 0.090, n=4 → 0.079, n=8 → 0.137.

Fit với n=1,2,4 cho `s ≈ 0.080` nghĩa là mô hình Amdahl quy khoảng 8% thời gian hiệu dụng vào phần không tăng tốc theo worker; giới hạn lý thuyết theo fit là `1/s ≈ 12.6×`. Đây là phần dư của phép đo, không phải khẳng định chính xác 8% code là tuần tự: nó gộp spawn/import process, pickle/dispatch, đồng bộ, sai khác thời gian task và overhead cố định. Điểm n=8 dùng nhiều worker hơn 6 vCPU được cấp; thêm tranh chấp CPU và overhead làm speedup thực chỉ 4.08×, thấp hơn dự báo từ fit n≤4 (khoảng 4.49×), nên fit cả điểm này làm `s` tăng lên 0.128 và SSE tăng mạnh. Tôi ưu tiên fit n=1,2,4 để ước lượng trong vùng không oversubscribe; n=8 vẫn hữu ích để thấy lợi ích biên giảm dần, không phải để mô tả cùng một mô hình scaling lý tưởng.

**Hệ quả cho S3:** nếu preprocessing là Python thuần và mỗi tác vụ đủ lớn, chọn process pool không vượt số core được cấp (tối đa khoảng 6 ở máy này), rồi đo theo kích thước batch thực tế. Không mặc định dùng đủ 6: với tác vụ ngắn, chi phí spawn/dispatch có thể lớn hơn phần tính toán; gom tác vụ thành chunk hoặc chạy tuần tự có thể tốt hơn. Threads/async không khắc phục GIL cho vòng lặp Python thuần.

## 3 · Shard: chia 6000 kiện cho 4 process

| | Trước khi sửa | Sau khi sửa |
|---|---:|---:|
| Xử lý đúng 1 lần | 5144 | **6000** |
| Trùng | 294 | **0** |
| Mất | 562 | **0** |
| Số kiện mỗi worker (rank 0/1/2/3) | 0 / 564 / 341 / 4827 | 1525 / 1447 / 1481 / 1547 |
| Imbalance | 3.22× | **1.03×** |
| Wall time | 2.60 s | 1.04 s |

Tỉ lệ kiện theo kho: HCM 46%, HN 24.9%, mỗi kho còn lại khoảng 4.5–5.7%.

Sửa trong [`lab/s2/shard.py`](../../lab/s2/shard.py):
1. `shard_of`: đổi từ `hash(key) % n` sang `blake2b(key) % n`.
2. `shard_key`: đổi từ mã kho sang toàn bộ mã kiện.

**Lỗi 1 — trùng/mất:** Python salts `hash(str)` bằng hash seed của interpreter (`PYTHONHASHSEED`); với `spawn`, mỗi process khởi động interpreter riêng và mặc định có thể nhận seed khác. Vì vậy cùng một chuỗi như `HCM` có thể cho rank khác nhau ở process khác nhau. Mỗi worker tự lọc toàn bộ danh sách theo rank mà nó tính; một kiện có thể được nhiều worker nhận hoặc không worker nào nhận, tạo 294 bản trùng và 562 kiện mất. Lỗi này lộ ra khi các process tính ownership độc lập; trong cùng process, cùng chuỗi luôn dùng cùng hash. Dùng hash nội dung ổn định như BLAKE2b khắc phục khác biệt giữa process/máy.

**Lỗi 2 — lệch tải:** chia chỉ theo mã kho có 11 khóa nhưng phân phối rất lệch; HCM chiếm khoảng 46% dữ liệu. Dù các kho được gán cho worker khác nhau, worker nhận HCM phải xử lý ít nhất khoảng 46% tổng kiện (ít nhất 1.84× mức 25% lý tưởng cho mỗi worker), trước cả phần kho khác có thể gán thêm. Chia theo mã kiện đầy đủ tạo nhiều khóa phân tán hơn. Khóa shard tốt cần ổn định giữa process và phân bố đều; kết quả sau sửa là 1,447–1,547 kiện/worker, imbalance 1.03×, đủ 6,000 kiện đúng một lần.

## 4 · Autoscale: policy A (CPU) và policy B (queue)

Cùng trace seed 1050, `T_cold` = 11.25 s (lấy từ `results/s1.json`, tag `compile`), capacity 8 task/s/worker. Chi phí = worker-giây + 0.2 × số giây chờ vượt SLO 2 s.

| Chỉ số | A · cpu (HPA) | B · queue |
|---|---:|---:|
| p95 thời gian chờ | 147 s | **3 s** |
| Tỉ lệ vượt SLO 2 s | 94.7% | **5.6%** |
| Worker-giây | **231** | 855 |
| Task-giây chờ vượt SLO | 129,402 | **217** |
| **Chi phí** | 26,111 | **898** |
| Số lần đổi quy mô | 0 | 12 |
| Task đã phục vụ | 1826 | 1826 |

Kiểm tra thêm (cùng sim, 100 seed ngoài bộ công khai, chi phí trung bình):

| T_cold | 10 s | 20 s | 30 s | 40 s |
|---|---:|---:|---:|---:|
| cpu | 33,163 | 33,163 | 33,163 | 33,163 |
| queue | 897 | 1,110 | 1,866 | 3,493 |
| luôn chạy 16 worker (đối chứng) | 1,440 | 1,469 | 1,713 | 2,654 |

Grader công khai: chi phí của policy queue so với chi phí tham chiếu trên các cặp (seed, cold_s) công khai là ×0.94, ×0.27, ×0.74, ×0.36, ×1.09, ×0.38, đều ≤ ×1.25.

Policy B trong [`lab/s2/policy.py`](../../lab/s2/policy.py):
- ước lượng tốc độ đến = số task phục vụ được + tốc độ tăng của hàng đợi;
- dự báo tải sau `cold_s` giây = tải hiện tại + 1.5 × tốc độ tăng × `cold_s`;
- số worker mong muốn = ⌈(dự báo × 2 + backlog/2 s) / 8⌉;
- chỉ scale down về mức khuyến nghị cao nhất trong 10 s gần nhất.

Hạn chế quan sát được: ở t≈66 và t≈87, nhiễu của trace làm policy khởi động thêm worker rồi lại bỏ. Đã thử làm mượt bằng EMA, nhưng không giảm được số lần đổi quy mô.

**Vì sao policy CPU không phản ứng?** Mỗi task giữ worker 125 ms nhưng chỉ có 15 ms CPU, nên mức CPU lý thuyết là `15/125 = 12%`; mô phỏng quan sát tối đa khoảng 15%, xa dưới target HPA 60%. Tỉ lệ `cpu/target` vì vậy nhỏ hơn 0.25: với một worker, `ceil(1 × cpu/0.60)` vẫn là một worker. CPU-bound signal không thể nhận ra hàng đợi dài khi worker đang chủ yếu chờ I/O; policy A giữ một worker, không scale và vi phạm SLO 94.7%.

**Đánh đổi của B:** policy queue dùng 855 worker-giây so với 231 (3.7×), nhưng cost giảm từ 26,111.4 xuống 898.4 (khoảng 29×) vì hàm chi phí phạt mạnh thời gian chờ quá SLO: `cost = worker_seconds + 0.2 × late_task_seconds`. B giảm late task-seconds từ 129,402 xuống 217; riêng phần phạt giảm `0.2 × (129,402−217) = 25,837`, lớn hơn chi phí thêm 624 worker-giây. Theo trọng số này, một worker-giây thêm đáng giá nếu tránh được hơn 5 task-giây bị trễ; với 8 task/s/worker và penalty 0.2, trả thêm worker để giảm backlog là lựa chọn hợp lý.

**Vai trò của cold start:** trong kiểm tra 100 seed, cost trung bình của B tăng từ 897 khi `T_cold=10 s` lên 3,493 khi `T_cold=40 s`, vì demand tăng trong lúc worker mới chưa Ready, backlog tiếp tục tích lũy và policy phải dự báo xa hơn; worker được yêu cầu muộn không thể phục vụ burst hiện tại. Ở 40 s, giữ sẵn 16 worker tốn idle capacity nhưng bỏ qua độ trễ khởi động, nên cost 2,654 thấp hơn policy phản ứng queue. Nếu burst dự kiến ngắn hơn cold start, cần giữ warm capacity/scale trước bằng dự báo, hoặc chấp nhận xếp hàng/giới hạn admission; scale-out sau khi burst đã tới không giúp kịp burst đó.

**Đếm worker đang khởi động:** `ready` mới là năng lực phục vụ hiện tại; `starting` chưa xử lý được task nhưng đã là worker được yêu cầu và đang trả chi phí. Khi so mục tiêu với `ready + starting`, policy không khởi động trùng nhiều worker trong mỗi chu kỳ 5 giây chỉ vì các worker trước chưa Ready. Ngược lại, không được xem `starting` là capacity hiện có để xử lý queue: forecast vẫn dùng backlog và cold start. Cách phân biệt này tránh vừa scale thiếu khi cần capacity thật, vừa overshoot do đếm lặp các worker đang khởi động.
