# Protocol v1 – KHÓA 2026-11-29 (trước khi chạy đánh giá chính)

Thay thế `protocol_v1_draft.md`. Chủ dự án đồng ý dựng lại mô hình, khóa và chạy ("Cho làm tiếp", 2026-11-29). Mọi thay đổi sau thời điểm này ghi thành deviation có ngày ở cuối file.

Bài đích: Yavlovich et al., "Learning-Augmented Scalable Linear Assignment Problem Optimization via Neural Dual Warm-Starts", ICML 2026, arXiv 2605.09382 v2 (đã đọc trang 1–8, 12–23).

## 1. Đóng góp
Kiểm định có kiểm soát (cùng máy, một luồng, cùng bộ giải phía sau hạt giống) về khởi động ấm đối ngẫu cho LAP chính xác: baseline mô tả đúng; gieo cổ điển mạnh; bản dựng lại RowDualNet; dữ liệu đường bộ thật của đúng 7 thành phố trong bài đích, với hàng và cột rời nhau.

## 2. Giả thuyết và tiêu chí (đặt trước)
Ký hiệu T_m là thời gian đầu-cuối của phương pháp m. `rdn_free` là thời gian của bộ giải sau khi đã có hạt giống RowDualNet (Min-Trick + ghép tham lam + SAP), **không tính** đặc trưng và suy luận. Đây là kịch bản có lợi nhất cho mạng: bài đích chạy phần này trên GPU, còn trên CPU của tôi đặc trưng mất 16 s ở N = 8192. `rdn_cpu` = `rdn_free` + thời gian đặc trưng và suy luận trên CPU một luồng (báo cáo phụ).

- **H1 (SciPy không khởi tạo):** trên dense, tại mỗi N: s₁ = log(T_scipy / T_crrt) / log(T_scipy / T_rdn_free) ≥ 0,5 (trung bình nhân theo bài). Ủng hộ nếu đúng ở mọi N; một phần nếu đúng ở một số N.
- **H2 (ARR):** trên hình học và đường bộ, tại mọi N: T_lap / T_scipy > 1 với cận dưới KTC 95% > 1; và ở N ≤ 4096, số lần đánh giá hàng trong ARR (`nb_jv`) lớn hơn số lần quét SAP của `nb_zero`. Hệ quả kiểm: s₂ = log(T_lap / T_crrt) / log(T_lap / T_rdn_free) ≥ 0,5.
- **H3 (chính):** R = T_rdn_free / T_best, với `best` là gieo cổ điển tốt nhất chọn trên tập kiểm định trong {`crrt`, `rowmin`} cho mỗi nhóm dữ liệu (dense, khối, hình học, đường bộ). Với mỗi nhóm × N, từ KTC 95% bootstrap của trung bình nhân R: "mạng nhanh hơn" nếu cận trên < 1; "mạng chậm hơn" nếu cận dưới > 1; "tương đương" nếu KTC nằm trong [0,9; 1,1]; ngoài ra "không kết luận". Báo cáo thêm KTC Bonferroni (16 phép so sánh, 99,69%) làm độ nhạy. Không dự đoán hướng.
- **H4 (chuyển giao sang đường bộ):** trên 7 thành phố, T_rdn_free / T_rowmin ≥ 0,9 (điểm ước lượng), bootstrap theo thành phố.
- **H5 (mô tả):** T_oracle / T_scipy và T_oracle / T_best theo nhóm và N.
- **Kiểm tra độ trung thành (không phải giả thuyết):** trên dense, tỉ lệ ghép tham lam của RowDualNet và mức giảm quét SAP so với `nb_zero`, đối chiếu với con số bài đích báo cáo (≈ 76% so với 26%; giảm ≈ 68% số lần tìm đường tăng). Nếu giảm < 50%, ghi là giới hạn chính của bài kiểm định.

## 3. Dữ liệu
- **Tổng hợp** (`pilots/pilotA1.py::gen`): dense U(0,1); khối (L = ⌊N/10⌋ nhóm, nền hình học trung bình 250, nhiễu Gauss σ = 10, cắt ≥ 0; xấp xỉ của tôi); hình học (Euclid, hai tập điểm đều trên hình vuông đơn vị).
- **Đường bộ** (`pilots/citymat.py`): 7 thành phố của bài đích (Bắc Kinh, New York, Tokyo, Thâm Quyến, Berlin, Toronto, Rome) để **đánh giá**; TP.HCM khung lớn để **kiểm định**. Chi phí là thời gian đi ngắn nhất từ N nút gốc tới N nút đích rời nhau, chọn ngẫu nhiên trong SCC lớn nhất.
- **Huấn luyện RowDualNet** (`pilots/train_rdn.py`): 400 bài tổng hợp (dense, khối × N ∈ {512, 1536, 2048, 3072} × 50, seed 100000+), kiểm định 20 bài N = 2048 (seed 200000+); 40 epoch; chọn epoch theo mất trên tập kiểm định. Đã khởi chạy trước khi khóa; không dùng dữ liệu đánh giá.
- **Đánh giá**: N ∈ {1024, 2048, 4096, 8192}. Tổng hợp: 10 bài mỗi ô với N ≤ 4096, 5 bài ở N = 8192; seed `700000 + 1000·idx(dist) + N`. Đường bộ: 3 bài mỗi thành phố với N ≤ 4096, 1 bài ở N = 8192; seed `800000 + 100·idx(city) + N`.
- **Kiểm định** (chọn `best`): 3 bài N = 2048 mỗi nhóm tổng hợp (seed `900000 + idx`), 3 bài TP.HCM khung lớn; tiêu chí: trung vị thời gian đầu-cuối nhỏ hơn.

## 4. Phương pháp (thời gian đầu-cuối, một luồng)
`scipy` (linear_sum_assignment), `lap` (lapjv), `nb_zero` (SAP không khởi tạo), `nb_jv` (CR + RT + 2 vòng ARR, chỉ N ≤ 4096), `crrt` (CR + RT không ARR), `rowmin` (min hàng + Min-Trick), `sinkK3` (phụ, chỉ N ≤ 4096; α chọn trên tập kiểm định từ lưới của A2), `rdn_free` / `rdn_cpu`, `oracle` (u* lấy từ lời giải `crrt` của chính bài; không tính thời gian có u*).
Bỏ so với bản nháp, có lý do: subgradient giới hạn thời gian (App. G.1; giới hạn theo thời gian suy luận GPU của họ, không tái tạo công bằng trên CPU; bài đích đã báo cáo nó thua RowDualNet); Learned Median (bài đích đã báo cáo nó thất bại); RowDualNet + ARR (A1: ARR sau gieo làm hại).

## 5. Đo và phân tích
- `time.perf_counter`, một lần mỗi phương pháp mỗi bài, thứ tự cố định, sau khi đã biên dịch JIT. torch một luồng khi đo `rdn_cpu`.
- Mọi lời giải đối chiếu tổng chi phí với SciPy (sai lệch tương đối ≤ 1e-9); nếu sai thì dừng.
- Trung bình nhân tỉ số; KTC 95% bootstrap 5.000 lần theo bài (tổng hợp) hoặc theo thành phố (đường bộ: trung bình log trong mỗi thành phố trước, rồi bootstrap 7 thành phố).
- Ghi cả công việc (quét SAP, đánh giá ARR, số ghép tham lam).

## 6. Đầu ra
`results/main/` (CSV từng bài, tóm tắt, meta); báo cáo `docs/main_ket_qua_*.md`; bản thảo tiếng Anh sau đó.

## Deviation
(chưa có)
