# Ghi chú sửa paper: xem lại khi chạy xong hết thí nghiệm

Ghi ngày 2026-12-24. **Chưa sửa gì trong `journal_draft.tex`.** Tác giả sẽ xem và quyết định sau khi có đủ kết quả.

## Hướng đề nghị

1. **Đóng góp chính: "chỉ nâng bit cho Key".** Đây là phần có bằng chứng mạnh nhất.
2. **Cách chọn lớp bằng scale của Key: hạ xuống thành mẹo rẻ, dùng được, không phải tốt nhất.**
3. **Báo thẳng** rằng các điểm dùng gradient (Taylor, RateQuant) xếp hạng lớp tốt hơn trên phần lớn model mới.
4. **Giữ nguyên giới hạn:** phương pháp có ích khi bộ nhớ không đủ cho K8V4 đồng loạt.

## Bằng chứng hiện có

**Ý chính đứng vững.** Perplexity ở cùng số byte (`tab:j7-confirm-ppl`, cùng cách chọn lớp P1):

| | Chỉ Key | Cả Key và Value | Chỉ Value | K8V4 (nhiều byte hơn) |
|---|---|---|---|---|
| Qwen3-1.7B, nửa ngân sách | 17,89 | 21,18 | 24.300 | 17,94 |
| Qwen3-1.7B, ngân sách chặt | 21,38 | 32,51 | 26.200 | 18,49 |
| Phi-4-mini | 10,98 | 11,26 | 11,59 | 10,34 |
| SmolLM3-3B | 10,06 | 10,21 | 10,36 | 9,85 |
| Qwen3-4B | 11,32 | 11,52 | 6.700 | 10,76 |

"Chỉ Key" thắng "cả hai" ở 5/5 trường hợp (Holm p <= 0,009). Mức thắng lớn trên Qwen3-1.7B, chỉ 1,5-2,5% trên ba model còn lại. K8V4 tốn thêm 19-30% bộ nhớ.

**Cách chọn lớp yếu hơn paper đang viết.** Tương quan Spearman với độ nhạy đo được khi hạ từng lớp (`j8_modern_mechanism_summary_windows_x86_64.json`):

| Model | Scale của Key | RMS của Key | Taylor bậc nhất | RateQuant |
|---|---|---|---|---|
| Qwen3-1.7B | 0,86 | 0,81 | 0,92 | 0,92 |
| SmolLM3-3B | 0,66 | 0,70 | 0,85 | 0,88 |
| Phi-4-mini | 0,13 | 0,43 | 0,78 | 0,76 |
| Qwen3-4B | 0,75 | 0,79 | 0,71 | 0,63 |
| Trung bình | 0,60 | 0,69 | 0,81 | 0,80 |

- Scale trừ Taylor: -0,21, khoảng tin cậy 95% [-0,23; -0,11]. Chưa tính khoảng tin cậy cho scale trừ RateQuant (hiệu -0,20).
- Trên Phi-4-mini, P1 (10,98) không thấp hơn chọn ngẫu nhiên có giữ lớp 0 (10,94).
- RMS của Key cũng chỉ cần một lượt chạy xuôi và trung bình cao hơn scale. Điều này thấy được sau khi có kết quả, nên chưa phải kết luận.
- Dò offline tốn kém hơn nhiều cũng không thắng rõ cách một lượt tốt nhất (`tab:j7-ext-anchors`); cách tốt nhất đó được chọn sau khi có kết quả.

## Chỗ cần sửa trong `journal_draft.tex`

- [ ] **Takeaway 3** và mục "Comparison Against Gradient and Attention-Map Estimators": câu "outperform ... squared-gradient RateQuant" sai trên model mới. Scale vẫn hơn KVmix theo gradient trọng số và ARKV.
- [ ] **Abstract, danh sách đóng góp, kết luận:** đưa "chỉ nâng Key" lên đầu, giảm giọng ở phần chọn lớp.
- [ ] **Observation 1, 2, 4** (mục 2.2): cập nhật số theo bốn model mới, gồm cả mức giảm tương quan theo hướng "cứu" (scale 0,60 xuống 0,29; Taylor 0,81 xuống 0,47).
- [ ] **Takeaway 2 và mục QA, retrieval:** thay bằng kết quả cap 48 trên bốn model. Qwen3-4B gần chạm trần, chỉ cho thấy "chỉ Value" và K4V4 sập, không so được cách chọn lớp.
- [ ] Bảng 2024 chuyển xuống phụ lục; thêm mục riêng cho Qwen3.5-4B.

## Còn chờ kết quả

- [ ] Qwen3.5-4B (chạy lại từ đầu trên Mac mini M4).
- [ ] QA cho hai model còn lại và retrieval cap 48 (chạy trên Mac).
- [ ] **Cách nén thứ hai** (theo khối 32 giá trị, sau đó theo kênh kiểu KIVI): Key-only có còn thắng Joint ở cùng số byte không? Nếu lợi thế mất đi, phải thu hẹp kết luận của bài.
- [ ] **RateQuant hoặc Taylor chọn lớp có cho perplexity thấp hơn scale ở cùng số byte không?** Phải khóa giao thức mới trước khi chạy. Nếu có, ý chính vẫn giữ, chỉ đổi khuyến nghị về cách chọn lớp.
