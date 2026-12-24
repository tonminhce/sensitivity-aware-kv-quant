# Phản biện bản thảo về phân bổ bit cho KV cache

**Đề nghị sửa lớn trước khi gửi.** Bản đọc ngày 23/12/2026, 24 trang, commit `1967bff`. Số trang và số dòng bên dưới trỏ vào [PDF gốc](../build/journal_draft.pdf) và [nguồn LaTeX](../journal_draft.tex) của phiên bản này. Đây là nhận xét để tác giả tự sửa. [Bản PDF có ghi chú](../../output/pdf/journal_draft_review_vi.pdf) giữ cùng số trang.

## 1. Nếu người đọc chỉ nhớ một điều

> Với Qwen3-1.7B, cùng số byte có thể nâng độ chính xác của K ở 14 lớp hoặc của cả K và V ở 7 lớp. Trên cả năm cấu hình đã đo, cách dành toàn bộ số byte tăng thêm cho K cho perplexity thấp hơn khi giữ nguyên quy tắc xếp hạng. Hiệu quả của từng cách chọn lớp lại phụ thuộc vào mô hình và ngân sách.

Nên tách **phân bổ bit** và **chọn lớp** như trên. Tôi sẽ đưa ví dụ lên ngay trang đầu. Người đọc đang phải đi qua bốn quan sát, hai mệnh đề, một thuật toán và phần SIMD trước khi thấy bảng so sánh chính ở trang 11. Trong phần nhận xét này, P1 là xếp lớp theo scale trung bình của K, Early là ưu tiên lớp đầu, Joint là nâng cả K và V. Perplexity (PPL) càng thấp càng tốt.

Điểm phản biện dễ bắt nhất nằm trong tiêu đề. “When do quantization scales suffice?” chưa có tiêu chí cho từ *suffice*. Đủ để hơn lịch Joint, hơn lịch ưu tiên lớp đầu, hay đủ để không thua một lịch cần truy vấn? Ba cách hiểu cho ba câu trả lời khác nhau.

| Câu hỏi | So sánh phù hợp | Kết luận có thể giữ |
|---|---|---|
| Nên phân bổ số byte tăng thêm vào đâu? | P1 Key so với P1 Joint, cùng ngân sách và thứ hạng | P1 Key có PPL thấp hơn ở 5/5 cấu hình. Đổi cả hai bên sang thứ hạng Early cũng cho cùng chiều. |
| Có đáng xếp lớp bằng scale? | P1 Key so với Early Key | Sau hiệu chỉnh Holm trong từng cấu hình, P1 tốt hơn trên SmolLM3, kém hơn trên Phi. Ba cấu hình Qwen chưa cho bằng chứng rõ về khác biệt. |
| Có đáng thu thập thêm truy vấn? | P4 causal so với P1 Key | Cải thiện ở 3 cấu hình, cùng lịch ở 1, chưa thấy cải thiện ở Phi. Phần chi phí của biến thể causal còn thiếu phép đo riêng. |
| Có giữ được chất lượng của K8V4 đồng nhất? | Từng lịch so với mốc tốn nhiều byte hơn | Tùy tác vụ. Ở Qwen3-1.7B, PPL là 17,89 so với 17,94 nhưng P1 Key trả lời có chứa đáp án ít hơn 18/80 câu. |

**Chọn một trong hai hướng tiêu đề**

- **Ưu tiên kết quả vững nhất.** *Key-Only Upgrades for Mixed-Precision KV Caches at a Fixed Byte Budget*
- **Ưu tiên câu hỏi về bộ chọn.** *When Does Query Information Improve Scale-Based KV Cache Allocation?* Nếu chọn hướng này, cần đưa so sánh P4 causal với P1 và những trường hợp không cải thiện lên trang 2. Không đặt ngưỡng “đủ tốt” sau khi thấy kết quả rồi gọi đó là tiêu chí định trước.

## 2. Những điểm cần sửa trước khi trau chuốt câu chữ

### 2.1. Sửa tên tập dữ liệu và số mẫu ở toàn bài

**Trang 1–2, 10–11, 17, 21–23.** Đối chiếu độc lập với văn bản cục bộ cho thấy 279/279 mã băm khớp tập **WikiText-2 raw, phần train**. Bản thảo ghi WikiText-103. Có 620 tiêu đề duy nhất trước khi chọn mẫu. Số đó không phải số bài đã phân vào các nhóm. Bổ sung trích dẫn nguồn [Merity và cộng sự, Pointer Sentinel Mixture Models](https://arxiv.org/abs/1609.07843).

| Giai đoạn | Số bài dành sẵn | Số bài riêng biệt đã dùng | Ghi rõ trong bài |
|---|---:|---:|---|
| Hiệu chỉnh | 5 | 5 | Một đoạn 128 token để lập lịch chính, bộ 5 đoạn để kiểm tra độ ổn định |
| Phát triển | 10 | 10 | Tìm đổi lớp, 4 bài trong nhóm này cũng dùng cho phép dò Gemma |
| Validation | 24 | 24 | Chọn ứng viên trên Qwen3-1.7B và Phi-4-mini |
| PPL chính | 120 | **60** | 60 + 40 + 60 + 30 + 30 = **220 cặp bài–cấu hình** |
| Hỏi đáp | 80 | 80 | Mỗi bài nền nhận một câu dữ kiện do chương trình tạo |
| Passkey | 40 | **20** | 20, 16, 10 bài ở ba độ dài, mỗi bài 3 vị trí chèn |

Các ID không trùng giữa các nhóm trên. Trong riêng PPL, chương trình lấy phần đầu của cùng danh sách ở mỗi cấu hình. Có 30 bài xuất hiện ở cả 5 cấu hình. Chia sẻ bài giữa các mô hình có lợi cho đối chiếu ghép cặp. Vấn đề là gọi 220 lượt đó là 220 bài độc lập. **Không cần chạy lại để giữ kết luận theo từng cấu hình.** Nếu gộp 5 cấu hình để suy luận, phải giữ nguyên các quan sát thuộc cùng bài khi lấy mẫu lại và giải thích trọng số của mỗi cấu hình.

*Đoạn Methods có thể dùng làm mẫu*

> We reserved disjoint article pools from the WikiText-2 raw training split for calibration, development, validation, and evaluation. For perplexity, the five model–budget settings used nested subsets of 60, 40, 60, 30, and 30 articles drawn from a common ordered pool. This yielded 220 article–setting pairs over 60 distinct articles. Each 512-token input contributed 511 prediction targets. We compared schedules within each setting and resampled articles in pairs.

Việc kiểm tra theo tiêu đề với validation/test không loại trừ văn bản gần trùng hay dữ liệu từng có trong pretraining. Đổi “zero leakage” thành mô tả cách tách và kiểm tra thực tế. SmolLM3-3B và Qwen3-4B đã có trong các phép dò và hiệu chỉnh. Cụm *excluded from challenger selection* chính xác hơn *completely untouched*. “Cross-family” cũng dễ gây nhầm với Qwen3-4B vì Qwen3-1.7B đã tham gia chọn ứng viên.

**Đối chiếu tại** [bộ chia mẫu, dòng 29 và 150–188](../../benchmarks/j7_revision/build_corpus_splits.py), [vòng PPL, dòng 1021–1035](../../benchmarks/j7_revision/run_j7_pipeline.py), [dữ liệu theo từng bài](../../benchmarks/baselines/j7_confirm_ppl_windows_x86_64.json). Sửa cả `journal_draft.tex` dòng 164, 256, 818–847, 879–892, 1251, 1279, 1319 và [bộ sinh bảng](../../research/make_journal_artifacts.py) dòng 1543, 1771, 1839. [Kiểm tra tự động hiện có](../../research/check_journal_claims.py) dòng 120–122 cộng cỡ mẫu từng cấu hình, chưa đếm ID riêng biệt. Vì vậy 150/150 kiểm tra vẫn có thể đạt.

### 2.2. Phân biệt kiểm định hướng phân bổ và kiểm định bộ chọn

**Trang 11–12, Bảng 5.** Đây là bảng nên cho người đọc thấy sớm. Tôi tính lại pooled PPL từ tổng NLL và số token đích, sau đó đối chiếu 6 phép so sánh × 5 cấu hình. ΔNLL dưới đây bằng P1 Key trừ P1 Joint, đơn vị nat/token. Khoảng bootstrap 95% tính riêng từng cặp. Cột p hiệu chỉnh Holm theo nhóm 6 phép thử trong từng cấu hình.

| Mô hình, số lớp nâng K | B/token | n | PPL Key / Joint | ΔNLL [95% CI] | p Holm |
|---|---:|---:|---:|---:|---:|
| Qwen3-1.7B, 14/28 | 37.632 | 60 | 17,89 / 21,18 | −0,169 [−0,187, −0,149] | 0,0006 |
| Qwen3-1.7B, 8/28 | 34.560 | 40 | 21,38 / 32,51 | −0,419 [−0,453, −0,387] | 0,0006 |
| Phi-4-mini, 16/32 | 43.008 | 60 | 10,98 / 11,26 | −0,025 [−0,031, −0,020] | 0,0006 |
| SmolLM3-3B, 18/36 | 24.192 | 30 | 10,06 / 10,21 | −0,015 [−0,020, −0,008] | 0,0010 |
| Qwen3-4B, 18/36 | 48.384 | 30 | 11,32 / 11,52 | −0,018 [−0,028, −0,007] | 0,0090 |

Tỷ lệ giảm PPL tương đối từ số chưa làm tròn trải từ **1,44% đến 34,23%**. Cả năm hàng đều cùng hướng nhưng độ lớn khác nhau rõ rệt. Đây là lý do nên thay “consistently dominates” bằng động từ chỉ phép đo và ghi cả độ lớn.

- **P1 so với Early** có p Holm lần lượt 0,1083, 0,0850, 0,0033, 0,0360, 0,3218. Trên Phi, Early tốt hơn. Trên SmolLM3, P1 tốt hơn. Khoảng 95% chưa hiệu chỉnh và p đã hiệu chỉnh trả lời hai câu hỏi khác nhau.
- **P4 causal** và P1 chọn cùng 14 lớp ở hàng đầu. Trên Qwen tight, RRF và Early cũng cho lịch giống hệt. Ghi “identical selected layers” để người đọc hiểu vì sao một cặp trùng cả PPL lẫn khoảng tin cậy.
- **RRF trên Phi** đạt 10,78, Early đạt 10,81, P1 đạt 10,98. Giá trị 0,0008 kiểm định RRF với **P1**. Đặt p này ngay sau cặp 10,78 và 10,98.
- **Early Key so với Early Joint** là kiểm tra độ bền bổ sung. Cặp này không thuộc [sáu tương phản đã khóa](../../benchmarks/j7_revision/stage2_locked_protocol.json). Cần tách khỏi câu dùng chung p Holm ở dòng 899–903. Thay “pre-registered” bằng “specified in a local protocol before evaluation” nếu chỉ có khóa nội bộ. Mã băm khớp cả hai tệp kết quả, nhưng tự nó không chứng minh thời điểm đăng ký công khai.

### 2.3. Đổi tên phép thử QA và trả lại ý nghĩa cho từng thước đo

**Trang 1–2, 10, 12–13, 17.** Câu hỏi về tên người, thành phố hoặc mã số do chương trình tạo rồi chèn vào nền Wikipedia. Đề xuất *synthetic fact extraction in Wikipedia passages*. Chi tiết này rất quan trọng vì hai phép thử downstream đều thiên về truy xuất chuỗi được chèn. Chúng chưa cho biết hiệu quả với câu hỏi tự nhiên hoặc suy luận nhiều bước.

| Qwen3-1.7B | KV B/token | Chứa đáp án | Khớp cả dòng | F1 | Tìm khóa 4K |
|---|---:|---:|---:|---:|---:|
| P1 Joint | 37.632 | 4/80 | 2/80 | 0,047 | 6/30 |
| Early Key | 37.632 | 19/80 | 12/80 | 0,183 | 12/30 |
| P1 Key | 37.632 | 48/80 | **28/80** | **0,449** | 21/30 |
| RRF Key | 37.632 | **53/80** | 25/80 | 0,448 | **25/30** |
| K8V4 đồng nhất, mốc nhiều byte hơn | 44.800 | 66/80 | 43/80 | 0,657 | 20/30 |

In đậm đánh dấu giá trị quan sát cao nhất trong các lịch cùng ngân sách được liệt kê. Ba chi tiết đáng giữ khi viết lại phần này.

1. **P1 Key so với P1 Joint** tăng 55,0 điểm phần trăm về containment, CI ghép cặp khoảng [43,8, 66,3]. Đây là so sánh công bằng nhất vì cùng cách xếp lớp. So RRF Key với P1 Joint thay cả hai yếu tố.
2. **P1 so với RRF** có p chưa hiệu chỉnh khoảng 0,304 cho containment, 0,638 cho EM và 0,971 cho F1. P1 so Early có p khoảng 0,0026 cho EM. Xóa “p = 0.0001 across all contrasts”. Ở 2K, p = 0,0012 là P1 Key so P1 Joint. Cách đặt hiện tại khiến người đọc dễ gán nó cho K8V4 đồng nhất.
3. **4K có 10 bài × 3 độ sâu.** Chấm passkey bằng việc tìm đủ chuỗi khóa ở bất cứ đâu trong tối đa 16 token, không phân biệt hoa thường. QA chỉ chấm dòng đầu không rỗng trong tối đa 20 token. Nên ghi *full-key containment* và *first-line token F1*. Mô tả tỷ lệ từng bên thay vì nói “matches or exceeds”. Không có biên không thua kém được đặt trước. Thành phần mẫu cũng thay đổi theo độ dài.

Kiểm tra hậu nghiệm để đánh giá mức bất định, tách khỏi kết quả đã khóa. Liệt kê đủ 1.024 phép đổi dấu theo **bài** ở 4K cho p hai phía chưa hiệu chỉnh bằng 0,40625 với RRF so uniform K8V4, 0,01953 với RRF so Early và 0,03125 với P1 so Early. 0,0293 trong tệp là ước lượng Monte Carlo của cặp cuối. Khác biệt nhỏ giữa hai cách tính không phải lỗi ghi số. Không chọn giá trị nhỏ hơn sau khi xem cả hai.

**Đối chiếu tại** [cách tạo mẫu và chấm, dòng 223–244, 1117–1158, 1193–1229, 1303–1406](../../benchmarks/j7_revision/run_j7_pipeline.py) và [kết quả từng câu, từng passkey](../../benchmarks/baselines/j7_confirm_tasks_qwen3_1_7b_windows_x86_64.json).

### 2.4. Tách chi phí của P1, RRF, P4 cùng token và P4 causal

**Trang 2–3, 7, 9, 15–17.** Bộ đo tạo lịch bằng `Scale` ở nhánh nhanh và `ScaleSqQuerySq` ở nhánh có truy vấn. Biến thể `CausalPrefixQuery` là một lựa chọn khác. Trong lịch sử Git, bộ đo ở `fe8cb24` dùng phép tính cùng token. Tích lũy tiền tố xuất hiện sau đó ở `1fd096b`. Bảng 9 chỉ có thời gian query trên ba mô hình. Bộ kiểm tra chất lượng chính lại chọn đúng từ trường causal.

- Gỡ mức **+2,20–2,95%** khỏi mọi câu mô tả P4 causal, gồm chú thích Algorithm 1. Có thể giữ con số cho P4 cùng token nếu ghi đó là chênh lệch các trung vị của **tổng thời gian hiệu chỉnh** so với nhánh Scale, kèm khoảng ước lượng. Chưa có số đo RRF tách riêng để ghi “0% overhead”.
- **29,35–42,73 lần** trong bài là dải tỷ số trung vị của phép quét KL đủ L+2 lượt so với nhánh Scale trên từng mô hình. Chỉ liên quan tới thời gian hiệu chỉnh sau khi nạp mô hình. Không diễn giải thành tăng tốc sinh token, tốc độ ứng dụng hay đối đầu trực tiếp với một hệ thống khác. Năm mẫu mỗi nhánh và mức tải cho từng cửa sổ đo mô hình có trong tệp. Cần nêu độ bất định từng mô hình, lưu ý thứ tự chạy theo khối và tránh ghép tùy tiện mẫu thứ i giữa hai khối.
- Bước hiệu chỉnh chính dùng **K8V4 đồng nhất**. Trên Qwen3-1.7B, nó cần 44.800 B/token KV cho đoạn 128 token, dù lịch sau hiệu chỉnh chỉ tốn 37.632 B/token. Giải thích rõ ngân sách giới hạn lịch suy luận tĩnh và hạch toán riêng chi phí hiệu chỉnh. Dùng *50% of layers upgraded* thay cho *half budget*. Tỷ lệ giảm thực tế so với 44.800 là 16%.

Xem [bộ đo, dòng 296–363 và 578–581](../../crates/mnemosyne-cli/src/bin/mnemosyne_calib_bench.rs), [hai công thức tính điểm, dòng 180–203](../../crates/mnemosyne-nn/src/kv/range.rs), [mã chọn lịch và hiệu chỉnh, dòng 141–142, 340–355, 449–453](../../benchmarks/j7_revision/run_j7_pipeline.py) và [tệp thời gian ba mô hình](../../benchmarks/baselines/j6_modern_calib_bench_windows_x86_64.json).

### 2.5. Sửa các mô tả cơ chế mà dữ liệu chưa tách được

- **Trang 4–6.** Tương quan hạng dương không bảo đảm tính đơn điệu của mọi lớp. Ở Bảng 3, [mã đo](../../research/probe_modern_rq1_rq2.py) dòng 580–585 lấy phần dương của chênh KL rồi tính trung bình. Bảng 7 dùng [trung bình nhân tỷ số KL](../../research/probe_gradient_and_arkv_composite.py) dòng 315–370. Định nghĩa hai đích riêng. Mỗi phép đo cần nêu lớp bị can thiệp, nền K/V, phân phối tham chiếu và cách gộp.
- **Trang 6–7.** Bảng 3 cho Gemma ρ = −0,273 khi hạ K trên nền K8V4. Phép 2×2 cho ρ = +0,029 khi hạ K trên nền K8V8 và đổi tập văn bản. Bốn [bài của phép dò Gemma](../../benchmarks/baselines/j7_audit_gemma4_factorial_windows_x86_64.json) thuộc nhóm phát triển. Hãy giữ phát hiện tổn thất trung bình do hạ V lớn gấp 2,19 lần hạ K trên 15 nguồn. Chưa chứng minh mọi kiến trúc có chuẩn hóa V đều thất bại hoặc riêng chuẩn hóa V gây ra kết quả đó.
- **Trang 7 và 14.** Sửa “every … drops” ở cả Observation 4 và caption Bảng 8. [Gradient kết hợp K và V](../../benchmarks/baselines/j7_audit_true_grad_baselines_windows_x86_64.json) đi từ 0,143 lên 0,276. So sánh giữa Bảng 7 và 8 phải ghi vị trí lấy K, lần lượt sau RoPE và tại [đầu ra phép chiếu, trước RoPE](../../research/audit_gemma_and_baselines_j7.py) dòng 568–614. Đối chiếu số gốc cho CI của M2 trừ Taylor trước khi giữ. Hiện [bộ sinh bảng](../../research/make_journal_artifacts.py) dòng 680 ghi sẵn hai đầu mút và kiểm tra chỉ tìm chuỗi.
- **Trang 8.** Đặt `E[ΔK | Q,s] = 0` và `Cov(ΔK | Q,s) = βs²I` cho một vector K. Khi đó phương sai của tích vô hướng trong (11) theo ngay từ dạng toàn phương. Chỉ cần giả thiết không tương quan có điều kiện. Sai số làm tròn là xác định khi biết toàn bộ K, nên phải nói rõ mô hình nhiễu này là xấp xỉ khi chỉ biết Q và scale. Việc lấy trung bình đều trong (12) chưa tính trọng số attention hay độ nhạy của các lớp sau.
- **Trang 9 và 13.** Độ phức tạp bổ sung của P4 causal là O(T·Hq·d) **mỗi lớp**. [Phần tích lũy đã kiểm tra](../../crates/mnemosyne-nn/src/kv/mod.rs) dòng 1049–1076 dùng cả tiền tố với mẫu số t+1. Cửa sổ trượt cần loại bỏ giá trị hết hạn. Không suy từ (11) rằng thêm token tất yếu khuếch đại phương sai của từng điểm. Không thể quy riêng thành công cho L15 hoặc L17 nếu chưa thử giữ mọi lớp khác cố định.

## 3. Bố cục tôi đề xuất

| Phần mới | Việc người đọc cần hiểu | Điều chuyển từ bản hiện tại |
|---|---|---|
| 1. Introduction | Vì sao 14 lớp có thể tốt hơn 7 ở cùng ngân sách? | Ví dụ Qwen, hai câu hỏi, một hình và ba đóng góp ngắn. Đưa ba công trình gần nhất lên đây. |
| 2. Budget and comparison design | Cái gì được đo bằng byte, cái gì được giữ cố định? | Giữ (3)–(4), một ví dụ tính tay và giả thiết hình học KV đồng nhất. |
| 3. One-pass layer selection | Có thể dựng lại lịch từ một đoạn hiệu chỉnh không? | P1 → RRF → P4 causal → Algorithm 1. Giữ trực giác của (11), đưa triển khai dài và bộ chọn phụ xuống phụ lục. |
| 4. Evaluation protocol | Mẫu nào được dùng, chọn ứng viên khi nào, p so với ai? | Đưa §5.1 lên trước mọi kết quả chính. Thêm sơ đồ chọn 279 bài, phân biệt tập dành sẵn và tập thực dùng. |
| 5. Results | Hướng phân bổ, bộ chọn và tác vụ cho kết luận gì? | Mỗi tiểu mục trả lời một câu. Đưa Bảng 5 và 6 lên trước khảo sát cơ chế. |
| 6. Failure cases and systems cost | Khi nào kết quả yếu đi và tốn bao nhiêu? | Giữ Phi, Gemma, một phản ví dụ về bộ chọn và phép đo thời gian. Chuyển chi tiết SIMD sang phụ lục. |
| 7. Discussion and limitations | Khuyến nghị nào đáng tin? | Nêu giới hạn trên một CPU, một mô hình downstream, dữ kiện tổng hợp và khoảng spread chưa có mẫu. Đưa kết luận về lại ví dụ mở bài. |

**Hình và bảng.** [Mẫu Hình 1](../../output/pdf/figure1_revision_example.pdf) dùng đúng chiều rộng 5,5 inch của bản thảo, đọc trực tiếp lịch và ΔNLL đã lưu. Nửa trên giải thích so sánh trên Qwen. Nửa dưới cho thấy độ lớn và CI của năm cấu hình. Nếu dùng hình này, bỏ phần lặp của Hình 5 và chỉ giữ biểu đồ so bộ chọn. Đưa QA tới lúc đã định nghĩa cách chấm. Đưa tốc độ về phần hệ thống.

Ở bản hiện tại, chú giải Hình 1 khoảng 2,9 pt, Hình 4 khoảng 2,8 pt, nhãn Hình 5 khoảng 3,9 pt và số của Hình 6 khoảng 3,2 pt. Tôi đề nghị nhắm 8–9 pt khi đã đặt vào trang. Bớt cột hiệu quả hơn thu cả bảng. Có thể tận dụng phần trống trang 21 và 24 cho chi tiết chọn lịch, ví dụ QA và bảng kiểm định đầy đủ. Đây là gợi ý biên tập, không phải giới hạn trang của một tạp chí cụ thể.

## 4. Đoạn tiếng Anh để tự viết lại

### Abstract mẫu

> A fixed KV cache budget requires deciding which tensors to upgrade and which layers to protect. With symmetric per-token quantization and fixed scale storage, upgrading keys from four to eight bits in twice as many layers costs the same as upgrading both keys and values. We compare these choices while holding the layer ranking fixed. Across five model–budget settings on four checkpoints, key-only upgrades reduced pooled perplexity by 1.4% to 34.2% relative to joint upgrades. The five settings used overlapping subsets of 60 distinct WikiText-2 articles. We then compared layer rankings derived from a single 128-token calibration pass. Adding causal-prefix query information improved perplexity over mean key scale in three settings and selected identical layers in a fourth. On Phi-4-mini, combining scale and depth ranks gave the lowest observed perplexity among the matched schedules. On Qwen3-1.7B, scale-ranked key-only upgrades recovered the inserted answer in 48 of 80 synthetic extraction prompts, compared with 4 for joint upgrades and 66 for a larger uniform cache. These results separate a consistent allocation benefit from a model-dependent ranking choice.

### Hai đoạn mở bài mẫu

> Consider a 28-layer transformer with a four-bit key and value cache. At 37,632 bytes per token, it can store eight-bit keys in fourteen layers, or eight-bit keys and values in seven. Both schedules use exactly the same cache space. On Qwen3-1.7B, ranking layers by mean key scale gave perplexities of 17.89 and 21.18, respectively.
>
> This comparison leaves a second question open. If spreading precision across more key layers helps, how should those layers be chosen? A quantized cache already records a scale for each token and key head. We test how far those scales alone can guide selection, and when the added information from layer depth or query norms paired with visible key scales changes the outcome.

### Câu nối từ PPL sang downstream

> Similar perplexity did not guarantee similar extraction performance. On Qwen3-1.7B, the scale-ranked key-only schedule and uniform K8V4 yielded perplexities of 17.89 and 17.94. Yet the smaller schedule returned the inserted answer in 48 of 80 prompts, compared with 66 for the larger cache.

Đây là đoạn đáng giữ nhất sau bảng kết quả. Người đọc có một lý do cụ thể để quan tâm đến phép đo downstream và hiểu cái giá của việc tiết kiệm bộ nhớ.

## 5. Đặt đóng góp vào tài liệu liên quan

Không cần bảo vệ mệnh đề “first” để thuyết phục. Hãy cho thấy so sánh nào được kiểm soát chặt hơn và điều gì còn chưa biết.

- [Quantize What Counts](https://aclanthology.org/2026.findings-acl.1314/) đã nghiên cứu ưu tiên K. [KVTuner](https://proceedings.mlr.press/v267/li25dd.html) tìm cặp bit theo lớp bằng tìm kiếm ngoại tuyến. Đặt trọng tâm vào kiểm soát byte, thứ hạng và số lớp được nâng.
- [MixKVQ](https://aclanthology.org/2026.acl-long.326/) xét kênh khóa cùng mức liên quan đến truy vấn. Bản thảo [DEFECT](https://arxiv.org/abs/2612.22714) dùng năng lượng truy vấn cho cặp tọa độ trước RoPE. Có thể phân biệt bằng cách bài này dùng scale trên tiền tố nhân quả và ra quyết định theo lớp.
- [RateQuant](https://arxiv.org/abs/2605.06675) có mô hình méo theo bộ lượng tử và bước phân bổ theo head. [ARKV](https://arxiv.org/abs/2603.08727) còn quyết định giữ, lượng tử hoặc loại token. Bảng 7–8 so sánh tín hiệu xếp hạng lấy cảm hứng từ các phương pháp đó. Không tuyên bố thắng toàn bộ thuật toán.
- [PyramidKV](https://arxiv.org/abs/2406.02069) phân bổ dung lượng lưu token theo độ sâu. [QFeM](https://arxiv.org/abs/2405.14428) xử lý đột biến activation trong mô-đun GLU. [FlattenQuant](https://aclanthology.org/2024.lrec-main.648/) tập trung lượng tử theo tensor ở lớp tuyến tính. Xếp chúng thành ý tưởng liên quan thay vì gộp thành các bộ chọn bit KV tương đương.

## 6. Thứ tự sửa và mức độ kiểm tra

1. **Sửa ngay từ dữ liệu đang có.** Bắt đầu ở §5.1, Bảng 4–6, rồi sửa §5.3, §5.6, tiêu đề, abstract, Hình 1 và kết luận. Đồng bộ chú thích từ mã sinh bảng. Tách phép so sánh chính và thăm dò. Bỏ các từ “every”, “optimal”, “zero overhead” hoặc “untouched” khi bằng chứng chỉ hỗ trợ một phạm vi hẹp.
2. **Có thể phân tích thêm từ kết quả cũ.** Nếu cần mô tả thay đổi theo độ dài, so lại đúng 10 bài chung ở cả ba độ dài. Nếu giữ tuyên bố tốc độ, trình bày độ bất định của từng cấu hình. Ghi rõ đây là phân tích bổ sung sau khi đã xem dữ liệu.
3. **Chỉ cần đo mới nếu muốn giữ kết luận mạnh hơn.** Muốn gán chi phí cho P4 causal hoặc RRF thì đo đúng biến thể. Muốn khẳng định tổng quát về hỏi đáp thì cần bộ câu hỏi tự nhiên độc lập. Muốn tuyên bố một ngưỡng spread có khả năng dự báo thì phải đánh giá trước trên checkpoint chưa dùng để chọn ngưỡng. Phương án gọn nhất là thu hẹp phát biểu ngay trong bản hiện tại.

Tôi đã đọc toàn bộ PDF, đối chiếu các phần phương pháp với mã nguồn, kiểm tra 3.020 hàng PPL theo phương án và bài, tính lại 30 so sánh chính, chấm lại đầu ra QA và passkey đã lưu. [Mã kiểm tra](../../research/reviews/audit_journal_1967bff.py) và [kết quả](../../research/reviews/audit_journal_1967bff.txt) cho phép đối chiếu từng con số. [Mã dựng hình](../../research/reviews/figure1_example.py) chỉ đọc số liệu đã lưu. Không thực hiện suy luận mới, không đo lại hiệu năng, không xác minh độc lập toàn bộ 52 tài liệu. Đây là phản biện có AI hỗ trợ, không thay thế xác nhận của tác giả hoặc phản biện độc lập.
