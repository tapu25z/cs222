# RAG cơ bản: outline và kế hoạch sửa slide (lần 1)

> Outline dưới đây là của lần sửa đầu (26 trang). Các thay đổi lần 2 (tách slide 1.1, mở rộng phần Retriever, …) xem `CAN_SUA.md`.

Nguồn nội dung: CS224N 2026 Lecture 10, slide 12–28 (phần *Question answering and RAG*).
Giao diện: theo template `Prompting_PEFT` (main_uit.tex, font Be Vietnam Pro, nền UIT).

## 1. Lỗi hiện tại (bản gốc, 21 trang)

| # | Lỗi | Nguyên nhân |
|---|---|---|
| 1 | Nội dung dính sát vào gạch chân tiêu đề trên mọi slide | `frametitle` kết thúc bằng `\vspace{-0.3cm}`; template dùng `+0.3cm` |
| 2 | Slide agenda: tiêu đề lớn chồng lên dòng mô tả | Hai node TikZ đặt cố định, tiêu đề xuống 2 dòng nên đè lên nhau |
| 3 | Không có slide chia phần (01, 02, …) và eyebrow là tiếng Anh "QUESTION ANSWERING AND RAG" | Chỉ có một `\section` tiếng Anh, không dùng `\SectionSlide` |
| 4 | Tiêu đề slide không đánh số như template (`1.1  …`) | — |
| 5 | Slide "Retrieval augmentation": 4 hình nhỏ rải rác, không thành luồng | Đặt `\RagFig` liên tiếp, không có mũi tên |
| 6 | Slide "Context dài": câu "Thiết lập…" bị căn phải lệch | Thiếu `\par` sau hình |
| 7 | Slide FiD: dòng tiêu đề cột "Model / NaturalQuestions / TriviaQA" nằm *dưới* bảng | Thứ tự hai ảnh `p21_fig02`/`p21_fig03` bị đảo |
| 8 | Slide DPR: "Kết quả bài báo" dính liền câu trước | Dùng `\` thay vì `\\` |
| 9 | Slide web search: 5 ảnh không thẳng hàng, chữ chú thích lệch | Dùng `\hfill` trong `\centering` |
| 10 | Slide citation: emoji và hình lệch, khoảng trắng lớn | Bố cục cột chưa cân |
| 11 | Slide tài liệu tham khảo tràn trang (mất dòng cuối) | Overfull vbox 30pt |
| 12 | Vài slide chỉ có chữ, nhiều khoảng trống (Ba loại retriever, Tổng kết) | Chưa có hình hoặc sơ đồ |

## 2. Sai lệch nội dung so với CS224N

- Slide "Truy xuất khắc phục **ba** giới hạn": bài giảng nêu **hai** tính chất (*Dynamic*, *Interpretable*) cộng ý "just-in-time". Viết lại theo đúng hai ý này.
- Slide Retriever–Reader: bài giảng nói retriever là TF-IDF (sparse, cố định), $K$ định trước (vd. 100), reader huấn luyện trên SQuAD hoặc LLM zero-shot. Bản cũ ghi "BM25 hoặc vector". Sửa cho khớp.
- Slide "Tốc độ": bài giảng có **ba** mức (nhanh nhất, chậm nhất, lai ColBERT); bản cũ chỉ có hai. Bổ sung mức lai.
- Joint training (slide 19) thiếu trích nguồn Lee et al. 2019 (ORQA). Bổ sung.
- Thiếu slide **Open-domain QA** (slide 12) để phân biệt với reading comprehension. Thêm làm slide mở đầu.

## 3. Outline mới (≈ 20 phút)

| Trang | Nội dung | Slide CS224N | Thời lượng |
|---|---|---|---|
| 1 | Bìa | — | — |
| 2 | Nội dung (4 phần, kiểu danh sách đánh số như template) | — | 0:20 |
| **3** | **Phần 01: Bài toán & kiến trúc RAG** | | |
| 4 | 1.1 Open-domain QA: không có sẵn đoạn văn | 12 | 1:00 |
| 5 | 1.2 Retrieval augmentation: ví dụ Warsaw (sơ đồ TikZ) | 13 | 1:00 |
| 6 | 1.3 Vì sao dùng truy xuất: just-in-time, Dynamic, Interpretable | 14 | 1:00 |
| 7 | 1.4 Khung Retriever–Reader | 15 | 1:15 |
| 8 | 1.5 RAG: retriever + generator, huấn luyện end-to-end | 16 | 1:00 |
| **9** | **Phần 02: Retriever** | | |
| 10 | 2.1 Ba loại retriever: BM25, DPR, ColBERT | 17 | 1:00 |
| 11 | 2.2 Nhanh / chậm / lai | 18 | 1:00 |
| 12 | 2.3 Huấn luyện chung retriever + reader (ORQA) | 19 | 1:00 |
| 13 | 2.4 DPR: học từ cặp câu hỏi–đáp án | 20 | 1:15 |
| **14** | **Phần 03: Generator & giới hạn context** | | |
| 15 | 3.1 Sinh thay vì trích xuất: Fusion-in-Decoder | 21 | 1:15 |
| 16 | 3.2 Kết quả FiD trên NQ / TriviaQA | 21 | 0:45 |
| 17 | 3.3 Đưa bao nhiêu tài liệu vào context? | 22 | 0:45 |
| 18 | 3.4 Lost in the middle | 23 | 1:15 |
| 19 | 3.5 RAG bão hoà sau 10–20 tài liệu | 24 | 1:00 |
| **20** | **Phần 04: Tìm kiếm web & trích dẫn** | | |
| 21 | 4.1 LLM kết hợp tìm kiếm web | 25 | 0:45 |
| 22 | 4.2 RARR: nghiên cứu rồi sửa | 26 | 1:00 |
| 23 | 4.3 Trích dẫn cũng có thể bị ảo giác | 27 | 0:45 |
| 24 | 4.4 Dễ đọc ≠ trích dẫn đúng (bảng utility / precision / recall) | 28 | 1:00 |
| 25 | Tổng kết: pipeline 4 bước (sơ đồ) | — | 0:45 |
| 26 | Tài liệu tham khảo | — | — |

Tổng lời thoại ≈ 20 phút.

## 4. Kế hoạch sửa

**Giao diện (main_uit.tex)**
1. Trả `frametitle` về khoảng cách của template (`\vspace{0.3cm}`).
2. Làm lại slide Nội dung theo template: tiêu đề "Nội dung" + 4 hàng đánh số, có tag nguồn bên phải.
3. Đổi phụ đề bìa thành "Retrieval-Augmented Generation", bỏ "20 phút".
4. Thêm macro `\RagBox` (hình có viền mảnh, nền trắng) cho ảnh chụp màn hình.

**Nội dung (parts/04_rag.tex)**
1. Chia 4 `\section` tiếng Việt, mỗi phần mở bằng `\SectionSlide` có mục con.
2. Đánh số tiêu đề `1.1`, `1.2`, … như template; giữ câu tiêu đề ngắn.
3. Áp một trong ba bố cục cố định cho mọi slide: (a) chữ trái 40% + hình phải 58%; (b) hình rộng ở trên + 2–3 cột chú thích bên dưới; (c) chỉ sơ đồ TikZ.
4. Sửa các lỗi 5–12 ở mục 1 và các sai lệch nội dung ở mục 2.
5. Vẽ bằng TikZ: luồng Warsaw (slide 5), ba thẻ retriever (slide 10), pipeline tổng kết (slide 25).
6. Giữ `\note{}` lời thoại cho từng slide, cập nhật thời lượng theo bảng trên.
7. Mỗi slide có dòng nguồn `CS224N Lecture 10 · slide N` (và bài báo nếu có).

**Kiểm tra**
- Build XeLaTeX hai lần, không còn `Overfull \vbox`.
- Render từng trang ra PNG và soát mắt: không chồng chữ, không tràn chân trang, hình thẳng hàng.
