# Danh sách cần sửa (gom lại, sửa một lần)

Ghi lại các thay đổi đã thống nhất. Chưa áp dụng vào slide; khi đủ sẽ sửa một lượt, build lại PDF, zip Overleaf và speaker notes.

## Đang chờ sửa

### 1. Tách slide 1.1 (Open-domain QA) thành 2 slide

**Hiện tại:** slide 1.1 đặt Reading comprehension và Open-domain QA cạnh nhau trong 2 thẻ, kèm takeaway về closed-domain.

**Sửa thành:**

- **Slide A: Bài toán gốc: đọc hiểu (SQuAD)**
  - Cho sẵn đoạn văn $P$ + câu hỏi $Q$, đáp án là một span nằm trong $P$.
  - Ví dụ: đoạn văn về Alan Turing → hỏi "sinh ở đâu?" → gạch chân "Maida Vale, London".
  - Nguồn: CS224N slide 10 (SQuAD, Rajpurkar et al. 2016), có thể thêm slide 11 (feature-based / BERT reader).
- **Slide B: Bài toán thực tế: Open-domain QA → động lực của RAG**
  - LLM phải trả lời câu hỏi **nằm ngoài kiến thức** của nó.
  - Không có ai đưa sẵn đoạn văn chứa đáp án: chỉ có một kho tài liệu lớn (vd. Wikipedia).
  - Phải **tự tìm** rồi mới đọc → đây là động lực của RAG (dẫn sang slide 1.2 Retrieval augmentation).
  - Nguồn: CS224N slide 12.
- **Bỏ** phần closed-domain QA (takeaway hiện tại).
- Cập nhật: speaker notes 2 slide mới, mục 1.x trên slide chia phần 01, đánh số lại 1.2 → 1.6, agenda (slide 10–16).

### 2. Slide 1.2 (Retrieval augmentation, trang 5)

> Số mục theo bản hiện tại; sau khi tách slide 1.1 sẽ thành 1.3.

- Đổi tiêu đề thành **"Ý tưởng của RAG"**.
- Chỉ giữ hình sơ đồ (câu hỏi Warsaw → Retriever → trang Wikipedia → Reader → 833,500).
- Bỏ hai cột chữ bên dưới: "Document Retriever…" và "Document Reader…".
- Có thể phóng to sơ đồ cho cân slide.

### 3. Slide 1.4 (Khung Retriever–Reader, trang 7)

> Sau khi tách slide 1.1 sẽ thành 1.5.

Bỏ các dòng sau:

- Thẻ Retriever: "DrQA: mô hình TF-IDF thưa, cố định."
- Thẻ Reader: "Mô hình neural học trên SQuAD, hoặc LLM zero-shot."
- Takeaway: "Tách hai vai trò để biết lỗi nằm ở bước tìm hay bước đọc."

Giữ lại: khung Đầu vào/Đầu ra và hai thẻ với công thức $f(\mathcal{D},Q)$, $g(Q,\{P_i\})$ cùng một dòng mô tả. Thu gọn chiều cao thẻ cho vừa nội dung. Lời thoại sửa theo (bỏ ý TF-IDF/SQuAD hoặc chuyển sang lời nói nếu cần).

## Để sau (chưa quyết)

- Tách 4 chương thành 4 file `.tex` riêng (`parts/01_*.tex` … `04_*.tex`).
- Mở rộng nội dung (~35 slide; cần chốt: mỗi chương hay cả bài).
