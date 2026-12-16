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

## Để sau (chưa quyết)

- Tách 4 chương thành 4 file `.tex` riêng (`parts/01_*.tex` … `04_*.tex`).
- Mở rộng nội dung (~35 slide; cần chốt: mỗi chương hay cả bài).
