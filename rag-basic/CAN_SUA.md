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

### 4. Slide 1.5 (RAG: ghép retriever với generator, trang 8)

> Sau khi tách slide 1.1 sẽ thành 1.6.

**Slide:**

- Bỏ ba cột chữ bên dưới hình: "Retriever $p_\eta$…", "Generator $p_\theta$…", "End-to-end…".
- Chỉ giữ hình kiến trúc RAG, phóng to cho chiếm phần lớn slide. Giữ dòng nguồn Lewis et al. (2021).

**Speaker note mới** (thay toàn bộ note cũ; thời lượng tăng từ 1 phút lên khoảng 2 phút):

> Thời lượng: 2 phút.
>
> Đây là kiến trúc RAG trong bài báo gốc của Lewis và cộng sự. So với khung retriever–reader vừa rồi, có hai điểm khác: reader được thay bằng một mô hình sinh, và retriever cũng được huấn luyện chứ không cố định như TF-IDF.
>
> Đọc hình từ trái sang phải. Bên trái là đầu vào x, hình đưa ba ví dụ: hỏi đáp, kiểm chứng thông tin và sinh câu hỏi Jeopardy, để cho thấy RAG dùng được cho nhiều tác vụ.
>
> Khối giữa là retriever, thực chất là DPR mà ta sẽ gặp ở phần 2. Query encoder là một BERT biến câu hỏi thành vector q(x). Toàn bộ khoảng 21 triệu đoạn Wikipedia đã được mã hoá sẵn thành vector d(z) và lưu trong document index. MIPS, tức tìm tích vô hướng lớn nhất, chọn ra top-K đoạn z. Xác suất chọn một đoạn tỉ lệ với e mũ d(z) nhân q(x).
>
> Khối phải là generator, một mô hình seq2seq là BART. Mỗi đoạn z được ghép với câu hỏi x, và generator sinh câu trả lời y dựa trên cặp đó. Vì không biết đoạn nào là đúng, RAG lấy tổng có trọng số: xác suất của y bằng tổng theo các đoạn z của xác suất truy xuất z nhân xác suất sinh y khi có z. Đoạn nào retriever tin hơn thì đóng góp nhiều hơn.
>
> Mũi tên nét đứt phía trên là huấn luyện end-to-end. Dữ liệu chỉ có cặp câu hỏi và đáp án, không ai đánh dấu đoạn nào đúng, nên z là biến ẩn. Gradient đi ngược qua generator, qua phép lấy tổng, về tới query encoder. Nhờ vậy retriever tự học: đoạn nào giúp sinh đúng đáp án thì lần sau được chấm điểm cao hơn. Riêng document encoder và index được giữ cố định, vì cập nhật chúng nghĩa là phải mã hoá lại 21 triệu đoạn sau mỗi bước.
>
> Tóm lại: RAG bằng DPR để tìm cộng BART để sinh, huấn luyện chung. Các hướng cùng thời như REALM và ORQA cũng huấn luyện retriever theo cách tương tự.

*Dự phòng khi bị hỏi (không cần nói):* RAG-Sequence dùng cùng một đoạn cho cả câu trả lời; RAG-Token cho mỗi token dựa vào đoạn khác nhau.

**Lưu ý thời lượng:** note này dài hơn 1 phút so với bản cũ, tổng bài lên khoảng 20 phút. Khi sửa một lượt sẽ cân lại thời lượng các slide khác nếu cần giữ đúng 20 phút.

## Để sau (chưa quyết)

- Tách 4 chương thành 4 file `.tex` riêng (`parts/01_*.tex` … `04_*.tex`).
- Mở rộng nội dung (~35 slide; cần chốt: mỗi chương hay cả bài).
