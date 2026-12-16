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

### 5. Slide 2.1 (Ba loại retriever, trang 10) → tách thành 4 slide

> Phần 2 đánh số lại: 2.1 tổng quan, 2.2 BM25, 2.3 Dense, 2.4 ColBERT; các slide cũ 2.2–2.4 thành 2.5–2.7. Cập nhật slide chia phần 02.

Các hình vẽ bằng TikZ, cùng phong cách với deck (màu Accent/Navy, `flowbox`, `softpanel`). Dùng chung hai ví dụ xuyên suốt cả 4 slide:

- **Ví dụ A (khớp chữ):** "Năm 1933 Warsaw có bao nhiêu người nói tiếng Ba Lan?"
- **Ví dụ B (khác chữ, cùng nghĩa):** câu hỏi "Ai là tác giả *Truyện Kiều*?" và đoạn văn "Nguyễn Du viết *Đoạn trường tân thanh*…"

#### 2.1 Ba loại retriever (tổng quan)

**Slide:** câu hỏi "Làm sao chấm điểm mức liên quan giữa câu hỏi và đoạn văn?"; 3 thẻ ngắn, mỗi thẻ 1 dòng + 1 icon/sơ đồ mini:

| Thẻ | Dòng chính | Sơ đồ mini |
|---|---|---|
| Word-overlap · BM25 | Khớp **chữ** | vector thưa: dãy ô, vài ô tô màu |
| Vector · DPR | Khớp **nghĩa** bằng 1 vector | 1 thanh vector đầy màu |
| Neural · ColBERT | Khớp nghĩa ở **từng token** | nhiều thanh vector nhỏ |

Dưới cùng: bảng so sánh rút gọn (Biểu diễn / Cần huấn luyện / Tốc độ / Bộ nhớ index).

**Speaker note** (1 phút):

> Thời lượng: 1 phút. Câu hỏi cốt lõi của retriever: chấm điểm mức liên quan giữa câu hỏi và đoạn văn thế nào, để lấy ra top-K. Bài giảng chia ba họ. BM25 khớp theo mặt chữ. Vector retrieval như DPR nén cả đoạn thành một vector và khớp theo nghĩa. ColBERT giữ một vector cho mỗi token, khớp nghĩa ở mức chi tiết. Càng về sau càng chính xác nhưng càng tốn bộ nhớ. Ba slide tiếp theo đi vào từng loại.

#### 2.2 BM25: khớp theo từ

**Hình (2 nửa):**

- *Trái, "Cách chấm điểm":* câu hỏi ví dụ A tách thành token; mỗi token có thanh IDF (Warsaw, 1933, Ba Lan: cao; "có", "bao nhiêu": thấp). Đoạn văn Wikipedia Warsaw bên dưới, các từ trùng được tô màu. Mũi tên → điểm BM25.
- *Phải, "Khi thất bại":* ví dụ B, câu hỏi và đoạn văn đặt cạnh nhau, không có từ nào tô màu, điểm ≈ 0 (màu đỏ). Nhãn "vocabulary mismatch".
- Dòng công thức BM25 nhỏ ở dưới, kèm 3 chú thích: IDF (từ hiếm nặng hơn), $k_1$ (lặp từ bão hoà), $b$ (chuẩn hoá độ dài).

**Speaker note** (1 phút 15 giây):

> Thời lượng: 1 phút 15 giây. BM25 chấm điểm theo số từ trùng giữa câu hỏi và đoạn văn, nhưng có ba tinh chỉnh. Thứ nhất, IDF: từ hiếm như Warsaw hay 1933 có trọng số cao, từ phổ biến như "có", "bao nhiêu" gần như không tính. Thứ hai, một từ lặp nhiều lần thì điểm tăng nhưng tăng chậm dần, nhờ tham số k1. Thứ ba, tham số b chuẩn hoá độ dài, để đoạn dài không được lợi chỉ vì nhiều chữ. Mỗi văn bản là một vector rất dài, mỗi chiều ứng với một từ, gần như toàn số 0, nên gọi là sparse; tìm kiếm bằng chỉ mục ngược nên rất nhanh và không cần huấn luyện. BM25 mạnh với tên riêng và mã hiếm. Điểm yếu là chỉ khớp đúng mặt chữ: hỏi "ai là tác giả Truyện Kiều" thì đoạn "Nguyễn Du viết Đoạn trường tân thanh" gần như không có từ chung, điểm bằng không. Đó là vấn đề vocabulary mismatch.

#### 2.3 Dense retrieval: khớp theo nghĩa

**Hình (2 nửa):**

- *Trái, "Mã hoá":* câu hỏi → $E_Q$ (BERT) → vector $q$; đoạn văn → $E_P$ (BERT) → vector $p$; $\text{sim}=q^\top p$. Nhãn: *offline* (mã hoá sẵn cả kho, lưu FAISS) và *online* (chỉ mã hoá câu hỏi).
- *Phải, "Không gian vector":* mặt phẳng 2D với các chấm. Câu hỏi B (sao) nằm sát chấm "Nguyễn Du viết Đoạn trường tân thanh"; các chấm không liên quan ("Warsaw…", "Python…") ở xa. Vòng tròn top-K quanh câu hỏi. So sánh với slide trước: lần này tìm được.
- Dòng nhỏ: hạn chế, cả đoạn bị nén vào 1 vector.

**Speaker note** (1 phút 15 giây):

> Thời lượng: 1 phút 15 giây. Dense retrieval dùng mạng neural mã hoá câu hỏi và đoạn văn thành vector dày đặc, khoảng 768 chiều. Hai câu cùng nghĩa sẽ có vector gần nhau dù khác chữ. Điểm liên quan là tích vô hướng giữa hai vector. Cách chạy chia hai giai đoạn: offline, mã hoá sẵn toàn bộ kho tài liệu và lưu vào index như FAISS; online, mỗi câu hỏi chỉ mã hoá một lần rồi tìm láng giềng gần nhất, đây chính là khối MIPS trong kiến trúc RAG. Ví dụ Truyện Kiều mà BM25 bỏ lỡ, giờ được tìm thấy vì hai câu nằm gần nhau trong không gian vector. Đại diện: DPR, Sentence-BERT và các embedding model hiện nay. Hạn chế: cần dữ liệu để huấn luyện encoder, và toàn bộ nghĩa của cả đoạn bị nén vào một vector nên dễ mất chi tiết, đôi khi kém BM25 với tên riêng hay mã hiếm.

#### 2.4 ColBERT: late interaction ở mức token

**Hình:**

- Hàng trên: các token của câu hỏi, mỗi token một thanh vector nhỏ ($\mathbf{q}_1 \ldots \mathbf{q}_n$).
- Hàng dưới: các token của đoạn văn, mỗi token một thanh vector ($\mathbf{d}_1 \ldots \mathbf{d}_m$), nhãn "tính sẵn offline".
- Mỗi $\mathbf{q}_i$ nối bằng một nét đậm tới $\mathbf{d}_j$ khớp nhất (MaxSim), các nét mờ tới token khác. Cộng lại → điểm $S(q,d)=\sum_i \max_j \mathbf{q}_i^\top\mathbf{d}_j$.
- Góc phải: so sánh nhỏ "1 vector / đoạn" (DPR) với "1 vector / token" (ColBERT), kèm chú thích index lớn hơn.

**Speaker note** (1 phút):

> Thời lượng: 1 phút. ColBERT đứng giữa hai cách trên. Thay vì nén cả đoạn thành một vector, nó giữ một vector cho mỗi token. Khi chấm điểm, với mỗi token của câu hỏi, ta tìm token khớp nhất trong đoạn văn, gọi là MaxSim, rồi cộng các điểm đó lại. Gọi là late interaction vì câu hỏi và đoạn văn vẫn mã hoá riêng, nên vector token của tài liệu tính sẵn được; chúng chỉ tương tác ở bước cuối bằng phép MaxSim rất nhẹ. Nhờ vậy ColBERT vừa hiểu nghĩa vừa khớp được chi tiết như tên riêng. Cái giá là bộ nhớ: đoạn 100 token cần lưu 100 vector thay vì một; ColBERTv2 nén để giảm. Trong thực tế người ta hay kết hợp: hybrid BM25 cộng dense, rồi rerank top-K bằng mô hình chính xác hơn. Vì vậy chọn retriever theo chất lượng cần đạt, dữ liệu sẵn có và ngân sách độ trễ.

**Thời lượng:** 2.1 cũ 1 phút → 4 slide mới khoảng 4 phút 30 giây (+3 phút 30 giây).

### 6. Slide 2.3 (Huấn luyện retriever cùng reader / ORQA, trang 12) → vẽ lại thành 2 slide "Bài toán → Giải pháp"

> Số mục theo bản hiện tại; sau mục 5 sẽ thành 2.6 và 2.7 (các slide sau dời theo).

**Lý do:** slide hiện tại chỉ có hình gốc của bài báo + vài dòng chữ, không nói rõ *vì sao* phải huấn luyện retriever. Thay bằng hình vẽ TikZ theo mạch: bài toán → giải pháp → khó khăn → cách xử lý. Bỏ hình gốc `p19_fig01.png` (hoặc chỉ giữ thu nhỏ ở góc làm nguồn).

#### Slide A: Vì sao phải huấn luyện retriever?

**Hình (pipeline có chỗ hỏng):**

```
Câu hỏi ──► [Retriever TF-IDF] ──► top-K (✗ không có đoạn đáp án) ──► [Reader] ──► Sai
                 ▲
           công thức cố định
```

- Hộp top-K vẽ vài đoạn văn màu xám, **không** có đoạn chứa đáp án; mũi tên tới Reader → kết quả đỏ "Sai".
- Chú thích dưới Reader: *"Reader chỉ đọc được những gì retriever đưa cho."*
- Hai ô "Vấn đề" bên dưới:
  1. **Retriever là trần của hệ thống:** bỏ lỡ đoạn đáp án → reader giỏi mấy cũng sai.
  2. **TF-IDF cố định:** chỉ khớp chữ (nhắc lại ví dụ Truyện Kiều ở slide BM25), không học được từ dữ liệu câu hỏi–đáp án.
- Takeaway: *"Ý tưởng: để retriever học từ chính tác vụ QA."*

**Speaker note** (45 giây):

> Thời lượng: 45 giây. Nhìn lại pipeline retriever–reader. Reader chỉ đọc được những gì retriever đưa cho. Nếu top-K không chứa đoạn có đáp án, reader giỏi đến đâu cũng trả lời sai, nên retriever chính là trần của cả hệ thống. Vấn đề là TF-IDF là một công thức cố định: chỉ khớp chữ, như ví dụ Truyện Kiều ta đã thấy, và có bao nhiêu dữ liệu câu hỏi–đáp án cũng không tốt lên được. Ý tưởng tự nhiên: cho retriever học từ chính tác vụ hỏi đáp.

#### Slide B: ORQA: huấn luyện chung retriever và reader

**Hình (từ trái sang phải):**

```
Câu hỏi q ──► BERT_Q ──► h_q ─┐
                               ├─► điểm = h_qᵀ h_b ──► top-K ──► Reader ──► Đáp án
Đoạn văn b ──► BERT_B ──► h_b ─┘
        ◄────────────── gradient (nét đứt, màu Accent) ──────────────
```

- Đoạn văn $b$ ghi nhãn **"biến ẩn: không ai gán nhãn đoạn nào đúng"**.
- Mũi tên gradient nét đứt chạy ngược từ "Đáp án" về $\text{BERT}_Q$: *"đoạn nào giúp ra đáp án đúng thì được chấm cao hơn"*.
- Hai ô phía dưới:
  - **Khó khăn:** kho ~21 triệu đoạn Wikipedia, không thể chạy lại BERT cho tất cả sau mỗi bước.
  - **Cách xử lý:** (1) tiền huấn luyện retriever bằng tác vụ tự giám sát (*Inverse Cloze Task*: lấy một câu, tìm lại đoạn chứa nó); (2) giữ cố định $\text{BERT}_B$ và index tính sẵn, chỉ cập nhật $\text{BERT}_Q$.
- Dòng nhỏ: *"RAG (slide 1.5) cũng làm vậy: index cố định, chỉ backprop qua query encoder."*
- Nguồn: CS224N slide 19 · ORQA, Lee et al. (2019).

**Speaker note** (1 phút 15 giây):

> Thời lượng: 1 phút 15 giây. ORQA của Lee và cộng sự là một trong những công trình đầu tiên làm điều đó. Câu hỏi và từng đoạn văn được mã hoá bằng BERT, điểm liên quan là tích vô hướng giữa hai vector. Lấy top-K đưa cho reader, rồi huấn luyện cả hai cùng lúc, chỉ bằng cặp câu hỏi và đáp án. Không ai gán nhãn đoạn nào là đúng, nên đoạn văn là biến ẩn; mô hình tự học rằng đoạn nào giúp reader ra đáp án đúng thì lần sau được chấm điểm cao hơn. Cái khó là kho có khoảng 21 triệu đoạn, không thể chạy lại BERT cho tất cả sau mỗi bước. ORQA xử lý bằng hai cách: tiền huấn luyện retriever bằng một tác vụ tự giám sát, lấy một câu rồi tìm lại đoạn văn chứa nó; sau đó giữ cố định phần mã hoá tài liệu và index, chỉ cập nhật phần mã hoá câu hỏi. RAG mà ta thấy ở slide 1.5 cũng làm đúng như vậy. Slide sau, DPR cho thấy thậm chí không cần huấn luyện chung phức tạp như vậy.

*Dự phòng khi bị hỏi "TF-IDF không đủ à?":* đủ khi câu hỏi dùng đúng chữ trong tài liệu (open-domain SQuAD: BM25 còn thắng ORQA), với tên riêng/mã hiếm, hoặc khi không có dữ liệu huấn luyện. Thực tế hay kết hợp BM25 + dense rồi rerank.

**Thời lượng:** 1 phút → 2 phút (+1 phút).

### 7. Slide DPR (2.4 hiện tại, trang 13): thay speaker note

> Sau mục 5 và 6 sẽ thành 2.8. Slide giữ nguyên nội dung hiện tại (chưa yêu cầu đổi hình).

**Speaker note mới** (thay toàn bộ note cũ; thời lượng 1 phút 15 giây → khoảng 2 phút):

> Thời lượng: 2 phút.
>
> Slide trước, ORQA cho thấy huấn luyện retriever thì tốt hơn TF-IDF, nhưng cách làm phức tạp: phải tiền huấn luyện thêm, rồi huấn luyện chung với reader, đoạn văn là biến ẩn. DPR hỏi ngược lại: có cần phức tạp vậy không? Câu trả lời là không. Chỉ cần huấn luyện riêng retriever, trực tiếp bằng cặp câu hỏi và đáp án.
>
> Hình bên trái là kiến trúc: hai BERT riêng biệt. BERT Q mã hoá câu hỏi thành vector, BERT P mã hoá đoạn văn thành vector, điểm liên quan là tích vô hướng. Dùng hai encoder riêng vì câu hỏi ngắn, đoạn văn dài, mỗi bên nên học cách mã hoá riêng. Chỉ dùng tích vô hướng để vector đoạn văn tính sẵn được: cả 21 triệu đoạn mã hoá một lần, lưu vào index; khi có câu hỏi chỉ chạy BERT Q một lần rồi tìm tích vô hướng lớn nhất. Đây chính là khối MIPS trong RAG.
>
> Huấn luyện thế nào? Mỗi câu hỏi cần một đoạn đúng, là đoạn chứa đáp án, và các đoạn sai. Đoạn sai lấy từ hai nguồn. Thứ nhất, trong cùng một batch, đoạn đúng của câu hỏi này làm đoạn sai cho các câu hỏi khác, không tốn thêm chi phí. Thứ hai, hard negative từ BM25: đoạn trùng nhiều chữ với câu hỏi nhưng không chứa đáp án, để mô hình học phân biệt giống chữ với đúng ý. Hàm loss kéo đoạn đúng lên và đẩy đoạn sai xuống. Không cần reader, không cần biến ẩn, chỉ là học có giám sát thông thường.
>
> Đồ thị bên phải: trục hoành là số đoạn lấy về, trục tung là tỉ lệ câu hỏi có đáp án nằm trong các đoạn đó. Chỉ với 1.000 cặp huấn luyện, DPR đã vượt BM25, và càng nhiều dữ liệu càng tốt. Trên Natural Questions, top-20 tăng từ 59 lên 78 phần trăm, và độ chính xác cuối cùng của cả hệ thống tăng từ 32,6 lên 41,5.
>
> DPR là retriever nền tảng cho phần còn lại của bài: retriever của RAG chính là DPR, và FiD ở phần sau là DPR cộng T5. Các embedding model ngày nay vẫn đi theo đúng công thức này.

*Dự phòng khi bị hỏi:* top-100 BM25 73,7% vs DPR 85,4%; "toàn bộ" trên đồ thị là khoảng 59 nghìn cặp; reader của DPR là một BERT trích span riêng.

**Thời lượng:** +45 giây.

## Để sau (chưa quyết)

- Tách 4 chương thành 4 file `.tex` riêng (`parts/01_*.tex` … `04_*.tex`).
- Mở rộng nội dung (~35 slide; cần chốt: mỗi chương hay cả bài).
