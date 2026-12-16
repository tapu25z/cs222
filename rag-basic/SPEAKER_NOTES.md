# Speaker notes: RAG cơ bản

Lời thoại cho từng slide, theo đúng số trang trong `RAG_co_ban.pdf`. Tổng khoảng 19–20 phút.

## Slide 1: Bìa

*(Không có lời thoại; tự giới thiệu nhóm.)*

## Slide 2: Nội dung

Thời lượng: 20 giây. Bài gồm bốn phần: bài toán và kiến trúc RAG, cách xây retriever, generator cùng giới hạn của context, cuối cùng là tìm kiếm web và kiểm chứng trích dẫn.

## Slide 3: Phần 1: Bài toán và kiến trúc RAG

*(Slide chia phần: đọc tên phần và các mục con.)*

## Slide 4: 1.1  Open-domain QA: không có sẵn đoạn văn

Thời lượng: 1 phút. Trước RAG, bài toán đọc hiểu như SQuAD luôn cho sẵn đoạn văn chứa đáp án. Open-domain QA bỏ giả định đó: ta chỉ có một kho rất lớn như Wikipedia và phải tự tìm chỗ chứa đáp án. Đây là bài toán khó hơn nhưng giống tình huống thực tế hơn, và là động lực cho toàn bộ phần RAG.

## Slide 5: 1.2  Retrieval augmentation: tìm trước, đọc sau

Thời lượng: 1 phút. Ví dụ kinh điển của hệ DrQA. Câu hỏi: năm 1933 Warsaw có bao nhiêu cư dân nói tiếng Ba Lan. Bước một, retriever tìm trong Wikipedia và lấy về trang Warsaw. Bước hai, reader đọc trang đó và trích ra con số 833.500. Toàn bộ RAG về sau đều giữ cấu trúc hai bước này.

## Slide 6: 1.3  Vì sao dùng truy xuất thay vì bắt LM nhớ hết?

Thời lượng: 1 phút. Ý chính: không bắt mô hình nhớ mọi thứ trong tham số, mà cung cấp nội dung liên quan đúng lúc. Hai lợi ích bài giảng nêu: Dynamic, nghĩa là muốn cập nhật kiến thức chỉ cần thêm tài liệu vào kho; Interpretable, nghĩa là mô hình có thể chỉ ra tài liệu nào hỗ trợ câu trả lời. Hình dưới: câu hỏi về cơ chế bảo vệ hệ tiêu hoá, retriever lấy đoạn về axit dạ dày, reader trả lời gastric acid and proteases kèm trích dẫn.

## Slide 7: 1.4  Khung Retriever–Reader

Thời lượng: 1 phút 15 giây. Hình thức hoá bài toán: kho D gồm N tài liệu, câu hỏi Q, đầu ra A. Retriever f nhận kho và câu hỏi, trả về K đoạn; K cố định trước, ví dụ 100. Reader g nhận câu hỏi và K đoạn, trả về đáp án, tức là một bài toán đọc hiểu. Trong DrQA, retriever chỉ là TF-IDF cố định; reader có thể huấn luyện trên SQuAD hoặc dùng LLM zero-shot. Tách như vậy giúp biết lỗi nằm ở bước tìm hay bước đọc.

## Slide 8: 1.5  RAG: ghép retriever với generator

Thời lượng: 1 phút. Kiến trúc RAG của Lewis et al. Bên trái, query encoder biến câu hỏi x thành vector, tìm tích vô hướng lớn nhất trên document index để lấy các tài liệu z. Bên phải, generator seq2seq sinh đáp án dựa trên x và từng z, rồi lấy tổng có trọng số theo xác suất truy xuất. Điểm mới so với retriever–reader là cả hai phần được huấn luyện end-to-end.

## Slide 9: Phần 2: Retriever

*(Slide chia phần: đọc tên phần và các mục con.)*

## Slide 10: 2.1  Ba loại retriever

Thời lượng: 1 phút. Ba họ retriever trong bài giảng. BM25 dựa trên trùng từ, rất nhanh và không cần huấn luyện, nhưng bỏ lỡ khi câu hỏi và tài liệu dùng từ khác nhau. Vector retrieval như DPR mã hoá thành vector dày đặc nên bắt được ngữ nghĩa. ColBERT giữ vector cho từng token và so khớp trễ, chính xác hơn nhưng tốn bộ nhớ hơn.

## Slide 11: 2.2  Retriever nhanh và chậm

Thời lượng: 1 phút. Đọc hình từ trái sang phải. Hình a: câu hỏi và tài liệu mã hoá độc lập, vector tài liệu tính trước nên rất nhanh. Hình b và c: câu hỏi và tài liệu tương tác với nhau, thậm chí cho cả hai qua BERT, nên chính xác nhưng phải chạy mô hình cho từng cặp, rất chậm. Hình d là late interaction của ColBERT: tính trước vector token của tài liệu, lúc truy vấn chỉ làm phép so khớp nhẹ, cân bằng giữa tốc độ và chất lượng.

## Slide 12: 2.3  Có thể huấn luyện retriever cùng reader

Thời lượng: 1 phút. Thay vì dùng TF-IDF cố định, ta huấn luyện retriever. Ý tưởng của ORQA: mã hoá câu hỏi và từng passage bằng BERT, điểm là tích vô hướng, lấy top-K cho reader và huấn luyện chung. Khó khăn: passage là biến ẩn trên một không gian khổng lồ, khoảng 21 triệu passage Wikipedia, nên không thể tính trên toàn bộ ở mỗi bước.

## Slide 13: 2.4  DPR: chỉ cần cặp câu hỏi–đáp án

Thời lượng: 1 phút 15 giây. DPR đơn giản hoá: không cần huấn luyện chung với reader, chỉ dùng cặp câu hỏi và đáp án. Hai BERT encoder độc lập nên vector passage có thể tính trước, giữ tốc độ nhanh. Đồ thị bên phải: đường BM25 nằm dưới, còn chỉ với 1 nghìn cặp huấn luyện DPR đã vượt BM25, và càng nhiều dữ liệu càng tốt. Kết luận của bài giảng: retriever huấn luyện được vượt xa IR truyền thống.

## Slide 14: Phần 3: Generator và context

*(Slide chia phần: đọc tên phần và các mục con.)*

## Slide 15: 3.1  Sinh đáp án thay vì trích xuất span

Thời lượng: 1 phút 15 giây. Thay vì reader trích một đoạn trong passage, ta dùng mô hình sinh. Ví dụ dưới: câu hỏi Alan Turing sinh ở đâu, mô hình seq2seq đọc các passage và sinh Maida Vale, London. FiD mã hoá từng cặp câu hỏi và passage độc lập bằng encoder T5, nối tất cả lại và để decoder tổng hợp. Retriever là DPR, nên FiD bằng DPR cộng T5.

## Slide 16: 3.2  Kết hợp nhiều passage cải thiện QA

Thời lượng: 45 giây. Bảng exact match trên Natural Questions và TriviaQA. Nhóm trên là các mô hình truy xuất rồi trích xuất hoặc RAG; nhóm giữa là closed-book, không truy xuất; nhóm dưới là FiD. FiD large đạt 51,4 trên NQ, cao hơn RAG 44,5 và DPR 41,5. Lưu ý so sánh trong cùng bộ dữ liệu và thước đo.

## Slide 17: 3.3  Đưa bao nhiêu tài liệu vào context?

Thời lượng: 45 giây. Hình là một prompt RAG thực tế: hướng dẫn, ba tài liệu truy xuất được, câu hỏi ai đoạt Nobel Vật lý đầu tiên, và đáp án mong muốn Wilhelm Röntgen. Nếu chỉ dùng một tài liệu thì retriever phải chọn chính xác. Câu hỏi tự nhiên là: sao không đưa thật nhiều tài liệu vào? Hai slide tiếp theo trả lời câu hỏi này.

## Slide 18: 3.4  LM không chú ý đều toàn bộ context

Thời lượng: 1 phút 15 giây. Thí nghiệm của Liu và cộng sự: chỉ một tài liệu liên quan, còn lại là nhiễu, và dời vị trí tài liệu liên quan. Đường cong hình chữ U: mô hình dùng tốt bằng chứng ở đầu hoặc cuối nhưng bỏ sót khi nằm giữa. Ở vị trí giữa với 20 hay 30 tài liệu, độ chính xác có thể xuống dưới mức closed-book khoảng 56 phần trăm, trong khi nếu chỉ đưa đúng tài liệu oracle thì đạt khoảng 88,5 phần trăm.

## Slide 19: 3.5  Thực tế: RAG bão hoà rất sớm

Thời lượng: 1 phút. Trục hoành là số tài liệu truy xuất. Đường vàng là recall của retriever, tăng dần tới gần 90 phần trăm. Các đường khác là hiệu năng RAG của nhiều LLM: chững lại rất nhanh sau 10 đến 20 tài liệu. Nghĩa là retriever đã tìm thêm được đáp án, nhưng LM không dùng được. Vì vậy K không nên quá lớn.

## Slide 20: Phần 4: Tìm kiếm web và trích dẫn

*(Slide chia phần: đọc tên phần và các mục con.)*

## Slide 21: 4.1  LLM kết hợp tìm kiếm web

Thời lượng: 45 giây. Các sản phẩm tìm kiếm có LLM hiện nay đều là RAG, chỉ khác là retriever là công cụ tìm kiếm web. Đây là ví dụ minh hoạ trong bài giảng, không phải bảng xếp hạng. Điểm chung: câu trả lời đi kèm liên kết nguồn, và điều đó dẫn tới câu hỏi trích dẫn có đáng tin không.

## Slide 22: 4.2  RARR: nghiên cứu rồi sửa lại phát biểu

Thời lượng: 1 phút. RARR làm việc hậu kiểm. Với văn bản đầu vào, ví dụ Millie Inbetween ra mắt ngày 24 tháng 2 năm 2014 trên CBBC, mô hình sinh câu hỏi kiểm tra và truy xuất bằng chứng. Bước agreement phát hiện bằng chứng nói 1 tháng 10 năm 2014, nên bước edit sửa ngày. Câu hỏi thứ hai về kênh thì khớp nên bỏ qua. Cuối cùng trả về văn bản đã sửa cùng báo cáo dẫn nguồn.

## Slide 23: 4.3  Trích dẫn cũng có thể bị ảo giác

Thời lượng: 45 giây. Ví dụ lịch trình du lịch Toronto do một hệ thống tìm kiếm sinh ra, có các số trích dẫn và danh sách nguồn. Lợi ích riêng của RAG là trích dẫn, nhưng chính các trích dẫn cũng do LLM sinh ra, nên chúng có thể sai. Câu hỏi là điều này xảy ra thường xuyên đến đâu, slide sau trả lời.

## Slide 24: 4.4  Dễ đọc chưa chắc trích dẫn đúng

Thời lượng: 1 phút. Đánh giá bốn hệ Bing Chat, NeevaAI, perplexity.ai và YouChat. Người chấm thấy câu trả lời dễ đọc và hữu ích: trung bình 4,50 và 4,48 trên 5. Nhưng chỉ khoảng 74,5 phần trăm trích dẫn thực sự hỗ trợ phát biểu, và chỉ khoảng một nửa số phát biểu được trích dẫn đầy đủ. YouChat có recall chỉ 11,1 phần trăm. Câu trả lời trông tốt chưa chắc đã có nguồn đúng.

## Slide 25: Tổng kết: RAG là pipeline, đánh giá từng bước

Thời lượng: 45 giây. Tóm tắt bốn bước: chia kho tài liệu thành passage; chọn retriever và lấy top-K; generator đọc và sinh đáp án; kiểm chứng trích dẫn. Dòng chữ nhỏ dưới mỗi bước là thứ cần đo. Bài học từ bài giảng: tìm đúng chưa đủ, mô hình còn phải dùng được bằng chứng trong context, và trích dẫn phải thực sự hỗ trợ câu trả lời. Cảm ơn và mời đặt câu hỏi.

## Slide 26: Tài liệu tham khảo

Slide nguồn và tài liệu nghiên cứu được trích trong bài giảng CS224N. Không cần đọc thành tiếng.
