# Speaker notes: RAG cơ bản

Lời thoại cho từng slide, theo đúng số trang trong `RAG_co_ban.pdf`. Tổng khoảng 26 phút 5 giây.

## Slide 1: Bìa

*(Không có lời thoại; tự giới thiệu nhóm.)*

## Slide 2: Nội dung

Thời lượng: 20 giây. Bài gồm bốn phần: bài toán và kiến trúc RAG, cách xây retriever, generator cùng giới hạn của context, cuối cùng là tìm kiếm web và kiểm chứng trích dẫn.

## Slide 3: Phần 1: Bài toán và kiến trúc RAG

*(Slide chia phần: đọc tên phần và các mục con.)*

## Slide 4: 1.1  Bài toán gốc: đọc hiểu (SQuAD)

Thời lượng: 1 phút. Bắt đầu từ bài toán gốc: đọc hiểu, tiêu biểu là bộ SQuAD của Stanford, hơn 100 nghìn câu hỏi do người viết dựa trên các đoạn văn Wikipedia. Mô hình được cho sẵn một đoạn văn và một câu hỏi, và đáp án chắc chắn nằm trong đoạn văn đó. Ví dụ: đoạn văn về Alan Turing, câu hỏi ông sinh ra ở đâu; mô hình chỉ cần chỉ ra vị trí bắt đầu và kết thúc của cụm Maida Vale, London. Kết quả được chấm bằng exact match và F1. Giả định quan trọng ở đây: đoạn văn chứa đáp án luôn được đưa sẵn.

## Slide 5: 1.2  Bài toán thực tế: Open-domain QA

Thời lượng: 1 phút. Nhưng bài toán thực tế khác hẳn. Khi người dùng hỏi một LLM, câu hỏi có thể nằm ngoài kiến thức mô hình đã học: thông tin mới, thông tin hiếm, hoặc tài liệu nội bộ của một tổ chức. Và không ai đưa sẵn cho mô hình một đoạn văn chứa đáp án như trong SQuAD. Ta chỉ có một kho tài liệu rất lớn, ví dụ toàn bộ Wikipedia, và không biết đáp án nằm ở đâu. Đó là bài toán open-domain QA: phải tự tìm rồi mới đọc. Đây chính là động lực của RAG; slide tiếp theo là ý tưởng để giải bài toán này.

## Slide 6: 1.3  Ý tưởng của RAG

Thời lượng: 1 phút. Ý tưởng của RAG, qua ví dụ kinh điển của hệ DrQA. Câu hỏi: năm 1933 Warsaw có bao nhiêu cư dân nói tiếng Ba Lan. Bước một, retriever tìm trong Wikipedia và lấy về trang Warsaw. Bước hai, reader đọc trang đó và trích ra con số 833.500. Toàn bộ RAG về sau đều giữ cấu trúc hai bước tìm rồi đọc này.

## Slide 7: 1.4  Vì sao dùng truy xuất thay vì bắt LM nhớ hết?

Thời lượng: 1 phút. Ý chính: không bắt mô hình nhớ mọi thứ trong tham số, mà cung cấp nội dung liên quan đúng lúc. Hai lợi ích bài giảng nêu: Dynamic, nghĩa là muốn cập nhật kiến thức chỉ cần thêm tài liệu vào kho; Interpretable, nghĩa là mô hình có thể chỉ ra tài liệu nào hỗ trợ câu trả lời. Hình dưới: câu hỏi về cơ chế bảo vệ hệ tiêu hoá, retriever lấy đoạn về axit dạ dày, reader trả lời gastric acid and proteases kèm trích dẫn.

## Slide 8: 1.5  Khung Retriever–Reader

Thời lượng: 1 phút. Hình thức hoá bài toán: kho D gồm N tài liệu, câu hỏi Q, đầu ra là chuỗi đáp án A. Retriever f nhận kho và câu hỏi, trả về K đoạn; K cố định trước, ví dụ 100. Reader g nhận câu hỏi và K đoạn đó, trả về đáp án. Reader chính là bài toán đọc hiểu như SQuAD ở slide 1.1, chỉ khác là đọc K đoạn thay vì một. Còn retriever ban đầu có thể rất đơn giản, như TF-IDF; phần 2 sẽ xem vì sao như vậy chưa đủ.

## Slide 9: 1.6  RAG: ghép retriever với generator

Thời lượng: 2 phút.

Đây là kiến trúc RAG trong bài báo gốc của Lewis và cộng sự. So với khung retriever–reader vừa rồi, có hai điểm khác: reader được thay bằng một mô hình sinh, và retriever cũng được huấn luyện chứ không cố định như TF-IDF.

Đọc hình từ trái sang phải. Bên trái là đầu vào x, hình đưa ba ví dụ: hỏi đáp, kiểm chứng thông tin và sinh câu hỏi Jeopardy, để cho thấy RAG dùng được cho nhiều tác vụ.

Khối giữa là retriever, thực chất là DPR mà ta sẽ gặp ở phần 2. Query encoder là một BERT biến câu hỏi thành vector q(x). Toàn bộ khoảng 21 triệu đoạn Wikipedia đã được mã hoá sẵn thành vector d(z) và lưu trong document index. MIPS, tức tìm tích vô hướng lớn nhất, chọn ra top-K đoạn z. Xác suất chọn một đoạn tỉ lệ với e mũ d(z) nhân q(x).

Khối phải là generator, một mô hình seq2seq là BART. Mỗi đoạn z được ghép với câu hỏi x, và generator sinh câu trả lời y dựa trên cặp đó. Vì không biết đoạn nào là đúng, RAG lấy tổng có trọng số: xác suất của y bằng tổng theo các đoạn z của xác suất truy xuất z nhân xác suất sinh y khi có z. Đoạn nào retriever tin hơn thì đóng góp nhiều hơn.

Mũi tên nét đứt phía trên là huấn luyện end-to-end. Dữ liệu chỉ có cặp câu hỏi và đáp án, không ai đánh dấu đoạn nào đúng, nên z là biến ẩn. Gradient đi ngược qua generator, qua phép lấy tổng, về tới query encoder. Nhờ vậy retriever tự học: đoạn nào giúp sinh đúng đáp án thì lần sau được chấm điểm cao hơn. Riêng document encoder và index được giữ cố định, vì cập nhật chúng nghĩa là phải mã hoá lại 21 triệu đoạn sau mỗi bước.

Tóm lại: RAG bằng DPR để tìm cộng BART để sinh, huấn luyện chung. Các hướng cùng thời như REALM và ORQA cũng huấn luyện retriever theo cách tương tự.

(Dự phòng khi bị hỏi: RAG-Sequence dùng cùng một đoạn cho cả câu trả lời; RAG-Token cho mỗi token dựa vào đoạn khác nhau.)

## Slide 10: Phần 2: Retriever

*(Slide chia phần: đọc tên phần và các mục con.)*

## Slide 11: 2.1  Ba loại retriever

Thời lượng: 1 phút. Câu hỏi cốt lõi của retriever: chấm điểm mức liên quan giữa câu hỏi và đoạn văn thế nào, để lấy ra top-K. Bài giảng chia ba họ. BM25 khớp theo mặt chữ. Vector retrieval như DPR nén cả đoạn thành một vector và khớp theo nghĩa. ColBERT giữ một vector cho mỗi token, khớp nghĩa ở mức chi tiết. Càng về sau càng chính xác nhưng càng tốn bộ nhớ. Ba slide tiếp theo đi vào từng loại.

## Slide 12: 2.2  BM25: khớp theo từ

Thời lượng: 1 phút 15 giây. BM25 chấm điểm theo số từ trùng giữa câu hỏi và đoạn văn, nhưng có ba tinh chỉnh. Thứ nhất, IDF: từ hiếm như Warsaw hay 1933 có trọng số cao, từ phổ biến như "bao nhiêu", "người" gần như không tính. Thứ hai, một từ lặp nhiều lần thì điểm tăng nhưng tăng chậm dần, nhờ tham số k1. Thứ ba, tham số b chuẩn hoá độ dài, để đoạn dài không được lợi chỉ vì nhiều chữ. Mỗi văn bản là một vector rất dài, mỗi chiều ứng với một từ, gần như toàn số 0, nên gọi là sparse; tìm kiếm bằng chỉ mục ngược nên rất nhanh và không cần huấn luyện. BM25 mạnh với tên riêng và mã hiếm. Điểm yếu là chỉ khớp đúng mặt chữ: hỏi "ai là tác giả Truyện Kiều" thì đoạn "Nguyễn Du viết Đoạn trường tân thanh" gần như không có từ chung, điểm bằng không. Đó là vấn đề vocabulary mismatch.

## Slide 13: 2.3  Dense retrieval: khớp theo nghĩa

Thời lượng: 1 phút 15 giây. Dense retrieval dùng mạng neural mã hoá câu hỏi và đoạn văn thành vector dày đặc, khoảng 768 chiều. Hai câu cùng nghĩa sẽ có vector gần nhau dù khác chữ. Điểm liên quan là tích vô hướng giữa hai vector. Cách chạy chia hai giai đoạn: offline, mã hoá sẵn toàn bộ kho tài liệu và lưu vào index như FAISS; online, mỗi câu hỏi chỉ mã hoá một lần rồi tìm láng giềng gần nhất, đây chính là khối MIPS trong kiến trúc RAG. Ví dụ Truyện Kiều mà BM25 bỏ lỡ, giờ được tìm thấy vì hai câu nằm gần nhau trong không gian vector. Đại diện: DPR, Sentence-BERT và các embedding model hiện nay. Hạn chế: cần dữ liệu để huấn luyện encoder, và toàn bộ nghĩa của cả đoạn bị nén vào một vector nên dễ mất chi tiết, đôi khi kém BM25 với tên riêng hay mã hiếm.

## Slide 14: 2.4  ColBERT: late interaction ở mức token

Thời lượng: 1 phút. ColBERT đứng giữa hai cách trên. Thay vì nén cả đoạn thành một vector, nó giữ một vector cho mỗi token. Khi chấm điểm, với mỗi token của câu hỏi, ta tìm token khớp nhất trong đoạn văn, gọi là MaxSim, rồi cộng các điểm đó lại. Trong hình, Warsaw khớp Warsaw, 1933 khớp 1933, nhưng "nói" khớp với "dùng", tức là khớp theo nghĩa. Gọi là late interaction vì câu hỏi và đoạn văn vẫn mã hoá riêng, nên vector token của tài liệu tính sẵn được; chúng chỉ tương tác ở bước cuối bằng phép MaxSim rất nhẹ. Nhờ vậy ColBERT vừa hiểu nghĩa vừa khớp được chi tiết như tên riêng. Cái giá là bộ nhớ: đoạn 100 token cần lưu 100 vector thay vì một; ColBERTv2 nén để giảm. Trong thực tế người ta hay kết hợp: hybrid BM25 cộng dense, rồi rerank top-K bằng mô hình chính xác hơn. Vì vậy chọn retriever theo chất lượng cần đạt, dữ liệu sẵn có và ngân sách độ trễ.

## Slide 15: 2.5  Retriever nhanh và chậm

Thời lượng: 1 phút. Nhìn ba loại vừa rồi theo góc độ tốc độ. Hình a: câu hỏi và tài liệu mã hoá độc lập, vector tài liệu tính trước nên rất nhanh; BM25 và DPR thuộc nhóm này. Hình b và c: câu hỏi và tài liệu tương tác với nhau, thậm chí cho cả hai qua BERT, nên chính xác nhưng phải chạy mô hình cho từng cặp, rất chậm; thường chỉ dùng để rerank vài chục đoạn. Hình d là late interaction của ColBERT: tính trước vector token của tài liệu, lúc truy vấn chỉ làm phép so khớp nhẹ, cân bằng giữa tốc độ và chất lượng.

## Slide 16: 2.6  Vì sao phải huấn luyện retriever?

Thời lượng: 45 giây. Nhìn lại pipeline retriever–reader. Reader chỉ đọc được những gì retriever đưa cho. Nếu top-K không chứa đoạn có đáp án, reader giỏi đến đâu cũng trả lời sai, nên retriever chính là trần của cả hệ thống. Vấn đề là TF-IDF là một công thức cố định: chỉ khớp chữ, như ví dụ Truyện Kiều ta đã thấy, và có bao nhiêu dữ liệu câu hỏi–đáp án cũng không tốt lên được. Ý tưởng tự nhiên: cho retriever học từ chính tác vụ hỏi đáp.

## Slide 17: 2.7  ORQA: huấn luyện chung retriever và reader

Thời lượng: 1 phút 15 giây. ORQA của Lee và cộng sự là một trong những công trình đầu tiên làm điều đó. Câu hỏi và từng đoạn văn được mã hoá bằng BERT, điểm liên quan là tích vô hướng giữa hai vector. Lấy top-K đưa cho reader, rồi huấn luyện cả hai cùng lúc, chỉ bằng cặp câu hỏi và đáp án. Không ai gán nhãn đoạn nào là đúng, nên đoạn văn là biến ẩn; mô hình tự học rằng đoạn nào giúp reader ra đáp án đúng thì lần sau được chấm điểm cao hơn. Cái khó là kho có khoảng 21 triệu đoạn, không thể chạy lại BERT cho tất cả sau mỗi bước. ORQA xử lý bằng hai cách: tiền huấn luyện retriever bằng một tác vụ tự giám sát, lấy một câu rồi tìm lại đoạn văn chứa nó; sau đó giữ cố định phần mã hoá tài liệu và index, chỉ cập nhật phần mã hoá câu hỏi. RAG mà ta thấy ở slide 1.6 cũng làm đúng như vậy. Slide sau, DPR cho thấy thậm chí không cần huấn luyện chung phức tạp như vậy.

(Dự phòng khi bị hỏi "TF-IDF không đủ à?": đủ khi câu hỏi dùng đúng chữ trong tài liệu, như open-domain SQuAD, nơi BM25 còn thắng ORQA; với tên riêng, mã hiếm; hoặc khi không có dữ liệu huấn luyện. Thực tế hay kết hợp BM25 với dense rồi rerank.)

## Slide 18: 2.8  DPR: chỉ cần cặp câu hỏi–đáp án

Thời lượng: 2 phút.

Slide trước, ORQA cho thấy huấn luyện retriever thì tốt hơn TF-IDF, nhưng cách làm phức tạp: phải tiền huấn luyện thêm, rồi huấn luyện chung với reader, đoạn văn là biến ẩn. DPR hỏi ngược lại: có cần phức tạp vậy không? Câu trả lời là không. Chỉ cần huấn luyện riêng retriever, trực tiếp bằng cặp câu hỏi và đáp án.

Hình bên trái là kiến trúc: hai BERT riêng biệt. BERT Q mã hoá câu hỏi thành vector, BERT P mã hoá đoạn văn thành vector, điểm liên quan là tích vô hướng. Dùng hai encoder riêng vì câu hỏi ngắn, đoạn văn dài, mỗi bên nên học cách mã hoá riêng. Chỉ dùng tích vô hướng để vector đoạn văn tính sẵn được: cả 21 triệu đoạn mã hoá một lần, lưu vào index; khi có câu hỏi chỉ chạy BERT Q một lần rồi tìm tích vô hướng lớn nhất. Đây chính là khối MIPS trong RAG.

Huấn luyện thế nào? Mỗi câu hỏi cần một đoạn đúng, là đoạn chứa đáp án, và các đoạn sai. Đoạn sai lấy từ hai nguồn. Thứ nhất, trong cùng một batch, đoạn đúng của câu hỏi này làm đoạn sai cho các câu hỏi khác, không tốn thêm chi phí. Thứ hai, hard negative từ BM25: đoạn trùng nhiều chữ với câu hỏi nhưng không chứa đáp án, để mô hình học phân biệt giống chữ với đúng ý. Hàm loss kéo đoạn đúng lên và đẩy đoạn sai xuống. Không cần reader, không cần biến ẩn, chỉ là học có giám sát thông thường.

Đồ thị bên phải: trục hoành là số đoạn lấy về, trục tung là tỉ lệ câu hỏi có đáp án nằm trong các đoạn đó. Chỉ với 1.000 cặp huấn luyện, DPR đã vượt BM25, và càng nhiều dữ liệu càng tốt. Trên Natural Questions, top-20 tăng từ 59 lên 78 phần trăm, và độ chính xác cuối cùng của cả hệ thống tăng từ 32,6 lên 41,5.

DPR là retriever nền tảng cho phần còn lại của bài: retriever của RAG chính là DPR, và FiD ở phần sau là DPR cộng T5. Các embedding model ngày nay vẫn đi theo đúng công thức này.

(Dự phòng khi bị hỏi: top-100 BM25 73,7 phần trăm so với DPR 85,4 phần trăm; "toàn bộ" trên đồ thị là khoảng 59 nghìn cặp; reader của DPR là một BERT trích span riêng.)

## Slide 19: Phần 3: Generator và context

*(Slide chia phần: đọc tên phần và các mục con.)*

## Slide 20: 3.1  Sinh đáp án thay vì trích xuất span

Thời lượng: 1 phút 15 giây. Thay vì reader trích một đoạn trong passage, ta dùng mô hình sinh. Ví dụ dưới: câu hỏi Alan Turing sinh ở đâu, mô hình seq2seq đọc các passage và sinh Maida Vale, London. FiD mã hoá từng cặp câu hỏi và passage độc lập bằng encoder T5, nối tất cả lại và để decoder tổng hợp. Retriever là DPR, nên FiD bằng DPR cộng T5.

## Slide 21: 3.2  Kết hợp nhiều passage cải thiện QA

Thời lượng: 45 giây. Bảng exact match trên Natural Questions và TriviaQA. Nhóm trên là các mô hình truy xuất rồi trích xuất hoặc RAG; nhóm giữa là closed-book, không truy xuất; nhóm dưới là FiD. FiD large đạt 51,4 trên NQ, cao hơn RAG 44,5 và DPR 41,5. Lưu ý so sánh trong cùng bộ dữ liệu và thước đo.

## Slide 22: 3.3  Đưa bao nhiêu tài liệu vào context?

Thời lượng: 45 giây. Hình là một prompt RAG thực tế: hướng dẫn, ba tài liệu truy xuất được, câu hỏi ai đoạt Nobel Vật lý đầu tiên, và đáp án mong muốn Wilhelm Röntgen. Nếu chỉ dùng một tài liệu thì retriever phải chọn chính xác. Câu hỏi tự nhiên là: sao không đưa thật nhiều tài liệu vào? Hai slide tiếp theo trả lời câu hỏi này.

## Slide 23: 3.4  LM không chú ý đều toàn bộ context

Thời lượng: 1 phút 15 giây. Thí nghiệm của Liu và cộng sự: chỉ một tài liệu liên quan, còn lại là nhiễu, và dời vị trí tài liệu liên quan. Đường cong hình chữ U: mô hình dùng tốt bằng chứng ở đầu hoặc cuối nhưng bỏ sót khi nằm giữa. Ở vị trí giữa với 20 hay 30 tài liệu, độ chính xác có thể xuống dưới mức closed-book khoảng 56 phần trăm, trong khi nếu chỉ đưa đúng tài liệu oracle thì đạt khoảng 88,5 phần trăm.

## Slide 24: 3.5  Thực tế: RAG bão hoà rất sớm

Thời lượng: 1 phút. Trục hoành là số tài liệu truy xuất. Đường vàng là recall của retriever, tăng dần tới gần 90 phần trăm. Các đường khác là hiệu năng RAG của nhiều LLM: chững lại rất nhanh sau 10 đến 20 tài liệu. Nghĩa là retriever đã tìm thêm được đáp án, nhưng LM không dùng được. Vì vậy K không nên quá lớn.

## Slide 25: Phần 4: Tìm kiếm web và trích dẫn

*(Slide chia phần: đọc tên phần và các mục con.)*

## Slide 26: 4.1  LLM kết hợp tìm kiếm web

Thời lượng: 45 giây. Các sản phẩm tìm kiếm có LLM hiện nay đều là RAG, chỉ khác là retriever là công cụ tìm kiếm web. Đây là ví dụ minh hoạ trong bài giảng, không phải bảng xếp hạng. Điểm chung: câu trả lời đi kèm liên kết nguồn, và điều đó dẫn tới câu hỏi trích dẫn có đáng tin không.

## Slide 27: 4.2  RARR: nghiên cứu rồi sửa lại phát biểu

Thời lượng: 1 phút. RARR làm việc hậu kiểm. Với văn bản đầu vào, ví dụ Millie Inbetween ra mắt ngày 24 tháng 2 năm 2014 trên CBBC, mô hình sinh câu hỏi kiểm tra và truy xuất bằng chứng. Bước agreement phát hiện bằng chứng nói 1 tháng 10 năm 2014, nên bước edit sửa ngày. Câu hỏi thứ hai về kênh thì khớp nên bỏ qua. Cuối cùng trả về văn bản đã sửa cùng báo cáo dẫn nguồn.

## Slide 28: 4.3  Trích dẫn cũng có thể bị ảo giác

Thời lượng: 45 giây. Ví dụ lịch trình du lịch Toronto do một hệ thống tìm kiếm sinh ra, có các số trích dẫn và danh sách nguồn. Lợi ích riêng của RAG là trích dẫn, nhưng chính các trích dẫn cũng do LLM sinh ra, nên chúng có thể sai. Câu hỏi là điều này xảy ra thường xuyên đến đâu, slide sau trả lời.

## Slide 29: 4.4  Dễ đọc chưa chắc trích dẫn đúng

Thời lượng: 1 phút. Đánh giá bốn hệ Bing Chat, NeevaAI, perplexity.ai và YouChat. Người chấm thấy câu trả lời dễ đọc và hữu ích: trung bình 4,50 và 4,48 trên 5. Nhưng chỉ khoảng 74,5 phần trăm trích dẫn thực sự hỗ trợ phát biểu, và chỉ khoảng một nửa số phát biểu được trích dẫn đầy đủ. YouChat có recall chỉ 11,1 phần trăm. Câu trả lời trông tốt chưa chắc đã có nguồn đúng.

## Slide 30: Tổng kết: RAG là pipeline, đánh giá từng bước

Thời lượng: 45 giây. Tóm tắt bốn bước: chia kho tài liệu thành passage; chọn retriever và lấy top-K; generator đọc và sinh đáp án; kiểm chứng trích dẫn. Dòng chữ nhỏ dưới mỗi bước là thứ cần đo. Bài học từ bài giảng: tìm đúng chưa đủ, mô hình còn phải dùng được bằng chứng trong context, và trích dẫn phải thực sự hỗ trợ câu trả lời. Cảm ơn và mời đặt câu hỏi.

## Slide 31: Tài liệu tham khảo

Slide nguồn và tài liệu nghiên cứu được trích trong bài giảng CS224N. Không cần đọc thành tiếng.
