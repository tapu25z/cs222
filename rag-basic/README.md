# RAG cơ bản — CS222 Seminar

Bộ slide Beamer tiếng Việt, dựng theo theme và font Be Vietnam Pro trong template `agent.zip`. Nội dung bao quát phần RAG trong CS224N Lecture 10, slides 13–28. Mỗi frame có `\note{...}` để làm lời thoại cho phần thuyết trình khoảng 20 phút.

## Build

Dùng XeLaTeX (chạy hai lần để cập nhật số trang):

```sh
xelatex main_uit.tex
xelatex main_uit.tex
```

Các hình nguồn được giữ trong `figure/rag/`; font Be Vietnam Pro nằm trong `fonts/`. File `main_uit.tex` điều khiển theme và thứ tự nội dung; phần RAG ở `parts/04_rag.tex`.
