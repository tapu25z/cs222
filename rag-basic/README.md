# RAG cơ bản — CS222 Seminar

Bộ slide Beamer tiếng Việt, dựng theo theme và font Be Vietnam Pro của template *Prompting & PEFT*. Nội dung bao quát phần RAG trong CS224N Lecture 10, slide 12–28, chia thành 4 phần (26 trang). Mỗi frame có `\note{...}` làm lời thoại cho phần thuyết trình khoảng 20 phút.

- `RAG_co_ban.pdf`: slide đã build.
- `RAG_co_ban_kich_ban.pdf`: kịch bản (lời thoại từng slide).
- `KE_HOACH.md`: outline và kế hoạch sửa.

## Build

Dùng XeLaTeX (chạy hai lần để cập nhật số trang):

```sh
xelatex main_uit.tex
xelatex main_uit.tex
```

Các hình nguồn được giữ trong `figure/rag/`; font Be Vietnam Pro nằm trong `fonts/`. File `main_uit.tex` điều khiển theme và thứ tự nội dung; phần RAG ở `parts/04_rag.tex`.

Build riêng file kịch bản:

```sh
xelatex -jobname=kich_ban "\def\NOTESONLY{1}\input{main_uit}"
```
