# minla-lab

Phòng thí nghiệm chính xác quy mô nhỏ cho **Minimum Linear Arrangement**
(MinLA): sắp xếp các đỉnh của đồ thị có trọng số trên một đường thẳng để
tổng `Σ w(u,v)·|pos(u) − pos(v)|` nhỏ nhất, kèm bản **offline dynamic**
(chuỗi snapshot, trả giá di chuyển theo khoảng cách Kendall hoặc Spearman
footrule giữa hai thứ tự liên tiếp) và **tournament arrangement** làm tròn
bằng QuickSort. Tái dựng tường minh từ abstract của
[arXiv:2612.36378](https://arxiv.org/abs/2612.36378)
(*Approximating Static and Offline Dynamic Minimum Linear Arrangement*,
Amirhossein Janfaza, Mahdi Qaempanah, nộp 22/12/2026).

> Chỉ đọc abstract: thuật toán xấp xỉ `O(√log n)` cho bản tĩnh,
> `O(√log n · log* n)` cho bản dynamic (không phụ thuộc số snapshot),
> rút gọn tournament arrangement về signed Min UnCut, và chứng minh độc lập
> phỏng đoán Pelsmajer–Schaefer–Štefankovič của tác giả **không** được tái
> lập ở đây. Lab tự dựng lại các đối tượng ở quy mô nhỏ và đo chính xác.

## Mô hình

- **Tĩnh**: đồ thị trọng số không âm `w`, thứ tự là hoán vị của các đỉnh,
  chi phí `Σ_{i<j} w(i,j)·|pos(i) − pos(j)|`. Đồng nhất thức cắt: chi phí
  bằng tổng trọng số cắt của mọi tiền tố thật sự không rỗng.
- **Dynamic offline**: chuỗi snapshot trên cùng tập đỉnh, một thứ tự mỗi
  snapshot; tổng = Σ chi phí snapshot + `price` × Σ khoảng cách giữa hai
  thứ tự liên tiếp. Khoảng cách Kendall = số hoán đổi kề tối thiểu;
  Spearman footrule = Σ |pos − pos'|. Khởi đầu miễn phí hoặc trả giá di
  chuyển từ thứ tự quy định trước.
- **Tournament**: ma trận ưu tiên `a[i][j]` = trọng số muốn `i` đứng trước
  `j`; chi phí thứ tự = tổng trọng số ưu tiên bị vi phạm.

## Cách tính chính xác

- **OPT tĩnh**: DP tập con trên tiền tố `O(n·2^n)` (chi phí cộng thêm khi
  mở rộng tiền tố là trọng số cắt của tiền tố mới), đối chiếu oracle liệt
  kê hoán vị; đếm số thứ tự tối ưu bằng DP đếm.
- **Cận dưới cut-profile**: Σ_k (cắt nhỏ nhất của tập con cỡ k) — cận mạnh
  nhất chỉ nhìn một cỡ tiền tố tại một thời điểm; so với cận cạnh
  `Σ w` (mọi cạnh dài ≥ 1) và kỳ vọng thứ tự ngẫu nhiên `(n+1)/3 · Σ w`.
- **Heuristic**: thứ tự bậc, BFS, chèn tham lam theo bậc giảm dần, phổ
  Fiedler (Jacobi eigenvalue thuần `math`), local search relocate/hoán đổi
  kề, multi-start có seed.
- **Tournament**: DP tập con chính xác, sắp xếp theo điểm (out−in),
  QuickSort rounding (pivot điểm cao nhất / pivot đầu / pivot ngẫu nhiên:
  đỉnh muốn đứng trước pivot sang trái), relocate local search.
- **Dynamic**: DP trên mọi hoán vị; chuyển Kendall bằng Dijkstra đa nguồn
  trên permutahedron (khoảng cách Kendall là khoảng cách đồ thị hoán đổi
  kề, nên phép biến đổi `min_i dp[i] + price·d(i,j)` là một lần Dijkstra
  có nhãn nguồn), chuyển Spearman bằng ma trận khoảng cách tiền tính;
  đối chiếu oracle liệt kê mọi bộ thứ tự. Chiến lược so sánh: một thứ tự
  tĩnh cho mọi snapshot (chọn chính xác), tối ưu từng snapshot độc lập,
  greedy cận thị từng bước.
- Thư viện chuẩn thuần, không phụ thuộc ngoài. Trọng số nguyên chạy bằng
  số nguyên chính xác; `Fraction` khi trọng số/giá là phân số.

## Phát hiện chính (benchmark 8 bảng)

- **Cận cut-profile chặt tuyệt đối trên mọi họ cổ điển đo được** (path,
  cycle, star, complete, K4,4, grid 3×4, hypercube Q4, Petersen, cây nhị
  phân 7 đỉnh: OPT/LB = 1,0000) — các tiền tố tối ưu lồng nhau đều là cắt
  tối thiểu theo cỡ. Ngoại lệ đầu tiên: cây nhị phân 15 đỉnh OPT=24 so
  LB=22 (1,0909). Số thứ tự tối ưu trải từ 2 (path) tới 18.874.368 (Q4).
- **Nhưng cận sụp trên đồ thị ngẫu nhiên thưa/rời**: n=10 p=0,2 OPT/LB
  trung bình 2,675, xấu nhất 11,0 (thành phần liên thông cho cắt 0 ở một
  số cỡ tiền tố); n=14 p=0,15 là 1,685/3,200. Đồ thị dày thì cận tốt dần:
  n=12 p=0,6 chỉ 1,075/1,227, trong khi cận cạnh yếu đi theo mật độ
  (OPT/Σw trung bình 3,13 ở p=0,6 so 1,52 ở p=0,2) — hai cận mạnh ở hai
  đầu đối ngược.
- **Multi-start + relocate gần như tối ưu ở quy mô này**: tỉ lệ đúng 1,000
  mọi instance n=12 (ba chế độ mật độ/trọng số), 1,001/1,010 ở n=14.
  Relocate từ chèn tham lam một mình đã 1,029–1,045 trung bình; hoán đổi
  kề yếu hơn relocate rõ (1,057–1,078). Thứ tự bậc là heuristic tệ nhất
  (1,57–2,66), BFS 1,44–1,92.
- **Phổ Fiedler sụp khi đồ thị thưa**: n=12 p=0,15 tỉ lệ trung bình 2,961,
  xấu nhất 5,600 (không gian riêng Fiedler suy biến khi đồ thị rời/nhiều
  thành phần), nhưng cạnh tranh được khi dày/có trọng số (1,133 ở p=0,5
  có trọng số) và khôi phục đúng path. Planted-line (trọng số suy giảm
  theo khoảng cách tiềm ẩn) được khôi phục hoàn hảo: tỉ lệ 1,000 và
  Kendall tới thứ tự trồng bằng 0 ở mọi seed n=10/14, decay 0,4/0,7.
- **Tournament: pivot là chi tiết chịu lực của QuickSort rounding.** Sắp
  xếp theo điểm tệ nhất (1,58–1,69 trung bình ở wmax=1), QuickSort pivot
  điểm-cao-nhất 1,26–1,34, pivot đầu tiên 1,25–1,36 (thắng pivot điểm ở
  n=9, thua ở n=11), tốt nhất trong 10 pivot ngẫu nhiên 1,04–1,09, còn
  điểm + relocate đạt 1,023–1,045. Kỳ vọng thứ tự ngẫu nhiên gấp
  2,4–2,7 lần OPT. Khôi phục thứ tự trồng thì ngược lại: điểm gần thứ tự
  tiềm ẩn nhất (Kendall 3,7/11,0/21,2 tại flip 0,1/0,25/0,4, gần mức của
  OPT chính xác 3,1/9,7/18,2), QuickSort xa hơn rõ (7,6/13,6/26,1) — tối
  ưu chi phí vi phạm và khôi phục thứ tự tiềm ẩn không cùng một thứ hạng
  heuristic.
- **Dynamic có chuyển pha sắc theo giá di chuyển.** Snapshot luân phiên
  path/star (n=6, T=6): Kendall moves 10 → 2 → 0 khi giá 0,25 → 0,5 → 1,
  tổng tối ưu chạm mức tĩnh 48 từ giá 1. Snapshot path xoay (thứ tự tối
  ưu xoay một bước mỗi snapshot): moves giữ nguyên 30 tới giá 0,5 rồi
  nhảy thẳng về 0 ở giá 1 — không có chế độ di chuyển một phần. Spearman
  đóng băng sớm hơn Kendall ở cùng giá danh nghĩa (footrule ≥ Kendall,
  bất đẳng thức Diaconis–Graham `K ≤ F ≤ 2K` kiểm chứng trên mẫu hoán vị
  n=6/n=7, tỉ lệ F/K quan sát 1,09–2,0).
- **Greedy cận thị bị khoá cứng ở giá cao**: trên snapshot ngẫu nhiên
  (n=6, T=6) greedy chỉ thua OPT 0,5–3,3% ở giá ≤0,5 nhưng thua 17,7% ở
  giá 3 (Kendall) trong khi một thứ tự tĩnh tốt nhất chỉ thua 0,3% —
  snapshot đầu tiên tối ưu cục bộ trở thành cái bẫy. Tối ưu độc lập từng
  snapshot ngược lại sụp ở giá cao (gấp 2,0 lần OPT Kendall, 2,86 lần
  Spearman ở giá 3) và thắng ở giá thấp (1,022 ở giá 0,1). Phí khởi đầu
  bị tính giá (charged start) cộng trung bình 3,0 ở giá 0,5 và 9,5 ở
  giá 2 so khởi đầu miễn phí trên snapshot ngẫu nhiên.

## Chạy

```bash
python3 -m unittest discover -s tests   # 25 test đối chiếu oracle
python3 -m benchmarks.bench             # 8 bảng benchmark
```

## English summary

Exact small-scale laboratory for weighted minimum linear arrangement,
its offline dynamic variant with Kendall/Spearman movement prices, and
tournament arrangement with QuickSort rounding, rebuilt explicitly from
the abstract of arXiv:2612.36378. Subset DP gives exact optima and
optima counts; a cut-profile lower bound (sum of per-size minimum cuts)
is measured against the optimum; heuristics (degree, BFS, greedy
insertion, Fiedler spectral, relocation local search, multi-start),
tournament score/QuickSort orderings, and exact dynamic programming
(Kendall transitions via multi-source Dijkstra on the permutahedron)
are compared against exact optima and brute-force oracles. Standard
library only.

## Giấy phép

MIT — xem `LICENSE`.
