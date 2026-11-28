# 改進架構

Full 使用 PersonViT Teacher E240、每組四個 experts、E6 和 E7。E6 保護原始 48，從 rank 49–96 greedy 補 16。R 是逐圖逐分支 min-max cosine。局部冗餘為 max(正 cosine × Gaussian grid proximity)，λ=.10、σ=1。SPE 再對已選 INV 的同一格扣 β=.03，重疊仍允許。E7 三組各用 768→64→4 MLP，中間 GELU。訓練負載平衡採 4 Σ stopgrad(fᵢ) pᵢ，fᵢ 由實際 Top-2 dispatch 計數，pᵢ 取完整 FP32 softmax 平均，保留 group reduction 與 0.0001 係數。E5、Depth、Mask 與 Parsing 屬歷史研究。
