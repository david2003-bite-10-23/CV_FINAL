# ViSA 原始架構

RGB 256×128 送入 ViT-B/16，寬度 768。CARGO 以 stride 12×12 形成 210 個 patch，LAGPeR 以 12×10 形成 252 個。VAB 有 CLS、view 與 patch tokens。ETGM 以 INV 路由 Shared，SPE 依視角路由 Aerial 或 Ground，使用三個 Expert bank，按設定選取 Expert 並對選中的 logits 做 softmax。正式矩陣中只有 LAGPeR M00 採官方 Top-3。原版 expert 以學習到的 prompt 查詢其輸入，分支輸出送入 DLFM 的 shared GCN。DLFM 以兩組 cosine 分數各選 64，gather 原始特徵，拼接語意 token 並建圖，接 attention、FFN 與融合。檢索用 1536 維全域與局部合併特徵。Loss 有全域／局部 identity CE 和 triplet，另有 view CE、正交與原 MoE 負載平衡。程式保留官方共享 GCN 與原梯度路徑，完整設定須核對各 run 的 resolved config。
