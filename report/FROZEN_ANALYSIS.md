# Frozen

Freeze 包含 patch embedding、pos_embed、CLS、全 ViT blocks、base norm 與 b1。原 ViSA 新增 view/task tokens、Expert、共享 GCN 和 ReID heads 保持可訓練。檢查 encoder 初末 hash、參數梯度與 optimizer exclusion，並保持凍結 blocks 的 eval mode。
