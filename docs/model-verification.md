# Model verification receipt

The public architecture was checked against the archived production
multiclass checkpoint on 21 July 2026.

- archived checkpoint tensors: **598**;
- inference tensors after excluding `AuxLogits.*`: **584**;
- class order: `akiec`, `bcc`, `bkl`, `df`, `mel`, `nv`, `vasc`;
- enabled blocks: CBAM, FiLM and DropBlock;
- legacy `AuxLogits.*` tensors are excluded because the inference graph does
  not use the training-only 1000-class auxiliary head;
- all remaining tensors load strictly into the public definition;
- inference parameters: **23,599,787**;
- output shape: **1 × 7** logits.

The corresponding PyTorch and ONNX production graphs were also compared on a
deterministic set of 100 HAM10000/ISIC images. They agreed on 100/100 predicted
classes; the largest absolute probability difference was `1.013279e-06`.

This proves implementation parity for that controlled sample. It does not
prove diagnostic performance, fairness, robustness to distribution shift or
clinical safety.
