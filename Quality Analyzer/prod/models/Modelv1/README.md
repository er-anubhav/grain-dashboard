# Modelv1 Frozen Baseline Snapshot

Frozen before starting Model v2 (Paddy/Husk vs Dehusked separation experiment).

## Included Weights (`weights/`)
- `A7b_seg_rf6_ft_best.pt` / `.onnx` (Stage 0 1-class grain segmentation)
- `Shared_ConvNeXt_L1_L3_L4_best_model.pth` / `shared_convnext.onnx` (ConvNeXt L1=3, L3=3, L4=1)
- `legacy/best.onnx`, `legacy/grain_resnet50.onnx`

## Known Baseline Limitations
- Report/UI labels `counts['Husk']` (paddy) as `Dehusked Grains`.
- `p_husk >= 0.95` misses 350 / 2,931 (11.9%) real Canon 300-DPI paddy grains.
- True dehusked brown rice (UNIDO) mostly leaks to `Discoloured` (128/150) and `Damaged` (80/150).
