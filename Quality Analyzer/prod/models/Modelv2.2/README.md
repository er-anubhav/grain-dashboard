# Modelv2.2 Release Package

- **Weights (`weights/`):** `shared_convnext_v2_2.onnx` (`(l1, l3, l4, red)`), `Modelv2_2_Shared_ConvNeXt_best.pth`, `A7b_seg_rf6_ft_best.onnx`
- **L1 (4-cls):** `Rice`, `Paddy_Husk`, `FM`, `Dehusked` (`97.64%` test macro-F1)
- **Red_Grain Head:** `91.80%` test F1 (`100.0%` precision, `84.85%` recall @ `0.80`)
- **Rules:** `Chalky > 50%`, `Big_Broken 25-75%`, `Small_Broken 0-25%`, backend-only `0-12.5%` `organic_fm`
