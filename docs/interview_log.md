# Interview log

Notes for explaining the Phase 4 encoder finding. No interview dialogue.

## Truncated encoder

The Phase 4 reference encoder stops after ResNet-18 layer2.
`_resnet18_stride8` keeps conv1, bn1, relu, maxpool, layer1, and layer2.

Parameter counts from the built modules:

- conv1 9,408, bn1 128, layer1 147,968, layer2 525,568
- truncated body 683,072, plus the 1x1 projection 8,256, encoder 691,328
- reference LSS total 772,462, about 0.77 M
- full ResNet-18 11,689,512
- truncated EfficientNet-B0 LSS total 149,488
- full EfficientNet-B0 trunk plus neck, a2 LSS total 5,579,722

The paper uses the full EfficientNet-B0 trunk to stride 32, then
upsamples and concatenates with the stride-16 features. The truncated
cut never reached those stages.

On trainval val, a2 scored vehicle 0.3185 and drivable 0.6427. The
3-seed truncated-encoder mean is 0.2651 and 0.5202. The paper's reported
scores are 32.07 and 72.94. The full EfficientNet-B0 trunk closed most
of the measured gap.
