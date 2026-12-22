Poor training:
1) The extra (64, 64) convolution layer had training saturation at 80%;
2) Removing the extra (64, 64) convolution layer created poor training saturation at 50%;

Improvements 
- Removed BatchNorm2d() - better consistent learning;
- Since AdaptiveAvgPool2d() reduces spatial information, we pass normalized coordinates to retain agent and goal positional information;
- Added back the extra (64, 64) convolution layer;