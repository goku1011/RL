Lessons during training
- Original architecture created poor training saturation at 50%;
- Add layer to MLP - additional (64, 64) convolution layer had training saturation at 80%;

- Removed BatchNorm2d() - better consistent learning; reached training accuracy 98%
- Since AdaptiveAvgPool2d() reduces spatial information, we pass normalized coordinates to retain agent and goal positional information;
