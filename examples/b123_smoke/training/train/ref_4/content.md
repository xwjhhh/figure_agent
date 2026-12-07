# 3.2 Initial Pose Estimation by GS-RelocNet

Pose estimation process. In the initial stage, we regress the confidence matrix between image pixels and selected Gaussians by GS-RelocNet. Based on the confidence threshold, we establish the correspondences between pixels and Gausaians, followed by a $\mathrm { P n P }$ method with RANSAC to solve the initial pose.

![](images/3b8742787b2b21be836fded56621522917c5921fd3f081224f9655b61ffb5cf3.jpg)  
Figure 2: Architecture of GS-RelocNet. The GS-RelocNet framework integrates an RGB feature encoder, a 3D Gaussian feature encoder, an RGB descriptor decoder, a point descriptor decoder, and a confidence metric regression module. In the figure, arrows indicate the process flow, and numbers adjacent to each block denote the corresponding filter size.

Inputs and outputs of GS-RelocNet. The GS-RelocNet receives a monocular RGB image and a 3D model expressed by 3D Gaussians as inputs, and outputs the confidence scores that quantify the correspondence between pixels and 3D Gaussians. These confidence scores are then used to establish 2D-3D correspondences for camera pose prediction.

Input processing. For 2D image processing, GS-RelocNet employs patch partition and embedding to segment the images into multiple parts. For the 3D Gaussians, the point cloud serialization and embedding are exploited to transform unstructured 3D Gaussians into a structured format. Specifically, the position, alpha, covariance matrix and spherical harmonic function of 3D Gaussian are processed independently, with the features from all four components concatenated. Additionally, we incorporate features from DINO V2 Oquab et al. (2023), along with a depth estimation head, as supplementary input to enhance geometry feature learning. Notably, the parameters of the DINO V2 model are kept frozen during this process.

Architecture of GS-RelocNet. The detailed architecture of GS-RelocNet is presented in Fig. 2. It consists of a spatial image encoder, a 3D Gaussian encoder, an image descriptor decoder, a 3D Gaussian descriptor decoder, and a confidence matrix decoder. Within both encoders and decoders, we incorporate a unidirectional feature fusion module to facilitate effective feature sharing from the model to the RGB image. The image branch employs a Swin Transformer Liu et al. (2021) architecture, consisting of multiple Swin Blocks, while the point cloud branch utilizes Point Transformer V3 Wu et al. (2024) for 3D Gaussian feature learning.

Unidirectional feature fusion module. Between consecutive image and 3D Gaussian learning blocks, we propose a unidirectional feature fusion module to combine 2D and 3D features, shown at the lower left of Fig. 2. The module takes image features and geometry features as inputs, and outputs the fused features of the two parts. Let the input RGB feature have dimensions $H _ { u } \times W _ { u } \times D _ { u }$ , and the model feature have dimensions $N _ { m } \times D _ { m }$ . The whole fusion process is as follows.

Step 1, alignment of features. The module aligns the image and 3D model features. Specifically, the RGB feature is reshaped to $N _ { m } \times ( H _ { u } \times W _ { u } \times D _ { u } / N _ { m } )$ , followed by a 1D convolution to transform it to $N _ { m } \times D _ { m }$ , aligning with the model feature dimensions.

Step 2, fusion with self-attention. In this step, the features from the image and 3D Gaussian are first added. Subsequently, multi-head self-attention is applied to added features and original model features respectively. Finally, the both features are again added to achieve feature fusion.

Step 3, feature transformation. The combined feature is reshaped to $H _ { u } \times W _ { u } \times ( N _ { m } \times D _ { m } / H _ { u } / W _ { u } )$ . A Swin Transformer block is then applied to restore the feature dimensions to $H _ { u } \times W _ { u } \times D _ { u }$ , matching the input RGB feature. The input RGB feature is added to this output to produce the merged feature.

Step 4, iterative fusion. Steps 1 through 3 are iteratively applied. Specifically, the fused features from the current iteration are used as the RGB input for the next iteration.

Through these steps, GS-RelocNet can perform one-way fusion of 2D image and 3D Gaussian features. Specifically, the model features can influence the image descriptor learning, but not the other way around. On one hand, this feature sharing enhances RGB feature descriptor learning. On the other hand, the independence of model descriptor learning allows for pre-prediction of model descriptors before the inference stage, significantly accelerating the overall process. In summary, we argue that this fusion mechanism contributes to the localization task, and its effectiveness will be validated in the subsequent experiments.

Confidence matrix regression. After regressing the $N _ { i }$ image descriptors and $N _ { g }$ 3D Gaussian descriptors, GS-RelocNet performs regression of a confidence matrix with $N _ { i } * N _ { g }$ scores, where each score represents the confidence between its corresponding image and 3D Gaussian. The regression process proceeds as follows. First, for the image features, GS-RelocNet applies a positional encoding operation followed by a self-attention operation. Similarly, for the 3D Gaussian features, GS-RelocNet also applies a self-attention operation. Next, cross-attention is applied to the two sets of features. Finally, a dual softmax operation is employed to predict the final confidence matrix.

Loss of GS-RelocNet. To train GS-RelocNet, we need to construct the ground truth confidence between each 3D Gaussian and image pixel. Given a 3D Gaussian with 2D covariance matrix $\Sigma$ under the current view, then the ground truth confidence is calculated as the following formula,

$$
C _ { g } = \frac { 1 } { 2 \pi \mid \Sigma \mid } e x p [ - \frac { 1 } { 2 } ( x - \mu ) ^ { T } \Sigma ^ { - 1 } ( x - \mu ) ] ,
$$

where $\mu$ denotes the 2D Gaussian center, and $x$ is the pixel position.