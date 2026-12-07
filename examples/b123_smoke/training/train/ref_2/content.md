# 3 Method

In this work, we propose a general explainable and extendable multimodal framework for deepfake detection, which consists of three key stages: (1) Model Feature Assessment (MFA) evaluates and ranks the forgery-related features, (2) Strong Feature Strengthening (SFS) enhances the model’s strong features and Weak Feature Supplementing (WFS) leverages Specific Feature Detector $( S F D )$ to compensate the model’s weak features, and eventually resulting in an explainable dataset, and (3) The MLLM is fine-tuned on this dataset and then used for inference for enhanced deepfake detection and explanations. In the following content, we will introduce the technical details of these stages.

![](images/a56f675d4cf7773529c5000305596c5fe7c3c42eaa7a35e0185fe92ed415a2f8.jpg)  
Figure 3: A comprehensive breakdown of the three-stage methodology for $\mathcal { X } ^ { 2 }$ -DFD. In Stage 1, an automated procedure for forger-related feature generation, evaluation, and ranking is implemented within the MFA (Model Feature Assessment) module. Stage 2 incorporates the SFS (Strong Feature Strengthening) module, which automates the generation of explanatory annotations for a fine-tuning dataset consisting of real and fake images, leveraging strong features, alongside the WFS (Weak Feature Supplementing) module, which employs a specific feature detector to produce explanations for weak features. Stage 3 entails model fine-tuning and inference, empowering the model to excel in detection performance and provide precise explanations, utilizing both its proficient strong features and less proficient weak features for improved detection and explanation.

# 3.1 Model Feature Assessment (MFA)

As depicted in the top row of Figure 3, the MFA module consists of three sequential stages: featurerelated question generation, assessment, and ranking. Each stage plays a crucial role in identifying and prioritizing forgery-related features.

Step 1: Feature-related Question Generation. For each candidate forgery-related feature, a corresponding question is formulated to assess its presence in an image. Given that these features are not predefined, a Large Language Model (LLM), such as GPT-4o, is leveraged to generate a diverse set of $N _ { f }$ questions, denoted as $F _ { i }$ . These questions are designed to probe key forgery indicators, including facial inconsistencies, unnatural color, and texture mismatches elements critical for deepfake detection.

Step 2: Model Feature Assessment. Each generated question is paired with an image from the assessment dataset, forming structured prompts for model inference. The Multi-Modal Large Language Model (MLLM) then responds with binary outputs (yes or no), which are aggregated into a confusion matrix to quantify the reliability of each feature. Specifically, for an image $x _ { j }$ and question $F _ { i }$ , where $i$ represents the index of forgery feature-related question, and $j$ represents index of an image, the MLLM produces:

$$
R _ { i , j } = { \mathcal { M } } _ { \mathrm { b a s e } } ( F _ { i } , x _ { j } ) ,
$$

where $R _ { i , j } \in \{ \mathsf { y e s } , \mathsf { n o } \}$ , representing the model’s response. This step ensures that the generated questions effectively capture forgery-related discrepancies.

Step 3: Feature Ranking. To prioritize the most discriminative features, questions are ranked based on their Balanced Accuracy $( B A )$ :

$$
\mathbf { B A } _ { i } = \frac { 1 } { 2 } \left( \frac { \mathbf { T P } _ { i } } { \mathbf { T P } _ { i } + \mathbf { F N } _ { i } } + \frac { \mathbf { T N } _ { i } } { \mathbf { T N } _ { i } + \mathbf { F P } _ { i } } \right) ,
$$

where $\mathrm { T P } _ { i }$ , $\mathrm { T N } _ { i }$ , $\mathrm { F P } _ { i }$ , $\mathrm { F N } _ { i }$ denote True Positives, True Negatives, False Positives, and False Negatives, respectively. Due to potential class imbalance between real and fake samples in the dataset, we use the simple and widely adopted Balanced Accuracy (BA) metric. This fairly evaluates both classes, aiding effective feature ranking. The ranking identifies the most reliable forgery-related features for discrimination.

Following the automated ranking, human verification is further conducted to ensure the reliability of the identified fake features. This step mitigates potential biases or misinterpretations by the LLM, refining the final selection of discriminative features. Additionally, irrelevant or non-discriminative features are filtered out, with minimal instances of erroneous or unrelated outputs.

# 3.2 Strong Feature Strengthening (SFS)

The SFS module constructs datasets by leveraging the strong feature capabilities identified as highperforming by the MFA module. This process comprises two key steps.

Step 1: Real/Fake Prompts Generation. Leveraging the strong features from the MFA module, we generate specialized prompts to guide the MLLM’s focus during the fine-tuning phase. Specifically, we first utilize GPT-4o to summarize these strong features and construct two distinct prompts: one tailored for real images $\left( { \bf P } _ { \mathrm { r e a l } } \right)$ and another for fake images $\left( { \bf P } _ { \mathrm { f a k e } } \right)$ . These prompts are formulated as: $\mathbf { P } _ { \mathrm { r e a l } } = f ( \mathbf { F } _ { \mathrm { r e a l } } ) , \quad \mathbf { \bar { P } } _ { \mathrm { f a k e } } = f ( \mathbf { F } _ { \mathrm { f a k e } } )$ , where $\mathbf { F } _ { \mathrm { r e a l } }$ and $\mathbf { F } _ { \mathrm { f a k e } }$ denote the sets of strong features relevant to real and fake images, respectively. Also, $f$ represents any LLMs. Here, we employ GPT-4o for implementation.

Step 2: Fine-tuning Dataset Construction. A fine-tuning dataset $D _ { f t }$ comprising VQA-style (visual question answering) pairs, which is constructed by pairing each image with the corresponding (real or fake) prompt. Each image is annotated with the specific features it exhibits, and the standardized prompt $\mathbf { P _ { f i x e d } }$ is defined as: $\mathbf { P _ { f i x e d } } =$ “Is this image real or fake?" The model’s response is structured to begin with a definitive statement—“This image is real/fake"—followed by an explanation based on the identified features. Formally, the final answer is represented as: $\mathbf { A _ { f i n a l } } = \mathbf { \tilde { \Gamma } } \mathbf { \tilde { T h i s } }$ image is real/fake” $+ \mathbf { A } _ { \mathbf { r e a l / f a k e } }$ . Consequently, each VQA-style pair of the fine-tuning dataset $D _ { f t }$ is formalized as: $\mathbf { V Q A } = \left( \mathrm { I m a g e } , \mathbf { P _ { f i x e d } } , \mathbf { A _ { f i n a l } } \right)$ .

# 3.3 Weak Feature Supplementing (WFS)

The WFS module construct datasets by integrating specific feature detectors, which are specialized in detecting features where the MLLM shows weakness. This module follows two steps:

Step 1: Specific Feature Detector Invocation. For features that the MLLM identifies as weak, we deploy an specific deepfake detector (e.g., a blending-based detector [41]). This specific feature detector processes the input image and generates a prediction. Note that we also employ other SFDs for implementation, and we provide an in-depth analysis for this in the Appendix G. Specifically, when utilizing a blending detector as an instance of SFD, a blending score $s$ is produced: $s =$ $\sigma ( \mathrm { B l e n d D e t e c t o r } ( x ) )$ , where $x$ denotes the input image, and $\sigma$ denotes the sigmoid function that transforms the logits output of the BlendDetector into the 0-1 range.