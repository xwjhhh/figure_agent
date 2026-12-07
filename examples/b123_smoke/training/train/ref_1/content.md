# 3 Methods

The method we propose is based on a Hierarchical VAE (HVAE) backbone similar to the ones described in [28, 24]. We modify the standard HVAE setup by $( i )$ using a Gaussian mixture model (GMM) instead of the default Gaussian, so every semantic class we want to distinguish has its own predetermined Gaussian region, and by $( i i )$ adding a contrastive loss (CL), we further ensure that latent encodings are grouped by their semantic similarity through all hierarchy levels.

As the basis for our work, we used the openly available HVAE backbone of Hierarchical DivNoising (HDN) [24]. HVAES, as introduced elsewhere [28, 32, 21, 24], consist of a bottom-up path (encoder) and a top-down path (decoder) with trainable parameters $\phi$ and $\theta$ , respectively. The encoder extracts features from a given input $_ { \textbf { \em x } }$ at progressively coarser scales, creating a hierarchical latent encoding $_ z$ that splits into sub-spaces $z _ { i } , i = 1 \dots L$ , with $L$ being the number of hierarchy levels, or latent layers, in the HVAE. The decoder network in regular HVAES reconstructs $_ { \textbf { \em x } }$ , starting from the topmost latent variables $z _ { L }$ . Here, we first switch from reconstructing $_ { \textbf { \em x } }$ to inpainting a masked central region in $_ { \textbf { \em x } }$ , as described next.

Autoencoding vs. Inpainting. In contrast to regular VAEs and HVAES that use a reconstruction loss on full input patches $_ { \textbf { \em x } }$ , we are using masked autoencoding instead [18]. Since our aim is to learn semantic features that can be used for pixel-level semantic segmentation, the zero-masking we employed asks the network to only reconstruct the masked region, effectively learning features that best represent the masked semantic class. We conducted experiments with masked regions of various sizes and have always ensured that all masked pixels were from the same semantic class, see Table 8.

The model is trained to reconstruct the masked center pixel(s) using an MSE-based inpainting loss on $\boldsymbol { X }$ , a training batch of inputs, of size $B$ , as

$$
\mathcal { L } _ { \mathrm { I } } = \frac { 1 } { B } \sum _ { { \pmb x } \in X } \left( { \pmb x } ^ { \mathrm { m a s k } } - \hat { { \pmb x } } ^ { \mathrm { m a s k } } \right) ^ { 2 } ,
$$

where $\hat { \pmb x } ^ { \mathrm { m a s k } }$ is the inpainted masked region the decoder predicted, and $x ^ { \mathrm { m a s k } }$ is the mask region of the respective input patch prior to zero-masking.

HVAEs with Gaussian Priors. The Gaussian prior of regular VAEs only applies to the topmost hierarchy level in HVAES, where it remains $\mathcal { N } ( 0 , I )$ as depicted in Figure S1.

The latent variables $_ { z }$ of a HVAE are split into $L$ layers $z _ { i } , i \in [ 1 , . . . , L ]$ so that

$$
p _ { \theta } ( z ) = p _ { \theta } ( z _ { L } ) \prod _ { i = 1 } ^ { L - 1 } p _ { \theta } ( z _ { i } | z _ { i + 1 } ) ,
$$

$$
p _ { \theta } ( z _ { L } ) = \mathcal { N } ( z _ { L } | \mathbf { 0 } , I ) ,
$$

$$
p _ { \theta } ( z _ { i } | z _ { i + 1 } ) = \mathcal { N } ( z _ { i } | \mu _ { p , i } ( z _ { i + 1 } ) , \sigma _ { p , i } ^ { 2 } ( z _ { i + 1 } ) ) \ \mathrm { a n d }
$$

$$
p _ { \theta } ( \pmb { x } | z _ { 1 } ) = \mathcal { N } ( \pmb { x } | \mu _ { p , 0 } ( z _ { 1 } ) , \sigma _ { p , 0 } ^ { 2 } ( z _ { 1 } ) ) ,
$$

where $\mu _ { \theta } ( z _ { i } )$ and $\sigma _ { \theta } ^ { 2 } ( z _ { i } )$ represent the mean and the variance of the latent encoding, parameterized by $\theta$ .

For each layer $i$ , the approximate posterior $q _ { \phi } ( \boldsymbol { z } _ { i } | \boldsymbol { x } , \boldsymbol { z } _ { < i } )$ , computed by the encoder, is defined as

$$
\begin{array} { r } { q _ { \phi } ( z _ { i } | \pmb { x } , \pmb { z } _ { < i } ) = \mathcal { N } ( z _ { i } ; \mu _ { \phi } ( \pmb { x } , \pmb { z } _ { < i } ) , \sigma _ { \phi } ^ { 2 } ( \pmb { x } , \pmb { z } _ { < i } ) ) , } \end{array}
$$

where $\mu _ { \phi } ( \pmb { x } , \pmb { z } _ { < i } )$ and $\sigma _ { \phi } ( \pmb { x } , \pmb { z } _ { < i } )$ are functions parameterized by $\phi$ , and are the mean and variance conditioned on the input $_ { \textbf { \em x } }$ and the latent variables from lower layers $j < i$ , denoted by $z _ { < i }$ .

The KL divergence term for each layer in the Evidence Lower Bound (ELBO) is

$$
\begin{array} { r } { \mathbb { E } _ { q _ { \phi } ( \pmb { z } _ { > i } | \pmb { x } ) } \left[ \mathrm { K L } \left( q _ { \phi } ( \pmb { z } _ { i } | \pmb { x } , \pmb { z } _ { < i } ) \| p _ { \theta } ( \pmb { z } _ { i } | \pmb { z } _ { i + 1 } ) \right) \right] , } \end{array}
$$

where $z _ { > i }$ are all $z _ { j }$ for $j > i$ .

HVAEs with a GMM Prior. When replacing the topmost prior $p _ { \theta } ( z _ { L } )$ in an HVAE with a Gaussian mixture model (GMM), the prior becomes a weighted sum of Gaussians

$$
p _ { \theta } ( z _ { L } ) = \sum _ { c = 1 } ^ { C } \pi _ { c } \mathcal { N } ( z _ { L } ; \mu _ { c } , \sigma _ { c } ^ { 2 } ) ,
$$

where $C$ is the total number of Gaussian components and also the number of semantic classes we want to distinguish, $\pi _ { c }$ are the mixing coefficients of the GMM with $\textstyle \sum _ { c = 1 } ^ { C } \pi _ { c } = 1$ , and $\mathcal { N } ( z _ { L } ; \mu _ { c } , \sigma _ { c } ^ { 2 } )$ is a Gaussian component with mean $\mu _ { c }$ and standard deviation $\sigma _ { c }$ .

Note that there is a one-to-one correspondence between Gaussian components of the GMM and the semantic classes $\epsilon$ -Seg is supposed to distinguish. This would ensure that the latent variable follows a categorical distribution over the semantic classes; we ideally want the mixture assignment $\pi = ( \pi _ { 1 } , \ldots , \pi _ { C } )$ to act as a one-hot vector, i.e. one $\pi _ { c }$ should be 1, and the rest should be 0.

However, in practice, learning a fully discrete $\pi$ is challenging because the standard VAE framework with a GMM prior typically results in soft assignments [10]. To encourage hard assignments, one could $( i )$ use a Gumbel-Softmax [19] trick to approximate categorical sampling while maintaining differentiability [8], $( i i )$ introduce an entropy loss to encourage $\pi _ { c }$ values to be closer to either 0 or 1. In our experiments, we used the Gumbel-Softmax during training, while reverting to the standard softmax at inference time. We also introduced an entropy loss term as a form of self-supervision, which yielded moderate improvements in the Gumbel-Softmax-based results (see Supplementary Material), but did not lead to significant gains w.r.t. the best-performing softmax configuration. We therefore report the softmax-based results as our main findings, without the additional training phase using the entropy loss. In future work, we plan to investigate alternative self-supervision strategies to further enhance the segmentation performance, leveraging the vast amount of available unlabeled data, within the proposed framework.

The approximate posterior for the topmost latent $z _ { L }$ , can now be expressed as

$$
q _ { \phi } ( z _ { L } | \pmb { x } ) = \sum _ { l = 1 } ^ { C } q _ { \phi } ( c = l | \pmb { x } ) q _ { \phi } ( z _ { L } | \pmb { x } , c = l ) ,
$$

where $q _ { \phi } ( c | \pmb { x } )$ is the approximate posterior probability of the GMM component $c$ set to label $l$ given input $_ { \textbf { \em x } }$ and $q _ { \phi } ( \boldsymbol { z } _ { L } | \boldsymbol { x } , c )$ is the topmost approximate posterior conditioned on $_ { \textbf { \em x } }$ and component $c$ We model $q _ { \phi } ( \boldsymbol { z } _ { L } | \boldsymbol { x } , c )$ over all possible labels itself with a Gaussian

$$
q _ { \phi } ( \boldsymbol { z } _ { L } \mid \boldsymbol { x } , c ) = \mathcal { N } ( \boldsymbol { z } _ { L } ; \mu _ { L } ( \boldsymbol { x } ) , \sigma _ { L } ( \boldsymbol { x } ) ) ,
$$

by predicting $\mu _ { L } ( \pmb { x } )$ and $\sigma _ { L } ( \pmb { x } )$ (see boxes labeled with “posterior” in Figure 1). In practice, the parameters $\mu _ { L } ( \pmb { x } )$ and $\sigma _ { L } ( \pmb { x } )$ are computed once from the FiLM-conditioned encoder output and are shared across all components $l$ . As a result, the mixture in Equation 9 reduces to

$$
q _ { \phi } ( \pmb { z } _ { L } | \pmb { x } ) = \mathcal { N } ( \pmb { z } _ { L } ; \mu _ { L } ( \pmb { x } ) , \sigma _ { L } ( \pmb { x } ) ) ,
$$

as depicted in Figure 1. In order to predict $\mu _ { L } ( \pmb { x } )$ and $\sigma _ { L } ( \pmb { x } )$ ), we must compute the conditional posterior.

Computing the Conditional Posterior. In this section, we describe the main backbone of our method leading from a given input patch $\mathbf { \pmb { x } } \in \pmb { X }$ to the computed posteriors $q _ { \phi } = \mathcal { N } ( \pmb { \mu } ( \pmb { x } ) , \pmb { \sigma } ^ { 2 } ( \pmb { x } ) )$ . Figure 1 illustrates the overall pipeline of $\epsilon$ -Seg.

The encoder, parametrized by $\phi$ , processes $_ { \textbf { \em x } }$ , leading to intermediate features $h$ in the topmost hierarchy level $L$ . These features are then passed through an MLP classifier (rouge box in Figure 1), producing a vector of logits $f ( h )$ with dimensionality $C$ , coinciding with the number of classes $\epsilon$ -Seg is tasked to distinguish.

Instead of directly using $h$ as our posterior distribution parameters, as done in our Vanilla HVAE baseline, we are using $f ( h )$ , fed through two additional MLPs, $g _ { \gamma }$ and $g _ { \beta }$ (see violet boxes in Figure 1), to compute parameters, $\gamma$ and $\beta$ such that $\gamma = g _ { \gamma } ( f ( h ) )$ and $\beta = \dot { g } _ { \beta } ( f ( h ) )$ .

Those MLPs are mapping logits $f ( h )$ into feature-wise scaling and shifting factors. In this way, the encoded features $h$ are modulated via these FiLM [23] parameters $\gamma$ and $\beta$ into $h ^ { \prime }$ via computing $h ^ { \prime } = \gamma \odot h + \beta$ , where $\odot$ denotes the Hadamard product (element-wise multiplication). The modulated feature representation $h ^ { \prime }$ is then chunked into two parts, $\pmb { \mu } _ { L } ( \pmb { x } )$ and ${ \pmb \sigma } _ { L } ( { \pmb x } )$ , and used to parameterize the conditional Gaussian posterior in Equation 11.

The Latent Sematic Segmentation Head. To avoid computationally costly downstream latent space clustering to perform the semantic segmentation task (as done in Xie et al. [34] and Han et al. [14] using K-Means clustering), we are introducing a segmentation head tasked to perform the semantic pixel classification tasks directly from the computed logits $f ( h )$ .

To compute $q _ { \phi } ( c | \pmb { x } )$ of Equation 9, we use a categorical reparameterization trick via GumbelSoftmax [19].

The standard Gumbel-Softmax formula using the class probabilities $\pi _ { i }$ is

$$
y _ { i } ^ { \prime } = \frac { \exp ( ( \log \pi _ { i } + g _ { i } ) / \tau ) } { \sum _ { j = 1 } ^ { C } \exp ( ( \log \pi _ { j } + g _ { j } ) / \tau ) } ,
$$

where $g _ { i } \sim \mathrm { G u m b e l } ( 0 , 1 )$ are Gumbel noise samples. Instead of probabilities $\pi _ { i }$ , we work with logits $f ( h )$ (raw scores before softmax). The equivalent formula becomes

$$
y _ { i } ^ { \prime } = \frac { \exp ( ( f _ { i } ( h ) + g _ { i } ) / \tau ) } { \sum _ { j = 1 } ^ { C } \exp ( ( f _ { j } ( h ) + g _ { j } ) / \tau ) } .
$$

The temperature parameter $\tau$ in the Gumbel-Softmax distribution plays a crucial role in controlling the degree of discreteness in the sampled values. During training, $\tau$ is often annealed from a higher value to a lower one, gradually transitioning from a smooth approximation to a discrete categorical distribution.

In ϵ-Seg, we use a typical annealing schedule $\tau = \operatorname* { m a x } ( \tau _ { \operatorname* { m i n } } , \exp ( - r t ) )$ , where $r = 0 . 9 9 9$ is the decay rate, $\tau _ { \mathrm { m i n } } = 0 . 5$ , and $t$ is the training step. Therefore, Gumbel enables the differentiable sampling of categorical variables, improving gradient estimation, and semi-supervised classification [19].

Next, we draw a vector $\boldsymbol { y } ^ { \prime }$ , representing the class assignment (segmentation prediction) for an input patch $\mathbf { \boldsymbol { x } } ^ { ( i ) }$ in the batch $\boldsymbol { X }$ , by sampling from the Gumbel-Softmax distribution parameterized by logits $f ( h )$ with temperature $\tau$ .

For input patches $\pmb { x } ^ { ( i ) } \in \pmb { X }$ for which we know the class label $l _ { i }$ , we want to ensure that $y _ { l } ^ { \prime ( i ) } \in { \mathbf { } } y ^ { \prime ( i ) }$ is the largest entry. We do so using the cross-entropy loss

$$
\mathcal { L } _ { C E } = - \sum _ { \mathbf { x } ^ { ( i ) } \in \pmb { X } } l o g y _ { l } ^ { \prime ( i ) } .
$$

Computing the Kullback Leibler Divergence. As it is commonly done in VAEs [20], the KLdivergence term is regularizing the parameters of our encoder, $\phi$ , such that the approximate posterior will be close to our prior $p _ { \theta } ( z )$ . In HVAES, KL is computed at each hierarchy level. Changing from a standard Gaussian prior at the highest hierarchy level $L$ to using a GMM prior, as described earlier in this section, requires us to define a strategy to compute the KL-divergence appropriately.

Hershey and Olsen [17] address the challenge of efficiently approximating the KL divergence between two GMMs, and Durrieu et al. [13] propose lower and upper bounds to estimate this divergence. While these approaches can be needed in practical setups [10, 8], we only need to compute the KL divergence between the posterior $q _ { \phi } ( z _ { L } | \pmb { x } )$ (Equation 11) and the $l$ -th GMM component, where $l$ is either the known class label for an input patch $\mathbf { \boldsymbol { x } } ^ { ( i ) }$ , or $l = \arg \operatorname* { m a x } \quad y ^ { \prime ( j ) }$ for a patch $\pmb { x } ^ { ( j ) }$ for $y ^ { \prime ( j ) } { \in } y ^ { \prime ( j ) }$   
which we do not have a ground truth class label.

Hence, Equation 8 becomes $p _ { \theta , c } ( z _ { L } ) = \mathcal { N } ( z _ { L } ; \mu _ { l } , \sigma _ { l } ^ { 2 } )$ , and $\mathcal { L } _ { K L }$ is therefore still computed as the divergence between two normal distributions. The KL loss over all hierarchy levels is therefore

$$
\begin{array} { r } { \mathcal { L } _ { K L } = - ( \mathrm { K L } ( q _ { \phi } ( z _ { 1 } | x ) \parallel p _ { \theta } ( z _ { 1 } | z _ { 2 } ) ) + \sum _ { i = 2 } ^ { L - 1 } \mathrm { K L } ( q _ { \phi } ( z _ { i } | z _ { i - 1 } ) \parallel p _ { \theta } ( z _ { i } | z _ { i + 1 } ) ) + \mathrm { K L } ( q _ { \phi } ( z _ { L } | z _ { L - 1 } , c ) \parallel p _ { \theta , c } ( z _ { L } ) ) ) . } \end{array}
$$

Contrastive Loss. The contrastive loss consists of two terms, positive pair loss $\mathcal { L } _ { + }$ , which encourages proximity between samples belonging to the same class, and negative pair loss $\mathcal { L } _ { - }$ , that penalizes proximity between samples of different classes, ensuring inter-class separation. We define boolean matrices and for positive pairs and negative pairs, respectively, as $P _ { i j } = \left\{ { 1 \atop 0 } \right.$ if ot $l _ { i } = l _ { j }$ and e $i \neq j$ , $P$ $N$   
and $N _ { i j } = \left\{ { \begin{array} { l l } { 1 } & { { \mathrm { i f } } \ l _ { i } \neq l _ { j } , } \\ { 0 } & { { \mathrm { o t h e r w i s e } } } \end{array} } \right.$ , with $l _ { i }$ and $l _ { j }$ being the labels of patches $i$ and $j$ , respectively. These loss terms then become $\begin{array} { r } { \mathcal { L } _ { + } = \frac { 1 } { \sum _ { i , j } P _ { i j } } \sum _ { i , j } P _ { i j } \cdot \mathcal { D } ( \pmb { \mu } ^ { ( i ) } , \pmb { \mu } ^ { ( j ) } ) } \end{array}$ and $\begin{array} { r } { \mathcal { L } _ { - } = \sum _ { i , j } N i j \cdot \ell _ { - } ( \mathcal { D } ( \pmb { \mu } ^ { ( i ) } , \pmb { \mu } ^ { ( j ) } ) ) } \end{array}$ , with $\mu ^ { ( i ) }$ being the predicted means of the posterior distribution over all hierarchy levels for a patch $i$ in batch $\boldsymbol { X }$ , and $\bar { \mathcal { D } } ( \mu ^ { ( i ) } , \mu ^ { ( j ) } )$ a distance function. In our experiments, we used the Euclidean distance. Note that for $\mathcal { L } _ { - }$ we define the penalty function $\ell _ { - } ( d ) = { \binom { 0 } { ( m - d ) ^ { 2 } } }$ otherwise if d ≥ m, , with $m$ being the so-called margin, a hyperparameter that must be set appropriately, e.g. using grid-search. The full contrastive loss term is finally defined as

$$
\mathcal { L } _ { C L } = \lambda \mathcal { L } _ { + } + ( 1 - \lambda ) \mathcal { L } _ { - } ,
$$

with $\lambda$ being a hyperparameter that balances the positive and negative pair loss with each other.

Readers might wonder why a contrastive loss is useful when a GMM prior is used, where for each structure to be classified (i.e. for each label) we have defined a Gaussian component in its own right. The main reason is that the GMM prior only takes effect at the uppermost hierarchy level $L$ . At all levels $i < L$ , $\mathcal { L } _ { C L }$ is taking care of the desired label-wise segregation of latent encodings.

The Overall Loss of $\epsilon$ -Seg. Taken all together, the overall loss of $\epsilon$ -Seg is

$$
\mathcal { L } = \mathcal { L } _ { I } + \alpha _ { 1 } \mathcal { L } _ { C E } + \alpha _ { 2 } \mathcal { L } _ { K L } + \alpha _ { 3 } \mathcal { L } _ { C L } ,
$$

Table 1: Dice similarity coefficient per class and average across all classes on the “BetaSeg” dataset [22]. Methods marked with an asterisk use K-Means clustering on latent features to conduct semantic segmentation (see Section 3). U: Unrecognized, N: Nucleus, G: Granules, M: Mitochondria.   
![](images/a4662bdaa54ddd1b4238015a306a64ed630cec0c7925d487910a47ca4b5c1465.jpg)

![](images/2f9be7d886b38e81b169b8d79b97f55852e1867318323a5a3be4df5597526a8a.jpg)  
Figure 2: Qualitative segmentation result on part of the test image stack (here we show section 627 of high_ $. c 4$ of the “BetaSeg” dataset [22]).

where $\alpha _ { i }$ ’s are hyperparameters to adjust the contribution of each loss with each other. We tuned those hyperparameters using grid search and by manual tuning.

Next, we show empirical results we obtained using $\epsilon$ -Seg and comparisons to several baseline methods on two dense EM datasets and one fluorescence microscopy dataset.