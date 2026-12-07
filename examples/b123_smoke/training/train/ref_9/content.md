# 3 Method

# 3.1 Motivation and overview

In DSE theory, when dealing with highly conflicting information, existing methods cannot adequately consider the lack of precision due to ambiguity or uncertainty in BBAs. First, the existing allocation methods based on the splitting idea assume that the allocation is based on the premise of uniform splitting, which assumes that all subsets are equally proportioned to distribute the quality and cannot be dynamically adjusted according to the quality among different subsets. Thus, the differences between different subsets cannot be adequately considered. Therefore, a nonuniform splitting mechanism is introduced to give more weight to some subsets and less weight to others. This splitting mechanism, which is based on a priori information, namely the inherent characteristics of the data’s own structure and the initial evidence distribution, can handle uncertainties and conflicting information more flesxibly. The mechanism is adjustable to assign different split weights to different subsets through the diffusion coefficient. Second, conflicts arise from different evidence sources due to uncertainty or data distribution differences. To avoid the occurrence of the conflict phenomenon in the process of fusing different BBAs, high-order dynamic maximum mean difference (HODMMD) is proposed, which maps the data into the Hilbert space for computation and is more responsive to the differences in the real distributions of complex data. A specific way to calculate the difference before fusing different BBAs is used to reduce the conflict between different information. Third, in practical applications, the imbalance problem inherent in the data leads to insufficient attention of the model to key information. Therefore, an effective TTS is needed to assign higher weights to important features and increase attention, thus improving the overall performance of the task.

![](images/f246064674821f87de05c58cc4d286f2b2a1d27a865a4ca745251da2beaa9e1e.jpg)  
Figure 1: Overview of our targeted training strategy (TTS).

Given a set of data $I$ , after feature extraction, different BBAs ${ \widehat { m _ { 1 } } } , { \widehat { m _ { 2 } } } , \cdots , { \widehat { m _ { n } } }$ are obtained via adaptive diffusion probability transformation (ADPT) (Tadpt):

$$
{ \widehat { m _ { 1 } } } , { \widehat { m _ { 2 } } } , \cdot \cdot \cdot , { \widehat { m _ { n } } } = \mathrm { T a d p t } ( I )
$$

After that, the reliability of the different BBAs is calculated in the probabilistic reliability assessment (PRA) (Tpra) stage:

$$
\begin{array} { r } { \dot { \phi } _ { i } = \mathrm { T p r a } ( \widehat { m _ { i } } , \widehat { m _ { j } } ) \quad ( 1 \leq i , j \leq n ) } \end{array}
$$

These reliabilities are utilized as discount factors to perform collaborative decision optimization (CDO) (Tcdo) operations on the BBAs, which are fused to obtain the final decision result:

$$
\widehat { m } = \mathrm { T c d o } ( \dot { \phi } _ { 1 } , \dot { \phi } _ { 2 } , \cdot \cdot \cdot , \dot { \phi } _ { i } , \cdot \cdot \cdot \dot { \phi _ { n } } ; \widehat { m _ { 1 } } , \widehat { m _ { 2 } } , \cdot \cdot \cdot , \widehat { m _ { i } } , \cdot \cdot \cdot , \widehat { m _ { n } } )
$$

where $\dot { \phi _ { 1 } } , \dot { \phi _ { 2 } } , \cdot \cdot \cdot , \dot { \phi _ { i } } , \cdot \cdot \cdot \dot { \phi _ { n } }$ are discount factors. The final decision result is obtained after fusion.

# 3.2 Adaptive diffusion probability transformation

On the basis of the definition of DSE theory, the proposed ADPT model is as follows:

$$
\dot { m } _ { g } ^ { \tau } \left( A _ { i } \right) = \sum _ { A _ { i } \subseteq A _ { j } } D \left( A _ { i } , A _ { j } \right) \frac { \tau ^ { \left| A _ { j } \right| - \left| A _ { i } \right| } } { ( \tau + 1 ) ^ { \left| A _ { j } \right| } - \tau ^ { \left| A _ { j } \right| } } \dot { m } _ { g } ^ { \tau - 1 } \left( A _ { j } \right)
$$

where $A _ { i } , A _ { j } \in 2 ^ { \Omega } \backslash \{ \emptyset \}$ , $\tau$ is the number of iterative splits. $\dot { m } _ { g } ^ { \tau }$ is $\tau$ order of $\dot { m } _ { g }$ , and $\dot { m } _ { g } ^ { 0 }$ is the initial basic belief assignment (BBA). $\begin{array} { r } { D \left( A _ { i } , A _ { j } \right) = \left( \frac { | A _ { i } | } { | A _ { j } | } \right) ^ { \frac { 1 } { \tau } } } \end{array}$ is a diffusion function used to control the quality of the distribution from subset $A _ { i }$ to $A _ { j }$ , which regulates the process in which the mass function is transferred from a fuzzy hypothesis $A _ { j }$ to a more specific hypothesis $A _ { i }$ , effectively quantifying and integrating prior information. When $\tau$ tends to $\infty$ , the result of $D \left( A _ { i } , A _ { j } \right)$ tends to 1, and Equation (4) degenerates into a uniform distribution [25], which is no longer affected by the importance of different regions. $| \cdot |$ is the number of elements contained, $\Omega = \{ \bar { \theta } _ { 1 } , \theta _ { 2 } , \theta _ { 3 } , \ldots , \bar { \theta } _ { N } \}$ is the frame of discernment, and $\dot { 2 } ^ { \Omega ^ { \smash { \prime } } } = \{ \emptyset , \{ \theta _ { 1 } \} , \{ \theta _ { 2 } \} , \dots , \{ \theta _ { N } \} , \{ \theta _ { 1 } \cup \theta _ { 2 } \} , \dots , \Omega \}$ is the power set. After normalization processing,

$$
\widehat { m } _ { g } ^ { \tau } \left( A _ { i } \right) = \sum _ { A _ { i } \in 2 ^ { \Omega } } \frac { \dot { m } _ { g } ^ { \tau } \left( A _ { i } \right) } { \sum _ { A _ { i } \in 2 ^ { \Omega } } \dot { m } _ { g } ^ { \tau } \left( A _ { i } \right) }
$$

# 3.3 Probabilistic reliability assessment and its properties

When different quality functions are obtained, if they are simply combined according to the DC rule [48], the integration between different BBAs may be hindered because of conflicting information. For this reason, the idea of discounting techniques [46] is introduced. Defined HODMMD:

$$
\mathrm { H O D M M D } ^ { \tau } \left( \widehat { m } _ { 1 } , \widehat { m } _ { 2 } \right) = \left. \sum _ { i = 1 } ^ { N } \left( \widehat { m } _ { g _ { 1 } } ^ { \tau } \left( A _ { i } \right) - \widehat { m } _ { g _ { 2 } } ^ { \tau } \left( A _ { i } \right) \right) \right. _ { \mathcal { H } }
$$

where $\mathcal { H }$ is the regenerated kernel Hilbert space and the kernel function is computed via a Gaussian kernel function. The properties of the HODMMD are as follows.

Property 1. When $\tau  \infty$ , the HODMMD is equivalent to measuring the difference between the pignistic probability transformations $\mathbf { B e t } P$ with $\widehat { m } _ { 1 }$ and $\widehat { m } _ { 2 }$ of the maximum mean difference.

$$
\operatorname* { l i m } _ { \tau \to \infty } \mathrm { H O D M M D } ^ { \tau } ( \widehat { m } _ { 1 } , \widehat { m } _ { 2 } ) = \left. \sum _ { i = 1 } ^ { N } ( \mathrm { B e t } P _ { 1 } ( \theta _ { i } ) - \mathrm { B e t } P _ { 2 } ( \theta _ { i } ) ) \right. _ { \mathcal { H } }
$$

Property 2. When $\widehat { m } _ { 1 }$ and $\widehat { m } _ { 2 }$ degenerate into probability distributions, that is, $U = ( u _ { 1 } , u _ { 2 } , \dotsc , u _ { N } )$ and $V = ( v _ { 1 } , v _ { 2 } , \ldots , v _ { N } )$ b, the proposed HODMMD degenerates into a maximum mean difference.

$$
\mathrm { H O D M M D } ^ { \tau } \left( \widehat { m } _ { 1 } , \widehat { m } _ { 2 } \right) = \mathbf { M M D } ( \widehat { m } _ { 1 } , \widehat { m } _ { 2 } )
$$

Property 3. HODMMDτ $( \widehat { m } _ { 1 } , \widehat { m } _ { 2 } )$ and $\mathrm { H O D M M D ^ { \tau } } \left( \widehat { m } _ { 2 } , \widehat { m } _ { 1 } \right)$ are equivalent.

$$
\mathrm { H O D M M D } ^ { \tau } \left( \widehat { m } _ { 1 } , \widehat { m } _ { 2 } \right) = \mathrm { H O D M M D } ^ { \tau } \left( \widehat { m } _ { 2 } , \widehat { m } _ { 1 } \right)
$$

Property 4. When $\widehat { m } _ { 1 } = \widehat { m } _ { 2 }$ , the value of HODMMD is always equal to 0.

$$
\mathrm { H O D M M D } ^ { \tau } \left( \widehat { m } _ { 1 } , \widehat { m } _ { 2 } \right) = 0
$$

Proofs of these properties can be found in the technical appendix.

# 3.4 Collaborative decision optimization

When ADPT is used to obtain multiple BBAs, the reliability of different BBAs needs to be calculated to measure the impact of different sources of evidence. Let $\phi = [ \phi _ { 1 } , \phi _ { 2 } , . . . , \phi _ { K } ]$ be the reliability of

Input: Training data $X _ { t r a i n i n g }$ and testing set $X _ { t e s t i n g }$ .   
Output: Category probabilistic decision results   
1 for $i = 1$ to $K$ do   
2 Generate values on the basis of the data attribute characteristics of Xtraining   
3 end   
4 Reliability of different classifiers obtained via decision optimization scheme Eq. (11)   
5 Calculate the discount factor via Eq. (12) and normalize it   
6 for $i = 1$ to $K$ do   
7 Obtain the results of $K$ classifiers   
8 Discounting the different classification results via Eq. (13)   
9 Fuse different BBAs via Eq. (14)   
10 Test the $k$ th basic classifiers   
11 end   
12 Use the decision results for subsequent tasks

different query patterns or BBAs that satisfy $\phi _ { k } \in [ 0 , 1 ]$ and $\begin{array} { r } { \sum _ { 1 } ^ { K } \phi _ { k } = 1 } \end{array}$ . To measure the reliability of the different BBAs, the HODMMD is used for the calculation:

$$
\boldsymbol { \phi } = \arg \operatorname* { m i n } _ { \boldsymbol { \phi } } \left( \sum _ { l = 1 } ^ { L } \mathrm { H O D M M D } ^ { \tau } \left( \boldsymbol { G } ^ { l } , \sum _ { k = 1 } ^ { K } \phi _ { k } \widehat { m } _ { k } ^ { l } \right) \right) \quad \mathrm { ~ s . t . ~ } \sum _ { k = 1 } ^ { K } \phi _ { k } = 1
$$

where $l$ is the index of the different query patterns. $G _ { l } ~ = ~ [ G _ { l } ( 1 ) , G _ { l } ( 2 ) , . . . , G _ { l } ( K ) ]$ is the ground truth. $m _ { k } ^ { l }$ is the possibility of the query pattern belonging to the class $\theta _ { i }$ . $\widehat { m } _ { k } ^ { l } \ =$ $[ \widehat { m } _ { k } ^ { l } ( 1 ) , \widehat { m } _ { k } ^ { l } ( 2 ) , \ldots , \widehat { m } _ { k } ^ { l } ( \Omega ) ]$ , which also satisfies $m _ { k } ^ { l } \ \in \ [ 0 , 1 ]$ and $\begin{array} { r } { \sum _ { k = 1 } ^ { 2 ^ { N } - 1 } m _ { k } ^ { l } = 1 } \end{array}$ b. The reliab  b  b    bility vector that minimizes the BBA error is calculated via sequential least squares programming (SLSQP). Therefore, the discount factor for the $k$ th BBA is defined as:

$$
\dot { \phi _ { k } } = \phi _ { k } / \operatorname* { m a x } \{ \phi _ { 1 } , \phi _ { 2 } , \dots , \phi _ { K } \}
$$

According to the idea of discounting techniques [46], the discounted BBA is as follows:

$$
\left\{ \begin{array} { l l } { \overline { { m } } _ { k } ( X ) = \dot { \phi _ { k } } \widehat { m } _ { k } ( X ) , \quad \forall X \subset \Omega } \\ { \overline { { m } } _ { k } ( \Omega ) = \dot { \phi _ { k } } \widehat { m } _ { r } ( \Omega ) + 1 - \dot { \phi _ { k } } } \end{array} \right.
$$

Fusing of different BBAs according to the DC rule:

$$
\mathbf { m } = { \overline { { m } } } _ { 1 } \oplus { \overline { { m } } } _ { 2 } \oplus \cdot \cdot \cdot \oplus { \overline { { m } } } _ { R }
$$

The probabilities of different patterns obtained after fusion are prepared for subsequent classification and LLIE tasks. In LLIE tasks, the image is divided into different image blocks and then input into the proposed decision framework $\mathrm { T _ { r a n s } }$ to obtain the degradation degree representation of different features for each image block. The lower the quality is, the greater the weight assigned to the region. Given low-light image $I _ { l o w }$ and normal light image $I _ { n o r m a l }$ ,

$$
I _ { p r o } = \mathrm { T } _ { \mathrm { r a n s } } ( I _ { l o w } , I _ { n o r m a l } )
$$

where $I _ { p r o }$ represents the representation of the degree of degradation in different regions of the image. Next, the LLIE task can be formalized as:

$$
a r g \operatorname* { m i n } _ { \xi } L o s s ( T _ { n e t _ { \xi } } ( I _ { p r o } \cdot I _ { l o w } ) , I _ { n o r m a l } )
$$

where Loss is the loss function of the original network and where $T _ { n e t _ { \xi } }$ is the network with parameter $\xi , \cdot$ represents the dot product. During this process, the network focuses more intensely on regions of the image that have undergone greater degradation, effectively integrating an understanding of the image content into the learning process. The above process of our method leads to Algorithm 1, which contains three modules: the ADPT, PRA, and CDO of classifiers. These three modules are co-optimized to work together. In this process, initial values are first generated on the basis of the features of the training data. Next, adaptive targeted iterations are performed via ADPT to achieve the generation of BBAs under different classifiers. After that, the reliability of each classifier is calculated as a discount factor using HODMMD. Finally, fusion is performed with the help of a discount factor to obtain the final decision.

# A.1.2 Probability transformation methods

Definition 5. Pignistic probability transformation

Let $\Omega = \{ \theta _ { 1 } , \theta _ { 2 } , \theta _ { 3 } , \dots , \theta _ { N } \}$ denote the discriminant framework. Given a corresponding BBA defined on $\Omega$ , denoted $m ( \cdot )$ , the pignistic probabilistic transformation of an element $\theta _ { i } \in \Omega$ , denoted $P _ { p p t }$ , is defined as follows:

$$
P _ { p p t } \left( \theta _ { i } \right) = \sum _ { \theta _ { i } \in A \mid A \in 2 ^ { \Omega } } \frac { m ( A ) } { \mid A \mid }
$$

where $A$ belongs to $2 ^ { \Omega }$ , $A \neq \emptyset$ . $| A |$ is the cardinality of $A$ .

Definition 6. Plausibility transformation method

Let $\Omega = \{ \theta _ { 1 } , \theta _ { 2 } , \theta _ { 3 } , \dots , \theta _ { N } \}$ denote the discriminant framework. Given a corresponding BBA defined on $\Omega$ , denoted $m ( \cdot )$ , the plausibility transformation of an element $\theta _ { i } \in \Omega$ , denoted $P _ { p t }$ , is defined as follows:

$$
P _ { p t } \left( \theta _ { i } \right) = \frac { M \left( \theta _ { i } \right) } { \sum _ { i = 1 } ^ { N } M \left( \theta _ { i } \right) }
$$

where $M ( \cdot )$ is the plausibility function:

$$
M ( A _ { i } ) = \sum _ { \substack { A _ { i } \cap A _ { j } \mathcal { C } \varnothing | A _ { i } , A _ { j } \subseteq 2 ^ { \Omega } } } m ( A _ { j } ) .
$$

# A.2 More Proof Details for Properties

When different quality functions are obtained, if they are simply combined according to Dempster’s rule [48], the integration between different BBAs may be hindered because of conflicting information. For this reason, the idea of discounting techniques [46] is introduced. The high-order dynamic maximum mean difference (HODMMD) is defined as follows:

$$
\mathrm { H O D M M D } ^ { \tau } \left( \widehat { m } _ { 1 } , \widehat { m } _ { 2 } \right) = \left. \sum _ { i = 1 } ^ { N } \left( \widehat { m } _ { g _ { 1 } } ^ { \tau } \left( A _ { i } \right) - \widehat { m } _ { g _ { 2 } } ^ { \tau } \left( A _ { i } \right) \right) \right. _ { \mathcal { H } }
$$

where $\mathcal { H }$ is the regenerated kernel Hilbert space and the kernel function is computed via a Gaussian kernel function, $\mathbf { \bar { A } } _ { i } \in 2 ^ { \Omega } \backslash \{ \varnothing \}$ , and $\tau$ is the number of iterative splits. $\widehat { \operatorname* { m } } _ { g } ^ { \tau }$ is $\tau$ order of $\widehat { \ b { m } } _ { g }$ . The b bHODMMD has a variety of properties. The properties of the HODMMD and the corresponding proofs are as follows.

Property 1. When $\tau  \infty$ , the HODMMD is equivalent to measuring the difference between the pignistic probability transformations with $\widehat { m } _ { 1 }$ and $\widehat { m } _ { 2 }$ of the maximum mean difference.

$$
\operatorname* { l i m } _ { \tau \to \infty } \mathrm { H O D M M D } ^ { \tau } ( \widehat { m } _ { 1 } , \widehat { m } _ { 2 } ) = \left. \sum _ { i = 1 } ^ { N } ( \mathrm { B e t } P _ { 1 } ( \theta _ { i } ) - \mathrm { B e t } P _ { 2 } ( \theta _ { i } ) ) \right. _ { \mathcal { H } }
$$

Proof. We denote by $\mathbf { B e t } P _ { t }$ the pignistic probability transformations of $\widehat { m } _ { 1 }$ and $\widehat { m } _ { 2 }$ , $t = 1 , 2$ . That is,

$$
\operatorname { B e t } P _ { t } ( \theta _ { i } ) = \sum _ { \theta _ { i } \in A \mid A \in 2 ^ { \Omega } } { \frac { { \widehat { m } } _ { t } ( A ) } { | A | } }
$$

If $A _ { i } = \theta _ { i }$ , then the cardinality of $A _ { i }$ is 1. Thus, when $\tau  \infty$ and $| A _ { i } | = 1$ ,

$$
\operatorname* { l i m } _ { \tau  \infty } \widehat { m } _ { g _ { t } } ^ { \tau } ( A _ { i } ) = \operatorname* { l i m } _ { \tau  \infty } \frac { \sum _ { A _ { i } \subseteq A _ { j } } ( \frac { | A _ { i } | } { | A _ { j } | } ) ^ { \frac { 1 } { \tau } } \frac { \tau ^ { | A _ { j } | - | A _ { i } | } } { ( \tau + 1 ) ^ { | A _ { j } | } - \tau ^ { | A _ { j } | } } \widehat { m } _ { t } ( A _ { j } ) } { \sum _ { A _ { c } \subseteq 2 ^ { \Omega } } \sum _ { A _ { c } \subseteq A _ { j } } ( \frac { | A _ { c } | } { | A _ { j } | } ) ^ { \frac { 1 } { \tau } } \frac { \tau ^ { | A _ { j } | - | A _ { c } | } } { ( \tau + 1 ) ^ { | A _ { j } | } - \tau ^ { | A _ { j } | } } \widehat { m } _ { t } ( A _ { j } ) }
$$

Let

$$
{ \widehat { m } } _ { g } ^ { \tau } \left( A _ { i } \right) = \sum _ { A _ { i } \subseteq A _ { j } } \left( { \frac { \left| A _ { i } \right| } { \left| A _ { j } \right| } } \right) ^ { \frac { 1 } { \tau } } { \frac { \tau ^ { \left| A _ { j } \right| - \left| A _ { i } \right| } } { ( \tau + 1 ) ^ { \left| A _ { j } \right| } - \tau ^ { \left| A _ { j } \right| } } } { \widehat { m } } _ { g } ^ { \tau - 1 } \left( A _ { j } \right)
$$

$$
\begin{array} { r l r } & { } & { \underset { \tau  \infty } { \operatorname* { l i m } } \widehat { m } _ { g _ { t } } ^ { \tau } ( A _ { i } ) = \underset { \tau  \infty } { \operatorname* { l i m } } \underset { A _ { i } \subseteq A _ { j } } { \sum } ( \frac {  A _ { i }  } {  A _ { j }  } ) ^ { \frac { 1 } { \tau } } \frac { \tau ^ {  A _ { j }  -  A _ { i }  } } { ( \tau + 1 ) ^ {  A _ { j }  } - \tau ^ {  A _ { j }  } } \widehat { m } _ { t } ( A _ { j } ) } \\ & { } & { = \underset { \tau  \infty } { \operatorname* { l i m } } \underset { A _ { i } \subseteq A _ { j } } { \sum } ( \frac { 1 } {  A _ { j }  } ) ^ { \frac { 1 } { \tau } } \frac { \tau ^ {  A _ { j }  - 1 } } { ( \tau + 1 ) ^ {  A _ { j }  } - \tau ^ {  A _ { j }  } } \widehat { m } _ { t } ( A _ { j } ) } \end{array}
$$

where $A _ { i }$ is a subset of $A _ { j }$ . When $| A _ { i } | = 1$ , there must be $| A _ { j } | \geq 1$ ; hence, $| A _ { j } | - 1 \geq 0$ and $\tau ^ { | A _ { j } | - 1 } > 0$ . The numerator and denominator are equally divisible by $\tau ^ { | A _ { j } | - 1 }$

$$
\operatorname* { l i m } _ { \tau  \infty } \widehat { m } _ { g _ { t } } ^ { \tau } ( A _ { i } ) = \operatorname* { l i m } _ { \tau  \infty } \sum _ { A _ { i } \subseteq A _ { j } } ( \frac { 1 } { \vert A _ { j } \vert } ) ^ { \frac { 1 } { \tau } } \frac { 1 } { \tau ( \frac { 1 } { \tau } + 1 ) ^ {  A _ { j }  } - \tau } \widehat { m } _ { t } ( A _ { j } )
$$

Let $\begin{array} { r } { \rho = \frac { 1 } { \tau } } \end{array}$ , when $\tau  \infty$ , have $\textstyle { \frac { 1 } { \tau } } \to 0$ , which is $\rho \to 0$ . A Taylor expansion of $( \rho + 1 ) ^ { | A _ { j } | }$ has

$$
( \rho + 1 ) ^ { | A _ { j } | } = 1 + | A _ { j } | \rho + o ( \rho )
$$

where $o ( \rho )$ is the infinitesimal of $\rho$ , have

$$
\begin{array} { l } { { \displaystyle \operatorname* { l i m } _ { \rho \to 0 } \widehat m _ { g _ { t } } ^ { \rho } \left( A _ { i } \right) = \operatorname* { l i m } _ { \rho \to 0 } \sum _ { A _ { i } \subseteq A _ { j } } \left( \frac 1 { \vert A _ { j } \vert } \right) ^ { \rho } \frac { \tau ^ { \vert A _ { j } \vert - 1 } } { ( \tau + 1 ) ^ { \vert A _ { j } \vert } - \tau ^ { \vert A _ { j } \vert } } \widehat m _ { t } \left( A _ { j } \right) } } \\ { { \displaystyle \quad \quad = \operatorname* { l i m } _ { \rho \to 0 } \sum _ { A _ { i } \subseteq A _ { j } } \left( \frac 1 { \vert A _ { j } \vert } \right) ^ { \rho } \frac 1 { \frac 1 \rho ( 1 + \vert A _ { j } \vert ^ { \rho } + o ( \rho ) ) - \frac 1 \rho } \widehat m _ { t } \left( A _ { j } \right) } } \\ { { \displaystyle \quad \quad = \sum _ { A _ { i } \subseteq A _ { j } } \frac { \widehat m _ { t } ( A _ { j } ) } { \vert A _ { j } \vert } } } \end{array}
$$

Therefore, when $\tau  \infty$

$$
\begin{array} { l } { \displaystyle \underset { \tau  \infty } { \mathrm { l i m } } \widehat { m } _ { g _ { t } } ^ { \tau } ( A _ { i } ) = \frac { \sum _ { A _ { i } \in \mathcal { A } _ { j } } \frac { \widehat { m } _ { i } ( A _ { j } ) } { | A _ { i } | } } { \sum _ { A _ { k } \in \mathbb { Z } ^ { 0 } } \sum _ { A _ { i } \in \mathcal { A } _ { j } } \frac { \widehat { m } _ { i } ( A _ { j } ) } { | A _ { j } | } } } \\ { = \displaystyle \sum _ { A _ { i } \in A _ { j } } \frac { \widehat { m } _ { i } ( A _ { j } ) } { | A _ { j } | } } \\ { = \sum _ { \theta _ { i } \in A \mid A \in \mathbb { Z } ^ { 0 } } \frac { \widehat { m } _ { i } ( A ) } { | A | } } \\ { = \frac { \displaystyle \sum _ { \theta _ { i } \in A \mid A \in \mathbb { Z } ^ { 0 } } \frac { \widehat { m } _ { i } ( A ) } { | A | } } { \displaystyle \mathrm { e x t e r } f _ { i } ( A _ { i } ) } } \\ { = \mathrm { B e t } P _ { i } ( A _ { i } ) } \\ { = \mathrm { B e t } P _ { i } ( \theta _ { i } ) } \end{array}
$$

Thus,

$$
\operatorname* { l i m } _ { \tau \to \infty } \mathrm { H O D M M D } ^ { \tau } ( \widehat { m } _ { 1 } , \widehat { m } _ { 2 } ) = \left. \sum _ { i = 1 } ^ { N } ( \mathrm { B e t } P _ { 1 } ( \theta _ { i } ) - \mathrm { B e t } P _ { 2 } ( \theta _ { i } ) ) \right. _ { \mathcal { H } }
$$

Property 2. When $\widehat { m } _ { 1 }$ and $\widehat { m } _ { 2 }$ degenerate into probability distributions, that is, $U = ( u _ { 1 } , u _ { 2 } , \dotsc , u _ { N } )$ and $V = ( v _ { 1 } , v _ { 2 } , \ldots , v _ { N } )$ b, the proposed HODMMD degenerates into a maximum mean difference.

$$
\mathrm { H O D M M D } ^ { \tau } \left( \widehat { m } _ { 1 } , \widehat { m } _ { 2 } \right) = \mathbf { M M D } ( \widehat { m } _ { 1 } , \widehat { m } _ { 2 } )
$$

Proof. When $\widehat { m } _ { 1 }$ and $\widehat { m } _ { 2 }$ are probability distribution,

$$
\begin{array} { r l } { \forall A _ { i } \in 2 ^ { \Omega } } & { { } { \widehat { m } } _ { 1 } ( A _ { i } ) = u _ { i } , \ { \widehat { m } } _ { 2 } ( A _ { i } ) = v _ { i } } \end{array}
$$

and it satisfies $\sum _ { i = 1 } ^ { N } \widehat { m } _ { 1 } ( A _ { i } ) = 1 , \sum _ { i = 1 } ^ { N } \widehat { m } _ { 2 } ( A _ { i } ) = 1 .$

$$
\widehat { m } _ { g _ { t } } ^ { \tau } ( A _ { i } ) = \operatorname* { l i m } _ { \tau  \infty } \frac { \sum _ { A _ { i } \subseteq A _ { j } } ( \frac { | A _ { i } | } { | A _ { j } | } ) ^ { \frac { 1 } { \tau } } \frac { \tau ^ { | A _ { j } | - | A _ { i } | } } { ( \tau + 1 ) ^ { | A _ { j } | } - \tau ^ { | A _ { j } | } } \widehat { m } _ { t } ( A _ { j } ) } { \sum _ { A _ { c } \subseteq 2 ^ { \Omega } } \sum _ { A _ { c } \subseteq A _ { j } } ( \frac { | A _ { c } | } { | A _ { j } | } ) ^ { \frac { 1 } { \tau } } \frac { \tau ^ { | A _ { j } | - | A _ { c } | } } { ( \tau + 1 ) ^ { | A _ { j } | } - \tau ^ { | A _ { j } | } } \widehat { m } _ { t } ( A _ { j } ) }
$$

therefore,

$$
\begin{array} { r l } { \displaystyle \mathrm { H O D M M D } ^ { \tau } \left( \widehat { m } _ { 1 } , \widehat { m } _ { 2 } \right) = \left\| \displaystyle \sum _ { i = 1 } ^ { N } \left( \widehat { m } _ { g _ { 1 } } ^ { \tau } \left( A _ { i } \right) - \widehat { m } _ { g _ { 2 } } ^ { \tau } \left( A _ { i } \right) \right) \right\| _ { \displaystyle \mathcal { H } } } & { } \\ { = \displaystyle \left\| \displaystyle \sum _ { i = 1 } ^ { N } \left( \widehat { m } _ { 1 } \left( A _ { i } \right) - \widehat { m } _ { 2 } \left( A _ { i } \right) \right) \right\| _ { \displaystyle \mathcal { H } } } & { } \\ { = \displaystyle \left\| \displaystyle \sum _ { i = 1 } ^ { N } \left( u _ { i } - v _ { i } \right) \right\| _ { \displaystyle \mathcal { H } } } & { } \\ { = \mathrm { M M D } \left( U , V \right) } \end{array}
$$

Property 3. HODMMD $^ \tau _ { \mathrm { \Omega } } ( \widehat { m } _ { 1 } , \widehat { m } _ { 2 } )$ and HODMMD $\widehat { \mathbf { \Omega } } ( \widehat { m } _ { 2 } , \widehat { m } _ { 1 } )$ are equivalent.

$$
\mathrm { H O D M M D } ^ { \tau } \left( \widehat { m } _ { 1 } , \widehat { m } _ { 2 } \right) = \mathrm { H O D M M D } ^ { \tau } \left( \widehat { m } _ { 2 } , \widehat { m } _ { 1 } \right)
$$

Proof.

$$
\begin{array} { r l } { \mathbf { H O D M M D } ^ { \tau } \left( \widehat { m } _ { 1 } , \widehat { m } _ { 2 } \right) = \Bigg \Vert \displaystyle \sum _ { i = 1 } ^ { N } \left( \widehat { m } _ { g _ { 1 } } ^ { \tau } \left( A _ { i } \right) - \widehat { m } _ { g _ { 2 } } ^ { \tau } \left( A _ { i } \right) \right) \Bigg \Vert _ { \displaystyle \mathcal { H } } } & { } \\ { = \Bigg \Vert \displaystyle \sum _ { i = 1 } ^ { N } \left( \widehat { m } _ { 1 } \left( A _ { i } \right) - \widehat { m } _ { 2 } \left( A _ { i } \right) \right) \Bigg \Vert _ { \displaystyle \mathcal { H } } } & { } \end{array}
$$

$$
\begin{array} { r l r } & { } & { \mathrm { H O D M M D } ^ { \tau } \left( \widehat { m } _ { 2 } , \widehat { m } _ { 1 } \right) = \left. \displaystyle \sum _ { i = 1 } ^ { N } \left( \widehat { m } _ { g _ { 2 } } ^ { \tau } \left( A _ { i } \right) - \widehat { m } _ { g _ { 1 } } ^ { \tau } \left( A _ { i } \right) \right) \right. _ { \mathcal { H } } } \\ & { } & { = \left. \displaystyle \sum _ { i = 1 } ^ { N } \left( \widehat { m } _ { 2 } \left( A _ { i } \right) - \widehat { m } _ { 1 } \left( A _ { i } \right) \right) \right. _ { \mathcal { H } } } \end{array}
$$

Thus,

$$
\mathrm { H O D M M D } ^ { \tau } \left( \widehat { m } _ { 1 } , \widehat { m } _ { 2 } \right) = \mathrm { H O D M M D } ^ { \tau } \left( \widehat { m } _ { 2 } , \widehat { m } _ { 1 } \right)
$$

Property 4. When $\widehat { m } _ { 1 } = \widehat { m } _ { 2 }$ , the value of HODMMD is always equal to 0.

$$
\mathrm { H O D M M D } ^ { \tau } \left( \widehat { m } _ { 1 } , \widehat { m } _ { 2 } \right) = 0
$$

Proof. When $\widehat { m } _ { 1 } = \widehat { m } _ { 2 }$

$$
\begin{array} { r l } { \mathrm { H O D M M D } ^ { \boldsymbol { \tau } } \left( \widehat { m } _ { 1 } , \widehat { m } _ { 2 } \right) } & { = \displaystyle \left. \sum _ { i = 1 } ^ { N } \left( \widehat { m } _ { g _ { 2 } } ^ { \boldsymbol { \tau } } \left( A _ { i } \right) - \widehat { m } _ { g _ { 1 } } ^ { \boldsymbol { \tau } } \left( A _ { i } \right) \right) \right. _ { \mathcal { H } } } \\ & { = \displaystyle \left. \sum _ { i = 1 } ^ { N } \left( \widehat { m } _ { 2 } \left( A _ { i } \right) - \widehat { m } _ { 1 } \left( A _ { i } \right) \right) \right. _ { \mathcal { H } } } \\ & { = \displaystyle \left. \sum _ { i = 1 } ^ { N } \left( \widehat { m } _ { 1 } \left( A _ { i } \right) - \widehat { m } _ { 1 } \left( A _ { i } \right) \right) \right. _ { \mathcal { H } } } \\ & { = 0 } \end{array}
$$

# A.3 Broader Impacts

This paper proposes a dynamic learning strategy based on nonuniform splitting mechanism and Hilbert space mapping to promote real-world applications. We apply the proposed method in pattern classification, image classification, and low-light image enhancement encountered in real life, which encourages research on their synergistic combination in real life. In addition, we are the first to introduce DSE theory to low-light image enhancement and achieve effective performance enhancement for low-light image enhancement tasks. This provides a new idea for the low-light image enhancement task. As far as this paper is concerned, we believe that the proposed method does not have any significant negative impact.

# A.5 Discussion of Our Method with Machine Learning Methods and Deep Learning Methods

Although different methods are currently available to address decision-making problems, our method has the following advantages over machine learning methods and deep learning methods.

Table 9: Quantitative comparison of SID and SMID datasets.   
![](images/4ccf07156e2f04615384f84e28daf78ff78b99535c9fb8cd554ba4bfdb88e016.jpg)

First, our approach has a better ability to handle uncertainty. Machine learning and deep learning usually produce only a single probability estimate and make predictions under the assumption of mapping relationships. This approach does not model uncertainty well in the face of conflicting or uncertain information. However, our method directly models uncertainty through BBA, which allows assigning confidence to composite propositions. Moreover, it can be dynamically adjusted according to the level of importance between different pieces of information, capturing the nonspecificity of the information and quantifying the discrepancies between pieces of evidence in a more flexible way.

Second, our method can fuse information from multiple sources in a more rational way. Machine learning and deep learning approaches tend to use network layers for feature learning and prediction and lack interpretability for information fusion decisions. However, our method can understand the reasons behind the decisions well. For example, the proposed method maps data into Hilbert space for computation, which is more responsive to the differences in the true distributions of complex data, reduces conflicts between different types of information, and is highly interpretable.

Third, our approach remains applicable in the presence of limited data. The training process of deep learning suffers from overfitting on small or unrepresentative data and relies on training complex models. However, our method’s splitting mechanism, which is based on a priori information, can be more flexible in dealing with uncertainty and conflicting information and can work effectively with limited data.

We propose a dynamic learning strategy based on nonuniform splitting mechanism and Hilbert space mapping enhances the interpretability of the decision. This will promote the application of deep learning technology in a wider range of fields. In addition to classification and low-light image enhancement, our ideas can be applied in all uncertainty tasks, for example, image segmentation (uncertainty of the object boundary) and automatic driving (uncertainty in the fusion of multisensor information). Owing to time constraints, this work requires a large amount of computing resources and time. We will continue to explore the performance of this method in other fields.