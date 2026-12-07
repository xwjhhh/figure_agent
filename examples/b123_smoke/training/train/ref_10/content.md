# 3 A Local Data Attribution Framework for Online RL

Online RL presents unique challenges for data attribution, due to the way data interacts with model parameters during learning. To tackle this challenge, we introduce a local attribution framework tailored to local policy optimization inherent in online RL.

Challenges. The key feature of online RL is the circular dependency between data and model— earlier experiences drive policy updates, and updated policies produce new experiences to learn from. The dependency of data on model (red arrows in Fig. 2) is unique to online RL and cannot be addressed by existing attribution methods. Current data attribution methods include

retraining-based (e.g., Ghorbani and Zou [2019]) and gradient-based, with the latter further divided into static and dynamic [Hammoudeh and Lowd, 2024]. Retraining-based methods require training the model once for each of the records being evaluated, which is computationally expensive in any setting and particularly prohibitive in RL. Static methods implicitly assume model parameters are obtained from solving an empirical risk minimization problem over a fixed dataset, which is violated in the non-stationary, sequential data setting here. While dynamic methods (e.g., TracIn)

![](images/31d060ede5bf4e76acb00e9b059b05a1b9e68a19499b3731d56392b2726187fd.jpg)  
Figure 2: Twofold data influence: driving policy updates, shaping future data collection.

capture the temporal dependencies of training data influences on model parameters, they still fail to account for this key effect of data-model dependency. If we compute influence scores using the original formulas from standard supervised learning, they capture only the impact on parameter updates, ignoring the extra channel of influences through future data generation. As a result, the scores may deviate significantly from the true influence we seek to measure. Furthermore, quantifying influences through this channel is challenging because sampling is stochastic and non-differentiable.

# 3.1 A framework of local data attribution

Our local data attribution framework addresses the circular data-model dependency. Online RL involves a local policy optimization structure, i.e., round $k$ optimizes on a fixed buffer $B ^ { ( k ) }$ of onpolicy data. Thus, each round serves as a natural unit of analysis. Our framework operates at this level, examining how records in $B ^ { ( k ) }$ contributes to the updates from $\theta ^ { ( k ) }$ to $\theta ^ { ( k + 1 ) }$ . This circumvents the challenges in tracing influence through the complex, cascading, and non-differentiable dependencies across the training history. Below, we detail the three key components of our framework.

Entity of attribution. We consider attribution to individual training records in the rollout buffer, $z _ { i } = ( s _ { i } , a _ { i } , r _ { i } , \log \pi _ { i } , v _ { i } , \hat { A } _ { i } )$ , collected from the environment using the current policy $\theta ^ { ( k ) }$ . These records form the atomic unit used in PPO updates and provide a natural granularity for attribution.

Target functions. Training data influence is usually reflected through the impact on model behaviors.   
Here we focus on two core aspects of an RL agent: agent action and cumulative return.

Agent action: To identify records influencing the agent’s decision to take a specific action $a$ at state $s$ , we define a straightforward target function:

$$
f ^ { \mathrm { a c t i o n } } ( \theta ) : = \log \pi _ { \theta } ( a \mid s ) .
$$

Cumulative return: We aim to understand which experience records contribute positively or negatively to the agent’s ability to maximize cumulative return. Formally, the ideal quantity is the expected return $J ( \theta ) = \mathbb { E } _ { \tau \sim \pi _ { \theta } } [ R ( \tau ) ]$ , where $\begin{array} { r } { R ( \tau ) = \sum _ { t = 0 } ^ { T - 1 } r _ { t } } \end{array}$ and trajectories $\tau$ are sampled by executing $\pi _ { \theta }$ . However, using $J ( \theta )$ directly poses two fundamental challenges. First, unlike supervised learning with a fixed validation set, the data distribution in online RL is inherently policy-dependent. This intertwining of policy and evaluation means no fixed, universal validation set exists. Second, raw returns $R ( \tau )$ exhibit high variance, leading to noisy influence estimates.

To address these challenges, we introduce a stable surrogate objective based on a reference policy $\pi ^ { \mathrm { r e f } }$ and advantage estimates ${ \hat { A } } ^ { \mathrm { r e f } }$ :

$$
f ^ { \mathrm { r e t u r n } } ( \theta ) : = \mathbb { E } _ { \tau \sim \pi ^ { \mathrm { r e f } } , ( s , a ) \sim \tau } \left[ \log \pi _ { \theta } ( a \mid s ) \hat { A } ^ { \mathrm { r e f } } ( s , a ) \right] .
$$

This target function is structurally equivalent to the objective of REINFORCE with a baseline [Sutton and Barto, 2018, Section 13.4]. By sampling from $\bar { \pi } ^ { \mathrm { r e f } }$ , we obtain a fixed evaluation distribution; using advantage estimates significantly reduces variance compared to raw returns. Maximizing $f ^ { \mathrm { r e t u r n } } ( \theta )$ encourages increasing the probability of better-than-average actions and decreasing worsethan-average ones, capturing the essence of improving expected return while being tractable.

For attribution in round $k$ , we set the reference policy $\pi ^ { \mathrm { r e f } } = \pi _ { \theta ^ { ( k ) } }$ , i.e., the policy snapshot at the beginning of the round. This is a key design choice of our contextual framework, which enables us to ask: For the agent at its current stage of training, which experiences will be most helpful or harmful for the next update? Unlike a fixed, off-distribution reference that may provide misleading signals due to mismatch with the agent’s current state, our dynamic reference evolves with training, providing a stable and relevant basis for meaningful evaluation and attribution. Furthermore, since the training rollout buffer $B ^ { ( k ) }$ is collected under $\pi _ { \theta ^ { ( k ) } }$ , we can directly use it as the validation dataset. We provide further discussions on this design choice in Sec. 4.3 and Sec. 5.1.

We note that one key contribution in our framework is the design of tractable yet meaningful target functions, particularly $f ^ { \mathrm { r e t u r n } }$ , which can be reused in future work with alternative attribution methods.

Remark 1 (Use cases of the two target functions). The two target functions have different use cases. $f ^ { a c t i o n }$ is mainly for diagnosis: understanding why the agent takes a specific action at a specific state (Sec. 4.2). On the other hand, $f ^ { r e t u r n }$ assesses contribution to overall performance, which makes it suitable for both analysis (Sec. 5.2) and algorithmic policy improvement (Sec. 5).

Method of attribution. We adapt TracIn to our online RL setting. For record $z _ { i }$ in the rollout buffer $B ^ { ( k ) }$ , we compute its influence score by summing over the optimization steps $j$ within round $k$ :

$$
I _ { i } : = \sum _ { j : z _ { i } \in B _ { j } ^ { ( k ) } } \left. \nabla _ { \theta } f ( \theta _ { j } ^ { ( k ) } ) , \nabla _ { \theta } \mathcal { L } ^ { \mathrm { P P O } } ( \theta _ { j } ^ { ( k ) } , z _ { i } ) \right. , \quad \mathrm { w h e r e ~ } f \in \left\{ f ^ { \mathrm { a c t i o n } } , f ^ { \mathrm { r e u m } } \right\} .
$$

Here, $\nabla _ { \theta } f ( \theta _ { j } ^ { ( k ) } )$ is the gradient of the target function evaluated at $\theta _ { j } ^ { ( k ) }$ , and $\nabla _ { \theta } \mathcal { L } ^ { \mathrm { P P O } } ( \theta _ { j } ^ { ( k ) } , z _ { i } )$ is the per-sample gradient of the PPO training objective for record $z _ { i }$ . We also discuss two design choices in Sec. 5.1 which substantially reduce the computational and storage costs of the vanilla TracIn.

Finally, we clarify how to interpret the computed influence scores. Records with positive influence benefit behavior formation or learning, whereas those with negative influence harm it. We refer to records with the most positive influence as top records and those with the most negative influence as bottom records; these terms will be used throughout the remainder of the paper.

Remark 2 (Extension to other online RL algorithms). While we focus on PPO in our study, our framework readily extends to other online RL algorithms. For on-policy methods2 such as TRPO [Schulman et al., 2015] and A3C [Mnih et al., 2016], the adaptation only requires modifying the per-sample loss gradient. For offline methods like DQN [Mnih et al., 2013], we need to additionally change the target function to the Bellman error. In all cases, our attribution framework reveals whether training records help or hinder learning at the agent’s current state. A key distinction is that, on-policy methods allow direct validation with current data, whereas off-policy methods require sampling fresh rollouts.