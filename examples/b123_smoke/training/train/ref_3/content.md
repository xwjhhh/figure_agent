# 4 Proposed Solution

The proposed framework is illustrated in Figure 2. We first describe the technical interplay among components within the proposed framework, highlighting design motivations and synergistic interactions. Subsequently, we provide a theoretical analysis demonstrating that integrating structural priors into LLMs enhances performance in solving combinatorial optimization problems.

# 4.1 Methodology

❶ Combinatorial Structure Extraction. Combinatorial optimization problem is equivalently converted to a bipartite graph. Thus, the intrinsic structure of the combinatorial optimization problem can be easily captured by a graph neural network, as has been done in many previous work [16, 24, 14].

As shown in the leftmost part of Figure 2, we continue to use this technique to extract structure embedding of given CO problem, benefiting the following algorithm discovery process.

Specifically, a bipartite graph $G = ( C , E , V )$ is constructed for the CO problem instance $q$ , where $C$ corresponds to the constraints of $q ; V$ denotes the variables of $q$ ; and an edge $\boldsymbol { e } _ { i j } \in E$ between a constraint node $i$ and a variable node $j$ if they have a connection. A graph neural network $\theta _ { G }$ takes as input the bipartite graph to generate the structural embedding $h _ { q } \in \breve { \mathbb R } ^ { d }$ of the problem instance $q$ . We simply train $\theta _ { G }$ via a classification task, where a group of CO problems and their class label are given. The problems falling into the same class means that they originates from the same scenario/domain, such as traveling salesman problems [34], production planning [35], vehicle routing problem [36], etc. The data representation, training, implementation details are left to Appendix B.1. In this way, GNNs can capture structure priors of CO problem (such as symmetry, sparsity, and degeneracy), which are critical for solver decisions. The extracted embeddings transfers structural insights to downstream code generation task, facilitating generalization across problem classes.

$\pmb { \varrho }$ Structure-Aware Code Generation. In this step, we construct a composite generative model to achieve structure-aware algorithm discovery for CO problem. The composite model is essentially a concatenation of a GNN and an LLM. GNN is obtained via training method mentioned in Step $\bullet$ and frozen in the composite model, which provides the structure embedding of given CO problem to LLM. The LLM takes as input the natural language description of the problem and of the code generation task. Then the LLM generates candidate algorithm in the form of code snippet conditioned on the natural language description and structure embedding for a specific solver, as shown in the middle part of Figure 2. The code generation procedure can be formulated below:

$$
P ( w _ { 1 } , w _ { 2 } , . . . , w _ { T } ) = \prod _ { t = 1 } ^ { T } P _ { \theta _ { L } } ( w _ { t } | w _ { < t } ; \pmb { h } _ { q } , N L ) ,
$$

where $\{ w _ { i } | i = 1 , , , T \}$ is the code snippet predicted by the composite model; $h _ { q }$ is the structure embedding of given CO problem instance $q$ ; $N L$ is the natural language description of $q$ and of code generation task; $\theta _ { L }$ is the parameter of LLM.

As anticipated, the composite model exhibits suboptimal performance on code generation tasks for CO problems due to architectural incompatibilities that disrupt the native token prediction mechanism of the underlying LLM. To address this architectural mismatch, we implement a two-phase training protocol consisting of: (a) data curation through systematic problem sampling, and (b) parameter optimization via post-training. This phased approach enables effective adaptation of the composite architecture while preserving the structural integrity of the original CO problem representations.

(a) Data Curation. To facilitate the post-training phase, we aim to collect four key categories of data: 1) mathematical formulations of CO problems; 2) natural language specifications detailing problem requirements alongside corresponding code generation objectives for targeted CO solvers; 3) executable code implementations derived from these specifications; and 4) quantitative performance metrics evaluating solution quality and computational efficiency of the implemented code.

(b) Post-Training. In this phase, we only train the parameter $\theta _ { L }$ of the composite model, which means that structural embeddings remain consistent during post-training. We conduct Supervised Fine-Tuning (SFT) on $\theta _ { L }$ using the curated dataset, followed by Direct Preference Optimization (DPO) [37] initialized from the SFT checkpoint to derive the final composite model. All details, including prompt template, data curation and post-training, are presented in Appendix B.2.

$\otimes$ Evolutionary Code Refinement for Combinatorial Optimization Problem. Prior work [30, 20, 29] leverages LLMs’ code generation and algorithm design capabilities within Evolutionary Algorithms (EAs) to address combinatorial optimization problems through iterative feedback frameworks. The iterative nature of evolutionary algorithms introduces significant computational overhead as the primary limitation of prior approaches [30, 20, 29] for identifying optimal code snippets or algorithms to solve combinatorial optimization problems. Convergence typically requires numerous iterations, exacerbated by the prolonged execution times required for solver-based evaluation of generated code or algorithm candidates.

Our evolutionary code optimization framework for combinatorial optimization adopts the core principles of prior work[30, 20, 29], with the significant distinction lying in the composite model learned in Step $\otimes$ (see Figure 2 right panel). Our framework jointly processes both textual problem descriptions with algorithm discovery objectives and formal mathematical model of CO problems.

The composite model generates solver-specific, structure-aware code through standard EA operators (selection, crossover, mutation), producing higher-quality algorithm implementation within fewer iterations – a capability empirically validated in our experiments. By integrating this model into EA-based algorithm discovery frameworks, we achieve superior optimization performance while maintaining compatibility with existing evolutionary algorithm design paradigms, suggesting broader applicability across LLM-driven optimization methodologies.

# 4.2 Theoretical Analysis

In the following, we give the theoretical analysis why fusing the structure prior into the generative model helps algorithm discovery for solving CO problem on the basis of information theory [38] and multi-modal co-learning [39]. Specifically, we prove that a generative model with an additional prior will not lower the upper bound of its performance on the downstream task. Note that we leave all proofs into the Appendix A due to the space limitation.

Definition 1 (Upper Bound of Model Performance). The performance upper bound of generative model, denoted by $\operatorname { s u p } ( \mathcal { P } )$ , is utilized to measure the maximum expected performance of a generative model for a downstream task $p ( \mathbf { w } | \mathbf { c } )$ , where w is the generated content conditional on the different kinds of prior c. Formally, $\operatorname { s u p } ( \mathcal { P } )$ associated with kinds of prior $\mathcal { C }$ can be expressed as

$$
\operatorname* { s u p } ( \mathcal { P } _ { \mathcal { C } } ) = \sum _ { \mathbf { C } \in \mathcal { C } } \sum _ { c \in \mathbf { C } } p ( \mathbf { c } ) \operatorname* { m a x } _ { \mathbf { w } } p ( \mathbf { w } | \mathbf { c } ) \Phi ( \mathbf { w } ) ,
$$

where $\Phi$ is the performance evaluator for given generated content w; $\mathcal { C }$ is the complete set of different priors and $\mathbf { C }$ is a type of prior belonging to the prior set $\mathcal { C }$ .

Theorem 1. Given a prior dataset $\mathcal { D }$ whose data samples comprises $M$ types of prior ${ \mathcal { C } } =$ $\{ \mathbf { C } _ { 1 } , . . . , \mathbf { C } _ { M } \}$ , the distinct priors follow respective true distribution $p ( \mathbf { C } _ { i } | \mathbf { w } )$ . Let $\mathbf { c } _ { i }$ be a sample drawn from the distribution, i.e., $\mathbf { c } _ { i } \sim p ( \mathbf { C } _ { i } | \mathbf { w } )$ . $A$ generative model with an additional type of prior will not lower the upper bound of model performance $\operatorname { s u p } ( \mathcal { P } )$ .

Remark 1. Theorem 1 establishes that introducing additional priors cannot reduce a generative model’s performance upper bound, while decreasing its entropy. Consequently, integrating combinatorial optimization structural priors into LLMs does not degrade their performance in generating code for solving $C O$ problems.

Definition 2 (Performance-Enhancing Prior). Assume a type of prior $\mathbf { C }$ can boost the performance of a generative model compared to the one without the prior, then $\mathbf { C }$ is the performance-enhancing prior to the generative model. It can be formally expressed as

$$
\exists \mathbf { w } ^ { ' } \neq \mathbf { w } ^ { * } , p ( \mathbf { w } ^ { ' } | \mathbf { c } ) \Phi ( \mathbf { w } ^ { ' } ) _ { \mathbf { c } \in \mathcal { C } } > p ( \mathbf { w } ^ { * } | \mathbf { c } ) \Phi ( \mathbf { w } ^ { * } ) _ { \mathbf { c } \in \mathcal { C } \backslash \{ \mathbf { C } \} } ,
$$

where $\begin{array} { r } { \mathbf { w } ^ { * } = \arg \operatorname* { m a x } _ { \mathbf { w } } p ( \mathbf { w } | \mathbf { c } ) \Phi ( \mathbf { w } ) _ { \mathbf { c } \in \mathcal { C } \backslash \{ \mathbf { C } \} } . } \end{array}$

Theorem 2. If prior $\mathbf { C } _ { p e }$ is a performance-enhancing prior, a generative model neglecting prior $\mathbf { C } _ { p e }$ will decrease the upper bound of model performance. It can be expressed as

$$
\mathrm { s u p } ( \mathcal { P } _ { C \backslash \{ \mathbf { C } _ { p e } \} } ) < \mathrm { s u p } ( \mathcal { P } _ { C } )
$$

Remark 2. Theorem 2 demonstrates that generative models equipped with performance-enhancing priors achieve superior performance relative to their prior-free counterparts. Specifically, the structural prior serves as such performance-enhancing prior for LLMs in code generation tasks targeting CO problems, which is empirically validated through our comprehensive experiments.