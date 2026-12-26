# Fixed-step gradient descent reaches the flow limit in an untied cubic diagonal network

Zenodo: [doi:10.5281/zenodo.25137454](https://doi.org/10.5281/zenodo.25137454) (all versions).

Yitzchak Shmalo

Zhao, Wang, Yang, Bai and Zhang characterized the limit of gradient flow on diagonal linear networks as the initialization scale tends to zero, and asked to what extent their results extend to gradient descent. We treat one instance of this question: a depth-three diagonal network with four features and untied factors, initialized at $s(3,2,1)$ in every feature, on the two-sample example of their experiments. We prove that for every sufficiently small fixed step, gradient descent converges for all small $s>0$, and its limiting predictor tends, as $s\to0$, to the vector $(0,0,10/7,-10/49)$ that gradient flow reaches. The proof follows the incremental learning phases one at a time with stopped clocks. It uses conservation laws that gradient descent satisfies only approximately, and the symmetry of each feature under a change of sign of two of its factors.

## Files

- `fixed-step-gradient-descent-reaches-the-flow-limit-in-an-untied-cubic-diagonal-network.tex`, [`fixed-step-gradient-descent-reaches-the-flow-limit-in-an-untied-cubic-diagonal-network.pdf`](fixed-step-gradient-descent-reaches-the-flow-limit-in-an-untied-cubic-diagonal-network.pdf): the paper.
- `check_exact.py`: exact rational checks of the projections, the column minors, the restricted fits, the clock-order boundary, the dual certificate of the flow limit and the single-block update; output in `CHECK.log`.
- `verify.py`: the update identities, structural checks of the TeX source, and three gradient-descent runs at initialization scales 0.003 and 0.001 and steps 0.04 and 0.02; output in `VERIFY.log`.

Both scripts need only Python 3 and its standard library.
