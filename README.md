The paper(https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1012899) proposes a computational framework in which climbing fibers (CFs) convey predictive reward-prediction errors (RPEs), which guide different populations of Purkinje cells to learn context-specific motor responses. Q-learning is implemented to realize it.

In this project, we adopted policy model to test the internal signal explains the TC1-TC4 consistently with the Q-learning method. The Policy model computes the probability of licking from the difference between action values:
\[
P(\text{lick}\mid s)=\sigma\left(\frac{\theta_s}{\tau}\right)
\]

This model maintains a Bernoulli policy for each cue and updates its policy logits online using a reinfroce-style score-function update. A cue-specific learned reward baseline
reduces the scale of the policy update.
